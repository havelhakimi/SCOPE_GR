"""
train_scope_gr.py — Train SCOPE-GR with SVC and CGDD validation.

SCOPE_GR2 evaluates actual items after CGDD via sid_resolution.py. SID token
supervision and generation are unchanged. Original target item IDs travel only
with evaluation batches; held-out targets never contribute to popularity.

Training features:
  - AdamW optimiser
  - HuggingFace cosine scheduler with linear warmup (get_scheduler)
  - Automatic mixed precision with GradScaler
  - Per-batch learning-rate scheduler updates
  - Evaluation every epoch from eval_start_epoch, early stopping on patience

Usage:
  python train_scope_gr.py \\
    --artifact_dir artifacts_slpq/beauty \\
    --save_dir checkpoints \\
    --run_name beauty_run1 \\
    [additional args ...]

Depends on: torch, transformers, datasets (huggingface), tqdm, numpy
Also imports model.py from the same directory.
"""

import argparse
import json
import logging
import math
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_scheduler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SCOPE_GR
from sid_resolution import SIDResolver, item_hits

# ---------------------------------------------------------------------------
# Batch collation
# ---------------------------------------------------------------------------

def _stack(seq, dtype=None):
    if torch.is_tensor(seq[0]):
        out = torch.stack(seq, 0)
        return out.to(dtype) if dtype is not None else out
    return torch.tensor(seq, dtype=(dtype if dtype is not None else torch.long))


def collate_train(batch):
    return {
        'history_sid':       _stack([b['history_sid'] for b in batch]),
        'history_mask':      _stack([b['history_mask'] for b in batch], torch.bool),
        'decoder_input_ids': _stack([b['decoder_input_ids'] for b in batch]),
        'decoder_labels':    _stack([b['decoder_labels'] for b in batch]),
    }


def collate_eval(batch):
    return {
        'history_sid':  _stack([b['history_sid'] for b in batch]),
        'history_mask': _stack([b['history_mask'] for b in batch], torch.bool),
        'labels':       _stack([b['labels'] for b in batch]),
        'target_item_id': _stack([b['target_item_id'] for b in batch]),
    }


# ---------------------------------------------------------------------------
# Leave-one-out and sliding-window dataset construction
# ---------------------------------------------------------------------------

def leave_one_out_split(all_item_seqs: dict) -> dict:
    splits = {'train': {'item_seq': []},
              'val':   {'item_seq': []},
              'test':  {'item_seq': []}}
    for seq in all_item_seqs.values():
        splits['test']['item_seq'].append(seq)
        if len(seq) > 1:
            splits['val']['item_seq'].append(seq[:-1])
        if len(seq) > 2:
            splits['train']['item_seq'].append(seq[:-2])
    return splits


def sliding_train_split(all_item_seqs: dict, min_hist: int = 2,
                        max_hist: int = 50) -> dict:
    splits = {'train': {'item_seq': []},
              'val':   {'item_seq': []},
              'test':  {'item_seq': []}}
    for seq in all_item_seqs.values():
        L = len(seq)
        splits['test']['item_seq'].append(seq)
        if L > 1:
            splits['val']['item_seq'].append(seq[:-1])
        if L > 2:
            hi_max = min(L - 3, max_hist)
            if hi_max >= min_hist:
                for t in range(min_hist, hi_max + 1):
                    splits['train']['item_seq'].append(seq[:t + 1])
    return splits


# ---------------------------------------------------------------------------
# SLPQ tokenizer-artifact loader
# ---------------------------------------------------------------------------

SID_OFFSET = 3


class TokenizerState:
    """Load SLPQ artifacts and convert item sequences into SID codebook IDs."""

    def __init__(self, artifact_dir: str, n_digit: int, codebook_size: int,
                 max_history_len: int = 50):
        self.n_digit         = n_digit
        self.codebook_size   = codebook_size
        self.sid_offset      = SID_OFFSET
        self.vocab_size      = 3 + n_digit * codebook_size
        self.max_history_len = max_history_len

        with open(os.path.join(artifact_dir, 'manifest.json')) as f:
            self.manifest = json.load(f)

        with open(os.path.join(artifact_dir, 'id_mapping.json')) as f:
            id_mapping = json.load(f)
        self.item2id = id_mapping['item2id']
        self.id2item = id_mapping['id2item']

        self.item_id2tokens = np.load(
            os.path.join(artifact_dir, self.manifest['fwd_file']))

        with open(os.path.join(artifact_dir, self.manifest['inv_file']), 'rb') as f:
            self.tokens2item = pickle.load(f)

        n_items = self.item_id2tokens.shape[0]
        self.item2tokens = {
            self.id2item[iid]: tuple(self.item_id2tokens[iid].tolist())
            for iid in range(1, n_items)
        }

    def encode_history(self, item_seq: list) -> tuple:
        if len(item_seq) > self.max_history_len:
            item_seq = item_seq[-self.max_history_len:]
        sid, mask = [], []
        for item in item_seq:
            if item in self.item2tokens:
                toks = self.item2tokens[item]
                cb   = [toks[d] - (self.sid_offset + d * self.codebook_size)
                        for d in range(self.n_digit)]
                sid.append(cb);  mask.append(True)
            else:
                sid.append([-1] * self.n_digit);  mask.append(False)
        pad = self.max_history_len - len(sid)
        sid  += [[-1] * self.n_digit] * pad
        mask += [False] * pad
        return sid, mask

    def encode_target(self, item: str) -> tuple:
        """Returns (decoder_input_ids, decoder_labels) — both raw codebook IDs."""
        if item in self.item2tokens:
            toks = self.item2tokens[item]
            cb   = [toks[d] - (self.sid_offset + d * self.codebook_size)
                    for d in range(self.n_digit)]
            return cb, cb
        return [0] * self.n_digit, [0] * self.n_digit


# ---------------------------------------------------------------------------
# Convert split sequences into HuggingFace datasets
# ---------------------------------------------------------------------------

def make_hf_datasets(splits: dict, tok: TokenizerState) -> dict:
    from datasets import Dataset

    def _tokenize_train(example):
        seq        = example['item_seq']
        hist, mask = tok.encode_history(seq[:-1])
        inp, lbl   = tok.encode_target(seq[-1])
        return {'history_sid': hist, 'history_mask': mask,
                'decoder_input_ids': inp, 'decoder_labels': lbl}

    def _tokenize_eval(example):
        seq        = example['item_seq']
        hist, mask = tok.encode_history(seq[:-1])
        _, lbl     = tok.encode_target(seq[-1])
        return {'history_sid': hist, 'history_mask': mask, 'labels': lbl,
                'target_item_id': tok.item2id[seq[-1]]}

    hf = {}
    for split, fn in [('train', _tokenize_train),
                      ('val',   _tokenize_eval),
                      ('test',  _tokenize_eval)]:
        raw = Dataset.from_dict(splits[split])
        ds  = raw.map(fn, batched=False, remove_columns=raw.column_names,
                      desc=f'Tokenising {split}')
        ds.set_format(type='torch')
        hf[split] = ds
    return hf


# ---------------------------------------------------------------------------
# CGDD validation and ranking metrics
# ---------------------------------------------------------------------------

def recall_at_k(pos: torch.Tensor, k: int) -> torch.Tensor:
    return pos[:, :k].any(dim=1).float()


def ndcg_at_k(pos: torch.Tensor, k: int) -> torch.Tensor:
    B, Kmax = pos.shape
    w       = 1.0 / torch.log2(torch.arange(1, Kmax + 1, dtype=torch.float32) + 1)
    pos_idx = torch.arange(Kmax).expand(B, -1)
    masked  = torch.where(pos, pos_idx, torch.full_like(pos_idx, Kmax))
    first   = masked.min(dim=1).values
    safe    = first.clamp(0, Kmax - 1)
    return torch.where(first < k, w[safe], torch.zeros(B)).float()


def calc_pos_index(predicted_items, target_items):
    """Compare resolved item IDs to original target IDs, never target SIDs."""
    return item_hits(predicted_items, target_items)


@torch.no_grad()
def evaluate_split(model, dataloader, model_config, device,
                   split='val', topk=(5, 10)) -> dict:
    """Generate SIDs with unchanged CGDD; resolve items and return item Recall/NDCG."""
    model.eval()
    maxk  = max(topk)
    sums  = defaultdict(float)
    n     = 0

    for batch in tqdm(dataloader, desc=f'[eval {split}]', leave=False):
        batch  = {k: v.to(device) for k, v in batch.items()}
        # Confidence mode invokes CGDD for Top-K SID generation.
        preds  = model.generate(batch, n_return_sequences=maxk,
                                mode='confidence',
                                tokens2item=model_config.get('_tokens2item'))
        labels = batch['labels']
        resolved = model_config['_sid_resolver'].resolve(preds)
        pos = calc_pos_index(resolved, batch['target_item_id'])
        B      = labels.size(0)
        for k in topk:
            sums[f'recall@{k}'] += recall_at_k(pos, k).sum().item()
            sums[f'ndcg@{k}']   += ndcg_at_k(pos, k).sum().item()
        n += B

    model.train()
    return {key: val / n for key, val in sums.items()}


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Train SCOPE-GR with SVC and CGDD validation')
    p.add_argument('--artifact_dir',    type=str, required=True)
    p.add_argument('--save_dir',        type=str, required=True)
    p.add_argument('--run_name',        type=str, required=True)
    # data
    p.add_argument('--train_sliding',   type=lambda x: x.lower() == 'true', default=False)
    p.add_argument('--min_hist_len',    type=int, default=2)
    p.add_argument('--max_history_len', type=int, default=50)
    # Model architecture
    p.add_argument('--n_digit',         type=int, default=4)
    p.add_argument('--codebook_size',   type=int, default=256)
    p.add_argument('--encoder_n_layer', type=int, default=2)
    p.add_argument('--decoder_n_layer', type=int, default=2)
    p.add_argument('--n_head',          type=int, default=4)
    p.add_argument('--n_embd',          type=int, default=256)
    p.add_argument('--n_inner',         type=int, default=512)
    p.add_argument('--share_decoder_output_embedding',
                   type=lambda x: x.lower() == 'true', default=True)
    # Optimization and training
    p.add_argument('--train_batch_size',  type=int,   default=256)
    p.add_argument('--eval_batch_size',   type=int,   default=32)
    p.add_argument('--lr',                type=float, default=0.003)
    p.add_argument('--warmup_steps',      type=int,   default=10000,
                   help='Number of linear warmup steps before cosine decay')
    p.add_argument('--weight_decay',      type=float, default=0.0)
    p.add_argument('--max_epochs',        type=int,   default=200)
    p.add_argument('--eval_start_epoch',  type=int,   default=20)
    p.add_argument('--patience',          type=int,   default=15)
    p.add_argument('--label_smoothing',   type=float, default=0.1)
    p.add_argument('--dropout',           type=float, default=0.1)
    p.add_argument('--grad_clip',         type=float, default=1.0,
                   help='Maximum gradient norm')
    # Legacy guided/OCN masking options retained for ablations
    p.add_argument('--masking_strategy',        type=str,   default='guided')
    p.add_argument('--guided_steps',            type=str,   default='auto')
    p.add_argument('--guided_conf_metric',      type=str,   default='msp')
    p.add_argument('--guided_select',           type=str,   default='least')
    p.add_argument('--guided_refresh_each_step',
                   type=lambda x: x.lower() == 'true', default=False)
    

    # SCOPE-GR Stability-Aware View Construction (SVC)
    p.add_argument('--svc_steps', type=str, default='auto')
    p.add_argument('--svc_num_probes', type=int, default=4)
    p.add_argument('--svc_lambda', type=float, default=0.2)
    p.add_argument('--svc_conf_metric', type=str, default='msp')


    # CGDD decoding parameters used during validation
    p.add_argument('--beam_act',    type=int, default=32)
    p.add_argument('--beam_max',    type=int, default=32)
    p.add_argument('--top_k_final', type=int, default=10)
    p.add_argument('--topk',        type=int, nargs='+', default=[5, 10])
    # misc
    p.add_argument('--seed',           type=int, default=42)
    p.add_argument('--num_workers',    type=int, default=0)
    p.add_argument('--mixed_precision',
                   type=lambda x: x.lower() == 'true', default=True)
    p.add_argument('--dry_run',
                   type=lambda x: x.lower() == 'true', default=False)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args    = parse_args()
    run_dir = os.path.join(args.save_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    if args.dry_run:
        print('[DRY RUN] train_scope_gr.py — would train SCOPE-GR:')
        print(f'  artifact_dir     : {args.artifact_dir}')
        print(f'  run_dir          : {run_dir}')
        print(f'  masking_strategy : {args.masking_strategy}')
        print(f'  lr={args.lr}  warmup={args.warmup_steps}  bs={args.train_batch_size}')
        print('[DRY RUN] Exiting.')
        return

    # ── seed ──────────────────────────────────────────────────────────────
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ── logging ───────────────────────────────────────────────────────────
    log_path = os.path.join(run_dir, 'train.log')
    fmt  = logging.Formatter('%(asctime)s  %(levelname)-7s  %(message)s',
                             datefmt='%Y-%m-%d %H:%M:%S')
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); root.addHandler(sh)
    fh = logging.FileHandler(log_path, mode='a'); fh.setFormatter(fmt); root.addHandler(fh)
    logger = logging.getLogger(__name__)

    logger.info('=' * 60)
    if args.masking_strategy == 'svc':
        logger.info('SCOPE-GR  SVC Training with CGDD Validation')
    else:
        logger.info('SCOPE-GR  Guided-Masking Ablation with CGDD Validation')
    logger.info('=' * 60)

    # ── device / AMP ──────────────────────────────────────────────────────
    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = args.mixed_precision and device.type == 'cuda'
    logger.info(f'Device : {device}   AMP : {use_amp}')

    # ── summary ───────────────────────────────────────────────────────────
    logger.info(f'Run dir      : {run_dir}')
    logger.info(f'Artifact dir : {args.artifact_dir}')
    logger.info(f'Log          : {log_path}')

    logger.info(
        f'Architecture : decoder_only={args.encoder_n_layer + args.decoder_n_layer}L  '
        f'(old enc={args.encoder_n_layer}L + old dec={args.decoder_n_layer}L)  '
        f'd={args.n_embd}  h={args.n_head}  inner={args.n_inner}'
    )

    # logger.info(f'Architecture : enc={args.encoder_n_layer}L  dec={args.decoder_n_layer}L  '
    #             f'd={args.n_embd}  h={args.n_head}  inner={args.n_inner}')
    logger.info(f'Training     : lr={args.lr}  warmup={args.warmup_steps}steps  '
                f'bs={args.train_batch_size}  epochs={args.max_epochs}  '
                f'patience={args.patience}  grad_clip={args.grad_clip}')
    # logger.info(f'OCN          : strategy={args.masking_strategy}  '
    #             f'select={args.guided_select}  metric={args.guided_conf_metric}  '
    #             f'refresh={args.guided_refresh_each_step}')

    if args.masking_strategy == 'svc':
        logger.info(
            f'SVC          : strategy={args.masking_strategy}  '
            f'steps={args.svc_steps}  '
            f'probes={args.svc_num_probes}  '
            f'lambda={args.svc_lambda}  '
            f'metric={args.svc_conf_metric}'
        )
    else:
        logger.info(
            f'OCN          : strategy={args.masking_strategy}  '
            f'steps={args.guided_steps}  '
            f'select={args.guided_select}  '
            f'metric={args.guided_conf_metric}  '
            f'refresh={args.guided_refresh_each_step}'
        )


    # ── artifacts ─────────────────────────────────────────────────────────
    logger.info('─' * 40)
    logger.info('Loading tokenizer artifacts …')
    tok = TokenizerState(args.artifact_dir, args.n_digit, args.codebook_size,
                         args.max_history_len)

    with open(os.path.join(args.artifact_dir, 'all_item_seqs.json')) as f:
        all_item_seqs = json.load(f)

    if args.train_sliding:
        raw_splits = sliding_train_split(all_item_seqs, args.min_hist_len,
                                         args.max_history_len)
    else:
        raw_splits = leave_one_out_split(all_item_seqs)

    # Build from all forward mappings; count only original training interactions.
    # Used AFTER CGDD. Never resolve the target SID to reconstruct target identity.
    resolver = SIDResolver(tok.item_id2tokens, tok.item2id, all_item_seqs,
                           args.n_digit, args.codebook_size)
    logger.info(f'Item resolution: training popularity; {resolver.collision_groups} colliding SIDs')

    n_train = len(raw_splits['train']['item_seq'])
    n_val   = len(raw_splits['val']['item_seq'])
    n_test  = len(raw_splits['test']['item_seq'])
    logger.info(f'Dataset  — train: {n_train}  val: {n_val}  test: {n_test}')

    # ── dataloaders ───────────────────────────────────────────────────────
    logger.info('Tokenising sequences …')
    hf = make_hf_datasets(raw_splits, tok)

    train_dl = DataLoader(hf['train'], batch_size=args.train_batch_size,
                          shuffle=True,  collate_fn=collate_train,
                          num_workers=args.num_workers,
                          pin_memory=(device.type == 'cuda'))
    val_dl   = DataLoader(hf['val'],   batch_size=args.eval_batch_size,
                          shuffle=False, collate_fn=collate_eval,
                          num_workers=args.num_workers,
                          pin_memory=(device.type == 'cuda'))

    # ── model ─────────────────────────────────────────────────────────────
    model_config = {
        'n_digit':       args.n_digit,
        'codebook_size': args.codebook_size,
        'n_embd':        args.n_embd,
        'n_head':        args.n_head,
        'n_inner':       args.n_inner,
        'encoder_n_layer':  args.encoder_n_layer,
        'decoder_n_layer':  args.decoder_n_layer,
        'share_decoder_output_embedding': args.share_decoder_output_embedding,
        'dropout':    args.dropout,
        'attn_pdrop': args.dropout,
        'resid_pdrop':args.dropout,
        'embd_pdrop': args.dropout,
        'norm_type':  'layernorm',
        'norm_eps':   1e-5,
        'max_history_len':  args.max_history_len,
        'label_smoothing':  args.label_smoothing,
        'masking_strategy': args.masking_strategy,
        'guided_steps':     args.guided_steps,
        'guided_conf_metric':       args.guided_conf_metric,
        'guided_select':            args.guided_select,
        'guided_refresh_each_step': args.guided_refresh_each_step,
        'svc_steps': args.svc_steps,
        'svc_num_probes': args.svc_num_probes,
        'svc_lambda': args.svc_lambda,
        'svc_conf_metric': args.svc_conf_metric,
        'vectorized_beam_search': {
            'val':  {'beam_act': args.beam_act, 'beam_max': args.beam_max},
            'test': {'beam_act': args.beam_act, 'beam_max': args.beam_max},
            'top_k_final': args.top_k_final,
        },
        'topk': args.topk,
        '_tokens2item': tok.tokens2item,
        '_sid_resolver': resolver,
    }

    model    = SCOPE_GR(model_config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info('─' * 40)
    logger.info(f'Model params : {n_params:,}')
    logger.info(f'vocab_size   : {model.vocab_size}   '
                f'n_digit={model.n_digit}   K={model.codebook_size}')

    # ── optimizer and cosine scheduler ────────────────────────────────────
    optimizer    = AdamW(model.parameters(),
                         lr=args.lr, weight_decay=args.weight_decay)
    total_steps  = len(train_dl) * args.max_epochs
    scheduler    = get_scheduler(
        name               = "cosine",
        optimizer          = optimizer,
        num_warmup_steps   = args.warmup_steps,
        num_training_steps = total_steps,
    )
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    logger.info(f'Total steps  : {total_steps}  '
                f'(warmup {args.warmup_steps} = '
                f'{args.warmup_steps / max(1, len(train_dl)):.1f} epochs)')

    # ── training loop ─────────────────────────────────────────────────────
    best_val_score = -1.0
    best_epoch     = 0
    no_improve     = 0
    best_ckpt      = os.path.join(run_dir, f'best_{args.run_name}.pt')
    last_ckpt      = os.path.join(run_dir, f'last_{args.run_name}.pt')
    val_history    = []

    logger.info('─' * 40)
    logger.info(f'Training  (eval from epoch {args.eval_start_epoch}, '
                f'patience={args.patience})')
    logger.info(f'{"Epoch":>6}  {"Loss":>8}  {"R@5":>7}  {"R@10":>7}  '
                f'{"N@5":>7}  {"N@10":>7}  {"Score":>8}')
    logger.info('─' * 60)

    for epoch in range(1, args.max_epochs + 1):
        # ── train one epoch ────────────────────────────────────────────────
        model.train()
        total_loss = 0.0

        pbar = tqdm(train_dl, desc=f'Epoch {epoch}/{args.max_epochs}', leave=False)
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}

            optimizer.zero_grad()

            with torch.amp.autocast('cuda', enabled=use_amp):
                outputs = model(batch)          # batch contains return_loss=True by default
                loss    = outputs.loss

            scaler.scale(loss).backward()

            if args.grad_clip > 0:
                scaler.unscale_(optimizer)      # needed before clip_grad_norm_
                clip_grad_norm_(model.parameters(), args.grad_clip)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}',
                              'lr':   f'{scheduler.get_last_lr()[0]:.2e}'})

        avg_loss = total_loss / max(1, len(train_dl))

        # ── CGDD validation ────────────────────────────────────────────────
        if epoch >= args.eval_start_epoch:
            metrics  = evaluate_split(model, val_dl, model_config,
                                      device, 'val', tuple(args.topk))
            recall5  = metrics.get('recall@5',  0.0)
            recall10 = metrics.get('recall@10', 0.0)
            ndcg5    = metrics.get('ndcg@5',    0.0)
            ndcg10   = metrics.get('ndcg@10',   0.0)
            score    = 0.8 * ndcg10 + 0.2 * recall10   # weighted_score

            star = ' ★' if score > best_val_score else ''
            logger.info(
                f'{epoch:6d}  {avg_loss:8.4f}  {recall5:7.4f}  {recall10:7.4f}  '
                f'{ndcg5:7.4f}  {ndcg10:7.4f}  {score:8.4f}{star}'
            )
            val_history.append({'epoch': epoch, 'score': score, **metrics})

            # Save the checkpoint with the best weighted validation score.
            if score > best_val_score:
                best_val_score = score
                best_epoch     = epoch
                no_improve     = 0
                torch.save(model.state_dict(), best_ckpt)
                logger.info(f'  → New best  score={score:.4f}  saved: {best_ckpt}')
            else:
                no_improve += 1

            # Stop after the configured number of non-improving epochs.
            if no_improve >= args.patience:
                logger.info('─' * 60)
                logger.info(f'Early stopping: no improvement for {args.patience} epochs.')
                break
        else:
            logger.info(f'{epoch:6d}  {avg_loss:8.4f}  '
                        f'(validation starts at epoch {args.eval_start_epoch})')

    # ── save last checkpoint + config ─────────────────────────────────────
    torch.save(model.state_dict(), last_ckpt)

    cfg_out = {k: v for k, v in model_config.items() if not k.startswith('_')}
    cfg_out.update({
        'evaluation_level': 'item',
        'sid_resolution': 'training_interaction_count_then_smallest_item_id',
        'run_name':       args.run_name,
        'best_epoch':     best_epoch,
        'best_val_score': best_val_score,
        'artifact_dir':   args.artifact_dir,
        'manifest':       tok.manifest,
    })
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump(cfg_out, f, indent=2, default=str)

    with open(os.path.join(run_dir, 'val_history.json'), 'w') as f:
        json.dump(val_history, f, indent=2)

    logger.info('─' * 60)
    logger.info('TRAINING COMPLETE')
    logger.info(f'  Best epoch     : {best_epoch}')
    logger.info(f'  Best val score : {best_val_score:.4f}')
    logger.info(f'  Best ckpt      : {best_ckpt}')
    logger.info(f'  Last ckpt      : {last_ckpt}')
    logger.info(f'  Config         : {os.path.join(run_dir, "config.json")}')
    logger.info(f'  Val history    : {os.path.join(run_dir, "val_history.json")}')
    logger.info(f'  Log file       : {log_path}')
    logger.info('=' * 60)


if __name__ == '__main__':
    main()
