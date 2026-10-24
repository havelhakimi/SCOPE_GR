"""
infer.py — Load a trained SCOPE-GR checkpoint and run CGDD inference.

SCOPE_GR2 resolves generated SIDs using sid_resolution.py after unchanged CGDD.
Recall/NDCG compare resolved items with original target IDs, not target SIDs.
Popularity is rebuilt deterministically from training interactions in the supplied
artifacts; use the same artifacts for training and inference. Existing model
state dictionaries remain loadable without re-tokenization or retraining, but
item-level metrics are not directly comparable to legacy SID-level metrics.

Usage:
  python infer.py \\
    --checkpoint checkpoints/beauty_run1/best_beauty_run1.pt \\
    --config     checkpoints/beauty_run1/config.json \\
    --output_dir outputs/beauty_run1 \\
    [--split test] [--beam_size 128] [--mode confidence]

Saves:
  <output_dir>/metrics.json       aggregated Recall@5/10, NDCG@5/10
  <output_dir>/predictions.jsonl  per-sample predictions (top-10)

Prediction rows retain legacy SID fields label/preds_top10 and additionally save
target_item_id, predicted_item_ids (internal IDs), and predicted_items (source
item identifiers). The target ID is preserved independently of its SID.
"""

import argparse
import json
import logging
import os
import pickle
import sys
from collections import defaultdict, OrderedDict

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SCOPE_GR
from sid_resolution import SIDResolver, item_hits


# ---------------------------------------------------------------------------
# Evaluation batch collation
# ---------------------------------------------------------------------------

def _stack(seq, dtype=None):
    if torch.is_tensor(seq[0]):
        out = torch.stack(seq, 0)
        return out.to(dtype) if dtype is not None else out
    return torch.tensor(seq, dtype=(dtype if dtype is not None else torch.long))


def collate_eval(batch):
    return {
        'history_sid':  _stack([b['history_sid'] for b in batch]),
        'history_mask': _stack([b['history_mask'] for b in batch], torch.bool),
        'labels':       _stack([b['labels'] for b in batch]),
        'target_item_id': _stack([b['target_item_id'] for b in batch]),
    }


# ---------------------------------------------------------------------------
# SLPQ tokenizer-artifact loader
# ---------------------------------------------------------------------------

SID_OFFSET = 3


class TokenizerState:
    def __init__(self, artifact_dir: str, n_digit: int, codebook_size: int,
                 max_history_len: int = 50):
        self.n_digit       = n_digit
        self.codebook_size = codebook_size
        self.sid_offset    = SID_OFFSET
        self.vocab_size    = 3 + n_digit * codebook_size
        self.max_history_len = max_history_len

        with open(os.path.join(artifact_dir, 'manifest.json')) as f:
            manifest = json.load(f)
        self.manifest = manifest

        with open(os.path.join(artifact_dir, 'id_mapping.json')) as f:
            id_mapping = json.load(f)
        self.item2id = id_mapping['item2id']
        self.id2item = id_mapping['id2item']

        fwd_path = os.path.join(artifact_dir, manifest['fwd_file'])
        self.item_id2tokens = np.load(fwd_path)

        inv_path = os.path.join(artifact_dir, manifest['inv_file'])
        with open(inv_path, 'rb') as f:
            self.tokens2item = pickle.load(f)

        n_items = self.item_id2tokens.shape[0]
        self.item2tokens = {}
        for iid in range(1, n_items):
            item = self.id2item[iid]
            self.item2tokens[item] = tuple(self.item_id2tokens[iid].tolist())

    def encode_history(self, item_seq: list) -> tuple:
        if len(item_seq) > self.max_history_len:
            item_seq = item_seq[-self.max_history_len:]
        sid, mask = [], []
        for item in item_seq:
            if item in self.item2tokens:
                toks = self.item2tokens[item]
                cb   = [toks[d] - (self.sid_offset + d * self.codebook_size)
                        for d in range(self.n_digit)]
                sid.append(cb)
                mask.append(True)
            else:
                sid.append([-1] * self.n_digit)
                mask.append(False)
        pad = self.max_history_len - len(sid)
        sid  += [[-1] * self.n_digit] * pad
        mask += [False] * pad
        return sid, mask

    def encode_target(self, item: str) -> list:
        if item in self.item2tokens:
            toks = self.item2tokens[item]
            return [toks[d] - (self.sid_offset + d * self.codebook_size)
                    for d in range(self.n_digit)]
        return [0] * self.n_digit


# ---------------------------------------------------------------------------
# Leave-one-out evaluation split
# ---------------------------------------------------------------------------

def leave_one_out_split(all_item_seqs):
    splits = {'val': {'item_seq': []}, 'test': {'item_seq': []}}
    for seq in all_item_seqs.values():
        splits['test']['item_seq'].append(seq)
        if len(seq) > 1:
            splits['val']['item_seq'].append(seq[:-1])
    return splits


def make_hf_dataset(item_seqs: list, tok: TokenizerState):
    from datasets import Dataset

    def _tok(example):
        seq  = example['item_seq']
        hist, mask = tok.encode_history(seq[:-1])
        lbl        = tok.encode_target(seq[-1])
        return {'history_sid': hist, 'history_mask': mask, 'labels': lbl,
                'target_item_id': tok.item2id[seq[-1]]}

    raw = Dataset.from_dict({'item_seq': item_seqs})
    ds  = raw.map(_tok, batched=False, remove_columns=['item_seq'], desc='Tokenising')
    ds.set_format(type='torch')
    return ds


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

def calc_pos_index(predicted_items, target_items):
    """Compare resolved item IDs to original target IDs, never target SIDs."""
    return item_hits(predicted_items, target_items)


def recall_at_k(pos: torch.Tensor, k: int) -> torch.Tensor:
    return pos[:, :k].any(dim=1).float()


def ndcg_at_k(pos: torch.Tensor, k: int) -> torch.Tensor:
    B, Kmax = pos.shape
    w = 1.0 / torch.log2(torch.arange(1, Kmax + 1, dtype=torch.float32) + 1)
    pos_idx = torch.arange(Kmax).expand(B, -1)
    masked  = torch.where(pos, pos_idx, torch.full_like(pos_idx, Kmax))
    fhit    = masked.min(dim=1).values
    valid   = fhit < k
    safe    = fhit.clamp(0, Kmax - 1)
    return torch.where(valid, w[safe], torch.zeros(B)).float()


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Run SCOPE-GR CGDD inference')
    p.add_argument('--checkpoint',   type=str, required=True)
    p.add_argument('--config',       type=str, required=True,
                   help='config.json saved by train.py')
    p.add_argument('--output_dir',   type=str, required=True)
    p.add_argument('--artifact_dir', type=str, default=None,
                   help='Override artifact directory (default: from config.json)')
    p.add_argument('--split',        type=str, default='test', choices=['val', 'test'])
    p.add_argument('--beam_size',    type=int, default=128)
    p.add_argument('--top_k_final',  type=int, default=10)
    p.add_argument('--mode',         type=str, default='confidence')
    p.add_argument('--eval_batch_size', type=int, default=32)
    p.add_argument('--topk',         type=int, nargs='+', default=[5, 10])
    p.add_argument('--num_workers',  type=int, default=0)
    p.add_argument('--dry_run',      type=lambda x: x.lower() == 'true', default=False)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    if args.dry_run:
        print('[DRY RUN] infer.py — would run SCOPE-GR CGDD inference:')
        print(f'  checkpoint   : {args.checkpoint}')
        print(f'  config       : {args.config}')
        print(f'  output_dir   : {args.output_dir}')
        print(f'  split        : {args.split}')
        print(f'  beam_size    : {args.beam_size}')
        print(f'  mode         : {args.mode}')
        print(f'  outputs:')
        print(f'    {args.output_dir}/metrics.json')
        print(f'    {args.output_dir}/predictions.jsonl')
        print('[DRY RUN] Exiting without inference.')
        return

    os.makedirs(args.output_dir, exist_ok=True)

    # ------------------------------------------------------------------ logging
    log_path = os.path.join(args.output_dir, 'infer.log')
    fmt = logging.Formatter('%(asctime)s  %(levelname)-7s  %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S')
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); root.addHandler(sh)
    fh = logging.FileHandler(log_path, mode='a'); fh.setFormatter(fmt); root.addHandler(fh)
    logger = logging.getLogger(__name__)
    logger.info('=' * 60)
    logger.info('SCOPE-GR  CGDD Inference')
    logger.info('=' * 60)
    logger.info(f'Checkpoint   : {args.checkpoint}')
    logger.info(f'Config       : {args.config}')
    logger.info(f'Split        : {args.split}')
    logger.info(f'Beam size    : {args.beam_size}  mode={args.mode}')
    logger.info(f'Output dir   : {args.output_dir}')
    logger.info(f'Log file     : {log_path}')

    # ------------------------------------------------------------------ config
    with open(args.config) as f:
        cfg = json.load(f)

    # artifact directory resolution
    artifact_dir = args.artifact_dir or cfg.get('artifact_dir')
    if not artifact_dir or not os.path.isdir(artifact_dir):
        raise ValueError(
            f'Cannot find artifact_dir. Pass --artifact_dir explicitly, '
            f'or ensure config.json has "artifact_dir". Got: {artifact_dir}')

    n_digit        = cfg.get('n_digit', 4)
    codebook_size  = cfg.get('codebook_size', 256)
    max_hist       = cfg.get('max_history_len', 50)
    topk           = args.topk

    # ------------------------------------------------------------------ tokenizer
    tok = TokenizerState(artifact_dir, n_digit, codebook_size, max_hist)

    # ------------------------------------------------------------------ sequences
    with open(os.path.join(artifact_dir, 'all_item_seqs.json')) as f:
        all_item_seqs = json.load(f)

    # Post-CGDD item resolution only: same training-only policy as validation.
    # Preserve each real target item ID even when its SID belongs to another winner.
    resolver = SIDResolver(tok.item_id2tokens, tok.item2id, all_item_seqs,
                           n_digit, codebook_size)
    logger.info(f'Item resolution: training popularity; {resolver.collision_groups} colliding SIDs')

    splits  = leave_one_out_split(all_item_seqs)
    ds      = make_hf_dataset(splits[args.split]['item_seq'], tok)
    dl      = DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False,
                         collate_fn=collate_eval, num_workers=args.num_workers,
                         pin_memory=True)
    logger.info(f'Dataset: {len(ds)} samples in split={args.split}')

    # ------------------------------------------------------------------ device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}')

    # ------------------------------------------------------------------ model
    beam_cfg = {
        'val':  {'beam_act': args.beam_size, 'beam_max': args.beam_size},
        'test': {'beam_act': args.beam_size, 'beam_max': args.beam_size},
        'top_k_final': args.top_k_final,
    }
    # inherit other beam config fields from saved config
    saved_beam = cfg.get('vectorized_beam_search', {}) or {}
    for k, v in saved_beam.items():
        if k not in beam_cfg:
            beam_cfg[k] = v

    model_config = {
        'n_digit':       n_digit,
        'codebook_size': codebook_size,
        'n_embd':        cfg.get('n_embd', 256),
        'n_head':        cfg.get('n_head', 4),
        'n_inner':       cfg.get('n_inner', 1024),
        'encoder_n_layer': cfg.get('encoder_n_layer', 1),
        'decoder_n_layer': cfg.get('decoder_n_layer', 4),
        'share_decoder_output_embedding': cfg.get('share_decoder_output_embedding', True),
        'dropout':    cfg.get('dropout', 0.1),
        'attn_pdrop': cfg.get('dropout', 0.1),
        'resid_pdrop':cfg.get('dropout', 0.1),
        'norm_type':  cfg.get('norm_type', 'layernorm'),
        'norm_eps':   cfg.get('norm_eps', 1e-5),
        'max_history_len': max_hist,
        'label_smoothing': cfg.get('label_smoothing', 0.2),
        'masking_strategy': cfg.get('masking_strategy', 'guided'),
        'guided_conf_metric': cfg.get('guided_conf_metric', 'msp'),
        'guided_select': cfg.get('guided_select', 'least'),
        'guided_refresh_each_step': cfg.get('guided_refresh_each_step', False),
        'vectorized_beam_search': beam_cfg,
        'current_split': args.split,
    }

    model = SCOPE_GR(model_config).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f'Model loaded: {n_params:,} params  from {args.checkpoint}')

    # ------------------------------------------------------------------ CGDD inference
    maxk  = max(topk)
    sums  = defaultdict(float)
    n     = 0
    all_preds_raw = []

    model_config['current_split'] = args.split
    for batch in tqdm(dl, desc=f'Inference [{args.split}]'):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            preds  = model.generate(
                batch,
                n_return_sequences=maxk,
                mode=args.mode,
                tokens2item=tok.tokens2item,
            )
        labels = batch['labels']

        resolved = resolver.resolve(preds)
        pos = calc_pos_index(resolved, batch['target_item_id'])
        B   = labels.size(0)
        for k in topk:
            sums[f'recall@{k}']  += recall_at_k(pos, k).sum().item()
            sums[f'ndcg@{k}']    += ndcg_at_k(pos, k).sum().item()
        ws = (0.8 * ndcg_at_k(pos, 10) + 0.2 * recall_at_k(pos, 10)).sum().item()
        sums['weighted_score'] += ws
        n += B

        # collect predictions
        preds_cpu  = preds.detach().cpu()
        labels_cpu = labels.detach().cpu()
        for i in range(B):
            all_preds_raw.append({
                'label':        labels_cpu[i].tolist(),
                'target_item_id': int(batch['target_item_id'][i].item()),
                'predicted_item_ids': resolved[i, :10].tolist(),
                'predicted_items': [tok.id2item[x] if x > 0 else None
                                    for x in resolved[i, :10].tolist()],
                'preds_top10':  preds_cpu[i, :10].tolist(),
            })

    # ------------------------------------------------------------------ aggregate
    metrics = OrderedDict((k, v / n) for k, v in sums.items())

    # ------------------------------------------------------------------ print / log
    logger.info('─' * 40)
    logger.info('INFERENCE RESULTS')
    for metric in [f'recall@{k}' for k in topk] + \
                  [f'ndcg@{k}' for k in topk] + ['weighted_score']:
        if metric in metrics:
            logger.info(f'  {metric:<18}: {metrics[metric]:.4f}')

    # ------------------------------------------------------------------ save
    metrics_path = os.path.join(args.output_dir, 'metrics.json')
    pred_path    = os.path.join(args.output_dir, 'predictions.jsonl')

    with open(metrics_path, 'w') as f:
        json.dump(dict(metrics), f, indent=2)

    with open(pred_path, 'w') as f:
        for row in all_preds_raw:
            f.write(json.dumps(row) + '\n')

    logger.info('─' * 40)
    logger.info(f'Metrics saved    : {metrics_path}')
    logger.info(f'Predictions saved: {pred_path}')
    logger.info(f'Log file         : {log_path}')
    logger.info('=' * 60)


if __name__ == '__main__':
    main()
