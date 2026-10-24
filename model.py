"""
model.py — SCOPE-GR encoder-decoder recommendation model.

This file contains:
  - Attention, feed-forward, encoder, and decoder blocks
  - RoPE-based history encoder
  - Digit-wise gated history injection in decoder cross-attention
  - SVC training-view construction
  - Catalog-Guided Disambiguation Denoising (CGDD) for inference

No abstract base classes. No cross-file genrec imports.
Depends only on: torch, numpy.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Normalisation helper
# ---------------------------------------------------------------------------

def make_norm(norm_type: str, dim: int, eps: float) -> nn.Module:
    if (norm_type or "layernorm").lower() == "rmsnorm":
        return nn.RMSNorm(dim, eps=eps)
    return nn.LayerNorm(dim, eps=eps)


def rotate_half(x):
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(q, k):
    """
    q, k: [B, H, T, Dh]
    Applies RoPE over sequence length T.
    """
    B, H, T, Dh = q.shape
    assert Dh % 2 == 0, "RoPE requires even head_dim"

    device = q.device
    dtype = q.dtype

    pos = torch.arange(T, device=device, dtype=dtype)
    dim = torch.arange(0, Dh, 2, device=device, dtype=dtype)

    inv_freq = 1.0 / (10000 ** (dim / Dh))
    freqs = torch.einsum("t,d->td", pos, inv_freq)

    cos = torch.repeat_interleave(freqs.cos(), 2, dim=-1)
    sin = torch.repeat_interleave(freqs.sin(), 2, dim=-1)

    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]

    q = (q * cos) + (rotate_half(q) * sin)
    k = (k * cos) + (rotate_half(k) * sin)

    return q, k


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim, n_head, attn_drop=0.1, resid_drop=0.1):
        super().__init__()
        assert emb_dim % n_head == 0
        self.n_head = n_head
        self.emb_dim = emb_dim
        self.head_dim = emb_dim // n_head
        self.qkv = nn.Linear(emb_dim, 3 * emb_dim, bias=False)
        self.proj = nn.Linear(emb_dim, emb_dim)
        self.attn_dropout = nn.Dropout(attn_drop)
        self.resid_dropout = nn.Dropout(resid_drop)
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.normal_(self.proj.weight, std=0.02)

    def forward(self, x, attention_mask=None, key_value=None,
            past_key_value=None, use_cache=False,
            is_decoder_self_attn=False, use_rope=False):
        
        B, T, C = x.size()
        if key_value is not None:
            q = self.qkv(x)[:, :, :self.emb_dim]
            k, v = key_value.chunk(2, dim=-1)
            T_kv = k.size(1)
        else:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            T_kv = T

        if past_key_value is not None and use_cache and is_decoder_self_attn:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=1)
            v = torch.cat([past_v, v], dim=1)
            T_kv = k.size(1)

        k_for_cache = k
        v_for_cache = v

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T_kv, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T_kv, self.n_head, self.head_dim).transpose(1, 2)


        if use_rope:
            assert key_value is None, "RoPE should only be used for self-attention here"
            assert past_key_value is None, "Do not use RoPE with cache in this encoder-only setup"
            q, k = apply_rope(q, k)

        scale = 1.0 / (self.head_dim ** 0.5)
        att = torch.matmul(q, k.transpose(-2, -1)) * scale

        if attention_mask is not None:
            if attention_mask.dim() == 3:
                attention_mask = attention_mask.unsqueeze(1)
            att = att.masked_fill(attention_mask == 0, float('-inf'))

        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = torch.matmul(att, v)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.proj(y))

        present_key_value = (k_for_cache, v_for_cache) if use_cache else None
        return y, present_key_value


# ---------------------------------------------------------------------------
# Feed-forward block
# ---------------------------------------------------------------------------

class FeedForward(nn.Module):
    def __init__(self, emb_dim, n_inner, resid_drop=0.1, act='gelu'):
        super().__init__()
        self.c_fc = nn.Linear(emb_dim, n_inner)
        self.c_proj = nn.Linear(n_inner, emb_dim)
        self.dropout = nn.Dropout(resid_drop)
        self.act = F.gelu if act == 'gelu' else F.relu

    def forward(self, x):
        return self.dropout(self.c_proj(self.act(self.c_fc(x))))


# ---------------------------------------------------------------------------
# Encoder block (self-attention only)
# ---------------------------------------------------------------------------

class EncoderBlock(nn.Module):
    def __init__(self, emb_dim, n_head, n_inner, attn_drop=0.1, resid_drop=0.1,
                 act='gelu', norm_type='layernorm', norm_eps=1e-5):
        super().__init__()
        self.ln_1 = make_norm(norm_type, emb_dim, norm_eps)
        self.attn = MultiHeadAttention(emb_dim, n_head, attn_drop, resid_drop)
        self.ln_2 = make_norm(norm_type, emb_dim, norm_eps)
        self.mlp = FeedForward(emb_dim, n_inner, resid_drop, act)

    def forward(self, x, attention_mask=None):
        # RoPE is applied to encoder self-attention over the history sequence.
        attn_out, _ = self.attn(
            self.ln_1(x),
            attention_mask=attention_mask,
            is_decoder_self_attn=False,
            use_rope=True,
        )

        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x


# ---------------------------------------------------------------------------
# Decoder block (self-attention + cross-attention)
# ---------------------------------------------------------------------------

class DecoderBlock(nn.Module):
    def __init__(self, emb_dim, n_head, n_inner,n_digit, attn_drop=0.1, resid_drop=0.1,
                 act='gelu', norm_type='layernorm', norm_eps=1e-5):
        super().__init__()
        self.ln_1 = make_norm(norm_type, emb_dim, norm_eps)
        self.self_attn = MultiHeadAttention(emb_dim, n_head, attn_drop, resid_drop)
        self.ln_2 = make_norm(norm_type, emb_dim, norm_eps)
        self.cross_attn = MultiHeadAttention(emb_dim, n_head, attn_drop, resid_drop)
        self.ln_3 = make_norm(norm_type, emb_dim, norm_eps)
        self.mlp = FeedForward(emb_dim, n_inner, resid_drop, act)
        self.cross_gate = nn.Parameter(torch.ones(1, n_digit, 1))

    def forward(self, x, encoder_hidden=None, past_key_value=None,
                use_cache=False, cross_key_value=None):
        self_past_kv = past_key_value[0] if (past_key_value and len(past_key_value) >= 1) else None
        cross_past_kv = past_key_value[1] if (past_key_value and len(past_key_value) >= 2) else None

        attn_out, present_kv = self.self_attn(
            self.ln_1(x),
            attention_mask=None,
            past_key_value=self_past_kv,
            use_cache=use_cache,
            is_decoder_self_attn=True,
        )
        x = x + attn_out

        if encoder_hidden is not None:
            enc_kv = cross_key_value if cross_key_value is not None else \
                     torch.cat([encoder_hidden, encoder_hidden], dim=-1)
            cross_out, cross_present = self.cross_attn(
                self.ln_2(x), key_value=enc_kv,
                past_key_value=cross_past_kv, use_cache=use_cache,
            )
            # Digit-wise gate controls how strongly each SID position uses history.
            gate = self.cross_gate[:, :cross_out.size(1), :].to(dtype=cross_out.dtype)
            x = x + gate * cross_out

            if use_cache:
                present_kv = (present_kv, cross_present)

        x = x + self.mlp(self.ln_3(x))
        out = {'hidden_states': x}
        if use_cache:
            out['present_key_value'] = present_kv
        return out


# ---------------------------------------------------------------------------
# Simple output container
# ---------------------------------------------------------------------------

class ModelOutput:
    def __init__(self):
        self.loss = None
        self.logits = None
        self.hidden_states = None
        self.past_key_values = None


# ---------------------------------------------------------------------------
# Catalog-Guided Disambiguation Denoising (CGDD)
# ---------------------------------------------------------------------------

def _expand_cross_kv_for_beams(kv_cache, beam_size):
    """Broadcast cross-KV from batch=B to batch=B*beam_size."""
    if kv_cache is None:
        return None
    expanded = []
    for layer_cache in kv_cache:
        if layer_cache is None:
            expanded.append(None)
            continue
        _, cross_kv = layer_cache
        if cross_kv is not None:
            k, v = cross_kv
            k = k.unsqueeze(1).repeat(1, beam_size, 1, 1).view(-1, *k.shape[1:])
            v = v.unsqueeze(1).repeat(1, beam_size, 1, 1).view(-1, *v.shape[1:])
            cross_kv = (k, v)
        expanded.append((None, cross_kv))
    return expanded


def _is_legal(cb_list, tokens2item, sid_offset, n_digit, codebook_size):
    """Check whether a codebook-ID sequence corresponds to a known item."""
    if tokens2item is None:
        return True  # no legality filter when tokens2item not provided
    tok = tuple(cb_list[d] + sid_offset + d * codebook_size for d in range(n_digit))
    return tok in tokens2item



def _build_catalog_support_index(tokens2item, sid_offset, n_digit, codebook_size):
    """
    Build parameter-free catalog support tables.

    For every filled-digit subset `mask` and unresolved digit `d`, stores:
      sorted_key = encoded_partial_sid * codebook_size + candidate_token
      count      = number of catalog items matching that partial SID and token
    """
    if tokens2item is None:
        raise ValueError("Catalog-guided decoding requires tokens2item.")

    catalog = []
    for tok_tuple in tokens2item.keys():
        if len(tok_tuple) != n_digit:
            continue
        sid = tuple(
            int(tok_tuple[d]) - sid_offset - d * codebook_size
            for d in range(n_digit)
        )
        if all(0 <= sid[d] < codebook_size for d in range(n_digit)):
            catalog.append(sid)

    if not catalog:
        raise ValueError("No valid catalog SIDs could be recovered from tokens2item.")

    catalog = torch.tensor(catalog, dtype=torch.long)  # CPU [N, D]
    base = torch.tensor(
        [codebook_size ** d for d in range(n_digit)],
        dtype=torch.long,
    )

    index = {}
    for mask in range(1 << n_digit):
        filled = [d for d in range(n_digit) if mask & (1 << d)]
        if filled:
            prefix_key = (catalog[:, filled] * base[filled]).sum(dim=1)
        else:
            prefix_key = torch.zeros(catalog.size(0), dtype=torch.long)

        for d in range(n_digit):
            if mask & (1 << d):
                continue
            pair_key = prefix_key * codebook_size + catalog[:, d]
            keys, counts = torch.unique(
                pair_key, sorted=True, return_counts=True
            )
            index[(mask, d)] = (keys, counts.to(torch.float32))

    return index


def _get_catalog_support_index(model, tokens2item, device):
    """Build once, then cache device-local support tables on the model."""
    cache_signature = (
        id(tokens2item),
        len(tokens2item),
        model.sid_offset,
        model.n_digit,
        model.codebook_size,
    )

    if getattr(model, "_catalog_support_signature", None) != cache_signature:
        model._catalog_support_signature = cache_signature
        model._catalog_support_cpu = _build_catalog_support_index(
            tokens2item=tokens2item,
            sid_offset=model.sid_offset,
            n_digit=model.n_digit,
            codebook_size=model.codebook_size,
        )
        model._catalog_support_device = {}

    device_key = str(device)
    if device_key not in model._catalog_support_device:
        model._catalog_support_device[device_key] = {
            key: (keys.to(device), counts.to(device))
            for key, (keys, counts) in model._catalog_support_cpu.items()
        }

    return model._catalog_support_device[device_key]


def _lookup_support_counts(sorted_keys, sorted_counts, queries):
    """Vectorised exact lookup in a sorted sparse count table."""
    pos = torch.searchsorted(sorted_keys, queries)
    valid = pos < sorted_keys.numel()
    safe_pos = pos.clamp(max=max(sorted_keys.numel() - 1, 0))

    out = torch.zeros(
        queries.shape,
        dtype=sorted_counts.dtype,
        device=queries.device,
    )
    matched = valid & (sorted_keys[safe_pos] == queries)
    out[matched] = sorted_counts[safe_pos[matched]]
    return out


def _catalog_guided_logp(step_lp, beam_ids, support_index, mask_id, neg_inf):
    """
    Select one unresolved digit per partial beam by minimum expected remaining
    catalog size, then retain only catalog-feasible tokens for that digit.

    step_lp:  [B, A, D, V]
    beam_ids: [B, A, D]
    """
    B, A, D, V = step_lp.shape
    flat_lp = step_lp.view(-1, D, V)
    flat_ids = beam_ids.view(-1, D)
    N = flat_ids.size(0)

    filled = flat_ids.ne(mask_id)
    bit_weights = torch.tensor(
        [1 << d for d in range(D)],
        dtype=torch.long,
        device=beam_ids.device,
    )
    base_weights = torch.tensor(
        [V ** d for d in range(D)],
        dtype=torch.long,
        device=beam_ids.device,
    )

    mask_code = (filled.long() * bit_weights).sum(dim=1)
    prefix_key = (
        flat_ids.clamp_min(0).long()
        * filled.long()
        * base_weights
    ).sum(dim=1)

    best_expected = torch.full(
        (N,), float("inf"), dtype=torch.float32, device=beam_ids.device
    )
    best_confidence = torch.full(
        (N,), float("-inf"), dtype=torch.float32, device=beam_ids.device
    )
    best_digit = torch.full(
        (N,), -1, dtype=torch.long, device=beam_ids.device
    )

    token_ids = torch.arange(V, device=beam_ids.device, dtype=torch.long)

    # First pass: choose the digit minimizing expected surviving catalog size.
    for mask in range(1 << D):
        rows = torch.nonzero(mask_code == mask, as_tuple=False).squeeze(1)
        if rows.numel() == 0:
            continue

        row_prefix = prefix_key[rows]
        for d in range(D):
            if mask & (1 << d):
                continue

            keys, counts = support_index[(mask, d)]
            queries = row_prefix.unsqueeze(1) * V + token_ids.unsqueeze(0)
            support = _lookup_support_counts(keys, counts, queries)
            feasible = support.gt(0)
            valid_rows = feasible.any(dim=1)
            if not valid_rows.any():
                continue

            lp = flat_lp[rows, d, :].float()
            feasible_lp = lp.masked_fill(~feasible, float("-inf"))
            probs = torch.softmax(feasible_lp[valid_rows], dim=-1)
            expected = (probs * support[valid_rows]).sum(dim=-1)
            confidence = feasible_lp[valid_rows].max(dim=-1).values

            vr = rows[valid_rows]
            better = expected < best_expected[vr]
            tied = torch.isclose(
                expected,
                best_expected[vr],
                rtol=1e-6,
                atol=1e-8,
            )
            better = better | (tied & (confidence > best_confidence[vr]))

            chosen_rows = vr[better]
            best_expected[chosen_rows] = expected[better]
            best_confidence[chosen_rows] = confidence[better]
            best_digit[chosen_rows] = d

    guided = torch.full_like(flat_lp, neg_inf)

    # Second pass: expose only feasible tokens of the selected digit.
    for mask in range(1 << D):
        mask_rows = torch.nonzero(mask_code == mask, as_tuple=False).squeeze(1)
        if mask_rows.numel() == 0:
            continue

        for d in range(D):
            if mask & (1 << d):
                continue

            rows = mask_rows[best_digit[mask_rows] == d]
            if rows.numel() == 0:
                continue

            keys, counts = support_index[(mask, d)]
            queries = prefix_key[rows].unsqueeze(1) * V + token_ids.unsqueeze(0)
            feasible = _lookup_support_counts(keys, counts, queries).gt(0)
            selected_lp = flat_lp[rows, d, :]
            guided[rows, d, :] = selected_lp.masked_fill(~feasible, neg_inf)

    # Defensive fallback only for an already-invalid partial SID.
    invalid_rows = best_digit.lt(0)
    if invalid_rows.any():
        unresolved = ~filled[invalid_rows]
        fallback = flat_lp[invalid_rows].masked_fill(
            ~unresolved.unsqueeze(-1), neg_inf
        )
        guided[invalid_rows] = fallback

    return guided.view(B, A, D, V)

def _beam_step(logp_matrix, cur_beam_logp, beam_ids, n_digit, VOC, beam_act):
    """Keep the globally best beam expansions."""
    B = logp_matrix.size(0)
    cand_lp = cur_beam_logp.unsqueeze(-1) + logp_matrix          # [B, act, D*V]
    flat_lp = cand_lp.view(B, -1)
    best_lp, flat_idx = torch.topk(flat_lp, k=beam_act)

    parent = flat_idx // (n_digit * VOC)
    remain = flat_idx % (n_digit * VOC)
    d_pos  = remain // VOC
    tok    = remain % VOC

    batch_idx = torch.arange(B, device=beam_ids.device).unsqueeze(1)
    next_ids = beam_ids[batch_idx, parent].clone()
    next_ids.scatter_(2, d_pos.unsqueeze(-1), tok.unsqueeze(-1))
    return best_lp, next_ids


def iterative_mask_decode(model, encoder_hidden, n_return_sequences, tokens2item,
                           mode="catalog"):
    """
    Catalog-Guided Disambiguation Denoising (CGDD).

    At each reverse step, every partial beam chooses the unresolved digit whose
    model-weighted token outcomes leave the smallest expected compatible catalog
    set. Only catalog-feasible tokens of that digit are expanded.

    Returns [B, top_k_final, n_digit] codebook-ID sequences.
    """
    device = encoder_hidden.device
    B = encoder_hidden.size(0)
    n_digit = model.n_digit
    VOC = model.codebook_size
    MASK_ID = -1
    sid_offset = model.sid_offset

    beam_cfg = model.config.get('vectorized_beam_search', {})
    split = model.config.get('current_split', 'val')
    split_cfg = beam_cfg.get(split, beam_cfg)
    BEAM_ACT = int(split_cfg.get('beam_act', 32))
    TOP_K = min(
        int(beam_cfg.get('top_k_final', n_return_sequences)),
        n_return_sequences,
    )
    NEG_INF_FP32 = float(beam_cfg.get('neg_inf_fp32', -1e9))
    NEG_INF_FP16 = float(beam_cfg.get('neg_inf_fp16', -65504.0))
    dedup = str(beam_cfg.get('dedup_strategy', 'simple'))

    support_index = _get_catalog_support_index(
        model=model,
        tokens2item=tokens2item,
        device=device,
    )

    # Start with one fully masked branch per user.
    beam_ids = torch.full(
        (B, 1, n_digit),
        MASK_ID,
        dtype=torch.long,
        device=device,
    )
    beam_lp = torch.zeros(B, 1, dtype=encoder_hidden.dtype, device=device)

    enc_exp = None
    kv_act = None
    NEG_INF = NEG_INF_FP16 if encoder_hidden.dtype == torch.float16 else NEG_INF_FP32

    for step in range(n_digit):
        active = beam_ids.size(1)
        mask_pos = beam_ids.eq(MASK_ID).float()
        dec_in = beam_ids.clamp_min(0).view(-1, n_digit)

        if step == 0:
            step_encoder = encoder_hidden
            step_cache = None
        else:
            step_encoder = enc_exp
            step_cache = kv_act

        batch_s = {
            'decoder_input_ids': dec_in,
            'encoder_hidden': step_encoder,
            'mask_positions': mask_pos.view(-1, n_digit),
        }

        outs = model.forward_decoder_only(
            batch_s,
            digit=None,
            past_key_values=step_cache,
            use_cache=True,
        )
        step_lp = F.log_softmax(outs.logits, dim=-1).view(
            B, active, n_digit, VOC
        )

        guided_lp = _catalog_guided_logp(
            step_lp=step_lp,
            beam_ids=beam_ids,
            support_index=support_index,
            mask_id=MASK_ID,
            neg_inf=NEG_INF,
        )

        flat_guided = guided_lp.view(B, active, n_digit * VOC)
        beam_lp, beam_ids = _beam_step(
            flat_guided,
            beam_lp,
            beam_ids,
            n_digit,
            VOC,
            BEAM_ACT,
        )

        # Cache only cross-attention K/V and broadcast it after first expansion.
        if step == 0:
            enc_exp = encoder_hidden.unsqueeze(1).repeat(
                1, BEAM_ACT, 1, 1
            ).view(
                B * BEAM_ACT,
                encoder_hidden.size(1),
                encoder_hidden.size(2),
            )
            kv_act = _expand_cross_kv_for_beams(
                outs.past_key_values,
                BEAM_ACT,
            )

    final_lp = beam_lp
    act_ids = beam_ids

    if dedup == 'none':
        k = min(TOP_K, act_ids.size(1))
        _, top_idx = torch.topk(final_lp, k=k)
        bi = torch.arange(B, device=device).unsqueeze(1)
        return act_ids[bi, top_idx]

    result = []
    for b in range(B):
        seqs = act_ids[b]
        lps = final_lp[b]
        order = torch.argsort(lps, descending=True)
        picked = []

        for idx in order:
            if (not torch.isfinite(lps[idx])) or lps[idx] <= (NEG_INF / 2):
                continue
            seq = seqs[idx]
            if not _is_legal(
                seq.tolist(),
                tokens2item,
                sid_offset,
                n_digit,
                VOC,
            ):
                continue
            if not any(torch.equal(seq, old) for old in picked):
                picked.append(seq)
            if len(picked) >= TOP_K:
                break

        while len(picked) < TOP_K:
            picked.append(picked[-1] if picked else seqs[0])

        result.append(torch.stack(picked[:TOP_K]))

    return torch.stack(result)


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class SCOPE_GR(nn.Module):
    """
    SCOPE-GR encoder-decoder model with masked-token training.

    Key components in this implementation:
      1. RoPE-based history encoder.
      2. Digit-wise gated history injection in decoder cross-attention.
      3. SVC training-view construction for masked decoder supervision.
      4. Catalog-Guided Disambiguation Denoising (CGDD) at inference.

    Important config keys:
      n_digit, codebook_size, n_embd, n_head, n_inner,
      encoder_n_layer, decoder_n_layer,
      dropout, attn_pdrop, resid_pdrop, embd_pdrop,
      norm_type, norm_eps,
      share_decoder_output_embedding,
      max_history_len,
      masking_strategy,
      label_smoothing,
      vectorized_beam_search.
    """

    # token-ID layout constants (fixed for the lifetime of the model)
    PAD_TOKEN = 0
    BOS_TOKEN = 1
    EOS_TOKEN = 2
    SID_OFFSET = 3     # first SID token ID
    MASK_TOKEN = -1    # sentinel used only during inference

    def __init__(self, config: dict):
        super().__init__()
        self.config = config

        self.n_digit       = config['n_digit']
        self.codebook_size = config['codebook_size']
        self.n_embd        = config['n_embd']
        self.n_head        = config['n_head']
        self.n_inner       = config['n_inner']
        self.dropout       = config.get('dropout', 0.1)
        self.encoder_n_layer = config['encoder_n_layer']
        self.decoder_n_layer = config['decoder_n_layer']
        self.norm_type     = (config.get('norm_type', 'layernorm') or 'layernorm').lower()
        self.norm_eps      = float(config.get('norm_eps', 1e-5))
        self.max_history_len = config.get('max_history_len', 50)

        # derived constants — no tokenizer object needed
        self.sid_offset  = self.SID_OFFSET
        self.vocab_size  = 3 + self.n_digit * self.codebook_size
        self.mask_token  = self.MASK_TOKEN

        # masking strategy
        self.masking_strategy = config.get('masking_strategy', 'random')
        self._init_masking(config)

        # --- embeddings ---
        self.embedding      = nn.Embedding(self.vocab_size, self.n_embd)
        self.item_mlp       = nn.Sequential(
            nn.Linear(self.n_digit * self.n_embd, self.n_embd),
            nn.ReLU(),
            nn.Linear(self.n_embd, self.n_embd),
        )
        self.mask_emb_table = nn.Embedding(self.n_digit, self.n_embd)
        #self.pos_emb_enc    = nn.Embedding(self.max_history_len, self.n_embd)

        # --- encoder ---
        self.encoder_blocks = nn.ModuleList([
            EncoderBlock(self.n_embd, self.n_head, self.n_inner,
                         config.get('attn_pdrop', 0.1), config.get('resid_pdrop', 0.1),
                         norm_type=self.norm_type, norm_eps=self.norm_eps)
            for _ in range(self.encoder_n_layer)
        ])

        # --- decoder ---
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(
                self.n_embd,
                self.n_head,
                self.n_inner,
                self.n_digit,
                config.get('attn_pdrop', 0.1),
                config.get('resid_pdrop', 0.1),
                norm_type=self.norm_type,
                norm_eps=self.norm_eps,
            )
            for _ in range(self.decoder_n_layer)
        ])

        self.ln_f = make_norm(self.norm_type, self.n_embd, self.norm_eps)

        # output projection (shared embedding dot-product or independent linear)
        if config.get('share_decoder_output_embedding', True):
            self.output_adapter = nn.Identity()
        else:
            self.output_adapter = nn.Linear(self.n_embd, self.n_embd, bias=False)

        self.drop = nn.Dropout(self.dropout)
        self.apply(self._init_weights)

    # ------------------------------------------------------------------
    # Masking strategy initialisation
    # ------------------------------------------------------------------

    def _init_masking(self, config):
        if self.masking_strategy == 'sequential':
            sc = config.get('sequential_steps', 'auto')
            self.seq_steps = self.n_digit if sc in (None, 'auto') else int(sc)
            self.sequential_paths = int(config.get('sequential_paths', 1))
            self.augment_factor = self.seq_steps * self.sequential_paths
            self.mask_probs = None
        elif self.masking_strategy == 'guided':
            gc = config.get('guided_steps', 'auto')
            self.guided_steps = self.n_digit if gc in (None, 'auto') else int(gc)
            self.guided_steps = min(self.guided_steps, self.n_digit, 4)
            self.guided_conf_metric = config.get('guided_conf_metric', 'msp')
            self.guided_select = config.get('guided_select', 'least')
            self.augment_factor = self.guided_steps
            self.mask_probs = None
        

        elif self.masking_strategy == 'svc':
            sc = config.get('svc_steps', 'auto')
            self.svc_steps = self.n_digit if sc in (None, 'auto') else int(sc)
            self.svc_steps = min(self.svc_steps, self.n_digit, 4)

            self.svc_num_probes = int(config.get('svc_num_probes', 4))
            self.svc_lambda = float(config.get('svc_lambda', 0.2))
            self.svc_conf_metric = config.get('svc_conf_metric', 'msp')

            assert self.svc_conf_metric in ('msp', 'entropy')
            assert self.svc_num_probes >= 1

            self.augment_factor = self.svc_steps
            self.mask_probs = None
        
        else:
            # random
            mp = config.get('mask_prob', 0.5)
            af = config.get('augment_factor', 4)
            self.mask_probs = [float(mp)] * int(af)
            self.augment_factor = int(af)

    def set_masking_mode(self, strategy: str, **kw):
        """Hot-switch masking strategy during training (e.g. for scheduled training)."""
        self.masking_strategy = strategy
        self.config['masking_strategy'] = strategy
        if strategy == 'guided':
            gc = kw.get('guided_steps', self.config.get('guided_steps', 'auto'))
            self.guided_steps = self.n_digit if gc in (None, 'auto') else int(gc)
            self.guided_steps = min(self.guided_steps, self.n_digit, 4)
            self.guided_conf_metric = kw.get('guided_conf_metric',
                                              self.config.get('guided_conf_metric', 'msp'))
            self.guided_select = kw.get('guided_select',
                                        self.config.get('guided_select', 'least'))
            self.config['guided_refresh_each_step'] = bool(kw.get(
                'guided_refresh_each_step',
                self.config.get('guided_refresh_each_step', False)
            ))
            self.augment_factor = self.guided_steps
            self.mask_probs = None



        elif strategy == 'svc':
            sc = kw.get('svc_steps', self.config.get('svc_steps', 'auto'))
            self.svc_steps = self.n_digit if sc in (None, 'auto') else int(sc)
            self.svc_steps = min(self.svc_steps, self.n_digit, 4)

            self.svc_num_probes = int(kw.get(
                'svc_num_probes',
                self.config.get('svc_num_probes', 4)
            ))
            self.svc_lambda = float(kw.get(
                'svc_lambda',
                self.config.get('svc_lambda', 0.2)
            ))
            self.svc_conf_metric = kw.get(
                'svc_conf_metric',
                self.config.get('svc_conf_metric', 'msp')
            )

            assert self.svc_conf_metric in ('msp', 'entropy')
            assert self.svc_num_probes >= 1

            self.augment_factor = self.svc_steps
            self.mask_probs = None


        
        
        elif strategy == 'sequential':
            sc = kw.get('sequential_steps', self.config.get('sequential_steps', 'auto'))
            self.seq_steps = self.n_digit if sc in (None, 'auto') else int(sc)
            self.sequential_paths = int(kw.get('sequential_paths',
                                               self.config.get('sequential_paths', 1)))
            self.augment_factor = self.seq_steps * self.sequential_paths
            self.mask_probs = None
        else:
            mp = float(kw.get('mask_prob', self.config.get('mask_prob', 0.5)))
            af = int(kw.get('augment_factor', self.config.get('augment_factor', 4)))
            self.mask_probs = [mp] * af
            self.augment_factor = af

    # ------------------------------------------------------------------
    # Output-head computation (shared-embedding dot-product)
    # ------------------------------------------------------------------

    def _digit_logits(self, hidden, digit: int):
        """Compute logits for one codebook digit position. hidden: [B, d_model]"""
        start = self.sid_offset + digit * self.codebook_size
        E_sub = self.embedding.weight[start: start + self.codebook_size]  # [V, d]
        h = self.output_adapter(hidden)                                    # [B, d]
        return torch.matmul(h, E_sub.t())                                  # [B, V]

    # ------------------------------------------------------------------
    # Encoder: user history → encoder_hidden
    # ------------------------------------------------------------------

    def _encode_history(self, batch: dict, device):
        history_sid  = batch['history_sid'].to(device)   # [B, S, n_digit]
        B, S, n_digit = history_sid.shape

        # codebook id → token id (with per-digit offset)
        history_tokens = torch.zeros(B, S, n_digit, dtype=torch.long, device=device)
        for d in range(n_digit):
            cb = history_sid[:, :, d]
            tok = torch.where(
                cb == -1,
                torch.zeros_like(cb),
                cb + self.sid_offset + d * self.codebook_size,
            )
            history_tokens[:, :, d] = torch.clamp(tok, 0, self.vocab_size - 1)

        tok_emb  = self.embedding(history_tokens)          # [B, S, D, d]
        item_emb = self.item_mlp(tok_emb.reshape(B, S, n_digit * self.n_embd))  # [B, S, d]

        #pos_ids  = torch.arange(S, device=device)
        #item_emb = item_emb + self.pos_emb_enc(pos_ids).unsqueeze(0)
        item_emb = self.drop(item_emb)

        # attention mask for PAD positions
        attn_mask = None
        if 'history_mask' in batch:
            hm = batch['history_mask'].to(device)          # [B, S]  True=valid
            attn_mask = hm.unsqueeze(1).unsqueeze(2).expand(-1, -1, S, -1)

        enc = item_emb
        for blk in self.encoder_blocks:
            enc = blk(enc, attention_mask=attn_mask)
        enc = self.ln_f(enc)

        if 'history_mask' in batch:
            enc = enc * batch['history_mask'].to(device).unsqueeze(-1).float()

        return enc   # [B, S, d]

    # ------------------------------------------------------------------
    # Decoder embedding helper
    # ------------------------------------------------------------------

    def _build_decoder_emb(self, decoder_input_ids, mask_positions, device):
        B, n_digit = decoder_input_ids.shape
        emb = torch.zeros(B, n_digit, self.n_embd, device=device)
        for d in range(n_digit):
            tok_ids = decoder_input_ids[:, d] + self.sid_offset + d * self.codebook_size
            tok_ids = torch.clamp(tok_ids, 0, self.vocab_size - 1)
            tok_emb  = self.embedding(tok_ids)                       # [B, d]
            mask_emb = self.mask_emb_table.weight[d].unsqueeze(0).expand(B, -1)
            is_masked = mask_positions[:, d].unsqueeze(-1)
            emb[:, d, :] = torch.where(is_masked.bool(), mask_emb, tok_emb)
        return self.drop(emb)

    # ------------------------------------------------------------------
    # Guided masking training views
    # ------------------------------------------------------------------

    def _guided_views(self, decoder_input_ids, decoder_labels, encoder_hidden):
        B = decoder_labels.size(0)
        device = decoder_labels.device

        def _score(cur_mask):
            inp = decoder_input_ids.new_zeros(B, self.n_digit)
            inp[~cur_mask] = decoder_labels[~cur_mask]
            was_train = self.training
            self.eval()
            with torch.no_grad():
                logits = self.forward_decoder_only({
                    'decoder_input_ids': inp,
                    'encoder_hidden': encoder_hidden,
                    'mask_positions': cur_mask.float(),
                }, digit=None, use_cache=False).logits
            if was_train:
                self.train()
            probs = F.softmax(logits, dim=-1)
            if self.guided_conf_metric == 'entropy':
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
                return -ent
            return probs.max(dim=-1).values

        refresh = str(self.config.get('guided_refresh_each_step', False)).lower() \
                  in ('1', 'true', 'yes', 'y')

        views_inp, views_lbl, views_mask, views_enc = [], [], [], []

        if not refresh:
            full_mask = torch.ones(B, self.n_digit, dtype=torch.bool, device=device)
            conf = _score(full_mask)
            order = torch.argsort(conf, 1, self.guided_select == 'most')
            for t in range(1, self.guided_steps + 1):
                cur_mask = torch.zeros(B, self.n_digit, dtype=torch.bool, device=device)
                cur_mask.scatter_(1, order[:, :t], True)
                inp = decoder_input_ids.new_zeros(B, self.n_digit)
                inp[~cur_mask] = decoder_labels[~cur_mask]
                views_inp.append(inp)
                views_lbl.append(decoder_labels)
                views_mask.append(cur_mask.float())
                views_enc.append(encoder_hidden)
        else:
            cur_mask = torch.zeros(B, self.n_digit, dtype=torch.bool, device=device)
            for t in range(1, self.guided_steps + 1):
                conf = _score(cur_mask)
                if self.guided_select == 'most':
                    conf = conf.masked_fill(cur_mask, -1e9)
                    cols = torch.argmax(conf, dim=1, keepdim=True)
                else:
                    conf = conf.masked_fill(cur_mask, 1e9)
                    cols = torch.argmin(conf, dim=1, keepdim=True)
                cur_mask.scatter_(1, cols, True)
                inp = decoder_input_ids.new_zeros(B, self.n_digit)
                inp[~cur_mask] = decoder_labels[~cur_mask]
                views_inp.append(inp)
                views_lbl.append(decoder_labels)
                views_mask.append(cur_mask.float())
                views_enc.append(encoder_hidden)

        return views_inp, views_lbl, views_mask, views_enc





    def _svc_views(self, decoder_input_ids, decoder_labels, encoder_hidden):
        B = decoder_labels.size(0)
        D = self.n_digit
        device = decoder_labels.device

        all_scores = []

        was_train = self.training
        self.eval()

        with torch.no_grad():
            for _ in range(self.svc_num_probes):
                digit_scores = []

                for d in range(D):
                    cur_mask = torch.rand(B, D, device=device) < 0.5
                    cur_mask[:, d] = True

                    inp = decoder_input_ids.new_zeros(B, D)
                    inp[~cur_mask] = decoder_labels[~cur_mask]

                    logits = self.forward_decoder_only({
                        'decoder_input_ids': inp,
                        'encoder_hidden': encoder_hidden,
                        'mask_positions': cur_mask.float(),
                    }, digit=None, use_cache=False).logits

                    probs = F.softmax(logits[:, d, :], dim=-1)

                    if self.svc_conf_metric == 'entropy':
                        ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
                        conf = 1.0 - ent / math.log(self.codebook_size)
                    else:
                        conf = probs.max(dim=-1).values

                    digit_scores.append(conf)

                all_scores.append(torch.stack(digit_scores, dim=1))

        if was_train:
            self.train()

        scores = torch.stack(all_scores, dim=0)          # [P, B, D]
        mean_conf = scores.mean(dim=0)                   # [B, D]
        instability = scores.std(dim=0, unbiased=False)  # [B, D]

        difficulty = (1.0 - mean_conf) + self.svc_lambda * instability
        order = torch.argsort(difficulty, dim=1, descending=True)

        views_inp, views_lbl, views_mask, views_enc = [], [], [], []

        for t in range(1, self.svc_steps + 1):
            cur_mask = torch.zeros(B, D, dtype=torch.bool, device=device)
            cur_mask.scatter_(1, order[:, :t], True)

            inp = decoder_input_ids.new_zeros(B, D)
            inp[~cur_mask] = decoder_labels[~cur_mask]

            views_inp.append(inp)
            views_lbl.append(decoder_labels)
            views_mask.append(cur_mask.float())
            views_enc.append(encoder_hidden)

        return views_inp, views_lbl, views_mask, views_enc



    # ------------------------------------------------------------------
    # forward — training
    # ------------------------------------------------------------------

    def forward(self, batch: dict, return_loss=True) -> ModelOutput:
        device = next(self.parameters()).device
        encoder_hidden = self._encode_history(batch, device)

        if not return_loss:
            out = ModelOutput()
            out.hidden_states = encoder_hidden
            return out

        dec_in  = torch.clamp(batch['decoder_input_ids'].to(device), 0, self.codebook_size - 1)
        dec_lbl = torch.clamp(batch['decoder_labels'].to(device),    0, self.codebook_size - 1)
        B = dec_lbl.size(0)

        # build training views for the chosen masking strategy
        if self.masking_strategy == 'sequential':
            all_inp, all_lbl, all_mask, all_enc = [], [], [], []
            for _ in range(self.sequential_paths):
                orders = torch.argsort(torch.rand(B, self.n_digit, device=device), dim=1)
                full_m = torch.ones(B, self.n_digit, dtype=torch.bool, device=device)
                all_inp.append(dec_in.new_zeros(B, self.n_digit))
                all_lbl.append(dec_lbl)
                all_mask.append(full_m.float())
                all_enc.append(encoder_hidden)
                for rev in range(1, self.seq_steps):
                    m = torch.ones_like(full_m)
                    m.scatter_(1, orders[:, :rev], 0)
                    inp = dec_in.clone()
                    inp[m] = 0
                    all_inp.append(inp)
                    all_lbl.append(dec_lbl)
                    all_mask.append(m.float())
                    all_enc.append(encoder_hidden)

        elif self.masking_strategy == 'guided':
            vi, vl, vm, ve = self._guided_views(dec_in, dec_lbl, encoder_hidden)
            all_inp, all_lbl, all_mask, all_enc = vi, vl, vm, ve
        
        elif self.masking_strategy == 'svc':
            vi, vl, vm, ve = self._svc_views(dec_in, dec_lbl, encoder_hidden)
            all_inp, all_lbl, all_mask, all_enc = vi, vl, vm, ve

        else:  # random
            all_inp, all_lbl, all_mask, all_enc = [], [], [], []
            for prob in self.mask_probs:
                mp = torch.rand(B, self.n_digit, device=device) < prob
                no_mask = ~mp.any(dim=1)
                if no_mask.any():
                    mp[no_mask, 0] = True
                inp = dec_in.clone()
                inp[mp] = 0
                all_inp.append(inp)
                all_lbl.append(dec_lbl)
                all_mask.append(mp.float())
                all_enc.append(encoder_hidden)

        # cat views
        dec_in  = torch.cat(all_inp,  dim=0)
        dec_lbl = torch.cat(all_lbl,  dim=0)
        mask_pos = torch.cat(all_mask, dim=0)
        enc_cat  = torch.cat(all_enc,  dim=0)

        # pre-compute cross-attention KV once per layer
        enc_kv_list = []
        for blk in self.decoder_blocks:
            kv = blk.cross_attn.qkv(enc_cat)
            k = kv[..., self.n_embd:2 * self.n_embd]
            v = kv[..., 2 * self.n_embd:]
            enc_kv_list.append(torch.cat([k, v], dim=-1))

        dec_emb = self._build_decoder_emb(dec_in, mask_pos, device)
        dec_hid = dec_emb
        for i, blk in enumerate(self.decoder_blocks):
            out = blk(dec_hid, encoder_hidden=enc_cat, past_key_value=None,
                      use_cache=False, cross_key_value=enc_kv_list[i])
            dec_hid = out['hidden_states']
        dec_hid = self.ln_f(dec_hid)

        # masked-position cross-entropy
        total_loss = total_w = 0.0
        for d in range(self.n_digit):
            logits_d = self._digit_logits(dec_hid[:, d, :], d)
            lbl_d    = dec_lbl[:, d]
            mask_d   = mask_pos[:, d]
            loss_d   = F.cross_entropy(logits_d, lbl_d, reduction='none',
                                       label_smoothing=self.config.get('label_smoothing', 0.1))
            total_loss = total_loss + (loss_d * mask_d).sum()
            total_w    = total_w + mask_d.sum()

        total_loss = total_loss / total_w if total_w > 0 \
                     else torch.tensor(0.0, device=device, requires_grad=True)

        out = ModelOutput()
        out.loss = total_loss
        return out

    # ------------------------------------------------------------------
    # forward_decoder_only — inference
    # ------------------------------------------------------------------

    def forward_decoder_only(self, batch: dict, digit=None,
                             past_key_values=None, use_cache=False,
                             return_loss=False) -> ModelOutput:
        device = next(self.parameters()).device
        dec_in       = batch['decoder_input_ids'].to(device)
        enc_hid      = batch['encoder_hidden'].to(device)
        B, n_digit   = dec_in.shape
        mask_pos     = batch.get('mask_positions',
                                 torch.zeros(B, n_digit, device=device))
        if not isinstance(mask_pos, torch.Tensor):
            mask_pos = torch.tensor(mask_pos, device=device)
        mask_pos = mask_pos.to(device)

        # cross-KV: compute once on step-0, reuse from cache afterwards
        enc_kv_list = None
        if past_key_values is None and use_cache:
            enc_kv_list = []
            for blk in self.decoder_blocks:
                with torch.no_grad():
                    kv = blk.cross_attn.qkv(enc_hid)
                    k = kv[..., self.n_embd:2 * self.n_embd]
                    v = kv[..., 2 * self.n_embd:]
                    enc_kv_list.append(torch.cat([k, v], dim=-1))
        elif past_key_values is not None:
            enc_kv_list = []
            for lc in past_key_values:
                if lc is not None and len(lc) >= 2:
                    _, cross_kv = lc
                    if cross_kv is not None:
                        ck, cv = cross_kv
                        enc_kv_list.append(torch.cat([ck, cv], dim=-1))
                    else:
                        enc_kv_list.append(None)
                else:
                    enc_kv_list.append(None)

        dec_emb = self._build_decoder_emb(dec_in, mask_pos, device)
        dec_hid = dec_emb
        present_kvs = []

        for i, blk in enumerate(self.decoder_blocks):
            layer_past   = past_key_values[i] if past_key_values else None
            cross_kv_i   = enc_kv_list[i] if enc_kv_list else None
            blk_out = blk(dec_hid, encoder_hidden=enc_hid,
                          past_key_value=layer_past, use_cache=use_cache,
                          cross_key_value=cross_kv_i)
            dec_hid = blk_out['hidden_states']
            if use_cache:
                pkv = blk_out.get('present_key_value')
                if pkv is not None and len(pkv) >= 2:
                    self_pkv, cross_pkv = pkv
                    if cross_kv_i is not None:
                        ck, cv = cross_kv_i.chunk(2, dim=-1)
                        cross_pkv = (ck, cv)
                    present_kvs.append((self_pkv, cross_pkv))
                else:
                    present_kvs.append(pkv)

        dec_hid = self.ln_f(dec_hid)

        if digit is not None:
            logits = self._digit_logits(dec_hid[:, digit, :], digit)
        else:
            logits = torch.stack(
                [self._digit_logits(dec_hid[:, d, :], d) for d in range(n_digit)],
                dim=1)

        out = ModelOutput()
        out.hidden_states  = dec_hid
        out.logits         = logits
        out.past_key_values = present_kvs if use_cache else None
        return out

    # ------------------------------------------------------------------
    # generate — inference entry point
    # ------------------------------------------------------------------

    def generate(self, batch, n_return_sequences=1, mode="catalog",
                 tokens2item=None):
        """
        Run Catalog-Guided Disambiguation Denoising (CGDD).

        Args:
            batch: dict with 'history_sid', 'history_mask'.
            n_return_sequences: beam width / number of candidates to return.
            mode: retained for API compatibility; catalog guidance is used.
            tokens2item: dict mapping tuple(token_ids_with_offset) → item_id.
                         Required to build catalog support tables and validate outputs.

        Returns:
            Tensor [B, n_return_sequences, n_digit] of codebook IDs.
        """
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        try:
            with torch.no_grad():
                enc_out = self.forward(batch, return_loss=False)
                enc_hid = enc_out.hidden_states
                seqs = iterative_mask_decode(
                    model=self,
                    encoder_hidden=enc_hid,
                    n_return_sequences=n_return_sequences,
                    tokens2item=tokens2item,
                    mode=mode,
                )
            return seqs
        finally:
            if was_training:
                self.train()

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
            if hasattr(module, 'bias') and module.bias is not None:
                nn.init.zeros_(module.bias)
            if hasattr(module, 'weight') and module.weight is not None:
                nn.init.ones_(module.weight)

    @property
    def n_parameters(self):
        n = sum(p.numel() for p in self.parameters())
        return f'{n:,} parameters'
