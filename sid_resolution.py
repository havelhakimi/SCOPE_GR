"""Resolve CGDD output SIDs to actual items, without changing CGDD or SLPQ.

Build from the forward item-to-token array, which preserves all colliding items;
the legacy inverse mapping has already discarded all but one item per SID.
Popularity counts each occurrence in each user's chronological sequence[:-2],
excluding validation/test targets, without sliding-window duplication. Highest
training count wins; ties (including zero counts) use the smallest internal ID.
This policy cannot retrieve the other items sharing a SID. Evaluation must keep
the ORIGINAL target item ID, never reconstruct it from the target SID.

Only post-generation item resolution uses this module. Catalog SID keys, model
weights, token loss, CGDD position selection, and beam scores remain unchanged.
Unknown/invalid generated SIDs resolve to -1 and therefore cannot score a hit.
"""

from collections import Counter, defaultdict

import torch


class SIDResolver:
    def __init__(self, item_id2tokens, item2id, all_item_seqs,
                 n_digit, codebook_size, sid_offset=3):
        self.offsets = tuple(sid_offset + d * codebook_size
                             for d in range(n_digit))
        self.popularity = Counter()
        for seq in all_item_seqs.values():
            for item in seq[:-2]:
                iid = item2id[item]
                if iid > 0:
                    self.popularity[iid] += 1
        groups = defaultdict(list)
        for iid in range(1, len(item_id2tokens)):
            tokens = tuple(int(x) for x in item_id2tokens[iid])
            if len(tokens) != n_digit:
                raise ValueError('Item token dimension does not match n_digit')
            if all(o <= t < o + codebook_size
                   for t, o in zip(tokens, self.offsets)):
                groups[tokens].append(iid)
        self.sid_to_item = {
            sid: min(ids, key=lambda iid: (-self.popularity[iid], iid))
            for sid, ids in groups.items()
        }
        self.collision_groups = sum(len(ids) > 1 for ids in groups.values())

    def resolve(self, predictions):
        """Convert raw CGDD codebook IDs [B,K,D] to CPU item IDs [B,K]."""
        if predictions.ndim != 3 or predictions.shape[-1] != len(self.offsets):
            raise ValueError('Expected predictions of shape [B,K,n_digit]')
        rows = []
        for row in predictions.detach().cpu().tolist():
            rows.append([self.sid_to_item.get(
                tuple(int(x) + o for x, o in zip(sid, self.offsets)), -1)
                for sid in row])
        return torch.tensor(rows, dtype=torch.long).reshape(predictions.shape[:2])


def item_hits(predicted_items, target_items):
    """Mark only the first exact item match, so repeated beam padding adds no hits."""
    predicted_items = predicted_items.detach().cpu()
    target_items = target_items.detach().cpu().reshape(-1, 1)
    matches = (predicted_items == target_items) & (target_items > 0)
    return matches & (matches.long().cumsum(dim=1) == 1)
