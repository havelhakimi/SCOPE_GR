"""CPU collision regression checks: python -m unittest test_sid_resolution -v."""

import unittest

import numpy as np
import torch

from sid_resolution import SIDResolver, item_hits


class CollisionTests(unittest.TestCase):
    def resolver(self, seqs):
        # A/B collide, C is unique. D/E collide with no training occurrences.
        forward = np.array([[0, 0], [3, 11], [3, 11], [4, 12], [5, 13], [5, 13]])
        return SIDResolver(forward, {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5},
                           seqs, n_digit=2, codebook_size=8)

    def test_popularity_and_original_target(self):
        r = self.resolver({'u': ['B', 'B', 'A', 'A', 'C']})
        predictions = r.resolve(torch.tensor([[[0, 0], [1, 1], [0, 0]]]))
        self.assertEqual(predictions.tolist(), [[2, 3, 2]])
        self.assertEqual(item_hits(predictions, torch.tensor([1])).tolist(),
                         [[False, False, False]])
        self.assertEqual(item_hits(predictions, torch.tensor([2])).tolist(),
                         [[True, False, False]])

    def test_heldout_exclusion_and_ties(self):
        r = self.resolver({'u': ['A', 'B', 'B', 'B']})
        self.assertEqual(r.popularity[1], 1)
        self.assertEqual(r.popularity[2], 1)
        self.assertEqual(r.resolve(torch.tensor([[[0, 0], [2, 2]]])).tolist(), [[1, 4]])
        self.assertEqual(r.collision_groups, 2)

    def test_unique_unknown_and_short_sequences(self):
        r = self.resolver({'u': ['B'], 'v': ['B', 'B']})
        self.assertEqual(sum(r.popularity.values()), 0)
        self.assertEqual(r.resolve(torch.tensor([[[1, 1], [-1, -1], [7, 7]]])).tolist(),
                         [[3, -1, -1]])
        self.assertFalse(item_hits(torch.tensor([[-1]]), torch.tensor([-1])).any())


if __name__ == '__main__':
    unittest.main()
