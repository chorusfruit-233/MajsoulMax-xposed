import unittest
from itertools import permutations

import numpy as np
from shape_direct import DTYPE, big_wins, summarize, validate


def balanced():
    x = np.zeros((2, 6, 3), dtype=DTYPE)
    x["seed"] = np.arange(10, 12)[:, None, None]
    x["hands"] = 7
    x["points"] = 35000
    x["seat"] = list(permutations(range(3)))
    x["rank"] = 1 + x["seat"]
    return x


class RotationTest(unittest.TestCase):
    def test_balanced_ties(self):
        x = balanced()
        result = summarize(x, {"first": 10, "seeds": 2, "sha256": {"a": 0, "b": 1, "c": 2}})
        self.assertEqual(result["hanchans"], 12)
        self.assertEqual(result["metrics"]["c"]["counts"]["first"], 4)
        self.assertEqual(result["comparisons"]["c_vs_b"]["measures"]["mean_rank"]["ci95"], [0, 0])
        with self.assertRaises(AssertionError):
            x["rank"][0, 0] = [3, 2, 1]
            validate(x, 10, 2)

    def test_missing_rotation_and_scores(self):
        x = balanced()
        x[0, 1] = x[0, 2]
        with self.assertRaises(AssertionError):
            validate(x, 10, 2)
        x = balanced()
        x["points"][0, 1, 2] -= 1
        with self.assertRaises(AssertionError):
            validate(x, 10, 2)

    def test_high_score_counts_net_points_and_only_wins(self):
        start = {"type": "start_kyoku", "scores": [35000] * 3}
        agari = {"type": "hora", "actor": 0, "deltas": [8000, -8000, 0]}
        riichi = {"type": "reach_accepted", "actor": 0}
        draw = {"type": "ryukyoku", "deltas": [8000, 0, -8000]}
        hands = [[start, agari], [start, riichi, agari], [start, draw]]
        self.assertEqual(big_wins(hands, 0), 1)
        self.assertEqual(big_wins(hands, 1), 0)

    def test_double_ron(self):
        x = balanced()
        x["wins"][0, 0] = [1, 1, 0]
        x["deal_ins"][0, 0] = [0, 0, 1]
        validate(x, 10, 2)
        x["deal_ins"][0, 0] = [0, 0, 0]
        with self.assertRaises(AssertionError):
            validate(x, 10, 2)
