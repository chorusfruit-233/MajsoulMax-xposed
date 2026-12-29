import unittest

import numpy as np
import torch
from tempo import STOP, TEST_SIZE
from tempo import TEST_FIRST as PREVIOUS
from train_watch import labels
from watch import TEST_FIRST, select_epoch
from watch_net import WatchNet
from watch_risk import losses


class TestWatch(unittest.TestCase):
    def test_holdout_and_heavy_loss_priority(self):
        self.assertGreaterEqual(TEST_FIRST, max(STOP, PREVIOUS + TEST_SIZE))
        rows = [
            {
                "step": i,
                "dev": {
                    "wins": 40 if i == 4 else 10,
                    "deal": -4,
                    "heavy": int(i == 4),
                    "points": 100,
                    "rank_gain": 1,
                },
            }
            for i in (4, 8, 12)
        ]
        self.assertEqual(select_epoch(rows), 8)
        with self.assertRaises(ValueError):
            select_epoch(rows[:-1])

    def test_heavy_deal_in_uses_initial_score_and_only_loser(self):
        y = np.zeros((1, 3, 2, 9), dtype=np.int32)
        y[..., 1] = [[(27001, 27000), (34900, 26000), (27000, 25800)]]
        y[..., 5] = [[(1, 1), (0, 0), (1, 1)]]
        target, diff = labels([{"seat": 1, "prefix": [{"scores": [35000] * 3}]}], y)
        np.testing.assert_array_equal(diff["heavy"], [[1, 0, 0]])
        self.assertAlmostEqual(float(target[0, 4]), 1 / 3)

    @torch.no_grad()
    def test_late_and_open_threat_veto_only_when_not_improving_to_tenpai(self):
        net = WatchNet().eval()
        net.head[-1].bias[0] = 1
        net.scale.fill_(36)
        z = torch.zeros(5, 52)
        z[:, 6] = torch.tensor([0.9, 0.4, 0.8, 0.9, 0.4])
        z[:3, 41] = 0.51
        z[2, 32] = 1
        z[3:, 51] = 0.51
        z[3, 42] = 1
        z[4, 15] = 1
        self.assertEqual((net.bonus(z) > 0).flatten().tolist(), [True, False, False, False, True])

    def test_double_ron_dedup_and_riichi_stick(self):
        h = [
            {"type": "nukidora", "actor": 2},
            {"type": "ankan", "actor": 2},
            {"type": "pon", "actor": 1},
            {"type": "reach_accepted", "actor": 0},
            {"type": "hora", "actor": 1, "target": 0, "deltas": [-4000, 5000, 0]},
            {"type": "hora", "actor": 2, "target": 0, "deltas": [-3000, 0, 3000]},
        ]
        self.assertEqual(losses([h], 0), [[0, 8000, False, True, True]])
        self.assertFalse(losses([h], 1))
        h.insert(2, {"type": "reach_accepted", "actor": 2})
        self.assertEqual(losses([h], 0), [[0, 8000, True, True, False]])
