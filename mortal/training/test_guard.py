import unittest

import numpy as np
import torch
from analyze_dama import describe
from dama_rollout import job
from evaluate_dama import TEST_FIRST as PREVIOUS
from guard import (
    SNAPSHOTS,
    SOURCE,
    SPLIT,
    STOP,
    TEST_FIRST,
    TEST_SIZE,
    eligible,
    rank_candidates,
    signals,
)
from guard_net import CAP, WIDTH, GuardNet
from guard_rollout import OFFSET, SCENARIOS
from selfplay import pack
from train_guard import supervision


class TestNarrowGuard(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(431)
        torch.set_num_threads(1)
        self.net = GuardNet().eval()
        self.obs = np.zeros((780, 34), dtype=np.float32)
        self.obs[[625, 631, 647]] = 1
        self.obs[[642, 644, 645], 13] = 1
        self.obs[659 + 13, 15] = 1
        self.obs[658] = 0.2
        self.obs[746, 13] = 0.6
        self.obs[763, 13] = 1
        self.mask = torch.zeros(1, 44, dtype=torch.bool)
        self.mask[0, [35, 37]] = True
        self.obs[609, 13] = 0.25

    def x(self):
        return torch.from_numpy(pack(self.obs)[None]).float() / 255

    def compare_gate(self, applies, risk):
        row = pack(self.obs)
        d = signals(row, 35)
        self.assertEqual(d["risk"], risk)
        d.update(high=True, discard=35, after=35)
        self.assertEqual(eligible(d), applies)
        _, features, active, *_ = self.net.inputs(self.x(), self.mask)
        self.assertEqual(bool(active), applies)
        self.assertEqual(bool(features[0, -1]), risk)

    def test_one_to_four_and_preserve_five(self):
        for k in range(5):
            self.obs[609, 15] = k / 4
            self.compare_gate(k < 4, True)
        self.obs[609, 15] = 0
        self.obs[659 + 13, 12] = 1
        self.obs[609, 12] = 0.75
        self.compare_gate(False, True)

    def test_genbutsu_and_discards_after_riichi(self):
        for x, y, marker, last, river in [(625, 626, 324, 517, 532), (626, 625, 519, 322, 539)]:
            self.obs[x], self.obs[y] = 1, 0
            self.obs[river, 13] = 1
            self.compare_gate(False, False)
            self.obs[river, 13] = 0
            self.obs[marker, 9] = 0.7
            self.obs[last, 13] = 0.65
            self.compare_gate(True, True)
            self.obs[last, 13] = 0.78
            self.compare_gate(False, False)
            self.obs[last, 13] = 0
            self.obs[marker, 9] = 0

    def test_suji_and_visible_copies(self):
        self.obs[532, 10] = 1
        self.compare_gate(True, False)
        self.obs[532, 10] = 0
        self.obs[609, 13] = 0.5
        self.compare_gate(True, True)
        self.obs[609, 13] = 0.75
        self.compare_gate(True, False)
        self.obs[609, 27] = 0.25
        self.assertTrue(signals(pack(self.obs), 27)["risk"])
        self.obs[609, 27] = 0.5
        self.assertFalse(signals(pack(self.obs), 27)["risk"])

    def test_only_bounded_riichi_reduction(self):
        self.assertEqual(sum(p.numel() for p in self.net.head.parameters()), 283)
        self.assertFalse(any(p.requires_grad for p in self.net.base.parameters()))
        x = self.x()
        base = self.net.base(x, self.mask)
        self.assertTrue(torch.equal(base, self.net(x, self.mask)))
        with torch.no_grad():
            self.net.scale.fill_(9)
            self.net.head[-1].bias[0] = 1.0
            self.assertTrue(torch.equal(base, self.net(x, self.mask)))
            self.net.head[-1].bias[0] = -2.0
        delta = base - self.net(x, self.mask)
        self.assertEqual(delta.nonzero().tolist(), [[0, 37]])
        self.assertAlmostEqual(delta[0, 37].item(), CAP, places=5)
        for i in [38, 39, 40, 41, 42, 43]:
            self.mask[0, i] = True
            self.assertTrue(torch.equal(self.net.base(x, self.mask), self.net(x, self.mask)))
            self.mask[0, i] = False
        self.obs[626] = 1
        self.assertTrue(torch.equal(self.net.base(self.x(), self.mask), self.net(self.x(), self.mask)))

    def test_risk_and_lead_do_not_encourage_locking(self):
        z = torch.zeros(4, WIDTH)
        z[:, 2] = 0.5
        z[1:, -1] = 1
        z[2:, 2] = 0.125
        z[3, [12, 16]] = 1
        pred = torch.tensor([[0.1, 0.15, 0.25]]).repeat(4, 1)
        est = GuardNet.advantage(z, pred).flatten()
        self.assertTrue((est[1:] < est[:-1]).all())


class TestNarrowLearning(unittest.TestCase):
    def test_no_reuse_of_final_test(self):
        self.assertEqual(PREVIOUS, SOURCE)
        self.assertTrue(SOURCE < SPLIT < STOP < TEST_FIRST)
        self.assertEqual(TEST_SIZE, 1024)
        row = {
            "seed": SOURCE,
            "seat": 2,
            "round": 4,
            "honba": 1,
            "kyotaku": 1,
            "scores": [40000, 30000, 34000],
            "prefix": [],
            "discard": 12,
        }
        keys = [
            job(i, row, j, offset=OFFSET, scenarios=SCENARIOS)[-1] for i in range(2) for j in range(SCENARIOS)
        ]
        self.assertEqual(keys.count(0), 2)
        self.assertEqual(len(set(keys)), len(keys) - 1)

    def test_same_immediate_loss_cancels(self):
        a = np.zeros((1, SCENARIOS, 2, 9), np.int32)
        a[..., :3] = [23000, 47000, 35000]
        a[..., 5] = 1
        records = [{"scores": [35000] * 3, "seat": 0, "round": 2}]
        y, _ = supervision(a, records)
        self.assertEqual(y.abs().sum(), 0)
        a[:, :, 0, :3] = [35000] * 3
        a[:, :, 0, 5] = 0
        y, _ = supervision(a, records)
        self.assertLess(y[0, 0], 0)
        self.assertGreater(y[0, 2], 0)
        self.assertEqual(y[0, 1], 3)

    def test_selection_is_development_only(self):
        h = [{"step": j, "dev": {"gain": 0, "deal_delta": 0}} for j in SNAPSHOTS]
        self.assertEqual(rank_candidates(h), 4)
        h[1]["dev"]["deal_delta"] = -0.01
        self.assertEqual(rank_candidates(h), 8)
        h[2]["dev"]["gain"] = 0.01
        self.assertEqual(rank_candidates(h), 12)
        with self.assertRaises(ValueError):
            rank_candidates(h[1:])

    def test_unchanged_wide_and_known_buckets(self):
        d = {
            "target": True,
            "copies": 4,
            "exposed": True,
            "risk": True,
            "seed": 1,
            "seat": 1,
            "round": 2,
            "honba": 0,
            "gap": -4400,
            "safe_types": 0,
            "river": False,
            "estimate": 12000,
            "rank": 2,
            "actions": [37, 13],
            "high": True,
            "discard": 13,
            "after": 13,
        }
        rows = [d, dict(d, copies=6, actions=[37, 37]), dict(d, exposed=False, risk=False, actions=[13, 13])]
        summary, first = describe(rows)
        self.assertEqual(len(first), 1)
        self.assertEqual(summary["groups"]["wide"]["skipped"], 0)
        self.assertEqual(summary["groups"]["protected"]["n"], 2)
        self.assertEqual(summary["groups"]["high_risk"]["skipped"], 1)


if __name__ == "__main__":
    unittest.main()
