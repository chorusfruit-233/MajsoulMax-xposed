import unittest

import numpy as np
import torch
from analyze_dama import describe
from dama import DamaNet
from dama_cases import COUNT, FIRST
from dama_followup import DRAWS, estimates
from dama_rollout import SCENARIOS, SPLIT, job
from evaluate_dama import TEST_FIRST, TEST_SIZE
from selfplay import pack
from train_dama import rank_candidates, utility, weights


class TestDama(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(541)
        torch.set_num_threads(1)
        self.net = DamaNet().eval()
        self.obs = np.zeros((780, 34), dtype=np.float32)
        self.obs[[625, 631, 647]] = 1
        self.obs[[642, 644, 645], 13] = 1
        self.obs[659 + 13, [12, 15]] = 1
        self.obs[609, 12] = 0.75
        self.obs[658] = 0.2
        self.obs[746, 13] = 0.6
        self.obs[763, 13] = 1
        self.mask = torch.zeros((1, 44), dtype=torch.bool)
        self.mask[0, [35, 37]] = True

    def x(self):
        return torch.from_numpy(pack(self.obs)[None]).float() / 255

    def features(self, action=35, kan=0):
        y = torch.full((1, 44), -10.0)
        y[0, action] = 1
        y[0, 37] = -1
        return self.net.inputs(self.x(), self.mask, y, torch.tensor([[kan]]))

    def test_only_riichi_logit_and_frozen_backbone(self):
        self.assertEqual(sum(p.numel() for p in self.net.parameters() if p.requires_grad), 513)
        self.assertFalse(any(p.requires_grad for p in self.net.base.parameters()))
        x = self.x()
        y = self.net.base(x, self.mask)
        self.assertTrue(torch.equal(y, self.net(x, self.mask)))
        with torch.no_grad():
            self.net.scale.fill_(12)
            self.net.head[-1].weight.zero_()
            self.net.head[-1].bias.fill_(4.0)
        delta = self.net(x, self.mask) - y
        self.assertEqual(delta.nonzero().tolist(), [[0, 37]])
        self.assertAlmostEqual(delta[0, 37].item(), 18, places=4)

    def test_unrelated_actions_bypass_both_ways(self):
        self.assertTrue(self.features()[1])
        for i in [38, 39, 40, 41, 42, 43]:
            self.mask[0, i] = True
            self.assertFalse(self.features()[1])
            self.mask[0, i] = False
        self.assertFalse(self.features(kan=1)[1])
        for i in [625, 626, 637, 646, 631]:
            self.obs[i] = 1 - self.obs[i]
            self.assertFalse(self.features()[1])
            self.obs[i] = 1 - self.obs[i]
        self.mask[0, 37] = False
        self.assertFalse(self.features()[1])

    def test_legal_high_dama_same_red_tile(self):
        f, active, before, after = self.features()
        self.assertEqual((active.item(), before.item(), after.item()), (True, 35, 35))
        self.assertEqual(f[0, 4:6].tolist(), [0.625, 1.0])
        self.mask[0, 12] = True
        self.obs[642, 12] = 1
        self.assertFalse(self.features(action=12)[1])
        for i in [645, 644, 746, 763]:
            original = self.obs[i, 13]
            self.obs[i, 13] = 0
            self.assertFalse(self.features()[1])
            self.obs[i, 13] = original
        self.obs[658] = 0.1
        self.assertFalse(self.features()[1])

    def test_placement_danger_and_remaining_copies(self):
        self.obs[[7, 9, 11]] = np.array([0.45, 0.35, 0.25])[:, None]
        self.obs[[13, 25]] = 1
        self.obs[532, 13] = 1
        self.obs[0, 13] = 1
        f = self.features()[0][0]
        self.assertEqual(f[[9, 10, 20, 24]].tolist(), [1, 1, 1, 1])
        self.assertAlmostEqual(f[21].item(), 1, delta=0.05)
        self.assertGreater(f[15].item(), 0)
        self.obs[532, 13] = 0
        self.obs[609, 12] = 1
        self.obs[324, 9] = 0.45
        self.obs[517, 13] = 0.6
        f = self.features()[0][0]
        self.assertEqual(f[[4, 5, 9, 10]].tolist(), [0.5, 0, 0, 1])
        self.obs[517, 13] = 0.4
        self.assertEqual(self.features()[0][0, 10].item(), 0)


class TestDamaTraining(unittest.TestCase):
    def test_hand_weight_and_no_overlap(self):
        row = {
            "seed": FIRST,
            "seat": 2,
            "round": 4,
            "honba": 1,
            "kyotaku": 1,
            "scores": [40000, 30000, 34000],
            "prefix": [],
            "discard": 12,
        }
        np.testing.assert_array_equal(
            weights([row, row, dict(row, honba=2), dict(row, seat=0)]), [0.5, 0.5, 1, 1]
        )
        self.assertEqual(job(9, row, 0)[-1], 0)
        self.assertEqual(
            len({job(i, row, k)[-1] for i in range(3) for k in range(1, SCENARIOS)}), 3 * (SCENARIOS - 1)
        )
        self.assertTrue(FIRST < SPLIT < FIRST + COUNT <= TEST_FIRST)
        self.assertEqual(TEST_SIZE, 1024)

    def test_real_ending_and_continuation(self):
        z = np.zeros((1, SCENARIOS, 2, 9), np.int32)
        z[..., :4] = [37000, 34000, 33000, 1]
        z[:, :, 1, 5] = 1
        r = [{"seat": 0, "round": 5, "scores": [35000] * 3}]
        value, pts, first, bottom = utility(z, r)
        self.assertTrue((first == 1).all() and (bottom == 0).all())
        self.assertTrue((pts == 3000).all())
        np.testing.assert_allclose(value[:, :, 0] - value[:, :, 1], 0.30)
        z[..., 7] = 1
        _, pts, first, bottom = utility(z, r)
        self.assertTrue((pts == 2000).all() and (first < 1).all() and (bottom > 0).all())
        z[..., :4] = [36000, 32000, 36000, 1]
        z[..., 7] = 0
        self.assertTrue((utility(z, r)[2] == 1).all())

    def test_only_snapshots_selected_then_lower_risk_then_earlier(self):
        h = [{"step": i, "dev": {"gain": 1, "deal_delta": 0}} for i in (4, 5, 8, 12)]
        h[1]["dev"]["gain"] = 2
        self.assertEqual(rank_candidates(h), 4)
        h[0]["dev"]["deal_delta"] = 0.02
        self.assertEqual(rank_candidates(h), 8)
        h[3]["dev"]["gain"] = 1.1
        self.assertEqual(rank_candidates(h), 12)

    def test_first_change_excludes_original_and_pairs_direction(self):
        items = [
            {"seed": 10, "actions": [35, 37], "seat": 0, "scores": [35000] * 3},
            {"seed": 10, "actions": [37, 9], "seat": 1, "scores": [35000] * 3},
        ]
        y = np.zeros((2, DRAWS + 1, 2, 9), np.int32)
        y[..., :3] = 35000
        y[:, :, 1, 6] = 1
        y[:, 0, 1, :3] = [1000, 1000, 103000]
        y[0, 1:, 1, :3] = [43000, 27000, 35000]
        y[0, 1:, 1, 4] = 1
        y[1, 1:, 1, :3] = [39000, 31000, 35000]
        y[1, 1:, 1, 5] = 1
        groups = estimates(items, y)["groups"]
        self.assertEqual(groups["all"]["seeds"], 1)
        self.assertEqual(groups["all"]["points"]["ci95"], [6000, 6000])
        self.assertEqual(groups["add_chase"]["win_pct"]["delta"], 100)
        self.assertEqual(groups["skip_chase"]["deal_in_pct"]["delta"], -100)

    def test_repeated_choice_is_one_match_change(self):
        d = {
            "seed": 1,
            "seat": 2,
            "round": 5,
            "honba": 0,
            "target": True,
            "actions": [2, 37],
            "copies": 4,
            "river": False,
            "safe_types": 1,
            "rank": 2,
            "gap": -5000,
            "estimate": 8200,
        }
        counts, changed = describe([d, dict(d, actions=[37, 2]), dict(d, target=False, actions=[2, 2])])
        self.assertEqual(changed, {(1, 2): d})
        self.assertEqual(counts["eligible_hands"], 1)
        self.assertEqual(counts["groups"]["all"], {"n": 2, "old": 1, "new": 1, "added": 1, "skipped": 1})


if __name__ == "__main__":
    unittest.main()
