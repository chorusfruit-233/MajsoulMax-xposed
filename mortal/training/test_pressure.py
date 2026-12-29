import unittest
from pathlib import Path

import numpy as np
import torch
from check_pressure import river_switches
from dataset import CHANNELS
from evaluate_selfplay import BATCH
from league import BLOCK, GROUP, TRAINER, score
from pressure import (
    SCREEN_FIRST,
    SCREEN_SIZE,
    TEST_FIRST,
    TEST_SIZE,
    TRAIN_FIRST,
    UPDATES,
    eligible,
    jobs,
)
from pressure_stats import PressureStats
from selfplay import pack
from train import C, Export
from train_pressure import PressureNet, gate, prior, suji_table


class TestPressure(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(782)
        torch.set_num_threads(1)
        self.obs = np.zeros((780, 34), np.float32)
        self.obs[625] = 1
        self.obs[642, [9, 13]] = 1
        self.mask = np.zeros(44, dtype=bool)
        self.mask[[9, 13]] = True

    def test_no_leak_between_stages(self):
        self.assertLessEqual(TRAIN_FIRST + BLOCK * UPDATES, SCREEN_FIRST)
        self.assertLessEqual(SCREEN_FIRST + SCREEN_SIZE, TEST_FIRST)
        self.assertEqual(SCREEN_SIZE % BATCH + TEST_SIZE % BATCH, 0)
        self.assertEqual(TEST_SIZE, 1024)
        seeds = []
        for i in range(UPDATES):
            job = jobs(Path("example"), i)
            self.assertEqual([j[2].count(TRAINER) for j in job], [1, 2, 1, 2])
            for _, pool, roles, first, _, _ in job:
                seeds.extend(range(first, first + GROUP))
                for k in roles:
                    if k != TRAINER:
                        self.assertIn(k, pool)
                    if k.startswith("push"):
                        self.assertLessEqual(int(k[4:]), i)
        self.assertEqual(seeds, list(range(TRAIN_FIRST, TRAIN_FIRST + UPDATES * BLOCK)))

    def test_rollout_and_export_gate(self):
        for mode in ["one", "two", "self", "declared", "none", "kan", "win", "only"]:
            obs = self.obs.copy()
            mask = self.mask.copy()
            if mode == "none":
                obs[625] = 0
            if mode == "two":
                obs[626] = 1
            if mode == "self":
                obs[637] = 1
            if mode == "declared":
                obs[646] = 1
            if mode == "kan":
                obs[638] = 1
            if mode == "win":
                mask[41] = True
            if mode == "only":
                mask[13] = False
            good = mode in ("one", "two")
            self.assertEqual(eligible(obs, mask), good)
            x = torch.from_numpy(pack(obs)[None]).float() / 255
            use = gate(x, torch.from_numpy(mask[None]), torch.tensor([[obs[638, 0]]]))
            self.assertEqual(use.item(), good)

    def test_hard_bypass_and_frozen_weights(self):
        model = PressureNet().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 758)
        self.assertFalse(any(p.requires_grad for p in model.base.parameters()))
        x = torch.rand(4, len(CHANNELS) + 2, 34)
        x[:, [C(625), C(626), C(637), C(646)]] = 0
        x[1:, C(625)] = 1
        x[3, C(637)] = 1
        mask = torch.ones(4, 44, dtype=torch.bool)
        mask[[0, 1, 3], 41] = False
        base = model.base(x, mask)
        self.assertTrue(torch.equal(base, model(x, mask)))
        with torch.no_grad():
            model.head[-1].bias.fill_(1.0)
        out = model(x, mask)
        self.assertTrue(torch.equal(out[[0, 2, 3]], base[[0, 2, 3]]))
        self.assertFalse(torch.equal(out[1], base[1]))
        self.assertTrue(torch.equal(out[~mask], base[~mask]))
        out.sum().backward()
        self.assertTrue(all(p.grad is None for p in model.base.parameters()))
        self.assertGreater(float(model.head[-1].bias.grad.abs().sum()), 0)

    def test_kan_head_is_bypassed_before_public_packing(self):
        model = PressureNet().eval()
        with torch.no_grad():
            model.head[-1].bias.fill_(1.0)
        self.obs[532, 9] = 1
        self.obs[638] = 1
        obs = torch.from_numpy(self.obs)[None]
        mask = torch.from_numpy(self.mask)[None]
        out = Export(model)(obs, mask)
        self.assertTrue(torch.equal(out, Export(model.base)(obs, mask)))

    def test_suji_only_in_suits_and_both_sides_for_middle(self):
        m = suji_table()
        self.assertEqual(m[:9].sum() + m[27:].sum(), 0)
        self.assertEqual(m[9:18, 18:].sum(), 0)
        self.assertEqual(m[12, 9], 1)
        self.assertEqual(m[9, 12], 0.5)
        self.assertEqual(m[15, 12], 0.5)
        self.assertEqual(m[18:27, 9:18].sum(), 0)

    def test_safe_tile_and_public_recency(self):
        self.obs[626] = 1
        self.obs[532, [9, 13]] = 1
        self.obs[539, 13] = 1
        self.obs[519, 13] = 0.6
        self.obs[129, 9] = 0.3
        model = PressureNet()

        def features():
            return model.features(torch.from_numpy(pack(self.obs))[None].float() / 255)

        c, tiles = features()
        self.assertEqual((tiles[0, 0, 9], tiles[0, 0, 13], tiles[0, 1, 9]), (0, 1, 0))
        self.obs[129, 9] = 0.7
        c, tiles = features()
        self.assertEqual(tiles[0, 1, 9], 1)
        self.assertEqual(tiles[0, 0, 9], 0)
        scores = prior(c, tiles)
        self.assertEqual(scores[0, 35], scores[0, 13])
        self.assertEqual(scores[0, 41], 0)

    def test_double_threat_and_red_discard(self):
        s = PressureStats()
        self.obs[[625, 626, 631]] = 1
        self.obs[532, [9, 13]] = 1
        self.obs[539, 13] = 1
        self.obs[644, 13] = 1
        self.mask[13] = False
        self.mask[35] = True
        s.choice(self.obs, self.mask, 35)
        s.choice(self.obs, self.mask, 9)
        self.assertEqual((s["near_options"], s["near_river"], s["double"]), (2, 1, 2))
        self.assertEqual((s["river_keep"], s["other_back"]), (1, 1))
        self.obs[539, 13] = 0
        s.choice(self.obs, self.mask, 9)
        self.assertEqual(s["no_river_choice"], 1)

    def test_matched_river_switches(self):
        self.obs[532, 13] = 1
        self.obs[643, 9] = 1
        self.mask[13] = False
        self.mask[35] = True
        x = torch.from_numpy(pack(self.obs)[None]).repeat(6, 1, 1)
        mask = torch.from_numpy(self.mask[None]).repeat(6, 1)
        x[0, C(630)] = 1
        x[1, C(631)] = 1
        x[1:3, C(626)] = 1
        x[1, C(539), 13] = 1
        mask[3, 37] = True
        mask[4, 9] = False
        x[5, C(644), 13] = 1
        old = torch.tensor([9, 35, 9, 37, 35, 9])
        new = torch.tensor([35, 9, 35, 35, 35, 35])
        result = river_switches(x, mask, old, new)
        self.assertEqual(result["all"]["pairs"], 3)
        self.assertEqual(result["all"]["before"], 1)
        self.assertEqual(result["all"]["after"], 2)
        self.assertEqual(result["ready"]["gained_at_cost"], 1)
        self.assertEqual(result["one"]["lost"], 1)
        self.assertEqual(result["both"]["pairs"], 1)
        self.assertEqual(result["far"]["gained"], 1)
        self.assertEqual(result["far"]["gained_at_cost"], 0)

    def test_exposure_separated_at_first_opposing_riichi(self):
        s = PressureStats()
        start = {"type": "start_kyoku"}

        def reach(i):
            return {"type": "reach_accepted", "actor": i}

        def hit(i):
            return {"type": "hora", "actor": i, "target": 0, "deltas": [-8000, 8000, 0]}

        s.events(
            [
                start,
                reach(1),
                reach(0),
                reach(2),
                hit(1),
                hit(2),
                start,
                reach(0),
                reach(1),
                {"type": "hora", "actor": 0, "target": 0, "deltas": [6000, -3000, -3000]},
            ],
            [0],
        )
        self.assertEqual((s["free_hands"], s["locked_hands"]), (1, 1))
        self.assertEqual((s["free_hit"], s["free_paid"]), (1, 16000))
        self.assertEqual((s["locked_wins"], s["locked_points"]), (1, 6000))

    def test_pressure_reward_follows_accepted_riichi(self):
        start = {"type": "start_kyoku", "scores": [35000] * 3}
        end = {"type": "hora", "actor": 1, "target": 0}
        for kind in ("reach", "reach_accepted"):
            events = [start, {"type": kind, "actor": 1}, {"type": kind, "actor": 2}, end]
            args = (events, [27000, 43000, 35000], [2, 0, 1], [0, 1])
            old, _ = score(*args, attack=True)
            r, s = score(*args, attack=True, pressure=True)
            expect = [-0.40, 0.18, 0] if kind == "reach_accepted" else [0, 0, 0]
            np.testing.assert_allclose(r - old, [expect])
            self.assertEqual(s["challenged"], 2 if kind == "reach_accepted" else 0)


if __name__ == "__main__":
    unittest.main()
