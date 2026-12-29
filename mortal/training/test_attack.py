import unittest
from pathlib import Path

import numpy as np
import torch
from attack import (
    FINAL_FIRST,
    FINAL_SIZE,
    FIXED,
    SCREEN_FIRST,
    SCREEN_SIZE,
    SNAPSHOTS,
    TRAIN_FIRST,
    UPDATES,
    jobs,
    lineup,
)
from attack_stats import AttackStats
from dataset import CHANNELS
from evaluate_attack import REPEAT_FIRST, REPEAT_SIZE
from evaluate_selfplay import BATCH, run_tournament
from league import BLOCK, GROUP, ORIGINAL, TRAINER, score
from selfplay import pack
from train import C
from train_attack import AttackNet, focus, schedule, targets, waits
from train_selfplay import PlayerNet


class AttackTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(271221)
        self.mask = np.zeros(44, dtype=bool)
        self.obs = np.zeros((780, 34), dtype=np.float32)

    def test_past_opponents_and_disjoint_positions(self):
        self.assertLessEqual(TRAIN_FIRST + UPDATES * BLOCK, SCREEN_FIRST)
        self.assertLessEqual(SCREEN_FIRST + SCREEN_SIZE, FINAL_FIRST)
        self.assertEqual(FINAL_SIZE % BATCH + SCREEN_SIZE % BATCH, 0)
        seen = set()
        for i in range(UPDATES):
            seats = []
            for a, b in zip(lineup(i), jobs(Path("exp"), i), strict=True):
                self.assertEqual(a, b[2])
                self.assertTrue(
                    set(a) <= {TRAINER, ORIGINAL, *FIXED, *(f"attack{j:02}" for j in SNAPSHOTS if j <= i)}
                )
                self.assertTrue(set(a) - {TRAINER} <= set(b[1]))
                seats.append(a.count(TRAINER))
                self.assertFalse(seen.intersection(range(b[3], b[3] + GROUP)))
                seen.update(range(b[3], b[3] + GROUP))
            self.assertEqual(seats, [1, 2, 1, 2])
        self.assertEqual(len(seen), UPDATES * BLOCK)
        self.assertEqual(schedule(0), (1, 1))
        self.assertEqual(schedule(11), (0.45, 0.55))
        with self.assertRaises(ValueError):
            lineup(12)

    def test_repeat_only_allows_one_frozen_challenger(self):
        self.assertLessEqual(FINAL_FIRST + FINAL_SIZE, REPEAT_FIRST)
        self.assertEqual(REPEAT_SIZE, 512)
        with self.assertRaisesRegex(ValueError, "single replication challenger"):
            run_tournament(
                Path("test"),
                "repeat",
                1,
                {"baseline": None, "a": None, "b": None},
                None,
                REPEAT_FIRST,
                REPEAT_SIZE,
            )

    def test_ron_and_tsumo_reward_only_for_actual_winners(self):
        start = {"type": "start_kyoku", "scores": [35000] * 3}
        for target, extra in [(1, 0.10), (2, 0.45)]:
            end = {"type": "hora", "actor": 1, "target": target}
            params = ([start, end], [35000, 40000, 30000], [1, 0, 2], [0, 1])
            old, _ = score(*params)
            new, counts = score(*params, attack=True)
            np.testing.assert_allclose(new - old, [[0, extra, 0]])
            self.assertEqual(counts["ron_wins"], int(target == 2))

    def test_activation_starts_exactly_neutral(self):
        ref = PlayerNet()
        net = AttackNet()
        net.load_state_dict({**ref.state_dict(), "attack": torch.zeros(12)})
        x = torch.rand(4, len(CHANNELS) + 2, 34)
        m = torch.rand(4, 44) > 0.3
        self.assertTrue(torch.equal(net(x, m), ref(x, m)))
        self.assertEqual(sum(p.numel() for p in net.parameters()), 23428)

    def test_unseen_red_discard_and_dama(self):
        x = self.obs
        x[631] = 1
        x[[642, 644, 645], 13] = 1
        x[659 + 13, [14, 17]] = 1
        x[609, 14] = 0.5
        self.mask[[35, 37]] = True
        data = torch.from_numpy(pack(x)).float()[None] / 255
        ready, live, dama = waits(data)
        self.assertEqual((ready.sum(), dama.sum()), (1, 1))
        self.assertAlmostEqual(float(live[0, 13]), 0.75, places=6)
        data[:, C(646)] = 1
        self.assertEqual(waits(data)[2].sum(), 0)
        stats = AttackStats()
        stats.choice(x, self.mask, 35)
        stats.choice(x, self.mask, 37)
        self.assertEqual(stats["dama_options"], 2)
        self.assertEqual(stats["dama_chosen"], 1)
        self.assertEqual(stats["reach_over_dama"], 1)
        self.assertEqual(stats["unseen_copies"], 6)
        self.mask[41] = True
        stats.choice(x, self.mask, 41)
        self.assertEqual(stats["dama_options"], 2)

    def test_choice_quality_is_centered_only_within_ready_discards(self):
        x = torch.zeros(5, len(CHANNELS) + 2, 34, dtype=torch.uint8)
        x[:, C(630)] = 255
        x[:, C(642), [9, 13]] = 255
        x[:, C(643), [9, 13]] = 255
        x[:, C(645), 13] = 255
        x[:, -2, 13] = 24
        mask = torch.zeros(5, 44, dtype=torch.bool)
        mask[:, [9, 35, 37]] = True
        mask[3:, 41] = True
        old = torch.zeros_like(mask, dtype=torch.float).masked_fill(~mask, -1e8).log_softmax(1)
        a = torch.tensor([9, 35, 37, 9, 41])
        adv, weight, info = focus(x, mask, a, old, torch.zeros(5))
        self.assertGreater(adv[1], 0)
        self.assertAlmostEqual(float(adv[:2].sum()), 0, places=6)
        self.assertEqual(adv[2:].abs().sum(), 0)
        self.assertEqual(info["shaped_discards"], 2)
        self.assertEqual(info["dama_options"], 3)
        self.assertGreater(weight[0], weight[4])

    def test_no_teacher_for_wins_including_pon_and_ron_together(self):
        def mock(features, legal):
            self.assertFalse(legal[:, 41].any())
            return torch.ones_like(legal, dtype=torch.float).masked_fill(~legal, -1e8)

        mask = torch.zeros(4, 44, dtype=torch.bool)
        mask[:, [39, 43]] = True
        mask[2:, 41] = True
        old = torch.full((4, 44), -10.0)
        new, eligible = targets(mock, torch.zeros(4, 2, 3), mask, torch.ones(4, 1), old)
        self.assertTrue(torch.equal(new[2:], old[2:]))
        self.assertEqual(eligible.tolist(), [True, True, False, False])
        self.assertTrue(torch.equal(new[:2].exp().sum(1), torch.ones(2)))

    def test_conditional_pon_outcomes_do_not_double_count(self):
        start = {"type": "start_kyoku"}
        pon = {"type": "pon", "actor": 1}
        ron = {"type": "hora", "actor": 1, "target": 0, "deltas": [-6500, 6500, 0]}
        stats = AttackStats()
        stats.events(
            [
                start,
                pon,
                pon,
                ron,
                start,
                pon,
                {"type": "hora", "actor": 0, "target": 1},
                {"type": "hora", "actor": 2, "target": 1},
                start,
                {"type": "reach_accepted", "actor": 1},
                ron,
            ],
            [1],
        )
        self.assertEqual(stats["pon_hands"], 2)
        self.assertEqual(stats["pon_wins"], 1)
        self.assertEqual(stats["pon_points"], 6500)
        self.assertEqual(stats["pon_deal_ins"], 1)
        self.assertEqual((stats["ron_after_reach"], stats["ron_no_reach"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
