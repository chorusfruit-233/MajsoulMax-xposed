"""Test the orientation of paired labels and one-way safety constraints."""

import unittest

import numpy as np
import torch
from strike import STOP
from train_value import paired
from value_cases import DEV_FIRST, DEV_SIZE
from value_net import GuardedValueNet, ValueNet
from value_study import TEST_FIRST, select_epoch


class TestValue(unittest.TestCase):
    def test_riichi_minus_dama_even_if_parent_declares(self):
        rows = [{"seat": 0, "hi": action, "prefix": [{"scores": [35000] * 3}]} for action in [37, 9]]
        hands = np.zeros((2, 16, 2, 9), np.int32)
        matches = np.zeros((2, 2, 11), np.int32)
        scores = [[33000, 36000, 36000], [43000, 26000, 36000]]
        for i in range(2):
            pair = scores if i == 0 else scores[::-1]
            hands[i, :, :, :3] = pair
            hands[i, :, 1 - i, 4] = 1
            matches[i, :, :3] = pair
        goal, diff = paired(rows, hands, matches)
        torch.testing.assert_close(goal[0], goal[1])
        torch.testing.assert_close(goal[0], torch.tensor([1.0, 0.0, 1.0, 2.0, 0.0, 1.0, -1.0, 1.0]))
        np.testing.assert_array_equal(diff["final"], [10000, -10000])

    @torch.no_grad()
    def test_bonus_requires_unlocked_dama_and_safe_chase(self):
        net = ValueNet().eval()
        net.head[-1].bias[2] = 1
        net.scale.fill_(26)
        z = torch.zeros(5, 42)
        z[1:, 3] = 1
        z[2:, 0] = 1
        z[3:, 22] = 1
        z[4, 2] = 1
        self.assertEqual((net.bonus(z) > 0).flatten().tolist(), [False, True, False, True, False])
        net.head[-1].bias[4] = 0.03
        self.assertTrue((net.bonus(z) == 0).all())

    @torch.no_grad()
    def test_direction_is_excluded_from_prediction(self):
        net = ValueNet().eval()
        net.head[-1].weight.normal_()
        z = torch.randn(1, 42).repeat(2, 1)
        z[1, [3, 4, 5, 16, 21, 25, 26, 27, 28, 29]] += 2
        a, b = net.predict(z)
        torch.testing.assert_close(a, b)

    @torch.no_grad()
    def test_terminal_and_risk_guard_is_a_subset(self):
        primary = ValueNet().eval()
        net = GuardedValueNet().eval()
        primary.scale.fill_(26)
        z = torch.zeros(1, 42)
        z[0, 3] = 1
        for idx, value in [(0, 0.01), (1, 0.025), (4, 0.011), (5, -0.01), (6, 0.01), (7, 0.0)]:
            primary.head[-1].bias.zero_()
            primary.head[-1].bias[2] = 0.15
            primary.head[-1].bias[7] = 0.1
            primary.head[-1].bias[idx] = value
            net.load_state_dict(primary.state_dict())
            self.assertGreater(primary.bonus(z).item(), 0)
            self.assertEqual(net.bonus(z).item() > 0, idx == 0)

    def test_separate_fresh_test_and_prioritize_safety(self):
        self.assertLessEqual(STOP, DEV_FIRST)
        self.assertLessEqual(DEV_FIRST + DEV_SIZE, TEST_FIRST)
        stats = {
            "wins": 0,
            "heavy": 0,
            "deal": 0,
            "rank_gain": 0,
            "points": 1000,
            "first": 0,
            "last": 0,
            "final": 0,
        }
        trials = [{"step": k, "dev": stats.copy()} for k in [4, 8, 12]]
        trials[0]["dev"].update(heavy=1, first=100)
        trials[1]["dev"].update(first=-1, wins=999)
        self.assertEqual(select_epoch(trials), 12)
        with self.assertRaises(ValueError):
            select_epoch(trials[:-1])
