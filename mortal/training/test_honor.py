import unittest
from unittest.mock import patch

import numpy as np
import torch
from dataset import CHANNELS
from honor_cases import route
from honor_net import WIDTH, HonorNet
from honor_rollout import SCENARIOS, validate
from train import C
from train_honor import select_epoch


def position(tile=31, delta=-0.1):
    x = np.zeros((len(CHANNELS) + 2, 34), np.uint8)
    x[C(631)] = 255
    x[C(639), tile] = 255
    x[C(23), 27] = 255
    x[C(24), 29] = 255
    x[C(520)] = 90
    x[C(521)] = 43
    x[C(728), tile] = 255
    m = np.zeros(44, bool)
    m[[39, 43]] = True
    y = np.full(44, -1e8, np.float32)
    y[[39, 43]] = (delta, 0)
    return x, m, y


class HonorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = HonorNet().eval()
        with torch.no_grad():
            cls.net.scale.fill_(32.0)
            cls.net.head[-1].bias[0] = 0.4

    def compare(self, x, m, y, expect, kan=False):
        flag = route(x, m)
        self.assertEqual(expect, flag is not None and -3 <= y[39] - y[43] < 0 and not kan)
        with torch.no_grad(), patch.object(self.net.base, "forward", return_value=torch.from_numpy(y[None])):
            a, b, c = (
                torch.from_numpy(x[None]).float() / 255,
                torch.from_numpy(m[None]),
                torch.tensor([[float(kan)]]),
            )
            base, z, gate, gap = self.net.inputs(a, b, c)
            self.assertEqual(z.shape, (1, WIDTH))
            self.assertEqual(bool(gate.item()), expect)
            new = self.net(a, b, c)
            if expect:
                self.assertTrue((new != base).nonzero().tolist() == [[0, 39]])
                self.assertEqual(new.argmax().item(), 39)
                self.assertGreaterEqual(gap.item(), -3)
            else:
                self.assertTrue(torch.equal(new, base))

    def test_only_dragons_seat_wind_or_round_wind(self):
        for t in range(34):
            with self.subTest(tile=t):
                self.compare(*position(t), t in (27, 29, 31, 32, 33))
        x, m, y = position(28)
        x[C(23), 27] = 0
        x[C(23), 28] = 255
        self.compare(x, m, y, True)
        x[C(13)] = 255
        self.compare(x, m, y, False)

    def test_only_pon_and_pass(self):
        for i in range(44):
            x, m, y = position()
            m[i] = not m[i]
            self.compare(x, m, y, False)
        self.compare(*position(delta=-3), True)
        for delta in (0, 0.1, -3.1):
            self.compare(*position(delta=delta), False)
        self.compare(*position(), False, kan=True)

    def test_no_call_under_pressure_or_in_closed_tenpai(self):
        for i in (622, 623, 625, 626, 629, 630, 637, 571, 591):
            x, m, y = position()
            x[C(i)] = 255
            self.compare(x, m, y, False)
        x, m, y = position()
        x[C(520)] = 89
        self.compare(x, m, y, False)
        x, m, y = position()
        x[C(631)] = 0
        self.compare(x, m, y, False)

    def test_far_hand_without_dora_or_improvement_keeps_pass(self):
        x, m, y = position()
        x[C(631)] = 0
        x[C(633)] = 255
        x[C(521)] = 0
        x[C(728)] = 0
        with torch.no_grad(), patch.object(self.net.base, "forward", return_value=torch.from_numpy(y[None])):
            result = self.net(torch.from_numpy(x[None]).float() / 255, torch.from_numpy(m[None]))
            self.assertTrue(torch.equal(result, torch.from_numpy(y[None])))

    def test_reject_incomplete_training(self):
        with self.assertRaises(ValueError):
            select_epoch([])

    def test_check_original_pass_and_disallow_future_riichi_after_pon(self):
        y = np.zeros((1, SCENARIOS, 2, 14), np.int32)
        y[..., :3] = 35000
        y[:, :, 1, 9] = 1
        hist = y[:, 0, 0, :7].copy()
        choices = [{"old": 43, "mask": [39, 43]}]
        validate("hands", y, choices, hist)
        y[0, 0, 1, 6] = 1
        with self.assertRaises(AssertionError):
            validate("hands", y, choices, hist)
        y[0, 0, 1, 6] = 0
        y[0, 0, 0, 4] = 1
        with self.assertRaises(AssertionError):
            validate("hands", y, choices, hist)
