"""Regression coverage for the joint policy, safe discard gate and paired labels."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from dataset import CHANNELS
from shape_equity import terminal
from shape_net import HIDDEN, MEMBERS, ShapeNet, head
from shape_options import MAX_GAP, route
from shape_rollout import SCENARIOS, validate
from train import C
from train_shape import SNAPSHOTS, fuse, select_epoch


def example():
    x = np.zeros((len(CHANNELS) + 2, 34), np.uint8)
    x[C(631)] = 255
    x[C(520)] = 128
    x[C(643), [10, 13]] = 255
    x[-2, [10, 13]] = 24
    x[C(746), [10, 13]] = (20, 23)
    x[C(729), [10, 13]] = (124, 116)
    x[C(763), [10, 13]] = (240, 216)
    y = np.full(44, -1e8, np.float32)
    y[10], y[13] = 0, -MAX_GAP
    return x, y > -1e8, y


class GateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = ShapeNet().eval()

    def both(self, x, m, y, expected=None, kan=False):
        result = route(x, m, y, kan)
        with (
            torch.no_grad(),
            patch.object(self.net.base, "forward", return_value=torch.tensor(y).view(1, 44)),
        ):
            _, _, active, old, alt, _ = self.net.inputs(
                torch.tensor(x[None]).float() / 255,
                torch.tensor(m[None]),
                torch.tensor([[kan]], dtype=torch.float),
            )
        self.assertEqual(bool(active.item()), expected is not None)
        if expected is None:
            self.assertIsNone(result)
        else:
            self.assertEqual(alt.item(), expected)
            self.assertEqual(old.item(), int(y.argmax()))
            self.assertEqual((result["lo"], result["hi"]), (old.item(), expected))

    def test_quantized_edges_and_red_five(self):
        x, m, y = example()
        self.both(x, m, y, 13)
        y[13] -= 0.0001
        self.both(x, m, y)
        y[35] = -MAX_GAP
        m[35] = True
        self.both(x, m, y, 35)
        x[C(763), 13] -= 1
        self.both(x, m, y)
        x[C(729), 13] = 134
        x[C(763), 13] = 230
        self.both(x, m, y, 35)
        x[C(763), [10, 13]] = (200, 216)
        x[C(746), 13] = 19
        self.both(x, m, y, 35)

    def test_no_special_actions_or_reopening_tenpai(self):
        for action in range(37, 44):
            x, m, y = example()
            m[action] = True
            self.both(x, m, y)
        for row in (629, 637, 646, 571, 591):
            x, m, y = example()
            x[C(row)] = 255
            self.both(x, m, y)
        x, m, y = example()
        self.both(x, m, y, kan=True)
        x[C(644), 10] = 255
        self.both(x, m, y)
        x[C(644), [10, 13]] = (0, 255)
        self.both(x, m, y)
        x[C(645), 13] = 255
        self.both(x, m, y, 13)
        x[-2, 13] = 0
        self.both(x, m, y)

    def test_threats_and_south_lead(self):
        for riichi, river in ((625, 532), (626, 539)):
            x, m, y = example()
            x[C(riichi)] = 255
            self.both(x, m, y)
            x[C(river), 13] = 255
            self.both(x, m, y, 13)
            x[C(625)] = x[C(626)] = 255
            self.both(x, m, y)
        x, m, y = example()
        x[C(13)] = 255
        x[C(23), 28] = 255
        self.both(x, m, y)
        x[C(13)] = 0
        self.both(x, m, y, 13)
        x[C(520)] = 63
        self.both(x, m, y)

    def test_new_risk_to_either_quiet_opponent(self):
        net = ShapeNet().eval()
        with torch.no_grad():
            net.head[-1].bias[0] = 0.1
            net.scale.fill_(10)
            feats = torch.zeros(6, 64)
            feats[:, 6] = 0.65
            feats[1:3, 53] = 0.6
            feats[2, 44] = 1
            feats[3:5, 63] = 0.6
            feats[4, 54] = 1
            feats[5, 6] = 0.3
            feats[5, 53] = 0.6
            self.assertEqual(net.bonus(feats).flatten().tolist(), [1, 1, 0, 1, 0, 0])


class OutcomeTest(unittest.TestCase):
    def test_end_condition_handles_renchan_ties_and_aborts(self):
        scores = torch.tensor(
            [
                [35000, 35000, 35000],
                [35000, 35000, 35000],
                [32000, 34000, 39000],
                [32000, 34000, 39000],
                [32000, 34000, 39000],
                [32000, -100, 73100],
            ]
        )
        end = terminal(
            torch.tensor([5, 5, 5, 5, 4, 0]),
            scores,
            torch.tensor([True, False, True, True, False, False]),
            torch.tensor([False, False, False, True, False, False]),
        )
        self.assertEqual(end.tolist(), [False, True, True, False, False, True])

    def test_reject_impossible_wait_or_unpaired_outcome(self):
        y = np.zeros((1, SCENARIOS, 2, 14), np.int32)
        y[..., :3] = 35000
        y[..., 9:] = [3, 1, 2, 6, 2]
        reference = y[:, 0, 0, :7].copy()
        validate(y, reference)
        y[0, 4, 1, 12] = 9
        with self.assertRaises(AssertionError):
            validate(y, reference)
        y[0, 4, 1, 12] = 6
        y[0, 0, 0, :2] = [34900, 35100]
        with self.assertRaises(AssertionError):
            validate(y, reference)

    def test_fused_network_matches_all_members(self):
        members = [head(HIDDEN) for _ in range(MEMBERS)]
        for m in members:
            torch.nn.init.normal_(m[-1].weight)
            torch.nn.init.normal_(m[-1].bias)
        combined = head(HIDDEN * MEMBERS)
        fuse(combined, members)
        x = torch.randn(33, 64)
        torch.testing.assert_close(combined(x), torch.stack([m(x) for m in members]).mean(0))

    def test_unsafe_epoch_does_not_win_by_win_rate_alone(self):
        keys = [
            "first",
            "last",
            "expected_first",
            "expected_last",
            "wins",
            "deal",
            "heavy",
            "points",
            "rank_gain",
            "live",
            "wide",
            "early",
        ]
        rows = [{"step": s, "dev": dict.fromkeys(keys, 0)} for s in SNAPSHOTS]
        rows[1]["dev"].update(wins=10, first=1)
        rows[2]["dev"].update(wins=200, first=10, heavy=2)
        self.assertEqual(select_epoch(rows), SNAPSHOTS[1])
        with self.assertRaises(ValueError):
            select_epoch(rows[:-1])


if __name__ == "__main__":
    unittest.main()
