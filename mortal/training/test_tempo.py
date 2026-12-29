import unittest

import numpy as np
import torch
from dataset import CHANNELS
from south_cases import select
from tempo import SNAPSHOTS, SOURCE, SPLIT, STOP, TEST_FIRST, select_epoch
from tempo_cases import MAX_GAP, recorded, route, settlement
from tempo_net import WIDTH, TempoNet
from tempo_rollout import SCENARIOS, samples
from train_tempo import targets


class TestTempo(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((len(CHANNELS) + 2, 34), np.uint8)
        self.y = np.full(44, -1e8, np.float32)
        self.y[[9, 13, 16]] = [2.0, 1.0, 0.5]
        self.mask = self.y > -1e8
        self.idx = CHANNELS.index
        self.x[self.idx(631)] = 255
        self.x[self.idx(520)] = 120
        self.x[self.idx(643), [9, 13, 16]] = 255
        self.x[self.idx(642), [9, 13, 16]] = 255
        self.x[self.idx(746), [9, 13, 16]] = [48, 68, 61]
        self.x[self.idx(763), [9, 13, 16]] = [150, 120, 100]
        self.x[-2, [9, 13, 16]] = 36

    def pick(self):
        return route(self.x, self.mask, self.y)

    def test_value_floor_and_improvement(self):
        self.assertEqual(self.pick()["hi"], 13)
        self.x[self.idx(763), 13] = 119
        self.assertIsNone(self.pick())
        self.x[self.idx(763), 13] = 128
        self.x[self.idx(746), 13] = 51
        self.assertIsNone(self.pick())
        self.x[self.idx(746), 13] = 52
        self.assertEqual(self.pick()["hi"], 13)
        self.y[13] = self.y[9] - MAX_GAP - 0.01
        self.assertIsNone(self.pick())

    def test_red_and_ties(self):
        self.mask[13] = False
        self.mask[35] = True
        self.y[13] = -1e8
        self.y[35] = 1
        self.assertEqual(self.pick()["hi"], 35)
        self.x[self.idx(746), 16] = 68
        self.x[self.idx(763), 16] = 121
        self.assertEqual(self.pick()["hi"], 16)

    def test_require_genbutsu(self):
        self.x[self.idx(625)] = 255
        self.x[self.idx(539), 13] = 255
        self.assertIsNone(self.pick())
        self.x[self.idx(532), 13] = 255
        self.assertTrue(self.pick()["river"])
        self.x[self.idx(626)] = 255
        self.assertIsNone(self.pick())

    def test_wide_value_and_yaku(self):
        self.x[self.idx(644), [9, 13]] = 255
        self.assertIsNone(self.pick())
        self.x[self.idx(645), 13] = 255
        self.assertEqual(self.pick()["plan"], "ready")
        self.x[self.idx(658)] = 128
        self.assertIsNone(self.pick())
        self.x[self.idx(658)] = 0
        self.x[-2, 13] = 0
        self.assertIsNone(self.pick())

    def test_do_not_leave_tenpai(self):
        self.x[self.idx(644), 9] = 255
        self.assertIsNone(self.pick())

    def test_protected_states(self):
        for k in range(37, 44):
            self.mask[k] = True
            self.assertIsNone(self.pick())
            self.mask[k] = False
        for k in (637, 646, 571, 591):
            self.x[self.idx(k)] = 255
            self.assertIsNone(self.pick())
            self.x[self.idx(k)] = 0
        self.x[self.idx(23), 28] = 255
        self.x[self.idx(13)] = 255
        self.assertIsNone(self.pick())
        self.x[self.idx(13)] = 0
        self.assertIsNotNone(self.pick())
        self.x[self.idx(520)] = 63
        self.assertIsNone(self.pick())
        self.assertIsNone(route(self.x, self.mask, self.y, True))

    def test_log_filter(self):
        d = {"mask_bits": 1 << 13 | 1 << 9, "q_values": [3, 1], "shanten": 1}
        self.assertEqual(recorded(d).argmax(), 9)
        self.assertIsNone(recorded({**d, "shanten": 2}))
        self.assertIsNone(recorded({**d, "q_values": [4, 1]}))

    def test_training_signal(self):
        y = np.zeros((1, 2, 2, 9), dtype=np.int32)
        y[..., 0:3] = 35000
        y[0, 0, 1, :3] = [31000, 39000, 35000]
        y[0, 0, 1, 4] = 1
        y[0, 1, 0, 5] = 1
        t, _ = targets([{"seat": 1}], y)
        torch.testing.assert_close(t, torch.tensor([[0.5, -0.5, 0.2, 0.5]]))
        hand = [
            {"type": "start_kyoku", "scores": [35000] * 3},
            {"type": "reach_accepted", "actor": 1},
            {"type": "hora", "actor": 0, "target": 1, "deltas": [3000, -2000, 0]},
        ]
        self.assertEqual(settlement(hand, 1), [38000, 32000, 35000, 0, 0, 1, 1])

    def test_pairing(self):
        self.assertTrue(SOURCE < SPLIT < STOP <= TEST_FIRST)
        d = {
            "seed": SOURCE,
            "seat": 2,
            "round": 3,
            "honba": 0,
            "kyotaku": 0,
            "scores": [35000] * 3,
            "prefix": [],
            "lo": 9,
            "hi": 13,
            "index": 4,
        }
        self.assertEqual(len(select([d, {**d, "index": 9}])), 1)
        a = samples(7, d)
        self.assertEqual(len(a), SCENARIOS * 2)
        for l, r in zip(a[::2], a[1::2], strict=True):
            self.assertEqual(l[:8], r[:8])
            self.assertEqual(l[-1], r[-1])
            self.assertNotEqual(l[8], r[8])
        self.assertEqual(len({t[-1] for t in a}), SCENARIOS)
        self.assertEqual(a[0][-1], 0)

    def test_bonus_and_selection(self):
        model = TempoNet().eval()
        model.scale.fill_(36)
        with torch.no_grad():
            z = torch.zeros(1, WIDTH)
            model.head[-1].bias[0] = 1
            self.assertAlmostEqual(float(model.bonus(z)), MAX_GAP + 0.01, places=5)
            model.head[-1].bias[1] = 1
            self.assertEqual(float(model.bonus(z)), 0)
        history = [
            {"step": s, "dev": {"wins": 5, "deal": 0, "points": 1500, "rank_gain": 1}} for s in SNAPSHOTS
        ]
        self.assertEqual(select_epoch(history), 4)
        history[2]["dev"].update(wins=18, deal=2)
        history[1]["dev"]["wins"] = 6
        self.assertEqual(select_epoch(history), 8)
        with self.assertRaises(ValueError):
            select_epoch(history[:1])

    def test_stable_export_preserves_discrete_inputs(self):
        from train import Export

        class Capture(torch.nn.Module):
            def forward(self, x, mask):
                return x[:, -2:]

        g = torch.Generator().manual_seed(271227)
        sample = torch.zeros((1, 780, 34))
        model = Capture()
        wrapper = Export(model)
        mask = torch.ones((1, 44), dtype=torch.bool)
        for _ in range(32):
            sample[:, 659:727] = torch.randint(0, 2, (1, 68, 34), generator=g)
            sample[:, 609] = torch.randint(0, 5, (1, 34), generator=g).float() / 4
            model.stable_live_sum = False
            original = wrapper(sample, mask)
            model.stable_live_sum = True
            self.assertTrue(torch.equal(wrapper(sample, mask), original))
