import unittest

import numpy as np
import torch
from analyze_south import breakdown, first_change, rank
from selfplay import pack
from south_cases import (
    SNAPSHOTS,
    SOURCE,
    SPLIT,
    STOP,
    TEST_FIRST,
    profile,
    rank_candidates,
    route,
    select,
)
from south_net import CAP, WIDTH, SouthNet
from train_south import targets


class TestSouth(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6155)
        torch.set_num_threads(1)
        self.obs = np.zeros((780, 34), np.float32)
        self.obs[23, 28] = 1
        self.obs[[625, 631, 647]] = 1
        self.obs[642, [13, 14]] = 1
        self.obs[[644, 645], 13] = 1
        self.obs[659 + 13, 20] = 1
        self.obs[532, 14] = 1
        self.mask = np.zeros(44, bool)
        self.mask[[13, 14, 37]] = True
        self.y = np.full(44, -1e8, np.float32)
        self.y[[13, 14, 37]] = [1, 0, 2]

    def choice(self):
        return route(self.obs, self.mask, self.y)

    def test_reach_routes(self):
        self.assertEqual(self.choice(), ("chase", 13, 37))
        self.obs[625] = 0
        self.assertEqual(self.choice(), ("first", 13, 37))
        self.obs[625] = 1
        self.y[14] = 3
        self.assertEqual(self.choice(), ("contest", 14, 37))
        self.obs[532, 14] = 0
        self.assertIsNone(self.choice())

    def test_only_south_if_no_special_action(self):
        for channel in (626, 637, 638, 646):
            self.obs[channel] = 1
            self.assertIsNone(self.choice())
            self.obs[channel] = 0
        for slot in range(38, 44):
            self.mask[slot] = True
            self.assertIsNone(self.choice())
            self.mask[slot] = False
        self.obs[23, 28] = 0
        self.assertIsNone(self.choice())

    def test_yaku_and_live_required(self):
        self.obs[645, 13] = 0
        self.assertIsNone(self.choice())
        self.obs[645, 13] = 1
        self.obs[609, 20] = 1
        self.assertIsNone(self.choice())

    def test_fold_has_to_break_shape(self):
        self.mask[37] = False
        self.y[37] = -1e8
        self.assertEqual(self.choice(), ("tenpai", 14, 13))
        self.obs[643, 14] = 1
        self.assertIsNone(self.choice())
        self.obs[643, 14] = 0
        self.obs[644, 13] = 0
        self.obs[643, 13] = 1
        self.assertEqual(self.choice(), ("one", 14, 13))
        self.y[14] = -2
        self.assertIsNone(self.choice())

    def test_red_five_maps_to_five(self):
        self.mask[13] = False
        self.mask[35] = True
        self.y[13] = -1e8
        self.y[35] = 1
        self.assertEqual(self.choice(), ("chase", 35, 37))

    def test_profile(self):
        self.obs[658] = 0.5
        self.obs[746, 13] = 0.7
        self.obs[763, 13] = 1
        self.assertEqual(profile(self.obs, 13), {"risk": True, "high": True, "wide": False})
        self.obs[659 + 13, 21] = 1
        self.assertTrue(profile(self.obs, 13)["wide"])
        self.obs[532, 13] = 1
        self.assertFalse(profile(self.obs, 13)["risk"])

    def test_frozen_and_cap(self):
        net = SouthNet().eval()
        net.scale.fill_(15)
        with torch.no_grad():
            net.head[-1].bias[0] = 1
            adj = net.adjustment(torch.zeros(2, WIDTH), torch.tensor([[True], [False]]))
            torch.testing.assert_close(adj, torch.tensor([[0.0], [CAP]]))
            x = torch.from_numpy(pack(self.obs)[None]).float() / 255
            mask = torch.from_numpy(self.mask[None])
            assert torch.equal(net(x, mask, torch.ones(1, 1)), net.base(x, mask, torch.ones(1, 1)))

    def test_tiebreak_and_targets(self):
        self.assertEqual(rank([35000] * 3, 2), 3)
        records = [{"seat": 1}, {"seat": 0}]
        a = np.zeros((2, 2, 11), np.int32)
        a[0, 0, :3] = [35000] * 3
        a[0, 1, :3] = [34000, 36000, 35000]
        a[1, 0, :3] = [35000] * 3
        a[1, 1, :3] = [34000, 36000, 35000]
        _, m = targets(records, a)
        np.testing.assert_array_equal(m["first"], [1, -1])
        np.testing.assert_array_equal(m["last"], [0, 1])
        np.testing.assert_array_equal(m["points"], [1000, -1000])

    def test_sampling_and_selection(self):
        self.assertTrue(SOURCE < SPLIT < STOP <= TEST_FIRST)
        data = [{"seed": SOURCE, "seat": 0, "round": 5, "honba": i // 3, "index": i} for i in range(9)]
        ids = select(data)
        self.assertEqual([data[i]["honba"] for i in ids], [0, 1, 2])
        self.assertEqual(ids, select([{**d, "result": x} for x, d in enumerate(data)]))
        hist = [{"step": step, "dev": {"first_net": 1, "last_net": 1, "points_net": 0}} for step in SNAPSHOTS]
        self.assertEqual(rank_candidates(hist), 4)
        hist[1]["dev"]["last_net"] = 0
        self.assertEqual(rank_candidates(hist), 8)
        hist[2]["dev"]["first_net"] = 2
        self.assertEqual(rank_candidates(hist), 12)
        with self.assertRaises(ValueError):
            rank_candidates(hist[:2])

    def test_replay_must_match(self):
        start = {"type": "start_kyoku", "tehais": [["?"] * 13] * 3}
        old = [start, {"type": "dahai", "actor": 1, "pai": "5p"}]
        new = [start, {"type": "reach", "actor": 1}, old[1]]
        case = {"prefix": [start], "old": 13, "new": 37, "after": 13}
        self.assertEqual(first_change(old, new, 1, [case]), 0)
        with self.assertRaises(AssertionError):
            first_change(old, new, 1, [])
        self.assertEqual(breakdown([])["all"]["n"], 0)
