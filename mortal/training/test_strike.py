"""Boundary and label tests for the watch04 continuation."""

import unittest

import numpy as np
from dataset import CHANNELS
from strike import SOURCE, SPLIT, STOP, TEST_FIRST, select_epoch
from strike_cases import route
from train_strike import targets


class TestStrike(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((len(CHANNELS) + 2, 34), np.uint8)
        self.y = np.full(44, -1e8, np.float32)
        self.y[[10, 12, 37]] = [1, 2, 1.5]
        self.x[CHANNELS.index(630)] = 255
        self.x[CHANNELS.index(658)] = 68
        for i in (642, 643, 645):
            self.x[CHANNELS.index(i), 12] = 255
        for i in (746, 763):
            self.x[CHANNELS.index(i), 12] = 100
        self.x[-2, 12] = 15

    def plan(self, after=12):
        return route(self.x, self.y > -1e8, self.y, after)

    def test_same_tile_legal_yaku_and_thresholds(self):
        self.assertEqual(self.plan()["estimate"], 8000)
        self.assertEqual(self.plan()["copies"], 5)
        self.assertEqual(self.plan()["plan"], "declare")
        self.assertIsNone(self.plan(10))
        self.x[CHANNELS.index(625)] = 255
        self.assertEqual(self.plan()["plan"], "chase")
        self.y[37] = 6
        self.assertEqual(self.plan()["hi"], 12)
        self.assertEqual(self.plan()["plan"], "dama")
        self.y[37] = 7.01
        self.assertIsNone(self.plan())
        self.y[37] = 2.2
        for row, amt in ((658, 67), (645, 0), (763, 99), (-2, 12)):
            idx = CHANNELS.index(row) if row > 0 else -2
            original = self.x[idx].copy()
            self.x[idx] = amt
            self.assertIsNone(self.plan())
            self.x[idx] = original

    def test_protected_guards(self):
        for row in (629, 637, 646, 571, 591):
            idx = CHANNELS.index(row)
            self.x[idx] = 255
            self.assertIsNone(self.plan())
            self.x[idx] = 0
        for action in range(38, 44):
            self.y[action] = 0
            self.assertIsNone(self.plan())
            self.y[action] = -1e8
        self.x[CHANNELS.index(23), 28] = 255
        self.x[CHANNELS.index(13)] = 255
        self.assertIsNone(self.plan())
        self.x[CHANNELS.index(13)] = 0
        self.x[CHANNELS.index(625)] = 255
        self.x[CHANNELS.index(626)] = 255
        self.assertIsNone(self.plan())

    def test_require_riichi_river_for_different_tile(self):
        self.y[37] = -1e8
        self.y[10] = 3
        self.assertEqual(self.plan()["plan"], "ready")
        self.x[CHANNELS.index(626)] = 255
        self.assertIsNone(self.plan())
        self.x[CHANNELS.index(539), 12] = 255
        self.assertEqual(self.plan()["hi"], 12)
        self.x[CHANNELS.index(642), 10] = 255
        self.x[CHANNELS.index(643), 10] = 255
        self.x[-2, 10] = 9
        self.x[CHANNELS.index(746), 10] = 97
        self.assertIsNone(self.plan())

    def test_tie_broken_by_starting_seat_at_actual_match_end(self):
        matches = np.zeros((2, 2, 11), np.int32)
        matches[:, 0, :3] = [35000] * 3
        matches[:, 1, :3] = [34000, 36000, 35000]
        rows = [{"seat": i, "prefix": [{"scores": [35000] * 3}]} for i in (0, 1)]
        y = np.zeros((2, 16, 2, 9), np.int32)
        y[:, :, :, :3] = 35000
        target, delta = targets(rows, y, matches)
        np.testing.assert_array_equal(target[:, -2:].numpy(), [[-1, 1], [1, 0]])
        self.assertTrue((delta["rank_gain"] == 0).all())

    def test_guard_before_gain(self):
        self.assertTrue(SOURCE < SPLIT < STOP <= TEST_FIRST)
        history = [
            {
                "step": i,
                "dev": {
                    "first": 1,
                    "last": 0,
                    "deal": 0,
                    "heavy": 0,
                    "wins": 2,
                    "points": 100,
                    "rank_gain": 0,
                },
            }
            for i in (4, 8, 12)
        ]
        history[0]["dev"].update(heavy=1, first=20, wins=200)
        history[1]["dev"].update(first=0, wins=60)
        self.assertEqual(select_epoch(history), 12)
        with self.assertRaises(ValueError):
            select_epoch(history[:-1])
