import unittest

import numpy as np
from evaluate_shape import BATCH
from shape_direct import DTYPE
from shape_transfer import FIRST, adjusted, check


def games():
    rows = np.zeros((BATCH, 3), dtype=DTYPE)
    rows["seed"] = FIRST + np.arange(BATCH)[:, None]
    rows["seat"] = [0, 1, 2]
    rows["points"] = 35000
    rows["rank"] = [1, 2, 3]
    rows["hands"] = 8
    return rows


class TransferTest(unittest.TestCase):
    def test_paired_confidence_intervals_keep_all_seats_of_the_same_wall(self):
        a = games()
        b = a.copy()
        a["wins"][:, 0] = 2
        b["wins"][:, 2] = 5
        b["rank"] = [2, 1, 3]
        paired = adjusted(a, b, repetitions=250)
        np.testing.assert_allclose(paired["first_pct"], [0, 0])
        np.testing.assert_allclose(paired["win_pct"], [12.5, 12.5])
        b["rank"][:, 0] = 1
        np.testing.assert_allclose(adjusted(a, b, 266)["first_pct"], [100 / 3, 100 / 3])

    def test_eviction_of_invalid_results(self):
        rows = games()
        check(rows, {}, FIRST)
        for name, value in (
            ("hands", 0),
            ("rank", 0),
            ("seat", 2),
            ("big_wins", 1),
            ("heavy", 1),
            ("wins", 1),
        ):
            trial = rows.copy()
            trial[name][0, 0] = value
            with self.assertRaises(AssertionError):
                check(trial, {}, FIRST)
        for field in ("seat", "seed"):
            trial = rows.copy()
            trial[field][1, 2] += 1
            with self.assertRaises(AssertionError):
                adjusted(rows, trial)

    def test_paired_rates_use_total_hand_count(self):
        a = games()
        b = games()
        a["hands"] = [6, 6, 8]
        a["wins"] = [0, 1, 1]
        b["hands"] = [7, 8, 10]
        b["wins"] = [3, 1, 1]
        np.testing.assert_allclose(adjusted(a, b, 350)["win_pct"], [10, 10])
