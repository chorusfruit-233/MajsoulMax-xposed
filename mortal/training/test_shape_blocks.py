import unittest

from shape_blocks import measure


class BlockRatesTest(unittest.TestCase):
    def test_pairing_and_denominators(self):
        rows = [{"hands": 100, "heavy": 1}, {"hands": 20, "heavy": 5}]
        out = measure(
            {
                "original": rows,
                "same": rows,
                "higher": [{"hands": 100, "heavy": 6}, {"hands": 20, "heavy": 6}],
            },
            1000,
        )
        self.assertEqual(set(out), {"heavy_pct", "open_pct", "silent_pct"})
        rate = out["heavy_pct"]
        self.assertEqual(rate["rates"]["original"], {"events": 6, "opportunities": 120, "pct": 5})
        self.assertEqual(rate["paired"]["same_vs_original"], {"delta": 0, "ci95": [0, 0]})
        self.assertEqual(rate["paired"]["higher_vs_same"], {"delta": 5, "ci95": [5, 5]})

    def test_missing_opportunities_excluded(self):
        data = [{"hands": 20, "free_hit": 0, "free_hands": 1}, {"hands": 20}]
        self.assertNotIn("free_deal_pct", measure({"x": data, "y": data}, 500))
        with self.assertRaises(ValueError):
            measure({"y": [{"hands": 1, "heavy": 2}]}, 200)
