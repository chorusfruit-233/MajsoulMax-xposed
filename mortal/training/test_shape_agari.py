import tempfile
import unittest
from pathlib import Path

from compare import load
from shape_agari import replace_batch, replay_ids

CONTROL = {"ron": 1, "tsumo": 1, "declined_ron": 0, "declined_tsumo": 0, "all_deals": 1}
CSV = """seed,seat,rank,points,hands,wins,deal_ins,riichi,north
20,0,1,40000,7,1,0,0,0
20,1,2,35000,7,1,1,0,0
20,2,3,30000,7,0,0,0,0
"""


def original():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "seats.csv"
        f.write_text(CSV)
        return load(f)


class OptionalWinsTest(unittest.TestCase):
    def test_all_declines_and_one_negative_control(self):
        ron = dict(CONTROL, would_decline_ron=1)
        tsumo = dict(CONTROL, would_decline_tsumo=1)
        self.assertEqual(replay_ids([ron, CONTROL, tsumo, CONTROL]), [0, 1, 2])
        self.assertEqual(replay_ids([tsumo, ron]), [0, 1])
        self.assertEqual(replay_ids([CONTROL, CONTROL]), [0])

    def test_control_cannot_change_and_seeds_must_match(self):
        table = original()
        replace_batch(table, CONTROL, {"offers": CONTROL, "csv": CSV})
        for altered in (CSV.replace("40000", "40100"), CSV.replace("20,", "21,")):
            with self.assertRaises(AssertionError):
                replace_batch(table, CONTROL, {"offers": CONTROL, "csv": altered})

    def test_substitute_only_after_a_decline(self):
        table = original()
        prior = dict(CONTROL, would_decline_ron=1)
        data = {"offers": dict(prior, declined_ron=1), "csv": CSV.replace("40000,7,1", "31000,7,0")}
        replace_batch(table, prior, data)
        self.assertEqual(table["wins"].sum(), 1)
        self.assertEqual(table["points"][0, 0], 31000)
        with self.assertRaises(AssertionError):
            replace_batch(original(), prior, {"offers": CONTROL, "csv": CSV})
