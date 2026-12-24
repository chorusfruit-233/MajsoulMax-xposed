"""Regression tests for the optional training/evaluation tools."""

import gzip
import json
import os
import tempfile
import unittest
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from arena import KEY, Engine, counts
from compare import compare, load
from direct import summarize
from strength import StrengthPolicy, setup
from train import C, Export, Policy, warm_start

SHIPPED = Path(__file__).resolve().parents[1] / "sanma.onnx"


class EvaluationTest(unittest.TestCase):
    def test_direct_requires_all_six_orders(self):
        players = ["old", "continued", "new"]
        games = [(15, seats, (50000, 35000, 20000), (0, 1, 2)) for seats in permutations(players)]
        result = summarize(games, players, range(15, 16))
        for player in players:
            self.assertEqual(result["metrics"][player]["mean_rank"], 2)
        self.assertEqual(result["candidate_minus"]["old"]["mean_rank"]["ci95"], [0, 0])
        with self.assertRaises(ValueError):
            summarize(games[:-1], players, range(15, 16))
        with self.assertRaises(ValueError):
            summarize(games + games[:1], players, range(15, 16))

    @unittest.skipUnless(os.getenv("SANMA_TEST14"), "Requires the original test.14 checkpoint")
    def test_pao_tsumo_conserves_points(self):
        from libriichi.arena import OneVsTwo

        # A dealer tsumo after three pon calls for daisangen at two honba.
        with tempfile.TemporaryDirectory() as folder:
            arena = OneVsTwo(disable_progress_bar=True, log_dir=folder)
            games = arena.py_vs_py_detailed(
                Engine(SHIPPED, "candidate"),
                Engine(os.environ["SANMA_TEST14"], "baseline"),
                (20296, KEY),
                1,
            )
            self.assertEqual(games[2][4], [21850, -17750, 100900])
            with gzip.open(Path(folder) / f"20296_{KEY}_c.json.gz", "rt") as log:
                wins = [e for e in map(json.loads, log) if e["type"] == "hora"]
            self.assertEqual(wins[-1]["deltas"], [0, -48600, 48600])

    def test_expansion_preserves_initial_scores(self):
        old = Policy()
        warm_start(old, SHIPPED)
        wide = setup(SHIPPED)
        with torch.no_grad():
            obs = torch.rand(1, 780, 34)
            legal = torch.ones(1, 44, dtype=torch.bool)
            torch.testing.assert_close(Export(old)(obs, legal), Export(wide)(obs, legal))

    def test_suji_stays_in_suit_and_genbutsu_is_seat_specific(self):
        model = StrengthPolicy()
        obs = torch.zeros(1, 104, 34)
        obs[0, C(532), 12] = 1  # First opponent discarded 4p.
        obs[0, C(539), 15] = 1  # Second opponent discarded 7p.
        obs[0, C(622)] = 1  # Only the first opponent has declared.
        x = model.features(torch.zeros(1, 27, 0), obs)
        self.assertEqual(float(x[0, 2, 8]), 1)  # 1p
        self.assertEqual(float(x[0, 8, 8]), 1)  # 7p
        self.assertEqual(float(x[0, 5, 6]), 1)  # 4p
        self.assertEqual(float(x[0, 8, 7]), 0)
        self.assertEqual(float(x[0, :, 8].sum()), 2)

    def test_shipped_weights_and_mandatory_win(self):
        # warm_start validates full scores against the deployed ONNX graph.
        warm_start(Policy(), SHIPPED)
        engine = Engine(SHIPPED, "baseline")
        obs = np.zeros((780, 34), dtype=np.float32)
        allowed = np.zeros(44, dtype=bool)
        allowed[[38, 41]] = True
        actions, _, _, _ = engine.react_batch([obs], [allowed], None)
        self.assertEqual(actions, [41])
        with self.assertRaises(ValueError):
            engine.react_batch([obs], [allowed], [obs])

    def test_double_ron_and_tsumo(self):
        names = ["old", "old", "new"]
        events = [
            {"seed": [7, KEY], "names": names},
            {"type": "start_kyoku"},
            {"type": "hora", "actor": 1, "target": 0},
            {"type": "hora", "actor": 2, "target": 0},
            {"type": "start_kyoku"},
            {"type": "nukidora", "actor": 2},
            {"type": "reach", "actor": 2},
            {"type": "hora", "actor": 2, "target": 2},
        ]
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "round.gz"
            with gzip.open(log, "wt") as f:
                for event in events:
                    print(json.dumps(event), file=f)
            self.assertEqual(counts(log, 7, names), [[2, 0, 1, 0, 0], [2, 1, 0, 0, 0], [2, 2, 0, 1, 1]])
            with self.assertRaises(ValueError):
                counts(log, 8, names)

    def test_paired_seed_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.csv"
            path.write_text(
                "seed,seat,rank,points,hands,wins,deal_ins,riichi,north\n"
                "9,0,1,50000,6,3,0,1,1\n9,1,2,35000,6,2,1,1,2\n9,2,3,20000,6,1,1,2,2\n"
            )
            old = load(path)
            self.assertEqual(compare(old, old, 50)["measures"]["win_pct"]["ci95"], [0, 0])
            new = old.copy()
            new["rank"][0, 1] = 1
            new["hands"][0, 1] = 12
            result = compare(old, new, 50)
            self.assertEqual(result["first_gained"], 1)
            self.assertAlmostEqual(result["measures"]["first_pct"]["delta"], 100 / 3)
            self.assertAlmostEqual(result["measures"]["win_pct"]["candidate"], 25.0)
            self.assertRaises(ValueError, compare, new, old, 50)
            mirrored = compare(new, old, 50, paired_challengers=True)
            self.assertEqual(mirrored["unique_hanchans"], 6)
            self.assertAlmostEqual(mirrored["measures"]["first_pct"]["delta"], -100 / 3)
            new["seed"] += 1
            with self.assertRaises(ValueError):
                compare(old, new, 50)
            path.write_text(path.read_text().rsplit("\n", 2)[0] + "\n")
            with self.assertRaises(ValueError):
                load(path)


if __name__ == "__main__":
    unittest.main()
