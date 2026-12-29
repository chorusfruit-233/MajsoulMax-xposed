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
from arena import KEY, Engine, counts, legal_actions
from compare import compare, load
from direct import summarize
from evaluate_joint import BASE
from strength import StrengthPolicy, setup
from train import C, Export, Policy, warm_start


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
                Engine(BASE, "candidate"),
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
        warm_start(old, BASE)
        wide = setup(BASE)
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
        warm_start(Policy(), BASE)
        engine = Engine(BASE, "baseline")
        obs = np.zeros((780, 34), dtype=np.float32)
        allowed = np.zeros(44, dtype=bool)
        allowed[[38, 41]] = True
        actions, _, _, _ = engine.react_batch([obs], [allowed], None)
        self.assertEqual(actions, [41])
        with self.assertRaises(ValueError):
            engine.react_batch([obs], [allowed], [obs])

    def test_riichi_north_only_permits_the_actual_draw(self):
        obs = np.zeros((780, 34), dtype=np.float32)
        obs[:2, 30] = 1  # Locked pair of Norths, as on wall 4005676.
        offered = np.zeros(44, dtype=bool)
        offered[[21, 38]] = True
        self.assertTrue(legal_actions(obs, offered)[38])
        obs[637] = 1
        obs.setflags(write=False)
        offered.setflags(write=False)
        self.assertEqual(np.flatnonzero(legal_actions(obs, offered)).tolist(), [21])
        self.assertTrue(offered[38])
        drawn = offered.copy()
        drawn[[21, 30]] = False, True
        self.assertTrue(legal_actions(obs, drawn)[38])
        drawn[38] = False
        self.assertFalse(legal_actions(obs, drawn)[38])

    def test_riichi_north_is_removed_before_onnx_and_in_returned_mask(self):
        obs = np.zeros((780, 34), dtype=np.float32)
        obs[637] = 1
        offered = np.zeros(44, dtype=bool)
        offered[[21, 38, 41]] = True

        class PreferNorth:
            def run(self, _, feeds):
                assert not feeds["mask"][0, 38]
                scores = np.zeros((1, 44), dtype=np.float32)
                scores[0, 38] = 100
                scores[0, 41] = 2
                return [scores]

        engine = Engine.__new__(Engine)
        engine.session = PreferNorth()
        engine.learned_agari = True
        engine.offers = {"tsumo": 0}
        actions, _, masks, _ = engine.react_batch([obs], [offered], None)
        self.assertEqual(actions, [41])
        self.assertEqual(np.flatnonzero(masks[0]).tolist(), [21, 41])
        self.assertTrue(offered[38])

    def test_replay_rejects_extraction_from_riichi_hand_in_any_seat(self):
        names = ["old", "old", "new"]
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "round.gz"
            for tile in ("N", "4s"):
                with gzip.open(log, "wt") as f:
                    for event in (
                        {"seed": [7, KEY], "names": names},
                        {"type": "start_kyoku"},
                        {"type": "reach_accepted", "actor": 2},
                        {"type": "tsumo", "actor": 2, "pai": tile},
                        {"type": "nukidora", "actor": 2, "pai": "N"},
                    ):
                        print(json.dumps(event), file=f)
                for defense in (False, True):
                    if tile == "N":
                        self.assertEqual(counts(log, 7, names, defense=defense)[2][4], 1)
                    else:
                        with self.assertRaisesRegex(ValueError, "held North"):
                            counts(log, 7, names, defense=defense)

    def test_double_ron_and_tsumo(self):
        names = ["old", "old", "new"]
        events = [
            {"seed": [7, KEY], "names": names},
            {"type": "start_kyoku"},
            {"type": "pon", "actor": 1, "target": 2},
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
            self.assertEqual(
                counts(log, 7, names, details=True),
                [[2, 0, 1, 0, 0, 0, 0], [2, 1, 0, 0, 0, 1, 0], [2, 2, 0, 1, 1, 0, 1]],
            )
            with self.assertRaises(ValueError):
                counts(log, 8, names)

    def test_detailed_win_rates_use_seat_hands(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.csv"
            path.write_text(
                "seed,seat,rank,points,hands,wins,deal_ins,riichi,north,pon,tsumo\n"
                "9,0,1,50000,6,3,0,1,1,4,2\n9,1,2,35000,6,2,1,1,2,1,0\n9,2,3,20000,6,1,1,2,2,2,1\n"
            )
            table = load(path)
            stats = compare(table, table, 10)["measures"]
            self.assertAlmostEqual(stats["pon_per_100_hands"]["candidate"], 700 / 18)
            self.assertAlmostEqual(stats["ron_pct"]["candidate"], 300 / 18)
            self.assertAlmostEqual(stats["tsumo_pct"]["candidate"], 300 / 18)
            self.assertAlmostEqual(stats["win_pct"]["candidate"], 600 / 18)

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
