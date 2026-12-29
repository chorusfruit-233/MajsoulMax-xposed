import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from arena import KEY, counts
from compare import compare, load
from evaluate_league import FINAL_SIZE, SCREEN_SIZE
from evaluate_selfplay import BATCH
from league import (
    BLOCK,
    FINAL_FIRST,
    FROZEN,
    GROUP,
    ORIGINAL,
    SCREEN_FIRST,
    SNAPSHOTS,
    TRAIN_FIRST,
    TRAINER,
    UPDATES,
    jobs,
    lineup,
    score,
)
from train_league import schedule
from train_selfplay import pon_targets


class LeagueTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.start = {"type": "start_kyoku", "scores": [35000] * 3}

    def test_placement_deposit_and_terminal_return(self):
        events = [
            self.start,
            {"type": "reach", "actor": 2},
            {"type": "reach_accepted", "actor": 2},
            {"type": "start_kyoku", "scores": [35000, 35000, 34000]},
            {"type": "hora", "actor": 2, "target": 2},
        ]
        r, m = score(events, [31000, 31000, 43000], [1, 2, 0], [2])
        self.assertEqual(m["reach"], 1)
        self.assertEqual(m["seat_hands"], 2)
        self.assertEqual(m["wins"], 1)
        self.assertEqual(m["deal_ins"], 0)
        self.assertAlmostEqual(r[1, 2], 9 / 8 + 0.30 + 0.92 * 1.9)
        self.assertAlmostEqual(r[0, 2], -1 / 8 + 0.34 * 1.9 + 0.25 * r[1, 2])

    def test_double_ron_with_and_without_riichi(self):
        win = [{"type": "hora", "actor": 1, "target": 0}, {"type": "hora", "actor": 2, "target": 0}]
        for count in (0, 1, 2):
            events = [self.start] + [{"type": "reach_accepted", "actor": i + 1} for i in range(count)] + win
            rewards, info = score(events, [19000, 43000, 43000], [2, 0, 1], [0, 2])
            self.assertEqual(info["to_riichi"], int(count > 0))
            self.assertEqual(info["wins"], 1)
            self.assertEqual(info["deal_ins"], 1)
            self.assertEqual(info["rank3"], 1)
            self.assertEqual(info["rank2"], 1)
            self.assertAlmostEqual(rewards[0, 0], -2 - 0.46 - 0.92 * 1.9 - 0.24 * (count > 0))
            self.assertAlmostEqual(rewards[0, 1], 1 + 0.30 + 0.92)

    def test_exclude_opponents_and_reject_invalid_scores(self):
        events = [
            self.start,
            {"type": "pon", "actor": 1},
            {"type": "pon", "actor": 0},
            {"type": "reach", "actor": 2},
            {"type": "hora", "actor": 2, "target": 1},
        ]
        r, s = score(events, [35000, 30000, 40000], [1, 2, 0], [0])
        self.assertEqual(s["points"], 35000)
        self.assertEqual(s["pon"], 1)
        self.assertEqual(s["wins"] + s["deal_ins"] + s["reach"], 0)
        self.assertEqual(s["seat_hands"], 1)
        self.assertAlmostEqual(r[0, 0], -0.92)
        with self.assertRaises(ValueError):
            score(events, [35000, 30000, 41000], [1, 2, 0], [0])
        with self.assertRaises(ValueError):
            score(events, [35000, 30000, 40000], [1, 0, 2], [0])

    def test_distillation_excludes_pass_on_ron(self):
        class Fixed:
            def __call__(self, x, mask):
                self.count = len(x)
                return torch.arange(44).expand(len(x), -1).float().masked_fill(~mask, -1e8)

        fixed = Fixed()
        x = torch.ones(4, 10, 34)
        mask = torch.zeros(4, 44, dtype=torch.bool)
        mask[:, 43] = True
        mask[:2, 39] = True
        mask[1:3, 41] = True
        mask[3, 40] = True
        anchor = torch.zeros(4, 44)
        target, subset = pon_targets(fixed, x, mask, torch.ones(4, 1), anchor)
        self.assertEqual(fixed.count, 1)
        self.assertEqual(subset.tolist(), [True, False, False, False])
        self.assertTrue(torch.equal(target[1:], anchor[1:]))
        self.assertEqual(target[0].argmax().item(), 43)
        self.assertAlmostEqual(target[0].exp().sum().item(), 1)
        self.assertEqual(target[0, 41].exp().item(), 0)
        self.assertFalse(anchor.any())

    def test_pool_exposure_and_no_future_snapshot(self):
        prior = set()
        for i in range(UPDATES):
            roles = lineup(i)
            self.assertEqual(sum(r.count(TRAINER) for r in roles), 6)
            self.assertEqual(sum(r.count(ORIGINAL) for r in roles), 4)
            self.assertEqual(sum(r.count(TRAINER) == 2 for r in roles), 2)
            for players in roles:
                for k in players:
                    if k.startswith("round"):
                        self.assertIn(int(k[-2:]), SNAPSHOTS)
                        self.assertLessEqual(int(k[-2:]), i)
                    prior.add(k)
            for j, (model, pool, r, start, temp, path) in enumerate(jobs(Path("test"), i)):
                self.assertEqual(r, roles[j])
                self.assertTrue(all(k in pool for k in r if k != TRAINER))
                self.assertEqual(start, TRAIN_FIRST + BLOCK * i + GROUP * j)
                self.assertEqual(model.name, "step24.onnx" if i == 0 else f"round{i:02}.onnx")
                self.assertNotEqual(path, model)
                self.assertGreater(temp, 0)
        self.assertTrue(set(FROZEN).issubset(prior))
        self.assertIn("round12", prior)

    def test_seed_separation_and_schedule(self):
        self.assertLessEqual(TRAIN_FIRST + BLOCK * UPDATES, SCREEN_FIRST)
        self.assertLessEqual(SCREEN_FIRST + SCREEN_SIZE, FINAL_FIRST)
        self.assertEqual(FINAL_SIZE % BATCH + SCREEN_SIZE % BATCH, 0)
        self.assertTrue(np.all(np.diff([schedule(i)[1] for i in range(UPDATES)]) <= 0))
        with self.assertRaises(ValueError):
            schedule(UPDATES)

    def test_detailed_riichi_exposure_and_payment_counts(self):
        # Second winner had declared. On hand 2 two declarations expose
        # every player but only once, and the winner self-draws.
        events = [
            {"names": ["a", "b", "c"], "seed": [42, KEY]},
            self.start,
            {"type": "reach_accepted", "actor": 2},
            {"type": "hora", "actor": 1, "target": 0, "deltas": [-4000, 5000, 0]},
            {"type": "hora", "actor": 2, "target": 0, "deltas": [-8000, 0, 8000]},
            self.start,
            {"type": "reach_accepted", "actor": 0},
            {"type": "reach_accepted", "actor": 2},
            {"type": "hora", "actor": 0, "target": 0, "deltas": [6000, -2000, -2000]},
        ]
        with TemporaryDirectory() as td:
            p = Path(td) / "events.json.gz"
            with gzip.open(p, "wt") as f:
                f.writelines(json.dumps(e) + "\n" for e in events)
            out = counts(p, 42, ["a", "b", "c"], True, True)
            legacy = counts(p, 42, ["a", "b", "c"], True)
        self.assertEqual([r[:7] for r in out], legacy)
        self.assertEqual(out[0][-4:], [2, 1, 6000, 12000])
        self.assertEqual(out[1][-4:], [2, 0, 5000, 0])
        self.assertEqual(out[2][-4:], [1, 0, 8000, 0])
        self.assertEqual(sum(r[2] for r in out), 1)

    def test_defense_metrics_resample_seeds(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "test.csv"
            header = "seed,seat,rank,points,hands,wins,deal_ins,riichi,north,threat_hands,deal_to_riichi,win_points,deal_points\n"
            p.write_text(
                header
                + "".join(
                    f"{game},{i},{i + 1},35000,10,3,2,3,9,4,1,15000,9000\n"
                    for game in range(2)
                    for i in range(3)
                )
            )
            a = load(p)
            b = a.copy()
            b["deal_to_riichi"][:] = 0
            out = compare(a, b, samples=16)["measures"]
            self.assertEqual(out["deal_to_riichi_pct"]["ci95"], [-10.0, -10.0])
            self.assertEqual(out["win_points_per_hand"]["candidate"], 1500.0)
            self.assertEqual(out["deal_points_per_hand"]["baseline"], 900.0)
            p.write_text(p.read_text().replace(",4,1,", ",0,1,"))
            with self.assertRaises(ValueError):
                load(p)
