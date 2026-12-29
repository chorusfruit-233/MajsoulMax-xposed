import unittest
from pathlib import Path

import numpy as np
import torch
from balance import (
    BLOCK,
    GROUP,
    REFERENCE,
    SCREEN_FIRST,
    SCREEN_SIZE,
    START,
    TEST_FIRST,
    TEST_SIZE,
    TRAIN_FIRST,
    UPDATES,
    eligible,
    jobs,
)
from balance_stats import BalanceStats
from evaluate_balance import select
from pressure import TEST_FIRST as PREVIOUS
from pressure import TEST_SIZE as PREVIOUS_SIZE
from selfplay import pack
from train import Export
from train_balance import BalanceNet, gate, quality


class TestBalance(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(541)
        self.obs = np.zeros((780, 34), np.float32)
        self.obs[[625, 631]] = 1
        self.obs[642, [10, 13, 21]] = 1
        self.obs[643, 10] = 1
        self.obs[644, 13] = 1
        self.obs[659 + 13, [12, 15]] = 1
        self.obs[609, 12] = 0.75
        self.obs[658] = 0.2
        self.obs[746, 13] = 0.6
        self.obs[763, 13] = 1
        self.mask = np.zeros(44, dtype=bool)
        self.mask[[10, 21, 35, 37]] = True

    def packed(self):
        return torch.from_numpy(pack(self.obs)[None]).float() / 255

    def test_separation_and_all_training_groups(self):
        self.assertLessEqual(PREVIOUS + PREVIOUS_SIZE, TRAIN_FIRST)
        self.assertLessEqual(TRAIN_FIRST + BLOCK * UPDATES, SCREEN_FIRST)
        self.assertLessEqual(SCREEN_FIRST + SCREEN_SIZE, TEST_FIRST)
        self.assertEqual(TEST_SIZE, 1024)
        seeds = []
        for i in range(UPDATES):
            tasks = jobs(Path("run"), i)
            self.assertEqual(len(tasks), 4)
            for model, pool, roles, seed, _, _ in tasks:
                self.assertEqual(model.stem, START if not i else f"mix{i:02}")
                for role in roles:
                    if role.startswith("mix"):
                        self.assertLessEqual(int(role[3:]), i)
                self.assertIn(REFERENCE, pool)
                seeds.extend(range(seed, seed + GROUP))
        self.assertEqual(seeds, list(range(TRAIN_FIRST, TRAIN_FIRST + UPDATES * BLOCK)))

    def test_gate_matches_rollout_and_bypass(self):
        for mode in (
            "single",
            "both",
            "none",
            "self",
            "locked",
            "kan",
            "far",
            "north",
            "win",
            "forced",
            "call",
        ):
            o, m = self.obs.copy(), self.mask.copy()
            if mode == "both":
                o[626] = 1
            if mode == "none":
                o[625] = 0
            if mode in ("self", "locked", "kan"):
                o[{"self": 646, "locked": 637, "kan": 638}[mode]] = 1
            if mode == "far":
                o[631] = 0
                o[632] = 1
            if mode in ("win", "north"):
                m[41 if mode == "win" else 38] = True
            if mode in ("forced", "call"):
                m[:] = False
                m[[10] if mode == "forced" else [39, 43]] = True
            x = torch.from_numpy(pack(o)[None]).float() / 255
            expected = mode == "single"
            self.assertEqual(eligible(o, m), expected)
            self.assertEqual(gate(x, torch.from_numpy(m[None]), torch.tensor([[o[638, 0]]])).item(), expected)

    def test_quality_counts_unseen_and_unrounded_value(self):
        def signals():
            copies, ready, wide, high = quality(self.packed())
            return tuple(int(p[0, 13]) for p in (copies, ready, wide, high))

        self.assertEqual(signals(), (5, 1, 1, 1))
        self.obs[609, 12] = 1
        self.assertEqual(signals(), (4, 1, 0, 1))
        self.obs[658] = 0.1
        self.assertEqual(signals(), (4, 1, 0, 0))
        self.obs[746, 13] = 0.01
        self.assertEqual(signals(), (4, 1, 0, 0))
        self.obs[609, 15] = 1
        self.assertEqual(signals(), (0, 0, 0, 0))

    def test_high_and_wide_must_coincide_for_joint_bonus(self):
        self.obs[609, 12] = 1
        self.obs[644, 10] = 1
        self.obs[659 + 10, [9, 11]] = 1
        self.obs[746, 10] = 0.8
        self.obs[763, 10] = 0.1
        net = BalanceNet()
        ctx, tiles = net.features(self.packed(), torch.from_numpy(self.mask[None]))
        self.assertEqual(ctx[0, 2:5].tolist(), [1.0, 1.0, 0.0])
        self.assertAlmostEqual(tiles[2].item(), 0.45, places=5)

    def test_zero_initialization_and_protected_states(self):
        model = BalanceNet()
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 403)
        self.assertFalse(any(p.requires_grad for p in model.base.parameters()))
        mask = torch.from_numpy(self.mask[None]).repeat(4, 1)
        obs = torch.from_numpy(self.obs[None]).repeat(4, 1, 1)
        obs[1, 626] = 1
        obs[2, 638] = 1
        mask[3, 41] = True
        x = self.packed()
        self.assertTrue(torch.equal(model(x, mask[:1]), model.base(x, mask[:1])))
        with torch.no_grad():
            model.head[-1].bias.fill_(1.0)
        for i in range(4):
            a = (obs[i : i + 1], mask[i : i + 1])
            b = Export(model.base)(*a)
            y = Export(model)(*a)
            if i == 0:
                self.assertGreater(y[0, 35], b[0, 35])
                self.assertGreater(y[0, 37], b[0, 37])
                self.assertEqual(y[0, 21], b[0, 21])
            else:
                self.assertTrue(torch.equal(y, b))

    def test_no_new_credit_for_weak_chase(self):
        self.obs[609, 12] = 1
        self.obs[658] = 0.1
        net = BalanceNet()
        with torch.no_grad():
            net.head[-1].bias.fill_(1.0)
        x = self.packed()
        mask = torch.from_numpy(self.mask[None])
        adj = net.offset(*net.features(x, mask))
        self.assertEqual(adj[0, 37].item(), 0)
        self.assertTrue(torch.equal(adj[0, 10], adj[0, 35]))
        self.assertGreater(adj[0, 10], 0)
        self.assertEqual(adj[0, 21], 0)

    def test_stats_discard_and_chase_denominators(self):
        s = BalanceStats()
        for a in (37, 35, 21):
            s.choice(self.obs, self.mask, a)
        self.obs[626] = 1
        s.choice(self.obs, self.mask, 37)
        self.assertEqual((s["decisions"], s["focus"], s["one_choices"]), (4, 3, 3))
        self.assertEqual((s["one_discards"], s["one_ready"], s["one_back"]), (2, 1, 1))
        for key in ("all", "strong", "high", "wide", "both_good"):
            self.assertEqual((s[key + "_offers"], s[key + "_chase"]), (3, 1))
        self.assertEqual((s["strong_taken"], s["strong_discards"]), (1, 2))

    def test_screen_prefers_safe_candidate_and_fallback(self):
        def model(first, hit):
            return {
                "measures": {
                    k: {"candidate": v}
                    for k, v in [
                        ("first_pct", first),
                        ("deal_in_pct", hit),
                        ("mean_rank", 2),
                        ("mean_points", 35000),
                    ]
                }
            }

        pairs = {
            START: model(32, 14),
            "mix04": model(39, 14.4),
            "mix08": model(35, 14.1),
            "mix12": model(36, 14.2),
        }
        offers = {k: {"free_hit": 120, "free_hands": 1000} for k in pairs}
        self.assertEqual(select(pairs, offers)[0], "mix12")
        offers["mix12"]["free_hit"] += 10
        self.assertEqual(select(pairs, offers)[0], "mix08")
        offers["mix08"]["free_hit"] += 10
        self.assertEqual(select(pairs, offers)[0], "mix04")


class TestBalanceReplay(unittest.TestCase):
    def test_no_private_opponent_tiles_in_prefix(self):
        from replay_balance import public_prefix

        event = {"type": "start_kyoku", "tehais": [["2s"] * 13, ["5sr"] * 13, ["E"] * 13]}
        log = [
            event,
            {"type": "tsumo", "actor": 0, "pai": "1p", "meta": {"q_values": [1]}},
            {"type": "dahai", "actor": 0, "pai": "1p"},
            {"type": "tsumo", "actor": 1, "pai": "P"},
        ]
        public = public_prefix(log, 1)
        self.assertEqual(public[0]["tehais"], [["?"] * 13, ["5sr"] * 13, ["?"] * 13])
        self.assertEqual([e["pai"] for e in public[1:]], ["?", "1p", "P"])
        self.assertNotIn("meta", public[1])
        self.assertEqual(log[1]["pai"], "1p")

    def test_hand_settlement_and_double_ron(self):
        from replay_balance import extract

        log = [
            {"type": "start_kyoku", "scores": [35000, 35000, 35000]},
            {"type": "dahai", "actor": 0, "pai": "5pr"},
            {"type": "hora", "actor": 1, "target": 0},
            {"type": "hora", "actor": 2, "target": 0},
            {"type": "end_kyoku"},
            {"type": "start_kyoku", "scores": [19000, 43000, 43000]},
        ]
        row = {"rank": 3, "points": 10000}
        earlier = extract(log, 0, 0, row, 1)
        self.assertEqual((earlier["action"], earlier["deal"], earlier["hand_delta"]), (35, True, -16000))
        last = extract(log[:-1], 0, 0, row, 1)
        self.assertEqual(last["hand_delta"], -25000)
