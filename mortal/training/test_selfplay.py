import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from dataset import CHANNELS
from evaluate_selfplay import BATCH, CHECKPOINTS, FINAL_SIZE, SCREEN_SIZE, choose
from selfplay import (
    FINAL_FIRST,
    SCREEN_FIRST,
    TRAIN_FIRST,
    Player,
    pack,
    probabilities,
    read_game,
)
from train import C, Export, Policy
from train_selfplay import SIZE, UPDATES, WORKERS, PlayerNet, advantages, step


class SelfPlayTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6155)
        torch.set_num_threads(1)

    def test_separate_wall_ranges_and_selection(self):
        self.assertLessEqual(TRAIN_FIRST + WORKERS * SIZE * UPDATES, SCREEN_FIRST)
        self.assertLessEqual(SCREEN_FIRST + SCREEN_SIZE, FINAL_FIRST)
        self.assertEqual(SCREEN_SIZE % BATCH, 0)
        self.assertEqual(FINAL_SIZE % BATCH, 0)
        self.assertEqual(max(CHECKPOINTS), UPDATES)

        def metrics(first, rank, pts):
            return {
                k: {"candidate": v}
                for k, v in zip(("first_pct", "mean_rank", "mean_points"), (first, rank, pts), strict=True)
            }

        data = {
            "a": metrics(30, 1.95, 39850),
            "b": metrics(31, 2.1, 31000),
            "c": metrics(31, 2.0, 32000),
            "d": metrics(31, 2.0, 33000),
        }
        self.assertEqual(choose(data), "d")

    def test_rollout_probabilities(self):
        q = np.array([50.0, 2.0, 1.0, -100.0])
        mask = np.array([False, True, True, False])
        p = probabilities(q, mask, 0.5)
        self.assertEqual(p[0] + p[3], 0)
        self.assertAlmostEqual(p[1] / p[2], np.exp(2))
        self.assertAlmostEqual(p.sum(), 1)
        with self.assertRaises(ValueError):
            probabilities(q, ~np.ones_like(mask), 0.5)

    def test_ignore_forced_kan_and_pending_abort(self):
        class FakeSession:
            def run(self, _, inputs):
                return [np.ones((1, 44), dtype=np.float32)]

        agent = Player(FakeSession(), 1, TRAIN_FIRST, 2, 0.75)
        agent.record_slots([(0, 0, False), (1, 0, True), (0, 1, False), (1, 1, False)])
        obs = np.zeros((4, 780, 34), dtype=np.float32)
        obs[2, [625, 626, 637]] = 1
        masks = np.zeros((4, 44), dtype=bool)
        masks[:, 3] = True
        masks[1:, 4] = True
        agent.react_batch(obs, masks, None)
        self.assertEqual(len(agent.played), 1)
        self.assertEqual(agent.played[0][:2], (1, 1))
        with self.assertRaises(ValueError):
            agent.react_batch(obs, masks, None)

    def test_double_ron_and_placement_return(self):
        events = [
            {"type": "start_kyoku", "scores": [35000] * 3},
            {"type": "hora", "actor": 1, "target": 0},
            {"type": "hora", "actor": 2, "target": 0},
        ]
        r, stats = read_game(events, [19000, 43000, 43000], [2, 0, 1])
        self.assertEqual(stats["deal_ins"], 1)
        self.assertEqual(stats["wins"], 2)
        np.testing.assert_allclose(r[0], [-2 - 0.14 - 0.43 * 1.7, 1 + 0.26 + 0.43, 1 + 0.26 + 0.43 * 0.7])

    def test_deposits_and_continuation(self):
        events = [
            {"type": "start_kyoku", "scores": [35000] * 3},
            {"type": "reach", "actor": 2},
            {"type": "start_kyoku", "scores": [35000, 35000, 34000]},
            {"type": "hora", "actor": 2, "target": 2},
        ]
        r, stats = read_game(events, [31000, 31000, 43000], [1, 2, 0])
        self.assertEqual(stats["riichi"], 1)
        self.assertEqual(stats["deal_ins"], 0)
        self.assertAlmostEqual(r[1, 2], 9 / 8 + 0.26 + 0.43 * 1.7)
        self.assertAlmostEqual(r[0, 2], -1 / 8 + 0.15 * 1.7 + 0.18 * r[1, 2])
        with self.assertRaises(ValueError):
            read_game(events, [31000, 31000, 44000], [1, 2, 0])

    def test_same_input_and_initial_policy(self):
        base = Policy()
        net = PlayerNet()
        net.load_state_dict({**base.state_dict(), "residual": torch.zeros(16)})
        obs = torch.rand(1, 780, 34)
        mask = torch.rand(1, 44) > 0.3
        x = torch.from_numpy(pack(obs[0].numpy())).unsqueeze(0).float() / 255
        with torch.no_grad():
            torch.testing.assert_close(Export(base)(obs, mask), net(x, mask))
            torch.testing.assert_close(Export(base)(obs, mask), Export(net)(obs, mask), atol=0, rtol=0)
            net.residual[3] = 1
            x.zero_()
            x[:, C(625)] = 1
            x[:, C(539), 17] = 1
            x[:, C(532), 13] = 1
            mask.fill_(True)
            diff = net(x, mask) - base(x, mask)
            self.assertAlmostEqual(diff[0, 13].item(), 1, places=5)
            self.assertAlmostEqual(diff[0, 35].item(), 1, places=5)
            self.assertEqual(diff[0, 17].item(), 0)

    def test_finite_values_and_end_to_end_ppo(self):
        net = PlayerNet()
        initial = {k: p.detach().clone() for k, p in net.named_parameters()}
        anchor = PlayerNet()
        anchor.load_state_dict(net.state_dict())
        x = torch.randint(0, 256, (64, len(CHANNELS) + 2, 34), dtype=torch.uint8)
        mask = torch.rand(64, 44) > 0.75
        mask[:, 41] = True
        mask[:, 38] = True
        t = torch.ones(64)
        a = mask.float().multinomial(1)
        with torch.no_grad():
            lp = net(x.float() / 255, mask).log_softmax(1).gather(1, a).flatten()
        ret = torch.randn(64)
        self.assertTrue(torch.isfinite(advantages(x, mask, ret, 32)).all())
        with TemporaryDirectory() as td:
            files = []
            for i in range(2):
                idx = slice(32 * i, 32 * (i + 1))
                f = Path(td) / f"{i}.npz"
                np.savez(
                    f,
                    obs=x[idx],
                    mask=mask[idx],
                    action=a[idx, 0],
                    logp=lp[idx],
                    temp=t[idx],
                    returns=ret[idx],
                )
                files.append(f)
            metrics = step(net, anchor, torch.optim.AdamW(net.parameters(), lr=0.0001), files)
            self.assertLess(metrics["max_logp_error"], 1e-4)
            self.assertTrue(all(torch.equal(p, initial[k]) for k, p in anchor.named_parameters()))
            self.assertTrue(all(not torch.equal(p, initial[k]) for k, p in net.named_parameters()))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                step(net, anchor, torch.optim.AdamW(net.parameters()), files)
