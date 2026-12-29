"""Tests for all-action training. No downloaded training records required."""

import unittest

import torch
from dataset import WIDTH
from torch.nn import functional as F
from train import Policy
from train_joint import check_shard, update_stats


class JointTrainingTest(unittest.TestCase):
    def batch(self):
        # Ordinary discard, ron, tsumo and intentionally declining each.
        raw = torch.zeros(5, WIDTH, dtype=torch.uint8)
        raw[:, 0] = torch.tensor([2, 41, 41, 43, 9])
        raw[0, [1 + 1, 1 + 2]] = 1
        raw[1:, [1 + 41]] = 1
        raw[[1, 3], 1 + 43] = 1
        raw[[2, 4], 1 + 9] = 1
        return raw

    def test_require_joint_samples(self):
        raw = self.batch()
        check_shard(raw)
        for ix in ([0], [1, 2], [0, 1], [0, 2]):
            with self.assertRaises(ValueError):
                check_shard(raw[ix])
        raw[2, 0] = 37
        with self.assertRaises(ValueError):
            check_shard(raw)

    def test_caching_retains_full_policy_gradients(self):
        torch.manual_seed(6155)
        policy = Policy()
        raw = self.batch()
        x = torch.rand(len(raw), (WIDTH - 45) // 34, 34)
        mask = raw[:, 1:45].bool()
        target = raw[:, 0].long()

        def gradient():
            return {name: param.grad.clone() for name, param in policy.named_parameters()}

        direct = policy(x, mask)
        F.cross_entropy(direct, target).backward()
        reference = gradient()
        policy.zero_grad(set_to_none=True)
        with torch.no_grad():
            packed = policy.prepare_tiles(x)
        cached = policy.score_tiles(*packed, mask)
        F.cross_entropy(cached, target).backward()
        torch.testing.assert_close(direct, cached, rtol=0, atol=0)
        for name, value in gradient().items():
            torch.testing.assert_close(value, reference[name], rtol=0, atol=0)
        for module in (policy.local, policy.pool, policy.tile, policy.special):
            self.assertTrue(any(p.grad.abs().sum().item() > 0 for p in module.parameters()))
        self.assertGreater(policy.special[-1].weight.grad[41 - 37].abs().sum().item(), 0)

    def test_separate_ron_tsumo_and_declines(self):
        raw = self.batch()
        stats = {}
        update_stats(stats, raw[:, 1:45].bool(), raw[:, 0], torch.tensor([2, 41, 41, 41, 9]))
        self.assertEqual(stats["ordinary"]["choices"], 1)
        self.assertEqual(stats["ron"]["matched"], 1)
        self.assertEqual(stats["ron"]["declines"], 1)
        self.assertEqual(stats["ron"]["predicted_declines"], 0)
        self.assertEqual(stats["tsumo"]["predicted_declines"], 1)
        self.assertEqual(stats["tsumo"]["matched"], 2)
