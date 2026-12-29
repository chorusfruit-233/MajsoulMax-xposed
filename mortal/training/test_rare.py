import itertools
import math
import random
import unittest

import numpy as np
import torch
from rare_hands import FAMILIES, ORPHANS, observation, position, sample
from rare_net import Calibration, lower_bound, patterns


def inputs(hand, call=None):
    c = torch.zeros(1, 34)
    last = torch.zeros_like(c)
    for t in hand:
        c[0, t] += 1
    m = torch.zeros(1, 44, dtype=torch.bool)
    m[0, 41] = True
    if call is not None:
        last[0, call] = 1.0
        c -= last
        m[0, 43] = True
    return c, last, m


class YakumanTest(unittest.TestCase):
    def test_thirteen_sided_and_single_waits(self):
        hands = [
            inputs([*ORPHANS, pair], call) for pair, call in itertools.product(ORPHANS, (*ORPHANS, None))
        ]
        c, last, m = (torch.cat(a) for a in zip(*hands, strict=True))
        flags = patterns(c, last, m)
        self.assertTrue(flags[:, 0].all())
        self.assertFalse(flags[:, 1:].any())
        m[:, 41] = False
        self.assertFalse(patterns(c, last, m).any())

    def test_no_open_melds_incomplete_patterns_or_ordinary_wins(self):
        for hand in (
            [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 10, 10],
            [9, 10, 11, 12, 13, 14, 15, 16, 17, 27, 27, 27, 31, 31],
            [9, 10, 11, 12, 13, 14, 15] * 2,
            [31, 32, 33] * 3 + [0, 0],
            [9, 9, 9, 10, 11, 12, 13, 14, 15, 16, 17, 17, 17, 22],
            [1] * 2 + [9, 18, 25, 26] * 3,
        ):
            self.assertFalse(patterns(*inputs(hand)).any())

    def test_ron_completing_a_triplet_is_not_four_concealed_triplets(self):
        hand = [9, 11, 14, 22] * 3 + [28, 28]
        self.assertTrue(patterns(*inputs(hand))[0, 1])
        self.assertTrue(patterns(*inputs(hand, 28))[0, 1])
        self.assertFalse(patterns(*inputs(hand, 14)).any())

    def test_all_families_on_the_public_encoder(self):
        rng = random.Random(31186)
        for i, family in enumerate(FAMILIES):
            for ron, declared in itertools.product((False, True), repeat=2):
                hand, tile = sample(rng, family, ron)
                data = position(rng, hand, tile, ron, turn=5, declared=declared)
                x, m = observation(data, ron)
                self.assertTrue(bool(x[637, 0]) == declared)
                f = patterns(
                    torch.from_numpy(x[:4].sum(0)[None]),
                    torch.from_numpy(x[639:640]),
                    torch.from_numpy(m[None]),
                )
                self.assertTrue(f[0, i])

    def test_never_invents_an_offer_or_changes_non_win_scores(self):
        c, last, mask = inputs([*ORPHANS, 0])
        x = torch.zeros(1, 780, 34)
        for i in range(4):
            x[:, i] = (c > i).float()
        x[:, 639] = last
        q = torch.arange(44).float().unsqueeze(0)
        net = Calibration().eval()
        self.assertTrue(torch.equal(q, net(x, mask, q)))
        x[:, 655] = 1
        out = net(x, mask, q)
        self.assertEqual((out != q).nonzero().tolist(), [[0, 41]])
        self.assertGreater(out[0, 41], q[0, 41])
        x[:, 638] = 1
        self.assertTrue(torch.equal(q, net(x, mask, q)))
        x[:, 638] = 0
        mask[:, 41] = False
        self.assertTrue(torch.equal(q, net(x, mask, q)))

    def test_analytic_minimum_covers_overlapping_patterns(self):
        model = Calibration()
        with torch.no_grad():
            model.shortfall.fill_(4.126)
            model.offset[0, 1] = -1.9066
            model.offset[1, 2] = -1.0
        bound = lower_bound(model)
        self.assertGreater(bound, 0.09)
        for d in np.linspace(0, 5, 101):
            margin = math.log1p(math.exp(model.offset.min().item() + d * model.shortfall.item())) - d
            self.assertGreaterEqual(margin, bound - 1e-7)
        with self.assertRaises(ValueError):
            lower_bound(Calibration())
