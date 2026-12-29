"""Sanma one-shanten discard policy on top of immutable watch04."""

import torch
from shape_options import MAX_GAP
from strike import START, check_pool
from torch import nn
from train import C
from train_league import verify_initial
from watch_net import WatchNet

WIDTH = 16 + 2 * 14 + 2 * 10
TARGETS = ("wins", "deal", "points", "rank_gain", "heavy", "first", "last", "ready", "live", "wide", "early")


MEMBERS, HIDDEN = 4, 16


def head(width, features=WIDTH):
    network = nn.Sequential(nn.Linear(features, width), nn.Tanh(), nn.Linear(width, len(TARGETS)))
    nn.init.zeros_(network[-1].weight)
    nn.init.zeros_(network[-1].bias)
    return network


class ShapeNet(nn.Module):
    uses_kan_flag = True
    stable_live_sum = True

    def __init__(self):
        super().__init__()
        self.base = WatchNet().eval().requires_grad_(False)
        self.head = head(MEMBERS * HIDDEN)
        self.register_buffer("mu", torch.zeros(1, WIDTH))
        self.register_buffer("sd", torch.ones(1, WIDTH))
        self.register_buffer("scale", torch.tensor(0.0))

    def inputs(self, x, mask, kan=None):
        y = self.base(x, mask, kan)
        old = y[:, :37].argmax(1, True)
        mapping = self.base.base.base.mapping
        core = self.base.base.base.base
        tile = mapping[old]

        def row(i):
            return x[:, C(i), :1]

        def take(plane):
            return plane.gather(1, tile)

        a, b = row(625), row(626)
        threat = a + b
        south = x[:, C(23), 28:29]
        scope = ~mask[:, 37:].any(1, True) & (mask[:, :37].float().sum(1, True) > 1)
        scope = scope & (row(631) > 0) & (row(637) + row(646) + row(629) == 0) & (threat <= 1)
        scope = scope & (south * row(13) == 0) & (row(520) * 255 >= 64)
        scope = scope & ((x[:, C(571)] + x[:, C(591)]).amax(1, True) == 0)
        if kan is not None:
            scope = scope & (kan == 0)
        keep, ready = x[:, C(643)] > 0, x[:, C(644)] > 0
        scope = scope & ~take(ready)
        live = (x[:, -2] * 85).round()
        ten, p, ev = ((x[:, C(i)] * 255).round() for i in (729, 746, 763))
        dt, dp, de = ten - take(ten), p - take(p), ev - take(ev)
        speed = (dp >= 3) & (de >= -24) & (dt >= -8)
        earlier = (dt >= 10) & (dp >= 0) & (de >= -10)
        value = (de >= 16) & (dp >= -1) & (dt >= -8) & (live >= take(live) - 2)
        river = a * x[:, C(532)] + b * x[:, C(539)]
        good = (keep | ready) & (live > 0) & (~ready | (x[:, C(645)] > 0)) & ((threat == 0) | (river > 0))
        good = good & (speed | earlier | value)
        before = y.gather(1, old)
        opts = mask[:, :37] & good.index_select(1, mapping) & (y[:, :37] >= before - MAX_GAP)
        gate = scope & opts.any(1, True)
        rating = (8 * p + ev + ten + live).index_select(1, mapping)
        alt = rating.masked_fill(~opts, -1.0).argmax(1, True)
        next_tile = mapping[alt]
        gap = y.gather(1, alt) - before

        def pick(plane):
            return plane.gather(1, next_tile)

        own = row(7)
        lead = ((own - torch.maximum(row(9), row(11))) * 10).clamp(-3, 3)
        cushion = ((own - torch.minimum(row(9), row(11))) * 10).clamp(-3, 3)
        feats = [
            threat,
            south,
            row(13),
            lead,
            cushion,
            row(25),
            row(520),
            x[:, C(24), 27:28],
            row(658),
            row(521),
            x[:, C(546)].amax(1, True),
            x[:, C(551)].amax(1, True),
            (~take(keep)).float(),
            pick(ready).float(),
            (gap / MAX_GAP).clamp(-1, 0),
            take(river),
        ]

        def pair(plane):
            prev = take(plane)
            feats.extend([prev, pick(plane) - prev])

        # Compare both longer and shorter single-player horizons. An unseen
        # tile count by itself says nothing about the quality of the waits.
        for plane in (
            live / 12,
            ten / 255,
            p / 255,
            ev / 255,
            x[:, C(731)],
            x[:, C(733)],
            x[:, C(750)],
            x[:, C(767)],
            x[:, C(609)],
            x[:, C(0)],
            x[:, C(1)],
            x[:, C(2)],
            x[:, C(26) : C(29) + 1].sum(1) @ core.dora,
            core.isolated.expand(x.shape[0], -1),
        ):
            pair(plane)
        for river_id, recency, first, dora, declared in (
            (532, 322, 566, 522, 625),
            (539, 517, 586, 523, 626),
        ):
            passed = x[:, C(river_id)]
            suji = (passed @ core.suji).clamp(0, 1)
            opened = x[:, C(first)].amax(1, True)
            value = row(dora)
            unseen = 1 - x[:, C(609)]
            risk = (1 - row(declared)) * (1 - passed) * (1 - 0.45 * suji) * unseen * (1 + opened + value)
            feats.extend([opened, value])
            for plane in (passed, suji, x[:, C(recency)], risk):
                pair(plane)
        return y, torch.cat(feats, 1), gate, old, alt, gap

    def predict(self, z):
        return self.head(((z - self.mu) / self.sd).clamp(-3, 3))

    def bonus(self, z):
        win, deal, points, rank, heavy, first, last, ready, live, wide, early = self.predict(z).split(1, 1)
        utility = win - 1.5 * deal - 0.8 * heavy + 0.45 * points + 0.22 * rank + 0.14 * first - 0.10 * last
        utility = utility + 0.04 * ready + 0.12 * live + 0.10 * wide + 0.06 * early
        late = z[:, 6:7] < 0.42
        # As in watch04, avoid a new risk against a silent opponent with
        # exposed melds or in the late game. The other opponent still counts.
        risky = ((z[:, 53:54] > 0.45) & (late | (z[:, 44:45] > 0))) | (
            (z[:, 63:64] > 0.45) & (late | (z[:, 54:55] > 0))
        )
        return (self.scale * utility).clamp(0, MAX_GAP + 0.01) * (~risky).float()

    def forward(self, x, mask, kan=None):
        y, z, gate, _, alt, _ = self.inputs(x, mask, kan)
        return torch.where(gate & (self.base.base.slots == alt), y + self.bonus(z), y)


def init(pool):
    check_pool(pool)
    model = ShapeNet().eval()
    model.base.load_state_dict(torch.load(pool / (START + ".pt"), map_location="cpu", weights_only=True))
    verify_initial(model, pool / (START + ".onnx"))
    return model
