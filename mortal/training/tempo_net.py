"""Learn when a legal, faster discard is worth overriding the frozen policy."""

import torch
from south_net import SouthNet
from tempo import START, check_pool
from tempo_cases import MAX_GAP, MIN_GAIN
from torch import nn
from train import C
from train_balance import quality
from train_league import verify_initial

WIDTH = 32


class TempoNet(nn.Module):
    uses_kan_flag = True
    stable_live_sum = True

    def __init__(self):
        super().__init__()
        self.base = SouthNet().eval().requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(WIDTH, 12), nn.Tanh(), nn.Linear(12, 4))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("mu", torch.zeros(1, WIDTH))
        self.register_buffer("sd", torch.ones(1, WIDTH))
        self.register_buffer("scale", torch.tensor(0.0))

    def inputs(self, x, mask, kan=None):
        y = self.base(x, mask, kan)
        old = y[:, :37].argmax(1, True)
        mapping = self.base.base.mapping
        tile = mapping[old]

        def row(i):
            return x[:, C(i), :1]

        def take(plane):
            return plane.gather(1, tile)

        a, b = row(625), row(626)
        threat = a + b
        south = x[:, C(23), 28:29]
        scope = ~mask[:, 37:].any(1, True) & (mask[:, :37].float().sum(1, True) > 1)
        scope = scope & (row(637) + row(646) == 0) & (row(630) + row(631) > 0) & (threat <= 1)
        scope = scope & (south * row(13) == 0) & ((threat > 0) | (row(520) * 255 >= 64))
        scope = scope & ((x[:, C(571)] + x[:, C(591)]).amax(1, True) == 0)
        if kan is not None:
            scope = scope & (kan == 0)
        keep = x[:, C(643)] > 0
        advance = x[:, C(644)] > 0
        ready = (keep & (row(630) > 0)) | (advance & (row(631) > 0))
        live, _, wide, high = quality(x)
        scope = scope & (take(wide * high) == 0)
        p = (x[:, C(746)] * 255).round()
        ev = (x[:, C(763)] * 255).round()
        river = a * x[:, C(532)] + b * x[:, C(539)]
        valid = (keep | advance) & (live > 0) & (~ready | (x[:, C(645)] > 0))
        valid = valid & (~take(ready) | ready) & ((threat == 0) | (river > 0))
        valid = valid & (p >= take(p) + MIN_GAIN) & (5 * ev >= 4 * take(ev))
        before = y.gather(1, old)
        options = mask[:, :37] & valid.index_select(1, mapping) & (y[:, :37] >= before - MAX_GAP)
        gate = scope & options.any(1, True)
        rating = (p * 256 + ev).index_select(1, mapping)
        alt = rating.masked_fill(~options, -1.0).argmax(1, True)
        next_tile = mapping[alt]
        gap = y.gather(1, alt) - before

        def pick(plane):
            return plane.gather(1, next_tile)

        def delta(plane):
            return pick(plane) - take(plane)

        own = row(7)
        diff = ((own - torch.maximum(row(9), row(11))) * 10).clamp(-3, 3)
        cushion = ((own - torch.minimum(row(9), row(11))) * 10).clamp(-3, 3)
        isolated = self.base.base.base.isolated.expand(x.shape[0], -1)
        indicator = x[:, C(26) : C(29) + 1].sum(1) @ self.base.base.base.dora
        old_ok = take(keep | advance)
        z = torch.cat(
            [
                threat,
                south,
                row(13),
                diff,
                cushion,
                row(25),
                row(520),
                x[:, C(24), 27:28],
                row(629),
                row(630),
                row(658),
                row(521),
                x[:, C(546)].amax(1, True),
                x[:, C(566)].amax(1, True) + x[:, C(586)].amax(1, True),
                take(ready).float(),
                pick(ready).float(),
                (~old_ok).float(),
                take(live) / 12,
                pick(live) / 12,
                take(p) / 255,
                delta(p) / 255,
                take(ev) / 255,
                delta(ev) / 255,
                (gap / MAX_GAP).clamp(-1, 0),
                take(river),
                pick(x[:, C(609)]),
                delta(x[:, C(609)]),
                pick(isolated),
                delta(indicator),
                delta(x[:, C(532)] + x[:, C(539)]),
                delta(x[:, C(729)]),
                delta(x[:, C(750)]),
            ],
            1,
        )
        return y, z, gate, old, alt, gap

    def predict(self, z):
        return self.head(((z - self.mu) / self.sd).clamp(-3, 3))

    def bonus(self, z):
        win, deal, points, rank = self.predict(z).split(1, 1)
        utility = win - 1.5 * deal + 0.18 * points + 0.15 * rank
        return (self.scale * utility).clamp(0, MAX_GAP + 0.01)

    def forward(self, x, mask, kan=None):
        y, z, gate, _, alt, _ = self.inputs(x, mask, kan)
        return torch.where(gate & (self.base.slots == alt), y + self.bonus(z), y)


def init(pool):
    check_pool(pool)
    model = TempoNet().eval()
    model.base.load_state_dict(torch.load(pool / (START + ".pt"), map_location="cpu", weights_only=True))
    verify_initial(model, pool / (START + ".onnx"))
    return model
