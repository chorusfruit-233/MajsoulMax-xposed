"""A small paired value head for attacking good, valuable tenpai from watch04."""

import torch
from strike import START, check_pool
from strike_cases import MAX_GAP, MIN_GAIN
from torch import nn
from train import C
from train_balance import quality
from train_league import verify_initial
from watch_net import WatchNet

WIDTH = 42


class StrikeNet(nn.Module):
    uses_kan_flag = True
    stable_live_sum = True

    def __init__(self):
        super().__init__()
        self.base = WatchNet().eval().requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(WIDTH, 16), nn.Tanh(), nn.Linear(16, 7))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("mu", torch.zeros(1, WIDTH))
        self.register_buffer("sd", torch.ones(1, WIDTH))
        self.register_buffer("scale", torch.tensor(0.0))

    def inputs(self, x, mask, kan=None):
        y = self.base(x, mask, kan)
        dama = self.base.base.base
        mapping = dama.mapping
        old = y.argmax(1, True)
        quiet = y[:, :37].argmax(1, True)
        after = dama.declared(x, mask)
        tile = mapping[quiet]

        def row(i):
            return x[:, C(i), :1]

        def take(plane):
            return plane.gather(1, tile)

        a, b = row(625), row(626)
        threat = a + b
        south = x[:, C(23), 28:29]
        scope = ~mask[:, 38:].any(1, True) & mask[:, :37].any(1, True)
        scope = scope & (row(637) + row(646) + row(629) == 0) & (row(630) + row(631) > 0) & (threat <= 1)
        scope = scope & (south * row(13) == 0) & ((x[:, C(571)] + x[:, C(591)]).amax(1, True) == 0)
        if kan is not None:
            scope = scope & (kan == 0)
        live, ready, wide, high = quality(x)
        p = (x[:, C(746)] * 255).round()
        ev = (x[:, C(763)] * 255).round()
        good = (wide * high > 0) & (x[:, C(645)] > 0)
        before = y.gather(1, old)
        # Equal discard on both routes is checked against the policy after
        # declaration. A declaration never chains into a second override.
        common = mask[:, 37:38] & (quiet == after) & take(good)
        common = common & ((y[:, 37:38] - y.gather(1, quiet)).abs() <= MAX_GAP)
        paired = torch.where(old == 37, quiet, torch.full_like(quiet, 37))
        river = a * x[:, C(532)] + b * x[:, C(539)]
        valid = good & ((threat == 0) | (river > 0))
        improve = (p >= take(p) + MIN_GAIN) & (5 * ev >= 4 * take(ev))
        valid = valid & ((take(ready) == 0) | improve)
        options = mask[:, :37] & valid.index_select(1, mapping) & (y[:, :37] >= before - MAX_GAP)
        options = options & (mapping.unsqueeze(0) != tile)
        rating = (p * 256 + ev).index_select(1, mapping)
        other = rating.masked_fill(~options, -1.0).argmax(1, True)
        gate = scope & (common | ((old != 37) & options.any(1, True)))
        alt = torch.where(common, paired, other)
        gap = y.gather(1, alt) - before
        target = mapping[torch.where(common, quiet, other)]

        def pick(plane):
            return plane.gather(1, target)

        own = row(7)
        gap_first = ((own - torch.maximum(row(9), row(11))) * 10).clamp(-3, 3)
        gap_last = ((own - torch.minimum(row(9), row(11))) * 10).clamp(-3, 3)
        points = (row(658) * pick(ev) / pick(p).clamp_min(8)).clamp_max(1.5)
        dealer = x[:, C(24), 27:28]
        push = (alt == 37).float()
        hold = (old == 37).float()
        pressure = a * x[:, C(24), 29:30] + b * x[:, C(24), 28:29]
        # All model inputs come from the current public observation or the
        # parent's scores. The wall and resulting placement are targets only.
        feats = [
            threat,
            south,
            row(13),
            push,
            hold,
            (~common).float(),
            row(25),
            dealer,
            pressure,
            gap_first,
            gap_last,
            (gap_first + points * 3).clamp(-3, 3),
            gap_first * row(25),
            gap_last * row(25),
            row(520),
            row(521),
            take(ready),
            pick(live) / 12,
            pick(p) / 255,
            pick(ev) / 255,
            points,
            (gap / MAX_GAP).clamp(-1, 0),
            pick(river),
            pick(x[:, C(609)]),
            (river * (x[:, C(0)] > 0).float()).sum(1, True) / 6,
            (pick(p) - take(p)) / 255,
            (pick(ev) - take(ev)) / 255,
            (push - hold) * points,
            (push - hold) * pick(p) / 255,
            (push - hold) * threat,
        ]
        for idx, recency, meld, dora in ((532, 322, 566, 522), (539, 517, 586, 523)):
            passed = x[:, C(idx)]
            suji = (passed @ dama.base.suji).clamp(0, 1)
            opened = x[:, C(meld)].amax(1, True)
            danger = (1 - passed) * (1 - 0.45 * suji) * (1 - x[:, C(609)]) * (1 + opened + row(dora))
            feats.extend([opened, row(dora), pick(passed), pick(suji), pick(x[:, C(recency)]), pick(danger)])
        return y, torch.cat(feats, 1), gate, old, alt, gap

    def predict(self, z):
        return self.head(((z - self.mu) / self.sd).clamp(-3, 3))

    def bonus(self, z):
        win, deal, points, rank, heavy, first, last = self.predict(z).split(1, 1)
        value = win - 1.5 * deal - 0.9 * heavy + 0.35 * points + 0.2 * rank + 0.375 * first - 0.125 * last
        return (self.scale * value).clamp(0, MAX_GAP + 0.01)

    def forward(self, x, mask, kan=None):
        y, z, gate, _, alt, _ = self.inputs(x, mask, kan)
        return torch.where(gate & (self.base.base.slots == alt), y + self.bonus(z), y)


def init(pool):
    check_pool(pool)
    model = StrikeNet().eval()
    model.base.load_state_dict(torch.load(pool / (START + ".pt"), map_location="cpu", weights_only=True))
    verify_initial(model, pool / (START + ".onnx"))
    return model
