"""A small placement head for legal South-round action pairs over fixed dama04."""

import torch
from dama import DamaNet
from guard import START, check_pool
from torch import nn
from train import C
from train_balance import quality
from train_league import verify_initial

WIDTH = 34
CAP = 1.8


class SouthNet(nn.Module):
    uses_kan_flag = True

    def __init__(self):
        super().__init__()
        self.base = DamaNet().eval().requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(WIDTH, 16), nn.Tanh(), nn.Linear(16, 4))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("mu", torch.zeros(1, WIDTH))
        self.register_buffer("sd", torch.ones(1, WIDTH))
        self.register_buffer("scale", torch.tensor(0.0))
        self.register_buffer("slots", torch.arange(44).view(1, -1))

    def inputs(self, x, mask, kan=None):
        def row(i):
            return x[:, C(i), :1]

        def expand(plane):
            return plane.index_select(1, self.base.mapping)

        y, _, _, quiet, declared = self.base.with_features(x, mask, kan)
        a, b = row(625), row(626)
        threat = a + b
        south = x[:, C(23), 28:29] > 0
        tiles = mask[:, :37]
        reach = mask[:, 37:38]
        scope = south & (row(637) + row(646) == 0) & (threat <= 1) & (row(630) + row(631) > 0)
        scope = scope & tiles.any(1, True) & ~mask[:, 38:].any(1, True)
        if kan is not None:
            scope = scope & (kan == 0)
        copies, _, wide, high = quality(x)
        keep = x[:, C(643)] > 0
        advance = x[:, C(644)] > 0
        ready = ((row(631) > 0) & advance) | ((row(631) == 0) & keep)
        legal = ready & (x[:, C(645)] > 0) & (copies > 0)
        river = a * x[:, C(532)] + b * x[:, C(539)]
        safe = river > 0
        # If declaring, compare with the best legal quiet action, including
        # the option of leaving tenpai for a tile in the declarer's river.
        can_pass = expand(legal | (safe & ~ready)).gather(1, quiet)
        defend = tiles & expand(safe & ~keep & ~advance)
        attack = tiles & expand(~safe & legal)
        one = ~attack.any(1, True) & (row(631) > 0) & ~(tiles & expand(ready)).any(1, True)
        attack = attack | (one & tiles & expand(~safe & keep))
        choose = defend.any(1, True) & attack.any(1, True) & (defend | attack).gather(1, quiet)

        def best(options):
            return y[:, :37].masked_fill(~options, -1e8).argmax(1, True)

        lo = torch.where(reach, quiet, best(defend))
        hi = torch.where(reach, torch.full_like(quiet, 37), best(attack))
        after = torch.where(reach, declared, hi)
        margin = y.gather(1, hi) - y.gather(1, lo)
        eligible = scope & ((reach & can_pass) | (~reach & (threat > 0) & choose & (margin.abs() <= 2.5)))
        tid = self.base.mapping[after]

        def pick(plane):
            return plane.gather(1, tid)

        live = pick(copies)
        big = pick(high)
        broad = pick(wide)
        direct = pick(river)
        suji = pick(river @ self.base.base.suji)
        seen = pick(x[:, C(609)])
        mark = (a * x[:, C(324)] + b * x[:, C(519)]).amax(1, True)
        other = a * x[:, C(517)] + b * x[:, C(322)]
        passed = (pick(torch.maximum(other, x[:, C(129)])) > mark) & (mark > 0)
        exposed = (direct == 0) & ~passed & (threat > 0)
        isolated = pick(self.base.base.isolated.expand(x.shape[0], -1)) > 0
        risk = exposed & ((~isolated & (suji == 0) & (seen < 0.625)) | (isolated & (seen < 0.375)))
        # Preserve previously selected high-value wide attacks. Do not promote
        # a dangerous narrow chase when the starting policy chose to pass.
        protect = (big * broad > 0) & (margin > 0)
        caution = reach & risk & (live <= 4) & (margin <= 0)
        frozen = protect | caution
        p = pick(x[:, C(746)])
        points = (row(658) * pick(x[:, C(763)]) / p.clamp_min(8 / 255)).clamp(0, 1)
        own, first, second = row(7), row(9), row(11)
        gap = ((own - torch.maximum(first, second)) * 10).clamp(-3, 3)
        cushion = ((own - torch.minimum(first, second)) * 10).clamp(-3, 3)
        rival = ((own - a * first - b * second) * 10 * threat).clamp(-3, 3)
        dealer = x[:, C(24), 27:28]
        oya = a * x[:, C(24), 29:30] + b * x[:, C(24), 28:29]
        reserve = ((x[:, C(0)] > 0).float() * river).sum(1, True).clamp_max(5) / 5
        chase = reach.float() * threat
        stay = expand(legal).gather(1, lo).float()
        late = row(19)
        z = torch.cat(
            [
                row(13),
                gap,
                cushion,
                rival,
                late,
                row(18),
                late * gap,
                late * cushion,
                dealer,
                oya,
                row(22),
                row(520),
                threat,
                reach.float(),
                chase,
                stay,
                (~reach & one).float(),
                row(631),
                points,
                p,
                live.clamp_max(12) / 8,
                big,
                broad,
                direct,
                passed.float(),
                suji,
                seen,
                risk.float(),
                reserve,
                (gap + points * 3).clamp(-3, 3),
                (cushion + points * 3).clamp(-3, 3),
                row(13) * risk.float(),
                late * row(13),
                (margin / 3).clamp(-1, 1),
            ],
            1,
        )
        return y, z, eligible, lo, hi, after, margin, frozen

    def predict(self, z):
        return self.head(((z - self.mu) / self.sd).clamp(-3, 3))

    def adjustment(self, z, frozen):
        first, last, score, hand = self.predict(z).split(1, 1)
        edge = first - 0.40 * last + 0.05 * score + 0.025 * hand
        return torch.where(frozen, torch.zeros_like(edge), (self.scale * edge).clamp(-CAP, CAP))

    def forward(self, x, mask, kan=None):
        y, z, gate, lo, hi, _, _, frozen = self.inputs(x, mask, kan)
        adj = self.adjustment(z, frozen)
        # Raising just one of the two alternatives preserves all other scores.
        return torch.where(
            gate & (self.slots == hi),
            y + adj.relu(),
            torch.where(gate & (self.slots == lo), y + (-adj).relu(), y),
        )


def init(pool):
    check_pool(pool)
    model = SouthNet().eval()
    model.base.load_state_dict(torch.load(pool / (START + ".pt"), map_location="cpu", weights_only=True))
    verify_initial(model, pool / (START + ".onnx"))
    return model
