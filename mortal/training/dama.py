"""A narrow riichi-vs-dama decision on top of the frozen push08 policy."""

import torch
from balance import START, check_pool
from dataset import CHANNELS
from torch import nn
from train import C
from train_balance import gate as near_gate
from train_balance import quality
from train_league import verify_initial
from train_pressure import PressureNet, expand

WIDTH = 30


class DamaNet(nn.Module):
    uses_kan_flag = True

    def __init__(self):
        super().__init__()
        self.base = PressureNet().eval().requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(WIDTH, 16), nn.Tanh(), nn.Linear(16, 1))
        self.register_buffer("mu", torch.zeros(1, WIDTH))
        self.register_buffer("sd", torch.ones(1, WIDTH))
        self.register_buffer("scale", torch.tensor(0.0))
        self.register_buffer("positions", torch.arange(len(CHANNELS) + 2).view(1, -1, 1))
        self.register_buffer("slot", torch.arange(44).view(1, -1) == 37)
        self.register_buffer("mapping", torch.tensor(list(range(34)) + [4, 13, 22]))

    def declared(self, x, mask):
        # Under this gate only the legal discards, own declaration and
        # ability to declare change in the pinned v5 encoder.
        legal = x[:, C(630), :1] * x[:, C(643)] + x[:, C(631), :1] * x[:, C(644)]
        legal = legal * x[:, C(642)]
        inp = torch.where(self.positions == C(642), legal[:, None], x)
        inp = torch.where(self.positions == C(646), torch.ones_like(inp), inp)
        inp = torch.where(self.positions == C(647), torch.zeros_like(inp), inp)
        subset = torch.cat((expand(legal) > 0, torch.zeros_like(mask[:, 37:])), 1) & mask
        # The frozen pressure correction bypasses an own declaration.
        return self.base.base(inp, subset)[:, :37].argmax(1, True)

    def inputs(self, x, mask, y, kan=None):
        def row(i):
            return x[:, C(i), :1]

        quiet = y[:, :37].argmax(1, True)
        after = self.declared(x, mask)
        tid = self.mapping[quiet]

        def pick(plane):
            return plane.gather(1, tid)

        copies, _, _, high = quality(x)
        active = near_gate(x, mask, kan) & mask[:, 37:38] & (quiet == after)
        active = active & (pick(x[:, C(645)]) > 0) & (pick(high) > 0)

        a, b = row(625), row(626)
        own = row(7)
        first, second = row(9), row(11)
        gap = (own - torch.maximum(first, second)) * 10
        lead = (own - torch.minimum(first, second)) * 10
        rival = a * first + b * second
        late = row(25)
        dealer = x[:, C(24), 27:28]
        dealer_threat = a * x[:, C(24), 29:30] + b * x[:, C(24), 28:29]
        live = pick(copies)
        p = pick(x[:, C(746)])
        relative = pick(x[:, C(763)])
        points = row(658) * relative / p.clamp_min(8 / 255)
        river = a * x[:, C(532)] + b * x[:, C(539)]
        direct = pick(river)
        suji = pick(river @ self.base.suji)
        seen = pick(x[:, C(609)])
        indicator = x[:, C(26) : C(29) + 1].sum(1) @ self.base.dora
        isolated = pick(self.base.isolated.expand(x.shape[0], -1))
        # Public discards strictly later than the riichi marker.
        mark = (a * x[:, C(324)] + b * x[:, C(519)]).amax(1, True)
        other = a * x[:, C(517)] + b * x[:, C(322)]
        passed = (pick(torch.maximum(other, x[:, C(129)])) > mark) & (mark > 0)
        safer = torch.maximum(direct, passed.float())
        in_hand = (x[:, C(0)] > 0).float()
        safe_count = (river * in_hand).sum(1, True)
        close = (gap.abs() < 0.85).float()
        base_gap = y[:, 37:38] - y[:, :37].amax(1, True)
        # Public features in four groups: estimated return, wait quality,
        # safety of this discard / future folding options, and placement.
        feats = torch.cat(
            [
                points.clamp(0, 1),
                row(658),
                p,
                relative,
                (live / 8).clamp_max(2),
                (live >= 5).float(),
                row(520),
                row(631),
                row(629),
                direct,
                safer,
                suji,
                seen,
                isolated,
                pick(indicator),
                (safe_count / 5).clamp_max(1),
                (1 - safer) * row(520),
                (1 - safer) * p,
                dealer,
                dealer_threat,
                row(13),
                gap.clamp(-3, 3),
                lead.clamp(-3, 3),
                ((own - rival) * 10).clamp(-3, 3),
                late,
                late * gap.clamp(-3, 3),
                close * late,
                row(22),
                (points * 3 + gap).clamp(-3, 3),
                (base_gap / 4).clamp(-2, 2),
            ],
            1,
        )
        return feats, active, quiet, after

    def estimate(self, features):
        return self.head(((features - self.mu) / self.sd).clamp(-3, 3))

    def with_features(self, x, mask, kan=None):
        y = self.base(x, mask, kan)
        f, active, quiet, after = self.inputs(x, mask, y, kan)
        bonus = self.scale * self.estimate(f).clamp(-1.5, 1.5)
        return torch.where(active & self.slot, y + bonus, y), f, active, quiet, after

    def forward(self, x, mask, kan=None):
        return self.with_features(x, mask, kan)[0]


def init(pool):
    check_pool(pool)
    net = DamaNet().eval()
    net.base.load_state_dict(torch.load(pool / (START + ".pt"), weights_only=True, map_location="cpu"))
    verify_initial(net, pool / (START + ".onnx"))
    return net
