"""A conservative promotion of an available value-honor pon in quiet hands."""

import torch
from shape_net import HIDDEN, MEMBERS, head
from strike import START, check_pool
from torch import nn
from train import C
from train_league import verify_initial
from watch_net import WatchNet

WIDTH = 46


class HonorNet(nn.Module):
    uses_kan_flag = True
    stable_live_sum = True
    yakuhai = True

    def __init__(self):
        super().__init__()
        self.base = WatchNet().eval().requires_grad_(False)
        self.head = head(MEMBERS * HIDDEN, WIDTH)
        self.register_buffer("mu", torch.zeros(1, WIDTH))
        self.register_buffer("sd", torch.ones(1, WIDTH))
        self.register_buffer("scale", torch.tensor(0.0))

    def inputs(self, x, mask, kan=None):
        y = self.base(x, mask, kan)

        def r(i):
            return x[:, C(i), :1]

        def plane(i):
            return x[:, C(i)]

        def total(v):
            return v.sum(1, True)

        called = plane(639)

        def on_tile(i):
            return total(plane(i) * called)

        dragon = total(called[:, 31:34])
        wind = total(called[:, 27:30])
        round_wind = on_tile(23)
        seat_wind = on_tile(24)
        scoring = (dragon > 0) | ((wind > 0) & (round_wind + seat_wind > 0))
        south = plane(23)[:, 28:29]
        own = r(7)
        lead = ((own - torch.maximum(r(9), r(11))) * 10).clamp(-3, 3)
        cushion = ((own - torch.minimum(r(9), r(11))) * 10).clamp(-3, 3)
        allowed = mask[:, 39:40] & mask[:, 43:44] & (mask.float().sum(1, True) == 2)
        if kan is not None:
            allowed = allowed & (kan == 0)
        # Both declarations and accepted riichi count, including the
        # discard that would have completed an opponent's declaration.
        safe = r(622) + r(623) + r(625) + r(626) + r(629) + r(630) + r(637) == 0
        safe = safe & ((plane(571) + plane(591)).amax(1, True) == 0)
        safe = safe & (south * r(13) == 0) & (r(520) * 255 >= 90) & (r(631) + r(632) + r(633) > 0)
        gap = y[:, 39:40] - y[:, 43:44]
        gate = allowed & safe & scoring & (gap < 0) & (gap >= -3)
        effective = on_tile(728)
        doubles = round_wind * seat_wind
        bonus = (12 * r(521)).round() + r(641)
        rich = ((doubles + bonus) >= 2).float()
        one, two, three = plane(0), plane(1), plane(2)
        pairs = two - three
        seen = plane(609)
        waits = plane(728)
        free = 1 - seen
        feats = [
            r(631),
            r(632),
            r(633),
            effective,
            bonus / 4,
            doubles,
            rich,
            r(520),
            gap.clamp(-3, 0) / 3,
            r(13),
            south,
            plane(24)[:, 27:28],
            lead,
            cushion,
            r(25),
            dragon,
            r(641),
            round_wind,
            seat_wind,
            r(658),
            r(657),
            r(746),
            r(729),
            r(750),
            r(731),
            total(waits * free) / 10,
            total(waits) / 12,
            total(pairs) / 5,
            total(pairs * free) / 2,
            total(three) / 3,
            total(one[:, 27:]) / 5,
            total(pairs[:, 27:]) / 3,
            total(one[:, 9:18] + two[:, 9:18] + three[:, 9:18]) / 13,
            total(one[:, 18:27] + two[:, 18:27] + three[:, 18:27]) / 13,
            plane(546).amax(1, True),
            plane(551).amax(1, True),
            r(522),
            r(523),
            plane(566).amax(1, True),
            plane(586).amax(1, True),
            on_tile(609),
            total(plane(532) * waits) / 6,
            total(plane(539) * waits) / 6,
            total(plane(628)) / 5,
            r(5),
            r(6),
        ]
        return y, torch.cat(feats, 1), gate, gap

    def predict(self, z):
        return self.head(((z - self.mu) / self.sd).clamp(-3, 3))

    def bonus(self, z):
        wins, deal, points, rank, heavy, first, last, big, live, wide, early = self.predict(z).split(1, 1)
        # Reward the speed of opening only if we can make progress or
        # the hand has value. Penalize giving up an expensive closed win.
        utility = (
            0.55 * wins - 1.55 * deal - 0.95 * heavy + 1.1 * points + 0.3 * rank + 0.65 * first - 0.55 * last
        )
        utility = utility + 0.75 * big + 0.04 * live + 0.09 * wide + 0.02 * early
        useful = (z[:, 3:4] > 0) | (z[:, 6:7] > 0) | (z[:, :1] > 0)
        return (self.scale * utility).clamp(0, 3.01) * useful.float()

    def forward(self, x, mask, kan=None):
        y, z, gate, _ = self.inputs(x, mask, kan)
        return torch.where(gate & (self.base.base.slots == 39), y + self.bonus(z), y)


def init(pool):
    check_pool(pool)
    net = HonorNet().eval()
    net.base.load_state_dict(torch.load(pool / (START + ".pt"), map_location="cpu", weights_only=True))
    verify_initial(net, pool / (START + ".onnx"))
    return net
