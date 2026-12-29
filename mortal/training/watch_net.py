"""Look at both opponents even when neither has announced riichi."""

import torch
from tempo import START, check_pool
from tempo_cases import MAX_GAP
from tempo_net import WIDTH, TempoNet
from torch import nn
from train import C
from train_league import verify_initial


class WatchNet(TempoNet):
    def __init__(self):
        super().__init__()
        width = WIDTH + 20
        self.head = nn.Sequential(nn.Linear(width, 12), nn.Tanh(), nn.Linear(12, 5))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.mu = torch.zeros(1, width)
        self.sd = torch.ones(1, width)

    def inputs(self, x, mask, kan=None):
        y, z, gate, lo, hi, gap = super().inputs(x, mask, kan)
        core = self.base.base.base
        mapping = self.base.base.mapping
        old, new = mapping[lo], mapping[hi]
        extra = []
        for river, recency, first, dora, declared in ((532, 322, 566, 522, 625), (539, 517, 586, 523, 626)):
            passed = x[:, C(river)]
            suji = (passed @ core.suji).clamp(0, 1)
            opened = x[:, C(first)].amax(1, True)
            value = x[:, C(dora), :1]
            quiet = 1 - x[:, C(declared), :1]
            unseen = 1 - x[:, C(609)]
            risk = quiet * (1 - passed) * (1 - 0.45 * suji) * unseen * (1 + opened + value)
            extra.extend([opened, value])
            for plane in (passed, suji, x[:, C(recency)], risk):
                before = plane.gather(1, old)
                extra.extend([before, plane.gather(1, new) - before])
        return y, torch.cat([z, *extra], 1), gate, lo, hi, gap

    def bonus(self, z):
        win, deal, points, rank, heavy = self.predict(z).split(1, 1)
        utility = win - 1.5 * deal - 0.75 * heavy + 0.50 * points + 0.25 * rank
        # Don't replace a safer discard with a riskier one late or against
        # an exposed hand unless the alternate is a direct tenpai improvement.
        late = z[:, 6:7] < 0.42
        risky = ((z[:, 41:42] > 0.45) & (late | (z[:, 32:33] > 0))) | (
            (z[:, 51:52] > 0.45) & (late | (z[:, 42:43] > 0))
        )
        improve = z[:, 15:16] > z[:, 14:15]
        return (self.scale * utility).clamp(0, MAX_GAP + 0.01) * (~risky | improve).float()


def init(pool):
    check_pool(pool)
    model = WatchNet().eval()
    model.base.load_state_dict(torch.load(pool / (START + ".pt"), map_location="cpu", weights_only=True))
    verify_initial(model, pool / (START + ".onnx"))
    return model
