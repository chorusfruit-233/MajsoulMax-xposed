"""Predict the incremental return of declaring, irrespective of watch04's preference."""

import torch
from strike import START, check_pool
from strike_cases import MAX_GAP
from strike_net import StrikeNet
from torch import nn
from train_league import verify_initial

# Retain placement, estimated value, wait quality, turn and safety. Exclude
# parent direction, signed features, score gap and alternative-discard features.
PUBLIC = (0, 1, 2, *range(6, 16), *range(17, 21), 22, 23, 24, *range(30, 42))


class ValueNet(StrikeNet):
    def __init__(self):
        super().__init__()
        self.register_buffer("public", torch.tensor(PUBLIC))
        self.head = nn.Sequential(nn.Linear(len(PUBLIC), 12), nn.Tanh(), nn.Linear(12, 8))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def predict(self, z):
        x = ((z - self.mu) / self.sd).clamp(-3, 3)
        return self.head(x.index_select(1, self.public))

    @staticmethod
    def allowed(z):
        # Promote dama to riichi only. A contested promotion must keep
        # the exact discard in the declarer's river and cannot risk a lead.
        quiet = z[:, 0:1] == 0
        safe = (z[:, 22:23] > 0) & (z[:, 2:3] == 0)
        return (z[:, 3:4] > 0) & (quiet | safe)

    def bonus(self, z):
        win, deal, points, rank, heavy, first, last, final = self.predict(z).split(1, 1)
        value = (
            0.85 * win
            - 1.8 * deal
            - heavy
            + 1.10 * points
            + 0.25 * rank
            + 0.90 * first
            - 0.50 * last
            + 0.10 * final
        )
        ok = self.allowed(z) & (points > 0) & (deal <= 0.04) & (heavy <= 0.025)
        return (self.scale * value).clamp(0, MAX_GAP + 0.01) * ok.float()


def init(pool):
    check_pool(pool)
    model = ValueNet().eval()
    model.base.load_state_dict(torch.load(pool / (START + ".pt"), map_location="cpu", weights_only=True))
    verify_initial(model, pool / (START + ".onnx"))
    return model


class GuardedValueNet(ValueNet):
    """Use the identical weights with a stricter terminal and loss check."""

    def bonus(self, z):
        _, deal, _, _, heavy, first, last, final = self.predict(z).split(1, 1)
        safe = (first >= 0) & (last <= 0) & (final > 0) & (deal <= 0.02) & (heavy <= 0.01)
        return super().bonus(z) * safe.float()
