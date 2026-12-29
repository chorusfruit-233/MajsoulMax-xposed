"""One-sided, learned riichi adjustment on top of an immutable dama04."""

import torch
from dama import DamaNet
from guard import START, check_pool
from torch import nn
from train_league import verify_initial

# Estimated value, probability, copies, tiles left, threats, folding options
# and score pressure, using the existing public v5 inputs.
FIELDS = [0, 2, 4, 6, 7, 11, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
WIDTH = len(FIELDS) + 3
CAP = 1.8


class GuardNet(nn.Module):
    uses_kan_flag = True

    def __init__(self):
        super().__init__()
        self.base = DamaNet().eval().requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(WIDTH, 10), nn.Tanh(), nn.Linear(10, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("mu", torch.zeros(1, WIDTH))
        self.register_buffer("sd", torch.ones(1, WIDTH))
        self.register_buffer("scale", torch.tensor(0.0))
        self.register_buffer("fields", torch.tensor(FIELDS))

    @staticmethod
    def scope(features, active):
        copies = features[:, 4:5] * 8
        open_risk = features[:, 10:11] == 0
        narrow = (copies >= 1) & (copies < 5)
        isolated = features[:, 13:14] > 0
        seen = features[:, 12:13]
        no_suji = features[:, 11:12] == 0
        risk = open_risk & ((~isolated & no_suji & (seen < 0.625)) | (isolated & (seen < 0.375)))
        return active & open_risk & narrow, risk.float()

    def inputs(self, x, mask, kan=None):
        scores, f, high, quiet, after = self.base.with_features(x, mask, kan)
        scope, risk = self.scope(f, high)
        gap = (scores[:, 37:38] - scores[:, :37].amax(1, True)).clamp(-4, 4)
        bonus = (gap - 4 * f[:, 29:30]).clamp(-3, 3)
        z = torch.cat((f.index_select(1, self.fields), gap, bonus, risk), 1)
        return scores, z, scope, quiet, after, high, f

    def predict(self, z):
        return self.head(((z - self.mu) / self.sd).clamp(-3, 3))

    @staticmethod
    def advantage(z, pred):
        # Forecasted excess deal-ins and lower partial moments use their
        # training scales of 3x and 2x. Negative tail losses matter most
        # with few outs, an exposed discard and a lead to defend.
        risk = z[:, -1:]
        shortage = (1 - 2 * z[:, 2:3]).clamp(0, 1)
        defend = z[:, 12:13] * z[:, 16:17]
        tail = 0.25 + 0.24 * risk + 0.16 * shortage + 0.18 * defend
        return pred[:, :1] - pred[:, 1:2] / 3 - tail * pred[:, 2:3].clamp_min(0) / 2

    def penalty(self, z):
        edge = self.advantage(z, self.predict(z))
        sensitivity = 0.60 + 0.40 * z[:, -1:]
        return (self.scale * sensitivity * (-edge).clamp_min(0)).clamp_max(CAP)

    def forward(self, x, mask, kan=None):
        scores, z, scope, *_ = self.inputs(x, mask, kan)
        return torch.where(scope & self.base.slot, scores - self.penalty(z), scores)


def init(pool):
    check_pool(pool)
    model = GuardNet().eval()
    model.base.load_state_dict(torch.load(pool / (START + ".pt"), map_location="cpu", weights_only=True))
    verify_initial(model, pool / (START + ".onnx"))
    return model
