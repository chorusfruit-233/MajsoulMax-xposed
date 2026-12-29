"""A learned nonnegative adjustment for closed structural yakuman win offers."""

import math
from io import BytesIO

import onnx
import torch
from onnx import helper as oh
from rare_hands import ENDS, FAMILIES, ORPHANS
from torch import nn
from torch.nn import functional as F


def patterns(counts, last, mask):
    # Counts include a self-draw. On ron plane 639 contains the opponent's
    # discarded tile. An open meld or an ankan leaves fewer than 14 tiles.
    c = counts + last
    ron = mask[:, 43:44]
    full = (c.sum(1, True) == 14) & (last.sum(1, True) == ron.float()) & (c.amax(1, True) <= 4)
    full = full & (c[:, 1:8].sum(1, True) == 0) & mask[:, 41:42]
    triplets = (c == 3).float()
    pairs = (c == 2).float()
    wind = c[:, 27:31]
    wind_trips = (wind >= 3).float().sum(1, True)
    concealed = (
        (triplets.sum(1, True) == 4) & (pairs.sum(1, True) == 1) & (~ron | ((pairs * last).sum(1, True) == 1))
    )

    def gates(suit):
        return (
            (suit.sum(1, True) == 14) & (suit.amin(1, True) >= 1) & (suit[:, :1] >= 3) & (suit[:, -1:] >= 3)
        )

    kinds = [
        c[:, ORPHANS].amin(1, True) >= 1,
        concealed,
        c[:, 31:34].amin(1, True) >= 3,
        (wind_trips == 3) & (wind.amin(1, True) >= 2),
        wind_trips == 4,
        c[:, 27:34].sum(1, True) == 14,
        c[:, ENDS].sum(1, True) == 14,
        c[:, [19, 20, 21, 23, 25, 32]].sum(1, True) == 14,
        gates(c[:, 9:18]) | gates(c[:, 18:27]),
    ]
    return torch.cat(kinds, 1) & full


def gap(y):
    return y[:, 41:42] - torch.cat((y[:, :41], y[:, 42:]), 1).amax(1, True)


class Calibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(2, len(FAMILIES)))
        self.shortfall = nn.Parameter(torch.zeros(()))

    def correction(self, flags, ron, margin):
        # One trainable offset per family and win type. Average when
        # patterns overlap. The shortfall is relative to the strongest
        # legal action in the parent, including North and riichi.
        weights = flags.float()
        selected = torch.where(ron, self.offset[1:2], self.offset[:1])
        bias = (selected * weights).sum(1, True) / weights.sum(1, True).clamp_min(1)
        return F.softplus(bias + self.shortfall * (-margin).clamp_min(0))

    def forward(self, obs, mask, prior):
        flags = patterns(obs[:, :4].sum(1), obs[:, 639], mask)
        eligible = flags.any(1, True) & (obs[:, 655, :1] == 1) & (obs[:, 638, :1] == 0)
        delta = self.correction(flags, mask[:, 43:44], gap(prior))
        win = prior[:, 41:42]
        return torch.cat((prior[:, :41], torch.where(eligible, win + delta, win), prior[:, 42:]), 1)


def lower_bound(model):
    """Lower bound for a corrected, eligible win logit minus the best alternative.

    On a pre-existing deficit d >= 0 the new margin is softplus(b + s*d) - d.
    All mixtures of simultaneous patterns have b at least the smallest offset.
    The minimum occurs at d=0 or where sigmoid(b + s*d) equals 1/s.
    """
    bias = model.offset.detach().min().item()
    slope = model.shortfall.detach().item()
    if slope <= 1:
        raise ValueError("This slope cannot certify all positive deficits")
    deficit = max(0.0, (-math.log(slope - 1) - bias) / slope)
    return math.log1p(math.exp(bias + slope * deficit)) - deficit


def export(parent, model, dest):
    """Append a batch-one conditional without tracing or re-exporting the frozen network."""
    data = BytesIO()
    torch.onnx.export(
        model.eval(),
        (torch.zeros(1, 780, 34), torch.ones(1, 44, dtype=torch.bool), torch.zeros(1, 44)),
        data,
        input_names=["obs", "mask", "prior"],
        output_names=["lifted"],
        opset_version=17,
        dynamo=False,
    )
    head = onnx.compose.add_prefix(onnx.load_from_string(data.getvalue()), "rare/").graph
    joint = onnx.load(parent)
    g = joint.graph
    assert [v.name for v in g.input] == ["obs", "mask"] and [v.name for v in g.output] == ["scores"]
    assert g.node[-1].output[0] == "scores" and len(g.node[-1].output) == 1
    g.node[-1].output[0] = "before_rare"
    mapping = {"rare/obs": "obs", "rare/mask": "mask", "rare/prior": "before_rare"}
    assert {v.name for v in head.input} == mapping.keys()
    for node in head.node:
        for i, src in enumerate(node.input):
            node.input[i] = mapping.get(src, src)
    del head.input[:]
    head.name = "rare_hand"
    bypass = oh.make_graph(
        [oh.make_node("Identity", ["before_rare"], ["rare/unchanged"])],
        "no_offer",
        [],
        [oh.make_tensor_value_info("rare/unchanged", onnx.TensorProto.FLOAT, [1, 44])],
    )
    g.initializer.append(oh.make_tensor("win_index", onnx.TensorProto.INT64, [2], [0, 41]))
    g.node.extend(
        [
            oh.make_node("GatherND", ["mask", "win_index"], ["offer"], name="win_available"),
            oh.make_node(
                "If", ["offer"], ["scores"], name="win_calibration", then_branch=head, else_branch=bypass
            ),
        ]
    )
    onnx.checker.check_model(joint, full_check=True)
    onnx.save_model(joint, dest)
    verify_parent(parent, dest)


def verify_parent(parent, dest):
    updated = onnx.load(dest)
    g = updated.graph
    assert [n.name for n in g.node[-2:]] == ["win_available", "win_calibration"]
    assert g.initializer[-1].name == "win_index"
    del g.node[-2:]
    del g.initializer[-1]
    assert g.node[-1].output[0] == "before_rare"
    g.node[-1].output[0] = "scores"
    assert updated.SerializeToString() == parent.read_bytes()
