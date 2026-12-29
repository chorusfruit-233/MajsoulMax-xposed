"""Fit a sanma win/continue head without changing the other actions of the shipped policy."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F
from train import C, Export, Policy, rows, warm_start


def context(x, mask):
    # Only observations available at decision time. The EV planes are
    # estimates from the encoder, not points or ura from the game result.
    scores = x[:, [C(i) for i in (7, 9, 11)], 0]
    gaps = (scores[:, 1:] - scores[:, :1]) * 5
    near = gaps.amin(1)
    far = gaps.amax(1)
    wind = x[:, C(23)]
    waits = x[:, C(628)]
    return torch.stack(
        (
            mask[:, 43].float(),
            x[:, C(637), 0],
            x[:, C(24), 27],
            x[:, C(25), 0],
            wind[:, 28],
            wind[:, 29],
            x[:, C(19), 0],
            x[:, C(21), 0],
            x[:, C(22), 0],
            x[:, C(13), 0],
            scores[:, 0],
            near,
            far,
            (near > 0).float(),
            x[:, C(657), 0],
            x[:, C(658), 0],
            x[:, C(625), 0],
            x[:, C(626), 0],
            waits.sum(1) / 4,
            (waits * (1 - x[:, C(609)])).sum(1) / 3,
            x[:, C(641), 0],
            x[:, C(609)].mean(1),
        ),
        1,
    )


def make_head():
    return nn.Sequential(nn.Linear(22, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))


class WinPolicy(nn.Module):
    def __init__(self, base, head):
        super().__init__()
        self.base = base
        self.head = head

    def forward(self, x, mask):
        scores = self.base(x, mask)
        # Action 41 competes against the strongest legal continuation, which
        # can be a discard, pass, North, etc. Preserve every other logit.
        other = torch.cat((scores[:, :41], scores[:, 42:]), 1)
        best = other.amax(1, keepdim=True).clamp_min(-1e4)
        win = best - self.head(context(x, mask))
        return torch.cat(
            (scores[:, :41], torch.where(mask[:, 41:42], win, scores[:, 41:42]), scores[:, 42:]), 1
        )


def samples(data, indices):
    batch = rows(data, indices)
    mask = batch[:, 1:45].bool()
    if not len(batch) or not mask[:, 41].all() or not (mask.sum(1) >= 2).all():
        raise ValueError("Expected win-only shards with a legal alternative")
    if not mask.gather(1, batch[:, :1].long()).all():
        raise ValueError("The recorded action is illegal in the replay")
    x = batch[:, 45:].reshape(len(batch), -1, 34).float() / 255
    return context(x, mask), (batch[:, 0:1] != 41).float()


def metrics(head, sample):
    x, y = sample
    with torch.no_grad():
        scores = head(x)
        pred = scores[:, 0] > 0
        passed = y[:, 0].bool()
        result = {"choices": len(x), "bce": F.binary_cross_entropy_with_logits(scores, y).item()}
        for label, idx in (("ron", x[:, 0] == 1), ("tsumo", x[:, 0] == 0)):
            result[label] = {
                "total": int(idx.sum()),
                "declined": int((passed & idx).sum()),
                "predicted_decline": int((pred & idx).sum()),
                "correct_decline": int((pred & passed & idx).sum()),
            }
    return result


def fit(sample, epochs, validation=None):
    torch.manual_seed(6155)
    head = make_head()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    best = (float("inf"), 0)
    x, y = sample
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(x)).split(256):
            loss = F.binary_cross_entropy_with_logits(head(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if validation is not None:
            best = min(best, (metrics(head, validation)["bce"], epoch))
    return head.eval(), best[1]


def export(net, path, baseline):
    obs = torch.zeros(1, 780, 34)
    mask = torch.ones(1, 44, dtype=torch.bool)
    torch.onnx.export(
        net,
        (obs, mask),
        path,
        input_names=["obs", "mask"],
        output_names=["scores"],
        opset_version=17,
        dynamo=False,
    )
    old, new = [ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]) for p in (baseline, path)]
    for i in range(64):
        obs.uniform_()
        mask = torch.rand_like(mask.float()) > 0.5
        mask[0, 41] = bool(i % 2)
        feed = {"obs": obs.numpy(), "mask": mask.numpy()}
        result = new.run(None, feed)[0]
        np.testing.assert_allclose(result, net(obs, mask).detach().numpy(), rtol=1e-4, atol=1e-4)
        other = np.arange(44) != (41 if i % 2 else -1)
        np.testing.assert_array_equal(result[:, other], old.run(None, feed)[0][:, other])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "baseline", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.baseline.resolve() == args.out.resolve():
        parser.error("Use a separate output path for the experimental model")
    torch.set_num_threads(1)
    base = Policy().eval().requires_grad_(False)
    warm_start(base, args.baseline)
    # Choose duration on an inner game-disjoint split, then refit on 2850
    # games. The first 150 games stay entirely outside model selection.
    _, duration = fit(samples(args.data, range(3, 53)), 60, samples(args.data, range(53, 60)))
    train = samples(args.data, range(3, 60))
    head, _ = fit(train, duration)
    result = {
        "epochs": duration,
        "training": metrics(head, train),
        "held_out": metrics(head, samples(args.data, range(3))),
    }
    print(json.dumps(result, indent=2), flush=True)
    export(Export(WinPolicy(base, head)).eval(), args.out, args.baseline)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
