"""Continue the 10-epoch sanma policy with public defense and shape features."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from train import TILES, C, Export, Policy, rows, warm_start


def setup(path):
    base = Policy()
    warm_start(base, path)
    policy = StrengthPolicy()
    params = base.state_dict()
    params["local.0.weight"] = F.pad(params["local.0.weight"], (0, policy.extra))
    policy.load_state_dict(params, strict=False)
    return policy


class StrengthPolicy(Policy):
    # 6 suji/river, 3 threat, 4 public meld, 8 adjacent tile, 5 global features.
    extra = 26

    def __init__(self):
        super().__init__()
        self.local[0] = torch.nn.Linear(self.local[0].in_features + self.extra, 64)
        self.register_buffer(
            "side",
            torch.tensor(
                [[t + d if 9 <= t < 27 and t // 9 == (t + d) // 9 else 1 for t in TILES] for d in (-3, 3)]
            ).flatten(),
        )
        self.register_buffer("rivers", torch.tensor([C(i) for i in [532, 539]]))
        self.register_buffer("calls", torch.tensor([C(i) for i in range(566, 606, 5)]))
        self.register_buffer("threat", torch.tensor([C(i) for i in [622, 623]]))
        self.register_buffer("more", torch.tensor([C(i) for i in [17, 18, 625, 626, 779]]))

    def features(self, feats, x):
        rivers = x.index_select(1, self.rivers)
        suji = rivers.index_select(2, self.side).reshape(-1, 4, 27)
        ready = x.index_select(1, self.threat)[:, :, :1]
        discarded = rivers[:, :, TILES]
        # Suji and genbutsu against declaring opponents, separately for each seat.
        threat = torch.cat(
            [discarded * ready, (suji.reshape(-1, 2, 2, 27) * ready.unsqueeze(2)).sum((1, 2)).unsqueeze(1)], 1
        )
        melds = x.index_select(1, self.calls).reshape(-1, 2, 4, 34).sum(2)
        calls = torch.cat([melds[:, :, TILES], (melds @ self.suit) / 9], 1)
        neighbors = x[:, [2, 3]].index_select(2, self.neighbors).reshape(-1, 8, 27)
        extra = torch.cat(
            (suji, discarded, threat, calls, neighbors, x.index_select(1, self.more)[:, :, TILES]), 1
        )
        return torch.cat((feats, extra.transpose(1, 2)), 2)


def run(args):
    if args.out.suffix != ".onnx" or args.epochs < 1:
        raise ValueError("Choose a .onnx output path and at least one epoch")
    for source in (args.init, args.resume):
        if source and source.resolve() in (args.out.resolve(), args.out.with_suffix(".pt").resolve()):
            raise ValueError("Keep a separate output for each training run")
    torch.manual_seed(20261224)
    torch.set_num_threads(args.threads)
    policy = setup(args.init)
    if args.resume:
        policy.load_state_dict(torch.load(args.resume, map_location="cpu", weights_only=True))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.003)
    for epoch in range(args.epochs):
        if epoch == args.epochs - 1:
            optimizer.param_groups[0]["lr"] *= 0.35
        for train in (True, False):
            start = time.monotonic()
            policy.train(train)
            correct, total, discard, ndiscard = 0, 0, 0, 0
            ids = torch.randperm(57) + 3 if train else torch.arange(3)
            with torch.set_grad_enabled(train):
                for group in ids.split(4):
                    data = rows(args.data, group.tolist())
                    value = None
                    if train and args.outcomes:
                        value = torch.from_numpy(
                            np.concatenate(
                                [np.fromfile(args.outcomes / f"{i}.i32", dtype="<i4") for i in group.tolist()]
                            )
                        )
                        if len(value) != len(data):
                            raise ValueError("Point targets do not align with the training split")
                    order = torch.randperm(len(data)) if train else torch.arange(len(data))
                    for batch in order.split(1024):
                        b = data.index_select(0, batch)
                        y = b[:, 0].long()
                        mask = b[:, 1:45].bool()
                        obs = b[:, 45:].reshape(len(b), -1, 34).float() / 255
                        logits = policy(obs, mask)
                        if train:
                            losses = F.cross_entropy(logits, y, reduction="none")
                            if value is not None:
                                # Clip single-hand outcomes. Losses and neutral plays
                                # retain positive weight, even after an unlucky deal-in.
                                wt = (value[batch].float() / 10000).clamp(-1, 1).exp()
                                losses = losses * wt / wt.mean()
                            optimizer.zero_grad(set_to_none=True)
                            losses.mean().backward()
                            torch.nn.utils.clip_grad_norm_(policy.parameters(), 2)
                            optimizer.step()
                        hits = logits.detach().argmax(1) == y
                        correct += int(hits.sum())
                        total += len(b)
                        discard += int((hits & (y < 37)).sum())
                        ndiscard += int((y < 37).sum())
            print(
                epoch + 1,
                "train" if train else "validation",
                correct,
                total,
                discard,
                ndiscard,
                round(correct / total, 6),
                round(time.monotonic() - start, 2),
                flush=True,
            )
        torch.save(policy.state_dict(), args.out.with_suffix(".pt"))
    export(policy, args.out)


def export(policy, out):
    obs = torch.rand(1, 780, 34)
    mask = torch.ones(1, 44, dtype=torch.bool)
    net = Export(policy.eval())
    torch.onnx.export(
        net,
        (obs, mask),
        out,
        input_names=["obs", "mask"],
        output_names=["scores"],
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort

    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for _ in range(30):
        obs.uniform_()
        legal = torch.rand(1, 44) > 0.5
        expected = net(obs, legal).detach().numpy()
        actual = session.run(None, {"obs": obs.numpy(), "mask": legal.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("init", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--outcomes", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.0012)
    run(parser.parse_args())
