"""Train a masked tile policy on the Mateces v5 data. See mortal/README.md."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from dataset import CHANNELS, WIDTH
from torch import nn
from torch.nn import functional as F

TILES = [0, *range(8, 34)]
# Which indicator gives each tile dora? In sanma 1m and 9m alternate.
PREV = [8, 0, 17, *range(9, 17), 26, *range(18, 26), 30, 27, 28, 29, 33, 31, 32]
# Raw per-tile inputs in the pinned encoder's v5 ordering. Additional
# features below use dora indicators, red fives and pooled acceptance.
# fmt: off
INPUTS = [
    0, 1, 2, 3, 7, 9, 11, 13, 19, 21, 22, 23, 24, 25, 129, 322, 323, 324, *range(517, 526),
    532, 539, 546, 551, 566, 571, 586, 591, *range(606, 611), 613, 616, 619, 622, 623,
    *range(628, 635), 637, *range(639, 649), *range(651, 655), 658,
    727, 728, 729, 731, 733, 746, 750, 763, 767,
]
# fmt: on
C = CHANNELS.index


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        # Give the same network a view of each candidate's neighborhood.
        # Never cross a suit boundary or form a run from honor tiles.
        neighbors = [
            [t + d if 9 <= t < 27 and t // 9 == (t + d) // 9 else 1 for t in TILES] for d in (-2, -1, 1, 2)
        ]
        flags = [
            [
                t in (0, 8),
                t >= 27,
                t >= 31,
                t == 30,
                t in (9, 17, 18, 26),
                t in (10, 16, 19, 25),
                t in (13, 22),
            ]
            for t in TILES
        ]
        self.register_buffer("flags", torch.tensor(flags, dtype=torch.float32))
        self.register_buffer("neighbors", torch.tensor(neighbors).flatten())
        self.register_buffer("keep", torch.tensor([C(i) for i in INPUTS]))
        self.register_buffer(
            "red",
            torch.tensor([t == 13 for t in TILES] + [t == 22 for t in TILES], dtype=torch.float32).view(
                2, 27
            ),
        )
        self.register_buffer(
            "suit",
            torch.tensor(
                [[int(9 <= t < 27 and t // 9 == i // 9) for i in TILES] for t in range(34)],
                dtype=torch.float32,
            ),
        )
        width = len(INPUTS) + 12 + 7 + 6
        self.local = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 48), nn.ReLU())
        self.pool = nn.Linear(48, 48)
        self.tile = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1))
        self.special = nn.Sequential(nn.Linear(48 * 3, 64), nn.ReLU(), nn.Linear(64, 7))

    def features(self, feats, x):
        return feats

    def forward(self, x, mask):
        feats, called = self.prepare_tiles(x)
        return self.score_tiles(feats, called, mask)

    def prepare_tiles(self, x):
        # Depends on observations and constant buffers only. The joint
        # trainer can cache this transformation across epochs.
        raw = x.index_select(1, self.keep)[:, :, TILES].transpose(1, 2)
        nb = x[:, [0, 1, C(609)]].index_select(2, self.neighbors).reshape(-1, 12, 27).transpose(1, 2)
        counts = x[:, :4].sum(1)
        suit = (counts @ self.suit) / 12
        red = x[:, 5:7, 0] @ self.red
        dora = x[:, C(26) : C(29) + 1].sum(1)[:, PREV]
        live = x[:, -2:, TILES]
        relative = live[:, 0] / live[:, 0].amax(1, keepdim=True).clamp_min(0.01)
        stats = torch.stack((suit, red, dora, relative, live[:, 0], live[:, 1]), dim=2)
        feats = torch.cat([raw, nb, self.flags.expand(x.shape[0], -1, -1), stats], dim=2)
        return self.features(feats, x), x[:, C(639), TILES]

    def score_tiles(self, feats, called_tiles, mask):
        h = self.local(feats)
        pool = h.amax(1)
        hidden = h + self.pool(pool).unsqueeze(1)
        tiles = self.tile(hidden).squeeze(2)
        called = (h * called_tiles.unsqueeze(-1)).sum(1)
        actions = self.special(torch.cat((pool, called, h[:, 23]), dim=1))
        # Red fives share their regular tile's logit. Prefer the plain copy
        # only when both are legal, e.g. outside a restricted riichi discard.
        red5 = tiles[:, [6, 15]] - 8 * mask[:, [13, 22]].float()
        pad = tiles[:, :1].expand(-1, 7)
        scores = torch.cat((tiles[:, :1], pad, tiles[:, 1:], pad[:, :1], red5, actions), 1)
        return scores.masked_fill(~mask, -1e8)


class Export(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs, mask):
        required = obs[:, 659:727].reshape(1, 2, 34, 34)
        weighted = required * (1 - obs[:, 609:610]).unsqueeze(1)
        if getattr(self.policy, "stable_live_sum", False):
            # Match reduction order across PyTorch and ONNX around 8-bit
            # rounding boundaries. Legal v5 inputs are exact quarter counts.
            total = weighted[..., :32]
            for half in (16, 8, 4, 2, 1):
                total = total[..., :half] + total[..., half:]
            copies = total[..., 0] + (weighted[..., 32] + weighted[..., 33])
        else:
            copies = weighted.sum(-1)
        live = copies * (12 / 255)
        packed = torch.cat([obs[:, CHANNELS], live], dim=1)
        inputs = (packed * 255).round().clamp(0, 255) / 255
        if getattr(self.policy, "uses_kan_flag", False):
            return self.policy(inputs, mask, obs[:, 638, :1])
        return self.policy(inputs, mask)


def rows(path, indices):
    return torch.from_numpy(
        np.concatenate([np.fromfile(path / f"{i}.bin", dtype=np.uint8).reshape(-1, WIDTH) for i in indices])
    )


def batches(args, training, epoch):
    if training and epoch == 0:
        indices = torch.arange(3, args.shards)
    elif training:
        # Shuffle small groups so the dataset doesn't need to fit in RAM.
        indices = torch.randperm(args.shards - 3).add(3)
    else:
        indices = torch.arange(3)
    for group in indices.split(4):
        if args.stream:
            for i in group.tolist():
                while not (args.data / f"{i}.bin").exists():
                    time.sleep(2)
        data = rows(args.data, group.tolist())
        order = torch.randperm(len(data)) if training else torch.arange(len(data))
        for batch in order.split(1024):
            yield data.index_select(0, batch)


def warm_start(policy, path):
    """Restore this policy's parameters, including from a shipped ONNX file."""
    if path.suffix != ".onnx":
        policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return

    import onnx
    import onnxruntime as ort

    graph = onnx.load(path).graph
    tensors = {v.name: torch.from_numpy(onnx.numpy_helper.to_array(v).copy()) for v in graph.initializer}
    # torch.onnx folds transposes into unnamed MatMul constants for 3D inputs.
    # Each such matrix in this architecture has a distinct shape.
    state = {}
    for name, target in policy.state_dict().items():
        value = tensors.get("policy." + name)
        if value is None:
            (value,) = (
                t.T.contiguous()
                for key, t in tensors.items()
                if key.startswith("onnx::MatMul") and t.ndim == 2 and t.T.shape == target.shape
            )
        state[name] = value
    policy.load_state_dict(state)

    # Detect incompatible preprocessing or model layouts before training.
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        mask = torch.ones(1, 44, dtype=torch.bool)
        for _ in range(8):
            obs = torch.rand(1, 780, 34)
            expected = session.run(None, {"obs": obs.numpy(), "mask": mask.numpy()})[0]
            np.testing.assert_allclose(Export(policy)(obs, mask).numpy(), expected, rtol=1e-4, atol=1e-4)


def fit(args):
    torch.manual_seed(6155)
    torch.set_num_threads(args.threads)
    policy = Policy()
    if args.init:
        if args.init.resolve() in (args.out.resolve(), args.out.with_suffix(".pt").resolve()):
            raise ValueError("Choose a separate output path to preserve the baseline")
        warm_start(policy, args.init)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.003)
    for epoch in range(args.epochs):
        torch.set_num_threads(1 if args.stream and epoch == 0 else args.threads)
        t = time.monotonic()
        if epoch == args.epochs - 2:
            opt.param_groups[0]["lr"] *= 0.25
        for training in (True, False):
            policy.train(training)
            with torch.set_grad_enabled(training):
                hits, total = np.zeros(44), np.zeros(44)
                for b in batches(args, training, epoch):
                    y = b[:, 0].long()
                    m = b[:, 1:45].bool()
                    x = b[:, 45:].reshape(len(b), -1, 34).float() / 255
                    logits = policy(x, m)
                    if training:
                        loss = F.cross_entropy(logits, y)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(policy.parameters(), 2)
                        opt.step()
                    win = logits.detach().argmax(1) == y
                    hits += np.bincount(y[win].numpy(), minlength=44)
                    total += np.bincount(y.numpy(), minlength=44)
                print(
                    epoch + 1,
                    "train" if training else "validation",
                    int(total.sum()),
                    round(time.monotonic() - t, 2),
                    "accuracy",
                    round(hits.sum() / total.sum(), 5),
                    "discard",
                    round(hits[:37].sum() / total[:37].sum(), 5),
                    "37..43",
                    hits[37:].astype(int).tolist(),
                    total[37:].astype(int).tolist(),
                    flush=True,
                )
        torch.save(policy.state_dict(), args.out.with_suffix(".pt"))
    export_onnx(policy, args.out)


def export_onnx(policy, path):
    obs = torch.zeros(1, 780, 34)
    legal = torch.ones(1, 44, dtype=torch.bool)
    net = Export(policy.eval())
    torch.onnx.export(
        net,
        (obs, legal),
        path,
        input_names=["obs", "mask"],
        output_names=["scores"],
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for _ in range(30):
        obs.uniform_()
        mask = torch.rand_like(legal.float()) > 0.5
        result = session.run(None, {"obs": obs.numpy(), "mask": mask.numpy()})[0]
        np.testing.assert_allclose(result, net(obs, mask).detach().numpy(), rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--init", type=Path, help="Start a new AdamW run from an existing .onnx or .pt policy"
    )
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--stream", action="store_true", help="Wait for dataset.py to finish each shard")
    parser.add_argument("--shards", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=5)
    fit(parser.parse_args())
