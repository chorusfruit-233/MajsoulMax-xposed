"""Estimate match placement after a simulated hand, using disjoint complete games.

This is a training label only. The app never receives future scores, a wall,
opponents' tiles, or this estimator. Exact final ranks replace estimates when
the hand ends the match.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from evaluate_selfplay import ORIGINAL_SHA, digest
from south_cases import histories, read_game
from torch import nn

SOURCE = (2200000, 2400000)
PARENT = "south08"
PARENT_SHA = "5c436c0d219b0939d5dc5698df92b72523d03a93a649e9adbfdf991ee59ef3bf"


def block(job):
    records, first = job
    out = []
    for seed in range(first, first + 8):
        for seat in range(3):
            hands, scores = histories(read_game(records, first, seed, seat, PARENT))
            order = np.argsort(-np.array(scores), kind="stable")
            for hand in hands[1:]:
                e = hand[0]
                k = 3 * "ESW".index(e["bakaze"]) + e["kyoku"] - 1
                out.append((seed, seat, k, *e["scores"], order[0], order[-1]))
    return np.array(out, np.int32)


def collect(root, paths, workers):
    jobs = []
    for records, source in zip(paths, SOURCE, strict=True):
        m = json.loads((records.parent / "manifest.json").read_text())
        assert (m["first"], m["seeds"], m["opponent"], m["sha256"][PARENT]) == (
            source,
            1024,
            ORIGINAL_SHA,
            PARENT_SHA,
        )
        jobs.extend((records, first) for first in range(source, source + 1024, 8))
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        data = np.concatenate(list(pool.map(block, jobs)))
    np.savez_compressed(root / "standings.npz", data=data)
    print("standings", len(data), "seconds", round(time.monotonic() - start, 1), flush=True)


def features(k, scores):
    # Share a scorer across seats. Normalize gaps by approximate time left.
    seat = torch.arange(3).view(1, 3)
    dealer = k[:, None] % 3
    turns = (6 - k[:, None]).clamp(1, 6)
    spread = turns.sqrt() * 10000
    relative = (scores - scores.float().mean(1, True)) / spread
    r1, r2 = relative.roll(1, 1), relative.roll(2, 1)
    lead = relative - torch.maximum(r1, r2)
    cushion = relative - torch.minimum(r1, r2)
    totals = (105000 - scores.sum(1, True)) / 5000
    return torch.stack(
        [
            relative,
            lead,
            cushion,
            (lead >= 0).float(),
            (cushion >= 0).float(),
            (seat == dealer).float(),
            (((seat - dealer) % 3) < turns).float(),
            (seat.expand_as(relative) - 1).float(),
            totals.expand_as(relative),
            ((6 - turns) / 5).expand_as(relative),
        ],
        2,
    ).clamp(-5, 5)


def model():
    return nn.Sequential(nn.Linear(10, 24), nn.Tanh(), nn.Linear(24, 2))


def train(root):
    torch.set_num_threads(1)
    torch.manual_seed(31122)
    with np.load(root / "standings.npz", allow_pickle=False) as f:
        data = torch.from_numpy(f["data"]).long()
    assert len(torch.unique(data[:, 0])) <= 2048 and all(
        int(((data[:, 0] >= k) & (data[:, 0] < k + 1024)).sum()) > 0 for k in SOURCE
    )
    assert (
        ((data[:, 0, None] - torch.tensor(SOURCE)).ge(0) & (data[:, 0, None] - torch.tensor(SOURCE)).lt(1024))
        .any(1)
        .all()
    )
    x = features(data[:, 2], data[:, 3:6])
    y = data[:, 6:8]
    split = (data[:, 0] % 10000) < 896
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.04)
    ids = torch.where(split)[0]
    for epoch in range(16):
        if epoch in (8, 12):
            opt.param_groups[0]["lr"] *= 0.4
        for ix in ids[torch.randperm(len(ids))].split(512):
            logits = net(x[ix])
            loss = nn.functional.cross_entropy(logits, y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        dev = net(x[~split])
        truth = nn.functional.one_hot(y[~split], 3).transpose(1, 2)
        metric = {
            "train": int(split.sum()),
            "dev": int((~split).sum()),
            "epochs": 16,
            "seed": 31122,
            "nll": float(nn.functional.cross_entropy(dev, y[~split])),
            "uniform_nll": float(np.log(3)),
            "brier": ((dev.softmax(1) - truth).square().sum(1)).mean(0).tolist(),
            "uniform_brier": [2 / 3, 2 / 3],
            "source": digest(root / "standings.npz"),
        }
        assert metric["nll"] < metric["uniform_nll"] and max(metric["brier"]) < 2 / 3
    torch.save(net.state_dict(), root / "standings.pt")
    (root / "standings.json").write_text(json.dumps(metric, indent=2) + "\n")
    print(metric, flush=True)


def terminal(k, scores, repeat, abort):
    # Exact end rule of the pinned reference arena (35k start, 30k end).
    dealer = k % 3
    winner = scores.argmax(1)
    high = scores.amax(1) >= 30000
    tobi = scores.amin(1) < 0
    renchan_end = repeat & ~abort & (winner == dealer)
    end = tobi | ((k >= 5) & high & (~repeat | renchan_end)) | ((k + (~repeat).long()) >= 9)
    return end


@torch.no_grad()
def estimate(root, rows, hands, matches):
    net = model().eval()
    net.load_state_dict(torch.load(root / "standings.pt", map_location="cpu", weights_only=True))
    y = torch.from_numpy(hands).long()
    shape = y.shape[:-1]
    k = torch.tensor([d["round"] for d in rows])[:, None, None].expand(shape).reshape(-1)
    seats = torch.tensor([d["seat"] for d in rows])[:, None, None].expand(shape).reshape(-1)
    y = y.reshape(-1, y.shape[-1])
    scores = y[:, :3]
    repeat = y[:, 7].bool()
    end = terminal(k, scores, repeat, y[:, 8].bool())
    np.testing.assert_array_equal(end.reshape(shape)[:, 0].numpy(), matches[:, :, 10] == 1)
    idx = torch.arange(len(scores))
    ranks = scores.argsort(dim=1, descending=True, stable=True)
    target = torch.stack((ranks[:, 0] == seats, ranks[:, 2] == seats), 1).float()
    out = target.clone()
    for part in idx[~end].split(8192):
        z = features(k[part] + (~repeat[part]).long(), scores[part])
        out[part] = net(z).softmax(1)[torch.arange(len(part)), seats[part]]
    assert torch.isfinite(out).all()
    return out.reshape(*shape, 2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("records", nargs="*", type=Path)
    p.add_argument("--workers", default=2, type=int)
    args = p.parse_args()
    if args.records:
        collect(args.root, args.records, args.workers)
    train(args.root)
