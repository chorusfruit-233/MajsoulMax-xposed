"""Paired, one-step policy improvement for high-value riichi vs legal dama."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from balance import FIXED
from dama import init
from dama_rollout import SCENARIOS, SPLIT, cases, selected
from evaluate_selfplay import ORIGINAL_SHA, digest
from train import export_onnx

SEED = 271224
SNAPSHOTS = (4, 8, 12)
STEPS = SNAPSHOTS[-1]
BATCH = 128


def utility(rows, cases, *, scenarios=SCENARIOS):
    """Value the actual hand settlement and estimate subsequent placement equity."""
    n = len(cases)
    assert rows.shape == (n, scenarios, 2, 9)
    scores = rows[..., :3].astype(float)
    seat = np.asarray([d["seat"] for d in cases])
    own = np.eye(3)[seat][:, None, None, :]
    before = np.array([d["scores"][d["seat"]] for d in cases])[:, None, None]
    kyoku = np.asarray([d["round"] for d in cases])[:, None, None]
    # A draw/renchan can extend the game. Use exact standings only if the
    # hand actually ends it under this arena's hanchan rules.
    top = np.argmax(scores, axis=-1)
    repeat = rows[..., 7].astype(bool)
    abort = rows[..., 8].astype(bool)
    over = (scores.min(-1) < 0) | (
        (kyoku >= 5) & ~abort & (~repeat | (top == kyoku % 3)) & (scores.max(-1) >= 30000)
    )
    scores = scores + np.eye(3)[top] * ((rows[..., 3] * 1000) * over)[..., None]
    last = 2 - np.argmin(scores[..., ::-1], axis=-1)
    temperature = np.sqrt(np.maximum(5 - kyoku, 0) + repeat + 0.45) * 6700

    def probability(sign):
        v = sign * scores / temperature[..., None]
        e = np.exp(v - v.max(-1, keepdims=True))
        return (own * e).sum(-1) / e.sum(-1)

    first = np.where(over, top == seat[:, None, None], probability(1))
    bottom = np.where(over, last == seat[:, None, None], probability(-1))
    delta = (scores * own).sum(-1) - before
    value = (
        np.clip(delta / 10000, -4, 4)
        + 2.4 * first
        - 0.85 * bottom
        + 0.12 * rows[..., 4]
        - 0.30 * rows[..., 5]
    )
    return value, delta, first, bottom


def weights(records):
    # A sequence of pass decisions in the same hand has one total weight.
    ids = [(e["seed"], e["seat"], e["round"], e["honba"]) for e in records]
    counts = Counter(ids)
    return np.array([1 / counts[k] for k in ids])


def load(root):
    items = cases(root)
    with np.load(root / "branches.npz", allow_pickle=False) as f:
        ids = f["ids"]
        outcomes = f["results"]
    np.testing.assert_array_equal(ids, selected(items))
    picked = [items[j] for j in ids]
    split = np.array([d["seed"] < SPLIT for d in picked])
    if sum(split) != 1390 or sum(~split) != 447:
        raise ValueError("Unexpected partition")
    x = torch.from_numpy(np.load(root / "cases.npy", allow_pickle=False)).float() / 255
    mask = torch.zeros(len(x), 44, dtype=torch.bool)
    for i, d in enumerate(items):
        mask[i, d["mask"]] = True
    return items, x, mask, ids, picked, outcomes, split


@torch.no_grad()
def inputs(model, x, mask, items, ids):
    feats = []
    margins = []
    active = []
    pred = []
    for ix in torch.arange(len(x)).split(256):
        y = model.base(x[ix], mask[ix])
        feat, g, q, r = model.inputs(x[ix], mask[ix], y)
        feats.append(feat)
        margins.append(y[:, 37] - y[:, :37].amax(1))
        active.append(g.flatten())
        pred.append(torch.cat((q, r), 1))
    np.testing.assert_array_equal(torch.cat(active).nonzero().flatten().numpy(), ids)
    np.testing.assert_array_equal(torch.cat(pred).numpy(), [[d["discard"], d["after"]] for d in items])
    margin = torch.cat(margins)
    np.testing.assert_allclose(margin.numpy(), [d["gap"] for d in items], atol=2e-4, rtol=1e-5)
    return torch.cat(feats)[ids], margin[ids]


def rank_candidates(history):
    # Select by paired gain on the development walls. Never use final matches.
    return max(
        (d for d in history if d["step"] in SNAPSHOTS),
        key=lambda d: (d["dev"]["gain"], -d["dev"]["deal_delta"], -d["step"]),
    )["step"]


def run(root):
    from dama_reconcile import check

    out = root / "run"
    out.mkdir(parents=True, exist_ok=True)
    check(root)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    net = init(root / "pool")
    items, x, mask, ids, records, y, tr = load(root)
    feats, gap = inputs(net, x, mask, items, ids)
    utility_rows, points, first, bottom = utility(y, records)
    imp = utility_rows[:, :, 1] - utility_rows[:, :, 0]
    target = torch.tensor(imp.mean(1), dtype=torch.float32)
    old = gap.numpy() > 0
    np.testing.assert_array_equal(old, [d["reach"] for d in records])
    w = weights(records)
    weight = torch.tensor(w / np.mean(w[tr]), dtype=torch.float32)
    base = {k: v.clone() for k, v in net.base.state_dict().items()}
    net.mu.copy_(feats[tr].mean(0))
    net.sd.copy_(feats[tr].std(0).clamp_min(0.06))
    # A predicted 0.10 advantage shifts the riichi score by 1.2. Existing
    # preferences are retained when evidence is weak or strongly opposed.
    net.scale.fill_(12)
    torch.nn.init.zeros_(net.head[-1].bias)
    torch.nn.init.zeros_(net.head[-1].weight)
    optimizer = torch.optim.AdamW(net.head.parameters(), lr=0.006, weight_decay=0.025)
    training = torch.from_numpy(np.flatnonzero(tr))

    def describe(new, subset):
        a = new.astype(int) - old.astype(int)

        def gain(v):
            u = (v[:, :, 1] - v[:, :, 0]).mean(1) * a
            return float(np.average(u[subset], weights=w[subset]))

        return {
            "n": int(subset.sum()),
            "original_chase": int(old[subset].sum()),
            "new_chase": int(new[subset].sum()),
            "add": int((a[subset] > 0).sum()),
            "skip": int((a[subset] < 0).sum()),
            "gain": gain(utility_rows),
            "deal_delta": gain(y[..., 5]),
            "win_delta": gain(y[..., 4]),
            "point_delta": gain(points),
            "first_proxy_delta": gain(first),
            "last_proxy_delta": gain(bottom),
        }

    log = {
        "seed": SEED,
        "split": SPLIT,
        "batch": BATCH,
        "scenarios": SCENARIOS,
        "action_scale": float(net.scale),
        "fixed": {**FIXED, "baseline": ORIGINAL_SHA},
        "history": [],
        "inputs": {
            s: digest(root / s) for s in ("cases.npy", "cases.json.gz", "branches.npz", "historical.npy")
        },
    }
    for i in range(1, STEPS + 1):
        optimizer.param_groups[0]["lr"] = (0.006, 0.003, 0.0015)[(i - 1) // 4]
        for ix in training[torch.randperm(len(training))].split(BATCH):
            pred = net.estimate(feats[ix]).flatten()
            errors = torch.nn.functional.smooth_l1_loss(pred, target[ix], reduction="none", beta=0.35)
            loss = ((errors + 0.05 * pred.square()) * weight[ix]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.head.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            pred = net.estimate(feats).flatten()
            new = (gap + net.scale * pred.clamp(-1.5, 1.5) > 0).numpy()
            stats = {
                "step": i,
                "train": describe(new, tr),
                "dev": describe(new, ~tr),
                "lr": optimizer.param_groups[0]["lr"],
                "loss": float((pred[tr] - target[tr]).square().mean()),
            }
        if i in SNAPSHOTS:
            name = f"dama{i:02}"
            path = out / (name + ".onnx")
            with torch.random.fork_rng(devices=[]):
                export_onnx(net, path)
            torch.save(net.state_dict(), path.with_suffix(".pt"))
            stats["sha256"] = digest(path)
        log["history"].append(stats)
        print(
            "step",
            i,
            stats["train"]["new_chase"],
            stats["dev"]["new_chase"],
            round(stats["dev"]["gain"], 6),
            flush=True,
        )
    assert all(torch.equal(v, net.base.state_dict()[k]) for k, v in base.items())
    log["selected"] = f"dama{rank_candidates(log['history']):02}"
    torch.save(
        {"model": net.state_dict(), "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state()},
        out / "current.pt",
    )
    (out / "train.json").write_text(json.dumps(log, indent=2) + "\n")
    print("selected", log["selected"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root.resolve())
