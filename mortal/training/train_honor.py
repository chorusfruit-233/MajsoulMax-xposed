"""Learn a selective yakuhai call using a frozen watch04 policy and paired rollouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from evaluate_selfplay import ORIGINAL_SHA, digest
from honor_net import WIDTH, init
from honor_rollout import SCENARIOS, check
from shape_mobile import export, verify
from shape_net import MEMBERS, TARGETS
from shape_options import SPLIT
from strike import FIXED
from train import C, export_onnx
from train_shape import BATCH, SCALE, SNAPSHOTS, fit, stats
from train_shape import labels as shape_labels

SEED = 312229


@torch.no_grad()
def inputs(net, root, rows, ids):
    x = torch.from_numpy(np.load(root / "call/cases.npy", allow_pickle=False)[ids])
    m = torch.zeros(len(x), 44, dtype=torch.bool)
    m[:, [39, 43]] = True
    out = []
    for ix in torch.arange(len(x)).split(256):
        y, features, gate, gap = net.inputs(x[ix].float() / 255, m[ix])
        assert gate.all() and (y.argmax(1) == 43).all()
        out.append((features, gap))
    z, gap = [torch.cat(x) for x in zip(*out, strict=True)]
    assert z.shape == (len(rows), WIDTH) and torch.isfinite(z).all()
    np.testing.assert_array_equal(z[:, :3].argmax(1).numpy() + 1, [d["shanten"] for d in rows])
    np.testing.assert_array_equal(4 * z[:, 4].numpy(), [d["dora"] for d in rows])
    np.testing.assert_array_equal(z[:, 5].numpy(), [d["double"] for d in rows])
    np.testing.assert_array_equal(x[:, C(639), :].argmax(1).numpy(), [d["tile"] for d in rows])
    np.testing.assert_allclose(gap[:, 0].numpy(), [d["gap"] for d in rows], rtol=1e-5, atol=0.0003)
    return z, gap[:, 0]


def labels(root, rows, hands, matches):
    goals, diffs = shape_labels(root, rows, hands, matches)
    start = np.array([d["scores"][d["seat"]] for d in rows])
    seat = np.array([d["seat"] for d in rows])
    own = np.take_along_axis(hands[..., :3], seat[:, None, None, None], -1)[..., 0]
    big = hands[..., 4] * (own - start[:, None, None] >= 8000)
    diffs["big"] = big[:, :, 1] - big[:, :, 0]
    goals[:, TARGETS.index("ready")] = torch.from_numpy(diffs["big"].mean(1)).float()
    return goals, diffs


def priority(v):
    # Opening a closed hand can trade its value and flexibility for speed.
    # Prefer gains in both wins and points with little marginal exposure.
    first = 0.2 * SCENARIOS * v["first"] + 0.8 * v["expected_first"]
    last = 0.2 * SCENARIOS * v["last"] + 0.8 * v["expected_last"]
    ok = v["wins"] > 0 and v["points"] > 0 and first > 0
    safe = 10 * v["deal"] <= v["wins"] and 16 * v["heavy"] <= v["wins"]
    gain = (
        0.55 * v["wins"]
        - 1.55 * v["deal"]
        - 0.95 * v["heavy"]
        + 1.1 * v["points"] / 10000
        + 0.3 * v["rank_gain"]
        + 0.65 * first
        - 0.55 * last
        + 0.75 * v["big"]
        + 0.04 * v["live"]
        + 0.09 * v["wide"]
        + 0.02 * v["early"]
    )
    return ok and safe, safe, ok, gain


def select_epoch(history):
    rows = [row for row in history if row["step"] in SNAPSHOTS]
    if [r["step"] for r in rows] != list(SNAPSHOTS):
        raise ValueError("Incomplete value honor training")
    return max(rows, key=lambda r: (*priority(r["dev"]), -r["step"]))["step"]


def run(root):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    net = init(root / "pool")
    out = root / "run"
    out.mkdir(exist_ok=True)
    rows, ids, hands, matches = check(root / "call")
    z, gap = inputs(net, root, rows, ids)
    goal, diffs = labels(root, rows, hands, matches)
    train = np.array([d["seed"] < SPLIT for d in rows])
    saved = {k: v.clone() for k, v in net.base.state_dict().items()}

    def save(step, model, changed):
        path = out / f"honor{step:02}.onnx"
        dense = path.with_suffix(".dense.onnx")
        with torch.random.fork_rng(devices=[]):
            export_onnx(model, dense)
            export(model, path)
            verify(dense, path)
        torch.save(model.state_dict(), path.with_suffix(".pt"))
        groups = {
            "one": z[:, 0].bool().numpy(),
            "effective": z[:, 3].bool().numpy(),
            "rich": z[:, 6].bool().numpy(),
        }
        return {
            "sha256": digest(path),
            "dense": digest(dense),
            "groups": {k: stats(~train & flag, changed, diffs) for k, flag in groups.items()},
        }

    data = {
        f"call/{k}": digest(root / "call" / k)
        for k in ("cases.npy", "cases.json.gz", "historical.npy", "matches.npz", "hands.npz")
    }
    data["standings.npz"] = digest(root / "standings.npz")
    log = {
        "seed": SEED,
        "scale": SCALE,
        "batch": BATCH,
        "split": SPLIT,
        "scenarios": SCENARIOS,
        "positions": len(rows),
        "train": int(train.sum()),
        "dev": int((~train).sum()),
        "fixed": {**FIXED, "baseline": ORIGINAL_SHA},
        "members": MEMBERS,
        "inputs": data,
        "head_parameters": sum(p.numel() for p in net.head.parameters()),
        "targets": ["big" if k == "ready" else k for k in TARGETS],
        "mean": goal[train].mean(0).tolist(),
        "dev_always_alternative": stats(~train, ~train, diffs),
    }
    # Tie-breaking in ONNX uses the lower action index (pon 39 vs pass 43).
    old = torch.full_like(gap, 43)
    alt = torch.full_like(gap, 39)
    log["history"] = fit(net, z, old, alt, gap, rows, goal, diffs, save)
    assert all(torch.equal(v, net.base.state_dict()[k]) for k, v in saved.items())
    log["selected"] = f"honor{select_epoch(log['history']):02}"
    (out / "honor.json").write_text(json.dumps(log, indent=2) + "\n")
    print("selected", log["selected"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root.resolve())
