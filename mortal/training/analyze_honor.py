"""Compare skipped yakuhai calls with paired continuations before and after fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from honor_net import HonorNet
from honor_rollout import SCENARIOS, check
from shape_cases import SOURCES
from shape_options import SPLIT
from train_honor import inputs, select_epoch


def effects(rows, hands, matches):
    seeds, groups = np.unique([r["seed"] for r in rows], return_inverse=True)
    seat = np.array([r["seat"] for r in rows])
    points = np.take_along_axis(hands[..., :3], seat[:, None, None, None], -1)[..., 0]
    before = np.array([r["scores"][r["seat"]] for r in rows])
    net = points - before[:, None, None]
    end = matches[:, :, :3]
    own = np.take_along_axis(end, seat[:, None, None], 2)
    rank = 1 + ((end > own) | ((end == own) & (np.arange(3) < seat[:, None, None]))).sum(2)
    values = {
        "win_pct": 100 * hands[..., 4],
        "deal_in_pct": 100 * hands[..., 5],
        "heavy_pct": 100 * hands[..., 5] * (net <= -8000),
        "points": net,
        "big_pct": 100 * hands[..., 4] * (net >= 8000),
        "wide_pct": 100 * (hands[..., 12] >= 5),
        "live_pct": 100 * (hands[..., 11] > 0),
        "first_pct": 100 * (rank[:, None, :] == 1),
        "last_pct": 100 * (rank[:, None, :] == 3),
    }
    out = {"n": len(rows), "pairs": len(rows) * SCENARIOS, "seeds": len(seeds)}
    rng = np.random.default_rng(3129)
    draws = rng.integers(0, len(seeds), (10000, len(seeds)))
    denom = np.bincount(groups)[draws].sum(1)
    for k, x in values.items():
        scores = x.mean(1)
        diffs = scores[:, 1] - scores[:, 0]
        means = np.bincount(groups, weights=diffs)[draws].sum(1) / denom
        out[k] = {
            "pass": float(scores[:, 0].mean()),
            "pon": float(scores[:, 1].mean()),
            "delta": float(diffs.mean()),
            "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        }
    return out


@torch.no_grad()
def analyze(root, verify=False):
    torch.set_num_threads(1)
    log = json.loads((root / "run/honor.json").read_text())
    best = log["selected"]
    assert best == f"honor{select_epoch(log['history']):02}"
    model = HonorNet().eval()
    model.load_state_dict(torch.load(root / "run" / f"{best}.pt", map_location="cpu", weights_only=True))
    rows, ids, y, m = check(root / "call")
    z, gap = inputs(model, root, rows, ids)
    promoted = (gap + model.bonus(z)[:, 0] >= 0).numpy()
    pilot = np.array([r["seed"] < SOURCES[0] + 256 for r in rows])
    dev = np.array([r["seed"] >= SPLIT for r in rows])
    rich = z[:, 6].bool().numpy()
    one = z[:, 0].bool().numpy()
    out = {}
    for name, mask in (
        ("pilot", pilot),
        ("dev", dev),
        ("promoted", dev & promoted),
        ("rich", dev & promoted & rich),
        ("one", dev & promoted & one),
        ("stayed", dev & ~promoted),
    ):
        if mask.any():
            out[name] = effects([rows[i] for i in np.flatnonzero(mask)], y[mask], m[mask])
    assert out["promoted"]["n"] == log["history"][select_epoch(log["history"]) - 1]["dev"]["changed"]
    dest = root / "call/effects.json"
    if verify:
        assert json.loads(dest.read_text()) == out
    else:
        dest.write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    results = analyze(a.root, a.verify)
    for k, r in results.items():
        print(k, r["n"], {m: round(v["delta"], 3) for m, v in r.items() if isinstance(v, dict)})
