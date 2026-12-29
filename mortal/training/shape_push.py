"""Measure the price of overriding a safe watch04 discard to pursue an expensive hand.

This independent counterfactual is excluded from policy fitting and fresh evaluations.
"""

import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
from arena import Engine
from dama_cases import load_state
from dataset import CHANNELS
from selfplay import pack
from shape_cases import SOURCES
from shape_rollout import SCENARIOS, check
from south_cases import MAP, select
from strike import REFERENCE, START, check_pool


def contest(x, old, new):
    def r(i):
        return x[CHANNELS.index(i)].astype(np.int64)

    t, u = MAP[old], MAP[new]
    a, b = bool(r(625)[0]), bool(r(626)[0])
    if a == b or not r(631)[0] or r(637)[0] or r(646)[0] or r(629)[0] or r(644)[t]:
        return None
    if (r(13)[0] and r(23)[28]) or r(571).any() or r(591).any():
        return None
    river = r(532 if a else 539)
    if not river[t] or river[u] or not (r(643)[u] or r(644)[u]):
        return None
    prob = r(746)[u]
    ev = r(658)[0] * r(763)[u] * 30000
    if prob < 8 or ev < 8000 * 255 * prob:
        return None
    return {
        "lo": old,
        "hi": new,
        "plan": "push",
        "restore": bool(not r(643)[t]),
        "estimate": round(int(ev) / (255 * int(prob))),
        "copies": round(int(x[-2, u]) / 3),
        "late": bool(r(520)[0] < 107),
        "leader": bool(r(13)[0]),
    }


def collect(root):
    check_pool(root / "pool")
    dest = root / "push"
    dest.mkdir(exist_ok=True)
    shutil.copytree(root / "pool", dest / "pool", dirs_exist_ok=True)
    old, base = (Engine(root / "pool" / (k + ".onnx"), "candidate", True) for k in (START, REFERENCE))
    out, history = [], []
    for source in SOURCES:
        for seed in range(source, source + 1024, 8):
            with np.load(root / "store" / f"{seed}.npz", allow_pickle=False) as data:
                x, y, result = data["x"], data["y"], data["history"]

                def row(j, x=x):
                    return x[:, CHANNELS.index(j)]

                i = np.arange(len(y))
                t = MAP[y.argmax(1)]
                a, b = row(625)[:, 0] > 0, row(626)[:, 0] > 0
                safe = np.where(a, row(532)[i, t], row(539)[i, t]) > 0
                subset = (a ^ b) & safe & (row(644)[i, t] == 0)
                subset &= (row(637)[:, 0] == 0) & (row(646)[:, 0] == 0) & (row(629)[:, 0] == 0)
                subset &= ((row(13)[:, 0] == 0) | (row(23)[:, 28] == 0)) & ~row(571).any(1) & ~row(591).any(1)
                p = row(746).astype(np.int64)
                ev = row(763).astype(np.int64) * row(658)[:, :1].astype(np.int64) * 30000
                subset &= ((p >= 8) & (ev >= 8000 * 255 * p) & ((row(643) > 0) | (row(644) > 0))).any(1)
                if not subset.any():
                    continue
                records = json.loads(data["rows"].tobytes())
                for k in np.flatnonzero(subset):
                    d = records[k]
                    obs, mask = load_state(d["prefix"], d["seat"]).encode_obs(5, False)
                    new = base.react_batch([obs], [mask], None)[0][0]
                    if new == d["old"]:
                        continue
                    plan = contest(x[k], d["old"], new)
                    if not plan:
                        continue
                    np.testing.assert_array_equal(x[k], pack(obs))
                    assert d["old"] == old.react_batch([obs], [mask], None)[0][0]
                    d.update(plan)
                    out.append(d)
                    history.append(result[k].copy())
        print("pursuit", source, len(out), len(select(out)), flush=True)
    (dest / "cases.json.gz").write_bytes(
        gzip.compress(json.dumps(out, separators=(",", ":")).encode(), mtime=0)
    )
    np.save(dest / "historical.npy", np.stack(history))


def summary(rows, y, matches):
    seats = np.array([d["seat"] for d in rows])
    unique, idx = np.unique([d["seed"] for d in rows], return_inverse=True)
    start = np.array([d["scores"][d["seat"]] for d in rows])
    own = np.take_along_axis(y[..., :3], seats[:, None, None, None], -1)[..., 0]
    heavy = y[..., 5] * (start[:, None, None] - own >= 8000)
    scores = matches[:, :, :3]
    end = np.take_along_axis(scores, seats[:, None, None], 2)
    rank = 1 + ((scores > end) | ((scores == end) & (np.arange(3) < seats[:, None, None]))).sum(2)
    values = {
        "win_pct": y[..., 4].mean(1) * 100,
        "deal_in_pct": y[..., 5].mean(1) * 100,
        "heavy_pct": heavy.mean(1) * 100,
        "hand_points": own.mean(1) - start[:, None],
        "first_pct": (rank == 1) * 100,
        "last_pct": (rank == 3) * 100,
        "mean_rank": rank,
    }
    out = {"positions": len(rows), "pairs": len(rows) * SCENARIOS, "wall_ids": len(unique)}
    rng = np.random.default_rng(311228)
    draw = rng.integers(0, len(unique), size=(10000, len(unique)))
    n = np.bincount(idx)[draw].sum(1)
    for name, a in values.items():
        v = a[:, 1] - a[:, 0]
        delta = np.bincount(idx, weights=v)[draw].sum(1) / n
        out[name] = {
            "safe": float(a[:, 0].mean()),
            "push": float(a[:, 1].mean()),
            "delta": float(v.mean()),
            "ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
        }
    return out


def report(root):
    dest = root / "push"
    data, ids, y, matches = check(dest)
    rows = [data[i] for i in ids]
    out = {"all": summary(rows, y, matches)}
    for field in ("restore", "late", "leader"):
        part = np.array([d[field] for d in rows])
        if part.any():
            out[field] = summary([d for d in rows if d[field]], y[part], matches[part])
    (dest / "result.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=["collect", "report"])
    a = p.parse_args()
    (collect if a.mode == "collect" else report)(a.root.resolve())
