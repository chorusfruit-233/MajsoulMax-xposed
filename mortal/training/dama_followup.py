"""Independent one-hand sensitivity check on first changes, after model selection."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import guard
import numpy as np
from analyze_dama import describe
from balance import START, check_pool
from dama_rollout import job

DRAWS = 64


def start(root, parent=START):
    import dama_rollout

    dama_rollout.initialize(root, parent)


def replay(task, *, offset=240000000):
    import dama_rollout
    from libriichi.arena import hand_pairs

    j, entry = task
    original = job(j, entry, 0)
    # Include one unmodified wall only to test reconstruction. Draws used for
    # sensitivity start from a different random stream than training.
    jobs = [original] + [(*original[:-1], offset + j * DRAWS + i) for i in range(DRAWS)]
    results = hand_pairs(dama_rollout.learner, dama_rollout.rivals, jobs)
    return np.asarray(
        [[*s, pot, win, loss, ok, repeat, abort] for s, pot, win, loss, ok, repeat, abort in results],
        np.int32,
    ).reshape(DRAWS + 1, 2, 9)


def estimates(items, y):
    assert y.shape == (len(items), DRAWS + 1, 2, 9)
    assert np.all(y[..., :3].sum(-1) + y[..., 3] * 1000 == 105000)
    assert np.all(y[..., 4] + y[..., 5] <= 1)
    blocked = y[:, :, 1, 6] == 0
    np.testing.assert_array_equal(y[:, :, 0][blocked], y[:, :, 1][blocked])
    n = len(items)
    old = np.array([int(d["actions"][0] == 37) for d in items])
    assert all((a == 37) != (b == 37) for a, b in (d["actions"] for d in items))
    seat = np.array([d["seat"] for d in items])
    row = np.arange(n)
    # Compare the two choices on the same wall. Exclude the reconstruction.
    a = y[row, 1:, old]
    b = y[row, 1:, 1 - old]
    p = np.stack([v[row, :, seat].mean(1) - [d["scores"][d["seat"]] for d in items] for v in (a, b)], axis=1)
    wins = np.stack([v[:, :, 4].mean(1) for v in (a, b)], axis=1) * 100
    hits = np.stack([v[:, :, 5].mean(1) for v in (a, b)], axis=1) * 100
    groups = {}
    for label, ix in (("all", row), ("add_chase", row[old == 0]), ("skip_chase", row[old == 1])):
        if not len(ix):
            continue
        seeds, idx = np.unique([items[i]["seed"] for i in ix], return_inverse=True)
        res = {"games": len(ix), "seeds": len(seeds)}
        rng = np.random.default_rng(271225)
        samples = rng.integers(0, len(seeds), size=(10000, len(seeds)))
        den = np.bincount(idx)[samples].sum(1)
        for name, values in [("points", p), ("win_pct", wins), ("deal_in_pct", hits)]:
            data = values[ix]
            diff = data[:, 1] - data[:, 0]
            avg = np.bincount(idx, weights=diff)[samples].sum(1) / den
            res[name] = {
                "baseline": float(data[:, 0].mean()),
                "candidate": float(data[:, 1].mean()),
                "delta": float(diff.mean()),
                "ci95": np.quantile(avg, [0.025, 0.975]).tolist(),
            }
        groups[label] = res
    return {"reshuffles": DRAWS, "groups": groups}


def run(root, workers, verify):
    folder = root / "final"
    parent = json.loads((folder / "result.json").read_text()).get("parent", START)
    if parent == guard.START:
        guard.check_pool(root / "pool")
        offset = 260000000
    else:
        assert parent == START
        check_pool(root / "pool")
        offset = 240000000
    with gzip.open(folder / "decisions.json.gz", "rt") as f:
        _, first = describe(json.load(f))
    with gzip.open(folder / "changes.json.gz", "rt") as f:
        changes = json.load(f)
    items = [first[e["seed"], e["seat"]] for e in changes]
    assert len(items) == len(first) and all(
        d["prefix"] == e["prefix"] for d, e in zip(items, changes, strict=True)
    )
    out = folder / "followup.npz"
    dest = out.with_suffix(".json")
    keys = np.array([[e["seed"], e["seat"]] for e in items])
    if verify:
        with np.load(out, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["keys"], keys)
            y = f["results"]
    else:
        with ProcessPoolExecutor(workers, initializer=start, initargs=(root, parent)) as pool:
            y = np.stack(list(pool.map(partial(replay, offset=offset), enumerate(items))))
    for d, e, x in zip(items, changes, y, strict=True):
        arm = x[0, int(d["reach"])]
        assert tuple(arm[4:6]) == (e["outcomes"][0]["won"], e["outcomes"][0]["deal"])
    stats = estimates(items, y)
    if verify:
        assert json.loads(dest.read_text()) == stats
    else:
        np.savez_compressed(out, keys=keys, results=y)
        dest.write_text(json.dumps(stats, indent=2) + "\n")
    print("Matched", len(items), "original hands and checked", len(items) * DRAWS, "new paired remainders")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(a.root.resolve(), a.workers, a.verify)
