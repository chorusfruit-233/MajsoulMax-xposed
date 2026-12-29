"""Change one South action and play to the actual end of the match."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import dama_rollout as dr
import numpy as np
from arena import KEY
from guard import START, check_pool
from south_cases import select

BATCH = 12


def action(d, side, shuffle=0):
    return (
        d["seed"],
        KEY,
        d["seat"],
        d["round"],
        d["honba"],
        d["kyotaku"],
        d["scores"],
        json.dumps(d["prefix"]),
        d["hi" if side else "lo"],
        shuffle,
    )


def play(rows):
    from libriichi.arena import finish_south

    return np.array(
        [
            [*final, *end, won, hit, accepted, tile, n]
            for final, end, won, hit, accepted, tile, n in finish_south(dr.learner, dr.rivals, rows)
        ],
        np.int32,
    )


def batch(job):
    dest, items, expected = job
    if dest.exists():
        a = np.load(dest, allow_pickle=False)
    else:
        tasks = [action(d, k) for d in items for k in range(2)]
        a = play(tasks).reshape(len(items), 2, 11)
    assert a.shape == (len(items), 2, 11)
    for d, r, v in zip(items, a, expected, strict=True):
        idx = int(d["old"] == d["hi"])
        if not np.array_equal(r[idx], v):
            raise AssertionError((d["seed"], d["seat"], d["round"], d["index"], r[idx], v))
        assert r[0, 9] == d["lo"] and r[1, 9] == d["after"]
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, a, allow_pickle=False)
        tmp.replace(dest)
    return a


def check(items, ids, results, historical):
    np.testing.assert_array_equal(ids, select(items))
    assert results.shape == (len(ids), 2, 11) and np.all(results[:, :, 10] > 0)
    assert np.all(results[:, :, :3].sum(-1) == 105000) and np.all(results[:, :, 3:6].sum(-1) <= 105000)
    assert np.all(results[:, :, 6:8].sum(-1) <= 1)
    np.testing.assert_array_equal(results[:, :, 9], [[items[j]["lo"], items[j]["after"]] for j in ids])
    old = np.array([int(items[j]["old"] == items[j]["hi"]) for j in ids])
    np.testing.assert_array_equal(results[np.arange(len(ids)), old], historical[ids])


def run(root, workers):
    check_pool(root / "pool")
    items = dr.cases(root)
    ids = select(items)
    historical = np.load(root / "historical.npy", allow_pickle=False)
    code = hashlib.sha256()
    for path in (
        root / "cases.json.gz",
        root / "historical.npy",
        Path(__file__).with_name("south_fork.rs"),
        Path(__file__),
    ):
        code.update(path.read_bytes())
    folder = root / "pairs" / code.hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for j in range(0, len(ids), BATCH):
        subset = ids[j : j + BATCH]
        jobs.append((folder / f"{j:05}.npy", [items[i] for i in subset], historical[subset]))
    start = time.monotonic()
    total = 0
    data = []
    with ProcessPoolExecutor(workers, initializer=dr.initialize, initargs=(root, START)) as pool:
        for a in pool.map(batch, jobs):
            total += len(a)
            data.append(a)
            print("paired", total, "of", len(ids), "seconds", round(time.monotonic() - start, 1), flush=True)
    results = np.concatenate(data)
    check(items, ids, results, historical)
    np.savez_compressed(root / "branches.npz", ids=ids, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(a.root.resolve(), a.workers)
