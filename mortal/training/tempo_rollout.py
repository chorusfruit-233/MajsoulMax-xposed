"""Paired low-risk alternatives with a fixed public prefix and shared draws."""

import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import dama_rollout as dr
import numpy as np
from south_cases import select
from south_rollout import action
from tempo import START, check_pool

BATCH = 6
SCENARIOS = 12
OFFSET = 270000000


def samples(index, d):
    return [
        action(d, k, 0 if j == 0 else OFFSET + index * SCENARIOS + j)
        for j in range(SCENARIOS)
        for k in (0, 1)
    ]


def batch(job):
    from libriichi.arena import hand_pairs

    dest, rows, expected = job
    if dest.is_file():
        results = np.load(dest, allow_pickle=False)
    else:
        tasks = [v for i, d in rows for v in samples(i, d)]
        res = hand_pairs(dr.learner, dr.rivals, tasks, True)
        results = np.asarray(
            [[*s, pot, win, hit, reach, repeat, abort] for s, pot, win, hit, reach, repeat, abort in res],
            np.int32,
        ).reshape(len(rows), SCENARIOS, 2, 9)
    assert results.shape == (len(rows), SCENARIOS, 2, 9)
    np.testing.assert_array_equal(results[:, 0, 0, :7], expected)
    assert np.all(results[..., :3].sum(-1) + 1000 * results[..., 3] == 105000)
    assert np.all(results[..., 4] + results[..., 5] <= 1)
    if not dest.is_file():
        temp = dest.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.save(f, results, allow_pickle=False)
        temp.replace(dest)
    return results


def check(root):
    rows = dr.cases(root)
    with np.load(root / "branches.npz", allow_pickle=False) as f:
        ids, y = f["ids"], f["results"]
    np.testing.assert_array_equal(ids, select(rows))
    assert y.shape == (len(ids), SCENARIOS, 2, 9)
    assert np.all(y[..., :3].sum(-1) + 1000 * y[..., 3] == 105000)
    assert np.all(y[..., 4] + y[..., 5] <= 1)
    np.testing.assert_array_equal(y[:, 0, 0, :7], np.load(root / "historical.npy", allow_pickle=False)[ids])
    return rows, ids, y


def run(root, workers):
    check_pool(root / "pool")
    rows = dr.cases(root)
    ids = select(rows)
    reference = np.load(root / "historical.npy", allow_pickle=False)
    sha = hashlib.sha256()
    for p in (
        root / "cases.json.gz",
        root / "historical.npy",
        Path(__file__),
        Path(__file__).with_name("dama_fork.rs"),
    ):
        sha.update(p.read_bytes())
    folder = root / "pairs" / sha.hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(0, len(ids), BATCH):
        part = ids[i : i + BATCH]
        jobs.append((folder / f"{i:05}.npy", [(j, rows[j]) for j in part], reference[part]))
    start = time.monotonic()
    done = 0
    results = []
    with ProcessPoolExecutor(workers, initializer=dr.initialize, initargs=(root, START)) as pool:
        for a in pool.map(batch, jobs):
            done += len(a)
            results.append(a)
            print(
                "positions",
                done,
                "of",
                len(ids),
                "pairs",
                done * SCENARIOS,
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    path = root / "branches.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ids=ids, results=np.concatenate(results))
    tmp.replace(path)
    check(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.root.resolve(), args.workers)
