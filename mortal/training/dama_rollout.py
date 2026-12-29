"""Pair riichi and dama with an identical discard from a public decision state."""

import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from arena import KEY, Engine
from balance import START, check_pool
from evaluate_joint import BASE

SCENARIOS = 16
BATCH = 12
SPLIT = 1600800


def cases(root):
    with gzip.open(root / "cases.json.gz", "rt") as f:
        return json.load(f)


def selected(data):
    return [j for j, e in enumerate(data) if e["high"] and e["discard"] == e["after"]]


def job(j, e, i, *, scenarios=SCENARIOS, offset=170000000):
    # The first pair retains the generated wall. The others randomize only
    # undrawn live tiles, keeping the visible prefix, opponents and dead wall.
    seed = 0 if not i else offset + j * scenarios + i
    return (
        e["seed"],
        KEY,
        e["seat"],
        e["round"],
        e["honba"],
        e["kyotaku"],
        e["scores"],
        json.dumps(e["prefix"]),
        e["discard"],
        seed,
    )


def initialize(root, start=START):
    global learner, rivals
    learner = Engine(root / "pool" / (start + ".onnx"), "candidate", True)
    rivals = Engine(BASE, "baseline")


def rollout(task, *, scenarios=SCENARIOS, offset=170000000):
    from libriichi.arena import hand_pairs

    root, n, part = task
    dest = root / "pairs" / f"{n:04}.npy"
    out = (len(part), scenarios, 2, 9)
    if dest.is_file():
        assert np.load(dest, allow_pickle=False).shape == out
        return len(part)
    rows = [job(j, e, i, scenarios=scenarios, offset=offset) for j, e in part for i in range(scenarios)]
    results = hand_pairs(learner, rivals, rows)
    a = np.asarray(
        [
            [*s, pot, win, deal, accepted, repeat, abort]
            for s, pot, win, deal, accepted, repeat, abort in results
        ],
        np.int32,
    ).reshape(out)
    assert np.all(a[:, :, :, :3].sum(-1) + 1000 * a[:, :, :, 3] == 105000)
    # Passing now still permits riichi on a later turn.
    assert np.all(a[:, :, :, 4] + a[:, :, :, 5] <= 1)
    bad = a[:, :, 1, 6] == 0
    assert np.array_equal(a[:, :, 0, :][bad], a[:, :, 1, :][bad])
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, a, allow_pickle=False)
    tmp.replace(dest)
    return len(part)


def run(root, workers):
    check_pool(root / "pool")
    data = cases(root)
    ids = selected(data)
    assert len(ids) == 1837 and len([j for j in ids if data[j]["seed"] < SPLIT]) == 1390
    (root / "pairs").mkdir(exist_ok=True)
    tasks = [(root, i, [(j, data[j]) for j in ids[i : i + BATCH]]) for i in range(0, len(ids), BATCH)]
    start = time.monotonic()
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(root,)) as pool:
        total = 0
        for count in pool.map(rollout, tasks):
            total += count
            print(
                "positions",
                total,
                "pairs",
                total * SCENARIOS,
                "seconds",
                round(time.monotonic() - start, 2),
                flush=True,
            )
    outcomes = np.concatenate(
        [np.load(root / "pairs" / f"{i:04}.npy", allow_pickle=False) for _, i, _ in tasks]
    )
    np.savez_compressed(root / "branches.npz", ids=ids, results=outcomes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(a.root.resolve(), a.workers)
