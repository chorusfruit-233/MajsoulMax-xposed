"""Counterfactuals for an available yakuhai pon, keeping all future policies fixed."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from arena import KEY, Engine
from dama_rollout import cases
from evaluate_joint import BASE
from south_cases import select
from strike import START, check_pool

SCENARIOS = 16
OFFSET = 405000000
BATCH = 8


def initialize(root):
    global learner, rival
    learner = Engine(root.parent / "run" / (START + ".onnx"), "candidate", True)
    rival = Engine(BASE, "baseline")


def validate(mode, y, rows, h):
    n = len(rows)
    assert all(d["old"] == 43 and d["mask"] == [39, 43] for d in rows)
    if mode == "matches":
        assert y.shape == (n, 2, 11)
        np.testing.assert_array_equal(y[:, 0, :3], h[:, 7:10])
        np.testing.assert_array_equal(y[:, 0, 6:9], h[:, 4:7])
        np.testing.assert_array_equal(y[:, 0, 10], h[:, 10])
        assert np.all(y[:, :, 9] == [43, 39])
        assert np.all(y[:, :, :3].sum(-1) == 105000) and np.all(y[:, :, 10] > 0)
        assert np.all(y[:, :, 6] + y[:, :, 7] <= 1)
        assert not y[:, 1, 8].any()
        return
    assert mode == "hands"
    assert y.shape == (n, SCENARIOS, 2, 14)
    assert np.all(y[..., :3].sum(-1) + 1000 * y[..., 3] == 105000)
    assert np.all(y[..., 4] + y[..., 5] <= 1)
    # Order is always pass, then pon. Compare the unchanged branch with
    # the historical trajectory on the original wall, including the pot.
    np.testing.assert_array_equal(y[:, 0, 0, :7], h[:, :7])
    assert not y[:, :, 1, 6].any()
    count, ready, live, copies, width = np.moveaxis(y[..., 9:], -1, 0)
    assert np.all((count >= ready) & (ready >= 0)) and np.all(count[:, :, 1] >= 1)
    assert np.all((live == 0) | ((ready > 0) & (live >= ready) & (count >= live)))
    assert np.array_equal(live > 0, copies > 0)
    assert np.all((width >= 0) & (width <= copies) & (copies <= 4 * width))


def play(job):
    from libriichi.arena import finish_south, hand_pairs

    mode, folder, ids, rows, history = job
    digest = hashlib.sha256(json.dumps([ids, rows], separators=(",", ":")).encode()).hexdigest()[:16]
    dest = folder / (digest + ".npy")
    if dest.is_file():
        y = np.load(dest, allow_pickle=False)
    else:
        tasks = []
        for i, e in zip(ids, rows, strict=True):
            prefix = json.dumps(e["prefix"])
            for j in range(SCENARIOS if mode == "hands" else 1):
                s = 0 if not j else OFFSET + i * SCENARIOS + j
                for action in (43, 39):
                    tasks.append(
                        (
                            e["seed"],
                            KEY,
                            e["seat"],
                            e["round"],
                            e["honba"],
                            e["kyotaku"],
                            e["scores"],
                            prefix,
                            action,
                            s,
                        )
                    )
        if mode == "matches":
            outcomes = finish_south(learner, rival, tasks)
            y = np.array(
                [
                    [*scores, *end, win, deal, accepted, action, left]
                    for scores, end, win, deal, accepted, action, left in outcomes
                ],
                np.int32,
            ).reshape(len(rows), 2, 11)
        else:
            results = hand_pairs(learner, rival, tasks, True)
            y = np.asarray(
                [
                    [*scores, pot, win, deal, accepted, repeat, abort, *p]
                    for scores, pot, win, deal, accepted, repeat, abort, p in results
                ],
                np.int32,
            ).reshape(len(rows), SCENARIOS, 2, 14)
    validate(mode, y, rows, history)
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, y, allow_pickle=False)
        tmp.replace(dest)
    return y


def positions(data):
    # Keep one public opportunity per hand, then work on skipped calls only.
    return [i for i in select(data) if data[i]["old"] == 43]


def check(root):
    check_pool(root / "pool")
    data = cases(root)
    ids = positions(data)
    rows = [data[i] for i in ids]
    hist = np.load(root / "historical.npy", allow_pickle=False)[ids]
    out = []
    for mode in ("hands", "matches"):
        with np.load(root / (mode + ".npz"), allow_pickle=False) as f:
            np.testing.assert_array_equal(ids, f["ids"])
            y = f["results"]
        validate(mode, y, rows, hist)
        out.append(y)
    hands, matches = out
    np.testing.assert_array_equal(hands[:, 0, :, 4:7], matches[:, :, 6:9])
    settlement = matches[:, :, 3:6] - hands[:, 0, :, :3]
    assert np.all(settlement >= 0) and np.all(settlement[matches[:, :, 10] > 1] == 0)
    np.testing.assert_array_equal(
        settlement.sum(-1), np.where(matches[:, :, 10] == 1, 1000 * hands[:, 0, :, 3], 0)
    )
    return rows, ids, hands, matches


def run(root, workers, mode):
    check_pool(root / "pool")
    data = cases(root)
    ids = positions(data)
    hist = np.load(root / "historical.npy")
    sha = hashlib.sha256()
    for k in (
        Path(__file__),
        Path(__file__).with_name("honor_arena.py"),
        Path(__file__).with_name("arena.py"),
    ):
        sha.update(k.read_bytes())
    folder = root / "pairs" / mode / sha.hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(0, len(ids), BATCH):
        group = ids[i : i + BATCH]
        jobs.append((mode, folder, group, [data[j] for j in group], hist[group]))
    start = time.monotonic()
    results = []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(root,)) as pool:
        for idx, y in enumerate(pool.map(play, jobs), 1):
            results.append(y)
            if idx % 4 == 0 or idx == len(jobs):
                print(
                    mode, min(idx * BATCH, len(ids)), len(ids), round(time.monotonic() - start, 1), flush=True
                )
    y = np.concatenate(results)
    validate(mode, y, [data[i] for i in ids], hist[ids])
    tmp = root / f"{mode}.tmp.npz"
    np.savez_compressed(tmp, ids=ids, results=y)
    tmp.replace(root / f"{mode}.npz")
    if all((root / (k + ".npz")).exists() for k in ("hands", "matches")):
        check(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("hands", "matches"))
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    run(a.root, a.workers, a.mode)
