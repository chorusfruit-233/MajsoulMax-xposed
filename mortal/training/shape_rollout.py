"""Measure pairs of discards on identical walls, with public post-discard waits."""

import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import dama_rollout as dr
import numpy as np
import strike_rollout
from south_cases import select
from south_rollout import action
from strike import START, check_pool

SCENARIOS = 32
OFFSET = 330000000
BATCH = 4


def validate(a, expected):
    assert a.shape == (len(expected), SCENARIOS, 2, 14)
    np.testing.assert_array_equal(a[:, 0, 0, :7], expected[:, :7])
    assert np.all(a[..., :3].sum(-1) + 1000 * a[..., 3] == 105000)
    assert np.all(a[..., 4] + a[..., 5] <= 1)
    count, ready, live, copies, kinds = np.moveaxis(a[..., 9:], -1, 0)
    assert np.all((count >= 1) & (ready >= 0) & (ready <= count))
    assert np.all((live == 0) | ((ready > 0) & (ready <= live) & (live <= count)))
    assert np.array_equal(live > 0, copies > 0)
    assert np.all((kinds >= 0) & (kinds <= copies) & (copies <= 4 * kinds))


def batch(job):
    dest, part, expected = job
    if dest.exists():
        values = np.load(dest, allow_pickle=False)
    else:
        from libriichi.arena import hand_pairs

        tasks = [
            action(d, side, OFFSET + i * SCENARIOS + j if j else 0)
            for i, d in part
            for j in range(SCENARIOS)
            for side in (0, 1)
        ]
        outcomes = hand_pairs(dr.learner, dr.rivals, tasks, True)
        values = np.array(
            [
                [*scores, pot, win, hit, reach, repeat, abort, *progress]
                for scores, pot, win, hit, reach, repeat, abort, progress in outcomes
            ],
            np.int32,
        ).reshape(len(part), SCENARIOS, 2, 14)
    validate(values, expected)
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, values, allow_pickle=False)
        tmp.replace(dest)
    return values


def check(root):
    check_pool(root / "pool")
    data = dr.cases(root)
    ids = np.array(select(data))
    expected = np.load(root / "historical.npy", allow_pickle=False)[ids]
    with np.load(root / "shape.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(ids, f["ids"])
        hands = f["results"]
    validate(hands, expected)
    with np.load(root / "matches.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(ids, f["ids"])
        matches = f["results"]
    strike_rollout.validate("matches", [(i, data[i]) for i in ids], matches, expected)
    np.testing.assert_array_equal(hands[:, 0, :, 4:7], matches[:, :, 6:9])
    # On a terminal draw the match arena distributes outstanding riichi
    # sticks, while the single-hand arena still reports the pot separately.
    settlement = matches[:, :, 3:6] - hands[:, 0, :, :3]
    assert np.all(settlement >= 0) and np.all(settlement[matches[:, :, 10] > 1] == 0)
    np.testing.assert_array_equal(
        settlement.sum(-1), np.where(matches[:, :, 10] == 1, 1000 * hands[:, 0, :, 3], 0)
    )
    return data, ids, hands, matches


def run(root, workers):
    check_pool(root / "pool")
    data = dr.cases(root)
    ids = select(data)
    expected = np.load(root / "historical.npy", allow_pickle=False)
    sha = hashlib.sha256()
    for path in (
        root / "cases.json.gz",
        root / "historical.npy",
        Path(__file__),
        *(
            Path(__file__).with_name(k)
            for k in ("dama_fork.rs", "shape_waits.rs", "shape_arena.py", "arena.py")
        ),
    ):
        sha.update(path.read_bytes())
    out = root / "pairs" / "shape" / sha.hexdigest()[:16]
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(0, len(ids), BATCH):
        part = ids[i : i + BATCH]
        jobs.append((out / f"{i:05}.npy", [(j, data[j]) for j in part], expected[part]))
    start = time.monotonic()
    results = []
    with ProcessPoolExecutor(workers, initializer=dr.initialize, initargs=(root, START)) as pool:
        for i, a in enumerate(pool.map(batch, jobs), 1):
            results.append(a)
            if i % 4 == 0 or i == len(jobs):
                print(
                    "hands",
                    min(i * BATCH, len(ids)),
                    "of",
                    len(ids),
                    "seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    tmp = root / "shape.tmp.npz"
    np.savez_compressed(tmp, ids=ids, results=np.concatenate(results))
    tmp.replace(root / "shape.npz")
    if (root / "matches.npz").exists():
        check(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    run(a.root.resolve(), a.workers)
