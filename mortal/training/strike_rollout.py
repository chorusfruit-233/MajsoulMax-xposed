"""Compare each watch04 action with one alternative on paired hands and to match end."""

import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import dama_rollout as dr
import numpy as np
from south_cases import select
from south_rollout import action, play
from strike import START, check_pool

SCENARIOS = 16
OFFSET = 290000000
BATCH = 8


def hands(rows):
    from libriichi.arena import hand_pairs

    results = np.empty((len(rows), SCENARIOS, 2, 9), np.int32)
    for discards in (False, True):
        ids = [k for k, (_, d) in enumerate(rows) if (d["plan"] == "ready") == discards]
        if not ids:
            continue
        tasks = []
        for k in ids:
            index, d = rows[k]
            for j in range(SCENARIOS):
                seed = 0 if j == 0 else OFFSET + index * SCENARIOS + j
                if discards:
                    tasks.extend(action(d, side, seed) for side in (0, 1))
                else:
                    assert d["after"] == d["quiet"] and {d["lo"], d["hi"]} == {37, d["quiet"]}
                    tasks.append(action(d, int(d["old"] == 37), seed))
        res = hand_pairs(dr.learner, dr.rivals, tasks, discards)
        values = np.array(
            [[*s, pot, win, hit, reach, repeat, abort] for s, pot, win, hit, reach, repeat, abort in res],
            np.int32,
        ).reshape(len(ids), SCENARIOS, 2, 9)
        for pos, k in enumerate(ids):
            results[k] = values[pos, :, ::-1] if rows[k][1]["old"] == 37 else values[pos]
    return results


def validate(kind, rows, a, expected):
    if kind == "branches":
        assert a.shape == (len(rows), SCENARIOS, 2, 9)
        np.testing.assert_array_equal(a[:, 0, 0, :7], expected[:, :7])
        assert np.all(a[..., :3].sum(-1) + 1000 * a[..., 3] == 105000)
        assert np.all(a[..., 4] + a[..., 5] <= 1)
    else:
        assert a.shape == (len(rows), 2, 11)
        np.testing.assert_array_equal(a[:, 0, :3], expected[:, 7:10])
        np.testing.assert_array_equal(a[:, 0, 6:9], expected[:, 4:7])
        np.testing.assert_array_equal(a[:, 0, 10], expected[:, 10])
        tiles = [[d["after"] if d[k] == 37 else d[k] for k in ("lo", "hi")] for _, d in rows]
        np.testing.assert_array_equal(a[:, :, 9], tiles)
        assert np.all(a[:, :, :3].sum(-1) == 105000) and np.all(a[:, :, 10] > 0)
        assert np.all(a[:, :, 6] + a[:, :, 7] <= 1)


def batch(job):
    kind, dest, rows, expected = job
    if dest.exists():
        a = np.load(dest, allow_pickle=False)
    elif kind == "branches":
        a = hands(rows)
    else:
        a = play([action(d, k) for _, d in rows for k in range(2)]).reshape(len(rows), 2, 11)
    validate(kind, rows, a, expected)
    if not dest.exists():
        temp = dest.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.save(f, a, allow_pickle=False)
        temp.replace(dest)
    return a


def check(root):
    rows = dr.cases(root)
    ids = np.array(select(rows))
    history = np.load(root / "historical.npy", allow_pickle=False)
    data = []
    for kind in ("branches", "matches"):
        with np.load(root / (kind + ".npz"), allow_pickle=False) as f:
            np.testing.assert_array_equal(ids, f["ids"])
            results = f["results"]
        validate(kind, [(k, rows[k]) for k in ids], results, history[ids])
        data.append(results)
    hands, matches = data
    np.testing.assert_array_equal(hands[:, 0, :, 4:7], matches[:, :, 6:9])
    return rows, ids, hands, matches


def run(root, workers, kind):
    check_pool(root / "pool")
    rows = dr.cases(root)
    ids = select(rows)
    history = np.load(root / "historical.npy", allow_pickle=False)
    sha = hashlib.sha256()
    fork = "dama" if kind == "branches" else "south"
    for f in ("cases.json.gz", "historical.npy"):
        sha.update((root / f).read_bytes())
    for f in (
        Path(__file__),
        Path(__file__).with_name(fork + "_fork.rs"),
        Path(__file__).with_name("arena.py"),
    ):
        sha.update(f.read_bytes())
    folder = root / "pairs" / kind / sha.hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(0, len(ids), BATCH):
        part = ids[i : i + BATCH]
        jobs.append((kind, folder / f"{i:05}.npy", [(j, rows[j]) for j in part], history[part]))
    start = time.monotonic()
    done = 0
    results = []
    with ProcessPoolExecutor(workers, initializer=dr.initialize, initargs=(root, START)) as pool:
        for a in pool.map(batch, jobs):
            done += len(a)
            results.append(a)
            print(kind, done, "of", len(ids), "seconds", round(time.monotonic() - start, 1), flush=True)
    path = root / (kind + ".npz")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ids=ids, results=np.concatenate(results))
    tmp.replace(path)
    if (root / "branches.npz").exists() and (root / "matches.npz").exists():
        check(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("kind", choices=["branches", "matches"])
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    run(a.root.resolve(), a.workers, a.kind)
