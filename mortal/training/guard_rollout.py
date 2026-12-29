"""Use dama04's archived public positions and two identical live-wall branches."""

import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from dama_cases import collect
from dama_reconcile import check, extract
from dama_rollout import cases, initialize, rollout
from evaluate_selfplay import digest
from guard import FIXED, SOURCE, SPLIT, START, STOP, check_pool, selected, signals

SCENARIOS = 32
BATCH = 8
OFFSET = 250000000


def prepare(root, source, collected=False):
    check_pool(root / "pool")
    if not collected:
        collect(source, root, STOP - SOURCE, start=START, first=SOURCE)
    data = cases(root)
    x = np.load(root / "cases.npy", allow_pickle=False)
    for e, row in zip(data, x, strict=True):
        e.update(signals(row, e["discard"]))
    (root / "cases.json.gz").write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
    ids = selected(data)
    for subset in (True, False):
        part = [data[i] for i in ids if (data[i]["seed"] < SPLIT) == subset]
        print(
            "train" if subset else "dev",
            len(part),
            "chases",
            sum(v["reach"] for v in part),
            "risk",
            sum(v["risk"] for v in part),
            "risk_chase",
            sum(v["risk"] and v["reach"] for v in part),
            flush=True,
        )
    extract(source, root, start=START, choose=selected)


def run(root, workers):
    check_pool(root / "pool")
    data = cases(root)
    ids = selected(data)
    assert all(SOURCE <= v["seed"] < STOP for v in data)
    folder = root / "pairs"
    folder.mkdir(exist_ok=True)
    manifest = {
        "cases": digest(root / "cases.json.gz"),
        "sims": SCENARIOS,
        "offset": OFFSET,
        "base": FIXED[START],
        "batch": BATCH,
    }
    tag = folder / "inputs.json"
    if tag.exists() and json.loads(tag.read_text()) != manifest:
        raise ValueError("Inconsistent pair cache")
    tag.write_text(json.dumps(manifest, indent=2) + "\n")
    tasks = [(root, i, [(j, data[j]) for j in ids[i : i + BATCH]]) for i in range(0, len(ids), BATCH)]
    start = time.monotonic()
    history = np.load(root / "historical.npy", allow_pickle=False)
    runner = partial(rollout, scenarios=SCENARIOS, offset=OFFSET)
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(root, START)) as pool:
        total = 0
        outputs = []
        for n in pool.map(runner, tasks):
            a = np.load(folder / f"{total:04}.npy", allow_pickle=False)
            decisions = [int(data[j]["reach"]) for j in ids[total : total + n]]
            np.testing.assert_array_equal(a[np.arange(n), 0, decisions, :7], history[total : total + n])
            outputs.append(a)
            total += n
            print(
                "matched",
                total,
                "of",
                len(ids),
                "pairs",
                total * SCENARIOS,
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    np.savez_compressed(root / "branches.npz", ids=ids, results=np.concatenate(outputs))
    check(root, choose=selected)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--records", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.records:
        prepare(a.root.resolve(), a.records.resolve())
    run(a.root.resolve(), a.workers)
