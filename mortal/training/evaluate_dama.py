"""One locked dama policy versus each of two frozen references on fresh walls."""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from arena import KEY
from balance import FIXED, REFERENCE, START, check_pool
from compare import compare
from evaluate_joint import group
from evaluate_selfplay import BATCH, ORIGINAL_SHA, digest
from tournament import merge

TEST_FIRST, TEST_SIZE = 1800000, 1024


def policies(root):
    check_pool(root / "pool")
    log = json.loads((root / "run/train.json").read_text())
    if log["fixed"] != {**FIXED, "baseline": ORIGINAL_SHA} or log["split"] != 1600800:
        raise ValueError("Training inputs changed")
    steps = [v for v in log["history"] if "sha256" in v]
    if [s["step"] for s in steps] != [4, 8, 12]:
        raise ValueError("Incomplete candidates")
    winner = max(steps, key=lambda d: (d["dev"]["gain"], -d["dev"]["deal_delta"], -d["step"]))
    name = f"dama{winner['step']:02}"
    path = root / "run" / (name + ".onnx")
    if name != log["selected"] or digest(path) != winner["sha256"]:
        raise ValueError("Development selection changed")
    return {
        REFERENCE: root / "pool" / (REFERENCE + ".onnx"),
        START: root / "pool" / (START + ".onnx"),
        name: path,
    }


def run(root, workers=4):
    evaluate(root, policies(root), TEST_FIRST, TEST_SIZE, workers)


def evaluate(root, models, first, size, workers):
    stage = "final"
    reference, parent, best = models
    folder = root / stage
    chunks = folder / "batches"
    chunks.mkdir(parents=True, exist_ok=True)
    meta = {
        "first": first,
        "seeds": size,
        "key": KEY,
        "opponent": ORIGINAL_SHA,
        "batch": BATCH,
        "sha256": {k: digest(v) for k, v in models.items()},
    }
    guard = folder / "manifest.json"
    if guard.exists() and json.loads(guard.read_text()) != meta:
        raise ValueError("Changed weights or wall range")
    guard.write_text(json.dumps(meta, indent=2) + "\n")
    jobs = [(chunks, models, i, BATCH) for i in range(first, first + size, BATCH)]
    started = time.monotonic()
    record = (parent, best)
    play = partial(group, defense=True, balance=True, record=record)
    with ProcessPoolExecutor(workers) as pool:
        for j, n in enumerate(pool.map(play, reversed(jobs)), 1):
            print(stage, j * n, size, round(time.monotonic() - started, 1), flush=True)
    tables = {}
    offers = {}
    for name in models:
        table = merge(folder, name, jobs)
        if table["seed"][:, 0].tolist() != list(range(first, first + size)):
            raise ValueError("Unexpected wall IDs")
        tables[name] = table
        counts = Counter()
        for _, _, i, _ in jobs:
            counts.update(json.loads((chunks / f"{name}-{i}.json").read_text()))
        if (
            counts["free_hands"] + counts["locked_hands"] != table["threat_hands"].sum()
            or counts["free_hit"] + counts["locked_hit"] != table["deal_to_riichi"].sum()
        ):
            raise ValueError("Threat accounting mismatch")
        offers[name] = dict(counts)
    paired = {
        k: compare(tables[reference], table, paired_challengers=True)
        for k, table in tables.items()
        if k != reference
    }
    vs_start = {
        k: compare(tables[parent], table, paired_challengers=True)
        for k, table in tables.items()
        if k not in (reference, parent)
    }
    result = {
        "manifest": meta,
        "paired": paired,
        "vs_start": vs_start,
        "selected": best,
        "hanchans": size * 3 * len(models),
        "offers": offers,
    }
    if parent != START:
        result["parent"] = parent
    tmp = folder / "result.tmp"
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(folder / "result.json")
    print(stage, best, result["hanchans"], flush=True)
    for k, c in paired.items():
        print(
            k,
            {
                m: round(c["measures"][m]["candidate"], 4)
                for m in ("first_pct", "mean_rank", "win_pct", "deal_in_pct", "deal_to_riichi_pct")
            },
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.root.resolve(), args.workers)
