"""Paired wall and seat comparison against the same two original opponents."""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from arena import KEY
from compare import compare
from evaluate_joint import group
from evaluate_selfplay import BATCH, ORIGINAL_SHA, choose, digest
from pressure import (
    FIXED,
    SCREEN_FIRST,
    SCREEN_SIZE,
    SNAPSHOTS,
    START,
    TEST_FIRST,
    TEST_SIZE,
    TRAIN_FIRST,
    UPDATES,
    check_pool,
)
from tournament import merge


def policies(root, stage):
    check_pool(root / "pool")
    log = json.loads((root / "run/train.json").read_text())
    if log["start_sha256"] != FIXED[START] or log["first"] != TRAIN_FIRST or len(log["history"]) != UPDATES:
        raise ValueError("Unexpected training history")
    fixed = {START: root / "pool" / (START + ".onnx")}
    options = {}
    for n in SNAPSHOTS:
        name = f"push{n:02}"
        p = root / "run" / (name + ".onnx")
        record = log["history"][n - 1]
        if record["step"] != n or digest(p) != record["sha256"]:
            raise ValueError("Changed checkpoint")
        options[name] = p
    if stage == "screen":
        return {**fixed, **options}
    s = json.loads((root / "screen/result.json").read_text())
    meta = s["manifest"]
    if (meta["first"], meta["seeds"], meta["key"], meta["opponent"]) != (
        SCREEN_FIRST,
        SCREEN_SIZE,
        KEY,
        ORIGINAL_SHA,
    ):
        raise ValueError("Different screening protocol")
    if meta["sha256"] != {k: digest(v) for k, v in {**fixed, **options}.items()}:
        raise ValueError("Screened weights changed")
    winner = choose({k: s["paired"][k]["measures"] for k in options})
    if winner != s["selected"]:
        raise ValueError("Selection changed")
    return {**fixed, winner: options[winner]}


def run(root, stage, workers=4):
    models = policies(root, stage)
    first, size = (SCREEN_FIRST, SCREEN_SIZE) if stage == "screen" else (TEST_FIRST, TEST_SIZE)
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
    play = partial(group, defense=True, pressure=True)
    with ProcessPoolExecutor(workers) as pool:
        for j, n in enumerate(pool.map(play, jobs), 1):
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
        k: compare(tables[START], table, paired_challengers=True) for k, table in tables.items() if k != START
    }
    best = choose({k: d["measures"] for k, d in paired.items()})
    result = {
        "manifest": meta,
        "paired": paired,
        "selected": best,
        "hanchans": size * 3 * len(models),
        "offers": offers,
    }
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
    parser.add_argument("stage", choices=["screen", "final"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.root, args.stage, args.workers)
