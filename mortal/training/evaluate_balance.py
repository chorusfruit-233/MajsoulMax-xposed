"""Paired wall and seat comparison against the same two original opponents."""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from arena import KEY
from balance import (
    FIXED,
    REFERENCE,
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
from compare import compare
from evaluate_joint import group
from evaluate_selfplay import BATCH, ORIGINAL_SHA, choose, digest
from tournament import merge

# Percentage points above push08. These are screening tolerances, not
# predictions that either margin will hold on the independent walls.
LIMITS = {"deal_in": 0.30, "free_hit": 0.55}


def select(paired, offers):
    def free(k):
        return 100 * offers[k]["free_hit"] / offers[k]["free_hands"]

    gaps = {}
    for k, pair in paired.items():
        if k == START:
            continue
        rate = "deal_in_pct"
        all_delta = pair["measures"][rate]["candidate"] - paired[START]["measures"][rate]["candidate"]
        hit_delta = free(k) - free(START)
        excess = max(0.0, all_delta / LIMITS["deal_in"] - 1, hit_delta / LIMITS["free_hit"] - 1)
        gaps[k] = {"deal_in": all_delta, "free_hit": hit_delta, "excess": excess}
    lowest = min(g["excess"] for g in gaps.values())
    pool = {k: paired[k]["measures"] for k, g in gaps.items() if g["excess"] == lowest}
    return choose(pool), gaps


def policies(root, stage):
    check_pool(root / "pool")
    log = json.loads((root / "run/train.json").read_text())
    if log["start_sha256"] != FIXED[START] or log["first"] != TRAIN_FIRST or len(log["history"]) != UPDATES:
        raise ValueError("Unexpected training history")
    fixed = {k: root / "pool" / (k + ".onnx") for k in (REFERENCE, START)}
    options = {}
    for n in SNAPSHOTS:
        name = f"mix{n:02}"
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
    winner, gaps = select(s["paired"], s["offers"])
    if winner != s["selected"] or gaps != s["safety"] or meta["limits"] != LIMITS:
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
        "limits": LIMITS,
        "sha256": {k: digest(v) for k, v in models.items()},
    }
    guard = folder / "manifest.json"
    if guard.exists() and json.loads(guard.read_text()) != meta:
        raise ValueError("Changed weights or wall range")
    guard.write_text(json.dumps(meta, indent=2) + "\n")
    jobs = [(chunks, models, i, BATCH) for i in range(first, first + size, BATCH)]
    started = time.monotonic()
    record = tuple(k for k in models if k != REFERENCE) if stage == "final" else ()
    play = partial(group, defense=True, balance=True, record=record)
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
        k: compare(tables[REFERENCE], table, paired_challengers=True)
        for k, table in tables.items()
        if k != REFERENCE
    }
    vs_start = {
        k: compare(tables[START], table, paired_challengers=True)
        for k, table in tables.items()
        if k not in (REFERENCE, START)
    }
    best, gaps = select(paired, offers)
    result = {
        "manifest": meta,
        "paired": paired,
        "vs_start": vs_start,
        "safety": gaps,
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
