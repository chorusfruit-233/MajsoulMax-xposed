"""Matched three-seat evaluation against the previous app and two trained controls."""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

from arena import KEY, RIICHI_NORTH
from compare import compare, load, measures, totals
from evaluate_joint import BASE, group
from evaluate_selfplay import ORIGINAL_SHA, digest
from strike import FIXED, REFERENCE, START, check_pool
from tournament import merge

STAGES = {"screen": (3400000, 2048, 30000), "confirm": (3600000, 3072, 40000)}
BATCH = 8


def policies(root, controls=False, *, with_honor=True):
    check_pool(root / "pool")
    models = {
        "baseline": BASE,
        REFERENCE: root / "pool" / (REFERENCE + ".onnx"),
        START: root / "run" / (START + ".onnx"),
    }
    proof = json.loads(models[START].with_suffix(".json").read_text())
    assert proof == {"dense": FIXED[START], "mobile": digest(models[START])}
    if not controls:
        from train_honor import select_epoch as choose_honor
        from train_shape import select_epoch

        arms = [("shape", "train", select_epoch)]
        if with_honor:
            arms.append(("honor", "honor", choose_honor))
        for label, filename, choose in arms:
            log = json.loads((root / "run" / (filename + ".json")).read_text())
            assert log["fixed"] == {**FIXED, "baseline": ORIGINAL_SHA}
            step = choose(log["history"])
            name = f"{label}{step:02}"
            path = root / "run" / (name + ".onnx")
            assert name == log["selected"] and digest(path) == log["history"][step - 1]["sha256"]
            models[name] = path
    return models


def manifest(models, stage):
    first, n, threshold = STAGES[stage]
    return {
        "first": first,
        "seeds": n,
        "batch": BATCH,
        "points": threshold,
        "riichi_north": RIICHI_NORTH,
        "three_riichi_abort": threshold == 30000,
        "key": KEY,
        "opponent": ORIGINAL_SHA,
        "win_rule": "accept",
        "sha256": {k: digest(p) for k, p in models.items()},
    }


def validate(table, counts, meta, *, require_extension=True):
    idx = list(range(meta["first"], meta["first"] + meta["seeds"]))
    assert table["seed"][:, 0].tolist() == idx
    assert counts["free_hands"] + counts["locked_hands"] == table["threat_hands"].sum()
    assert counts["free_hit"] + counts["locked_hit"] == table["deal_to_riichi"].sum()
    assert counts["all_deals"] == table["deal_ins"].sum() and 0 <= counts["heavy"] <= counts["all_deals"]
    assert counts["declined_ron"] == counts["declined_tsumo"] == 0
    # With the original end rule, a draw can be offered to a player but
    # the arena terminates before acting on it. Only settlements count.
    aborted = counts["all_riichi_offers"] if meta["three_riichi_abort"] else 0
    assert counts["ron"] + counts["tsumo"] - aborted == table["wins"].sum()
    if require_extension and meta["points"] == 40000:
        assert counts["west_games"] > 0


def summarize(folder, meta, offers):
    tables = {k: load(folder / (k + ".csv")) for k in meta["sha256"]}
    rows = {}
    anchor = next(iter(tables))
    for name, table in tables.items():
        counts = Counter(offers[name])
        validate(table, counts, meta)
        total = {k: int(v.sum()) for k, v in totals(table).items()}
        rows[name] = {**measures(total), "heavy_pct": 100 * counts["heavy"] / total["hands"], "counts": total}
    diffs = {}
    for a, b in combinations(tables, 2):
        diffs[b + "_vs_" + a] = compare(tables[a], tables[b], paired_challengers=a != anchor)
    return {
        "manifest": meta,
        "hanchans": meta["seeds"] * (1 + 3 * (len(tables) - 1)),
        "offers": offers,
        "metrics": rows,
        "comparisons": diffs,
    }


def run(root, stage, workers, controls):
    import libriichi.arena

    models = policies(root, controls)
    folder = root / stage
    chunks = folder / "batches"
    chunks.mkdir(parents=True, exist_ok=True)
    meta = manifest(models, stage)
    if getattr(libriichi.arena, "three_riichi_abort", True) != meta["three_riichi_abort"]:
        raise ValueError("Incorrect all-riichi rule for this stage")
    if getattr(libriichi.arena, "end_points", 30000) != meta["points"]:
        raise ValueError("Incorrect end threshold for this stage")
    guard = folder / "manifest.json"
    if guard.exists() and json.loads(guard.read_text()) not in [meta, manifest(policies(root, True), stage)]:
        raise ValueError("Refusing to mix model versions or evaluation arms")
    tmp = guard.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2) + "\n")
    tmp.replace(guard)
    jobs = [(chunks, models, i, BATCH) for i in range(meta["first"], meta["first"] + meta["seeds"], BATCH)]
    keep = tuple(k for k in models if k not in ("baseline", REFERENCE)) if stage == "screen" else ()
    play = partial(group, defense=True, shape=True, record=keep)
    started = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for i, n in enumerate(pool.map(play, jobs), 1):
            print(stage, i * n, meta["seeds"], round(time.monotonic() - started, 1), flush=True)
    if controls:
        return
    offers = {}
    for name in models:
        merge(folder, name, jobs)
        count = Counter()
        for _, _, first, _ in jobs:
            count.update(json.loads((chunks / f"{name}-{first}.json").read_text()))
        offers[name] = dict(count)
    result = summarize(folder, meta, offers)
    dest = folder / "result.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(dest)
    for k, row in result["metrics"].items():
        print(
            k,
            {
                m: round(row[m], 4)
                for m in ("first_pct", "last_pct", "win_pct", "deal_in_pct", "heavy_pct", "mean_points")
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--controls", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(a.root.resolve(), a.stage, a.workers, a.controls)
