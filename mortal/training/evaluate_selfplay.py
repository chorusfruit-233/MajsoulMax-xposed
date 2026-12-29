"""Screen preselected self-play checkpoints, then evaluate the winner on untouched walls."""

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from arena import KEY
from compare import compare
from evaluate_joint import BASE, group
from selfplay import FINAL_FIRST, SCREEN_FIRST
from tournament import merge

CHECKPOINTS = (8, 16, 24, 32)
SCREEN_SIZE, FINAL_SIZE, BATCH = 128, 1024, 8
ORIGINAL_SHA = "c9b100c5d56beca8faba56cb42b8efdaa6d72ac98e93d0516a0284e81fa78f17"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose(metrics):
    # Highest first-place rate. Tie-break on mean rank, points and training step.
    return min(
        metrics,
        key=lambda k: (
            -metrics[k]["first_pct"]["candidate"],
            metrics[k]["mean_rank"]["candidate"],
            -metrics[k]["mean_points"]["candidate"],
            k,
        ),
    )


def policies(root, stage):
    history = json.loads((root / "ppo" / "train.json").read_text())
    fixed = {"baseline": BASE, "joint": root / "joint.onnx"}
    if digest(BASE) != ORIGINAL_SHA or digest(fixed["joint"]) != history["start_sha256"]:
        raise ValueError("Changed reference")
    snapshots = {}
    for step in CHECKPOINTS:
        k = f"step{step:02d}"
        path = root / "ppo" / (k + ".onnx")
        rec = history["history"][step - 1]
        if rec["step"] != step or digest(path) != rec["sha256"]:
            raise ValueError("Wrong training checkpoint")
        snapshots[k] = path
    if stage == "screen":
        return {**fixed, **snapshots}
    result = json.loads((root / "screen" / "result.json").read_text())
    best = result["selected"]
    if result["manifest"]["sha256"] != {k: digest(p) for k, p in {**fixed, **snapshots}.items()}:
        raise ValueError("Screened weights do not match")
    if best != choose({k: result["vs_original"][k]["measures"] for k in snapshots}):
        raise ValueError("Winner does not match selection rule")
    return {**fixed, best: snapshots[best]}


def run(root, stage, workers):
    models = policies(root, stage)
    first, n = (SCREEN_FIRST, SCREEN_SIZE) if stage == "screen" else (FINAL_FIRST, FINAL_SIZE)
    run_tournament(root, stage, workers, models, "joint", first, n)


def run_tournament(root, stage, workers, models, previous, first, n, *, defense=False, attack=False):
    """Each seed has one all-baseline game and three games per alternative."""
    if previous is None:
        if len(models) != 2 or models.get("baseline") != BASE:
            raise ValueError("Expected a single replication challenger")
    elif previous == "baseline" or previous not in models or models.get("baseline") != BASE:
        raise ValueError("Inconsistent tournament arms")
    if n <= 0 or n % BATCH:
        raise ValueError("Use complete tournament batches")
    folder = root / stage
    manifest = {
        "first": first,
        "seeds": n,
        "key": KEY,
        "batch": BATCH,
        "sha256": {k: digest(p) for k, p in models.items()},
    }
    if defense:
        manifest["defense"] = True
    if attack:
        manifest["attack"] = True
    chunks = folder / "batches"
    chunks.mkdir(exist_ok=True, parents=True)
    guard = folder / "manifest.json"
    if guard.exists() and json.loads(guard.read_text()) != manifest:
        raise ValueError("Use a new folder for changed models or seeds")
    guard.write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [(chunks, models, i, BATCH) for i in range(first, first + n, BATCH)]
    ts = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for j, count in enumerate(pool.map(partial(group, defense=defense, attack=attack), jobs), 1):
            print(stage, j * count, n, round(time.time() - ts, 1), flush=True)
    offers = {}
    tables = {}
    for name in models:
        tables[name] = merge(folder, name, jobs)
        if tables[name]["seed"][:, 0].tolist() != list(range(first, first + n)):
            raise ValueError("Missing seed")
        stats = Counter()
        for _, _, start, _ in jobs:
            stats.update(json.loads((chunks / f"{name}-{start}.json").read_text()))
        offers[name] = dict(stats)
    versus = {k: compare(tables["baseline"], v) for k, v in tables.items() if k != "baseline"}
    best = choose({k: s["measures"] for k, s in versus.items() if k != previous})
    results = {
        "manifest": manifest,
        "selected": best,
        "offers": offers,
        "vs_original": versus,
        "hanchans": n * (1 + 3 * (len(models) - 1)),
    }
    if previous is not None:
        results["vs_" + previous] = compare(tables[previous], tables[best], paired_challengers=True)
    (folder / "result.json").write_text(json.dumps(results, indent=2) + "\n")
    print(stage, best, results["hanchans"], flush=True)
    for k, v in versus.items():
        print(
            k,
            {
                name: round(v["measures"][name]["candidate"], 4)
                for name in (
                    "first_pct",
                    "mean_rank",
                    "win_pct",
                    "mean_points",
                    "deal_in_pct",
                    "pon_per_100_hands",
                    "riichi_pct",
                )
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
