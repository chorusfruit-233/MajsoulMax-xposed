"""Compare targeted attack training with both its starting policy and the packaged policy."""

import argparse
import json
from pathlib import Path

from attack import (
    FINAL_FIRST,
    FINAL_SIZE,
    SCREEN_FIRST,
    SCREEN_SIZE,
    SNAPSHOTS,
    START,
    check_pool,
)
from evaluate_joint import BASE
from evaluate_selfplay import ORIGINAL_SHA, choose, digest, run_tournament

PREVIOUS = "previous"
REPEAT_FIRST, REPEAT_SIZE = 1000000, 512
REPEAT_MODEL = "add3d1f235d3694d075f671553c54929231db72a1e5153028a472aac5e6013b0"


def policies(root, stage):
    log = json.loads((root / "run/train.json").read_text())
    previous = root / "pool" / (START + ".onnx")
    if digest(BASE) != ORIGINAL_SHA or digest(previous) != log["start_sha256"]:
        raise ValueError("Changed comparison model")
    check_pool(root / "pool")
    if log["first"] != 700000 or len(log["history"]) != SNAPSHOTS[-1]:
        raise ValueError("Unexpected attack training history")
    fixed = {"baseline": BASE, PREVIOUS: previous}
    candidates = {}
    for n in SNAPSHOTS:
        name = f"attack{n:02}"
        p = root / "run" / (name + ".onnx")
        recorded = log["history"][n - 1]
        if recorded["step"] != n or digest(p) != recorded["sha256"]:
            raise ValueError("Candidate does not match training log")
        candidates[name] = p
    if stage == "screen":
        return {**fixed, **candidates}
    screen = json.loads((root / "screen/result.json").read_text())
    meta = screen["manifest"]
    if not meta.get("attack") or meta["first"] != SCREEN_FIRST or meta["seeds"] != SCREEN_SIZE:
        raise ValueError("Different screen")
    if meta["sha256"] != {k: digest(v) for k, v in {**fixed, **candidates}.items()}:
        raise ValueError("Screened models changed")
    best = choose({k: screen["vs_original"][k]["measures"] for k in candidates})
    if best != screen["selected"]:
        raise ValueError("Recheck selection")
    return {**fixed, best: candidates[best]}


def run(root, stage, workers):
    if stage == "repeat":
        models = policies(root, "final")
        results = json.loads((root / "final/result.json").read_text())
        name = results["selected"]
        if name != "attack08" or name not in models or digest(models[name]) != REPEAT_MODEL:
            raise ValueError("Repeat is fixed to the original screening winner")
        if results["manifest"]["sha256"] != {k: digest(v) for k, v in models.items()}:
            raise ValueError("Different primary test")
        del models[PREVIOUS]
        return run_tournament(
            root, stage, workers, models, None, REPEAT_FIRST, REPEAT_SIZE, defense=True, attack=True
        )
    first, n = (SCREEN_FIRST, SCREEN_SIZE) if stage == "screen" else (FINAL_FIRST, FINAL_SIZE)
    run_tournament(root, stage, workers, policies(root, stage), PREVIOUS, first, n, defense=True, attack=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["screen", "final", "repeat"])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.root, args.stage, args.workers)
