"""Compare mixed training with both its starting policy and the packaged policy."""

import argparse
import json
from pathlib import Path

from evaluate_joint import BASE
from evaluate_selfplay import ORIGINAL_SHA, choose, digest, run_tournament
from league import FINAL_FIRST, SCREEN_FIRST, SNAPSHOTS, START

SCREEN_SIZE = 96
FINAL_SIZE = 512
PREVIOUS = "previous"


def policies(root, stage):
    log = json.loads((root / "run/train.json").read_text())
    previous = root / "pool" / (START + ".onnx")
    if digest(BASE) != ORIGINAL_SHA or digest(previous) != log["start_sha256"]:
        raise ValueError("Changed comparison model")
    if log["start_sha256"] != "7a9fa51b834a15431cc123e8f174b68121e60c31ab94d11681d58fb8037bcde0":
        raise ValueError("Unexpected starting policy")
    fixed = {"baseline": BASE, PREVIOUS: previous}
    candidates = {}
    for n in SNAPSHOTS:
        name = f"round{n:02}"
        p = root / "run" / (name + ".onnx")
        recorded = log["history"][n - 1]
        if recorded["step"] != n or digest(p) != recorded["sha256"]:
            raise ValueError("Candidate does not match training log")
        candidates[name] = p
    if stage == "screen":
        return {**fixed, **candidates}
    screen = json.loads((root / "screen/result.json").read_text())
    meta = screen["manifest"]
    if meta["first"] != SCREEN_FIRST or meta["seeds"] != SCREEN_SIZE:
        raise ValueError("Different screen")
    if meta["sha256"] != {k: digest(v) for k, v in {**fixed, **candidates}.items()}:
        raise ValueError("Screened models changed")
    best = choose({k: screen["vs_original"][k]["measures"] for k in candidates})
    if best != screen["selected"]:
        raise ValueError("Recheck selection")
    return {**fixed, best: candidates[best]}


def run(root, stage, workers):
    first, n = (SCREEN_FIRST, SCREEN_SIZE) if stage == "screen" else (FINAL_FIRST, FINAL_SIZE)
    run_tournament(root, stage, workers, policies(root, stage), PREVIOUS, first, n, defense=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["screen", "final"])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.root, args.stage, args.workers)
