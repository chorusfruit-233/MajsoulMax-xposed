"""Evaluate the single locked continuation against attack08 and watch04."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from evaluate_dama import evaluate
from evaluate_joint import group
from evaluate_selfplay import BATCH, ORIGINAL_SHA, digest
from strike import (
    FIXED,
    REFERENCE,
    START,
    check_pool,
)
from value_cases import DEV_FIRST as SPLIT
from value_study import TEST_FIRST, TEST_SIZE, select_epoch


def policies(root):
    check_pool(root / "pool")
    log = json.loads((root / "run/train.json").read_text())
    if log["fixed"] != {**FIXED, "baseline": ORIGINAL_SHA} or log["split"] != SPLIT:
        raise ValueError("The starting policy or data split changed")
    step = select_epoch(log["history"])
    name = f"value{step:02}"
    path = root / "run" / (name + ".onnx")
    if name != log["selected"] or digest(path) != log["history"][step - 1]["sha256"]:
        raise ValueError("Finalist does not match development selection")
    return {
        REFERENCE: root / "pool" / (REFERENCE + ".onnx"),
        START: root / "pool" / (START + ".onnx"),
        name: path,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    r = args.root.resolve()
    models = policies(r)
    # Save reference logs too, for the same heavy-loss checks on all three arms.
    batches = r / "final/batches"
    batches.mkdir(parents=True, exist_ok=True)
    jobs = [
        (batches, {REFERENCE: models[REFERENCE]}, i, BATCH)
        for i in range(TEST_FIRST, TEST_FIRST + TEST_SIZE, BATCH)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        play = partial(group, defense=True, balance=True, record=(REFERENCE,))
        completed = sum(pool.map(play, jobs))
        assert completed == TEST_SIZE
    evaluate(r, models, TEST_FIRST, TEST_SIZE, args.workers)
