"""Evaluate the single locked continuation against attack08 and dama04."""

import argparse
import json
from pathlib import Path

from evaluate_dama import evaluate
from evaluate_selfplay import ORIGINAL_SHA, digest
from guard import (
    FIXED,
    REFERENCE,
    SPLIT,
    START,
    TEST_FIRST,
    TEST_SIZE,
    check_pool,
    rank_candidates,
)


def policies(root):
    check_pool(root / "pool")
    log = json.loads((root / "run/train.json").read_text())
    if log["fixed"] != {**FIXED, "baseline": ORIGINAL_SHA} or log["split"] != SPLIT:
        raise ValueError("The starting policy or data split changed")
    step = rank_candidates(log["history"])
    name = f"guard{step:02}"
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
    evaluate(r, policies(r), TEST_FIRST, TEST_SIZE, args.workers)
