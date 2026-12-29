"""Locate the first divergence of each riichi policy against the same parent."""

import argparse
from pathlib import Path

from analyze_strike import run
from evaluate_value import policies
from value_guard import guard_policies
from value_study import TEST_FIRST

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    for path, load in ((args.root, policies), (args.root / "guarded", guard_policies)):
        run(path, args.workers, args.verify, first=TEST_FIRST, models=load(args.root), filename="value.json")
