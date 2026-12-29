"""Recheck first action changes on matching prefixes of new Watch games."""

import argparse
from pathlib import Path

from analyze_tempo import run
from evaluate_watch import policies
from watch import TEST_FIRST
from watch_risk import losses

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(
        args.root.resolve(),
        args.workers,
        args.verify,
        load=policies,
        first=TEST_FIRST,
        prefix="watch",
        details=losses,
    )
