"""Build supervised, game-disjoint samples with Mateces' own v5 state machine."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import prepare

# Keep v5 tile counts, winds, rank, indicators, recency, rivers, melds,
# defense, action and EV planes. Pool the two 34x34 acceptance matrices.
# fmt: off
CHANNELS = [
    *range(14), 17, 18, 19, *range(21, 30), 129, 322, 323, 324, *range(517, 526),
    532, 539, *range(546, 606, 5), *range(606, 611), 613, 616, 619, 622, 623, 625, 626,
    *range(628, 635), 637, *range(639, 649), *range(651, 655), 657, 658,
    727, 728, 729, 731, 733, 738, 745, 746, 750, 762, 763, 767, 779,
]
# fmt: on
WIDTH = (len(CHANNELS) + 2) * 34 + 45


def build(directory):
    prepare.sanma(directory)
    src = directory / "sanma/src"
    (src / "main.rs").write_text((src / "lib.rs").read_text() + "\n" + (ROOT / "extract.rs").read_text())
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--features", "sanma", "--bin", "mortal_encoder"],
        cwd=src.parent,
        env=dict(os.environ, CARGO_TARGET_DIR=str(directory / "encoder/target")),
        check=True,
    )
    return directory / "encoder/target/release/mortal_encoder"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "games", "output"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--joint", action="store_true", help="All observable choices, including ron and tsumo")
    mode.add_argument("--wins-only", action="store_true", help="Complement the original non-win shards")
    args = parser.parse_args()
    directory, games, output = args.build.resolve(), args.games.resolve(), args.output.resolve()
    exe = build(directory)
    command = [exe, json.dumps(CHANNELS)]
    if args.joint:
        command.append("--joint")
    elif args.wins_only:
        command.append("--wins-only")
    lines = games.read_bytes().splitlines(keepends=True)
    output.mkdir(parents=True, exist_ok=True)

    def worker(i):
        block = lines[50 * i : 50 * (i + 1)]
        tmp = output / f"{i}.tmp"
        with tmp.open("wb") as f:
            subprocess.run(command, input=b"".join(block), stdout=f, check=True)
        tmp.replace(output / f"{i}.bin")

    with ThreadPoolExecutor(4) as p:
        list(p.map(worker, range((len(lines) + 49) // 50)))
