"""Align optional supervised point weights with training samples. No model inputs change."""

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np
from dataset import ROOT, WIDTH, prepare


def main(args):
    build = args.build.resolve()
    prepare.sanma(build)
    src = build / "sanma/src"
    # Only masks are needed. Drop the expensive single-player EV calculation
    # from this temporary extractor and check every resulting label and mask.
    encoder = src / "state/obs_repr.rs"
    code = encoder.read_text()
    assert code.count("state.single_player_tables()") == 1
    encoder.write_text(code.replace("state.single_player_tables()", "Err::<_, ()>(())"))
    target = (ROOT / "extract.rs").read_text().split("fn game(")[0]
    (src / "main.rs").write_text(
        (src / "lib.rs").read_text() + "\n" + target + (ROOT / "outcomes.rs").read_text()
    )
    dest = build / "encoder/target"
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--features", "sanma", "--bin", "mortal_encoder"],
        env=dict(os.environ, CARGO_TARGET_DIR=str(dest)),
        cwd=src.parent,
        check=True,
    )
    exe = dest / "release/mortal_encoder"
    games = args.games.read_bytes().splitlines(keepends=True)
    args.output.mkdir(exist_ok=True, parents=True)
    for i in range(3, 60):
        raw = subprocess.check_output([exe], input=b"".join(games[i * 50 : i * 50 + 50]))
        labels = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 49)
        existing = np.memmap(args.data / f"{i}.bin", mode="r", dtype=np.uint8).reshape(-1, WIDTH)
        np.testing.assert_array_equal(existing[:, :45], labels[:, :45])
        labels[:, 45:].copy().view("<i4").tofile(args.output / f"{i}.i32")
        print(i, len(labels), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["build", "games", "data", "output"]:
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
