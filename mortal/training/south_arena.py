"""Add full hanchan continuation to a separate training build."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from cached_arena import patch


def build(source, root):
    path = root / "port"
    if not path.exists():
        shutil.copytree(source / "port", path)
        arena = path / "libriichi/src/arena"
        patch(
            arena,
            "game",
            "pub struct BatchGame {",
            '#[path="south_fork.rs"]\npub(super) mod south_fork;\n\npub struct BatchGame {',
        )
        patch(
            arena,
            "mod",
            "    m.add_class::<OneVsTwo>()?;",
            "    m.add_function(wrap_pyfunction!(game::south_fork::finish_south, &m)?)?;\n    m.add_class::<OneVsTwo>()?;",
        )
        patch(
            arena,
            "board",
            "impl BoardState {",
            """impl BoardState {
    pub(super) fn shuffle_remainder(&mut self, key:u64) {
        let mut rng=ChaCha12Rng::seed_from_u64(key);
        self.board.yama.shuffle(&mut rng);
    }""",
        )
    shutil.copyfile(Path(__file__).with_name("south_fork.rs"), path / "libriichi/src/arena/south_fork.rs")
    env = dict(
        os.environ,
        PYO3_PYTHON=sys.executable,
        CARGO_PROFILE_RELEASE_LTO="false",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="12",
        CARGO_PROFILE_RELEASE_DEBUG="0",
        CARGO_TARGET_DIR=str(root / "target"),
    )
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "-p", "libriichi", "--lib", "-j", "3"],
        cwd=path,
        env=env,
        check=True,
    )
    (root / "libriichi.so").unlink(missing_ok=True)
    (root / "libriichi.so").symlink_to(root / "target/release/liblibriichi.so")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    build(args.source.resolve(), args.out.resolve())
