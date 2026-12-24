"""Build the Linux evaluation arena with cached EV tables and balanced pao payments."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

REV = "bf69bc320d6072bbeae2abfdc57bf876a5bab2e3"
CACHE = """
        // Memoize the pure calculator by all its arguments. The derived Debug
        // includes every option, meld and indicator including red tile identity.
        type Key = (String, InitState, bool, u8, i8);
        thread_local! {
            static MEMO: std::cell::RefCell<AHashMap<Key,Vec<Candidate>>> =
                std::cell::RefCell::new(AHashMap::default());
        }
        let key = (format!("{self:?}"), init_state.clone(), can_discard, tsumos_left, cur_shanten);
        if let Some(hit) = MEMO.with(|memo|memo.borrow().get(&key).cloned()) {
            return Ok(hit);
        }
"""
SAVE = """
        MEMO.with(|memo| {
            let mut entries = memo.borrow_mut();
            if entries.len() >= 48000 {entries.clear();}
            entries.insert(key, candidates.clone());
        });
        Ok(candidates)
"""


def patch(folder, name, before, after):
    path = folder / (name + ".rs")
    source = path.read_text()
    assert source.count(before) == 1
    path.write_text(source.replace(before, after))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = args.out.resolve()
    src = root / "port"
    src.mkdir(parents=True, exist_ok=False)
    cmd = [
        "git",
        "-C",
        str(args.repo),
        "archive",
        REV,
        "Cargo.toml",
        "Cargo.lock",
        "libriichi",
        "exe-wrapper",
    ]
    subprocess.run(["tar", "xf", "-", "-C", str(src)], input=subprocess.check_output(cmd), check=True)
    sp = src / "libriichi/src/algo/sp"
    patch(
        sp,
        "candidate",
        "#[derive(Debug)]\npub struct Candidate",
        "#[derive(Debug, Clone)]\npub struct Candidate",
    )
    patch(
        sp,
        "state",
        "#[derive(Clone)]\npub struct InitState",
        "#[derive(Clone, PartialEq, Eq, Hash)]\npub struct InitState",
    )
    marker = "        let state = State::from(init_state);"
    patch(sp, "calc", marker, CACHE + marker)
    patch(sp, "calc", "        Ok(candidates)\n", SAVE)
    # The port charges the liable player the full ron amount on a pao
    # tsumo but credits the winner a reduced two-payer tsumo amount.
    # Keep the arena's existing full liability rule and credit that payment.
    board = src / "libriichi/src/arena"
    patch(
        board,
        "board",
        """            // For pao to happen, the agari must have at least 1 yakuman so ron
            // point and sum of tsumo point should be equal.
            deltas[pao_target as usize] = -point.ron - honba_left * 300;""",
        """            deltas[pao_target as usize] = -point.ron - honba_left * 300;
            deltas[single_actor as usize] = point.ron + kyotaku_point + honba_left * 300;""",
    )
    patch(
        board,
        "board",
        """        };
        deltas[single_actor as usize] =
            point.tsumo_total(single_actor == self.oya) + kyotaku_point + honba_left * 300;""",
        """            deltas[single_actor as usize] =
                point.tsumo_total(single_actor == self.oya) + kyotaku_point + honba_left * 300;
        };""",
    )
    target = root / "target"
    env = dict(
        os.environ,
        PYO3_PYTHON=sys.executable,
        CARGO_PROFILE_RELEASE_LTO="false",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="12",
        CARGO_PROFILE_RELEASE_DEBUG="0",
        CARGO_TARGET_DIR=str(target),
    )
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "-p", "libriichi", "--lib", "-j", "2"],
        cwd=src,
        env=env,
        check=True,
    )
    (root / "libriichi.so").symlink_to(target / "release/liblibriichi.so")
