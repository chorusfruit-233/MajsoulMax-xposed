"""Add decision identifiers to a private training copy of cached_arena.py's build."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from cached_arena import patch


def build(root):
    src = root / "port"
    agent = src / "libriichi/src/agent"
    edits = [
        ("    player_ids: Vec<u8>,", "    player_ids: Vec<u8>,\n    hands: Vec<usize>,"),
        (
            "            player_ids: player_ids.to_vec(),",
            "            player_ids: player_ids.to_vec(),\n            hands: vec![0; size],",
        ),
        ("    action_idxs: Vec<usize>,", "    slots: Vec<(usize,usize,bool)>,\n    action_idxs: Vec<usize>,"),
        (
            "            action_idxs: vec![0; size],",
            "            slots: vec![],\n            action_idxs: vec![0; size],",
        ),
        (
            "        let wg = self.wg.clone();",
            "        let hand = self.hands[index];\n        let wg = self.wg.clone();",
        ),
        ("                action_idxs,\n", "                slots,\n                action_idxs,\n"),
        (
            "                states.push(kan_feature);",
            "                slots.push((index,hand,true));\n                states.push(kan_feature);",
        ),
        (
            "            states.push(feature);",
            "            slots.push((index,hand,false));\n            states.push(feature);",
        ),
        (
            "            let args = (states, masks, invisible_states);",
            """
            let slots = mem::take(&mut sync_fields.slots);
            let obj = self.engine.bind_borrowed(py);
            if obj.hasattr("record_slots")? {
                obj.call_method1("record_slots", (slots,))?;
            }
            let args = (states, masks, invisible_states);""",
        ),
        (
            "    fn set_scene(\n",
            """    fn end_kyoku(&mut self, index: usize) -> Result<()> {
        self.hands[index] += 1;
        Ok(())
    }

    fn set_scene(
""",
        ),
    ]
    for before, after in edits:
        patch(agent, "mortal", before, after)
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
        cwd=src,
        env=env,
        check=True,
    )
    (root / "libriichi.so").unlink(missing_ok=True)
    (root / "libriichi.so").symlink_to(root / "target/release/liblibriichi.so")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("training_copy", type=Path)
    build(parser.parse_args().training_copy.resolve())
