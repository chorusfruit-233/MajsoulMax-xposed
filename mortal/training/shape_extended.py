"""Build a second, evaluation-only arena with a 40k target for end and dealer stop."""

import argparse
from pathlib import Path

from cached_arena import patch
from dama_arena import build


def extend(source, dest):
    relative = Path("libriichi/src/arena")
    arena = dest / relative
    (arena / "game.rs").write_text((source / relative / "game.rs").read_text())
    patch(arena, "game", "s >= 30000)", "s >= 40000)")
    patch(arena, "game", "self.scores[oya] >= 30000 {", "self.scores[oya] >= 40000 {")
    # The port otherwise asks for the next player's action, then discards
    # it and aborts the hand as soon as all three riichis are accepted.
    abort = """        if self.accepted_riichis == 3 {
            // 四家立直
            self.abortive_ryukyoku();
            return Ok(Poll::End);
        }"""
    replacement = "        // Continue playing when all three players have declared riichi."
    if replacement not in (arena / "board.rs").read_text():
        patch(arena, "board", abort, replacement)
    flag = '    m.add("three_riichi_abort", false)?;'
    if flag not in (arena / "mod.rs").read_text():
        register = "    m.add_class::<ThreeWay>()?;"
        patch(arena, "mod", register, flag + "\n" + register)
    marker = '    m.add("end_points", 40000u32)?;'
    if marker not in (arena / "mod.rs").read_text():
        register = "    m.add_class::<ThreeWay>()?;"
        patch(arena, "mod", register, marker + "\n" + register)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.source.resolve(), a.out.resolve(), extend=extend)
