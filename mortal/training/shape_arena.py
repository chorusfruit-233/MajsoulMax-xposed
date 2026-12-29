"""Observe actual tenpai and live, non-furiten ron waits in the paired training arena."""

import argparse
from pathlib import Path

from cached_arena import patch
from dama_arena import build

# An opponent cannot make a choice between a discard and this observation.
# The board may have automatically drawn a hidden tile for the next seat.
# Neither that tile nor the actual contents of the wall are inspected.
OBSERVE = """let seat = seats[i] as usize;
                let discarded = matches!(actions[seat].event, Event::Dahai { .. });
                let phase = board.poll(std::mem::take(actions))?;
                if discarded {
                    let ps = &board.agent_context().player_states[seat];
                    let [count, ready, live, copies, kinds] = &mut progress[i];
                    *count += 1;
                    if ps.shanten() == 0 {
                        if *ready == 0 {
                            *ready = *count;
                        }
                        if *live == 0 {
                            (*copies, *kinds) = ps.visible_ron_waits();
                            if *copies > 0 {
                                *live = *count;
                            }
                        }
                    }
                }
                match phase {"""


def extend(source, dest):
    agent = "libriichi/src/state/agent_helper.rs"
    helper = Path(__file__).with_name("shape_waits.rs").read_text()
    (dest / agent).write_text((source / agent).read_text() + "\n" + helper)
    arena = dest / "libriichi/src/arena"
    patch(arena, "dama_fork", "bool, bool, bool, bool, bool);", "bool, bool, bool, bool, bool, [u8; 5]);")
    patch(
        arena,
        "dama_fork",
        "let mut done =",
        "let mut progress = vec![[0u8; 5]; seats.len()];\n        let mut done =",
    )
    patch(arena, "dama_fork", "match board.poll(std::mem::take(actions))? {", OBSERVE)
    patch(
        arena,
        "dama_fork",
        "result.has_abortive_ryukyoku,",
        "result.has_abortive_ryukyoku,\n                            progress[i],",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.source.resolve(), a.out.resolve(), extend=extend)
