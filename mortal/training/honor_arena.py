"""A separate training arena for pairs of yakuhai pon and pass."""

import argparse
from pathlib import Path

from cached_arena import patch as replace
from dama_arena import build
from shape_arena import extend

CHOICE = """    ensure!(chase.is_none() && ps.last_cans().can_pon && ps.last_cans().can_pass());
    ensure!(!ctx.player_states.iter().any(|q| q.last_cans().can_agari()));
    let pai = ps.last_kawa_tile().context("no tile for pon")?;
    ensure!((27..34).contains(&pai.as_u8()) && pai.as_u8() != 30);
    let target = ps.last_cans().target_actor;
    let mut set: [EventExt; 3] = Default::default();
    if discard == 39 {
        set[actor as usize] = Event::Pon {
            actor,
            target,
            pai,
            consumed: [pai, pai],
        }.into();
    }
    if shuffle != 0 {
        board.shuffle_remainder(shuffle);
    }
"""


def patch(source, path):
    extend(source, path)
    script = path / "libriichi/src/arena/dama_fork.rs"
    text = script.read_text()
    i = text.index("    if chase.is_some() {")
    j = text.index("    Ok((board, set))", i)
    text = text[:i] + CHOICE + text[j:]
    text = text.replace("actor < 3 && discard < 37", "actor < 3 && matches!(discard, 39 | 43)").replace(
        "use crate::tile::Tile;\n", ""
    )
    script.write_text(text)
    # Include the full-game fork in the same binary, using exactly the
    # same call as the hand-level experiment. A pass may end the hand
    # before this player ever discards another tile.
    arena = script.parent
    if not (arena / "south_fork.rs").exists():
        replace(
            arena,
            "game",
            "pub struct BatchGame {",
            '#[path="south_fork.rs"]\npub(super) mod south_fork;\n\npub struct BatchGame {',
        )
        replace(
            arena,
            "mod",
            "    m.add_class::<OneVsTwo>()?;",
            "    m.add_function(wrap_pyfunction!(game::south_fork::finish_south, &m)?)?;\n    m.add_class::<OneVsTwo>()?;",
        )
    template = Path(__file__).with_name("south_fork.rs").read_text()
    i = template.index("    ensure!(ps.last_cans().can_discard);")
    j = template.index("    Ok((board, set))", i)
    text = (
        template[:i]
        + CHOICE.replace("chase.is_none() && ", "").replace("discard == 39", "action == 39")
        + template[j:]
    )
    text = text.replace("actor < 3 && action <= 37", "actor < 3 && matches!(action,39|43)").replace(
        "use crate::tile::Tile;\n", ""
    )
    i = text.index("                    // Retain the first discard")
    j = text.index("                    let settled", i)
    text = (
        text[:i]
        + """                    let idx = serde_json::from_str::<Vec<Event>>(&cases[*i].7)?.len();
                    let first = result.game_log[0].get(idx).context("missing continuation")?;
                    let took = matches!(first.event, Event::Pon {actor,..} if actor == me);
                    let action = if took {39} else {43};
                    ensure!(action == cases[*i].8);
"""
        + text[j:]
    )
    text = text.replace("                    let mut discard = None;\n", "").replace(
        'discard.context("missing discard")?', "action"
    )
    (arena / "south_fork.rs").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    build(a.source.resolve(), a.folder.resolve(), extend=patch)
