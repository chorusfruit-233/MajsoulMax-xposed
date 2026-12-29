// Added only to a private training copy of the pinned sanma arena.
use super::{Board, BoardState, Game, Index, Poll};
use crate::agent::new_py_agent;
use crate::mjai::{Event, EventExt};
use crate::tile::Tile;
use anyhow::{Context, Result, ensure};
use pyo3::prelude::*;

type Case = (u64, u64, u8, u8, u8, u8, [i32; 3], String, u8, u64);
type Outcome = ([i32; 3], [i32; 3], bool, bool, bool, u8, usize);

fn restore(case: &Case) -> Result<(BoardState, [EventExt; 3])> {
    let (seed, key, actor, kyoku, honba, kyotaku, scores, ref raw, action, shuffle) = *case;
    ensure!(actor < 3 && action <= 37);
    let prefix: Vec<Event> = serde_json::from_str(raw)?;
    let mut initial = Board {
        kyoku,
        honba,
        kyotaku,
        scores,
        ..Default::default()
    };
    initial.init_from_seed((seed, key));
    let mut board = initial.into_state();
    let mut reactions: [EventExt; 3] = Default::default();
    loop {
        ensure!(matches!(board.poll(reactions)?, Poll::InGame));
        let n = board.agent_context().log.len();
        ensure!(n <= prefix.len());
        if n == prefix.len() {
            break;
        }
        let next = prefix[n..]
            .iter()
            .find(|e| !e.is_in_game_announce())
            .context("short prefix")?;
        reactions = Default::default();
        if !matches!(next, Event::Tsumo { .. }) {
            reactions[next.actor().context("actor")? as usize] = next.clone().into();
        }
    }
    let ctx = board.agent_context();
    for (want, actual) in prefix.iter().zip(ctx.log) {
        match (want, &actual.event) {
            (Event::StartKyoku { tehais: a, .. }, Event::StartKyoku { tehais: b, .. }) => {
                ensure!(a[actor as usize] == b[actor as usize])
            }
            (Event::Tsumo { actor: i, .. }, Event::Tsumo { actor: j, .. }) if *i != actor => {
                ensure!(i == j)
            }
            _ => ensure!(want == &actual.event, "history mismatch"),
        }
    }
    let ps = &ctx.player_states[actor as usize];
    ensure!(ps.last_cans().can_discard);
    let mut set: [EventExt; 3] = Default::default();
    if action == 37 {
        ensure!(ps.last_cans().can_riichi);
        set[actor as usize] = Event::Reach { actor }.into();
    } else {
        ensure!(ps.discard_candidates_aka()[action as usize]);
        let pai = Tile::try_from(action)?;
        let tsumogiri = ps.last_self_tsumo() == Some(pai);
        set[actor as usize] = Event::Dahai {
            actor,
            pai,
            tsumogiri,
        }
        .into();
    }
    if shuffle != 0 {
        board.shuffle_remainder(shuffle);
    }
    Ok((board, set))
}

// Change one legal action. The port's ordinary Game::poll and commit handle
// deposits, dealer repeats, busts, ranking ties and all later choices.
#[pyfunction]
pub fn finish_south(
    me: PyObject,
    others: PyObject,
    cases: Vec<Case>,
    py: Python<'_>,
) -> Result<Vec<Outcome>> {
    py.allow_threads(move || {
        let mut games = Vec::new();
        let mut seats = Vec::new();
        let mut rest = Vec::new();
        for (i, row) in cases.iter().enumerate() {
            let seat = row.2;
            let (board, last_reactions) = restore(row)?;
            let indexes = std::array::from_fn(|p| {
                if p == seat as usize {
                    Index {
                        agent_idx: 0,
                        player_id_idx: i,
                    }
                } else {
                    Index {
                        agent_idx: 1,
                        player_id_idx: 2 * i + p - usize::from(p > seat as usize),
                    }
                }
            });
            seats.push(seat);
            rest.extend((0..3).filter(|p| *p != seat));
            games.push((
                i,
                Box::new(Game {
                    length: 6,
                    seed: (if row.9 == 0 { row.0 } else { row.9 }, row.1),
                    indexes,
                    kyoku_started: true,
                    board,
                    last_reactions,
                    kyoku: row.3,
                    honba: row.4,
                    kyotaku: row.5,
                    scores: row.6,
                    ..Default::default()
                }),
            ));
        }
        let mut agents = [new_py_agent(me, &seats)?, new_py_agent(others, &rest)?];
        for i in 0..seats.len() {
            agents[0].start_game(i)?;
            agents[1].start_game(2 * i)?;
            agents[1].start_game(2 * i + 1)?;
        }
        let mut out = vec![None; seats.len()];
        while !games.is_empty() {
            for (_, g) in &mut games {
                g.poll(&mut agents)?;
            }
            let mut finished = Vec::new();
            for (slot, (i, g)) in games.iter_mut().enumerate() {
                if let Some(result) = g.commit(&mut agents)? {
                    let me = seats[*i];
                    let mut win = false;
                    let mut hit = false;
                    let mut accepted = false;
                    let mut discard = None;
                    for e in &result.game_log[0] {
                        match e.event {
                            Event::Hora { actor, target, .. } => {
                                win |= actor == me;
                                hit |= target == me && actor != target;
                            }
                            Event::ReachAccepted { actor } if actor == me => accepted = true,
                            _ => (),
                        }
                    }
                    // Retain the first discard after the fork, not a later draw-discard.
                    let idx = serde_json::from_str::<Vec<Event>>(&cases[*i].7)?.len();
                    for e in result.game_log[0].iter().skip(idx) {
                        if let Event::Dahai { actor, pai, .. } = e.event {
                            ensure!(actor == me);
                            discard = Some(pai.as_u8());
                            break;
                        }
                    }
                    let settled = match result.game_log.get(1).map(|h| &h[0].event) {
                        Some(Event::StartKyoku { scores, .. }) => *scores,
                        None => result.scores,
                        _ => anyhow::bail!("invalid next hand"),
                    };
                    out[*i] = Some((
                        result.scores,
                        settled,
                        win,
                        hit,
                        accepted,
                        discard.context("missing discard")?,
                        result.game_log.len(),
                    ));
                    finished.push(slot);
                }
            }
            for i in finished.into_iter().rev() {
                games.swap_remove(i);
            }
        }
        Ok(out.into_iter().flatten().collect())
    })
}
