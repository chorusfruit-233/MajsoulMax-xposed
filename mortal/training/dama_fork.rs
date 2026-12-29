// Added only to a private training copy of the pinned sanma arena.
use super::board::{Board, BoardState, Poll};
use crate::agent::new_py_agent;
use crate::mjai::{Event, EventExt};
use crate::tile::Tile;
use anyhow::{Context, Result, ensure};
use pyo3::prelude::*;

type Case = (u64, u64, u8, u8, u8, u8, [i32; 3], String, u8, u64);
type Outcome = ([i32; 3], u8, bool, bool, bool, bool, bool);

fn restore(case: &Case, chase: Option<bool>) -> Result<(BoardState, [EventExt; 3])> {
    let (seed, key, actor, kyoku, honba, kyotaku, scores, ref raw, discard, shuffle) = *case;
    ensure!(actor < 3 && discard < 37);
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
    if chase.is_some() {
        ensure!(ps.last_cans().can_riichi);
        ensure!(ps.discard_candidates_with_unconditional_tenpai_aka()[discard as usize]);
    } else {
        ensure!(ps.last_cans().can_discard);
        ensure!(ps.discard_candidates_aka()[discard as usize]);
    }
    let pai = Tile::try_from(discard)?;
    let tsumogiri = ps.last_self_tsumo() == Some(pai);
    if shuffle != 0 {
        board.shuffle_remainder(shuffle);
    }
    if chase == Some(true) {
        let mut set: [EventExt; 3] = Default::default();
        set[actor as usize] = Event::Reach { actor }.into();
        ensure!(matches!(board.poll(set)?, Poll::InGame));
    }
    let mut set: [EventExt; 3] = Default::default();
    set[actor as usize] = Event::Dahai {
        actor,
        pai,
        tsumogiri,
    }
    .into();
    Ok((board, set))
}

// Run both actions on the same live wall, with all decisions after the
// intervention made by the original opponent policies and frozen learner.
// In discard-only mode the caller supplies one row per explicit discard.
// The original default keeps the two riichi/dama branches for each row.
#[pyfunction]
#[pyo3(signature = (me, others, cases, discard_only=false))]
pub fn hand_pairs(
    me: PyObject,
    others: PyObject,
    cases: Vec<Case>,
    discard_only: bool,
    py: Python<'_>,
) -> Result<Vec<Outcome>> {
    py.allow_threads(move || {
        let mut states = Vec::new();
        let mut seats = Vec::new();
        let mut rest = Vec::new();
        let modes: &[Option<bool>] = if discard_only {
            &[None]
        } else {
            &[Some(false), Some(true)]
        };
        for row in &cases {
            for &chase in modes {
                seats.push(row.2);
                rest.extend((0..3).filter(|i| *i != row.2));
                states.push(restore(row, chase)?);
            }
        }
        let mut agents = [new_py_agent(me, &seats)?, new_py_agent(others, &rest)?];
        for i in 0..seats.len() {
            agents[0].start_game(i)?;
            agents[1].start_game(i * 2)?;
            agents[1].start_game(i * 2 + 1)?;
        }
        let mut done = vec![None; seats.len()];
        let index = |i: usize, p: usize| {
            let own = seats[i] as usize;
            if p == own {
                (0, i)
            } else {
                (1, 2 * i + p - usize::from(p > own))
            }
        };
        while done.iter().any(Option::is_none) {
            for (i, (board, actions)) in states.iter_mut().enumerate() {
                if done[i].is_some() {
                    continue;
                }
                match board.poll(std::mem::take(actions))? {
                    Poll::InGame => {
                        let ctx = board.agent_context();
                        for (p, ps) in ctx.player_states.iter().enumerate() {
                            if ps.last_cans().can_act() {
                                let (a, j) = index(i, p);
                                agents[a].set_scene(j, ctx.log, ps, None)?;
                            }
                        }
                    }
                    Poll::End => {
                        let result = board.end();
                        let mut win = false;
                        let mut hit = false;
                        let mut accepted = false;
                        for e in board.agent_context().log {
                            match e.event {
                                Event::Hora { actor, target, .. } => {
                                    win |= actor == seats[i];
                                    hit |= target == seats[i] && actor != target;
                                }
                                Event::ReachAccepted { actor } if actor == seats[i] => {
                                    accepted = true
                                }
                                _ => (),
                            }
                        }
                        done[i] = Some((
                            result.scores,
                            result.kyotaku_left,
                            win,
                            hit,
                            accepted,
                            result.can_renchan,
                            result.has_abortive_ryukyoku,
                        ));
                    }
                }
            }
            for (i, (board, actions)) in states.iter_mut().enumerate() {
                if done[i].is_some() {
                    continue;
                }
                let ctx = board.agent_context();
                for (p, ps) in ctx.player_states.iter().enumerate() {
                    if ps.last_cans().can_act() {
                        let (a, j) = index(i, p);
                        actions[p] = agents[a].get_reaction(j, ctx.log, ps, None)?;
                    }
                }
            }
        }
        Ok(done.into_iter().flatten().collect())
    })
}
