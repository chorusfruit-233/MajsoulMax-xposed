// SPDX-License-Identifier: AGPL-3.0-or-later
// Appended only to a standalone training executable by dataset.py.
use std::io::{self, BufRead, Write};
use std::time::Instant;

fn target(next: &Event, actor: u8) -> Option<usize> {
    if next.actor() != Some(actor) {
        return Some(43);
    }
    match next {
        Event::Dahai { pai, .. } => Some(pai.as_usize()),
        Event::Reach { .. } => Some(37),
        Event::Nukidora { .. } => Some(38),
        Event::Pon { .. } => Some(39),
        Event::Ankan { .. } | Event::Kakan { .. } | Event::Daiminkan { .. } => Some(40),
        Event::Hora { .. } => Some(41),
        _ => None,
    }
}

fn game(events: &[Event], channels: &[usize]) -> Option<Vec<u8>> {
    let mut states = [
        PlayerState::new(0),
        PlayerState::new(1),
        PlayerState::new(2),
    ];
    let mut buf = Vec::new();
    for (i, event) in events.iter().enumerate() {
        let next = events[i + 1..]
            .iter()
            .find(|n| !matches!(n, Event::Dora { .. } | Event::ReachAccepted { .. }));
        for (seat, state) in states.iter_mut().enumerate() {
            let c = state.update(event).ok()?;
            if !c.can_act() || c.can_agari() {
                continue;
            }
            let Some(label) = next.and_then(|n| target(n, seat as u8)) else {
                continue;
            };
            if label == 43 && !c.can_pass() {
                continue;
            }
            let (obs, mask) = state.encode_obs(5, false);
            if !mask[label] || mask.iter().filter(|&&x| x).count() < 2 {
                continue;
            }
            buf.push(label as u8);
            buf.extend(mask.iter().map(|&x| u8::from(x)));
            for &ch in channels {
                buf.extend(obs.row(ch).iter().map(|&v| (255. * v).round() as u8));
            }
            for base in [659, 693] {
                for t in 0..34 {
                    let required = obs.row(base + t);
                    let live: f32 = required
                        .iter()
                        .zip(obs.row(609))
                        .map(|(&a, &b)| a * (1. - b))
                        .sum();
                    buf.push((live * 12.).round() as u8);
                }
            }
        }
    }
    Some(buf)
}

fn main() {
    let channels: Vec<usize> = serde_json::from_str(&std::env::args().nth(1).unwrap()).unwrap();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut games = 0;
    let mut samples = 0;
    let st = Instant::now();
    for line in io::stdin().lock().lines() {
        let events: Vec<Event> = serde_json::from_str(&line.unwrap()).unwrap();
        if let Ok(Some(buf)) = std::panic::catch_unwind(|| game(&events, &channels)) {
            games += 1;
            samples += buf.len() / (45 + (channels.len() + 2) * 34);
            output.write_all(&buf).unwrap();
            if games % 50 == 0 {
                eprintln!("{games} games {samples} decisions in {:?}", st.elapsed());
            }
        }
    }
    eprintln!(
        "final {games} games {samples} decisions in {:?}",
        st.elapsed()
    );
}
