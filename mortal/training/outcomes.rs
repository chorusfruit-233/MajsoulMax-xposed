// SPDX-License-Identifier: AGPL-3.0-or-later
// Appended to lib.rs with the same label selection as extract.rs.
fn hand_returns(events: &[Event]) -> [i32; 3] {
    let mut result = [0; 3];
    for e in events {
        match *e {
            Event::ReachAccepted { actor } => result[actor as usize] -= 1000,
            Event::Hora {
                deltas: Some(d), ..
            }
            | Event::Ryukyoku { deltas: Some(d) } => {
                for i in 0..3 {
                    result[i] += d[i];
                }
            }
            _ => (),
        }
    }
    result
}

fn main() {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let events: Vec<Event> = serde_json::from_str(&line.unwrap()).unwrap();
        let mut states = [
            PlayerState::new(0),
            PlayerState::new(1),
            PlayerState::new(2),
        ];
        for hand in events.split_inclusive(|e| matches!(e, Event::EndKyoku)) {
            let points = hand_returns(hand);
            for (i, event) in hand.iter().enumerate() {
                let next = hand[i + 1..]
                    .iter()
                    .find(|n| !matches!(n, Event::Dora { .. } | Event::ReachAccepted { .. }));
                for (seat, state) in states.iter_mut().enumerate() {
                    let c = state.update(event).unwrap();
                    if !c.can_act() || c.can_agari() {
                        continue;
                    }
                    let Some(label) = next.and_then(|n| target(n, seat as u8)) else {
                        continue;
                    };
                    if label == 43 && !c.can_pass() {
                        continue;
                    }
                    let (_, mask) = state.encode_obs(5, false);
                    if !mask[label] || mask.iter().filter(|&&x| x).count() < 2 {
                        continue;
                    }
                    output.write_all(&[label as u8]).unwrap();
                    output
                        .write_all(&mask.iter().map(|&x| u8::from(x)).collect::<Vec<_>>())
                        .unwrap();
                    output.write_all(&points[seat].to_le_bytes()).unwrap();
                }
            }
        }
    }
}
