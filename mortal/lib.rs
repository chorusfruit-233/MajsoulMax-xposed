// SPDX-License-Identifier: AGPL-3.0-or-later
// Rebuild a single decision from public actions and the player's own hand.
// No global table or cross-round caches of player data.
#![allow(dead_code)]
mod algo;
mod array;
mod chi_type;
mod consts;
mod hand;
mod macros;
mod mjai;
mod rankings;
mod state;
mod tile;
mod vec_ops;

use jni::{JNIEnv, objects::{JByteArray, JClass}, sys::{jboolean, jfloatArray}};
use mjai::Event;
use serde::Deserialize;
use state::PlayerState;

#[derive(Deserialize)]
struct Request {
    seat: u8,
    hand: Vec<u8>,
    red: [u8; 3],
    events: Vec<Event>,
}

fn encode(bytes: &[u8], reach: bool) -> Option<Vec<f32>> {
    let Request { seat, hand, red, events } = serde_json::from_slice(bytes).ok()?;
    if seat > 3 || events.len() > 512 || !matches!(events.first(), Some(Event::StartKyoku { .. })) {
        return None;
    }
    let mut player = PlayerState::new(seat);
    for event in &events {
        player.update(event).ok()?;
    }
    if player.tehai().as_slice() != hand || player.akas_in_hand() != red.map(|r| r != 0)
        || !player.last_cans().can_act() {
        return None;
    }
    if reach {
        if !player.last_cans().can_riichi { return None; }
        player.update(&Event::Reach { actor: seat }).ok()?;
    }
    let (obs, mask) = player.encode_obs(4, false);
    let mut values = obs.as_slice()?.to_vec();
    values.extend(mask.iter().map(|&v| if v { 1.0 } else { 0.0 }));
    Some(values)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_chorusfruit_majsoulmax_Mortal_encode(
    env: JNIEnv<'_>, _: JClass<'_>, data: JByteArray<'_>, reach: jboolean,
) -> jfloatArray {
    // Treat malformed or unsupported replays as unavailable. Never unwind into the JVM.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let bytes = env.convert_byte_array(&data).ok()?;
        let values = encode(&bytes, reach != 0)?;
        let out = env.new_float_array(values.len() as i32).ok()?;
        env.set_float_array_region(&out, 0, &values).ok()?;
        Some(out.into_raw())
    })).ok().flatten().unwrap_or(std::ptr::null_mut())
}
