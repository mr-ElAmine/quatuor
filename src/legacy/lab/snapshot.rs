//! Cost and exactness of a slot's snapshot (`Engine::snapshot`, `Engine::restore`), on
//! which the server's reuse of prompt prefixes rests.

use std::time::Instant;

use anyhow::{Result, ensure};
use serde::Serialize;

use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_types::Heads;
use crate::legacy::engine::Engine;

#[derive(Debug, Serialize)]
pub struct SnapshotPoint {
    /// The positions of the stream at the snapshot.
    pub positions: usize,
    /// The bytes of the snapshot with its KV rows.
    pub bytes: usize,
    pub snapshot_milliseconds: f64,
    pub restore_milliseconds: f64,
    /// The logits of the tail, read after a restore in another slot (KV rows copied), are
    /// those of the stream that read on, bit for bit.
    pub other_slot_exact: bool,
    /// The same after a restore in the stream's own slot, without its KV rows.
    pub own_slot_exact: bool,
}

/// Reads `head` in slot 0 and snapshots it, then reads `tail` after it; restores the
/// snapshot in slot 1, then in slot 0 without its KV rows, and reads `tail` again each time.
pub fn snapshot(engine: &mut Engine<'_>, head: &[u32], tail: &[u32]) -> Result<SnapshotPoint> {
    ensure!(!tail.is_empty() && tail.len() <= MAX_ROWS, "the tail holds 1 to {MAX_ROWS} tokens");
    let rows = |slot: usize, tokens: &[u32]| tokens.iter().map(|&t| (slot, t)).collect::<Vec<_>>();
    engine.reset(0)?;
    engine.reset(1)?;
    for chunk in head.chunks(MAX_ROWS) {
        engine.cycle(&rows(0, chunk), false, Heads::Last)?;
    }
    let start = Instant::now();
    let with_kv = engine.snapshot(0, true)?;
    let snapshot_milliseconds = start.elapsed().as_secs_f64() * 1e3;
    let without_kv = engine.snapshot(0, false)?;
    let bits = |engine: &Engine<'_>| engine.logits(0).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    engine.cycle(&rows(0, tail), false, Heads::Last)?;
    let reference = bits(engine);
    let start = Instant::now();
    engine.restore(1, &with_kv)?;
    let restore_milliseconds = start.elapsed().as_secs_f64() * 1e3;
    engine.cycle(&rows(1, tail), false, Heads::Last)?;
    let other_slot_exact = bits(engine) == reference;
    engine.restore(0, &without_kv)?;
    engine.cycle(&rows(0, tail), false, Heads::Last)?;
    let own_slot_exact = bits(engine) == reference;
    Ok(SnapshotPoint { positions: head.len(), bytes: with_kv.bytes(), snapshot_milliseconds, restore_milliseconds, other_slot_exact, own_slot_exact })
}
