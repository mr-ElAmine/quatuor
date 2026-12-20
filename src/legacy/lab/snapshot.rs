//! Cost and exactness of a slot's snapshot (`Engine::snapshot`, `Engine::restore`), on
//! which the server's reuse of prompt prefixes rests.

use std::time::Instant;

use anyhow::{Result, ensure};
use serde::Serialize;

use crate::application::services::decoding::decoder::decoder_service::DecoderService;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_types::Heads;
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;
use crate::legacy::legacy_shim::LegacyResult;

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
pub fn snapshot(engine: &mut DecoderService<'_, Objc2MetalInfrastructure>, head: &[u32], tail: &[u32]) -> Result<SnapshotPoint> {
    ensure!(!tail.is_empty() && tail.len() <= MAX_ROWS, "the tail holds 1 to {MAX_ROWS} tokens");
    let rows = |slot: usize, tokens: &[u32]| tokens.iter().map(|&t| (slot, t)).collect::<Vec<_>>();
    engine.reset(0).legacy()?;
    engine.reset(1).legacy()?;
    for chunk in head.chunks(MAX_ROWS) {
        engine.cycle(&rows(0, chunk), false, Heads::Last).legacy()?;
    }
    let start = Instant::now();
    let with_kv = engine.snapshot(0, true).legacy()?;
    let snapshot_milliseconds = start.elapsed().as_secs_f64() * 1e3;
    let without_kv = engine.snapshot(0, false).legacy()?;
    let bits = |engine: &DecoderService<'_, Objc2MetalInfrastructure>| engine.logits(0).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    engine.cycle(&rows(0, tail), false, Heads::Last).legacy()?;
    let reference = bits(engine);
    let start = Instant::now();
    engine.restore(1, &with_kv).legacy()?;
    let restore_milliseconds = start.elapsed().as_secs_f64() * 1e3;
    engine.cycle(&rows(1, tail), false, Heads::Last).legacy()?;
    let other_slot_exact = bits(engine) == reference;
    engine.restore(0, &without_kv).legacy()?;
    engine.cycle(&rows(0, tail), false, Heads::Last).legacy()?;
    let own_slot_exact = bits(engine) == reference;
    Ok(SnapshotPoint { positions: head.len(), bytes: with_kv.target().bytes(), snapshot_milliseconds, restore_milliseconds, other_slot_exact, own_slot_exact })
}
