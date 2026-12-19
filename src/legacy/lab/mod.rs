//! The kernel laboratory: micro-benchmarks that measure what this GPU gives.
//!
//! Each experiment returns numbers; `journal` keeps them so that a decision of the engine
//! can cite the measurement it rests on.

pub mod column;
pub mod journal;
pub mod linear;
pub mod machine;
pub mod snapshot;

/// The best and the median of repeated timings, in seconds.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Timing {
    pub best: f64,
    pub median: f64,
    pub runs: usize,
}

impl Timing {
    pub fn of(mut samples: Vec<f64>) -> Self {
        samples.sort_by(f64::total_cmp);
        Self { best: samples[0], median: samples[samples.len() / 2], runs: samples.len() }
    }
}

/// Deterministic values in [-1, 1).
pub fn noise(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        })
        .collect()
}
