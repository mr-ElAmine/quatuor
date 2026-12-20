use serde::Serialize;

use crate::domain::decoding::decoding_types::CycleTime;

#[derive(Serialize)]
pub struct SpeculativePoint {
    streams: usize,
    half_experts: bool,
    half_dense: bool,
    threshold: f32,
    tokens_per_stream: usize,
    total_tokens_per_second: f64,
    stream_tokens_per_second: f64,
    cycles: usize,
    tokens_per_stream_cycle: f64,
    rows_per_stream_cycle: f64,
    draft_milliseconds: f64,
    verify_milliseconds: f64,
    /// The GPU's own time of the verify cycle; the rest of the verify time is the CPU's.
    verify_gpu_milliseconds: f64,
    /// The part of the verify time before the encoding: the wait for the last commit, then
    /// the inputs written by the CPU (embeddings, PLE rows).
    verify_inputs_milliseconds: f64,
    commit_milliseconds: f64,
}

/// Plain decoding of `streams` streams at once: the cycle time and the GPU time per cycle.
#[derive(Serialize)]
pub struct Point {
    streams: usize,
    half_experts: bool,
    half_dense: bool,
    tokens_per_stream: usize,
    total_tokens_per_second: f64,
    stream_tokens_per_second: f64,
    cycle_milliseconds: f64,
    gpu_milliseconds: f64,
    inputs_milliseconds: f64,
}

impl SpeculativePoint {
    pub fn new(streams: usize, precision: (bool, bool), threshold: f32, tokens: usize, counts: (usize, usize, usize), seconds: f64, times: [f64; 5]) -> Self {
        let (total, verified, cycles) = counts;
        let [drafting, verifying, verifying_gpu, verifying_inputs, keeping] = times;
        let per = |x: f64| x * 1e3 / cycles.max(1) as f64;
        let stream_cycles = (cycles * streams).max(1) as f64;
        Self {
            streams,
            half_experts: precision.0,
            half_dense: precision.1,
            threshold,
            tokens_per_stream: tokens,
            total_tokens_per_second: total as f64 / seconds,
            stream_tokens_per_second: total as f64 / seconds / streams as f64,
            cycles,
            tokens_per_stream_cycle: total as f64 / stream_cycles,
            rows_per_stream_cycle: verified as f64 / stream_cycles,
            draft_milliseconds: per(drafting),
            verify_milliseconds: per(verifying),
            verify_gpu_milliseconds: per(verifying_gpu),
            verify_inputs_milliseconds: per(verifying_inputs),
            commit_milliseconds: per(keeping),
        }
    }

    pub fn cycles(&self) -> usize {
        self.cycles
    }

    pub fn report(&self) -> String {
        format!(
            "{} streams, threshold {}: {:6.1} tok/s in all, {:5.1} per stream; per stream and cycle {:.2} tokens for {:.2} rows; per cycle: draft {:.1} ms, verify {:.1} ms (GPU {:.1}, inputs {:.1}), commit {:.1} ms",
            self.streams,
            self.threshold,
            self.total_tokens_per_second,
            self.stream_tokens_per_second,
            self.tokens_per_stream_cycle,
            self.rows_per_stream_cycle,
            self.draft_milliseconds,
            self.verify_milliseconds,
            self.verify_gpu_milliseconds,
            self.verify_inputs_milliseconds,
            self.commit_milliseconds
        )
    }
}

impl Point {
    pub fn new(streams: usize, precision: (bool, bool), tokens: usize, seconds: f64, total: CycleTime) -> Self {
        let cycles = tokens as f64;
        Self {
            half_experts: precision.0,
            half_dense: precision.1,
            streams,
            tokens_per_stream: tokens,
            total_tokens_per_second: streams as f64 * cycles / seconds,
            stream_tokens_per_second: cycles / seconds,
            cycle_milliseconds: seconds * 1e3 / cycles,
            gpu_milliseconds: total.gpu() * 1e3 / cycles,
            inputs_milliseconds: total.inputs() * 1e3 / cycles,
        }
    }

    pub fn report(&self) -> String {
        let streams = self.streams;
        format!(
            "{streams} streams: {:6.1} tok/s in all, {:5.1} per stream; cycle {:6.2} ms, GPU {:6.2} ms, inputs {:5.2} ms",
            self.total_tokens_per_second, self.stream_tokens_per_second, self.cycle_milliseconds, self.gpu_milliseconds, self.inputs_milliseconds
        )
    }
}
