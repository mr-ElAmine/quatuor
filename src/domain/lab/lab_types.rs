use serde::Serialize;

use crate::domain::model::model_types::TensorRef;

/// What the indexer check of `lab indexer` (`TargetModelService::check_indexer`) found: values compared, and how many
/// differ (by more than one bf16 step for `_far`). `lab indexer` prints it with `{:#?}` and journals it: its name, its
/// fields and their order are V1's.
#[derive(Debug, Default, Serialize)]
pub struct IndexerCheck {
    queries: usize,
    query_ulps: usize,
    query_far: usize,
    block_values: usize,
    block_ulps: usize,
    block_far: usize,
    sparse_rows: usize,
    scores: usize,
    /// The largest relative difference of a score.
    score_error: f32,
    /// Sparse rows whose list differs from the top blocks of their scores.
    list_differences: usize,
    attention_values: usize,
    /// The largest relative difference of an attention output (absolute below 1e-3).
    attention_error: f32,
}

impl IndexerCheck {
    /// Counts a query value: the GPU's bf16 bits against the CPU's.
    pub fn query(&mut self, gpu: u16, cpu: u16) {
        self.queries += 1;
        self.query_ulps += usize::from(gpu != cpu);
        self.query_far += usize::from(!Self::near(gpu, cpu));
    }

    /// Counts a value of a block key: the GPU's bf16 bits against the CPU's.
    pub fn block_value(&mut self, gpu: u16, cpu: u16) {
        self.block_values += 1;
        self.block_ulps += usize::from(gpu != cpu);
        self.block_far += usize::from(!Self::near(gpu, cpu));
    }

    /// Counts a row past `IDX_TOP` complete blocks, whose attention is sparse.
    pub fn sparse_row(&mut self) {
        self.sparse_rows += 1;
    }

    /// Counts a block score: the CPU's against the GPU's.
    pub fn score(&mut self, score: f32, gpu: f32) {
        self.scores += 1;
        self.score_error = self.score_error.max((score - gpu).abs() / score.abs().max(1e-6));
    }

    /// Counts a sparse row whose list of blocks `differs` from the top blocks of its scores.
    pub fn list(&mut self, differs: bool) {
        self.list_differences += usize::from(differs);
    }

    /// Counts a value of an attention output: the CPU's against the GPU's.
    pub fn attention(&mut self, expected: f32, gpu: f32) {
        self.attention_values += 1;
        self.attention_error = self.attention_error.max((expected - gpu).abs() / expected.abs().max(1e-3));
    }

    /// The two bf16 values are at most one step apart.
    fn near(a: u16, b: u16) -> bool {
        a.abs_diff(b) <= 1
    }
}

/// The best and the median of repeated timings, in seconds.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Timing {
    best: f64,
    median: f64,
    runs: usize,
}

impl Timing {
    pub fn best(self) -> f64 {
        self.best
    }

    pub fn median(self) -> f64 {
        self.median
    }

    pub fn of(mut samples: Vec<f64>) -> Self {
        samples.sort_by(f64::total_cmp);
        Self { best: samples[0], median: samples[samples.len() / 2], runs: samples.len() }
    }
}

#[derive(Debug, Serialize)]
pub struct BandwidthPoint {
    buffer_bytes: usize,
    bytes_per_thread: usize,
    threads: usize,
    gigabytes_per_second: f64,
    timing: Timing,
}

impl BandwidthPoint {
    pub fn new(buffer_bytes: usize, bytes_per_thread: usize, threads: usize, gigabytes_per_second: f64, timing: Timing) -> Self {
        Self { buffer_bytes, bytes_per_thread, threads, gigabytes_per_second, timing }
    }

    pub fn bytes_per_thread(&self) -> usize {
        self.bytes_per_thread
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn gigabytes_per_second(&self) -> f64 {
        self.gigabytes_per_second
    }

    pub fn timing(&self) -> Timing {
        self.timing
    }
}

#[derive(Debug, Serialize)]
pub struct DispatchCost {
    dispatches: usize,
    gpu_microseconds_each: f64,
    wall_microseconds_each: f64,
    empty_command_wall_microseconds: f64,
}

impl DispatchCost {
    pub fn new(dispatches: usize, gpu_microseconds_each: f64, wall_microseconds_each: f64, empty_command_wall_microseconds: f64) -> Self {
        Self { dispatches, gpu_microseconds_each, wall_microseconds_each, empty_command_wall_microseconds }
    }
}

#[derive(Debug, Serialize)]
pub struct Fluidity {
    seconds: f64,
    interval_milliseconds: f64,
    probes: usize,
    median: f64,
    p90: f64,
    p99: f64,
    max: f64,
    /// Share of the probes that waited longer than one frame at 60 Hz (16.7 ms).
    over_frame_percent: f64,
}

impl Fluidity {
    pub fn new(seconds: f64, interval_milliseconds: f64, probes: usize, median: f64, p90: f64, p99: f64, max: f64, over_frame_percent: f64) -> Self {
        Self { seconds, interval_milliseconds, probes, median, p90, p99, max, over_frame_percent }
    }

    pub fn median(&self) -> f64 {
        self.median
    }

    pub fn p99(&self) -> f64 {
        self.p99
    }

    pub fn max(&self) -> f64 {
        self.max
    }

    pub fn over_frame_percent(&self) -> f64 {
        self.over_frame_percent
    }
}

#[derive(Debug, Serialize)]
pub struct ArithmeticPeak {
    kernel: String,
    threads: usize,
    multiply_adds_per_second: f64,
    timing: Timing,
}

impl ArithmeticPeak {
    pub fn new(kernel: String, threads: usize, multiply_adds_per_second: f64, timing: Timing) -> Self {
        Self { kernel, threads, multiply_adds_per_second, timing }
    }

    pub fn kernel(&self) -> &str {
        &self.kernel
    }

    pub fn multiply_adds_per_second(&self) -> f64 {
        self.multiply_adds_per_second
    }

    pub fn timing(&self) -> Timing {
        self.timing
    }
}

#[derive(Debug, Serialize)]
pub struct ProductPoint {
    tensor: String,
    format: &'static str,
    kernel: String,
    /// Activation rows (dense) or (row, expert) pairs (experts).
    rows: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    simd_groups: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    weight_megabytes: Option<f64>,
    microseconds: f64,
    weight_gigabytes_per_second: f64,
    giga_multiply_adds_per_second: f64,
    relative_error: f64,
    timing: Timing,
}

impl ProductPoint {
    pub fn new(
        tensor: &str,
        info: &TensorRef,
        kernel: String,
        rows: usize,
        simd_groups: Option<usize>,
        timing: Timing,
        macs: f64,
        relative_error: f64,
    ) -> Self {
        let bytes = info.range().len() as f64;
        Self {
            tensor: tensor.to_owned(),
            format: info.format().name(),
            kernel,
            rows,
            simd_groups,
            weight_megabytes: simd_groups.map(|_| bytes / 1e6),
            microseconds: timing.best * 1e6,
            weight_gigabytes_per_second: bytes / timing.best / 1e9,
            giga_multiply_adds_per_second: macs / timing.best / 1e9,
            relative_error,
            timing,
        }
    }

    pub fn expert_bytes(&mut self, bytes: usize) {
        self.weight_megabytes = Some(bytes as f64 / 1e6);
        self.weight_gigabytes_per_second = bytes as f64 / self.timing.best / 1e9;
    }

    pub fn weight_megabytes(&self) -> Option<f64> {
        self.weight_megabytes
    }

    pub fn kernel(&self) -> &str {
        &self.kernel
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn microseconds(&self) -> f64 {
        self.microseconds
    }

    pub fn weight_gigabytes_per_second(&self) -> f64 {
        self.weight_gigabytes_per_second
    }

    pub fn giga_multiply_adds_per_second(&self) -> f64 {
        self.giga_multiply_adds_per_second
    }

    pub fn relative_error(&self) -> f64 {
        self.relative_error
    }
}

#[derive(Debug, Serialize)]
pub struct SnapshotPoint {
    /// The positions of the stream at the snapshot.
    positions: usize,
    /// The bytes of the snapshot with its KV rows.
    bytes: usize,
    snapshot_milliseconds: f64,
    restore_milliseconds: f64,
    /// The logits of the tail, read after a restore in another slot (KV rows copied), are
    /// those of the stream that read on, bit for bit.
    other_slot_exact: bool,
    /// The same after a restore in the stream's own slot, without its KV rows.
    own_slot_exact: bool,
}

impl SnapshotPoint {
    pub fn new(positions: usize, bytes: usize, snapshot_milliseconds: f64, restore_milliseconds: f64, other_slot_exact: bool, own_slot_exact: bool) -> Self {
        Self { positions, bytes, snapshot_milliseconds, restore_milliseconds, other_slot_exact, own_slot_exact }
    }
}
