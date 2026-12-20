use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::Arc;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::GpuTimer;
use crate::domain::gpu::gpu_types::GpuTiming;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::kernel::label_types::Label;

/// `--profile`: each dispatch of the main queue runs in its own timed pass, and its GPU time adds to its label.
pub struct GpuProfileService {
    clock: Arc<dyn ClockServiceInterface>,
    /// The most dispatches a timed command buffer times.
    capacity: usize,
    /// The seconds of one GPU timestamp tick, measured at the first timed command buffer.
    tick: Option<f64>,
    /// Reused: the label of each timed dispatch is rendered here.
    label: String,
    /// The GPU time per label: count and seconds.
    totals: BTreeMap<String, (usize, f64)>,
}

impl GpuProfileService {
    pub fn new(clock: Arc<dyn ClockServiceInterface>, capacity: usize) -> Self {
        Self { clock, capacity, tick: None, label: String::new(), totals: BTreeMap::new() }
    }

    /// The timer of a timed command buffer.
    pub fn timer<A: GpuInfrastructureInterface>(&mut self, adapter: &A) -> GpuTimer {
        let tick = if let Some(tick) = self.tick {
            tick
        } else {
            let tick = self.measure_tick(adapter);
            self.tick = Some(tick);
            tick
        };
        GpuTimer::new(self.capacity, tick)
    }

    /// The seconds of one GPU timestamp tick: two readings of the GPU clock 50 ms apart, against the host clock (V1's
    /// `measure_tick`).
    fn measure_tick<A: GpuInfrastructureInterface>(&self, adapter: &A) -> f64 {
        let (_, first) = adapter.sample_timestamps();
        let begun = self.clock.now();
        self.clock.sleep(0.05);
        let (_, last) = adapter.sample_timestamps();
        self.clock.seconds_since(begun) / last.saturating_sub(first).max(1) as f64
    }

    /// Opens the timed pass of the next dispatch, named by its label.
    pub fn next_pass<A: GpuInfrastructureInterface>(&mut self, adapter: &A, commands: &mut A::Commands, label: Label<'_>) -> Result<(), AppError> {
        self.label.clear();
        // Writing into a `String` cannot fail; an empty name would only file the time under "".
        if write!(self.label, "{label}").is_err() {
            self.label.clear();
        }
        adapter.next_pass(commands, &self.label)
    }

    /// Adds the timed dispatches of a finished command buffer to their labels.
    pub fn add(&mut self, timing: &GpuTiming) {
        for (label, seconds) in timing.dispatches().unwrap_or_default() {
            let entry = self.totals.entry(label.clone()).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += seconds;
        }
    }

    /// The GPU time per label: count and seconds.
    pub fn totals(self) -> ProfileTotals {
        self.totals
    }
}

pub type ProfileTotals = BTreeMap<String, (usize, f64)>;
