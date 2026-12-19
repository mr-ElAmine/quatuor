use crate::domain::gpu::gpu_types::GpuTimer;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;

/// A built pipeline and its thread limit, read once.
pub struct PipelineEntry<P> {
    pipeline: P,
    max_threads: u32,
}

impl<P> PipelineEntry<P> {
    pub(super) fn new(pipeline: P, max_threads: u32) -> Self {
        Self { pipeline, max_threads }
    }

    pub(super) fn pipeline(&self) -> &P {
        &self.pipeline
    }

    pub(super) fn max_threads(&self) -> u32 {
        self.max_threads
    }
}

/// A command buffer being encoded, with V1's dispatch flags (`src/gpu/mod.rs:276-284`).
pub struct GpuCommands<A: GpuInfrastructureInterface> {
    raw: A::Commands,
    /// Whether a dispatch was encoded: the next one waits for it unless `overlap` is set.
    dispatched: bool,
    overlap: bool,
    /// A left-out dispatch would have waited: the next one waits in its place.
    wait: bool,
    /// When set, each dispatch runs in its own timed pass, and the command buffer is never split.
    timer: Option<GpuTimer>,
    /// The number of the command buffer in the recording.
    cb: u64,
}

impl<A: GpuInfrastructureInterface> GpuCommands<A> {
    pub(super) fn new(raw: A::Commands, timer: Option<GpuTimer>, cb: u64) -> Self {
        Self { raw, dispatched: false, overlap: false, wait: false, timer, cb }
    }

    /// Lets the next dispatch run alongside the dispatches since the last wait: it must read nothing they write and
    /// write nothing they read or write.
    pub fn overlap(&mut self) {
        self.overlap = true;
    }

    /// Leaves out the next dispatch: the one after it waits as the left-out one would have.
    pub fn skip(&mut self) {
        self.wait |= !self.overlap;
        self.overlap = false;
    }

    pub(super) fn raw(&mut self) -> &mut A::Commands {
        &mut self.raw
    }

    pub(super) fn timed(&self) -> bool {
        self.timer.is_some()
    }

    pub(super) fn cb(&self) -> u64 {
        self.cb
    }

    /// Notes one more dispatch, and whether it must wait for the previous ones (V1's barrier rule).
    pub(super) fn next_dispatch(&mut self) -> bool {
        let barrier = self.dispatched && (self.wait || !self.overlap);
        self.dispatched = true;
        self.overlap = false;
        self.wait = false;
        barrier
    }

    /// A split: the next command buffer starts after the sent one ends, so no wait is needed.
    pub(super) fn sent(&mut self) {
        self.dispatched = false;
        self.wait = false;
    }

    pub(super) fn into_parts(self) -> (A::Commands, u64) {
        (self.raw, self.cb)
    }
}

/// Commands the GPU is executing: `settle` waits for them.
pub struct GpuPending<A: GpuInfrastructureInterface> {
    raw: A::Pending,
    cb: u64,
}

impl<A: GpuInfrastructureInterface> GpuPending<A> {
    pub(super) fn new(raw: A::Pending, cb: u64) -> Self {
        Self { raw, cb }
    }

    pub(super) fn into_parts(self) -> (A::Pending, u64) {
        (self.raw, self.cb)
    }
}

/// The proof that the commands before it are done: only `finish` and `settle` make one, and the host views ask for it.
pub struct GpuSettled(());

impl GpuSettled {
    pub(super) fn new() -> Self {
        Self(())
    }
}
