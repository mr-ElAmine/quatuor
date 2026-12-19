use crate::domain::kernel::label_types::Label;

/// How a dispatch spreads over the GPU: threadgroups, threads per group, and bytes of threadgroup memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Launch {
    groups: [usize; 3],
    threads: [usize; 3],
    /// Bytes of threadgroup memory bound at index 0.
    shared: usize,
}

impl Launch {
    pub fn new(groups: [usize; 3], threads: [usize; 3], shared: usize) -> Self {
        Self { groups, threads, shared }
    }

    /// `groups` threadgroups of `threads` threads, along x, without threadgroup memory.
    pub fn linear(groups: usize, threads: usize) -> Self {
        Self { groups: [groups, 1, 1], threads: [threads, 1, 1], shared: 0 }
    }

    pub fn groups(self) -> [usize; 3] {
        self.groups
    }

    pub fn threads(self) -> [usize; 3] {
        self.threads
    }

    pub fn shared(self) -> usize {
        self.shared
    }
}

/// A buffer of the adapter `B` bound to a kernel argument, at a byte offset.
pub struct Bind<'a, B> {
    buffer: &'a B,
    offset: usize,
}

// By hand: a derive would ask `B: Copy`, and a binding copies only the reference.
impl<B> Clone for Bind<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B> Copy for Bind<'_, B> {}

impl<'a, B> Bind<'a, B> {
    pub fn new(buffer: &'a B, offset: usize) -> Self {
        Self { buffer, offset }
    }

    /// The same buffer, `more` bytes further.
    pub fn at(self, more: usize) -> Self {
        Self { buffer: self.buffer, offset: self.offset + more }
    }

    pub fn buffer(self) -> &'a B {
        self.buffer
    }

    pub fn offset(self) -> usize {
        self.offset
    }
}

impl<'a, B> From<&'a B> for Bind<'a, B> {
    fn from(buffer: &'a B) -> Self {
        Self { buffer, offset: 0 }
    }
}

/// The GPU queue of a command buffer: the side queue runs alongside the main one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuQueue {
    Main,
    Side,
}

/// The Metal library of a kernel: the production kernels, or the lab experiments' kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuLibrary {
    Production,
    Lab,
}

/// How a timed command buffer times its dispatches: the first `capacity` ones, with GPU ticks of `tick` seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuTimer {
    capacity: usize,
    tick: f64,
}

impl GpuTimer {
    pub fn new(capacity: usize, tick: f64) -> Self {
        Self { capacity, tick }
    }

    pub fn capacity(self) -> usize {
        self.capacity
    }

    pub fn tick(self) -> f64 {
        self.tick
    }
}

/// When the GPU ran a command buffer, in seconds of the host clock; for a timed one, the label and duration of
/// each timed dispatch.
#[derive(Debug, PartialEq)]
pub struct GpuTiming {
    start: f64,
    end: f64,
    /// `None` for an untimed command buffer, which times no dispatch.
    dispatches: Option<Vec<(String, f64)>>,
}

impl GpuTiming {
    pub fn new(start: f64, end: f64, dispatches: Option<Vec<(String, f64)>>) -> Self {
        Self { start, end, dispatches }
    }

    pub fn seconds(&self) -> f64 {
        self.end - self.start
    }

    pub fn dispatches(&self) -> Option<&[(String, f64)]> {
        self.dispatches.as_deref()
    }
}

/// Facts about the device that the reports need.
#[derive(Debug, PartialEq, Eq)]
pub struct GpuDevice {
    name: String,
    max_buffer_bytes: u64,
    recommended_working_set_bytes: u64,
    allocated_bytes: u64,
    unified_memory: bool,
}

impl GpuDevice {
    pub fn new(name: String, max_buffer_bytes: u64, recommended_working_set_bytes: u64, allocated_bytes: u64, unified_memory: bool) -> Self {
        Self { name, max_buffer_bytes, recommended_working_set_bytes, allocated_bytes, unified_memory }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn max_buffer_bytes(&self) -> u64 {
        self.max_buffer_bytes
    }

    pub fn recommended_working_set_bytes(&self) -> u64 {
        self.recommended_working_set_bytes
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    pub fn unified_memory(&self) -> bool {
        self.unified_memory
    }
}

/// One dispatch: its label (which names its kernel), the buffers bound to its first arguments, its parameters and its
/// launch.
pub struct GpuStep<'a, B, P> {
    label: Label<'a>,
    binds: &'a [Bind<'a, B>],
    /// Bound by copy after the buffers; a zero-sized type binds nothing.
    params: &'a P,
    launch: Launch,
}

// By hand: a derive would ask `B: Copy` and `P: Copy`, and a step copies only references.
impl<B, P> Clone for GpuStep<'_, B, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B, P> Copy for GpuStep<'_, B, P> {}

impl<'a, B, P> GpuStep<'a, B, P> {
    pub fn new(label: Label<'a>, binds: &'a [Bind<'a, B>], params: &'a P, launch: Launch) -> Self {
        Self { label, binds, params, launch }
    }

    pub fn label(self) -> Label<'a> {
        self.label
    }

    pub fn binds(self) -> &'a [Bind<'a, B>] {
        self.binds
    }

    pub fn params(self) -> &'a P {
        self.params
    }

    pub fn launch(self) -> Launch {
        self.launch
    }
}
