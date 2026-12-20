use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::Mutex;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::{Bind, GpuDevice, GpuLibrary, GpuQueue, GpuTimer, GpuTiming, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;

/// One call that the GPU port received, in order. Buffers and command buffers are numbered from 0 as they are made.
#[derive(Debug, Clone, PartialEq)]
pub enum GpuCall {
    Buffer(usize),
    Pipeline(GpuLibrary, String),
    MaxThreads(usize),
    Open(GpuQueue, Option<GpuTimer>),
    Barrier(u64),
    NextPass(u64, String),
    /// The command buffer, the pipeline, each binding as (buffer, offset), the parameter bytes and the launch.
    Dispatch(u64, usize, Vec<(u64, usize)>, Vec<u8>, Launch),
    Split(u64),
    Submit(u64),
    Wait(u64),
    SampleTimestamps,
    Device,
}

/// The calls of a `GpuInfrastructureMock`, kept by the test that reads them.
pub type GpuCalls = Arc<Mutex<Vec<GpuCall>>>;

/// A GPU port that records every call and does no GPU work: buffers are zeroed host memory.
pub struct GpuInfrastructureMock {
    calls: GpuCalls,
    max_threads: u32,
    /// The thread limit of the kernels it names, by name; the other kernels get `max_threads`.
    limits: BTreeMap<String, u32>,
    buffers: Cell<u64>,
    /// The identity of every buffer, when set.
    reused: Option<u64>,
    /// The thread limit of each pipeline made so far, by number.
    pipelines: Vec<u32>,
    commands: Cell<u64>,
}

/// A buffer of the mock: zeroed words, so that any `Pod` view is aligned, and the bytes asked for.
pub struct GpuBufferMock {
    identity: u64,
    words: Vec<u64>,
    bytes: usize,
}

/// A command buffer of the mock: its number, whether it is timed, and the labels of its timed passes.
pub struct GpuCommandsMock {
    number: u64,
    timed: bool,
    labels: Vec<String>,
}

/// The GPU time the mock gives each timed pass: a power of two, so that sums are exact.
pub const PASS_SECONDS: f64 = 0.25;

impl GpuInfrastructureMock {
    /// A mock whose pipelines allow `max_threads` threads per group.
    pub fn new(calls: GpuCalls, max_threads: u32) -> Self {
        Self { calls, max_threads, limits: BTreeMap::new(), buffers: Cell::new(0), reused: None, pipelines: Vec::new(), commands: Cell::new(0) }
    }

    /// Gives the pipeline of each kernel that `limits` names its thread limit there, as a device gives each pipeline
    /// its own (`gpu_service_fixture::m2_pro_limits`).
    pub fn limited(self, limits: BTreeMap<String, u32>) -> Self {
        Self { limits, ..self }
    }

    /// Gives every buffer the identity `identity`, as Metal gives the address of a freed buffer to the next one.
    pub fn reusing(self, identity: u64) -> Self {
        Self { reused: Some(identity), ..self }
    }

    fn record(&self, call: GpuCall) {
        self.calls.lock().unwrap().push(call);
    }
}

impl GpuInfrastructureInterface for GpuInfrastructureMock {
    type Buffer = GpuBufferMock;
    type Pipeline = usize;
    type Commands = GpuCommandsMock;
    type Pending = GpuCommandsMock;

    fn buffer(&self, bytes: usize) -> Result<GpuBufferMock, AppError> {
        self.record(GpuCall::Buffer(bytes));
        let identity = self.reused.unwrap_or_else(|| self.buffers.get());
        self.buffers.set(self.buffers.get() + 1);
        Ok(GpuBufferMock { identity, words: vec![0; bytes.div_ceil(8)], bytes })
    }

    fn buffer_length(&self, buffer: &GpuBufferMock) -> usize {
        buffer.bytes
    }

    fn buffer_identity(&self, buffer: &GpuBufferMock) -> u64 {
        buffer.identity
    }

    fn host<'b>(&self, buffer: &'b GpuBufferMock) -> &'b [u8] {
        &bytemuck::cast_slice(&buffer.words)[..buffer.bytes]
    }

    fn host_mut<'b>(&self, buffer: &'b mut GpuBufferMock) -> &'b mut [u8] {
        &mut bytemuck::cast_slice_mut(&mut buffer.words)[..buffer.bytes]
    }

    fn pipeline(&mut self, library: GpuLibrary, name: &str) -> Result<usize, AppError> {
        self.record(GpuCall::Pipeline(library, name.to_owned()));
        self.pipelines.push(self.limits.get(name).copied().unwrap_or(self.max_threads));
        Ok(self.pipelines.len() - 1)
    }

    fn max_threads(&self, pipeline: &usize) -> u32 {
        self.record(GpuCall::MaxThreads(*pipeline));
        self.pipelines[*pipeline]
    }

    fn open(&self, queue: GpuQueue, timer: Option<GpuTimer>) -> Result<GpuCommandsMock, AppError> {
        self.record(GpuCall::Open(queue, timer));
        let number = self.commands.get();
        self.commands.set(number + 1);
        Ok(GpuCommandsMock { number, timed: timer.is_some(), labels: Vec::new() })
    }

    fn barrier(&self, commands: &mut GpuCommandsMock) {
        self.record(GpuCall::Barrier(commands.number));
    }

    fn next_pass(&self, commands: &mut GpuCommandsMock, label: &str) -> Result<(), AppError> {
        if commands.timed {
            self.record(GpuCall::NextPass(commands.number, label.to_owned()));
            commands.labels.push(label.to_owned());
        }
        Ok(())
    }

    fn dispatch(&self, commands: &mut GpuCommandsMock, pipeline: &usize, binds: &[Bind<'_, GpuBufferMock>], params: &[u8], launch: Launch) {
        let binds = binds.iter().map(|bind| (bind.buffer().identity, bind.offset())).collect();
        self.record(GpuCall::Dispatch(commands.number, *pipeline, binds, params.to_vec(), launch));
    }

    fn split(&self, commands: &mut GpuCommandsMock) -> Result<(), AppError> {
        if !commands.timed {
            self.record(GpuCall::Split(commands.number));
        }
        Ok(())
    }

    fn submit(&self, commands: GpuCommandsMock) -> GpuCommandsMock {
        self.record(GpuCall::Submit(commands.number));
        commands
    }

    fn wait(&self, pending: GpuCommandsMock) -> Result<GpuTiming, AppError> {
        self.record(GpuCall::Wait(pending.number));
        let dispatches = pending.labels.into_iter().map(|label| (label, PASS_SECONDS)).collect();
        Ok(GpuTiming::new(0.0, 0.0, pending.timed.then_some(dispatches)))
    }

    fn sample_timestamps(&self) -> (u64, u64) {
        self.record(GpuCall::SampleTimestamps);
        (0, 0)
    }

    fn device(&self) -> GpuDevice {
        self.record(GpuCall::Device);
        GpuDevice::new("mock".to_owned(), 0, 0, 0, true)
    }
}
