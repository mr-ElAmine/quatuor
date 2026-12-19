//! A thin layer over Metal: one device, its command queue, the embedded kernel library,
//! shared-memory buffers and command buffers made of compute dispatches.
//!
//! Every buffer uses shared storage: on Apple silicon the CPU and the GPU see the same
//! pages, so nothing is copied between them.

use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;

use anyhow::{Context, Result, anyhow, ensure};
use bytemuck::Pod;
use dispatch2::DispatchData;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCommonCounterSetTimestamp,
    MTLComputeCommandEncoder, MTLComputePassDescriptor, MTLComputePipelineState, MTLCounterSampleBuffer, MTLCounterSampleBufferDescriptor,
    MTLCounterSamplingPoint, MTLCounterSet, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLFence, MTLLibrary, MTLResourceOptions, MTLSize,
    MTLStorageMode,
};

use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::lab_kernel_types::LabKernel;

pub mod recorder;

static KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quatuor.metallib"));
/// The kernels of the lab experiments only, loaded on their first use.
static LAB_KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quatuor-lab.metallib"));

fn describe(error: &NSError) -> String {
    error.localizedDescription().to_string()
}

/// The GPU and everything compiled for it.
pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// A second queue, whose command buffers the GPU runs alongside those of `queue`.
    side: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// The pipelines, by `Kernel::index`, each compiled on its first use.
    pipelines: RefCell<Box<[Option<Pipeline>]>>,
    /// Each production kernel by its Metal name, built once: V1's callers name the kernels by strings.
    kernels: HashMap<String, Kernel>,
    /// The lab library and its pipelines, apart from the production ones.
    lab: RefCell<Option<Retained<ProtocolObject<dyn MTLLibrary>>>>,
    /// The lab pipelines, by `LabKernel::index`.
    lab_pipelines: RefCell<Box<[Option<Pipeline>]>>,
    /// Each lab kernel by its Metal name, built once.
    lab_kernels: HashMap<String, LabKernel>,
    /// The seconds of one tick of the timestamp counters, measured once.
    tick: OnceCell<f64>,
}

/// Facts about the device that the planner and the reports need.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub max_buffer_bytes: u64,
    pub recommended_working_set_bytes: u64,
    pub allocated_bytes: u64,
    pub unified_memory: bool,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("no Metal device")?;
        let queue = device.newCommandQueue().context("cannot create the command queue")?;
        let side = device.newCommandQueue().context("cannot create the side command queue")?;
        let data = DispatchData::from_static_bytes(KERNELS);
        let library = device.newLibraryWithData_error(&data).map_err(|e| anyhow!("cannot load the kernel library: {}", describe(&e)))?;
        Ok(Self {
            device,
            queue,
            side,
            library,
            pipelines: RefCell::new(vec![None; Kernel::COUNT].into_boxed_slice()),
            kernels: (0..Kernel::COUNT).filter_map(Kernel::from_index).map(|kernel| (kernel.to_string(), kernel)).collect(),
            lab: RefCell::new(None),
            lab_pipelines: RefCell::new(vec![None; LabKernel::COUNT].into_boxed_slice()),
            lab_kernels: (0..LabKernel::COUNT).filter_map(LabKernel::from_index).map(|kernel| (kernel.to_string(), kernel)).collect(),
            tick: OnceCell::new(),
        })
    }

    pub fn info(&self) -> DeviceInfo {
        DeviceInfo {
            name: self.device.name().to_string(),
            max_buffer_bytes: self.device.maxBufferLength() as u64,
            recommended_working_set_bytes: self.device.recommendedMaxWorkingSetSize(),
            allocated_bytes: self.device.currentAllocatedSize() as u64,
            unified_memory: self.device.hasUnifiedMemory(),
        }
    }

    /// The compute pipeline of the kernel `name`, compiled once.
    pub fn pipeline(&self, name: &str) -> Result<Pipeline> {
        let index = self.kernels.get(name).with_context(|| format!("no kernel named {name}"))?.index();
        if let Some(found) = &self.pipelines.borrow()[index] {
            return Ok(found.clone());
        }
        let pipeline = self.build_pipeline(&self.library, name)?;
        recorder::with(|recorder| recorder.kernel(&pipeline, name));
        self.pipelines.borrow_mut()[index] = Some(pipeline.clone());
        Ok(pipeline)
    }

    /// The compute pipeline of the lab kernel `name`, from the lab library, compiled once.
    pub fn lab_pipeline(&self, name: &str) -> Result<Pipeline> {
        let index = self.lab_kernels.get(name).with_context(|| format!("no kernel named {name}"))?.index();
        if let Some(found) = &self.lab_pipelines.borrow()[index] {
            return Ok(found.clone());
        }
        let mut lab = self.lab.borrow_mut();
        let library = if let Some(library) = lab.take() {
            library
        } else {
            let data = DispatchData::from_static_bytes(LAB_KERNELS);
            self.device.newLibraryWithData_error(&data).map_err(|e| anyhow!("cannot load the lab kernel library: {}", describe(&e)))?
        };
        let pipeline = self.build_pipeline(&library, name);
        *lab = Some(library);
        let pipeline = pipeline?;
        self.lab_pipelines.borrow_mut()[index] = Some(pipeline.clone());
        Ok(pipeline)
    }

    fn build_pipeline(&self, library: &ProtocolObject<dyn MTLLibrary>, name: &str) -> Result<Pipeline> {
        let function = library.newFunctionWithName(&NSString::from_str(name)).with_context(|| format!("no kernel named {name}"))?;
        let state =
            self.device.newComputePipelineStateWithFunction_error(&function).map_err(|e| anyhow!("cannot build the pipeline of {name}: {}", describe(&e)))?;
        Ok(Pipeline { state })
    }

    /// A zero-filled buffer of `bytes` bytes.
    pub fn buffer(&self, bytes: usize) -> Result<Buffer> {
        let raw = self
            .device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .with_context(|| format!("cannot allocate a GPU buffer of {bytes} bytes"))?;
        Ok(Buffer { raw, bytes })
    }

    /// A buffer that holds a copy of `data`.
    pub fn buffer_from<T: Pod>(&self, data: &[T]) -> Result<Buffer> {
        let mut buffer = self.buffer(size_of_val(data))?;
        buffer.as_mut_slice::<T>().copy_from_slice(data);
        Ok(buffer)
    }

    /// Starts a command buffer. Its dispatches run one after the other, except those that
    /// `Commands::overlap` lets run alongside the previous ones.
    pub fn commands(&self) -> Result<Commands> {
        let commands = Self::start(&self.queue)?;
        recorder::with(|recorder| recorder.begin(recorder::address(&*commands.buffer), "main"));
        Ok(commands)
    }

    /// Starts a command buffer on the side queue: the GPU may run it alongside the command
    /// buffers of `commands`, so it must share no written buffer with those in flight.
    pub fn side_commands(&self) -> Result<Commands> {
        let commands = Self::start(&self.side)?;
        recorder::with(|recorder| recorder.begin(recorder::address(&*commands.buffer), "side"));
        Ok(commands)
    }

    fn start(queue: &ProtocolObject<dyn MTLCommandQueue>) -> Result<Commands> {
        let buffer = queue.commandBuffer().context("cannot create a command buffer")?;
        let encoder = buffer.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent).context("cannot create a compute encoder")?;
        Ok(Commands { buffer, encoder, timer: None, dispatched: false, overlap: false, wait: false, sent: Vec::new() })
    }

    /// Starts a command buffer that times each of its first `capacity` dispatches on the GPU:
    /// each runs in its own compute pass, with a timestamp at its start and its end.
    pub fn timed_commands(&self, capacity: usize) -> Result<Commands> {
        ensure!(self.device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary), "this GPU has no timestamps at pass boundaries");
        let sets = self.device.counterSets().context("this GPU has no counter sets")?;
        // SAFETY: a static string of the Metal framework.
        let wanted = unsafe { MTLCommonCounterSetTimestamp };
        let set = (0..sets.count())
            .map(|i| sets.objectAtIndex(i))
            .find(|set| set.name().to_string() == wanted.to_string())
            .context("this GPU has no timestamp counter set")?;
        let descriptor = MTLCounterSampleBufferDescriptor::new();
        descriptor.setCounterSet(Some(&set));
        descriptor.setStorageMode(MTLStorageMode::Shared);
        // SAFETY: a positive count of samples.
        unsafe { descriptor.setSampleCount(2 * capacity) };
        let samples =
            self.device.newCounterSampleBufferWithDescriptor_error(&descriptor).map_err(|e| anyhow!("cannot create a sample buffer: {}", describe(&e)))?;
        let tick = *self.tick.get_or_init(|| self.measure_tick());
        let fence = self.device.newFence().context("cannot create a fence")?;
        let mut commands = self.commands()?;
        commands.timer = Some(Timer { samples, capacity, labels: Vec::new(), next: None, tick, fence });
        Ok(commands)
    }

    /// The seconds of one GPU timestamp tick: two readings of the GPU clock 50 ms apart,
    /// against the CPU clock.
    fn measure_tick(&self) -> f64 {
        let read = || {
            let (mut cpu, mut gpu) = (0u64, 0u64);
            // SAFETY: both pointers name live locals.
            unsafe { self.device.sampleTimestamps_gpuTimestamp(NonNull::from(&mut cpu), NonNull::from(&mut gpu)) };
            (std::time::Instant::now(), gpu)
        };
        let (begun, first) = read();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let (ended, last) = read();
        ended.duration_since(begun).as_secs_f64() / last.saturating_sub(first).max(1) as f64
    }
}

/// A compiled kernel.
#[derive(Clone)]
pub struct Pipeline {
    state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl Pipeline {
    pub fn max_threads_per_group(&self) -> usize {
        self.state.maxTotalThreadsPerThreadgroup()
    }
}

/// Memory shared by the CPU and the GPU.
pub struct Buffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    bytes: usize,
}

impl Buffer {
    pub fn len_bytes(&self) -> usize {
        self.bytes
    }

    pub fn as_slice<T: Pod>(&self) -> &[T] {
        let count = self.bytes / size_of::<T>();
        // SAFETY: the buffer owns at least `bytes` bytes of shared memory, page-aligned, valid for any Pod type.
        unsafe { std::slice::from_raw_parts(self.raw.contents().as_ptr().cast::<T>(), count) }
    }

    /// The contents, writable. No command that uses the buffer may be in flight.
    pub fn as_mut_slice<T: Pod>(&mut self) -> &mut [T] {
        let count = self.bytes / size_of::<T>();
        // SAFETY: as in `as_slice`; `&mut self` makes this the only CPU view.
        unsafe { std::slice::from_raw_parts_mut(self.raw.contents().as_ptr().cast::<T>(), count) }
    }
}

/// A buffer bound to a kernel argument, with a byte offset.
#[derive(Clone, Copy)]
pub struct Bind<'a> {
    pub buffer: &'a Buffer,
    pub offset: usize,
}

impl<'a> From<&'a Buffer> for Bind<'a> {
    fn from(buffer: &'a Buffer) -> Self {
        Self { buffer, offset: 0 }
    }
}

impl<'a> From<&'a mut Buffer> for Bind<'a> {
    fn from(buffer: &'a mut Buffer) -> Self {
        Self { buffer, offset: 0 }
    }
}

impl<'a> Bind<'a> {
    /// The same buffer, `more` bytes further.
    pub fn at(self, more: usize) -> Bind<'a> {
        Bind { buffer: self.buffer, offset: self.offset + more }
    }
}

impl Buffer {
    /// This buffer bound at a byte offset.
    pub fn at(&self, offset: usize) -> Bind<'_> {
        Bind { buffer: self, offset }
    }
}

/// How a dispatch spreads over the GPU.
#[derive(Debug, Clone, Copy)]
pub struct Launch {
    pub groups: [usize; 3],
    pub threads: [usize; 3],
    /// Bytes of threadgroup memory bound at index 0.
    pub shared: usize,
}

impl Launch {
    /// `groups` threadgroups of `threads` threads, along x, without threadgroup memory.
    pub fn linear(groups: usize, threads: usize) -> Self {
        Self { groups: [groups, 1, 1], threads: [threads, 1, 1], shared: 0 }
    }
}

/// A command buffer being encoded: a sequence of compute dispatches.
pub struct Commands {
    buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    timer: Option<Timer>,
    /// Whether a dispatch was encoded: the next one waits for it unless `overlap` is set.
    dispatched: bool,
    overlap: bool,
    /// A left-out dispatch would have waited: the next one waits in its place.
    wait: bool,
    /// The command buffers already sent by `send`, in order.
    sent: Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
}

/// The timestamps of a timed command buffer: two per dispatch, and its label.
struct Timer {
    samples: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    capacity: usize,
    labels: Vec<String>,
    next: Option<String>,
    tick: f64,
    /// Orders the timed passes: Metal may otherwise run two passes side by side, and each
    /// would then be charged part of the other's time.
    fence: Retained<ProtocolObject<dyn MTLFence>>,
}

impl Commands {
    /// Lets the next dispatch run alongside the dispatches since the last wait: it must read
    /// nothing they write and write nothing they read or write.
    pub fn overlap(&mut self) {
        self.overlap = true;
    }

    /// Leaves out the next dispatch: the one after it waits as the left-out one would have.
    pub fn skip(&mut self) {
        self.wait |= !self.overlap;
        self.overlap = false;
    }

    /// Names the next dispatch in the timings of a timed command buffer.
    pub fn label(&mut self, label: &str) {
        if let Some(timer) = &mut self.timer {
            timer.next = Some(label.to_owned());
        }
    }

    /// In a timed command buffer, closes the current pass and opens one whose start and end
    /// are sampled for the next dispatch.
    fn next_pass(&mut self) {
        let Some(timer) = &mut self.timer else { return };
        let index = timer.labels.len();
        if index >= timer.capacity {
            // The samples are all used: the rest of the dispatches share one untimed pass.
            if index == timer.capacity {
                self.encoder.endEncoding();
                self.encoder = self.buffer.computeCommandEncoder().expect("Metal creates a compute encoder");
                timer.labels.push(String::new());
            }
            return;
        }
        let descriptor = MTLComputePassDescriptor::computePassDescriptor();
        // SAFETY: attachment 0 exists in every pass descriptor; the sample indices are below
        // the buffer's count.
        unsafe {
            let attachment = descriptor.sampleBufferAttachments().objectAtIndexedSubscript(0);
            attachment.setSampleBuffer(Some(&timer.samples));
            attachment.setStartOfEncoderSampleIndex(2 * index);
            attachment.setEndOfEncoderSampleIndex(2 * index + 1);
        }
        // Metal encodes one pass at a time: the current one ends before the next begins, and
        // the next one waits for its end on the GPU.
        self.encoder.updateFence(&timer.fence);
        self.encoder.endEncoding();
        self.encoder = self.buffer.computeCommandEncoderWithDescriptor(&descriptor).expect("Metal creates a timed compute encoder");
        self.encoder.waitForFence(&timer.fence);
        timer.labels.push(timer.next.take().unwrap_or_default());
    }

    /// Encodes one dispatch. Buffers bind to indices `0..buffers.len()`; `params`, when given,
    /// binds by copy to the next index.
    pub fn dispatch<P: Pod>(&mut self, pipeline: &Pipeline, buffers: &[Bind<'_>], params: Option<&P>, launch: Launch) {
        self.next_pass();
        let barrier = self.dispatched && (self.wait || !self.overlap);
        if barrier {
            // The dispatches before this one finish, and their writes are visible to it.
            self.encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        recorder::with(|recorder| recorder.dispatch(pipeline, buffers, params.map_or(&[], bytemuck::bytes_of), barrier, launch));
        self.dispatched = true;
        self.overlap = false;
        self.wait = false;
        self.encoder.setComputePipelineState(&pipeline.state);
        for (index, bind) in buffers.iter().enumerate() {
            // SAFETY: the index is a buffer argument of the kernel; the offset is inside the buffer.
            unsafe { self.encoder.setBuffer_offset_atIndex(Some(&bind.buffer.raw), bind.offset, index) };
        }
        if let Some(params) = params {
            let pointer = NonNull::from(params).cast::<c_void>();
            // SAFETY: `params` is plain data of `size_of::<P>()` bytes, copied by Metal during the call.
            unsafe { self.encoder.setBytes_length_atIndex(pointer, size_of::<P>(), buffers.len()) };
        }
        if launch.shared > 0 {
            // SAFETY: index 0 is the threadgroup argument of the kernels that ask for memory.
            unsafe { self.encoder.setThreadgroupMemoryLength_atIndex(launch.shared.next_multiple_of(16), 0) };
        }
        let [gx, gy, gz] = launch.groups;
        let [tx, ty, tz] = launch.threads;
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: gx, height: gy, depth: gz }, MTLSize { width: tx, height: ty, depth: tz });
    }

    /// Sends the commands to the GPU.
    pub fn commit(self) -> Pending {
        self.encoder.endEncoding();
        self.buffer.commit();
        recorder::with(|recorder| recorder.event("commit", recorder::address(&*self.buffer)));
        Pending { sent: self.sent, buffer: self.buffer, timer: self.timer }
    }

    /// Sends the dispatches encoded so far to the GPU, which runs them while the next ones
    /// are encoded; the queue keeps their order. A timed command buffer is never split.
    pub fn send(&mut self) -> Result<()> {
        if self.timer.is_some() {
            return Ok(());
        }
        let queue = self.buffer.commandQueue();
        let buffer = queue.commandBuffer().context("cannot create a command buffer")?;
        let encoder = buffer.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent).context("cannot create a compute encoder")?;
        self.encoder.endEncoding();
        self.buffer.commit();
        self.sent.push(std::mem::replace(&mut self.buffer, buffer));
        self.encoder = encoder;
        recorder::with(|recorder| {
            let sent = self.sent.last().map_or(0, |sent| recorder::address(&**sent));
            recorder.send(sent, recorder::address(&*self.buffer));
        });
        // A new command buffer starts after the previous one ends: no wait is needed.
        self.dispatched = false;
        self.wait = false;
        Ok(())
    }
}

/// Commands the GPU is executing.
pub struct Pending {
    /// The command buffers that `send` committed before this one: the GPU time starts with
    /// the first.
    sent: Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    timer: Option<Timer>,
}

/// When the GPU ran a command buffer, in seconds of the host clock; for a timed one, the
/// label and duration of each timed dispatch.
#[derive(Debug, Clone)]
pub struct GpuTiming {
    pub start: f64,
    pub end: f64,
    pub dispatches: Vec<(String, f64)>,
}

impl GpuTiming {
    pub fn seconds(&self) -> f64 {
        self.end - self.start
    }
}

impl Pending {
    /// Blocks until the GPU finishes.
    pub fn wait(self) -> Result<GpuTiming> {
        recorder::with(|recorder| recorder.wait(recorder::address(&*self.buffer))).transpose()?;
        self.buffer.waitUntilCompleted();
        for buffer in self.sent.iter().chain([&self.buffer]) {
            if buffer.status() == MTLCommandBufferStatus::Error {
                let reason = buffer.error().map(|e| describe(&e)).unwrap_or_else(|| "unknown".to_owned());
                return Err(anyhow!("the GPU rejected a command buffer: {reason}"));
            }
        }
        let start = self.sent.first().unwrap_or(&self.buffer).GPUStartTime();
        let end = self.buffer.GPUEndTime();
        let dispatches = match self.timer {
            Some(timer) => timer.durations()?,
            None => Vec::new(),
        };
        Ok(GpuTiming { start, end, dispatches })
    }
}

impl Timer {
    /// The duration of each timed dispatch, in seconds.
    fn durations(self) -> Result<Vec<(String, f64)>> {
        let count = self.labels.len().min(self.capacity);
        if count == 0 {
            return Ok(Vec::new());
        }
        // SAFETY: the range lies within the buffer's samples, all written by the finished
        // command buffer.
        let data = unsafe { self.samples.resolveCounterRange(objc2_foundation::NSRange::new(0, 2 * count)) }.context("cannot read the timestamps")?;
        let bytes = data.to_vec();
        let ticks: &[u64] = bytemuck::try_cast_slice(&bytes).map_err(|e| anyhow!("timestamps: {e}"))?;
        ensure!(ticks.len() == 2 * count, "{} timestamps for {count} dispatches", ticks.len());
        let tick = self.tick;
        Ok(self.labels.into_iter().take(count).enumerate().map(|(i, label)| (label, ticks[2 * i + 1].saturating_sub(ticks[2 * i]) as f64 * tick)).collect())
    }
}
