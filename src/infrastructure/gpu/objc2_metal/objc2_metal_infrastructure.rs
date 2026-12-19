use std::ffi::c_void;
use std::ptr::NonNull;

use arrayvec::ArrayVec;
use dispatch2::DispatchData;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLLibrary, MTLResourceOptions, MTLSize,
};

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::{Bind, GpuDevice, GpuLibrary, GpuQueue, GpuTimer, GpuTiming, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::infrastructure::gpu::gpu_error_code::{
    GPU_BUFFER_FAILED, GPU_COMMANDS_FAILED, GPU_DEVICE_MISSING, GPU_EXECUTION_FAILED, GPU_KERNEL_MISSING, GPU_LIBRARY_FAILED, GPU_PIPELINE_FAILED,
};
use crate::infrastructure::gpu::objc2_metal::objc2_metal_timer_infrastructure::Objc2MetalTimer;

pub(super) static KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quatuor.metallib"));
/// The kernels of the lab experiments only, loaded on their first use.
pub(super) static LAB_KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quatuor-lab.metallib"));

/// The most command buffers a command buffer sends before its commit: the cycle sends 4.
const SENT: usize = 8;

/// A Metal command buffer.
type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// A Metal compute encoder.
type Encoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

/// The Metal GPU through objc2-metal: one device, a main and a side queue, the embedded kernel libraries.
///
/// Every buffer uses shared storage: on Apple silicon the CPU and the GPU see the same pages.
pub struct Objc2MetalInfrastructure {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    side: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    lab: Option<Retained<ProtocolObject<dyn MTLLibrary>>>,
}

/// Memory shared by the CPU and the GPU, and the bytes asked for.
pub struct Objc2MetalBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    bytes: usize,
}

/// A command buffer being encoded, and the command buffers it already sent.
pub struct Objc2MetalCommands {
    buffer: CommandBuffer,
    encoder: Encoder,
    timer: Option<Objc2MetalTimer>,
    sent: ArrayVec<CommandBuffer, SENT>,
}

/// Command buffers the GPU is running: the GPU time starts with the first sent one.
pub struct Objc2MetalPending {
    sent: ArrayVec<CommandBuffer, SENT>,
    buffer: CommandBuffer,
    timer: Option<Objc2MetalTimer>,
}

impl Objc2MetalInfrastructure {
    /// The system's default device, its two queues and the production kernel library.
    pub fn new() -> Result<Self, AppError> {
        let device = MTLCreateSystemDefaultDevice().or_fail(GPU_DEVICE_MISSING, || "no Metal device".to_owned())?;
        let queue = device.newCommandQueue().or_fail(GPU_COMMANDS_FAILED, || "cannot create the command queue".to_owned())?;
        let side = device.newCommandQueue().or_fail(GPU_COMMANDS_FAILED, || "cannot create the side command queue".to_owned())?;
        let library = Self::library(&device, KERNELS, "the kernel library")?;
        Ok(Self { device, queue, side, library, lab: None })
    }

    fn library(device: &ProtocolObject<dyn MTLDevice>, bytes: &'static [u8], what: &str) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, AppError> {
        let data = DispatchData::from_static_bytes(bytes);
        match device.newLibraryWithData_error(&data) {
            Ok(library) => Ok(library),
            Err(error) => Err(AppError::new(GPU_LIBRARY_FAILED, format!("cannot load {what}: {}", error.localizedDescription()))),
        }
    }

    /// A command buffer of `queue` and its compute encoder, whose dispatches may run side by side.
    fn start(queue: &ProtocolObject<dyn MTLCommandQueue>) -> Result<(CommandBuffer, Encoder), AppError> {
        let buffer = queue.commandBuffer().or_fail(GPU_COMMANDS_FAILED, || "cannot create a command buffer".to_owned())?;
        let encoder = buffer
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .or_fail(GPU_COMMANDS_FAILED, || "cannot create a compute encoder".to_owned())?;
        Ok((buffer, encoder))
    }
}

impl GpuInfrastructureInterface for Objc2MetalInfrastructure {
    type Buffer = Objc2MetalBuffer;
    type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
    type Commands = Objc2MetalCommands;
    type Pending = Objc2MetalPending;

    fn buffer(&self, bytes: usize) -> Result<Objc2MetalBuffer, AppError> {
        let raw = self
            .device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .or_fail(GPU_BUFFER_FAILED, || format!("cannot allocate a GPU buffer of {bytes} bytes"))?;
        Ok(Objc2MetalBuffer { raw, bytes })
    }

    fn buffer_length(&self, buffer: &Objc2MetalBuffer) -> usize {
        buffer.bytes
    }

    fn buffer_identity(&self, buffer: &Objc2MetalBuffer) -> u64 {
        Retained::as_ptr(&buffer.raw).addr() as u64
    }

    fn host<'b>(&self, buffer: &'b Objc2MetalBuffer) -> &'b [u8] {
        let start = buffer.raw.contents().cast::<u8>().as_ptr();
        // SAFETY: the buffer owns at least `bytes` bytes of shared memory, page-aligned, alive while it is borrowed.
        unsafe { std::slice::from_raw_parts(start, buffer.bytes) }
    }

    fn host_mut<'b>(&self, buffer: &'b mut Objc2MetalBuffer) -> &'b mut [u8] {
        let start = buffer.raw.contents().cast::<u8>().as_ptr();
        // SAFETY: as in `host`; `&mut` makes this the only CPU view.
        unsafe { std::slice::from_raw_parts_mut(start, buffer.bytes) }
    }

    fn pipeline(&mut self, library: GpuLibrary, name: &str) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, AppError> {
        let library = match library {
            GpuLibrary::Production => &self.library,
            GpuLibrary::Lab => {
                let lab = match self.lab.take() {
                    Some(lab) => lab,
                    None => Self::library(&self.device, LAB_KERNELS, "the lab kernel library")?,
                };
                self.lab.insert(lab)
            }
        };
        let function = library.newFunctionWithName(&NSString::from_str(name)).or_fail(GPU_KERNEL_MISSING, || format!("no kernel named {name}"))?;
        match self.device.newComputePipelineStateWithFunction_error(&function) {
            Ok(state) => Ok(state),
            Err(error) => Err(AppError::new(GPU_PIPELINE_FAILED, format!("cannot build the pipeline of {name}: {}", error.localizedDescription()))),
        }
    }

    fn max_threads(&self, pipeline: &Retained<ProtocolObject<dyn MTLComputePipelineState>>) -> u32 {
        pipeline.maxTotalThreadsPerThreadgroup() as u32
    }

    fn open(&self, queue: GpuQueue, timer: Option<GpuTimer>) -> Result<Objc2MetalCommands, AppError> {
        let timer = match timer {
            Some(timer) => Some(Objc2MetalTimer::new(&self.device, timer)?),
            None => None,
        };
        let queue = match queue {
            GpuQueue::Main => &self.queue,
            GpuQueue::Side => &self.side,
        };
        let (buffer, encoder) = Self::start(queue)?;
        Ok(Objc2MetalCommands { buffer, encoder, timer, sent: ArrayVec::new() })
    }

    fn barrier(&self, commands: &mut Objc2MetalCommands) {
        // The dispatches before the next one finish, and their writes are visible to it.
        commands.encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    fn next_pass(&self, commands: &mut Objc2MetalCommands, label: &str) -> Result<(), AppError> {
        match &mut commands.timer {
            Some(timer) => timer.next_pass(&commands.buffer, &mut commands.encoder, label),
            None => Ok(()),
        }
    }

    fn dispatch(
        &self,
        commands: &mut Objc2MetalCommands,
        pipeline: &Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        binds: &[Bind<'_, Objc2MetalBuffer>],
        params: &[u8],
        launch: Launch,
    ) {
        let encoder = &commands.encoder;
        encoder.setComputePipelineState(pipeline);
        for (index, bind) in binds.iter().enumerate() {
            // SAFETY: the index is a buffer argument of the kernel; the offset is inside the buffer.
            unsafe { encoder.setBuffer_offset_atIndex(Some(&bind.buffer().raw), bind.offset(), index) };
        }
        if !params.is_empty() {
            let pointer = NonNull::from(params).cast::<c_void>();
            // SAFETY: `params` holds `params.len()` bytes, copied by Metal during the call.
            unsafe { encoder.setBytes_length_atIndex(pointer, params.len(), binds.len()) };
        }
        if launch.shared() > 0 {
            // SAFETY: index 0 is the threadgroup argument of the kernels that ask for memory.
            unsafe { encoder.setThreadgroupMemoryLength_atIndex(launch.shared().next_multiple_of(16), 0) };
        }
        let [gx, gy, gz] = launch.groups();
        let [tx, ty, tz] = launch.threads();
        encoder.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: gx, height: gy, depth: gz }, MTLSize { width: tx, height: ty, depth: tz });
    }

    fn split(&self, commands: &mut Objc2MetalCommands) -> Result<(), AppError> {
        if commands.timer.is_some() {
            return Ok(());
        }
        if commands.sent.is_full() {
            return Err(AppError::new(GPU_COMMANDS_FAILED, format!("a command buffer is sent at most {SENT} times before its commit")));
        }
        let queue = commands.buffer.commandQueue();
        let (buffer, encoder) = Self::start(&queue)?;
        commands.encoder.endEncoding();
        commands.buffer.commit();
        // The queue keeps the order: the new command buffer starts after the sent one ends.
        commands.sent.push(std::mem::replace(&mut commands.buffer, buffer));
        commands.encoder = encoder;
        Ok(())
    }

    fn submit(&self, commands: Objc2MetalCommands) -> Objc2MetalPending {
        commands.encoder.endEncoding();
        commands.buffer.commit();
        Objc2MetalPending { sent: commands.sent, buffer: commands.buffer, timer: commands.timer }
    }

    fn wait(&self, pending: Objc2MetalPending) -> Result<GpuTiming, AppError> {
        pending.buffer.waitUntilCompleted();
        for buffer in pending.sent.iter().chain([&pending.buffer]) {
            if buffer.status() == MTLCommandBufferStatus::Error {
                return Err(AppError::new(
                    GPU_EXECUTION_FAILED,
                    match buffer.error() {
                        Some(error) => format!("the GPU rejected a command buffer: {}", error.localizedDescription()),
                        None => "the GPU rejected a command buffer: unknown".to_owned(),
                    },
                ));
            }
        }
        let start = pending.sent.first().unwrap_or(&pending.buffer).GPUStartTime();
        let end = pending.buffer.GPUEndTime();
        let dispatches = match pending.timer {
            Some(timer) => Some(timer.durations()?),
            None => None,
        };
        Ok(GpuTiming::new(start, end, dispatches))
    }

    fn sample_timestamps(&self) -> (u64, u64) {
        let (mut cpu, mut gpu) = (0u64, 0u64);
        // SAFETY: both pointers name live locals.
        unsafe { self.device.sampleTimestamps_gpuTimestamp(NonNull::from(&mut cpu), NonNull::from(&mut gpu)) };
        (cpu, gpu)
    }

    fn device(&self) -> GpuDevice {
        Self::facts(&self.device)
    }
}
