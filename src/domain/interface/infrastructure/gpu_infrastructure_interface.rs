use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::gpu::gpu_types::GpuDevice;
use crate::domain::gpu::gpu_types::GpuLibrary;
use crate::domain::gpu::gpu_types::GpuQueue;
use crate::domain::gpu::gpu_types::GpuTimer;
use crate::domain::gpu::gpu_types::GpuTiming;
use crate::domain::gpu::gpu_types::Launch;

/// The GPU: shared-storage buffers, compute pipelines and command buffers of compute dispatches.
///
/// Static on purpose: its consumer is generic over the adapter, so a dispatch pays no vtable.
pub trait GpuInfrastructureInterface {
    /// A buffer that the CPU and the GPU share.
    type Buffer;
    /// A compiled kernel.
    type Pipeline;
    /// A command buffer being encoded, with its encoder, and its timer in timed mode.
    type Commands;
    /// A committed command buffer, not yet waited for.
    type Pending;

    /// A zero-filled buffer of `bytes` bytes (at least 16 are allocated).
    fn buffer(&self, bytes: usize) -> Result<Self::Buffer, AppError>;

    /// The bytes asked for when the buffer was made.
    fn buffer_length(&self, buffer: &Self::Buffer) -> usize;

    /// A number that names the buffer for as long as it lives: the recorder's buffer key.
    fn buffer_identity(&self, buffer: &Self::Buffer) -> u64;

    /// The buffer's bytes, read by the CPU. No command that writes the buffer may be in flight.
    fn host<'b>(&self, buffer: &'b Self::Buffer) -> &'b [u8];

    /// The buffer's bytes, written by the CPU. No command that uses the buffer may be in flight.
    fn host_mut<'b>(&self, buffer: &'b mut Self::Buffer) -> &'b mut [u8];

    /// Compiles the kernel `name` of `library`; the lab library loads on its first use.
    fn pipeline(&mut self, library: GpuLibrary, name: &str) -> Result<Self::Pipeline, AppError>;

    /// The most threads a threadgroup of the pipeline may have.
    fn max_threads(&self, pipeline: &Self::Pipeline) -> u32;

    /// Starts a command buffer on `queue`; with a timer, each of its first dispatches runs in its own timed pass.
    fn open(&self, queue: GpuQueue, timer: Option<GpuTimer>) -> Result<Self::Commands, AppError>;

    /// Makes the next dispatch wait for the previous ones and see their writes.
    fn barrier(&self, commands: &mut Self::Commands);

    /// In a timed command buffer, opens the pass of the next dispatch, named `label`; otherwise does nothing.
    fn next_pass(&self, commands: &mut Self::Commands, label: &str) -> Result<(), AppError>;

    /// Encodes one dispatch: buffers bind to indices `0..binds.len()`, and non-empty `params` by copy to the next.
    fn dispatch(&self, commands: &mut Self::Commands, pipeline: &Self::Pipeline, binds: &[Bind<'_, Self::Buffer>], params: &[u8], launch: Launch);

    /// Sends the dispatches encoded so far to the GPU and goes on in a new command buffer of the same queue;
    /// a timed command buffer is never split.
    fn split(&self, commands: &mut Self::Commands) -> Result<(), AppError>;

    /// Sends the command buffer to the GPU.
    fn submit(&self, commands: Self::Commands) -> Self::Pending;

    /// Blocks until the GPU finishes, then checks every command buffer of the group and reads its times.
    fn wait(&self, pending: Self::Pending) -> Result<GpuTiming, AppError>;

    /// One reading of the CPU and GPU timestamp counters: (cpu, gpu).
    fn sample_timestamps(&self) -> (u64, u64);

    /// Facts about the device.
    fn device(&self) -> GpuDevice;
}
