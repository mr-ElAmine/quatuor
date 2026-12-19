use std::fmt;
use std::fmt::Write;
use std::mem;

use arrayvec::ArrayString;
use bytemuck::Pod;

use crate::application::services::infrastructure::gpu::gpu_error_code::GPU_THREADS_EXCEEDED;
use crate::application::services::infrastructure::gpu::gpu_profile_service::GpuProfileService;
use crate::application::services::infrastructure::gpu::gpu_recorder_service::GpuRecorderService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuCommands;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuPending;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuSettled;
use crate::application::services::infrastructure::gpu::gpu_service_types::PipelineEntry;
use crate::application::services::infrastructure::gpu::gpu_skip_service::GpuSkipService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::gpu::gpu_types::GpuDevice;
use crate::domain::gpu::gpu_types::GpuLibrary;
use crate::domain::gpu::gpu_types::GpuQueue;
use crate::domain::gpu::gpu_types::GpuStep;
use crate::domain::gpu::gpu_types::GpuTiming;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::lab_kernel_types::LabKernel;

/// The bytes of the name buffer: the longest kernel name has 32.
const NAME_BYTES: usize = 64;

/// The GPU for the rest of the program: pipelines built on first use, V1's dispatch rules, and the three measure
/// modes, each an `Option` tested once per dispatch.
pub struct GpuService<A: GpuInfrastructureInterface> {
    adapter: A,
    /// By `Kernel::index`, each filled on its kernel's first use.
    pipelines: [Option<PipelineEntry<A::Pipeline>>; Kernel::COUNT],
    /// By `LabKernel::index`, each filled on its kernel's first use.
    lab_pipelines: [Option<PipelineEntry<A::Pipeline>>; LabKernel::COUNT],
    /// Reused: a kernel's name is rendered here when its pipeline is built.
    name: ArrayString<NAME_BYTES>,
    /// `--record`: every GPU event as a line.
    recorder: Option<GpuRecorderService>,
    /// `--profile`: the main queue's dispatches in timed passes.
    profile: Option<GpuProfileService>,
    /// `bench --skip`: the dispatches whose label contains a pattern are left out.
    skip: Option<GpuSkipService>,
}

impl<A: GpuInfrastructureInterface> GpuService<A> {
    pub fn new(adapter: A, recorder: Option<GpuRecorderService>) -> Self {
        Self {
            adapter,
            pipelines: [const { None }; Kernel::COUNT],
            lab_pipelines: [const { None }; LabKernel::COUNT],
            name: ArrayString::new(),
            recorder,
            profile: None,
            skip: None,
        }
    }

    /// Starts timing the main queue's dispatches (`Some`) or stops (`None`); returns the profile it replaces.
    pub fn profile(&mut self, profile: Option<GpuProfileService>) -> Option<GpuProfileService> {
        mem::replace(&mut self.profile, profile)
    }

    pub fn profiling(&self) -> bool {
        self.profile.is_some()
    }

    /// Leaves out, from now on, the dispatches that `skip` names (`None`: none).
    pub fn skip(&mut self, skip: Option<GpuSkipService>) {
        self.skip = skip;
    }

    /// The recorder, for the token events of the callers.
    pub fn recorder(&mut self) -> Option<&mut GpuRecorderService> {
        self.recorder.as_mut()
    }

    pub fn device(&self) -> GpuDevice {
        self.adapter.device()
    }

    /// A zero-filled buffer of `bytes` bytes.
    pub fn buffer(&self, bytes: usize) -> Result<A::Buffer, AppError> {
        self.adapter.buffer(bytes)
    }

    /// A zero-filled buffer of `count` floats (V1's `floats`).
    pub fn floats(&self, count: usize) -> Result<A::Buffer, AppError> {
        self.adapter.buffer(count * 4)
    }

    /// A new buffer that holds a copy of `data`: no command uses it yet, so it needs no proof.
    pub fn buffer_from<T: Pod>(&self, data: &[T]) -> Result<A::Buffer, AppError> {
        let bytes: &[u8] = bytemuck::try_cast_slice(data).unwrap_or_default();
        let mut buffer = self.adapter.buffer(bytes.len())?;
        let host = self.adapter.host_mut(&mut buffer);
        let length = bytes.len().min(host.len());
        host[..length].copy_from_slice(&bytes[..length]);
        Ok(buffer)
    }

    /// The bytes asked for when the buffer was made.
    pub fn buffer_length(&self, buffer: &A::Buffer) -> usize {
        self.adapter.buffer_length(buffer)
    }

    /// The buffer's contents as whole values of `T`, once the commands that wrote it are done.
    pub fn read<'b, T: Pod>(&self, buffer: &'b A::Buffer, _settled: &GpuSettled) -> &'b [T] {
        let bytes = self.adapter.host(buffer);
        let whole = bytes.len().checked_div(size_of::<T>()).unwrap_or_default() * size_of::<T>();
        bytemuck::try_cast_slice(&bytes[..whole]).unwrap_or_default()
    }

    /// The buffer's contents as whole values of `T`, writable, once the commands that used it are done.
    pub fn write<'b, T: Pod>(&self, buffer: &'b mut A::Buffer, _settled: &GpuSettled) -> &'b mut [T] {
        let bytes = self.adapter.host_mut(buffer);
        let whole = bytes.len().checked_div(size_of::<T>()).unwrap_or_default() * size_of::<T>();
        bytemuck::try_cast_slice_mut(&mut bytes[..whole]).unwrap_or_default()
    }

    /// The most threads a threadgroup of `kernel` may have; builds its pipeline on first use.
    pub fn max_threads(&mut self, kernel: Kernel) -> Result<u32, AppError> {
        let entry = Self::entry(&mut self.adapter, &mut self.pipelines, &mut self.name, GpuLibrary::Production, kernel.index(), kernel)?;
        Ok(entry.max_threads())
    }

    /// Starts a command buffer on `queue`; on the main queue it is timed while the profile is on.
    pub fn commands(&mut self, queue: GpuQueue) -> Result<GpuCommands<A>, AppError> {
        let timer = match self.profile.as_mut() {
            Some(profile) if queue == GpuQueue::Main => Some(profile.timer(&self.adapter)),
            Some(_) | None => None,
        };
        let raw = self.adapter.open(queue, timer)?;
        let cb = self.recorder.as_mut().map_or(0, |recorder| recorder.begin(queue));
        Ok(GpuCommands::new(raw, timer, cb))
    }

    /// Encodes one dispatch, in V1's order: the skip filter, the pipeline, the thread check, the timed pass, the
    /// barrier, the dispatch, the record.
    pub fn dispatch<P: Pod>(&mut self, commands: &mut GpuCommands<A>, step: GpuStep<'_, A::Buffer, P>) -> Result<(), AppError> {
        let label = step.label();
        if let Some(skip) = self.skip.as_mut()
            && skip.skips(label)
        {
            commands.skip();
            return Ok(());
        }
        let kernel = label.to_kernel();
        let entry = Self::entry(&mut self.adapter, &mut self.pipelines, &mut self.name, GpuLibrary::Production, kernel.index(), kernel)?;
        Self::check_threads(entry, kernel, step.launch())?;
        if commands.timed()
            && let Some(profile) = self.profile.as_mut()
        {
            profile.next_pass(&self.adapter, commands.raw(), label)?;
        }
        let params = bytemuck::bytes_of(step.params());
        let barrier = Self::encode(&self.adapter, commands, entry, step.binds(), params, step.launch());
        if let Some(recorder) = self.recorder.as_mut() {
            recorder.dispatch(&self.adapter, kernel, barrier, step.binds(), params, step.launch());
        }
        Ok(())
    }

    /// Encodes one dispatch of a lab kernel: the lab library loads with its first pipeline.
    pub fn dispatch_lab<P: Pod>(
        &mut self,
        commands: &mut GpuCommands<A>,
        kernel: LabKernel,
        binds: &[Bind<'_, A::Buffer>],
        params: &P,
        launch: Launch,
    ) -> Result<(), AppError> {
        let entry = Self::entry(&mut self.adapter, &mut self.lab_pipelines, &mut self.name, GpuLibrary::Lab, kernel.index(), kernel)?;
        Self::check_threads(entry, kernel, launch)?;
        Self::encode(&self.adapter, commands, entry, binds, bytemuck::bytes_of(params), launch);
        Ok(())
    }

    /// Sends the dispatches encoded so far to the GPU, which runs them while the next ones are encoded; the queue
    /// keeps their order. A timed command buffer is never split.
    pub fn send(&mut self, commands: &mut GpuCommands<A>) -> Result<(), AppError> {
        if commands.timed() {
            return Ok(());
        }
        self.adapter.split(commands.raw())?;
        if let Some(recorder) = self.recorder.as_mut() {
            recorder.send(commands.cb());
        }
        commands.sent();
        Ok(())
    }

    /// Sends the commands to the GPU, without waiting.
    pub fn commit(&mut self, commands: GpuCommands<A>) -> GpuPending<A> {
        let (raw, cb) = commands.into_parts();
        let raw = self.adapter.submit(raw);
        if let Some(recorder) = self.recorder.as_mut() {
            recorder.commit(cb);
        }
        GpuPending::new(raw, cb)
    }

    /// Sends the commands to the GPU and waits for them; a timed command buffer adds its dispatches to the profile.
    pub fn finish(&mut self, commands: GpuCommands<A>) -> Result<(GpuSettled, GpuTiming), AppError> {
        let pending = self.commit(commands);
        let timing = self.wait(pending)?;
        if let Some(profile) = self.profile.as_mut() {
            profile.add(&timing);
        }
        Ok((GpuSettled::new(), timing))
    }

    /// Waits for `pending`, if any: afterwards the host may touch the buffers.
    pub fn settle(&mut self, pending: Option<GpuPending<A>>) -> Result<GpuSettled, AppError> {
        if let Some(pending) = pending {
            self.wait(pending)?;
        }
        Ok(GpuSettled::new())
    }

    fn wait(&mut self, pending: GpuPending<A>) -> Result<GpuTiming, AppError> {
        let (raw, cb) = pending.into_parts();
        if let Some(recorder) = self.recorder.as_mut() {
            recorder.wait(cb)?;
        }
        self.adapter.wait(raw)
    }

    /// The pipeline of table entry `index`, built on first use from `library`.
    fn entry<'p>(
        adapter: &mut A,
        table: &'p mut [Option<PipelineEntry<A::Pipeline>>],
        name: &mut ArrayString<NAME_BYTES>,
        library: GpuLibrary,
        index: usize,
        kernel: impl fmt::Display,
    ) -> Result<&'p PipelineEntry<A::Pipeline>, AppError> {
        let slot = &mut table[index];
        if let Some(entry) = slot {
            Ok(entry)
        } else {
            name.clear();
            // A name that does not fit stays empty, and the adapter refuses it.
            if write!(name, "{kernel}").is_err() {
                name.clear();
            }
            let pipeline = adapter.pipeline(library, name)?;
            let max_threads = adapter.max_threads(&pipeline);
            Ok(slot.insert(PipelineEntry::new(pipeline, max_threads)))
        }
    }

    fn check_threads(entry: &PipelineEntry<A::Pipeline>, kernel: impl fmt::Display, launch: Launch) -> Result<(), AppError> {
        let threads: usize = launch.threads().iter().product();
        let max = entry.max_threads();
        if threads > max as usize {
            return Err(AppError::new(GPU_THREADS_EXCEEDED, format!("{kernel}: {threads} threads per group, at most {max}")));
        }
        Ok(())
    }

    /// The barrier when V1's rule asks for one, then the dispatch; returns whether the barrier was encoded.
    fn encode(
        adapter: &A,
        commands: &mut GpuCommands<A>,
        entry: &PipelineEntry<A::Pipeline>,
        binds: &[Bind<'_, A::Buffer>],
        params: &[u8],
        launch: Launch,
    ) -> bool {
        let barrier = commands.next_dispatch();
        if barrier {
            adapter.barrier(commands.raw());
        }
        adapter.dispatch(commands.raw(), entry.pipeline(), binds, params, launch);
        barrier
    }
}
