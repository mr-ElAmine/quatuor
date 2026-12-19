//! V1's GPU roles over the GPU port: `Gpu` builds the pipelines, the buffers and the command buffers, `Commands`
//! keeps V1's dispatch flags and barrier rule, `Pending` is waited for. The Metal calls live in the objc2-metal
//! adapter; B2 replaces this facade with `GpuService`.

use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;

use anyhow::{Context, Result};
use bytemuck::Pod;

use crate::domain::gpu::gpu_types::{Bind, GpuDevice, GpuLibrary, GpuQueue, GpuTimer, GpuTiming, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::lab_kernel_types::LabKernel;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;
use crate::legacy::legacy_shim::LegacyShim;

pub mod recorder;

/// The system's Metal GPU: the callers build it, then give it to the engine or to a lab experiment.
pub fn metal() -> Result<Objc2MetalInfrastructure> {
    Objc2MetalInfrastructure::new().map_err(LegacyShim::into_anyhow)
}

/// The GPU and everything compiled for it.
pub struct Gpu<A: GpuInfrastructureInterface = Objc2MetalInfrastructure> {
    adapter: RefCell<A>,
    /// The pipelines, by `Kernel::index` and then, past `Kernel::COUNT`, by `LabKernel::index`, each built on its
    /// first use.
    pipelines: RefCell<Box<[Option<Built<A::Pipeline>>]>>,
    /// Each production kernel by its Metal name, built once: V1's callers name the kernels by strings.
    kernels: HashMap<String, Kernel>,
    /// Each lab kernel by its Metal name, built once.
    lab_kernels: HashMap<String, LabKernel>,
    /// The seconds of one tick of the timestamp counters, measured once.
    tick: OnceCell<f64>,
}

/// A built pipeline and its thread limit, read once.
struct Built<P> {
    state: P,
    max_threads: usize,
}

/// A compiled kernel: the place of its pipeline, and its thread limit.
#[derive(Clone, Copy)]
pub struct Pipeline {
    index: usize,
    /// The production kernel, which the recording names; the lab never records.
    kernel: Option<Kernel>,
    max_threads: usize,
}

impl Pipeline {
    pub fn max_threads_per_group(&self) -> usize {
        self.max_threads
    }
}

/// A command buffer being encoded: a sequence of compute dispatches.
pub struct Commands<A: GpuInfrastructureInterface = Objc2MetalInfrastructure> {
    raw: A::Commands,
    /// Each dispatch runs in its own timed pass, and the command buffer is never split.
    timed: bool,
    /// Whether a dispatch was encoded: the next one waits for it unless `overlap` is set.
    dispatched: bool,
    overlap: bool,
    /// A left-out dispatch would have waited: the next one waits in its place.
    wait: bool,
    /// The number of the command buffer in the recording.
    cb: u64,
}

/// Commands the GPU is executing.
pub struct Pending<A: GpuInfrastructureInterface = Objc2MetalInfrastructure> {
    raw: A::Pending,
    cb: u64,
}

impl<A: GpuInfrastructureInterface> Gpu<A> {
    pub fn new(adapter: A) -> Self {
        Self {
            adapter: RefCell::new(adapter),
            pipelines: RefCell::new((0..Kernel::COUNT + LabKernel::COUNT).map(|_| None).collect()),
            kernels: (0..Kernel::COUNT).filter_map(Kernel::from_index).map(|kernel| (kernel.to_string(), kernel)).collect(),
            lab_kernels: (0..LabKernel::COUNT).filter_map(LabKernel::from_index).map(|kernel| (kernel.to_string(), kernel)).collect(),
            tick: OnceCell::new(),
        }
    }

    pub fn info(&self) -> GpuDevice {
        self.adapter.borrow().device()
    }

    /// The compute pipeline of the kernel `name`, compiled once.
    pub fn pipeline(&self, name: &str) -> Result<Pipeline> {
        let kernel = *self.kernels.get(name).with_context(|| format!("no kernel named {name}"))?;
        self.built(kernel.index(), Some(kernel), GpuLibrary::Production, name)
    }

    /// The compute pipeline of the lab kernel `name`, from the lab library, compiled once.
    pub fn lab_pipeline(&self, name: &str) -> Result<Pipeline> {
        let index = Kernel::COUNT + self.lab_kernels.get(name).with_context(|| format!("no kernel named {name}"))?.index();
        self.built(index, None, GpuLibrary::Lab, name)
    }

    fn built(&self, index: usize, kernel: Option<Kernel>, library: GpuLibrary, name: &str) -> Result<Pipeline> {
        if let Some(found) = self.pipelines.borrow().get(index).and_then(Option::as_ref) {
            return Ok(Pipeline { index, kernel, max_threads: found.max_threads });
        }
        let mut adapter = self.adapter.borrow_mut();
        let state = adapter.pipeline(library, name).map_err(LegacyShim::into_anyhow)?;
        let max_threads = adapter.max_threads(&state) as usize;
        let mut pipelines = self.pipelines.borrow_mut();
        *pipelines.get_mut(index).context("a kernel index is below the kernel count")? = Some(Built { state, max_threads });
        Ok(Pipeline { index, kernel, max_threads })
    }

    /// A zero-filled buffer of `bytes` bytes.
    pub fn buffer(&self, bytes: usize) -> Result<A::Buffer> {
        self.adapter.borrow().buffer(bytes).map_err(LegacyShim::into_anyhow)
    }

    /// A buffer that holds a copy of `data`.
    pub fn buffer_from<T: Pod>(&self, data: &[T]) -> Result<A::Buffer> {
        let mut buffer = self.buffer(size_of_val(data))?;
        self.view_mut::<T>(&mut buffer).copy_from_slice(data);
        Ok(buffer)
    }

    pub fn len_bytes(&self, buffer: &A::Buffer) -> usize {
        self.adapter.borrow().buffer_length(buffer)
    }

    /// The contents of `buffer`, as whole values of `T`.
    pub fn view<'b, T: Pod>(&self, buffer: &'b A::Buffer) -> &'b [T] {
        let bytes = self.adapter.borrow().host(buffer);
        bytemuck::cast_slice(&bytes[..bytes.len() / size_of::<T>() * size_of::<T>()])
    }

    /// The contents of `buffer`, writable. No command that uses the buffer may be in flight.
    pub fn view_mut<'b, T: Pod>(&self, buffer: &'b mut A::Buffer) -> &'b mut [T] {
        let bytes = self.adapter.borrow().host_mut(buffer);
        let whole = bytes.len() / size_of::<T>() * size_of::<T>();
        bytemuck::cast_slice_mut(&mut bytes[..whole])
    }

    /// Starts a command buffer. Its dispatches run one after the other, except those that
    /// `Commands::overlap` lets run alongside the previous ones.
    pub fn commands(&self) -> Result<Commands<A>> {
        self.open(GpuQueue::Main, None)
    }

    /// Starts a command buffer on the side queue: the GPU may run it alongside the command
    /// buffers of `commands`, so it must share no written buffer with those in flight.
    pub fn side_commands(&self) -> Result<Commands<A>> {
        self.open(GpuQueue::Side, None)
    }

    /// Starts a command buffer that times each of its first `capacity` dispatches on the GPU:
    /// each runs in its own compute pass, with a timestamp at its start and its end.
    pub fn timed_commands(&self, capacity: usize) -> Result<Commands<A>> {
        let tick = *self.tick.get_or_init(|| self.measure_tick());
        self.open(GpuQueue::Main, Some(GpuTimer::new(capacity, tick)))
    }

    fn open(&self, queue: GpuQueue, timer: Option<GpuTimer>) -> Result<Commands<A>> {
        let raw = self.adapter.borrow().open(queue, timer).map_err(LegacyShim::into_anyhow)?;
        let name = match queue {
            GpuQueue::Main => "main",
            GpuQueue::Side => "side",
        };
        let cb = recorder::with(|recorder| recorder.begin(name)).unwrap_or_default();
        Ok(Commands { raw, timed: timer.is_some(), dispatched: false, overlap: false, wait: false, cb })
    }

    /// The seconds of one GPU timestamp tick: two readings of the GPU clock 50 ms apart,
    /// against the CPU clock.
    fn measure_tick(&self) -> f64 {
        let read = || {
            let (_, gpu) = self.adapter.borrow().sample_timestamps();
            (std::time::Instant::now(), gpu)
        };
        let (begun, first) = read();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let (ended, last) = read();
        ended.duration_since(begun).as_secs_f64() / last.saturating_sub(first).max(1) as f64
    }

    /// Encodes one dispatch, named `label` in the timings of a timed command buffer. Buffers bind
    /// to indices `0..binds.len()`; `params`, when given, binds by copy to the next index.
    pub fn dispatch<P: Pod>(
        &self,
        commands: &mut Commands<A>,
        label: &str,
        pipeline: Pipeline,
        binds: &[Bind<'_, A::Buffer>],
        params: Option<&P>,
        launch: Launch,
    ) -> Result<()> {
        let adapter = self.adapter.borrow();
        if commands.timed {
            adapter.next_pass(&mut commands.raw, label).map_err(LegacyShim::into_anyhow)?;
        }
        let barrier = commands.dispatched && (commands.wait || !commands.overlap);
        if barrier {
            adapter.barrier(&mut commands.raw);
        }
        let params = params.map_or(&[][..], bytemuck::bytes_of);
        recorder::with(|recorder| {
            let binds = binds.iter().map(|bind| (adapter.buffer_length(bind.buffer()), bind.offset(), adapter.buffer_identity(bind.buffer())));
            recorder.dispatch(pipeline.kernel, binds, params, barrier, launch);
        });
        commands.dispatched = true;
        commands.overlap = false;
        commands.wait = false;
        let pipelines = self.pipelines.borrow();
        let built = pipelines.get(pipeline.index).and_then(Option::as_ref).context("a pipeline handle names a built pipeline")?;
        adapter.dispatch(&mut commands.raw, &built.state, binds, params, launch);
        Ok(())
    }

    /// Sends the dispatches encoded so far to the GPU, which runs them while the next ones
    /// are encoded; the queue keeps their order. A timed command buffer is never split.
    pub fn send(&self, commands: &mut Commands<A>) -> Result<()> {
        if commands.timed {
            return Ok(());
        }
        self.adapter.borrow().split(&mut commands.raw).map_err(LegacyShim::into_anyhow)?;
        recorder::with(|recorder| recorder.event("send", commands.cb));
        // A new command buffer starts after the previous one ends: no wait is needed.
        commands.dispatched = false;
        commands.wait = false;
        Ok(())
    }

    /// Sends the commands to the GPU.
    pub fn commit(&self, commands: Commands<A>) -> Pending<A> {
        let raw = self.adapter.borrow().submit(commands.raw);
        recorder::with(|recorder| recorder.event("commit", commands.cb));
        Pending { raw, cb: commands.cb }
    }

    /// Sends the commands to the GPU and blocks until it finishes.
    pub fn finish(&self, commands: Commands<A>) -> Result<GpuTiming> {
        self.wait(self.commit(commands))
    }

    /// Blocks until the GPU finishes.
    pub fn wait(&self, pending: Pending<A>) -> Result<GpuTiming> {
        recorder::with(|recorder| recorder.wait(pending.cb)).transpose()?;
        self.adapter.borrow().wait(pending.raw).map_err(LegacyShim::into_anyhow)
    }
}

impl<A: GpuInfrastructureInterface> Commands<A> {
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
}
