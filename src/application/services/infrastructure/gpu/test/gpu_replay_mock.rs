use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;

use crate::application::services::infrastructure::gpu::test::gpu_service_fixture;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::gpu::gpu_types::GpuDevice;
use crate::domain::gpu::gpu_types::GpuLibrary;
use crate::domain::gpu::gpu_types::GpuQueue;
use crate::domain::gpu::gpu_types::GpuTimer;
use crate::domain::gpu::gpu_types::GpuTiming;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::D_BLOCK;
use crate::domain::kernel::kernel_types::DraftKernel;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::kernel_types::ModelKernel;
use crate::domain::kernel::lab_kernel_types::LabKernel;
use crate::test::error_code_fixture::TEST_FAILED;

/// The most threads a threadgroup may have on the M2 Pro: the limit of the lab kernels, which the limits file does not
/// list.
const GROUP_THREADS: u32 = 1024;

/// What the host sees of a buffer once the mock wrote a readback into it: a copy of the buffer's words that lives as
/// long as the process, because `host` lends a view for the buffer's lifetime, which the mock cannot shorten.
type Readback = Arc<Mutex<Option<&'static [u64]>>>;

/// The GPU port of the GPU-free replay (tests.md, "Le rejeu sans GPU"). It runs no kernel. Its buffers are zeroed
/// memory that the system commits page by page on first touch (`vec!` of zeros takes it from `alloc_zeroed`), so the
/// weight arenas, which the manifest mocks never fill, cost no memory. Each buffer gets its own identity, and the
/// pipelines get the M2 Pro's thread limits. After a wait, the mock writes what V1's host reads back there:
/// - after each target cycle, the next recorded `cycle_end` tokens go into the output of the cycle's last `argmax`:
///   the greedy tokens (V1 `src/engine/mod.rs:876` dispatches `argmax` into `tokens`, `:881` reads `tokens` after
///   `finish`);
/// - after each draft proposal, the next recorded draw goes into the two outputs of `draft_select`: `chosen` gets the
///   head row of each token that the next verify cycle verifies for the block's slot, `chosen_probability` 1 for
///   those and 0 after them, so that `Proposal::budget` keeps them and no more (V1 `src/engine/draft.rs:456`
///   dispatches `draft_select` into `chosen` and `chosen_probability`, `:458-459` read both after `finish`, `:464`
///   maps `chosen` through the head's ids).
pub struct GpuReplayMock {
    zero_outputs: bool,
    limits: BTreeMap<String, u32>,
    lab: BTreeSet<String>,
    argmax: String,
    draft_select: String,
    state: Mutex<GpuReplayState>,
}

/// The mock's counters and the readbacks still to come, changed through `&self`.
struct GpuReplayState {
    next_identity: u64,
    cycle_ends: VecDeque<Vec<u32>>,
    draws: VecDeque<Vec<Vec<u32>>>,
}

/// A buffer of the replay: its identity, the bytes asked for, zeroed words (so that any `Pod` view is aligned), and the
/// readback that replaces the words once the mock wrote one.
pub struct GpuReplayBuffer {
    identity: u64,
    bytes: usize,
    words: Vec<u64>,
    readback: Readback,
}

/// What the host reads back of a kernel's outputs after the wait.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GpuReplayRead {
    /// Nothing.
    Nothing,
    /// The greedy tokens of a target cycle, from `argmax`.
    Tokens,
    /// The draft's chosen path, from `draft_select`.
    Draw,
}

/// A pipeline of the replay: its thread limit, and what the host reads back of its outputs.
#[derive(Clone, Copy)]
pub struct GpuReplayPipeline {
    max_threads: u32,
    read: GpuReplayRead,
}

/// A command buffer of the replay: whether it is timed, the output of its last `argmax`, and the two outputs of its
/// last `draft_select` (head rows, then probabilities).
pub struct GpuReplayCommands {
    timed: bool,
    tokens: Option<GpuReplayOutput>,
    draw: Option<(GpuReplayOutput, GpuReplayOutput)>,
}

/// Where the next readback goes: the buffer's readback, the byte offset of the binding, and the buffer's words as they
/// were when the dispatch was encoded.
struct GpuReplayOutput {
    readback: Readback,
    offset: usize,
    words: Vec<u64>,
}

impl GpuReplayMock {
    /// A mock that gives back these `cycle_end` tokens, one list per target cycle, and these draws, one per draft
    /// proposal: for each block of the proposal, the head rows of the drafted tokens that its verify cycle verifies.
    pub fn new(cycle_ends: Vec<Vec<u32>>, draws: Vec<Vec<Vec<u32>>>) -> Self {
        Self {
            zero_outputs: false,
            limits: gpu_service_fixture::m2_pro_limits(),
            lab: (0..LabKernel::COUNT).filter_map(LabKernel::from_index).map(|kernel| kernel.to_string()).collect(),
            argmax: Kernel::Model(ModelKernel::Argmax).to_string(),
            draft_select: Kernel::Draft(DraftKernel::DraftSelect).to_string(),
            state: Mutex::new(GpuReplayState { next_identity: 0, cycle_ends: cycle_ends.into(), draws: draws.into() }),
        }
    }

    /// The words the host sees in `buffer`.
    /// The allocation test consumes the existing zeroes. A recorded readback copies its words.
    pub fn zeroed() -> Self {
        Self { zero_outputs: true, ..Self::new(Vec::new(), Vec::new()) }
    }

    fn words(buffer: &GpuReplayBuffer) -> &[u64] {
        match *buffer.readback.lock().unwrap() {
            Some(words) => words,
            None => &buffer.words,
        }
    }

    /// The identity of the next buffer.
    fn next_identity(&self) -> u64 {
        let mut state = self.state.lock().unwrap();
        state.next_identity += 1;
        state.next_identity - 1
    }

    /// The tokens of the next recorded `cycle_end`, while one is left.
    fn next_cycle_end(&self) -> Option<Vec<u32>> {
        self.state.lock().unwrap().cycle_ends.pop_front()
    }

    /// The next recorded draw, while one is left.
    fn next_draw(&self) -> Option<Vec<Vec<u32>>> {
        self.state.lock().unwrap().draws.pop_front()
    }

    /// The output that binding `index` of a dispatch writes, as the buffer holds it now.
    fn output(binds: &[Bind<'_, GpuReplayBuffer>], index: usize) -> GpuReplayOutput {
        let bind = binds.get(index).expect("the kernel binds its output there");
        let buffer = bind.buffer();
        GpuReplayOutput { readback: Arc::clone(&buffer.readback), offset: bind.offset(), words: Self::words(buffer).to_vec() }
    }

    /// The `draft_select` outputs of a draw: per block, `D_BLOCK - 1` head rows and as many probabilities, 1 for the
    /// drafted tokens that the verify cycle verifies, 0 after them (and head row 0, which no one reads).
    fn path(draw: &[Vec<u32>]) -> Result<(Vec<u32>, Vec<f32>), AppError> {
        let mut rows = Vec::with_capacity(draw.len() * (D_BLOCK - 1));
        let mut probabilities = Vec::with_capacity(rows.capacity());
        for block in draw {
            if block.len() >= D_BLOCK {
                return Err(AppError::new(TEST_FAILED, format!("a verify cycle verifies {} drafted tokens of one block", block.len())));
            }
            for position in 0..D_BLOCK - 1 {
                rows.push(block.get(position).copied().unwrap_or(0));
                probabilities.push(if position < block.len() { 1.0 } else { 0.0 });
            }
        }
        Ok((rows, probabilities))
    }
}

impl GpuReplayOutput {
    /// Writes `values` at the binding's offset of the buffer's words, then shows the result to the host.
    fn write(self, values: &[u8]) {
        let mut words = self.words;
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
        bytes[self.offset..][..values.len()].copy_from_slice(values);
        *self.readback.lock().unwrap() = Some(words.leak());
    }
}

impl GpuInfrastructureInterface for GpuReplayMock {
    type Buffer = GpuReplayBuffer;
    type Pipeline = GpuReplayPipeline;
    type Commands = GpuReplayCommands;
    type Pending = GpuReplayCommands;

    fn buffer(&self, bytes: usize) -> Result<GpuReplayBuffer, AppError> {
        // At least 16 bytes of storage, as the Metal adapter allocates.
        Ok(GpuReplayBuffer { identity: self.next_identity(), bytes, words: vec![0; bytes.max(16).div_ceil(8)], readback: Readback::default() })
    }

    fn buffer_length(&self, buffer: &GpuReplayBuffer) -> usize {
        buffer.bytes
    }

    fn buffer_identity(&self, buffer: &GpuReplayBuffer) -> u64 {
        buffer.identity
    }

    fn host<'b>(&self, buffer: &'b GpuReplayBuffer) -> &'b [u8] {
        &bytemuck::cast_slice(Self::words(buffer))[..buffer.bytes]
    }

    fn host_mut<'b>(&self, buffer: &'b mut GpuReplayBuffer) -> &'b mut [u8] {
        if let Some(words) = buffer.readback.lock().unwrap().take() {
            buffer.words.copy_from_slice(words);
        }
        &mut bytemuck::cast_slice_mut(&mut buffer.words)[..buffer.bytes]
    }

    fn pipeline(&mut self, library: GpuLibrary, name: &str) -> Result<GpuReplayPipeline, AppError> {
        let max_threads = match library {
            GpuLibrary::Production => self.limits.get(name).copied(),
            GpuLibrary::Lab => self.lab.contains(name).then_some(GROUP_THREADS),
        };
        let max_threads = max_threads.or_fail(TEST_FAILED, || format!("the replay has no kernel {name}"))?;
        let read = match library {
            GpuLibrary::Production if name == self.argmax => GpuReplayRead::Tokens,
            GpuLibrary::Production if name == self.draft_select => GpuReplayRead::Draw,
            GpuLibrary::Production | GpuLibrary::Lab => GpuReplayRead::Nothing,
        };
        Ok(GpuReplayPipeline { max_threads, read })
    }

    fn max_threads(&self, pipeline: &GpuReplayPipeline) -> u32 {
        pipeline.max_threads
    }

    fn open(&self, _queue: GpuQueue, timer: Option<GpuTimer>) -> Result<GpuReplayCommands, AppError> {
        Ok(GpuReplayCommands { timed: timer.is_some(), tokens: None, draw: None })
    }

    fn barrier(&self, _commands: &mut GpuReplayCommands) {}

    fn next_pass(&self, _commands: &mut GpuReplayCommands, _label: &str) -> Result<(), AppError> {
        Ok(())
    }

    fn dispatch(&self, commands: &mut GpuReplayCommands, pipeline: &GpuReplayPipeline, binds: &[Bind<'_, GpuReplayBuffer>], _params: &[u8], _launch: Launch) {
        if self.zero_outputs {
            return;
        }
        match pipeline.read {
            // V1's argmax binds the logits, then the greedy tokens.
            GpuReplayRead::Tokens => commands.tokens = Some(Self::output(binds, 1)),
            // V1's draft_select binds seven inputs, then the chosen head rows and their probabilities.
            GpuReplayRead::Draw => commands.draw = Some((Self::output(binds, 7), Self::output(binds, 8))),
            GpuReplayRead::Nothing => {}
        }
    }

    fn split(&self, _commands: &mut GpuReplayCommands) -> Result<(), AppError> {
        Ok(())
    }

    fn submit(&self, commands: GpuReplayCommands) -> GpuReplayCommands {
        commands
    }

    fn wait(&self, pending: GpuReplayCommands) -> Result<GpuTiming, AppError> {
        if let Some(output) = pending.tokens {
            let tokens = self.next_cycle_end().or_fail(TEST_FAILED, || String::from("a target cycle past the last recorded cycle_end"))?;
            output.write(bytemuck::cast_slice(&tokens));
        }
        if let Some((chosen, probability)) = pending.draw {
            let draw = self.next_draw().or_fail(TEST_FAILED, || String::from("a draft proposal past the last recorded verify cycle"))?;
            let (rows, probabilities) = Self::path(&draw)?;
            chosen.write(bytemuck::cast_slice(&rows));
            probability.write(bytemuck::cast_slice(&probabilities));
        }
        Ok(GpuTiming::new(0.0, 0.0, pending.timed.then(Vec::new)))
    }

    fn sample_timestamps(&self) -> (u64, u64) {
        (0, 0)
    }

    fn device(&self) -> GpuDevice {
        // The M2 Pro of docs/experiences.md, with its rounded sizes: 20.1 GB per buffer, a working set of 26.8 GB.
        GpuDevice::new("Apple M2 Pro".to_owned(), 20_100_000_000, 26_800_000_000, 0, true)
    }
}
