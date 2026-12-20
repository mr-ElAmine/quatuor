use std::mem;

use crate::application::services::infrastructure::gpu::gpu_error_code::GPU_RECORD_FAILED;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_types::Heads;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::gpu::gpu_types::GpuQueue;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::files_service_interface::FileWriterServiceInterface;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::trace::trace_types::BufferIds;
use crate::domain::trace::trace_types::TraceAccept;
use crate::domain::trace::trace_types::TraceBegin;
use crate::domain::trace::trace_types::TraceCommands;
use crate::domain::trace::trace_types::TraceCycle;
use crate::domain::trace::trace_types::TraceCycleEnd;
use crate::domain::trace::trace_types::TraceDispatch;
use crate::domain::trace::trace_types::TraceHeads;
use crate::domain::trace::trace_types::TraceLine;
use crate::domain::trace::trace_types::TraceSlot;

/// `--record`: every GPU event of the process, and the token events of its callers, as one JSON line each in the
/// format of `tests/recordings/v1/trace-samples.jsonl` (keys sorted, no spaces, no times).
pub struct GpuRecorderService {
    writer: Box<dyn FileWriterServiceInterface>,
    /// The first failure; the next wait reports it.
    failure: Option<AppError>,
    /// The number of the next command buffer.
    next: u64,
    ids: BufferIds,
    /// Reused: the bindings of each dispatch.
    buffers: Vec<[usize; 4]>,
}

impl GpuRecorderService {
    pub fn new(writer: Box<dyn FileWriterServiceInterface>) -> Self {
        Self { writer, failure: None, next: 0, ids: BufferIds::default(), buffers: Vec::new() }
    }

    /// Numbers a new command buffer of `queue` and writes its `begin` line; a split keeps the number.
    pub fn begin(&mut self, queue: GpuQueue) -> u64 {
        let cb = self.next;
        self.next += 1;
        let queue = match queue {
            GpuQueue::Main => "main",
            GpuQueue::Side => "side",
        };
        self.line(&TraceLine::Begin(TraceBegin::new(cb, queue)), true);
        cb
    }

    /// Writes one dispatch; its buffers are known by `adapter.buffer_identity`.
    pub fn dispatch<A: GpuInfrastructureInterface>(
        &mut self,
        adapter: &A,
        kernel: Kernel,
        barrier: bool,
        binds: &[Bind<'_, A::Buffer>],
        params: &[u8],
        launch: Launch,
    ) {
        self.buffers.clear();
        for (index, bind) in binds.iter().enumerate() {
            let length = adapter.buffer_length(bind.buffer());
            let id = self.ids.id(adapter.buffer_identity(bind.buffer()), length).unwrap_or_else(|| {
                self.failure.get_or_insert_with(|| AppError::new(GPU_RECORD_FAILED, "a recorded buffer address names a buffer of another length"));
                usize::MAX
            });
            self.buffers.push([index, length, bind.offset(), id]);
        }
        let kernel = kernel.to_string();
        let bytes = hex::encode(params);
        let buffers = mem::take(&mut self.buffers);
        self.line(&TraceLine::Dispatch(TraceDispatch::new(&kernel, barrier, &buffers, &bytes, launch)), false);
        self.buffers = buffers;
    }

    pub fn send(&mut self, cb: u64) {
        self.line(&TraceLine::Commands(TraceCommands::send(cb)), true);
    }

    pub fn commit(&mut self, cb: u64) {
        self.line(&TraceLine::Commands(TraceCommands::commit(cb)), true);
    }

    /// Writes the `wait` line, then reports the first failure of the recording.
    pub fn wait(&mut self, cb: u64) -> Result<(), AppError> {
        self.line(&TraceLine::Commands(TraceCommands::wait(cb)), true);
        match self.failure.take() {
            Some(failure) => Err::<(), AppError>(failure).or_fail(GPU_RECORD_FAILED, || String::from("the recording failed")),
            None => Ok(()),
        }
    }

    /// A target cycle starts: after its argument checks, before it waits for a pending commit. Its `rows` (slot, token)
    /// continue the streams of `history`; each run of rows of one slot is written with the slot's history length.
    pub fn cycle(&mut self, rows: &[(usize, u32)], history: &[Vec<u32>], heads: Heads, verify: bool) {
        let tokens: Vec<Vec<u32>> = rows.chunk_by(|a, b| a.0 == b.0).map(|run| run.iter().map(|&(_, token)| token).collect()).collect();
        let slots: Vec<TraceSlot<'_>> = rows
            .chunk_by(|a, b| a.0 == b.0)
            .zip(&tokens)
            .map(|(run, tokens)| TraceSlot::new(run[0].0, history.get(run[0].0).map_or(0, Vec::len), tokens))
            .collect();
        let heads = if heads == Heads::Every { TraceHeads::Every } else { TraceHeads::Last };
        self.line(&TraceLine::Cycle(&TraceCycle::new(heads, &slots, verify)), true);
    }

    /// A target cycle ended with these greedy tokens.
    pub fn cycle_end(&mut self, tokens: &[u32]) {
        self.line(&TraceLine::CycleEnd(TraceCycleEnd::new(tokens)), true);
    }

    /// The stream of `slot` keeps these tokens.
    pub fn accept(&mut self, slot: usize, tokens: &[u32]) {
        self.line(&TraceLine::Accept(TraceAccept::new(slot, tokens)), true);
    }

    /// Writes `event`; every event but a dispatch flushes the file, so a killed server loses nothing.
    fn line(&mut self, event: &TraceLine<'_>, flush: bool) {
        let written = serde_json::to_string(event)
            .or_fail(GPU_RECORD_FAILED, || String::from("cannot encode a recording line"))
            .and_then(|line| self.writer.write_line(&line))
            .and_then(|()| if flush { self.writer.flush() } else { Ok(()) });
        if let Err(error) = written {
            self.failure.get_or_insert(error);
        }
    }
}
