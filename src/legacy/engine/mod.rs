//! The GPU forward pass. A cycle runs rows of one or more streams through the trunk and the
//! head in one command buffer and returns the greedy token of each row. Each stream lives
//! in a state slot: its recurrent states, its KV cache, its PLE history and its tokens.
//! The kernels follow the CPU reference (src/reference) operation by operation.

pub mod draft;
pub mod weights;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::Result;
use bytemuck::Pod;

use crate::application::services::infrastructure::gpu::gpu_profile_service::GpuProfileService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::{GpuCommands, GpuSettled};
use crate::application::services::infrastructure::gpu::gpu_skip_service::GpuSkipService;
use crate::application::services::model::linear::linear_types::LinearMatrix;
use crate::application::services::model::target::target_loader_service::TargetLoaderService;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_types::{CycleTime, Heads, SlotSnapshot};
use crate::domain::gpu::gpu_types::{Bind, GpuQueue, GpuStep, GpuTiming, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::kernel::label_types::Label;
use crate::domain::lab::lab_types::IndexerCheck;
use crate::domain::model::model_types::ModelConfig;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;
use crate::legacy::gpu::KernelNames;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
use weights::Weights;

/// The most dispatches a profiled command buffer times: Metal allows 32 KB of samples.
const PROFILED_DISPATCHES: usize = 2048;

/// V1's engine for the callers of `src/legacy/`, a facade: every method forwards to the target or to the GPU service.
pub struct Engine<'a, A: GpuInfrastructureInterface = Objc2MetalInfrastructure> {
    /// The GPU service, which the draft borrows through the facade until it leaves `src/legacy/` (S11).
    gpu: RefCell<GpuService<A>>,
    /// The kernels by their Metal names, for the draft, which names its kernels by text until it leaves `src/legacy/`.
    names: KernelNames,
    /// The clock of the profile, which measures the GPU tick with it, and of the target's cycles.
    clock: Arc<dyn ClockServiceInterface>,
    /// The weights service, which the draft's weights go through too.
    weights_service: &'a WeightsService,
    /// The target file, which the draft reads the target's vocabulary, head rows and embeddings from.
    target_file: &'a dyn TargetFileServiceInterface,
    /// The target: its configuration, weight tables, buffers and modes, its streams, and its cycles and commits.
    target: TargetModelService<'a, A>,
}

/// A tensor name without its layer: `blk.3.attn_q.weight` gives `attn_q`.
fn kind(name: &str) -> &str {
    let name = name.strip_suffix(".weight").unwrap_or(name);
    match name.strip_prefix("blk.").or_else(|| name.strip_prefix("layers.")) {
        Some(rest) => rest.split_once('.').map_or(rest, |(_, kind)| kind),
        None => name,
    }
}

impl<'a, A: GpuInfrastructureInterface> Engine<'a, A> {
    /// Loads the weights and allocates `slots` streams of `context` positions each.
    /// An engine of `slots` streams of `context` positions each. `taps`: layers whose stream
    /// mean `taps` returns; `captures`: layers whose next layer's block input `captures`
    /// returns, for the draft.
    pub fn new(
        mut gpu: GpuService<A>,
        shim: &'a LegacyShim,
        target_file: &'a dyn TargetFileServiceInterface,
        slots: usize,
        context: usize,
        taps: Vec<usize>,
        captures: Vec<usize>,
        mut progress: impl FnMut(&str),
    ) -> Result<Self> {
        let clock = shim.clock();
        let weights_service = shim.weights();
        let names = KernelNames::default();
        let target = TargetLoaderService::new(weights_service).load(&mut gpu, target_file, slots, context, taps, captures, &mut progress).legacy()?;
        Ok(Self { gpu: RefCell::new(gpu), names, clock, weights_service, target_file, target })
    }

    /// Starts or stops the profile mode; stopping returns the GPU time per label.
    pub fn profile(&self, on: bool) -> Option<BTreeMap<String, (usize, f64)>> {
        let profile = on.then(|| GpuProfileService::new(Arc::clone(&self.clock), PROFILED_DISPATCHES));
        self.gpu.borrow_mut().profile(profile).map(GpuProfileService::totals)
    }

    pub fn weight_bytes(&self) -> usize {
        self.target.weight_bytes(&self.gpu.borrow())
    }

    /// The tokens of `slot`'s stream so far.
    pub fn history(&self, slot: usize) -> &[u32] {
        self.target.settled(&self.gpu.borrow()).history(slot)
    }

    /// Empties `slot` for a new stream (`TargetModelService::reset`).
    pub fn reset(&mut self, slot: usize) -> Result<()> {
        self.target.reset(self.gpu.get_mut(), slot).legacy()
    }

    /// The state at the end of `slot`'s history (`TargetModelService::snapshot`).
    pub fn snapshot(&mut self, slot: usize, kv: bool) -> Result<SlotSnapshot> {
        self.target.snapshot(self.gpu.get_mut(), slot, kv).legacy()
    }

    /// Resumes in `slot` the stream that `snapshot` closes (`TargetModelService::restore`).
    pub fn restore(&mut self, slot: usize, snapshot: &SlotSnapshot) -> Result<()> {
        self.target.restore(self.gpu.get_mut(), slot, snapshot).legacy()
    }

    /// The indexer check of the last cycle (`TargetModelService::check_indexer`).
    pub fn check_indexer(&self, slot: usize, positions: usize, rows: &[usize]) -> Result<IndexerCheck> {
        self.target.check_indexer(&self.gpu.borrow(), slot, positions, rows).legacy()
    }

    /// The final hidden state of row `t` of the last cycle, before the LM head.
    pub fn hidden(&self, t: usize) -> &[f32] {
        self.target.settled(&self.gpu.borrow()).hidden(t)
    }

    /// The logits of row `t` of the last cycle.
    pub fn logits(&self, t: usize) -> &[f32] {
        self.target.settled(&self.gpu.borrow()).logits(t)
    }

    /// The draft's inputs of the last cycle: `[row][capture][embd]`.
    pub fn captures(&self) -> &A::Buffer {
        self.target.settled(&self.gpu.borrow()).captures()
    }

    /// The experts chosen for row `t` of the last cycle at layer `il`: every other value of the target's route.
    pub fn routes(&self, il: usize, t: usize) -> Vec<u32> {
        self.target.settled(&self.gpu.borrow()).routes(il, t).iter().step_by(2).copied().collect()
    }

    /// The taps of row `t` of the last cycle: `[tap][embd]`.
    pub fn taps(&self, t: usize) -> &[f32] {
        self.target.settled(&self.gpu.borrow()).taps(t)
    }

    /// Runs one cycle on `rows` (slot, token): the rows of a slot must be consecutive, and
    /// they continue its stream in order. Returns where the time went and the greedy next
    /// token of each row that gets the head (`heads`), in order; `logits` gives their logits.
    /// A cycle that verifies a draft leaves the recurrent states as they were; `commit` then
    /// keeps the accepted rows of each slot.
    pub fn cycle(&mut self, rows: &[(usize, u32)], verify: bool, heads: Heads) -> Result<(CycleTime, Vec<u32>)> {
        let (time, tokens) = self.target.cycle(self.gpu.get_mut(), &*self.clock, rows, verify, heads).legacy()?;
        Ok((time, tokens.to_vec()))
    }

    /// Asks the system to start reading the table rows of `tokens[positions]`, which a later
    /// cycle of the stream of `tokens` will read (`TargetModelService::prefetch`).
    pub fn prefetch(&mut self, tokens: &[u32], positions: std::ops::Range<usize>) -> Result<()> {
        self.target.prefetch(tokens, positions).legacy()
    }

    /// One dispatch of the draft, which names its kernel by text, named in the profile and the skip filter by it.
    pub(crate) fn dispatch<P: Pod>(&self, cmd: &mut GpuCommands<A>, kernel: &str, binds: &[Bind<'_, A::Buffer>], params: P, launch: Launch) -> Result<()> {
        let kernel = self.names.kernel(kernel)?;
        self.gpu.borrow_mut().dispatch(cmd, GpuStep::new(Label::new("", kernel), binds, &params, launch)).legacy()
    }

    /// The expert kernels' precision (`TargetModelService::set_half_experts`).
    pub fn set_half_experts(&mut self, on: bool) {
        self.target.set_half_experts(on);
    }

    /// The rows from which the half expert kernels run on matrix tiles (`TargetModelService::set_tile_rows`).
    pub fn set_tile_rows(&mut self, rows: usize) {
        self.target.set_tile_rows(rows);
    }

    pub fn half_experts(&self) -> bool {
        self.target.half_experts()
    }

    /// The dense matrix-tile kernels' precision (`TargetModelService::set_half_dense`).
    pub fn set_half_dense(&mut self, on: bool) {
        self.target.set_half_dense(on);
    }

    pub fn half_dense(&self) -> bool {
        self.target.half_dense()
    }

    /// Leaves out the dispatches whose label contains one of `labels`: a measure of their
    /// cost, the results being wrong.
    pub fn skip(&mut self, labels: Vec<String>) {
        self.gpu.get_mut().skip((!labels.is_empty()).then(|| GpuSkipService::new(labels)));
    }

    /// The most threads a threadgroup of the draft's kernel `kernel` may have.
    pub(crate) fn max_threads(&self, kernel: &str) -> Result<usize> {
        let kernel = self.names.kernel(kernel)?;
        Ok(self.gpu.borrow_mut().max_threads(kernel).legacy()? as usize)
    }

    /// A command buffer of the main queue, timed dispatch by dispatch in profile mode.
    pub(crate) fn commands(&self) -> Result<GpuCommands<A>> {
        self.gpu.borrow_mut().commands(GpuQueue::Main).legacy()
    }

    /// Runs `cmd` and waits for it; in profile mode, its dispatches add to the profile.
    pub(crate) fn finish(&self, cmd: GpuCommands<A>) -> Result<(GpuSettled, GpuTiming)> {
        self.gpu.borrow_mut().finish(cmd).legacy()
    }

    /// The proof of the target's last wait, for the draft's host reads and writes between cycles.
    pub(crate) fn settled(&self) -> &GpuSettled {
        self.target.settled(&self.gpu.borrow()).proof()
    }

    /// Records the tokens the stream of `slot` keeps, when the recording is on: only then does `tokens` run.
    pub fn record_accept(&self, slot: usize, tokens: impl FnOnce() -> Vec<u32>) {
        if let Some(recorder) = self.gpu.borrow_mut().recorder() {
            recorder.accept(slot, &tokens());
        }
    }

    pub(crate) fn gpu(&self) -> &RefCell<GpuService<A>> {
        &self.gpu
    }

    pub(crate) fn target_file(&self) -> &'a dyn TargetFileServiceInterface {
        self.target_file
    }

    /// The target's configuration, which the draft checks its rows and head against.
    pub(crate) fn config(&self) -> &ModelConfig {
        self.target.config()
    }

    pub(crate) fn weights_service(&self) -> &'a WeightsService {
        self.weights_service
    }

    /// The token embedding row of `token`, in f32.
    pub(crate) fn embedding(&self, token: u32, out: &mut [f32]) -> Result<()> {
        self.target_file.embedding_row(token, out).legacy()
    }

    /// `y = x W^T` for the `n` rows of `x`, `W` the matrix `name` of the draft's `weights`, through the target's linear
    /// service (`TargetModelService::linear_draft`).
    pub(crate) fn linear_with<'b>(
        &self,
        cmd: &mut GpuCommands<A>,
        weights: &Weights<A>,
        name: &str,
        x: impl Into<Bind<'b, A::Buffer>>,
        y: impl Into<Bind<'b, A::Buffer>>,
        n: usize,
    ) -> Result<()>
    where
        A::Buffer: 'b,
    {
        let matrix = LinearMatrix::new(weights.matrix(name)?, &weights.codes, &weights.meta, kind(name));
        self.target.linear_draft(&mut self.gpu.borrow_mut(), cmd, matrix, x.into(), y.into(), n).legacy()
    }

    /// Keeps the first `count` rows of each slot `(slot, count)` of the last cycle, which
    /// verified a draft: the recurrent states move past them and the slot's stream ends
    /// after them. A slot of that cycle left out keeps none of its rows.
    pub fn commit(&mut self, accepted: &[(usize, usize)]) -> Result<()> {
        self.target.commit(self.gpu.get_mut(), accepted).legacy()
    }
}
