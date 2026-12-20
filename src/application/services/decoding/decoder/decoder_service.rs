use std::sync::Arc;

use crate::application::services::decoding::decoder::decoder_error_code::DECODER_DRAFT_MISSING;
use crate::application::services::infrastructure::gpu::gpu_profile_service::{GpuProfileService, ProfileTotals};
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuSettled;
use crate::application::services::infrastructure::gpu::gpu_skip_service::GpuSkipService;
use crate::application::services::model::draft::draft_model_service::DraftModelService;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::PROFILED_DISPATCHES;
use crate::domain::decoding::decoding_types::{CycleTime, DecoderSnapshot, Heads};
use crate::domain::decoding::draft_types::Proposal;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;
use crate::domain::lab::lab_types::IndexerCheck;

pub struct DecoderService<'a, A: GpuInfrastructureInterface> {
    gpu: GpuService<A>,
    target: TargetModelService<'a, A>,
    draft: Option<DraftModelService<'a, A>>,
    clock: Arc<dyn ClockServiceInterface>,
}

impl<'a, A: GpuInfrastructureInterface> DecoderService<'a, A> {
    pub fn new(gpu: GpuService<A>, target: TargetModelService<'a, A>, clock: Arc<dyn ClockServiceInterface>) -> Self {
        Self { gpu, target, draft: None, clock }
    }

    pub fn attach(&mut self, draft: DraftModelService<'a, A>) -> usize {
        let bytes = draft.weight_bytes(&self.gpu);
        self.draft = Some(draft);
        bytes
    }

    pub fn loading(&self) -> (&GpuService<A>, &GpuSettled) {
        (&self.gpu, self.target.settled(&self.gpu).proof())
    }

    /// Starts or stops the profile mode; stopping returns the GPU time per label.
    pub fn profile(&mut self, on: bool) -> Option<ProfileTotals> {
        let profile = on.then(|| GpuProfileService::new(Arc::clone(&self.clock), PROFILED_DISPATCHES));
        self.gpu.profile(profile).map(GpuProfileService::totals)
    }

    pub fn weight_bytes(&self) -> usize {
        self.target.weight_bytes(&self.gpu)
    }

    /// The indexer check of the last cycle (`TargetModelService::check_indexer`).
    pub fn check_indexer(&self, slot: usize, positions: usize, rows: &[usize]) -> Result<IndexerCheck, AppError> {
        self.target.check_indexer(&self.gpu, slot, positions, rows)
    }

    /// The final hidden state of row `t` of the last cycle, before the LM head.
    pub fn hidden(&self, t: usize) -> &[f32] {
        self.target.settled(&self.gpu).hidden(t)
    }

    /// The logits of row `t` of the last cycle.
    pub fn logits(&self, t: usize) -> &[f32] {
        self.target.settled(&self.gpu).logits(t)
    }

    /// The experts chosen for row `t` of the last cycle at layer `il`: every other value of the target's route.
    pub fn routes(&self, il: usize, t: usize) -> impl Iterator<Item = u32> + '_ {
        self.target.settled(&self.gpu).routes(il, t).iter().step_by(2).copied()
    }

    /// The taps of row `t` of the last cycle: `[tap][embd]`.
    pub fn taps(&self, t: usize) -> &[f32] {
        self.target.settled(&self.gpu).taps(t)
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
        self.gpu.skip((!labels.is_empty()).then(|| GpuSkipService::new(labels)));
    }
}

impl<A: GpuInfrastructureInterface> DecoderServiceInterface for DecoderService<'_, A> {
    fn cycle(&mut self, rows: &[(usize, u32)], verify: bool, heads: Heads) -> Result<(CycleTime, &[u32]), AppError> {
        self.target.cycle(&mut self.gpu, &*self.clock, rows, verify, heads)
    }

    fn commit(&mut self, accepted: &[(usize, usize)]) -> Result<(), AppError> {
        self.target.commit(&mut self.gpu, accepted)
    }

    fn propose(&mut self, requests: &[(usize, u32)]) -> Result<&[Proposal], AppError> {
        self.draft.as_mut().or_fail(DECODER_DRAFT_MISSING, || String::from("a speculative cycle needs a draft"))?.propose(&mut self.gpu, &self.target, requests)
    }

    fn ingest(&mut self, entries: &[(usize, usize, usize)]) -> Result<(), AppError> {
        if let Some(draft) = &mut self.draft {
            draft.ingest(&mut self.gpu, &self.target, entries)?;
        }
        Ok(())
    }

    fn reset(&mut self, slot: usize) -> Result<(), AppError> {
        self.target.reset(&mut self.gpu, slot)?;
        if let Some(draft) = &mut self.draft {
            draft.reset(slot);
        }
        Ok(())
    }

    fn snapshot(&mut self, slot: usize, kv: bool) -> Result<DecoderSnapshot, AppError> {
        let target = self.target.snapshot(&mut self.gpu, slot, kv)?;
        let draft = self.draft.as_ref().map(|draft| draft.snapshot(&self.gpu, self.target.settled(&self.gpu).proof(), slot, kv));
        Ok(DecoderSnapshot::new(target, draft))
    }

    fn restore(&mut self, slot: usize, state: &DecoderSnapshot) -> Result<(), AppError> {
        self.target.restore(&mut self.gpu, slot, state.target())?;
        if let (Some(draft), Some(snapshot)) = (&mut self.draft, state.draft()) {
            draft.restore(&self.gpu, self.target.settled(&self.gpu).proof(), slot, snapshot);
        }
        Ok(())
    }

    fn history(&self, slot: usize) -> &[u32] {
        self.target.settled(&self.gpu).history(slot)
    }

    fn prefetch(&mut self, tokens: &[u32], positions: std::ops::Range<usize>) -> Result<(), AppError> {
        self.target.prefetch(tokens, positions)
    }

    fn record_accept(&mut self, slot: usize, tokens: &[u32]) {
        if let Some(recorder) = self.gpu.recorder() {
            recorder.accept(slot, tokens);
        }
    }
}
