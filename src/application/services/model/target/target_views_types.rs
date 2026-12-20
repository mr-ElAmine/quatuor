use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuSettled;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;

/// The host views of the target (`TargetModelService::settled`): the last cycle's outputs, the draft's inputs and each
/// slot's history, read under the proof of the target's last wait. They borrow the target, so no target work encodes
/// while they live.
pub struct TargetViews<'v, 'g, A: GpuInfrastructureInterface> {
    pub(super) target: &'v TargetModelService<'v, A>,
    pub(super) gpu: &'g GpuService<A>,
}

impl<'v, A: GpuInfrastructureInterface> TargetViews<'v, '_, A> {
    /// The final hidden state of row `t` of the last cycle, before the LM head.
    pub(crate) fn hidden(&self, t: usize) -> &'v [f32] {
        let target = self.target;
        let e = target.config.embd();
        &self.gpu.read::<f32>(&target.a.mixed, &target.settled)[t * e..(t + 1) * e]
    }

    /// The logits of row `t` of the last cycle.
    pub(crate) fn logits(&self, t: usize) -> &'v [f32] {
        let target = self.target;
        let v = target.config.vocab();
        &self.gpu.read::<f32>(&target.a.logits, &target.settled)[t * v..(t + 1) * v]
    }

    /// The draft's inputs of the last cycle: `[row][capture][embd]`.
    pub(crate) fn captures(&self) -> &'v A::Buffer {
        &self.target.a.captures
    }

    /// The route of row `t` of the last cycle at layer `il`: each chosen expert, then its weight's bits.
    pub(crate) fn routes(&self, il: usize, t: usize) -> &'v [u32] {
        let target = self.target;
        let used = target.config.moe().used();
        let all = self.gpu.read::<u32>(&target.a.route, &target.settled);
        let at = (il * MAX_ROWS + t) * used * 2;
        &all[at..at + 2 * used]
    }

    /// The taps of row `t` of the last cycle: `[tap][embd]`.
    pub(crate) fn taps(&self, t: usize) -> &'v [f32] {
        let target = self.target;
        let n = target.taps.len().max(1) * target.config.embd();
        &self.gpu.read::<f32>(&target.a.taps, &target.settled)[t * n..(t + 1) * n]
    }

    /// The tokens of `slot`'s stream so far.
    pub(crate) fn history(&self, slot: usize) -> &'v [u32] {
        &self.target.history[slot]
    }

    /// The proof of the target's last wait. The draft reads and writes its own buffers under it until it leaves
    /// `src/legacy/` (S11).
    pub(crate) fn proof(&self) -> &'v GpuSettled {
        &self.target.settled
    }
}
