use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;

/// The host views of the target (`TargetModelService::settled`): the last cycle's outputs, the draft's inputs and each
/// slot's history, read under the proof of the target's last wait. They borrow the target, so no target work encodes
/// while they live.
pub struct TargetViews<'v, 'g, A: GpuInfrastructureInterface> {
    pub(super) target: &'v TargetModelService<'v, A>,
    pub(super) gpu: &'g GpuService<A>,
}
