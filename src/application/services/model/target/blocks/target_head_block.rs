use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::target_views_types::TargetViews;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    /// The one host entry: the views of the target under the proof of its last wait, which the cycle, the commit,
    /// `reset`, `snapshot` and `restore` take first. A commit that the GPU may still run writes only the recurrent and
    /// PLE states, which no view reads, so the views add no wait, as V1: the draft binds the captures and the scheduler
    /// reads the histories while it runs.
    pub(crate) fn settled<'g>(&self, gpu: &'g GpuService<A>) -> TargetViews<'_, 'g, A> {
        TargetViews { target: self, gpu }
    }
}
