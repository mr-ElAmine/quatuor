use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuCommands;
use crate::application::services::model::draft::draft_error_code::DRAFT_CACHE_FULL;
use crate::application::services::model::draft::draft_model_service::DraftModelService;
use crate::application::services::model::draft::draft_weights_types::DraftMatrix;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::{Bind, GpuStep, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::DraftStep;
use crate::domain::kernel::kernel_types::{DraftKernel, Kernel};
use crate::domain::kernel::label_types::Label;

impl<A: GpuInfrastructureInterface> DraftModelService<'_, A> {
    pub(super) fn step(&self) -> DraftStep {
        DraftStep {
            layers: self.config.layers() as u32,
            context: self.cache_rows as u32,
            window: self.config.window() as u32,
            eps: self.config.eps(),
            scale: 1.0 / (self.config.head() as f32).sqrt(),
            ..DraftStep::default()
        }
    }

    pub(super) fn dispatch(
        gpu: &mut GpuService<A>,
        cmd: &mut GpuCommands<A>,
        kernel: DraftKernel,
        binds: &[Bind<'_, A::Buffer>],
        params: DraftStep,
        launch: Launch,
    ) -> Result<(), AppError> {
        gpu.dispatch(cmd, GpuStep::new(Label::kernel(Kernel::Draft(kernel)), binds, &params, launch))
    }

    pub(super) fn linear<'b>(
        &self,
        gpu: &mut GpuService<A>,
        target: &TargetModelService<'_, A>,
        cmd: &mut GpuCommands<A>,
        matrix: DraftMatrix,
        x: impl Into<Bind<'b, A::Buffer>>,
        y: impl Into<Bind<'b, A::Buffer>>,
        n: usize,
    ) -> Result<(), AppError>
    where
        A::Buffer: 'b,
    {
        target.linear_draft(gpu, cmd, self.weights.matrix(matrix), x.into(), y.into(), n)
    }

    pub(super) fn check_space(filled: usize, count: usize, context: usize, slot: usize) -> Result<(), AppError> {
        if count > context.saturating_sub(filled) {
            return Err(AppError::new(DRAFT_CACHE_FULL, format!("the draft's cache of slot {slot} is full")));
        }
        Ok(())
    }
}
