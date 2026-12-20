use std::fmt::Arguments;

use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuCommands;
use crate::application::services::model::linear::linear_types::LinearMatrix;
use crate::application::services::model::target::target_error_code::TARGET_KERNEL_MISSING;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::target_weights_types::TargetMatrix;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::gpu::gpu_types::GpuStep;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::Step;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::label_types::Label;

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    /// One dispatch of a kernel that takes a `Step`, named in the profile and the skip filter by its kernel alone. The
    /// column kernels, which take `ColumnParams` and are named by a part too, dispatch through `GpuService` directly,
    /// as the linear service's do.
    pub(super) fn labelled(
        gpu: &mut GpuService<A>,
        cmd: &mut GpuCommands<A>,
        kernel: Kernel,
        binds: &[Bind<'_, A::Buffer>],
        step: Step,
        launch: Launch,
    ) -> Result<(), AppError> {
        gpu.dispatch(cmd, GpuStep::new(Label::new("", kernel), binds, &step, launch))
    }

    /// `value`, or V1's failure on a kernel that the library does not hold, which V1 looked up by the name `name`
    /// renders: a half expert kernel of a format that is not an iq format, or a glu kernel of more than 8 rows. The
    /// name is rendered only on failure.
    pub(super) fn held<T>(value: Option<T>, name: Arguments<'_>) -> Result<T, AppError> {
        value.or_fail(TARGET_KERNEL_MISSING, || format!("no kernel named {name}"))
    }

    /// `y = x W^T` for the `n` rows of `x`, `W` a matrix of the trunk's or the head's tables.
    pub(super) fn linear<'b>(
        &self,
        gpu: &mut GpuService<A>,
        cmd: &mut GpuCommands<A>,
        matrix: TargetMatrix,
        x: impl Into<Bind<'b, A::Buffer>>,
        y: impl Into<Bind<'b, A::Buffer>>,
        n: usize,
    ) -> Result<(), AppError>
    where
        A::Buffer: 'b,
    {
        self.linear.encode(gpu, cmd, self.weights.linear(matrix), x.into(), y.into(), n, &self.a.none)
    }

    /// `y = x W^T` for the `n` rows of `x`, `W` a matrix of the draft, in the target's linear mode (`half_dense`): the
    /// draft uses the same dense kernels as the target.
    pub(crate) fn linear_draft(
        &self,
        gpu: &mut GpuService<A>,
        cmd: &mut GpuCommands<A>,
        matrix: LinearMatrix<'_, A::Buffer>,
        x: Bind<'_, A::Buffer>,
        y: Bind<'_, A::Buffer>,
        n: usize,
    ) -> Result<(), AppError> {
        self.linear.encode(gpu, cmd, matrix, x, y, n, &self.a.none)
    }
}
