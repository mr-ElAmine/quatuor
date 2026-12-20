use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuCommands;
use crate::application::services::model::target::target_error_code::TARGET_PLE_FAILED;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::target_weights_types::PleWeights;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::Step;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::kernel_types::ModelKernel;

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    pub(crate) fn ple(
        &self,
        gpu: &mut GpuService<A>,
        cmd: &mut GpuCommands<A>,
        ple: &PleWeights,
        n: usize,
        groups: usize,
        verify: u32,
    ) -> Result<(), AppError> {
        let a = &self.a;
        self.linear(gpu, cmd, ple.key(), &a.emb, &a.ple_key, n)?;
        self.linear(gpu, cmd, ple.value(), &a.emb, &a.ple_value, n)?;
        let (norm_key, norm_query, norm_conv) =
            (self.weights.vector(ple.norm_key()), self.weights.vector(ple.norm_query()), self.weights.vector(ple.norm_conv()));
        // Every row at once: the normalized rows first, which the convolution of the later rows
        // reads; then the history moves past the cycle's rows, unless it verifies a draft.
        let step = Step { width: groups as u32, eps: self.config.eps(), ..Step::default() };
        let launch = Launch::new([self.config.streams(), n, 1], [256, 1, 1], 0);
        let binds = [(&a.ple_key).into(), (&a.ple_value).into(), (&a.res).into(), norm_key, norm_query, norm_conv, (&a.ple_stash).into()];
        Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::PleNorm), &binds, step, launch).or_fail(TARGET_PLE_FAILED, || "PLE".to_owned())?;
        let binds = [
            (&a.ple_key).into(),
            (&a.ple_value).into(),
            (&a.res).into(),
            norm_key,
            norm_query,
            norm_conv,
            self.weights.vector(ple.conv()),
            (&self.state.ple).into(),
            (&a.groups).into(),
            (&a.ple_stash).into(),
        ];
        Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::PleApply), &binds, step, launch).or_fail(TARGET_PLE_FAILED, || "PLE".to_owned())?;
        if verify == 0 {
            let binds = [(&self.state.ple).into(), (&a.ple_stash).into(), (&a.groups).into()];
            let width = self.config.streams() * self.config.embd();
            Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::PleCommit), &binds, Step::default(), Launch::new([width / 256, groups, 1], [256, 1, 1], 0))?;
        }
        Ok(())
    }
}
