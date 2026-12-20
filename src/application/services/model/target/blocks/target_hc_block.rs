use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuCommands;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::target_weights_types::HcWeights;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::Step;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::kernel_types::ModelKernel;

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    /// The hyper-connection mixer: the block input `mixed` and, in `lo`, the inject weights.
    pub(crate) fn hc_mix(&self, gpu: &mut GpuService<A>, cmd: &mut GpuCommands<A>, hc: &HcWeights, n: usize) -> Result<(), AppError> {
        let a = &self.a;
        let c = &self.config;
        let step = Step { eps: c.eps(), ..Step::default() };
        let binds = [(&a.res).into(), self.weights.vector(hc.norm()), (&a.xn).into()];
        Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::HcNorm), &binds, step, Launch::new([c.streams(), n, 1], [256, 1, 1], 0))?;
        self.linear(gpu, cmd, hc.down(), &a.xn, &a.lo, n)?;
        let d = hc.down().matrix();
        let scale = 1.0 / c.streams() as f32;
        let step = Step { width: d.rows() as u32, rank: c.hc_rank() as u32, scale, ..Step::default() };
        Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::HcAct), &[(&a.lo).into(), (&a.act).into()], step, Launch::linear(n, c.hc_rank()))?;
        self.linear(gpu, cmd, hc.up(), &a.act, &a.gate, n)?;
        let binds = [(&a.xn).into(), (&a.gate).into(), (&a.mixed).into(), (&a.mixed_h).into()];
        Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::HcMix), &binds, step, Launch::new([c.embd() / 256, n, 1], [256, 1, 1], 0))
    }

    /// Adds the block output to the streams, with the inject weights of the mixer `hc`.
    pub(crate) fn combine(&self, gpu: &mut GpuService<A>, cmd: &mut GpuCommands<A>, hc: &HcWeights, ffn: bool, n: usize) -> Result<(), AppError> {
        let a = &self.a;
        let c = &self.config;
        let d = hc.down().matrix();
        let step = Step { width: d.rows() as u32, rank: c.hc_rank() as u32, scale: 1.0 / c.streams() as f32, ..Step::default() };
        let (kernel, out) = if ffn { (ModelKernel::HcCombineShared, &a.moe) } else { (ModelKernel::HcCombine, &a.out) };
        let binds = [(&a.res).into(), out.into(), (&a.lo).into(), (&a.shared).into(), (&a.shared_gate).into()];
        Self::labelled(gpu, cmd, Kernel::Model(kernel), &binds, step, Launch::new([c.embd() / 256, n, 1], [256, 1, 1], 0))
    }
}
