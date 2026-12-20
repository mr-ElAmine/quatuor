use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuCommands;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::target_weights_types::GdnWeights;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::GDN_THREADS;
use crate::domain::decoding::decoding_constants::VERIFY_ROWS;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::Step;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::kernel_types::ModelKernel;

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    /// Byte offsets of GDN layer `k`'s rows in `qkvz`, `ba` and `co`: its own place in a
    /// verify cycle, the shared one otherwise.
    fn gdn_rows(&self, k: usize, verify: u32) -> (usize, usize, usize) {
        let g = &self.config.gdn();
        let rows = k * VERIFY_ROWS * 4 * verify as usize;
        (rows * (g.conv_dim() + g.value_dim()), rows * 2 * g.value_heads(), rows * g.conv_dim())
    }

    pub(super) fn gdn(
        &self,
        gpu: &mut GpuService<A>,
        cmd: &mut GpuCommands<A>,
        il: usize,
        gdn: &GdnWeights,
        n: usize,
        groups: usize,
        verify: u32,
    ) -> Result<(), AppError> {
        let a = &self.a;
        let k = self.kind_index[il];
        let (at_qkvz, at_ba, at_co) = self.gdn_rows(k, verify);
        let (qkvz, ba, co) = (Bind::new(&a.qkvz, at_qkvz), Bind::new(&a.ba, at_ba), Bind::new(&a.co, at_co));
        self.linear(gpu, cmd, gdn.qkv_gate(), &a.mixed, qkvz, n)?;
        cmd.overlap();
        self.linear(gpu, cmd, gdn.beta_alpha(), &a.mixed, ba, n)?;
        let g = &self.config.gdn();
        let step =
            Step { layer: k as u32, layers: self.gdn_layers as u32, eps: self.config.eps(), scale: 1.0 / (g.head() as f32).sqrt(), verify, ..Step::default() };
        let binds = [qkvz, self.weights.vector(gdn.conv()), (&self.state.conv).into(), co, (&a.groups).into()];
        Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::GdnConv), &binds, step, Launch::new([g.conv_dim() / 256, groups, 1], [256, 1, 1], 0))?;
        let (gd, qk) = ((&a.gdn_gd).into(), (&a.gdn_qk).into());
        let binds = [co, ba, self.weights.vector(gdn.dt_bias()), self.weights.vector(gdn.a()), gd, qk];
        Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::GdnPrep), &binds, step, Launch::linear(n, 32 * g.key_heads()))?;
        let binds = [co, gd, qk, (&self.state.ssm).into(), (&a.gdn_y).into(), (&a.groups).into()];
        Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::GdnStep), &binds, step, Launch::new([g.value_heads(), groups, 1], [GDN_THREADS, 1, 1], 0))?;
        let binds = [qkvz, self.weights.vector(gdn.norm()), (&a.gdn_y).into()];
        Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::GdnGate), &binds, step, Launch::new([n, g.value_heads(), 1], [32, 1, 1], 0))?;
        self.linear(gpu, cmd, gdn.out(), &a.gdn_y, &a.out, n)
    }
}
