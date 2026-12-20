use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuCommands;
use crate::application::services::model::draft::draft_model_service::DraftModelService;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::{GpuStep, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::{DraftStep, Step};
use crate::domain::kernel::kernel_types::{DraftKernel, Kernel, ModelKernel};
use crate::domain::kernel::label_types::Label;

impl<A: GpuInfrastructureInterface> DraftModelService<'_, A> {
    /// One draft layer on the `n` block rows of `h`.
    pub(super) fn layer(
        &self,
        gpu: &mut GpuService<A>,
        target: &TargetModelService<'_, A>,
        cmd: &mut GpuCommands<A>,
        l: usize,
        n: usize,
    ) -> Result<(), AppError> {
        let c = &self.config;
        let layer = &self.weights.layers[l];
        let step = DraftStep { layer: l as u32, ..self.step() };

        let conv = Launch::new([c.embd() / 256, n, 1], [256, 1, 1], 0);
        // Attention, between the two sides of its convolution.
        Self::dispatch(
            gpu,
            cmd,
            DraftKernel::DraftNorm,
            &[(&self.h).into(), self.weights.vector(layer.input_norm), (&self.hn).into()],
            step,
            Launch::linear(n, 256),
        )?;
        self.linear(gpu, target, cmd, layer.attention, &self.hn, &self.dynamic, n)?;
        let base = self.weights.vector(layer.attention_base);
        Self::dispatch(gpu, cmd, DraftKernel::DynConv, &[(&self.hn).into(), (&self.dynamic).into(), base, (&self.xa).into()], step, conv)?;

        self.linear(gpu, target, cmd, layer.q, &self.xa, &self.q, n)?;
        self.linear(gpu, target, cmd, layer.k, &self.xa, &self.kb, n)?;
        self.linear(gpu, target, cmd, layer.v, &self.xa, &self.vb, n)?;
        let mut heads = |x: &A::Buffer, norm: usize, heads: usize, stride: usize| -> Result<(), AppError> {
            let step = DraftStep { heads: heads as u32, stride: stride as u32, ..step };
            let binds = [x.into(), self.weights.vector(norm), (&self.rope).into(), (&self.rows).into()];
            Self::dispatch(gpu, cmd, DraftKernel::HeadNormRope, &binds, step, Launch::new([n, heads, 1], [32, 1, 1], 0))
        };
        heads(&self.q, layer.q_norm, c.heads(), c.heads() * c.head())?;
        heads(&self.kb, layer.k_norm, c.kv_heads(), c.kv_heads() * c.head())?;
        let binds =
            [(&self.q).into(), (&self.kb).into(), (&self.vb).into(), (&self.keys).into(), (&self.values).into(), (&self.rows).into(), (&self.att).into()];
        Self::dispatch(gpu, cmd, DraftKernel::DraftAttend, &binds, step, Launch::new([n, c.kv_heads(), 1], [32 * c.heads() / c.kv_heads(), 1, 1], 0))?;
        self.linear(gpu, target, cmd, layer.o, &self.att, &self.ao, n)?;
        let finish = DraftStep { side: 1, accumulate: 1, ..step };
        Self::dispatch(gpu, cmd, DraftKernel::DynConv, &[(&self.ao).into(), (&self.dynamic).into(), base, (&self.h).into()], finish, conv)?;
        // The MLP, between the two sides of its convolution.
        Self::dispatch(
            gpu,
            cmd,
            DraftKernel::DraftNorm,
            &[(&self.h).into(), self.weights.vector(layer.post_norm), (&self.hn).into()],
            step,
            Launch::linear(n, 256),
        )?;
        self.linear(gpu, target, cmd, layer.mlp, &self.hn, &self.dynamic, n)?;
        let base = self.weights.vector(layer.mlp_base);
        Self::dispatch(gpu, cmd, DraftKernel::DynConv, &[(&self.hn).into(), (&self.dynamic).into(), base, (&self.xa).into()], step, conv)?;
        self.linear(gpu, target, cmd, layer.gate, &self.xa, &self.gate, n)?;
        self.linear(gpu, target, cmd, layer.up, &self.xa, &self.up, n)?;
        let total = n * c.ffn();
        let silu = Step { width: total as u32, ..Step::default() };
        gpu.dispatch(
            cmd,
            GpuStep::new(
                Label::kernel(Kernel::Model(ModelKernel::SiluMul)),
                &[(&self.gate).into(), (&self.up).into()],
                &silu,
                Launch::linear(total.div_ceil(256), 256),
            ),
        )?;
        self.linear(gpu, target, cmd, layer.down, &self.gate, &self.ao, n)?;
        Self::dispatch(gpu, cmd, DraftKernel::DynConv, &[(&self.ao).into(), (&self.dynamic).into(), base, (&self.h).into()], finish, conv)
    }
}
