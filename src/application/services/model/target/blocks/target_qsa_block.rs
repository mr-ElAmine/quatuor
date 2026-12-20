use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuCommands;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::target_weights_types::QsaWeights;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::ATT_SIMD_GROUPS;
use crate::domain::decoding::decoding_constants::ATT_STEP;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::ATT_CHUNKS;
use crate::domain::kernel::kernel_abi_types::IDX_BLOCK;
use crate::domain::kernel::kernel_abi_types::IDX_HEADS;
use crate::domain::kernel::kernel_abi_types::IDX_TOP;
use crate::domain::kernel::kernel_abi_types::Step;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::kernel_types::ModelKernel;

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    /// A QSA layer on `n` rows, whose rows have at most `blocks` complete blocks.
    pub(super) fn qsa(&self, gpu: &mut GpuService<A>, cmd: &mut GpuCommands<A>, il: usize, qsa: &QsaWeights, n: usize, blocks: usize) -> Result<(), AppError> {
        let a = &self.a;
        self.linear(gpu, cmd, qsa.q(), &a.mixed, &a.qg, n)?;
        cmd.overlap();
        self.linear(gpu, cmd, qsa.k(), &a.mixed, &a.kx, n)?;
        cmd.overlap();
        self.linear(gpu, cmd, qsa.v(), &a.mixed, &a.vx, n)?;
        if self.indexer {
            cmd.overlap();
            self.linear(gpu, cmd, qsa.indexer().q_proj()?, &a.mixed, &a.index_qraw, n)?;
            cmd.overlap();
            self.linear(gpu, cmd, qsa.indexer().k_proj()?, &a.mixed, &a.index_kraw, n)?;
        }
        let at = &self.config.attn();
        let step = Step {
            layer: self.kind_index[il] as u32,
            layers: self.qsa_layers as u32,
            context: self.context as u32,
            eps: self.config.eps(),
            scale: 1.0 / (at.head() as f32).sqrt(),
            ..Step::default()
        };
        let binds = [
            (&a.qg).into(),
            (&a.kx).into(),
            (&a.vx).into(),
            self.weights.vector(qsa.q_norm()),
            self.weights.vector(qsa.k_norm()),
            (&self.rope).into(),
            (&a.queries).into(),
            (&self.state.keys).into(),
            (&self.state.values).into(),
            (&a.rows).into(),
        ];
        Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::QsaPrep), &binds, step, Launch::linear(n, 32 * (at.heads() + at.kv_heads())))?;
        if self.indexer {
            let binds = [
                (&a.index_qraw).into(),
                (&a.index_kraw).into(),
                self.weights.vector(qsa.indexer().q_norm()?),
                (&self.rope).into(),
                (&a.index_q).into(),
                (&self.state.index_keys).into(),
                (&a.rows).into(),
            ];
            Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::QsaIndexPrep), &binds, step, Launch::linear(n, 32 * (IDX_HEADS + 1)))?;
            let binds = [
                (&self.state.index_keys).into(),
                self.weights.vector(qsa.indexer().k_norm()?),
                (&self.rope).into(),
                (&self.state.index_blocks).into(),
                (&a.rows).into(),
            ];
            Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::QsaIndexPool), &binds, step, Launch::linear(n, 32))?;
            if blocks > IDX_TOP {
                let binds = [(&a.index_q).into(), (&self.state.index_blocks).into(), (&a.index_scores).into(), (&a.rows).into()];
                let launch = Launch::new([blocks.div_ceil(128), n, 1], [128, 1, 1], 0);
                Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::QsaIndexScore), &binds, step, launch)?;
                let binds = [(&a.index_scores).into(), (&a.index_lists).into(), (&a.rows).into()];
                Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::QsaIndexSelect), &binds, step, Launch::linear(n, 256))?;
            }
        }
        // The positions of the longest row, in chunks of whole steps: no more chunks than it
        // has steps, nor than ATT_SIMD_GROUPS asks. A single chunk writes the attention itself.
        let positions = (blocks * IDX_BLOCK + IDX_BLOCK).min(IDX_TOP * IDX_BLOCK + IDX_BLOCK - 1);
        let chunks = positions.div_ceil(ATT_STEP).min(ATT_CHUNKS).min(ATT_SIMD_GROUPS.div_ceil(at.kv_heads() * n));
        let step = Step { width: chunks as u32, ..step };
        let binds = [
            (&a.queries).into(),
            (&self.state.keys).into(),
            (&self.state.values).into(),
            (&a.attn_part).into(),
            (&a.attn_ml).into(),
            (&a.rows).into(),
            (&a.index_lists).into(),
            (&a.qg).into(),
            (&a.attn).into(),
        ];
        Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::QsaAttend), &binds, step, Launch::new([at.kv_heads(), n, chunks], [32, 1, 1], 0))?;
        if chunks > 1 {
            let binds = [(&a.attn_part).into(), (&a.attn_ml).into(), (&a.qg).into(), (&a.attn).into()];
            Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::QsaCombine), &binds, step, Launch::new([at.heads(), n, 1], [32, 1, 1], 0))?;
        }
        self.linear(gpu, cmd, qsa.output(), &a.attn, &a.out, n)
    }
}
