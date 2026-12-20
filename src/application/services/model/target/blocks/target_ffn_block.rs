use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuCommands;
use crate::application::services::model::target::target_model_service::TargetModelService;
use crate::application::services::model::target::target_weights_types::FfnWeights;
use crate::application::services::model::weights::weights_types::WeightMatrix;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::GROUPED_ROWS;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_constants::WIDE_ROWS;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::gpu::gpu_types::GpuStep;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::ColumnParams;
use crate::domain::kernel::kernel_abi_types::GROUP_SLICE;
use crate::domain::kernel::kernel_abi_types::Step;
use crate::domain::kernel::kernel_abi_types::TILE_PAIRS;
use crate::domain::kernel::kernel_format_types::ColumnRows;
use crate::domain::kernel::kernel_format_types::ExpertBatch;
use crate::domain::kernel::kernel_format_types::ExpertPart;
use crate::domain::kernel::kernel_types::ColumnKernel;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::kernel_types::ModelKernel;
use crate::domain::kernel::label_types::Label;

impl<A: GpuInfrastructureInterface> TargetModelService<'_, A> {
    pub(crate) fn ffn(&self, gpu: &mut GpuService<A>, cmd: &mut GpuCommands<A>, il: usize, ffn: &FfnWeights, n: usize) -> Result<(), AppError> {
        let a = &self.a;
        let used = self.config.moe().used();
        self.linear(gpu, cmd, ffn.gate_inp(), &a.mixed, &a.router, n)?;
        // The shared expert depends on `mixed` alone: it runs alongside the routed experts.
        let activate = self.shared_gate_up(gpu, cmd, ffn, n)?;
        // Each layer keeps its routes for the cycle: `routes` reads them afterwards.
        let route = Bind::new(&a.route, il * MAX_ROWS * used * 2 * 4);
        let binds = [(&a.router).into(), (&a.mixed).into(), self.weights.vector(ffn.gate_inp_shexp()), route, (&a.shared_gate).into()];
        Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::MoeRoute), &binds, Step::default(), Launch::linear(n, 256))?;
        if let Some(total) = activate {
            cmd.overlap();
            let step = Step { width: total as u32, ..Step::default() };
            Self::labelled(
                gpu,
                cmd,
                Kernel::Model(ModelKernel::SiluMul),
                &[(&a.shared_h).into(), (&a.shared_u).into()],
                step,
                Launch::linear(total.div_ceil(256), 256),
            )?;
        }

        let (gate, up, down) = (ffn.gate_exps().matrix(), ffn.up_exps().matrix(), ffn.down_exps().matrix());
        let params = |m: &WeightMatrix| ColumnParams {
            in_dim: m.columns() as u32,
            out_dim: m.rows() as u32,
            rows: 1,
            in_stride: m.columns() as u32,
            out_stride: m.rows() as u32,
            expert_words: m.words() as u32,
            expert_meta: m.scales() as u32,
            used: used as u32,
        };
        let ((gc, gm), (uc, um), (dc, dm)) = (self.weights.codes(ffn.gate_exps()), self.weights.codes(ffn.up_exps()), self.weights.codes(ffn.down_exps()));
        let (x, mid) = if self.half_experts { (&a.mixed_h, &a.experts_h) } else { (&a.mixed, &a.experts) };
        let shared_down = |gpu: &mut GpuService<A>, cmd: &mut GpuCommands<A>| {
            cmd.overlap();
            self.linear(gpu, cmd, ffn.down_shexp(), &a.shared_h, &a.shared, n)
        };
        if n >= GROUPED_ROWS {
            // Rows that share an expert share the decoding of its weights.
            let pairs = n * used;
            let step = Step { width: pairs as u32, ..Step::default() };
            let slices = Launch::new([pairs.div_ceil(GROUP_SLICE), 1, 1], [GROUP_SLICE, 1, 1], 0);
            let (counts, base, ranks) = ((&a.group_counts).into(), (&a.group_base).into(), (&a.group_ranks).into());
            Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::MoeCount), &[route, counts, ranks], step, slices)?;
            let tiles = (&a.group_tiles).into();
            Self::labelled(
                gpu,
                cmd,
                Kernel::Model(ModelKernel::MoeScan),
                &[counts, base, (&a.plan).into(), tiles],
                step,
                Launch::linear(1, self.config.moe().experts()),
            )?;
            Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::MoePlace), &[route, base, ranks, (&a.plan).into()], step, slices)?;
            shared_down(gpu, cmd)?;
            let most = pairs.min(self.config.moe().experts());
            // Several pairs per expert: tiles of pairs of one expert multiply them.
            let staged =
                |m: &WeightMatrix| self.half_experts && n >= self.tile_rows && m.format().expert_half().is_some() && m.padded_rows().is_multiple_of(128);
            // The tiles of a few pairs multiply them one by one (`expert_thin_*`), alongside.
            let stage = |gpu: &mut GpuService<A>,
                         cmd: &mut GpuCommands<A>,
                         m: &WeightMatrix,
                         (codes, meta): (Bind<'_, A::Buffer>, Bind<'_, A::Buffer>),
                         part: ExpertPart,
                         x: Bind<'_, A::Buffer>,
                         out: Bind<'_, A::Buffer>| {
                let launch = Launch::new([m.padded_rows() / 128, pairs / TILE_PAIRS + most, 1], [128, 1, 1], 0);
                let binds = [codes, meta, x, out, (&a.plan).into(), route, (&a.experts).into(), tiles];
                let format = Self::held(m.format().expert_half(), format_args!("expert_stage_{part}_{}", m.format()))?;
                let label = match part {
                    ExpertPart::Gate => "experts gate",
                    ExpertPart::Up => "experts up",
                    ExpertPart::Down => "experts down",
                };
                gpu.dispatch(cmd, GpuStep::new(Label::new(label, Kernel::Column(ColumnKernel::ExpertStage(part, format))), &binds, &params(m), launch))?;
                cmd.overlap();
                gpu.dispatch(cmd, GpuStep::new(Label::new(label, Kernel::Column(ColumnKernel::ExpertThin(part, format))), &binds, &params(m), launch))
            };
            let (batch, wide) = if n >= WIDE_ROWS { (8, ExpertBatch::B8) } else { (4, ExpertBatch::B4) };
            if staged(&gate) {
                stage(gpu, cmd, &gate, (gc, gm), ExpertPart::Gate, x.into(), (&a.experts).into())?;
                stage(gpu, cmd, &up, (uc, um), ExpertPart::Up, x.into(), (&a.experts_h).into())?;
            } else {
                let sgs = (gate.columns() / 256).min(4);
                let binds = [gc, gm, uc, um, x.into(), mid.into(), (&a.plan).into()];
                let launch = Launch::new([gate.padded_rows() / 32, most, 1], [32 * sgs, 1, 1], sgs * batch * 2 * 32 * 4);
                let kernel = if self.half_experts {
                    ColumnKernel::ExpertGluGroupedHalf(
                        Self::held(gate.format().expert_half(), format_args!("expert_glu_grouped_h_{}{wide}", gate.format()))?,
                        wide,
                    )
                } else {
                    ColumnKernel::ExpertGluGrouped(gate.format(), wide)
                };
                gpu.dispatch(cmd, GpuStep::new(Label::new("experts gate+up", Kernel::Column(kernel)), &binds, &params(&gate), launch))?;
            }
            if staged(&down) {
                stage(gpu, cmd, &down, (dc, dm), ExpertPart::Down, mid.into(), (&a.parts).into())?;
            } else {
                let sgs = (down.columns() / 256).min(4);
                let binds = [dc, dm, mid.into(), (&a.parts).into(), route, (&a.plan).into()];
                let launch = Launch::new([down.padded_rows() / 32, most, 1], [32 * sgs, 1, 1], sgs * batch * 32 * 4);
                let kernel = if self.half_experts {
                    ColumnKernel::ExpertDownGroupedHalf(
                        Self::held(down.format().expert_half(), format_args!("expert_down_grouped_h_{}{wide}", down.format()))?,
                        wide,
                    )
                } else {
                    ColumnKernel::ExpertDownGrouped(down.format(), wide)
                };
                gpu.dispatch(cmd, GpuStep::new(Label::new("experts down", Kernel::Column(kernel)), &binds, &params(&down), launch))?;
            }
            let launch = Launch::new([self.config.embd() / 256, n, 1], [256, 1, 1], 0);
            Self::labelled(gpu, cmd, Kernel::Model(ModelKernel::MoeSum), &[(&a.parts).into(), (&a.moe).into()], Step::default(), launch)
        } else {
            let sgs = (gate.columns() / 256).min(4);
            let binds = [gc, gm, uc, um, x.into(), mid.into(), route];
            let launch = Launch::new([gate.padded_rows() / 32, n * used, 1], [32 * sgs, 1, 1], sgs * 2 * 32 * 4);
            let kernel = if self.half_experts {
                ColumnKernel::ExpertGluHalf(Self::held(gate.format().expert_half(), format_args!("expert_glu_h_{}", gate.format()))?)
            } else {
                ColumnKernel::ExpertGlu(gate.format())
            };
            gpu.dispatch(cmd, GpuStep::new(Label::new("experts gate+up", Kernel::Column(kernel)), &binds, &params(&gate), launch))?;
            shared_down(gpu, cmd)?;
            let binds = [dc, dm, mid.into(), (&a.moe).into(), route];
            let launch = Launch::new([down.padded_rows() / 32, n, 1], [32 * used, 1, 1], used * 32 * 4);
            let kernel = if self.half_experts {
                ColumnKernel::ExpertDownHalf(Self::held(down.format().expert_half(), format_args!("expert_down_h_{}", down.format()))?)
            } else {
                ColumnKernel::ExpertDown(down.format())
            };
            gpu.dispatch(cmd, GpuStep::new(Label::new("experts down", Kernel::Column(kernel)), &binds, &params(&down), launch))
        }
    }

    /// The shared expert's gate and up projections, encoded to run alongside the dispatch
    /// before them. The fused kernel applies silu(gate) * up itself; the tiled path returns
    /// the number of values that `silu_mul` must still combine.
    fn shared_gate_up(&self, gpu: &mut GpuService<A>, cmd: &mut GpuCommands<A>, ffn: &FfnWeights, n: usize) -> Result<Option<usize>, AppError> {
        let a = &self.a;
        let sg = ffn.gate_shexp().matrix();
        if n > 4 && sg.format().frag().is_some() {
            cmd.overlap();
            self.linear(gpu, cmd, ffn.gate_shexp(), &a.mixed, &a.shared_h, n)?;
            cmd.overlap();
            self.linear(gpu, cmd, ffn.up_shexp(), &a.mixed, &a.shared_u, n)?;
            return Ok(Some(n * sg.rows()));
        }
        let r = n.next_power_of_two();
        let kernel = Kernel::Column(ColumnKernel::Glu(sg.format(), Self::held(ColumnRows::from_count(r), format_args!("glu_{}_r{r}", sg.format()))?));
        let most = gpu.max_threads(kernel)? as usize / 32;
        let sgs = (sg.columns() / 256).min(8).min(16384 / (2 * r * 128)).min(most);
        let params = ColumnParams {
            in_dim: sg.columns() as u32,
            out_dim: sg.rows() as u32,
            rows: n as u32,
            in_stride: sg.columns() as u32,
            out_stride: sg.rows() as u32,
            expert_words: 0,
            expert_meta: 0,
            used: 1,
        };
        let ((gc, gm), (uc, um)) = (self.weights.codes(ffn.gate_shexp()), self.weights.codes(ffn.up_shexp()));
        let binds = [gc, gm, uc, um, (&a.mixed).into(), (&a.shared_h).into(), (&a.none).into()];
        let launch = Launch::new([sg.padded_rows() / 32, 1, 1], [32 * sgs, 1, 1], sgs * 2 * r * 32 * 4);
        cmd.overlap();
        gpu.dispatch(cmd, GpuStep::new(Label::new("shared gate+up", kernel), &binds, &params, launch))?;
        Ok(None)
    }
}
