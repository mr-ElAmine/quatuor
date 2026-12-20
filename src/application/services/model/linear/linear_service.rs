use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::infrastructure::gpu::gpu_service_types::GpuCommands;
use crate::application::services::model::linear::linear_types::LinearMatrix;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::gpu::gpu_types::GpuStep;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::ColumnParams;
use crate::domain::kernel::kernel_format_types::ColumnRows;
use crate::domain::kernel::kernel_format_types::FragFormat;
use crate::domain::kernel::kernel_format_types::FragHalfTile;
use crate::domain::kernel::kernel_format_types::FragTile;
use crate::domain::kernel::kernel_types::ColumnKernel;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::label_types::Label;

/// The product of a weight matrix with the rows of a cycle (V1 `linear_with`): the column, fragment and stage kernels
/// chosen by the matrix's format and shape, the row count and the linear mode, each dispatch labelled by the matrix's
/// part.
pub struct LinearService {
    /// The dense matrix-tile kernels decode their weights in half where a kernel exists (V1 `half_dense`).
    half_dense: bool,
}

impl LinearService {
    pub fn new(half_dense: bool) -> Self {
        Self { half_dense }
    }

    /// Decodes the weights of the dense matrix-tile kernels in half where a kernel exists (scales rounded to half:
    /// relative errors near 1e-3 on the outputs).
    pub fn set_half_dense(&mut self, on: bool) {
        self.half_dense = on;
    }

    pub fn half_dense(&self) -> bool {
        self.half_dense
    }

    /// `y = x W^T` for the `n` rows of `x`, `W` the matrix: above 4 rows, on matrix tiles when the format has them,
    /// else by column kernels of up to 8 rows. `none` is the buffer of the kernels' unused argument.
    pub fn encode<A: GpuInfrastructureInterface>(
        &self,
        gpu: &mut GpuService<A>,
        cmd: &mut GpuCommands<A>,
        matrix: LinearMatrix<'_, A::Buffer>,
        x: Bind<'_, A::Buffer>,
        y: Bind<'_, A::Buffer>,
        n: usize,
        none: &A::Buffer,
    ) -> Result<(), AppError> {
        let m = matrix.matrix();
        let (in_dim, out_dim, format, kind) = (m.columns(), m.rows(), m.format(), matrix.part());
        let groups = m.padded_rows() / 32;
        let blocks = in_dim / 256;
        let (codes, meta, none) = (matrix.codes(), matrix.scales(), Bind::from(none));
        let params = |rows: usize| ColumnParams {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            rows: rows as u32,
            in_stride: in_dim as u32,
            out_stride: out_dim as u32,
            expert_words: 0,
            expert_meta: 0,
            used: 1,
        };
        // Rows `first..first + count`, by groups of up to 8 rows of the column kernel.
        let columns = |gpu: &mut GpuService<A>, cmd: &mut GpuCommands<A>, first: usize, count: usize| -> Result<(), AppError> {
            let mut done = 0;
            while done < count {
                let part = (count - done).min(8);
                let rows = ColumnRows::covering(part);
                let r = rows.count();
                let kernel = Kernel::Column(ColumnKernel::Rows(format, rows));
                let most = gpu.max_threads(kernel)? as usize / 32;
                let sgs = (512 / groups).clamp(4, 32).min(blocks).min(16384 / (r * 128)).min(most).max(1);
                let launch = Launch::new([groups, 1, 1], [32 * sgs, 1, 1], sgs * r * 32 * 4);
                let at = first + done;
                let (xs, ys) = (x.at(at * in_dim * 4), y.at(at * out_dim * 4));
                gpu.dispatch(cmd, GpuStep::new(Label::new(kind, kernel), &[codes, meta, xs, ys, none], &params(part), launch))?;
                done += part;
            }
            Ok(())
        };
        // Rows `first..first + count` with the matrix-tile kernel: tiles of 8 rows, 1 or 2 per
        // threadgroup (3 or 4 spill registers and run 3 times slower).
        let half = if self.half_dense { format.frag_half() } else { None };
        // Many rows: tiles of 64 rows by 64 columns. Narrow outputs or long inputs leave too few
        // tiles to fill the GPU (`hc_*_down_inject`: 260 outputs of 8192 inputs;
        // `ssm_beta_alpha`: 64 outputs), and they keep the register tiles.
        if let Some(half) = half
            && Self::stage_rows(n, out_dim)
            && out_dim >= 256
            && in_dim <= 4096
        {
            let kernel = Kernel::Column(ColumnKernel::Stage(half.frag()));
            let launch = Launch::new([n.div_ceil(64), groups.div_ceil(2), 1], [128, 1, 1], 0);
            return gpu.dispatch(cmd, GpuStep::new(Label::new(kind, kernel), &[codes, meta, x, y, none], &params(n), launch));
        }
        let tiles = |gpu: &mut GpuService<A>, cmd: &mut GpuCommands<A>, frag: FragFormat, first: usize, count: usize| -> Result<(), AppError> {
            let (tiles, tile, half_tile) = if count <= 8 { (1, FragTile::Rb1, FragHalfTile::Rb1) } else { (2, FragTile::Rb2, FragHalfTile::Rb2) };
            let sgs = if groups < 128 { 8 } else { 4 }.min(blocks);
            let shared = if sgs > 1 { sgs * tiles * 4 * 64 * 4 } else { 0 };
            let launch = Launch::new([count.div_ceil(8 * tiles), groups, 1], [32 * sgs, 1, 1], shared);
            let kernel = Kernel::Column(match half {
                Some(half) => ColumnKernel::FragHalf(half, half_tile),
                None => ColumnKernel::Frag(frag, tile),
            });
            let (xs, ys) = (x.at(first * in_dim * 4), y.at(first * out_dim * 4));
            gpu.dispatch(cmd, GpuStep::new(Label::new(kind, kernel), &[codes, meta, xs, ys, none], &params(count), launch))
        };
        // The half kernel beats the column kernel from 3 rows, the float one from 5.
        if let Some(frag) = format.frag()
            && n > if half.is_some() { 2 } else { 4 }
        {
            // A tile costs the same for 1 row as for 8, a group of two tiles the same for 9
            // rows as for 16: beyond 16 rows, a remainder of 8 rows or fewer runs in its own
            // dispatch beside the groups (one tile, or the column kernel up to 4 rows).
            let rest = if n > 16 && n % 16 <= 8 { n % 16 } else { 0 };
            tiles(gpu, cmd, frag, 0, n - rest)?;
            if rest > 0 {
                cmd.overlap();
                if rest > 4 { tiles(gpu, cmd, frag, n - rest, rest)? } else { columns(gpu, cmd, n - rest, rest)? }
            }
            return Ok(());
        }
        columns(gpu, cmd, 0, n)
    }

    /// Whether `n` rows of a matrix of `out_dim` outputs, of a format with a half-precision fragment kernel, run
    /// on tiles of 64 rows by 64 columns (`column_stage_*`, each weight decoded once per tile)
    /// rather than on `column_frag_*_h` (each weight decoded once per 16 rows). Against the
    /// latter, with the SIMD groups the engine gives it (`lab column`): from 128 rows, the wide
    /// matrices (`attn_qkv_gate`, `attn_q`, the output head) take 9 to 15 % less time, but at 96
    /// rows 5 to 7 % more; the matrices of 2 048 outputs or fewer (`ssm_out`, `attn_output`,
    /// `ffn_*_shexp`, `attn_k`) gain only from 512 rows (4 to 12 %), and take 10 to 40 % more
    /// below 256. The output head, a tile of 64 rows against four groups of 16 rows of the
    /// other kernel: 14.1 against 16.6 ms from 49 to 64 rows.
    fn stage_rows(n: usize, out_dim: usize) -> bool {
        n >= 512 || (n >= 128 && out_dim >= 4096) || ((49..=64).contains(&n) && out_dim >= 65_536)
    }
}
