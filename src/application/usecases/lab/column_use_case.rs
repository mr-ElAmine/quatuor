use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::target_file::target_file_service::TargetFileService;
use crate::application::usecases::lab::lab_error_code::{LAB_KERNEL, LAB_SHAPE};
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::{Bind, GpuQueue, GpuStep, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::random_service_interface::RandomServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::kernel::kernel_abi_types::ColumnParams;
use crate::domain::kernel::kernel_format_types::{ColumnFormat, ColumnRows, FragHalfTile, FragTile};
use crate::domain::kernel::kernel_types::ColumnKernel;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::lab_kernel_types::LabKernel;
use crate::domain::kernel::label_types::Label;
use crate::domain::lab::lab_types::{ProductPoint, Timing};
use crate::domain::model::model_types::{RowSelection, TensorRef};
use crate::domain::quant::quant_column_types::ColumnMatrix;
use crate::domain::settings::lab_settings_types::{Family, Variant};

struct Prepared<A: GpuInfrastructureInterface> {
    codes: Vec<A::Buffer>,
    meta: A::Buffer,
    out_dim: usize,
    words_per_matrix: usize,
    meta_per_matrix: usize,
    format: ColumnFormat,
}

/// Re-lays `info` (each expert on its own for an expert tensor) and copies it to the GPU
/// enough times that the copies do not fit the system cache.
impl<A: GpuInfrastructureInterface> Prepared<A> {
    fn prepare(gpu: &mut GpuService<A>, gguf: &TargetFileService, info: &TensorRef) -> Result<Prepared<A>, AppError> {
        let in_dim = info.row_len();
        let (rows, experts) = if info.dims().len() == 3 { (info.dims()[1], info.dims()[2]) } else { (info.rows(), 1) };
        let layout = ColumnMatrix::of(info.format()).or_fail(LAB_KERNEL, || format!("no column layout for {}", info.format().name()))?;
        let (words, scales) = layout.planes(rows, in_dim);
        let (mut codes, mut meta) = (vec![0u32; words * experts], vec![0u16; scales * experts]);
        for e in 0..experts {
            let selection = if info.dims().len() == 3 { RowSelection::Expert(e) } else { RowSelection::All };
            gguf.repack(info, selection, &mut codes[e * words..][..words], &mut meta[e * scales..][..scales])?;
        }
        let copies = (96usize << 20).div_ceil(info.range().len()).clamp(1, 16);
        Ok(Prepared {
            codes: (0..copies).map(|_| gpu.buffer_from(&codes)).collect::<Result<_, AppError>>()?,
            meta: if meta.is_empty() { gpu.buffer(16)? } else { gpu.buffer_from(&meta)? },
            out_dim: rows.next_multiple_of(32),
            words_per_matrix: words,
            meta_per_matrix: scales,
            format: layout.kernel(),
        })
    }
}

#[derive(Clone, Copy)]
enum Measured {
    Lab(LabKernel),
    Production(Kernel),
}

/// The inputs of a measured dispatch: weights, then x, y and the pair lists, `lists.0` of
/// `lists.1` words each.
struct Setup<'a, A: GpuInfrastructureInterface> {
    prepared: &'a Prepared<A>,
    binds: [&'a A::Buffer; 3],
    lists: (usize, usize),
    params: &'a ColumnParams,
    launch: Launch,
}

impl<A: GpuInfrastructureInterface> Setup<'_, A> {
    fn run(&self, gpu: &mut GpuService<A>, pipeline: Measured, dispatches: usize) -> Result<f64, AppError> {
        let mut commands = gpu.commands(GpuQueue::Main)?;
        for i in 0..dispatches {
            let b = [
                Bind::from(&self.prepared.codes[i % self.prepared.codes.len()]),
                Bind::from(&self.prepared.meta),
                Bind::from(self.binds[0]),
                Bind::from(self.binds[1]),
                Bind::new(self.binds[2], (i % self.lists.0) * self.lists.1),
            ];
            match pipeline {
                Measured::Lab(kernel) => gpu.dispatch_lab(&mut commands, kernel, &b, self.params, self.launch),
                Measured::Production(kernel) => gpu.dispatch(&mut commands, GpuStep::new(Label::kernel(kernel), &b, self.params, self.launch)),
            }?;
        }
        Ok(gpu.finish(commands)?.1.seconds() / dispatches as f64)
    }

    /// GPU time of one dispatch of each kernel, in command buffers long enough (about 3 ms)
    /// that their fixed cost does not count, and the dispatches per buffer of each. After
    /// 0.3 s of warm-up, so that the GPU clock settles, the kernels take turns, so that a
    /// change of load touches them alike.
    fn time(
        &self,
        gpu: &mut GpuService<A>,
        pipelines: &[Measured],
        clock: &dyn ClockServiceInterface,
        repeats: usize,
    ) -> Result<Vec<(Timing, usize)>, AppError> {
        let least = 2 * self.prepared.codes.len();
        let counts =
            pipelines.iter().map(|p| Ok(((3e-3 / self.run(gpu, *p, least)?).ceil() as usize).clamp(least, 2048))).collect::<Result<Vec<_>, AppError>>()?;
        let warm = clock.now();
        while clock.seconds_since(warm) < 0.3 {
            self.run(gpu, pipelines[0], counts[0])?;
        }
        let mut samples = vec![Vec::with_capacity(repeats); pipelines.len()];
        for _ in 0..repeats.max(1) {
            for (i, p) in pipelines.iter().enumerate() {
                samples[i].push(self.run(gpu, *p, counts[i])?);
            }
        }
        Ok(samples.into_iter().zip(counts).map(|(s, c)| (Timing::of(s), c)).collect())
    }
}

impl Measured {
    fn name(self) -> String {
        match self {
            Self::Lab(k) => k.to_string(),
            Self::Production(k) => k.to_string(),
        }
    }

    fn production(kernel: ColumnKernel) -> Self {
        Self::Production(Kernel::Column(kernel))
    }

    fn dense(format: ColumnFormat, family: Family, variant: Variant, count: usize, tiles: usize) -> Result<Self, AppError> {
        let tile = if count <= 8 { FragTile::Rb1 } else { FragTile::Rb2 };
        let unsupported = || format!("unsupported column kernel for {format}, {count} rows and {tiles} tiles");
        let kernel = match (family, variant) {
            (Family::Mma, Variant::Base) => Self::Lab(LabKernel::ColumnMma(format.frag().or_fail(LAB_KERNEL, unsupported)?, tile)),
            (Family::Frag, Variant::H) => Self::production(ColumnKernel::FragHalf(
                format.frag_half().or_fail(LAB_KERNEL, unsupported)?,
                match tiles {
                    1 => FragHalfTile::Rb1,
                    2 => FragHalfTile::Rb2,
                    3 => FragHalfTile::Rb3,
                    4 => FragHalfTile::Rb4,
                    _ => return Err(AppError::new(LAB_KERNEL, unsupported())),
                },
            )),
            (Family::Frag, Variant::Base) => Self::production(ColumnKernel::Frag(
                format.frag().or_fail(LAB_KERNEL, unsupported)?,
                match tiles {
                    1 => FragTile::Rb1,
                    2 => FragTile::Rb2,
                    _ => return Err(AppError::new(LAB_KERNEL, unsupported())),
                },
            )),
            (Family::Stage, Variant::Base) => Self::production(ColumnKernel::Stage(format.frag().or_fail(LAB_KERNEL, unsupported)?)),
            (Family::Column, Variant::Base) => Self::production(ColumnKernel::Rows(format, ColumnRows::from_count(count).or_fail(LAB_KERNEL, unsupported)?)),
            _ => return Err(AppError::new(LAB_KERNEL, unsupported())),
        };
        Ok(kernel)
    }
}

pub struct ColumnUseCase<'a> {
    gguf: &'a TargetFileService,
    tensor: &'a str,
    simd_groups: usize,
    variants: &'a [Variant],
    repeats: usize,
    random: &'a dyn RandomServiceInterface,
    clock: &'a dyn ClockServiceInterface,
}

impl<'a> ColumnUseCase<'a> {
    pub fn new(
        gguf: &'a TargetFileService,
        tensor: &'a str,
        simd_groups: usize,
        variants: &'a [Variant],
        repeats: usize,
        random: &'a dyn RandomServiceInterface,
        clock: &'a dyn ClockServiceInterface,
    ) -> Result<Self, AppError> {
        if !((1..=32).contains(&simd_groups)) {
            return Err(AppError::new(LAB_SHAPE, String::from("1 to 32 SIMD groups per threadgroup")));
        }
        Ok(Self { gguf, tensor, simd_groups, variants, repeats, random, clock })
    }

    pub fn dense<A: GpuInfrastructureInterface>(
        &self,
        gpu: &mut GpuService<A>,
        rows: &[usize],
        family: Family,
        tiles: Option<usize>,
    ) -> Result<Vec<ProductPoint>, AppError> {
        let Self { gguf, tensor, simd_groups, variants, repeats, .. } = *self;
        let info = gguf.tensor(tensor)?;

        let (in_dim, out_rows) = (info.row_len(), info.rows());
        let experts = if info.dims().len() == 3 { info.dims()[2] } else { 1 };
        let prepared = Prepared::prepare(gpu, gguf, info)?;
        let total_out = prepared.out_dim * experts;
        let max_rows = rows.iter().copied().max().unwrap_or(1);
        let input = self.random.noise(0x00C0_FFEE, max_rows * in_dim);
        let x = gpu.buffer_from(&input)?;
        let y = gpu.buffer(max_rows * total_out * 4)?;
        let pairs = gpu.buffer(16)?;
        let mut points = Vec::new();
        for &count in rows {
            // Row tiles of the register kernel per threadgroup: 1, or 2 above 8 rows, unless set.
            let tiles = tiles.unwrap_or(if count <= 8 { 1 } else { 2 });
            if !((1..=4).contains(&tiles)) {
                return Err(AppError::new(LAB_SHAPE, String::from("1 to 4 row tiles per threadgroup")));
            }
            if family == Family::Mma && count > 64 {
                return Err(AppError::new(LAB_SHAPE, "the matrix-tile kernels take at most 64 rows here".to_owned()));
            }
            if family == Family::Column && ColumnRows::from_count(count).is_none() {
                return Err(AppError::new(LAB_SHAPE, "the column kernels take 1, 2, 4 or 8 rows".to_owned()));
            }
            let kernels = variants.iter().map(|&v| Measured::dense(prepared.format, family, v, count, tiles)).collect::<Result<Vec<_>, _>>()?;
            let params = ColumnParams {
                in_dim: in_dim as u32,
                out_dim: total_out as u32,
                rows: count as u32,
                in_stride: in_dim as u32,
                out_stride: total_out as u32,
                expert_words: 0,
                expert_meta: 0,
                used: 1,
            };
            let launch = match family {
                Family::Mma => {
                    // One SIMD group per 16 rows (8 below 9 rows), all rows in one threadgroup.
                    let per_group = if count <= 8 { 8 } else { 16 };
                    let groups = count.div_ceil(per_group);
                    Launch::new([total_out / 32, 1, 1], [32 * groups, 1, 1], 128 * 32 * 4)
                }
                Family::Frag => Launch::new(
                    [count.div_ceil(8 * tiles), total_out / 32, 1],
                    [32 * simd_groups, 1, 1],
                    if simd_groups > 1 { simd_groups * tiles * 4 * 64 * 4 } else { 0 },
                ),
                Family::Column => Launch::new([total_out / 32, 1, 1], [32 * simd_groups, 1, 1], simd_groups * count * 32 * 4),
                Family::Stage => Launch::new([count.div_ceil(64), (total_out / 32).div_ceil(2), 1], [128, 1, 1], 0),
            };

            let setup = Setup { prepared: &prepared, binds: [&x, &y, &pairs], lists: (1, 0), params: &params, launch };
            let timings = setup.time(gpu, &kernels, self.clock, repeats)?;
            for (kernel, (timing, dispatches)) in kernels.into_iter().zip(timings) {
                setup.run(gpu, kernel, dispatches)?;
                let settled = gpu.settle(None)?;
                let out = gpu.read::<f32>(&y, &settled);
                let expected_row = |n: usize| if experts == 1 { n } else { (n / prepared.out_dim) * (out_rows / experts) + n % prepared.out_dim };
                let relative_error = Self::check(gguf, info, &input, count, |r, n| out[r * total_out + n], total_out, expected_row)?;
                points.push(ProductPoint::new(
                    tensor,
                    info,
                    kernel.name(),
                    count,
                    Some(simd_groups),
                    timing,
                    (count * in_dim * out_rows) as f64,
                    relative_error,
                ));
            }
        }
        Ok(points)
    }

    /// Measures expert kernels of an expert tensor on (row, expert) pairs: `rows` activation
    /// rows with `per_row` distinct experts each, drawn anew for each of 64 pair lists.
    pub fn experts<A: GpuInfrastructureInterface>(&self, gpu: &mut GpuService<A>, rows: usize, per_row: usize) -> Result<Vec<ProductPoint>, AppError> {
        const LISTS: usize = 64;
        let Self { gguf, tensor, simd_groups, variants, repeats, .. } = *self;
        let info = gguf.tensor(tensor)?;
        if info.dims().len() != 3 {
            return Err(AppError::new(LAB_SHAPE, format!("{tensor} is not an expert tensor")));
        }

        let (in_dim, per_expert, experts) = (info.row_len(), info.dims()[1], info.dims()[2]);
        let prepared = Prepared::prepare(gpu, gguf, info)?;
        let input = self.random.noise(0xBEEF, rows * in_dim);
        if experts < per_row {
            return Err(AppError::new(LAB_SHAPE, format!("{tensor} has fewer than {per_row} experts")));
        }
        let mut list = Vec::with_capacity(rows * LISTS * per_row * 2);
        for row in 0..rows * LISTS {
            for expert in self.random.sample(0x9E37_79B9 + row as u64, experts, per_row) {
                list.extend_from_slice(&[expert as u32, 1f32.to_bits()]);
            }
        }
        let count = rows * per_row;
        let x = gpu.buffer_from(&input)?;
        let y = gpu.buffer(count * prepared.out_dim * 4)?;
        let pairs = gpu.buffer_from(&list)?;
        let expert = Measured::production(ColumnKernel::Expert(prepared.format));
        if variants.contains(&Variant::H) {
            return Err(AppError::new(LAB_KERNEL, format!("no kernel named {}_h", expert.name())));
        }
        let kernels = vec![expert; variants.len()];
        let params = ColumnParams {
            in_dim: in_dim as u32,
            out_dim: per_expert as u32,
            rows: 1,
            in_stride: in_dim as u32,
            out_stride: prepared.out_dim as u32,
            expert_words: prepared.words_per_matrix as u32,
            expert_meta: prepared.meta_per_matrix as u32,
            used: per_row as u32,
        };
        let launch = Launch::new([prepared.out_dim / 32, count, 1], [32 * simd_groups, 1, 1], simd_groups * 32 * 4);
        let setup = Setup { prepared: &prepared, binds: [&x, &y, &pairs], lists: (LISTS, count * 8), params: &params, launch };
        let timings = setup.time(gpu, &kernels, self.clock, repeats)?;
        let bytes_per_expert = info.range().len() / experts;
        let mut points = Vec::new();
        for (kernel, (timing, dispatches)) in kernels.into_iter().zip(timings) {
            // One more buffer of this kernel: the outputs of its last dispatch, whose pair list
            // is known, stay in y.
            setup.run(gpu, kernel, dispatches)?;
            let settled = gpu.settle(None)?;
            let last = (dispatches - 1) % LISTS;
            let list = &list[last * 2 * count..(last + 1) * 2 * count];
            let out = gpu.read::<f32>(&y, &settled);
            // Check pair by pair against the CPU: pair p is row p / per_row through expert list[2p].
            let mut weights = vec![0f32; in_dim];
            let (mut largest, mut worst) = (0f64, 0f64);
            for p in (0..count).step_by(7) {
                let (r, e) = (p / per_row, list[2 * p] as usize);
                for n in (0..per_expert).step_by(61) {
                    info.format().dequantize(gguf.rows_bytes(info, e * per_expert + n, 1)?, &mut weights);
                    let exact: f64 = weights.iter().zip(&input[r * in_dim..(r + 1) * in_dim]).map(|(&w, &v)| f64::from(w) * f64::from(v)).sum();
                    largest = largest.max(exact.abs());
                    worst = worst.max((exact - f64::from(out[p * prepared.out_dim + n])).abs());
                }
            }
            let error = worst / largest.max(f64::MIN_POSITIVE);
            // Bytes read: each pair reads one expert matrix.
            let mut p = ProductPoint::new(tensor, info, kernel.name(), count, Some(simd_groups), timing, (count * in_dim * per_expert) as f64, error);
            p.expert_bytes(count * bytes_per_expert);
            points.push(p);
        }
        Ok(points)
    }

    fn check(
        gguf: &TargetFileService,
        info: &TensorRef,
        x: &[f32],
        rows: usize,
        gpu: impl Fn(usize, usize) -> f32,
        total_out: usize,
        source_row: impl Fn(usize) -> usize,
    ) -> Result<f64, AppError> {
        let in_dim = info.row_len();
        let mut weights = vec![0f32; in_dim];
        let (mut largest, mut worst) = (0.0f64, 0.0f64);
        for n in (0..total_out).step_by(97) {
            let src = source_row(n);
            if src >= info.rows() || (info.dims().len() == 3 && n % (total_out / info.dims()[2]) >= info.dims()[1]) {
                continue;
            }
            info.format().dequantize(gguf.rows_bytes(info, src, 1)?, &mut weights);
            for r in 0..rows {
                let exact: f64 = weights.iter().zip(&x[r * in_dim..(r + 1) * in_dim]).map(|(&w, &v)| f64::from(w) * f64::from(v)).sum();
                largest = largest.max(exact.abs());
                worst = worst.max((exact - f64::from(gpu(r, n))).abs());
            }
        }
        Ok(worst / largest.max(f64::MIN_POSITIVE))
    }
}
