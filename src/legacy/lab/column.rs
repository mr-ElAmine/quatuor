//! Cost of the column kernels on re-laid weights, for dense rows and for expert pairs.

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::cell::RefCell;
use std::time::{Duration, Instant};

use super::{Timing, noise};
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::domain::gpu::gpu_types::{Bind, GpuQueue, GpuStep, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::ColumnParams;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::lab_kernel_types::LabKernel;
use crate::domain::kernel::label_types::Label;
use crate::domain::model::model_types::{RowSelection, TensorRef};
use crate::domain::quant::quant_column_types::ColumnMatrix;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;
use crate::legacy::gpu::KernelNames;
use crate::legacy::legacy_shim::LegacyResult;
use crate::legacy::model::target_file::Gguf;

#[derive(Debug, Serialize)]
pub struct ColumnPoint {
    pub tensor: String,
    pub format: &'static str,
    pub kernel: String,
    /// Activation rows (dense) or (row, expert) pairs (experts).
    pub rows: usize,
    pub simd_groups: usize,
    pub weight_megabytes: f64,
    pub microseconds: f64,
    pub weight_gigabytes_per_second: f64,
    pub giga_multiply_adds_per_second: f64,
    pub relative_error: f64,
    pub timing: Timing,
}

struct Prepared<A: GpuInfrastructureInterface> {
    codes: Vec<A::Buffer>,
    meta: A::Buffer,
    out_dim: usize,
    words_per_matrix: usize,
    meta_per_matrix: usize,
}

/// Re-lays `info` (each expert on its own for an expert tensor) and copies it to the GPU
/// enough times that the copies do not fit the system cache.
fn prepare<A: GpuInfrastructureInterface>(gpu: &RefCell<GpuService<A>>, gguf: &Gguf, info: &TensorRef) -> Result<Prepared<A>> {
    let in_dim = info.row_len();
    let (rows, experts) = if info.dims().len() == 3 { (info.dims()[1], info.dims()[2]) } else { (info.rows(), 1) };
    let layout = ColumnMatrix::of(info.format()).with_context(|| format!("no column layout for {}", info.format().name()))?;
    let (words, scales) = layout.planes(rows, in_dim);
    let (mut codes, mut meta) = (vec![0u32; words * experts], vec![0u16; scales * experts]);
    for e in 0..experts {
        let selection = if info.dims().len() == 3 { RowSelection::Expert(e) } else { RowSelection::All };
        gguf.target_file().repack(info, selection, &mut codes[e * words..][..words], &mut meta[e * scales..][..scales]).legacy()?;
    }
    let copies = (96usize << 20).div_ceil(info.range().len()).clamp(1, 16);
    Ok(Prepared {
        codes: (0..copies).map(|_| gpu.borrow().buffer_from(&codes).legacy()).collect::<Result<_>>()?,
        meta: if meta.is_empty() { gpu.borrow().buffer(16).legacy()? } else { gpu.borrow().buffer_from(&meta).legacy()? },
        out_dim: rows.next_multiple_of(32),
        words_per_matrix: words,
        meta_per_matrix: scales,
    })
}

/// A measured kernel: of the lab library, or of production.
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
    /// Whether the kernels are lab kernels, in the lab library.
    lab: bool,
}

impl<A: GpuInfrastructureInterface> Setup<'_, A> {
    fn pipeline(&self, kernel: &str) -> Result<Measured> {
        let names = KernelNames::default();
        Ok(if self.lab { Measured::Lab(names.lab_kernel(kernel)?) } else { Measured::Production(names.kernel(kernel)?) })
    }

    /// GPU seconds per dispatch of one command buffer of `dispatches` dispatches: dispatch
    /// i reads copy i of the weights and pair list i.
    fn run(&self, gpu: &RefCell<GpuService<A>>, pipeline: &Measured, dispatches: usize) -> Result<f64> {
        let mut commands = gpu.borrow_mut().commands(GpuQueue::Main).legacy()?;
        for i in 0..dispatches {
            let b = [
                Bind::from(&self.prepared.codes[i % self.prepared.codes.len()]),
                Bind::from(&self.prepared.meta),
                Bind::from(self.binds[0]),
                Bind::from(self.binds[1]),
                Bind::new(self.binds[2], (i % self.lists.0) * self.lists.1),
            ];
            match *pipeline {
                Measured::Lab(kernel) => gpu.borrow_mut().dispatch_lab(&mut commands, kernel, &b, self.params, self.launch),
                Measured::Production(kernel) => gpu.borrow_mut().dispatch(&mut commands, GpuStep::new(Label::kernel(kernel), &b, self.params, self.launch)),
            }
            .legacy()?;
        }
        Ok(gpu.borrow_mut().finish(commands).legacy()?.1.seconds() / dispatches as f64)
    }

    /// GPU time of one dispatch of each kernel, in command buffers long enough (about 3 ms)
    /// that their fixed cost does not count, and the dispatches per buffer of each. After
    /// 0.3 s of warm-up, so that the GPU clock settles, the kernels take turns, so that a
    /// change of load touches them alike.
    fn time(&self, gpu: &RefCell<GpuService<A>>, kernels: &[String], repeats: usize) -> Result<Vec<(Timing, usize)>> {
        let pipelines = kernels.iter().map(|k| self.pipeline(k)).collect::<Result<Vec<_>>>()?;
        let least = 2 * self.prepared.codes.len();
        let counts = pipelines.iter().map(|p| Ok(((3e-3 / self.run(gpu, p, least)?).ceil() as usize).clamp(least, 2048))).collect::<Result<Vec<_>>>()?;
        let warm = Instant::now();
        while warm.elapsed() < Duration::from_millis(300) {
            self.run(gpu, &pipelines[0], counts[0])?;
        }
        let mut samples = vec![Vec::with_capacity(repeats); pipelines.len()];
        for _ in 0..repeats.max(1) {
            for (i, p) in pipelines.iter().enumerate() {
                samples[i].push(self.run(gpu, p, counts[i])?);
            }
        }
        Ok(samples.into_iter().zip(counts).map(|(s, c)| (Timing::of(s), c)).collect())
    }
}

/// Measures the dense column kernel of `tensor` (an expert tensor counts as one matrix of
/// all its experts' rows) at each row count of `rows` (1, 2, 4 or 8).
/// The kernel family of a dense product.
#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Family {
    /// One lane per output column, scalar products (1 to 8 rows).
    Column,
    /// Matrix tiles of 8 x 8 on a decoded tile in threadgroup memory.
    Mma,
    /// Matrix tiles of 8 x 8 filled in registers, the weights as left operand.
    Frag,
    /// Tiles of 64 rows by 64 columns, the weights decoded once per step into threadgroup memory.
    Stage,
}

/// A variant of a column kernel: the variants of a measure take turns.
#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Variant {
    /// The kernel itself.
    Base,
    /// Its form on half inputs, the kernel name with `_h` (register kernels, `frag`).
    H,
}

impl Variant {
    fn kernel(self, base: &str) -> String {
        match self {
            Variant::Base => base.to_owned(),
            Variant::H => format!("{base}_h"),
        }
    }
}

/// What a column measure runs: the tensor of the model, the SIMD groups per threadgroup, the
/// kernel variants (they take turns) and the repeats.
pub struct Bench<'a, A: GpuInfrastructureInterface = Objc2MetalInfrastructure> {
    pub gpu: &'a RefCell<GpuService<A>>,
    pub gguf: &'a Gguf,
    pub tensor: &'a str,
    pub simd_groups: usize,
    pub variants: &'a [Variant],
    pub repeats: usize,
}

pub fn dense<A: GpuInfrastructureInterface>(bench: &Bench<'_, A>, rows: &[usize], family: Family, tiles: Option<usize>) -> Result<Vec<ColumnPoint>> {
    let &Bench { gpu, gguf, tensor, simd_groups, variants, repeats } = bench;
    ensure!((1..=32).contains(&simd_groups), "1 to 32 SIMD groups per threadgroup");
    let info = gguf.tensor(tensor)?;
    let Some(name) = info.format().kernel_name() else { bail!("no kernel for {}", info.format().name()) };
    let (in_dim, out_rows) = (info.row_len(), info.rows());
    let experts = if info.dims().len() == 3 { info.dims()[2] } else { 1 };
    let prepared = prepare(gpu, gguf, info)?;
    let total_out = prepared.out_dim * experts;
    let max_rows = rows.iter().copied().max().unwrap_or(1);
    let input = noise(0xC0FFEE, max_rows * in_dim);
    let x = gpu.borrow().buffer_from(&input).legacy()?;
    let y = gpu.borrow().buffer(max_rows * total_out * 4).legacy()?;
    let pairs = gpu.borrow().buffer(16).legacy()?;
    let mut points = Vec::new();
    for &count in rows {
        // Row tiles of the register kernel per threadgroup: 1, or 2 above 8 rows, unless set.
        let tiles = tiles.unwrap_or(if count <= 8 { 1 } else { 2 });
        ensure!((1..=4).contains(&tiles), "1 to 4 row tiles per threadgroup");
        let base = match family {
            Family::Mma => {
                ensure!(count <= 64, "the matrix-tile kernels take at most 64 rows here");
                format!("column_mma_{name}_rb{}", if count <= 8 { 1 } else { 2 })
            }
            Family::Frag => format!("column_frag_{name}_rb{tiles}"),
            Family::Stage => format!("column_stage_{name}"),
            Family::Column => {
                ensure!(matches!(count, 1 | 2 | 4 | 8), "the column kernels take 1, 2, 4 or 8 rows");
                format!("column_{name}_r{count}")
            }
        };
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
        let kernels: Vec<String> = variants.iter().map(|v| v.kernel(&base)).collect();
        let setup = Setup { prepared: &prepared, binds: [&x, &y, &pairs], lists: (1, 0), params: &params, launch, lab: family == Family::Mma };
        let timings = setup.time(gpu, &kernels, repeats)?;
        for (kernel, (timing, dispatches)) in kernels.into_iter().zip(timings) {
            setup.run(gpu, &setup.pipeline(&kernel)?, dispatches)?;
            let settled = gpu.borrow_mut().settle(None).legacy()?;
            let out = gpu.borrow().read::<f32>(&y, &settled);
            let expected_row = |n: usize| if experts == 1 { n } else { (n / prepared.out_dim) * (out_rows / experts) + n % prepared.out_dim };
            let relative_error = check(gguf, info, &input, count, |r, n| out[r * total_out + n], total_out, expected_row)?;
            points.push(point(bench, info, kernel, count, timing, (count * in_dim * out_rows) as f64, relative_error));
        }
    }
    Ok(points)
}

/// Measures expert kernels of an expert tensor on (row, expert) pairs: `rows` activation
/// rows with `per_row` distinct experts each, drawn anew for each of 64 pair lists.
pub fn experts<A: GpuInfrastructureInterface>(bench: &Bench<'_, A>, rows: usize, per_row: usize) -> Result<Vec<ColumnPoint>> {
    let &Bench { gpu, gguf, tensor, simd_groups, variants, repeats } = bench;
    ensure!((1..=32).contains(&simd_groups), "1 to 32 SIMD groups per threadgroup");
    const LISTS: usize = 64;
    let info = gguf.tensor(tensor)?;
    ensure!(info.dims().len() == 3, "{tensor} is not an expert tensor");
    let Some(name) = info.format().kernel_name() else { bail!("no kernel for {}", info.format().name()) };
    let (in_dim, per_expert, experts) = (info.row_len(), info.dims()[1], info.dims()[2]);
    let prepared = prepare(gpu, gguf, info)?;
    let input = noise(0xBEEF, rows * in_dim);
    let mut list = Vec::new();
    let mut state = 0x9E37_79B9u32;
    for _ in 0..rows * LISTS {
        let mut chosen: Vec<u32> = Vec::new();
        while chosen.len() < per_row {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let e = (state >> 8) % experts as u32;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        for e in chosen {
            list.extend_from_slice(&[e, 1f32.to_bits()]);
        }
    }
    let count = rows * per_row;
    let x = gpu.borrow().buffer_from(&input).legacy()?;
    let y = gpu.borrow().buffer(count * prepared.out_dim * 4).legacy()?;
    let pairs = gpu.borrow().buffer_from(&list).legacy()?;
    let kernels: Vec<String> = variants.iter().map(|v| v.kernel(&format!("expert_{name}"))).collect();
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
    let setup = Setup { prepared: &prepared, binds: [&x, &y, &pairs], lists: (LISTS, count * 8), params: &params, launch, lab: false };
    let timings = setup.time(gpu, &kernels, repeats)?;
    let bytes_per_expert = info.range().len() / experts;
    let mut points = Vec::new();
    for (kernel, (timing, dispatches)) in kernels.into_iter().zip(timings) {
        // One more buffer of this kernel: the outputs of its last dispatch, whose pair list
        // is known, stay in y.
        setup.run(gpu, &setup.pipeline(&kernel)?, dispatches)?;
        let settled = gpu.borrow_mut().settle(None).legacy()?;
        let last = (dispatches - 1) % LISTS;
        let list = &list[last * 2 * count..(last + 1) * 2 * count];
        let out = gpu.borrow().read::<f32>(&y, &settled);
        // Check pair by pair against the CPU: pair p is row p / per_row through expert list[2p].
        let mut weights = vec![0f32; in_dim];
        let (mut largest, mut worst) = (0f64, 0f64);
        for p in (0..count).step_by(7) {
            let (r, e) = (p / per_row, list[2 * p] as usize);
            for n in (0..per_expert).step_by(61) {
                info.format().dequantize(gguf.row_bytes(info, e * per_expert + n, 1)?, &mut weights);
                let exact: f64 = weights.iter().zip(&input[r * in_dim..(r + 1) * in_dim]).map(|(&w, &v)| f64::from(w) * f64::from(v)).sum();
                largest = largest.max(exact.abs());
                worst = worst.max((exact - f64::from(out[p * prepared.out_dim + n])).abs());
            }
        }
        let error = worst / largest.max(f64::MIN_POSITIVE);
        // Bytes read: each pair reads one expert matrix.
        let mut p = point(bench, info, kernel, count, timing, (count * in_dim * per_expert) as f64, error);
        p.weight_megabytes = (count * bytes_per_expert) as f64 / 1e6;
        p.weight_gigabytes_per_second = (count * bytes_per_expert) as f64 / p.timing.best / 1e9;
        points.push(p);
    }
    Ok(points)
}

fn point<A: GpuInfrastructureInterface>(
    bench: &Bench<'_, A>,
    info: &TensorRef,
    kernel: String,
    rows: usize,
    timing: Timing,
    macs: f64,
    relative_error: f64,
) -> ColumnPoint {
    ColumnPoint {
        tensor: bench.tensor.to_owned(),
        format: info.format().name(),
        kernel,
        rows,
        simd_groups: bench.simd_groups,
        weight_megabytes: info.range().len() as f64 / 1e6,
        microseconds: timing.best * 1e6,
        weight_gigabytes_per_second: info.range().len() as f64 / timing.best / 1e9,
        giga_multiply_adds_per_second: macs / timing.best / 1e9,
        relative_error,
        timing,
    }
}

/// Largest error of the GPU outputs against the CPU product, on a sample of output rows.
fn check(
    gguf: &Gguf,
    info: &TensorRef,
    x: &[f32],
    rows: usize,
    gpu: impl Fn(usize, usize) -> f32,
    total_out: usize,
    source_row: impl Fn(usize) -> usize,
) -> Result<f64> {
    let in_dim = info.row_len();
    let mut weights = vec![0f32; in_dim];
    let (mut largest, mut worst) = (0.0f64, 0.0f64);
    for n in (0..total_out).step_by(97) {
        let src = source_row(n);
        if src >= info.rows() || (info.dims().len() == 3 && n % (total_out / info.dims()[2]) >= info.dims()[1]) {
            continue;
        }
        info.format().dequantize(gguf.row_bytes(info, src, 1)?, &mut weights);
        for r in 0..rows {
            let exact: f64 = weights.iter().zip(&x[r * in_dim..(r + 1) * in_dim]).map(|(&w, &v)| f64::from(w) * f64::from(v)).sum();
            largest = largest.max(exact.abs());
            worst = worst.max((exact - f64::from(gpu(r, n))).abs());
        }
    }
    Ok(worst / largest.max(f64::MIN_POSITIVE))
}
