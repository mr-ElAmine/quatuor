use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::target_file::target_file_service::TargetFileService;
use crate::application::usecases::lab::lab_error_code::{LAB_KERNEL, LAB_SHAPE};
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::{Bind, GpuQueue, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::random_service_interface::RandomServiceInterface;
use crate::domain::kernel::kernel_abi_types::LinearParams;
use crate::domain::kernel::lab_kernel_types::{LabKernel, LinearTile};
use crate::domain::lab::lab_types::{ProductPoint, Timing};
use crate::domain::quant::quant_types::GgmlType;

pub struct LinearUseCase<'a> {
    random: &'a dyn RandomServiceInterface,
}

impl<'a> LinearUseCase<'a> {
    pub fn new(random: &'a dyn RandomServiceInterface) -> Self {
        Self { random }
    }

    /// SIMD groups of a linear-map threadgroup: they split the input dimension.
    const SIMD_GROUPS: usize = 4;

    /// The kernel that applies a `format` map with tiles of `8 nt` outputs by `8 rt` rows, and its launch.
    fn plan(format: GgmlType, rows: usize, out_dim: usize, tile: LinearTile) -> Result<(LabKernel, Launch), AppError> {
        let format = format.linear_format().or_fail(LAB_KERNEL, || format!("no linear kernel for {}", format.name()))?;
        let (nt, rt) = tile.dimensions();
        let launch = Launch::new([out_dim.div_ceil(8 * nt), rows.div_ceil(8 * rt), 1], [32 * Self::SIMD_GROUPS, 1, 1], Self::SIMD_GROUPS * rt * nt * 64 * 4);
        Ok((LabKernel::Linear(format, tile), launch))
    }

    /// Tile shapes worth measuring for `rows` activation rows.
    fn shapes(rows: usize) -> impl Iterator<Item = LinearTile> {
        LinearTile::BY_ROWS.into_iter().filter(move |tile| {
            let (_, rt) = tile.dimensions();
            rt == 1 || 8 * (rt / 2) < rows
        })
    }

    /// Measures the map `tensor` of `gguf` at each row count of `rows`.
    pub fn measure<A: GpuInfrastructureInterface>(
        &self,
        gpu: &mut GpuService<A>,
        gguf: &TargetFileService,
        tensor: &str,
        rows: &[usize],
        repeats: usize,
    ) -> Result<Vec<ProductPoint>, AppError> {
        let info = gguf.tensor(tensor)?;
        if info.dims().len() != 2 {
            return Err(AppError::new(LAB_SHAPE, format!("{tensor} is not a matrix")));
        }
        let (in_dim, out_dim) = (info.row_len(), info.rows());
        let weight_bytes = gguf.bytes(info)?;

        // Several copies of the weights, more than the 24 MB system cache holds, so every
        // dispatch reads its weights from memory as a real layer does.
        let copies = (96usize << 20).div_ceil(weight_bytes.len()).clamp(1, 16);
        let weights: Vec<A::Buffer> = (0..copies).map(|_| gpu.buffer_from(weight_bytes)).collect::<Result<_, AppError>>()?;
        let mut reference_weights = vec![0.0f32; in_dim * out_dim];
        info.format().dequantize(weight_bytes, &mut reference_weights);

        let max_rows = rows.iter().copied().max().unwrap_or(1);
        let input = self.random.noise(0x5EED, max_rows * in_dim);
        let x = gpu.buffer_from(&input)?;
        let y = gpu.buffer(max_rows * out_dim * 4)?;

        let mut points = Vec::new();
        for &count in rows {
            for tile in Self::shapes(count) {
                let (pipeline, launch) = Self::plan(info.format(), count, out_dim, tile)?;
                let params =
                    LinearParams { in_dim: in_dim as u32, out_dim: out_dim as u32, rows: count as u32, in_stride: in_dim as u32, out_stride: out_dim as u32 };
                let dispatches = 2 * copies;
                let mut samples = Vec::with_capacity(repeats);
                for _ in 0..repeats {
                    let mut commands = gpu.commands(GpuQueue::Main)?;
                    for i in 0..dispatches {
                        let binds = [Bind::from(&weights[i % copies]), Bind::from(&x), Bind::from(&y)];
                        gpu.dispatch_lab(&mut commands, pipeline, &binds, &params, launch)?;
                    }
                    samples.push(gpu.finish(commands)?.1.seconds() / dispatches as f64);
                }
                let timing = Timing::of(samples);
                let settled = gpu.settle(None)?;
                let relative_error = Self::check(&reference_weights, &input, gpu.read::<f32>(&y, &settled), in_dim, out_dim, count);
                points.push(ProductPoint::new(tensor, info, pipeline.to_string(), count, None, timing, (count * in_dim * out_dim) as f64, relative_error));
            }
        }
        Ok(points)
    }

    /// Largest error of `y` against the CPU product, on a sample of output columns.
    fn check(weights: &[f32], x: &[f32], y: &[f32], in_dim: usize, out_dim: usize, rows: usize) -> f64 {
        let mut largest = 0.0f64;
        let mut worst = 0.0f64;
        for r in 0..rows {
            let xr = &x[r * in_dim..(r + 1) * in_dim];
            for n in (0..out_dim).step_by(13).chain([out_dim - 1]) {
                let wn = &weights[n * in_dim..(n + 1) * in_dim];
                let exact: f64 = wn.iter().zip(xr).map(|(&w, &v)| f64::from(w) * f64::from(v)).sum();
                largest = largest.max(exact.abs());
                worst = worst.max((exact - f64::from(y[r * out_dim + n])).abs());
            }
        }
        worst / largest.max(f64::MIN_POSITIVE)
    }
}
