//! Cost of a linear map whose weights stay in their GGUF format, against the number of
//! activation rows, checked against the exact CPU dequantization.

use std::cell::RefCell;

use anyhow::{Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use serde::Serialize;

use super::{Timing, noise};
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::domain::gpu::gpu_types::{Bind, GpuQueue, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::quant::quant_types::GgmlType;
use crate::legacy::gpu::KernelNames;
use crate::legacy::legacy_shim::LegacyResult;
use crate::legacy::model::target_file::Gguf;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LinearParams {
    pub in_dim: u32,
    pub out_dim: u32,
    pub rows: u32,
    pub in_stride: u32,
    pub out_stride: u32,
}

#[derive(Debug, Serialize)]
pub struct LinearPoint {
    pub tensor: String,
    pub format: &'static str,
    pub kernel: String,
    pub rows: usize,
    pub microseconds: f64,
    pub weight_gigabytes_per_second: f64,
    pub giga_multiply_adds_per_second: f64,
    /// Largest error against the CPU reference, relative to the largest reference output.
    pub relative_error: f64,
    pub timing: Timing,
}

/// SIMD groups of a linear-map threadgroup: they split the input dimension.
const SIMD_GROUPS: usize = 4;

/// The kernel that applies a `format` map with tiles of `8 nt` outputs by `8 rt` rows, and its launch.
pub fn plan(format: GgmlType, rows: usize, out_dim: usize, nt: usize, rt: usize) -> Result<(String, Launch)> {
    let Some(name) = format.kernel_name() else { bail!("no linear kernel for {}", format.name()) };
    let launch = Launch::new([out_dim.div_ceil(8 * nt), rows.div_ceil(8 * rt), 1], [32 * SIMD_GROUPS, 1, 1], SIMD_GROUPS * rt * nt * 64 * 4);
    Ok((format!("linear_{name}_nt{nt}_rt{rt}"), launch))
}

/// Tile shapes worth measuring for `rows` activation rows.
fn shapes(rows: usize) -> Vec<(usize, usize)> {
    let mut found = Vec::new();
    for rt in [1, 2, 4] {
        if rt > 1 && 8 * (rt / 2) >= rows {
            continue;
        }
        for nt in [1, 2, 4] {
            if !(nt == 4 && rt == 4) {
                found.push((nt, rt));
            }
        }
    }
    found
}

/// Measures the map `tensor` of `gguf` at each row count of `rows`.
pub fn measure<A: GpuInfrastructureInterface>(
    gpu: &RefCell<GpuService<A>>,
    gguf: &Gguf,
    tensor: &str,
    rows: &[usize],
    repeats: usize,
) -> Result<Vec<LinearPoint>> {
    let info = gguf.tensor(tensor)?;
    ensure!(info.dims().len() == 2, "{tensor} is not a matrix");
    let (in_dim, out_dim) = (info.row_len(), info.rows());
    let weight_bytes = gguf.bytes(info)?;

    // Several copies of the weights, more than the 24 MB system cache holds, so every
    // dispatch reads its weights from memory as a real layer does.
    let copies = (96usize << 20).div_ceil(weight_bytes.len()).clamp(1, 16);
    let weights: Vec<A::Buffer> = (0..copies).map(|_| gpu.borrow().buffer_from(weight_bytes).legacy()).collect::<Result<_>>()?;
    let mut reference_weights = vec![0.0f32; in_dim * out_dim];
    info.format().dequantize(weight_bytes, &mut reference_weights);

    let max_rows = rows.iter().copied().max().unwrap_or(1);
    let input = noise(0x5EED, max_rows * in_dim);
    let x = gpu.borrow().buffer_from(&input).legacy()?;
    let y = gpu.borrow().buffer(max_rows * out_dim * 4).legacy()?;

    let mut points = Vec::new();
    for &count in rows {
        for (nt, rt) in shapes(count) {
            let (kernel, launch) = plan(info.format(), count, out_dim, nt, rt)?;
            let pipeline = KernelNames::default().lab_kernel(&kernel)?;
            let params =
                LinearParams { in_dim: in_dim as u32, out_dim: out_dim as u32, rows: count as u32, in_stride: in_dim as u32, out_stride: out_dim as u32 };
            let dispatches = 2 * copies;
            let mut samples = Vec::with_capacity(repeats);
            for _ in 0..repeats {
                let mut commands = gpu.borrow_mut().commands(GpuQueue::Main).legacy()?;
                for i in 0..dispatches {
                    let binds = [Bind::from(&weights[i % copies]), Bind::from(&x), Bind::from(&y)];
                    gpu.borrow_mut().dispatch_lab(&mut commands, pipeline, &binds, &params, launch).legacy()?;
                }
                samples.push(gpu.borrow_mut().finish(commands).legacy()?.1.seconds() / dispatches as f64);
            }
            let timing = Timing::of(samples);
            let settled = gpu.borrow_mut().settle(None).legacy()?;
            let relative_error = check(&reference_weights, &input, gpu.borrow().read::<f32>(&y, &settled), in_dim, out_dim, count);
            points.push(LinearPoint {
                tensor: tensor.to_owned(),
                format: info.format().name(),
                kernel,
                rows: count,
                microseconds: timing.best * 1e6,
                weight_gigabytes_per_second: weight_bytes.len() as f64 / timing.best / 1e9,
                giga_multiply_adds_per_second: (count * in_dim * out_dim) as f64 / timing.best / 1e9,
                relative_error,
                timing,
            });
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
