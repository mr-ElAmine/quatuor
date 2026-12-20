use crate::application::services::infrastructure::gpu::gpu_skip_service::GpuSkipService;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCall;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::service;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::taken;
use crate::application::services::infrastructure::gpu::test::gpu_service_fixture::words;
use crate::application::services::model::linear::linear_service::LinearService;
use crate::application::services::model::linear::linear_types::LinearMatrix;
use crate::application::services::model::weights::weights_types::WeightMatrix;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::gpu::gpu_types::GpuQueue;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::kernel::kernel_format_types::ColumnFormat;

/// Where the matrix's code words and scales start in their arenas, and the first rows of `x` and `y` in theirs.
const CODES_AT: usize = 512;
const SCALES_AT: usize = 256;
const X_AT: usize = 1024;
const Y_AT: usize = 2048;

/// One dispatch of the linear service as the GPU port saw it.
#[derive(Debug, PartialEq)]
struct Dispatched {
    kernel: String,
    /// The rows of the kernel's parameters.
    rows: u32,
    /// The first row of `x` and of `y` that it binds.
    first: usize,
    launch: Launch,
    /// Whether a barrier comes right before it.
    barrier: bool,
}

/// A dispatch of `kernel` on `rows` rows from row `first`, with `groups` threadgroups of `threads` threads and `shared`
/// bytes of threadgroup memory.
fn dispatched(kernel: &str, rows: u32, first: usize, groups: [usize; 3], threads: usize, shared: usize, barrier: bool) -> Dispatched {
    Dispatched { kernel: kernel.to_owned(), rows, first, launch: Launch::new(groups, [threads, 1, 1], shared), barrier }
}

/// A matrix of `format` with `in_dim` inputs and `out_dim` outputs.
fn matrix(format: ColumnFormat, in_dim: usize, out_dim: usize) -> WeightMatrix {
    WeightMatrix::new(format, in_dim, out_dim, 1, CODES_AT, SCALES_AT, 0, 0)
}

/// What the linear service encodes for `n` rows of `matrix`, labelled `attn_q`, over a GPU whose pipelines allow
/// `max_threads` threads per group, leaving out the dispatches whose label contains one of `skipped`. Every dispatch
/// binds the codes, the scales, `x` and `y` at its first row, and the `none` buffer, with the column parameters of its
/// rows: the function checks them.
fn encode_skipping(matrix: WeightMatrix, half_dense: bool, n: usize, max_threads: u32, skipped: &[&str]) -> Vec<Dispatched> {
    let (mut gpu, calls) = service(max_threads, None);
    let (codes, scales) = (gpu.buffer(16).unwrap(), gpu.buffer(16).unwrap());
    let (x, y, none) = (gpu.buffer(16).unwrap(), gpu.buffer(16).unwrap(), gpu.buffer(16).unwrap());
    if !skipped.is_empty() {
        gpu.skip(Some(GpuSkipService::new(skipped.iter().map(|pattern| (*pattern).to_owned()).collect())));
    }
    let mut commands = gpu.commands(GpuQueue::Main).unwrap();
    let linear = LinearService::new(half_dense);
    let product = LinearMatrix::new(matrix, &codes, &scales, "attn_q");
    linear.encode(&mut gpu, &mut commands, product, Bind::new(&x, X_AT), Bind::new(&y, Y_AT), n, &none).unwrap();
    let (in_dim, out_dim) = (matrix.columns(), matrix.rows());
    let (mut names, mut barrier, mut seen) = (Vec::new(), false, Vec::new());
    for call in taken(&calls) {
        match call {
            GpuCall::Pipeline(_, name) => names.push(name),
            GpuCall::Barrier(_) => barrier = true,
            GpuCall::Dispatch(_, pipeline, binds, params, launch) => {
                let first = (binds[2].1 - X_AT) / (in_dim * 4);
                assert_eq!(binds, [(0, CODES_AT), (1, SCALES_AT), (2, X_AT + first * in_dim * 4), (3, Y_AT + first * out_dim * 4), (4, 0)]);
                let words = words(&params);
                let rows = words[2];
                assert_eq!(words, [in_dim as u32, out_dim as u32, rows, in_dim as u32, out_dim as u32, 0, 0, 1]);
                seen.push(Dispatched { kernel: names[pipeline].clone(), rows, first, launch, barrier });
                barrier = false;
            }
            GpuCall::Buffer(_)
            | GpuCall::MaxThreads(_)
            | GpuCall::Open(..)
            | GpuCall::NextPass(..)
            | GpuCall::Split(_)
            | GpuCall::Submit(_)
            | GpuCall::Wait(_)
            | GpuCall::SampleTimestamps
            | GpuCall::Device => {}
        }
    }
    seen
}

fn encode(matrix: WeightMatrix, half_dense: bool, n: usize) -> Vec<Dispatched> {
    encode_skipping(matrix, half_dense, n, 1024, &[])
}

#[test]
fn a_float_matrix_of_up_to_4_rows_runs_on_the_column_kernel_of_the_next_power_of_two() {
    // 64 outputs: 2 groups of 32 rows; 512 inputs: 2 blocks, so 2 SIMD groups.
    let m = matrix(ColumnFormat::F32, 512, 64);
    assert_eq!(encode(m, false, 1), [dispatched("column_f32_r1", 1, 0, [2, 1, 1], 64, 256, false)]);
    assert_eq!(encode(m, false, 2), [dispatched("column_f32_r2", 2, 0, [2, 1, 1], 64, 512, false)]);
    assert_eq!(encode(m, false, 3), [dispatched("column_f32_r4", 3, 0, [2, 1, 1], 64, 1024, false)]);
    assert_eq!(encode(m, true, 4), [dispatched("column_f32_r4", 4, 0, [2, 1, 1], 64, 1024, false)]);
}

#[test]
fn a_format_without_tiles_runs_in_groups_of_up_to_8_rows_one_after_the_other() {
    // 512 outputs: 16 groups; 2048 inputs: 8 blocks, so 8 SIMD groups.
    let m = matrix(ColumnFormat::Iq2Xxs, 2048, 512);
    let thirteen = [dispatched("column_iq2_xxs_r8", 8, 0, [16, 1, 1], 256, 8192, false), dispatched("column_iq2_xxs_r8", 5, 8, [16, 1, 1], 256, 8192, true)];
    assert_eq!(encode(m, true, 13), thirteen);
    let eleven = [dispatched("column_iq2_xxs_r8", 8, 0, [16, 1, 1], 256, 8192, false), dispatched("column_iq2_xxs_r4", 3, 8, [16, 1, 1], 256, 4096, true)];
    assert_eq!(encode(m, false, 11), eleven);
}

#[test]
fn from_5_rows_a_tiled_format_runs_on_one_tile_up_to_8_rows_and_two_above() {
    let m = matrix(ColumnFormat::Q4K, 2048, 512);
    assert_eq!(encode(m, false, 4), [dispatched("column_q4_k_r4", 4, 0, [16, 1, 1], 256, 4096, false)]);
    assert_eq!(encode(m, false, 5), [dispatched("column_frag_q4_k_rb1", 5, 0, [1, 16, 1], 256, 8192, false)]);
    assert_eq!(encode(m, false, 8), [dispatched("column_frag_q4_k_rb1", 8, 0, [1, 16, 1], 256, 8192, false)]);
    assert_eq!(encode(m, false, 9), [dispatched("column_frag_q4_k_rb2", 9, 0, [1, 16, 1], 256, 16384, false)]);
    assert_eq!(encode(m, false, 16), [dispatched("column_frag_q4_k_rb2", 16, 0, [1, 16, 1], 256, 16384, false)]);
    // 30 = 16 + 14: a remainder above 8 rows stays with the groups.
    assert_eq!(encode(m, false, 30), [dispatched("column_frag_q4_k_rb2", 30, 0, [2, 16, 1], 256, 16384, false)]);
}

#[test]
fn beyond_16_rows_a_remainder_of_8_rows_or_fewer_runs_beside_the_tiles() {
    let m = matrix(ColumnFormat::Q4K, 2048, 512);
    let tiles = |rows| dispatched("column_frag_q4_k_rb2", rows, 0, [rows.div_ceil(16) as usize, 16, 1], 256, 16384, false);
    // Up to 4 rows on the column kernel, alongside the tiles: no barrier.
    assert_eq!(encode(m, false, 17), [tiles(16), dispatched("column_q4_k_r1", 1, 16, [16, 1, 1], 256, 1024, false)]);
    assert_eq!(encode(m, false, 18), [tiles(16), dispatched("column_q4_k_r2", 2, 16, [16, 1, 1], 256, 2048, false)]);
    assert_eq!(encode(m, false, 20), [tiles(16), dispatched("column_q4_k_r4", 4, 16, [16, 1, 1], 256, 4096, false)]);
    // 5 to 8 rows on one tile.
    assert_eq!(encode(m, false, 21), [tiles(16), dispatched("column_frag_q4_k_rb1", 5, 16, [1, 16, 1], 256, 8192, false)]);
    assert_eq!(encode(m, false, 40), [tiles(32), dispatched("column_frag_q4_k_rb1", 8, 32, [1, 16, 1], 256, 8192, false)]);
}

#[test]
fn the_half_kernels_run_from_3_rows_on_the_block_formats_only() {
    let m = matrix(ColumnFormat::Q8_0, 2048, 512);
    assert_eq!(encode(m, true, 2), [dispatched("column_q8_0_r2", 2, 0, [16, 1, 1], 256, 2048, false)]);
    assert_eq!(encode(m, true, 3), [dispatched("column_frag_q8_0_rb1_h", 3, 0, [1, 16, 1], 256, 8192, false)]);
    assert_eq!(encode(m, false, 3), [dispatched("column_q8_0_r4", 3, 0, [16, 1, 1], 256, 4096, false)]);
    assert_eq!(encode(m, true, 12), [dispatched("column_frag_q8_0_rb2_h", 12, 0, [1, 16, 1], 256, 16384, false)]);
    let twenty =
        [dispatched("column_frag_q8_0_rb2_h", 16, 0, [1, 16, 1], 256, 16384, false), dispatched("column_q8_0_r4", 4, 16, [16, 1, 1], 256, 4096, false)];
    assert_eq!(encode(m, true, 20), twenty);
    // A float format has no half kernel: the float threshold and kernels stay.
    let f32 = matrix(ColumnFormat::F32, 2048, 512);
    assert_eq!(encode(f32, true, 3), [dispatched("column_f32_r4", 3, 0, [16, 1, 1], 256, 4096, false)]);
    assert_eq!(encode(f32, true, 5), [dispatched("column_frag_f32_rb1", 5, 0, [1, 16, 1], 256, 8192, false)]);
}

#[test]
fn many_rows_of_a_matrix_of_256_outputs_or_more_and_4096_inputs_or_fewer_run_on_stage_tiles() {
    let q4 = |in_dim, out_dim| matrix(ColumnFormat::Q4K, in_dim, out_dim);
    assert_eq!(encode(q4(2048, 512), true, 512), [dispatched("column_stage_q4_k", 512, 0, [8, 8, 1], 128, 0, false)]);
    assert_eq!(encode(q4(2048, 4096), true, 128), [dispatched("column_stage_q4_k", 128, 0, [2, 64, 1], 128, 0, false)]);
    assert_eq!(encode(q4(2048, 65_536), true, 56), [dispatched("column_stage_q4_k", 56, 0, [1, 1024, 1], 128, 0, false)]);
    // Below the stage rows of the shape: the half tiles (from 128 groups, 4 SIMD groups).
    assert_eq!(encode(q4(2048, 2048), true, 128), [dispatched("column_frag_q4_k_rb2_h", 128, 0, [8, 64, 1], 256, 16384, false)]);
    assert_eq!(encode(q4(2048, 65_536), true, 48), [dispatched("column_frag_q4_k_rb2_h", 48, 0, [3, 2048, 1], 128, 8192, false)]);
    // A long input, a narrow output or the float tiles keep the fragment kernel.
    assert_eq!(encode(q4(8192, 512), true, 512), [dispatched("column_frag_q4_k_rb2_h", 512, 0, [32, 16, 1], 256, 16384, false)]);
    assert_eq!(encode(q4(2048, 64), true, 512), [dispatched("column_frag_q4_k_rb2_h", 512, 0, [32, 2, 1], 256, 16384, false)]);
    assert_eq!(encode(q4(2048, 512), false, 512), [dispatched("column_frag_q4_k_rb2", 512, 0, [32, 16, 1], 256, 16384, false)]);
}

#[test]
fn the_simd_groups_follow_the_thread_limit_of_the_column_kernel_and_the_blocks_of_a_tile() {
    // A column kernel limited to 128 threads gets 4 SIMD groups instead of 8.
    let f32 = matrix(ColumnFormat::F32, 2048, 512);
    assert_eq!(encode_skipping(f32, false, 1, 128, &[]), [dispatched("column_f32_r1", 1, 0, [16, 1, 1], 128, 512, false)]);
    // Tiles: 4 SIMD groups from 128 groups of rows; one block gives one SIMD group and no threadgroup memory.
    let wide = matrix(ColumnFormat::Q4K, 2048, 4096);
    assert_eq!(encode(wide, false, 8), [dispatched("column_frag_q4_k_rb1", 8, 0, [1, 128, 1], 128, 4096, false)]);
    let short = matrix(ColumnFormat::Q8_0, 256, 512);
    assert_eq!(encode(short, false, 8), [dispatched("column_frag_q8_0_rb1", 8, 0, [1, 16, 1], 32, 0, false)]);
}

#[test]
fn each_dispatch_is_labelled_by_the_matrix_part_and_its_kernel() {
    let m = matrix(ColumnFormat::Q4K, 2048, 512);
    let tiles = dispatched("column_frag_q4_k_rb2", 16, 0, [1, 16, 1], 256, 16384, false);
    assert_eq!(encode_skipping(m, false, 20, 1024, &["attn_q column_q4_k_r4"]), [tiles]);
    // The left-out tiles leave the column kernel first in the command buffer.
    let columns = dispatched("column_q4_k_r4", 4, 16, [16, 1, 1], 256, 4096, false);
    assert_eq!(encode_skipping(m, false, 20, 1024, &["attn_q column_frag"]), [columns]);
    assert_eq!(encode_skipping(m, false, 20, 1024, &["attn_k"]).len(), 2);
}
