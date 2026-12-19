// The column kernels on matrix tiles of a decoded tile in threadgroup memory: a lab family,
// measured by `lab column --family mma`. It reuses the formats of the production column kernels.
#include "column_formats.h"

// y = x W^T on 8 x 8 matrix tiles: grid (column groups, row chunks of 8 RB S rows), S SIMD
// groups of 8 RB rows each. For each half super-block, the SIMD groups decode its four
// sub-blocks into a shared 128 x 32 tile (16 KB), then each multiplies its rows with it.
// Rows beyond p.rows are read but not stored.
template <class F, int RB>
kernel void column_mma(device const uint *codes [[buffer(0)]],
                       device const ushort *meta [[buffer(1)]],
                       device const float *x [[buffer(2)]],
                       device float *y [[buffer(3)]],
                       device const uint *route [[buffer(4)]],
                       constant ColumnParams &p [[buffer(5)]],
                       threadgroup float *shared [[threadgroup(0)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort sgs [[simdgroups_per_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup typename F::Shared t;
    F::load(t, tid, ushort(sgs * 32));
    const uint g = tg.x;
    const uint row0 = (tg.y * sgs + sg) * 8 * RB;
    const bool active = row0 < p.rows;
    simdgroup_float8x8 c[RB][4];
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c[rb][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    Gather gather;
    gather.w = shared;
    gather.lane = lane;
    const uint blocks = p.in_dim / 256;
    device const float *xr = x + ulong(row0) * p.in_stride;
    for (uint b = 0; b < blocks; ++b) {
        const uint at = g * blocks + b;
        const ushort m = F::META ? meta[at * 32 + lane] : ushort(0);
        device const uint *wq = codes + ulong(at) * F::WORDS * 32 + lane;
        for (ushort half_block = 0; half_block < 2; ++half_block) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (ushort e = 4 * half_block + sg; e < 4 * half_block + 4; e += sgs) {
                F::eighth(t, wq, m, e, gather);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!active) {
                continue;
            }
            device const float *xs = xr + b * 256 + half_block * 128;
            for (uint s = 0; s < 16; ++s) {
                simdgroup_float8x8 bm[4];
#pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_load(bm[j], shared + s * 8 * 32 + j * 8, 32);
                }
#pragma unroll
                for (uint rb = 0; rb < RB; ++rb) {
                    simdgroup_float8x8 a;
                    simdgroup_load(a, xs + ulong(rb * 8) * p.in_stride + s * 8, p.in_stride);
#pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_multiply_accumulate(c[rb][j], a, bm[j], c[rb][j]);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) {
        return;
    }
    threadgroup float *mine = shared + sg * RB * 8 * 32;
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(c[rb][j], mine + rb * 8 * 32 + j * 8, 32);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < RB * 8 * 32; e += 32) {
        const uint r = row0 + e / 32, n = g * 32 + e % 32;
        if (r < p.rows && n < p.out_dim) {
            y[ulong(r) * p.out_stride + n] = mine[e];
        }
    }
}

#define COLUMN_MMA(F, NAME)                                                                               \
    template [[host_name("column_mma_" NAME "_rb1")]] kernel decltype(column_mma<F, 1>) column_mma<F, 1>; \
    template [[host_name("column_mma_" NAME "_rb2")]] kernel decltype(column_mma<F, 2>) column_mma<F, 2>;

COLUMN_MMA(F32, "f32")
COLUMN_MMA(BF16, "bf16")
COLUMN_MMA(Q8_0, "q8_0")
COLUMN_MMA(Q4K, "q4_k")
COLUMN_MMA(Q5K, "q5_k")
