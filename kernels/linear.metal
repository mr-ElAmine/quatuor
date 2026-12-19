// Linear maps y = x W^T whose weights stay in their GGUF format.
//
// One SIMD group computes 8*NT outputs for 8*RT activation rows on 8x8 matrix tiles:
// each lane dequantizes 16 weights of a 64-weight chunk once, for every activation row.
// The SIMD groups of a threadgroup split the input dimension and add up their parts.
// The layout follows llama.cpp's few-row kernel (ggml-metal/kernels/mul_mv_mma.metal,
// MIT licence).
#include "quant.h"

inline short lane_fm(ushort l) { return ((l / 4) & 4) + ((l / 2) % 4); }
inline short lane_fn(ushort l) { return ((l / 4) & 2) * 2 + (l % 2) * 2; }

template <short NT, short RT, uint BLOCK_BYTES, short NL, void (*DEQ)(device const uchar *, short, thread float4x4 &)>
kernel void linear_mma(device const uchar *w [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device float *y [[buffer(2)]],
                       constant LinearParams &p [[buffer(3)]],
                       threadgroup float *red [[threadgroup(0)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort nsg [[simdgroups_per_threadgroup]]) {
    const short fm = lane_fm(lane);
    const short fn = lane_fn(lane);
    const uint n0 = tg.x * (8 * NT);
    const uint r0 = tg.y * (8 * RT);
    const uint row_bytes = p.in_dim / (16 * NL) * BLOCK_BYTES;

    device const uchar *wr[NT];
    for (short t = 0; t < NT; ++t) {
        wr[t] = w + ulong(min(n0 + 8 * t + fm, p.out_dim - 1)) * row_bytes;
    }
    // Lane (fm, fn) holds activations k = 16*(fm/2) + 8*(fm%2) + s of rows fn and fn + 1.
    device const float4 *xr[RT][2];
    for (short rt = 0; rt < RT; ++rt) {
        for (short e = 0; e < 2; ++e) {
            const uint r = min(r0 + 8 * rt + fn + e, p.rows - 1);
            xr[rt][e] = reinterpret_cast<device const float4 *>(x + ulong(r) * p.in_stride) + 4 * (fm / 2) + 2 * (fm % 2);
        }
    }

    simdgroup_float8x8 mc[RT][NT];
    for (short rt = 0; rt < RT; ++rt) {
        for (short t = 0; t < NT; ++t) {
            mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const uint chunks = p.in_dim / 64;
    for (uint g = sg; g < chunks; g += nsg) {
        simdgroup_float8x8 mb[RT][8];
        for (short rt = 0; rt < RT; ++rt) {
            const float4 a0 = xr[rt][0][16 * g + 0];
            const float4 a1 = xr[rt][0][16 * g + 1];
            const float4 b0 = xr[rt][1][16 * g + 0];
            const float4 b1 = xr[rt][1][16 * g + 1];
            for (short s = 0; s < 4; ++s) {
                mb[rt][s].thread_elements()[0] = a0[s];
                mb[rt][s].thread_elements()[1] = b0[s];
                mb[rt][s + 4].thread_elements()[0] = a1[s];
                mb[rt][s + 4].thread_elements()[1] = b1[s];
            }
        }
        const uint ci = 4 * g + fn / 2;
        for (short t = 0; t < NT; ++t) {
            float4x4 wv;
            DEQ(wr[t] + (ci / NL) * BLOCK_BYTES, short(ci % NL), wv);
            for (short s = 0; s < 8; ++s) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = wv[s / 4][s % 4];
                ma.thread_elements()[1] = wv[s / 4 + 2][s % 4];
                for (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt][s], mc[rt][t]);
                }
            }
        }
    }

    // Element (fm, fn + e) of tile (rt, t) is output n0 + 8t + fm of row r0 + 8rt + fn + e.
    for (short rt = 0; rt < RT; ++rt) {
        for (short t = 0; t < NT; ++t) {
            red[((sg * RT + rt) * NT + t) * 64 + 2 * lane + 0] = mc[rt][t].thread_elements()[0];
            red[((sg * RT + rt) * NT + t) * 64 + 2 * lane + 1] = mc[rt][t].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = sg * 32 + lane; idx < uint(RT * NT * 64); idx += nsg * 32) {
        float sum = 0.0f;
        for (ushort s = 0; s < nsg; ++s) {
            sum += red[s * (RT * NT * 64) + idx];
        }
        const short rt = idx / (NT * 64);
        const short t = (idx / 64) % NT;
        const ushort l = (idx % 64) / 2;
        const short e = idx % 2;
        const uint n = n0 + 8 * t + lane_fm(l);
        const uint r = r0 + 8 * rt + lane_fn(l) + e;
        if (n < p.out_dim && r < p.rows) {
            y[ulong(r) * p.out_stride + n] = sum;
        }
    }
}

typedef decltype(linear_mma<1, 1, 144, 16, deq_q4k>) linear_mma_t;

#define LINEAR_MMA(NAME, BYTES, NL, DEQ)                                                                    \
    template [[host_name("linear_" NAME "_nt1_rt1")]] kernel linear_mma_t linear_mma<1, 1, BYTES, NL, DEQ>; \
    template [[host_name("linear_" NAME "_nt2_rt1")]] kernel linear_mma_t linear_mma<2, 1, BYTES, NL, DEQ>; \
    template [[host_name("linear_" NAME "_nt4_rt1")]] kernel linear_mma_t linear_mma<4, 1, BYTES, NL, DEQ>; \
    template [[host_name("linear_" NAME "_nt1_rt2")]] kernel linear_mma_t linear_mma<1, 2, BYTES, NL, DEQ>; \
    template [[host_name("linear_" NAME "_nt2_rt2")]] kernel linear_mma_t linear_mma<2, 2, BYTES, NL, DEQ>; \
    template [[host_name("linear_" NAME "_nt4_rt2")]] kernel linear_mma_t linear_mma<4, 2, BYTES, NL, DEQ>; \
    template [[host_name("linear_" NAME "_nt1_rt4")]] kernel linear_mma_t linear_mma<1, 4, BYTES, NL, DEQ>; \
    template [[host_name("linear_" NAME "_nt2_rt4")]] kernel linear_mma_t linear_mma<2, 4, BYTES, NL, DEQ>;

LINEAR_MMA("f32", 64, 1, deq_f32)
LINEAR_MMA("bf16", 32, 1, deq_bf16)
LINEAR_MMA("q8_0", 34, 2, deq_q8_0)
LINEAR_MMA("q4_k", 144, 16, deq_q4k)
LINEAR_MMA("q5_k", 176, 16, deq_q5k)
LINEAR_MMA("iq2_xxs", 66, 16, deq_iq2xxs)
LINEAR_MMA("iq2_xs", 74, 16, deq_iq2xs)
LINEAR_MMA("iq2_s", 82, 16, deq_iq2s)
LINEAR_MMA("iq1_m", 56, 16, deq_iq1m)
LINEAR_MMA("iq4_nl", 18, 2, deq_iq4nl)
