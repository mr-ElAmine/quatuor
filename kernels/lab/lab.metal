// Micro-benchmarks of the GPU itself: read bandwidth, dispatch cost, arithmetic peak,
// and the lane layout of a simdgroup matrix.
#include <metal_stdlib>
using namespace metal;

struct LabStreamParams {
    uint vectors_per_thread; // 16-byte vectors each thread reads
};

// A pure read stream: each thread sums a contiguous span of the source.
kernel void lab_read_stream(device const uint4 *src [[buffer(0)]],
                            device uint *dst [[buffer(1)]],
                            constant LabStreamParams &p [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    const device uint4 *base = src + ulong(gid) * p.vectors_per_thread;
    uint4 acc = uint4(0);
    for (uint i = 0; i < p.vectors_per_thread; ++i) {
        acc += base[i];
    }
    dst[gid] = acc.x + acc.y + acc.z + acc.w;
}

// The smallest dispatch: its duration is the fixed cost of one dispatch.
kernel void lab_noop(device uint *dst [[buffer(0)]],
                     uint gid [[thread_position_in_grid]]) {
    dst[gid] += 1u;
}

struct LabFmaParams {
    uint iterations;
};

// Arithmetic peak with every operand in registers: 8 independent FMA chains per thread.
kernel void lab_fma_peak(device float *dst [[buffer(0)]],
                         constant LabFmaParams &p [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
    float4 a0 = float4(float(gid) * 1e-6f), a1 = a0 + 0.25f;
    float4 x = float4(1.0000001f, 0.9999999f, 1.0000002f, 0.9999998f);
    float4 y = float4(1e-7f, -1e-7f, 2e-7f, -2e-7f);
    for (uint i = 0; i < p.iterations; ++i) {
        a0 = fma(a0, x, y);
        a1 = fma(a1, x, y);
    }
    float4 s = a0 + a1;
    dst[gid] = s.x + s.y + s.z + s.w;
}

// Scalar peak with 8 independent 4-wide FMA chains per thread, in float or in half.
template <typename T>
static void fma_peak8(device float *dst, uint iterations, uint gid) {
    typedef vec<T, 4> T4;
    T4 a[8];
    for (int c = 0; c < 8; ++c) {
        a[c] = T4(T(float(gid % 7) * 1e-3f + float(c) * 0.01f));
    }
    const T4 x = T4(T(0.999f), T(1.001f), T(0.998f), T(1.002f)), y = T4(T(1e-3f), T(-1e-3f), T(2e-3f), T(-2e-3f));
    for (uint i = 0; i < iterations; ++i) {
        for (int c = 0; c < 8; ++c) {
            a[c] = fma(a[c], x, y);
        }
    }
    T4 s = a[0];
    for (int c = 1; c < 8; ++c) {
        s += a[c];
    }
    dst[gid] = float(s.x + s.y + s.z + s.w);
}

kernel void lab_fma_peak8(device float *dst [[buffer(0)]], constant LabFmaParams &p [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    fma_peak8<float>(dst, p.iterations / 4, gid);
}

kernel void lab_fma_peak8_half(device float *dst [[buffer(0)]], constant LabFmaParams &p [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    fma_peak8<half>(dst, p.iterations / 4, gid);
}

// Arithmetic peak of the 8x8 simdgroup matrix multiply-accumulate, operands in registers.
kernel void lab_mma_peak(device float *dst [[buffer(0)]],
                         constant LabFmaParams &p [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
    simdgroup_float8x8 a = make_filled_simdgroup_matrix<float, 8, 8>(1.0000001f);
    simdgroup_float8x8 b = make_filled_simdgroup_matrix<float, 8, 8>(0.125f);
    simdgroup_float8x8 c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint i = 0; i < p.iterations; ++i) {
        simdgroup_multiply_accumulate(c, a, b, c);
    }
    float2 e = reinterpret_cast<thread float2 &>(c.thread_elements());
    dst[gid] = e.x + e.y;
}

// The same with 4 independent accumulators, in float, in half, and with half operands
// accumulated in float.
template <typename A, typename C>
static void mma_peak4(device float *dst, uint iterations, uint gid) {
    simdgroup_matrix<A, 8, 8> a = make_filled_simdgroup_matrix<A, 8, 8>(A(1.0001f));
    simdgroup_matrix<A, 8, 8> b = make_filled_simdgroup_matrix<A, 8, 8>(A(0.125f));
    simdgroup_matrix<C, 8, 8> c0 = make_filled_simdgroup_matrix<C, 8, 8>(C(0.0f)), c1 = c0, c2 = c0, c3 = c0;
    for (uint i = 0; i < iterations; ++i) {
        simdgroup_multiply_accumulate(c0, a, b, c0);
        simdgroup_multiply_accumulate(c1, a, b, c1);
        simdgroup_multiply_accumulate(c2, a, b, c2);
        simdgroup_multiply_accumulate(c3, a, b, c3);
    }
    dst[gid] = float(c0.thread_elements()[0] + c1.thread_elements()[0] + c2.thread_elements()[0] + c3.thread_elements()[0]);
}

kernel void lab_mma_peak4(device float *dst [[buffer(0)]], constant LabFmaParams &p [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    mma_peak4<float, float>(dst, p.iterations / 4, gid);
}

kernel void lab_mma_peak4_half(device float *dst [[buffer(0)]], constant LabFmaParams &p [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    mma_peak4<half, half>(dst, p.iterations / 4, gid);
}

kernel void lab_mma_peak4_mixed(device float *dst [[buffer(0)]], constant LabFmaParams &p [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    mma_peak4<half, float>(dst, p.iterations / 4, gid);
}

// Writes, for each lane of one simdgroup, which two matrix elements it owns.
// Lane l stores 2*l and 2*l+1 in its elements; the stored matrix is the map.
kernel void lab_lane_probe(device float *dst [[buffer(0)]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint gid [[thread_position_in_grid]]) {
    simdgroup_float8x8 m = make_filled_simdgroup_matrix<float, 8, 8>(-1.0f);
    reinterpret_cast<thread float2 &>(m.thread_elements()) = float2(float(2 * lane), float(2 * lane + 1));
    if (gid < 32) {
        simdgroup_store(m, dst, 8);
    }
}
