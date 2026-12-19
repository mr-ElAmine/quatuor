// Shared helpers of the kernels.
#pragma once
#include <metal_stdlib>
using namespace metal;

// One 8x8 simdgroup matrix is spread over the 32 lanes of a SIMD group: a lane owns two
// adjacent elements, M[row][col] and M[row][col + 1]. The layout below is the one
// `quatuor lab device` probes on the GPU.
struct Lane {
    ushort row;
    ushort col;
};

inline Lane lane_of(uint lane) {
    Lane l;
    l.row = ushort(((lane >> 2) & 4) | ((lane >> 1) & 3));
    l.col = ushort((((lane >> 2) & 2) << 1) | ((lane & 1) << 1));
    return l;
}

// c += a x b on 8x8 tiles whose elements stay in registers. The matrix objects live only
// inside the call, so the accumulator the caller keeps is a plain float2.
template <typename TA, typename TB>
__attribute__((always_inline)) inline void mma(thread float2 &c, vec<TA, 2> a, vec<TB, 2> b) {
    simdgroup_matrix<TA, 8, 8> A;
    simdgroup_matrix<TB, 8, 8> B;
    simdgroup_matrix<float, 8, 8> C, D;
    reinterpret_cast<thread vec<TA, 2> &>(A.thread_elements()) = a;
    reinterpret_cast<thread vec<TB, 2> &>(B.thread_elements()) = b;
    reinterpret_cast<thread float2 &>(C.thread_elements()) = c;
    simdgroup_multiply_accumulate(D, A, B, C);
    c = reinterpret_cast<thread float2 &>(D.thread_elements());
}

// The plan of a grouped expert product (model.metal, moe_count to moe_place): [0] the active
// experts, then for each its expert, the first entry of its pairs in the list and their
// count, then that list of pair indices (pair t * used + k is the k-th expert of row t).
constant constexpr uint PLAN_EXPERTS = 1, PLAN_START = 257, PLAN_COUNT = 513, PLAN_PAIRS = 769;

// The pairs of one tile of expert_stage (column.metal), listed by moe_scan.
constant constexpr uint TILE_PAIRS = 32;
// The tiles of THIN_PAIRS pairs or fewer, which expert_thin multiplies pair by pair
// (measured: 2, 4 and 8 within 2 % of each other on verify cycles).
constant constexpr uint THIN_PAIRS = 4;

inline float half_at(device const uchar *p) {
    return float(as_type<half>(ushort(ushort(p[0]) | (ushort(p[1]) << 8))));
}

// Shape of a linear map applied to a batch of activation rows.
struct LinearParams {
    uint in_dim;     // elements of an activation row
    uint out_dim;    // elements of an output row
    uint rows;       // activation rows
    uint in_stride;  // floats between two activation rows
    uint out_stride; // floats between two output rows
};
