// Column kernels: y = x W^T for a few activation rows, on weights in the column layout
// (src/formats/repack.rs). Lane l of column group g computes output 32 g + l: the 32 lanes
// read their rows' code words side by side, 128 contiguous bytes per load, and every lane
// reads the same activations. The SIMD groups of a threadgroup split the super-blocks and
// add up their parts. The decoding of each format follows llama.cpp's (MIT).
//
// Measured on the M2 Pro (docs/experiences.md, E7): for IQ2 grids, tables in threadgroup
// memory and signs applied to 4 bytes at once beat float tables, `constant` grids and
// signs from popcount.
#include "column_formats.h"

// Dense: grid (column groups). Experts: grid (column groups, entries): entry p of the route
// names its expert (route[2 p]) and reads activation row p / used.
template <class F, int R, bool EXPERT, typename X = float>
kernel void column(device const uint *codes [[buffer(0)]],
                   device const ushort *meta [[buffer(1)]],
                   device const X *x [[buffer(2)]],
                   device float *y [[buffer(3)]],
                   device const uint *route [[buffer(4)]],
                   constant ColumnParams &p [[buffer(5)]],
                   threadgroup float *red [[threadgroup(0)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort sgs [[simdgroups_per_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup typename F::Shared t;
    F::load(t, sg * 32 + lane, sgs * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (EXPERT) {
        const uint expert = route[2 * tg.y];
        codes += ulong(expert) * p.expert_words;
        meta += ulong(expert) * p.expert_meta;
        x += ulong(tg.y / p.used) * p.in_stride;
        y += ulong(tg.y) * p.out_stride;
    }
    const uint g = tg.x;
    const uint blocks = p.in_dim / 256;
    Dot<R, X> dot;
    for (int r = 0; r < R; ++r) {
        dot.acc[r] = 0.0f;
    }
    dot.stride = p.in_stride;
    for (uint b = sg; b < blocks; b += sgs) {
        const uint at = g * blocks + b;
        const ushort m = F::META ? meta[at * 32 + lane] : ushort(0);
        dot.x = x + b * 256;
        decode<F>(t, codes + ulong(at) * F::WORDS * 32 + lane, m, dot);
    }
    column_store<R>(dot.acc, red, y, p, g * 32 + lane, sg, sgs, lane);
}


// silu(x G^T) * (x U^T): the gate and up projections of the same rows, combined. Dense:
// grid (column groups); experts: as in `column`. Threadgroup memory: 8 * groups * R * 32 bytes.
template <class F, int R, bool EXPERT, typename X = float>
kernel void column_glu(device const uint *codes_g [[buffer(0)]],
                       device const ushort *meta_g [[buffer(1)]],
                       device const uint *codes_u [[buffer(2)]],
                       device const ushort *meta_u [[buffer(3)]],
                       device const X *x [[buffer(4)]],
                       device X *y [[buffer(5)]],
                       device const uint *route [[buffer(6)]],
                       constant ColumnParams &p [[buffer(7)]],
                       threadgroup float *red [[threadgroup(0)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort sgs [[simdgroups_per_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup typename F::Shared t;
    F::load(t, sg * 32 + lane, sgs * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (EXPERT) {
        const uint expert = route[2 * tg.y];
        codes_g += ulong(expert) * p.expert_words;
        codes_u += ulong(expert) * p.expert_words;
        meta_g += ulong(expert) * p.expert_meta;
        meta_u += ulong(expert) * p.expert_meta;
        x += ulong(tg.y / p.used) * p.in_stride;
        y += ulong(tg.y) * p.out_stride;
    }
    const uint g = tg.x;
    const uint blocks = p.in_dim / 256;
    Dot<R, X> dg, du;
    for (int r = 0; r < R; ++r) {
        dg.acc[r] = 0.0f;
        du.acc[r] = 0.0f;
    }
    dg.stride = p.in_stride;
    du.stride = p.in_stride;
    for (uint b = sg; b < blocks; b += sgs) {
        const uint at = g * blocks + b;
        const ulong w = ulong(at) * F::WORDS * 32 + lane;
        dg.x = x + b * 256;
        du.x = x + b * 256;
        decode<F>(t, codes_g + w, F::META ? meta_g[at * 32 + lane] : ushort(0), dg);
        decode<F>(t, codes_u + w, F::META ? meta_u[at * 32 + lane] : ushort(0), du);
    }
    float ag[R], au[R];
    for (int r = 0; r < R; ++r) {
        ag[r] = dg.acc[r];
        au[r] = du.acc[r];
    }
    const uint n = g * 32 + lane;
    if (sgs > 1) {
        for (int r = 0; r < R; ++r) {
            red[((sg * R + r) * 2) * 32 + lane] = ag[r];
            red[((sg * R + r) * 2 + 1) * 32 + lane] = au[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) {
            return;
        }
        for (int r = 0; r < R; ++r) {
            ag[r] = 0.0f;
            au[r] = 0.0f;
            for (ushort s = 0; s < sgs; ++s) {
                ag[r] += red[((s * R + r) * 2) * 32 + lane];
                au[r] += red[((s * R + r) * 2 + 1) * 32 + lane];
            }
        }
    }
    if (n >= p.out_dim) {
        return;
    }
    for (int r = 0; r < R; ++r) {
        if (uint(r) < p.rows) {
            y[ulong(r) * p.out_stride + n] = X(ag[r] / (1.0f + exp(-ag[r])) * au[r] / half_unit<X>());
        }
    }
}

// The down projections of one row's experts, weighted by the router and summed: grid
// (column groups, rows), one SIMD group per expert of the row (`used` of them). Entry
// p = t * used + k of the route holds the k-th expert of row t and its weight (float bits);
// its input is row p of x.
template <class F, typename X = float>
kernel void expert_down(device const uint *codes [[buffer(0)]],
                        device const ushort *meta [[buffer(1)]],
                        device const X *x [[buffer(2)]],
                        device float *y [[buffer(3)]],
                        device const uint *route [[buffer(4)]],
                        constant ColumnParams &p [[buffer(5)]],
                        threadgroup float *red [[threadgroup(0)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort sgs [[simdgroups_per_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup typename F::Shared t;
    F::load(t, sg * 32 + lane, sgs * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint entry = tg.y * p.used + sg;
    const uint expert = route[2 * entry];
    const float weight = as_type<float>(route[2 * entry + 1]);
    codes += ulong(expert) * p.expert_words;
    meta += ulong(expert) * p.expert_meta;
    x += ulong(entry) * p.in_stride;
    const uint g = tg.x;
    const uint blocks = p.in_dim / 256;
    Dot<1, X> dot;
    dot.acc[0] = 0.0f;
    dot.stride = p.in_stride;
    for (uint b = 0; b < blocks; ++b) {
        const uint at = g * blocks + b;
        const ushort m = F::META ? meta[at * 32 + lane] : ushort(0);
        dot.x = x + b * 256;
        decode<F>(t, codes + ulong(at) * F::WORDS * 32 + lane, m, dot);
    }
    red[sg * 32 + lane] = dot.acc[0] * weight * half_unit<X>();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = g * 32 + lane;
    if (sg != 0 || n >= p.out_dim) {
        return;
    }
    float sum = 0.0f;
    for (ushort s = 0; s < sgs; ++s) {
        sum += red[s * 32 + lane];
    }
    y[ulong(tg.y) * p.out_stride + n] = sum;
}

// The products with R activation rows found anywhere: x[r] is the super-block's first input
// of row r.
template <int R, typename X = float>
struct Rows {
    typedef X T;
    float acc[R];
    device const X *x[R];

    COLUMN_INLINE void add(uint k, vec<X, 4> w0, vec<X, 4> w1, float scale) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            device const vec<X, 4> *xr = reinterpret_cast<device const vec<X, 4> *>(x[r] + k);
            acc[r] += scale * float(dot(w0, xr[0]) + dot(w1, xr[1]));
        }
    }
};

// R of an expert's pairs from `first`: gate and up products of their rows of x, then
// silu(g) u into their rows of y (one per pair). The SIMD groups split the super-blocks.
template <class F, int R, typename X>
COLUMN_INLINE void grouped_glu_rows(threadgroup typename F::Shared &t, device const uint *codes_g, device const ushort *meta_g,
                                    device const uint *codes_u, device const ushort *meta_u, device const X *x,
                                    device X *y, device const uint *pairs, uint first, uint count,
                                    constant ColumnParams &p, threadgroup float *red, uint g, ushort sg, ushort sgs, ushort lane) {
    Rows<R, X> dg, du;
    device const X *rows[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        rows[r] = x + ulong(pairs[first + min(uint(r), count - 1)] / p.used) * p.in_stride;
        dg.acc[r] = 0.0f;
        du.acc[r] = 0.0f;
    }
    const uint blocks = p.in_dim / 256;
    for (uint b = sg; b < blocks; b += sgs) {
        const uint at = g * blocks + b;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            dg.x[r] = rows[r] + b * 256;
            du.x[r] = rows[r] + b * 256;
        }
        const ulong w = ulong(at) * F::WORDS * 32 + lane;
        decode<F>(t, codes_g + w, F::META ? meta_g[at * 32 + lane] : ushort(0), dg);
        decode<F>(t, codes_u + w, F::META ? meta_u[at * 32 + lane] : ushort(0), du);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        red[((sg * R + r) * 2) * 32 + lane] = dg.acc[r];
        red[((sg * R + r) * 2 + 1) * 32 + lane] = du.acc[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = g * 32 + lane;
    if (sg == 0 && n < p.out_dim) {
        for (uint r = 0; r < min(uint(R), count); ++r) {
            float gs = 0.0f, us = 0.0f;
            for (ushort s = 0; s < sgs; ++s) {
                gs += red[((s * R + r) * 2) * 32 + lane];
                us += red[((s * R + r) * 2 + 1) * 32 + lane];
            }
            y[ulong(pairs[first + r]) * p.out_stride + n] = X(gs / (1.0f + exp(-gs)) * us / half_unit<X>());
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// silu(x G^T) * (x U^T) of the experts, grouped: each threadgroup takes one active expert
// of the plan and all its pairs, B at a time, so that their rows share its weights' decoding.
// B is 4, or 8 for big cycles: the wider variant needs more registers and threadgroup memory,
// which slow the small cycles. Grid (column groups, active experts at most); threadgroup
// memory 8 * groups * B * 32 bytes.
template <class F, typename X = float, uint B = 4>
kernel void expert_glu_grouped(device const uint *codes_g [[buffer(0)]],
                               device const ushort *meta_g [[buffer(1)]],
                               device const uint *codes_u [[buffer(2)]],
                               device const ushort *meta_u [[buffer(3)]],
                               device const X *x [[buffer(4)]],
                               device X *y [[buffer(5)]],
                               device const uint *plan [[buffer(6)]],
                               constant ColumnParams &p [[buffer(7)]],
                               threadgroup float *red [[threadgroup(0)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort sgs [[simdgroups_per_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= plan[0]) {
        return;
    }
    threadgroup typename F::Shared t;
    F::load(t, sg * 32 + lane, sgs * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint expert = plan[PLAN_EXPERTS + tg.y], start = plan[PLAN_START + tg.y], total = plan[PLAN_COUNT + tg.y];
    codes_g += ulong(expert) * p.expert_words;
    codes_u += ulong(expert) * p.expert_words;
    meta_g += ulong(expert) * p.expert_meta;
    meta_u += ulong(expert) * p.expert_meta;
    device const uint *pairs = plan + PLAN_PAIRS;
    for (uint first = start; first < start + total; first += B) {
        const uint count = min(B, start + total - first);
        if (count == 1) {
            grouped_glu_rows<F, 1, X>(t, codes_g, meta_g, codes_u, meta_u, x, y, pairs, first, count, p, red, tg.x, sg, sgs, lane);
        } else if (count == 2) {
            grouped_glu_rows<F, 2, X>(t, codes_g, meta_g, codes_u, meta_u, x, y, pairs, first, count, p, red, tg.x, sg, sgs, lane);
        } else if (B == 4 || count <= 4) {
            grouped_glu_rows<F, 4, X>(t, codes_g, meta_g, codes_u, meta_u, x, y, pairs, first, count, p, red, tg.x, sg, sgs, lane);
        } else {
            grouped_glu_rows<F, B, X>(t, codes_g, meta_g, codes_u, meta_u, x, y, pairs, first, count, p, red, tg.x, sg, sgs, lane);
        }
    }
}

// R of an expert's pairs from `first`: their rows of x (one per pair) through the matrix,
// times the pair's route weight, into their rows of y.
template <class F, int R, typename X>
COLUMN_INLINE void grouped_down_rows(threadgroup typename F::Shared &t, device const uint *codes, device const ushort *meta,
                                     device const X *x, device float *y, device const uint *route, device const uint *pairs,
                                     uint first, uint count, constant ColumnParams &p, threadgroup float *red, uint g, ushort sg,
                                     ushort sgs, ushort lane) {
    Rows<R, X> dot;
    device const X *rows[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        rows[r] = x + ulong(pairs[first + min(uint(r), count - 1)]) * p.in_stride;
        dot.acc[r] = 0.0f;
    }
    const uint blocks = p.in_dim / 256;
    for (uint b = sg; b < blocks; b += sgs) {
        const uint at = g * blocks + b;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            dot.x[r] = rows[r] + b * 256;
        }
        decode<F>(t, codes + ulong(at) * F::WORDS * 32 + lane, F::META ? meta[at * 32 + lane] : ushort(0), dot);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        red[(sg * R + r) * 32 + lane] = dot.acc[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = g * 32 + lane;
    if (sg == 0 && n < p.out_dim) {
        for (uint r = 0; r < min(uint(R), count); ++r) {
            float sum = 0.0f;
            for (ushort s = 0; s < sgs; ++s) {
                sum += red[(s * R + r) * 32 + lane];
            }
            const uint pair = pairs[first + r];
            y[ulong(pair) * p.out_stride + n] = sum * as_type<float>(route[2 * pair + 1]) * half_unit<X>();
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The down projection of the experts, grouped as in expert_glu_grouped: row `pair` of y
// gets that pair's output times its route weight. Grid (column groups, active experts at
// most); threadgroup memory 4 * groups * B * 32 bytes.
template <class F, typename X = float, uint B = 4>
kernel void expert_down_grouped(device const uint *codes [[buffer(0)]],
                                device const ushort *meta [[buffer(1)]],
                                device const X *x [[buffer(2)]],
                                device float *y [[buffer(3)]],
                                device const uint *route [[buffer(4)]],
                                device const uint *plan [[buffer(5)]],
                                constant ColumnParams &p [[buffer(6)]],
                                threadgroup float *red [[threadgroup(0)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort sgs [[simdgroups_per_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= plan[0]) {
        return;
    }
    threadgroup typename F::Shared t;
    F::load(t, sg * 32 + lane, sgs * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint expert = plan[PLAN_EXPERTS + tg.y], start = plan[PLAN_START + tg.y], total = plan[PLAN_COUNT + tg.y];
    codes += ulong(expert) * p.expert_words;
    meta += ulong(expert) * p.expert_meta;
    device const uint *pairs = plan + PLAN_PAIRS;
    for (uint first = start; first < start + total; first += B) {
        const uint count = min(B, start + total - first);
        if (count == 1) {
            grouped_down_rows<F, 1, X>(t, codes, meta, x, y, route, pairs, first, count, p, red, tg.x, sg, sgs, lane);
        } else if (count == 2) {
            grouped_down_rows<F, 2, X>(t, codes, meta, x, y, route, pairs, first, count, p, red, tg.x, sg, sgs, lane);
        } else if (B == 4 || count <= 4) {
            grouped_down_rows<F, 4, X>(t, codes, meta, x, y, route, pairs, first, count, p, red, tg.x, sg, sgs, lane);
        } else {
            grouped_down_rows<F, B, X>(t, codes, meta, x, y, route, pairs, first, count, p, red, tg.x, sg, sgs, lane);
        }
    }
}

// Lane l of an 8 x 8 matrix tile holds row fm and columns fn, fn + 1: returns (fn, fm).
COLUMN_INLINE ushort2 tile_coord(ushort lane) {
    const ushort quad = lane / 4;
    return ushort2((quad & 2) * 2 + (lane % 2) * 2, (quad & 4) + (lane / 2) % 4);
}

// y = x W^T on 8 x 8 matrix tiles filled in registers, with no threadgroup tile: y^T = W x^T,
// the weights being the left operand. Grid (row chunks of 8 RB rows, column groups): the
// chunks of a column group run side by side and share its weights in the caches. The SIMD
// groups of a threadgroup split the super-blocks and add their sums at the end. RB stays at
// 2 or less: 12 and 16 accumulator tiles per SIMD group are 3 to 10 times slower (measured).
// One step of column_frag: inputs k .. k + 7 of sub-block e, decoded for the 4 output tiles,
// times every row tile.
template <class F, int RB>
COLUMN_INLINE void frag_step(thread simdgroup_float8x8 (&c)[RB][4], device const uint *wq, device const float *x,
                             thread const uint2 *rows, thread const float2 *sc, uint k, ushort e, ushort s, ushort fn) {
    simdgroup_float8x8 a[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        reinterpret_cast<thread float2 &>(a[j].thread_elements()) =
            F::pair(wq + 8 * j, e, s, fn) * sc[j].x - sc[j].y;
    }
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
        simdgroup_float8x8 xt;
        reinterpret_cast<thread float2 &>(xt.thread_elements()) =
            float2(x[ulong(rows[rb].x) + k], x[ulong(rows[rb].y) + k]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            simdgroup_multiply_accumulate(c[rb][j], a[j], xt, c[rb][j]);
        }
    }
}

template <class F, int RB>
kernel void column_frag(device const uint *codes [[buffer(0)]],
                        [[maybe_unused]] device const ushort *meta [[buffer(1)]],
                        device const float *x [[buffer(2)]],
                        device float *y [[buffer(3)]],
                        [[maybe_unused]] device const uint *route [[buffer(4)]],
                        constant ColumnParams &p [[buffer(5)]],
                        threadgroup float *shared [[threadgroup(0)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort sgs [[simdgroups_per_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup typename F::Shared t;
    F::load(t, tid, ushort(sgs * 32));
    const ushort2 at_lane = tile_coord(lane);
    const ushort fn = at_lane.x, fm = at_lane.y;
    const uint g = tg.y, row0 = tg.x * 8 * RB;
    simdgroup_float8x8 c[RB][4];
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c[rb][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    // The two activation rows of this lane in each row tile (the last row stands in for
    // rows beyond p.rows, which are not stored).
    uint2 rows[RB];
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
        rows[rb] = uint2(min(row0 + 8 * rb + fn, p.rows - 1), min(row0 + 8 * rb + fn + 1, p.rows - 1)) * p.in_stride + fm;
    }
    const uint blocks = p.in_dim / 256;
    for (uint b = sg; b < blocks; b += sgs) {
        const uint at = g * blocks + b;
        device const uint *wq = codes + ulong(at) * F::WORDS * 32 + fm;
        for (ushort e = 0; e < 8; ++e) {
            float2 sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sc[j] = F::scale(wq + 8 * j, e);
            }
            for (ushort s = 0; s < 4; ++s) {
                frag_step<F, RB>(c, wq, x, rows, sc, b * 256 + 32 * e + 8 * s, e, s, fn);
            }
        }
    }
    // Tile (rb, j) holds y^T for outputs 32 g + 8 j .. and rows row0 + 8 rb ..: this lane
    // holds output 8 j + fm of rows 8 rb + fn and 8 rb + fn + 1.
    if (sgs > 1) {
        threadgroup float2 *part = (threadgroup float2 *)shared;
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                part[((sg * RB + rb) * 4 + j) * 32 + lane] = reinterpret_cast<thread float2 &>(c[rb][j].thread_elements());
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) {
            return;
        }
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 sum = 0.0f;
                for (ushort other = 0; other < sgs; ++other) {
                    sum += part[((other * RB + rb) * 4 + j) * 32 + lane];
                }
                reinterpret_cast<thread float2 &>(c[rb][j].thread_elements()) = sum;
            }
        }
    }
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
        const uint r = row0 + 8 * rb + fn;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint n = g * 32 + 8 * j + fm;
            const float2 v = reinterpret_cast<thread float2 &>(c[rb][j].thread_elements());
            if (n < p.out_dim) {
                if (r < p.rows) {
                    y[ulong(r) * p.out_stride + n] = v.x;
                }
                if (r + 1 < p.rows) {
                    y[ulong(r + 1) * p.out_stride + n] = v.y;
                }
            }
        }
    }
}

// Decoders of column_frag_h. In step s of sub-block e, a lane takes bytes s % 2 and s % 2 + 2
// of one code word: a word loaded once feeds every step that uses it (two, or four when its
// bytes hold the nibbles of two sub-blocks), and two values convert to half at once
// (0x6400 | q is the half 1024 + q). A chunk is the sub-blocks that share code words.
struct Q4KH {
    enum : uint { WORDS = Q4K::WORDS,
                  CHUNKS = 4,
                  SUBS = 2 };
    COLUMN_INLINE static half4 scales(device const uint *wq, ushort chunk) {
        const float2 lo = Q4K::scale(wq, 2 * chunk), hi = Q4K::scale(wq, 2 * chunk + 1);
        return half4(lo.x, lo.y, hi.x, hi.y);
    }
    COLUMN_INLINE static uint2 words(device const uint *wq, ushort chunk, ushort h, ushort fn) {
        return uint2(wq[(4 + 8 * chunk + 4 * h + fn / 2) * 32], 0);
    }
    COLUMN_INLINE static half2 decode(uint2 w, ushort, ushort e2, ushort s2, half4 sc) {
        const half2 v = as_type<half2>(((w.x >> (4 * e2 + 8 * s2)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        return e2 == 0 ? v * sc.x - sc.y : v * sc.z - sc.w;
    }
};
struct Q5KH {
    enum : uint { WORDS = Q5K::WORDS,
                  CHUNKS = 4,
                  SUBS = 2 };
    COLUMN_INLINE static half4 scales(device const uint *wq, ushort chunk) {
        const float2 lo = Q5K::scale(wq, 2 * chunk), hi = Q5K::scale(wq, 2 * chunk + 1);
        return half4(lo.x, lo.y, hi.x, hi.y);
    }
    // The low nibbles, then the word of fifth bits (bit e of byte i for value i of sub-block e).
    COLUMN_INLINE static uint2 words(device const uint *wq, ushort chunk, ushort h, ushort fn) {
        return uint2(wq[(12 + 8 * chunk + 4 * h + fn / 2) * 32], wq[(4 + 4 * h + fn / 2) * 32]);
    }
    COLUMN_INLINE static half2 decode(uint2 w, ushort chunk, ushort e2, ushort s2, half4 sc) {
        const uint low = (w.x >> (4 * e2 + 8 * s2)) & 0x000F000Fu;
        const uint high = ((w.y >> (8 * s2 + 2 * chunk + e2)) & 0x00010001u) << 4;
        const half2 v = as_type<half2>(low | high | 0x64006400u) - half2(1024.0h);
        return e2 == 0 ? v * sc.x - sc.y : v * sc.z - sc.w;
    }
};
struct Q8_0H {
    enum : uint { WORDS = Q8_0::WORDS,
                  CHUNKS = 8,
                  SUBS = 1 };
    COLUMN_INLINE static half4 scales(device const uint *wq, ushort chunk) {
        return half4(as_type<half2>(wq[(chunk / 2) * 32])[chunk % 2], 0.0h, 0.0h, 0.0h);
    }
    COLUMN_INLINE static uint2 words(device const uint *wq, ushort chunk, ushort h, ushort fn) {
        return uint2(wq[(4 + 8 * chunk + 4 * h + fn / 2) * 32], 0);
    }
    // Signed bytes: q ^ 0x80 is q + 128, so 0x6400 | (q ^ 0x80) is the half 1152 + q.
    COLUMN_INLINE static half2 decode(uint2 w, ushort, ushort, ushort s2, half4 sc) {
        const half2 v = as_type<half2>((((w.x >> (8 * s2)) & 0x00FF00FFu) ^ 0x00800080u) | 0x64006400u) - half2(1152.0h);
        return v * sc.x;
    }
};

COLUMN_INLINE void store_fragment(device float *y, constant ColumnParams &p, uint r, uint n, float2 v) {
    if (n < p.out_dim && r < p.rows) {
        y[ulong(r) * p.out_stride + n] = v.x;
        if (r + 1 < p.rows) {
            y[ulong(r + 1) * p.out_stride + n] = v.y;
        }
    }
}

// column_frag with the weights decoded in half by F (one of the decoders above), the inputs
// of each step taken in the decoders' order (the same for the weights and x, so the sums do
// not change), the products summed in float.
template <class F, int RB>
kernel void column_frag_h(device const uint *codes [[buffer(0)]],
                          [[maybe_unused]] device const ushort *meta [[buffer(1)]],
                          device const float *x [[buffer(2)]],
                          device float *y [[buffer(3)]],
                          [[maybe_unused]] device const uint *route [[buffer(4)]],
                          constant ColumnParams &p [[buffer(5)]],
                          threadgroup float *shared [[threadgroup(0)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          [[maybe_unused]] ushort tid [[thread_index_in_threadgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort sgs [[simdgroups_per_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const ushort2 at_lane = tile_coord(lane);
    const ushort fn = at_lane.x, fm = at_lane.y;
    const uint g = tg.y, row0 = tg.x * 8 * RB;
    float2 c[RB][4];
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c[rb][j] = 0.0f;
        }
    }
    // Input index fm of a step is k = 16 h + s2 + 4 (fm / 2) + 2 (fm % 2) of its sub-block.
    uint2 rows[RB];
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
        rows[rb] = uint2(min(row0 + 8 * rb + fn, p.rows - 1), min(row0 + 8 * rb + fn + 1, p.rows - 1)) * p.in_stride +
                   4 * (fm / 2) + 2 * (fm % 2);
    }
    const uint blocks = p.in_dim / 256;
    for (uint b = sg; b < blocks; b += sgs) {
        device const uint *wq = codes + ulong(g * blocks + b) * F::WORDS * 32 + fm;
        for (ushort chunk = 0; chunk < F::CHUNKS; ++chunk) {
            // The four lanes with the same fm share all four scale pairs.
            // Their fn / 2 is encoded in lane bits 3 and 0 (tile_coord).
            half4 sc[4];
            if (F::SUBS == 2) {
                const uint2 own = as_type<uint2>(F::scales(wq + 4 * fn, chunk));
#pragma unroll
                for (ushort j = 0; j < 4; ++j) {
                    const ushort source = (lane & 0x16) | ((j & 2) << 2) | (j & 1);
                    sc[j] = as_type<half4>(simd_shuffle(own, source));
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sc[j] = F::scales(wq + 8 * j, chunk);
                }
            }
#pragma unroll
            for (ushort h = 0; h < 2; ++h) {
                uint2 w[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    w[j] = F::words(wq + 8 * j, chunk, h, fn);
                }
#pragma unroll
                for (ushort e2 = 0; e2 < F::SUBS; ++e2) {
#pragma unroll
                    for (ushort s2 = 0; s2 < 2; ++s2) {
                        const uint k = b * 256 + 32 * (F::SUBS * chunk + e2) + 16 * h + s2;
                        half2 a[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            a[j] = F::decode(w[j], chunk, e2, s2, sc[j]);
                        }
#pragma unroll
                        for (int rb = 0; rb < RB; ++rb) {
                            const float2 xt = float2(x[ulong(rows[rb].x) + k], x[ulong(rows[rb].y) + k]);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                mma(c[rb][j], a[j], xt);
                            }
                        }
                    }
                }
            }
        }
    }
    if (sgs > 1) {
        threadgroup float2 *part = (threadgroup float2 *)shared;
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                part[((sg * RB + rb) * 4 + j) * 32 + lane] = c[rb][j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each SIMD group owns disjoint tiles of the output. Add each tile's
        // partial sums in their original order, then store it directly.
        for (ushort tile = sg; tile < RB * 4; tile += sgs) {
            float2 sum = 0.0f;
            for (ushort other = 0; other < sgs; ++other) {
                sum += part[(other * RB * 4 + tile) * 32 + lane];
            }
            store_fragment(y, p, row0 + 8 * (tile / 4) + fn, g * 32 + 8 * (tile % 4) + fm, sum);
        }
        return;
    }
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            store_fragment(y, p, row0 + 8 * rb + fn, g * 32 + 8 * j + fm, c[rb][j]);
        }
    }
}

// The sink of column_stage's decoders: inputs k .. k + 7 of a step, scaled, go to the staged
// column in the order of the matrix tiles (input l = 8 j + c of a step is input 4 c + j), so
// inputs k + j and k + 4 + j land side by side at 8 j + k / 4.
struct StageSink {
    threadgroup half *column;
    uint first; // the step's first input in its super-block
    COLUMN_INLINE void add(uint k, float4 w0, float4 w1, float scale) {
        const uint at = (k - first) / 4;
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            *reinterpret_cast<threadgroup half2 *>(column + 8 * j + at) = half2(half(w0[j] * scale), half(w1[j] * scale));
        }
    }
};

// y = x W^T on tiles of 64 rows by 64 columns, for big cycles. At each step of 32 inputs,
// threads 0 .. 63 decode the step's weights of one column each into a stage in threadgroup
// memory; then each SIMD group multiplies its 32 rows by its 32 columns on 8 x 8 matrix
// tiles, with 16 accumulators in registers. Two stages take the steps in turn, so one
// barrier per step separates the writes of a stage from its reads. Input l = 8 j + c of a
// step (matrix step j of 4, lane column c) is input 4 c + j of the step, for the weights and
// x alike: a lane reads 4 inputs of each of its rows at once. Each weight is decoded once
// per 64 rows (once per 16 in column_frag_h). Grid (row tiles, pairs of column groups);
// 128 threads.
template <class F>
kernel void column_stage(device const uint *codes [[buffer(0)]],
                         device const ushort *meta [[buffer(1)]],
                         device const float *x [[buffer(2)]],
                         device float *y [[buffer(3)]],
                         constant ColumnParams &p [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup typename F::Shared t;
    threadgroup half stage[2 * 64 * STAGE_STRIDE];
    F::load(t, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ushort2 at_lane = tile_coord(lane);
    const ushort fn = at_lane.x, fm = at_lane.y;
    const uint groups = (p.out_dim + 31) / 32, blocks = p.in_dim / 256;
    // The staging thread's column: row tid % 32 of column group 2 tg.y + tid / 32.
    const uint staged = 2 * tg.y + tid / 32;
    const bool stages = tid < 64 && staged < groups;
    device const uint *wq = codes + ulong(staged) * blocks * F::WORDS * 32 + tid % 32;
    device const ushort *mq = meta + ulong(staged) * blocks * 32 + tid % 32;
    // This SIMD group's 32 columns (group g) and 32 rows from row0.
    const uint g = 2 * tg.y + (sg & 1), row0 = tg.x * 64 + 32 * (sg >> 1);
    const bool works = g < groups && row0 < p.rows;
    uint rows[4][2];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            rows[r][e] = min(row0 + 8 * r + fn + e, p.rows - 1) * p.in_stride + 4 * fm;
        }
    }
    float2 c[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            c[i][r] = 0.0f;
        }
    }
    const uint steps = p.in_dim / 32;
    for (uint step = 0; step < steps; ++step) {
        threadgroup half *st = stage + (step & 1) * 64 * STAGE_STRIDE;
        if (stages) {
            const uint b = step / 8, e = step % 8;
            StageSink sink{st + tid * STAGE_STRIDE, 32 * e};
            F::eighth(t, wq + ulong(b) * F::WORDS * 32, F::META ? mq[b * 32] : ushort(0), ushort(e), sink);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (works) {
            float4 xv[4][2];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    xv[r][e] = *reinterpret_cast<device const float4 *>(x + ulong(rows[r][e]) + 32 * step);
                }
            }
            threadgroup const half *mine = st + 32 * (sg & 1) * STAGE_STRIDE;
#pragma unroll
            for (ushort j = 0; j < 4; ++j) {
                half2 a[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    a[i] = *reinterpret_cast<threadgroup const half2 *>(mine + (8 * i + fm) * STAGE_STRIDE + 8 * j + fn);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float2 b = float2(xv[r][0][j], xv[r][1][j]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        mma(c[i][r], a[i], b);
                    }
                }
            }
        }
    }
    if (!works) {
        return;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint n = g * 32 + 8 * i + fm;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint row = row0 + 8 * r + fn;
            if (n < p.out_dim) {
                if (row < p.rows) {
                    y[ulong(row) * p.out_stride + n] = c[i][r].x;
                }
                if (row + 1 < p.rows) {
                    y[ulong(row + 1) * p.out_stride + n] = c[i][r].y;
                }
            }
        }
    }
}
#define COLUMN_STAGE(F, NAME) template [[host_name("column_stage_" NAME)]] kernel decltype(column_stage<F>) column_stage<F>;
COLUMN_STAGE(Q4K, "q4_k")
COLUMN_STAGE(Q5K, "q5_k")
COLUMN_STAGE(Q8_0, "q8_0")
COLUMN_STAGE(F32, "f32")
COLUMN_STAGE(BF16, "bf16")

#define COLUMN_FRAG_H(F, NAME) \
    template [[host_name("column_frag_" NAME "_rb1_h")]] kernel decltype(column_frag_h<F, 1>) column_frag_h<F, 1>; \
    template [[host_name("column_frag_" NAME "_rb2_h")]] kernel decltype(column_frag_h<F, 2>) column_frag_h<F, 2>; \
    template [[host_name("column_frag_" NAME "_rb3_h")]] kernel decltype(column_frag_h<F, 3>) column_frag_h<F, 3>; \
    template [[host_name("column_frag_" NAME "_rb4_h")]] kernel decltype(column_frag_h<F, 4>) column_frag_h<F, 4>;
COLUMN_FRAG_H(Q4KH, "q4_k")
COLUMN_FRAG_H(Q5KH, "q5_k")
COLUMN_FRAG_H(Q8_0H, "q8_0")

#define COLUMN_FRAG(F, NAME) \
    template [[host_name("column_frag_" NAME "_rb1")]] kernel decltype(column_frag<F, 1>) column_frag<F, 1>; \
    template [[host_name("column_frag_" NAME "_rb2")]] kernel decltype(column_frag<F, 2>) column_frag<F, 2>;

#define COLUMN_DENSE(F, NAME, R) \
    template [[host_name("column_" NAME "_r" #R)]] kernel decltype(column<F, R, false>) column<F, R, false>; \
    template [[host_name("glu_" NAME "_r" #R)]] kernel decltype(column_glu<F, R, false>) column_glu<F, R, false>;
#define COLUMN_FORMAT(F, NAME) \
    COLUMN_DENSE(F, NAME, 1) \
    COLUMN_DENSE(F, NAME, 2) \
    COLUMN_DENSE(F, NAME, 4) \
    COLUMN_DENSE(F, NAME, 8) \
    template [[host_name("expert_" NAME)]] kernel decltype(column<F, 1, true>) column<F, 1, true>; \
    template [[host_name("expert_glu_" NAME)]] kernel decltype(column_glu<F, 1, true>) column_glu<F, 1, true>; \
    template [[host_name("expert_down_" NAME)]] kernel decltype(expert_down<F>) expert_down<F>; \
    template [[host_name("expert_glu_grouped_" NAME)]] kernel decltype(expert_glu_grouped<F>) expert_glu_grouped<F>; \
    template [[host_name("expert_down_grouped_" NAME)]] kernel decltype(expert_down_grouped<F>) expert_down_grouped<F>; \
    template [[host_name("expert_glu_grouped_" NAME "_b8")]] kernel decltype(expert_glu_grouped<F, float, 8>) expert_glu_grouped<F, float, 8>; \
    template [[host_name("expert_down_grouped_" NAME "_b8")]] kernel decltype(expert_down_grouped<F, float, 8>) expert_down_grouped<F, float, 8>;

// The expert kernels on half inputs: products in half precision, sums in float; the
// gate and up kernels write halves.
#define COLUMN_EXPERT_HALF(F, NAME) \
    template [[host_name("expert_glu_h_" NAME)]] kernel decltype(column_glu<F, 1, true, half>) column_glu<F, 1, true, half>; \
    template [[host_name("expert_down_h_" NAME)]] kernel decltype(expert_down<F, half>) expert_down<F, half>; \
    template [[host_name("expert_glu_grouped_h_" NAME)]] kernel decltype(expert_glu_grouped<F, half>) expert_glu_grouped<F, half>; \
    template [[host_name("expert_down_grouped_h_" NAME)]] kernel decltype(expert_down_grouped<F, half>) expert_down_grouped<F, half>; \
    template [[host_name("expert_glu_grouped_h_" NAME "_b8")]] kernel decltype(expert_glu_grouped<F, half, 8>) expert_glu_grouped<F, half, 8>; \
    template [[host_name("expert_down_grouped_h_" NAME "_b8")]] kernel decltype(expert_down_grouped<F, half, 8>) expert_down_grouped<F, half, 8>;

COLUMN_FORMAT(F32, "f32")
COLUMN_FORMAT(BF16, "bf16")
COLUMN_FORMAT(Q8_0, "q8_0")
COLUMN_FORMAT(Q4K, "q4_k")
COLUMN_FORMAT(Q5K, "q5_k")
COLUMN_FORMAT(Iq2Xxs, "iq2_xxs")
COLUMN_EXPERT_HALF(Iq2XxsH, "iq2_xxs")
COLUMN_FORMAT(Iq2Xs, "iq2_xs")
COLUMN_EXPERT_HALF(Iq2Xs, "iq2_xs")
COLUMN_FORMAT(Iq2S, "iq2_s")
COLUMN_EXPERT_HALF(Iq2S, "iq2_s")
COLUMN_FORMAT(Iq1M, "iq1_m")
COLUMN_EXPERT_HALF(Iq1M, "iq1_m")

// The entry decoders of the formats of big grids keep them in bytes in threadgroup memory. An
// entry becomes halves when decoded, once per tile in expert_stage. With the grids in halves,
// the grid and the stages of IQ2_S fill 30 KB of threadgroup memory, one threadgroup per core;
// in bytes, down takes 24 % (IQ2_S) and 7 % (IQ2_XS) less time on the 1 024-row cycles of the
// model, with the same weights. IQ2_XXS keeps its half tables: there, the conversion costs 14
// to 21 %. The IQ2_S signs come from their bits; the 128 IQ2_XS sign patterns (bit 7 the
// parity of the 7 others) sit in a table of 2 KB, which takes 3 % less time than computing
// them on the 1 024-row cycles, with the same results. expert_thin, which has no stages,
// takes the IQ2_XS grid in halves too (Iq2XsT).
struct Iq2XsC {
    enum : uint { WORDS = 18,
                  META = 1 };
    struct Shared {
        uint2 grid[512];
        uint4 sign[128];
    };
    COLUMN_INLINE static void load(threadgroup Shared &t, ushort tid, ushort threads) {
        for (ushort i = tid; i < 512; i += threads) {
            t.grid[i] = grid_bytes(iq2xs_grid[i]);
            if (i < 128) {
                t.sign[i] = by_steps(ksigns_iq2xs_h[i]);
            }
        }
    }
    COLUMN_INLINE static void entry(threadgroup Shared &t, device const uint *wq, ushort m, ushort ib32, ushort l, thread uint4 &w,
                                    thread half &scale) {
        const uint e = (wq[(2 * ib32 + l / 2) * 32] >> (16 * (l & 1))) & 0xFFFF;
        w = byte_halves(t.grid[e & 511]) ^ t.sign[e >> 9];
        const uint s = byte_of(wq[16 * 32], wq[17 * 32], ib32);
        scale = half(16.0f * float(as_type<half>(m)) * (0.5f + float(l < 2 ? s & 0xF : s >> 4)));
    }
};

struct Iq2SC {
    enum : uint { WORDS = 20,
                  META = 1 };
    struct Shared {
        uint2 grid[1024];
    };
    COLUMN_INLINE static void load(threadgroup Shared &t, ushort tid, ushort threads) {
        for (ushort i = tid; i < 1024; i += threads) {
            t.grid[i] = grid_bytes(iq2s_grid[i]);
        }
    }
    COLUMN_INLINE static void entry(threadgroup Shared &t, device const uint *wq, ushort m, ushort ib32, ushort l, thread uint4 &w,
                                    thread half &scale) {
        const uint qh = byte_of(wq[16 * 32], wq[17 * 32], ib32), s = byte_of(wq[18 * 32], wq[19 * 32], ib32);
        const uint idx = ((wq[ib32 * 32] >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
        w = byte_halves(t.grid[idx]) ^ sign_halves((wq[(8 + ib32) * 32] >> (8 * l)) & 0xFF);
        scale = half(16.0f * float(as_type<half>(m)) * (0.5f + float(l < 2 ? s & 0xF : s >> 4)));
    }
};

// IQ2_XS for expert_thin, which has no stages: the grid in halves of value / 64 and the sign
// patterns as masks of the half sign bits (ksigns_iq2xs, whose 8th bit is the parity of the
// others), both in their natural order. An entry costs two lookups and one XOR. Against
// Iq2XsC's bytes and computed signs, on verify cycles of 16 streams: 20 % less time in
// expert_thin_down_iq2_xs, the same results. (IQ2_S the same way, its 1 024 entries and 256
// sign masks in 20 KB, took 10 % more time.)
struct Iq2XsT {
    enum : uint { WORDS = 18,
                  META = 1 };
    struct Shared {
        uint4 grid[512];
        uint4 sign[128];
    };
    COLUMN_INLINE static void load(threadgroup Shared &t, ushort tid, ushort threads) {
        for (ushort i = tid; i < 512; i += threads) {
            const ulong g = iq2xs_grid[i];
            uint4 r;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                r[k] = as_type<uint>(half2(half(uint(g >> (16 * k)) & 0xFF), half(uint(g >> (16 * k + 8)) & 0xFF)) * 0.015625h);
            }
            t.grid[i] = r;
            if (i < 128) {
                t.sign[i] = ksigns_iq2xs_h[i];
            }
        }
    }
    COLUMN_INLINE static void entry(threadgroup Shared &t, device const uint *wq, ushort m, ushort ib32, ushort l, thread uint4 &w,
                                    thread half &scale) {
        const uint e = (wq[(2 * ib32 + l / 2) * 32] >> (16 * (l & 1))) & 0xFFFF;
        w = t.grid[e & 511] ^ t.sign[e >> 9];
        const uint s = byte_of(wq[16 * 32], wq[17 * 32], ib32);
        scale = half(16.0f * float(as_type<half>(m)) * (0.5f + float(l < 2 ? s & 0xF : s >> 4)));
    }
};

// Output n of a pair of expert_stage or expert_thin: PART 0 (gate) stores it; PART 1 (up)
// stores silu(gate) times it in half, divided by 64 to stay in the half range; PART 2 (down)
// stores it times the pair's route weight, and the 64 back.
template <int PART>
COLUMN_INLINE void expert_store(device float *y, device const float *gate, device const uint *route, uint pair, uint n, float v,
                                constant ColumnParams &p) {
    const ulong at = ulong(pair) * p.out_stride + n;
    if (PART == 0) {
        y[at] = v;
    } else if (PART == 1) {
        const float gs = gate[at];
        reinterpret_cast<device half *>(y)[at] = half(gs / (1.0f + exp(-gs)) * v / 64.0f);
    } else {
        y[at] = v * as_type<float>(route[2 * pair + 1]) * 64.0f;
    }
}

// The tables of expert_thin for the entry decoder E. By default E's own, whose entries come in
// the order of by_steps and are put back in order. NATURAL: tables in which E::entry gives
// values 0 to 3 in w.xy and 4 to 7 in w.zw, without that reordering.
template <class E>
struct Thin {
    enum : bool { NATURAL = false };
    COLUMN_INLINE static void load(threadgroup typename E::Shared &t, ushort tid, ushort threads) {
        E::load(t, tid, threads);
    }
};

// IQ2_XXS: the half tables in their own order. Measured against the order of by_steps, on
// verify cycles of 16 streams: 7 to 13 % less time in its kernels, the same results. (IQ1_M
// on a grid re-laid at load gained nothing; the signs computed from their bits instead of
// the second table took 30 % more time.)
template <>
struct Thin<Iq2XxsE> {
    enum : bool { NATURAL = true };
    COLUMN_INLINE static void load(threadgroup Iq2XxsE::Shared &t, ushort tid, ushort threads) {
        Iq2XxsH::load(t, tid, threads);
    }
};

// IQ2_XS: its own natural tables (Iq2XsT).
template <>
struct Thin<Iq2XsT> {
    enum : bool { NATURAL = true };
    COLUMN_INLINE static void load(threadgroup Iq2XsT::Shared &t, ushort tid, ushort threads) {
        Iq2XsT::load(t, tid, threads);
    }
};

// One SIMD group of expert_thin: the 32 columns of group g for a tile of R pairs, R at most
// THIN_PAIRS. Each lane decodes the weights of its column as expert_stage_tile does and
// multiplies them with the R rows of x itself, in half precision with sums in float: a
// matrix tile of expert_stage would compute 8 pairs whatever R is.
template <class E, int PART, int R>
COLUMN_INLINE void expert_thin_tile(threadgroup typename E::Shared &t, device const uint *codes, device const ushort *meta,
                                    device const half *x, device float *y, device const uint *pairs, device const uint *route,
                                    device const float *gate, constant ColumnParams &p, uint g, ushort lane) {
    const uint blocks = p.in_dim / 256;
    device const half *rows[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        rows[r] = x + ulong(PART == 2 ? pairs[r] : pairs[r] / p.used) * p.in_stride;
        acc[r] = 0.0f;
    }
    device const uint *wq = codes + ulong(g) * blocks * E::WORDS * 32 + lane;
    device const ushort *mq = meta + ulong(g) * blocks * 32 + lane;
    for (uint b = 0; b < blocks; ++b) {
        device const uint *wb = wq + ulong(b) * E::WORDS * 32;
        const ushort m = E::META ? mq[b * 32] : ushort(0);
        for (ushort ib32 = 0; ib32 < 8; ++ib32) {
#pragma unroll
            for (ushort l = 0; l < 4; ++l) {
                uint4 w;
                half sc;
                E::entry(t, wb, m, ib32, l, w, sc);
                // Values 0 to 3, then 4 to 7: from the order of by_steps unless the tables
                // give them so.
                const half4 lo = as_type<half4>(Thin<E>::NATURAL ? w.xy : uint2((w.x & 0xFFFF) | (w.y << 16), (w.z & 0xFFFF) | (w.w << 16)));
                const half4 hi = as_type<half4>(Thin<E>::NATURAL ? w.zw : uint2((w.x >> 16) | (w.y & 0xFFFF0000), (w.z >> 16) | (w.w & 0xFFFF0000)));
                const uint k = b * 256 + 32 * ib32 + 8 * l;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint4 xq = *reinterpret_cast<device const uint4 *>(rows[r] + k);
                    acc[r] += float(sc) * float(dot(lo, as_type<half4>(xq.xy)) + dot(hi, as_type<half4>(xq.zw)));
                }
            }
        }
    }
    const uint n = g * 32 + lane;
    if (n < p.out_dim) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            expert_store<PART>(y, gate, route, pairs[r], n, acc[r], p);
        }
    }
}

// One SIMD group of expert_stage: the 32 columns of group g for FM matrix tiles of 8 of its
// tile's `live` pairs (the rows past them repeat the last). At each step of 32 inputs, lane c
// decodes the step's 32 weights of column c into the SIMD group's own stage, in the order of
// the matrix tiles (input 8 j + c' of the stage is input 4 c' + j of the step, as in
// column_stage); then the SIMD group multiplies them by its rows of x, read through the plan.
// PART 0: y[pair] = the sums (gate; x rows are the pairs' activation rows). PART 1: half
// y[pair] = silu(gate[pair]) times the sums, over 64 (up). PART 2: y[pair] = the sums times
// the pair's route weight, times 64 (down; x rows are the pairs' rows that mode 1 wrote). The
// 64 comes from the grids, in halves of value / 64.
template <class E, int PART, int FM>
COLUMN_INLINE void expert_stage_tile(threadgroup typename E::Shared &t, threadgroup half *stage, device const uint *codes,
                                     device const ushort *meta, device const half *x, device float *y, device const uint *pairs,
                                     uint live, device const uint *route, device const float *gate, constant ColumnParams &p,
                                     uint g, ushort lane) {
    const ushort2 at_lane = tile_coord(lane);
    const ushort fn = at_lane.x, fm = at_lane.y;
    const uint blocks = p.in_dim / 256;
    uint rows[FM][2];
#pragma unroll
    for (int r = 0; r < FM; ++r) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint pair = pairs[min(uint(8 * r + fn + e), live - 1)];
            rows[r][e] = (PART == 2 ? pair : pair / p.used) * p.in_stride + 4 * fm;
        }
    }
    float2 c[4][FM];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int r = 0; r < FM; ++r) {
            c[i][r] = 0.0f;
        }
    }
    device const uint *wq = codes + ulong(g) * blocks * E::WORDS * 32 + lane;
    device const ushort *mq = meta + ulong(g) * blocks * 32 + lane;
    threadgroup half *column = stage + lane * STAGE_STRIDE;
    for (uint b = 0; b < blocks; ++b) {
        device const uint *wb = wq + ulong(b) * E::WORDS * 32;
        const ushort m = E::META ? mq[b * 32] : ushort(0);
        for (ushort ib32 = 0; ib32 < 8; ++ib32) {
#pragma unroll
            for (ushort l = 0; l < 4; ++l) {
                uint4 w;
                half sc;
                E::entry(t, wb, m, ib32, l, w, sc);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    *reinterpret_cast<threadgroup half2 *>(column + 8 * s + 2 * l) = as_type<half2>(w[s]) * sc;
                }
            }
            const uint k = b * 256 + 32 * ib32;
            half4 xv[FM][2];
#pragma unroll
            for (int r = 0; r < FM; ++r) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    xv[r][e] = *reinterpret_cast<device const half4 *>(x + ulong(rows[r][e]) + k);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (ushort j = 0; j < 4; ++j) {
                half2 a[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    a[i] = *reinterpret_cast<threadgroup const half2 *>(stage + (8 * i + fm) * STAGE_STRIDE + 8 * j + fn);
                }
#pragma unroll
                for (int r = 0; r < FM; ++r) {
                    const float2 bv = float2(xv[r][0][j], xv[r][1][j]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        mma(c[i][r], a[i], bv);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint n = g * 32 + 8 * i + fm;
#pragma unroll
        for (int r = 0; r < FM; ++r) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const uint row = 8 * r + fn + e;
                if (row < live && n < p.out_dim) {
                    expert_store<PART>(y, gate, route, pairs[row], n, c[i][r][e], p);
                }
            }
        }
    }
}

// y = x W^T for the pairs of each active expert, on tiles of TILE_PAIRS pairs of one expert
// (listed by moe_scan) by 128 columns: each SIMD group takes 32 columns and decodes each of
// their weights once for the tile's pairs, into its own stage. A tile of fewer pairs runs only
// the matrix tiles that hold them; a tile of THIN_PAIRS pairs or fewer is left to
// expert_thin. Against decoding in registers for 16 pairs at a time, on the 1 024-row cycles
// of the model: gate and up take 29 to 40 % less time. Grid (column groups / 4, tiles at
// most); 128 threads.
template <class E, int PART>
kernel void expert_stage(device const uint *codes [[buffer(0)]],
                         device const ushort *meta [[buffer(1)]],
                         device const half *x [[buffer(2)]],
                         device float *y [[buffer(3)]],
                         device const uint *plan [[buffer(4)]],
                         device const uint *route [[buffer(5)]],
                         device const float *gate [[buffer(6)]],
                         device const uint *tiles [[buffer(7)]],
                         constant ColumnParams &p [[buffer(8)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= tiles[0]) {
        return;
    }
    const uint tile = tiles[1 + tg.y], place = tile & 0xFFFF, first = (tile >> 16) * TILE_PAIRS;
    const uint expert = plan[PLAN_EXPERTS + place], live = min(TILE_PAIRS, plan[PLAN_COUNT + place] - first);
    if (live <= THIN_PAIRS) {
        return;
    }
    threadgroup typename E::Shared t;
    threadgroup half stage[4 * 32 * STAGE_STRIDE];
    E::load(t, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uint *pairs = plan + PLAN_PAIRS + plan[PLAN_START + place] + first;
    const uint g = tg.x * 4 + sg;
    if (g * 32 >= p.out_dim) {
        return;
    }
    codes += ulong(expert) * p.expert_words;
    meta += ulong(expert) * p.expert_meta;
    threadgroup half *mine = stage + sg * 32 * STAGE_STRIDE;
    switch ((live + 7) / 8) {
    case 1:
        expert_stage_tile<E, PART, 1>(t, mine, codes, meta, x, y, pairs, live, route, gate, p, g, lane);
        break;
    case 2:
        expert_stage_tile<E, PART, 2>(t, mine, codes, meta, x, y, pairs, live, route, gate, p, g, lane);
        break;
    case 3:
        expert_stage_tile<E, PART, 3>(t, mine, codes, meta, x, y, pairs, live, route, gate, p, g, lane);
        break;
    default:
        expert_stage_tile<E, PART, 4>(t, mine, codes, meta, x, y, pairs, live, route, gate, p, g, lane);
        break;
    }
}

// The tiles of expert_stage's list that hold THIN_PAIRS pairs or fewer (expert_thin_tile):
// without the stages, more threadgroups fit in a core. Same arguments and grid as
// expert_stage, which leaves these tiles out. Most tiles of a verify cycle are thin: against
// expert_stage on all tiles, the verify cycles of 8 and 16 streams take 14 to 17 % less GPU
// time (the thin path inside expert_stage, with its stages, saved 4 %).
template <class E, int PART>
kernel void expert_thin(device const uint *codes [[buffer(0)]],
                        device const ushort *meta [[buffer(1)]],
                        device const half *x [[buffer(2)]],
                        device float *y [[buffer(3)]],
                        device const uint *plan [[buffer(4)]],
                        device const uint *route [[buffer(5)]],
                        device const float *gate [[buffer(6)]],
                        device const uint *tiles [[buffer(7)]],
                        constant ColumnParams &p [[buffer(8)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= tiles[0]) {
        return;
    }
    const uint tile = tiles[1 + tg.y], place = tile & 0xFFFF, first = (tile >> 16) * TILE_PAIRS;
    const uint expert = plan[PLAN_EXPERTS + place], live = min(TILE_PAIRS, plan[PLAN_COUNT + place] - first);
    if (live > THIN_PAIRS) {
        return;
    }
    threadgroup typename E::Shared t;
    Thin<E>::load(t, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uint *pairs = plan + PLAN_PAIRS + plan[PLAN_START + place] + first;
    const uint g = tg.x * 4 + sg;
    if (g * 32 >= p.out_dim) {
        return;
    }
    codes += ulong(expert) * p.expert_words;
    meta += ulong(expert) * p.expert_meta;
    switch (live) {
    case 1:
        expert_thin_tile<E, PART, 1>(t, codes, meta, x, y, pairs, route, gate, p, g, lane);
        break;
    case 2:
        expert_thin_tile<E, PART, 2>(t, codes, meta, x, y, pairs, route, gate, p, g, lane);
        break;
    case 3:
        expert_thin_tile<E, PART, 3>(t, codes, meta, x, y, pairs, route, gate, p, g, lane);
        break;
    default:
        expert_thin_tile<E, PART, 4>(t, codes, meta, x, y, pairs, route, gate, p, g, lane);
        break;
    }
}

#define EXPERT_STAGE(E, T, NAME) \
    template [[host_name("expert_stage_gate_" NAME)]] kernel decltype(expert_stage<E, 0>) expert_stage<E, 0>; \
    template [[host_name("expert_stage_up_" NAME)]] kernel decltype(expert_stage<E, 1>) expert_stage<E, 1>; \
    template [[host_name("expert_stage_down_" NAME)]] kernel decltype(expert_stage<E, 2>) expert_stage<E, 2>; \
    template [[host_name("expert_thin_gate_" NAME)]] kernel decltype(expert_thin<T, 0>) expert_thin<T, 0>; \
    template [[host_name("expert_thin_up_" NAME)]] kernel decltype(expert_thin<T, 1>) expert_thin<T, 1>; \
    template [[host_name("expert_thin_down_" NAME)]] kernel decltype(expert_thin<T, 2>) expert_thin<T, 2>;
EXPERT_STAGE(Iq2XxsE, Iq2XxsE, "iq2_xxs")
EXPERT_STAGE(Iq2XsC, Iq2XsT, "iq2_xs")
EXPERT_STAGE(Iq2SC, Iq2SC, "iq2_s")
EXPERT_STAGE(Iq1ME, Iq1ME, "iq1_m")

COLUMN_FRAG(F32, "f32")
COLUMN_FRAG(BF16, "bf16")
COLUMN_FRAG(Q8_0, "q8_0")
COLUMN_FRAG(Q4K, "q4_k")
COLUMN_FRAG(Q5K, "q5_k")
