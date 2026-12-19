// Column kernels: y = x W^T for a few activation rows, on weights in the column layout
// (src/formats/repack.rs). Lane l of column group g computes output 32 g + l: the 32 lanes
// read their rows' code words side by side, 128 contiguous bytes per load, and every lane
// reads the same activations. The SIMD groups of a threadgroup split the super-blocks and
// add up their parts. The decoding of each format follows llama.cpp's (MIT).
//
// Measured on the M2 Pro (docs/experiences.md, E7): for IQ2 grids, tables in threadgroup
// memory and signs applied to 4 bytes at once beat float tables, `constant` grids and
// signs from popcount.
#include "quant.h"

// The decoders and sinks must melt into their kernel: a sink left behind a call keeps its
// accumulators in memory.
#define COLUMN_INLINE inline __attribute__((always_inline))

struct ColumnParams {
    uint in_dim;
    uint out_dim;      // outputs to store (the padded rows are skipped)
    uint rows;         // activation rows, at most the kernel's R
    uint in_stride;    // floats between activation rows
    uint out_stride;   // floats between output rows
    uint expert_words; // code words of one expert matrix
    uint expert_meta;  // scales of one expert matrix
    uint used;         // experts per activation row
};

// The threadgroup's SIMD groups split the super-blocks; the host picks how many, from 1 to
// 32, and binds 4 * groups * R * 32 bytes of threadgroup memory for their sums.
template <int R>
COLUMN_INLINE void column_store(thread float (&acc)[R], threadgroup float *red, device float *y,
                         constant ColumnParams &p, uint n, ushort sg, ushort sgs, ushort lane) {
    if (sgs == 1) {
        if (n < p.out_dim) {
            for (int r = 0; r < R; ++r) {
                if (uint(r) < p.rows) {
                    y[ulong(r) * p.out_stride + n] = acc[r];
                }
            }
        }
        return;
    }
    for (int r = 0; r < R; ++r) {
        red[(sg * R + r) * 32 + lane] = acc[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0 || n >= p.out_dim) {
        return;
    }
    for (int r = 0; r < R; ++r) {
        float sum = 0.0f;
        for (ushort s = 0; s < sgs; ++s) {
            sum += red[(s * R + r) * 32 + lane];
        }
        if (uint(r) < p.rows) {
            y[ulong(r) * p.out_stride + n] = sum;
        }
    }
}

// The format decoders hand each lane the weights of its row 8 at a time, as
// sink.add(k, w0, w1, scale): inputs k .. k + 7 of the super-block are scale * (w0, w1).
// Within each run of 64 inputs, the last 8 come last.

// The product with R activation rows of type X (float or half), accumulated in float
// registers; the decoders hand it weights of type T = X.
template <int R, typename X = float>
struct Dot {
    typedef X T;
    float acc[R];
    device const X *x; // the super-block's first input of row 0
    uint stride;

    COLUMN_INLINE void add(uint k, vec<X, 4> w0, vec<X, 4> w1, float scale) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            device const vec<X, 4> *xr = reinterpret_cast<device const vec<X, 4> *>(x + ulong(r) * stride + k);
            acc[r] += scale * float(dot(w0, xr[0]) + dot(w1, xr[1]));
        }
    }
};

// Weights gathered for the matrix-tile kernel: w[(k % 128) * 32 + n] for output n.
struct Gather {
    typedef float T;
    threadgroup float *w;
    ushort lane;

    COLUMN_INLINE void add(uint k, float4 w0, float4 w1, float scale) {
        threadgroup float *col = w + (k % 128) * 32 + lane;
        col[0] = w0.x * scale;
        col[32] = w0.y * scale;
        col[64] = w0.z * scale;
        col[96] = w0.w * scale;
        col[128] = w1.x * scale;
        col[160] = w1.y * scale;
        col[192] = w1.z * scale;
        col[224] = w1.w * scale;
    }
};

// The 4 bytes of v, negated where the byte mask m is 0xFF: (v ^ m) + (m & 1) is -v for
// m = 0xFF and v for m = 0, with no carry since no grid magnitude is 0.
// Half inputs and weights hold 1/64 of their values (exact in binary): products, and sums
// of eight, stay far below the half range (65504) for the largest expert activations
// (silu(gate) * up reaches 1e4). The float results are scaled back.
template <typename T>
COLUMN_INLINE float half_unit() {
    return is_same<T, half>::value ? 64.0f : 1.0f;
}

template <typename T>
COLUMN_INLINE vec<T, 4> signed_bytes(uint v, uint m) {
    return vec<T, 4>(as_type<char4>((v ^ m) + (m & 0x01010101u)));
}

COLUMN_INLINE uint byte_of(uint lo, uint hi, uint i) {
    return ((i < 4 ? lo : hi) >> (8 * (i & 3))) & 0xFF;
}

// 4 sign bits as 4 byte masks: bit i becomes 0xFF in byte i.
COLUMN_INLINE void sign_expand(threadgroup uint *expand, ushort i) {
    if (i < 16) {
        expand[i] = ((i & 1) ? 0xFFu : 0u) | ((i & 2) ? 0xFF00u : 0u) | ((i & 4) ? 0xFF0000u : 0u) |
                    ((i & 8) ? 0xFF000000u : 0u);
    }
}

// The 6-bit scale and min of sub-block j of a Q4_K or Q5_K super-block, from its 12 scale
// bytes held in the words s0, s1, s2.
COLUMN_INLINE float2 k_scale_min(uint s0, uint s1, uint s2, ushort j) {
    if (j < 4) {
        return float2((s0 >> (8 * j)) & 63, (s1 >> (8 * j)) & 63);
    }
    const uint b4 = (s2 >> (8 * (j - 4))) & 0xFF;  // byte j + 4
    const uint bm4 = (s0 >> (8 * (j - 4))) & 0xFF; // byte j - 4
    const uint b = (s1 >> (8 * (j - 4))) & 0xFF;   // byte j
    return float2((b4 & 0xF) | ((bm4 >> 6) << 4), (b4 >> 4) | ((b >> 6) << 4));
}

// The 256 inputs of a super-block, quarter by quarter.
template <class F, class S>
COLUMN_INLINE void decode(threadgroup typename F::Shared &t, device const uint *wq, ushort meta, thread S &sink) {
    for (ushort q = 0; q < 4; ++q) {
        F::quarter(t, wq, meta, q, sink);
    }
}

struct NoTables {
    uint unused;
};

struct F32 {
    enum : uint { WORDS = 256, META = 0 };
    typedef NoTables Shared;
    COLUMN_INLINE static void load(threadgroup Shared &, ushort, ushort) {}
    template <class S>
    COLUMN_INLINE static void quarter(threadgroup Shared &, device const uint *wq, ushort, ushort q, thread S &sink) {
        for (ushort i = 8 * q; i < 8 * q + 8; ++i) {
            device const uint *w = wq + 8 * i * 32;
            const float4 w0 = float4(as_type<float>(w[0]), as_type<float>(w[32]), as_type<float>(w[64]), as_type<float>(w[96]));
            const float4 w1 = float4(as_type<float>(w[128]), as_type<float>(w[160]), as_type<float>(w[192]), as_type<float>(w[224]));
            sink.add(8 * i, w0, w1, 1.0f);
        }
    }
    template <class S>
    COLUMN_INLINE static void eighth(threadgroup Shared &t, device const uint *wq, ushort meta, ushort e, thread S &sink) {
        for (ushort i = 4 * e; i < 4 * e + 4; ++i) {
            device const uint *w = wq + 8 * i * 32;
            const float4 w0 = float4(as_type<float>(w[0]), as_type<float>(w[32]), as_type<float>(w[64]), as_type<float>(w[96]));
            const float4 w1 = float4(as_type<float>(w[128]), as_type<float>(w[160]), as_type<float>(w[192]), as_type<float>(w[224]));
            sink.add(8 * i, w0, w1, 1.0f);
        }
    }
    // Sub-block e (32 inputs) of the matrix-tile kernel: its (scale, offset), then the raw values
    // of inputs 32 e + 8 s + fn and the next one (fn even); a weight is raw * scale - offset.
    COLUMN_INLINE static float2 scale(device const uint *, ushort) { return float2(1.0f, 0.0f); }
    COLUMN_INLINE static float2 pair(device const uint *wq, ushort e, ushort s, ushort fn) {
        const uint k = 32 * e + 8 * s + fn;
        return float2(as_type<float>(wq[k * 32]), as_type<float>(wq[(k + 1) * 32]));
    }
};

struct BF16 {
    enum : uint { WORDS = 128, META = 0 };
    typedef NoTables Shared;
    COLUMN_INLINE static void load(threadgroup Shared &, ushort, ushort) {}
    template <class S>
    COLUMN_INLINE static void quarter(threadgroup Shared &, device const uint *wq, ushort, ushort q, thread S &sink) {
        for (ushort i = 8 * q; i < 8 * q + 8; ++i) {
            device const uint *w = wq + 4 * i * 32;
            const uint u0 = w[0], u1 = w[32], u2 = w[64], u3 = w[96];
            const float4 w0 = float4(as_type<float>(u0 << 16), as_type<float>(u0 & 0xFFFF0000u), as_type<float>(u1 << 16),
                                     as_type<float>(u1 & 0xFFFF0000u));
            const float4 w1 = float4(as_type<float>(u2 << 16), as_type<float>(u2 & 0xFFFF0000u), as_type<float>(u3 << 16),
                                     as_type<float>(u3 & 0xFFFF0000u));
            sink.add(8 * i, w0, w1, 1.0f);
        }
    }
    template <class S>
    COLUMN_INLINE static void eighth(threadgroup Shared &t, device const uint *wq, ushort meta, ushort e, thread S &sink) {
        for (ushort i = 4 * e; i < 4 * e + 4; ++i) {
            device const uint *w = wq + 4 * i * 32;
            const uint u0 = w[0], u1 = w[32], u2 = w[64], u3 = w[96];
            const float4 w0 = float4(as_type<float>(u0 << 16), as_type<float>(u0 & 0xFFFF0000u), as_type<float>(u1 << 16),
                                     as_type<float>(u1 & 0xFFFF0000u));
            const float4 w1 = float4(as_type<float>(u2 << 16), as_type<float>(u2 & 0xFFFF0000u), as_type<float>(u3 << 16),
                                     as_type<float>(u3 & 0xFFFF0000u));
            sink.add(8 * i, w0, w1, 1.0f);
        }
    }
    COLUMN_INLINE static float2 scale(device const uint *, ushort) { return float2(1.0f, 0.0f); }
    COLUMN_INLINE static float2 pair(device const uint *wq, ushort e, ushort s, ushort fn) {
        const uint u = wq[(16 * e + 4 * s + fn / 2) * 32];
        return float2(as_type<float>(u << 16), as_type<float>(u & 0xFFFF0000u));
    }
};

// Q8_0, eight blocks of 32 per super-block: their 8 half scales (words 0..3), then their codes.
struct Q8_0 {
    enum : uint { WORDS = 68, META = 0 };
    typedef NoTables Shared;
    COLUMN_INLINE static void load(threadgroup Shared &, ushort, ushort) {}
    template <class S>
    COLUMN_INLINE static void quarter(threadgroup Shared &, device const uint *wq, ushort, ushort q, thread S &sink) {
        for (ushort blk = 2 * q; blk < 2 * q + 2; ++blk) {
            const float d = float(as_type<half2>(wq[(blk / 2) * 32])[blk % 2]);
            for (ushort i = 0; i < 4; ++i) {
                const uint c0 = wq[(4 + 8 * blk + 2 * i) * 32], c1 = wq[(4 + 8 * blk + 2 * i + 1) * 32];
                sink.add(32 * blk + 8 * i, float4(as_type<char4>(c0)), float4(as_type<char4>(c1)), d);
            }
        }
    }
    template <class S>
    COLUMN_INLINE static void eighth(threadgroup Shared &t, device const uint *wq, ushort meta, ushort e, thread S &sink) {
        const float d = float(as_type<half2>(wq[(e / 2) * 32])[e % 2]);
        for (ushort i = 0; i < 4; ++i) {
            const uint c0 = wq[(4 + 8 * e + 2 * i) * 32], c1 = wq[(4 + 8 * e + 2 * i + 1) * 32];
            sink.add(32 * e + 8 * i, float4(as_type<char4>(c0)), float4(as_type<char4>(c1)), d);
        }
    }
    COLUMN_INLINE static float2 scale(device const uint *wq, ushort e) {
        return float2(float(as_type<half2>(wq[(e / 2) * 32])[e % 2]), 0.0f);
    }
    COLUMN_INLINE static float2 pair(device const uint *wq, ushort e, ushort s, ushort fn) {
        const char4 c = as_type<char4>(wq[(4 + 8 * e + 2 * s + fn / 4) * 32]);
        return float2(c[fn % 4], c[fn % 4 + 1]);
    }
};

// Q4_K: word 0 d and dmin, words 1..3 the 12 scale bytes, words 4..35 the 4-bit codes.
struct Q4K {
    enum : uint { WORDS = 36, META = 0 };
    typedef NoTables Shared;
    COLUMN_INLINE static void load(threadgroup Shared &, ushort, ushort) {}
    template <class S>
    COLUMN_INLINE static void quarter(threadgroup Shared &, device const uint *wq, ushort, ushort q, thread S &sink) {
        const float2 dm = float2(as_type<half2>(wq[0]));
        const uint s0 = wq[32], s1 = wq[64], s2 = wq[96];
        {
            const ushort c = q;
            const float2 lo = k_scale_min(s0, s1, s2, 2 * c), hi = k_scale_min(s0, s1, s2, 2 * c + 1);
            const float sl = dm.x * lo.x, ml = dm.y * lo.y, sh = dm.x * hi.x, mh = dm.y * hi.y;
            for (ushort i = 0; i < 4; ++i) {
                const uint q0 = wq[(4 + 8 * c + 2 * i) * 32], q1 = wq[(4 + 8 * c + 2 * i + 1) * 32];
                const float4 l0 = float4(q0 & 15, (q0 >> 8) & 15, (q0 >> 16) & 15, (q0 >> 24) & 15);
                const float4 l1 = float4(q1 & 15, (q1 >> 8) & 15, (q1 >> 16) & 15, (q1 >> 24) & 15);
                const float4 h0 = float4((q0 >> 4) & 15, (q0 >> 12) & 15, (q0 >> 20) & 15, q0 >> 28);
                const float4 h1 = float4((q1 >> 4) & 15, (q1 >> 12) & 15, (q1 >> 20) & 15, q1 >> 28);
                const uint k = 64 * c + 8 * i;
                sink.add(k, l0 * sl - ml, l1 * sl - ml, 1.0f);
                sink.add(k + 32, h0 * sh - mh, h1 * sh - mh, 1.0f);
            }
        }
    }
    // Sub-block e holds the low nibbles (e even) or the high nibbles (e odd) of codes 8 (e / 2) ..
    template <class S>
    COLUMN_INLINE static void eighth(threadgroup Shared &t, device const uint *wq, ushort meta, ushort e, thread S &sink) {
        const float2 dm = float2(as_type<half2>(wq[0]));
        const float2 sm = k_scale_min(wq[32], wq[64], wq[96], e);
        const float sc = dm.x * sm.x, mn = dm.y * sm.y;
        const uint c = e / 2, shift = 4 * (e & 1);
        for (ushort i = 0; i < 4; ++i) {
            const uint q0 = wq[(4 + 8 * c + 2 * i) * 32] >> shift, q1 = wq[(4 + 8 * c + 2 * i + 1) * 32] >> shift;
            const float4 v0 = float4(q0 & 15, (q0 >> 8) & 15, (q0 >> 16) & 15, (q0 >> 24) & 15);
            const float4 v1 = float4(q1 & 15, (q1 >> 8) & 15, (q1 >> 16) & 15, (q1 >> 24) & 15);
            sink.add(32 * e + 8 * i, v0 * sc - mn, v1 * sc - mn, 1.0f);
        }
    }
    COLUMN_INLINE static float2 scale(device const uint *wq, ushort e) {
        return float2(as_type<half2>(wq[0])) * k_scale_min(wq[32], wq[64], wq[96], e);
    }
    COLUMN_INLINE static float2 pair(device const uint *wq, ushort e, ushort s, ushort fn) {
        const uint q = wq[(4 + 8 * (e / 2) + 2 * s + fn / 4) * 32] >> (4 * (e & 1) + 8 * (fn % 4));
        return float2(q & 15, (q >> 8) & 15);
    }
};

// Q5_K: Q4_K's header, words 4..11 the high bits, words 12..43 the low 4-bit codes.
struct Q5K {
    enum : uint { WORDS = 44, META = 0 };
    typedef NoTables Shared;
    COLUMN_INLINE static void load(threadgroup Shared &, ushort, ushort) {}
    template <class S>
    COLUMN_INLINE static void quarter(threadgroup Shared &, device const uint *wq, ushort, ushort q, thread S &sink) {
        const float2 dm = float2(as_type<half2>(wq[0]));
        const uint s0 = wq[32], s1 = wq[64], s2 = wq[96];
        {
            const ushort c = q;
            const float2 lo = k_scale_min(s0, s1, s2, 2 * c), hi = k_scale_min(s0, s1, s2, 2 * c + 1);
            const float sl = dm.x * lo.x, ml = dm.y * lo.y, sh = dm.x * hi.x, mh = dm.y * hi.y;
            const uint bl = 2 * c, bh = 2 * c + 1;
            for (ushort i = 0; i < 4; ++i) {
                const uint q0 = wq[(12 + 8 * c + 2 * i) * 32], q1 = wq[(12 + 8 * c + 2 * i + 1) * 32];
                const uint g0 = wq[(4 + 2 * i) * 32], g1 = wq[(4 + 2 * i + 1) * 32];
                const float4 l0 = float4(q0 & 15, (q0 >> 8) & 15, (q0 >> 16) & 15, (q0 >> 24) & 15) +
                                  16.0f * float4((g0 >> bl) & 1, (g0 >> (8 + bl)) & 1, (g0 >> (16 + bl)) & 1, (g0 >> (24 + bl)) & 1);
                const float4 l1 = float4(q1 & 15, (q1 >> 8) & 15, (q1 >> 16) & 15, (q1 >> 24) & 15) +
                                  16.0f * float4((g1 >> bl) & 1, (g1 >> (8 + bl)) & 1, (g1 >> (16 + bl)) & 1, (g1 >> (24 + bl)) & 1);
                const float4 h0 = float4((q0 >> 4) & 15, (q0 >> 12) & 15, (q0 >> 20) & 15, q0 >> 28) +
                                  16.0f * float4((g0 >> bh) & 1, (g0 >> (8 + bh)) & 1, (g0 >> (16 + bh)) & 1, (g0 >> (24 + bh)) & 1);
                const float4 h1 = float4((q1 >> 4) & 15, (q1 >> 12) & 15, (q1 >> 20) & 15, q1 >> 28) +
                                  16.0f * float4((g1 >> bh) & 1, (g1 >> (8 + bh)) & 1, (g1 >> (16 + bh)) & 1, (g1 >> (24 + bh)) & 1);
                const uint k = 64 * c + 8 * i;
                sink.add(k, l0 * sl - ml, l1 * sl - ml, 1.0f);
                sink.add(k + 32, h0 * sh - mh, h1 * sh - mh, 1.0f);
            }
        }
    }
    template <class S>
    COLUMN_INLINE static void eighth(threadgroup Shared &t, device const uint *wq, ushort meta, ushort e, thread S &sink) {
        const float2 dm = float2(as_type<half2>(wq[0]));
        const float2 sm = k_scale_min(wq[32], wq[64], wq[96], e);
        const float sc = dm.x * sm.x, mn = dm.y * sm.y;
        const uint c = e / 2, shift = 4 * (e & 1);
        for (ushort i = 0; i < 4; ++i) {
            const uint q0 = wq[(12 + 8 * c + 2 * i) * 32] >> shift, q1 = wq[(12 + 8 * c + 2 * i + 1) * 32] >> shift;
            const uint g0 = wq[(4 + 2 * i) * 32] >> e, g1 = wq[(4 + 2 * i + 1) * 32] >> e;
            const float4 v0 = float4(q0 & 15, (q0 >> 8) & 15, (q0 >> 16) & 15, (q0 >> 24) & 15) +
                              16.0f * float4(g0 & 1, (g0 >> 8) & 1, (g0 >> 16) & 1, (g0 >> 24) & 1);
            const float4 v1 = float4(q1 & 15, (q1 >> 8) & 15, (q1 >> 16) & 15, (q1 >> 24) & 15) +
                              16.0f * float4(g1 & 1, (g1 >> 8) & 1, (g1 >> 16) & 1, (g1 >> 24) & 1);
            sink.add(32 * e + 8 * i, v0 * sc - mn, v1 * sc - mn, 1.0f);
        }
    }
    COLUMN_INLINE static float2 scale(device const uint *wq, ushort e) {
        return float2(as_type<half2>(wq[0])) * k_scale_min(wq[32], wq[64], wq[96], e);
    }
    COLUMN_INLINE static float2 pair(device const uint *wq, ushort e, ushort s, ushort fn) {
        const uint q = wq[(12 + 8 * (e / 2) + 2 * s + fn / 4) * 32] >> (4 * (e & 1) + 8 * (fn % 4));
        const uint h = wq[(4 + 2 * s + fn / 4) * 32] >> (8 * (fn % 4) + e);
        return float2(q & 15, (q >> 8) & 15) + 16.0f * float2(h & 1, (h >> 8) & 1);
    }
};

// IQ2_XXS: half d in the scale plane; per 32 weights, a word of four 8-bit grid indices and
// a word of four 7-bit sign indices and a 4-bit scale.
struct Iq2Xxs {
    enum : uint { WORDS = 16, META = 1 };
    struct Shared {
        ulong grid[256];
        uint expand[16];
        uchar sign[128];
    };
    COLUMN_INLINE static void load(threadgroup Shared &t, ushort tid, ushort threads) {
        for (ushort i = tid; i < 256; i += threads) {
            t.grid[i] = iq2xxs_grid[i];
            if (i < 128) {
                t.sign[i] = ksigns_iq2xs[i];
            }
            sign_expand(t.expand, i);
        }
    }
    template <class S>
    COLUMN_INLINE static void quarter(threadgroup Shared &t, device const uint *wq, ushort meta, ushort q, thread S &sink) {
        typedef typename S::T T;
        const float d = half_unit<T>() * float(as_type<half>(meta));
        for (ushort ib32 = 2 * q; ib32 < 2 * q + 2; ++ib32) {
            const uint grid4 = wq[(2 * ib32) * 32], ss = wq[(2 * ib32 + 1) * 32];
            const float dl = d * (0.5f + float(ss >> 28)) * 0.25f;
            for (ushort l = 0; l < 4; ++l) {
                const ulong gv = t.grid[(grid4 >> (8 * l)) & 0xFF];
                const uint sgn = t.sign[(ss >> (7 * l)) & 127];
                sink.add(32 * ib32 + 8 * l, signed_bytes<T>(uint(gv), t.expand[sgn & 15]) * T(1.0f / half_unit<T>()), signed_bytes<T>(uint(gv >> 32), t.expand[sgn >> 4]) * T(1.0f / half_unit<T>()), dl);
            }
        }
    }
};

// IQ2_XS: half d in the scale plane; words 0..15 sixteen-bit entries (9-bit grid index,
// 7-bit sign index), words 16..17 the 4-bit scales of each 16 weights.
struct Iq2Xs {
    enum : uint { WORDS = 18, META = 1 };
    struct Shared {
        ulong grid[512];
        uint expand[16];
        uchar sign[128];
    };
    COLUMN_INLINE static void load(threadgroup Shared &t, ushort tid, ushort threads) {
        for (ushort i = tid; i < 512; i += threads) {
            t.grid[i] = iq2xs_grid[i];
            if (i < 128) {
                t.sign[i] = ksigns_iq2xs[i];
            }
            sign_expand(t.expand, i);
        }
    }
    template <class S>
    COLUMN_INLINE static void quarter(threadgroup Shared &t, device const uint *wq, ushort meta, ushort q, thread S &sink) {
        typedef typename S::T T;
        const float d = half_unit<T>() * float(as_type<half>(meta));
        const uint sc0 = wq[16 * 32], sc1 = wq[17 * 32];
        for (ushort ib32 = 2 * q; ib32 < 2 * q + 2; ++ib32) {
            const uint s = byte_of(sc0, sc1, ib32);
            const float db0 = d * (0.5f + float(s & 0xF)) * 0.25f, db1 = d * (0.5f + float(s >> 4)) * 0.25f;
            const uint q01 = wq[(2 * ib32) * 32], q23 = wq[(2 * ib32 + 1) * 32];
            for (ushort l = 0; l < 4; ++l) {
                const uint e = ((l < 2 ? q01 : q23) >> (16 * (l & 1))) & 0xFFFF;
                const ulong gv = t.grid[e & 511];
                const uint sgn = t.sign[e >> 9];
                sink.add(32 * ib32 + 8 * l, signed_bytes<T>(uint(gv), t.expand[sgn & 15]) * T(1.0f / half_unit<T>()), signed_bytes<T>(uint(gv >> 32), t.expand[sgn >> 4]) * T(1.0f / half_unit<T>()),
                         l < 2 ? db0 : db1);
            }
        }
    }
};

// IQ2_XXS for the half-precision kernels: the grid in halves of value / 64 and the sign
// patterns as masks of the half sign bits, in threadgroup memory; eight values cost one XOR.
struct Iq2XxsH {
    enum : uint { WORDS = 16, META = 1 };
    struct Shared {
        uint4 grid[256];
        uint4 sign[128];
    };
    COLUMN_INLINE static void load(threadgroup Shared &t, ushort tid, ushort threads) {
        for (ushort i = tid; i < 256; i += threads) {
            t.grid[i] = iq2xxs_grid_h[i];
            if (i < 128) {
                t.sign[i] = ksigns_iq2xs_h[i];
            }
        }
    }
    template <class S>
    COLUMN_INLINE static void quarter(threadgroup Shared &t, device const uint *wq, ushort meta, ushort q, thread S &sink) {
        const float d = 64.0f * float(as_type<half>(meta));
        for (ushort ib32 = 2 * q; ib32 < 2 * q + 2; ++ib32) {
            const uint grid4 = wq[(2 * ib32) * 32], ss = wq[(2 * ib32 + 1) * 32];
            const float dl = d * (0.5f + float(ss >> 28)) * 0.25f;
            for (ushort l = 0; l < 4; ++l) {
                const uint4 g = t.grid[(grid4 >> (8 * l)) & 0xFF] ^ t.sign[(ss >> (7 * l)) & 127];
                sink.add(32 * ib32 + 8 * l, as_type<half4>(g.xy), as_type<half4>(g.zw), dl);
            }
        }
    }
};

// The halves of an entry of the half tables in the order of the expert tile kernel: values
// 0 and 4 in x, 1 and 5 in y, 2 and 6 in z, 3 and 7 in w.
COLUMN_INLINE uint4 by_steps(uint4 v) {
    return uint4((v.x & 0xFFFF) | (v.z << 16), (v.x >> 16) | (v.z & 0xFFFF0000), (v.y & 0xFFFF) | (v.w << 16),
                 (v.y >> 16) | (v.w & 0xFFFF0000));
}

// The IQ2_XXS half tables in the order of by_steps, for the expert tile kernel.
COLUMN_INLINE void iq2_xxs_steps_load(threadgroup Iq2XxsH::Shared &t, ushort tid, ushort threads) {
    for (ushort i = tid; i < 256; i += threads) {
        t.grid[i] = by_steps(iq2xxs_grid_h[i]);
        if (i < 128) {
            t.sign[i] = by_steps(ksigns_iq2xs_h[i]);
        }
    }
}

// IQ2_S: half d in the scale plane; words 0..7 the low grid index bytes, 8..15 the sign
// bytes, 16..17 the two high index bits of each entry, 18..19 the 4-bit scales.
struct Iq2S {
    enum : uint { WORDS = 20, META = 1 };
    struct Shared {
        ulong grid[1024];
        uint expand[16];
    };
    COLUMN_INLINE static void load(threadgroup Shared &t, ushort tid, ushort threads) {
        for (ushort i = tid; i < 1024; i += threads) {
            t.grid[i] = iq2s_grid[i];
            sign_expand(t.expand, i);
        }
    }
    template <class S>
    COLUMN_INLINE static void quarter(threadgroup Shared &t, device const uint *wq, ushort meta, ushort q, thread S &sink) {
        typedef typename S::T T;
        const float d = half_unit<T>() * float(as_type<half>(meta));
        const uint qh0 = wq[16 * 32], qh1 = wq[17 * 32], sc0 = wq[18 * 32], sc1 = wq[19 * 32];
        for (ushort ib32 = 2 * q; ib32 < 2 * q + 2; ++ib32) {
            const uint s = byte_of(sc0, sc1, ib32), qh = byte_of(qh0, qh1, ib32);
            const float db0 = d * (0.5f + float(s & 0xF)) * 0.25f, db1 = d * (0.5f + float(s >> 4)) * 0.25f;
            const uint qs = wq[ib32 * 32], signs = wq[(8 + ib32) * 32];
            for (ushort l = 0; l < 4; ++l) {
                const uint idx = ((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
                const ulong gv = t.grid[idx];
                const uint sgn = (signs >> (8 * l)) & 0xFF;
                sink.add(32 * ib32 + 8 * l, signed_bytes<T>(uint(gv), t.expand[sgn & 15]) * T(1.0f / half_unit<T>()), signed_bytes<T>(uint(gv >> 32), t.expand[sgn >> 4]) * T(1.0f / half_unit<T>()),
                         l < 2 ? db0 : db1);
            }
        }
    }
};

// IQ1_M: words 0..7 the low grid index bytes, 8..11 the high index bits and delta signs,
// 12..13 the 3-bit scales, whose top nibbles hold the half super-block scale.
struct Iq1M {
    enum : uint { WORDS = 14, META = 0 };
    struct Shared {
        uint grid[2048];
    };
    COLUMN_INLINE static void load(threadgroup Shared &t, ushort tid, ushort threads) {
        for (ushort i = tid; i < 2048; i += threads) {
            t.grid[i] = iq1s_grid_gpu[i];
        }
    }
    template <class S>
    COLUMN_INLINE static void quarter(threadgroup Shared &t, device const uint *wq, ushort, ushort q, thread S &sink) {
        const uint w0 = wq[12 * 32], w1 = wq[13 * 32];
        const uint sc[4] = {w0 & 0xFFFF, w0 >> 16, w1 & 0xFFFF, w1 >> 16};
        const ushort bits = ushort((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
        const float d = float(as_type<half>(bits));
        for (ushort ib32 = 2 * q; ib32 < 2 * q + 2; ++ib32) {
            const uint s = sc[ib32 / 2] >> (6 * (ib32 % 2));
            const float dl1 = d * float(2 * (s & 7) + 1), dl2 = d * float(2 * ((s >> 3) & 7) + 1);
            const uint qs = wq[ib32 * 32];
            const uint qh = (wq[(8 + ib32 / 2) * 32] >> (16 * (ib32 % 2))) & 0xFFFF;
            for (ushort l = 0; l < 4; ++l) {
                const uint h = (qh >> (8 * (l / 2))) & 0xFF;
                const uint idx = ((qs >> (8 * l)) & 0xFF) | ((h << ((l & 1) ? 4 : 8)) & 0x700);
                typedef typename S::T T;
                const T shift = (h & ((l & 1) ? 0x80 : 0x08)) ? T(-1.125f) : T(-0.875f);
                const uint g = t.grid[idx];
                const vec<T, 4> n0 = vec<T, 4>(g & 0xF, (g >> 8) & 0xF, (g >> 16) & 0xF, (g >> 24) & 0xF);
                const vec<T, 4> n1 = vec<T, 4>((g >> 4) & 0xF, (g >> 12) & 0xF, (g >> 20) & 0xF, (g >> 28) & 0xF);
                sink.add(32 * ib32 + 8 * l, n0 + shift, n1 + shift, l < 2 ? dl1 : dl2);
            }
        }
    }
};

// Entry decoders of the expert tile kernel (expert_stage): entry(t, wq, m, ib32, l, w, scale)
// gives the 8 weights of grid entry l of sub-block ib32 of a column as halves in the order of
// by_steps (values s and s + 4 in w[s]), and the scale that makes them weights. wq points
// at the column's first code word, m is its scale-plane value.

// A grid entry of 8 bytes as halves of value / 64, in the order of by_steps. The 64 goes to
// the scale, as in Iq2XxsH: a scale of 0.25 d (0.5 + s) would fall among the half
// denormals for a small d.
COLUMN_INLINE uint4 byte_halves(ulong g) {
    const uint lo = uint(g), hi = uint(g >> 32);
    uint4 r;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        r[s] = as_type<uint>(half2(half((lo >> (8 * s)) & 0xFF), half((hi >> (8 * s)) & 0xFF)) * 0.015625h);
    }
    return r;
}

// The sign byte of an entry as masks of the half sign bits, in the order of by_steps.
COLUMN_INLINE uint4 sign_halves(uint sb) {
    uint4 r;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        r[s] = (((sb >> s) & 1) << 15) | (((sb >> (s + 4)) & 1) << 31);
    }
    return r;
}

// IQ2_XXS, on the half tables (values / 64).
struct Iq2XxsE {
    enum : uint { WORDS = 16, META = 1 };
    typedef Iq2XxsH::Shared Shared;
    COLUMN_INLINE static void load(threadgroup Shared &t, ushort tid, ushort threads) {
        iq2_xxs_steps_load(t, tid, threads);
    }
    COLUMN_INLINE static void entry(threadgroup Shared &t, device const uint *wq, ushort m, ushort ib32, ushort l, thread uint4 &w,
                                    thread half &scale) {
        const uint grid4 = wq[(2 * ib32) * 32], ss = wq[(2 * ib32 + 1) * 32];
        w = t.grid[(grid4 >> (8 * l)) & 0xFF] ^ t.sign[(ss >> (7 * l)) & 127];
        scale = half(16.0f * float(as_type<half>(m)) * (0.5f + float(ss >> 28)));
    }
};

// IQ1_M: the nibbles of a grid entry become halves by conversion. (The 0x6400 | v trick,
// 1024 + v, then minus 1024 plus the shift, lets fast math fold 1024 and the shift into
// one constant, which halves cannot hold: the shift then rounds to -1.)
struct Iq1ME {
    enum : uint { WORDS = 14, META = 0 };
    typedef Iq1M::Shared Shared;
    COLUMN_INLINE static void load(threadgroup Shared &t, ushort tid, ushort threads) {
        Iq1M::load(t, tid, threads);
    }
    COLUMN_INLINE static void entry(threadgroup Shared &t, device const uint *wq, ushort, ushort ib32, ushort l, thread uint4 &w,
                                    thread half &scale) {
        const uint w0 = wq[12 * 32], w1 = wq[13 * 32];
        const uint sc[4] = {w0 & 0xFFFF, w0 >> 16, w1 & 0xFFFF, w1 >> 16};
        const ushort bits = ushort((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
        const uint s = sc[ib32 / 2] >> (6 * (ib32 % 2));
        scale = half(float(as_type<half>(bits)) * float(2 * ((l < 2 ? s : s >> 3) & 7) + 1));
        const uint qh = (wq[(8 + ib32 / 2) * 32] >> (16 * (ib32 % 2))) & 0xFFFF;
        const uint h = (qh >> (8 * (l / 2))) & 0xFF;
        const uint idx = ((wq[ib32 * 32] >> (8 * l)) & 0xFF) | ((h << ((l & 1) ? 4 : 8)) & 0x700);
        const half shift = (h & ((l & 1) ? 0x80 : 0x08)) ? -1.125h : -0.875h;
        const uint g = t.grid[idx];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k] = as_type<uint>(half2(ushort2((g >> (8 * k)) & 0xF, (g >> (8 * k + 4)) & 0xF)) + shift);
        }
    }
};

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
template <class F, int RB, int MODE>
COLUMN_INLINE void frag_step(thread simdgroup_float8x8 (&c)[RB][4], device const uint *wq, device const float *x,
                             thread const uint2 *rows, thread const float2 *sc, uint k, ushort e, ushort s, ushort fn) {
    simdgroup_float8x8 a[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        // MODE 1 measures the kernel without its weights (wrong values).
        reinterpret_cast<thread float2 &>(a[j].thread_elements()) =
            MODE == 1 ? float2(sc[j].x, float(s)) : F::pair(wq + 8 * j, e, s, fn) * sc[j].x - sc[j].y;
    }
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
        simdgroup_float8x8 xt;
        // MODE 2 measures the kernel without its inputs (wrong values).
        reinterpret_cast<thread float2 &>(xt.thread_elements()) =
            MODE == 2 ? float2(float(e), float(s)) : float2(x[ulong(rows[rb].x) + k], x[ulong(rows[rb].y) + k]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            simdgroup_multiply_accumulate(c[rb][j], a[j], xt, c[rb][j]);
        }
    }
}

template <class F, int RB, int MODE = 0>
kernel void column_frag(device const uint *codes [[buffer(0)]],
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
                frag_step<F, RB, MODE>(c, wq, x, rows, sc, b * 256 + 32 * e + 8 * s, e, s, fn);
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
    enum : uint { WORDS = Q4K::WORDS, CHUNKS = 4, SUBS = 2 };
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
    enum : uint { WORDS = Q5K::WORDS, CHUNKS = 4, SUBS = 2 };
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
    enum : uint { WORDS = Q8_0::WORDS, CHUNKS = 8, SUBS = 1 };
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

// column_frag with the weights decoded in half by F (one of the decoders above), the inputs
// of each step taken in the decoders' order (the same for the weights and x, so the sums do
// not change), the products summed in float.
template <class F, int RB>
kernel void column_frag_h(device const uint *codes [[buffer(0)]],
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
            half4 sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sc[j] = F::scales(wq + 8 * j, chunk);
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
                c[rb][j] = sum;
            }
        }
    }
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
        const uint r = row0 + 8 * rb + fn;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint n = g * 32 + 8 * j + fm;
            const float2 v = c[rb][j];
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
// Halves per column of column_stage's stage: the 8 columns of a matrix tile fall in distinct
// banks.
constant constexpr uint STAGE_STRIDE = 40;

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
template <class F, int MODE = 0>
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
        if (stages && MODE != 1) {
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
                    xv[r][e] = MODE == 2 ? float4(float(r + e)) : *reinterpret_cast<device const float4 *>(x + ulong(rows[r][e]) + 32 * step);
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
template [[host_name("column_stage_q4_k_nodecode")]] kernel decltype(column_stage<Q4K, 1>) column_stage<Q4K, 1>;
template [[host_name("column_stage_q4_k_nox")]] kernel decltype(column_stage<Q4K, 2>) column_stage<Q4K, 2>;
COLUMN_STAGE(Q4K, "q4_k")
COLUMN_STAGE(Q5K, "q5_k")
COLUMN_STAGE(Q8_0, "q8_0")
COLUMN_STAGE(F32, "f32")
COLUMN_STAGE(BF16, "bf16")

#define COLUMN_FRAG_H(F, NAME)                                                                                    \
    template [[host_name("column_frag_" NAME "_rb1_h")]] kernel decltype(column_frag_h<F, 1>) column_frag_h<F, 1>; \
    template [[host_name("column_frag_" NAME "_rb2_h")]] kernel decltype(column_frag_h<F, 2>) column_frag_h<F, 2>; \
    template [[host_name("column_frag_" NAME "_rb3_h")]] kernel decltype(column_frag_h<F, 3>) column_frag_h<F, 3>; \
    template [[host_name("column_frag_" NAME "_rb4_h")]] kernel decltype(column_frag_h<F, 4>) column_frag_h<F, 4>;
COLUMN_FRAG_H(Q4KH, "q4_k")
COLUMN_FRAG_H(Q5KH, "q5_k")
COLUMN_FRAG_H(Q8_0H, "q8_0")

#define COLUMN_FRAG(F, NAME)                                                                                  \
    template [[host_name("column_frag_" NAME "_rb1")]] kernel decltype(column_frag<F, 1>) column_frag<F, 1>; \
    template [[host_name("column_frag_" NAME "_rb2")]] kernel decltype(column_frag<F, 2>) column_frag<F, 2>;

template [[host_name("column_frag_q4_k_rb1_noweights")]] kernel decltype(column_frag<Q4K, 1, 1>) column_frag<Q4K, 1, 1>;
template [[host_name("column_frag_q4_k_rb1_nox")]] kernel decltype(column_frag<Q4K, 1, 2>) column_frag<Q4K, 1, 2>;
template [[host_name("column_frag_q4_k_rb2_noweights")]] kernel decltype(column_frag<Q4K, 2, 1>) column_frag<Q4K, 2, 1>;
template [[host_name("column_frag_q4_k_rb2_nox")]] kernel decltype(column_frag<Q4K, 2, 2>) column_frag<Q4K, 2, 2>;

#define COLUMN_DENSE(F, NAME, R)                                                                          \
    template [[host_name("column_" NAME "_r" #R)]] kernel decltype(column<F, R, false>) column<F, R, false>; \
    template [[host_name("glu_" NAME "_r" #R)]] kernel decltype(column_glu<F, R, false>) column_glu<F, R, false>;
#define COLUMN_FORMAT(F, NAME)                                                                            \
    COLUMN_DENSE(F, NAME, 1)                                                                              \
    COLUMN_DENSE(F, NAME, 2)                                                                              \
    COLUMN_DENSE(F, NAME, 4)                                                                              \
    COLUMN_DENSE(F, NAME, 8)                                                                              \
    template [[host_name("expert_" NAME)]] kernel decltype(column<F, 1, true>) column<F, 1, true>;        \
    template [[host_name("expert_glu_" NAME)]] kernel decltype(column_glu<F, 1, true>) column_glu<F, 1, true>; \
    template [[host_name("expert_down_" NAME)]] kernel decltype(expert_down<F>) expert_down<F>;           \
    template [[host_name("expert_glu_grouped_" NAME)]] kernel decltype(expert_glu_grouped<F>) expert_glu_grouped<F>; \
    template [[host_name("expert_down_grouped_" NAME)]] kernel decltype(expert_down_grouped<F>) expert_down_grouped<F>; \
    template [[host_name("expert_glu_grouped_" NAME "_b8")]] kernel decltype(expert_glu_grouped<F, float, 8>) expert_glu_grouped<F, float, 8>; \
    template [[host_name("expert_down_grouped_" NAME "_b8")]] kernel decltype(expert_down_grouped<F, float, 8>) expert_down_grouped<F, float, 8>;

// One matrix of experts on half inputs, for the lab: the table decoders (hx) against the
// generic ones (hg).
template [[host_name("expert_iq2_xxs_hx")]] kernel decltype(column<Iq2XxsH, 1, true, half>) column<Iq2XxsH, 1, true, half>;
template [[host_name("expert_iq2_xxs_hg")]] kernel decltype(column<Iq2Xxs, 1, true, half>) column<Iq2Xxs, 1, true, half>;

// The expert kernels on half inputs: products in half precision, sums in float; the
// gate and up kernels write halves.
#define COLUMN_EXPERT_HALF(F, NAME)                                                                       \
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
    enum : uint { WORDS = 18, META = 1 };
    struct Shared {
        uint2 grid[512];
        uint4 sign[128];
    };
    COLUMN_INLINE static void load(threadgroup Shared &t, ushort tid, ushort threads) {
        for (ushort i = tid; i < 512; i += threads) {
            t.grid[i] = as_type<uint2>(iq2xs_grid[i]);
            if (i < 128) {
                t.sign[i] = by_steps(ksigns_iq2xs_h[i]);
            }
        }
    }
    COLUMN_INLINE static void entry(threadgroup Shared &t, device const uint *wq, ushort m, ushort ib32, ushort l, thread uint4 &w,
                                    thread half &scale) {
        const uint e = (wq[(2 * ib32 + l / 2) * 32] >> (16 * (l & 1))) & 0xFFFF;
        w = byte_halves(as_type<ulong>(t.grid[e & 511])) ^ t.sign[e >> 9];
        const uint s = byte_of(wq[16 * 32], wq[17 * 32], ib32);
        scale = half(16.0f * float(as_type<half>(m)) * (0.5f + float(l < 2 ? s & 0xF : s >> 4)));
    }
};

struct Iq2SC {
    enum : uint { WORDS = 20, META = 1 };
    struct Shared {
        uint2 grid[1024];
    };
    COLUMN_INLINE static void load(threadgroup Shared &t, ushort tid, ushort threads) {
        for (ushort i = tid; i < 1024; i += threads) {
            t.grid[i] = as_type<uint2>(iq2s_grid[i]);
        }
    }
    COLUMN_INLINE static void entry(threadgroup Shared &t, device const uint *wq, ushort m, ushort ib32, ushort l, thread uint4 &w,
                                    thread half &scale) {
        const uint qh = byte_of(wq[16 * 32], wq[17 * 32], ib32), s = byte_of(wq[18 * 32], wq[19 * 32], ib32);
        const uint idx = ((wq[ib32 * 32] >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
        w = byte_halves(as_type<ulong>(t.grid[idx])) ^ sign_halves((wq[(8 + ib32) * 32] >> (8 * l)) & 0xFF);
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
    enum : uint { WORDS = 18, META = 1 };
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

// Output n of a pair of expert_stage or expert_thin: MODE 0 (gate) stores it; MODE 1 (up)
// stores silu(gate) times it in half, divided by 64 to stay in the half range; MODE 2 (down)
// stores it times the pair's route weight, and the 64 back.
template <int MODE>
COLUMN_INLINE void expert_store(device float *y, device const float *gate, device const uint *route, uint pair, uint n, float v,
                                constant ColumnParams &p) {
    const ulong at = ulong(pair) * p.out_stride + n;
    if (MODE == 0) {
        y[at] = v;
    } else if (MODE == 1) {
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
template <class E, int MODE, int R>
COLUMN_INLINE void expert_thin_tile(threadgroup typename E::Shared &t, device const uint *codes, device const ushort *meta,
                                    device const half *x, device float *y, device const uint *pairs, device const uint *route,
                                    device const float *gate, constant ColumnParams &p, uint g, ushort lane) {
    const uint blocks = p.in_dim / 256;
    device const half *rows[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        rows[r] = x + ulong(MODE == 2 ? pairs[r] : pairs[r] / p.used) * p.in_stride;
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
            expert_store<MODE>(y, gate, route, pairs[r], n, acc[r], p);
        }
    }
}

// One SIMD group of expert_stage: the 32 columns of group g for FM matrix tiles of 8 of its
// tile's `live` pairs (the rows past them repeat the last). At each step of 32 inputs, lane c
// decodes the step's 32 weights of column c into the SIMD group's own stage, in the order of
// the matrix tiles (input 8 j + c' of the stage is input 4 c' + j of the step, as in
// column_stage); then the SIMD group multiplies them by its rows of x, read through the plan.
// MODE 0: y[pair] = the sums (gate; x rows are the pairs' activation rows). MODE 1: half
// y[pair] = silu(gate[pair]) times the sums, over 64 (up). MODE 2: y[pair] = the sums times
// the pair's route weight, times 64 (down; x rows are the pairs' rows that mode 1 wrote). The
// 64 comes from the grids, in halves of value / 64.
template <class E, int MODE, int FM>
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
            rows[r][e] = (MODE == 2 ? pair : pair / p.used) * p.in_stride + 4 * fm;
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
                    expert_store<MODE>(y, gate, route, pairs[row], n, c[i][r][e], p);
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
template <class E, int MODE>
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
        expert_stage_tile<E, MODE, 1>(t, mine, codes, meta, x, y, pairs, live, route, gate, p, g, lane);
        break;
    case 2:
        expert_stage_tile<E, MODE, 2>(t, mine, codes, meta, x, y, pairs, live, route, gate, p, g, lane);
        break;
    case 3:
        expert_stage_tile<E, MODE, 3>(t, mine, codes, meta, x, y, pairs, live, route, gate, p, g, lane);
        break;
    default:
        expert_stage_tile<E, MODE, 4>(t, mine, codes, meta, x, y, pairs, live, route, gate, p, g, lane);
        break;
    }
}

// The tiles of expert_stage's list that hold THIN_PAIRS pairs or fewer (expert_thin_tile):
// without the stages, more threadgroups fit in a core. Same arguments and grid as
// expert_stage, which leaves these tiles out. Most tiles of a verify cycle are thin: against
// expert_stage on all tiles, the verify cycles of 8 and 16 streams take 14 to 17 % less GPU
// time (the thin path inside expert_stage, with its stages, saved 4 %).
template <class E, int MODE>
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
        expert_thin_tile<E, MODE, 1>(t, codes, meta, x, y, pairs, route, gate, p, g, lane);
        break;
    case 2:
        expert_thin_tile<E, MODE, 2>(t, codes, meta, x, y, pairs, route, gate, p, g, lane);
        break;
    case 3:
        expert_thin_tile<E, MODE, 3>(t, codes, meta, x, y, pairs, route, gate, p, g, lane);
        break;
    default:
        expert_thin_tile<E, MODE, 4>(t, codes, meta, x, y, pairs, route, gate, p, g, lane);
        break;
    }
}

#define EXPERT_STAGE(E, T, NAME)                                                                                   \
    template [[host_name("expert_stage_gate_" NAME)]] kernel decltype(expert_stage<E, 0>) expert_stage<E, 0>; \
    template [[host_name("expert_stage_up_" NAME)]] kernel decltype(expert_stage<E, 1>) expert_stage<E, 1>;   \
    template [[host_name("expert_stage_down_" NAME)]] kernel decltype(expert_stage<E, 2>) expert_stage<E, 2>; \
    template [[host_name("expert_thin_gate_" NAME)]] kernel decltype(expert_thin<T, 0>) expert_thin<T, 0>;    \
    template [[host_name("expert_thin_up_" NAME)]] kernel decltype(expert_thin<T, 1>) expert_thin<T, 1>;      \
    template [[host_name("expert_thin_down_" NAME)]] kernel decltype(expert_thin<T, 2>) expert_thin<T, 2>;
EXPERT_STAGE(Iq2XxsE, Iq2XxsE, "iq2_xxs")
EXPERT_STAGE(Iq2XsC, Iq2XsT, "iq2_xs")
EXPERT_STAGE(Iq2SC, Iq2SC, "iq2_s")
EXPERT_STAGE(Iq1ME, Iq1ME, "iq1_m")

COLUMN_MMA(F32, "f32")
COLUMN_MMA(BF16, "bf16")
COLUMN_MMA(Q8_0, "q8_0")
COLUMN_MMA(Q4K, "q4_k")
COLUMN_MMA(Q5K, "q5_k")
COLUMN_FRAG(F32, "f32")
COLUMN_FRAG(BF16, "bf16")
COLUMN_FRAG(Q8_0, "q8_0")
COLUMN_FRAG(Q4K, "q4_k")
COLUMN_FRAG(Q5K, "q5_k")
