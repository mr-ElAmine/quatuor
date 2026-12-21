// The formats of the column kernels: the weight decoders, the sinks and the helpers they share. The
// production column kernels (production/column.metal) and the lab column_mma kernels include it.
#include "quant.h"

// The decoders and sinks must melt into their kernel: a sink left behind a call keeps its
// accumulators in memory.
#define COLUMN_INLINE inline __attribute__((always_inline))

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
    enum : uint { WORDS = 256,
                  META = 0 };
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
    COLUMN_INLINE static void eighth([[maybe_unused]] threadgroup Shared &t, device const uint *wq, [[maybe_unused]] ushort meta, ushort e, thread S &sink) {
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
    enum : uint { WORDS = 128,
                  META = 0 };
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
    COLUMN_INLINE static void eighth([[maybe_unused]] threadgroup Shared &t, device const uint *wq, [[maybe_unused]] ushort meta, ushort e, thread S &sink) {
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
    enum : uint { WORDS = 68,
                  META = 0 };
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
    COLUMN_INLINE static void eighth([[maybe_unused]] threadgroup Shared &t, device const uint *wq, [[maybe_unused]] ushort meta, ushort e, thread S &sink) {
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
    enum : uint { WORDS = 36,
                  META = 0 };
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
    COLUMN_INLINE static void eighth([[maybe_unused]] threadgroup Shared &t, device const uint *wq, [[maybe_unused]] ushort meta, ushort e, thread S &sink) {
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
    enum : uint { WORDS = 44,
                  META = 0 };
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
    COLUMN_INLINE static void eighth([[maybe_unused]] threadgroup Shared &t, device const uint *wq, [[maybe_unused]] ushort meta, ushort e, thread S &sink) {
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
    enum : uint { WORDS = 16,
                  META = 1 };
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
    enum : uint { WORDS = 18,
                  META = 1 };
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
    enum : uint { WORDS = 16,
                  META = 1 };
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
    enum : uint { WORDS = 20,
                  META = 1 };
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
    enum : uint { WORDS = 14,
                  META = 0 };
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
// Stage the two bytes of each input pair in separate 16-bit lanes.
// The spacing of half values from 16 to 32 is exactly 1/64.
COLUMN_INLINE uint2 grid_bytes(ulong grid) {
    const uint2 lanes = as_type<uint2>(grid);
    return uint2((lanes.x & 0xFFFF) | (lanes.y << 16), (lanes.x >> 16) | (lanes.y & 0xFFFF0000));
}

COLUMN_INLINE uint4 byte_halves(uint2 packed) {
    uint4 result;
#pragma unroll
    for (ushort s = 0; s < 4; ++s) {
        const uint q = (packed[s / 2] >> (8 * (s & 1))) & 0x00FF00FFu;
        result[s] = as_type<uint>(as_type<half2>(q | 0x4C004C00u) - 16.0h);
    }
    return result;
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
    enum : uint { WORDS = 16,
                  META = 1 };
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

// Each word holds four pairs of nibbles. Place their even and odd nibbles in
// separate 16-bit lanes once per grid load, for both expert kernels.
struct Iq1ME {
    enum : uint { WORDS = 14,
                  META = 0 };
    typedef Iq1M::Shared Shared;
    COLUMN_INLINE static void load(threadgroup Shared &t, ushort tid, ushort threads) {
        for (ushort i = tid; i < 2048; i += threads) {
            // Nibbles, least significant first: 01234567 -> 02134657 -> 02461357.
            uint g = iq1s_grid_gpu[i];
            g = (g & 0xF00FF00Fu) | ((g & 0x00F000F0u) << 4) | ((g & 0x0F000F00u) >> 4);
            t.grid[i] = (g & 0xFF0000FFu) | ((g & 0x0000FF00u) << 8) | ((g & 0x00FF0000u) >> 8);
        }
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
        // A half at 128 has spacing 1/8. Both shifts and every nibble are exact.
        const half bias = (h & ((l & 1) ? 0x80 : 0x08)) ? 129.125h : 128.875h;
        const uint g = t.grid[idx];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint q = ((g >> (4 * k)) & 0x000F000Fu) << 3;
            w[k] = as_type<uint>(as_type<half2>(q | 0x58005800u) - bias);
        }
    }
};
