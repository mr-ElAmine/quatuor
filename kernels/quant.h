// Dequantizers of the GGUF formats: each one turns 16 consecutive weights of a block into
// floats. Sub-chunk `il` of a block holds its weights 16*il .. 16*il + 15.
//
// The arithmetic follows llama.cpp's Metal dequantizers (ggml-metal/kernels/dequantize.h,
// MIT licence, Copyright (c) 2023-2026 The ggml authors; see THIRD_PARTY_NOTICES.md), rewritten over raw block bytes.
#pragma once
#include "common.h"
#include "quant_tables.h"

#define IQ1M_DELTA 0.125f

inline ushort u16_at(device const uchar *p) {
    return *reinterpret_cast<device const ushort *>(p);
}

// F32: a block is 16 floats.
inline void deq_f32(device const uchar *b, short, thread float4x4 &reg) {
    reg = *reinterpret_cast<device const float4x4 *>(b);
}

// BF16: a block is 16 bfloat16 values.
inline void deq_bf16(device const uchar *b, short, thread float4x4 &reg) {
    device const ushort *v = reinterpret_cast<device const ushort *>(b);
    for (short i = 0; i < 16; ++i) {
        reg[i / 4][i % 4] = as_type<float>(uint(v[i]) << 16);
    }
}

// Q8_0: half d, 32 int8. Two sub-chunks per block.
inline void deq_q8_0(device const uchar *b, short il, thread float4x4 &reg) {
    device const char *q = reinterpret_cast<device const char *>(b + 2) + 16 * il;
    const float d = half_at(b);
    for (short i = 0; i < 16; ++i) {
        reg[i / 4][i % 4] = float(q[i]) * d;
    }
}

inline uchar2 scale_min_k4_pair(short j, short k, device const uchar *q) {
    return j < 4 ? uchar2(q[j + k] & 63, q[j + 4 + k] & 63)
                 : uchar2((q[j + 4 + k] & 0xF) | ((q[j - 4 + k] & 0xc0) >> 2),
                          (q[j + 4 + k] >> 4) | ((q[j + k] & 0xc0) >> 2));
}

// Q4_K: half d, half dmin, 12 scale bytes, 128 code bytes.
inline void deq_q4k(device const uchar *b, short il, thread float4x4 &reg) {
    device const uchar *q = b + 16 + (il / 4) * 32 + 16 * (il & 1);
    const short is = (il / 4) * 2;
    il = il & 3;
    const uchar2 sc = scale_min_k4_pair(is, il / 2, b + 4);
    const float d = il < 2 ? half_at(b) : half_at(b) / 16.0f;
    const float dl = d * sc[0];
    const float ml = half_at(b + 2) * sc[1];
    const ushort mask = il < 2 ? 0x0F : 0xF0;
    for (short i = 0; i < 16; ++i) {
        reg[i / 4][i % 4] = dl * float(q[i] & mask) - ml;
    }
}

// Q5_K: half d, half dmin, 12 scale bytes, 32 high-bit bytes, 128 code bytes.
inline void deq_q5k(device const uchar *b, short il, thread float4x4 &reg) {
    device const uchar *q = b + 48 + 32 * (il / 4) + 16 * (il & 1);
    device const uchar *qh = b + 16 + 16 * (il & 1);
    const uchar ul = uchar(1 << (il / 2));
    const short is = (il / 4) * 2;
    il = il & 3;
    const uchar2 sc = scale_min_k4_pair(is, il / 2, b + 4);
    const float d = il < 2 ? half_at(b) : half_at(b) / 16.0f;
    const float dl = d * sc[0];
    const float ml = half_at(b + 2) * sc[1];
    const ushort mask = il < 2 ? 0x0F : 0xF0;
    const float qh_val = il < 2 ? 16.0f : 256.0f;
    for (short i = 0; i < 16; ++i) {
        reg[i / 4][i % 4] = dl * (float(q[i] & mask) + ((qh[i] & ul) ? qh_val : 0.0f)) - ml;
    }
}

// IQ2_XXS: half d, 32 words (grid indices, then signs and scale, per 32 weights).
inline void deq_iq2xxs(device const uchar *b, short il, thread float4x4 &reg) {
    const float d = half_at(b);
    const short ib32 = il / 2;
    il = il % 2;
    device const ushort *q2 = reinterpret_cast<device const ushort *>(b + 2) + 4 * ib32;
    const uint grid_bytes = uint(q2[0]) | (uint(q2[1]) << 16);
    const uint signs_scale = uint(q2[2]) | (uint(q2[3]) << 16);
    const float dl = d * (0.5f + float(signs_scale >> 28)) * 0.25f;
    constant uchar *grid = reinterpret_cast<constant uchar *>(iq2xxs_grid + ((grid_bytes >> (16 * il)) & 0xFF));
    uchar signs = ksigns_iq2xs[(signs_scale >> (14 * il)) & 127];
    for (short i = 0; i < 8; ++i) {
        reg[i / 4][i % 4] = dl * float(grid[i]) * ((signs & kmask_iq2xs[i]) ? -1.0f : 1.0f);
    }
    grid = reinterpret_cast<constant uchar *>(iq2xxs_grid + ((grid_bytes >> (16 * il + 8)) & 0xFF));
    signs = ksigns_iq2xs[(signs_scale >> (14 * il + 7)) & 127];
    for (short i = 0; i < 8; ++i) {
        reg[2 + i / 4][i % 4] = dl * float(grid[i]) * ((signs & kmask_iq2xs[i]) ? -1.0f : 1.0f);
    }
}

// IQ2_XS: half d, 32 words (9-bit grid index, 7-bit sign index), 8 scale bytes.
inline void deq_iq2xs(device const uchar *b, short il, thread float4x4 &reg) {
    const float d = half_at(b);
    const short ib32 = il / 2;
    il = il % 2;
    device const ushort *q2 = reinterpret_cast<device const ushort *>(b + 2) + 4 * ib32;
    const float dl = d * (0.5f + float((b[66 + ib32] >> (4 * il)) & 0xF)) * 0.25f;
    constant uchar *grid = reinterpret_cast<constant uchar *>(iq2xs_grid + (q2[2 * il] & 511));
    uchar signs = ksigns_iq2xs[q2[2 * il] >> 9];
    for (short i = 0; i < 8; ++i) {
        reg[i / 4][i % 4] = dl * float(grid[i]) * ((signs & kmask_iq2xs[i]) ? -1.0f : 1.0f);
    }
    grid = reinterpret_cast<constant uchar *>(iq2xs_grid + (q2[2 * il + 1] & 511));
    signs = ksigns_iq2xs[q2[2 * il + 1] >> 9];
    for (short i = 0; i < 8; ++i) {
        reg[2 + i / 4][i % 4] = dl * float(grid[i]) * ((signs & kmask_iq2xs[i]) ? -1.0f : 1.0f);
    }
}

// IQ2_S: half d, 32 index bytes, 32 sign bytes, 8 high-bit bytes, 8 scale bytes.
inline void deq_iq2s(device const uchar *b, short il, thread float4x4 &reg) {
    const float d = half_at(b);
    const short ib32 = il / 2;
    il = il % 2;
    device const uchar *qs = b + 2 + 4 * ib32 + 2 * il;
    device const uchar *signs = qs + 32;
    const uint qh = uint(b[66 + ib32] >> (4 * il));
    const float dl = d * (0.5f + float((b[74 + ib32] >> (4 * il)) & 0xF)) * 0.25f;
    constant uchar *grid1 = reinterpret_cast<constant uchar *>(iq2s_grid + (qs[0] | ((qh << 8) & 0x300)));
    constant uchar *grid2 = reinterpret_cast<constant uchar *>(iq2s_grid + (qs[1] | ((qh << 6) & 0x300)));
    for (short i = 0; i < 8; ++i) {
        reg[i / 4][i % 4] = dl * float(grid1[i]) * ((signs[0] & kmask_iq2xs[i]) ? -1.0f : 1.0f);
        reg[i / 4 + 2][i % 4] = dl * float(grid2[i]) * ((signs[1] & kmask_iq2xs[i]) ? -1.0f : 1.0f);
    }
}

// IQ1_M: 32 index bytes, 16 bytes of high bits and shifts, 8 scale bytes.
inline void deq_iq1m(device const uchar *b, short il, thread float4x4 &reg) {
    const short ib32 = il / 2;
    il = il % 2;
    device const ushort *sc = reinterpret_cast<device const ushort *>(b + 48);
    const ushort scale_bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = float(as_type<half>(scale_bits));
    device const uchar *qs = b + 4 * ib32 + 2 * il;
    device const uchar *qh = b + 32 + 2 * ib32 + il;
    const float dl = d * float(2 * ((sc[ib32 / 2] >> (6 * (ib32 % 2) + 3 * il)) & 7) + 1);
    const float ml1 = dl * ((qh[0] & 0x08) ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA);
    const float ml2 = dl * ((qh[0] & 0x80) ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA);
    constant uchar *grid1 = reinterpret_cast<constant uchar *>(iq1s_grid_gpu + (qs[0] | ((uint(qh[0]) << 8) & 0x700)));
    constant uchar *grid2 = reinterpret_cast<constant uchar *>(iq1s_grid_gpu + (qs[1] | ((uint(qh[0]) << 4) & 0x700)));
    for (short i = 0; i < 4; ++i) {
        reg[0][i] = dl * float(grid1[i] & 0xF) + ml1;
        reg[1][i] = dl * float(grid1[i] >> 4) + ml1;
        reg[2][i] = dl * float(grid2[i] & 0xF) + ml2;
        reg[3][i] = dl * float(grid2[i] >> 4) + ml2;
    }
}

// IQ4_NL: half d, 16 bytes of 4-bit indices into a non-linear table. Two sub-chunks per block.
inline void deq_iq4nl(device const uchar *b, short il, thread float4x4 &reg) {
    device const ushort *q4 = reinterpret_cast<device const ushort *>(b + 2);
    const float d = half_at(b);
    for (short i = 0; i < 4; ++i) {
        const uint packed = ((uint(q4[2 * i]) | (uint(q4[2 * i + 1]) << 16)) >> (4 * il)) & 0x0f0f0f0f;
        reg[i][0] = d * kvalues_iq4nl_f[packed & 0xFF];
        reg[i][1] = d * kvalues_iq4nl_f[(packed >> 8) & 0xFF];
        reg[i][2] = d * kvalues_iq4nl_f[(packed >> 16) & 0xFF];
        reg[i][3] = d * kvalues_iq4nl_f[packed >> 24];
    }
}
