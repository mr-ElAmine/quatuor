// The model's kernels besides the matrix products: hyper-connections, Gated DeltaNet, QSA
// attention, expert routing, the per-layer embedding and the head. Each follows the CPU
// reference (src/reference/mod.rs) operation by operation, in f32.
//
// A cycle runs `rows` activation rows. Row t belongs to the stream held in state slot
// rows[t].slot, at position rows[t].pos. The rows of one stream are consecutive and form a
// group; the recurrent kernels walk a group's rows in order.
#include "common.h"

constant constexpr uint EMBD = 2048;
constant constexpr uint STREAMS = 4;
constant constexpr uint WIDTH = EMBD * STREAMS; // the streams of one row, side by side

constant constexpr uint HEAD = 128;      // Gated DeltaNet head
constant constexpr uint KEY_HEADS = 16;
constant constexpr uint VALUE_HEADS = 32;
constant constexpr uint CONV = 8192;     // q, k and v channels
constant constexpr uint QKVZ = 12288;    // q, k, v, then z
constant constexpr uint GDN_OUT = 4096;

constant constexpr uint Q_HEADS = 16;    // QSA
constant constexpr uint KV_HEADS = 2;
constant constexpr uint Q_HEAD = 256;
constant constexpr uint KV_WIDTH = KV_HEADS * Q_HEAD;

// The QSA indexer: past IDX_TOP complete blocks of IDX_BLOCK tokens, a row attends to the
// IDX_TOP blocks it scores highest and to its tail (the tokens after its last complete block).
constant constexpr uint IDX_HEADS = 4;
constant constexpr uint IDX_DIM = 128;
constant constexpr uint IDX_BLOCK = 4;
constant constexpr uint IDX_TOP = 512;

constant constexpr uint EXPERTS = 256;
constant constexpr uint USED = 8;

constant constexpr uint PLE_TAPS = 9;    // (kernel - 1) * dilation rows of history

struct Row {
    uint slot;
    uint pos;
};

struct Group {
    uint slot;
    uint first;
    uint count;
    uint unused;
};

struct Step {
    uint width;   // the row length a kernel reads, see each kernel
    uint rank;    // HC: the low rank; the inject weights follow it
    uint layer;   // the layer's index among the layers of its kind
    uint layers;  // layers of that kind
    uint context; // positions per stream in the KV cache
    float eps;
    float scale;
    uint verify;  // 1: the cycle verifies a draft, the recurrent states stay as they are
};

inline float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float silu(float x) {
    return x * sigmoid(x);
}

// The sum of v over the threadgroup; every thread gets it.
inline float group_sum(float v, threadgroup float *part, ushort sg, ushort sgs, ushort lane) {
    v = simd_sum(v);
    if (lane == 0) {
        part[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (ushort i = 0; i < sgs; ++i) {
        total += part[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// xn[t][s] = res[t][s] / rms(res[t][s]) * gamma[s]: grid (streams, rows), 256 threads.
kernel void hc_norm(device const float *res [[buffer(0)]],
                    device const float *gamma [[buffer(1)]],
                    device float *xn [[buffer(2)]],
                    constant Step &p [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    ushort tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort sgs [[simdgroups_per_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    const uint at = (tg.y * STREAMS + tg.x) * EMBD;
    device const float4 *r = reinterpret_cast<device const float4 *>(res + at);
    const float4 a = r[tid], b = r[tid + 256];
    const float inv = rsqrt(group_sum(dot(a, a) + dot(b, b), part, sg, sgs, lane) / EMBD + p.eps);
    device const float4 *g = reinterpret_cast<device const float4 *>(gamma + tg.x * EMBD);
    device float4 *o = reinterpret_cast<device float4 *>(xn + at);
    o[tid] = a * inv * g[tid];
    o[tid + 256] = b * inv * g[tid + 256];
}

// act[t][i] = silu(scale * lo[t][i]) for the rank first outputs of the down projection,
// whose rows are `width` long: grid (rows), rank threads.
kernel void hc_act(device const float *lo [[buffer(0)]],
                   device float *act [[buffer(1)]],
                   constant Step &p [[buffer(2)]],
                   uint t [[threadgroup_position_in_grid]],
                   ushort i [[thread_index_in_threadgroup]]) {
    act[t * p.rank + i] = silu(lo[t * p.width + i] * p.scale);
}

// h[i] = silu(h[i]) u[i] for i < width: grid width / 256 groups of 256 threads.
kernel void silu_mul(device float *h [[buffer(0)]],
                     device const float *u [[buffer(1)]],
                     constant Step &p [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < p.width) {
        h[i] = silu(h[i]) * u[i];
    }
}

// mixed[t][d] = scale * sum_s xn[t][s][d] sigmoid(gate[t][s][d]), and in half precision
// mixed_h[t][d]: grid (EMBD / 256, rows).
kernel void hc_mix(device const float *xn [[buffer(0)]],
                   device const float *gate [[buffer(1)]],
                   device float *mixed [[buffer(2)]],
                   device half *mixed_h [[buffer(3)]],
                   constant Step &p [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   ushort tid [[thread_index_in_threadgroup]]) {
    const uint d = tg.x * 256 + tid, t = tg.y;
    float sum = 0.0f;
    for (uint s = 0; s < STREAMS; ++s) {
        const uint at = (t * STREAMS + s) * EMBD + d;
        sum += xn[at] * sigmoid(gate[at]);
    }
    mixed[t * EMBD + d] = sum * p.scale;
    mixed_h[t * EMBD + d] = half(sum * p.scale);
}

// res[t][s] += out[t] * 2 sigmoid(scale * lo[t][rank + s]), where the FFN's out adds the
// shared expert: moe[t] + sigmoid(shared_gate[t]) shared[t]. Grid (EMBD / 256, rows).
template <bool SHARED>
kernel void hc_combine(device float *res [[buffer(0)]],
                       device const float *out [[buffer(1)]],
                       device const float *lo [[buffer(2)]],
                       device const float *shared_out [[buffer(3)]],
                       device const float *shared_gate [[buffer(4)]],
                       constant Step &p [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]]) {
    const uint d = tg.x * 256 + tid, t = tg.y;
    float o = out[t * EMBD + d];
    if (SHARED) {
        o += sigmoid(shared_gate[t]) * shared_out[t * EMBD + d];
    }
    for (uint s = 0; s < STREAMS; ++s) {
        const float w = 2.0f * sigmoid(lo[t * p.width + p.rank + s] * p.scale);
        res[(t * STREAMS + s) * EMBD + d] += o * w;
    }
}

template [[host_name("hc_combine")]] kernel decltype(hc_combine<false>) hc_combine<false>;
template [[host_name("hc_combine_shared")]] kernel decltype(hc_combine<true>) hc_combine<true>;

// taps[t][k] = the mean of the streams of res[t], with k = p.layer among p.width taps per
// row: the hidden states DFlash2 reads. Grid (EMBD / 256, rows).
kernel void hc_tap(device const float *res [[buffer(0)]],
                   device float *taps [[buffer(1)]],
                   constant Step &p [[buffer(2)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   ushort tid [[thread_index_in_threadgroup]]) {
    const uint d = tg.x * 256 + tid, t = tg.y;
    float sum = 0.0f;
    for (uint s = 0; s < STREAMS; ++s) {
        sum += res[(t * STREAMS + s) * EMBD + d];
    }
    taps[(t * p.width + p.layer) * EMBD + d] = sum / STREAMS;
}

// The short causal convolution of the q, k and v channels, then silu: one thread per
// channel along the rows of its group. state[slot][layer] keeps the last 3 inputs, oldest
// first. Grid (CONV / 256, groups).
kernel void gdn_conv(device const float *qkvz [[buffer(0)]],
                     device const float *weights [[buffer(1)]],
                     device float *state [[buffer(2)]],
                     device float *co [[buffer(3)]],
                     device const Group *groups [[buffer(4)]],
                     constant Step &p [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort tid [[thread_index_in_threadgroup]]) {
    const uint c = tg.x * 256 + tid;
    const Group g = groups[tg.y];
    device float *h = state + (ulong(g.slot) * p.layers + p.layer) * 3 * CONV + c;
    const float4 w = reinterpret_cast<device const float4 *>(weights)[c];
    float h0 = h[0], h1 = h[CONV], h2 = h[2 * CONV];
    for (uint r = 0; r < g.count; ++r) {
        const uint t = g.first + r;
        const float x = qkvz[t * QKVZ + c];
        co[t * CONV + c] = silu(w.w * x + w.x * h0 + w.y * h1 + w.z * h2);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (p.verify == 0) {
        h[0] = h0;
        h[CONV] = h1;
        h[2 * CONV] = h2;
    }
}

// After a verified cycle: the conv state of each GDN layer moves past the first g.count
// rows of the group, whose inputs stay in the layer's rows of qkvz (p.width rows per
// layer). Grid (CONV / 256, groups, GDN layers).
kernel void gdn_conv_commit(device const float *qkvz [[buffer(0)]],
                            device float *state [[buffer(1)]],
                            device const Group *groups [[buffer(2)]],
                            constant Step &p [[buffer(3)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]]) {
    const uint c = tg.x * 256 + tid, layer = tg.z;
    const Group g = groups[tg.y];
    device float *h = state + (ulong(g.slot) * p.layers + layer) * 3 * CONV + c;
    device const float *x = qkvz + ulong(layer) * p.width * QKVZ + c;
    float next[3];
    for (uint k = 0; k < 3; ++k) {
        const uint v = k + g.count;
        next[k] = v < 3 ? h[v * CONV] : x[(g.first + v - 3) * QKVZ];
    }
    for (uint k = 0; k < 3; ++k) {
        h[k * CONV] = next[k];
    }
}

constant constexpr uint GDN_COLUMNS = 8; // state columns per SIMD group

// The inputs of the delta rule that do not depend on the state, for every row of the cycle
// at once: SIMD group kh normalizes q and k of key head kh in place in co and gives their dot
// product, qk[t][kh]; lanes 0 and 1 give beta and the decay of value heads 2 kh and 2 kh + 1,
// gd[t][h] = (beta, decay). offsets as in gdn_replay. Grid (rows), KEY_HEADS SIMD groups.
kernel void gdn_prep(device float *co [[buffer(0)]],
                     device const float *ba [[buffer(1)]],
                     device const float *dt [[buffer(2)]],
                     device const float *a [[buffer(3)]],
                     device float2 *gd [[buffer(4)]],
                     device float *qk [[buffer(5)]],
                     constant Step &p [[buffer(6)]],
                     uint t [[threadgroup_position_in_grid]],
                     ushort kh [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    device float4 *row = reinterpret_cast<device float4 *>(co + ulong(t) * CONV);
    float4 q = row[(kh * HEAD) / 4 + lane];
    float4 k = row[(KEY_HEADS * HEAD + kh * HEAD) / 4 + lane];
    q *= rsqrt(simd_sum(dot(q, q)) + p.eps);
    k *= rsqrt(simd_sum(dot(k, k)) + p.eps);
    row[(kh * HEAD) / 4 + lane] = q;
    row[(KEY_HEADS * HEAD + kh * HEAD) / 4 + lane] = k;
    const float d = simd_sum(dot(q, k));
    if (lane == 0) {
        qk[t * KEY_HEADS + kh] = d;
    }
    if (lane < 2) {
        const uint h = 2 * kh + lane;
        const float beta = sigmoid(ba[t * 2 * VALUE_HEADS + h]);
        const float x = ba[t * 2 * VALUE_HEADS + VALUE_HEADS + h] + dt[h];
        gd[t * VALUE_HEADS + h] = float2(beta, exp((x > 20.0f ? x : log(1.0f + exp(x))) * a[h]));
    }
}

// The gated delta rule of one value head along the rows of each group, from gdn_prep's
// inputs: grid (value heads, groups), HEAD / GDN_COLUMNS SIMD groups. SIMD group sg owns the
// state columns j = 8 sg .. 8 sg + 7; lane l holds their rows 4 l .. 4 l + 3.
// state[slot][layer][head] stores S transposed, in half: S[i][j] at j * HEAD + i; the rule
// runs on it in float. Both products of a row use the state before its update,
// S' = d S + k delta with delta = beta (v - d S.k): S'.q = d S.q + delta k.q. The SIMD
// groups never wait for each other; y gets the outputs before their gated norm (gdn_gate).
kernel void gdn_step(device const float *co [[buffer(0)]],
                     device const float2 *gd [[buffer(1)]],
                     device const float *qk [[buffer(2)]],
                     device half *state [[buffer(3)]],
                     device float *y [[buffer(4)]],
                     device const Group *groups [[buffer(5)]],
                     constant Step &p [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, kh = h % KEY_HEADS;
    const Group g = groups[tg.y];
    device half4 *S = reinterpret_cast<device half4 *>(state + ((ulong(g.slot) * p.layers + p.layer) * VALUE_HEADS + h) * HEAD * HEAD);
    float4 st[GDN_COLUMNS];
    for (uint c = 0; c < GDN_COLUMNS; ++c) {
        st[c] = float4(S[(GDN_COLUMNS * sg + c) * (HEAD / 4) + lane]);
    }
    for (uint r = 0; r < g.count; ++r) {
        const uint t = g.first + r;
        device const float4 *row = reinterpret_cast<device const float4 *>(co + t * CONV);
        const float4 q = row[(kh * HEAD) / 4 + lane];
        const float4 k = row[(KEY_HEADS * HEAD + kh * HEAD) / 4 + lane];
        const float4 v0 = row[(2 * KEY_HEADS * HEAD + h * HEAD + GDN_COLUMNS * sg) / 4];
        const float4 v1 = row[(2 * KEY_HEADS * HEAD + h * HEAD + GDN_COLUMNS * sg) / 4 + 1];
        const float2 bd = gd[t * VALUE_HEADS + h];
        const float kq = qk[t * KEY_HEADS + kh];
        float o = 0.0f;
#pragma unroll
        for (uint c = 0; c < GDN_COLUMNS; ++c) {
            const float sk = simd_sum(dot(st[c], k)), sq = simd_sum(dot(st[c], q));
            const float delta = bd.x * ((c < 4 ? v0[c] : v1[c - 4]) - bd.y * sk);
            st[c] = st[c] * bd.y + k * delta;
            o = lane == c ? (bd.y * sq + delta * kq) * p.scale : o;
        }
        if (lane < GDN_COLUMNS) {
            y[t * GDN_OUT + h * HEAD + GDN_COLUMNS * sg + lane] = o;
        }
    }
    if (p.verify == 0) {
        for (uint c = 0; c < GDN_COLUMNS; ++c) {
            S[(GDN_COLUMNS * sg + c) * (HEAD / 4) + lane] = half4(st[c]);
        }
    }
}

// The gated RMS norm of gdn_step's outputs, in place: grid (rows, value heads), 32 threads.
kernel void gdn_gate(device const float *qkvz [[buffer(0)]],
                     device const float *norm [[buffer(1)]],
                     device float *y [[buffer(2)]],
                     constant Step &p [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x, h = tg.y;
    device float4 *out = reinterpret_cast<device float4 *>(y + t * GDN_OUT + h * HEAD) + lane;
    const float4 o = *out;
    const float inv = rsqrt(simd_sum(dot(o, o)) / HEAD + p.eps);
    const float4 z = reinterpret_cast<device const float4 *>(qkvz + t * QKVZ + CONV + h * HEAD)[lane];
    *out = o * inv * reinterpret_cast<device const float4 *>(norm)[lane] * (1.0f / (1.0f + exp(-z)));
}

// After a verified cycle: the delta rule of one value head of one GDN layer over the first
// g.count rows of the group, from the layer's rows of co (k normalized by gdn_prep) and ba
// (p.width rows per layer), into the state. Grid (value heads, groups, GDN layers), HEAD / GDN_COLUMNS SIMD groups;
// offsets[2 l] and offsets[2 l + 1] locate the dt bias and the a of GDN layer l in vectors.
kernel void gdn_replay(device const float *co [[buffer(0)]],
                       device const float *ba [[buffer(1)]],
                       device const float *vectors [[buffer(2)]],
                       device const uint *offsets [[buffer(3)]],
                       device half *state [[buffer(4)]],
                       device const Group *groups [[buffer(5)]],
                       constant Step &p [[buffer(6)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, kq = h % KEY_HEADS, layer = tg.z;
    const Group g = groups[tg.y];
    device const float *dt = vectors + offsets[2 * layer];
    device const float *a = vectors + offsets[2 * layer + 1];
    device half4 *S = reinterpret_cast<device half4 *>(state + ((ulong(g.slot) * p.layers + layer) * VALUE_HEADS + h) * HEAD * HEAD);
    co += ulong(layer) * p.width * CONV;
    ba += ulong(layer) * p.width * 2 * VALUE_HEADS;
    float4 st[GDN_COLUMNS];
    for (uint c = 0; c < GDN_COLUMNS; ++c) {
        st[c] = float4(S[(GDN_COLUMNS * sg + c) * (HEAD / 4) + lane]);
    }
    const float dth = dt[h], ah = a[h];
    for (uint r = 0; r < g.count; ++r) {
        const uint t = g.first + r;
        device const float4 *row = reinterpret_cast<device const float4 *>(co + t * CONV);
        const float4 k = row[(KEY_HEADS * HEAD + kq * HEAD) / 4 + lane];
        const float beta = sigmoid(ba[t * 2 * VALUE_HEADS + h]);
        const float x = ba[t * 2 * VALUE_HEADS + VALUE_HEADS + h] + dth;
        const float decay = exp((x > 20.0f ? x : log(1.0f + exp(x))) * ah);
        for (uint c = 0; c < GDN_COLUMNS; ++c) {
            const uint j = GDN_COLUMNS * sg + c;
            const float v = co[t * CONV + 2 * KEY_HEADS * HEAD + h * HEAD + j];
            st[c] *= decay;
            const float delta = (v - simd_sum(dot(st[c], k))) * beta;
            st[c] += k * delta;
        }
    }
    for (uint c = 0; c < GDN_COLUMNS; ++c) {
        S[(GDN_COLUMNS * sg + c) * (HEAD / 4) + lane] = half4(st[c]);
    }
}

// QSA inputs of one row: RMS norm and rotary embedding of each query head (SIMD groups
// 0..15) and key head (16, 17); keys and values go to the cache, in half precision. Lane l holds the dims
// l + 32 m, so the rotated pairs (i, i + 32) of the first 64 dims are its first two values.
// rope[pos * 32 + i] = (cos, sin) of pos / base^(2 i / 64). Grid (rows), 18 SIMD groups.
kernel void qsa_prep(device const float *qg [[buffer(0)]],
                     device const float *kx [[buffer(1)]],
                     device const float *vx [[buffer(2)]],
                     device const float *q_norm [[buffer(3)]],
                     device const float *k_norm [[buffer(4)]],
                     device const float2 *rope [[buffer(5)]],
                     device float *queries [[buffer(6)]],
                     device half *keys [[buffer(7)]],
                     device half *values [[buffer(8)]],
                     device const Row *rows [[buffer(9)]],
                     constant Step &p [[buffer(10)]],
                     uint t [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const Row row = rows[t];
    const bool query = sg < Q_HEADS;
    const uint head = query ? sg : sg - Q_HEADS;
    device const float *src = query ? qg + t * 2 * Q_HEADS * Q_HEAD + head * 2 * Q_HEAD : kx + t * KV_WIDTH + head * Q_HEAD;
    device const float *w = query ? q_norm : k_norm;
    float v[8];
    float sq = 0.0f;
    for (uint m = 0; m < 8; ++m) {
        v[m] = src[lane + 32 * m];
        sq += v[m] * v[m];
    }
    const float inv = rsqrt(simd_sum(sq) / Q_HEAD + p.eps);
    for (uint m = 0; m < 8; ++m) {
        v[m] *= inv * w[lane + 32 * m];
    }
    const float2 cs = rope[row.pos * 32 + lane];
    const float x0 = v[0], x1 = v[1];
    v[0] = x0 * cs.x - x1 * cs.y;
    v[1] = x0 * cs.y + x1 * cs.x;
    if (query) {
        for (uint m = 0; m < 8; ++m) {
            queries[t * Q_HEADS * Q_HEAD + head * Q_HEAD + lane + 32 * m] = v[m];
        }
        return;
    }
    const ulong at = ((ulong(row.slot) * p.layers + p.layer) * p.context + row.pos) * KV_WIDTH + head * Q_HEAD;
    for (uint m = 0; m < 8; ++m) {
        keys[at + lane + 32 * m] = half(v[m]);
        values[at + lane + 32 * m] = half(vx[t * KV_WIDTH + head * Q_HEAD + lane + 32 * m]);
    }
}

// bf16 values kept as their 16 bits: rounded to nearest even, widened exactly.
inline ushort to_bf16(float x) {
    const uint u = as_type<uint>(x);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float from_bf16(ushort h) {
    return as_type<float>(uint(h) << 16);
}

// The indexer's inputs of one row, as the model computes them in bf16: each query head (SIMD
// groups 0..3) RMS-normalized, scaled by q_norm and rotated as the attention's heads are,
// into queries[row][head][dim]; the raw key (SIMD group 4) into the slot's keys at the row's
// position. Lane l holds the dims l + 32 m. Grid (rows), 5 SIMD groups.
kernel void qsa_index_prep(device const float *qraw [[buffer(0)]],
                           device const float *kraw [[buffer(1)]],
                           device const float *q_norm [[buffer(2)]],
                           device const float2 *rope [[buffer(3)]],
                           device ushort *queries [[buffer(4)]],
                           device ushort *keys [[buffer(5)]],
                           device const Row *rows [[buffer(6)]],
                           constant Step &p [[buffer(7)]],
                           uint t [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    const Row row = rows[t];
    if (sg == IDX_HEADS) {
        const ulong at = ((ulong(row.slot) * p.layers + p.layer) * p.context + row.pos) * IDX_DIM;
        for (uint m = 0; m < 4; ++m) {
            keys[at + lane + 32 * m] = to_bf16(kraw[t * IDX_DIM + lane + 32 * m]);
        }
        return;
    }
    float v[4];
    float sq = 0.0f;
    for (uint m = 0; m < 4; ++m) {
        v[m] = qraw[(t * IDX_HEADS + sg) * IDX_DIM + lane + 32 * m];
        sq += v[m] * v[m];
    }
    const float inv = rsqrt(simd_sum(sq) / IDX_DIM + p.eps);
    for (uint m = 0; m < 4; ++m) {
        v[m] = v[m] * inv * q_norm[lane + 32 * m];
    }
    const float2 cs = rope[row.pos * 32 + lane];
    const float x0 = v[0], x1 = v[1];
    v[0] = x0 * cs.x - x1 * cs.y;
    v[1] = x1 * cs.x + x0 * cs.y;
    for (uint m = 0; m < 4; ++m) {
        queries[(t * IDX_HEADS + sg) * IDX_DIM + lane + 32 * m] = to_bf16(v[m]);
    }
}

// The key of the block a row completes (its position is the block's last): the mean of the
// block's raw keys, RMS-normalized, scaled by k_norm and rotated to the block's first
// position, into the slot's block keys. Other rows do nothing. Grid (rows), 32 threads.
kernel void qsa_index_pool(device const ushort *keys [[buffer(0)]],
                           device const float *k_norm [[buffer(1)]],
                           device const float2 *rope [[buffer(2)]],
                           device ushort *blocks [[buffer(3)]],
                           device const Row *rows [[buffer(4)]],
                           constant Step &p [[buffer(5)]],
                           uint t [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    const Row row = rows[t];
    if (row.pos % IDX_BLOCK != IDX_BLOCK - 1) {
        return;
    }
    const uint first = row.pos + 1 - IDX_BLOCK;
    const ulong base = (ulong(row.slot) * p.layers + p.layer) * p.context;
    float v[4];
    float sq = 0.0f;
    for (uint m = 0; m < 4; ++m) {
        float sum = 0.0f;
        for (uint j = 0; j < IDX_BLOCK; ++j) {
            sum += from_bf16(keys[(base + first + j) * IDX_DIM + lane + 32 * m]);
        }
        v[m] = sum / IDX_BLOCK;
        sq += v[m] * v[m];
    }
    const float inv = rsqrt(simd_sum(sq) / IDX_DIM + p.eps);
    for (uint m = 0; m < 4; ++m) {
        v[m] = v[m] * inv * k_norm[lane + 32 * m];
    }
    const float2 cs = rope[first * 32 + lane];
    const float x0 = v[0], x1 = v[1];
    v[0] = x0 * cs.x - x1 * cs.y;
    v[1] = x1 * cs.x + x0 * cs.y;
    const ulong at = (base / IDX_BLOCK + row.pos / IDX_BLOCK) * IDX_DIM;
    for (uint m = 0; m < 4; ++m) {
        blocks[at + lane + 32 * m] = to_bf16(v[m]);
    }
}

// The scores of a row's complete blocks, if it has more than IDX_TOP: for block b, the sum
// over the heads of relu(q_h . k_b), over sqrt(IDX_DIM). scores[row][block]. Grid (block
// tiles of 128, rows), 128 threads: one block each.
kernel void qsa_index_score(device const ushort *queries [[buffer(0)]],
                            device const ushort *blocks [[buffer(1)]],
                            device float *scores [[buffer(2)]],
                            device const Row *rows [[buffer(3)]],
                            constant Step &p [[buffer(4)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 q[IDX_HEADS * IDX_DIM / 4];
    const uint t = tg.y;
    const Row row = rows[t];
    const uint complete = (row.pos + 1) / IDX_BLOCK;
    const uint b = tg.x * 128 + tid;
    if (complete <= IDX_TOP || tg.x * 128 >= complete) {
        return;
    }
    for (uint i = tid; i < IDX_HEADS * IDX_DIM / 4; i += 128) {
        device const ushort *src = queries + t * IDX_HEADS * IDX_DIM + 4 * i;
        q[i] = float4(from_bf16(src[0]), from_bf16(src[1]), from_bf16(src[2]), from_bf16(src[3]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (b >= complete) {
        return;
    }
    device const ushort4 *k = reinterpret_cast<device const ushort4 *>(
        blocks + ((ulong(row.slot) * p.layers + p.layer) * (p.context / IDX_BLOCK) + b) * IDX_DIM);
    float dots[IDX_HEADS] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = 0; i < IDX_DIM / 4; ++i) {
        const ushort4 kh = k[i];
        const float4 kf = float4(from_bf16(kh.x), from_bf16(kh.y), from_bf16(kh.z), from_bf16(kh.w));
        for (uint h = 0; h < IDX_HEADS; ++h) {
            dots[h] += dot(q[h * IDX_DIM / 4 + i], kf);
        }
    }
    float score = 0.0f;
    for (uint h = 0; h < IDX_HEADS; ++h) {
        score += max(dots[h], 0.0f);
    }
    // The sign bit cleared: the select orders the scores by their bits.
    scores[ulong(t) * (p.context / IDX_BLOCK) + b] = as_type<float>(as_type<uint>(score / sqrt(float(IDX_DIM))) & 0x7FFFFFFFu);
}

// The IDX_TOP blocks a row with more complete blocks attends to, in increasing order, into
// lists[row]: the highest scores, ties broken towards the earlier block. A radix select over
// the bits of the scores (never negative) finds the IDX_TOP-th highest, 8 bits a pass; a
// scan then writes the blocks above it and the earliest equal to it. Grid (rows), 256
// threads.
kernel void qsa_index_select(device const float *scores [[buffer(0)]],
                             device uint *lists [[buffer(1)]],
                             device const Row *rows [[buffer(2)]],
                             constant Step &p [[buffer(3)]],
                             uint t [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint histogram[256];
    threadgroup uint found[2];
    threadgroup uint totals[2][8];
    const Row row = rows[t];
    const uint complete = (row.pos + 1) / IDX_BLOCK;
    if (complete <= IDX_TOP) {
        return;
    }
    device const uint *s = reinterpret_cast<device const uint *>(scores + ulong(t) * (p.context / IDX_BLOCK));
    uint prefix = 0, mask = 0, wanted = IDX_TOP;
    for (int pass = 0; pass < 4; ++pass) {
        const uint shift = pass == 3 ? 0u : uint(23 - 8 * pass);
        const uint bins = pass == 3 ? 128u : 256u;
        atomic_store_explicit(&histogram[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < complete; b += 256) {
            const uint v = s[b];
            if ((v & mask) == prefix) {
                atomic_fetch_add_explicit(&histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint above = 0;
            for (uint bin = bins; bin-- > 0;) {
                const uint count = atomic_load_explicit(&histogram[bin], memory_order_relaxed);
                if (above + count >= wanted) {
                    found[0] = bin;
                    found[1] = wanted - above;
                    break;
                }
                above += count;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= found[0] << shift;
        mask |= (bins - 1) << shift;
        wanted = found[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // prefix is now the IDX_TOP-th highest score; `wanted` of the blocks equal to it go in.
    const uint chunk = (complete + 255) / 256;
    const uint from = min(tid * chunk, complete), to = min(from + chunk, complete);
    uint greater = 0, equal = 0;
    for (uint b = from; b < to; ++b) {
        greater += s[b] > prefix ? 1u : 0u;
        equal += s[b] == prefix ? 1u : 0u;
    }
    const uint greater_before = simd_prefix_exclusive_sum(greater), equal_before = simd_prefix_exclusive_sum(equal);
    if (lane == 31) {
        totals[0][sg] = greater_before + greater;
        totals[1][sg] = equal_before + equal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint g = greater_before, e = equal_before;
    for (ushort i = 0; i < sg; ++i) {
        g += totals[0][i];
        e += totals[1][i];
    }
    device uint *list = lists + ulong(t) * IDX_TOP;
    uint out = g + min(e, wanted);
    for (uint b = from; b < to; ++b) {
        const uint v = s[b];
        if (v > prefix) {
            list[out++] = b;
        } else if (v == prefix) {
            if (e < wanted) {
                list[out++] = b;
            }
            ++e;
        }
    }
}

// The chunks a row's positions split into at most: the size of the partial results that
// qsa_combine merges.
constant constexpr uint ATT_CHUNKS = 9;
// Query heads that share a key head.
constant constexpr uint GQA = Q_HEADS / KV_HEADS;

// Half k (0 to 7) of eight packed in a uint4.
inline half half_of(uint4 u, uint k) {
    return as_type<half2>(u[k / 2])[k % 2];
}

// Causal attention of one row's GQA query heads that share a key head, over one chunk of the
// positions it attends, with an online softmax. The positions, in order: with at most IDX_TOP
// complete blocks, every position up to the row's own; past that, the blocks of its list
// (qsa_index_select), then its tail. The row's p.width chunks take whole steps of 32 of them.
// One SIMD group, whose products stay in registers: S = Q K^T leaves the scores in the layout
// that O = P V takes as its left operand, so no threadgroup memory or barrier sits between
// them. Lane (fm, fn) of a matrix (lane_of) works for head fm. A step takes 4 matrices x of 8
// positions (positions 8 x + n of the step). The inner index of a product may name any element
// as long as both operands agree: in S, step (b, k) gives inner index i dim 64 b + 8 i + k, so
// that a lane's key elements of 8 steps are 8 consecutive halves of one position; in O, matrix
// (g, j) gives column n dim 64 g + 8 n + j, so that a lane's value elements of 8 matrices are
// 16 consecutive halves. Q goes to threadgroup memory as float pairs, each lane its own words.
// With p.width chunks of more than one, the chunk's running max and sum and its weighted
// values go into part (qsa_combine merges the chunks); with one, the result goes through the
// output gate into out. Grid (KV_HEADS, rows, p.width), one SIMD group.
kernel void qsa_attend(device const float *queries [[buffer(0)]],
                       device const half *keys [[buffer(1)]],
                       device const half *values [[buffer(2)]],
                       device float *part [[buffer(3)]],
                       device float2 *part_ml [[buffer(4)]],
                       device const Row *rows [[buffer(5)]],
                       device const uint *lists [[buffer(6)]],
                       device const float *qg [[buffer(7)]],
                       device float *out [[buffer(8)]],
                       constant Step &p [[buffer(9)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    // The lane's Q elements of each step, [step][lane]; at the end, O as [head][dim].
    threadgroup float stage[GQA * Q_HEAD];
    threadgroup float2 *qs = reinterpret_cast<threadgroup float2 *>(stage);
    const uint kvh = tg.x, t = tg.y, c = tg.z;
    const Row row = rows[t];
    const ulong base = (ulong(row.slot) * p.layers + p.layer) * p.context * KV_WIDTH + kvh * Q_HEAD;
    const uint complete = (row.pos + 1) / IDX_BLOCK;
    const bool sparse = complete > IDX_TOP;
    const uint listed = IDX_TOP * IDX_BLOCK;
    const uint count = sparse ? listed + row.pos + 1 - complete * IDX_BLOCK : row.pos + 1;
    device const uint *list = lists + ulong(t) * IDX_TOP;
    // The row's positions in p.width chunks of whole steps.
    const uint per = (count + 32 * p.width - 1) / (32 * p.width) * 32;
    const uint first = c * per, last = min(first + per, count);
    const Lane at_lane = lane_of(lane);
    const uint fm = at_lane.row, fn = at_lane.col, head = kvh * GQA + fm;
    device const float *q = queries + (ulong(t) * Q_HEADS + head) * Q_HEAD;
    for (uint b = 0; b < Q_HEAD / 64; ++b) {
        for (uint k = 0; k < 8; ++k) {
            qs[(b * 8 + k) * 32 + lane] = float2(q[64 * b + 8 * fn + k], q[64 * b + 8 * fn + 8 + k]);
        }
    }
    float m = -FLT_MAX, l = 0.0f;  // head fm's running max and sum
    float2 o[Q_HEAD / 8];          // matrix (g, j) at 8 g + j: dims 64 g + 8 fn + j and + 8 of head fm
    for (uint i = 0; i < Q_HEAD / 8; ++i) {
        o[i] = 0.0f;
    }
    for (uint at = first; at < last; at += 32) {
        // Lane l finds the position of the step's position l; the others take it by shuffle.
        const uint i = at + lane;
        const uint own = i >= last ? 0 : (!sparse ? i : (i < listed ? list[i / IDX_BLOCK] * IDX_BLOCK + i % IDX_BLOCK : complete * IDX_BLOCK + i - listed));
        float2 s[4];
        for (uint x = 0; x < 4; ++x) {
            s[x] = 0.0f;
            device const half *k0 = keys + base + ulong(simd_shuffle(own, 8 * x + fn)) * KV_WIDTH + 8 * fm;
            device const half *k1 = keys + base + ulong(simd_shuffle(own, 8 * x + fn + 1)) * KV_WIDTH + 8 * fm;
            for (uint b = 0; b < Q_HEAD / 64; ++b) {
                const uint4 u0 = *reinterpret_cast<device const uint4 *>(k0 + 64 * b);
                const uint4 u1 = *reinterpret_cast<device const uint4 *>(k1 + 64 * b);
                for (uint k = 0; k < 8; ++k) {
                    mma<float, half>(s[x], float2(qs[(b * 8 + k) * 32 + lane]), half2(half_of(u0, k), half_of(u1, k)));
                }
            }
        }
        // Head fm's scores at positions 8 x + fn and 8 x + fn + 1; the 4 lanes of a head differ
        // in lane bits 0 and 3.
        float top = -FLT_MAX;
        for (uint x = 0; x < 4; ++x) {
            for (uint e = 0; e < 2; ++e) {
                s[x][e] = at + 8 * x + fn + e < last ? s[x][e] * p.scale : -FLT_MAX;
                top = max(top, s[x][e]);
            }
        }
        top = max(top, simd_shuffle_xor(top, 1));
        top = max(top, simd_shuffle_xor(top, 8));
        const float mn = max(m, top), corr = exp(m - mn);
        float sum = 0.0f;
        for (uint x = 0; x < 4; ++x) {
            for (uint e = 0; e < 2; ++e) {
                s[x][e] = at + 8 * x + fn + e < last ? exp(s[x][e] - mn) : 0.0f;
                sum += s[x][e];
            }
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        l = l * corr + sum;
        m = mn;
        for (uint i2 = 0; i2 < Q_HEAD / 8; ++i2) {
            o[i2] *= corr;
        }
        for (uint x = 0; x < 4; ++x) {
            device const half *v0 = values + base + ulong(simd_shuffle(own, 8 * x + fm)) * KV_WIDTH + 8 * fn;
            for (uint g = 0; g < Q_HEAD / 64; ++g) {
                const uint4 w0 = *reinterpret_cast<device const uint4 *>(v0 + 64 * g);
                const uint4 w1 = *reinterpret_cast<device const uint4 *>(v0 + 64 * g + 8);
                for (uint j = 0; j < 8; ++j) {
                    mma<float, half>(o[8 * g + j], s[x], half2(half_of(w0, j), half_of(w1, j)));
                }
            }
        }
    }
    if (p.width > 1 && fn == 0) {
        part_ml[(ulong(t) * Q_HEADS + head) * ATT_CHUNKS + c] = float2(m, l);
    }
    // O through threadgroup memory, so that each store of the SIMD group is contiguous; with one
    // chunk, divided by the head's sum. A head's lanes hold its sum.
    const float scale = p.width == 1 ? 1.0f / l : 1.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < Q_HEAD / 64; ++g) {
        for (uint j = 0; j < 8; ++j) {
            for (uint e = 0; e < 2; ++e) {
                stage[fm * Q_HEAD + 64 * g + 8 * fn + 8 * e + j] = o[8 * g + j][e] * scale;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float4 *o4 = reinterpret_cast<threadgroup const float4 *>(stage);
    for (uint i = lane; i < GQA * Q_HEAD / 4; i += 32) {
        const uint hl = i / (Q_HEAD / 4), d4 = i % (Q_HEAD / 4), h = kvh * GQA + hl;
        if (p.width == 1) {
            const float4 gate = reinterpret_cast<device const float4 *>(qg + ulong(t) * 2 * Q_HEADS * Q_HEAD + h * 2 * Q_HEAD + Q_HEAD)[d4];
            reinterpret_cast<device float4 *>(out + ulong(t) * Q_HEADS * Q_HEAD + h * Q_HEAD)[d4] = o4[i] * (1.0f / (1.0f + exp(-gate)));
        } else {
            reinterpret_cast<device float4 *>(part + ((ulong(t) * Q_HEADS + h) * ATT_CHUNKS + c) * Q_HEAD)[d4] = o4[i];
        }
    }
}

// The attention of one row's head from the p.width chunks the cycle ran (qsa_attend), then
// the output gate. An empty chunk weighs nothing. Lane l holds dims 8 l .. 8 l + 7. Grid
// (Q_HEADS, rows), 32 threads.
kernel void qsa_combine(device const float *part [[buffer(0)]],
                        device const float2 *part_ml [[buffer(1)]],
                        device const float *qg [[buffer(2)]],
                        device float *out [[buffer(3)]],
                        constant Step &p [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, t = tg.y;
    const ulong first = (ulong(t) * Q_HEADS + h) * ATT_CHUNKS;
    float m = -FLT_MAX;
    for (uint c = 0; c < p.width; ++c) {
        m = max(m, part_ml[first + c].x);
    }
    float l = 0.0f;
    float4 a0 = 0.0f, a1 = 0.0f;
    for (uint c = 0; c < p.width; ++c) {
        const float2 ml = part_ml[first + c];
        if (ml.y == 0.0f) {
            continue;
        }
        const float w = exp(ml.x - m);
        device const float4 *pv = reinterpret_cast<device const float4 *>(part + (first + c) * Q_HEAD) + 2 * lane;
        a0 += pv[0] * w;
        a1 += pv[1] * w;
        l += ml.y * w;
    }
    device const float4 *gv = reinterpret_cast<device const float4 *>(qg + t * 2 * Q_HEADS * Q_HEAD + h * 2 * Q_HEAD + Q_HEAD) + 2 * lane;
    const float4 g0 = 1.0f / (1.0f + exp(-gv[0])), g1 = 1.0f / (1.0f + exp(-gv[1]));
    device float4 *o = reinterpret_cast<device float4 *>(out + t * Q_HEADS * Q_HEAD + h * Q_HEAD) + 2 * lane;
    o[0] = a0 / l * g0;
    o[1] = a1 / l * g1;
}

// The router of one row: the 8 largest of the 256 logits (the lowest index wins a tie),
// their softmax weights renormalized over the 8, and the raw logit of the shared expert's
// gate. route[t * 8 + k] = (expert, weight bits). Grid (rows), 256 threads: all of them
// share the gate's dot product, the first SIMD group picks the experts.
kernel void moe_route(device const float *logits [[buffer(0)]],
                      device const float *x [[buffer(1)]],
                      device const float *shared_weights [[buffer(2)]],
                      device uint *route [[buffer(3)]],
                      device float *shared_gate [[buffer(4)]],
                      constant Step &p [[buffer(5)]],
                      uint t [[threadgroup_position_in_grid]],
                      ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort sgs [[simdgroups_per_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    device const float4 *w4 = reinterpret_cast<device const float4 *>(shared_weights);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + t * EMBD);
    const float d = dot(w4[2 * tid], x4[2 * tid]) + dot(w4[2 * tid + 1], x4[2 * tid + 1]);
    const float gate = group_sum(d, part, sg, sgs, lane);
    if (sg != 0) {
        return;
    }
    float v[EXPERTS / 32];
    bool taken[EXPERTS / 32];
    float top = -FLT_MAX;
    for (uint m = 0; m < EXPERTS / 32; ++m) {
        v[m] = logits[t * EXPERTS + lane + 32 * m];
        taken[m] = false;
        top = max(top, v[m]);
    }
    top = simd_max(top);
    uint chosen[USED];
    float weight[USED];
    float total = 0.0f;
    for (uint k = 0; k < USED; ++k) {
        float best = -FLT_MAX;
        uint index = 0xFFFFFFFFu;
        for (uint m = 0; m < EXPERTS / 32; ++m) {
            if (!taken[m] && v[m] > best) {
                best = v[m];
                index = lane + 32 * m;
            }
        }
        const float most = simd_max(best);
        const uint pick = simd_min(best == most ? index : 0xFFFFFFFFu);
        if (pick % 32 == lane) {
            taken[pick / 32] = true;
        }
        chosen[k] = pick;
        weight[k] = exp(most - top);
        total += weight[k];
    }
    for (uint k = 0; k < USED; ++k) {
        if (lane == k) {
            route[(t * USED + k) * 2] = chosen[k];
            route[(t * USED + k) * 2 + 1] = as_type<uint>(weight[k] / total);
        }
    }
    if (lane == 0) {
        shared_gate[t] = gate;
    }
}

// Entry j (oldest first) of the PLE history of channel c once r rows of the group are
// done: the rows of the cycle keep their normalized values in `stash`, not in `hist`.
inline float ple_entry(device const float *hist, device const float *stash, uint first, uint j, uint r, uint c) {
    const uint v = j + r;
    return v < PLE_TAPS ? hist[v * WIDTH + c] : stash[(first + v - PLE_TAPS) * WIDTH + c];
}

// The history of channel c moves past the first `count` rows of the group.
inline void ple_shift(device float *hist, device const float *stash, uint first, uint count, uint c) {
    for (uint j = 0; j < PLE_TAPS; ++j) {
        hist[j * WIDTH + c] = ple_entry(hist, stash, first, j, count, c);
    }
}

// The per-layer embedding of row t and stream s for the thread's channels c0 .. c0 + 7 (dims
// d0 .. d0 + 7 of the stream): the gate from the key and the stream q, both normalized; the
// gated value, and its normalized form that the convolution reads.
inline void ple_gated(device const float *key, device const float *value, device const float *q, device const float *norm_key,
                      device const float *norm_query, device const float *norm_conv, uint t, uint c0, uint d0, float eps,
                      threadgroup float *part, ushort sg, ushort sgs, ushort lane, thread float *gated, thread float *normalized) {
    float k[8], kk = 0.0f, qq = 0.0f;
    for (uint i = 0; i < 8; ++i) {
        k[i] = key[t * WIDTH + c0 + i];
        kk += k[i] * k[i];
        qq += q[i] * q[i];
    }
    const float kinv = rsqrt(group_sum(kk, part, sg, sgs, lane) / EMBD + eps);
    const float qinv = rsqrt(group_sum(qq, part, sg, sgs, lane) / EMBD + eps);
    float sc = 0.0f;
    for (uint i = 0; i < 8; ++i) {
        sc += k[i] * kinv * norm_key[c0 + i] * q[i] * qinv * norm_query[c0 + i];
    }
    const float score = group_sum(sc, part, sg, sgs, lane) * rsqrt(float(EMBD));
    const float gate = sigmoid((score < 0.0f ? -1.0f : 1.0f) * sqrt(max(abs(score), 1e-6f)));
    float gg = 0.0f;
    for (uint i = 0; i < 8; ++i) {
        gated[i] = value[t * EMBD + d0 + i] * gate;
        gg += gated[i] * gated[i];
    }
    const float ginv = rsqrt(group_sum(gg, part, sg, sgs, lane) / EMBD + eps);
    for (uint i = 0; i < 8; ++i) {
        normalized[i] = gated[i] * ginv * norm_conv[c0 + i];
    }
}

// The normalized gated value of every row and stream (ple_gated) into stash[t], for
// ple_apply's convolution. Grid (streams, rows), 256 threads, 8 channels each.
kernel void ple_norm(device const float *key [[buffer(0)]],
                     device const float *value [[buffer(1)]],
                     device const float *res [[buffer(2)]],
                     device const float *norm_key [[buffer(3)]],
                     device const float *norm_query [[buffer(4)]],
                     device const float *norm_conv [[buffer(5)]],
                     device float *stash [[buffer(6)]],
                     constant Step &p [[buffer(7)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort sgs [[simdgroups_per_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    const uint s = tg.x, t = tg.y, d0 = tid * 8, c0 = s * EMBD + d0;
    float gated[8], normalized[8];
    ple_gated(key, value, res + (t * STREAMS + s) * EMBD + d0, norm_key, norm_query, norm_conv, t, c0, d0, p.eps, part, sg, sgs, lane, gated,
              normalized);
    for (uint i = 0; i < 8; ++i) {
        stash[t * WIDTH + c0 + i] = normalized[i];
    }
}

// The per-layer embedding of row t and stream s: ple_gated again, then the dilated causal
// convolution over the normalized rows t - 9, t - 6, t - 3 and t, from history[slot] (the last
// 9 normalized rows of the 4 streams before the cycle, oldest first) or from stash (ple_norm);
// res += gated + silu. p.width groups. Grid (streams, rows), 256 threads, 8 channels each.
kernel void ple_apply(device const float *key [[buffer(0)]],
                      device const float *value [[buffer(1)]],
                      device float *res [[buffer(2)]],
                      device const float *norm_key [[buffer(3)]],
                      device const float *norm_query [[buffer(4)]],
                      device const float *norm_conv [[buffer(5)]],
                      device const float *conv [[buffer(6)]],
                      device const float *history [[buffer(7)]],
                      device const Group *groups [[buffer(8)]],
                      device const float *stash [[buffer(9)]],
                      constant Step &p [[buffer(10)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort sgs [[simdgroups_per_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    const uint s = tg.x, t = tg.y, d0 = tid * 8, c0 = s * EMBD + d0;
    uint gi = 0;
    while (gi + 1 < p.width && groups[gi + 1].first <= t) {
        ++gi;
    }
    const Group g = groups[gi];
    const uint r = t - g.first;
    device const float *hist = history + ulong(g.slot) * PLE_TAPS * WIDTH;
    device float *q = res + (t * STREAMS + s) * EMBD + d0;
    float gated[8], normalized[8];
    ple_gated(key, value, q, norm_key, norm_query, norm_conv, t, c0, d0, p.eps, part, sg, sgs, lane, gated, normalized);
    device const float4 *w = reinterpret_cast<device const float4 *>(conv);
    for (uint i = 0; i < 8; ++i) {
        const uint c = c0 + i;
        const float4 wc = w[c];
        const float acc = wc.w * normalized[i] + wc.x * ple_entry(hist, stash, g.first, 0, r, c) + wc.y * ple_entry(hist, stash, g.first, 3, r, c) +
                          wc.z * ple_entry(hist, stash, g.first, 6, r, c);
        q[i] += gated[i] + silu(acc);
    }
}

// The PLE history moves past the first g.count rows of the group: after a cycle that reads, or
// after a verified cycle, with the rows it keeps. Grid (WIDTH / 256, groups).
kernel void ple_commit(device float *history [[buffer(0)]],
                       device const float *stash [[buffer(1)]],
                       device const Group *groups [[buffer(2)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]]) {
    const Group g = groups[tg.y];
    ple_shift(history + ulong(g.slot) * PLE_TAPS * WIDTH, stash, g.first, g.count, tg.x * 256 + tid);
}

// captures[t][k] = mixed[t], with k = p.layer among p.width captures per row: the block
// input of the layer after a layer DFlash2 reads. Grid (EMBD / 256, rows).
kernel void capture(device const float *mixed [[buffer(0)]],
                    device float *captures [[buffer(1)]],
                    constant Step &p [[buffer(2)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    ushort tid [[thread_index_in_threadgroup]]) {
    const uint d = tg.x * 256 + tid, t = tg.y;
    captures[(t * p.width + p.layer) * EMBD + d] = mixed[t * EMBD + d];
}

// dst[i] = src[index[i]]: the rows of the cycle that get the head. Grid (EMBD / 256, rows).
kernel void gather_rows(device const float *src [[buffer(0)]],
                        device float *dst [[buffer(1)]],
                        device const uint *index [[buffer(2)]],
                        constant Step &p [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]]) {
    const uint d = tg.x * 256 + tid, i = tg.y;
    dst[i * EMBD + d] = src[index[i] * EMBD + d];
}

// The pairs of the route that one threadgroup of moe_count and moe_place takes: a slice.
constant constexpr uint GROUP_SLICE = 256;

// The plan of the grouped expert kernels from the p.width (row, expert) pairs of the route,
// in three steps over the whole GPU (moe_count, moe_scan, moe_place). The active experts get
// consecutive places, each with the start of its pairs in the list and their count (layout:
// PLAN_* in common.h).
//
// Step 1. Threadgroup s counts the pairs of each expert in its slice, and gives each pair its
// rank among the earlier pairs of the slice that go to the same expert.
// counts: [slice][expert]; ranks: [pair]. Grid (slices), GROUP_SLICE threads.
kernel void moe_count(device const uint *route [[buffer(0)]],
                      device uint *counts [[buffer(1)]],
                      device uint *ranks [[buffer(2)]],
                      constant Step &p [[buffer(3)]],
                      uint s [[threadgroup_position_in_grid]],
                      ushort q [[thread_index_in_threadgroup]]) {
    threadgroup uint experts[GROUP_SLICE];
    threadgroup atomic_uint total[EXPERTS];
    for (uint x = q; x < EXPERTS; x += GROUP_SLICE) {
        atomic_store_explicit(&total[x], 0, memory_order_relaxed);
    }
    const uint first = s * GROUP_SLICE, n = min(GROUP_SLICE, p.width - first);
    const uint e = q < n ? route[2 * (first + q)] : EXPERTS;
    experts[q] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q < n) {
        uint rank = 0;
        for (uint r = 0; r < q; ++r) {
            rank += experts[r] == e ? 1 : 0;
        }
        ranks[first + q] = rank;
        atomic_fetch_add_explicit(&total[e], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint x = q; x < EXPERTS; x += GROUP_SLICE) {
        counts[s * EXPERTS + x] = atomic_load_explicit(&total[x], memory_order_relaxed);
    }
}

// Step 2. Thread e adds up the counts of expert e over the slices; the active experts get
// their places by prefix sums. base[s][e] is where the pairs of expert e from slice s start in
// the list. The tiles of expert_stage, TILE_PAIRS pairs of one expert each: tiles[0] their
// count, tiles[1 + i] tile i as its expert's place (low 16 bits) and its rank among the
// expert's tiles (high 16 bits). One threadgroup of EXPERTS threads.
kernel void moe_scan(device const uint *counts [[buffer(0)]],
                     device uint *base [[buffer(1)]],
                     device uint *plan [[buffer(2)]],
                     device uint *tiles [[buffer(3)]],
                     constant Step &p [[buffer(4)]],
                     ushort e [[thread_index_in_threadgroup]]) {
    threadgroup uint sums[EXPERTS], actives[EXPERTS], firsts[EXPERTS];
    const uint slices = (p.width + GROUP_SLICE - 1) / GROUP_SLICE;
    uint count = 0;
    for (uint s = 0; s < slices; ++s) {
        count += counts[s * EXPERTS + e];
    }
    sums[e] = count;
    actives[e] = count > 0 ? 1 : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Inclusive prefix sums, by doubling steps.
    for (uint step = 1; step < EXPERTS; step *= 2) {
        const uint c = e >= step ? sums[e - step] : 0, a = e >= step ? actives[e - step] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sums[e] += c;
        actives[e] += a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint start = sums[e] - count, place = actives[e] - (count > 0 ? 1 : 0);
    if (count > 0) {
        plan[PLAN_EXPERTS + place] = e;
        plan[PLAN_START + place] = start;
        plan[PLAN_COUNT + place] = count;
    }
    if (e == EXPERTS - 1) {
        plan[0] = actives[e];
    }
    const uint mine = (count + TILE_PAIRS - 1) / TILE_PAIRS;
    firsts[e] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 1; step < EXPERTS; step *= 2) {
        const uint f = e >= step ? firsts[e - step] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        firsts[e] += f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < mine; ++i) {
        tiles[1 + firsts[e] - mine + i] = place | (i << 16);
    }
    if (e == EXPERTS - 1) {
        tiles[0] = firsts[e];
    }
    uint at = start;
    for (uint s = 0; s < slices; ++s) {
        base[s * EXPERTS + e] = at;
        at += counts[s * EXPERTS + e];
    }
}

// Step 3. Each pair goes to its place in the list: the start of its expert's pairs from its
// slice, plus its rank. Grid (slices), GROUP_SLICE threads.
kernel void moe_place(device const uint *route [[buffer(0)]],
                      device const uint *base [[buffer(1)]],
                      device const uint *ranks [[buffer(2)]],
                      device uint *plan [[buffer(3)]],
                      constant Step &p [[buffer(4)]],
                      uint s [[threadgroup_position_in_grid]],
                      ushort q [[thread_index_in_threadgroup]]) {
    const uint i = s * GROUP_SLICE + q;
    if (i < p.width) {
        plan[PLAN_PAIRS + base[s * EXPERTS + route[2 * i]] + ranks[i]] = i;
    }
}

// moe[t][d] = the sum of the USED expert outputs of row t: grid (EMBD / 256, rows).
kernel void moe_sum(device const float *parts [[buffer(0)]],
                    device float *moe [[buffer(1)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    ushort tid [[thread_index_in_threadgroup]]) {
    const uint d = tg.x * 256 + tid, t = tg.y;
    float sum = 0.0f;
    for (uint k = 0; k < USED; ++k) {
        sum += parts[(t * USED + k) * EMBD + d];
    }
    moe[t * EMBD + d] = sum;
}

// The index of the largest of `width` logits per row (the lowest index wins a tie):
// grid (rows), 1024 threads.
kernel void argmax(device const float *logits [[buffer(0)]],
                   device uint *tokens [[buffer(1)]],
                   constant Step &p [[buffer(2)]],
                   uint t [[threadgroup_position_in_grid]],
                   ushort tid [[thread_index_in_threadgroup]],
                   ushort threads [[threads_per_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort sgs [[simdgroups_per_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float best_value[32];
    threadgroup uint best_index[32];
    device const float *v = logits + ulong(t) * p.width;
    float best = -FLT_MAX;
    uint index = 0xFFFFFFFFu;
    for (uint i = tid; i < p.width; i += threads) {
        if (v[i] > best) {
            best = v[i];
            index = i;
        }
    }
    float most = simd_max(best);
    uint pick = simd_min(best == most ? index : 0xFFFFFFFFu);
    if (lane == 0) {
        best_value[sg] = most;
        best_index[sg] = pick;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) {
        return;
    }
    best = lane < sgs ? best_value[lane] : -FLT_MAX;
    index = lane < sgs ? best_index[lane] : 0xFFFFFFFFu;
    most = simd_max(best);
    pick = simd_min(best == most ? index : 0xFFFFFFFFu);
    if (lane == 0) {
        tokens[t] = pick;
    }
}
