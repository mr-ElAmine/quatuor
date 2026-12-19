// The DFlash2 draft (incoai/Qwen4-35B-A3B-DFlash2): 5 layers of attention and MLP, each
// wrapped in two-tap grouped dynamic convolutions, over blocks of 8 rows (an anchor token,
// then 7 mask tokens) that attend to the target's hidden states of the stream so far.

#include <metal_stdlib>
using namespace metal;

constant constexpr uint D_EMBD = 2048;
constant constexpr uint D_HEAD = 128;
constant constexpr uint D_KV = 256;      // 2 key-value heads of 128
constant constexpr uint D_Q_PER_KV = 8;  // query heads per key-value head
constant constexpr uint D_BLOCK = 8;
constant constexpr uint D_GROUPS = 128;  // convolution groups of 16 channels
constant constexpr uint D_TAPS = 2;
constant constexpr uint D_TOP = 16;

struct DraftStep {
    uint layer;      // draft layer
    uint layers;     // draft layers
    uint context;    // positions per slot in the KV cache
    uint side;       // convolution: 0 before the block, 1 after it
    uint accumulate; // convolution: add to y
    uint heads;      // head_norm_rope: heads per row
    uint stride;     // head_norm_rope: floats per row; top_k: logits per row
    uint window;     // attention: a query sees the keys less than `window` positions back
    float eps;
    float scale;
    uint unused0;
    uint unused1;
};

// A row of the draft: its stream's slot, its position, and (block rows) the first row of
// its block, whose position is the anchor's: the context ends before it.
struct DraftRow {
    uint slot;
    uint pos;
    uint first;
    uint unused;
};

inline float draft_sum(float v, threadgroup float *part, ushort sg, ushort sgs, ushort lane) {
    v = simd_sum(v);
    if (lane == 0) {
        part[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(lane < sgs ? part[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// y[t] = x[t] / rms(x[t]) * w: grid (rows), 256 threads of 8 channels.
kernel void draft_norm(device const float *x [[buffer(0)]],
                       device const float *w [[buffer(1)]],
                       device float *y [[buffer(2)]],
                       constant DraftStep &p [[buffer(3)]],
                       uint t [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort sgs [[simdgroups_per_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    device const float4 *xr = reinterpret_cast<device const float4 *>(x + ulong(t) * D_EMBD) + 2 * tid;
    const float4 a = xr[0], b = xr[1];
    const float inv = rsqrt(draft_sum(dot(a, a) + dot(b, b), part, sg, sgs, lane) / D_EMBD + p.eps);
    device const float4 *wr = reinterpret_cast<device const float4 *>(w) + 2 * tid;
    device float4 *yr = reinterpret_cast<device float4 *>(y + ulong(t) * D_EMBD) + 2 * tid;
    yr[0] = a * inv * wr[0];
    yr[1] = b * inv * wr[1];
}

// The grouped dynamic causal convolution of side p.side along each block:
// y[t][c] (+)= sum over taps of (base[side][tap][c] + dyn[t][side][tap][c / 16]) x[t - tap][c],
// x before the block's first row being 0. Grid (D_EMBD / 256, rows), 256 threads.
kernel void dyn_conv(device const float *x [[buffer(0)]],
                     device const float *dyn [[buffer(1)]],
                     device const float *base [[buffer(2)]],
                     device float *y [[buffer(3)]],
                     constant DraftStep &p [[buffer(4)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort tid [[thread_index_in_threadgroup]]) {
    const uint c = tg.x * 256 + tid, t = tg.y;
    float acc = 0.0f;
    for (uint tap = 0; tap < D_TAPS && tap <= t % D_BLOCK; ++tap) {
        const float coef = base[(p.side * D_TAPS + tap) * D_EMBD + c] + dyn[t * 2 * D_TAPS * D_GROUPS + (p.side * D_TAPS + tap) * D_GROUPS + c / 16];
        acc += coef * x[(t - tap) * D_EMBD + c];
    }
    device float *out = y + t * D_EMBD + c;
    *out = (p.accumulate != 0 ? *out : 0.0f) + acc;
}

// RMS norm of one head of 128, times w, then the NeoX rotary embedding at the row's
// position: pairs (i, i + 64), rope[pos * 64 + i] = (cos, sin). In place in x (rows of
// p.stride floats). Grid (rows, p.heads), one SIMD group.
kernel void head_norm_rope(device float *x [[buffer(0)]],
                           device const float *w [[buffer(1)]],
                           device const float2 *rope [[buffer(2)]],
                           device const DraftRow *rows [[buffer(3)]],
                           constant DraftStep &p [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    device float *v = x + ulong(tg.x) * p.stride + tg.y * D_HEAD;
    float4 e = float4(v[lane], v[lane + 32], v[lane + 64], v[lane + 96]);
    e *= rsqrt(simd_sum(dot(e, e)) / D_HEAD + p.eps) * float4(w[lane], w[lane + 32], w[lane + 64], w[lane + 96]);
    const uint pos = rows[tg.x].pos;
    const float2 r0 = rope[pos * 64 + lane], r1 = rope[pos * 64 + lane + 32];
    v[lane] = e.x * r0.x - e.z * r0.y;
    v[lane + 64] = e.z * r0.x + e.x * r0.y;
    v[lane + 32] = e.y * r1.x - e.w * r1.y;
    v[lane + 96] = e.w * r1.x + e.y * r1.y;
}

// Context rows into the KV cache of layer p.layer: the keys normed and rotated as in
// head_norm_rope, the values as they are. keys[slot][layer][pos][256]. Grid (rows, 2), one
// SIMD group.
kernel void kv_store(device const float *kx [[buffer(0)]],
                     device const float *vx [[buffer(1)]],
                     device const float *w [[buffer(2)]],
                     device const float2 *rope [[buffer(3)]],
                     device const DraftRow *rows [[buffer(4)]],
                     device float *keys [[buffer(5)]],
                     device float *values [[buffer(6)]],
                     constant DraftStep &p [[buffer(7)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const DraftRow r = rows[tg.x];
    const uint h = tg.y;
    device const float *k = kx + tg.x * D_KV + h * D_HEAD;
    device const float *v = vx + tg.x * D_KV + h * D_HEAD;
    const ulong at = ((ulong(r.slot) * p.layers + p.layer) * p.context + r.pos) * D_KV + h * D_HEAD;
    float4 e = float4(k[lane], k[lane + 32], k[lane + 64], k[lane + 96]);
    e *= rsqrt(simd_sum(dot(e, e)) / D_HEAD + p.eps) * float4(w[lane], w[lane + 32], w[lane + 64], w[lane + 96]);
    const float2 r0 = rope[r.pos * 64 + lane], r1 = rope[r.pos * 64 + lane + 32];
    keys[at + lane] = e.x * r0.x - e.z * r0.y;
    keys[at + lane + 64] = e.z * r0.x + e.x * r0.y;
    keys[at + lane + 32] = e.y * r1.x - e.w * r1.y;
    keys[at + lane + 96] = e.w * r1.x + e.y * r1.y;
    for (uint d = lane; d < D_HEAD; d += 32) {
        values[at + d] = v[d];
    }
}

// Attention of block row t, query head 8 kvh + sg: over the context of its slot (the
// positions before its block's anchor, less than p.window back) and the rows of its block
// up to its own. Grid (rows, 2), 8 SIMD groups; lane l holds dims 4 l .. 4 l + 3.
kernel void draft_attend(device const float *queries [[buffer(0)]],
                         device const float *block_keys [[buffer(1)]],
                         device const float *block_values [[buffer(2)]],
                         device const float *keys [[buffer(3)]],
                         device const float *values [[buffer(4)]],
                         device const DraftRow *rows [[buffer(5)]],
                         device float *out [[buffer(6)]],
                         constant DraftStep &p [[buffer(7)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x, kvh = tg.y, qh = kvh * D_Q_PER_KV + sg;
    const DraftRow r = rows[t];
    const uint anchor = rows[r.first].pos;
    const float4 q = reinterpret_cast<device const float4 *>(queries + t * D_EMBD + qh * D_HEAD)[lane];
    float m = -INFINITY, l = 0.0f;
    float4 acc = 0.0f;
    const ulong base = (ulong(r.slot) * p.layers + p.layer) * p.context * D_KV + kvh * D_HEAD;
    const uint lo = r.pos + 1 > p.window ? r.pos + 1 - p.window : 0;
    for (uint j = lo; j < anchor; ++j) {
        const float4 k = reinterpret_cast<device const float4 *>(keys + base + ulong(j) * D_KV)[lane];
        const float s = simd_sum(dot(q, k)) * p.scale;
        const float next = max(m, s), fix = exp(m - next), e = exp(s - next);
        l = l * fix + e;
        acc = acc * fix + e * reinterpret_cast<device const float4 *>(values + base + ulong(j) * D_KV)[lane];
        m = next;
    }
    for (uint u = r.first; u <= t; ++u) {
        const float4 k = reinterpret_cast<device const float4 *>(block_keys + u * D_KV + kvh * D_HEAD)[lane];
        const float s = simd_sum(dot(q, k)) * p.scale;
        const float next = max(m, s), fix = exp(m - next), e = exp(s - next);
        l = l * fix + e;
        acc = acc * fix + e * reinterpret_cast<device const float4 *>(block_values + u * D_KV + kvh * D_HEAD)[lane];
        m = next;
    }
    reinterpret_cast<device float4 *>(out + t * D_EMBD + qh * D_HEAD)[lane] = acc / l;
}

// The 16 largest of the p.stride logits of each row, largest first: index and value; and
// the log of the sum of the exponentials of all of them. Grid (rows), up to 1024 threads.
kernel void top_k(device const float *logits [[buffer(0)]],
                  device uint *top_index [[buffer(1)]],
                  device float *top_value [[buffer(2)]],
                  device float *log_sum [[buffer(3)]],
                  constant DraftStep &p [[buffer(4)]],
                  uint t [[threadgroup_position_in_grid]],
                  ushort tid [[thread_index_in_threadgroup]],
                  ushort threads [[threads_per_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort sgs [[simdgroups_per_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float group_value[32 * D_TOP];
    threadgroup uint group_index[32 * D_TOP];
    threadgroup float group_max[32], group_sum[32];
    float most = -INFINITY, sum = 0.0f;
    float value[D_TOP];
    uint index[D_TOP];
    for (uint k = 0; k < D_TOP; ++k) {
        value[k] = -INFINITY;
        index[k] = 0;
    }
    device const float *row = logits + ulong(t) * p.stride;
    for (uint i = tid; i < p.stride; i += threads) {
        const float v = row[i];
        if (v > most) {
            sum = sum * exp(most - v) + 1.0f;
            most = v;
        } else {
            sum += exp(v - most);
        }
        if (v > value[D_TOP - 1]) {
            // A walk of fixed length down the sorted list: every index is known when compiling,
            // so the two lists stay in registers. v goes after the values equal to it, then the
            // rest shifts down by one, ties in their order.
            float carried = v;
            uint carried_index = i;
            bool shifting = false;
#pragma unroll
            for (uint k = 0; k < D_TOP; ++k) {
                shifting = shifting || carried > value[k];
                const float kept = value[k];
                const uint kept_index = index[k];
                value[k] = shifting ? carried : kept;
                index[k] = shifting ? carried_index : kept_index;
                carried = shifting ? kept : carried;
                carried_index = shifting ? kept_index : carried_index;
            }
        }
    }
    // The sums of exponentials, relative to the largest logit.
    const float simd_most = simd_max(most);
    const float simd_total = simd_sum(sum * exp(most - simd_most));
    if (lane == 0) {
        group_max[sg] = simd_most;
        group_sum[sg] = simd_total;
    }
    // Each SIMD group merges the sorted lists of its lanes, then SIMD group 0 those of the groups.
    // The lane whose head is taken shifts its list up by one.
    for (uint k = 0; k < D_TOP; ++k) {
        const float mine = value[0];
        const float best = simd_max(mine);
        const ushort who = ushort(simd_min(mine == best ? uint(lane) : 32u));
        const uint chosen = simd_broadcast(index[0], who);
        if (lane == who) {
#pragma unroll
            for (uint j = 0; j + 1 < D_TOP; ++j) {
                value[j] = value[j + 1];
                index[j] = index[j + 1];
            }
            value[D_TOP - 1] = -INFINITY;
        }
        if (lane == 0) {
            group_value[sg * D_TOP + k] = best;
            group_index[sg * D_TOP + k] = chosen;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) {
        return;
    }
    {
        const float m = lane < sgs ? group_max[lane] : -INFINITY;
        const float all_most = simd_max(m);
        const float total = simd_sum(lane < sgs ? group_sum[lane] * exp(m - all_most) : 0.0f);
        if (lane == 0) {
            log_sum[t] = all_most + log(total);
        }
    }
    uint head = 0;
    for (uint k = 0; k < D_TOP; ++k) {
        const bool has = lane < sgs && head < D_TOP;
        const float mine = has ? group_value[lane * D_TOP + head] : -INFINITY;
        const float best = simd_max(mine);
        const ushort who = ushort(simd_min(mine == best ? uint(lane) : 32u));
        const uint chosen = simd_broadcast(has ? group_index[lane * D_TOP + head] : 0u, who);
        if (lane == who) {
            ++head;
        }
        if (lane == 0) {
            top_value[t * D_TOP + k] = best;
            top_index[t * D_TOP + k] = chosen;
        }
    }
}

// The path of each block (one SIMD group per block, grid = blocks): position by position,
// the candidate of best score, its logit plus the low-rank edge from the token before:
// predecessor(before) * select[t] . successor(candidate). The codebooks are bf16, indexed by
// head row; the anchor's predecessor row comes per block. The probability of the choice
// weighs the candidates by their scores and the rest of the vocabulary by its logits.
kernel void draft_select(device const uint *top_index [[buffer(0)]],
                         device const float *top_value [[buffer(1)]],
                         device const float *select [[buffer(2)]],
                         device const float *log_sum [[buffer(3)]],
                         device const ushort *predecessor [[buffer(4)]],
                         device const ushort *successor [[buffer(5)]],
                         device const ushort *anchor [[buffer(6)]],
                         device uint *chosen [[buffer(7)]],
                         device float *probability [[buffer(8)]],
                         constant DraftStep &p [[buffer(9)]],
                         uint b [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint rank = p.stride;
    device const ushort *before = anchor + ulong(b) * rank;
    for (uint position = 0; position + 1 < D_BLOCK; ++position) {
        const uint t = b * D_BLOCK + 1 + position;
        float scores[D_TOP];
        float best = -INFINITY;
        uint best_k = 0;
        for (uint k = 0; k < D_TOP; ++k) {
            device const ushort *next = successor + ulong(top_index[t * D_TOP + k]) * rank;
            float partial = 0.0f;
            for (uint i = lane; i < rank; i += 32) {
                const float gated = as_type<float>(uint(before[i]) << 16) * select[t * rank + i];
                partial += as_type<float>(uint(next[i]) << 16) * gated;
            }
            scores[k] = top_value[t * D_TOP + k] + simd_sum(partial);
            if (scores[k] > best) {
                best = scores[k];
                best_k = k;
            }
        }
        const float top = max(best, log_sum[t]);
        float candidates = 0.0f, unary = 0.0f;
        for (uint k = 0; k < D_TOP; ++k) {
            candidates += exp(scores[k] - top);
            unary += exp(top_value[t * D_TOP + k] - top);
        }
        const float rest = max(exp(log_sum[t] - top) - unary, 0.0f);
        const uint head = top_index[t * D_TOP + best_k];
        if (lane == 0) {
            chosen[b * (D_BLOCK - 1) + position] = head;
            probability[b * (D_BLOCK - 1) + position] = exp(best - top) / (candidates + rest);
        }
        before = predecessor + ulong(head) * rank;
    }
}
