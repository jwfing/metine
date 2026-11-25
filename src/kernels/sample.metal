#include <metal_stdlib>
using namespace metal;

constant uint KMAX = 32;
constant uint TOPK_THREADS = 128;

struct SampleParams {
    uint vocab;
    uint k;
    uint groups;
    uint slot;
    float presence;
    float repetition;
};

kernel void logits_penalty(device float *logits [[buffer(0)]], device const uchar *seen [[buffer(1)]],
                           constant SampleParams &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.vocab || !seen[i]) return;
    float l = logits[i];
    if (p.repetition != 1.0f) l = l > 0 ? l / p.repetition : l * p.repetition;
    logits[i] = l - p.presence;
}

inline bool better(float a, uint ia, float b, uint ib) { return a > b || (a == b && ia < ib); }

kernel void topk_partial(device const float *logits [[buffer(0)]], device float2 *out [[buffer(1)]],
                         constant SampleParams &p [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
    threadgroup float tv[TOPK_THREADS / 2 * KMAX];
    threadgroup uint ti[TOPK_THREADS / 2 * KMAX];
    float v[KMAX];
    uint id[KMAX];
    for (uint j = 0; j < p.k; j++) {
        v[j] = -INFINITY;
        id[j] = 0xFFFFFFFFu;
    }
    uint per = (p.vocab + p.groups - 1) / p.groups, start = g * per, end = min(p.vocab, start + per);
    for (uint i = start + t; i < end; i += TOPK_THREADS) {
        float x = logits[i];
        if (!better(x, i, v[p.k - 1], id[p.k - 1])) continue;
        uint j = p.k - 1;
        while (j > 0 && better(x, i, v[j - 1], id[j - 1])) {
            v[j] = v[j - 1];
            id[j] = id[j - 1];
            j--;
        }
        v[j] = x;
        id[j] = i;
    }
    for (uint stride = 1; stride < TOPK_THREADS; stride *= 2) {
        if (t % (2 * stride) == stride) {
            uint slot = t / (2 * stride);
            for (uint j = 0; j < p.k; j++) {
                tv[slot * KMAX + j] = v[j];
                ti[slot * KMAX + j] = id[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t % (2 * stride) == 0) {
            uint slot = t / (2 * stride);
            float a[KMAX];
            uint ai[KMAX];
            uint x = 0, y = 0;
            for (uint j = 0; j < p.k; j++) {
                float bv = tv[slot * KMAX + y];
                uint bi = ti[slot * KMAX + y];
                if (better(v[x], id[x], bv, bi)) {
                    a[j] = v[x];
                    ai[j] = id[x];
                    x++;
                } else {
                    a[j] = bv;
                    ai[j] = bi;
                    y++;
                }
            }
            for (uint j = 0; j < p.k; j++) {
                v[j] = a[j];
                id[j] = ai[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0)
        for (uint j = 0; j < p.k; j++) out[g * p.k + j] = float2(v[j], as_type<float>(id[j]));
}

kernel void argmax_final(device const float2 *part [[buffer(0)]], device uint *tokens [[buffer(1)]],
                         device uchar *seen [[buffer(2)]], constant SampleParams &p [[buffer(3)]],
                         uint t [[thread_index_in_threadgroup]]) {
    if (t != 0) return;
    float best = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint g = 0; g < p.groups; g++) {
        float v = part[g].x;
        uint i = as_type<uint>(part[g].y);
        if (better(v, i, best, bi)) {
            best = v;
            bi = i;
        }
    }
    tokens[p.slot] = bi;
    seen[bi] = 1;
}
