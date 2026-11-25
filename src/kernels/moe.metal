#include <metal_stdlib>
using namespace metal;

struct MoeParams {
    uint rows, k, top_k, expert_rows;
    float gate_cap, up_cap;
    uint mx;
};

constant float kE4M3[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, NAN,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, NAN};

inline float e4m3(uint v) { return kE4M3[v]; }

constant float kE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

inline float block_dot(device const uchar *w, device const uchar *s, uint blk, bool mx, thread const float4 *x) {
    float d = 0;
    if (mx) {
        device const uchar4 *q = (device const uchar4 *)(w + blk * 16);
        for (uint i = 0; i < 4; i++) {
            uchar4 v = q[i];
            d += dot(float4(e4m3(v.x), e4m3(v.y), e4m3(v.z), e4m3(v.w)), x[i]);
        }
        return d * ldexp(1.0f, int(s[blk / 2]) - 127);
    }
    uint2 q = *(device const uint2 *)(w + blk * 8);
    for (uint i = 0; i < 4; i++) {
        uint v = (i < 2 ? q.x : q.y) >> (16 * (i % 2));
        d += dot(float4(kE2M1[v & 15], kE2M1[(v >> 4) & 15], kE2M1[(v >> 8) & 15], kE2M1[(v >> 12) & 15]), x[i]);
    }
    return d * e4m3(s[blk]);
}

inline float row_dot(device const uchar *w, device const uchar *s, ulong row, constant MoeParams &p, device const float *x, uint lane) {
    const uint blocks = p.k / 16, wbytes = p.mx ? p.k : p.k / 2, sbytes = p.mx ? p.k / 32 : p.k / 16;
    device const uchar *wr = w + row * wbytes, *sr = s + row * sbytes;
    float acc = 0;
    for (uint b = lane; b < blocks; b += 32) {
        float4 xv[4];
        for (uint i = 0; i < 4; i++) xv[i] = ((device const float4 *)(x + b * 16))[i];
        acc += block_dot(wr, sr, b, p.mx, xv);
    }
    return acc;
}

inline float softcap(float v, float c) { return precise::tanh(v / c) * c; }

kernel void moe_gate_up(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]], device const float *factor [[buffer(2)]],
                        device const uint *ids [[buffer(3)]], device const float *x [[buffer(4)]], device float *act [[buffer(5)]],
                        constant MoeParams &p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint j0 = (tg.x * nsg + sg) * 2, slot = tg.y;
    if (j0 >= p.rows) return;
    const uint e = ids[slot];
    const float f = p.mx ? 1.0f : factor[e];
    for (uint j = j0; j < min(j0 + 2, p.rows); j++) {
        const ulong base = (ulong)e * p.expert_rows + 2 * j;
        float g = simd_sum(row_dot(w, s, base, p, x, lane)) * f, u = simd_sum(row_dot(w, s, base + 1, p, x, lane)) * f;
        if (lane == 0) act[slot * p.rows + j] = softcap(g, p.gate_cap) / (1.0f + exp(-g)) * softcap(u, p.up_cap);
    }
}

kernel void moe_down(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]], device const float *factor [[buffer(2)]],
                     device const uint *ids [[buffer(3)]], device const float *weights [[buffer(4)]], device const float *act [[buffer(5)]],
                     device float *y [[buffer(6)]], constant MoeParams &p [[buffer(7)]], uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg * nsg + sg) * 4;
    if (r0 >= p.rows) return;
    for (uint r = r0; r < min(r0 + 4, p.rows); r++) {
        float acc = 0;
        for (uint slot = 0; slot < p.top_k; slot++) {
            const uint e = ids[slot];
            acc += weights[slot] * (p.mx ? 1.0f : factor[e]) * row_dot(w, s, (ulong)e * p.expert_rows + r, p, act + slot * p.k, lane);
        }
        acc = simd_sum(acc);
        if (lane == 0) y[r] = acc;
    }
}
