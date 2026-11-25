#include <metal_stdlib>
using namespace metal;

struct GemvParams {
    uint rows;
    uint k;
};

template <uint R>
inline void gemv_q4_acc(device const uint4 *w, device const bfloat2 *sb, device const float4 *x, uint k,
                        thread const uint *rows, uint n_valid, uint lane, thread float *out) {
    const uint words4 = k / 32, groups = k / 64;
    float acc[R] = {0};
    for (uint c = lane; c < words4; c += 32) {
        float4 xv[8];
        for (uint i = 0; i < 8; i++) xv[i] = x[c * 8 + i];
        float xs = 0;
        for (uint i = 0; i < 8; i++) xs += xv[i].x + xv[i].y + xv[i].z + xv[i].w;
        for (uint r = 0; r < R && r < n_valid; r++) {
            uint4 q = w[(ulong)rows[r] * words4 + c];
            float2 s = float2(sb[(ulong)rows[r] * groups + c / 2]);
            float dot = 0;
            for (uint j = 0; j < 4; j++) {
                uint v = q[j];
                float4 a = xv[2 * j], b = xv[2 * j + 1];
                dot += a.x * float(v & 15) + a.y * float((v >> 4) & 15) + a.z * float((v >> 8) & 15) +
                       a.w * float((v >> 12) & 15) + b.x * float((v >> 16) & 15) + b.y * float((v >> 20) & 15) +
                       b.z * float((v >> 24) & 15) + b.w * float(v >> 28);
            }
            acc[r] += s.x * dot + s.y * xs;
        }
    }
    for (uint r = 0; r < R; r++) out[r] = simd_sum(acc[r]);
}

kernel void gemv_q4(device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]],
                    device const float4 *x [[buffer(2)]], device float *y [[buffer(3)]],
                    constant GemvParams &p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint row0 = (tg * nsg + sg) * 4;
    if (row0 >= p.rows) return;
    uint rows[4] = {row0, row0 + 1, row0 + 2, row0 + 3}, n = min(4u, p.rows - row0);
    float out[4];
    gemv_q4_acc<4>(w, sb, x, p.k, rows, n, lane, out);
    if (lane < n) y[row0 + lane] = out[lane];
}

kernel void gemv_q4_swiglu(device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]],
                           device const float4 *x [[buffer(2)]], device float *y [[buffer(3)]],
                           constant GemvParams &p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint row0 = (tg * nsg + sg) * 4;
    if (row0 >= p.rows) return;
    uint n = min(4u, p.rows - row0);
    uint rows[8] = {row0, row0 + 1, row0 + 2, row0 + 3, p.rows + row0, p.rows + row0 + 1, p.rows + row0 + 2,
                    p.rows + row0 + 3};
    if (n < 4)
        for (uint r = n; r < 4; r++) rows[r] = rows[4 + r] = rows[0];
    float out[8];
    gemv_q4_acc<8>(w, sb, x, p.k, rows, 8, lane, out);
    if (lane < n) {
        float g = out[lane], u = out[4 + lane];
        y[row0 + lane] = g / (1.0f + exp(-g)) * u;
    }
}
