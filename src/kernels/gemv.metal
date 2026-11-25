#include <metal_stdlib>
using namespace metal;

struct GemvParams {
    uint rows;
    uint k;
    float eps;
};

template <uint R, bool NORM>
inline float gemv_q4_acc(device const uint4 *w, device const bfloat2 *sb, device const float4 *x,
                         device const float4 *nw, uint k, thread const uint *rows, uint n_valid, uint lane,
                         thread float *out) {
    const uint words4 = k / 32, groups = k / 64;
    float acc[R] = {0}, sq = 0;
    for (uint c = lane; c < words4; c += 32) {
        float4 xv[8];
        for (uint i = 0; i < 8; i++) {
            xv[i] = x[c * 8 + i];
            if (NORM) {
                sq += dot(xv[i], xv[i]);
                xv[i] *= nw[c * 8 + i];
            }
        }
        float xs = 0;
        for (uint i = 0; i < 8; i++) xs += xv[i].x + xv[i].y + xv[i].z + xv[i].w;
        for (uint r = 0; r < R && r < n_valid; r++) {
            uint4 q = w[(ulong)rows[r] * words4 + c];
            float2 s = float2(sb[(ulong)rows[r] * groups + c / 2]);
            float dot = 0;
            for (uint j = 0; j < 4; j++) {
                uint v = q[j] ^ 0x88888888u;
                float4 a = xv[2 * j], b = xv[2 * j + 1];
                dot += a.x * float(v & 15) + a.y * float((v >> 4) & 15) + a.z * float((v >> 8) & 15) +
                       a.w * float((v >> 12) & 15) + b.x * float((v >> 16) & 15) + b.y * float((v >> 20) & 15) +
                       b.z * float((v >> 24) & 15) + b.w * float(v >> 28);
            }
            acc[r] += s.x * dot + s.y * xs;
        }
    }
    for (uint r = 0; r < R; r++) out[r] = simd_sum(acc[r]);
    return NORM ? simd_sum(sq) : 0.0f;
}

enum GemvMode : uint { kStore = 0, kAdd = 1, kSwiglu = 2 };

template <uint MODE, bool NORM>
inline void gemv_q4_impl(device const uint4 *w, device const bfloat2 *sb, device const float4 *x,
                         device const float4 *nw, device float *y, constant GemvParams &p, uint tg, uint sg,
                         uint nsg, uint lane) {
    uint row0 = (tg * nsg + sg) * 4;
    if (row0 >= p.rows) return;
    uint n = min(4u, p.rows - row0);
    if (MODE == kSwiglu) {
        uint rows[8] = {row0, row0 + 1, row0 + 2, row0 + 3, p.rows + row0, p.rows + row0 + 1, p.rows + row0 + 2,
                        p.rows + row0 + 3};
        for (uint r = n; r < 4; r++) rows[r] = rows[4 + r] = rows[0];
        float out[8];
        float sq = gemv_q4_acc<8, NORM>(w, sb, x, nw, p.k, rows, 8, lane, out);
        float scale = NORM ? rsqrt(sq / float(p.k) + p.eps) : 1.0f;
        if (lane < n) {
            float g = out[lane] * scale, u = out[4 + lane] * scale;
            y[row0 + lane] = g / (1.0f + exp(-g)) * u;
        }
    } else {
        uint rows[4] = {row0, row0 + 1, row0 + 2, row0 + 3};
        float out[4];
        float sq = gemv_q4_acc<4, NORM>(w, sb, x, nw, p.k, rows, n, lane, out);
        float scale = NORM ? rsqrt(sq / float(p.k) + p.eps) : 1.0f;
        if (lane < n) {
            float v = out[lane] * scale;
            if (MODE == kAdd) y[row0 + lane] += v;
            else y[row0 + lane] = v;
        }
    }
}

#define GEMV_ARGS                                                                                              \
    device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]],                              \
        device const float4 *x [[buffer(2)]], device float *y [[buffer(3)]]
#define GEMV_IDS                                                                                               \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                     \
        uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]

kernel void gemv_q4(GEMV_ARGS, constant GemvParams &p [[buffer(4)]], GEMV_IDS) {
    gemv_q4_impl<kStore, false>(w, sb, x, nullptr, y, p, tg, sg, nsg, lane);
}

kernel void gemv_q4_add(GEMV_ARGS, constant GemvParams &p [[buffer(4)]], GEMV_IDS) {
    gemv_q4_impl<kAdd, false>(w, sb, x, nullptr, y, p, tg, sg, nsg, lane);
}

kernel void gemv_q4_norm(GEMV_ARGS, device const float4 *nw [[buffer(4)]], constant GemvParams &p [[buffer(5)]],
                         GEMV_IDS) {
    gemv_q4_impl<kStore, true>(w, sb, x, nw, y, p, tg, sg, nsg, lane);
}

kernel void gemv_q4_swiglu_norm(GEMV_ARGS, device const float4 *nw [[buffer(4)]],
                                constant GemvParams &p [[buffer(5)]], GEMV_IDS) {
    gemv_q4_impl<kSwiglu, true>(w, sb, x, nw, y, p, tg, sg, nsg, lane);
}
