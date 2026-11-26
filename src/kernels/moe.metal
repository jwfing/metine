#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "conv.h"

struct MoeParams {
    uint rows, k, top_k, expert_rows;
    float gate_cap, up_cap;
    uint mx, conv;
    float conv_scale;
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

inline float4 fp4x4(uint v) {
    const uint lo = (v & 0xfu) | (v & 0xf0u) << 12, hi = (v >> 8 & 0xfu) | (v >> 8 & 0xf0u) << 12;
    const uint a = (lo & 0x70007u) << 9 | (lo & 0x80008u) << 12, b = (hi & 0x70007u) << 9 | (hi & 0x80008u) << 12;
    return float4(float2(as_type<half2>(a)), float2(as_type<half2>(b)));
}

inline float4 fp8x4(uint v) {
    const uint lo = (v & 0xffu) | (v & 0xff00u) << 8, hi = (v >> 16 & 0xffu) | (v >> 16 & 0xff00u) << 8;
    const uint a = (lo & 0x7f007fu) << 7 | (lo & 0x800080u) << 8, b = (hi & 0x7f007fu) << 7 | (hi & 0x800080u) << 8;
    return float4(float2(as_type<half2>(a)), float2(as_type<half2>(b)));
}

inline float block_dot(device const uchar *w, device const uchar *s, uint blk, bool mx, thread const float4 *x) {
    float d = 0;
    if (mx) {
        const uint4 q = *(device const uint4 *)(w + blk * 16);
        for (uint i = 0; i < 4; i++) d += dot(fp8x4(q[i]), x[i]);
        return d * 256.0f * ldexp(1.0f, int(s[blk / 2]) - 127);
    }
    const uint2 q = *(device const uint2 *)(w + blk * 8);
    for (uint i = 0; i < 4; i++) d += dot(fp4x4((i < 2 ? q.x : q.y) >> (16 * (i % 2))), x[i]);
    return d * e4m3(s[blk]) * 16384.0f;
}

inline float lane_dot(device const uchar *w, device const uchar *s, ulong row, constant MoeParams &p, device const float *x, uint li) {
    const uint blocks = p.k / 16, wbytes = p.mx ? p.k : p.k / 2, sbytes = p.mx ? p.k / 32 : p.k / 16;
    device const uchar *wr = w + row * wbytes, *sr = s + row * sbytes;
    float acc = 0;
    for (uint b = li; b < blocks; b += 8) {
        float4 xv[4];
        for (uint i = 0; i < 4; i++) xv[i] = ((device const float4 *)(x + b * 16))[i];
        acc += block_dot(wr, sr, b, p.mx, xv);
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    return acc + simd_shuffle_xor(acc, 1);
}

inline void block_vals(device const uchar *w, device const uchar *s, uint blk, bool mx, thread float4 *v) {
    if (mx) {
        const uint4 q = *(device const uint4 *)(w + blk * 16);
        const float sc = 256.0f * ldexp(1.0f, int(s[blk / 2]) - 127);
        for (uint i = 0; i < 4; i++) v[i] = fp8x4(q[i]) * sc;
        return;
    }
    const uint2 q = *(device const uint2 *)(w + blk * 8);
    const float sc = e4m3(s[blk]) * 16384.0f;
    for (uint i = 0; i < 4; i++) v[i] = fp4x4((i < 2 ? q.x : q.y) >> (16 * (i % 2))) * sc;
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
    const float v = lane_dot(w, s, (ulong)e * p.expert_rows + 2 * j0 + lane / 8, p, x, lane % 8) * (p.mx ? 1.0f : factor[e]), u = simd_shuffle_down(v, 8);
    if (lane % 16 == 0) act[slot * p.rows + j0 + lane / 16] = softcap(v, p.gate_cap) / (1.0f + exp(-v)) * softcap(u, p.up_cap);
}

kernel void moe_down(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]], device const float *factor [[buffer(2)]],
                     device const uint *ids [[buffer(3)]], device const float *weights [[buffer(4)]], device const float *act [[buffer(5)]],
                     device float *y [[buffer(6)]], device const float *cw [[buffer(7)]], device float *hist [[buffer(8)]],
                     constant MoeParams &p [[buffer(9)]], uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg * nsg + sg) * 4;
    if (r0 >= p.rows) return;
    float acc = 0;
    for (uint slot = 0; slot < p.top_k; slot++) {
        const uint e = ids[slot];
        acc += weights[slot] * (p.mx ? 1.0f : factor[e]) * lane_dot(w, s, (ulong)e * p.expert_rows + r0 + lane / 8, p, act + slot * p.k, lane % 8);
    }
    if (lane % 8 != 0) return;
    const uint r = r0 + lane / 8;
    if (p.conv) y[r] += conv_apply(acc, cw, hist, r, p.rows, p.conv, nullptr, p.conv_scale);
    else y[r] = acc;
}

struct RouteParams {
    uint experts, k, top_k;
    float scale;
    uint norm;
    float eps;
};

inline void route_topk(thread float *s, device const float *bias, device uint *ids, device float *weights, constant RouteParams &p, uint lane) {
    float v[8];
    for (uint j = 0; j < 8; j++) v[j] = lane + 32 * j < p.experts ? s[j] + bias[lane + 32 * j] : -INFINITY;
    float wsum = 0, picked = 0;
    for (uint t = 0; t < p.top_k; t++) {
        float best = -INFINITY;
        uint bi = 0xffffffffu;
        for (uint j = 0; j < 8; j++)
            if (v[j] > best) best = v[j], bi = lane + 32 * j;
        const float m = simd_max(best);
        const uint sel = simd_min(best == m ? bi : 0xffffffffu);
        float sv = 0;
        for (uint j = 0; j < 8; j++)
            if (lane + 32 * j == sel) sv = s[j], v[j] = -INFINITY;
        sv = simd_sum(sv);
        wsum += sv;
        if (lane == t) picked = sv;
        if (lane == 0) ids[t] = sel;
    }
    if (lane < p.top_k) weights[lane] = picked / (wsum + 1e-20f) * p.scale;
}

kernel void moe_route(device const float *router [[buffer(0)]], device const float *bias [[buffer(1)]], device const float *x_all [[buffer(2)]],
                      device atomic_uint *scores_all [[buffer(3)]], device atomic_uint *counters [[buffer(4)]], device uint *ids_all [[buffer(5)]],
                      device float *weights_all [[buffer(6)]], device const float *nw [[buffer(7)]], device float *xn_all [[buffer(8)]],
                      constant RouteParams &p [[buffer(9)]], uint2 tg2 [[threadgroup_position_in_grid]], uint2 ntg2 [[threadgroups_per_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint tg = tg2.x, ntg = ntg2.x, tok = tg2.y;
    device const float *x = x_all + (ulong)tok * p.k;
    device float *xn = xn_all + (ulong)tok * p.k;
    device atomic_uint *scores = scores_all + tok * p.experts, *counter = counters + tok;
    device uint *ids = ids_all + tok * p.top_k;
    device float *weights = weights_all + tok * p.top_k;
    const uint e = tg * nsg + sg;
    if (e < p.experts) {
        device const float4 *w = (device const float4 *)(router + (ulong)e * p.k), *xv = (device const float4 *)x;
        float acc = 0, sq = 0;
        for (uint i = lane; i < p.k / 4; i += 32) {
            const float4 xi = xv[i];
            sq += dot(xi, xi);
            acc += dot(w[i], p.norm ? xi * ((device const float4 *)nw)[i] : xi);
        }
        const float inv = p.norm ? rsqrt(simd_sum(sq) / p.k + p.eps) : 1.0f;
        acc = simd_sum(acc) * inv;
        if (p.norm && tg == 0 && sg == 0)
            for (uint i = lane; i < p.k / 4; i += 32) ((device float4 *)xn)[i] = xv[i] * ((device const float4 *)nw)[i] * inv;
        if (lane == 0) atomic_store_explicit(scores + e, as_type<uint>(1.0f / (1.0f + exp(-acc))), memory_order_relaxed);
    }
    threadgroup bool last[1];
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        last[0] = atomic_fetch_add_explicit(counter, 1, memory_order_relaxed) == ntg - 1;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!last[0] || sg != 0) return;
    float s[8];
    for (uint j = 0; j < 8; j++) {
        const uint i = lane + 32 * j;
        s[j] = i < p.experts ? as_type<float>(atomic_load_explicit(scores + i, memory_order_relaxed)) : 0.0f;
    }
    route_topk(s, bias, ids, weights, p, lane);
    if (lane == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);
}

kernel void moe_topk_b(device const float *scores [[buffer(0)]], device const float *bias [[buffer(1)]], device uint *ids [[buffer(2)]],
                       device float *weights [[buffer(3)]], constant RouteParams &p [[buffer(4)]], uint tok [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    float s[8];
    for (uint j = 0; j < 8; j++) {
        const uint i = lane + 32 * j;
        s[j] = i < p.experts ? 1.0f / (1.0f + exp(-scores[tok * p.experts + i])) : 0.0f;
    }
    route_topk(s, bias, ids + tok * p.top_k, weights + tok * p.top_k, p, lane);
}

kernel void moe_gate_up_g(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]], device const float *factor [[buffer(2)]],
                          device const uint *offs [[buffer(3)]], device const uint *list [[buffer(4)]], device const float *xn [[buffer(5)]],
                          device float *act [[buffer(6)]], constant MoeParams &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint e = tg.y, begin = offs[e], end = offs[e + 1], j0 = (tg.x * nsg + sg) * 2, li = lane % 8;
    if (begin == end || j0 >= p.rows) return;
    const uint wbytes = p.mx ? p.k : p.k / 2, sbytes = p.mx ? p.k / 32 : p.k / 16;
    const ulong row = (ulong)e * p.expert_rows + 2 * j0 + lane / 8;
    device const uchar *wr = w + row * wbytes, *sr = s + row * sbytes;
    const float f = p.mx ? 1.0f : factor[e];
    for (uint e0 = begin; e0 < end; e0 += 8) {
        const uint n = min(8u, end - e0);
        float acc[8];
        for (uint j = 0; j < 8; j++) acc[j] = 0;
        for (uint b = li; b < p.k / 16; b += 8) {
            float4 v[4];
            block_vals(wr, sr, b, p.mx, v);
            for (uint j = 0; j < n; j++) {
                device const float4 *xb = (device const float4 *)(xn + (ulong)(list[e0 + j] / p.top_k) * p.k + b * 16);
                acc[j] += dot(v[0], xb[0]) + dot(v[1], xb[1]) + dot(v[2], xb[2]) + dot(v[3], xb[3]);
            }
        }
        for (uint j = 0; j < 8; j++) {
            float a = acc[j];
            a += simd_shuffle_xor(a, 4);
            a += simd_shuffle_xor(a, 2);
            a += simd_shuffle_xor(a, 1);
            const float g = a * f, u = simd_shuffle_down(g, 8);
            if (j < n && lane % 16 == 0) act[(ulong)list[e0 + j] * p.rows + j0 + lane / 16] = softcap(g, p.gate_cap) / (1.0f + exp(-g)) * softcap(u, p.up_cap);
        }
    }
}

kernel void moe_down_g(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]], device const float *factor [[buffer(2)]],
                       device const uint *offs [[buffer(3)]], device const uint *list [[buffer(4)]], device const float *act [[buffer(5)]],
                       device float *part [[buffer(6)]], constant MoeParams &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint e = tg.y, begin = offs[e], end = offs[e + 1], r0 = (tg.x * nsg + sg) * 4, li = lane % 8;
    if (begin == end || r0 >= p.rows) return;
    const uint wbytes = p.mx ? p.k : p.k / 2, sbytes = p.mx ? p.k / 32 : p.k / 16, r = r0 + lane / 8;
    const ulong row = (ulong)e * p.expert_rows + r;
    device const uchar *wr = w + row * wbytes, *sr = s + row * sbytes;
    const float f = p.mx ? 1.0f : factor[e];
    for (uint e0 = begin; e0 < end; e0 += 8) {
        const uint n = min(8u, end - e0);
        float acc[8];
        for (uint j = 0; j < 8; j++) acc[j] = 0;
        for (uint b = li; b < p.k / 16; b += 8) {
            float4 v[4];
            block_vals(wr, sr, b, p.mx, v);
            for (uint j = 0; j < n; j++) {
                device const float4 *xb = (device const float4 *)(act + (ulong)list[e0 + j] * p.k + b * 16);
                acc[j] += dot(v[0], xb[0]) + dot(v[1], xb[1]) + dot(v[2], xb[2]) + dot(v[3], xb[3]);
            }
        }
        for (uint j = 0; j < 8; j++) {
            float a = acc[j];
            a += simd_shuffle_xor(a, 4);
            a += simd_shuffle_xor(a, 2);
            a += simd_shuffle_xor(a, 1);
            if (j < n && li == 0) part[(ulong)list[e0 + j] * p.rows + r] = a * f;
        }
    }
}
kernel void moe_gather_half(device const float *x [[buffer(0)]], device const uint *list [[buffer(1)]], device half *xg [[buffer(2)]],
                            constant uint3 &p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint q = gid.x, i = gid.y, k4 = p.y / 4;
    if (q >= k4 || i >= p.x) return;
    ((device half4 *)(xg + (ulong)i * p.y))[q] = half4(((device const float4 *)(x + (ulong)(list[i] / p.z) * p.y))[q]);
}

template <bool GATE, int M>
inline void moe_mm(device const uchar *w, device const uchar *s, device const float *factor, device const uint *list, uint e, uint e0, uint n,
                   device half *xg, device half *ag, device float *part, constant MoeParams &p, uint row0, uint t, threadgroup half *ws) {
    using ext = dextents<int32_t, 2>;
    constexpr int TR = GATE ? 32 : 64;
    const uint wbytes = p.mx ? p.k : p.k / 2, sbytes = p.mx ? p.k / 32 : p.k / 16;
    const float f = p.mx ? 1.0f : factor[e];
    tensor<device half, ext, tensor_inline> A(GATE ? xg : ag, ext(p.k, int(e0 + M)), array<int, 2>{1, int(p.k)});
    tensor<threadgroup half, ext, tensor_inline> W0(ws, ext(64, TR), array<int, 2>{1, 64});
    tensor<threadgroup half, ext, tensor_inline> W1(ws + 32 * 64, ext(64, TR), array<int, 2>{1, 64});
    constexpr auto desc = matmul2d_descriptor(M, TR, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a0 = A.slice(0, e0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(W0), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(a0), decltype(W0), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0, acc_u[i] = 0;
    for (uint k0 = 0; k0 < p.k; k0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = t; i < 64 * 4; i += 128) {
            const uint r = i / 4, b = i % 4;
            const ulong wrow = (ulong)e * p.expert_rows + (GATE ? 2 * (row0 + r % 32) + r / 32 : row0 + r);
            float4 v[4];
            block_vals(w + wrow * wbytes, s + wrow * sbytes, k0 / 16 + b, p.mx, v);
            threadgroup half4 *dst = (threadgroup half4 *)(ws + r * 64 + b * 16);
            for (uint j = 0; j < 4; j++) dst[j] = half4(v[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ak = A.slice(k0, e0);
        op.run(ak, W0, acc);
        if (GATE) op.run(ak, W1, acc_u);
    }
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = idx[0], tok = idx[1];
        if (tok >= n) continue;
        if (GATE) {
            const float g = acc[i] * f, u = acc_u[i] * f;
            ag[(ulong)(e0 + tok) * p.rows + row0 + r] = half(softcap(g, p.gate_cap) / (1.0f + exp(-g)) * softcap(u, p.up_cap));
        } else {
            part[(ulong)list[e0 + tok] * p.rows + row0 + r] = acc[i] * f;
        }
    }
}

template <bool GATE>
inline void moe_mm_chunk(device const uchar *w, device const uchar *s, device const float *factor, device const uint *offs, device const uint *list,
                         device const uint *chunks, device half *xg, device half *ag, device float *part, constant MoeParams &p, uint2 tg, uint t,
                         threadgroup half *ws) {
    if (tg.y >= chunks[0]) return;
    const uint e = chunks[1 + 2 * tg.y], e0 = chunks[2 + 2 * tg.y], n = min(64u, offs[e + 1] - e0), row0 = tg.x * (GATE ? 32 : 64);
    if (n <= 16) moe_mm<GATE, 16>(w, s, factor, list, e, e0, n, xg, ag, part, p, row0, t, ws);
    else if (n <= 32) moe_mm<GATE, 32>(w, s, factor, list, e, e0, n, xg, ag, part, p, row0, t, ws);
    else moe_mm<GATE, 64>(w, s, factor, list, e, e0, n, xg, ag, part, p, row0, t, ws);
}

kernel void moe_gate_up_mm(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]], device const float *factor [[buffer(2)]],
                           device const uint *offs [[buffer(3)]], device const uint *list [[buffer(4)]], device half *xg [[buffer(5)]],
                           device half *ag [[buffer(6)]], device const uint *chunks [[buffer(7)]], constant MoeParams &p [[buffer(8)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup half ws[64 * 64];
    moe_mm_chunk<true>(w, s, factor, offs, list, chunks, xg, ag, nullptr, p, tg, t, ws);
}

kernel void moe_down_mm(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]], device const float *factor [[buffer(2)]],
                        device const uint *offs [[buffer(3)]], device const uint *list [[buffer(4)]], device half *ag [[buffer(5)]],
                        device float *part [[buffer(6)]], device const uint *chunks [[buffer(7)]], constant MoeParams &p [[buffer(8)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup half ws[64 * 64];
    moe_mm_chunk<false>(w, s, factor, offs, list, chunks, nullptr, ag, part, p, tg, t, ws);
}
