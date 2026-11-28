#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct GemmParams {
    int m, n, k, add;
};

struct QuantParams {
    uint m, k;
    float eps;
    uint norm, stride, swiglu, perm;
};

// Small row counts: int4 weights read straight from device memory, x in natural order.
template <int TM, int TN, int SG>
inline void gemm_q4_direct(device int8_t *a, device const float2 *as, device uchar *w, device const bfloat2 *sb, device float *c,
                         constant GemmParams &p, uint2 tg, uint t, threadgroup float2 *wsc, threadgroup float2 *xsc) {
    using ext = dextents<int32_t, 2>;
    const int groups = p.k / 64;
    tensor<device int8_t, ext, tensor_inline> A(a, ext(p.k, p.m), array<int, 2>{1, p.k});
    tensor<device int4b_format, ext, tensor_inline> B(w, ext(p.k, p.n), array<int, 2>{1, p.k});
    tensor<device float, ext, tensor_inline> C(c, ext(p.n, p.m), array<int, 2>{1, p.n});
    constexpr auto desc = matmul2d_descriptor(TM, TN, 64, false, true);
    matmul2d<desc, execution_simdgroups<SG>> op;
    const int m0 = tg.y * TM, n0 = tg.x * TN;
    auto mA = A.slice(0, m0);
    auto mB = B.slice(0, n0);
    auto mC = C.slice(n0, m0);
    auto part = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    constexpr int CAP = TM * TN / (SG * 32);
    ushort ni[CAP], mi[CAP];
#pragma unroll
    for (int i = 0; i < CAP; ++i) {
        auto idx = acc.get_multidimensional_index(i);
        ni[i] = ushort(idx[0]);
        mi[i] = ushort(idx[1]);
        if (acc.is_valid_element(i)) acc[i] = 0;
    }
    constexpr int GB = 8;
    for (int g0 = 0; g0 < groups; g0 += GB) {
        const int gn = min(GB, groups - g0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = t; i < uint(gn * (TN + TM)); i += SG * 32) {
            const int slot = int(i) / (TN + TM), j = int(i) % (TN + TM), g = g0 + slot;
            if (j < TN) {
                const float2 s = float2(sb[min(n0 + j, p.n - 1) * groups + g]);
                wsc[slot * TN + j] = float2(s.x, 8.0f * s.x + s.y);
            } else {
                xsc[slot * TM + j - TN] = as[min(m0 + j - TN, p.m - 1) * groups + g];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s2 = 0; s2 < gn; s2++) {
            auto gA = A.slice((g0 + s2) * 64, m0);
            auto gB = B.slice((g0 + s2) * 64, n0);
            op.run(gA, gB, part);
            threadgroup const float2 *ws = wsc + s2 * TN, *xs = xsc + s2 * TM;
#pragma unroll
            for (int i = 0; i < CAP; ++i) {
                const float2 w2 = ws[ni[i]], x2 = xs[mi[i]];
                acc[i] = fma(float(part[i]), w2.x * x2.x, fma(w2.y, x2.y, acc[i]));
            }
        }
    }
    if (p.add) {
        auto old = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        old.load(mC);
#pragma unroll
        for (int i = 0; i < CAP; ++i)
            if (acc.is_valid_element(i)) acc[i] += old[i];
    }
    acc.store(mC);
}

// MLX-style int8 GEMM: W unpacked to int8 in threadgroup memory (per 32 values: even nibbles, then odd), x in registers.
kernel void gemm_q4(device int8_t *a [[buffer(0)]], device const float2 *as [[buffer(1)]], device const uint *w [[buffer(2)]],
                    device const bfloat2 *sb [[buffer(3)]], device float *c [[buffer(4)]], constant GemmParams &p [[buffer(5)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    using ext = dextents<int32_t, 2>;
    constexpr int TM = 64, TN = 64, LD = 80, PW = 4, CAP = 16 * TN / 32;
    threadgroup int8_t ws[2 * TN * LD] __attribute__((aligned(16)));
    threadgroup float2 wsc[2 * TN], xsc[2 * TM];
    const int groups = p.k / 64, words = p.k / 8, m0 = int(tg.y) * TM, n0 = int(tg.x) * TN, ms = m0 + 16 * int(sg);
    const int lr = int(t) / 2, lw = int(t) % 2 * 4;
    device const uint *wr = w + (ulong)min(n0 + lr, p.n - 1) * words + lw;
    const int qid = int(lane) >> 2, fm = (qid & 4) | ((int(lane) >> 1) & 3), fn = ((qid & 2) | (int(lane) & 1)) * 4;
    device const uint2 *x0 = (device const uint2 *)(a + (ulong)min(ms + fm, p.m - 1) * p.k + 2 * fn);
    device const uint2 *x1 = (device const uint2 *)(a + (ulong)min(ms + fm + 8, p.m - 1) * p.k + 2 * fn);
    tensor<device float, ext, tensor_inline> C(c, ext(p.n, p.m), array<int, 2>{1, p.n});
    using bt = tensor<threadgroup int8_t, extents<int, 32, TN>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(16, TN, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    using ct = metal::remove_addrspace_t<decltype(ca)>;
    auto part = op.template get_destination_cooperative_tensor<ct, bt, int32_t>();
    auto acc = op.template get_destination_cooperative_tensor<ct, bt, float>();
    auto mC = C.slice(n0, ms);
    ushort ni[CAP], mi[CAP];
#pragma unroll
    for (int i = 0; i < CAP; ++i) {
        auto idx = acc.get_multidimensional_index(i);
        ni[i] = ushort(idx[0]);
        mi[i] = ushort(idx[1]);
        acc[i] = 0;
        part[i] = 0;
    }
    uint raw[PW];
    float2 sc;
    uint2 xa[2], xb[2];
    for (int g = 0; g <= groups; g++) {
        const int buf = g & 1;
        if (g < groups) {
            for (int i = 0; i < PW; i++) raw[i] = wr[g * 8 + i];
            if (int(t) < TN) {
                const float2 s = float2(sb[min(n0 + int(t), p.n - 1) * groups + g]);
                sc = float2(s.x, 8.0f * s.x + s.y);
            } else {
                sc = as[min(m0 + int(t) - TN, p.m - 1) * groups + g];
            }
        }
        if (g > 0 && ms < p.m) {
            threadgroup int8_t *wb = ws + (buf ^ 1) * TN * LD;
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const char4 l0 = as_type<char4>(xa[h].x), h0 = as_type<char4>(xa[h].y), l1 = as_type<char4>(xb[h].x), h1 = as_type<char4>(xb[h].y);
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    ca[e] = l0[e];
                    ca[4 + e] = l1[e];
                    ca[8 + e] = h0[e];
                    ca[12 + e] = h1[e];
                }
                bt B(wb + 32 * h, extents<int, 32, TN>(), array<int, 2>{1, LD});
                op.run(ca, B, part);
            }
            threadgroup const float2 *wv = wsc + (buf ^ 1) * TN, *xv = xsc + (buf ^ 1) * TM + 16 * sg;
#pragma unroll
            for (int i = 0; i < CAP; ++i) {
                const float2 w2 = wv[ni[i]], x2 = xv[mi[i]];
                acc[i] = fma(float(part[i]), w2.x * x2.x, fma(w2.y, x2.y, acc[i]));
                part[i] = 0;
            }
        }
        if (g < groups) {
            for (int h = 0; h < 2; h++) xa[h] = x0[g * 8 + 4 * h], xb[h] = x1[g * 8 + 4 * h];
            threadgroup int8_t *dst = ws + buf * TN * LD + lr * LD + lw * 8;
            uint q[8];
            for (int j = 0; j < 4; j++) {
                q[2 * j] = (((raw[j] & 0x0f0f0f0fu) ^ 0x08080808u) + 0x78787878u) ^ 0x80808080u;
                q[2 * j + 1] = ((((raw[j] >> 4) & 0x0f0f0f0fu) ^ 0x08080808u) + 0x78787878u) ^ 0x80808080u;
            }
            *(threadgroup uint4 *)dst = uint4(q[0], q[2], q[4], q[6]);
            *(threadgroup uint4 *)(dst + 16) = uint4(q[1], q[3], q[5], q[7]);
            if (int(t) < TN) wsc[buf * TN + int(t)] = sc;
            else xsc[buf * TM + int(t) - TN] = sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ms >= p.m) return;
    if (p.add) {
        auto old = op.template get_destination_cooperative_tensor<ct, bt, float>();
        old.load(mC);
#pragma unroll
        for (int i = 0; i < CAP; ++i)
            if (acc.is_valid_element(i)) acc[i] += old[i];
    }
    acc.store(mC);
}


kernel void gemm_q4_16(device int8_t *a [[buffer(0)]], device const float2 *as [[buffer(1)]], device uchar *w [[buffer(2)]],
                       device const bfloat2 *sb [[buffer(3)]], device float *c [[buffer(4)]], constant GemmParams &p [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float2 wsc[8 * 64], xsc[8 * 16];
    gemm_q4_direct<16, 64, 4>(a, as, w, sb, c, p, tg, t, wsc, xsc);
}

kernel void quant_act(device const float *x [[buffer(0)]], device const float *nw [[buffer(1)]], device int8_t *q [[buffer(2)]],
                      device float2 *as [[buffer(3)]], constant QuantParams &p [[buffer(4)]],
                      uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[32];
    device const float *xr = x + (ulong)row * p.stride;
    float scale = 1.0f;
    if (p.norm) {
        float ss = 0;
        for (uint i = t; i < p.k; i += nt) ss += xr[i] * xr[i];
        ss = simd_sum(ss);
        if (lane == 0) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0;
        for (uint i = 0; i < nt / 32; i++) tot += red[i];
        scale = rsqrt(tot / float(p.k) + p.eps);
    }
    const uint groups = p.k / 64;
    for (uint g = sg; g < groups; g += nt / 32) {
        uint i0 = g * 64 + lane * 2;
        float v0 = xr[i0] * scale, v1 = xr[i0 + 1] * scale;
        if (p.swiglu) {
            v0 = v0 / (1.0f + exp(-v0)) * xr[p.k + i0];
            v1 = v1 / (1.0f + exp(-v1)) * xr[p.k + i0 + 1];
        }
        if (p.norm) {
            v0 *= nw[i0];
            v1 *= nw[i0 + 1];
        }
        float amax = simd_max(max(fabs(v0), fabs(v1)));
        float s = amax > 0 ? amax / 127.0f : 1.0f, q0 = rint(v0 / s), q1 = rint(v1 / s);
        const ulong o = (ulong)row * p.k + (p.perm ? (i0 & ~7u) + (i0 & 7u) / 2 : i0);
        q[o] = int8_t(q0);
        q[o + (p.perm ? 4 : 1)] = int8_t(q1);
        float sum = simd_sum(q0 + q1) * s;
        if (lane == 0) as[(ulong)row * groups + g] = float2(s, sum);
    }
}
