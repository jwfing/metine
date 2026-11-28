#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct VerifyParams {
    int m, n, k, add;
};

struct RmsRowsParams {
    uint k;
    float eps;
    uint norm;
};

kernel void half_rows(device const float *x [[buffer(0)]], device const float *nw [[buffer(1)]], device half *y [[buffer(2)]],
                     constant RmsRowsParams &p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                     uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[32];
    device const float *xr = x + (ulong)row * p.k;
    if (!p.norm) {
        for (uint i = t; i < p.k; i += nt) y[(ulong)row * p.k + (i & ~7u) + (i & 3u) * 2 + (i >> 2 & 1u)] = half(clamp(xr[i], -65504.0f, 65504.0f));
        return;
    }
    float ss = 0;
    for (uint i = t; i < p.k; i += nt) ss += xr[i] * xr[i];
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint i = 0; i < nt / 32; i++) tot += red[i];
    const float s = rsqrt(tot / float(p.k) + p.eps);
    for (uint i = t; i < p.k; i += nt) y[(ulong)row * p.k + (i & ~7u) + (i & 3u) * 2 + (i >> 2 & 1u)] = half(clamp(xr[i] * s * nw[i], -65504.0f, 65504.0f));
}

kernel void swiglu_rows(device const float *gu [[buffer(0)]], device float *y [[buffer(1)]], constant uint &n [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= n) return;
    device const float *r = gu + (ulong)gid.y * 2 * n;
    const float g = r[gid.x];
    y[(ulong)gid.y * n + gid.x] = g / (1.0f + exp(-g)) * r[n + gid.x];
}

// x is stored per 8 values as 0,4,1,5,2,6,3,7 to match the half2 nibble decode. Up to 16 rows of half x times MLX 4-bit weights decoded to half in threadgroup memory; one matmul2d accumulation over all of K.
kernel void verify_h4(device half *x [[buffer(0)]], device const uint *w [[buffer(1)]], device const bfloat2 *sb [[buffer(2)]],
                      device float *y [[buffer(3)]], constant VerifyParams &p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]]) {
    using ext = dextents<int32_t, 2>;
    constexpr int TN = 32, BK = 64, LD = BK + 8;
    threadgroup half ws[2 * TN * LD] __attribute__((aligned(16)));
    const int n0 = int(tg) * TN, words = p.k / 8, groups = p.k / 64, r = int(t) / 4, c = int(t) % 4;
    const int row = min(n0 + r, p.n - 1);
    device const uint2 *wr = (device const uint2 *)(w + (ulong)row * words) + c;
    device const bfloat2 *sr = sb + (ulong)row * groups;
    tensor<device half, ext, tensor_inline> A(x, ext(p.k, p.m), array<int, 2>{1, p.k});
    tensor<device float, ext, tensor_inline> C(y, ext(p.n, p.m), array<int, 2>{1, p.n});
    using bt = tensor<threadgroup half, extents<int, BK, TN>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(16, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, 0);
    auto mC = C.slice(n0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), bt, float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
    const int blocks = p.k / BK;
    uint2 raw = wr[0];
    float2 s = float2(sr[0]);
    for (int b = 0; b < blocks; b++) {
        threadgroup half *dst = ws + (b & 1) * TN * LD + r * LD + c * 16;
        const half2 sc = half2(half(s.x)), bi = half2(half(s.y));
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const uint v = raw[j] ^ 0x88888888u;
#pragma unroll
            for (int e = 0; e < 4; e++)
                ((threadgroup half2 *)(dst + 8 * j))[e] = fma(as_type<half2>(((v >> (4 * e)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
        }
        if (b + 1 < blocks) {
            raw = wr[4 * (b + 1)];
            s = float2(sr[b + 1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bt B(ws + (b & 1) * TN * LD, extents<int, BK, TN>(), array<int, 2>{1, LD});
        auto gA = A.slice(b * BK, 0);
        op.run(gA, B, acc);
    }
    if (p.add) {
        auto old = op.template get_destination_cooperative_tensor<decltype(mA), bt, float>();
        old.load(mC);
#pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] += old[i];
    }
    acc.store(mC);
}
