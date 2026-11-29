#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint HD = 256;
constant uint CHUNK = 256;
constant uint QPK = 6;
constant uint NSG = 4;

struct AttnParams {
    uint hq, hkv, rope_dims, pos, max_ctx, n_chunks;
    float eps, theta, scale;
    uint stride, rows, group;
};

kernel void attn_prep(device const float *in [[buffer(0)]], device const float *q_norm [[buffer(1)]],
                      device const float *k_norm [[buffer(2)]], device float *q_out [[buffer(3)]],
                      device half *kcache [[buffer(4)]], device half *vcache [[buffer(5)]],
                      constant AttnParams &p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    threadgroup float row[HD];
    const uint h = tg.x, pos = p.pos + tg.y;
    in += (ulong)tg.y * p.stride;
    bool is_q = h < p.hq;
    uint kvh = h - p.hq;
    float x = is_q ? in[h * 2 * HD + t] : in[p.hq * 2 * HD + kvh * HD + t];
    float ss = simd_sum(x * x);
    if (t % 32 == 0) scratch[t / 32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint i = 0; i < HD / 32; i++) total += scratch[i];
    x = x * rsqrt(total / float(HD) + p.eps) * (is_q ? q_norm[t] : k_norm[t]);
    row[t] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_r = p.rope_dims / 2;
    if (t < p.rope_dims) {
        uint i = t % half_r;
        float ang = float(pos) * pow(p.theta, -float(2 * i) / float(p.rope_dims));
        float cs = cos(ang), sn = sin(ang);
        x = t < half_r ? row[t] * cs - row[t + half_r] * sn : row[t - half_r] * sn + row[t] * cs;
    }
    if (is_q) {
        q_out[(p.group ? ((ulong)(h / QPK) * p.group + tg.y) * QPK + h % QPK : (ulong)tg.y * p.hq + h) * HD + t] = x;
    } else {
        ulong base = ((ulong)kvh * p.max_ctx + pos) * HD + t;
        kcache[base] = half(x);
        vcache[base] = half(in[p.hq * 2 * HD + p.hkv * HD + kvh * HD + t]);
    }
}

kernel void attn_partial(device const float *q [[buffer(0)]], device const half *kcache [[buffer(1)]],
                         device const half *vcache [[buffer(2)]], device float *part [[buffer(3)]],
                         constant AttnParams &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[NSG][QPK], sl[NSG][QPK];
    threadgroup float so[NSG][QPK][HD];
    const uint kvh = tg.x, chunk = tg.y, T = p.pos + 1;
    const uint t0 = chunk * CHUNK, t1 = min(T, t0 + CHUNK);
    float qv[QPK][8];
    for (uint j = 0; j < QPK; j++)
        for (uint d = 0; d < 8; d++) qv[j][d] = q[(kvh * QPK + j) * HD + lane * 8 + d] * p.scale;
    float m[QPK], l[QPK], o[QPK][8];
    for (uint j = 0; j < QPK; j++) {
        m[j] = -INFINITY;
        l[j] = 0;
        for (uint d = 0; d < 8; d++) o[j][d] = 0;
    }
    for (uint t = t0 + sg; t < t1; t += NSG) {
        ulong base = ((ulong)kvh * p.max_ctx + t) * HD + lane * 8;
        half4 k0 = *(device const half4 *)(kcache + base), k1 = *(device const half4 *)(kcache + base + 4);
        half4 v0 = *(device const half4 *)(vcache + base), v1 = *(device const half4 *)(vcache + base + 4);
        float kf[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        float vf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        for (uint j = 0; j < QPK; j++) {
            float s = 0;
            for (uint d = 0; d < 8; d++) s += qv[j][d] * kf[d];
            s = simd_sum(s);
            float mn = max(m[j], s), corr = exp(m[j] - mn), w = exp(s - mn);
            l[j] = l[j] * corr + w;
            for (uint d = 0; d < 8; d++) o[j][d] = o[j][d] * corr + w * vf[d];
            m[j] = mn;
        }
    }
    for (uint j = 0; j < QPK; j++) {
        if (lane == 0) {
            sm[sg][j] = m[j];
            sl[sg][j] = l[j];
        }
        for (uint d = 0; d < 8; d++) so[sg][j][lane * 8 + d] = o[j][d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = sg; j < QPK; j += NSG) {
        float mm = -INFINITY;
        for (uint s = 0; s < NSG; s++) mm = max(mm, sm[s][j]);
        float ll = 0, acc[8] = {0};
        for (uint s = 0; s < NSG; s++) {
            float c = exp(sm[s][j] - mm);
            ll += sl[s][j] * c;
            for (uint d = 0; d < 8; d++) acc[d] += so[s][j][lane * 8 + d] * c;
        }
        device float *dst = part + ((ulong)(kvh * QPK + j) * p.n_chunks + chunk) * (HD + 2);
        if (lane == 0) {
            dst[0] = mm;
            dst[1] = ll;
        }
        for (uint d = 0; d < 8; d++) dst[2 + lane * 8 + d] = acc[d];
    }
}

// Split-K decode attention for a batch of tokens: the 6 q heads of a kv head times nb tokens form one matrix (q in grouped layout).
kernel void attn_partial_mm(device const float *q [[buffer(0)]], device const half *kcache [[buffer(1)]],
                            device const half *vcache [[buffer(2)]], device float *part [[buffer(3)]],
                            constant AttnParams &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    using ext = dextents<int32_t, 2>;
    constexpr uint BQ = 64, BK = 64, TPR = 128 / BQ, CPT = BK / TPR, SS = BK + 1, PS = BK + 8;
    threadgroup float ss[BQ * SS], ms[BQ], ls[BQ], cs[BQ];
    threadgroup half ps[BQ * PS];
    const uint kvh = tg.x, chunk = tg.y, R = p.rows * QPK, t0 = chunk * CHUNK, tend = min(p.pos + p.rows, t0 + CHUNK);
    if (tid < BQ) ms[tid] = -1e30f, ls[tid] = 0.0f;
    tensor<device float, ext, tensor_inline> Q((device float *)q + (ulong)kvh * R * HD, ext(HD, int(R)), array<int, 2>{1, int(HD)});
    tensor<device half, ext, tensor_inline> K((device half *)kcache + (ulong)kvh * p.max_ctx * HD, ext(HD, int(p.max_ctx)), array<int, 2>{1, int(HD)});
    tensor<device half, ext, tensor_inline> V((device half *)vcache + (ulong)kvh * p.max_ctx * HD, ext(HD, int(p.max_ctx)), array<int, 2>{1, int(HD)});
    tensor<threadgroup half, ext, tensor_inline> P(ps, ext(int(BK), int(BQ)), array<int, 2>{1, int(PS)});
    constexpr auto d1 = matmul2d_descriptor(BQ, BK, HD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d2 = matmul2d_descriptor(BQ, HD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d1, execution_simdgroups<4>> op1;
    matmul2d<d2, execution_simdgroups<4>> op2;
    auto qa = Q.slice(0, 0);
    auto v0 = V.slice(0, 0);
    auto o = op2.template get_destination_cooperative_tensor<decltype(P), decltype(v0), float>();
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i)
        if (o.is_valid_element(i)) o[i] = 0;
    for (uint kb = t0; kb < tend; kb += BK) {
        auto kt = K.slice(0, kb);
        auto sc = op1.template get_destination_cooperative_tensor<decltype(qa), decltype(kt), float>();
        op1.run(qa, kt, sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint16_t i = 0; i < sc.get_capacity(); ++i) {
            if (!sc.is_valid_element(i)) continue;
            const auto idx = sc.get_multidimensional_index(i);
            const uint c = idx[0], row = idx[1];
            ss[row * SS + c] = row >= R || kb + c > p.pos + row / QPK ? -INFINITY : sc[i] * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint row = tid / TPR, c0 = tid % TPR * CPT;
            float v[CPT], mx = -INFINITY, sum = 0;
            for (uint j = 0; j < CPT; j++) v[j] = ss[row * SS + c0 + j], mx = max(mx, v[j]);
            for (uint s = 1; s < TPR; s *= 2) mx = max(mx, simd_shuffle_xor(mx, s));
            const float m = ms[row], mn = max(m, mx);
            for (uint j = 0; j < CPT; j++) v[j] = exp(v[j] - mn), sum += v[j];
            for (uint j = 0; j < CPT; j += 4) *(threadgroup half4 *)(ps + row * PS + c0 + j) = half4(v[j], v[j + 1], v[j + 2], v[j + 3]);
            for (uint s = 1; s < TPR; s *= 2) sum += simd_shuffle_xor(sum, s);
            if (c0 == 0) {
                const float c = exp(m - mn);
                cs[row] = c, ls[row] = ls[row] * c + sum, ms[row] = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint16_t i = 0; i < o.get_capacity(); ++i)
            if (o.is_valid_element(i)) o[i] *= cs[o.get_multidimensional_index(i)[1]];
        auto vt = V.slice(0, kb);
        op2.run(P, vt, o);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong bstride = (ulong)p.hq * p.n_chunks * (HD + 2);
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (!o.is_valid_element(i)) continue;
        const auto idx = o.get_multidimensional_index(i);
        const uint col = idx[0], row = idx[1];
        if (row >= R) continue;
        device float *dst = part + (row / QPK) * bstride + ((ulong)(kvh * QPK + row % QPK) * p.n_chunks + chunk) * (HD + 2);
        dst[2 + col] = o[i];
        if (col == 0) dst[0] = ms[row], dst[1] = ls[row];
    }
}

kernel void attn_combine(device const float *part [[buffer(0)]], device const float *in [[buffer(1)]],
                         device float *out [[buffer(2)]], constant AttnParams &p [[buffer(3)]],
                         uint h [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    uint used = (p.pos + CHUNK) / CHUNK;
    device const float *src = part + (ulong)h * p.n_chunks * (HD + 2);
    float mm = -INFINITY;
    for (uint c = 0; c < used; c++) mm = max(mm, src[c * (HD + 2)]);
    float ll = 0, acc = 0;
    for (uint c = 0; c < used; c++) {
        float w = exp(src[c * (HD + 2)] - mm);
        ll += src[c * (HD + 2) + 1] * w;
        acc += src[c * (HD + 2) + 2 + t] * w;
    }
    float gate = in[h * 2 * HD + HD + t];
    out[h * HD + t] = acc / ll / (1.0f + exp(-gate));
}

kernel void attn_prefill(device float *q [[buffer(0)]], device half *kcache [[buffer(1)]], device half *vcache [[buffer(2)]],
                         device const float *in [[buffer(3)]], device float *out [[buffer(4)]], constant AttnParams &p [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using ext = dextents<int32_t, 2>;
    constexpr uint BQ = 32, BK = 32, TPR = 128 / BQ, CPT = BK / TPR;
    threadgroup float ss[BQ * 33], ms[BQ], ls[BQ], cs[BQ];
    threadgroup half ps[BQ * 40];
    const uint h = tg.x, t0 = tg.y * BQ, kvh = h / (p.hq / p.hkv), n = min(BQ, p.rows - t0), pos_lo = p.pos + t0, pos_hi = pos_lo + n - 1;
    if (tid < BQ) ms[tid] = -1e30f, ls[tid] = 0.0f;
    tensor<device float, ext, tensor_inline> Q(q + h * HD, ext(HD, int(p.rows)), array<int, 2>{1, int(p.hq * HD)});
    tensor<device half, ext, tensor_inline> K(kcache + (ulong)kvh * p.max_ctx * HD, ext(HD, int(p.max_ctx)), array<int, 2>{1, int(HD)});
    tensor<device half, ext, tensor_inline> V(vcache + (ulong)kvh * p.max_ctx * HD, ext(HD, int(p.max_ctx)), array<int, 2>{1, int(HD)});
    tensor<threadgroup half, ext, tensor_inline> P(ps, ext(int(BK), int(BQ)), array<int, 2>{1, 40});
    constexpr auto d1 = matmul2d_descriptor(BQ, BK, HD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d2 = matmul2d_descriptor(BQ, HD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d1, execution_simdgroups<4>> op1;
    matmul2d<d2, execution_simdgroups<4>> op2;
    auto qa = Q.slice(0, t0);
    auto v0 = V.slice(0, 0);
    auto o = op2.template get_destination_cooperative_tensor<decltype(P), decltype(v0), float>();
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i)
        if (o.is_valid_element(i)) o[i] = 0;
    for (uint kb = 0; kb <= pos_hi; kb += BK) {
        auto kt = K.slice(0, kb);
        auto sc = op1.template get_destination_cooperative_tensor<decltype(qa), decltype(kt), float>();
        op1.run(qa, kt, sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint16_t i = 0; i < sc.get_capacity(); ++i) {
            if (!sc.is_valid_element(i)) continue;
            const auto idx = sc.get_multidimensional_index(i);
            const uint c = idx[0], row = idx[1];
            ss[row * 33 + c] = row >= n || kb + c > pos_lo + row ? -INFINITY : sc[i] * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint row = tid / TPR, c0 = tid % TPR * CPT;
            float v[CPT], mx = -INFINITY, sum = 0;
            for (uint j = 0; j < CPT; j++) v[j] = ss[row * 33 + c0 + j], mx = max(mx, v[j]);
            for (uint s = 1; s < TPR; s *= 2) mx = max(mx, simd_shuffle_xor(mx, s));
            const float m = ms[row], mn = max(m, mx);
            for (uint j = 0; j < CPT; j++) v[j] = exp(v[j] - mn), sum += v[j];
            for (uint j = 0; j < CPT; j += 4) *(threadgroup half4 *)(ps + row * 40 + c0 + j) = half4(v[j], v[j + 1], v[j + 2], v[j + 3]);
            for (uint s = 1; s < TPR; s *= 2) sum += simd_shuffle_xor(sum, s);
            if (c0 == 0) {
                const float c = exp(m - mn);
                cs[row] = c, ls[row] = ls[row] * c + sum, ms[row] = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint16_t i = 0; i < o.get_capacity(); ++i)
            if (o.is_valid_element(i)) o[i] *= cs[o.get_multidimensional_index(i)[1]];
        auto vt = V.slice(0, kb);
        op2.run(P, vt, o);
    }
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (!o.is_valid_element(i)) continue;
        const auto idx = o.get_multidimensional_index(i);
        const uint col = idx[0], row = idx[1];
        if (row >= n) continue;
        const float g = in[(ulong)(t0 + row) * p.stride + h * 2 * HD + HD + col];
        out[((ulong)(t0 + row) * p.hq + h) * HD + col] = o[i] / ls[row] / (1.0f + exp(-g));
    }
}
