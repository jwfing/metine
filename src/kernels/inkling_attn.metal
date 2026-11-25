#include <metal_stdlib>
using namespace metal;

constant uint IHD = 128;
constant uint ICHUNK = 64;
constant uint IQPK = 3;
constant uint INSG = 4;

struct InkAttnParams {
    uint hq, hkv, pos, lo, cap, n_chunks, ext, d_rel, full, conv;
    uint off_q, off_k, off_v, off_gate, off_r, off_sink, off_kd, off_vd;
    float tau, qk_clip, rel_clip, eps, conv_scale, scale;
};

inline float tg_sum(float v, threadgroup float *red, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = red[0] + red[1] + red[2] + red[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

inline float conv_one(device const float *proj, uint off_x, uint off_dyn, device const float *w, device float *hist, uint ch, uint n, uint head,
                      constant InkAttnParams &p) {
    const uint kc = p.conv;
    const float x = proj[off_x + ch];
    float y = w[ch * kc + kc - 1] * x;
    for (uint k = 0; k + 1 < kc; k++) y += w[ch * kc + k] * hist[k * n + ch];
    if (p.full) {
        device const float *d = proj + off_dyn + head * kc;
        y += d[0] * x;
        for (uint lag = 1; lag < kc; lag++) y += d[lag] * hist[(kc - 1 - lag) * n + ch];
    }
    for (uint k = 0; k + 2 < kc; k++) hist[k * n + ch] = hist[(k + 1) * n + ch];
    hist[(kc - 2) * n + ch] = x;
    return (y + x) * p.conv_scale;
}

kernel void ink_attn_prep(device const float *proj [[buffer(0)]], device const float *q_scale [[buffer(1)]], device const float *rel_scale [[buffer(2)]],
                          device const float *k_conv [[buffer(3)]], device const float *v_conv [[buffer(4)]], device float *hist_k [[buffer(5)]],
                          device float *hist_v [[buffer(6)]], device float *q [[buffer(7)]], device float *r [[buffer(8)]], device half *kcache [[buffer(9)]],
                          device half *vcache [[buffer(10)]], constant InkAttnParams &p [[buffer(11)]], uint g [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[INSG];
    if (g < p.hq) {
        const uint i = g * IHD + t;
        float v = proj[p.off_q + i] * q_scale[i];
        const float n = sqrt(tg_sum(v * v, red, sg, lane));
        q[i] = v * min(1.0f, p.qk_clip / (n + 1e-6f)) * (p.full ? p.tau : 1.0f);
        if (sg == 0) {
            const uint j = g * p.d_rel + lane;
            const float rv = lane < p.d_rel ? proj[p.off_r + j] * rel_scale[j] : 0.0f, rn = sqrt(simd_sum(rv * rv));
            if (lane < p.d_rel) r[j] = rv * min(1.0f, p.rel_clip / (rn + 1e-6f)) * (p.full ? p.tau : 1.0f);
        }
        return;
    }
    const uint h = g - p.hq, ch = h * IHD + t, n = p.hkv * IHD;
    const ulong dst = ((ulong)h * p.cap + p.pos % p.cap) * IHD + t;
    const float k = conv_one(proj, p.off_k, p.off_kd, k_conv, hist_k, ch, n, h, p);
    const float v = conv_one(proj, p.off_v, p.off_vd, v_conv, hist_v, ch, n, h, p);
    const float kn = sqrt(tg_sum(k * k, red, sg, lane)), vs = tg_sum(v * v, red, sg, lane);
    kcache[dst] = half(k * min(1.0f, p.qk_clip / (kn + 1e-6f)));
    vcache[dst] = half(v * rsqrt(vs / IHD + p.eps));
}

kernel void ink_attn_partial(device const float *q [[buffer(0)]], device const float *r [[buffer(1)]], device const float *rel [[buffer(2)]],
                             device const half *kcache [[buffer(3)]], device const half *vcache [[buffer(4)]], device float *part [[buffer(5)]],
                             constant InkAttnParams &p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[INSG][IQPK], sl[INSG][IQPK];
    threadgroup float so[INSG][IQPK][IHD];
    const uint kvh = tg.x, chunk = tg.y, t0 = p.lo + chunk * ICHUNK, t1 = min(p.pos + 1, t0 + ICHUNK);
    float4 qv[IQPK];
    float rv[IQPK];
    for (uint j = 0; j < IQPK; j++) {
        qv[j] = ((device const float4 *)(q + (kvh * IQPK + j) * IHD))[lane] * p.scale;
        rv[j] = lane < p.d_rel ? r[(kvh * IQPK + j) * p.d_rel + lane] : 0.0f;
    }
    float m[IQPK], l[IQPK];
    float4 o[IQPK];
    for (uint j = 0; j < IQPK; j++) m[j] = -INFINITY, l[j] = 0, o[j] = 0;
    for (uint t = t0 + sg; t < t1; t += INSG) {
        const ulong base = ((ulong)kvh * p.cap + t % p.cap) * IHD + lane * 4;
        const float4 kf = float4(*(device const half4 *)(kcache + base)), vf = float4(*(device const half4 *)(vcache + base));
        const uint dist = p.pos - t;
        const float rel_v = dist < p.ext && lane < p.d_rel ? rel[lane * p.ext + dist] : 0.0f;
        for (uint j = 0; j < IQPK; j++) {
            const float s = simd_sum(dot(qv[j], kf) + rv[j] * rel_v);
            const float mn = max(m[j], s), corr = exp(m[j] - mn), w = exp(s - mn);
            l[j] = l[j] * corr + w;
            o[j] = o[j] * corr + w * vf;
            m[j] = mn;
        }
    }
    for (uint j = 0; j < IQPK; j++) {
        if (lane == 0) sm[sg][j] = m[j], sl[sg][j] = l[j];
        for (uint d = 0; d < 4; d++) so[sg][j][lane * 4 + d] = o[j][d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = sg; j < IQPK; j += INSG) {
        float mm = -INFINITY;
        for (uint s = 0; s < INSG; s++) mm = max(mm, sm[s][j]);
        float ll = 0;
        float4 acc = 0;
        for (uint s = 0; s < INSG; s++) {
            const float c = sm[s][j] == -INFINITY ? 0.0f : exp(sm[s][j] - mm);
            ll += sl[s][j] * c;
            for (uint d = 0; d < 4; d++) acc[d] += so[s][j][lane * 4 + d] * c;
        }
        device float *dst = part + ((ulong)(kvh * IQPK + j) * p.n_chunks + chunk) * (IHD + 4);
        if (lane == 0) dst[0] = mm, dst[1] = ll;
        ((device float4 *)(dst + 4))[lane] = acc;
    }
}

kernel void ink_attn_combine(device const float *part [[buffer(0)]], device const float *proj [[buffer(1)]], device float *out [[buffer(2)]],
                             constant InkAttnParams &p [[buffer(3)]], uint h [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[INSG], sl[INSG];
    threadgroup float4 so[INSG][32];
    const uint used = (p.pos - p.lo + ICHUNK) / ICHUNK;
    device const float *src = part + (ulong)h * p.n_chunks * (IHD + 4);
    const float sink = proj[p.off_sink + h];
    float mm = sink;
    for (uint c = sg; c < used; c += INSG) mm = max(mm, src[c * (IHD + 4)]);
    if (lane == 0) red[sg] = mm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mm = max(max(red[0], red[1]), max(red[2], red[3]));
    float ll = sg == 0 ? exp(sink - mm) : 0.0f;
    float4 acc = 0;
    for (uint c = sg; c < used; c += INSG) {
        const float w = exp(src[c * (IHD + 4)] - mm);
        ll += src[c * (IHD + 4) + 1] * w;
        acc += ((device const float4 *)(src + c * (IHD + 4) + 4))[lane] * w;
    }
    if (lane == 0) sl[sg] = ll;
    so[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    const float4 o = (so[0][lane] + so[1][lane] + so[2][lane] + so[3][lane]) / (sl[0] + sl[1] + sl[2] + sl[3]);
    const float4 g = ((device const float4 *)(proj + p.off_gate + h * IHD))[lane];
    ((device float4 *)(out + h * IHD))[lane] = o / (1.0f + exp(-g));
}
