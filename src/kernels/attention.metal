#include <metal_stdlib>
using namespace metal;

constant uint HD = 256;
constant uint CHUNK = 256;
constant uint QPK = 6;
constant uint NSG = 4;

struct AttnParams {
    uint hq, hkv, rope_dims, pos, max_ctx, n_chunks;
    float eps, theta, scale;
    uint stride, rows;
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
    q_out += (ulong)tg.y * p.hq * HD;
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
        q_out[h * HD + t] = x;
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

constant uint PQ = 4;

kernel void attn_prefill(device const float *q [[buffer(0)]], device const half *kcache [[buffer(1)]],
                         device const half *vcache [[buffer(2)]], device const float *in [[buffer(3)]],
                         device float *out [[buffer(4)]], constant AttnParams &p [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, kvh = h / (p.hq / p.hkv), r0 = tg.y * PQ * 4 + sg * PQ;
    if (r0 >= p.rows) return;
    const uint nr = min(PQ, p.rows - r0);
    float qv[PQ][8], m[PQ], l[PQ], o[PQ][8];
    for (uint j = 0; j < PQ; j++) {
        const uint r = r0 + min(j, nr - 1);
        for (uint d = 0; d < 8; d++) {
            qv[j][d] = q[((ulong)r * p.hq + h) * HD + lane * 8 + d] * p.scale;
            o[j][d] = 0;
        }
        m[j] = -INFINITY;
        l[j] = 0;
    }
    const uint last = p.pos + r0 + nr - 1;
    for (uint t = 0; t <= last; t++) {
        ulong base = ((ulong)kvh * p.max_ctx + t) * HD + lane * 8;
        half4 k0 = *(device const half4 *)(kcache + base), k1 = *(device const half4 *)(kcache + base + 4);
        half4 v0 = *(device const half4 *)(vcache + base), v1 = *(device const half4 *)(vcache + base + 4);
        float kf[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        float vf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        for (uint j = 0; j < PQ; j++) {
            if (t > p.pos + r0 + j) continue;
            float s = 0;
            for (uint d = 0; d < 8; d++) s += qv[j][d] * kf[d];
            s = simd_sum(s);
            float mn = max(m[j], s), corr = exp(m[j] - mn), w = exp(s - mn);
            l[j] = l[j] * corr + w;
            for (uint d = 0; d < 8; d++) o[j][d] = o[j][d] * corr + w * vf[d];
            m[j] = mn;
        }
    }
    for (uint j = 0; j < nr; j++) {
        const uint r = r0 + j;
        device const float *gate = in + (ulong)r * p.stride + h * 2 * HD + HD + lane * 8;
        device float *dst = out + ((ulong)r * p.hq + h) * HD + lane * 8;
        for (uint d = 0; d < 8; d++) dst[d] = o[j][d] / l[j] / (1.0f + exp(-gate[d]));
    }
}
