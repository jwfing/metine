#include <metal_stdlib>
using namespace metal;

#include "conv.h"

kernel void ink_embed_b(device const uchar *w [[buffer(0)]], device float *x [[buffer(1)]], device const uint *tokens [[buffer(2)]],
                        constant uint &k [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, t = gid.y;
    if (i >= k / 32) return;
    device const uchar *q = w + (ulong)tokens[t] * (k / 32 * 34) + i * 34;
    const float d = float(*(device const half *)q);
    for (uint j = 0; j < 32; j++) x[(ulong)t * k + i * 32 + j] = d * float(as_type<char>(q[2 + j]));
}

struct Q8BParams {
    uint k, rows, nseg, T;
    uint seg_end[4], seg_w[4], seg_row0[4], seg_in[4], seg_norm[4];
    uint in_tok, out_tok;
    float eps;
};

kernel void ink_q8_b(device const uchar *w0 [[buffer(0)]], device const uchar *w1 [[buffer(1)]], device const uchar *w2 [[buffer(2)]],
                     device const float *in [[buffer(3)]], device const float *n0 [[buffer(4)]], device const float *n1 [[buffer(5)]],
                     device const float *n2 [[buffer(6)]], device float *out [[buffer(7)]], constant Q8BParams &p [[buffer(8)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * nsg + sg) * 4, t0 = tg.y * 8, nt = min(8u, p.T - t0);
    if (row0 >= p.rows) return;
    const uint row = min(row0 + lane / 8, p.rows - 1), li = lane % 8;
    uint seg = 0;
    while (seg + 1 < p.nseg && row >= p.seg_end[seg]) seg++;
    const uint wi = p.seg_w[seg], ni = p.seg_norm[seg];
    device const uchar *w = (wi == 0 ? w0 : wi == 1 ? w1 : w2) + (ulong)(row - (seg ? p.seg_end[seg - 1] : 0) + p.seg_row0[seg]) * (p.k / 32 * 34);
    device const float *x = in + (ulong)t0 * p.in_tok + (ulong)p.seg_in[seg] * p.k, *nw = ni == 0 ? n0 : ni == 1 ? n1 : n2;
    float acc[8], sq[8];
    for (uint j = 0; j < 8; j++) acc[j] = 0, sq[j] = 0;
    for (uint b = li; b < p.k / 32; b += 8) {
        device const uchar *q = w + b * 34;
        const float d = float(*(device const half *)q);
        device const ushort *qs = (device const ushort *)(q + 2);
        float4 wv[8];
        for (uint i = 0; i < 8; i++) {
            const char2 a = as_type<char2>(qs[2 * i]), c = as_type<char2>(qs[2 * i + 1]);
            wv[i] = float4(a.x, a.y, c.x, c.y) * d;
            if (ni < 3) wv[i] *= ((device const float4 *)(nw + b * 32))[i];
        }
        for (uint j = 0; j < nt; j++) {
            device const float4 *xv = (device const float4 *)(x + (ulong)j * p.in_tok + b * 32);
            float s = 0, ss = 0;
            for (uint i = 0; i < 8; i++) {
                const float4 xi = xv[i];
                s += dot(wv[i], xi);
                ss += dot(xi, xi);
            }
            acc[j] += s;
            sq[j] += ss;
        }
    }
    for (uint j = 0; j < 8; j++) {
        float2 v = float2(acc[j], sq[j]);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        acc[j] = ni < 3 ? v.x * rsqrt(v.y / p.k + p.eps) : v.x;
    }
    if (li != 0 || row0 + lane / 8 >= p.rows) return;
    for (uint j = 0; j < nt; j++) out[(ulong)(t0 + j) * p.out_tok + row] = acc[j];
}

struct InkAttnBParams {
    uint hq, hkv, pos0, T, cap, window, ext, d_rel, full, conv, in_tok;
    uint off_q, off_k, off_v, off_gate, off_r, off_sink, off_kd, off_vd;
    float alpha, floor_n, qk_clip, rel_clip, eps, conv_scale, scale;
};

inline float tg_sum4(float v, threadgroup float *red, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = red[0] + red[1] + red[2] + red[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

kernel void ink_attn_prep_b(device const float *proj [[buffer(0)]], device const float *q_scale [[buffer(1)]], device const float *rel_scale [[buffer(2)]],
                            device const float *k_conv [[buffer(3)]], device const float *v_conv [[buffer(4)]], device float *hist_k [[buffer(5)]],
                            device float *hist_v [[buffer(6)]], device float *q [[buffer(7)]], device float *r [[buffer(8)]], device half *kcache [[buffer(9)]],
                            device half *vcache [[buffer(10)]], constant InkAttnBParams &p [[buffer(11)]], uint2 g2 [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    const uint g = g2.x, tok = g2.y;
    if (g < p.hq) {
        device const float *pj = proj + (ulong)tok * p.in_tok;
        const float tau = p.full ? 1.0f + p.alpha * log(max(float(p.pos0 + tok + 1) / p.floor_n, 1.0f)) : 1.0f;
        const uint i = g * 128 + t;
        const float v = pj[p.off_q + i] * q_scale[i], n = sqrt(tg_sum4(v * v, red, sg, lane));
        q[(ulong)tok * p.hq * 128 + i] = v * min(1.0f, p.qk_clip / (n + 1e-6f)) * tau;
        if (sg == 0) {
            const uint j = g * p.d_rel + lane;
            const float rv = lane < p.d_rel ? pj[p.off_r + j] * rel_scale[j] : 0.0f, rn = sqrt(simd_sum(rv * rv));
            if (lane < p.d_rel) r[(ulong)tok * p.hq * p.d_rel + j] = rv * min(1.0f, p.rel_clip / (rn + 1e-6f)) * tau;
        }
        return;
    }
    if (tok != 0) return;
    const uint h = g - p.hq, ch = h * 128 + t, n = p.hkv * 128;
    for (uint s = 0; s < p.T; s++) {
        device const float *pj = proj + (ulong)s * p.in_tok;
        const float k = conv_apply(pj[p.off_k + ch], k_conv, hist_k, ch, n, p.conv, p.full ? pj + p.off_kd + h * p.conv : nullptr, p.conv_scale);
        const float v = conv_apply(pj[p.off_v + ch], v_conv, hist_v, ch, n, p.conv, p.full ? pj + p.off_vd + h * p.conv : nullptr, p.conv_scale);
        const float kn = sqrt(tg_sum4(k * k, red, sg, lane)), vs = tg_sum4(v * v, red, sg, lane);
        const ulong dst = ((ulong)h * p.cap + (p.pos0 + s) % p.cap) * 128 + t;
        kcache[dst] = half(k * min(1.0f, p.qk_clip / (kn + 1e-6f)));
        vcache[dst] = half(v * rsqrt(vs / 128 + p.eps));
    }
}

kernel void ink_attn_b(device const float *q [[buffer(0)]], device const float *r [[buffer(1)]], device const float *rel [[buffer(2)]],
                       device const half *kcache [[buffer(3)]], device const half *vcache [[buffer(4)]], device const float *proj [[buffer(5)]],
                       device float *out [[buffer(6)]], constant InkAttnBParams &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[4][3], sl[4][3];
    threadgroup float4 so[4][3][32];
    const uint kvh = tg.x, tok = tg.y, pos = p.pos0 + tok, lo = p.full || pos + 1 <= p.window ? 0 : pos + 1 - p.window;
    float4 qv[3];
    float rv[3], m[3], l[3];
    float4 o[3];
    for (uint j = 0; j < 3; j++) {
        const uint h = kvh * 3 + j;
        qv[j] = ((device const float4 *)(q + ((ulong)tok * p.hq + h) * 128))[lane] * p.scale;
        rv[j] = lane < p.d_rel ? r[((ulong)tok * p.hq + h) * p.d_rel + lane] : 0.0f;
        m[j] = -INFINITY, l[j] = 0, o[j] = 0;
    }
    for (uint t = lo + sg; t <= pos; t += 4) {
        const ulong base = ((ulong)kvh * p.cap + t % p.cap) * 128 + lane * 4;
        const float4 kf = float4(*(device const half4 *)(kcache + base)), vf = float4(*(device const half4 *)(vcache + base));
        const uint dist = pos - t;
        const float rel_v = dist < p.ext && lane < p.d_rel ? rel[lane * p.ext + dist] : 0.0f;
        for (uint j = 0; j < 3; j++) {
            const float s = simd_sum(dot(qv[j], kf) + rv[j] * rel_v);
            const float mn = max(m[j], s), corr = exp(m[j] - mn), w = exp(s - mn);
            l[j] = l[j] * corr + w;
            o[j] = o[j] * corr + w * vf;
            m[j] = mn;
        }
    }
    for (uint j = 0; j < 3; j++) {
        if (lane == 0) sm[sg][j] = m[j], sl[sg][j] = l[j];
        so[sg][j][lane] = o[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 3) return;
    const uint j = sg, h = kvh * 3 + j;
    device const float *pj = proj + (ulong)tok * p.in_tok;
    const float sink = pj[p.off_sink + h];
    float mm = sink;
    for (uint s = 0; s < 4; s++) mm = max(mm, sm[s][j]);
    float ll = exp(sink - mm);
    float4 acc = 0;
    for (uint s = 0; s < 4; s++) {
        const float c = sm[s][j] == -INFINITY ? 0.0f : exp(sm[s][j] - mm);
        ll += sl[s][j] * c;
        acc += so[s][j][lane] * c;
    }
    const float4 g = ((device const float4 *)(pj + p.off_gate + h * 128))[lane];
    ((device float4 *)(out + ((ulong)tok * p.hq + h) * 128))[lane] = acc / ll / (1.0f + exp(-g));
}

kernel void moe_group(device const uint *ids [[buffer(0)]], device uint *offs [[buffer(1)]], device uint *list [[buffer(2)]],
                      constant uint2 &p [[buffer(3)]], uint t [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup atomic_uint cnt[256], fill[256];
    threadgroup uint base[257];
    const uint n = p.x, experts = p.y;
    for (uint e = t; e < experts; e += nt) atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed), atomic_store_explicit(&fill[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < n; i += nt) atomic_fetch_add_explicit(&cnt[ids[i]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        base[0] = 0;
        for (uint e = 0; e < experts; e++) base[e + 1] = base[e] + atomic_load_explicit(&cnt[e], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = t; e <= experts; e += nt) offs[e] = base[e];
    for (uint i = t; i < n; i += nt) {
        const uint e = ids[i];
        list[base[e] + atomic_fetch_add_explicit(&fill[e], 1u, memory_order_relaxed)] = i;
    }
}

struct ResParams {
    uint h, T, mode, top_k, conv, block_start;
    float conv_scale;
};

kernel void ink_res_seq(device const float *y [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *cw [[buffer(2)]],
                        device float *hist [[buffer(3)]], device float *hbuf [[buffer(4)]], device float *blk [[buffer(5)]], constant ResParams &p [[buffer(6)]],
                        uint ch [[thread_position_in_grid]]) {
    if (ch >= p.h) return;
    for (uint t = 0; t < p.T; t++) {
        float v = 0;
        if (p.mode == 0) v = y[(ulong)t * p.h + ch];
        else
            for (uint s = 0; s < p.top_k; s++) v += wts[t * p.top_k + s] * y[((ulong)t * p.top_k + s) * p.h + ch];
        const float c = conv_apply(v, cw, hist, ch, p.h, p.conv, nullptr, p.conv_scale);
        const ulong i = (ulong)t * p.h + ch;
        const float hv = hbuf[i];
        if (p.block_start) blk[i] = hv;
        hbuf[i] = p.block_start ? c : hv + c;
    }
}
