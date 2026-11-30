#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "conv.h"

kernel void ink_embed_b(device const uchar *w [[buffer(0)]], device float *x [[buffer(1)]], device const uint *tokens [[buffer(2)]],
                        constant uint &k [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, t = gid.y;
    if (i >= k / 32) return;
    device const uchar *q = w + (ulong)tokens[t] * (k / 32 * 34) + i * 34;
    const float d = float(*(device const half *)q);
    for (uint j = 0; j < 32; j++) x[(ulong)t * k + i * 32 + j] = d * float(as_type<char>(q[2 + j]));
}

struct NormBParams {
    uint k, nin, in_tok;
    float eps;
};

kernel void ink_norm_b(device const float *x [[buffer(0)]], device const float *n0 [[buffer(1)]], device const float *n1 [[buffer(2)]],
                       device const float *n2 [[buffer(3)]], device float *out [[buffer(4)]], constant NormBParams &p [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    const uint j = tg.x, tok = tg.y;
    device const float *xv = x + (ulong)tok * p.in_tok + (ulong)j * p.k, *nw = j == 0 ? n0 : j == 1 ? n1 : n2;
    float ss = 0;
    for (uint i = t; i < p.k; i += 256) ss += xv[i] * xv[i];
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint g = 0; g < 8; g++) tot += red[g];
    const float inv = rsqrt(tot / p.k + p.eps);
    device float *o = out + ((ulong)tok * p.nin + j) * p.k;
    for (uint i = t; i < p.k; i += 256) o[i] = xv[i] * inv * nw[i];
}

struct Q8MParams {
    uint k, rows, T, in_tok, out_tok, row_out0;
};

kernel void ink_q8_mm(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]],
                      constant Q8MParams &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ws[64 * 32], xs[32 * 32], cs[64 * 32];
    const uint row0 = tg.x * 64, t0 = tg.y * 32, n = min(32u, p.T - t0), wr_row = min(row0 + t / 2, p.rows - 1), xt = t / 4, xp = (t % 4) * 8;
    device const uchar *wr = w + (ulong)wr_row * (p.k / 32 * 34);
    device const float *xsrc = x + (ulong)(t0 + min(xt, n - 1)) * p.in_tok;
    simdgroup_float8x8 acc[2][4];
    for (uint a = 0; a < 2; a++)
        for (uint b = 0; b < 4; b++) acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < p.k; k0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *q = wr + (k0 / 32) * 34;
        const float d = float(*(device const half *)q);
        device const ushort *qs = (device const ushort *)(q + 2 + (t % 2) * 16);
        for (uint i = 0; i < 4; i++) {
            const char2 a = as_type<char2>(qs[2 * i]), c = as_type<char2>(qs[2 * i + 1]);
            ((threadgroup float4 *)(ws + (t / 2) * 32 + (t % 2) * 16))[i] = float4(a.x, a.y, c.x, c.y) * d;
        }
        const bool live = xt < n;
        ((threadgroup float4 *)(xs + xt * 32 + xp))[0] = live ? ((device const float4 *)(xsrc + k0 + xp))[0] : float4(0);
        ((threadgroup float4 *)(xs + xt * 32 + xp))[1] = live ? ((device const float4 *)(xsrc + k0 + xp))[1] : float4(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 am[2], bm[4];
            for (uint a = 0; a < 2; a++) simdgroup_load(am[a], ws + (sg * 16 + a * 8) * 32 + kk, 32);
            for (uint b = 0; b < 4; b++) simdgroup_load(bm[b], xs + (b * 8) * 32 + kk, 32, ulong2(0, 0), true);
            for (uint a = 0; a < 2; a++)
                for (uint b = 0; b < 4; b++) simdgroup_multiply_accumulate(acc[a][b], am[a], bm[b], acc[a][b]);
        }
    }
    for (uint a = 0; a < 2; a++)
        for (uint b = 0; b < 4; b++) simdgroup_store(acc[a][b], cs + (sg * 16 + a * 8) * 32 + b * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 64 * n; i += 128) {
        const uint r = i % 64, tok = i / 64;
        if (row0 + r < p.rows) out[(ulong)(t0 + tok) * p.out_tok + p.row_out0 + row0 + r] = cs[r * 32 + tok];
    }
}

struct GemmF32Params {
    uint k, lda, ldb, ldc;
};

kernel void ink_gemm_nt(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device float *c [[buffer(2)]],
                        constant GemmF32Params &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tg.y * 32, n0 = tg.x * 32 + sg * 8;
    simdgroup_float8x8 acc[4];
    for (uint i = 0; i < 4; i++) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < p.k; k0 += 8) {
        simdgroup_float8x8 bm, am;
        simdgroup_load(bm, b + (ulong)n0 * p.ldb + k0, p.ldb, ulong2(0, 0), true);
        for (uint i = 0; i < 4; i++) {
            simdgroup_load(am, a + (ulong)(m0 + i * 8) * p.lda + k0, p.lda);
            simdgroup_multiply_accumulate(acc[i], am, bm, acc[i]);
        }
    }
    for (uint i = 0; i < 4; i++) simdgroup_store(acc[i], c + (ulong)(m0 + i * 8) * p.ldc + n0, p.ldc);
}

struct CtrlBParams {
    uint h, nc, x_stride, msg0, x_tok, m_tok, tmax;
};

kernel void ink_ctrl_prep(device const float *x [[buffer(0)]], device const float *msgs [[buffer(1)]], device float *u [[buffer(2)]],
                          constant CtrlBParams &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[2][8];
    const uint c = tg.x, tok = tg.y;
    device const float *xv = x + (ulong)tok * p.x_tok + c * p.x_stride, *mv = msgs + ((ulong)tok * p.m_tok + p.msg0 + c) * p.h;
    float sx = 0, sm = 0;
    for (uint i = t; i < p.h; i += 256) sx += xv[i] * xv[i], sm += mv[i] * mv[i];
    sx = simd_sum(sx), sm = simd_sum(sm);
    if (lane == 0) red[0][sg] = sx, red[1][sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ax = 0, am = 0;
    for (uint g = 0; g < 8; g++) ax += red[0][g], am += red[1][g];
    const float ix = rsqrt(ax / p.h + 1e-6f), im = rsqrt(am / p.h + 1e-6f);
    device float *o = u + ((ulong)c * p.tmax + tok) * 2 * p.h;
    for (uint i = t; i < p.h; i += 256) o[i] = xv[i] * ix, o[p.h + i] = mv[i] * im;
}

kernel void ink_ctrl_mix(device const float *x [[buffer(0)]], device const float *msgs [[buffer(1)]], device const float *fg [[buffer(2)]],
                         device float *out [[buffer(3)]], constant CtrlBParams &p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, c = gid.y % p.nc, tok = gid.y / p.nc;
    if (i >= p.h) return;
    device const float *r = fg + ((ulong)c * p.tmax + tok) * 2 * p.h;
    out[((ulong)tok * p.nc + c) * p.h + i] =
        (1.0f - tanh(r[i])) * x[(ulong)tok * p.x_tok + c * p.x_stride + i] + tanh(r[p.h + i]) * msgs[((ulong)tok * p.m_tok + p.msg0 + c) * p.h + i];
}

kernel void ink_to_half(device const float4 *x [[buffer(0)]], device half4 *y [[buffer(1)]], constant uint &n4 [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n4) y[i] = half4(x[i]);
}

kernel void ink_q8_m2d(device const uchar *w [[buffer(0)]], device half *x [[buffer(1)]], device float *out [[buffer(2)]], constant Q8MParams &p [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    using ext = dextents<int32_t, 2>;
    threadgroup half ws[64 * 64];
    const uint row0 = tg.x * 64, t0 = tg.y * 128, n = min(128u, p.T - t0);
    tensor<device half, ext, tensor_inline> A(x, ext(p.k, int(t0 + 128)), array<int, 2>{1, int(p.in_tok)});
    tensor<threadgroup half, ext, tensor_inline> W(ws, ext(64, 64), array<int, 2>{1, 64});
    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a0 = A.slice(0, t0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(W), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;
    const uint r = t / 2, half_blk = t % 2;
    device const uchar *wr = w + (ulong)min(row0 + r, p.rows - 1) * (p.k / 32 * 34);
    for (uint k0 = 0; k0 < p.k; k0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar *q = wr + (k0 / 32 + half_blk) * 34;
        const half d = *(device const half *)q;
        threadgroup half4 *dst = (threadgroup half4 *)(ws + r * 64 + half_blk * 32);
        device const packed_char4 *qv = (device const packed_char4 *)(q + 2);
        for (uint j = 0; j < 8; j++) dst[j] = d * half4(char4(qv[j]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ak = A.slice(k0, t0);
        op.run(ak, W, acc);
    }
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint rr = idx[0], tok = idx[1];
        if (tok < n && row0 + rr < p.rows) out[(ulong)(t0 + tok) * p.out_tok + p.row_out0 + row0 + rr] = acc[i];
    }
}

kernel void ink_q8_gv(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]],
                      constant Q8MParams &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * nsg + sg) * 4, t0 = tg.y * 8, nt = min(8u, p.T - t0);
    if (row0 >= p.rows) return;
    const uint row = min(row0 + lane / 8, p.rows - 1), li = lane % 8;
    device const uchar *wr = w + (ulong)row * (p.k / 32 * 34);
    device const float *xt = x + (ulong)t0 * p.in_tok;
    float acc[8];
    for (uint j = 0; j < 8; j++) acc[j] = 0;
    for (uint b = li; b < p.k / 32; b += 8) {
        device const uchar *q = wr + b * 34;
        const float d = float(*(device const half *)q);
        device const ushort *qs = (device const ushort *)(q + 2);
        float4 wv[8];
        for (uint i = 0; i < 8; i++) {
            const char2 a = as_type<char2>(qs[2 * i]), c = as_type<char2>(qs[2 * i + 1]);
            wv[i] = float4(a.x, a.y, c.x, c.y) * d;
        }
        for (uint j = 0; j < nt; j++) {
            device const float4 *xv = (device const float4 *)(xt + (ulong)j * p.in_tok + b * 32);
            float s = 0;
            for (uint i = 0; i < 8; i++) s += dot(wv[i], xv[i]);
            acc[j] += s;
        }
    }
    for (uint j = 0; j < 8; j++) {
        float v = acc[j];
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        acc[j] = v;
    }
    if (li != 0 || row0 + lane / 8 >= p.rows) return;
    for (uint j = 0; j < nt; j++) out[(ulong)(t0 + j) * p.out_tok + p.row_out0 + row] = acc[j];
}

struct InkAttnBParams {
    uint hq, hkv, pos0, T, cap, window, ext, d_rel, full, conv, in_tok, log;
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

inline float conv_in(device const float *proj, device const float *hist, constant InkAttnBParams &p, uint off, int j, uint ch, uint n) {
    return j < 0 ? hist[(p.conv - 1 + j) * n + ch] : proj[(ulong)j * p.in_tok + off + ch];
}

inline float conv_tok(device const float *proj, device const float *hist, device const float *w, constant InkAttnBParams &p, uint off, int tok, uint ch, uint n,
                      device const float *dyn) {
    const float x = conv_in(proj, hist, p, off, tok, ch, n);
    float y = w[ch * p.conv + p.conv - 1] * x;
    for (uint k = 0; k + 1 < p.conv; k++) y += w[ch * p.conv + k] * conv_in(proj, hist, p, off, tok - int(p.conv - 1) + int(k), ch, n);
    if (dyn) {
        y += dyn[0] * x;
        for (uint lag = 1; lag < p.conv; lag++) y += dyn[lag] * conv_in(proj, hist, p, off, tok - int(lag), ch, n);
    }
    return (y + x) * p.conv_scale;
}

kernel void ink_attn_prep_b(device const float *proj [[buffer(0)]], device const float *q_scale [[buffer(1)]], device const float *rel_scale [[buffer(2)]],
                            device const float *k_conv [[buffer(3)]], device const float *v_conv [[buffer(4)]], device const float *hist_k [[buffer(5)]],
                            device const float *hist_v [[buffer(6)]], device float *q [[buffer(7)]], device float *r [[buffer(8)]], device half *kcache [[buffer(9)]],
                            device half *vcache [[buffer(10)]], device float *log_k [[buffer(11)]], device float *log_v [[buffer(12)]],
                            constant InkAttnBParams &p [[buffer(13)]], uint2 g2 [[threadgroup_position_in_grid]],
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
    const uint h = g - p.hq, ch = h * 128 + t, n = p.hkv * 128;
    device const float *pj = proj + (ulong)tok * p.in_tok;
    if (p.log) log_k[(p.conv - 1 + tok) * n + ch] = pj[p.off_k + ch], log_v[(p.conv - 1 + tok) * n + ch] = pj[p.off_v + ch];
    const float k = conv_tok(proj, hist_k, k_conv, p, p.off_k, int(tok), ch, n, p.full ? pj + p.off_kd + h * p.conv : nullptr);
    const float v = conv_tok(proj, hist_v, v_conv, p, p.off_v, int(tok), ch, n, p.full ? pj + p.off_vd + h * p.conv : nullptr);
    const float kn = sqrt(tg_sum4(k * k, red, sg, lane)), vs = tg_sum4(v * v, red, sg, lane);
    const ulong dst = ((ulong)h * p.cap + (p.pos0 + tok) % p.cap) * 128 + t;
    kcache[dst] = half(k * min(1.0f, p.qk_clip / (kn + 1e-6f)));
    vcache[dst] = half(v * rsqrt(vs / 128 + p.eps));
}

kernel void ink_attn_hist_b(device const float *proj [[buffer(0)]], device float *hist_k [[buffer(1)]], device float *hist_v [[buffer(2)]],
                            device float *log_k [[buffer(3)]], device float *log_v [[buffer(4)]], constant InkAttnBParams &p [[buffer(5)]],
                            uint ch [[thread_position_in_grid]]) {
    const uint n = p.hkv * 128;
    if (ch >= n) return;
    float nk[8], nv[8];
    for (uint k = 0; k + 1 < p.conv; k++) {
        const int j = int(p.T) - int(p.conv - 1) + int(k);
        nk[k] = conv_in(proj, hist_k, p, p.off_k, j, ch, n);
        nv[k] = conv_in(proj, hist_v, p, p.off_v, j, ch, n);
    }
    for (uint k = 0; k + 1 < p.conv; k++) {
        if (p.log) log_k[k * n + ch] = hist_k[k * n + ch], log_v[k * n + ch] = hist_v[k * n + ch];
        hist_k[k * n + ch] = nk[k], hist_v[k * n + ch] = nv[k];
    }
}

kernel void ink_attn_bs(device const float *q [[buffer(0)]], device const float *r [[buffer(1)]], device const float *rel [[buffer(2)]],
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

constant constexpr uint kAttnBQ = 32, kRelPad = 160;

kernel void ink_attn_b(device float *q [[buffer(0)]], device const float *r [[buffer(1)]], device const float *rel [[buffer(2)]],
                       device half *kcache [[buffer(3)]], device half *vcache [[buffer(4)]], device const float *proj [[buffer(5)]],
                       device float *out [[buffer(6)]], constant InkAttnBParams &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    using ext = dextents<int32_t, 2>;
    constexpr uint BQ = kAttnBQ, RT = BQ / 32, TPR = 128 / BQ, CPT = 32 / TPR;
    threadgroup float ss[BQ * 33], gb[BQ * 40], ms[BQ], ls[BQ], cs[BQ];
    threadgroup half ps[BQ * 40], qh[BQ * 128];
    const uint h = tg.x, t0 = tg.y * BQ, kvh = h / 3, n = min(BQ, p.T - t0), pos_lo = p.pos0 + t0, pos_hi = pos_lo + n - 1;
    const uint k_lo = (p.full || pos_lo + 1 <= p.window ? 0 : pos_lo + 1 - p.window) / 32 * 32;
    simdgroup_float8x8 rq[RT][2], x;
    for (uint a = 0; a < RT; a++)
        for (uint k = 0; k < p.d_rel / 8; k++) simdgroup_load(rq[a][k], r + ((ulong)(t0 + (sg * RT + a) * 8) * p.hq + h) * p.d_rel + k * 8, p.hq * p.d_rel);
    if (tid < BQ) ms[tid] = tid < n ? proj[(ulong)(t0 + tid) * p.in_tok + p.off_sink + h] : 0.0f, ls[tid] = 1.0f;
    for (uint i = tid; i < BQ * 32; i += 128) {
        const uint row = i / 32, c4 = i % 32;
        ((threadgroup half4 *)qh)[i] = row < n ? half4(((device const float4 *)(q + ((ulong)(t0 + row) * p.hq + h) * 128))[c4]) : half4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup half, ext, tensor_inline> Q(qh, ext(128, int(BQ)), array<int, 2>{1, 128});
    tensor<device half, ext, tensor_inline> K(kcache + (ulong)kvh * p.cap * 128, ext(128, int(p.cap)), array<int, 2>{1, 128});
    tensor<device half, ext, tensor_inline> V(vcache + (ulong)kvh * p.cap * 128, ext(128, int(p.cap)), array<int, 2>{1, 128});
    tensor<threadgroup half, ext, tensor_inline> P(ps, ext(32, int(BQ)), array<int, 2>{1, 40});
    constexpr auto d1 = matmul2d_descriptor(BQ, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d2 = matmul2d_descriptor(BQ, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d1, execution_simdgroups<4>> op1;
    matmul2d<d2, execution_simdgroups<4>> op2;
    auto qa = Q.slice(0, 0);
    auto v0 = V.slice(0, 0);
    auto o = op2.template get_destination_cooperative_tensor<decltype(P), decltype(v0), float>();
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i)
        if (o.is_valid_element(i)) o[i] = 0;
    for (uint kb = k_lo; kb <= pos_hi; kb += 32) {
        const uint slot = kb % p.cap;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int d0 = int(pos_lo) - int(kb) - 31;
        if (d0 < int(p.ext))
            for (uint a = 0; a < RT; a++)
                for (uint e = 0; e < 5; e++) {
                    simdgroup_float8x8 g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint k = 0; k < p.d_rel / 8; k++) {
                        simdgroup_load(x, rel + k * 8 * (p.ext + kRelPad) + 64 + d0 + (sg * RT + a) * 8 + e * 8, p.ext + kRelPad);
                        simdgroup_multiply_accumulate(g, rq[a][k], x, g);
                    }
                    simdgroup_store(g, gb + (sg * RT + a) * 320 + e * 8, 40);
                }
        auto kt = K.slice(0, slot);
        auto sc = op1.template get_destination_cooperative_tensor<decltype(qa), decltype(kt), float>();
        op1.run(qa, kt, sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint16_t i = 0; i < sc.get_capacity(); ++i) {
            if (!sc.is_valid_element(i)) continue;
            const auto idx = sc.get_multidimensional_index(i);
            const uint c = idx[0], row = idx[1], t = kb + c, pos = pos_lo + row, lo = p.full || pos + 1 <= p.window ? 0 : pos + 1 - p.window;
            ss[row * 33 + c] = row >= n || t < lo || t > pos ? -INFINITY : sc[i] * p.scale + (pos - t < p.ext ? gb[row / 8 * 320 + row % 8 * 41 + 31 - c] : 0.0f);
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
        auto vt = V.slice(0, slot);
        op2.run(P, vt, o);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (!o.is_valid_element(i)) continue;
        const auto idx = o.get_multidimensional_index(i);
        const uint col = idx[0], row = idx[1];
        if (row >= n) continue;
        device const float *pj = proj + (ulong)(t0 + row) * p.in_tok;
        out[((ulong)(t0 + row) * p.hq + h) * 128 + col] = o[i] / ls[row] / (1.0f + exp(-pj[p.off_gate + h * 128 + col]));
    }
}

kernel void moe_group(device const uint *ids [[buffer(0)]], device uint *offs [[buffer(1)]], device uint *list [[buffer(2)]],
                      device uint *chunks [[buffer(3)]], constant uint2 &p [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
                      uint nt [[threads_per_threadgroup]]) {
    threadgroup atomic_uint cnt[256], fill[256];
    threadgroup uint base[257], cbase[257];
    const uint n = p.x, experts = p.y;
    for (uint e = t; e < experts; e += nt) atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed), atomic_store_explicit(&fill[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < n; i += nt) atomic_fetch_add_explicit(&cnt[ids[i]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        base[0] = 0;
        cbase[0] = 0;
        for (uint e = 0; e < experts; e++) {
            const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            base[e + 1] = base[e] + c, cbase[e + 1] = cbase[e] + (c + 63) / 64;
        }
        chunks[0] = cbase[experts];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = t; e <= experts; e += nt) offs[e] = base[e];
    for (uint e = t; e < experts; e += nt)
        for (uint c = cbase[e]; c < cbase[e + 1]; c++) chunks[1 + 2 * c] = e, chunks[2 + 2 * c] = base[e] + (c - cbase[e]) * 64;
    for (uint i = t; i < n; i += nt) {
        const uint e = ids[i];
        list[base[e] + atomic_fetch_add_explicit(&fill[e], 1u, memory_order_relaxed)] = i;
    }
}

struct ResParams {
    uint h, T, mode, top_k, conv, block_start;
    float conv_scale;
    uint log;
};

inline float res_in(device const float *y, device const float *wts, constant ResParams &p, int t, uint ch, device const float *hist) {
    if (t < 0) return hist[(p.conv - 1 + t) * p.h + ch];
    if (p.mode == 0) return y[(ulong)t * p.h + ch];
    float v = 0;
    for (uint s = 0; s < p.top_k; s++) v += wts[t * p.top_k + s] * y[((ulong)t * p.top_k + s) * p.h + ch];
    return v;
}

kernel void ink_res_par(device const float *y [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *cw [[buffer(2)]],
                        device const float *hist [[buffer(3)]], device float *hbuf [[buffer(4)]], device float *blk [[buffer(5)]], device float *log [[buffer(6)]],
                        constant ResParams &p [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
    const uint ch = gid.x, t = gid.y;
    if (ch >= p.h || t >= p.T) return;
    const float x = res_in(y, wts, p, t, ch, hist);
    float c = cw[ch * p.conv + p.conv - 1] * x;
    for (uint k = 0; k + 1 < p.conv; k++) c += cw[ch * p.conv + k] * res_in(y, wts, p, int(t) - int(p.conv - 1) + int(k), ch, hist);
    c = (c + x) * p.conv_scale;
    if (p.log) log[(p.conv - 1 + t) * p.h + ch] = x;
    const ulong i = (ulong)t * p.h + ch;
    const float hv = hbuf[i];
    if (p.block_start) blk[i] = hv;
    hbuf[i] = p.block_start ? c : hv + c;
}

kernel void ink_res_hist(device const float *y [[buffer(0)]], device const float *wts [[buffer(1)]], device float *hist [[buffer(2)]],
                         device float *log [[buffer(3)]], constant ResParams &p [[buffer(4)]], uint ch [[thread_position_in_grid]]) {
    if (ch >= p.h) return;
    float nh[8];
    for (uint k = 0; k + 1 < p.conv; k++) nh[k] = res_in(y, wts, p, int(p.T) - int(p.conv - 1) + int(k), ch, hist);
    for (uint k = 0; k + 1 < p.conv; k++) {
        if (p.log) log[k * p.h + ch] = hist[k * p.h + ch];
        hist[k * p.h + ch] = nh[k];
    }
}

struct RollParams {
    uint kv, h, keep, rows;
};

kernel void ink_hist_roll(device float *h0 [[buffer(0)]], device float *h1 [[buffer(1)]], device float *h2 [[buffer(2)]], device float *h3 [[buffer(3)]],
                          device const float *l0 [[buffer(4)]], device const float *l1 [[buffer(5)]], device const float *l2 [[buffer(6)]],
                          device const float *l3 [[buffer(7)]], constant RollParams &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    const uint ch = gid.x, j = gid.y, n = j < 2 ? p.kv : p.h;
    if (ch >= n) return;
    device float *h = j == 0 ? h0 : j == 1 ? h1 : j == 2 ? h2 : h3;
    device const float *l = j == 0 ? l0 : j == 1 ? l1 : j == 2 ? l2 : l3;
    for (uint k = 0; k < p.rows; k++) h[k * n + ch] = l[(p.keep + k) * n + ch];
}
