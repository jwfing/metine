#include <metal_stdlib>
using namespace metal;

inline float bf16(ushort u) { return as_type<float>(uint(u) << 16); }

inline float tg_sum(float v, threadgroup float *red, uint n_sg, uint sg, uint lane) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    for (uint g = 0; g < n_sg; g++) s += red[g];
    return s;
}

struct DspMixParams {
    uint h, T, tmax;
    float eps;
};

kernel void dsp_mix(device const float *feat [[buffer(0)]], device const float *w0 [[buffer(1)]], device const float *w1 [[buffer(2)]],
                    device const float *w2 [[buffer(3)]], device const float *w3 [[buffer(4)]], device const float *n0 [[buffer(5)]],
                    device const float *n1 [[buffer(6)]], device const float *n2 [[buffer(7)]], device const float *n3 [[buffer(8)]],
                    device float *out [[buffer(9)]], constant DspMixParams &p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    const uint m = tg.x, tok = tg.y;
    device const float *w = m == 0 ? w0 : m == 1 ? w1 : m == 2 ? w2 : w3, *nw = m == 0 ? n0 : m == 1 ? n1 : m == 2 ? n2 : n3;
    const float a = w[0], b = w[1], c = w[2], d = w[3];
    const ulong f = (ulong)p.tmax * p.h, r = (ulong)tok * p.h;
    float ss = 0;
    for (uint i = t; i < p.h; i += 256) {
        const float x = a * feat[r + i] + b * feat[f + r + i] + c * feat[2 * f + r + i] + d * feat[3 * f + r + i];
        ss += x * x;
    }
    const float inv = rsqrt(tg_sum(ss, red, 8, sg, lane) / p.h + p.eps);
    for (uint i = t; i < p.h; i += 256) {
        const float x = a * feat[r + i] + b * feat[f + r + i] + c * feat[2 * f + r + i] + d * feat[3 * f + r + i];
        out[(ulong)m * f + r + i] = x * inv * nw[i];
    }
}

struct DspQkvParams {
    uint hq, hkv, pos0, in_tok, off_k, off_v, cap;
    float eps, theta;
};

kernel void dsp_qkv(device const float *x [[buffer(0)]], device const float *q_norm [[buffer(1)]], device const float *k_norm [[buffer(2)]],
                    device float *q [[buffer(3)]], device half *kc [[buffer(4)]], device half *vc [[buffer(5)]], constant DspQkvParams &p [[buffer(6)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4], row[128];
    const uint g = tg.x, tok = tg.y, pos = p.pos0 + tok;
    const bool is_q = g < p.hq;
    const uint h = is_q ? g : g - p.hq;
    device const float *xr = x + (ulong)tok * p.in_tok;
    const float v = xr[(is_q ? 0 : p.off_k) + h * 128 + d];
    const float inv = rsqrt(tg_sum(v * v, red, 4, sg, lane) / 128 + p.eps);
    row[d] = v * inv * (is_q ? q_norm : k_norm)[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint j = d % 64;
    const float ang = float(pos) * pow(p.theta, -float(2 * j) / 128.0f), cs = cos(ang), sn = sin(ang);
    const float o = d < 64 ? row[d] * cs - row[d + 64] * sn : row[d] * cs + row[d - 64] * sn;
    if (is_q) {
        q[((ulong)tok * p.hq + h) * 128 + d] = o;
        return;
    }
    const ulong dst = ((ulong)h * p.cap + pos) * 128 + d;
    kc[dst] = half(o);
    vc[dst] = half(xr[p.off_v + h * 128 + d]);
}

struct DspAttnParams {
    uint hq, hkv, lo, hi, cap;
    float scale;
};

kernel void dsp_attn(device const float *q [[buffer(0)]], device const half *kc [[buffer(1)]], device const half *vc [[buffer(2)]],
                     device float *out [[buffer(3)]], constant DspAttnParams &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float st[4][3][130];
    const uint h = tg.x, tok = tg.y, rep = p.hq / p.hkv;
    float4 qv[3], acc[3];
    float m[3], l[3];
    for (uint r = 0; r < rep; r++) {
        qv[r] = ((device const float4 *)(q + ((ulong)tok * p.hq + h * rep + r) * 128))[lane] * p.scale;
        acc[r] = 0, m[r] = -INFINITY, l[r] = 0;
    }
    device const half4 *kb = (device const half4 *)(kc + (ulong)h * p.cap * 128), *vb = (device const half4 *)(vc + (ulong)h * p.cap * 128);
    for (uint j = p.lo + sg; j < p.hi; j += 4) {
        const float4 k = float4(kb[(ulong)j * 32 + lane]), v = float4(vb[(ulong)j * 32 + lane]);
        for (uint r = 0; r < rep; r++) {
            const float s = simd_sum(dot(qv[r], k)), mn = max(m[r], s), c = exp(m[r] - mn), e = exp(s - mn);
            acc[r] = acc[r] * c + v * e;
            l[r] = l[r] * c + e;
            m[r] = mn;
        }
    }
    for (uint r = 0; r < rep; r++) {
        for (uint i = 0; i < 4; i++) st[sg][r][lane * 4 + i] = acc[r][i];
        if (lane == 0) st[sg][r][128] = m[r], st[sg][r][129] = l[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    for (uint r = 0; r < rep; r++) {
        float mx = -INFINITY, den = 0;
        for (uint s = 0; s < 4; s++) mx = max(mx, st[s][r][128]);
        float4 o = 0;
        for (uint s = 0; s < 4; s++) {
            const float c = st[s][r][129] > 0 ? exp(st[s][r][128] - mx) : 0.0f;
            den += st[s][r][129] * c;
            for (uint i = 0; i < 4; i++) o[i] += st[s][r][lane * 4 + i] * c;
        }
        ((device float4 *)(out + ((ulong)tok * p.hq + h * rep + r) * 128))[lane] = o / den;
    }
}

struct DspEmbedParams {
    uint h;
    float eps;
};

kernel void dsp_embed(device const uchar *embed [[buffer(0)]], device const float *tok_norm [[buffer(1)]], device const float *mask [[buffer(2)]],
                      device const uint *tokens [[buffer(3)]], device float *x [[buffer(4)]], constant DspEmbedParams &p [[buffer(5)]],
                      uint tok [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device float *xr = x + (ulong)tok * p.h;
    if (tok > 0) {
        for (uint i = t; i < p.h; i += 256) xr[i] = mask[(ulong)(tok - 1) * p.h + i];
        return;
    }
    device const uchar *row = embed + (ulong)tokens[0] * (p.h / 32 * 34);
    float ss = 0;
    for (uint i = t; i < p.h; i += 256) {
        const float v = float(*(device const half *)(row + i / 32 * 34)) * float(as_type<char>(row[i / 32 * 34 + 2 + i % 32]));
        xr[i] = v;
        ss += v * v;
    }
    const float inv = rsqrt(tg_sum(ss, red, 8, sg, lane) / p.h + p.eps);
    for (uint i = t; i < p.h; i += 256) xr[i] = xr[i] * inv * tok_norm[i];
}

struct DspNormParams {
    uint h, add;
    float eps;
};

kernel void dsp_res_norm(device float *x [[buffer(0)]], device const float *y [[buffer(1)]], device const float *w [[buffer(2)]],
                         device float *out [[buffer(3)]], constant DspNormParams &p [[buffer(4)]], uint tok [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device float *xr = x + (ulong)tok * p.h;
    device const float *yr = y + (ulong)tok * p.h;
    float ss = 0;
    for (uint i = t; i < p.h; i += 256) {
        const float v = p.add ? xr[i] + yr[i] : xr[i];
        if (p.add) xr[i] = v;
        ss += v * v;
    }
    const float inv = rsqrt(tg_sum(ss, red, 8, sg, lane) / p.h + p.eps);
    for (uint i = t; i < p.h; i += 256) out[(ulong)tok * p.h + i] = xr[i] * inv * w[i];
}

kernel void dsp_swiglu(device const float *gu [[buffer(0)]], device float *act [[buffer(1)]], constant uint2 &p [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    const uint ff = p.x, tok = i / ff, j = i % ff;
    if (tok >= p.y) return;
    const float g = gu[(ulong)tok * 2 * ff + j], u = gu[(ulong)tok * 2 * ff + ff + j];
    act[i] = g / (1.0f + exp(-g)) * u;
}

struct DspJointParams {
    uint rank, h, rows, step;
};

kernel void dsp_joint(device const ushort *wj [[buffer(0)]], device const float *bj [[buffer(1)]], device const float *state [[buffer(2)]],
                      device const ushort *w1 [[buffer(3)]], device const uint *tokens [[buffer(4)]], device const float *hidden [[buffer(5)]],
                      device const float *frnn [[buffer(6)]], device float *out [[buffer(7)]], constant DspJointParams &p [[buffer(8)]],
                      uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xin[5120];
    const uint n = 2 * p.rank + 2 * p.h, prev = tokens[p.step - 1];
    for (uint i = t; i < n; i += nsg * 32) {
        float v;
        if (i < p.rank) v = p.step == 1 ? 0.0f : state[i];
        else if (i < 2 * p.rank) v = bf16(w1[(ulong)prev * p.rank + i - p.rank]);
        else if (i < 2 * p.rank + p.h) v = hidden[(ulong)p.step * p.h + i - 2 * p.rank];
        else v = frnn[i - 2 * p.rank - p.h];
        xin[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tg * nsg + sg;
    if (row >= p.rows) return;
    device const ushort4 *w = (device const ushort4 *)(wj + (ulong)row * n);
    float acc = 0;
    for (uint i = lane; i < n / 4; i += 32) {
        const ushort4 u = w[i];
        acc += bf16(u.x) * xin[4 * i] + bf16(u.y) * xin[4 * i + 1] + bf16(u.z) * xin[4 * i + 2] + bf16(u.w) * xin[4 * i + 3];
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc + bj[row];
}

kernel void dsp_state(device const float *j [[buffer(0)]], device float *state [[buffer(1)]], device float *markov [[buffer(2)]],
                      constant uint2 &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const uint r = p.x;
    if (i >= r) return;
    const float gate = 1.0f / (1.0f + exp(-j[i])), cand = tanh(j[r + i]), s = p.y == 1 ? 0.0f : state[i];
    state[i] = cand + gate * (s - cand);
    markov[i] = tanh(j[2 * r + i]);
}

struct DspW2Params {
    uint vocab, rank, row;
    float cap;
};

kernel void dsp_w2(device const ushort *w2 [[buffer(0)]], device const float *b2 [[buffer(1)]], device const float *markov [[buffer(2)]],
                   device const float *base [[buffer(3)]], device float *col [[buffer(4)]], constant DspW2Params &p [[buffer(5)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint v = (tg * nsg + sg) * 4 + lane / 8, li = lane % 8, per = p.rank / 8;
    const uint vr = min(v, p.vocab - 1);
    device const ushort4 *w = (device const ushort4 *)(w2 + (ulong)vr * p.rank + li * per);
    device const float4 *m = (device const float4 *)(markov + li * per);
    float acc = 0;
    for (uint i = 0; i < per / 4; i++) {
        const ushort4 u = w[i];
        const float4 x = m[i];
        acc += bf16(u.x) * x.x + bf16(u.y) * x.y + bf16(u.z) * x.z + bf16(u.w) * x.w;
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (li != 0 || v >= p.vocab) return;
    const float z = base[(ulong)p.row * p.vocab + v] + b2[v] + acc;
    col[v] = p.cap * tanh(z / p.cap);
}
