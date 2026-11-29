#include <metal_stdlib>
using namespace metal;

#include "conv.h"

struct MixParams {
    uint h, n, nq, layers, tmax;
    uint idx[8];
};

kernel void ink_mix(device const float *slots [[buffer(0)]], device const float *queries [[buffer(1)]], device float *out [[buffer(2)]],
                    constant MixParams &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint2 ngrid [[threadgroups_per_grid]],
                    uint t [[thread_index_in_threadgroup]], uint2 ntg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[32][16];
    const uint nt = ntg.x, ns = ngrid.x / p.nq, qn = tg.x / ns, slice = (p.h + ns - 1) / ns;
    const uint tok = tg.y / p.layers, l = tg.y % p.layers;
    const ulong qi = (ulong)(l * p.nq + qn) * p.h, oi = (ulong)((tok * p.layers + l) * p.nq + qn) * p.h;
    device const float *q = queries + qi;
    float ss[8], dq[8];
    for (uint s = 0; s < 8; s++) ss[s] = 0, dq[s] = 0;
    for (uint i = t; i < p.h; i += nt) {
        const float qv = q[i];
        for (uint s = 0; s < p.n; s++) {
            const float x = slots[((ulong)p.idx[s] * p.tmax + tok) * p.h + i];
            ss[s] += x * x;
            dq[s] += x * qv;
        }
    }
    for (uint s = 0; s < p.n; s++) {
        const float a = simd_sum(ss[s]), b = simd_sum(dq[s]);
        if (lane == 0) red[sg][s] = a, red[sg][8 + s] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv[8], w[8], mx = -INFINITY, sum = 0;
    for (uint s = 0; s < p.n; s++) {
        float a = 0, b = 0;
        for (uint g = 0; g < nt / 32; g++) a += red[g][s], b += red[g][8 + s];
        inv[s] = rsqrt(a / p.h + 1e-6f);
        w[s] = b * inv[s] * rsqrt((float)p.h);
        mx = max(mx, w[s]);
    }
    for (uint s = 0; s < p.n; s++) sum += w[s] = exp(w[s] - mx);
    for (uint i = tg.x % ns * slice + t; i < min(p.h, (tg.x % ns + 1) * slice); i += nt) {
        float o = 0;
        for (uint s = 0; s < p.n; s++) o += w[s] / sum * inv[s] * slots[((ulong)p.idx[s] * p.tmax + tok) * p.h + i];
        out[oi + i] = o;
    }
}

struct CtrlParams {
    uint h, rank, nc, x_stride, msg0, x_tok, m_tok;
};

kernel void ink_ctrl_down(device const float *w0 [[buffer(0)]], device const float *w1 [[buffer(1)]], device const float *w2 [[buffer(2)]],
                          device const float *x [[buffer(3)]], device const float *msgs [[buffer(4)]], device float *z [[buffer(5)]],
                          constant CtrlParams &p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x * nsg + sg, c = row / p.rank, r = row % p.rank, t = tg.y;
    if (c >= p.nc) return;
    device const float4 *w = (device const float4 *)((c == 0 ? w0 : c == 1 ? w1 : w2) + (ulong)r * 2 * p.h);
    device const float4 *xv = (device const float4 *)(x + (ulong)t * p.x_tok + c * p.x_stride);
    device const float4 *mv = (device const float4 *)(msgs + ((ulong)t * p.m_tok + p.msg0 + c) * p.h);
    float sx = 0, sm = 0, dx = 0, dm = 0;
    for (uint i = lane; i < p.h / 4; i += 32) {
        const float4 a = xv[i], b = mv[i];
        sx += dot(a, a), sm += dot(b, b), dx += dot(w[i], a), dm += dot(w[p.h / 4 + i], b);
    }
    sx = simd_sum(sx), sm = simd_sum(sm), dx = simd_sum(dx), dm = simd_sum(dm);
    if (lane == 0) z[t * p.nc * p.rank + row] = dx * rsqrt(sx / p.h + 1e-6f) + dm * rsqrt(sm / p.h + 1e-6f);
}

kernel void ink_ctrl_apply(device const float *f0 [[buffer(0)]], device const float *f1 [[buffer(1)]], device const float *f2 [[buffer(2)]],
                           device const float *g0 [[buffer(3)]], device const float *g1 [[buffer(4)]], device const float *g2 [[buffer(5)]],
                           device const float *x [[buffer(6)]], device const float *msgs [[buffer(7)]], device const float *z [[buffer(8)]],
                           device float *out [[buffer(9)]], constant CtrlParams &p [[buffer(10)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, c = gid.y % p.nc, t = gid.y / p.nc;
    if (i >= p.h) return;
    device const float4 *f = (device const float4 *)((c == 0 ? f0 : c == 1 ? f1 : f2) + (ulong)i * p.rank);
    device const float4 *g = (device const float4 *)((c == 0 ? g0 : c == 1 ? g1 : g2) + (ulong)i * p.rank);
    device const float4 *zv = (device const float4 *)(z + (t * p.nc + c) * p.rank);
    float a = 0, b = 0;
    for (uint k = 0; k < p.rank / 4; k++) a += dot(f[k], zv[k]), b += dot(g[k], zv[k]);
    out[((ulong)t * p.nc + c) * p.h + i] = (1.0f - tanh(a)) * x[(ulong)t * p.x_tok + c * p.x_stride + i] + tanh(b) * msgs[((ulong)t * p.m_tok + p.msg0 + c) * p.h + i];
}

struct Q8Params {
    uint k, rows, nseg, mode;
    uint seg_end[4], seg_w[4], seg_row0[4], seg_in[4], seg_norm[4];
    float eps, cap, conv_scale;
    uint conv, block_start;
};

kernel void ink_q8(device const uchar *w0 [[buffer(0)]], device const uchar *w1 [[buffer(1)]], device const uchar *w2 [[buffer(2)]],
                   device const float *in [[buffer(3)]], device const float *n0 [[buffer(4)]], device const float *n1 [[buffer(5)]],
                   device const float *n2 [[buffer(6)]], device float *out [[buffer(7)]], device const float *cw [[buffer(8)]], device float *hist [[buffer(9)]],
                   device const float *h_in [[buffer(10)]], device float *blk [[buffer(11)]], constant Q8Params &p [[buffer(12)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 xs[1728];
    threadgroup float red[3][8];
    const uint t = sg * 32 + lane;
    uint nin = 0, norm_of[3] = {3, 3, 3};
    for (uint s = 0; s < p.nseg; s++) nin = max(nin, p.seg_in[s] + 1), norm_of[p.seg_in[s]] = p.seg_norm[s];
    for (uint j = 0; j < nin; j++) {
        const uint ni = norm_of[j];
        device const float4 *xv = (device const float4 *)(in + (ulong)j * p.k), *nv = (device const float4 *)(ni == 0 ? n0 : ni == 1 ? n1 : n2);
        float sq = 0;
        for (uint i = t; i < p.k / 4; i += nsg * 32) {
            const float4 xi = xv[i];
            sq += dot(xi, xi);
            xs[j * (p.k / 4) + i] = ni < 3 ? xi * nv[i] : xi;
        }
        sq = simd_sum(sq);
        if (lane == 0) red[j][sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row0 = (tg * nsg + sg) * 4;
    if (row0 >= p.rows) return;
    const uint row = min(row0 + lane / 8, p.rows - 1), li = lane % 8;
    uint seg = 0;
    while (seg + 1 < p.nseg && row >= p.seg_end[seg]) seg++;
    const uint wi = p.seg_w[seg], ni = p.seg_norm[seg], xi_ = p.seg_in[seg];
    device const uchar *w = (wi == 0 ? w0 : wi == 1 ? w1 : w2) + (ulong)(row - (seg ? p.seg_end[seg - 1] : 0) + p.seg_row0[seg]) * (p.k / 32 * 34);
    threadgroup const float4 *x = xs + xi_ * (p.k / 4);
    float acc = 0;
    for (uint b = li; b < p.k / 32; b += 8) {
        device const uchar *q = w + b * 34;
        const float d = float(*(device const half *)q);
        device const ushort *qs = (device const ushort *)(q + 2);
        float s = 0;
        for (uint i = 0; i < 8; i++) {
            const char2 a = as_type<char2>(qs[2 * i]), c = as_type<char2>(qs[2 * i + 1]);
            s += dot(float4(a.x, a.y, c.x, c.y), x[b * 8 + i]);
        }
        acc += d * s;
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (li != 0 || row0 + lane / 8 >= p.rows) return;
    float tot = 0;
    for (uint g = 0; g < nsg; g++) tot += red[xi_][g];
    const float y = ni < 3 ? acc * rsqrt(tot / p.k + p.eps) : acc;
    if (p.mode == 0) {
        out[row] = y;
    } else if (p.mode == 1) {
        const float c = conv_apply(y, cw, hist, row, p.rows, p.conv, nullptr, p.conv_scale), hv = h_in[row];
        if (p.block_start) blk[row] = hv;
        out[row] = p.block_start ? c : hv + c;
    } else {
        out[row] = precise::tanh(y / p.cap) * p.cap;
    }
}

kernel void ink_rmsnorm(device const float *xin [[buffer(0)]], device const float *w [[buffer(1)]], device float *oin [[buffer(2)]],
                        constant float2 &p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[32];
    const uint h = (uint)p.x;
    device const float *x = xin + (ulong)row * h;
    device float *out = oin + (ulong)row * h;
    float ss = 0;
    for (uint i = t; i < h; i += nt) ss += x[i] * x[i];
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint g = 0; g < nt / 32; g++) tot += red[g];
    const float inv = rsqrt(tot / h + p.y);
    for (uint i = t; i < h; i += nt) out[i] = x[i] * inv * w[i];
}

kernel void ink_copy(device const float4 *src [[buffer(0)]], device float4 *dst [[buffer(1)]], constant uint &n4 [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n4) dst[i] = src[i];
}

struct SoftcapParams {
    float cap;
    uint n;
};

kernel void ink_softcap(device float *x [[buffer(0)]], constant SoftcapParams &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) x[i] = precise::tanh(x[i] / p.cap) * p.cap;
}
