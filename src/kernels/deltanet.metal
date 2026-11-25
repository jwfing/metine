#include <metal_stdlib>
using namespace metal;

constant uint D = 128;

struct DeltaNetParams {
    uint channels;
    uint hk, hv;
    uint z_off, b_off, a_off;
    float eps;
};

constant uint PARTS = 4;
constant uint SEG = D / PARTS;

inline float conv_channel(device const float *proj, device const bfloat *w, device const float *sin, device float *sout,
                          uint channels, uint c, bool write) {
    float x = proj[c], s0 = sin[c], s1 = sin[channels + c], s2 = sin[2 * channels + c];
    float acc = float(w[c * 4 + 0]) * s0 + float(w[c * 4 + 1]) * s1 + float(w[c * 4 + 2]) * s2 + float(w[c * 4 + 3]) * x;
    if (write) {
        sout[c] = s1;
        sout[channels + c] = s2;
        sout[2 * channels + c] = x;
    }
    return acc / (1.0f + exp(-acc));
}

kernel void deltanet_fused(device const float *proj [[buffer(0)]], device const bfloat *cw [[buffer(1)]],
                           device const float *conv_in [[buffer(2)]], device float *conv_out [[buffer(3)]],
                           device const bfloat *a_log [[buffer(4)]], device const bfloat *dt_bias [[buffer(5)]],
                           device const bfloat *gnorm [[buffer(6)]], device float *state [[buffer(7)]],
                           device float *y [[buffer(8)]], constant DeltaNetParams &p [[buffer(9)]],
                           uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float qn[D], kn[D], vv[D], red[PARTS][D], scratch[PARTS][D / 32];
    const uint group = p.hv / p.hk, kh = h / group, dv = tid % D, part = tid / D;
    const bool qk_owner = h % group == 0;
    float c = 0;
    if (part == 0) c = conv_channel(proj, cw, conv_in, conv_out, p.channels, kh * D + dv, qk_owner);
    else if (part == 1) c = conv_channel(proj, cw, conv_in, conv_out, p.channels, p.hk * D + kh * D + dv, qk_owner);
    else if (part == 2) c = conv_channel(proj, cw, conv_in, conv_out, p.channels, 2 * p.hk * D + h * D + dv, true);
    float sq = simd_sum(c * c);
    if (tid % 32 == 0) scratch[part][dv / 32] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = scratch[part][0] + scratch[part][1] + scratch[part][2] + scratch[part][3];
    if (part == 0) qn[dv] = c * rsqrt(ss / float(D) + 1e-6f / float(D)) / float(D);
    else if (part == 1) kn[dv] = c * rsqrt(ss / float(D) + 1e-6f / float(D)) * rsqrt(float(D));
    else if (part == 2) vv[dv] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float av = proj[p.a_off + h] + float(dt_bias[h]);
    float sp = max(av, 0.0f) + log(1.0f + exp(-fabs(av)));
    float g = exp(-exp(float(a_log[h])) * sp), beta = 1.0f / (1.0f + exp(-proj[p.b_off + h]));
    device float *S = state + (ulong)h * D * D + (ulong)part * SEG * D + dv;
    float s[SEG];
    float mem = 0;
    for (uint i = 0; i < SEG; i++) {
        s[i] = S[i * D] * g;
        mem += s[i] * kn[part * SEG + i];
    }
    red[part][dv] = mem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float delta = (vv[dv] - (red[0][dv] + red[1][dv] + red[2][dv] + red[3][dv])) * beta, out = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < SEG; i++) {
        s[i] += kn[part * SEG + i] * delta;
        S[i * D] = s[i];
        out += s[i] * qn[part * SEG + i];
    }
    red[part][dv] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = red[0][dv] + red[1][dv] + red[2][dv] + red[3][dv];
    float os = simd_sum(o * o);
    if (tid % 32 == 0) scratch[part][dv / 32] = os;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) {
        float ys = scratch[0][0] + scratch[0][1] + scratch[0][2] + scratch[0][3];
        float z = proj[p.z_off + h * D + dv];
        y[h * D + dv] = o * rsqrt(ys / float(D) + p.eps) * float(gnorm[dv]) * (z / (1.0f + exp(-z)));
    }
}
