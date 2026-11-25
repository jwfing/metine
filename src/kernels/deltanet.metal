#include <metal_stdlib>
using namespace metal;

constant uint D = 128;

struct DeltaNetParams {
    uint channels;
    uint hk, hv;
    uint z_off, b_off, a_off;
    float eps;
};

inline float group_sum(float v, threadgroup float *scratch, uint tid, uint nthreads) {
    v = simd_sum(v);
    if (tid % 32 == 0) scratch[tid / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint i = 0; i < nthreads / 32; i++) total += scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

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
                           uint h [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                           uint nthreads [[threads_per_threadgroup]]) {
    threadgroup float scratch[32];
    threadgroup float qn[D], kn[D];
    const uint group = p.hv / p.hk, kh = h / group;
    const bool qk_owner = h % group == 0;
    float q = conv_channel(proj, cw, conv_in, conv_out, p.channels, kh * D + t, qk_owner);
    float k = conv_channel(proj, cw, conv_in, conv_out, p.channels, p.hk * D + kh * D + t, qk_owner);
    float v = conv_channel(proj, cw, conv_in, conv_out, p.channels, 2 * p.hk * D + h * D + t, true);
    const float inv2 = 1.0f / float(D), eps2 = 1e-6f * inv2;
    float qs = group_sum(q * q, scratch, t, nthreads), ks = group_sum(k * k, scratch, t, nthreads);
    qn[t] = q * rsqrt(qs / float(D) + eps2) * inv2;
    kn[t] = k * rsqrt(ks / float(D) + eps2) * rsqrt(float(D));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float av = proj[p.a_off + h] + float(dt_bias[h]);
    float sp = max(av, 0.0f) + log(1.0f + exp(-fabs(av)));
    float g = exp(-exp(float(a_log[h])) * sp), beta = 1.0f / (1.0f + exp(-proj[p.b_off + h]));
    device float *S = state + (ulong)h * D * D + t;
    float mem = 0;
    for (uint i = 0; i < D; i++) mem += S[i * D] * g * kn[i];
    float delta = (v - mem) * beta, out = 0;
    for (uint i = 0; i < D; i++) {
        float s = S[i * D] * g + kn[i] * delta;
        S[i * D] = s;
        out += s * qn[i];
    }
    float ys = group_sum(out * out, scratch, t, nthreads);
    float z = proj[p.z_off + h * D + t];
    y[h * D + t] = out * rsqrt(ys / float(D) + p.eps) * float(gnorm[t]) * (z / (1.0f + exp(-z)));
}
