#include <metal_stdlib>
using namespace metal;

struct MtpPrepParams {
    uint h;
    float eps;
};

inline float block_sum(float v, threadgroup float *scratch, uint t, uint n) {
    v = simd_sum(v);
    if (t % 32 == 0) scratch[t / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    for (uint i = 0; i < n / 32; i++) s += scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

kernel void mtp_prep(device const float *e [[buffer(0)]], device const float *x [[buffer(1)]],
                     device const float *xw [[buffer(2)]], device const float *enorm [[buffer(3)]],
                     device const float *hnorm [[buffer(4)]], device float *cat [[buffer(5)]],
                     constant MtpPrepParams &p [[buffer(6)]], uint t [[thread_index_in_threadgroup]],
                     uint n [[threads_per_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
    e += (ulong)row * p.h;
    x += (ulong)row * p.h;
    cat += (ulong)row * 2 * p.h;
    threadgroup float scratch[32];
    float se = 0, sx = 0;
    for (uint i = t; i < p.h; i += n) {
        se += e[i] * e[i];
        sx += x[i] * x[i];
    }
    float re = rsqrt(block_sum(se, scratch, t, n) / float(p.h) + p.eps);
    float rx = rsqrt(block_sum(sx, scratch, t, n) / float(p.h) + p.eps);
    float sh = 0;
    for (uint i = t; i < p.h; i += n) {
        float v = x[i] * rx * xw[i];
        sh += v * v;
    }
    float rh = rsqrt(block_sum(sh, scratch, t, n) / float(p.h) + p.eps);
    for (uint i = t; i < p.h; i += n) {
        cat[i] = e[i] * re * enorm[i];
        cat[p.h + i] = x[i] * rx * xw[i] * rh * hnorm[i];
    }
}
