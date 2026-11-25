#include <metal_stdlib>
using namespace metal;

struct NormParams {
    uint n;
    float eps;
};

kernel void rms_norm_f32_bf16w(device const float *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],
                               device float *y [[buffer(2)]], constant NormParams &p [[buffer(3)]],
                               uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint nthreads [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[32];
    device const float *xr = x + (ulong)row * p.n;
    float ss = 0;
    for (uint i = tid; i < p.n; i += nthreads) ss += xr[i] * xr[i];
    ss = simd_sum(ss);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = lane < (nthreads + 31) / 32 ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(partial[0] / (float)p.n + p.eps);
    device float *yr = y + (ulong)row * p.n;
    for (uint i = tid; i < p.n; i += nthreads) yr[i] = xr[i] * inv * (float)w[i];
}
