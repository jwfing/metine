#include <metal_stdlib>
using namespace metal;

kernel void step(device float *x [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    x[gid] += 1.0f;
}
