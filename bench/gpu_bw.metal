#include <metal_stdlib>
using namespace metal;

kernel void read_u4(device const uint4 *src [[buffer(0)]], device uint *out [[buffer(1)]],
                    constant uint &n4 [[buffer(2)]], uint gid [[thread_position_in_grid]],
                    uint gsize [[threads_per_grid]]) {
    uint4 acc = 0;
    for (uint i = gid; i < n4; i += gsize) acc ^= src[i];
    if (all(acc == uint4(0x9e3779b9u))) out[0] = gid;
}

kernel void read_u4_x4(device const uint4 *src [[buffer(0)]], device uint *out [[buffer(1)]],
                       constant uint &n4 [[buffer(2)]], uint gid [[thread_position_in_grid]],
                       uint gsize [[threads_per_grid]]) {
    uint4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    uint i = gid;
    for (; i + 3 * gsize < n4; i += 4 * gsize) {
        a0 ^= src[i];
        a1 ^= src[i + gsize];
        a2 ^= src[i + 2 * gsize];
        a3 ^= src[i + 3 * gsize];
    }
    for (; i < n4; i += gsize) a0 ^= src[i];
    if (all((a0 ^ a1 ^ a2 ^ a3) == uint4(0x9e3779b9u))) out[0] = gid;
}
