#include <metal_stdlib>
using namespace metal;

kernel void copy_bytes(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                       constant uint &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[gid];
}
