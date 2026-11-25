#include <metal_stdlib>
using namespace metal;

struct EmbedParams {
    uint k;
    uint token;
};

kernel void embed_q4(device const uint *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]],
                     device float *x [[buffer(2)]], constant EmbedParams &p [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= p.k / 8) return;
    uint v = w[(ulong)p.token * (p.k / 8) + i];
    float2 s = float2(sb[(ulong)p.token * (p.k / 64) + i / 8]);
    for (uint j = 0; j < 8; j++) x[i * 8 + j] = s.x * float((v >> (4 * j)) & 15) + s.y;
}
