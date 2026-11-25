#include <metal_stdlib>
using namespace metal;

struct EmbedParams {
    uint k;
    uint slot;
};

kernel void embed_q4(device const uint *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]],
                     device float *x [[buffer(2)]], device const uint *tokens [[buffer(3)]],
                     constant EmbedParams &p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    if (i >= p.k / 8) return;
    uint token = tokens[p.slot + gid.y];
    x += (ulong)gid.y * p.k;
    uint v = w[(ulong)token * (p.k / 8) + i] ^ 0x88888888u;
    float2 s = float2(sb[(ulong)token * (p.k / 64) + i / 8]);
    for (uint j = 0; j < 8; j++) x[i * 8 + j] = s.x * float((v >> (4 * j)) & 15) + s.y;
}
