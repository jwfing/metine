#include <metal_stdlib>
using namespace metal;

struct GemvBatchParams {
    uint rows;
    uint k;
    float eps;
};

enum BatchMode : uint { kStore = 0, kAdd = 1, kSwiglu = 2 };

template <uint NB, uint MODE, bool NORM>
inline void gemv_q4_batch(device const uint *w, device const bfloat2 *sb, device const float4 *x, device const float4 *nw,
                          device float *y, constant GemvBatchParams &p, uint tg, uint sg, uint nsg, uint lane) {
    constexpr uint RS = NB == 4 ? 2 : 4, R = MODE == kSwiglu ? 2 * RS : RS;
    const uint out_rows = p.rows, row0 = (tg * nsg + sg) * RS;
    if (row0 >= out_rows) return;
    const uint n = min(RS, out_rows - row0), words = p.k / 8, groups = p.k / 64, k4 = p.k / 4;
    uint rows[R];
    for (uint r = 0; r < RS; r++) {
        rows[r] = row0 + min(r, n - 1);
        if (MODE == kSwiglu) rows[RS + r] = out_rows + rows[r];
    }
    float acc[R][NB], sq[NB];
    for (uint b = 0; b < NB; b++) {
        sq[b] = 0;
        for (uint r = 0; r < R; r++) acc[r][b] = 0;
    }
    for (uint c = lane; c < words; c += 32) {
        float4 xa[NB], xb[NB];
        float4 n0 = NORM ? nw[2 * c] : float4(1), n1 = NORM ? nw[2 * c + 1] : float4(1);
        for (uint b = 0; b < NB; b++) {
            xa[b] = x[b * k4 + 2 * c];
            xb[b] = x[b * k4 + 2 * c + 1];
            if (NORM) {
                sq[b] += dot(xa[b], xa[b]) + dot(xb[b], xb[b]);
                xa[b] *= n0;
                xb[b] *= n1;
            }
        }
        for (uint r = 0; r < R; r++) {
            uint v = w[(ulong)rows[r] * words + c] ^ 0x88888888u;
            float2 s = float2(sb[(ulong)rows[r] * groups + c / 8]);
            float4 w0 = s.x * float4(v & 15, (v >> 4) & 15, (v >> 8) & 15, (v >> 12) & 15) + s.y;
            float4 w1 = s.x * float4((v >> 16) & 15, (v >> 20) & 15, (v >> 24) & 15, v >> 28) + s.y;
            for (uint b = 0; b < NB; b++) acc[r][b] += dot(w0, xa[b]) + dot(w1, xb[b]);
        }
    }
    for (uint b = 0; b < NB; b++) {
        float scale = NORM ? rsqrt(simd_sum(sq[b]) / float(p.k) + p.eps) : 1.0f;
        for (uint r = 0; r < RS; r++) {
            float v = simd_sum(acc[r][b]) * scale;
            if (MODE == kSwiglu) {
                float u = simd_sum(acc[RS + r][b]) * scale;
                v = v / (1.0f + exp(-v)) * u;
            }
            if (lane == r && r < n) {
                device float *dst = y + (ulong)b * out_rows + row0 + r;
                if (MODE == kAdd) *dst += v;
                else *dst = v;
            }
        }
    }
}

#define BATCH_ARGS                                                                                              \
    device const uint *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]],                                \
        device const float4 *x [[buffer(2)]], device float *y [[buffer(3)]]
#define BATCH_IDS                                                                                               \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                      \
        uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]

template <uint NB> kernel void gemv_q4_batch_store(BATCH_ARGS, constant GemvBatchParams &p [[buffer(4)]], BATCH_IDS) {
    gemv_q4_batch<NB, kStore, false>(w, sb, x, nullptr, y, p, tg, sg, nsg, lane);
}

template <uint NB> kernel void gemv_q4_batch_add(BATCH_ARGS, constant GemvBatchParams &p [[buffer(4)]], BATCH_IDS) {
    gemv_q4_batch<NB, kAdd, false>(w, sb, x, nullptr, y, p, tg, sg, nsg, lane);
}

template <uint NB>
kernel void gemv_q4_batch_norm(BATCH_ARGS, device const float4 *nw [[buffer(4)]], constant GemvBatchParams &p [[buffer(5)]],
                               BATCH_IDS) {
    gemv_q4_batch<NB, kStore, true>(w, sb, x, nw, y, p, tg, sg, nsg, lane);
}

template <uint NB>
kernel void gemv_q4_batch_swiglu_norm(BATCH_ARGS, device const float4 *nw [[buffer(4)]],
                                      constant GemvBatchParams &p [[buffer(5)]], BATCH_IDS) {
    gemv_q4_batch<NB, kSwiglu, true>(w, sb, x, nw, y, p, tg, sg, nsg, lane);
}

#define PLAIN_SIG (device const uint *, device const bfloat2 *, device const float4 *, device float *, constant GemvBatchParams &, uint, uint, uint, uint)
#define NORM_SIG (device const uint *, device const bfloat2 *, device const float4 *, device float *, device const float4 *, constant GemvBatchParams &, uint, uint, uint, uint)
#define BATCH(NB)                                                                                               \
    template [[host_name("gemv_q4_batch" #NB "_store")]] kernel void gemv_q4_batch_store<NB> PLAIN_SIG;    \
    template [[host_name("gemv_q4_batch" #NB "_add")]] kernel void gemv_q4_batch_add<NB> PLAIN_SIG;        \
    template [[host_name("gemv_q4_batch" #NB "_norm")]] kernel void gemv_q4_batch_norm<NB> NORM_SIG;       \
    template [[host_name("gemv_q4_batch" #NB "_swiglu_norm")]] kernel void gemv_q4_batch_swiglu_norm<NB> NORM_SIG;

BATCH(2)
BATCH(3)
BATCH(4)
BATCH(5)
BATCH(6)
BATCH(7)
BATCH(8)
