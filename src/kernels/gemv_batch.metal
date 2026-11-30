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

BATCH(6)
BATCH(7)
BATCH(8)

// Batched 4-bit GEMV with the single-token access pattern: 16 bytes per lane per row, weights decoded once for all NB tokens.
template <uint NB, uint MODE, bool NORM>
inline void gemv_q4b(device const uint4 *w, device const bfloat2 *sb, device const float4 *x, device const float4 *nw, device float *y,
                     constant GemvBatchParams &p, uint tg, uint sg, uint nsg, uint lane) {
    constexpr uint RS = MODE == kSwiglu ? 2 : 4, R = MODE == kSwiglu ? 2 * RS : RS;
    const uint out_rows = p.rows, row0 = (tg * nsg + sg) * RS;
    if (row0 >= out_rows) return;
    const uint n = min(RS, out_rows - row0), words4 = p.k / 32, groups = p.k / 64, k4 = p.k / 4;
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
    for (uint c = lane; c < words4; c += 32) {
        uint4 q[R];
        float2 s[R];
        for (uint r = 0; r < R; r++) {
            q[r] = w[(ulong)rows[r] * words4 + c];
            s[r] = float2(sb[(ulong)rows[r] * groups + c / 2]);
        }
        float d[R][NB], xs[NB];
        for (uint b = 0; b < NB; b++) {
            xs[b] = 0;
            for (uint r = 0; r < R; r++) d[r][b] = 0;
        }
        for (uint j = 0; j < 4; j++) {
            float4 n0 = NORM ? nw[c * 8 + 2 * j] : float4(1), n1 = NORM ? nw[c * 8 + 2 * j + 1] : float4(1);
            float4 wa[R], wb[R];
            for (uint r = 0; r < R; r++) {
                const uint v = q[r][j] ^ 0x88888888u;
                wa[r] = float4(v & 15, (v >> 4) & 15, (v >> 8) & 15, (v >> 12) & 15);
                wb[r] = float4((v >> 16) & 15, (v >> 20) & 15, (v >> 24) & 15, v >> 28);
            }
            for (uint b = 0; b < NB; b++) {
                float4 a = x[b * k4 + c * 8 + 2 * j], e = x[b * k4 + c * 8 + 2 * j + 1];
                if (NORM) {
                    sq[b] += dot(a, a) + dot(e, e);
                    a *= n0, e *= n1;
                }
                xs[b] += a.x + a.y + a.z + a.w + e.x + e.y + e.z + e.w;
                for (uint r = 0; r < R; r++) d[r][b] += dot(wa[r], a) + dot(wb[r], e);
            }
        }
        for (uint r = 0; r < R; r++)
            for (uint b = 0; b < NB; b++) acc[r][b] += s[r].x * d[r][b] + s[r].y * xs[b];
    }
    for (uint b = 0; b < NB; b++) {
        const float scale = NORM ? rsqrt(simd_sum(sq[b]) / float(p.k) + p.eps) : 1.0f;
        for (uint r = 0; r < RS; r++) {
            float v = simd_sum(acc[r][b]) * scale;
            if (MODE == kSwiglu) {
                const float u = simd_sum(acc[RS + r][b]) * scale;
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

#define B4_ARGS device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device const float4 *x [[buffer(2)]], device float *y [[buffer(3)]]

template <uint NB> kernel void gemv_q4b_store(B4_ARGS, constant GemvBatchParams &p [[buffer(4)]], BATCH_IDS) {
    gemv_q4b<NB, kStore, false>(w, sb, x, nullptr, y, p, tg, sg, nsg, lane);
}
template <uint NB> kernel void gemv_q4b_add(B4_ARGS, constant GemvBatchParams &p [[buffer(4)]], BATCH_IDS) {
    gemv_q4b<NB, kAdd, false>(w, sb, x, nullptr, y, p, tg, sg, nsg, lane);
}
template <uint NB> kernel void gemv_q4b_norm(B4_ARGS, device const float4 *nw [[buffer(4)]], constant GemvBatchParams &p [[buffer(5)]], BATCH_IDS) {
    gemv_q4b<NB, kStore, true>(w, sb, x, nw, y, p, tg, sg, nsg, lane);
}
template <uint NB> kernel void gemv_q4b_swiglu_norm(B4_ARGS, device const float4 *nw [[buffer(4)]], constant GemvBatchParams &p [[buffer(5)]], BATCH_IDS) {
    gemv_q4b<NB, kSwiglu, true>(w, sb, x, nw, y, p, tg, sg, nsg, lane);
}

#define B4_PLAIN (device const uint4 *, device const bfloat2 *, device const float4 *, device float *, constant GemvBatchParams &, uint, uint, uint, uint)
#define B4_NORM (device const uint4 *, device const bfloat2 *, device const float4 *, device float *, device const float4 *, constant GemvBatchParams &, uint, uint, uint, uint)
#define BATCH4(NB)                                                                                          \
    template [[host_name("gemv_q4b" #NB "_store")]] kernel void gemv_q4b_store<NB> B4_PLAIN;              \
    template [[host_name("gemv_q4b" #NB "_add")]] kernel void gemv_q4b_add<NB> B4_PLAIN;                  \
    template [[host_name("gemv_q4b" #NB "_norm")]] kernel void gemv_q4b_norm<NB> B4_NORM;                 \
    template [[host_name("gemv_q4b" #NB "_swiglu_norm")]] kernel void gemv_q4b_swiglu_norm<NB> B4_NORM;

BATCH4(2)
