#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// DSpine draft (5 Qwen3 layers, 32 q / 8 kv heads of 128) and its code bridge. Rows are the T positions of one draft block.
constant uint SHD = 128;

struct SpnCapture {
    uint h, row_stride, slot;
};

kernel void spn_capture(device const float *x [[buffer(0)]], device float *cap [[buffer(1)]], constant SpnCapture &p [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    cap[(ulong)gid.y * p.row_stride + p.slot * p.h + gid.x] = x[(ulong)gid.y * p.h + gid.x];
}

struct SpnPrep {
    uint hq, hkv, pos0, max_ctx, stride, koff, voff;
    float eps, theta;
};

// Per-head RMSNorm and full RoPE. Heads below hq are queries (written to q, row-major [row][head][d]); the rest are kv heads written to the cache.
kernel void spn_prep(device const float *in [[buffer(0)]], device const float *q_norm [[buffer(1)]], device const float *k_norm [[buffer(2)]],
                     device float *q [[buffer(3)]], device half *kc [[buffer(4)]], device half *vc [[buffer(5)]], constant SpnPrep &p [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[4], row[SHD];
    const bool is_q = tg.x < p.hq;
    const uint kvh = tg.x - p.hq, pos = p.pos0 + tg.y;
    in += (ulong)tg.y * p.stride;
    float x = is_q ? in[tg.x * SHD + t] : in[p.koff + kvh * SHD + t];
    const float ss = simd_sum(x * x);
    if (t % 32 == 0) scratch[t / 32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = scratch[0] + scratch[1] + scratch[2] + scratch[3];
    x = x * rsqrt(total / float(SHD) + p.eps) * (is_q ? q_norm[t] : k_norm[t]);
    row[t] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = t % (SHD / 2);
    const float ang = float(pos) * pow(p.theta, -float(2 * i) / float(SHD)), cs = cos(ang), sn = sin(ang);
    x = t < SHD / 2 ? row[t] * cs - row[t + SHD / 2] * sn : row[t - SHD / 2] * sn + row[t] * cs;
    if (is_q) {
        q[((ulong)tg.y * p.hq + tg.x) * SHD + t] = x;
    } else {
        const ulong base = ((ulong)kvh * p.max_ctx + pos) * SHD + t;
        kc[base] = half(x);
        vc[base] = half(in[p.voff + kvh * SHD + t]);
    }
}

struct SpnAttn {
    uint hq, hkv, pos0, rows, max_ctx, window;
    float scale;
};

// One threadgroup per q head, all block rows: keys from the sliding window up to the row's own position.
kernel void spn_attn(device const float *q [[buffer(0)]], device const half *kc [[buffer(1)]], device const half *vc [[buffer(2)]],
                     device float *out [[buffer(3)]], constant SpnAttn &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    using ext = dextents<int32_t, 2>;
    constexpr uint BQ = 16, BK = 128, TPR = 128 / BQ, CPT = BK / TPR, SS = BK + 1, PS = BK + 8;
    threadgroup float ss[BQ * SS], ms[BQ], ls[BQ], cs[BQ];
    threadgroup half ps[BQ * PS], qh[BQ * SHD];
    const uint h = tg.x, kvh = h / (p.hq / p.hkv), n = p.rows, pos_hi = p.pos0 + n - 1;
    const uint lo = p.pos0 + 1 > p.window ? (p.pos0 + 1 - p.window) / BK * BK : 0;
    if (tid < BQ) ms[tid] = -1e30f, ls[tid] = 0.0f;
    for (uint i = tid; i < BQ * SHD / 4; i += 128) {
        const uint r = i / (SHD / 4), c4 = i % (SHD / 4);
        ((threadgroup half4 *)qh)[i] = r < n ? half4(((device const float4 *)(q + ((ulong)r * p.hq + h) * SHD))[c4]) : half4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup half, ext, tensor_inline> Q(qh, ext(SHD, int(BQ)), array<int, 2>{1, int(SHD)});
    tensor<device half, ext, tensor_inline> K((device half *)kc + (ulong)kvh * p.max_ctx * SHD, ext(SHD, int(p.max_ctx)), array<int, 2>{1, int(SHD)});
    tensor<device half, ext, tensor_inline> V((device half *)vc + (ulong)kvh * p.max_ctx * SHD, ext(SHD, int(p.max_ctx)), array<int, 2>{1, int(SHD)});
    tensor<threadgroup half, ext, tensor_inline> P(ps, ext(int(BK), int(BQ)), array<int, 2>{1, int(PS)});
    constexpr auto d1 = matmul2d_descriptor(BQ, BK, SHD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d2 = matmul2d_descriptor(BQ, SHD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d1, execution_simdgroups<4>> op1;
    matmul2d<d2, execution_simdgroups<4>> op2;
    auto qa = Q.slice(0, 0);
    auto v0 = V.slice(0, 0);
    auto o = op2.template get_destination_cooperative_tensor<decltype(P), decltype(v0), float>();
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i)
        if (o.is_valid_element(i)) o[i] = 0;
    for (uint kb = lo; kb <= pos_hi; kb += BK) {
        auto kt = K.slice(0, kb);
        auto sc = op1.template get_destination_cooperative_tensor<decltype(qa), decltype(kt), float>();
        op1.run(qa, kt, sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint16_t i = 0; i < sc.get_capacity(); ++i) {
            if (!sc.is_valid_element(i)) continue;
            const auto idx = sc.get_multidimensional_index(i);
            const uint c = idx[0], r = idx[1], kp = kb + c, qp = p.pos0 + r;
            ss[r * SS + c] = r >= n || kp > qp || kp + p.window <= qp ? -INFINITY : sc[i] * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint r = tid / TPR, c0 = tid % TPR * CPT;
            float v[CPT], mx = -INFINITY, sum = 0;
            for (uint j = 0; j < CPT; j++) v[j] = ss[r * SS + c0 + j], mx = max(mx, v[j]);
            for (uint s = 1; s < TPR; s *= 2) mx = max(mx, simd_shuffle_xor(mx, s));
            const float m = ms[r], mn = max(m, mx);
            for (uint j = 0; j < CPT; j++) v[j] = exp(v[j] - mn), sum += v[j];
            for (uint j = 0; j < CPT; j += 4) *(threadgroup half4 *)(ps + r * PS + c0 + j) = half4(v[j], v[j + 1], v[j + 2], v[j + 3]);
            for (uint s = 1; s < TPR; s *= 2) sum += simd_shuffle_xor(sum, s);
            if (c0 == 0) {
                const float c = exp(m - mn);
                cs[r] = c, ls[r] = ls[r] * c + sum, ms[r] = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint16_t i = 0; i < o.get_capacity(); ++i)
            if (o.is_valid_element(i)) o[i] *= cs[o.get_multidimensional_index(i)[1]];
        auto vt = V.slice(0, kb);
        op2.run(P, vt, o);
    }
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (!o.is_valid_element(i)) continue;
        const auto idx = o.get_multidimensional_index(i);
        const uint col = idx[0], r = idx[1];
        if (r < n) out[((ulong)r * p.hq + h) * SHD + col] = o[i] / ls[r];
    }
}

struct SpnMm {
    uint rows, n, k, lda, ldc;
};

// c[r][j] = sum_k a[r][k] * b[j][k] for up to 16 rows: fp32 a, bf16 b; 8 simdgroups x 4 output columns per threadgroup.
kernel void spn_mm(device const float *a [[buffer(0)]], device const bfloat *b [[buffer(1)]], device float *c [[buffer(2)]],
                   constant SpnMm &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BK = 256, R = 4, M = 16;
    threadgroup float at[M * BK];
    const uint j0 = tg * 32 + sg * R;
    float acc[R][M];
    for (uint r = 0; r < R; r++)
        for (uint m = 0; m < M; m++) acc[r][m] = 0;
    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < p.rows * BK; i += 256) at[i] = a[(ulong)(i / BK) * p.lda + k0 + i % BK];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < R; r++) {
            const uint j = min(j0 + r, p.n - 1);
            device const bfloat4 *bp = (device const bfloat4 *)(b + (ulong)j * p.k + k0 + lane * 8);
            const float4 w0 = float4(bp[0]), w1 = float4(bp[1]);
            for (uint m = 0; m < M; m++) {
                if (m >= p.rows) break;
                threadgroup const float4 *x = (threadgroup const float4 *)(at + m * BK + lane * 8);
                acc[r][m] += dot(w0, x[0]) + dot(w1, x[1]);
            }
        }
    }
    for (uint r = 0; r < R; r++)
        for (uint m = 0; m < M; m++) {
            if (m >= p.rows) break;
            const float s = simd_sum(acc[r][m]);
            if (lane == 0 && j0 + r < p.n) c[(ulong)m * p.ldc + j0 + r] = s;
        }
}

struct SpnRms {
    uint h, copy;
};

// rms of each block row (as the bridge reads it); the last layer also keeps the raw row for the refinement tail.
kernel void spn_rms(device const float *x [[buffer(0)]], device float *rms [[buffer(1)]], device float *raw [[buffer(2)]],
                    constant SpnRms &p [[buffer(3)]], uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    x += (ulong)g * p.h;
    float s = 0;
    for (uint i = t; i < p.h; i += 256) {
        const float v = x[i];
        s += v * v;
        if (p.copy) raw[(ulong)g * p.h + i] = v;
    }
    s = simd_sum(s);
    if (t % 32 == 0) scratch[t / 32] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float total = 0;
        for (uint i = 0; i < 8; i++) total += scratch[i];
        rms[g] = sqrt(max(total / float(p.h), 1.17549435e-38f));
    }
}

struct SpnCode {
    uint c, anchor;
    float eps;
};

// codes = sqrt(C) * unit(proj / (rms + eps)); row 0 takes the anchor token's codebook row.
kernel void spn_code(device const float *proj [[buffer(0)]], device const float *rms [[buffer(1)]], device const bfloat *codebook [[buffer(2)]],
                     device float *codes [[buffer(3)]], constant SpnCode &p [[buffer(4)]], uint g [[threadgroup_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    const float sqrt_c = sqrt(float(p.c));
    if (g == 0) {
        for (uint i = t; i < p.c; i += 256) codes[i] = sqrt_c * float(codebook[(ulong)p.anchor * p.c + i]);
        return;
    }
    const float inv = 1.0f / (rms[g] + p.eps);
    float s = 0;
    for (uint i = t; i < p.c; i += 256) {
        const float v = proj[(ulong)g * p.c + i] * inv;
        s += v * v;
    }
    s = simd_sum(s);
    if (t % 32 == 0) scratch[t / 32] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint i = 0; i < 8; i++) total += scratch[i];
    const float scale = sqrt_c * inv / (sqrt(total) + p.eps);
    for (uint i = t; i < p.c; i += 256) codes[(ulong)g * p.c + i] = proj[(ulong)g * p.c + i] * scale;
}

// message[t] = sigmoid(q[t] + s[t-1] + bias) * v[t-1], zero for row 0; packed rows are [q | s | v], each rank wide.
kernel void spn_msg(device const float *pk [[buffer(0)]], device const float *bias [[buffer(1)]], device float *msg [[buffer(2)]],
                    constant uint &rank [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint r = gid.x, t = gid.y;
    if (t == 0) {
        msg[r] = 0;
        return;
    }
    device const float *cur = pk + (ulong)t * 3 * rank, *prev = cur - 3 * rank;
    msg[(ulong)t * rank + r] = prev[2 * rank + r] / (1.0f + exp(-(cur[r] + prev[rank + r] + bias[r])));
}

kernel void spn_write(device float *x [[buffer(0)]], device const float *rms [[buffer(1)]], device const float *delta [[buffer(2)]],
                      constant uint &h [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.y == 0) return;
    const ulong i = (ulong)gid.y * h + gid.x;
    x[i] += rms[gid.y] * delta[i];
}
