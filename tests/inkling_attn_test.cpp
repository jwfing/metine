#include "../src/gpu.h"
#include "../src/inkling_gpu.h"
#include "../src/inkling_ref.h"
#include "../src/log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

int main(int argc, char **argv) {
    if (argc != 3) METINE_FAIL("usage: inkling_attn_test <inkling_model> <positions>");
    InklingRef m(argv[1]);
    const InklingConfig &c = m.cfg;
    const uint32_t T = (uint32_t)atoi(argv[2]), D = c.head_dim, Hq = c.heads, Hkv = c.kv_heads, Q = Hq * D, KV = Hkv * D, R = Hq * c.d_rel,
                   KC = c.conv;
    if (D != 128 || Hq != 3 * Hkv || c.d_rel > 32 || T == 0) METINE_FAIL("inkling_attn_test: unsupported sizes");
    Gpu gpu(METINE_METALLIB);
    struct Params {
        uint32_t hq, hkv, pos, lo, cap, n_chunks, ext, d_rel, full, conv;
        uint32_t off_q, off_k, off_v, off_gate, off_r, off_sink, off_kd, off_vd;
        float tau, qk_clip, rel_clip, eps, conv_scale, scale;
    };
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto upload = [&](const std::vector<float> &v) {
        GpuBuf b = gpu.alloc_buffer(v.size() * 4);
        memcpy(b.cpu, v.data(), v.size() * 4);
        return b;
    };
    bool ok = true;
    for (int li : {0, c.block - 1}) {
        const InklingRef::Layer &L = m.layers[li];
        const uint32_t cap = L.full ? T : c.window, n_chunks = (cap + 63) / 64, P = 2 * Q + 2 * KV + R + Hq + 2 * Hkv * KC;
        const uint32_t off_q = 0, off_k = Q, off_v = Q + KV, off_gate = Q + 2 * KV, off_r = 2 * Q + 2 * KV, off_sink = off_r + R, off_kd = off_sink + Hq,
                       off_vd = off_kd + Hkv * KC;
        GpuBuf proj = gpu.alloc_buffer(P * 4), q = gpu.alloc_buffer(Q * 4), r = gpu.alloc_buffer(R * 4), kc = gpu.alloc_buffer((uint64_t)Hkv * cap * D * 2),
               vc = gpu.alloc_buffer((uint64_t)Hkv * cap * D * 2), hk = gpu.alloc_buffer((KC - 1) * KV * 4), hv = gpu.alloc_buffer((KC - 1) * KV * 4),
               part = gpu.alloc_buffer((uint64_t)Hq * n_chunks * (D + 4) * 4), out = gpu.alloc_buffer(Q * 4);
        GpuBuf qs = upload(L.q_scale), rs = upload(L.rel_scale), kw = upload(L.k_conv), vw = upload(L.v_conv), rel = upload(L.rel_proj);
        memset(hk.cpu, 0, hk.bytes);
        memset(hv.cpu, 0, hv.bytes);
        InklingRef::Visit V;
        V.hist[0].assign((size_t)(KC - 1) * KV, 0.0f);
        V.hist[1].assign((size_t)(KC - 1) * KV, 0.0f);
        double worst = 0;
        std::vector<float> all_proj((size_t)T * P), all_want((size_t)T * Q);
        for (uint32_t pos = 0; pos < T; pos++) {
            float *pp = (float *)proj.cpu;
            for (uint32_t i = 0; i < P; i++) pp[i] = nd(rng) * (i >= off_r && i < off_sink ? 3.0f : i >= off_kd ? 0.3f : 1.5f);
            InklingRef::Proj pj;
            pj.q.assign(pp + off_q, pp + off_q + Q);
            pj.k.assign(pp + off_k, pp + off_k + KV);
            pj.v.assign(pp + off_v, pp + off_v + KV);
            pj.gate.assign(pp + off_gate, pp + off_gate + Q);
            pj.r.assign(pp + off_r, pp + off_r + R);
            pj.sink.assign(pp + off_sink, pp + off_sink + Hq);
            if (L.full) {
                pj.kd.assign(pp + off_kd, pp + off_kd + Hkv * KC);
                pj.vd.assign(pp + off_vd, pp + off_vd + Hkv * KC);
            }
            m.pos = (int)pos;
            const std::vector<float> want = m.attend(L, V, pj);
            std::copy(pp, pp + P, all_proj.begin() + (size_t)pos * P);
            std::copy(want.begin(), want.end(), all_want.begin() + (size_t)pos * Q);
            for (size_t i = V.k.size() - KV; i < V.k.size(); i++) V.k[i] = (float)(__fp16)V.k[i], V.v[i] = (float)(__fp16)V.v[i];
            const uint32_t lo = L.full ? 0 : (pos + 1 > (uint32_t)c.window ? pos + 1 - (uint32_t)c.window : 0), used = (pos - lo + 64) / 64;
            const float tau = 1.0f + c.log_alpha * std::log(std::max((float)(pos + 1) / c.log_floor, 1.0f));
            Params p{Hq, Hkv, pos, lo, cap, n_chunks, (uint32_t)(L.full ? c.rel_extent : c.window), (uint32_t)c.d_rel, L.full, KC,
                     off_q, off_k, off_v, off_gate, off_r, off_sink, off_kd, off_vd,
                     tau, c.qk_clip, c.rel_clip, c.eps, 1.0f / std::sqrt((float)((L.full ? 2 : 1) * KC + 1)), 1.0f / std::sqrt((float)D)};
            gpu.begin();
            gpu.dispatch("ink_attn_prep", Hq + Hkv, 1, D, {proj.addr, qs.addr, rs.addr, kw.addr, vw.addr, hk.addr, hv.addr, q.addr, r.addr, kc.addr, vc.addr}, &p,
                         sizeof(p));
            gpu.barrier();
            gpu.dispatch("ink_attn_partial", Hkv, used, 128, {q.addr, r.addr, rel.addr, kc.addr, vc.addr, part.addr}, &p, sizeof(p));
            gpu.barrier();
            gpu.dispatch("ink_attn_combine", Hq, 1, D, {part.addr, proj.addr, out.addr}, &p, sizeof(p));
            gpu.end_and_wait();
            double num = 0, den = 0;
            for (uint32_t i = 0; i < Q; i++) {
                num = std::max(num, (double)std::fabs(((float *)out.cpu)[i] - want[i]));
                den = std::max(den, (double)std::fabs(want[i]));
            }
            worst = std::max(worst, num / den);
        }
        for (int stages = 3; stages <= 6; stages++) {
            gpu.begin();
            for (int n = 0; n < 200; n++) {
                Params p{Hq, Hkv, T - 1, L.full ? 0 : T - (uint32_t)std::min<int>(T, c.window), cap, n_chunks, (uint32_t)(L.full ? c.rel_extent : c.window),
                         (uint32_t)c.d_rel, L.full, KC, off_q, off_k, off_v, off_gate, off_r, off_sink, off_kd, off_vd, 1.0f, c.qk_clip, c.rel_clip, c.eps, 1.0f, 1.0f};
                const uint32_t used = (p.pos - p.lo + 64) / 64;
                gpu.dispatch("ink_attn_prep", Hq + Hkv, 1, D, {proj.addr, qs.addr, rs.addr, kw.addr, vw.addr, hk.addr, hv.addr, q.addr, r.addr, kc.addr, vc.addr},
                             &p, sizeof(p));
                gpu.barrier();
                if (stages % 3 != 1) gpu.dispatch("ink_attn_partial", Hkv, used, 128, {q.addr, r.addr, rel.addr, kc.addr, vc.addr, part.addr}, &p, sizeof(p));
                gpu.barrier();
                if (stages % 3 == 0) gpu.dispatch("ink_attn_combine", Hq, 1, D, {part.addr, proj.addr, out.addr}, &p, sizeof(p));
                gpu.barrier();
            }
            const double t = gpu.end_and_wait();
            if (stages > 3)
                METINE_LOG("layer %d at position %u: %s %.1f us per visit (GPU time)", li, T - 1, stages == 4 ? "prep" : stages == 5 ? "prep + partial" : "prep + partial + combine",
                        t * 1e6 / 200);
        }
        METINE_LOG("layer %d (%s): %u positions, GPU attention vs InklingRef::attend max rel err %.3g", li, L.full ? "full" : "sliding", T, worst);
        const uint32_t TB = 2048, cap_b = ((L.full ? T : c.window + TB) + 31) / 32 * 32;
        GpuBuf pb = gpu.alloc_buffer((uint64_t)TB * P * 4), qb = gpu.alloc_buffer((uint64_t)TB * Q * 4), rb = gpu.alloc_buffer((uint64_t)TB * R * 4),
               kcb = gpu.alloc_buffer((uint64_t)Hkv * cap_b * D * 2), vcb = gpu.alloc_buffer((uint64_t)Hkv * cap_b * D * 2), hkb = gpu.alloc_buffer(hk.bytes),
               hvb = gpu.alloc_buffer(hv.bytes), ob = gpu.alloc_buffer((uint64_t)TB * Q * 4);
        struct {
            uint32_t hq, hkv, pos0, T, cap, window, ext, d_rel, full, conv, in_tok, log;
            uint32_t off_q, off_k, off_v, off_gate, off_r, off_sink, off_kd, off_vd;
            float alpha, floor_n, qk_clip, rel_clip, eps, conv_scale, scale;
        } bp{Hq, Hkv, 0, 0, cap_b, (uint32_t)c.window, (uint32_t)(L.full ? c.rel_extent : c.window), (uint32_t)c.d_rel, L.full, KC, P, 0,
             off_q, off_k, off_v, off_gate, off_r, off_sink, off_kd, off_vd, c.log_alpha, c.log_floor, c.qk_clip, c.rel_clip, c.eps,
             1.0f / std::sqrt((float)((L.full ? 2 : 1) * KC + 1)), 1.0f / std::sqrt((float)D)};
        const uint32_t ext = L.full ? c.rel_extent : c.window;
        std::vector<float> rp((size_t)c.d_rel * (ext + kRelPad), 0.0f);
        for (int d = 0; d < c.d_rel; d++) std::copy(L.rel_proj.begin() + (size_t)d * ext, L.rel_proj.begin() + (size_t)(d + 1) * ext, rp.begin() + (size_t)d * (ext + kRelPad) + 64);
        GpuBuf relp = upload(rp);
        double worst_b = 0;
        for (const uint32_t tb : {TB, 16u}) {
            const bool small = tb <= 16;
            memset(hkb.cpu, 0, hkb.bytes), memset(hvb.cpu, 0, hvb.bytes), memset(kcb.cpu, 0, kcb.bytes), memset(vcb.cpu, 0, vcb.bytes);
            double worst_k = 0;
            for (uint32_t t0 = 0; t0 < T; t0 += tb) {
                bp.pos0 = t0, bp.T = std::min(tb, T - t0);
                memcpy(pb.cpu, all_proj.data() + (size_t)t0 * P, (size_t)bp.T * P * 4);
                gpu.begin();
                gpu.dispatch("ink_attn_prep_b", Hq + Hkv, bp.T, D,
                             {pb.addr, qs.addr, rs.addr, kw.addr, vw.addr, hkb.addr, hvb.addr, qb.addr, rb.addr, kcb.addr, vcb.addr, hkb.addr, hvb.addr}, &bp, sizeof(bp));
                gpu.barrier();
                gpu.dispatch("ink_attn_hist_b", (Hkv * D + 255) / 256, 1, 256, {pb.addr, hkb.addr, hvb.addr, hkb.addr, hvb.addr}, &bp, sizeof(bp));
                if (small) gpu.dispatch("ink_attn_bs", Hkv, bp.T, 128, {qb.addr, rb.addr, rel.addr, kcb.addr, vcb.addr, pb.addr, ob.addr}, &bp, sizeof(bp));
                else gpu.dispatch("ink_attn_b", Hq, (bp.T + 31) / 32, 128, {qb.addr, rb.addr, relp.addr, kcb.addr, vcb.addr, pb.addr, ob.addr}, &bp, sizeof(bp));
                gpu.end_and_wait();
                for (uint32_t t = 0; t < bp.T; t++) {
                    double num = 0, den = 0;
                    for (uint32_t i = 0; i < Q; i++) {
                        const float want = all_want[(size_t)(t0 + t) * Q + i];
                        num = std::max(num, (double)std::fabs(((float *)ob.cpu)[(size_t)t * Q + i] - want));
                        den = std::max(den, (double)std::fabs(want));
                    }
                    worst_k = std::max(worst_k, num / den);
                }
            }
            if (!small) {
                gpu.begin();
                for (int n = 0; n < 10; n++)
                    gpu.dispatch("ink_attn_b", Hq, (bp.T + 31) / 32, 128, {qb.addr, rb.addr, relp.addr, kcb.addr, vcb.addr, pb.addr, ob.addr}, &bp, sizeof(bp));
                METINE_LOG("layer %d: batched attention, %u queries at positions %u-%u: %.2f ms (GPU time)", li, bp.T, bp.pos0, bp.pos0 + bp.T - 1,
                        gpu.end_and_wait() * 1e3 / 10);
            }
            METINE_LOG("layer %d (%s): %u positions in chunks of %u (%s), batched GPU attention vs InklingRef::attend max rel err %.3g", li, L.full ? "full" : "sliding",
                    T, tb, small ? "ink_attn_bs" : "ink_attn_b", worst_k);
            worst_b = std::max(worst_b, worst_k);
        }
        ok = ok && worst < 2e-3 && worst_b < 2e-3;
    }
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
