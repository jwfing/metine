#include "../src/gpu.h"
#include "../src/log.h"

#include <algorithm>
#include <cstdio>
#include <random>

int main() {
    Gpu gpu(METINE_METALLIB);
    struct Shape {
        const char *name;
        int m, n, k;
        double peak;
    } shapes[] = {
        {"qwen ffn_up M=512", 512, 17408, 5120, 42.8},       {"qwen ffn_up M=2048", 2048, 17408, 5120, 41.4},
        {"qwen ffn_down M=2048", 2048, 5120, 17408, 38.0},   {"qwen deltanet_in M=2048", 2048, 10240, 5120, 41.5},
        {"qwen attn_q M=2048", 2048, 6144, 5120, 41.0},
    };
    std::mt19937 rng(3);
    printf("| shape | M | N | K | TOPS | T0.3 int8×int4 peak | ratio |\n|---|---|---|---|---|---|---|\n");
    for (const Shape &s : shapes) {
        const int g = s.k / 64;
        GpuBuf a = gpu.alloc_buffer((uint64_t)s.m * s.k), as = gpu.alloc_buffer((uint64_t)s.m * g * 8),
               w = gpu.alloc_buffer((uint64_t)s.n * s.k / 2), sb = gpu.alloc_buffer((uint64_t)s.n * g * 4),
               y = gpu.alloc_buffer((uint64_t)s.m * s.n * 4);
        for (uint64_t i = 0; i < a.bytes; i++) a.cpu[i] = (uint8_t)(rng() % 255);
        for (uint64_t i = 0; i < w.bytes; i++) w.cpu[i] = (uint8_t)rng();
        for (uint64_t i = 0; i < as.bytes / 4; i++) ((float *)as.cpu)[i] = 0.01f;
        for (uint64_t i = 0; i < sb.bytes / 2; i++) ((uint16_t *)sb.cpu)[i] = 0x3c00;
        struct {
            int32_t m, n, k, add;
        } p{s.m, s.n, s.k, 0};
        double best = 1e30;
        for (int r = 0; r < 3; r++) {
            gpu.begin();
            for (int i = 0; i < 10; i++) gpu.dispatch("gemm_q4", (s.n + 63) / 64, (s.m + 63) / 64, 128, {a.addr, as.addr, w.addr, sb.addr, y.addr}, &p, sizeof(p));
            best = std::min(best, gpu.end_and_wait() / 10);
        }
        double tops = 2.0 * s.m * s.n * (double)s.k / best / 1e12;
        printf("| %s | %d | %d | %d | %.1f | %.1f | %.0f%% |\n", s.name, s.m, s.n, s.k, tops, s.peak, 100 * tops / s.peak);
    }
    printf("\n| attention prefill | rows | ms per layer | ms per token (16 layers) |\n|---|---|---|---|\n");
    for (uint32_t M : {512u, 2048u}) {
        const uint32_t Hq = 24, Hkv = 4, D = 256, IN = Hq * 2 * D + 2 * Hkv * D, MAXC = 4096;
        GpuBuf in = gpu.alloc_buffer((uint64_t)M * IN * 4), nw = gpu.alloc_buffer(D * 4), q = gpu.alloc_buffer((uint64_t)M * Hq * D * 4),
               kc = gpu.alloc_buffer((uint64_t)Hkv * MAXC * D * 2), vc = gpu.alloc_buffer((uint64_t)Hkv * MAXC * D * 2),
               out = gpu.alloc_buffer((uint64_t)M * Hq * D * 4);
        for (uint64_t i = 0; i < (uint64_t)M * IN; i++) ((float *)in.cpu)[i] = (float)(rng() % 2001) / 1000.0f - 1.0f;
        for (uint32_t i = 0; i < D; i++) ((float *)nw.cpu)[i] = 1.0f;
        struct {
            uint32_t hq, hkv, rope_dims, pos, max_ctx, n_chunks;
            float eps, theta, scale;
            uint32_t stride, rows;
        } p{Hq, Hkv, 64, 0, MAXC, MAXC / 256, 1e-6f, 1e7f, 1.0f / 16.0f, IN, M};
        double best = 1e30;
        for (int r = 0; r < 3; r++) {
            gpu.begin();
            gpu.dispatch("attn_prep", Hq + Hkv, M, D, {in.addr, nw.addr, nw.addr, q.addr, kc.addr, vc.addr}, &p, sizeof(p));
            gpu.barrier();
            gpu.dispatch("attn_prefill", Hq, (M + 15) / 16, 128, {q.addr, kc.addr, vc.addr, in.addr, out.addr}, &p, sizeof(p));
            best = std::min(best, gpu.end_and_wait());
        }
        printf("| from position 0 | %u | %.2f | %.3f |\n", M, best * 1e3, best * 16e3 / M);
    }
    printf("\n| moe decode (8 of 128 experts, 20 calls cycling over all 128, barrier between calls) | format | gate_up us | down us | GB/s |\n|---|---|---|---|---|\n");
    for (uint32_t mx : {0u, 1u}) {
        const uint32_t E = 128, F = 1152, Hd = 2304, top = 8;
        const uint64_t gu_wb = mx ? Hd : Hd / 2, gu_sb = mx ? Hd / 32 : Hd / 16, dn_wb = mx ? F : F / 2, dn_sb = mx ? F / 32 : F / 16;
        GpuBuf w13 = gpu.alloc_buffer((uint64_t)E * 2 * F * gu_wb), s13 = gpu.alloc_buffer((uint64_t)E * 2 * F * gu_sb),
               w2 = gpu.alloc_buffer((uint64_t)E * Hd * dn_wb), s2 = gpu.alloc_buffer((uint64_t)E * Hd * dn_sb), fac = gpu.alloc_buffer(E * 4),
               ids = gpu.alloc_buffer(20 * top * 4), wts = gpu.alloc_buffer(top * 4), x = gpu.alloc_buffer(Hd * 4), act = gpu.alloc_buffer(top * F * 4),
               y = gpu.alloc_buffer(Hd * 4);
        for (GpuBuf *b : {&w13, &w2}) for (uint64_t i = 0; i < b->bytes; i++) b->cpu[i] = (uint8_t)(rng() & 0x77);
        for (GpuBuf *b : {&s13, &s2}) for (uint64_t i = 0; i < b->bytes; i++) b->cpu[i] = mx ? 124 : 0x38;
        for (uint32_t i = 0; i < E; i++) ((float *)fac.cpu)[i] = 0.01f;
        for (uint32_t t = 0; t < 20 * top; t++) ((uint32_t *)ids.cpu)[t] = t * 13 % E;
        for (uint32_t t = 0; t < top; t++) ((float *)wts.cpu)[t] = 1.0f;
        for (uint32_t i = 0; i < Hd; i++) ((float *)x.cpu)[i] = 0.01f * (float)(i % 97);
        struct { uint32_t rows, k, top_k, expert_rows; float gate_cap, up_cap; uint32_t mx, conv; float conv_scale; } pg{F, Hd, top, 2 * F, 4.0f, 25.0f, mx, 0, 0},
            pd{Hd, F, top, Hd, 4.0f, 25.0f, mx, 0, 0};
        double tg = 1e30, td = 1e30;
        for (int r = 0; r < 5; r++) {
            gpu.begin();
            for (int i = 0; i < 20; i++) {
                gpu.dispatch("moe_gate_up", (F + 3) / 4, top, 64, {w13.addr, s13.addr, fac.addr, ids.addr + i * top * 4, x.addr, act.addr}, &pg, sizeof(pg));
                gpu.barrier();
            }
            tg = std::min(tg, gpu.end_and_wait() / 20);
            gpu.begin();
            for (int i = 0; i < 20; i++) {
                gpu.dispatch("moe_down", (Hd + 7) / 8, 1, 64, {w2.addr, s2.addr, fac.addr, ids.addr + i * top * 4, wts.addr, act.addr, y.addr, y.addr, y.addr}, &pd, sizeof(pd));
                gpu.barrier();
            }
            td = std::min(td, gpu.end_and_wait() / 20);
        }
        double bytes = (double)top * (2 * F * (gu_wb + gu_sb) + Hd * (dn_wb + dn_sb));
        printf("| | %s | %.1f | %.1f | %.1f |\n", mx ? "MXFP8" : "NVFP4", tg * 1e6, td * 1e6, bytes / (tg + td) / 1e9);
    }
    printf("\n| deltanet prefill | tokens | ms per layer | ms per token (48 layers) |\n|---|---|---|---|\n");
    for (uint32_t M : {512u, 2048u}) {
        const uint32_t C = 10240, P = 16480, HV = 48;
        GpuBuf proj = gpu.alloc_buffer((uint64_t)M * P * 4), cw = gpu.alloc_buffer(C * 4 * 4), cs0 = gpu.alloc_buffer(3 * C * 4),
               cs1 = gpu.alloc_buffer(3 * C * 4), sa = gpu.alloc_buffer(HV * 4), dt = gpu.alloc_buffer(HV * 4), gw = gpu.alloc_buffer(128 * 4),
               st0 = gpu.alloc_buffer((uint64_t)HV * 128 * 128 * 4), st1 = gpu.alloc_buffer((uint64_t)HV * 128 * 128 * 4),
               y = gpu.alloc_buffer((uint64_t)M * HV * 128 * 4);
        for (uint64_t i = 0; i < proj.bytes / 4; i++) ((float *)proj.cpu)[i] = (float)(rng() % 2001) / 1000.0f - 1.0f;
        for (uint64_t i = 0; i < cw.bytes / 4; i++) ((float *)cw.cpu)[i] = 0.1f;
        for (uint32_t i = 0; i < HV; i++) ((float *)sa.cpu)[i] = -0.05f;
        struct {
            uint32_t channels, hk, hv, z_off, b_off, a_off, tiled;
            float eps;
            uint32_t nb, stride, write_y;
        } p{C, 16, HV, C, 16384, 16432, 0, 1e-6f, M, P, 1};
        double best = 1e30;
        for (int r = 0; r < 3; r++) {
            gpu.begin();
            gpu.dispatch("deltanet_fused", HV, 1, 512, {proj.addr, cw.addr, cs0.addr, cs1.addr, sa.addr, dt.addr, gw.addr, st0.addr, y.addr, st1.addr}, &p, sizeof(p));
            best = std::min(best, gpu.end_and_wait());
        }
        printf("| sequential in-kernel | %u | %.2f | %.3f |\n", M, best * 1e3, best * 48e3 / M);
    }
    return 0;
}
