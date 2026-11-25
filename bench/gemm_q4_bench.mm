#include "../src/gpu.h"
#include "../src/log.h"

#include <algorithm>
#include <cstdio>
#include <random>

int main() {
    Gpu gpu(M5E_METALLIB);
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
    return 0;
}
