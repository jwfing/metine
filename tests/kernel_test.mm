#include "../src/cpu_ops.h"
#include "../src/gpu.h"
#include "../src/log.h"

#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace {

uint16_t to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

float from_bf16(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

double max_rel_err(const float *got, const std::vector<float> &ref) {
    double err = 0, scale = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        if (!std::isfinite(got[i])) return INFINITY;
        err = std::max(err, (double)std::fabs(got[i] - ref[i]));
        scale = std::max(scale, (double)std::fabs(ref[i]));
    }
    return err / std::max(scale, 1e-30);
}

double test_rms_norm(Gpu &gpu, int rows, int n) {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 3.f);
    struct {
        uint32_t n;
        float eps;
    } p{(uint32_t)n, 1e-6f};
    GpuBuf x = gpu.alloc_buffer((uint64_t)rows * n * 4), w = gpu.alloc_buffer((uint64_t)n * 2),
           y = gpu.alloc_buffer((uint64_t)rows * n * 4);
    float *xf = (float *)x.cpu;
    uint16_t *wb = (uint16_t *)w.cpu;
    std::vector<float> wf(n), ref((size_t)rows * n);
    for (int i = 0; i < rows * n; i++) xf[i] = nd(rng);
    for (int i = 0; i < n; i++) wf[i] = from_bf16(wb[i] = to_bf16(1.0f + 0.1f * nd(rng)));
    for (int r = 0; r < rows; r++) rms_norm(xf + (size_t)r * n, wf.data(), n, p.eps, ref.data() + (size_t)r * n);
    gpu.begin();
    gpu.dispatch("rms_norm_f32_bf16w", rows, 1, 256, {x.addr, w.addr, y.addr}, &p, sizeof(p));
    gpu.end_and_wait();
    return max_rel_err((const float *)y.cpu, ref);
}

double test_gemv_q4(Gpu &gpu, uint32_t rows, uint32_t k, bool swiglu) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<uint32_t> u32;
    uint32_t out_rows = swiglu ? rows / 2 : rows;
    struct {
        uint32_t rows, k;
    } p{out_rows, k};
    uint32_t groups = k / 64;
    GpuBuf w = gpu.alloc_buffer((uint64_t)rows * k / 2), sb = gpu.alloc_buffer((uint64_t)rows * groups * 4),
           x = gpu.alloc_buffer((uint64_t)k * 4), y = gpu.alloc_buffer((uint64_t)rows * 4);
    uint32_t *wq = (uint32_t *)w.cpu;
    uint16_t *s = (uint16_t *)sb.cpu;
    float *xf = (float *)x.cpu;
    for (uint64_t i = 0; i < (uint64_t)rows * k / 8; i++) wq[i] = u32(rng);
    for (uint64_t i = 0; i < (uint64_t)rows * groups; i++) {
        s[2 * i] = to_bf16(0.02f * nd(rng));
        s[2 * i + 1] = to_bf16(0.1f * nd(rng));
    }
    for (uint32_t i = 0; i < k; i++) xf[i] = nd(rng);
    std::vector<float> dots(rows), ref(out_rows);
    for (uint32_t r = 0; r < rows; r++) {
        double acc = 0;
        for (uint32_t i = 0; i < k; i++) {
            uint64_t g = (uint64_t)r * groups + i / 64;
            uint32_t q = (wq[((uint64_t)r * k + i) / 8] >> (4 * (i % 8))) & 15;
            acc += ((double)from_bf16(s[2 * g]) * q + from_bf16(s[2 * g + 1])) * xf[i];
        }
        dots[r] = (float)acc;
    }
    for (uint32_t r = 0; r < out_rows; r++) {
        double g = dots[r];
        ref[r] = swiglu ? (float)(g / (1.0 + std::exp(-g)) * dots[r + out_rows]) : dots[r];
    }
    gpu.begin();
    gpu.dispatch(swiglu ? "gemv_q4_swiglu" : "gemv_q4", (out_rows + 7) / 8, 1, 64, {w.addr, sb.addr, x.addr, y.addr}, &p,
                 sizeof(p));
    gpu.end_and_wait();
    return max_rel_err((const float *)y.cpu, ref);
}

struct Case {
    const char *name;
    double tol;
    std::function<double(Gpu &)> run;
};

}

int main(int argc, char **argv) {
    Gpu gpu(M5E_METALLIB);
    std::vector<Case> cases = {
        {"rms_norm 7x5120", 1e-6, [](Gpu &g) { return test_rms_norm(g, 7, 5120); }},
        {"rms_norm 48x128", 1e-6, [](Gpu &g) { return test_rms_norm(g, 48, 128); }},
        {"gemv_q4 16480x5120", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 16480, 5120, false); }},
        {"gemv_q4 5120x17408", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 5120, 17408, false); }},
        {"gemv_q4 53x6144 (partial tile)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 53, 6144, false); }},
        {"gemv_q4 50x5184 (k lane tail)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 50, 5184, false); }},
        {"gemv_q4 7x320 (short k)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 7, 320, false); }},
        {"gemv_q4_swiglu 34816x5120", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 34816, 5120, true); }},
        {"gemv_q4_swiglu 106x5184 (partial tile)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 106, 5184, true); }},
    };
    int fails = 0, ran = 0;
    for (const Case &c : cases) {
        if (argc > 1 && strstr(c.name, argv[1]) == nullptr) continue;
        double e = c.run(gpu);
        bool ok = e <= c.tol;
        fails += !ok;
        ran++;
        printf("%s %-28s max_rel_err=%.3g tol=%.1g\n", ok ? "OK  " : "FAIL", c.name, e, c.tol);
    }
    if (ran == 0) M5E_FAIL("no kernel test matches '%s'", argv[1]);
    return fails ? 1 : 0;
}
