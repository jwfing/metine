#include "tune.h"

#include "inkling_gpu.h"
#include "log.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

namespace {

const uint32_t kLong = 4096, kPrefix = 1024;

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Tuner {
    InklingGpu &m;
    std::vector<int32_t> toks;

    double time(uint32_t n, uint32_t prefix = 0) {
        double best = 1e30;
        for (int r = 0; r < (n > 128 ? 2 : prefix ? 3 : 5); r++) {
            m.reset();
            if (prefix) m.prefill(toks.data(), prefix);
            const double t0 = now();
            m.prefill(toks.data() + prefix, n);
            best = std::min(best, now() - t0);
        }
        return best;
    }

    uint32_t threshold(const char *name, uint32_t InkTune::*field, std::initializer_list<uint32_t> sizes, uint32_t prefix) {
        uint32_t pick = 0;
        for (uint32_t T : sizes) {
            m.tune.*field = UINT32_MAX;
            const double gv = time(T, prefix);
            m.tune.*field = 0;
            const double mm = time(T, prefix);
            printf("%s\t%u tokens after %u\tGEMV %.2f ms\tmatmul %.2f ms\n", name, T, prefix, gv * 1e3, mm * 1e3);
            if (gv > mm) break;
            pick = T;
        }
        m.tune.*field = pick;
        printf("%s\t= %u\n", name, pick);
        return pick;
    }
};

}

int tune_inkling(const std::string &dir) {
    if (getenv("METINE_INK_TUNE")) METINE_FAIL("tune: unset METINE_INK_TUNE first");
    InklingGpu m(dir, kLong + 64, false);
    if (!m.gpu.device.overrides.empty()) METINE_FAIL("tune: unset the test overrides (%s) first", m.gpu.device.overrides.c_str() + 1);
    Tuner t{m, {}};
    uint32_t seed = 12345;
    for (uint32_t i = 0; i < kLong; i++) {
        seed = seed * 1664525u + 1013904223u;
        t.toks.push_back(1000 + (int32_t)(seed >> 8) % 100000);
    }
    m.warmup();
    if (m.tensor) {
        double best = 1e30;
        bool pick = false;
        for (bool mm : {false, true}) {
            m.tune.dense_mm = mm;
            const double s = t.time(m.chunk);
            printf("dense_mm\t%d\t%u tokens %.1f ms\n", mm, m.chunk, s * 1e3);
            if (s < best) best = s, pick = mm;
        }
        m.tune.dense_mm = pick;
        t.threshold("dense_gemv", &InkTune::dense_gemv, {2, 4, 8, 16, 24, 32, 48, 64}, 0);
        t.threshold("expert_gemv", &InkTune::expert_gemv, {2, 4, 8, 16, 32, 48, 64, 96, 128}, 0);
        t.threshold("attn_scalar", &InkTune::attn_scalar, {2, 4, 8, 16, 32, 64}, kPrefix);
    }
    const uint32_t cap = m.chunk;
    uint32_t pick = cap;
    double best = 1e30;
    for (uint32_t c = cap; c >= kInkPrefillMax / 4; c /= 2) {
        m.chunk = m.tune.chunk = c;
        const double s = t.time(kLong);
        printf("chunk\t%u\t%u tokens %.2f tok/s\n", c, kLong, kLong / s);
        if (s < best) best = s, pick = c;
    }
    m.tune.chunk = pick;
    const std::string path = InkTune::path(dir, m.gpu.device, m.tensor), spec = m.tune.spec();
    std::ofstream f(path);
    f << spec << "\n";
    f.close();
    if (!f) METINE_FAIL("tune: cannot write %s", path.c_str());
    printf("tuning\t%s\nwritten\t%s\n", spec.c_str(), path.c_str());
    return 0;
}
