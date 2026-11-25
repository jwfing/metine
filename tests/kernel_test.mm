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

double test_deltanet(Gpu &gpu, int steps) {
    const int C = 10240, K = 4, Hk = 16, Hv = 48, Dk = 128, Dv = 128, P = 16480;
    struct {
        uint32_t channels, hk, hv, z_off, b_off, a_off;
        float eps;
    } p{(uint32_t)C, Hk, Hv, 10240, 16384, 16432, 1e-6f};
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    GpuBuf proj = gpu.alloc_buffer(P * 4), cw = gpu.alloc_buffer(C * K * 2), alog = gpu.alloc_buffer(Hv * 2),
           dtb = gpu.alloc_buffer(Hv * 2), gw = gpu.alloc_buffer(Dv * 2), cstate = gpu.alloc_buffer(3 * C * 4),
           sstate = gpu.alloc_buffer((uint64_t)Hv * Dk * Dv * 4), conv = gpu.alloc_buffer(C * 4),
           y = gpu.alloc_buffer(Hv * Dv * 4);
    std::vector<float> cwf(C * K), alogf(Hv), dtbf(Hv), gwf(Dv);
    auto fill = [&](GpuBuf &b, std::vector<float> &f, float mean, float sd) {
        for (size_t i = 0; i < f.size(); i++) f[i] = from_bf16(((uint16_t *)b.cpu)[i] = to_bf16(mean + sd * nd(rng)));
    };
    fill(cw, cwf, 0.f, 0.3f);
    fill(alog, alogf, 0.5f, 1.f);
    fill(dtb, dtbf, 0.f, 1.f);
    fill(gw, gwf, 1.f, 0.1f);
    memset(cstate.cpu, 0, cstate.bytes);
    memset(sstate.cpu, 0, sstate.bytes);
    std::vector<float> ref_cs(3 * C, 0.f), ref_ss((size_t)Hv * Dv * Dk, 0.f), ref_y(Hv * Dv);
    DeltaNetDims dims{C, K, Hk, Hv, Dk, Dv, p.eps};
    double worst = 0;
    for (int st = 0; st < steps; st++) {
        float *pf = (float *)proj.cpu;
        for (int i = 0; i < P; i++) pf[i] = nd(rng);
        deltanet_step(dims, pf, pf + 10240, pf + 16432, pf + 16384, cwf.data(), alogf.data(), dtbf.data(), gwf.data(),
                      ref_cs.data(), ref_ss.data(), ref_y.data());
        gpu.begin();
        gpu.dispatch("deltanet_conv", (C + 255) / 256, 1, 256, {proj.addr, cw.addr, cstate.addr, conv.addr}, &p, sizeof(p));
        gpu.barrier();
        gpu.dispatch("deltanet_step", Hv, 1, Dv,
                     {conv.addr, proj.addr, alog.addr, dtb.addr, gw.addr, sstate.addr, y.addr}, &p, sizeof(p));
        gpu.end_and_wait();
        worst = std::max(worst, max_rel_err((const float *)y.cpu, ref_y));
    }
    std::vector<float> st_t(ref_ss.size());
    const float *gs = (const float *)sstate.cpu;
    for (int h = 0; h < Hv; h++)
        for (int dv = 0; dv < Dv; dv++)
            for (int dk = 0; dk < Dk; dk++) st_t[((size_t)h * Dv + dv) * Dk + dk] = gs[((size_t)h * Dk + dk) * Dv + dv];
    return std::max(worst, max_rel_err(st_t.data(), ref_ss));
}

double test_attention(Gpu &gpu, int steps) {
    const int Hq = 24, Hkv = 4, D = 256, R = 64, IN = Hq * 2 * D + 2 * Hkv * D, MAXC = 512, CH = 256;
    struct {
        uint32_t hq, hkv, rope_dims, pos, max_ctx, n_chunks;
        float eps, theta, scale;
    } p{Hq, Hkv, R, 0, MAXC, MAXC / CH, 1e-6f, 1e7f, 1.0f / 16.0f};
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    GpuBuf in = gpu.alloc_buffer(IN * 4), qn = gpu.alloc_buffer(D * 2), kn = gpu.alloc_buffer(D * 2),
           q = gpu.alloc_buffer(Hq * D * 4), kc = gpu.alloc_buffer((uint64_t)Hkv * MAXC * D * 2),
           vc = gpu.alloc_buffer((uint64_t)Hkv * MAXC * D * 2),
           part = gpu.alloc_buffer((uint64_t)Hq * (MAXC / CH) * (D + 2) * 4), out = gpu.alloc_buffer(Hq * D * 4);
    std::vector<float> qnf(D), knf(D), ref(Hq * D), rk, rv;
    for (int i = 0; i < D; i++) {
        qnf[i] = from_bf16(((uint16_t *)qn.cpu)[i] = to_bf16(1.0f + 0.2f * nd(rng)));
        knf[i] = from_bf16(((uint16_t *)kn.cpu)[i] = to_bf16(1.0f + 0.2f * nd(rng)));
    }
    AttnDims dims{Hq, Hkv, D, R, p.eps, p.theta};
    double worst = 0;
    for (int st = 0; st < steps; st++) {
        float *f = (float *)in.cpu;
        for (int i = 0; i < IN; i++) f[i] = 2.0f * nd(rng);
        attention_step(dims, f, qnf.data(), knf.data(), rk, rv, st, ref.data());
        p.pos = (uint32_t)st;
        uint32_t chunks = (uint32_t)(st + CH) / CH;
        gpu.begin();
        gpu.dispatch("attn_prep", Hq + Hkv, 1, D, {in.addr, qn.addr, kn.addr, q.addr, kc.addr, vc.addr}, &p, sizeof(p));
        gpu.barrier();
        gpu.dispatch("attn_partial", Hkv, chunks, 128, {q.addr, kc.addr, vc.addr, part.addr}, &p, sizeof(p));
        gpu.barrier();
        gpu.dispatch("attn_combine", Hq, 1, D, {part.addr, in.addr, out.addr}, &p, sizeof(p));
        gpu.end_and_wait();
        worst = std::max(worst, max_rel_err((const float *)out.cpu, ref));
    }
    return worst;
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
        {"deltanet conv+step x6", 1e-5, [](Gpu &g) { return test_deltanet(g, 6); }},
        {"attention prep+partial+combine x300", 2e-3, [](Gpu &g) { return test_attention(g, 300); }},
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
