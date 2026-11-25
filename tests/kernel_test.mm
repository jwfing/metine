#include "../src/cpu_ops.h"
#include "../src/gpu.h"
#include "../src/log.h"

#include <algorithm>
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

enum GemvKind { kPlain, kAdd, kNorm, kSwigluNorm };

double test_gemv_q4(Gpu &gpu, uint32_t rows, uint32_t k, GemvKind kind) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<uint32_t> u32;
    bool swiglu = kind == kSwigluNorm, norm = kind == kNorm || kind == kSwigluNorm;
    uint32_t out_rows = swiglu ? rows / 2 : rows;
    struct {
        uint32_t rows, k;
        float eps;
    } p{out_rows, k, 1e-6f};
    uint32_t groups = k / 64;
    GpuBuf w = gpu.alloc_buffer((uint64_t)rows * k / 2), sb = gpu.alloc_buffer((uint64_t)rows * groups * 4),
           x = gpu.alloc_buffer((uint64_t)k * 4), y = gpu.alloc_buffer((uint64_t)out_rows * 4),
           nw = gpu.alloc_buffer((uint64_t)k * 2);
    uint32_t *wq = (uint32_t *)w.cpu;
    uint16_t *s = (uint16_t *)sb.cpu;
    float *xf = (float *)x.cpu, *yf = (float *)y.cpu;
    for (uint64_t i = 0; i < (uint64_t)rows * k / 8; i++) wq[i] = u32(rng);
    for (uint64_t i = 0; i < (uint64_t)rows * groups; i++) {
        s[2 * i] = to_bf16(0.02f * nd(rng));
        s[2 * i + 1] = to_bf16(0.1f * nd(rng));
    }
    for (uint32_t i = 0; i < k; i++) xf[i] = 3.0f * nd(rng);
    std::vector<float> xin(xf, xf + k), nwf(k);
    for (uint32_t i = 0; i < k; i++) nwf[i] = from_bf16(((uint16_t *)nw.cpu)[i] = to_bf16(1.0f + 0.2f * nd(rng)));
    if (norm) rms_norm(xf, nwf.data(), (int)k, p.eps, xin.data());
    for (uint32_t i = 0; i < out_rows; i++) yf[i] = nd(rng);
    std::vector<float> dots(rows), ref(out_rows);
    for (uint32_t r = 0; r < rows; r++) {
        double acc = 0;
        for (uint32_t i = 0; i < k; i++) {
            uint64_t g = (uint64_t)r * groups + i / 64;
            uint32_t q = (wq[((uint64_t)r * k + i) / 8] >> (4 * (i % 8))) & 15;
            acc += ((double)from_bf16(s[2 * g]) * q + from_bf16(s[2 * g + 1])) * xin[i];
        }
        dots[r] = (float)acc;
    }
    for (uint32_t r = 0; r < out_rows; r++) {
        double g = dots[r];
        ref[r] = swiglu ? (float)(g / (1.0 + std::exp(-g)) * dots[r + out_rows]) : kind == kAdd ? yf[r] + dots[r] : dots[r];
    }
    const char *names[] = {"gemv_q4", "gemv_q4_add", "gemv_q4_norm", "gemv_q4_swiglu_norm"};
    gpu.begin();
    if (norm)
        gpu.dispatch(names[kind], (out_rows + 7) / 8, 1, 64, {w.addr, sb.addr, x.addr, y.addr, nw.addr}, &p, sizeof(p));
    else
        gpu.dispatch(names[kind], (out_rows + 7) / 8, 1, 64, {w.addr, sb.addr, x.addr, y.addr}, &p, sizeof(p));
    gpu.end_and_wait();
    return max_rel_err(yf, ref);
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
           dtb = gpu.alloc_buffer(Hv * 2), gw = gpu.alloc_buffer(Dv * 2), cs0 = gpu.alloc_buffer(3 * C * 4),
           cs1 = gpu.alloc_buffer(3 * C * 4), sstate = gpu.alloc_buffer((uint64_t)Hv * Dk * Dv * 4),
           y = gpu.alloc_buffer(Hv * Dv * 4);
    std::vector<float> cwf(C * K), alogf(Hv), dtbf(Hv), gwf(Dv);
    auto fill = [&](GpuBuf &b, std::vector<float> &f, float mean, float sd) {
        for (size_t i = 0; i < f.size(); i++) f[i] = from_bf16(((uint16_t *)b.cpu)[i] = to_bf16(mean + sd * nd(rng)));
    };
    fill(cw, cwf, 0.f, 0.3f);
    fill(alog, alogf, 0.5f, 1.f);
    fill(dtb, dtbf, 0.f, 1.f);
    fill(gw, gwf, 1.f, 0.1f);
    memset(cs0.cpu, 0, cs0.bytes);
    memset(cs1.cpu, 0x7f, cs1.bytes);
    memset(sstate.cpu, 0, sstate.bytes);
    std::vector<float> ref_cs(3 * C, 0.f), ref_ss((size_t)Hv * Dv * Dk, 0.f), ref_y(Hv * Dv);
    DeltaNetDims dims{C, K, Hk, Hv, Dk, Dv, p.eps};
    double worst = 0;
    for (int st = 0; st < steps; st++) {
        float *pf = (float *)proj.cpu;
        for (int i = 0; i < P; i++) pf[i] = nd(rng);
        deltanet_step(dims, pf, pf + 10240, pf + 16432, pf + 16384, cwf.data(), alogf.data(), dtbf.data(), gwf.data(),
                      ref_cs.data(), ref_ss.data(), ref_y.data());
        const GpuBuf &cin = st % 2 ? cs1 : cs0, &cout = st % 2 ? cs0 : cs1;
        gpu.begin();
        gpu.dispatch("deltanet_fused", Hv, 1, Dv,
                     {proj.addr, cw.addr, cin.addr, cout.addr, alog.addr, dtb.addr, gw.addr, sstate.addr, y.addr}, &p,
                     sizeof(p));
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

double test_topk(Gpu &gpu, uint32_t k, float presence, float repetition) {
    const uint32_t V = 248320, G = 128;
    struct {
        uint32_t vocab, k, groups, slot;
        float presence, repetition;
    } p{V, k, G, 3, presence, repetition};
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.f, 3.f);
    std::uniform_int_distribution<uint32_t> pick(0, V - 1);
    GpuBuf logits = gpu.alloc_buffer(V * 4), seen = gpu.alloc_buffer(V), top = gpu.alloc_buffer(G * 32 * 8),
           tokens = gpu.alloc_buffer(16), seen2 = gpu.alloc_buffer(V);
    float *lf = (float *)logits.cpu;
    std::vector<float> ref(V);
    for (uint32_t i = 0; i < V; i++) ref[i] = lf[i] = std::round(nd(rng) * 8.0f) / 8.0f;
    memset(seen.cpu, 0, V);
    memset(seen2.cpu, 0, V);
    std::vector<uint32_t> top_ids(64);
    for (uint32_t i = 0; i < 64; i++) top_ids[i] = (uint32_t)(std::max_element(ref.begin(), ref.end()) - ref.begin()), ref[top_ids[i]] = -1e30f;
    for (uint32_t i = 0; i < V; i++) ref[i] = lf[i];
    for (uint32_t i = 0; i < 40; i++) seen.cpu[i % 2 ? top_ids[i] : pick(rng)] = 1;
    for (uint32_t i = 0; i < V; i++)
        if (seen.cpu[i]) {
            if (repetition != 1.0f) ref[i] = ref[i] > 0 ? ref[i] / repetition : ref[i] * repetition;
            ref[i] -= presence;
        }
    std::vector<uint32_t> order(V);
    for (uint32_t i = 0; i < V; i++) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](uint32_t a, uint32_t b) { return ref[a] > ref[b] || (ref[a] == ref[b] && a < b); });
    gpu.begin();
    gpu.dispatch("logits_penalty", (V + 255) / 256, 1, 256, {logits.addr, seen.addr}, &p, sizeof(p));
    gpu.barrier();
    gpu.dispatch("topk_partial", G, 1, 128, {logits.addr, top.addr}, &p, sizeof(p));
    gpu.barrier();
    if (k == 1) gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, tokens.addr, seen2.addr}, &p, sizeof(p));
    gpu.end_and_wait();
    std::vector<std::pair<float, uint32_t>> got;
    const float *t = (const float *)top.cpu;
    for (uint32_t i = 0; i < G * k; i++) {
        uint32_t id;
        memcpy(&id, &t[2 * i + 1], 4);
        if (id != 0xFFFFFFFFu) got.push_back({t[2 * i], id});
    }
    std::sort(got.begin(), got.end(), [](auto &a, auto &b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    double bad = got.size() < k ? 1 : 0;
    for (uint32_t i = 0; i < k && !bad; i++) bad += got[i].second != order[i] || got[i].first != ref[order[i]];
    if (k == 1) bad += ((uint32_t *)tokens.cpu)[3] != order[0] || seen2.cpu[order[0]] != 1;
    return bad;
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
        {"gemv_q4 16480x5120", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 16480, 5120, kPlain); }},
        {"gemv_q4 5120x17408", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 5120, 17408, kPlain); }},
        {"gemv_q4 53x6144 (partial tile)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 53, 6144, kPlain); }},
        {"gemv_q4 50x5184 (k lane tail)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 50, 5184, kPlain); }},
        {"gemv_q4 7x320 (short k)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 7, 320, kPlain); }},
        {"gemv_q4_add 5120x6144", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 5120, 6144, kAdd); }},
        {"gemv_q4_add 53x5184 (partial, tail)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 53, 5184, kAdd); }},
        {"gemv_q4_norm 16480x5120", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 16480, 5120, kNorm); }},
        {"gemv_q4_norm 53x5184 (partial, tail)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 53, 5184, kNorm); }},
        {"gemv_q4_swiglu_norm 34816x5120", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 34816, 5120, kSwigluNorm); }},
        {"gemv_q4_swiglu_norm 106x5184", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 106, 5184, kSwigluNorm); }},
        {"deltanet_fused x6 (double-buffered conv state)", 1e-5, [](Gpu &g) { return test_deltanet(g, 6); }},
        {"attention prep+partial+combine x300", 2e-3, [](Gpu &g) { return test_attention(g, 300); }},
        {"penalty+topk k=20 (ties, seen)", 0, [](Gpu &g) { return test_topk(g, 20, 1.5f, 1.1f); }},
        {"penalty+topk k=32 no penalty", 0, [](Gpu &g) { return test_topk(g, 32, 0.0f, 1.0f); }},
        {"penalty+topk+argmax k=1", 0, [](Gpu &g) { return test_topk(g, 1, 1.5f, 1.0f); }},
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
