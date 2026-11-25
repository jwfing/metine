#include "../src/gpu.h"
#include "../src/inkling_ref.h"
#include "../src/log.h"

#include <cmath>
#include <algorithm>
#include <cstring>
#include <random>
#include <unordered_map>

int main(int argc, char **argv) {
    if (argc != 2) M5E_FAIL("usage: inkling_moe_test <inkling_m5w_dir>");
    InklingRef m(argv[1]);
    if (m.wf.format != "m5w") M5E_FAIL("inkling_moe_test: %s is not an m5w directory", argv[1]);
    const InklingConfig &c = m.cfg;
    const uint32_t H = c.hidden, F = c.ffn, E = c.experts, K = c.top_k;
    if (E > 256 || K > 32 || H % 32 || F % 32) M5E_FAIL("inkling_moe_test: unsupported sizes");
    Gpu gpu(M5E_METALLIB);
    gpu.map_weights(m.wf, UINT64_MAX);
    std::unordered_map<std::string, const Tensor *> by;
    for (const Tensor &t : m.wf.tensors) by[t.name] = &t;
    auto get = [&](const std::string &n) {
        auto it = by.find(n);
        if (it == by.end()) M5E_FAIL("inkling_moe_test: missing tensor %s", n.c_str());
        return it->second;
    };
    GpuBuf x = gpu.alloc_buffer(H * 4), scores = gpu.alloc_buffer(E * 4), counter = gpu.alloc_buffer(4), ids = gpu.alloc_buffer(K * 4),
           wts = gpu.alloc_buffer(K * 4), act = gpu.alloc_buffer((uint64_t)K * F * 4), y = gpu.alloc_buffer(H * 4), xn = gpu.alloc_buffer(H * 4);
    memset(counter.cpu, 0, 4);
    struct {
        uint32_t experts, k, top_k;
        float scale;
        uint32_t norm;
        float eps;
    } rp{E, H, K, c.route_scale, 1, c.eps};
    struct MoeParams {
        uint32_t rows, k, top_k, expert_rows;
        float gate_cap, up_cap;
        uint32_t mx, conv;
        float conv_scale;
    };
    auto encode = [&](int li, bool route_only) {
        const std::string p = "l" + std::to_string(li) + ".";
        const Tensor *w13 = get(p + "w13.weight"), *s13 = get(p + "w13.scale"), *w2 = get(p + "w2.weight"), *s2 = get(p + "w2.scale");
        const uint32_t mx = w13->dtype == DType::F8_E4M3;
        const uint64_t f13 = mx ? gpu.addr(*s13) : gpu.addr(*get(p + "w13.factor")), f2 = mx ? gpu.addr(*s2) : gpu.addr(*get(p + "w2.factor"));
        MoeParams pg{F, H, K, 2 * F, c.gate_softcap, c.up_softcap, mx, 0, 0}, pd{H, F, K, H, c.gate_softcap, c.up_softcap, mx, 0, 0};
        const uint64_t nw = gpu.addr(*get(p + "ffn_norm"));
        gpu.dispatch("moe_route", (E + 7) / 8, 1, 256,
                     {gpu.addr(*get(p + "router")), gpu.addr(*get(p + "router_bias")), x.addr, scores.addr, counter.addr, ids.addr, wts.addr, nw, xn.addr}, &rp,
                     sizeof(rp));
        if (route_only) return;
        gpu.barrier();
        gpu.dispatch("moe_gate_up", (F + 3) / 4, K, 64, {gpu.addr(*w13), gpu.addr(*s13), f13, ids.addr, xn.addr, act.addr}, &pg, sizeof(pg));
        gpu.barrier();
        gpu.dispatch("moe_down", (H + 7) / 8, 1, 64, {gpu.addr(*w2), gpu.addr(*s2), f2, ids.addr, wts.addr, act.addr, y.addr, y.addr, y.addr}, &pd, sizeof(pd));
    };
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> mn(H), f(H);
    double worst = 0;
    int id_miss = 0, ties = 0, runs = 0;
    for (int li = 0; li < c.layers; li++) {
        for (int trial = 0; trial < 3; trial++) {
            double ss = 0;
            float *raw = (float *)x.cpu;
            for (uint32_t i = 0; i < H; i++) ss += (double)(raw[i] = 3.0f * nd(rng)) * raw[i];
            const float inv = (float)(1.0 / std::sqrt(ss / H + c.eps));
            for (uint32_t i = 0; i < H; i++) mn[i] = raw[i] * inv * m.layers[li].ffn_norm[i];
            gpu.begin();
            encode(li, false);
            gpu.end_and_wait();
            m.moe(m.layers[li], mn.data(), f.data());
            std::vector<float> s(E);
            for (uint32_t e = 0; e < E; e++) {
                double d = 0;
                for (uint32_t i = 0; i < H; i++) d += (double)m.layers[li].router[(size_t)e * H + i] * mn[i];
                s[e] = (float)(1.0 / (1.0 + std::exp(-d))) + m.layers[li].router_bias[e];
            }
            std::vector<int> order(E);
            for (uint32_t e = 0; e < E; e++) order[e] = (int)e;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] > s[b]; });
            bool same_ids = true, near_tie = false;
            for (uint32_t t = 0; t < K; t++) same_ids = same_ids && ((uint32_t *)ids.cpu)[t] == (uint32_t)order[t];
            if (!same_ids) near_tie = s[order[K - 1]] - s[order[K]] < 1e-6f;
            double num = 0, den = 0;
            for (uint32_t i = 0; i < H; i++) {
                num = std::max(num, (double)std::fabs(((float *)y.cpu)[i] - f[i]));
                den = std::max(den, (double)std::fabs(f[i]));
            }
            runs++;
            if (same_ids) worst = std::max(worst, num / den);
            else if (near_tie) ties++;
            else id_miss++;
            if (!same_ids) M5E_LOG("layer %d trial %d: GPU routing differs from the CPU order (%s)", li, trial, near_tie ? "near tie" : "real");
        }
    }
    M5E_LOG("moe route+gate_up+down vs InklingRef::moe: %d runs, %d routing mismatches, %d near ties, max rel err %.3g", runs, id_miss, ties, worst);
    const int N = 20;
    for (bool route_only : {true, false}) {
        gpu.begin();
        for (int n = 0; n < N; n++)
            for (int li = 0; li < c.layers; li++)
                for (int v = 0; v < (li >= c.loop_start && li < c.loop_end ? c.passes : 1); v++) {
                    encode(li, route_only);
                    gpu.barrier();
                }
        const double t = gpu.end_and_wait();
        M5E_LOG("moe decode, %d visits per token: %.3f ms per token (%s, GPU time over %d tokens)", c.visits(), t * 1e3 / N,
                route_only ? "route only" : "route + gate_up + down", N);
    }
    const uint32_t TB = 512;
    GpuBuf bx = gpu.alloc_buffer((uint64_t)TB * H * 4), bxn = gpu.alloc_buffer((uint64_t)TB * H * 4), bsc = gpu.alloc_buffer((uint64_t)TB * E * 4),
           bcnt = gpu.alloc_buffer(TB * 4), bids = gpu.alloc_buffer(TB * K * 4), bw = gpu.alloc_buffer(TB * K * 4), offs = gpu.alloc_buffer((E + 1) * 4),
           lst = gpu.alloc_buffer(TB * K * 4), bact = gpu.alloc_buffer((uint64_t)TB * K * F * 4), bpart = gpu.alloc_buffer((uint64_t)TB * K * H * 4);
    memset(bcnt.cpu, 0, bcnt.bytes);
    double worst_b = 0;
    int miss_b = 0;
    for (const uint32_t T : {TB, 16u}) {
        const bool gemv = T <= 48;
        const uint32_t step = gemv ? 1 : 64;
        double tb = 0;
        for (int li = 0; li < c.layers; li++) {
            const std::string p = "l" + std::to_string(li) + ".";
            const Tensor *w13 = get(p + "w13.weight"), *s13 = get(p + "w13.scale"), *w2 = get(p + "w2.weight"), *s2 = get(p + "w2.scale");
            const uint32_t mx = w13->dtype == DType::F8_E4M3;
            const uint64_t f13 = mx ? gpu.addr(*s13) : gpu.addr(*get(p + "w13.factor")), f2 = mx ? gpu.addr(*s2) : gpu.addr(*get(p + "w2.factor"));
            MoeParams pg{F, H, K, 2 * F, c.gate_softcap, c.up_softcap, mx, 0, 0}, pd{H, F, K, H, c.gate_softcap, c.up_softcap, mx, 0, 0};
            for (uint64_t i = 0; i < (uint64_t)T * H; i++) ((float *)bx.cpu)[i] = 3.0f * nd(rng);
            const uint32_t gp2[2] = {T * K, E};
            gpu.begin();
            gpu.dispatch("moe_route", (E + 7) / 8, T, 256,
                         {gpu.addr(*get(p + "router")), gpu.addr(*get(p + "router_bias")), bx.addr, bsc.addr, bcnt.addr, bids.addr, bw.addr,
                          gpu.addr(*get(p + "ffn_norm")), bxn.addr},
                         &rp, sizeof(rp));
            gpu.barrier();
            gpu.dispatch("moe_group", 1, 1, 1024, {bids.addr, offs.addr, lst.addr}, gp2, sizeof(gp2));
            gpu.barrier();
            if (gemv) {
                gpu.dispatch("moe_gate_up_g", (F + 3) / 4, E, 64, {gpu.addr(*w13), gpu.addr(*s13), f13, offs.addr, lst.addr, bxn.addr, bact.addr}, &pg, sizeof(pg));
                gpu.barrier();
                gpu.dispatch("moe_down_g", (H + 7) / 8, E, 64, {gpu.addr(*w2), gpu.addr(*s2), f2, offs.addr, lst.addr, bact.addr, bpart.addr}, &pd, sizeof(pd));
            } else {
                gpu.dispatch("moe_gate_up_mm", 2 * F / 64, E, 128, {gpu.addr(*w13), gpu.addr(*s13), f13, offs.addr, lst.addr, bxn.addr, bact.addr}, &pg, sizeof(pg));
                gpu.barrier();
                gpu.dispatch("moe_down_mm", H / 64, E, 128, {gpu.addr(*w2), gpu.addr(*s2), f2, offs.addr, lst.addr, bact.addr, bpart.addr}, &pd, sizeof(pd));
            }
            tb += gpu.end_and_wait();
            for (uint32_t t = 0; t < T; t += step) {
                const float *raw = (const float *)bx.cpu + (size_t)t * H;
                double ss = 0;
                for (uint32_t i = 0; i < H; i++) ss += (double)raw[i] * raw[i];
                const float inv = (float)(1.0 / std::sqrt(ss / H + c.eps));
                for (uint32_t i = 0; i < H; i++) mn[i] = raw[i] * inv * m.layers[li].ffn_norm[i];
                m.moe(m.layers[li], mn.data(), f.data());
                double num = 0, den = 0;
                for (uint32_t i = 0; i < H; i++) {
                    double v = 0;
                    for (uint32_t s = 0; s < K; s++) v += (double)((float *)bw.cpu)[t * K + s] * ((float *)bpart.cpu)[((size_t)t * K + s) * H + i];
                    num = std::max(num, std::fabs(v - f[i]));
                    den = std::max(den, (double)std::fabs(f[i]));
                }
                if (num / den > 1e-3) miss_b++;
                else worst_b = std::max(worst_b, num / den);
            }
        }
        M5E_LOG("grouped moe (%s), %u tokens per layer: %d checked tokens off (routing) so far, %u checked per layer, max rel err %.3g so far; %.2f ms per layer (GPU time)",
                gemv ? "gemv" : "simdgroup matrix", T, miss_b, T / step, worst_b, tb * 1e3 / c.layers);
    }
    const bool ok = id_miss == 0 && worst < 1e-4 && miss_b == 0 && worst_b < 1e-4;
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
