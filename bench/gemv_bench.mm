#include "../src/gpu.h"
#include "../src/log.h"

#include <algorithm>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 2) M5E_FAIL("usage: gemv_bench <m5w_dir> [threadgroup_simdgroups]");
    uint32_t sgs = argc > 2 ? (uint32_t)atoi(argv[2]) : 2;
    WeightFile w = load_weights(argv[1]);
    Gpu gpu(M5E_METALLIB);
    gpu.map_weights(w, UINT64_MAX);
    GpuBuf x = gpu.alloc_buffer(32768 * 4), y = gpu.alloc_buffer(262144 * 4);
    for (int i = 0; i < 32768; i++) ((float *)x.cpu)[i] = 0.01f * (float)(i % 97);
    printf("| matrix | rows | k | instances | MB each | us each | GB/s |\n|---|---|---|---|---|---|---|\n");
    for (std::string kind : {"lin_in", "gate_up", "gate_up_swiglu", "down", "lin_out", "attn_in", "attn_out", "lm_head"}) {
        bool swiglu = kind == "gate_up_swiglu";
        if (swiglu) kind = "gate_up";
        std::vector<std::pair<const Tensor *, const Tensor *>> mats;
        std::vector<const Tensor *> norms;
        for (int l = -1; l < 64; l++) {
            std::string n = l < 0 ? kind : "l" + std::to_string(l) + "." + kind;
            const Tensor *tw = nullptr, *ts = nullptr;
            for (const Tensor &t : w.tensors) {
                if (t.name == n + ".weight") tw = &t;
                if (t.name == n + ".sb") ts = &t;
            }
            if (tw && ts) mats.push_back({tw, ts});
            for (const Tensor &t : w.tensors)
                if (tw && ts && t.name == "l" + std::to_string(l) + ".post_norm") norms.push_back(&t);
        }
        if (mats.empty()) M5E_FAIL("no matrices of kind %s", kind.c_str());
        struct {
            uint32_t rows, k;
            float eps;
        } p{(uint32_t)mats[0].first->shape[0] / (swiglu ? 2 : 1), (uint32_t)mats[0].first->shape[1] * 8, 1e-6f};
        if (swiglu && norms.size() != mats.size()) M5E_FAIL("missing post_norm for gate_up");
        uint32_t rows_per_tg = 4 * sgs, reps = (uint32_t)std::max<size_t>(mats.size(), 8);
        double best = 1e30;
        for (int t = 0; t < 3; t++) {
            gpu.begin();
            for (uint32_t r = 0; r < reps; r++) {
                const auto &m = mats[r % mats.size()];
                if (swiglu)
                    gpu.dispatch("gemv_q4_swiglu_norm", (p.rows + rows_per_tg - 1) / rows_per_tg, 1, 32 * sgs,
                                 {gpu.addr(*m.first), gpu.addr(*m.second), x.addr, y.addr,
                                  gpu.addr(*norms[r % norms.size()])},
                                 &p, sizeof(p));
                else
                    gpu.dispatch("gemv_q4", (p.rows + rows_per_tg - 1) / rows_per_tg, 1, 32 * sgs,
                                 {gpu.addr(*m.first), gpu.addr(*m.second), x.addr, y.addr}, &p, sizeof(p));
            }
            best = std::min(best, gpu.end_and_wait() / reps);
        }
        double bytes = (double)mats[0].first->bytes + (double)mats[0].second->bytes;
        printf("| %s | %u | %u | %zu | %.1f | %.1f | %.1f |\n", swiglu ? "gate_up_swiglu_norm" : kind.c_str(), p.rows, p.k, mats.size(), bytes / 1e6, best * 1e6,
               bytes / best / 1e9);
    }
    return 0;
}
