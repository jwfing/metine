#include "../src/gpu.h"
#include "../src/log.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 2) METINE_FAIL("usage: gemv_bench <mtw_dir> [threadgroup_simdgroups]");
    uint32_t sgs = argc > 2 ? (uint32_t)atoi(argv[2]) : 2;
    WeightFile w = load_weights(argv[1]);
    Gpu gpu(METINE_METALLIB);
    gpu.map_weights(w, UINT64_MAX);
    GpuBuf x = gpu.alloc_buffer(32768 * 4), y = gpu.alloc_buffer(262144 * 4);
    for (int i = 0; i < 32768; i++) ((float *)x.cpu)[i] = 0.01f * (float)(i % 97);
    bool gguf = false;
    for (const Tensor &t : w.tensors) gguf |= t.name == "l0.gate.weight";
    if (gguf) {
        printf("| type | matrices | GB | ms total | GB/s |\n|---|---|---|---|---|\n");
        for (const char *ty : {"BF16", "Q2_K", "Q4_K", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS"}) {
            std::vector<const Tensor *> mats;
            double bytes = 0;
            for (const Tensor &t : w.tensors)
                if (!strcmp(dtype_name(t.dtype), ty) && t.name.rfind("embed.", 0) != 0) {
                    mats.push_back(&t);
                    bytes += (double)t.bytes;
                }
            if (mats.empty()) continue;
            std::string kernel = "gemv_" + std::string(ty) + "_add";
            std::transform(kernel.begin(), kernel.end(), kernel.begin(), ::tolower);
            double best = 1e30;
            for (int r = 0; r < 3; r++) {
                gpu.begin();
                for (const Tensor *t : mats) {
                    struct {
                        uint32_t rows, k;
                        float eps;
                    } p{(uint32_t)t->shape[0], (uint32_t)t->shape[1], 1e-6f};
                    gpu.dispatch(kernel.c_str(), (p.rows + 4 * sgs - 1) / (4 * sgs), 1, 32 * sgs, {gpu.addr(*t), x.addr, y.addr}, &p, sizeof(p));
                }
                best = std::min(best, gpu.end_and_wait());
            }
            printf("| %s | %zu | %.3f | %.2f | %.1f |\n", ty, mats.size(), bytes / 1e9, best * 1e3, bytes / best / 1e9);
        }
        return 0;
    }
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
        if (mats.empty()) METINE_FAIL("no matrices of kind %s", kind.c_str());
        struct {
            uint32_t rows, k;
            float eps;
        } p{(uint32_t)mats[0].first->shape[0] / (swiglu ? 2 : 1), (uint32_t)mats[0].first->shape[1] * 8, 1e-6f};
        if (swiglu && norms.size() != mats.size()) METINE_FAIL("missing post_norm for gate_up");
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
