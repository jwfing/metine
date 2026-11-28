#include "../src/inkling_gpu.h"
#include "../src/log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 3 && (argc != 4 || (strcmp(argv[3], "--prefill") != 0 && strcmp(argv[3], "--prefill-vs-step") != 0)))
        METINE_FAIL("usage: inkling_gpu_test <inkling_mtw_dir> <n> [--prefill | --prefill-vs-step]  (prompt token ids on stdin)");
    const bool batched = argc == 4;
    std::vector<int32_t> prompt;
    int32_t id;
    while (std::cin >> id) prompt.push_back(id);
    if (prompt.empty()) METINE_FAIL("inkling_gpu_test: empty prompt");
    const int n_gen = atoi(argv[2]);
    if (batched && strcmp(argv[3], "--prefill-vs-step") == 0) {
        std::vector<int32_t> toks;
        for (int i = 0; i < n_gen; i++) toks.push_back(prompt[i % prompt.size()]);
        InklingGpu g(argv[1], (uint32_t)n_gen);
        const int32_t a = g.prefill(toks.data(), (uint32_t)toks.size());
        const std::vector<float> la = g.read_logits();
        g.reset();
        int32_t b = 0;
        for (int32_t t : toks) b = g.step(t);
        const std::vector<float> lb = g.read_logits();
        double num = 0, den = 0;
        for (size_t i = 0; i < la.size(); i++) num = std::max(num, (double)std::fabs(la[i] - lb[i])), den = std::max(den, (double)std::fabs(lb[i]));
        printf("%d tokens: prefill next %d, step-by-step next %d, last logits max rel diff %.3g\n%s\n", n_gen, a, b, num / den, a == b ? "OK" : "FAIL");
        return a == b ? 0 : 1;
    }
    InklingRef ref(argv[1]);
    InklingGpu g(argv[1], 4096);
    std::vector<int32_t> seq = prompt;
    double worst = 0;
    int agree = 0, total = 0, far = 0;
    for (size_t k = batched ? prompt.size() - 1 : 0; k < seq.size() && (int)k < (int)prompt.size() + n_gen - 1; k++) {
        int32_t gpu_next;
        std::vector<float> lr;
        if (batched && k + 1 == prompt.size()) {
            gpu_next = g.prefill(prompt.data(), (uint32_t)prompt.size());
            for (int32_t t : prompt) lr = ref.forward(t);
        } else {
            gpu_next = g.step(seq[k]);
            lr = ref.forward(seq[k]);
        }
        const std::vector<float> lg = g.read_logits();
        double num = 0, den = 0;
        for (size_t i = 0; i < lr.size(); i++) num = std::max(num, (double)std::fabs(lg[i] - lr[i])), den = std::max(den, (double)std::fabs(lr[i]));
        const int32_t ref_next = (int32_t)(std::max_element(lr.begin(), lr.end()) - lr.begin());
        const int32_t gpu_arg = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
        if (gpu_arg != gpu_next) METINE_FAIL("inkling_gpu_test: GPU argmax token %d differs from host argmax %d of the same logits", gpu_next, gpu_arg);
        worst = std::max(worst, num / den);
        agree += gpu_next == ref_next;
        total++;
        printf("pos %zu: gpu %d ref %d logits max rel err %.3g", k, gpu_next, ref_next, num / den);
        if (gpu_next != ref_next) {
            printf("  (reference logit gap between the two tokens %.4g)", lr[ref_next] - lr[gpu_next]);
            far += lr[ref_next] - lr[gpu_next] >= 0.1f;
        }
        printf("\n");
        if (k + 1 == seq.size()) seq.push_back(ref_next);
    }
    const bool ok = far == 0;
    printf("top-1 agreement %d/%d, %d disagreements with a reference gap >= 0.1, logits max rel err %.3g\n%s\n", agree, total, far, worst, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
