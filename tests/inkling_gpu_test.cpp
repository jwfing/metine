#include "../src/inkling_gpu.h"
#include "../src/log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 3) M5E_FAIL("usage: inkling_gpu_test <inkling_m5w_dir> <n_gen>  (prompt token ids on stdin)");
    std::vector<int32_t> prompt;
    int32_t id;
    while (std::cin >> id) prompt.push_back(id);
    if (prompt.empty()) M5E_FAIL("inkling_gpu_test: empty prompt");
    const int n_gen = atoi(argv[2]);
    InklingRef ref(argv[1]);
    InklingGpu g(argv[1], 4096);
    std::vector<int32_t> seq = prompt;
    double worst = 0;
    int agree = 0, total = 0;
    for (size_t k = 0; k < seq.size() && (int)k < (int)prompt.size() + n_gen - 1; k++) {
        const int32_t gpu_next = g.step(seq[k]);
        const std::vector<float> lg = g.read_logits(), lr = ref.forward(seq[k]);
        double num = 0, den = 0;
        for (size_t i = 0; i < lr.size(); i++) num = std::max(num, (double)std::fabs(lg[i] - lr[i])), den = std::max(den, (double)std::fabs(lr[i]));
        const int32_t ref_next = (int32_t)(std::max_element(lr.begin(), lr.end()) - lr.begin());
        const int32_t gpu_arg = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
        if (gpu_arg != gpu_next) M5E_FAIL("inkling_gpu_test: GPU argmax token %d differs from host argmax %d of the same logits", gpu_next, gpu_arg);
        worst = std::max(worst, num / den);
        agree += gpu_next == ref_next;
        total++;
        printf("pos %zu: gpu %d ref %d logits max rel err %.3g", k, gpu_next, ref_next, num / den);
        if (gpu_next != ref_next) printf("  (reference logit gap between the two tokens %.4g)", lr[ref_next] - lr[gpu_next]);
        printf("\n");
        if (k + 1 == seq.size()) seq.push_back(ref_next);
    }
    const bool ok = agree * 10 >= total * 9;
    printf("top-1 agreement %d/%d, logits max rel err %.3g\n%s\n", agree, total, worst, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
