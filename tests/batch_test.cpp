#include "../src/log.h"
#include "../src/qwen_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) M5E_FAIL("usage: batch_test <m5w_dir>");
    QwenGpu m(argv[1], 512);
    const size_t V = (size_t)m.cfg.vocab;
    std::vector<int32_t> seq;
    for (int i = 0; i < 40; i++) seq.push_back(1000 + (i * 7919) % 50000);
    std::vector<std::vector<float>> ref;
    for (int32_t t : seq) {
        const float *l = m.forward(t);
        ref.emplace_back(l, l + V);
    }
    auto argmax = [](const float *l, size_t n) { return (int32_t)(std::max_element(l, l + n) - l); };
    int fails = 0;
    for (uint32_t nb : {2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
        const size_t start = 24;
        for (int mode = 0; mode < 2; mode++) {
            m.reset();
            for (size_t i = 0; i < start; i++) m.forward(seq[i]);
            double worst = 0, scale = 0;
            bool arg_ok = true;
            if (mode == 0) {
                const float *l = m.forward_batch(seq.data() + start, nb);
                for (uint32_t b = 0; b < nb; b++) {
                    const std::vector<float> &r = ref[start + b];
                    for (size_t i = 0; i < V; i++) {
                        worst = std::max(worst, (double)std::fabs(l[b * V + i] - r[i]));
                        scale = std::max(scale, (double)std::fabs(r[i]));
                    }
                    arg_ok &= argmax(l + b * V, V) == argmax(r.data(), V);
                }
            } else {
                const std::vector<int32_t> &v = m.verify(seq.data() + start, nb);
                for (uint32_t b = 0; b < nb; b++) arg_ok &= v[b] == argmax(ref[start + b].data(), V);
            }
            for (size_t i = start + nb; i < start + nb + 3; i++) {
                const float *l = m.forward(seq[i]);
                for (size_t j = 0; j < V; j++) {
                    worst = std::max(worst, (double)std::fabs(l[j] - ref[i][j]));
                    scale = std::max(scale, (double)std::fabs(ref[i][j]));
                }
                arg_ok &= argmax(l, V) == argmax(ref[i].data(), V);
            }
            bool ok = arg_ok && std::isfinite(worst) && worst <= 1e-3 * scale;
            fails += !ok;
            printf("%s %s nb=%u: max_abs_diff=%.3g (logit range %.3g), argmax %s, 3 single steps after the batch included\n",
                   ok ? "OK  " : "FAIL", mode ? "verify       " : "forward_batch", nb, worst, scale, arg_ok ? "equal" : "DIFFERS");
        }
    }
    return fails ? 1 : 0;
}
