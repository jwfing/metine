#include "../src/log.h"
#include "../src/qwen_gpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) METINE_FAIL("usage: verify_bench <m5w_dir>");
    QwenGpu m(argv[1], 4096);
    std::vector<int32_t> toks(8);
    for (int i = 0; i < 8; i++) toks[i] = 2000 + 37 * i;
    for (int i = 0; i < 64; i++) m.forward(1000 + i);
    printf("| tokens per forward | ms per forward | ms per extra token |\n|---|---|---|\n");
    double base = 0;
    for (uint32_t nb = 1; nb <= 8; nb++) {
        const int reps = 12;
        double best = 1e30;
        for (int r = 0; r < reps; r++) {
            auto t0 = std::chrono::steady_clock::now();
            m.verify(toks.data(), nb);
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            m.pos -= nb;
        }
        if (nb == 1) base = best;
        printf("| %u | %.2f | %s |\n", nb, best * 1e3, nb == 1 ? "-" : std::to_string((best - base) * 1e3 / (nb - 1)).substr(0, 4).c_str());
    }
    return 0;
}
