#include "../src/log.h"
#include "../src/qwen_gpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 2) MINF_FAIL("usage: verify_bench <mtw_dir> [position...]");
    std::vector<uint32_t> positions;
    for (int i = 2; i < argc; i++) positions.push_back((uint32_t)std::strtoul(argv[i], nullptr, 10));
    if (positions.empty()) positions.push_back(64);
    QwenGpu m(argv[1], (*std::max_element(positions.begin(), positions.end()) + 256 + 255) / 256 * 256);
    std::vector<int32_t> toks(m.max_batch());
    for (uint32_t i = 0; i < m.max_batch(); i++) toks[i] = 2000 + 37 * i;
    for (int i = 0; i < 64; i++) m.forward(1000 + i);
    for (uint32_t p : positions) {
        m.pos = std::max<uint32_t>(p, 64);
        printf("\nposition %u\n\n| tokens per forward | ms per forward | ms per extra token |\n|---|---|---|\n", m.pos);
        double base = 0;
        for (uint32_t nb = 1; nb <= m.max_batch(); nb++) {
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
    }
    return 0;
}
