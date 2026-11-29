#include "../src/dspark_gpu.h"
#include "../src/log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>

namespace {

double tv(const float *a, const std::vector<float> &b) {
    const size_t n = b.size();
    const double ma = *std::max_element(a, a + n), mb = *std::max_element(b.begin(), b.end());
    double sa = 0, sb = 0, d = 0;
    for (size_t i = 0; i < n; i++) sa += std::exp(a[i] - ma), sb += std::exp(b[i] - mb);
    for (size_t i = 0; i < n; i++) d += std::fabs(std::exp(a[i] - ma) / sa - std::exp(b[i] - mb) / sb);
    return d / 2;
}

}

int main(int argc, char **argv) {
    if (argc != 3) MINF_FAIL("usage: dspark_logits_test <inkling_mtw_dir> <dspark gguf>  (prompt token ids on stdin)");
    std::vector<int32_t> prompt;
    int32_t id;
    while (std::cin >> id) prompt.push_back(id);
    if (prompt.size() < 2) MINF_FAIL("dspark_logits_test: prompt needs at least 2 tokens");
    InklingGpu g(argv[1], 4096);
    g.warmup();
    DsparkGpu d(g, argv[2]);
    const size_t V = (size_t)g.cfg.vocab_unpadded;
    const uint32_t k = 2;
    const int32_t next = d.prefill(prompt.data(), (uint32_t)prompt.size());
    std::vector<float> rows(g.plog_rows(), g.plog_rows() + V);
    const float *l = d.draft_verify(next, k);
    rows.insert(rows.end(), l, l + (k + 1) * V);
    const std::vector<int32_t> in{next, d.drafts()[0], d.drafts()[1]};
    g.reset();
    g.prefill(prompt.data(), (uint32_t)prompt.size());
    std::vector<std::vector<float>> ref{g.read_logits()};
    for (int32_t t : in) g.step(t), ref.push_back(g.read_logits());
    bool ok = true;
    for (size_t r = 0; r < ref.size(); r++) {
        const float *a = rows.data() + r * V;
        const size_t am = (size_t)(std::max_element(a, a + V) - a), bm = (size_t)(std::max_element(ref[r].begin(), ref[r].end()) - ref[r].begin());
        double diff = 0;
        for (size_t i = 0; i < V; i++) diff = std::max(diff, (double)std::fabs(a[i] - ref[r][i]));
        const double t = tv(a, ref[r]);
        const bool good = am == bm && t < 0.02;
        ok &= good;
        printf("%s %s row %zu vs token-by-token: max abs diff %.3g, total variation %.4f at temperature 1, argmax %s\n", good ? "OK  " : "FAIL",
               r ? "verify " : "prefill", r ? r - 1 : 0, diff, t, am == bm ? "equal" : "differs");
    }
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
