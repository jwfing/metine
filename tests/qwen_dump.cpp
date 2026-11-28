#include "../src/log.h"
#include "../src/qwen_gpu.h"
#include "../src/qwen_ref.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>

static void write_layer_dump(const char *path, const std::vector<float> &v, uint32_t width) {
    uint32_t hdr[3] = {0x444c354d, (uint32_t)(v.size() / width), width};
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(hdr, 4, 3, f) != 3 || fwrite(v.data(), 4, v.size(), f) != v.size() || fclose(f) != 0)
        METINE_FAIL("cannot write %s", path);
}

template <typename Model, typename Fwd> static int run(Model &m, Fwd fwd, int argc, char **argv) {
    std::vector<int32_t> prompt;
    int32_t id;
    while (std::cin >> id) prompt.push_back(id);
    if (prompt.empty()) METINE_FAIL("empty prompt");
    std::vector<float> logits, layers;
    for (size_t k = 0; k < prompt.size(); k++) {
        layers.clear();
        logits = fwd(m, prompt[k], k + 1 == prompt.size() && argc == 6 ? &layers : nullptr);
    }
    if (argc == 6) write_layer_dump(argv[5], layers, (uint32_t)m.cfg.hidden);
    FILE *f = fopen(argv[3], "wb");
    if (!f || fwrite(logits.data(), 4, logits.size(), f) != logits.size() || fclose(f) != 0)
        METINE_FAIL("cannot write %s", argv[3]);
    int n_gen = atoi(argv[4]);
    for (int i = 0; i < n_gen; i++) {
        int32_t next = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        printf("%d\n", next);
        fflush(stdout);
        if (i + 1 < n_gen) logits = fwd(m, next, nullptr);
    }
    return 0;
}

static int run_greedy(QwenGpu &m, int n_gen) {
    std::vector<int32_t> prompt;
    int32_t id;
    while (std::cin >> id) prompt.push_back(id);
    if (prompt.empty() || n_gen < 1) METINE_FAIL("empty prompt or n_gen < 1");
    for (size_t k = 0; k + 1 < prompt.size(); k++) m.forward(prompt[k]);
    int32_t last = prompt.back();
    for (int done = 0; done < n_gen;) {
        uint32_t n = (uint32_t)std::min(16, n_gen - done);
        for (int32_t t : m.greedy(last, n, 0.0f, 1.0f)) printf("%d\n", t);
        fflush(stdout);
        done += (int)n;
        last = (int32_t)((const uint32_t *)m.tokens.cpu)[n];
    }
    return 0;
}

static void write_logits(const char *path, const float *l, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(l, 4, n, f) != n || fclose(f) != 0) METINE_FAIL("cannot write %s", path);
}

static int run_mtp(bool gpu, int argc, char **argv) {
    std::vector<int32_t> prompt;
    int32_t id;
    while (std::cin >> id) prompt.push_back(id);
    int k = atoi(argv[4]);
    if (prompt.size() < 2 || k < 1) METINE_FAIL("mtp dump needs >= 2 prompt tokens and k >= 1");
    std::vector<int32_t> out;
    if (gpu) {
        auto m = std::make_unique<QwenGpu>(argv[2], 4096);
        for (size_t i = 0; i + 1 < prompt.size(); i++) m->forward(prompt[i], nullptr, prompt[i + 1]);
        out = m->greedy_draft(prompt.back(), (uint32_t)k);
        write_logits(argv[3], (const float *)m->mtp_logits.cpu, (size_t)m->cfg.vocab);
    } else {
        if (argc != 6) METINE_FAIL("ref-mtp needs the MTP directory as fifth argument");
        QwenRef m(argv[2], argv[5]);
        auto argmax = [](const std::vector<float> &l) { return (int32_t)(std::max_element(l.begin(), l.end()) - l.begin()); };
        for (size_t i = 0; i + 1 < prompt.size(); i++) {
            m.forward(prompt[i]);
            m.mtp_forward(prompt[i + 1], (int)i, false);
        }
        out.push_back(argmax(m.forward(prompt.back())));
        int slot = (int)prompt.size() - 1;
        std::vector<float> l = m.mtp_forward(out.back(), slot, false);
        for (int j = 1; j <= k; j++) {
            out.push_back(argmax(l));
            if (j < k) l = m.mtp_forward(out.back(), slot + j, true);
        }
        write_logits(argv[3], l.data(), l.size());
    }
    for (int32_t t : out) printf("%d\n", t);
    return 0;
}

static int run_spec(int argc, char **argv) {
    std::vector<int32_t> prompt;
    int32_t id;
    while (std::cin >> id) prompt.push_back(id);
    int n_gen = atoi(argv[4]), k = argc == 6 ? atoi(argv[5]) : 2;
    if (prompt.size() < 2 || n_gen < 1 || k < 1) METINE_FAIL("spec dump needs >= 2 prompt tokens, n_gen >= 1, k >= 1");
    auto m = std::make_unique<QwenGpu>(argv[2], 4096);
    for (size_t i = 0; i + 1 < prompt.size(); i++) m->forward(prompt[i], nullptr, prompt[i + 1]);
    std::vector<int32_t> out, in(m->greedy_draft(prompt.back(), (uint32_t)k));
    out.push_back(in[0]);
    size_t steps = 0;
    while ((int)out.size() < n_gen) {
        const QwenGpu::SpecResult &r = m->spec_step(in, (uint32_t)k);
        out.insert(out.end(), r.emitted.begin(), r.emitted.end());
        in.assign(1, r.emitted.back());
        in.insert(in.end(), r.drafts.begin(), r.drafts.end());
        steps++;
    }
    out.resize(n_gen);
    for (int32_t t : out) printf("%d\n", t);
    METINE_LOG("spec: %zu verify steps, %.2f tokens per step", steps, (double)(n_gen - 1) / (double)steps);
    return 0;
}

int main(int argc, char **argv) {
    if ((argc == 5 || argc == 6) && strcmp(argv[1], "gpu-spec") == 0) return run_spec(argc, argv);
    if ((argc == 5 || argc == 6) && (strcmp(argv[1], "gpu-mtp") == 0 || strcmp(argv[1], "ref-mtp") == 0))
        return run_mtp(argv[1][0] == 'g', argc, argv);
    if (argc == 5 && strcmp(argv[1], "gpu-greedy") == 0) {
        auto m = std::make_unique<QwenGpu>(argv[2], 4096);
        return run_greedy(*m, atoi(argv[4]));
    }
    if (argc != 5 && argc != 6)
        METINE_FAIL("usage: qwen_dump <ref|gpu|gpu-greedy|ref-mtp|gpu-mtp|gpu-spec> <model_dir> <logits_out> <n_gen|k> [layers_out|mtp_dir|k]  (stdin: prompt ids)");
    if (strcmp(argv[1], "ref") == 0) {
        QwenRef m(argv[2]);
        return run(m, [](QwenRef &mm, int32_t t, std::vector<float> *l) { return mm.forward(t, l); }, argc, argv);
    }
    if (strcmp(argv[1], "gpu") == 0) {
        auto m = std::make_unique<QwenGpu>(argv[2], 4096);
        return run(*m, [](QwenGpu &mm, int32_t t, std::vector<float> *l) {
            const float *p = mm.forward(t, l);
            return std::vector<float>(p, p + mm.cfg.vocab);
        }, argc, argv);
    }
    METINE_FAIL("backend must be ref or gpu");
}
