#include "../src/log.h"
#include "../src/qwen_ref.h"

#include <algorithm>
#include <cstdio>
#include <iostream>

static void write_layer_dump(const char *path, const std::vector<float> &v, uint32_t width) {
    uint32_t hdr[3] = {0x444c354d, (uint32_t)(v.size() / width), width};
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(hdr, 4, 3, f) != 3 || fwrite(v.data(), 4, v.size(), f) != v.size() || fclose(f) != 0)
        M5E_FAIL("cannot write %s", path);
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5)
        M5E_FAIL("usage: qwen_ref_dump <model_dir> <logits_out> <n_gen> [layers_out]  (stdin: prompt ids)");
    QwenRef m(argv[1]);
    std::vector<int32_t> prompt;
    int32_t id;
    while (std::cin >> id) prompt.push_back(id);
    if (prompt.empty()) M5E_FAIL("empty prompt");
    std::vector<float> logits, layers;
    for (size_t k = 0; k < prompt.size(); k++) {
        layers.clear();
        logits = m.forward(prompt[k], k + 1 == prompt.size() && argc == 5 ? &layers : nullptr);
    }
    if (argc == 5) write_layer_dump(argv[4], layers, (uint32_t)m.cfg.hidden);
    FILE *f = fopen(argv[2], "wb");
    if (!f || fwrite(logits.data(), 4, logits.size(), f) != logits.size() || fclose(f) != 0)
        M5E_FAIL("cannot write %s", argv[2]);
    int n_gen = atoi(argv[3]);
    for (int i = 0; i < n_gen; i++) {
        int32_t next = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        printf("%d\n", next);
        fflush(stdout);
        M5E_LOG("gen %d/%d token %d", i + 1, n_gen, next);
        if (i + 1 < n_gen) logits = m.forward(next);
    }
    return 0;
}
