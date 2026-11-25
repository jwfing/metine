#include "../src/log.h"
#include "../src/qwen_ref.h"

#include <algorithm>
#include <cstdio>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 4) M5E_FAIL("usage: qwen_ref_dump <model_dir> <logits_out> <n_gen>  (stdin: prompt ids)");
    QwenRef m(argv[1]);
    std::vector<int32_t> prompt;
    int32_t id;
    while (std::cin >> id) prompt.push_back(id);
    if (prompt.empty()) M5E_FAIL("empty prompt");
    std::vector<float> logits;
    for (int32_t t : prompt) logits = m.forward(t);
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
