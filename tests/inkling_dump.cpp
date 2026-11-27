#include "../src/inkling_ref.h"
#include "../src/log.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

static std::vector<float> read_floats(FILE *f, size_t n) {
    std::vector<float> v(n);
    if (fread(v.data(), 4, n, f) != n) METINE_FAIL("inkling_dump: input truncated");
    return v;
}

int main(int argc, char **argv) {
    if (argc >= 5 && strcmp(argv[1], "layer") == 0) {
        InklingRef m(argv[2]);
        FILE *in = fopen(argv[3], "rb"), *out = fopen(argv[4], "wb");
        if (!in || !out) METINE_FAIL("inkling_dump: cannot open %s or %s", argv[3], argv[4]);
        int32_t hdr[5];
        if (fread(hdr, 4, 5, in) != 5) METINE_FAIL("inkling_dump: bad layer input");
        const int li = hdr[0], vi = hdr[1], T = hdr[2], nb = hdr[3], with_msgs = hdr[4], H = m.cfg.hidden;
        for (int t = 0; t < T; t++) {
            std::vector<float> h = read_floats(in, (size_t)H), flat = read_floats(in, (size_t)nb * H);
            std::vector<std::vector<float>> blocks;
            for (int b = 0; b < nb; b++) blocks.emplace_back(flat.begin() + (long)b * H, flat.begin() + (long)(b + 1) * H);
            std::vector<float> msgs = with_msgs ? read_floats(in, (size_t)4 * H) : std::vector<float>();
            m.pos = t;
            std::vector<float> y = m.visit(li, vi, h, blocks, with_msgs ? msgs.data() : nullptr);
            if (fwrite(y.data(), 4, y.size(), out) != y.size()) METINE_FAIL("inkling_dump: write failed");
        }
        fclose(in);
        if (fclose(out) != 0) METINE_FAIL("inkling_dump: write failed");
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "argmax") == 0) {
        InklingRef m(argv[2]);
        int32_t t;
        int n = 0;
        while (std::cin >> t && ++n) {
            std::vector<float> l = m.forward(t);
            printf("%d\n", (int)(std::max_element(l.begin(), l.end()) - l.begin()));
            fflush(stdout);
        }
        if (n == 0) METINE_FAIL("inkling_dump: empty input");
        return 0;
    }
    if ((argc != 5 && argc != 6) || strcmp(argv[1], "run") != 0) METINE_FAIL("usage: inkling_dump run <model> <logits_out> <n_gen> [visits_out] | layer <model> <in> <out> | argmax <model>");
    InklingRef m(argv[2]);
    std::vector<int32_t> prompt;
    int32_t id;
    while (std::cin >> id) prompt.push_back(id);
    if (prompt.empty()) METINE_FAIL("inkling_dump: empty prompt");
    std::vector<float> logits, visits;
    for (size_t k = 0; k < prompt.size(); k++) {
        visits.clear();
        logits = m.forward(prompt[k], k + 1 == prompt.size() && argc == 6 ? &visits : nullptr);
    }
    if (argc == 6) {
        uint32_t hdr[3] = {0x444c354d, (uint32_t)(visits.size() / m.cfg.hidden), (uint32_t)m.cfg.hidden};
        FILE *f = fopen(argv[5], "wb");
        if (!f || fwrite(hdr, 4, 3, f) != 3 || fwrite(visits.data(), 4, visits.size(), f) != visits.size() || fclose(f) != 0)
            METINE_FAIL("inkling_dump: cannot write %s", argv[5]);
    }
    FILE *f = fopen(argv[3], "wb");
    if (!f || fwrite(logits.data(), 4, logits.size(), f) != logits.size() || fclose(f) != 0) METINE_FAIL("inkling_dump: cannot write %s", argv[3]);
    for (int i = 0; i < atoi(argv[4]); i++) {
        int32_t next = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        printf("%d\n", next);
        fflush(stdout);
        if (i + 1 < atoi(argv[4])) logits = m.forward(next);
    }
    return 0;
}
