#include "../src/chat.h"
#include "../src/log.h"
#include "../src/qwen_gpu.h"
#include "../src/tokenizer.h"

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

const char *kPrompts[][2] = {
    {"code", "Write a Python function that parses an ISO 8601 date string and returns a datetime, with unit tests."},
    {"code", "Implement a thread-safe LRU cache in C++ with get and put methods."},
    {"code", "Write a SQL query that returns the top 5 customers by total order value in 2024, with the table schema."},
    {"code", "Write a JavaScript debounce function and show how to use it with a search input."},
    {"chat", "Explain how a refrigerator works to a ten-year-old."},
    {"chat", "用三段话介绍上海的历史。"},
};

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}

int main(int argc, char **argv) {
    if (argc != 4) METINE_FAIL("usage: mtp_accept <mtw_dir> <n_gen> <k_max>");
    const std::string dir = argv[1];
    const int n_gen = atoi(argv[2]), kmax = atoi(argv[3]);
    if (n_gen < 8 || kmax < 1 || kmax > 8) METINE_FAIL("n_gen >= 8 and 1 <= k_max <= 8");
    Tokenizer tok(dir + "/tokenizer.json");
    const int32_t im_end = tok.token_to_id.at("<|im_end|>");
    std::vector<double> accepted[2], steps[2];
    for (int c = 0; c < 2; c++) {
        accepted[c].assign(kmax + 1, 0.0);
        steps[c].assign(1, 0.0);
    }
    double t_step = 0, t_draft = 0;
    int n_step = 0, n_draft = 0;
    for (const auto &pr : kPrompts) {
        int cls = std::string(pr[0]) == "code" ? 0 : 1;
        std::vector<int32_t> prompt = tok.encode(render_qwen_chat({{"user", pr[1], "", "", "", Json()}}, ChatOptions{false, "xhigh", true, Json()}));
        auto m = std::make_unique<QwenGpu>(dir, 4096);
        for (size_t i = 0; i + 1 < prompt.size(); i++) m->forward(prompt[i], nullptr, prompt[i + 1]);
        std::vector<int32_t> gen;
        std::vector<std::vector<int32_t>> drafts;
        int32_t last = prompt.back();
        for (int s = 0; s < n_gen; s++) {
            double t0 = now();
            const std::vector<int32_t> &v = m->greedy_draft(last, (uint32_t)kmax);
            double dt = now() - t0;
            if (s > 0) {
                t_draft += dt;
                n_draft++;
            }
            gen.push_back(v[0]);
            drafts.emplace_back(v.begin() + 1, v.end());
            last = v[0];
            if (last == im_end) break;
        }
        for (int s = 0; s < 4 && (size_t)s < gen.size(); s++) {
            double t0 = now();
            m->forward(gen[s]);
            t_step += now() - t0;
            n_step++;
        }
        int scored = 0;
        for (size_t s = 0; s + 1 + kmax <= gen.size(); s++) {
            int a = 0;
            while (a < kmax && drafts[s][a] == gen[s + 1 + a]) a++;
            for (int k = 1; k <= kmax; k++) accepted[cls][k] += std::min(a, k);
            steps[cls][0] += 1;
            scored++;
        }
        METINE_LOG("%s prompt: %zu tokens generated, %d steps scored", pr[0], gen.size(), scored);
    }
    double ms_main = 1e3 * t_step / n_step, ms_mtp = (1e3 * t_draft / n_draft - ms_main) / kmax;
    printf("main step %.2f ms, mtp draft step %.2f ms (from %d main steps, %d draft calls with k=%d)\n\n", ms_main, ms_mtp, n_step,
           n_draft, kmax);
    printf("| text | k | accepted per step | tokens per verify | est. speedup (verify +3 ms/token) |\n|---|---|---|---|---|\n");
    for (int c = 0; c < 2; c++)
        for (int k = 1; k <= kmax; k++) {
            double acc = accepted[c][k] / steps[c][0], per = 1 + acc;
            double cost = ms_main + k * ms_mtp + k * 3.0;
            printf("| %s | %d | %.2f | %.2f | %.2f |\n", c ? "chat" : "code", k, acc, per, per * ms_main / cost);
        }
    return 0;
}
