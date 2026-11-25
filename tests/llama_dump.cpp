#include "llama.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#define FAIL(...)                                                                                              \
    do {                                                                                                       \
        fprintf(stderr, "[llama_dump] " __VA_ARGS__);                                                          \
        fprintf(stderr, "\n");                                                                                 \
        exit(1);                                                                                               \
    } while (0)

struct Capture {
    bool on = false;
    int n_layer = 0, n_embd = 0;
    std::vector<float> rows;
};

static bool on_tensor(ggml_tensor *t, bool ask, void *ud) {
    Capture &c = *(Capture *)ud;
    if (strncmp(t->name, "l_out-", 6) != 0) return false;
    if (ask) return c.on;
    int il = atoi(t->name + 6);
    if (t->type != GGML_TYPE_F32 || t->ne[0] != c.n_embd || il < 0 || il >= c.n_layer) FAIL("unexpected tensor %s", t->name);
    std::vector<float> all(ggml_nelements(t));
    ggml_backend_tensor_get(t, all.data(), 0, ggml_nbytes(t));
    std::copy(all.end() - c.n_embd, all.end(), c.rows.begin() + (size_t)il * c.n_embd);
    return true;
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) FAIL("usage: llama_dump <model.gguf> <logits_out> <n_gen> [layers_out]  (stdin: prompt ids)");
    std::vector<llama_token> prompt;
    int id;
    while (std::cin >> id) prompt.push_back(id);
    if (prompt.empty()) FAIL("empty prompt");
    int n_gen = atoi(argv[3]);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) FAIL("cannot load %s", argv[1]);
    Capture cap;
    cap.n_layer = llama_model_n_layer(model);
    cap.n_embd = llama_model_n_embd(model);
    cap.rows.assign((size_t)cap.n_layer * cap.n_embd, NAN);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 1;
    cp.n_ubatch = 1;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.cb_eval = on_tensor;
    cp.cb_eval_user_data = &cap;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) FAIL("cannot create context");
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_batch_ext *batch = llama_batch_ext_init(ctx);
    llama_pos pos = 0;
    auto step = [&](llama_token t) {
        llama_batch_ext_clear(batch);
        int32_t idx = llama_batch_ext_add_token(batch, 0, t);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) || !llama_batch_ext_set_output_logits(batch, idx, true))
            FAIL("cannot build batch");
        pos++;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) FAIL("llama_process failed");
        const float *l = llama_get_logits_ith(ctx, -1);
        return std::vector<float>(l, l + n_vocab);
    };
    std::vector<float> logits;
    for (size_t k = 0; k < prompt.size(); k++) {
        cap.on = argc == 5 && k + 1 == prompt.size();
        logits = step(prompt[k]);
    }
    cap.on = false;
    if (argc == 5) {
        uint32_t hdr[3] = {0x444c354d, (uint32_t)cap.n_layer, (uint32_t)cap.n_embd};
        FILE *f = fopen(argv[4], "wb");
        if (!f || fwrite(hdr, 4, 3, f) != 3 || fwrite(cap.rows.data(), 4, cap.rows.size(), f) != cap.rows.size() || fclose(f) != 0)
            FAIL("cannot write %s", argv[4]);
    }
    FILE *f = fopen(argv[2], "wb");
    if (!f || fwrite(logits.data(), 4, logits.size(), f) != logits.size() || fclose(f) != 0) FAIL("cannot write %s", argv[2]);
    for (int i = 0; i < n_gen; i++) {
        llama_token next = (llama_token)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        printf("%d\n", next);
        fflush(stdout);
        if (i + 1 < n_gen) logits = step(next);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
