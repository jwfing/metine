#pragma once
#include "inkling_gpu.h"

#include <string>
#include <vector>

struct DsparkGpu {
    struct Layer {
        bool swa = false;
        const Tensor *attn_norm, *wq, *wk, *wv, *wo, *q_norm, *k_norm, *ffn_norm, *gate, *up, *down, *ctx_mix, *ctx_norm, *k_ctx, *v_ctx, *k_ctx_norm;
    };
    InklingGpu &t;
    WeightFile wf;
    std::vector<Layer> layers;
    const Tensor *mask = nullptr, *tok_norm = nullptr, *out_norm = nullptr, *w1 = nullptr, *w2 = nullptr, *w2b = nullptr, *joint = nullptr, *jointb = nullptr;
    const Tensor *mctx_mix = nullptr, *mctx_norm = nullptr;
    uint32_t block = 0, window = 0, ffn = 0, rank = 0;
    float theta = 0, eps = 0, cap = 0;
    GpuBuf kc[3], vc[3], mixb, kvb, x, xn, qkv, q, att, y, gu, act, hid, base, col, top, jout, state, markov, frnn;
    uint32_t keep = 0, inject_pos = 0, inject_rows = 0;
    uint64_t rounds = 0, accepted = 0;

    DsparkGpu(InklingGpu &target, const std::string &gguf);
    int32_t prefill(const int32_t *toks, uint32_t n);
    std::vector<int32_t> step(int32_t last, uint32_t n);
    const float *draft_verify(int32_t last, uint32_t n);
    const int32_t *drafts() const { return (const int32_t *)t.ptok.cpu + 1; }
    void commit(uint32_t a);
    void snapshot(uint32_t n, std::vector<uint8_t> &out);
    void restore(const std::vector<uint8_t> &s, uint32_t n);

  private:
    uint32_t round_pos = 0, round_n = 0;
    template <typename F> void state_segments(uint32_t n, F &&f);
    void q8(const Tensor &w, uint64_t x, uint64_t out, uint32_t k, uint32_t rows, uint32_t T, uint32_t in_tok, uint32_t out_tok, uint32_t row0);
    void encode_inject(uint32_t pos0, uint32_t T);
    void encode_draft(uint32_t pos0, uint32_t n);
};
