#pragma once
#include "gpu.h"
#include "inkling_ref.h"

#include <string>
#include <vector>

const uint32_t kInkPrefill = 128;

struct InklingGpu {
    struct LayerW {
        bool full = false, mx = false;
        const Tensor *attn_in = nullptr, *k_in = nullptr, *v_in = nullptr, *attn_out = nullptr, *norm[3] = {}, *ffn_norm = nullptr;
        const Tensor *q_scale = nullptr, *rel_scale = nullptr, *rel_proj = nullptr, *k_conv = nullptr, *v_conv = nullptr, *attn_conv = nullptr,
                     *ffn_conv = nullptr;
        const Tensor *attn_query = nullptr, *ffn_query = nullptr, *router = nullptr, *router_bias = nullptr;
        const Tensor *w13 = nullptr, *s13 = nullptr, *f13 = nullptr, *w2 = nullptr, *s2 = nullptr, *f2 = nullptr, *ctrl[4][3] = {};
    };
    struct VisitBufs {
        GpuBuf kc, vc, hist[4];
        uint32_t cap = 0;
    };
    InklingConfig cfg;
    WeightFile wf;
    Gpu gpu;
    uint32_t max_ctx;
    std::vector<LayerW> layers;
    std::vector<VisitBufs> visits;
    const Tensor *embed = nullptr, *unembed = nullptr, *embed_norm = nullptr, *final_norm = nullptr, *out_query = nullptr;
    GpuBuf slots, mixed, src, proj, q, r, part, att, msgs, msgq, z, scores, counter, ids, wts, xn, act, logits, top, seen, tokens;
    GpuBuf pslots, pmixed, psrc, pproj, pq, pr, patt, pmsgs, pz, pscores, pcounter, pids, pwts, pxn, offs, list, pact, ppart, py, ptok;
    int pos = 0;

    InklingGpu(const std::string &dir, uint32_t max_ctx);
    int32_t step(int32_t token);
    int32_t prefill(const int32_t *toks, uint32_t n);
    std::vector<float> read_logits() const;
    void reset();

  private:
    void encode_forward();
    void encode_final();
    void encode_visit(int li, int vi, int msg_layer);
    void encode_chunk(uint32_t T);
    void encode_visit_b(int li, int vi, int msg_layer, uint32_t T);
};
