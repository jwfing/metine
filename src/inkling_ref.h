#pragma once
#include "weights.h"

#include <string>
#include <vector>

struct InklingConfig {
    int hidden = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0, d_rel = 0, rel_extent = 0, window = 0, conv = 0;
    int experts = 0, top_k = 0, ffn = 0, vocab = 0, vocab_unpadded = 0, block = 0;
    int loop_start = 0, loop_end = 0, passes = 0, gate_rank = 0;
    float eps = 0, qk_clip = 0, rel_clip = 0, log_alpha = 0, log_floor = 0, route_scale = 0;
    float gate_softcap = 0, up_softcap = 0, final_softcap = 0;
    int visits() const { return layers + (passes - 1) * (loop_end - loop_start); }
};

InklingConfig load_inkling_config(const std::string &dir);

struct InklingRef {
    struct Mat {
        const Tensor *w = nullptr, *scale = nullptr;
        std::vector<float> factor;
        int64_t rows = 0, cols = 0, off = 0;
        void row(int64_t r, float *out) const;
    };
    struct Layer {
        bool full = false;
        Mat wq, wk, wv, wo, gate, wr, sink, k_dyn, v_dyn, w13, w2;
        bool interleaved = false;
        std::vector<float> norm[3], ffn_norm, q_scale, rel_scale, rel_proj, k_conv, v_conv, attn_conv, ffn_conv;
        std::vector<float> attn_query, ffn_query, router, router_bias, msg_query, ctrl[4][3];
    };
    struct Proj {
        std::vector<float> q, k, v, r, sink, gate, kd, vd;
    };
    struct Visit {
        std::vector<float> k, v, hist[4];
    };
    InklingConfig cfg;
    WeightFile wf;
    std::vector<Layer> layers;
    std::vector<Visit> visits;
    Mat embed, unembed;
    std::vector<float> embed_norm, final_norm, out_query;
    int pos = 0;

    explicit InklingRef(const std::string &path);
    std::vector<float> forward(int32_t token, std::vector<float> *visit_out = nullptr);
    std::vector<float> attend(const Layer &L, Visit &V, Proj &pj) const;
    void moe(const Layer &L, const float *mn, float *f) const;
    std::vector<float> visit(int li, int vi, const std::vector<float> &h, std::vector<std::vector<float>> &blocks,
                             const float *msgs);
};
