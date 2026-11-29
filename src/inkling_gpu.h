#pragma once
#include "gpu.h"
#include "inkling_ref.h"

#include <string>
#include <vector>

const uint32_t kInkPrefillMax = 2048, kInkSmallPrefill = 1, kSpecMax = 8;
const uint32_t kRelPad = 160;
const uint32_t kTopGroups = 128, kInkDenseGemv = 16;

struct SampleParams {
    uint32_t vocab, k, groups, slot;
    float presence, repetition;
};

struct Q8MParams {
    uint32_t k, rows, T, in_tok, out_tok, row_out0;
};

struct InkTune {
    uint32_t chunk = kInkPrefillMax, dense_gemv = kInkDenseGemv, attn_scalar = kInkDenseGemv, expert_gemv = 4;
    bool dense_mm = false;

    static InkTune defaults(bool tensor);
    void apply(const std::string &spec);
    std::string spec() const;
    static std::string path(const std::string &dir, const Device &d, bool tensor);
};

struct InklingGpu {
    struct LayerW {
        bool full = false, mx = false;
        const Tensor *attn_in = nullptr, *k_in = nullptr, *v_in = nullptr, *attn_out = nullptr, *norm[3] = {}, *ffn_norm = nullptr;
        const Tensor *q_scale = nullptr, *rel_scale = nullptr, *rel_proj = nullptr, *k_conv = nullptr, *v_conv = nullptr, *attn_conv = nullptr,
                     *ffn_conv = nullptr;
        const Tensor *attn_query = nullptr, *ffn_query = nullptr, *router = nullptr, *router_bias = nullptr;
        const Tensor *w13 = nullptr, *s13 = nullptr, *f13 = nullptr, *w2 = nullptr, *s2 = nullptr, *f2 = nullptr, *ctrl[4][3] = {};
        GpuBuf rel_pad;
    };
    struct VisitBufs {
        GpuBuf kc, vc, hist[4], hlog[4];
        uint32_t cap = 0, keep = 0;
    };
    InklingConfig cfg;
    WeightFile wf;
    Gpu gpu;
    uint32_t max_ctx, chunk = 0;
    InkTune tune;
    bool tensor = true;
    std::vector<LayerW> layers;
    std::vector<VisitBufs> visits;
    const Tensor *embed = nullptr, *unembed = nullptr, *embed_norm = nullptr, *final_norm = nullptr, *out_query = nullptr;
    GpuBuf slots, mixed, src, proj, q, r, part, att, msgs, msgq, z, scores, counter, ids, wts, xn, act, logits, top, seen, scratch_seen, tokens;
    GpuBuf pslots, pmixed, psrc, pproj, pq, pr, patt, pmsgs, pz, pscores, pcounter, pids, pwts, pxn, offs, list, chunks, pact, ppart, py, pnorm, ptok;
    GpuBuf pfeat, plog, vtok, pxg, pag, pnorm_h, patt_h, pu, pfg;
    int pos = 0;
    bool feats = false;
    int feat_visit[3] = {-1, -1, -1};
    float presence = 0.0f, repetition = 1.0f;
    std::vector<uint8_t> snap;

    InklingGpu(const std::string &dir, uint32_t max_ctx, bool tune_file = true);
    int32_t step(int32_t token);
    int32_t prefill(const int32_t *toks, uint32_t n);
    void snapshot(const std::vector<int32_t> &toks);
    void write_snapshot(const std::string &path);
    uint32_t load_state(const std::string &path, const std::vector<int32_t> &prompt);
    uint32_t restore(const std::vector<uint8_t> &s, const std::vector<int32_t> &prompt, const std::string &src);
    std::vector<float> read_logits() const;
    const float *plog_rows() const { return (const float *)plog.cpu; }
    void reset();
    void warmup();
    void encode_chunk(uint32_t T);
    void encode_final(bool generated);
    void encode_rows_out(uint32_t T);
    void encode_verify(uint32_t T);
    void encode_rollback(uint32_t keep);
    void encode_softcap(uint32_t rows);

  private:
    template <typename F> void state_segments(uint32_t n_pos, F &&f);
    void encode_forward(bool generated);
    void encode_visit(int li, int vi, int msg_layer);
    void encode_visit_b(int li, int vi, int msg_layer, uint32_t T);
};
