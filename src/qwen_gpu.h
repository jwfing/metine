#pragma once
#include "gpu.h"
#include "qwen_ref.h"
#include "sampler.h"

#include <functional>
#include <random>
#include <string>
#include <vector>

const uint32_t kMtpDraft = 7, kDraftStage = 2;

struct QwenGpu {
    QwenConfig cfg;
    WeightFile wf;
    Gpu gpu;
    uint32_t max_ctx;
    struct QMat {
        const Tensor *w = nullptr, *sb = nullptr;
        uint32_t rows = 0, k = 0, off = 0;
        std::string type;
    };
    struct Layer {
        bool linear = false;
        const Tensor *in_norm = nullptr, *post_norm = nullptr;
        std::vector<QMat> proj_in, ffn_in;
        QMat proj_out, down;
        const Tensor *conv = nullptr, *ssm_a = nullptr, *dt_bias = nullptr, *gnorm = nullptr;
        const Tensor *q_norm = nullptr, *k_norm = nullptr;
        GpuBuf conv_state[2], ssm[2], hist, kcache, vcache;
        uint32_t cur = 0;
    };
    std::vector<Layer> layers;
    QMat embed, lm_head;
    const Tensor *final_norm = nullptr;
    GpuBuf x, proj, lin_y, ffn, q, part, att, logits, tokens, seen, top;
    uint32_t pos = 0, last_base = 0, last_nb = 0;
    bool tiled = false;
    bool has_mtp = false;
    Layer mtp;
    QMat mtp_fc;
    const Tensor *mtp_enorm = nullptr, *mtp_hnorm = nullptr, *mtp_norm = nullptr;
    GpuBuf e, cat, mtp_x, mtp_logits, scratch_seen, lse, conf;
    GpuBuf pf_x, pf_a, pf_as, pf_proj, pf_y, pf_q, pf_ffn;
    uint32_t prefill_chunk = 512;
    // Hidden-state capture for DSpine: after each listed layer, x rows are copied to cap (row stride cap_layers.size() * hidden).
    std::vector<int32_t> cap_layers;
    GpuBuf cap;
    std::function<void(uint32_t pos, uint32_t rows)> on_prefill_chunk;
    bool tensor = true;
    std::vector<uint8_t> snap;

    QwenGpu(const std::string &mtw_dir, uint32_t max_ctx);
    const float *forward(int32_t token, std::vector<float> *layer_out = nullptr, int32_t next = -1);
    const std::vector<Candidate> &forward_top(int32_t token, uint32_t k, float presence, float repetition);
    const std::vector<int32_t> &greedy(int32_t token, uint32_t n, float presence, float repetition);
    const std::vector<int32_t> &greedy_draft(int32_t token, uint32_t k);
    uint32_t max_batch() const;
    const float *forward_batch(const int32_t *toks, uint32_t nb);
    const std::vector<int32_t> &verify(const int32_t *toks, uint32_t nb);
    struct SpecResult {
        std::vector<int32_t> emitted, drafts;
        std::vector<std::vector<Candidate>> q;
    };
    const SpecResult &spec_step(const std::vector<int32_t> &in, uint32_t kmax);
    const SpecResult &spec_commit(const std::vector<int32_t> &emitted, uint32_t kmax);
    void mark_seen(int32_t token);
    bool set_draft_sampling(const SamplerParams *sp);
    void note_acceptance(uint32_t accepted, uint32_t drafted);
    void reset();
    void set_capture(const std::vector<int32_t> &layers);
    void warmup();
    void prefill(const int32_t *toks, uint32_t n, const int32_t *next);
    void snapshot(const std::vector<int32_t> &toks, bool with_mtp);
    void prepare_snapshot(uint32_t tokens, bool with_mtp);
    void write_snapshot(const std::string &path);
    uint32_t load_state(const std::string &path, const std::vector<int32_t> &prompt, bool need_mtp);
    uint32_t restore(const std::vector<uint8_t> &s, const std::vector<int32_t> &prompt, bool need_mtp, const std::string &src);

private:
    friend struct DspineGpu;
    std::vector<Candidate> top_out;
    std::vector<int32_t> greedy_out;
    SpecResult spec;
    uint32_t chain_s0 = 0, chain_p0 = 0;
    bool draft_sample = false;
    SamplerParams draft_params;
    std::mt19937_64 draft_rng;
    float acc_s = 0.0f, acc_f = 0.0f;
    GpuBuf unif, qdist;
    void fill_uniforms();
    void adapt_drafts(uint32_t n, uint32_t kmax);
    void encode_embed(uint32_t slot, uint64_t out);
    void state_segments(bool with_mtp, uint32_t n, const std::function<void(uint8_t *, uint64_t)> &f);
    uint64_t snapshot_bytes(uint32_t tokens, bool with_mtp);
    void encode_layer(Layer &L, uint64_t xa, uint32_t p, uint32_t nb);
    void encode_batch(const int32_t *toks, uint32_t nb);
    void encode_prefill_layer(Layer &L, uint64_t xa, uint32_t p, uint32_t rows);
    void gemm(const QMat &m, uint64_t in, uint32_t in_stride, const Tensor *norm, bool swiglu, uint64_t out, bool add, uint32_t rows);
    void gemv_batch(const char *mode, const QMat &m, uint64_t in, uint64_t out, const Tensor *norm, uint32_t nb);
    void encode_step(uint32_t slot, std::vector<float> *layer_out);
    void encode_mtp(uint32_t slot, uint32_t p, uint32_t nb, uint64_t src, const Tensor *src_norm, bool draft);
    void encode_deltanet(Layer &L, uint64_t pa, uint32_t nb, bool write_y);
    void encode_rollback(uint32_t a);
    void encode_capture(size_t layer, uint64_t src, uint32_t rows);
    void gemv(const char *mode, const QMat &m, uint64_t in, uint64_t out, const Tensor *norm);
    void encode_top(uint64_t logits_addr, uint32_t k, float presence, float repetition);
};
