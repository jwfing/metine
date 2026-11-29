#include "dspark_gpu.h"

#include "dequant.h"
#include "log.h"

#include <cmath>
#include <cstring>
#include <unordered_map>

namespace {

struct DspMixParams {
    uint32_t h, T, tmax;
    float eps;
};

struct DspQkvParams {
    uint32_t hq, hkv, pos0, in_tok, off_k, off_v, cap;
    float eps, theta;
};

struct DspAttnParams {
    uint32_t hq, hkv, lo, hi, cap;
    float scale;
};

struct DspEmbedParams {
    uint32_t h;
    float eps;
};

struct DspNormParams {
    uint32_t h, add;
    float eps;
};

struct DspJointParams {
    uint32_t rank, h, rows, step;
};

struct DspW2Params {
    uint32_t vocab, rank, row;
    float cap;
};

const uint32_t kHeads = 24, kKvHeads = 8, kHead = 128;

const GgufValue &meta(const WeightFile &wf, const std::string &key) {
    for (const auto &kv : wf.gguf_meta)
        if (kv.first == key) return kv.second;
    MINF_FAIL("dspark: gguf has no %s", key.c_str());
}

double num(const GgufValue &v) { return v.type == 6 || v.type == 12 ? v.f : v.type == 1 || v.type == 3 || v.type == 5 || v.type == 11 ? (double)v.i : (double)v.u; }

}

DsparkGpu::DsparkGpu(InklingGpu &target, const std::string &gguf) : t(target), wf(load_weights(gguf)) {
    const InklingConfig &c = t.cfg;
    const uint32_t H = c.hidden;
    if (wf.format != "gguf" || meta(wf, "general.architecture").s != "dflash") MINF_FAIL("dspark: %s is not a dflash gguf", gguf.c_str());
    auto u = [&](const std::string &k) { return (uint32_t)num(meta(wf, "dflash." + k)); };
    auto flag = [&](const std::string &k) { return meta(wf, "dflash." + k).u != 0; };
    block = u("block_size"), window = u("attention.sliding_window"), ffn = u("feed_forward_length");
    theta = (float)num(meta(wf, "dflash.rope.freq_base")), eps = (float)num(meta(wf, "dflash.attention.layer_norm_rms_epsilon"));
    cap = (float)num(meta(wf, "dflash.final_logit_softcapping"));
    const GgufValue &tl = meta(wf, "dflash.target_layers"), &pat = meta(wf, "dflash.attention.sliding_window_pattern");
    const int nl = (int)u("block_count");
    if (u("embedding_length") != H || u("attention.head_count") != kHeads || u("attention.head_count_kv") != kKvHeads || u("attention.key_length") != kHead ||
        u("attention.value_length") != kHead || u("rope.dimension_count") != kHead || nl != 3 || (int)pat.arr.size() != nl || tl.arr.size() != 4 ||
        num(tl.arr[3]) != c.visits() || block < 2 || block > kSpecMax || !flag("has_markov_context") || flag("sample_from_anchor") || flag("has_confidence_head") ||
        cap <= 0)
        MINF_FAIL("dspark: unsupported draft (needs the inkling2 dspark layout: 3 layers, 24/8 heads of 128, rnn markov head with context, no confidence head)");
    const int core = c.loop_end - c.loop_start;
    for (int k = 0; k < 3; k++) {
        const int tv = (int)num(tl.arr[k]);
        if (tv < 0 || tv >= c.visits()) MINF_FAIL("dspark: target layer %d outside 0..%d", tv, c.visits() - 1);
        t.feat_visit[k] = tv < c.loop_end ? tv : tv < c.loop_end + (c.passes - 1) * core ? c.layers + tv - c.loop_end : tv - (c.passes - 1) * core;
    }
    std::unordered_map<std::string, const Tensor *> by;
    for (const Tensor &x : wf.tensors) by[x.name] = &x;
    auto want = [&](const std::string &n, DType d, int64_t rows, int64_t cols) {
        auto it = by.find(n);
        if (it == by.end()) MINF_FAIL("dspark: missing tensor %s", n.c_str());
        const Tensor *x = it->second;
        if (x->dtype != d || tensor_rows(*x) != rows || tensor_cols(*x) != cols)
            MINF_FAIL("dspark: %s is %s %lldx%lld, expected %s %lldx%lld", n.c_str(), dtype_name(x->dtype), (long long)tensor_rows(*x), (long long)tensor_cols(*x),
                     dtype_name(d), (long long)rows, (long long)cols);
        return x;
    };
    const int64_t V = c.vocab_unpadded, Q = kHeads * kHead, KV = kKvHeads * kHead;
    auto w1_it = by.find("markov_w1.weight");
    if (w1_it == by.end()) MINF_FAIL("dspark: missing tensor markov_w1.weight");
    rank = (uint32_t)tensor_cols(*w1_it->second);
    if (rank % 32 || 2 * rank + 2 * H > 5120) MINF_FAIL("dspark: markov rank %u unsupported", rank);
    w1 = want("markov_w1.weight", DType::BF16, V, rank);
    w2 = want("markov_w2.weight", DType::BF16, V, rank);
    w2b = want("markov_w2.bias", DType::F32, 1, V);
    joint = want("joint_proj.weight", DType::BF16, 3 * rank, 2 * rank + 2 * H);
    jointb = want("joint_proj.bias", DType::F32, 1, 3 * rank);
    mctx_mix = want("markov_ctx_mix.weight", DType::F32, 1, 4);
    mctx_norm = want("markov_ctx_norm.weight", DType::F32, 1, H);
    mask = want("mask_embd.weight", DType::F32, block - 1, H);
    tok_norm = want("token_embd_norm.weight", DType::F32, 1, H);
    out_norm = want("output_norm.weight", DType::F32, 1, H);
    layers.resize(nl);
    for (int l = 0; l < nl; l++) {
        Layer &L = layers[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        L.swa = pat.arr[l].u != 0;
        L.attn_norm = want(p + "attn_norm.weight", DType::F32, 1, H);
        L.wq = want(p + "attn_q.weight", DType::Q8_0, Q, H);
        L.wk = want(p + "attn_k.weight", DType::Q8_0, KV, H);
        L.wv = want(p + "attn_v.weight", DType::Q8_0, KV, H);
        L.wo = want(p + "attn_output.weight", DType::Q8_0, H, Q);
        L.q_norm = want(p + "attn_q_norm.weight", DType::F32, 1, kHead);
        L.k_norm = want(p + "attn_k_norm.weight", DType::F32, 1, kHead);
        L.ffn_norm = want(p + "ffn_norm.weight", DType::F32, 1, H);
        L.gate = want(p + "ffn_gate.weight", DType::Q8_0, ffn, H);
        L.up = want(p + "ffn_up.weight", DType::Q8_0, ffn, H);
        L.down = want(p + "ffn_down.weight", DType::Q8_0, H, ffn);
        L.ctx_mix = want(p + "ctx_mix.weight", DType::F32, 1, 4);
        L.ctx_norm = want(p + "ctx_norm.weight", DType::F32, 1, H);
        L.k_ctx = want(p + "attn_k_ctx.weight", DType::Q8_0, KV, H);
        L.v_ctx = want(p + "attn_v_ctx.weight", DType::Q8_0, KV, H);
        L.k_ctx_norm = want(p + "attn_k_ctx_norm.weight", DType::F32, 1, kHead);
    }
    Gpu &gpu = t.gpu;
    gpu.map_weights(wf, UINT64_MAX);
    const uint64_t TM = t.chunk, S = kSpecMax;
    for (int l = 0; l < nl; l++) {
        kc[l] = gpu.alloc_buffer((uint64_t)KV * t.max_ctx * 2);
        vc[l] = gpu.alloc_buffer((uint64_t)KV * t.max_ctx * 2);
    }
    mixb = gpu.alloc_buffer(4 * TM * H * 4);
    kvb = gpu.alloc_buffer(3 * TM * 2 * KV * 4);
    x = gpu.alloc_buffer(S * H * 4);
    xn = gpu.alloc_buffer(S * H * 4);
    y = gpu.alloc_buffer(S * H * 4);
    hid = gpu.alloc_buffer(S * H * 4);
    qkv = gpu.alloc_buffer(S * (Q + 2 * KV) * 4);
    q = gpu.alloc_buffer(S * Q * 4);
    att = gpu.alloc_buffer(S * Q * 4);
    gu = gpu.alloc_buffer(S * 2 * ffn * 4);
    act = gpu.alloc_buffer(S * ffn * 4);
    base = gpu.alloc_buffer(S * V * 4);
    col = gpu.alloc_buffer(V * 4);
    top = gpu.alloc_buffer(kTopGroups * 8);
    jout = gpu.alloc_buffer(3 * rank * 4);
    state = gpu.alloc_buffer(rank * 4);
    markov = gpu.alloc_buffer(rank * 4);
    frnn = gpu.alloc_buffer(H * 4);
    t.feats = true;
    t.gpu.check_budget("dspark");
    MINF_LOG("dspark: %d layers, block %u, markov rank %u, target features from visit slots %d %d %d + output, draft KV %.2f GB", nl, block, rank, t.feat_visit[0],
            t.feat_visit[1], t.feat_visit[2], (double)kc[0].bytes * 2 * nl / 1e9);
}

void DsparkGpu::q8(const Tensor &w, uint64_t in, uint64_t out, uint32_t k, uint32_t rows, uint32_t T, uint32_t in_tok, uint32_t out_tok, uint32_t row0) {
    const Q8MParams mp{k, rows, T, in_tok, out_tok, row0};
    const uint64_t wa = t.gpu.addr(w);
    if (T <= kInkDenseGemv) t.gpu.dispatch("ink_q8_gv", (rows + 7) / 8, (T + 7) / 8, 64, {wa, in, out}, &mp, sizeof(mp));
    else t.gpu.dispatch("ink_q8_mm", (rows + 63) / 64, (T + 31) / 32, 128, {wa, in, out}, &mp, sizeof(mp));
}

void DsparkGpu::encode_inject(uint32_t pos0, uint32_t T) {
    Gpu &gpu = t.gpu;
    const uint32_t H = t.cfg.hidden, KV = kKvHeads * kHead;
    const uint64_t TM = t.chunk;
    const DspMixParams mp{H, T, (uint32_t)TM, eps};
    gpu.dispatch("dsp_mix", 4, T, 256,
                 {t.pfeat.addr, gpu.addr(*layers[0].ctx_mix), gpu.addr(*layers[1].ctx_mix), gpu.addr(*layers[2].ctx_mix), gpu.addr(*mctx_mix),
                  gpu.addr(*layers[0].ctx_norm), gpu.addr(*layers[1].ctx_norm), gpu.addr(*layers[2].ctx_norm), gpu.addr(*mctx_norm), mixb.addr},
                 &mp, sizeof(mp));
    gpu.barrier();
    for (int l = 0; l < 3; l++) {
        const uint64_t in = mixb.addr + (uint64_t)l * TM * H * 4, out = kvb.addr + (uint64_t)l * TM * 2 * KV * 4;
        q8(*layers[l].k_ctx, in, out, H, KV, T, H, 2 * KV, 0);
        q8(*layers[l].v_ctx, in, out, H, KV, T, H, 2 * KV, KV);
    }
    const uint32_t n4 = H / 4;
    gpu.dispatch("ink_copy", (n4 + 255) / 256, 1, 256, {mixb.addr + (3 * TM + T - 1) * H * 4, frnn.addr}, &n4, 4);
    gpu.barrier();
    for (int l = 0; l < 3; l++) {
        const DspQkvParams qp{0, kKvHeads, pos0, 2 * KV, 0, KV, t.max_ctx, eps, theta};
        const uint64_t kn = gpu.addr(*layers[l].k_ctx_norm);
        gpu.dispatch("dsp_qkv", kKvHeads, T, kHead, {kvb.addr + (uint64_t)l * TM * 2 * KV * 4, kn, kn, q.addr, kc[l].addr, vc[l].addr}, &qp, sizeof(qp));
    }
    gpu.barrier();
}

void DsparkGpu::encode_draft(uint32_t pos0, uint32_t n) {
    Gpu &gpu = t.gpu;
    const uint32_t H = t.cfg.hidden, Q = kHeads * kHead, KV = kKvHeads * kHead, T = n + 1, V = (uint32_t)t.cfg.vocab_unpadded;
    const DspEmbedParams ep{H, eps};
    gpu.dispatch("dsp_embed", T, 1, 256, {gpu.addr(*t.embed), gpu.addr(*tok_norm), gpu.addr(*mask), t.ptok.addr, x.addr}, &ep, sizeof(ep));
    gpu.barrier();
    for (int l = 0; l < 3; l++) {
        const Layer &L = layers[l];
        const DspNormParams an{H, l > 0, eps}, fn{H, 1, eps};
        gpu.dispatch("dsp_res_norm", T, 1, 256, {x.addr, y.addr, gpu.addr(*L.attn_norm), xn.addr}, &an, sizeof(an));
        gpu.barrier();
        q8(*L.wq, xn.addr, qkv.addr, H, Q, T, H, Q + 2 * KV, 0);
        q8(*L.wk, xn.addr, qkv.addr, H, KV, T, H, Q + 2 * KV, Q);
        q8(*L.wv, xn.addr, qkv.addr, H, KV, T, H, Q + 2 * KV, Q + KV);
        gpu.barrier();
        const DspQkvParams qp{kHeads, kKvHeads, pos0, Q + 2 * KV, Q, Q + KV, t.max_ctx, eps, theta};
        gpu.dispatch("dsp_qkv", kHeads + kKvHeads, T, kHead, {qkv.addr, gpu.addr(*L.q_norm), gpu.addr(*L.k_norm), q.addr, kc[l].addr, vc[l].addr}, &qp,
                     sizeof(qp));
        gpu.barrier();
        const DspAttnParams ap{kHeads, kKvHeads, L.swa && pos0 + 1 > window ? pos0 + 1 - window : 0, pos0 + T, t.max_ctx, 1.0f / std::sqrt((float)kHead)};
        gpu.dispatch("dsp_attn", kKvHeads, T, 128, {q.addr, kc[l].addr, vc[l].addr, att.addr}, &ap, sizeof(ap));
        gpu.barrier();
        q8(*L.wo, att.addr, y.addr, Q, H, T, Q, H, 0);
        gpu.barrier();
        gpu.dispatch("dsp_res_norm", T, 1, 256, {x.addr, y.addr, gpu.addr(*L.ffn_norm), xn.addr}, &fn, sizeof(fn));
        gpu.barrier();
        q8(*L.gate, xn.addr, gu.addr, H, ffn, T, H, 2 * ffn, 0);
        q8(*L.up, xn.addr, gu.addr, H, ffn, T, H, 2 * ffn, ffn);
        gpu.barrier();
        const uint32_t sw[2] = {ffn, T};
        gpu.dispatch("dsp_swiglu", (ffn * T + 255) / 256, 1, 256, {gu.addr, act.addr}, sw, sizeof(sw));
        gpu.barrier();
        q8(*L.down, act.addr, y.addr, ffn, H, T, ffn, H, 0);
        gpu.barrier();
    }
    const DspNormParams on{H, 1, eps};
    gpu.dispatch("dsp_res_norm", T, 1, 256, {x.addr, y.addr, gpu.addr(*out_norm), hid.addr}, &on, sizeof(on));
    gpu.barrier();
    q8(*t.unembed, hid.addr + (uint64_t)H * 4, base.addr, H, V, n, H, V, 0);
    gpu.barrier();
    const SampleParams sp0{V, 1, kTopGroups, 0, 0.0f, 1.0f};
    for (uint32_t i = 1; i <= n; i++) {
        const DspJointParams jp{rank, H, 3 * rank, i};
        gpu.dispatch("dsp_joint", 3 * rank / 8, 1, 256,
                     {gpu.addr(*joint), gpu.addr(*jointb), state.addr, gpu.addr(*w1), t.ptok.addr, hid.addr, frnn.addr, jout.addr}, &jp, sizeof(jp));
        gpu.barrier();
        const uint32_t stp[2] = {rank, i};
        gpu.dispatch("dsp_state", (rank + 255) / 256, 1, 256, {jout.addr, state.addr, markov.addr}, stp, sizeof(stp));
        gpu.barrier();
        const DspW2Params wp{V, rank, i - 1, cap};
        gpu.dispatch("dsp_w2", (V + 31) / 32, 1, 256, {gpu.addr(*w2), gpu.addr(*w2b), markov.addr, base.addr, col.addr}, &wp, sizeof(wp));
        gpu.barrier();
        gpu.dispatch("topk_partial", kTopGroups, 1, 128, {col.addr, t.scratch_seen.addr, top.addr}, &sp0, sizeof(sp0));
        gpu.barrier();
        SampleParams sp = sp0;
        sp.slot = i;
        gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, t.ptok.addr, t.scratch_seen.addr}, &sp, sizeof(sp));
        gpu.barrier();
    }
}

int32_t DsparkGpu::prefill(const int32_t *toks, uint32_t n) {
    const InklingConfig &c = t.cfg;
    if (n == 0 || (uint64_t)t.pos + n > t.max_ctx) MINF_FAIL("dspark: prefill of %u tokens at position %d (context %u)", n, t.pos, t.max_ctx);
    for (uint32_t i = 0; i < n; i++)
        if (toks[i] < 0 || toks[i] >= c.vocab_unpadded) MINF_FAIL("dspark: token %d out of range", toks[i]);
    const uint32_t H = c.hidden, V = (uint32_t)c.vocab_unpadded;
    for (uint32_t t0 = 0; t0 < n; t0 += t.chunk) {
        const uint32_t T = std::min(t.chunk, n - t0);
        memcpy(t.ptok.cpu, toks + t0, T * 4);
        t.gpu.begin();
        t.encode_chunk(T);
        t.encode_rows_out(T);
        encode_inject((uint32_t)t.pos, T);
        if (t0 + T == n) {
            q8(*t.unembed, t.pfeat.addr + (3ull * t.chunk + T - 1) * H * 4, t.plog.addr, H, V, 1, H, V, 0);
            t.gpu.barrier();
            t.encode_softcap(1);
            const SampleParams sp{V, 1, kTopGroups, 0, 0.0f, 1.0f};
            t.gpu.dispatch("topk_partial", kTopGroups, 1, 128, {t.plog.addr, t.scratch_seen.addr, top.addr}, &sp, sizeof(sp));
            t.gpu.barrier();
            t.gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, t.vtok.addr, t.scratch_seen.addr}, &sp, sizeof(sp));
        }
        t.gpu.end_and_wait();
        t.pos += (int)T;
    }
    keep = 0, inject_rows = 0;
    return ((const int32_t *)t.vtok.cpu)[0];
}

const float *DsparkGpu::draft_verify(int32_t last, uint32_t n) {
    if (n < 1 || n + 1 > kSpecMax || n + 1 > block) MINF_FAIL("dspark: draft length %u outside 1..%u", n, std::min(kSpecMax, block) - 1);
    if (last < 0 || last >= t.cfg.vocab_unpadded) MINF_FAIL("dspark: token %d out of range", last);
    const uint32_t pos0 = (uint32_t)t.pos;
    if ((uint64_t)pos0 + n + 1 > t.max_ctx) MINF_FAIL("dspark: context full (%u)", t.max_ctx);
    ((int32_t *)t.ptok.cpu)[0] = last;
    t.gpu.begin();
    if (keep) t.encode_rollback(keep);
    if (inject_rows) encode_inject(inject_pos, inject_rows);
    encode_draft(pos0, n);
    t.encode_verify(n + 1);
    t.gpu.end_and_wait();
    round_pos = pos0, round_n = n;
    return (const float *)t.plog.cpu;
}

void DsparkGpu::commit(uint32_t a) {
    if (a > round_n) MINF_FAIL("dspark: %u drafts accepted out of %u", a, round_n);
    t.pos = (int)(round_pos + a + 1);
    keep = a < round_n ? a + 1 : 0;
    inject_pos = round_pos, inject_rows = a + 1;
    rounds++, accepted += a;
}

std::vector<int32_t> DsparkGpu::step(int32_t last, uint32_t n) {
    draft_verify(last, n);
    const int32_t *d = drafts(), *g = (const int32_t *)t.vtok.cpu;
    uint32_t a = 0;
    while (a < n && d[a] == g[a]) a++;
    std::vector<int32_t> out(d, d + a);
    out.push_back(g[a]);
    commit(a);
    return out;
}

template <typename F> void DsparkGpu::state_segments(uint32_t n, F &&f) {
    const uint64_t row = kHead * 2;
    for (size_t l = 0; l < layers.size(); l++) {
        const uint32_t lo = layers[l].swa && n > window ? n - window : 0;
        for (GpuBuf *c : {&kc[l], &vc[l]})
            for (uint32_t h = 0; h < kKvHeads; h++) f(c->cpu + ((uint64_t)h * t.max_ctx + lo) * row, (uint64_t)(n - lo) * row);
    }
}

void DsparkGpu::snapshot(uint32_t n, std::vector<uint8_t> &out) {
    out.clear();
    state_segments(n, [&](const uint8_t *p, uint64_t b) { out.insert(out.end(), p, p + b); });
}

void DsparkGpu::restore(const std::vector<uint8_t> &s, uint32_t n) {
    uint64_t off = 0;
    state_segments(n, [&](uint8_t *p, uint64_t b) {
        if (off + b > s.size()) MINF_FAIL("dspark: saved draft state is smaller than %u positions need", n);
        memcpy(p, s.data() + off, b), off += b;
    });
    if (off != s.size()) MINF_FAIL("dspark: saved draft state does not match %u positions", n);
    keep = 0, inject_rows = 0;
}
