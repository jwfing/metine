#include "qwen_gpu.h"

#include "log.h"

#include <algorithm>
#include <cstring>
#include <unordered_map>

namespace {

const uint32_t kChunk = 256;
const uint32_t kTopGroups = 128;
const uint32_t kTopMax = 32;
const uint32_t kMaxSteps = 256;
const uint32_t kMaxBatch = 8;

struct GemvParams {
    uint32_t rows, k;
    float eps;
};

struct DeltaNetParams {
    uint32_t channels, hk, hv, z_off, b_off, a_off, tiled;
    float eps;
    uint32_t nb, stride, write_y;
};

struct AttnParams {
    uint32_t hq, hkv, rope_dims, pos, max_ctx, n_chunks;
    float eps, theta, scale;
    uint32_t stride, rows;
};

struct EmbedParams {
    uint32_t k, slot;
};

struct MtpPrepParams {
    uint32_t h;
    float eps;
};

struct SampleParams {
    uint32_t vocab, k, groups, slot;
    float presence, repetition;
};

}

QwenGpu::QwenGpu(const std::string &dir, uint32_t max_ctx_)
    : cfg(load_qwen_config(dir)), wf(load_weights(dir)), gpu(M5E_METALLIB), max_ctx(max_ctx_) {
    const QwenConfig &c = cfg;
    if (wf.format != "m5w") M5E_FAIL("qwen gpu: %s is not an m5w directory (run m5e convert)", dir.c_str());
    std::string v_heads, q4;
    for (const auto &kv : wf.st_meta) {
        if (kv.first == "v_heads") v_heads = kv.second;
        if (kv.first == "q4") q4 = kv.second;
    }
    if (q4 != "xor8") M5E_FAIL("qwen gpu: %s stores 4-bit weights in an old layout (reconvert with m5e convert)", dir.c_str());
    if (v_heads != "grouped" && v_heads != "tiled") M5E_FAIL("qwen gpu: %s has no v_heads layout (reconvert with m5e convert)", dir.c_str());
    tiled = v_heads == "tiled";
    if (c.lin_k_dim != 128 || c.lin_v_dim != 128 || c.head_dim != 256 || c.heads != 6 * c.kv_heads ||
        c.conv_kernel != 4 || c.lin_v_heads % c.lin_k_heads != 0 || max_ctx % kChunk != 0 || max_ctx == 0)
        M5E_FAIL("qwen gpu: unsupported dimensions (need 128-dim linear heads, 256-dim attention heads, 6 q heads per "
                 "kv head, conv kernel 4, max_ctx a multiple of %u)",
                 kChunk);
    std::unordered_map<std::string, const Tensor *> by;
    for (const Tensor &t : wf.tensors) by[t.name] = &t;
    auto get = [&](const std::string &n) {
        auto it = by.find(n);
        if (it == by.end()) M5E_FAIL("qwen gpu: missing tensor %s", n.c_str());
        return it->second;
    };
    auto mat = [&](const std::string &n, uint32_t off = 0) {
        QMat m;
        m.w = get(n + ".weight");
        m.off = off;
        m.rows = (uint32_t)m.w->shape[0];
        if (by.count(n + ".sb")) {
            m.sb = get(n + ".sb");
            m.k = (uint32_t)m.w->shape[1] * 8;
            m.type = "q4";
            return m;
        }
        m.k = (uint32_t)m.w->shape[1];
        m.type = dtype_name(m.w->dtype);
        std::transform(m.type.begin(), m.type.end(), m.type.begin(), ::tolower);
        static const char *kTypes[] = {"bf16", "q2_k", "q4_k", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_xs"};
        if (std::find_if(std::begin(kTypes), std::end(kTypes), [&](const char *t) { return m.type == t; }) == std::end(kTypes) ||
            m.k % 256 != 0)
            M5E_FAIL("qwen gpu: %s has unsupported type %s or width %u", n.c_str(), m.type.c_str(), m.k);
        return m;
    };
    auto stage = [&](const std::vector<std::string> &names) {
        std::vector<QMat> v;
        uint32_t off = 0;
        for (const std::string &n : names) {
            v.push_back(mat(n, off));
            off += v.back().rows;
        }
        return v;
    };
    embed = mat("embed");
    lm_head = mat("lm_head");
    final_norm = get("final_norm");
    const uint32_t lin_c = (uint32_t)(2 * c.lin_k_heads * c.lin_k_dim + c.lin_v_heads * c.lin_v_dim);
    layers.resize(c.layers);
    uint32_t max_proj = 0;
    for (int i = 0; i < c.layers; i++) {
        Layer &L = layers[i];
        std::string p = "l" + std::to_string(i) + ".";
        L.linear = (i + 1) % c.full_interval != 0;
        L.in_norm = get(p + "in_norm");
        L.post_norm = get(p + "post_norm");
        bool fused = by.count(p + "gate_up.weight");
        L.ffn_in = stage(fused ? std::vector<std::string>{p + "gate_up"} : std::vector<std::string>{p + "gate", p + "up"});
        L.down = mat(p + "down");
        if (L.linear) {
            L.proj_in = stage(fused ? std::vector<std::string>{p + "lin_in"}
                                    : std::vector<std::string>{p + "qkv", p + "z", p + "beta", p + "alpha"});
            L.proj_out = mat(p + "lin_out");
            L.conv = get(p + "conv");
            L.ssm_a = get(p + "ssm_a");
            L.dt_bias = get(p + "dt_bias");
            L.gnorm = get(p + "gnorm");
        } else {
            L.proj_in = stage(fused ? std::vector<std::string>{p + "attn_in"} : std::vector<std::string>{p + "q", p + "k", p + "v"});
            L.proj_out = mat(p + "attn_out");
            L.q_norm = get(p + "q_norm");
            L.k_norm = get(p + "k_norm");
        }
        uint32_t rows = L.proj_in.back().off + L.proj_in.back().rows;
        uint32_t want = L.linear ? lin_c + (uint32_t)(c.lin_v_heads * c.lin_v_dim + 2 * c.lin_v_heads)
                                 : (uint32_t)((2 * c.heads + 2 * c.kv_heads) * c.head_dim);
        if (rows != want) M5E_FAIL("qwen gpu: layer %d input projection has %u rows, expected %u", i, rows, want);
        if (L.ffn_in.back().off + L.ffn_in.back().rows != 2 * (uint32_t)c.ffn || L.down.k != (uint32_t)c.ffn)
            M5E_FAIL("qwen gpu: layer %d ffn shapes do not match config", i);
        max_proj = std::max(max_proj, rows);
    }
    has_mtp = by.count("mtp.fc.weight") != 0;
    if (has_mtp) {
        mtp_fc = mat("mtp.fc");
        mtp_enorm = get("mtp.enorm");
        mtp_hnorm = get("mtp.hnorm");
        mtp_norm = get("mtp.norm");
        mtp.in_norm = get("mtp.in_norm");
        mtp.post_norm = get("mtp.post_norm");
        mtp.ffn_in = stage({"mtp.gate_up"});
        mtp.down = mat("mtp.down");
        mtp.proj_in = stage({"mtp.attn_in"});
        mtp.proj_out = mat("mtp.attn_out");
        mtp.q_norm = get("mtp.q_norm");
        mtp.k_norm = get("mtp.k_norm");
        if (mtp_fc.k != 2 * (uint32_t)c.hidden || mtp_fc.rows != (uint32_t)c.hidden ||
            mtp.proj_in[0].rows != (uint32_t)((2 * c.heads + 2 * c.kv_heads) * c.head_dim))
            M5E_FAIL("qwen gpu: mtp shapes do not match config");
    }
    gpu.map_weights(wf, UINT64_MAX);
    const uint64_t H = (uint64_t)c.hidden;
    const uint64_t B = kMaxBatch;
    x = gpu.alloc_buffer(B * H * 4);
    proj = gpu.alloc_buffer(B * max_proj * 4);
    lin_y = gpu.alloc_buffer(B * c.lin_v_heads * c.lin_v_dim * 4);
    ffn = gpu.alloc_buffer(B * c.ffn * 2 * 4);
    q = gpu.alloc_buffer(B * c.heads * c.head_dim * 4);
    part = gpu.alloc_buffer(B * c.heads * (max_ctx / kChunk) * (c.head_dim + 2) * 4);
    att = gpu.alloc_buffer(B * c.heads * c.head_dim * 4);
    logits = gpu.alloc_buffer(B * c.vocab * 4);
    tokens = gpu.alloc_buffer((kMaxSteps + 1) * 4);
    seen = gpu.alloc_buffer((uint64_t)c.vocab);
    memset(seen.cpu, 0, seen.bytes);
    scratch_seen = gpu.alloc_buffer((uint64_t)c.vocab);
    top = gpu.alloc_buffer(B * kTopGroups * kTopMax * 8);
    if (has_mtp) {
        e = gpu.alloc_buffer(B * H * 4);
        cat = gpu.alloc_buffer(B * 2 * H * 4);
        mtp_x = gpu.alloc_buffer(B * H * 4);
        mtp_logits = gpu.alloc_buffer((uint64_t)c.vocab * 4);
        mtp.kcache = gpu.alloc_buffer((uint64_t)c.kv_heads * max_ctx * c.head_dim * 2);
        mtp.vcache = gpu.alloc_buffer((uint64_t)c.kv_heads * max_ctx * c.head_dim * 2);
    }
    for (Layer &L : layers) {
        if (L.linear) {
            for (GpuBuf &b : L.conv_state) {
                b = gpu.alloc_buffer((uint64_t)(c.conv_kernel - 1) * lin_c * 4);
                memset(b.cpu, 0, b.bytes);
            }
            for (GpuBuf &b : L.ssm) {
                b = gpu.alloc_buffer((uint64_t)c.lin_v_heads * c.lin_k_dim * c.lin_v_dim * 4);
                memset(b.cpu, 0, b.bytes);
            }
            L.hist = gpu.alloc_buffer(B * (L.proj_in.back().off + L.proj_in.back().rows) * 4);
        } else {
            L.kcache = gpu.alloc_buffer((uint64_t)c.kv_heads * max_ctx * c.head_dim * 2);
            L.vcache = gpu.alloc_buffer((uint64_t)c.kv_heads * max_ctx * c.head_dim * 2);
        }
    }
    top_out.reserve((size_t)kTopGroups * kTopMax);
    greedy_out.reserve(kMaxSteps);
    M5E_LOG("qwen gpu: %d layers, max_ctx %u, mtp %s", c.layers, max_ctx, has_mtp ? "yes" : "no");
}

void QwenGpu::reset() {
    pos = 0;
    memset(seen.cpu, 0, seen.bytes);
    for (Layer &L : layers) {
        L.cur = 0;
        if (!L.linear) continue;
        for (GpuBuf &cb : L.conv_state) memset(cb.cpu, 0, cb.bytes);
        for (GpuBuf &sb : L.ssm) memset(sb.cpu, 0, sb.bytes);
    }
}

void QwenGpu::mark_seen(int32_t token) {
    if (token < 0 || token >= cfg.vocab) M5E_FAIL("qwen gpu: token %d out of range", token);
    seen.cpu[token] = 1;
}

void QwenGpu::gemv(const char *mode, const QMat &m, uint64_t in, uint64_t out, const Tensor *norm) {
    std::string kernel = "gemv_" + m.type + (*mode ? std::string("_") + mode : "");
    bool swiglu_norm = !strcmp(mode, "swiglu_norm");
    GemvParams p{swiglu_norm ? m.rows / 2 : m.rows, m.k, cfg.eps};
    uint32_t groups = (p.rows + 7) / 8;
    if (m.sb) {
        if (norm) gpu.dispatch(kernel.c_str(), groups, 1, 64, {gpu.addr(*m.w), gpu.addr(*m.sb), in, out, gpu.addr(*norm)}, &p, sizeof(p));
        else gpu.dispatch(kernel.c_str(), groups, 1, 64, {gpu.addr(*m.w), gpu.addr(*m.sb), in, out}, &p, sizeof(p));
    } else {
        uint64_t y = out + (uint64_t)m.off * 4;
        if (norm) gpu.dispatch(kernel.c_str(), groups, 1, 64, {gpu.addr(*m.w), in, y, gpu.addr(*norm)}, &p, sizeof(p));
        else gpu.dispatch(kernel.c_str(), groups, 1, 64, {gpu.addr(*m.w), in, y}, &p, sizeof(p));
    }
}

void QwenGpu::encode_embed(uint32_t slot, uint64_t out) {
    const uint32_t H = (uint32_t)cfg.hidden;
    EmbedParams ep{H, slot};
    if (embed.sb)
        gpu.dispatch("embed_q4", (H / 8 + 255) / 256, 1, 256, {gpu.addr(*embed.w), gpu.addr(*embed.sb), out, tokens.addr}, &ep,
                     sizeof(ep));
    else
        gpu.dispatch(("embed_" + embed.type).c_str(), (H / 32 + 255) / 256, 1, 256, {gpu.addr(*embed.w), out, tokens.addr}, &ep,
                     sizeof(ep));
    gpu.barrier();
}

void QwenGpu::gemv_batch(const char *mode, const QMat &m, uint64_t in, uint64_t out, const Tensor *norm, uint32_t nb) {
    if (nb == 1) return gemv(mode, m, in, out, norm);
    if (!m.sb) M5E_FAIL("qwen gpu: batched forward needs the MLX 4-bit model (%s is %s)", m.w->name.c_str(), m.type.c_str());
    std::string kernel = "gemv_q4_batch" + std::to_string(nb) + "_" + (*mode ? mode : "store");
    GemvParams p{!strcmp(mode, "swiglu_norm") ? m.rows / 2 : m.rows, m.k, cfg.eps};
    uint32_t per_group = nb == 4 ? 4 : 8, groups = (p.rows + per_group - 1) / per_group;
    if (norm) gpu.dispatch(kernel.c_str(), groups, 1, 64, {gpu.addr(*m.w), gpu.addr(*m.sb), in, out, gpu.addr(*norm)}, &p, sizeof(p));
    else gpu.dispatch(kernel.c_str(), groups, 1, 64, {gpu.addr(*m.w), gpu.addr(*m.sb), in, out}, &p, sizeof(p));
}

void QwenGpu::encode_deltanet(Layer &L, uint64_t pa, uint32_t nb, bool write_y) {
    const QwenConfig &c = cfg;
    const uint32_t lin_c = (uint32_t)(2 * c.lin_k_heads * c.lin_k_dim + c.lin_v_heads * c.lin_v_dim);
    const uint32_t stride = L.proj_in.back().off + L.proj_in.back().rows;
    DeltaNetParams dp{lin_c, (uint32_t)c.lin_k_heads, (uint32_t)c.lin_v_heads, lin_c,
                      lin_c + (uint32_t)(c.lin_v_heads * c.lin_v_dim),
                      lin_c + (uint32_t)(c.lin_v_heads * c.lin_v_dim + c.lin_v_heads), tiled, c.eps, nb, stride, write_y};
    const uint32_t in = 1 - L.cur, out = L.cur;
    gpu.dispatch("deltanet_fused", c.lin_v_heads, 1, 4 * c.lin_v_dim,
                 {pa, gpu.addr(*L.conv), L.conv_state[in].addr, L.conv_state[out].addr, gpu.addr(*L.ssm_a), gpu.addr(*L.dt_bias),
                  gpu.addr(*L.gnorm), L.ssm[in].addr, lin_y.addr, L.ssm[out].addr},
                 &dp, sizeof(dp));
}

void QwenGpu::encode_layer(Layer &L, uint64_t xa, uint32_t p, uint32_t nb) {
    const QwenConfig &c = cfg;
    const uint32_t stride = L.proj_in.back().off + L.proj_in.back().rows;
    if (nb > 1 && L.proj_in.size() != 1) M5E_FAIL("qwen gpu: batched forward needs fused input projections");
    const uint64_t pa = L.linear && nb > 1 ? L.hist.addr : proj.addr;
    for (const QMat &m : L.proj_in) gemv_batch("norm", m, xa, pa, L.in_norm, nb);
    gpu.barrier();
    if (L.linear) {
        L.cur ^= 1;
        encode_deltanet(L, pa, nb, true);
        gpu.barrier();
        gemv_batch("add", L.proj_out, lin_y.addr, xa, nullptr, nb);
    } else {
        const uint64_t qs = (uint64_t)c.heads * c.head_dim * 4, ps = (uint64_t)c.heads * (max_ctx / kChunk) * (c.head_dim + 2) * 4;
        for (uint32_t b = 0; b < nb; b++) {
            AttnParams ap{(uint32_t)c.heads, (uint32_t)c.kv_heads, (uint32_t)c.rope_dims, p + b, max_ctx,
                          max_ctx / kChunk, c.eps, c.rope_theta, 1.0f / std::sqrt((float)c.head_dim), 0, 0};
            gpu.dispatch("attn_prep", c.heads + c.kv_heads, 1, c.head_dim,
                         {proj.addr + (uint64_t)b * stride * 4, gpu.addr(*L.q_norm), gpu.addr(*L.k_norm), q.addr + b * qs,
                          L.kcache.addr, L.vcache.addr},
                         &ap, sizeof(ap));
        }
        gpu.barrier();
        for (uint32_t b = 0; b < nb; b++) {
            AttnParams ap{(uint32_t)c.heads, (uint32_t)c.kv_heads, (uint32_t)c.rope_dims, p + b, max_ctx,
                          max_ctx / kChunk, c.eps, c.rope_theta, 1.0f / std::sqrt((float)c.head_dim), 0, 0};
            gpu.dispatch("attn_partial", c.kv_heads, (p + b + kChunk) / kChunk, 128,
                         {q.addr + b * qs, L.kcache.addr, L.vcache.addr, part.addr + b * ps}, &ap, sizeof(ap));
        }
        gpu.barrier();
        for (uint32_t b = 0; b < nb; b++) {
            AttnParams ap{(uint32_t)c.heads, (uint32_t)c.kv_heads, (uint32_t)c.rope_dims, p + b, max_ctx,
                          max_ctx / kChunk, c.eps, c.rope_theta, 1.0f / std::sqrt((float)c.head_dim), 0, 0};
            gpu.dispatch("attn_combine", c.heads, 1, c.head_dim,
                         {part.addr + b * ps, proj.addr + (uint64_t)b * stride * 4, att.addr + b * qs}, &ap, sizeof(ap));
        }
        gpu.barrier();
        gemv_batch("add", L.proj_out, att.addr, xa, nullptr, nb);
    }
    gpu.barrier();
    if (L.ffn_in.size() == 1) {
        gemv_batch("swiglu_norm", L.ffn_in[0], xa, ffn.addr, L.post_norm, nb);
        gpu.barrier();
    } else {
        if (nb > 1) M5E_FAIL("qwen gpu: batched forward needs a fused gate/up matrix");
        for (const QMat &m : L.ffn_in) gemv("norm", m, xa, ffn.addr, L.post_norm);
        gpu.barrier();
        uint32_t n = (uint32_t)c.ffn;
        gpu.dispatch("swiglu", (n + 255) / 256, 1, 256, {ffn.addr}, &n, sizeof(n));
        gpu.barrier();
    }
    gemv_batch("add", L.down, ffn.addr, xa, nullptr, nb);
    gpu.barrier();
}

void QwenGpu::encode_step(uint32_t slot, std::vector<float> *layer_out) {
    if (pos >= max_ctx) M5E_FAIL("qwen gpu: context full (%u tokens)", max_ctx);
    last_base = pos;
    last_nb = 1;
    encode_embed(slot, x.addr);
    for (Layer &L : layers) {
        encode_layer(L, x.addr, pos, 1);
        if (layer_out) {
            gpu.end_and_wait();
            layer_out->insert(layer_out->end(), (const float *)x.cpu, (const float *)x.cpu + cfg.hidden);
            gpu.begin();
        }
    }
    gemv("norm", lm_head, x.addr, logits.addr, final_norm);
    gpu.barrier();
    pos++;
}

void QwenGpu::encode_mtp(uint32_t slot, uint32_t p, uint32_t nb, uint64_t src, const Tensor *src_norm, bool draft) {
    if (p + nb > max_ctx) M5E_FAIL("qwen gpu: mtp context full (%u tokens)", max_ctx);
    const uint64_t H = (uint64_t)cfg.hidden;
    MtpPrepParams mp{(uint32_t)H, cfg.eps};
    for (uint32_t b = 0; b < nb; b++) encode_embed(slot + b, e.addr + b * H * 4);
    for (uint32_t b = 0; b < nb; b++)
        gpu.dispatch("mtp_prep", 1, 1, 1024,
                     {e.addr + b * H * 4, src + b * H * 4, gpu.addr(*src_norm), gpu.addr(*mtp_enorm), gpu.addr(*mtp_hnorm),
                      cat.addr + b * 2 * H * 4},
                     &mp, sizeof(mp));
    gpu.barrier();
    gemv_batch("", mtp_fc, cat.addr, mtp_x.addr, nullptr, nb);
    gpu.barrier();
    encode_layer(mtp, mtp_x.addr, p, nb);
    if (!draft) return;
    gemv("norm", lm_head, mtp_x.addr + (nb - 1) * H * 4, mtp_logits.addr, mtp_norm);
    gpu.barrier();
    encode_top(mtp_logits.addr, 1, 0.0f, 1.0f);
    SampleParams sp{(uint32_t)cfg.vocab, 1, kTopGroups, slot + nb, 0.0f, 1.0f};
    gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, tokens.addr, scratch_seen.addr}, &sp, sizeof(sp));
    gpu.barrier();
}

void QwenGpu::encode_top(uint64_t logits_addr, uint32_t k, float presence, float repetition) {
    SampleParams sp{(uint32_t)cfg.vocab, k, kTopGroups, 0, presence, repetition};
    gpu.dispatch("topk_partial", kTopGroups, 1, 128, {logits_addr, seen.addr, top.addr}, &sp, sizeof(sp));
    gpu.barrier();
}

const float *QwenGpu::forward(int32_t token, std::vector<float> *layer_out, int32_t next) {
    if (token < 0 || token >= cfg.vocab || next >= cfg.vocab) M5E_FAIL("qwen gpu: token %d or %d out of range", token, next);
    if (next >= 0 && !has_mtp) M5E_FAIL("qwen gpu: next token given but the model has no mtp weights");
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    encode_step(0, layer_out);
    if (next >= 0) {
        ((uint32_t *)tokens.cpu)[1] = (uint32_t)next;
        encode_mtp(1, pos - 1, 1, x.addr, final_norm, false);
    }
    gpu.end_and_wait();
    return (const float *)logits.cpu;
}

const std::vector<Candidate> &QwenGpu::forward_top(int32_t token, uint32_t k, float presence, float repetition) {
    if (token < 0 || token >= cfg.vocab) M5E_FAIL("qwen gpu: token %d out of range", token);
    if (k == 0 || k > kTopMax) M5E_FAIL("qwen gpu: top-k %u outside 1..%u", k, kTopMax);
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    encode_step(0, nullptr);
    encode_top(logits.addr, k, presence, repetition);
    gpu.end_and_wait();
    std::vector<Candidate> &c = top_out;
    c.clear();
    const float *t = (const float *)top.cpu;
    for (uint32_t i = 0; i < kTopGroups * k; i++) {
        uint32_t id;
        memcpy(&id, &t[2 * i + 1], 4);
        if (id != 0xFFFFFFFFu) c.push_back({(int32_t)id, t[2 * i]});
    }
    std::sort(c.begin(), c.end(), [](const Candidate &a, const Candidate &b) { return a.p > b.p || (a.p == b.p && a.id < b.id); });
    c.resize(std::min<size_t>(k, c.size()));
    return c;
}

const std::vector<int32_t> &QwenGpu::greedy(int32_t token, uint32_t n, float presence, float repetition) {
    if (token < 0 || token >= cfg.vocab) M5E_FAIL("qwen gpu: token %d out of range", token);
    if (n == 0 || n > kMaxSteps) M5E_FAIL("qwen gpu: greedy steps %u outside 1..%u", n, kMaxSteps);
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    for (uint32_t s = 0; s < n; s++) {
        encode_step(s, nullptr);
        encode_top(logits.addr, 1, presence, repetition);
        SampleParams sp{(uint32_t)cfg.vocab, 1, kTopGroups, s + 1, presence, repetition};
        gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, tokens.addr, seen.addr}, &sp, sizeof(sp));
        gpu.barrier();
    }
    gpu.end_and_wait();
    const uint32_t *t = (const uint32_t *)tokens.cpu;
    greedy_out.assign(t + 1, t + 1 + n);
    return greedy_out;
}

const std::vector<int32_t> &QwenGpu::greedy_draft(int32_t token, uint32_t k) {
    if (!has_mtp) M5E_FAIL("qwen gpu: model has no mtp weights (convert with the MTP directory)");
    if (token < 0 || token >= cfg.vocab) M5E_FAIL("qwen gpu: token %d out of range", token);
    if (k == 0 || k + 2 > kMaxSteps) M5E_FAIL("qwen gpu: draft length %u outside 1..%u", k, kMaxSteps - 2);
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    encode_step(0, nullptr);
    encode_top(logits.addr, 1, 0.0f, 1.0f);
    SampleParams sp{(uint32_t)cfg.vocab, 1, kTopGroups, 1, 0.0f, 1.0f};
    gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, tokens.addr, seen.addr}, &sp, sizeof(sp));
    gpu.barrier();
    for (uint32_t j = 0; j < k; j++) encode_mtp(1 + j, pos - 1 + j, 1, j ? mtp_x.addr : x.addr, j ? mtp_norm : final_norm, true);
    gpu.end_and_wait();
    const uint32_t *t = (const uint32_t *)tokens.cpu;
    greedy_out.assign(t + 1, t + 2 + k);
    return greedy_out;
}

void QwenGpu::encode_batch(const int32_t *toks, uint32_t nb) {
    if (nb == 0 || nb > kMaxBatch) M5E_FAIL("qwen gpu: batch of %u tokens outside 1..%u", nb, kMaxBatch);
    if (pos + nb > max_ctx) M5E_FAIL("qwen gpu: context full (%u tokens)", max_ctx);
    for (uint32_t b = 0; b < nb; b++) {
        if (toks[b] < 0 || toks[b] >= cfg.vocab) M5E_FAIL("qwen gpu: token %d out of range", toks[b]);
        ((uint32_t *)tokens.cpu)[b] = (uint32_t)toks[b];
    }
    const uint64_t H = (uint64_t)cfg.hidden;
    last_base = pos;
    last_nb = nb;
    for (uint32_t b = 0; b < nb; b++) encode_embed(b, x.addr + b * H * 4);
    for (Layer &L : layers) encode_layer(L, x.addr, pos, nb);
    gemv_batch("norm", lm_head, x.addr, logits.addr, final_norm, nb);
    gpu.barrier();
    pos += nb;
}

const float *QwenGpu::forward_batch(const int32_t *toks, uint32_t nb) {
    gpu.begin();
    encode_batch(toks, nb);
    gpu.end_and_wait();
    return (const float *)logits.cpu;
}

const std::vector<int32_t> &QwenGpu::verify(const int32_t *toks, uint32_t nb) {
    gpu.begin();
    encode_batch(toks, nb);
    const uint64_t V = (uint64_t)cfg.vocab, ts = (uint64_t)kTopGroups * kTopMax * 8;
    for (uint32_t b = 0; b < nb; b++) {
        SampleParams sp{(uint32_t)V, 1, kTopGroups, nb + b, 0.0f, 1.0f};
        gpu.dispatch("topk_partial", kTopGroups, 1, 128, {logits.addr + b * V * 4, seen.addr, top.addr + b * ts}, &sp, sizeof(sp));
    }
    gpu.barrier();
    for (uint32_t b = 0; b < nb; b++) {
        SampleParams sp{(uint32_t)V, 1, kTopGroups, nb + b, 0.0f, 1.0f};
        gpu.dispatch("argmax_final", 1, 1, 32, {top.addr + b * ts, tokens.addr, scratch_seen.addr}, &sp, sizeof(sp));
    }
    gpu.end_and_wait();
    const uint32_t *t = (const uint32_t *)tokens.cpu;
    greedy_out.assign(t + nb, t + 2 * nb);
    return greedy_out;
}

const QwenGpu::SpecResult &QwenGpu::spec_step(const std::vector<int32_t> &in) {
    const uint32_t nb = (uint32_t)in.size();
    if (nb < 2 || nb > kMaxBatch) M5E_FAIL("qwen gpu: speculative step with %u tokens outside 2..%u", nb, kMaxBatch);
    std::vector<int32_t> out = verify(in.data(), nb);
    uint32_t a = 0;
    while (a + 1 < nb && in[a + 1] == out[a]) a++;
    std::vector<int32_t> emitted(in.begin() + 1, in.begin() + 1 + a);
    emitted.push_back(out[a]);
    return spec_commit(emitted, nb - 1);
}

const QwenGpu::SpecResult &QwenGpu::spec_commit(const std::vector<int32_t> &emitted, uint32_t k) {
    if (!has_mtp) M5E_FAIL("qwen gpu: speculative decoding needs mtp weights");
    const uint32_t a = (uint32_t)emitted.size() - 1, P = last_base;
    if (emitted.empty() || a >= last_nb || k == 0 || a + k + 1 > kMaxSteps)
        M5E_FAIL("qwen gpu: commit of %zu tokens after a forward of %u tokens (k=%u)", emitted.size(), last_nb, k);
    gpu.begin();
    if (a + 1 < last_nb)
        for (Layer &L : layers)
            if (L.linear) encode_deltanet(L, L.hist.addr, a + 1, false);
    gpu.barrier();
    pos = P + a + 1;
    uint32_t *t = (uint32_t *)tokens.cpu;
    for (uint32_t i = 0; i <= a; i++) {
        if (emitted[i] < 0 || emitted[i] >= cfg.vocab) M5E_FAIL("qwen gpu: token %d out of range", emitted[i]);
        t[i] = (uint32_t)emitted[i];
    }
    const uint64_t H = (uint64_t)cfg.hidden;
    encode_mtp(0, P, a + 1, x.addr, final_norm, true);
    for (uint32_t j = 1; j < k; j++) encode_mtp(a + j, P + a + j, 1, mtp_x.addr + (j == 1 ? a * H * 4 : 0), mtp_norm, true);
    gpu.end_and_wait();
    spec.emitted = emitted;
    spec.drafts.assign(t + a + 1, t + a + 1 + k);
    return spec;
}
