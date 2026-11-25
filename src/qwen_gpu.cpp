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

struct GemvParams {
    uint32_t rows, k;
    float eps;
};

struct DeltaNetParams {
    uint32_t channels, hk, hv, z_off, b_off, a_off;
    float eps;
};

struct AttnParams {
    uint32_t hq, hkv, rope_dims, pos, max_ctx, n_chunks;
    float eps, theta, scale;
};

struct EmbedParams {
    uint32_t k, slot;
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
    auto mat = [&](const std::string &n) {
        QMat m{get(n + ".weight"), get(n + ".sb"), 0, 0};
        m.rows = (uint32_t)m.w->shape[0];
        m.k = (uint32_t)m.w->shape[1] * 8;
        return m;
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
        L.gate_up = mat(p + "gate_up");
        L.down = mat(p + "down");
        if (L.linear) {
            L.proj_in = mat(p + "lin_in");
            L.proj_out = mat(p + "lin_out");
            L.conv = get(p + "conv");
            L.a_log = get(p + "a_log");
            L.dt_bias = get(p + "dt_bias");
            L.gnorm = get(p + "gnorm");
            if (L.proj_in.rows != lin_c + (uint32_t)(c.lin_v_heads * c.lin_v_dim + 2 * c.lin_v_heads))
                M5E_FAIL("qwen gpu: layer %d lin_in has %u rows", i, L.proj_in.rows);
        } else {
            L.proj_in = mat(p + "attn_in");
            L.proj_out = mat(p + "attn_out");
            L.q_norm = get(p + "q_norm");
            L.k_norm = get(p + "k_norm");
        }
        max_proj = std::max(max_proj, L.proj_in.rows);
    }
    gpu.map_weights(wf, UINT64_MAX);
    const uint64_t H = (uint64_t)c.hidden;
    x = gpu.alloc_buffer(H * 4);
    proj = gpu.alloc_buffer((uint64_t)max_proj * 4);
    lin_y = gpu.alloc_buffer((uint64_t)c.lin_v_heads * c.lin_v_dim * 4);
    ffn = gpu.alloc_buffer((uint64_t)c.ffn * 4);
    q = gpu.alloc_buffer((uint64_t)c.heads * c.head_dim * 4);
    part = gpu.alloc_buffer((uint64_t)c.heads * (max_ctx / kChunk) * (c.head_dim + 2) * 4);
    att = gpu.alloc_buffer((uint64_t)c.heads * c.head_dim * 4);
    logits = gpu.alloc_buffer((uint64_t)c.vocab * 4);
    tokens = gpu.alloc_buffer((kMaxSteps + 1) * 4);
    seen = gpu.alloc_buffer((uint64_t)c.vocab);
    memset(seen.cpu, 0, seen.bytes);
    top = gpu.alloc_buffer((uint64_t)kTopGroups * kTopMax * 8);
    for (Layer &L : layers) {
        if (L.linear) {
            for (GpuBuf &b : L.conv_state) {
                b = gpu.alloc_buffer((uint64_t)(c.conv_kernel - 1) * lin_c * 4);
                memset(b.cpu, 0, b.bytes);
            }
            L.ssm = gpu.alloc_buffer((uint64_t)c.lin_v_heads * c.lin_k_dim * c.lin_v_dim * 4);
            memset(L.ssm.cpu, 0, L.ssm.bytes);
        } else {
            L.kcache = gpu.alloc_buffer((uint64_t)c.kv_heads * max_ctx * c.head_dim * 2);
            L.vcache = gpu.alloc_buffer((uint64_t)c.kv_heads * max_ctx * c.head_dim * 2);
        }
    }
    top_out.reserve((size_t)kTopGroups * kTopMax);
    greedy_out.reserve(kMaxSteps);
    M5E_LOG("qwen gpu: %d layers, max_ctx %u", c.layers, max_ctx);
}

void QwenGpu::mark_seen(int32_t token) {
    if (token < 0 || token >= cfg.vocab) M5E_FAIL("qwen gpu: token %d out of range", token);
    seen.cpu[token] = 1;
}

void QwenGpu::encode_step(uint32_t slot, std::vector<float> *layer_out) {
    const QwenConfig &c = cfg;
    if (pos >= max_ctx) M5E_FAIL("qwen gpu: context full (%u tokens)", max_ctx);
    const uint32_t H = (uint32_t)c.hidden, lin_c = (uint32_t)(2 * c.lin_k_heads * c.lin_k_dim + c.lin_v_heads * c.lin_v_dim);
    auto gemv = [&](const char *kernel, const QMat &m, uint64_t in, uint64_t out, const Tensor *norm, uint32_t rows) {
        GemvParams p{rows, m.k, c.eps};
        if (norm) gpu.dispatch(kernel, (rows + 7) / 8, 1, 64, {gpu.addr(*m.w), gpu.addr(*m.sb), in, out, gpu.addr(*norm)}, &p, sizeof(p));
        else gpu.dispatch(kernel, (rows + 7) / 8, 1, 64, {gpu.addr(*m.w), gpu.addr(*m.sb), in, out}, &p, sizeof(p));
        gpu.barrier();
    };
    EmbedParams ep{H, slot};
    gpu.dispatch("embed_q4", (H / 8 + 255) / 256, 1, 256,
                 {gpu.addr(*embed.w), gpu.addr(*embed.sb), x.addr, tokens.addr}, &ep, sizeof(ep));
    gpu.barrier();
    for (int li = 0; li < c.layers; li++) {
        Layer &L = layers[li];
        gemv("gemv_q4_norm", L.proj_in, x.addr, proj.addr, L.in_norm, L.proj_in.rows);
        if (L.linear) {
            DeltaNetParams dp{lin_c, (uint32_t)c.lin_k_heads, (uint32_t)c.lin_v_heads, lin_c,
                              lin_c + (uint32_t)(c.lin_v_heads * c.lin_v_dim),
                              lin_c + (uint32_t)(c.lin_v_heads * c.lin_v_dim + c.lin_v_heads), c.eps};
            const GpuBuf &cin = L.conv_state[pos % 2], &cout = L.conv_state[(pos + 1) % 2];
            gpu.dispatch("deltanet_fused", c.lin_v_heads, 1, 4 * c.lin_v_dim,
                         {proj.addr, gpu.addr(*L.conv), cin.addr, cout.addr, gpu.addr(*L.a_log), gpu.addr(*L.dt_bias),
                          gpu.addr(*L.gnorm), L.ssm.addr, lin_y.addr},
                         &dp, sizeof(dp));
            gpu.barrier();
            gemv("gemv_q4_add", L.proj_out, lin_y.addr, x.addr, nullptr, L.proj_out.rows);
        } else {
            AttnParams ap{(uint32_t)c.heads, (uint32_t)c.kv_heads, (uint32_t)c.rope_dims, pos, max_ctx,
                          max_ctx / kChunk, c.eps, c.rope_theta, 1.0f / std::sqrt((float)c.head_dim)};
            gpu.dispatch("attn_prep", c.heads + c.kv_heads, 1, c.head_dim,
                         {proj.addr, gpu.addr(*L.q_norm), gpu.addr(*L.k_norm), q.addr, L.kcache.addr, L.vcache.addr}, &ap,
                         sizeof(ap));
            gpu.barrier();
            gpu.dispatch("attn_partial", c.kv_heads, (pos + kChunk) / kChunk, 128,
                         {q.addr, L.kcache.addr, L.vcache.addr, part.addr}, &ap, sizeof(ap));
            gpu.barrier();
            gpu.dispatch("attn_combine", c.heads, 1, c.head_dim, {part.addr, proj.addr, att.addr}, &ap, sizeof(ap));
            gpu.barrier();
            gemv("gemv_q4_add", L.proj_out, att.addr, x.addr, nullptr, L.proj_out.rows);
        }
        gemv("gemv_q4_swiglu_norm", L.gate_up, x.addr, ffn.addr, L.post_norm, L.gate_up.rows / 2);
        gemv("gemv_q4_add", L.down, ffn.addr, x.addr, nullptr, L.down.rows);
        if (layer_out) {
            gpu.end_and_wait();
            layer_out->insert(layer_out->end(), (const float *)x.cpu, (const float *)x.cpu + H);
            gpu.begin();
        }
    }
    gemv("gemv_q4_norm", lm_head, x.addr, logits.addr, final_norm, lm_head.rows);
    pos++;
}

void QwenGpu::encode_top(uint32_t k, float presence, float repetition) {
    SampleParams sp{(uint32_t)cfg.vocab, k, kTopGroups, 0, presence, repetition};
    gpu.dispatch("topk_partial", kTopGroups, 1, 128, {logits.addr, seen.addr, top.addr}, &sp, sizeof(sp));
    gpu.barrier();
}

const float *QwenGpu::forward(int32_t token, std::vector<float> *layer_out) {
    if (token < 0 || token >= cfg.vocab) M5E_FAIL("qwen gpu: token %d out of range", token);
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    encode_step(0, layer_out);
    gpu.end_and_wait();
    return (const float *)logits.cpu;
}

const std::vector<Candidate> &QwenGpu::forward_top(int32_t token, uint32_t k, float presence, float repetition) {
    if (token < 0 || token >= cfg.vocab) M5E_FAIL("qwen gpu: token %d out of range", token);
    if (k == 0 || k > kTopMax) M5E_FAIL("qwen gpu: top-k %u outside 1..%u", k, kTopMax);
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    encode_step(0, nullptr);
    encode_top(k, presence, repetition);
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
        encode_top(1, presence, repetition);
        SampleParams sp{(uint32_t)cfg.vocab, 1, kTopGroups, s + 1, presence, repetition};
        gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, tokens.addr, seen.addr}, &sp, sizeof(sp));
        gpu.barrier();
    }
    gpu.end_and_wait();
    const uint32_t *t = (const uint32_t *)tokens.cpu;
    greedy_out.assign(t + 1, t + 1 + n);
    return greedy_out;
}
