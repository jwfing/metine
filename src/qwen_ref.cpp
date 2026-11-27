#include "qwen_ref.h"

#include "cpu_ops.h"
#include "dequant.h"
#include "json.h"
#include "log.h"

#include <Accelerate/Accelerate.h>
#include <cmath>
#include <dispatch/dispatch.h>
#include <unordered_map>

namespace {

std::vector<float> to_f32(const Tensor *t) {
    std::vector<float> v((size_t)(tensor_rows(*t) * tensor_cols(*t)));
    for (int64_t r = 0; r < tensor_rows(*t); r++) dequant_row(*t, r, v.data() + r * tensor_cols(*t));
    return v;
}

void matvec(const QLinear &l, const float *x, float *y) {
    const int64_t chunk = 64;
    int64_t n_chunks = (l.out + chunk - 1) / chunk;
    dispatch_apply((size_t)n_chunks, DISPATCH_APPLY_AUTO, ^(size_t c) {
      std::vector<float> row((size_t)l.in);
      int64_t r1 = std::min(l.out, (int64_t)(c + 1) * chunk);
      for (int64_t r = (int64_t)c * chunk; r < r1; r++) {
          dequant_mlx_row(*l.w, *l.s, *l.b, r, row.data());
          vDSP_dotpr(row.data(), 1, x, 1, &y[r], (vDSP_Length)l.in);
      }
    });
}

}

QwenConfig load_qwen_config(const std::string &model_dir) {
    Json j = json_parse_file(model_dir + "/config.json");
    const Json &t = j.at("text_config");
    QwenConfig c;
    c.hidden = (int)t.at("hidden_size").as_int();
    c.layers = (int)t.at("num_hidden_layers").as_int();
    c.ffn = (int)t.at("intermediate_size").as_int();
    c.vocab = (int)t.at("vocab_size").as_int();
    c.heads = (int)t.at("num_attention_heads").as_int();
    c.kv_heads = (int)t.at("num_key_value_heads").as_int();
    c.head_dim = (int)t.at("head_dim").as_int();
    c.lin_k_heads = (int)t.at("linear_num_key_heads").as_int();
    c.lin_v_heads = (int)t.at("linear_num_value_heads").as_int();
    c.lin_k_dim = (int)t.at("linear_key_head_dim").as_int();
    c.lin_v_dim = (int)t.at("linear_value_head_dim").as_int();
    c.conv_kernel = (int)t.at("linear_conv_kernel_dim").as_int();
    c.full_interval = (int)t.at("full_attention_interval").as_int();
    c.eps = (float)t.at("rms_norm_eps").as_double();
    const Json &rp = t.at("rope_parameters");
    c.rope_theta = (float)rp.at("rope_theta").as_double();
    c.rope_dims = (int)std::lround(c.head_dim * rp.at("partial_rotary_factor").as_double());
    if (t.at("tie_word_embeddings").b) METINE_FAIL("qwen: tied embeddings not supported");
    if (t.at("attn_output_gate").b == false) METINE_FAIL("qwen: expected attn_output_gate");
    return c;
}

QwenRef::QwenRef(const std::string &dir, const std::string &mtp_dir) : cfg(load_qwen_config(dir)), wf(load_weights(dir)) {
    std::unordered_map<std::string, const Tensor *> by;
    for (const Tensor &t : wf.tensors) by[t.name] = &t;
    if (!mtp_dir.empty()) {
        mtp_wf = std::make_unique<WeightFile>(load_weights(mtp_dir));
        for (const Tensor &t : mtp_wf->tensors) by["mtp." + t.name] = &t;
    }
    auto get = [&](const std::string &n) {
        auto it = by.find(n);
        if (it == by.end()) METINE_FAIL("qwen: missing tensor %s", n.c_str());
        return it->second;
    };
    auto ql = [&](const std::string &p) {
        QLinear l{get(p + ".weight"), get(p + ".scales"), get(p + ".biases"), 0, 0};
        l.out = l.w->shape[0];
        l.in = l.s->shape[1] * 64;
        return l;
    };
    const std::string m = "language_model.model.";
    embed = ql(m + "embed_tokens");
    lm_head = ql("language_model.lm_head");
    final_norm = get(m + "norm.weight");
    layers.resize(cfg.layers);
    for (int i = 0; i < cfg.layers; i++) {
        Layer &L = layers[i];
        std::string p = m + "layers." + std::to_string(i) + ".";
        L.linear = (i + 1) % cfg.full_interval != 0;
        L.in_norm = get(p + "input_layernorm.weight");
        L.post_norm = get(p + "post_attention_layernorm.weight");
        L.gate = ql(p + "mlp.gate_proj");
        L.up = ql(p + "mlp.up_proj");
        L.down = ql(p + "mlp.down_proj");
        if (L.linear) {
            L.qkv = ql(p + "linear_attn.in_proj_qkv");
            L.z = ql(p + "linear_attn.in_proj_z");
            L.a = ql(p + "linear_attn.in_proj_a");
            L.b = ql(p + "linear_attn.in_proj_b");
            L.out = ql(p + "linear_attn.out_proj");
            L.conv = get(p + "linear_attn.conv1d.weight");
            L.a_log = get(p + "linear_attn.A_log");
            L.dt_bias = get(p + "linear_attn.dt_bias");
            L.gnorm = get(p + "linear_attn.norm.weight");
            L.conv_state.assign((size_t)(cfg.conv_kernel - 1) * L.qkv.out, 0.0f);
            L.ssm_state.assign((size_t)cfg.lin_v_heads * cfg.lin_v_dim * cfg.lin_k_dim, 0.0f);
        } else {
            L.q = ql(p + "self_attn.q_proj");
            L.k = ql(p + "self_attn.k_proj");
            L.v = ql(p + "self_attn.v_proj");
            L.o = ql(p + "self_attn.o_proj");
            L.q_norm = get(p + "self_attn.q_norm.weight");
            L.k_norm = get(p + "self_attn.k_norm.weight");
        }
    }
    if (mtp_wf) {
        mtp_fc = ql("mtp.fc");
        mtp_enorm = get("mtp.pre_fc_norm_embedding.weight");
        mtp_hnorm = get("mtp.pre_fc_norm_hidden.weight");
        mtp_norm = get("mtp.norm.weight");
        const std::string p = "mtp.layers.0.";
        mtp.in_norm = get(p + "input_layernorm.weight");
        mtp.post_norm = get(p + "post_attention_layernorm.weight");
        mtp.gate = ql(p + "mlp.gate_proj");
        mtp.up = ql(p + "mlp.up_proj");
        mtp.down = ql(p + "mlp.down_proj");
        mtp.q = ql(p + "self_attn.q_proj");
        mtp.k = ql(p + "self_attn.k_proj");
        mtp.v = ql(p + "self_attn.v_proj");
        mtp.o = ql(p + "self_attn.o_proj");
        mtp.q_norm = get(p + "self_attn.q_norm.weight");
        mtp.k_norm = get(p + "self_attn.k_norm.weight");
        if (mtp_fc.in != 2 * cfg.hidden || mtp_fc.out != cfg.hidden) METINE_FAIL("qwen: mtp fc is not %d -> %d", 2 * cfg.hidden, cfg.hidden);
    }
    METINE_LOG("qwen ref: %d layers, hidden %d, vocab %d", cfg.layers, cfg.hidden, cfg.vocab);
}

void QwenRef::layer_step(Layer &L, std::vector<float> &x, int p) {
    const QwenConfig &c = cfg;
    const int H = c.hidden;
    std::vector<float> h(H), tmp(H);
    std::vector<float> nw = to_f32(L.in_norm);
    rms_norm(x.data(), nw.data(), H, c.eps, h.data());
    if (L.linear) {
        const int C = (int)L.qkv.out, K = c.conv_kernel, Hk = c.lin_k_heads, Hv = c.lin_v_heads;
        const int Dk = c.lin_k_dim, Dv = c.lin_v_dim;
        std::vector<float> qkv(C), z(L.z.out), a(Hv), b(Hv);
        matvec(L.qkv, h.data(), qkv.data());
        matvec(L.z, h.data(), z.data());
        matvec(L.a, h.data(), a.data());
        matvec(L.b, h.data(), b.data());
        std::vector<float> cw = to_f32(L.conv), ssm_a = to_f32(L.a_log), dtb = to_f32(L.dt_bias), gw = to_f32(L.gnorm);
        for (float &v : ssm_a) v = -std::exp(v);
        std::vector<float> y((size_t)Hv * Dv);
        DeltaNetDims dims{C, K, Hk, Hv, Dk, Dv, c.eps, false};
        deltanet_step(dims, qkv.data(), z.data(), a.data(), b.data(), cw.data(), ssm_a.data(), dtb.data(), gw.data(),
                      L.conv_state.data(), L.ssm_state.data(), y.data());
        matvec(L.out, y.data(), tmp.data());
    } else {
        const int Hq = c.heads, D = c.head_dim;
        std::vector<float> in(L.q.out + L.k.out + L.v.out), att((size_t)Hq * D);
        matvec(L.q, h.data(), in.data());
        matvec(L.k, h.data(), in.data() + L.q.out);
        matvec(L.v, h.data(), in.data() + L.q.out + L.k.out);
        std::vector<float> qn = to_f32(L.q_norm), kn = to_f32(L.k_norm);
        AttnDims dims{Hq, c.kv_heads, D, c.rope_dims, c.eps, c.rope_theta};
        attention_step(dims, in.data(), qn.data(), kn.data(), L.kcache, L.vcache, p, att.data());
        matvec(L.o, att.data(), tmp.data());
    }
    for (int i = 0; i < H; i++) x[i] += tmp[i];
    std::vector<float> pw = to_f32(L.post_norm), g(c.ffn), u(c.ffn);
    rms_norm(x.data(), pw.data(), H, c.eps, h.data());
    matvec(L.gate, h.data(), g.data());
    matvec(L.up, h.data(), u.data());
    for (int i = 0; i < c.ffn; i++) g[i] = silu(g[i]) * u[i];
    matvec(L.down, g.data(), tmp.data());
    for (int i = 0; i < H; i++) x[i] += tmp[i];
}

std::vector<float> QwenRef::forward(int32_t token, std::vector<float> *layer_out) {
    const QwenConfig &c = cfg;
    const int H = c.hidden;
    std::vector<float> x(H);
    dequant_mlx_row(*embed.w, *embed.s, *embed.b, token, x.data());
    for (Layer &L : layers) {
        layer_step(L, x, pos);
        if (layer_out) layer_out->insert(layer_out->end(), x.begin(), x.end());
    }
    std::vector<float> fw = to_f32(final_norm), logits(c.vocab);
    hidden.resize(H);
    rms_norm(x.data(), fw.data(), H, c.eps, hidden.data());
    if (layer_out) layer_out->insert(layer_out->end(), hidden.begin(), hidden.end());
    matvec(lm_head, hidden.data(), logits.data());
    pos++;
    return logits;
}

std::vector<float> QwenRef::mtp_forward(int32_t token, int slot, bool chain) {
    if (!mtp_wf) METINE_FAIL("qwen: no mtp weights loaded");
    const QwenConfig &c = cfg;
    const int H = c.hidden;
    std::vector<float> e(H), cat(2 * (size_t)H), x(H), logits(c.vocab);
    if (chain) {
        std::vector<float> nw = to_f32(mtp_norm);
        hidden.resize(H);
        rms_norm(mtp_x.data(), nw.data(), H, c.eps, hidden.data());
    }
    dequant_mlx_row(*embed.w, *embed.s, *embed.b, token, e.data());
    std::vector<float> en = to_f32(mtp_enorm), hn = to_f32(mtp_hnorm);
    rms_norm(e.data(), en.data(), H, c.eps, cat.data());
    rms_norm(hidden.data(), hn.data(), H, c.eps, cat.data() + H);
    matvec(mtp_fc, cat.data(), x.data());
    layer_step(mtp, x, slot);
    mtp_x = x;
    std::vector<float> nw = to_f32(mtp_norm), h(H);
    rms_norm(x.data(), nw.data(), H, c.eps, h.data());
    matvec(lm_head, h.data(), logits.data());
    return logits;
}
