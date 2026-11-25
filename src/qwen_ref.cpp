#include "qwen_ref.h"

#include "dequant.h"
#include "json.h"
#include "log.h"

#include <Accelerate/Accelerate.h>
#include <cmath>
#include <dispatch/dispatch.h>
#include <unordered_map>

namespace {

float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplus(float x) { return std::max(x, 0.0f) + std::log1p(std::exp(-std::fabs(x))); }

std::vector<float> to_f32(const Tensor *t) {
    std::vector<float> v((size_t)(tensor_rows(*t) * tensor_cols(*t)));
    for (int64_t r = 0; r < tensor_rows(*t); r++) dequant_row(*t, r, v.data() + r * tensor_cols(*t));
    return v;
}

void rms_norm(const float *x, const float *w, int n, float eps, float *y) {
    float ss = 0;
    vDSP_svesq(x, 1, &ss, (vDSP_Length)n);
    float inv = 1.0f / std::sqrt(ss / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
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
    if (t.at("tie_word_embeddings").b) M5E_FAIL("qwen: tied embeddings not supported");
    if (t.at("attn_output_gate").b == false) M5E_FAIL("qwen: expected attn_output_gate");
    return c;
}

QwenRef::QwenRef(const std::string &dir) : cfg(load_qwen_config(dir)), wf(load_weights(dir)) {
    std::unordered_map<std::string, const Tensor *> by;
    for (const Tensor &t : wf.tensors) by[t.name] = &t;
    auto get = [&](const std::string &n) {
        auto it = by.find(n);
        if (it == by.end()) M5E_FAIL("qwen: missing tensor %s", n.c_str());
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
    M5E_LOG("qwen ref: %d layers, hidden %d, vocab %d", cfg.layers, cfg.hidden, cfg.vocab);
}

std::vector<float> QwenRef::forward(int32_t token) {
    const QwenConfig &c = cfg;
    const int H = c.hidden;
    std::vector<float> x(H), h(H), tmp(H);
    dequant_mlx_row(*embed.w, *embed.s, *embed.b, token, x.data());
    for (int li = 0; li < c.layers; li++) {
        Layer &L = layers[li];
        std::vector<float> nw = to_f32(L.in_norm);
        rms_norm(x.data(), nw.data(), H, c.eps, h.data());
        if (L.linear) {
            const int C = (int)L.qkv.out, K = c.conv_kernel, Hk = c.lin_k_heads, Hv = c.lin_v_heads;
            const int Dk = c.lin_k_dim, Dv = c.lin_v_dim;
            std::vector<float> qkv(C), z(L.z.out), a(Hv), b(Hv), conv(C);
            matvec(L.qkv, h.data(), qkv.data());
            matvec(L.z, h.data(), z.data());
            matvec(L.a, h.data(), a.data());
            matvec(L.b, h.data(), b.data());
            std::vector<float> cw = to_f32(L.conv), alog = to_f32(L.a_log), dtb = to_f32(L.dt_bias);
            for (int ch = 0; ch < C; ch++) {
                float s = cw[(size_t)ch * K + (K - 1)] * qkv[ch];
                for (int k = 0; k < K - 1; k++) s += cw[(size_t)ch * K + k] * L.conv_state[(size_t)k * C + ch];
                conv[ch] = silu(s);
            }
            for (int k = 0; k + 1 < K - 1; k++)
                std::copy(L.conv_state.begin() + (size_t)(k + 1) * C, L.conv_state.begin() + (size_t)(k + 2) * C,
                          L.conv_state.begin() + (size_t)k * C);
            std::copy(qkv.begin(), qkv.end(), L.conv_state.begin() + (size_t)(K - 2) * C);
            float *q = conv.data(), *kk = conv.data() + Hk * Dk, *v = conv.data() + 2 * Hk * Dk;
            const float inv2 = 1.0f / (float)Dk, inv = 1.0f / std::sqrt((float)Dk), eps2 = 1e-6f * inv2;
            for (int hh = 0; hh < Hk; hh++) {
                rms_norm(q + hh * Dk, nullptr, Dk, eps2, q + hh * Dk);
                rms_norm(kk + hh * Dk, nullptr, Dk, eps2, kk + hh * Dk);
                for (int d = 0; d < Dk; d++) {
                    q[hh * Dk + d] *= inv2;
                    kk[hh * Dk + d] *= inv;
                }
            }
            std::vector<float> y((size_t)Hv * Dv), gw = to_f32(L.gnorm);
            for (int hv = 0; hv < Hv; hv++) {
                const float *qh = q + (hv / (Hv / Hk)) * Dk, *kh = kk + (hv / (Hv / Hk)) * Dk, *vh = v + hv * Dv;
                float g = std::exp(-std::exp(alog[hv]) * softplus(a[hv] + dtb[hv])), beta = sigmoid(b[hv]);
                float *S = L.ssm_state.data() + (size_t)hv * Dv * Dk;
                for (int i = 0; i < Dv * Dk; i++) S[i] *= g;
                for (int dv = 0; dv < Dv; dv++) {
                    float mem = 0;
                    for (int dk = 0; dk < Dk; dk++) mem += S[dv * Dk + dk] * kh[dk];
                    float delta = (vh[dv] - mem) * beta;
                    float yy = 0;
                    for (int dk = 0; dk < Dk; dk++) {
                        S[dv * Dk + dk] += kh[dk] * delta;
                        yy += S[dv * Dk + dk] * qh[dk];
                    }
                    y[(size_t)hv * Dv + dv] = yy;
                }
                rms_norm(y.data() + hv * Dv, gw.data(), Dv, c.eps, y.data() + hv * Dv);
                for (int dv = 0; dv < Dv; dv++) y[(size_t)hv * Dv + dv] *= silu(z[(size_t)hv * Dv + dv]);
            }
            matvec(L.out, y.data(), tmp.data());
        } else {
            const int Hq = c.heads, Hkv = c.kv_heads, D = c.head_dim, R = c.rope_dims;
            std::vector<float> qg(L.q.out), k(L.k.out), v(L.v.out), att((size_t)Hq * D);
            matvec(L.q, h.data(), qg.data());
            matvec(L.k, h.data(), k.data());
            matvec(L.v, h.data(), v.data());
            std::vector<float> qn = to_f32(L.q_norm), kn = to_f32(L.k_norm);
            auto rope = [&](float *t) {
                for (int i = 0; i < R / 2; i++) {
                    float f = (float)pos * std::pow(c.rope_theta, -(float)(2 * i) / (float)R);
                    float cs = std::cos(f), sn = std::sin(f), x1 = t[i], x2 = t[i + R / 2];
                    t[i] = x1 * cs - x2 * sn;
                    t[i + R / 2] = x1 * sn + x2 * cs;
                }
            };
            std::vector<float> q((size_t)Hq * D);
            for (int hh = 0; hh < Hq; hh++) {
                rms_norm(qg.data() + (size_t)hh * 2 * D, qn.data(), D, c.eps, q.data() + (size_t)hh * D);
                rope(q.data() + (size_t)hh * D);
            }
            for (int hh = 0; hh < Hkv; hh++) {
                rms_norm(k.data() + hh * D, kn.data(), D, c.eps, k.data() + hh * D);
                rope(k.data() + hh * D);
            }
            L.kcache.insert(L.kcache.end(), k.begin(), k.end());
            L.vcache.insert(L.vcache.end(), v.begin(), v.end());
            const int T = pos + 1;
            const float scale = 1.0f / std::sqrt((float)D);
            for (int hh = 0; hh < Hq; hh++) {
                int kvh = hh / (Hq / Hkv);
                std::vector<float> sc(T);
                float mx = -INFINITY;
                for (int t = 0; t < T; t++) {
                    float s = 0;
                    vDSP_dotpr(q.data() + (size_t)hh * D, 1, L.kcache.data() + ((size_t)t * Hkv + kvh) * D, 1, &s, D);
                    sc[t] = s * scale;
                    mx = std::max(mx, sc[t]);
                }
                float sum = 0;
                for (int t = 0; t < T; t++) sum += sc[t] = std::exp(sc[t] - mx);
                float *o = att.data() + (size_t)hh * D;
                std::fill(o, o + D, 0.0f);
                for (int t = 0; t < T; t++) {
                    const float *vv = L.vcache.data() + ((size_t)t * Hkv + kvh) * D, w = sc[t] / sum;
                    for (int d = 0; d < D; d++) o[d] += w * vv[d];
                }
                const float *gate = qg.data() + (size_t)hh * 2 * D + D;
                for (int d = 0; d < D; d++) o[d] *= sigmoid(gate[d]);
            }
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
    std::vector<float> fw = to_f32(final_norm), logits(c.vocab);
    rms_norm(x.data(), fw.data(), H, c.eps, h.data());
    matvec(lm_head, h.data(), logits.data());
    pos++;
    return logits;
}
