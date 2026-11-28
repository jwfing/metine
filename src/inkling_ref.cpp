#include "inkling_ref.h"

#include "dequant.h"
#include "json.h"
#include "log.h"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <dispatch/dispatch.h>
#include <numeric>
#include <unordered_map>

namespace {

double gnum(const WeightFile &wf, const std::string &key) {
    for (const auto &kv : wf.gguf_meta) {
        if (kv.first != key) continue;
        const GgufValue &v = kv.second.arr.empty() ? kv.second : kv.second.arr[0];
        for (const GgufValue &e : kv.second.arr)
            if (e.u != v.u || e.i != v.i || e.f != v.f) METINE_FAIL("inkling: gguf %s differs between layers", key.c_str());
        return v.type == 6 || v.type == 12 ? v.f : v.type == 0 || v.type == 2 || v.type == 4 || v.type == 7 || v.type == 10 ? (double)v.u : (double)v.i;
    }
    METINE_FAIL("inkling: gguf has no %s", key.c_str());
}

const GgufValue &gmeta(const WeightFile &wf, const std::string &key) {
    for (const auto &kv : wf.gguf_meta)
        if (kv.first == key) return kv.second;
    METINE_FAIL("inkling: gguf has no %s", key.c_str());
}

}

InklingConfig load_inkling_config(const std::string &dir) {
    Json j = json_parse_file(dir + "/config.json");
    if (j.at("model_type").as_string() != "inkling2_loop") METINE_FAIL("inkling: %s is not an inkling2_loop model", dir.c_str());
    const Json &t = j.at("text_config"), &loop = t.at("loop_config");
    InklingConfig c;
    c.hidden = (int)t.at("hidden_size").as_int();
    c.layers = (int)t.at("num_hidden_layers").as_int();
    c.heads = (int)t.at("num_attention_heads").as_int();
    c.kv_heads = (int)t.at("num_key_value_heads").as_int();
    c.head_dim = (int)t.at("head_dim").as_int();
    if (t.at("swa_num_attention_heads").as_int() != c.heads || t.at("swa_num_key_value_heads").as_int() != c.kv_heads ||
        t.at("swa_head_dim").as_int() != c.head_dim)
        METINE_FAIL("inkling: sliding and full attention shapes differ");
    c.d_rel = (int)t.at("d_rel").as_int();
    c.rel_extent = (int)t.at("rel_extent").as_int();
    c.window = (int)t.at("sliding_window_size").as_int();
    c.conv = (int)t.at("sconv_kernel_size").as_int();
    c.experts = (int)t.at("n_routed_experts").as_int();
    c.top_k = (int)t.at("num_experts_per_tok").as_int();
    c.ffn = (int)t.at("intermediate_size").as_int();
    c.vocab = (int)t.at("vocab_size").as_int();
    c.vocab_unpadded = (int)t.at("unpadded_vocab_size").as_int();
    c.block = (int)t.at("n_layers_per_attn_res_block").as_int();
    c.loop_start = (int)loop.at("core_start").as_int();
    c.loop_end = (int)loop.at("core_end").as_int();
    c.passes = (int)loop.at("num_passes").as_int();
    c.gate_rank = (int)loop.at("gate_rank").as_int();
    c.eps = (float)t.at("rms_norm_eps").as_double();
    c.qk_clip = (float)t.at("qk_l2_clip_threshold").as_double();
    c.rel_clip = (float)t.at("rel_l2_clip_threshold").as_double();
    c.log_alpha = (float)t.at("log_scaling_alpha").as_double();
    c.log_floor = (float)t.at("log_scaling_n_floor").as_double();
    c.route_scale = (float)t.at("route_scale").as_double();
    c.gate_softcap = (float)t.at("mlp_gate_softcap").as_double();
    c.up_softcap = (float)t.at("mlp_up_softcap").as_double();
    c.final_softcap = (float)t.at("final_logit_softcapping").as_double();
    if (loop.at("is_varloop").b || t.at("n_shared_experts").as_int() != 0) METINE_FAIL("inkling: variable loops and shared experts not supported");
    std::vector<int64_t> local;
    for (const Json &v : t.at("local_layer_ids").arr) local.push_back(v.as_int());
    for (int i = 0; i < c.layers; i++)
        if ((std::find(local.begin(), local.end(), i) == local.end()) != ((i + 1) % c.block == 0))
            METINE_FAIL("inkling: layer %d attention type does not follow the (i + 1) %% %d rule", i, c.block);
    return c;
}

namespace {

InklingConfig config_from_gguf(const WeightFile &wf) {
    const std::string a = "inkling2_loop.";
    InklingConfig c;
    c.hidden = (int)gnum(wf, a + "embedding_length");
    c.layers = (int)gnum(wf, a + "block_count");
    c.heads = (int)gnum(wf, a + "attention.head_count");
    c.kv_heads = (int)gnum(wf, a + "attention.head_count_kv");
    c.head_dim = (int)gnum(wf, a + "attention.key_length");
    c.d_rel = (int)gnum(wf, a + "attention.relative_length");
    c.rel_extent = (int)gnum(wf, a + "attention.relative_extent");
    c.window = (int)gnum(wf, a + "attention.sliding_window");
    c.conv = (int)gnum(wf, a + "shortconv.l_cache");
    c.experts = (int)gnum(wf, a + "expert_count");
    c.top_k = (int)gnum(wf, a + "expert_used_count");
    c.ffn = (int)gnum(wf, a + "expert_feed_forward_length");
    c.vocab = (int)gnum(wf, a + "vocab_size");
    c.vocab_unpadded = (int)gnum(wf, a + "vocab_size_unpadded");
    c.block = (int)gnum(wf, a + "attn_res.block_size");
    c.loop_start = (int)gnum(wf, a + "loop.start");
    c.loop_end = (int)gnum(wf, a + "loop.end");
    c.passes = (int)gnum(wf, a + "loop.count");
    c.gate_rank = (int)gnum(wf, a + "loop.gate_rank");
    c.eps = (float)gnum(wf, a + "attention.layer_norm_rms_epsilon");
    c.qk_clip = (float)gnum(wf, a + "attention.qk_clip");
    c.rel_clip = (float)gnum(wf, a + "attention.relative_clip");
    c.log_alpha = (float)gnum(wf, a + "attention.log_scale_alpha");
    c.log_floor = (float)gnum(wf, a + "attention.log_scale_floor");
    c.route_scale = (float)gnum(wf, a + "expert_weights_scale");
    c.gate_softcap = (float)gnum(wf, a + "activation.situ_beta");
    c.up_softcap = (float)gnum(wf, a + "activation.situ_linear_beta");
    c.final_softcap = (float)gnum(wf, a + "final_logit_softcapping");
    if (gnum(wf, a + "loop.varying") != 0) METINE_FAIL("inkling: variable loops not supported");
    if (gnum(wf, a + "attention.key_length_swa") != c.head_dim) METINE_FAIL("inkling: sliding and full attention head sizes differ");
    const GgufValue &pattern = gmeta(wf, a + "attention.sliding_window_pattern");
    if ((int)pattern.arr.size() != c.layers) METINE_FAIL("inkling: sliding window pattern has %zu entries", pattern.arr.size());
    for (int i = 0; i < c.layers; i++)
        if ((pattern.arr[i].u != 0) != ((i + 1) % c.block != 0))
            METINE_FAIL("inkling: layer %d attention type does not follow the (i + 1) %% %d rule", i, c.block);
    return c;
}

std::vector<float> to_f32(const Tensor *t) {
    std::vector<float> v((size_t)(tensor_rows(*t) * tensor_cols(*t)));
    for (int64_t r = 0; r < tensor_rows(*t); r++) dequant_row(*t, r, v.data() + r * tensor_cols(*t));
    return v;
}

void rms(const float *x, const float *w, int n, float eps, float *y) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float s = (float)(1.0 / std::sqrt(ss / n + eps));
    for (int i = 0; i < n; i++) y[i] = x[i] * s * (w ? w[i] : 1.0f);
}

void clip(float *x, int n, float threshold) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float f = std::min(1.0f, threshold / ((float)std::sqrt(ss) + 1e-6f));
    for (int i = 0; i < n; i++) x[i] *= f;
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softcap(float x, float c) { return std::tanh(x / c) * c; }

}

void InklingRef::Mat::row(int64_t r, float *out) const {
    if (scale) dequant_expert_row(*w, *scale, factor.empty() ? nullptr : factor.data(), r + off, out);
    else dequant_row(*w, r + off, out);
}

static void matvec(const InklingRef::Mat &m, int64_t r0, int64_t n, const float *x, float *y) {
    const int64_t chunk = 32;
    dispatch_apply((size_t)((n + chunk - 1) / chunk), DISPATCH_APPLY_AUTO, ^(size_t c) {
      std::vector<float> row((size_t)m.cols);
      for (int64_t r = (int64_t)c * chunk; r < std::min(n, (int64_t)(c + 1) * chunk); r++) {
          m.row(r0 + r, row.data());
          vDSP_dotpr(row.data(), 1, x, 1, &y[r], (vDSP_Length)m.cols);
      }
    });
}

InklingRef::InklingRef(const std::string &path) : wf(load_weights(path)) {
    const bool gguf = wf.format == "gguf", mtw = wf.format == "mtw";
    cfg = gguf ? config_from_gguf(wf) : load_inkling_config(path);
    if (mtw && std::find(wf.st_meta.begin(), wf.st_meta.end(), std::make_pair(std::string("model"), std::string("inkling2_loop"))) == wf.st_meta.end())
        METINE_FAIL("inkling: %s is not an inkling mtw (run metine convert)", path.c_str());
    const InklingConfig &c = cfg;
    std::unordered_map<std::string, const Tensor *> by;
    for (const Tensor &t : wf.tensors) by[t.name] = &t;
    auto get = [&](const std::string &n) {
        auto it = by.find(n);
        if (it == by.end()) METINE_FAIL("inkling: missing tensor %s", n.c_str());
        return it->second;
    };
    auto mat = [&](const std::string &n, int64_t cols) {
        Mat m;
        m.w = get(n);
        m.rows = tensor_rows(*m.w);
        m.cols = cols;
        if (tensor_cols(*m.w) != cols) METINE_FAIL("inkling: %s has %lld columns, expected %lld", n.c_str(), (long long)tensor_cols(*m.w), (long long)cols);
        return m;
    };
    auto expert = [&](const std::string &p, int64_t cols) {
        if (gguf) return mat(p, cols);
        Mat m;
        m.w = get(p + (mtw ? ".weight" : "_weight"));
        m.scale = get(p + (mtw ? ".scale" : "_weight_scale"));
        m.rows = tensor_rows(*m.w);
        m.cols = cols;
        if (mtw && by.count(p + ".factor")) m.factor = to_f32(get(p + ".factor"));
        else if (!mtw && by.count(p + "_weight_amax")) {
            std::vector<float> amax = to_f32(get(p + "_weight_amax")), den = to_f32(get(p + "_weight_outer_scale_denominator"));
            for (float a : amax) m.factor.push_back(a / den[0]);
        }
        return m;
    };
    auto conv_static = [&](const Tensor *t, int64_t channels) {
        std::vector<float> w = to_f32(t);
        if (w.size() != (size_t)(channels * c.conv)) METINE_FAIL("inkling: conv %s has %zu values", t->name.c_str(), w.size());
        return w;
    };
    auto conv_lag = [&](const Tensor *t, int64_t channels) {
        std::vector<float> s = to_f32(t), w((size_t)(channels * c.conv));
        if (s.size() != w.size()) METINE_FAIL("inkling: conv %s has %zu values", t->name.c_str(), s.size());
        for (int64_t ch = 0; ch < channels; ch++)
            for (int lag = 0; lag < c.conv; lag++) w[(size_t)(ch * c.conv + c.conv - 1 - lag)] = s[(size_t)(lag * channels + ch)];
        return w;
    };
    const int64_t H = c.hidden, Q = (int64_t)c.heads * c.head_dim, KV = (int64_t)c.kv_heads * c.head_dim;
    const std::string g = "model.llm.";
    std::vector<float> msg_q, msg_kv;
    if (!gguf && !mtw) {
        msg_q = to_f32(get(g + "middle_cycle_cross_pass_queries"));
        msg_kv = to_f32(get(g + "middle_cycle_cross_pass_kv_queries"));
    }
    layers.resize(c.layers);
    for (int li = 0; li < c.layers; li++) {
        Layer &L = layers[li];
        L.full = (li + 1) % c.block == 0;
        const std::string p = gguf ? "blk." + std::to_string(li) + "." : mtw ? "l" + std::to_string(li) + "." : g + "layers." + std::to_string(li) + ".";
        if (mtw) {
            auto vec = [&](const std::string &n) { return to_f32(get(p + n)); };
            auto fused = [&](const std::string &n, int64_t cols, std::initializer_list<std::pair<Mat *, int64_t>> parts) {
                int64_t off = 0;
                for (const auto &pr : parts) {
                    *pr.first = mat(p + n, cols);
                    pr.first->off = off;
                    pr.first->rows = pr.second;
                    off += pr.second;
                }
                if (off != tensor_rows(*get(p + n)))
                    METINE_FAIL("inkling: %s%s has %lld rows, parts sum to %lld", p.c_str(), n.c_str(), (long long)tensor_rows(*get(p + n)), (long long)off);
            };
            const int64_t R = (int64_t)c.heads * c.d_rel, S = c.heads, DY = (int64_t)c.kv_heads * c.conv;
            if (L.full) {
                fused("attn_in", H, {{&L.wq, Q}, {&L.gate, Q}, {&L.wr, R}, {&L.sink, S}});
                fused("k_in", H, {{&L.wk, KV}, {&L.k_dyn, DY}});
                fused("v_in", H, {{&L.wv, KV}, {&L.v_dyn, DY}});
                L.norm[1] = vec("norm1");
                L.norm[2] = vec("norm2");
            } else {
                fused("attn_in", H, {{&L.wq, Q}, {&L.wk, KV}, {&L.wv, KV}, {&L.gate, Q}, {&L.wr, R}, {&L.sink, S}});
            }
            fused("attn_out", Q, {{&L.wo, H}});
            L.norm[0] = vec("norm0");
            L.ffn_norm = vec("ffn_norm");
            L.q_scale = vec("q_scale");
            L.rel_scale = vec("rel_scale");
            L.rel_proj = vec("rel_proj");
            L.k_conv = vec("k_conv");
            L.v_conv = vec("v_conv");
            L.attn_conv = vec("attn_conv");
            L.ffn_conv = vec("ffn_conv");
            if (li > 0) L.attn_query = vec("attn_query");
            L.ffn_query = vec("ffn_query");
            L.router = vec("router");
            L.router_bias = vec("router_bias");
            L.w13 = expert(p + "w13", H);
            L.w2 = expert(p + "w2", c.ffn);
            L.interleaved = true;
            if (li >= c.loop_start && li < c.loop_end) {
                L.msg_query = vec("msg_query");
                for (int k = 0; k < 4; k++)
                    for (int j = 0; j < 3; j++) L.ctrl[k][j] = vec("ctrl" + std::to_string(k) + std::to_string(j));
            }
        } else if (gguf) {
            L.wq = mat(p + "attn_q.weight", H);
            L.wk = mat(p + "attn_k.weight", H);
            L.wv = mat(p + "attn_v.weight", H);
            L.wo = mat(p + "attn_output.weight", Q);
            L.gate = mat(p + "attn_gate.weight", H);
            L.wr = mat(p + "attn_rel.weight", H);
            L.sink = mat(p + "attn_sink_proj.weight", H);
            L.k_conv = conv_static(get(p + "attn_k_conv.weight"), KV);
            L.v_conv = conv_static(get(p + "attn_v_conv.weight"), KV);
            L.attn_conv = conv_static(get(p + "attn_post_conv.weight"), H);
            L.ffn_conv = conv_static(get(p + "ffn_post_conv.weight"), H);
            if (L.full) {
                L.k_dyn = mat(p + "attn_k_conv_proj.weight", H);
                L.v_dyn = mat(p + "attn_v_conv_proj.weight", H);
                L.norm[0] = to_f32(get(p + "attn_q_inp_norm.weight"));
                L.norm[1] = to_f32(get(p + "attn_k_inp_norm.weight"));
                L.norm[2] = to_f32(get(p + "attn_v_inp_norm.weight"));
            } else {
                L.norm[0] = to_f32(get(p + "attn_norm.weight"));
            }
            L.ffn_norm = to_f32(get(p + "ffn_norm.weight"));
            L.q_scale = to_f32(get(p + "attn_q_clip.weight"));
            L.rel_scale = to_f32(get(p + "attn_rel_clip.weight"));
            std::vector<float> rb = to_f32(get(p + "attn_rel_bias.weight"));
            const int64_t ext = L.full ? c.rel_extent : c.window;
            if (rb.size() != (size_t)(ext * c.d_rel)) METINE_FAIL("inkling: %srel_bias has %zu values", p.c_str(), rb.size());
            L.rel_proj.resize(rb.size());
            for (int64_t e = 0; e < ext; e++)
                for (int d = 0; d < c.d_rel; d++) L.rel_proj[(size_t)(d * ext + e)] = rb[(size_t)(e * c.d_rel + d)];
            if (li > 0) L.attn_query = to_f32(get(p + "attn_res_query.weight"));
            L.ffn_query = to_f32(get(p + "ffn_res_query.weight"));
            L.router = to_f32(get(p + "ffn_gate_inp.weight"));
            L.router_bias = to_f32(get(p + "exp_probs_b.bias"));
            L.w13 = mat(p + "ffn_gate_up_exps.weight", H);
            L.w2 = mat(p + "ffn_down_exps.weight", c.ffn);
            if (li >= c.loop_start && li < c.loop_end) {
                L.msg_query = to_f32(get(p + "loop_msg_query.weight"));
                const char *names[4] = {"q", "k", "v", "ffn"}, *parts[3] = {"down", "forget", "gain"};
                for (int k = 0; k < 4; k++)
                    for (int j = 0; j < 3; j++) L.ctrl[k][j] = to_f32(get(p + "loop_" + names[k] + "_ctrl_" + parts[j] + ".weight"));
            }
        } else {
            L.wq = mat(p + "attn.wq_du.weight", H);
            L.wk = mat(p + "attn.wk_dv.weight", H);
            L.wv = mat(p + "attn.wv_dv.weight", H);
            L.wo = mat(p + "attn.wo_ud.weight", Q);
            L.gate = mat(p + "attn.gate_attn.weight", H);
            L.wr = mat(p + "attn.wr_du.weight", H);
            L.sink = mat(p + "attn.attn_sink_proj.weight", H);
            L.attn_conv = conv_static(get(p + "attn_sconv.weight"), H);
            L.ffn_conv = conv_static(get(p + "mlp_sconv.weight"), H);
            if (L.full) {
                L.k_conv = conv_lag(get(p + "attn.k_sconv.static_w"), KV);
                L.v_conv = conv_lag(get(p + "attn.v_sconv.static_w"), KV);
                L.k_dyn = mat(p + "attn.k_sconv.weight_proj", H);
                L.v_dyn = mat(p + "attn.v_sconv.weight_proj", H);
                L.norm[0] = to_f32(get(p + "q_input_norm.weight"));
                L.norm[1] = to_f32(get(p + "k_input_norm.weight"));
                L.norm[2] = to_f32(get(p + "v_input_norm.weight"));
            } else {
                L.k_conv = conv_static(get(p + "attn.k_sconv.weight"), KV);
                L.v_conv = conv_static(get(p + "attn.v_sconv.weight"), KV);
                L.norm[0] = to_f32(get(p + "attn_norm.weight"));
            }
            L.ffn_norm = to_f32(get(p + "mlp_norm.weight"));
            L.q_scale = to_f32(get(p + "attn.q_l2_clip.scale"));
            L.rel_scale = to_f32(get(p + "attn.rel_l2_clip.scale"));
            L.rel_proj = to_f32(get(p + "attn.rel_logits_proj.proj"));
            if (li > 0) L.attn_query = to_f32(get(g + "attn_res.attn_queries." + std::to_string(li - 1)));
            L.ffn_query = to_f32(get(g + "attn_res.mlp_queries." + std::to_string(li)));
            L.router = to_f32(get(p + "mlp.gate.weight"));
            L.router_bias = to_f32(get(p + "mlp.gate.bias"));
            L.w13 = expert(p + "mlp.experts.w13", H);
            L.w2 = expert(p + "mlp.experts.w2", c.ffn);
            L.interleaved = true;
            if (li >= c.loop_start && li < c.loop_end) {
                const int64_t j = li - c.loop_start;
                L.msg_query.resize((size_t)(4 * H));
                std::copy_n(msg_q.begin() + (2 * j) * H, H, L.msg_query.begin());
                std::copy_n(msg_kv.begin() + (2 * j) * H, 2 * H, L.msg_query.begin() + H);
                std::copy_n(msg_q.begin() + (2 * j + 1) * H, H, L.msg_query.begin() + 3 * H);
                const char *names[4] = {"attn", "k", "v", "mlp"}, *parts[3] = {"down", "forget", "gain"};
                for (int k = 0; k < 4; k++)
                    for (int jj = 0; jj < 3; jj++) L.ctrl[k][jj] = to_f32(get(p + "controllers." + names[k] + "." + parts[jj] + "_weight"));
            }
        }
        const size_t nq = L.full && li > 0 ? 3 : 1;
        if ((li > 0 && L.attn_query.size() != nq * H) || L.ffn_query.size() != (size_t)H || L.router.size() != (size_t)(c.experts * H) ||
            L.w13.rows != (int64_t)c.experts * 2 * c.ffn || L.w2.rows != (int64_t)c.experts * H || L.wq.rows != Q || L.wk.rows != KV ||
            L.rel_proj.size() != (size_t)(c.d_rel * (L.full ? c.rel_extent : c.window)) || L.q_scale.size() != (size_t)Q ||
            L.rel_scale.size() != (size_t)(c.heads * c.d_rel))
            METINE_FAIL("inkling: layer %d shapes do not match the config", li);
    }
    embed = mat(gguf ? "token_embd.weight" : mtw ? "embed" : g + "embed.weight", H);
    unembed = mat(gguf ? "output.weight" : mtw ? "unembed" : g + "unembed.weight", H);
    embed_norm = to_f32(get(gguf ? "token_embd_norm.weight" : mtw ? "embed_norm" : g + "embed_norm.weight"));
    final_norm = to_f32(get(gguf ? "output_norm.weight" : mtw ? "final_norm" : g + "norm.weight"));
    out_query = to_f32(get(gguf ? "output_res_query.weight" : mtw ? "out_query" : g + "attn_res.output_query"));
    if (unembed.rows != c.vocab || embed.rows != c.vocab || c.vocab_unpadded > c.vocab)
        METINE_FAIL("inkling: embedding %lld and unembedding %lld rows, vocab %d (%d used)", (long long)embed.rows, (long long)unembed.rows, c.vocab,
                 c.vocab_unpadded);
    visits.resize(c.visits());
    for (Visit &v : visits) {
        v.hist[0].assign((size_t)((c.conv - 1) * KV), 0.0f);
        v.hist[1].assign((size_t)((c.conv - 1) * KV), 0.0f);
        v.hist[2].assign((size_t)((c.conv - 1) * H), 0.0f);
        v.hist[3].assign((size_t)((c.conv - 1) * H), 0.0f);
    }
    METINE_LOG("inkling ref: %s weights, %d layers, %d visits", wf.format.c_str(), c.layers, c.visits());
}

static void conv_step(const std::vector<float> &w, std::vector<float> &hist, const float *dyn, int heads, int kc, float *x, int n) {
    std::vector<float> y((size_t)n);
    for (int ch = 0; ch < n; ch++) {
        float s = w[(size_t)(ch * kc + kc - 1)] * x[ch];
        for (int k = 0; k < kc - 1; k++) s += w[(size_t)(ch * kc + k)] * hist[(size_t)(k * n + ch)];
        if (dyn) {
            const float *d = dyn + (size_t)(ch / (n / heads)) * kc;
            s += d[0] * x[ch];
            for (int lag = 1; lag < kc; lag++) s += d[lag] * hist[(size_t)((kc - 1 - lag) * n + ch)];
        }
        y[ch] = s;
    }
    for (int k = 0; k + 1 < kc - 1; k++) std::copy_n(hist.begin() + (k + 1) * n, n, hist.begin() + k * n);
    std::copy_n(x, n, hist.begin() + (kc - 2) * n);
    const float scale = 1.0f / std::sqrt((float)((dyn ? 2 : 1) * kc + 1));
    for (int ch = 0; ch < n; ch++) x[ch] = (y[ch] + x[ch]) * scale;
}

static std::vector<float> mix(const std::vector<std::vector<float>> &blocks, const std::vector<float> &cur, const float *queries, int nq,
                              int H) {
    std::vector<std::vector<float>> states(blocks.size() + 1, std::vector<float>((size_t)H));
    for (size_t b = 0; b < blocks.size(); b++) rms(blocks[b].data(), nullptr, H, 1e-6f, states[b].data());
    rms(cur.data(), nullptr, H, 1e-6f, states.back().data());
    std::vector<float> out((size_t)(nq * H), 0.0f);
    for (int q = 0; q < nq; q++) {
        std::vector<double> sc(states.size());
        double mx = -INFINITY, sum = 0;
        for (size_t s = 0; s < states.size(); s++) {
            double d = 0;
            for (int i = 0; i < H; i++) d += (double)states[s][i] * queries[(size_t)q * H + i];
            sc[s] = d / std::sqrt((double)H);
            mx = std::max(mx, sc[s]);
        }
        for (double &v : sc) sum += v = std::exp(v - mx);
        for (size_t s = 0; s < states.size(); s++)
            for (int i = 0; i < H; i++) out[(size_t)q * H + i] += (float)(sc[s] / sum) * states[s][i];
    }
    return out;
}

static std::vector<float> control(const std::vector<float> (&ctrl)[3], const float *x, const float *msg, int H, int rank) {
    std::vector<float> cat((size_t)(2 * H)), z((size_t)rank), out((size_t)H);
    rms(x, nullptr, H, 1e-6f, cat.data());
    rms(msg, nullptr, H, 1e-6f, cat.data() + H);
    for (int r = 0; r < rank; r++) vDSP_dotpr(ctrl[0].data() + (size_t)r * 2 * H, 1, cat.data(), 1, &z[r], (vDSP_Length)(2 * H));
    for (int i = 0; i < H; i++) {
        float f = 0, gn = 0;
        vDSP_dotpr(ctrl[1].data() + (size_t)i * rank, 1, z.data(), 1, &f, (vDSP_Length)rank);
        vDSP_dotpr(ctrl[2].data() + (size_t)i * rank, 1, z.data(), 1, &gn, (vDSP_Length)rank);
        out[i] = (1.0f - std::tanh(f)) * x[i] + std::tanh(gn) * msg[i];
    }
    return out;
}

void InklingRef::moe(const Layer &L, const float *mn, float *f) const {
    const InklingConfig &c = cfg;
    const int H = c.hidden;
    std::vector<float> logits((size_t)c.experts);
    std::fill_n(f, H, 0.0f);
    for (int e = 0; e < c.experts; e++) vDSP_dotpr(L.router.data() + (size_t)e * H, 1, mn, 1, &logits[e], (vDSP_Length)H);
    std::vector<float> s((size_t)c.experts);
    for (int e = 0; e < c.experts; e++) s[e] = sigmoid(logits[e]);
    std::vector<int> order((size_t)c.experts);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + c.top_k, order.end(), [&](int a, int b) {
        const float sa = s[a] + L.router_bias[a], sb = s[b] + L.router_bias[b];
        return sa > sb || (sa == sb && a < b);
    });
    double wsum = 0;
    for (int j = 0; j < c.top_k; j++) wsum += s[order[j]];
    for (int j = 0; j < c.top_k; j++) {
        const int e = order[j];
        const float w = (float)(s[e] / (wsum + 1e-20) * c.route_scale);
        std::vector<float> gu((size_t)(2 * c.ffn)), act((size_t)c.ffn), y((size_t)H);
        matvec(L.w13, (int64_t)e * 2 * c.ffn, 2 * c.ffn, mn, gu.data());
        for (int i = 0; i < c.ffn; i++) {
            const float gv = L.interleaved ? gu[(size_t)(2 * i)] : gu[(size_t)i], uv = L.interleaved ? gu[(size_t)(2 * i + 1)] : gu[(size_t)(c.ffn + i)];
            act[i] = softcap(gv, c.gate_softcap) * sigmoid(gv) * softcap(uv, c.up_softcap);
        }
        matvec(L.w2, (int64_t)e * H, H, act.data(), y.data());
        for (int i = 0; i < H; i++) f[i] += w * y[i];
    }
}

std::vector<float> InklingRef::attend(const Layer &L, Visit &V, Proj &pj) const {
    const InklingConfig &c = cfg;
    const int D = c.head_dim, Hq = c.heads, Hkv = c.kv_heads, Q = Hq * D, KV = Hkv * D;
    std::vector<float> &q = pj.q, &k = pj.k, &v = pj.v, &r = pj.r, &sink = pj.sink, &gate = pj.gate, &kd = pj.kd, &vd = pj.vd;
    const float tau = 1.0f + c.log_alpha * std::log(std::max((float)(pos + 1) / c.log_floor, 1.0f));
    conv_step(L.k_conv, V.hist[0], L.full ? kd.data() : nullptr, Hkv, c.conv, k.data(), KV);
    conv_step(L.v_conv, V.hist[1], L.full ? vd.data() : nullptr, Hkv, c.conv, v.data(), KV);
    for (int hh = 0; hh < Hq; hh++) {
        for (int d = 0; d < D; d++) q[(size_t)(hh * D + d)] *= L.q_scale[(size_t)(hh * D + d)];
        clip(q.data() + hh * D, D, c.qk_clip);
        for (int d = 0; d < c.d_rel; d++) r[(size_t)(hh * c.d_rel + d)] *= L.rel_scale[(size_t)(hh * c.d_rel + d)];
        clip(r.data() + hh * c.d_rel, c.d_rel, c.rel_clip);
        if (L.full) {
            for (int d = 0; d < D; d++) q[(size_t)(hh * D + d)] *= tau;
            for (int d = 0; d < c.d_rel; d++) r[(size_t)(hh * c.d_rel + d)] *= tau;
        }
    }
    for (int hh = 0; hh < Hkv; hh++) {
        clip(k.data() + hh * D, D, c.qk_clip);
        rms(v.data() + hh * D, nullptr, D, c.eps, v.data() + hh * D);
    }
    V.k.insert(V.k.end(), k.begin(), k.end());
    V.v.insert(V.v.end(), v.begin(), v.end());
    if ((int)(V.k.size() / KV) != pos + 1) METINE_FAIL("inkling: visit cache holds %zu positions at position %d", V.k.size() / KV, pos);
    const int ext = L.full ? c.rel_extent : c.window, lo = L.full ? 0 : std::max(0, pos - c.window + 1);
    std::vector<float> att((size_t)Q);
    for (int hh = 0; hh < Hq; hh++) {
        const int kvh = hh / (Hq / Hkv);
        std::vector<double> sc((size_t)(pos + 1 - lo));
        double mx = sink[hh], sum = 0;
        for (int t = lo; t <= pos; t++) {
            float dot = 0;
            vDSP_dotpr(q.data() + hh * D, 1, V.k.data() + (size_t)t * KV + kvh * D, 1, &dot, (vDSP_Length)D);
            double s = dot / std::sqrt((double)D);
            const int dist = pos - t;
            if (dist < ext)
                for (int d = 0; d < c.d_rel; d++) s += (double)r[(size_t)(hh * c.d_rel + d)] * L.rel_proj[(size_t)(d * ext + dist)];
            sc[(size_t)(t - lo)] = s;
            mx = std::max(mx, s);
        }
        sum = std::exp(sink[hh] - mx);
        for (double &s : sc) sum += s = std::exp(s - mx);
        for (int d = 0; d < D; d++) {
            double o = 0;
            for (int t = lo; t <= pos; t++) o += sc[(size_t)(t - lo)] * V.v[(size_t)t * KV + kvh * D + d];
            att[(size_t)(hh * D + d)] = (float)(o / sum) * sigmoid(gate[(size_t)(hh * D + d)]);
        }
    }
    return att;
}

std::vector<float> InklingRef::visit(int li, int vi, const std::vector<float> &h, std::vector<std::vector<float>> &blocks,
                                     const float *msgs) {
    const InklingConfig &c = cfg;
    Layer &L = layers[li];
    Visit &V = visits[vi];
    const int H = c.hidden, D = c.head_dim, Hq = c.heads, Hkv = c.kv_heads, Q = Hq * D, KV = Hkv * D;
    std::vector<float> src[3] = {h, h, h};
    if (li > 0) {
        const int nq = L.full ? 3 : 1;
        std::vector<float> a = mix(blocks, h, L.attn_query.data(), nq, H);
        for (int j = 0; j < 3; j++) src[j].assign(a.begin() + (L.full ? j : 0) * H, a.begin() + ((L.full ? j : 0) + 1) * H);
    }
    if (msgs)
        for (int j = 0; j < 3; j++) src[j] = control(L.ctrl[j], src[j].data(), msgs + (size_t)j * H, H, c.gate_rank);
    std::vector<float> n[3];
    for (int j = 0; j < 3; j++) {
        n[j].resize((size_t)H);
        rms(src[j].data(), L.norm[L.full ? j : 0].data(), H, c.eps, n[j].data());
    }
    Proj pj;
    pj.q.resize((size_t)Q), pj.k.resize((size_t)KV), pj.v.resize((size_t)KV), pj.r.resize((size_t)(Hq * c.d_rel)), pj.sink.resize((size_t)Hq), pj.gate.resize((size_t)Q);
    matvec(L.wq, 0, Q, n[0].data(), pj.q.data());
    matvec(L.wk, 0, KV, n[1].data(), pj.k.data());
    matvec(L.wv, 0, KV, n[2].data(), pj.v.data());
    matvec(L.wr, 0, Hq * c.d_rel, n[0].data(), pj.r.data());
    matvec(L.sink, 0, Hq, n[0].data(), pj.sink.data());
    matvec(L.gate, 0, Q, n[0].data(), pj.gate.data());
    if (L.full) {
        pj.kd.resize((size_t)(Hkv * c.conv));
        pj.vd.resize((size_t)(Hkv * c.conv));
        matvec(L.k_dyn, 0, Hkv * c.conv, n[1].data(), pj.kd.data());
        matvec(L.v_dyn, 0, Hkv * c.conv, n[2].data(), pj.vd.data());
    }
    std::vector<float> att = attend(L, V, pj);
    std::vector<float> o((size_t)H);
    matvec(L.wo, 0, H, att.data(), o.data());
    conv_step(L.attn_conv, V.hist[2], nullptr, 1, c.conv, o.data(), H);
    std::vector<float> res;
    if (li % c.block == 0) {
        blocks.push_back(h);
        res = o;
    } else {
        res = h;
        for (int i = 0; i < H; i++) res[i] += o[i];
    }
    std::vector<float> m = mix(blocks, res, L.ffn_query.data(), 1, H);
    if (msgs) m = control(L.ctrl[3], m.data(), msgs + (size_t)3 * H, H, c.gate_rank);
    std::vector<float> mn((size_t)H), f((size_t)H);
    rms(m.data(), L.ffn_norm.data(), H, c.eps, mn.data());
    moe(L, mn.data(), f.data());
    conv_step(L.ffn_conv, V.hist[3], nullptr, 1, c.conv, f.data(), H);
    for (int i = 0; i < H; i++) res[i] += f[i];
    return res;
}

std::vector<float> InklingRef::forward(int32_t token, std::vector<float> *visit_out) {
    const InklingConfig &c = cfg;
    const int H = c.hidden;
    if (token < 0 || token >= c.vocab_unpadded) METINE_FAIL("inkling: token %d out of range", token);
    std::vector<float> e((size_t)H), h((size_t)H);
    embed.row(token, e.data());
    rms(e.data(), embed_norm.data(), H, c.eps, h.data());
    std::vector<std::vector<float>> blocks;
    auto run = [&](int li, int vi, const float *msgs) {
        h = visit(li, vi, h, blocks, msgs);
        if (visit_out) visit_out->insert(visit_out->end(), h.begin(), h.end());
    };
    for (int li = 0; li < c.loop_start; li++) run(li, li, nullptr);
    const std::vector<float> pre_h = h;
    const std::vector<std::vector<float>> pre_blocks = blocks;
    for (int li = c.loop_start; li < c.loop_end; li++) run(li, li, nullptr);
    const int core = c.loop_end - c.loop_start;
    for (int p = 1; p < c.passes; p++) {
        const std::vector<std::vector<float>> bank(blocks.begin() + (long)pre_blocks.size() + 1, blocks.end());
        const std::vector<float> prev = h;
        h = pre_h;
        blocks = pre_blocks;
        for (int j = 0; j < core; j++) {
            const int li = c.loop_start + j;
            std::vector<float> msgs = mix(bank, prev, layers[li].msg_query.data(), 4, H);
            run(li, c.layers + (p - 1) * core + j, msgs.data());
        }
    }
    for (int li = c.loop_end; li < c.layers; li++) run(li, li, nullptr);
    std::vector<float> y = mix(blocks, h, out_query.data(), 1, H), yn((size_t)H), logits((size_t)c.vocab_unpadded);
    rms(y.data(), final_norm.data(), H, c.eps, yn.data());
    matvec(unembed, 0, c.vocab_unpadded, yn.data(), logits.data());
    for (float &l : logits) l = softcap(l, c.final_softcap);
    pos++;
    return logits;
}
