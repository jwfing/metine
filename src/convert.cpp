#include "convert.h"

#include "dequant.h"
#include "inkling_ref.h"
#include "json.h"
#include "log.h"
#include "qwen_ref.h"
#include "tokenizer.h"
#include "weights.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <filesystem>
#include <memory>
#include <unordered_map>

namespace {

struct OutTensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<std::pair<const uint8_t *, uint64_t>> pieces;
    uint64_t bytes = 0;
    std::shared_ptr<std::vector<uint8_t>> owned;
    bool xor8 = false;
};

struct Writer {
    std::unordered_map<std::string, const Tensor *> by;
    std::vector<OutTensor> out;

    explicit Writer(const WeightFile &wf) {
        for (const Tensor &x : wf.tensors) by[x.name] = &x;
    }

    const Tensor &get(const std::string &n) const {
        auto it = by.find(n);
        if (it == by.end()) METINE_FAIL("convert: missing tensor %s", n.c_str());
        return *it->second;
    }

    void raw(const std::string &dst, const std::string &src) {
        const Tensor &t = get(src);
        out.push_back(OutTensor{dst, dtype_name(t.dtype), t.shape, {{t.data, t.bytes}}, t.bytes, nullptr});
    }

    void f32(const std::string &dst, const std::string &src, bool neg_exp = false) {
        const Tensor &t = get(src);
        int64_t rows = tensor_rows(t), cols = tensor_cols(t);
        auto buf = std::make_shared<std::vector<uint8_t>>((size_t)(rows * cols * 4));
        float *p = (float *)buf->data();
        for (int64_t r = 0; r < rows; r++) dequant_row(t, r, p + r * cols);
        if (neg_exp)
            for (int64_t i = 0; i < rows * cols; i++) p[i] = -std::exp(p[i]);
        out.push_back(OutTensor{dst, "F32", t.shape, {{buf->data(), buf->size()}}, buf->size(), buf});
    }

    void vec(const std::string &dst, const std::vector<float> &v) {
        auto buf = std::make_shared<std::vector<uint8_t>>(v.size() * 4);
        memcpy(buf->data(), v.data(), buf->size());
        out.push_back(OutTensor{dst, "F32", {(int64_t)v.size()}, {{buf->data(), buf->size()}}, buf->size(), buf});
    }

    void q8(const std::string &dst, const std::vector<const InklingRef::Mat *> &parts) {
        const int64_t cols = parts[0]->cols, row_bytes = cols / 32 * 34;
        if (cols % 32) METINE_FAIL("convert: %s has %lld columns, not a multiple of 32", dst.c_str(), (long long)cols);
        std::vector<std::pair<const InklingRef::Mat *, int64_t>> rows;
        for (const InklingRef::Mat *m : parts) {
            if (m->cols != cols) METINE_FAIL("convert: %s parts differ in columns", dst.c_str());
            for (int64_t r = 0; r < m->rows; r++) rows.push_back({m, r});
        }
        auto buf = std::make_shared<std::vector<uint8_t>>(rows.size() * row_bytes);
        uint8_t *base = buf->data();
        dispatch_apply(rows.size(), DISPATCH_APPLY_AUTO, ^(size_t i) {
          std::vector<float> x((size_t)cols);
          rows[i].first->row(rows[i].second, x.data());
          for (int64_t b = 0; b < cols / 32; b++) {
              const float *v = x.data() + b * 32;
              float amax = 0;
              for (int j = 0; j < 32; j++) amax = std::max(amax, std::fabs(v[j]));
              const __fp16 d = (__fp16)(amax / 127.0f);
              const float id = amax ? 127.0f / amax : 0.0f;
              uint8_t *o = base + i * row_bytes + b * 34;
              memcpy(o, &d, 2);
              for (int j = 0; j < 32; j++) o[2 + j] = (uint8_t)(int8_t)std::lround(v[j] * id);
          }
        });
        out.push_back(OutTensor{dst, "Q8_0", {(int64_t)rows.size(), cols}, {{buf->data(), buf->size()}}, buf->size(), buf});
    }

    void quant(const std::string &dst, const std::vector<std::string> &srcs) {
        OutTensor w{dst + ".weight", "U32", {0, 0}, {}, 0, nullptr, true}, sb{dst + ".sb", "BF16", {0, 0}, {}, 0, nullptr};
        sb.owned = std::make_shared<std::vector<uint8_t>>();
        for (const std::string &s : srcs) {
            const Tensor &tw = get(s + ".weight"), &ts = get(s + ".scales"), &tb = get(s + ".biases");
            if (tw.shape.size() != 2 || ts.shape.size() != 2 || tw.dtype != DType::U32 || ts.dtype != DType::BF16 || tb.dtype != DType::BF16 || ts.shape != tb.shape ||
                ts.shape[0] != tw.shape[0] || ts.shape[1] * 64 != tw.shape[1] * 8)
                METINE_FAIL("convert: %s is not a 4-bit group-64 MLX weight", s.c_str());
            if (w.shape[1] && w.shape[1] != tw.shape[1]) METINE_FAIL("convert: %s has a different input size", s.c_str());
            w.shape = {w.shape[0] + tw.shape[0], tw.shape[1]};
            sb.shape = {sb.shape[0] + ts.shape[0], ts.shape[1] * 2};
            w.pieces.push_back({tw.data, tw.bytes});
            w.bytes += tw.bytes;
            std::vector<uint8_t> &buf = *sb.owned;
            size_t base = buf.size();
            buf.resize(base + ts.bytes + tb.bytes);
            for (uint64_t e = 0; e < ts.bytes / 2; e++) {
                memcpy(&buf[base + 4 * e], ts.data + 2 * e, 2);
                memcpy(&buf[base + 4 * e + 2], tb.data + 2 * e, 2);
            }
            sb.bytes += ts.bytes + tb.bytes;
        }
        sb.pieces.push_back({sb.owned->data(), sb.bytes});
        out.push_back(w);
        out.push_back(sb);
    }

    void write(const std::string &dst, const std::string &meta) const {
        std::string header = "{\"__metadata__\":{\"format\":\"mtw\"," + meta + "}";
        uint64_t off = 0;
        for (const OutTensor &o : out) {
            header += ",\"" + o.name + "\":{\"dtype\":\"" + o.dtype + "\",\"shape\":[";
            for (size_t k = 0; k < o.shape.size(); k++) header += (k ? "," : "") + std::to_string(o.shape[k]);
            header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + o.bytes) + "]}";
            off = (off + o.bytes + 255) / 256 * 256;
        }
        header += "}";
        while ((8 + header.size()) % 256) header += ' ';
        std::filesystem::create_directories(dst);
        std::string path = dst + "/model.mtw";
        FILE *f = fopen(path.c_str(), "wb");
        if (!f) METINE_FAIL("convert: cannot create %s", path.c_str());
        uint64_t n = header.size();
        bool ok = fwrite(&n, 8, 1, f) == 1 && fwrite(header.data(), 1, n, f) == n;
        static const uint8_t zeros[256] = {};
        std::vector<uint8_t> chunk(1 << 20);
        for (const OutTensor &o : out) {
            for (const auto &pc : o.pieces) {
                if (!o.xor8) {
                    ok = ok && fwrite(pc.first, 1, pc.second, f) == pc.second;
                    continue;
                }
                for (uint64_t off = 0; off < pc.second; off += chunk.size()) {
                    uint64_t n = std::min<uint64_t>(chunk.size(), pc.second - off);
                    for (uint64_t i = 0; i < n; i++) chunk[i] = pc.first[off + i] ^ 0x88;
                    ok = ok && fwrite(chunk.data(), 1, n, f) == n;
                }
            }
            uint64_t pad = (256 - o.bytes % 256) % 256;
            ok = ok && fwrite(zeros, 1, pad, f) == pad;
        }
        if (!ok || fclose(f) != 0) METINE_FAIL("convert: write %s failed", path.c_str());
        METINE_LOG("convert: wrote %s, %zu tensors, %.3f GB", path.c_str(), out.size(), (8 + n + off) / 1e9);
    }
};

void copy_files(const std::string &src, const std::string &dst) {
    for (const char *name : {"config.json", "generation_config.json", "tokenizer.json", "chat_template.jinja"}) {
        std::error_code ec;
        std::filesystem::copy_file(src + "/" + name, dst + "/" + name, std::filesystem::copy_options::overwrite_existing, ec);
        if (ec) METINE_FAIL("convert: copy %s/%s: %s", src.c_str(), name, ec.message().c_str());
    }
}

void convert_mlx(const std::string &src, const std::string &dst, const std::string &mtp_dir) {
    QwenConfig c = load_qwen_config(src);
    WeightFile wf = load_weights(src);
    Writer w(wf);
    std::unique_ptr<WeightFile> mtp;
    if (!mtp_dir.empty()) {
        if (json_parse_file(mtp_dir + "/config.json").at("model_type").as_string() != "qwen3_5_mtp")
            METINE_FAIL("convert: %s is not a qwen3_5_mtp model", mtp_dir.c_str());
        mtp = std::make_unique<WeightFile>(load_weights(mtp_dir));
        for (const Tensor &x : mtp->tensors) w.by["mtp." + x.name] = &x;
        w.quant("mtp.fc", {"mtp.fc"});
        w.f32("mtp.enorm", "mtp.pre_fc_norm_embedding.weight");
        w.f32("mtp.hnorm", "mtp.pre_fc_norm_hidden.weight");
        w.f32("mtp.norm", "mtp.norm.weight");
        const std::string p = "mtp.layers.0.", a = p + "self_attn.";
        w.f32("mtp.in_norm", p + "input_layernorm.weight");
        w.f32("mtp.post_norm", p + "post_attention_layernorm.weight");
        w.quant("mtp.gate_up", {p + "mlp.gate_proj", p + "mlp.up_proj"});
        w.quant("mtp.down", {p + "mlp.down_proj"});
        w.quant("mtp.attn_in", {a + "q_proj", a + "k_proj", a + "v_proj"});
        w.quant("mtp.attn_out", {a + "o_proj"});
        w.f32("mtp.q_norm", a + "q_norm.weight");
        w.f32("mtp.k_norm", a + "k_norm.weight");
    }
    const std::string m = "language_model.model.";
    w.quant("embed", {m + "embed_tokens"});
    w.quant("lm_head", {"language_model.lm_head"});
    w.f32("final_norm", m + "norm.weight");
    for (int i = 0; i < c.layers; i++) {
        std::string p = m + "layers." + std::to_string(i) + ".", q = "l" + std::to_string(i) + ".";
        w.f32(q + "in_norm", p + "input_layernorm.weight");
        w.f32(q + "post_norm", p + "post_attention_layernorm.weight");
        w.quant(q + "gate_up", {p + "mlp.gate_proj", p + "mlp.up_proj"});
        w.quant(q + "down", {p + "mlp.down_proj"});
        if ((i + 1) % c.full_interval != 0) {
            std::string a = p + "linear_attn.";
            w.quant(q + "lin_in", {a + "in_proj_qkv", a + "in_proj_z", a + "in_proj_b", a + "in_proj_a"});
            w.quant(q + "lin_out", {a + "out_proj"});
            w.f32(q + "conv", a + "conv1d.weight");
            w.f32(q + "ssm_a", a + "A_log", true);
            w.f32(q + "dt_bias", a + "dt_bias");
            w.f32(q + "gnorm", a + "norm.weight");
        } else {
            std::string a = p + "self_attn.";
            w.quant(q + "attn_in", {a + "q_proj", a + "k_proj", a + "v_proj"});
            w.quant(q + "attn_out", {a + "o_proj"});
            w.f32(q + "q_norm", a + "q_norm.weight");
            w.f32(q + "k_norm", a + "k_norm.weight");
        }
    }
    w.write(dst, "\"model\":\"qwen3_5\",\"q4\":\"xor8\",\"v_heads\":\"grouped\"");
    copy_files(src, dst);
}

double meta_num(const WeightFile &wf, const std::string &key) {
    for (const auto &kv : wf.gguf_meta)
        if (kv.first == key) {
            const GgufValue &v = kv.second;
            return v.type == 6 || v.type == 12 ? v.f : v.type == 0 || v.type == 2 || v.type == 4 || v.type == 10 ? (double)v.u : (double)v.i;
        }
    METINE_FAIL("convert: gguf has no %s", key.c_str());
}

void check_gguf_config(const WeightFile &wf, const QwenConfig &c, const Tokenizer &tok) {
    struct Item {
        const char *key;
        double want;
    } items[] = {
        {"qwen35.block_count", (double)c.layers},
        {"qwen35.embedding_length", (double)c.hidden},
        {"qwen35.feed_forward_length", (double)c.ffn},
        {"qwen35.attention.head_count", (double)c.heads},
        {"qwen35.attention.head_count_kv", (double)c.kv_heads},
        {"qwen35.attention.key_length", (double)c.head_dim},
        {"qwen35.attention.value_length", (double)c.head_dim},
        {"qwen35.rope.dimension_count", (double)c.rope_dims},
        {"qwen35.ssm.conv_kernel", (double)c.conv_kernel},
        {"qwen35.ssm.state_size", (double)c.lin_k_dim},
        {"qwen35.ssm.group_count", (double)c.lin_k_heads},
        {"qwen35.ssm.time_step_rank", (double)c.lin_v_heads},
        {"qwen35.ssm.inner_size", (double)c.lin_v_heads * c.lin_v_dim},
        {"qwen35.full_attention_interval", (double)c.full_interval},
    };
    for (const Item &it : items)
        if (meta_num(wf, it.key) != it.want) METINE_FAIL("convert: gguf %s = %g, config says %g", it.key, meta_num(wf, it.key), it.want);
    if (std::fabs(meta_num(wf, "qwen35.rope.freq_base") - c.rope_theta) > 1e-3 * c.rope_theta ||
        std::fabs(meta_num(wf, "qwen35.attention.layer_norm_rms_epsilon") - c.eps) > 1e-3 * c.eps)
        METINE_FAIL("convert: gguf rope base or rms eps differs from config");
    for (const auto &kv : wf.gguf_meta) {
        if (kv.first != "tokenizer.ggml.tokens") continue;
        const auto &toks = kv.second.arr;
        if ((int)toks.size() != c.vocab || toks.size() < tok.id_to_token.size())
            METINE_FAIL("convert: gguf has %zu tokens, config vocab %d, tokenizer %zu", toks.size(), c.vocab, tok.id_to_token.size());
        for (size_t i = 0; i < tok.id_to_token.size(); i++)
            if (toks[i].s != tok.id_to_token[i]) METINE_FAIL("convert: token %zu differs between gguf and tokenizer.json", i);
        return;
    }
    METINE_FAIL("convert: gguf has no tokenizer.ggml.tokens");
}

void convert_gguf(const std::string &src, const std::string &hf, const std::string &dst) {
    QwenConfig c = load_qwen_config(hf);
    WeightFile wf = load_weights(src);
    if (wf.format != "gguf") METINE_FAIL("convert: %s is not a gguf file", src.c_str());
    Tokenizer tok(hf + "/tokenizer.json");
    check_gguf_config(wf, c, tok);
    Writer w(wf);
    w.raw("embed.weight", "token_embd.weight");
    w.raw("lm_head.weight", "output.weight");
    w.f32("final_norm", "output_norm.weight");
    for (int i = 0; i < c.layers; i++) {
        std::string p = "blk." + std::to_string(i) + ".", q = "l" + std::to_string(i) + ".";
        w.f32(q + "in_norm", p + "attn_norm.weight");
        w.f32(q + "post_norm", p + "post_attention_norm.weight");
        w.raw(q + "gate.weight", p + "ffn_gate.weight");
        w.raw(q + "up.weight", p + "ffn_up.weight");
        w.raw(q + "down.weight", p + "ffn_down.weight");
        if ((i + 1) % c.full_interval != 0) {
            w.raw(q + "qkv.weight", p + "attn_qkv.weight");
            w.raw(q + "z.weight", p + "attn_gate.weight");
            w.raw(q + "beta.weight", p + "ssm_beta.weight");
            w.raw(q + "alpha.weight", p + "ssm_alpha.weight");
            w.raw(q + "lin_out.weight", p + "ssm_out.weight");
            w.f32(q + "conv", p + "ssm_conv1d.weight");
            w.f32(q + "ssm_a", p + "ssm_a");
            w.f32(q + "dt_bias", p + "ssm_dt.bias");
            w.f32(q + "gnorm", p + "ssm_norm.weight");
        } else {
            w.raw(q + "q.weight", p + "attn_q.weight");
            w.raw(q + "k.weight", p + "attn_k.weight");
            w.raw(q + "v.weight", p + "attn_v.weight");
            w.raw(q + "attn_out.weight", p + "attn_output.weight");
            w.f32(q + "q_norm", p + "attn_q_norm.weight");
            w.f32(q + "k_norm", p + "attn_k_norm.weight");
        }
    }
    w.write(dst, "\"model\":\"qwen3_5\",\"q4\":\"xor8\",\"v_heads\":\"tiled\"");
    copy_files(hf, dst);
}

void convert_inkling(const std::string &src, const std::string &dst) {
    InklingRef m(src);
    if (m.wf.format != "safetensors") METINE_FAIL("convert: inkling source must be the native safetensors directory");
    const InklingConfig &c = m.cfg;
    Writer w(m.wf);
    w.q8("embed", {&m.embed});
    w.q8("unembed", {&m.unembed});
    w.vec("embed_norm", m.embed_norm);
    w.vec("final_norm", m.final_norm);
    w.vec("out_query", m.out_query);
    for (int li = 0; li < c.layers; li++) {
        const InklingRef::Layer &L = m.layers[li];
        const std::string q = "l" + std::to_string(li) + ".";
        if (L.full) {
            w.q8(q + "attn_in", {&L.wq, &L.gate, &L.wr, &L.sink});
            w.q8(q + "k_in", {&L.wk, &L.k_dyn});
            w.q8(q + "v_in", {&L.wv, &L.v_dyn});
            w.vec(q + "norm1", L.norm[1]);
            w.vec(q + "norm2", L.norm[2]);
        } else {
            w.q8(q + "attn_in", {&L.wq, &L.wk, &L.wv, &L.gate, &L.wr, &L.sink});
        }
        w.q8(q + "attn_out", {&L.wo});
        w.vec(q + "norm0", L.norm[0]);
        w.vec(q + "ffn_norm", L.ffn_norm);
        w.vec(q + "q_scale", L.q_scale);
        w.vec(q + "rel_scale", L.rel_scale);
        w.vec(q + "rel_proj", L.rel_proj);
        w.vec(q + "k_conv", L.k_conv);
        w.vec(q + "v_conv", L.v_conv);
        w.vec(q + "attn_conv", L.attn_conv);
        w.vec(q + "ffn_conv", L.ffn_conv);
        if (li > 0) w.vec(q + "attn_query", L.attn_query);
        w.vec(q + "ffn_query", L.ffn_query);
        w.vec(q + "router", L.router);
        w.vec(q + "router_bias", L.router_bias);
        for (const auto &e : {std::make_pair("w13", &L.w13), std::make_pair("w2", &L.w2)}) {
            w.raw(q + e.first + ".weight", e.second->w->name);
            w.raw(q + e.first + ".scale", e.second->scale->name);
            if (!e.second->factor.empty()) w.vec(q + e.first + ".factor", e.second->factor);
        }
        if (li >= c.loop_start && li < c.loop_end) {
            w.vec(q + "msg_query", L.msg_query);
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < 3; j++) w.vec(q + "ctrl" + std::to_string(k) + std::to_string(j), L.ctrl[k][j]);
        }
    }
    w.write(dst, "\"model\":\"inkling2_loop\"");
    copy_files(src, dst);
}

}

void convert_model(const std::string &src, const std::string &dst, const std::string &extra) {
    bool gguf = src.size() > 5 && src.compare(src.size() - 5, 5, ".gguf") == 0;
    if (gguf && extra.empty()) METINE_FAIL("convert: a gguf source needs the HF config directory as third argument");
    std::string cfg_dir = gguf ? extra : src;
    if (!gguf && json_parse_file(src + "/config.json").at("model_type").as_string() == "inkling2_loop") {
        if (!extra.empty()) METINE_FAIL("convert: an inkling source takes no third argument");
        return convert_inkling(src, dst);
    }
    if (json_parse_file(cfg_dir + "/config.json").at("model_type").as_string() != "qwen3_5")
        METINE_FAIL("convert: %s is not a qwen3_5 model", cfg_dir.c_str());
    if (gguf) convert_gguf(src, extra, dst);
    else convert_mlx(src, dst, extra);
}
