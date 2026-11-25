#include "convert.h"

#include "json.h"
#include "log.h"
#include "weights.h"

#include <cstdio>
#include <cstring>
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
};

struct Writer {
    std::unordered_map<std::string, const Tensor *> by;
    std::vector<OutTensor> out;

    const Tensor &get(const std::string &n) const {
        auto it = by.find(n);
        if (it == by.end()) M5E_FAIL("convert: missing tensor %s", n.c_str());
        return *it->second;
    }

    void copy(const std::string &dst, const std::string &src) {
        const Tensor &t = get(src);
        OutTensor o{dst, dtype_name(t.dtype), t.shape, {{t.data, t.bytes}}, t.bytes, nullptr};
        out.push_back(o);
    }

    void quant(const std::string &dst, const std::vector<std::string> &srcs) {
        OutTensor w{dst + ".weight", "U32", {0, 0}, {}, 0, nullptr}, sb{dst + ".sb", "BF16", {0, 0}, {}, 0, nullptr};
        sb.owned = std::make_shared<std::vector<uint8_t>>();
        for (const std::string &s : srcs) {
            const Tensor &tw = get(s + ".weight"), &ts = get(s + ".scales"), &tb = get(s + ".biases");
            if (tw.shape.size() != 2 || ts.shape.size() != 2 || tw.dtype != DType::U32 || ts.dtype != DType::BF16 || tb.dtype != DType::BF16 || ts.shape != tb.shape ||
                ts.shape[0] != tw.shape[0] || ts.shape[1] * 64 != tw.shape[1] * 8)
                M5E_FAIL("convert: %s is not a 4-bit group-64 MLX weight", s.c_str());
            if (w.shape[1] && w.shape[1] != tw.shape[1]) M5E_FAIL("convert: %s has a different input size", s.c_str());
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
};

void copy_file(const std::string &from, const std::string &to) {
    std::error_code ec;
    std::filesystem::copy_file(from, to, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) M5E_FAIL("convert: copy %s: %s", from.c_str(), ec.message().c_str());
}

}

void convert_qwen(const std::string &src, const std::string &dst) {
    Json cfg = json_parse_file(src + "/config.json");
    if (cfg.at("model_type").as_string() != "qwen3_5") M5E_FAIL("convert: %s is not a qwen3_5 model", src.c_str());
    const Json &t = cfg.at("text_config");
    int layers = (int)t.at("num_hidden_layers").as_int(), interval = (int)t.at("full_attention_interval").as_int();
    WeightFile wf = load_weights(src);
    Writer w;
    for (const Tensor &x : wf.tensors) w.by[x.name] = &x;
    const std::string m = "language_model.model.";
    w.quant("embed", {m + "embed_tokens"});
    w.quant("lm_head", {"language_model.lm_head"});
    w.copy("final_norm", m + "norm.weight");
    for (int i = 0; i < layers; i++) {
        std::string p = m + "layers." + std::to_string(i) + ".", q = "l" + std::to_string(i) + ".";
        w.copy(q + "in_norm", p + "input_layernorm.weight");
        w.copy(q + "post_norm", p + "post_attention_layernorm.weight");
        w.quant(q + "gate_up", {p + "mlp.gate_proj", p + "mlp.up_proj"});
        w.quant(q + "down", {p + "mlp.down_proj"});
        if ((i + 1) % interval != 0) {
            std::string a = p + "linear_attn.";
            w.quant(q + "lin_in", {a + "in_proj_qkv", a + "in_proj_z", a + "in_proj_b", a + "in_proj_a"});
            w.quant(q + "lin_out", {a + "out_proj"});
            w.copy(q + "conv", a + "conv1d.weight");
            w.copy(q + "a_log", a + "A_log");
            w.copy(q + "dt_bias", a + "dt_bias");
            w.copy(q + "gnorm", a + "norm.weight");
        } else {
            std::string a = p + "self_attn.";
            w.quant(q + "attn_in", {a + "q_proj", a + "k_proj", a + "v_proj"});
            w.quant(q + "attn_out", {a + "o_proj"});
            w.copy(q + "q_norm", a + "q_norm.weight");
            w.copy(q + "k_norm", a + "k_norm.weight");
        }
    }
    std::string header = "{\"__metadata__\":{\"format\":\"m5w\",\"model\":\"qwen3_5\"}";
    uint64_t off = 0;
    for (const OutTensor &o : w.out) {
        if (o.bytes % 16) M5E_FAIL("convert: tensor %s size %llu is not 16-byte aligned", o.name.c_str(), (unsigned long long)o.bytes);
        header += ",\"" + o.name + "\":{\"dtype\":\"" + o.dtype + "\",\"shape\":[";
        for (size_t k = 0; k < o.shape.size(); k++) header += (k ? "," : "") + std::to_string(o.shape[k]);
        header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + o.bytes) + "]}";
        off += o.bytes;
    }
    header += "}";
    while ((8 + header.size()) % 256) header += ' ';
    std::filesystem::create_directories(dst);
    std::string path = dst + "/model.m5w";
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) M5E_FAIL("convert: cannot create %s", path.c_str());
    uint64_t n = header.size();
    bool ok = fwrite(&n, 8, 1, f) == 1 && fwrite(header.data(), 1, n, f) == n;
    for (const OutTensor &o : w.out)
        for (const auto &pc : o.pieces) ok = ok && fwrite(pc.first, 1, pc.second, f) == pc.second;
    if (!ok || fclose(f) != 0) M5E_FAIL("convert: write %s failed", path.c_str());
    for (const char *name : {"config.json", "generation_config.json", "tokenizer.json", "chat_template.jinja"})
        copy_file(src + "/" + name, dst + "/" + name);
    M5E_LOG("convert: wrote %s, %zu tensors, %.3f GB", path.c_str(), w.out.size(), (8 + n + off) / 1e9);
}
