#pragma once
#include "weights.h"

#include <string>
#include <vector>

struct QwenConfig {
    int hidden = 0, layers = 0, ffn = 0, vocab = 0;
    int heads = 0, kv_heads = 0, head_dim = 0, rope_dims = 0;
    int lin_k_heads = 0, lin_v_heads = 0, lin_k_dim = 0, lin_v_dim = 0, conv_kernel = 0;
    int full_interval = 0;
    float eps = 0, rope_theta = 0;
};

QwenConfig load_qwen_config(const std::string &model_dir);

struct QLinear {
    const Tensor *w = nullptr, *s = nullptr, *b = nullptr;
    int64_t out = 0, in = 0;
};

struct QwenRef {
    QwenConfig cfg;
    WeightFile wf;
    struct Layer {
        bool linear = false;
        const Tensor *in_norm = nullptr, *post_norm = nullptr;
        QLinear qkv, z, a, b, out;
        const Tensor *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *gnorm = nullptr;
        QLinear q, k, v, o;
        const Tensor *q_norm = nullptr, *k_norm = nullptr;
        QLinear gate, up, down;
        std::vector<float> conv_state, ssm_state, kcache, vcache;
    };
    std::vector<Layer> layers;
    QLinear embed, lm_head;
    const Tensor *final_norm = nullptr;
    int pos = 0;

    explicit QwenRef(const std::string &model_dir);
    std::vector<float> forward(int32_t token, std::vector<float> *layer_out = nullptr);
};
