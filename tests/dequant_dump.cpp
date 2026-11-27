#include "../src/dequant.h"
#include "../src/log.h"

#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) METINE_FAIL("usage: dequant_dump <weights>  (stdin: 'gguf <tensor> <row>', 'mlx <prefix> <row>' or 'expert <prefix> <row>')");
    WeightFile w = load_weights(argv[1]);
    std::unordered_map<std::string, const Tensor *> by_name;
    for (const Tensor &t : w.tensors) by_name[t.name] = &t;
    auto get = [&](const std::string &n) {
        auto it = by_name.find(n);
        if (it == by_name.end()) METINE_FAIL("tensor %s not found", n.c_str());
        return it->second;
    };
    std::string kind, name;
    int64_t row;
    std::vector<float> buf;
    while (std::cin >> kind >> name >> row) {
        if (kind == "gguf") {
            const Tensor *t = get(name);
            buf.resize(tensor_cols(*t));
            dequant_row(*t, row, buf.data());
        } else if (kind == "mlx") {
            const Tensor *t = get(name + ".weight");
            buf.resize(get(name + ".scales")->shape[1] * 64);
            dequant_mlx_row(*t, *get(name + ".scales"), *get(name + ".biases"), row, buf.data());
        } else if (kind == "expert") {
            const Tensor *t = get(name + "_weight"), *sc = get(name + "_weight_scale");
            std::vector<float> factor;
            if (by_name.count(name + "_weight_amax")) {
                const Tensor *amax = get(name + "_weight_amax"), *dt = get(name + "_weight_outer_scale_denominator");
                if (amax->dtype != DType::F32 || dt->dtype != DType::F32) METINE_FAIL("%s: amax and denominator must be F32", name.c_str());
                const float den = *(const float *)dt->data;
                for (int64_t e = 0; e < amax->shape[0]; e++) factor.push_back(((const float *)amax->data)[e] / den);
            }
            buf.resize(factor.empty() ? tensor_cols(*t) : 2 * tensor_cols(*t));
            dequant_expert_row(*t, *sc, factor.empty() ? nullptr : factor.data(), row, buf.data());
        } else {
            METINE_FAIL("unknown kind %s", kind.c_str());
        }
        fwrite(buf.data(), 4, buf.size(), stdout);
    }
    return 0;
}
