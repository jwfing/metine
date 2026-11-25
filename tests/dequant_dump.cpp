#include "../src/dequant.h"
#include "../src/log.h"

#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) M5E_FAIL("usage: dequant_dump <weights>  (stdin: 'gguf <tensor> <row>' or 'mlx <prefix> <row>')");
    WeightFile w = load_weights(argv[1]);
    std::unordered_map<std::string, const Tensor *> by_name;
    for (const Tensor &t : w.tensors) by_name[t.name] = &t;
    auto get = [&](const std::string &n) {
        auto it = by_name.find(n);
        if (it == by_name.end()) M5E_FAIL("tensor %s not found", n.c_str());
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
        } else {
            M5E_FAIL("unknown kind %s", kind.c_str());
        }
        fwrite(buf.data(), 4, buf.size(), stdout);
    }
    return 0;
}
