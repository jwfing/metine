#include "log.h"
#include "weights.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>

namespace {

const char *kGgufTypeNames[] = {"u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool", "str", "arr", "u64", "i64", "f64"};

std::string escape(const std::string &s) {
    std::string o;
    for (char c : s) {
        if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else if (c == '\r') o += "\\r";
        else o += c;
    }
    return o;
}

std::string scalar(const GgufValue &v) {
    char buf[64];
    switch (v.type) {
    case 0: case 2: case 4: case 7: case 10: snprintf(buf, sizeof(buf), "%llu", (unsigned long long)v.u); return buf;
    case 1: case 3: case 5: case 11: snprintf(buf, sizeof(buf), "%lld", (long long)v.i); return buf;
    case 6: snprintf(buf, sizeof(buf), "%.9g", v.f); return buf;
    case 12: snprintf(buf, sizeof(buf), "%.17g", v.f); return buf;
    case 8: return escape(v.s);
    default: M5E_FAIL("gguf value type %u is not a scalar", v.type);
    }
}

std::string shape_str(const std::vector<int64_t> &shape) {
    std::string s;
    for (size_t k = 0; k < shape.size(); k++) s += (k ? "," : "") + std::to_string(shape[k]);
    return s;
}

int cmd_info(const std::string &path) {
    WeightFile w = load_weights(path);
    printf("format\t%s\n", w.format.c_str());
    if (w.format == "gguf") printf("gguf_version\t%u\n", w.gguf_version);
    for (const auto &kv : w.gguf_meta) {
        const GgufValue &v = kv.second;
        if (v.type == 9) {
            std::string head;
            for (size_t k = 0; k < v.arr.size() && k < 4; k++) head += (k ? " | " : "") + scalar(v.arr[k]);
            printf("meta\t%s\tarr[%s]\tlen=%zu\t%s\n", kv.first.c_str(), kGgufTypeNames[v.arr_type], v.arr.size(),
                   head.c_str());
        } else {
            printf("meta\t%s\t%s\t%s\n", kv.first.c_str(), kGgufTypeNames[v.type], scalar(v).c_str());
        }
    }
    for (const auto &kv : w.st_meta) printf("meta\t%s\tstr\t%s\n", kv.first.c_str(), escape(kv.second).c_str());
    std::map<std::string, std::pair<size_t, uint64_t>> by_type;
    uint64_t total = 0;
    for (const Tensor &t : w.tensors) {
        char head[17] = {0};
        for (int k = 0; k < 8 && (uint64_t)k < t.bytes; k++) snprintf(head + 2 * k, 3, "%02x", t.data[k]);
        printf("tensor\t%s\t%s\t%s\t%llu\t%s\n", t.name.c_str(), dtype_name(t.dtype), shape_str(t.shape).c_str(),
               (unsigned long long)t.bytes, head);
        auto &e = by_type[dtype_name(t.dtype)];
        e.first++;
        e.second += t.bytes;
        total += t.bytes;
    }
    for (const auto &kv : by_type)
        printf("dtype\t%s\t%zu\t%llu\n", kv.first.c_str(), kv.second.first, (unsigned long long)kv.second.second);
    printf("total\t%zu\t%llu\n", w.tensors.size(), (unsigned long long)total);
    return 0;
}

void usage() {
    fprintf(stderr, "usage: m5e info <model.gguf | model.safetensors | model_dir>\n");
    exit(1);
}

}

int main(int argc, char **argv) {
    if (argc < 2) usage();
    std::string cmd = argv[1];
    if (cmd == "info" && argc == 3) return cmd_info(argv[2]);
    usage();
}
