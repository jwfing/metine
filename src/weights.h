#pragma once
#include "json.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

enum class DType {
    F32, F16, BF16, U32, U8, I64, F8_E4M3,
    Q8_0, Q2_K, Q4_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M, IQ4_NL, IQ4_XS,
};

const char *dtype_name(DType t);

struct Tensor {
    std::string name;
    DType dtype;
    std::vector<int64_t> shape;
    const uint8_t *data;
    uint64_t bytes;
};

struct GgufValue {
    uint32_t type = 0;
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0;
    std::string s;
    uint32_t arr_type = 0;
    std::vector<GgufValue> arr;
};

struct MappedFile {
    std::string path;
    const uint8_t *base = nullptr;
    size_t size = 0;
    explicit MappedFile(const std::string &path);
    ~MappedFile();
    MappedFile(const MappedFile &) = delete;
    MappedFile &operator=(const MappedFile &) = delete;
};

struct WeightFile {
    std::string format;
    uint32_t gguf_version = 0;
    std::vector<std::pair<std::string, GgufValue>> gguf_meta;
    std::vector<std::pair<std::string, std::string>> st_meta;
    std::vector<std::unique_ptr<MappedFile>> files;
    std::vector<Tensor> tensors;
};

WeightFile load_weights(const std::string &path);
bool read_file(const std::string &path, std::vector<uint8_t> &out);
