#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

size_t complete_utf8(const std::string &s);

struct Tokenizer {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_rank;
    std::vector<std::pair<std::string, int32_t>> added;
    bool nfc = false, ignore_merges = false;
    void *regex = nullptr;

    explicit Tokenizer(const std::string &tokenizer_json);
    ~Tokenizer();
    Tokenizer(const Tokenizer &) = delete;
    Tokenizer &operator=(const Tokenizer &) = delete;

    std::vector<int32_t> encode(const std::string &text) const;
    std::string decode(const std::vector<int32_t> &ids) const;
    void decode_append(int32_t id, std::string &out) const;

private:
    void encode_segment(const std::string &text, std::vector<int32_t> &out) const;
    void bpe(const std::string &word, std::vector<int32_t> &out) const;
};
