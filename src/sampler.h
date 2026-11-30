#pragma once
#include <cstdint>
#include <random>
#include <vector>

struct SamplerParams {
    float temperature = 1.0f;
    int top_k = 20;
    float top_p = 0.95f;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    uint64_t seed = 0;
};

struct Candidate {
    int32_t id;
    float p;
};

struct Sampler {
    SamplerParams params;
    std::mt19937_64 rng;
    std::vector<int32_t> seen;

    explicit Sampler(const SamplerParams &p);
    void penalize(std::vector<float> &logits) const;
    bool untruncated() const;
    std::vector<Candidate> distribution(std::vector<float> logits) const;
    std::vector<Candidate> full_distribution(std::vector<float> logits) const;
    std::vector<Candidate> finish(std::vector<Candidate> top, double total = 0) const;
    int32_t pick(const std::vector<Candidate> &dist, double u) const;
    int32_t sample(const std::vector<float> &logits);
    int32_t sample_top(const std::vector<Candidate> &top);
    std::vector<int32_t> speculate(const float *logits, size_t vocab, const std::vector<int32_t> &in, const std::vector<std::vector<Candidate>> *q = nullptr);
};
