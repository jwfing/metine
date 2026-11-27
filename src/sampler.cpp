#include "sampler.h"

#include "log.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

Sampler::Sampler(const SamplerParams &p) : params(p), rng(p.seed) {
    if (p.temperature < 0 || p.top_k < 0 || p.top_p <= 0 || p.top_p > 1 || p.min_p < 0 || p.min_p >= 1 ||
        p.repetition_penalty <= 0)
        METINE_FAIL("sampler: invalid parameters");
}

std::vector<Candidate> Sampler::distribution(std::vector<float> logits) const {
    std::unordered_set<int32_t> uniq(seen.begin(), seen.end());
    for (int32_t id : uniq) {
        float &l = logits[(size_t)id];
        if (params.repetition_penalty != 1.0f) l = l > 0 ? l / params.repetition_penalty : l * params.repetition_penalty;
        l -= params.presence_penalty;
    }
    std::vector<Candidate> c(logits.size());
    for (size_t i = 0; i < logits.size(); i++) c[i] = {(int32_t)i, logits[i]};
    auto by_logit = [](const Candidate &a, const Candidate &b) { return a.p > b.p || (a.p == b.p && a.id < b.id); };
    if (params.temperature == 0) {
        std::partial_sort(c.begin(), c.begin() + 1, c.end(), by_logit);
        return {{c[0].id, 1.0f}};
    }
    size_t k = params.top_k > 0 ? std::min<size_t>((size_t)params.top_k, c.size()) : c.size();
    std::partial_sort(c.begin(), c.begin() + (long)k, c.end(), by_logit);
    c.resize(k);
    return finish(c);
}

std::vector<Candidate> Sampler::finish(std::vector<Candidate> c) const {
    size_t k = c.size();
    double t = params.temperature, mx = (double)c[0].p / t, sum = 0;
    std::vector<double> pr(k);
    for (size_t i = 0; i < k; i++) sum += pr[i] = std::exp((double)c[i].p / t - mx);
    for (size_t i = 0; i < k; i++) pr[i] /= sum;
    size_t keep = k;
    double cum = 0;
    for (size_t i = 0; i < k && params.top_p < 1.0f; i++) {
        cum += pr[i];
        if (cum >= params.top_p) {
            keep = i + 1;
            break;
        }
    }
    size_t keep_min = 1;
    while (keep_min < keep && pr[keep_min] >= params.min_p * pr[0]) keep_min++;
    keep = keep_min;
    double norm = 0;
    for (size_t i = 0; i < keep; i++) norm += pr[i];
    c.resize(keep);
    for (size_t i = 0; i < keep; i++) c[i].p = (float)(pr[i] / norm);
    return c;
}

int32_t Sampler::pick(const std::vector<Candidate> &dist, double u) const {
    double cum = 0;
    for (const Candidate &c : dist) {
        cum += c.p;
        if (u < cum) return c.id;
    }
    return dist.back().id;
}

int32_t Sampler::sample_top(const std::vector<Candidate> &top) {
    std::vector<Candidate> d = finish(top);
    int32_t id = pick(d, std::uniform_real_distribution<double>(0.0, 1.0)(rng));
    seen.push_back(id);
    return id;
}

int32_t Sampler::sample(const std::vector<float> &logits) {
    std::vector<Candidate> d = distribution(logits);
    int32_t id = pick(d, std::uniform_real_distribution<double>(0.0, 1.0)(rng));
    seen.push_back(id);
    return id;
}

std::vector<int32_t> Sampler::speculate(const float *logits, size_t vocab, const std::vector<int32_t> &in) {
    std::vector<int32_t> out;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    for (size_t b = 0; b < in.size(); b++) {
        std::vector<Candidate> d = distribution(std::vector<float>(logits + b * vocab, logits + (b + 1) * vocab));
        if (b + 1 == in.size()) {
            out.push_back(pick(d, uni(rng)));
            seen.push_back(out.back());
            return out;
        }
        const int32_t draft = in[b + 1];
        double pd = 0;
        for (const Candidate &c : d)
            if (c.id == draft) pd = c.p;
        if (uni(rng) < pd) {
            out.push_back(draft);
            seen.push_back(draft);
            continue;
        }
        std::vector<Candidate> rest;
        for (const Candidate &c : d)
            if (c.id != draft) rest.push_back({c.id, (float)(c.p / (1.0 - pd))});
        out.push_back(pick(rest, uni(rng)));
        seen.push_back(out.back());
        return out;
    }
    METINE_FAIL("sampler: speculate called with no tokens");
}
