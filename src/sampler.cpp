#include "sampler.h"

#include "log.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

Sampler::Sampler(const SamplerParams &p) : params(p), rng(p.seed) {
    if (p.temperature < 0 || p.top_k < 0 || p.top_p <= 0 || p.top_p > 1 || p.min_p < 0 || p.min_p >= 1 ||
        p.repetition_penalty <= 0)
        MINF_FAIL("sampler: invalid parameters");
}

void Sampler::penalize(std::vector<float> &logits) const {
    if (params.repetition_penalty == 1.0f && params.presence_penalty == 0.0f) return;
    std::unordered_set<int32_t> uniq(seen.begin(), seen.end());
    for (int32_t id : uniq) {
        float &l = logits[(size_t)id];
        if (params.repetition_penalty != 1.0f) l = l > 0 ? l / params.repetition_penalty : l * params.repetition_penalty;
        l -= params.presence_penalty;
    }
}

bool Sampler::untruncated() const { return params.temperature > 0 && params.top_k == 0 && params.top_p >= 1.0f; }

std::vector<Candidate> Sampler::full_distribution(std::vector<float> logits) const {
    if (!untruncated()) MINF_FAIL("sampler: full_distribution needs temperature > 0, top_k 0 and top_p 1");
    penalize(logits);
    const float mx = *std::max_element(logits.begin(), logits.end());
    const double t = params.temperature;
    const double floor = params.min_p > 0 ? mx + t * std::log((double)params.min_p) : -INFINITY;
    std::vector<Candidate> c;
    c.reserve(logits.size());
    double sum = 0;
    for (size_t i = 0; i < logits.size(); i++)
        if (logits[i] >= floor) {
            const double w = std::exp((logits[i] - (double)mx) / t);
            c.push_back({(int32_t)i, (float)w});
            sum += w;
        }
    for (Candidate &x : c) x.p = (float)(x.p / sum);
    return c;
}

std::vector<Candidate> Sampler::distribution(std::vector<float> logits) const {
    penalize(logits);
    std::vector<Candidate> c(logits.size());
    for (size_t i = 0; i < logits.size(); i++) c[i] = {(int32_t)i, logits[i]};
    auto by_logit = [](const Candidate &a, const Candidate &b) { return a.p > b.p || (a.p == b.p && a.id < b.id); };
    if (params.temperature == 0) {
        std::partial_sort(c.begin(), c.begin() + 1, c.end(), by_logit);
        return {{c[0].id, 1.0f}};
    }
    const size_t k = params.top_k > 0 ? std::min<size_t>((size_t)params.top_k, c.size()) : c.size();
    if (k <= 1024) {
        std::partial_sort(c.begin(), c.begin() + (long)k, c.end(), by_logit);
        c.resize(k);
        return finish(c);
    }
    if (k < c.size()) {
        std::nth_element(c.begin(), c.begin() + (long)(k - 1), c.end(), by_logit);
        c.resize(k);
    }
    const double t = params.temperature, mx = (double)std::max_element(c.begin(), c.end(), [](const Candidate &a, const Candidate &b) { return a.p < b.p; })->p / t;
    double total = 0;
    for (const Candidate &x : c) total += std::exp((double)x.p / t - mx);
    // Sort only the prefix that top_p and min_p can keep.
    for (size_t m = std::min<size_t>(k, 64);; m = std::min(k, m * 8)) {
        std::partial_sort(c.begin(), c.begin() + (long)m, c.end(), by_logit);
        if (m == k) break;
        double cum = 0;
        bool cut = false;
        for (size_t i = 0; i < m && !cut; i++) {
            const double pr = std::exp((double)c[i].p / t - mx) / total;
            cum += pr;
            cut = (params.top_p < 1.0f && cum >= params.top_p) || (i > 0 && pr < params.min_p / total);
        }
        if (cut) break;
    }
    return finish(c, total);
}

std::vector<Candidate> Sampler::finish(std::vector<Candidate> c, double total) const {
    const double t = params.temperature, mx = (double)c[0].p / t;
    if (total <= 0)
        for (const Candidate &x : c) total += std::exp((double)x.p / t - mx);
    std::vector<double> pr;
    double cum = 0;
    for (size_t i = 0; i < c.size(); i++) {
        const double q = std::exp((double)c[i].p / t - mx) / total;
        if (i > 0 && q < params.min_p * pr[0]) break;
        pr.push_back(q);
        cum += q;
        if (params.top_p < 1.0f && cum >= params.top_p) break;
    }
    c.resize(pr.size());
    for (size_t i = 0; i < pr.size(); i++) c[i].p = (float)(pr[i] / cum);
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
    std::vector<Candidate> d = untruncated() ? full_distribution(logits) : distribution(logits);
    int32_t id = pick(d, std::uniform_real_distribution<double>(0.0, 1.0)(rng));
    seen.push_back(id);
    return id;
}

std::vector<int32_t> Sampler::speculate(const float *logits, size_t vocab, const std::vector<int32_t> &in, const std::vector<std::vector<Candidate>> *q) {
    if (q && q->size() + 1 != in.size()) MINF_FAIL("sampler: %zu draft distributions for %zu drafts", q->size(), in.size() - 1);
    std::vector<int32_t> out;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    for (size_t b = 0; b < in.size(); b++) {
        std::vector<float> l(logits + b * vocab, logits + (b + 1) * vocab);
        std::vector<Candidate> d = untruncated() ? full_distribution(std::move(l)) : distribution(std::move(l));
        if (b + 1 == in.size()) {
            out.push_back(pick(d, uni(rng)));
            seen.push_back(out.back());
            return out;
        }
        const int32_t draft = in[b + 1];
        const std::vector<Candidate> one{{draft, 1.0f}}, &qd = q ? (*q)[b] : one;
        auto qprob = [&](int32_t id) {
            for (const Candidate &c : qd)
                if (c.id == id) return (double)c.p;
            return 0.0;
        };
        double pd = 0;
        for (const Candidate &c : d)
            if (c.id == draft) pd = c.p;
        if (qprob(draft) <= 0) MINF_FAIL("sampler: draft %d has probability 0 in its own draft distribution", draft);
        if (uni(rng) * qprob(draft) < pd) {
            out.push_back(draft);
            seen.push_back(draft);
            continue;
        }
        std::vector<Candidate> rest;
        double sum = 0;
        for (const Candidate &c : d) {
            const double w = c.p - qprob(c.id);
            if (w > 0) rest.push_back({c.id, (float)w}), sum += w;
        }
        for (Candidate &c : rest) c.p = (float)(c.p / sum);
        out.push_back(pick(rest.empty() ? d : rest, uni(rng)));
        seen.push_back(out.back());
        return out;
    }
    MINF_FAIL("sampler: speculate called with no tokens");
}
