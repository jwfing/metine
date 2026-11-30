#include "../src/log.h"
#include "../src/sampler.h"

#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

namespace {

double tv(const std::map<int32_t, double> &got, const std::vector<Candidate> &want, double n) {
    std::map<int32_t, double> w;
    for (const Candidate &c : want) w[c.id] = c.p;
    double d = 0;
    for (const auto &kv : got) d += std::fabs(kv.second / n - (w.count(kv.first) ? w[kv.first] : 0.0));
    for (const auto &kv : w)
        if (!got.count(kv.first)) d += kv.second;
    return d / 2;
}

}

int main() {
    const size_t V = 40, NB = 3;
    const int N = 400000;
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<float> logits(NB * V);
    for (float &l : logits) l = nd(rng);
    const int32_t d1 = 11, d2 = 17;
    logits[d1] = 6.0f;
    logits[V + d1] = 5.0f;
    logits[V + d2] = 4.5f;
    logits[2 * V + d1] = 5.0f;
    logits[2 * V + d2] = 5.0f;
    std::vector<int32_t> history = {3, 7};
    int fails = 0;
    struct Case {
        const char *name;
        SamplerParams p;
    } cases[] = {
        {"temp 0.8 top_k 10 top_p 0.9 presence 1.0", {0.8f, 10, 0.9f, 0.0f, 1.0f, 1.0f, 0}},
        {"temp 1.2 top_k 0 min_p 0.05 repeat 1.3", {1.2f, 0, 1.0f, 0.05f, 0.0f, 1.3f, 0}},
        {"temp 0 presence 2.0 (greedy with penalty)", {0.0f, 20, 1.0f, 0.0f, 2.0f, 1.0f, 0}},
    };
    for (const Case &c : cases) {
        Sampler ref(c.p);
        ref.seen = history;
        std::vector<Candidate> p0 = ref.distribution(std::vector<float>(logits.begin(), logits.begin() + V));
        std::vector<int32_t> in = {5, d1, d2};
        ref.seen.push_back(d1);
        std::vector<Candidate> p1 = ref.distribution(std::vector<float>(logits.begin() + V, logits.begin() + 2 * V));
        ref.seen.push_back(d2);
        std::vector<Candidate> p2 = ref.distribution(std::vector<float>(logits.begin() + 2 * V, logits.end()));
        std::map<int32_t, double> h0, h1, h2;
        double n1 = 0, n2 = 0;
        SamplerParams sp = c.p;
        sp.seed = 99;
        Sampler s(sp);
        for (int i = 0; i < N; i++) {
            s.seen = history;
            std::vector<int32_t> out = s.speculate(logits.data(), V, in);
            if (out.empty() || out.size() > NB) MINF_FAIL("speculate returned %zu tokens", out.size());
            h0[out[0]]++;
            if (out[0] == in[1]) {
                if (out.size() < 2) MINF_FAIL("accepted draft without a following token");
                h1[out[1]]++;
                n1++;
                if (out[1] == in[2]) {
                    h2[out[2]]++;
                    n2++;
                }
            }
        }
        double t0 = tv(h0, p0, N), t1 = n1 ? tv(h1, p1, n1) : 0, t2 = n2 ? tv(h2, p2, n2) : 0;
        double tol0 = 4.0 / std::sqrt((double)N), tol1 = n1 ? 4.0 / std::sqrt(n1) : 0, tol2 = n2 ? 4.0 / std::sqrt(n2) : 0;
        bool ok = t0 <= tol0 && t1 <= tol1 && t2 <= tol2 && n1 > 0;
        fails += !ok;
        printf("%s %-45s TV pos0 %.4f (tol %.4f), pos1|accept %.4f (n=%.0f, tol %.4f), pos2|accept %.4f (n=%.0f, tol %.4f)\n",
               ok ? "OK  " : "FAIL", c.name, t0, tol0, t1, n1, tol1, t2, n2, tol2);
    }
    const std::vector<std::vector<Candidate>> q = {{{d1, 0.5f}, {2, 0.2f}, {d2, 0.3f}}, {{d2, 0.6f}, {d1, 0.25f}, {9, 0.15f}}};
    std::discrete_distribution<int> q0({0.5, 0.2, 0.3}), q1({0.6, 0.25, 0.15});
    for (const Case &c : cases) {
        if (c.p.temperature == 0) continue;
        Sampler ref(c.p);
        ref.seen = history;
        std::vector<Candidate> p0 = ref.distribution(std::vector<float>(logits.begin(), logits.begin() + V));
        ref.seen.push_back(d1);
        std::vector<Candidate> p1 = ref.distribution(std::vector<float>(logits.begin() + V, logits.begin() + 2 * V));
        ref.seen.push_back(d2);
        std::vector<Candidate> p2 = ref.distribution(std::vector<float>(logits.begin() + 2 * V, logits.end()));
        std::map<int32_t, double> h0, h1, h2;
        double n1 = 0, n2 = 0;
        SamplerParams sp = c.p;
        sp.seed = 7;
        Sampler s(sp);
        std::mt19937 dr(5);
        for (int i = 0; i < N; i++) {
            s.seen = history;
            const std::vector<int32_t> in = {5, q[0][(size_t)q0(dr)].id, q[1][(size_t)q1(dr)].id};
            std::vector<int32_t> out = s.speculate(logits.data(), V, in, &q);
            h0[out[0]]++;
            if (in[1] == d1 && out[0] == d1) {
                h1[out[1]]++;
                n1++;
                if (in[2] == d2 && out[1] == d2) {
                    h2[out[2]]++;
                    n2++;
                }
            }
        }
        double t0 = tv(h0, p0, N), t1 = tv(h1, p1, n1), t2 = n2 ? tv(h2, p2, n2) : 0;
        double tol0 = 4.0 / std::sqrt((double)N), tol1 = 4.0 / std::sqrt(n1), tol2 = n2 ? 4.0 / std::sqrt(n2) : 0;
        bool ok = t0 <= tol0 && t1 <= tol1 && t2 <= tol2 && n1 > 0;
        fails += !ok;
        printf("%s drafts sampled from q, %-28s TV pos0 %.4f (tol %.4f), pos1|accept %.4f (n=%.0f, tol %.4f), pos2|accept %.4f (n=%.0f, tol %.4f)\n",
               ok ? "OK  " : "FAIL", c.name, t0, tol0, t1, n1, tol1, t2, n2, tol2);
    }
    return fails ? 1 : 0;
}
