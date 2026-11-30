#include "../src/log.h"
#include "../src/qwen_gpu.h"

#include <cmath>
#include <cstdio>
#include <map>

int main(int argc, char **argv) {
    if (argc != 2) MINF_FAIL("usage: draft_sample_test <qwen_mtw_dir>");
    QwenGpu m(argv[1], 512);
    if (!m.has_mtp) MINF_FAIL("draft_sample_test: the model has no mtp weights");
    std::vector<int32_t> seq;
    for (int i = 0; i < 41; i++) seq.push_back(1000 + (i * 7919) % 50000);
    m.prefill(seq.data(), 39, seq.data() + 1);
    m.snapshot(std::vector<int32_t>(seq.begin(), seq.begin() + 39), true);
    const std::vector<uint8_t> state = m.snap;
    SamplerParams sp;
    sp.temperature = 1.5f, sp.top_k = 20, sp.top_p = 0.95f, sp.seed = 11;
    if (!m.set_draft_sampling(&sp)) MINF_FAIL("draft_sample_test: draft sampling not enabled");
    const int N = 1500;
    std::map<int32_t, double> h0;
    std::vector<Candidate> q0;
    double e1 = 0, s1 = 0;
    bool same_q = true, in_support = true;
    for (int i = 0; i < N; i++) {
        m.restore(state, seq, true, "draft_sample_test");
        m.forward_batch(&seq[39], 1);
        const QwenGpu::SpecResult &r = m.spec_commit({seq[40]}, 2);
        if (r.q.size() != r.drafts.size() || r.q.empty()) MINF_FAIL("draft_sample_test: %zu draft distributions for %zu drafts", r.q.size(), r.drafts.size());
        if (q0.empty()) q0 = r.q[0];
        same_q &= r.q[0].size() == q0.size();
        for (size_t j = 0; j < q0.size() && same_q; j++) same_q &= r.q[0][j].id == q0[j].id && std::fabs(r.q[0][j].p - q0[j].p) < 1e-6f;
        h0[r.drafts[0]]++;
        if (r.drafts.size() > 1) {
            double qd = 0, sq = 0;
            for (const Candidate &c : r.q[1]) sq += (double)c.p * c.p, qd += c.id == r.drafts[1] ? c.p : 0.0;
            in_support &= qd > 0;
            e1 += qd, s1 += sq;
        }
    }
    double tv = 0;
    for (const Candidate &c : q0) tv += std::fabs(h0[c.id] / N - c.p), h0.erase(c.id);
    for (const auto &kv : h0) tv += kv.second / N;
    tv /= 2;
    const double tol = 4.0 * std::sqrt((double)q0.size() / N) / 2;
    const bool ok0 = same_q && tv <= tol, ok1 = in_support && std::fabs(e1 - s1) / s1 < 0.1;
    printf("%s first draft: %zu candidates, recorded q identical across runs: %s, TV(empirical, q) %.4f (tol %.4f)\n", ok0 ? "OK  " : "FAIL", q0.size(),
           same_q ? "yes" : "no", tv, tol);
    printf("%s second draft: drafts inside recorded q: %s, E[q(d)] %.4f vs sum q^2 %.4f\n", ok1 ? "OK  " : "FAIL", in_support ? "yes" : "no", e1 / N, s1 / N);
    return ok0 && ok1 ? 0 : 1;
}
