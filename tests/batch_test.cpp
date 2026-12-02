#include "../src/log.h"
#include "../src/qwen_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) MINF_FAIL("usage: batch_test <mtw_dir>");
    QwenGpu m(argv[1], 512);
    const size_t V = (size_t)m.cfg.vocab;
    std::vector<int32_t> seq;
    for (int i = 0; i < 280; i++) seq.push_back(1000 + (i * 7919) % 50000);
    std::vector<std::vector<float>> ref;
    for (int i = 0; i < 40; i++) {
        const float *l = m.forward(seq[i]);
        ref.emplace_back(l, l + V);
    }
    auto argmax = [](const float *l, size_t n) { return (int32_t)(std::max_element(l, l + n) - l); };
    int fails = 0;
    for (size_t start : {24u, 252u}) {
        m.reset();
        m.prefill(seq.data(), (uint32_t)start, nullptr);
        m.snapshot(std::vector<int32_t>(seq.begin(), seq.begin() + (long)start), false);
        const std::vector<uint8_t> state = m.snap;
        std::vector<std::vector<float>> sref(start);
        for (size_t i = start; i < start + m.max_batch() + 3; i++) {
            const float *l = m.forward(seq[i]);
            sref.emplace_back(l, l + V);
        }
        for (uint32_t nb = 2; nb <= m.max_batch(); nb++) {
            for (int mode = 0; mode < 2; mode++) {
                m.restore(state, seq, false, "batch_test");
                double worst = 0, scale = 0;
                bool arg_ok = true;
                if (mode == 0) {
                    const float *l = m.forward_batch(seq.data() + start, nb);
                    for (uint32_t b = 0; b < nb; b++) {
                        const std::vector<float> &r = sref[start + b];
                        for (size_t i = 0; i < V; i++) {
                            worst = std::max(worst, (double)std::fabs(l[b * V + i] - r[i]));
                            scale = std::max(scale, (double)std::fabs(r[i]));
                        }
                        arg_ok &= argmax(l + b * V, V) == argmax(r.data(), V);
                    }
                } else {
                    const std::vector<int32_t> &v = m.verify(seq.data() + start, nb);
                    for (uint32_t b = 0; b < nb; b++) arg_ok &= v[b] == argmax(sref[start + b].data(), V);
                }
                for (size_t i = start + nb; i < start + nb + 3; i++) {
                    const float *l = m.forward(seq[i]);
                    for (size_t j = 0; j < V; j++) {
                        worst = std::max(worst, (double)std::fabs(l[j] - sref[i][j]));
                        scale = std::max(scale, (double)std::fabs(sref[i][j]));
                    }
                    arg_ok &= argmax(l, V) == argmax(sref[i].data(), V);
                }
                bool ok = arg_ok && std::isfinite(worst) && worst <= 1e-3 * scale;
                fails += !ok;
                printf("%s %s nb=%u at %u: max_abs_diff=%.3g (logit range %.3g), argmax %s, 3 single steps after the batch included\n",
                       ok ? "OK  " : "FAIL", mode ? "verify       " : "forward_batch", nb, (unsigned)start, worst, scale, arg_ok ? "equal" : "DIFFERS");
            }
        }
    }
    for (uint32_t chunk : {5u, 16u, 512u}) {
        m.reset();
        m.prefill_chunk = chunk;
        m.prefill(seq.data(), 39, nullptr);
        const float *l = m.forward(seq[39]);
        double err = 0, scale = 0;
        for (size_t j = 0; j < V; j++) {
            err = std::max(err, (double)std::fabs(l[j] - ref[39][j]));
            scale = std::max(scale, (double)std::fabs(ref[39][j]));
        }
        bool ok = argmax(l, V) == argmax(ref[39].data(), V) && err <= 0.05 * scale;
        fails += !ok;
        printf("%s prefill (%s, chunk %u) of 39 tokens then 1 step vs token-by-token: max_abs_diff=%.3g (range %.3g), argmax %s\n",
               ok ? "OK  " : "FAIL", m.tensor ? "int8 GEMM path" : "batched GEMV path", chunk, err, scale, argmax(l, V) == argmax(ref[39].data(), V) ? "equal" : "DIFFERS");
    }
    {
        m.reset();
        m.prefill_chunk = 512;
        m.prefill(seq.data(), 252, nullptr);
        for (int i = 252; i < 260; i++) m.forward(seq[i]);
        const float *lr = m.forward(seq[260]);
        const std::vector<float> ref260(lr, lr + V);
        for (uint32_t chunk : {100u, 512u}) {
            m.reset();
            m.prefill_chunk = chunk;
            m.prefill(seq.data(), 260, nullptr);
            const float *l = m.forward(seq[260]);
            double err = 0, scale = 0;
            for (size_t j = 0; j < V; j++) err = std::max(err, (double)std::fabs(l[j] - ref260[j])), scale = std::max(scale, (double)std::fabs(ref260[j]));
            const bool ok = argmax(l, V) == argmax(ref260.data(), V) && err <= 0.05 * scale;
            fails += !ok;
            printf("%s prefill (chunk %u) of 260 tokens then 1 step vs prefill 252 + 8 single steps: max_abs_diff=%.3g (range %.3g), argmax %s\n",
                   ok ? "OK  " : "FAIL", chunk, err, scale, argmax(l, V) == argmax(ref260.data(), V) ? "equal" : "DIFFERS");
        }
    }
    m.prefill_chunk = 512;
    {
        const QwenGpu::QMat &w = m.layers[0].proj_in[0];
        const uint32_t M = 40, K = w.k, N = w.rows, G = K / 64;
        GpuBuf xs = m.gpu.alloc_buffer((uint64_t)M * K * 4), a = m.gpu.alloc_buffer((uint64_t)M * K), as = m.gpu.alloc_buffer((uint64_t)M * G * 8),
               yg = m.gpu.alloc_buffer((uint64_t)M * N * 4), yr = m.gpu.alloc_buffer((uint64_t)M * N * 4);
        for (uint64_t i = 0; i < (uint64_t)M * K; i++) ((float *)xs.cpu)[i] = (float)((i * 2654435761u) % 2001) / 1000.0f - 1.0f;
        struct {
            uint32_t m, k;
            float eps;
            uint32_t norm, stride, swiglu, perm;
        } qp{M, K, m.cfg.eps, 1, K, 0, 1};
        struct {
            int32_t m, n, k, add;
        } gp{(int32_t)M, (int32_t)N, (int32_t)K, 0};
        struct {
            uint32_t rows, k;
            float eps;
        } vp{N, K, m.cfg.eps};
        m.gpu.begin();
        m.gpu.dispatch("quant_act", M, 1, 256, {xs.addr, m.gpu.addr(*m.layers[0].in_norm), a.addr, as.addr}, &qp, sizeof(qp));
        m.gpu.barrier();
        m.gpu.dispatch("gemm_q4", (N + 63) / 64, (M + 63) / 64, 128, {a.addr, as.addr, m.gpu.addr(*w.w), m.gpu.addr(*w.sb), yg.addr}, &gp, sizeof(gp));
        for (uint32_t r = 0; r < M; r++)
            m.gpu.dispatch("gemv_q4_norm", (N + 7) / 8, 1, 64,
                           {m.gpu.addr(*w.w), m.gpu.addr(*w.sb), xs.addr + (uint64_t)r * K * 4, yr.addr + (uint64_t)r * N * 4,
                            m.gpu.addr(*m.layers[0].in_norm)},
                           &vp, sizeof(vp));
        m.gpu.end_and_wait();
        double err = 0, scale = 0;
        for (uint64_t i = 0; i < (uint64_t)M * N; i++) {
            err = std::max(err, (double)std::fabs(((float *)yg.cpu)[i] - ((float *)yr.cpu)[i]));
            scale = std::max(scale, (double)std::fabs(((float *)yr.cpu)[i]));
        }
        bool ok = std::isfinite(err) && err <= 2e-2 * scale;
        fails += !ok;
        printf("%s gemm_q4 (int8 activations) vs gemv_q4_norm on layer 0 input projection %ux%u, %u rows: max_abs_diff=%.3g (range %.3g)\n",
               ok ? "OK  " : "FAIL", N, K, M, err, scale);
    }
    return fails ? 1 : 0;
}
