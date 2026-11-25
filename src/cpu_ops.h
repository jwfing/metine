#pragma once
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <vector>

inline void rms_norm(const float *x, const float *w, int n, float eps, float *y) {
    float ss = 0;
    vDSP_svesq(x, 1, &ss, (vDSP_Length)n);
    float inv = 1.0f / std::sqrt(ss / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return std::max(x, 0.0f) + std::log1p(std::exp(-std::fabs(x))); }

struct DeltaNetDims {
    int C, K, Hk, Hv, Dk, Dv;
    float eps;
};

inline void deltanet_step(const DeltaNetDims &d, const float *qkv, const float *z, const float *a, const float *b,
                          const float *cw, const float *alog, const float *dtb, const float *gw, float *conv_state,
                          float *ssm_state, float *y) {
    std::vector<float> conv((size_t)d.C);
    for (int ch = 0; ch < d.C; ch++) {
        float s = cw[(size_t)ch * d.K + (d.K - 1)] * qkv[ch];
        for (int k = 0; k < d.K - 1; k++) s += cw[(size_t)ch * d.K + k] * conv_state[(size_t)k * d.C + ch];
        conv[ch] = silu(s);
    }
    for (int k = 0; k + 1 < d.K - 1; k++)
        std::copy(conv_state + (size_t)(k + 1) * d.C, conv_state + (size_t)(k + 2) * d.C, conv_state + (size_t)k * d.C);
    std::copy(qkv, qkv + d.C, conv_state + (size_t)(d.K - 2) * d.C);
    float *q = conv.data(), *kk = conv.data() + d.Hk * d.Dk, *v = conv.data() + 2 * d.Hk * d.Dk;
    const float inv2 = 1.0f / (float)d.Dk, inv = 1.0f / std::sqrt((float)d.Dk), eps2 = 1e-6f * inv2;
    for (int hh = 0; hh < d.Hk; hh++) {
        rms_norm(q + hh * d.Dk, nullptr, d.Dk, eps2, q + hh * d.Dk);
        rms_norm(kk + hh * d.Dk, nullptr, d.Dk, eps2, kk + hh * d.Dk);
        for (int i = 0; i < d.Dk; i++) {
            q[hh * d.Dk + i] *= inv2;
            kk[hh * d.Dk + i] *= inv;
        }
    }
    for (int hv = 0; hv < d.Hv; hv++) {
        const float *qh = q + (hv / (d.Hv / d.Hk)) * d.Dk, *kh = kk + (hv / (d.Hv / d.Hk)) * d.Dk, *vh = v + hv * d.Dv;
        float g = std::exp(-std::exp(alog[hv]) * softplus(a[hv] + dtb[hv])), beta = sigmoid(b[hv]);
        float *S = ssm_state + (size_t)hv * d.Dv * d.Dk;
        for (int i = 0; i < d.Dv * d.Dk; i++) S[i] *= g;
        for (int dv = 0; dv < d.Dv; dv++) {
            float mem = 0;
            for (int dk = 0; dk < d.Dk; dk++) mem += S[dv * d.Dk + dk] * kh[dk];
            float delta = (vh[dv] - mem) * beta, yy = 0;
            for (int dk = 0; dk < d.Dk; dk++) {
                S[dv * d.Dk + dk] += kh[dk] * delta;
                yy += S[dv * d.Dk + dk] * qh[dk];
            }
            y[(size_t)hv * d.Dv + dv] = yy;
        }
        rms_norm(y + hv * d.Dv, gw, d.Dv, d.eps, y + hv * d.Dv);
        for (int dv = 0; dv < d.Dv; dv++) y[(size_t)hv * d.Dv + dv] *= silu(z[(size_t)hv * d.Dv + dv]);
    }
}
