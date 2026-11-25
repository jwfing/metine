#pragma once
#include <Accelerate/Accelerate.h>
#include <cmath>

inline void rms_norm(const float *x, const float *w, int n, float eps, float *y) {
    float ss = 0;
    vDSP_svesq(x, 1, &ss, (vDSP_Length)n);
    float inv = 1.0f / std::sqrt(ss / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
}
