#pragma once

inline float conv_apply(float x, device const float *w, device float *hist, uint ch, uint n, uint kc, device const float *dyn, float scale) {
    float y = w[ch * kc + kc - 1] * x;
    for (uint k = 0; k + 1 < kc; k++) y += w[ch * kc + k] * hist[k * n + ch];
    if (dyn) {
        y += dyn[0] * x;
        for (uint lag = 1; lag < kc; lag++) y += dyn[lag] * hist[(kc - 1 - lag) * n + ch];
    }
    for (uint k = 0; k + 2 < kc; k++) hist[k * n + ch] = hist[(k + 1) * n + ch];
    hist[(kc - 2) * n + ch] = x;
    return (y + x) * scale;
}
