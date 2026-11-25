#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static const int M = 128, N = 128, K = 256;

static void fail(const char *what, NSError *err) {
    fprintf(stderr, "%s: %s\n", what, err ? err.localizedDescription.UTF8String : "nil");
    exit(1);
}

static float fp4_e2m1(int code) {
    static const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (code & 8) ? -mag[code & 7] : mag[code & 7];
}

static int sext4(int code) { return code >= 8 ? code - 16 : code; }

struct Probe {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;

    id<MTLBuffer> buffer(const void *src, size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) fail("newBufferWithLength", nil);
        if (src) memcpy(b.contents, src, bytes);
        else memset(b.contents, 0, bytes);
        return b;
    }

    void run(const char *name, id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c) {
        NSError *err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
        if (!fn) fail(name, nil);
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) fail("newComputePipelineState", err);
        int kn[2] = {K, N};
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:c offset:0 atIndex:2];
        [enc setBytes:kn length:sizeof(kn) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(N / 32, M / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(pso.threadExecutionWidth * 4, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) fail(name, cb.error);
    }
};

template <typename Out>
static bool check(const char *name, const Out *got, const std::vector<double> &ref, double tol) {
    double max_err = 0, max_ref = 0;
    for (int i = 0; i < M * N; i++) {
        max_err = fmax(max_err, fabs((double)got[i] - ref[i]));
        max_ref = fmax(max_ref, fabs(ref[i]));
    }
    bool ok = max_err <= tol * fmax(1.0, max_ref);
    printf("| %s | %.3g | %.3g | %s |\n", name, max_err, max_ref, ok ? "OK" : "FAIL");
    return ok;
}

int main() {
    @autoreleasepool {
        Probe p;
        p.dev = MTLCreateSystemDefaultDevice();
        if (!p.dev) fail("MTLCreateSystemDefaultDevice", nil);
        p.queue = [p.dev newCommandQueue];
        NSError *err = nil;
        p.lib = [p.dev newLibraryWithURL:[NSURL fileURLWithPath:@TENSOR_PROBE_METALLIB] error:&err];
        if (!p.lib) fail("newLibraryWithURL", err);

        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> uf(-1.f, 1.f);
        std::uniform_int_distribution<int> u8(-127, 127), u4(0, 15);

        std::vector<__fp16> ah(M * K), bh(N * K);
        std::vector<int8_t> ai(M * K), bi(N * K);
        std::vector<uint8_t> b4(N * K / 2), bf4(N * K / 2);
        std::vector<int> q4(N * K), f4(N * K);
        for (auto &v : ah) v = (__fp16)uf(rng);
        for (auto &v : bh) v = (__fp16)uf(rng);
        for (auto &v : ai) v = (int8_t)u8(rng);
        for (auto &v : bi) v = (int8_t)u8(rng);
        for (int i = 0; i < N * K; i++) {
            q4[i] = u4(rng);
            f4[i] = u4(rng);
        }
        for (int i = 0; i < N * K / 2; i++) {
            b4[i] = (uint8_t)(q4[2 * i] | (q4[2 * i + 1] << 4));
            bf4[i] = (uint8_t)(f4[2 * i] | (f4[2 * i + 1] << 4));
        }

        std::vector<double> rh(M * N), ri(M * N), r4(M * N), rf4(M * N);
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double sh = 0, si = 0, s4 = 0, sf = 0;
                for (int k = 0; k < K; k++) {
                    double a = (double)ah[m * K + k];
                    sh += a * (double)bh[n * K + k];
                    si += (double)ai[m * K + k] * bi[n * K + k];
                    s4 += a * sext4(q4[n * K + k]);
                    sf += a * fp4_e2m1(f4[n * K + k]);
                }
                rh[m * N + n] = sh;
                ri[m * N + n] = si;
                r4[m * N + n] = s4;
                rf4[m * N + n] = sf;
            }

        id<MTLBuffer> bA = p.buffer(ah.data(), ah.size() * 2), bAi = p.buffer(ai.data(), ai.size());
        id<MTLBuffer> bC = p.buffer(nullptr, M * N * 4);
        printf("| kernel | max_abs_err | max_abs_ref | result |\n|---|---|---|---|\n");
        bool ok = true;
        p.run("mm_f16_f16", bA, p.buffer(bh.data(), bh.size() * 2), bC);
        ok &= check("mm_f16_f16", (const float *)bC.contents, rh, 1e-3);
        p.run("mm_i8_i8", bAi, p.buffer(bi.data(), bi.size()), bC);
        ok &= check("mm_i8_i8", (const int32_t *)bC.contents, ri, 0);
        p.run("mm_f16_i4", bA, p.buffer(b4.data(), b4.size()), bC);
        ok &= check("mm_f16_i4", (const float *)bC.contents, r4, 1e-3);
        p.run("mm_f16_fp4", bA, p.buffer(bf4.data(), bf4.size()), bC);
        ok &= check("mm_f16_fp4", (const float *)bC.contents, rf4, 1e-3);
        return ok ? 0 : 1;
    }
}
