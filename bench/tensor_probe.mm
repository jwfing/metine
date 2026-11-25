#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

enum BType { B_F16, B_I8, B_I4, B_FP4, B_FP4_MX };

struct Case {
    const char *label;
    const char *kernel;
    int M, N, K;
    bool int_a;
    BType bt;
};

static const Case kCases[] = {
    {"f16 x f16", "mm_f16_f16", 128, 128, 256, false, B_F16},
    {"i8 x i8", "mm_i8_i8", 128, 128, 256, true, B_I8},
    {"f16 x i4", "mm_f16_i4", 128, 128, 256, false, B_I4},
    {"f16 x fp4", "mm_f16_fp4", 128, 128, 256, false, B_FP4},
    {"stride 400B (K=200)", "mm_f16_f16", 128, 128, 200, false, B_F16},
    {"slice", "mm_slice_f16", 128, 128, 256, false, B_F16},
    {"ragged M=100 N=70 K=96", "mm_slice_f16", 100, 70, 96, false, B_F16},
    {"ragged K=80", "mm_slice_f16", 128, 128, 80, false, B_F16},
    {"f16 x fp4 + ue8m0 scales", "mm_mx_fp4", 128, 128, 256, false, B_FP4_MX},
};

static void fail(const char *what, NSError *err) {
    fprintf(stderr, "%s: %s\n", what, err ? err.localizedDescription.UTF8String : "nil");
    exit(1);
}

static float fp4_e2m1(int code) {
    static const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (code & 8) ? -mag[code & 7] : mag[code & 7];
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) fail("MTLCreateSystemDefaultDevice", nil);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) fail("newCommandQueue", nil);
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@TENSOR_PROBE_METALLIB] error:&err];
        if (!lib) fail("newLibraryWithURL", err);
        auto buffer = [&](const void *src, size_t bytes) {
            id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!b) fail("newBufferWithLength", nil);
            if (src) memcpy(b.contents, src, bytes);
            else memset(b.contents, 0, bytes);
            return b;
        };

        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> uf(-1.f, 1.f);
        std::uniform_int_distribution<int> u8(-127, 127), u4(0, 15), ue(120, 134);
        bool all_ok = true;
        printf("| case | kernel | M | N | K | max_abs_err | max_abs_ref | tail_intact | result |\n|---|---|---|---|---|---|---|---|---|\n");
        for (const Case &c : kCases) {
            const int M = c.M, N = c.N, K = c.K;
            std::vector<double> av(M * K), bv(N * K);
            std::vector<uint8_t> abytes, bbytes, sbytes;
            if (c.int_a) {
                abytes.resize(M * K);
                for (int i = 0; i < M * K; i++) av[i] = (int8_t)(abytes[i] = (uint8_t)(int8_t)u8(rng));
            } else {
                abytes.resize(M * K * 2);
                __fp16 *p = (__fp16 *)abytes.data();
                for (int i = 0; i < M * K; i++) av[i] = (double)(p[i] = (__fp16)uf(rng));
            }
            if (c.bt == B_F16) {
                bbytes.resize(N * K * 2);
                __fp16 *p = (__fp16 *)bbytes.data();
                for (int i = 0; i < N * K; i++) bv[i] = (double)(p[i] = (__fp16)uf(rng));
            } else if (c.bt == B_I8) {
                bbytes.resize(N * K);
                for (int i = 0; i < N * K; i++) bv[i] = (int8_t)(bbytes[i] = (uint8_t)(int8_t)u8(rng));
            } else {
                bbytes.assign(N * K / 2, 0);
                for (int i = 0; i < N * K; i++) {
                    int q = u4(rng);
                    bbytes[i / 2] |= (uint8_t)(q << (4 * (i % 2)));
                    bv[i] = c.bt == B_I4 ? (q >= 8 ? q - 16 : q) : fp4_e2m1(q);
                }
                if (c.bt == B_FP4_MX) {
                    sbytes.resize(N * K / 32);
                    for (int n = 0; n < N; n++)
                        for (int kb = 0; kb < K / 32; kb++) {
                            int e = ue(rng);
                            sbytes[n * (K / 32) + kb] = (uint8_t)e;
                            for (int k = 0; k < 32; k++) bv[n * K + kb * 32 + k] *= ldexp(1.0, e - 127);
                        }
                }
            }
            std::vector<double> ref(M * N);
            for (int m = 0; m < M; m++)
                for (int n = 0; n < N; n++) {
                    double s = 0;
                    for (int k = 0; k < K; k++) s += av[m * K + k] * bv[n * K + k];
                    ref[m * N + n] = s;
                }

            id<MTLFunction> fn = [lib newFunctionWithName:@(c.kernel)];
            if (!fn) fail(c.kernel, nil);
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) fail("newComputePipelineState", err);
            id<MTLBuffer> bA = buffer(abytes.data(), abytes.size()), bB = buffer(bbytes.data(), bbytes.size());
            const int guard = 4096;
            id<MTLBuffer> bC = buffer(nullptr, (size_t)(M * N + guard) * 4);
            memset((uint32_t *)bC.contents + M * N, 0xA5, guard * 4);
            int knm[4] = {K, N, M, 0};
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!cb) fail("commandBuffer", nil);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bA offset:0 atIndex:0];
            [enc setBuffer:bB offset:0 atIndex:1];
            [enc setBuffer:bC offset:0 atIndex:2];
            [enc setBytes:knm length:sizeof(knm) atIndex:3];
            if (!sbytes.empty()) [enc setBuffer:buffer(sbytes.data(), sbytes.size()) offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(pso.threadExecutionWidth * 4, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) fail(c.kernel, cb.error);

            double max_err = 0, max_ref = 0;
            for (int i = 0; i < M * N; i++) {
                double got = c.int_a ? ((const int32_t *)bC.contents)[i] : ((const float *)bC.contents)[i];
                max_err = fmax(max_err, fabs(got - ref[i]));
                max_ref = fmax(max_ref, fabs(ref[i]));
            }
            bool guard_ok = true;
            for (int i = 0; i < guard; i++) guard_ok &= ((const uint32_t *)bC.contents)[M * N + i] == 0xA5A5A5A5u;
            double tol = c.int_a ? 0 : 1e-3 * fmax(1.0, max_ref);
            bool ok = max_err <= tol && guard_ok;
            all_ok &= ok;
            printf("| %s | %s | %d | %d | %d | %.3g | %.3g | %d | %s |\n", c.label, c.kernel, M, N, K, max_err, max_ref,
                   guard_ok, ok ? "OK" : "FAIL");
        }
        return all_ok ? 0 : 1;
    }
}
