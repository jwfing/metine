#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct Shape {
    int M, N, K;
};

struct Case {
    const char *label;
    Shape s;
};

static void fail(const char *what, NSError *err) {
    fprintf(stderr, "%s: %s\n", what, err ? err.localizedDescription.UTF8String : "nil");
    exit(1);
}

static const Case kCases[] = {
    {"qwen ffn_up M=512", {512, 17408, 5120}},     {"qwen ffn_up M=2048", {2048, 17408, 5120}},
    {"qwen ffn_down M=2048", {2048, 5120, 17408}}, {"qwen deltanet_in M=2048", {2048, 10240, 5120}},
    {"qwen attn_q M=2048", {2048, 6144, 5120}},    {"inkling attn_q M=2048", {2048, 3072, 2304}},
    {"inkling expert M=128", {128, 1152, 2304}},   {"inkling expert M=512", {512, 1152, 2304}},
    {"inkling expert_down M=128", {128, 2304, 1152}}, {"inkling expert_down M=512", {512, 2304, 1152}},
};

static const char *kKernels[] = {"mm_f16_f16", "mm_bf16_bf16", "mm_i8_i8", "mm_f16_i8",
                                 "mm_f16_i4",  "mm_i8_i4",     "mm_f16_fp4"};

static const struct {
    int tm, tn, sg;
} kTiles[] = {{64, 32, 4}, {64, 64, 4}, {128, 64, 4}, {128, 128, 8}};

int main(int argc, char **argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) fail("MTLCreateSystemDefaultDevice", nil);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) fail("newCommandQueue", nil);
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@GEMM_BENCH_METALLIB] error:&err];
        if (!lib) fail("newLibraryWithURL", err);

        size_t max_a = 0, max_b = 0, max_c = 0;
        for (const Case &c : kCases) {
            max_a = std::max(max_a, (size_t)c.s.M * c.s.K * 2);
            max_b = std::max(max_b, (size_t)c.s.N * c.s.K * 2);
            max_c = std::max(max_c, (size_t)c.s.M * c.s.N * 4);
        }
        std::mt19937 rng(7);
        std::uniform_int_distribution<int> mant(0, 1023);
        auto make = [&](size_t bytes) {
            id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!b) fail("newBufferWithLength", nil);
            uint16_t *p = (uint16_t *)b.contents;
            for (size_t i = 0; i < bytes / 2; i++) p[i] = (uint16_t)(0x3400 | mant(rng));
            return b;
        };
        id<MTLBuffer> bufA = make(max_a), bufB = make(max_b), bufC = make(max_c);

        const char *only = argc > 1 ? argv[1] : nullptr;
        bool known = !only || strcmp(only, "sg_scan") == 0 || strcmp(only, "sg_f16_f16") == 0;
        for (const char *k : kKernels) known |= only && strcmp(only, k) == 0;
        if (!known) {
            fprintf(stderr, "unknown argument: %s\n", only);
            return 1;
        }
        const int reps = 10, trials = 3;
        printf("| kernel | tile | case | M | N | K | ms | TFLOPS |\n|---|---|---|---|---|---|---|---|\n");
        auto bench = [&](const std::string &fname, const char *tile, const Case &c, int tm, int tn, int threads) {
            id<MTLFunction> fn = [lib newFunctionWithName:@(fname.c_str())];
            if (!fn) fail(fname.c_str(), nil);
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) fail("newComputePipelineState", err);
            double best = 1e30;
            for (int t = 0; t < trials; t++) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (!cb) fail("commandBuffer", nil);
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:bufA offset:0 atIndex:0];
                [enc setBuffer:bufB offset:0 atIndex:1];
                [enc setBuffer:bufC offset:0 atIndex:2];
                [enc setBytes:&c.s length:sizeof(Shape) atIndex:3];
                for (int r = 0; r < reps; r++)
                    [enc dispatchThreadgroups:MTLSizeMake(c.s.N / tn, c.s.M / tm, 1)
                        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) fail(fname.c_str(), cb.error);
                best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) / reps);
            }
            double tflops = 2.0 * c.s.M * c.s.N * (double)c.s.K / best / 1e12;
            printf("| %s | %s | %s | %d | %d | %d | %.3f | %.2f |\n", fname.c_str(), tile, c.label, c.s.M, c.s.N, c.s.K,
                   best * 1e3, tflops);
            fflush(stdout);
        };
        for (const char *k : kKernels) {
            if (only && strcmp(only, k) != 0) continue;
            for (const auto &t : kTiles) {
                char tile[32];
                snprintf(tile, sizeof(tile), "%dx%d_sg%d", t.tm, t.tn, t.sg);
                std::string fname = std::string(k) + "_" + tile;
                for (const Case &c : kCases) bench(fname, tile, c, t.tm, t.tn, t.sg * 32);
            }
        }
        if (only && strcmp(only, "sg_scan") == 0)
            for (int sg : {1, 2, 4, 8}) {
                char tile[32];
                snprintf(tile, sizeof(tile), "64x64_sg%d", sg);
                for (const Case &c : kCases) bench(std::string("mm_f16_f16_") + tile, tile, c, 64, 64, sg * 32);
            }
        if (!only || strcmp(only, "sg_f16_f16") == 0)
            for (const Case &c : kCases) bench("sg_f16_f16_64x64_sg4", "64x64_sg4", c, 64, 64, 128);
    }
    return 0;
}
