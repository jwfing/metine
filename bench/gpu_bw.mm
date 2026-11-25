#import <Metal/Metal.h>
#include "cpu_read.h"
#include <pthread.h>
#include <pthread/qos.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static const size_t kBytes = (size_t)4 << 30;
static const size_t kCpuBytes = (size_t)8 << 30;
static const size_t kChunk = (size_t)64 << 20;

static std::atomic<bool> g_stop;
static std::atomic<uint64_t> g_cpu_bytes;

struct CpuArg {
    const unsigned char *base;
    size_t bytes;
    uint64_t sum;
};

static void fail(const char *what, NSError *err) {
    fprintf(stderr, "%s: %s\n", what, err ? err.localizedDescription.UTF8String : "nil");
    exit(1);
}

static double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void *cpu_worker(void *p) {
    CpuArg *a = (CpuArg *)p;
    if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) != 0) {
        fprintf(stderr, "pthread_set_qos_class_self_np failed\n");
        exit(1);
    }
    while (!g_stop.load(std::memory_order_relaxed)) {
        for (size_t off = 0; off + kChunk <= a->bytes && !g_stop.load(std::memory_order_relaxed); off += kChunk) {
            a->sum ^= cpu_read_range(a->base + off, kChunk);
            g_cpu_bytes.fetch_add(kChunk, std::memory_order_relaxed);
        }
    }
    return nullptr;
}

static void concurrent(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso,
                       id<MTLBuffer> src, id<MTLBuffer> out, uint32_t n4) {
    unsigned char *cpu_buf = (unsigned char *)malloc(kCpuBytes);
    if (!cpu_buf) fail("malloc", nil);
    memset(cpu_buf, 0x3c, kCpuBytes);
    const int reps = 40;
    printf("| cpu_threads | gpu_GB/s | cpu_GB/s | total_GB/s |\n|---|---|---|---|\n");
    for (int n : {0, 1, 2, 4, 6, 10}) {
        g_stop = false;
        g_cpu_bytes = 0;
        pthread_t tid[16];
        CpuArg args[16];
        for (int i = 0; i < n; i++) {
            args[i] = {cpu_buf + (kCpuBytes / n) * i, kCpuBytes / n, 0};
            if (pthread_create(&tid[i], nullptr, cpu_worker, &args[i]) != 0) fail("pthread_create", nil);
        }
        usleep(200000);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!cb) fail("commandBuffer", nil);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
        for (int r = 0; r < reps; r++)
            [enc dispatchThreadgroups:MTLSizeMake(16384, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        [enc endEncoding];
        uint64_t b0 = g_cpu_bytes.load();
        double t0 = now_sec();
        [cb commit];
        [cb waitUntilCompleted];
        double t1 = now_sec();
        uint64_t b1 = g_cpu_bytes.load();
        if (cb.error) fail("concurrent", cb.error);
        g_stop = true;
        for (int i = 0; i < n; i++)
            if (pthread_join(tid[i], nullptr) != 0) fail("pthread_join", nil);
        double gpu = (double)reps * kBytes / (cb.GPUEndTime - cb.GPUStartTime) / 1e9;
        double cpu = (b1 - b0) / (t1 - t0) / 1e9;
        printf("| %d | %.1f | %.1f | %.1f |\n", n, gpu, cpu, gpu + cpu);
    }
    free(cpu_buf);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) fail("MTLCreateSystemDefaultDevice", nil);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) fail("newCommandQueue", nil);
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@GPU_BW_METALLIB] error:&err];
        if (!lib) fail("newLibraryWithURL", err);
        id<MTLBuffer> src = [dev newBufferWithLength:kBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        if (!src || !out) fail("newBufferWithLength", nil);
        memset(src.contents, 0x5a, kBytes);
        uint32_t n4 = (uint32_t)(kBytes / 16);

        if (argc > 1 && strcmp(argv[1], "concurrent") != 0) {
            fprintf(stderr, "unknown argument: %s\n", argv[1]);
            return 1;
        }
        if (argc > 1) {
            id<MTLFunction> fn = [lib newFunctionWithName:@"read_u4_x4"];
            if (!fn) fail("read_u4_x4", nil);
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) fail("newComputePipelineState", err);
            concurrent(queue, pso, src, out, n4);
            return 0;
        }
        printf("| kernel | threads/tg | threadgroups | GB/s |\n|---|---|---|---|\n");
        double best_all = 0;
        for (const char *name : {"read_u4", "read_u4_x4"}) {
            id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
            if (!fn) fail(name, nil);
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) fail("newComputePipelineState", err);
            for (int tpg : {64, 128, 256, 512, 1024}) {
                if ((NSUInteger)tpg > pso.maxTotalThreadsPerThreadgroup) continue;
                for (int tgs : {64, 256, 1024, 4096, 16384}) {
                    double best = 1e30;
                    for (int t = 0; t < 5; t++) {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        if (!cb) fail("commandBuffer", nil);
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:src offset:0 atIndex:0];
                        [enc setBuffer:out offset:0 atIndex:1];
                        [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.error) fail(name, cb.error);
                        best = std::min(best, cb.GPUEndTime - cb.GPUStartTime);
                    }
                    double gbs = kBytes / best / 1e9;
                    best_all = std::max(best_all, gbs);
                    printf("| %s | %d | %d | %.1f |\n", name, tpg, tgs, gbs);
                }
            }
        }
        printf("peak_gbs = %.1f\n", best_all);
    }
    return 0;
}
