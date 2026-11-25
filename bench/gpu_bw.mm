#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static const size_t kBytes = (size_t)4 << 30;

static void fail(const char *what, NSError *err) {
    fprintf(stderr, "%s: %s\n", what, err ? err.localizedDescription.UTF8String : "nil");
    exit(1);
}

int main() {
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
