#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const int kThreads = 64 * 256;
static const int kTrials = 200;
static const int kWarmup = 50;

static void fail(const char *what, NSError *err) {
    fprintf(stderr, "%s: %s\n", what, err ? err.localizedDescription.UTF8String : "nil");
    exit(1);
}

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void check_values(id<MTLBuffer> buf, long dispatches) {
    const float *x = (const float *)buf.contents;
    float expect = (float)dispatches;
    for (int i = 0; i < kThreads; i++)
        if (x[i] != expect) {
            fprintf(stderr, "value mismatch at %d: %f != %f\n", i, x[i], expect);
            exit(1);
        }
}

static void legacy(id<MTLDevice> dev, id<MTLComputePipelineState> pso, id<MTLBuffer> buf) {
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    if (!queue) fail("newCommandQueue", nil);
    for (int n : {1, 50, 200, 500}) {
        std::vector<double> enc_us, wall_us, gpu_us;
        long total = 0;
        memset(buf.contents, 0, kThreads * 4);
        for (int t = 0; t < kTrials; t++) {
            double t0 = now_us();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!cb) fail("commandBuffer", nil);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf offset:0 atIndex:0];
            for (int i = 0; i < n; i++)
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            double t1 = now_us();
            [cb commit];
            [cb waitUntilCompleted];
            double t2 = now_us();
            if (cb.error) fail("legacy", cb.error);
            total += n;
            if (t < kWarmup) continue;
            enc_us.push_back(t1 - t0);
            wall_us.push_back(t2 - t0);
            gpu_us.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6);
        }
        check_values(buf, total);
        printf("| legacy | %d | %.1f | %.1f | %.1f | %.2f |\n", n, median(enc_us), median(gpu_us), median(wall_us),
               median(wall_us) / n);
    }
}

static void metal4(id<MTLDevice> dev, id<MTLComputePipelineState> pso, id<MTLBuffer> buf) {
    NSError *err = nil;
    id<MTL4CommandQueue> queue = [dev newMTL4CommandQueue];
    id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
    id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
    MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = 1;
    id<MTL4ArgumentTable> table = [dev newArgumentTableWithDescriptor:atd error:&err];
    MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
    id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsd error:&err];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (!queue || !alloc || !cb || !table || !rs || !ev) fail("metal4 setup", err);
    [rs addAllocation:buf];
    [rs commit];
    [queue addResidencySet:rs];
    [table setAddress:buf.gpuAddress atIndex:0];
    uint64_t signal = 0;
    for (int n : {1, 50, 200, 500}) {
        std::vector<double> enc_us, wall_us, gpu_us;
        long total = 0;
        memset(buf.contents, 0, kThreads * 4);
        for (int t = 0; t < kTrials; t++) {
            double t0 = now_us();
            [alloc reset];
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setArgumentTable:table];
            for (int i = 0; i < n; i++) {
                if (i > 0)
                    [enc barrierAfterEncoderStages:MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb endCommandBuffer];
            double t1 = now_us();
            id<MTL4CommandBuffer> cbs[1] = {cb};
            MTL4CommitOptions *opts = [MTL4CommitOptions new];
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            __block NSError *gpu_err = nil;
            __block double gpu_time = 0;
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
              gpu_err = fb.error;
              gpu_time = fb.GPUEndTime - fb.GPUStartTime;
              dispatch_semaphore_signal(done);
            }];
            [queue commit:cbs count:1 options:opts];
            [queue signalEvent:ev value:++signal];
            if (![ev waitUntilSignaledValue:signal timeoutMS:10000]) fail("metal4 event timeout", nil);
            double t2 = now_us();
            if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) != 0)
                fail("metal4 feedback timeout", nil);
            if (gpu_err) fail("metal4", gpu_err);
            total += n;
            if (t < kWarmup) continue;
            enc_us.push_back(t1 - t0);
            wall_us.push_back(t2 - t0);
            gpu_us.push_back(gpu_time * 1e6);
        }
        check_values(buf, total);
        printf("| metal4 | %d | %.1f | %.1f | %.1f | %.2f |\n", n, median(enc_us), median(gpu_us), median(wall_us),
               median(wall_us) / n);
    }
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) fail("MTLCreateSystemDefaultDevice", nil);
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@DISPATCH_METALLIB] error:&err];
        if (!lib) fail("newLibraryWithURL", err);
        id<MTLFunction> fn = [lib newFunctionWithName:@"step"];
        if (!fn) fail("step", nil);
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) fail("newComputePipelineState", err);
        id<MTLBuffer> buf = [dev newBufferWithLength:kThreads * 4 options:MTLResourceStorageModeShared];
        if (!buf) fail("newBufferWithLength", nil);
        printf("| api | dispatches | encode_us | gpu_us | wall_us | wall_us_per_dispatch |\n|---|---|---|---|---|---|\n");
        legacy(dev, pso, buf);
        metal4(dev, pso, buf);
    }
    return 0;
}
