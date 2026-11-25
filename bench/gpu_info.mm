#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "MTLCreateSystemDefaultDevice returned nil\n");
            return 1;
        }
        printf("name = %s\n", dev.name.UTF8String);
        printf("unified_memory = %d\n", dev.hasUnifiedMemory);
        printf("recommended_max_working_set_gb = %.2f\n", dev.recommendedMaxWorkingSetSize / 1e9);
        printf("max_buffer_length_gb = %.2f\n", dev.maxBufferLength / 1e9);
        printf("max_threadgroup_memory_bytes = %lu\n", (unsigned long)dev.maxThreadgroupMemoryLength);
        MTLSize t = dev.maxThreadsPerThreadgroup;
        printf("max_threads_per_threadgroup = %lu,%lu,%lu\n", (unsigned long)t.width, (unsigned long)t.height,
               (unsigned long)t.depth);
        printf("family_apple10 = %d\n", [dev supportsFamily:MTLGPUFamilyApple10]);
        printf("family_metal4 = %d\n", [dev supportsFamily:MTLGPUFamilyMetal4]);
        printf("architecture = %s\n", dev.architecture.name.UTF8String);
    }
    return 0;
}
