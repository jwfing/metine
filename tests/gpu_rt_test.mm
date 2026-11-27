#include "../src/gpu.h"
#include "../src/log.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

static int run(const std::string &path, uint64_t window) {
    WeightFile w = load_weights(path);
    Gpu gpu(GPU_RT_TEST_METALLIB);
    gpu.map_weights(w, window);
    std::vector<const Tensor *> picks;
    for (const Tensor &t : w.tensors) picks.push_back(&t);
    std::sort(picks.begin(), picks.end(), [](const Tensor *a, const Tensor *b) { return a->data < b->data; });
    const uint32_t chunk = 4096;
    GpuBuf out = gpu.alloc_buffer((uint64_t)picks.size() * 2 * chunk);
    memset(out.cpu, 0xEE, out.bytes);
    GpuBuf chain = gpu.alloc_buffer(out.bytes);
    gpu.begin();
    for (size_t k = 0; k < picks.size(); k++) {
        const Tensor *t = picks[k];
        uint32_t n = (uint32_t)std::min<uint64_t>(chunk, t->bytes);
        uint64_t tail = t->bytes - n;
        gpu.dispatch("copy_bytes", (n + 255) / 256, 1, 256, {gpu.addr(*t), out.addr + (2 * k) * chunk}, &n, 4);
        gpu.dispatch("copy_bytes", (n + 255) / 256, 1, 256, {gpu.addr(*t) + tail, out.addr + (2 * k + 1) * chunk}, &n, 4);
    }
    uint32_t total = (uint32_t)out.bytes;
    gpu.barrier();
    gpu.dispatch("copy_bytes", (total + 255) / 256, 1, 256, {out.addr, chain.addr}, &total, 4);
    double t_gpu = gpu.end_and_wait();
    size_t bad = memcmp(out.cpu, chain.cpu, out.bytes) != 0;
    if (bad) METINE_LOG("barrier chain copy mismatch");
    for (size_t k = 0; k < picks.size(); k++) {
        const Tensor *t = picks[k];
        uint32_t n = (uint32_t)std::min<uint64_t>(chunk, t->bytes);
        if (memcmp(out.cpu + (2 * k) * chunk, t->data, n) != 0 ||
            memcmp(out.cpu + (2 * k + 1) * chunk, t->data + t->bytes - n, n) != 0) {
            if (bad++ < 5) METINE_LOG("mismatch in tensor %s", t->name.c_str());
        }
    }
    printf("%s %s window=%llu tensors=%zu dispatches=%zu gpu_ms=%.2f\n", bad ? "FAIL" : "OK  ", path.c_str(),
           (unsigned long long)window, picks.size(), picks.size() * 2 + 1, t_gpu * 1e3);
    return bad ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 3) METINE_FAIL("usage: gpu_rt_test <weights> <window_bytes>");
    return run(argv[1], strtoull(argv[2], nullptr, 10));
}
