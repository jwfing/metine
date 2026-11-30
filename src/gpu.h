#pragma once
#include "weights.h"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

struct GpuBuf {
    uint64_t addr = 0;
    uint8_t *cpu = nullptr;
    uint64_t bytes = 0;
};

struct Device {
    std::string name, overrides;
    uint32_t family = 0, cores = 0;
    bool neural = false, tensor = true;
    uint64_t memory = 0, working_set = 0;

    std::string describe() const;
};

// minf.metallib next to the running executable (symlinks resolved).
std::string minf_metallib();

struct Gpu {
    Device device;
    void *dev = nullptr, *queue = nullptr, *alloc = nullptr, *cb = nullptr, *enc = nullptr;
    void *table = nullptr, *residency = nullptr, *event = nullptr, *lib = nullptr;
    uint64_t event_value = 0;
    bool residency_dirty = false;
    double gpu_seconds = 0;
    std::unordered_map<std::string, void *> pipelines;
    std::vector<void *> owned;
    GpuBuf consts;
    uint64_t consts_used = 0;
    std::unordered_map<const Tensor *, uint64_t> tensor_addr;

    explicit Gpu(const std::string &metallib);
    ~Gpu();
    Gpu(const Gpu &) = delete;
    Gpu &operator=(const Gpu &) = delete;

    GpuBuf alloc_buffer(uint64_t bytes);
    void map_weights(const WeightFile &w, uint64_t window);
    uint64_t addr(const Tensor &t) const;
    uint64_t allocated() const;
    void check_budget(const char *who) const;
    bool has_pipeline(const std::string &kernel);

    void begin();
    void dispatch(const std::string &kernel, uint32_t groups_x, uint32_t groups_y, uint32_t threads,
                  std::initializer_list<uint64_t> addrs, const void *params, uint32_t params_bytes);
    void barrier();

  private:
    void *pipeline(const std::string &kernel, bool must);

  public:
    double end_and_wait();
};
