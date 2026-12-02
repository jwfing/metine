#pragma once
#include "weights.h"

#include <cstdint>
#include <string>

void convert_model(const std::string &src, const std::string &dst_dir, const std::string &extra);
// Identifies the target lm_head a DSpine draft's serial tables were built from.
inline uint64_t dspine_lm_head_id(const Tensor &sb) {
    uint64_t h = 1469598103934665603ull;
    for (uint64_t i = 0; i < sb.bytes; i += 4096) h = (h ^ sb.data[i]) * 1099511628211ull;
    return h ^ sb.bytes;
}
