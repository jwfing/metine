#pragma once
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

static inline uint64_t cpu_read_range(const unsigned char *b, size_t bytes) {
    uint8x16_t s0 = vdupq_n_u8(0), s1 = s0, s2 = s0, s3 = s0;
    for (size_t i = 0; i + 64 <= bytes; i += 64) {
        s0 = veorq_u8(s0, vld1q_u8(b + i));
        s1 = veorq_u8(s1, vld1q_u8(b + i + 16));
        s2 = veorq_u8(s2, vld1q_u8(b + i + 32));
        s3 = veorq_u8(s3, vld1q_u8(b + i + 48));
    }
    return vgetq_lane_u64(vreinterpretq_u64_u8(veorq_u8(veorq_u8(s0, s1), veorq_u8(s2, s3))), 0);
}
