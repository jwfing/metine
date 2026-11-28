#pragma once
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#define MINF_LOG(...)                       \
    do {                                   \
        fprintf(stderr, "[minf] ");         \
        fprintf(stderr, __VA_ARGS__);      \
        fprintf(stderr, "\n");             \
    } while (0)

struct MinfError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline thread_local bool minf_throw = false;

[[noreturn]] __attribute__((format(printf, 1, 2))) inline void minf_fail(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (minf_throw) throw MinfError(buf);
    fprintf(stderr, "[minf] error: %s\n", buf);
    exit(1);
}

#define MINF_FAIL(...) minf_fail(__VA_ARGS__)
