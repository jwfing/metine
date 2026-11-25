#pragma once
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#define M5E_LOG(...)                       \
    do {                                   \
        fprintf(stderr, "[m5e] ");         \
        fprintf(stderr, __VA_ARGS__);      \
        fprintf(stderr, "\n");             \
    } while (0)

struct M5eError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline thread_local bool m5e_throw = false;

[[noreturn]] __attribute__((format(printf, 1, 2))) inline void m5e_fail(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (m5e_throw) throw M5eError(buf);
    fprintf(stderr, "[m5e] error: %s\n", buf);
    exit(1);
}

#define M5E_FAIL(...) m5e_fail(__VA_ARGS__)
