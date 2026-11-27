#pragma once
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#define METINE_LOG(...)                       \
    do {                                   \
        fprintf(stderr, "[metine] ");         \
        fprintf(stderr, __VA_ARGS__);      \
        fprintf(stderr, "\n");             \
    } while (0)

struct MetineError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline thread_local bool metine_throw = false;

[[noreturn]] __attribute__((format(printf, 1, 2))) inline void metine_fail(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (metine_throw) throw MetineError(buf);
    fprintf(stderr, "[metine] error: %s\n", buf);
    exit(1);
}

#define METINE_FAIL(...) metine_fail(__VA_ARGS__)
