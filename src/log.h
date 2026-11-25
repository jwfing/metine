#pragma once
#include <cstdio>
#include <cstdlib>

#define M5E_LOG(...)                       \
    do {                                   \
        fprintf(stderr, "[m5e] ");         \
        fprintf(stderr, __VA_ARGS__);      \
        fprintf(stderr, "\n");             \
    } while (0)

#define M5E_FAIL(...)                      \
    do {                                   \
        fprintf(stderr, "[m5e] error: ");  \
        fprintf(stderr, __VA_ARGS__);      \
        fprintf(stderr, "\n");             \
        exit(1);                           \
    } while (0)
