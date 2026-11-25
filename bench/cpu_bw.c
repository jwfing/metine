#include <arm_neon.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

#define BUF_BYTES ((size_t)12 << 30)
#define PASSES 3
#define REPEATS 3

static unsigned char *g_buf;
static size_t g_per;
static qos_class_t g_qos;

typedef struct {
    int id;
    uint64_t sum;
} worker_t;

static void *read_worker(void *p) {
    worker_t *w = p;
    if (pthread_set_qos_class_self_np(g_qos, 0) != 0) {
        fprintf(stderr, "pthread_set_qos_class_self_np failed\n");
        exit(1);
    }
    const unsigned char *b = g_buf + (size_t)w->id * g_per;
    uint8x16_t s0 = vdupq_n_u8(0), s1 = s0, s2 = s0, s3 = s0;
    for (int r = 0; r < PASSES; r++) {
        for (size_t i = 0; i + 64 <= g_per; i += 64) {
            s0 = veorq_u8(s0, vld1q_u8(b + i));
            s1 = veorq_u8(s1, vld1q_u8(b + i + 16));
            s2 = veorq_u8(s2, vld1q_u8(b + i + 32));
            s3 = veorq_u8(s3, vld1q_u8(b + i + 48));
        }
    }
    w->sum = vgetq_lane_u64(vreinterpretq_u64_u8(veorq_u8(veorq_u8(s0, s1), veorq_u8(s2, s3))), 0);
    return NULL;
}

static double now_sec(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void print_sysctl(const char *name) {
    int64_t v = 0;
    size_t len = sizeof(v);
    if (sysctlbyname(name, &v, &len, NULL, 0) != 0) {
        fprintf(stderr, "sysctl %s failed\n", name);
        exit(1);
    }
    printf("%s = %lld\n", name, (long long)v);
}

static double measure(qos_class_t qos, int threads, uint64_t *checksum) {
    g_qos = qos;
    g_per = (BUF_BYTES / threads) & ~(size_t)63;
    pthread_t tid[16];
    worker_t w[16];
    double t0 = now_sec();
    for (int i = 0; i < threads; i++) {
        w[i].id = i;
        if (pthread_create(&tid[i], NULL, read_worker, &w[i]) != 0) {
            fprintf(stderr, "pthread_create failed\n");
            exit(1);
        }
    }
    uint64_t x = 0;
    for (int i = 0; i < threads; i++) {
        if (pthread_join(tid[i], NULL) != 0) {
            fprintf(stderr, "pthread_join failed\n");
            exit(1);
        }
        x ^= w[i].sum;
    }
    *checksum ^= x;
    return (double)PASSES * g_per * threads / (now_sec() - t0) / 1e9;
}

static void run(const char *label, qos_class_t qos, int threads) {
    uint64_t x = 0;
    double best = 0;
    for (int r = 0; r < REPEATS; r++) {
        double gbs = measure(qos, threads, &x);
        best = gbs > best ? gbs : best;
    }
    printf("| %s | %d | %.1f | %llx |\n", label, threads, best, (unsigned long long)x);
}

int main(void) {
    char brand[128];
    size_t len = sizeof(brand);
    if (sysctlbyname("machdep.cpu.brand_string", brand, &len, NULL, 0) != 0) {
        fprintf(stderr, "sysctl brand failed\n");
        return 1;
    }
    printf("cpu = %s\n", brand);
    print_sysctl("hw.memsize");
    print_sysctl("hw.perflevel0.physicalcpu");
    print_sysctl("hw.perflevel1.physicalcpu");
    print_sysctl("hw.optional.arm.FEAT_SME2");
    print_sysctl("hw.optional.arm.FEAT_I8MM");
    print_sysctl("hw.optional.arm.sme_max_svl_b");
    g_buf = malloc(BUF_BYTES);
    if (!g_buf) {
        fprintf(stderr, "malloc %zu failed\n", BUF_BYTES);
        return 1;
    }
    memset(g_buf, 1, BUF_BYTES);
    uint64_t warm = 0;
    measure(QOS_CLASS_USER_INTERACTIVE, 15, &warm);
    printf("| qos | threads | GB/s | checksum |\n|---|---|---|---|\n");
    static const int ns[] = {1, 2, 3, 4, 5, 6, 8, 10, 12, 15};
    for (size_t k = 0; k < sizeof(ns) / sizeof(ns[0]); k++)
        run("user-interactive", QOS_CLASS_USER_INTERACTIVE, ns[k]);
    for (size_t k = 0; k < 8; k++)
        run("background", QOS_CLASS_BACKGROUND, ns[k]);
    free(g_buf);
    return 0;
}
