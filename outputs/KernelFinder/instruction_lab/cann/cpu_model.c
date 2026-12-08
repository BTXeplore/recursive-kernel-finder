/* RKF CPU materialization experiment for one Add, residual RMS and a single quantizer.
   Pure finite binary16 profile with binary32 reductions. Both plans export q, x, y and scale. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef _Float16 half;
enum { ROWS = 256, WIDTH = 512, ELEMENTS = ROWS * WIDTH, REPS = 15 };

struct inputs {
    half a[ELEMENTS], b[ELEMENTS], residual[ELEMENTS], gamma[WIDTH], smooth[WIDTH];
};
struct outputs {
    int8_t q[ELEMENTS];
    half x[ELEMENTS], y[ELEMENTS];
    float scale[ROWS];
};
static struct inputs in;
static struct outputs staged_out, grouped_out;
static half sums[ELEMENTS];
static float accum[ELEMENTS], row_scratch[WIDTH];

static void normalize(const float *x, half *y) {
    float ss = 0.0f;
    for (int j = 0; j < WIDTH; ++j) ss += x[j] * x[j];
    const float inverse = 1.0f / sqrtf(ss / WIDTH + 1e-6f);
    for (int j = 0; j < WIDTH; ++j) y[j] = (half)((x[j] * inverse) * (float)in.gamma[j]);
}
static void quantize(const half *y, int8_t *q, float *scale) {
    float max_abs = 0.0f;
    for (int j = 0; j < WIDTH; ++j)
        max_abs = fmaxf(max_abs, fabsf((float)y[j] * (float)in.smooth[j]));
    *scale = max_abs / 127.0f;
    const float divisor = max_abs == 0.0f ? 1.0f : *scale;
    for (int j = 0; j < WIDTH; ++j)
        q[j] = (int8_t)nearbyintf(((float)y[j] * (float)in.smooth[j]) / divisor);
}
static void staged(void) {
    for (int i = 0; i < ELEMENTS; ++i) sums[i] = (half)((float)in.a[i] + (float)in.b[i]);
    for (int i = 0; i < ELEMENTS; ++i) {
        accum[i] = (float)sums[i] + (float)in.residual[i];
        staged_out.x[i] = (half)accum[i];
    }
    for (int r = 0; r < ROWS; ++r)
        normalize(&accum[r * WIDTH], &staged_out.y[r * WIDTH]);
    for (int r = 0; r < ROWS; ++r)
        quantize(&staged_out.y[r * WIDTH], &staged_out.q[r * WIDTH], &staged_out.scale[r]);
}
static void grouped(void) {
    for (int r = 0; r < ROWS; ++r) {
        const int begin = r * WIDTH;
        for (int j = 0; j < WIDTH; ++j) {
            const int i = begin + j;
            const half first = (half)((float)in.a[i] + (float)in.b[i]);
            row_scratch[j] = (float)first + (float)in.residual[i];
            grouped_out.x[i] = (half)row_scratch[j];
        }
        normalize(row_scratch, &grouped_out.y[begin]);
        quantize(&grouped_out.y[begin], &grouped_out.q[begin], &grouped_out.scale[r]);
    }
}
static uint64_t timed(void (*run)(void)) {
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    run();
    clock_gettime(CLOCK_MONOTONIC, &b);
    return (uint64_t)((b.tv_sec - a.tv_sec) * INT64_C(1000000000) + b.tv_nsec - a.tv_nsec);
}
static void emit(const char *name, const uint64_t *samples) {
    printf("\"%s\":[", name);
    for (int i = 0; i < REPS; ++i) printf("%s%llu", i ? "," : "", (unsigned long long)samples[i]);
    printf("]");
}
int main(void) {
    for (int i = 0; i < ELEMENTS; ++i) {
        in.a[i] = (half)(((i * 37 % 263) - 131) / 32.0f);
        in.b[i] = (half)(((i * 67 % 239) - 119) / 64.0f);
        in.residual[i] = (half)(((i % 97) - 48) / 128.0f);
    }
    for (int j = 0; j < WIDTH; ++j) {
        in.gamma[j] = (half)(0.5f + (j % 7) / 16.0f);
        in.smooth[j] = (half)(0.25f + (j % 11) / 8.0f);
    }
    uint64_t s[REPS], g[REPS];
    for (int k = -3; k < REPS; ++k) {
        uint64_t ts, tg;
        if (k % 2) { ts = timed(staged); tg = timed(grouped); }
        else { tg = timed(grouped); ts = timed(staged); }
        if (memcmp(&staged_out, &grouped_out, sizeof(staged_out)) != 0) return 2;
        if (k >= 0) { s[k] = ts; g[k] = tg; }
    }
    printf("{\"rows\":%d,\"width\":%d,\"warmup_pairs\":3,\"byte_equal\":true,", ROWS, WIDTH);
    emit("staged_ns", s);
    printf(",");
    emit("grouped_ns", g);
    printf("}\n");
    return 0;
}
