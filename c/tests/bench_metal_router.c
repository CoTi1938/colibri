/* Plain top-k. Check both versions against an independent CPU search, then
 * time a batch of dispatches to amortize a command buffer's fixed cost. */
#include "../qwen36_gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d failed: %s\n", __LINE__, #x); exit(1); } } while (0)
enum { ROWS = 2048, EXPERTS = 256, K = 8 };
static q36_tensor *prob, *ids, *weights;

static void check(FILE *f, int rows, int experts, int k) {
    float *p = q36_tensor_data(prob), *w = q36_tensor_data(weights);
    int *out = q36_tensor_data(ids);
    for (int r = 0; r < rows; r++) {
        float v[EXPERTS], best[K], sum = 0;
        memcpy(v, p + r * experts, experts * sizeof(float));
        for (int i = 0; i < k; i++) {
            int id = -1;
            best[i] = -1e30f;
            for (int e = 0; e < experts; e++)
                if (v[e] > best[i]) { id = e; best[i] = v[e]; }
            CHECK(out[r * k + i] == id);
            if (id >= 0) v[id] = -1e30f;
            sum += best[i];
        }
        for (int i = 0; i < k; i++) {
            float expected = sum > 0 ? best[i] / sum : best[i];
            float actual = w[r * k + i];
            CHECK(fabsf(actual - expected) <= 1e-6f);
            if (expected == 0) CHECK(signbit(actual) == signbit(expected));
        }
    }
    size_t n = (size_t)rows * k;
    CHECK(fwrite(out, sizeof(int), n, f) == n);
    CHECK(fwrite(w, sizeof(float), n, f) == n);
}

static void run(FILE *f, int rows, int experts, int k) {
    float *p = q36_tensor_data(prob);
    uint32_t seed = 1938;
    for (int r = 0; r < rows; r++) for (int e = 0; e < experts; e++) {
        seed = 1664525u * seed + 1013904223u;
        float v = (float)(seed >> 16) / 65536.f;
        if (f) switch (r) {
            case 0: v = 1.f; break;
            case 1: v = e % 3 ? NAN : -1e30f; break;
            case 2: v = e < k / 2 ? v : -2e30f; break;
            case 3: v = e % 2 ? 0.f : -0.f; break;
            case 4: v = e % 32 == 1 ? 2.f : v; break;
            case 5: v = e % 7 ? NAN : (float)(e % 5); break;
            case 6: v = e == experts - 1 ? 1.f : -0.f; break;
        }
        p[r * experts + e] = v;
    }
    int repeats = f ? 1 : rows <= 8 ? 64 : rows <= 128 ? 16 : 4;
    double ms = 0;
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    for (int i = 0; i < repeats; i++)
        CHECK(q36_router_select(ids, weights, prob, rows, experts, k, 1, 1));
    CHECK(q36_gpu_flush_timed(&ms) && q36_gpu_sync());
    uint64_t ns = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start;
    if (f) check(f, rows, experts, k);
    else printf("r%d-e%d %.1f %.1f\n", rows, experts, ms * 1e6 / repeats, (double)ns / repeats);
}

static const int batch[] = {1, 8, 9, 32, 128, 512, 1024, 2048};
enum { BATCHES = sizeof batch / sizeof *batch, CASES = 5 * BATCHES };
int q36_bench_serial_router;

static void sample(FILE *f, int index) {
    CHECK(index >= 0 && index < CASES);
    int experts = 16 << (index / BATCHES);
    run(f, batch[index % BATCHES], experts, experts == 16 ? 4 : 8);
}

int main(int argc, char **argv) {
    CHECK(argc == 2 && q36_gpu_completes(5) && q36_gpu_init());
    fprintf(stderr, "Metal device: %s\n", q36_gpu_device_name());
    prob = q36_tensor_new(ROWS * EXPERTS * sizeof(float));
    ids = q36_tensor_new(ROWS * K * sizeof(int));
    weights = q36_tensor_new(ROWS * K * sizeof(float));
    CHECK(prob && ids && weights);
    FILE *f = fopen(argv[1], "wb");
    CHECK(f);
    int sizes[] = {1, 7, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256};
    for (size_t j = 0; j < sizeof sizes / sizeof *sizes; j++)
        for (int k = 1; k <= K && k <= sizes[j]; k++) {
            run(f, 8, sizes[j], k);
            run(f, 13, sizes[j], k);
        }
    for (int i = 0; i < CASES; i++) sample(f, i);
    CHECK(!fclose(f));
    puts("ok");
    fflush(stdout);
    int index, optimized;
    while (scanf("%d %d", &index, &optimized) == 2) {
        q36_bench_serial_router = !optimized;
        sample(NULL, index);
        puts("ok");
        fflush(stdout);
    }
    q36_tensor_free(prob);
    q36_tensor_free(ids);
    q36_tensor_free(weights);
    q36_gpu_cleanup();
    return 0;
}
