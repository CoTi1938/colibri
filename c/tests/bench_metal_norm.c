/* Shared chain RMS/L2 normalization. Time multiple dispatches in one command
 * buffer. The snapshot includes all guards, offsets and in-place results. */
#include "../qwen36_gpu.h"
#include "../vk_chain.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d failed: %s\n", __LINE__, #x); exit(1); } } while (0)
enum { MAX_D = 8192, MAX_N = 128, PAD = 5, CAP = MAX_N * (MAX_D + PAD) + PAD };
static VkcBuf *x, *y, *w;
int vkm_bench_original_norm;

static void run(FILE *f, int n, int d, int flags, int inplace) {
    VkcBuf *out = inplace ? x : y;
    int stride = d + PAD, count = n * stride + PAD;
    CHECK(count <= CAP);
    VkcNorm p = {n, d, 4, PAD, 4 * stride, stride, PAD, 4 * stride, stride, 1, 2, flags, 1e-6f, 0.875f};
    float *src = vkc_ptr(x), *dst = vkc_ptr(out);
    if (f) {
        for (int i = 0; i < count; i++) {
            dst[i] = -2.f;
            src[i] = ((int)((uint32_t)i * 1664525u % 1009) - 504) * 0.001187f;
        }
    }
    int repeats = f ? 1 : n == 1 ? 128 : 32;
    double ms = 0;
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    for (int j = 0; j < repeats; j++)
        CHECK(vkc_norm(x, (flags & VKC_NORM_NOW) ? NULL : w, out, &p));
    CHECK(q36_gpu_flush_timed(&ms) && q36_gpu_sync());
    uint64_t ns = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start;
    if (f) {
        for (int i = 0; i < count; i++) CHECK(isfinite(dst[i]));
        CHECK(fwrite(dst, sizeof(float), count, f) == (size_t)count);
    } else printf("n%d-d%d %.1f %.1f\n", n, d, ms * 1e6 / repeats, (double)ns / repeats);
}

int main(int argc, char **argv) {
    CHECK(argc == 2 && q36_gpu_completes(5) && vkc_init());
    fprintf(stderr, "Metal device: %s\n", q36_gpu_device_name());
    x = vkc_buf(CAP * sizeof(float), VKC_UP);
    y = vkc_buf(CAP * sizeof(float), VKC_DEV);
    w = vkc_buf((2 * MAX_D + 1) * sizeof(float), VKC_UP);
    CHECK(x && y && w);
    float *weights = vkc_ptr(w);
    for (int i = 0; i < 2 * MAX_D + 1; i++) weights[i] = (float)((i % 47) - 23) * 0.03723f;
    FILE *f = fopen(argv[1], "wb");
    CHECK(f);
    const int sizes[] = {1, 7, 31, 32, 33, 64, 87, 128, 191, 255, 256, 257, 512, 513, 769, 1024, 1025, 2048,
                         2049, 3072, 3073, 4096, 4097, 5120, 5121, 6144, 6145, 7168, 7169, 8192};
    const int modes[] = {0, VKC_NORM_ADD1, VKC_NORM_NOW, VKC_NORM_L2 | VKC_NORM_NOW, VKC_NORM_PRESCALE};
    for (size_t i = 0; i < sizeof sizes / sizeof *sizes; i++)
        for (size_t j = 0; j < sizeof modes / sizeof *modes; j++)
            for (int ip = 0; ip < 2; ip++) {
                run(f, 1, sizes[i], modes[j], ip);
                run(f, 11, sizes[i], modes[j], ip);
            }
    CHECK(!fclose(f));
    for (int i = 0; i < CAP; i++) ((float *)vkc_ptr(x))[i] = (float)((i % 109) - 54) * 0.01611f;
    const int dims[] = {32, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 4608, 5120, 6144, 7168, 8192};
    const int segments[] = {1, 8, 32, 128};
    int index, optimized;
    puts("ok");
    fflush(stdout);
    while (scanf("%d %d", &index, &optimized) == 2) {
        enum { ND = sizeof dims / sizeof *dims };
        CHECK(index >= 0 && index < (int)(ND * sizeof segments / sizeof *segments));
        vkm_bench_original_norm = !optimized;
        run(NULL, segments[index / ND], dims[index % ND], VKC_NORM_ADD1, 0);
        puts("ok");
        fflush(stdout);
    }
    vkc_free(x); vkc_free(y); vkc_free(w);
    q36_gpu_cleanup();
    return 0;
}
