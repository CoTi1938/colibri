/* Model-free Metal transfers. Compare the bytes left by two builds and
 * check the source/destination strides against a CPU copy. */
#include "../qwen36_gpu.h"
#include "../vk_chain.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); exit(1); } } while (0)
enum { ROWS = 256, HEADS = 8, D = 128, CAP = ROWS + 17, PREFIX = 5, COUNT = HEADS * CAP * D };
static VkcBuf *src, *dst;
static VkcRegion regions[ROWS * HEADS];
static unsigned char expected[COUNT * sizeof(float)];

static uint64_t ns(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW); }

static void finish(FILE *snapshot, const char *label, int n, uint64_t start) {
    uint64_t recorded = ns();
    CHECK(q36_gpu_sync());
    uint64_t done = ns();
    if (snapshot) {
        CHECK(memcmp(expected, vkc_ptr(dst), sizeof expected) == 0);
        CHECK(fwrite(vkc_ptr(dst), 1, sizeof expected, snapshot) == sizeof expected);
    } else {
        printf("%s%d %.1f %.1f\n", label, n, (double)(recorded - start), (double)(done - start));
    }
}

static void copy_case(FILE *f, int rows, int fp16) {
    const float *x = vkc_ptr(src);
    if (f) {
        memset(vkc_ptr(dst), 0x7d, sizeof expected);
        memset(expected, 0x7d, sizeof expected);
        for (int i = 0; i < rows * HEADS; ++i) {
            VkcRegion r = regions[i];
            if (fp16) {
                for (int j = 0; j < D; ++j) {
                    _Float16 h = (_Float16)x[r.src + j];
                    memcpy(expected + 2 * (r.dst + j), &h, sizeof h);
                }
            } else memcpy(expected + 4 * r.dst, x + r.src, D * sizeof(float));
        }
    }
    uint64_t start = ns();
    CHECK(fp16 ? vkc_copy_regions_h(dst, src, regions, rows * HEADS)
               : vkc_copy_regions(dst, src, regions, rows * HEADS));
    finish(f, fp16 ? "kv16-" : "kv32-", rows, start);
}

static void upload_case(FILE *f, int writes, int bytes) {
    const unsigned char *x = vkc_ptr(src);
    if (f) {
        memset(vkc_ptr(dst), 0x5c, sizeof expected);
        memset(expected, 0x5c, sizeof expected);
        for (int i = 0; i < writes; ++i)
            memcpy(expected + 4 * PREFIX + i * bytes, x + (writes - i - 1) * bytes, bytes);
    }
    uint64_t start = ns();
    for (int i = 0; i < writes; ++i)
        CHECK(vkc_write(dst, PREFIX + i * bytes / 4, x + (writes - i - 1) * bytes, bytes));
    finish(f, writes == 1 ? "single-" : "burst-", bytes, start);
}

static void sample(FILE *f) {
    for (int fp16 = 0; fp16 < 2; ++fp16) {
        copy_case(f, 1, fp16);
        copy_case(f, 8, fp16);
        copy_case(f, 64, fp16);
        copy_case(f, ROWS, fp16);
    }
    upload_case(f, 1, 8192);
    upload_case(f, 64, 128);
    upload_case(f, 64, 4096);
    upload_case(f, 1, 262144);
}

int main(int argc, char **argv) {
    CHECK(argc == 2 && q36_gpu_completes(5) && vkc_init());
    fprintf(stderr, "Metal device: %s\n", q36_gpu_device_name());
    src = vkc_buf(sizeof expected, VKC_UP);
    dst = vkc_buf(sizeof expected, VKC_DEV);
    CHECK(src && dst);
    float *x = vkc_ptr(src);
    for (int i = 0; i < COUNT; ++i) x[i] = ((int)((uint32_t)i * 1664525u % 65521u) - 32000) / 257.f;
    for (int s = 0; s < ROWS; ++s) for (int h = 0; h < HEADS; ++h) {
        size_t i = (size_t)s * HEADS + h;
        regions[i] = (VkcRegion){((size_t)h * CAP + PREFIX + s) * D, i * D, D};
    }
    FILE *f = fopen(argv[1], "wb");
    CHECK(f);
    sample(f);
    CHECK(!fclose(f));
    while (getchar() != EOF) {
        sample(NULL);
        puts("ok");
        fflush(stdout);
    }
    vkc_free(src);
    vkc_free(dst);
    q36_gpu_cleanup();
    return 0;
}
