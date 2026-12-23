/* Compare the chain's row formats through the engine API. Called by
 * tools/bench_metal_runtime.py --rows or --gguf. Both builds write the actual output
 * bytes for every shape so the driver can reject any changed result. */
#include "../qwen36_gpu.h"
#include "../vk_chain.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); exit(1); } } while (0)
enum { XO = 3, YO = 5, GUARD = 16 };
static uint32_t state = 1938;
static uint32_t next_u32(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}
static float value(void) { return ((int)(next_u32() % 2001) - 1000) * 0.00071f; }

typedef struct {
    int fmt, S, I, O;
    ColiVkTensor *weight;
    VkcBuf *x, *y;
} Case;

static Case prepare(int fmt, int S, int I, int O) {
    int gs = fmt == 4 ? 64 : fmt == 7 ? 32 : fmt == 12 || fmt == 13 ? 128 : 0;
    size_t bytes = coli_vk_tensor_row_bytes(fmt, I) * O, n = (size_t)I * O;
    size_t count = (size_t)O * (gs ? (I + gs - 1) / gs : 1);
    float *sc = malloc(count * sizeof(float));
    uint8_t *w = malloc(bytes);
    CHECK(sc && w);
    for (size_t i = 0; i < count; ++i) sc[i] = (float)(1 + next_u32() % 63) / 4096.f;
    if (fmt == 10 || fmt == 11 || fmt == 14) {
        for (size_t i = 0; i < n; ++i) {
            float v = value();
            if (fmt == 10) ((float *)w)[i] = v;
            else if (fmt == 14) ((_Float16 *)w)[i] = (_Float16)v;
            else {
                uint32_t bits;
                memcpy(&bits, &v, sizeof bits);
                ((uint16_t *)w)[i] = (uint16_t)(bits >> 16);
            }
        }
    } else for (size_t i = 0; i < bytes; ++i) {
        w[i] = (uint8_t)next_u32();
        if (fmt == 12 && (w[i] & 127) == 127) --w[i];  /* avoid E4M3 NaNs */
    }
    if (fmt >= 100) {
        /* Random codes, finite varying d and dmin. Q6_K stores d at the end. */
        size_t block = fmt == 108 ? 34 : fmt == 112 ? 144 : fmt == 113 ? 176 : 210;
        CHECK(bytes && !(bytes % block));
        for (size_t j = 0; j < bytes; j += block) {
            _Float16 d = (_Float16)(value() * 0.015625f);
            memcpy(w + j + (fmt == 114 ? 208 : 0), &d, 2);
            if (fmt == 112 || fmt == 113) {
                _Float16 m = (_Float16)(value() * 0.03125f);
                memcpy(w + j + 2, &m, 2);
            }
        }
    }
    Case c = {.fmt = fmt, .S = S, .I = I, .O = O};
    CHECK(coli_vk_tensor_ensure(&c.weight, w, sc, fmt, I, O, gs));
    free(sc);
    free(w);
    c.x = vkc_buf((XO + (size_t)S * I) * sizeof(float), VKC_DEV);
    c.y = vkc_buf((YO + (size_t)S * O + GUARD) * sizeof(float), VKC_DEV);
    CHECK(c.x && c.y);
    float *x = vkc_ptr(c.x);
    for (int i = 0; i < XO + S * I; ++i) x[i] = value();
    return c;
}

static void release(Case c) {
    vkc_free(c.x);
    vkc_free(c.y);
    coli_vk_tensor_free(c.weight);
}

static void run(Case c, FILE *snapshot) {
    float *y = vkc_ptr(c.y);
    size_t n = (size_t)c.S * c.O;
    for (size_t i = 0; i < YO + n + GUARD; ++i) y[i] = NAN;
    double gpu_ms = 0;
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    CHECK(vkc_matmul(c.weight, c.x, XO, c.y, YO, c.S));
    CHECK(q36_gpu_flush_timed(&gpu_ms) && q36_gpu_sync());
    uint64_t elapsed = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start;
    for (int i = 0; i < YO; ++i) CHECK(isnan(y[i]));
    for (size_t i = 0; i < n; ++i) CHECK(isfinite(y[YO + i]));
    for (int i = 0; i < GUARD; ++i) CHECK(isnan(y[YO + n + i]));
    if (snapshot) CHECK(fwrite(y + YO, sizeof(float), n, snapshot) == n);
    else printf("f%d-s%d %.1f %llu\n", c.fmt, c.S, gpu_ms * 1e6, (unsigned long long)elapsed);
}

int main(int argc, char **argv) {
    CHECK((argc == 2 || argc == 3) && q36_gpu_completes(5) && vkc_init());
    int gguf = argc == 3 && !strcmp(argv[2], "--gguf");
    CHECK(!q36_gpu_is_exact());
    fprintf(stderr, "Metal device: %s\n", q36_gpu_device_name());
    FILE *f = fopen(argv[1], "wb");
    CHECK(f);
    const int blocks[] = {108, 112, 113, 114};
    const int formats[] = {1, 2, 4, 7, 10, 11, 12, 13, 14};
    const int rows[] = {1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31};
    size_t types = gguf ? sizeof blocks / sizeof *blocks : sizeof formats / sizeof *formats;
    for (size_t i = 0; i < types; ++i)
        for (size_t j = 0; j < sizeof rows / sizeof *rows; ++j) {
            Case c = gguf ? prepare(blocks[i], rows[j], 1280, 131) : prepare(formats[i], rows[j], 137, 131);
            run(c, f);
            release(c);
        }
    if (gguf) {
        /* Narrow generic kernels, both row cutovers, partial tiles and exact mode. */
        const int boundary[] = {2, 8, 9, 33};
        for (size_t i = 0; i < types; ++i) {
            for (size_t j = 0; j < sizeof boundary / sizeof *boundary; ++j) {
                Case c = prepare(blocks[i], boundary[j], j == 0 ? 256 : 1024, 67);
                run(c, f);
                q36_gpu_set_exact(1);
                run(c, f);
                q36_gpu_set_exact(0);
                release(c);
            }
        }
    }
    const int native[][2] = {{4,1}, {4,4}, {4,8}, {4,32}, {1,32}, {7,32}, {10,32}, {11,32}, {12,32}};
    const int compressed[][2] = {{108,1}, {108,4}, {108,32}, {112,1}, {112,4}, {112,32},
                                  {113,1}, {113,4}, {113,32}, {114,1}, {114,4}, {114,32}};
    const int (*shapes)[2] = gguf ? compressed : native;
    int N = gguf ? sizeof compressed / sizeof *compressed : sizeof native / sizeof *native;
    Case cases[N];
    for (int i = 0; i < N; ++i) {
        cases[i] = prepare(shapes[i][0], shapes[i][1], gguf ? 2048 : 1024, 512);
        run(cases[i], f);
    }
    CHECK(!fclose(f));
    while (getchar() != EOF) {
        for (int i = 0; i < N; ++i) run(cases[i], NULL);
        puts("ok");
        fflush(stdout);
    }
    for (int i = 0; i < N; ++i) release(cases[i]);
    q36_gpu_cleanup();
    return 0;
}
