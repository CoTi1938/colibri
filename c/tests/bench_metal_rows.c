/* Compare the chain's matrix products and the native and GGUF expert kernels.
 * tools/bench_metal_runtime.py checks the output bytes for every shape.
 * Its --crossover mode compares both decode paths in the same process. */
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

static void block_scales(uint8_t *w, size_t bytes, int fmt) {
    /* Random codes, finite varying d and dmin. Q6_K stores d at the end. */
    if (fmt == 139) {
        CHECK(bytes && !(bytes % 17));
        for (size_t j = 0; j < bytes; j += 17) w[j] = 120 + (w[j] & 7);
        return;
    }
    if (fmt == 140) {
        CHECK(bytes && !(bytes % 36));
        for (size_t j = 0; j < bytes; j += 36)
            for (int k = 0; k < 4; k++) w[j + k] &= 63;
        return;
    }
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
    if (fmt >= 100) block_scales(w, bytes, fmt);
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

/* Small routed-expert batches. Slot 5 leaves interior holes and the
 * nonzero pair offset exercises the same addressing as a later batch. */
#ifdef COLI_BENCH_NVFP4
enum { H = 2304, I = 1152 };
#else
enum { H = 512, I = 256 };
#endif
enum { MAX_ROWS = 128, SCALES = H * I * 3 / 2 };
typedef struct {
    q36_tensor *x, *h, *y, *pairs, *slots[8];
    q36_gq_experts types;
} Experts;

static void expert_case(Experts *e, int left, int right, FILE *snapshot) {
    int rows = left + right;
    CHECK(rows <= MAX_ROWS);
    uint32_t *p = q36_tensor_data(e->pairs);
    float *h = q36_tensor_data(e->h), *y = q36_tensor_data(e->y);
    for (int r = 0; r < rows; ++r) p[1 + r] = (r < left ? 0u : 5u << 28) | (uint32_t)(rows - 1 - r);
    for (int j = 0; j < rows * I + GUARD; ++j) h[j] = NAN;
    for (int j = 0; j < rows * H + GUARD; ++j) y[j] = NAN;
    double gpu_ms = 0;
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    if (e->types.gate) {
        CHECK(q36_expert_gate_up_gq(e->h, e->x, e->pairs, 1, rows, e->slots, rows, H, I, 1, &e->types));
        CHECK(q36_expert_down_gq(e->y, e->h, e->pairs, 1, rows, e->slots, rows, H, I, 1, &e->types));
    } else {
        CHECK(q36_expert_gate_up(e->h, e->x, e->pairs, 1, rows, e->slots, rows, H, I, 1, SCALES));
        CHECK(q36_expert_down(e->y, e->h, e->pairs, 1, rows, e->slots, rows, H, I, 1, SCALES));
    }
    CHECK(q36_gpu_flush_timed(&gpu_ms) && q36_gpu_sync());
    uint64_t elapsed = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start;
    for (int j = 0; j < rows * I; ++j) CHECK(isfinite(h[j]));
    for (int j = 0; j < rows * H; ++j) CHECK(isfinite(y[j]));
    for (int j = 0; j < GUARD; ++j) CHECK(isnan(h[rows * I + j]) && isnan(y[rows * H + j]));
    if (snapshot) {
        CHECK(fwrite(h, sizeof(float), rows * I, snapshot) == (size_t)rows * I);
        CHECK(fwrite(y, sizeof(float), rows * H, snapshot) == (size_t)rows * H);
    } else printf("e%d-%d-%d %.1f %llu\n", e->types.down, left, right, gpu_ms * 1e6, (unsigned long long)elapsed);
}

static void expert_weights(Experts *e, int down) {
    int gate = down == 40 ? 40 : down ? 12 : 0;
    e->types = (q36_gq_experts){.gate = gate, .up = gate, .down = down};
    for (int k = 0; k <= 5; k += 5) {
        uint8_t *w = q36_tensor_data(e->slots[k]);
        size_t bytes = q36_tensor_bytes(e->slots[k]);
        for (size_t i = 0; i < bytes; ++i) w[i] = (uint8_t)next_u32();
        if (down) {
            size_t gu = 2 * I * q36_gq_row_bytes(gate, H), d = H * q36_gq_row_bytes(down, I);
            CHECK(gu + d <= bytes);
            block_scales(w, gu, gate + 100);
            block_scales(w + gu, d, down + 100);
            e->types.sg[k] = 0.75f; e->types.su[k] = 1.25f; e->types.sd[k] = k ? 0.5f : 1.f;
        } else {
            float *sc = (float *)(w + SCALES);
            for (int i = 0; i < 3 * H * I / 64; ++i) sc[i] = value() * 0.125f;
        }
    }
}

static int expert_bench(FILE *f) {
    Experts e = {0};
    e.x = q36_tensor_new(MAX_ROWS * H * 4);
    e.h = q36_tensor_new((MAX_ROWS * I + GUARD) * 4);
    e.y = q36_tensor_new((MAX_ROWS * H + GUARD) * 4);
    e.pairs = q36_tensor_new((MAX_ROWS + 1) * 4);
    e.slots[0] = q36_tensor_new(3 * H * I);
    e.slots[5] = q36_tensor_new(3 * H * I);
    CHECK(e.x && e.h && e.y && e.pairs && e.slots[0] && e.slots[5]);
    for (int i = 0; i < MAX_ROWS * H; ++i) ((float *)q36_tensor_data(e.x))[i] = value();
#ifdef COLI_BENCH_NVFP4
    const int formats[] = {40};
#else
    const int formats[] = {0, 12, 14, 13};
#endif
    const int cases[][2] = {{1,0},{9,0},{32,0},{33,0},{64,0},{65,0},{96,0},{97,0},{33,9},{9,33},{0,32},{0,33}};
    for (size_t t = 0; t < sizeof formats / sizeof *formats; ++t) {
        expert_weights(&e, formats[t]);
        for (size_t j = 0; j < sizeof cases / sizeof *cases; ++j)
            expert_case(&e, cases[j][0], cases[j][1], f);
    }
    CHECK(!fclose(f));
    while (getchar() != EOF) {
        expert_case(&e, 1, 0, NULL);
        expert_case(&e, 16, 0, NULL);
        expert_case(&e, 40, 0, NULL);
        expert_case(&e, 65, 0, NULL);
        expert_case(&e, 9, 33, NULL);
        puts("ok");
        fflush(stdout);
    }
    q36_tensor_free(e.x); q36_tensor_free(e.h); q36_tensor_free(e.y); q36_tensor_free(e.pairs);
    q36_tensor_free(e.slots[0]); q36_tensor_free(e.slots[5]);
    q36_gpu_cleanup();
    return 0;
}

/* A single layer at Qwen3.6-35B-A3B's widths. All eight slots together
 * stay under 16 MiB. Test three down formats, then time Q5_K with Q4_K gate/up. */
enum { DH = 2048, DI = 512, DK = 8 };
#ifdef Q36_BENCH_EXPERT_VECTORS
int q36_bench_use_vec = 1;
#endif
static void decode_case(Experts *e, int k, FILE *snapshot) {
    uint32_t *p = q36_tensor_data(e->pairs);
    float *h = q36_tensor_data(e->h), *y = q36_tensor_data(e->y);
    for (int j = 0; j < k; ++j) p[j] = ((uint32_t)(7 - j) << 28) | ((j + 1) % k);
    for (int j = 0; j < k * DI; ++j) h[j] = NAN;
    for (int j = 0; j < k * DH; ++j) y[j] = NAN;
    double gpu_ms = 0;
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    CHECK(q36_expert_gate_up_gq(e->h, e->x, e->pairs, 0, k, e->slots, 1, DH, DI, k, &e->types));
    CHECK(q36_expert_down_gq(e->y, e->h, e->pairs, 0, k, e->slots, 1, DH, DI, k, &e->types));
    CHECK(q36_gpu_flush_timed(&gpu_ms) && q36_gpu_sync());
    uint64_t elapsed = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start;
    for (int j = 0; j < k * DI; ++j) CHECK(isfinite(h[j]));
    for (int j = 0; j < k * DH; ++j) CHECK(isfinite(y[j]));
    if (snapshot) {
        CHECK(fwrite(h, sizeof(float), k * DI, snapshot) == (size_t)k * DI);
        CHECK(fwrite(y, sizeof(float), k * DH, snapshot) == (size_t)k * DH);
    } else printf("top%d %.1f %llu\n", k, gpu_ms * 1e6, (unsigned long long)elapsed);
}

static int decode_bench(FILE *f) {
    Experts e = {0};
    e.x = q36_tensor_new(DH * 4);
    e.h = q36_tensor_new(DK * DI * 4);
    e.y = q36_tensor_new(DK * DH * 4);
    e.pairs = q36_tensor_new(DK * 4);
    CHECK(e.x && e.h && e.y && e.pairs);
    for (int i = 0; i < DH; ++i) ((float *)q36_tensor_data(e.x))[i] = value();
    size_t gu = 2 * DI * q36_gq_row_bytes(12, DH), cap = gu + DH * q36_gq_row_bytes(14, DI);
    e.types.gate = e.types.up = 12;
    for (int j = 0; j < DK; ++j) {
        e.slots[j] = q36_tensor_new(cap);
        CHECK(e.slots[j]);
        uint8_t *w = q36_tensor_data(e.slots[j]);
        for (size_t i = 0; i < cap; ++i) w[i] = (uint8_t)next_u32();
        block_scales(w, gu, 112);
        e.types.sg[j] = 0.75f; e.types.su[j] = 1.25f; e.types.sd[j] = 0.5f + j * 0.0625f;
    }
    const int types[] = {12, 14, 13};
    for (int i = 0; i < 3; ++i) {
        e.types.down = types[i];
        for (int j = 0; j < DK; ++j)
            block_scales((uint8_t *)q36_tensor_data(e.slots[j]) + gu, DH * q36_gq_row_bytes(types[i], DI), 100 + types[i]);
        for (int k = 1; k <= DK; k *= 2) {
#ifdef Q36_BENCH_EXPERT_VECTORS
            /* Verify both projections before collecting adjacent timings. */
            float reference[DK * (DH + DI)];
            q36_bench_use_vec = 0;
            decode_case(&e, k, f);
            memcpy(reference, q36_tensor_data(e.h), k * DI * sizeof(float));
            memcpy(reference + k * DI, q36_tensor_data(e.y), k * DH * sizeof(float));
            q36_bench_use_vec = 1;
#endif
            decode_case(&e, k, f);
#ifdef Q36_BENCH_EXPERT_VECTORS
            CHECK(!memcmp(reference, q36_tensor_data(e.h), k * DI * sizeof(float)));
            CHECK(!memcmp(reference + k * DI, q36_tensor_data(e.y), k * DH * sizeof(float)));
#endif
        }
    }
    CHECK(!fclose(f));
#ifdef Q36_BENCH_EXPERT_VECTORS
    fprintf(stderr, "All decode projections match bit for bit.\n");
#endif
    int cmd;
    while ((cmd = getchar()) != EOF) {
#ifdef Q36_BENCH_EXPERT_VECTORS
        CHECK(cmd >= 'A' && cmd <= 'H');
        q36_bench_use_vec = (cmd - 'A') & 1;
        decode_case(&e, 1 << ((cmd - 'A') / 2), NULL);
#else
        for (int k = 1; k <= DK; k *= 2) decode_case(&e, k, NULL);
#endif
        puts("ok");
        fflush(stdout);
    }
    for (int j = 0; j < DK; ++j) q36_tensor_free(e.slots[j]);
    q36_tensor_free(e.x); q36_tensor_free(e.h); q36_tensor_free(e.y); q36_tensor_free(e.pairs);
    q36_gpu_cleanup();
    return 0;
}

int main(int argc, char **argv) {
    CHECK((argc == 2 || argc == 3) && q36_gpu_completes(5) && vkc_init());
    int gguf = argc == 3 && !strcmp(argv[2], "--gguf");
    CHECK(!q36_gpu_is_exact());
    fprintf(stderr, "Metal device: %s\n", q36_gpu_device_name());
    FILE *f = fopen(argv[1], "wb");
    CHECK(f);
    if (argc == 3 && !strcmp(argv[2], "--decode")) return decode_bench(f);
    if (argc == 3 && !strcmp(argv[2], "--experts")) return expert_bench(f);
    const int blocks[] = {108, 112, 113, 114, 139, 140};
    const int formats[] = {1, 2, 4, 7, 10, 11, 12, 13, 14};
    const int rows[] = {1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31};
    size_t types = gguf ? sizeof blocks / sizeof *blocks : sizeof formats / sizeof *formats;
    for (size_t i = 0; i < types; ++i)
        for (size_t j = 0; j < sizeof rows / sizeof *rows; ++j) {
            Case c = gguf ? prepare(blocks[i], rows[j], 1280, 131) : prepare(formats[i], rows[j], 137, 131);
            run(c, f);
            release(c);
        }
    if (!gguf) {
        /* Four-channel tiles with short, partial and odd-length input rows.
         * Output 132 leaves only one SIMD group active in the final group. */
        const int floats[] = {10, 11, 14};
        for (size_t i = 0; i < sizeof floats / sizeof *floats; i++)
            for (size_t j = 0; j < sizeof rows / sizeof *rows; j++) {
                Case c = prepare(floats[i], rows[j], 137, 132);
                run(c, f);
                release(c);
            }
    }
    if (gguf) {
        /* Narrow generic kernels, both row cutovers, partial tiles and exact mode. */
        const int boundary[] = {2, 8, 9, 33};
        for (size_t i = 0; i < types; ++i) {
            const int widths[] = {512, 768, 1024, 1792, 2048, 2560, 2816, 4096, 7168};
            for (size_t j = 0; j < sizeof widths / sizeof *widths; ++j) {
                Case c = prepare(blocks[i], 1, widths[j], 131);
                run(c, f);
                release(c);
            }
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
    const int native[][2] = {{4,1}, {4,4}, {4,8}, {4,32}, {1,32}, {7,32}, {10,32}, {11,32}, {12,32},
                              {10,1}, {10,4}, {11,1}, {11,4}, {14,1}, {14,4}, {14,32}};
    const int compressed[][2] = {{108,1}, {108,4}, {108,32}, {112,1}, {112,4}, {112,32},
                                  {113,1}, {113,4}, {113,32}, {114,1}, {114,4}, {114,32},
                                  {139,1}, {139,4}, {139,32}, {140,1}, {140,4}, {140,32}};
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
