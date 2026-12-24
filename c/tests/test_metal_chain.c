/* tests/test_metal_chain.c -- the Vulkan chain's ops on Metal (vk_metal.c, metal/chain.metal) against the CPU
 * references of tests/test_vk_chain.c: its cases for the ops vk_metal.c runs (element-wise, norms, RoPE, attention
 * with its windows, rings, sinks and float16 caches, Gated DeltaNet, QSA, PLE, region copies, Inkling's and
 * Inkling-2's), through the calls an engine makes, plus the transfers, the products on a GGUF's blocks and the
 * routed-expert tier's expert batch (vk_metal_tier.c).
 * make -C c metal-chain-check METAL=1. */
#define main vk_chain_main
#include "test_vk_chain.c"
#undef main
#include "../ggml_view.h"
#include "../vk_gguf.h"
#include "../vk_metal_read.h"
#include "../vk_metal_int.h"
#include "../mac_expert_io.h"
#include "../qwen36_gpu.h"   /* q36_gpu_completes: a device that never finishes its work */

#include <fenv.h>

/* Rebuild each nibble independently, including the first 16 blocks
 * whose packed output overlaps their own input in an in-place pass. */
static void mc_mxfp4_layout(void) {
    enum { N = 257 };
    uint8_t raw[17 * N + 2], copy[sizeof raw], expect[16 * N] = {0};
    uint8_t codes[16 * N], scales[N], expected_scales[N];
    for (unsigned j = 0; j < sizeof raw; j++) raw[j] = (uint8_t)(j * 179u);
    for (int i = 0; i < N; i++) {
        const uint8_t *block = raw + 1 + 17 * i;
        expected_scales[i] = block[0];
        for (int k = 0; k < 32; k++) {
            unsigned nibble = (block[1 + k % 16] >> (4 * (k / 16))) & 15u;
            expect[16 * i + k / 2] |= (uint8_t)(nibble << (4 * (k % 2)));
        }
    }
    memcpy(copy, raw, sizeof raw);
    coli_mxfp4_unblock(scales, codes, raw + 1, N);
    CHECK(!memcmp(scales, expected_scales, N) && !memcmp(codes, expect, sizeof codes) &&
          !memcmp(copy, raw, sizeof raw), "MXFP4 out of place");
    memset(scales, 0, N);
    coli_mxfp4_unblock(scales, copy + 1, copy + 1, N);
    CHECK(!memcmp(scales, expected_scales, N) && !memcmp(copy + 1, expect, sizeof codes) &&
          copy[0] == raw[0] && !memcmp(copy + 1 + sizeof codes, raw + 1 + sizeof codes, N + 1),
          "MXFP4 in place");
    for (int n = 1; n <= N; n++) {
        memcpy(copy, raw, sizeof raw);
        coli_mxfp4_slab(copy + 1, scales, n);
        CHECK(!memcmp(copy + 1, expected_scales, n) && !memcmp(copy + 1 + n, expect, 16 * n) &&
              copy[0] == raw[0] && !memcmp(copy + 1 + 17 * n, raw + 1 + 17 * n, 17 * (N - n) + 1),
              "MXFP4 expert record with %d blocks", n);
    }
}

/* Compare the codes, scales and per-half sums consumed by the cold CPU
 * experts, plus the actual int8 representation sent to a Metal tier. */
static void mc_i8_blocks(void) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    enum { I = 2560 };
    int8_t a[I], b[I];
    float da[I / 32], db[I / 32], x[I];
    int32_t sa[I / 16], sb[I / 16];
    const unsigned saved = rng;
    const int modes[] = { FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO };
    const int original = fegetround();
    for (unsigned m = 0; m < sizeof modes / sizeof *modes; m++) {
        CHECK(!fesetround(modes[m]), "set rounding mode %d", modes[m]);
        for (int i = 0; i < I; i++)
            x[i] = i < 32 ? 0.f : i < 64 ? (i == 32 ? 127.f : i - 48.5f) : frnd() * (1 + i % 17);
        gq_quant_act_ref(x, I, a, da, sa);
        gq_quant_act(x, I, b, db, sb);
        CHECK(!memcmp(a, b, sizeof a) && !memcmp(da, db, sizeof da) && !memcmp(sa, sb, sizeof sa),
              "int8 activations with rounding mode %d", modes[m]);
    }
    CHECK(!fesetround(original), "restore rounding mode %d", original);
    const int types[] = {GQ_Q2_0, GQ_IQ2_S, GQ_IQ2_XXS, GQ_IQ4_NL, GQ_Q5_0};
    uint8_t bytes[I];
    for (unsigned i = 0; i < sizeof types / sizeof *types; i++) {
        const int t = types[i], by = GQ_TYPES[t].bytes;
        const int64_t n = gq_row_bytes(t, I);
        for (int j = 0; j < n; j++) bytes[j] = (uint8_t)rnd();
        for (int j = 1; j < n; j += by) bytes[j] &= 0xfb;  /* finite half scales */
        CHECK(!gq_dequant_row(t, bytes, x, I), "decoding type %d", t);
        gq_quant_act_ref(x, I, a, da, sa);
        for (int j = 0; j < I / 32; j++) da[j] *= 0.125f;
        gq_rows_i8(t, bytes, 1, I, 0.125f, b, db);
        CHECK(!memcmp(a, b, sizeof a) && !memcmp(da, db, sizeof da), "int8 Metal weights, type %d", t);
    }
    rng = saved;
#endif
}

#ifdef COLI_MAC_EXPERT_READS
typedef struct { int width, ready[COLI_IO_WINDOW][COLI_IO_PARTS]; } McReads;
static void mc_read_into_slot(void *ctx, int job, int part) {
    McReads *r = ctx;
    r->ready[job % r->width][part] = job + 1;
}
static void mc_expert_reads(void) {
    ColiExpertBuffers work = {.width = 2};
    uint8_t bytes[3];
    CHECK(!coli_buffer_take(&work) && !coli_buffer_park(&work, NULL), "empty work buffers");
    CHECK(coli_buffer_park(&work, bytes) && coli_buffer_park(&work, bytes + 1) &&
          !coli_buffer_park(&work, bytes + 2), "bounded work buffers");
    CHECK(coli_buffer_take(&work) == bytes + 1 && coli_buffer_take(&work) == bytes &&
          !coli_buffer_take(&work), "each work buffer returned once");
    if (omp_get_max_threads() < 2) return;
    const int widths[] = {1, 4, COLI_IO_WINDOW};
    for (unsigned w = 0; w < sizeof widths / sizeof *widths; w++) for (int parts = 1; parts <= 3; parts += 2) {
        ColiExpertReads queue;
        McReads ctx = {.width = widths[w]};
        const int n = 3 * COLI_IO_WINDOW + 1;
        int ok = coli_reads_start(&queue, &ctx, mc_read_into_slot, n, ctx.width, parts);
        CHECK(ok, "starting %d reads", n);
        if (!ok) continue;
        for (int i = 0; i < n; i++) {
            coli_read_wait(&queue);
            for (int k = 0; k < parts; k++)
                CHECK(ctx.ready[i % ctx.width][k] == i + 1, "read %d part %d width %d", i, k, ctx.width);
            coli_read_advance(&queue);
        }
        CHECK(queue.current == n, "draining the expert reads");
    }
}
#endif

/* A read into the last bytes of a slot must give exactly the same weights
 * as a separate read and conversion. Include the last, overlapping block. */
static void mc_file_ranges(void) {
    enum { I = 512, O = 3, N = O * I };
    const unsigned saved = rng;
    FILE *f = tmpfile();
    CHECK(f != NULL, "temporary file for streaming");
    if (!f) return;
    const int types[] = {GQ_Q2_0, GQ_IQ2_S, GQ_IQ2_XXS, GQ_IQ4_NL};
    uint8_t src[N], slot[N + 2];
    fputc(0, f);
    for (unsigned i = 0; i < sizeof types / sizeof *types; i++) {
        const int t = types[i], bl = GQ_TYPES[t].bytes;
        const size_t rb = (size_t)gq_row_bytes(t, I), len = O * rb;
        for (size_t j = 0; j < len; j++) src[j] = (uint8_t)rnd();
        for (size_t j = 1; j < len; j += bl) src[j] &= 0xfb;
        VktFileRange file = {fileno(f), t, (uint64_t)ftell(f), len};
        CHECK(fwrite(src, 1, len, f) == len && !fflush(f), "writing test block %d", t);
        CHECK(vkt_file_stride(&file, 100 + t, 0, I, O) == rb, "GGUF range %d", t);
        VktFileRead job = {file, slot + 1, NULL, len};
        memset(slot, 0xa5, sizeof slot);
        CHECK(vkt_file_read(&job) && !memcmp(slot + 1, src, len) &&
              slot[0] == 0xa5 && slot[len+1] == 0xa5, "unaligned GGUF read %d", t);
#if defined(__aarch64__) && defined(__ARM_NEON)
        int8_t ref[N];
        float want[N/32], scales[N/32];
        gq_rows_i8(t, src, O, I, 1.f, ref, want);
        CHECK(vkt_file_stride(&file, 13, 32, I, O) == I, "expanded stride %d", t);
        job.bytes = N;
        job.scales = scales;
        CHECK(vkt_file_read(&job) && !memcmp(slot + 1, ref, N) && !memcmp(scales, want, sizeof want) &&
              slot[0] == 0xa5 && slot[N+1] == 0xa5, "in-place conversion %d", t);
#endif
        job.src.offset++;
        CHECK(!vkt_file_read(&job), "short read %d", t);
        file.bytes--;
        CHECK(!vkt_file_stride(&file, 100 + t, 0, I, O), "partial block %d", t);
        file.bytes++;
        file.offset = INT64_MAX;
        CHECK(!vkt_file_stride(&file, 100 + t, 0, I, O), "offset overflow %d", t);
    }
    fclose(f);
    rng = saved;
}

static void mc_neon32_rows(void) {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    enum { I = 2560, R = 8, STRIDE = 3 };
    const unsigned saved = rng;
    const int types[] = {GQ_Q2_0, GQ_IQ2_S, GQ_IQ2_XXS, GQ_IQ4_NL};
    float *inputs = fvec(I * R, 1.f);
    gq_act a = {0};
    int ok = gq_act_set(&a, inputs, R, I) == 0;
    CHECK(ok, "allocating test activations");
    for (unsigned k = 0; ok && k < sizeof types / sizeof *types; k++) {
        const int t = types[k], bytes = GQ_TYPES[t].bytes;
        const int64_t n = gq_row_bytes(t, I);
        uint8_t raw[I + 1], *row = raw + 1;
        int8_t w[I];
        float scales[I / 16], mins[I / 16], values[I], got[R * STRIDE];
        for (int j = 0; j < n; j++) row[j] = (uint8_t)rnd();
        for (int j = 1; j < n; j += bytes) row[j] &= 0xfb;
        CHECK(!gq_dequant_row(t, row, values, I) && !gq_unpack_row(t, row, I, w, scales, mins),
              "unpacking type %d", t);
        int j = 0;
        while (j < I && values[j] == scales[j / 16] * (float)w[j]) j++;
        CHECK(j == I, "type %d differs at column %d", t, j);
        for (a.S = 1; a.S <= R; a.S++) {
            gq_row_all(got, STRIDE, &a, row, t, I);
            for (int r = 0; r < a.S; r++) {
                float ref = gq_dot_i8(w, scales, mins, 0, a.q + r*I, a.d + r*(I / 32), a.s + r*(I / 16), I);
                CHECK(!memcmp(&ref, got + r*STRIDE, sizeof ref), "type %d, rows %d, row %d", t, a.S, r);
            }
        }
    }
    gq_act_free(&a);
    free(inputs);
    rng = saved;
#endif
}

/* CPU part of a mixed Metal step. Exercise every scale code, unaligned
 * GGUF rows and the dimensions of Inkling's NVFP4 experts. */
static void mc_nvfp4_host(void) {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const int widths[] = {64, 128, 512, 1152, 2048, 2304, 4096};
    uint8_t bytes[64 * 36 + 16];
    int8_t x[4096], w[4096];
    float d[128], sw[256], mw[256];
    const unsigned saved = rng;
    for (size_t j = 0; j < sizeof widths / sizeof *widths; j++) {
        const int n = widths[j];
        for (int seed = 0; seed < 256; seed++) {
            uint8_t *row = bytes + seed % 16;
            for (int i = 0; i < (n / 64) * 36; i++) row[i] = (uint8_t)rnd();
            for (int i = 0; i < 4; i++) row[i] = (uint8_t)(seed + i);
            for (int i = 0; i < n; i++) x[i] = (int8_t)rnd();
            for (int i = 0; i < n / 32; i++) d[i] = frnd();
            int ok = !gq_unpack_row(GQ_NVFP4, row, n, w, sw, mw);
            float ref = ok ? gq_dot_i8(w, sw, mw, 0, x, d, NULL, n) : 0;
            float got = gq_nvfp4_neon(row, x, d, n);
            CHECK(ok && !memcmp(&got, &ref, sizeof got), "NVFP4 host row I=%d scale=%d", n, seed);
        }
    }
    rng = saved;
#endif
}

/* transfers in the frame's order: a write after a copy that read the place leaves the copy what it read */
static void mc_transfers(void) {
    const size_t n = 1000;
    float *a = fvec(n, 1.f), *b = fvec(n, 1.f), out[1000];
    VkcBuf *A = vkc_buf(n * 4, VKC_DEV), *B = vkc_buf(n * 4, VKC_DEV);
    vkc_begin();
    int ok = vkc_write(A, 10, a, 500 * 4) && vkc_copy(B, 100, A, 10, 500) && vkc_zero(B, 120, 7) &&
             vkc_write(A, 10, b, 4) && vkc_submit(0) && vkc_read(B, 0, out, n * 4);
    int same = ok;
    for (int i = 0; same && i < 500; i++) if (out[100 + i] != (i >= 20 && i < 27 ? 0.f : a[i])) same = 0;
    float first = 0;
    ok = ok && vkc_read(A, 10, &first, 4);
    CHECK(ok && same && first == b[0], "vkc_write, vkc_copy, vkc_zero, vkc_read in the frame's order: %s",
          !ok ? "refused" : !same ? "wrong bytes" : "the last write lost");
    vkc_free(A); vkc_free(B); free(a); free(b);
}

/* Reuse the same CPU source before submission. Cross a 64 KiB boundary,
 * submit without waiting, and verify every earlier piece after the last wait. */
static void mc_uploads(void) {
    enum { PARTS = 72, WIDTH = 257, BIG = 16385 };
    uint32_t src[WIDTH], *big = malloc(BIG * sizeof(*big));
    VkcBuf *b = vkc_buf((PARTS * WIDTH + BIG + 1) * 4, VKC_DEV);
    int ok = b && big && vkc_begin();
    for (unsigned i = 0; i < PARTS && ok; ++i) {
        for (unsigned j = 0; j < WIDTH; ++j) src[j] = 1000 * (i + 1) + j;
        ok = vkc_write(b, i * WIDTH, src, sizeof src);
        if (i == 64) ok = ok && vkc_submit(0) && vkc_begin();
    }
    if (ok) {
        for (unsigned j = 0; j < BIG; ++j) big[j] = 9 + j;
        ok = vkc_write(b, PARTS * WIDTH, big, BIG * sizeof(*big)) &&
             vkc_write(b, PARTS * WIDTH + BIG, NULL, 4);
        memset(big, 0, BIG * sizeof(*big));
    }
    ok = vkc_submit(1) && ok;
    uint32_t *p = ok ? vkc_ptr(b) : NULL;
    for (unsigned i = 0; ok && i < PARTS; ++i)
        for (unsigned j = 0; ok && j < WIDTH; ++j) ok = p[i * WIDTH + j] == 1000 * (i + 1) + j;
    for (unsigned j = 0; ok && j < BIG; ++j) ok = p[PARTS * WIDTH + j] == 9 + j;
    CHECK(ok && !p[PARTS * WIDTH + BIG], "Metal writes preserve data across page and frame boundaries");
    CHECK(!vkc_write(b, SIZE_MAX, src, 4) && !vkc_write(b, 1, src, SIZE_MAX) &&
          !vkc_copy(b, SIZE_MAX, b, 0, 1) && !vkc_zero(b, 1, SIZE_MAX), "overflowing transfer ranges");
    vkc_free(b);
    free(big);
}

/* Non-unit strides in both directions. Duplicate destinations stay in
 * order on the original copy path, including a write followed by a read. */
static void mc_region_order(void) {
    float x[128], expected[128] = {0};
    for (int i = 0; i < 128; ++i) x[i] = (float)i + 1.f;
    VkcBuf *a = up(x, 128), *b = up(expected, 128);
    VkcRegion reverse[] = {{65, 24, 7}, {48, 16, 7}, {31, 8, 7}, {14, 0, 7}};
    VkcRegion overlap[] = {{90, 0, 8}, {94, 8, 8}, {98, 16, 8}};
    for (int i = 0; i < 4; ++i) memcpy(expected + reverse[i].dst, x + reverse[i].src, 7 * 4);
    for (int i = 0; i < 3; ++i) memcpy(expected + overlap[i].dst, x + overlap[i].src, 8 * 4);
    VkcRegion alias[] = {{0, 98, 4}, {4, 0, 4}};
    memcpy(expected, expected + 98, 4 * 4);
    memcpy(expected + 4, expected, 4 * 4);
    int ok = a && b && vkc_begin() && vkc_copy_regions(b, a, reverse, 4) &&
             vkc_copy_regions(b, a, overlap, 3) && vkc_copy_regions(b, b, alias, 2) && vkc_submit(1);
    CHECK(ok && !memcmp(vkc_ptr(b), expected, sizeof expected), "Metal region order and reversed strides");
    vkc_free(a);
    vkc_free(b);
}

/* O + 1 forces the generic projection. Its first O channels have exactly
 * the same weights and scales as the tiled matrix. Check every bit across
 * row cutovers and the tail of the last threadgroup. */
static void mc_tiled_projection(int fmt, int O) {
    enum { I = 160, S = 33, X0 = 3, Y0 = 5 };
    const unsigned saved = rng;
    const int steps[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33};
    const size_t size = coli_vk_tensor_row_bytes(fmt, I) * (O + 1);
    uint8_t *bytes = malloc(size);
    float *scales = malloc((size_t)(O + 1) * (I / 32) * sizeof(float));
    if (fmt == 10) {
        for (size_t j = 0; j < size; j += 4) {
            float v = frnd();
            memcpy(bytes + j, &v, 4);
        }
    } else if (fmt == 11 || fmt == 14) {
        for (size_t j = 0; j < size; j += 2) {
            uint16_t bits = (uint16_t)((rnd() & 0x83ffu) | 0x3c00u);   /* finite in both 16-bit formats */
            memcpy(bytes + j, &bits, 2);
        }
    } else for (size_t j = 0; j < size; j++) bytes[j] = (uint8_t)rnd();
    for (int j = 0; j < (O + 1) * (I / 32); j++)
        scales[j] = (j % 17) ? (1.f + frnd()) * 0.037f : 0.f;
    float *x = fvec(S * I + X0, 1.f);
    VkcBuf *X = up(x, S * I + X0);
    VkcBuf *A = vkc_buf((S * O + Y0) * sizeof(float), VKC_DEV);
    VkcBuf *B = vkc_buf((S * (O + 1) + Y0) * sizeof(float), VKC_DEV);
    ColiVkTensor *a = NULL, *b = NULL;
    int ok = X && A && B && coli_vk_tensor_ensure(&a, bytes, scales, fmt, I, O, 32) &&
             coli_vk_tensor_ensure(&b, bytes, scales, fmt, I, O + 1, 32);
    CHECK(ok, "tiled matrices, format %d O %d", fmt, O);
    for (size_t j = 0; ok && j < sizeof steps / sizeof *steps; j++) {
        int n = steps[j];
        ok = vkc_begin() && vkc_matmul(a, X, X0, A, Y0, n) && vkc_matmul(b, X, X0, B, Y0, n) && vkc_submit(1);
        float *got = ok ? down(A, Y0, n * O) : NULL;
        float *ref = ok ? down(B, Y0, n * (O + 1)) : NULL;
        int equal = got && ref;
        for (int r = 0; equal && r < n; r++)
            equal = !memcmp(got + r * O, ref + r * (O + 1), O * sizeof(float));
        CHECK(equal, "tiled projection, format %d O %d rows %d", fmt, O, n);
        free(got); free(ref);
    }
    coli_vk_tensor_free(a); coli_vk_tensor_free(b);
    vkc_free(X); vkc_free(A); vkc_free(B); free(x);
    free(bytes); free(scales);
    rng = saved;
}

/* y = x W^T on float weights and on Q8_0 blocks (an f16 scale and 32 int8), at offsets */
static void mc_matmul(int fmt, int S, int I, int O, int xo, int yo) {
    float *x = fvec((size_t)S * I + xo, 1.f), *wf = fvec((size_t)I * O, 1.f);
    double *wd = malloc((size_t)I * O * sizeof(double));
    uint8_t *q = NULL;
    const void *w = wf;
    if (fmt == 108) {
        q = malloc((size_t)O * (I / 32) * 34);
        for (int o = 0; o < O; o++) for (int b = 0; b < I / 32; b++) {
            uint8_t *blk = q + ((size_t)o * (I / 32) + b) * 34;
            _Float16 d = (_Float16)(0.01f + 0.01f * (frnd() + 1.0f));
            memcpy(blk, &d, 2);
            for (int k = 0; k < 32; k++) {
                int8_t v = (int8_t)(frnd() * 127.0f);
                blk[2 + k] = (uint8_t)v;
                wd[(size_t)o * I + b * 32 + k] = (double)(float)d * v;
            }
        }
        w = q;
    } else if (fmt == 11) {
        q = malloc((size_t)I * O * 2);
        for (size_t i = 0; i < (size_t)I * O; i++) {
            uint32_t bits;
            memcpy(&bits, wf + i, 4);
            uint16_t hi = (uint16_t)(bits >> 16);
            memcpy(q + i * 2, &hi, 2);
            bits &= 0xffff0000u;
            memcpy(wf + i, &bits, 4);
            wd[i] = wf[i];
        }
        w = q;
    } else for (size_t i = 0; i < (size_t)I * O; i++) wd[i] = wf[i];
    ColiVkTensor *t = NULL;
    int ok = coli_vk_tensor_ensure(&t, w, NULL, fmt, I, O, 0);
    VkcBuf *X = up(x, (size_t)S * I + xo), *Y = vkc_buf(((size_t)S * O + yo) * 4, VKC_DEV);
    vkc_begin();
    CHECK(!vkc_matmul(t, X, (size_t)xo + 1, Y, yo, S) && !vkc_matmul(t, X, xo, Y, (size_t)yo + 1, S),
          "vkc_matmul accepted a truncated activation fmt %d", fmt);
    CHECK(!vkc_matmul(t, X, SIZE_MAX / 4 + 1, Y, yo, S) && !vkc_matmul(t, X, xo, Y, SIZE_MAX / 4 + 1, S),
          "vkc_matmul accepted a wrapping offset fmt %d", fmt);
    ok = ok && vkc_matmul(t, X, (size_t)xo, Y, (size_t)yo, S) && vkc_submit(1);
    float *ref = malloc((size_t)S * O * sizeof(float)), *got = ok ? down(Y, (size_t)yo, (size_t)S * O) : NULL;
    for (int s = 0; s < S; s++) for (int o = 0; o < O; o++) {
        double a = 0;
        for (int i = 0; i < I; i++) a += wd[(size_t)o * I + i] * x[xo + (size_t)s * I + i];
        ref[(size_t)s * O + o] = (float)a;
    }
    double e = got ? relerr(got, ref, (size_t)S * O, 1e-3) : 1;
    CHECK(ok && e < 2e-5, "vkc_matmul fmt %d S %d I %d O %d at %d/%d: %s, err %.2e", fmt, S, I, O, xo, yo,
          ok ? "ran" : "refused", e);
    if (got && (fmt == 108 || fmt == 11)) {
        size_t a = coli_vk_import_alignment(), bytes = coli_vk_tensor_payload(fmt, I, O, 0);
        size_t n = a ? (bytes + a - 1) / a * a : 0, before = coli_vk_imported_bytes();
        ColiVkTensor *shared = NULL;
        void *mem = NULL;
        int valid = a && !posix_memalign(&mem, a, n);
        if (valid) {
            memcpy(mem, w, bytes);
            /* Scratch may happen to be page aligned too. Its owner is free
             * to recycle the rows as soon as the upload returns. */
            ColiVkTensor *scratch = NULL;
            int copied = coli_vk_gguf_ensure(&scratch, mem, 0, 0, fmt, I, O, 0);
            memset(mem, 0, bytes);
            copied = copied && coli_vk_imported_bytes() == before &&
                     vkc_begin() && vkc_zero(Y, yo, (size_t)S * O) &&
                     vkc_matmul(scratch, X, xo, Y, yo, S) && vkc_submit(1);
            float *saved = copied ? down(Y, yo, (size_t)S * O) : NULL;
            CHECK(saved && !memcmp(got, saved, (size_t)S * O * sizeof(float)), "temporary GGUF rows for S=%d", S);
            free(saved);
            vkc_finish();
            coli_vk_tensor_free(scratch);
            memcpy(mem, w, bytes);
            if (bytes != n) {
                /* A view can be page aligned without owning the rest of the
                 * page. Its declared range must remain the upper bound. */
                ColiVkTensor *slice = NULL;
                int copied_view = coli_vk_gguf_ensure(&slice, mem, bytes, 0, fmt, I, O, 0);
                CHECK(copied_view && coli_vk_imported_bytes() == before, "partial GGUF view for S=%d", S);
                coli_vk_tensor_free(slice);
            }
            valid = !coli_vk_tensor_import(&shared, (uint8_t *)mem + 1, n - 1, NULL, fmt, I, O, 0) &&
                    !coli_vk_tensor_import(&shared, mem, n - 1, NULL, fmt, I, O, 0) &&
                    coli_vk_gguf_ensure(&shared, mem, bytes, 1, fmt, I, O, 0) &&
                    coli_vk_imported_bytes() == before + bytes &&
                    vkc_begin() && vkc_zero(Y, yo, (size_t)S * O) &&
                    vkc_matmul(shared, X, xo, Y, yo, S) && vkc_submit(1);
            float *imported = valid ? down(Y, yo, (size_t)S * O) : NULL;
            valid = imported && !memcmp(got, imported, (size_t)S * O * sizeof(float));
            free(imported);
        }
        vkc_finish();
        coli_vk_tensor_free(shared);
        CHECK(valid && coli_vk_imported_bytes() == before && !memcmp(mem, w, bytes),
              "shared and copied results for fmt=%d, S=%d", fmt, S);
        free(mem);
    }
    coli_vk_tensor_free(t); vkc_free(X); vkc_free(Y);
    free(x); free(wf); free(wd); free(q); free(ref); free(got);
}

/* the tier's expert batch (vk_metal_tier.c): ne experts in the tier's pool, filled in place as vk_tier.c fills them,
 * the rows of all of them in one batch (1, 2 or 3 rows each), gate and up, the activation, down, and the rows back in
 * the order given, against a double-precision reference. A GGUF's blocks with SwiGLU and no clamp take the fused
 * kernels (groups of 8 experts), the others an expert at a time. */
static double xb_act(int act, float limit, double g, double u) {
    if (act == COLI_VK_ACT_SITU) {
        const double a = 2.5, b = 3.0;
        return a * tanh(g / a) * (1.0 / (1.0 + exp(-g))) * (b * tanh(u / b));
    }
    if (limit > 0) { if (g > limit) g = limit; if (u > limit) u = limit; if (u < -limit) u = -limit; }
    return g / (1.0 + exp(-g)) * u;
}
/* an O x I matrix in the tier's pool in fmt (10 f32, 108 Q8_0), its dequantized values into wd */
static ColiVkTensor *xb_tensor(int fmt, int I, int O, double *wd) {
    ColiVkTensor *t = NULL; uint8_t *rows; size_t stride; float *sc;
    if (!coli_vk_tier_tensor_pad(0, &t, fmt, I, O, 0, 0, 0, &rows, &stride, &sc)) return NULL;
    for (int o = 0; o < O; o++) {
        uint8_t *r = rows + (size_t)o * stride;
        if (fmt == 10) for (int i = 0; i < I; i++) { float v = 0.2f * frnd(); memcpy(r + 4 * i, &v, 4); wd[(size_t)o * I + i] = v; }
        else for (int b = 0; b < I / 32; b++) {
            uint8_t *blk = r + (size_t)b * 34;
            _Float16 d = (_Float16)(0.002f + 0.002f * (frnd() + 1.0f));
            memcpy(blk, &d, 2);
            for (int k = 0; k < 32; k++) {
                int8_t v = (int8_t)(frnd() * 127.0f);
                blk[2 + k] = (uint8_t)v;
                wd[(size_t)o * I + b * 32 + k] = (double)(float)d * v;
            }
        }
    }
    return coli_vk_tensor_commit(&t, 1) ? t : NULL;
}
/* Append one expert with a different format to force separate projections.
 * The preceding experts must give the same output, including the last bits
 * of the three activations and the tail tiles. */
static void mc_xb_group32(int fmt, int act, float limit) {
    enum { D = 256, I = 128, NE = 8, MAX_ROWS = 64 };
    const int rows[NE] = {1, 2, 3, 4, 7, 8, 17, 1};
    const unsigned saved = rng;
    ColiVkExpert *ex[NE] = {0};
    int ok = coli_vk_xb_init(D, I, act, limit, 2.5f, 3.f), count = 0;
    for (int n = 1; n <= 8; n *= 2) {
        char name[32];
        snprintf(name, sizeof name, "vkc_gu%d_r%d", fmt, n);
        CHECK(q36_chain_ready(name), "load gate and up kernel %s", name);
    }
    for (int e = 0; ok && e < NE; e++) {
        int f = e == NE - 1 ? (fmt == 7 ? 13 : 7) : fmt;
        ColiVkTensor *t[3] = {NULL};
        for (int k = 0; ok && k < 3; k++) {
            uint8_t bytes[D * I];
            float sc[D * I / 32];
            for (size_t i = 0; i < sizeof bytes; i++) bytes[i] = (uint8_t)rnd();
            for (size_t i = 0; i < sizeof sc / sizeof *sc; i++)
                sc[i] = i % 11 ? (f == 7 ? .05f : .002f) * (1.f + frnd()) : 0.f;
            ok = coli_vk_tensor_ensure(&t[k], bytes, sc, f, k < 2 ? D : I, k < 2 ? I : D, 32);
        }
        if (ok) ex[e] = coli_vk_xb_expert(t[0], t[1], t[2]);
        if (!ex[e]) {
            for (int k = 0; k < 3; k++) coli_vk_tensor_free(t[k]);
            ok = 0;
        }
        count += rows[e];
    }
    const float *xr[MAX_ROWS], *yr[MAX_ROWS];
    float *x = fvec(MAX_ROWS * D, 1.f), first[MAX_ROWS * D], weights[MAX_ROWS];
    for (int j = 0; j < count; j++) { xr[j] = x + j * D; weights[j] = frnd(); }
    double ms;
    ok = ok && coli_vk_xb_issue_w(ex, rows, NE - 1, xr, weights) && coli_vk_xb_join(yr, &ms);
    for (int j = 0; ok && j < count - 1; j++) memcpy(first + j * D, yr[j], D * sizeof(float));
    ok = ok && coli_vk_xb_issue_w(ex, rows, NE, xr, weights) && coli_vk_xb_join(yr, &ms);
    for (int j = 0; ok && j < count - 1; j++) ok = !memcmp(first + j * D, yr[j], D * sizeof(float));
    CHECK(ok, "group-32 expert output, format %d, activation %d, limit %.1f", fmt, act, limit);
    /* Issue two halves into one allocation with guard rows at both ends.
     * Then offer an out-of-range view: join must copy to the supplied
     * destinations without overwriting the arena. */
    const size_t rb = D * sizeof(float);
    q36_tensor *span = q36_tensor_new((size_t)(count + 1) * rb);
    float *shared = q36_tensor_data(span);
    const int split = 3, at = rows[0] + rows[1] + rows[2];
    if (shared) memset(shared, 0x5a, (size_t)(count + 1) * rb);
    ok = ok && shared && coli_vk_xb_sub_reserve(count, NE);
    int left = ok && vkm_xb_sub_into(0, ex, rows, split, xr, weights, span, 1);
    int right = left && vkm_xb_sub_into(1, ex + split, rows + split, NE - 1 - split,
                                         xr + at, weights + at, span, 1 + at);
    /* Polling a mark never consumes it, whether or not its batch has finished. */
    if (left) (void)coli_vk_xb_sub_ready(0);
    if (right) (void)coli_vk_xb_sub_ready(1);
    if (left) left = coli_vk_xb_sub_join(0, NULL, &ms);
    if (right) right = coli_vk_xb_sub_join(1, NULL, &ms);
    CHECK(coli_vk_xb_sub_ready(0) && coli_vk_xb_sub_ready(1) &&
          coli_vk_xb_sub_ready(-1) && coli_vk_xb_sub_ready(2), "idle halves after both joins");
    uint8_t guard[D * sizeof(float)];
    memset(guard, 0x5a, sizeof guard);
    ok = left && right && !memcmp(shared, guard, rb) && !memcmp(shared + count * D, guard, rb) &&
         !memcmp(shared + D, first, (size_t)(count - 1) * rb);
    CHECK(ok, "two shared result ranges, format %d, activation %d", fmt, act);
    float *out[MAX_ROWS];
    for (int i = 0; i < count; i++) out[i] = x + (size_t)i * D;
    ok = ok && vkm_xb_sub_into(0, ex, rows, NE - 1, xr, weights, span, count) &&
         coli_vk_xb_sub_join(0, out, &ms) && !memcmp(x, first, (size_t)(count - 1) * rb) &&
         !memcmp(shared + count * D, guard, rb);
    CHECK(ok, "refused output range, format %d, activation %d", fmt, act);
    q36_tensor_free(span);
    for (int i = 0; i < NE; i++) coli_vk_xb_expert_free(ex[i]);
    free(x);
    rng = saved;
}

static void mc_xb(int fmt, int act, float limit, int NE) {
    enum { D = 256, I = 128, NEMAX = 12 };
    int rows[NEMAX], R = 0;
    for (int e = 0; e < NE; e++) { rows[e] = 1 + e % 3; R += rows[e]; }
    int ok = NE <= NEMAX && coli_vk_xb_init(D, I, act, limit, 2.5f, 3.f);
    double *wg = malloc((size_t)NE * I * D * sizeof(double)), *wu = malloc((size_t)NE * I * D * sizeof(double)),
           *wdn = malloc((size_t)NE * D * I * sizeof(double));
    ColiVkExpert *ex[NEMAX] = {0};
    for (int e = 0; ok && e < NE; e++) {
        ColiVkTensor *g = xb_tensor(fmt, D, I, wg + (size_t)e * I * D), *u = xb_tensor(fmt, D, I, wu + (size_t)e * I * D),
                     *d = xb_tensor(fmt, I, D, wdn + (size_t)e * D * I);
        ex[e] = g && u && d ? coli_vk_xb_expert(g, u, d) : NULL;
        ok = ex[e] != NULL;
    }
    float *x = fvec((size_t)R * D, 1.f);
    const float *xr[3 * NEMAX], *yr[3 * NEMAX];
    for (int j = 0; j < R; j++) xr[j] = x + (size_t)j * D;
    ok = ok && coli_vk_xb_issue_w(ex, rows, NE, xr, NULL);
    double ms = 0;
    ok = ok && coli_vk_xb_join(yr, &ms);
    float *got = malloc((size_t)R * D * sizeof(float)), *ref = malloc((size_t)R * D * sizeof(float));
    for (int e = 0, j = 0; e < NE; e++) for (int r = 0; r < rows[e]; r++, j++) {
        double h[I];
        for (int f = 0; f < I; f++) {
            double gs = 0, us = 0;
            for (int i = 0; i < D; i++) { gs += wg[((size_t)e * I + f) * D + i] * xr[j][i]; us += wu[((size_t)e * I + f) * D + i] * xr[j][i]; }
            h[f] = xb_act(act, limit, gs, us);
        }
        for (int o = 0; o < D; o++) {
            double s = 0;
            for (int f = 0; f < I; f++) s += wdn[((size_t)e * D + o) * I + f] * h[f];
            ref[(size_t)j * D + o] = (float)s;
            got[(size_t)j * D + o] = ok ? yr[j][o] : 0.f;
        }
    }
    double err = ok ? relerr(got, ref, (size_t)R * D, 1e-3) : 1;
    CHECK(ok && err < 1e-4, "the tier's expert batch, fmt %d, act %d, limit %.1f, %d experts: %s, err %.2e", fmt, act,
          limit, NE, ok ? "ran" : "refused", err);
    for (int e = 0; e < NE; e++) coli_vk_xb_expert_free(ex[e]);
    free(wg); free(wu); free(wdn); free(x); free(got); free(ref);
}

int main(void) {
    /* GitHub's Apple Silicon runners: an Apple Paravirtual device whose command buffers never complete (as
     * test_qwen36_kernels.c and test_backend_metal.mm find), so only the build is checked there */
    const char *device = q36_gpu_default_device_name();
    if (!*device) { puts("SKIPPED: no Metal device"); return 0; }
    if (!q36_gpu_completes(5.0)) { printf("SKIPPED: %s: the chain builds, but the device does not finish work, so none runs here\n", device); return 0; }
    if (!coli_vk_init(NULL) || !vkc_init()) { printf("FAIL: no Metal device for the chain\n"); return 1; }
    mc_mxfp4_layout();
    mc_i8_blocks();
    mc_neon32_rows();
    mc_file_ranges();
#ifdef COLI_MAC_EXPERT_READS
    mc_expert_reads();
#endif
    mc_tiled_projection(7, 132);
    mc_tiled_projection(13, 132);
    mc_tiled_projection(1, 132);
    mc_tiled_projection(1, 16);
    mc_tiled_projection(10, 48);
    mc_tiled_projection(11, 48);
    mc_tiled_projection(14, 48);
    mc_nvfp4_host();
    mc_transfers();
    mc_uploads();
    mc_region_order();
    test_copy_regions(3, 4, 32, 64, 0, 1, 0); test_copy_regions(100, 4, 32, 256, 7, 1, 0);
    test_copy_regions(3, 4, 32, 64, 0, 0, 0);
    test_copy_regions(100, 4, 32, 256, 7, 0, 0);
    test_copy_regions(70, 1, 48, 128, 3, 0, 0);
    test_copy_regions(3, 4, 32, 64, 0, 0, 1);
    test_copy_regions_h();
    test_ew(); test_ew_gate();
    test_norm(VKC_NORM_ADD1, 0); test_norm(0, 0); test_norm(VKC_NORM_ADD1, 1);
    test_norm(VKC_NORM_NOW, 1); test_norm(VKC_NORM_L2 | VKC_NORM_NOW, 0);
    test_rope();
    printf("element-wise, norms, rope done (%d failed)\n", fails);
    {   /* Grouped query heads must give each row the bits of a one-row call. */
        const unsigned saved = rng;
        test_attn_rows_bits(16, 125, 4, 2, 64);
        test_attn_rows_bits(19, 254, 8, 2, 256);
        test_attn_hk(19, 264, 8, 2, 256, 1);
        test_attn_win(49, 100, 8, 2, 64, 48, 73, 140, 1, 1);
        rng = saved;
    }
    test_attn(1, 0, 16, 0); test_attn(1, 140, 32, 0); test_attn(5, 200, 64, 0); test_attn(6, 9, 256, 1); test_attn(130, 3, 24, 0);
    test_attn_hk(16, 0, 16, 2, 256, 0); test_attn_hk(37, 200, 16, 2, 256, 0); test_attn_hk(21, 70, 16, 1, 128, 0);
    test_attn_win(40, 0, 32, 4, 128, 128, 16, 0, 1, 0); test_attn_win(90, 900, 32, 4, 128, 128, 129, 230, 1, 0);
    test_attn_win(5, 0, 4, 2, 48, 32, 8, 0, 1, 1); test_attn_win(1, 30, 4, 4, 48, 32, 8, 8, 1, 1);
    test_attn_win(3, 40, 4, 2, 48, 32, 8, 10, 0, 1); test_attn_win(130, 3, 4, 2, 24, 40, 16, 0, 0, 0);
    test_attn_kvh(2, 50, 16, 2, 256, 256, 0, 0, 0); test_attn_kvh(70, 33, 16, 2, 256, 256, 0, 0, 0);
    test_attn_kvh(40, 300, 32, 4, 128, 128, 129, 0, 1);
    printf("attention done (%d failed)\n", fails);
    for (int o = 0; o < 2; o++) { test_dnconv(o, 5, 2); test_dnconv(o, 12, 1); test_dnconv(o, 37, 30); }
    test_lfm3conv(5, 2); test_lfm3conv(37, 30);
    test_dnrec(8, 8, 8, 4, 0); test_dnrec(4, 4, 4, 2, 1); test_dnrec(128, 128, 4, 2, 0); test_dnrec(32, 100, 6, 3, 1);
    test_dnrec_rows(128, 128, 4, 2, 0, 37, 2, 20); test_dnrec_rows(32, 100, 6, 3, 1, 9, 1, 8);
    printf("deltanet done (%d failed)\n", fails);
    test_qsa();
    test_ple();
    printf("qsa, ple done (%d failed)\n", fails);
    /* Inkling's: the short convolution, the attention with its bias bank (mode 0, the tiles, the split decode, the
     * rings in float16), Inkling-2's sinks, mix, clip and dynamic convolution */
    test_sconv(37, 4); test_sconv(6144, 4); test_sconv(9, 1); test_sconv(5, 9);
    test_relattn(1, 0, 0, 64, 16, 4, 32); test_relattn(5, 200, 0, 300, 32, 16, 64); test_relattn(1, 40, 16, 16, 32, 4, 16);
    test_relattn(20, 30, 16, 16, 16, 4, 16); test_relattn(130, 3, 0, 200, 24, 4, 200);
    test_relattn(3, 513, 512, 512, 128, 16, 512); test_relattn(2, 9, 0, 64, 256, 64, 8);
    test_relattn_s(1, 0, 0, 64, 16, 4, 32, 1); test_relattn_s(1, 40, 16, 16, 32, 4, 16, 1);
    test_relattn_s(130, 3, 0, 200, 24, 4, 200, 1); test_relattn_s(3, 513, 512, 512, 128, 16, 512, 1);
    test_relattn_tiles();
    test_ink2_mix(1, 64, 0); test_ink2_mix(3, 4608, 8); test_ink2_mix(2, 300, 15);
    test_ink2_clip(3, 4, 128, 1, 2.f); test_ink2_clip(2, 2, 16, 0, 0.5f); test_ink2_clip(1, 48, 300, 1, 22.6f);
    test_ink2_dconv(2, 16, 4, 3, 1); test_ink2_dconv(8, 128, 4, 1, 1); test_ink2_dconv(1, 8, 9, 5, 4);
    test_ink2_dconv(3, 4, 1, 2, 2);
    printf("inkling done (%d failed)\n", fails);
    /* multi-head latent attention (GLM-5.3, GLM-5.2, Kimi K3, DeepSeek): the per-head matmuls in every format the Metal
     * tensors hold (not int3-g64 or MXFP4 rows), the row ops, then test_vk_chain.c's layer cases that use them */
    if (!vkc_mla_ready()) { fails++; printf("FAIL: the MLA kernels did not load\n"); }
    else {
        int hf[7] = {1, 2, 4, 10, 11, 12, 13};
        for (int k = 0; k < 7; k++) { test_hgemv(hf[k], 0); test_hgemv(hf[k], 1); }
        test_mla_rows();
        /* H Q R V K q_lora D S pos kv_start style split list gate fq fkv fo */
        MlaCase cases[] = {
            {4, 24, 8, 32, 32, 64, 128, 1, 12, 0, 1, 0, 0, 0, 10, 10, 10},     /* colibri's tiny, decode */
            {4, 24, 8, 32, 32, 64, 128, 5, 7, 0, 1, 0, 0, 0, 10, 10, 10},      /* prefill rows after earlier ones */
            {4, 24, 8, 32, 32, 64, 128, 1, 70, 0, 1, 0, 1, 0, 10, 10, 10},     /* a selection list */
            {3, 16, 16, 20, 48, 0, 96, 3, 9, 0, 0, 1, 0, 1, 1, 1, 1},          /* no q latent, rotate-half, split, gate, int8 */
            {2, 64, 0, 64, 128, 64, 128, 4, 66, 0, 0, 1, 1, 0, 4, 4, 4},       /* NoPE, int4-g64, lists */
            {2, 32, 64, 16, 64, 128, 128, 1, 300, 5, 1, 0, 0, 0, 2, 2, 11},    /* a long context from kv_start, int4 rows, bf16 */
            {2, 192, 64, 256, 512, 128, 256, 2, 70, 0, 1, 0, 0, 0, 4, 4, 4},   /* GLM-5.2's heads */
            {4, 24, 8, 32, 32, 64, 128, 1, 400, 0, 1, 0, 1, 0, 10, 10, 10},    /* a selection list over 400 */
            {2, 192, 64, 256, 512, 128, 256, 3, 600, 7, 1, 0, 0, 0, 4, 4, 4},  /* GLM-5.2's heads, three rows after 600 */
            {4, 24, 8, 32, 32, 64, 128, 40, 30, 0, 1, 0, 0, 0, 10, 10, 10},    /* 40 rows after 30 */
        };
        for (size_t k = 0; k < sizeof cases / sizeof *cases; k++) test_mla(cases[k]);
        printf("mla done (%d failed)\n", fails);
        /* the DSA indexers' selection (GLM-5.2, Kimi K3) and GLM-5.3's k-pooling, test_vk_chain.c's cases */
        test_dsa(1, 30, 2, 16, 8, 0, 0); test_dsa(4, 40, 4, 32, 16, 0, 0); test_dsa(3, 5, 2, 16, 64, 0, 0);
        test_dsa(2, 1500, 4, 32, 256, 0, 0); test_dsa(1, 3000, 8, 64, 512, 0, 1); test_dsa(3, 1100, 2, 16, 64, 0, 0);
        test_dsa(3, 5, 2, 16, 64, 1, 0); test_dsa(2, 700, 3, 64, 100, 0, 0); test_dsa(1, 9, 64, 64, 4, 0, 0);
        test_dsa(2, 900, 2, 16, 50, 0, 1);
        test_kpool(3, 20, 4, 16, 2, 8, 1); test_kpool(2, 9, 1, 16, 4, 8, 1); test_kpool(4, 300, 4, 64, 4, 64, 1);
        test_kpool(1, 2, 4, 16, 2, 4, 0); test_kpool(2, 30, 16, 16, 2, 6, 1); test_kpool(2, 1000, 4, 32, 4, 128, 1);
        printf("dsa done (%d failed)\n", fails);
    }
    /* Kimi Delta Attention (GLM-5.3, Kimi K3) and the manifold-constrained hyper-connections (GLM-5.3, DeepSeek V4) */
    if (!vkc_kda_ready() || !vkc_mhc_ready()) { fails++; printf("FAIL: the KDA or mHC kernels did not load\n"); }
    else {
        test_kda(3, 16, 4, 1.f); test_kda(2, 32, 4, 1.f); test_kda(4, 128, 3, 1.f); test_kda(1, 64, 2, 1.f);
        test_kda(2, 16, 4, 0.002f);
        test_mhc(2, 64, 3); test_mhc(4, 96, 20); test_mhc(3, 40, 1);
        test_kda_k3(2, 16, 4, 1.f); test_kda_k3(3, 32, 4, 1.f); test_kda_k3(2, 128, 4, 1.f); test_kda_k3(1, 64, 2, 1.f);
        test_kda_k3(2, 16, 4, 0.002f);
        test_kda_rows(2, 128, 37, 0); test_kda_rows(3, 64, 9, 0); test_kda_rows(2, 128, 40, VKC_KDA_EXP_A | VKC_KDA_K3);
        test_kda_rows(1, 32, 17, VKC_KDA_K3);
        printf("kda, mhc done (%d failed)\n", fails);
    }
    if (!vkc_ares_ready()) { fails++; printf("FAIL: the AttnRes kernel did not load\n"); }
    else {
        test_ares(1, 128, 0); test_ares(3, 128, 1); test_ares(5, 300, 4); test_ares(2, 7168, 8); test_ares(4, 96, 15);
        test_situ(1.f, 1.f); test_situ(4.f, 25.f);
        printf("ares done (%d failed)\n", fails);
    }
    /* DeepSeek V4.1 Flash's and V4's attention ops (chain_dsv4.comp), test_vk_chain.c's cases (not the tiled indexer's,
     * which Metal has not: mode 10 takes those scores) */
    if (!vkc_dsv4_ready()) { fails++; printf("FAIL: the DeepSeek V4 kernel did not load\n"); }
    else {
        test_ds_attn(1, 4, 64, 8, 5, 13, 0); test_ds_attn(3, 2, 512, 128, 40, 300, 0); test_ds_attn(2, 3, 100, 6, 9, 20, 0);
        test_ds_attn(2, 2, 64, 8, 12, 2900, 0); test_ds_attn(3, 4, 64, 8, 5, 13, 1);
        test_ds_attn(40, 64, 512, 128, 700, 640, 0); test_ds_attn(9, 70, 128, 8, 90, 200, 0);
        test_ds_attn(12, 8, 64, 8, 40, 2900, 0); test_ds_attn(40, 64, 512, 128, 700, 640, 1);
        test_ds_rope(0); test_ds_rope(1);
        test_ds_compress(2, 0, 0); test_ds_compress(1, 0, 0); test_ds_compress(4, 0, 0); test_ds_compress(4, 1, 1);
        test_ds_compress(3, 0, 1);
        test_ds_index(1, 30, 1, 4, 32, 4, 2, 2, 0); test_ds_index(5, 40, 2, 4, 32, 4, 2, 2, 0); test_ds_index(3, 0, 1, 2, 16, 8, 2, 3, 0);
        test_ds_index(2, 900, 1, 3, 64, 100, 4, 8, 0); test_ds_index(4, 300, 4, 16, 64, 16, 1, 3, 1); test_ds_index(3, 1, 2, 2, 16, 4, 2, 1, 0);
        test_ds_engram(1, 4, 128); test_ds_engram(3, 2, 300);
        test_ds_index(3, 37, 4, 64, 128, 16, 2, 2, 1); test_ds_index(2, 60, 4, 96, 64, 8, 2, 2, 0);
        test_ds_index(2, 600, 4, 64, 128, 16, 2, 2, 1); test_ds_index(1, 2000, 4, 96, 64, 64, 4, 4, 0);
        test_ds_index(3, 500, 2, 16, 64, 32, 2, 3, 0);
        for (int in = 0; in < 2; in++) {
            test_ds_round(VKC_DS_BF16, 6, 2, 50, 0, 0, in); test_ds_round(VKC_DS_BF16, 300, 1, 1000, 0, 0, in);
            test_ds_round(VKC_DS_E4M3, 6, 2, 300, 128, 0, in); test_ds_round(VKC_DS_E4M3, 9, 3, 448, 64, 1, in);
            test_ds_round(VKC_DS_E4M3, 40, 1, 4096, 128, 0, in); test_ds_round(VKC_DS_E4M3, 5, 1, 70, 256, 1, in);
            test_ds_round(VKC_DS_E2M1, 6, 2, 128, 32, 1, in); test_ds_round(VKC_DS_E2M1, 10, 5, 100, 32, 0, in);
            test_ds_round(VKC_DS_HADAMARD, 6, 2, 128, 0, 0, in); test_ds_round(VKC_DS_HADAMARD, 3, 1, 4096, 0, 0, in);
            test_ds_round(VKC_DS_HADAMARD, 4, 4, 32, 0, 0, in); test_ds_round(VKC_DS_HADAMARD, 2, 1, 1, 0, 0, in);
        }
        test_ds_swiglu(5000, 10.0f); test_ds_swiglu(3000, 0.0f);
        printf("dsv4 done (%d failed)\n", fails);
    }
    /* full attention (Qwen-Image's blocks) */
    {
        test_attn_full(5, 9, 2, 32); test_attn_full(64, 64, 1, 128); test_attn_full(130, 200, 3, 128);
        test_attn_full(70, 129, 2, 64); test_attn_full(1, 300, 4, 128);
        printf("attn_full done (%d failed)\n", fails);
    }
    /* the router's pick (Hy4-Flash's routes, every MoE engine's kind) */
    if (!vkc_route_ready()) { fails++; printf("FAIL: the route kernel did not load\n"); }
    else {
        test_route("olmoe softmax", 5, 64, 8, 0, 0, 1, 1, 0, 1.f, 1.f, 0.f, 0);
        test_route("qwen36 softmax, norm", 7, 256, 8, 0, 0, 1, 1, 1, 1.f, 1.f, 0.f, 0);
        test_route("qwen36 group-limited", 3, 128, 8, 0, 0, 8, 4, 1, 1.f, 1.f, 0.f, 0);
        test_route("qwen36 gate bias in the logits", 3, 128, 8, 0, 2, 1, 1, 1, 1.f, 1.f, 0.f, 0);
        test_route("glm53 sigmoid, bias, scale", 4, 256, 8, 1, 1, 1, 1, 1, 1.f, 2.5f, 0.f, 0);
        test_route("kimi sigmoid top-16 of 896", 3, 896, 16, 1, 1, 1, 1, 1, 1.f, 2.827f, 0.f, 0);
        test_route("deepseek sqrt(softplus)", 5, 256, 6, 2, 1, 1, 1, 2, 1.3f, 1.5f, 1e-20f, 0);
        test_route("deepseek K = 1 (no norm)", 2, 256, 1, 2, 1, 1, 1, 2, 1.f, 1.5f, 1e-20f, 0);
        test_route("1024 experts, top-32", 2, 1024, 32, 0, 0, 1, 1, 1, 1.f, 1.f, 0.f, 0);
        test_route("896 experts, top-32, bias", 3, 896, 32, 1, 1, 1, 1, 1, 1.f, 2.5f, 0.f, 0);
        test_route("fewer kept experts than K", 2, 64, 32, 0, 0, 8, 2, 1, 1.f, 1.f, 0.f, 0);
        test_route("ties: the lower expert", 2, 64, 4, 0, 0, 1, 1, 1, 1.f, 1.f, 0.f, 1);
        printf("route done (%d failed)\n", fails);
    }
    mc_xb(10, COLI_VK_ACT_SWIGLU, 0.f, 3); mc_xb(108, COLI_VK_ACT_SWIGLU, 0.f, 3); mc_xb(108, COLI_VK_ACT_SWIGLU, 0.f, 11);
    mc_xb(108, COLI_VK_ACT_SWIGLU, 0.5f, 3); mc_xb(10, COLI_VK_ACT_SITU, 0.f, 3);
    for (int f = 7; f <= 13; f += 6) {
        mc_xb_group32(f, COLI_VK_ACT_SWIGLU, 0.f);
        mc_xb_group32(f, COLI_VK_ACT_SWIGLU, .5f);
        mc_xb_group32(f, COLI_VK_ACT_SITU, 0.f);
        mc_xb_group32(f, COLI_VK_ACT_SWIGLU_V4, .75f);
    }
    printf("expert batch done (%d failed)\n", fails);
    mc_matmul(10, 1, 192, 70, 0, 0); mc_matmul(10, 3, 128, 96, 64, 128); mc_matmul(10, 40, 256, 160, 0, 0);
    mc_matmul(10, 2, 64, 33, 3, 5);
    {
        const unsigned saved = rng;
        mc_matmul(11, 1, 256, 70, 0, 0); mc_matmul(11, 7, 512, 96, 64, 32); mc_matmul(11, 40, 1024, 128, 0, 0);
        rng = saved;
    }
    mc_matmul(108, 1, 256, 70, 0, 0); mc_matmul(108, 7, 512, 96, 64, 32); mc_matmul(108, 40, 1024, 128, 0, 0);
    { int fmts[5] = {1, 4, 7, 10, 11};   /* test_vk_chain.c's own cases of the per-row formats, MXFP4 (V4's experts) too */
      for (int k = 0; k < 5; k++) { test_matmul(fmts[k], 1, 192, 70, 0, 0); test_matmul(fmts[k], 3, 128, 96, 64, 128);
                                    test_matmul(fmts[k], 40, 256, 160, 0, 0); test_matmul(fmts[k], 2, 64, 33, 3, 5);
                                    test_matmul(fmts[k], 1, 100, 33, 0, 0); test_matmul(fmts[k], 2, 3072, 40, 0, 0); } }
    /* Multi-row kernels, including partial tiles, a partial group and views. */
    const int row_fmts[] = {1, 4, 7, 10, 11};
    for (int k = 0; k < 5; k++) {
        test_matmul(row_fmts[k], 5, 137, 131, 3, 5);
        test_matmul(row_fmts[k], 17, 137, 131, 3, 5);
    }
    printf("%s: %d failed\n", fails ? "FAILED" : "PASSED", fails);
    vkc_shutdown();
    return fails != 0;
}
