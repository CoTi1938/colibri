/* Host-only coverage for the CUDA dispatch policy. No CUDA runtime or device. */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include "../blockdec_host.h"
#include "../q38_cuda_policy.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
#define LENGTH(a) (sizeof(a) / sizeof((a)[0]))
#define AS_NUMBER(t) t,
static const int trunk[] = {Q38_TRUNK_TYPES(AS_NUMBER)};
static const int dense[] = {Q38_HCM_DENSE_TYPES(AS_NUMBER)};
#undef AS_NUMBER

static void option(const char *key, const char *value) {
#ifdef _WIN32
    CHECK(_putenv_s(key, value ? value : "") == 0);
#else
    CHECK((value ? setenv(key, value, 1) : unsetenv(key)) == 0);
#endif
}

static void host_options(void) {
    const size_t gu[] = {422400, 524800, 627200};
    const size_t dn[] = {460800, 921600, 1126400};
    for (int setting = -1; setting <= 1; ++setting) {
        const char *v = setting < 0 ? NULL : setting ? "1" : "0";
        option("COLI_CUDA_Q38_CPU_Q5", v);
        option("COLI_CUDA_Q38_REUSE_STAGE", v);
        for (int automatic = 0; automatic <= 1; ++automatic) {
            const int enabled = setting < 0 ? automatic : setting;
            for (int fmt = 0; fmt < 160; ++fmt)
                CHECK(q38_cuda_cpu_q5(automatic, fmt) == (fmt == 106 && enabled));
            for (size_t g = 0; g < LENGTH(gu); ++g)
                for (size_t d = 0; d < LENGTH(dn); ++d) {
                    size_t s = 2 * gu[g] + dn[d];
                    for (int n = 0; n <= 513; ++n)
                        CHECK(q38_cuda_reuse_stage(automatic, 1, 0, n, s, gu[g], dn[d]) ==
                              (enabled && n > 0 && n <= 512));
                    CHECK(!q38_cuda_reuse_stage(automatic, 0, 0, 1, s, gu[g], dn[d]));
                    CHECK(!q38_cuda_reuse_stage(automatic, 1, 1, 1, s, gu[g], dn[d]));
                    CHECK(!q38_cuda_reuse_stage(automatic, 1, 0, 1, s + 16, gu[g], dn[d]));
                }
            CHECK(!q38_cuda_reuse_stage(automatic, 1, 0, 1, 64, SIZE_MAX - 15, 96));
            CHECK(!q38_cuda_reuse_stage(automatic, 1, 0, 1, 64, 13, 38));
        }
    }
    option("COLI_CUDA_Q38_CPU_Q5", NULL);
    option("COLI_CUDA_Q38_REUSE_STAGE", NULL);
}

static void devices(void) {
    option("GQ_EXACT", NULL);
    option("COLI_CUDA_BD_FLOAT", NULL);
    option("COLI_CUDA_Q38_AUTO", NULL);
    CHECK(!q38_cuda_hc_shape(8, 3, 10208, 320, 4));
    CHECK(!q38_cuda_hc_shape(8, 3, 10240, 321, 4));
    CHECK(!q38_cuda_hc_shape(8, 3, 10240, 320, 8));
    const int arch[] = {0, 52, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90, 100, 103, 110, 120, 121};
    for (size_t i = 0; i < LENGTH(arch); ++i) {
        const int major = arch[i] / 10, minor = arch[i] % 10;
        const int automatic = q38_cuda_model(arch[i], 1, 48, 4, 2560, 640, 10, 512);
        option("COLI_CUDA_Q38_HC_PAIR", "1");
        CHECK(q38_cuda_hc_pair(major, 1024) == q38_cuda_hcm(major));
        CHECK(!q38_cuda_hc_pair(major, 639));
        option("COLI_CUDA_Q38_HC_PAIR", "0");
        CHECK(!q38_cuda_hc_pair(major, 1024));
        option("COLI_CUDA_Q38_HC_PAIR", NULL);
        CHECK(q38_cuda_hc_pair(major, 640) == automatic);
        CHECK(!q38_cuda_hc_pair(major, 0));
        CHECK(!q38_cuda_hc_pair(major, 639));
        option("COLI_CUDA_Q38_AUTO", "0");
        CHECK(!q38_cuda_hc_pair(major, 1024));
        option("COLI_CUDA_Q38_HC_PAIR", "1");
        CHECK(q38_cuda_hc_pair(major, 1024) == q38_cuda_hcm(major));
        option("COLI_CUDA_Q38_HC_PAIR", NULL);
        option("COLI_CUDA_Q38_AUTO", NULL);
        CHECK(!q38_cuda_auto_host(0, arch[i]));
        CHECK(q38_cuda_auto_host(automatic, arch[i]) == (automatic && arch[i] == 80));
        CHECK(q38_cuda_draft_mode(NULL, automatic) == (automatic ? 2 : 0));
        CHECK(q38_cuda_draft_mode("", automatic) == (automatic ? 2 : 0));
        CHECK(q38_cuda_draft_mode("0", automatic) == 0);
        CHECK(q38_cuda_draft_mode("1", automatic) == 1);
        CHECK(q38_cuda_draft_mode("2", automatic) == 2);
        CHECK(q38_cuda_draft_mode("20", automatic) == 0);
        CHECK(q38_cuda_draft_mode("3", automatic) == 0);
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
        CHECK(!q38_cuda_dp4a(major, minor) && !q38_cuda_hcm(major) && !q38_cuda_sm80(major, minor));
        CHECK(!q38_cuda_host_iq4(major, minor));
        for (int n = 0; n <= 8; ++n)
            CHECK(!q38_cuda_hc_shape(major, n, 10240, 320, 4));
#else
        for (int n = 0; n <= 8; ++n)
            CHECK(q38_cuda_hc_shape(major, n, 10240, 320, 4) == (arch[i] >= 80 && n >= 2 && n <= 6));
        CHECK(q38_cuda_dp4a(major, minor) == (arch[i] >= 61));
        CHECK(q38_cuda_hcm(major) == (arch[i] >= 80));
        CHECK(q38_cuda_sm80(major, minor) == (arch[i] == 80));
        CHECK(q38_cuda_host_iq4(major, minor) == (arch[i] == 80 || arch[i] == 86 || arch[i] == 89));
        CHECK(q38_cuda_model(arch[i], 1, 48, 4, 2560, 640, 10, 512) == (arch[i] >= 80));
        CHECK(!q38_cuda_model(arch[i], 0, 48, 4, 2560, 640, 10, 512));
        CHECK(!q38_cuda_model(arch[i], 1, 32, 4, 2560, 640, 10, 512));
        CHECK(!q38_cuda_model(arch[i], 1, 48, 1, 2560, 640, 10, 512));
#endif
    }
}

static int has_type(const int *list, size_t count, int t) {
    int matches = 0;
    for (size_t i = 0; i < count; ++i) matches += list[i] == t;
    CHECK(matches <= 1);
    return matches;
}

static void formats(void) {
    const int types[] = {6, 7, 8, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 40, 42};
    const int grids[] = {16, 17, 18, 21, 22};
    const int steps[] = {6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 42};
    const int projections[] = {8, 12, 13, 14, 20, 21, 23, 30, 42};
    int pairs = 0;
    for (int t = -2; t <= 143; ++t) {
        const int allowed = has_type(types, LENGTH(types), t);
        CHECK(q38_cuda_grid(t) == has_type(grids, LENGTH(grids), t));
        CHECK(q38_cuda_panel_type(1, t) == allowed);
        CHECK(q38_cuda_panel_type(0, t) == (allowed && 640 % BD_BLK[t] == 0));
        CHECK(has_type(trunk, LENGTH(trunk), t) == has_type(steps, LENGTH(steps), t));
        CHECK(has_type(dense, LENGTH(dense), t) == has_type(projections, LENGTH(projections), t));
        if (allowed || has_type(trunk, LENGTH(trunk), t)) {
            CHECK(BD_BLK[t] > 0 && BD_BYTES[t] > 0);
            const int widths[] = {640, 2560, 6144};
            for (size_t i = 0; i < LENGTH(widths); ++i) {
                if (widths[i] % BD_BLK[t]) continue;
                CHECK((widths[i] / BD_BLK[t] * BD_BYTES[t]) % 4 == 0);
            }
        }
        for (int d = -2; d <= 143; ++d) {
            const int match = allowed && has_type(types, LENGTH(types), d) && 640 % BD_BLK[d] == 0;
            const int packed = q38_cuda_pack(12, 2560, 640, 10, 512, t, d, 256, 3, 128, 0, 0);
            CHECK(packed == (match && q38_cuda_hcm(12)));
            pairs += packed;
        }
    }
    CHECK(pairs == (q38_cuda_hcm(12) ? 90 : 0));
    CHECK(q38_cuda_expert_formats(117, 120));
    CHECK(q38_cuda_expert_formats(108, 0) && !q38_cuda_expert_formats(114, 0));
    CHECK(!q38_cuda_expert_formats(INT_MIN, INT_MAX));
    CHECK(!q38_cuda_panel_type(1, INT_MAX));
    CHECK(!q38_cuda_panel_type(0, INT_MIN));
    CHECK(!q38_cuda_pack(7, 2560, 640, 10, 512, 16, 20, 128, 3, 128, 0, 0));
    CHECK(!q38_cuda_pack(8, 2560, 640, 10, 512, 16, 20, 0, 3, 128, 0, 0));
    CHECK(!q38_cuda_pack(8, 2560, 640, 10, 512, 16, 20, 128, 5, 128, 0, 0));
    CHECK(!q38_cuda_pack(8, 2560, 640, 10, 512, 16, 20, 128, 3, 64, 0, 0));
    CHECK(!q38_cuda_pack(8, 2560, 640, 10, 512, 16, 20, 128, 3, 128, 1, 0));
    CHECK(!q38_cuda_pack(8, 2560, 640, 10, 512, 16, 20, 128, 3, 128, 0, 4));
    for (int mode = 1; mode <= 3; ++mode)
        CHECK(q38_cuda_pack(9, 2560, 640, 10, 512, 17, 7, 128, mode, 128, 0, 0) == q38_cuda_hcm(9));
    CHECK(!q38_cuda_experts(2560, 640, 9, 512) && !q38_cuda_experts(2560, 640, 10, 256));
    CHECK(!q38_cuda_experts(2048, 640, 10, 512) && !q38_cuda_experts(2560, 768, 10, 512));
    CHECK(q38_cuda_trunk_shape(2560, 640, 1) && q38_cuda_trunk_shape(6144, 2560, 0));
    CHECK(!q38_cuda_trunk_shape(2560, 640, 0) && !q38_cuda_trunk_shape(6144, 2560, 1));
    CHECK(!q38_cuda_trunk_shape(2560, 12289, 0) && !q38_cuda_trunk_shape(2560, 131072, 0));
}

static void space(void) {
    const size_t q2_320 = 320 / BD_BLK[42] * BD_BYTES[42];
    CHECK(q2_320 == 90 && !q38_cuda_tight_row(q2_320, 22) && !q38_cuda_tight_row(q2_320, 23));
    CHECK(q38_cuda_tight_row(2 * q2_320, 45) && !q38_cuda_tight_row(2 * q2_320, 46));
    CHECK(!q38_cuda_tight_row(0, 0) && !q38_cuda_tight_row(128, -1));
    for (int gu = 0; gu <= 1; ++gu) {
        const size_t k = (size_t)(1 + gu) * 2560 * 640, prefix = 1024;
        CHECK(q38_cuda_panel_capacity(gu, 0, 128) == 0);
        CHECK(q38_cuda_panel_capacity(gu, k + prefix - 1, 128) == 0);
        CHECK(q38_cuda_panel_capacity(gu, k + prefix, 128) == 1);
        CHECK(q38_cuda_panel_capacity(gu, SIZE_MAX, 0) == 0);
        CHECK(q38_cuda_panel_capacity(gu, SIZE_MAX, INT_MAX) == 512);
        for (int rows = 8192; rows <= 32768; rows *= 2) {
            const size_t nh = (size_t)rows * 10 * 640, nx = (size_t)rows * 2560;
            for (int width = 128; width <= 2560; width += 128) {
                const size_t free_halves = gu ? nh - nx + 2 * (size_t)rows * 10 * width : nh;
                const int cap = q38_cuda_panel_capacity(gu, free_halves, 128);
                CHECK(cap >= 0 && cap <= 128 && prefix + cap * k <= free_halves);
                CHECK(cap == 128 || prefix + (cap + 1) * k > free_halves);
            }
        }
    }
}

/* Independent copy of the pre-cache split arithmetic, including the
 * last partial K tile. Cover both the default and explicit split cases. */
static void splits(void) {
    const int widths[] = {32, 320, 640, 1024, 2560, 6144, 10240, 12288};
    for (size_t i = 0; i < LENGTH(widths); ++i)
        for (int sm = 1; sm <= 256; ++sm)
            for (int forced = 0; forced <= 9; ++forced)
                for (int b = 1; b <= 1024; b *= 2) {
                    const int I = widths[i], slots = 2 * sm;
                    int n = forced ? forced : 1;
                    if (!forced && b < slots) {
                        n = slots / b < I / 512 ? slots / b : I / 512;
                        if (n > 8) n = 8;
                        if (n < 1) n = 1;
                    }
                    int k = ((I + n - 1) / n + 255) / 256 * 256;
                    if (k > I) k = I;
                    const Q38HcmSplit cut = q38_hcm_split(I, b, slots, forced);
                    CHECK(cut.parts == (I + k - 1) / k && cut.width == k);
                }
    for (int sm = 1; sm <= 256; ++sm) {
        const Q38HcmSplit a = q38_hcm_split(10240, 24, sm, 0);
        const Q38HcmSplit b = q38_hcm_split(10240, 48, 2 * sm, 0);
        CHECK(a.width == b.width && a.parts == b.parts && a.parts >= 1 && a.parts <= 8);
        CHECK(q38_cuda_lt_shape(8, 10240, 320, a.parts, a.width) == (sm >= 96 && sm < 120));
        CHECK(4 + a.parts * 320 + 160 <= 10240);
    }
    CHECK(q38_hcm_split(0, 12, 256, 0).parts == 0 && q38_hcm_split(32, 0, 256, 0).parts == 0);
    CHECK(q38_hcm_split(10240, 24, 108, INT_MAX).parts == 40);
    CHECK(q38_cuda_hc_local(8, 6 * 1024 * 1024) == q38_cuda_hcm(8));
    CHECK(q38_cuda_hc_local(9, 320 * 10240 * 2 - 1) == q38_cuda_hcm(9));
    CHECK(!q38_cuda_hc_local(7, 4 * 1024 * 1024));
    CHECK(!q38_cuda_hc_local(8, 0));
    CHECK(!q38_cuda_hc_local(8, -1));
    CHECK(!q38_cuda_hc_local(8, 320 * 10240 * 2));
    CHECK(!q38_cuda_hc_local(12, 96 * 1024 * 1024));
    CHECK(q38_cuda_hc_narrow(82, 4, 3));
    CHECK(q38_cuda_hc_narrow(80, 3, 3));
    CHECK(!q38_cuda_hc_narrow(79, 3, 3));
    CHECK(!q38_cuda_hc_narrow(82, 2, 3));
    CHECK(q38_cuda_hc_narrow(120, 4, 3));
    CHECK(!q38_cuda_hc_narrow(121, 4, 3));
    CHECK(!q38_cuda_hc_narrow(0, 4, 3));
    CHECK(!q38_cuda_hc_narrow(82, 0, 3));
    CHECK(!q38_cuda_hc_narrow(82, 4, 0));
    CHECK(!q38_cuda_hc_narrow(240, 4, 9));
    CHECK(!q38_cuda_hc_narrow(INT_MAX, INT_MAX, 8));
    CHECK(q38_cuda_hc_partial(129, 82, 4, 8));
    CHECK(q38_cuda_hc_partial(1097, 82, 3, 5));
    CHECK(!q38_cuda_hc_partial(1097, 82, 2, 5));
    CHECK(q38_cuda_hc_partial(2047, 82, 3, 3));
    CHECK(!q38_cuda_hc_partial(2048, 82, 3, 3));
    CHECK(!q38_cuda_hc_partial(128, 82, 3, 8));
    CHECK(!q38_cuda_hc_partial(129, 161, 3, 8));
    CHECK(!q38_cuda_hc_partial(INT_MAX, INT_MAX, INT_MAX, INT_MAX));
    CHECK(q38_cuda_dense_shape(2048, 6144, 2560) && q38_cuda_dense_shape(2048, 320, 10240));
    CHECK(q38_cuda_dense_threads(2048, 6144, 2560, 3, 1, 6144) == 128);
    CHECK(q38_cuda_dense_threads(2048, 640, 2560, 3, 1, 640) == 128);
    CHECK(q38_cuda_dense_threads(2048, 2560, 6144, 3, 1, 2560) == 128);
    CHECK(q38_cuda_dense_threads(2048, 2560, 12288, 3, 1, 2560) == 128);
    CHECK(q38_cuda_dense_threads(2048, 2560, 10240, 3, 1, 2560) == 128);
    CHECK(q38_cuda_dense_threads(2048, 320, 10240, 3, 1, 320) == 256);
    CHECK(!q38_cuda_dense_threads(2047, 2560, 6144, 3, 1, 2560));
    CHECK(!q38_cuda_dense_threads(2048, 2560, 6144, 2, 1, 2560));
    CHECK(!q38_cuda_dense_threads(2048, 2560, 6144, 3, 2, 1280));
    CHECK(!q38_cuda_dense_threads(2048, 2560, 6144, 3, 1, 1280));
    CHECK(!q38_cuda_dense_threads(2048, 2560, 640, 3, 1, 2560));
    CHECK(!q38_cuda_dense_threads(2048, 10240, 320, 3, 4, 2560));
    CHECK(!q38_cuda_dense_threads(2048, 2560, 248320, 3, 1, 2560));
    CHECK(!q38_cuda_dense_shape(2047, 6144, 2560) && !q38_cuda_dense_shape(2048, 2560, 151936));
    CHECK(q38_cuda_lt_shape(14, 2560, 12288, 1, 2560));
    CHECK(!q38_cuda_lt_shape(12, 2560, 12288, 1, 2560));
    CHECK(!q38_cuda_lt_shape(8, 10240, 320, 4, 2048));
}

static void moe_tile_rows(void) {
    option("COLI_CUDA_Q38_AUTO", NULL);
    option("GQ_EXACT", NULL);
    option("COLI_CUDA_BD_FLOAT", NULL);
    const int arch[] = {61, 75, 80, 86, 87, 89, 90, 100, 103, 110, 120, 121};
    const size_t k = 1024;
    option("COLI_CUDA_Q38_PANEL_PIPE", NULL);
    for (size_t j = 0; j < LENGTH(arch); ++j) {
        const int major = arch[j] / 10, use = q38_cuda_hcm(major);
        const size_t small = use ? 48 * k : 64 * k;
        const size_t original = q38_cuda_panel_smem(major, 99*k, 100*k, k);
        CHECK(original == small);
        CHECK(q38_cuda_gu_smem(major, 99*k, original) == (use ? 32*k : 64*k));
        CHECK(q38_cuda_panel_deep(original, q38_cuda_gu_smem(major, 99*k, original)) == use);
        CHECK(!q38_cuda_panel_deep(original, 0));
        CHECK(!q38_cuda_panel_deep(64*k, q38_cuda_gu_smem(major, 163*k, 64*k)));
        CHECK(q38_cuda_panel_smem(major, 163*k, 164*k, k) == 64*k);
        CHECK(q38_cuda_panel_smem(major, 99*k, 130*k, k) == 64*k);
        CHECK(q38_cuda_panel_smem(major, 99*k, 130*k-1, k) == small);
        CHECK(q38_cuda_panel_smem(major, 99*k, 98*k, k) == small);
        CHECK(q38_cuda_panel_smem(major, 99*k, 98*k-1, k) == 64*k);
        CHECK(q38_cuda_panel_smem(major, 48*k, 164*k, k) == small);
        CHECK(q38_cuda_panel_smem(major, 99*k, 0, k) == 64*k);
        int pairs = 0;
        for (int t = 0; t <= 42; ++t) for (int d = 1; d <= 42; ++d) {
            const int ok = use && q38_cuda_expert_formats(100 + t, 100 + d);
            CHECK(q38_cuda_moe_tile64(major, 2048, 2560, 640, 10, 512, 100+t, 100+d) == ok);
            CHECK(q38_cuda_moe_tile64(major, 4096, 2560, 640, 10, 512, 100+t, 100+d) == ok);
            pairs += ok;
        }
        CHECK(pairs == (use ? 90 : 0));
        CHECK(q38_cuda_moe_tile64(major, 3049, 2560, 640, 10, 512, 108, 0) == use);
        CHECK(!q38_cuda_moe_tile64(major, 4097, 2560, 640, 10, 512, 122, 120));
        CHECK(!q38_cuda_moe_tile64(major, 0, 2560, 640, 10, 512, 122, 120));
    }
    CHECK(q38_cuda_gu_smem(7, 100 * 1024, 65536) == 65536);
    CHECK(q38_cuda_gu_smem(8, 96 * 1024 - 1, 49152) == 49152);
    CHECK(q38_cuda_gu_smem(8, 96 * 1024, 49152) == (q38_cuda_hcm(8) ? 32768 : 49152));
    CHECK(q38_cuda_gu_smem(8, 99 * 1024, 65536) == 65536);
    CHECK(q38_cuda_gu_smem(8, 128 * 1024, 65536) == 65536);
    option("COLI_CUDA_Q38_PANEL_PIPE", "0");
    CHECK(q38_cuda_gu_smem(8, 99 * 1024, 49152) == 49152);
    CHECK(!q38_cuda_panel_deep(48*k, q38_cuda_gu_smem(8, 99*k, 48*k)));
    option("COLI_CUDA_Q38_PANEL_PIPE", "1");
    CHECK(q38_cuda_gu_smem(8, 99*k, 48*k) == (q38_cuda_hcm(8) ? 32*k : 48*k));
    CHECK(!q38_cuda_panel_deep(48*k, q38_cuda_gu_smem(8, 99*k, 48*k)));
    option("COLI_CUDA_Q38_PANEL_PIPE", NULL);
    CHECK(!q38_cuda_moe_tile64(8, 2048, 2560, 640, 10, 256, 122, 120));
    CHECK(!q38_cuda_moe_tile64(8, 2048, 2560, 640, 10, 512, 199, 120));
    CHECK(!q38_cuda_moe_tile64(8, 2048, 2560, 640, 10, 512, 122, 199));
    const char *opt[] = {"COLI_CUDA_Q38_AUTO", "GQ_EXACT", "COLI_CUDA_BD_FLOAT"};
    for (size_t i = 0; i < LENGTH(opt); ++i) {
        option(opt[i], i ? "1" : "0");
        CHECK(!q38_cuda_moe_tile64(8, 2048, 2560, 640, 10, 512, 122, 120));
        CHECK(!q38_cuda_hc_pair(12, 1024));
        CHECK(q38_cuda_gu_smem(8, 99*k, 48*k) == 48*k);
        option(opt[i], NULL);
    }
}

static void library_plans(void) {
    const int arch[] = {75, 80, 86, 89, 90, 100, 120};
    for (size_t j = 0; j < LENGTH(arch); ++j) {
        int sm = arch[j], major = sm / 10, minor = sm % 10;
        CHECK(q38_cuda_lt_arch(major, minor, 120900) == (q38_cuda_sm80(major, minor) ? 80 : 0));
        CHECK(q38_cuda_lt_arch(major, minor, 120901) == ((q38_cuda_hcm(major) && sm == 86) ? 86 : 0));
        CHECK(!q38_cuda_lt_arch(major, minor, 120902));
        CHECK(!q38_cuda_lt_arch(major, minor, 130000));
        CHECK(q38_cuda_lt_arch(major, minor, 130101) == ((q38_cuda_hcm(major) && sm == 120) ? 120 : 0));
        CHECK(!q38_cuda_lt_arch(major, minor, 130102));
    }
    const int plans[][6] = {
        {2560, 6144, 1, 5, 20, 7}, {2560, 12288, 1, 5, 20, 7},
        {2560, 10240, 1, 21, 24, 9}, {6144, 2560, 1, 21, 20, 11},
        {10240, 320, 4, 21, 19, 10}, {2560, 512, 1, 21, 20, 10},
        {2560, 640, 1, 21, 20, 11}, {640, 2560, 1, 5, 20, 7}
    };
    const int blackwell[][2] = {
        {20, 10}, {20, 11}, {20, 10}, {23, 9},
        {19, 10}, {17, 12}, {17, 16}, {23, 9}
    };
    CHECK(LENGTH(plans) == LENGTH(blackwell));
    for (size_t j = 0; j < LENGTH(plans); ++j) {
        const int *p = plans[j];
        const int i = p[0], o = p[1], n = p[2], id = p[3], tile = p[4], stages = p[5];
        CHECK(q38_cuda_lt_algo(86, i, o, n, id, tile, stages, 1));
        CHECK(!q38_cuda_lt_algo(86, i, o, n, id, tile, stages, 2));
        CHECK(!q38_cuda_lt_algo(86, i, o, n + 1, id, tile, stages, 1));
        CHECK(!q38_cuda_lt_algo(86, i, o, n, id + 1, tile, stages, 1));
        CHECK(!q38_cuda_lt_algo(86, i, o, n, id, tile + 1, stages, 1));
        CHECK(!q38_cuda_lt_algo(86, i, o, n, id, tile, stages + 1, 1));
        CHECK(!q38_cuda_lt_algo(89, i, o, n, id, tile, stages, 1));
        CHECK(q38_cuda_lt_algo(80, i, o, n, n == 4 || i == 640 ? 6 : 21, 20, 11, 1));
        const int bt = blackwell[j][0], bs = blackwell[j][1];
        CHECK(q38_cuda_lt_algo(120, i, o, n, 21, bt, bs, 1));
        CHECK(!q38_cuda_lt_algo(120, i, o, n, 21, bt, bs, 2));
        CHECK(!q38_cuda_lt_algo(120, i, o, n, 21, bt, bs + 1, 1));
        CHECK(!q38_cuda_lt_algo(120, i, o, n, 21, bt + 1, bs, 1));
        CHECK(!q38_cuda_lt_algo(120, i, o, n, 20, bt, bs, 1));
        CHECK(!q38_cuda_lt_algo(120, i, o, n + 1, 21, bt, bs, 1));
    }
    CHECK(!q38_cuda_lt_arch(12, 1, 130101));
    CHECK(q38_cuda_lt_algo(120, 2560, 1280, 1, 21, 20, 10, 1));
    CHECK(!q38_cuda_lt_algo(120, 2560, 1280, 1, 21, 20, 10, 2));
    CHECK(!q38_cuda_lt_algo(120, 2560, 1280, 1, 21, 20, 11, 1));
    CHECK(!q38_cuda_lt_algo(120, 2560, 1280, 1, 21, 21, 10, 1));
    CHECK(!q38_cuda_lt_algo(120, 2560, 1280, 2, 21, 20, 10, 1));
    CHECK(!q38_cuda_lt_algo(86, 2560, 1280, 1, 21, 20, 10, 1));
    CHECK(!q38_cuda_lt_algo(120, 2560, 248320, 1, 21, 20, 10, 1));
    CHECK(!q38_cuda_lt_algo(86, 2560, 248320, 1, 5, 20, 7, 1));
}

int main(void) {
    for (int n = -1; n <= 17; ++n) {
        const int valid = n >= 2 && n <= 16;
        CHECK(q38_cuda_banks_valid(n) == valid);
        if (!valid) continue;
        for (int e = -1; e < 512; ++e)
            CHECK(q38_cuda_bank((unsigned)e, n) == (int)((unsigned)e % (unsigned)n));
    }
    CHECK(q38_cuda_qsa_single(4, 2));
    CHECK(!q38_cuda_qsa_single(4, 4));
    CHECK(!q38_cuda_qsa_single(4, 3));
    CHECK(!q38_cuda_qsa_single(3, 1));
    CHECK(!q38_cuda_qsa_single(4, 0));
    CHECK(!q38_cuda_qsa_single(0, 2));
    CHECK(q38_cuda_gu_compact(200, 82, 2, 3));
    CHECK(q38_cuda_gu_compact(200, 50, 3, 4));
    CHECK(!q38_cuda_gu_compact(200, 64, 2, 3));
    CHECK(!q38_cuda_gu_compact(200, 100, 2, 3));
    CHECK(!q38_cuda_gu_compact(200, 82, 0, 3));
    CHECK(!q38_cuda_gu_compact(200, 82, 2, 0));
    host_options();
    devices();
    formats();
    space();
    splits();
    library_plans();
    moe_tile_rows();
    puts("Qwen3.8 CUDA policy: PASS (host only)");
    return 0;
}
