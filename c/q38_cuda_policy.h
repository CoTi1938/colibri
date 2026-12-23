/* Host-side dispatch shared by the CUDA backend, the chain and CPU tests.
 * Feature checks are independent of device names, SM counts and VRAM size.
 * The HCM bodies use cp.async and mma.sync.m16n8k16 starting at sm_80. */
#ifndef COLI_Q38_CUDA_POLICY_H
#define COLI_Q38_CUDA_POLICY_H
#include <stddef.h>
#include <stdlib.h>

/* Bound the transfer bank in both the planner and the sorted CUDA pass. */
#define Q38_CUDA_BATCH_SLOTS 96

/* The copy hint also says whether complete expert slots are needed
 * after the projection to update the resident set. */
enum { Q38_STAGE_KEEP_MAP = 1 << 8 };

/* A step can use all ten top-k experts when there is room in the
 * staging buffer. Existing direct placement still handles early copies
 * and wide frames, including inactive lanes with negative IDs. */
enum { Q38_STEP_ASSOCIATIVE = 1u };
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
static inline int q38_cuda_banks_valid(int n) {
    return n >= 2 && n <= 16;
}
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
static inline int q38_cuda_bank(unsigned id, int n) {
    if (!(n & (n - 1))) return (int)(id & (unsigned)(n - 1));
    return n == 3 ? (int)(id % 3u) : n == 10 ? (int)(id % 10u) : (int)(id % (unsigned)n);
}

/* Integer GEMV can also use regular 16-byte loads before cp.async. */
static inline int q38_cuda_dp4a(int major, int minor) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)major; (void)minor;
    return 0;
#else
    return major >= 7 || (major == 6 && minor >= 1);
#endif
}

static inline int q38_cuda_hcm(int major) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)major;
    return 0;
#else
    return major >= 8;
#endif
}

/* The optional host dot emulates SM80's accumulator. A different number
 * of multiprocessors does not change one MMA instruction. */
static inline int q38_cuda_sm80(int major, int minor) {
    return q38_cuda_hcm(major) && major == 8 && minor == 0;
}

/* Only the IQ4_NL down projection has a verified eight-product host
 * accumulator on all three of these architectures. */
static inline int q38_cuda_host_iq4(int major, int minor) {
    return q38_cuda_hcm(major) && major == 8 && (minor == 0 || minor == 6 || minor == 9);
}

/* An explicit setting wins over the automatic preset. No environment
 * mutation: another engine or another device can use the same process. */
static inline int q38_cuda_option(const char *name, int fallback) {
    const char *value = getenv(name);
    return value && *value ? *value == '1' : fallback;
}

/* Prompt convolution and recurrence are one numerical choice. The
 * fused prompt has a different FMA order and a sequential recurrence. */
static inline int q38_cuda_dn_flow(void) {
    return q38_cuda_option("COLI_CUDA_Q38_DN_FLOW", 0);
}

/* cc_dntc_bytes for the largest 32-row block group in a prompt. */
static inline size_t q38_cuda_dntc_scratch(size_t rows, size_t nv, size_t nk) {
    const size_t nb = ((rows < 2048 ? rows : 2048) + 31) / 32;
    return nb * (nv * (2 * 32 * 32 * 2 * 2 + 4 + 32 * 16) + nk * 4 * 32 * 128 * 2) + 16;
}

static inline int q38_cuda_auto(void) {
    return q38_cuda_option("COLI_CUDA_Q38_AUTO", 1) &&
           !q38_cuda_option("GQ_EXACT", 0) && !q38_cuda_option("COLI_CUDA_BD_FLOAT", 0);
}

/* Sparse attention with 256-dimensional heads. Use occupancy for the actual
 * kernels, including register limits. On a 100 KiB SM this gives four
 * blocks versus two. Keep two tiles if they already occupy the SM well. */
static inline int q38_cuda_qsa_single(int one, int two) {
    return one >= 4 && two > 0 && two <= one / 2;
}

/* Preserve the current register budget unless the full gate/up grid
 * would fit in a single wave with the alternative kernel alone. */
static inline int q38_cuda_gu_compact(int blocks, int sms, int original, int compact) {
    return blocks > 0 && sms > 0 && original > 0 && (long long)original * sms < blocks &&
           (long long)compact * sms >= blocks;
}

/* Exact host accumulation is a separate capability from CUDA routing,
 * memory placement and speculative verification. */
static inline int q38_cuda_auto_host(int automatic, int capability) {
    return automatic && q38_cuda_sm80(capability / 10, capability % 10);
}

/* The decoded down matrix may have a different type from gate and up.
 * The worker is independently guarded by the host ISA and backend ABI. */
static inline int q38_cuda_cpu_q5(int host_auto, int down) {
    return down == 106 && q38_cuda_option("COLI_CUDA_Q38_CPU_Q5", host_auto);
}

/* The tail is reusable only for a contiguous array of complete expert
 * slots. The kernel also validates the three addresses of each live slot. */
static inline int q38_cuda_reuse_stage(int automatic, int gate, int planar, int slots,
                                       size_t slot, size_t gu, size_t dn) {
    if (!gate || planar || slots <= 0 || slots > 512 || !gu || !dn ||
        (gu & 15u) || (dn & 15u) || slot > 2380800u || dn >= slot ||
        gu > slot / 2 || 2 * gu + dn != slot) return 0;
    return q38_cuda_option("COLI_CUDA_Q38_REUSE_STAGE", automatic);
}

static inline int q38_cuda_draft_mode(const char *setting, int automatic) {
    if (!setting || !*setting) return automatic ? 2 : 0;
    return (*setting == '1' || *setting == '2') && !setting[1] ? *setting - '0' : 0;
}

/* Project two to six verification rows independently. Keep the stage's
 * alignment and shared-memory tests in the CUDA backend. */
static inline int q38_cuda_hc_batch(void) {
    return q38_cuda_option("COLI_CUDA_Q38_HC_BATCH", q38_cuda_auto());
}

/* Keep the explicit choice and the automatic preset in the graph key.
 * Each pair adds two integer half-dots before the original FP32 sum. */
enum { Q38_HC_PAIR_NT = 2 * (10240 / 32) };
static inline unsigned q38_cuda_hc_pair_mode(void) {
    const char *v = getenv("COLI_CUDA_Q38_HC_PAIR");
    if (v && *v) return *v == '1' ? 2u : 0u;
    return q38_cuda_auto() ? 1u : 0u;
}

static inline int q38_cuda_hc_pair(int major, int max_threads) {
    return q38_cuda_hcm(major) && max_threads >= Q38_HC_PAIR_NT && q38_cuda_hc_pair_mode() != 0;
}

static inline int q38_cuda_hc_shape(int major, int rows, int width, int down, int inject) {
    return q38_cuda_hcm(major) && rows >= 2 && rows <= 6 && width == 10240 && down == 320 && inject == 4;
}

static inline int q38_cuda_warp_route(void) {
    return q38_cuda_option("COLI_CUDA_Q38_WARP_ROUTE", q38_cuda_auto());
}

static inline int q38_cuda_warp_stage(void) {
    return q38_cuda_option("COLI_CUDA_Q38_WARP_STAGE", q38_cuda_auto());
}

/* This bit also participates in the captured decode graph key. */
static inline int q38_cuda_split_stage(void) {
    return q38_cuda_option("COLI_CUDA_Q38_SPLIT_STAGE", q38_cuda_auto());
}

static inline int q38_cuda_experts(int D, int I, int K, int E) {
    return D == 2560 && I == 640 && K == 10 && E == 512;
}

static inline int q38_cuda_model(int capability, int gguf, int layers, int lanes, int D, int I, int K, int E) {
    return q38_cuda_hcm(capability / 10) && gguf && layers == 48 && lanes == 4 && q38_cuda_experts(D, I, K, E);
}

/* GGML types, without the backend's +100 offset. Only whole blocks
 * fit in a row. A 640-wide down projection cannot take 256-value blocks. */
#define Q38_HCM_DOWN_TYPES(X) X(6) X(7) X(8) X(20) X(40) X(42)
#define Q38_HCM_GU_TYPES(X) Q38_HCM_DOWN_TYPES(X) X(12) X(13) X(14) X(16) X(17) X(18) X(21) X(22) X(23)
#define Q38_HCM_DENSE_TYPES(X) X(8) X(12) X(13) X(14) X(20) X(21) X(23) X(30) X(42)

/* The integer GEMV and SwiGLU paths share bdi_step. No FP16, BF16,
 * MXFP4 or NVFP4 here: those have no dense integer step. */
#define Q38_TRUNK_TYPES(X) X(6) X(7) X(8) X(10) X(11) X(12) X(13) X(14) X(16) X(17) X(18) X(19) \
                           X(20) X(21) X(22) X(23) X(29) X(42)

static inline int q38_cuda_trunk_shape(int I, int O, int glu) {
    if (glu) return I == 2560 && O == 640;
    return (I == 2560 && (O == 6144 || O == 10240 || O == 12288)) ||
           ((I == 640 || I == 6144) && O == 2560);
}

static inline int q38_cuda_grid(int t) {
    return t == 16 || t == 17 || t == 18 || t == 21 || t == 22;
}

static inline int q38_cuda_panel_type(int gu, int t) {
#define Q38_SUPPORTED(T) case T:
    if (gu) {
        switch (t) { Q38_HCM_GU_TYPES(Q38_SUPPORTED) return 1; default: return 0; }
    }
    switch (t) { Q38_HCM_DOWN_TYPES(Q38_SUPPORTED) return 1; default: return 0; }
#undef Q38_SUPPORTED
}

/* An on-disk row with a partial word may be padded at upload. Such a
 * row is never a packed row, even when rounding up gives the right pitch. */
static inline int q38_cuda_tight_row(size_t bytes, int words) {
    return words > 0 && !(bytes & 3u) && bytes / 4 == (size_t)words;
}

static inline int q38_cuda_expert_formats(int fmt, int fmt_d) {
    const int fd = fmt_d ? fmt_d : fmt;
    return fmt >= 100 && fd >= 100 &&
           q38_cuda_panel_type(1, fmt - 100) && q38_cuda_panel_type(0, fd - 100);
}

/* Sparse row groups leave most of a 128-row tile idle. Keep the
 * existing K traversal and change only how many rows a CTA handles.
 * Larger groups still use packed intermediates and expert panels. */
static inline int q38_cuda_moe_tile64(int major, int rows, int D, int I,
                                      int K, int E, int fmt, int fmt_d) {
    return q38_cuda_hcm(major) &&
           rows > 0 && rows <= 4096 && q38_cuda_experts(D, I, K, E) &&
           q38_cuda_expert_formats(fmt, fmt_d) && q38_cuda_auto();
}

static inline int q38_cuda_pack(int major, int D, int I, int K, int E, int tg, int td,
                                int cols, int split, int tr, int act, int esc) {
    return q38_cuda_hcm(major) && q38_cuda_experts(D, I, K, E) &&
           q38_cuda_panel_type(1, tg) && q38_cuda_panel_type(0, td) &&
           cols > 0 && (split == 1 || split == 2 || split == 3) && tr == 128 && !act && !esc;
}

enum { Q38_PANEL_D = 2560, Q38_PANEL_I = 640, Q38_PANEL_STAGE = 256 * 64,
       Q38_PANEL_SMEM = 4 * Q38_PANEL_STAGE,
       Q38_PANEL_PREFIX = 512 * 2 }; /* 512 int32 keys in half elements */
/* The block opt-in limit and the space shared by resident blocks are
 * distinct. Use three stages when that allows a second block to fit, or
 * when a single four-stage block exceeds the device's opt-in limit. */
static inline size_t q38_cuda_panel_smem(int major, size_t max_block, size_t per_sm, size_t reserved) {
    const size_t pair = per_sm / 2 > reserved ? per_sm / 2 - reserved : 0;
    const size_t small = 3 * Q38_PANEL_STAGE;
    if (q38_cuda_hcm(major) && max_block >= small &&
        (max_block < Q38_PANEL_SMEM || (pair >= small && pair < Q38_PANEL_SMEM))) return small;
    return Q38_PANEL_SMEM;
}
/* Use a register pipeline for the long gate/up inner dimension on
 * devices with room for two 48 KiB blocks but not two 64 KiB blocks. */
static inline size_t q38_cuda_gu_smem(int major, size_t max_block, size_t original) {
    const int enabled = q38_cuda_auto() && original == 3 * Q38_PANEL_STAGE && max_block >= 6 * Q38_PANEL_STAGE;
    return q38_cuda_hcm(major) && q38_cuda_option("COLI_CUDA_Q38_PANEL_PIPE", enabled) ?
           2 * Q38_PANEL_STAGE : original;
}
/* The automatic two-stage plan means that a pair of three-stage
 * panels fits on this SM. Pipeline those three stages on both products.
 * An explicit two-stage request keeps its original memory footprint. */
static inline int q38_cuda_panel_deep(size_t original, size_t plan) {
    return original == 3 * Q38_PANEL_STAGE && plan == 2 * Q38_PANEL_STAGE &&
           !getenv("COLI_CUDA_Q38_PANEL_PIPE");
}
static inline int q38_cuda_panel_capacity(int gu, size_t free_halves, int want) {
    if (want < 1 || free_halves < Q38_PANEL_PREFIX) return 0;
    const size_t elements = (gu ? 2 : 1) * Q38_PANEL_I * Q38_PANEL_D;
    const size_t fit = (free_halves - Q38_PANEL_PREFIX) / elements;
    if (want > 512) want = 512;
    return fit < (size_t)want ? (int)fit : want;
}

/* The native matrix product and the HC pair must use the same K cuts.
 * The last cut may be shorter. In particular SM count affects grouping,
 * never the choice of GGUF decoder or the order of the partial sums. */
typedef struct { int parts, width; } Q38HcmSplit;
static inline Q38HcmSplit q38_hcm_split(int I, long long blocks, long long slots, int forced) {
    Q38HcmSplit result = {0, 0};
    if (I <= 0 || blocks <= 0) return result;
    long long n = forced;
    if (n <= 0) {
        n = slots / blocks;
        if (n > I / 512) n = I / 512;
        if (n > 8) n = 8;
        if (n < 1) n = 1;
    }
    const long long kc = ((I + n - 1) / n + 255) / 256 * 256;
    result.width = kc > I ? I : (int)kc;
    result.parts = (I - 1) / result.width + 1;
    return result;
}

/* Matrices repeated over 2048-row chunks of one layer. Do not spend the
 * loan on the vocabulary, on a one-off product or on arbitrary shapes. */
static inline int q38_cuda_dense_shape(int S, int I, int O) {
    return S == 2048 && ((I == 2560 && (O == 512 || O == 640 || O == 6144 || O == 10240 || O == 12288)) ||
                         ((I == 640 || I == 6144) && O == 2560) ||
                         (I == 10240 && O == 320) || (I == 320 && O == 10240));
}

/* Only complete 128 x 128 output tiles with one unsplit K pass.
 * Keep the short 320-term product on the eight-warp schedule. */
static inline int q38_cuda_dense_threads(int S, int I, int O, int tile, int parts, int width) {
    if (tile != 3 || parts != 1 || width != I || I % 32 || O % 128 ||
        O < 2560 || !q38_cuda_dense_shape(S, I, O)) return 0;
    return I >= 640 ? 128 : 256;
}

/* 80 blocks per cut instead of 24. Use the narrow tile if all
 * blocks fit in one wave with at least two blocks per SM on average. */
static inline int q38_cuda_hc_narrow(int sms, int active, int parts) {
    if (sms <= 0 || active < 2 || parts <= 0 || parts > 8) return 0;
    return 80 * parts >= 2LL * sms && 80 * parts <= (long long)active * sms;
}

/* A partial chunk uses the same K cuts as its original 256-row HCM
 * tile. Cover at least half the SMs and keep the grid in one wave. */
static inline int q38_cuda_hc_partial(int rows, int sms, int active, int parts) {
    if (rows <= 128 || rows >= 2048 || sms <= 0 || active < 2 || parts <= 0 || parts > 8) return 0;
    const int blocks = 5 * ((rows + 127) / 128) * parts;
    return 2 * blocks >= sms && blocks <= (long long)active * sms;
}

static inline int q38_cuda_hc_narrow_on(void) {
    return !getenv("COLI_CUDA_HCM_TILE") && q38_cuda_option("COLI_CUDA_Q38_HC_NARROW", q38_cuda_auto());
}

/* An entire 320 x 10240 matrix of decoded half weights must fit
 * between consecutive row tiles to benefit from the ordinary order.
 * Smaller L2 caches can reuse a column tile across four row tiles. */
static inline int q38_cuda_hc_local(int major, int l2_bytes) {
    return q38_cuda_hcm(major) && l2_bytes > 0 && l2_bytes < 320 * 10240 * 2;
}
static inline int q38_cuda_hc_local_on(int major, int l2_bytes) {
    return q38_cuda_option("COLI_CUDA_Q38_HC_LOCAL", q38_cuda_auto() && q38_cuda_hc_local(major, l2_bytes));
}

/* Only the measured cuBLASLt paths can replace the native MMA. A missing
 * algorithm, a different split or an untested device keeps native HCM. */
static inline int q38_cuda_lt_shape(int t, int I, int O, int parts, int width) {
    if ((long long)parts * width != I) return 0;
    return (parts == 1 && I == 2560 && ((t == 14 && (O == 6144 || O == 12288)) || (t == 8 && O == 10240))) ||
           (parts == 1 && I == 6144 && O == 2560 && (t == 8 || t == 14)) ||
           (parts == 1 && I == 640 && O == 2560 && t == 8) ||
           (parts == 4 && I == 10240 && O == 320 && t == 8);
}

/* Algorithm numbers are specific to both the library build and the SM.
 * The native dot is always the fallback, including for a new library. */
static inline int q38_cuda_lt_arch(int major, int minor, size_t version) {
    if (q38_cuda_sm80(major, minor) && version == 120900) return 80;
    if (q38_cuda_hcm(major) && major == 8 && minor == 6 && version == 120901) return 86;
    if (q38_cuda_hcm(major) && major == 12 && minor == 0 && version == 130101) return 120;
    return 0;
}

static inline int q38_cuda_lt_algo(int sm, int I, int O, int parts,
                                   int id, int tile, int stages, int split) {
    if (split != 1) return 0;
    if (sm == 80) {
        const int expected = parts == 4 || (I == 640 && O == 2560) ? 6 : 21;
        return tile == 20 && stages == 11 && id == expected;
    }
    if (sm == 120) {
        if (id != 21) return 0;
        if (parts == 4 && I == 10240 && O == 320) return tile == 19 && stages == 10;
        if (parts != 1) return 0;
        if (O == 2560 && (I == 6144 || I == 640)) return tile == 23 && stages == 9;
        if (I != 2560) return 0;
        if (O == 6144 || O == 10240) return tile == 20 && stages == 10;
        if (O == 12288) return tile == 20 && stages == 11;
        if (O == 1280) return tile == 20 && stages == 10;
        if (O == 512) return tile == 17 && stages == 12;
        if (O == 640) return tile == 17 && stages == 16;
        return 0;
    }
    if (sm != 86) return 0;
    if (parts == 4 && I == 10240 && O == 320)
        return id == 21 && tile == 19 && stages == 10;
    if (parts != 1) return 0;
    if (I == 2560 && O == 10240) return id == 21 && tile == 24 && stages == 9;
    if (I == 2560 && O == 512) return id == 21 && tile == 20 && stages == 10;
    if ((I == 6144 && O == 2560) || (I == 2560 && O == 640))
        return id == 21 && tile == 20 && stages == 11;
    if ((I == 2560 && (O == 6144 || O == 12288)) || (I == 640 && O == 2560))
        return id == 5 && tile == 20 && stages == 7;
    return 0;
}
#endif
