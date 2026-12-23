/* Qwen3.8 grouped prefill. The cache borrows the unused expert buffer
 * for one dense pass. Only the main stream extends the cache. A parallel
 * Z projection reads a previously cached entry and joins before reuse.
 * Store exactly the fragments hcm_dec would have produced. Native HCM
 * consumes these as F16 with the original K cuts and reduction. */
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
#include <new>
struct Q38LtPlan;
#if defined(COLI_Q38_LT)
#include <cublasLt.h>

struct Q38LtPlan {
    int I, O, parts;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t w, x, y;
    cublasLtMatmulAlgo_t algo;
    bool ready;

    bool init(cublasLtHandle_t handle, int sm, int in, int out, int ns) {
        I = in; O = out; parts = ns;
        constexpr int S = 2048;
        const int kc = I / ns;
        const cublasOperation_t trans = CUBLAS_OP_T;
        if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) ||
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof trans) ||
            cublasLtMatrixLayoutCreate(&w, CUDA_R_16F, kc, O, I) ||
            cublasLtMatrixLayoutCreate(&x, CUDA_R_16F, kc, S, I) ||
            cublasLtMatrixLayoutCreate(&y, CUDA_R_32F, O, S, O)) return false;
        // The four HC partial sums are independent matrices. Both the
        // fused activation and hcm_sum_k add them in the same order.
        if (ns > 1) for (auto layout : {w, x, y}) {
            const int64_t stride = layout == y ? S * O : kc;
            if (cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &ns, sizeof ns) ||
                cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof stride))
                return false;
        }
        cublasLtMatmulPreference_t pref;
        if (cublasLtMatmulPreferenceCreate(&pref)) return false;
        cublasLtMatmulHeuristicResult_t res[16];
        int n = 0;
        const auto status = cublasLtMatmulAlgoGetHeuristic(handle, op, w, x, y, y, pref, 16, res, &n);
        cublasLtMatmulPreferenceDestroy(pref);
        if (status) return false;
        for (int j = 0; j < n; ++j) {
            if (res[j].state || res[j].workspaceSize) continue;
            const auto &a = res[j].algo;
            int id, tile, stages, split;
            size_t bytes;
            if (cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof id, &bytes) ||
                cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof tile, &bytes) ||
                cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof stages, &bytes) ||
                cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof split, &bytes))
                continue;
            // No internal split or alternate K traversal. Do not select
            // merely by speed: other algorithms round differently.
            if (!q38_cuda_lt_algo(sm, I, O, ns, id, tile, stages, split)) continue;
            algo = a;
            return true;
        }
        return false;
    }

    // Keep the full-chunk layouts intact for the next chunk and the
    // parallel Z pass. Only unsplit products can use these shorter views.
    cublasLtMatrixLayout_t short_x, short_y;
    int short_rows;

    bool resize(int rows) {
        if (parts != 1 || rows <= 128 || rows >= 2048) return false;
        if (short_rows == rows) return true;
        short_rows = 0;
        if (!short_x && cublasLtMatrixLayoutCreate(&short_x, CUDA_R_16F, I, rows, I)) return false;
        if (!short_y && cublasLtMatrixLayoutCreate(&short_y, CUDA_R_32F, O, rows, O)) return false;
        const uint64_t n = rows;
        if (cublasLtMatrixLayoutSetAttribute(short_x, CUBLASLT_MATRIX_LAYOUT_COLS, &n, sizeof n) ||
            cublasLtMatrixLayoutSetAttribute(short_y, CUBLASLT_MATRIX_LAYOUT_COLS, &n, sizeof n)) return false;
        short_rows = rows;
        return true;
    }

    ~Q38LtPlan() {
        if (short_x) cublasLtMatrixLayoutDestroy(short_x);
        if (short_y) cublasLtMatrixLayoutDestroy(short_y);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (op) cublasLtMatmulDescDestroy(op);
    }
};

#endif

struct Q38DenseCache {
    // The shared expert can add two weight panels to the same pass
    // that caches the attention and router projections.
    static constexpr int dense_slots = 12, paired_slots = dense_slots + 2;
    struct Entry {
        const void *key;
        int fmt, I, O, rw;
        const __half *value;
    } weights[paired_slots], z;
    Q38LtPlan *z_plan;  // null for a native cached product
    cudaStream_t stream;
    __half *next;
    size_t left;
    int used, slots, hc_blocks, hc_partial_blocks;
    unsigned long long decoded, products, z_products;

#if defined(COLI_Q38_LT)
    cublasLtHandle_t handle;
    Q38LtPlan plans[9];
    int count, sm;

    Q38LtPlan *plan(int I, int O, int parts) {
        if (!handle) return nullptr;
        for (int i = 0; i < count; ++i) {
            auto &p = plans[i];
            if (p.I == I && p.O == O && p.parts == parts) return &p;
        }
        if (count >= (int)(sizeof plans / sizeof *plans)) return nullptr;
        Q38LtPlan &p = plans[count++];
        p.ready = p.init(handle, sm, I, O, parts);
        return &p;
    }

    // Load the selected kernels before accepting a request. The input, weight
    // and output matrices all fit in the already allocated MoE row buffer.
    // Nothing from this initialization counts as a cached weight.
    void preload(__half *buffer, size_t capacity, cudaStream_t st) {
        constexpr int S = 2048;
        const int shapes[][3] = {{2560, 6144, 1}, {2560, 10240, 1}, {2560, 12288, 1},
                                 {6144, 2560, 1}, {10240, 320, 4}, {2560, 512, 1},
                                 {2560, 640, 1}, {640, 2560, 1}, {2560, 1280, 1}};
        const float one = 1.f, zero = 0.f;
        for (const auto &shape : shapes) {
            const int I = shape[0], O = shape[1], ns = shape[2];
            if (O == 1280 && sm != 120) continue;
            const size_t nw = (size_t)I * O, nx = (size_t)S * I, ny = (size_t)S * O * ns;
            if (nw + nx + 2 * ny > capacity) continue;
            Q38LtPlan *p = plan(I, O, ns);
            if (!p || !p->ready) continue;
            float *out = reinterpret_cast<float *>(buffer + nw + nx);
            if (cudaMemsetAsync(buffer, 0, (nw + nx) * sizeof(*buffer), st) != cudaSuccess ||
                cublasLtMatmul(handle, p->op, &one, buffer, p->w, buffer + nw, p->x,
                              &zero, out, p->y, out, p->y, &p->algo, nullptr, 0, st))
                p->ready = false;
        }
    }

    ~Q38DenseCache() {
        if (handle) cublasLtDestroy(handle);
    }
#endif
};

template<int T>
__global__ static void q38_dense_weights_k(const bd_u32 *__restrict__ w, uint4 *__restrict__ out,
                                           int rw, int I, int O, const bd_u32 *lut) {
    COLI_PDL_WAIT();
#if HCM_BODY
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = t / (I / 16);
    if (row >= O) return;
    const int k = t % (I / 16) * 16;
    HcmRaw a = {};
    bd_u32 h[8];
    hcm_fetch<T>(a, w + (size_t)row * rw, k);
    hcm_dec<T>(a, k, h, lut);
    out[2*t]     = make_uint4(h[0], h[1], h[2], h[3]);
    out[2*t + 1] = make_uint4(h[4], h[5], h[6], h[7]);
#endif
}

#if defined(COLI_Q38_LT)
// The signed codes are exact in half precision. Apply the row scale
// only after the complete FP32 dot, as in hcg_tile<1,1>.
__global__ static void q38_lt_codes_k(const int8_t *__restrict__ src, __half *__restrict__ dst) {
    COLI_PDL_WAIT();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = __int2half_rn((int)src[i]);
}

__global__ static void q38_lt_scale_k(float4 *__restrict__ y, const float4 *__restrict__ scale, int width) {
    COLI_PDL_WAIT();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 a = y[i], b = scale[i % width];
    y[i] = make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

#endif

/* A 320-column HC projection leaves half of a 128-column edge tile
 * unused. The dense cache already holds both operands in half precision.
 * Five 64-column tiles need no padding. Keep the original K cuts and
 * the two ordered MMA instructions per 32 values, including the last cut. */
static constexpr int Q38_HC_STAGE = (128 + 64) * 64;
template<bool Partial>
__device__ __forceinline__ void q38_hc_down_tile(float *__restrict__ y, const __half *__restrict__ x,
                                                 const __half *__restrict__ w, int kc, int S) {
#if HCM_BODY
    constexpr int I = 10240, O = 320;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    // A full grid has 16 row tiles and at most eight K cuts. When reordered,
    // adjacent blocks cover different cuts of the same output tile.
    // Keep each partial in its original plane for the ordered sum.
    const bool cuts_first = !Partial && gridDim.z == 2048 / 128;
    const int m0 = (cuts_first ? blockIdx.z : blockIdx.y) * 128;
    const int n0 = (cuts_first ? blockIdx.y : blockIdx.x) * 64;
    const int part = cuts_first ? blockIdx.x : blockIdx.z;
    const int k0 = part * kc, nk = min(I - k0, kc) / 32;
    const int mr = (warp % 2) * 64, nr = (warp / 2) * 32;
    const int ar = lane & 15, ac = lane >> 4, br = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    extern __shared__ __align__(128) unsigned char storage[];
    const unsigned base = (unsigned)__cvta_generic_to_shared(storage);
    const __half *xp[4], *wp[2];
    unsigned xd[4], wd[2];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const int row = t / 4 + a * 32;
        // All lanes participate in the copies and barriers. Unused rows
        // read the tile's first row and skip their final stores.
        const int from = Partial && m0 + row >= S ? m0 : m0 + row;
        xp[a] = x + from * I + k0 + (t & 3) * 8;
        xd[a] = base + hcm_swz(row, t & 3);
        if (a < 2) {
            wp[a] = w + (n0 + row) * I + k0 + (t & 3) * 8;
            wd[a] = base + 128 * 64 + hcm_swz(row, t & 3);
        }
    }
    auto copy = [&](int k) {
        const int ofs = (k & 1) * Q38_HC_STAGE;
        if (k < nk) {
#pragma unroll
            for (int a = 0; a < 4; ++a)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(xd[a] + ofs), "l"(xp[a] + k * 32));
#pragma unroll
            for (int a = 0; a < 2; ++a)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(wd[a] + ofs), "l"(wp[a] + k * 32));
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[4][4][4] = {};
    copy(0);
#pragma unroll 1
    for (int k = 0; k < nk; ++k) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        copy(k + 1);
        const unsigned ofs = base + (k & 1) * Q38_HC_STAGE;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned a[4], b[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j)
                hcm_ldm4(b[j], ofs + 128 * 64 + hcm_swz(nr + j * 16 + br, kk * 2 + bc));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                hcm_ldm4(a, ofs + hcm_swz(mr + i * 16 + ar, kk * 2 + ac));
#pragma unroll
                for (int j = 0; j < 4; ++j) hcm_mma(acc[i][j], a, b[j / 2][2 * (j % 2)], b[j / 2][2 * (j % 2) + 1]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = m0 + mr + i * 16 + 8 * q + (lane >> 2);
                if (Partial && r >= S) continue;
                const int c = n0 + nr + j * 8 + 2 * (lane & 3);
                const int idx = ((part * S + r) * O + c) / 2;
                reinterpret_cast<float2 *>(y)[idx] = make_float2(acc[i][j][2 * q], acc[i][j][2 * q + 1]);
            }
#endif
}

__global__ static void __launch_bounds__(128)
    q38_hc_down_k(float *__restrict__ y, const __half *__restrict__ x, const __half *__restrict__ w, int kc) {
    COLI_PDL_WAIT();
    q38_hc_down_tile<false>(y, x, w, kc, 2048);
}
__global__ static void __launch_bounds__(128)
    q38_hc_partial_k(float *__restrict__ y, const __half *__restrict__ x, const __half *__restrict__ w, int kc, int rows) {
    COLI_PDL_WAIT();
    q38_hc_down_tile<true>(y, x, w, kc, rows);
}

static void q38_cache_destroy(Q38DenseCache *p) {
    if (p) {
        fprintf(stderr, "[chain] dense cache: %llu products, %llu decodes, %llu parallel Z\n", p->products, p->decoded, p->z_products);
        delete p;
    }
}

extern "C" int coli_cuda_dense_cache(int device, void *stream, void *data, size_t bytes) {
    DeviceContext *ctx = find_ctx(device);
    if (!ctx) return 0;
    Q38DenseCache *p = ctx->dense_cache;
    if (data && (!q38_cuda_hcm(ctx->compute_major) || !bytes || ((uintptr_t)data & 15u))) return 0;
    if (!p) {
        if (!data) return 0;
        p = new(std::nothrow) Q38DenseCache{};
        if (!p) return 0;
        ctx->dense_cache = p;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&p->hc_blocks, q38_hc_down_k, 128, 2 * Q38_HC_STAGE) != cudaSuccess) {
            (void)cudaGetLastError();
            p->hc_blocks = 0;
        }
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&p->hc_partial_blocks, q38_hc_partial_k, 128, 2 * Q38_HC_STAGE) != cudaSuccess) {
            (void)cudaGetLastError();
            p->hc_partial_blocks = 0;
        }
#if defined(COLI_Q38_LT)
        // A missing library plan never disables the native cache.
        p->sm = q38_cuda_lt_arch(ctx->compute_major, ctx->compute_minor, cublasLtGetVersion());
        if (p->sm) {
            cublasLtHandle_t handle = nullptr;
            if (cublasLtCreate(&handle) == CUBLAS_STATUS_SUCCESS) {
                p->handle = handle;
                p->preload(static_cast<__half *>(data), bytes / sizeof(__half), (cudaStream_t)stream);
            }
        }
#endif
    }
    p->used = 0;
    p->slots = Q38DenseCache::dense_slots;
    p->z = {};
    p->z_plan = nullptr;
    p->next = static_cast<__half *>(data);
    p->left = bytes / sizeof(__half);
    p->stream = data ? (cudaStream_t)stream : nullptr;
    return data != nullptr;
}

/* Use backend formats in the key: row-scaled int8 (1) is distinct
 * from GGUF F16 (101). Never reinterpret an unrecognized type as Q6_K. */
static const __half *q38_dense_weights(DeviceContext *ctx, cudaStream_t st, const ColiCudaTensor *t) {
    Q38DenseCache *p = ctx->dense_cache;
    const int I = t->I, O = t->O, fmt = t->fmt, rw = fmt == 1 ? I / 4 : t->row_words;
    const bd_u32 *w = (const bd_u32 *)t->weights;
    if (!p || !p->next || p->stream != st || t->device != ctx->device || !w || ((uintptr_t)w & 15u) ||
        !q38_cuda_dense_shape(2048, I, O)) return nullptr;
    for (int i = 0; i < p->used; ++i) {
        const auto &e = p->weights[i];
        if (e.key == w && e.fmt == fmt && e.I == I && e.O == O && e.rw == rw) return e.value;
    }
    const size_t count = (size_t)I * O;
    if (fmt != 1 && !q38_cuda_tight_row(bd_file_row_bytes(fmt, I), rw)) return nullptr;
    if (fmt == 101) return reinterpret_cast<const __half *>(w);
    if (count > p->left || p->used >= p->slots) return nullptr;
    __half *cached = p->next;
#if defined(COLI_Q38_LT)
    if (fmt == 1) {
        if (!p->handle || I != 2560 || (O != 512 && O != 640)) return nullptr;
        coli_launch(q38_lt_codes_k, (unsigned)(count / 256), 256, 0, st, (const int8_t *)w, cached);
    } else
#endif
    {
        const int tt = hcm_type(fmt, I);
        const bd_u32 *lut = q38_cuda_grid(tt) ? bd_table(ctx) : nullptr;
        if (q38_cuda_grid(tt) && !lut) return nullptr;
        uint4 *out = reinterpret_cast<uint4 *>(cached);
        const unsigned blocks = (unsigned)((count / 16 + 255) / 256);
#define Q38_CACHE(T) case T: coli_launch(q38_dense_weights_k<T>, blocks, 256, 0, st, w, out, rw, I, O, lut); break;
        switch (tt) {
            Q38_HCM_DENSE_TYPES(Q38_CACHE)
            default: return nullptr;
        }
#undef Q38_CACHE
    }
    p->weights[p->used++] = {w, fmt, I, O, rw, cached};
    p->next += count;
    p->left -= count;
    p->decoded++;
    return cached;
}

#if defined(COLI_Q38_LT)
static bool q38_lt_product(Q38DenseCache *p, cudaStream_t st, Q38LtPlan *plan, const __half *cached,
                           const __half *x, float *y, bool partial = false) {
    const float one = 1.f, zero = 0.f;
    const auto lx = partial ? plan->short_x : plan->x, ly = partial ? plan->short_y : plan->y;
    if (cublasLtMatmul(p->handle, plan->op, &one, cached, plan->w, x, lx, &zero, y, ly,
                       y, ly, &plan->algo, nullptr, 0, st)) return false;
    p->products++;
    return true;
}

/* Shared expert: the adjacent 640-row panels make one 1280-row
 * product. Keep each dot intact and use the native SwiGLU epilogue. */
__global__ static void q38_lt_glu_k(const float4 *__restrict__ product, float4 *__restrict__ y) {
    COLI_PDL_WAIT();
    constexpr int width = 640 / 4;
    const int t = blockIdx.x * blockDim.x + threadIdx.x, i = t + (t / width) * width;
    const float4 g = product[i], u = product[i + width];
    y[t] = make_float4(hcg_epi_glu({}, g.x, u.x), hcg_epi_glu({}, g.y, u.y),
                       hcg_epi_glu({}, g.z, u.z), hcg_epi_glu({}, g.w, u.w));
}

/* Row-scaled int8. Use the same saturating half conversion as the reference
 * on the float input. The scratch immediately following the cached weights
 * is free again before the next projection on this stream. */
static bool q38_lt_i8(DeviceContext *ctx, cudaStream_t st, const ColiCudaTensor *t, const float *x, float *y, int S) {
    Q38DenseCache *p = ctx->dense_cache;
    const int I = t->I, O = t->O;
    if (!p || !p->next || p->stream != st || S != 2048 || t->fmt != 1 || I != 2560 ||
        (O != 512 && O != 640) || !t->weights || !t->scales || x == y ||
        (((uintptr_t)x | (uintptr_t)y | (uintptr_t)t->scales) & 15u)) return false;
    Q38LtPlan *plan = p->plan(I, O, 1);
    if (!plan || !plan->ready) return false;
    const __half *weights = q38_dense_weights(ctx, st, t);
    if (!weights || (size_t)I * S > p->left) return false;
    __half *xh = p->next;
    hcm_half_k<<<S * I / 1024, 256, 0, st>>>((const float4 *)x, (uint2 *)xh, (long long)S * I / 4);
    if (!q38_lt_product(p, st, plan, weights, xh, y)) return false;
    coli_launch(q38_lt_scale_k, (unsigned)(S * O / 1024), 256, 0, st, (float4 *)y,
                (const float4 *)t->scales, O / 4);
    return true;
}
#endif

/* Check the native fallback before a fused operation updates its input.
 * The 64x128 and 128x128 tiles fit the default shared memory allocation. */
static bool q38_dense_tile_ok(DeviceContext *ctx, int tile) {
    if (tile == 3) return q38_smem_ok(ctx, (const void *)hcm_dense_k<1, 256, 128, false>, HcmTile<256, 128>::SMEM);
    if (tile == 2) return q38_smem_ok(ctx, (const void *)hcm_dense_k<1, 128, 256, false>, HcmTile<128, 256>::SMEM);
    return tile == 1 || tile == 4;
}

/* Cached half weights need no decoding through registers. Stage matching
 * tiles of both inputs together, preserving HCM's K traversal. */
template<int NT, bool GLU = false>
__global__ static void __launch_bounds__(NT) q38_dense_half_k(float *__restrict__ out,
        const __half *__restrict__ x, const __half *__restrict__ w, int I, int O,
        const __half *__restrict__ up) {
    COLI_PDL_WAIT();
#if HCM_BODY
    constexpr int BM = 128, BN = 128, Depth = 3;
    constexpr int MT = BM / 64, NC = NT / (32 * MT), WN = BN / NC, NJ = WN / 8;
    constexpr int Rows = NT / 4, Stage = (BM + BN) * 64;
    static_assert(NT == 128 || NT == 256, "one half tile per block");
    extern __shared__ __align__(128) unsigned char dense_smem[];
    const unsigned sm = (unsigned)__cvta_generic_to_shared(dense_smem);
    // Four consecutive CTAs work on the same weight tile. Grouping
    // activation rows keeps that tile hot across the long K traversal.
    constexpr int stripe = NT == 128 ? 4 : 1;
    const int m = (blockIdx.y * stripe + blockIdx.x % stripe) * BM;
    const int n = (blockIdx.x / stripe) * BN;
    const int t = threadIdx.x, row = t / 4, col = t % 4;
    const int lane = t & 31, warp = t / 32, wr = warp % MT, wc = warp / MT;
    const int ar = lane & 15, ac = lane >> 4;
    const int br = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    const int blocks = I / 32;
    // The row step is a multiple of 16 for both block sizes.
    // Interleave gate and up fragments in shared memory. Each pair of
    // adjacent eight-column MMA results then belongs to the same output.
    const __half *panel = GLU && (row & 8) ? up : w;
    const int col0 = GLU ? n / 2 + (row / 16) * 8 + row % 8 : n + row;
    auto load = [&](int slot, int k) {
        const unsigned dst = sm + slot * Stage + hcm_swz(row, col);
        if (k < blocks) {
            #pragma unroll
            for (int a = 0; a < BM; a += Rows)
                hcm_cp16(dst + a * 64, x + (m + row + a) * I + k * 32 + col * 8, true);
            #pragma unroll
            for (int b = 0; b < BN; b += Rows)
                hcm_cp16(dst + (BM + b) * 64, panel + (col0 + (GLU ? b / 2 : b)) * I + k * 32 + col * 8, true);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[4][NJ][4] = {};
    #pragma unroll
    for (int d = 0; d < Depth - 1; d++) load(d, d);
    if constexpr (NT == 128) {
        // Carry the first 16 terms across the shared-memory barrier.
        // While the next stage is loading, finish the previous one in
        // registers. Each accumulator still visits K in the same order.
        bd_u32 a[2][4][4], b[2][NJ / 2][4];
        auto pull = [&](int k, int kk) {
            const unsigned xs = sm + (k % Depth) * Stage, ws = xs + BM * 64;
            #pragma unroll
            for (int j = 0; j < NJ / 2; j++)
                hcm_ldm4(b[kk][j], ws + hcm_swz(wc * WN + 16 * j + br, 2 * kk + bc));
            #pragma unroll
            for (int i = 0; i < 4; i++)
                hcm_ldm4(a[kk][i], xs + hcm_swz(wr * 64 + i * 16 + ar, 2 * kk + ac));
        };
        auto mul = [&](int kk) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                #pragma unroll
                for (int j = 0; j < NJ; j++)
                    hcm_mma(acc[i][j], a[kk][i], b[kk][j >> 1][2 * (j & 1)], b[kk][j >> 1][2 * (j & 1) + 1]);
            }
        };
        auto ready = [&]() {
            asm volatile("cp.async.wait_group %0;" :: "n"(Depth - 2) : "memory");
            __syncthreads();
        };
        ready();
        pull(0, 0);
        #pragma unroll Depth
        for (int k = 0; k < blocks - 1; k++) {
            load((k + Depth - 1) % Depth, k + Depth - 1);
            pull(k, 1);
            mul(0);
            ready();
            pull(k + 1, 0);
            mul(1);
        }
        pull(blocks - 1, 1);
        mul(0);
        mul(1);
    } else {
        #pragma unroll 1
        for (int k = 0; k < blocks; ++k) {
            asm volatile("cp.async.wait_group %0;" :: "n"(Depth - 2) : "memory");
            __syncthreads();
            // The block has retired every read of the oldest stage.
            load((k + Depth - 1) % Depth, k + Depth - 1);
            const unsigned xs = sm + (k % Depth) * Stage, ws = xs + BM * 64;
            bd_u32 a[2][4], b[2][NJ / 2][4];
            #pragma unroll
            for (int j = 0; j < NJ / 2; j++) hcm_ldm4(b[0][j], ws + hcm_swz(wc * WN + 16 * j + br, bc));
            hcm_ldm4(a[0], xs + hcm_swz(wr * 64 + ar, ac));
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                const int z = q >> 2, i = q & 3;
                if (q < 7) hcm_ldm4(a[(q + 1) & 1], xs + hcm_swz(wr * 64 + ((q + 1) & 3) * 16 + ar, 2 * ((q + 1) >> 2) + ac));
                if (!q) {
                    #pragma unroll
                    for (int j = 0; j < NJ / 2; j++) hcm_ldm4(b[1][j], ws + hcm_swz(wc * WN + 16 * j + br, bc + 2));
                }
                #pragma unroll
                for (int j = 0; j < NJ; j++)
                    hcm_mma(acc[i][j], a[q & 1], b[z][j >> 1][2 * (j & 1)], b[z][j >> 1][2 * (j & 1) + 1]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int r = m + wr * 64 + i * 16 + (lane >> 2);
        #pragma unroll
        for (int j = 0; j < NJ; j += (GLU ? 2 : 1)) {
            const int off = n + wc * WN + 8 * j;
            float *p = out + r * O + (GLU ? off / 2 : off) + 2 * col;
            #pragma unroll
            for (int e = 0; e < 4; e += 2) {
                float a0 = acc[i][j][e], a1 = acc[i][j][e + 1];
                if constexpr (GLU) {
                    a0 = hcg_epi_glu({}, a0, acc[i][j + 1][e]);
                    a1 = hcg_epi_glu({}, a1, acc[i][j + 1][e + 1]);
                }
                *reinterpret_cast<float2 *>(p + 4 * e * O) = make_float2(a0, a1);
            }
        }
    }
#else
    (void)up; (void)out; (void)x; (void)w; (void)I; (void)O;
#endif
}

/* Both streams use the same tiled product, including the original K order.
 * The caller has already checked shared memory and supplied the weights. */
static void q38_native_product(cudaStream_t st, const __half *cached, const __half *x, float *y,
                               int S, int I, int O, int tile, Q38HcmSplit cut) {
    const int nt = q38_cuda_dense_threads(S, I, O, tile, cut.parts, cut.width);
    if (nt && !(((uintptr_t)x | (uintptr_t)cached | (uintptr_t)y) & 15u) &&
        !getenv("COLI_CUDA_HCM_TILE") && !getenv("COLI_CUDA_HCM_SPLIT") && q38_cuda_auto()) {
        constexpr int bytes = 3 * (128 + 128) * 64;
        if (nt == 128)
            coli_launch(q38_dense_half_k<128>, dim3(4 * (O / 128), S / (4 * 128)), 128, bytes, st, y, x, cached, I, O, (const __half *)nullptr);
        else
            coli_launch(q38_dense_half_k<256>, dim3(O / 128, S / 128), 256, bytes, st, y, x, cached, I, O, (const __half *)nullptr);
        return;
    }
    const bd_u32 *w = reinterpret_cast<const bd_u32 *>(cached);
    // hcm_dec<1> passes these exact 16-bit words through to the same MMA.
#define Q38_NATIVE(BM, BN) hcm_launch<1, BM, BN>(dim3((O + BN - 1) / BN, (S + BM - 1) / BM, cut.parts), \
                                                 st, y, x, w, I / 2, S, I, O, cut.width)
    if (tile == 3) Q38_NATIVE(256, 128);
    else if (tile == 2) Q38_NATIVE(128, 256);
    else if (tile == 4) Q38_NATIVE(64, 128);
    else Q38_NATIVE(128, 128);
#undef Q38_NATIVE
}

/* A native shared expert consumes two separate FP16 panels. Keep the
 * single K pass and the ordinary fused epilogue.
 * The verified library plan additionally requires adjacent weights and
 * room for its intermediate product. Neither is needed by native CUDA. */
static bool q38_cached_glu(DeviceContext *ctx, cudaStream_t st, const ColiCudaTensor *g, const ColiCudaTensor *u,
                           const __half *x, float *y, int S) {
    constexpr int I = 2560, O = 640, count = I * O;
    Q38DenseCache *p = ctx->dense_cache;
    if (!p || !p->next || p->stream != st || S != 2048 || ((uintptr_t)y & 15u) ||
        g->fmt <= 101 || u->fmt != g->fmt || g->I != I || g->O != O || u->I != I || u->O != O ||
        u->row_words != g->row_words || g->device != ctx->device || u->device != ctx->device ||
        !g->weights || !u->weights || (((uintptr_t)g->weights | (uintptr_t)u->weights) & 15u)) return false;
    // A cold pair must fit together. A warm pair still works with zero
    // space left, including when gate and up are requested in reverse.
    if (p->left < 2 * count || p->used + 2 > Q38DenseCache::paired_slots) {
        bool have_g = false, have_u = false;
        for (int i = 0; i < p->used; ++i) {
            const auto &e = p->weights[i];
            if (e.fmt != g->fmt || e.I != I || e.O != O || e.rw != g->row_words) continue;
            have_g |= e.key == g->weights;
            have_u |= e.key == u->weights;
        }
        if (!have_g || !have_u) return false;
    }
    p->slots = Q38DenseCache::paired_slots;
    const __half *gate = q38_dense_weights(ctx, st, g);
    const __half *up = gate ? q38_dense_weights(ctx, st, u) : nullptr;
    if (!up) return false;
#if defined(COLI_Q38_LT)
    if (p->sm == 120 && p->handle && up == gate + count && p->left >= (size_t)S * 4 * O) {
        Q38LtPlan *plan = p->plan(I, 2 * O, 1);
        // Borrow the unused tail on this stream without adding a cache entry.
        float *product = reinterpret_cast<float *>(p->next);
        if (plan && plan->ready && q38_lt_product(p, st, plan, gate, x, product)) {
            coli_launch(q38_lt_glu_k, (unsigned)(S * O / 1024), 256, 0, st, (const float4 *)product, (float4 *)y);
            return true;
        }
    }
#endif
    if (!(((uintptr_t)x | (uintptr_t)gate | (uintptr_t)up) & 15u) &&
        !getenv("COLI_CUDA_HCM_TILE") && !getenv("COLI_CUDA_HCM_SPLIT") && q38_cuda_auto()) {
        coli_launch(q38_dense_half_k<256, true>, dim3(2 * O / 128, S / 128), 256, 3 * (128 + 128) * 64,
                    st, y, x, gate, I, O, up);
        p->products++;
        return true;
    }
    if (!q38_smem_ok(ctx, (const void *)hcm_dense_k<1, 256, 128, true>, HcmTile<256, 128>::SMEM)) return false;
    hcm_launch<1, 256, 128, true>(dim3(2 * O / 128, S / 256, 1), st, y, x, (const bd_u32 *)gate,
                                  I / 2, S, I, O, I, (const bd_u32 *)up);
    p->products++;
    return true;
}

static bool q38_cached_gemm(DeviceContext *ctx, cudaStream_t st, const ColiCudaTensor *t, const __half *x,
                            float *y, int S, int tile, Q38HcmSplit cut) {
    Q38DenseCache *p = ctx->dense_cache;
    const int I = t->I, O = t->O;
    if (!p || !p->next || p->stream != st || t->fmt < 100 || t->fmt == 101) return false;
    if (S != 2048) {
        // A shorter pass may pay the entire unpack cost. Check the kernel
        // before borrowing any space or expanding the weights.
        if (S <= 128 || S > 2048 || tile != 3 || !q38_cuda_option("COLI_CUDA_Q38_STAGE_DENSE", q38_cuda_auto()))
            return false;
        if (I == 10240 && O == 320 && q38_cuda_hc_partial(S, ctx->sms, p->hc_partial_blocks, cut.parts) &&
            q38_cuda_hc_narrow_on()) {
            const __half *cached = q38_dense_weights(ctx, st, t);
            if (!cached) return false;
            coli_launch(q38_hc_partial_k, dim3(O / 64, (S + 127) / 128, cut.parts), 128, 2 * Q38_HC_STAGE, st,
                        y, x, cached, cut.width, S);
            p->products++;
            return true;
        }
#if defined(COLI_Q38_LT)
        if (p->sm == 86 && p->handle && t->fmt == 114 && cut.parts == 1 &&
            q38_cuda_lt_shape(t->fmt - 100, I, O, cut.parts, cut.width)) {
            Q38LtPlan *plan = p->plan(I, O, 1);
            if (!plan || !plan->ready || !plan->resize(S)) return false;
            const __half *cached = q38_dense_weights(ctx, st, t);
            return cached && q38_lt_product(p, st, plan, cached, x, y, true);
        }
#endif
        return false;
    }
    if (!q38_cuda_dense_shape(S, I, O) || !q38_dense_tile_ok(ctx, tile)) return false;
    const __half *cached = q38_dense_weights(ctx, st, t);
    if (!cached) return false;
    // A weight lookup alone cannot certify which product ran. Remember
    // only the full, unsplit Z projection during this layer's cache loan.
    const bool z = I == 2560 && O == 6144;
    if (z) {
        p->z = {};
        if (tile == 3 && cut.parts == 1 && cut.width == I)
            p->z = {t->weights, t->fmt, I, O, t->row_words, cached};
        p->z_plan = nullptr;
    }
#if defined(COLI_Q38_LT)
    if (p->handle && q38_cuda_lt_shape(t->fmt - 100, I, O, cut.parts, cut.width)) {
        Q38LtPlan *plan = p->plan(I, O, cut.parts);
        if (plan && plan->ready && q38_lt_product(p, st, plan, cached, x, y)) {
            if (z && p->z.value) p->z_plan = plan;
            return true;
        }
    }
#endif
    if (I == 10240 && O == 320 && tile == 3 && q38_cuda_hc_narrow(ctx->sms, p->hc_blocks, cut.parts) &&
        q38_cuda_hc_narrow_on()) {
        const bool cuts_first = (cut.parts == 4 || cut.parts == 7) && q38_cuda_auto();
        const dim3 grid = cuts_first ? dim3(cut.parts, O / 64, S / 128) : dim3(O / 64, S / 128, cut.parts);
        coli_launch(q38_hc_down_k, grid, 128, 2 * Q38_HC_STAGE, st, y, x, cached, cut.width);
        p->products++;
        return true;
    }
    q38_native_product(st, cached, x, y, S, I, O, tile, cut);
    p->products++;
    return true;
}
#else
static void q38_cache_destroy(Q38DenseCache *) {}
extern "C" int coli_cuda_dense_cache(int, void *, void *, size_t) { return 0; }
#endif

/* A repeated DeltaNet Z shares QKV's converted input. The first chunk
 * always runs on the main stream and populates the dense cache. Look up
 * the existing product only. The side stream must never extend the loan
 * or overwrite the shared half input. A null side stream is a dry run. */
extern "C" int coli_cuda_cached_dn_z(int device, void *main_st, void *side_st, ColiCudaTensor *t,
                                      const float *x, float *z) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    constexpr int S = 2048, I = 2560, O = 6144;
    DeviceContext *ctx = find_ctx(device);
    Q38DenseCache *p = ctx ? ctx->dense_cache : nullptr;
    if (!p || !ctx->concurrent_kernels || !p->next || p->stream != (cudaStream_t)main_st ||
        ctx->hcm_xh_st != p->stream || !ctx->hcm_xh || ctx->hcm_xh_x != x ||
        ctx->hcm_xh_S != S || ctx->hcm_xh_I != I || ctx->hcm_xh_cap < S * I * sizeof(__half) ||
        !t || t->device != device || t->I != I || t->O != O || !t->weights || !x || !z ||
        !p->z.value || p->z.key != t->weights || p->z.fmt != t->fmt || p->z.rw != t->row_words ||
        getenv("COLI_CUDA_HCM_SPLIT") || getenv("COLI_CUDA_HCM_TILE")) return 0;
    const auto *xh = static_cast<const __half *>(ctx->hcm_xh);
#if defined(COLI_Q38_LT)
    if (p->z_plan) {
        if (!p->handle || !p->z_plan->ready) return 0;
        if (!side_st) return 1;
        if (!q38_lt_product(p, (cudaStream_t)side_st, p->z_plan, p->z.value, xh, z)) return 0;
    } else
#endif
    {
        if (!side_st) return 1;
        q38_native_product((cudaStream_t)side_st, p->z.value, xh, z, S, I, O, 3, {1, I});
        if (cudaGetLastError() != cudaSuccess) return 0;
        p->products++;
    }
    p->z_products++;
    return 1;
#else
    (void)device; (void)main_st; (void)side_st; (void)t; (void)x; (void)z;
    return 0;
#endif
}

/* Qwen3.8 grouped HC, 2048 rows on SM80 and newer. The second projection
 * immediately consumes each group of four corresponding outputs. */
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* For each group of eight output columns a lane accumulates the
 * four gates in registers. Two warps cover each 64-row tile per
 * group. Each stage contains one 32-wide slice of both matrices. */
template<bool Local>
__global__ static void __launch_bounds__(256, 2)
    q38_hc_mix_k(float *__restrict__ out, const __half *__restrict__ x, const __half *__restrict__ w,
                 const float *__restrict__ hn, __half *__restrict__ dual, const float *__restrict__ norm,
                 const float *__restrict__ inv) {
    COLI_PDL_WAIT();
#if HCM_BODY
    constexpr int K = 320, H = 2560, W = 10240;
    constexpr int BM = 64, BN = 128, NT = 256, ST = Local ? 2 : 3, MR = 32;
    constexpr int MW = BM / MR, NW = NT / (MW * 32), NR = BN / NW, NI = MR / 16, NJ = NR / 8;
    constexpr int NX = BM * 4 / NT, NP = BN * 4 / NT, BS = (BM + BN) * 64;
    static_assert(MW * NW * 32 == NT && BM * 4 % NT == 0 && BN * 4 % NT == 0 && NR % 32 == 0 && MR % 16 == 0, "tile");
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    // A group of consecutive blocks reuses the same 128 weight
    // columns while reading disjoint rows of the four HC streams.
    constexpr int group = Local ? 4 : 1;
    const int m0 = (blockIdx.y * group + blockIdx.x % group) * BM;
    const int n0 = (blockIdx.x / group) * (BN / 4);
    const int pr = warp % MW, pc = warp / MW;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    const int d0 = n0 + pc * (NR / 4) + (lane & 3) * 2;
    const int r0 = m0 + pr * MR + (lane >> 2);
    extern __shared__ __align__(128) unsigned char storage[];
    unsigned base = (unsigned)__cvta_generic_to_shared(storage);
    const __half *xp[NX], *wp[NP];
    unsigned xd[NX], wd[NP];
#pragma unroll
    for (int a = 0; a < NX; ++a) {
        int r = t / 4 + a * (NT / 4);
        xp[a] = x + (m0 + r) * K + (t & 3) * 8;
        xd[a] = base + hcm_swz(r, t & 3);
    }
#pragma unroll
    for (int a = 0; a < NP; ++a) {
        int r = t / 4 + a * (NT / 4);
        int ri = n0 + (r / 32) * 8 + (r & 7) + (r / 8 % 4) * H;
        wp[a] = w + ri * K + (t & 3) * 8;
        wd[a] = base + BM * 64 + hcm_swz(r, t & 3);
    }
    auto copy = [&](int k) {
        const int ofs = k % ST * BS;
        if (k < K / 32) {
#pragma unroll
            for (int a = 0; a < NX; ++a)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(xd[a] + ofs), "l"(xp[a] + k * 32));
#pragma unroll
            for (int a = 0; a < NP; ++a)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(wd[a] + ofs), "l"(wp[a] + k * 32));
        }
        asm volatile("cp.async.commit_group;");
    };
    float2 hv[NI][2][NJ / 4][4];
    auto preload = [&]() {
#pragma unroll
        for (int i = 0; i < NI; ++i)
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int j = 0; j < NJ / 4; ++j)
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        int r = r0 + i * 16 + q * 8, d = d0 + j * 8;
                        hv[i][q][j][b] = __ldg(reinterpret_cast<const float2 *>(hn + r * W + d + b * H));
                    }
    };
#pragma unroll
    for (int a = 0; a < ST - 1; a++) copy(a);
    float acc[NI][NJ][4] = {};
#pragma unroll 10
    for (int k = 0; k < K / 32; k++) {
        asm volatile("cp.async.wait_group %0;" ::"n"(ST - 2) : "memory");
        __syncthreads();
        copy(k + ST - 1);
        const int ofs = base + (k % ST) * BS;
        if (k == 7) preload();
#pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            unsigned a[NI][4], b[NJ / 2][4];
#pragma unroll
            for (int j = 0; j < NJ / 2; j++)
                hcm_ldm4(b[j], ofs + BM * 64 + hcm_swz(pc * NR + j * 16 + bn, kk * 2 + bc));
#pragma unroll
            for (int i = 0; i < NI; i++) {
                hcm_ldm4(a[i], ofs + hcm_swz(pr * MR + i * 16 + ar, kk * 2 + ac));
#pragma unroll
                for (int j = 0; j < NJ; j++) hcm_mma(acc[i][j], a[i], b[j / 2][2 * (j % 2)], b[j / 2][2 * (j % 2) + 1]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < NI; ++i) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
#pragma unroll
            for (int j = 0; j < NJ / 4; ++j) {
                float u = 0, v = 0;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const float a = 1.f / (1.f + expf(-acc[i][4 * j + b][q * 2]));
                    const float b2 = 1.f / (1.f + expf(-acc[i][4 * j + b][q * 2 + 1]));
                    float2 act = hv[i][q][j][b];
                    {
                        const int r = r0 + 16 * i + 8 * q, d = d0 + j * 8;
                        const float scale = inv[r * 4 + b];
                        const float2 bias = __ldg(reinterpret_cast<const float2 *>(norm + d + b * H));
                        act.x = act.x * (1.f + bias.x) * scale;
                        act.y = act.y * (1.f + bias.y) * scale;
                    }
                    u += a * act.x;
                    v += b2 * act.y;
                }
                u /= 4.f;
                v /= 4.f;
                const int idx = (r0 + 16 * i + 8 * q) * H + d0 + j * 8;
                *reinterpret_cast<float2 *>(out + idx) = make_float2(u, v);
                *reinterpret_cast<__half2 *>(dual + idx) = __floats2half2_rn(u, v);
            }
        }
    }
#endif
}

/* Same left-to-right order as hcm_sum_k, then CC_EW_HC_LOW and
 * the input conversion for the subsequent projection. */
__global__ static void q38_hc_low_k(const float *__restrict__ part, __half *__restrict__ low, int parts) {
    COLI_PDL_WAIT();
#if HCM_BODY
    constexpr int n = 2048 * 320;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float a = part[i];
    for (int j = 1; j < parts; ++j) a += part[j * n + i];
    const float v = a / 4.f;
    low[i] = hcg_h(v * (1.f / (1.f + expf(-v))));
#endif
}

/* A dry run prepares the read-only caches before mutating hyper.
 * The main stream owns the input halves until all partial
 * products complete. Then it can use the same buffer for the output halves. */
extern "C" int coli_cuda_hc_mix_prompt(int device, void *stream, const CcHcPrompt *p, const float *hyper,
                                       const float *norm, float *hn, float *out, void *xh, int run) {
    constexpr int S = 2048, W = 10240, I = 320, H = W / 4;
    constexpr int BM = 64, BN = 128, NT = 256, ST = 3;
    constexpr int sm = (BM + BN) * 64 * ST;
    DeviceContext *ctx = find_ctx(device);
    cudaStream_t st = (cudaStream_t)stream;
    if (!ctx || !ctx->dense_cache || !ctx->dense_cache->next || ctx->dense_cache->stream != st ||
        ctx->hcm_xh_st != st || !xh || xh != ctx->hcm_xh || ctx->hcm_xh_cap < S * W * sizeof(__half) ||
        ctx->smem_optin < sm || !p->up || !p->down || !out || !hn || !norm || !hyper ||
        (((uintptr_t)out | (uintptr_t)norm | (uintptr_t)hyper) & 7u))
        return 0;
    const ColiCudaTensor *up = p->up, *down = p->down;
    // Keep hcm_gemm and hcmix's format boundaries. Q2_0 has no MIX tile.
    if (up->device != device || down->device != device || up->I != I || up->O != W || down->I != W || down->O != I ||
        up->fmt < 101 || up->fmt == 142 || down->fmt <= 101 || !up->weights || !down->weights)
        return 0;
    // Match hcm_gemm's default 2048x320 output grid, including the 128-row
    // fallback. The last K cut can be shorter than the others.
    const int tile = ctx->smem_optin >= (size_t)HcmTile<256, 128>::SMEM ? 3 : 1;
    const int blocks = ((I + 127) / 128) * (S / (tile == 3 ? 256 : 128));
    const Q38HcmSplit cut = q38_hcm_split(W, blocks, (long long)ctx->sms * (tile == 3 ? 1 : 2), 0);
    if (!run) {
        if (getenv("COLI_CUDA_HCM_SPLIT") || getenv("COLI_CUDA_HCM_TILE") || getenv("COLI_CUDA_BD_HCM") ||
            getenv("GQ_EXACT") || getenv("COLI_CUDA_BD_FLOAT") || getenv("COLI_CUDA_HCMIX") ||
            getenv("COLI_CUDA_HCMIX_DUAL_F16"))
            return 0;
        return q38_dense_tile_ok(ctx, tile) && q38_dense_weights(ctx, st, down) && q38_dense_weights(ctx, st, up);
    }
    const __half *w = q38_dense_weights(ctx, st, up);
    // The first 32 KiB of hn hold inverse RMS values. Up to eight
    // contiguous partial products fit before the rounded low projection.
    static_assert(4 + 8 * I + I / 2 <= W, "HC scratch");
    float *part = hn + 4 * S;
    __half *input = (__half *)xh;
    if (!w || !q38_cached_gemm(ctx, st, down, input, part, S, tile, cut)) return 0;
    __half *low = (__half *)(part + cut.parts * S * I);
    coli_launch(q38_hc_low_k, S * I / 256, 256, 0, st, (const float *)part, low, cut.parts);
    if (q38_cuda_hc_local_on(ctx->compute_major, ctx->l2_bytes)) {
        dim3 grid(4 * (W / BN), S / (4 * BM));
        coli_launch(q38_hc_mix_k<true>, grid, NT, 2 * (BM + BN) * 64, st, out, (const __half *)low, w, hyper, input, norm, (const float *)hn);
    } else {
        dim3 grid(W / BN, S / BM);
        coli_launch(q38_hc_mix_k<false>, grid, NT, sm, st, out, (const __half *)low, w, hyper, input, norm, (const float *)hn);
    }
    ctx->hcm_xh_x = out;
    ctx->hcm_xh_S = S;
    ctx->hcm_xh_I = H;
    return cuda_ok(cudaGetLastError(), "prompt HC pair");
}
#else
extern "C" int coli_cuda_hc_mix_prompt(int, void *, const CcHcPrompt *, const float *, const float *, float *, float *,
                                       void *, int) {
    return 0;
}
#endif
