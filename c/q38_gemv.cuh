/* CUDA, one decode row. Fetch whole GGUF rows in coalesced 16-byte
 * transactions while the activation is being quantized. No change to the
 * representation in VRAM or to the order in which the dots are summed. */
#ifndef COLI_Q38_GEMV_CUH
#define COLI_Q38_GEMV_CUH

template<int N, int NT>
__device__ __forceinline__ void q38_fetch_rows(uint4 *dst, const uint4 *src) {
    #pragma unroll
    for (int j = (int)threadIdx.x; j < N; j += NT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
        unsigned off = (unsigned)__cvta_generic_to_shared(dst + j);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(off), "l"(src + j) : "memory");
#else
        dst[j] = src[j];
#endif
    }
}

__device__ __forceinline__ void q38_fetch_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void q38_fetch_join() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
}

/* Each 34-byte Q8_0 block starts on either half of a word. When the
 * scale occupies the high half, a clamped shift by 32 selects the next
 * word. Both alignments use the same nine word loads. */
__device__ __forceinline__ float q38_q8_dot(const bd_u32 *w, int q, const int x[8], float dx, float sum) {
    const bd_u32 *block = w + q * 34 / 4;
    const int shift = (q & 1) * 16;
    bd_u32 prev = block[0];
    const float d = bd_h2f(prev >> shift);
    int dot = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const bd_u32 next = block[j + 1];
        dot = bd_dp4a((int)bd_fsrc(prev, next, shift + 16), x[j], dot);
        prev = next;
    }
    return bdi_upd_1(sum, dx, d, dot);
}

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ unsigned q38_pack_word(float4 v, float f) {
    unsigned word;
    auto code = [&](float val) { return max(-127, __float2int_rn(__fmul_rn(val, f))); };
    const int a = code(v.x), c = code(v.y), d = code(v.z), e = code(v.w);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Saturation at +127 is part of the packing instruction.
    unsigned pair;
    asm("cvt.pack.sat.s8.s32.b32 %0,%1,%2,0;" : "=r"(pair) : "r"(e), "r"(d));
    asm("cvt.pack.sat.s8.s32.b32 %0,%1,%2,%3;" : "=r"(word) : "r"(c), "r"(a), "r"(pair));
#else
    word = ((unsigned)min(127, a) & 255u) | (((unsigned)min(127, c) & 255u) << 8) |
              (((unsigned)min(127, d) & 255u) << 16) | ((unsigned)min(127, e) << 24);
#endif
    return word;
}

/* A 100 KiB SM can hold three 6144-wide Q8 tiles if
 * the activation has no padding. Swap the two 16-byte halves in
 * alternate groups of four blocks to spread the shared reads. */
__device__ __forceinline__ int q38_pair_offset(int b) {
    return 2 * b + ((b >> 2) & 1);
}
__device__ __forceinline__ void q38_quant_compact(const float *x, uint4 *q, float *dx) {
    const int b = threadIdx.x;
    if (b >= 6144 / 32) return;
    float4 v[8];
    float top = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float4 a = v[j] = reinterpret_cast<const float4 *>(x)[8 * b + j];
        top = fmaxf(top, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    }
    dx[b] = __fdiv_rn(top, 127.f);
    const float f = top > 0.f ? __fdiv_rn(127.f, top) : 0.f;
    unsigned w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = q38_pack_word(v[j], f);
    const int i = q38_pair_offset(b);
    q[i] = make_uint4(w[0], w[1], w[2], w[3]);
    q[i ^ 1] = make_uint4(w[4], w[5], w[6], w[7]);
}

/* Each lane owns half a 32-value activation block. In a long HC row
 * each half is contiguous. Q6_K also needs the two half sums, for
 * which the two lanes load alternating float4s. Both variants keep
 * identical scaling, clamping, and order of all subsequent dot products. */
template<bool Sums>
__device__ __forceinline__ float q38_quant_words(const float *x, int b, unsigned lane, unsigned mask,
                                                 unsigned (&word)[4], int (&sum)[2]) {
    float4 v[4];
    float m[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned h = Sums ? lane + 2 * j : 4 * lane + j;
        const float4 a = v[j] = reinterpret_cast<const float4 *>(x)[8 * b + h];
        m[j] = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    }
    // fmaxf(0, ...) also handles an all-NaN half just like bdx_quant_block.
    float top = fmaxf(0.f, fmaxf(fmaxf(m[0], m[2]), fmaxf(m[1], m[3])));
    top = fmaxf(top, __shfl_xor_sync(mask, top, 1, 2));
    const float sc = __fdiv_rn(top, 127.f);
    const float f = top > 0.f ? __fdiv_rn(127.f, top) : 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        word[j] = q38_pack_word(v[j], f);
        if constexpr (Sums) sum[j / 2] = __dp4a((int)word[j], 0x01010101, sum[j / 2]);
    }
    return sc;
}
#endif

template<int I, bool Sums>
__device__ __forceinline__ void q38_quant_pair(const float *x, uint4 *q, float *dx, int *xs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    constexpr int NB = I / 32;
    const unsigned lane = threadIdx.x & 1;
    const unsigned mask = 3u << (threadIdx.x & 30);
    #pragma unroll
    for (int b = threadIdx.x / 2; b < NB; b += 128) {
        unsigned word[4];
        int sum[2] = {};
        const float sc = q38_quant_words<Sums>(x, b, lane, mask, word, sum);
        if (!lane) dx[b] = sc;
        if constexpr (Sums) {
            sum[0] += __shfl_xor_sync(mask, sum[0], 1, 2);
            sum[1] += __shfl_xor_sync(mask, sum[1], 1, 2);
            if (!lane) reinterpret_cast<int2 *>(xs)[b] = make_int2(sum[0], sum[1]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned h = Sums ? lane + 2 * j : 4 * lane + j;
            reinterpret_cast<unsigned *>(q + bd_x4(2 * b + h / 4))[h % 4] = word[j];
        }
    }
#else
    bdx_quant(x, 1, I, q, dx, xs);
#endif
}

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
template<int T, int I, int R, int NT, int Unroll, bool Glu, bool Compact>
__global__ static void __launch_bounds__(NT) q38_gemv_k(float *__restrict__ y, const float *__restrict__ x,
                                                        const bd_u32 *__restrict__ w, const bd_u32 *__restrict__ up,
                                                        const bd_u32 *__restrict__ tab) {
    COLI_PDL_WAIT();
    constexpr int rw = I / BD_BLK[T] * BD_BYTES[T] / 4;
    constexpr int nb = I / 32, qr = Compact ? I / 16 : bd_xq_row(I), lpr = I == 640 ? 4 : I == 2560 ? 16 : 32;
    constexpr int tile = R * rw / 4;
    static_assert(R * rw % 4 == 0 && R * lpr <= NT && R * lpr % 32 == 0);
    static_assert(bdi_has(T) && I % BD_BLK[T] == 0 && (I / BD_BLK[T] * BD_BYTES[T]) % 4 == 0);
    static_assert((T != 12 && T != 13) || rw % 4 == 0, "aligned uint4 row reads");
    extern __shared__ uint4 bd_sm4[];
    uint4 *xq = bd_sm4 + bd_tab_words(T) / 4;
    float *dx = reinterpret_cast<float *>(xq + qr);
    int *xs = T == 8 ? nullptr : reinterpret_cast<int *>(dx + nb);
    uint4 *sw = reinterpret_cast<uint4 *>(dx + (T == 8 ? 1 : 3) * nb);
    q38_fetch_rows<tile, NT>(sw, reinterpret_cast<const uint4 *>(w) + blockIdx.x * tile);
    if constexpr (Glu)
        q38_fetch_rows<tile, NT>(sw + tile, reinterpret_cast<const uint4 *>(up) + blockIdx.x * tile);
    q38_fetch_commit();
    const BdTabs tb = bd_tables_fill<T>(reinterpret_cast<bd_u32 *>(bd_sm4), tab);
    if constexpr (Compact) {
        static_assert(T == 8 && I == 6144 && NT >= 192 && !Glu);
        q38_quant_compact(x, xq, dx);
    } else if constexpr (T == 14 && I == 2560 && NT == 256 && !Glu)
        q38_quant_pair<I, true>(x, xq, dx, xs);
    else
        bdx_quant(x, 1, I, xq, dx, xs);
    q38_fetch_join();
    const int row = threadIdx.x / lpr, lane = threadIdx.x % lpr;
    if (row >= R) return;
    const BdX X = {xq, dx, xs, qr, nb};
    const bd_u32 *wr = reinterpret_cast<const bd_u32 *>(sw) + row * rw;
    float sum[1] = {0.f}, u = 0.f;
    #pragma unroll Unroll
    for (int q = lane; q < nb; q += lpr) {
        if constexpr (T != 8) {
            // Same decoder, activation sums and lane assignment as bd_gemv_i8_k.
            bdi_step<T, 1, true, BdSmRow>(BdSmRow{wr}, q, X, 1, tb, sum);
            if constexpr (Glu) bdi_step<T, 1, true, BdSmRow>(BdSmRow{wr + R * rw}, q, X, 1, tb, &u);
        } else {
            int xw[8];
            if constexpr (Compact) {
                const int i = q38_pair_offset(q);
                const uint4 a = xq[i], b = xq[i ^ 1];
                xw[0] = a.x; xw[1] = a.y; xw[2] = a.z; xw[3] = a.w;
                xw[4] = b.x; xw[5] = b.y; xw[6] = b.z; xw[7] = b.w;
            } else bdx_step8(X, 0, q, xw);
            sum[0] = q38_q8_dot(wr, q, xw, dx[q], sum[0]);
            if constexpr (Glu) u = q38_q8_dot(wr + R * rw, q, xw, dx[q], u);
        }
    }
    float v = sum[0];
    #pragma unroll
    for (int n = lpr / 2; n > 0; n >>= 1) {
        v += bd_shfl_xor(v, n);
        if constexpr (Glu) u += bd_shfl_xor(u, n);
    }
    if (!lane) y[blockIdx.x * R + row] = Glu ? (v / (1.f + expf(-v))) * u : v;
}

template<int T, int I, int R, int NT, int U, bool Glu = false, bool Compact = false>
static bool q38_gemv_run(int O, DeviceContext *ctx, cudaStream_t st, float *y, const float *x, const bd_u32 *w, const bd_u32 *up) {
    constexpr int rw = I / BD_BLK[T] * BD_BYTES[T] / 4;
    constexpr size_t sm = bd_tab_words(T) * 4 + (Compact ? I / 16 : bd_xq_row(I)) * 16 + I / 8 * (T == 8 ? 1 : 3) +
                          4 * rw * R * (1 + (int)Glu);
    if (O % R || !q38_smem_ok(ctx, (const void *)q38_gemv_k<T, I, R, NT, U, Glu, Compact>, sm)) return false;
    coli_launch(q38_gemv_k<T, I, R, NT, U, Glu, Compact>, O / R, NT, sm, st, y, x, w, up, (const bd_u32 *)ctx->bdtab);
    return true;
}

template<int T>
static bool q38_gemv_type(int I, int O, DeviceContext *ctx, cudaStream_t st, float *y, const float *x,
                           const bd_u32 *w, const bd_u32 *up) {
    if (up) return q38_gemv_run<T, 2560, 8, 256, T == 8 ? 5 : 1, true>(O, ctx, st, y, x, w, up);
    if (I == 2560) {
        if constexpr (T == 14) {
            if (O == 6144) return q38_gemv_run<T, 2560, 8, 256, 5>(O, ctx, st, y, x, w, up);
            return q38_gemv_run<T, 2560, 8, 128, 5>(O, ctx, st, y, x, w, up);
        }
        return q38_gemv_run<T, 2560, 8, 128, 1>(O, ctx, st, y, x, w, up);
    }
    if constexpr (T == 8 || T == 14) {
        if (I == 6144 && q38_cuda_hcm(ctx->compute_major) && ctx->sms > 96 && q38_cuda_auto())
            return q38_gemv_run<T, 6144, 4, T == 8 ? 256 : 192, 6, false, T == 8>(O, ctx, st, y, x, w, up);
    }
    if (I == 6144)
        return q38_gemv_run<T, 6144, T == 8 ? 4 : 8, 256, (T == 8 || T == 14) ? 6 : 1>(O, ctx, st, y, x, w, up);
    if constexpr (640 % BD_BLK[T] == 0) {
        if (I == 640) return q38_gemv_run<T, 640, 32, 128, T == 8 ? 5 : 1>(O, ctx, st, y, x, w, up);
    }
    return false;
}

static bool q38_gemv(int fmt, int I, int O, int rw, DeviceContext *ctx, cudaStream_t st, float *y, const float *x,
                     const bd_u32 *w, const bd_u32 *up = nullptr) {
    if (!q38_cuda_trunk_shape(I, O, up != nullptr) || !w || !ctx->bdtab ||
        (((uintptr_t)x | (uintptr_t)w | (uintptr_t)up) & 15u) ||
        !q38_cuda_tight_row(bd_file_row_bytes(fmt, I), rw)) return false;
#define Q38_TRUNK(T) case T: return q38_gemv_type<T>(I, O, ctx, st, y, x, w, up);
    switch (fmt - 100) {
        Q38_TRUNK_TYPES(Q38_TRUNK)
        default: return false;
    }
#undef Q38_TRUNK
}
/* Four HC planes. Each pair of lanes handles alternate Q8 blocks of a
 * single output. Preserve the two-lane sum and the 0,1,2,3 stream order. */
constexpr int Q38_MIX_R = 8, Q38_MIX_TILE = Q38_MIX_R * 85 / 4;
constexpr size_t Q38_MIX_SMEM = (bd_xq_row(320) + 3 + 4 * Q38_MIX_TILE) * sizeof(uint4);

static bool q38_hc_overlap(const DeviceContext *ctx, cudaStream_t st, const ColiCudaTensor *t) {
    // coli_pdl_on verifies both the active device and the compiled PTX.
    return st && ctx->compute_major >= 9 && ctx->sms >= 68 &&
           t->tracked && t->weights_owned && q38_cuda_hc_pair_mode() == 1 && coli_pdl_on();
}
__device__ __forceinline__ void q38_hc_release() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
/* Only the fixed, resident HC tensors can be read before the
 * dependency wait. Both hn and the low projection are live outputs. */
template<bool Resident>
__global__ static void __launch_bounds__(128) q38_hcmix_k(float *__restrict__ mixed, const float *__restrict__ x,
        const float *__restrict__ hn, const bd_u32 *__restrict__ w, float fc) {
    if constexpr (!Resident) COLI_PDL_WAIT();
    constexpr int I = 320, H = 2560, C = 4, rw = 85, qr = bd_xq_row(I);
    extern __shared__ uint4 bd_sm4[];
    float *dx = reinterpret_cast<float *>(bd_sm4 + qr);
    uint4 *sw = bd_sm4 + qr + 3;   /* ten scales, rounded up to 16 bytes */
    const int tid = threadIdx.x, row = tid / 8, c = (tid / 2) % 4, lane = tid & 1;
    const int d = blockIdx.x * Q38_MIX_R + row, s = blockIdx.y;
    #pragma unroll
    for (int p = 0; p < C; p++)
        q38_fetch_rows<Q38_MIX_TILE, 128>(sw + p * Q38_MIX_TILE,
            reinterpret_cast<const uint4 *>(w) + (blockIdx.x + p * H / Q38_MIX_R) * Q38_MIX_TILE);
    q38_fetch_commit();
    if constexpr (Resident) COLI_PDL_WAIT();
    const float h = row < Q38_MIX_R ? hn[(s * C + c) * H + d] : 0.f;
    bdx_quant8(x + s * I, 1, I, bd_sm4, dx, nullptr);
    q38_fetch_join();
    if (row >= Q38_MIX_R) return;
    const BdX X = {bd_sm4, dx, nullptr, qr, I / 32};
    const bd_u32 *wr = reinterpret_cast<const bd_u32 *>(sw) + (c * Q38_MIX_R + row) * rw;
    float sum = 0.f;
    #pragma unroll
    for (int q = lane; q < I / 32; q += 2) {
        int xw[8];
        bdx_step8(X, 0, q, xw);
        sum = q38_q8_dot(wr, q, xw, dx[q], sum);
    }
    const float v = bd_hcmix_sig(sum + bd_shfl_xor(sum, 1));
    float a = 0.f;
    #pragma unroll
    for (int k = 0; k < C; k++) {
        const int sr = (tid & 24) + 2 * k;
        const float sk = __shfl_sync(0xffffffffu, v, sr), hk = __shfl_sync(0xffffffffu, h, sr);
        a += sk * hk;
    }
    if (!lane && !c) mixed[s * H + d] = a / fc;
}

#endif

constexpr int Q38_HC_I = 10240, Q38_HC_R = 4;
constexpr int Q38_HC_RW = Q38_HC_I / 64 * 17;
constexpr size_t Q38_HC_SMEM = bd_xq_row(Q38_HC_I) * 16 + Q38_HC_I / 8 + Q38_HC_RW * Q38_HC_R * 4;

/* In a 10,240-wide row a pair of lanes handles each Q8_0 block.
 * Reuse the activation in registers for eight outputs. Each pair can
 * safely add its integer halves before the first float operation. */
constexpr int Q38_HC_PAIR_R = 8;
static_assert(Q38_HC_PAIR_NT == 2 * (Q38_HC_I / 32), "two threads per Q8_0 block");
constexpr size_t Q38_HC_PAIR_SMEM = Q38_HC_PAIR_R * (Q38_HC_I / 32) * sizeof(float2);
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
template<int R, bool Resident>
__device__ __forceinline__ void q38_hc_pair_down(float *y, const float *x, const bd_u32 *w, uint4 *sm, float fc) {
    constexpr int NB = Q38_HC_I / 32;
    const int tid = threadIdx.x, b = tid >> 1;
    const unsigned side = tid & 1, mask = 3u << (tid & 30);
    /* Read the owned, immutable Q8_0 weights while the producer finishes
     * normalizing x. Nothing can use the activations before the wait. */
    bd_u32 header[R], packed[R][5];
    if constexpr (Resident) {
        #pragma unroll
        for (int r = 0; r < R; r++) {
            const bd_u32 *p = w + (blockIdx.x * R + r) * Q38_HC_RW + b * 34 / 4;
            #pragma unroll
            for (int j = 0; j < 5; j++) packed[r][j] = p[4 * side + j];
            header[r] = p[0];
        }
        COLI_PDL_WAIT();
        q38_hc_release();
    }
    unsigned word[4];
    int unused[2] = {};
    const float scale = q38_quant_words<false>(x, b, side, mask, word, unused);
    float2 *part = reinterpret_cast<float2 *>(sm);
    const int shift = (b & 1) * 16;
    #pragma unroll
    for (int r = 0; r < R; r++) {
        const bd_u32 *block = w + (blockIdx.x * R + r) * Q38_HC_RW + b * 34 / 4;
        const float d = bd_h2f((Resident ? header[r] : block[0]) >> shift);
        bd_u32 prev = Resident ? packed[r][0] : block[4 * side];
        int dot = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const bd_u32 next = Resident ? packed[r][j + 1] : block[4 * side + j + 1];
            dot = bd_dp4a((int)bd_fsrc(prev, next, shift + 16), (int)word[j], dot);
            prev = next;
        }
        dot += __shfl_xor_sync(mask, dot, 1, 2);
        if (!side) part[r * NB + b] = make_float2(__fmul_rn(scale, d), (float)dot);
    }
    __syncthreads();
    /* The original ten FMAs in each lane and its original butterfly. */
    if (tid >= R * 32) return;
    const int row = tid >> 5, lane = tid & 31;
    float v = 0.f;
    #pragma unroll
    for (int q = lane; q < NB; q += 32) {
        const float2 a = part[row * NB + q];
        v = __fmaf_rn(a.x, a.y, v);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
    if (!lane) {
        const float u = v / fc;
        y[blockIdx.x * R + row] = u * (1.f / (1.f + expf(-u)));
    }
}
#endif

__device__ __forceinline__ void q38_hc_down(float *y, const float *x, const bd_u32 *w, uint4 *sm, float fc) {
    constexpr int I = Q38_HC_I, steps = I / 32, qr = bd_xq_row(I);
    constexpr int tile = Q38_HC_R * Q38_HC_RW / 4;
    float *dx = reinterpret_cast<float *>(sm + qr);
    uint4 *sw = reinterpret_cast<uint4 *>(dx + steps);
    q38_fetch_rows<tile, 256>(sw, reinterpret_cast<const uint4 *>(w) + blockIdx.x * tile);
    q38_fetch_commit();
    q38_quant_pair<I, false>(x, sm, dx, nullptr);
    q38_fetch_join();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp >= Q38_HC_R) return;
    const BdX X = {sm, dx, nullptr, qr, steps};
    const bd_u32 *row = reinterpret_cast<const bd_u32 *>(sw) + warp * Q38_HC_RW;
    float v = 0.f;
    #pragma unroll
    for (int q = lane; q < steps; q += 32) {
        int xw[8];
        bdx_step8(X, 0, q, xw);
        v = q38_q8_dot(row, q, xw, dx[q], v);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
    if (!lane) {
        const float u = v / fc;
        y[blockIdx.x * Q38_HC_R + warp] = u * (1.f / (1.f + expf(-u)));
    }
}
#endif
