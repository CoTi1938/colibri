/* q38_moe.cuh -- Flash Next's routed experts, included by backend_cuda.cu. */
namespace q38_cuda {

/* A prompt sorts the routed rows by expert so that several rows can
 * share a tile of weights. The inverse map puts the results back in
 * pick order for the weighted sum. See moe_rows_bd_launch.
 *
 * For decode, moe_bd_launch follows the picks directly. Resident
 * experts already have device addresses. A missed expert must finish
 * staging before the kernels can read its matrices. The retained stage
 * also records which copies survive for promotion after the frame. */
struct MoeSort { int *cnt, *base, *cur, *ntile, *te, *tr, *order, *posof; int T, TR; const int *mark; int compact; };   /* TR: a tile's rows, 64 or 128 (hcm_moe's) */
static MoeSort moe_sort_of(float *hid, const CcMoe *p) {
    size_t A = (size_t)(p->lay_S > 0 ? p->lay_S : p->S) * p->K;
    int *q = reinterpret_cast<int *>(hid + A * (size_t)(p->I + p->D));
    MoeSort m; m.mark = nullptr; m.compact = 0;
    m.T = (int)((A + 63) / 64 + (size_t)(p->E < (int)A ? p->E : (int)A)); m.TR = 64;
    m.cnt = q; m.base = q + p->E; m.cur = m.base + p->E + 1; m.ntile = m.cur + p->E;
    m.te = m.ntile + 1; m.tr = m.te + m.T; m.order = m.tr + m.T; m.posof = m.order + A;
    return m;
}
__device__ __forceinline__ int moe_slot_expert(const CcExpert *tab, const int *ids, const CcMoe &p, int a) {
    int s = a / p.K, k = a - s * p.K, e = ids[p.i_off + s * p.i_row + k];
    return e >= 0 && e < p.E && tab[p.t_off + e].g ? e : -1;
}
__global__ static void moe_sort_count_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    int a = blockIdx.x * 256 + threadIdx.x;
    if (a >= p.S * p.K) return;
    int e = moe_slot_expert(tab, ids, p, a);
    if (e >= 0) atomicAdd(&m.cnt[e], 1);
}
#define BD_ROWS_STAGE_HDR CC_ROWS_HEADER

/* Reuse the tail of sorted expert staging after the two host-input GEMMs.
 * Full images always occupy the original contiguous slots starting at zero.
 * Only gate/up-only entries carry an encoded offset; they are never promoted.
 * A negative map entry still means read the original mapped host pointer. */
#ifndef COLI_Q38_REUSE_H
#define COLI_Q38_REUSE_H
#if defined(__CUDACC__) || defined(__CUDA__) || defined(__HIP__)
#define Q38_REUSE_FN static __device__ __forceinline__
#else
#define Q38_REUSE_FN static inline
#endif
enum { Q38_GU_OFFSET = 1 << 29 };
typedef struct {
    int full, first, staged, prefix;
} Q38Reuse;

/* slots in [1,512], 0 <= both <= take <= n <= 512, sizes divisible
 * by 16, span <= 2,380,800. The largest offset fits in 27 bits in
 * 16-byte units. Only stage complete pairs. Never reuse their bytes
 * before the host-input stream has consumed them. */
Q38_REUSE_FN Q38Reuse q38_reuse_plan(int n, int take, int both, int slots, int span, int gu) {
    Q38Reuse r;
    r.full = n - take < slots ? n - take : slots;
    const int room = slots * span;
    const int capacity = room / gu;
    r.staged = take - both < capacity ? take - both : capacity;
    r.first = room - r.staged * gu;
    const int before = r.first / span;
    r.prefix = before < r.full ? before : r.full;
    return r;
}
Q38_REUSE_FN int q38_reuse_map(const Q38Reuse &r, int host, int index, int gu) {
    if (index < 0) return -1;
    if (!host) return index < r.full ? index : -1;
    if (index >= r.staged) return -1;
    return Q38_GU_OFFSET | ((r.first + index * gu) >> 4);
}
Q38_REUSE_FN int q38_reuse_offset(int entry) {
    return (entry & (Q38_GU_OFFSET - 1)) << 4;
}
#undef Q38_REUSE_FN
#endif

__device__ __forceinline__ uint4 bd_ldcs_u4(const uint4 *p) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    return *p;
#else
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#endif
}
__device__ __forceinline__ void bd_stcs_u4(uint4 *p, uint4 v) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    *p = v;
#else
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
}
__device__ __forceinline__ void bd_rows_stage_at(CcExpert *x, const char *stg, size_t sslot, int e) {
    if (!stg || e < 0 || e >= 1024) return;
    int place = ((const int *)stg)[513 + e];
    if (place < 0) return;
    if (place >= Q38_GU_OFFSET) {
        const char *b = stg + BD_ROWS_STAGE_HDR + q38_reuse_offset(place);
        x->u = b + ((const char *)x->u - (const char *)x->g);
        x->g = b;  // d stays in host memory; only gate and up are read on this path.
        return;
    }
    const char *g0 = (const char *)x->g, *b = stg + BD_ROWS_STAGE_HDR + (size_t)place * sslot;
    x->g = b; x->u = b + ((const char *)x->u - g0); x->d = b + ((const char *)x->d - g0);
}
__device__ __forceinline__ int bd_expert_fits_slot(const CcExpert &x, size_t sslot, size_t gub, size_t dnb) {
    const char *g = (const char *)x.g, *u = (const char *)x.u, *d = (const char *)x.d;
    if (!x.host || !g || u < g || d < g) return 0;
    size_t a = (size_t)(u - g) + gub, b = (size_t)(d - g) + dnb;
    size_t sp = ((a > b ? a : b) + 15) / 16 * 16;
    return sp > 0 && sp <= sslot;
}
__global__ static void moe_sort_scan_k(MoeSort m, CcMoe p, const CcExpert *__restrict__ tab,
                                       char *__restrict__ stg, size_t sslot, int nslot,
                                       size_t gub, size_t dnb) {
    COLI_PDL_WAIT();
    if (threadIdx.x != 0) return;
    int b = 0, t = 0;
    for (int e = 0; e < p.E; e++) {
        m.base[e] = b; m.cur[e] = 0;
        for (int r = 0; r < m.cnt[e] && t < m.T; r += m.TR) { m.te[t] = e; m.tr[t] = r; t++; }
        b += m.cnt[e];
    }
    m.base[p.E] = b; *m.ntile = t;
    if (stg && tab && nslot > 0 && p.E <= 1024) {
        int *hdr = (int *)stg, k = 0;
        for (int e = 0; e < p.E; e++) {
            hdr[513 + e] = -1;
            if (p.E <= 512) hdr[CC_ROWS_CPU + e] = 0;
            if (m.cnt[e] >= 2 && k < nslot && bd_expert_fits_slot(tab[p.t_off + e], sslot, gub, dnb)) {
                hdr[513 + e] = k; hdr[1 + k] = e; k++;
            }
        }
        for (int e = 0; e < p.E && k < nslot; e++) {
            if (m.cnt[e] == 1 && bd_expert_fits_slot(tab[p.t_off + e], sslot, gub, dnb)) {
                hdr[513 + e] = k; hdr[1 + k] = e; k++;
            }
        }
        hdr[0] = k;
    }
}
/* The exclusive scan gives each expert the first row of its group.
 * Combine the warp totals in the same order as moe_sort_scan_k. */
template <int NT>
__device__ __forceinline__ int moe_block_excl_scan(int val, int *ws, int &total) {
    constexpr int NW = NT / 32;
    const int tid = (int)threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int v = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    if (lane == 31) ws[wid] = v;
    __syncthreads();
    if (wid == 0) {
        int wv = (lane < NW) ? ws[lane] : 0;
        int orig = wv;
        #pragma unroll
        for (int off = 1; off < NW; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane == NW - 1) ws[NW] = wv;
        if (lane < NW) ws[lane] = wv - orig;
    }
    __syncthreads();
    const int res = (v - val) + ws[wid];
    total = ws[NW];
    __syncthreads();
    return res;
}
template <int NT>
__global__ static void __launch_bounds__(NT) moe_sort_scan_coop_k(MoeSort m, CcMoe p, const CcExpert *__restrict__ tab,
                                                                  char *__restrict__ stg, size_t sslot, int nslot,
                                                                  size_t gub, size_t dnb) {
    COLI_PDL_WAIT();
    __shared__ int ws[NT / 32 + 1];
    __shared__ int16_t s_p1[1024];
    const int tid = (int)threadIdx.x;
    int b_off = 0, t_off = 0;
    for (int e0 = 0; e0 < p.E; e0 += NT) {
        const int e = e0 + tid;
        const int c = (e < p.E) ? m.cnt[e] : 0;
        const int nt = (c > 0) ? ((c + m.TR - 1) / m.TR) : 0;
        int b_tot = 0, t_tot = 0;
        const int b_ex = moe_block_excl_scan<NT>(c, ws, b_tot);
        const int t_ex = moe_block_excl_scan<NT>(nt, ws, t_tot);
        if (e < p.E) {
            m.base[e] = b_off + b_ex;
            m.cur[e] = 0;
            const int t0 = t_off + t_ex;
            for (int r = 0, ti = t0; r < c && ti < m.T; r += m.TR, ti++) {
                m.te[ti] = e;
                m.tr[ti] = r;
            }
        }
        b_off += b_tot;
        t_off += t_tot;
    }
    if (tid == 0) {
        m.base[p.E] = b_off;
        *m.ntile = (t_off < m.T) ? t_off : m.T;
    }
    if (stg && tab && nslot > 0 && p.E <= 1024) {
        int *hdr = (int *)stg;
        int n2_off = 0, n1_off = 0;
        for (int e0 = 0; e0 < p.E; e0 += NT) {
            const int e = e0 + tid;
            int f2 = 0, f1 = 0;
            if (e < p.E) {
                hdr[513 + e] = -1;
                if (p.E <= 512) hdr[CC_ROWS_CPU + e] = 0;
                const int c = m.cnt[e];
                if (c > 0 && bd_expert_fits_slot(tab[p.t_off + e], sslot, gub, dnb)) {
                    f2 = (c >= 2) ? 1 : 0;
                    f1 = (c == 1) ? 1 : 0;
                }
            }
            int tot_pk = 0;
            const int ex_pk = moe_block_excl_scan<NT>((f2 << 16) | f1, ws, tot_pk);
            if (e < p.E) {
                if (f2) {
                    const int k2 = n2_off + (ex_pk >> 16);
                    if (k2 < nslot) { hdr[513 + e] = k2; hdr[1 + k2] = e; }
                }
                s_p1[e] = f1 ? (int16_t)(n1_off + (ex_pk & 0xffff)) : (int16_t)-1;
            }
            n2_off += (tot_pk >> 16);
            n1_off += (tot_pk & 0xffff);
        }
        __syncthreads();
        const int n2_used = (n2_off < nslot) ? n2_off : nslot;
        if (n2_used < nslot && n1_off > 0) {
            for (int e = tid; e < p.E; e += NT) {
                const int p1 = (int)s_p1[e];
                if (p1 >= 0 && n2_used + p1 < nslot) {
                    const int k = n2_used + p1;
                    hdr[513 + e] = k;
                    hdr[1 + k] = e;
                }
            }
        }
        if (tid == 0) {
            const int tot = n2_off + n1_off;
            hdr[0] = (tot < nslot) ? tot : nslot;
        }
    }
}
static inline void moe_sort_scan_launch(cudaStream_t st, MoeSort m, CcMoe p, const CcExpert *tab,
                                        char *stg, size_t sslot, int nslot, size_t gub, size_t dnb) {
    const char *e = getenv("COLI_CUDA_MOE_SORT_SCAN");
    if (!(e && *e == '0'))
        coli_launch(moe_sort_scan_coop_k<256>, 1u, 256, 0, st, m, p, tab, stg, sslot, nslot, gub, dnb);
    else
        coli_launch(moe_sort_scan_k, 1u, 32, 0, st, m, p, tab, stg, sslot, nslot, gub, dnb);
}

#include "q38_panel.cuh"

/* A prompt chunk's GGUF experts of Q8_0, Q4_K, Q5_K or Q6_K through hcm_body (hcm_dense_k's
 * products: the weights' loads apart from their decoding) instead of hcg_tile's: a tile's up to 64
 * rows of one expert (moe_tile_rows), the gate and up in one pass (GLU) into hid's places, then the
 * down of the places' rows into hid's second part. The inputs in f16 (hcg_h's rounding): xh the
 * tokens' rows, hh hid's. */
template<int T, int BM = 64, bool IQ = false>
__global__ static void __launch_bounds__(256, (HcmTile<BM, 128>::MINB)) hcm_moe_gu_k(const CcExpert *__restrict__ tab,
        const __half *__restrict__ xh, float *__restrict__ hid, MoeSort m, CcMoe p, int rw, const bd_u32 *__restrict__ btab,
        const char *__restrict__ stg, size_t sslot, int sm_lut, int hmode, bool packed_iq) {
    COLI_PDL_WAIT();
    __shared__ int xr[BM], pr[BM];
    if ((int)blockIdx.y >= *m.ntile) return;
    CcExpert ex = tab[p.t_off + m.te[blockIdx.y]];
    // 0 covers the full set except temporary panels. 1 is resident,
    // 2 is the pooled remainder and 3/4 feed the two CPU batches.
    const int marked = m.mark ? m.mark[m.te[blockIdx.y]] : 0;
    if ((!hmode && marked) || (hmode == 1 && ex.host) ||
        (hmode == 2 && (!ex.host || marked)) || (hmode >= 3 && marked != hmode - 2)) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 0);
    // Narrow IQ tiles cover twice as many column blocks. The full
    // 128-row path needs only the first half of that grid.
    const bool narrow = BM == 128 && packed_iq && M <= 96;
    const int n0 = (int)blockIdx.x * (IQ || narrow ? 64 : 128);
    if (BM == 128 && packed_iq && n0 >= 2 * p.I) return;
    __syncthreads();
    bd_rows_stage_at(&ex, stg, sslot, e);
    HcmArgs A = {hid, p.I, pr, xh, p.D, xr, 0, M, n0, 0, p.D / HCM_BK,
                 (const bd_u32 *)ex.g, (const bd_u32 *)ex.u, rw, p.I, btab, nullptr, 0.f, {}, sm_lut};
    if (m.compact) A.xh_out = reinterpret_cast<__half *>(hid);
    if (p.act || p.esc_off > 0)   /* Inkling-2's SiTU-GLU and its NVFP4 layers' scales (CcMoe.act, esc_off) */
        A.ep = HcgEpi{p.act, p.act_a, p.act_b, p.esc_off > 0 ? moe_esc(tab, p, e).x : 0.f, 0.f};
    if constexpr (IQ) {
#if HCM_BODY && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
        if (M <= 32) q38_iq_gu<T, 32>(A);
        else q38_iq_gu<T, 64>(A);
#endif
    } else {
#if HCM_BODY && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
        if constexpr (BM == 128 && bd_grid_words(T) > 0) {
            if (narrow) {
                if (M <= 32) q38_iq_gu<T, 32, true>(A);
                else if (M <= 64) q38_iq_gu<T, 64, true>(A);
                else q38_iq_gu<T, 96, true>(A);
                return;
            }
        }
#endif
        if constexpr (T == 22) {
            if (cc_moe_up_fmt(&p) == 116) {
                hcm_body<T, BM, 128, true, false, 16>(A);
                return;
            }
        }
        hcm_body<T, BM, 128, true>(A);
    }
}
template<int T, int BM = 64>
__global__ static void __launch_bounds__(256, (HcmTile<BM, 128>::MINB)) hcm_moe_dn_k(const CcExpert *__restrict__ tab,
        const __half *__restrict__ hh, float *__restrict__ hid, MoeSort m, CcMoe p, int rw, const bd_u32 *__restrict__ btab, int wrow0,
        const char *__restrict__ stg, size_t sslot, int sm_lut) {
    COLI_PDL_WAIT();
    __shared__ int xr[BM], pr[BM];
    if ((int)blockIdx.y >= *m.ntile) return;
    if (m.mark && m.mark[m.te[blockIdx.y]]) return;
    // Down reads and writes in expert order. A packed tile's
    // positions are contiguous even when only a few rows remain.
    const bool packed = BM == 128 && m.compact;
    int e, M, start = 0;
    if (packed) {
        e = m.te[blockIdx.y];
        const int row = m.tr[blockIdx.y];
        M = min(m.cnt[e] - row, BM);
        start = m.base[e] + row;
    } else {
        M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 1);
        __syncthreads();
    }
    CcExpert ex = tab[p.t_off + e];
    bd_rows_stage_at(&ex, stg, sslot, e);
    /* p.D outputs a slot, down's rows from wrow0 (a slice of columns, hcm_moe's cols) */
    HcmArgs A = {hid + (size_t)p.S * p.K * p.I, p.D, packed ? nullptr : pr, hh, p.I, packed ? nullptr : xr,
                 start, M, (int)blockIdx.x * 128, 0, p.I / HCM_BK,
                 (const bd_u32 *)ex.d + (size_t)wrow0 * rw, nullptr, rw, p.D, btab, nullptr, 0.f, {}, sm_lut};
    if (p.esc_off > 0) A.ep.osc = moe_esc(tab, p, e).y;   /* down's scale outside the matrix */
    if (packed && M <= 64) hcm_body<T, 64, 128, false>(A);
    else hcm_body<T, BM, 128, false>(A);
}
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
template<int T, int BM>
static void hcm_moe_gu_launch(DeviceContext *ctx, dim3 g, cudaStream_t st, const CcExpert *tab, const __half *xh, float *hid,
                              MoeSort m, const CcMoe &p, int rw, const bd_u32 *btab, const char *stg, size_t sslot, int hmode = 0) {
    constexpr size_t base_sm = HcmTile<BM, 128>::SMEM, lut_b = (size_t)bd_tab_words(T) * 4;
    const int use_lut = (lut_b > 0 && hcm_lut_smem_on() && ctx->smem_optin >= base_sm + lut_b + (size_t)BM * 8) ? 1 : 0;
    const size_t smem = base_sm + (use_lut ? lut_b : 0);
    bool packed_iq = false;
    if constexpr (bd_grid_words(T) > 0) {
        if (!cc_moe_up_fmt(&p) && use_lut && btab && (BM == 64 ? !m.compact : m.compact) && !p.act && !p.esc_off && !p.planar &&
            q38_cuda_experts(p.D, p.I, p.K, p.E) && q38_cuda_hcm(ctx->compute_major) &&
            q38_cuda_option("COLI_CUDA_Q38_IQ_GU", q38_cuda_auto())) {
            g.x *= 2;
            if constexpr (BM == 64) {
                coli_launch(hcm_moe_gu_k<T, 64, true>, g, 256, smem, st, tab, xh, hid, m, p, rw, btab, stg, sslot, use_lut, hmode, false);
                return;
            }
            packed_iq = true;
        }
    }
    if (smem > 44 * 1024) {
        static unsigned set = 0;
        int dev = 0; (void)cudaGetDevice(&dev);
        if (dev < 32 && !(set & (1u << dev))) {
            cudaFuncSetAttribute(hcm_moe_gu_k<T, BM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            cudaFuncSetAttribute(hcm_moe_gu_k<T, BM>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void)cudaGetLastError(); set |= 1u << dev;
        }
    }
    coli_launch(hcm_moe_gu_k<T, BM>, g, 256, smem, st, tab, xh, hid, m, p, rw, btab, stg, sslot, use_lut, hmode, packed_iq);
}
template<int T, int BM>
static void hcm_moe_dn_launch(DeviceContext *ctx, dim3 g, cudaStream_t st, const CcExpert *tab, const __half *hh, float *hid,
                              MoeSort m, const CcMoe &p, int rw, const bd_u32 *btab, int wrow0, const char *stg, size_t sslot) {
    constexpr size_t base_sm = HcmTile<BM, 128>::SMEM, lut_b = (size_t)bd_tab_words(T) * 4;
    const int use_lut = (lut_b > 0 && hcm_lut_smem_on() && ctx->smem_optin >= base_sm + lut_b + (size_t)BM * 8) ? 1 : 0;
    const size_t smem = base_sm + (use_lut ? lut_b : 0);
    if (smem > 44 * 1024) {
        static unsigned set = 0;
        int dev = 0; (void)cudaGetDevice(&dev);
        if (dev < 32 && !(set & (1u << dev))) {
            cudaFuncSetAttribute(hcm_moe_dn_k<T, BM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            cudaFuncSetAttribute(hcm_moe_dn_k<T, BM>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void)cudaGetLastError(); set |= 1u << dev;
        }
    }
    // This local copy affects only the down kernel. Its input has
    // already been converted to half precision on both paths.
    if (BM == 128 && m.compact && !q38_cuda_option("COLI_CUDA_Q38_DOWN_TILE", q38_cuda_auto())) m.compact = 0;
    coli_launch(hcm_moe_dn_k<T, BM>, g, 256, smem, st, tab, hh, hid, m, p, rw, btab, wrow0, stg, sslot, use_lut);
}
#endif
/* rows of x (x_row floats apart) into f16, hcm_half_k's rounding */
__global__ static void hcm_half_rows_k(const float *__restrict__ x, int x_row, uint2 *__restrict__ xh, int S, int D) {
    COLI_PDL_WAIT();
#if HCM_BODY
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x, n4 = (long long)S * (D / 4);
    if (i >= n4) return;
    const int s = (int)(i / (D / 4)), d4 = (int)(i % (D / 4));
    float4 v = reinterpret_cast<const float4 *>(x + (size_t)s * x_row)[d4];
    xh[i] = make_uint2(bd_h2u(__halves2half2(hcg_h(v.x), hcg_h(v.y))), bd_h2u(__halves2half2(hcg_h(v.z), hcg_h(v.w))));
#else
    (void)x; (void)x_row; (void)xh; (void)S; (void)D;
#endif
}
/* the experts through hcm_moe_*_k where their types and rows let them; 0: not taken (hcg_tile's) */
/* whether hcm_moe takes this call's experts (their types and rows), before any allocation */
static int hcm_moe_able(DeviceContext *ctx, const CcMoe *p, const bd_u32 *btab) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)ctx; (void)p; (void)btab; return 0;
#else
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_MOE_HCM"); on = !(e && *e == '0'); }
    const int fd = p->fmt_d ? p->fmt_d : p->fmt, tg = hcm_type(p->fmt, p->D), td = hcm_type(fd, p->I);
    if (!on || !ctx || ctx->compute_major < 8 || !tg || !td || p->D % 4 || p->I % 4 || p->x_row % 4) return 0;
    if (tg == 1 || tg == 30 || td == 1 || td == 30) return 0;   /* 16-bit experts: hcg's tiles (HCM_MOE's types below) */
    if ((q38_cuda_grid(tg) || q38_cuda_grid(td)) && !btab)
        return 0;   /* IQ2_S, IQ3_S, IQ2_XXS, IQ2_XS and IQ3_XXS read their grids (and ksigns) from the decoders' table */
    const size_t rbg = bd_file_row_bytes(p->fmt, p->D), rbd = bd_file_row_bytes(fd, p->I);
    return rbg && rbd && rbg % 4 == 0 && rbd % 4 == 0;
#endif
}
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* A narrow transfer buffer can still feed every sorted expert. Reuse
 * it on the compute stream, first for both input projections, then for
 * the output rows required by one down slice. Never change route order. */
struct Q38Batch {
    CcExpert *table;
    int *ntile;
    uint4 *weights;
    size_t bytes;
};
static Q38Batch q38_batch_view(char *base, size_t size, const CcMoe &p, const MoeSort &m) {
    const size_t head = (sizeof(CcExpert) * p.E + sizeof(int) * (1 + 2 * (size_t)m.T) + 255) & ~(size_t)255;
    if (!base || ((uintptr_t)base & 15u) || size <= head) return {};
    return {reinterpret_cast<CcExpert *>(base), reinterpret_cast<int *>(base + sizeof(CcExpert) * p.E),
            reinterpret_cast<uint4 *>(base + head), size - head};
}
/* An unusual row alignment can still use the ordinary direct loads. */
__device__ static inline bool q38_batch_host(const CcExpert &x, int gate) {
    const uintptr_t address = gate ? (uintptr_t)x.g | (uintptr_t)x.u : (uintptr_t)x.d;
    return x.host && !(address & 15u);
}
/* Both sort scans emit tiles in increasing expert order. A subrange can
 * use its own tile list while sharing the original row permutation. */
__global__ static void q38_batch_index_k(const CcExpert *tab, MoeSort m, Q38Batch b, int first, int end,
                                         int pitch, int gate, int down) {
    COLI_PDL_WAIT();
    __shared__ int begin, limit;
    const int i = threadIdx.x;
    if (i < end - first && m.cnt[i + first]) {
        CcExpert item = tab[i + first];
        if (q38_batch_host(item, gate)) {
            uint4 *base = b.weights + (size_t)i * pitch;
            if (gate) { item.g = base; item.u = base + gate; }
            else item.d = base;
            item.host = 0;
        } else if (!gate) item.d = (const uint4 *)item.d + down;
        b.table[i + first] = item;
    }
    if (i < 2) {
        const int seek = i ? end : first;
        int a = 0, z = *m.ntile;
        while (a < z) {
            const int mid = (a + z) / 2;
            if (m.te[mid] < seek) a = mid + 1;
            else z = mid;
        }
        if (i) limit = a;
        else begin = a;
    }
    __syncthreads();
    const int n = limit - begin;
    if (!i) *b.ntile = n;
    for (int j = i; j < n; j += blockDim.x) {
        b.ntile[1 + j] = m.te[begin + j];
        b.ntile[1 + m.T + j] = m.tr[begin + j];
    }
}
__global__ static void q38_batch_copy_k(const CcExpert *tab, const int *counts, uint4 *out,
                                        int first, int pitch, int gate, int down) {
    COLI_PDL_WAIT();
    const int e = first + blockIdx.y;
    if (!counts[e] || !q38_batch_host(tab[e], gate)) return;
    const CcExpert item = tab[e];
    uint4 *dst = out + (size_t)blockIdx.y * pitch;
    const int step = blockDim.x * gridDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < pitch; j += step) {
        const uint4 *src = !gate ? (const uint4 *)item.d + down + j :
                           j < gate ? (const uint4 *)item.g + j : (const uint4 *)item.u + (j - gate);
        dst[j] = bd_ldcs_u4(src);
    }
}
static MoeSort q38_batch_prepare(const CcExpert *tab, MoeSort m, Q38Batch b, int first, int end,
                                 int pitch, int gate, int down, cudaStream_t st) {
    coli_launch(q38_batch_index_k, 1, 512, 0, st, tab, m, b, first, end, pitch, gate, down);
    const unsigned x = (unsigned)(pitch + 1023) / 1024;
    coli_launch(q38_batch_copy_k, dim3(x > 32 ? 32 : x, (unsigned)(end - first)), 256, 0, st,
                tab, m.cnt, b.weights, first, pitch, gate, down);
    m.ntile = b.ntile; m.te = b.ntile + 1; m.tr = m.te + m.T;
    return m;
}
/* Each sorted batch owns its table, tile list and staged weights until
 * its last matrix tile finishes. The consumer records the release of
 * batch i-1 just before waiting for batch i. The copy of i+1 can then
 * overlap the use of i, but cannot overwrite i-1. The last wait also
 * joins the copies before the next phase reuses the temporary storage. */
struct Q38BatchLane {
    Q38Batch other;
    cudaStream_t copy;
    unsigned pass;
};
static Q38BatchLane q38_batch_lane(DeviceContext *ctx, Q38Batch primary, const CcMoe &p, const MoeSort &m,
                                   float *spare, size_t count, size_t pitch, cudaStream_t st) {
    if (!primary.bytes || !pitch || !spare || p.S < 64 || m.compact || p.lay_S || !ctx ||
        ctx->stage_split_active || ctx->rows_split_active || !st) return {};
    const Q38Batch other = q38_batch_view(reinterpret_cast<char *>(spare), count * sizeof(float), p, m);
    if (other.bytes < pitch || other.bytes < primary.bytes / 4 ||
        !ensure_stage_stream(ctx) || ctx->st_stage == st) return {};
    return {other, ctx->st_stage, 0};
}
static bool q38_batch_next(DeviceContext *ctx, Q38BatchLane &lane, Q38Batch &bank, const CcExpert *tab,
                           MoeSort m, MoeSort &tiles, int first, int &end, int pitch, int gate, int down, cudaStream_t st) {
    if (pitch <= 0 || first >= end) return false;
    if (lane.pass & 1u) bank = lane.other;
    const size_t count = bank.bytes / ((size_t)pitch * sizeof(uint4));
    if (!count) return false;
    if (count < (size_t)(end - first)) end = first + (int)count;
    if (!lane.copy) {
        tiles = q38_batch_prepare(tab, m, bank, first, end, pitch, gate, down, st);
        return true;
    }
    if (!lane.pass && !cuda_ok(cudaEventRecord(ctx->ev_routed, st), "batch input ready")) return false;
    if (!cuda_ok(cudaStreamWaitEvent(lane.copy, ctx->ev_routed, 0), "batch bank free")) return false;
    tiles = q38_batch_prepare(tab, m, bank, first, end, pitch, gate, down, lane.copy);
    ++lane.pass;
    if (cuda_ok(cudaEventRecord(ctx->ev_sorted, lane.copy), "batch ready") &&
        cuda_ok(cudaEventRecord(ctx->ev_routed, st), "batch released") &&
        cuda_ok(cudaStreamWaitEvent(st, ctx->ev_sorted, 0), "batch join")) return true;
    (void)cudaStreamSynchronize(lane.copy);
    return false;
}
#endif
/* cols > 0 (coli_cuda_moe_cols_async): down and the rows' sums a slice of cols outputs at a time, each
 * slice's down into hid after the gate's and up's (S*K rows of cols), then its sums into y's columns.
 * split_mode: 3 = GU + DN (default), 1 = GU only (STAGE_FIFO phase 1), 2 = DN + sum only (STAGE_FIFO phase 2),
 * 5 = ROWS_STAGE_ASYNC (hcm_half_rows_k overlapped -> wait ev_sorted -> GU resident -> wait ev_staged -> GU pooled -> DN). */
static int hcm_moe(DeviceContext *ctx, const CcExpert *tab, const float *x, float *hid, MoeSort m, const CcMoe *p, cudaStream_t st,
                   const bd_u32 *btab, int cols = 0, const float *w = nullptr, float *y = nullptr,
                   const char *stg = nullptr, size_t sslot = 0, int split_mode = 3, size_t scratch_bytes = 0) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)ctx; (void)tab; (void)x; (void)hid; (void)m; (void)p; (void)st; (void)btab; (void)cols; (void)w; (void)y; (void)stg; (void)sslot; (void)split_mode; return 0;
#else
    if (!hcm_moe_able(ctx, p, btab)) return 0;
    const int fd = p->fmt_d ? p->fmt_d : p->fmt, tg = hcm_type(p->fmt, p->D), td = hcm_type(fd, p->I);
    const size_t rbg = bd_file_row_bytes(p->fmt, p->D), rbd = bd_file_row_bytes(fd, p->I);
    const size_t A = (size_t)p->S * p->K, nx = (size_t)p->S * p->D, nh = A * p->I;
    const size_t s_need = (split_mode == 1 ? nx : split_mode == 2 ? nh : (nx > nh ? nx : nh)) * sizeof(__half) + 256;
    // In a split prompt pass the hidden float region can hold both
    // half arrays. The first nh halves hold the gate/up result. The next nx
    // halves hold the input, live only until the last gate/up tile finishes.
    // The usual down floats and the sort still start at their original offsets.
    const char *opt = getenv("COLI_CUDA_Q38_PACK_HIDDEN");
    const bool pack = q38_cuda_pack(ctx->compute_major, p->D, p->I, p->K, p->E, tg, td,
                                    cols, split_mode, m.TR, p->act, p->esc_off) &&
                      nx <= nh && !((uintptr_t)hid & 15u) && (!opt || *opt != '0');
    m.compact = pack;
    const char *limit = getenv("COLI_CUDA_Q38_PANELS");
    const size_t panel_smem = ctx->q38_panel_bytes;
    const bool panel_space = pack && !(cols & 127) && !stg && !p->lay_S && p->S >= 8192 &&
                             !(p->S & 127) && ctx->smem_optin >= panel_smem;
    const int panels = panel_space ? (limit && *limit ? atoi(limit) : q38_cuda_auto() ? 128 : 0) : 0;
    const size_t plan = panels > 0 ? q38_cuda_gu_smem(ctx->compute_major, ctx->smem_optin, panel_smem) : 0;
    const bool deep = q38_cuda_panel_deep(panel_smem, plan);
    const size_t gu_smem = deep ? panel_smem : plan;
    const char *dir = getenv("COLI_CUDA_Q38_PANEL_DIR");
    const int directions = dir && *dir ? atoi(dir) : 3;
    void *scr = pack ? (void *)hid : coli_cuda_pf_scratch(ctx->device, (void *)st, s_need);
    int scr_own = scr != nullptr;
    if (!scr && cudaMallocAsync(&scr, s_need, st) != cudaSuccess) {
        (void)cudaGetLastError();
        t_hcm_nomem = 1;
        return 0;
    }
    __half *xh = (__half *)scr + (pack ? nh : 0), *hh = (__half *)scr;   /* disjoint lifetimes on st: xh dies before hcm_half_k writes hh */
    const int rwg = (int)(rbg / 4), rwd = (int)(rbd / 4);
    const Q38Batch batch = q38_batch_view(ctx->moe_stage, scratch_bytes, *p, m);
    #define HCM_MOE(FN_, BM_, T_, ...) do { switch (T_) { \
        case 8: FN_<8, BM_>(__VA_ARGS__); break;   case 12: FN_<12, BM_>(__VA_ARGS__); break; \
        case 13: FN_<13, BM_>(__VA_ARGS__); break; case 22: FN_<22, BM_>(__VA_ARGS__); break; \
        case 23: FN_<23, BM_>(__VA_ARGS__); break; case 20: FN_<20, BM_>(__VA_ARGS__); break; \
        case 21: FN_<21, BM_>(__VA_ARGS__); break; case 16: FN_<16, BM_>(__VA_ARGS__); break; \
        case 17: FN_<17, BM_>(__VA_ARGS__); break; case 6: FN_<6, BM_>(__VA_ARGS__); break; \
        case 7: FN_<7, BM_>(__VA_ARGS__); break; case 18: FN_<18, BM_>(__VA_ARGS__); break; \
        case 42: FN_<42, BM_>(__VA_ARGS__); break; case 40: FN_<40, BM_>(__VA_ARGS__); break; \
        default: FN_<14, BM_>(__VA_ARGS__); break; } } while (0)
    Q38Down *h = split_mode == 5 && ctx->down && ctx->down->active ? ctx->down : nullptr;
    if (h) m.mark = (const int *)stg + CC_ROWS_CPU;
    if (split_mode == 1 || split_mode == 3 || split_mode == 5) {
        long long n4 = (long long)(nx / 4);
        coli_launch(hcm_half_rows_k, (unsigned)((n4 + 255) / 256), 256, 0, st, x + p->x_off, p->x_row, reinterpret_cast<uint2 *>(xh), p->S, p->D);
        dim3 gg((unsigned)((2 * p->I + 127) / 128), (unsigned)m.T);
        if (batch.bytes) {
            const size_t gate = rbg * p->I;
            const size_t up = cc_moe_up_fmt(p) ? bd_file_row_bytes(cc_moe_up_fmt(p), p->D) * p->I : gate;
            /* The down outputs are uninitialized until the gate and up
             * batches finish. The sort starts after exactly this slice. */
            Q38BatchLane lane = q38_batch_lane(ctx, batch, *p, m, hid + nh, A * (cols > 0 && cols < p->D ? cols : p->D), gate + up, st);
            CcMoe local = *p; local.t_off = 0;
            for (int i = 0, end = 0; i < p->E; i = end) {
                end = p->E;
                Q38Batch current = batch; MoeSort tiles;
                if (!q38_batch_next(ctx, lane, current, tab + p->t_off, m, tiles, i, end,
                                    (int)((gate + up) / 16), (int)(gate / 16), 0, st)) {
                    if (!scr_own) (void)cudaFreeAsync(scr, st);
                    return 0;
                }
                if (m.TR == 128) HCM_MOE(hcm_moe_gu_launch, 128, tg, ctx, gg, st, current.table, (const __half *)xh, hid, tiles, local, rwg, btab, nullptr, (size_t)0, 0);
                else HCM_MOE(hcm_moe_gu_launch, 64, tg, ctx, gg, st, current.table, (const __half *)xh, hid, tiles, local, rwg, btab, nullptr, (size_t)0, 0);
            }
        } else if (split_mode == 5) {
            if (h && h->gate) {
                if (!cuda_ok(cudaStreamWaitEvent(st, h->chosen, 0), "moe host pair wait")) {
                    if (!scr_own) (void)cudaFreeAsync(scr, st);
                    return 0;
                }
                coli_launch(q38_gate_send_k, CC_DOWN_ROWS/2, 160, 0, st, (const __half *)xh, m,
                            (const int *)stg, h->pair_dev);
                if (!cuda_ok(cudaEventRecord(h->submitted, st), "moe host pair input") ||
                    !cuda_ok(cudaStreamWaitEvent(h->worker, h->submitted, 0), "moe host pair start") ||
                    !cuda_ok(cudaLaunchHostFunc(h->worker, h->active, h->pair), "moe host pair launch") ||
                    !cuda_ok(cudaEventRecord(h->pair_done, h->worker), "moe host pair complete")) {
                    if (!scr_own) (void)cudaFreeAsync(scr, st);
                    return 0;
                }
            }
            if (!cuda_ok(cudaStreamWaitEvent(st, h ? h->selected : ctx->ev_sorted, 0), "moe rows sort wait")) {
                if (!scr_own) (void)cudaFreeAsync(scr, st);
                return 0;
            }
            // The CPU callbacks use one stream and separate mapped
            // buffers. While batch 1 runs, finish the resident products
            // and wait for batch 2's gate/up weights on the main stream.
            // A wait on complete during down joins both callbacks.
            auto host = [&](int side) {
                MoeSort few = m;
                few.TR = 64; // At most 12 visits per selected expert, one tile in either geometry.
                HCM_MOE(hcm_moe_gu_launch, 64, tg, ctx, gg, st, tab, (const __half *)xh, hid, few, *p, rwg, btab, stg, sslot, 3 + side);
                if (side && h->gate) {
                    if (!cuda_ok(cudaStreamWaitEvent(st, h->pair_done, 0), "moe host pair join")) return false;
                    coli_launch(q38_gate_finish_k, CC_DOWN_ROWS/2, 160, 0, st, hid, (const int *)stg,
                                (const CcDownRows *)h->pair_dev);
                }
                coli_launch(q38_send_k, CC_DOWN_ROWS, 160, 0, st, (const float *)hid, (const int *)stg, h->mapped,
                            (int)h->dual, side);
                return cuda_ok(cudaEventRecord(h->submitted, st), "moe host input") &&
                       cuda_ok(cudaStreamWaitEvent(h->worker, h->submitted, 0), "moe host start") &&
                       cuda_ok(cudaLaunchHostFunc(h->worker, h->active, h->host + side), "moe host launch") &&
                       cuda_ok(cudaEventRecord(h->complete, h->worker), "moe host complete");
            };
            if (h && !host(0)) {
                if (!scr_own) (void)cudaFreeAsync(scr, st);
                return 0;
            }
            if (m.TR == 128) HCM_MOE(hcm_moe_gu_launch, 128, tg, ctx, gg, st, tab, (const __half *)xh, hid, m, *p, rwg, btab, nullptr, (size_t)0, 1);
            else HCM_MOE(hcm_moe_gu_launch, 64, tg, ctx, gg, st, tab, (const __half *)xh, hid, m, *p, rwg, btab, nullptr, (size_t)0, 1);
            if (h && h->dual && (!cuda_ok(cudaStreamWaitEvent(st, h->rest, 0), "moe host gate/up wait") || !host(1))) {
                if (!scr_own) (void)cudaFreeAsync(scr, st);
                return 0;
            }
            if (h && h->reuse) {
                // host(1) has now recorded submitted on st. Waiting earlier
                // would observe the previous recording of this reusable event.
                cudaStream_t copy = h->reuse;
                h->reuse = nullptr;
                const dim3 grid = moe_rows_stage_grid(h->reuse_grid);
                if (!cuda_ok(cudaStreamWaitEvent(copy, h->submitted, 0), "moe host last read")) {
                    if (!scr_own) (void)cudaFreeAsync(scr, st);
                    return 0;
                }
                coli_launch(moe_rows_stage_k, grid, 256, 0, copy, tab, *p, const_cast<char *>(stg), sslot, h->reuse_gu, h->reuse_dn, 8);
                if (!cuda_ok(cudaEventRecord(ctx->ev_rows_gu, copy), "moe reused gate/up")) {
                    if (!scr_own) (void)cudaFreeAsync(scr, st);
                    return 0;
                }
                coli_launch(moe_rows_stage_k, grid, 256, 0, copy, tab, *p, const_cast<char *>(stg), sslot, h->reuse_gu, h->reuse_dn, 5);
                if (!cuda_ok(cudaEventRecord(ctx->ev_staged, copy), "moe reused down")) {
                    if (!scr_own) (void)cudaFreeAsync(scr, st);
                    return 0;
                }
            }
            if (!cuda_ok(cudaStreamWaitEvent(st, ctx->rows_gu_early ? ctx->ev_rows_gu : ctx->ev_staged, 0), "moe rows stage wait")) {
                if (!scr_own) (void)cudaFreeAsync(scr, st);
                return 0;
            }
            if (m.TR == 128) HCM_MOE(hcm_moe_gu_launch, 128, tg, ctx, gg, st, tab, (const __half *)xh, hid, m, *p, rwg, btab, stg, sslot, 2);
            else HCM_MOE(hcm_moe_gu_launch, 64, tg, ctx, gg, st, tab, (const __half *)xh, hid, m, *p, rwg, btab, stg, sslot, 2);
        } else {
            if (panels > 0 && (directions & 1)) {
                const int width = cols < p->D ? cols : p->D;
                const size_t available = nh - nx + 2 * A * width;
                // Try the wider tile only when the group supplies several
                // waves of work and its larger shared allocation succeeds.
                const bool wide = deep && ctx->sms > 0 && A >= (size_t)ctx->sms * 128 * 4 &&
                    q38_smem_ok(ctx, (const void *)q38_panel_kernel<true>(Q38_GU_WIDE_BYTES, true), Q38_GU_WIDE_BYTES);
                const size_t bytes = wide ? Q38_GU_WIDE_BYTES : gu_smem;
                const dim3 grid = wide ? dim3(gg.x / 2, gg.y) : gg;
                const __half *w16 = q38_panel_prepare<true>(ctx, tab, &m, p->t_off, xh + nx, available,
                                                           panels, tg, rwg, btab, st, bytes, deep, cc_moe_up_fmt(p));
                if (w16) coli_launch(q38_panel_kernel<true>(bytes, deep), grid, wide ? 256 : 128, bytes, st,
                                     (const __half *)xh, (void *)hid, w16, m, 0, p->I);
            }
            if (m.TR == 128) HCM_MOE(hcm_moe_gu_launch, 128, tg, ctx, gg, st, tab, (const __half *)xh, hid, m, *p, rwg, btab, stg, sslot, 0);
            else HCM_MOE(hcm_moe_gu_launch, 64, tg, ctx, gg, st, tab, (const __half *)xh, hid, m, *p, rwg, btab, stg, sslot, 0);
        }
    }
    if (split_mode == 2 || split_mode == 3 || split_mode == 5) {
        long long h4 = (long long)(nh / 4);
        if (!pack) coli_launch(hcm_half_k, (unsigned)((h4 + 255) / 256), 256, 0, st, reinterpret_cast<const float4 *>(hid), reinterpret_cast<uint2 *>(hh), h4);
        if (split_mode == 5 && ctx->rows_gu_early && !cuda_ok(cudaStreamWaitEvent(st, ctx->ev_staged, 0), "moe rows down wait")) {
            if (!scr_own) (void)cudaFreeAsync(scr, st);
            return 0;
        }
        const __half *w16 = nullptr;
        if (panels > 0) {
            m.mark = nullptr;
            if (directions & 2)
                w16 = q38_panel_prepare<false>(ctx, tab, &m, p->t_off, hh + nh, nh, panels, td, rwd, btab, st, panel_smem, deep);
        }
        /* For unpacked tiles down reads hh, the separate half copy. The float
         * hidden rows are dead. Packed tiles keep hh inside hid and opt out. */
        Q38BatchLane lane = q38_batch_lane(ctx, batch, *p, m, hid, nh, (size_t)(cols > 0 && cols < p->D ? cols : p->D) * rbd, st);
        for (int c0 = 0; c0 < p->D; c0 += cols > 0 ? cols : p->D) {
            CcMoe q = *p;   /* the slice: its outputs, down's rows from c0, its sums into y from column c0 */
            if (cols > 0) { q.D = p->D - c0 < cols ? p->D - c0 : cols; q.y_off = p->y_off + c0; }
            dim3 gs((unsigned)((q.D + 127) / 128), (unsigned)m.T);
            if (w16) coli_launch(q38_panel_kernel<false>(panel_smem, deep), gs, 128, panel_smem, st,
                                 (const __half *)hh, (void *)(hid + nh), w16, m, c0, q.D);
            if (batch.bytes) {
                CcMoe local = q; local.t_off = 0;
                for (int i = 0, end = 0; i < p->E; i = end) {
                    end = p->E;
                    Q38Batch current = batch; MoeSort tiles;
                    if (!q38_batch_next(ctx, lane, current, tab + p->t_off, m, tiles, i, end,
                                        (int)(q.D * rbd / 16), 0, (int)(c0 * rbd / 16), st)) {
                        if (!scr_own) (void)cudaFreeAsync(scr, st);
                        return 0;
                    }
                    if (m.TR == 128) HCM_MOE(hcm_moe_dn_launch, 128, td, ctx, gs, st, current.table, (const __half *)hh, hid, tiles, local, rwd, btab, 0, nullptr, (size_t)0);
                    else HCM_MOE(hcm_moe_dn_launch, 64, td, ctx, gs, st, current.table, (const __half *)hh, hid, tiles, local, rwd, btab, 0, nullptr, (size_t)0);
                }
            } else {
                if (m.TR == 128) HCM_MOE(hcm_moe_dn_launch, 128, td, ctx, gs, st, tab, (const __half *)hh, hid, m, q, rwd, btab, c0, stg, sslot);
                else HCM_MOE(hcm_moe_dn_launch, 64, td, ctx, gs, st, tab, (const __half *)hh, hid, m, q, rwd, btab, c0, stg, sslot);
            }
            if (h) {
                if (c0 == 0 && !cuda_ok(cudaStreamWaitEvent(st, h->complete, 0), "moe host join")) {
                    if (!scr_own) (void)cudaFreeAsync(scr, st);
                    return 0;
                }
                coli_launch(q38_collect_k, h->dual ? 2 * CC_DOWN_ROWS : CC_DOWN_ROWS, 256, 0, st, hid + nh,
                            (const int *)stg, (const CcDownRows *)h->mapped, c0, q.D, (int)h->dual);
            }
            if (cols > 0) moe_rows_sum_launch(w, (const float *)hid, (const float *)nullptr, y, m, q, st);
        }
    }
    #undef HCM_MOE
    cudaError_t le = cudaGetLastError();
    if (!scr_own) (void)cudaFreeAsync(scr, st);
    return cuda_ok(le, "f16 moe block rows launch");
#endif
}
static int moe_rows_tr(DeviceContext *ctx, const CcMoe *p, const bd_u32 *btab) {
    size_t A = (size_t)p->S * p->K;
    static int t128 = -2;
    if (t128 == -2) { const char *e = getenv("COLI_CUDA_MOE_TILE128"); t128 = e && *e ? atoi(e) : -1; }
    if (t128 == 0 || (t128 != 1 && A < (size_t)32 * (size_t)p->E)) return 64;
    if (t128 == -1 && !p->act && !p->esc_off && !p->planar &&
        q38_cuda_moe_tile64(ctx->compute_major, p->S, p->D, p->I,
                            p->K, p->E, p->fmt, p->fmt_d)) return 64;
    return hcm_moe_able(ctx, p, btab) ? 128 : 64;
}
static inline int rows_stage_async_cols_on(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_ROWS_STAGE_ASYNC");
    return !(e && *e == '0');
}
/* Recycle an incomplete bank across the two projections. Placement
 * needs its original slot map, and a pending CPU pass owns some rows. */
static bool q38_batch_rows(const DeviceContext *ctx, const CcMoe *p, int slots) {
    return slots > 0 && p->S > CC_MOE_FRAME_ROWS && p->S <= 4096 &&
           !ctx->rows_keep_map && !(ctx->down && ctx->down->pending) &&
           (slots <= Q38_CUDA_BATCH_SLOTS || (slots < p->E && (size_t)p->S * p->K >= (size_t)4 * slots));
}
static int moe_rows_bd_launch(DeviceContext *ctx, const CcExpert *tab, const float *x, const int *ids, float *hid, MoeSort m, const CcMoe *p,
                              const bd_u32 *btab, cudaStream_t st, int cols = 0, const float *w = nullptr, float *y = nullptr) {
    m.TR = moe_rows_tr(ctx, p, btab);
    if (cols > 0 && p->parts == 2) return hcm_moe(ctx, tab, x, hid, m, p, st, btab, cols, w, y, nullptr, 0, 2);
    size_t A = (size_t)p->S * p->K;
    unsigned ga = (unsigned)((A + 255) / 256);
    char *stg = nullptr;
    size_t sslot = 0, gub = 0, dnb = 0;
    int nslot = 0;
    if ((cols == 0 || p->parts == 3) && ctx && ctx->moe_stage && ctx->moe_stage_n >= 2 && p->E > 0 && p->E <= 1024 && !p->lay_S) {
        int tg = p->fmt - 100, td = (p->fmt_d ? p->fmt_d : p->fmt) - 100;
        size_t total_b = CC_MOE_STAGE_MAP + (size_t)ctx->moe_stage_n * ctx->moe_stage_slot;
        if (tg >= 0 && tg < 43 && td >= 0 && td < 43 && total_b > BD_ROWS_STAGE_HDR && ctx->moe_stage_slot > 0) {
            nslot = (int)((total_b - BD_ROWS_STAGE_HDR) / ctx->moe_stage_slot);
            if (nslot > 512) nslot = 512;
            if (nslot > 0) {
                stg = ctx->moe_stage; sslot = ctx->moe_stage_slot;
                gub = (size_t)p->I * (((size_t)p->D / BD_BLK[tg] * BD_BYTES[tg] + 3) / 4 * 4);
                dnb = (size_t)p->D * (((size_t)p->I / BD_BLK[td] * BD_BYTES[td] + 3) / 4 * 4);
            }
        }
    }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    /* A short unsliced prompt can batch the weight reads too. Its
     * down rows and sort stay available to a separate sum launch. */
    const bool group = cols > 0 && p->parts == 3 && p->S > 4096 && p->S <= 8192 &&
                       nslot <= Q38_CUDA_BATCH_SLOTS && !ctx->rows_keep_map && !(ctx->down && ctx->down->pending);
    const bool batch = group || ((cols == 0 || p->parts == 3) && q38_batch_rows(ctx, p, nslot));
    if (batch && stg && nslot > 0 &&
        !p->act && !p->esc_off && !p->planar && q38_cuda_experts(p->D, p->I, p->K, p->E) &&
        q38_cuda_expert_formats(p->fmt, p->fmt_d) && q38_cuda_auto() && hcm_moe_able(ctx, p, btab)) {
        const size_t bytes = (size_t)nslot * sslot;
        const Q38Batch b = q38_batch_view(stg, bytes, *p, m);
        if (b.bytes >= 2 * gub && b.bytes >= dnb && gub && dnb && !(gub % 16) && !(dnb % 16)) {
            if (!cuda_ok(cudaMemsetAsync(m.cnt, 0, (size_t)p->E * sizeof(int), st), "chain batch counters")) return 0;
            coli_launch(moe_sort_count_k, ga, 256, 0, st, tab, ids, m, *p);
            moe_sort_scan_launch(st, m, *p, tab, nullptr, 0, 0, gub, dnb);
            coli_launch(moe_sort_place_k, ga, 256, 0, st, tab, ids, m, *p);
            if (!hcm_moe(ctx, tab, x, hid, m, p, st, btab, cols, w, y, nullptr, 0, 3, bytes)) return 0;
            /* The copy stream may wait for this bank before fetching
             * the next layer. Publish the completion on the actual
             * producer, also after a previously captured decode. */
            if (p->parts != 4 && !cols) return 1;
            return ensure_stage_stream(ctx) &&
                   cuda_ok(cudaEventRecord(ctx->ev_staged, st), "moe batch stage event");
        }
    }
#endif
    /* Stage only the missing picks while the main stream converts
     * the input and starts the resident gate and up projections. */
    if (cols > 0 && p->parts == 3 && stg && nslot > 0 && rows_stage_async_cols_on() &&
        hcm_moe_able(ctx, p, btab) && ensure_stage_stream(ctx)) {
        const int hint = rows_stage_ctas(ctx, *p);
        cudaStream_t st_r = (rows_stage_lowpri_on(hint) && ctx->st_rows) ? ctx->st_rows : ctx->st_stage;
        if (!cuda_ok(cudaEventRecord(ctx->ev_routed, st), "moe rows cols route event") ||
            !cuda_ok(cudaStreamWaitEvent(st_r, ctx->ev_routed, 0), "moe rows cols route wait")) return 0;
        if (!cuda_ok(cudaMemsetAsync(m.cnt, 0, (size_t)p->E * sizeof(int), st_r), "chain moe sort async cols")) return 0;
        coli_launch(moe_sort_count_k, ga, 256, 0, st_r, tab, ids, m, *p);
        moe_sort_scan_launch(st_r, m, *p, tab, stg, sslot, nslot, gub, dnb);
        coli_launch(moe_sort_place_k, ga, 256, 0, st_r, tab, ids, m, *p);
        if (!cuda_ok(cudaEventRecord(ctx->ev_sorted, st_r), "moe rows cols sort event")) return 0;
        int max_y = p->E < nslot ? p->E : nslot;
        if ((size_t)max_y > A) max_y = (int)A;
        if (!stage_rows_async(ctx, st_r, tab, *p, stg, sslot, gub, dnb, max_y, m, cols, hint)) return 0;
        return hcm_moe(ctx, tab, x, hid, m, p, st, btab, cols, w, y, stg, sslot, 5);
    }
    if (!cuda_ok(cudaMemsetAsync(m.cnt, 0, (size_t)p->E * sizeof(int), st), "chain moe sort")) return 0;
    coli_launch(moe_sort_count_k, ga, 256, 0, st, tab, ids, m, *p);
    moe_sort_scan_launch(st, m, *p, tab, stg, sslot, nslot, gub, dnb);
    coli_launch(moe_sort_place_k, ga, 256, 0, st, tab, ids, m, *p);
    if (stg && nslot > 0) {
        int max_y = p->E < nslot ? p->E : nslot;
        if ((size_t)max_y > A) max_y = (int)A;
        if (max_y > 0) coli_launch(moe_rows_stage_k, moe_rows_stage_grid(max_y), 256, 0, st, tab, *p, stg, sslot, gub, dnb, 0);
    }
    const int smode = (cols > 0 && p->parts == 1) ? 1 : 3;
    if (hcm_moe(ctx, tab, x, hid, m, p, st, btab, cols, w, y, stg, sslot, smode)) return 1;
    if (cols > 0) return 0;   /* the slices are hcm_moe's alone (coli_cuda_moe_cols_async asked hcm_moe_able first) */
    if (m.TR != 64) { m.TR = 64; moe_sort_scan_launch(st, m, *p, (const CcExpert *)nullptr, (char *)nullptr, (size_t)0, 0, (size_t)0, (size_t)0); }   /* hcg's tiles are of 64 rows */
    dim3 gg((unsigned)((p->I + TCG_BN - 1) / TCG_BN), (unsigned)m.T), gd((unsigned)((p->D + TCG_BN - 1) / TCG_BN), (unsigned)m.T);
    HCG_BT_LAUNCH(hcg_moe_gu_bd_k, cc_moe_up_fmt(p) ? 100 : p->fmt, gg, st, tab, x, hid, m, *p, btab, stg, sslot);
    HCG_BT_LAUNCH(hcg_moe_dn_bd_k, p->fmt_d ? p->fmt_d : p->fmt, gd, st, tab, hid, m, *p, btab, stg, sslot);
    return cuda_ok(cudaGetLastError(), "chain moe block rows launch");
}
template<int WF>
static int moe_rows_launch(const CcExpert *tab, const float *x, const int *ids, float *hid, MoeSort m, const CcMoe *p, cudaStream_t st, int f16) {
    size_t A = (size_t)p->S * p->K;
    unsigned ga = (unsigned)((A + 255) / 256);
    if (!cuda_ok(cudaMemsetAsync(m.cnt, 0, (size_t)p->E * sizeof(int), st), "chain moe sort")) return 0;
    coli_launch(moe_sort_count_k, ga, 256, 0, st, tab, ids, m, *p);
    moe_sort_scan_launch(st, m, *p, (const CcExpert *)nullptr, (char *)nullptr, (size_t)0, 0, (size_t)0, (size_t)0);
    coli_launch(moe_sort_place_k, ga, 256, 0, st, tab, ids, m, *p);
    dim3 gg((unsigned)((p->I + TCG_BN - 1) / TCG_BN), (unsigned)m.T), gd((unsigned)((p->D + TCG_BN - 1) / TCG_BN), (unsigned)m.T);
    if (f16) {
        coli_launch(hcg_moe_gu_k<WF>, gg, 256, 0, st, tab, x, hid, m, *p);
        coli_launch(hcg_moe_dn_k<WF>, gd, 256, 0, st, tab, hid, m, *p);
    } else {
        coli_launch(tcg_moe_gu_k<WF>, gg, 128, 0, st, tab, x, hid, m, *p);
        coli_launch(tcg_moe_dn_k<WF>, gd, 128, 0, st, tab, hid, m, *p);
    }
    return cuda_ok(cudaGetLastError(), "chain moe rows launch");
}

/* A decode step's routed experts in a dense GEMV's layout (vk_chain.c's chain_moe_gv.comp
 * on Vulkan): the input row staged once in shared memory with a float4 of pad every eight
 * (a lane's 16-byte step reads consecutive float4s, the next lane's start nine on: no bank
 * conflict), each output row lpr lanes of 16-byte weight steps, gate and up in the same loop,
 * the lanes joined by shuffles. moe_gu_k and moe_dn_k took a warp a row with 8-byte steps
 * and lanes 16 floats apart: GLM-5.2's eight int4-g64 experts (6144 x 2048) 537 us a step on
 * an RTX PRO 4000. Formats 1, 2 and 4 (the CUDA tier's signed nibbles, weight 2j low), rows
 * 16-byte aligned (cudaMalloc'd tensors), the staged row within 48 KiB; else moe_launch. */
#define MOE_GV_SMEM (49152 - 4096)   /* the staged row's dynamic shared memory: the slots' table beside it */
__host__ __device__ static inline int moe_gv_lanes(int fmt, int n) {   /* about eight 16-byte steps a lane, 1 to 32 */
    int steps = n / (fmt == 1 ? 16 : 32), l = 1;
    while (l < 32 && l * 2 * 8 <= steps) l *= 2;
    return l;
}
static inline size_t moe_gv_smem(int n) { return ((size_t)n / 4 + (size_t)n / 32 + 1) * sizeof(float4); }
__device__ __forceinline__ int mgx(int k) { return k + (k >> 3); }
__device__ __forceinline__ float mg_s4(unsigned w, int i) { return (float)((int)(w << (28 - 4 * i)) >> 28); }
__device__ __forceinline__ float mg_s8(unsigned w, int i) { return (float)((int)(w << (24 - 8 * i)) >> 24); }
__device__ __forceinline__ float mg_dot4w(unsigned w, const float4 a, const float4 b) {
    return a.x * mg_s4(w, 0) + a.y * mg_s4(w, 1) + a.z * mg_s4(w, 2) + a.w * mg_s4(w, 3) +
           b.x * mg_s4(w, 4) + b.y * mg_s4(w, 5) + b.z * mg_s4(w, 6) + b.w * mg_s4(w, 7);
}
__device__ __forceinline__ float mg_dot8w(unsigned w, const float4 a) {
    return a.x * mg_s8(w, 0) + a.y * mg_s8(w, 1) + a.z * mg_s8(w, 2) + a.w * mg_s8(w, 3);
}
/* one 16-byte step q of a row against the staged row: 16 int8 or 32 int4 weights */
template<int FMT>
__device__ __forceinline__ float flash_mg_step(uint4 v, int q, const float4 *xs) {
    if (FMT == 1) {
        int b = q * 4;
        return mg_dot8w(v.x, xs[mgx(b)]) + mg_dot8w(v.y, xs[mgx(b + 1)]) + mg_dot8w(v.z, xs[mgx(b + 2)]) + mg_dot8w(v.w, xs[mgx(b + 3)]);
    }
    int b = q * 8;
    return mg_dot4w(v.x, xs[mgx(b)], xs[mgx(b + 1)]) + mg_dot4w(v.y, xs[mgx(b + 2)], xs[mgx(b + 3)]) +
           mg_dot4w(v.z, xs[mgx(b + 4)], xs[mgx(b + 5)]) + mg_dot4w(v.w, xs[mgx(b + 6)], xs[mgx(b + 7)]);
}
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#define mg_shfl_xor(v, o) __shfl_xor((v), (o), 32)   /* 32-lane groups on a wave64 device too */
#else
#define mg_shfl_xor(v, o) __shfl_xor_sync(0xffffffffu, (v), (o), 32)
#endif
__device__ __forceinline__ float mg_lanes_sum(float v, int lpr) {
    for (int off = lpr >> 1; off > 0; off >>= 1) v += mg_shfl_xor(v, off);
    return v;
}
/* gate and up: block (b, s) stages row s once and takes units u = k * I + o (slot k's row o),
 * a unit lpr lanes; hid[s*K + k][o] = silu(gate . x) * (up . x) */
template<int FMT>
__global__ static void __launch_bounds__(256) moe_gv_gu_k(const CcExpert *__restrict__ tab, const float *__restrict__ x,
        const int *__restrict__ ids, float *__restrict__ hid, CcMoe p, int lpr) {
    COLI_PDL_WAIT();
    extern __shared__ float4 mg_xs[];
    float4 *xs = mg_xs;
    __shared__ CcExpert ke[CC_ROUTE_KMAX];
    __shared__ int kl[CC_ROUTE_KMAX];
    int s = blockIdx.y, tid = threadIdx.x;
    size_t xb = (size_t)p.x_off + (size_t)s * p.x_row;
    for (int i = tid; i < p.D / 4; i += 256) xs[mgx(i)] = make_float4(x[xb + 4 * i], x[xb + 4 * i + 1], x[xb + 4 * i + 2], x[xb + 4 * i + 3]);
    __shared__ float kg[CC_ROUTE_KMAX];
    __shared__ unsigned kx[CC_ROUTE_KMAX];
    if (tid < p.K) {
        int e = ids[p.i_off + s * p.i_row + tid];
        int on = e >= 0 && tab[p.t_off + e].g != nullptr;
        kl[tid] = on;
        if (on) { ke[tid] = tab[p.t_off + e]; kg[tid] = moe_esc(tab, p, e).x; kx[tid] = moe_nib_xor(ke[tid]); }
    }
    __syncthreads();
    int lane = tid & 31, warp = tid >> 5, rps = 32 / lpr, sub = lane / lpr, ql = lane % lpr;
    int per = FMT == 1 ? 16 : 32, nq = p.D / per, ng = FMT == 4 ? (p.D + p.gs - 1) / p.gs : 1;
    int NU = p.K * p.I, stride = (int)gridDim.x * 8 * rps;
    for (int u0 = ((int)blockIdx.x * 8 + warp) * rps; u0 < NU; u0 += stride) {   /* uniform in the warp */
        int u = min(u0 + sub, NU - 1), k = u / p.I, o = u - k * p.I;
        bool live = u0 + sub < NU && kl[k];
        float g = 0.f, uu = 0.f;
        if (live) {
            const uint4 *wg = (const uint4 *)ke[k].g + (size_t)o * nq, *wu = (const uint4 *)ke[k].u + (size_t)o * nq;
            const unsigned nx = kx[k];
            for (int q = ql; q < nq; q += lpr) {
                uint4 vg = wg[q], vu = wu[q];
                if (FMT == 2 || FMT == 4) { vg.x ^= nx; vg.y ^= nx; vg.z ^= nx; vg.w ^= nx; vu.x ^= nx; vu.y ^= nx; vu.z ^= nx; vu.w ^= nx; }
                if (FMT == 4) {
                    int gi = o * ng + (q * 32) / p.gs;
                    g += flash_mg_step<FMT>(vg, q, xs) * ke[k].gs[gi]; uu += flash_mg_step<FMT>(vu, q, xs) * ke[k].us[gi];
                } else { g += flash_mg_step<FMT>(vg, q, xs); uu += flash_mg_step<FMT>(vu, q, xs); }
            }
        }
        g = mg_lanes_sum(g, lpr); uu = mg_lanes_sum(uu, lpr);
        if (ql == 0 && live) {
            if (FMT != 4) { g *= ke[k].gs[o]; uu *= ke[k].us[o]; }
            hid[((size_t)s * p.K + k) * p.I + o] = moe_glu(p, g * kg[k], uu * kg[k]);
        }
    }
}
/* down: block (pair j, tile) stages pair j's hidden row and takes the tile's rows, a row
 * lpr lanes: hid[S*K + j][o] = down_e[o] . hid[j] */
template<int FMT>
__global__ static void __launch_bounds__(256) moe_gv_dn_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
        float *__restrict__ hid, CcMoe p, int lpr, int tiles) {
    COLI_PDL_WAIT();
    extern __shared__ float4 mg_xs[];
    float4 *xs = mg_xs;
    int wgi = (int)(blockIdx.x + blockIdx.y * gridDim.x), j = wgi / tiles, tile = wgi - j * tiles;
    if (j >= p.S * p.K) return;
    int s = j / p.K, k = j - s * p.K, e = ids[p.i_off + s * p.i_row + k];
    if (e < 0) return;
    CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    int tid = threadIdx.x;
    const float *hr = hid + (size_t)j * p.I;
    for (int i = tid; i < p.I / 4; i += 256) xs[mgx(i)] = make_float4(hr[4 * i], hr[4 * i + 1], hr[4 * i + 2], hr[4 * i + 3]);
    __syncthreads();
    int lane = tid & 31, warp = tid >> 5, rps = 32 / lpr, sub = lane / lpr, ql = lane % lpr;
    int per = FMT == 1 ? 16 : 32, nq = p.I / per, ng = FMT == 4 ? (p.I + p.gs - 1) / p.gs : 1;
    int per_tile = (p.D + tiles - 1) / tiles, lo = tile * per_tile, hi = min(lo + per_tile, p.D);
    size_t dn = (size_t)p.S * p.K * p.I;
    for (int o0 = lo + warp * rps; o0 < hi; o0 += 8 * rps) {   /* uniform in the warp */
        int o = o0 + sub;
        bool live = o < hi;
        int oc = min(o, p.D - 1);
        float v = 0.f;
        if (live) {
            const uint4 *wd = (const uint4 *)ex.d + (size_t)oc * nq;
            const unsigned nx = moe_nib_xor(ex);
            for (int q = ql; q < nq; q += lpr) {
                uint4 vd = wd[q];
                if (FMT == 2 || FMT == 4) { vd.x ^= nx; vd.y ^= nx; vd.z ^= nx; vd.w ^= nx; }
                float d = flash_mg_step<FMT>(vd, q, xs);
                v += FMT == 4 ? d * ex.ds[oc * ng + (q * 32) / p.gs] : d;
            }
        }
        v = mg_lanes_sum(v, lpr);
        if (ql == 0 && live) hid[dn + (size_t)j * p.D + o] = FMT != 4 ? v * ex.ds[oc] : v;
    }
}
template<int FMT>
static int moe_gv_launch(const CcExpert *tab, const float *x, const int *ids, float *hid, const CcMoe *p, cudaStream_t st) {
    int l0 = moe_gv_lanes(FMT, p->D), l1 = moe_gv_lanes(FMT, p->I);
    int upw = 8 * (32 / l0), nwg = (p->K * p->I + upw - 1) / upw;   /* units a block */
    if (nwg > 1024) nwg = 1024;
    coli_launch(moe_gv_gu_k<FMT>, dim3((unsigned)nwg, (unsigned)p->S), 256, moe_gv_smem(p->D), st, tab, x, ids, hid, *p, l0);
    int rpp = 8 * (32 / l1), tiles = (p->D + rpp - 1) / rpp;   /* a down tile: one pass of the block */
    uint64_t nb = (uint64_t)p->S * p->K * tiles;
    unsigned gx = nb < 65535 ? (unsigned)nb : 65535u, gy = (unsigned)((nb + gx - 1) / gx);
    coli_launch(moe_gv_dn_k<FMT>, dim3(gx, gy), 256, moe_gv_smem(p->I), st, tab, ids, hid, *p, l1, tiles);
    return cuda_ok(cudaGetLastError(), "chain moe gv launch");
}
/* A GGUF's routed experts (CcMoe.fmt >= 100: gate and up of ggml type TG, down of type TD),
 * in the CPU's integer form (cuda_bd.cuh): gate and up as moe_gv_gu_k takes them, block
 * (b, s) quantizing row s of x once and taking units u = k * I + o (slot k's row o) over lpr
 * lanes; down as moe_gv_dn_k, block (pair j, tile) quantizing pair j's hidden row. A row of
 * the matrices is rw words (the file's row padded). */
/* A host pool's experts (CcExpert.host: page-locked host memory the device reads over the
 * bus) through these kernels' word loads came at a third of the bus's rate (Qwen3.8 IQ2_S
 * gate/up, an RTX PRO 4000 on PCIe 4.0 x8: 3.3 GB/s). With a staging (coli_cuda_moe_stage)
 * a decode step's distinct such experts, in slot order, are first copied there in 16-byte
 * loads (bd_stage_k), and the kernels read them there: the map at the staging's start says
 * slot j's place (-1: none, the entry as it is). Up to BD_STAGE_SLOTS slots (S * K) a step;
 * an expert's span (g to the end of down, rounded up to 16 bytes) must fit a place. */
#define BD_STAGE_SLOTS (CC_MOE_STAGE_MAP / 4)
__device__ static inline void bd_stage_at(CcExpert *x, const char *stg, size_t sslot, int pc) {
    const char *g0 = (const char *)x->g, *b = stg + CC_MOE_STAGE_MAP + (size_t)pc * sslot;
    x->g = b; x->u = b + ((const char *)x->u - g0); x->d = b + ((const char *)x->d - g0);
}
__global__ static void __launch_bounds__(256) bd_stage_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids, CcMoe p,
        char *__restrict__ stg, size_t sslot, int nslot, size_t gub, size_t dnb) {
    COLI_PDL_WAIT();
    __shared__ int eid[BD_STAGE_SLOTS], fo[BD_STAGE_SLOTS], pl[BD_STAGE_SLOTS];
    __shared__ const char *src[BD_STAGE_SLOTS];
    __shared__ size_t len[BD_STAGE_SLOTS];
    int n = p.S * p.K, j = threadIdx.x;
    if (j < n) {   /* each slot's expert, whether the bus serves it, its span */
        int s = j / p.K, e = ids[p.i_off + s * p.i_row + (j - s * p.K)];
        int h = 0;
        if (e >= 0) {
            CcExpert x = tab[p.t_off + e];
            const char *g = (const char *)x.g, *u = (const char *)x.u, *d = (const char *)x.d;
            size_t sp = 0;
            if (x.host && g && u >= g && d >= g) {
                size_t a = (size_t)(u - g) + gub, b = (size_t)(d - g) + dnb;
                sp = ((a > b ? a : b) + 15) / 16 * 16;
            }
            h = sp && sp <= sslot;
            src[j] = g; len[j] = sp;
        }
        eid[j] = h ? e : -1;
    }
    __syncthreads();
    if (j < n) {   /* the slot an expert first takes */
        int f = j;
        if (eid[j] >= 0) for (int q = 0; q < j; q++) if (eid[q] == eid[j]) { f = q; break; }
        fo[j] = f;
    }
    __syncthreads();
    if (j < n) {   /* the place: the distinct ones before it, in slot order */
        int r = -1;
        if (eid[j] >= 0) {
            int f = fo[j];
            r = 0;
            for (int q = 0; q < f; q++) r += eid[q] >= 0 && fo[q] == q;
            if (r >= nslot) r = -1;
        }
        pl[j] = r;
        if (blockIdx.x == 0 && blockIdx.y == 0) ((int *)stg)[j] = r;
    }
    __syncthreads();
    int place = (int)blockIdx.y, from = -1;
    for (int q = 0; q < n; q++) if (pl[q] == place && fo[q] == q) { from = q; break; }
    if (from < 0) return;
    const uint4 *a = (const uint4 *)src[from];
    uint4 *b = (uint4 *)(stg + CC_MOE_STAGE_MAP + (size_t)place * sslot);
    size_t nv = len[from] / 16, step = (size_t)gridDim.x * blockDim.x;
    for (size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x; v < nv; v += 4 * step) {   /* four loads in flight a thread */
        uint4 r0 = a[v], r1, r2, r3;
        if (v + step < nv) r1 = a[v + step];
        if (v + 2 * step < nv) r2 = a[v + 2 * step];
        if (v + 3 * step < nv) r3 = a[v + 3 * step];
        b[v] = r0;
        if (v + step < nv) b[v + step] = r1;
        if (v + 2 * step < nv) b[v + 2 * step] = r2;
        if (v + 3 * step < nv) b[v + 3 * step] = r3;
    }
}
#define BD_STAGE_MAX_SLOTS 512
#define BD_PF_MAGIC 0x50463230
__global__ static void __launch_bounds__(256) bd_prefetch_1d_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids, CcMoe p,
        char *__restrict__ stg, size_t sslot, int slot_base, size_t gub, size_t dnb) {
    COLI_PDL_WAIT();
    __shared__ int u_place[2], pf_eid[2];
    __shared__ const char *u_src[2];
    __shared__ size_t u_len[2];
    __shared__ int s_m;
    int tid = threadIdx.x;
    if (tid == 0) {
        int m = 0, n = p.K < BD_STAGE_SLOTS ? p.K : BD_STAGE_SLOTS;
        pf_eid[0] = pf_eid[1] = -1;
        u_place[0] = u_place[1] = -1;
        for (int q = 0; q < n && m < 2; q++) {
            int e = ids[p.i_off + q];
            if (e < 0 || (m > 0 && e == pf_eid[0])) continue;
            CcExpert x = tab[p.t_off + e];
            const char *g = (const char *)x.g, *u = (const char *)x.u, *d = (const char *)x.d;
            size_t sp = 0;
            if (x.host && g && u >= g && d >= g) {
                size_t a = (size_t)(u - g) + gub, b = (size_t)(d - g) + dnb;
                sp = ((a > b ? a : b) + 15) / 16 * 16;
            }
            if (sp && sp <= sslot) {
                pf_eid[m] = e;
                u_place[m] = slot_base + m;
                u_src[m] = g;
                u_len[m] = sp;
                m++;
            }
        }
        if (blockIdx.x == 0) {
            int *hdr = (int *)stg;
            hdr[56] = m > 0 ? BD_PF_MAGIC : 0;
            hdr[57] = p.t_off;
            hdr[58] = pf_eid[0];
            hdr[59] = u_place[0];
            hdr[60] = pf_eid[1];
            hdr[61] = u_place[1];
        }
        s_m = m;
    }
    __syncthreads();
    int m_act = s_m;
    if (m_act <= 0) return;
    size_t step = (size_t)gridDim.x * blockDim.x;
    for (int idx = 0; idx < m_act; idx++) {
        const uint4 *a = (const uint4 *)u_src[idx];
        uint4 *b = (uint4 *)(stg + CC_MOE_STAGE_MAP + (size_t)u_place[idx] * sslot);
        size_t nv = u_len[idx] / 16;
        for (size_t v = (size_t)blockIdx.x * blockDim.x + tid; v < nv; v += 4 * step) {
            uint4 r0 = a[v], r1, r2, r3;
            if (v + step < nv) r1 = a[v + step];
            if (v + 2 * step < nv) r2 = a[v + 2 * step];
            if (v + 3 * step < nv) r3 = a[v + 3 * step];
            b[v] = r0;
            if (v + step < nv) b[v + step] = r1;
            if (v + 2 * step < nv) b[v + 2 * step] = r2;
            if (v + 3 * step < nv) b[v + 3 * step] = r3;
        }
    }
}
__global__ static void __launch_bounds__(256) bd_stage_1d_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids, CcMoe p,
        char *__restrict__ stg, size_t sslot, int slot_base, int win_slots, size_t gub, size_t dnb) {
    COLI_PDL_WAIT();
    __shared__ int eid[BD_STAGE_SLOTS], fo[BD_STAGE_SLOTS], u_place[BD_STAGE_SLOTS];
    __shared__ const char *u_src[BD_STAGE_SLOTS];
    __shared__ size_t u_len[BD_STAGE_SLOTS];
    __shared__ int s_m;
    int n = p.S * p.K, tid = threadIdx.x;
    if (tid < n) {
        int s = tid / p.K, e = ids[p.i_off + s * p.i_row + (tid - s * p.K)];
        int h = 0;
        const char *g = nullptr;
        size_t sp = 0;
        if (e >= 0) {
            CcExpert x = tab[p.t_off + e];
            g = (const char *)x.g;
            const char *u = (const char *)x.u, *d = (const char *)x.d;
            if (x.host && g && u >= g && d >= g) {
                size_t a = (size_t)(u - g) + gub, b = (size_t)(d - g) + dnb;
                sp = ((a > b ? a : b) + 15) / 16 * 16;
            }
            h = sp && sp <= sslot;
        }
        eid[tid] = h ? e : -1;
        u_src[tid] = g;
        u_len[tid] = sp;
    }
    __syncthreads();
    if (tid < n) {
        int f = tid;
        if (eid[tid] >= 0) for (int q = 0; q < tid; q++) if (eid[q] == eid[tid]) { f = q; break; }
        fo[tid] = f;
    }
    __syncthreads();
    if (tid == 0) {
        const int *hdr = (const int *)stg;
        int pf_ok = (p.S == 1 && n <= 56 && hdr[56] == BD_PF_MAGIC && hdr[57] == p.t_off);
        int pf_e0 = pf_ok ? hdr[58] : -1, pf_s0 = pf_ok ? hdr[59] : -1;
        int pf_e1 = pf_ok ? hdr[60] : -1, pf_s1 = pf_ok ? hdr[61] : -1;
        int m = 0;
        for (int q = 0; q < n; q++) {
            int r = -1;
            if (eid[q] >= 0) {
                int f = fo[q];
                if (f == q) {
                    if (pf_ok && eid[q] == pf_e0 && pf_s0 >= 0) {
                        r = pf_s0;
                    } else if (pf_ok && eid[q] == pf_e1 && pf_s1 >= 0) {
                        r = pf_s1;
                    } else if (m < win_slots) {
                        r = slot_base + m;
                        u_place[m] = r;
                        u_src[m] = u_src[q];
                        u_len[m] = u_len[q];
                        m++;
                    }
                } else {
                    r = eid[f];
                }
            }
            eid[q] = r;
            if (blockIdx.x == 0) ((int *)stg)[q] = r;
        }
        s_m = m;
    }
    __syncthreads();
    int m_act = s_m;
    if (m_act <= 0) return;
    size_t step = (size_t)gridDim.x * blockDim.x;
    for (int idx = 0; idx < m_act; idx++) {
        const uint4 *a = (const uint4 *)u_src[idx];
        uint4 *b = (uint4 *)(stg + CC_MOE_STAGE_MAP + (size_t)u_place[idx] * sslot);
        size_t nv = u_len[idx] / 16;
        for (size_t v = (size_t)blockIdx.x * blockDim.x + tid; v < nv; v += 4 * step) {
            uint4 r0 = a[v], r1, r2, r3;
            if (v + step < nv) r1 = a[v + step];
            if (v + 2 * step < nv) r2 = a[v + 2 * step];
            if (v + 3 * step < nv) r3 = a[v + 3 * step];
            b[v] = r0;
            if (v + step < nv) b[v + step] = r1;
            if (v + 2 * step < nv) b[v + 2 * step] = r2;
            if (v + 3 * step < nv) b[v + 3 * step] = r3;
        }
    }
}
/* bd_stage_1d_k with the stage kept: a layer's distinct host experts go after the ones the frame's earlier layers staged (a prefix
 * up to C_bytes - tail), then, the prefix full, into the tail ring from its start (cut_bytes) where each later layer overwrites the
 * last. Each expert's place is a multiple of lstride (= 2 PAD256(gate) + PAD256(down)), the map holding places in 256-byte units
 * (the consumers read the stage with sslot 256). The layer's log (global key t_off + e, base, serial) and the frame's end record
 * (ping-pong: this layer's cursor read from cur_in, the next from cur_out) are what the host reads to know what survives */
static inline int coli_cuda_stage_mode(void) {
    const char *e = getenv("COLI_CUDA_STAGE_MODE");
    if (!e || !*e) return 3;
    const int m = atoi(e);
    return (m >= 0 && m <= 3) ? m : 3;
}

/* Decode staging. Keep the frame's copies available for promotion and
 * log the regions reused by later layers. */
#include "q38_stage.cuh"

/* The attention input is useful for ranking likely off-card experts.
 * These estimates are never used as routing scores. Copy an activation
 * summary to the otherwise idle vocabulary buffer, so attention and the
 * estimate on the stage stream do not have to share a live input. */
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
__global__ static void q38_early_pack_k(const float4 *__restrict__ x, float *__restrict__ tmp) {
    COLI_PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned i = blockIdx.x * 128 + threadIdx.x;
    const float4 v = x[i];
    float h = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int off = 4; off; off >>= 1) h = fmaxf(h, __shfl_xor_sync(0xffffffffu, h, off, 8));
    if (!(i & 7)) tmp[640 + i / 8] = h * (1.f / 127);
    const float r = h > 0.f ? __fdividef(127.f, h) : 0.f;
    const int a = __float2int_rn(v.x * r), b = __float2int_rn(v.y * r);
    const int c = __float2int_rn(v.z * r), d = __float2int_rn(v.w * r);
    unsigned pair, word;
    asm("cvt.pack.sat.s8.s32.b32 %0,%1,%2,0;" : "=r"(pair) : "r"(d), "r"(c));
    asm("cvt.pack.sat.s8.s32.b32 %0,%1,%2,%3;" : "=r"(word) : "r"(b), "r"(a), "r"(pair));
    reinterpret_cast<unsigned *>(tmp)[i] = word;
#endif
}

/* The bank tags are still immutable here. Emit each rank key together
 * with a masked key that only competes if the expert needs a transfer. */
__global__ static void __launch_bounds__(256) q38_early_rank_k(const float *__restrict__ tmp,
        const int8_t *__restrict__ w, const float *__restrict__ scale, uint2 *__restrict__ scores,
        const CcExpert *tab, const CcVerifyTag *tags, const CcS1Step *step,
        int layers, int layer, int banks, unsigned span) {
    COLI_PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + threadIdx.x / 32;
    const uint4 *codes = reinterpret_cast<const uint4 *>(tmp);
    const float *dx = tmp + 640;
    int4 z[5];
    #pragma unroll
    for (int k = 0; k < 5; k++) z[k] = reinterpret_cast<const int4 *>(w + row * 2560)[32 * k + lane];
    float v = 0.f;
    #pragma unroll
    for (int k = 0; k < 5; k++) {
        const int b = 32 * k + lane;
        const uint4 a = codes[b];
        int dot = __dp4a(z[k].x, (int)a.x, 0);
        dot = __dp4a(z[k].y, (int)a.y, dot);
        dot = __dp4a(z[k].z, (int)a.z, dot);
        dot = __dp4a(z[k].w, (int)a.w, dot);
        v += dx[b / 2] * (float)dot;
    }
    #pragma unroll
    for (int k = 16; k; k >>= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
    const bool associative = (step->flags & Q38_STEP_ASSOCIATIVE) != 0;
    const auto *in = tags + ((step->ret_vpar & 1u) * layers + layer) * banks;
    const bool retained = associative && q38_stage_contains(in, banks, step->ret_binding, row, tab[row].g, span);
    if (!lane) {
        const unsigned u = __float_as_uint(v * scale[row]);
        const unsigned key = ((u ^ (u >> 31 ? ~0u : 0x80000000u)) & ~511u) | (511u - row);
        const auto ex = tab[row];
        const auto tag = in[q38_cuda_bank(row, banks)];
        const bool hit = associative ? retained : tag.binding == step->ret_binding && tag.eid == row &&
                         tag.src_addr == (uintptr_t)ex.g && tag.span == span;
        scores[row] = make_uint2(key, ex.host && !hit ? key : 0);
    }
#endif
}

/* Each block chooses the same transfer from the immutable scores. The
 * next operation on this stream checks the ordinary ID, source, span
 * and binding only after every block has finished writing the slot. */
__global__ static void __launch_bounds__(256) q38_early_copy_k(const CcExpert *tab, const uint2 *scores,
        char *stage, const uint64_t *vbase, CcVerifyTag *tags, const CcS1Step *step,
        int banks, int layers, int layer, size_t gu, size_t stride, CcEarlyCopy *log) {
    COLI_PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ unsigned best[8];
    const unsigned t = threadIdx.x;
    const uint2 a = scores[t], b = scores[t + 256];
    unsigned key = __reduce_max_sync(0xffffffffu, max(a.y, b.y));
    if (!(t & 31)) best[t / 32] = key;
    __syncthreads();
    key = __reduce_max_sync(0xffffffffu, (t & 31) < 8 ? best[t & 31] : 0u);
    if (!key) return;
    const int first = __syncthreads_count(a.x > key);
    const int place = first + __syncthreads_count(b.x > key);
    if (place >= 9) return;
    const int id = 511 - (key & 511), bank = q38_cuda_bank(id, banks);
    const auto x = tab[id];
    const char *src = (const char *)x.g;
    if (!x.host || !src || (const char *)x.u != src + gu || (const char *)x.d != src + 2 * gu ||
        ((uintptr_t)src & 15)) return;
    if (!t && !blockIdx.x) {
        CcVerifyTag tag = {};
        tag.src_addr = (uintptr_t)src;
        tag.eid = id;
        tag.binding = step->ret_binding;
        tag.span = (unsigned)stride;
        tags[((step->ret_vpar & 1u) * layers + layer) * banks + bank] = tag;
        *log = {step->ret_epoch, (unsigned)id, (unsigned)stride};
    }
    const uint4 *from = (const uint4 *)src;
    uint4 *to = (uint4 *)(stage + CC_MOE_STAGE_MAP + vbase[layer] + (size_t)bank * stride);
    const unsigned n = stride / 16, jump = gridDim.x * 256u;
    for (unsigned i = blockIdx.x * 256u + t; i < n; i += jump * 4) {
        uint4 val[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) if (i + jump * j < n) val[j] = from[i + jump * j];
        #pragma unroll
        for (int j = 0; j < 4; j++) if (i + jump * j < n) to[i + jump * j] = val[j];
    }
#endif
}
#endif

extern "C" int coli_cuda_early_expert(int device, void *stream, ColiCudaTensor *t, const CcExpert *tab,
        const float *x, float *tmp, int layer, size_t gu, size_t stride, CcEarlyCopy *log) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx) || !ctx->moe_stage || !ctx->ret_active || ctx->ret_buf != ctx->moe_stage ||
        !ctx->ret_vbase || !ctx->ret_vtags || !ctx->ret_step_dev || !ctx->st_stage_ok ||
        ctx->compute_major < 8 || layer < 0 || layer >= ctx->ret_vlayer_cap ||
        !q38_cuda_banks_valid(ctx->ret_vnbanks)) return 1;
    if (!gu || stride <= 2 * gu || stride > UINT32_MAX || ((gu | stride) & 255u) || !t || t->device != device ||
        t->fmt != 1 || t->I != 2560 || t->O != 512 || !t->weights || !t->scales || !x || !tmp || !log ||
        (((uintptr_t)x | (uintptr_t)tmp | (uintptr_t)t->weights) & 15u)) return 1;
    cudaStream_t main = (cudaStream_t)stream, pre = ctx->st_stage;
    coli_launch(q38_early_pack_k, 5, 128, 0, main, (const float4 *)x, tmp);
    if (!cuda_ok(cudaEventRecord(ctx->ev_routed, main), "early expert input") ||
        !cuda_ok(cudaStreamWaitEvent(pre, ctx->ev_routed, 0), "early expert wait")) return 0;
    uint2 *scores = (uint2 *)(tmp + 1024);
    coli_launch(q38_early_rank_k, 64, 256, 0, pre, tmp, (const int8_t *)t->weights, t->scales, scores, tab + layer * 512,
                ctx->ret_vtags, ctx->ret_step_dev, ctx->ret_vlayer_cap, layer, ctx->ret_vnbanks, (unsigned)stride);
    coli_launch(q38_early_copy_k, 4, 256, 0, pre, tab + layer * 512, scores, ctx->moe_stage, ctx->ret_vbase,
                ctx->ret_vtags, ctx->ret_step_dev, ctx->ret_vnbanks, ctx->ret_vlayer_cap, layer, gu, stride, log);
    return cuda_ok(cudaGetLastError(), "early expert transfer");
#else
    (void)device; (void)stream; (void)t; (void)tab; (void)x; (void)tmp;
    (void)layer; (void)gu; (void)stride; (void)log;
    return 1;
#endif
}

__global__ static void __launch_bounds__(256) bd_stage_1d_retain_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids, CcMoe p,
        char *__restrict__ stg, size_t C_bytes, size_t cut_bytes, size_t lstride, const CcStageEnd *__restrict__ cur_in,
        CcStageEnd *__restrict__ cur_out, CcStageLayer *__restrict__ layer_out, uint32_t *__restrict__ voff_out,
        const CcVerifyTag *__restrict__ vtags_in, CcVerifyTag *__restrict__ vtags_out,
        const uint64_t *__restrict__ vbase_arr, int nbanks, uint64_t epoch, uint32_t binding,
        uint32_t layer_ord, size_t gub, size_t dnb,
        const CcS1Step *__restrict__ s1_step, CcVerifyTag *__restrict__ vtags_all,
        int vlayer_cap, int layer_i, int stage_mode, bool split) {
    COLI_PDL_WAIT();
    __shared__ int eid[BD_STAGE_SLOTS], fo[BD_STAGE_SLOTS];
    __shared__ const char *s_src[BD_STAGE_SLOTS];
    __shared__ size_t s_len[BD_STAGE_SLOTS];
    __shared__ int u_eid[BD_STAGE_SLOTS], slot_u[BD_STAGE_SLOTS];
    __shared__ const char *u_src[BD_STAGE_SLOTS];
    __shared__ size_t u_len[BD_STAGE_SLOTS];
    __shared__ uint64_t u_off[BD_STAGE_SLOTS];
    __shared__ uint8_t u_hit[BD_STAGE_SLOTS];
    __shared__ const char *c_src[BD_STAGE_SLOTS];
    __shared__ uint64_t c_dst[BD_STAGE_SLOTS];
    __shared__ size_t c_len[BD_STAGE_SLOTS];
    __shared__ CcVerifyTag tcur[16];
    __shared__ int b_pin[16], b_wr[16], b_sim[16];
    __shared__ int s_mc;
    const int n = p.S * p.K, tid = (int)threadIdx.x;
    if (tid < n) {
        const int s = tid / p.K, e = ids[p.i_off + s * p.i_row + (tid - s * p.K)];
        int h = 0;
        const char *g = nullptr;
        size_t sp = 0;
        if (e >= 0 && (p.E <= 0 || e < p.E)) {
            CcExpert x = tab[p.t_off + e];
            g = (const char *)x.g;
            const char *u = (const char *)x.u, *d = (const char *)x.d;
            if (x.host && g && u >= g && d >= g) {
                size_t a = (size_t)(u - g) + gub, b = (size_t)(d - g) + dnb;
                sp = ((a > b ? a : b) + 15) / 16 * 16;
            }
            h = sp && sp <= lstride;
            // Keep any non-contiguous expert on the original direct path.
            if (split && h && ((size_t)(u - g) != gub || (size_t)(d - g) != 2 * gub ||
                               sp != 2 * gub + dnb)) h = 0;
        }
        eid[tid] = h ? e : -1;
        s_src[tid] = g;
        s_len[tid] = sp;
    }
    __syncthreads();
    if (tid < n) {
        int f = tid;
        if (eid[tid] >= 0) for (int q = 0; q < tid; q++) if (eid[q] == eid[tid]) { f = q; break; }
        fo[tid] = f;
    }
    __syncthreads();
    if (tid == 0) {
        if (s1_step) {
            epoch = s1_step->ret_epoch;
            binding = s1_step->ret_binding;
            if (vtags_all && nbanks > 0 && vlayer_cap > 0 && layer_i >= 0 && layer_i < vlayer_cap) {
                const uint32_t vp = s1_step->ret_vpar & 1u;
                vtags_in = vtags_all + (size_t)(vp * (uint32_t)vlayer_cap + (uint32_t)layer_i) * nbanks;
                vtags_out = vtags_all + (size_t)((vp ^ 1u) * (uint32_t)vlayer_cap + (uint32_t)layer_i) * nbanks;
            }
        }
        int m_uniq = 0;
        for (int q = 0; q < n; q++) {
            int ui = -1;
            if (eid[q] >= 0) {
                int f = fo[q];
                if (f == q) {
                    ui = m_uniq++;
                    u_eid[ui] = eid[q];
                    u_src[ui] = s_src[q];
                    u_len[ui] = s_len[q];
                    u_off[ui] = UINT64_MAX;
                    u_hit[ui] = 0;
                } else {
                    ui = slot_u[f];
                }
            }
            slot_u[q] = ui;
        }
        const int use_vb = (vtags_in != nullptr && vbase_arr != nullptr && q38_cuda_banks_valid(nbanks));
        const uint64_t bank_base = use_vb ? *vbase_arr : 0ull;
        for (int b = 0; b < 16; b++) { b_pin[b] = 0; b_wr[b] = 0; b_sim[b] = 0; }
        if (use_vb) {
            for (int b = 0; b < nbanks; b++) tcur[b] = vtags_in[b];
            for (int u = 0; u < m_uniq; u++) {
                const int b = q38_cuda_bank(u_eid[u], nbanks);
                if (tcur[b].binding == binding && tcur[b].eid == u_eid[u] &&
                    tcur[b].src_addr == (uint64_t)u_src[u] && tcur[b].span == (uint32_t)u_len[u]) {
                    u_hit[u] = 1;
                    u_off[u] = bank_base + (uint64_t)b * lstride;
                    b_pin[b] = 1;
                    b_sim[b] = 1;
                }
            }
        }
        int m_regA = 0;
        const int max_tail = lstride ? (int)((C_bytes - cut_bytes) / lstride) : 0;
        const int max_regA = max_tail < BD_STAGE_SLOTS ? max_tail : BD_STAGE_SLOTS;
        for (int u = 0; u < m_uniq; u++) {
            if (u_hit[u]) continue;
            if (use_vb) {
                const int b = q38_cuda_bank(u_eid[u], nbanks);
                if (!b_sim[b]) { b_sim[b] = 1; continue; }
            }
            if (m_regA < max_regA) m_regA++;
        }
        const int same_frame = (layer_ord > 1u && cur_in->epoch == epoch && cur_in->binding == binding);
        uint64_t used = same_frame ? cur_in->used : 0ull;
        uint32_t ser = same_frame ? cur_in->serial : 0u;
        uint32_t spilled = same_frame ? cur_in->spilled : 0u;
        uint64_t base = used;
        uint32_t in_tail = 0u;
        const size_t need = (size_t)m_regA * lstride;
        if (m_regA > 0) {
            if (!spilled && used + need <= C_bytes) {
                base = used; used += need;
                in_tail = (base + need > cut_bytes) ? 1u : 0u;
                if (in_tail) { spilled = 1u; ser++; }
            } else {
                base = cut_bytes; used = cut_bytes + need;
                spilled = 1u; in_tail = 1u; ser++;
            }
        }
        int rA = 0, mc = 0;
        for (int u = 0; u < m_uniq; u++) {
            if (u_hit[u]) continue;
            if (use_vb) {
                const int b = q38_cuda_bank(u_eid[u], nbanks);
                if (!b_pin[b] && !b_wr[b]) {
                    const uint64_t boff = bank_base + (uint64_t)b * lstride;
                    u_off[u] = boff;
                    b_wr[b] = 1;
                    tcur[b].src_addr = (uint64_t)u_src[u];
                    tcur[b].binding  = binding;
                    tcur[b].eid      = u_eid[u];
                    tcur[b].span     = (uint32_t)u_len[u];
                    c_src[mc] = u_src[u]; c_dst[mc] = boff; c_len[mc] = u_len[u];
                    mc++;
                    continue;
                }
            }
            if (rA < m_regA) {
                const uint64_t aoff = base + (uint64_t)rA * lstride;
                u_off[u] = aoff;
                c_src[mc] = u_src[u]; c_dst[mc] = aoff; c_len[mc] = u_len[u];
                mc++; rA++;
            }
        }
        s_mc = mc;
        if (blockIdx.x == 0) {
            uint64_t down = 0;
            for (int q = 0; q < n; q++) {
                int ui = slot_u[q];
                if (split && ui >= 0 && fo[q] == q && !u_hit[ui] && u_off[ui] != UINT64_MAX)
                    down |= 1ull << q;
                ((int *)stg)[q] = (ui >= 0 && u_off[ui] != UINT64_MAX) ? (int)(u_off[ui] >> 8) : -1;
            }
            // The final two words are free for at most 60 routes.
            if (split) ((uint64_t *)stg)[CC_MOE_STAGE_MAP / 8 - 1] = down;
            if (use_vb && vtags_out) {
                for (int b = 0; b < nbanks; b++) vtags_out[b] = tcur[b];
            }
            if (layer_out) {
                int nl = 0;
                layer_out->epoch = epoch; layer_out->base = base; layer_out->binding = binding;
                layer_out->serial = ser; layer_out->in_tail = in_tail;
                for (int u = 0; u < m_uniq; u++) {
                    if (u_off[u] != UINT64_MAX) {
                        layer_out->eid[nl] = p.t_off + u_eid[u];
                        if (voff_out) voff_out[nl] = (uint32_t)(u_off[u] >> 8);
                        nl++;
                    }
                }
                layer_out->n = (uint32_t)nl;
                for (int q = nl; q < 64; q++) {
                    layer_out->eid[q] = -1;
                    if (voff_out) voff_out[q] = 0u;
                }
            }
            cur_out->epoch = epoch; cur_out->used = used; cur_out->binding = binding;
            cur_out->serial = ser; cur_out->spilled = spilled; cur_out->reserved = layer_ord;
        }
    }
    __syncthreads();
    const int mc = s_mc;
    if (mc <= 0) return;
    const int act_grid = (stage_mode == 3) ? ((mc <= 3) ? 8 : (int)gridDim.x) : (int)gridDim.x;
    if ((int)blockIdx.x >= act_grid) return;
    const bool pace = (stage_mode == 1) || (stage_mode == 3 && mc <= 3);
    const size_t step = (size_t)act_grid * blockDim.x;
    for (int idx = 0; idx < mc; idx++) {
        const uint4 *a = (const uint4 *)c_src[idx];
        uint4 *b = (uint4 *)(stg + CC_MOE_STAGE_MAP + c_dst[idx]);
        const size_t nv = (split ? 2 * gub : c_len[idx]) / 16;
        size_t iter = 0;
        for (size_t v = (size_t)blockIdx.x * blockDim.x + tid; v < nv; v += 4 * step, iter++) {
            uint4 r0 = a[v], r1, r2, r3;
            if (v + step < nv) r1 = a[v + step];
            if (v + 2 * step < nv) r2 = a[v + 2 * step];
            if (v + 3 * step < nv) r3 = a[v + 3 * step];
            b[v] = r0;
            if (v + step < nv) b[v + step] = r1;
            if (v + 2 * step < nv) b[v + 2 * step] = r2;
            if (v + 3 * step < nv) b[v + 3 * step] = r3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
            if (pace && ((iter & 3u) == 3u)) __nanosleep(64);
#endif
        }
    }
}

/* Each bit is the first route of a distinct, newly staged host expert.
 * A hit in a retained bank has no bit and no new transfer. The route
 * table and map are stable until both halves of the staging job finish. */
__global__ static void __launch_bounds__(256) q38_stage_down_k(
        const CcExpert *__restrict__ tab, const int *__restrict__ ids, CcMoe p,
        char *__restrict__ stg, size_t gu, size_t dn, int mode) {
    COLI_PDL_WAIT();
    uint64_t bits = ((const uint64_t *)stg)[CC_MOE_STAGE_MAP / 8 - 1];
    if (!bits) return;
    const int blocks = mode == 3 && __popcll(bits) <= 3 ? 8 : (int)gridDim.x;
    if ((int)blockIdx.x >= blocks) return;
    const unsigned step = 256 * blocks, tid = blockIdx.x * 256 + threadIdx.x;
    for (; bits; bits &= bits - 1) {
        const int q = __ffsll(bits) - 1;
        const int e = ids[p.i_off + (q / 10) * p.i_row + q % 10];
        const int page = ((const int *)stg)[q];
        const uint4 *src = reinterpret_cast<const uint4 *>(tab[p.t_off + e].d);
        uint4 *dst = reinterpret_cast<uint4 *>(stg + CC_MOE_STAGE_MAP + (size_t)page * 256 + 2 * gu);
        const unsigned n = (unsigned)(dn / 16);
        for (unsigned i = tid; i < n; i += 4 * step) {
            uint4 r0 = src[i], r1, r2, r3;
            if (i + step < n) r1 = src[i + step];
            if (i + 2 * step < n) r2 = src[i + 2 * step];
            if (i + 3 * step < n) r3 = src[i + 3 * step];
            dst[i] = r0;
            if (i + step < n) dst[i + step] = r1;
            if (i + 2 * step < n) dst[i + 2 * step] = r2;
            if (i + 3 * step < n) dst[i + 3 * step] = r3;
        }
    }
}
template<int TG, int TU = TG>
__global__ static void __launch_bounds__(256) moe_bd_gu_k(const CcExpert *__restrict__ tab, const float *__restrict__ x,
        const int *__restrict__ ids, float *__restrict__ hid, CcMoe p, int lpr, int rw, const bd_u32 *__restrict__ btab,
        const char *__restrict__ stg, size_t sslot, int hmode) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    __shared__ CcExpert ke[CC_ROUTE_KMAX];
    __shared__ int kl[CC_ROUTE_KMAX];
    __shared__ float kg[CC_ROUTE_KMAX];
    __shared__ int s_any;
    int s = blockIdx.y, tid = threadIdx.x;
    if (tid == 0) s_any = 0;
    if (hmode != 0) __syncthreads();
    if (tid < p.K) {
        int e = ids[p.i_off + s * p.i_row + tid];
        int on = 0;
        CcExpert ex;
        if (e >= 0) {
            ex = tab[p.t_off + e];
            on = ex.g != nullptr && (hmode == 0 || (hmode == 1 ? !ex.host : ex.host != 0));
        }
        kl[tid] = on;
        if (on) {
            int pc = (hmode != 1 && stg) ? ((const int *)stg)[s * p.K + tid] : -1;
            if (pc >= 0) bd_stage_at(&ex, stg, sslot, pc);
            ke[tid] = ex;
            kg[tid] = moe_esc(tab, p, e).x;
            if (hmode != 0) s_any = 1;
        }
    }
    if (hmode != 0) {
        __syncthreads();
        if (!s_any) return;
        int upw = 8 * (32 / lpr), NU = p.K * p.I;
        if ((int)gridDim.x * upw >= NU) {
            int u0 = (int)blockIdx.x * upw, u1 = min(u0 + upw, NU) - 1;
            int k0 = u0 / p.I, k1 = u1 >= u0 ? u1 / p.I : -1, live_cta = 0;
            for (int k = k0; k <= k1; k++) live_cta |= kl[k];
            if (!live_cta) return;
        }
    }
    constexpr int TW = bd_tab_words(TG) + (TG == TU ? 0 : bd_tab_words(TU));
    BdTabs tb = bd_tables_fill<TG>(reinterpret_cast<bd_u32 *>(bd_sm4), btab);
    BdTabs ub = tb;
    if constexpr (TG != TU) ub = bd_tables_fill<TU>(reinterpret_cast<bd_u32 *>(bd_sm4) + bd_tab_words(TG), btab);
    const int urw = TU == TG ? rw : (p.D / 256 * 66 + 3) / 4;
    int nb = p.D / 32, qr = bd_xq_row(p.D);
    uint4 *xq = bd_sm4 + TW / 4;
    float *dx = reinterpret_cast<float *>(xq + qr);
    int *xs = reinterpret_cast<int *>(dx + nb);
    bdx_quant(x + p.x_off + (size_t)s * p.x_row, 1, p.D, xq, dx, xs);
    __syncthreads();
    BdX X = {xq, dx, xs, qr, nb};
    int lane = tid & 31, warp = tid >> 5, rps = 32 / lpr, sub = lane / lpr, ql = lane % lpr, nq = p.D / 32;
    int NU = p.K * p.I, stride = (int)gridDim.x * 8 * rps;
    for (int u0 = ((int)blockIdx.x * 8 + warp) * rps; u0 < NU; u0 += stride) {   /* uniform in the warp */
        int u = min(u0 + sub, NU - 1), k = u / p.I, o = u - k * p.I;
        bool live = u0 + sub < NU && kl[k];
        float g = 0.f, uu = 0.f;
        if (live) {
            const bd_u32 *wg = (const bd_u32 *)ke[k].g + (size_t)o * rw, *wu = (const bd_u32 *)ke[k].u + (size_t)o * urw;
            for (int q = ql; q < nq; q += lpr) { bdi_step<TG, 1>(wg, (bd_u32)q, X, 1, tb, &g); bdi_step<TU, 1>(wu, (bd_u32)q, X, 1, ub, &uu); }
        }
        g = mg_lanes_sum(g, lpr); uu = mg_lanes_sum(uu, lpr);
        if (ql == 0 && live) hid[((size_t)s * p.K + k) * p.I + o] = moe_glu(p, g * kg[k], uu * kg[k]);
    }
}
/* The first warp collects the live routes. Gate and up share each
 * quantized input. IQ2_S, IQ2_XS and IQ2_XXS use the sign tables,
 * while IQ3_XXS extracts its codes with a funnel shift. */
struct BdGuRoute { const bd_u32 *g[CC_ROUTE_KMAX], *u[CC_ROUTE_KMAX]; float scale[CC_ROUTE_KMAX]; unsigned live; };
struct BdGuAct { uint4 lo, hi; float dl; };
__device__ __forceinline__ uint2 bd_gu_iq2_prmt(const bd_u32 *grid, unsigned idx, unsigned sign_ctl) {
#if defined(__CUDA_ARCH__) && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    const unsigned sel = grid[idx] | sign_ctl;
    constexpr unsigned POS = 0x002b1908u, NEG = 0x00d5e7f8u;
    return make_uint2(__byte_perm(POS, NEG, sel), __byte_perm(POS, NEG, sel >> 16));
#else
    (void)grid; (void)idx; (void)sign_ctl;
    return make_uint2(0u, 0u);
#endif
}
template <int TG>
__host__ __device__ constexpr int moe_bd_gu_exact_tab_words() {
    return TG == 22 ? (1024 + 256) : TG == 17 ? (512 + 128) : TG == 16 ? (256 + 128) : TG == 18 ? 256 : 0;
}
template <int TG>
__host__ __device__ constexpr size_t moe_bd_gu_exact_smem(int D) {
    constexpr int TW = (moe_bd_gu_exact_tab_words<TG>() + 3) & ~3;
    return (size_t)TW * 4 + (size_t)bd_xq_row(D) * 16 + (size_t)(D / 32) * 4;
}
template <int TG>
__device__ __forceinline__ void moe_bd_gu_exact_tabs_fill(int tid, bd_u32 *sm, const bd_u32 *__restrict__ btab, const bd_u32 *&aux) {
    if constexpr (TG == 22) {
        for (int i = tid; i < 1024; i += 256) sm[i] = __ldg(btab + BDT_GU_SEL22 + i);
        for (int i = tid; i < 256; i += 256) sm[1024 + i] = __ldg(btab + BDT_GU_SIGN256 + i);
        aux = sm + 1024;
    } else if constexpr (TG == 17) {
        for (int i = tid; i < 512; i += 256) sm[i] = __ldg(btab + BDT_GU_SEL17 + i);
        for (int i = tid; i < 128; i += 256) sm[512 + i] = __ldg(btab + BDT_GU_SIGN128 + i);
        aux = sm + 512;
    } else if constexpr (TG == 16) {
        for (int i = tid; i < 256; i += 256) sm[i] = __ldg(btab + BDT_GU_SEL16 + i);
        for (int i = tid; i < 128; i += 256) sm[256 + i] = __ldg(btab + BDT_GU_SIGN128 + i);
        aux = sm + 256;
    } else if constexpr (TG == 18) {
        for (int i = tid; i < 256; i += 256) sm[i] = __ldg(btab + BDT_IQ3XXS + i);
        aux = nullptr;
    }
}
template <int TG, typename RowPtr = const bd_u32 *>
__device__ __forceinline__ float moe_bd_gu_exact_step(RowPtr W, int q, const bd_u32 *grid, const bd_u32 *aux, const BdGuAct &a, float acc) {
    bd_u32 b = (bd_u32)q >> 3, ib = (bd_u32)q & 7u;
    if constexpr (TG == 22) {
        bd_u32 base = b * 82u;
        bd_u32 ix = bd_ldu(W, base + 2u + 4u * ib), sg = bd_ldu(W, base + 34u + 4u * ib);
        bd_u32 hb = bd_u8at(W, base + 66u + ib), scb = bd_u8at(W, base + 74u + ib);
        float d = bd_f16at(W, base);
        int s0 = 0, s1 = 0;
        uint2 w0 = bd_gu_iq2_prmt(grid, (ix & 255u) | ((hb & 3u) << 8), aux[sg & 255u]);
        s0 = bd_dp4a((int)w0.x, (int)a.lo.x, s0); s0 = bd_dp4a((int)w0.y, (int)a.lo.y, s0);
        uint2 w1 = bd_gu_iq2_prmt(grid, ((ix >> 8) & 255u) | (((hb >> 2) & 3u) << 8), aux[(sg >> 8) & 255u]);
        s0 = bd_dp4a((int)w1.x, (int)a.lo.z, s0); s0 = bd_dp4a((int)w1.y, (int)a.lo.w, s0);
        uint2 w2 = bd_gu_iq2_prmt(grid, ((ix >> 16) & 255u) | (((hb >> 4) & 3u) << 8), aux[(sg >> 16) & 255u]);
        s1 = bd_dp4a((int)w2.x, (int)a.hi.x, s1); s1 = bd_dp4a((int)w2.y, (int)a.hi.y, s1);
        uint2 w3 = bd_gu_iq2_prmt(grid, ((ix >> 24) & 255u) | (((hb >> 6) & 3u) << 8), aux[(sg >> 24) & 255u]);
        s1 = bd_dp4a((int)w3.x, (int)a.hi.z, s1); s1 = bd_dp4a((int)w3.y, (int)a.hi.w, s1);
        float c0 = d * (0.5f + (float)(scb & 15u)) * 0.25f, c1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
        return bdi_upd_2(acc, a.dl, c0, c1, s0, s1);
    } else if constexpr (TG == 17) {
        bd_u32 base = b * 74u;
        bd_u32 i0 = bd_ldu(W, base + 2u + 8u * ib), i1 = bd_ldu(W, base + 6u + 8u * ib), scb = bd_u8at(W, base + 66u + ib);
        float d = bd_f16at(W, base);
        int s0 = 0, s1 = 0;
        bd_u32 e0 = i0 & 0xFFFFu, e1 = i0 >> 16, e2 = i1 & 0xFFFFu, e3 = i1 >> 16;
        uint2 w0 = bd_gu_iq2_prmt(grid, e0 & 511u, aux[e0 >> 9]);
        s0 = bd_dp4a((int)w0.x, (int)a.lo.x, s0); s0 = bd_dp4a((int)w0.y, (int)a.lo.y, s0);
        uint2 w1 = bd_gu_iq2_prmt(grid, e1 & 511u, aux[e1 >> 9]);
        s0 = bd_dp4a((int)w1.x, (int)a.lo.z, s0); s0 = bd_dp4a((int)w1.y, (int)a.lo.w, s0);
        uint2 w2 = bd_gu_iq2_prmt(grid, e2 & 511u, aux[e2 >> 9]);
        s1 = bd_dp4a((int)w2.x, (int)a.hi.x, s1); s1 = bd_dp4a((int)w2.y, (int)a.hi.y, s1);
        uint2 w3 = bd_gu_iq2_prmt(grid, e3 & 511u, aux[e3 >> 9]);
        s1 = bd_dp4a((int)w3.x, (int)a.hi.z, s1); s1 = bd_dp4a((int)w3.y, (int)a.hi.w, s1);
        float c0 = d * (0.5f + (float)(scb & 15u)) * 0.25f, c1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
        return bdi_upd_2(acc, a.dl, c0, c1, s0, s1);
    } else if constexpr (TG == 16) {
        bd_u32 base = b * 66u;
        bd_u32 i0 = bd_ldu(W, base + 2u + 8u * ib), i1 = bd_ldu(W, base + 6u + 8u * ib);
        int s = 0;
        uint2 w0 = bd_gu_iq2_prmt(grid, i0 & 255u, aux[i1 & 127u]);
        s = bd_dp4a((int)w0.x, (int)a.lo.x, s); s = bd_dp4a((int)w0.y, (int)a.lo.y, s);
        uint2 w1 = bd_gu_iq2_prmt(grid, (i0 >> 8) & 255u, aux[(i1 >> 7) & 127u]);
        s = bd_dp4a((int)w1.x, (int)a.lo.z, s); s = bd_dp4a((int)w1.y, (int)a.lo.w, s);
        uint2 w2 = bd_gu_iq2_prmt(grid, (i0 >> 16) & 255u, aux[(i1 >> 14) & 127u]);
        s = bd_dp4a((int)w2.x, (int)a.hi.x, s); s = bd_dp4a((int)w2.y, (int)a.hi.y, s);
        uint2 w3 = bd_gu_iq2_prmt(grid, (i0 >> 24) & 255u, aux[(i1 >> 21) & 127u]);
        s = bd_dp4a((int)w3.x, (int)a.hi.z, s); s = bd_dp4a((int)w3.y, (int)a.hi.w, s);
        float dq = bd_f16at(W, base) * (0.5f + (float)(i1 >> 28)) * 0.25f;
        return bdi_upd_1(acc, a.dl, dq, s);
    } else if constexpr (TG == 18) {
        bd_u32 base = b * 98u;
        bd_u32 a0 = (base + 2u + 8u * ib) >> 2, sh = ((b ^ 1u) & 1u) << 4;
        bd_u32 w0 = bd_w(W, a0), w1 = bd_w(W, a0 + 1u), w2 = bd_w(W, a0 + 2u);
        bd_u32 g0 = bd_fsr(w0, w1, sh), g1 = bd_fsr(w1, w2, sh);
        bd_u32 aa = bd_ldu(W, base + 66u + 4u * ib);
        auto ks = [](bd_u32 u) -> bd_u32 { return u | ((__popc(u) & 1u) << 7); };
        int s = 0;
        bd_u32 s0 = ks(aa & 127u);
        s = bd_dp4a((int)bdi_neg(grid[g0 & 255u], s0), (int)a.lo.x, s);
        s = bd_dp4a((int)bdi_neg(grid[(g0 >> 8) & 255u], s0 >> 4), (int)a.lo.y, s);
        bd_u32 s1 = ks((aa >> 7) & 127u);
        s = bd_dp4a((int)bdi_neg(grid[(g0 >> 16) & 255u], s1), (int)a.lo.z, s);
        s = bd_dp4a((int)bdi_neg(grid[(g0 >> 24) & 255u], s1 >> 4), (int)a.lo.w, s);
        bd_u32 s2 = ks((aa >> 14) & 127u);
        s = bd_dp4a((int)bdi_neg(grid[g1 & 255u], s2), (int)a.hi.x, s);
        s = bd_dp4a((int)bdi_neg(grid[(g1 >> 8) & 255u], s2 >> 4), (int)a.hi.y, s);
        bd_u32 s3 = ks((aa >> 21) & 127u);
        s = bd_dp4a((int)bdi_neg(grid[(g1 >> 16) & 255u], s3), (int)a.hi.z, s);
        s = bd_dp4a((int)bdi_neg(grid[(g1 >> 24) & 255u], s3 >> 4), (int)a.hi.w, s);
        float dq = bd_f16at(W, base) * (0.5f + (float)(aa >> 28)) * 0.5f;
        return bdi_upd_1(acc, a.dl, dq, s);
    }
    return acc;
}
template <int TG>
__global__ static void __launch_bounds__(256) moe_bd_gu_exact_k(const CcExpert *__restrict__ tab, const float *__restrict__ x,
        const int *__restrict__ ids, float *__restrict__ hid, CcMoe p, int lpr, int rw, const bd_u32 *__restrict__ btab,
        const char *__restrict__ stg, size_t sslot, int hmode) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    __shared__ BdGuRoute rt;
    int s = (int)blockIdx.y, tid = (int)threadIdx.x;
    if (tid < 32) {
        int on = 0;
        if (tid < p.K) {
            int e = ids[p.i_off + s * p.i_row + tid];
            if (e >= 0) {
                CcExpert ex = tab[p.t_off + e];
                on = ex.g != nullptr && (hmode == 0 || (hmode == 1 ? !ex.host : ex.host != 0));
                if (on) {
                    int pc = (hmode != 1 && stg) ? ((const int *)stg)[s * p.K + tid] : -1;
                    if (pc >= 0) bd_stage_at(&ex, stg, sslot, pc);
                    rt.g[tid] = (const bd_u32 *)ex.g;
                    rt.u[tid] = (const bd_u32 *)ex.u;
                    rt.scale[tid] = moe_esc(tab, p, e).x;
                }
            }
        }
        unsigned mask = __ballot_sync(0xffffffffu, on);
        if (tid == 0) rt.live = mask;
    }
    __syncthreads();
    unsigned live_mask = rt.live;
    if (!live_mask) return;
    {
        int upw = 8 * (32 / lpr), NU = p.K * p.I;
        if ((int)gridDim.x * upw >= NU) {
            int u0 = (int)blockIdx.x * upw, u1 = min(u0 + upw, NU) - 1;
            int k0 = u0 / p.I, k1 = u1 >= u0 ? u1 / p.I : -1;
            unsigned span = k1 >= k0 ? ((k1 - k0 >= 31) ? (~0u << k0) : (((2u << (k1 - k0)) - 1u) << k0)) : 0u;
            if ((live_mask & span) == 0u) return;
        }
    }
    constexpr int TW = (moe_bd_gu_exact_tab_words<TG>() + 3) & ~3;
    bd_u32 *sm = reinterpret_cast<bd_u32 *>(bd_sm4);
    const bd_u32 *grid = sm, *aux = nullptr;
    moe_bd_gu_exact_tabs_fill<TG>(tid, sm, btab, aux);
    int nb = p.D / 32, qr = bd_xq_row(p.D);
    uint4 *xq = bd_sm4 + TW / 4;
    float *dx = reinterpret_cast<float *>(xq + qr);
    bdx_quant(x + p.x_off + (size_t)s * p.x_row, 1, p.D, xq, dx, nullptr);
    __syncthreads();
    int lane = tid & 31, warp = tid >> 5, rps = 32 / lpr, sub = lane / lpr, ql = lane % lpr;
    int NU = p.K * p.I, stride = (int)gridDim.x * 8 * rps;
    for (int u0 = ((int)blockIdx.x * 8 + warp) * rps; u0 < NU; u0 += stride) {
        int u = min(u0 + sub, NU - 1), k = u / p.I, o = u - k * p.I;
        bool live = u0 + sub < NU && ((live_mask >> k) & 1u);
        float g = 0.f, uu = 0.f;
        if (live) {
            const bd_u32 *wg = rt.g[k] + (size_t)o * rw, *wu = rt.u[k] + (size_t)o * rw;
            for (int q = ql; q < nb; q += lpr) {
                BdGuAct a = {xq[bd_x4(2 * q)], xq[bd_x4(2 * q + 1)], dx[q]};
                g = moe_bd_gu_exact_step<TG>(wg, q, grid, aux, a, g);
                uu = moe_bd_gu_exact_step<TG>(wu, q, grid, aux, a, uu);
            }
        }
        g = mg_lanes_sum(g, lpr); uu = mg_lanes_sum(uu, lpr);
        if (ql == 0 && live) hid[((size_t)s * p.K + k) * p.I + o] = moe_glu(p, g * rt.scale[k], uu * rt.scale[k]);
    }
}
/* Direct 1-CTA -> 1-slot routed GU GEMV (COLI_CUDA_MOE_DIRECT_SLOT): 0 B static BdGuRoute shared memory
 * (4 -> 5 CTA/SM on sm_80), immediate inactive-slot exit across all hmode before LUT/BdX, and 8-lane bdx_quant8. */
template <int TG, int LPR>
__global__ static void __launch_bounds__(256, 4) moe_bd_gu_direct_k(const CcExpert *__restrict__ tab, const float *__restrict__ x,
        const int *__restrict__ ids, float *__restrict__ hid, CcMoe p, int rw, const bd_u32 *__restrict__ btab,
        const char *__restrict__ stg, size_t sslot, int hmode) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    const int tid = (int)threadIdx.x, s = (int)blockIdx.y;
    const int row0 = (int)blockIdx.x * (256 / LPR), k = row0 / p.I;
    const int e = ids[p.i_off + s * p.i_row + k];
    if (e < 0) return;
    CcExpert ex = tab[p.t_off + e];
    if (!ex.g || (hmode == 1 && ex.host) || (hmode == 2 && !ex.host)) return;
    const int pc = (hmode != 1 && stg) ? ((const int *)stg)[s * p.K + k] : -1;
    if (pc >= 0) bd_stage_at(&ex, stg, sslot, pc);
    const float esc = moe_esc(tab, p, e).x;
    constexpr int TW = (moe_bd_gu_exact_tab_words<TG>() + 3) & ~3;
    bd_u32 *sm = reinterpret_cast<bd_u32 *>(bd_sm4);
    const bd_u32 *grid = sm, *aux = nullptr;
    moe_bd_gu_exact_tabs_fill<TG>(tid, sm, btab, aux);
    const int nb = p.D / 32, qr = bd_xq_row(p.D);
    uint4 *xq = bd_sm4 + TW / 4;
    float *dx = reinterpret_cast<float *>(xq + qr);
    bdx_quant8(x + p.x_off + (size_t)s * p.x_row, 1, p.D, xq, dx, nullptr);
    __syncthreads();
    const int o = row0 + tid / LPR - k * p.I, ql = tid % LPR;
    const bd_u32 *wg = (const bd_u32 *)ex.g + (size_t)o * rw, *wu = (const bd_u32 *)ex.u + (size_t)o * rw;
    float g = 0.f, uu = 0.f;
    for (int q = ql; q < nb; q += LPR) {
        BdGuAct a = {xq[bd_x4(2 * q)], xq[bd_x4(2 * q + 1)], dx[q]};
        g = moe_bd_gu_exact_step<TG>(wg, q, grid, aux, a, g);
        uu = moe_bd_gu_exact_step<TG>(wu, q, grid, aux, a, uu);
    }
    g = mg_lanes_sum(g, LPR); uu = mg_lanes_sum(uu, LPR);
    if (ql == 0) hid[((size_t)s * p.K + k) * p.I + o] = moe_glu(p, g * esc, uu * esc);
}
/* Direct 1-CTA -> 32-row routed GU GEMV (LPR=16, 2 rows/thread-group) sharing BdGuAct in registers and optionally
 * fusing exact 32-element bdx_quant8 into packed hid[j*I] (11*(I/32) u32s, 0 padding) for zero-re-quant DN loads. */
/* With exactly five 16-lane steps on A100, the two IQ2 formats do
 * better with more registers. For IQ3_XXS, let 512 threads handle one
 * pair each and unroll the steps. Both keep the same reduction tree and
 * the same group of 32 values for the down activation. Compact gives
 * the compiler a three-block register budget, uses 256 threads also for
 * IQ3_XXS and shares each activation block between a pair of lanes. */
template <int TG, bool PREQ_BDX, bool L2CS = false, int NT = 0, bool Compact = false>
__global__ static void __launch_bounds__((NT ? NT : 256), (Compact ? 3 : NT ? 2 : 4)) moe_bd_gu_direct_pair2_k(const CcExpert *__restrict__ tab, const float *__restrict__ x,
        const int *__restrict__ ids, float *__restrict__ hid, CcMoe p, int words, const bd_u32 *__restrict__ btab,
        const char *__restrict__ stg, size_t sslot, int hmode) {
    COLI_PDL_WAIT();
    static_assert(!NT || (PREQ_BDX && L2CS && ((NT == 512 && TG == 18) ||
                                               (NT == 256 && (TG == 16 || TG == 17 || TG == 22 || (Compact && TG == 18))))));
    constexpr int row_bytes = 2560 / BD_BLK[TG] * BD_BYTES[TG];
    static_assert(!NT || (2560 % BD_BLK[TG] == 0 && row_bytes % 4 == 0));
    const int rw = NT ? row_bytes / 4 : words;
    const int width = NT ? 2560 : p.D;
    extern __shared__ uint4 bd_sm4[];
    const int tid = (int)threadIdx.x, s = (int)blockIdx.y;
    const int row0 = (int)blockIdx.x * 32, k = row0 / p.I;
    const int e = ids[p.i_off + s * p.i_row + k];
    if (e < 0) return;
    CcExpert ex = tab[p.t_off + e];
    if (!ex.g || (hmode == 1 && ex.host) || (hmode == 2 && !ex.host)) return;
    const int pc = (hmode != 1 && stg) ? ((const int *)stg)[s * p.K + k] : -1;
    if (pc >= 0) bd_stage_at(&ex, stg, sslot, pc);
    const float esc = moe_esc(tab, p, e).x;
    constexpr int TW = (moe_bd_gu_exact_tab_words<TG>() + 3) & ~3;
    bd_u32 *sm = reinterpret_cast<bd_u32 *>(bd_sm4);
    const bd_u32 *grid = sm, *aux = nullptr;
    moe_bd_gu_exact_tabs_fill<TG>(tid, sm, btab, aux);
    const int nb = width / 32, qr = bd_xq_row(width);
    uint4 *xq = bd_sm4 + TW / 4;
    float *dx = reinterpret_cast<float *>(xq + qr);
    if constexpr (Compact)
        q38_quant_pair<2560, false>(x + p.x_off + (size_t)s * p.x_row, xq, dx, nullptr);
    else
        bdx_quant8(x + p.x_off + (size_t)s * p.x_row, 1, width, xq, dx, nullptr);
    __syncthreads();
    const int o0 = row0 - k * p.I + (tid >> 4), ql = tid & 15;
    const size_t stride_w = (size_t)16 * rw;
    const bd_u32 *wg0 = (const bd_u32 *)ex.g + (size_t)o0 * rw, *wu0 = (const bd_u32 *)ex.u + (size_t)o0 * rw;
    float g0 = 0.f, u0 = 0.f, g1 = 0.f, u1 = 0.f;
    constexpr int steps = NT == 512 ? 5 : 1;
    #pragma unroll steps
    for (int q = ql; q < nb; q += 16) {
        BdGuAct a = {xq[bd_x4(2 * q)], xq[bd_x4(2 * q + 1)], dx[q]};
        if constexpr (L2CS) {
            g0 = moe_bd_gu_exact_step<TG, BdCsRow>(BdCsRow{wg0}, q, grid, aux, a, g0);
            u0 = moe_bd_gu_exact_step<TG, BdCsRow>(BdCsRow{wu0}, q, grid, aux, a, u0);
            if constexpr (NT != 512) {
                g1 = moe_bd_gu_exact_step<TG, BdCsRow>(BdCsRow{wg0 + stride_w}, q, grid, aux, a, g1);
                u1 = moe_bd_gu_exact_step<TG, BdCsRow>(BdCsRow{wu0 + stride_w}, q, grid, aux, a, u1);
            }
        } else {
            g0 = moe_bd_gu_exact_step<TG>(wg0, q, grid, aux, a, g0);
            u0 = moe_bd_gu_exact_step<TG>(wu0, q, grid, aux, a, u0);
            g1 = moe_bd_gu_exact_step<TG>(wg0 + stride_w, q, grid, aux, a, g1);
            u1 = moe_bd_gu_exact_step<TG>(wu0 + stride_w, q, grid, aux, a, u1);
        }
    }
    g0 = mg_lanes_sum(g0, 16); u0 = mg_lanes_sum(u0, 16);
    if constexpr (NT != 512) { g1 = mg_lanes_sum(g1, 16); u1 = mg_lanes_sum(u1, 16); }
    if constexpr (!PREQ_BDX) {
        if (ql == 0) {
            hid[((size_t)s * p.K + k) * p.I + o0] = moe_glu(p, g0 * esc, u0 * esc);
            hid[((size_t)s * p.K + k) * p.I + o0 + 16] = moe_glu(p, g1 * esc, u1 * esc);
        }
    } else {
        __syncthreads();
        float *f_sm = reinterpret_cast<float *>(bd_sm4);
        if (ql == 0) {
            const int sub = tid >> 4;
            f_sm[sub] = moe_glu(p, g0 * esc, u0 * esc);
            if constexpr (NT != 512) f_sm[16 + sub] = moe_glu(p, g1 * esc, u1 * esc);
        }
        __syncthreads();
        if (tid < 8) {
            const int b = (row0 - k * p.I) >> 5;
            const int nb_i = p.I >> 5;
            bd_u32 *slot_u32 = reinterpret_cast<bd_u32 *>(hid + ((size_t)s * p.K + k) * p.I);
            const float4 v = reinterpret_cast<const float4 *>(f_sm)[tid];
            float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            m = fmaxf(0.f, m);
            #pragma unroll
            for (int sh = 4; sh > 0; sh >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, sh, 8));
            const float id = m > 0.f ? __fdiv_rn(127.f, m) : 0.f;
            auto code = [&](float f) -> int {
                int a = __float2int_rn(__fmul_rn(f, id));
                return a > 127 ? 127 : a < -127 ? -127 : a;
            };
            const int a = code(v.x), c = code(v.y), d = code(v.z), e2 = code(v.w);
            const bd_u32 w = ((bd_u32)a & 255u) | (((bd_u32)c & 255u) << 8) | (((bd_u32)d & 255u) << 16) | (((bd_u32)e2 & 255u) << 24);
            slot_u32[8 * b + tid] = w;
            if (tid == 0) reinterpret_cast<float *>(slot_u32 + 8 * nb_i)[b] = __fdiv_rn(m, 127.f);
            int sum = a + c + d + e2;
            sum += __shfl_xor_sync(0xffu, sum, 2, 8);
            sum += __shfl_xor_sync(0xffu, sum, 1, 8);
            if ((tid & 3) == 0) reinterpret_cast<int *>(slot_u32 + 9 * nb_i)[2 * b + (tid >> 2)] = sum;
        }
    }
}
template<int TD, bool FAST = true>
__global__ static void __launch_bounds__(256) moe_bd_dn_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
        float *__restrict__ hid, CcMoe p, int lpr, int tiles, int rw, const bd_u32 *__restrict__ btab,
        const char *__restrict__ stg, size_t sslot, int hmode) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    int wgi = (int)(blockIdx.x + blockIdx.y * gridDim.x), j = wgi / tiles, tile = wgi - j * tiles;
    if (j >= p.S * p.K) return;
    int s = j / p.K, k = j - s * p.K, e = ids[p.i_off + s * p.i_row + k];
    if (e < 0) return;
    CcExpert ex = tab[p.t_off + e];
    if (!ex.g || (hmode == 1 && ex.host) || (hmode == 2 && !ex.host)) return;
    int pc = (hmode != 1 && stg) ? ((const int *)stg)[j] : -1;
    if (pc >= 0) bd_stage_at(&ex, stg, sslot, pc);
    constexpr int TW = bd_tab_words(TD);
    BdTabs tb = bd_tables_fill<TD>(reinterpret_cast<bd_u32 *>(bd_sm4), btab);
    int nb = p.I / 32, qr = bd_xq_row(p.I);
    uint4 *xq = bd_sm4 + TW / 4;
    float *dx = reinterpret_cast<float *>(xq + qr);
    int *xs = reinterpret_cast<int *>(dx + nb);
    bdx_quant(hid + (size_t)j * p.I, 1, p.I, xq, dx, xs);
    __syncthreads();
    BdX X = {xq, dx, xs, qr, nb};
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rps = 32 / lpr, sub = lane / lpr, ql = lane % lpr, nq = p.I / 32;
    int per_tile = (p.D + tiles - 1) / tiles, lo = tile * per_tile, hi = min(lo + per_tile, p.D);
    size_t dn = (size_t)p.S * p.K * p.I;
    for (int o0 = lo + warp * rps; o0 < hi; o0 += 8 * rps) {   /* uniform in the warp */
        int o = o0 + sub;
        bool live = o < hi;
        float v = 0.f;
        if (live) {
            const bd_u32 *wd = (const bd_u32 *)ex.d + (size_t)o * rw;
            for (int q = ql; q < nq; q += lpr) bdi_step<TD, 1, FAST>(wd, (bd_u32)q, X, 1, tb, &v);
        }
        v = mg_lanes_sum(v, lpr);
        if (ql == 0 && live) hid[dn + (size_t)j * p.D + o] = v;
    }
}
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* The gate/up kernel stores one activation per 640-value row. Permute
 * its bytes once per tile so each DP4A consumes a whole field of the
 * packed weights. Only the integer terms within a dot change places. */
template<int T>
__device__ __forceinline__ void q38_down_input(uint4 *xp, float *dx, int *xs, const unsigned *src) {
    constexpr int nb = 640 / 32;
    const int t = threadIdx.x;
    if constexpr (T == 20) {
        // IQ4_NL packs values i and i+16 into one byte.
        if (t < 4 * nb) {
            const int q = t / 4, j = t % 4;
            const unsigned lo = __ldg(src + 8*q + j), hi = __ldg(src + 8*q + j + 4);
            unsigned *p = reinterpret_cast<unsigned *>(xp + bd_x4(2*q + j/2)) + 2*(j & 1);
            p[0] = __byte_perm(lo, hi, 0x5140);
            p[1] = __byte_perm(lo, hi, 0x7362);
        }
    } else {
        // Q2_0 places four consecutive values in each byte. Transpose
        // each 4x4 byte tile so the same shift applies to all four lanes.
        if (t < 2 * nb) {
            const uint4 v = __ldg(reinterpret_cast<const uint4 *>(src) + t);
            const unsigned a = __byte_perm(v.x, v.y, 0x5140), b = __byte_perm(v.x, v.y, 0x7362);
            const unsigned c = __byte_perm(v.z, v.w, 0x5140), d = __byte_perm(v.z, v.w, 0x7362);
            xp[bd_x4(t)] = make_uint4(__byte_perm(a, c, 0x5410), __byte_perm(a, c, 0x7632),
                                      __byte_perm(b, d, 0x5410), __byte_perm(b, d, 0x7632));
        }
    }
    const int q = t - 96;
    if ((unsigned)q < nb) {
        dx[q] = __ldg(reinterpret_cast<const float *>(src + 8 * nb) + q);
        if constexpr (T == 42) xs[q] = (int)(__ldg(src + 9 * nb + 2*q) + __ldg(src + 9 * nb + 2*q + 1));
    }
}

template<int T>
__device__ __forceinline__ float q38_down_dot(BdCsRow w, int q, const BdX &a, float v) {
    int x[8];
    bdx_step8(a, 0, q, x);
    int sum = 0;
    if constexpr (T == 20) {
        const unsigned base = (q * 18u) >> 2, sh = (q & 1) * 16;
        unsigned prev = bd_w(w, base);
        const float d = bd_h2f(prev >> sh);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned next = bd_w(w, base + j + 1), z = bd_fsrc(prev, next, sh + 16);
            int l, h;
            bdi_kv8t<BD_KV4_0, BD_KV4_1, BD_KV4_2, BD_KV4_3, true>(z, l, h);
            sum = bd_dp4a(l, x[2*j], sum);
            sum = bd_dp4a(h, x[2*j+1], sum);
            prev = next;
        }
        return bdi_upd_1(v, a.dx[q], d, sum);
    } else {
        // Two activation blocks share a scale. The three overlapping
        // word loads stay inside their 18-byte block and its neighbour.
        const unsigned b = (q >> 1) * 9 / 2, sh = (q & 2) * 8;
        const unsigned base = b + (q & 1) * 2;
        const unsigned z0 = bd_w(w, base), z1 = bd_w(w, base + 1), z2 = bd_w(w, base + 2);
        const float d = bd_h2f(bd_w(w, b) >> sh);
        const unsigned l = bd_fsrc(z0, z1, 16 + sh), h = bd_fsrc(z1, z2, 16 + sh);
        sum = -a.xs[q];
        #pragma unroll
        for (int j = 0; j < 4; ++j) sum = bd_dp4a((int)((l >> (j * 2)) & 0x03030303u), x[j], sum);
        #pragma unroll
        for (int j = 0; j < 4; ++j) sum = bd_dp4a((int)((h >> (j * 2)) & 0x03030303u), x[4+j], sum);
        return v + a.dx[q] * d * (float)sum;
    }
}
#endif
template<int TD, int LPR, bool L2CS = false, bool Fixed = false, bool Packed = false>
__global__ static void __launch_bounds__(256, (Fixed && !Packed ? 3 : 4)) moe_bd_dn_direct_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
        float *__restrict__ hid, CcMoe p, int tiles, int rw, const bd_u32 *__restrict__ btab,
        const char *__restrict__ stg, size_t sslot, int hmode, int preq) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    if constexpr (Fixed) {
        constexpr int row_bytes = 640 / BD_BLK[TD] * BD_BYTES[TD];
        static_assert(LPR == 4 && L2CS && 640 % BD_BLK[TD] == 0 && row_bytes % 4 == 0);
        p.D = 2560; p.I = 640; p.K = 10;
        tiles = 40; rw = row_bytes / 4;
    }
    int wgi = (int)(blockIdx.x + blockIdx.y * gridDim.x), j = wgi / tiles, tile = wgi - j * tiles;
    if (j >= p.S * p.K) return;
    int s = j / p.K, k = j - s * p.K, e = ids[p.i_off + s * p.i_row + k];
    if (e < 0) return;
    CcExpert ex = tab[p.t_off + e];
    if (!ex.g || (hmode == 1 && ex.host) || (hmode == 2 && !ex.host)) return;
    int pc = (hmode != 1 && stg) ? ((const int *)stg)[j] : -1;
    if (pc >= 0) bd_stage_at(&ex, stg, sslot, pc);
    constexpr int TW = bd_tab_words(TD);
    BdTabs tb = bd_tables_fill<TD>(reinterpret_cast<bd_u32 *>(bd_sm4), btab);
    int nb = p.I / 32, qr = bd_xq_row(p.I);
    uint4 *xq = bd_sm4 + TW / 4;
    float *dx = reinterpret_cast<float *>(xq + qr);
    int *xs = reinterpret_cast<int *>(dx + nb);
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if constexpr (Packed) {
        static_assert(Fixed && (TD == 20 || TD == 42), "packed down format");
        q38_down_input<TD>(xq, dx, xs, reinterpret_cast<const unsigned *>(hid + (size_t)j * p.I));
    } else
#endif
    if (Fixed || preq) {
        const bd_u32 *src = reinterpret_cast<const bd_u32 *>(hid + (size_t)j * p.I);
        const int qwords = 8 * nb, dwords = 9 * nb, tot = 11 * nb;
        for (int i = (int)threadIdx.x; i < tot; i += 256) {
            const bd_u32 v = __ldg(src + i);
            if (i < qwords) reinterpret_cast<bd_u32 *>(xq + bd_x4(i >> 2))[i & 3] = v;
            else if (i < dwords) reinterpret_cast<bd_u32 *>(dx)[i - qwords] = v;
            else reinterpret_cast<bd_u32 *>(xs)[i - dwords] = v;
        }
    } else {
        bdx_quant8(hid + (size_t)j * p.I, 1, p.I, xq, dx, xs);
    }
    __syncthreads();
    BdX X = {xq, dx, xs, qr, nb};
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rps = 32 / LPR, sub = lane / LPR, ql = lane % LPR, nq = p.I / 32;
    const int per_tile = (p.D + tiles - 1) / tiles, lo = tile * per_tile, hi = min(lo + per_tile, p.D);
    const size_t dn = (size_t)p.S * p.K * p.I;
    for (int o0 = lo + warp * rps; o0 < hi; o0 += 8 * rps) {
        const int o = o0 + sub;
        const bool live = o < hi;
        float v = 0.f;
        if (live) {
            const bd_u32 *wd = (const bd_u32 *)ex.d + (size_t)o * rw;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
            if constexpr (Packed) {
                #pragma unroll
                for (int q = ql; q < 20; q += LPR) v = q38_down_dot<TD>(BdCsRow{wd}, q, X, v);
            } else
#endif
            if constexpr (L2CS) {
                constexpr int steps = Fixed ? 5 : 1;
                #pragma unroll steps
                for (int q = ql; q < nq; q += LPR) bdi_step<TD, 1, true, BdCsRow>(BdCsRow{wd}, (bd_u32)q, X, 1, tb, &v);
            } else {
                for (int q = ql; q < nq; q += LPR) bdi_step<TD, 1, true>(wd, (bd_u32)q, X, 1, tb, &v);
            }
        }
        v = mg_lanes_sum(v, LPR);
        if (ql == 0 && live) hid[dn + (size_t)j * p.D + o] = v;
    }
}
static inline int bd_moe_direct_slot_on(void) {
    const char *e = getenv("COLI_CUDA_MOE_DIRECT_SLOT");
    return !(e && *e == '0');
}
static inline int bd_moe_gu_pair2_on(void) {
    const char *e = getenv("COLI_CUDA_MOE_GU_PAIR2");
    return !(e && *e == '0');
}
static inline int bd_moe_preq_bdx_on(void) {
    const char *e = getenv("COLI_CUDA_MOE_PREQ_BDX");
    return !(e && *e == '0');
}
static inline int bd_moe_l2_evict_on(void) {
    const char *e = getenv("COLI_CUDA_MOE_L2_EVICT");
    return !(e && *e == '0');
}
static uint64_t g_moe_direct_gu_launches = 0, g_moe_direct_dn_launches = 0;
static uint64_t g_moe_pair2_gu_launches = 0, g_moe_preq_launches = 0;
extern "C" uint64_t coli_cuda_lot23_launches(int kind) {
    return kind == 0 ? g_bd_cs_launches
         : kind == 1 ? g_moe_direct_gu_launches
         : kind == 2 ? g_moe_direct_dn_launches
         : kind == 3 ? g_moe_pair2_gu_launches
         : g_moe_preq_launches;
}
static int moe_bd_can_preq_bdx(const DeviceContext *ctx, const float *x, const float *hid,
                               const CcMoe *p, int tg, int td, size_t smem_max) {
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
    if (!bd_moe_direct_slot_on() || !bd_moe_gu_pair2_on() || !bd_moe_preq_bdx_on()) return 0;
    if (!ctx || ctx->compute_major < 8 || !ctx->bdgu_ready || p->K > 32 ||
        !(coli_cuda_decode_exact_mask() & COLI_DE_GU)) return 0;
    if (tg != 16 && tg != 17 && tg != 18 && tg != 22) return 0;
    if (!(td == 6 || td == 8 || td == 10 || td == 12 || td == 13 || td == 14 ||
          td == 16 || td == 18 || td == 20 || td == 22 || td == 23 || td == 40 || td == 42)) return 0;
    if ((td == 6 || td == 20) && !coli_cuda_bd_moe_down_on()) return 0;
    const int lpr_g = bd_lpr(p->D), lpr_d = bd_lpr(p->I);
    if (lpr_g != 16 || !(lpr_d == 4 || lpr_d == 8 || lpr_d == 16)) return 0;
    if (p->I <= 0 || (p->I % 32) != 0 || (p->K * p->I) / 32 > 1024) return 0;
    if ((((uintptr_t)(x + p->x_off)) & 15u) != 0 || (p->x_row & 3) != 0 || (((uintptr_t)hid) & 15u) != 0) return 0;
    const size_t sm_g = (tg == 22) ? moe_bd_gu_exact_smem<22>(p->D)
                      : (tg == 17) ? moe_bd_gu_exact_smem<17>(p->D)
                      : (tg == 16) ? moe_bd_gu_exact_smem<16>(p->D)
                      :              moe_bd_gu_exact_smem<18>(p->D);
    const size_t sm_d = (size_t)bd_tab_words(td) * 4 + bd_x_bytes(p->I, 1);
    return sm_g <= smem_max && sm_d <= smem_max;
#else
    (void)ctx; (void)x; (void)hid; (void)p; (void)tg; (void)td; (void)smem_max;
    return 0;
#endif
}
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* The fixed shape has 200 blocks and one shared-memory size per format.
 * Cache only the hardware decision. A reset can still change the option. */
template<int TG, int NT>
static bool q38_gu_one_wave(DeviceContext *ctx, size_t smem, int blocks) {
    static_assert(TG == 18 || TG == 22);
    int &choice = ctx->q38_gu_wave[TG == 18];
    if (!choice) {
        int original = 0, compact = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&original, moe_bd_gu_direct_pair2_k<TG, true, true, NT>, NT, smem) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&compact, moe_bd_gu_direct_pair2_k<TG, true, true, 256, true>, 256, smem) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        choice = q38_cuda_gu_compact(blocks, ctx->sms, original, compact) ? 1 : -1;
    }
    return choice > 0;
}
#endif
template<int TG>
static int moe_bd_gu_launch(DeviceContext *ctx, const CcExpert *tab, const float *x, const int *ids, float *hid, const CcMoe *p, const bd_u32 *btab,
                            size_t smem_max, const char *stg, size_t sslot, int hmode, int preq_bdx, cudaStream_t st) {
    int lpr = bd_lpr(p->D), upw = 8 * (32 / lpr), raw_nwg = (p->K * p->I + upw - 1) / upw, nwg = raw_nwg;   /* units a block */
    if (nwg > 1024) nwg = 1024;
    int rw = (int)((size_t)p->D / BD_BLK[TG] * BD_BYTES[TG] + 3) / 4;
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
    if constexpr (TG == 16 || TG == 17 || TG == 18 || TG == 22) {
        if (ctx && ctx->compute_major >= 8 && ctx->bdgu_ready && p->K <= 32 &&
            (coli_cuda_decode_exact_mask() & COLI_DE_GU)) {
            size_t sm_e = moe_bd_gu_exact_smem<TG>(p->D);
            if (sm_e <= smem_max) {
                if (bd_moe_direct_slot_on() && p->I > 0 && (p->I % upw) == 0 && raw_nwg <= 1024 &&
                    (((uintptr_t)(x + p->x_off)) & 15u) == 0 && (p->x_row & 3) == 0 &&
                    (lpr == 8 || lpr == 16 || lpr == 32)) {
                    g_moe_direct_gu_launches++;
                    if (lpr == 16 && bd_moe_gu_pair2_on() && (p->I % 32) == 0 &&
                        (p->K * p->I) / 32 <= 1024 && (preq_bdx || p->S >= 2)) {
                        const unsigned nwg2 = (unsigned)((p->K * p->I) / 32);
                        const int l2_cs = bd_moe_l2_evict_on();
                        g_moe_pair2_gu_launches++;
                        if (preq_bdx) {
                            g_moe_preq_launches++;
                            if (l2_cs) {
                                if (q38_cuda_experts(p->D, p->I, p->K, p->E)) {
                                    const char *opt = getenv("COLI_CUDA_Q38_GU");
                                    if (!opt || *opt != '0') {
                                        constexpr int nt = TG == 18 ? 512 : 256;
                                        /* Only trade registers for occupancy when that fits the complete
                                         * grid in one wave. The staged pass usually has few active blocks. */
                                        if constexpr (TG == 22 || TG == 18) {
                                            if (p->S == 1 && hmode != 2 &&
                                                q38_cuda_option("COLI_CUDA_Q38_GU_COMPACT", q38_cuda_auto()) &&
                                                q38_gu_one_wave<TG, nt>(ctx, sm_e, nwg2)) {
                                                coli_launch(moe_bd_gu_direct_pair2_k<TG, true, true, 256, true>, dim3(nwg2),
                                                            256, sm_e, st, tab, x, ids, hid, *p, rw, btab, stg, sslot, hmode);
                                                return 1;
                                            }
                                        }
                                        coli_launch(moe_bd_gu_direct_pair2_k<TG, true, true, nt>, dim3(nwg2, (unsigned)p->S),
                                                    nt, sm_e, st, tab, x, ids, hid, *p, rw, btab, stg, sslot, hmode);
                                        return 1;
                                    }
                                }
                                static unsigned rp2q_cs;
                                bd_smem_raise((const void *)moe_bd_gu_direct_pair2_k<TG, true, true>, sm_e, smem_max, &rp2q_cs);
                                coli_launch(moe_bd_gu_direct_pair2_k<TG, true, true>, dim3(nwg2, (unsigned)p->S), 256, sm_e, st, tab, x, ids, hid, *p, rw, btab, stg, sslot, hmode);
                            } else {
                                static unsigned rp2q;
                                bd_smem_raise((const void *)moe_bd_gu_direct_pair2_k<TG, true, false>, sm_e, smem_max, &rp2q);
                                coli_launch(moe_bd_gu_direct_pair2_k<TG, true, false>, dim3(nwg2, (unsigned)p->S), 256, sm_e, st, tab, x, ids, hid, *p, rw, btab, stg, sslot, hmode);
                            }
                        } else if (l2_cs) {
                            static unsigned rp2_cs;
                            bd_smem_raise((const void *)moe_bd_gu_direct_pair2_k<TG, false, true>, sm_e, smem_max, &rp2_cs);
                            coli_launch(moe_bd_gu_direct_pair2_k<TG, false, true>, dim3(nwg2, (unsigned)p->S), 256, sm_e, st, tab, x, ids, hid, *p, rw, btab, stg, sslot, hmode);
                        } else {
                            static unsigned rp2;
                            bd_smem_raise((const void *)moe_bd_gu_direct_pair2_k<TG, false, false>, sm_e, smem_max, &rp2);
                            coli_launch(moe_bd_gu_direct_pair2_k<TG, false, false>, dim3(nwg2, (unsigned)p->S), 256, sm_e, st, tab, x, ids, hid, *p, rw, btab, stg, sslot, hmode);
                        }
                        return 1;
                    }
                    if (lpr == 8) {
                        static unsigned r8;
                        bd_smem_raise((const void *)moe_bd_gu_direct_k<TG, 8>, sm_e, smem_max, &r8);
                        coli_launch(moe_bd_gu_direct_k<TG, 8>, dim3((unsigned)raw_nwg, (unsigned)p->S), 256, sm_e, st, tab, x, ids, hid, *p, rw, btab, stg, sslot, hmode);
                    } else if (lpr == 16) {
                        static unsigned r16;
                        bd_smem_raise((const void *)moe_bd_gu_direct_k<TG, 16>, sm_e, smem_max, &r16);
                        coli_launch(moe_bd_gu_direct_k<TG, 16>, dim3((unsigned)raw_nwg, (unsigned)p->S), 256, sm_e, st, tab, x, ids, hid, *p, rw, btab, stg, sslot, hmode);
                    } else {
                        static unsigned r32;
                        bd_smem_raise((const void *)moe_bd_gu_direct_k<TG, 32>, sm_e, smem_max, &r32);
                        coli_launch(moe_bd_gu_direct_k<TG, 32>, dim3((unsigned)raw_nwg, (unsigned)p->S), 256, sm_e, st, tab, x, ids, hid, *p, rw, btab, stg, sslot, hmode);
                    }
                    return 1;
                }
                static unsigned raised_e;
                bd_smem_raise((const void *)moe_bd_gu_exact_k<TG>, sm_e, smem_max, &raised_e);
                coli_launch(moe_bd_gu_exact_k<TG>, dim3((unsigned)nwg, (unsigned)p->S), 256, sm_e, st, tab, x, ids, hid, *p, lpr, rw, btab, stg, sslot, hmode);
                return 1;
            }
        }
    }
#else
    (void)ctx; (void)preq_bdx;
#endif
    size_t sm = (size_t)bd_tab_words(TG) * 4 + bd_x_bytes(p->D, 1);
    if (sm > smem_max) return 0;
    static unsigned raised;
    bd_smem_raise((const void *)moe_bd_gu_k<TG>, sm, smem_max, &raised);
    coli_launch(moe_bd_gu_k<TG>, dim3((unsigned)nwg, (unsigned)p->S), 256, sm, st, tab, x, ids, hid, *p, lpr, rw, btab, stg, sslot, hmode);
    return 1;
}
template<int TD>
static int moe_bd_dn_launch(const CcExpert *tab, const int *ids, float *hid, const CcMoe *p, const bd_u32 *btab,
                            size_t smem_max, const char *stg, size_t sslot, int hmode, int preq_bdx, cudaStream_t st) {
    size_t sm = (size_t)bd_tab_words(TD) * 4 + bd_x_bytes(p->I, 1);
    if (sm > smem_max) return 0;
    int lpr = bd_lpr(p->I), rpp = 8 * (32 / lpr), tiles = (p->D + rpp - 1) / rpp;   /* a down tile: one pass of the block */
    uint64_t nb = (uint64_t)p->S * p->K * tiles;
    unsigned gx = nb < 65535 ? (unsigned)nb : 65535u, gy = (unsigned)((nb + gx - 1) / gx);
    int rw = (int)((size_t)p->I / BD_BLK[TD] * BD_BYTES[TD] + 3) / 4;
    if constexpr (TD == 6 || TD == 20) {
        if (!coli_cuda_bd_moe_down_on()) {
            static unsigned raised_slow;
            bd_smem_raise((const void *)moe_bd_dn_k<TD, false>, sm, smem_max, &raised_slow);
            coli_launch(moe_bd_dn_k<TD, false>, dim3(gx, gy), 256, sm, st, tab, ids, hid, *p, lpr, tiles, rw, btab, stg, sslot, hmode);
            return 1;
        }
    }
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
    if constexpr (TD == 6 || TD == 8 || TD == 10 || TD == 12 || TD == 13 || TD == 14 ||
                  TD == 16 || TD == 18 || TD == 20 || TD == 22 || TD == 23 || TD == 40 || TD == 42) {
        if (bd_moe_direct_slot_on() && (((uintptr_t)hid) & 15u) == 0 && (p->I & 3) == 0 &&
            (lpr == 4 || lpr == 8 || lpr == 16)) {
            const int l2_cs = bd_moe_l2_evict_on();
            g_moe_direct_dn_launches++;
            if (lpr == 4) {
                if (l2_cs) {
                    if constexpr (640 % BD_BLK[TD] == 0) {
                        if (preq_bdx && q38_cuda_experts(p->D, p->I, p->K, p->E)) {
                            const char *opt = getenv("COLI_CUDA_Q38_DOWN");
                            if (!opt || *opt != '0') {
                                if constexpr (TD == 20 || TD == 42) {
                                    if (q38_cuda_option("COLI_CUDA_Q38_DOWN_PACK", q38_cuda_auto())) {
                                        coli_launch(moe_bd_dn_direct_k<TD, 4, true, true, true>, dim3(gx, gy), 256, sm, st,
                                                    tab, ids, hid, *p, tiles, rw, btab, stg, sslot, hmode, 1);
                                        return 1;
                                    }
                                }
                                coli_launch(moe_bd_dn_direct_k<TD, 4, true, true>, dim3(gx, gy), 256, sm, st,
                                            tab, ids, hid, *p, tiles, rw, btab, stg, sslot, hmode, 1);
                                return 1;
                            }
                        }
                    }
                    static unsigned r4_cs;
                    bd_smem_raise((const void *)moe_bd_dn_direct_k<TD, 4, true>, sm, smem_max, &r4_cs);
                    coli_launch(moe_bd_dn_direct_k<TD, 4, true>, dim3(gx, gy), 256, sm, st, tab, ids, hid, *p, tiles, rw, btab, stg, sslot, hmode, preq_bdx);
                } else {
                    static unsigned r4;
                    bd_smem_raise((const void *)moe_bd_dn_direct_k<TD, 4, false>, sm, smem_max, &r4);
                    coli_launch(moe_bd_dn_direct_k<TD, 4, false>, dim3(gx, gy), 256, sm, st, tab, ids, hid, *p, tiles, rw, btab, stg, sslot, hmode, preq_bdx);
                }
            } else if (lpr == 8) {
                if (l2_cs) {
                    static unsigned r8_cs;
                    bd_smem_raise((const void *)moe_bd_dn_direct_k<TD, 8, true>, sm, smem_max, &r8_cs);
                    coli_launch(moe_bd_dn_direct_k<TD, 8, true>, dim3(gx, gy), 256, sm, st, tab, ids, hid, *p, tiles, rw, btab, stg, sslot, hmode, preq_bdx);
                } else {
                    static unsigned r8;
                    bd_smem_raise((const void *)moe_bd_dn_direct_k<TD, 8, false>, sm, smem_max, &r8);
                    coli_launch(moe_bd_dn_direct_k<TD, 8, false>, dim3(gx, gy), 256, sm, st, tab, ids, hid, *p, tiles, rw, btab, stg, sslot, hmode, preq_bdx);
                }
            } else if (l2_cs) {
                static unsigned r16_cs;
                bd_smem_raise((const void *)moe_bd_dn_direct_k<TD, 16, true>, sm, smem_max, &r16_cs);
                coli_launch(moe_bd_dn_direct_k<TD, 16, true>, dim3(gx, gy), 256, sm, st, tab, ids, hid, *p, tiles, rw, btab, stg, sslot, hmode, preq_bdx);
            } else {
                static unsigned r16;
                bd_smem_raise((const void *)moe_bd_dn_direct_k<TD, 16, false>, sm, smem_max, &r16);
                coli_launch(moe_bd_dn_direct_k<TD, 16, false>, dim3(gx, gy), 256, sm, st, tab, ids, hid, *p, tiles, rw, btab, stg, sslot, hmode, preq_bdx);
            }
            return 1;
        }
    }
#else
    (void)preq_bdx;
#endif
    static unsigned raised;
    bd_smem_raise((const void *)moe_bd_dn_k<TD, true>, sm, smem_max, &raised);
    coli_launch(moe_bd_dn_k<TD, true>, dim3(gx, gy), 256, sm, st, tab, ids, hid, *p, lpr, tiles, rw, btab, stg, sslot, hmode);
    return 1;
}
#define BD_MOE_TYPES(X) X(6) X(7) X(8) X(10) X(11) X(12) X(13) X(14) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(40) X(42)
static int ensure_stage_stream(DeviceContext *ctx) {
    if (ctx->st_stage_ok) return 1;
    int lo = 0, hi = 0;
    (void)cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&ctx->st_stage, cudaStreamNonBlocking, hi) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    if (cudaStreamCreateWithPriority(&ctx->st_rows, cudaStreamNonBlocking, lo) != cudaSuccess) {
        cudaStreamDestroy(ctx->st_stage); ctx->st_stage = nullptr; (void)cudaGetLastError(); return 0;
    }
    if (cudaEventCreateWithFlags(&ctx->ev_routed, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->ev_staged, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->ev_sorted, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->ev_rows_gu, cudaEventDisableTiming) != cudaSuccess) {
        if (ctx->ev_routed) cudaEventDestroy(ctx->ev_routed);
        if (ctx->ev_staged) cudaEventDestroy(ctx->ev_staged);
        if (ctx->ev_sorted) cudaEventDestroy(ctx->ev_sorted);
        if (ctx->ev_rows_gu) cudaEventDestroy(ctx->ev_rows_gu);
        ctx->ev_rows_gu = nullptr;
        cudaStreamDestroy(ctx->st_rows);
        cudaStreamDestroy(ctx->st_stage);
        ctx->st_stage = nullptr; ctx->st_rows = nullptr; ctx->ev_routed = ctx->ev_staged = ctx->ev_sorted = nullptr;
        (void)cudaGetLastError();
        return 0;
    }
    ctx->st_stage_ok = 1;
    return 1;
}
static int stage_async_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_STAGE_ASYNC"); on = !(e && *e == '0'); }
    return on;
}
/* 1 = both types have an integer step and the widths whole blocks of them */
static int moe_bd_ok(const CcMoe *p) {
    if (p->gs < 0 && (p->fmt != 122 || cc_moe_up_fmt(p) != 116)) return 0;
    int tg = p->fmt - 100, td = (p->fmt_d ? p->fmt_d : p->fmt) - 100;
    return tg >= 0 && tg < 43 && td >= 0 && td < 43 && bd_fmt_ok(p->fmt) && bd_fmt_ok(td + 100) && bdi_moe_has(tg) && bdi_moe_has(td) &&
           p->D % BD_BLK[tg] == 0 && p->I % BD_BLK[td] == 0 && p->K <= CC_ROUTE_KMAX && !p->planar;
}
/* Both chains stage a whole expert with its original matrix offsets. Use the
 * same activation quantizer and reduction order, with two distinct lookup tables. */
static int mixed_gu_launch(const CcExpert *tab, const float *x, const int *ids, float *hid, const CcMoe *p,
                           const bd_u32 *btab, size_t smem_max, const char *stg, size_t sslot, int hmode, cudaStream_t st) {
    if (p->fmt != 122 || cc_moe_up_fmt(p) != 116) return 0;
    const size_t sm = (bd_tab_words(22) + bd_tab_words(16)) * 4 + bd_x_bytes(p->D, 1);
    if (sm > smem_max) return 0;
    static unsigned raised;
    bd_smem_raise((const void *)moe_bd_gu_k<22, 16>, sm, smem_max, &raised);
    const int lpr = bd_lpr(p->D), upw = 8 * (32 / lpr), nwg = (p->K * p->I + upw - 1) / upw;
    const int rw = (p->D / BD_BLK[22] * BD_BYTES[22] + 3) / 4;
    coli_launch(moe_bd_gu_k<22, 16>, dim3((unsigned)(nwg > 1024 ? 1024 : nwg), (unsigned)p->S),
                256, sm, st, tab, x, ids, hid, *p, lpr, rw, btab, stg, sslot, hmode);
    return 1;
}
static int moe_bd_dispatch_mode(DeviceContext *ctx, const CcExpert *tab, const float *x, const int *ids, float *hid, const CcMoe *p,
                                const bd_u32 *btab, const char *stg, size_t sslot, int hmode, cudaStream_t st, bool join_down = false) {
    int ok = 0, tg = p->fmt - 100, td = (p->fmt_d ? p->fmt_d : p->fmt) - 100;
    const int preq = !cc_moe_up_fmt(p) && moe_bd_can_preq_bdx(ctx, x, hid, p, tg, td, ctx->smem_optin);
    if (cc_moe_up_fmt(p)) ok = mixed_gu_launch(tab, x, ids, hid, p, btab, ctx->smem_optin, stg, sslot, hmode, st);
    else switch (tg) {
#define BD_GU_CASE(t) case t: ok = moe_bd_gu_launch<t>(ctx, tab, x, ids, hid, p, btab, ctx->smem_optin, stg, sslot, hmode, preq, st); break;
        BD_MOE_TYPES(BD_GU_CASE)
#undef BD_GU_CASE
        default: return 0;
    }
    if (!ok) return 0;
    if (join_down && !cuda_ok(cudaStreamWaitEvent(st, ctx->ev_sorted, 0), "decode down ready")) return 0;
    switch (td) {
#define BD_DN_CASE(t) case t: ok = moe_bd_dn_launch<t>(tab, ids, hid, p, btab, ctx->smem_optin, stg, sslot, hmode, preq, st); break;
        BD_MOE_TYPES(BD_DN_CASE)
#undef BD_DN_CASE
        default: return 0;
    }
    return ok;
}
static int stage_pass_on_stg_on(void) {
    const char *e = getenv("COLI_CUDA_STAGE_PASS_ON_STG");
    return !(e && *e == '0');
}
static int moe_bd_launch(DeviceContext *ctx, const CcExpert *tab, const float *x, const int *ids, float *hid, const CcMoe *p, cudaStream_t st) {
    const bd_u32 *btab = bd_table(ctx);
    if (!btab || (p->parts != 6 && (((uintptr_t)(x + p->x_off) & 15) || p->x_row % 4))) return 0;
    int tg = p->fmt - 100, td = (p->fmt_d ? p->fmt_d : p->fmt) - 100;
    int nslot_dec = ctx->moe_stage_n < BD_STAGE_SLOTS ? ctx->moe_stage_n : BD_STAGE_SLOTS;
    if (p->parts == 6) {
        if (!ctx->moe_stage || ctx->ret_active || nslot_dec < 24 || p->S != 1 || p->K > 56 || !stage_async_on() || !ensure_stage_stream(ctx)) return 1;
        size_t gub = (size_t)p->I * (((size_t)p->D / BD_BLK[tg] * BD_BYTES[tg] + 3) / 4 * 4);
        size_t dnb = (size_t)p->D * (((size_t)p->I / BD_BLK[td] * BD_BYTES[td] + 3) / 4 * 4);
        int pf_base = 20 + (ctx->pf_ring & 1) * 2;
        ctx->pf_ring ^= 1;
        if (!cuda_ok(cudaEventRecord(ctx->ev_routed, st), "moe pf event") ||
            !cuda_ok(cudaStreamWaitEvent(ctx->st_stage, ctx->ev_routed, 0), "moe pf stream wait")) return 0;
        coli_launch(bd_prefetch_1d_k, 24u, 256, 0, ctx->st_stage, tab, ids, *p, ctx->moe_stage, ctx->moe_stage_slot, pf_base, gub, dnb);
        return cuda_ok(cudaGetLastError(), "chain moe prefetch launch");
    }
    if (p->parts == 5) {
        if (!ctx->stage_split_active) return 1;
        ctx->stage_split_active = 0;
        const size_t c_sslot = ctx->stage_split_ret ? (size_t)256 : ctx->moe_stage_slot;   /* the retained stage's map holds 256-byte units */
        const int done_on_stg = ctx->stage_split_done_on_stg;
        ctx->stage_split_ret = 0;
        ctx->stage_split_done_on_stg = 0;
        if (!cuda_ok(cudaStreamWaitEvent(st, ctx->ev_staged, 0), "moe stage wait")) return 0;
        if (done_on_stg) return cuda_ok(cudaGetLastError(), "chain moe staged wait");
        int ok = moe_bd_dispatch_mode(ctx, tab, x, ids, hid, p, btab, ctx->moe_stage, c_sslot, 2, st);
        return ok && cuda_ok(cudaGetLastError(), "chain moe staged pass launch");
    }
    if (p->parts == 4 && ctx->moe_stage && nslot_dec > 0 && p->S * p->K <= BD_STAGE_SLOTS && stage_async_on() && ensure_stage_stream(ctx)) {
        size_t gub = (size_t)p->I * (((size_t)p->D / BD_BLK[tg] * BD_BYTES[tg] + 3) / 4 * 4);
        size_t dnb = (size_t)p->D * (((size_t)p->I / BD_BLK[td] * BD_BYTES[td] + 3) / 4 * 4);
        const size_t pgub = (gub + 255u) & ~(size_t)255u, pdnb = (dnb + 255u) & ~(size_t)255u, lstride = 2 * pgub + pdnb;
        const int use_ret = ctx->ret_active && ctx->ret_buf == ctx->moe_stage && ctx->ret_end && ctx->ret_total > ctx->ret_tail &&
                            lstride > 0 && lstride <= ctx->ret_tail;
        int slot_base = 0, win_slots = nslot_dec;
        if (!use_ret && p->S == 1 && nslot_dec >= 20) { slot_base = (ctx->stage_ring & 1) * 10; win_slots = 10; ctx->stage_ring ^= 1; }
        if (!cuda_ok(cudaEventRecord(ctx->ev_routed, st), "moe route event") ||
            !cuda_ok(cudaStreamWaitEvent(ctx->st_stage, ctx->ev_routed, 0), "moe stage stream wait")) return 0;
        const bool staged = stage_pass_on_stg_on();
        const bool split = use_ret && staged && ctx->st_rows && q38_cuda_hcm(ctx->compute_major) &&
            q38_cuda_experts(p->D, p->I, p->K, p->E) && p->S <= 6 && p->S * p->K <= BD_STAGE_SLOTS - 2 &&
            gub == pgub && dnb == pdnb && q38_cuda_split_stage();
        if (use_ret) {
            const int idx = ctx->ret_idx++;
            const int layer_i = (p->E > 0 && p->t_off >= 0) ? (p->t_off / p->E) : idx;
            const CcStageEnd *cin = &ctx->ret_end[idx & 1];
            CcStageEnd *cout = &ctx->ret_end[(idx + 1) & 1];
            CcStageLayer *lout = (ctx->ret_layer && idx < ctx->ret_layer_cap) ? &ctx->ret_layer[idx] : nullptr;
            const int vb = (ctx->ret_vnbanks > 0 && ctx->ret_vtags && ctx->ret_vbase && layer_i >= 0 && layer_i < ctx->ret_vlayer_cap) ? ctx->ret_vnbanks : 0;
            const CcVerifyTag *vt_in = vb ? ctx->ret_vtags + (size_t)(ctx->ret_vpar * ctx->ret_vlayer_cap + layer_i) * vb : nullptr;
            CcVerifyTag *vt_out = vb ? ctx->ret_vtags + (size_t)((ctx->ret_vpar ^ 1) * ctx->ret_vlayer_cap + layer_i) * vb : nullptr;
            uint32_t *voff_l = (vb && ctx->ret_voff && idx < ctx->ret_layer_cap) ? ctx->ret_voff + (size_t)idx * 64 : nullptr;
            const uint64_t *vbase_l = vb ? ctx->ret_vbase + layer_i : nullptr;
            const int smode = coli_cuda_stage_mode();
            const unsigned sgrid = (smode == 0) ? 24u : (smode == 1) ? 8u : 12u;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
            if (split && p->S > 0 && p->S <= 3 && p->K == 10 && ctx->compute_major >= 8 &&
                (size_t)(10 * p->S) * lstride <= ctx->ret_tail &&
                (!vb || q38_cuda_banks_valid(vb)) &&
                q38_cuda_warp_stage()) {
                coli_launch(q38_stage_warp_k, sgrid, 256, 0, ctx->st_stage, tab, ids, *p, ctx->moe_stage, ctx->ret_total,
                            ctx->ret_total - ctx->ret_tail, lstride, cin, cout, lout, voff_l, vt_in, vt_out, vbase_l, vb,
                            ctx->ret_epoch, ctx->ret_binding, (uint32_t)(idx + 1), gub, ctx->ret_step_dev,
                            ctx->ret_vtags, ctx->ret_vlayer_cap, layer_i, smode);
            } else
#endif
            {
                coli_launch(bd_stage_1d_retain_k, sgrid, 256, 0, ctx->st_stage, tab, ids, *p, ctx->moe_stage, ctx->ret_total, ctx->ret_total - ctx->ret_tail,
                            lstride, cin, cout, lout, voff_l, vt_in, vt_out, vbase_l, vb,
                            ctx->ret_epoch, ctx->ret_binding, (uint32_t)(idx + 1), gub, dnb,
                            ctx->ret_step_dev, ctx->ret_vtags, ctx->ret_vlayer_cap, layer_i, smode, split);
            }
            if (split) {
                // Both streams are joined before ev_staged. The main stream
                // keeps running resident experts and the shared projection.
                if (!cuda_ok(cudaEventRecord(ctx->ev_rows_gu, ctx->st_stage), "decode gate/up ready") ||
                    !cuda_ok(cudaStreamWaitEvent(ctx->st_rows, ctx->ev_rows_gu, 0), "decode stage map")) return 0;
                coli_launch(q38_stage_down_k, sgrid, 256, 0, ctx->st_rows, tab, ids, *p, ctx->moe_stage, gub, dnb, smode);
                if (!cuda_ok(cudaEventRecord(ctx->ev_sorted, ctx->st_rows), "decode down copy")) return 0;
            }
            ctx->stage_split_ret = 1;
        } else {
            if (p->S > 1) (void)cudaMemsetAsync(ctx->moe_stage + 56 * 4, 0, 4, ctx->st_stage);
            coli_launch(bd_stage_1d_k, 24u, 256, 0, ctx->st_stage, tab, ids, *p, ctx->moe_stage, ctx->moe_stage_slot, slot_base, win_slots, gub, dnb);
            if (p->S == 1) (void)cudaMemsetAsync(ctx->moe_stage + 56 * 4, 0, 4, ctx->st_stage);
            ctx->stage_split_ret = 0;
        }
        ctx->stage_split_done_on_stg = 0;
        if (staged) {
            const size_t c_sslot = ctx->stage_split_ret ? (size_t)256 : ctx->moe_stage_slot;
            if (!moe_bd_dispatch_mode(ctx, tab, x, ids, hid, p, btab, ctx->moe_stage, c_sslot, 2, ctx->st_stage, split)) return 0;
            ctx->stage_split_done_on_stg = 1;
        }
        if (!cuda_ok(cudaEventRecord(ctx->ev_staged, ctx->st_stage), "moe stage event")) return 0;
        ctx->stage_split_active = 1;
        int ok = moe_bd_dispatch_mode(ctx, tab, x, ids, hid, p, btab, nullptr, 0, 1, st);
        return ok && cuda_ok(cudaGetLastError(), "chain moe resident pass launch");
    }
    ctx->stage_split_active = 0; ctx->stage_split_ret = 0; ctx->stage_split_done_on_stg = 0;
    const char *stg = nullptr;
    size_t sslot = 0;
    if (ctx->moe_stage && nslot_dec > 0 && p->S * p->K <= BD_STAGE_SLOTS) {   /* the step's host experts to the staging first */
        size_t gub = (size_t)p->I * (((size_t)p->D / BD_BLK[tg] * BD_BYTES[tg] + 3) / 4 * 4);
        size_t dnb = (size_t)p->D * (((size_t)p->I / BD_BLK[td] * BD_BYTES[td] + 3) / 4 * 4);
        const size_t pgub = (gub + 255u) & ~(size_t)255u, pdnb = (dnb + 255u) & ~(size_t)255u, lstride = 2 * pgub + pdnb;
        const int use_ret = stage_async_on() && ctx->ret_active && ctx->ret_buf == ctx->moe_stage && ctx->ret_end && ctx->ret_total > ctx->ret_tail &&
                            lstride > 0 && lstride <= ctx->ret_tail;
        stg = ctx->moe_stage; sslot = ctx->moe_stage_slot;
        if (use_ret) {
            const int idx = ctx->ret_idx++;
            const int layer_i = (p->E > 0 && p->t_off >= 0) ? (p->t_off / p->E) : idx;
            const CcStageEnd *cin = &ctx->ret_end[idx & 1];
            CcStageEnd *cout = &ctx->ret_end[(idx + 1) & 1];
            CcStageLayer *lout = (ctx->ret_layer && idx < ctx->ret_layer_cap) ? &ctx->ret_layer[idx] : nullptr;
            const int vb = (ctx->ret_vnbanks > 0 && ctx->ret_vtags && ctx->ret_vbase && layer_i >= 0 && layer_i < ctx->ret_vlayer_cap) ? ctx->ret_vnbanks : 0;
            const CcVerifyTag *vt_in = vb ? ctx->ret_vtags + (size_t)(ctx->ret_vpar * ctx->ret_vlayer_cap + layer_i) * vb : nullptr;
            CcVerifyTag *vt_out = vb ? ctx->ret_vtags + (size_t)((ctx->ret_vpar ^ 1) * ctx->ret_vlayer_cap + layer_i) * vb : nullptr;
            uint32_t *voff_l = (vb && ctx->ret_voff && idx < ctx->ret_layer_cap) ? ctx->ret_voff + (size_t)idx * 64 : nullptr;
            const uint64_t *vbase_l = vb ? ctx->ret_vbase + layer_i : nullptr;
            const int smode = coli_cuda_stage_mode();
            const unsigned sgrid = (smode == 0) ? 24u : (smode == 1) ? 8u : 12u;
            coli_launch(bd_stage_1d_retain_k, sgrid, 256, 0, st, tab, ids, *p, ctx->moe_stage, ctx->ret_total, ctx->ret_total - ctx->ret_tail,
                        lstride, cin, cout, lout, voff_l, vt_in, vt_out, vbase_l, vb,
                        ctx->ret_epoch, ctx->ret_binding, (uint32_t)(idx + 1), gub, dnb,
                        ctx->ret_step_dev, ctx->ret_vtags, ctx->ret_vlayer_cap, layer_i, smode, false);
            sslot = 256;   /* the retained stage's map holds 256-byte units */
        } else if (stage_async_on()) {
            int slot_base = 0, win_slots = nslot_dec;
            if (p->S == 1 && nslot_dec >= 20) { slot_base = (ctx->stage_ring & 1) * 10; win_slots = 10; ctx->stage_ring ^= 1; }
            if (p->S > 1) (void)cudaMemsetAsync(ctx->moe_stage + 56 * 4, 0, 4, st);
            coli_launch(bd_stage_1d_k, 24u, 256, 0, st, tab, ids, *p, ctx->moe_stage, sslot, slot_base, win_slots, gub, dnb);
            if (p->S == 1) (void)cudaMemsetAsync(ctx->moe_stage + 56 * 4, 0, 4, st);
        } else {
            int max_m = p->S * p->K < nslot_dec ? p->S * p->K : nslot_dec;
            if (max_m > 0)
                coli_launch(bd_stage_k, dim3(48u, (unsigned)max_m), 256, 0, st, tab, ids, *p, ctx->moe_stage, sslot, nslot_dec, gub, dnb);
        }
    }
    int ok = moe_bd_dispatch_mode(ctx, tab, x, ids, hid, p, btab, stg, sslot, 0, st);
    return ok && cuda_ok(cudaGetLastError(), "chain moe block launch");
}
static int moe_gv_ok(const CcMoe *p) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_MOE_GV"); on = !(e && *e == '0'); }
    return on && (p->fmt == 1 || p->fmt == 2 || (p->fmt == 4 && p->gs % 32 == 0)) && p->K <= CC_ROUTE_KMAX &&
           moe_gv_smem(p->D) <= MOE_GV_SMEM && moe_gv_smem(p->I) <= MOE_GV_SMEM;
}

template<int FMT>
static int moe_launch(const CcExpert *tab, const float *x, const int *ids, float *hid, const CcMoe *p, cudaStream_t st) {
    size_t sg = ((size_t)p->D + (FMT == 8 ? 256 : 0)) * sizeof(float), sd = ((size_t)p->I + (FMT == 8 ? 256 : 0)) * sizeof(float);
    dim3 gg((unsigned)((p->I + MOE_ROWS - 1) / MOE_ROWS), (unsigned)(p->S * p->K)), gd((unsigned)((p->D + MOE_ROWS - 1) / MOE_ROWS), (unsigned)(p->S * p->K));
    coli_launch(moe_gu_k<FMT>, gg, 256, sg, st, tab, x, ids, hid, *p);
    coli_launch(moe_dn_k<FMT>, gd, 256, sd, st, tab, ids, hid, *p);
    return cuda_ok(cudaGetLastError(), "chain moe launch");
}
/* the staging a decode step's host experts go to (moe_bd_launch): stage NULL, none */

/* A split prompt launch hands the work to the staging stream here.
 * Its matching finish waits for that work before consuming the rows. */
static int moe_rows_stage_async_start(DeviceContext *ctx, const CcExpert *tab, const float *x, const int *ids, float *hid,
                                      MoeSort m, const CcMoe *p, const bd_u32 *btab, cudaStream_t st) {
    ctx->rows_split_active = 0;
    if (!hcm_moe_able(ctx, p, btab) || !ctx->moe_stage || ctx->moe_stage_n < 2 || p->E <= 0 || p->E > 1024 || p->lay_S || !ensure_stage_stream(ctx))
        return moe_rows_bd_launch(ctx, tab, x, ids, hid, m, p, btab, st);
    int tg = p->fmt - 100, td = (p->fmt_d ? p->fmt_d : p->fmt) - 100;
    size_t total_b = CC_MOE_STAGE_MAP + (size_t)ctx->moe_stage_n * ctx->moe_stage_slot;
    if (tg < 0 || tg >= 43 || td < 0 || td >= 43 || total_b <= BD_ROWS_STAGE_HDR || !ctx->moe_stage_slot)
        return moe_rows_bd_launch(ctx, tab, x, ids, hid, m, p, btab, st);
    int nslot = (int)((total_b - BD_ROWS_STAGE_HDR) / ctx->moe_stage_slot);
    if (nslot > 512) nslot = 512;
    /* A small bank cannot stage all routed weights in one pass. Finish
     * the batches here and leave rows_split_active clear for the join. */
    if (nslot <= 0 || (q38_batch_rows(ctx, p, nslot) && !p->act && !p->esc_off && !p->planar &&
        q38_cuda_moe_tile64(ctx->compute_major, p->S, p->D, p->I, p->K, p->E, p->fmt, p->fmt_d)))
        return moe_rows_bd_launch(ctx, tab, x, ids, hid, m, p, btab, st);
    size_t gub = (size_t)p->I * (((size_t)p->D / BD_BLK[tg] * BD_BYTES[tg] + 3) / 4 * 4);
    size_t dnb = (size_t)p->D * (((size_t)p->I / BD_BLK[td] * BD_BYTES[td] + 3) / 4 * 4);
    size_t A = (size_t)p->S * p->K;
    unsigned ga = (unsigned)((A + 255) / 256);
    m.TR = moe_rows_tr(ctx, p, btab);
    const int hint = rows_stage_ctas(ctx, *p);
    cudaStream_t st_r = (rows_stage_lowpri_on(hint) && ctx->st_rows) ? ctx->st_rows : ctx->st_stage;
    if (!cuda_ok(cudaEventRecord(ctx->ev_routed, st), "moe rows route event") ||
        !cuda_ok(cudaStreamWaitEvent(st_r, ctx->ev_routed, 0), "moe rows route wait")) return 0;
    if (!cuda_ok(cudaMemsetAsync(m.cnt, 0, (size_t)p->E * sizeof(int), st_r), "chain moe sort async")) return 0;
    coli_launch(moe_sort_count_k, ga, 256, 0, st_r, tab, ids, m, *p);
    moe_sort_scan_launch(st_r, m, *p, tab, ctx->moe_stage, ctx->moe_stage_slot, nslot, gub, dnb);
    coli_launch(moe_sort_place_k, ga, 256, 0, st_r, tab, ids, m, *p);
    if (!cuda_ok(cudaEventRecord(ctx->ev_sorted, st_r), "moe rows sort event")) return 0;
    int max_y = p->E < nslot ? p->E : nslot;
    if ((size_t)max_y > A) max_y = (int)A;
    if (!stage_rows_async(ctx, st_r, tab, *p, ctx->moe_stage, ctx->moe_stage_slot, gub, dnb, max_y, m, 0, hint)) return 0;
    ctx->rows_split_active = 1;
    return cuda_ok(cudaGetLastError(), "chain moe rows async start");
}
static int moe_rows_stage_async_finish(DeviceContext *ctx, const CcExpert *tab, const float *x, float *hid,
                                       MoeSort m, const CcMoe *p, const bd_u32 *btab, cudaStream_t st) {
    if (!ctx->rows_split_active) return 1;
    ctx->rows_split_active = 0;
    m.TR = moe_rows_tr(ctx, p, btab);
    return hcm_moe(ctx, tab, x, hid, m, p, st, btab, 0, nullptr, nullptr, ctx->moe_stage, ctx->moe_stage_slot, 5);
}
static int run(int device, const CcExpert *tab, const float *x, const int *ids, const float *w,
                                   float *hid, float *y, const float *hy, const CcMoe *p, void *stream) {
    if (fault_injected()) return 0;
    if (!tab || !ids || !hid || !p || p->S < 1 || p->K < 1 || p->D < 32 || p->I < 32 || p->D % 32 || p->I % 32 || p->act < 0 || p->act > 1 ||
        p->esc_off < 0) return 0;
    const int LS = p->lay_S > 0 ? p->lay_S : p->S;   /* the rows hid's layout is for: a part 1's, its rows' sums' (CcMoe.lay_S) */
    const int is_split = p->parts == 4 || p->parts == 5, is_pf = p->parts == 6;
    if (is_pf && (p->fmt < 100 || LS > CC_MOE_FRAME_ROWS || LS != p->S || p->lay_s0)) return 0;
    if (is_split && (p->fmt < 100 || LS != p->S || p->lay_s0)) return 0;
    /* SiTU-GLU and the scales outside the matrices (CcMoe.act 1, esc_off): a GGUF's experts (NVFP4 among them) on the
     * GEMV kernels and the f16 tiles of a prompt chunk's rows (hcg_epi_glu), the other formats a decode step's only */
    if ((p->act || p->esc_off) && LS > CC_MOE_FRAME_ROWS && p->fmt < 100) return 0;
    if (p->lay_S < 0 || p->lay_s0 < 0 || p->lay_s0 > LS - p->S || ((p->parts & 1) && (LS != p->S || p->lay_s0))) return 0;
    if (p->fmt >= 100) {   /* a GGUF's experts: a decode step's rows on the GEMV kernels, a prompt chunk's sorted through the f16 tiles */
        if (!moe_bd_ok(p) || p->D > MOE_DIM_MAX || p->I > MOE_DIM_MAX) return 0;
        DeviceContext *bc = find_ctx(device);
        if (!select_ctx(bc)) return 0;
        cudaStream_t bst = (cudaStream_t)stream;
        const bd_u32 *btab = bd_table(bc);
        if (is_pf) return moe_bd_launch(bc, tab, x, ids, hid, p, bst);
        if (is_split && LS <= CC_MOE_FRAME_ROWS) return x && moe_bd_launch(bc, tab, x, ids, hid, p, bst);
        static int tiles = -1;
        if (tiles < 0) { const char *e = getenv("COLI_CUDA_BD_TILES"); tiles = !(e && *e == '0'); }   /* 0: every row on the GEMV kernels */
        int brows = tiles && btab && LS > CC_MOE_FRAME_ROWS && p->E > 0 && p->E <= 4096 && hcg_ok(bc) && p->D % HCG_BK == 0 && p->I % HCG_BK == 0 &&
                    (!x || ((uintptr_t)(x + p->x_off) & 15) == 0) && p->x_row % 4 == 0;
        MoeSort bm = moe_sort_of(hid, p);
        if (is_split) {
            if (!x) return 0;
            if (p->parts == 4) return brows ? moe_rows_stage_async_start(bc, tab, x, ids, hid, bm, p, btab, bst) : moe_bd_launch(bc, tab, x, ids, hid, p, bst);
            return brows ? moe_rows_stage_async_finish(bc, tab, x, hid, bm, p, btab, bst) : 1;
        }
        if ((p->parts & 1) && (!x || !(brows ? moe_rows_bd_launch(bc, tab, x, ids, hid, bm, p, btab, bst) : moe_bd_launch(bc, tab, x, ids, hid, p, bst))))
            return 0;
        if (p->parts & 2) {
            if (!w || !y || (p->h_off >= 0 && !hy)) return 0;
            dim3 g((unsigned)((p->D + 255) / 256), (unsigned)p->S);
            if (brows) coli_launch(moe_rows_sum_k, g, 256, 0, bst, w, hid, hy, y, bm, *p);
            else coli_launch(moe_sum_k, g, 256, 0, bst, tab, ids, w, hid, hy, y, *p);
            if (!cuda_ok(cudaGetLastError(), "chain moe sum launch")) return 0;
        }
        return 1;
    }
    if (p->fmt == 4 && (p->gs < 16 || p->gs % 16)) return 0;
    if (p->fmt != 1 && p->fmt != 2 && p->fmt != 4 && p->fmt != 8) return 0;
    if (p->D > MOE_DIM_MAX || p->I > MOE_DIM_MAX) return 0;   /* an input row in 48 KiB of shared memory, the fp8 table beside it */
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    /* a prompt chunk's rows through the tensor cores (sorted by expert), where the device and
     * the format have them; else, and for a decode step, the warp kernels per (row, slot) */
    /* f16 (sm_70 and later) where the widths are whole steps of 64, else TF32 (sm_80) */
    int f16 = LS > CC_MOE_FRAME_ROWS && p->E > 0 && p->E <= 4096 && hcg_ok(ctx) && p->D % HCG_BK == 0 && p->I % HCG_BK == 0 &&
              (p->fmt == 1 || p->fmt == 2 || (p->fmt == 4 && p->gs >= 16 && p->gs % 16 == 0)) &&
              (!x || ((uintptr_t)(x + p->x_off) & 15) == 0) && p->x_row % 4 == 0;
    int rows = f16 || (LS > CC_MOE_FRAME_ROWS && p->E > 0 && p->E <= 4096 && tcg_ok(ctx) && p->D % TCG_BK == 0 && p->I % TCG_BK == 0 &&
               (p->fmt == 1 || p->fmt == 2 || (p->fmt == 4 && p->gs >= TCG_BK && p->gs % TCG_BK == 0)) &&
               (!x || ((uintptr_t)(x + p->x_off) & 15) == 0) && p->x_row % 4 == 0);
    if (p->planar && !(f16 && p->fmt == 4 && p->gs == 64)) return 0;   /* planar entries: only the f16 GEMMs read them */
    MoeSort m = moe_sort_of(hid, p);
    if (p->parts & 1) {
        if (!x) return 0;
        int ok = rows ? (p->fmt == 1 ? moe_rows_launch<1>(tab, x, ids, hid, m, p, st, f16) : p->fmt == 2 ? moe_rows_launch<2>(tab, x, ids, hid, m, p, st, f16)
                                                     : moe_rows_launch<4>(tab, x, ids, hid, m, p, st, f16))
               : moe_gv_ok(p) ? (p->fmt == 1 ? moe_gv_launch<1>(tab, x, ids, hid, p, st) : p->fmt == 2 ? moe_gv_launch<2>(tab, x, ids, hid, p, st)
                                                : moe_gv_launch<4>(tab, x, ids, hid, p, st))
               : p->fmt == 1 ? moe_launch<1>(tab, x, ids, hid, p, st) : p->fmt == 2 ? moe_launch<2>(tab, x, ids, hid, p, st)
               : p->fmt == 4 ? moe_launch<4>(tab, x, ids, hid, p, st) : moe_launch<8>(tab, x, ids, hid, p, st);
        if (!ok) return 0;
    }
    if (p->parts & 2) {
        if (!w || !y || (p->h_off >= 0 && !hy)) return 0;
        dim3 g((unsigned)((p->D + 255) / 256), (unsigned)p->S);
        if (rows) coli_launch(moe_rows_sum_k, g, 256, 0, st, w, hid, hy, y, m, *p);
        else coli_launch(moe_sum_k, g, 256, 0, st, tab, ids, w, hid, hy, y, *p);
        if (!cuda_ok(cudaGetLastError(), "chain moe sum launch")) return 0;
    }
    return 1;
}

/* A prompt's rows of a layer's routed experts in one call, more than a chunk's: hid holds the gate's
 * and up's outputs of every slot and then down's for a slice of cols outputs (cc_moe_hid_floats with
 * cols for D), each slice's sums going into y before the next slice's down. Those of a GGUF's types
 * hcm_moe's f16 tiles take, parts 3, no host rows (h_off < 0), cols a multiple of 128; the sums
 * are moe_rows_sum_k's, so each row of y has the bits a call of all D outputs gives it. 1 done, -1 not
 * taken (another type, few rows: the caller's chunks), 0 a failure. */
static int cols(int device, const CcExpert *tab, const float *x, const int *ids, const float *w,
                                        float *hid, float *y, const CcMoe *p, int cols, void *stream) {
    if (fault_injected()) return 0;
    if (!tab || !ids || !hid || !p || (p->parts < 1 || p->parts > 3) || ((p->parts & 1) && !x) || ((p->parts & 2) && (!w || !y)) ||
        p->h_off >= 0 || p->lay_S || p->lay_s0 || p->act || p->esc_off ||
        p->fmt < 100 || p->S <= CC_MOE_FRAME_ROWS || p->K < 1 || p->E < 1 || p->E > 4096 || cols < 128 || cols % 128 ||
        p->D < 32 || p->I < 32 || p->D % 32 || p->I % 32 || p->D > MOE_DIM_MAX || p->I > MOE_DIM_MAX || !moe_bd_ok(p))
        return -1;
    DeviceContext *bc = find_ctx(device);
    if (!select_ctx(bc)) return 0;
    const bd_u32 *btab = bd_table(bc);
    if (!btab || !hcg_ok(bc) || p->D % HCG_BK || p->I % HCG_BK || (x && ((uintptr_t)(x + p->x_off) & 15)) || p->x_row % 4 ||
        !hcm_moe_able(bc, p, btab)) return -1;
    CcMoe q = *p; q.D = cols < p->D ? cols : p->D;   /* the sort's integers after the slots' I and a slice's outputs */
    MoeSort m = moe_sort_of(hid, &q);
    return moe_rows_bd_launch(bc, tab, x, ids, hid, m, p, btab, (cudaStream_t)stream, cols, w, y) ? 1 : 0;
}
} // namespace q38_cuda
#undef BD_MOE_TYPES
