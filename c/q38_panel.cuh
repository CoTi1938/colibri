/* q38_panel.cuh -- Prompt rows grouped by expert in q38_moe.cuh.
 *
 * The router has already assigned the rows. A small group can leave
 * its down projection on the host. For the other groups, stage the
 * missing weights and reuse each tile across its rows. The last part
 * handles panels of weights that are worth expanding before the product. */

/* Qwen3.8, SM80. Keep the down matrix of a lightly used expert on the host.
 * A layer's CPU worker runs concurrently with the other experts' transfers.
 * Only the ordinary sorted prompt path can arm this work. */
#ifndef COLI_Q38_DOWN_CUH
#define COLI_Q38_DOWN_CUH
enum { Q38_POS = CC_ROWS_CPU + 512, Q38_NROW = Q38_POS + CC_DOWN_ROWS };
enum { Q38_REUSE_PREFIX = Q38_NROW + 3 };
static_assert((Q38_NROW + 4) * sizeof(int) <= CC_ROWS_HEADER, "prompt staging header");
struct Q38Down {
    CcDownRows *host, *mapped;
    CcDownFn pending, active;
    unsigned threads, row_us;
    bool dual, gate, q5;
    // Non-null only between posting the prefix and joining both host inputs.
    cudaStream_t reuse;
    int reuse_grid;
    size_t reuse_gu, reuse_dn;
    int gate_us;
    CcDownRows *pair, *pair_dev;
    cudaEvent_t chosen, pair_done;
    cudaStream_t worker;
    cudaEvent_t selected, rest, submitted, complete;
};
static void q38_down_destroy(Q38Down *h) {
    if (!h) return;
    if (h->worker) cudaStreamSynchronize(h->worker);
    if (h->chosen) cudaEventDestroy(h->chosen);
    if (h->pair_done) cudaEventDestroy(h->pair_done);
    if (h->pair) cudaFreeHost(h->pair);
    if (h->selected) cudaEventDestroy(h->selected);
    if (h->rest) cudaEventDestroy(h->rest);
    if (h->submitted) cudaEventDestroy(h->submitted);
    if (h->complete) cudaEventDestroy(h->complete);
    if (h->worker) cudaStreamDestroy(h->worker);
    if (h->host) cudaFreeHost(h->host);
    free(h);
}

static int q38_down_arm(int device, CcDownFn fn, int threads, int row_us, int gate_us, bool q5) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)device; (void)fn; (void)threads; (void)row_us; (void)gate_us; (void)q5;
    return 0;
#else
    DeviceContext *ctx = find_ctx(device);
    if (!ctx || !q38_cuda_host_iq4(ctx->compute_major, ctx->compute_minor)) return 0;
    Q38Down *h = ctx->down;
    if (h) h->pending = nullptr;
    if ((q5 || gate_us > 0) && !q38_cuda_sm80(ctx->compute_major, ctx->compute_minor)) return 0;
    if (!fn || threads < 1 || threads > 64 || row_us < 1 || row_us > 1000) return 0;
    if (!h) {
        if (!select_ctx(ctx)) return 0;
        h = (Q38Down *)calloc(1, sizeof(*h));
        if (!h) return 0;
        if (cudaHostAlloc(&h->host, 2 * sizeof(CcDownRows), cudaHostAllocMapped) ||
            cudaHostGetDevicePointer(&h->mapped, h->host, 0) ||
            cudaStreamCreateWithFlags(&h->worker, cudaStreamNonBlocking) ||
            cudaEventCreateWithFlags(&h->selected, cudaEventDisableTiming) ||
            cudaEventCreateWithFlags(&h->rest, cudaEventDisableTiming) ||
            cudaEventCreateWithFlags(&h->submitted, cudaEventDisableTiming) ||
            cudaEventCreateWithFlags(&h->complete, cudaEventDisableTiming)) {
            q38_down_destroy(h);
            (void)cudaGetLastError();
            return 0;
        }
        ctx->down = h;
    }
    h->gate_us = 0;
    if (gate_us > 0 && gate_us <= 1000) {
        if (!h->pair && !h->chosen && !h->pair_done) {
            if (cudaHostAlloc(&h->pair, sizeof(CcDownRows), cudaHostAllocMapped) ||
                cudaHostGetDevicePointer(&h->pair_dev, h->pair, 0) ||
                cudaEventCreateWithFlags(&h->chosen, cudaEventDisableTiming) ||
                cudaEventCreateWithFlags(&h->pair_done, cudaEventDisableTiming))
                (void)cudaGetLastError();
        }
        if (h->pair && h->pair_dev && h->chosen && h->pair_done) h->gate_us = gate_us;
    }
    h->threads = threads;
    h->row_us = row_us;
    h->q5 = q5;
    h->pending = fn;
    return 1;
#endif
}

extern "C" int coli_cuda_down_rows(int device, CcDownFn fn, int threads, int row_us, int gate_us) {
    return q38_down_arm(device, fn, threads, row_us, gate_us, false);
}
extern "C" int coli_cuda_down_q5(int device, CcDownFn fn, int threads, int row_us, int gate_us) {
    return q38_down_arm(device, fn, threads, row_us, gate_us, true);
}

/* The original sort puts single visits last. Pick them first here and
 * group the chosen gate/up pairs at the start of the DMA range. At 12.35
 * GB/s a microsecond of worker time needs 12,350 bytes of independent
 * transfers to cover it. Never reassociate the final weighted sum. */
__global__ static void q38_choose_k(const CcExpert *tab, CcMoe p, MoeSort m, int *hdr, CcDownRows *job,
                                    int row_us, int span, int threads) {
    COLI_PDL_WAIT();
    constexpr int NT = 512;
    __shared__ int ws[NT / 32 + 1];
    const int tid = threadIdx.x, n = hdr[0];
    const int e = tid < n ? hdr[1 + tid] : -1;
    const int fmt = p.fmt_d ? p.fmt_d : p.fmt;
    int count = 0;
    if (e >= 0) {
        const CcExpert &ex = tab[p.t_off + e];
        if (ex.host && (const char *)ex.d >= (const char *)ex.u) count = m.cnt[e];
    }
    // A group of at most four products pays once to decode the weights.
    // Costs in tenths of one IQ4_NL visit include the per-row dot as well.
    // The scan preserves the staging order within each frequency class.
    int rows = 0, used = 0, place = -1, row = -1;
    long long budget = (long long)n * span;
    #pragma unroll 1
    for (int visit = 1; visit <= 8; ++visit) {
        int candidates = 0;
        const int rank = moe_block_excl_scan<NT>(count == visit, ws, candidates);
        const int groups = (visit + 3) / 4;
        const int units = fmt != 142 ? (20 * groups + 10 * visit + 1) / 3 : 4 * groups + 3 * visit;
        const int cost = span + 1235 * row_us * units;
        int take = (int)(budget / cost);
        if (take > candidates) take = candidates;
        if (take > (CC_DOWN_ROWS - rows) / visit) take = (CC_DOWN_ROWS - rows) / visit;
        if (count == visit && rank < take) {
            place = used + rank;
            row = rows + rank * visit;
        }
        used += take;
        rows += take * visit;
        budget -= (long long)take * cost;
    }
    int rest = 0;
    const int tail = moe_block_excl_scan<NT>(tid < n && place < 0, ws, rest);
    if (!tid) {
        job->rows = rows;
        job->fmt = fmt;
        job->threads = threads;
        hdr[Q38_NROW] = rows;
    }
    if (tid >= n) return;
    if (place < 0) place = used + tail;
    hdr[1 + place] = e;
    hdr[CC_ROWS_PLACE + e] = place;
    if (row >= 0) {
        hdr[CC_ROWS_CPU + e] = 1;
        for (int j = 0; j < count; ++j) {
            hdr[Q38_POS + row + j] = m.base[e] + j;
            job->weights[row + j] = (const unsigned char *)tab[p.t_off + e].d;
        }
    }
}

/* For the first k down experts, maximize the number of single visits
 * whose gate and up also stay in RAM. The GPU still computes the SiLU
 * from both raw dot products. Divide down into k-l early and l late
 * experts, placing all host gate products at the start of the late set.
 * Limits in bytes of PCIe time, with 12,350 bytes per microsecond:
 *
 *  total bus      n*span - k*dn - g*gu
 *  host start     max(g*gate_cost, (k-l)*gu)
 *  late start     max(host start + early work, (k-g)*gu)
 *
 * The late work fits if cost[l] <= (n-k)*span - overhead.
 * A larger l relaxes the first deadline, so choose the largest one.
 * Both position lists and the additional pairs of weight pointers are
 * bounded before publishing an assignment to the block. */
static __device__ __forceinline__ unsigned long long q38_gate_assignment(
    int n, int k, int ones, const int *rows, const int *units, int row_us, int span,
    int gu, int gate_us, int extra_us, int twice = 0) {
    if (rows[k] > 2 * CC_DOWN_ROWS) return 0;
    const long long remaining = (long long)(n-k) * span - 12350LL * extra_us;
    if (remaining < 0) return 0;
    int lo = 0, hi = k;
    while (lo < hi) {
        const int m = (lo + hi + 1) / 2;
        if (rows[m] <= CC_DOWN_ROWS && units[m]*1235LL*row_us <= remaining) lo = m;
        else hi = m-1;
    }
    const int late = lo, first = k-late;
    if (rows[k] - rows[late] > CC_DOWN_ROWS) return 0;
    const long long space = remaining + (long long)k*gu - units[k]*1235LL*row_us;
    if (space < (long long)first*gu) return 0;
    int pairs = (int)(space / (gu + 24700LL*gate_us));
    const int waiting = (int)(space / gu) - first;
    if (pairs > ones) pairs = ones;
    /* A second visit reuses the weight unpacking. Its CPU cost is
     * priced at eight tenths of a full visit. Each selected token needs
     * two pointers, even if they refer to the same pair of matrices. */
    if (twice && pairs == ones && ones < CC_DOWN_ROWS/2) {
        const long long spare = space - ones * (gu + 24700LL*gate_us);
        int more = (int)(spare / (gu + 44460LL*gate_us));
        const int room = (CC_DOWN_ROWS/2 - ones)/2;
        if (more > room) more = room;
        if (more > twice) more = twice;
        pairs += more;
    }
    if (pairs > waiting) pairs = waiting;
    if (pairs > late) pairs = late;
    if (pairs > CC_DOWN_ROWS/2) pairs = CC_DOWN_ROWS/2;
    const unsigned long long saved = (unsigned long long)k*(span-gu) + (unsigned long long)pairs*gu;
    return (saved << 30) | (unsigned(k) << 20) | (unsigned(late) << 10) | unsigned(pairs);
}

/* Two independent batches share the host worker. The second one's gate
 * and up weights are copied while the CPU is working on the first.
 * Shorter jobs go in batch 2 to keep the first batch running until the
 * last gate/up transfer for batch 2. A prefix of k jobs is feasible if
 * both the CPU and the bus have finished by the GPU down projection. */
__global__ static void q38_choose_batches_k(const CcExpert *tab, CcMoe p, MoeSort m, int *hdr, CcDownRows *job,
                                            int row_us, int span, int threads, int extra_us, CcDownRows *pair, int gate_us, int group_two, int slots) {
    COLI_PDL_WAIT();
    constexpr int NT = 512;
    __shared__ int ws[NT / 32 + 1], units[NT + 1], rows[NT + 1], pick;
    __shared__ unsigned long long bid;
    const int tid = threadIdx.x;
    int n = hdr[0], e = tid < n ? hdr[tid + 1] : -1;
    const int fmt = p.fmt_d ? p.fmt_d : p.fmt;
    // stage_rows_async checks both formats and the actual byte sizes.
    const int dn = fmt == 106 ? 1126400 : fmt == 120 ? 921600 : 460800, gu = span - dn;
    const bool requested = slots > 0;
    if (requested) {
        // The original scan is bounded by the physical slot count. Extend it
        // locally so the host can choose among all misses. Keep the existing
        // order for those that fit. Noncanonical views keep the old layout.
        const CcExpert &x = tab[p.t_off + tid];
        const bool live = m.cnt[tid] > 0 && x.host;
        const uintptr_t g = (uintptr_t)x.g;
        const bool irregular = live && (!g || (g & 15u) ||
            (uintptr_t)x.u != g + gu / 2 || (uintptr_t)x.d != g + gu);
        if (__syncthreads_or(irregular)) slots = 0;
        if (slots) {
            const bool extra = live && hdr[CC_ROWS_PLACE + tid] < 0;
            int more;
            const int rank = moe_block_excl_scan<NT>(extra, ws, more);
            if (extra) units[rank + 1] = tid;
            __syncthreads();
            if (tid >= n && tid < n + more) e = units[tid - n + 1];
            n += more;
            __syncthreads();
        }
    }
    int count = 0;
    if (e >= 0) {
        const CcExpert &x = tab[p.t_off + e];
        if (x.host && (const char *)x.d >= (const char *)x.u) count = m.cnt[e];
    }
    if (!tid) {
        pick = units[0] = rows[0] = 0;
        bid = 0;
    }
    int singles = 0, doubles = 0;
    int used = 0, work = 0, offset = 0, place = -1;
#pragma unroll 1
    for (int f = 1; f <= 12; ++f) {
        int all;
        int rank = moe_block_excl_scan<NT>(count == f, ws, all);
        if (f == 1) singles = all;
        if (f == 2 && group_two) doubles = all;
        const int groups = (f + 3) / 4;
        const int cost = fmt != 142 ? (20 * groups + 10 * f + 1) / 3 : 4 * groups + 3 * f;
        if (count == f) {
            place = used + rank;
            units[place + 1] = work + (rank + 1) * cost;
            rows[place + 1] = offset + (rank + 1) * f;
        }
        used += all;
        work += all * cost;
        offset += all * f;
    }
    __syncthreads();
    // Try every cutoff in parallel. One unit is 1/10 of row_us.
    // For a prefix k, find the largest second batch l that can be
    // fetched during the first batch. All of batch 1's gate/up bytes
    // must arrive before the first CPU task can start. The cost left
    // for the CPU excludes those bytes and every omitted down matrix.
    const int k = tid + 1;
    if (gate_us && k <= used) {
        const unsigned long long trial = q38_gate_assignment(
            n, k, singles, rows, units, row_us, span, gu, gate_us, extra_us, doubles);
        if (trial) atomicMax(&bid, trial);
    } else if (k <= used && rows[k] <= 2 * CC_DOWN_ROWS) {
        const long long all = units[k] * 1235LL * row_us;
        int lo = 0, hi = k;
        while (lo < hi) {
            int mid = (lo + hi + 1) / 2;
            if (rows[mid] <= CC_DOWN_ROWS && mid * gu + units[mid] * 1235LL * row_us <= all) lo = mid;
            else hi = mid - 1;
        }
        const int l = lo;
        if (rows[k] - rows[l] <= CC_DOWN_ROWS &&
            (long long)(k - l) * gu + all + k * dn + (long long)extra_us * 12350 <= (long long)n * span)
            atomicMax(&pick, (k << 10) + l);
    }
    __syncthreads();
    const int take = gate_us ? (int)((bid >> 20) & 1023) : pick >> 10;
    const int late = gate_us ? (int)((bid >> 10) & 1023) : pick & 1023;
    const int pairs = (int)(bid & 1023);
    if (gate_us && !tid) {
        pair->rows = rows[pairs];
        pair->fmt = p.fmt;
        pair->threads = threads;
        hdr[Q38_NROW+2] = rows[pairs];
    }
    const int wave = place >= 0 && place < take ? (place < late ? 2 : 1) : 0;
    int unused;
    int tail = moe_block_excl_scan<NT>(tid < n && !wave, ws, unused);
    if (tid < 2) {
        int length = tid ? rows[late] : rows[take] - rows[late];
        job[tid].rows = length;
        job[tid].fmt = fmt;
        job[tid].threads = threads;
        hdr[Q38_NROW + tid] = length;
    }
    if (slots) {
        const Q38Reuse r = q38_reuse_plan(n, take, pairs, slots, span, gu);
        if (!tid) {
            hdr[0] = r.full + r.staged;
            hdr[Q38_REUSE_PREFIX] = r.prefix;
        }
        if (tid >= n) return;
        const int index = wave ? place - pairs : tail;
        const int entry = q38_reuse_map(r, wave, index, gu);
        if (entry >= 0) hdr[1 + (wave ? r.full + index : index)] = e;
        hdr[CC_ROWS_PLACE + e] = entry;
    } else {
        if (requested && !tid) hdr[Q38_REUSE_PREFIX] = n;
        if (tid >= n) return;
        const int pos = wave ? place : take + tail;
        hdr[1 + pos] = e;
        hdr[CC_ROWS_PLACE + e] = pos;
    }
    if (wave) {
        const int off = rows[place] - (wave == 1 ? rows[late] : 0);
        const int b = wave - 1;
        hdr[CC_ROWS_CPU + e] = place < pairs ? 3 : wave;
        // Both 448-entry position tables fit in the original 448
        // words. The launcher checks p.S*p.K before narrowing.
        unsigned short *positions = reinterpret_cast<unsigned short *>(hdr + Q38_POS) + b * CC_DOWN_ROWS;
        for (int j = 0; j < count; ++j) {
            if (place < pairs) {
                pair->weights[2 * (off+j)] = (const unsigned char *)tab[p.t_off + e].g;
                pair->weights[2 * (off+j) + 1] = (const unsigned char *)tab[p.t_off + e].u;
            }
            positions[off + j] = m.base[e] + j;
            job[b].weights[off + j] = (const unsigned char *)tab[p.t_off + e].d;
        }
    }
}

/* g is a prefix of the second CPU batch. No activation is re-rounded
 * here. The input is the very same half array read by hcm_moe_gu_k. */
__global__ static void q38_gate_send_k(const __half *x, MoeSort m, const int *hdr, CcDownRows *job) {
    COLI_PDL_WAIT();
    const int row = blockIdx.x;
    if (row >= hdr[Q38_NROW+2]) return;
    const int pos = reinterpret_cast<const unsigned short *>(hdr + Q38_POS)[CC_DOWN_ROWS + row];
    const int src = m.order[pos] / 10;
    const uint4 *in = reinterpret_cast<const uint4 *>(x + (size_t)src * 2560);
    uint4 *out = reinterpret_cast<uint4 *>(job->output[row]);
    for (int j = threadIdx.x; j < 320; j += blockDim.x) out[j] = in[j];
}

__global__ static void q38_gate_finish_k(float *hid, const int *hdr, const CcDownRows *job) {
    COLI_PDL_WAIT();
    const int row = blockIdx.x;
    if (row >= hdr[Q38_NROW+2]) return;
    const int pos = reinterpret_cast<const unsigned short *>(hdr + Q38_POS)[CC_DOWN_ROWS + row];
    const uint32_t *v = job->output[row]+1280;
    for (int j = threadIdx.x; j < 640; j += blockDim.x)
        hid[pos * 640 + j] = hcg_epi_glu(HcgEpi{}, __uint_as_float(v[j]), __uint_as_float(v[640+j]));
}

__global__ static void q38_send_k(const float *hid, const int *hdr, CcDownRows *job, int dual, int side) {
    COLI_PDL_WAIT();
#if HCM_BODY
    const int r = blockIdx.x;
    if (r >= hdr[Q38_NROW + side]) return;
    const int pos =
        dual ? reinterpret_cast<const unsigned short *>(hdr + Q38_POS)[side * CC_DOWN_ROWS + r] : hdr[Q38_POS + r];
    job += side;
    const int j = threadIdx.x;
    float4 v = reinterpret_cast<const float4 *>(hid)[pos * 160 + j];
    reinterpret_cast<uint2 *>(job->input[r])[j] =
        make_uint2(bd_h2u(__halves2half2(hcg_h(v.x), hcg_h(v.y))), bd_h2u(__halves2half2(hcg_h(v.z), hcg_h(v.w))));
#endif
}
/* The mapped host result has all 2560 columns. The device iterates
 * over disjoint slices and consumes a compact row, including the tail. */
__global__ static void q38_collect_k(float *dst, const int *hdr, const CcDownRows *job, int first, int width,
                                     int dual) {
    COLI_PDL_WAIT();
    const int side = blockIdx.x >= CC_DOWN_ROWS;
    const int r = blockIdx.x - side * CC_DOWN_ROWS;
    if (r >= hdr[Q38_NROW + side]) return;
    const int pos = dual ? reinterpret_cast<const unsigned short *>(hdr + Q38_POS)[blockIdx.x] : hdr[Q38_POS + r];
    job += side;
    uint4 *out = reinterpret_cast<uint4 *>(dst + (size_t)pos * width);
    const uint4 *in = reinterpret_cast<const uint4 *>(job->output[r] + first);
    for (int j = threadIdx.x; j < width / 4; j += blockDim.x) out[j] = in[j];
}
#endif

__global__ static void __launch_bounds__(256) moe_rows_stage_k(const CcExpert *__restrict__ tab, CcMoe p,
                                                               char *__restrict__ stg, size_t sslot, size_t gub, size_t dnb, int part = 0) {
    COLI_PDL_WAIT();
    const int *hdr = (const int *)stg;
    const int n_places = hdr[0];
    size_t step = (size_t)gridDim.x * blockDim.x;
    for (int place = (int)blockIdx.y; place < n_places; place += (int)gridDim.y) {
        int e = hdr[1 + place];
        // Part 7 may overlap the host-input GEMMs; part 8 runs after
        // their final read. Their disjoint union is the old part 4.
        if (part == 7 && place >= hdr[Q38_REUSE_PREFIX]) continue;
        if (part == 8 && place < hdr[Q38_REUSE_PREFIX]) continue;
        // 3 and 6 are the disjoint gate/up batches for CPU down.
        if (part >= 3 && hdr[CC_ROWS_CPU + e] != (part == 3 ? 1 : part == 6 ? 2 : 0)) continue;
        CcExpert x = tab[p.t_off + e];
        const char *g = (const char *)x.g, *u = (const char *)x.u, *d = (const char *)x.d;
        if (!x.host || !g || u < g || d < g) continue;
        size_t a = (size_t)(u - g) + gub, b = (size_t)(d - g) + dnb;
        size_t sp = ((a > b ? a : b) + 15) / 16 * 16;
        if (!sp || sp > sslot) continue;
        const uint4 *src = (const uint4 *)g;
        size_t offset = (size_t)place * sslot;
        if (part == 3 || part == 6) {
            const int entry = hdr[CC_ROWS_PLACE + e];
            if (entry >= Q38_GU_OFFSET) offset = q38_reuse_offset(entry);
        }
        uint4 *dst = (uint4 *)(stg + BD_ROWS_STAGE_HDR + offset);
        size_t nv = sp / 16;
        // The two passes cover exactly [0, sp), including any padding. A layout
        // that interleaves the matrices must be completely ready for GU.
        if (part) {
            size_t cut = (size_t)(d - g);
            if (cut < a || (cut & 15u)) cut = sp;
            if (part == 1 || part == 3 || part == 4 || part == 6 || part == 7 || part == 8) nv = cut / 16;
            else { src += cut / 16; dst += cut / 16; nv -= cut / 16; }
        }
        for (size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x; v < nv; v += 4 * step) {
            uint4 r0 = bd_ldcs_u4(&src[v]), r1, r2, r3;
            if (v + step < nv) r1 = bd_ldcs_u4(&src[v + step]);
            if (v + 2 * step < nv) r2 = bd_ldcs_u4(&src[v + 2 * step]);
            if (v + 3 * step < nv) r3 = bd_ldcs_u4(&src[v + 3 * step]);
            bd_stcs_u4(&dst[v], r0);
            if (v + step < nv) bd_stcs_u4(&dst[v + step], r1);
            if (v + 2 * step < nv) bd_stcs_u4(&dst[v + 2 * step], r2);
            if (v + 3 * step < nv) bd_stcs_u4(&dst[v + 3 * step], r3);
        }
    }
}
static inline dim3 moe_rows_stage_grid(int max_y, int hint = 0) {
    const char *e = getenv("COLI_CUDA_ROWS_STAGE_CTAS");
    int ctas = (e && *e) ? atoi(e) : (hint > 0 ? hint : 32);
    if (ctas <= 0) return dim3(16u, (unsigned)max_y);
    unsigned gx = ctas >= 32 ? 8u : 4u;
    unsigned gy = (unsigned)((ctas + (int)gx - 1) / (int)gx);
    if (gy < 1u) gy = 1u;
    if ((int)gy > max_y) gy = (unsigned)max_y;
    return dim3(gx, gy);
}
static inline bool rows_stage_auto(const DeviceContext *ctx, const CcMoe &p) {
    return q38_cuda_experts(p.D, p.I, p.K, p.E) && q38_cuda_hcm(ctx->compute_major) &&
           !p.act && !p.esc_off && !p.planar && q38_cuda_expert_formats(p.fmt, p.fmt_d) && q38_cuda_auto();
}
static inline int rows_stage_ctas(const DeviceContext *ctx, const CcMoe &p) {
    // Wide host teams use the measured copy grid even when the CPU
    // handles some down products. Preserve the small-team schedule.
    if (!ctx->rows_copy_ctas || (ctx->down && ctx->down->pending && ctx->down->threads <= 12) || !rows_stage_auto(ctx, p))
        return 0;
    const char *ctas = getenv("COLI_CUDA_ROWS_STAGE_CTAS");
    const char *mode = getenv("COLI_CUDA_ROWS_STAGE_GU");
    return (ctas && *ctas) || (mode && *mode && atoi(mode) != 2) ? 0 : ctx->rows_copy_ctas;
}
static inline int rows_stage_lowpri_on(int hint) {
    const char *e = getenv("COLI_CUDA_ROWS_STAGE_LOWPRI");
    return e && *e ? *e != '0' : !hint;
}
// 1 is the split-copy control. 2 starts the pooled GU during the down copy.
// ev_staged still protects all three matrices, including users on the copy stream.
static int stage_rows_async(DeviceContext *ctx, cudaStream_t stream, const CcExpert *tab, const CcMoe &p,
                            char *stage, size_t slot, size_t gu, size_t dn, int max_y, MoeSort m, int cols, int hint) {
    const char *opt = getenv("COLI_CUDA_ROWS_STAGE_GU");
    const bool automatic = rows_stage_auto(ctx, p);
    const int mode = opt && *opt ? atoi(opt) : automatic ? 2 : 0;
    const bool split = max_y > 0 && (mode == 1 || mode == 2);
    ctx->rows_gu_early = split && mode == 2;
    Q38Down *h = ctx->down;
    if (h) {
        const int fd = p.fmt_d ? p.fmt_d : p.fmt;
        const bool eligible = ctx->rows_gu_early && !(cols & 127) && cols >= 0 && !p.lay_S &&
            p.D == 2560 && p.K == 10 && p.E == 512 && p.I == 640 && !p.act && !p.esc_off &&
            (fd == 120 || q38_cuda_sm80(ctx->compute_major, ctx->compute_minor)) &&
            (h->q5 ? (fd == 106 && dn == 1126400) :
                     ((fd == 120 && dn == 921600) || (fd == 142 && dn == 460800)));
        h->active = eligible ? h->pending : nullptr;
        h->pending = nullptr;
    }
    if (h && h->active) {
        const dim3 grid = moe_rows_stage_grid(max_y, hint);
        // The large-group path retains 32-bit sorted positions.
        h->dual = p.S > 0 && p.S <= 65535 / p.K;
        h->gate = h->dual && !cc_moe_up_fmt(&p) && h->gate_us > 0 &&
                  ((p.fmt == 122 && gu == 524800) || (p.fmt == 118 && gu == 627200) ||
                   (p.fmt == 116 && gu == 422400));
        h->reuse = q38_cuda_reuse_stage(automatic, h->gate, p.planar, max_y, slot, gu, dn)
                       ? stream : nullptr;
        if (h->dual) {
            // Allow extra time for the two half-row transfers and third callback.
            const int overhead_us = h->gate ? 900 : 650;
            const char *group_opt = h->gate ? getenv("COLI_CUDA_Q38_GATE_PAIR") : nullptr;
            const int two = group_opt && *group_opt ? (group_opt[0] == '1' && !group_opt[1])
                                                   : (h->gate && automatic);
            coli_launch(q38_choose_batches_k, 1, 512, 0, stream, tab, p, m, (int *)stage, h->mapped,
                        (int)h->row_us, (int)(gu * 2 + dn), (int)h->threads, overhead_us, h->pair_dev,
                        h->gate ? h->gate_us : 0, two, h->reuse ? max_y : 0);
            if (h->gate && !cuda_ok(cudaEventRecord(h->chosen, stream), "moe host pair selection")) return 0;
        } else {
            coli_launch(q38_choose_k, 1, 512, 0, stream, tab, p, m, (int *)stage, h->mapped,
                        (int)h->row_us, (int)(gu * 2 + dn), (int)h->threads);
        }
        coli_launch(moe_rows_stage_k, grid, 256, 0, stream, tab, p, stage, slot, gu, dn, 3);
        if (!cuda_ok(cudaEventRecord(h->selected, stream), "moe host gate/up")) return 0;
        if (h->dual) {
            coli_launch(moe_rows_stage_k, grid, 256, 0, stream, tab, p, stage, slot, gu, dn, 6);
            if (!cuda_ok(cudaEventRecord(h->rest, stream), "second batch of gate/up weights")) return 0;
        }
        if (h->reuse) {
            h->reuse_grid = max_y; h->reuse_gu = gu; h->reuse_dn = dn;
            coli_launch(moe_rows_stage_k, grid, 256, 0, stream, tab, p, stage, slot, gu, dn, 7);
            return 1;
        }
        coli_launch(moe_rows_stage_k, grid, 256, 0, stream, tab, p, stage, slot, gu, dn, 4);
        if (!cuda_ok(cudaEventRecord(ctx->ev_rows_gu, stream), "moe remaining gate/up")) return 0;
        coli_launch(moe_rows_stage_k, grid, 256, 0, stream, tab, p, stage, slot, gu, dn, 5);
        return cuda_ok(cudaEventRecord(ctx->ev_staged, stream), "moe remaining down");
    }
    if (max_y > 0) {
        const dim3 grid = moe_rows_stage_grid(max_y, hint);
        coli_launch(moe_rows_stage_k, grid, 256, 0, stream, tab, p, stage, slot, gu, dn, split ? 1 : 0);
        if (split) {
            if (!cuda_ok(cudaEventRecord(ctx->ev_rows_gu, stream), "moe rows GU event")) return 0;
            coli_launch(moe_rows_stage_k, grid, 256, 0, stream, tab, p, stage, slot, gu, dn, 2);
        }
    }
    return cuda_ok(cudaEventRecord(ctx->ev_staged, stream), "moe rows stage event");
}
__global__ static void moe_sort_place_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    int a = blockIdx.x * 256 + threadIdx.x;
    if (a >= p.S * p.K) return;
    int e = moe_slot_expert(tab, ids, p, a);
    if (e < 0) { m.posof[a] = -1; return; }
    int pos = m.base[e] + atomicAdd(&m.cur[e], 1);
    m.order[pos] = a; m.posof[a] = pos;
}
/* a tile's m.TR rows (xr and pr that many): x rows (the slots' tokens) and places, the expert's rows left */
__device__ __forceinline__ int moe_tile_rows(const MoeSort &m, const CcMoe &p, int t, int *xr, int *pr, int *e_out, int down) {
    int e = m.te[t], r0 = m.tr[t], M = m.cnt[e] - r0;
    if (M > m.TR) M = m.TR;
    if ((int)threadIdx.x < m.TR) {
        int pos = m.base[e] + r0 + (threadIdx.x < M ? threadIdx.x : 0);
        pr[threadIdx.x] = pos;
        xr[threadIdx.x] = down ? pos : m.order[pos] / p.K;
    }
    *e_out = e;
    return M;
}
template<int WF>
__global__ static void __launch_bounds__(128) tcg_moe_gu_k(const CcExpert *__restrict__ tab, const float *__restrict__ x, float *__restrict__ hid, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 0);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[2] = {(const uint8_t *)ex.g, (const uint8_t *)ex.u}; const float *Sc[2] = {ex.gs, ex.us};
    tcg_tile<WF, 2>(hid, p.I, pr, x + p.x_off, p.x_row, xr, M, W, Sc, p.gs, p.I, p.D, blockIdx.x * TCG_BN);
}
template<int WF>
__global__ static void __launch_bounds__(128) tcg_moe_dn_k(const CcExpert *__restrict__ tab, float *__restrict__ hid, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 1);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[1] = {(const uint8_t *)ex.d}; const float *Sc[1] = {ex.ds};
    size_t A = (size_t)p.S * p.K;
    tcg_tile<WF, 1>(hid + A * p.I, p.D, pr, hid, p.I, xr, M, W, Sc, p.gs, p.D, p.I, blockIdx.x * TCG_BN);
}
/* y[s] = the host's row (or 0), then each held slot's w * down, in rank order (its place) */
__global__ static void moe_rows_sum_k(const float *__restrict__ w, const float *__restrict__ hid, const float *__restrict__ hy,
                                      float *__restrict__ y, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    int s = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= p.D) return;
    const float *yd = hid + (size_t)(p.lay_S > 0 ? p.lay_S : p.S) * p.K * p.I;   /* the layout's (CcMoe.lay_S) */
    float v = p.h_off >= 0 ? hy[p.h_off + (size_t)s * p.D + d] : 0.f;
    for (int k = 0; k < p.K; k++) {
        int pos = m.posof[(p.lay_s0 + s) * p.K + k];
        if (pos >= 0) v += w[p.w_off + s * p.w_row + k] * yd[(size_t)pos * p.D + d];
    }
    y[p.y_off + (size_t)s * p.y_row + d] = v;
}
/* Four adjacent outputs use the same routing weights and row indices. */
__global__ static void moe_rows_sum_f4_k(const float *__restrict__ w, const float *__restrict__ hid, const float *__restrict__ hy,
                                         float *__restrict__ y, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    const int s = blockIdx.y, d4 = blockIdx.x * 256 + threadIdx.x, D4 = p.D >> 2;
    if (d4 >= D4) return;
    const float4 *yd4 = reinterpret_cast<const float4 *>(hid + (size_t)(p.lay_S > 0 ? p.lay_S : p.S) * p.K * p.I);
    float4 v = p.h_off >= 0 ? reinterpret_cast<const float4 *>(hy + p.h_off + (size_t)s * p.D)[d4] : make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < p.K; k++) {
        int pos = m.posof[(p.lay_s0 + s) * p.K + k];
        if (pos >= 0) {
            const float wk = w[p.w_off + s * p.w_row + k];
            const float4 dv = yd4[(size_t)pos * D4 + d4];
            v.x += wk * dv.x; v.y += wk * dv.y; v.z += wk * dv.z; v.w += wk * dv.w;
        }
    }
    reinterpret_cast<float4 *>(y + p.y_off + (size_t)s * p.y_row)[d4] = v;
}
static inline void moe_rows_sum_tile(const float *w, const float *hid, const float *hy, float *y, MoeSort m, const CcMoe &p, cudaStream_t st) {
    if (((p.I & 3) == 0) && ((p.D & 3) == 0) && ((p.y_off & 3) == 0) && ((p.y_row & 3) == 0) && (p.h_off < 0 || (p.h_off & 3) == 0)) {
        dim3 g((unsigned)((p.D / 4 + 255) / 256), (unsigned)p.S);
        coli_launch(moe_rows_sum_f4_k, g, 256, 0, st, w, hid, hy, y, m, p);
    } else {
        dim3 g((unsigned)((p.D + 255) / 256), (unsigned)p.S);
        coli_launch(moe_rows_sum_k, g, 256, 0, st, w, hid, hy, y, m, p);
    }
}
static inline void moe_rows_sum_launch(const float *w, const float *hid, const float *hy, float *y, MoeSort m, const CcMoe &p, cudaStream_t st) {
    if (p.S <= 65535) return moe_rows_sum_tile(w, hid, hy, y, m, p, st);
    // grid.y is limited to 65535. Keep positions relative to the original
    // sorted group while advancing the three unsorted row buffers together.
    for (int first = 0; first < p.S; ) {
        CcMoe part = p;
        part.S = p.S - first < 32768 ? p.S - first : 32768;
        part.lay_S = p.lay_S > 0 ? p.lay_S : p.S;
        part.lay_s0 = p.lay_s0 + first;
        moe_rows_sum_tile(w + (size_t)first * p.w_row, hid,
                          p.h_off >= 0 ? hy + (size_t)first * p.D : hy,
                          y + (size_t)first * p.y_row, m, part, st);
        first += part.S;
    }
}
template<int WF>
__global__ static void __launch_bounds__(256) hcg_moe_gu_k(const CcExpert *__restrict__ tab, const float *__restrict__ x, float *__restrict__ hid, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 0);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[2] = {(const uint8_t *)ex.g, (const uint8_t *)ex.u}; const float *Sc[2] = {ex.gs, ex.us};
    hcg_tile<WF, 2>(hid, p.I, pr, x + p.x_off, p.x_row, xr, M, W, Sc, p.gs, p.I, p.D, blockIdx.x * TCG_BN, WF == 4 && ex.planar);
}
template<int WF>
__global__ static void __launch_bounds__(256) hcg_moe_dn_k(const CcExpert *__restrict__ tab, float *__restrict__ hid, MoeSort m, CcMoe p) {
    COLI_PDL_WAIT();
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 1);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    const uint8_t *W[1] = {(const uint8_t *)ex.d}; const float *Sc[1] = {ex.ds};
    size_t A = (size_t)p.S * p.K;
    hcg_tile<WF, 1>(hid + A * p.I, p.D, pr, hid, p.I, xr, M, W, Sc, p.gs, p.D, p.I, blockIdx.x * TCG_BN, WF == 4 && ex.planar);
}
/* a GGUF's experts (WF 100, or a type's own, hcg_bt_wf): gate and up of type fmt, down of fmt_d, the
 * decoders' table btab */
template<int WF>
__global__ static void __launch_bounds__(256) hcg_moe_gu_bd_k(const CcExpert *__restrict__ tab, const float *__restrict__ x, float *__restrict__ hid,
                                                              MoeSort m, CcMoe p, const bd_u32 *__restrict__ btab,
                                                              const char *__restrict__ stg = nullptr, size_t sslot = 0) {
    COLI_PDL_WAIT();
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 0);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    bd_rows_stage_at(&ex, stg, sslot, e);
    const uint8_t *W[2] = {(const uint8_t *)ex.g, (const uint8_t *)ex.u};
    const float *Sc[2] = {reinterpret_cast<const float *>(btab), reinterpret_cast<const float *>(btab)};
    HcgEpi ep = {p.act, p.act_a, p.act_b, p.esc_off > 0 ? moe_esc(tab, p, e).x : 0.f, 0.f};   /* Inkling-2's (CcMoe.act, esc_off) */
    hcg_tile<WF, 2>(hid, p.I, pr, x + p.x_off, p.x_row, xr, M, W, Sc, p.fmt, p.I, p.D, blockIdx.x * TCG_BN, 0, 0, -1, nullptr, ep, cc_moe_up_fmt(&p));
}
template<int WF>
__global__ static void __launch_bounds__(256) hcg_moe_dn_bd_k(const CcExpert *__restrict__ tab, float *__restrict__ hid, MoeSort m, CcMoe p,
                                                              const bd_u32 *__restrict__ btab,
                                                              const char *__restrict__ stg = nullptr, size_t sslot = 0) {
    COLI_PDL_WAIT();
    __shared__ int xr[64], pr[64];
    if ((int)blockIdx.y >= *m.ntile) return;
    int e, M = moe_tile_rows(m, p, blockIdx.y, xr, pr, &e, 1);
    __syncthreads();
    CcExpert ex = tab[p.t_off + e];
    bd_rows_stage_at(&ex, stg, sslot, e);
    const uint8_t *W[1] = {(const uint8_t *)ex.d};
    const float *Sc[1] = {reinterpret_cast<const float *>(btab)};
    size_t A = (size_t)p.S * p.K;
    HcgEpi ep = {0, 0.f, 0.f, 0.f, p.esc_off > 0 ? moe_esc(tab, p, e).y : 0.f};   /* down's scale outside the matrix */
    hcg_tile<WF, 1>(hid + A * p.I, p.D, pr, hid, p.I, xr, M, W, Sc, p.fmt_d ? p.fmt_d : p.fmt, p.D, p.I, blockIdx.x * TCG_BN, 0, 0, -1, nullptr, ep);
}

/* Qwen3.8 grouped prefill on SM80 and newer. Expand only frequently used experts to
 * the exact half inputs of hcm_mma. During gate/up the temporary panels
 * occupy the unused down slice. During down they occupy the expired input.
 * Neither pass changes the stored quantization or borrows any extra slots. */
#ifndef COLI_Q38_PANEL_CUH
#define COLI_Q38_PANEL_CUH
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)

/* After moe_sort_place_k, cur is dead. Reuse it as a 1-based expert map.
 * Equal counts retain expert order. No unexpanded slot can be read. */
__global__ static void q38_panel_rank_k(const CcExpert *tab, MoeSort m, int offset, int *keys, int capacity) {
    COLI_PDL_WAIT();
    __shared__ int counts[512];
    const int e = threadIdx.x;
    const int n = tab[offset + e].host ? 0 : m.cnt[e];
    counts[e] = n;
    if (e < capacity) keys[e] = -1;
    __syncthreads();
    int r = 0;
    if (n >= 384) {
        #pragma unroll 8
        for (int j = 0; j < 512; ++j) r += counts[j] > n || (counts[j] == n && j < e);
        if (r < capacity) {
            keys[r] = e;
            m.cur[e] = r + 1;
            return;
        }
    }
    m.cur[e] = 0;
}

template<int T, bool GU, int TU = T>
__global__ static void q38_panel_unpack_k(const CcExpert *tab, int offset, const int *keys,
                                           __half *packed, int rw, const bd_u32 *lut) {
    COLI_PDL_WAIT();
#if HCM_BODY
    constexpr int K = GU ? Q38_PANEL_D : Q38_PANEL_I, N = GU ? Q38_PANEL_I : Q38_PANEL_D;
    const int e = keys[blockIdx.y];
    if (e < 0) return;
    const CcExpert &ex = tab[offset + e];
    const int t = blockDim.x * blockIdx.x + threadIdx.x;
    const int n = t / (K / 16), k = t % (K / 16) * 16;
    const bd_u32 *src = (const bd_u32 *)(GU ? (n < N ? ex.g : ex.u) : ex.d);
    HcmRaw a = {};
    bd_u32 u[8];
    if (GU && T != TU && n >= N) {
        static_assert(T == TU || (T == 22 && TU == 16), "unsupported mixed panel");
        constexpr int up_words = K / 256 * 66 / 4;
        hcm_fetch<TU>(a, src + up_words * (n - N), k);
        hcm_dec<TU>(a, k, u, lut);
    } else {
        hcm_fetch<T>(a, src + rw * (n >= N ? n - N : n), k);
        hcm_dec<T>(a, k, u, lut);
    }
    uint4 *p = reinterpret_cast<uint4 *>(packed + (size_t)blockIdx.y * (GU ? 2 * N : N) * K);
    p[2 * t] = make_uint4(u[0], u[1], u[2], u[3]);
    p[2 * t + 1] = make_uint4(u[4], u[5], u[6], u[7]);
#endif
}

/* Each warp covers 64 by 64 outputs, in hcm_body's original MMA
 * order. A wider gate/up tile shares the same 128 activation rows
 * across eight warps instead of reading them again in another block. */
static constexpr size_t Q38_GU_WIDE_BYTES = 3 * (128 + 256) * 64;
template<bool GU, int Depth, bool Pipe = (Depth == 2), int BN = 128>
__global__ static void __launch_bounds__(BN) q38_panel_product_k(const __half *__restrict__ x,
        void *__restrict__ y, const __half *__restrict__ packed, MoeSort m, int first, int width) {
    COLI_PDL_WAIT();
#if HCM_BODY
    constexpr int K = GU ? Q38_PANEL_D : Q38_PANEL_I, N = GU ? Q38_PANEL_I : Q38_PANEL_D;
    constexpr int NT = BN, NX = 128 * 4 / NT, stage = (128 + BN) * 64;
    static_assert(BN == 128 || (BN == 256 && GU && Pipe && Depth == 3 && 2 * N % BN == 0));
    const int tile = blockIdx.y;
    if (tile >= *m.ntile) return;
    const int e = m.te[tile], rank = m.cur[e] - 1;
    if (rank < 0) return;
    const int r0 = m.tr[tile], start = m.base[e] + r0, rows = m.cnt[e] - r0;
    const int n0 = first + blockIdx.x * BN;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32, g = lane >> 2, tig = lane & 3;
    const int pr = warp % 2, pc = warp / 2;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    extern __shared__ __align__(128) unsigned char storage[];
    const unsigned base = (unsigned)__cvta_generic_to_shared(storage);
    const __half *xp[NX], *wp[4];
    unsigned xd[NX], wd[4];
    #pragma unroll
    for (int a = 0; a < NX; ++a) {
        const int r = t / 4 + a * (NT / 4);
        const int rr = start + (r < rows ? r : 0);
        xp[a] = x + (size_t)(GU ? m.order[rr] / 10 : rr) * K + (t & 3) * 8;
        xd[a] = base + hcm_swz(r, t & 3);
    }
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        const int r = t / 4 + a * (NT / 4);
        const int ri = GU ? n0 / 2 + (r / 16) * 8 + (r & 7) + (r & 8 ? N : 0) : n0 + r;
        wp[a] = packed + ((size_t)rank * (GU ? 2 * N : N) + ri) * K + (t & 3) * 8;
        wd[a] = base + 8192 + hcm_swz(r, t & 3);
    }
    auto copy = [&](int k) {
        const int ofs = (k % Depth) * stage;
        if (k < K / 32) {
            #pragma unroll
            for (int a = 0; a < NX; ++a)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(xd[a] + ofs), "l"(xp[a] + k * 32));
            #pragma unroll
            for (int b = 0; b < 4; ++b)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(wd[b] + ofs), "l"(wp[b] + k * 32));
        }
        asm volatile("cp.async.commit_group;");
    };
    #pragma unroll
    for (int a = 0; a < Depth - 1; ++a) copy(a);
    float acc[4][8][4] = {};
    if constexpr (Pipe) {
        static_assert((GU && Depth == 2) || Depth == 3, "panel pipeline depth");
        // Keep both K fragments in registers. Once every warp has loaded
        // the second fragment the stage is free, even while its MMAs run.
        // Load the following first fragment before finishing those MMAs.
        auto ready = [&]() {
            asm volatile("cp.async.wait_group %0;" :: "n"(Depth - 2) : "memory");
            __syncthreads();
        };
        unsigned a[2][4][4], b[2][4][4];
        auto load = [&](int k, int kk) {
            const unsigned ofs = base + (k % Depth) * stage;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                hcm_ldm4(a[kk][i], ofs + hcm_swz(pr * 64 + i * 16 + ar, kk * 2 + ac));
                hcm_ldm4(b[kk][i], ofs + 8192 + hcm_swz(pc * 64 + i * 16 + bn, kk * 2 + bc));
            }
        };
        auto mul = [&](int kk) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    hcm_mma(acc[i][j], a[kk][i], b[kk][j/2][2*(j%2)], b[kk][j/2][2*(j%2)+1]);
            }
        };
        ready();
        load(0, 0);
        // A third shared stage leaves another full tile in flight. Unroll
        // one turn of that ring so its shared offsets stay constant.
        constexpr int rounds = Depth == 3 ? 3 : 1;
        #pragma unroll rounds
        for (int k = 0; k < K / 32 - 1; ++k) {
            if constexpr (Depth == 2) copy(k + 1);
            load(k, 1);
            if constexpr (Depth == 3) copy(k + 2);
            mul(0);
            ready();
            load(k + 1, 0);
            mul(1);
        }
        load(K / 32 - 1, 1);
        mul(0);
        mul(1);
    } else {
        #pragma unroll 1
        for (int k = 0; k < K / 32; ++k) {
            asm volatile("cp.async.wait_group %0;" :: "n"(Depth - 2) : "memory");
            __syncthreads();
            copy(k + Depth - 1);
            const unsigned ofs = base + (k % Depth) * stage;
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned a[4][4], b[4][4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) hcm_ldm4(b[j], ofs + 8192 + hcm_swz(pc * 64 + j * 16 + bn, kk * 2 + bc));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    hcm_ldm4(a[i], ofs + hcm_swz(pr * 64 + i * 16 + ar, kk * 2 + ac));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) hcm_mma(acc[i][j], a[i], b[j/2][2*(j%2)], b[j/2][2*(j%2)+1]);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int r = pr * 64 + i * 16 + g + q * 8;
            if (r >= rows) continue;
            #pragma unroll
            for (int j = 0; j < 8; j += GU ? 2 : 1) {
                const float a = acc[i][j][q * 2], b = acc[i][j][q * 2 + 1];
                if constexpr (GU) {
                    const float u = hcg_epi_glu({}, a, acc[i][j + 1][q * 2]);
                    const float v = hcg_epi_glu({}, b, acc[i][j + 1][q * 2 + 1]);
                    const size_t idx = (size_t)(start + r) * (N / 2) + (n0 + pc * 64 + j * 8) / 4 + tig;
                    reinterpret_cast<__half2 *>(y)[idx] = __halves2half2(hcg_h(u), hcg_h(v));
                } else {
                    const size_t idx = (size_t)(start + r) * (width / 2) + (n0 - first + pc * 64 + j * 8) / 2 + tig;
                    reinterpret_cast<float2 *>(y)[idx] = make_float2(a, b);
                }
            }
        }
    }
#endif
}

/* Select the kernel and dynamic allocation together. Each shared stage
 * holds the same fragments regardless of the number of resident blocks. */
template<bool GU>
static auto q38_panel_kernel(size_t smem, bool deep = false) {
    if constexpr (GU) {
        if (deep && smem == Q38_GU_WIDE_BYTES) return q38_panel_product_k<true, 3, true, 256>;
        if (smem == 2 * Q38_PANEL_STAGE) return q38_panel_product_k<true, 2>;
    }
    if (deep && smem == 3 * Q38_PANEL_STAGE) return q38_panel_product_k<GU, 3, true>;
    return smem == 3 * Q38_PANEL_STAGE ? q38_panel_product_k<GU, 3> : q38_panel_product_k<GU, 4>;
}

template<bool GU>
static const __half *q38_panel_prepare(DeviceContext *ctx, const CcExpert *tab, MoeSort *m, int off, __half *scratch,
        size_t free_halves, int want, int format, int rw, const bd_u32 *lut, cudaStream_t st, size_t smem, bool deep = false,
        int up_fmt = 0) {
    constexpr int elements = (GU ? 2 : 1) * Q38_PANEL_I * Q38_PANEL_D;
    static_assert(Q38_PANEL_PREFIX * sizeof(__half) == 512 * sizeof(int));
    static_assert(elements % (16 * 256) == 0);
    // Validate before the rank kernel reuses the sort cursor. A rejected
    // format must leave every expert visible to the ordinary HCM kernel.
    const int capacity = q38_cuda_panel_capacity(GU, free_halves, want);
    if ((up_fmt && !(GU && format == 22 && up_fmt == 116)) ||
        !capacity || !scratch || ((uintptr_t)scratch & 15u) || !q38_cuda_panel_type(GU, format) ||
        (q38_cuda_grid(format) && !lut) ||
        !q38_cuda_tight_row(bd_file_row_bytes(100 + format, GU ? Q38_PANEL_D : Q38_PANEL_I), rw)) return nullptr;
    if (!q38_smem_ok(ctx, (const void *)q38_panel_kernel<GU>(smem, deep), smem)) return nullptr;
    int *keys = reinterpret_cast<int *>(scratch);
    __half *packed = scratch + Q38_PANEL_PREFIX;
    coli_launch(q38_panel_rank_k, 1, 512, 0, st, tab, *m, off, keys, capacity);
    const dim3 grid(elements / (16 * 256), capacity);
#define Q38_UNPACK(T) case T: coli_launch(q38_panel_unpack_k<T, GU>, grid, 256, 0, st, tab, off, keys, packed, rw, lut); break;
    if constexpr (GU) {
        if (up_fmt) {
            coli_launch(q38_panel_unpack_k<22, true, 16>, grid, 256, 0, st, tab, off, keys, packed, rw, lut);
        } else {
            switch (format) { Q38_HCM_GU_TYPES(Q38_UNPACK) }
        }
    } else {
        switch (format) { Q38_HCM_DOWN_TYPES(Q38_UNPACK) }
    }
#undef Q38_UNPACK
    m->mark = m->cur;
    return packed;
}
#endif
#endif

/* Qwen3.8 gate/up for sparse IQ expert groups. Keep the original sort
 * and choose a tile by the rows still live in this expert. Read twice
 * as much K to share more of each quantization block across a warp. */
#ifndef COLI_Q38_IQ_CUH
#define COLI_Q38_IQ_CUH
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && HCM_BODY

/* In IQ2_S and IQ3_XXS the blocks start on halfword boundaries.
 * Read the fields needed by this lane without realigning 32-bit words. */
template<int T>
__device__ __forceinline__ void q38_iq_load(HcmRaw &v, const bd_u32 *w, unsigned k) {
    if constexpr (T == 22 || T == 18) {
        const unsigned group = (k >> 5) & 7, part = k >> 4 & 1;
        const auto *p = reinterpret_cast<const unsigned short *>(w) + (k >> 8) * (BD_BYTES[T] / 2);
        v.r[0] = __ldg(p);
        if constexpr (T == 22) {
            v.r[1] = __ldg(p + 1 + 2 * group + part);
            v.r[2] = __ldg(p + 17 + 2 * group + part);
            v.r[3] = __ldg(reinterpret_cast<const unsigned char *>(p + 33) + group);
            v.r[4] = __ldg(reinterpret_cast<const unsigned char *>(p + 37) + group);
        } else {
            v.r[1] = __ldg(p + 1 + 4 * group + 2 * part);
            v.r[2] = __ldg(p + 2 + 4 * group + 2 * part);
            v.r[3] = __ldg(p + 33 + 2 * group);
            v.r[4] = __ldg(p + 34 + 2 * group);
        }
    } else {
        hcm_fetch<T>(v, w, k);
    }
}

template<int T>
__device__ __forceinline__ void q38_iq_expand(const HcmRaw &v, unsigned k, bd_u32 *out, const bd_u32 *tab) {
    if constexpr (T == 22 || T == 18) {
        const unsigned part = k >> 4 & 1;
        const unsigned sc = T == 22 ? (v.r[4] >> (4 * part)) & 15 : v.r[4] >> 12;
        const float d = bd_h2f(v.r[0]) * (0.5f + (float)sc) * (T == 22 ? 0.25f : 0.5f);
        const __half2 off = __float2half2_rn(1152.f), s = __float2half2_rn(d), z = __float2half2_rn(0.f);
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            bd_u32 a, b, signs;
            if constexpr (T == 22) {
                const unsigned idx = ((v.r[1] >> (8 * l)) & 255) | (((v.r[3] >> (4 * part + 2 * l)) & 3) << 8);
                const uint2 h = reinterpret_cast<const uint2 *>(tab)[idx];
                a = h.x; b = h.y; signs = v.r[2] >> (8 * l);
            } else {
                const unsigned idx = ((v.r[3] | (v.r[4] << 16)) >> (14 * part + 7 * l)) & 127;
                a = tab[v.r[1 + l] & 255]; b = tab[v.r[1 + l] >> 8]; signs = tab[256 + idx];
            }
            bd_codes_h(bdi_neg(a, signs) ^ 0x80808080u, off, s, z, out + 4 * l);
            bd_codes_h(bdi_neg(b, signs >> 4) ^ 0x80808080u, off, s, z, out + 4 * l + 2);
        }
    } else {
        hcm_dec<T>(v, k, out, nullptr, tab);
    }
}

/* The eight 16-byte chunks of a row span all shared-memory banks.
 * XOR the row into the chunk so ldmatrix can read eight rows too. */
__device__ __forceinline__ unsigned q38_iq_offset(unsigned r, unsigned c) {
    return r * 128 + (c ^ (r & 7)) * 16;
}

/* Eight warps form a 2 by 4 array. A warp produces 8 pairs for 16,
 * 32 or 48 rows. The m16n8k16 instructions consume K in ascending
 * order, exactly as in hcm_body. The 96-row case uses the full
 * 40 KiB of a 128-row tile before the lookup table. */
template<int T, int M, bool Packed = false>
__device__ __forceinline__ void q38_iq_gu(const HcmArgs &a) {
    constexpr int K = 2560, steps = K / 64, fragments = M / 32, XB = M * 128, WB = 64 * 128;
    static_assert(M == 32 || M == 64 || (Packed && M == 96));
    static_assert(2 * (XB + WB) <= HcmTile<Packed ? 128 : 64, 128>::SMEM);
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    const unsigned xs = (unsigned)__cvta_generic_to_shared(hcm_sm), ws = xs + 2 * XB;
    auto *tab = reinterpret_cast<bd_u32 *>(hcm_sm + 2 * (XB + WB));
    constexpr int GN = bd_grid_words(T), KN = bd_ks_words(T);
    const int t = threadIdx.x, row = t / 4, col = t % 4, lane = t & 31;
    const int wr = t / 128, wc = t / 32 % 4;
    #pragma unroll
    for (int i = t; i < GN; i += 256) tab[i] = __ldg(a.tab + bd_grid_base(T) + i);
    if (t < KN) tab[GN + t] = __ldg(a.tab + BDT_KSIGNS + t);
    const int rr = a.n0 / 2 + row / 16 * 8 + (row & 7);
    const bd_u32 *src = ((row & 8) ? a.wu : a.w) + (size_t)rr * a.rw;
    const __half *xp[fragments];
    bool live[fragments];
    #pragma unroll
    for (int j = 0; j < fragments; ++j) {
        const int r = t / 8 + j * 32;
        live[j] = r < a.M;
        xp[j] = a.xh + (size_t)(live[j] ? a.xrows[r] : 0) * K + (t & 7) * 8;
    }
    auto inputs = [&](int k) {
        if (k < steps) {
            #pragma unroll
            for (int j = 0; j < fragments; ++j)
                hcm_cp16(xs + (k & 1) * XB + q38_iq_offset(t / 8 + j * 32, t & 7), xp[j] + k * 64, live[j]);
        }
        asm volatile("cp.async.commit_group;");
    };
    HcmRaw raw = {};
    auto fetch = [&](int k) {
        if (k < steps) q38_iq_load<T>(raw, src, k * 64 + col * 16);
    };
    auto expand = [&](int k) {
        bd_u32 b[8];
        q38_iq_expand<T>(raw, k * 64 + col * 16, b, tab);
        unsigned char *p = hcm_sm + 2 * XB + (k & 1) * WB;
        *reinterpret_cast<uint4 *>(p + q38_iq_offset(row, col * 2)) = make_uint4(b[0], b[1], b[2], b[3]);
        *reinterpret_cast<uint4 *>(p + q38_iq_offset(row, col * 2 + 1)) = make_uint4(b[4], b[5], b[6], b[7]);
    };
    fetch(0);
    inputs(0);
    float acc[fragments][2][4] = {};
    __syncthreads();
    expand(0);
    fetch(1);
    #pragma unroll 1
    for (int k = 0; k < steps; ++k) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        inputs(k + 1);
        const unsigned p = xs + (k & 1) * XB, q = ws + (k & 1) * WB;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            bd_u32 b[4];
            hcm_ldm4(b, q + q38_iq_offset(wc * 16 + (lane & 7) + lane / 16 * 8, l * 2 + lane / 8 % 2));
            #pragma unroll
            for (int j = 0; j < fragments; ++j) {
                bd_u32 h[4];
                hcm_ldm4(h, p + q38_iq_offset((wr * fragments + j) * 16 + (lane & 15), l * 2 + lane / 16));
                hcm_mma(acc[j][0], h, b[0], b[1]);
                hcm_mma(acc[j][1], h, b[2], b[3]);
            }
            if (l == 1) {
                expand(k + 1);
                fetch(k + 2);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < fragments; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = (wr * fragments + i) * 16 + lane / 4 + j * 8;
            if (r >= a.M) continue;
            const size_t idx = (size_t)a.yrows[r] * a.ldy + a.n0 / 2 + wc * 8 + (lane & 3) * 2;
            const float u = hcg_epi_glu(a.ep, acc[i][0][j * 2], acc[i][1][j * 2]);
            const float v = hcg_epi_glu(a.ep, acc[i][0][j * 2 + 1], acc[i][1][j * 2 + 1]);
            if constexpr (Packed)
                *reinterpret_cast<__half2 *>(a.xh_out + idx) = __halves2half2(hcg_h(u), hcg_h(v));
            else
                *reinterpret_cast<float2 *>(a.y + idx) = make_float2(u, v);
        }
    }
}
#endif
#endif
