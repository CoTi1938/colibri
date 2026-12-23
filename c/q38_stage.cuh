/* Each valid lane of the first warp plans one route. There is only one
 * allocation per distinct host expert, in route order. A retained hit
 * pins its bank before any miss can reuse the storage.
 * All blocks observe immutable input tags and the preceding layer's end.
 * Block zero publishes the next state, in separate buffers. */
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* The predictor has one warp per expert. A demand fill may have put
 * the expert in any bank, even if its original bank is now occupied.
 * Check every tag before the copy kernel chooses a destination. */
static __device__ __forceinline__ bool q38_stage_contains(const CcVerifyTag *tags, int banks,
        unsigned binding, int eid, const void *src, unsigned span) {
    const int lane = threadIdx.x & 31;
    const auto tag = lane < banks ? tags[lane] : CcVerifyTag{};
    return __any_sync(0xffffffffu, lane < banks && tag.binding == binding &&
                      tag.eid == eid && tag.src_addr == (uintptr_t)src && tag.span == span);
}
static __device__ __forceinline__ unsigned q38_stage_group(int e) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return __match_any_sync(0xffffffffu, e);
#else
    /* An older PTX image can still be JIT-compiled on an Ampere device. */
    unsigned group = 0;
    for (unsigned i = 0; i < 32; ++i)
        if (__shfl_sync(0xffffffffu, e, i) == e) group |= 1u << i;
    return group;
#endif
}
__global__ static void __launch_bounds__(256) q38_stage_warp_k(
    const CcExpert *__restrict__ tab, const int *__restrict__ ids, CcMoe p, char *__restrict__ stg,
    size_t total, size_t cut, size_t stride, const CcStageEnd *__restrict__ prev, CcStageEnd *__restrict__ next,
    CcStageLayer *__restrict__ log, uint32_t *__restrict__ offsets,
    const CcVerifyTag *__restrict__ in, CcVerifyTag *__restrict__ out, const uint64_t *__restrict__ vbase,
    int banks, uint64_t epoch, uint32_t binding, uint32_t ord, size_t gu,
    const CcS1Step *__restrict__ step, CcVerifyTag *__restrict__ tags, int layers, int layer, int mode) {
    COLI_PDL_WAIT();
    constexpr unsigned full = 0xffffffffu;
    __shared__ const char *src[32];
    __shared__ unsigned long long dst[32];
    __shared__ int copies;
    const unsigned lane = threadIdx.x;
    const int n = 10 * p.S;
    if (lane < 32) {
        if (step) {
            epoch = step->ret_epoch;
            binding = step->ret_binding;
            if (banks) {
                unsigned v = step->ret_vpar & 1u;
                in = tags + ((size_t)v * layers + layer) * banks;
                out = tags + ((size_t)(v ^ 1u) * layers + layer) * banks;
            }
        }
        const int e = lane < (unsigned)n ? ids[p.i_off + (lane / 10) * p.i_row + lane % 10] : -1;
        // Match the ten routes and the retained experts in one warp.
        // Lanes 16..31 hold the bank tags. Each hit pins its bank.
        // Among the others, give the oldest bank to the first miss.
        const bool associative = n == 10 && banks > 0 &&
                                 (banks == 10 || (step && (step->flags & Q38_STEP_ASSOCIATIVE)));
        const bool slot = associative && lane >= 16 && lane - 16 < (unsigned)banks;
        int bank = 0;
        CcVerifyTag tag = {};
        if (associative) {
            if (slot) tag = in[lane - 16];
        } else if (banks) {
            bank = q38_cuda_bank(e, banks);
            tag = in[bank];
        }
        const uint64_t vb = banks ? *vbase : 0;
        const char *g = nullptr;
        if ((unsigned)e < (unsigned)p.E) {
            const CcExpert x = tab[p.t_off + e];
            const char *a = (const char *)x.g;
            if (x.host && a && (const char *)x.u == a + gu && (const char *)x.d == a + 2 * gu) g = a;
        }
        const unsigned lower = (1u << lane) - 1;
        const int probe = slot && tag.binding == binding && tag.span == (uint32_t)stride ? tag.eid : e;
        const unsigned peers = q38_stage_group(probe);
        const unsigned same = associative ? peers & ((1u << 10) - 1) : peers;
        const bool first = g && !(same & lower);
        bool hit, fill;
        unsigned hits, miss;
        if (associative) {
            // Validate the source too. A recycled ID may have moved.
            const int leader = same ? __ffs(same) - 1 : 0;
            const auto source = __shfl_sync(full, (unsigned long long)g, leader);
            const unsigned pinned = __ballot_sync(full, slot && same && probe >= 0 && source && tag.src_addr == source);
            const unsigned found = peers & pinned;
            hit = first && found;
            hits = __ballot_sync(full, hit);
            miss = __ballot_sync(full, first && !hit);
            const unsigned free_slots = __ballot_sync(full, slot) & ~pinned;
            // Invalid tags sort before every live entry. Pad word zero
            // records the last use, with the bank index breaking ties.
            const unsigned age = probe >= 0 ? (unsigned)epoch - tag.pad[0] : ~0u;
            int older = 0;
            for (int j = 16; j < 16 + banks; ++j) {
                const unsigned other = __shfl_sync(full, age, j);
                older += (free_slots & (1u << j)) && (other > age || (other == age && (unsigned)j < lane));
            }
            const int rank = slot ? older : __popc(miss & lower);
            const unsigned pair = q38_stage_group(rank) & free_slots;
            fill = first && !found && pair;
            const unsigned chosen = found ? found : pair;
            bank = chosen ? __ffs(chosen) - 17 : 0;
        } else {
            hit = first && banks && tag.binding == binding && tag.eid == e &&
                  tag.src_addr == (uint64_t)g && tag.span == (uint32_t)stride;
            hits = __ballot_sync(full, hit);
            miss = __ballot_sync(full, first && !hit);
            const unsigned group = q38_stage_group(bank);
            fill = first && banks && !(group & hits) && !(group & miss & lower);
        }
        const unsigned fills = __ballot_sync(full, fill);
        const unsigned bump = miss & ~fills;
        const unsigned all = hits | miss;
        const bool carry = ord > 1 && prev->epoch == epoch && prev->binding == binding;
        uint64_t used = carry ? prev->used : 0;
        uint32_t serial = carry ? prev->serial : 0;
        uint32_t spill = carry ? prev->spilled : 0;
        const size_t need = (size_t)__popc(bump) * stride;
        const uint64_t base = need && (spill || used + need > total) ? cut : used;
        used = base + need;
        const bool tail = need && used > cut;
        if (tail) { spill = 1; ++serial; }
        const unsigned long long pos = hit || fill ? vb + (size_t)bank * stride :
                                             base + (size_t)__popc(bump & lower) * stride;
        const unsigned long long at = __shfl_sync(full, pos, same ? __ffs(same) - 1 : 0);
        if (first && !hit) {
            const int j = __popc(miss & lower);
            src[j] = g;
            dst[j] = at;
        }
        if (!lane) copies = __popc(miss);
        if (!blockIdx.x) {
            if (lane < (unsigned)n) ((int *)stg)[lane] = g ? (int)(at >> 8) : -1;
            if (lane < (unsigned)banks) out[lane] = in[lane];
            __syncwarp();
            if (fill || (associative && hit)) {
                tag.src_addr = (uint64_t)g;
                tag.eid = e;
                tag.span = (uint32_t)stride;
                tag.binding = binding;
                if (associative) tag.pad[0] = (uint32_t)epoch;
                out[bank] = tag;
            }
            if (!lane) {
                ((uint64_t *)stg)[CC_MOE_STAGE_MAP / 8 - 1] = miss;
                next->epoch = epoch; next->used = used; next->binding = binding;
                next->serial = serial; next->spilled = spill; next->reserved = ord;
            }
            if (log) {
                const int m = __popc(all);
                if (!lane) {
                    log->epoch = epoch; log->base = base; log->binding = binding;
                    log->serial = serial; log->in_tail = tail; log->n = m;
                }
                if (first) {
                    const int j = __popc(all & lower);
                    log->eid[j] = p.t_off + e;
                    if (offsets) offsets[j] = (uint32_t)(at >> 8);
                }
                if (lane >= (unsigned)m) {
                    log->eid[lane] = -1;
                    if (offsets) offsets[lane] = 0;
                }
                log->eid[lane + 32] = -1;
                if (offsets) offsets[lane + 32] = 0;
            }
        }
    }
    __syncthreads();
    const int count = copies;
    if (!count) return;
    const int blocks = mode == 3 && count <= 3 ? 8 : (int)gridDim.x;
    if ((int)blockIdx.x >= blocks) return;
    const bool pace = mode == 1 || (mode == 3 && count <= 3);
    const unsigned step_words = blocks * 256u, words = (unsigned)(2 * gu / 16);
    for (int j = 0; j < count; ++j) {
        const uint4 *a = (const uint4 *)src[j];
        uint4 *b = (uint4 *)(stg + CC_MOE_STAGE_MAP + dst[j]);
        unsigned iter = 0;
        for (unsigned v = 256 * blockIdx.x + lane; v < words; v += 4 * step_words, ++iter) {
            uint4 r0 = a[v], r1, r2, r3;
            if (v + step_words < words) r1 = a[v + step_words];
            if (v + 2 * step_words < words) r2 = a[v + 2 * step_words];
            if (v + 3 * step_words < words) r3 = a[v + 3 * step_words];
            b[v] = r0;
            if (v + step_words < words) b[v + step_words] = r1;
            if (v + 2 * step_words < words) b[v + 2 * step_words] = r2;
            if (v + 3 * step_words < words) b[v + 3 * step_words] = r3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (pace && ((iter & 3u) == 3u)) __nanosleep(64);
#else
            (void)pace;
#endif
        }
    }
}
#endif
