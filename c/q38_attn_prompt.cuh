/* q38_attn_prompt.cuh -- Prompt attention over QSA's selected positions.
 *
 * Included by cuda_chain.cu. A block handles one query row and one K/V
 * head. Its four warps gather 16 keys apiece, then merge the partial
 * softmax results. The launchers check the head geometry and shared
 * memory limit before taking over from the ordinary attention path. */

template<int HD, typename KT = float>
__global__ static void __launch_bounds__(128, 2) cc_attn_f2_sel_k(
        const float *__restrict__ q, const KT *__restrict__ kc, const KT *__restrict__ vc,
        float *__restrict__ o, const float *__restrict__ gt, const int *__restrict__ sel, CcAttn p, int GQ) {
    COLI_PDL_WAIT();
#if CC_F2_BODY && __CUDA_ARCH__ >= 800
    constexpr int LD = HD + 8, NDT = HD / 8, KS = HD / 16;
    extern __shared__ __align__(16) unsigned char sm_raw[];
    __half *sQ = reinterpret_cast<__half *>(sm_raw);
    __half *sK = sQ + 16 * LD;
    __half *sV = sK + 64 * LD;
    __shared__ int skey[64];
    __shared__ float sm_m[4][16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int tk = (int)blockIdx.x, g = (int)blockIdx.y, qp = p.pos_base + tk, nt = p.pos_base + p.S;
    if (tk >= p.S) return;
    for (int e = tid; e < 16 * (HD / 4); e += 128) {
        const int r = e / (HD / 4), d = (e - r * (HD / 4)) * 4;
        float4 v = r < GQ ? *reinterpret_cast<const float4 *>(q + p.q_off + (size_t)tk * p.q_row + (size_t)(g * GQ + r) * p.q_seg + d)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        cc_f2_put(sQ + r * LD + d, v, p.scale);
    }
    const int *srow = sel + p.sel_off + (size_t)tk * p.sel_row;
    const int n_sel = srow[0], n_eff = n_sel < 0 ? (qp + 1) : n_sel;
    __syncthreads();
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8, ac = (lane >> 4) * 8;
    const int br = (lane & 7) + ((lane >> 4) << 3), bc = ((lane >> 3) & 1) * 8;
    const int vr = (lane & 7) + (((lane >> 3) & 1) << 3), vcol = (lane >> 4) << 3;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float oa[NDT][4];
    #pragma unroll
    for (int dt = 0; dt < NDT; dt++) oa[dt][0] = oa[dt][1] = oa[dt][2] = oa[dt][3] = 0.f;
    for (int base = 0; base < n_eff; base += 64) {
        if (tid < 64) {
            const int idx = base + tid;
            int pos = idx < n_eff ? (n_sel < 0 ? idx : srow[1 + idx]) : -1;
            if (pos > qp || pos >= nt) pos = -1;
            skey[tid] = pos;
        }
        __syncthreads();
        for (int e = tid; e < 64 * (HD / 4); e += 128) {
            const int kl = e / (HD / 4), d = (e - kl * (HD / 4)) * 4, key = skey[kl];
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
            if (key >= 0) {
                const size_t at = (size_t)(g * p.cap + key) * HD + d;
                kv = cc_kv4(kc, p.k_off + at);
                vv = cc_kv4(vc, p.v_off + at);
            }
            cc_f2_put(sK + kl * LD + d, kv, 1.f);
            cc_f2_put(sV + kl * LD + d, vv, 1.f);
        }
        __syncthreads();
        float x0 = -1e30f, x1 = -1e30f;
        float sc[2][4];
        const bool active = (base + warp * 16 < n_eff);
        if (active) {
            sc[0][0] = sc[0][1] = sc[0][2] = sc[0][3] = 0.f;
            sc[1][0] = sc[1][1] = sc[1][2] = sc[1][3] = 0.f;
            #pragma unroll
            for (int ks = 0; ks < KS; ks++) {
                uint32_t a[4], b[4];
                cc_f2_ldm(a, sQ + ar * LD + ks * 16 + ac);
                cc_f2_ldm(b, sK + (warp * 16 + br) * LD + ks * 16 + bc);
                cc_f2_mma(sc[0], a, b[0], b[1]);
                cc_f2_mma(sc[1], a, b[2], b[3]);
            }
            #pragma unroll
            for (int j = 0; j < 2; j++)
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    const int kl = j * 8 + tig * 2 + u;
                    if (skey[warp * 16 + kl] < 0) { sc[j][u] = -1e30f; sc[j][2 + u] = -1e30f; }
                    x0 = fmaxf(x0, sc[j][u]); x1 = fmaxf(x1, sc[j][2 + u]);
                }
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)); x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
        }
        /* Synchronize running max across all 4 warps on every 64-key tile so all warps quantize
         * FP16 P weights against the exact same running global max as sequential cc_attn_f2. */
        if (tig == 0) { sm_m[warp][gid] = x0; sm_m[warp][gid + 8] = x1; }
        __syncthreads();
        const float gx0 = fmaxf(fmaxf(sm_m[0][gid], sm_m[1][gid]), fmaxf(sm_m[2][gid], sm_m[3][gid]));
        const float gx1 = fmaxf(fmaxf(sm_m[0][gid + 8], sm_m[1][gid + 8]), fmaxf(sm_m[2][gid + 8], sm_m[3][gid + 8]));
        const float n0 = fmaxf(m0, gx0), n1 = fmaxf(m1, gx1);
        const float c0 = (n0 > -1e29f && m0 > -1e29f) ? __expf(m0 - n0) : 0.f;
        const float c1 = (n1 > -1e29f && m1 > -1e29f) ? __expf(m1 - n1) : 0.f;
        m0 = n0; m1 = n1; l0 *= c0; l1 *= c1;
        #pragma unroll
        for (int dt = 0; dt < NDT; dt++) { oa[dt][0] *= c0; oa[dt][1] *= c0; oa[dt][2] *= c1; oa[dt][3] *= c1; }
        if (active) {
            uint32_t pa[4];
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                const float p0 = sc[j][0] > -1e29f ? __expf(sc[j][0] - m0) : 0.f;
                const float p1 = sc[j][1] > -1e29f ? __expf(sc[j][1] - m0) : 0.f;
                const float p2 = sc[j][2] > -1e29f ? __expf(sc[j][2] - m1) : 0.f;
                const float p3 = sc[j][3] > -1e29f ? __expf(sc[j][3] - m1) : 0.f;
                l0 += p0 + p1; l1 += p2 + p3;
                pa[j * 2]     = cc_f2_pack(p0, p1);
                pa[j * 2 + 1] = cc_f2_pack(p2, p3);
            }
            #pragma unroll
            for (int dt = 0; dt < NDT; dt += 2) {
                uint32_t b[4];
                cc_f2_ldmt(b, sV + (warp * 16 + vr) * LD + dt * 8 + vcol);
                cc_f2_mma(oa[dt], pa, b[0], b[1]);
                cc_f2_mma(oa[dt + 1], pa, b[2], b[3]);
            }
        }
        __syncthreads();
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float *sm_o = reinterpret_cast<float *>(sK);          /* 4 * 16 * 256 floats = 65536 B (inside sK+sV 67584 B) */
    if (tig == 0) { sm_m[warp][gid] = l0; sm_m[warp][gid + 8] = l1; }
    #pragma unroll
    for (int dt = 0; dt < NDT; dt++) {
        const int d = dt * 8 + tig * 2;
        sm_o[(warp * 16 + gid) * HD + d]         = oa[dt][0];
        sm_o[(warp * 16 + gid) * HD + d + 1]     = oa[dt][1];
        sm_o[(warp * 16 + gid + 8) * HD + d]     = oa[dt][2];
        sm_o[(warp * 16 + gid + 8) * HD + d + 1] = oa[dt][3];
    }
    __syncthreads();
    for (int r = 0; r < GQ; r++) {
        const float ltot = sm_m[0][r] + sm_m[1][r] + sm_m[2][r] + sm_m[3][r];
        const float inv = ltot > 0.f ? 1.f / ltot : 0.f;
        const int h = g * GQ + r;
        float *orow = o + p.o_off + (size_t)tk * p.o_row + (size_t)h * HD;
        const float *grow = gt + p.g_off + (size_t)tk * p.g_row + (size_t)h * p.g_seg;
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            const int d = tid + k * 128;
            float v = (sm_o[(0 * 16 + r) * HD + d] + sm_o[(1 * 16 + r) * HD + d] +
                       sm_o[(2 * 16 + r) * HD + d] + sm_o[(3 * 16 + r) * HD + d]) * inv;
            if (p.has_gate) v *= 1.f / (1.f + __expf(-grow[d]));
            orow[d] = v;
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)o; (void)gt; (void)sel; (void)p; (void)GQ;
#endif
}
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
template<typename KT>
static int cc_attn_f2_sel_go(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, const int *sp, const CcAttn *p, int G) {
    if (c->major < 8 || p->hd != 256 || G < 1 || G > 16) return 0;
    if (((p->q_off | p->q_row | p->q_seg | p->k_off | p->v_off) & 3) != 0) return 0;
    constexpr size_t sm = (size_t)(16 + 64 + 64) * (256 + 8) * 2;
    static unsigned set = 0;
    if (c->device < 32 && !(set & (1u << c->device))) {
        if (cudaFuncSetAttribute(cc_attn_f2_sel_k<256, KT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) != cudaSuccess) {
            (void)cudaGetLastError(); return 0;
        }
        cudaFuncSetAttribute(cc_attn_f2_sel_k<256, KT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaGetLastError();
        set |= 1u << c->device;
    }
    coli_launch(cc_attn_f2_sel_k<256, KT>, dim3((unsigned)p->S, (unsigned)p->KVH), 128, sm, c->stream,
                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p, G);
    return 1;
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cc_sel_cp_async16_cg(void *smem_dst, const void *gmem_src, int src_bytes) {
    uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sm), "l"(gmem_src), "r"(src_bytes));
}
__device__ __forceinline__ void cc_sel_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template<int N>
__device__ __forceinline__ void cc_sel_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
#endif
__device__ __forceinline__ int cc_sel_swiz_c(int row, int chunk) { return chunk ^ (row & 7); }
/* Split-D 16-key pipelined sparse QSA gather attention on FP16 Tensor Cores (sm_80+, HD=256, GQ<=16, FP16 KV):
 * Static SMEM = 36992 B -> 4 CTAs/SM on A100 (vs 1-2 CTAs/SM for 64-key cc_attn_f2_sel_k).
 * Each of 4 warps holds 16x64 Q in persistent registers (qa[4][4]) and accumulates 16x64 output
 * directly in oa[8][4] (zero SMEM output reduction); K/V double-buffered with cp.async.cg 16B zfill + XOR swizzle. */
__global__ static void __launch_bounds__(128, 4) cc_attn_f2_sel_pipe_k(
        const float *__restrict__ q, const __half *__restrict__ kc, const __half *__restrict__ vc,
        float *__restrict__ o, const float *__restrict__ gt, const int *__restrict__ sel, CcAttn p, int GQ) {
    COLI_PDL_WAIT();
#if CC_F2_BODY && __CUDA_ARCH__ >= 800
    constexpr int HD = 256;
    __shared__ __align__(16) __half sK[2][16 * HD];
    __shared__ __align__(16) __half sV[2][16 * HD];
    __shared__ float2 sm_sc[4][4][32];
    __shared__ int skey[2][16];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int tk = (int)blockIdx.x, g = (int)blockIdx.y, qp = p.pos_base + tk, nt = p.pos_base + p.S;
    if (tk >= p.S) return;

    const int *srow = sel + p.sel_off + (size_t)tk * p.sel_row;
    const int n_sel = srow[0], n_eff = n_sel < 0 ? (qp + 1) : n_sel;

    for (int e = tid; e < 16 * 32; e += 128) {
        const int r = e >> 5, ch = e & 31, sc_ch = cc_sel_swiz_c(r, ch), d = ch << 3;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
        if (r < GQ) {
            const float *qr = q + p.q_off + (size_t)tk * p.q_row + (size_t)(g * GQ + r) * p.q_seg + d;
            v0 = *reinterpret_cast<const float4 *>(qr);
            v1 = *reinterpret_cast<const float4 *>(qr + 4);
        }
        cc_f2_put(&sK[0][r * HD + (sc_ch << 3)], v0, p.scale);
        cc_f2_put(&sK[0][r * HD + (sc_ch << 3) + 4], v1, p.scale);
    }
    __syncthreads();

    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8, ac_bit = (lane >> 4);
    uint32_t qa[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {
        const int ch = (warp * 4 + ks) * 2 + ac_bit;
        cc_f2_ldm(qa[ks], &sK[0][ar * HD + (cc_sel_swiz_c(ar, ch) << 3)]);
    }
    __syncthreads();

    const int br = (lane & 7) + ((lane >> 4) << 3), bc_bit = (lane >> 3) & 1;
    const int vr = (lane & 7) + (((lane >> 3) & 1) << 3), vcol_bit = (lane >> 4);

    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float oa[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; dt++) oa[dt][0] = oa[dt][1] = oa[dt][2] = oa[dt][3] = 0.f;

    if (n_eff > 0) {
        if (tid < 16) {
            int pos = tid < n_eff ? (n_sel < 0 ? tid : srow[1 + tid]) : -1;
            if (pos < 0 || pos > qp || pos >= nt || pos >= p.cap) pos = -1;
            skey[0][tid] = pos;
        }
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 4; it++) {
            const int e = it * 128 + tid;
            const int kl = e >> 5, ch = e & 31, sc_ch = cc_sel_swiz_c(kl, ch), d = ch << 3;
            const int key = skey[0][kl];
            const size_t at = (size_t)(g * p.cap + (key >= 0 ? key : 0)) * HD + d;
            const int sb = key >= 0 ? 16 : 0;
            cc_sel_cp_async16_cg(&sK[0][kl * HD + (sc_ch << 3)], kc + p.k_off + at, sb);
            cc_sel_cp_async16_cg(&sV[0][kl * HD + (sc_ch << 3)], vc + p.v_off + at, sb);
        }
        cc_sel_cp_async_commit();
    }

    int st = 0;
    for (int base = 0; base < n_eff; base += 16) {
        const int nxt = st ^ 1;
        const bool has_next = (base + 16 < n_eff);
        if (has_next) {
            if (tid < 16) {
                const int idx = base + 16 + tid;
                int pos = idx < n_eff ? (n_sel < 0 ? idx : srow[1 + idx]) : -1;
                if (pos < 0 || pos > qp || pos >= nt || pos >= p.cap) pos = -1;
                skey[nxt][tid] = pos;
            }
            __syncthreads();
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                const int e = it * 128 + tid;
                const int kl = e >> 5, ch = e & 31, sc_ch = cc_sel_swiz_c(kl, ch), d = ch << 3;
                const int key = skey[nxt][kl];
                const size_t at = (size_t)(g * p.cap + (key >= 0 ? key : 0)) * HD + d;
                const int sb = key >= 0 ? 16 : 0;
                cc_sel_cp_async16_cg(&sK[nxt][kl * HD + (sc_ch << 3)], kc + p.k_off + at, sb);
                cc_sel_cp_async16_cg(&sV[nxt][kl * HD + (sc_ch << 3)], vc + p.v_off + at, sb);
            }
            cc_sel_cp_async_commit();
            cc_sel_cp_async_wait<1>();
        } else {
            cc_sel_cp_async_wait<0>();
        }
        __syncthreads();

        float sc0[4] = {0.f, 0.f, 0.f, 0.f};
        float sc1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            const int ch = (warp * 4 + ks) * 2 + bc_bit;
            uint32_t b[4];
            cc_f2_ldm(b, &sK[st][br * HD + (cc_sel_swiz_c(br, ch) << 3)]);
            cc_f2_mma(sc0, qa[ks], b[0], b[1]);
            cc_f2_mma(sc1, qa[ks], b[2], b[3]);
        }

        sm_sc[warp][0][lane] = make_float2(sc0[0], sc0[1]);
        sm_sc[warp][1][lane] = make_float2(sc1[0], sc1[1]);
        sm_sc[warp][2][lane] = make_float2(sc0[2], sc0[3]);
        sm_sc[warp][3][lane] = make_float2(sc1[2], sc1[3]);
        __syncthreads();

        const int c0_i = tig * 2;
        float s[2][4];
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            const int col0 = j * 8 + c0_i, col1 = col0 + 1;
            const bool v0 = skey[st][col0] >= 0, v1 = skey[st][col1] >= 0;
            const float2 t0 = sm_sc[0][j][lane], t1 = sm_sc[1][j][lane], t2 = sm_sc[2][j][lane], t3 = sm_sc[3][j][lane];
            const float2 u0 = sm_sc[0][2 + j][lane], u1 = sm_sc[1][2 + j][lane], u2 = sm_sc[2][2 + j][lane], u3 = sm_sc[3][2 + j][lane];
            s[j][0] = v0 ? ((t0.x + t1.x) + (t2.x + t3.x)) : -1e30f;
            s[j][1] = v1 ? ((t0.y + t1.y) + (t2.y + t3.y)) : -1e30f;
            s[j][2] = v0 ? ((u0.x + u1.x) + (u2.x + u3.x)) : -1e30f;
            s[j][3] = v1 ? ((u0.y + u1.y) + (u2.y + u3.y)) : -1e30f;
        }
        float x0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float x1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));

        const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
        const float cf0 = (n0 > -1e29f && m0 > -1e29f) ? __expf(m0 - n0) : 0.f;
        const float cf1 = (n1 > -1e29f && m1 > -1e29f) ? __expf(m1 - n1) : 0.f;
        m0 = n0; m1 = n1; l0 *= cf0; l1 *= cf1;
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            oa[dt][0] *= cf0; oa[dt][1] *= cf0;
            oa[dt][2] *= cf1; oa[dt][3] *= cf1;
        }

        uint32_t pa[4];
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            const float p0 = s[j][0] > -1e29f ? __expf(s[j][0] - m0) : 0.f;
            const float p1 = s[j][1] > -1e29f ? __expf(s[j][1] - m0) : 0.f;
            const float p2 = s[j][2] > -1e29f ? __expf(s[j][2] - m1) : 0.f;
            const float p3 = s[j][3] > -1e29f ? __expf(s[j][3] - m1) : 0.f;
            l0 += p0 + p1; l1 += p2 + p3;
            pa[j * 2]     = cc_f2_pack(p0, p1);
            pa[j * 2 + 1] = cc_f2_pack(p2, p3);
        }

        #pragma unroll
        for (int dt = 0; dt < 8; dt += 2) {
            const int ch = warp * 8 + dt + vcol_bit;
            uint32_t b[4];
            cc_f2_ldmt(b, &sV[st][vr * HD + (cc_sel_swiz_c(vr, ch) << 3)]);
            cc_f2_mma(oa[dt], pa, b[0], b[1]);
            cc_f2_mma(oa[dt + 1], pa, b[2], b[3]);
        }
        if (has_next) __syncthreads();
        st = nxt;
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f;
    const float inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
    const int d_base = warp * 64;

    if (gid < GQ) {
        const int h0 = g * GQ + gid;
        float *orow = o + p.o_off + (size_t)tk * p.o_row + (size_t)h0 * HD + d_base;
        const float *grow = gt + p.g_off + (size_t)tk * p.g_row + (size_t)h0 * p.g_seg + d_base;
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            const int d = dt * 8 + tig * 2;
            float v0 = oa[dt][0] * inv0, v1 = oa[dt][1] * inv0;
            if (p.has_gate) {
                v0 *= 1.f / (1.f + __expf(-grow[d]));
                v1 *= 1.f / (1.f + __expf(-grow[d + 1]));
            }
            orow[d] = v0; orow[d + 1] = v1;
        }
    }
    if (gid + 8 < GQ) {
        const int h1 = g * GQ + gid + 8;
        float *orow = o + p.o_off + (size_t)tk * p.o_row + (size_t)h1 * HD + d_base;
        const float *grow = gt + p.g_off + (size_t)tk * p.g_row + (size_t)h1 * p.g_seg + d_base;
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            const int d = dt * 8 + tig * 2;
            float v0 = oa[dt][2] * inv1, v1 = oa[dt][3] * inv1;
            if (p.has_gate) {
                v0 *= 1.f / (1.f + __expf(-grow[d]));
                v1 *= 1.f / (1.f + __expf(-grow[d + 1]));
            }
            orow[d] = v0; orow[d + 1] = v1;
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)o; (void)gt; (void)sel; (void)p; (void)GQ;
#endif
}
#if CC_F2_BODY && __CUDA_ARCH__ >= 800
template<bool Pair>
__device__ __forceinline__ int cc_sel_key_lane(const int *srow, int idx, int n_sel, int n_eff, int qp, int nt, int cap) {
    if ((!Pair && (threadIdx.x & 31) >= 16) || idx >= n_eff) return -1;
    const int pos = n_sel < 0 ? idx : srow[1 + idx];
    return (pos >= 0 && pos <= qp && pos < nt && pos < cap) ? pos : -1;
}
__device__ __forceinline__ void cc_sel_gather16(__half *sK, __half *sV, const __half *kc, const __half *vc,
                                                int key, int g, int cap) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int kl = it * 4 + warp;
        const int pos = __shfl_sync(0xffffffffu, key, kl);
        const size_t at = ((size_t)g * cap + (pos < 0 ? 0 : pos)) * 256 + lane * 8;
        const int to = kl * 256 + (cc_sel_swiz_c(kl, lane) << 3);
        const int sb = pos < 0 ? 0 : 16;
        cc_sel_cp_async16_cg(sK + to, kc + at, sb);
        cc_sel_cp_async16_cg(sV + to, vc + at, sb);
    }
    cc_sel_cp_async_commit();
}
#endif
/* A warp shares the selected indices with shuffles. The layout of
 * sm_sc lets it read the scores without two lanes hitting the same bank.
 * The output and softmax use the same order as cc_attn_f2_sel_pipe_k.
 * On a smaller SM a 36 KiB tile pair admits only two blocks. Single puts V
 * in registers before the score barrier, then lets the next 16 keys and
 * values reuse the same storage during the softmax (20 KiB per block).
 * The score barrier protects all K/V readers, the next cp.async wait and
 * block barrier protect both the new tile and the old score readers. */
template<bool Single>
__global__ static void __launch_bounds__(128, 4) cc_attn_f2_sel_pipe_bf_k(
        const float *__restrict__ q, const __half *__restrict__ kc, const __half *__restrict__ vc,
        float *__restrict__ o, const float *__restrict__ gt, const int *__restrict__ sel, CcAttn p, int GQ) {
    COLI_PDL_WAIT();
#if CC_F2_BODY && __CUDA_ARCH__ >= 800
    constexpr int HD = 256;
    __shared__ __align__(16) __half sK[Single ? 1 : 2][16 * HD];
    __shared__ __align__(16) __half sV[Single ? 1 : 2][16 * HD];
    __shared__ float sm_sc[4][8][32];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int tk = (int)blockIdx.x, g = (int)blockIdx.y, qp = p.pos_base + tk, nt = p.pos_base + p.S;
    if (tk >= p.S) return;

    const int *srow = sel + p.sel_off + (size_t)tk * p.sel_row;
    const int n_sel = srow[0], n_eff = n_sel < 0 ? (qp + 1) : n_sel;

    for (int e = tid; e < 16 * 32; e += 128) {
        const int r = e >> 5, ch = e & 31, sc_ch = cc_sel_swiz_c(r, ch), d = ch << 3;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
        if (r < GQ) {
            const float *qr = q + p.q_off + (size_t)tk * p.q_row + (size_t)(g * GQ + r) * p.q_seg + d;
            v0 = *reinterpret_cast<const float4 *>(qr);
            v1 = *reinterpret_cast<const float4 *>(qr + 4);
        }
        cc_f2_put(&sK[0][r * HD + (sc_ch << 3)], v0, p.scale);
        cc_f2_put(&sK[0][r * HD + (sc_ch << 3) + 4], v1, p.scale);
    }
    __syncthreads();

    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8, ac_bit = (lane >> 4);
    uint32_t qa[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {
        const int ch = (warp * 4 + ks) * 2 + ac_bit;
        cc_f2_ldm(qa[ks], &sK[0][ar * HD + (cc_sel_swiz_c(ar, ch) << 3)]);
    }
    __syncthreads();

    const int br = (lane & 7) + ((lane >> 4) << 3), bc_bit = (lane >> 3) & 1;
    const int vr = (lane & 7) + (((lane >> 3) & 1) << 3), vcol_bit = (lane >> 4);

    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float oa[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; dt++) oa[dt][0] = oa[dt][1] = oa[dt][2] = oa[dt][3] = 0.f;

    /* Each gather consumes the low 16 lanes. In single-stage mode the other half
     * fetches the next 16 positions in the same transaction. The ballot
     * and gather only inspect lanes 0..15, even on a short final tile. */
    constexpr bool Pair = Single;
    int cur = cc_sel_key_lane<Pair>(srow, lane, n_sel, n_eff, qp, nt, p.cap);
    if (n_eff > 0) cc_sel_gather16(sK[0], sV[0], kc + p.k_off, vc + p.v_off, cur, g, p.cap);

    int st = 0;
    for (int base = 0; base < n_eff; base += 16) {
        const int nxt = Single ? 0 : (st ^ 1);
        const bool has_next = (base + 16 < n_eff);
        const unsigned valid = __ballot_sync(0xffffffffu, cur >= 0);
        if (has_next) {
            if (Pair && !(base & 16)) cur = __shfl_xor_sync(0xffffffffu, cur, 16);
            else cur = cc_sel_key_lane<Pair>(srow, base + 16 + lane, n_sel, n_eff, qp, nt, p.cap);
            if constexpr (!Single)
                cc_sel_gather16(sK[nxt], sV[nxt], kc + p.k_off, vc + p.v_off, cur, g, p.cap);
        }
        if (!Single && has_next) cc_sel_cp_async_wait<1>();
        else cc_sel_cp_async_wait<0>();
        __syncthreads();

        uint32_t vreg[4][4];
        if constexpr (Single) {
            #pragma unroll
            for (int dt = 0; dt < 8; dt += 2) {
                const int ch = warp * 8 + dt + vcol_bit;
                cc_f2_ldmt(vreg[dt / 2], &sV[0][vr * HD + (cc_sel_swiz_c(vr, ch) << 3)]);
            }
        }
        float sc0[4] = {0.f, 0.f, 0.f, 0.f};
        float sc1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            const int ch = (warp * 4 + ks) * 2 + bc_bit;
            uint32_t b[4];
            cc_f2_ldm(b, &sK[st][br * HD + (cc_sel_swiz_c(br, ch) << 3)]);
            cc_f2_mma(sc0, qa[ks], b[0], b[1]);
            cc_f2_mma(sc1, qa[ks], b[2], b[3]);
        }

        #pragma unroll
        for (int e = 0; e < 4; e++) {
            sm_sc[warp][e][lane] = sc0[e];
            sm_sc[warp][4 + e][lane] = sc1[e];
        }
        __syncthreads();

        if (Single && has_next)
            cc_sel_gather16(sK[0], sV[0], kc + p.k_off, vc + p.v_off, cur, g, p.cap);

        const int c0_i = tig * 2;
        float s[2][4];
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            const int col0 = j * 8 + c0_i, col1 = col0 + 1;
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                const int k = 4 * j + e;
                s[j][e] = ((valid >> ((e & 1) ? col1 : col0)) & 1u)
                    ? ((sm_sc[0][k][lane] + sm_sc[1][k][lane]) + (sm_sc[2][k][lane] + sm_sc[3][k][lane]))
                    : -1e30f;
            }
        }
        float x0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float x1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));

        const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
        const float cf0 = (n0 > -1e29f && m0 > -1e29f) ? __expf(m0 - n0) : 0.f;
        const float cf1 = (n1 > -1e29f && m1 > -1e29f) ? __expf(m1 - n1) : 0.f;
        m0 = n0; m1 = n1; l0 *= cf0; l1 *= cf1;
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            oa[dt][0] *= cf0; oa[dt][1] *= cf0;
            oa[dt][2] *= cf1; oa[dt][3] *= cf1;
        }

        uint32_t pa[4];
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            const float p0 = s[j][0] > -1e29f ? __expf(s[j][0] - m0) : 0.f;
            const float p1 = s[j][1] > -1e29f ? __expf(s[j][1] - m0) : 0.f;
            const float p2 = s[j][2] > -1e29f ? __expf(s[j][2] - m1) : 0.f;
            const float p3 = s[j][3] > -1e29f ? __expf(s[j][3] - m1) : 0.f;
            l0 += p0 + p1; l1 += p2 + p3;
            pa[j * 2]     = cc_f2_pack(p0, p1);
            pa[j * 2 + 1] = cc_f2_pack(p2, p3);
        }

        #pragma unroll
        for (int dt = 0; dt < 8; dt += 2) {
            uint32_t *b = vreg[dt / 2];
            if constexpr (!Single) {
                const int ch = warp * 8 + dt + vcol_bit;
                cc_f2_ldmt(b, &sV[st][vr * HD + (cc_sel_swiz_c(vr, ch) << 3)]);
            }
            cc_f2_mma(oa[dt], pa, b[0], b[1]);
            cc_f2_mma(oa[dt + 1], pa, b[2], b[3]);
        }
        if (!Single && has_next) __syncthreads();
        st = nxt;
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f;
    const float inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
    const int d_base = warp * 64;

    if (gid < GQ) {
        const int h0 = g * GQ + gid;
        float *orow = o + p.o_off + (size_t)tk * p.o_row + (size_t)h0 * HD + d_base;
        const float *grow = gt + p.g_off + (size_t)tk * p.g_row + (size_t)h0 * p.g_seg + d_base;
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            const int d = dt * 8 + tig * 2;
            float v0 = oa[dt][0] * inv0, v1 = oa[dt][1] * inv0;
            if (p.has_gate) {
                v0 *= 1.f / (1.f + __expf(-grow[d]));
                v1 *= 1.f / (1.f + __expf(-grow[d + 1]));
            }
            orow[d] = v0; orow[d + 1] = v1;
        }
    }
    if (gid + 8 < GQ) {
        const int h1 = g * GQ + gid + 8;
        float *orow = o + p.o_off + (size_t)tk * p.o_row + (size_t)h1 * HD + d_base;
        const float *grow = gt + p.g_off + (size_t)tk * p.g_row + (size_t)h1 * p.g_seg + d_base;
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            const int d = dt * 8 + tig * 2;
            float v0 = oa[dt][2] * inv1, v1 = oa[dt][3] * inv1;
            if (p.has_gate) {
                v0 *= 1.f / (1.f + __expf(-grow[d]));
                v1 *= 1.f / (1.f + __expf(-grow[d + 1]));
            }
            orow[d] = v0; orow[d + 1] = v1;
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)o; (void)gt; (void)sel; (void)p; (void)GQ;
#endif
}
template<typename KT>
static int cc_attn_f2_sel_pipe_go(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, const int *sp, const CcAttn *p, int G) {
    if constexpr (sizeof(KT) != 2) {
        (void)c; (void)q; (void)kc; (void)vc; (void)o; (void)gate; (void)sp; (void)p; (void)G;
        return 0;
    } else {
        if (c->major < 8 || p->hd != 256 || G < 1 || G > 16 || p->cap <= 0) return 0;
        if (((p->q_off | p->q_row | p->q_seg) & 3) != 0) return 0;
        if (((p->k_off | p->v_off) & 7) != 0) return 0;
        const float *qp = fp(q);
        const __half *kp = reinterpret_cast<const __half *>(kvp<KT>(kc));
        const __half *vp = reinterpret_cast<const __half *>(kvp<KT>(vc));
        if (!qp || !kp || !vp || ((((uintptr_t)qp | (uintptr_t)kp | (uintptr_t)vp) & 15) != 0)) return 0;
        const char *ebf = getenv("COLI_CUDA_QSA_SHFL_BANKFREE");
        const int use_bf = !(ebf && *ebf == '0');
        static unsigned set = 0;
        if (c->device < 32 && !(set & (1u << c->device))) {
            cudaFuncSetAttribute(cc_attn_f2_sel_pipe_k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(cc_attn_f2_sel_pipe_bf_k<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(cc_attn_f2_sel_pipe_bf_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void)cudaGetLastError();
            set |= 1u << c->device;
        }
        if (use_bf && !c->qsa_single && !c->capturing) {
            int one = 0, two = 0;
            c->qsa_single = -1;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&two, cc_attn_f2_sel_pipe_bf_k<false>, 128, 0) != cudaSuccess ||
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&one, cc_attn_f2_sel_pipe_bf_k<true>, 128, 0) != cudaSuccess)
                (void)cudaGetLastError();
            else if (q38_cuda_qsa_single(one, two))
                c->qsa_single = 1;
        }
        if (use_bf && q38_cuda_option("COLI_CUDA_QSA_SINGLE", c->qsa_single > 0 && q38_cuda_auto()))
            coli_launch(cc_attn_f2_sel_pipe_bf_k<true>, dim3((unsigned)p->S, (unsigned)p->KVH), 128, 0, c->stream,
                        qp, kp, vp, fpw(o), fp(gate), sp, *p, G);
        else if (use_bf)
            coli_launch(cc_attn_f2_sel_pipe_bf_k<false>, dim3((unsigned)p->S, (unsigned)p->KVH), 128, 0, c->stream,
                        qp, kp, vp, fpw(o), fp(gate), sp, *p, G);
        else
            coli_launch(cc_attn_f2_sel_pipe_k, dim3((unsigned)p->S, (unsigned)p->KVH), 128, 0, c->stream,
                        qp, kp, vp, fpw(o), fp(gate), sp, *p, G);
        return 1;
    }
}
#endif
