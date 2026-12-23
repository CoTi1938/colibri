/* q38_chain_ops.cuh -- Qwen3.8 operations in cuda_chain.cu's table.
 *
 * The fused projections, residual updates and attention inputs use the
 * current frame's buffers. Where the caller can fall back to separate
 * operations, -1 declines before launch. A failed operation returns 0.
 * The second part records work whose positions can vary across replays. */

static int cc_matmul_epi(ColiCudaTensor *t, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S, int epi, float fc) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !t || !x || !y || S < 1) return 0;
    int fmt, I, O;
    if (!coli_cuda_tensor_shape(t, &fmt, &I, &O) || coli_cuda_tensor_device(t) != c->device) return 0;
    const size_t x_floats = x->bytes / sizeof(float), y_floats = y->bytes / sizeof(float);
    if (xo > x_floats || (size_t)S * I > x_floats - xo ||
        yo > y_floats || (size_t)S * O > y_floats - yo) return 0;
    cc_down_access(y);
    (void)fp(x);
    if (c->lost) return 0;
    const int r = coli_cuda_tensor_gemm_epi_async(t, y->d + yo, x->d + xo, S, epi, fc, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { if (c->capturing) c->cap_broke = 1; else c->lost = 1; return 0; }
    g_st.matmuls++; g_st.ops++;
    return 1;
}
static int cc_matmul_pair(ColiCudaTensor *t0, ColiCudaTensor *t1, CcBuf *x, size_t xo,
                          CcBuf *y0, size_t y0o, CcBuf *y1, size_t y1o, int S) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !t0 || !t1 || !x || !y0 || !y1 || S < 1) return 0;
    int f0, I0, O0, f1, I1, O1;
    if (!coli_cuda_tensor_shape(t0, &f0, &I0, &O0) || !coli_cuda_tensor_shape(t1, &f1, &I1, &O1) ||
        coli_cuda_tensor_device(t0) != c->device || coli_cuda_tensor_device(t1) != c->device) return 0;
    if (I0 != I1) return -1;
    const size_t xf = x->bytes / sizeof(float), y0f = y0->bytes / sizeof(float), y1f = y1->bytes / sizeof(float);
    if (xo > xf || (size_t)S * I0 > xf - xo ||
        y0o > y0f || (size_t)S * O0 > y0f - y0o ||
        y1o > y1f || (size_t)S * O1 > y1f - y1o) return 0;
    cc_down_access(y0); cc_down_access(y1);
    (void)fp(x);
    if (c->lost) return 0;
    const int r = coli_cuda_tensor_gemm_pair_async(t0, t1, y0->d + y0o, y1->d + y1o, x->d + xo, S, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { if (c->capturing) c->cap_broke = 1; else c->lost = 1; return 0; }
    g_st.matmuls += 2; g_st.ops++;
    return 1;
}
static int cc_matmul_hc_down_inj(ColiCudaTensor *td, ColiCudaTensor *ti, CcBuf *x, size_t xo,
                                 CcBuf *yd, size_t ydo, CcBuf *yi, size_t yio, int S, float fc) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !td || !ti || !x || !yd || !yi || S < 1) return 0;
    int fd, Id, Od, fi, Ii, Oi;
    if (!coli_cuda_tensor_shape(td, &fd, &Id, &Od) || !coli_cuda_tensor_shape(ti, &fi, &Ii, &Oi) ||
        coli_cuda_tensor_device(td) != c->device || coli_cuda_tensor_device(ti) != c->device) return 0;
    if (Id != Ii) return -1;
    const size_t xf = x->bytes / sizeof(float), ydf = yd->bytes / sizeof(float), yif = yi->bytes / sizeof(float);
    if (xo > xf || (size_t)S * Id > xf - xo ||
        ydo > ydf || (size_t)S * Od > ydf - ydo ||
        yio > yif || (size_t)S * Oi > yif - yio) return 0;
    cc_down_access(yd); cc_down_access(yi);
    (void)fp(x);
    if (c->lost) return 0;
    const int r = coli_cuda_tensor_gemm_hc_down_inj_async(td, ti, yd->d + ydo, yi->d + yio, x->d + xo, S, fc, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { if (c->capturing) c->cap_broke = 1; else c->lost = 1; return 0; }
    g_st.matmuls += 2; g_st.ops++;
    return 1;
}
extern "C" int coli_cuda_hc_mix_prompt(int, void *, const CcHcPrompt *, const float *, const float *, float *, float *, void *, int);
static int cc_hc_prompt_op(const CcHcPrompt *p) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    constexpr int H = 2560, W = H * 4;
    const int S = p ? p->rows : 0;
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !p || !q38_cuda_hcm(c->major) || c->capturing || S <= 128 || S > 2048 ||
        p->hidden != H || p->lanes != 4 || !p->weights || !!p->shared != !!p->gate) return -1;
    const char *enable = getenv("COLI_CUDA_Q38_HC_STAGE");
    if (enable && *enable == '0') return -1;
    auto fits = [&](const CcBuf *v, size_t n, size_t off = 0) {
        return v && v->dev == c->device && v->kind == CC_DEV && v->bytes / 4 >= n && off <= v->bytes / 4 - n;
    };
    if (!fits(p->hyper, S * W, p->hoff) || !fits(p->params, W, p->woff) || !fits(p->hn, S * W) ||
        !fits(p->inj, S * 4) || !fits(p->next, S * 4) || !fits(p->block, S * H) ||
        (p->shared && (!fits(p->shared, S * H) || !fits(p->gate, S)))) return -1;
    int fmt, I, O;
    const void *w = nullptr;
    if (!coli_cuda_tensor_shape(p->weights, &fmt, &I, &O) || fmt || I != W || O != 4 ||
        coli_cuda_tensor_device(p->weights) != c->device || !coli_cuda_tensor_dev(p->weights, &w, nullptr, nullptr) || !w)
        return -1;
    float *out = fpw(p->hn);
    __half *xh = (__half *)coli_cuda_hcm_xh_prepare(c->device, (void *)c->stream, out, S, W);
    if (!xh) return -1;
    const float *sh = p->shared ? fp(p->shared) : nullptr;
    const float *gate = p->gate ? fp(p->gate) : nullptr;
    const float *norm = fp(p->params) + p->woff;
    float *hyper = fpw(p->hyper) + p->hoff;
    float *mixed = fits(p->mixed, S * H) ? fpw(p->mixed) : nullptr;
    // Prepare the small inverse-RMS path only when the entire mix can
    // run here. After the residual update, any error aborts the frame.
    auto pair = [&](int run) {
        return coli_cuda_hc_mix_prompt(c->device, (void *)c->stream, p, hyper, norm, out, mixed, (void *)xh, run);
    };
    // The thin HC mixer always reads a full chunk. A shorter grid
    // supplies the normalized rows and injection to the regular mixer.
    const bool mix = S == 2048 && mixed && pair(0);
    #define CC_HC_START(combine, thin) \
        coli_launch(cc_hc_prompt_k<combine, thin>, S, 256, 0, c->stream, hyper, fp(p->inj), fp(p->block), \
                    sh, gate, norm, out, xh, (const float *)w, fpw(p->next), p->eps)
    if (mix) {
        if (sh) CC_HC_START(true, true);
        else CC_HC_START(false, true);
    } else {
        if (sh) CC_HC_START(true, false);
        else CC_HC_START(false, false);
    }
    #undef CC_HC_START
    if (mix) {
        if (!pair(1) || !launched(c, "residual, HC projections and mixing")) return 0;
        g_mm_last = {mixed, S, H, t_cc_seq, c->stream};
        g_st.matmuls += 3;
        g_st.ops++;
        return CC_HC_MIXED;
    }
    g_mm_last = {out, S, W, t_cc_seq, c->stream};
    g_st.matmuls++;
    return launched(c, "prompt HC normalization and injection") ? CC_HC_INJECTED : 0;
#else
    (void)p;
    return -1;
#endif
}
static int cc_hc_apply_norm(int mode, CcBuf *hyper, size_t hoff, CcBuf *inj, CcBuf *blk,
                            CcBuf *routed, CcBuf *shared, CcBuf *sg_gate,
                            CcBuf *prm, size_t w_off, CcBuf *hn, int n, int H, int C, float eps, int write_blk) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !hyper || !inj || !prm || !hn || n < 1 || H < 1 || C < 1 || (mode != 0 && mode != 1)) return 0;
    if (mode == 0 && !blk) return 0;
    const size_t hc_n = (size_t)n * C * H;
    if ((hoff + hc_n) * sizeof(float) > hyper->bytes || (size_t)n * C * sizeof(float) > inj->bytes ||
        hc_n * sizeof(float) > hn->bytes || (w_off + (size_t)C * H) * sizeof(float) > prm->bytes) return 0;
    if (blk && (size_t)n * H * sizeof(float) > blk->bytes) return 0;
    if (routed && (size_t)n * H * sizeof(float) > routed->bytes) return 0;
    if (shared && (size_t)n * H * sizeof(float) > shared->bytes) return 0;
    if (sg_gate && (size_t)n * sizeof(float) > sg_gate->bytes) return 0;
    float *blkp = blk ? ((mode == 1 && write_blk) ? fpw(blk) : (float *)fp(blk)) : nullptr;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    const char *fast = getenv("COLI_CUDA_Q38_HC_STAGE");
    if ((!mode || (!write_blk && routed && shared && sg_gate)) &&
        n == 2048 && H == 2560 && C == 4 && q38_cuda_hcm(c->major) &&
        !c->capturing && (!fast || *fast != '0')) {
        float *yy = fpw(hn);
        __half *xh = (__half *)coli_cuda_hcm_xh_prepare(c->device, (void *)c->stream, yy, n, H * C);
        if (xh) {
            if (mode)
                coli_launch(cc_hc_norm_2560_k<true, false, true>, (unsigned)(n * C), 256, 0, c->stream,
                            fpw(hyper), hoff, fp(inj), blkp, fp(routed), fp(shared), fp(sg_gate), fp(prm), w_off, yy, eps, xh);
            else
                coli_launch(cc_hc_norm_2560_k<false, false, true>, (unsigned)(n * C), 256, 0, c->stream,
                            fpw(hyper), hoff, fp(inj), blkp, nullptr, nullptr, nullptr, fp(prm), w_off, yy, eps, xh);
            g_mm_last = {yy, n, H * C, t_cc_seq, c->stream};
            return launched(c, "prompt HC apply norm");
        }
    }
    if (n <= 8 && H == 2560 && C == 4 && q38_cuda_hcm(c->major) && (!fast || *fast != '0') &&
        (!mode || (routed && shared && sg_gate && (!write_blk || blk)))) {
        if (!mode)
            coli_launch(cc_hc_norm_2560_k<false, false>, (unsigned)(n * C), 256, 0, c->stream,
                        fpw(hyper), hoff, fp(inj), blkp, nullptr, nullptr, nullptr, fp(prm), w_off, fpw(hn), eps, (__half *)nullptr);
        else if (write_blk)
            coli_launch(cc_hc_norm_2560_k<true, true>, (unsigned)(n * C), 256, 0, c->stream,
                        fpw(hyper), hoff, fp(inj), blkp, fp(routed), fp(shared), fp(sg_gate), fp(prm), w_off, fpw(hn), eps, (__half *)nullptr);
        else
            coli_launch(cc_hc_norm_2560_k<true, false>, (unsigned)(n * C), 256, 0, c->stream,
                        fpw(hyper), hoff, fp(inj), blkp, fp(routed), fp(shared), fp(sg_gate), fp(prm), w_off, fpw(hn), eps, (__half *)nullptr);
        return launched(c, "HC apply and norm 2560");
    }
#endif
    if (mode == 0) {
        coli_launch(cc_hc_apply_norm_k<0>, (unsigned)(n * C), 256, 0, c->stream,
                    fpw(hyper), hoff, fp(inj), blkp, nullptr, nullptr, nullptr,
                    fp(prm), w_off, fpw(hn), n, H, C, eps, 0);
    } else {
        coli_launch(cc_hc_apply_norm_k<1>, (unsigned)(n * C), 256, 0, c->stream,
                    fpw(hyper), hoff, fp(inj), blkp,
                    routed ? fp(routed) : nullptr, shared ? fp(shared) : nullptr, sg_gate ? fp(sg_gate) : nullptr,
                    fp(prm), w_off, fpw(hn), n, H, C, eps, write_blk ? 1 : 0);
    }
    return launched(c, "hc apply norm");
}
static int cc_moe_hc_apply(CcBuf *hyper, size_t hoff_f, CcBuf *inj, size_t inj_off_f, CcBuf *routed, size_t rt_off_f,
                           CcBuf *ds, CcBuf *sgd, CcBuf *blk_opt, int n, int H, int C) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !hyper || !inj || !routed || !ds || !sgd || n < 1 || H < 1 || C < 1) return 0;
    const size_t hc_n = (size_t)n * (size_t)C * (size_t)H;
    const size_t nh = (size_t)n * (size_t)H;
    if ((hoff_f + hc_n) * sizeof(float) > hyper->bytes ||
        (inj_off_f + (size_t)n * (size_t)C) * sizeof(float) > inj->bytes ||
        (rt_off_f + nh) * sizeof(float) > routed->bytes ||
        nh * sizeof(float) > ds->bytes || (size_t)n * sizeof(float) > sgd->bytes) return 0;
    if (blk_opt && nh * sizeof(float) > blk_opt->bytes) return 0;
    float *hp = fpw(hyper), *blkp = blk_opt ? fpw(blk_opt) : nullptr;
    const float *injp = fp(inj), *rtp = fp(routed), *dsp = fp(ds), *sgdp = fp(sgd);
    const int f4 = ((H & 3) == 0) && ((hoff_f & 3u) == 0) && ((rt_off_f & 3u) == 0) &&
                   (((uintptr_t)hp & 15u) == 0) && (((uintptr_t)rtp & 15u) == 0) &&
                   (((uintptr_t)dsp & 15u) == 0) && (!blkp || (((uintptr_t)blkp & 15u) == 0));
    if (f4) {
        const size_t tot4 = (size_t)n * (size_t)(H >> 2);
        coli_launch(cc_moe_hc_apply_f4_k, grid1(tot4, 256), 256, 0, c->stream,
                    hp, hoff_f, injp, inj_off_f, rtp, rt_off_f, dsp, sgdp, blkp, n, H, C);
    } else {
        coli_launch(cc_moe_hc_apply_k, grid1(nh, 256), 256, 0, c->stream,
                    hp, hoff_f, injp, inj_off_f, rtp, rt_off_f, dsp, sgdp, blkp, n, H, C);
    }
    return launched(c, "moe hc apply");
}
static int cc_attn_prep(CcBuf *q, CcBuf *k, CcBuf *v, CcBuf *ip, CcBuf *prm, CcBuf *cs,
                        CcBuf *kc, CcBuf *vc, CcBuf *ik, CcBuf *step, const CcAttnPrep *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !prm || !cs || !p || p->n < 1 || p->QH < 0 || p->KVH < 0 || p->IQ < 0) return 0;
    const int has_qkv = (p->QH > 0 || p->KVH > 0);
    const int has_ip  = (p->IQ > 0 || ik != nullptr);
    if (!has_qkv && !has_ip) return 0;
    if (has_qkv && (!q || !k || !v || !kc || !vc || p->QH < 1 || p->KVH < 1 ||
                    p->D < 1 || p->D > 256 || 2 * p->half_ > p->D)) return 0;
    if (has_ip && (!ip || p->ID < 1 || p->ID > 256 || 2 * p->half_ > p->ID)) return 0;
    if (step && step->bytes < sizeof(CcS1Step)) return 0;
    const CcS1Step *sp = step ? (const CcS1Step *)fp(step) : nullptr;
    const unsigned gx = (unsigned)(p->QH + 2 * p->KVH + p->IQ + (ik ? 1 : 0));
    const char *ewp = getenv("COLI_CUDA_ATTN_PREP_WARP");
    const int use_warp = (p->n > 6 && !sp && (p->half_ == 32 || p->half_ == 0) &&
                          (!has_qkv || p->D <= 256) && (!has_ip || p->ID <= 256) && !(ewp && *ewp == '0'));
    const unsigned wgrid = (unsigned)(((size_t)gx * (size_t)p->n + 7u) / 8u);
    dim3 grid(gx, (unsigned)p->n);
    float *qp = q ? fpw(q) : nullptr, *ipp = ip ? fpw(ip) : nullptr;
    const float *kp = k ? fp(k) : nullptr, *vp = v ? fp(v) : nullptr;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (p->kvh) {
        __half *kcp = kc ? reinterpret_cast<__half *>(fpw(kc)) : nullptr;
        __half *vcp = vc ? reinterpret_cast<__half *>(fpw(vc)) : nullptr;
        if (use_warp) {
            if (p->kv16)
                coli_launch(cc_attn_prep_warp_k<__half, 1>, wgrid, 256, 0, c->stream,
                            qp, kp, vp, ipp, fp(prm), fp(cs), kcp, vcp, ik ? fpw(ik) : nullptr, sp, *p);
            else
                coli_launch(cc_attn_prep_warp_k<__half, 0>, wgrid, 256, 0, c->stream,
                            qp, kp, vp, ipp, fp(prm), fp(cs), kcp, vcp, ik ? fpw(ik) : nullptr, sp, *p);
            return launched(c, "attn prep warp h");
        }
        if (p->kv16)
            coli_launch(cc_attn_prep_k<__half, 1>, grid, 256, 0, c->stream,
                        qp, kp, vp, ipp, fp(prm), fp(cs), kcp, vcp, ik ? fpw(ik) : nullptr, sp, *p);
        else
            coli_launch(cc_attn_prep_k<__half, 0>, grid, 256, 0, c->stream,
                        qp, kp, vp, ipp, fp(prm), fp(cs), kcp, vcp, ik ? fpw(ik) : nullptr, sp, *p);
        return launched(c, "attn prep h");
    }
#else
    if (p->kvh) return 0;
#endif
    float *kcf = kc ? fpw(kc) : nullptr, *vcf = vc ? fpw(vc) : nullptr;
    if (use_warp) {
        if (p->kv16)
            coli_launch(cc_attn_prep_warp_k<float, 1>, wgrid, 256, 0, c->stream,
                        qp, kp, vp, ipp, fp(prm), fp(cs), kcf, vcf, ik ? fpw(ik) : nullptr, sp, *p);
        else
            coli_launch(cc_attn_prep_warp_k<float, 0>, wgrid, 256, 0, c->stream,
                        qp, kp, vp, ipp, fp(prm), fp(cs), kcf, vcf, ik ? fpw(ik) : nullptr, sp, *p);
        return launched(c, "attn prep warp");
    }
    if (p->kv16)
        coli_launch(cc_attn_prep_k<float, 1>, grid, 256, 0, c->stream,
                    qp, kp, vp, ipp, fp(prm), fp(cs), kcf, vcf, ik ? fpw(ik) : nullptr, sp, *p);
    else
        coli_launch(cc_attn_prep_k<float, 0>, grid, 256, 0, c->stream,
                    qp, kp, vp, ipp, fp(prm), fp(cs), kcf, vcf, ik ? fpw(ik) : nullptr, sp, *p);
    return launched(c, "attn prep");
}
static int cc_route2(CcBuf *l, CcBuf *ids, CcBuf *w, CcBuf *ids2, size_t i2_off, CcBuf *w2, size_t w2_off, const CcRoute *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !l || !ids || !w || !p || p->S < 1 || p->E != 512 || p->K < 1 || p->K > 32 ||
        p->kind != 0 || p->has_bias != 0 || p->n_group < 0 || p->n_group > 1 || !(p->temp > 0.f)) return 0;
    if ((size_t)(p->l_off + (p->S - 1) * p->l_row + p->E) * 4 > l->bytes ||
        (size_t)(p->i_off + (p->S - 1) * p->i_row + p->K) * 4 > ids->bytes ||
        (size_t)(p->w_off + (p->S - 1) * p->w_row + p->K) * 4 > w->bytes) return 0;
    if (ids2 && (i2_off + (size_t)(p->S - 1) * p->i_row + p->K) * 4 > ids2->bytes) return 0;
    if (w2 && (w2_off + (size_t)(p->S - 1) * p->w_row + p->K) * 4 > w2->bytes) return 0;
    if (p->K == 10 && q38_cuda_hcm(c->major) && q38_cuda_warp_route())
        q38_warp_route<true>(c->stream, fp(l), (int *)fpw(ids), fpw(w), *p,
                             ids2 ? (int *)fpw(ids2) : nullptr, i2_off, w2 ? fpw(w2) : nullptr, w2_off);
    else
        coli_launch(cc_route_512_mirror_k, (unsigned)p->S, 256, 0, c->stream,
                    fp(l), (int *)fpw(ids), fpw(w),
                    ids2 ? (int *)fpw(ids2) : nullptr, i2_off,
                    w2 ? fpw(w2) : nullptr, w2_off, *p);
    return launched(c, "route 512 mirror");
}

/* A graph fixes the grid size at capture. Each replay supplies the
 * current positions and visible blocks through the step buffer. */
static int cc_s1_qsa_pool(CcBuf *src, CcBuf *w, CcBuf *pk, CcBuf *cs, CcBuf *step, const CcQsa *p, int max_pool) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !src || !w || !pk || !cs || !step || !p || max_pool < 1 ||
        p->ID < 1 || p->ID > 256 || p->R < 1 || 2 * p->half_ > p->ID || step->bytes < sizeof(CcS1Step)) return 0;
    coli_launch(fx_qsa_pool_step_k, (unsigned)max_pool, 128, 0, c->stream,
                fp(src), fp(w), fpw(pk), fp(cs), (const CcS1Step *)fp(step), *p);
    return launched(c, "s1 qsa pool");
}
static int cc_s1_qsa_sel(CcBuf *src, CcBuf *pk, CcBuf *sc, CcBuf *sel, CcBuf *step, const CcQsa *p,
                         int score_grid_x, int qsa3_tiles) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !src || !pk || !sc || !sel || !step || !p || p->S < 1 || p->ID < 1 || p->ID > 128 ||
        p->IQ < 1 || p->IQ > 16 || p->R < 1 || p->nbmax < 1 || p->sel_row < 1 || step->bytes < sizeof(CcS1Step)) return 0;
    const CcS1Step *sp = (const CcS1Step *)fp(step);
    const unsigned de_mask = coli_cuda_decode_exact_mask();
    if (score_grid_x > 0) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
        /* S1 rounds up by as many as 1024 keys. Keep the smaller
         * buckets on the short scan, including the dense boundary. */
        if (p->S == 1 && score_grid_x > 2048 / 32 && score_grid_x <= (65536 + 1024) / 32 &&
            p->budget / p->R < score_grid_x * 32 - 1024) {
            const int done = fx_qsa_radix(c, src, pk, sc, sel, p, sp, score_grid_x * 32, de_mask);
            if (done >= 0) return done;
        }
#endif
        if (c->major >= 8 && p->ID == 128 && p->IQ == 4 && (de_mask & 16u))
            coli_launch(fx_qsa_score_dec_k_128x4, dim3((unsigned)score_grid_x, (unsigned)p->S), 128, 0, c->stream,
                        fp(src), fp(pk), fpw(sc), *p, sp);
        else
            coli_launch(fx_qsa_score_dec_k, dim3((unsigned)score_grid_x, (unsigned)p->S), 128, 0, c->stream,
                        fp(src), fp(pk), fpw(sc), *p, sp);
    }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (qsa3_tiles > 0 && p->S == 1 && c->major >= 8 && (de_mask & 8u)) {
        const size_t sm = ((size_t)qsa3_tiles * 259 + 9) * sizeof(unsigned);
        if (sm <= 48 * 1024 && 1 + 2 * qsa3_tiles <= p->nbmax &&
            (size_t)2 * (size_t)p->nbmax * sizeof(float) <= sc->bytes) {
            CcQsaRow3 r3 = {0, 0, p->budget / p->R, p->R, qsa3_tiles};
            float *sc_d = fpw(sc), *work = sc_d + p->nbmax;
            coli_launch(fx_qsa_sort_tiles_k, (unsigned)qsa3_tiles, 256, 0, c->stream, sc_d, work, r3, sp);
            coli_launch(fx_qsa_cut_k, 1u, 256, sm, c->stream, work, r3, sp);
            coli_launch(fx_qsa_emit_k, (unsigned)qsa3_tiles, 256, 0, c->stream, sc_d, work, (int *)fpw(sel), r3, sp);
            return launched(c, "s1 qsa sel 3k");
        }
    }
#endif
    {
        const char *eps = getenv("COLI_CUDA_QSA_PAR_SCAN");
        const char *esk = getenv("COLI_CUDA_QSA_SMEM_KEYS");
        const int max_blocks = (!sp && p->R > 0) ? (p->pos_base + p->S) / p->R : 0;
        const int sm_cap = (!(esk && *esk == '0') && max_blocks > 0 && max_blocks <= 8192) ? max_blocks : 0;
        const size_t sm_bytes = (size_t)sm_cap * sizeof(unsigned);
        if (!(eps && *eps == '0'))
            coli_launch(fx_qsa_fast_k<true>, (unsigned)p->S, 256, sm_bytes, c->stream, fp(sc), (int *)fpw(sel), *p, sp, sm_cap);
        else
            coli_launch(fx_qsa_fast_k<false>, (unsigned)p->S, 256, sm_bytes, c->stream, fp(sc), (int *)fpw(sel), *p, sp, sm_cap);
    }
    return launched(c, "s1 qsa sel");
}
template<typename KT>
static int cc_s1_attn_t(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel,
                        const CcS1Step *sp, const CcAttn *p, int attn_mode, int attn_nb) {
    const int G = p->H / p->KVH;
    const int *selp = p->sel_row > 0 ? (const int *)fp(sel) : nullptr;
    int lists = 0;
    if (p->sel_row > 0) { const char *e = getenv("COLI_CUDA_ATTN_DEC_SEL"); lists = !(e && *e == '0') && selp; }
    if (attn_mode == 1 && attn_nb >= 1 && (p->sel_row <= 0 || lists)) {
        const size_t need = (size_t)p->S * p->H * attn_nb * (p->hd + 2) * sizeof(float);
        if (need > c->adec_bytes || !c->adec) {
            if (c->capturing) { c->cap_broke = 1; return 0; }
            if (!cc_adec_grow(c, need, 1, "s1 attn scratch")) return 0;
        }
        const int gq = p->k_off % 4 == 0 && p->v_off % 4 == 0 ? cc_decg_heads(G, p->hd) : 0;
        const CcDecRule hc = {gq ? 4 * p->KVH : p->H, sp};
        if (gq)
            cc_decg_launch(c, gq, fp(q), kvp<KT>(kc), kvp<KT>(vc), c->adec, *p, attn_nb, 0, 0, hc, lists ? selp : nullptr);
        else
            coli_launch(cc_attn_dec_k<KT>, dim3((unsigned)p->H, (unsigned)attn_nb, (unsigned)p->S), 256, 0, c->stream,
                        fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), c->adec, *p, 0, attn_nb, 0, nullptr, 0, 0, hc, lists ? selp : nullptr, sp);
        coli_launch(cc_attn_dec_k<KT>, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream,
                    fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), c->adec, *p, 1, attn_nb, 0, nullptr, 0, 0, hc, lists ? selp : nullptr, sp);
        return launched(c, "s1 attn dec");
    }
    coli_launch(cc_attn_k<KT>, dim3((unsigned)p->H, (unsigned)p->S), 128, 0, c->stream,
                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), selp, *p, 0, nullptr, 0, 0, sp);
    return launched(c, "s1 attn");
}
/* One warp transfers a selected 256-half head once for all query heads.
 * The dynamic list stays on the device, including during graph replay. */

/* Gather the selected K/V rows by position. A retained row can be
 * read again without fetching it from the host. */
__global__ static void cc_kv_select_k(uint4 *__restrict__ wk, uint4 *__restrict__ wv,
        const uint4 *__restrict__ k, const uint4 *__restrict__ v,
        const int *__restrict__ sel, int cap) {
    COLI_PDL_WAIT();
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= sel[0]) return;
    const unsigned pos = sel[1 + row];
    if (pos >= (unsigned)cap) return;
    const size_t j = ((size_t)blockIdx.y * cap + pos) * 32 + (threadIdx.x & 31);
    wk[j] = k[j];
    wv[j] = v[j];
}
/* Only the row number changes. Read the previous contents before
 * publishing any replacement, so two selected positions with the same
 * low bits cannot overwrite one another's inputs. The two heads share
 * the tag and one warp handles both planes of an entire row. */
__global__ static void cc_kv_gather_k(uint4 *wk, uint4 *wv,
        const uint4 *__restrict__ k, const uint4 *__restrict__ v,
        const int *__restrict__ sel, uint2 *tags, int cap, int start, int mask) {
    COLI_PDL_WAIT();
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= sel[0]) return;
    const unsigned pos = sel[1 + row];
    if (pos >= (unsigned)cap) return;
    const unsigned slot = pos & mask;
    const bool hit = tags[slot].x == pos + 1;
    if (!hit && !lane) atomicMax(&tags[slot].y, pos + 1);
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const size_t base = (size_t)h * cap;
        const size_t dst = (base + row) * 32 + lane;
        const size_t src = (base + (hit ? start + slot : pos)) * 32 + lane;
        wk[dst] = hit ? wk[src] : k[src];
        wv[dst] = hit ? wv[src] : v[src];
    }
}
__global__ static void cc_kv_retain_k(uint4 *wk, uint4 *wv, int *sel, uint2 *tags, int cap, int start, int mask) {
    COLI_PDL_WAIT();
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= sel[0]) return;
    int dst = -1;
    if (!lane) {
        const unsigned pos = sel[1 + row];
        if (pos < (unsigned)cap) {
            uint2 *tag = tags + (pos & mask);
            if (atomicCAS(&tag->y, pos + 1, 0u) == pos + 1) {
                tag->x = pos + 1;
                dst = start + (pos & mask);
            }
            sel[1 + row] = row;
        }
    }
    dst = __shfl_sync(0xffffffffu, dst, 0);
    if (dst < 0) return;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const size_t base = (size_t)h * cap;
        const size_t src = (base + row) * 32 + lane;
        const size_t out = (base + dst) * 32 + lane;
        wk[out] = wk[src];
        wv[out] = wv[src];
    }
}
/* Before the index first needs scores the selector is -1. Every row
 * up to the current step is visible. Keep the identity layout expected
 * by dense attention and reuse the sparse cache's slots and tags. */
__global__ static void cc_kv_dense_k(uint4 *wk, uint4 *wv,
        const uint4 *__restrict__ k, const uint4 *__restrict__ v,
        const CcS1Step *__restrict__ step, uint2 *tags, int cap, int start, int span) {
    COLI_PDL_WAIT();
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row > step->pb || row >= cap) return;
    const bool retain = row < span;
    const bool hit = __shfl_sync(0xffffffffu, int(retain && !lane && tags[row].x == (unsigned)row + 1), 0);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const size_t dst = ((size_t)h * cap + row) * 32 + lane;
        const size_t src = dst + (size_t)start * 32;
        const uint4 key = hit ? wk[src] : k[dst], value = hit ? wv[src] : v[dst];
        wk[dst] = key;
        wv[dst] = value;
        if (retain && !hit) { wk[src] = key; wv[src] = value; }
    }
    if (retain && !hit && !lane) tags[row] = make_uint2(row + 1, 0);
}
static int cc_kv_dense(CcBuf *wk, CcBuf *wv, CcBuf *k, CcBuf *v, CcBuf *step, const CcAttn *p,
                       CcBuf *tags, int layer, int span) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !wk || !wv || !k || !v || !step || !p || p->S != 1 || p->hd != 256 ||
        p->KVH != 2 || p->cap <= 0 || p->k_off || p->v_off || p->sel_row < 2 ||
        step->kind != CC_DEV || step->bytes < sizeof(CcS1Step) || layer < 0 || span < 0 ||
        k->kind != CC_DOWN || v->kind != CC_DOWN || wk->kind != CC_DEV || wv->kind != CC_DEV) return 0;
    const size_t plane = (size_t)p->cap * 1024, base = (size_t)layer * span;
    if (wk->bytes < plane || wv->bytes < plane || k->bytes < plane || v->bytes < plane) return 0;
    if (span && (!tags || tags->kind != CC_DEV || base + span > tags->bytes / sizeof(uint2) ||
                 base + span + p->sel_row > (size_t)p->cap)) return 0;
    uint2 *map = span ? (uint2 *)fpw(tags) + base : nullptr;
    const unsigned blocks = (p->sel_row - 1 + 3) / 4;
    coli_launch(cc_kv_dense_k, blocks, 128, 0, c->stream, (uint4 *)fpw(wk), (uint4 *)fpw(wv),
                (const uint4 *)fp(k), (const uint4 *)fp(v), (const CcS1Step *)fp(step),
                map, p->cap, p->sel_row + (int)base, span);
    return launched(c, "stage dense KV");
}
static int cc_kv_cache(CcBuf *wk, CcBuf *wv, CcBuf *k, CcBuf *v, CcBuf *sel, const CcAttn *p,
                       CcBuf *tags, int layer, int span) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !wk || !wv || !k || !v || !sel || !tags || !p || p->S != 1 || p->hd != 256 ||
        p->KVH != 2 || p->cap <= 0 || p->k_off || p->v_off || p->sel_off || p->sel_row < 2 ||
        layer < 0 || span <= 0 || (span & (span - 1)) || tags->kind != CC_DEV || sel->kind != CC_DEV ||
        k->kind != CC_DOWN || v->kind != CC_DOWN || wk->kind != CC_DEV || wv->kind != CC_DEV) return 0;
    const size_t plane = (size_t)p->cap * 1024, base = (size_t)layer * span;
    if (wk->bytes < plane || wv->bytes < plane || k->bytes < plane || v->bytes < plane ||
        sel->bytes < (size_t)p->sel_row * 4 || (base + span) > tags->bytes / sizeof(uint2) ||
        base + span + p->sel_row > (size_t)p->cap) return 0;
    const unsigned blocks = (p->sel_row - 1 + 3) / 4;
    uint2 *map = (uint2 *)fpw(tags) + base;
    const int start = p->sel_row + (int)base;
    coli_launch(cc_kv_gather_k, blocks, 128, 0, c->stream, (uint4 *)fpw(wk), (uint4 *)fpw(wv),
                (const uint4 *)fp(k), (const uint4 *)fp(v), (const int *)fp(sel), map, p->cap, start, span - 1);
    if (!launched(c, "gather cached KV")) return 0;
    coli_launch(cc_kv_retain_k, blocks, 128, 0, c->stream, (uint4 *)fpw(wk), (uint4 *)fpw(wv),
                (int *)fpw(sel), map, p->cap, start, span - 1);
    return launched(c, "publish cached KV");
}
static int cc_kv_select(CcBuf *wk, CcBuf *wv, CcBuf *k, CcBuf *v, CcBuf *sel, const CcAttn *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !wk || !wv || !k || !v || !sel || !p || p->S != 1 || p->hd != 256 ||
        p->KVH <= 0 || p->cap <= 0 || p->k_off || p->v_off || p->sel_off || p->sel_row < 2 ||
        k->kind != CC_DOWN || v->kind != CC_DOWN || wk->kind != CC_DEV || wv->kind != CC_DEV) return -1;
    const size_t plane = (size_t)p->KVH * p->cap * 256 * 2;
    if (wk->bytes < plane || wv->bytes < plane || k->bytes < plane || v->bytes < plane ||
        sel->bytes < (size_t)p->sel_row * 4) return -1;
    coli_launch(cc_kv_select_k, dim3((p->sel_row - 1 + 3) / 4, p->KVH), 128, 0, c->stream,
                (uint4 *)fpw(wk), (uint4 *)fpw(wv), (const uint4 *)fp(k), (const uint4 *)fp(v),
                (const int *)fp(sel), p->cap);
    return launched(c, "stage selected KV");
}
static int cc_s1_attn(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, CcBuf *step,
                      const CcAttn *p, int kvh, int attn_mode, int attn_nb) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !q || !kc || !vc || !o || !step || !p || p->S < 1 || p->H < 1 || p->KVH < 1 ||
        p->H % p->KVH || p->hd < 1 || p->hd > 256 || step->bytes < sizeof(CcS1Step)) return 0;
    if (p->has_gate && !gate) return 0;
    if (p->sel_row > 0 && !sel) return 0;
    const CcS1Step *sp = (const CcS1Step *)fp(step);
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (kvh) return cc_s1_attn_t<__half>(c, q, kc, vc, o, gate, sel, sp, p, attn_mode, attn_nb);
#else
    if (kvh) return 0;
#endif
    return cc_s1_attn_t<float>(c, q, kc, vc, o, gate, sel, sp, p, attn_mode, attn_nb);
}
static int cc_moe_stage_step_meta_op(CcBuf *step) {
    CcCtx *c = cur();
    if (!c || !c->up) return 0;
    const CcS1Step *sp = step ? (const CcS1Step *)step->d : nullptr;
    return coli_cuda_moe_stage_step_meta(c->device, sp);
}

/* Allocate scratch before capture. A graph may keep its addresses, so
 * include them in the key used to decide whether it can be replayed. */
static int cc_s1_prewarm_op(int max_S, int H, int hd, int max_nb, size_t pf_bytes, size_t xq_bytes) {
    CcCtx *c = live();
    if (!c || c->capturing) return 0;
    if (max_S > 0 && H > 0 && hd > 0 && max_nb > 0) {
        const size_t need = (size_t)max_S * H * max_nb * (hd + 2) * sizeof(float);
        (void)cc_adec_grow(c, need, 0, "s1 prewarm adec");
    }
    {
        const size_t pneed = (size_t)(216 + 1) * (sizeof(float) + sizeof(int) + sizeof(float)) + 64;
        if (!c->pick_buf || c->pick_bytes < pneed) {
            void *nbuf = nullptr;
            if (cudaMalloc(&nbuf, pneed) == cudaSuccess) {
                if (c->pick_buf) cudaFree(c->pick_buf);
                c->pick_buf = nbuf; c->pick_bytes = pneed;
            } else (void)cudaGetLastError();
        }
    }
    if (cc_ensure_sh_stream(c)) (void)coli_cuda_s1_prewarm(c->device, (void *)c->st_sh, 0, xq_bytes);
    return coli_cuda_s1_prewarm(c->device, (void *)c->stream, pf_bytes, xq_bytes);
}
static uint64_t cc_s1_scratch_hash_op(void) {
    CcCtx *c = cur();
    if (!c || !c->up) return 0ull;
    uint64_t h = coli_cuda_s1_scratch_hash(c->device, (void *)c->stream);
    if (c->sh_ok) {
        h ^= coli_cuda_s1_scratch_hash(c->device, (void *)c->st_sh);
        h *= 1099511628211ull;
    }
    auto mix = [](uint64_t a, uint64_t v) -> uint64_t { a ^= v; return a * 1099511628211ull; };
    h = mix(h, (uint64_t)(uintptr_t)c->adec);
    h = mix(h, (uint64_t)c->adec_bytes);
    h = mix(h, (uint64_t)(uintptr_t)c->pick_buf);
    h = mix(h, (uint64_t)c->pick_bytes);
    return h;
}
