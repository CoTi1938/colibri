/* q38_flash_layers.h -- Layer state and operations for qwen38_flash_cuda.h.
 *
 * The tier owns w->gpu. The chain uploads the matrices the tier left out
 * and owns those copies (w->cc). A view into the expert arena borrows
 * storage. Its lifetime ends before the tier can reuse the same bytes. */

/* A weight's device copy: the tier's (w->gpu) or the chain's own (w->cc, made here from
 * the trunk's int8 rows, a GGUF's blocks, else the BF16/F32 rows as f32). NULL: nothing to
 * upload, or the device refused. */
static ColiCudaTensor *q38fx_t(Q38FlashChain *ch, Q38Weight *w) {
    if (!w) return NULL;
    if (w->gpu) {
        int d = -1;
        ColiCudaTensor *t = qt_dense_tensor(w->gpu - 1, &d);
        if (t && d == ch->dev) return t;
        if (t) return NULL;   /* on another card: the chain does not span cards */
    }
    if (w->cc) return (ColiCudaTensor *)w->cc;
    ColiCudaTensor *t = NULL;
    const int gf = q38_cuda_gq_fmt(w);
    if (w->q8 && w->q8sc) {
        if (!coli_cuda_tensor_upload(&t, w->q8, w->q8sc, 1, w->cols, w->rows, ch->dev)) return NULL;
    } else if (gf) {   /* a GGUF's blocks the placer did not take (below the trunk's floor): the file's rows */
        uint8_t *rows = NULL;
        if (gq_r16_base(w->gq_type) >= 0) {
            if (!(rows = (uint8_t *)malloc((size_t)w->rows * gq_row_bytes(gf - 100, w->cols)))) return NULL;
            gq_r16_unpack(w->gq_type, rows, (const uint8_t *)w->data, w->rows, w->cols);
        }
        int ok = coli_cuda_tensor_upload(&t, rows ? (const void *)rows : w->data, NULL, gf, w->cols, w->rows, ch->dev);
        free(rows);
        if (!ok) return NULL;
    } else if (w->data && (w->kind == Q38_WEIGHT_F32 || w->kind == Q38_WEIGHT_BF16)) {
        size_t n = (size_t)w->rows * w->cols;
        float *f = NULL, *ones = falloc(w->rows);
        for (int o = 0; o < w->rows; o++) ones[o] = 1.f;
        if (w->kind == Q38_WEIGHT_BF16) {
            f = falloc((int64_t)n);
            const uint16_t *src = (const uint16_t *)w->data;
            for (size_t i = 0; i < n; i++) f[i] = bf16_to_f32(src[i]);
        }
        int ok = coli_cuda_tensor_upload(&t, f ? f : (const float *)w->data, ones, 0, w->cols, w->rows, ch->dev);
        free(f); free(ones);
        if (!ok) return NULL;
    } else return NULL;
    w->cc = t;
    return t;
}
/* f32 rows [O x I] as a resident fmt 0 tensor (unit scales: the kernel reads none) */
static ColiCudaTensor *q38fx_f32_rows(int dev, const float *w, int I, int O) {
    ColiCudaTensor *t = NULL;
    float *ones = falloc(O);
    for (int o = 0; o < O; o++) ones[o] = 1.f;
    int ok = coli_cuda_tensor_upload(&t, w, ones, 0, I, O, dev);
    free(ones);
    return ok ? t : NULL;
}
#define Q38FX_MATS 24
static int q38fx_mats(Model *m, int i, Q38Weight **w, const char **nm) {
    Cfg *c = &m->c; Layer *l = &m->L[i]; int n = 0;
    Q38Weight *all[] = {&l->attn_gr.down, &l->attn_gr.up, &l->attn_gr.inject, &l->mlp_gr.down, &l->mlp_gr.up,
                        &l->mlp_gr.inject, &l->router, &l->sh_g, &l->sh_u, &l->sh_d};
    static const char *names[] = {"hcad", "hcau", "hcai", "hcmd", "hcmu", "hcmi", "router", "shg", "shu", "shd"};
    for (size_t k = 0; k < sizeof all / sizeof *all; k++) { nm[n] = names[k]; w[n++] = all[k]; }
    if (q38fx_attn_at(c, i)) { nm[n] = "attnq"; w[n++] = &l->q; nm[n] = "attnk"; w[n++] = &l->k; nm[n] = "attnv"; w[n++] = &l->v;
                         nm[n] = "attno"; w[n++] = &l->o; nm[n] = "qsaidx"; w[n++] = &l->idx_qk; }
    else { nm[n] = "dnqkv"; w[n++] = &l->dn_qkv; nm[n] = "dnz"; w[n++] = &l->dn_z; nm[n] = "dnb"; w[n++] = &l->dn_b;
           nm[n] = "dna"; w[n++] = &l->dn_a; nm[n] = "dnout"; w[n++] = &l->dn_out; }
    if (i == c->ple_layer) { nm[n] = "plekey"; w[n++] = &l->ple_key; nm[n] = "plevalue"; w[n++] = &l->ple_value; }
    return n;
}
/* The device memory the chain takes after the tier sized its experts, which q38_tier_start
 * offers the placer as a component of its own ("chain", q38_tier_offer_chain) so the expert
 * budget leaves it, a GGUF's arena and the FP8 tier's promotions alike: the
 * K/V, index-key and pooled-key mirrors at the context's capacity, the DeltaNet state and a
 * verify's copy of it, a chunk's scratch (q38fx_bufs) and the read-backs, and the matrices
 * the chain uploads itself (those the trunk's table does not offer: below its floor), a
 * quarter more. Measured on Qwen3.8 IQ2_XS: the arena took the whole budget and the chain
 * found no room for its 256 rows. */
/* an expert's place in the host pool and the stagings (gate, up and down each from a 256-byte
 * boundary), from the GGUF's tensors (before the tier knows them); 0: not a GGUF */
#define Q38FX_PAD(b) (((size_t)(b) + 255) / 256 * 256)
/* a prompt chunk's staging of a layer's pooled experts, bytes at most: 512 MiB of the chain's reserve
 * and what the expert budget gives it past them (qt_reserve_stage); COLI_CUDA_CHAIN_PROMPT_STAGE_MB
 * sets it, none from the budget then */
static size_t q38fx_stage_mb_env(void) {
    static long v = -1;
    if (v < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PROMPT_STAGE_MB"); v = e && atol(e) > 0 ? atol(e) : 0; }
    return (size_t)v << 20;
}
#define Q38FX_PROMPT_STAGE (q38fx_stage_mb_env() ? q38fx_stage_mb_env() : g_q38fx_mapped_stage ? g_q38fx_mapped_stage : \
                            (size_t)(g_q38fx_compact ? Q38FX_SHORT_STAGE_MIB : 512) << 20)
static size_t q38fx_gguf_stride(Model *m) {
    Cfg *c = &m->c; size_t st = 0;
    if (!g_q38_gguf || c->experts <= 0) return 0;
    for (int i = 0; i < c->layers; i++) {
        const gguf_tensor *t[3]; q38_gg_expert_tensors(m, i, t);
        size_t gb = (size_t)gq_row_bytes(t[0]->type, c->hidden) * c->inter, db = (size_t)gq_row_bytes(t[2]->type, c->inter) * c->hidden;
        size_t b = 2 * Q38FX_PAD(gb) + Q38FX_PAD(db);
        if (b > st) st = b;
    }
    return st;
}
static size_t q38fx_prompt_stage_bytes(Model *m) {
    size_t st = q38fx_gguf_stride(m);
    if (!st) return 0;
    size_t n = Q38FX_PROMPT_STAGE / st;
    if (n > (size_t)m->c.experts) n = (size_t)m->c.experts;
    return n * st;
}
/* The MTP head's routed experts on the card in Q2_0 (q38fx_head_card), COLI_CUDA_CHAIN_MTP_CARD=0
 * off: the head's file has them in Q8_0 (2.49 GiB for Qwen3.8's 512), and a draft's ten from RAM
 * kept the card waiting 1.9 ms for the CPU (an i5-13500, 16 threads) against 0.6 ms of the
 * head's own work. A draft is only a guess the verify judges: its experts' precision moves how
 * often a draft passes, never the text. Gate, up and down at 0, Q38FX_PAD(gate), twice that. */
static int q38fx_head_card_on(Model *m) {
    const char *e = getenv("COLI_CUDA_CHAIN_MTP_CARD");
    if ((e && *e == '0') || !q38fx_mtp_planned(m) || !g_q38_gguf || m->c.experts <= 0 || m->c.hidden % 64 || m->c.inter % 64 ||
        !cc_moe_block_type(GQ_Q2_0))
        return 0;
    const gguf_tensor *g[3]; q38_gg_expert_tensors(m, m->c.layers, g);
    for (int q = 0; q < 3; q++) if (!g[q] || !gq_has_int(g[q]->type)) return 0;
    return 1;
}
static size_t q38fx_head_card_stride(const Cfg *c) {
    return 2 * Q38FX_PAD(gq_row_bytes(GQ_Q2_0, c->hidden) * c->inter) + Q38FX_PAD(gq_row_bytes(GQ_Q2_0, c->inter) * c->hidden);
}
/* the K/V mirrors in float16: the rows rounded to it (q38_kv16) and a backend that reads such a
 * cache (cc_attn_h); a mirror holds their values exactly, in half the device memory */
static int q38fx_kvh(void) { return q38_kv16() && cc_kvh_ready(); }
static size_t q38fx_pad256(size_t b) { return (b + 255u) & ~(size_t)255u; }
static int q38fx_ws_arena_on(void) { const char *e = getenv("COLI_CUDA_CHAIN_WS_ARENA"); return !(e && *e == '0'); }
static int q38fx_dn_arena_on(void) { const char *e = getenv("COLI_CUDA_CHAIN_DN_ARENA"); return !(e && *e == '0'); }
static int q38fx_stage_reuse_on(void) { const char *e = getenv("COLI_CUDA_CHAIN_STAGE_REUSE"); return !(e && *e == '0'); }
static int q38fx_kv_lazy_on(void) { const char *e = getenv("COLI_CUDA_CHAIN_KV_LAZY"); return !(e && *e == '0'); }
static int q38fx_pool_d2h_on(void) { const char *e = getenv("COLI_CUDA_CHAIN_POOL_D2H"); return !(e && *e == '0'); }
static int q38fx_promo_shield_on(void) { const char *e = getenv("COLI_CUDA_CHAIN_PROMO_SHIELD"); return !(e && *e == '0'); }
static int q38fx_settle_fused_on(void) { const char *e = getenv("COLI_CUDA_CHAIN_SETTLE_FUSED"); return !(e && *e == '0'); }
static int q38fx_promote_min(void) { const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE_MIN"); int v = e && *e ? atoi(e) : 2; return v < 0 ? 0 : v; }
static int q38fx_promote_dec(void) { const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE_DEC"); int v = e && *e ? atoi(e) : 8; return v < 0 ? 0 : v; }
static int q38fx_rows_stage_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_ROWS_STAGE"); on = !(e && *e == '0'); }
    return on;
}
static int q38fx_pd_probe_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PD_PROBE"); on = e && *e == '1'; }
    return on;
}
static int q38fx_stage_async_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_STAGE_ASYNC"); on = !(e && *e == '0'); }
    return on;
}
static int q38fx_lookahead_top2_on(void) {
    const char *e = getenv("COLI_CUDA_LOOKAHEAD_TOP2");
    return e && *e == '1';
}
static int q38fx_embed_pinned_on(const Model *m) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_EMBED_PINNED"); on = !(e && *e == '0'); }
    const Q38FlashChain *ch = m ? (const Q38FlashChain *)m->flash_chain : NULL;
    return on && ch && ch->ok && !ch->failed && !m->mux_rows;
}
static int q38fx_ple_direct_able(const Model *m) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_PLE_DIRECT"); on = !(e && *e == '0'); }
    return on && m && m->ple_gg && m->ple_gg->type == GQ_IQ4_NL && m->c.ngram_heads > 0 && m->c.ngram_head_dim > 0 &&
           m->c.ngram_head_dim % 32 == 0 && !m->mux_rows;
}
/* Keep the whole attention chunk and its selected indices. Only the
 * temporary two score planes need space for the current query batch. */
static int q38fx_score_slicing(const Cfg *c) {
    if (!g_q38_gguf || c->idx_dim != 128 || c->idx_ratio != 4 ||
        c->idx_budget != 2048 || c->idx_qheads != 4 || g_q38_mux_slots > 1 ||
        !q38fx_ws_arena_on() || !cc_slice_ready() || !q38_cuda_auto()) return 0;
    const ColiCudaChainOps *ops = cc_ops();
    return ops && ops->size >= offsetof(ColiCudaChainOps, sole_device_capability) + sizeof ops->sole_device_capability &&
           ops->sole_device_capability && q38_cuda_hcm(ops->sole_device_capability() / 10);
}
static size_t q38fx_score_rows(const Cfg *c, size_t rows, size_t nb) {
    return rows > 512 && nb >= 32768 && q38fx_score_slicing(c) ? 512 : rows;
}
/* a row's CC_DEV floats in the chain's buffers (q38fx_bufs), positions up to cap */
static size_t q38fx_row_floats_for(const Cfg *c, size_t cap, size_t rows, size_t bound) {
    size_t W = c->hc_width, H = c->hidden, QH = c->q_heads, D = c->head_dim, V = (size_t)c->dn_vheads * c->dn_vdim, E = c->experts;
    size_t SI = c->shared_inter, ipw = (size_t)(c->idx_qheads + 1) * c->idx_dim, Ep = (size_t)c->ngram_heads * c->ngram_head_dim;
    size_t kvo = (size_t)c->kv_heads * c->head_dim, nb = cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1;
    if (Ep < 1) Ep = 1;
    if (!q38fx_ws_arena_on()) {
        return 5 * W + c->hc_rank + 4 * H + 2 * (size_t)c->hc_count + 3 * QH * D + 2 * kvo + ipw + 2 * nb + (size_t)q38fx_selrow(c) +
               2 * (size_t)c->dn_conv_dim + 2 * V + 2 * (size_t)c->dn_vheads + E + 3 * SI + Ep + 1;
    }
    size_t keep = 2 * W + 3 * H + 2 * (size_t)c->hc_count + 1;   /* hyper, hn, mixed, blk, ds, inj_a, inj_m, sgd */
    size_t f_mix = (size_t)c->hc_rank + W;
    const size_t nr = rows ? rows : 1, sr = bound ? bound : q38fx_score_rows(c, nr, nb);
    size_t f_attn = 3 * QH * D + 2 * kvo + ipw + (2 * nb * sr + nr - 1) / nr + (size_t)q38fx_selrow(c);
    size_t f_dn = 2 * (size_t)c->dn_conv_dim + 2 * V + 2 * (size_t)c->dn_vheads;
    size_t f_ple = c->ple_layer >= 0 ? Ep + 3 * W + H : Ep;
    size_t f_sh = E + 3 * SI;
    size_t mx = f_mix;
    if (f_attn > mx) mx = f_attn;
    if (f_dn > mx) mx = f_dn;
    if (f_ple > mx) mx = f_ple;
    if (f_sh > mx) mx = f_sh;
    return keep + mx;
}
static size_t q38fx_row_floats(const Cfg *c, size_t cap, size_t rows) {
    return q38fx_row_floats_for(c, cap, rows, 0);
}
/* When a split would miss experts, keep the query chunk intact and
 * reuse only the two temporary score planes more often. Account for
 * all other users of the workspace before spending the difference. */
static size_t q38fx_score_credit(const Cfg *c, size_t cap, size_t rows) {
    if (rows != 2048 || !q38fx_score_slicing(c) || cap <= 8192) return 0;
    const size_t normal = q38fx_row_floats(c, cap, rows);
    const size_t narrow = q38fx_row_floats_for(c, cap, rows, 256);
    if (normal <= narrow) return 0;
    const size_t delta = (normal - narrow) * rows * 4;
    const size_t pad = 2 * (size_t)Q38_SPEC_ROWS * c->hc_width * 4 + 65536;
    return delta > pad ? (delta - pad) & ~(size_t)255 : 0;
}
#define Q38FX_KV_BASE_CAP 4352
static int q38fx_arena_loan_planned(const Model *m) {
    if (!m || !q38fx_arena_loan_on() || m->c.experts <= 0 || q38fx_mtp_planned((Model *)m) > 0 || g_q38_mux_slots > 1) return 0;
    const char *ep = getenv("COLI_CUDA_CHAIN_POOL");
    if (ep && *ep == '0') return 0;
    const char *epr = getenv("COLI_CUDA_CHAIN_PROMOTE");
    if (epr && *epr && atoi(epr) <= 0) return 0;
    const char *egb = getenv("COLI_CUDA_CHAIN_POOL_GB");
    if (egb && *egb) return 0;
    return cc_slice_ready() && cc_wrap_dev_ready();
}
/* The MIX/attention/DeltaNet/PLE slices are dead by the time the routed
 * products start. Router logits and shared-expert temporaries can still be
 * live on a second stream, so leave that entire prefix to them. Require
 * the PLE layout alone to cover both uses. The choice is independent of KV
 * growth and is identical when planning the tier and binding its buffers. */
static size_t q38fx_moe_ws_offset(const Cfg *c, size_t r) {
    if (!c || (r != 2048 && !(g_q38fx_compact && r == Q38FX_SHORT_ROWS)) || c->layers != Q38_LAYERS || c->hc_width != 10240 || c->hc_count != 4 ||
        !q38_cuda_experts(c->hidden, c->inter, c->topk, c->experts) || c->shared_inter != 640 ||
        c->ple_layer < 0 || c->ple_layer >= c->layers || c->ngram_heads <= 0 || c->ngram_heads > 64 ||
        c->ngram_head_dim <= 0 || c->ngram_head_dim > 512) return 0;
    const size_t f = sizeof(float);
    const size_t off = q38fx_pad256(r * c->experts * f) + 3 * q38fx_pad256(r * c->shared_inter * f);
    const size_t ple = r * f * ((size_t)c->ngram_heads * c->ngram_head_dim + 3 * c->hc_width + c->hidden);
    const size_t bytes = cc_moe_hid_floats((int)r, c->topk, c->hidden, c->inter, c->experts) * f;
    return off <= ple && bytes <= ple - off ? off : 0;
}
static size_t q38fx_moe_ws_plan(const Model *m, size_t r) {
    if (!q38fx_ws_arena_on() || !cc_dev_addr_ready() || !q38fx_arena_loan_planned(m) ||
        !g_q38_gguf || !q38_cuda_option("COLI_CUDA_Q38_MOE_WS", q38_cuda_auto())) return 0;
    return q38fx_moe_ws_offset(&m->c, r);
}
static int q38fx_in_ws(const Q38FlashChain *ch, const CcBuf *buf) {
    if (!ch->ws_arena || !buf || !cc_dev_addr_ready()) return 0;
    const uintptr_t base = (uintptr_t)cc_dev_addr(ch->ws_arena);
    const uintptr_t addr = (uintptr_t)cc_dev_addr(buf);
    return base && addr >= base && addr - base < cc_bytes(ch->ws_arena);
}

/* The mixer reads the normalized residual beside low and mix. Its
 * products retire before attention, DeltaNet, PLE or MoE reuses this
 * space. The shared-expert prefix can be live on the other stream. */
static int q38fx_norm_room(const Q38FlashChain *ch, int rows, size_t ws, size_t mix, size_t shared, size_t norm) {
    return ((rows == 2048 && (ch->fixed_table || ch->score_credit)) ||
            (g_q38fx_compact && rows == Q38FX_SHORT_ROWS)) && ch->ar_pinned && ch->q38_auto &&
           !ch->verify_store && !ch->verify_active && !ch->lane_cur && !ch->mtp_on &&
           !ch->mx_rows && cc_dev_addr_ready() && norm && norm <= ws && !(norm & 255) &&
           mix <= ws - norm && shared <= ws - norm;
}
/* A grouped prompt can park the workspace slice while using a larger
 * expert-arena loan. All descriptors must be safe to drop independently. */
static void q38fx_moe_ws_drop(Q38FlashChain *ch) {
    if (q38fx_in_ws(ch, ch->hn)) {
        cc_free(ch->hn);
        ch->hn = NULL;
    }
    if (q38fx_in_ws(ch, ch->dm_hid_base)) {
        cc_free(ch->dm_hid_base);
        ch->dm_hid_base = NULL;
    }
    if (q38fx_in_ws(ch, ch->dm_hid)) {
        cc_free(ch->dm_hid);
        ch->dm_hid = NULL;
    }
}
static size_t q38fx_reserve_bytes_impl(Model *m, int loan) {
    Cfg *c = &m->c; int L = c->layers, n_attn = 0, head = q38fx_mtp_planned(m);
    for (int i = 0; i < L; i++) n_attn += c->is_attn[i] != 0;
    n_attn += head;   /* the head's K/V mirror */
    int ctx = m->kv_cap > 0 ? m->kv_cap : m->max_t > 0 ? m->max_t : qwen38_max_ctx();   /* the Vulkan chain plans the same context */
    if (c->max_positions > 0 && ctx > c->max_positions) ctx = c->max_positions;
    size_t F = 4, cap = (size_t)(ctx > 0 ? ctx : 1), kvo = (size_t)c->kv_heads * c->head_dim, idx = (size_t)c->idx_dim;
    size_t kv_cap0 = (loan && cap > Q38FX_KV_BASE_CAP) ? (size_t)Q38FX_KV_BASE_CAP : cap;
    size_t nb0 = kv_cap0 / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1, b = 0;
    b += (size_t)n_attn * (2 * kvo * kv_cap0 * (q38fx_kvh() ? 2 : F) + (idx * kv_cap0 + idx * nb0) * F);
    b += (size_t)(L + head - n_attn) * 2 * ((size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim + (size_t)c->dn_conv_dim * (c->dn_convk - 1)) * F;
    size_t W = c->hc_width, H = c->hidden, E = c->experts;
    const size_t rows = (size_t)q38fx_rows_env();
    if (!q38_cuda_dn_flow() && L + head > n_attn && c->dn_kdim == 128 && c->dn_vdim == 128)
        b += q38_cuda_dntc_scratch(rows, c->dn_vheads, c->dn_kheads);
    b += rows * q38fx_row_floats(c, cap, rows) * F + (size_t)Q38_SPEC_ROWS * (size_t)c->vocab * F;
    if (c->ple_layer >= 0) b += 2 * (size_t)Q38_SPEC_ROWS * W * F;   /* gseg, nseg */
    /* a verify's copies of the DeltaNet state and rings (q38fx_spec_slots), the routed experts'
     * scratch for a prompt chunk (q38fx_dm_begin: their hidden rows, the sum, the routes), and a
     * segment's streams of a prompt run layer by layer: past the estimate, 2048-row chunks left
     * the chain short of the copies, and every verify went to the CPU (Qwen3.8-Flash-Next IQ2_XS,
     * RTX PRO 4000: 3.21 GiB kept, 3.34-3.51 used, decode 43.6 -> 20.4 tok/s) */
    {
        size_t R = (size_t)q38fx_rows_env(), K = (size_t)c->topk;
        size_t nsnap = loan ? 0 : (q38fx_dn_arena_on() && Q38_SPEC_SNAPS > 1 ? (size_t)(Q38_SPEC_SNAPS - 1) : (size_t)Q38_SPEC_SNAPS);
        b += nsnap * (L + head - n_attn) *
             ((size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim + (size_t)c->dn_conv_dim * (c->dn_convk - 1)) * F;
        int lm_r = q38fx_lm_rows();
        if (ctx > 0 && lm_r > ctx) lm_r = ctx;
        if (lm_r < (int)R) lm_r = (int)R;
        if (E > 0) {
            b += (R * H + 2 * (size_t)L * R * K) * F;
            /* Keep headroom for graph instantiation as the expert tier grows. */
            b += q38fx_moe_ws_plan(m, R) ? ((size_t)64 << 20) :
                 cc_moe_hid_floats((int)R, (int)K, (int)H, c->inter, (int)E) * F;
        }
        if (!loan && q38fx_layer_major()) b += (size_t)lm_r * W * F;
        if (!loan && q38fx_layer_major() && E > 0) {   /* a group of chunks' rows (q38fx_moe_group_rows): as many as dm_hid holds with 512 of down's outputs */
            size_t hc = c->hidden < 512 ? (size_t)c->hidden : 512, G = R * ((size_t)c->inter + H) / ((size_t)c->inter + hc);
            if (G > (size_t)lm_r) G = (size_t)lm_r;
            b += G * (2 * H + (size_t)c->hc_count + 2 * K) * F;
        }
    }
    for (int i = 0; i < L + head; i++) {   /* the matrices the trunk's table does not offer: the chain's own copies */
        Q38Weight *w[Q38FX_MATS]; const char *nm[Q38FX_MATS]; int n = q38fx_mats(m, i, w, nm);
        for (int k = 0; k < n; k++) {
            int offered = 0;
            for (int j = 0; j < g_trunk_n && !offered; j++) offered = g_trunk[j].w == w[k] && !g_trunk[j].cpu_only;
            if (offered) continue;
            int gf = q38_cuda_gq_fmt(w[k]);
            const int ple16 = (!strcmp(nm[k], "plekey") || !strcmp(nm[k], "plevalue")) && w[k]->kind == Q38_WEIGHT_BF16;   /* q38fx_tb */
            b += gf ? (size_t)w[k]->rows * (((size_t)gq_row_bytes(gf - 100, w[k]->cols) + 3) / 4 * 4)
                    : (size_t)w[k]->rows * w[k]->cols * (ple16 ? 2 : 4);   /* a small BF16/F32 matrix goes up as f32 */
        }
        b += H * F;   /* the shared expert's gate row */
    }
    if (head) {   /* the head's own: fc_embedding, fc_hidden, the mixer's pair */
        Q38Weight *hw[] = {&m->mtp_fc_emb, &m->mtp_fc_hid, &m->mtp_mixer.down, &m->mtp_mixer.up};
        for (size_t k = 0; k < sizeof hw / sizeof *hw; k++) {
            int offered = 0;
            for (int j = 0; j < g_trunk_n && !offered; j++) offered = g_trunk[j].w == hw[k] && !g_trunk[j].cpu_only;
            if (!offered) b += (size_t)hw[k]->rows * hw[k]->cols * 4;
        }
    }
    if (head && q38fx_head_card_on(m)) b += (size_t)c->experts * q38fx_head_card_stride(c);   /* the head's experts in Q2_0 */
    /* a sixteenth more: the chain's buffers came to 3.92 GiB against 4.31 estimated (Qwen3.8 IQ2_XS, 65536 positions) */
    return b + b / 16 + q38fx_prompt_stage_bytes(m);
}
static size_t q38fx_reserve_bytes_ex(Model *m, size_t *loan_out) {
    const int loan = q38fx_arena_loan_planned(m);
    const size_t rb = q38fx_reserve_bytes_impl(m, loan);
    if (loan_out) {
        if (loan) {
            const size_t rb0 = q38fx_reserve_bytes_impl(m, 0);
            *loan_out = rb0 > rb ? rb0 - rb : 0;
        } else {
            *loan_out = 0;
        }
    }
    return rb;
}
static size_t q38fx_reserve_bytes(Model *m) { return q38fx_reserve_bytes_ex(m, NULL); }
static void q38fx_ret_free(Q38FlashChain *ch);
static void q38fx_slru_free(Q38FlashChain *ch);
static size_t q38fx_dn_slot_bytes(const Cfg *c);

/* A prefill and a multi-snapshot verification use the same lane at
 * different times. Slot zero also holds answer boundaries and stays
 * independent. The other slots last until commit or rollback. A full
 * layout swaps each prefill view for a disjoint Q38_SPEC_ROWS slice
 * above the recurrent slots. A compact layout lends those views only
 * to single-row decode. Input/output buffers, route strides and state
 * that survive a frame do not move. */
#ifndef COLI_Q38_VERIFY_SPACE_H
#define COLI_Q38_VERIFY_SPACE_H
#define Q38_VERIFY_VIEWS(X) \
    X(hyper, r*W) \
    X(hn, r*W) \
    X(low, r*c->hc_rank) \
    X(mix, r*W) \
    X(q, r*2*Q) \
    X(k, r*KV) \
    X(v, r*KV) \
    X(ip, r*ip) \
    X(ctx, r*Q) \
    X(qsc, r*2*(size_t)nbmax) \
    X(sel, r*q38fx_selrow(c)) \
    X(qkv, r*c->dn_conv_dim) \
    X(z, r*V) \
    X(ab, 2*(size_t)rows*c->dn_vheads) \
    X(cv, r*c->dn_conv_dim) \
    X(dny, r*V) \
    X(embd, r*c->ngram_heads*c->ngram_head_dim) \
    X(keys, r*W) \
    X(val, r*H) \
    X(gated, r*W) \
    X(normv, r*W) \
    X(gseg, r*W) \
    X(nseg, r*W) \
    X(lg, r*c->experts) \
    X(gs, r*c->shared_inter) \
    X(us, r*c->shared_inter) \
    X(hs, r*c->shared_inter) \
    X(dm_hid, cc_moe_hid_floats(Q38_SPEC_ROWS, c->topk, c->hidden, c->inter, c->experts))

static void q38fx_verify_swap(Q38FlashChain *ch) {
#define Q38_SW(f, sz) do { CcBuf *old = ch->f; ch->f = ch->verify_views.f; ch->verify_views.f = old; } while (0);
    Q38_VERIFY_VIEWS(Q38_SW)
#undef Q38_SW
    ch->verify_active ^= 1;
}
static size_t q38fx_verify_rows(const Q38FlashChain *ch) {
    return ch->verify_active ? Q38_SPEC_ROWS : (size_t)ch->rows;
}
static void q38fx_verify_end(Q38FlashChain *ch) {
    if (!ch->verify_active) return;
    if (ch->wide_stage && ch->dec_stage == ch->wide_stage) ch->dec_stage = ch->dm_stage;
    q38fx_verify_swap(ch);
}
static void q38fx_verify_drop(Q38FlashChain *ch) {
    q38fx_verify_end(ch);
#define Q38_DROP_V(f, sz) cc_free(ch->verify_views.f); ch->verify_views.f = NULL;
    Q38_VERIFY_VIEWS(Q38_DROP_V)
#undef Q38_DROP_V
    cc_free(ch->verify_store); ch->verify_store = NULL;
}
static int q38fx_verify_propose(const Q38FlashChain *ch, Model *m, int rows) {
    return !ch->lane_cur && rows == 2048 && !ch->verify_store && !ch->ws_arena &&
           !ch->hyper && !ch->hn && !ch->mtp_on && !ch->mx_rows && ch->snap_slots == 1 &&
           q38_cuda_option("COLI_CUDA_Q38_SNAP_REUSE", ch->q38_auto) && q38fx_dn_arena_on() &&
           ch->dn_base_arena && ch->dn_snap_arena[0] && q38fx_moe_ws_plan(m, (size_t)rows);
}
/* The old stage stays valid until all views of the replacement exist.
 * A short KV window may be smaller than that temporary overlap. In
 * that case check the actual free bytes and leave at least one window
 * or the shared KV graph margin free, whichever is larger. */
static int q38fx_join_room(const Q38FlashChain *ch, size_t window, size_t stage, size_t workspace) {
    if (stage > SIZE_MAX - workspace) return 0;
    if (window >= stage) return 1;
    const size_t margin = (size_t)192 << 20;
    const size_t keep = window > margin ? window : margin;
    size_t free_bytes, total;
    return coli_cuda_mem_info(ch->dev, &free_bytes, &total) && free_bytes >= stage + workspace &&
           free_bytes - stage - workspace >= keep;
}
/* Calculate sizes before allocation. The signed state dimensions have
 * already been validated by q38fx_setup, and one slot was allocated. */
static int q38fx_verify_pack(Q38FlashChain *ch, const Cfg *c, int rows, int nbmax, size_t ws, int borrow_norm, size_t initial) {
    const size_t r = Q38_SPEC_ROWS, W = c->hc_width, H = c->hidden;
    const size_t Q = (size_t)c->q_heads * c->head_dim, KV = (size_t)c->kv_heads * c->head_dim;
    const size_t ip = ((size_t)c->idx_qheads + 1) * c->idx_dim;
    const size_t V = (size_t)c->dn_vheads * c->dn_vdim;
    const size_t F = sizeof(float), full = q38fx_pad256((size_t)rows * W * F);
    const size_t slot = q38fx_pad256(q38fx_dn_slot_bytes(c));
    if (rows != 2048 || nbmax <= 0 || !ws || (ws & 255) || !slot ||
        ws > SIZE_MAX - 2*full || ch->verify_store || ch->ws_arena || ch->hyper || ch->hn) return 0;
    /* Keep a complete snapshot layout if possible. With fixed weights
     * the prefill normalization may already fit inside the workspace.
     * In this case only compact decode views are needed. */
    const int compact = slot > (ws + 2 * full) / (Q38_SPEC_SNAPS - 1);
    /* An initial joined allocation can keep both ordinary prompt
     * buffers even when the complete speculative layout will not fit.
     * Only the single-row views may then borrow the idle prefix. */
    const int share_norm = compact && borrow_norm;
    if (compact && ((!initial && !share_norm) || (share_norm && ws < full))) return 0;
    const size_t total = ws + (share_norm ? full : 2 * full);
    size_t off = compact ? 0 : slot * (Q38_SPEC_SNAPS-1);
    /* One size in floats per device view. A and B have a full-prompt
     * offset in q38fx_deltanet. Preserve it for both GEMV paths. */
#define Q38_SIZE(f, sz) (sz),
    const size_t sizes[] = { Q38_VERIFY_VIEWS(Q38_SIZE) };
#undef Q38_SIZE
#define Q38_REF(f, sz) &ch->verify_views.f,
    CcBuf **const refs[] = { Q38_VERIFY_VIEWS(Q38_REF) };
#undef Q38_REF
    _Static_assert(sizeof sizes/sizeof *sizes == sizeof refs/sizeof *refs, "verify view count");
    size_t rem = total - off;
    for (size_t j = 0; j < sizeof sizes/sizeof *sizes; ++j) {
        if (!sizes[j] || sizes[j] > rem / F || q38fx_pad256(sizes[j]*F) > rem) return 0;
        rem -= q38fx_pad256(sizes[j]*F);
    }
    if (compact) off = rem;
    /* Co-locate the prompt's transfer buffer and activation store before
     * either has a reader. A single row only needs the compact views at
     * the far end of this store. It can reuse the idle snapshot slots. */
    CcBuf *block = NULL, *prompt = NULL, *extra = NULL, *root = NULL;
    const size_t stage = initial ? initial : ch->dm_stage_size;
    if (initial && (ch->dm_stage || ch->dec_stage || ch->joined_storage ||
                    stage > SIZE_MAX - total || (stage & 255))) return 0;
    const size_t window = (size_t)(nbmax - 1) * 4 * (2048 + 128 * ch->n_attn);
    const int eligible = compact ? (ch->fixed_table || ch->score_credit) && ch->ar_n < Q38_KEYS / 4 :
                         !ch->fixed_table && ch->ar_n < 8 * c->layers * c->topk;
    if (initial || (ch->q38_auto && ch->ar_pinned && !ch->promo_partial && ch->ar_n > 0 && eligible &&
        ch->kvh && c->kv_heads == 2 && c->head_dim == 256 && c->idx_dim == 128 && c->idx_ratio == 4 &&
        q38fx_kv_lazy_on() && q38_cuda_option("COLI_CUDA_Q38_MAPPED_KV", 1) &&
        ch->dm_stage && ch->dm_stage == ch->dec_stage && !ch->dm_stage_saved &&
        !ch->dm_tabb && !ch->pd_stg && !ch->ret_frame_active && !ch->gr_captures &&
        !ch->joined_storage && stage && stage == cc_bytes(ch->dm_stage) && !(stage & 255) &&
        q38fx_join_room(ch, window, stage, total) && cc_finish())) {
        block = cc_buf(stage + total, CC_DEV);
        if (block) {
            prompt = cc_slice(block, 0, stage);
            extra = cc_slice(block, 0, stage + off);
            root = cc_slice(block, stage, total);
            if (!prompt || !extra || !root) {
                cc_free(prompt); cc_free(extra); cc_free(root); cc_free(block);
                prompt = extra = root = block = NULL;
            }
        }
    }
    if (!root && !compact && !initial) root = cc_buf(total, CC_DEV);
    if (!root) return 0;
    ch->verify_store = root;
    ch->ws_arena = cc_slice(root,0,ws);
    ch->hyper = cc_slice(root,ws,full);
    ch->hn = cc_slice(root, share_norm ? ws - full : ws + full, full);
    if (!ch->ws_arena || !ch->hyper || !ch->hn) goto bad;
    for (size_t j = 0; j < sizeof sizes/sizeof *sizes; ++j) {
        *refs[j] = cc_slice(root,off,sizes[j]*F);
        if (!*refs[j]) goto bad;
        off += q38fx_pad256(sizes[j]*F);
    }
    if (compact) {
        /* Only the joined parent owns storage. Never offer these smaller
         * prefill views to the multi-token snapshot allocator. */
        cc_free(ch->verify_store); ch->verify_store = NULL;
    }
    if (block) {
        cc_free(ch->dm_stage);
        ch->dec_stage = ch->dm_stage = prompt;
        ch->joined_storage = block;
        ch->wide_stage = extra;
        fprintf(stderr, "[chain] qwen38: the single-step stage can reuse %zu bytes of prompt scratch\n",
                cc_bytes(extra) - stage);
    }
    return 1;
bad:
    cc_free(ch->ws_arena); ch->ws_arena = NULL;
    cc_free(ch->hyper); ch->hyper = NULL;
    cc_free(ch->hn); ch->hn = NULL;
    q38fx_verify_drop(ch);
    cc_free(prompt); cc_free(extra); cc_free(block);
    return 0;
}
static int q38fx_verify_begin(Q38FlashChain *ch, int n, int copies) {
    if (!ch->verify_store) return 1;
    if (ch->verify_active) return 0;
    ch->snap_valid = 0;
    if (copies <= 1) return 1;
    if (n <= copies || n > Q38_SPEC_ROWS || copies > ch->snap_slots || ch->rows != 2048 ||
        ch->mx_rows || ch->mtp_on || ch->lane_cur || ch->ar_hid_loan || ch->ar_scratch_active) return 0;
    q38fx_verify_swap(ch);
    return 1;
}
/* The next multi-row call must use the ordinary transfer range. Both
 * ranges start at the same address. Their lengths give different
 * retained layouts, so a change of layout expires the previous tags. */
static void q38fx_decode_views(Q38FlashChain *ch, const Model *m, int n) {
    if (ch->wide_stage && ch->retain_by_age && n == 1 && !m->snap_rows && !m->mtp &&
        (ch->kv_shared || ch->pool_n == Q38_KEYS) && ch->joined_storage && !ch->verify_active && ch->rows == 2048 &&
        ch->dec_stage && ch->dec_stage == ch->dm_stage && !ch->dm_stage_saved &&
        !ch->lane_cur && !ch->ar_hid_loan && !ch->ar_scratch_active && !ch->mx_rows) {
        q38fx_verify_swap(ch);
        ch->dec_stage = ch->wide_stage;
    }
}
#endif

static size_t q38fx_score_count(const Q38FlashChain *ch) {
    return !ch->verify_active && ch->score_rows ? ch->score_rows : q38fx_verify_rows(ch);
}

static void q38fx_kv_stop_build(Q38FlashChain *ch) {
    if (!ch) return;
    for (int i = 0; i < ch->kv_made; ++i) {
        cc_free(ch->kv_build[i]); ch->kv_build[i] = NULL;
    }
    ch->kv_made = ch->kv_want = 0;
    ch->kv_plane = ch->kv_index = 0;
}
static void q38fx_kv_window_free(Q38FlashChain *ch) {
    q38fx_kv_stop_build(ch);
    cc_free(ch->kv_tags); ch->kv_tags = NULL; ch->kv_span = ch->kv_next = 0;
    cc_free(ch->kv_window_k); cc_free(ch->kv_window_v);
    ch->kv_window_k = ch->kv_window_v = NULL;
    ch->kv_window_end = 0;
}
static void q38fx_free_own(Q38FlashChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->layers;
    for (int i = 0; i < L + (ch->mtp_on ? 1 : 0); i++) {
        Q38Weight *w[Q38FX_MATS]; const char *nm[Q38FX_MATS]; int n = q38fx_mats(m, i, w, nm);
        for (int k = 0; k < n; k++) if (w[k]->cc) { coli_cuda_tensor_free((ColiCudaTensor *)w[k]->cc); w[k]->cc = NULL; }
        if (ch->t_sg && ch->t_sg[i]) { coli_cuda_tensor_free(ch->t_sg[i]); ch->t_sg[i] = NULL; }
    }
    Q38Weight *tail[] = {&m->final_gr.down, &m->final_gr.up, &m->lm_head, &m->mtp_fc_emb, &m->mtp_fc_hid, &m->mtp_mixer.down, &m->mtp_mixer.up};
    for (size_t k = 0; k < sizeof tail / sizeof *tail; k++) if (tail[k]->cc) { coli_cuda_tensor_free((ColiCudaTensor *)tail[k]->cc); tail[k]->cc = NULL; }
    cc_free(ch->dm_hid_base);
    ch->dm_hid_base = NULL;
    if (ch->kc_base) {
        for (int i = 0; i <= L; i++) {
            if (ch->kc && ch->kc_base[i] && ch->kc_base[i] != ch->kc[i]) cc_free(ch->kc_base[i]);
            if (ch->vc && ch->vc_base[i] && ch->vc_base[i] != ch->vc[i]) cc_free(ch->vc_base[i]);
            if (ch->ik && ch->ik_base[i] && ch->ik_base[i] != ch->ik[i]) cc_free(ch->ik_base[i]);
            if (ch->pk && ch->pk_base[i] && ch->pk_base[i] != ch->pk[i]) cc_free(ch->pk_base[i]);
        }
        free(ch->kc_base); free(ch->vc_base); free(ch->ik_base); free(ch->pk_base);
        ch->kc_base = ch->vc_base = ch->ik_base = ch->pk_base = NULL; ch->base_kv_cap = 0;
    }
    q38fx_kv_window_free(ch);
    cc_free(ch->ar_view); ch->ar_view = NULL;
    free(ch->ar_rcls); ch->ar_rcls = NULL;
    CcBuf ***arrs[] = {&ch->rec, &ch->ring, &ch->kc, &ch->vc, &ch->ik, &ch->pk};
    for (size_t a = 0; a < sizeof arrs / sizeof *arrs; a++) if (*arrs[a]) for (int i = 0; i <= L; i++) { cc_free((*arrs[a])[i]); (*arrs[a])[i] = NULL; }
    for (int sl = 0; sl < Q38_SPEC_SNAPS; sl++) {
        if (ch->rec_snap[sl]) for (int i = 0; i < L; i++) { cc_free(ch->rec_snap[sl][i]); ch->rec_snap[sl][i] = NULL; }
        if (ch->ring_snap[sl]) for (int i = 0; i < L; i++) { cc_free(ch->ring_snap[sl][i]); ch->ring_snap[sl][i] = NULL; }
        cc_free(ch->dn_snap_arena[sl]); ch->dn_snap_arena[sl] = NULL;
    }
    cc_free(ch->dn_base_arena); ch->dn_base_arena = NULL;
    cc_free(ch->ple_pin_dev); ch->ple_pin_dev = NULL; ch->pin_d2d_valid = 0;
    cc_free(ch->ple_ring); ch->ple_ring = NULL;
    cc_free(ch->prm); ch->prm = NULL;
    for (int u = 0; u < 4; u++) {
        cc_free(ch->cs_win[u]); cc_free(ch->pcs_win[u]); cc_free(ch->dm_idsd_win[u]);
        ch->cs_win[u] = ch->pcs_win[u] = ch->dm_idsd_win[u] = NULL;
    }
    free(ch->dm_fr_gu); free(ch->dm_fr_d); free(ch->dm_fro_gu); free(ch->dm_frn_gu);
    free(ch->dm_fro_d); free(ch->dm_frn_d); free(ch->dm_staged_ord); free(ch->dm_iv_gu); free(ch->dm_iv_d);
    ch->dm_fr_gu = ch->dm_fr_d = NULL; ch->dm_fro_gu = ch->dm_frn_gu = ch->dm_fro_d = ch->dm_frn_d = ch->dm_staged_ord = NULL;
    ch->dm_iv_gu = ch->dm_iv_d = NULL; ch->dm_fifo_built = 0;
    cc_free(ch->dm_tab_rg); cc_free(ch->dm_stage_rg);
    free(ch->dm_host_rg); free(ch->dm_rg_fr);
    free(ch->dm_rg_fro); free(ch->dm_rg_frn); free(ch->dm_rg_ord);
    ch->dm_tab_rg = ch->dm_stage_rg = NULL; ch->dm_host_rg = NULL; ch->dm_rg_fr = NULL;
    ch->dm_rg_fro = ch->dm_rg_frn = ch->dm_rg_ord = NULL;
    ch->dm_rg_ce_bytes = ch->dm_rg_bank_bytes = ch->dm_rg_built_sz = 0;
    ch->dm_rg_built = ch->dm_rg_built_r = ch->dm_rg_built_mb = ch->dm_rg_nlayers = ch->lm_rg_active = ch->prefill_stage_valid = 0;
    q38fx_graph_invalidate(ch);
    cc_free(ch->s1_step_up); cc_free(ch->s1_step_dev);
    ch->s1_step_up = ch->s1_step_dev = NULL; ch->s1_prewarmed = 0;
    cc_free(ch->placement.info);
    free(ch->placement.prior); free(ch->placement.work); free(ch->placement.rank); free(ch->placement.previous);
    memset(&ch->placement, 0, sizeof ch->placement);
    cc_free(ch->fixed_buf); free(ch->fixed_table);
    q38fx_ret_free(ch); q38fx_slru_free(ch);
    q38fx_verify_drop(ch);
    cc_free(ch->wide_stage); cc_free(ch->joined_storage);
    cc_free(ch->kv_stage_store); ch->kv_stage_store = NULL;
    ch->wide_stage = ch->joined_storage = NULL;
}
static size_t q38fx_dn_slot_bytes(const Cfg *c) {
    size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    size_t pr = q38fx_pad256(nr * 4), pc = q38fx_pad256(nc * 4), tot = 0;
    for (int i = 0; i < c->layers; i++) if (!c->is_attn[i]) tot += pr + pc;
    return tot;
}
static int q38fx_dn_slot_bind(CcBuf *ar, CcBuf **arena_out, CcBuf **rec_arr, CcBuf **ring_arr, const Cfg *c) {
    int L = c->layers;
    size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    size_t pr = q38fx_pad256(nr * 4), pc = q38fx_pad256(nc * 4), off = 0;
    for (int i = 0; i < L; i++) {
        if (c->is_attn[i]) continue;
        cc_free(rec_arr[i]); cc_free(ring_arr[i]);
        rec_arr[i] = cc_slice(ar, off, nr * 4); off += pr;
        ring_arr[i] = cc_slice(ar, off, nc * 4); off += pc;
        if (!rec_arr[i] || !ring_arr[i]) {
            for (int j = 0; j <= i; j++) { cc_free(rec_arr[j]); cc_free(ring_arr[j]); rec_arr[j] = ring_arr[j] = NULL; }
            return 0;
        }
    }
    *arena_out = ar;
    return 1;
}
static int q38fx_dn_slot_alloc(CcBuf **arena_out, CcBuf **rec_arr, CcBuf **ring_arr, const Cfg *c) {
    int L = c->layers;
    size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    if (arena_out && q38fx_dn_arena_on() && cc_slice_ready()) {
        size_t tot = q38fx_dn_slot_bytes(c);
        if (!tot) return 1;
        CcBuf *ar = cc_buf(tot, CC_DEV);
        if (!ar) return 0;
        if (!q38fx_dn_slot_bind(ar, arena_out, rec_arr, ring_arr, c)) { cc_free(ar); return 0; }
        return 1;
    }
    for (int i = 0; i < L; i++) {
        if (c->is_attn[i]) continue;
        if (!(rec_arr[i] = cc_buf(nr * 4, CC_DEV)) || !(ring_arr[i] = cc_buf(nc * 4, CC_DEV))) {
            for (int j = 0; j <= i; j++) { cc_free(rec_arr[j]); cc_free(ring_arr[j]); rec_arr[j] = ring_arr[j] = NULL; }
            return 0;
        }
    }
    return 1;
}

/* The parameters the kernels read (norm weights, the DeltaNet constants, the PLE's), in
 * one buffer; the attention layers' order (n_attn). */
static int q38fx_arena(Q38FlashChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->layers, W = c->hc_width;
    int VH = c->dn_vheads, CD = c->dn_conv_dim, CK = c->dn_convk;
    int ple = c->ple_layer >= 0 && c->ple_layer < L;
    size_t n = 0;
    ch->n_attn = 0;
    for (int i = 0; i < L; i++) {
        ch->o_an[i] = n; n += W; ch->o_mn[i] = n; n += W;
        if (c->is_attn[i]) {
            ch->attn_ord[i] = ch->n_attn++;
            ch->o_qn[i] = n; n += c->head_dim; ch->o_kn[i] = n; n += c->head_dim;
            ch->o_iqn[i] = n; n += c->idx_dim; ch->o_ikn[i] = n; n += c->idx_dim;
        } else {
            ch->o_conv[i] = n; n += (size_t)CD * CK;
            ch->o_dn[i] = n; n += 2 * (size_t)VH + c->dn_vdim;
        }
    }
    ch->o_fn = n; n += W;
    if (ple) { ch->o_ple = n; n += 3 * (size_t)W; ch->o_pconv = n; n += (size_t)W * c->ple_convk; }
    if (ch->mtp_on) {   /* the head's layer, the last attention ordinal, and the head's norms */
        int i = L;
        ch->o_an[i] = n; n += W; ch->o_mn[i] = n; n += W;
        ch->attn_ord[i] = ch->n_attn++;
        ch->o_qn[i] = n; n += c->head_dim; ch->o_kn[i] = n; n += c->head_dim;
        ch->o_iqn[i] = n; n += c->idx_dim; ch->o_ikn[i] = n; n += c->idx_dim;
        ch->o_mtp_emb = n; n += c->hidden; ch->o_mtp_hid = n; n += W; ch->o_mtp_mix = n; n += W;
    }
    float *a = calloc(n, sizeof(float));
    if (!a) return 0;
    for (int i = 0; i < L; i++) {
        Layer *l = &m->L[i];
        memcpy(a + ch->o_an[i], l->attn_gr.norm, W * sizeof(float));
        memcpy(a + ch->o_mn[i], l->mlp_gr.norm, W * sizeof(float));
        if (c->is_attn[i]) {
            memcpy(a + ch->o_qn[i], l->qn, c->head_dim * sizeof(float)); memcpy(a + ch->o_kn[i], l->kn, c->head_dim * sizeof(float));
            memcpy(a + ch->o_iqn[i], l->idx_qn, c->idx_dim * sizeof(float)); memcpy(a + ch->o_ikn[i], l->idx_kn, c->idx_dim * sizeof(float));
        } else {
            memcpy(a + ch->o_conv[i], l->dn_conv, (size_t)CD * CK * sizeof(float));
            memcpy(a + ch->o_dn[i], l->dn_alog, VH * sizeof(float));
            memcpy(a + ch->o_dn[i] + VH, l->dn_dtbias, VH * sizeof(float));
            memcpy(a + ch->o_dn[i] + 2 * VH, l->dn_norm, c->dn_vdim * sizeof(float));
        }
    }
    memcpy(a + ch->o_fn, m->final_gr.norm, W * sizeof(float));
    if (ch->mtp_on) {
        Layer *l = &m->L[L];
        memcpy(a + ch->o_an[L], l->attn_gr.norm, W * sizeof(float)); memcpy(a + ch->o_mn[L], l->mlp_gr.norm, W * sizeof(float));
        memcpy(a + ch->o_qn[L], l->qn, c->head_dim * sizeof(float)); memcpy(a + ch->o_kn[L], l->kn, c->head_dim * sizeof(float));
        memcpy(a + ch->o_iqn[L], l->idx_qn, c->idx_dim * sizeof(float)); memcpy(a + ch->o_ikn[L], l->idx_kn, c->idx_dim * sizeof(float));
        memcpy(a + ch->o_mtp_emb, m->mtp_norm_emb, (size_t)c->hidden * sizeof(float));
        memcpy(a + ch->o_mtp_hid, m->mtp_norm_hid, W * sizeof(float));
        memcpy(a + ch->o_mtp_mix, m->mtp_mixer.norm, W * sizeof(float));
    }
    if (ple) {
        Layer *pl = &m->L[c->ple_layer];
        memcpy(a + ch->o_ple, pl->ple_norm_key, W * sizeof(float));
        memcpy(a + ch->o_ple + W, pl->ple_norm_query, W * sizeof(float));
        memcpy(a + ch->o_ple + 2 * (size_t)W, pl->ple_norm_conv, W * sizeof(float));
        memcpy(a + ch->o_pconv, pl->ple_conv, (size_t)W * c->ple_convk * sizeof(float));
    }
    ch->prm = cc_buf(n * sizeof(float), CC_DEV);
    int ok = ch->prm && cc_begin() && cc_write(ch->prm, 0, a, n * sizeof(float)) && cc_submit(1);
    free(a);
    if (!ok) { cc_free(ch->prm); ch->prm = NULL; return 0; }
    ch->prm_floats = n;
    return 1;
}

static ColiCudaTensor *q38fx_tb(Q38FlashChain *ch, Q38Weight *w);
/* Serve can start the chain before allocating KV. Leave the score
 * plan pending until the first real capacity is known. A one-row
 * stand-in would make even KV_START=0 grow with previous requests. */
static void q38fx_score_init(Q38FlashChain *ch, const Model *m) {
    if (ch->score_cap > 0 || m->kv_cap <= 0) return;
    ch->score_cap = q38cc_kv_start(m);
    if (ch->score_short && !getenv("COLI_CUDA_KV_START") && ch->score_cap > Q38CC_KV_MIN_START)
        ch->score_cap = Q38CC_KV_MIN_START;
}

/* The chain on the device, at startup after the tier placed the trunk and the CPU
 * quantized its int8 rows: every layer's matrices on one device (the tier's or the
 * chain's own), the gate rows, the state, the parameters. NULL = the chain cannot run
 * (the message says why). */
static Q38FlashChain *q38fx_setup(Model *m, int mux_slots) {
    Cfg *c = &m->c; int L = c->layers;
    if (m->flash_chain) return ((Q38FlashChain *)m->flash_chain)->ok ? (Q38FlashChain *)m->flash_chain : NULL;
    if (!cc_available()) { fprintf(stderr, "[chain] qwen38: the CUDA backend has no chain (an older DLL); the per-matrix path\n"); return NULL; }
    if (!qt_ready()) { fprintf(stderr, "[chain] qwen38: no CUDA expert tier; the chain stays off\n"); return NULL; }
    /* several conversations: each its place on the card (q38fx_conv_*), unless the MTP head drafts, which follows one */
    if (mux_slots > 1 && q38fx_mtp_planned(m)) {
        fprintf(stderr, "[chain] qwen38: KV_SLOTS > 1 with the MTP head (it drafts for one conversation): the conversations' state on the host, the chain stays off\n");
        return NULL;
    }
    if (m->range_begin != 0 || m->range_end != L || !m->lm_head.rows || !q38fx_geometry_ok(c)) {
        fprintf(stderr, "[chain] qwen38: a model or geometry its kernels do not take; the per-matrix path\n");
        return NULL;
    }
    Q38FlashChain *ch = (Q38FlashChain *)calloc(1, sizeof *ch);
    if (!ch) return NULL;
    m->flash_chain = ch;
    ch->score_short = g_q38fx_score_short;
    q38fx_score_init(ch, m);
    ch->dev = -1;
#define Q38FX_ARR(f, t) if (!(ch->f = (t *)calloc((size_t)L + 1, sizeof(t)))) return NULL;   /* the head's layer at L */
    Q38FX_ARR(o_an, size_t); Q38FX_ARR(o_mn, size_t); Q38FX_ARR(o_qn, size_t); Q38FX_ARR(o_kn, size_t);
    Q38FX_ARR(o_iqn, size_t); Q38FX_ARR(o_ikn, size_t); Q38FX_ARR(o_conv, size_t); Q38FX_ARR(o_dn, size_t);
    Q38FX_ARR(t_sg, ColiCudaTensor *); Q38FX_ARR(rec, CcBuf *); Q38FX_ARR(ring, CcBuf *); Q38FX_ARR(rec_snap[0], CcBuf *);
    Q38FX_ARR(ring_snap[0], CcBuf *); Q38FX_ARR(kc, CcBuf *); Q38FX_ARR(vc, CcBuf *); Q38FX_ARR(ik, CcBuf *); Q38FX_ARR(pk, CcBuf *);
    Q38FX_ARR(kv_valid, int); Q38FX_ARR(pk_valid, int); Q38FX_ARR(kv_host_synced, int); Q38FX_ARR(attn_ord, int);
#undef Q38FX_ARR
    ch->snap_slots = 1;
    /* the device: the card the tier placed the trunk on (the first placed matrix names it) */
    for (int i = 0; i < L && ch->dev < 0; i++) {
        Q38Weight *w[Q38FX_MATS]; const char *nm[Q38FX_MATS]; int n = q38fx_mats(m, i, w, nm);
        for (int k = 0; k < n && ch->dev < 0; k++) if (w[k]->gpu) { int d = -1; if (qt_dense_tensor(w[k]->gpu - 1, &d)) ch->dev = d; }
    }
    if (ch->dev < 0 && m->lm_head.gpu) { int d = -1; if (qt_dense_tensor(m->lm_head.gpu - 1, &d)) ch->dev = d; }
    if (ch->dev < 0) { fprintf(stderr, "[chain] qwen38: the tier placed no trunk matrix (Q38_TRUNK_GPU); the chain stays off\n"); return NULL; }
    if (!cc_init(ch->dev)) { fprintf(stderr, "[chain] qwen38: the chain's context on device %d did not come up\n", ch->dev); return NULL; }
    const int q38_cap = cc_device_capability(ch->dev);
    /* This is the per-device capability and model check for the placement,
     * grouping and KV policies. None of those selects a math library plan. */
    ch->q38_auto = q38_cuda_auto() && q38_cuda_model(q38_cap, g_q38_gguf, L,
                                                    c->hc_count, c->hidden, c->inter, c->topk, c->experts);
    ch->q38_host_auto = q38_cuda_auto_host(ch->q38_auto, q38_cap);
    ch->kvh = q38fx_kvh();
    if (q38_kv16() && !ch->kvh && !cc_kv16_ready()) {
        fprintf(stderr, "[chain] qwen38: the CUDA backend neither holds a float16 cache nor rounds to one (Q38_KV=f16); the chain stays off\n");
        return NULL;
    }
    size_t own = 0, tier = 0;
    for (int i = 0; i < L; i++) {
        Q38Weight *w[Q38FX_MATS]; const char *nm[Q38FX_MATS]; int n = q38fx_mats(m, i, w, nm);
        for (int k = 0; k < n; k++) {
            const int ple = !strcmp(nm[k], "plekey") || !strcmp(nm[k], "plevalue");   /* as BF16 rows (q38fx_tb) */
            if (!(ple ? q38fx_tb(ch, w[k]) : q38fx_t(ch, w[k]))) {
                fprintf(stderr, "[chain] qwen38: %s of layer %d did not reach device %d; the chain stays off\n", nm[k], i, ch->dev);
                q38fx_free_own(ch, m);
                return NULL;
            }
            if (!w[k]->cc) tier += (size_t)w[k]->rows * w[k]->cols;
            else own += (size_t)w[k]->rows * w[k]->cols * (w[k]->q8 ? 1 : 4);
        }
        if (!(ch->t_sg[i] = q38fx_f32_rows(ch->dev, m->L[i].sh_gate, c->hidden, 1))) {
            fprintf(stderr, "[chain] qwen38: the shared expert's gate row of layer %d did not reach the device; the chain stays off\n", i);
            q38fx_free_own(ch, m);
            return NULL;
        }
        own += (size_t)c->hidden * 4;
        if (i == c->ple_layer) {
            if (!(ch->ple_ring = cc_buf(2 * q38fx_ple_cells(c) * 4, CC_DEV))) { q38fx_free_own(ch, m); return NULL; }
            ch->ple_nslots = 2; ch->ple_slot[0] = 0; ch->ple_slot[1] = 1;
        }
    }
    if (!q38fx_dn_slot_alloc(&ch->dn_base_arena, ch->rec, ch->ring, c) ||
        !q38fx_dn_slot_alloc(&ch->dn_snap_arena[0], ch->rec_snap[0], ch->ring_snap[0], c)) {
        fprintf(stderr, "[chain] qwen38: device memory for the DeltaNet state refused; the chain stays off\n");
        q38fx_free_own(ch, m);
        return NULL;
    }
    Q38Weight *tail[] = {&m->final_gr.down, &m->final_gr.up, &m->lm_head};
    static const char *tnm[] = {"the final mixer's down", "the final mixer's up", "lm_head"};
    for (int k = 0; k < 3; k++) if (!q38fx_t(ch, tail[k])) {
        fprintf(stderr, "[chain] qwen38: %s did not reach device %d; the chain stays off\n", tnm[k], ch->dev);
        q38fx_free_own(ch, m);
        return NULL;
    }
    if (q38fx_mtp_planned(m)) {   /* the head's layer: its matrices, its shared gate row, the head's own */
        Q38Weight *w[Q38FX_MATS]; const char *nm[Q38FX_MATS]; int n = q38fx_mats(m, L, w, nm), ok = 1;
        for (int k = 0; k < n && ok; k++) ok = q38fx_t(ch, w[k]) != NULL;
        Q38Weight *hw[] = {&m->mtp_fc_emb, &m->mtp_fc_hid, &m->mtp_mixer.down, &m->mtp_mixer.up};
        for (size_t k = 0; k < sizeof hw / sizeof *hw && ok; k++) ok = q38fx_t(ch, hw[k]) != NULL;
        ok = ok && (ch->t_sg[L] = q38fx_f32_rows(ch->dev, m->L[L].sh_gate, c->hidden, 1)) != NULL;
        ch->mtp_on = ok;
        if (!ok) fprintf(stderr, "[chain] qwen38: the MTP head's matrices did not reach device %d; the head runs on the CPU\n", ch->dev);
        else fprintf(stderr, "[chain] qwen38: the MTP head's layer on device %d too (its routed experts the host's step; "
                             "Q38_MTP_CHAIN=0: the head on the CPU)\n", ch->dev);
    }
    if (!q38fx_arena(ch, m)) {
        fprintf(stderr, "[chain] qwen38: device memory for the chain's parameters refused; the chain stays off\n");
        q38fx_free_own(ch, m);
        return NULL;
    }
    ch->nl = L; ch->head = 1;
    ch->dn_where = Q38FX_HOST;
    { const char *e = getenv("COLI_CUDA_CHAIN_FAULT"); ch->fault_at = e && *e ? strtoull(e, NULL, 10) : 0; }
    ch->ok = 1;
    ch->dm_on = q38fx_dm_able(ch, m);
    if (ch->dm_on) q38fx_head_card(ch, m);   /* the MTP head's experts in Q2_0 on the card */
    if (ch->dm_on) fprintf(stderr, "[chain] qwen38: a decode step's routed experts in the frame (the tier's residents by address, "
                                   "format %d%s, group %d; COLI_CUDA_CHAIN_MOE=0: the host's step)\n", ch->dm_fmt,
                                   ch->dm_fmt >= 100 ? " (a GGUF's blocks, by layer)" : "", ch->dm_gs);
    fprintf(stderr, "[chain] qwen38: %d layers on CUDA device %d (%d QSA), the final mixer and lm_head too; %.2f GiB of the tier's "
                    "trunk, %.1f MiB uploaded by the chain, %.1f MiB of parameters\n",
            L, ch->dev, ch->n_attn, tier / 1073741824.0, own / 1048576.0, ch->prm_floats * 4 / 1048576.0);
    return ch;
}

/* the scratch buffers for `rows` rows (kvd's stride is ch->rows') */
static int q38fx_slice_at(CcBuf **dst, CcBuf *ar, size_t *off, size_t bytes) {
    cc_free(*dst);
    *dst = cc_slice(ar, *off, bytes);
    *off += q38fx_pad256(bytes ? bytes : 4);
    return *dst != NULL;
}
/* Size the same workspace before reserving either the prompt stage
 * or the per-chunk buffers. Only one of these phases runs at a time. */
static size_t q38fx_workspace_size(const Cfg *c, int rows, size_t sr, int nbmax,
                                    size_t *mix, size_t *shared) {
    int H = c->hidden, W = c->hc_width, R = c->hc_rank;
    int QH = c->q_heads, D = c->head_dim, kvo = c->kv_heads * D, ipw = (c->idx_qheads + 1) * c->idx_dim;
    int V = c->dn_vheads * c->dn_vdim, E = c->experts, SI = c->shared_inter;
    int Ep = c->ngram_heads * c->ngram_head_dim; if (Ep < 1) Ep = 1;
    size_t r = (size_t)rows, rs = (size_t)(rows < Q38_SPEC_ROWS ? rows : Q38_SPEC_ROWS), F = 4;
    size_t b_mix = q38fx_pad256(r * R * F) + q38fx_pad256(r * W * F);
    size_t b_attn = q38fx_pad256(r * QH * 2 * D * F) + 2 * q38fx_pad256(r * kvo * F) + q38fx_pad256(r * ipw * F) +
                    q38fx_pad256(r * QH * D * F) + q38fx_pad256(sr * 2 * (size_t)nbmax * F) + q38fx_pad256(r * q38fx_selrow(c) * F);
    size_t b_dn = 2 * q38fx_pad256(r * c->dn_conv_dim * F) + 2 * q38fx_pad256(r * V * F) + q38fx_pad256(r * 2 * c->dn_vheads * F);
    size_t b_ple = q38fx_pad256(r * Ep * F) + 3 * q38fx_pad256(r * W * F) + q38fx_pad256(r * H * F) +
                   (c->ple_layer >= 0 ? 2 * q38fx_pad256(rs * W * F) : 0);
    size_t b_sh = q38fx_pad256(r * E * F) + 3 * q38fx_pad256(r * SI * F);
    size_t ws = b_mix;
    if (b_attn > ws) ws = b_attn;
    if (b_dn > ws) ws = b_dn;
    if (b_ple > ws) ws = b_ple;
    if (b_sh > ws) ws = b_sh;
    if (mix) *mix = b_mix;
    if (shared) *shared = b_sh;
    return ws;
}
static int q38fx_bufs(Q38FlashChain *ch, Model *m, int rows) {
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, C = c->hc_count, R = c->hc_rank;
    int QH = c->q_heads, D = c->head_dim, kvo = c->kv_heads * D, ipw = (c->idx_qheads + 1) * c->idx_dim;
    int V = c->dn_vheads * c->dn_vdim, E = c->experts, SI = c->shared_inter;
    int Ep = c->ngram_heads * c->ngram_head_dim; if (Ep < 1) Ep = 1;
    size_t r = (size_t)rows, rs = (size_t)(rows < Q38_SPEC_ROWS ? rows : Q38_SPEC_ROWS), F = 4;
    int nbmax = m->kv_cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1;
    if (q38fx_ws_arena_on() && cc_slice_ready()) {
        const size_t sr = ch->score_credit && r == 2048 ? 256 : q38fx_score_rows(c, r, nbmax);
        ch->score_rows = sr;
        const int pack = q38fx_verify_propose(ch, m, rows);
        int ok = (pack || cc_reserve(&ch->hyper, r * W * F, CC_DEV)) &&
                 cc_reserve(&ch->mixed, r * H * F, CC_DEV) && cc_reserve(&ch->inj_a, r * C * F, CC_DEV) &&
                 cc_reserve(&ch->inj_m, r * C * F, CC_DEV) && cc_reserve(&ch->blk, r * H * F, CC_DEV) &&
                 cc_reserve(&ch->ds, r * H * F, CC_DEV) && cc_reserve(&ch->sgd, r * F, CC_DEV) &&
                 cc_reserve(&ch->mixd, r * H * F, CC_DOWN) && cc_reserve(&ch->lgd, r * E * F, CC_DOWN) &&
                 cc_reserve(&ch->kvd, (size_t)(ch->n_attn ? ch->n_attn : 1) * q38fx_kv_stride(ch, c) * F, CC_DOWN) &&
                 cc_reserve(&ch->outd, 8 * (size_t)c->vocab * F, CC_DOWN) && cc_reserve(&ch->routed, r * H * F, CC_UP) &&
                 cc_reserve(&ch->emb, r * Ep * F, CC_UP) &&
                 cc_reserve(&ch->cs, r * (c->rotary_dim > 0 ? c->rotary_dim : 2) * F, CC_UP) &&
                 cc_reserve(&ch->pcs, (size_t)nbmax * (c->rotary_dim > 0 ? c->rotary_dim : 2) * F, CC_UP);
        if (!ok) return 0;
        size_t b_mix, b_sh;
        const size_t ws = q38fx_workspace_size(c, rows, sr, nbmax, &b_mix, &b_sh);
        const size_t norm = r * W * F;
        const int borrow_norm = q38fx_norm_room(ch, rows, ws, b_mix, b_sh, norm);
        if (pack && !q38fx_verify_pack(ch, c, rows, nbmax, ws, borrow_norm, 0) &&
            !cc_reserve(&ch->hyper, norm, CC_DEV)) return 0;
        if ((!borrow_norm || ch->hn) && !cc_reserve(&ch->hn, norm, CC_DEV)) return 0;
        if (ch->ws_arena && cc_bytes(ch->ws_arena) >= ws && ch->low && ch->hn &&
            (!c->dn_vheads || (ch->ab && cc_bytes(ch->ab) >= r * 2 * (size_t)c->dn_vheads * F)) &&
            (ch->qsc && cc_bytes(ch->qsc) >= sr * 2 * (size_t)nbmax * F) &&
            (c->ple_layer < 0 || (ch->gseg && cc_bytes(ch->gseg) >= rs * W * F)))
            return 1;
        if (ch->ws_arena && cc_bytes(ch->ws_arena) < ws) {
            q38fx_graph_invalidate(ch);
            q38fx_moe_ws_drop(ch);
        }
        if (!cc_reserve(&ch->ws_arena, ws, CC_DEV)) return 0;
        if (borrow_norm && !ch->hn) ch->hn = cc_slice(ch->ws_arena, ws - norm, norm);
        if (!ch->hn && !cc_reserve(&ch->hn, norm, CC_DEV)) return 0;
        size_t o = 0;
        ok = q38fx_slice_at(&ch->low, ch->ws_arena, &o, r * R * F) && q38fx_slice_at(&ch->mix, ch->ws_arena, &o, r * W * F);
        o = 0;
        ok = ok && q38fx_slice_at(&ch->q, ch->ws_arena, &o, r * QH * 2 * D * F) && q38fx_slice_at(&ch->k, ch->ws_arena, &o, r * kvo * F) &&
             q38fx_slice_at(&ch->v, ch->ws_arena, &o, r * kvo * F) && q38fx_slice_at(&ch->ip, ch->ws_arena, &o, r * ipw * F) &&
             q38fx_slice_at(&ch->ctx, ch->ws_arena, &o, r * QH * D * F) && q38fx_slice_at(&ch->qsc, ch->ws_arena, &o, sr * 2 * (size_t)nbmax * F) &&
             q38fx_slice_at(&ch->sel, ch->ws_arena, &o, r * q38fx_selrow(c) * F);
        o = 0;
        ok = ok && q38fx_slice_at(&ch->qkv, ch->ws_arena, &o, r * c->dn_conv_dim * F) && q38fx_slice_at(&ch->z, ch->ws_arena, &o, r * V * F) &&
             q38fx_slice_at(&ch->ab, ch->ws_arena, &o, r * 2 * c->dn_vheads * F) && q38fx_slice_at(&ch->cv, ch->ws_arena, &o, r * c->dn_conv_dim * F) &&
             q38fx_slice_at(&ch->dny, ch->ws_arena, &o, r * V * F);
        o = 0;
        ok = ok && q38fx_slice_at(&ch->embd, ch->ws_arena, &o, r * Ep * F) && q38fx_slice_at(&ch->keys, ch->ws_arena, &o, r * W * F) &&
             q38fx_slice_at(&ch->val, ch->ws_arena, &o, r * H * F) && q38fx_slice_at(&ch->gated, ch->ws_arena, &o, r * W * F) &&
             q38fx_slice_at(&ch->normv, ch->ws_arena, &o, r * W * F);
        if (ok && c->ple_layer >= 0)
            ok = q38fx_slice_at(&ch->gseg, ch->ws_arena, &o, rs * W * F) && q38fx_slice_at(&ch->nseg, ch->ws_arena, &o, rs * W * F);
        o = 0;
        ok = ok && q38fx_slice_at(&ch->lg, ch->ws_arena, &o, r * E * F) && q38fx_slice_at(&ch->gs, ch->ws_arena, &o, r * SI * F) &&
             q38fx_slice_at(&ch->us, ch->ws_arena, &o, r * SI * F) && q38fx_slice_at(&ch->hs, ch->ws_arena, &o, r * SI * F);
        return ok;
    }
    int ok = cc_reserve(&ch->hyper, r * W * F, CC_DEV) && cc_reserve(&ch->hn, r * W * F, CC_DEV) && cc_reserve(&ch->low, r * R * F, CC_DEV) &&
             cc_reserve(&ch->mix, r * W * F, CC_DEV) && cc_reserve(&ch->mixed, r * H * F, CC_DEV) && cc_reserve(&ch->inj_a, r * C * F, CC_DEV) &&
             cc_reserve(&ch->inj_m, r * C * F, CC_DEV) && cc_reserve(&ch->blk, r * H * F, CC_DEV) && cc_reserve(&ch->q, r * QH * 2 * D * F, CC_DEV) &&
             cc_reserve(&ch->k, r * kvo * F, CC_DEV) && cc_reserve(&ch->v, r * kvo * F, CC_DEV) && cc_reserve(&ch->ip, r * ipw * F, CC_DEV) &&
             cc_reserve(&ch->ctx, r * QH * D * F, CC_DEV) && cc_reserve(&ch->qsc, r * 2 * (size_t)nbmax * F, CC_DEV) &&
             cc_reserve(&ch->sel, r * q38fx_selrow(c) * F, CC_DEV) && cc_reserve(&ch->qkv, r * c->dn_conv_dim * F, CC_DEV) &&
             cc_reserve(&ch->z, r * V * F, CC_DEV) && cc_reserve(&ch->ab, r * 2 * c->dn_vheads * F, CC_DEV) &&
             cc_reserve(&ch->cv, r * c->dn_conv_dim * F, CC_DEV) && cc_reserve(&ch->dny, r * V * F, CC_DEV) &&
             cc_reserve(&ch->lg, r * E * F, CC_DEV) && cc_reserve(&ch->gs, r * SI * F, CC_DEV) && cc_reserve(&ch->us, r * SI * F, CC_DEV) &&
             cc_reserve(&ch->hs, r * SI * F, CC_DEV) && cc_reserve(&ch->ds, r * H * F, CC_DEV) && cc_reserve(&ch->sgd, r * F, CC_DEV) &&
             cc_reserve(&ch->keys, r * W * F, CC_DEV) && cc_reserve(&ch->val, r * H * F, CC_DEV) &&
             cc_reserve(&ch->gated, r * W * F, CC_DEV) && cc_reserve(&ch->normv, r * W * F, CC_DEV) &&
             cc_reserve(&ch->mixd, r * H * F, CC_DOWN) && cc_reserve(&ch->lgd, r * E * F, CC_DOWN) &&
             cc_reserve(&ch->kvd, (size_t)(ch->n_attn ? ch->n_attn : 1) * q38fx_kv_stride(ch, c) * F, CC_DOWN) &&
             cc_reserve(&ch->outd, 2 * (size_t)c->vocab * F, CC_DOWN) && cc_reserve(&ch->routed, r * H * F, CC_UP) &&
             cc_reserve(&ch->emb, r * Ep * F, CC_UP) && cc_reserve(&ch->embd, r * Ep * F, CC_DEV) &&
             cc_reserve(&ch->cs, r * (c->rotary_dim > 0 ? c->rotary_dim : 2) * F, CC_UP) &&
             cc_reserve(&ch->pcs, (size_t)nbmax * (c->rotary_dim > 0 ? c->rotary_dim : 2) * F, CC_UP);
    if (ok && c->ple_layer >= 0)
        ok = cc_reserve(&ch->gseg, rs * W * F, CC_DEV) && cc_reserve(&ch->nseg, rs * W * F, CC_DEV);
    return ok;
}
/* n of the host's K or V values from base+src_off into a mirror at element at (a float16 mirror takes
 * them as halves: the values the rounding left, exact) */
static int q38fx_kv_up(const Q38FlashChain *ch, CcBuf *dst, size_t at, const void *base, size_t src_off, size_t n, int host16) {
    if (ch->kvh && host16) return cc_write(dst, at / 2, (const uint16_t *)base + src_off, n * sizeof(uint16_t));
    if (!ch->kvh && !host16) return cc_write(dst, at, (const float *)base + src_off, n * sizeof(float));
    if (ch->kvh) {
        uint16_t *h = (uint16_t *)malloc(n * sizeof(uint16_t));
        if (!h) return 0;
        kv16_pack(h, (const float *)base + src_off, (int64_t)n);
        int ok = cc_write(dst, at / 2, h, n * sizeof(uint16_t));
        free(h);
        return ok;
    }
    float *f = (float *)malloc(n * sizeof(float));
    if (!f) return 0;
    const uint16_t *s16 = (const uint16_t *)base + src_off;
    for (size_t j = 0; j < n; j++) f[j] = kv16_to(s16[j]);
    int ok = cc_write(dst, at, f, n * sizeof(float));
    free(f);
    return ok;
}
static int q38fx_arena_lower_floor(Q38FlashChain *ch, Model *m, size_t new_floor);
static void q38fx_arena_scratch_release(Q38FlashChain *ch, Model *m);
/* every attention layer's mirrors off the card (the host's K/V rows stay canonical) */
static void q38fx_mirror_free(Q38FlashChain *ch, const Cfg *c) {
    q38fx_graph_invalidate(ch);
    q38fx_kv_window_free(ch);
    for (int i = 0; i < c->layers + (ch->mtp_on ? 1 : 0); i++) {
        if (!q38fx_attn_at(c, i)) continue;
        if (ch->kc_base && ch->kc_base[i] && ch->kc_base[i] != ch->kc[i]) cc_free(ch->kc_base[i]);
        if (ch->vc_base && ch->vc_base[i] && ch->vc_base[i] != ch->vc[i]) cc_free(ch->vc_base[i]);
        if (ch->ik_base && ch->ik_base[i] && ch->ik_base[i] != ch->ik[i]) cc_free(ch->ik_base[i]);
        if (ch->pk_base && ch->pk_base[i] && ch->pk_base[i] != ch->pk[i]) cc_free(ch->pk_base[i]);
        if (ch->kc_base) ch->kc_base[i] = ch->vc_base[i] = ch->ik_base[i] = ch->pk_base[i] = NULL;
        /* A CPU fallback still owns the served rows in a shared bank. */
        if (!ch->kv_shared) {
            cc_free(ch->kc[i]); cc_free(ch->vc[i]); cc_free(ch->ik[i]);
            ch->kc[i] = ch->vc[i] = ch->ik[i] = NULL;
        }
        cc_free(ch->pk[i]); ch->pk[i] = NULL;
        ch->kv_valid[i] = ch->pk_valid[i] = 0;
        if (ch->kv_host_synced) ch->kv_host_synced[i] = 0;
    }
    ch->cap = ch->base_kv_cap = 0;
}
static int q38fx_mirror_step_cap(int top, int need) {
    if (need <= Q38FX_KV_BASE_CAP) return top < Q38FX_KV_BASE_CAP ? top : Q38FX_KV_BASE_CAP;
    if (need <= 12288 && top >= 12288) return 12288;
    if (need <= 16640 && top >= 16640) return 16640;
    return top;
}
/* The next growth must move one layer at a time without overwriting live
 * keys. Budget both K/V planes at the old stride plus all index rows. */
static size_t q38fx_mirror_move_bytes(const Cfg *c, int kvh, int cap) {
    const int ratio = c->idx_ratio > 0 ? c->idx_ratio : 1;
    const size_t plane = (size_t)c->kv_heads * c->head_dim * cap * (kvh ? 2 : 4);
    return 2 * q38fx_pad256(plane) + (size_t)c->idx_dim * ((size_t)cap + cap / ratio + 1) * 4;
}
static int q38fx_mirror_long_cap(const Cfg *c, int kvh, int top, int need, size_t scratch) {
    /* Double the working context and keep the same decode headroom as
     * the 16K step. The final allocation never has to move again. */
    for (int rows = 32768; rows <= 65536 && rows + 256 < top; rows *= 2) {
        const int cap = rows + 256;
        if (need <= cap) return scratch >= q38fx_mirror_move_bytes(c, kvh, cap) ? cap : top;
    }
    return top;
}
/* Reuse the host allocation policy already tested while pinning the
 * experts. A registered mapping is zero-filled and has the same lifetime
 * as a download buffer. Fall back on the first unsuccessful registration. */
static CcBuf *q38fx_mapped_plane(size_t bytes, int *local) {
    if (*local) {
        CcBuf *p = cc_buf(bytes, CC_POOL);
        if (p) return p;
        *local = 0;
    }
    return cc_buf(bytes, CC_DOWN);
}
/* Divide the same window among attention layers only during decode.
 * The selected rows come first, then the per-layer slots. Leave room at
 * the end of the last head for one tag and one pending position per slot. */
static int q38fx_kv_slots(int cap, int rows, int layers, int budget) {
    if (rows < 2 || cap <= rows || layers <= 0 || layers > Q38_LAYERS) return 0;
    const size_t fit = (size_t)(cap - rows) * 512 / (512 + 8) / layers;
    int span = 1;
    while ((size_t)span * 2 <= fit) span *= 2;
    return budget > 0 && span >= budget ? span : 0;
}
static int q38fx_kv_span(int cap, int rows, int layers) {
    return q38fx_kv_slots(cap, rows, layers, rows);
}
static void q38fx_kv_cache_init(Q38FlashChain *ch, const Cfg *c, int cap) {
    const ColiCudaChainOps *ops = cc_ops();
    if (c->kv_heads != 2 || c->head_dim != 256 || !ch->attn_ord || !ops ||
        ops->size < offsetof(ColiCudaChainOps, kv_cache) + sizeof ops->kv_cache || !ops->kv_cache) return;
    /* The selector includes its count and the last partial block.
     * Collisions of that block are safe: the two kernels gather all
     * readers before replacing a slot. Keep the full selector stride. */
    const int span = q38fx_kv_slots(cap, q38fx_selrow(c), ch->n_attn, c->idx_budget);
    const size_t bytes = (size_t)span * ch->n_attn * 8, plane = cc_bytes(ch->kv_window_k);
    if (!span || bytes >= plane) return;
    ch->kv_tags = cc_slice(ch->kv_window_k, plane - bytes, bytes);
    if (ch->kv_tags) ch->kv_span = span;
}
/* Only trade a fitting device mirror for host pages under substantial
 * pressure. Require room for the embedding table without reclaiming its
 * pages, and budget up to 1.25 ms for a completely cold list of rows. */
static int q38fx_kv_trade(size_t arena, size_t full, size_t host, double free_bytes, double ple,
                          int layers, int selected, double gbs) {
    return arena && full < arena && full > arena / 2 && free_bytes > (double)host + ple + 4.e9 &&
           layers > 0 && selected > 0 && isfinite(gbs) && gbs >= 19. &&
           (double)layers * selected * 2 * 2 * 512 <= 1250000. * gbs;
}
static double q38fx_kv_ple_bytes(const Model *m) {
    if (m->ple_pack.rows) return 0.;   /* already resident and charged */
    double ple = m->ple_gg ? (double)m->ple_gg->nbytes : 0.;
    for (int p = 0; !m->ple_gg && p < m->ple_part_count; p++)
        if (m->ple_parts[p]) ple += (double)m->ple_parts[p]->nbytes;
    return ple;
}
/* Available RAM already excludes the planes pinned during an earlier
 * segment. Charge only the missing planes against that smaller figure. */
static size_t q38fx_kv_missing(const Q38FlashChain *ch, size_t host) {
    if (!ch->kv_made || host != (size_t)ch->n_attn * (2 * ch->kv_plane + ch->kv_index)) return host;
    for (int i = 0; i < ch->kv_made; ++i)
        if (ch->kv_build[i]) host -= cc_bytes(ch->kv_build[i]);
    return host;
}
static int q38fx_kv_offload(const Q38FlashChain *ch, const Model *m, size_t full, size_t host) {
    const Cfg *c = &m->c;
    if (full <= ch->ar_bytes / 2 || !ch->pool_local || !ch->q38_auto || !ch->kvh ||
        c->kv_heads != 2 || c->head_dim != 256 || c->idx_ratio != 4 ||
        !q38fx_kv_span(m->kv_cap, q38fx_selrow(c), ch->n_attn)) return 0;
    const ColiCudaChainOps *ops = cc_ops();
    if (!ops || ops->size < offsetof(ColiCudaChainOps, kv_cache) + sizeof ops->kv_cache || !ops->kv_cache)
        return 0;
    return q38fx_kv_trade(ch->ar_bytes, full, q38fx_kv_missing(ch, host),
                          compat_mem_available_gb() * 1.e9, q38fx_kv_ple_bytes(m),
                          ch->n_attn, q38fx_selrow(c) - 1, ch->prefetch_gbs);
}
static int q38fx_fast_link(const Q38FlashChain *ch);
/* Hold the first group in a short device mirror only if it occupies
 * no more than the final mapped window. Its rows can then be published
 * while switching to the host planes prepared during that group. */
static int q38fx_first_mirror(int need, int group, int cap, int layers) {
    if (need <= 16640 || need != group || group >= 32768 || cap <= 65536 + 256 ||
        layers <= 0 || layers > Q38_LAYERS) return 0;
    const size_t first = (size_t)need + 256;
    const size_t mirror = (first * 2560 + (first / 4 + 1) * 512) * layers;
    const size_t window = (size_t)cap * 2048 + ((size_t)cap / 4 + 1) * 512 * layers;
    return mirror <= window ? (int)first : 0;
}
/* Pin the future host mirror one plane at a time while the first
 * segment still runs on GPU. Until the last growth step these buffers
 * never own live rows or participate in a graph. */
static void q38fx_kv_plan_build(Model *m, int end) {
    Q38FlashChain *ch = q38fx_of(m);
    const Cfg *c = &m->c;
    int cap = m->kv_cap;
    if (!ch || !ch->ok || ch->failed || !ch->q38_auto || !ch->kc_base || !ch->kvh ||
        !ch->ar_view || !ch->pool_local || ch->pool_n != Q38_KEYS || ch->promo_partial ||
        ch->mtp_on || g_q38_mux_slots > 1 || m->mux_rows || ch->kv_window_k ||
        ch->kv_made || ch->kv_want || ch->cap > 16640 || ch->n_attn < 1 || ch->n_attn > Q38_LAYERS ||
        (!ch->verify_store && ch->snap_slots > 1) ||
        end <= 65536 + 256 || end > cap || c->kv_heads != 2 || c->head_dim != 256 ||
        c->idx_dim != 128 || c->idx_ratio != 4 || !q38fx_layer_major() ||
        !q38_cuda_option("COLI_CUDA_Q38_MAPPED_KV", 1) || !q38_cuda_option("COLI_CUDA_Q38_KV_STEPS", 1)) return;
    size_t plane = q38fx_pad256((size_t)cap * 1024);
    size_t idx = q38fx_pad256((size_t)cap * 512);
    size_t pool = q38fx_pad256((size_t)(cap / 4 + 1) * 512);
    size_t host = (size_t)ch->n_attn * (2 * plane + idx);
    size_t full = host + (size_t)ch->n_attn * pool;
    const size_t dev = 2 * plane + (size_t)ch->n_attn * pool;
    if (dev >= ch->ar_bytes || ch->ar_bytes - dev < ch->ar_bytes / 3) return;
    if (full >= ch->ar_bytes || ch->ar_bytes - full < ch->ar_bytes / 3) {
        if (!q38fx_fast_link(ch) || !(compat_mem_available_gb() * 1.e9 > host + 4.e9)) return;
    } else if (!q38fx_kv_offload(ch, m, full, host)) return;
    ch->kv_want = 3 * ch->n_attn;
    ch->kv_plane = plane;
    ch->kv_index = idx;
}
static void q38fx_kv_build_plane(Q38FlashChain *ch) {
    const int k = ch->kv_made;
    if (k >= ch->kv_want || k >= 3 * Q38_LAYERS) return;
    const size_t bytes = k % 3 == 2 ? ch->kv_index : ch->kv_plane;
    CcBuf *p = bytes >= (16u << 20) ? cc_buf(bytes, CC_KV_PLANE) : NULL;
    if (!p) p = cc_buf(bytes, CC_POOL);
    if (!p) { ch->kv_want = 0; return; }
    ch->kv_build[ch->kv_made++] = p;
}
static CcBuf *q38fx_kv_take_plane(Q38FlashChain *ch, int slot, size_t bytes, int *local) {
    if ((unsigned)slot < (unsigned)ch->kv_made && ch->kv_build[slot] && cc_bytes(ch->kv_build[slot]) == bytes) {
        CcBuf *p = ch->kv_build[slot]; ch->kv_build[slot] = NULL; return p;
    }
    return q38fx_mapped_plane(bytes, local);
}
/* A full mirror would displace the resident experts or exceed the arena.
 * The sparse selector reads every pooled key, so keep those on the device.
 * The raw planes can live in mapped, page-locked memory. Prefill reuses one
 * layer of device storage. Single steps read only the selected KV rows.
 * Only the last growth step uses this layout. No conversion of live rows. */
static int q38fx_mirror_mapped(Q38FlashChain *ch, Model *m, size_t bk, size_t bi, size_t bp) {
    const Cfg *c = &m->c;
    const int L = c->layers, top = m->kv_cap, ID = c->idx_dim;
    const size_t host = (size_t)ch->n_attn * (2 * bk + bi);
    const size_t dev = 2 * bk + (size_t)ch->n_attn * bp;
    if (!ch->q38_auto || !ch->kc_base || !ch->kvh || (c->head_dim & 1) || L != Q38_LAYERS ||
        ch->pool_n != Q38_KEYS || ch->promo_partial || ch->mtp_on || g_q38_mux_slots > 1 ||
        ch->kv_window_k || ch->cap >= top || !ch->n_attn || dev >= ch->ar_bytes ||
        ch->ar_bytes - dev < ch->ar_bytes / 3 ||
        !q38_cuda_option("COLI_CUDA_Q38_MAPPED_KV", 1) ||
        !(compat_mem_available_gb() * 1.e9 > q38fx_kv_missing(ch, host) + 4.e9)) return 0;
    const size_t floor = ch->ar_bytes - dev, head = (size_t)c->head_dim / 2;
    int changed = 0;
    struct { CcBuf *k, *v, *idx, *pool; } next[Q38_LAYERS] = {0};
    CcBuf *wk = cc_slice(ch->ar_view, floor, bk);
    CcBuf *wv = cc_slice(ch->ar_view, floor + bk, bk);
    if (!wk || !wv) goto fail;
    size_t off = floor + 2 * bk;
    int local = ch->pool_local, slot = 0;
    for (int i = 0; i < L; i++) if (q38fx_attn_at(c, i)) {
        int n = ch->kv_valid[i], p = ch->pk_valid[i];
        if (n < 0 || p < 0 || n > ch->cap || p > top - n) goto fail;
        next[i].k = q38fx_kv_take_plane(ch, slot++, bk, &local);
        next[i].v = q38fx_kv_take_plane(ch, slot++, bk, &local);
        next[i].idx = q38fx_kv_take_plane(ch, slot++, bi, &local);
        next[i].pool = cc_slice(ch->ar_view, off, bp);
        if (!next[i].k || !next[i].v || !next[i].idx || !next[i].pool) goto fail;
        off += bp;
    }
    if (off != ch->ar_bytes) goto fail;
    changed = 1;
    if (!q38fx_arena_lower_floor(ch, m, floor)) goto fail;
    /* A new pool can overlap another layer's old arena slice. Save all
     * live rows first, using the unused tail of each raw index for its pool. */
    if (!cc_begin()) goto fail;
    int ok = 1;
    for (int i = 0; i < L && ok; i++) if (next[i].k) {
        const size_t n = ch->kv_valid[i], p = ch->pk_valid[i];
        for (int h = 0; h < c->kv_heads && n && ok; h++) {
            size_t dst = h * head * top, src = h * head * ch->cap;
            ok = cc_copy(next[i].k, dst, ch->kc[i], src, n * head) &&
                 cc_copy(next[i].v, dst, ch->vc[i], src, n * head);
        }
        ok = ok && (!n || cc_copy(next[i].idx, 0, ch->ik[i], 0, n * ID)) &&
             (!p || cc_copy(next[i].idx, n * ID, ch->pk[i], 0, p * ID));
    }
    if (!cc_submit(1) || !ok || !cc_begin()) goto fail;
    for (int i = 0; i < L && ok; i++) if (next[i].k) {
        const size_t n = ch->kv_valid[i], p = ch->pk_valid[i];
        ok = cc_zero(next[i].pool, 0, bp / 4) &&
             (!p || cc_copy(next[i].pool, 0, next[i].idx, n * ID, p * ID));
    }
    if (!cc_submit(1) || !ok) goto fail;
    q38fx_graph_invalidate(ch);
    for (int i = 0; i < L; i++) if (next[i].k) {
        if (ch->kc[i] != ch->kc_base[i]) {
            cc_free(ch->kc[i]); cc_free(ch->vc[i]); cc_free(ch->ik[i]); cc_free(ch->pk[i]);
        }
        ch->kc[i] = next[i].k; ch->vc[i] = next[i].v;
        ch->ik[i] = next[i].idx; ch->pk[i] = next[i].pool;
    }
    ch->kv_window_k = wk; ch->kv_window_v = wv; ch->kv_window_end = 0;
    q38fx_kv_cache_init(ch, c, top);
    ch->ar_kv_lo = ch->ar_perm_lo = ch->ar_scratch_lo = ch->ar_floor = floor;
    ch->cap = top; ch->snap_valid = 0;
    return 1;
fail:
    cc_free(wk); cc_free(wv);
    for (int i = 0; i < L; i++) {
        cc_free(next[i].k); cc_free(next[i].v); cc_free(next[i].idx); cc_free(next[i].pool);
    }
    /* A refused allocation leaves the old mirror usable. An error after
     * moving the arena floor may already have changed the old layout. */
    return changed ? -1 : 0;
}
/* the K/V, index-key and pooled-key mirrors at the host's capacity (or grown in steps from the arena tail) */
static int q38fx_large_group(Model *m, int end);
static int q38fx_mirror_need(Q38FlashChain *ch, Model *m, int need_pos) {
    Cfg *c = &m->c; int L = c->layers, KVH = c->kv_heads, D = c->head_dim, kvo = KVH * D, ID = c->idx_dim;
    const int R = c->idx_ratio > 0 ? c->idx_ratio : 1, top = m->kv_cap;
    if (ch->kv_shared) return ch->cap == top && need_pos <= top;
    const int use_loan = (ch->ar_view != NULL && !ch->mtp_on && g_q38_mux_slots <= 1 && top > Q38FX_KV_BASE_CAP);
    int target = use_loan ? q38fx_mirror_step_cap(top, need_pos > 1 ? need_pos : 1) : top;
    if (use_loan && need_pos > 16640 && top > 33024) {
        if (ch->cap >= need_pos && ch->cap <= top) return 1;
        if (q38_cuda_option("COLI_CUDA_Q38_KV_STEPS", ch->q38_auto)) {
            const CcBuf *buf = ch->ar_hid_loan ? ch->dm_hid_base : ch->dm_hid;
            if (buf) target = q38fx_mirror_long_cap(c, ch->kvh, top, need_pos, cc_bytes(buf));
            if (target < top && ch->prompt_end > 65536 + 256 && !ch->kv_window_k && ch->pool_n == Q38_KEYS) {
                /* The final window can be smaller than the second full
                 * mirror. Use it now when the prompt must reach it. */
                const int group = q38fx_large_group(m, ch->prompt_end);
                if (group > 0 && group < 32768) {
                    const int first = ch->kv_want && !ch->kv_made && ch->cap <= 16640 ?
                        q38fx_first_mirror(need_pos, group, top, ch->n_attn) : 0;
                    target = first ? first : top;
                }
            }
        }
    }
    if (ch->cap >= target && (!use_loan ? ch->cap == top : ch->cap <= top)) return 1;

    /* Initial base mirror allocation (<= 4352 positions when loan is active, else full m->kv_cap) */
    if (!use_loan || target <= Q38FX_KV_BASE_CAP || ch->cap == 0) {
        const int bcap = use_loan ? (top < Q38FX_KV_BASE_CAP ? top : Q38FX_KV_BASE_CAP) : top;
        const int nb0 = bcap / R + 1;
        if (ch->base_kv_cap != bcap) {
            if (use_loan && !ch->kc_base) {
                ch->kc_base = (CcBuf **)calloc((size_t)(L + 1), sizeof(CcBuf *));
                ch->vc_base = (CcBuf **)calloc((size_t)(L + 1), sizeof(CcBuf *));
                ch->ik_base = (CcBuf **)calloc((size_t)(L + 1), sizeof(CcBuf *));
                ch->pk_base = (CcBuf **)calloc((size_t)(L + 1), sizeof(CcBuf *));
                if (!ch->kc_base || !ch->vc_base || !ch->ik_base || !ch->pk_base) return 0;
            }
            for (int i = 0; i < L + (ch->mtp_on ? 1 : 0); i++) {
                if (!q38fx_attn_at(c, i)) continue;
                cc_free(ch->kc[i]); cc_free(ch->vc[i]); cc_free(ch->ik[i]); cc_free(ch->pk[i]);
                ch->kv_valid[i] = ch->pk_valid[i] = 0;
                if (ch->kv_host_synced) ch->kv_host_synced[i] = 0;
                ch->kc[i] = cc_buf((size_t)kvo * bcap * (ch->kvh ? 2 : 4), CC_DEV);
                ch->vc[i] = cc_buf((size_t)kvo * bcap * (ch->kvh ? 2 : 4), CC_DEV);
                ch->ik[i] = cc_buf((size_t)ID * bcap * 4, CC_DEV);
                ch->pk[i] = cc_buf((size_t)ID * nb0 * 4, CC_DEV);
                if (!ch->kc[i] || !ch->vc[i] || !ch->ik[i] || !ch->pk[i]) { q38fx_mirror_free(ch, c); return 0; }
                if (use_loan && ch->kc_base) {
                    ch->kc_base[i] = ch->kc[i]; ch->vc_base[i] = ch->vc[i];
                    ch->ik_base[i] = ch->ik[i]; ch->pk_base[i] = ch->pk[i];
                }
            }
            ch->cap = bcap;
            if (use_loan) ch->base_kv_cap = bcap;
            q38fx_graph_invalidate(ch);
        }
        if (ch->cap >= target) return 1;
    }

    /* Grow above Q38FX_KV_BASE_CAP into [new_kv_lo, ar_bytes) inside ch->ar_view */
    q38fx_arena_scratch_release(ch, m);
    CcBuf *stg = ch->dm_hid_base ? ch->dm_hid_base : ch->dm_hid;
    const size_t el_b = (size_t)(ch->kvh ? 2 : 4);
    if (ch->kc_base && cc_bytes(stg) < q38fx_mirror_move_bytes(c, ch->kvh, ch->cap)) {
        /* An existing arena slice can overlap its replacement. Decline
         * before touching any live rows if the scratch buffer went away. */
        const size_t planes = 2 * q38fx_pad256((size_t)kvo * ch->cap * el_b);
        for (int i = 0; i < L; i++) {
            if (!q38fx_attn_at(c, i) || ch->kc[i] == ch->kc_base[i] || ch->kv_valid[i] <= 0) continue;
            const size_t live = (size_t)ch->kv_valid[i] + ch->pk_valid[i];
            if (cc_bytes(stg) < planes + live * ID * 4) return 0;
        }
    }
    const int nb_t = target / R + 1;
    const size_t bk = q38fx_pad256((size_t)kvo * target * el_b);
    const size_t bi = q38fx_pad256((size_t)ID * target * 4);
    const size_t bp = q38fx_pad256((size_t)ID * nb_t * 4);
    const size_t per_l = 2 * bk + bi + bp;
    size_t kv_tot = 0;
    for (int i = 0; i < L; i++) if (q38fx_attn_at(c, i)) kv_tot += per_l;
    const int extra_snaps = !ch->verify_store && ch->snap_slots > 1 ? ch->snap_slots - 1 : 0;
    const size_t snap_b = q38fx_pad256(q38fx_dn_slot_bytes(c));
    const size_t tot_perm = kv_tot + (size_t)extra_snaps * snap_b;
    const int required = tot_perm >= ch->ar_bytes || ch->ar_bytes - tot_perm < ch->ar_bytes / 3;
    if (use_loan && target == top && !extra_snaps &&
        (required || q38fx_kv_offload(ch, m, tot_perm, (size_t)ch->n_attn * (2 * bk + bi)))) {
        const int mapped = q38fx_mirror_mapped(ch, m, bk, bi, bp);
        q38fx_kv_stop_build(ch);
        if (mapped) return mapped > 0;
    }
    if (target == top && ch->kv_made) q38fx_kv_stop_build(ch);
    if (required) return 0;
    if (!q38fx_arena_lower_floor(ch, m, ch->ar_bytes - tot_perm)) return 0;

    const size_t new_kv_lo = ch->ar_bytes - kv_tot;
    const size_t new_perm_lo = new_kv_lo - (size_t)extra_snaps * snap_b;
    size_t cur_off = new_kv_lo;
    const int old_cap = ch->cap;
    for (int i = 0; i < L; i++) {
        if (!q38fx_attn_at(c, i)) continue;
        CcBuf *nk = cc_slice(ch->ar_view, cur_off, (size_t)kvo * target * el_b); cur_off += bk;
        CcBuf *nv = cc_slice(ch->ar_view, cur_off, (size_t)kvo * target * el_b); cur_off += bk;
        CcBuf *ni = cc_slice(ch->ar_view, cur_off, (size_t)ID * target * 4);     cur_off += bi;
        CcBuf *np = cc_slice(ch->ar_view, cur_off, (size_t)ID * nb_t * 4);       cur_off += bp;
        if (!nk || !nv || !ni || !np) { cc_free(nk); cc_free(nv); cc_free(ni); cc_free(np); return 0; }
        int valid = ch->kv_valid[i] < old_cap ? ch->kv_valid[i] : old_cap;
        if (valid > target) valid = target;
        int pkv = ch->pk_valid[i] < (old_cap / R + 1) ? ch->pk_valid[i] : (old_cap / R + 1);
        if (pkv > nb_t) pkv = nb_t;

        /* The base allocation is disjoint. Only arena slices need a copy. */
        const int use_stg = valid > 0 && ch->kc_base && ch->kc[i] != ch->kc_base[i];
        size_t sk_f = 0, sv_f = q38fx_pad256((size_t)kvo * old_cap * el_b) / 4, si_f = 2 * sv_f, sp_f = si_f + (size_t)valid * ID;
        int ok = cc_begin();
        if (ok && use_stg) {
            ok = cc_copy(stg, sk_f, ch->kc[i], 0, ((size_t)kvo * old_cap * el_b) / 4) &&
                 cc_copy(stg, sv_f, ch->vc[i], 0, ((size_t)kvo * old_cap * el_b) / 4) &&
                 cc_copy(stg, si_f, ch->ik[i], 0, (size_t)valid * ID) &&
                 (pkv <= 0 || cc_copy(stg, sp_f, ch->pk[i], 0, (size_t)pkv * ID));
        }
        ok = ok && cc_zero(nk, 0, cc_bytes(nk) / 4) && cc_zero(nv, 0, cc_bytes(nv) / 4) &&
             cc_zero(ni, 0, cc_bytes(ni) / 4) && cc_zero(np, 0, cc_bytes(np) / 4);
        if (ok && valid > 0) {
            if (ch->kvh && (D & 1)) { ok = 0; }
            else {
                CcRegion rk[64], rv[64];
                CcBuf *src_k = use_stg ? stg : ch->kc[i], *src_v = use_stg ? stg : ch->vc[i];
                const size_t div = ch->kvh ? 2u : 1u;
                const size_t base_k = use_stg ? sk_f : 0, base_v = use_stg ? sv_f : 0;
                for (int h = 0; h < KVH; h++) {
                    rk[h] = (CcRegion){((size_t)h * target * D) / div, base_k + ((size_t)h * old_cap * D) / div, ((size_t)valid * D) / div};
                    rv[h] = (CcRegion){((size_t)h * target * D) / div, base_v + ((size_t)h * old_cap * D) / div, ((size_t)valid * D) / div};
                }
                /* These planes already hold halves. Copy two per word
                 * without rounding the data a second time. */
                ok = cc_copy_regions(nk, src_k, rk, KVH) && cc_copy_regions(nv, src_v, rv, KVH) &&
                     cc_copy(ni, 0, use_stg ? stg : ch->ik[i], use_stg ? si_f : 0, (size_t)valid * ID) &&
                     (pkv <= 0 || cc_copy(np, 0, use_stg ? stg : ch->pk[i], use_stg ? sp_f : 0, (size_t)pkv * ID));
            }
        }
        if (!ok || !cc_submit(1)) { cc_free(nk); cc_free(nv); cc_free(ni); cc_free(np); return 0; }
        if (!ch->kc_base || ch->kc[i] != ch->kc_base[i]) {
            cc_free(ch->kc[i]); cc_free(ch->vc[i]); cc_free(ch->ik[i]); cc_free(ch->pk[i]);
        }
        ch->kc[i] = nk; ch->vc[i] = nv; ch->ik[i] = ni; ch->pk[i] = np;
    }
    /* Re-bind any active on-demand speculative DeltaNet snapshot slots right below new_kv_lo (snap_valid==0 between turns) */
    for (int sl = 1; sl <= extra_snaps; sl++) {
        cc_free(ch->dn_snap_arena[sl]); ch->dn_snap_arena[sl] = NULL;
        CcBuf *sar = cc_slice(ch->ar_view, new_perm_lo + (size_t)(sl - 1) * snap_b, q38fx_dn_slot_bytes(c));
        if (!sar || !q38fx_dn_slot_bind(sar, &ch->dn_snap_arena[sl], ch->rec_snap[sl], ch->ring_snap[sl], c)) return 0;
    }
    ch->ar_kv_lo = new_kv_lo;
    ch->ar_perm_lo = ch->ar_scratch_lo = ch->ar_floor = new_perm_lo;
    ch->cap = target;
    ch->snap_valid = 0;
    q38fx_graph_switch(ch);
    return 1;
}
static int q38fx_mirror(Q38FlashChain *ch, Model *m) {
    return q38fx_mirror_need(ch, m, m->kv_len > 0 ? m->kv_len : Q38FX_KV_BASE_CAP);
}
static int q38fx_scratch(Q38FlashChain *ch, Model *m, int rows) {
    Cfg *c = &m->c; int H = c->hidden;
    int Ep = c->ngram_heads * c->ngram_head_dim; if (Ep < 1) Ep = 1;
    size_t r = (size_t)rows;
    int need_rows = ch->rows < rows;
    if (need_rows) { q38fx_graph_invalidate(ch); ch->rows = rows; }   /* kvd's stride follows */
    if (!q38fx_bufs(ch, m, ch->rows)) return 0;
    if (need_rows) {
        float *hr = realloc(ch->host_routed, r * H * sizeof(float)), *he;
        if (!hr) return 0;
        ch->host_routed = hr;
        he = realloc(ch->host_emb, r * Ep * sizeof(float));
        if (!he) return 0;
        ch->host_emb = he;
    }
    return 1;
}

/* State between the host and the device.
 *
 * kv_valid and pk_valid say how much of the host's K/V and pooled keys
 * the device can reuse. DeltaNet state and the convolution rings go the
 * other way. Sync them before the host saves a prefix, and upload them
 * after a restore. If the device is lost, q38fx_recover rebuilds from the
 * prefix on the CPU. COLI_CUDA_CHAIN_FAULT selects a frame to fail. */
static void q38_layer_forward(Model *m,int i,float *hyper,const int *ids,int S,int pos_base,
                              float *mixed,float *inject,float *block);
static void q38_embed_row(Model *m,int id,int abs_pos,float *out);
/* The slots q38fx_dm_recheck gave the layers' RAM caches, taken back where the host computes routed experts
 * again (the frame's buffers refused, the device lost): the gateway's plan sized the caches for the RAM, and
 * with every expert on the card nothing has filled them. A cache with experts in it keeps its slots. */
static void q38fx_dm_caps_back(Q38FlashChain *ch, Model *m) {
    if (!ch || !ch->dm_cap0) return;
    for (int i = 0; i < m->c.layers; i++)
        if (m->cache[i].cap != ch->dm_cap0[i] && !m->cache[i].n) (void)q38_cache_slots_set(&m->cache[i], ch->dm_cap0[i]);
    free(ch->dm_cap0); ch->dm_cap0 = NULL;
}
/* The device was lost with the newest DeltaNet state, conv rings and PLE ring on it.
 * The host's K/V/index rows are canonical, those are not: rebuild them on the CPU by
 * running the `upto` positions the prefix record names (the PLE n-gram history replayed
 * with them), then leave the chain off. */
static void q38fx_recover(Model *m, int upto) {
    m->zero_rec = NULL;
    Q38FlashChain *ch = q38fx_of(m);
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, C = c->hc_count, nl = c->layers;
    int ple = c->ple_layer >= 0 && c->ple_layer < nl;
    g_cuda_chain = 0;
    if (ch) { ch->failed = 1; ch->dn_where = Q38FX_HOST; ch->host_zero = 0; ch->snap_valid = 0; q38fx_dm_caps_back(ch, m); }
    for (int i = 0; i < nl; i++) {
        if (c->is_attn[i]) continue;
        memset(m->DN_rec[i], 0, (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim * sizeof(float));
        memset(m->DN_conv[i], 0, (size_t)c->dn_conv_dim * (c->dn_convk - 1) * sizeof(float));
    }
    if (ple && m->PLE_conv_state) memset(m->PLE_conv_state, 0, q38fx_ple_cells(c) * sizeof(float));
    if (ple && m->ple_history) m->ple_history_len = 0;
    if (upto <= 0) return;
    if (m->kvp.tainted || m->kvp.len < upto || !m->kvp.fed)
        q38fx_fatal("the device was lost with a recurrent state its token ids do not describe (an image)");
    fprintf(stderr, "[chain] qwen38: the device was lost; rebuilding the state of %d positions on the CPU, "
                    "which runs from here on\n", upto);
    int *ids = (int *)malloc((size_t)upto * sizeof(int));
    float *hyper = falloc((int64_t)upto * W), *mixed = falloc((int64_t)upto * H);
    float *inject = falloc((int64_t)upto * C), *block = falloc((int64_t)upto * H);
    if (!ids) { fprintf(stderr, "OOM rebuilding the state\n"); exit(1); }
    memcpy(ids, m->kvp.fed, (size_t)upto * sizeof(int));
    for (int s = 0; s < upto; s++) {
        float *e = hyper + (int64_t)s * W;
        q38_embed_row(m, ids[s], s, e);
        for (int b = 1; b < C; b++) memcpy(e + (int64_t)b * H, e, (size_t)H * sizeof(float));
    }
    float *pref = m->ple_pref; int pref_rows = m->ple_pref_rows, snap = m->snap_rows, rowwise = g_q38_rowwise;
    m->ple_pref = NULL; m->ple_pref_rows = 0; m->snap_rows = 0; g_q38_rowwise = 0;
    for (int i = 0; i < nl; i++) q38_layer_forward(m, i, hyper, ids, upto, 0, mixed, inject, block);
    free(m->ple_pref);
    m->ple_pref = pref; m->ple_pref_rows = pref_rows; m->snap_rows = snap; g_q38_rowwise = rowwise;
    free(ids); free(hyper); free(mixed); free(inject); free(block);
}
static int q38fx_sync_one(Model *m, Q38FlashChain *ch) {
    if (!ch || !ch->ok || ch->dn_where != Q38FX_DEV) return 1;
    m->zero_rec = NULL;
    Cfg *c = &m->c;
    size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    int ok = 1;
    for (int i = 0; i < c->layers && ok; i++) {
        if (c->is_attn[i]) continue;
        ok = cc_read(ch->rec[i], 0, m->DN_rec[i], nr * 4) && cc_read(ch->ring[i], 0, m->DN_conv[i], nc * 4);
    }
    if (ok && ch->ple_ring && m->PLE_conv_state)
        ok = cc_read(ch->ple_ring, (size_t)ch->ple_slot[0] * q38fx_ple_cells(c), m->PLE_conv_state, q38fx_ple_cells(c) * 4);
    if (ok) ch->dn_where = Q38FX_BOTH;
    return ok;
}
static void q38fx_sync_host(Model *m) {
    if (!q38fx_sync_one(m, q38fx_of(m))) q38fx_recover(m, m->kv_len);
}
/* A prompt-end snapshot of the state the card holds: its DeltaNet states and PLE ring copied
 * into mapped memory by the stream itself, nothing waited for; q38fx_snap_take hands them over
 * once they are needed (a later prompt's restore, a parked conversation). The host's copies
 * after the prompt's last frame came to 25 ms before its first token (a 470-token prompt of
 * Qwen3.8-Flash-Next on an RTX PRO 4000: 36 layers' states, 118 MB, read one by one, then
 * copied again into the cache). 0: not taken (the host's copy then). */
/* a snapshot's floats: every DeltaNet layer's state and conv ring, then the PLE ring */
static size_t q38fx_snap_floats(const Q38FlashChain *ch, const Model *m) {
    const Cfg *c = &m->c;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    size_t total = ch->ple_ring && m->PLE_conv_state ? q38fx_ple_cells(c) : 0;
    for (int i = 0; i < c->layers; i++) if (!c->is_attn[i]) total += nr + nc;
    return total;
}
static int q38fx_snap_down(Model *m) {
    Q38FlashChain *ch = g_cuda_chain ? q38fx_of(m) : NULL;
    if (!ch || !ch->ok || ch->failed || ch->dn_where != Q38FX_DEV) { if (ch) ch->ans_snap_ready = 0; return 0; }
    Cfg *c = &m->c;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    const size_t np = ch->ple_ring && m->PLE_conv_state ? q38fx_ple_cells(c) : 0;
    const int from_ans = ch->ans_snap_ready;
    ch->ans_snap_ready = 0;
    size_t o = 0;
    ch->ps_valid = 0;
    if (!cc_reserve(&ch->ps, q38fx_snap_floats(ch, m) * 4, CC_DOWN)) return 0;
    int ok = cc_begin();
    CcBuf **srec = from_ans ? ch->rec_snap[0] : ch->rec, **sring = from_ans ? ch->ring_snap[0] : ch->ring;
    for (int i = 0; i < c->layers && ok; i++) {
        if (c->is_attn[i]) continue;
        ok = cc_copy(ch->ps, o, srec[i], 0, nr) && cc_copy(ch->ps, o + nr, sring[i], 0, nc);
        o += nr + nc;
    }
    if (ok && np) ok = cc_copy(ch->ps, o, ch->ple_ring, (size_t)ch->ple_slot[from_ans ? 1 : 0] * np, np);
    ok = ok && cc_submit(0);
    if (!ok) { if (cc_lost()) q38fx_recover(m, m->kv_len); return 0; }
    ch->ps_valid = 1;
    return 1;
}
/* the snapshot q38fx_snap_down took, into the cache's arrays (a DeltaNet layer's recurrent state
 * and conv ring, the PLE ring): 0 where there is none or the device is gone */
static int q38fx_snap_take(Model *m, float **rec, float **conv, float *ple) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!ch || !ch->ps_valid || !cc_finish()) return 0;
    Cfg *c = &m->c;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    const float *p = (const float *)cc_ptr(ch->ps);
    size_t o = 0;
    for (int i = 0; i < c->layers; i++) {
        if (c->is_attn[i]) continue;
        memcpy(rec[i], p + o, nr * 4); memcpy(conv[i], p + o + nr, nc * 4);
        o += nr + nc;
    }
    if (ple && ch->ple_ring && m->PLE_conv_state) memcpy(ple, p + o, q38fx_ple_cells(c) * 4);
    ch->ps_valid = 0;
    return 1;
}

/* A reset may change how the next prompt stages weights and saves its state. */
static int q38fx_snap_up_on(void) { const char *e = getenv("COLI_CUDA_CHAIN_SNAP_UP"); return !(e && *e == '0'); }
static int q38fx_stage_fifo_on(void) { const char *e = getenv("COLI_CUDA_CHAIN_STAGE_FIFO"); return !(e && *e == '0'); }
static int q38fx_prefill_async_on(void) { const char *e = getenv("COLI_CUDA_CHAIN_PREFILL_ASYNC"); return !(e && *e == '0'); }
static int q38fx_rows_stage_async_on(void) { const char *e = getenv("COLI_CUDA_CHAIN_ROWS_STAGE_ASYNC"); return !(e && *e == '0'); }
static int q38fx_verify_reuse_on(void) { const char *e = getenv("COLI_CUDA_CHAIN_VERIFY_REUSE"); return !(e && *e == '0'); }
#define Q38FX_VB_MAX 16
#define Q38FX_VB_FIT (-1)
static int q38fx_verify_banks_max(const Q38FlashChain *ch, const Model *m) {
    const char *e = getenv("COLI_CUDA_CHAIN_VERIFY_BANKS");
    const int hi_res = q38fx_hi_res(ch, m);
    const int v = (e && *e) ? atoi(e) : (hi_res ? 4 : 8);
    int p = 2;
    while (p * 2 <= v && p * 2 <= Q38FX_VB_MAX) p *= 2;
    return p;
}
/* Region A must be able to spill every route of one layer. A single
 * decode row can keep another complete layer for promotions without
 * reserving the worst-case multi-row tail and 128 MiB of linear space.
 * The banks use only the remaining bytes of the existing stage. */
static int q38fx_stage_banks(int limit, size_t usable, size_t bank_bytes,
                             size_t max_tail, size_t tail, int single) {
    const size_t reserve = single ? tail : max_tail;
    const size_t linear = single ? tail : (size_t)128 << 20;
    if (!bank_bytes || !reserve || reserve >= usable || linear >= usable - reserve) return 0;
    const size_t room = usable - reserve - linear;
    /* Each bank has its own lane in the upper half warp. After reserving
     * both linear areas, every whole bank can retain a routed expert. */
    if (limit == Q38FX_VB_FIT && single) {
        const size_t fit = room / bank_bytes;
        if (fit < 2) return 0;
        return fit < Q38FX_VB_MAX ? (int)fit : Q38FX_VB_MAX;
    }
    if (limit == Q38FX_VB_FIT) limit = 8;
    for (int nb = limit; nb >= 2; nb >>= 1) {
        if (bank_bytes <= room / (size_t)nb) return nb;
        if (single && nb == 4 && bank_bytes <= room / 3) return 3;
    }
    return 0;
}
/* Restore straight from the pinned snapshot. Leave ps_valid set so a
 * later restore or q38_ps_save can still read the same snapshot. */
static int q38fx_snap_up(Model *m) {
    Q38FlashChain *ch = g_cuda_chain ? q38fx_of(m) : NULL;
    if (!ch || !ch->ok || ch->failed || !ch->ps_valid || !ch->ps || !q38fx_snap_up_on()) return 0;
    Cfg *c = &m->c;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    const size_t np = ch->ple_ring && m->PLE_conv_state ? q38fx_ple_cells(c) : 0;
    if (cc_bytes(ch->ps) < q38fx_snap_floats(ch, m) * 4) return 0;
    size_t o = 0;
    int ok = cc_begin();
    for (int i = 0; i < c->layers && ok; i++) {
        if (c->is_attn[i]) continue;
        ok = cc_copy(ch->rec[i], 0, ch->ps, o, nr) && cc_copy(ch->ring[i], 0, ch->ps, o + nr, nc);
        o += nr + nc;
    }
    if (ok && np) ok = cc_copy(ch->ple_ring, (size_t)ch->ple_slot[0] * np, ch->ps, o, np);
    ok = ok && cc_submit(0);
    if (!ok) { if (cc_lost()) q38fx_recover(m, m->kv_len); return 0; }
    ch->dn_where = Q38FX_DEV; ch->host_zero = 0; ch->snap_valid = 0;
    return 1;
}
/* the chain takes a prompt of n rows in one chunk: a served prompt's stop lands before it or not
 * at all (q38fx_forward checks it between chunks), so its state needs no copy to come back to */
static int q38fx_one_chunk(Model *m, int n) {
    const Q38FlashChain *ch = g_cuda_chain ? q38fx_of(m) : NULL;
    return ch && ch->ok && !ch->failed && n <= q38fx_rows_env();
}
static void q38fx_books_flush(Model *m);
static int q38fx_kv_down_mirror(const Q38FlashChain *ch, CcBuf *src, size_t at, void *dst_base, size_t dst_off, size_t n, int host16) {
    if (ch->kvh && host16) return cc_read(src, at / 2, (uint16_t *)dst_base + dst_off, n * sizeof(uint16_t));
    if (!ch->kvh && !host16) return cc_read(src, at, (float *)dst_base + dst_off, n * sizeof(float));
    if (ch->kvh) {
        uint16_t *h = (uint16_t *)malloc(n * sizeof(uint16_t));
        if (!h) return 0;
        int ok = cc_read(src, at / 2, h, n * sizeof(uint16_t));
        if (ok) { float *d = (float *)dst_base + dst_off; for (size_t j = 0; j < n; j++) d[j] = kv16_to(h[j]); }
        free(h);
        return ok;
    }
    float *f = (float *)malloc(n * sizeof(float));
    if (!f) return 0;
    int ok = cc_read(src, at, f, n * sizeof(float));
    if (ok) kv16_pack((uint16_t *)dst_base + dst_off, f, (int64_t)n);
    free(f);
    return ok;
}
static void q38fx_sync_kv(Model *m, int upto) {
    Q38FlashChain *ch = m ? q38fx_of(m) : NULL;
    if (!ch || !ch->ok || ch->failed || !ch->kc || !ch->kv_host_synced || upto <= 0) return;
    q38fx_books_flush(m);
    if (ch->kv_shared) {
        /* The host rows are the destinations of the device's writes.
         * Publish them before a CPU reader, without an overlapping copy. */
        if (!cc_finish()) { q38fx_recover(m, m->kv_len); return; }
        ch->kv_host_dirty = 0;
        return;
    }
    Cfg *c = &m->c;
    const int D = c->head_dim, KVH = c->kv_heads, ID = c->idx_dim, rows = c->layers + (ch->mtp_on ? 1 : 0);
    for (int i = 0; i < rows; i++) {
        if (!q38fx_attn_at(c, i) || !ch->kc[i] || !m->K || !m->K[i]) continue;
        int t0 = ch->kv_host_synced[i], t1 = upto < ch->kv_valid[i] ? upto : ch->kv_valid[i];
        if (t1 <= t0) continue;
        int n = t1 - t0, ok = 1;
        for (int h = 0; h < KVH && ok; h++) {
            size_t dst = ((size_t)h * m->kv_cap + t0) * D, src = ((size_t)h * ch->cap + t0) * D;
            ok = q38fx_kv_down_mirror(ch, ch->kc[i], src, m->K[i], dst, (size_t)n * D, q38_host_kv16()) &&
                 q38fx_kv_down_mirror(ch, ch->vc[i], src, m->V[i], dst, (size_t)n * D, q38_host_kv16());
        }
        ok = ok && cc_read(ch->ik[i], (size_t)t0 * ID, m->IK[i] + (size_t)t0 * ID, (size_t)n * ID * sizeof(float));
        if (!ok) { q38fx_recover(m, m->kv_len); return; }
        ch->kv_host_synced[i] = t1;
    }
    ch->kv_host_dirty = 0;
}
static void q38fx_host_wrote(Model *m, int zero) {
    m->zero_rec = NULL;
    Q38FlashChain *ch = q38fx_of(m);
    if (!ch || !ch->ok) return;
    ch->kv_next = 0;
    q38fx_books_flush(m);
    ch->dn_where = Q38FX_HOST; ch->host_zero = zero; ch->snap_valid = 0;
    if (zero) for (int i = 0; i <= m->c.layers; i++) {
        ch->kv_valid[i] = ch->pk_valid[i] = 0;
        if (ch->kv_host_synced) ch->kv_host_synced[i] = 0;
    }
}
static void q38fx_cpu_step(Model *m, int pos_base) {
    m->zero_rec = NULL;
    Q38FlashChain *ch = q38fx_of(m);
    if (!ch || !ch->ok) return;
    ch->kv_next = 0;
    q38fx_sync_kv(m, pos_base);
    if (ch->failed) return;
    if (!q38fx_sync_one(m, ch)) { q38fx_recover(m, m->kv_len); return; }
    ch->dn_where = Q38FX_HOST; ch->host_zero = 0; ch->snap_valid = 0;
    int R = m->c.idx_ratio > 0 ? m->c.idx_ratio : 1;
    for (int i = 0; i < m->c.layers; i++) {
        if (ch->kv_valid[i] > pos_base) ch->kv_valid[i] = pos_base;
        if (ch->pk_valid[i] > pos_base / R) ch->pk_valid[i] = pos_base / R;
        if (ch->kv_host_synced && ch->kv_host_synced[i] > pos_base) ch->kv_host_synced[i] = pos_base;
    }
}
static int q38fx_rollback(Model *m, int slot, int len) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!ch || !ch->ok) return 0;
    ch->kv_next = 0;
    int R = m->c.idx_ratio > 0 ? m->c.idx_ratio : 1;
    for (int i = 0; i < m->c.layers; i++) {
        if (ch->kv_valid[i] > len) ch->kv_valid[i] = len;
        if (ch->pk_valid[i] > len / R) ch->pk_valid[i] = len / R;
        if (ch->kv_host_synced && ch->kv_host_synced[i] > len) ch->kv_host_synced[i] = len;
    }
    if (slot < 0 || slot >= ch->snap_valid || ch->dn_where != Q38FX_DEV) { ch->snap_valid = 0; return 0; }
    if ((q38fx_graph_on() || ch->ar_view != NULL || ch->verify_store) && ch->dn_base_arena && ch->dn_snap_arena[slot]) {
        size_t pc = q38fx_ple_cells(&m->c);
        const int began = cc_begin();
        int copied = began &&
                     cc_copy(ch->dn_base_arena, 0, ch->dn_snap_arena[slot], 0, cc_bytes(ch->dn_base_arena) / 4) &&
                     (!ch->ple_ring || cc_copy(ch->ple_ring, (size_t)ch->ple_slot[0] * pc,
                                               ch->ple_ring, (size_t)ch->ple_slot[1 + slot] * pc, pc));
        if (began && (copied || ch->verify_store)) copied = cc_submit(0) && copied;
        if (copied) {
            ch->snap_valid = 0;
            return ch->ple_ring ? 2 : 1;
        }
    }
    /* A scratch view must never become the live recurrent state. A
     * refused device copy can still restore the complete snapshot on
     * the host. A lost device follows the normal prefix recovery. */
    if (ch->verify_store) {
        const Cfg *c = &m->c;
        const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim;
        const size_t nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
        int valid = !cc_lost();
        for (int i = 0; i < c->layers && valid; ++i) if (!c->is_attn[i]) {
            valid = cc_read(ch->rec_snap[slot][i], 0, m->DN_rec[i], nr * 4) &&
                    cc_read(ch->ring_snap[slot][i], 0, m->DN_conv[i], nc * 4);
        }
        if (valid && ch->ple_ring) {
            const size_t pc = q38fx_ple_cells(c);
            valid = m->PLE_conv_state && cc_read(ch->ple_ring, (size_t)ch->ple_slot[1+slot] * pc,
                                                   m->PLE_conv_state, pc * 4);
        }
        if (valid) q38fx_host_wrote(m, 0);
        else q38fx_recover(m, len);
        return ch->ple_ring ? 2 : 1;
    }
    for (int i = 0; i < m->c.layers; i++) {
        if (m->c.is_attn[i]) continue;
        CcBuf *t = ch->rec[i]; ch->rec[i] = ch->rec_snap[slot][i]; ch->rec_snap[slot][i] = t;
        t = ch->ring[i]; ch->ring[i] = ch->ring_snap[slot][i]; ch->ring_snap[slot][i] = t;
    }
    if (ch->ple_ring) { int t = ch->ple_slot[0]; ch->ple_slot[0] = ch->ple_slot[1 + slot]; ch->ple_slot[1 + slot] = t; }
    ch->snap_valid = 0;
    return ch->ple_ring ? 2 : 1;
}
static int q38fx_spec_slots(Q38FlashChain *ch, Model *m, int rows) {
    Cfg *c = &m->c; int L = c->layers;
    if (rows > Q38_SPEC_SNAPS) rows = Q38_SPEC_SNAPS;
    const int use_loan = (ch->ar_view != NULL && !ch->mtp_on && g_q38_mux_slots <= 1 && q38fx_dn_arena_on());
    const size_t snap_b = q38fx_pad256(q38fx_dn_slot_bytes(c));
    for (int sl = ch->snap_slots; sl < rows; sl++) {
        if (!ch->rec_snap[sl] && !(ch->rec_snap[sl] = (CcBuf **)calloc((size_t)L, sizeof(CcBuf *)))) return 0;
        if (!ch->ring_snap[sl] && !(ch->ring_snap[sl] = (CcBuf **)calloc((size_t)L, sizeof(CcBuf *)))) return 0;
        if (ch->verify_store && sl >= 1) {
            CcBuf *sar = cc_slice(ch->verify_store, (size_t)(sl - 1) * snap_b, q38fx_dn_slot_bytes(c));
            if (!sar || !q38fx_dn_slot_bind(sar, &ch->dn_snap_arena[sl], ch->rec_snap[sl], ch->ring_snap[sl], c)) {
                cc_free(sar);
                return 0;
            }
        } else if (use_loan && sl >= 1 && snap_b > 0) {
            q38fx_arena_scratch_release(ch, m);
            if (ch->ar_perm_lo <= snap_b || !q38fx_arena_lower_floor(ch, m, ch->ar_perm_lo - snap_b)) return 0;
            ch->ar_perm_lo -= snap_b;
            ch->ar_scratch_lo = ch->ar_floor = ch->ar_perm_lo;
            CcBuf *sar = cc_slice(ch->ar_view, ch->ar_perm_lo, q38fx_dn_slot_bytes(c));
            if (!sar || !(cc_begin() && cc_zero(sar, 0, cc_bytes(sar) / 4) && cc_submit(1)) ||
                !q38fx_dn_slot_bind(sar, &ch->dn_snap_arena[sl], ch->rec_snap[sl], ch->ring_snap[sl], c)) {
                cc_free(sar);
                return 0;
            }
        } else {
            if (!q38fx_dn_slot_alloc(&ch->dn_snap_arena[sl], ch->rec_snap[sl], ch->ring_snap[sl], c)) return 0;
        }
        ch->snap_slots = sl + 1;
    }
    if (ch->ple_ring && ch->ple_nslots < rows + 1) {
        size_t pc = q38fx_ple_cells(c);
        CcBuf *nb = cc_buf((size_t)Q38_SPEC_ROWS * pc * 4, CC_DEV);
        if (!nb) return 0;
        if (!cc_begin() || !cc_copy(nb, 0, ch->ple_ring, (size_t)ch->ple_slot[0] * pc, pc) || !cc_submit(1)) { cc_free(nb); return 0; }
        cc_free(ch->ple_ring);
        q38fx_graph_invalidate(ch);
        ch->ple_ring = nb; ch->ple_nslots = Q38_SPEC_ROWS;
        for (int r = 0; r < Q38_SPEC_ROWS; r++) ch->ple_slot[r] = r;
        ch->snap_valid = 0;
    }
    return 1;
}
static int q38fx_greedy_ok(Model *m, int S, int nlogits);
/* how many draft rows (0..k) the chain can verify on the card without falling back to the CPU */
static int q38fx_verify_room(Model *m, int k) {
    if (k <= 0 || !g_cuda_chain) return k;
    Q38FlashChain *ch = q38fx_of(m);
    if (!ch || !ch->ok || ch->failed) return k;
    /* The verifier evaluates k+1 rows, but snapshots only the first k. */
    int need = ch->verify_store ? k : k + 1;
    if (need > Q38_SPEC_SNAPS) need = Q38_SPEC_SNAPS;
    if (!q38fx_spec_slots(ch, m, need)) {
        if (cc_lost()) return 0;
        int avail = ch->snap_slots - (ch->verify_store ? 0 : 1);
        if (ch->verify_store && ch->ple_ring && avail >= ch->ple_nslots) avail = ch->ple_nslots - 1;
        if (avail < 1) return 0;
        if (avail < k) k = avail;
    }
    if (m->greedy_out && q38fx_greedy_ok(m, k + 1, k + 1)) {
        if (!cc_reserve(&ch->outdev, (size_t)(k + 1) * m->c.vocab * 4, CC_DEV) ||
            !cc_reserve(&ch->gpick, (size_t)(k + 1) * 8, CC_DOWN))
            return 0;
    }
    return k;
}
/* attention layer i's K/V and index-key rows the host has and the mirror lacks, up to pos_base */
static int q38fx_push_kv(Q38FlashChain *ch, Model *m, int i, int pos_base) {
    Cfg *c = &m->c; int D = c->head_dim, KVH = c->kv_heads, ID = c->idx_dim, R = c->idx_ratio, ok = 1;
    if (ch->pk_valid[i] > pos_base / R) ch->pk_valid[i] = pos_base / R;   /* blocks this step rewrites */
    if (ch->kv_valid[i] >= pos_base) return 1;
    if (ch->kv_shared) {
        ch->kv_valid[i] = pos_base;
        return 1;
    }
    int t0 = ch->kv_valid[i], n = pos_base - t0;
    for (int h = 0; h < KVH && ok; h++) {
        size_t src = ((size_t)h * m->kv_cap + t0) * D, dst = ((size_t)h * ch->cap + t0) * D;
        ok = q38fx_kv_up(ch, ch->kc[i], dst, m->K[i], src, (size_t)n * D, q38_host_kv16()) &&
             q38fx_kv_up(ch, ch->vc[i], dst, m->V[i], src, (size_t)n * D, q38_host_kv16());
    }
    ok = ok && cc_write(ch->ik[i], (size_t)t0 * ID, m->IK[i] + (size_t)t0 * ID, (size_t)n * ID * 4);
    ch->kv_valid[i] = pos_base;
    if (ch->kv_host_synced && ch->kv_host_synced[i] < pos_base) ch->kv_host_synced[i] = pos_base;
    if (ch->pk_valid[i] > t0 / R) ch->pk_valid[i] = t0 / R;
    return ok;
}
static int q38fx_push_state(Q38FlashChain *ch, Model *m, int pos_base) {
    Cfg *c = &m->c; int ok = 1;
    if (ch->dn_where == Q38FX_HOST) {
        size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
        for (int i = 0; i < c->layers && ok; i++) {
            if (c->is_attn[i]) continue;
            if (ch->host_zero) ok = cc_zero(ch->rec[i], 0, nr) && cc_zero(ch->ring[i], 0, nc);
            else ok = cc_write(ch->rec[i], 0, m->DN_rec[i], nr * 4) && cc_write(ch->ring[i], 0, m->DN_conv[i], nc * 4);
        }
        if (ok && ch->ple_ring && m->PLE_conv_state) {
            size_t pc = q38fx_ple_cells(c), off = (size_t)ch->ple_slot[0] * pc;
            ok = ch->host_zero ? cc_zero(ch->ple_ring, off, pc) : cc_write(ch->ple_ring, off, m->PLE_conv_state, pc * 4);
        }
        ch->dn_where = Q38FX_BOTH;
    }
    for (int i = 0; i < c->layers && ok; i++) if (c->is_attn[i]) ok = q38fx_push_kv(ch, m, i, pos_base);
    return ok;
}

/* Recording one layer.
 *
 * The gated residual reads the four streams and saves the injection
 * weights for the write back. QSA adds a pooled key when a block fills.
 * PLE looks up n-grams on the host in token order and sends just their
 * rows to the device, which keeps the convolution ring. */

static CcBuf *q38fx_hb(const Q38FlashChain *ch) { return ch->hyp ? ch->hyp : ch->hyper; }
static int q38fx_ho(const Q38FlashChain *ch, int W) { return ch->hyp ? ch->hoff * W : 0; }
static int q38fx_gr_read_into(Q38FlashChain *ch, Model *m, GatedResidual *g, size_t norm_off, int n, CcBuf *inj, int skip_norm, CcBuf *hn) {
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, C = c->hc_count, R = c->hc_rank;
    CcNorm np = {n * C, H, C, q38fx_ho(ch, W), W, H, 0, W, H, (int)norm_off, C, CC_NORM_ADD1, c->eps, 1.f};
    CcEw lo = {CC_EW_HC_LOW, n * R, R, C, 0, 1, 0, 0, 0, 0, 0, (float)C};
    CcEw mx = {CC_EW_HC_MIX, n * H, H, C, 0, 1, 0, 0, 0, 0, 0, (float)C};
    const int fhc = n <= Q38_SPEC_ROWS && q38fx_dfuse_hc_on() && cc_s1_ready();
    int ok = skip_norm ? 1 : cc_norm(q38fx_hb(ch), ch->prm, hn, &np);
    int inj_done = 0;
    if (ok) {
        const int fuse = fhc && inj && (n == 1 || (C == 4 && W == 10240 && R == 320 && q38_cuda_hc_batch()));
        int di = fuse ? cc_matmul_hc_down_inj(q38fx_t(ch, &g->down), q38fx_t(ch, &g->inject),
                                             hn, 0, ch->low, 0, inj, 0, n, (float)C) : -1;
        if (di == 0) ok = 0;
        else if (di > 0) inj_done = 1;
        else {
            const int epi1 = fhc ? cc_matmul_epi(q38fx_t(ch, &g->down), hn, 0, ch->low, 0, n, 1, (float)C) : -1;
            if (epi1 == 0) ok = 0;
            else if (epi1 < 0) ok = cc_matmul(q38fx_t(ch, &g->down), hn, 0, ch->low, 0, n) && cc_ew(ch->low, ch->low, NULL, NULL, NULL, &lo);
        }
    }
    /* The injection uses hn alone. Do it first so the next matmul still
     * finds the mixer's FP16 output in t_mm_last. */
    if (ok && inj && !inj_done && !fhc && q38fx_hcmix_dual_f16_on()) {
        CcEw ij = {CC_EW_HC_INJ, n * C, C, C, 0, 1, 0, 0, 0, 0, 0, (float)C};
        ok = cc_matmul(q38fx_t(ch, &g->inject), hn, 0, inj, 0, n) && cc_ew(inj, inj, NULL, NULL, NULL, &ij);
        inj_done = 1;
    }
    /* the up projection and the mix in one pass where the backend takes them (cc_matmul_hcmix: the same
     * bits, the product's n rows of W never written), else the two ops */
    const int fused = ok ? cc_matmul_hcmix(q38fx_t(ch, &g->up), ch->low, 0, hn, ch->mixed, n, H, C, (float)C) : 0;
    if (fused == 0) ok = 0;
    else if (fused < 0) ok = cc_matmul(q38fx_t(ch, &g->up), ch->low, 0, ch->mix, 0, n) && cc_ew(ch->mixed, ch->mix, hn, NULL, NULL, &mx);
    if (ok && inj && !inj_done) {
        CcEw ij = {CC_EW_HC_INJ, n * C, C, C, 0, 1, 0, 0, 0, 0, 0, (float)C};
        const int epi2 = fhc ? cc_matmul_epi(q38fx_t(ch, &g->inject), hn, 0, inj, 0, n, 2, (float)C) : -1;
        if (epi2 == 0) ok = 0;
        else if (epi2 < 0) ok = cc_matmul(q38fx_t(ch, &g->inject), hn, 0, inj, 0, n) && cc_ew(inj, inj, NULL, NULL, NULL, &ij);
    }
    return ok;
}
static int q38fx_gr_read_ex(Q38FlashChain *ch, Model *m, GatedResidual *g, size_t norm_off, int n, CcBuf *inj, int skip_norm) {
    return q38fx_gr_read_into(ch, m, g, norm_off, n, inj, skip_norm, ch->hn);
}
static int q38fx_gr_read(Q38FlashChain *ch, Model *m, GatedResidual *g, size_t norm_off, int n, CcBuf *inj) {
    return q38fx_gr_read_ex(ch, m, g, norm_off, n, inj, 0);
}
static int q38fx_gr_apply(Q38FlashChain *ch, Model *m, CcBuf *inj, int n) {
    Cfg *c = &m->c;
    CcEw ap = {CC_EW_HC_APPLY, n * c->hc_width, c->hidden, c->hc_count, 0, 1, q38fx_ho(ch, c->hc_width), 0, 0, 0, 0, 1.f};
    return cc_ew(q38fx_hb(ch), inj, ch->blk, NULL, NULL, &ap);
}
static int q38fx_hc_apply_norm_a1(Q38FlashChain *ch, Model *m, CcBuf *inj, size_t norm_off, int n) {
    Cfg *c = &m->c;
    return cc_hc_apply_norm(0, q38fx_hb(ch), (size_t)q38fx_ho(ch, c->hc_width), inj, ch->blk,
                            NULL, NULL, NULL, ch->prm, norm_off, ch->hn, n, c->hidden, c->hc_count, c->eps, 0);
}
static int q38fx_hc_apply_norm_a2(Q38FlashChain *ch, Model *m, CcBuf *routed, size_t norm_off, int n, int write_blk) {
    Cfg *c = &m->c;
    return cc_hc_apply_norm(1, q38fx_hb(ch), (size_t)q38fx_ho(ch, c->hc_width), ch->inj_m, ch->blk,
                            routed, ch->ds, ch->sgd, ch->prm, norm_off, ch->hn, n, c->hidden, c->hc_count, c->eps, write_blk);
}
/* Single-row projection kernels scatter one result per warp. With a
 * mapped host destination those small writes cross the link separately.
 * Reuse the greedy output buffer and send the completed row in one copy.
 * Stay below the asynchronous readback threshold so a captured step keeps
 * the copy on the projection stream. */
static int q38fx_vocab_stage(const Q38FlashChain *ch, int vocab) {
    return vocab > 0 && vocab < 262144 && ch->outdev && cc_bytes(ch->outdev) >= (size_t)vocab * sizeof(float) &&
           !ch->mtp_on && g_q38_mux_slots <= 1 && q38_cuda_option("COLI_CUDA_Q38_VOCAB_STAGE", q38_cuda_auto());
}
static int q38fx_vocab(Q38FlashChain *ch, Model *m, size_t xo, int dst, int rows, int greedy) {
    const int V = m->c.vocab;
    const int stage = !greedy && !dst && rows == 1 && q38fx_vocab_stage(ch, V);
    CcBuf *out = greedy || stage ? ch->outdev : ch->outd;
    return cc_matmul(q38fx_t(ch, &m->lm_head), ch->mixed, xo, out, (size_t)dst * V, rows) &&
           (!stage || cc_copy(ch->outd, 0, out, 0, (size_t)V));
}
/* Overlap the next attention layer's mapped prefix with the preceding
 * DeltaNet pass. Both event pairs are ordered on their original streams.
 * The copy starts after all earlier window readers, and the main stream
 * waits before the next grouped expert transfer can reuse either event. */
static int q38fx_kv_prefetch(Q38FlashChain *ch, const Cfg *c, int layer, int rows) {
    if (!ch->kv_window_k || !ch->kv_window_v || rows <= 0 || rows > ch->cap ||
        layer <= 0 || layer >= c->layers || c->is_attn[layer - 1] || !c->is_attn[layer] ||
        c->kv_heads != 2 || c->head_dim != 256 || ch->kv_valid[layer] < rows ||
        !cc_fetch_ready() || !cc_ops()->fetch || !cc_ops()->fetch_done || !cc_ops()->fetch_wait) return 0;
    const char *k = (const char *)cc_ptr(ch->kc[layer]), *v = (const char *)cc_ptr(ch->vc[layer]);
    if (!k || !v || !cc_fetch_done()) return 0;
    const size_t stride = (size_t)ch->cap * 256 * 2, bytes = (size_t)rows * 256 * 2;
    CcFetch key[2] = {{k, 0, bytes}, {k + stride, stride, bytes}};
    CcFetch val[2] = {{v, 0, bytes}, {v + stride, stride, bytes}};
    return cc_fetch(ch->kv_window_k, key, 2) && cc_fetch(ch->kv_window_v, val, 2) ? 1 : -1;
}
static int q38fx_kv_window_load(Q38FlashChain *ch, const Cfg *c, int i, int pb, int n) {
    /* Consecutive chunks in a layer share the prefix. A new forward,
     * a rewind or a change of layer always reloads it. Offsets are words. */
    const int first = ch->kv_window_layer == i && ch->kv_window_end == pb ? pb : 0;
    const size_t stride = (size_t)c->head_dim / 2;
    const size_t words = (size_t)(pb + n - first) * stride;
    for (int h = 0; h < c->kv_heads; h++) {
        const size_t off = ((size_t)h * ch->cap + first) * stride;
        if (!cc_copy(ch->kv_window_k, off, ch->kc[i], off, words) ||
            !cc_copy(ch->kv_window_v, off, ch->vc[i], off, words)) return 0;
    }
    ch->kv_window_layer = i; ch->kv_window_end = pb + n;
    return 1;
}
/* The current chunk starts on the device. Append it to the device
 * window directly, then publish the same half words to the host plane.
 * No newly produced row has to cross the link twice. */
static int q38fx_kv_publish(Q38FlashChain *ch, const Cfg *c, int i, int pb, int n) {
    const size_t stride = (size_t)c->head_dim / 2;
    for (int h = 0; h < c->kv_heads; h++) {
        const size_t off = ((size_t)h * ch->cap + pb) * stride;
        if (!cc_copy(ch->kc[i], off, ch->kv_window_k, off, (size_t)n * stride) ||
            !cc_copy(ch->vc[i], off, ch->kv_window_v, off, (size_t)n * stride)) return 0;
    }
    ch->kv_window_layer = i;
    ch->kv_window_end = pb + n;
    return 1;
}
static int q38fx_dense_kv_ready(void) {
    const ColiCudaChainOps *ops = cc_ops();
    return ops && ops->size >= offsetof(ColiCudaChainOps, kv_dense) + sizeof ops->kv_dense && ops->kv_dense;
}
static int q38fx_attention_step(Q38FlashChain *ch, int i, CcBuf *step, const CcAttn *at,
                                int mode, int nb, int score_grid_x) {
    CcBuf *keys = ch->kc[i], *values = ch->vc[i];
    if (ch->kv_window_k && at->S == 1 && !score_grid_x && q38fx_dense_kv_ready()) {
        const int layer = ch->kv_tags ? ch->attn_ord[i] : 0;
        if (!cc_ops()->kv_dense(ch->kv_window_k, ch->kv_window_v, keys, values, step, at,
                                ch->kv_tags, layer, ch->kv_span)) return 0;
        keys = ch->kv_window_k; values = ch->kv_window_v;
        ch->kv_window_end = 0;
    } else if (ch->kv_window_k && at->S == 1 && score_grid_x > 0) {
        const ColiCudaChainOps *ops = cc_ops();
        if (ops && ops->size >= offsetof(ColiCudaChainOps, kv_select) + sizeof ops->kv_select && ops->kv_select) {
            const int copied = ch->kv_tags
                ? (mode == 1 ? ops->kv_cache(ch->kv_window_k, ch->kv_window_v, keys, values, ch->sel, at,
                                             ch->kv_tags, ch->attn_ord[i], ch->kv_span) : -1)
                : ops->kv_select(ch->kv_window_k, ch->kv_window_v, keys, values, ch->sel, at);
            if (!copied) return 0;
            if (copied > 0) {
                keys = ch->kv_window_k; values = ch->kv_window_v;
                ch->kv_window_end = 0;
            }
        }
    }
    return cc_s1_attn(ch->q, keys, values, ch->ctx, ch->q, ch->sel, step, at, ch->kvh, mode, nb);
}
/* A resident model can reserve the whole prompt before the first
 * segment. With a host pool, the mirrors grow between calls instead. */
static int q38fx_score_begin(const Q38FlashChain *ch, int top, int pos, int n, int seg, int hint) {
    const int first = pos + (n < seg ? n : seg);
    const int need = hint && !ch->score_short && ch->prompt_end - pos > seg ? ch->prompt_end : first;
    return q38_kv_capacity(ch->score_cap, need, top);
}
/* The general chain scores a short final batch with FP32 dots. Retain
 * that boundary even when the Flash workspace can hold more rows.
 * A narrower workspace may split the tiled prefix, but must not turn
 * the last few rows of that prefix into a second FP32 tail. */
static int q38fx_score_tail(int n, int rows) {
    const int tail = n % rows;
    return tail < 32 ? tail : 0;
}
static int q38fx_score_part(int remaining, int batch, int tail) {
    const int prefix = remaining - tail;
    if (!prefix) return tail;
    if (prefix <= batch) return prefix;
    if (batch >= 64 && prefix - batch < 32) return prefix - 32;
    return batch;
}
/* All query rows see the same key buffer. Advancing pos_base keeps the
 * causal mask exact, including the final incomplete group. A row need
 * not start on a slice boundary. Use the selection offset in elements. */
static int q38fx_score_rows_launch(Q38FlashChain *ch, const Model *m, CcBuf *pk, const CcQsa *p) {
    const int batch = (int)q38fx_score_count(ch);
    if (batch <= 0) return 0;
    int tail = 0;
    if (p->S >= 32) {
        const int cap = q38_kv_capacity(ch->score_cap, p->pos_base + p->S, m->kv_cap);
        const int rows = q38_qsa_rows(&m->c, cap, p->S, ch->score_short);
        tail = q38fx_score_tail(p->S, rows);
    }
    if (!tail && p->S <= batch) return cc_qsa(ch->ip, NULL, pk, NULL, ch->qsc, ch->sel, p);
    for (int first = 0; first < p->S;) {
        CcQsa part = *p;
        part.S = q38fx_score_part(p->S - first, batch, tail);
        part.pos_base += first;
        part.q_off += first * part.q_row;
        part.sel_out += first * part.sel_row;
        if (!cc_qsa(ch->ip, NULL, pk, NULL, ch->qsc, ch->sel, &part)) return 0;
        first += part.S;
    }
    return 1;
}
static inline unsigned q38fx_de_mask(void) {
    const char *e = getenv("COLI_CUDA_DECODE_EXACT");
    return (e && *e) ? (unsigned)strtoul(e, NULL, 0) : 255u;
}
static int q38fx_attention_ex(Q38FlashChain *ch, Model *m, Layer *l, int i, int n, int pb,
                              CcBuf *step_buf, int attn_mode, int attn_nb, int score_grid_x, int qsa3_tiles) {
    Cfg *c = &m->c;
    int QH = c->q_heads, KVH = c->kv_heads, D = c->head_dim, kvo = KVH * D, qo = QH * 2 * D, half = c->rotary_dim / 2;
    int IQ = c->idx_qheads, ID = c->idx_dim, R = c->idx_ratio, ipw = (IQ + 1) * ID;
    int ok = 1, side_forked = 0;
    const int can_qsa_ov = (step_buf != NULL && ch->s1_sh_late && q38fx_side_mixer_on() &&
                            q38fx_qsa_overlap_on() && QH >= 1 && KVH >= 1 && D >= 1 && D <= 256 &&
                            ID >= 1 && ID <= 128 && IQ >= 1 && IQ <= 16 && R >= 1 &&
                            2 * half <= D && 2 * half <= ID);
    // With the widest single-block radix pass, the wide Q projection
    // can otherwise occupy the device before the indexer gets a block.
    // Issue its small projection first. Keep the parallel scan on its
    // usual schedule, and use the same grid bucket as the graph key.
    const int first = can_qsa_ov && n == 1 && ch->q38_auto && IQ == 4 && ID == 128 &&
                      score_grid_x > 10240 / 32 && score_grid_x <= 18432 / 32 &&
                      (q38fx_de_mask() & 24u) == 24u &&
                      q38_cuda_option("COLI_CUDA_Q38_QSA_RADIX", q38_cuda_auto());
    if (first && !cc_matmul(q38fx_t(ch, &l->idx_qk), ch->mixed, 0, ch->ip, 0, n)) return 0;
    if (can_qsa_ov && cc_sh_fork(0) > 0) {
        int nbmax = (int)(cc_bytes(ch->qsc) / 4 / (2 * q38fx_score_count(ch)));
        int max_pool = (n + R - 1) / R;
        if (max_pool < 1) max_pool = 1;
        CcAttnPrep ap_ip = {n, 0, 0, IQ, D, ID, half, ch->cap, pb, ch->kvh, q38_kv16() ? 1 : 0,
                            0, qo, 0, kvo, 0, kvo, 0, ipw,
                            (int)ch->o_qn[i], (int)ch->o_kn[i], (int)ch->o_iqn[i], 0, 2 * half, c->eps};
        CcQsa pp = {0, ID, R, 0, half, 0, 0, 0, 0, 0, 0, 0, 0, c->eps, 0, (int)ch->o_ikn[i], 0, max_pool, 0, 0};
        CcQsa ps = {1, ID, R, 0, 0, n, pb, c->idx_budget, IQ, 0, ipw, nbmax, q38fx_selrow(c), c->eps, 0, 0, 0, 0, 0, 0};
        const int sok = (first || cc_matmul(q38fx_t(ch, &l->idx_qk), ch->mixed, 0, ch->ip, 0, n)) &&
                        cc_attn_prep(NULL, NULL, NULL, ch->ip, ch->prm, ch->cs, NULL, NULL, ch->ik[i], step_buf, &ap_ip) &&
                        cc_s1_qsa_pool(ch->ik[i], ch->prm, ch->pk[i], ch->pcs, step_buf, &pp, max_pool) &&
                        cc_s1_qsa_sel(ch->ip, ch->pk[i], ch->qsc, ch->sel, step_buf, &ps, score_grid_x, qsa3_tiles);
        ok = cc_sh_fork(1) && sok;
        if (ok) ok = cc_matmul(q38fx_t(ch, &l->q), ch->mixed, 0, ch->q, 0, n);
        if (ok) {
            const int kvp = (n <= Q38FX_DM_ROWS && q38fx_multi_proj_on() && cc_s1_ready())
                            ? cc_matmul_pair(q38fx_t(ch, &l->k), q38fx_t(ch, &l->v), ch->mixed, 0, ch->k, 0, ch->v, 0, n) : -1;
            if (kvp == 0) ok = 0;
            else if (kvp < 0) ok = cc_matmul(q38fx_t(ch, &l->k), ch->mixed, 0, ch->k, 0, n) &&
                                   cc_matmul(q38fx_t(ch, &l->v), ch->mixed, 0, ch->v, 0, n);
        }
        if (ok) {
            CcAttnPrep ap_qkv = {n, QH, KVH, 0, D, ID, half, ch->cap, pb, ch->kvh, q38_kv16() ? 1 : 0,
                                 0, qo, 0, kvo, 0, kvo, 0, ipw,
                                 (int)ch->o_qn[i], (int)ch->o_kn[i], (int)ch->o_iqn[i], 0, 2 * half, c->eps};
            ok = cc_attn_prep(ch->q, ch->k, ch->v, NULL, ch->prm, ch->cs, ch->kc[i], ch->vc[i], NULL, step_buf, &ap_qkv);
        }
        if (!cc_sh_fork(2)) ok = 0;
        if (!ok) return 0;
        CcAttn at = {n, QH, KVH, D, pb, ch->cap, 0, qo, 2 * D, D, qo, 2 * D, 1, 0, QH * D, 0, q38fx_selrow(c),
                     1.f / sqrtf((float)D), 0, 0};
        return q38fx_attention_step(ch, i, step_buf, &at, attn_mode, attn_nb, score_grid_x) &&
               cc_matmul(q38fx_t(ch, &l->o), ch->ctx, 0, ch->blk, 0, n);
    }
    if (!first && step_buf != NULL && ch->s1_sh_late && q38fx_side_mixer_on() && cc_sh_fork(0) > 0) {
        const int sok = cc_matmul(q38fx_t(ch, &l->idx_qk), ch->mixed, 0, ch->ip, 0, n);
        ok = cc_sh_fork(1) && sok;
        side_forked = 1;
    }
    if (ok) ok = cc_matmul(q38fx_t(ch, &l->q), ch->mixed, 0, ch->q, 0, n);
    if (ok) {
        const int kvp = (n <= Q38FX_DM_ROWS && q38fx_multi_proj_on() && cc_s1_ready())
                        ? cc_matmul_pair(q38fx_t(ch, &l->k), q38fx_t(ch, &l->v), ch->mixed, 0, ch->k, 0, ch->v, 0, n) : -1;
        if (kvp == 0) ok = 0;
        else if (kvp < 0) ok = cc_matmul(q38fx_t(ch, &l->k), ch->mixed, 0, ch->k, 0, n) &&
                               cc_matmul(q38fx_t(ch, &l->v), ch->mixed, 0, ch->v, 0, n);
    }
    if (side_forked) {
        if (!cc_sh_fork(2)) ok = 0;
        side_forked = 0;
    } else if (!first) {
        ok = ok && cc_matmul(q38fx_t(ch, &l->idx_qk), ch->mixed, 0, ch->ip, 0, n);
    }
    const int lazy_kv = q38fx_kv_lazy_on() && !ch->mx_rows && i < c->layers;
    const int use_prep = ok && (step_buf != NULL ||
        ((n <= Q38_SPEC_ROWS || (q38fx_attn_prep_warp_on() && (half == 32 || half == 0))) &&
         lazy_kv && q38fx_dfuse_attn_on() && cc_s1_ready() && D <= 256 && ID <= 256));
    const int append = use_prep && ch->kv_window_k && !step_buf && n > Q38FX_DM_ROWS;
    if (use_prep) {
        CcAttnPrep ap = {n, QH, KVH, IQ, D, ID, half, ch->cap, pb, ch->kvh, q38_kv16() ? 1 : 0,
                         0, qo, 0, kvo, 0, kvo, 0, ipw,
                         (int)ch->o_qn[i], (int)ch->o_kn[i], (int)ch->o_iqn[i], 0, 2 * half, c->eps};
        if (append && pb && (ch->kv_window_layer != i || ch->kv_window_end != pb))
            ok = q38fx_kv_window_load(ch, c, i, pb, 0);
        ok = ok && cc_attn_prep(ch->q, ch->k, ch->v, ch->ip, ch->prm, ch->cs,
                               append ? ch->kv_window_k : ch->kc[i], append ? ch->kv_window_v : ch->vc[i],
                               ch->ik[i], step_buf, &ap);
        if (ok && append) ok = q38fx_kv_publish(ch, c, i, pb, n);
    } else if (ok) {
        CcNorm kn = {n * KVH, D, KVH, 0, kvo, D, 0, kvo, D, (int)ch->o_kn[i], 0, CC_NORM_ADD1, c->eps, 1.f};
        CcNorm qn = {n * QH, D, QH, 0, qo, 2 * D, 0, qo, 2 * D, (int)ch->o_qn[i], 0, CC_NORM_ADD1, c->eps, 1.f};
        CcNorm in = {n * IQ, ID, IQ, 0, ipw, ID, 0, ipw, ID, (int)ch->o_iqn[i], 0, CC_NORM_ADD1, c->eps, 1.f};
        ok = cc_norm(ch->k, ch->prm, ch->k, &kn) && cc_norm(ch->q, ch->prm, ch->q, &qn) && cc_norm(ch->ip, ch->prm, ch->ip, &in);
        if (ok && half) {
            CcRope rk = {n * KVH, KVH, 0, kvo, D, half, 0, 2 * half}, rq = {n * QH, QH, 0, qo, 2 * D, half, 0, 2 * half};
            CcRope ri = {n * IQ, IQ, 0, ipw, ID, half, 0, 2 * half};
            ok = cc_rope(ch->k, ch->cs, &rk) && cc_rope(ch->q, ch->cs, &rq) && cc_rope(ch->ip, ch->cs, &ri);
        }
        if (ok && q38_kv16()) {   /* K and V as every backend keeps them (float16), before anything reads them */
            CcEw r = {CC_EW_F16, n * kvo, kvo, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
            ok = cc_ew(ch->k, ch->k, NULL, NULL, NULL, &r) && cc_ew(ch->v, ch->v, NULL, NULL, NULL, &r);
        }
        if (!ok) return 0;
        /* the rows into the device caches and the host's */
        CcRegion *rg = malloc(sizeof *rg * (size_t)n * (KVH > 1 ? KVH : 1));
        CcRegion *ri = malloc(sizeof *ri * (size_t)n);
        if (!rg || !ri) { free(rg); free(ri); return 0; }
        for (int s = 0; s < n; s++) {
            for (int h = 0; h < KVH; h++)
                rg[s * KVH + h] = (CcRegion){((size_t)h * ch->cap + pb + s) * D, (size_t)s * kvo + (size_t)h * D, (size_t)D};
            ri[s] = (CcRegion){(size_t)(pb + s) * ID, (size_t)s * ipw + (size_t)IQ * ID, (size_t)ID};
        }
        size_t ko = (size_t)ch->attn_ord[i] * q38fx_kv_stride(ch, c);
        ok = (ch->kvh ? cc_copy_regions_h(ch->kc[i], ch->k, rg, n * KVH) && cc_copy_regions_h(ch->vc[i], ch->v, rg, n * KVH)
                      : cc_copy_regions(ch->kc[i], ch->k, rg, n * KVH) && cc_copy_regions(ch->vc[i], ch->v, rg, n * KVH)) &&
             cc_copy_regions(ch->ik[i], ch->ip, ri, n);
        if (ok && !lazy_kv) {
            ok = cc_copy(ch->kvd, ko, ch->k, 0, (size_t)n * kvo) &&
                 cc_copy(ch->kvd, ko + (size_t)ch->rows * kvo, ch->v, 0, (size_t)n * kvo);
            if (ok) {
                for (int s = 0; s < n; s++) ri[s] = (CcRegion){ko + 2 * (size_t)ch->rows * kvo + (size_t)s * ID, (size_t)s * ipw + (size_t)IQ * ID, (size_t)ID};
                ok = cc_copy_regions(ch->kvd, ch->ip, ri, n);
            }
        }
        free(rg); free(ri);
    }
    if (!ok) return 0;
    int nbmax = (int)(cc_bytes(ch->qsc) / 4 / (2 * q38fx_score_count(ch)));
    CcQsa ps = {1, ID, R, 0, 0, n, pb, c->idx_budget, IQ, 0, ipw, nbmax, q38fx_selrow(c), c->eps, 0, 0, 0, 0, 0, 0};
    CcAttn at = {n, QH, KVH, D, pb, ch->cap, 0, qo, 2 * D, D, qo, 2 * D, 1, 0, QH * D, 0, q38fx_selrow(c),
                 1.f / sqrtf((float)D), 0, 0};
    if (step_buf) {
        int max_pool = (n + R - 1) / R;
        if (max_pool < 1) max_pool = 1;
        CcQsa pp = {0, ID, R, 0, half, 0, 0, 0, 0, 0, 0, 0, 0, c->eps, 0, (int)ch->o_ikn[i], 0, max_pool, 0, 0};
        ok = cc_s1_qsa_pool(ch->ik[i], ch->prm, ch->pk[i], ch->pcs, step_buf, &pp, max_pool) &&
             cc_s1_qsa_sel(ch->ip, ch->pk[i], ch->qsc, ch->sel, step_buf, &ps, score_grid_x, qsa3_tiles) &&
             q38fx_attention_step(ch, i, step_buf, &at, attn_mode, attn_nb, score_grid_x);
        return ok && cc_matmul(q38fx_t(ch, &l->o), ch->ctx, 0, ch->blk, 0, n);
    }
    /* the pooled keys of the blocks this step completes (and any behind the watermark) */
    int nb = (pb + n) / R, b0 = ch->pk_valid[i];
    if (ok && nb > b0) {
        float *pc = (float *)cc_ptr(ch->pcs);
        if (half) {
            const float th = i < c->layers ? c->theta : c->mtp_theta;
            int hit = 0;
            if (q38fx_cs_omp_on() && pc) {
                for (int k = 0; k < 6; k++) {
                    if (ch->pcs_cache[k].ptr == pc && ch->pcs_cache[k].b0 == b0 && ch->pcs_cache[k].nb == nb &&
                        ch->pcs_cache[k].half_ == half && ch->pcs_cache[k].R == R && ch->pcs_cache[k].theta == th) {
                        hit = 1; break;
                    }
                }
            }
            if (!hit) {
                float pow_st[128], *pt = half <= 128 ? pow_st : (float *)malloc((size_t)half * sizeof(float));
                if (pt) {
                    for (int j = 0; j < half; j++) pt[j] = powf(th, (float)(2 * j) / c->rotary_dim);
                    for (int b = b0; b < nb; b++) {
                        const float bp = (float)(b * R);
                        for (int j = 0; j < half; j++) {
                            float ang = bp / pt[j];
                            pc[((b - b0) * half + j) * 2] = cosf(ang);
                            pc[((b - b0) * half + j) * 2 + 1] = sinf(ang);
                        }
                    }
                    if (pt != pow_st) free(pt);
                } else {
                    for (int b = b0; b < nb; b++) for (int j = 0; j < half; j++) {
                        float ang = (float)(b * R) / powf(th, (float)(2 * j) / c->rotary_dim);
                        pc[((b - b0) * half + j) * 2] = cosf(ang); pc[((b - b0) * half + j) * 2 + 1] = sinf(ang);
                    }
                }
                if (pc) {
                    int slot = -1;
                    for (int k = 0; k < 6; k++) if (ch->pcs_cache[k].ptr == pc) { slot = k; break; }
                    if (slot < 0) { slot = ch->pcs_cache_w % 6; ch->pcs_cache_w++; }
                    ch->pcs_cache[slot].ptr = pc; ch->pcs_cache[slot].b0 = b0; ch->pcs_cache[slot].nb = nb;
                    ch->pcs_cache[slot].half_ = half; ch->pcs_cache[slot].R = R; ch->pcs_cache[slot].theta = th;
                }
            }
        }
        CcQsa pp = {0, ID, R, b0, half, 0, 0, 0, 0, 0, 0, 0, 0, c->eps, 0, (int)ch->o_ikn[i], 0, nb - b0, 0, 0};
        ok = cc_qsa(ch->ik[i], ch->prm, ch->pk[i], ch->pcs, NULL, NULL, &pp);
        ch->pk_valid[i] = nb;
    }
    CcBuf *keys = ch->kc[i], *values = ch->vc[i];
    if (ok && ch->kv_window_k && n > Q38FX_DM_ROWS) {
        ok = append || q38fx_kv_window_load(ch, c, i, pb, n);
        keys = ch->kv_window_k; values = ch->kv_window_v;
    }
    return ok && q38fx_score_rows_launch(ch, m, ch->pk[i], &ps) &&
           (ch->kvh ? cc_attn_h(ch->q, keys, values, ch->ctx, ch->q, ch->sel, &at)
                    : cc_attn(ch->q, keys, values, ch->ctx, ch->q, ch->sel, &at)) &&
           cc_matmul(q38fx_t(ch, &l->o), ch->ctx, 0, ch->blk, 0, n);
}
static int q38fx_attention(Q38FlashChain *ch, Model *m, Layer *l, int i, int n, int pb) {
    return q38fx_attention_ex(ch, m, l, i, n, pb, NULL, 0, 0, 0, 0);
}
/* ns: the chunk's rows whose state a verify copies (rows 0..ns-1, into slots c0..): the
 * convolution and the recurrence split into one dispatch per copy, each ending on its
 * row (the same bits). */
/* qwen36_cuda_chain.h's q36cc_snap_tab: a verify's copies of layer i as their device addresses, so the
 * convolution and the recurrence take the verify's rows in one dispatch each (COLI_CUDA_DN_SNAP_ONE=0:
 * one a copy) */
static int q38fx_snap_tab(Q38FlashChain *ch, Model *m, int i, int c0, int ns, int *rec_off, int *ring_off) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_DN_SNAP_ONE"); on = !(e && *e == '0'); }
    const int L = m->c.layers;
    if (!on || ns < 2 || c0 + ns > Q38_SPEC_SNAPS || !cc_dev_addr_ready() ||
        !cc_reserve(&ch->snap_tab, (size_t)L * 2 * Q38_SPEC_SNAPS * 2 * sizeof(float), CC_UP)) return 0;
    unsigned long long *t = (unsigned long long *)cc_ptr(ch->snap_tab) + (size_t)i * 2 * Q38_SPEC_SNAPS;
    for (int r = 0; r < ns; r++) {
        const void *a = cc_dev_addr(ch->rec_snap[c0 + r][i]), *b = cc_dev_addr(ch->ring_snap[c0 + r][i]);
        if (!a || !b) return 0;
        t[r] = (unsigned long long)(uintptr_t)a; t[Q38_SPEC_SNAPS + r] = (unsigned long long)(uintptr_t)b;
    }
    *rec_off = i * 2 * Q38_SPEC_SNAPS * 2; *ring_off = *rec_off + Q38_SPEC_SNAPS * 2;
    return 1;
}
/* A declined overlap has not touched the convolution ring or the recurrent
 * state. Produce Z once on the main stream and keep the fused prompt path
 * available, even when the device chose a wider recurrence. */
static int q38fx_dn_prompt(const ColiCudaChainOps *ops, CcDnPrompt *part) {
    const int fused = ops->dn_prompt(part);
    if (fused >= 0 || !part->gate) return fused;
    if (!ops->matmul(part->gate, part->input, 0, part->z, 0, part->rec->S)) return 0;
    part->gate = NULL;
    return ops->dn_prompt(part);
}
static int q38fx_deltanet_ex(Q38FlashChain *ch, Model *m, Layer *l, int i, int n, int c0, int ns, int cached) {
    Cfg *c = &m->c;
    int VH = c->dn_vheads, CD = c->dn_conv_dim, V = VH * c->dn_vdim;
    int rec_off = 0, ring_off = 0;
    const int ans_tap = (ns == 0 && !ch->mx_rows && m->ans_snap_at > 0 && m->ans_snap_at - 1 >= c0 && m->ans_snap_at - 1 < c0 + n)
                        ? (m->ans_snap_at - 1 - c0) : -1;
    const int one = ns > 1 && q38fx_snap_tab(ch, m, i, c0, ns, &rec_off, &ring_off);
    int segs = ns > 1 && !one ? ns : 1;
    const int side_dn = (n <= Q38_SPEC_ROWS && ch->s1_sh_late && !ch->mx_rows && segs == 1 && q38fx_side_mixer_on()) ? 1 : 0;
    const int fused_dn = n >= 128 && n <= 2048 && !ns && !ch->mx_rows && c->dn_kdim == 128 && q38_cuda_dn_flow();
    int overlap_z = fused_dn && cached && n == 2048 && ans_tap < 0;
    int side_forked = 0;
    int ok = 1;
    if (side_dn && cc_sh_fork(0) > 0) {
        int sok = cc_matmul(q38fx_t(ch, &l->dn_z), ch->mixed, 0, ch->z, 0, n);
        if (sok) {
            const int pr = (n <= Q38_SPEC_ROWS && q38fx_dfuse_dn_on() && cc_s1_ready())
                           ? cc_matmul_pair(q38fx_t(ch, &l->dn_b), q38fx_t(ch, &l->dn_a), ch->mixed, 0,
                                            ch->ab, 0, ch->ab, (size_t)ch->rows * VH, n) : -1;
            if (pr == 0) sok = 0;
            else if (pr < 0) sok = cc_matmul(q38fx_t(ch, &l->dn_b), ch->mixed, 0, ch->ab, 0, n) &&
                                   cc_matmul(q38fx_t(ch, &l->dn_a), ch->mixed, 0, ch->ab, (size_t)ch->rows * VH, n);
        }
        ok = cc_sh_fork(1) && sok;
        side_forked = 1;
    }
    if (ok) ok = cc_matmul(q38fx_t(ch, &l->dn_qkv), ch->mixed, 0, ch->qkv, 0, n);
    if (ok && !side_forked) {
        ok = overlap_z || cc_matmul(q38fx_t(ch, &l->dn_z), ch->mixed, 0, ch->z, 0, n);
        if (ok) {
            const int pr = (n <= Q38_SPEC_ROWS && q38fx_dfuse_dn_on() && cc_s1_ready())
                           ? cc_matmul_pair(q38fx_t(ch, &l->dn_b), q38fx_t(ch, &l->dn_a), ch->mixed, 0,
                                            ch->ab, 0, ch->ab, (size_t)ch->rows * VH, n) : -1;
            if (pr == 0) ok = 0;
            else if (pr < 0) ok = cc_matmul(q38fx_t(ch, &l->dn_b), ch->mixed, 0, ch->ab, 0, n) &&
                                  cc_matmul(q38fx_t(ch, &l->dn_a), ch->mixed, 0, ch->ab, (size_t)ch->rows * VH, n);
        }
    }
    for (int r = 0; r < segs && ok; r++) {
        int s0 = ns > 1 ? r : 0, len = ns > 1 && r < ns - 1 ? 1 : n - s0;
        int snap_row = ns && !one ? 0 : ans_tap, slot = ns ? c0 + r : 0;
        if (one) { s0 = 0; len = n; }
        CcDnConv cp = {len, CD, c->dn_convk, s0 * CD, CD, s0 * CD, CD, snap_row, 1, (int)ch->o_conv[i], 0, one ? ring_off : 0, one ? ns : 0};
        CcDnRec rp = {len, VH, c->dn_kheads, c->dn_vdim, c->dn_kheads * c->dn_kdim, s0 * CD, CD, s0 * VH, VH,
                      ch->rows * VH + s0 * VH, VH, s0 * V, V, s0 * V, V, snap_row,
                      1 | (g_q38_a_direct ? 2 : 0) | (g_q38_dn_tiled ? 4 : 0), c->eps,   /* a GGUF's layout (qwen38_core.h) */
                      1.f / sqrtf((float)c->dn_kdim), 0, one ? rec_off : 0, (int)ch->o_dn[i], one ? ns : 0};
        if (fused_dn && !side_forked) {
            const ColiCudaChainOps *ops = cc_ops();
            if (ops && ops->size >= offsetof(ColiCudaChainOps, dn_prompt) + sizeof ops->dn_prompt && ops->dn_prompt) {
                ColiCudaTensor *gate = overlap_z ? q38fx_t(ch, &l->dn_z) : NULL;
                if (overlap_z && !gate) return 0;
                CcDnPrompt part = {&cp, &rp, ch->qkv, ch->ring[i], ch->cv, ch->ab, ch->z, ch->rec[i], ch->prm, ch->dny,
                                   ans_tap >= 0 ? ch->ring_snap[slot][i] : NULL, ans_tap >= 0 ? ch->rec_snap[slot][i] : NULL,
                                   gate, ch->mixed};
                int fused = q38fx_dn_prompt(ops, &part);
                if (fused >= 0) { ok = fused; continue; }
                overlap_z = 0;  /* Z is ready even if the fused convolution declined. */
            }
        }
        ok = cc_dnconv(ch->qkv, ch->prm, ch->ring[i], ch->cv, one ? ch->snap_tab : ch->ring_snap[slot][i], &cp);
        if (side_forked) {
            if (!cc_sh_fork(2)) ok = 0;
            side_forked = 0;
        }
        if (ok && overlap_z) {
            ColiCudaTensor *gate = q38fx_t(ch, &l->dn_z);
            if (!gate) return 0;
            const int z = cc_ops()->dnrec_z(c->dn_kdim, ch->cv, ch->ab, ch->z, ch->rec[i], ch->prm, ch->dny,
                                             NULL, &rp, gate, ch->mixed);
            if (z >= 0) { ok = z; continue; }
            ok = cc_matmul(q38fx_t(ch, &l->dn_z), ch->mixed, 0, ch->z, 0, n);
        }
        if (ok)
            ok = cc_dnrec(c->dn_kdim, ch->cv, ch->ab, ch->z, ch->rec[i], ch->prm, ch->dny, one ? ch->snap_tab : ch->rec_snap[slot][i], &rp);
    }
    if (side_forked) { (void)cc_sh_fork(2); side_forked = 0; }
    return ok && cc_matmul(q38fx_t(ch, &l->dn_out), ch->dny, 0, ch->blk, 0, n);
}
static int q38fx_deltanet(Q38FlashChain *ch, Model *m, Layer *l, int i, int n, int c0, int ns) {
    return q38fx_deltanet_ex(ch, m, l, i, n, c0, ns, 0);
}
/* the n-gram rows of n tokens, in order, as q38_ple fills them (history and the verify's snapshot) */
static void q38fx_ple_rows_buf(Model *m, const int *ids, int c0, int n, float *emb, CcBuf *direct_buf) {
    Cfg *c = &m->c; int E = c->ngram_heads * c->ngram_head_dim;
    Q38FlashChain *ch = q38fx_of(m);
    if (ch) ch->ple_direct_ready = 0;
    CcBuf *ebuf = direct_buf ? direct_buf : (ch ? ch->emb : NULL);
    if (ch && q38fx_ple_direct_able(m) && emb == ch->host_emb && ebuf) {
        const gguf_tensor *t = m->ple_gg;
        const gguf_ctx *g = q38_gg_ctx_of(t);
        const int NH = c->ngram_heads, rb = (c->ngram_head_dim / 32) * 18;
        int64_t stack_rows[256], *rows = (size_t)n * NH <= 256 ? stack_rows : (int64_t *)malloc((size_t)n * NH * sizeof(int64_t));
        if (rows) {
            for (int r = 0; r < n; r++) {
                int s = c0 + r;
                int64_t *hist = m->ple_history; int *hlen = &m->ple_history_len;
                int64_t p1 = *hlen >= 1 ? hist[*hlen - 1] : c->eos_id;
                int64_t p2 = *hlen >= 2 ? hist[*hlen - 2] : c->eos_id;
                for (int h = 0; h < NH; h++) rows[(size_t)r * NH + h] = q38_hash_row(m, h, h < c->heads_per_ngram ? 2 : 3, ids[s], p1, p2);
                if (ids[s] == c->eos_id) *hlen = 0;
                else if (*hlen == 0) { hist[0] = ids[s]; *hlen = 1; }
                else if (*hlen == 1) { hist[1] = ids[s]; *hlen = 2; }
                else { hist[0] = hist[1]; hist[1] = ids[s]; }
                if (s < m->snap_rows) {
                    memcpy(m->snap_ple_history[s], m->ple_history, sizeof(m->snap_ple_history[s]));
                    m->snap_ple_history_len[s] = m->ple_history_len;
                }
                if (m->ans_snap_at > 0 && s == m->ans_snap_at - 1) {
                    memcpy(m->ans_ple_history, m->ple_history, sizeof(m->ans_ple_history));
                    m->ans_ple_history_len = m->ple_history_len;
                }
            }
            uint8_t *dst = (uint8_t *)cc_ptr(ebuf);
            const long long tot = (long long)n * NH;
            const uint8_t *pmap = q38_ple_gg_mmap_ptr(m);
            #pragma omp parallel for schedule(static) if (tot >= 64)
            for (long long k = 0; k < tot; k++) {
                if (m->ple_pack.rows) q38_ple_unpack(&m->ple_pack, (size_t)rows[k], dst + k * rb);
                else if (pmap) memcpy(dst + k * rb, pmap + (size_t)rows[k] * (size_t)rb, (size_t)rb);
                else if (gguf_read(g, t, dst + k * rb, rows[k] * rb, rb)) { fprintf(stderr, "GGUF %s: read failed\n", t->name); exit(1); }
            }
            __atomic_fetch_add(&m->ple_rows_wanted, (uint64_t)tot, __ATOMIC_RELAXED);
            __atomic_fetch_add(&m->ple_reads, (uint64_t)tot, __ATOMIC_RELAXED);
            if (rows != stack_rows) free(rows);
            ch->ple_direct_ready = 1;
            return;
        }
    }
    for (int r = 0; r < n; r++) {
        int s = c0 + r; float *e = emb + (size_t)r * E;
        Q38Seq *q = m->mux_rows ? m->mux_rows[s].seq : NULL;   /* a multiplexed step: each row its own conversation's history */
        int64_t *hist = q ? q->ple_history : m->ple_history;
        int *hlen = q ? &q->ple_history_len : &m->ple_history_len;
        int64_t p1 = *hlen >= 1 ? hist[*hlen - 1] : c->eos_id;
        int64_t p2 = *hlen >= 2 ? hist[*hlen - 2] : c->eos_id;
        if (!q && m->ple_pref && s < m->ple_pref_rows)
            memcpy(e, m->ple_pref + (int64_t)s * c->ngram_heads * c->ngram_head_dim, (size_t)E * sizeof(float));
        else for (int h = 0; h < c->ngram_heads; h++) {
            int ng = h < c->heads_per_ngram ? 2 : 3;
            q38_ple_row(m, q38_hash_row(m, h, ng, ids[s], p1, p2), e + (int64_t)h * c->ngram_head_dim);
        }
        if (ids[s] == c->eos_id) *hlen = 0;
        else if (*hlen == 0) { hist[0] = ids[s]; *hlen = 1; }
        else if (*hlen == 1) { hist[1] = ids[s]; *hlen = 2; }
        else { hist[0] = hist[1]; hist[1] = ids[s]; }
        if (!q && s < m->snap_rows) {
            memcpy(m->snap_ple_history[s], m->ple_history, sizeof(m->snap_ple_history[s]));
            m->snap_ple_history_len[s] = m->ple_history_len;
        }
        if (!q && m->ans_snap_at > 0 && s == m->ans_snap_at - 1) {
            memcpy(m->ans_ple_history, m->ple_history, sizeof(m->ans_ple_history));
            m->ans_ple_history_len = m->ple_history_len;
        }
    }
}
static void q38fx_ple_rows(Model *m, const int *ids, int c0, int n, float *emb) {
    Q38FlashChain *ch = q38fx_of(m);
    q38fx_ple_rows_buf(m, ids, c0, n, emb, ch ? ch->emb : NULL);
}
/* The PLE's key and value projections (BF16 in a GGUF) as BF16 rows, a GGUF's type 30, where the
 * backend has its kernels: half the bytes of the f32 copy the chain uploaded before. A decode step
 * reads them through the BF16 GEMV (each weight exact as a float); a prompt chunk's rows go through
 * the f16 tiles (a BF16 weight of magnitude 2^-17 or more is exact in f16, 0.02 % of Qwen3.8's are
 * smaller; the activations in f16 as the trunk's GGUF GEMMs take them), where the three-part TF32
 * GEMM over the f32 copy took 140 ms of a 470-token prompt's 1,000 on an RTX PRO 4000.
 * COLI_CUDA_CHAIN_PLE_BF16=0 keeps the f32 copy. */
static ColiCudaTensor *q38fx_tb(Q38FlashChain *ch, Q38Weight *w) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PLE_BF16"); on = !(e && *e == '0'); }
    if (!on || !w || w->gpu || w->cc || w->q8 || !w->data || w->kind != Q38_WEIGHT_BF16 || w->cols % 32 ||
        coli_cuda_block_elems(130) <= 0) return q38fx_t(ch, w);
    ColiCudaTensor *t = NULL;
    if (!coli_cuda_tensor_upload(&t, w->data, NULL, 130, w->cols, w->rows, ch->dev)) return q38fx_t(ch, w);
    w->cc = t;
    return t;
}
static int q38fx_ple_ex_buf(Q38FlashChain *ch, Model *m, int n, int c0, int ns, int emb_up_ready, CcBuf *direct_buf) {
    Cfg *c = &m->c; Layer *l = &m->L[c->ple_layer];
    int W = c->hc_width, H = c->hidden, E = c->ngram_heads * c->ngram_head_dim;
    size_t pc = q38fx_ple_cells(c);
    int ok;
    if (ch->ple_direct_ready && q38fx_ple_direct_able(m) && !ch->mx_rows) {
        CcPle dq = {2, n, 0, E, 0, 0, 0, 0, 0, -1, 0, 0.f, 0, 0, 0};
        ok = cc_ple(direct_buf ? direct_buf : ch->emb, NULL, NULL, NULL, ch->embd, NULL, NULL, NULL, &dq);
    } else if (emb_up_ready) {
        ok = cc_copy(ch->embd, 0, ch->emb, 0, (size_t)n * E);
    } else {
        ok = cc_write(ch->emb, 0, ch->host_emb, (size_t)n * E * 4) && cc_copy(ch->embd, 0, ch->emb, 0, (size_t)n * E);
    }
    if (ok) {
        ColiCudaTensor *tk = q38fx_tb(ch, &l->ple_key), *tv = q38fx_tb(ch, &l->ple_value);
        const int pkv = (n <= Q38FX_DM_ROWS && q38fx_multi_proj_on() && cc_s1_ready())
                        ? cc_matmul_pair(tk, tv, ch->embd, 0, ch->keys, 0, ch->val, 0, n) : -1;
        if (pkv == 0) ok = 0;
        else if (pkv < 0) ok = cc_matmul(tk, ch->embd, 0, ch->keys, 0, n) && cc_matmul(tv, ch->embd, 0, ch->val, 0, n);
    }
    CcPle g = {0, n, c->hc_count, H, c->ple_convk, c->ngram_size, 0, q38fx_ho(ch, W), 0, -1, 0, c->eps, (int)ch->o_ple, 0, 0};
    ok = ok && cc_ple(ch->keys, q38fx_hb(ch), ch->val, ch->prm, ch->gated, ch->normv, NULL, NULL, &g);
    if (ns <= 1) {
        int ans_tap = (ns == 0 && !ch->mx_rows && m->ans_snap_at > 0 && m->ans_snap_at - 1 >= c0 && m->ans_snap_at - 1 < c0 + n)
                      ? (m->ans_snap_at - 1 - c0) : -1;
        int snap = ns ? ch->ple_slot[1 + c0] : ch->ple_slot[1];
        CcPle cv = {1, n, c->hc_count, H, c->ple_convk, c->ngram_size, 0, q38fx_ho(ch, W), 0, ns ? 0 : ans_tap,
                    (int)((size_t)snap * pc), c->eps, 0, (int)ch->o_pconv, (int)((size_t)ch->ple_slot[0] * pc)};
        return ok && cc_ple(NULL, q38fx_hb(ch), NULL, NULL, ch->gated, ch->normv, ch->prm, ch->ple_ring, &cv);
    }
    if (!emb_up_ready) ok = ok && cc_reserve(&ch->gseg, (size_t)n * W * 4, CC_DEV) && cc_reserve(&ch->nseg, (size_t)n * W * 4, CC_DEV);
    for (int r = 0; r < ns && ok; r++) {
        int len = r < ns - 1 ? 1 : n - r;
        CcBuf *gb = ch->gated, *nb = ch->normv;
        if (r) {
            ok = cc_copy(ch->gseg, 0, ch->gated, (size_t)r * W, (size_t)len * W) &&
                 cc_copy(ch->nseg, 0, ch->normv, (size_t)r * W, (size_t)len * W);
            gb = ch->gseg; nb = ch->nseg;
        }
        CcPle cv = {1, len, c->hc_count, H, c->ple_convk, c->ngram_size, 0, r * W, 0, 0,
                    (int)((size_t)ch->ple_slot[1 + c0 + r] * pc), c->eps, 0, (int)ch->o_pconv,
                    (int)((size_t)ch->ple_slot[0] * pc)};
        ok = ok && cc_ple(NULL, ch->hyper, NULL, NULL, gb, nb, ch->prm, ch->ple_ring, &cv);
    }
    return ok;
}
static int q38fx_ple_ex(Q38FlashChain *ch, Model *m, int n, int c0, int ns, int emb_up_ready) {
    return q38fx_ple_ex_buf(ch, m, n, c0, ns, emb_up_ready, ch ? ch->emb : NULL);
}
static int q38fx_ple(Q38FlashChain *ch, Model *m, int n, int c0, int ns) {
    return q38fx_ple_ex_buf(ch, m, n, c0, ns, 0, ch ? ch->emb : NULL);
}
static int q38fx_shared(Q38FlashChain *ch, Model *m, Layer *l, int i, int n) {
    Cfg *c = &m->c; int SI = c->shared_inter;
    CcEw sw = {CC_EW_SWIGLU, n * SI, SI, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    const int glu = cc_matmul_glu(q38fx_t(ch, &l->sh_g), q38fx_t(ch, &l->sh_u), ch->mixed, ch->hs, n);   /* the gate's and up's sums in one pass */
    return (glu > 0 || (glu < 0 && cc_matmul(q38fx_t(ch, &l->sh_g), ch->mixed, 0, ch->gs, 0, n) &&
                        cc_matmul(q38fx_t(ch, &l->sh_u), ch->mixed, 0, ch->us, 0, n) && cc_ew(ch->hs, ch->gs, ch->us, NULL, NULL, &sw))) &&
           cc_matmul(q38fx_t(ch, &l->sh_d), ch->hs, 0, ch->ds, 0, n) && cc_matmul(ch->t_sg[i], ch->mixed, 0, ch->sgd, 0, n);
}
/* block = routed + sigmoid(gate) * shared (q38_moe's out), then hyper += inject x block */
static int q38fx_moe_apply(Q38FlashChain *ch, Model *m, int n, CcBuf *routed) {
    Cfg *c = &m->c;
    CcEw cb = {CC_EW_COMBINE, n * c->hidden, c->hidden, 1, 1 | 2 | 4 | 8, 1, 0, 0, 0, 0, 0, 1.f};
    return cc_ew(ch->blk, NULL, routed, ch->ds, ch->sgd, &cb) && q38fx_gr_apply(ch, m, ch->inj_m, n);
}
/* Layer i's new K/V and index-key rows (an attention layer's) into the host's caches once
 * their frame is done */
static void q38fx_kv_down(Q38FlashChain *ch, Model *m, int i, int n, int pb) {
    Cfg *c = &m->c; int kvo = c->kv_heads * c->head_dim, ID = c->idx_dim;
    if (!q38fx_attn_at(c, i)) return;
    if (q38fx_kv_lazy_on() && !ch->mx_rows && i < c->layers) {
        if (ch->kv_host_synced && ch->kv_host_synced[i] > pb) ch->kv_host_synced[i] = pb;
        ch->kv_host_dirty = 1;
        return;
    }
    const float *kv = (const float *)cc_ptr(ch->kvd) + (size_t)ch->attn_ord[i] * q38fx_kv_stride(ch, c);
    for (int s = 0; s < n; s++) {
        for (int h = 0; h < c->kv_heads; h++) {
            size_t dst = ((size_t)h * m->kv_cap + pb + s) * c->head_dim, src = (size_t)s * kvo + (size_t)h * c->head_dim;
            if (q38_kv16()) {
                kv16_pack((uint16_t *)(float *)m->K[i] + dst, kv + src, c->head_dim);
                kv16_pack((uint16_t *)(float *)m->V[i] + dst, kv + (size_t)ch->rows * kvo + src, c->head_dim);
            } else {
                memcpy((float *)m->K[i] + dst, kv + src, c->head_dim * sizeof(float));
                memcpy((float *)m->V[i] + dst, kv + (size_t)ch->rows * kvo + src, c->head_dim * sizeof(float));
            }
        }
        memcpy(m->IK[i] + (size_t)(pb + s) * ID, kv + 2 * (size_t)ch->rows * kvo + (size_t)s * ID, ID * sizeof(float));
    }
    if (ch->kv_host_synced) {
        if (ch->kv_host_synced[i] > pb) ch->kv_host_synced[i] = pb + n;
        else if (ch->kv_host_synced[i] == pb) ch->kv_host_synced[i] = pb + n;
    }
}
