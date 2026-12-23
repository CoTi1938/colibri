/* q38_flash_stage.h -- Supplying a frame's experts in qwen38_flash_cuda.h.
 *
 * The table names resident weights directly. For experts in the host
 * pool, a prompt can fetch a layer ahead or wait for the router's picks.
 * The copy schedule must leave the current layer's weights intact until
 * their last reader finishes. */

static int q38fx_dm_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_MOE"); on = !(e && *e == '0'); }
    return on;
}
static int q38fx_dm_able(Q38FlashChain *ch, Model *m) {
    Cfg *c = &m->c; int E = c->experts, K = c->topk, L = c->layers;
    const char *g = getenv("Q38_MOE_GROUPED");
    if (!q38fx_dm_wanted() || !cc_moe_ready() || E <= 0 || E > CC_ROUTE_EMAX || K < 1 || K > 32 || rt_fp ||
        g_q38_act || g_q38_dump || g_q38_cov || (g && g[0] == '0') || !qt_experts_on() || qt_chain_devices() != 1) return 0;
    if (c->hidden % 32 || c->inter % 32 || c->hidden > CC_MOE_DIM_MAX || c->inter > CC_MOE_DIM_MAX) return 0;
    if (!qt_chain_format(&ch->dm_fmt, &ch->dm_gs) || (ch->dm_fmt == 4 && (ch->dm_gs < 16 || ch->dm_gs % 16))) return 0;
    /* the host's share of a step takes its distinct experts in waves of the RAM cache's slots
     * (q38_moe_decode_grouped), so a cache of one slot or more serves it */
    for (int i = 0; i < L; i++) {
        if (!(q38_layer_int4(m, i) || g_q38_gguf) || m->cache[i].cap < 1) return 0;
        int fg, fd;
        if (ch->dm_fmt >= 100 && (!qt_chain_layer_format(i, &fg, &fd) || !cc_moe_block_type(fg - 100) || !cc_moe_block_type(fd - 100)))
            return 0;
    }
    return 1;
}
/* After the tier's warm start (q38_tier_warm): q38fx_setup turned a decode step's routed experts in the frame off
 * when a layer's RAM cache had fewer slots than a step's distinct experts (q38fx_dm_able), before anything was on
 * the card. With every routed expert on the card the host computes none, so the cache needs those slots but none
 * of their memory: empty caches are given them and the frame takes the experts. An A/B on an RTX 5090 (a
 * 256-expert GGUF, every expert in VRAM) with `--ram 16`: 54 slots a layer, every expert on the host, 30-32 tok/s
 * and 8.5-10.3 GB read a request; with 80 slots 47-48 tok/s and nothing read. */
static void q38fx_dm_recheck(Model *m) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!ch || !ch->ok || ch->dm_on) return;
    Cfg *c = &m->c; int L = c->layers, E = c->experts, K = c->topk;
    const int need = Q38FX_DM_ROWS * K < E ? Q38FX_DM_ROWS * K : E;
    int short_slots = 0;
    for (int i = 0; i < L; i++) {
        if (m->cache[i].cap >= need) continue;
        if (m->cache[i].n) return;   /* experts already in it: its table stays */
        short_slots = 1;
    }
    if (!short_slots) return;   /* q38fx_dm_able said no for another reason */
    for (int i = 0; i < L; i++)
        for (int e = 0; e < E; e++) {
            ColiCudaTensor *g, *u, *d;
            if (!qt_chain_resident(i, e, ch->dev, &g, &u, &d)) return;   /* the host would compute some */
        }
    if (!(ch->dm_cap0 = malloc((size_t)L * sizeof(int)))) return;
    for (int i = 0; i < L; i++) ch->dm_cap0[i] = m->cache[i].cap;
    for (int i = 0; i < L; i++)
        if (m->cache[i].cap < need && q38_cache_slots_set(&m->cache[i], need)) { q38fx_dm_caps_back(ch, m); return; }
    ch->dm_on = q38fx_dm_able(ch, m);
    if (!ch->dm_on) { q38fx_dm_caps_back(ch, m); return; }
    q38fx_head_card(ch, m);
    fprintf(stderr, "[chain] qwen38: every routed expert on the card: the layers' RAM caches take %d slots (none of them "
                    "filled) and a decode step's routed experts run in the frame\n", need);
}
static int q38fx_stage_table(Q38FlashChain *ch, Model *m);
/* the step's buffers, and the table when the tier's residents moved (the tier held) */
/* the routed experts' scratch for ch->rows rows: their routes up and down, their hidden rows and
 * sum, the experts' table */
static int q38fx_la_on(void);
static int q38fx_dm_bufs(Q38FlashChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->layers, E = c->experts, K = c->topk, D = c->hidden, I = c->inter;
    size_t r = (size_t)ch->rows, ne = (size_t)L * E, F = sizeof(float);
    size_t hid = cc_moe_hid_floats((int)q38fx_verify_rows(ch), K, D, I, E) * F;
    if (!ch->lane_cur && ch->ws_arena && !ch->mtp_on && !ch->ar_scratch_active &&
        (!ch->dm_hid || cc_bytes(ch->dm_hid) < hid)) {
        const size_t off = q38fx_moe_ws_plan(m, r);
        CcBuf *slice = off ? cc_slice(ch->ws_arena, off, hid) : NULL;
        if (slice) {
            if (ch->dm_hid) q38fx_graph_invalidate(ch);
            cc_free(ch->dm_hid);
            ch->dm_hid = slice;
        }
    }
    return cc_reserve(&ch->dm_ids, (size_t)L * r * K * 4, CC_DEV) && cc_reserve(&ch->dm_w, (size_t)L * r * K * F, CC_DEV) &&
           cc_reserve(&ch->dm_idsd, (size_t)L * r * K * 4, CC_DOWN) && cc_reserve(&ch->dm_wd, (size_t)L * r * K * F, CC_DOWN) &&
           cc_reserve(&ch->dm_hid, hid, CC_DEV) && cc_reserve(&ch->dm_y, r * D * F, CC_DEV) &&
           cc_reserve(&ch->dm_hy, r * D * F, CC_UP) && cc_reserve(&ch->dm_dfl, 64, CC_DOWN) && cc_reserve(&ch->dm_hfl, 64, CC_UP) &&
           cc_reserve(&ch->dm_tab, ne * sizeof(CcExpert), CC_DEV) &&
           (!q38fx_lookahead_top2_on() || (cc_reserve(&ch->la_ids, (size_t)K * 4, CC_DEV) && cc_reserve(&ch->la_w, (size_t)K * F, CC_DEV))) &&
           (!q38fx_la_on() || (cc_reserve(&ch->la_lg, r * E * F, CC_DEV) && cc_reserve(&ch->la_ids, r * K * 4, CC_DEV) &&
                            cc_reserve(&ch->la_w, r * K * F, CC_DEV) && cc_reserve(&ch->la_idsd, (size_t)L * r * K * 4, CC_DOWN)));
}
/* COLI_CUDA_CHAIN_STAGE_RING=0: every staged layer's places from the staging's start, its copy after the
 * layer before read its own */
static int q38fx_ring_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_STAGE_RING"); on = !(e && *e == '0'); }
    return on;
}
static int q38fx_dm_begin(Q38FlashChain *ch, Model *m, int n) {
    Cfg *c = &m->c; int L = c->layers, E = c->experts, K = c->topk;
    size_t ne = (size_t)L * E;
    if (!ch->dm_host) {
        ch->dm_host = malloc(ne * sizeof(CcExpert)); ch->dm_res = calloc(ne, 1); ch->dm_part = calloc(L, sizeof(int));
        ch->dm_ran = calloc(L, 1); ch->dm_dev = malloc((size_t)Q38FX_DM_ROWS * K); ch->dm_partd = calloc(L, sizeof(int));
        if (!ch->dm_host || !ch->dm_res || !ch->dm_part || !ch->dm_ran || !ch->dm_dev || !ch->dm_partd) return 0;
    }
    if (!q38fx_dm_bufs(ch, m)) return 0;
    if (ch->pool_cpu && ch->pool_of && !cc_reserve(&ch->dm_tabd, ne * sizeof(CcExpert), CC_DEV)) ch->pool_cpu = 0;
    if (!ch->dm_held) { qt_chain_hold(1); ch->dm_held = 1; }
    if (ch->own && ch->dm_read) {   /* the chain's slots: the newcomers landed, the entries rewritten, then the frame */
        if (!q38fx_promote_settle(ch, m, n)) return 0;
        const int want_fifo = q38fx_stage_fifo_on() && q38fx_ring_on() && cc_fetch_stage_ready();
        if (n > Q38FX_DM_ROWS && (ch->stage_dirty || ch->dm_fifo_built != want_fifo) && ch->dm_stage && cc_fetch_ready()) {
            if (!q38fx_stage_table(ch, m)) return 0;
            ch->stage_dirty = 0;
        }
        return 1;
    }
    unsigned ep = qt_chain_epoch();
    if (ch->dm_read && ep == ch->dm_epoch) return 1;
    for (int i = 0; i < L; i++) {
        int miss = 0;
        for (int e = 0; e < E; e++) {
            CcExpert *x = &ch->dm_host[(size_t)i * E + e];
            ColiCudaTensor *g, *u, *d;
            memset(x, 0, sizeof *x);
            int on = 0;
            if (ch->own) { if (ch->vslot[(size_t)i * E + e] >= 0) { q38fx_vram_entry(ch, ch->vslot[(size_t)i * E + e], i, x); on = 1; } }
            else on = qt_chain_resident(i, e, ch->dev, &g, &u, &d) && cc_tensor_dev(g, &x->g, &x->gs, NULL) &&
                      cc_tensor_dev(u, &x->u, &x->us, NULL) && cc_tensor_dev(d, &x->d, &x->ds, NULL);
            if (!on && ch->fixed_table && ch->fixed_table[(size_t)i * E + e].g) {
                *x = ch->fixed_table[(size_t)i * E + e];
                on = 1;
            }
            if (!on) memset(x, 0, sizeof *x);
            if (!on && ch->pool_of && ch->pool_of[(size_t)i * E + e] >= 0 && q38fx_pool_entry(ch, m, i, ch->pool_of[(size_t)i * E + e], x))
                on = 2;   /* the host pool's: the device reads it over the bus */
            ch->dm_res[(size_t)i * E + e] = (uint8_t)on; miss |= !on;
        }
        ch->dm_part[i] = miss;
    }
    CcExpert *td = NULL;   /* the decode table: the pool's entries left to the CPU */
    if (ch->pool_cpu && ch->dm_tabd) {
        if (!(td = malloc(ne * sizeof(CcExpert)))) ch->pool_cpu = 0;
        else {
            memcpy(td, ch->dm_host, ne * sizeof(CcExpert));
            for (int i = 0; i < L; i++) {
                int any = 0;
                for (int e = 0; e < E; e++) { size_t j = (size_t)i * E + e; if (ch->dm_res[j] != 1) { any = 1; if (ch->dm_res[j] >= 2) memset(&td[j], 0, sizeof *td); } }
                ch->dm_partd[i] = any;
            }
        }
    }
    int wok = cc_begin() && cc_write(ch->dm_tab, 0, ch->dm_host, ne * sizeof(CcExpert)) && (!td || cc_write(ch->dm_tabd, 0, td, ne * sizeof(CcExpert))) && cc_submit(1);
    /* the mapped copies a settle's changes go through (q38fx_promote_settle); without them it writes each entry */
    if (wok && ch->own && cc_reserve(&ch->dm_tabu, ne * sizeof(CcExpert), CC_UP)) {
        memcpy(cc_ptr(ch->dm_tabu), ch->dm_host, ne * sizeof(CcExpert));
        if (td && cc_reserve(&ch->dm_tabdu, ne * sizeof(CcExpert), CC_UP)) memcpy(cc_ptr(ch->dm_tabdu), td, ne * sizeof(CcExpert));
        else if (td) { cc_free(ch->dm_tabu); ch->dm_tabu = NULL; }
    }
    free(td);
    if (!wok) return 0;
    if (ch->dm_stage && cc_fetch_ready() && !q38fx_stage_table(ch, m)) {
        if (cc_lost()) return 0;
        fprintf(stderr, "[chain] qwen38: no room for a prompt chunk's staging table; its pooled experts are read where they are\n");
        cc_free(ch->dm_stage); ch->dm_stage = NULL;
    }
    ch->dm_epoch = ep; ch->dm_read = 1; ch->stage_dirty = 0; q38fx_chg_clear(ch);
    return 1;
}
/* A prompt chunk's table: each layer's pooled experts (up to dm_stage_cap) at their places in
 * dm_stage, and the copies that put them there (dm_fr, dm_fro[i] and dm_frn[i] a layer's, the
 * runs of the pool's places a layer has side by side merged). Only the layers a prompt chunk runs
 * in the frame (dm_part 0: every expert on the card or in the pool): a layer that can miss takes
 * the host's route, which waits for no copy and starts none, and the copies go from one framed
 * layer to the next (q38fx_dm_card). A layer staged there and run on the host broke that chain:
 * the next framed layer waited for its copy and read places nobody had copied to (#2764: a pool
 * that held every non-resident expert of the first layers, the tier evicting some residents of
 * those layers after a long prompt, and every later prompt read garbage there). */
static int q38fx_fifo_fits(int h, size_t pos0, size_t S, size_t gu_sz, size_t dn_sz) {
    if (h <= 0) return 1;
    size_t pos = pos0, a0 = pos0, lim = S;
    int wrapped = 0;
    for (int r = 0; r < h; r++) {
        if (pos + gu_sz > lim) {
            if (r == 0) { a0 = pos = 0; }
            else if (!wrapped) { wrapped = 1; pos = 0; lim = a0; }
            if (pos + gu_sz > lim) return 0;
        }
        pos += gu_sz;
    }
    for (int r = 0; r < h; r++) {
        if (pos + dn_sz > lim) {
            if (!wrapped) { wrapped = 1; pos = 0; lim = a0; }
            if (pos + dn_sz > lim) return 0;
        }
        pos += dn_sz;
    }
    return 1;
}
static void q38fx_sort_for_fetch(const Q38FlashChain *ch, int i, int E, int *elig, int ne_i, int h,
                                   const uint32_t *hl) {
    if (h <= 0 || ne_i <= h || !q38fx_stage_hot_first_on()) return;
    /* Shell-sort elig[0..ne_i) by (usage DESC, e ASC) */
    for (int gap = ne_i / 2; gap > 0; gap /= 2) {
        for (int a = gap; a < ne_i; a++) {
            int ea = elig[a];
            uint32_t ca = hl ? hl[ea] : 0u;
            int b = a;
            while (b >= gap) {
                int eb = elig[b - gap];
                uint32_t cb = hl ? hl[eb] : 0u;
                if (cb > ca || (cb == ca && eb < ea)) break;
                elig[b] = eb;
                b -= gap;
            }
            elig[b] = ea;
        }
    }
    /* Re-sort the chosen top-h winners by (pool_of ASC, e ASC) so adjacent pool runs coalesce in CcFetch */
    const int *pof = ch->pool_of;
    for (int gap = h / 2; gap > 0; gap /= 2) {
        for (int a = gap; a < h; a++) {
            int ea = elig[a];
            int pa = pof ? pof[(size_t)i * E + ea] : ea;
            int b = a;
            while (b >= gap) {
                int eb = elig[b - gap];
                int pb = pof ? pof[(size_t)i * E + eb] : eb;
                if (pb < pa || (pb == pa && eb < ea)) break;
                elig[b] = eb;
                b -= gap;
            }
            elig[b] = ea;
        }
    }
}
static void q38fx_stage_order_elig(const Q38FlashChain *ch, int i, int E, int *elig, int ne_i, int h) {
    uint32_t **hist = rt_counts_all();
    q38fx_sort_for_fetch(ch, i, E, elig, ne_i, h, hist ? hist[i] : NULL);
}
/* Shared KV publishes the new rows before routing, whether or not
 * the split needed extra fixed weights. Keep both windows intact when
 * the next attention layer may already be filling them. */
static int q38fx_idle_window(const Q38FlashChain *ch, const Cfg *c, int i) {
    return ch->kv_shared && c->is_attn &&
           (i + 1 == c->layers || !c->is_attn[i + 1] || c->is_attn[i]);
}
/* The mapped host planes own the prefix. On a recurrent layer the
 * value window is free until the route pass, unless this layer will
 * prefetch the following attention prefix. The phase-copy fence runs
 * after the dense products on the main stream. */
static int q38fx_dense_window(const Q38FlashChain *ch, const Cfg *c, int i, int join, int past) {
    return ch->q38_auto && ch->kv_shared && ch->kv_window_v && !ch->mtp_on &&
           !ch->kv_want && !ch->verify_active && !ch->placement.active &&
           c->is_attn && i >= 0 && i < c->layers && !c->is_attn[i] &&
           (!join || !past || q38fx_idle_window(ch, c, i));
}
static int q38fx_down_ahead(const Q38FlashChain *ch, const Cfg *c, int i, int n, size_t span) {
    if (!span || !ch->kv_window_k || !q38fx_idle_window(ch, c, i)) return 0;
    const size_t size = cc_bytes(ch->kv_window_k);
    const size_t tags = ch->kv_tags ? cc_bytes(ch->kv_tags) : 0;
    if (size <= tags || !cc_dev_addr(ch->kv_window_k)) return 0;
    const size_t slots = (size - tags) / span;
    return slots < (size_t)n ? (int)slots : n;
}
/* The preceding group's output and normalized residual are dead after
 * routing. Both can hold extra gate/up pairs until down writes the new
 * output. In FIFO mode dm_fr is unused, so each layer has E free entries. */
static void q38fx_phase_pairs(Q38FlashChain *ch, const Cfg *c, int i, int E, const int *elig, int n,
                              int first, int down, size_t pair) {
    /* The shared normalization view is also expert scratch during GU. */
    /* The mapped rows already hold the entire prefix after attention.
     * Keep the window when the following attention can prefetch into it. */
    const int idle = q38fx_idle_window(ch, c, i);
    CcBuf *bufs[] = {ch->lm_gu_tail, ch->mg_y, q38fx_in_ws(ch, ch->hn) ? NULL : ch->hn,
                     idle ? ch->kv_window_v : NULL};
    int r = first;
    for (int b = 0; b < 4 && r < n; ++b) {
        const char *base = bufs[b] ? (const char *)cc_dev_addr(bufs[b]) : NULL;
        if (!base) continue;
        const size_t slots = cc_bytes(bufs[b]) / pair;
        const int count = slots < (size_t)(n - r) ? (int)slots : n - r;
        ch->lm_gu_count[i][b] = count;
        for (int t = 0; t < count; ++t, ++r) {
            const size_t j = (size_t)i * E + elig[r], dst = (size_t)t * pair;
            const char *src = q38fx_pool_hptr(ch, ch->pool_of[j]);
            ch->dm_fr[(size_t)i * E + r - first] = (CcFetch){src, dst, pair};
            CcExpert *x = &ch->dm_hostb[j];
            x->g = base + dst;
            x->u = base + dst + pair / 2;
            if (r < down) x->host = 0;
        }
    }
}
static int q38fx_phase_fetch(Q38FlashChain *ch, int i, int E, int bank) {
    if ((unsigned)i >= Q38_LAYERS) return 1;
    const int *counts = ch->lm_gu_count[i];
    if (!counts[0] && !counts[1] && !counts[2] && !counts[3]) return 1;
    /* The main stream has consumed the preceding output, even when the
     * residual update was folded into this layer's first pass. The copy
     * stream already owns the ordinary gate/up transfer for this bank. */
    if (!cc_fetch_done_at(bank)) return 0;
    CcBuf *bufs[] = {ch->lm_gu_tail, ch->mg_y, ch->hn, ch->kv_window_v};
    if (counts[3]) ch->kv_window_end = ch->kv_next = 0;
    const CcFetch *list = ch->dm_fr + (size_t)i * E;
    for (int b = 0; b < 4; ++b) {
        if (!counts[b]) continue;
        if (!cc_fetch_stage(bufs[b], list, counts[b], bank, bank)) return 0;
        for (int j = 0; j < counts[b]; ++j) ch->dm_stage_bytes += (double)list[j].bytes;
        list += counts[b];
    }
    return 1;
}
/* Fence the last attention reader. The copy stream records the same
 * event for any remaining projections, so one wait covers both parts. */
static int q38fx_start_down(Q38FlashChain *ch, const CcFetch *down, int count, int bank) {
    ch->kv_window_end = ch->kv_next = 0;
    return cc_fetch_done_at(bank) && cc_fetch_stage(ch->kv_window_k, down, count, bank, bank);
}
static int q38fx_stage_table(Q38FlashChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->layers, E = c->experts;
    size_t ne = (size_t)L * E;
    if (!ch->dm_hostb) {
        ch->dm_hostb = malloc(ne * sizeof(CcExpert)); ch->dm_fro = calloc(L, sizeof(int)); ch->dm_frn = calloc(L, sizeof(int));
        ch->dm_fr = malloc(ne * sizeof(CcFetch)); ch->dm_iv = calloc((size_t)4 * L, sizeof(size_t));
        if (!ch->dm_hostb || !ch->dm_fro || !ch->dm_frn || !ch->dm_fr || !ch->dm_iv) return 0;
    }
    if (!cc_reserve(&ch->dm_tabb, ne * sizeof(CcExpert), CC_DEV)) return 0;
    const char *base = (const char *)cc_dev_addr(ch->dm_stage);
    if (!base) return 0;
    const int fifo = q38fx_stage_fifo_on() && q38fx_ring_on() && cc_fetch_stage_ready();
    if (fifo && !ch->dm_fr_gu) {
        ch->dm_fr_gu = malloc(ne * sizeof(CcFetch)); ch->dm_fr_d = malloc(ne * sizeof(CcFetch));
        ch->dm_fro_gu = calloc(L, sizeof(int)); ch->dm_frn_gu = calloc(L, sizeof(int));
        ch->dm_fro_d = calloc(L, sizeof(int)); ch->dm_frn_d = calloc(L, sizeof(int));
        ch->dm_staged_ord = calloc(L, sizeof(int));
        ch->dm_iv_gu = calloc((size_t)4 * L, sizeof(size_t)); ch->dm_iv_d = calloc((size_t)4 * L, sizeof(size_t));
        if (!ch->dm_fr_gu || !ch->dm_fr_d || !ch->dm_fro_gu || !ch->dm_frn_gu || !ch->dm_fro_d ||
            !ch->dm_frn_d || !ch->dm_staged_ord || !ch->dm_iv_gu || !ch->dm_iv_d) return 0;
    }
    ch->dm_rg_built = 0;
    int ms_hyb = 0;
    if (q38fx_ms_on()) { int nh = 0; for (int i = 0; i < L; i++) nh += ch->dm_part[i] != 0; ms_hyb = 2 * nh > L; }
    ch->dm_fifo_bytes = 0;
    if (fifo) {
        const size_t S = ch->dm_stage_size & ~(size_t)255u;
        const int phased = ch->lm_phase_rows > 0;
        const int extra = phased && ch->q38_auto && L <= Q38_LAYERS &&
                          q38_cuda_option("COLI_CUDA_Q38_PHASE_EXTRA", 1);
        memset(ch->lm_gu_count, 0, sizeof ch->lm_gu_count);
        memset(ch->lm_down_ahead, 0, sizeof ch->lm_down_ahead);
        ch->lm_gu_output = phased && ch->mg_y ? cc_dev_addr(ch->mg_y) : NULL;
        const size_t D = phased ? S : ch->dm_stage_down ? cc_bytes(ch->dm_stage_down) : 0;
        const char *d_base = D && !phased ? (const char *)cc_dev_addr(ch->dm_stage_down) : base;
        if (!d_base) return 0;
        size_t full_bytes = 0;
        int complete = 1;
        size_t pos = 0;
        int kg = 0, kd = 0, sord = 0;
        int *elig = (int *)malloc((size_t)E * sizeof(int));
        if (!elig) return 0;
        for (int i = 0; i < L; i++) {
            int64_t gb = 0, db = 0;
            ch->dm_fro_gu[i] = kg; ch->dm_fro_d[i] = kd; ch->dm_fro[i] = 0;
            int typed = q38fx_pool_types(m, i, &gb, &db) && !ch->dm_part[i] && !ms_hyb;
            int ne_i = 0;
            for (int e = 0; e < E; e++) {
                size_t j = (size_t)i * E + e;
                ch->dm_hostb[j] = ch->dm_host[j];
                if (typed && ch->dm_res[j] >= 2) elig[ne_i++] = e;
            }
            const size_t gu_sz = 2 * Q38FX_PAD(gb), dn_sz = Q38FX_PAD(db);
            int cap = q38fx_stage_cap(ch, i);
            int hmax = ne_i < cap ? ne_i : cap;
            int lo = 0, hi = (typed && gu_sz && dn_sz) ? hmax : 0;
            if (D) {
                pos = 0;
                if (hi) {
                    const size_t ng = S / gu_sz, nd = D / dn_sz, both = ng < nd ? ng : nd;
                    const int cap2 = ne_i < ch->dm_stage_cap ? ne_i : ch->dm_stage_cap;
                    lo = (size_t)cap2 < both ? cap2 : (int)both;
                }
                hi = lo;
            }
            while (lo < hi) {
                int mid = (lo + hi + 1) / 2;
                if (q38fx_fifo_fits(mid, pos, S, gu_sz, dn_sz)) lo = mid;
                else hi = mid - 1;
            }
            const int h = lo;
            if (!typed || h != ne_i) complete = 0;
            full_bytes += (size_t)h * (gu_sz + dn_sz);
            q38fx_stage_order_elig(ch, i, E, elig, ne_i, h);
            size_t *ivg = ch->dm_iv_gu + 4 * (size_t)i, *ivd = ch->dm_iv_d + 4 * (size_t)i, *iv = ch->dm_iv + 4 * (size_t)i;
            if (!h) {
                ch->dm_frn_gu[i] = ch->dm_frn_d[i] = ch->dm_frn[i] = 0;
                ch->dm_staged_ord[i] = -1;
                ivg[0] = ivg[1] = ivg[2] = ivg[3] = 0; ivd[0] = ivd[1] = ivd[2] = ivd[3] = 0; iv[0] = iv[1] = iv[2] = iv[3] = 0;
                continue;
            }
            size_t a0 = pos, lim = S;
            int wrapped = 0;
            if (pos + gu_sz > lim) { a0 = pos = 0; }
            size_t gu_a0 = pos, gu_end1 = 0; int gu_wrap = 0;
            for (int r = 0; r < h; r++) {
                const int e = elig[r];
                const size_t j = (size_t)i * E + e;
                if (pos + gu_sz > lim) { wrapped = 1; gu_wrap = 1; gu_end1 = pos; pos = 0; lim = a0; }
                const int ps = ch->pool_of[j];
                const char *src = q38fx_pool_hptr(ch, ps);
                const size_t dst = pos;
                pos += gu_sz;
                CcExpert *x = &ch->dm_hostb[j];
                memset(x, 0, sizeof *x);
                x->g = base + dst; x->u = base + dst + Q38FX_PAD(gb);
                CcFetch *pr = kg > ch->dm_fro_gu[i] ? &ch->dm_fr_gu[kg - 1] : NULL;
                if (pr && src - (const char *)pr->src == (ptrdiff_t)(dst - pr->dst) && dst == pr->dst + pr->bytes) pr->bytes += gu_sz;
                else ch->dm_fr_gu[kg++] = (CcFetch){src, dst, gu_sz};
            }
            ivg[0] = gu_a0; ivg[1] = gu_wrap ? gu_end1 : pos; ivg[2] = 0; ivg[3] = gu_wrap ? pos : 0;
            /* In the two-pass layout down owns the entire buffer once
             * gate/up retires. It can cover additional experts whose
             * gate/up pointers still address the mapped pool. */
            int hd = h;
            if (phased && h < ne_i && dn_sz) {
                hd = D / dn_sz < (size_t)ne_i ? (int)(D / dn_sz) : ne_i;
                if (hd > h) q38fx_stage_order_elig(ch, i, E, elig + h, ne_i - h, hd - h);
            }
            /* A phased group can start down transfers while gate/up is
             * running. Put as many whole projections as fit in the idle
             * key window, leaving its decode tags and any live prefix
             * alone. The remainder uses the normal stage after gate/up. */
            const int early = extra ? q38fx_down_ahead(ch, c, i, ne_i, dn_sz) : 0;
            if (early) {
                ch->lm_down_ahead[i] = early;
                hd = D / dn_sz < (size_t)(ne_i - early) ? early + (int)(D / dn_sz) : ne_i;
            }
            if (extra && h < ne_i) q38fx_phase_pairs(ch, c, i, E, elig, ne_i, h, hd, gu_sz);
            if (D) { pos = 0; lim = D; }
            if (pos + dn_sz > lim) { wrapped = 1; pos = 0; lim = a0; }
            size_t d_a0 = pos, d_end1 = 0; int d_wrap = 0;
            for (int r = 0; r < hd; r++) {
                const int e = elig[r];
                const size_t j = (size_t)i * E + e;
                if (pos + dn_sz > lim) { wrapped = 1; d_wrap = 1; d_end1 = pos; pos = 0; lim = a0; }
                const int ps = ch->pool_of[j];
                const char *src = q38fx_pool_hptr(ch, ps) + 2 * Q38FX_PAD(gb);
                if (r < early) {
                    const size_t dst = (size_t)r * dn_sz;
                    ch->dm_hostb[j].d = (const char *)cc_dev_addr(ch->kv_window_k) + dst;
                    ch->dm_fr_d[kd++] = (CcFetch){src, dst, (size_t)db};
                    continue;
                }
                const size_t dst = pos;
                pos += dn_sz;
                ch->dm_hostb[j].d = d_base + dst;
                CcFetch *pr = kd > ch->dm_fro_d[i] + early ? &ch->dm_fr_d[kd - 1] : NULL;
                if (pr && src - (const char *)pr->src == (ptrdiff_t)(dst - pr->dst) && dst == pr->dst + pr->bytes) pr->bytes += (size_t)db;
                else ch->dm_fr_d[kd++] = (CcFetch){src, dst, (size_t)db};
            }
            ivd[0] = d_a0; ivd[1] = d_wrap ? d_end1 : pos; ivd[2] = 0; ivd[3] = d_wrap ? pos : 0;
            iv[0] = a0; iv[1] = wrapped ? S : pos; iv[2] = 0; iv[3] = wrapped ? pos : 0;
            ch->dm_frn_gu[i] = kg - ch->dm_fro_gu[i];
            ch->dm_frn_d[i] = kd - ch->dm_fro_d[i];
            ch->dm_frn[i] = ch->dm_frn_gu[i] + ch->dm_frn_d[i];
            ch->dm_staged_ord[i] = sord++;
        }
        free(elig);
        ch->dm_fifo_built = 1;
        if (complete && !phased) ch->dm_fifo_bytes = full_bytes;
        return cc_begin() && cc_write(ch->dm_tabb, 0, ch->dm_hostb, ne * sizeof(CcExpert)) && cc_submit(1);
    }
    ch->dm_fifo_built = 0;
    int k = 0;
    /* a ring: each layer's places after the last staged layer's, on from the start where the next
     * would pass the end, never over its own first place; so the next layer's copy has the part of
     * the staging this layer leaves to start in before this layer's experts are read
     * (q38fx_stage_part). COLI_CUDA_CHAIN_STAGE_RING=0: every layer from the staging's start */
    const size_t S = ch->dm_stage_size;
    size_t pos = 0;
    int *elig_r = (int *)malloc((size_t)E * sizeof(int));
    if (!elig_r) return 0;
    for (int i = 0; i < L; i++) {
        int h = 0; int64_t gb = 0, db = 0;
        ch->dm_fro[i] = k;
        int typed = q38fx_pool_types(m, i, &gb, &db) && !ch->dm_part[i] && !ms_hyb;   /* a layer that can miss: the host's in a chunk */
        const size_t st = q38fx_lstride(ch, i); const int cap = q38fx_stage_cap(ch, i);   /* places at the layer's size */
        if (!q38fx_ring_on()) pos = 0;
        int ne_i = 0;
        for (int e = 0; e < E; e++) {
            size_t j = (size_t)i * E + e;
            ch->dm_hostb[j] = ch->dm_host[j];
            if (typed && ch->dm_res[j] >= 2) elig_r[ne_i++] = e;
        }
        int hmax = (typed && st > 0) ? (int)(S / st) : 0;
        if (hmax > cap) hmax = cap;
        if (hmax > ne_i) hmax = ne_i;
        q38fx_stage_order_elig(ch, i, E, elig_r, ne_i, hmax);
        size_t a0 = pos, end1 = 0, lim = S; int wrapped = 0;
        for (int r = 0; r < hmax; r++) {
            int e = elig_r[r];
            size_t j = (size_t)i * E + e;
            CcExpert *x = &ch->dm_hostb[j];
            if (pos + st > lim) {   /* past the end */
                if (!h) a0 = pos = 0;                                                 /* the layer from the staging's start */
                else if (!wrapped) { wrapped = 1; end1 = pos; pos = 0; lim = a0; }    /* on from the start, up to its first place */
                if (pos + st > lim) continue;                                         /* no room: the rest are read where they are */
            }
            int ps = ch->pool_of[j];
            const char *src = q38fx_pool_hptr(ch, ps);
            size_t dst = pos, span = 2 * Q38FX_PAD(gb) + (size_t)db;
            pos += st;
            const char *g = base + dst;
            memset(x, 0, sizeof *x);
            x->g = g; x->u = g + Q38FX_PAD(gb); x->d = g + 2 * Q38FX_PAD(gb);
            CcFetch *pr = k > ch->dm_fro[i] ? &ch->dm_fr[k - 1] : NULL;
            if (pr && src - (const char *)pr->src == (ptrdiff_t)(dst - pr->dst)) pr->bytes = dst + span - pr->dst;   /* the run goes on */
            else ch->dm_fr[k++] = (CcFetch){src, dst, span};
            h++;
        }
        ch->dm_frn[i] = k - ch->dm_fro[i];
        size_t *iv = ch->dm_iv + 4 * (size_t)i;
        if (!h) { iv[0] = iv[1] = iv[2] = iv[3] = 0; continue; }
        iv[0] = a0; iv[1] = wrapped ? end1 : pos; iv[2] = 0; iv[3] = wrapped ? pos : 0;
    }
    free(elig_r);
    return cc_begin() && cc_write(ch->dm_tabb, 0, ch->dm_hostb, ne * sizeof(CcExpert)) && cc_submit(1);
}
/* Submit one part of the next layer's gate/up or down copies. Phase 0
 * overlaps neither live region, phase 1 only gate/up, phase 2 down. An
 * empty phase must leave ev_fetched[bank] at the last real copy. */
static int q38fx_stage_fifo_emit(Q38FlashChain *ch, int nxt, int cur, int phase, int wait_bank, int is_d, int bank) {
    const CcFetch *src = is_d ? (ch->dm_fr_d + ch->dm_fro_d[nxt]) : (ch->dm_fr_gu + ch->dm_fro_gu[nxt]);
    const int fn = is_d ? ch->dm_frn_d[nxt] : ch->dm_frn_gu[nxt];
    if (fn <= 0) return 1;
    const size_t *ivg = ch->dm_iv_gu + 4 * (size_t)cur, *ivd = ch->dm_iv_d + 4 * (size_t)cur;
    CcFetch *out = (CcFetch *)malloc((size_t)9 * (size_t)fn * sizeof *out);
    if (!out) return 0;
    int n = 0;
    for (int k = 0; k < fn; k++) {
        const CcFetch f = src[k];
        const size_t a = f.dst, b = f.dst + f.bytes;
        size_t cut[10]; int nc = 0;
        cut[nc++] = a;
        for (int q = 0; q < 4; q++) {
            if (ivg[q] > a && ivg[q] < b) cut[nc++] = ivg[q];
            if (ivd[q] > a && ivd[q] < b) cut[nc++] = ivd[q];
        }
        cut[nc++] = b;
        for (int x = 1; x < nc; x++)
            for (int y = x; y > 0 && cut[y - 1] > cut[y]; y--) { size_t t = cut[y]; cut[y] = cut[y - 1]; cut[y - 1] = t; }
        for (int q = 0; q + 1 < nc; q++) {
            const size_t x = cut[q], y = cut[q + 1];
            if (y <= x) continue;
            const int in_d = (x >= ivd[0] && x < ivd[1]) || (x >= ivd[2] && x < ivd[3]);
            const int in_g = (x >= ivg[0] && x < ivg[1]) || (x >= ivg[2] && x < ivg[3]);
            const int ph = ch->dm_stage_down ? (is_d ? (in_d ? 2 : 0) : (in_g ? 1 : 0)) :
                           (in_d ? 2 : (in_g ? 1 : 0));
            if (ph != phase) continue;
            out[n++] = (CcFetch){(const char *)f.src + (x - a), x, y - x};
        }
    }
    if (phase == 0 && !is_d) {
        ch->dm_staged++;
        for (int k = 0; k < ch->dm_frn_gu[nxt]; k++) ch->dm_stage_bytes += (double)ch->dm_fr_gu[ch->dm_fro_gu[nxt] + k].bytes;
        for (int k = 0; k < ch->dm_frn_d[nxt]; k++) ch->dm_stage_bytes += (double)ch->dm_fr_d[ch->dm_fro_d[nxt] + k].bytes;
        if (n) ch->dm_early++;
    }
    if (phase == 0 || phase == 1) for (int k = 0; k < n; k++) ch->dm_early_bytes += out[k].bytes;
    CcBuf *dst = is_d && ch->dm_stage_down ? ch->dm_stage_down : ch->dm_stage;
    const int ok = n > 0 ? cc_fetch_stage(dst, out, n, wait_bank, bank) : 1;
    free(out);
    return ok;
}
/* the copy of the first layer from i on that stages its experts (none: nothing to copy) */
static int q38fx_stage_from_ex(Q38FlashChain *ch, Model *m, int i, int wait_bank) {
    for (; i < m->c.layers; i++) {
        if (ch->dm_frn[i] <= 0) continue;
        ch->dm_staged++;
        if (ch->dm_fifo_built && cc_fetch_stage_ready()) {
            const int p = ch->dm_staged_ord[i] & 1, gu_b = 2 * p, d_b = 2 * p + 1;
            for (int k = 0; k < ch->dm_frn_gu[i]; k++) ch->dm_stage_bytes += (double)ch->dm_fr_gu[ch->dm_fro_gu[i] + k].bytes;
            for (int k = 0; k < ch->dm_frn_d[i]; k++) ch->dm_stage_bytes += (double)ch->dm_fr_d[ch->dm_fro_d[i] + k].bytes;
            if (!cc_fetch_stage(ch->dm_stage, ch->dm_fr_gu + ch->dm_fro_gu[i], ch->dm_frn_gu[i], wait_bank, gu_b)) return 0;
            return ch->lm_phase_rows || cc_fetch_stage(ch->dm_stage_down ? ch->dm_stage_down : ch->dm_stage,
                                                       ch->dm_fr_d + ch->dm_fro_d[i], ch->dm_frn_d[i], wait_bank, d_b);
        }
        for (int k = 0; k < ch->dm_frn[i]; k++) ch->dm_stage_bytes += (double)ch->dm_fr[ch->dm_fro[i] + k].bytes;
        return cc_fetch(ch->dm_stage, ch->dm_fr + ch->dm_fro[i], ch->dm_frn[i]);
    }
    return 1;
}
static int q38fx_stage_from(Q38FlashChain *ch, Model *m, int i) { return q38fx_stage_from_ex(ch, m, i, -1); }
/* Transfer time depends on bytes. At 12.35 GB/s a 56 MiB bank takes
 * about 4.8 ms and a 160 MiB bank about 13.6 ms. These cover the
 * previous down pass and the next layer's first pass on the target.
 * Each layer uses its own stride. A user-specified count still wins. */
typedef struct { int experts, mib; } Q38FetchLimit;
static double q38fx_verify_bus(const Q38FlashChain *ch, double fallback) {
    if (q38fx_fast_link(ch)) return ch->prefetch_gbs;
    return ch->pc_bus_gbs > 1. && ch->pc_bus_gbs < 28. ? ch->pc_bus_gbs : fallback;
}
/* A group shares a layer's weights across both chunks. When the complete
 * FIFO fits, the two copy windows can cover the layer without waiting for
 * the router. Cost the actual packed weights, including mixed formats. */
static int q38fx_group_fifo(const Q38FlashChain *ch, int rows, int n) {
    if (rows != 2048 || n <= rows || n > 2 * rows || !q38fx_fast_link(ch) ||
        !ch->dm_fifo_built || !ch->dm_fifo_bytes || !ch->placement.prior ||
        ch->pool_n != Q38_KEYS || ch->ar_n <= 0 || ch->ar_n >= Q38_KEYS) return 0;
    const char *route = getenv("COLI_CUDA_CHAIN_ROUTEGATE");
    const char *tail = getenv("COLI_CUDA_CHAIN_LM_TAIL");
    if ((route && *route) || (tail && *tail) || q38fx_routegate_r_env() > 0) return 0;
    const double bytes = 2. * q38fx_ahead_us(n) * ch->prefetch_gbs * 1000. * Q38_LAYERS;
    return (double)ch->dm_fifo_bytes <= bytes;
}
static Q38FetchLimit q38fx_prefetch_limit(const Q38FlashChain *ch, int single_rows, int requested) {
    if (requested > 0) return (Q38FetchLimit){requested, 0};
    if ((!ch->placement.prior && !(single_rows && q38fx_split_ahead(ch))) ||
        ch->ar_n <= 0 || ch->ar_n >= Q38_KEYS)
        return (Q38FetchLimit){single_rows ? 24 : 0, 0};
    /* On a fast link, fit the ahead copy into the independent work
     * around each layer. The available time grows with the row count.
     * Two banks share the existing stage with the router's live misses. */
    if (q38fx_fast_link(ch)) {
        const double us = single_rows > 0 ? q38fx_single_ahead_us(ch, single_rows) : 9400.;
        const double mib = us * ch->prefetch_gbs * 1000. / (1u << 20);
        return (Q38FetchLimit){0, mib < 20. ? 20 : mib >= 224. ? 224 : (int)(mib + .5)};
    }
    if (ch->placement.turn_weight > 0.f) {
        /* Grow by roughly 1 MiB per 18 new rows. Small turns have less
         * independent compute to cover an overestimate. */
        if (single_rows <= 0) return (Q38FetchLimit){0, 128};
        const int mib = single_rows > 2600 ? 145 : (single_rows + 12) / 18;
        return (Q38FetchLimit){0, mib < 20 ? 20 : mib};
    }
    if (single_rows > 0) {
        const int chunks = 1 + (single_rows - 1) / 512;
        return (Q38FetchLimit){0, 28 * (chunks < 3 ? chunks : 3)};
    }
    return (Q38FetchLimit){0, 160};
}
/* RouteGate alternates two banks for the most frequent experts. Their
 * entries point into the bank the copy engine fills. The other entries
 * keep host=1 so moe_sort_scan_k copies only the ones actually selected
 * into the remaining space (dm_stage_rg). */
static void q38fx_rg_entries(Q38FlashChain *ch, int i, int E, const int *elig, int r, const char *base,
                             size_t bank_bytes, size_t lst, int64_t gb, int64_t db, int bank) {
    CcFetch *list = ch->dm_rg_fr + ch->dm_rg_fro[i];
    int count = 0;
    const size_t span = 2 * Q38FX_PAD(gb) + (size_t)db;
    for (int t = 0; t < r; t++) {
        const size_t j = (size_t)i * E + elig[t];
        const char *src = q38fx_pool_hptr(ch, ch->pool_of[j]);
        const size_t dst = bank * bank_bytes + (size_t)t * lst;
        CcExpert *x = &ch->dm_host_rg[j];
        memset(x, 0, sizeof *x);
        x->g = base + dst; x->u = base + dst + Q38FX_PAD(gb); x->d = base + dst + 2 * Q38FX_PAD(gb);
        CcFetch *prev = count ? list + count - 1 : NULL;
        if (prev && (uintptr_t)src - (uintptr_t)prev->src == dst - prev->dst)
            prev->bytes = dst + span - prev->dst;
        else list[count++] = (CcFetch){src, dst, span};
    }
    ch->dm_rg_frn[i] = count;
}

static int q38fx_rg_table_build(Q38FlashChain *ch, Model *m, int small, Q38FetchLimit limit) {
    const int r_env = limit.experts;
    Cfg *c = &m->c; int L = c->layers, E = c->experts;
    size_t ne = (size_t)L * E;
    ch->dm_rg_built = 0; ch->dm_rg_nlayers = 0;
    if (!ch->dm_stage || !cc_slice_ready() || !cc_dev_addr_ready()) return 0;
    const char *base = (const char *)cc_dev_addr(ch->dm_stage);
    const size_t S_tot = ch->dm_stage_size & ~(size_t)255u;
    if (!base || S_tot < (32ULL << 20)) return 0;
    size_t bank_bytes = (S_tot / 4) & ~(size_t)255u;
    if (bank_bytes > (224ULL << 20)) bank_bytes = (224ULL << 20);
    /* When an explicit prefetch limit reduces the lookahead, make the
     * released bytes available to experts selected by the router. */
    if (limit.mib > 0) {
        const size_t need = (size_t)limit.mib << 20;
        if (bank_bytes > need) bank_bytes = need;
    } else if (r_env > 0) {
        size_t stride = 0;
        for (int i = 0; i < L; i++) if (q38fx_lstride(ch, i) > stride) stride = q38fx_lstride(ch, i);
        const size_t need = (size_t)(r_env < E ? r_env : E) * stride;
        if (bank_bytes > need) bank_bytes = need;
    }
    const size_t S_ce = 2 * bank_bytes;
    if (bank_bytes < (8ULL << 20) || S_tot <= S_ce + CC_MOE_STAGE_MAP + (4ULL << 20)) return 0;
    const size_t delta_bytes = S_tot - S_ce;
    if (!ch->dm_host_rg) {
        ch->dm_host_rg = (CcExpert *)malloc(ne * sizeof(CcExpert));
        ch->dm_rg_fr = (CcFetch *)malloc(ne * sizeof(CcFetch));
        ch->dm_rg_fro = (int *)calloc((size_t)L, sizeof(int));
        ch->dm_rg_frn = (int *)calloc((size_t)L, sizeof(int));
        ch->dm_rg_ord = (int *)calloc((size_t)L, sizeof(int));
        if (!ch->dm_host_rg || !ch->dm_rg_fr || !ch->dm_rg_fro || !ch->dm_rg_frn || !ch->dm_rg_ord) return 0;
    }
    if (!cc_reserve(&ch->dm_tab_rg, ne * sizeof(CcExpert), CC_DEV)) return 0;
    cc_free(ch->dm_stage_rg); ch->dm_stage_rg = NULL;
    ch->dm_stage_rg = cc_slice(ch->dm_stage, S_ce, delta_bytes);
    if (!ch->dm_stage_rg) return 0;
    int ms_hyb = 0;
    if (q38fx_ms_on()) { int nh = 0; for (int i = 0; i < L; i++) nh += ch->dm_part[i] != 0; ms_hyb = 2 * nh > L; }
    int *elig = (int *)malloc((size_t)E * sizeof(int));
    if (!elig) return 0;
    int sord = 0;
    for (int i = 0; i < L; i++) {
        int64_t gb = 0, db = 0;
        /* Stable per-layer storage also permits replacing one list after
         * earlier fetches have been submitted. No change in total capacity. */
        ch->dm_rg_fro[i] = i * E; ch->dm_rg_frn[i] = 0; ch->dm_rg_ord[i] = -1;
        const int typed = q38fx_pool_types(m, i, &gb, &db) && !ch->dm_part[i] && !ms_hyb;
        const size_t lst = q38fx_lstride(ch, i);
        int ne_i = 0;
        for (int e = 0; e < E; e++) {
            const size_t j = (size_t)i * E + e;
            ch->dm_host_rg[j] = ch->dm_host[j];
            if (typed && ch->dm_res[j] >= 2) elig[ne_i++] = e;
        }
        const int r_bank = (typed && lst > 0) ? (int)(bank_bytes / lst) : 0;
        int nsl_rg = (typed && lst > 0 && delta_bytes > CC_MOE_STAGE_MAP) ? (int)((delta_bytes - CC_MOE_STAGE_MAP) / lst) : 0;
        if (nsl_rg > 512) nsl_rg = 512;
        int r = limit.mib ? r_bank : r_env;
        if (!limit.mib && r <= 0 && typed && lst > 0) {
            const int r_need = ne_i > nsl_rg ? ne_i - nsl_rg : 0;
            int r_target = (int)((180ULL << 20) / lst);
            if (r_target < r_need) r_target = r_need;
            r = r_target;
        }
        if (r > r_bank) r = r_bank;
        if (r > ne_i) r = ne_i;
        if (r <= 0) continue;
        q38fx_stage_order_elig(ch, i, E, elig, ne_i, r);
        q38fx_rg_entries(ch, i, E, elig, r, base, bank_bytes, lst, gb, db, sord & 1);
        ch->dm_rg_ord[i] = sord++;
    }
    free(elig);
    if (!cc_begin() || !cc_write(ch->dm_tab_rg, 0, ch->dm_host_rg, ne * sizeof(CcExpert)) || !cc_submit(1)) return 0;
    ch->dm_rg_ce_bytes = S_ce; ch->dm_rg_bank_bytes = bank_bytes; ch->dm_rg_built_sz = ch->dm_stage_size;
    ch->dm_rg_built_mb = limit.mib;
    ch->dm_rg_built_r = small ? -1 : r_env; ch->dm_rg_nlayers = sord; ch->dm_rg_built = 1;
    return 1;
}
static int q38fx_rg_stage_from(Q38FlashChain *ch, Model *m, int i) {
    for (; i < m->c.layers; i++) {
        if (ch->dm_rg_frn[i] <= 0) continue;
        const int b = ch->dm_rg_ord[i] & 1;
        ch->dm_staged++;
        for (int k = 0; k < ch->dm_rg_frn[i]; k++) ch->dm_stage_bytes += (double)ch->dm_rg_fr[ch->dm_rg_fro[i] + k].bytes;
        return cc_fetch_stage(ch->dm_stage, ch->dm_rg_fr + ch->dm_rg_fro[i], ch->dm_rg_frn[i], b, b);
    }
    return 1;
}
/* The first layer from i on that stages its experts, a part of its copy: part 1 the bytes clear of
 * layer prev's places, which may start while prev's experts are read (the copy waits for the reads
 * of the layer before prev, which are done), part 2 the rest, once cc_fetch_done marked prev's read;
 * part 0 all of it after that (q38fx_stage_from). Layer prev is the last staged layer before it. */
static int q38fx_stage_part(Q38FlashChain *ch, Model *m, int i, int prev, int part) {
    for (; i < m->c.layers && ch->dm_frn[i] <= 0; i++) {}
    if (i >= m->c.layers) return 1;
    if (!part || prev < 0 || prev >= i || ch->dm_frn[prev] <= 0) return part == 1 ? 1 : q38fx_stage_from(ch, m, i);
    const size_t *iv = ch->dm_iv + 4 * (size_t)prev;
    CcFetch *out = malloc((size_t)5 * ch->dm_frn[i] * sizeof *out);
    if (!out) return 0;
    int n = 0;
    for (int k = 0; k < ch->dm_frn[i]; k++) {
        const CcFetch f = ch->dm_fr[ch->dm_fro[i] + k];
        const size_t a = f.dst, b = f.dst + f.bytes;
        size_t cut[6]; int nc = 0;
        cut[nc++] = a;
        for (int q = 0; q < 4; q++) if (iv[q] > a && iv[q] < b) cut[nc++] = iv[q];
        cut[nc++] = b;
        for (int x = 1; x < nc; x++) for (int y = x; y > 0 && cut[y - 1] > cut[y]; y--) { size_t t = cut[y]; cut[y] = cut[y - 1]; cut[y - 1] = t; }
        for (int q = 0; q + 1 < nc; q++) {
            const size_t x = cut[q], y = cut[q + 1];
            if (y <= x) continue;
            const int in = (x >= iv[0] && x < iv[1]) || (x >= iv[2] && x < iv[3]);
            if ((part == 2) != in) continue;
            out[n++] = (CcFetch){(const char *)f.src + (x - a), x, y - x};
        }
    }
    if (part == 1) {
        ch->dm_staged++;
        for (int k = 0; k < ch->dm_frn[i]; k++) ch->dm_stage_bytes += (double)ch->dm_fr[ch->dm_fro[i] + k].bytes;
        for (int k = 0; k < n; k++) ch->dm_early_bytes += out[k].bytes;
        if (n) ch->dm_early++;
    }
    const int ok = cc_fetch(ch->dm_stage, out, n);
    free(out);
    return ok;
}
static void q38fx_dm_end(Q38FlashChain *ch) { if (ch->dm_held) { qt_chain_hold(0); ch->dm_held = 0; } }
/* layer i's router, routing, shared expert and the device's experts; *v: the host's word
 * a hybrid layer waits for (0: none) */
/* a step's table: a prompt chunk's stages its layers' pooled experts */
/* a prompt of S rows (one chunk, the pool on the CPU's side): its pooled slots on the CPU where the
 * CPU's estimate (the rows' slots by the pool's share of the routes, the books' once there are
 * enough, at the measured time a slot, the prompts' own once there are some) is at most
 * Q38FX_PC_BUS times the copy of every layer's pooled experts at the measured rate */
static int q38fx_lanes_on(void);
static int q38fx_lanes_min(void);
static int q38fx_lane_stage_cap(void);
static int q38fx_lane_fits(Q38FlashChain *ch, Model *m, int n);
static int q38fx_pc_take(Q38FlashChain *ch, Model *m, int S) {
    if (S <= Q38FX_DM_ROWS || S > q38fx_pc_rows() || !ch->pool_cpu || !ch->pool_of) return 0;
    if (q38fx_rows_stage_on() && ch->dm_stage && cc_moe_stage_ready()) return 0;
    if (!ch->dm_stage || ch->pc_bus_gbs <= 0 || ch->pc_slot_us <= 0) return 1;   /* nothing stages: the GEMMs would read them in place */
    /* one chunk in two lanes (q38fx_chunk_lanes): the experts a lane routes twice or more go over
     * the bus and the CPU's slots run beside the card's work, where the chunk's copy of every
     * pooled expert costs its whole time (a 452-token prompt the history's estimate staged:
     * 218 tok/s on an RTX PRO 4000) */
    int hyb = 0;   /* the lanes run where no layer is hybrid (q38fx_forward): a hybrid one left the chunk one lane with every pooled slot on the CPU */
    for (int i = 0; ch->dm_part && i < m->c.layers; i++) hyb |= ch->dm_part[i];
    if (!hyb && q38fx_lanes_on() && q38fx_lane_stage_cap() > 0 && S >= q38fx_lanes_min() && S <= q38fx_rows_env() && q38fx_lane_fits(ch, m, S)) return 1;
    const Cfg *c = &m->c;
    const double frac = ch->routes >= 100000 ? (double)ch->pool_reads / (double)ch->routes : ch->pc_frac0;
    const double us = ch->pg_pairs >= 2000 ? ch->pg_ms * 1e3 / (double)ch->pg_pairs : ch->pc_slot_us;
    const double cpu_ms = (double)S * c->topk * c->layers * frac * us / 1e3, bus_ms = ch->pc_stage_bytes / ch->pc_bus_gbs / 1e6;
    return cpu_ms <= Q38FX_PC_BUS * bus_ms;
}
/* a step of n rows has the CPU compute its pooled slots: a decode step's, a short prompt's chunk's */
static int q38fx_pc_step(Q38FlashChain *ch, int n) {
    return (n <= Q38FX_DM_ROWS ? (!ch->pd_now && ch->pd_mode != 2) : ch->pc_prompt) && ch->pool_cpu && ch->dm_tabd;
}
/* a hybrid layer of this step whose routes give the host no slot goes on without its word: a decode
 * step's (a verify's) on the decode table, where both sides know the host's slots from the same
 * residency (dm_res, the table's entries without g) */
static int q38fx_dm_skips(Q38FlashChain *ch, int n, int lay_S) { return ch->dm_skip_on && n <= Q38FX_DM_ROWS && !lay_S && q38fx_pc_step(ch, n); }
static CcBuf *q38fx_dm_tab(Q38FlashChain *ch, int n) {
    if (q38fx_pc_step(ch, n)) return ch->dm_tabd;   /* the pool's experts on the CPU */
    if (ch->rows_stg_now && n > Q38FX_DM_ROWS) return ch->dm_tab;
    return n > Q38FX_DM_ROWS && ch->dm_stage && ch->dm_tabb ? ch->dm_tabb : ch->dm_tab;
}
/* layer i has slots the host computes in a step of n rows */
static int q38fx_dm_hosted(Q38FlashChain *ch, int i, int n) { return q38fx_pc_step(ch, n) ? ch->dm_partd[i] : ch->dm_part[i]; }
struct Q38FXSrv;
static void q38fx_srv_post(struct Q38FXSrv *sv, int layer, int n, unsigned v, int tg, int td, const int *ids, const float *w,
                           const uint8_t *res, int skip);
static int q38fx_hs_post(Q38FlashChain *ch, Model *m, int i, int n, unsigned v);
/* COLI_CUDA_SKIP_DEAD_WD (default on): a decode layer no host slot serves never reads the routes' weights
 * on the host (the books read dm_idsd), so their copy into dm_wd is skipped; 0: copy them, as before.
 * Read at each call (not cached): the in-RAM reset's A/B changes it with setenv. */
static int q38fx_skip_dead_wd_on(void) {
    const char *e = getenv("COLI_CUDA_SKIP_DEAD_WD");
    return !(e && *e == '0');
}
/* a step's layer i up to its routes: the router, the routes (and their copy down), the host's
 * word where the host has slots (*v), the shared expert. posted (a decode step's, q38fx_dm_layer):
 * the host's share handed over right after the signal, before any later call of this recording,
 * to the pool's server (*posted 1) or to the host-share thread (hs, *posted 2); 0: the caller
 * serves *v */
static int q38fx_dm_route(Q38FlashChain *ch, Model *m, Layer *l, int i, int n, unsigned *v, struct Q38FXSrv *sv, int hs, int *posted) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, io = i * ch->rows * K;
    CcRoute rp = {n, E, K, 0, 0, E, 0, 0, io, K, io, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
    const int hosted = q38fx_dm_hosted(ch, i, n);
    int ok = cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n);
    if (ok && n <= Q38FX_DM_ROWS && !hosted && q38fx_dfuse_moe_on() && cc_s1_ready() && E == 512 && K <= 32) {
        const int skip_wd = q38fx_skip_dead_wd_on();
        ok = cc_route2(ch->lg, ch->dm_ids, ch->dm_w, ch->dm_idsd, (size_t)io, skip_wd ? NULL : ch->dm_wd, (size_t)io, &rp);
    } else if (ok) {
        ok = cc_route(ch->lg, NULL, ch->dm_ids, ch->dm_w, &rp) &&
             cc_copy(ch->dm_idsd, io, ch->dm_ids, io, (size_t)n * K) && cc_copy(ch->dm_wd, io, ch->dm_w, io, (size_t)n * K);
    }
    *v = 0;
    if (posted) *posted = 0;
    if (ok && hosted) {
        if (q38fx_la_on() && ch->la_idsd && n <= Q38FX_DM_ROWS && i + 1 < c->layers) {   /* the next layer's routes, read with the word */
            CcRoute lp = {n, E, K, 0, 0, E, 0, 0, 0, K, 0, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
            ok = cc_matmul(q38fx_t(ch, &m->L[i + 1].router), ch->mixed, 0, ch->la_lg, 0, n) && cc_route(ch->la_lg, NULL, ch->la_ids, ch->la_w, &lp) &&
                 cc_copy(ch->la_idsd, (size_t)(i + 1) * ch->rows * K, ch->la_ids, 0, (size_t)n * K);
        }
        *v = ++ch->dm_seq; ok = ok && cc_copy(ch->mixd, 0, ch->mixed, 0, (size_t)n * H) && cc_signal(ch->dm_dfl, 0, *v);
        int fg, fd;
        if (ok && posted && sv && qt_chain_layer_format(i, &fg, &fd) && fg >= 100 && fd >= 100) {   /* the server's from here */
            q38fx_srv_post(sv, i, n, *v, fg - 100, fd - 100, (const int *)cc_ptr(ch->dm_idsd) + io, (const float *)cc_ptr(ch->dm_wd) + io,
                           ch->dm_res + (size_t)i * E, q38fx_dm_skips(ch, n, 0));
            *posted = 1;
        } else if (ok && posted && hs && q38fx_hs_post(ch, m, i, n, *v)) *posted = 2;
    }
    return ok && q38fx_shared(ch, m, l, i, n);
}
/* the device's slots of layer i's n rows (their routes in) into dm_hid */

/* Admission of prompt weights while they are still in staging.
 *
 * The current layer is no longer read when we reuse its slots. No replacement
 * crosses a layer or a slot class. Keep the CPU view unchanged for the prompt
 * hit counters, then publish the new owners together before the next forward.
 * A cancelled layer-major prompt can put the old bytes back from the full
 * pool. Failure to copy or validate makes the chain decline the frame. */
#ifndef COLI_Q38_PLACE_H
#define COLI_Q38_PLACE_H

enum Q38StageSource { Q38_ROWS, Q38_ROWS_AHEAD, Q38_GROUP_AHEAD, Q38_FIFO_GU, Q38_FIFO_TAGGED, Q38_FIFO_DOWN };

/* When a prompt competes for the same slots as the next response, keep
 * the most recent routing history. This does not change expert selection. */
static int q38fx_suffix_scores(const Q38FlashChain *ch, int n) {
    if (ch->placement.turn_weight || n < 2048) return 0;
    return ch->ar_n * 4 < Q38_KEYS ||
           (q38fx_fast_link(ch) && ch->ar_n * 5 < 2 * Q38_KEYS);
}

/* An unrelated request can reuse the two staging banks even when
 * the previous working set is too warm to replace. This path grants
 * no right to change slot owners. A prefix hit keeps the turn policy. */
static int q38fx_warm_fetch(const Q38FlashChain *ch, int past, int rows) {
    return !past && rows >= 32 && rows <= 2048 && ch->slru.had_prior_turn &&
           !ch->placement.fresh_turn && !ch->placement.turn_weight &&
           q38fx_fast_link(ch) && cc_win_ready() && q38fx_stage_hot_first_on() &&
           q38_cuda_option("COLI_CUDA_Q38_WARM_FETCH", ch->q38_auto) &&
           q38_cuda_option("COLI_CUDA_Q38_ROUTER_PREFETCH", ch->q38_auto);
}

static void q38fx_place_begin(Q38FlashChain *ch, Model *m, int n, int fetch_only) {
    Q38Placement *p = &ch->placement;
    p->active = p->applied = p->split = p->n = 0;
    p->fetch_only = fetch_only;
    p->layer = -1;
    p->predicted_layer = -1;
    p->margin = 0;
    p->use_suffix = 0;
    /* A split pool has no placement prior and some card weights cannot
     * be evicted. Only reserve a mirror of the next router's estimates.
     * Keep active clear so neither admission nor rollback can run. */
    if (!p->prior && fetch_only) {
        p->fetch_only = n >= 32 && n <= 2048 &&
                        cc_reserve(&p->info, CC_ROWS_HEADER + (size_t)n * 10 * sizeof(int), CC_DOWN);
        return;
    }
    if (!p->prior || n < 32 || n > (ch->wide_group ? Q38_GROUP_ROWS : 32768) || !ch->own || !ch->ar_view || !ch->ar_soff ||
        !ch->pool_of || ch->pool_n != Q38_KEYS || ch->promo_partial || ch->npend ||
        ch->promo_rate <= 0 || !q38fx_slru_on(ch) || ch->slru.decode ||
        (ch->slru.had_prior_turn && !p->turn_weight && !p->fresh_turn && !fetch_only) ||
        ch->slru.turn_pre_rows || ch->mtp_on || g_q38_mux_slots > 1 || !ch->dm_stage || !ch->chg_mark ||
        !q38fx_prefill_d2d_mode() || !g_q38_gguf || m->c.layers != Q38_LAYERS ||
        m->c.experts != Q38_EXPERTS || m->c.topk != 10 || m->c.hidden != 2560 || m->c.inter != 640) return;
    if (!p->work) p->work = (Q38Move *)calloc(Q38_KEYS / 2, sizeof *p->work);
    if (!p->work || !cc_reserve(&p->info, CC_ROWS_HEADER + (size_t)n * 10 * sizeof(int), CC_DOWN)) return;
    if (!fetch_only && q38fx_suffix_scores(ch, n)) {
        if (!p->rank) p->rank = (Q38Recency *)malloc(sizeof *p->rank);
        if (p->rank) {
            memset(p->rank->base, 0, sizeof p->rank->base);
            p->use_suffix = 1;
        }
    }
    p->active = 1;
}

/* Return offsets only for complete images whose lifetime extends until the
 * next fetch fence. Rows chosen for CPU down have no down bytes on the card. */
static int q38fx_place_src(const Q38FlashChain *ch, const CcExpert *x, const CcBuf *sel, const int *hdr,
                           int e, size_t gu, size_t span, int fifo, size_t *go, size_t *down) {
    const uintptr_t base = (uintptr_t)cc_dev_addr(ch->dm_stage);
    const size_t cap = ch->dm_stage_size;
    if (!base || span > cap || 2 * gu >= span) return 0;
    if (x && !x->host && x->g && x->u && x->d) {
        if ((uintptr_t)x->u - (uintptr_t)x->g != gu) return 0;
        *go = (uintptr_t)x->g - base;
        *down = (uintptr_t)x->d - base;
    } else {
        if (!sel || hdr[CC_ROWS_CPU + e]) return 0;
        const int pos = hdr[CC_ROWS_PLACE + e];
        if (pos < 0 || pos >= hdr[0] || hdr[1 + pos] != e) return 0;
        const size_t off = (uintptr_t)cc_dev_addr(sel) - base;
        const size_t rel = CC_ROWS_HEADER + (size_t)pos * span;
        if (off > cap || rel > cap - off || rel + span > cc_bytes(sel)) return 0;
        *go = off + rel;
        *down = *go + 2 * gu;
    }
    return !((*go | *down) & 3) && *go <= cap - 2 * gu && *down <= cap - (span - 2 * gu) &&
           (fifo || *down == *go + 2 * gu);
}

/* Keep one fetch to preserve the ping-pong order. The final routed MLP
 * only reads a short logit suffix. Fetch its other misses on demand.
 * A user-specified expert count takes precedence over this policy. */
static int q38fx_answer_fetch(const Q38FlashChain *ch, int i, int answer, int r) {
    return i == Q38_LAYERS - 1 && ch->last_only && answer > 0 && ch->dm_rg_built_mb > 0 && r > 1 ? 1 : r;
}

/* Single-chunk prefill can estimate the next layer's demand before the
 * current experts start. The last layer reads a short logit suffix and
 * keeps its existing transfer policy. */
static int q38fx_hint_enabled(const Q38Placement *p) {
    return p->active || (p->fetch_only && !p->prior);
}
static int q38fx_hint_ready(const Q38FlashChain *ch, int target, int rows) {
    return target > 0 && target < Q38_LAYERS - 1 && rows >= 32 && rows <= 2048 &&
           ch->rows_stg_now == 2 && q38fx_hint_enabled(&ch->placement) && ch->placement.info &&
           ch->dm_rg_nlayers == Q38_LAYERS && ch->dm_rg_ord[target] == target &&
           ch->dm_rg_frn[target] > 0 && q38fx_stage_hot_first_on() && cc_win_ready() &&
           cc_bytes(ch->placement.info) >= CC_ROWS_HEADER + (size_t)rows * 10 * sizeof(int) &&
           q38_cuda_option("COLI_CUDA_Q38_ROUTER_PREFETCH", ch->q38_auto && q38fx_fast_link(ch));
}

/* The next router sees the current mixed state only to order transfers.
 * The current router overwrites all three scratch outputs on this same
 * stream before the MoE reads them. The placement header is untouched. */
static int q38fx_hint_record(Q38FlashChain *ch, Model *m, int target, CcRoute route) {
    route.norm = 0;
    return cc_matmul(q38fx_t(ch, &m->L[target].router), ch->mixed, 0, ch->lg, 0, route.S) &&
           cc_route(ch->lg, NULL, ch->dm_ids, ch->dm_w, &route) &&
           cc_copy(ch->placement.info, CC_ROWS_HEADER / 4, ch->dm_ids, route.i_off, (size_t)route.S * route.K) &&
           cc_win_mark(3);
}

/* Rank the next copy without changing its byte budget. Without a hint,
 * the next layer is already in flight and we rank the one after it. */
static int q38fx_place_ahead(Q38FlashChain *ch, Model *m, int i, int tasks, const int *counts) {
    const Q38Placement *plan = &ch->placement;
    if ((unsigned)i >= Q38_LAYERS || !q38fx_hint_enabled(plan) || (!plan->prior && !counts) ||
        ch->dm_rg_nlayers != Q38_LAYERS ||
        ch->dm_rg_ord[i] != i || ch->dm_rg_frn[i] <= 0 || !q38fx_stage_hot_first_on()) return 1;
    const int E = Q38_EXPERTS, start = i * E;
    int64_t gb = 0, db = 0;
    const size_t stride = q38fx_lstride(ch, i);
    if (!stride || !q38fx_pool_types(m, i, &gb, &db) || ch->dm_rg_fro[i] != start) return 1;
    int elig[Q38_EXPERTS], n = 0, r = 0;
    uint32_t score[Q38_EXPERTS] = {0};
    uint32_t **hist = plan->prior ? NULL : rt_counts_all();
    for (int e = 0; e < E; e++) {
        const int j = start + e;
        if (ch->dm_res[j] == 1) continue;
        if (ch->dm_res[j] != 2 || !ch->dm_host[j].host || (unsigned)ch->pool_of[j] >= (unsigned)ch->pool_n) return 1;
        if (!ch->dm_host_rg[j].host) r++;
        elig[n++] = e;
        if (plan->prior) {
            const Q38Prior p = plan->prior[j];
            /* The signed log ratio lies in [-8, 8). Add a modest bonus
             * for frequent experts in the task distribution. */
            const float h = tasks ? p.margin + 8.f + .002f * p.count : p.reuse[0];
            const float hint = plan->turn_weight > 0.f ? 2.f * plan->previous->demand[j] + .35f * h : h;
            score[e] = (uint32_t)(hint * 65535.f);
        }
        if (counts) {
            /* At most 2048 * 10 votes. Break ties with the existing
             * profile and conversation history, then the expert ID. */
            const uint32_t prior = hist && hist[i] ? hist[i][e] : score[e] >> 5;
            score[e] = ((uint32_t)counts[e] << 16) | (prior < 65535u ? prior : 65535u);
        }
    }
    const char *base = (const char *)cc_dev_addr(ch->dm_stage);
    if (!base || !r || r >= n || (size_t)r * stride > ch->dm_rg_bank_bytes) return 1;
    r = q38fx_answer_fetch(ch, i, m->ans_snap_at, r);
    q38fx_sort_for_fetch(ch, i, E, elig, n, r, score);
    if (counts && ch->iq4_us) {
        /* elig[0..r) travels by the copy engine. Only predicted misses
         * outside that bank offer useful work for the CPU down worker. */
        int misses = 0;
        for (int j = r; j < n; ++j) misses += counts[elig[j]] > 0;
        ch->placement.predicted_layer = i;
        ch->placement.predicted_bytes = (size_t)misses * stride;
    }
    memcpy(ch->dm_host_rg + start, ch->dm_host + start, E * sizeof(CcExpert));
    q38fx_rg_entries(ch, i, E, elig, r, base, ch->dm_rg_bank_bytes, stride, gb, db, i & 1);
    ch->dm_rg_built = 0;
    return cc_write(ch->dm_tab_rg, start * sizeof(CcExpert) / 4, ch->dm_host_rg + start, E * sizeof(CcExpert));
}

static int q38fx_hint_fetch(Q38FlashChain *ch, Model *m, int target, int rows) {
    /* Only the estimate needs to be on the host. The current layer's
     * projections can keep running while the host orders the next copy. */
    if (!cc_win_wait(3)) return 0;
    const int *ids = (const int *)cc_ptr(ch->placement.info) + CC_ROWS_HEADER / 4;
    int counts[Q38_EXPERTS] = {0};
    for (int j = 0; j < rows * 10; j++) {
        if ((unsigned)ids[j] >= Q38_EXPERTS) return 1;  /* keep the original fetch list */
        counts[ids[j]]++;
    }
    ch->placement.predicted_rows = rows;
    return q38fx_place_ahead(ch, m, target, ch->placement.margin > 0.f, counts);
}

static int q38fx_place_layer(Q38FlashChain *ch, Model *m, int i, int n, enum Q38StageSource source) {
    Q38Placement *p = &ch->placement;
    if (!p->active) return 1;
    const int tagged = source == Q38_FIFO_TAGGED;
    const int fifo = tagged || source == Q38_FIFO_GU || source == Q38_FIFO_DOWN;
    const int rows = source == Q38_ROWS || source == Q38_ROWS_AHEAD;
    const int ahead = source == Q38_ROWS_AHEAD || source == Q38_GROUP_AHEAD;
    const int start = i * Q38_EXPERTS;
    int64_t gb = 0, db = 0;
    if (!q38fx_pool_types(m, i, &gb, &db) || gb <= 0 || db <= 0) return 1;
    const size_t gu = Q38FX_PAD(gb), span = q38fx_lstride(ch, i);
    if (gu != (size_t)gb || gu != q38fx_slot_u(ch, i) || 2 * gu != q38fx_slot_d(ch, i) ||
        span != 2 * gu + (size_t)db || (span & 3)) return 1;
    CcRegion areas[Q38_EXPERTS / 2];
    int count = 0;
    if (source == Q38_FIFO_DOWN) {
        if (i != p->layer) return 1;
        for (int j = p->first; j < p->n; ++j) {
            const Q38Move x = p->work[j];
            areas[count++] = (CcRegion){(q38fx_slot_off(ch, x.slot) + 2 * gu) / 4, x.down / 4, (size_t)db / 4};
        }
        p->split = 0;
        return !count || cc_copy_regions(ch->ar_view, ch->dm_stage, areas, count);
    }
    if (i <= p->layer || p->split) return 0;
    CcBuf *sel = fifo ? NULL : (ahead ? ch->dm_stage_rg : ch->dm_stage);
    if (!fifo && (!sel || cc_bytes(sel) < CC_ROWS_HEADER)) return 1;
    if (tagged) {
        // Only wait for the router IDs. The main stream has the gate/up
        // work queued already. Any slot copies enqueued below follow it.
        if (!cc_win_wait(0)) return 0;
    } else {
        if (!rows && !cc_copy(p->info, CC_ROWS_HEADER / 4, ch->mg_ids, 0, (size_t)n * 10)) return 0;
        if (sel && !cc_copy(p->info, 0, sel, 0, CC_ROWS_HEADER / 4)) return 0;
        if (!cc_submit(1) || !cc_begin()) return 0;
    }
    const int *hdr = (const int *)cc_ptr(p->info);
    const int *ids = rows ? (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * 10 : hdr + CC_ROWS_HEADER / 4;
    if (sel && (unsigned)hdr[0] > Q38_EXPERTS) return 1;
    int freq[Q38_EXPERTS] = {0}, tail[Q38_EXPERTS] = {0}, recent[Q38_EXPERTS] = {0};
    for (int j = 0; j < n * 10; j++) {
        if ((unsigned)ids[j] >= Q38_EXPERTS) return 1;
        freq[ids[j]]++;
    }
    if (p->use_suffix) {
        const int from = n > 256 ? n - 256 : 0;
        for (int j = from * 10; j < n * 10; j++) {
            tail[ids[j]]++;
            if (j >= (n - 24) * 10) recent[ids[j]]++;
        }
    }
    p->first = p->n;
    p->layer = i;
    for (int e = 0; e < Q38_EXPERTS; e++) p->margin += freq[e] * p->prior[start + e].margin / (n * 10);
    const int tasks = p->margin > 0;
    if (ahead && !(rows && q38fx_hint_ready(ch, i + 2, n)) && !q38fx_place_ahead(ch, m, i + 2, tasks, NULL)) return 0;
    /* A new prefix may still reuse the current residents. Keep prefetch
     * independent of admission until the router favours the task profile. */
    if (p->fetch_only || (p->fresh_turn && !tasks && !p->turn_weight)) return 1;
    Q38SlruSort adds[Q38_EXPERTS], victims[Q38_EXPERTS];
    size_t off[Q38_EXPERTS], down[Q38_EXPERTS];
    int na = 0, nv = 0;
    for (int e = 0; e < Q38_EXPERTS; e++) {
        const int k = start + e, s = ch->vslot[k];
        if ((unsigned)ch->pool_of[k] >= (unsigned)ch->pool_n) continue;
        float h = tasks || p->turn_weight ? q38fx_reuse_score(p, k) : p->prior[k].reuse[0] * 3.f + log2f(1.f + freq[e]);
        if (p->use_suffix) {
            if (!tasks) h = 2.f * p->prior[k].reuse[0] + .5f * log2f(1.f + freq[e]) +
                            1.15f * log2f(1.f + tail[e]) + .75f * log2f(1.f + recent[e]);
            p->rank->base[k] = tasks ? 6.f * h : h;
        }
        const Q38SlruSort entry = {(uint64_t)(h * 1e6f), k};
        if (s >= 0) {
            if (s < ch->ar_n && ch->owner[s] == k && ch->dm_res[k] == 1 && !ch->busy[s] &&
                q38fx_slot_usable(ch, s) && q38fx_slot_len(ch, s) == span) victims[nv++] = entry;
        } else if (ch->dm_res[k] == 2) {
            const CcExpert *x = ahead ? &ch->dm_host_rg[k] : fifo ? &ch->dm_hostb[k] : NULL;
            if (q38fx_place_src(ch, x, sel, hdr, e, gu, span, fifo, &off[e], &down[e])) adds[na++] = entry;
        }
    }
    qsort(victims, nv, sizeof *victims, q38s_sort_desc);
    qsort(adds, na, sizeof *adds, q38s_sort_desc);
    for (int a = 0; a < na && a < nv; a++) {
        const Q38SlruSort x = adds[a], y = victims[nv - a - 1];
        if (x.key <= y.key) break;
        const int e = x.id - start, s = ch->vslot[y.id];
        p->work[p->n++] = (Q38Move){x.id, y.id, s, down[e]};
        areas[count++] = (CcRegion){q38fx_slot_off(ch, s) / 4, off[e] / 4, (fifo ? 2 * gu : span) / 4};
    }
    p->split = count && fifo;
    return !count || cc_copy_regions(ch->ar_view, ch->dm_stage, areas, count);
}

static int q38fx_place_finish(Q38FlashChain *ch, Model *m, int cancel) {
    Q38Placement *p = &ch->placement;
    if (!p->active) return 1;
    p->active = 0;
    if (!p->n) return 1;
    if (cancel) {
        if (!cc_begin()) return 0;
        for (int j = 0; j < p->n; ++j) {
            const Q38Move x = p->work[j];
            const char *src = q38fx_pool_hptr(ch, ch->pool_of[x.victim]);
            if (!cc_write(ch->ar_view, q38fx_slot_off(ch, x.slot) / 4, src, q38fx_slot_len(ch, x.slot))) return 0;
        }
        return cc_submit(1);
    }
    const int audit = q38fx_prefill_d2d_mode() == 2;
    if (p->split) return 0;
    for (int j = 0; j < p->n; j++) {
        const Q38Move x = p->work[j];
        const int k = x.key, v = x.victim, s = x.slot;
        if (ch->owner[s] != v || ch->vslot[v] != s || ch->vslot[k] >= 0 || ch->busy[s] ||
            !q38fx_slot_usable(ch, s)) return 0;
        const size_t bytes = q38fx_slot_len(ch, s);
        if (audit) {
            const char *host = q38fx_pool_hptr(ch, ch->pool_of[k]);
            void *tmp = malloc(bytes);
            const int same = tmp && cc_read(ch->ar_view, q38fx_slot_off(ch, s) / 4, tmp, bytes) &&
                             !memcmp(tmp, host, bytes);
            free(tmp);
            if (!same) {
                fprintf(stderr, "[chain] qwen38: prefill copy for expert %d failed validation\n", k);
                ch->promo_audit_bad++;
                return 0;
            }
        }
        const int i = k / Q38_EXPERTS;
        if (!q38fx_pool_entry(ch, m, i, ch->pool_of[v], &ch->dm_host[v])) return 0;
        q38fx_vram_entry(ch, s, i, &ch->dm_host[k]);
        ch->vslot[v] = -1; ch->vslot[k] = s; ch->owner[s] = k;
        ch->dm_res[v] = 2; ch->dm_res[k] = 1;
        q38fx_mark_chg(ch, v); q38fx_mark_chg(ch, k);
        ch->promo_d2d++; ch->promo_victims++; ch->promos++;
        if (ch->rd_phase == 1) { ch->rd_promo_bytes[1] += bytes; ch->rd_promo_d2d_bytes[1] += bytes; }
    }
    if (audit) fprintf(stderr, "[chain] qwen38: verified %d staged experts against the host pool\n", p->n);
    p->applied = 1;
    ch->stage_dirty = 1; ch->dm_rg_built = 0;
    q38fx_slru_rebuild(ch, m);
    return 1;
}
#endif

static int q38fx_dm_card(Q38FlashChain *ch, Model *m, int i, int n) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, io = i * ch->rows * K;
    CcBuf *tab = q38fx_dm_tab(ch, n);
    if (ch->rows_stg_now && n > Q38FX_DM_ROWS && tab == ch->dm_tab) {
        size_t lst = q38fx_lstride(ch, i);
        int nsl = lst > 0 && ch->dm_stage_size > CC_MOE_STAGE_MAP ? (int)((ch->dm_stage_size - CC_MOE_STAGE_MAP) / lst) : 0;
        if (nsl > 512) nsl = 512;
        (void)cc_moe_stage(nsl > 0 ? ch->dm_stage : NULL, nsl > 0 ? lst : 0, nsl);
        ch->pd_stg = 0;
    }
    int stg = tab == ch->dm_tabb && ch->dm_frn[i] > 0;   /* this layer's copy to wait for */
    const int fifo = stg && ch->dm_fifo_built && cc_fetch_stage_ready();
    CcMoe mp = {n, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 1, i * E, 0, H, io, K, io, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
    if (ch->dm_fmt >= 100) q38_gg_moe_formats(i, &mp);   /* a GGUF's types change from layer to layer */
    int ok = 1;
    if (fifo) {
        const int p = ch->dm_staged_ord[i] & 1, gu_b = 2 * p, d_b = 2 * p + 1;
        ok = cc_fetch_wait_at(gu_b) && cc_fetch_wait_at(d_b) &&
             cc_moe(tab, ch->mixed, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &mp) &&
             cc_fetch_done_at(gu_b) && cc_fetch_done_at(d_b) && q38fx_stage_from_ex(ch, m, i + 1, d_b);
    } else {
        ok = (!stg || cc_fetch_wait()) && cc_moe(tab, ch->mixed, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &mp);
        if (ok && stg) ok = cc_fetch_done() && q38fx_stage_from(ch, m, i + 1);   /* the sum below reads no weights */
    }
    return ok;
}
/* layer i up to the device's own experts: q38fx_dm_route, then q38fx_dm_card */
static int q38fx_dm_layer_a(Q38FlashChain *ch, Model *m, Layer *l, int i, int n, unsigned *v) {
    return q38fx_dm_route(ch, m, l, i, n, v, NULL, 0, NULL) && q38fx_dm_card(ch, m, i, n);
}
/* the rest: the host's word where it has slots, the sum of the slots into dm_y; hid as a
 * q38fx_dm_card of lay_S rows left it, these n rows its rows lay_s0.. (0, 0: this step's) */
static int q38fx_dm_sum(Q38FlashChain *ch, Model *m, int i, int n, unsigned v, CcBuf *hid, int lay_S, int lay_s0) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, io = i * ch->rows * K;
    CcBuf *tab = q38fx_dm_tab(ch, n);
    CcMoe ms = {n, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 2, i * E, 0, H, io, K, io, K, 0, H, v ? 0 : -1, E, 0, 0, lay_S, lay_s0, 0, 0.f, 0.f};
    if (ch->dm_fmt >= 100) q38_gg_moe_formats(i, &ms);
    int ok = !v || (q38fx_dm_skips(ch, n, lay_S) ? cc_wait_host_if(ch->dm_hfl, 0, v, tab, (size_t)i * E, ch->dm_ids, (size_t)io, n * K, E,
                                                                    ch->dm_hy, (size_t)n * H)
                                                 : cc_wait_host(ch->dm_hfl, 0, v));
    /* Resident and staged experts both produce a complete down row.
     * Keep the table lookup for partial tables and the CPU pool. */
    int full = -1;
    if (ok && !v && n <= CC_MOE_FRAME_ROWS && !lay_S && !lay_s0 && H == 2560 && K == 10 && c->inter == 640 &&
        ms.fmt >= 100 && tab == ch->dm_tab && !ch->dm_part[i] &&
        q38_cuda_option("COLI_CUDA_Q38_SUM_FULL", q38_cuda_auto()))
        full = cc_moe_sum_full(ch->dm_ids, ch->dm_w, (size_t)io, hid, ch->dm_y, n);
    ok = ok && (full >= 0 ? full : cc_moe(tab, NULL, ch->dm_ids, ch->dm_w, hid, ch->dm_y, ch->dm_hy, &ms));
    ch->dm_steps++;
    return ok;
}
static int q38fx_dm_layer_b(Q38FlashChain *ch, Model *m, int i, int n, unsigned v) { return q38fx_dm_sum(ch, m, i, n, v, ch->dm_hid, 0, 0); }
#if Q38_MMA_CPU
/* Time the host projections by format and worker count. These
 * estimates decide where to run work after the router has picked
 * the experts. Their order and arithmetic stay the same. */
#ifndef COLI_Q38_COST_H
#define COLI_Q38_COST_H
#include <stdint.h>
#include <math.h>
#include "cuda_chain.h"
typedef struct {
    unsigned price, busy;
    unsigned ring[9], pos, n;
} Q38Cost;
enum { Q38_NTYPES=6, Q38_NWORKERS=6, Q38_COST_FRAC=1024 };
typedef struct { Q38Cost cell[Q38_NWORKERS][Q38_NTYPES]; } Q38Costs;
static inline Q38Cost *q38_history_cell(Q38Costs *c,int fmt,int nth) {
    if(!c||nth<7||nth>12)return 0;
    int type=fmt==120?0:fmt==142?1:fmt==122?2:fmt==118?3:fmt==116?4:fmt==106?5:-1;
    return type<0 ? 0 : &c->cell[nth-7][type];
}
/* The score is in tenths of a reference single-visit dot. A Q2 down
 * costs 7 units, IQ4 and Q5 down 10 each and a pair of gate/up projections 20. */
static inline unsigned q38_job_tenths(const CcDownRows *job) {
    if(!job || !job->rows || job->rows>CC_DOWN_ROWS)return 0;
    if(job->fmt==122||job->fmt==118||job->fmt==116) {
        if (job->rows<4 || job->rows>CC_DOWN_ROWS/2) return 0;
        unsigned jobs=0,units=0;
        for (unsigned j=0; j<job->rows;) {
            const int two = j+1<job->rows && job->weights[2*j] == job->weights[2*j+2] &&
                            job->weights[2*j+1] == job->weights[2*j+3];
            ++jobs;
            units += two ? 36u : 20u;
            j += two ? 2 : 1;
        }
        return jobs>=4 ? units : 0;
    }
    if(job->fmt!=120&&job->fmt!=142&&job->fmt!=106)return 0;
    unsigned jobs=0,units=0;
    for(unsigned i=0;i<job->rows;) {
        if(!job->weights[i])return 0;
        unsigned next=i+1;
        while(next<job->rows && job->weights[next]==job->weights[i])next++;
        unsigned count=next-i,groups=(count+3)/4;
        if(count>12)return 0;
        units+=job->fmt!=142 ? (20*groups+10*count+1)/3 : 4*groups+3*count;
        jobs++; i=next;
    }
    return jobs>=4?units:0;
}
static inline int q38_read_cost(Q38Cost *p,int base) {
    unsigned x = p ? __atomic_load_n(&p->price,__ATOMIC_ACQUIRE) : 0;
    return x ? (int)((x+Q38_COST_FRAC/2)/Q38_COST_FRAC):base;
}
/* Nonblocking publication, no device operations in a CUDA host callback.
 * An isolated long pause must not make all subsequent layers change policy.
 * Samples here and the seed are microseconds in the planner's units. */
static inline void q38_sample_cost(Q38Cost *p,int base,double us) {
    if(!p||base<1||base>1000||!(us>0.0&&us<=1.e6))return;
    if(__atomic_exchange_n(&p->busy,1u,__ATOMIC_ACQUIRE))return;
    unsigned y = __atomic_load_n(&p->price,__ATOMIC_RELAXED);
    if(!y)y=(unsigned)base*Q38_COST_FRAC;
    double estimate=us*Q38_COST_FRAC;
    if(estimate<0.5*y)estimate=0.5*y;
    if(estimate>2.*y)estimate=2.*y;
    p->ring[p->pos]=(unsigned)(estimate+.5);
    p->pos=(p->pos+1u)%9;
    if(p->n<9)p->n++;
    if(p->n==9){
        unsigned x[9];
        for(unsigned j=0;j<9;++j){
            unsigned i=j,w=p->ring[j];
            while(i>0&&x[i-1]>w){x[i]=x[i-1];--i;}
            x[i]=w;
        }
        /* Seventh of nine. An underestimate blocks the GPU, a moderate
         * overestimate usually costs only a few extra matrix transfers. */
        /* Estimate the ordinary spread from the lower side. A preempted
         * worker creates a high-side tail even when stable costs hardly
         * move. Limit its influence without clipping sustained drift. */
        const unsigned cap=x[4]+(x[4]-x[2]);
        const unsigned z=x[6]<cap?x[6]:cap;
        y=(3*y+2*z+2)/5;
        if(y<18u*Q38_COST_FRAC)y=18u*Q38_COST_FRAC;
        if(y>600u*Q38_COST_FRAC)y=600u*Q38_COST_FRAC;
        __atomic_store_n(&p->price,y,__ATOMIC_RELEASE);
    }
    __atomic_store_n(&p->busy,0u,__ATOMIC_RELEASE);
}
static inline int q38_price_for_bus(int cost,double bandwidth) {
    if(cost<1||cost>1000 || !isfinite(bandwidth) || bandwidth<2.0)return cost;
    if(bandwidth>=12350.0/cost)return 1000;
    int y=(int)(cost*(bandwidth/12.35)+.5);
    return y<1?1:y;
}
#endif

/* The only shared values are per-format timing estimates. Each callback
 * sees the producer's completed host rows. It never uses the CUDA API. */
static Q38Costs q38_observed;
static void q38_mma_timed(void *ptr) {
    const CcDownRows *job=(const CcDownRows *)ptr;
    const double t0=now_s();
    q38_mma_run(ptr);
    const double dt=now_s()-t0;
    const unsigned units=q38_job_tenths(job);
    if (!units || !(dt>0.0))return;
    const int seed=job->fmt==122 ? 141 : job->fmt==118 ? 155 : job->fmt==116 ? 131 : job->fmt==106 ? 126 : 97;
    q38_sample_cost(q38_history_cell(&q38_observed,(int)job->fmt,(int)job->threads),
                    seed,dt*1.e7/units);
}
#endif
/* Arm a single sorted layer. All tagged host pointers refer to registered
 * pool blocks which outlive completion of the frame. */
static void q38fx_down_arm(Q38FlashChain *ch, const Model *m, int layer) {
#if Q38_MMA_CPU
    const char *opt = getenv("COLI_CUDA_Q38_CPU_DOWN");
    if (ch->iq4_threads && ch->iq4_us) {
        const Q38Placement *p = &ch->placement;
        if (q38fx_hint_enabled(p) && p->predicted_layer == layer && ch->rows_stg_now == 2 && ch->pool_uva &&
            !ch->promo_partial && !ch->mtp_on && g_q38_mux_slots <= 1 &&
            q38_cuda_option("COLI_CUDA_Q38_CPU_AVX2", 1) &&
            q38_cuda_option("COLI_CUDA_Q38_CPU_TUNE", 1)) {
            int fg, fd;
            const int us = opt && *opt ? atoi(opt) : ch->iq4_us;
            if (qt_chain_layer_format(layer, &fg, &fd) && fd == 120 &&
                q38_iq4_window(p->predicted_bytes, ch->prefetch_gbs, us, q38fx_single_ahead_us(ch, p->predicted_rows)))
                (void)cc_down_gate(q38_iq4_run, ch->iq4_threads, q38_price_for_bus(us, ch->prefetch_gbs), 0);
        }
        return;
    }
    if (!q38_mma_supported() || cc_device_capability(ch->dev) != 80) return;
    const int tune = q38_cuda_option("COLI_CUDA_Q38_CPU_TUNE", ch->q38_host_auto);
    const int cost = opt && *opt ? atoi(opt) : tune ? 97 : 0;
    if (cost < 1 || cost > 1000 || !ch->pool_uva || !ch->pool_of || ch->promo_partial || !g_q38_gguf ||
        ch->mtp_on || g_q38_mux_slots > 1 || qt_chain_devices() != 1 || m->c.layers != 48 ||
        m->c.experts != 512 || m->c.topk != 10 || m->c.hidden != 2560 || m->c.inter != 640) return;
    const int threads = omp_get_num_procs();
    const char *gu = getenv("COLI_CUDA_Q38_CPU_GU");
    int fmt = 0, down = 0;
    qt_chain_layer_format(layer, &fmt, &down);
    if (!down) down = fmt;
    int gate_cost = 0;
    if (gu && *gu) gate_cost = atoi(gu);
    else if (ch->q38_auto && ch->dm_fmt >= 100) {
        /* Estimate a single gate or up relative to the configured IQ4_NL
         * down measurement. IQ3_XXS reads two grid rows per group of 8. */
        const int percent = fmt == 122 ? 145 : fmt == 118 ? 160 : fmt == 116 ? 135 : 0;
        gate_cost = (cost * percent + 50) / 100;
    }
    if (gate_cost < 1 || gate_cost > 1000) gate_cost = 0;
    if (threads < 7) return;
    const int nth = threads > 12 ? 12 : threads;
    const int q5 = q38_cuda_cpu_q5(ch->q38_host_auto, down);
    const int seed = q5 ? (cost > 769 ? 1000 : (13 * cost + 5) / 10) : cost;
    if (!tune) {
        if (q5) (void)cc_down_q5(q38_mma_run, nth, seed, gate_cost);
        else (void)cc_down_gate(q38_mma_run, nth, cost, gate_cost);
        return;
    }
    const int price = q38_read_cost(q38_history_cell(&q38_observed,down,nth),seed);
    if (gate_cost>0 && !(gu && *gu)) {
        const int gate_price=q38_read_cost(q38_history_cell(&q38_observed,fmt,nth),gate_cost);
        gate_cost=q38_price_for_bus(gate_price,ch->host_bus_gbs);
    }
    const int row = q38_price_for_bus(price,ch->host_bus_gbs);
    if (q5) (void)cc_down_q5(q38_mma_timed,nth,row,gate_cost);
    else (void)cc_down_gate(q38_mma_timed,nth,row,gate_cost);
#else
    (void)ch; (void)m; (void)layer;
#endif
}
/* A saved answer boundary asks for the suffix starting at its own row.
 * The snapshot of recurrent state is taken before the final routed MLP.
 * Include the boundary logit as well as the last one. Other multi-row
 * consumers keep the ordinary full prefill path. */
static int q38fx_tail_logits(int rows, int logits, int answer) {
    return logits == 1 || (logits > 1 && logits <= CC_MOE_FRAME_ROWS && rows >= logits &&
                           answer == rows - logits + 1);
}
/* The final attention/recurrent state and every route are already complete.
 * The following MLP is row-local. Keep the minimum number of trailing
 * rows that still runs the sorted prefill kernels with the same arithmetic.
 * Callers clear unused outputs before applying the full residual. */
static int q38fx_last_rows(const Q38FlashChain *ch, int i, CcMoe *p) {
    if (!ch->last_only || (!ch->placement.active && !ch->final_group) || i != Q38_LAYERS - 1 ||
        p->S <= 32 || p->S > (ch->wide_group ? Q38_GROUP_ROWS : 32768) || p->E != Q38_EXPERTS || p->K != 10 ||
        p->D != 2560 || p->I != 640 || p->x_row != p->D || p->y_row != p->D ||
        p->i_row != p->K || p->w_row != p->K || p->lay_S || p->h_off >= 0 || p->planar || p->act || p->esc_off ||
        !q38_cuda_expert_formats(p->fmt, p->fmt_d) || !q38_cuda_option("COLI_CUDA_MOE_HCM", 1)) return 0;
    const int drop = p->S - (CC_MOE_FRAME_ROWS + 1);
    p->S -= drop;
    p->x_off += drop * p->D; p->y_off += drop * p->D;
    p->i_off += drop * p->K; p->w_off += drop * p->K;
    return 1;
}

/* a decode step's layer i whole (q38fx_dm_step): the host's share handed over at the signal where
 * sv or hs take it (*v then 0), the device's wait for its word the same either way */
static int q38fx_dm_layer(Q38FlashChain *ch, Model *m, Layer *l, int i, int n, unsigned *v, struct Q38FXSrv *sv, int hs, int *posted) {
    if (n <= Q38FX_DM_ROWS && ch->pd_now && !q38fx_dm_hosted(ch, i, n) && q38fx_stage_async_on() && ch->dm_fmt >= 100) {
        Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, io = i * ch->rows * K;
        CcBuf *tab = q38fx_dm_tab(ch, n);
        CcRoute rp = {n, E, K, 0, 0, E, 0, 0, io, K, io, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
        CcMoe mp4 = {n, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 4, i * E, 0, H, io, K, io, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
        q38_gg_moe_formats(i, &mp4);
        CcMoe mp5 = mp4; mp5.parts = 5;
        *v = 0; if (posted) *posted = 0;
        const int skip_wd = q38fx_skip_dead_wd_on();
        int sh_forked = 0;
        int ok = 1;
        if (ch->s1_sh_late && cc_sh_fork(0) > 0) {
            const int sok = q38fx_shared(ch, m, l, i, n);
            ok = cc_sh_fork(1) && sok;
            sh_forked = 1;
        }
        if (ok && q38fx_dfuse_moe_on() && cc_s1_ready() && E == 512 && K <= 32) {
            ok = cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) &&
                 cc_route2(ch->lg, ch->dm_ids, ch->dm_w, ch->dm_idsd, (size_t)io, skip_wd ? NULL : ch->dm_wd, (size_t)io, &rp) &&
                 cc_moe(tab, ch->mixed, ch->dm_ids, NULL, ch->dm_hid, NULL, NULL, &mp4) &&
                 (sh_forked || q38fx_shared(ch, m, l, i, n)) &&
                 cc_moe(tab, ch->mixed, ch->dm_ids, NULL, ch->dm_hid, NULL, NULL, &mp5) &&
                 q38fx_dm_layer_b(ch, m, i, n, 0);
        } else if (ok) {
            ok = cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) &&
                 cc_route(ch->lg, NULL, ch->dm_ids, ch->dm_w, &rp) &&
                 cc_moe(tab, ch->mixed, ch->dm_ids, NULL, ch->dm_hid, NULL, NULL, &mp4) &&
                 cc_copy(ch->dm_idsd, io, ch->dm_ids, io, (size_t)n * K) &&
                 (skip_wd || cc_copy(ch->dm_wd, io, ch->dm_w, io, (size_t)n * K)) &&
                 (sh_forked || q38fx_shared(ch, m, l, i, n)) &&
                 cc_moe(tab, ch->mixed, ch->dm_ids, NULL, ch->dm_hid, NULL, NULL, &mp5) &&
                 q38fx_dm_layer_b(ch, m, i, n, 0);
        }
        if (ok) { if (skip_wd) ch->dm_wd_skipped++; else ch->dm_wd_copied++; }
        return ok;
    }
    if (n > Q38FX_DM_ROWS && n <= ch->rows && ch->rows_stg_now && !q38fx_dm_hosted(ch, i, n) &&
        q38fx_rows_stage_async_on() && ch->dm_fmt >= 100 && q38fx_dm_tab(ch, n) == ch->dm_tab) {
        size_t lst = q38fx_lstride(ch, i);
        const int ahead = ch->rows_stg_now == 2;
        CcBuf *buf = ahead ? ch->dm_stage_rg : ch->dm_stage;
        const size_t cap = cc_bytes(buf);
        int nsl = lst > 0 && cap > CC_MOE_STAGE_MAP ? (int)((cap - CC_MOE_STAGE_MAP) / lst) : 0;
        if (nsl > 512) nsl = 512;
        if (nsl > 0) {
            Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, io = i * ch->rows * K;
            CcBuf *tab = ahead ? ch->dm_tab_rg : ch->dm_tab;
            const int keep = ch->placement.active ||
                             q38fx_reuse_route_map(ch, nsl, ahead || !ch->fixed_table ? n : 0) ?
                             Q38_STAGE_KEEP_MAP : 0;
            if (!cc_moe_stage_prompt(buf, lst, nsl, keep | q38fx_prompt_ctas(ch, ahead))) return 0;
            q38fx_down_arm(ch, m, i);
            ch->pd_stg = 0;
            CcRoute rp = {n, E, K, 0, 0, E, 0, 0, io, K, io, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
            CcMoe mp4 = {n, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 4, i * E, 0, H, io, K, io, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
            q38_gg_moe_formats(i, &mp4);
            CcMoe mp5 = mp4; mp5.parts = 5;
            *v = 0; if (posted) *posted = 0;
            CcMoe tail = mp4;
            if (ahead && cc_moe_cols_ready() && q38fx_last_rows(ch, i, &tail)) {
                tail.parts = 3;
                if (!cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) ||
                    !cc_route(ch->lg, NULL, ch->dm_ids, ch->dm_w, &rp) ||
                    !cc_fetch_wait_at(i & 1) ||
                    !cc_copy(ch->dm_idsd, io, ch->dm_ids, io, (size_t)n * K) ||
                    !cc_copy(ch->dm_wd, io, ch->dm_w, io, (size_t)n * K) ||
                    !q38fx_shared(ch, m, l, i, n) || !cc_zero(ch->dm_y, 0, tail.y_off)) return 0;
                int r = cc_moe_cols(tab, ch->mixed, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, &tail, H);
                if (r >= 0) return r && q38fx_place_layer(ch, m, i, n, Q38_ROWS_AHEAD) && cc_fetch_done_at(i & 1);
            }
            const int hint = ahead && q38fx_hint_ready(ch, i + 1, n);
            return (!hint || q38fx_hint_record(ch, m, i + 1, rp)) &&
                   cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) &&
                   cc_route(ch->lg, NULL, ch->dm_ids, ch->dm_w, &rp) &&
                   (!ahead || cc_fetch_wait_at(i & 1)) &&
                   cc_moe(tab, ch->mixed, ch->dm_ids, NULL, ch->dm_hid, NULL, NULL, &mp4) &&
                   cc_copy(ch->dm_idsd, io, ch->dm_ids, io, (size_t)n * K) &&
                   cc_copy(ch->dm_wd, io, ch->dm_w, io, (size_t)n * K) &&
                   q38fx_shared(ch, m, l, i, n) &&
                   cc_moe(tab, ch->mixed, ch->dm_ids, NULL, ch->dm_hid, NULL, NULL, &mp5) &&
                   (!hint || q38fx_hint_fetch(ch, m, i + 1, n)) &&
                   (!ahead || i + 1 == c->layers || cc_fetch_stage(ch->dm_stage, ch->dm_rg_fr + ch->dm_rg_fro[i + 1],
                       ch->dm_rg_frn[i + 1], 0x10 | ((i + 1) & 1), (i + 1) & 1)) &&
                   q38fx_place_layer(ch, m, i, n, ahead ? Q38_ROWS_AHEAD : Q38_ROWS) &&
                   (!ahead || cc_fetch_done_at(i & 1)) &&
                   q38fx_dm_layer_b(ch, m, i, n, 0);
        }
    }
    unsigned vw = 0;   /* the word the device waits for */
    const int ok = q38fx_dm_route(ch, m, l, i, n, &vw, sv, hs, posted) && q38fx_dm_card(ch, m, i, n) && q38fx_dm_layer_b(ch, m, i, n, vw);
    *v = *posted ? 0 : vw;
    return ok;
}
/* np pooled slots on the CPU, their rows where the pool holds them (g[p]: gate, up and down at
 * 0, Q38FX_PAD(gate bytes), twice that), x[p] each slot's input row: gate and up, SwiGLU, down
 * into dn[p * H]. A matrix's rows by eight (ggml_quants.h gq_rows_f8, whose bits do not
 * depend on the other rows of a call) where its type has the kernel, the row kernels where
 * not: vk_tier.c's host_pairs computes the same, in one parallel region. */
static int q38fx_pool_pairs(const uint8_t *const *g, const float *const *x, int np, int H, int I, int tg, int tu, int td,
                            float *gu, float *hh, float *dn) {
    const int64_t rg = gq_row_bytes(tg, H), ru = gq_row_bytes(tu, H), rd = gq_row_bytes(td, I);
    const size_t pg = Q38FX_PAD(rg * I);
    gq_act *ax = calloc((size_t)np, sizeof *ax), *ah = calloc((size_t)np, sizeof *ah);
    int err = !ax || !ah;
    for (int p = 0; p < np && !err; p++) err = gq_act_set(&ax[p], x[p], 1, H) != 0;
    const int cgu = (2 * I + 7) / 8, cdn = (H + 7) / 8, f8g = gq_f8_ok(tg, H) && gq_f8_ok(tu, H), f8d = gq_f8_ok(td, I);
    if (!err) {
        #pragma omp parallel
        {
            #pragma omp for schedule(dynamic, 4)
            for (int c = 0; c < np * cgu; c++) {
                const int p = c / cgu, o0 = (c % cgu) * 8, o1 = o0 + 8 < 2 * I ? o0 + 8 : 2 * I;
                if (o1 - o0 == 8 && (o1 <= I || o0 >= I) && f8g) {
                    const uint8_t *m = o0 < I ? g[p] : g[p] + pg; const int oo = o0 < I ? o0 : o0 - I;
                    gq_rows_f8(gu + (size_t)p * 2 * I + o0, 1, &ax[p], m + (int64_t)oo * (o0 < I ? rg : ru), o0 < I ? rg : ru, o0 < I ? tg : tu, H, 8);
                    continue;
                }
                for (int o = o0; o < o1; o++) {
                    const uint8_t *m = o < I ? g[p] : g[p] + pg; const int oo = o < I ? o : o - I;
                    gq_row_all(gu + (size_t)p * 2 * I + o, 1, &ax[p], m + (int64_t)oo * (o < I ? rg : ru), o < I ? tg : tu, H);
                }
            }
            #pragma omp for schedule(static)
            for (int p = 0; p < np; p++) {
                const float *gg = gu + (size_t)p * 2 * I, *uu = gg + I; float *h = hh + (size_t)p * I;
                for (int o = 0; o < I; o++) h[o] = gg[o] / (1.f + expf(-gg[o])) * uu[o];
                if (gq_act_set(&ah[p], h, 1, I)) {
                    #pragma omp atomic write
                    err = 1;
                }
            }
            #pragma omp for schedule(dynamic, 8)
            for (int c = 0; c < np * cdn; c++) {
                const int p = c / cdn, o0 = (c % cdn) * 8, o1 = o0 + 8 < H ? o0 + 8 : H;
                if (!ah[p].q) continue;
                const uint8_t *m = g[p] + 2 * pg;
                if (o1 - o0 == 8 && f8d) { gq_rows_f8(dn + (size_t)p * H + o0, 1, &ah[p], m + (int64_t)o0 * rd, rd, td, I, 8); continue; }
                for (int o = o0; o < o1; o++) gq_row_all(dn + (size_t)p * H + o, 1, &ah[p], m + (int64_t)o * rd, td, I);
            }
        }
    }
    for (int p = 0; ax && ah && p < np; p++) { gq_act_free(&ax[p]); gq_act_free(&ah[p]); }
    free(ax); free(ah);
    return !err;
}
/* q38fx_pool_pairs for a prompt chunk's pooled slots, by expert: ng experts, expert q's
 * matrices at g[q] and its slots' input rows at xg rows o[q] to o[q + 1], each slot's down
 * row into dn at the same row. An expert's rows go through its matrices together (gq_rows_f8
 * unpacks a block once for four rows), ax[q] and ah[q] its activations (kept from call to call). */
static int q38fx_pool_groups(const uint8_t *const *g, const int *o, int ng, const float *xg, int H, int I, int tg, int tu, int td,
                             float *gu, float *hh, float *dn, gq_act *ax, gq_act *ah) {
    const int64_t rg = gq_row_bytes(tg, H), ru = gq_row_bytes(tu, H), rd = gq_row_bytes(td, I);
    const size_t pg = Q38FX_PAD(rg * I);
    const int cgu = (2 * I + 7) / 8, cdn = (H + 7) / 8, f8g = gq_f8_ok(tg, H) && gq_f8_ok(tu, H), f8d = gq_f8_ok(td, I);
    int err = 0;
    #pragma omp parallel num_threads(q38fx_pg_threads())
    {
        #pragma omp for schedule(dynamic, 4)
        for (int q = 0; q < ng; q++)
            if (gq_act_set(&ax[q], xg + (size_t)o[q] * H, o[q + 1] - o[q], H)) {
                #pragma omp atomic write
                err = 1;
            }
        #pragma omp for schedule(dynamic, 4)
        for (int c = 0; c < ng * cgu; c++) {
            const int q = c / cgu, o0 = (c % cgu) * 8, o1 = o0 + 8 < 2 * I ? o0 + 8 : 2 * I;
            if (err) continue;
            float *y = gu + (size_t)o[q] * 2 * I;
            if (o1 - o0 == 8 && (o1 <= I || o0 >= I) && f8g) {
                const uint8_t *m = o0 < I ? g[q] : g[q] + pg; const int oo = o0 < I ? o0 : o0 - I;
                gq_rows_f8(y + o0, 2 * I, &ax[q], m + (int64_t)oo * (o0 < I ? rg : ru), o0 < I ? rg : ru, o0 < I ? tg : tu, H, 8);
                continue;
            }
            for (int r = o0; r < o1; r++) {
                const uint8_t *m = r < I ? g[q] : g[q] + pg; const int oo = r < I ? r : r - I;
                gq_row_all(y + r, 2 * I, &ax[q], m + (int64_t)oo * (r < I ? rg : ru), r < I ? tg : tu, H);
            }
        }
        #pragma omp for schedule(dynamic, 4)
        for (int q = 0; q < ng; q++) {
            if (err) continue;
            for (int s = o[q]; s < o[q + 1]; s++) {
                const float *gg = gu + (size_t)s * 2 * I, *uu = gg + I; float *h = hh + (size_t)s * I;
                for (int r = 0; r < I; r++) h[r] = gg[r] / (1.f + expf(-gg[r])) * uu[r];
            }
            if (gq_act_set(&ah[q], hh + (size_t)o[q] * I, o[q + 1] - o[q], I)) {
                #pragma omp atomic write
                err = 1;
            }
        }
        #pragma omp for schedule(dynamic, 8)
        for (int c = 0; c < ng * cdn; c++) {
            const int q = c / cdn, o0 = (c % cdn) * 8, o1 = o0 + 8 < H ? o0 + 8 : H;
            if (err) continue;
            float *y = dn + (size_t)o[q] * H; const uint8_t *m = g[q] + 2 * pg;
            if (o1 - o0 == 8 && f8d) { gq_rows_f8(y + o0, H, &ah[q], m + (int64_t)o0 * rd, rd, td, I, 8); continue; }
            for (int r = o0; r < o1; r++) gq_row_all(y + r, H, &ah[q], m + (int64_t)r * rd, td, I);
        }
    }
    return !err;
}
/* a prompt chunk's npc pooled slots of layer i (pa: the slots, in order) on the CPU, added to
 * host_routed: the slots in expert order (a counting sort, a slot's place in pg_pos), their
 * rows gathered, q38fx_pool_groups, then each slot's row in rank order within its row, as
 * q38fx_dm_serve's decode step adds them */
/* the grouped path's scratch for npc slots of a layer's E experts */
static int q38fx_pg_reserve(Q38FlashChain *ch, Model *m, int npc) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, I = c->inter;
    if (ch->pg_ecap < E + 1) {
        int *st = realloc(ch->pg_start, (size_t)(E + 1) * sizeof(int)), *go = st ? realloc(ch->pg_o, (size_t)(E + 1) * sizeof(int)) : NULL;
        const uint8_t **gg = go ? realloc(ch->pg_g, (size_t)E * sizeof *gg) : NULL;
        if (st) ch->pg_start = st;
        if (go) ch->pg_o = go;
        if (gg) ch->pg_g = gg;
        if (!st || !go || !gg) { fprintf(stderr, "[chain] qwen38: no memory for the CPU's pool slots\n"); return 0; }
        ch->pg_ecap = E + 1;
    }
    if (ch->pg_qcap < E) {   /* an activation per expert, kept */
        gq_act *a2 = realloc(ch->pg_ax, (size_t)E * sizeof *a2), *h2 = a2 ? realloc(ch->pg_ah, (size_t)E * sizeof *h2) : NULL;
        if (a2) { memset(a2 + ch->pg_qcap, 0, (size_t)(E - ch->pg_qcap) * sizeof *a2); ch->pg_ax = a2; }
        if (h2) { memset(h2 + ch->pg_qcap, 0, (size_t)(E - ch->pg_qcap) * sizeof *h2); ch->pg_ah = h2; }
        if (!a2 || !h2) { fprintf(stderr, "[chain] qwen38: no memory for the CPU's pool slots\n"); return 0; }
        ch->pg_qcap = E;
    }
    if (ch->pg_scap < npc) {
        free(ch->pg_x); free(ch->pg_gu); free(ch->pg_hh); free(ch->pg_dn);
        ch->pg_x = malloc((size_t)npc * H * sizeof(float)); ch->pg_gu = malloc((size_t)npc * 2 * I * sizeof(float));
        ch->pg_hh = malloc((size_t)npc * I * sizeof(float)); ch->pg_dn = malloc((size_t)npc * H * sizeof(float));
        ch->pg_scap = ch->pg_x && ch->pg_gu && ch->pg_hh && ch->pg_dn ? npc : 0;
        if (!ch->pg_scap) { fprintf(stderr, "[chain] qwen38: no memory for the CPU's pool slots\n"); return 0; }
    }
    return 1;
}
static int q38fx_serve_groups(Q38FlashChain *ch, Model *m, int i, int n, const int *ids, const float *w, const float *x,
                              const int *pa, int npc) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, I = c->inter, fg, fd;
    double tp = now_s();
    (void)n;
    if (!qt_chain_layer_format(i, &fg, &fd) || fg < 100 || fd < 100) {
        fprintf(stderr, "[chain] qwen38: layer %d's pooled experts have no block types for the CPU\n", i);
        return 0;
    }
    if (!q38fx_pg_reserve(ch, m, npc)) return 0;
    int *st = ch->pg_start, *o = ch->pg_o, ng = 0;
    memset(st, 0, (size_t)(E + 1) * sizeof(int));
    for (int p = 0; p < npc; p++) st[ids[pa[p]] + 1]++;
    for (int e = 0; e < E; e++) {
        if (st[e + 1]) {
            const char *g = q38fx_pool_host(ch, i * E + e);
            if (!g) { fprintf(stderr, "[chain] qwen38: layer %d's expert %d has no place in the host pool\n", i, e); return 0; }
            o[ng] = st[e]; ch->pg_g[ng++] = (const uint8_t *)g;
        }
        st[e + 1] += st[e];
    }
    o[ng] = npc;
    for (int p = 0; p < npc; p++) {   /* each slot's place, and its row there */
        const int a = pa[p], at = st[ids[a]]++;
        ch->pg_pos[p] = at;
        memcpy(ch->pg_x + (size_t)at * H, x + (size_t)(a / K) * H, (size_t)H * sizeof(float));
    }
    if (!q38fx_pool_groups(ch->pg_g, o, ng, ch->pg_x, H, I, fg - 100, qt_chain_up_type(i, fg - 100), fd - 100, ch->pg_gu, ch->pg_hh, ch->pg_dn, ch->pg_ax, ch->pg_ah)) {
        fprintf(stderr, "[chain] qwen38: the CPU's pool slots of layer %d failed\n", i);
        return 0;
    }
    for (int p = 0; p < npc; p++) {   /* after the misses, in rank order within a row */
        const int a = pa[p]; float *ys = ch->host_routed + (size_t)(a / K) * H;
        const float *dv = ch->pg_dn + (size_t)ch->pg_pos[p] * H, wv = w[a];
        for (int d = 0; d < H; d++) ys[d] += wv * dv[d];
    }
    ch->pg_pairs += (unsigned long long)npc; ch->pg_groups += (unsigned long long)ng; ch->pg_ms += (now_s() - tp) * 1e3;
    return 1;
}
/* the host's share of hybrid layer i: once the device's word says its routes and rows are
 * down, the slots the table lacks, its rows up, its word */
/* Q38_LOOKAHEAD=1 (a GGUF's experts): when the host takes a hybrid layer i's word in a decode step, the
 * device has also routed layer i + 1 from layer i's input (q38fx_dm_route); the experts of those routes
 * that are neither on the card nor in the pool nor in layer i + 1's RAM cache, at most Q38_LOOKAHEAD_MAX
 * (2) a layer, are read into that cache on a thread of their own while the host computes layer i and the
 * device runs on. Layer i + 1's step waits for that thread first; what it read is a hit there, what the
 * guess missed is read then as before. Only the reads move: the same experts, the same bits. Between
 * forwards the thread is idle (q38fx_la_idle), so a cache is only ever written by one thread at a time. */
static int q38fx_la_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_LOOKAHEAD"); on = e && *e == '1' && g_q38_gguf; }
    return on;
}
static int q38fx_la_max(void) {
    static int n = -1;
    if (n < 0) { const char *e = getenv("Q38_LOOKAHEAD_MAX"); n = e && *e ? atoi(e) : 2; if (n < 0) n = 0; if (n > 32) n = 32; }
    return n;
}
typedef struct Q38FXLa {
    pthread_t th; pthread_mutex_t mx; pthread_cond_t cv;
    Model *m; int started, quit, busy, layer, n, ids[32];
    uint8_t *mark;                  /* [layer * E + e]: read by the thread since the layer's last step */
    unsigned long long posted, reads, used, wait_n; double read_ms, wait_ms;
} Q38FXLa;
static void q38fx_la_load(Model *m, int layer, int eid) {   /* q38_expert_get's miss path, the books left alone */
    LCache *lc = &m->cache[layer];
    if (lc->by_expert[eid] >= 0) return;
    Slot *sl;
    if (q38_cache_grow_ok(lc)) { sl = &lc->slots[lc->n++]; sl->eid = -1; }
    else {
        const int vi = q38_victim(lc, layer, NULL);
        if (vi < 0) return;
        sl = &lc->slots[vi];
        if (sl->eid >= 0) lc->by_expert[sl->eid] = -1;
    }
    sl->eid = -1; q38_gg_load_expert(m, layer, eid, sl);
    sl->eid = eid; sl->used = m->clock; lc->by_expert[eid] = (int)(sl - lc->slots);
}
static void *q38fx_la_main(void *p) {
    Q38FXLa *la = (Q38FXLa *)p;
    pthread_mutex_lock(&la->mx);
    for (;;) {
        while (!la->busy && !la->quit) pthread_cond_wait(&la->cv, &la->mx);
        if (la->quit) break;
        const int layer = la->layer, n = la->n;
        int ids[32]; memcpy(ids, la->ids, (size_t)n * sizeof(int));
        pthread_mutex_unlock(&la->mx);
        const double t0 = now_s();
        for (int k = 0; k < n; k++) { q38fx_la_load(la->m, layer, ids[k]); la->mark[(size_t)layer * la->m->c.experts + ids[k]] = 1; }
        const double dt = (now_s() - t0) * 1e3;
        pthread_mutex_lock(&la->mx);
        la->reads += (unsigned long long)n; la->read_ms += dt; la->busy = 0;
        pthread_cond_broadcast(&la->cv);
    }
    pthread_mutex_unlock(&la->mx);
    return NULL;
}
static Q38FXLa *q38fx_la_of(Q38FlashChain *ch, Model *m) {
    if (ch->la || !q38fx_la_on()) return ch->la;
    Q38FXLa *la = (Q38FXLa *)calloc(1, sizeof *la);
    if (!la || !(la->mark = (uint8_t *)calloc((size_t)m->c.layers * m->c.experts, 1))) { free(la); return NULL; }
    la->m = m; pthread_mutex_init(&la->mx, NULL); pthread_cond_init(&la->cv, NULL);
    if (pthread_create(&la->th, NULL, q38fx_la_main, la)) { free(la->mark); free(la); return NULL; }
    la->started = 1; ch->la = la;
    fprintf(stderr, "[chain] qwen38: look-ahead on, up to %d experts a layer read one layer early (Q38_LOOKAHEAD, Q38_LOOKAHEAD_MAX)\n", q38fx_la_max());
    return la;
}
static void q38fx_la_idle(Q38FXLa *la) {   /* the thread's reads done (before a step touches the cache they write) */
    if (!la) return;
    pthread_mutex_lock(&la->mx);
    if (la->busy) {
        const double t0 = now_s();
        while (la->busy) pthread_cond_wait(&la->cv, &la->mx);
        la->wait_ms += (now_s() - t0) * 1e3; la->wait_n++;
    }
    pthread_mutex_unlock(&la->mx);
}
/* layer i's step has its routes: what the thread read for it that the routes use; then layer i + 1's guesses */
static void q38fx_la_step(Q38FlashChain *ch, Model *m, int i, int n, const int *ids) {
    Q38FXLa *la = q38fx_la_of(ch, m);
    if (!la) return;
    const int E = m->c.experts, K = m->c.topk, L = m->c.layers;
    uint8_t *mk = la->mark + (size_t)i * E;
    for (int a = 0; a < n * K; a++) if (ids[a] >= 0 && ids[a] < E && mk[ids[a]] == 1) { mk[ids[a]] = 2; la->used++; }
    memset(mk, 0, (size_t)E);
    if (i + 1 >= L || n > Q38FX_DM_ROWS) return;
    const int *g = (const int *)cc_ptr(ch->la_idsd) + (size_t)(i + 1) * ch->rows * K;
    const uint8_t *res = ch->dm_res + (size_t)(i + 1) * E;
    const LCache *lc = &m->cache[i + 1];
    int want[32], nw = 0;
    const int most = q38fx_la_max();
    for (int a = 0; a < n * K && nw < most; a++) {   /* rank order, row by row: the likeliest first */
        const int e = g[a];
        if (e < 0 || e >= E || res[e] || lc->by_expert[e] >= 0) continue;
        int dup = 0;
        for (int k = 0; k < nw; k++) if (want[k] == e) { dup = 1; break; }
        if (!dup) want[nw++] = e;
    }
    if (!nw) return;
    pthread_mutex_lock(&la->mx);
    la->layer = i + 1; la->n = nw; memcpy(la->ids, want, (size_t)nw * sizeof(int)); la->busy = 1; la->posted++;
    pthread_cond_signal(&la->cv);
    pthread_mutex_unlock(&la->mx);
}
/* the host waits for the device's word v: a hybrid layer's routes and rows down */
static int q38fx_dm_wait(Q38FlashChain *ch, int i, unsigned v) {
    volatile unsigned *dw = (volatile unsigned *)cc_ptr(ch->dm_dfl);
    double t0 = now_s();
    for (unsigned long spin = 0; *dw < v; spin++)
        if ((spin & 0xFFFFu) == 0 && (cc_lost() || now_s() - t0 > 60.0)) {
            fprintf(stderr, "[chain] qwen38: the device did not reach layer %d's routes in 60 s\n", i);
            return 0;
        }
    ch->dm_spin_ms += (now_s() - t0) * 1e3;
    return 1;
}
/* ---- Q38_MISS_STAGE: a prompt chunk's missed experts over the bus (local, on) ---------------
 * Under a RAM cap a prompt chunk's hybrid layer leaves the host every slot whose expert is on
 * neither the card nor the host pool (the RAM cache's and the file's): Qwen3.8-Flash-Next
 * UD-IQ2_XS under 32 GB on an RTX PRO 4000 spent 54 of a 10k-token prompt's 66 s in them. With
 * Q38_MISS_STAGE=1 the host, the layer's routes down, copies those experts (the most routed
 * first, as many as the prompt's staging holds at the layer's size; the file's rows, a slot held
 * interleaved by 16 unpacked) into page-locked RAM and over the bus into the staging, wave by wave
 * of the RAM cache's slots, and the card computes their slots on a table of their own (each
 * expert's weights read once for the chunk) into ms_y, added to the layer's sum; the host computes
 * only those past the staging. The layer is served before its sum is recorded, so that the card's
 * call waits for the copy. Only where nothing else stages (every framed layer hybrid, no lanes):
 * the staging is then the layer's alone. Not a decode step's: its few rows read an expert once.
 * The same prompt: 62.9 -> 26.5 s, decode the same (34.5 tok/s); chunks of 4096 rows 23.2 s, decode 32.3.
 * Q38_MISS_STAGE=0: the host computes them. */
static int q38fx_ms_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_MISS_STAGE"); on = !(e && *e == '0'); }
    return on;
}
/* Q38_MISS_STAGE_MIN: the slots a missed expert has in the chunk at least for its copy (6) */
static int q38fx_ms_min(void) {
    static int n = -1;
    if (n < 0) { const char *e = getenv("Q38_MISS_STAGE_MIN"); n = e && *e ? atoi(e) : 6; if (n < 1) n = 1; }
    return n;
}
/* a chunk of n rows has its layer i take it */
static int q38fx_ms_layer(Q38FlashChain *ch, Model *m, int i, int n) {
    if (!q38fx_ms_on() || ch->ms_bad || n <= Q38FX_DM_ROWS || !ch->dm_stage || !ch->dm_part[i] || ch->ls_n > 0 || !cc_fetch_ready()) return 0;
    CcBuf *tab = q38fx_dm_tab(ch, n);
    if (tab == ch->dm_tabd) return 0;
    if (tab == ch->dm_tabb)
        for (int j = 0; j < m->c.layers; j++) if (ch->dm_frn[j] > 0) return 0;   /* the staging carries framed layers' pools */
    return 1;
}
/* its buffers at the chain's rows: 0 a lost device; ms_bad where they did not fit */
static int q38fx_ms_ready(Q38FlashChain *ch, Model *m) {
    Cfg *c = &m->c; int E = c->experts, H = c->hidden;
    const size_t r = (size_t)ch->rows;
    if (!ch->ms_cnt) {
        ch->ms_cnt = calloc((size_t)E, sizeof(int)); ch->ms_cand = malloc((size_t)E * sizeof(int));
        ch->ms_mark = calloc((size_t)E, 1); ch->ms_slot = malloc((size_t)E * sizeof(void *));
    }
    int ok = ch->ms_cnt && ch->ms_cand && ch->ms_mark && ch->ms_slot && cc_dev_addr(ch->dm_stage) &&
             cc_reserve(&ch->ms_bounce, ch->dm_stage_size, CC_DOWN) && cc_reserve(&ch->ms_tab, (size_t)E * sizeof(CcExpert), CC_DEV) &&
             cc_reserve(&ch->ms_img, (size_t)E * sizeof(CcExpert), CC_UP) && cc_reserve(&ch->ms_y, r * H * sizeof(float), CC_DEV);
    if (!ok) {
        if (cc_lost()) return 0;
        fprintf(stderr, "[chain] qwen38: no room for Q38_MISS_STAGE's buffers; the host computes a prompt's missed experts\n");
        ch->ms_bad = 1;
    }
    return 1;
}
/* a RAM cache slot's expert into a place of the staging's layout (gate, up and down at 0, pg and
 * 2 pg), as the file has its rows */
static int q38fx_ms_copy(const Slot *s, char *dst, size_t pg, const int64_t eb[3]) {
    const Q38Weight *w[3] = {&s->gate, &s->up, &s->down};
    const size_t off[3] = {0, pg, 2 * pg};
    for (int k = 0; k < 3; k++) {
        if (!w[k]->data || w[k]->kind != Q38_WEIGHT_GGML) return 0;
        if (gq_r16_base(w[k]->gq_type) >= 0) {
            if ((int64_t)gq_row_bytes(gq_r16_base(w[k]->gq_type), w[k]->cols) * w[k]->rows != eb[k]) return 0;
            gq_r16_unpack(w[k]->gq_type, (uint8_t *)dst + off[k], (const uint8_t *)w[k]->data, w[k]->rows, w[k]->cols);
        } else {
            if ((int64_t)gq_row_bytes(w[k]->gq_type, w[k]->cols) * w[k]->rows != eb[k]) return 0;
            memcpy(dst + off[k], w[k]->data, (size_t)eb[k]);
        }
    }
    return 1;
}
/* layer i's nc candidates (ms_cand, their slots counted in ms_cnt, which it zeroes): those with
 * Q38_MISS_STAGE_MIN slots or more, the most routed first, as many as the staging holds, over the
 * bus into it, their entries in ms_img and ms_mark set (ms_n the experts, 0 none) */
static int q38fx_ms_load(Q38FlashChain *ch, Model *m, int i, int nc) {
    Cfg *c = &m->c; int E = c->experts;
    int *cnt = ch->ms_cnt, *cand = ch->ms_cand;
    ch->ms_n = 0;
    int64_t gb = 0, db = 0;
    size_t st = 0;
    int cap = 0;
    if (q38fx_pool_types(m, i, &gb, &db)) { st = q38fx_lstride(ch, i); cap = st ? (int)(ch->dm_stage_size / st) : 0; }
    if (cap > E) cap = E;
    if (cap < 1) { for (int q = 0; q < nc; q++) cnt[cand[q]] = 0; return 1; }
    const size_t pg = Q38FX_PAD(gb), span = 2 * pg + (size_t)db;
    const int64_t eb[3] = {gb, gq_row_bytes(qt_chain_up_type(i, -1), c->hidden) * c->inter, db};
    /* an expert's copy (1.45 to 2.09 MB at ~13 GB/s, and the host's copy into page-locked RAM) costs
     * about as much as six or seven of its slots on the host: those with fewer stay the host's */
    const int need = q38fx_ms_min();
    int kept = 0;
    for (int q = 0; q < nc; q++) { if (cnt[cand[q]] >= need) cand[kept++] = cand[q]; else cnt[cand[q]] = 0; }
    nc = kept;
    if (!nc) return 1;
    if (nc > cap)   /* the most routed first */
        for (int q = 0; q < cap; q++) {
            int best = q;
            for (int r = q + 1; r < nc; r++)
                if (cnt[cand[r]] > cnt[cand[best]] || (cnt[cand[r]] == cnt[cand[best]] && cand[r] < cand[best])) best = r;
            int t = cand[q]; cand[q] = cand[best]; cand[best] = t;
        }
    const int h = nc < cap ? nc : cap;
    for (int q = 0; q < nc; q++) cnt[cand[q]] = 0;
    double t0 = now_s();
    char *bh = (char *)cc_ptr(ch->ms_bounce);
    const char *dbase = (const char *)cc_dev_addr(ch->dm_stage);
    CcExpert *img = (CcExpert *)cc_ptr(ch->ms_img);
    Slot **sl = (Slot **)ch->ms_slot;
    const int wcap = m->cache[i].cap < 1 ? 1 : m->cache[i].cap;
    for (int j0 = 0; j0 < h; j0 += wcap) {   /* waves of the RAM cache's slots, each copied before the next recycles them */
        const int nw = h - j0 < wcap ? h - j0 : wcap;
        if (nw >= 2 && q38_expert_get_batch(m, i, cand + j0, nw, sl + j0)) {
            int bad = 0;
            #pragma omp parallel for schedule(dynamic, 1) reduction(|:bad)
            for (int j = j0; j < j0 + nw; j++) bad |= !q38fx_ms_copy(sl[j], bh + (size_t)j * st, pg, eb);
            if (bad) { fprintf(stderr, "[chain] qwen38: layer %d's missed experts are not in the file's block rows\n", i); return 0; }
        } else
            for (int j = j0; j < j0 + nw; j++)   /* one at a time: each copied before the next read can take its slot */
                if (!q38fx_ms_copy(q38_expert_get(m, i, cand[j]), bh + (size_t)j * st, pg, eb)) {
                    fprintf(stderr, "[chain] qwen38: layer %d's missed experts are not in the file's block rows\n", i);
                    return 0;
                }
        const CcFetch f = {bh + (size_t)j0 * st, (size_t)j0 * st, (size_t)(nw - 1) * st + span};
        if (!cc_fetch(ch->dm_stage, &f, 1)) return 0;
    }
    memset(img, 0, (size_t)E * sizeof *img);
    for (int j = 0; j < h; j++) {
        const char *g = dbase + (size_t)j * st;
        CcExpert *x = &img[cand[j]];
        x->g = g; x->u = g + pg; x->d = g + 2 * pg;
        ch->ms_mark[cand[j]] = 1;
    }
    __sync_synchronize();   /* the entries (mapped memory) before the card's copy of them */
    ch->ms_n = h; ch->ms_layers++; ch->ms_experts += (unsigned long long)h;
    ch->ms_bytes += (double)h * (double)st; ch->ms_copy_ms += (now_s() - t0) * 1e3;
    return 1;
}
/* layer i's missed slots (dm_dev 0) of a chunk of n rows: their experts over the bus into the
 * staging (q38fx_ms_load), the slots marked the card's */
static int q38fx_ms_stage(Q38FlashChain *ch, Model *m, int i, int n, const int *ids) {
    Cfg *c = &m->c; int E = c->experts, K = c->topk;
    int *cnt = ch->ms_cnt, *cand = ch->ms_cand, nc = 0;
    for (int a = 0; a < n * K; a++) {
        const int e = ids[a];
        if (!ch->dm_dev[a] && e >= 0 && e < E && cnt[e]++ == 0) cand[nc++] = e;
    }
    if (!q38fx_ms_load(ch, m, i, nc)) return 0;
    if (!ch->ms_n) return 1;
    unsigned long long left = 0, took = 0;
    for (int a = 0; a < n * K; a++) {
        const int e = ids[a];
        if (ch->dm_dev[a] || e < 0 || e >= E) continue;
        if (ch->ms_mark[e]) { ch->dm_dev[a] = 1; took++; } else left++;
    }
    for (int q = 0; q < ch->ms_n; q++) ch->ms_mark[cand[q]] = 0;
    ch->ms_slots += took; ch->ms_left += left;
    return 1;
}
/* Q38_LM_HYBRID: a layer-major segment's layer i, the routes of its nr rows (ids): the experts
 * neither the card nor the host pool holds over the bus once for every chunk of the segment
 * (q38fx_ms_load), ms_mark kept for the chunks' serves (q38fx_lmh_end clears it) */
static int q38fx_lmh_stage(Q38FlashChain *ch, Model *m, int i, int nr, const int *ids) {
    Cfg *c = &m->c; int E = c->experts, K = c->topk;
    const uint8_t *res = ch->dm_res + (size_t)i * E;
    int *cnt = ch->ms_cnt, *cand = ch->ms_cand, nc = 0;
    for (int a = 0; a < nr * K; a++) {
        const int e = ids[a];
        if (e >= 0 && e < E && !res[e] && cnt[e]++ == 0) cand[nc++] = e;
    }
    if (!q38fx_ms_load(ch, m, i, nc)) return 0;
    if (ch->ms_n) ch->lmh_layers++;
    return 1;
}
static void q38fx_lmh_end(Q38FlashChain *ch) {
    for (int q = 0; q < ch->ms_n; q++) ch->ms_mark[ch->ms_cand[q]] = 0;
    ch->ms_n = 0;
}
/* the card's call of the staged experts of layer i (q38fx_ms_stage's) into ms_y, once their copy landed: after the
 * layer's sum, in the layer's dm_hid, which that sum has read */
static int q38fx_ms_card(Q38FlashChain *ch, Model *m, int i, int n) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, io = i * ch->rows * K;
    const CcRegion r = {0, 0, (size_t)E * (sizeof(CcExpert) / 4)};
    CcMoe mp = {n, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 3, 0, 0, H, io, K, io, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
    if (ch->dm_fmt >= 100) q38_gg_moe_formats(i, &mp);
    return cc_fetch_wait() && cc_copy_regions(ch->ms_tab, ch->ms_img, &r, 1) &&
           cc_moe(ch->ms_tab, ch->mixed, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->ms_y, NULL, &mp) && cc_fetch_done();
}
static int g_q38fx_hs_abort;   /* the host-share thread's jobs given up (q38fx_hs_join) */
static int q38fx_dm_serve(Q38FlashChain *ch, Model *m, int i, int n, unsigned v) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk;
    volatile unsigned *dw = (volatile unsigned *)cc_ptr(ch->dm_dfl);
    double t0 = now_s();
    for (unsigned long spin = 0; *dw < v; spin++)
        if ((spin & 0xFFFFu) == 0 && (cc_lost() || __atomic_load_n(&g_q38fx_hs_abort, __ATOMIC_ACQUIRE) || now_s() - t0 > 60.0)) {
            fprintf(stderr, "[chain] qwen38: the device did not reach layer %d's routes in 60 s\n", i);
            return 0;
        }
    double t1 = now_s();
    const int *ids = (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K;
    const float *w = (const float *)cc_ptr(ch->dm_wd) + (size_t)i * ch->rows * K;
    const float *x = (const float *)cc_ptr(ch->mixd);
    if (ch->la) q38fx_la_idle(ch->la);             /* its reads of this layer done */
    if (q38fx_la_on() && ch->la_idsd) q38fx_la_step(ch, m, i, n, ids);   /* the next layer's read meanwhile */
    /* the slots the table lacks: the pool's (pool_cpu: their rows in the pool's cached RAM,
     * computed in place as vk_tier.c's hybrid steps do) and the true misses (the RAM cache) */
    const int pc = q38fx_pc_step(ch, n), big = n > Q38FX_DM_ROWS;   /* big: a prompt chunk's, by expert */
    if (n * K > ch->dm_dev_cap) {
        uint8_t *dd = realloc(ch->dm_dev, (size_t)n * K);
        if (!dd) { fprintf(stderr, "[chain] qwen38: no memory for layer %d's slots\n", i); return 0; }
        ch->dm_dev = dd; ch->dm_dev_cap = n * K;
    }
    if (big && ch->pg_cap < n * K) {
        int *pa2 = realloc(ch->pg_a, (size_t)n * K * sizeof(int)), *ps2 = pa2 ? realloc(ch->pg_pos, (size_t)n * K * sizeof(int)) : NULL;
        if (pa2) ch->pg_a = pa2;
        if (ps2) ch->pg_pos = ps2;
        if (!pa2 || !ps2) { fprintf(stderr, "[chain] qwen38: no memory for layer %d's slots\n", i); return 0; }
        ch->pg_cap = n * K;
    }
    int npc = 0, nmiss = 0, pa_d[Q38FX_DM_ROWS * 32], *pa = big ? ch->pg_a : pa_d;
    const int pmax = big ? n * K : Q38FX_DM_ROWS * 32;
    const uint8_t *lsm = ch->ls_i == i ? ch->ls_mark : NULL;   /* a lane chunk's experts staged for the card (q38fx_lane_stage) */
    for (int a = 0; a < n * K; a++) {
        int e = ids[a]; const uint8_t r = e < 0 || e >= E ? 1 : lsm && lsm[e] ? 1 : ch->dm_res[(size_t)i * E + e];
        const int pool = pc && r >= 2 && npc < pmax;
        ch->dm_dev[a] = (uint8_t)(r && !(pc && r >= 2 && !pool) ? 1 : 0);   /* the grouped path's: a miss, or a pooled slot past pa */
        if (pool) pa[npc++] = a;
        if (!ch->dm_dev[a]) nmiss++;
        if (!ch->dm_dev[a] || pool) ch->dm_pairs++;
    }
    if (big && ch->ms_want && nmiss) {   /* Q38_MISS_STAGE: the missed experts the staging holds go to the card */
        if (!q38fx_ms_stage(ch, m, i, n, ids)) return 0;
        if (ch->ms_n) { const int was = nmiss; nmiss = 0; for (int a = 0; a < n * K; a++) nmiss += !ch->dm_dev[a]; ch->dm_pairs -= (unsigned long long)(was - nmiss); }
    } else if (big && ch->ms_seg && ch->ms_n && nmiss) {   /* Q38_LM_HYBRID: the segment's staged experts (q38fx_lmh_stage) */
        int took = 0;
        for (int a = 0; a < n * K; a++) {
            const int e = ids[a];
            if (!ch->dm_dev[a] && e >= 0 && e < E && ch->ms_mark[e]) { ch->dm_dev[a] = 1; took++; }
        }
        ch->ms_slots += (unsigned long long)took; ch->ms_left += (unsigned long long)(nmiss - took);
        ch->dm_pairs -= (unsigned long long)took; nmiss -= took;
    }
    if (!npc && !nmiss && q38fx_dm_skips(ch, n, 0)) { ch->dm_skip++; ch->dm_spin_ms += (t1 - t0) * 1e3; return 1; }   /* the device went on */
    if (nmiss && !q38_moe_decode_grouped(m, &m->L[i], i, x, n, ch->host_routed, NULL, 1, 0, ids, w, ch->dm_dev)) {
        fprintf(stderr, "[chain] qwen38: the host's step refused layer %d's experts\n", i);
        return 0;
    }
    if (!nmiss) memset(ch->host_routed, 0, (size_t)n * H * sizeof(float));
    if (npc && big) {   /* a prompt chunk's, by expert */
        if (!q38fx_serve_groups(ch, m, i, n, ids, w, x, pa, npc)) return 0;
    } else if (npc) {
        double tp = now_s();
        int fg, fd;
        if (!qt_chain_layer_format(i, &fg, &fd) || fg < 100 || fd < 100) {
            fprintf(stderr, "[chain] qwen38: layer %d's pooled experts have no block types for the CPU\n", i);
            return 0;
        }
        const int I = c->inter, tg = fg - 100, td = fd - 100;
        if (ch->pc_cap < npc) {
            free(ch->pc_gu); free(ch->pc_hh); free(ch->pc_dn);
            ch->pc_gu = malloc((size_t)npc * 2 * I * sizeof(float)); ch->pc_hh = malloc((size_t)npc * I * sizeof(float));
            ch->pc_dn = malloc((size_t)npc * H * sizeof(float));
            ch->pc_cap = ch->pc_gu && ch->pc_hh && ch->pc_dn ? npc : 0;
            if (!ch->pc_cap) { fprintf(stderr, "[chain] qwen38: no memory for the CPU's pool slots\n"); return 0; }
        }
        const uint8_t *gp[Q38FX_DM_ROWS * 32]; const float *xp[Q38FX_DM_ROWS * 32];
        for (int p = 0; p < npc; p++) {
            const int a = pa[p]; const char *g = q38fx_pool_host(ch, i * E + ids[a]);
            if (!g) { fprintf(stderr, "[chain] qwen38: layer %d's expert %d has no place in the host pool\n", i, ids[a]); return 0; }
            gp[p] = (const uint8_t *)g; xp[p] = x + (size_t)(a / K) * H;
        }
        if (!q38fx_pool_pairs(gp, xp, npc, H, I, tg, qt_chain_up_type(i, tg), td, ch->pc_gu, ch->pc_hh, ch->pc_dn)) {
            fprintf(stderr, "[chain] qwen38: the CPU's pool slots of layer %d failed\n", i);
            return 0;
        }
        for (int p = 0; p < npc; p++) {   /* after the misses, in rank order within a row */
            const int a = pa[p]; float *ys = ch->host_routed + (size_t)(a / K) * H; const float *o = ch->pc_dn + (size_t)p * H, wv = w[a];
            for (int d = 0; d < H; d++) ys[d] += wv * o[d];
        }
        ch->pc_pairs += (unsigned long long)npc; ch->pc_ms += (now_s() - tp) * 1e3;
    }
    memcpy(cc_ptr(ch->dm_hy), ch->host_routed, (size_t)n * H * sizeof(float));
    __sync_synchronize();   /* the rows (write-combined memory) before the word */
    if (!cc_host_word_skip(v, "qwen38")) ((volatile unsigned *)cc_ptr(ch->dm_hfl))[0] = v;
    __sync_synchronize();
    double t2 = now_s();
    ch->dm_hyb++; ch->dm_spin_ms += (t1 - t0) * 1e3; ch->dm_host_ms += (t2 - t1) * 1e3; ch->host_ms += (t2 - t1) * 1e3;
    return 1;
}

/* The host share of a layer.
 *
 * The recording thread can issue more device work while the pool threads
 * run selected experts on the CPU. The frame and the workers hand off the
 * input rows, routes and results through the layer's buffers. */

/* ---- the pool's server: a decode step's pooled slots on threads of their own ----------
 * A decode step's hybrid layer had the recording thread, once it had recorded the layer
 * after, spin for the layer's routes and then wake OpenMP's team for its few pooled slots (a
 * sleeping team's wake, three barriers): 83-89 us a slot of 1.44 MiB on an i5-13500's six
 * performance cores, the device waiting on it. The server's threads take a step's hybrid
 * layers as jobs the recording thread posts (q38fx_srv_post): each waits for the device's
 * word itself, takes the gate and up rows eight at a time, then (once every gate and up row
 * is in) the down rows eight at a time for every slot, and writes those rows' sums where the
 * device reads them; the thread that ends the last writes the host's word. They spin only
 * while a forward is in flight (q38fx_srv_open to q38fx_srv_close) and sleep between
 * forwards. Each slot's bits are q38fx_pool_pairs's: the same activations, the same eight-row
 * kernels, a row's slots added in rank order from zero (q38fx_dm_serve's sum).
 * A forward takes it with at most Q38FX_DM_ROWS rows when no layer can miss (every expert on
 * the card or in the pool: the RAM cache's path stays the recording thread's).
 * COLI_CUDA_CHAIN_SERVE_THREADS: its threads (q38fx_srv_threads; 0: the recording thread
 * serves as before). With 16 an i5-13500 took 64-68 us a slot, with 20 105. */
#include <pthread.h>
#define Q38FX_SRV_MAX 64                     /* threads at most */
#define Q38FX_SRV_RING 64                    /* a forward's jobs at most (its hybrid layers) */
#define Q38FX_SRV_SLOTS (Q38FX_DM_ROWS * 32)
#define Q38FX_SRV_GU 2                       /* gate/up chunks of eight rows a claim */
#define Q38FX_SRV_DN 4                       /* down chunks a claim */
typedef struct {
    int layer, n, tg, td; unsigned v;
    const int *ids; const float *w;          /* the layer's routes */
    const uint8_t *res;                      /* the layer's experts: 2 or more in the pool */
    int cgu, gud, cdn, dnd;                  /* claims and the chunks done */
    int xs[Q38FX_DM_ROWS];                   /* a row's activation: 0 not made, 1 being made, 2 made (3 failed) */
    int gs[Q38FX_SRV_SLOTS], hs[Q38FX_SRV_SLOTS];   /* a group's input rows and its SwiGLU rows, the same states */
    long long t0;                            /* ns: the device's word first seen */
    int skip, gone;                          /* skip: the device goes on where the job has no slot (q38fx_dm_skips); gone: counted so */
} Q38FXJob;
typedef struct Q38FXSrv Q38FXSrv;
typedef const uint8_t *(*Q38FXWhere)(void *ctx, int k);
struct Q38FXSrv {
    int nt, H, I, K, E;
    pthread_t th[Q38FX_SRV_MAX]; int started;
    struct Q38FXSrvArg { Q38FXSrv *sv; int me; } arg[Q38FX_SRV_MAX];
    pthread_mutex_t mx; pthread_cond_t cv;
    int open, quit, abort_, err;
    unsigned posted, seen[Q38FX_SRV_MAX];    /* jobs posted; each thread's next job */
    Q38FXJob job[Q38FX_SRV_RING];
    const volatile unsigned *dfl; volatile unsigned *hfl;   /* the device's word, the host's */
    const float *x; float *out;              /* the input rows, the rows the device reads */
    Q38FXWhere where; void *ctx;             /* an expert's place in the pool */
    float *gu, *hh;                          /* [SLOTS][2I], [SLOTS][I]: a slot's at its place in group order */
    gq_act ax[Q38FX_DM_ROWS];                /* a row's input */
    gq_act gx[Q38FX_SRV_SLOTS], ah[Q38FX_SRV_SLOTS];   /* a group's input rows, its SwiGLU rows */
    unsigned long long jobs, slots, groups, ns;   /* books (the last thread of a job) */
    unsigned long long skips;                /* jobs without a slot the device did not wait for */
};
static inline void q38fx_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}
static long long q38fx_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}
#define Q38FX_LD(p) __atomic_load_n(p, __ATOMIC_ACQUIRE)
#define Q38FX_ST(p, v) __atomic_store_n(p, v, __ATOMIC_RELEASE)
#define Q38FX_ADD(p, v) __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL)
/* an activation made once a job, by the first thread to need it */
static int q38fx_srv_act(int *st, gq_act *a, const float *x, int I) {
    int z = 0;
    if (__atomic_compare_exchange_n(st, &z, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        const int bad = gq_act_set(a, x, 1, I) != 0;
        Q38FX_ST(st, bad ? 3 : 2);
        return !bad;
    }
    int s;
    while ((s = Q38FX_LD(st)) == 1) q38fx_relax();
    return s == 2;
}
static void q38fx_srv_fail(Q38FXSrv *sv, Q38FXJob *J, const char *why) {
    if (!__atomic_exchange_n(&sv->err, 1, __ATOMIC_ACQ_REL))
        fprintf(stderr, "[chain] qwen38: the pool's server: %s (layer %d)\n", why, J->layer);
    Q38FX_ST(&sv->abort_, 1);
    __sync_synchronize();
    *sv->hfl = J->v;   /* the device goes on; the forward is the CPU's again (q38fx_srv_close) */
    __sync_synchronize();
}
/* a group's input rows: its slots' rows' activations copied (each made once a job, q38fx_srv_act) */
static int q38fx_srv_gact(Q38FXSrv *sv, Q38FXJob *J, int q, const int *mem, int g, int K) {
    int z = 0;
    if (__atomic_compare_exchange_n(&J->gs[q], &z, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        gq_act *d = &sv->gx[q];
        int bad = 0;
        const int H = sv->H;
        d->S = g; d->I = H;
        for (int r = 0; r < g && !bad; r++) {
            const int s = mem[r] / K;
            if (!q38fx_srv_act(&J->xs[s], &sv->ax[s], sv->x + (size_t)s * H, H)) { bad = 1; break; }
            const gq_act *a = &sv->ax[s];
            memcpy(d->q + (int64_t)r * H, a->q, (size_t)H);
            memcpy(d->d + (int64_t)r * (H / 32), a->d, (size_t)(H / 32) * sizeof(float));
            memcpy(d->s + (int64_t)r * (H / 16), a->s, (size_t)(H / 16) * sizeof(int32_t));
            memcpy(d->l4 + (int64_t)r * (H / 4), a->l4, (size_t)(H / 4) * sizeof(int32_t));
        }
        Q38FX_ST(&J->gs[q], bad ? 3 : 2);
        return !bad;
    }
    int st;
    while ((st = Q38FX_LD(&J->gs[q])) == 1) q38fx_relax();
    return st == 2;
}
static void q38fx_srv_job(Q38FXSrv *sv, Q38FXJob *J) {
    const int H = sv->H, I = sv->I, K = sv->K, E = sv->E, n = J->n, tg = J->tg, tu = qt_chain_up_type(J->layer, tg), td = J->td;
    if (Q38FX_LD(&sv->abort_)) return;
    long long tw = 0;
    for (unsigned long spin = 0; *sv->dfl < J->v; spin++) {
        q38fx_relax();
        if ((spin & 0xFFFu) == 0) {
            if (Q38FX_LD(&sv->abort_)) return;
            long long t = q38fx_ns();
            if (!tw) tw = t;
            else if (t - tw > 60000000000LL) { q38fx_srv_fail(sv, J, "the device did not reach the routes in 60 s"); return; }
        }
    }
    long long z = 0, t0 = q38fx_ns();
    __atomic_compare_exchange_n(&J->t0, &z, t0, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    /* the pooled slots in rank order, and their groups (every thread the same): a verify's slots
     * of one expert, up to GQ_FUSED_ROWS of them in rank order, go through its matrices together
     * (gq_rows_f8 on up to that many rows gives each the bits of its row alone); a decode step's
     * slot is a group of its own */
    int pa[Q38FX_SRV_SLOTS], np = 0, ge[Q38FX_SRV_SLOTS], gn[Q38FX_SRV_SLOTS], g0[Q38FX_SRV_SLOTS + 1], at[Q38FX_SRV_SLOTS], ng = 0;
    const uint8_t *gp[Q38FX_SRV_SLOTS];
    int mem[Q38FX_SRV_SLOTS];   /* the groups' slots, group after group */
    for (int a = 0; a < n * K; a++) {
        const int e = J->ids[a];
        if (e < 0 || e >= E || J->res[e] < 2) continue;
        int q = -1;
        for (int t = 0; t < ng && n > 1; t++) if (ge[t] == e && gn[t] < GQ_FUSED_ROWS) { q = t; break; }
        if (q < 0) {
            if (!(gp[ng] = sv->where(sv->ctx, J->layer * E + e))) { q38fx_srv_fail(sv, J, "an expert without a place in the pool"); return; }
            q = ng++; ge[q] = e; gn[q] = 0;
        }
        at[np] = q * 8 + gn[q]++;   /* group and place in it, resolved to a slot's row below */
        pa[np++] = a;
    }
    g0[0] = 0;
    for (int q = 0; q < ng; q++) g0[q + 1] = g0[q] + gn[q];
    for (int p = 0; p < np; p++) { const int q = at[p] / 8, r = at[p] % 8; at[p] = g0[q] + r; mem[at[p]] = pa[p]; }
    if (!np && J->skip) {   /* the device went on without the host's word: nothing to write (a later job's rows may be there) */
        if (!__atomic_exchange_n(&J->gone, 1, __ATOMIC_ACQ_REL)) Q38FX_ADD(&sv->skips, 1ULL);
        return;
    }
    const int64_t rg = gq_row_bytes(tg, H), ru = gq_row_bytes(tu, H), rd = gq_row_bytes(td, I);
    const size_t pg = Q38FX_PAD(rg * I);
    const int cgu = (2 * I + 7) / 8, ngu = ng * cgu, cdn = (H + 7) / 8, f8g = gq_f8_ok(tg, H) && gq_f8_ok(tu, H), f8d = gq_f8_ok(td, I);
    /* gate and up, eight rows a chunk of a group */
    for (;;) {
        int c = Q38FX_ADD(&J->cgu, Q38FX_SRV_GU), c1 = c + Q38FX_SRV_GU < ngu ? c + Q38FX_SRV_GU : ngu, c0 = c;
        if (c >= ngu) break;
        for (; c < c1; c++) {
            const int q = c / cgu, o0 = (c % cgu) * 8, o1 = o0 + 8 < 2 * I ? o0 + 8 : 2 * I;
            if (!q38fx_srv_gact(sv, J, q, mem + g0[q], gn[q], K)) { q38fx_srv_fail(sv, J, "no memory for an activation"); return; }
            float *y = sv->gu + (size_t)g0[q] * 2 * I;
            if (o1 - o0 == 8 && (o1 <= I || o0 >= I) && f8g) {
                const uint8_t *m = o0 < I ? gp[q] : gp[q] + pg; const int oo = o0 < I ? o0 : o0 - I;
                gq_rows_f8(y + o0, 2 * I, &sv->gx[q], m + (int64_t)oo * (o0 < I ? rg : ru), o0 < I ? rg : ru, o0 < I ? tg : tu, H, 8);
                continue;
            }
            for (int o = o0; o < o1; o++) {
                const uint8_t *m = o < I ? gp[q] : gp[q] + pg; const int oo = o < I ? o : o - I;
                gq_row_all(y + o, 2 * I, &sv->gx[q], m + (int64_t)oo * (o < I ? rg : ru), o < I ? tg : tu, H);
            }
        }
        Q38FX_ADD(&J->gud, c1 - c0);
    }
    while (Q38FX_LD(&J->gud) < ngu) { q38fx_relax(); if (Q38FX_LD(&sv->abort_)) return; }
    /* each group's SwiGLU rows and their activation, by whoever comes first */
    for (int q = 0; q < ng; q++) {
        int st = 0;
        if (!__atomic_compare_exchange_n(&J->hs[q], &st, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) continue;
        for (int r = g0[q]; r < g0[q + 1]; r++) {
            const float *gg = sv->gu + (size_t)r * 2 * I, *uu = gg + I; float *h = sv->hh + (size_t)r * I;
            for (int o = 0; o < I; o++) h[o] = gg[o] / (1.f + expf(-gg[o])) * uu[o];
        }
        Q38FX_ST(&J->hs[q], gq_act_set(&sv->ah[q], sv->hh + (size_t)g0[q] * I, gn[q], I) ? 3 : 2);
    }
    for (int q = 0; q < ng; q++) {
        int st;
        while ((st = Q38FX_LD(&J->hs[q])) == 1) q38fx_relax();
        if (st != 2) { q38fx_srv_fail(sv, J, "no memory for an activation"); return; }
    }
    /* down, eight rows a chunk for every group, and those rows' sums: a row's slots in rank order from zero */
    float dl[Q38FX_SRV_SLOTS * 8];
    for (;;) {
        int c = Q38FX_ADD(&J->cdn, Q38FX_SRV_DN), c1 = c + Q38FX_SRV_DN < cdn ? c + Q38FX_SRV_DN : cdn, c0 = c;
        if (c >= cdn) break;
        for (; c < c1; c++) {
            const int o0 = c * 8, o1 = o0 + 8 < H ? o0 + 8 : H, w8 = o1 - o0;
            for (int q = 0; q < ng; q++) {
                const uint8_t *m = gp[q] + 2 * pg;
                if (w8 == 8 && f8d) { gq_rows_f8(dl + g0[q] * 8, 8, &sv->ah[q], m + (int64_t)o0 * rd, rd, td, I, 8); continue; }
                for (int o = o0; o < o1; o++) gq_row_all(dl + g0[q] * 8 + (o - o0), 8, &sv->ah[q], m + (int64_t)o * rd, td, I);
            }
            float ys[Q38FX_DM_ROWS][8];
            memset(ys, 0, sizeof ys);
            for (int p = 0; p < np; p++) {
                const float wv = J->w[pa[p]]; float *y = ys[pa[p] / K]; const float *o = dl + at[p] * 8;
                for (int d = 0; d < w8; d++) y[d] += wv * o[d];
            }
            for (int s = 0; s < n; s++) memcpy(sv->out + (size_t)s * H + o0, ys[s], (size_t)w8 * sizeof(float));
        }
        __sync_synchronize();   /* the rows (write-combined memory) out before they count */
        if (Q38FX_ADD(&J->dnd, c1 - c0) + (c1 - c0) == cdn) {   /* the last: the host's word */
            if (!cc_host_word_skip(J->v, "qwen38")) *sv->hfl = J->v;
            __sync_synchronize();
            Q38FX_ADD(&sv->jobs, 1ULL);
            if (np) {
                Q38FX_ADD(&sv->slots, (unsigned long long)np);
                Q38FX_ADD(&sv->groups, (unsigned long long)ng);
                Q38FX_ADD(&sv->ns, (unsigned long long)(q38fx_ns() - Q38FX_LD(&J->t0)));
            }
        }
    }
}
static void *q38fx_srv_main(void *p) {
    struct Q38FXSrvArg *a = (struct Q38FXSrvArg *)p; Q38FXSrv *sv = a->sv;
    unsigned next = 0;   /* from the first job: a thread may start after it was posted */
    for (;;) {
        if (next < Q38FX_LD(&sv->posted)) {
            q38fx_srv_job(sv, &sv->job[next % Q38FX_SRV_RING]);
            Q38FX_ST(&sv->seen[a->me], ++next);
            continue;
        }
        if (Q38FX_LD(&sv->quit)) break;
        if (Q38FX_LD(&sv->open)) { q38fx_relax(); continue; }
        pthread_mutex_lock(&sv->mx);
        while (!sv->open && !sv->quit && next >= Q38FX_LD(&sv->posted)) pthread_cond_wait(&sv->cv, &sv->mx);
        pthread_mutex_unlock(&sv->mx);
    }
    return NULL;
}
/* nt threads for experts of H by I, K slots a row, E a layer; NULL where it cannot */
static void q38fx_srv_stop(Q38FXSrv *sv);
static void q38fx_srv_free(Q38FXSrv *sv) {
    for (int s = 0; s < Q38FX_DM_ROWS; s++) gq_act_free(&sv->ax[s]);
    for (int p = 0; p < Q38FX_SRV_SLOTS; p++) { gq_act_free(&sv->gx[p]); gq_act_free(&sv->ah[p]); }
    free(sv->gu); free(sv->hh); free(sv);
}
static Q38FXSrv *q38fx_srv_start(int nt, int H, int I, int K, int E, Q38FXWhere where, void *ctx) {
    if (nt <= 0 || K > 32) return NULL;
    if (nt > Q38FX_SRV_MAX) nt = Q38FX_SRV_MAX;
    Q38FXSrv *sv = (Q38FXSrv *)calloc(1, sizeof *sv);
    if (!sv) return NULL;
    sv->nt = nt; sv->H = H; sv->I = I; sv->K = K; sv->E = E; sv->where = where; sv->ctx = ctx;
    sv->gu = (float *)malloc((size_t)Q38FX_SRV_SLOTS * 2 * I * sizeof(float));
    sv->hh = (float *)malloc((size_t)Q38FX_SRV_SLOTS * I * sizeof(float));
    int ok = sv->gu && sv->hh;
    /* the activations' room before the forwards (no allocation while the device waits) */
    float *zx = ok ? (float *)calloc((size_t)GQ_FUSED_ROWS * (H > I ? H : I), sizeof(float)) : NULL;
    ok = ok && zx;
    for (int s = 0; s < Q38FX_DM_ROWS && ok; s++) ok = gq_act_set(&sv->ax[s], zx, 1, H) == 0;
    for (int p = 0; p < Q38FX_SRV_SLOTS && ok; p++)
        ok = gq_act_set(&sv->gx[p], zx, GQ_FUSED_ROWS, H) == 0 && gq_act_set(&sv->ah[p], zx, GQ_FUSED_ROWS, I) == 0;
    free(zx);
    if (ok) { pthread_mutex_init(&sv->mx, NULL); pthread_cond_init(&sv->cv, NULL); }
    for (int t = 0; t < nt && ok; t++) {
        sv->arg[t] = (struct Q38FXSrvArg){sv, t};
        if (pthread_create(&sv->th[t], NULL, q38fx_srv_main, &sv->arg[t]) != 0) break;
        sv->started++;
    }
    if (!ok || sv->started < nt) {
        if (ok) q38fx_srv_stop(sv);
        else q38fx_srv_free(sv);
        return NULL;
    }
    return sv;
}
static void q38fx_srv_stop(Q38FXSrv *sv) {
    if (!sv) return;
    pthread_mutex_lock(&sv->mx); Q38FX_ST(&sv->quit, 1); pthread_cond_broadcast(&sv->cv); pthread_mutex_unlock(&sv->mx);
    for (int t = 0; t < sv->started; t++) pthread_join(sv->th[t], NULL);
    pthread_mutex_destroy(&sv->mx); pthread_cond_destroy(&sv->cv);
    q38fx_srv_free(sv);
}
/* a forward's jobs read these (the same buffers every layer) */
static void q38fx_srv_open(Q38FXSrv *sv, const volatile unsigned *dfl, volatile unsigned *hfl, const float *x, float *out) {
    sv->dfl = dfl; sv->hfl = hfl; sv->x = x; sv->out = out;
    Q38FX_ST(&sv->abort_, 0); Q38FX_ST(&sv->err, 0);
    pthread_mutex_lock(&sv->mx); Q38FX_ST(&sv->open, 1); pthread_cond_broadcast(&sv->cv); pthread_mutex_unlock(&sv->mx);
}
/* layer's pooled slots of a step of n rows, once the device's word reaches v (res: the layer's
 * experts, 2 or more where the pool holds them) */
static void q38fx_srv_post(Q38FXSrv *sv, int layer, int n, unsigned v, int tg, int td, const int *ids, const float *w,
                           const uint8_t *res, int skip) {
    unsigned k = sv->posted;
    Q38FXJob *J = &sv->job[k % Q38FX_SRV_RING];
    memset(J, 0, sizeof *J);
    J->layer = layer; J->n = n; J->v = v; J->tg = tg; J->td = td; J->ids = ids; J->w = w; J->res = res; J->skip = skip;
    Q38FX_ST(&sv->posted, k + 1);
}
/* the forward's end: every thread past every job (ok 0: they skip what is left and the host's
 * word goes to vmax, the highest the frame waits for, so a device still running waits for
 * nothing); 0 when a job failed */
static int q38fx_srv_close(Q38FXSrv *sv, int ok, unsigned vmax) {
    const unsigned k = Q38FX_LD(&sv->posted);
    if (!ok) { Q38FX_ST(&sv->abort_, 1); __sync_synchronize(); *sv->hfl = vmax; __sync_synchronize(); }
    long long t0 = q38fx_ns();
    for (int t = 0; t < sv->started; t++)
        for (unsigned long spin = 0; Q38FX_LD(&sv->seen[t]) < k; spin++) {
            q38fx_relax();
            if ((spin & 0xFFFu) == 0 && q38fx_ns() - t0 > 60000000000LL) {
                fprintf(stderr, "[chain] qwen38: the pool's server: a thread did not end its jobs in 60 s\n");
                Q38FX_ST(&sv->err, 1);
                break;
            }
        }
    Q38FX_ST(&sv->open, 0);
    return !Q38FX_LD(&sv->err);
}
/* ---- the host-share thread: a decode step's hybrid layers' host shares off the recording thread ----
 * A decode step's hybrid layer has the device wait (cc_wait_host) for the host's word, which the host
 * writes once it has computed the slots the card lacks (q38fx_dm_serve). The recording thread served
 * that share only once it had recorded the layer after, so every CUDA runtime call of that layer
 * stood between the device's wait and the word. A call that waits for the stream parked in that wait
 * (a launch past the driver's queue, a synchronization, a free, or a driver call that waits for the
 * context's lock while another program uses the card under WDDM) then waited for a device that
 * waited for it: at COLI_CUDA_HOST_WAIT_S (30 s) the device went on without the host's rows, the
 * chain was lost on a card that was fine and the CPU computed from there. Now q38fx_dm_route hands
 * each share, in order, to one thread of its own right after the layer's signal, before any later
 * call of the recording (the pool's server takes its jobs at the same point); nothing of a decode
 * step is served on the recording thread while it is on. The share's work is the same function;
 * it makes no chain op but reading its buffers, the recording thread makes no expert call while a
 * job runs, and the tier's notes take the tier's own lock. The recording thread joins the thread
 * before the frame's results (q38fx_hs_join), and a lost frame gives the jobs up and lets the device
 * go (q38fx_hs_lost). The thread starts with the first share handed to it: a model whose experts are
 * all on the card never starts it. COLI_CUDA_CHAIN_HOST_THREAD=0: the recording thread serves each
 * share once it has recorded the layer after, as before. */
typedef struct {
    Q38FlashChain *ch[Q38FX_SRV_RING]; Model *m[Q38FX_SRV_RING];
    int li[Q38FX_SRV_RING], ln[Q38FX_SRV_RING]; unsigned lv[Q38FX_SRV_RING];
    unsigned posted, done; int err;
    pthread_mutex_t mx; pthread_cond_t cv; pthread_t th;
} Q38FXHs;
static Q38FXHs g_q38fx_hs;
static int g_q38fx_hs_state;   /* 0 not read, 2 on but not started (no share yet), 1 running, -1 off */
static void *q38fx_hs_main(void *arg) {
    Q38FXHs *h = (Q38FXHs *)arg;
    for (;;) {
        const unsigned d = Q38FX_LD(&h->done);
        for (unsigned long spin = 0; Q38FX_LD(&h->posted) == d; spin++) {
            if (spin < (1u << 18)) { q38fx_relax(); continue; }   /* a decode step's next layer comes within microseconds */
            pthread_mutex_lock(&h->mx);
            while (Q38FX_LD(&h->posted) == d) pthread_cond_wait(&h->cv, &h->mx);
            pthread_mutex_unlock(&h->mx);
            break;
        }
        const unsigned k = d % Q38FX_SRV_RING;
        Q38FlashChain *ch = h->ch[k];
        const int ok = !Q38FX_LD(&h->err) && !Q38FX_LD(&g_q38fx_hs_abort) && q38fx_dm_serve(ch, h->m[k], h->li[k], h->ln[k], h->lv[k]);
        if (!ok) {   /* the device is not left waiting for this word: the chain is lost at the join */
            Q38FX_ST(&h->err, 1);
            __sync_synchronize(); ((volatile unsigned *)cc_ptr(ch->dm_hfl))[0] = h->lv[k]; __sync_synchronize();
        }
        Q38FX_ST(&h->done, d + 1);
    }
    return NULL;
}
/* a step of n rows hands its shares to the thread (COLI_CUDA_CHAIN_HOST_THREAD read once) */
static int q38fx_hs_on(Q38FlashChain *ch, int n) {
    if (n > Q38FX_DM_ROWS || !ch->dm_on) return 0;
    if (g_q38fx_hs_state == 0) {
        const char *e = getenv("COLI_CUDA_CHAIN_HOST_THREAD");
        g_q38fx_hs_state = e && *e == '0' ? -1 : 2;
    }
    return g_q38fx_hs_state > 0;
}
/* the thread, started for the first share handed to it: none where every expert is on the card.
 * 0: it did not start, the recording thread serves */
static int q38fx_hs_up(void) {
    if (g_q38fx_hs_state == 2) {
        g_q38fx_hs_state = -1;
        pthread_mutex_init(&g_q38fx_hs.mx, NULL); pthread_cond_init(&g_q38fx_hs.cv, NULL);
        if (!pthread_create(&g_q38fx_hs.th, NULL, q38fx_hs_main, &g_q38fx_hs)) { pthread_detach(g_q38fx_hs.th); g_q38fx_hs_state = 1; }
        fprintf(stderr, "[chain] qwen38: a decode step's host shares on %s (COLI_CUDA_CHAIN_HOST_THREAD=0: the recording thread's)\n",
                g_q38fx_hs_state == 1 ? "a thread of their own" : "the recording thread (its thread did not start)");
    }
    return g_q38fx_hs_state == 1;
}
/* 0: not taken (the thread did not start), the caller serves */
static int q38fx_hs_post(Q38FlashChain *ch, Model *m, int i, int n, unsigned v) {
    if (!q38fx_hs_up()) return 0;
    Q38FXHs *h = &g_q38fx_hs;
    const unsigned p = h->posted;
    while (p - Q38FX_LD(&h->done) >= Q38FX_SRV_RING) q38fx_relax();   /* a forward posts at most its layers */
    const unsigned k = p % Q38FX_SRV_RING;
    h->ch[k] = ch; h->m[k] = m; h->li[k] = i; h->ln[k] = n; h->lv[k] = v;
    Q38FX_ST(&h->posted, p + 1);
    pthread_mutex_lock(&h->mx); pthread_cond_signal(&h->cv); pthread_mutex_unlock(&h->mx);
    return 1;
}
/* every posted share done; fail: give the rest up (their words written, the device let go). 0: a
 * share failed, the chain is lost */
static int q38fx_hs_join(int fail) {
    Q38FXHs *h = &g_q38fx_hs;
    if (g_q38fx_hs_state != 1) return 1;
    if (fail) Q38FX_ST(&g_q38fx_hs_abort, 1);
    const unsigned p = Q38FX_LD(&h->posted);
    const long long t0 = q38fx_ns();
    for (unsigned long spin = 0; Q38FX_LD(&h->done) != p; spin++) {
        q38fx_relax();
        if ((spin & 0xFFFFu) == 0 && q38fx_ns() - t0 > 90000000000LL) {
            fprintf(stderr, "[chain] qwen38: the host-share thread did not end its jobs in 90 s\n");
            Q38FX_ST(&g_q38fx_hs_abort, 1);
            return 0;   /* the thread keeps its jobs: the chain is lost and this thread posts no more */
        }
    }
    const int ok = !Q38FX_LD(&h->err);
    Q38FX_ST(&h->err, 0); Q38FX_ST(&g_q38fx_hs_abort, 0);
    return ok;
}
/* a lost frame (q38fx_forward's lost path, before its cc_finish): jobs still out given up, and the
 * device let go past every word the frame recorded */
static void q38fx_hs_lost(Q38FlashChain *ch) {
    if (g_q38fx_hs_state == 1 && Q38FX_LD(&g_q38fx_hs.done) != Q38FX_LD(&g_q38fx_hs.posted)) {
        (void)q38fx_hs_join(1);
        __sync_synchronize(); ((volatile unsigned *)cc_ptr(ch->dm_hfl))[0] = ch->dm_seq; __sync_synchronize();
    }
}
/* a framed layer i of a step of n rows (q38fx_forward): q38fx_dm_layer, its share handed over at the
 * signal where sv or hs take it (*hs_used: the thread has one); else the hybrid layer before's share
 * (*pend_i, *pend_v) served now, this layer recorded, and this layer's left for the next */
static int q38fx_dm_step(Q38FlashChain *ch, Model *m, Layer *l, int i, int n, Q38FXSrv *sv, int hs, int *pend_i, unsigned *pend_v,
                         int *hs_used) {
    unsigned v = 0; int posted = 0;
    int ok = q38fx_dm_layer(ch, m, l, i, n, &v, sv, hs, &posted);
    if (posted == 2) *hs_used = 1;
    if (ok && *pend_v) ok = q38fx_dm_serve(ch, m, *pend_i, n, *pend_v);
    *pend_i = i; *pend_v = v;
    return ok;
}
/* the chain's side of the server: an expert's place in the pool, the forwards that take it, the books */
static const uint8_t *q38fx_srv_where(void *ctx, int k) {
    Q38FlashChain *ch = (Q38FlashChain *)ctx;
    if (ch->hd_base && k >= ch->hd_k0) return ch->hd_base + (size_t)(k - ch->hd_k0) * ch->hd_stride;   /* the MTP head's */
    return (const uint8_t *)q38fx_pool_host(ch, k);
}
/* COLI_CUDA_CHAIN_SERVE_THREADS, else the logical CPUs (no more than a container's CPU quota
 * lets run, coli_cpu_budget) less four (the recording thread, the
 * driver's, the system's), at most 16, none below two: on an i5-13500 (20 logical CPUs) a decode
 * after a 452-token prompt took 49.7-50.2 tok/s on the recording thread, 52.4-52.7 with 12
 * threads, 52.3-52.9 with 16 and 46.1-46.9 with 20 */
static int q38fx_srv_threads(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_SERVE_THREADS");
    if (e && *e) return atoi(e) > 0 ? atoi(e) : 0;
#ifdef _OPENMP
    const int n = coli_cpu_budget() - 4;
    return n < 2 ? 0 : n > 16 ? 16 : n;
#else
    return 0;
#endif
}
static void q38fx_srv_up(Q38FlashChain *ch, Model *m) {
    const int nt = q38fx_srv_threads();
    if (nt <= 0) return;
    if (!(ch->srv = q38fx_srv_start(nt, m->c.hidden, m->c.inter, m->c.topk, m->c.experts, q38fx_srv_where, ch))) {
        fprintf(stderr, "[chain] qwen38: the pool's server did not start; the recording thread serves a decode step's pooled experts\n");
        return;
    }
    fprintf(stderr, "[chain] qwen38: the pool's server: %d threads for a decode step's pooled experts (COLI_CUDA_CHAIN_SERVE_THREADS=0: "
                    "the recording thread's)\n", ch->srv->started);
}
/* One pass of a block's Q2_0 search: v = s x, its code q = round(v id) within -1..2, the sums of v q and
 * q q (eight lanes, integer rounding and clamps: the loop vectorizes) */
static void q38fx_q2_0_pass(const float *x, float s, float id, float *sxq, float *sqq) {
    float a[8] = {0}, c8[8] = {0};
    for (int j = 0; j < 64; j += 8)
        for (int l = 0; l < 8; l++) {
            const float v = s * x[j + l];
            int q = (int)(v * id + 8.5f) - 8; q = q < -1 ? -1 : q; q = q > 2 ? 2 : q;
            a[l] += v * (float)q; c8[l] += (float)(q * q);
        }
    *sxq = *sqq = 0.f;
    for (int l = 0; l < 8; l++) { *sxq += a[l]; *sqq += c8[l]; }
}
/* 64 weights as a Q2_0 block (ggml_quants.h's gq_blk_q2_0: an f16 scale d, then a 2-bit code c a
 * weight, weight 4k + r in bits 2r of byte k, its value (c - 1) d). The grid {-1, 0, 1, 2} is not
 * symmetric, so both signs of d are tried, each from two starts (the wider side's end on its code,
 * 0.6 of it), every start refitted by least squares twice; the least squared error wins, and the
 * codes are taken again for the f16 scale. */
static void q38fx_q2_0_block(const float *x, uint8_t *b) {
    float mx = x[0], mn = x[0];
    for (int j = 1; j < 64; j++) { mx = x[j] > mx ? x[j] : mx; mn = x[j] < mn ? x[j] : mn; }
    float best = INFINITY, bd = 0.f;
    for (int s = -1; s <= 1; s += 2) {
        const float hi = s > 0 ? mx : -mn, lo = s > 0 ? -mn : mx, big = hi / 2 > lo ? hi / 2 : lo, st[2] = {big, 0.6f * big};
        for (int k = 0; k < 2; k++) {
            float d = st[k];
            for (int it = 0; it < 3 && d > 0.f; it++) {
                float sxq, sqq;
                q38fx_q2_0_pass(x, (float)s, 1.f / d, &sxq, &sqq);
                const float e = d * d * sqq - 2.f * d * sxq;   /* the squared error less the block's sum of squares */
                if (e < best) { best = e; bd = s * d; }
                if (sqq <= 0.f || sxq <= 0.f) break;
                d = sxq / sqq;
            }
        }
    }
    const uint16_t h = kv16_from(bd);
    const float d = kv16_to(h), id = d != 0.f ? 1.f / d : 0.f;
    uint8_t c[64];
    for (int j = 0; j < 64; j++) { int q = (int)(x[j] * id + 8.5f) - 8; q = q < -1 ? -1 : q; q = q > 2 ? 2 : q; c[j] = (uint8_t)(q + 1); }
    b[0] = (uint8_t)(h & 0xff); b[1] = (uint8_t)(h >> 8);
    for (int k = 0; k < 16; k++) b[2 + k] = (uint8_t)(c[4 * k] | c[4 * k + 1] << 2 | c[4 * k + 2] << 4 | c[4 * k + 3] << 6);
}
/* The MTP head's routed experts on the card in Q2_0 (q38fx_head_card_on): read from the head's
 * file a few at a time, each row's blocks quantized, copied up; the table points at them. A draft
 * routes, computes them and sums them on the card (q38fx_mtp_rows). 0: they stay where they were
 * (the pool's server, q38fx_head_pool), the card had no room or no copy. */
static int q38fx_head_card(Q38FlashChain *ch, Model *m) {
    if (!q38fx_head_card_on(m) || !ch->mtp_on || !ch->dm_on || !cc_fetch_ready() || ch->hd_tab) return 0;
    Cfg *c = &m->c; const int L = c->layers, E = c->experts, K = c->topk, H = c->hidden, I = c->inter;
    const gguf_tensor *t[3]; q38_gg_expert_tensors(m, L, t);
    const int64_t eb[3] = {gq_row_bytes(t[0]->type, H) * I, gq_row_bytes(t[1]->type, H) * I, gq_row_bytes(t[2]->type, I) * H};
    const int64_t qg = gq_row_bytes(GQ_Q2_0, H), qd = gq_row_bytes(GQ_Q2_0, I);
    const size_t pg = Q38FX_PAD(qg * I), stride = q38fx_head_card_stride(c), r = (size_t)Q38FX_DM_ROWS;
    const double t0 = now_s();
    if (!cc_reserve(&ch->hd_dev, (size_t)E * stride, CC_DEV) || !cc_reserve(&ch->hd_tab, (size_t)E * sizeof(CcExpert), CC_DEV) ||
        !cc_reserve(&ch->hd_ids, r * K * 4, CC_DEV) || !cc_reserve(&ch->hd_w, r * K * 4, CC_DEV)) {
        cc_free(ch->hd_dev); cc_free(ch->hd_tab); ch->hd_dev = ch->hd_tab = NULL;
        fprintf(stderr, "[chain] qwen38: no room on the card for the MTP head's experts in Q2_0 (%.2f GiB); they stay in RAM\n",
                (double)E * stride / 1073741824.0);
        return 0;
    }
    const char *base = (const char *)cc_dev_addr(ch->hd_dev);
    enum { B = 32 };   /* experts a copy */
    uint8_t *hb = base ? (uint8_t *)malloc((size_t)B * stride) : NULL;
    CcExpert *tab = hb ? (CcExpert *)calloc((size_t)E, sizeof *tab) : NULL;
    int ok = tab != NULL;
    const int nthr = coli_cpu_budget();   /* the CPUs, no more than a container's quota lets run (#2914) */
    (void)nthr;   /* a build without OpenMP ignores the pragma */
    for (int e0 = 0; e0 < E && ok; e0 += B) {
        const int ne = E - e0 < B ? E - e0 : B;
        int bad = 0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(| : bad) num_threads(nthr)
        for (int k = 0; k < ne * 3; k++) {   /* an expert's matrix */
            const int x = k / 3, q = k % 3, rows = q < 2 ? I : H, cols = q < 2 ? H : I;
            const int64_t rb = gq_row_bytes(t[q]->type, cols), qb = q < 2 ? qg : qd;
            uint8_t *raw = (uint8_t *)malloc((size_t)eb[q]), *dst = hb + (size_t)x * stride + (size_t)q * pg;
            float *f = (float *)malloc((size_t)cols * sizeof(float));
            if (!raw || !f) bad = 1;
            else {
                q38_gg_read(t[q], raw, (int64_t)(e0 + x) * eb[q], eb[q]);
                for (int o = 0; o < rows && !bad; o++) {
                    if (gq_dequant_row(t[q]->type, raw + (int64_t)o * rb, f, cols)) { bad = 1; break; }
                    for (int j = 0; j < cols; j += 64) q38fx_q2_0_block(f + j, dst + (int64_t)o * qb + (j / 64) * 18);
                }
            }
            free(raw); free(f);
        }
        ok = !bad && cc_begin() && cc_write(ch->hd_dev, (size_t)e0 * stride / 4, hb, (size_t)ne * stride) && cc_submit(1);
    }
    for (int e = 0; e < E && ok; e++) {
        const char *g = base + (size_t)e * stride;
        tab[e].g = g; tab[e].u = g + pg; tab[e].d = g + 2 * pg;
    }
    ok = ok && cc_begin() && cc_write(ch->hd_tab, 0, tab, (size_t)E * sizeof *tab) && cc_submit(1);
    free(hb); free(tab);
    if (!ok) {
        cc_free(ch->hd_dev); cc_free(ch->hd_tab); ch->hd_dev = ch->hd_tab = NULL;
        if (cc_lost()) return 0;
        fprintf(stderr, "[chain] qwen38: the MTP head's experts did not reach the card in Q2_0; they stay in RAM\n");
        return 0;
    }
    fprintf(stderr, "[chain] qwen38: the MTP head's %d routed experts on the card in Q2_0 (%.2f GiB, from %s in %.1f s; "
                    "COLI_CUDA_CHAIN_MTP_CARD=0: in RAM)\n", E, (double)E * stride / 1073741824.0, gq_type_name(t[0]->type), now_s() - t0);
    return 1;
}
/* The MTP head's routed experts for the pool's server: every one in RAM as the pool lays them out
 * (gate, up and down at 0, Q38FX_PAD(gate), twice that), read once from the head's GGUF. A draft
 * then routes on the device and the server computes its experts while the card runs the shared
 * expert, in the frame (q38fx_mtp_rows), where the host's step computed them between two frames
 * (3.8 ms a draft row on an i5-13500). COLI_CUDA_CHAIN_MTP_POOL=0: the host's step. */
static void q38fx_head_pool(Q38FlashChain *ch, Model *m) {
    const char *e = getenv("COLI_CUDA_CHAIN_MTP_POOL");
    if ((e && *e == '0') || !ch->srv || !ch->mtp_on || !g_q38_gguf || ch->hd_base) return;
    Cfg *c = &m->c; const int L = c->layers, E = c->experts, K = c->topk, H = c->hidden, I = c->inter;
    const gguf_tensor *t[3]; q38_gg_expert_tensors(m, L, t);
    const int tg = t[0]->type, td = t[2]->type;
    if (t[1]->type != tg || !gq_f8_ok(tg, H) || !gq_f8_ok(td, I)) return;
    const int64_t gb = gq_row_bytes(tg, H) * I, db = gq_row_bytes(td, I) * H;
    const size_t stride = 2 * Q38FX_PAD(gb) + Q38FX_PAD(db);
    double t0 = now_s();
    uint8_t *base = (uint8_t *)malloc((size_t)E * stride);
    if (!base) {
        fprintf(stderr, "[chain] qwen38: no RAM for the MTP head's experts (%.2f GiB); its host step computes them\n", (double)E * stride / 1073741824.0);
        return;
    }
    #pragma omp parallel for schedule(dynamic, 4)
    for (int x = 0; x < E; x++) {
        uint8_t *dst = base + (size_t)x * stride;
        const int64_t eb[3] = {gb, gb, db}; const size_t off[3] = {0, Q38FX_PAD(gb), 2 * Q38FX_PAD(gb)};
        for (int q = 0; q < 3; q++) q38_gg_read(t[q], dst + off[q], (int64_t)x * eb[q], eb[q]);
    }
    size_t r = (size_t)Q38FX_DM_ROWS;
    if (!(ch->hd_res = malloc((size_t)E)) || !cc_reserve(&ch->hd_ids, r * K * 4, CC_DEV) || !cc_reserve(&ch->hd_w, r * K * 4, CC_DEV) ||
        !cc_reserve(&ch->hd_idsd, r * K * 4, CC_DOWN) || !cc_reserve(&ch->hd_wd, r * K * 4, CC_DOWN)) {
        free(base); free(ch->hd_res); ch->hd_res = NULL;
        fprintf(stderr, "[chain] qwen38: the MTP head's routes found no room; its host step computes its experts\n");
        return;
    }
    memset(ch->hd_res, 2, (size_t)E);
    ch->hd_stride = stride; ch->hd_tg = tg; ch->hd_td = td; ch->hd_k0 = L * E;
    __sync_synchronize();
    ch->hd_base = base;
    fprintf(stderr, "[chain] qwen38: the MTP head's %d routed experts (%s) in %.2f GiB of RAM for the pool's server, read in %.1f s "
                    "(COLI_CUDA_CHAIN_MTP_POOL=0: the host's step)\n", E, gq_type_name(tg), (double)E * stride / 1073741824.0, now_s() - t0);
}
static Q38FXSrv *q38fx_srv_of(Q38FlashChain *ch, Model *m, int n) {
    if (!ch->srv || n > Q38FX_DM_ROWS || !q38fx_pc_step(ch, n) || m->c.layers > Q38FX_SRV_RING) return NULL;
    for (int i = 0; i < m->c.layers; i++) if (ch->dm_part[i]) return NULL;   /* a layer that can miss */
    return ch->srv;
}
static void q38fx_srv_books(Q38FlashChain *ch) {
    Q38FXSrv *sv = ch->srv;
    const unsigned long long j = Q38FX_LD(&sv->jobs), sl = Q38FX_LD(&sv->slots), ns = Q38FX_LD(&sv->ns), sk = Q38FX_LD(&sv->skips);
    ch->dm_skip += sk - ch->sv_skips; ch->sv_skips = sk;
    const double ms = (double)(ns - ch->sv_ns) / 1e6;
    ch->dm_hyb += j - ch->sv_jobs; ch->dm_pairs += sl - ch->sv_slots; ch->pc_pairs += sl - ch->sv_slots;
    ch->pc_ms += ms; ch->dm_host_ms += ms; ch->host_ms += ms;
    ch->sv_jobs = j; ch->sv_slots = sl; ch->sv_ns = ns;
}
/* after the frame: every layer's books from its ids, and the K/V rows */
static void q38fx_kv_down_mx(Q38FlashChain *ch, Model *m, int i, int n, int c0);   /* below: a multiplexed step's */
/* A prompt can visit the same expert thousands of times. Count its
 * routes in one pass, then touch the per-expert metadata once. Keep the
 * raw IDs for sampling, ordered diagnostics and any later promotion. */
static int q38fx_count_prompt(const Q38FlashChain *ch, const Cfg *c, int n) {
    return n >= 128 && ch->own && !ch->slru.decode && c->experts == Q38_EXPERTS && c->topk == 10 &&
           q38_cuda_option("COLI_CUDA_Q38_COUNT_ROWS", ch->q38_auto);
}
static void q38fx_count_layer(Q38FlashChain *ch, Model *m, int i, const int *ids, int n, uint32_t *counts) {
    unsigned freq[Q38_EXPERTS] = {0};
    for (size_t j = 0; j < (size_t)n * 10; ++j)
        if ((unsigned)ids[j] < Q38_EXPERTS) freq[ids[j]]++;
    const int heat = ch->promo_rate > 0;
    Q38Slru *s = &ch->slru;
    if (heat && s->ready && i == 0) s->turn_pre_rows += n;
    for (int e = 0; e < Q38_EXPERTS; ++e) {
        const unsigned f = freq[e];
        if (!f) continue;
        const size_t k = (size_t)i * Q38_EXPERTS + e;
        if (counts && e < rt_ne) counts[e] += f;
        q38_ehit_mark(m, i, e);
        ch->routes += f;
        if (ch->dm_res[k] >= 2) ch->pool_reads += f;
        else if (!ch->dm_res[k]) ch->host_misses += f;
        if (!heat) continue;
        ch->heat[k] = f > UINT32_MAX - ch->heat[k] ? UINT32_MAX : ch->heat[k] + f;
        if (s->ready) {
            s->conv_used[k] = 1;
            const unsigned v = s->pre[k] + f;
            s->pre[k] = v < 32767 ? v : 32767;
        }
    }
}

static void q38fx_dm_books(Q38FlashChain *ch, Model *m, int n, int pb) {
    Cfg *c = &m->c; int L = c->layers, K = c->topk;
    unsigned long long r0 = ch->routes, p0 = ch->pool_reads, m0 = ch->host_misses;
    uint64_t fwd_mapped_u = 0;
    const uint64_t vbb0 = ch->vb_reuse_bytes;
    const int rec_stg = (ch->rd_phase == 1 || ch->rd_phase == 2);
    const int counted = q38fx_count_prompt(ch, c, n), history = q38_save_routes(m);
    for (int i = 0; i < L; i++) {
        if (!ch->dm_ran[i]) continue;
        if (ch->mx_rows) q38fx_kv_down_mx(ch, m, i, n, 0);   /* each row into its own conversation (one chunk) */
        else q38fx_kv_down(ch, m, i, n, pb);
        const int *ids = (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K;
        uint64_t ma = 0;
        const uint64_t ub = q38fx_layer_mapped_u_bytes(ch, m, i, ids, n, &ma, rec_stg);
        fwd_mapped_u += ub;
        q38fx_radio_rec_routes_ex(ch, m, ids, n, ub, ma);
        if (counted) { q38fx_count_layer(ch, m, i, ids, n, history ? rt_counts(i) : NULL); continue; }
        for (int s = 0; s < n; s++) {
            if (history) rt_count(i, ids + s * K, K);
            if (!ch->own) qt_chain_count(i, ids + s * K, K);
        }
        for (int j = 0; j < n * K; j++) if (ids[j] >= 0) {
            q38_ehit_mark(m, i, ids[j]);
            ch->routes++;
            if (ch->dm_res[(size_t)i * c->experts + ids[j]] >= 2) ch->pool_reads++;
            else if (!ch->dm_res[(size_t)i * c->experts + ids[j]]) ch->host_misses++;
        }
    }
    if (ch->routes > r0) {
        float dr = (float)(ch->routes - r0), dm = (float)((ch->pool_reads - p0) + (ch->host_misses - m0));
        float hr = (dr - dm) / dr;
        ch->la_hit_ema = ch->la_hit_init ? (0.85f * ch->la_hit_ema + 0.15f * hr) : hr;
        ch->la_hit_init = 1;
    }
    if (ch->own && n <= Q38FX_DM_ROWS && ch->ret_frame_active) q38fx_ret_ingest(ch, m);
    if (n <= Q38FX_DM_ROWS) {
        const uint64_t fwd_vbb = ch->vb_reuse_bytes - vbb0;
        ch->sg_frame_bytes = (double)(fwd_mapped_u > fwd_vbb ? fwd_mapped_u - fwd_vbb : 0);
    }
    if (ch->own && ch->promo_rate > 0) q38fx_promote_books(ch, m, n, counted);
}
/* n rows of streams into hyper: a decode step's, a verify's or a draft's through mapped memory and a
 * copy kernel (cc_copy), not the copy engine, where they waited behind the megabytes of the experts
 * the chain promotes (cc_host_up: a draft's frame up to 12.5 ms late on an RTX PRO 4000); a
 * prompt chunk's through the engine. The frames before have finished: the mapped rows are free. */
static int q38fx_hyper_in(Q38FlashChain *ch, const float *h, int n, int W) {
    const size_t b = (size_t)n * W * 4;
    if (n <= Q38FX_DM_ROWS && cc_reserve(&ch->hyper_up, (size_t)Q38FX_DM_ROWS * W * 4, CC_UP)) {
        memcpy(cc_ptr(ch->hyper_up), h, b);
        return cc_copy(ch->hyper, 0, ch->hyper_up, 0, (size_t)n * W);
    }
    return cc_write(ch->hyper, 0, h, b);
}
static void q38fx_books_flush(Model *m) { (void)m; }
static int q38fx_frame_begin(Q38FlashChain *ch) {
    ch->frames++;
    if (ch->fault_at && ch->frames == ch->fault_at) { fprintf(stderr, "[chain] qwen38: fault injected at frame %llu\n", ch->frames); return 0; }
    if (!cc_begin()) return 0;
    if (ch->settle_pend && !q38fx_settle_emit(ch)) return 0;
    return 1;
}
