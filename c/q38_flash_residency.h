/* q38_flash_residency.h -- Expert placement in qwen38_flash_cuda.h.
 *
 * An expert may have a slot on the card, a copy in the host pool, or
 * both. A promotion changes what an entry in the device table points
 * to. The old entry must remain valid while a frame can still read it. */

/* ---- the routed experts in the frame (cuda_chain.h: cc_route, cc_moe) -----------------
 * qwen36_cuda_chain.h's, for qwen38: a step of up to Q38FX_DM_ROWS rows (decode, a verify)
 * routes on the device (q38_moe_decode_grouped's softmax, top-k with the lower expert on a
 * tie, gates over the top-k's sum with norm_topk or over every expert's) and runs the
 * tier's residents there by address, from a table built again when the tier's epoch moved
 * (the tier held for the forward: no swap writes into a resident while it runs). A layer
 * whose experts the table holds has no host step. A hybrid layer signals the host once its
 * routes and rows are down; the host computes the slots the table lacks through
 * q38_moe_decode_grouped (the RAM cache, the disk, the tier's notes) while the device
 * computes the rest, and answers in an UP buffer the device waits for before the sum (the
 * host's slots, then the device's in rank order: the CPU tier's order). The host serves a
 * hybrid layer after recording the next one. The books (the history, HITS, the tier's heat
 * and LFRU tick) and the K/V rows follow from the ids after the frame. Off with
 * ROUTE_TRACE, the expert statistics dumps, a tier on more than one device, a format the
 * kernels do not take, or COLI_CUDA_CHAIN_MOE=0. */
#define Q38FX_DM_ROWS 8
/* ---- the host pool -----------------------------------------------------------------------
 * The Vulkan tier's host pool, for this chain: the experts the card does not hold, in
 * page-locked RAM mapped into the device (cc_buf CC_DOWN: cached, the CPU reads it at its
 * memory's speed), as the file has them (a GGUF's rows, whole words). A decode step's
 * pooled experts are the CPU's (pool_cpu): their rows eight at a time where they are
 * (q38fx_pool_pairs, as vk_tier.c's hybrid steps), the device computing its residents meanwhile,
 * from a decode table without them (dm_tabd). A prompt chunk's table points at them, so a
 * layer whose experts are all on the card or here has no host step: the GEMV reads a pooled
 * expert's matrices over PCIe once; a prompt of one chunk takes the decode table too where the
 * CPU is measured faster than the copy (q38fx_pc_take: its slots by expert, q38fx_pool_groups).
 * COLI_CUDA_CHAIN_POOL_READ=1 has the device read a decode step's too, as before. Filled once after the tier's warm start, the history's
 * most used first. Its size: the RAM free less 4 GiB and less what the RAM cache may still
 * grow by (the experts the card leaves, the CPU's step computing nothing else), at most the
 * experts the card leaves. COLI_CUDA_CHAIN_POOL=0 turns it off,
 * COLI_CUDA_CHAIN_POOL_GB sets its size. */
#define Q38FX_STAGE 16   /* the staging's places: a step's distinct pooled experts copied to the device first */
static int q38fx_pool_types(Model *m, int i, int64_t *gb, int64_t *db) {
    Cfg *c = &m->c; int fg, fd;
    if (!qt_chain_layer_format(i, &fg, &fd) || fg < 100 || fd < 100) return 0;
    int64_t rg = gq_row_bytes(fg - 100, c->hidden), rd = gq_row_bytes(fd - 100, c->inter);
    if (rg <= 0 || rd <= 0 || rg % 4 || rd % 4) return 0;   /* rows not whole words: not the device's layout */
    *gb = rg * c->inter; *db = rd * c->hidden;
    return 1;
}
/* pool place k: its block and byte offset there; its bytes on the host and as the device reads them */
static int q38fx_pool_blk(const Q38FlashChain *ch, int k) { return ch->pool_bi ? ch->pool_bi[k] : k / ch->pool_per; }
static size_t q38fx_pool_off(const Q38FlashChain *ch, int k) { return ch->pool_bi ? (size_t)ch->pool_bo[k] : (size_t)(k % ch->pool_per) * ch->pool_stride; }
static const char *q38fx_pool_hptr(const Q38FlashChain *ch, int k) { return (const char *)cc_ptr(ch->pool_buf[q38fx_pool_blk(ch, k)]) + q38fx_pool_off(ch, k); }
/* layer i's expert's bytes in the pool and in a prompt's staging: its own, or the largest layer's */
static size_t q38fx_lstride(const Q38FlashChain *ch, int i) { return ch->pool_lst ? ch->pool_lst[i] : ch->pool_stride; }
/* the places a prompt's staging has for layer i's experts */
static int q38fx_stage_cap(const Q38FlashChain *ch, int i) {
    if (!ch->pool_lst) return ch->dm_stage_cap;
    size_t n = ch->dm_stage_size / ch->pool_lst[i];
    return n < (size_t)ch->dm_stage_cap ? (int)n : ch->dm_stage_cap;
}
/* layer i's expert in pool slot k, as a table entry */
static int q38fx_pool_entry(Q38FlashChain *ch, Model *m, int i, int k, CcExpert *x) {
    int64_t gb, db;
    if (k < 0 || k >= ch->pool_n || !q38fx_pool_types(m, i, &gb, &db)) return 0;
    const char *base = (const char *)cc_dev_addr(ch->pool_buf[q38fx_pool_blk(ch, k)]);
    if (!base) return 0;
    const char *g = base + q38fx_pool_off(ch, k);
    memset(x, 0, sizeof *x);
    x->g = g; x->u = g + Q38FX_PAD(gb); x->d = g + 2 * Q38FX_PAD(gb); x->host = 1;
    return 1;
}
static const uint8_t *q38fx_pool_expert_raw(const Model *m, int layer, int eid, int k, int64_t gb, int64_t db) {
    const Q38FlashChain *ch = m ? (const Q38FlashChain *)m->flash_chain : NULL;
    if (!ch || !ch->pool_of || !ch->pool_buf || layer < 0 || layer >= m->c.layers || eid < 0 || eid >= m->c.experts || k < 0 || k > 2) return NULL;
    int ps = ch->pool_of[(size_t)layer * m->c.experts + eid];
    if (ps < 0 || ps >= ch->pool_n) return NULL;
    (void)db;
    const size_t off = k == 0 ? 0 : k == 1 ? Q38FX_PAD(gb) : 2 * Q38FX_PAD(gb);
    return (const uint8_t *)q38fx_pool_hptr(ch, ps) + off;
}
/* ---- adaptive promotion: the chain moves experts between the card and the host pool ------
 * With the host pool holding every expert, the card's too, the tier's arena is the chain's
 * (qt_chain_own). After a frame, the routed experts the pool served promote into a free slot
 * or the coldest resident's (the least of 64 drawn) by this conversation's routes (halved
 * every Q38FX_DECAY rows), then the history's, up to the rate a forward. A victim reads from
 * the pool from the next frame on (its table entry rewritten before it); the newcomer's bytes
 * go over the bus on the copy stream (cc_host_up) while that frame runs, into a slot no entry
 * points to, and its entry turns to the slot once they landed. The warm start's set comes
 * from the history: a conversation on another topic found 69.5% of its experts there
 * (Qwen3.8-Flash-Next IQ2_XS on a 24 GB card, a story; simulated over its routes, 32 a
 * forward: 95%). COLI_CUDA_CHAIN_PROMOTE=0 keeps the warm start's set, =n sets the rate.
 * The brake, like qwen36's (the same knob) but over every frame, a prompt chunk weighing its
 * rows (qwen36's window leaves those out): where the last Q38FX_PROMO_WIN frames found at least
 * COLI_CUDA_CHAIN_PROMOTE_HITS percent (97) of their routes on the card, the frame promotes
 * nothing -- a conversation the history fits pays for every swap (the newcomer's bytes on the
 * bus, a resident the history still routes to back to the pool) and gains little. 0 brakes
 * never. UD-Q2_K_XL on an RTX PRO 4000, 128 tokens, 32 a forward without the brake against 128
 * with it: code after a prose history 30.5 -> 42.2 tok/s (58% of its routes on the card),
 * with the MTP head 30.7 -> 39.9; the prose that wrote the history 52.1 -> 52.7 (98%, the
 * brake held in every frame; 128 without it: 51.9 -> 48.8). It was 90: a verify's layer whose
 * experts miss waits for the CPU's slots, and with the MTP head on the card those waits were
 * what the brake kept (Qwen3.8-Flash-Next IQ2_XS, RTX PRO 4000, served 512-token answers, six
 * runs: 92-94% of the routes on the card at 90, 96.1-96.7% at 97; the card's wait for the CPU
 * 5.1 -> 1.9 ms a verify; decode 79.3 -> 82.4 tok/s, the first answer 75.1 -> 79.3; without the
 * brake 81.5, the prompt 3% slower). */
#define Q38FX_PROMOTE 128
#define Q38FX_PROMO_HITS 97
#define Q38FX_DECAY 1024
static int q38fx_promote_rate(void) { const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE"); return e && *e ? atoi(e) : Q38FX_PROMOTE; }
static int q38fx_promote_hits_for(const Q38FlashChain *ch, const Model *m) {
    const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE_HITS");
    const int hi_res = q38fx_hi_res(ch, m);
    int h = (e && *e) ? atoi(e) : (hi_res ? 99 : Q38FX_PROMO_HITS);
    return h < 0 ? 0 : h > 100 ? 100 : h;
}
static int q38fx_promote_hits(void) { return q38fx_promote_hits_for(NULL, NULL); }
/* the frame's routes and pool reads into the window; 1 when the brake holds: the last
 * Q38FX_PROMO_WIN frames (this one among them) found promo_hits percent or more of their
 * routes on the card */
static int q38fx_braked(Q38FlashChain *ch) {
    unsigned route = (unsigned)(ch->routes - ch->pr_routes0), miss = (unsigned)(ch->pool_reads + ch->host_misses - ch->pr_reads0);
    ch->pr_routes0 = ch->routes; ch->pr_reads0 = ch->pool_reads + ch->host_misses;
    ch->pr_wroute[ch->pr_wi] = route; ch->pr_wmiss[ch->pr_wi] = miss;
    ch->pr_wi = (ch->pr_wi + 1) % Q38FX_PROMO_WIN; if (ch->pr_wn < Q38FX_PROMO_WIN) ch->pr_wn++;
    if (ch->promo_hits <= 0) return 0;
    unsigned long long wr = 0, wm = 0;
    for (int j = 0; j < ch->pr_wn; j++) { wr += ch->pr_wroute[j]; wm += ch->pr_wmiss[j]; }
    if (!wr || (wr - wm) * 100 < (unsigned long long)ch->promo_hits * wr) return 0;
    ch->pr_braked++;
    return 1;
}
static int q38fx_win_warm(const Q38FlashChain *ch, int pct) {
    unsigned long long wr = 0, wm = 0;
    for (int j = 0; j < ch->pr_wn; j++) { wr += ch->pr_wroute[j]; wm += ch->pr_wmiss[j]; }
    return wr > 0 && (wr - wm) * 100 >= (unsigned long long)pct * wr;
}
/* slot r's byte offset in the arena, and layer i's up and down offsets in a slot */
static size_t q38fx_slot_off(const Q38FlashChain *ch, int r) { return ch->ar_soff ? ch->ar_soff[r] : (size_t)r * ch->ar_slot; }
static size_t q38fx_slot_len(const Q38FlashChain *ch, int r) {
    return ch->ar_soff ? (ch->ar_rcls ? ch->ar_csl[ch->ar_rcls[r]] : 0) : ch->ar_slot;
}
static size_t q38fx_slot_end(const Q38FlashChain *ch, int r) { return q38fx_slot_off(ch, r) + q38fx_slot_len(ch, r); }
static size_t q38fx_pinned_end(const Q38FlashChain *ch) {
    size_t end = 0;
    for (int r = 0; r < ch->ar_n; ++r) {
        int k = ch->owner[r];
        if (k >= 0 && ch->pool_of[k] < 0 && q38fx_slot_end(ch, r) > end)
            end = q38fx_slot_end(ch, r);
    }
    return end;
}
static int q38fx_slot_usable(const Q38FlashChain *ch, int r) {
    return !ch->ar_view || q38fx_slot_end(ch, r) <= ch->ar_floor;
}
static int q38fx_usable_ar_n(const Q38FlashChain *ch) {
    if (!ch) return 0;
    if (!ch->ar_view || ch->ar_floor >= ch->ar_bytes) return ch->ar_n;
    int n = 0;
    for (int r = 0; r < ch->ar_n; r++) if (q38fx_slot_usable(ch, r)) n++;
    return n;
}
static int q38fx_hi_res(const Q38FlashChain *ch, const Model *m) {
    if (!ch || !m || m->c.layers <= 0 || m->c.experts <= 0) return 0;
    if (ch->ar_view && ch->ar_bytes > 0 && ch->ar_loan_bytes < ch->ar_bytes) {
        double base_frac = (double)(ch->ar_bytes - ch->ar_loan_bytes) / (double)ch->ar_bytes;
        double base_n = (double)(ch->init_ar_n > 0 ? ch->init_ar_n : ch->ar_n) * base_frac;
        /* The original estimate assumes that KV may take any expert slot.
         * With the host window installed it cannot touch device-only weights. */
        const double count = (double)m->c.layers * (double)m->c.experts;
        if (ch->kv_shared && ch->ar_pinned && !ch->promo_partial && ch->pool_n > 0 &&
            count - ch->pool_n - ch->fixed_n <= ch->ar_n && count - ch->pool_n - ch->fixed_n > base_n)
            base_n = count - ch->pool_n - ch->fixed_n;
        return base_n * 100.0 >= count * 35.0;
    }
    return ch->ar_n * 100 >= m->c.layers * m->c.experts * 35;
}
static size_t q38fx_slot_u(const Q38FlashChain *ch, int i) { return ch->ar_soff ? ch->ar_lou[i] : ch->ar_off_u; }
static size_t q38fx_slot_d(const Q38FlashChain *ch, int i) { return ch->ar_soff ? ch->ar_lod[i] : ch->ar_off_d; }
static void q38fx_vram_entry(Q38FlashChain *ch, int slot, int i, CcExpert *x) {
    const char *g = ch->ar_base + q38fx_slot_off(ch, slot);
    memset(x, 0, sizeof *x);
    x->g = g; x->u = g + q38fx_slot_u(ch, i); x->d = g + q38fx_slot_d(ch, i);
}
static void q38fx_slru_slot_added(Q38FlashChain *ch, int r, int cls);
static void q38fx_slru_landed(Q38FlashChain *ch, Model *m, int slot);
static int q38fx_slru_init(Q38FlashChain *ch, Model *m);
static void q38fx_slru_rebuild(Q38FlashChain *ch, Model *m);
static uint64_t q38fx_slru_fnv64(uint64_t h, const Q38FlashChain *ch);
static void q38fx_slru_window_reset(Q38Slru *S);
/* the exact arena: a slot at byte offset off of size class cls, nobody's; -1 no room in the books */
static int q38fx_slot_add(Q38FlashChain *ch, size_t off, int cls) {
    if (ch->ar_n >= ch->ar_cap || cls < 0 || cls >= ch->ar_ncls) return -1;
    if (ch->ar_cn[cls] == ch->ar_cc[cls]) {
        int nc = ch->ar_cc[cls] ? 2 * ch->ar_cc[cls] : 64;
        int *q = (int *)realloc(ch->ar_cls[cls], (size_t)nc * sizeof(int));
        if (!q) return -1;
        ch->ar_cls[cls] = q; ch->ar_cc[cls] = nc;
    }
    int r = ch->ar_n++;
    ch->ar_soff[r] = off; ch->owner[r] = -1; ch->busy[r] = 0;
    if (ch->ar_rcls) ch->ar_rcls[r] = (uint8_t)cls;
    ch->ar_cls[cls][ch->ar_cn[cls]++] = r;
    q38fx_slru_slot_added(ch, r, cls);
    return r;
}
/* Promoting a staged expert (COLI_CUDA_CHAIN_PROMOTE_D2D).
 *
 * A decode step over the bus copies the pooled experts it routes to into the staging (bd_stage_1d_k) before the
 * layer's kernels read them. A promotion after that frame wants the same bytes: with the stage retained across the
 * frame's layers (cc_moe_stage_retain) they are on the card already, and the newcomer comes by a card-to-card copy
 * (cc_promo_scatter) instead of over the bus. The stage kernel logs, per launch, the experts it staged and where
 * (CcStageLayer, eid = layer * E + expert); q38fx_ret_ingest turns the logs into surv_* (the epoch an expert was
 * staged in and its byte offset in the stage) once the frame has finished.
 * Read at each call (not cached): the in-RAM reset's A/B changes it with setenv.
 *   1 (default) a survivor comes from the stage, any other promotion over the bus as before; 2 only survivors, a
 *   promotion the stage cannot serve is deferred before any victim goes; 3 as 1 with each survivor's bytes first
 *   compared with the pool's; 0 every promotion over the bus */
static int q38fx_promote_d2d_mode(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE_D2D");
    if (!e || !*e) return 1;
    return (e[0] >= '0' && e[0] <= '3' && !e[1]) ? e[0] - '0' : 1;
}
/* The binding protects device tags. The host also has a list of retained
 * offsets keyed by the last decode epoch. Retire both before a prompt
 * repurposes the stage, even when its last chunk is only one row. */
static void q38fx_ret_unbind(Q38FlashChain *ch, int overwrite) {
    if (ch->ret_frame_active) {
        (void)cc_moe_stage_retain(NULL, 0, 0, NULL, NULL, 0, 0);
        ch->ret_frame_active = 0;
    }
    if (overwrite || ch->ret_vnbanks > 0) {
        ch->ret_vnbanks = 0;
        if (++ch->ret_binding == 0) ch->ret_binding = 1;
    }
}
/* COLI_CUDA_CHAIN_PROMOTE_POLICY: 0 (or legacy) the 64-draw victim of before, else the per-class SLRU */
static int q38fx_promote_policy_class(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE_POLICY");
    return !(e && (!strcmp(e, "0") || !strcmp(e, "legacy")));
}
/* entry k of the table is to be rewritten: once (chg holds L*E at most) */
static void q38fx_mark_chg(Q38FlashChain *ch, int k) {
    if (ch->chg_mark) { if (ch->chg_mark[k]) return; ch->chg_mark[k] = 1; }
    ch->chg[ch->nchg++] = k;
}
static void q38fx_chg_clear(Q38FlashChain *ch) {
    if (ch->chg_mark && ch->chg) for (int j = 0; j < ch->nchg; j++) ch->chg_mark[ch->chg[j]] = 0;
    ch->nchg = 0;
}
static void q38fx_ret_free(Q38FlashChain *ch) {
    q38fx_graph_invalidate(ch);
    cc_free(ch->ret_layer); cc_free(ch->ret_end); ch->ret_layer = ch->ret_end = NULL; ch->ret_layer_cap = 0; ch->ret_frame_active = 0;
    cc_free(ch->ret_vtags); cc_free(ch->ret_voff); cc_free(ch->ret_vbase);
    ch->ret_vtags = ch->ret_voff = ch->ret_vbase = NULL; ch->ret_vnbanks = ch->ret_vpar = ch->ret_vbase_nb = 0; ch->ret_vbase_total = 0;
    free(ch->ret_vbase_h); free(ch->vb_occ); ch->ret_vbase_h = NULL; ch->vb_occ = NULL; ch->vb_occ_binding = 0;
    free(ch->surv_epoch); free(ch->surv_off); free(ch->chg_mark); ch->surv_epoch = NULL; ch->surv_off = NULL; ch->chg_mark = NULL;
}
/* the retained stage's logs of the frame that just finished: which experts it staged and where, by their global key.
 * An expert survives where its region ends at the cut (the tail ring is past it: later layers overwrite the ring from
 * its start), where it sits in the last layer that used the ring (serial == the frame's last), or where it sits in
 * Region B (the direct-mapped verify cache, off >= ret_total_bytes). */
static void q38fx_ret_ingest(Q38FlashChain *ch, Model *m) {
    if (!ch->ret_frame_active || !ch->ret_layer || !ch->ret_end) return;
    const int L = m->c.layers, E = m->c.experts;
    const CcStageEnd *ends = (const CcStageEnd *)cc_ptr(ch->ret_end);
    const CcStageLayer *lg = (const CcStageLayer *)cc_ptr(ch->ret_layer);
    if (!ends || !lg || ch->ret_tail_bytes > ch->ret_total_bytes) return;
    const uint32_t fbind = ch->ret_binding;
    const CcStageEnd *be = NULL;
    for (int j = 0; j < 2; j++)
        if (ends[j].epoch == ch->ret_epoch && ends[j].binding == fbind && (!be || ends[j].reserved > be->reserved)) be = &ends[j];
    if (!be || !be->reserved) {
        if (ch->ret_vnbanks > 0) { if (++ch->ret_binding == 0) ch->ret_binding = 1; }
        return;
    }
    if (ch->ret_vnbanks > 0) {
        if (be->reserved == (uint32_t)L) ch->ret_vpar ^= 1;
        else { if (++ch->ret_binding == 0) ch->ret_binding = 1; }
    }
    const int want_surv = (ch->surv_epoch != NULL && ch->surv_off != NULL && ch->promo_rate > 0);
    const uint32_t *voff = (ch->ret_vnbanks > 0 && ch->ret_voff) ? (const uint32_t *)cc_ptr(ch->ret_voff) : NULL;
    if (!want_surv && !voff) return;
    if (voff) {
        if (!ch->vb_occ) ch->vb_occ = (int32_t *)malloc((size_t)L * Q38FX_VB_MAX * sizeof(int32_t));
        if (ch->vb_occ && ch->vb_occ_binding != fbind) {
            memset(ch->vb_occ, 0xff, (size_t)L * Q38FX_VB_MAX * sizeof(int32_t));
            ch->vb_occ_binding = fbind;
        }
    }
    /* Account for the previous contents of a bank before processing
     * demand accesses. A prediction never admits an expert to the tier. */
    if (voff && ch->early_layers && L == Q38_LAYERS && E == 512 && ch->ret_layer_cap >= L &&
        cc_bytes(ch->ret_voff) >= (size_t)ch->ret_layer_cap * (64 * sizeof(uint32_t) + sizeof(CcEarlyCopy))) {
        const CcEarlyCopy *copies = (const CcEarlyCopy *)(voff + (size_t)ch->ret_layer_cap * 64);
        for (int i = 0; i < L; i++) {
            const CcEarlyCopy *a = &copies[i];
            if (a->epoch != ch->ret_epoch || a->eid >= 512 || !a->span) continue;
            const int bank = q38_cuda_bank(a->eid, ch->ret_vnbanks), key = i * E + (int)a->eid;
            if (ch->vb_occ) ch->vb_occ[(size_t)i * Q38FX_VB_MAX + bank] = key;
            ch->early_bytes += a->span;
            ++ch->early_sent;
            const CcStageLayer *ly = &lg[i];
            if (ly->epoch == ch->ret_epoch && ly->binding == fbind && ly->n <= 10) {
                for (uint32_t j = 0; j < ly->n; ++j) if (ly->eid[j] == key) { ++ch->early_hits; break; }
            }
        }
    }
    const uint32_t nl = be->reserved < (uint32_t)ch->ret_layer_cap ? be->reserved : (uint32_t)ch->ret_layer_cap;
    const size_t cut = ch->ret_total_bytes - ch->ret_tail_bytes;
    const size_t sz = ch->dec_stage ? cc_bytes(ch->dec_stage) : 0;
    const size_t usable = sz > CC_MOE_STAGE_MAP + 256u ? (sz - CC_MOE_STAGE_MAP - 256u) & ~(size_t)255u : 0;
    for (uint32_t j = 0; j < nl; j++) {
        const CcStageLayer *ly = &lg[j];
        if (ly->epoch != ch->ret_epoch || ly->binding != fbind || ly->n == 0 || ly->n > 64) continue;
        const int e0 = ly->eid[0];
        if (e0 < 0 || e0 >= L * E) continue;
        const int li = e0 / E;
        int64_t gb, db;
        if (!q38fx_pool_types(m, li, &gb, &db)) continue;
        const uint64_t lstride = 2 * (uint64_t)Q38FX_PAD(gb) + (uint64_t)Q38FX_PAD(db);
        for (uint32_t r = 0; r < ly->n; r++) {
            const int k = ly->eid[r];
            if (k < 0 || k >= L * E || k / E != li) continue;
            const uint64_t off = (voff && j < (uint32_t)ch->ret_layer_cap) ? ((uint64_t)voff[(size_t)j * 64u + r] << 8)
                                                                           : (ly->base + (uint64_t)r * lstride);
            const uint64_t end = off + lstride;
            if (ch->ret_vnbanks > 0 && off >= ch->ret_total_bytes && ch->ret_vbase_h && ch->vb_occ && off >= ch->ret_vbase_h[li]) {
                const uint64_t rel = off - ch->ret_vbase_h[li];
                const int b = lstride > 0 ? (int)(rel / lstride) : -1;
                if (b >= 0 && b < ch->ret_vnbanks && rel % lstride == 0) {
                    int32_t *o = &ch->vb_occ[(size_t)li * Q38FX_VB_MAX + b];
                    if (*o == k) { ch->vb_reuse++; ch->vb_reuse_bytes += lstride; }
                    *o = k;
                }
            }
            if (!want_surv) continue;
            const int surv = (ch->ret_vnbanks > 0 && off >= ch->ret_total_bytes)
                             ? (end <= usable)
                             : (end <= cut || (ly->serial == be->serial && end <= ch->ret_total_bytes));
            if (!surv) continue;
            ch->surv_epoch[k] = ch->ret_epoch; ch->surv_off[k] = CC_MOE_STAGE_MAP + (size_t)off; ch->promo_surv++;
        }
    }
}
/* promotions gathered in two batches: bytes over the bus (cc_host_up_many, Q38FX_UP_BATCH experts at most) and from the
 * stage (cc_promo_scatter, 32 experts), each batch's pend entries by index (a failure of one drops only its own) */
#define Q38FX_UP_BATCH 64
typedef struct {
    void *ud[3 * Q38FX_UP_BATCH]; const void *us[3 * Q38FX_UP_BATCH]; size_t ub[3 * Q38FX_UP_BATCH]; int nu, hidx[Q38FX_UP_BATCH], nh;
    CcByteBatch bb; int didx[32], nd;
} Q38FXPromo;
static void q38fx_slru_unreserve(Q38FlashChain *ch, int slot);
static const char *q38fx_pool_host(Q38FlashChain *ch, int k);
/* the pend entries idx[0..n) were refused (their copy was not queued): their slots are nobody's again (bytes undefined),
 * their experts the pool's (or the host's step, a file's); the entries are dropped by q38fx_pend_compact */
static void q38fx_pend_fail(Q38FlashChain *ch, const int *idx, int n) {
    const int e_per = ch->slru.nl > 0 ? (int)(ch->slru.nk / (size_t)ch->slru.nl) : 0;
    for (int j = 0; j < n; j++) {
        struct Q38FXPend *q = &ch->pend[idx[j]];
        if (ch->slru.lres && e_per > 0 && q->k >= 0 && q->k / e_per < ch->slru.nl && ch->slru.lres[q->k / e_per] > 0)
            ch->slru.lres[q->k / e_per]--;
        ch->owner[q->slot] = -1; ch->busy[q->slot] = 0; ch->dm_res[q->k] = q->ring >= 0 ? 0 : 2; ch->promos--;
        if (q->d2d) ch->promo_d2d--; else ch->promo_h2d--;
        if (q->ring >= 0) { ch->pr_ticket[q->ring] = 0; ch->pr_fly[q->k] = 0; }
        q38fx_slru_unreserve(ch, q->slot);
        q->slot = -1;
    }
}
static void q38fx_pend_compact(Q38FlashChain *ch) {
    int w = 0;
    for (int p = 0; p < ch->npend; p++) if (ch->pend[p].slot >= 0) ch->pend[w++] = ch->pend[p];
    ch->npend = w;
}
static int q38fx_pr_read(Model *m, int i, int e, char *dst, int64_t gb, int64_t db);
static int q38fx_promo_flush_h2d(Q38FlashChain *ch, Model *m, Q38FXPromo *P) {
    if (ch->pr_n) {   /* the batch's experts from the file into their ring places, side by side */
        const int nr = ch->pr_n;
        #pragma omp parallel for schedule(dynamic, 1) if (nr > 1)
        for (int j = 0; j < nr; j++)
            q38fx_pr_read(m, ch->pr_i[j], ch->pr_e[j], (char *)cc_ptr(ch->pr_stage) + (size_t)ch->pr_ring[j] * ch->pr_slot_bytes, ch->pr_gb[j], ch->pr_db[j]);
        ch->pr_n = 0;
    }
    if (!P->nu) { P->nh = 0; return 1; }
    unsigned tk = 0;
    const int ok = cc_host_up_many(P->ud, P->us, P->ub, P->nu, &tk), nh = P->nh;
    P->nu = 0; P->nh = 0;
    if (ok) {
        for (int j = 0; j < nh; j++) { struct Q38FXPend *q = &ch->pend[P->hidx[j]]; q->ticket = tk; if (q->ring >= 0) ch->pr_ticket[q->ring] = tk; }
        return 1;
    }
    q38fx_pend_fail(ch, P->hidx, nh);
    return 0;
}
static int q38fx_promo_flush_d2d(Q38FlashChain *ch, Q38FXPromo *P) {
    if (!P->bb.n) { P->nd = 0; return 1; }
    unsigned tk = 0;
    const int ok = cc_promo_scatter(&P->bb, &tk), nd = P->nd;
    P->bb.n = 0; P->nd = 0;
    if (ok) { for (int j = 0; j < nd; j++) ch->pend[P->didx[j]].ticket = tk; return 1; }
    q38fx_pend_fail(ch, P->didx, nd);
    return 0;
}
/* both batches out, the refused entries dropped; 1 when every copy was queued */
static int q38fx_promo_finish(Q38FlashChain *ch, Model *m, Q38FXPromo *P) {
    int ok = q38fx_promo_flush_h2d(ch, m, P);
    ok = q38fx_promo_flush_d2d(ch, P) && ok;
    q38fx_pend_compact(ch);
    return ok;
}
/* where promotion k of an n-row frame gets its bytes: 1 from the stage (*off: its place there), 0 over the bus, -1
 * deferred (mode 2: the stage has not got it). Mode 3 compares the stage's bytes with the pool's first; a difference
 * is counted and the bytes come over the bus. Called before anything is taken for the promotion */
static int q38fx_promo_source(Q38FlashChain *ch, Model *m, int n, int k, size_t *off) {
    const int mode = q38fx_promote_d2d_mode();
    if (mode == 0 || n > Q38FX_DM_ROWS) return 0;
    const int has = ch->ret_frame_active && ch->surv_epoch && ch->surv_epoch[k] == ch->ret_epoch && ch->dec_stage &&
                    cc_promo_scatter_ready() && cc_dev_addr_ready() && cc_dev_addr(ch->dec_stage);
    if (!has) return mode == 2 ? -1 : 0;
    *off = ch->surv_off[k];
    if (mode == 3) {
        int64_t gb, db;
        const char *host = ch->pool_of && ch->pool_of[k] >= 0 ? q38fx_pool_host(ch, k) : NULL;
        if (!host || !q38fx_pool_types(m, k / m->c.experts, &gb, &db)) { ch->promo_audit_bad++; return 0; }
        const size_t eo[3] = {0, Q38FX_PAD(gb), 2 * Q38FX_PAD(gb)}, eb[3] = {(size_t)gb, (size_t)gb, (size_t)db};
        for (int r = 0; r < 3; r++) {
            uint8_t *tmp = (uint8_t *)malloc(eb[r] ? eb[r] : 1);
            int same = tmp && cc_read(ch->dec_stage, (*off + eo[r]) / 4, tmp, eb[r]) && !memcmp(tmp, host + eo[r], eb[r]);
            free(tmp);
            if (!same) { fprintf(stderr, "[chain] qwen38: PROMOTE_D2D audit: expert %d's staged bytes differ from the pool's; it comes over the bus\n", k); ch->promo_audit_bad++; return 0; }
        }
    }
    return 1;
}
static int q38fx_iv_overlap(size_t a, size_t b, const size_t *iv) {
    if (iv[1] > iv[0] && a < iv[1] && b > iv[0]) return 1;
    if (iv[3] > iv[2] && a < iv[3] && b > iv[2]) return 1;
    return 0;
}
/* For a promotion after prefill, all three matrices must still be in dm_stage.
 * prefill_stage_valid==1: STAGE_FIFO / STAGE_RING (checks byte non-overlap against all later layers' dm_iv).
 * prefill_stage_valid==2: RouteGate (only the last 2 staged layers in the 2-bank CE ping-pong survive intact). */
static int q38fx_prefill_stage_ptrs(Q38FlashChain *ch, Model *m, int k, const void *sp[3]) {
    const int mode = q38fx_prefill_d2d_mode();
    if (mode <= 0 || ch->prefill_stage_valid <= 0 || !ch->dm_stage || ch->dm_res[k] != 2 ||
        !cc_promo_scatter_ready() || !cc_dev_addr_ready()) return 0;
    const char *base = (const char *)cc_dev_addr(ch->dm_stage);
    if (!base || !ch->dm_stage_size) return 0;
    const int L = m->c.layers, E = m->c.experts, i = k / E;
    if (i < 0 || i >= L) return 0;
    int64_t gb = 0, db = 0;
    if (!q38fx_pool_types(m, i, &gb, &db) || gb <= 0 || db <= 0) return 0;
    const CcExpert *x = NULL;
    if (ch->prefill_stage_valid == 1) {
        if (!ch->dm_hostb || !ch->dm_frn || !ch->dm_iv || ch->dm_frn[i] <= 0) return 0;
        x = &ch->dm_hostb[k];
        if (x->host || !x->g || !x->u || !x->d) return 0;
        const char *pg = (const char *)x->g, *pu = (const char *)x->u, *pd = (const char *)x->d;
        if (pg < base || pu < base || pd < base) return 0;
        const size_t og = (size_t)(pg - base), ou = (size_t)(pu - base), od = (size_t)(pd - base);
        if (og > ch->dm_stage_size || (size_t)gb > ch->dm_stage_size - og ||
            ou > ch->dm_stage_size || (size_t)gb > ch->dm_stage_size - ou ||
            od > ch->dm_stage_size || (size_t)db > ch->dm_stage_size - od) return 0;
        for (int j = i + 1; j < L; j++) {
            if (ch->dm_frn[j] <= 0) continue;
            const size_t *iv = ch->dm_iv + 4 * (size_t)j;
            if (q38fx_iv_overlap(og, og + (size_t)gb, iv) ||
                q38fx_iv_overlap(ou, ou + (size_t)gb, iv) ||
                q38fx_iv_overlap(od, od + (size_t)db, iv)) return 0;
        }
    } else if (ch->prefill_stage_valid == 2) {
        if (!ch->dm_host_rg || !ch->dm_rg_frn || !ch->dm_rg_ord || ch->dm_rg_frn[i] <= 0 ||
            ch->dm_rg_nlayers <= 0 || ch->dm_rg_ord[i] < ch->dm_rg_nlayers - 2) return 0;
        x = &ch->dm_host_rg[k];
        if (x->host || !x->g || !x->u || !x->d) return 0;
        const char *pg = (const char *)x->g, *pu = (const char *)x->u, *pd = (const char *)x->d;
        if (pg < base || pu < base || pd < base) return 0;
        const size_t og = (size_t)(pg - base), ou = (size_t)(pu - base), od = (size_t)(pd - base);
        const size_t lim = ch->dm_rg_ce_bytes;
        if (og > lim || (size_t)gb > lim - og ||
            ou > lim || (size_t)gb > lim - ou ||
            od > lim || (size_t)db > lim - od) return 0;
    } else {
        return 0;
    }
    sp[0] = x->g; sp[1] = x->u; sp[2] = x->d;
    if (mode == 2) {
        const char *host = ch->pool_of && ch->pool_of[k] >= 0 ? q38fx_pool_host(ch, k) : NULL;
        if (!host) { ch->promo_audit_bad++; return 0; }
        const size_t eo[3] = {0, Q38FX_PAD(gb), 2 * Q38FX_PAD(gb)}, eb[3] = {(size_t)gb, (size_t)gb, (size_t)db};
        for (int r = 0; r < 3; r++) {
            const size_t doff = (size_t)((const char *)sp[r] - base);
            if ((doff & 3u) != 0) { ch->promo_audit_bad++; return 0; }
            uint8_t *tmp = (uint8_t *)malloc(eb[r] ? eb[r] : 1);
            int same = tmp && cc_read(ch->dm_stage, doff / 4, tmp, eb[r]) && !memcmp(tmp, host + eo[r], eb[r]);
            free(tmp);
            if (!same) {
                fprintf(stderr, "[chain] qwen38: PREFILL_D2D audit: expert %d's staged bytes differ from pool; fallback H2D\n", k);
                ch->promo_audit_bad++;
                return 0;
            }
        }
    }
    return 1;
}
static int q38fx_pool_entry(Q38FlashChain *ch, Model *m, int i, int k, CcExpert *x);
static int q38fx_decline_ownership(Q38FlashChain *ch) {
    if (ch->ar_cls) for (int i = 0; i < ch->ar_ncls; ++i) free(ch->ar_cls[i]);
    free(ch->vslot); free(ch->owner); free(ch->busy); free(ch->heat); free(ch->chg);
    free(ch->ar_soff); free(ch->ar_rcls); free(ch->ar_cls); free(ch->ar_cn); free(ch->ar_cc);
    ch->vslot = ch->owner = ch->chg = NULL; ch->busy = NULL; ch->heat = NULL;
    ch->ar_soff = NULL; ch->ar_rcls = NULL; ch->ar_cls = NULL; ch->ar_cn = ch->ar_cc = NULL;
    ch->ar_cap = ch->ar_n = ch->ar_ncls = 0;
    ch->ar_bump = ch->ar_bytes = 0;
    return 0;
}
static int q38fx_promote_init(Q38FlashChain *ch, Model *m) {
    Cfg *c = &m->c; int L = c->layers, E = c->experts;
    size_t ne = (size_t)L * E, slot = 0, ou = 0, od = 0;
    void *base = NULL; int n = 0;
    QtChainArena xa = {0}; int exact = 0;
    if (!qt_chain_arena(&base, &slot, &ou, &od, &n) || n < 1) {
        /* the exact arena: the warm start's slots (its residents' and the freed ones) and as many
         * more as the bytes it left hold of the smallest layer's */
        if (!qt_chain_arena_exact(&xa) || xa.nl != L || xa.ncls < 1 || xa.bump > xa.bytes) return 0;
        size_t mn = 0;
        for (int i = 0; i < L; i++) if (!mn || xa.lsl[i] < mn) mn = xa.lsl[i];
        if (!mn) return 0;
        exact = 1; base = xa.base; n = 1;
        for (int i = 0; i < L; i++) for (int e = 0; e < E; e++) n += qt_chain_slot(i, e) >= 0;
        for (int k = 0; k < xa.ncls; k++) n += xa.cnfree[k];
        n += (int)((xa.bytes - xa.bump) / mn);
    }
    for (int i = 0; i < L; i++) {
        int64_t gb, db;
        size_t u = exact ? xa.lou[i] : ou, d = exact ? xa.lod[i] : od, sl = exact ? xa.lsl[i] : slot;
        if (!q38fx_pool_types(m, i, &gb, &db) || (size_t)gb > u || (size_t)gb > d - u || (size_t)db > sl - d) return 0;
    }
    ch->vslot = (int32_t *)malloc(ne * sizeof(int32_t)); ch->owner = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    ch->busy = (uint8_t *)calloc((size_t)n, 1); ch->heat = (uint32_t *)calloc(ne, sizeof(uint32_t)); ch->chg = (int32_t *)malloc(ne * sizeof(int32_t));
    if (exact) {
        ch->ar_soff = (size_t *)malloc((size_t)n * sizeof(size_t));
        ch->ar_rcls = (uint8_t *)calloc((size_t)n, 1);
        ch->ar_cls = (int **)calloc((size_t)xa.ncls, sizeof(int *));
        ch->ar_cn = (int *)calloc((size_t)xa.ncls, sizeof(int)); ch->ar_cc = (int *)calloc((size_t)xa.ncls, sizeof(int));
        memset(ch->ar_csl, 0, sizeof ch->ar_csl);
        for (int i = 0; i < L; i++) if (xa.lcls[i] >= 0 && xa.lcls[i] < 64) ch->ar_csl[xa.lcls[i]] = xa.lsl[i];
    }
    if (!ch->vslot || !ch->owner || !ch->busy || !ch->heat || !ch->chg || (exact && (!ch->ar_soff || !ch->ar_rcls || !ch->ar_cls || !ch->ar_cn || !ch->ar_cc)))
        return q38fx_decline_ownership(ch);
    for (size_t j = 0; j < ne; j++) ch->vslot[j] = -1;
    for (int k = 0; k < n; k++) ch->owner[k] = -1;
    int held = 0;
    if (exact) {
        ch->ar_cap = n; ch->ar_n = 0; ch->ar_ncls = xa.ncls; ch->ar_bump = xa.bump; ch->ar_bytes = xa.bytes;
        ch->ar_lsl = xa.lsl; ch->ar_lou = xa.lou; ch->ar_lod = xa.lod; ch->ar_lcls = xa.lcls;
        for (int i = 0; i < L; i++) for (int e = 0; e < E; e++) {
            int k = qt_chain_slot(i, e);   /* its offset in 256-byte units */
            if (k < 0) continue;
            int r = q38fx_slot_add(ch, (size_t)k * 256u, xa.lcls[i]);
            if (r >= 0) { ch->vslot[(size_t)i * E + e] = r; ch->owner[r] = i * E + e; held++; }
        }
        for (int k = 0; k < xa.ncls; k++) for (int j = 0; j < xa.cnfree[k]; j++) q38fx_slot_add(ch, xa.cfree[k][j], k);
        n = ch->ar_n;
    } else {
        for (int i = 0; i < L; i++) for (int e = 0; e < E; e++) {
            int k = qt_chain_slot(i, e);
            if (k >= 0 && k < n && ch->owner[k] < 0) { ch->vslot[(size_t)i * E + e] = k; ch->owner[k] = i * E + e; held++; }
        }
    }
    /* A failed slot allocation cannot strand a GPU-only expert. Leave
     * the original tier in control until every key has a valid source. */
    if (ch->pool_n < (int)ne && !ch->promo_partial)
        for (size_t j = 0; j < ne; ++j)
            if (ch->vslot[j] < 0 && ch->pool_of[j] < 0 && !(ch->fixed_table && ch->fixed_table[j].g))
                return q38fx_decline_ownership(ch);
    qt_chain_own();
    ch->own = 1; ch->ar_base = (char *)base; ch->ar_slot = slot; ch->ar_off_u = ou; ch->ar_off_d = od; if (!exact) { ch->ar_n = n; ch->ar_bytes = (size_t)n * slot; }
    ch->ar_pinned = ch->pool_n < (int)ne && !ch->promo_partial ? q38fx_pinned_end(ch) : 0;
    ch->ar_kv_lo = ch->ar_perm_lo = ch->ar_scratch_lo = ch->ar_floor = ch->ar_bytes;
    ch->ar_scratch_active = ch->ar_hid_loan = 0; ch->ar_loan_bytes = 0;
    if (q38fx_arena_loan_planned(m) && (ch->ar_bytes >= ((size_t)2 << 30) ||
        (ch->q38_auto && ch->pool_n == (int)ne && !ch->promo_partial && ch->ar_bytes))) {
        ch->ar_view = cc_wrap_dev(ch->dev, ch->ar_base, ch->ar_bytes);
        if (ch->ar_view) (void)q38fx_reserve_bytes_ex(m, &ch->ar_loan_bytes);
    }
    ch->init_ar_n = ch->ar_n; ch->init_ar_bump = ch->ar_bump;
    if ((ch->init_owner = (int32_t *)malloc((size_t)ch->ar_n * sizeof(int32_t))))
        memcpy(ch->init_owner, ch->owner, (size_t)ch->ar_n * sizeof(int32_t));
    if (exact && xa.ncls > 0 && (ch->init_cn = (int *)malloc((size_t)xa.ncls * sizeof(int))))
        memcpy(ch->init_cn, ch->ar_cn, (size_t)xa.ncls * sizeof(int));
    /* Without the stage log, a promotion must copy the expert over the bus. */
    ch->chg_mark = (uint8_t *)calloc(ne, 1);
    ch->surv_epoch = (uint64_t *)calloc(ne, sizeof(uint64_t)); ch->surv_off = (size_t *)calloc(ne, sizeof(size_t));
    ch->ret_binding = 1; ch->ret_epoch = 0; ch->ret_frame_active = 0;
    if (ch->dec_stage && ch->surv_epoch && ch->surv_off && cc_moe_stage_retain_ready() && cc_promo_scatter_ready() && cc_dev_addr_ready() &&
        (ch->ret_layer = cc_buf((size_t)(L + 8) * sizeof(CcStageLayer), CC_DOWN)) && (ch->ret_end = cc_buf(2 * sizeof(CcStageEnd), CC_DOWN))) {
        ch->ret_layer_cap = L + 8;
        memset(cc_ptr(ch->ret_layer), 0, (size_t)ch->ret_layer_cap * sizeof(CcStageLayer)); memset(cc_ptr(ch->ret_end), 0, 2 * sizeof(CcStageEnd));
        if (cc_moe_stage_vbank_ready()) {
            ch->ret_vtags = cc_buf((size_t)2 * L * (unsigned)Q38FX_VB_MAX * sizeof(CcVerifyTag), CC_DEV);
            /* Each layer keeps its 64 retained offsets. A separate tail
             * records advance copies, including those the router skips. */
            const size_t log_size = (size_t)ch->ret_layer_cap * (64 * sizeof(uint32_t) + sizeof(CcEarlyCopy));
            ch->ret_voff = cc_buf(log_size, CC_DOWN);
            ch->ret_vbase = cc_buf((size_t)L * sizeof(uint64_t), CC_DEV);
            if (!ch->ret_vtags || !ch->ret_voff || !ch->ret_vbase ||
                !(cc_begin() && cc_zero(ch->ret_vtags, 0, (size_t)2 * L * (unsigned)Q38FX_VB_MAX * (sizeof(CcVerifyTag) / 4u)) && cc_submit(1))) {
                cc_free(ch->ret_vtags); cc_free(ch->ret_voff); cc_free(ch->ret_vbase);
                ch->ret_vtags = ch->ret_voff = ch->ret_vbase = NULL;
            } else {
                memset(cc_ptr(ch->ret_voff), 0, log_size);
            }
        }
    } else if (ch->dec_stage && cc_moe_stage_retain_ready()) {
        cc_free(ch->ret_layer); cc_free(ch->ret_end); ch->ret_layer = ch->ret_end = NULL; ch->ret_layer_cap = 0;
        fprintf(stderr, "[chain] qwen38: no retained stage (its logs or survivors could not be set up); every promotion goes over the bus\n");
    }
    ch->promo_rate = q38fx_promote_rate(); ch->rng = 0x9e3779b9u; ch->dm_read = 0; ch->stage_dirty = 1;
    if (!q38fx_slru_init(ch, m)) fprintf(stderr, "[chain] qwen38: the class policy's books could not be set up; the legacy picker stays\n");
    ch->promo_hits = q38fx_promote_hits_for(ch, m); ch->pr_routes0 = ch->routes; ch->pr_reads0 = ch->pool_reads + ch->host_misses;
    fprintf(stderr, "[chain] qwen38: the card's %d slots are the chain's to fill (%d held): up to %d experts a forward promoted from the "
                    "pool by this conversation's routes, none while the last %d frames found %d %% or more of their routes on the card "
                    "(COLI_CUDA_CHAIN_PROMOTE=0 keeps the warm start's set)\n", n, held, ch->promo_rate, Q38FX_PROMO_WIN, ch->promo_hits);
    return 1;
}
static const char *q38fx_pool_host(Q38FlashChain *ch, int k) {
    int ps = ch->pool_of[k];
    return ps < 0 ? NULL : q38fx_pool_hptr(ch, ps);
}
static uint64_t q38fx_fnv64_mix(uint64_t h, const void *buf, size_t nb) {
    const unsigned char *p = (const unsigned char *)buf;
    for (size_t i = 0; i < nb; i++) { h ^= (uint64_t)p[i]; h *= 1099511628211ULL; }
    return h;
}
static uint64_t q38fx_state_fnv64(const Q38FlashChain *ch, const Model *m) {
    uint64_t h = rt_counts_fnv64();
    if (!ch || !ch->ok) return h;
    int L = m->c.layers, E = m->c.experts;
    h = q38fx_fnv64_mix(h, &ch->ar_n, sizeof ch->ar_n);
    h = q38fx_fnv64_mix(h, &ch->ar_bump, sizeof ch->ar_bump);
    h = q38fx_fnv64_mix(h, &ch->promo_rate, sizeof ch->promo_rate);
    h = q38fx_fnv64_mix(h, &ch->promo_hits, sizeof ch->promo_hits);
    h = q38fx_fnv64_mix(h, &ch->promo_cursor, sizeof ch->promo_cursor);
    h = q38fx_fnv64_mix(h, &ch->rng, sizeof ch->rng);
    h = q38fx_fnv64_mix(h, &ch->heat_tick, sizeof ch->heat_tick);
    if (ch->owner && ch->ar_n > 0) h = q38fx_fnv64_mix(h, ch->owner, (size_t)ch->ar_n * sizeof(int32_t));
    if (ch->ar_cn && ch->ar_ncls > 0) h = q38fx_fnv64_mix(h, ch->ar_cn, (size_t)ch->ar_ncls * sizeof(int));
    if (ch->dm_res) {
        h = q38fx_fnv64_mix(h, ch->dm_res, (size_t)L * E);
    } else if (ch->vslot) {
        for (size_t j = 0; j < (size_t)L * E; j++) {
            uint8_t rs = ch->vslot[j] >= 0 || (ch->fixed_table && ch->fixed_table[j].g) ? 1u :
                         (ch->pool_of && ch->pool_of[j] >= 0 ? 2u : 0u);
            h = q38fx_fnv64_mix(h, &rs, 1);
        }
    }
    if (ch->heat) h = q38fx_fnv64_mix(h, ch->heat, (size_t)L * E * sizeof(uint32_t));
    return q38fx_slru_fnv64(h, ch);
}
static uint64_t q38fx_layer_mapped_u_bytes(Q38FlashChain *ch, Model *m, int i, const int *ids, int n, uint64_t *m_act_out, int rec_stg) {
    uint64_t ub = 0, ma = 0;
    const int E = m->c.experts, K = m->c.topk;
    if (n <= Q38FX_DM_ROWS && n * K <= 128 && ch->dm_res && ch->dm_host) {
        int seen[128], nseen = 0;
        int64_t gb = 0, db = 0;
        if (q38fx_pool_types(m, i, &gb, &db)) {
            for (int a = 0; a < n * K; a++) {
                int e = ids[a];
                if (e < 0 || e >= E) continue;
                int k = i * E + e;
                if (ch->dm_res[k] < 2) continue;
                int dup = 0;
                for (int q = 0; q < nseen; q++) if (seen[q] == e) { dup = 1; break; }
                if (dup) continue;
                seen[nseen++] = e;
                const CcExpert *x = &ch->dm_host[k];
                const char *g = (const char *)x->g, *u = (const char *)x->u, *d = (const char *)x->d;
                size_t sp = 0;
                if (g && u >= g && d >= g) {
                    size_t sa = (size_t)(u - g) + (size_t)gb, sb = (size_t)(d - g) + (size_t)db;
                    sp = ((sa > sb ? sa : sb) + 15) / 16 * 16;
                }
                ma++;
                ub += (uint64_t)sp;
                if (rec_stg && n == 1) { ch->last_stg[ch->last_stg_w % 20] = k; ch->last_stg_w++; }
            }
        }
    }
    if (m_act_out) *m_act_out = ma;
    return ub;
}
static void q38fx_radio_rec_routes_ex(Q38FlashChain *ch, Model *m, const int *ids, int n, uint64_t ub, uint64_t ma) {
    int ph = ch->rd_phase;
    if (ph != 1 && ph != 2) return;
    int K = m->c.topk;
    ch->rd_route_fnv[ph] = q38fx_fnv64_mix(ch->rd_route_fnv[ph], ids, (size_t)n * K * sizeof(int));
    ch->rd_m_act[ph] += ma;
    ch->rd_u_bytes[ph] += ub;
}
static void q38fx_radio_rec_routes(Q38FlashChain *ch, Model *m, int i, const int *ids, int n) {
    if (ch->rd_phase != 1 && ch->rd_phase != 2) return;
    uint64_t ma = 0;
    uint64_t ub = q38fx_layer_mapped_u_bytes(ch, m, i, ids, n, &ma, 1);
    q38fx_radio_rec_routes_ex(ch, m, ids, n, ub, ma);
}
static int q38fx_full_stage_pair(const Q38FlashChain *ch);
static int q38fx_early_pressure(uint64_t routes, uint64_t reads);

/* A split pool normally promotes into the small set of slots with a
 * second copy on the host. A device-only slot can also change owners
 * if the incoming weight gives it its own place in the same layer.
 * Keep these slots pinned for all other users of the arena. */
#ifndef COLI_Q38_EXPERT_EXCHANGE_H
#define COLI_Q38_EXPERT_EXCHANGE_H

enum { Q38FX_BASE_EXCHANGES = 6, Q38FX_EXCHANGES = 18 };
typedef struct {
    int layer, slot, place, in, out;
} Q38Exchange;

/* The just-completed step has consumed these activations. None owns a
 * retained expert, a persistent KV row, a snapshot or the output logits.
 * During graph replay the current views can be smaller than one expert. */
static CcBuf *q38fx_exchange_scratch(Q38FlashChain *ch) {
    CcBuf *tmp = ch->hyper;
    if (ch->qsc && (!tmp || cc_bytes(ch->qsc) > cc_bytes(tmp))) tmp = ch->qsc;
    if (ch->dm_hid && (!tmp || cc_bytes(ch->dm_hid) > cc_bytes(tmp))) tmp = ch->dm_hid;
    return tmp;
}
static int q38fx_exchange_valid(const Q38FlashChain *ch, int slot, int place, int layer) {
    if (place < 0 || place >= ch->pool_n || slot < 0 || slot >= ch->init_ar_n ||
        layer < 0 || layer >= Q38_LAYERS || !ch->pool_bi || !ch->pool_bo || !ch->pool_lst ||
        !ch->ar_view || !ch->pool_buf || !ch->ar_soff) return 0;
    const int block = q38fx_pool_blk(ch, place);
    if (block < 0 || block >= ch->pool_nb || !ch->pool_buf[block]) return 0;
    const size_t size = q38fx_slot_len(ch, slot), off = q38fx_slot_off(ch, slot);
    const size_t host = q38fx_pool_off(ch, place);
    return size && size == ch->pool_lst[layer] && !((off | host | size) & 3) &&
           cc_dev_addr(ch->pool_buf[block]) && off <= cc_bytes(ch->ar_view) &&
           size <= cc_bytes(ch->ar_view) - off && host <= cc_bytes(ch->pool_buf[block]) &&
           size <= cc_bytes(ch->pool_buf[block]) - host;
}
static int q38fx_exchange_copy(Q38FlashChain *ch, CcBuf *tmp, int slot, int place) {
    CcBuf *host = ch->pool_buf[q38fx_pool_blk(ch, place)];
    const size_t dev = q38fx_slot_off(ch, slot) / 4, src = q38fx_pool_off(ch, place) / 4;
    const size_t words = q38fx_slot_len(ch, slot) / 4, cap = cc_bytes(tmp) / 4;
    if (!cap) return 0;
    for (size_t j = 0; j < words; j += cap) {
        const size_t n = words - j < cap ? words - j : cap;
        if (!cc_copy(tmp, 0, ch->ar_view, dev + j, n) ||
            !cc_copy(ch->ar_view, dev + j, host, src + j, n) ||
            !cc_copy(host, src + j, tmp, 0, n)) return 0;
    }
    return 1;
}
/* Exclude every original owner from admission. The first owner of a
 * changed slot therefore always has a host copy, even if the slot has
 * changed hands many times. Restore it before rebuilding the ordinary
 * mirrored slots and the decode tables. */
static int q38fx_exchange_restore(Q38FlashChain *ch) {
    if (!ch->exchanged) return 1;
    CcBuf *tmp = q38fx_exchange_scratch(ch);
    if (!tmp || !ch->owner || !ch->pool_of || !ch->init_owner ||
        ch->init_ar_n < 1 || ch->init_ar_n > Q38_KEYS) return 0;
    /* A displaced original may also have been promoted into a mirrored
     * slot. Decide which copies are exclusive before changing pool_of,
     * otherwise the second copy can appear exclusive during this scan. */
    uint32_t changed[(Q38_KEYS + 31) / 32] = {0};
    for (int r = 0; r < ch->init_ar_n; ++r) {
        const int old = ch->init_owner[r], cur = ch->owner[r];
        if (cur == old || cur < 0 || old < 0 || ch->pool_of[cur] >= 0) continue;
        if (old / Q38_EXPERTS != cur / Q38_EXPERTS ||
            !q38fx_exchange_valid(ch, r, ch->pool_of[old], old / Q38_EXPERTS)) return 0;
        changed[r / 32] |= 1u << (r % 32);
    }
    if (!cc_begin()) return 0;
    int ok = 1;
    for (int r = 0; r < ch->init_ar_n && ok; ++r)
        if (changed[r / 32] & (1u << (r % 32)))
            ok = q38fx_exchange_copy(ch, tmp, r, ch->pool_of[ch->init_owner[r]]);
    if (!cc_submit(1) || !cc_finish() || !ok) return 0;
    for (int r = 0; r < ch->init_ar_n; ++r) {
        if (!(changed[r / 32] & (1u << (r % 32)))) continue;
        const int old = ch->init_owner[r];
        ch->pool_of[ch->owner[r]] = ch->pool_of[old];
        ch->pool_of[old] = -1;
        ch->owner[r] = old;
    }
    ch->exchanged = 0;
    return 1;
}

/* Allow at most half a millisecond of traffic in either direction at
 * the measured link rate. A legacy table keeps the old transfer count. */
static int q38fx_exchange_limit(const Q38FlashChain *ch) {
    if (!cc_exchange_ready() || !ch->pool_stride || !q38fx_fast_link(ch)) return Q38FX_BASE_EXCHANGES;
    const double count = ch->prefetch_gbs * 5.e5 / ch->pool_stride;
    return count >= Q38FX_EXCHANGES ? Q38FX_EXCHANGES :
           count > Q38FX_BASE_EXCHANGES ? (int)count : Q38FX_BASE_EXCHANGES;
}

/* A short prompt or frequent host misses can make the working set
 * change too quickly for a transient bank. Wait for one heat window
 * and use the same pressure boundary as the prefetch planner. */
static int q38fx_exchange_banked(const Q38FlashChain *ch) {
    if (!ch->retain_by_age || !ch->ret_frame_active || ch->ret_vnbanks <= 0 ||
        !ch->ret_epoch || !ch->surv_epoch || !ch->surv_off || ch->fixed_table ||
        ch->slru.turn_pre_rows < Q38FX_DECAY || ch->routes <= ch->early_routes0 ||
        ch->pool_reads < ch->early_pool0 || !q38fx_full_stage_pair(ch)) return 0;
    const uint64_t routes = ch->routes - ch->early_routes0;
    const uint64_t reads = ch->pool_reads - ch->early_pool0;
    return reads <= routes && !q38fx_early_pressure(routes, reads);
}

/* Only the current frame can prove a per-layer copy is still live.
 * A linear transfer may be overwritten by the next step. */
static int q38fx_exchange_retained(const Q38FlashChain *ch, int key) {
    return ch->surv_epoch[key] == ch->ret_epoch && ch->surv_off[key] >= CC_MOE_STAGE_MAP &&
           ch->surv_off[key] - CC_MOE_STAGE_MAP >= ch->ret_total_bytes;
}

/* Rank only repeated misses from this turn. Pick at most one pair per
 * layer so the device keeps the exact same number and shape of slots. */
static int q38fx_exchange_plan(const Q38FlashChain *ch, const int *ids, int topk, Q38Exchange *moves) {
    int cold[Q38_LAYERS], hot[Q38_LAYERS];
    uint32_t boot[(Q38_KEYS + 31) / 32] = {0};
    const uint32_t *seen = ch->slru.seen;
    const int banked = q38fx_exchange_banked(ch);
    for (int i = 0; i < Q38_LAYERS; ++i) cold[i] = hot[i] = -1;
    for (int r = 0; r < ch->init_ar_n; ++r) {
        const int initial = ch->init_owner[r], v = ch->owner[r];
        if ((unsigned)initial >= Q38_KEYS) continue;
        boot[initial / 32] |= 1u << (initial % 32);
        if ((unsigned)v >= Q38_KEYS || ch->slru.st[r] != Q38S_PIN || ch->busy[r] ||
            ch->pool_of[v] >= 0 || ch->dm_res[v] != 1 || ch->vslot[v] != r ||
            initial / Q38_EXPERTS != v / Q38_EXPERTS || !q38fx_slot_usable(ch, r)) continue;
        const int i = v / Q38_EXPERTS;
        if (cold[i] < 0 || seen[v] < seen[cold[i]]) cold[i] = v;
    }
    for (int i = 0; i < Q38_LAYERS; ++i) {
        if (cold[i] < 0 || !ch->dm_ran[i]) continue;
        const int *row = ids + (size_t)i * ch->rows * topk;
        for (int j = 0; j < topk; ++j) {
            if ((unsigned)row[j] >= Q38_EXPERTS) continue;
            const int k = i * Q38_EXPERTS + row[j];
            if (!(boot[k / 32] & (1u << (k % 32))) && ch->dm_res[k] == 2 &&
                ch->pool_of[k] >= 0 && ch->vslot[k] == -1 && seen[k] > 2ull * seen[cold[i]] + 3 &&
                (!banked || !q38fx_exchange_retained(ch, k)) &&
                (hot[i] < 0 || seen[k] > seen[hot[i]])) hot[i] = k;
        }
    }
    int count = 0;
    const int limit = q38fx_exchange_limit(ch);
    while (count < limit && count < ch->promo_rate) {
        int i = -1;
        for (int j = 0; j < Q38_LAYERS; ++j)
            if (hot[j] >= 0 && (i < 0 || seen[hot[j]] > seen[hot[i]])) i = j;
        if (i < 0) break;
        moves[count++] = (Q38Exchange){i, ch->vslot[cold[i]], ch->pool_of[hot[i]], hot[i], cold[i]};
        hot[i] = -1;
    }
    return count;
}
static int q38fx_exchange_decode(Q38FlashChain *ch, Model *m) {
    if (!ch->q38_auto || !ch->own || !ch->kv_shared || !ch->ar_pinned || !ch->ar_view ||
        !ch->init_owner || !ch->pool_of || ch->pool_n >= Q38_KEYS || ch->promo_partial ||
        !ch->slru.ready || !ch->slru.decode || !ch->slru.seen || !ch->slru.st ||
        !ch->dm_idsd || !ch->dm_read || !ch->dm_host || !ch->chg_mark || ch->promo_rate <= 0 ||
        ch->ar_scratch_active || ch->dm_stage_saved || ch->placement.active || ch->lane_cur ||
        ch->mtp_on || ch->mx_rows || ch->conv || m->snap_rows || m->mtp || g_q38_mux_slots > 1 ||
        ch->ar_n > ch->slru.cap || ch->init_ar_n > ch->ar_n || ch->init_ar_n > Q38_KEYS || !q38fx_fast_link(ch) ||
        m->c.layers != Q38_LAYERS || m->c.experts != Q38_EXPERTS || m->c.topk != 10) return 1;
    Q38Exchange moves[Q38FX_EXCHANGES];
    CcExpert host[Q38FX_EXCHANGES];
    int count = q38fx_exchange_plan(ch, (const int *)cc_ptr(ch->dm_idsd), m->c.topk, moves);
    if (!count) return 1;
    CcBuf *tmp = q38fx_exchange_scratch(ch);
    if (!tmp || cc_bytes(tmp) < 65536) return 1;
    CcBuf *mapped[Q38FX_EXCHANGES];
    CcRegion regions[Q38FX_EXCHANGES];
    for (int j = 0; j < count; ++j) {
        const Q38Exchange x = moves[j];
        if (!q38fx_exchange_valid(ch, x.slot, x.place, x.layer) ||
            !q38fx_pool_entry(ch, m, x.layer, x.place, &host[j]) ||
            (uintptr_t)host[j].u - (uintptr_t)host[j].g != q38fx_slot_u(ch, x.layer) ||
            (uintptr_t)host[j].d - (uintptr_t)host[j].g != q38fx_slot_d(ch, x.layer)) return 1;
        mapped[j] = ch->pool_buf[q38fx_pool_blk(ch, x.place)];
        regions[j] = (CcRegion){q38fx_slot_off(ch, x.slot) / 4, q38fx_pool_off(ch, x.place) / 4,
                                q38fx_slot_len(ch, x.slot) / 4};
    }
    if (!cc_begin()) return 0;
    int ok = cc_exchange_regions(ch->ar_view, mapped, regions, count);
    if (ok < 0) {
        if (count > Q38FX_BASE_EXCHANGES) count = Q38FX_BASE_EXCHANGES;
        ok = 1;
        for (int j = 0; j < count && ok; ++j)
            ok = q38fx_exchange_copy(ch, tmp, moves[j].slot, moves[j].place);
    }
    if (!cc_submit(1) || !cc_finish() || !ok) return 0;
    for (int j = 0; j < count; ++j) {
        const Q38Exchange x = moves[j];
        ch->owner[x.slot] = x.in;
        ch->vslot[x.in] = x.slot; ch->vslot[x.out] = -1;
        ch->dm_res[x.in] = 1; ch->dm_res[x.out] = 2;
        ch->pool_of[x.in] = -1; ch->pool_of[x.out] = x.place;
        ch->dm_host[x.out] = host[j];
        q38fx_vram_entry(ch, x.slot, x.layer, &ch->dm_host[x.in]);
        q38fx_mark_chg(ch, x.out); q38fx_mark_chg(ch, x.in);
        ch->promos++; ch->promo_victims++;
        if (ch->rd_phase == 2) {
            ch->rd_promo_bytes[2] += q38fx_slot_len(ch, x.slot);
            ch->rd_promo_h2d_bytes[2] += q38fx_slot_len(ch, x.slot);
        }
    }
    ch->exchanged = ch->stage_dirty = 1;
    ch->dm_rg_built = ch->prefill_stage_valid = 0;
    return 1;
}
#endif

/* The in-RAM serve reset (the harness's A/B). Returns 1 when the card and the books are back at the boot image,
 * 0 when a device call or a copy failed or the device was lost: the caller must not report a reset then. */
static int q38fx_serve_reset(Model *m, int pool_read_bus, int pool_read_prefill_bus) {
    Q38FlashChain *ch = g_cuda_chain ? q38fx_of(m) : NULL;
    rt_snapshot_restore();
    if (!ch || !ch->ok) return 1;   /* no chain: nothing of it to reset */
    if (ch->failed) return 0;
    int rok = 1;
    Cfg *c = &m->c; int L = c->layers, E = c->experts;
    if (!cc_finish()) rok = 0;
    for (int p = 0; p < ch->npend; p++)
        if (ch->pend[p].ticket) while (!cc_host_up_done(ch->pend[p].ticket)) if (cc_lost()) { rok = 0; break; }
    ch->npend = 0; q38fx_chg_clear(ch); ch->nchg = 0; ch->settle_pend = 0; ch->pr_n = 0;
    q38fx_ret_unbind(ch, 1);
    ch->ret_vpar = 0;
    if (ch->surv_epoch) memset(ch->surv_epoch, 0, (size_t)m->c.layers * m->c.experts * sizeof(uint64_t));
    if (cc_stage_reset_ready() && !cc_stage_reset()) rok = 0;
    ch->la_hit_ema = 0.f; ch->la_hit_init = 0;
    ch->vb_occ_binding = 0; ch->sg_frame_bytes = 0.0;
    if (ch->own) { ch->promo_rate = q38fx_promote_rate(); ch->promo_hits = q38fx_promote_hits_for(ch, m); }
    if (ch->pr_fly) memset(ch->pr_fly, 0, (size_t)L * E);
    memset(ch->pcs_cache, 0, sizeof ch->pcs_cache); ch->pcs_cache_w = 0;
    for (int q = 0; q < 24; q++) ch->last_stg[q] = -1;
    ch->last_stg_w = 0;
    if (ch->ar_view) {
        q38fx_arena_scratch_release(ch, m);
        if (ch->kc_base && ch->base_kv_cap > 0 && ch->cap != ch->base_kv_cap) {
            if (ch->kv_window_k) {
                q38fx_graph_invalidate(ch);
                q38fx_kv_window_free(ch);
            }
            for (int i = 0; i < L; i++) {
                if (!q38fx_attn_at(c, i)) continue;
                if (ch->kc[i] != ch->kc_base[i]) {
                    cc_free(ch->kc[i]); cc_free(ch->vc[i]); cc_free(ch->ik[i]); cc_free(ch->pk[i]);
                    ch->kc[i] = ch->kc_base[i]; ch->vc[i] = ch->vc_base[i];
                    ch->ik[i] = ch->ik_base[i]; ch->pk[i] = ch->pk_base[i];
                }
            }
            ch->cap = ch->base_kv_cap;
            q38fx_graph_switch(ch);
        }
        for (int sl = 1; sl < ch->snap_slots; sl++) {
            if (ch->rec_snap[sl]) for (int i = 0; i < L; i++) { cc_free(ch->rec_snap[sl][i]); ch->rec_snap[sl][i] = NULL; }
            if (ch->ring_snap[sl]) for (int i = 0; i < L; i++) { cc_free(ch->ring_snap[sl][i]); ch->ring_snap[sl][i] = NULL; }
            cc_free(ch->dn_snap_arena[sl]); ch->dn_snap_arena[sl] = NULL;
        }
        if (ch->snap_slots > 1) ch->snap_slots = 1;
        ch->ar_kv_lo = ch->ar_perm_lo = ch->ar_scratch_lo = ch->ar_floor = ch->ar_bytes;
    }
    if (ch->exchanged && (!rok || !q38fx_exchange_restore(ch))) { ch->failed = 1; return 0; }
    if (ch->own && ch->init_owner && ch->pool_of) {
        enum { RB = 32 };
        void *ud[3 * RB]; const void *us[3 * RB]; size_t ub[3 * RB];
        int br[RB], bk[RB], nb = 0;
        enum { TKN = 128 };   /* batches in flight before a flush: every ticket is waited on, none is dropped */
        unsigned tk_arr[TKN]; int ntk = 0, nu = 0;
        const int nbusy = ch->ar_n > ch->init_ar_n ? ch->ar_n : ch->init_ar_n;   /* rows the run grew past the boot image too */
        for (int r = ch->init_ar_n; r < nbusy; r++) ch->busy[r] = 0;
        if (!cc_begin()) rok = 0;
        else {
            for (int r = 0; r < ch->init_ar_n; r++) {
                int k0 = ch->init_owner[r];
                ch->busy[r] = 0;
                if (ch->owner[r] == k0) continue;
                if (k0 < 0) { ch->owner[r] = -1; continue; }
                int li = k0 / E;
                int64_t gb = 0, db = 0;
                const char *src = q38fx_pool_host(ch, k0);
                if (src && q38fx_pool_types(m, li, &gb, &db)) {
                    char *dst = ch->ar_base + q38fx_slot_off(ch, r);
                    ud[nu] = dst; us[nu] = src; ub[nu] = (size_t)gb; nu++;
                    ud[nu] = dst + q38fx_slot_u(ch, li); us[nu] = src + Q38FX_PAD(gb); ub[nu] = (size_t)gb; nu++;
                    ud[nu] = dst + q38fx_slot_d(ch, li); us[nu] = src + 2 * Q38FX_PAD(gb); ub[nu] = (size_t)db; nu++;
                    br[nb] = r; bk[nb] = k0; nb++;
                    if (nb == RB) {
                        unsigned tk = 0;
                        if (cc_host_up_many(ud, us, ub, nu, &tk)) {
                            for (int m0 = 0; m0 < nb; m0++) ch->owner[br[m0]] = bk[m0];
                            tk_arr[ntk++] = tk;
                            if (ntk == TKN) {
                                if (!cc_submit(1)) rok = 0;
                                for (int j = 0; j < ntk; j++) if (tk_arr[j]) while (!cc_host_up_done(tk_arr[j])) if (cc_lost()) { rok = 0; break; }
                                ntk = 0;
                                if (!cc_begin()) { rok = 0; break; }
                            }
                        } else rok = 0;
                        nu = 0; nb = 0;
                    }
                }
            }
            if (nb > 0) {
                unsigned tk = 0;
                if (cc_host_up_many(ud, us, ub, nu, &tk)) {
                    for (int m0 = 0; m0 < nb; m0++) ch->owner[br[m0]] = bk[m0];
                    tk_arr[ntk++] = tk;   /* ntk < TKN here: a full set was flushed above */
                } else rok = 0;
            }
            if (!cc_submit(1)) rok = 0;
            for (int j = 0; j < ntk; j++) if (tk_arr[j]) while (!cc_host_up_done(tk_arr[j])) if (cc_lost()) { rok = 0; break; }
        }
        ch->ar_n = ch->init_ar_n; ch->ar_bump = ch->init_ar_bump;
        if (ch->ar_cn && ch->init_cn) memcpy(ch->ar_cn, ch->init_cn, (size_t)ch->ar_ncls * sizeof(int));
        for (size_t j = 0; j < (size_t)L * E; j++) ch->vslot[j] = -1;
        for (int r = 0; r < ch->ar_n; r++) if (ch->owner[r] >= 0) ch->vslot[ch->owner[r]] = r;
        if (ch->dm_res) {
            for (size_t j = 0; j < (size_t)L * E; j++) if (ch->dm_res[j] == 1 || ch->dm_res[j] == 3) ch->dm_res[j] = 2;
            for (int r = 0; r < ch->ar_n; r++) if (ch->owner[r] >= 0) ch->dm_res[ch->owner[r]] = 1;
        }
        memset(ch->heat, 0, (size_t)L * E * sizeof(uint32_t));
        ch->heat_tick = 0; ch->promo_cursor = 0; ch->rng = 0x9e3779b9u;
        if (ch->slru.ready) {   /* the books from the restored owners; counts, ledgers and windows from nothing */
            const size_t NK = (size_t)L * E;
            memset(ch->slru.pre, 0, NK * sizeof(uint16_t)); memset(ch->slru.last, 0, NK * sizeof(uint32_t)); memset(ch->slru.seen, 0, NK * sizeof(uint32_t));
            memset(ch->slru.conv_used, 0, NK);
            if (ch->slru.ghost) memset(ch->slru.ghost, 0, NK);
            ch->slru.gring_n = ch->slru.gring_h = 0;
            for (int c0 = 0; c0 < ch->slru.ncls; c0++) ch->slru.cls[c0].win_pm = 0;
            ch->slru.had_prior_turn = 0; ch->slru.turn_pre_rows = 0;
            ch->placement.turn_weight = 0.f;
            ch->placement.fresh_turn = 0;
            ch->slru.t = 0; ch->slru.stamp = 0; ch->slru.decode = 0; ch->slru.rd_ar0 = ch->slru.rd_as0 = ch->slru.rd_af0 = ch->slru.rd_rej0 = ch->slru.rd_pp0 = ch->slru.rd_dp0 = 0;
            ch->slru.adm_recent = ch->slru.adm_seed = ch->slru.adm_free = ch->slru.rejected = ch->slru.prom_prot = ch->slru.demote_prot = 0;
            q38fx_slru_window_reset(&ch->slru);
            q38fx_slru_rebuild(ch, m);
        }
        ch->pr_wi = ch->pr_wn = 0; ch->pr_routes0 = ch->routes; ch->pr_reads0 = ch->pool_reads + ch->host_misses;
    }
    ch->pd_mode = pool_read_bus ? 2 : 0;
    ch->pd_dec = 0; ch->pd_bus = 0; ch->pd_now = 0; ch->pd_k = ch->pd_k0 = ch->pd_next = 0; ch->pd_rounds = 0; ch->pd_rows = 0;
    memset(ch->pd_t, 0, sizeof ch->pd_t); memset(ch->pd_n, 0, sizeof ch->pd_n); ch->pd_ms[0] = ch->pd_ms[1] = 0;
    ch->pool_cpu = !(pool_read_bus && pool_read_prefill_bus);
    ch->dm_read = 0; ch->stage_dirty = 1; ch->dm_rg_built = 0; ch->rows_stg_now = 0; ch->ans_snap_ready = 0; ch->ps_valid = 0; ch->pin_d2d_valid = 0;
    for (int i = 0; i <= L; i++) {
        if (ch->kv_valid) ch->kv_valid[i] = 0;
        if (ch->pk_valid) ch->pk_valid[i] = 0;
        if (ch->kv_host_synced) ch->kv_host_synced[i] = 0;
    }
    return rok && !cc_lost();
}
static int q38fx_promote_settle(Q38FlashChain *ch, Model *m, int n);
static int q38fx_moe_group_on(void);
static int q38fx_moe_group_max_for(const Q38FlashChain *ch);
static int q38fx_resc_asc(const void *a, const void *b) {
    const Q38SlruSort *x = (const Q38SlruSort *)a, *y = (const Q38SlruSort *)b;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    return x->id < y->id ? -1 : x->id > y->id ? 1 : 0;
}
static int q38fx_resc_desc(const void *a, const void *b) {
    const Q38SlruSort *x = (const Q38SlruSort *)a, *y = (const Q38SlruSort *)b;
    if (x->key != y->key) return x->key > y->key ? -1 : 1;
    return x->id < y->id ? -1 : x->id > y->id ? 1 : 0;
}
static int q38fx_arena_claim(Q38FlashChain *ch, Model *m, size_t new_floor, size_t keep) {
    if (!ch || !ch->ar_view || !ch->pool_of) return 0;
    new_floor &= ~(size_t)255u;
    if (new_floor >= ch->ar_floor) return 1;
    if (new_floor < keep || new_floor < ch->ar_pinned) return 0;
    const int E = m->c.experts;
    for (int r = 0; r < ch->ar_n; r++) {
        if (q38fx_slot_end(ch, r) > new_floor) {
            int k = ch->owner[r];
            if (k >= 0 && ch->pool_of[k] < 0) return 0;
        }
    }
    if (!cc_finish()) return 0;
    for (int p = 0; p < ch->npend; p++)
        if (ch->pend[p].ticket) while (!cc_host_up_done(ch->pend[p].ticket)) if (cc_lost()) return 0;
    if (ch->dm_read && !q38fx_promote_settle(ch, m, Q38FX_DM_ROWS + 1)) return 0;

    /* Before lending the tail of the arena, move hot experts into
     * vacant or colder slots of the same size below new_floor. With
     * promotion disabled, keep the restored placement unchanged. */
    if (ch->promo_rate > 0 && ch->slru.ready && cc_promo_scatter_ready() && ch->ar_n > 0) {
        Q38Slru *S = &ch->slru;
        uint32_t **hist = rt_counts_all();
        const int ncls = ch->ar_soff ? ch->ar_ncls : 1;
        Q38SlruSort *tail_s = (Q38SlruSort *)malloc((size_t)ch->ar_n * sizeof *tail_s);
        Q38SlruSort *pref_s = (Q38SlruSort *)malloc((size_t)ch->ar_n * sizeof *pref_s);
        if (tail_s && pref_s) {
            CcByteBatch bb; bb.n = 0;
            for (int cls = 0; cls < ncls; cls++) {
                int nt = 0, np = 0;
                for (int r = 0; r < ch->ar_n; r++) {
                    const int rc = ch->ar_soff ? (int)ch->ar_rcls[r] : 0;
                    if (rc != cls) continue;
                    const int k = ch->owner[r];
                    if (q38fx_slot_end(ch, r) > new_floor) {
                        if (k < 0) continue;
                        const uint64_t cu = S->conv_used[k] ? 1ull : 0ull;
                        const uint64_t pr = S->pre[k] < 0x3FFFu ? (uint64_t)S->pre[k] : 0x3FFFull;
                        const uint64_t ht = ch->heat[k] < 0xFFFFFFu ? (uint64_t)ch->heat[k] : 0xFFFFFFull;
                        const uint32_t h0 = (hist && hist[k / E]) ? hist[k / E][k % E] : 0u;
                        const uint64_t hi = h0 < 0xFFFFFFu ? (uint64_t)h0 : 0xFFFFFFull;
                        tail_s[nt++] = (Q38SlruSort){(1ull << 63) | (cu << 62) | (pr << 48) | (ht << 24) | hi, r};
                    } else {
                        if (k < 0) {
                            pref_s[np++] = (Q38SlruSort){0ull, r};
                        } else if (ch->pool_of[k] >= 0) {
                            const uint64_t cu = S->conv_used[k] ? 1ull : 0ull;
                            const uint64_t pr = S->pre[k] < 0x3FFFu ? (uint64_t)S->pre[k] : 0x3FFFull;
                            const uint64_t ht = ch->heat[k] < 0xFFFFFFu ? (uint64_t)ch->heat[k] : 0xFFFFFFull;
                            const uint32_t h0 = (hist && hist[k / E]) ? hist[k / E][k % E] : 0u;
                            const uint64_t hi = h0 < 0xFFFFFFu ? (uint64_t)h0 : 0xFFFFFFull;
                            pref_s[np++] = (Q38SlruSort){(1ull << 63) | (cu << 62) | (pr << 48) | (ht << 24) | hi, r};
                        }
                    }
                }
                if (nt == 0 || np == 0) continue;
                if (nt > 1) qsort(tail_s, (size_t)nt, sizeof *tail_s, q38fx_resc_desc);
                if (np > 1) qsort(pref_s, (size_t)np, sizeof *pref_s, q38fx_resc_asc);
                for (int ti = 0, pi = 0; ti < nt && pi < np; ti++, pi++) {
                    if (tail_s[ti].key <= pref_s[pi].key) break;
                    const int r = tail_s[ti].id, s = pref_s[pi].id;
                    const int k = ch->owner[r], o = ch->owner[s];
                    const int li = k / E;
                    int64_t gb = 0, db = 0;
                    if (!q38fx_pool_types(m, li, &gb, &db)) continue;
                    if (bb.n + 3 > 96) {
                        unsigned tk = 0;
                        if (!cc_promo_scatter(&bb, &tk)) { free(tail_s); free(pref_s); return 0; }
                        while (!cc_host_up_done(tk)) if (cc_lost()) { free(tail_s); free(pref_s); return 0; }
                        bb.n = 0;
                    }
                    char *dst = ch->ar_base + q38fx_slot_off(ch, s);
                    const char *src = ch->ar_base + q38fx_slot_off(ch, r);
                    bb.reg[bb.n++] = (CcByteReg){dst, src, (size_t)gb};
                    bb.reg[bb.n++] = (CcByteReg){dst + q38fx_slot_u(ch, li), src + q38fx_slot_u(ch, li), (size_t)gb};
                    bb.reg[bb.n++] = (CcByteReg){dst + q38fx_slot_d(ch, li), src + q38fx_slot_d(ch, li), (size_t)db};
                    if (o >= 0) {
                        ch->vslot[o] = -1;
                        if (ch->dm_read && ch->dm_res && ch->dm_host) {
                            ch->dm_res[o] = 2;
                            (void)q38fx_pool_entry(ch, m, o / E, ch->pool_of[o], &ch->dm_host[o]);
                            q38fx_mark_chg(ch, o);
                        }
                        ch->promo_victims++;
                    }
                    ch->owner[s] = k; ch->vslot[k] = s; ch->owner[r] = -1;
                    if (ch->dm_read && ch->dm_res && ch->dm_host) {
                        ch->dm_res[k] = 1;
                        q38fx_vram_entry(ch, s, li, &ch->dm_host[k]);
                        q38fx_mark_chg(ch, k);
                    }
                }
            }
            if (bb.n > 0) {
                unsigned tk = 0;
                if (!cc_promo_scatter(&bb, &tk)) { free(tail_s); free(pref_s); return 0; }
                while (!cc_host_up_done(tk)) if (cc_lost()) { free(tail_s); free(pref_s); return 0; }
            }
        }
        free(tail_s); free(pref_s);
    }

    for (int r = 0; r < ch->ar_n; r++) {
        if (q38fx_slot_end(ch, r) > new_floor) {
            int k = ch->owner[r];
            if (k >= 0) {
                ch->vslot[k] = -1; ch->owner[r] = -1;
                if (ch->dm_read && ch->dm_res && ch->dm_host) {
                    ch->dm_res[k] = 2;
                    (void)q38fx_pool_entry(ch, m, k / E, ch->pool_of[k], &ch->dm_host[k]);
                    q38fx_mark_chg(ch, k);
                }
                ch->promo_victims++;
            }
        }
    }
    ch->ar_floor = new_floor;
    if (ch->dm_read && ch->nchg > 0 && !q38fx_promote_settle(ch, m, Q38FX_DM_ROWS + 1)) return 0;
    ch->stage_dirty = 1;
    if (ch->slru.ready) q38fx_slru_rebuild(ch, m);
    return 1;
}
static int q38fx_arena_lower_floor(Q38FlashChain *ch, Model *m, size_t new_floor) {
    /* Permanent loans leave at least one third of the arena for experts. */
    return ch && q38fx_arena_claim(ch, m, new_floor, ch->ar_bytes / 3);
}
static int q38fx_stage_short(size_t layer, size_t bank) {
    return layer > bank && layer - bank > bank / 4;
}
static int q38fx_stage_pair_fits(size_t layer, size_t bank) {
    return bank >= layer - layer / 8;
}
/* Shared K/V can leave only the base staging allocation for the prompt.
 * During a grouped pass, temporarily use the replaceable part of the expert
 * arena for an entire layer. A decode graph keeps its original pointer. */
static size_t q38fx_prompt_stage_loan(const Q38FlashChain *ch) {
    if (!ch->kv_shared || !ch->ar_pinned || !ch->q38_auto || !ch->pool_lst ||
        !ch->dm_stage || ch->dm_stage_saved || ch->dm_stage_cap <= 0 ||
        !ch->pool_stride || ch->pool_stride > SIZE_MAX / (size_t)ch->dm_stage_cap ||
        ch->dm_stage_size != cc_bytes(ch->dm_stage) || q38fx_stage_mb_env() ||
        getenv("COLI_CUDA_STAGE_EXTRA_MB") || getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") ||
        getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS")) return 0;
    const size_t bytes = (size_t)ch->dm_stage_cap * ch->pool_stride;
    if (q38fx_stage_short(bytes, ch->dm_stage_size)) return bytes;
    /* Fixed experts can leave a bank above the small-batch cutoff but
     * below the coverage needed for a pair. The loan planner still
     * checks the free KV suffix and the actual slots before copying. */
    return ch->fixed_table && q38fx_fast_link(ch) &&
           !q38fx_stage_pair_fits(bytes, ch->dm_stage_size) ? bytes : 0;
}
static int q38fx_ring_on(void);
/* With almost all weights staged, a full pair can use both chunks
 * without pushing its shared experts back across the link. */
static int q38fx_full_stage_pair(const Q38FlashChain *ch) {
    if (!ch->pool_stride || ch->dm_stage_cap < 1 ||
        ch->pool_stride > SIZE_MAX / (size_t)ch->dm_stage_cap || !q38fx_fast_link(ch)) return 0;
    const size_t layer = ch->pool_stride * ch->dm_stage_cap;
    return q38fx_stage_pair_fits(layer, ch->dm_stage_size);
}
/* A pair of chunks on a small split cache gets very little coverage
 * from the speculative banks. Let the regular FIFO use the whole stage. */
static int q38fx_split_fifo(const Q38FlashChain *ch, int rows, int group) {
    return ch->kv_shared && ch->ar_pinned && ch->q38_auto &&
        ch->ar_n > 0 && (ch->ar_n < Q38_KEYS / 8 || q38fx_full_stage_pair(ch)) &&
        ch->pool_n < Q38_KEYS && !ch->promo_partial && rows == 2048 && group == 2 * rows &&
        !q38fx_routegate_r_env() && !getenv("COLI_CUDA_CHAIN_ROUTEGATE") &&
        !getenv("COLI_CUDA_CHAIN_LM_TAIL") && !getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS");
}
/* An isolated pair can have a full staging bank on loan. Both chunks
 * share the same expert table, including an incomplete second chunk.
 * Do not give the speculative router half of that temporary bank. */
static int q38fx_loan_fifo(const Q38FlashChain *ch, int rows, int n) {
    return rows == 2048 && n > rows && n <= 2 * rows && ch->fixed_table &&
           ch->dm_stage_saved && ch->dm_fifo_built && q38fx_full_stage_pair(ch) &&
           q38fx_split_fifo(ch, rows, 2 * rows);
}
static int q38fx_mapped_pressure(const Q38FlashChain *ch, int layers, int experts);
static int q38fx_staged_group_allowed(const Q38FlashChain *ch, int n, int rows);
/* Keep the staging bank intact and put the group's output in the idle
 * chunk buffer. Three chunks can fit even when the usual four cannot.
 * Under heavy staging pressure, use the space after four chunks for
 * additional gate/up pairs instead of allocating a separate down bank. */
static int q38fx_backed_outputs(Q38FlashChain *ch, Model *m, int rows, int segment) {
    const int backed = ch->pool_n == Q38_KEYS && !ch->ar_pinned;
    const int short_pair = rows == 2048 && segment > rows && segment <= 2 * rows &&
        !backed && !g_q38fx_mapped_stage && !ch->fixed_table && !ch->dm_stage_saved &&
        ch->init_ar_n > 0 && ch->init_ar_n < Q38_KEYS / 8 && !q38fx_full_stage_pair(ch);
    if (rows != 2048 || segment <= rows || !ch->kv_shared || !ch->q38_auto ||
        (segment < 4 * rows && !short_pair && (!backed || g_q38fx_mapped_stage)) ||
        (!backed && (!ch->ar_pinned || ch->pool_n >= Q38_KEYS)) ||
        ch->promo_partial || ch->mtp_on || !ch->dm_stage ||
        !ch->hyper || !ch->dm_hid || ch->mg_y || ch->hyper_all || ch->verify_active ||
        !q38fx_fast_link(ch) || !q38fx_moe_group_on() || !cc_moe_cols_ready() || !cc_slice_ready() ||
        !q38_cuda_option("COLI_CUDA_Q38_GROUP_FIT", 1) || q38fx_routegate_r_env() ||
        getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") || getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS") ||
        getenv("COLI_CUDA_CHAIN_ROUTEGATE") || getenv("COLI_CUDA_CHAIN_LM_TAIL")) return 0;
    const Cfg *c = &m->c;
    const size_t chunk = (size_t)rows * c->hc_width * sizeof(float);
    const size_t keep = ch->ar_pinned > ch->ar_bytes / 3 ? ch->ar_pinned : ch->ar_bytes / 3;
    const size_t room = ch->ar_perm_lo > keep ? ch->ar_perm_lo - keep : 0;
    if (room < 3 * chunk) return 0;
    const int four = room >= 4 * chunk;
    const int pair = four && q38fx_full_stage_pair(ch);
    /* Eight residuals alone cannot hold a routed group. The regular
     * planner also needs both row matrices. With high mapped traffic
     * keep staging in four chunks until those matrices fit as well. */
    if (room >= 8 * chunk &&
        (backed || ch->fixed_table || pair ||
         room - 8 * chunk >= (size_t)8 * rows * c->hidden * 2 * sizeof(float))) return 0;
    /* A complete layer needs no extra gate/up bank. After a temporary
     * loan the table may still need rebuilding, but an entire layer of
     * the widest slots also guarantees coverage. The pair check guards
     * the multiplication and excludes slow links. */
    const int full = four && !ch->fixed_batch && q38fx_staged_group_allowed(ch, 4 * rows, rows) &&
        ((pair && ((ch->dm_fifo_built && ch->dm_fifo_bytes) ||
            ch->dm_stage_size >= ch->pool_stride * (size_t)ch->dm_stage_cap)) ||
         (!backed && ch->dm_fifo_built && room < 5 * chunk &&
          !q38fx_mapped_pressure(ch, c->layers, c->experts)));
    if (four && (!ch->own || ch->dm_stage_down || !cc_fetch_stage_ready() || !q38fx_stage_fifo_on() ||
                 !q38fx_ring_on() || !q38_cuda_option("COLI_CUDA_Q38_PHASE_STAGE", 1) ||
                 (!full && !q38fx_mapped_pressure(ch, c->layers, c->experts)))) return 0;
    /* A partial final chunk needs the same input stride but no
     * storage for the chunks that would have followed it. */
    if (short_pair && (!four || full || !q38fx_staged_group_allowed(ch, segment, rows))) return 0;
    const int n = (backed || short_pair) && segment < 4 * rows ? ((segment + rows - 1) / rows) * rows :
                  (four ? 4 : 3) * rows;
    const size_t bytes = (size_t)n * c->hidden * sizeof(float);
    const size_t stream_bytes = (size_t)n * c->hc_width * sizeof(float);
    /* With a complete host pool, the arena can hold both the residuals
     * and all routed inputs. Leave the incomplete transfer bank free for
     * the two projection passes, and keep the usual decode floor. */
    if (backed && (!four || full || ch->mg_x || ch->dm_stage_saved || ch->wide_group ||
                   ch->dm_fifo_bytes || !q38fx_staged_group_allowed(ch, n, rows) ||
                   bytes > room - stream_bytes)) return 0;
    if (bytes > cc_bytes(ch->hyper) ||
        cc_moe_hid_floats(n, c->topk, four ? 128 : 384, c->inter, c->experts) * sizeof(float) > cc_bytes(ch->dm_hid)) return 0;
    const size_t extra = backed ? bytes : four && !full && q38_cuda_option("COLI_CUDA_Q38_PHASE_EXTRA", 1) ?
                         (room - stream_bytes) & ~(size_t)255 : 0;
    const size_t start = ch->ar_perm_lo - stream_bytes - extra;
    CcBuf *streams = cc_slice(ch->ar_view, start, stream_bytes);
    CcBuf *outputs = cc_slice(ch->hyper, 0, bytes);
    CcBuf *tail = extra ? cc_slice(ch->ar_view, start + stream_bytes, extra) : NULL;
    if (!streams || !outputs || (extra && !tail) || !q38fx_arena_claim(ch, m, start, keep)) {
        cc_free(tail);
        cc_free(streams);
        cc_free(outputs);
        return 0;
    }
    ch->ar_scratch_lo = start;
    ch->ar_scratch_active = 1;
    ch->hyper_all = streams;
    ch->mg_y = outputs;
    if (backed) {
        ch->mg_x = tail;
        ch->ar_input_rows = n;
    } else ch->lm_gu_tail = tail;
    ch->ar_output_rows = n;
    ch->ar_min_cols = full || backed ? 128 : 384;
    return 1;
}
/* Only the mapped host planes own persistent K/V. The compact prefill
 * finishes all attention rows before it packs the expert inputs. Early
 * routing, KV prefetch and dense window copies use wider chunks. */
static int q38fx_window_io(const Q38FlashChain *ch, int rows, size_t in, size_t out) {
    return rows == Q38FX_SHORT_ROWS && ch->kv_shared && !ch->verify_active && !ch->kv_want &&
           !ch->placement.active && !ch->mtp_on && !ch->kv_next && !ch->dm_stage_down &&
           ch->kv_window_k && ch->kv_window_v && in && out &&
           cc_bytes(ch->kv_window_k) >= in && cc_bytes(ch->kv_window_v) >= out;
}
/* The number of fixed experts varies with the available host pages.
 * A few more fixed slots need not cost a whole prompt group. */
static size_t q38fx_window_bank(size_t room, size_t scratch, size_t stride) {
    if (room <= scratch) return 0;
    const size_t left = (room - scratch) & ~(size_t)255;
    const size_t bank = left < (24u << 20) ? left : (24u << 20);
    return bank >= (8u << 20) && stride && stride <= bank / 3 ? bank : 0;
}
static int q38fx_arena_scratch_borrow(Q38FlashChain *ch, Model *m, int *segment, int rows) {
    int seg = *segment;
    if (!ch || !ch->ar_view || seg <= rows) return 0;
    q38fx_arena_scratch_release(ch, m);
    if (q38fx_backed_outputs(ch, m, rows, seg)) {
        *segment = ch->ar_output_rows;
        return 1;
    }
    const Cfg *c = &m->c;
    const int H = c->hidden, W = c->hc_width, C = c->hc_count, K = c->topk;
    const int compact = g_q38fx_compact && ch->kv_shared && ch->ar_pinned && ch->pool_lst &&
        ch->q38_auto && !ch->promo_partial && !ch->mtp_on && rows == Q38FX_SHORT_ROWS &&
        q38fx_moe_group_on() && cc_moe_cols_ready();
    const int window_group = compact && ch->kv_stage_store && !ch->dm_stage_saved &&
        !ch->rows_stg_now && !ch->pd_stg && ch->dm_stage == ch->dec_stage &&
        q38fx_window_io(ch, rows, 1, 1) && !getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") &&
        !getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS") && q38_cuda_option("COLI_CUDA_Q38_GROUP_FIT", 1);
    const int max_group = window_group ? Q38FX_WINDOW_GROUP : Q38FX_SHORT_GROUP;
    if (compact && seg > max_group) seg = max_group;
    const int gmax = q38fx_moe_group_max_for(ch);
    size_t stage = q38fx_prompt_stage_loan(ch);
    int original_seg = 0, compact_cols = 0;
    /* A split pool can have space for a complete layer and a larger
     * group if its inputs use the decode bank while prefill stages in
     * the arena. Never shrink a segment or drop a staged weight to do it. */
    const int split_loan = stage && rows == 2048 &&
        !ch->pd_stg && !ch->rows_stg_now && ch->dm_stage == ch->dec_stage &&
        !ch->mtp_on && !ch->promo_partial && ch->pool_n < Q38_KEYS && q38fx_fast_link(ch) &&
        q38_cuda_option("COLI_CUDA_Q38_GROUP_FIT", 1) && cc_moe_cols_ready();
    const int larger = seg > gmax && gmax > rows && seg <= 32768;
    int input_loan = split_loan && larger;
    /* Before KV growth a split pool can hold all rows without moving
     * the staging bank. Recheck the arena floor on every forward. */
    int joined = larger && rows == 2048 && ch->ar_pinned && !ch->kv_shared && ch->dm_stage &&
        ch->q38_auto && ch->pool_n < Q38_KEYS && !ch->mtp_on && !ch->promo_partial && !ch->verify_active &&
        q38fx_fast_link(ch) && cc_moe_cols_ready() && !getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") &&
        !getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS") && q38_cuda_option("COLI_CUDA_Q38_GROUP_FIT", 1);
    /* The old decode bank can be smaller than the group's input.
     * A suffix loan can still cover all inputs and the replacement
     * stage together. Try that layout before splitting the group. */
    if (input_loan && ch->kv_shared && !ch->verify_active &&
        (size_t)seg * H * sizeof(float) > ch->dm_stage_size) {
        input_loan = 0;
        joined = 1;
    }
    /* A complete group can overlap the next layer's copies. With all experts
     * backed by the pinned pool, lend more slots only until prefill ends.
     * Keep explicit segment sizes and the normal decode floor unchanged. */
    const int flexible = seg > 2 * rows && gmax >= seg && ch->q38_auto && ch->placement.prior &&
        ch->pool_n == Q38_KEYS && !ch->promo_partial && !ch->mtp_on && q38fx_fast_link(ch) &&
        !getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS") && !getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") &&
        q38_cuda_option("COLI_CUDA_Q38_GROUP_FIT", 1);
    if (flexible && rows == 2048 && (ch->kv_window_k || ch->kv_want) && seg > 8 * rows && seg < 32768 &&
        ch->prompt_end > 65536 + 256) {
        const int group = q38fx_large_group(m, ch->prompt_end);
        if (group > 0 && group < 32768) compact_cols = 256;
    }
plan_group: ;
    const int want_g = (q38fx_moe_group_on() && gmax > rows) ? (input_loan || joined || seg < gmax ? seg : gmax) : 0;
    const int all_cols = (H + 127) / 128 * 128;
    const int min_cols = H < 512 ? all_cols : compact ? 128 : input_loan ? 256 : compact_cols ? compact_cols : 512;
    /* Sliced CPU down can use the existing row scratch. Paying for
     * another full-width group would displace more than 500 MiB of
     * resident experts at 4096 rows. */
    const int slice = ch->placement.prior && q38_cuda_option("COLI_CUDA_Q38_SLICE_DOWN", ch->q38_auto) &&
                      H == 2560 && K == 10 &&
                      c->experts == 512 && c->inter == 640 && ch->dm_hid &&
                      cc_bytes(ch->dm_hid) >= cc_moe_hid_floats(want_g, K, min_cols, c->inter, c->experts) * 4;
    const int pair_loan = stage && ((ch->fixed_batch && seg == 2 * rows) ||
        (ch->fixed_table && q38fx_fast_link(ch) && seg > rows && seg <= 2 * rows));
    const int pref_cols = !slice && !compact && !pair_loan && want_g <= 4096 ? all_cols : min_cols;

    const size_t b_hyp = q38fx_pad256((size_t)seg * W * 4);
    size_t b_hid = 0, b_mgx = 0, b_mgy = 0, b_mgi = 0, b_mgid = 0, b_mgw = 0;
    int group_loan = (want_g > rows);
    if (group_loan) {
        size_t need_hid = cc_moe_hid_floats(want_g, K, pref_cols, c->inter, c->experts) * 4;
        if (!ch->dm_hid || need_hid > cc_bytes(ch->dm_hid)) b_hid = q38fx_pad256(need_hid);
        b_mgx = q38fx_pad256((size_t)want_g * H * 4);
        b_mgy = q38fx_pad256((size_t)want_g * H * 4);
        b_mgi = q38fx_pad256((size_t)want_g * C * 4);
        b_mgid = q38fx_pad256((size_t)want_g * K * 4);
        b_mgw = q38fx_pad256((size_t)want_g * K * 4);
    }
    /* The dense cache spans multiple chunks in the first pass, which
     * needs the whole workspace. Only a separate loan can hold it. */
    const size_t dense = group_loan && seg >= 2 * rows && q38fx_in_ws(ch, ch->dm_hid) &&
                         q38_cuda_option("COLI_CUDA_Q38_DENSE_CACHE", ch->q38_auto) ?
                         q38fx_pad256(cc_bytes(ch->dm_hid)) : 0;
    if (b_hid < dense) b_hid = dense;
    const int window_hid = window_group && seg > Q38FX_SHORT_GROUP && want_g == seg && b_hid &&
                           b_hid <= cc_bytes(ch->kv_stage_store);
    const int staged_io = !window_hid && compact && group_loan && q38fx_window_io(ch, rows, b_mgx, b_mgy);
    if (staged_io) b_mgx = b_mgy = 0;
    size_t tot = b_hyp + b_hid + b_mgx + b_mgy + b_mgi + b_mgid + b_mgw;
    if (group_loan && pref_cols > min_cols && (tot >= ch->ar_perm_lo || ch->ar_perm_lo - tot < ch->ar_bytes / 3)) {
        size_t need_min = cc_moe_hid_floats(want_g, K, min_cols, c->inter, c->experts) * 4;
        b_hid = (!ch->dm_hid || need_min > cc_bytes(ch->dm_hid)) ? q38fx_pad256(need_min) : 0;
        if (b_hid < dense) b_hid = dense;
        tot = b_hyp + b_hid + b_mgx + b_mgy + b_mgi + b_mgid + b_mgw;
    }
    size_t keep = ch->ar_bytes / (flexible && group_loan ? 8 : 3);
    if (keep < ch->ar_pinned) keep = ch->ar_pinned;
    if (joined && (!group_loan || tot > ch->ar_perm_lo || ch->ar_perm_lo - tot < keep ||
                   stage > ch->ar_perm_lo - tot - keep)) {
        joined = 0;
        goto plan_group;
    }
    if (input_loan) {
        const size_t room = ch->ar_perm_lo > keep ? ch->ar_perm_lo - keep : 0;
        if (!group_loan || !b_mgx || b_mgx > ch->dm_stage_size ||
            stage > room || tot - b_mgx > room - stage) {
            input_loan = 0;
            goto plan_group;
        }
        tot -= b_mgx;
        /* A full layer and the inputs have priority. If the ordinary
         * 512-column slice also fits, use it to halve the number of
         * passes over the down projection without allocating a buffer. */
        if (b_hid && H >= 512) {
            const size_t regular = q38fx_pad256(cc_moe_hid_floats(want_g, K, 512, c->inter, c->experts) * 4);
            if (regular > b_hid && regular - b_hid <= room - stage - tot) {
                tot += regular - b_hid;
                b_hid = regular;
            }
        }
    }
    /* The window loan holds the intermediate instead of the two row
     * matrices. Put those in the arena with a short transfer bank. Never
     * displace pinned experts or split an ordinary prompt to do so. */
    if (window_hid) {
        const size_t room = ch->ar_perm_lo > keep ? ch->ar_perm_lo - keep : 0;
        const size_t bank = q38fx_window_bank(room, tot - b_hid, ch->pool_stride);
        if (!bank) {
            seg = ((seg - 1) / rows) * rows;
            goto plan_group;
        }
        tot -= b_hid;
        stage = bank;
    }
    const int dense_pair = !stage && q38fx_split_fifo(ch, rows, 2 * rows) &&
        q38fx_full_stage_pair(ch) && !getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX");
    if ((flexible || (ch->ar_pinned && !getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS"))) &&
        group_loan && (seg >= 4 * rows || (dense_pair && seg == 3 * rows)) &&
        (tot >= ch->ar_perm_lo || ch->ar_perm_lo - tot < keep)) {
        if (compact || (dense_pair && seg >= 3 * rows && seg <= 4 * rows))
            seg = ((seg - 1) / rows) * rows;
        else
            seg = seg / (2 * rows) * rows;
        goto plan_group;
    }
    int hid_on_stage = window_hid;
    if (stage && !window_hid) {
        const size_t room = ch->ar_perm_lo > keep ? ch->ar_perm_lo - keep : 0;
        /* Once staging moves to the arena the old buffer is idle. Use it
         * for a short group's intermediate or to avoid shrinking a group. */
        if (!input_loan && group_loan && b_hid && b_hid <= ch->dm_stage_size && !ch->pd_stg &&
            ch->dm_stage == ch->dec_stage && !ch->rows_stg_now &&
            tot <= room && (stage > room - tot || seg < 8 * rows || compact_cols)) {
            hid_on_stage = 1;
            tot -= b_hid;
        }
        if (!group_loan || tot > room || stage > room - tot) {
            if (group_loan && seg >= 8 * rows && stage < room) {
                /* Eight chunks at 128 columns and six at 384 need the same
                 * intermediate space apart from the sort. Try the larger
                 * group first. A large bank can leave a few weights
                 * mapped when that avoids another pass over the layer. */
                const int half_up = ((seg - 1) / (2 * rows) + 1) * rows;
                if (split_loan && !compact_cols && want_g == 8 * rows &&
                    (seg == want_g || half_up == want_g) && H >= 512 &&
                    !ch->verify_active && !q38fx_routegate_r_env() &&
                    !getenv("COLI_CUDA_CHAIN_ROUTEGATE") && !getenv("COLI_CUDA_CHAIN_LM_TAIL") &&
                    dense <= ch->dm_stage_size) {
                    /* Each array is 256-byte aligned at these row counts. */
                    for (int n = want_g; n >= 6 * rows && n >= half_up; n -= 2 * rows) {
                        const int cols = n == want_g ? 128 : 384;
                        const size_t scratch = (size_t)n * (W + 2 * H + C + 2 * K) * sizeof(float);
                        const size_t hid = cc_moe_hid_floats(n, K, cols, c->inter, c->experts) * sizeof(float);
                        if (scratch > room || q38fx_pad256(hid) > ch->dm_stage_size) continue;
                        if (stage > room - scratch) {
                            /* Only trim a split bank when there are still more
                             * slots than a projection batch and at least seven
                             * eighths of a layer. Each layer checks its own
                             * stride when constructing the transfer table. */
                            const size_t fit = (room - scratch) & ~(size_t)255;
                            if (n != want_g || ch->fixed_table || !ch->pool_stride ||
                                fit <= ch->dm_stage_size || fit / ch->pool_stride <= Q38_CUDA_BATCH_SLOTS ||
                                !q38fx_stage_pair_fits(stage, fit)) continue;
                            stage = fit;
                        }
                        /* Rounding the first half down can leave two groups
                         * and a small third one. Try the rounded-up half at
                         * full width before narrowing its projection. */
                        if (seg == want_g) compact_cols = cols;
                        seg = n;
                        goto plan_group;
                    }
                }
                if (!original_seg) original_seg = seg;
                seg = seg / (2 * rows) * rows;
                goto plan_group;
            }
            /* A short final segment can use most of a layer even when
             * the last few experts cannot fit. Only split a segment
             * when the staging gain is still substantial. */
            const size_t available = group_loan && room > tot ? (room - tot) & ~(size_t)255 : 0;
            if (available > ch->dm_stage_size &&
                available - ch->dm_stage_size > ch->dm_stage_size / 4 &&
                available - ch->dm_stage_size >= (stage - ch->dm_stage_size) / 2) {
                stage = available;
            } else if (group_loan && seg > 4 * rows && stage < room) {
                /* A final segment can be one chunk short of the usual
                 * eight. Keep at least four chunks together and try that
                 * layout before reverting to the original staging bank. */
                if (!original_seg) original_seg = seg;
                seg = 4 * rows;
                goto plan_group;
            } else {
                stage = 0;
                if (hid_on_stage) { tot += b_hid; hid_on_stage = 0; }
                if (original_seg) { seg = original_seg; goto plan_group; }
            }
        }
    }
    size_t down = 0;
    /* A tail too small to hold an entire staging bank can still hold
     * down while gate and up stay in the original allocation. Only
     * accept this if no layer would have to stage fewer experts. */
    if (!stage && seg > 2 * rows && seg < 4 * rows && group_loan &&
        q38fx_split_fifo(ch, rows, 2 * rows) && q38fx_prompt_stage_loan(ch) &&
        q38fx_stage_fifo_on() && q38fx_ring_on() && cc_fetch_stage_ready() &&
        (tot >= ch->ar_perm_lo || ch->ar_perm_lo - tot < keep)) {
        const size_t pair = q38fx_pad256((size_t)2 * rows * W * 4);
        const size_t room = ch->ar_perm_lo > keep ? ch->ar_perm_lo - keep : 0;
        if (pair < room && room - pair > ch->dm_stage_size / 2) {
            seg = 2 * rows;
            goto plan_group;
        }
    }
    /* Up to four chunks, keep a separate down bank when there is
     * enough backed storage. At the boundary, three chunks can cover
     * more experts per stage without reducing the attention row size. */
    const int short_group = seg >= 3 * rows && seg <= 4 * rows && rows == 2048 &&
        ch->ar_n > 0 && ch->ar_n < Q38_KEYS / 5 && !ch->promo_partial && !ch->dm_stage_saved &&
        !q38fx_routegate_r_env() && !getenv("COLI_CUDA_CHAIN_ROUTEGATE") && !getenv("COLI_CUDA_CHAIN_LM_TAIL");
    if (!stage && !ch->dm_stage_down && (short_group || q38fx_split_fifo(ch, rows, seg)) &&
        q38fx_prompt_stage_loan(ch) && q38fx_stage_fifo_on() && q38fx_ring_on() &&
        cc_fetch_stage_ready()) {
        const size_t room = ch->ar_perm_lo > keep ? ch->ar_perm_lo - keep : 0;
        if (seg == 4 * rows && tot <= room && room - tot < ch->dm_stage_size * 3 / 4 &&
            tot * 3 / 4 < room && room - tot * 3 / 4 > ch->dm_stage_size * 3 / 4) {
            seg = 3 * rows;
            goto plan_group;
        }
        const size_t scratch = tot <= room ? tot : b_hyp;
        const size_t left = scratch < room ? (room - scratch) & ~(size_t)255 : 0;
        if (left > ch->dm_stage_size / 2) {
            down = left < ch->dm_stage_size ? left : ch->dm_stage_size;
            for (int i = 0; i < c->layers; ++i) {
                int64_t gb = 0, db = 0;
                if (!ch->pool_lst[i] || !q38fx_pool_types(m, i, &gb, &db) || gb <= 0 || db <= 0 ||
                    down / Q38FX_PAD(db) < ch->dm_stage_size / ch->pool_lst[i]) { down = 0; break; }
            }
            if (down && scratch != tot) { group_loan = 0; tot = scratch; }
        }
    }
    tot += stage + down;
    if (tot >= ch->ar_perm_lo || !q38fx_arena_claim(ch, m, ch->ar_perm_lo - tot, keep)) {
        stage = down = 0;
        /* If full G=want_g loan exceeds 2/3 arena on a tight card, still borrow hyper_all alone */
        group_loan = 0; b_hid = b_mgx = b_mgy = b_mgi = b_mgid = b_mgw = 0; tot = b_hyp;
        if (tot >= ch->ar_perm_lo || !q38fx_arena_lower_floor(ch, m, ch->ar_perm_lo - tot)) return 0;
    }
    ch->ar_scratch_lo = ch->ar_perm_lo - tot;
    ch->ar_scratch_active = 1;
    size_t off = ch->ar_scratch_lo;
    cc_free(ch->hyper_all);
    ch->hyper_all = cc_slice(ch->ar_view, off, (size_t)seg * W * 4); off += b_hyp;
    if (!ch->hyper_all) { q38fx_arena_scratch_release(ch, m); return 0; }
    if (group_loan) {
        if (b_hid > 0) {
            ch->dm_hid_base = ch->dm_hid;
            ch->ar_hid_loan = 1;
            if (window_hid) {
                ch->dm_hid = cc_slice(ch->kv_stage_store, 0, b_hid);
                ch->ar_window_io = 1;
            } else if (hid_on_stage) {
                /* The compact stripe is a minimum. An idle bank can
                 * cover a wider stripe without taking any more slots. */
                const size_t bytes = split_loan && compact_cols ? ch->dm_stage_size : b_hid;
                ch->dm_hid = cc_slice(ch->dm_stage, 0, bytes);
            }
            else { ch->dm_hid = cc_slice(ch->ar_view, off, b_hid); off += b_hid; }
        }
        cc_free(ch->mg_x);
        ch->ar_min_cols = input_loan ? 256 : compact_cols;
        if (input_loan || joined) ch->ar_input_rows = want_g;
        if (staged_io) {
            ch->ar_window_io = 1;
            ch->mg_x = cc_slice(ch->kv_window_k, 0, (size_t)want_g * H * 4);
        } else if (input_loan) {
            ch->mg_x = cc_slice(ch->dm_stage, 0, (size_t)want_g * H * 4);
        } else {
            ch->mg_x = cc_slice(ch->ar_view, off, (size_t)want_g * H * 4);
            off += b_mgx;
        }
        cc_free(ch->mg_y);
        ch->mg_y = staged_io ? cc_slice(ch->kv_window_v, 0, (size_t)want_g * H * 4) :
                               cc_slice(ch->ar_view, off, (size_t)want_g * H * 4);
        off += b_mgy;
        cc_free(ch->mg_inj); ch->mg_inj = cc_slice(ch->ar_view, off, (size_t)want_g * C * 4); off += b_mgi;
        cc_free(ch->mg_ids); ch->mg_ids = cc_slice(ch->ar_view, off, (size_t)want_g * K * 4); off += b_mgid;
        cc_free(ch->mg_w);   ch->mg_w   = cc_slice(ch->ar_view, off, (size_t)want_g * K * 4); off += b_mgw;
        if (!ch->dm_hid || !ch->mg_x || !ch->mg_y || !ch->mg_inj || !ch->mg_ids || !ch->mg_w) {
            q38fx_arena_scratch_release(ch, m);
            return 0;
        }
    }
    if (down && (ch->dm_stage_down = cc_slice(ch->ar_view, ch->ar_perm_lo - down, down))) {
        ch->stage_dirty = 1; ch->dm_rg_built = 0;
    }
    if (stage) {
        CcBuf *slot = cc_slice(ch->ar_view, ch->ar_perm_lo - stage, stage);
        if (!slot && (hid_on_stage || input_loan)) { q38fx_arena_scratch_release(ch, m); return 0; }
        if (slot) {
            ch->dm_stage_saved = ch->dm_stage;
            ch->dm_stage = slot;
            ch->dm_stage_size = stage;
            ch->stage_dirty = 1;
            ch->dm_rg_built = 0;
        }
    }
    if (compact && group_loan) ch->ar_min_cols = min_cols;
    *segment = seg;
    return 1;
}
/* These are prompt-only buffers. When a split pool leaves too little
 * loanable space they are standalone device allocations. Return them
 * before graph capture as well as when returning arena slices. */
static void q38fx_prompt_buffers_free(Q38FlashChain *ch) {
    ch->ar_min_cols = 0;
    cc_free(ch->lm_gu_tail); ch->lm_gu_tail = NULL;
    cc_free(ch->hyper_all); ch->hyper_all = NULL;
    cc_free(ch->mg_x); ch->mg_x = NULL;
    cc_free(ch->mg_y); ch->mg_y = NULL;
    cc_free(ch->mg_inj); ch->mg_inj = NULL;
    cc_free(ch->mg_ids); ch->mg_ids = NULL;
    cc_free(ch->mg_w); ch->mg_w = NULL;
}
static void q38fx_arena_scratch_release(Q38FlashChain *ch, Model *m) {
    if (!ch || !ch->ar_scratch_active) return;
    (void)cc_finish();
    q38fx_prompt_buffers_free(ch);
    if (ch->dm_stage_down) {
        cc_free(ch->dm_stage_down); ch->dm_stage_down = NULL;
        ch->stage_dirty = 1; ch->dm_rg_built = ch->prefill_stage_valid = 0;
    }
    if (ch->dm_stage_saved) {
        cc_free(ch->dm_stage_rg); ch->dm_stage_rg = NULL;
        cc_free(ch->dm_stage);
        ch->dm_stage = ch->dm_stage_saved; ch->dm_stage_saved = NULL;
        ch->dm_stage_size = cc_bytes(ch->dm_stage);
        ch->stage_dirty = 1;
        ch->dm_rg_built = 0;
        ch->prefill_stage_valid = 0;
    }
    if (ch->ar_hid_loan) {
        cc_free(ch->dm_hid);
        ch->dm_hid = ch->dm_hid_base;
        ch->dm_hid_base = NULL;
        ch->ar_hid_loan = 0;
    }
    ch->ar_scratch_lo = ch->ar_perm_lo;
    ch->ar_floor = ch->ar_perm_lo;
    ch->ar_input_rows = ch->ar_output_rows = ch->ar_window_io = 0;
    ch->ar_scratch_active = 0;

    /* Under PROMOTE=0 (pr=0), deterministically restore warm-start owners into the released slots */
    if (m && ch->promo_rate <= 0 && ch->init_owner && ch->pool_of) {
        const int E = m->c.experts;
        enum { RB = 32 };
        void *ud[3 * RB]; const void *us[3 * RB]; size_t ub[3 * RB];
        int br[RB], bk[RB], nb = 0, nu = 0;
        unsigned tk_arr[64]; int ntk = 0;
        if (cc_begin()) {
            for (int r = 0; r < ch->init_ar_n; r++) {
                if (!q38fx_slot_usable(ch, r) || ch->owner[r] >= 0) continue;
                int k0 = ch->init_owner[r];
                if (k0 < 0 || ch->vslot[k0] >= 0) continue;
                int li = k0 / E; int64_t gb = 0, db = 0;
                const char *src = q38fx_pool_host(ch, k0);
                if (!src || !q38fx_pool_types(m, li, &gb, &db)) continue;
                char *dst = ch->ar_base + q38fx_slot_off(ch, r);
                ud[nu] = dst; us[nu] = src; ub[nu] = (size_t)gb; nu++;
                ud[nu] = dst + q38fx_slot_u(ch, li); us[nu] = src + Q38FX_PAD(gb); ub[nu] = (size_t)gb; nu++;
                ud[nu] = dst + q38fx_slot_d(ch, li); us[nu] = src + 2 * Q38FX_PAD(gb); ub[nu] = (size_t)db; nu++;
                br[nb] = r; bk[nb] = k0; nb++;
                if (nb == RB) {
                    unsigned tk = 0;
                    if (cc_host_up_many(ud, us, ub, nu, &tk)) {
                        for (int m0 = 0; m0 < nb; m0++) {
                            int rs = br[m0], ks = bk[m0];
                            ch->owner[rs] = ks; ch->vslot[ks] = rs;
                            if (ch->dm_read && ch->dm_res && ch->dm_host) {
                                ch->dm_res[ks] = 1;
                                q38fx_vram_entry(ch, rs, ks / E, &ch->dm_host[ks]);
                                q38fx_mark_chg(ch, ks);
                            }
                        }
                        tk_arr[ntk++] = tk;
                        if (ntk == 64) {
                            (void)cc_submit(1);
                            for (int j = 0; j < ntk; j++) if (tk_arr[j]) while (!cc_host_up_done(tk_arr[j])) if (cc_lost()) break;
                            ntk = 0; (void)cc_begin();
                        }
                    }
                    nu = 0; nb = 0;
                }
            }
            if (nb > 0) {
                unsigned tk = 0;
                if (cc_host_up_many(ud, us, ub, nu, &tk)) {
                    for (int m0 = 0; m0 < nb; m0++) {
                        int rs = br[m0], ks = bk[m0];
                        ch->owner[rs] = ks; ch->vslot[ks] = rs;
                        if (ch->dm_read && ch->dm_res && ch->dm_host) {
                            ch->dm_res[ks] = 1;
                            q38fx_vram_entry(ch, rs, ks / E, &ch->dm_host[ks]);
                            q38fx_mark_chg(ch, ks);
                        }
                    }
                    tk_arr[ntk++] = tk;
                }
            }
            (void)cc_submit(1);
            for (int j = 0; j < ntk; j++) if (tk_arr[j]) while (!cc_host_up_done(tk_arr[j])) if (cc_lost()) break;
            if (ch->dm_read && ch->nchg > 0) (void)q38fx_promote_settle(ch, m, Q38FX_DM_ROWS + 1);
        }
    }
    ch->stage_dirty = 1;
    if (m && ch->slru.ready) q38fx_slru_rebuild(ch, m);
}
static int q38fx_settle_emit(Q38FlashChain *ch) {
    if (!ch->nchg) { ch->settle_pend = 0; return 1; }
    static const CcExpert none;
    const size_t F = sizeof(CcExpert) / 4;
    const int tabd = ch->pool_cpu && ch->dm_tabd;
    CcRegion *rg = ch->dm_tabu && (!tabd || ch->dm_tabdu) ? (CcRegion *)malloc((size_t)ch->nchg * sizeof *rg) : NULL;
    int ok = 1;
    if (rg) {
        CcExpert *tu = (CcExpert *)cc_ptr(ch->dm_tabu), *tdu = tabd ? (CcExpert *)cc_ptr(ch->dm_tabdu) : NULL;
        for (int j = 0; j < ch->nchg; j++) {
            const int k = ch->chg[j];
            tu[k] = ch->dm_host[k];
            if (tdu) tdu[k] = ch->dm_res[k] >= 2 ? none : ch->dm_host[k];
            rg[j] = (CcRegion){(size_t)k * F, (size_t)k * F, F};
        }
        ok = cc_copy_regions(ch->dm_tab, ch->dm_tabu, rg, ch->nchg) && (!tdu || cc_copy_regions(ch->dm_tabd, ch->dm_tabdu, rg, ch->nchg));
        free(rg);
    } else {
        for (int j = 0; j < ch->nchg && ok; j++) {
            const int k = ch->chg[j];
            ok = cc_write(ch->dm_tab, (size_t)k * F, &ch->dm_host[k], sizeof(CcExpert));
            if (ok && tabd) ok = cc_write(ch->dm_tabd, (size_t)k * F, ch->dm_res[k] >= 2 ? &none : &ch->dm_host[k], sizeof(CcExpert));
        }
    }
    if (ok) { q38fx_chg_clear(ch); ch->settle_pend = 0; }
    return ok;
}
/* before a frame: the newcomers whose bytes landed take their slots; the entries rewritten
 * since the last frame to the device's table */
static int q38fx_promote_settle(Q38FlashChain *ch, Model *m, int n) {
    int E = m->c.experts, w = 0;
    for (int p = 0; p < ch->npend; p++) {
        struct Q38FXPend *q = &ch->pend[p];
        if (!cc_host_up_done(q->ticket)) { ch->pend[w++] = *q; continue; }
        ch->vslot[q->k] = q->slot; ch->busy[q->slot] = 0; ch->dm_res[q->k] = 1;
        q38fx_slru_landed(ch, m, q->slot);
        if (q->ring >= 0) ch->pr_fly[q->k] = 0;
        q38fx_vram_entry(ch, q->slot, q->k / E, &ch->dm_host[q->k]);
        q38fx_mark_chg(ch, q->k);
    }
    ch->npend = w;
    if (!ch->nchg) { ch->settle_pend = 0; return 1; }
    if (ch->pool_cpu && ch->dm_tabd)
        for (int j = 0; j < ch->nchg; j++) {
            const int i = ch->chg[j] / E; int any = 0;
            for (int e = 0; e < E && !any; e++) any = ch->dm_res[(size_t)i * E + e] != 1;
            ch->dm_partd[i] = any;
        }
    ch->stage_dirty = 1;
    const int tabd = ch->pool_cpu && ch->dm_tabd;
    if (q38fx_settle_fused_on() && n <= Q38FX_DM_ROWS && ch->dm_tabu && (!tabd || ch->dm_tabdu)) {
        ch->settle_pend = 1;
        return 1;
    }
    ch->settle_pend = 0;
    return cc_begin() && q38fx_settle_emit(ch) && cc_submit(1);
}
/* after a frame: this conversation's routes, and the promotions they earn */
/* the promotions' heat: layer i's routes of n rows (its ids in dm_idsd), then n rows' tick */
static void q38fx_heat_layer_ids(Q38FlashChain *ch, Model *m, int i, const int *ids, int n) {
    const int E = m->c.experts, K = m->c.topk;
    const uint32_t step = ch->placement.recent && ch->slru.decode ? 4 : 1;
    for (int a = 0; a < n * K; a++) if (ids[a] >= 0 && ids[a] < E) {
        uint32_t *h = &ch->heat[(size_t)i * E + ids[a]];
        *h = *h <= UINT32_MAX - step ? *h + step : UINT32_MAX;
    }
    if (ch->slru.ready) {
        if (!ch->slru.decode && i == 0 && n > 0) ch->slru.turn_pre_rows += n;
        for (int a = 0; a < n * K; a++) if (ids[a] >= 0 && ids[a] < E) {
            const size_t k = (size_t)i * E + ids[a];
            ch->slru.conv_used[k] = 1;
            if (!ch->slru.decode && ch->slru.pre[k] < 32767) ch->slru.pre[k]++;
            if (ch->slru.decode && ch->slru.seen[k] < UINT32_MAX) ch->slru.seen[k]++;
        }
    }
}
static void q38fx_heat_layer(Q38FlashChain *ch, Model *m, int i, int n) {
    q38fx_heat_layer_ids(ch, m, i, (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * m->c.topk, n);
}
static void q38fx_heat_tick(Q38FlashChain *ch, Model *m, int n) {
    const uint32_t period = ch->placement.recent && ch->slru.decode ? 24 : Q38FX_DECAY;
    if ((ch->heat_tick += (uint32_t)n) >= period) {
        ch->heat_tick = 0;
        for (size_t j = 0; j < (size_t)m->c.layers * m->c.experts; j++) ch->heat[j] >>= 1;
        if (ch->slru.ready && ch->slru.decode) q38fx_slru_rebuild(ch, m);
    }
}
/* COLI_CUDA_CHAIN_PROMOTE_PARTIAL=0: promotions only where the host pool holds every expert (as before) */
static int q38fx_promote_partial_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE_PARTIAL"); on = !(e && *e == '0'); }
    return on;
}
/* COLI_CUDA_CHAIN_PROMOTE_FILE: a forward's promotions from the file at most (32; each a read of its expert).
 * Qwen3.8-Flash-Next UD-IQ2_XS under a 24 GB RAM cap on an RTX PRO 4000, three answers of 256 tokens: 8 a forward
 * 13.9 / 6.6 / 6.5 s (the third slower than without promotions, 5.4-5.9: the card learns too slowly), 16
 * 13.8 / 5.7-5.9 / 4.1-4.5, 32 13.2 / 5.2 / 3.8 s and the least read at the third (0.5 GB against 2-3) */
static int q38fx_promote_file(void) {
    static int n = -1;
    if (n < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PROMOTE_FILE"); n = e && *e ? atoi(e) : 32; if (n < 0) n = 0; if (n > 64) n = 64; }
    return n;
}
/* a ring place whose copy landed (or never held one); -1 none */
static int q38fx_pr_place(Q38FlashChain *ch) {
    for (int r = 0; r < ch->pr_nslots; r++) {
        const unsigned t = ch->pr_ticket[r];
        if (!t) return r;
        if (t != ~0u && cc_host_up_done(t)) { ch->pr_ticket[r] = 0; return r; }
    }
    return -1;
}
/* layer i's expert e's raw blocks from the GGUF into dst as the pool lays them out: gate, up and down at
 * 0, Q38FX_PAD(gb) and 2 * Q38FX_PAD(gb) */
static int q38fx_pr_read(Model *m, int i, int e, char *dst, int64_t gb, int64_t db) {
    if (!g_q38_gguf) return 0;
    const gguf_tensor *t[3]; q38_gg_expert_tensors(m, i, t);
    if (t[0]->nbytes / m->c.experts != gb || t[1]->nbytes / m->c.experts > gb ||
        t[2]->nbytes / m->c.experts != db) return 0;
    q38_gg_pool_read(t, dst, e, gb, db);
    return 1;
}
static void q38fx_promote_pick(Q38FlashChain *ch, Model *m, int n);
static int q38fx_slru_on(const Q38FlashChain *ch);
static void q38fx_slru_prefill_pick(Q38FlashChain *ch, Model *m, int n, int s_total);
static void q38fx_slru_decode_pick(Q38FlashChain *ch, Model *m, int n);
static void q38fx_promote_books(Q38FlashChain *ch, Model *m, int n, int counted) {
    if (!counted)
        for (int i = 0; i < m->c.layers; i++) if (ch->dm_ran[i]) q38fx_heat_layer(ch, m, i, n);
    q38fx_heat_tick(ch, m, n > Q38FX_DM_ROWS && q38fx_promo_shield_on() ? 16 : n);
    if (q38fx_slru_on(ch)) { if (ch->slru.decode) q38fx_slru_decode_pick(ch, m, n); else q38fx_slru_prefill_pick(ch, m, n, n); }
    else q38fx_promote_pick(ch, m, n);
}
/* one promotion into the batches: expert k (layer i, bytes gb/gb/db at src: the pool's, or a file's ring place; or
 * its place in the retained stage if from_stage, soff) into slot s, victim v (-1 none) back to the pool. The victim's
 * table entry and the slot's books are taken here; 0 when the pend list could not grow (nothing taken) */
static int q38fx_promo_add_ex(Q38FlashChain *ch, Model *m, Q38FXPromo *P, int i, int k, int s, int v, int ring,
                              const char *src, int64_t gb, int64_t db, int from_stage, size_t soff,
                              const void *const *d2d_ptrs) {
    const int E = m->c.experts;
    if (v >= 0 && ch->ar_pinned && ch->pool_of[v] < 0) return 0;
    if (ch->npend == ch->cpend) {
        int cap = ch->cpend ? 2 * ch->cpend : 64;
        struct Q38FXPend *np = (struct Q38FXPend *)realloc(ch->pend, (size_t)cap * sizeof *np);
        if (!np) return 0;
        ch->pend = np; ch->cpend = cap;
    }
    if (v >= 0) {   /* the victim to the pool, its entry rewritten before the next frame */
        ch->vslot[v] = -1; ch->dm_res[v] = 2;
        if (!(ch->pool_of && ch->pool_of[v] >= 0 && q38fx_pool_entry(ch, m, v / E, ch->pool_of[v], &ch->dm_host[v]))) {
            memset(&ch->dm_host[v], 0, sizeof(CcExpert));
            if (ch->promo_partial) { ch->dm_res[v] = 0; ch->dm_part[v / E] = 1; }   /* the host's step from the RAM cache or the file */
        }
        q38fx_mark_chg(ch, v);
        ch->promo_victims++;
        if (ch->slru.lres && v / E < ch->slru.nl && ch->slru.lres[v / E] > 0) ch->slru.lres[v / E]--;
    }
    char *dst = ch->ar_base + q38fx_slot_off(ch, s);
    void *dd[3] = {dst, dst + q38fx_slot_u(ch, i), dst + q38fx_slot_d(ch, i)};
    const size_t bb[3] = {(size_t)gb, (size_t)gb, (size_t)db}, so[3] = {0, Q38FX_PAD(gb), 2 * Q38FX_PAD(gb)};
    const int is_d2d = (d2d_ptrs != NULL) || from_stage;
    if (d2d_ptrs) {
        for (int r = 0; r < 3; r++) P->bb.reg[P->bb.n++] = (CcByteReg){dd[r], d2d_ptrs[r], bb[r]};
        P->didx[P->nd++] = ch->npend; ch->promo_d2d++;
    } else if (from_stage) {
        const char *sb = (const char *)cc_dev_addr(ch->dec_stage) + soff;
        for (int r = 0; r < 3; r++) P->bb.reg[P->bb.n++] = (CcByteReg){dd[r], sb + so[r], bb[r]};
        P->didx[P->nd++] = ch->npend; ch->promo_d2d++;
    } else {
        for (int r = 0; r < 3; r++) { P->ud[P->nu] = dd[r]; P->us[P->nu] = src + so[r]; P->ub[P->nu++] = bb[r]; }   /* gate, up and down, sent together */
        P->hidx[P->nh++] = ch->npend; ch->promo_h2d++;
    }
    ch->owner[s] = k; ch->busy[s] = 1;
    if (ch->slru.lres && i >= 0 && i < ch->slru.nl) ch->slru.lres[i]++;
    if (ring >= 0) ch->pr_fly[k] = 1; else ch->dm_res[k] = 3;   /* a file's expert stays the host's until it lands */
    ch->pend[ch->npend++] = (struct Q38FXPend){k, s, 0, ring, is_d2d};
    ch->promos++;
    if (ch->rd_phase == 1 || ch->rd_phase == 2) {
        int in_stg = 0, lim = ch->last_stg_w < 20 ? ch->last_stg_w : 20;
        for (int q = 0; q < lim; q++) if (ch->last_stg[(ch->last_stg_w - 1 - q) % 20] == k) { in_stg = 1; break; }
        ch->rd_promo_bytes[ch->rd_phase] += (uint64_t)(2 * gb + db);
        if (is_d2d) ch->rd_promo_d2d_bytes[ch->rd_phase] += (uint64_t)(2 * gb + db);
        else ch->rd_promo_h2d_bytes[ch->rd_phase] += (uint64_t)(2 * gb + db);
        if (in_stg) ch->rd_promo_in_stg[ch->rd_phase]++;
    }
    if (P->nu == 3 * Q38FX_UP_BATCH && !q38fx_promo_flush_h2d(ch, m, P)) return 1;
    if (P->bb.n + 3 > 96 && !q38fx_promo_flush_d2d(ch, P)) return 1;
    return 1;
}
static int q38fx_promo_add(Q38FlashChain *ch, Model *m, Q38FXPromo *P, int i, int k, int s, int v, int ring,
                           const char *src, int64_t gb, int64_t db, int from_stage, size_t soff) {
    return q38fx_promo_add_ex(ch, m, P, i, k, s, v, ring, src, gb, db, from_stage, soff, NULL);
}
/* the promotions from the routes of n rows each layer that ran has in dm_idsd: up to promo_rate
 * of the pool's experts they route to, hotter than the coldest of 64 slots drawn */
static void q38fx_promote_pick(Q38FlashChain *ch, Model *m, int n) {
    Cfg *c = &m->c; int L = c->layers, E = c->experts, K = c->topk;
    uint32_t **hist = rt_counts_all();
    #define Q38FX_HIST(j) (hist && hist[(j) / E] ? hist[(j) / E][(j) % E] : 0u)
    if (q38fx_braked(ch) || L <= 0) return;
    const char *emin = getenv("COLI_CUDA_CHAIN_PROMOTE_MIN"), *edec = getenv("COLI_CUDA_CHAIN_PROMOTE_DEC");
    const int warm = q38fx_win_warm(ch, 80);
    const int pmin = (emin && *emin) ? q38fx_promote_min() : (warm ? 2 : 0);
    const int pdec = (edec && *edec) ? q38fx_promote_dec() : (warm ? 8 : 0);
    const int vcap = (n <= Q38FX_DM_ROWS && pdec > 0 && pdec < ch->promo_rate) ? pdec : ch->promo_rate;
    const int lcap = n > Q38FX_DM_ROWS ? (ch->promo_rate + L - 1) / L : ch->promo_rate;
    int done = 0, victims = 0, file = 0;
    Q38FXPromo P; P.nu = P.nh = P.nd = 0; P.bb.n = 0;
    for (int step = 0; step < L && done < ch->promo_rate; step++) {
        int i = (ch->promo_cursor + step) % L;
        if (!ch->dm_ran[i]) continue;
        int ldone = 0;
        const int *ids = (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K;
        for (int a = 0; a < n * K && done < ch->promo_rate && ldone < lcap; a++) {
            int e = ids[a];
            if (e < 0 || e >= E) continue;
            int k = i * E + e;
            if (ch->dm_res[k] != 2 && !(ch->promo_partial && !ch->dm_res[k] && !ch->pr_fly[k])) continue;   /* on the card, or on its way */
            size_t soff = 0;
            const int from = q38fx_promo_source(ch, m, n, k, &soff);   /* the stage's, the bus's, or none yet (mode 2) */
            if (from < 0) { ch->promo_defer++; continue; }
            /* a free slot, else the coldest of 64 drawn (none on its way); the exact arena's of the
             * layer's size class, and a slot carved from its room before any resident goes */
            int s = -1, v = -1;
            const int cls = ch->ar_soff ? ch->ar_lcls[i] : 0, nr = ch->ar_soff ? ch->ar_cn[cls] : ch->ar_n;
            for (int t = 0; t < 64 && nr > 0; t++) {
                ch->rng = ch->rng * 1664525u + 1013904223u;
                int r = (int)((ch->rng >> 8) % (unsigned)nr);
                if (ch->ar_soff) r = ch->ar_cls[cls][r];
                if (ch->busy[r] || !q38fx_slot_usable(ch, r)) continue;
                if (ch->owner[r] < 0) { s = r; v = -1; break; }
                int o = ch->owner[r];
                if (ch->ar_pinned && ch->pool_of[o] < 0) continue;
                if (v < 0 || ch->heat[o] < ch->heat[v] || (ch->heat[o] == ch->heat[v] && Q38FX_HIST(o) < Q38FX_HIST(v))) { v = o; s = r; }
            }
            if ((s < 0 || v >= 0) && ch->ar_soff && ch->ar_bump + ch->ar_lsl[i] <= (ch->ar_view ? ch->ar_floor : ch->ar_bytes)) {
                int r = q38fx_slot_add(ch, ch->ar_bump, cls);
                if (r >= 0) { ch->ar_bump += ch->ar_lsl[i]; s = r; v = -1; }
            }
            if (s < 0) continue;
            if (v >= 0) {
                if (victims >= vcap) continue;
                if (pmin > 0) {
                    if (ch->heat[k] < (uint32_t)pmin || ch->heat[k] < ch->heat[v] + (uint32_t)pmin) continue;
                } else if (!(ch->heat[k] > ch->heat[v] || (ch->heat[k] == ch->heat[v] && Q38FX_HIST(k) > Q38FX_HIST(v)))) continue;
            }
            int64_t gb, db;
            int ring = -1;
            const char *src = ch->dm_res[k] == 2 ? q38fx_pool_host(ch, k) : NULL;
            if (!q38fx_pool_types(m, i, &gb, &db)) continue;
            if (!src && ch->promo_partial && !ch->dm_res[k]) {   /* from the file: a free ring place, its read made with the batch's */
                if (file >= q38fx_promote_file() || ch->pr_n >= 64 || (ring = q38fx_pr_place(ch)) < 0) continue;
                char *pd = (char *)cc_ptr(ch->pr_stage) + (size_t)ring * ch->pr_slot_bytes;
                const int j = ch->pr_n++;
                ch->pr_i[j] = i; ch->pr_e[j] = e; ch->pr_ring[j] = ring; ch->pr_gb[j] = gb; ch->pr_db[j] = db;
                src = pd; ch->pr_ticket[ring] = ~0u;   /* taken until its batch's ticket */
                ch->pr_from_file++; file++;
            }
            if (!src) continue;
            if (!q38fx_promo_add(ch, m, &P, i, k, s, v, ring, src, gb, db, from == 1 && ring < 0, soff)) {
                if (ring >= 0) { ch->pr_n--; ch->pr_ticket[ring] = 0; ch->pr_from_file--; file--; }   /* the read not made */
                break;
            }
            if (v >= 0) victims++;
            done++; ldone++;
        }
    }
    ch->promo_cursor = (ch->promo_cursor + 1) % L;
    q38fx_promo_finish(ch, m, &P);
    #undef Q38FX_HIST
}

/* Eviction within a size class (Q38Slru).
 *
 * Reserve at least one slot, normally 5%, for the probationary list.
 * Untouched slots from the warm start begin there too. The protected
 * list has 16 frequency buckets, so finding the coldest nonempty bucket
 * costs the same regardless of the number of experts. */
static int q38s_b(uint16_t c) { int b = 0; while (c) { b++; c >>= 1; } return b > 15 ? 15 : b; }
static int q38s_hb(uint32_t h) {
    if (h <= 7u) return (int)h;
    if (h <= 9u) return 8;
    if (h <= 11u) return 9;
    if (h <= 15u) return 10;
    if (h <= 23u) return 11;
    if (h <= 31u) return 12;
    if (h <= 63u) return 13;
    if (h <= 127u) return 14;
    return 15;
}
static uint32_t q38s_cap(uint32_t elig) {
    if (elig <= 1u) return 0u;
    const uint32_t win = elig / 20u > 0u ? elig / 20u : 1u;
    return elig > win ? elig - win : 0u;
}
static int q38s_adapt_on(const Q38FlashChain *ch, const Model *m) {
    const char *e = getenv("COLI_CUDA_CHAIN_SLRU_ADAPT");
    const int mode = (e && *e) ? atoi(e) : 2;
    if (mode <= 0 || !ch || !m || q38fx_hi_res(ch, m)) return 0;
    if (mode == 2) return ch->slru.had_prior_turn && ch->slru.turn_pre_rows < 1024;
    return mode == 1;
}
static uint16_t q38s_win_pm_env(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_SLRU_WIN");
    if (!e || !*e) return 0u;
    const int w = atoi(e);
    return (w >= 1 && w <= 80) ? (uint16_t)(w * 10) : 0u;
}
static uint32_t q38s_cap_c(const Q38SlruClass *C, uint32_t elig) {
    const uint16_t pm = (C && C->win_pm) ? C->win_pm : q38s_win_pm_env();
    if (!pm) return q38s_cap(elig);
    if (elig <= 1u) return 0u;
    uint32_t win = (uint32_t)(((uint64_t)elig * pm) / 1000u);
    if (!win) win = 1u;
    return elig > win ? elig - win : 0u;
}
static void q38s_ghost_put(Q38Slru *S, int key, int from_main) {
    if (!S->ghost || !S->gring || S->cap <= 0 || key < 0 || (size_t)key >= S->nk) return;
    if (!S->ghost[key]) {
        if (S->gring_n == S->cap) {
            const int old = S->gring[S->gring_h];
            if (old >= 0 && (size_t)old < S->nk) S->ghost[old] = 0;
            S->gring_n--;
            S->gring_h = (S->gring_h + 1) % S->cap;
        }
        S->gring[(S->gring_h + S->gring_n++) % S->cap] = key;
    }
    S->ghost[key] = (uint8_t)(from_main ? 2 : 1);
}
static int q38s_sort_asc(const void *a, const void *b) {
    const uint64_t x = ((const Q38SlruSort *)a)->key, y = ((const Q38SlruSort *)b)->key;
    return x < y ? -1 : x > y ? 1 : 0;
}
static int q38s_sort_desc(const void *a, const void *b) {
    const Q38SlruSort *x = (const Q38SlruSort *)a, *y = (const Q38SlruSort *)b;
    if (x->key != y->key) return x->key > y->key ? -1 : 1;
    return x->id < y->id ? -1 : x->id > y->id ? 1 : 0;
}
static Q38SlruList *q38s_list(Q38Slru *S, int r, int st) {
    Q38SlruClass *C = &S->cls[S->scls[r]];
    if (st == Q38S_FREE) return &C->free;
    if (st == Q38S_PROB) return &C->prob;
    if (st == Q38S_PROT) return &C->main_b[S->sb[r] < Q38S_HB ? S->sb[r] : 0];
    return NULL;
}
static void q38s_unlink(Q38Slru *S, int r) {
    const int ost = S->st[r];
    Q38SlruList *l = q38s_list(S, r, ost);
    if (!l) return;
    const int p = S->prev[r], n = S->next[r];
    if (p >= 0) S->next[p] = n; else l->head = n;
    if (n >= 0) S->prev[n] = p; else l->tail = p;
    S->prev[r] = S->next[r] = -1; l->n--;
    if (ost == Q38S_PROT) S->cls[S->scls[r]].prot_n--;
}
/* slot r into the list of state st (for Q38S_PROT, bucket b must be valid); BUSY/PIN/NONE unlink only */
static void q38s_put_b(Q38Slru *S, int r, int st, int b, int at_head) {
    q38s_unlink(S, r);
    S->st[r] = (uint8_t)st;
    if (st == Q38S_PROT) S->sb[r] = (uint8_t)(b < 0 ? 0 : b >= Q38S_HB ? Q38S_HB - 1 : b);
    Q38SlruList *l = q38s_list(S, r, st);
    if (!l) return;
    if (at_head) { S->prev[r] = -1; S->next[r] = l->head; if (l->head >= 0) S->prev[l->head] = r; else l->tail = r; l->head = r; }
    else { S->prev[r] = l->tail; S->next[r] = -1; if (l->tail >= 0) S->next[l->tail] = r; else l->head = r; l->tail = r; }
    l->n++;
    if (st == Q38S_PROT) S->cls[S->scls[r]].prot_n++;
}
static void q38s_put(Q38Slru *S, int r, int st, int at_head) { q38s_put_b(S, r, st, S->sb[r], at_head); }
/* Never let cross-layer eviction push a layer that currently fits in prompt dm_stage over its stage cap
 * (which causes zero-copy overflow and drops STAGE_RING overlap on 32G). Same-layer swap keeps lres unchanged. */
static int q38s_can_evict_layer(const Q38FlashChain *ch, int lo, int li, int E) {
    const Q38Slru *S = &ch->slru;
    if (lo == li || !ch->dm_stage || !S->lres || lo < 0 || lo >= S->nl) return 1;
    const int sc = q38fx_stage_cap(ch, lo);
    if (sc <= 8 || sc >= E) return 1;
    const int off = E - S->lres[lo];
    return !(off >= sc - 4 && off <= sc);
}
static int q38s_prob_victim(const Q38FlashChain *ch, int cls, int li, int E, uint32_t t, int cold_only) {
    const Q38Slru *S = &ch->slru;
    const Q38SlruClass *C = &S->cls[cls];
    int r = C->prob.head;
    for (int g = 0; r >= 0 && g < 32; r = S->next[r], g++) {
        const int o = ch->owner[r];
        if (o < 0 || (t > 0u && S->last[o] == t)) continue;
        if (cold_only && S->conv_used[o]) continue;
        if (!q38s_can_evict_layer(ch, o / E, li, E)) continue;
        return r;
    }
    return -1;
}
static int q38s_main_coldest(const Q38FlashChain *ch, int cls, int li, uint32_t t, uint32_t **hist, int E) {
    const Q38Slru *S = &ch->slru;
    const Q38SlruClass *C = &S->cls[cls];
    for (int b = 0; b < Q38S_HB; b++) {
        int r = C->main_b[b].head;
        if (r < 0) continue;
        int best = -1; uint32_t bh = 0xFFFFFFFFu, bhist = 0xFFFFFFFFu;
        for (int g = 0; r >= 0 && g < 8; r = S->next[r], g++) {
            const int o = ch->owner[r];
            if (o < 0 || (t > 0u && S->last[o] == t) || !q38s_can_evict_layer(ch, o / E, li, E)) continue;
            const uint32_t ho = ch->heat[o], hi = (hist && hist[o / E]) ? hist[o / E][o % E] : 0u;
            if (best < 0 || ho < bh || (ho == bh && hi < bhist)) { best = r; bh = ho; bhist = hi; }
        }
        if (best >= 0) return best;
    }
    return -1;
}
static int q38fx_slru_on(const Q38FlashChain *ch) {
    return ch->own && ch->slru.ready && !ch->mx_rows && !ch->conv && q38fx_promote_policy_class();
}
static void q38fx_slru_slot_added(Q38FlashChain *ch, int r, int cls) {
    Q38Slru *S = &ch->slru;
    if (!S->ready || r < 0 || r >= S->cap || cls < 0 || cls >= S->ncls) return;
    S->scls[r] = (uint8_t)cls; S->sb[r] = 0; S->prev[r] = S->next[r] = -1; S->st[r] = Q38S_NONE;
    q38s_put(S, r, Q38S_FREE, 0);
    S->cls[cls].elig++; S->cls[cls].cap = q38s_cap_c(&S->cls[cls], S->cls[cls].elig);   /* a carved slot is one more eligible */
}
/* a slot whose copy was refused or never made: nobody's again */
static void q38fx_slru_unreserve(Q38FlashChain *ch, int slot) {
    Q38Slru *S = &ch->slru;
    if (S->ready && slot >= 0 && slot < S->cap && S->st[slot] == Q38S_BUSY) q38s_put(S, slot, Q38S_FREE, 1);
}
/* the newcomer's bytes landed (q38fx_promote_settle): into Main if tagged PROT (direct-LFU or prefill batch) and hotter, else Window tail */
static void q38fx_slru_landed(Q38FlashChain *ch, Model *m, int slot) {
    Q38Slru *S = &ch->slru;
    if (!S->ready || slot < 0 || slot >= S->cap || S->st[slot] != Q38S_BUSY) return;
    const int cls = S->scls[slot], o = ch->owner[slot];
    Q38SlruClass *C = &S->cls[cls];
    if (S->decode && S->sb[slot] == Q38S_PROT && o >= 0 && C->cap > 0) {
        if (C->prot_n < (int32_t)C->cap) { q38s_put_b(S, slot, Q38S_PROT, q38s_hb(ch->heat[o]), 0); return; }
        uint32_t **hist = rt_counts_all();
        const int E = m->c.experts, ms = q38s_main_coldest(ch, cls, o / E, S->t, hist, E);
        if (ms >= 0) {
            const int mo = ch->owner[ms];
            const uint32_t ho = (hist && hist[o / E]) ? hist[o / E][o % E] : 0u;
            const uint32_t hmo = (hist && hist[mo / E]) ? hist[mo / E][mo % E] : 0u;
            if (ch->heat[o] > ch->heat[mo] || (ch->heat[o] == ch->heat[mo] && ho > hmo)) {
                q38s_put(S, ms, Q38S_PROB, 0); S->demote_prot++;
                q38s_put_b(S, slot, Q38S_PROT, q38s_hb(ch->heat[o]), 0);
                return;
            }
        }
    }
    q38s_put(S, slot, Q38S_PROB, 0);
}
/* the books from owner/busy: free by index; residents sorted coldest->hottest by (conv_used>0, heat, hist, key);
 * in decode mode, up to C->cap hottest conv_used>0 slots enter Main (main_b[0..15]), rest stay in PROB Window */
static void q38fx_slru_rebuild(Q38FlashChain *ch, Model *m) {
    Q38Slru *S = &ch->slru;
    if (!S->ready) return;
    const int N = ch->ar_n < S->cap ? ch->ar_n : S->cap, E = m->c.experts, ncls = S->ncls;
    uint32_t **hist = rt_counts_all();
    for (int c = 0; c < ncls; c++) {
        Q38SlruClass *C = &S->cls[c];
        C->free = C->prob = (Q38SlruList){-1, -1, 0};
        for (int b = 0; b < Q38S_HB; b++) C->main_b[b] = (Q38SlruList){-1, -1, 0};
        C->prot_n = 0; C->cap = C->elig = 0;
    }
    if (S->lres && S->nl > 0) memset(S->lres, 0, (size_t)S->nl * sizeof(int32_t));
    int elig[64] = {0}, nres = 0;
    for (int r = 0; r < N; r++) {
        const int o = ch->owner[r], c = S->scls[r] < 64 ? S->scls[r] : 0;
        S->prev[r] = S->next[r] = -1; S->st[r] = Q38S_NONE;
        if (!q38fx_slot_usable(ch, r)) { S->st[r] = Q38S_PIN; continue; }
        if (o >= 0 && S->lres && o / E < S->nl) S->lres[o / E]++;
        if (ch->busy[r]) { S->st[r] = Q38S_BUSY; elig[c]++; continue; }   /* preserve pending land_st in sb[r] */
        S->sb[r] = 0;
        if (o < 0) { q38s_put(S, r, Q38S_FREE, 0); elig[c]++; }
        else if (ch->vslot[o] != r || (!(ch->pool_of && ch->pool_of[o] >= 0) && !ch->promo_partial)) S->st[r] = Q38S_PIN;   /* nothing to go back to */
        else {
            elig[c]++;
            const uint64_t cu = S->conv_used[o] ? 1ull : 0ull;
            const uint64_t ht = ch->heat[o] < 0xFFFFFu ? (uint64_t)ch->heat[o] : 0xFFFFFull;
            const uint32_t h0 = (hist && hist[o / E]) ? hist[o / E][o % E] : 0u;
            const uint64_t hi = h0 < 0x3FFFFFu ? (uint64_t)h0 : 0x3FFFFFull;
            S->sort_buf[nres++] = (Q38SlruSort){(cu << 63) | (ht << 43) | (hi << 21) | ((uint64_t)o & 0x1FFFFFull), r};
        }
    }
    for (int c = 0; c < ncls && c < 64; c++) { S->cls[c].elig = (uint32_t)elig[c]; S->cls[c].cap = q38s_cap_c(&S->cls[c], (uint32_t)elig[c]); }
    if (nres > 1) qsort(S->sort_buf, (size_t)nres, sizeof(Q38SlruSort), q38s_sort_asc);
    /* mark up to C->cap hottest conv_used>0 slots per class for Main (Q38S_PROT) when in decode mode */
    if (S->decode) {
        int want[64] = {0};
        for (int c = 0; c < ncls && c < 64; c++) want[c] = (int)S->cls[c].cap;
        for (int j = nres - 1; j >= 0; j--) {
            const int r = S->sort_buf[j].id, o = ch->owner[r], c = S->scls[r] < 64 ? S->scls[r] : 0;
            if (want[c] > 0 && S->conv_used[o] && ch->heat[o] >= 1u) {
                S->sb[r] = 1;   /* mark for PROT */
                want[c]--;
            }
        }
    }
    for (int j = 0; j < nres; j++) {
        const int r = S->sort_buf[j].id, o = ch->owner[r];
        if (S->decode && S->sb[r]) q38s_put_b(S, r, Q38S_PROT, q38s_hb(ch->heat[o]), 0);
        else q38s_put(S, r, Q38S_PROB, 0);
    }
    S->rebuilds++;
}
static void q38fx_slru_window_reset(Q38Slru *S) {
    for (int c = 0; c < S->ncls; c++) { Q38SlruClass *C = &S->cls[c]; memset(C->miss, 0, sizeof C->miss); memset(C->visits, 0, sizeof C->visits); C->sum_miss = C->sum_visits = C->cur_miss = C->cur_visits = 0; }
}
/* the arrays and the books, at the end of q38fx_promote_init (the arena's owner/vslot set); 0 when memory is short: the legacy picker stays */
static int q38fx_slru_init(Q38FlashChain *ch, Model *m) {
    Q38Slru *S = &ch->slru;
    const int L = m->c.layers, E = m->c.experts, K = m->c.topk;
    const size_t NK = (size_t)L * E;
    memset(S, 0, sizeof *S);
    S->cap = ch->ar_soff ? ch->ar_cap : ch->ar_n; S->ncls = ch->ar_soff ? ch->ar_ncls : 1; S->nl = L; S->nk = NK;
    if (S->cap <= 0 || S->ncls <= 0 || S->ncls > 64) return 0;
    S->cands_cap = Q38FX_DM_ROWS * K;
    const size_t sbn = (size_t)S->cap > NK ? (size_t)S->cap : NK;
    S->cls = (Q38SlruClass *)calloc((size_t)S->ncls, sizeof *S->cls);
    S->prev = (int32_t *)malloc((size_t)S->cap * sizeof(int32_t)); S->next = (int32_t *)malloc((size_t)S->cap * sizeof(int32_t));
    S->lres = (int32_t *)calloc((size_t)L, sizeof(int32_t));
    S->st = (uint8_t *)calloc((size_t)S->cap, 1); S->scls = (uint8_t *)calloc((size_t)S->cap, 1); S->sb = (uint8_t *)calloc((size_t)S->cap, 1);
    S->conv_used = (uint8_t *)calloc(NK, 1);
    S->last = (uint32_t *)calloc(NK, sizeof(uint32_t)); S->seen = (uint32_t *)calloc(NK, sizeof(uint32_t));
    S->pre = (uint16_t *)calloc(NK, sizeof(uint16_t));
    S->cand = (Q38SlruCand *)malloc((size_t)L * S->cands_cap * sizeof(Q38SlruCand)); S->cand_n = (int *)calloc((size_t)L, sizeof(int));
    S->sort_buf = (Q38SlruSort *)malloc(sbn * sizeof(Q38SlruSort));
    S->ghost = (uint8_t *)calloc(NK, 1); S->gring = (int32_t *)malloc((size_t)S->cap * sizeof(int32_t));
    if (!S->cls || !S->prev || !S->next || !S->lres || !S->st || !S->scls || !S->sb || !S->conv_used || !S->last || !S->seen || !S->pre || !S->cand || !S->cand_n || !S->sort_buf || !S->ghost || !S->gring) {
        free(S->cls); free(S->prev); free(S->next); free(S->lres); free(S->st); free(S->scls); free(S->sb); free(S->conv_used);
        free(S->last); free(S->seen); free(S->pre); free(S->cand); free(S->cand_n); free(S->sort_buf); free(S->ghost); free(S->gring);
        memset(S, 0, sizeof *S);
        return 0;
    }
    if (ch->ar_soff) for (int c = 0; c < ch->ar_ncls; c++) for (int j = 0; j < ch->ar_cn[c]; j++) { const int r = ch->ar_cls[c][j]; if (r >= 0 && r < S->cap) S->scls[r] = (uint8_t)c; }
    S->ready = 1;
    q38fx_slru_rebuild(ch, m);
    return 1;
}
/* Keep distinct estimates for the prompt and the reply. A previous prompt
 * hints which transfers can start early. An answer determines which full
 * copies to keep when those transfers finish. Neither changes the router. */
static void q38fx_turn_history(Q38FlashChain *ch, size_t nk, int percent) {
    Q38Placement *p = &ch->placement;
    const Q38Slru *s = &ch->slru;
    const int carry = p->turn_weight > 0.f && s->had_prior_turn;
    p->turn_weight = 0.f;
    if (percent < 1 || percent > 100 || !p->prior || !s->seen || !s->decode || !s->t ||
        nk != Q38_KEYS || s->nk != nk || ch->mtp_on || g_q38_mux_slots > 1) return;
    uint64_t votes = 0;
    for (size_t k = 0; k < nk; k++) votes += s->seen[k];
    if (!votes) return;
    if (!p->previous) p->previous = (Q38Turn *)calloc(1, sizeof *p->previous);
    Q38Turn *prev = p->previous;
    if (!prev) return;
    /* The calibration profile estimates reuse over 24 rows. Match its
     * scale even when speculative verification ran several rows at once. */
    const float scale = 24.f * Q38_LAYERS * 10.f / (float)votes;
    const float rate = s->turn_pre_rows > 0 ? 512.f / s->turn_pre_rows : 0.f;
    for (size_t k = 0; k < nk; k++) {
        const float h = fminf(1.f, scale * s->seen[k]);
        const float demand = s->pre ? log2f(1.f + rate * s->pre[k]) : 0.f;
        prev->reuse[k] = carry ? .5f * (prev->reuse[k] + h) : h;
        prev->demand[k] = carry ? .35f * prev->demand[k] + .65f * demand : demand;
    }
    p->turn_weight = percent / 100.f;
}
static float q38fx_reuse_score(const Q38Placement *p, int k) {
    const float cold = p->prior[k].reuse[1];
    return p->turn_weight > 0.f ? cold + p->turn_weight * (p->previous->reuse[k] - cold) : cold;
}
/* Use the measured rate of this pool, independent of GPU generation. */
static int q38fx_fast_link(const Q38FlashChain *ch) {
    return ch->prefetch_gbs >= 19. && isfinite(ch->prefetch_gbs);
}
/* The next layer's likely experts use the copy engine. For the residual
 * misses a smaller high-priority grid lets down start during resident GU.
 * Budget four CTAs per 10 GB/s of measured throughput. Keep the existing
 * grid and priority for slow/unknown links and for grouped prompts. */
static int q38fx_prompt_ctas(const Q38FlashChain *ch, int ahead) {
    if (!ahead || !ch->q38_auto || !q38fx_fast_link(ch)) return 0;
    if (ch->prefetch_gbs > 70.) return 32;
    return 4 * (int)ceil(ch->prefetch_gbs / 10.);
}
/* If two passes over the transfer bank cannot hold the widest
 * layer, give its full capacity to demand copies. A fixed placement
 * already has a separate projection plan. Use division so a large
 * layer stride or a partially filled final slot cannot wrap. */
static int q38fx_batch_split(const Q38FlashChain *ch) {
    return !ch->fixed_table && ch->dm_stage_cap > 0 && ch->pool_stride && ch->dm_stage_size &&
           ch->dm_stage_size / ch->pool_stride <= ((size_t)ch->dm_stage_cap - 1) / 2;
}
/* Only the lower third of this arena is reserved unconditionally.
 * A large placement with its device-only weights inside that floor
 * has the rest of the arena available for replacement. */
static int q38fx_backed_split(const Q38FlashChain *ch) {
    return ch->init_ar_n >= Q38_KEYS / 8 && ch->ar_pinned && ch->ar_pinned <= ch->ar_bytes / 3;
}
/* Keeping the routed slot map also lets the asynchronous copy stream
 * overlap the gate/up products with transfers of down weights. */
static int q38fx_reuse_route_map(const Q38FlashChain *ch, int slots, int rows) {
    /* A fixed split needs lookahead over the entire prompt. A reused
     * prefix may have a different working set. Keep projections in
     * batches for a dense prompt when the widest layer would take
     * more than three passes through the transfer bank.
     *
     * With a large resident set backed above the normal arena floor,
     * a single demand bank can also keep the route map for a fresh
     * prompt up to the number of experts in the widest layer. */

    if (ch->fixed_table && rows > Q38_EXPERTS && ch->dm_stage_cap > 0 &&
        ch->pool_stride && ch->dm_stage_size &&
        ch->dm_stage_size / ch->pool_stride <= ((size_t)ch->dm_stage_cap - 1) / 3) return 0;
    const int whole = rows > 0 && rows == ch->prompt_end && !ch->fixed_batch;
    return ch->ar_pinned && (!ch->fixed_table || whole) && ch->pool_n > 0 && ch->pool_n < Q38_KEYS &&
           !ch->promo_partial && !ch->mtp_on && slots > Q38_CUDA_BATCH_SLOTS &&
           ch->q38_auto && q38fx_fast_link(ch) && (!q38fx_batch_split(ch) ||
           (whole && ch->rows_stg_now != 2 && rows <= ch->dm_stage_cap &&
            q38fx_backed_split(ch)) ||
           (rows > 0 && (size_t)rows <= ch->dm_stage_size / ch->pool_stride /
                                       (ch->rows_stg_now == 2 ? 2 : 1)));
}
static double q38fx_ahead_us(int rows) {
    return 600. + 6.5 * rows;
}
/* Two lookahead banks can take up to a quarter of the stage each.
 * Require room for more than a batch of the widest experts in the
 * remaining slice, even before the runtime limits the copy window. */
static int q38fx_split_prefetch_room(const Q38FlashChain *ch) {
    const size_t reserve = (ch->dm_stage_size & ~(size_t)255) / 2;
    /* The host table includes backup copies of device slots. Count the
     * original device placement to avoid speculative reads when most
     * experts were already admitted on the card. */
    return ch->init_ar_n > 0 && ch->init_ar_n <= Q38_KEYS / 2 &&
           ch->pool_stride && reserve > CC_MOE_STAGE_MAP &&
           (reserve - CC_MOE_STAGE_MAP) / ch->pool_stride > Q38_CUDA_BATCH_SLOTS;
}
/* A split pool cannot replace arbitrary owners: some weights exist only
 * on the device. It can still prefetch from the registered host table
 * into the two temporary banks, in the order of the usage history. */
static int q38fx_split_ahead(const Q38FlashChain *ch) {
    return ch->q38_auto && ch->ar_pinned && ch->own && ch->pool_of &&
           ch->pool_n > 0 && ch->pool_n < Q38_KEYS && !ch->promo_partial && !ch->mtp_on &&
           !ch->placement.prior && !ch->npend && g_q38_mux_slots <= 1 && q38fx_fast_link(ch) &&
           (cc_device_capability(ch->dev) == 89 || (cc_device_capability(ch->dev) >= 80 &&
            (ch->fixed_table || q38fx_split_prefetch_room(ch)))) &&
           q38fx_stage_hot_first_on() &&
           q38_cuda_option("COLI_CUDA_Q38_ROUTER_PREFETCH", 1);
}
/* A small turn can overlap the transfer with routing even when the
 * layer is wide. Once rows outnumber the slots in the whole bank,
 * leave that bank to the two demand passes. */
static int q38fx_split_chunk_ahead(const Q38FlashChain *ch, int rows) {
    return q38fx_split_ahead(ch) && (!q38fx_batch_split(ch) ||
           (rows > 0 && (size_t)rows <= ch->dm_stage_size / ch->pool_stride));
}
/* The CPU can finish sparse down products while the copy engine fetches
 * the next layer. Leave the other half of the transfer window for demand
 * misses. Grouped prompts use their own schedule. */
static double q38fx_single_ahead_us(const Q38FlashChain *ch, int rows) {
    const int overlap = ch->iq4_threads && ch->iq4_us && cc_device_capability(ch->dev) == 89 &&
                        q38_cuda_option("COLI_CUDA_Q38_CPU_AVX2", 1) &&
                        q38_cuda_option("COLI_CUDA_Q38_CPU_TUNE", 1);
    return q38fx_ahead_us(rows) * (overlap || q38fx_split_ahead(ch) ? .5 : 1.);
}
/* The copy engine owns the two front banks. The remaining slice is
 * idle between the previous layer's last use and the next router.
 * Require space for at least the largest expanded dense projection. */
static int q38fx_stage_dense(const Q38FlashChain *ch, int rows) {
    if (rows <= 128 || rows > 2048 || ch->rows_stg_now != 2 || !ch->dm_stage_rg || !ch->q38_auto ||
        cc_bytes(ch->dm_stage_rg) < (size_t)2560 * 12288 * 2 || !q38_cuda_option("COLI_CUDA_Q38_DENSE_CACHE", 1))
        return 0;
    /* A full chunk can fuse both HC projections. For a shorter chunk
     * only pay to unpack weights if the predicted compute window exceeds
     * a bank transfer, allowing for rounding to the nearest MiB. */
    const int exposed = rows == 2048 || (ch->dm_rg_bank_bytes &&
                        q38fx_single_ahead_us(ch, rows) * ch->prefetch_gbs * 1000. > ch->dm_rg_bank_bytes + 524288.);
    return q38_cuda_option("COLI_CUDA_Q38_STAGE_DENSE", q38fx_fast_link(ch) && exposed);
}
static void q38fx_turn_prefix(Q38FlashChain *ch, int past, int rows) {
    /* The prefix is resolved after begin_turn. Discard history on a cold
     * forward, including the first forward after an unsuccessful restore. */
    if (ch->slru.decode) return;
    if (!ch->slru.turn_pre_rows) ch->placement.fresh_turn = 0;
    if (past) return;
    ch->placement.turn_weight = 0.f;
    /* A previous request on this worker may belong to another conversation.
     * Permit prompt placement again on a prefix miss. Preserve a warm set
     * and keep the replacement policy's record of earlier turns intact.
     * Very short prompts give too few routes to justify changing residents. */
    if (rows >= 128 && ch->slru.had_prior_turn && !ch->slru.turn_pre_rows && ch->q38_auto &&
        q38fx_fast_link(ch) && ch->placement.prior && ch->pool_n == Q38_KEYS &&
        ch->ar_n > 0 && ch->ar_n < Q38_KEYS && ch->promo_rate > 0 && q38fx_prefill_d2d_mode() &&
        !q38fx_win_warm(ch, 95))
        ch->placement.fresh_turn = 1;
}
/* a request begins: the prompt's counts, the decode's ledgers and the pressure windows start from nothing; conv_used persists across turns */
static void q38fx_slru_begin_turn(Model *m) {
    Q38FlashChain *ch = g_cuda_chain ? q38fx_of(m) : NULL;
    if (ch) {
        ch->kv_next = 0;
        ch->early_layers = 0;
        ch->retain_by_age = 0;
        ch->early_routes0 = ch->routes;
        ch->early_pool0 = ch->pool_reads;
        ch->early_bytes = ch->early_hits = ch->early_sent = 0;
    }
    if (!ch || !ch->ok || !q38fx_slru_on(ch)) return;
    Q38Slru *S = &ch->slru;
    const size_t NK = (size_t)m->c.layers * m->c.experts;
    const char *opt = getenv("COLI_CUDA_Q38_TURN_REUSE");
    const int automatic = ch->q38_auto && ch->pool_n == Q38_KEYS && !ch->promo_partial &&
                          ch->promo_rate > 0 && q38fx_prefill_d2d_mode();
    q38fx_turn_history(ch, NK, opt && *opt ? atoi(opt) : automatic ? 90 : 0);
    if (S->t > 0 || S->turn_pre_rows > 0) S->had_prior_turn = 1;
    ch->placement.recent = ch->placement.applied = ch->placement.ranked = ch->placement.use_suffix = 0;
    ch->placement.fresh_turn = 0;
    S->turn_pre_rows = 0;
    memset(S->pre, 0, NK * sizeof(uint16_t)); memset(S->last, 0, NK * sizeof(uint32_t)); memset(S->seen, 0, NK * sizeof(uint32_t));
    S->t = 0; S->stamp = 0; S->decode = 0;
    q38fx_slru_window_reset(S);
    q38fx_slru_rebuild(ch, m);
}
static void q38fx_recency_init(Q38FlashChain *ch);
/* Decide once per turn to keep the graph stable. A hot working set
 * leaves little latency to hide. On a fast link allow a single transfer
 * that fits the attention interval before demand staging starts. */
static int q38fx_early_pressure(uint64_t routes, uint64_t reads) {
    return routes && reads <= routes && reads >= routes / 4 + (routes % 4 != 0);
}
/* The grouped prompt can displace experts to hold temporary activations.
 * With at least one free slot per route across all size classes, that
 * prompt's host traffic can overstate pressure on the decode cache. */
static int q38fx_early_headroom(const Q38FlashChain *ch, int step) {
    if (!ch->owner || !ch->ar_view || step <= 0) return 0;
    int available = 0;
    for (int r = 0; r < ch->ar_n; ++r) {
        if (ch->owner[r] >= 0 || (ch->busy && ch->busy[r]) || !q38fx_slot_usable(ch, r)) continue;
        if (++available >= step) return 1;
    }
    return 0;
}
static int q38fx_early_slot(int64_t gu, int64_t dn, double gbs) {
    return gu > 0 && dn > 0 && gu <= UINT32_MAX && dn <= UINT32_MAX && !((gu | dn) & 255) &&
           isfinite(gbs) && gbs >= 19. && 2. * gu + dn <= 100000. * gbs;
}
/* When most prompt routes missed and fewer than eight full decode
 * steps fit, returned prompt slots alone can be misleading. Speculate
 * only when a whole expert fits in half the normal transfer window.
 * Mapped attention is already using the same link. */
static int q38fx_early_streamed(uint64_t routes, uint64_t reads, int slots, int step) {
    return routes && reads <= routes && reads > routes / 2 &&
           slots > 0 && step > 0 && slots / step < 8;
}
/* A preview reads the next router's own normalized input before the
 * attention residual is available. Its choice may only start a copy.
 * The actual MoE uses the ordinary post-attention reduction and router.
 * Keep Ada's original schedule. Elsewhere, once a fifth of the experts
 * fit, the previous router choices hide enough transfers to avoid the
 * extra reduction. Use the initial placement so graph replay is stable. */
static int q38fx_router_preview(const Q38FlashChain *ch, const Cfg *c) {
    return ch->q38_auto && ch->pool_n == Q38_KEYS && !ch->mtp_on &&
           c->hc_width == 10240 && c->hc_count == 4 && c->hc_rank == 320 &&
           ch->outdev && cc_bytes(ch->outdev) >= (size_t)c->hc_width * sizeof(float) &&
           (cc_device_capability(ch->dev) == 89 ||
            (cc_device_capability(ch->dev) >= 80 && ch->init_ar_n <= Q38_KEYS / 5));
}
static uint64_t q38fx_early_plan(Q38FlashChain *ch, Model *m) {
    const ColiCudaChainOps *ops = cc_ops();
    const Cfg *c = &m->c;
    if (!ops || ops->size < offsetof(ColiCudaChainOps, early_expert) + sizeof ops->early_expert ||
        !ops->early_expert || !ch->own || !ch->ret_voff || ch->pool_n != Q38_KEYS ||
        c->layers != Q38_LAYERS || !q38_cuda_experts(c->hidden, c->inter, c->topk, c->experts) ||
        !q38fx_fast_link(ch) || ch->routes < ch->early_routes0 || ch->pool_reads < ch->early_pool0) return 0;
    const uint64_t routes = ch->routes - ch->early_routes0, reads = ch->pool_reads - ch->early_pool0;
    const int pressure = q38fx_early_pressure(routes, reads);
    const int preview = q38fx_router_preview(ch, c);
    /* A large temporary loan may return many empty slots, yet leave room
     * for only a few steps once the long context's permanent KV is counted. */
    const int step = c->layers * c->topk;
    const int slots = ch->ar_view && ch->q38_auto ? q38fx_usable_ar_n(ch) : -1;
    const int tight = slots >= 0 && ch->ar_perm_lo < ch->ar_bytes / 2 && slots < 4 * step;
    /* Near capacity even a warm prefix can leave one or two off-card
     * choices per layer. Keep the link guard and the explicit opt-out. */
    const int limited = preview && slots > 0 && slots / step < c->topk &&
                        routes && reads <= routes && reads > routes / 8;
    const int automatic = limited || (ch->q38_auto && pressure && (tight || !q38fx_early_headroom(ch, step)));
    const int stream = ch->q38_auto && !automatic && !ch->kv_window_k &&
                       q38fx_early_streamed(routes, reads, slots, step);
    if (!q38_cuda_option("COLI_CUDA_Q38_EARLY_EXPERT", automatic || stream)) return 0;
    const double gbs = stream && !q38_cuda_option("COLI_CUDA_Q38_EARLY_EXPERT", 0) ?
                       .5 * ch->prefetch_gbs : ch->prefetch_gbs;
    uint64_t mask = 0;
    /* Use contextual input only after the embedding layer. */
    for (int i = 1; i < c->layers; ++i) {
        int64_t gu, dn;
        if (q38fx_pool_types(m, i, &gu, &dn) && q38fx_early_slot(gu, dn, gbs))
            mask |= UINT64_C(1) << i;
    }
    return mask;
}
/* Moving KV off the expert arena can bring the count just above the
 * step-based threshold, while long prompt counts still swamp the new
 * generation. Use the fraction of all experts that still fits. */
static int q38fx_sparse_history(const Q38FlashChain *ch, int step) {
    if (ch->routes < ch->early_routes0 || ch->pool_reads < ch->early_pool0) return 0;
    const uint64_t routes = ch->routes - ch->early_routes0, reads = ch->pool_reads - ch->early_pool0;
    const int slots = q38fx_usable_ar_n(ch);
    if (!ch->kv_window_k) return q38fx_early_streamed(routes, reads, slots, step);
    return ch->kv_tags && reads <= routes && reads > routes / 2 && slots > 0 && slots < Q38_KEYS / 4;
}
/* Express the prompt in the same units as a bounded number of decode
 * windows. Use the actual decayed sum in each layer: a single prompt
 * can span several independent groups and can have saturated pre counts. */
static void q38fx_bound_heat(uint32_t *heat, const Cfg *c) {
    for (int i = 0; i < c->layers; ++i) {
        uint32_t *h = heat + (size_t)i * c->experts;
        uint64_t total = 0;
        for (int e = 0; e < c->experts; ++e) total += h[e];
        if (!total) continue;
        const uint64_t goal = 4u * (4u * Q38S_WIN) * c->topk;
        for (int e = 0; e < c->experts; ++e)
            h[e] = (uint32_t)((h[e] * goal + total / 2) / total);
    }
}
/* A prompt temporarily borrows slots. Use the full arena count so a
 * large loan cannot make a well provisioned decode look starved.
 * The full-pool predictor also checks the associative banks. Its own
 * writes keep their home bank so host accounting stays unchanged. */
static int q38fx_cache_pressure(const Q38FlashChain *ch, int step) {
    if (!ch->q38_auto || ch->mtp_on || ch->promo_partial || step <= 0 ||
        (ch->early_layers && ch->pool_n != Q38_KEYS) ||
        getenv("COLI_CUDA_CHAIN_VERIFY_BANKS") || !q38_cuda_warp_stage() ||
        !q38_cuda_split_stage() || ch->routes < ch->early_routes0 || ch->pool_reads < ch->early_pool0)
        return 0;
    const uint64_t routes = ch->routes - ch->early_routes0, reads = ch->pool_reads - ch->early_pool0;
    if (q38fx_early_streamed(routes, reads, ch->ar_n, step)) return 1;
    /* On a split pool the only copy of each unbacked weight must stay
     * on the card. Immutable weights outside the arena do not occupy
     * its slots. If fewer than one step can rotate, even moderate host
     * traffic can keep asking for the same off-card experts. */
    if (!ch->kv_shared || !ch->ar_pinned || ch->pool_n <= 0 || ch->pool_n >= Q38_KEYS ||
        ch->fixed_n < 0 || ch->fixed_n >= Q38_KEYS - ch->pool_n) return 0;
    const int pinned = Q38_KEYS - ch->pool_n - ch->fixed_n;
    if (pinned > ch->ar_n || !reads || reads > routes) return 0;
    if (ch->ar_n - pinned >= step) {
        /* Scale the half-streamed boundary by the fraction of slots
         * that can actually rotate. Near that boundary an extra host
         * copy per promotion is costlier than retaining the bank. */
        return ch->ar_n / step < 8 && q38fx_batch_split(ch) && q38fx_backed_split(ch) &&
               q38fx_fast_link(ch) && q38fx_early_pressure(routes, reads) &&
               2. * ch->ar_n * (double)reads > (ch->ar_n - pinned) * (double)routes;
    }
    /* With very few replaceable slots, even a small miss fraction can
     * exhaust the arena in two steps. Estimate that traffic from this
     * prompt and keep recently staged weights across those steps. */
    return q38fx_early_pressure(routes, reads) ||
           2. * step * (double)reads > (ch->ar_n - pinned) * (double)routes;
}
/* the prompt is done and the first decode frame next: hottest 95% conv_used>0 slots in 16-bucket Main, coldest 5% + cold-boot in Window */
static void q38fx_slru_begin_decode(Model *m) {
    Q38FlashChain *ch = g_cuda_chain ? q38fx_of(m) : NULL;
    if (ch && ch->ok) {
        ch->early_layers = q38fx_early_plan(ch, m);
        ch->retain_by_age = q38fx_cache_pressure(ch, m->c.layers * m->c.topk);
    }
    if (!ch || !ch->ok || !q38fx_slru_on(ch)) return;
    Q38Slru *S = &ch->slru;
    memset(S->last, 0, (size_t)m->c.layers * m->c.experts * sizeof(uint32_t));
    S->t = 0; S->decode = 1;
    q38fx_recency_init(ch);
    /* Normalize a cold prefix once. A long prompt should not pin a set
     * of experts for hundreds of decode rows after the topic changes. */
    Q38Placement *p = &ch->placement;
    if (p->applied && (!S->had_prior_turn || p->turn_weight > 0.f || p->fresh_turn) &&
        S->turn_pre_rows >= 32 && S->turn_pre_rows < 2048) {
        const int tasks = p->margin > 0 || p->turn_weight > 0.f;
        for (int k = 0; k < Q38_KEYS; k++) {
            const float heat = tasks ? 6.f * q38fx_reuse_score(p, k) :
                3.f * p->prior[k].reuse[0] + .5f * log2f(1.f + S->pre[k]);
            ch->heat[k] = (uint32_t)heat;
        }
        ch->heat_tick = 0;
        p->recent = 1;
    } else if (ch->q38_auto && !p->ranked && S->turn_pre_rows >= Q38FX_DECAY && ch->heat &&
               ch->ar_view && ch->pool_n == Q38_KEYS && !ch->promo_partial &&
               m->c.layers == Q38_LAYERS && q38_cuda_experts(m->c.hidden, m->c.inter, m->c.topk, m->c.experts) &&
               q38fx_sparse_history(ch, m->c.layers * m->c.topk)) {
        q38fx_bound_heat(ch->heat, &m->c);
        ch->heat_tick = 0;
        p->recent = 1;
    }
    if (!q38s_adapt_on(ch, m)) for (int c0 = 0; c0 < S->ncls; c0++) S->cls[c0].win_pm = 0;
    q38fx_slru_window_reset(S);
    q38fx_slru_rebuild(ch, m);
}
/* a slot for candidate k of layer i (class cls): free/carve, else cold-boot fast admit, else direct-to-Main LFU, else Window recency/seed with W-TinyLFU filter */
static int q38fx_slru_take(Q38FlashChain *ch, Model *m, int i, int cls, const Q38SlruCand *cd, int prefill, int *s, int *v, int *kind, int *land_st, int *old_st) {
    Q38Slru *S = &ch->slru; Q38SlruClass *C = &S->cls[cls];
    const int E = m->c.experts, k = cd->key;
    uint32_t **hist = rt_counts_all();
    #define Q38S_HIST(j) (hist && hist[(j) / E] ? hist[(j) / E][(j) % E] : 0u)
    /* When most lookups already hit, a single pick is poor evidence
     * for changing the warm set, even if a slot is free. */
    const int hi_res = q38fx_hi_res(ch, m);
    const int warm85 = hi_res && q38fx_win_warm(ch, 85);
    const int bk = q38s_b(S->pre[k]);
    if (C->free.head >= 0) {
        if (!prefill && warm85 && !(cd->recent || (cd->first && bk > 0) || ch->heat[k] >= 2u)) { S->rejected++; return 0; }
        if (prefill && warm85 && S->pre[k] < 2) { S->rejected++; return 0; }
        *s = C->free.head; *v = -1; *kind = 0; *land_st = prefill ? Q38S_PROT : Q38S_PROB; *old_st = Q38S_FREE;
        q38s_put(S, *s, Q38S_BUSY, 0); return 1;
    }
    if (ch->ar_soff && ch->ar_bump + ch->ar_lsl[i] <= (ch->ar_view ? ch->ar_floor : ch->ar_bytes)) {
        if (!prefill && warm85 && !(cd->recent || (cd->first && bk > 0) || ch->heat[k] >= 2u)) { S->rejected++; return 0; }
        if (prefill && warm85 && S->pre[k] < 2) { S->rejected++; return 0; }
        const int r = q38fx_slot_add(ch, ch->ar_bump, cls);
        if (r >= 0) {
            ch->ar_bump += ch->ar_lsl[i]; *s = r; *v = -1; *kind = 0; *land_st = prefill ? Q38S_PROT : Q38S_PROB; *old_st = Q38S_FREE;
            q38s_put(S, r, Q38S_BUSY, 0); return 1;
        }
    }
    if (prefill) {
        const int h = q38s_prob_victim(ch, cls, i, E, 0u, 0);
        if (h < 0 || ch->owner[h] < 0) return 0;
        const int o = ch->owner[h];
        if (S->conv_used[o] && ch->heat[k] <= ch->heat[o]) { S->rejected++; return 0; }
        if (!S->conv_used[o] && warm85 && S->pre[k] < 2) { S->rejected++; return 0; }
        *s = h; *v = o; *kind = 2; *land_st = Q38S_PROT; *old_st = Q38S_PROB; q38s_put(S, h, Q38S_BUSY, 0);
        return 1;
    }
    /* decode: graduate warm Window heads into Main while Main < cap */
    if (C->cap > 0) {
        for (int g = 0; g < 8 && C->prot_n < (int32_t)C->cap && C->prob.n > 1; g++) {
            const int h0 = C->prob.head;
            if (h0 < 0 || ch->owner[h0] < 0) break;
            const int o0 = ch->owner[h0];
            if (S->conv_used[o0] && ch->heat[o0] >= 1u) { q38s_put_b(S, h0, Q38S_PROT, q38s_hb(ch->heat[o0]), 0); S->prom_prot++; }
            else break;
        }
    }
    const int hc = q38s_prob_victim(ch, cls, i, E, S->t, 1);
    if (hc >= 0 && ch->owner[hc] >= 0) {
        const int oc = ch->owner[hc];
        /* On cold start (<85% hit) fast-admit any miss over untouched .coli_usage; on high-hit tiers (>=85%, e.g. 32G)
         * protect the .coli_usage prefill backbone against 1-hit decode noise while still fast-admitting recurring/prompt-hot misses. */
        if (!warm85 || cd->recent || (cd->first && bk > 0) || ch->heat[k] >= 2u) {
            *s = hc; *v = oc; *kind = cd->recent ? 1 : 2; *land_st = Q38S_PROB; *old_st = Q38S_PROB; q38s_put(S, hc, Q38S_BUSY, 0);
            return 1;
        }
    }
    /* direct-to-Main LFU: strictly hotter than Main's exact min-heat slot enters Main directly */
    if (C->prot_n > 0) {
        const int ms = q38s_main_coldest(ch, cls, i, S->t, hist, E);
        if (ms >= 0) {
            const int mo = ch->owner[ms];
            if (ch->heat[k] > ch->heat[mo] || (ch->heat[k] == ch->heat[mo] && Q38S_HIST(k) > Q38S_HIST(mo))) {
                *s = ms; *v = mo; *kind = 2; *land_st = Q38S_PROT; *old_st = Q38S_PROT; q38s_put(S, ms, Q38S_BUSY, 0);
                return 1;
            }
        }
    }
    /* Window recency / seed admission + W-TinyLFU rescue filter into Main */
    const int h = q38s_prob_victim(ch, cls, i, E, S->t, 0);
    if (h < 0 || ch->owner[h] < 0) return 0;
    const int o = ch->owner[h];
    const int bv = q38s_b(S->pre[o]);
    const int seed = cd->first && bk > bv && (S->t <= Q38S_WIN || (C->sum_miss >= C->sum_visits && bk >= bv + 2));
    int why;
    if (cd->recent) why = 1;
    else if (seed) why = 2;
    else if (q38s_adapt_on(ch, m)) why = 2;   /* into Window head only: Main stays heat-protected */
    else { S->rejected++; return 0; }
    int victim_s = h, victim_o = o;
    if (C->prot_n > 0) {
        const int ms = q38s_main_coldest(ch, cls, i, S->t, hist, E);
        if (ms >= 0) {
            const int mo = ch->owner[ms];
            if (ch->heat[o] > ch->heat[mo] || (ch->heat[o] == ch->heat[mo] && Q38S_HIST(o) > Q38S_HIST(mo))) {
                q38s_put_b(S, h, Q38S_PROT, q38s_hb(ch->heat[o]), 0); S->prom_prot++;
                victim_s = ms; victim_o = mo;
            }
        }
    }
    *s = victim_s; *v = victim_o; *kind = why; *land_st = Q38S_PROB; *old_st = Q38S_PROB;
    q38s_put(S, victim_s, Q38S_BUSY, 0);
    return 1;
    #undef Q38S_HIST
}
/* the slot taken by q38fx_slru_take goes back where it was (nothing was queued for it) */
static void q38fx_slru_give_back(Q38FlashChain *ch, int s, int v, int old_st) {
    Q38Slru *S = &ch->slru;
    if (v < 0 || old_st == Q38S_FREE) q38s_put(S, s, Q38S_FREE, 1);
    else if (old_st == Q38S_PROT && ch->owner[s] >= 0) q38s_put_b(S, s, Q38S_PROT, q38s_hb(ch->heat[ch->owner[s]]), 1);
    else q38s_put(S, s, Q38S_PROB, 1);
}
/* one candidate through the shared executor: 1 queued, 0 not (the slot back), -1 the pend list could not grow (stop) */
static int q38fx_slru_emit_ex(Q38FlashChain *ch, Model *m, Q38FXPromo *P, int n, int i, int k, int s, int v, int from,
                              size_t soff, int *file, const void *const *d2d_ptrs) {
    Q38Slru *S = &ch->slru;
    int64_t gb, db; int ring = -1;
    const int e = k % m->c.experts;
    const char *src = ch->dm_res[k] == 2 ? q38fx_pool_host(ch, k) : NULL;
    (void)n;
    if (!q38fx_pool_types(m, i, &gb, &db)) return 0;
    if (!src && ch->promo_partial && !ch->dm_res[k]) {
        if (*file >= q38fx_promote_file() || ch->pr_n >= 64 || (ring = q38fx_pr_place(ch)) < 0) return 0;
        char *pd = (char *)cc_ptr(ch->pr_stage) + (size_t)ring * ch->pr_slot_bytes;
        const int j = ch->pr_n++;
        ch->pr_i[j] = i; ch->pr_e[j] = e; ch->pr_ring[j] = ring; ch->pr_gb[j] = gb; ch->pr_db[j] = db;
        src = pd; ch->pr_ticket[ring] = ~0u; ch->pr_from_file++; (*file)++;
    }
    if (!src) return 0;
    if (!q38fx_promo_add_ex(ch, m, P, i, k, s, v, ring, src, gb, db, from == 1 && ring < 0, soff,
                            ring < 0 ? d2d_ptrs : NULL)) {
        if (ring >= 0) { ch->pr_n--; ch->pr_ticket[ring] = 0; ch->pr_from_file--; (*file)--; }
        (void)S;
        return -1;
    }
    return 1;
}
static int q38fx_slru_emit(Q38FlashChain *ch, Model *m, Q38FXPromo *P, int n, int i, int k, int s, int v, int from, size_t soff, int *file) {
    return q38fx_slru_emit_ex(ch, m, P, n, i, k, s, v, from, soff, file, NULL);
}
static int q38fx_slru_eligible(const Q38FlashChain *ch, int k) {
    return ch->dm_res[k] == 2 || (ch->promo_partial && !ch->dm_res[k] && !ch->pr_fly[k]);   /* in the pool, or (partial) from the file; not on the card or on its way */
}
static void q38s_count_kind(Q38Slru *S, int kind) { if (kind == 0) S->adm_free++; else if (kind == 1) S->adm_recent++; else S->adm_seed++; }

#ifndef COLI_Q38_RECENCY_H
#define COLI_Q38_RECENCY_H
/* A tool request often changes topic between the instructions and the
 * generated text. Rank the experts within each slot class using a small
 * initial prior, one observation per decode frame, and a short recency
 * bonus. All moves still use the ordinary reservation and transfer path. */
enum { Q38_PRICE_BINS = 512, Q38_PRICE_CLASSES = 8 };
typedef struct Q38Recency {
    int next[Q38_KEYS], head[Q38_PRICE_CLASSES][Q38_PRICE_BINS], low[Q38_PRICE_CLASSES];
    float base[Q38_KEYS], hits[Q38_KEYS], age[256];
    float decay;
    int retain;
    float prompt[Q38_KEYS], strength;
} Q38Recency;

/* A split pool has no offline placement prior. When many host reads
 * compete for a useful set of movable slots, use this turn as a weak
 * initial score. The class lists still exclude pinned and busy slots. */
static int q38fx_split_recency(const Q38FlashChain *ch) {
    const Q38Slru *s = &ch->slru;
    if (!ch->q38_auto || ch->mtp_on || ch->promo_partial || ch->fixed_table ||
        !ch->ar_pinned || !ch->pool_of || ch->pool_n <= 0 || ch->pool_n >= Q38_KEYS ||
        ch->fixed_n || ch->placement.prior || ch->placement.applied || !s->pre ||
        s->turn_pre_rows <= 0 || s->nk != Q38_KEYS || !ch->ar_lcls || !ch->ar_rcls ||
        ch->ar_n <= 0 || ch->ar_n > Q38_KEYS || ch->ar_ncls > Q38_PRICE_CLASSES ||
        s->ncls > Q38_PRICE_CLASSES || ch->routes < ch->early_routes0 ||
        ch->pool_reads < ch->early_pool0 || g_q38_mux_slots > 1 ||
        getenv("COLI_CUDA_CHAIN_VERIFY_BANKS") || !q38fx_fast_link(ch) ||
        !q38fx_early_pressure(ch->routes - ch->early_routes0, ch->pool_reads - ch->early_pool0)) return 0;
    const int movable = ch->ar_n - (Q38_KEYS - ch->pool_n);
    /* With fewer movable slots than routes in a single step, admitting
     * misses in layer order can evict an expert before its next use.
     * The mapped KV path can rank the whole frame without borrowing a
     * staging bank. Keep the existing split schedule for larger pools. */
    if (movable < Q38_LAYERS * 10)
        return movable > 0 && ch->kv_shared && !ch->mx_rows && !ch->conv;
    return q38_cuda_warp_stage() && q38_cuda_split_stage() && cc_device_capability(ch->dev) == 89;
}

static void q38fx_recency_init(Q38FlashChain *ch) {
    Q38Placement *p = &ch->placement;
    Q38Slru *s = &ch->slru;
    p->ranked = 0;
    if (q38fx_split_recency(ch)) {
        if (!p->rank) p->rank = (Q38Recency *)malloc(sizeof *p->rank);
        Q38Recency *r = p->rank;
        if (!r) return;
        memset(r, 0, sizeof *r);
        r->decay = .985f;
        for (int t = 0; t < 256; t++) r->age[t] = .6f * expf(-t / 6.f);
        for (int k = 0; k < Q38_KEYS; k++)
            r->base[k] = .125f * log2f(1.f + (float)Q38_EXPERTS * s->pre[k] / s->turn_pre_rows);
        ch->retain_by_age = p->ranked = 1;
        return;
    }
    if (!p->applied || !p->prior ||
        (!p->turn_weight && ((s->had_prior_turn && !p->fresh_turn) || (p->margin <= 0 && !p->use_suffix))) ||
        ch->ar_n > Q38_KEYS || ch->ar_ncls > Q38_PRICE_CLASSES || !ch->ar_rcls ||
        s->ncls > Q38_PRICE_CLASSES || s->nk != Q38_KEYS || !ch->ar_lcls) return;
    if (!p->rank) p->rank = (Q38Recency *)malloc(sizeof *p->rank);
    Q38Recency *r = p->rank;
    if (!r) return;
    memset(r->hits, 0, sizeof r->hits);
    for (int t = 0; t < 256; t++) r->age[t] = 1.4f * expf(-t / 6.f);
    const int suffix = !p->turn_weight && p->use_suffix && p->margin <= 0;
    if (!suffix) for (int k = 0; k < Q38_KEYS; k++) r->base[k] = q38fx_reuse_score(p, k);
    float total = 0.f;
    for (int k = 0; k < Q38_KEYS; k++) total += r->base[k];
    /* With fewer than two slots per five experts, trust the actual
     * generated rows sooner and keep their frequency for longer. */
    const int sparse = !suffix && ch->ar_n * 5 < Q38_KEYS * 2;
    r->decay = sparse ? .985f : .96f;
    const float warm = ch->ar_n * 4 < Q38_KEYS ? .24f : .82f;
    const float weight = p->turn_weight ? warm : (suffix ? .55f : sparse ? .07f : .5f);
    const float scale = weight * Q38_KEYS / (total + .00001f);
    for (int k = 0; k < Q38_KEYS; k++) r->base[k] *= scale;
    /* A request with more text from the same conversation often
     * needs prompt experts that were cold during the last response.
     * Store a bounded adjustment once. The replacement path can only
     * act on an expert requested by the current router. */
    r->strength = 0.f;
    r->retain = 0;
    if (s->pre && s->turn_pre_rows > 0 && ch->ar_n > 0 &&
        q38_cuda_option("COLI_CUDA_Q38_RETAIN_PROMPT", ch->q38_auto)) {
        const int narrow = ch->ar_n * 4 < Q38_KEYS;
        r->retain = narrow ? 1 : sparse ? 2 : 3;
        const int history = p->turn_weight > 0.f && p->previous;
        for (int k = 0; k < Q38_KEYS; k++) {
            const float now = log2f(1.f + 512.f * s->pre[k] / s->turn_pre_rows);
            const float old = history ? p->previous->demand[k] : now;
            if (narrow) {
                const float freq = history ? .5f * (fminf(now, 1.f) + fminf(old, 1.f)) : fminf(now, 1.f);
                const float prior = fminf(2.f, fmaxf(-1.f, p->prior[k].margin));
                r->prompt[k] = (1.f + prior) * .25f + freq;
            } else {
                const float avg = history ? .5f * (now + old) : now;
                r->prompt[k] = fminf(1.f, .5f * avg);
            }
        }
    }
    p->ranked = 1;
}

static int q38fx_recency_bin(const Q38Recency *r, const Q38Slru *s, int k, uint32_t t) {
    const uint32_t age = s->last[k] ? t - s->last[k] : 255u;
    float base = r->base[k];
    if (r->strength > 0.f) base += r->strength * r->prompt[k];
    const int b = (int)((base + r->hits[k] + r->age[age > 255 ? 255 : age]) * 32.f);
    return b < Q38_PRICE_BINS ? b : Q38_PRICE_BINS - 1;
}

/* A layer at the prompt staging limit may exchange two of its own
 * experts, but cannot donate a slot to another layer. Keep such slots
 * in order for the next candidate. Only unlink the chosen victim. */
static int q38fx_recency_slot(Q38FlashChain *ch, int cl, int li, int E, int limit, int probes) {
    Q38Recency *r = ch->placement.rank;
    Q38Slru *s = &ch->slru;
    int b = r->low[cl];
    while (b < Q38_PRICE_BINS && r->head[cl][b] < 0) ++b;
    r->low[cl] = b;
    if (b >= limit) { s->rejected++; return -1; }
    for (; b < limit && probes > 0; ++b) {
        int *link = &r->head[cl][b];
        while (*link >= 0 && probes > 0) {
            const int slot = *link, old = ch->owner[slot];
            --probes;
            if (old >= 0 && q38s_can_evict_layer(ch, old / E, li, E)) {
                *link = r->next[slot];
                return slot;
            }
            link = &r->next[slot];
        }
    }
    return -1;
}

/* Rank both the incoming experts and the residents before applying any
 * moves. Keep slots used by this frame, in flight, pinned, or lent to KV. */
static void q38fx_recency_pick(Q38FlashChain *ch, Model *m, int n) {
    Q38Slru *s = &ch->slru;
    Q38Recency *r = ch->placement.rank;
    const uint32_t t = ++s->t;
    /* Use the count of frames already processed. Neither length nor
     * contents of any future request need to be predicted here. */
    if (r->retain == 1) r->strength = 4.f * fmaxf(0.f, fminf(1.f, ((float)t - 24.f) * (1.f / 24.f)));
    if (r->retain == 2) r->strength = 1.f;
    if (r->retain == 3) r->strength = 2.f * fmaxf(0.f, fminf(1.f, ((float)t - 48.f) * (1.f / 12.f)));
    const int E = m->c.experts, K = m->c.topk;
    for (int k = 0; k < Q38_KEYS; ++k) r->hits[k] *= r->decay;
    int nc = 0;
    for (int i = 0; i < m->c.layers; i++) if (ch->dm_ran[i]) {
        const int *ids = (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K;
        for (int j = 0; j < n * K; j++) {
            if ((unsigned)ids[j] >= (unsigned)E) continue;
            const int k = i * E + ids[j];
            if (s->last[k] == t) continue;
            s->last[k] = t;
            r->hits[k] += 1.f;
            if (ch->vslot[k] < 0 && q38fx_slru_eligible(ch, k))
                s->sort_buf[nc++] = (Q38SlruSort){(unsigned)q38fx_recency_bin(r, s, k, t), k};
        }
    }
    if (!nc) return;
    memset(r->head, -1, sizeof r->head);
    for (int cl = 0; cl < s->ncls; cl++) r->low[cl] = Q38_PRICE_BINS;
    for (int j = 0; j < ch->ar_n; j++) {
        const int k = ch->owner[j];
        if (k < 0 || s->last[k] == t || ch->busy[j] || !q38fx_slot_usable(ch, j)) continue;
        if (s->st[j] != Q38S_PROT && s->st[j] != Q38S_PROB) continue;
        const int cl = s->scls[j], b = q38fx_recency_bin(r, s, k, t);
        r->next[j] = r->head[cl][b];
        r->head[cl][b] = j;
        if (b < r->low[cl]) r->low[cl] = b;
    }
    qsort(s->sort_buf, nc, sizeof *s->sort_buf, q38s_sort_desc);
    const int probes = q38_cuda_option("COLI_CUDA_Q38_VICTIMS", ch->q38_auto) ? 128 : 1;
    int done = 0, file = 0;
    Q38FXPromo batch;
    batch.nu = batch.nh = batch.nd = batch.bb.n = 0;
    for (int j = 0; j < nc && done < ch->promo_rate; j++) {
        const int k = s->sort_buf[j].id, i = k / E, cl = ch->ar_lcls[i];
        if (!q38fx_slru_eligible(ch, k)) continue;
        int slot = s->cls[cl].free.head, victim = -1;
        if (slot < 0) {
            slot = q38fx_recency_slot(ch, cl, i, E, (int)s->sort_buf[j].key, probes);
            if (slot < 0) continue;
            victim = ch->owner[slot];
        }
        size_t off = 0;
        const int from = q38fx_promo_source(ch, m, n, k, &off);
        if (from < 0) { ch->promo_defer++; continue; }
        const int old = s->st[slot];
        q38s_put(s, slot, Q38S_BUSY, 0);
        s->sb[slot] = Q38S_PROB;
        const int rc = q38fx_slru_emit(ch, m, &batch, n, i, k, slot, victim, from, off, &file);
        if (rc <= 0) {
            q38fx_slru_give_back(ch, slot, victim, old);
            if (rc < 0) break;
            continue;
        }
        q38s_count_kind(s, victim < 0 ? 0 : 1);
        done++;
    }
    q38fx_promo_finish(ch, m, &batch);
}
#endif

/* a prompt's batch: top off-card experts by (pre[k], heat[k], hist[k], -k) across all chunks of the prompt */
static void q38fx_slru_prefill_pick(Q38FlashChain *ch, Model *m, int n, int s_total) {
    Q38Slru *S = &ch->slru; Cfg *c = &m->c; const int L = c->layers, E = c->experts;
    if (L <= 0 || q38fx_braked(ch) || ch->placement.applied ||
        (ch->placement.active && ch->placement.n)) return;
    /* Long layer-major prompts already at >=95% hit skip end-of-prefill H2D bursts ONLY when no empty free slots exist. */
    q38fx_slru_rebuild(ch, m);
    int has_free = 0;
    for (int cl = 0; cl < S->ncls; cl++) if (S->cls[cl].free.n > 0) { has_free = 1; break; }
    if (!has_free && s_total >= 4096 && q38fx_win_warm(ch, 95)) return;
    const int budget = (s_total >= 4096 && !q38fx_win_warm(ch, 90)) ? 2 * ch->promo_rate : ch->promo_rate;
    const int lcap = ((budget + L - 1) / L) * 2;
    int ldone[256] = {0};
    const int NK = L * E;
    uint32_t **hist = rt_counts_all();
    int nc = 0;
    for (int k = 0; k < NK; k++) {
        if (ch->vslot[k] >= 0 || !S->pre[k] || !q38fx_slru_eligible(ch, k)) continue;
        const uint64_t pr = S->pre[k] < 0xFFFFu ? (uint64_t)S->pre[k] : 0xFFFFull;
        const uint64_t ht = ch->heat[k] < 0xFFFFFFu ? (uint64_t)ch->heat[k] : 0xFFFFFFull;
        const uint32_t h0 = (hist && hist[k / E]) ? hist[k / E][k % E] : 0u;
        const uint64_t hi = h0 < 0xFFFFFFu ? (uint64_t)h0 : 0xFFFFFFull;
        S->sort_buf[nc++] = (Q38SlruSort){(pr << 48) | (ht << 24) | hi, k};
    }
    if (nc > 1) qsort(S->sort_buf, (size_t)nc, sizeof(Q38SlruSort), q38s_sort_desc);
    int done = 0, file = 0;
    Q38FXPromo P; P.nu = P.nh = P.nd = 0; P.bb.n = 0;
    for (int j = 0; j < nc && done < budget; j++) {
        const int k = S->sort_buf[j].id, i = k / E, cls = ch->ar_soff ? ch->ar_lcls[i] : 0;
        if (i < 256 && ldone[i] >= lcap) continue;
        if (!q38fx_slru_eligible(ch, k)) continue;
        size_t soff = 0;
        const void *pf_sp[3] = {NULL, NULL, NULL};
        const int from = q38fx_promo_source(ch, m, n, k, &soff);
        if (from < 0) { ch->promo_defer++; continue; }
        const int pf_d2d = (from == 0 && q38fx_prefill_stage_ptrs(ch, m, k, pf_sp));
        /* Leva 3.3 (SeqMoE PCIe arbiter, Rule 5 regime-gated): on low/mid-residency PCIe-bound tiers (!hi_res, <35% base VRAM)
         * skip post-prefill non-pf_d2d H2D bursts on multi-turn chats (had_prior_turn: arena already warm) and long >=16K prompts
         * (unlocalized S->pre) where 245-490 MB H2D on c->cs collides with urgent decode bd_stage_1d_retain_k reads; preserve
         * localized cold-boot seeding on single-turn <=8K prompts (e.g. p4096) and hi_res (32G SPEC_GATE). */
        if (from == 0 && !pf_d2d && q38fx_pcie_arbiter_on() && q38fx_promote_d2d_mode() > 0 && ch->pool_of &&
            !q38fx_hi_res(ch, m) && (S->had_prior_turn || s_total >= 16384)) continue;
        Q38SlruCand cd = {k, 1, 0};
        int s, v, kind, land_st, old_st;
        if (!q38fx_slru_take(ch, m, i, cls, &cd, 1, &s, &v, &kind, &land_st, &old_st)) continue;
        S->sb[s] = (uint8_t)land_st;
        const int r = q38fx_slru_emit_ex(ch, m, &P, n, i, k, s, v, from, soff, &file, pf_d2d ? pf_sp : NULL);
        if (r <= 0) { q38fx_slru_give_back(ch, s, v, old_st); if (r < 0) goto out; continue; }
        q38s_count_kind(S, kind); done++; if (i < 256) ldone[i]++;
    }
out:
    ch->promo_cursor = (ch->promo_cursor + 1) % L;
    q38fx_promo_finish(ch, m, &P);
}
/* a decode frame (one forward of n <= Q38FX_DM_ROWS rows): hits & Main bucket refreshes first, then D2D admissions */
static void q38fx_slru_decode_pick(Q38FlashChain *ch, Model *m, int n) {
    Q38Slru *S = &ch->slru; Cfg *c = &m->c; const int L = c->layers, E = c->experts, K = c->topk, Cc = S->cands_cap;
    if (L <= 0 || n > Q38FX_DM_ROWS || q38fx_braked(ch)) return;
    if (ch->placement.ranked && ch->ar_n <= Q38_KEYS) {
        q38fx_recency_pick(ch, m, n);
        return;
    }
    const uint32_t t = ++S->t;
    uint32_t **hist = rt_counts_all();
    for (int cl = 0; cl < S->ncls; cl++) S->cls[cl].cur_miss = S->cls[cl].cur_visits = 0;
    memset(S->cand_n, 0, (size_t)L * sizeof(int));
    for (int i = 0; i < L; i++) {   /* pass 1: what the frame used */
        if (!ch->dm_ran[i]) continue;
        const int cls = ch->ar_soff ? ch->ar_lcls[i] : 0;
        Q38SlruClass *C = &S->cls[cls];
        C->cur_visits++;
        const int *ids = (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K;
        for (int a = 0; a < n * K; a++) {
            const int e = ids[a];
            if (e < 0 || e >= E) continue;
            const int k = i * E + e;
            S->conv_used[k] = 1;
            if (S->last[k] == t) continue;   /* one observation of an expert of a layer a frame */
            const uint32_t pv = S->last[k]; S->last[k] = t;
            const int recent = pv && t - pv <= Q38S_WIN, s = ch->vslot[k];
            if (s >= 0 && s < S->cap) {   /* on the card: a hit (a pinned slot's too: no miss) */
                if (S->st[s] == Q38S_PROB || S->st[s] == Q38S_PROT) {
                    const int cs = S->scls[s]; Q38SlruClass *Cs = &S->cls[cs];
                    if (S->st[s] == Q38S_PROT) q38s_put_b(S, s, Q38S_PROT, q38s_hb(ch->heat[k]), 0);
                    else if (recent && Cs->cap > 0) {
                        if (Cs->prot_n < (int32_t)Cs->cap) { q38s_put_b(S, s, Q38S_PROT, q38s_hb(ch->heat[k]), 0); S->prom_prot++; }
                        else {
                            const int ms = q38s_main_coldest(ch, cs, i, t, hist, E);
                            if (ms >= 0 && ch->heat[k] >= ch->heat[ch->owner[ms]]) {
                                q38s_put(S, ms, Q38S_PROB, 0); S->demote_prot++;
                                q38s_put_b(S, s, Q38S_PROT, q38s_hb(ch->heat[k]), 0); S->prom_prot++;
                            } else q38s_put(S, s, Q38S_PROB, 0);
                        }
                    } else q38s_put(S, s, Q38S_PROB, 0);
                }
                continue;
            }
            C->cur_miss++;
            if (S->ghost && S->ghost[k] && q38s_adapt_on(ch, m)) {
                if (!C->win_pm) C->win_pm = 50;
                C->win_pm = S->ghost[k] == 1 ? (C->win_pm + 10 > 500 ? 500 : (uint16_t)(C->win_pm + 10))
                                             : (C->win_pm < 60 ? 50 : (uint16_t)(C->win_pm - 10));
                S->ghost[k] = 0;
                C->cap = q38s_cap_c(C, C->elig);
                while (C->prot_n > (int32_t)C->cap) {
                    int ms = -1;
                    for (int b = 0; b < Q38S_HB && ms < 0; b++) {
                        int r = C->main_b[b].head;
                        if (r < 0) continue;
                        int best = -1; uint32_t bh = 0xFFFFFFFFu, bhist = 0xFFFFFFFFu;
                        for (int g = 0; r >= 0 && g < 8; r = S->next[r], g++) {
                            const int o = ch->owner[r];
                            if (o < 0 || S->last[o] == t) continue;
                            const uint32_t ho = ch->heat[o], hi = (hist && hist[o / E]) ? hist[o / E][o % E] : 0u;
                            if (best < 0 || ho < bh || (ho == bh && hi < bhist)) { best = r; bh = ho; bhist = hi; }
                        }
                        ms = best >= 0 ? best : C->main_b[b].head;
                    }
                    if (ms < 0) break;
                    q38s_put(S, ms, Q38S_PROB, 0);
                    S->demote_prot++;
                }
            }
            if (S->cand_n[i] < Cc && q38fx_slru_eligible(ch, k)) S->cand[(size_t)i * Cc + S->cand_n[i]++] = (Q38SlruCand){k, pv == 0, (uint8_t)recent};
        }
    }
    for (int cl = 0; cl < S->ncls; cl++) {   /* the 16-frame window, this frame in */
        Q38SlruClass *C = &S->cls[cl]; const int w = (int)(t % Q38S_WIN);
        C->sum_miss += C->cur_miss - C->miss[w]; C->miss[w] = C->cur_miss;
        C->sum_visits += C->cur_visits - C->visits[w]; C->visits[w] = C->cur_visits;
    }
    int done = 0, file = 0;
    Q38FXPromo P; P.nu = P.nh = P.nd = 0; P.bb.n = 0;
    for (int step = 0; step < L && done < ch->promo_rate; step++) {   /* pass 2: the admissions, from layer (t - 1) % L */
        const int i = (int)((t - 1 + (uint32_t)step) % (uint32_t)L), cls = ch->ar_soff ? ch->ar_lcls[i] : 0;
        for (int j = 0; j < S->cand_n[i] && done < ch->promo_rate; j++) {
            const Q38SlruCand cd = S->cand[(size_t)i * Cc + j];
            if (!q38fx_slru_eligible(ch, cd.key)) continue;
            size_t soff = 0;
            const int from = q38fx_promo_source(ch, m, n, cd.key, &soff);
            if (from < 0) { ch->promo_defer++; continue; }
            int s, v, kind, land_st, old_st;
            if (!q38fx_slru_take(ch, m, i, cls, &cd, 0, &s, &v, &kind, &land_st, &old_st)) continue;
            S->sb[s] = (uint8_t)land_st;
            const int r = q38fx_slru_emit(ch, m, &P, n, i, cd.key, s, v, from, soff, &file);
            if (r <= 0) { q38fx_slru_give_back(ch, s, v, old_st); if (r < 0) goto out; continue; }
            if (v >= 0 && q38s_adapt_on(ch, m)) q38s_ghost_put(S, v, old_st == Q38S_PROT);
            q38s_count_kind(S, kind); done++;
        }
    }
out:
    q38fx_promo_finish(ch, m, &P);
}
static void q38fx_slru_free(Q38FlashChain *ch) {
    Q38Slru *S = &ch->slru;
    free(S->cls); free(S->prev); free(S->next); free(S->lres); free(S->st); free(S->scls); free(S->sb); free(S->conv_used);
    free(S->last); free(S->seen); free(S->pre); free(S->cand); free(S->cand_n); free(S->sort_buf); free(S->ghost); free(S->gring);
    memset(S, 0, sizeof *S);
}
static uint64_t q38fx_slru_fnv64(uint64_t h, const Q38FlashChain *ch) {
    const Q38Slru *S = &ch->slru;
    if (!S->ready) return h;
    h = q38fx_fnv64_mix(h, &S->t, sizeof S->t);
    if (S->conv_used && S->nk) h = q38fx_fnv64_mix(h, S->conv_used, S->nk);
    for (int c = 0; c < S->ncls; c++) {
        const Q38SlruClass *C = &S->cls[c];
        const Q38SlruList *ls[2] = {&C->free, &C->prob};
        for (int q = 0; q < 2; q++) {
            h = q38fx_fnv64_mix(h, &ls[q]->n, sizeof ls[q]->n);
            for (int r = ls[q]->head, g = 0; r >= 0 && g < S->cap; r = S->next[r], g++) h = q38fx_fnv64_mix(h, &r, sizeof r);
        }
        h = q38fx_fnv64_mix(h, &C->prot_n, sizeof C->prot_n);
        for (int b = 0; b < Q38S_HB; b++) {
            const Q38SlruList *mb = &C->main_b[b];
            h = q38fx_fnv64_mix(h, &mb->n, sizeof mb->n);
            for (int r = mb->head, g = 0; r >= 0 && g < S->cap; r = S->next[r], g++) h = q38fx_fnv64_mix(h, &r, sizeof r);
        }
        h = q38fx_fnv64_mix(h, &C->cap, sizeof C->cap);
    }
    return h;
}
