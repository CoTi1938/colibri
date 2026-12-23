/* Lotto 8: host-side invariants for STAGE_FIFO 3-phase disjoint fetch partitioning,
 * 4-bank/2-bank decode verify cache retention & partial-frame invalidation, SNAP_UP
 * prefix restore semantics, and runtime env switches (non-cached).
 * Every test uses poisoned buffers and includes negative checks that fail on bad state. */
#define main qwen38_main_unused
#include "../qwen38.c"
#undef main

#ifdef _WIN32
#undef unsetenv
#define unsetenv(name) _putenv_s(name, "")
#endif

#include "qwen36_fake_cuda.h"
#include "../qwen36_tier.c"

static int t_fails;
static void tk(int ok, const char *what) {
    if (ok) { printf("  ok   %s\n", what); return; }
    printf("  FAIL %s\n", what);
    t_fails++;
}

/* Captured cc_fetch_stage calls */
#define MAX_FS_CALLS 64
#define MAX_FS_ITEMS 1024
typedef struct {
    int wait_bank, mark_bank, n;
    CcFetch items[MAX_FS_ITEMS];
} FsRec;
static FsRec g_fs[MAX_FS_CALLS];
static int g_fs_n;
static int g_fs_fail;

static int fake_fetch_stage(CcBuf *dst, const CcFetch *r, int n, int wait_free_bank, int mark_fetched_bank) {
    if (g_fs_fail || !dst || (!r && n > 0) || n < 0 || n > MAX_FS_ITEMS || g_fs_n >= MAX_FS_CALLS) return 0;
    FsRec *rec = &g_fs[g_fs_n++];
    rec->wait_bank = wait_free_bank;
    rec->mark_bank = mark_fetched_bank;
    rec->n = n;
    for (int i = 0; i < n; i++) {
        rec->items[i] = r[i];
        memcpy((char *)dst->d + r[i].dst, r[i].src, r[i].bytes);
    }
    return 1;
}
static int fake_fetch_stub(CcBuf *dst, const CcFetch *r, int n) { return fake_fetch_stage(dst, r, n, -1, 0); }
static int fake_fetch_at_stub(CcBuf *dst, const CcFetch *r, int n, int bank) { return fake_fetch_stage(dst, r, n, -1, bank); }
static int fake_fetch_wait_stub(void) { return 1; }
static int fake_fetch_done_stub(void) { return 1; }
static int fake_fetch_wait_at_stub(int bank) { (void)bank; return 1; }
static int fake_fetch_done_at_stub(int bank) { (void)bank; return 1; }
static int fake_cols_decline(CcBuf *tab, CcBuf *x, CcBuf *ids, CcBuf *w, CcBuf *hid,
                             CcBuf *y, const CcMoe *p, int cols) {
    return -1;
}

static int interval_contains(const size_t iv[4], size_t byte_off) {
    return (byte_off >= iv[0] && byte_off < iv[1]) || (byte_off >= iv[2] && byte_off < iv[3]);
}

static void test_l8_2_stage_fifo(void) {
    printf(" L8.2: STAGE_FIFO binary search, exact layout & 3-phase disjoint partitioning\n");
    tk(q38fx_phase_width(8192, 2048, 4096) == 4096 &&
       q38fx_phase_width(6144, 2048, 4096) == 4096 &&
       q38fx_phase_width(4437, 2048, 4096) == 4096,
       "a complete group, an odd chunk and a short prefill tail share the same split kernel");
    tk(!q38fx_phase_width(3080, 2048, 3072) &&
       !q38fx_phase_width(2048, 2048, 2048) &&
       !q38fx_phase_width(6144, 2048, 0) &&
       !q38fx_phase_width(3060, 2048, 4096),
       "an unaligned group cannot lend a chunk to a decode-sized tail");
    int exact = 1;
    for (int rows = 128; rows <= 2048; rows *= 2) {
        for (int width = 2 * rows; width <= 16 * rows; width += rows) {
            for (int tail = 0; tail <= rows; ++tail) {
                const int total = 3 * width + tail;
                const int g = q38fx_phase_width(total, rows, width);
                int left = total;
                while (left) {
                    const int take = q38fx_phase_take(left, rows, g);
                    if (take <= Q38FX_DM_ROWS || take > width || take > left ||
                        (take != left && take % rows)) { exact = 0; break; }
                    left -= take;
                }
            }
        }
    }
    tk(exact, "all prompt tails fit the existing buffers without splitting an attention chunk");
    const size_t gu_sz = 2 * 4096, dn_sz = 4096; /* 8 KiB GU, 4 KiB DN => 12 KiB/expert */
    const size_t S = 64 * 1024; /* 64 KiB stage => max 5 experts (60 KiB) */
    tk(q38fx_fifo_fits(5, 0, S, gu_sz, dn_sz) == 1, "5 experts (60 KiB) fit in 64 KiB stage from pos 0");
    tk(q38fx_fifo_fits(6, 0, S, gu_sz, dn_sz) == 0, "negative: 6 experts (72 KiB) do NOT fit in 64 KiB stage");
    tk(q38fx_fifo_fits(5, 44 * 1024, S, gu_sz, dn_sz) == 1, "5 experts fit with single wrap starting at 44 KiB");
    /* Verify that a second wrap is rejected: pos0=60KiB, S=64KiB -> r=0 wraps to 0 (a0=0), 5 experts = 60KiB <= 64KiB */
    tk(q38fx_fifo_fits(5, 60 * 1024, S, gu_sz, dn_sz) == 1, "r=0 wrap resets a0=0 cleanly");
    /* If pos0=8KiB, S=64KiB, gu_sz=24KiB, dn_sz=16KiB -> 2 experts need 80KiB > 64KiB -> must fail */
    tk(q38fx_fifo_fits(2, 8 * 1024, S, 24 * 1024, 16 * 1024) == 0, "negative: 2 experts needing 80 KiB rejected in 64 KiB stage");

    /* Build a realistic 3-layer chain with varying off-card counts to force wrap & overlaps between layers 0, 1, 2 */
    enum { TL = 3, TE = 12, TH = 64, TI = 64, TK = 2 };
    Model m; Q38FlashChain ch; int gtg[TL], gtd[TL];
    memset(&m, 0, sizeof m); memset(&ch, 0, sizeof ch);
    m.c.layers = TL; m.c.experts = TE; m.c.hidden = TH; m.c.inter = TI; m.c.topk = TK;
    for (int i = 0; i < TL; i++) gtg[i] = gtd[i] = GQ_Q8_0;
    G.on = 1; G.nl = TL; G.wfmt = QT_GGUF; G_gtg = gtg; G_gtd = gtd;
    int64_t gb = 0, db = 0;
    tk(q38fx_pool_types(&m, 0, &gb, &db) == 1, "pool_types valid for Q8_0 test geometry");
    const size_t pg = Q38FX_PAD(gb), pd = Q38FX_PAD(db), pst = 2 * pg + pd;
    const int NK = TL * TE;
    CcBuf *pbuf[1];
    pbuf[0] = cc_buf((size_t)NK * pst, CC_DOWN);
    uint8_t *pp = (uint8_t *)cc_ptr(pbuf[0]);
    for (size_t i = 0; i < (size_t)NK * pst; i++) pp[i] = (uint8_t)((i * 131 + (i / pst) * 19 + 7) & 0xff);
    ch.pool_buf = pbuf; ch.pool_nb = 1; ch.pool_per = NK; ch.pool_stride = pst; ch.pool_n = NK;
    ch.pool_of = (int32_t *)malloc((size_t)NK * sizeof(int32_t));
    ch.dm_host = (CcExpert *)calloc((size_t)NK, sizeof(CcExpert));
    ch.dm_res = (uint8_t *)calloc((size_t)NK, 1);
    ch.dm_part = (int *)calloc(TL, sizeof(int));
    for (int j = 0; j < NK; j++) {
        ch.pool_of[j] = j;
        ch.dm_res[j] = (j % TE < 8) ? 2 : 1; /* 8 pooled experts per layer */
    }
    /* Stage holds 10 experts (256-B aligned) so layer 0 uses 8, layer 1 wraps and overlaps layer 0 GU+D, layer 2 wraps again */
    const size_t stg_sz = 10 * pst;
    ch.dm_stage = cc_buf(stg_sz, CC_DEV);
    ch.dm_stage_size = stg_sz;
    ch.dm_stage_cap = 8;
    ch.ar_lsl = NULL; ch.ar_slot = pst;
    memset(cc_ptr(ch.dm_stage), 0xCD, stg_sz);

    setenv("COLI_CUDA_CHAIN_STAGE_FIFO", "1", 1);
    setenv("COLI_CUDA_CHAIN_STAGE_RING", "1", 1);
    tk(q38fx_stage_table(&ch, &m) == 1 && ch.dm_fifo_built == 1, "q38fx_stage_table builds FIFO layout");
    tk(ch.dm_fifo_bytes == TL * 8 * pst, "FIFO traffic counts the packed off-card weights once");
    tk(ch.dm_staged_ord[0] == 0 && ch.dm_staged_ord[1] == 1 && ch.dm_staged_ord[2] == 2,
       "dm_staged_ord assigns sequential alternating parity 0, 1, 2");

    /* Verify exact byte-level 3-phase disjoint partition for (cur=0 -> nxt=1) and (cur=1 -> nxt=2) */
    uint8_t *cov = (uint8_t *)calloc(stg_sz, 1);
    int all_disjoint = 1, all_phase_rules = 1, all_bytes_match = 1, saw_nonempty_p0 = 0, saw_nonempty_p1 = 0, saw_nonempty_p2 = 0;
    for (int cur = 0; cur < 2; cur++) {
        const int nxt = cur + 1;
        const size_t *ivg = ch.dm_iv_gu + 4 * (size_t)cur;
        const size_t *ivd = ch.dm_iv_d + 4 * (size_t)cur;
        memset(cc_ptr(ch.dm_stage), 0xEE, stg_sz);
        memset(cov, 0, stg_sz);
        g_fs_n = 0;
        for (int ph = 0; ph < 3; ph++) {
            const int wb = ph == 0 ? -1 : (ph == 1 ? 0 : 1);
            tk(q38fx_stage_fifo_emit(&ch, nxt, cur, ph, wb, 0, 2) == 1, ph == 0 ? "emit phase 0 GU" : ph == 1 ? "emit phase 1 GU" : "emit phase 2 GU");
            tk(q38fx_stage_fifo_emit(&ch, nxt, cur, ph, wb, 1, 3) == 1, ph == 0 ? "emit phase 0 D" : ph == 1 ? "emit phase 1 D" : "emit phase 2 D");
        }
        /* Check every recorded fetch item against its phase invariant & byte coverage */
        for (int c = 0; c < g_fs_n; c++) {
            const int ph = g_fs[c].wait_bank == -1 ? 0 : (g_fs[c].wait_bank == 0 ? 1 : 2);
            if (g_fs[c].n > 0) {
                if (ph == 0) saw_nonempty_p0 = 1;
                if (ph == 1) saw_nonempty_p1 = 1;
                if (ph == 2) saw_nonempty_p2 = 1;
            }
            for (int k = 0; k < g_fs[c].n; k++) {
                const CcFetch f = g_fs[c].items[k];
                for (size_t o = f.dst; o < f.dst + f.bytes; o++) {
                    if (o >= stg_sz || cov[o]) all_disjoint = 0;
                    cov[o] = 1;
                    const int in_g = interval_contains(ivg, o);
                    const int in_d = interval_contains(ivd, o);
                    if (ph == 0 && (in_g || in_d)) all_phase_rules = 0;
                    if (ph == 1 && (!in_g || in_d)) all_phase_rules = 0;
                    if (ph == 2 && !in_d) all_phase_rules = 0;
                }
            }
        }
        /* Every byte of every staged expert of nxt MUST match pool bytes (proves Phase0 U Phase1 U Phase2 == 100% coverage, zero poison 0xEE left) */
        for (int e = 0; e < 8; e++) {
            const size_t j = (size_t)nxt * TE + e;
            const CcExpert *x = &ch.dm_hostb[j];
            const uint8_t *src = pp + (size_t)ch.pool_of[j] * pst;
            if (memcmp(x->g, src, (size_t)gb) != 0 ||
                memcmp(x->u, src + pg, (size_t)gb) != 0 ||
                memcmp(x->d, src + 2 * pg, (size_t)db) != 0) {
                all_bytes_match = 0;
            }
        }
    }
    tk(all_disjoint, "3-phase fetch sub-batches are pairwise byte-disjoint");
    tk(all_phase_rules, "Phase 0 avoids cur GU+D, Phase 1 overlaps only cur GU, Phase 2 overlaps cur D");
    tk(saw_nonempty_p0 && saw_nonempty_p1 && saw_nonempty_p2, "all 3 phases (0, 1, 2) exercised non-trivially");
    tk(all_bytes_match, "staged GU+D bytes match pool 100% bit-for-bit with zero 0xEE poison surviving");

    /* Negative test: empty phase must NOT call cc_fetch_stage (so ev_fetched[bank] is not pushed past earlier copies) */
    g_fs_n = 0;
    /* Layer 0's IV_gu+IV_d occupies [0, 8*pst); make a dummy layer whose fetch falls strictly inside IV_d of layer 0 -> Phase 0 must emit 0 calls */
    ch.dm_iv_gu[0] = 0; ch.dm_iv_gu[1] = 0; ch.dm_iv_gu[2] = 0; ch.dm_iv_gu[3] = 0;
    ch.dm_iv_d[0] = 0; ch.dm_iv_d[1] = stg_sz; ch.dm_iv_d[2] = 0; ch.dm_iv_d[3] = 0;
    tk(q38fx_stage_fifo_emit(&ch, 1, 0, 0, -1, 0, 2) == 1 && g_fs_n == 0,
       "empty Phase 0 skips cc_fetch_stage completely (preserves ev_fetched ordering)");

    /* Runtime non-cached switch test */
    setenv("COLI_CUDA_CHAIN_STAGE_FIFO", "0", 1);
    tk(q38fx_stage_fifo_on() == 0, "COLI_CUDA_CHAIN_STAGE_FIFO=0 toggles dynamically without static cache");
    tk(q38fx_stage_table(&ch, &m) == 1 && ch.dm_fifo_built == 0, "STAGE_FIFO=0 falls back cleanly to legacy ring");
    tk(!ch.dm_fifo_bytes, "legacy staging invalidates the complete FIFO estimate");
    setenv("COLI_CUDA_CHAIN_STAGE_FIFO", "1", 1);
    ch.dm_stage_cap = 7;
    tk(q38fx_stage_table(&ch, &m) && ch.dm_fifo_built && !ch.dm_fifo_bytes,
       "a partial layer is ineligible for automatic whole-layer copies");
    {
        Q38FlashChain tiny = {0};
        size_t rowsz[TL] = {pst, pst, pst};
        int32_t owner = 0;
        const size_t held = fake_chain_dev_bytes;
        tiny.ar_bytes = (size_t)4 << 20;
        tiny.ar_perm_lo = tiny.ar_floor = tiny.ar_bytes;
        tiny.ar_view = cc_buf(tiny.ar_bytes, CC_DEV);
        tiny.kv_shared = tiny.q38_auto = 1;
        tiny.ar_pinned = tiny.ar_slot = pst;
        tiny.ar_n = 1; tiny.owner = &owner;
        tiny.pool_of = ch.pool_of; tiny.pool_n = NK; tiny.pool_lst = rowsz;
        tiny.pool_stride = pst; tiny.dm_stage_cap = TE;
        tiny.dm_stage_size = 6 * pst;
        tiny.dm_stage = cc_buf(tiny.dm_stage_size, CC_DEV);
        m.c.hc_width = 128; m.c.hc_count = 2;
        int segment = 6144;
        tk(q38fx_arena_scratch_borrow(&tiny, &m, &segment, 2048) &&
           segment == 4096 && tiny.dm_stage_down && !tiny.dm_stage_saved &&
           tiny.ar_floor >= tiny.ar_pinned && tiny.hyper_all &&
           (uintptr_t)cc_ptr(tiny.hyper_all) + cc_bytes(tiny.hyper_all) <= (uintptr_t)cc_ptr(tiny.dm_stage_down),
           "an oversized three-chunk tail fits a pair plus a disjoint down bank");
        q38fx_arena_scratch_release(&tiny, &m);
        tk(!tiny.dm_stage_down && tiny.ar_floor == tiny.ar_bytes &&
           tiny.stage_dirty && !tiny.prefill_stage_valid && owner == 0,
           "the split tail releases scratch without evicting device-only weights");
        cc_free(tiny.ar_view);
        tiny.ar_bytes = (size_t)36 << 20;
        tiny.ar_view = cc_buf(tiny.ar_bytes, CC_DEV);
        const size_t g = 8192;
        const size_t four = q38fx_pad256(g * m.c.hc_width * 4) +
            q38fx_pad256(cc_moe_hid_floats((int)g, TK, 128, TI, TE) * 4) +
            2 * q38fx_pad256(g * TH * 4) + q38fx_pad256(g * m.c.hc_count * 4) +
            2 * q38fx_pad256(g * TK * 4);
        tiny.ar_perm_lo = tiny.ar_floor = tiny.ar_bytes / 3 + four + tiny.dm_stage_size / 2;
        segment = (int)g;
        tk(q38fx_arena_scratch_borrow(&tiny, &m, &segment, 2048) &&
           segment == 6144 && tiny.dm_stage_down && !tiny.dm_stage_saved &&
           tiny.ar_floor >= tiny.ar_bytes / 3 && tiny.mg_w &&
           (uintptr_t)cc_ptr(tiny.mg_w) + cc_bytes(tiny.mg_w) <= (uintptr_t)cc_ptr(tiny.dm_stage_down),
           "three full chunks fit the extra down bank where four leave too little room");
        q38fx_arena_scratch_release(&tiny, &m);
        tiny.dm_stage_cap = 6;
        tiny.prefetch_gbs = 56.;
        tiny.ar_perm_lo = tiny.ar_floor = tiny.ar_bytes / 3 + four - 256;
        segment = (int)g;
        tk(q38fx_arena_scratch_borrow(&tiny, &m, &segment, 2048) &&
           segment == 6144 && !tiny.dm_stage_down && !tiny.dm_stage_saved &&
           tiny.ar_floor >= tiny.ar_bytes / 3 && tiny.mg_w,
           "a complete staging allocation keeps three chunks together if four just miss");
        q38fx_arena_scratch_release(&tiny, &m);
        tiny.prefetch_gbs = 12.;
        segment = (int)g;
        tk(q38fx_arena_scratch_borrow(&tiny, &m, &segment, 2048) && segment == 4096,
           "the slow-link planner still halves a group with a full staging allocation");
        q38fx_arena_scratch_release(&tiny, &m);
        cc_free(tiny.dm_stage); cc_free(tiny.ar_view);
        tk(held == fake_chain_dev_bytes, "the down bank only borrowed existing storage");
    }
    /* A small tail can hold just the down matrices. The two banks
     * have the same offsets but independent copy/consumer fences. */
    ch.dm_stage_cap = TE;
    for (int j = 0; j < NK; ++j) ch.dm_res[j] = 2;
    ch.dm_stage_down = cc_buf((size_t)TE * pd, CC_DEV);
    tk(q38fx_stage_table(&ch, &m) && ch.dm_fifo_built && ch.dm_fifo_bytes == (size_t)NK * pst,
        "an independent down bank fits the two extra experts per layer");
    g_fs_n = 0;
    memset(cc_ptr(ch.dm_stage), 0x78, stg_sz);
    memset(cc_ptr(ch.dm_stage_down), 0x41, (size_t)TE * pd);
    tk(q38fx_stage_from_ex(&ch, &m, 0, -1), "initial fetch populates both banks");
    for (int layer = 0; layer < TL; ++layer) {
        if (layer) {
            g_fs_n = 0;
            for (int ph = 0; ph < 3; ++ph) {
                tk(q38fx_stage_fifo_emit(&ch, layer, layer-1, ph, 0, 0, 2) &&
                   q38fx_stage_fifo_emit(&ch, layer, layer-1, ph, 1, 1, 3),
                   "emit the next layer in two disjoint banks");
                tk(g_fs_n == ph, "each full bank waits for its own readers");
            }
        }
        int ok = 1;
        for (int e = 0; e < TE; ++e) {
            const size_t j = (size_t)layer * TE + e;
            const CcExpert *x = &ch.dm_hostb[j];
            ok &= x->g && x->u && x->d &&
                !memcmp(x->g, pp + j * pst, gb) &&
                !memcmp(x->u, pp + j * pst + pg, gb) &&
                !memcmp(x->d, pp + j * pst + 2 * pg, db);
        }
        tk(ok, "each layer reads the exact gate, up and down bytes in the separate banks");
    }
    cc_free(ch.dm_stage_down); ch.dm_stage_down = NULL;
    /* Six complete experts fit, or nine gate/up pairs, or every down
     * projection. Emulate the two consumers and poison the shared space
     * before each layer to catch reads from the wrong phase. */
    size_t sizes[TL] = {pst, pst, pst};
    ch.pool_lst = sizes;
    ch.dm_stage_size = 6 * pst;
    const size_t held = fake_chain_dev_bytes;
    for (int j = 0; j < NK; ++j) {
        ch.dm_host[j].g = pp + j * pst;
        ch.dm_host[j].u = pp + j * pst + pg;
        ch.dm_host[j].d = pp + j * pst + 2 * pg;
        ch.dm_host[j].host = 1;
    }
    tk(q38fx_stage_table(&ch, &m) && q38fx_phase_pressure(&ch, TL, TE),
       "an incomplete FIFO with substantial mapped traffic can share its stage");
    {
        Q38FlashChain wide = ch;
        const ColiCudaChainOps saved = fake_chain_table;
        fake_chain_table.moe_cols = fake_cols_decline;
        const int rows = 2048, n = 4 * rows;
        CcBuf scratch = {.bytes = cc_moe_hid_floats(n, TK, 128, TI, TE) * 4};
        wide.dm_hid = &scratch;
        wide.dm_fmt = 100;
        wide.q38_auto = wide.own = wide.ar_pinned = 1;
        wide.hyper = cc_buf((size_t)n * TH * 4, CC_DEV);
        const size_t initial = fake_chain_dev_bytes;
        wide.prefetch_gbs = 12.;
        tk(!q38fx_phase_output(&wide, &m, n, rows), "slow links keep the existing buffers");
        Q38FlashChain pair = wide;
        pair.pool_n = Q38_KEYS;
        tk(!q38fx_routed_pair(&pair, &m, 2 * rows, 2 * rows, rows), "a slow link keeps pair prefetch");
        pair.prefetch_gbs = 28.;
        const int cutoff = (16 * TE + TK - 1) / TK;
        tk(!q38fx_routed_chunk(&pair, &m.c, cutoff - 1) &&
           q38fx_routed_chunk(&pair, &m.c, cutoff) && !q38fx_routed_chunk(&pair, &m.c, rows + 1),
           "short groups keep placement until the incomplete bank has enough routed work");
        tk(q38fx_routed_pair(&pair, &m, 2 * rows, 2 * rows, rows) &&
           q38fx_routed_pair(&pair, &m, rows + 137, rows + 137, rows) &&
           !q38fx_routed_pair(&pair, &m, n, 2 * rows, rows) &&
           !q38fx_routed_pair(&pair, &m, rows, rows, rows) &&
           !q38fx_routed_pair(&pair, &m, 2 * rows + 1, 2 * rows + 1, rows),
           "only an entire two-chunk prompt can avoid the partial layer prefetch");
        pair.placement.active = 1;
        pair.placement.turn_weight = 0.9f;
        pair.pool_stride = pst;
        const int slots = (int)(pair.dm_stage_size / pst);
        tk(!q38fx_turn_bank(&pair, &m.c, slots - 1) && q38fx_turn_bank(&pair, &m.c, slots),
           "a cached turn uses one bank once its rows cover the bank's expert slots");
        pair.prefetch_gbs = 12.;
        tk(!q38fx_turn_bank(&pair, &m.c, slots), "a slower link keeps speculative copies");
        pair.prefetch_gbs = 50.;
        pair.placement.fetch_only = 1;
        tk(!q38fx_turn_bank(&pair, &m.c, slots), "fetch-only passes keep their transfer order");
        pair.placement.fetch_only = 0;
        pair.placement.turn_weight = 0.f;
        tk(!q38fx_turn_bank(&pair, &m.c, slots), "a fresh request keeps the two-bank lookahead");
        pair.placement.active = 0;
        pair.pool_n--;
        tk(!q38fx_routed_pair(&pair, &m, 2 * rows, 2 * rows, rows), "a split pool keeps its own transfer schedule");
        tk(!q38fx_routed_chunk(&pair, &m.c, rows), "a split pool retains its existing single-chunk schedule");
        wide.prefetch_gbs = 28.;
        wide.ar_scratch_active = 1;
        tk(!q38fx_phase_output(&wide, &m, n, rows), "an arena loan keeps its own output");
        wide.ar_scratch_active = 0;
        scratch.bytes -= 4;
        tk(!q38fx_phase_output(&wide, &m, n, rows), "a partial output tile cannot extend the group");
        scratch.bytes += 4;
        setenv("COLI_CUDA_Q38_GROUP_FIT", "0", 1);
        tk(!q38fx_phase_output(&wide, &m, n, rows), "the group-fit opt-out keeps ordinary chunk storage");
        unsetenv("COLI_CUDA_Q38_GROUP_FIT");
        tk(q38fx_phase_output(&wide, &m, n, rows) == n && cc_dev_addr(wide.mg_y) == cc_dev_addr(wide.hyper) &&
           fake_chain_dev_bytes == initial, "the output borrows exactly one existing chunk allocation");
        tk(q38fx_phase_group(&wide, &m, n, rows, n) == n &&
           cc_dev_addr(wide.mg_y) == cc_dev_addr(wide.hyper), "all four chunks use one pair of weight transfers");
        q38fx_prompt_buffers_free(&wide);
        tk(!wide.mg_y && cc_bytes(wide.hyper) == (size_t)n * TH * 4 && fake_chain_dev_bytes == initial,
           "ending the prompt releases the view and preserves its owner");
        wide.dm_fifo_bytes = 3 * pst * TE;
        wide.kv_shared = 1;
        wide.pool_n = Q38_KEYS - 1;
        wide.prefetch_gbs = 12.;
        tk(!q38fx_phase_output(&wide, &m, n, rows) && !wide.ar_min_cols,
           "a complete FIFO on a slower link keeps the original group width");
        wide.prefetch_gbs = 28.;
        setenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX", "4096", 1);
        tk(!q38fx_phase_output(&wide, &m, n, rows), "an explicit group limit also covers a complete FIFO");
        unsetenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX");
        tk(q38fx_phase_output(&wide, &m, n, rows) == n && wide.ar_min_cols == 128 &&
           cc_dev_addr(wide.mg_y) == cc_dev_addr(wide.hyper) && wide.dm_hid == &scratch &&
           !q38fx_phase_group(&wide, &m, n, rows, n) && q38fx_moe_group_rows(&wide, &m, 0, n, rows) == n,
           "a complete FIFO routes all four chunks in one pass using the original scratch");
        q38fx_prompt_buffers_free(&wide);
        tk(!wide.mg_y && !wide.ar_min_cols && fake_chain_dev_bytes == initial,
           "returning the standalone output also restores the ordinary slice width");
        /* The widest layer may be only a few slots short even though
         * every slot kept by the FIFO is valid for both chunks. */
        wide.dm_fifo_bytes = 0;
        wide.pool_stride = 1u << 20; wide.dm_stage_cap = 8;
        wide.dm_stage_size = 7u << 20;
        tk(q38fx_stream_output(&wide) && q38fx_phase_output(&wide, &m, n, rows) == n &&
           wide.ar_min_cols == 128 && cc_dev_addr(wide.mg_y) == cc_dev_addr(wide.hyper) &&
           fake_chain_dev_bytes == initial,
           "a nearly complete FIFO groups four chunks using the idle output buffer");
        q38fx_prompt_buffers_free(&wide);
        wide.ar_n = 128;
        tk(q38fx_standalone_pair(&wide, rows, 2 * rows) &&
           q38fx_standalone_pair(&wide, rows, rows + rows / 2) &&
           !q38fx_standalone_pair(&wide, rows, rows) &&
           !q38fx_standalone_pair(&wide, rows, 2 * rows + 1),
           "an independent pair can use early routing with a short second chunk");
        wide.ar_scratch_active = 1;
        tk(!q38fx_standalone_pair(&wide, rows, 2 * rows), "an arena loan keeps its own routing schedule");
        wide.ar_scratch_active = 0;
        wide.verify_active = 1;
        tk(!q38fx_standalone_pair(&wide, rows, 2 * rows), "an active verification cannot lend its workspace");
        wide.verify_active = 0;
        wide.dm_stage_size--;
        tk(!q38fx_standalone_pair(&wide, rows, 2 * rows), "insufficient pair coverage keeps demand transfers");
        tk(!q38fx_stream_output(&wide), "a partial bank below pair coverage keeps the original staging schedule");
        wide.dm_stage_size++;
        wide.fixed_batch = 1;
        tk(!q38fx_stream_output(&wide), "a fixed batch still needs its separate transfer passes");
        wide.fixed_batch = 0;
        wide.prefetch_gbs = 12.;
        tk(!q38fx_stream_output(&wide), "a partial FIFO on a slow link must retain its old schedule");
        wide.prefetch_gbs = 28.; wide.dm_fifo_built = 0;
        tk(!q38fx_stream_output(&wide), "an unbuilt FIFO cannot borrow the output buffer");
        tk(!wide.mg_y && !wide.ar_min_cols && fake_chain_dev_bytes == initial,
           "near-complete staging returns every borrowed view");
        cc_free(wide.hyper);
        fake_chain_table = saved;
    }
    ch.lm_phase_rows = 4096;
    tk(q38fx_stage_table(&ch, &m) && !ch.dm_fifo_bytes && held == fake_chain_dev_bytes,
       "both phases use the existing device allocation");
    for (int i = 0; i < TL; ++i) {
        g_fs_n = 0;
        memset(cc_ptr(ch.dm_stage), 0xCD, stg_sz);
        tk(q38fx_stage_from_ex(&ch, &m, i, -1) && g_fs_n == 1 && g_fs[0].mark_bank == 2*(i&1),
           "only gate/up is copied before the first consumer");
        int ng = 0, nd = 0, ok = 1;
        for (int e = 0; e < TE; ++e) {
            const int j = i * TE + e;
            const CcExpert *x = &ch.dm_hostb[j];
            ng += x->g != ch.dm_host[j].g;
            ok &= !memcmp(x->g, pp + j * pst, gb) && !memcmp(x->u, pp + j * pst + pg, gb);
        }
        tk(ok && ng == 9, "each gate/up pair matches its source, including the mapped tail");
        tk(cc_fetch_stage(ch.dm_stage, ch.dm_fr_d + ch.dm_fro_d[i], ch.dm_frn_d[i], 0, 1),
           "down can reuse the retired gate/up bytes");
        for (int e = 0; e < TE; ++e) {
            const int j = i * TE + e;
            const CcExpert *x = &ch.dm_hostb[j];
            nd += x->d != ch.dm_host[j].d;
            ok &= !memcmp(x->d, pp + j * pst + 2 * pg, db);
        }
        for (size_t j = ch.dm_stage_size; j < stg_sz; ++j)
            ok &= ((uint8_t *)cc_ptr(ch.dm_stage))[j] == 0xCD;
        tk(ok && nd == TE, "down covers extra experts without crossing the stage boundary");
    }
    ch.q38_auto = 1;
    ch.mg_y = cc_buf(2 * pg + 128, CC_DEV);
    ch.hn = cc_buf(4 * pg + 128, CC_DEV);
    const size_t with_outputs = fake_chain_dev_bytes;
    tk(q38fx_stage_table(&ch, &m) && fake_chain_dev_bytes == with_outputs,
       "extra gate/up pairs need no new allocation");
    for (int i = 0; i < TL; ++i) {
        const int bank = 2 * (i & 1);
        memset(cc_ptr(ch.mg_y), 0xD4, cc_bytes(ch.mg_y));
        memset(cc_ptr(ch.hn), 0xB6, cc_bytes(ch.hn));
        g_fs_n = 0;
        int ok = q38fx_stage_from_ex(&ch, &m, i, -1) && g_fs_n == 1;
        ok &= *(uint8_t *)cc_ptr(ch.mg_y) == 0xD4 && *(uint8_t *)cc_ptr(ch.hn) == 0xB6;
        ok &= q38fx_phase_fetch(&ch, i, TE, bank) && g_fs_n == 3;
        ok &= g_fs[1].n == 1 && g_fs[2].n == 2 && g_fs[1].wait_bank == bank && g_fs[2].mark_bank == bank;
        ok &= ((uint8_t *)cc_ptr(ch.mg_y))[2 * pg] == 0xD4 && ((uint8_t *)cc_ptr(ch.hn))[4 * pg] == 0xB6;
        for (int e = 0; e < TE; ++e) {
            const int j = i * TE + e;
            const CcExpert *x = &ch.dm_hostb[j];
            ok &= x->g != ch.dm_host[j].g && !x->host && !memcmp(x->g, pp + j * pst, gb) &&
                  !memcmp(x->u, pp + j * pst + pg, gb);
        }
        tk(ok, "the route fence protects both borrowers and only whole pairs fit");
        memset(cc_ptr(ch.mg_y), 0xFD, cc_bytes(ch.mg_y));
        memset(cc_ptr(ch.hn), 0xEF, cc_bytes(ch.hn));
        ok = cc_fetch_stage(ch.dm_stage, ch.dm_fr_d + ch.dm_fro_d[i], ch.dm_frn_d[i], bank, bank + 1);
        for (int e = 0; e < TE; ++e) {
            const int j = i * TE + e;
            ok &= !memcmp(ch.dm_hostb[j].d, pp + j * pst + 2 * pg, db);
        }
        tk(ok, "down stays exact after both temporary gate/up copies are overwritten");
    }
    g_fs_fail = 1;
    tk(!q38fx_phase_fetch(&ch, 0, TE, 0), "a failed copy aborts the group before gate/up");
    g_fs_fail = 0;
    ch.lm_gu_tail = cc_buf(2 * pg, CC_DEV);
    g_fs_n = 0;
    tk(q38fx_stage_table(&ch, &m) && q38fx_phase_fetch(&ch, 0, TE, 0) && g_fs_n == 3 &&
       g_fs[0].n == 1 && g_fs[1].n == 1 && g_fs[2].n == 1 &&
       !memcmp(cc_ptr(ch.lm_gu_tail), g_fs[0].items[0].src, 2 * pg) &&
       !memcmp(cc_ptr(ch.mg_y), g_fs[1].items[0].src, 2 * pg) &&
       !memcmp(cc_ptr(ch.hn), g_fs[2].items[0].src, 2 * pg),
       "the arena tail, output and normalization buffers each receive a distinct complete pair");
    CcBuf *norm = ch.hn;
    ch.ws_arena = cc_buf(2 * pg, CC_DEV);
    ch.hn = cc_slice(ch.ws_arena, 0, 2 * pg);
    g_fs_n = 0;
    tk(ch.hn && q38fx_stage_table(&ch, &m) && q38fx_phase_fetch(&ch, 0, TE, 0) &&
       g_fs_n == 2 && !ch.lm_gu_count[0][2], "normalization sharing expert scratch never receives gate/up pairs");
    {
        uint8_t attn[TL] = {0, 0, 1};
        CcExpert fixed[TL * TE] = {0};
        m.c.is_attn = attn;
        ch.fixed_table = fixed;
        ch.kv_shared = 1;
        ch.kv_window_v = cc_buf(2 * pg + 128, CC_DEV);
        const size_t held_v = fake_chain_dev_bytes;
        memset(cc_ptr(ch.kv_window_v), 0xD5, cc_bytes(ch.kv_window_v));
        ch.kv_next = ch.kv_window_end = 17;
        g_fs_n = 0;
        tk(q38fx_stage_table(&ch, &m) && ch.lm_gu_count[0][3] == 1 && !ch.lm_gu_count[1][3] &&
           ch.lm_gu_count[2][3] == 1 && fake_chain_dev_bytes == held_v,
           "only whole pairs use the value window and a prefetched layer keeps it");
        tk(q38fx_phase_fetch(&ch, 1, TE, 2) && g_fs_n == 2 && ch.kv_window_end == 17 &&
           ch.kv_next == 17 && *(uint8_t *)cc_ptr(ch.kv_window_v) == 0xD5,
           "a concurrent prefix fetch keeps its rows and watermark");
        g_fs_n = 0;
        tk(q38fx_phase_fetch(&ch, 2, TE, 0) && g_fs_n == 3 && !ch.kv_window_end && !ch.kv_next &&
           !memcmp(cc_ptr(ch.kv_window_v), g_fs[2].items[0].src, 2 * pg) &&
           ((uint8_t *)cc_ptr(ch.kv_window_v))[2 * pg] == 0xD5,
           "borrowing a published window invalidates its position without crossing the buffer");
        ch.kv_window_k = cc_buf(5 * pd + 256, CC_DEV);
        ch.kv_tags = cc_slice(ch.kv_window_k, 4 * pd, pd + 256);
        const size_t held_k = fake_chain_dev_bytes;
        ch.dm_stage_size = 3 * pst;
        tk(ch.kv_tags && q38fx_stage_table(&ch, &m) && ch.lm_down_ahead[0] == 4 &&
           !ch.lm_down_ahead[1] && ch.lm_down_ahead[2] == 4 &&
           ch.dm_frn_d[0] == TE && fake_chain_dev_bytes == held_k,
           "the key window adds down slots outside the tag area and preserves a live prefetch");
        memset(cc_ptr(ch.kv_window_k), 0x5D, cc_bytes(ch.kv_window_k));
        memset(cc_ptr(ch.dm_stage), 0xAC, stg_sz);
        const CcFetch *down = ch.dm_fr_d + ch.dm_fro_d[0];
        ch.kv_next = ch.kv_window_end = 42;
        g_fs_n = 0;
        int down_ok = q38fx_start_down(&ch, down, 4, 1) && g_fs_n == 1 &&
                      g_fs[0].wait_bank == 1 && g_fs[0].mark_bank == 1 &&
                      !ch.kv_next && !ch.kv_window_end;
        for (size_t j = 0; j < stg_sz; ++j) down_ok &= ((uint8_t *)cc_ptr(ch.dm_stage))[j] == 0xAC;
        for (size_t j = 0; j < cc_bytes(ch.kv_tags); ++j) down_ok &= ((uint8_t *)cc_ptr(ch.kv_tags))[j] == 0x5D;
        tk(down_ok, "the early down copies leave both gate/up and the decode tags untouched");
        down_ok = cc_fetch_stage(ch.dm_stage, down + 4, ch.dm_frn_d[0] - 4, 0, 1);
        for (int e = 0; e < TE; ++e)
            down_ok &= !memcmp(ch.dm_hostb[e].d, pp + e * pst + 2 * pg, db);
        tk(down_ok, "both parts reconstruct the exact down projection for every expert");
        ch.fixed_table = NULL;
        tk(q38fx_stage_table(&ch, &m) && ch.lm_down_ahead[0] == 4 && ch.lm_gu_count[0][3] &&
           !ch.lm_down_ahead[1] && !ch.lm_gu_count[1][3] && fake_chain_dev_bytes == held_k,
           "a shared split without fixed weights can borrow the same idle windows");
        g_fs_fail = 1;
        tk(!q38fx_start_down(&ch, down, 4, 1), "failed early down copies abort the group");
        g_fs_fail = 0;
        ch.dm_stage_size = 6 * pst;
        ch.kv_shared = 0;
        tk(q38fx_stage_table(&ch, &m) && !ch.lm_gu_count[0][3] && !ch.lm_down_ahead[0],
           "a private attention plane is never staging storage");
        cc_free(ch.kv_tags); ch.kv_tags = NULL;
        cc_free(ch.kv_window_k); ch.kv_window_k = NULL;
        cc_free(ch.kv_window_v); ch.kv_window_v = NULL;
        ch.fixed_table = NULL;
        m.c.is_attn = NULL;
    }
    q38fx_moe_ws_drop(&ch);
    tk(!ch.hn, "workspace growth retires the normalization slice");
    cc_free(ch.ws_arena); ch.ws_arena = NULL; ch.hn = norm;
    cc_free(ch.lm_gu_tail); ch.lm_gu_tail = NULL;
    setenv("COLI_CUDA_Q38_PHASE_EXTRA", "0", 1);
    g_fs_n = 0;
    tk(q38fx_stage_table(&ch, &m) && q38fx_phase_fetch(&ch, 0, TE, 0) && !g_fs_n,
       "disabling extra staging clears the temporary fetch lists");
    unsetenv("COLI_CUDA_Q38_PHASE_EXTRA");
    cc_free(ch.mg_y); ch.mg_y = NULL;
    cc_free(ch.hn); ch.hn = NULL;
    ch.q38_auto = 0;
    ch.lm_phase_rows = 0;
    ch.dm_stage_size = stg_sz;
    tk(q38fx_stage_table(&ch, &m) && !q38fx_phase_pressure(&ch, TL, TE),
       "a nearly complete layer keeps the overlapping FIFO");
    ch.pool_lst = NULL;
    unsetenv("COLI_CUDA_CHAIN_STAGE_FIFO"); unsetenv("COLI_CUDA_CHAIN_STAGE_RING");

    free(cov);
    free(ch.pool_of); free(ch.dm_host); free(ch.dm_res); free(ch.dm_part);
    free(ch.dm_hostb); free(ch.dm_fro); free(ch.dm_frn); free(ch.dm_fr); free(ch.dm_iv);
    free(ch.dm_fr_gu); free(ch.dm_fr_d); free(ch.dm_fro_gu); free(ch.dm_frn_gu);
    free(ch.dm_fro_d); free(ch.dm_frn_d); free(ch.dm_staged_ord); free(ch.dm_iv_gu); free(ch.dm_iv_d);
    cc_free(ch.dm_tabb); cc_free(ch.dm_stage); cc_free(pbuf[0]);
}

static void test_decode_views(void) {
    uint8_t attn[4] = {0, 0, 0, 1};
    Model m = {0};
    Cfg *c = &m.c;
    c->layers = 4; c->is_attn = attn; c->hidden = 64; c->hc_width = 256; c->hc_rank = 16;
    c->q_heads = 2; c->kv_heads = 2; c->head_dim = 256;
    c->idx_dim = 128; c->idx_ratio = 4; c->idx_budget = 32; c->idx_qheads = 4;
    c->dn_vheads = 2; c->dn_kdim = c->dn_vdim = 32; c->dn_conv_dim = 64; c->dn_convk = 4;
    c->shared_inter = c->inter = 64; c->experts = 16; c->topk = 2;
    c->ngram_heads = 2; c->ngram_head_dim = 32;
    const size_t mib = (size_t)1 << 20, stage = 2 * mib, ws = 4 * mib;
    const size_t full = 2048 * c->hc_width * sizeof(float);
    const size_t held = fake_chain_dev_bytes, cap = fake_chain_dev_cap;
    const size_t free_before = fake_free_bytes;
    {
        Q38FlashChain step = {0};
        fake_free_bytes = (192 + 16 + 8) * mib;
        tk(q38fx_join_room(&step, mib, 16 * mib, 8 * mib) &&
           !q38fx_join_room(&step, mib, 16 * mib, 8 * mib + 1),
           "a short shared KV window leaves the graph margin while both allocations exist");
        fake_free_bytes = (320 + 400 + 32) * mib;
        tk(q38fx_join_room(&step, 320 * mib, 400 * mib, 32 * mib) &&
           !q38fx_join_room(&step, 320 * mib, 400 * mib, 32 * mib + 1) &&
           !q38fx_join_room(&step, mib, SIZE_MAX, 1),
           "a larger window sets the overlap margin and overflowing requests are rejected");
        fake_free_bytes = free_before;
    }
    for (int mode = -2; mode < 10; ++mode) {
        Q38FlashChain ch = {0};
        const int initial = mode < 0 || mode >= 8;
        const int compact = mode >= 3;
        const int share_norm = compact && !initial;
        const size_t total = ws + (share_norm ? full : 2 * full);
        CcExpert fixed = {0};
        if (compact) {
            if (mode == 7) ch.score_credit = stage / 2;
            else if (!initial) ch.fixed_table = &fixed;
            c->dn_vheads = 64;
            c->dn_kdim = c->dn_vdim = 128;
        }
        const size_t slots = q38fx_pad256(q38fx_dn_slot_bytes(c)) * (Q38_SPEC_SNAPS - 1);
        ch.q38_auto = ch.kvh = ch.n_attn = ch.ar_pinned = 1;
        ch.ar_n = 48; ch.rows = 2048;
        ch.dm_stage_size = stage;
        if (initial) { ch.ar_pinned = 0; ch.pool_n = Q38_KEYS; }
        else ch.dec_stage = ch.dm_stage = cc_buf(stage, CC_DEV);
        CcBuf *old = ch.dm_stage;
        if (initial) fake_chain_dev_cap = held + stage + total - (mode == -2 || mode == 9);
        if (mode == 1 || mode == 4) fake_chain_dev_cap = held + stage + total;
        if (mode == 2) ch.pd_stg = 1;
        if (mode == 6) fake_free_bytes = stage + total + 192 * mib - 1;
        int ok = q38fx_verify_pack(&ch, c, 2048, mode >= 5 ? 128 : 2048, ws, share_norm, initial ? stage : 0);
        fake_free_bytes = free_before;
        fake_chain_dev_cap = cap;
        if (mode == -2 || mode == 9) {
            tk(!ok && !ch.dm_stage && !ch.dec_stage && !ch.ws_arena && !ch.wide_stage &&
               !ch.joined_storage && !ch.verify_store && fake_chain_dev_bytes == held,
               "a failed initial pack leaves all allocations to the ordinary path");
            continue;
        }
        if (mode == 4 || mode == 6) {
            tk(!ok && !ch.verify_store && !ch.joined_storage && !ch.wide_stage &&
               ch.dm_stage == old && ch.dec_stage == old && fake_chain_dev_bytes == held + stage,
               "a refused compact allocation leaves the old transfer buffer alone");
            cc_free(ch.dm_stage);
            continue;
        }
        tk(ok && fake_chain_dev_bytes == held + stage + total,
           "decode views leave the total allocation unchanged");
        if ((mode <= 0 || compact) && ok && ch.wide_stage) {
            const uintptr_t base = (uintptr_t)cc_dev_addr(ch.wide_stage);
            const size_t used = cc_bytes(ch.wide_stage);
            int separate = base && (uintptr_t)cc_dev_addr(ch.dm_stage) == base &&
                (uintptr_t)cc_dev_addr(ch.ws_arena) == base + stage &&
                used > stage && used < stage + total && cc_bytes(ch.dm_stage) == stage;
            if (compact)
                tk(!ch.verify_store && slots > total && q38fx_in_ws(&ch, ch.hn) == share_norm,
                   "compact views never expose a partial snapshot store");
            else
                tk(ch.verify_store && used == stage + slots, "a full snapshot store retains its original layout");
#define CHECK_COMPACT(f, sz) separate &= (uintptr_t)cc_dev_addr(ch.verify_views.f) >= base + used;
            Q38_VERIFY_VIEWS(CHECK_COMPACT)
#undef CHECK_COMPACT
            tk(separate, "all live decode views begin beyond the last retained expert");
            if (initial && compact) {
                const uintptr_t prompt = (uintptr_t)cc_dev_addr(ch.hyper);
                tk((uintptr_t)cc_dev_addr(ch.hn) == prompt + full && cc_bytes(ch.hn) == full &&
                   cc_bytes(ch.hyper) == full, "both ordinary prompt buffers survive a decode-only pack");
                tk(q38fx_verify_begin(&ch, 4, 3) && !ch.verify_active && ch.dec_stage == ch.dm_stage,
                   "a multi-row verify cannot use a partial snapshot layout");
            }
            CcBuf *prefill = ch.hyper;
            ch.kv_shared = !initial;
            q38fx_decode_views(&ch, &m, 1);
            tk(!ch.verify_active, "low host traffic keeps the ordinary scratch layout");
            ch.retain_by_age = 1;
            q38fx_decode_views(&ch, &m, 2);
            m.snap_rows = 1;
            q38fx_decode_views(&ch, &m, 1);
            m.snap_rows = 0;
            ch.ar_scratch_active = 1;
            q38fx_decode_views(&ch, &m, 1);
            ch.ar_scratch_active = 0;
            tk(!ch.verify_active && ch.dec_stage == ch.dm_stage, "a prompt, snapshot or arena loan forbids reuse");
            q38fx_decode_views(&ch, &m, 1);
            tk(ch.verify_active && ch.hyper != prefill && ch.dec_stage == ch.wide_stage,
               "one decode row may reuse idle snapshot storage");
            memset(cc_ptr(ch.hyper), 0x9C, cc_bytes(ch.hyper));
            memset(cc_ptr(ch.dec_stage), 0xA7, cc_bytes(ch.dec_stage));
            tk(*(uint8_t *)cc_ptr(ch.hyper) == 0x9C, "even a full transfer leaves compact activations intact");
            q38fx_verify_end(&ch);
            tk(!ch.verify_active && ch.hyper == prefill && ch.dec_stage == ch.dm_stage,
               "the next prompt recovers both original views");
        } else {
            tk(mode && !compact && !ch.wide_stage && !ch.joined_storage && ch.dm_stage == old && ch.dec_stage == old,
               "low free space and an already bound stage keep their original buffers");
        }
        cc_free(ch.ws_arena); cc_free(ch.hyper); cc_free(ch.hn); cc_free(ch.dm_stage);
        q38fx_verify_drop(&ch);
        cc_free(ch.wide_stage); cc_free(ch.joined_storage);
        tk(fake_chain_dev_bytes == held, "the owner and its views are released once");
    }
}

static void test_stage_banks(void) {
    tk(q38fx_first_mirror(24576, 24576, 262144, 12) == 24832 &&
       q38fx_first_mirror(28672, 28672, 262144, 12) == 28928,
       "a short first group keeps the decode headroom without exceeding the mapped window");
    tk(!q38fx_first_mirror(30720, 30720, 262144, 12) &&
       !q38fx_first_mirror(24576, 24576, 131072, 12) &&
       !q38fx_first_mirror(24576, 24576, 262144, 0) &&
       !q38fx_first_mirror(24576, 24576, 262144, Q38_LAYERS + 1),
       "insufficient space and invalid layer counts keep the ordinary mirror");
    tk(!q38fx_first_mirror(49152, 24576, 262144, 12) &&
       !q38fx_first_mirror(32768, 32768, 262144, 12) &&
       !q38fx_first_mirror(16384, 16384, 262144, 12),
       "later groups, ordinary segments and short requests do not borrow the window");
    const size_t mib = (size_t)1 << 20;
    const size_t layer = 20 * mib, full = 128 * mib, bank = 70 * mib;
    tk(q38fx_stage_banks(8, 180*mib, bank, full, layer, 1) == 2,
       "a single row can retain two banks and still spill a full layer");
    tk(q38fx_stage_banks(8, 180*mib-256, bank, full, layer, 1) == 0,
       "a partial bank cannot eat into the single-row tail");
    tk(q38fx_stage_banks(8, 250*mib, bank, full, layer, 1) == 3 &&
       q38fx_stage_banks(8, 250*mib-256, bank, full, layer, 1) == 2 &&
       q38fx_stage_banks(2, 250*mib, bank, full, layer, 1) == 2 &&
       q38fx_stage_banks(8, 466*mib, bank, full, layer, 0) == 2,
       "a third bank requires a single row, all its bytes and a high enough limit");
    tk(q38fx_stage_banks(8, 320*mib, bank, full, layer, 1) == 4 &&
       q38fx_stage_banks(2, 320*mib, bank, full, layer, 1) == 2,
       "the single-row layout respects the configured bank limit");
    tk(q38fx_stage_banks(Q38FX_VB_FIT, 740*mib, bank, full, layer, 1) == 10 &&
       q38fx_stage_banks(Q38FX_VB_FIT, 740*mib-256, bank, full, layer, 1) == 9 &&
       q38fx_stage_banks(Q38FX_VB_FIT, 956*mib, bank, full, layer, 0) == 8 &&
       q38fx_stage_banks(8, 740*mib, bank, full, layer, 1) == 8,
       "ten banks require a full row in addition to the promotion and spill areas");
    for (int n = 2; n <= Q38FX_VB_MAX; ++n) {
        const size_t fit = n * bank + 2 * layer;
        tk(q38fx_stage_banks(Q38FX_VB_FIT, fit, bank, full, layer, 1) == n &&
           q38fx_stage_banks(Q38FX_VB_FIT, fit - 256, bank, full, layer, 1) == (n == 2 ? 0 : n - 1) &&
           q38fx_stage_banks(8, fit, bank, full, layer, 1) == (n >= 8 ? 8 : n >= 4 ? 4 : n),
           "retain only whole additional banks without shrinking either linear area");
    }
    tk(q38fx_stage_banks(Q38FX_VB_FIT, SIZE_MAX, 1, full, layer, 1) == Q38FX_VB_MAX &&
       q38fx_stage_banks(Q38FX_VB_FIT, 20 * bank, bank, full, layer, 0) == 8,
       "bound the automatic layout by the warp and keep multi-row verification unchanged");
    {
        Q38FlashChain step = {0};
        step.q38_auto = 1; step.ar_n = 3839; step.routes = 1001; step.pool_reads = 601;
        step.early_routes0 = 401; step.early_pool0 = 300;
        tk(q38fx_cache_pressure(&step, 480), "use this turn's host traffic and the original arena");
        step.pool_reads--;
        tk(!q38fx_cache_pressure(&step, 480), "at most half the routes require host transfers");
        step.pool_reads++; step.ar_n++;
        tk(!q38fx_cache_pressure(&step, 480), "an arena holding eight full steps keeps direct placement");
        step.ar_n--; step.early_layers = 1;
        tk(!q38fx_cache_pressure(&step, 480), "early transfers require a full host pool for associative retention");
        step.pool_n = Q38_KEYS;
        tk(q38fx_cache_pressure(&step, 480), "the full-pool predictor can reuse any retained expert");
        step.ar_n++;
        tk(!q38fx_cache_pressure(&step, 480), "a full pool alone does not imply pressure");
        step.ar_n--; step.pool_n = 0;
        step.early_layers = 0; step.mtp_on = 1;
        tk(!q38fx_cache_pressure(&step, 480), "drafting keeps direct placement");
        step.mtp_on = 0;
        setenv("COLI_CUDA_CHAIN_VERIFY_BANKS", "8", 1);
        tk(!q38fx_cache_pressure(&step, 480), "the explicit bank layout wins");
        unsetenv("COLI_CUDA_CHAIN_VERIFY_BANKS");
        step.routes = 1;
        tk(!q38fx_cache_pressure(&step, 480), "a reset cannot wrap the route counters");
        {
            Q38FlashChain split = {0};
            split.q38_auto = split.kv_shared = 1;
            split.ar_n = split.init_ar_n = Q38_KEYS / 8;
            split.ar_bytes = 900; split.ar_pinned = 300;
            split.pool_n = Q38_KEYS - split.ar_n / 4;
            split.dm_stage_cap = 512; split.pool_stride = 1024;
            split.dm_stage_size = 192 * split.pool_stride;
            split.prefetch_gbs = 25.; split.routes = 800; split.pool_reads = 300;
            tk(!q38fx_cache_pressure(&split, 480), "half of the rotatable fraction still fits");
            split.pool_reads++;
            tk(q38fx_cache_pressure(&split, 480), "account for non-replaceable slots in a single demand bank");
            split.ar_pinned++;
            tk(!q38fx_cache_pressure(&split, 480), "a device-only region above the normal floor keeps its policy");
            split.ar_pinned--; split.dm_stage_size = 256 * split.pool_stride;
            tk(!q38fx_cache_pressure(&split, 480), "two passes can cover this layer without retaining its bank");
            split.dm_stage_size--; split.prefetch_gbs = 12.;
            tk(!q38fx_cache_pressure(&split, 480), "a slow link keeps its original retention boundary");
            split.prefetch_gbs = 25.;
            tk(!q38fx_cache_pressure(&split, 384), "eight complete steps keep the ordinary promotion path");
        }
        step.ar_n = 6000; step.fixed_n = 48;
        step.routes = step.early_routes0 + 600; step.pool_reads = step.early_pool0 + 150;
        step.pool_n = Q38_KEYS - (step.ar_n - 479) - step.fixed_n;
        step.kv_shared = 1; step.ar_pinned = 1;
        tk(q38fx_cache_pressure(&step, 480), "a split pool with fewer than one replaceable step uses the cache");
        step.fixed_n++;
        tk(!q38fx_cache_pressure(&step, 480), "weights outside the arena do not pin any of its slots");
        step.fixed_n--; step.pool_reads--;
        tk(!q38fx_cache_pressure(&step, 480), "few host reads keep direct placement on a tight split");
        step.pool_n -= 399;
        step.pool_reads = step.early_pool0 + 50;
        tk(!q38fx_cache_pressure(&step, 480), "two steps fit exactly in the replaceable slots");
        step.pool_reads++;
        tk(q38fx_cache_pressure(&step, 480), "two steps exceed a small split cache even below 25 percent misses");
        step.pool_n += 399;
        step.pool_reads = step.early_pool0 + 149;
        step.pool_reads++; step.kv_shared = 0;
        tk(!q38fx_cache_pressure(&step, 480), "a private KV mirror keeps its original retention policy");
        step.kv_shared = 1; step.pool_n -= 480;
        tk(!q38fx_cache_pressure(&step, 480) && !q38fx_cache_pressure(&step, 0),
           "inconsistent ownership and empty steps cannot admit extra cache entries");
    }
    tk(q38fx_stage_banks(8, 320*mib, bank, full, layer, 0) == 0 &&
       q38fx_stage_banks(8, 396*mib, bank, full, layer, 0) == 2,
       "a multi-row or draft layout keeps its original reserve");
    tk(!q38fx_stage_banks(8, layer-256, bank, full, layer, 1) &&
       !q38fx_stage_banks(8, 2*layer, bank, full, layer, 1) &&
       !q38fx_stage_banks(8, 512*mib, SIZE_MAX, full, layer, 1) &&
       !q38fx_stage_banks(8, 512*mib, 0, full, layer, 1),
       "tiny stages and invalid bank strides fall back without arithmetic wrap");
}

static void test_l8_4_verify_cache_books(void) {
    printf(" L8.4: 4-bank verify cache ret_ingest parity, partial-frame invalidation & Region B survival\n");
    enum { TL = 4, TE = 16, TH = 64, TI = 64, TK = 2 };
    Model m; Q38FlashChain ch; int gtg[TL], gtd[TL];
    memset(&m, 0, sizeof m); memset(&ch, 0, sizeof ch);
    m.c.layers = TL; m.c.experts = TE; m.c.hidden = TH; m.c.inter = TI; m.c.topk = TK;
    for (int i = 0; i < TL; i++) gtg[i] = gtd[i] = GQ_Q8_0;
    G.on = 1; G.nl = TL; G.wfmt = QT_GGUF; G_gtg = gtg; G_gtd = gtd;
    int64_t gb = 0, db = 0;
    (void)q38fx_pool_types(&m, 0, &gb, &db);
    const size_t lstride = 2 * Q38FX_PAD(gb) + Q38FX_PAD(db);
    const size_t NK = (size_t)TL * TE;
    const size_t ret_total = 16 * lstride;
    const size_t ret_tail = 4 * lstride;
    const size_t reg_b = (size_t)TL * 4 * lstride;
    const size_t stg_sz = CC_MOE_STAGE_MAP + ret_total + reg_b + 512;

    ch.dec_stage = cc_buf(stg_sz, CC_DEV);
    ch.ret_layer_cap = TL + 8;
    ch.ret_layer = cc_buf((size_t)ch.ret_layer_cap * sizeof(CcStageLayer), CC_DOWN);
    ch.ret_end = cc_buf(2 * sizeof(CcStageEnd), CC_DOWN);
    ch.ret_voff = cc_buf((size_t)ch.ret_layer_cap * 64u * sizeof(uint32_t), CC_DOWN);
    ch.surv_epoch = (uint64_t *)calloc(NK, sizeof(uint64_t));
    ch.surv_off = (size_t *)calloc(NK, sizeof(size_t));
    ch.ret_frame_active = 1;
    ch.ret_total_bytes = ret_total;
    ch.ret_tail_bytes = ret_tail;
    ch.ret_vnbanks = 4;
    ch.ret_vpar = 0;
    ch.ret_binding = 7;
    ch.ret_epoch = 100;
    ch.promo_rate = 128;

    CcStageEnd *ends = (CcStageEnd *)cc_ptr(ch.ret_end);
    CcStageLayer *lg = (CcStageLayer *)cc_ptr(ch.ret_layer);
    uint32_t *voff = (uint32_t *)cc_ptr(ch.ret_voff);
    memset(ends, 0, 2 * sizeof(CcStageEnd));
    memset(lg, 0, (size_t)ch.ret_layer_cap * sizeof(CcStageLayer));
    memset(voff, 0, (size_t)ch.ret_layer_cap * 64u * sizeof(uint32_t));

    /* Case 1: Full L=4 frame with Region B hit/fill (off >= ret_total) AND Region A survivor (off < cut) AND Region A overwritten tail (off >= cut, old serial) */
    ends[0] = (CcStageEnd){.epoch = 100, .used = 0, .binding = 7, .serial = 5, .spilled = 1, .reserved = 4}; /* reserved == L == 4 */
    lg[0] = (CcStageLayer){.epoch = 100, .base = 0, .binding = 7, .serial = 1, .n = 2, .in_tail = 0, .eid = {0 * TE + 3, 0 * TE + 5}};
    voff[0 * 64 + 0] = (uint32_t)((ret_total + 3 * lstride) >> 8); /* Region B bank 3 -> MUST survive */
    voff[0 * 64 + 1] = (uint32_t)((ret_total - 2 * lstride) >> 8); /* Region A tail, serial 1 != 5 -> MUST NOT survive */
    lg[1] = (CcStageLayer){.epoch = 100, .base = 0, .binding = 7, .serial = 2, .n = 1, .in_tail = 0, .eid = {1 * TE + 2}};
    voff[1 * 64 + 0] = (uint32_t)((2 * lstride) >> 8); /* Region A prefix (< cut = 12*lstride) -> MUST survive */
    lg[2] = (CcStageLayer){.epoch = 100, .base = 0, .binding = 7, .serial = 3, .n = 0, .in_tail = 0};
    lg[3] = (CcStageLayer){.epoch = 100, .base = 0, .binding = 7, .serial = 5, .n = 1, .in_tail = 1, .eid = {3 * TE + 9}};
    voff[3 * 64 + 0] = (uint32_t)((ret_total - lstride) >> 8); /* Region A tail, serial 5 == last -> MUST survive */

    q38fx_ret_ingest(&ch, &m);
    tk(ch.ret_vpar == 1 && ch.ret_binding == 7, "full L-layer frame flips ret_vpar (0->1) and preserves ret_binding");
    tk(ch.surv_epoch[0 * TE + 3] == 100 && ch.surv_off[0 * TE + 3] == CC_MOE_STAGE_MAP + ret_total + 3 * lstride,
       "Region B bank slot (off >= ret_total) survives for D2D promotion at exact byte offset");
    tk(ch.surv_epoch[0 * TE + 5] == 0, "negative: stale Region A tail slot (serial != last) does NOT survive");
    tk(ch.surv_epoch[1 * TE + 2] == 100 && ch.surv_off[1 * TE + 2] == CC_MOE_STAGE_MAP + 2 * lstride,
       "Region A prefix slot (< cut) survives");
    tk(ch.surv_epoch[3 * TE + 9] == 100, "last-serial Region A tail slot survives");

    /* Case 2: PROMOTE=0 (promo_rate==0) STILL flips ret_vpar on full frame so Gate 2b exercises 4-bank cache */
    ch.promo_rate = 0;
    ch.ret_epoch = 101;
    ends[0] = (CcStageEnd){101, 0, 7, 1, 0, 4};
    q38fx_ret_ingest(&ch, &m);
    tk(ch.ret_vpar == 0 && ch.ret_binding == 7, "promo_rate==0 still flips ret_vpar (1->0) on full frame");

    /* Case 3: Partial frame (reserved=2 < L=4) MUST invalidate ret_binding (7->8) while STILL ingesting survivors from frame_binding=7! */
    ch.promo_rate = 128;
    ch.ret_epoch = 102;
    memset(ends, 0, 2 * sizeof(CcStageEnd));
    ends[1] = (CcStageEnd){.epoch = 102, .used = 0, .binding = 7, .serial = 2, .spilled = 0, .reserved = 2};
    lg[0] = (CcStageLayer){.epoch = 102, .base = 0, .binding = 7, .serial = 1, .n = 1, .in_tail = 0, .eid = {0 * TE + 11}};
    voff[0 * 64 + 0] = (uint32_t)((ret_total + lstride) >> 8);
    lg[1] = (CcStageLayer){.epoch = 102, .base = 0, .binding = 7, .serial = 2, .n = 0, .in_tail = 0};
    q38fx_ret_ingest(&ch, &m);
    tk(ch.ret_binding == 8 && ch.ret_vpar == 0, "partial frame (reserved=2 < L=4) increments ret_binding (7->8) and does NOT flip ret_vpar");
    tk(ch.surv_epoch[0 * TE + 11] == 102, "partial frame still ingests valid survivors using pre-increment fbind=7");

    /* Case 4: Wrong binding in ends must invalidate and reject all logs */
    ch.ret_epoch = 103;
    ends[0] = (CcStageEnd){103, 0, 7 /* stale */, 1, 0, 4};
    ends[1] = (CcStageEnd){0, 0, 0, 0, 0, 0};
    q38fx_ret_ingest(&ch, &m);
    tk(ch.ret_binding == 9, "missing/mismatched ends binding invalidates ret_binding (8->9)");

    ch.ret_frame_active = 0; /* The previous forward already released the backend. */
    q38fx_ret_unbind(&ch, 1);
    tk(ch.ret_binding == 10 && !ch.ret_vnbanks,
       "a frame reusing bank space for linear copies invalidates the previous layout");
    free(ch.vb_occ);
    free(ch.surv_epoch); free(ch.surv_off);
    cc_free(ch.dec_stage); cc_free(ch.ret_layer); cc_free(ch.ret_end); cc_free(ch.ret_voff);
}

static void test_l8_1_snap_up_and_prefix_error(void) {
    printf(" L8.1: SNAP_UP device-to-device restore, allow_dev_up=0 guard & error propagation\n");
    Model m; Q38FlashChain ch;
    memset(&m, 0, sizeof m); memset(&ch, 0, sizeof ch);
    m.c.layers = 2; m.c.dn_vheads = 1; m.c.dn_kdim = 4; m.c.dn_vdim = 4; m.c.dn_conv_dim = 4; m.c.dn_convk = 2;
    m.c.hc_width = 1; m.c.ple_convk = 2; m.c.ple_layer = 0; m.c.ngram_size = 2;
    uint8_t is_a[2] = {0, 1}; m.c.is_attn = is_a;
    float dn_h0[16] = {0}, cv_h0[4] = {0}, pl_h[2] = {0};
    float *dn_ha[2] = {dn_h0, NULL}, *cv_ha[2] = {cv_h0, NULL};
    m.DN_rec = dn_ha; m.DN_conv = cv_ha; m.PLE_conv_state = pl_h;
    int64_t ph[16] = {0}; m.ple_history = ph; m.ple_history_len = 0;
    uint8_t ddf[2] = {0, 0}, dhs[2] = {0, 0}; m.dn_dev_fresh = ddf; m.dn_host_stale = dhs;
    int kvv[3] = {0}, pkv[3] = {0};

    const size_t rec_f = 16, conv_f = 4, ple_f = 2;
    CcBuf *b_rec0 = cc_buf(rec_f * 4, CC_DEV), *b_rng0 = cc_buf(conv_f * 4, CC_DEV), *b_ple = cc_buf(ple_f * 4, CC_DEV);
    CcBuf *b_ps = cc_buf((rec_f + conv_f + ple_f) * 4, CC_DOWN);
    float *psf = (float *)cc_ptr(b_ps);
    for (size_t i = 0; i < rec_f + conv_f + ple_f; i++) psf[i] = 100.f + (float)i;
    memset(cc_ptr(b_rec0), 0xEE, rec_f * 4);
    memset(cc_ptr(b_rng0), 0xEE, conv_f * 4);
    memset(cc_ptr(b_ple), 0xEE, ple_f * 4);

    CcBuf *ra[2] = {b_rec0, NULL}, *ga[2] = {b_rng0, NULL};
    ch.ok = 1; ch.ps_valid = 1; ch.ps = b_ps;
    ch.rec = ra; ch.ring = ga; ch.ple_ring = b_ple; ch.ple_slot[0] = 0;
    ch.kv_valid = kvv; ch.pk_valid = pkv; ch.dn_where = Q38FX_HOST;
    m.flash_chain = &ch; g_cuda_chain = 1;

    setenv("COLI_CUDA_Q38_KEEP_ZERO", "1", 1);
    dn_h0[8] = 3.f;
    reset_recurrent(&m);
    tk(!dn_h0[8] && m.zero_rec == dn_ha, "a completed host reset can be remembered");
    ch.dn_where = Q38FX_DEV;
    cv_h0[0] = 5.f; pl_h[1] = 8.f;
    reset_recurrent(&m);
    tk(ch.dn_where == Q38FX_HOST && ch.host_zero && m.zero_rec == dn_ha && !cv_h0[0] && !pl_h[1],
       "reusing a clean CPU matrix still invalidates device state and clears both rings");
    float other[16] = {9.f}, *replace[2] = {other, NULL};
    m.DN_rec = replace;
    reset_recurrent(&m);
    tk(!other[0] && m.zero_rec == replace, "a different CPU state gets its own clear");
    m.DN_rec = dn_ha;
    ch.dn_where = Q38FX_DEV;
    tk(q38fx_sync_one(&m, &ch) && !m.zero_rec && dn_h0[0] != 0.f,
       "copying device state to the CPU invalidates the remembered clear");
    reset_recurrent(&m);
    tk(!dn_h0[0] && !dn_h0[15], "clears every copied state element before a new request");
    q38fx_cpu_step(&m, 0);
    tk(!m.zero_rec, "CPU fallback invalidates the clean matrix");
    setenv("COLI_CUDA_Q38_KEEP_ZERO", "0", 1);
    dn_h0[2] = 3.f;
    reset_recurrent(&m);
    tk(!dn_h0[2] && !m.zero_rec, "an explicit opt-out restores unconditional clearing");
    unsetenv("COLI_CUDA_Q38_KEEP_ZERO");
    ch.ps_valid = 1;

    /* Set up g_q38_prefix with dev=1 pointing to m */
    q38_prefix_cache_invalidate();
    g_q38_prefix.valid = 1; g_q38_prefix.dev = 1; g_q38_prefix.owner = &m; g_q38_prefix.len = 42;
    g_q38_prefix.layers = 2; g_q38_prefix.rec_cells = rec_f; g_q38_prefix.conv_cells = conv_f; g_q38_prefix.ple_cells = ple_f;
    g_q38_prefix.ple_history_len = 1; g_q38_prefix.ple_history[0] = 77;

    setenv("COLI_CUDA_CHAIN_SNAP_UP", "1", 1);
    tk(q38_prefix_copy_state(&m, 0, 1) == 1, "allow_dev_up=1 restores directly via q38fx_snap_up");
    tk(ch.dn_where == Q38FX_DEV && ch.ps_valid == 1 && g_q38_prefix.dev == 1,
       "SNAP_UP keeps ch->ps_valid=1 and g_q38_prefix.dev=1 reusable across turns");
    tk(memcmp(cc_ptr(b_rec0), psf, rec_f * 4) == 0 &&
       memcmp(cc_ptr(b_rng0), psf + rec_f, conv_f * 4) == 0 &&
       memcmp(cc_ptr(b_ple), psf + rec_f + conv_f, ple_f * 4) == 0,
       "device rec, ring, and ple_ring match pinned ps bytes exactly");
    tk(m.ple_history[0] == 77 && m.ple_history_len == 1, "SNAP_UP restores ple_history metadata");
    tk(dn_h0[0] == 0.f, "SNAP_UP does NOT copy into pageable host DN_rec");

    /* Negative: COLI_CUDA_CHAIN_SNAP_UP=0 disables SNAP_UP dynamically */
    setenv("COLI_CUDA_CHAIN_SNAP_UP", "0", 1);
    tk(q38fx_snap_up(&m) == 0, "COLI_CUDA_CHAIN_SNAP_UP=0 disables q38fx_snap_up dynamically");

    /* Negative: allow_dev_up=0 (prefix store save path) must NOT take SNAP_UP; it settles host buffers instead */
    setenv("COLI_CUDA_CHAIN_SNAP_UP", "1", 1);
    g_q38_prefix.dn_rec = (float **)calloc(2, sizeof(float *));
    g_q38_prefix.dn_conv = (float **)calloc(2, sizeof(float *));
    g_q38_prefix.dn_rec[0] = (float *)calloc(rec_f, sizeof(float));
    g_q38_prefix.dn_conv[0] = (float *)calloc(conv_f, sizeof(float));
    g_q38_prefix.ple_conv = (float *)calloc(ple_f, sizeof(float));
    g_q38_prefix.dn_rec[0][0] = 55.f;
    m.zero_rec = m.DN_rec;
    /* Make q38fx_snap_take settle from ch.ps -> host prefix arrays -> host model arrays */
    tk(q38_prefix_copy_state(&m, 0, 0) == 1 && dn_h0[0] == 100.f,
       "allow_dev_up=0 settles pinned ps into host DN_rec instead of taking SNAP_UP");
    tk(g_q38_prefix.dev == 0 && ch.ps_valid == 0, "allow_dev_up=0 clears dev=0 and ps_valid=0 after host settle");
    tk(!m.zero_rec, "restoring a host prefix must invalidate the remembered clear");

    /* Negative: failed settle (dev=1 but ps_valid=0) propagates 0 and invalidates prefix cache without mutating kv_len */
    int pids[2] = {10, 20};
    g_q38_prefix.valid = 1; g_q38_prefix.dev = 1; g_q38_prefix.owner = &m; g_q38_prefix.len = 2;
    g_q38_prefix.ids = pids;
    g_q38_prefix.logits = (float *)calloc(4, sizeof(float));
    m.c.vocab = 4; m.kv_len = 13; m.kvp.fed = pids; m.kvp.len = 2; m.kvp.cap = 2;
    tk(q38_prefix_restore(&m, pids, 2) == 0 && g_q38_prefix.valid == 0 && m.kv_len == 13 && m.kvp.len == 2,
       "negative: failed snap settle returns 0, invalidates prefix cache, and leaves m->kv_len/kvp.len untouched");
    g_q38_prefix.ids = NULL; m.kvp.fed = NULL;
    free(g_q38_prefix.logits); g_q38_prefix.logits = NULL;

    /* Cleanup */
    q38_prefix_cache_invalidate();
    free(g_q38_prefix.dn_rec[0]); free(g_q38_prefix.dn_conv[0]);
    free(g_q38_prefix.dn_rec); free(g_q38_prefix.dn_conv); free(g_q38_prefix.ple_conv);
    memset(&g_q38_prefix, 0, sizeof g_q38_prefix);
    unsetenv("COLI_CUDA_CHAIN_SNAP_UP");
    cc_free(b_rec0); cc_free(b_rng0); cc_free(b_ple); cc_free(b_ps);
}

static int portable_capability(int device) {
    switch (device) {
        case 3: return 89;
        case 4: return 80;
        case 5: return 120;
        case 6: return 75;
        default: return 0;
    }
}

static int prompt_calls, prompt_z_calls, prompt_status, prompt_z_ok;
static int try_dn_prompt(const CcDnPrompt *p) {
    ++prompt_calls;
    return p->gate ? prompt_status : 1;
}
static int project_dn_z(ColiCudaTensor *gate, CcBuf *input, size_t xo, CcBuf *out, size_t yo, int rows) {
    ++prompt_z_calls;
    return gate && input && out && !xo && !yo && rows == 2048 && prompt_z_ok;
}
static void test_dn_prompt_fallback(void) {
    ColiCudaChainOps ops = {0};
    ops.dn_prompt = try_dn_prompt;
    ops.matmul = project_dn_z;
    CcBuf input = {0}, out = {0};
    CcDnRec rec = {0};
    rec.S = 2048;
    ColiCudaTensor gate = {0};
    CcDnPrompt p = {0};
    p.rec = &rec; p.input = &input; p.z = &out; p.gate = &gate;
    prompt_z_ok = 1;
    prompt_status = 1;
    tk(q38fx_dn_prompt(&ops, &p) == 1 && prompt_calls == 1 && !prompt_z_calls,
       "an accepted overlap leaves Z to the side stream");
    prompt_status = 0;
    tk(q38fx_dn_prompt(&ops, &p) == 0 && prompt_calls == 2 && !prompt_z_calls,
       "never retry after the backend reports an execution failure");
    prompt_status = -1;
    tk(q38fx_dn_prompt(&ops, &p) == 1 && prompt_calls == 4 && prompt_z_calls == 1 && !p.gate,
       "a declined overlap projects Z once and keeps the fused convolution");
    p.gate = &gate;
    prompt_z_ok = 0;
    tk(q38fx_dn_prompt(&ops, &p) == 0 && prompt_calls == 5 && prompt_z_calls == 2,
       "a failed serial Z cannot advance recurrent state");
}

static int stage_legacy(CcBuf *buf, size_t span, int count) {
    return !buf && span == 256 && count == 5 ? 1 : 0;
}
static int stage_prompt(CcBuf *buf, size_t span, int count, int ctas) {
    return stage_legacy(buf, span, count) ? ctas : 0;
}
static int hint_fence(int slot) { return slot == 3; }
static void test_vocab_stage(void) {
    Model m = {0};
    Q38FlashChain ch = {0};
    const char *opt = "COLI_CUDA_Q38_VOCAB_STAGE";
    float w[] = {2, -1, 0, 3, -1, -2}, x[] = {1, 1, 3, 5};
    float d[] = {-99, -99, -99}, h[] = {-88, -88, -88, -77, -77, -77};
    const float ref[] = {1, 15, -13};
    CcBuf mixed = {CC_DEV, 0, sizeof x, x}, dev = {CC_DEV, 0, sizeof d, d}, host = {CC_DOWN, 0, sizeof h, h};
    ColiCudaTensor t = {0, 2, 3, 0, 0, w, NULL};
    ch.mixed = &mixed; ch.outd = &host; ch.outdev = &dev;
    m.c.vocab = 3; m.lm_head.cc = &t;
    int copies = fake_chain_down_copies, stores = fake_chain_host_stores;
    setenv(opt, "1", 1);
    uint64_t staged = q38fx_s1_ptr_hash(&ch, &m, 1, 0, 0, 0);
    tk(q38fx_vocab(&ch, &m, 2, 0, 1, 0) && !memcmp(d, ref, sizeof ref) && !memcmp(h, ref, sizeof ref) &&
       h[3] == -77 && fake_chain_down_copies == copies + 1 && fake_chain_host_stores == stores,
       "one contiguous logit copy preserves the selected row and its bounds");
    h[0] = -88;
    tk(q38fx_vocab(&ch, &m, 2, 0, 1, 1) && h[0] == -88 && fake_chain_down_copies == copies + 1,
       "greedy output remains on the device");
    setenv(opt, "0", 1);
    tk(staged != q38fx_s1_ptr_hash(&ch, &m, 1, 0, 0, 0) &&
       q38fx_vocab(&ch, &m, 2, 0, 1, 0) && !memcmp(h, ref, sizeof ref) && fake_chain_host_stores == stores + 1,
       "direct mapped logits use a separate graph key");
    setenv(opt, "1", 1);
    d[0] = -99;
    tk(q38fx_vocab(&ch, &m, 2, 1, 1, 0) && !memcmp(h + 3, ref, sizeof ref) && d[0] == -99,
       "a later chunk respects the destination offset");
    dev.bytes -= sizeof(float);
    tk(!q38fx_vocab_stage(&ch, 3) && q38fx_vocab(&ch, &m, 0, 0, 2, 0) && h[1] == 3 && !memcmp(h + 3, ref, sizeof ref),
       "a short device buffer leaves multi-row host logits intact");
    ch.outdev = NULL;
    tk(q38fx_vocab(&ch, &m, 2, 0, 1, 0) && !memcmp(h, ref, sizeof ref) && fake_chain_down_copies == copies + 1,
       "no allocation is needed when the greedy buffer is absent");
    unsetenv(opt);
}
static void test_router_prefetch(void) {
    Q38FlashChain ch = {0};
    CcBuf info = {0};
    int order[Q38_LAYERS] = {0}, counts[Q38_LAYERS] = {0};
    ColiCudaChainOps saved = fake_chain_table;
    fake_chain_table.size = sizeof fake_chain_table;
    fake_chain_table.win_mark = fake_chain_table.win_wait = hint_fence;
    ch.rows_stg_now = 2;
    ch.placement.info = &info;
    ch.placement.active = 1;
    ch.dm_rg_nlayers = Q38_LAYERS;
    ch.dm_rg_ord = order; ch.dm_rg_frn = counts;
    for (int i = 0; i < Q38_LAYERS; i++) { order[i] = i; counts[i] = 4; }
    info.bytes = CC_ROWS_HEADER + 317 * 10 * sizeof(int);
    ch.prefetch_gbs = 26.;
    unsetenv("COLI_CUDA_Q38_ROUTER_PREFETCH");
    tk(!q38fx_hint_ready(&ch, 4, 317), "manual setup keeps normal fetch ordering");
    ch.q38_auto = 1;
    tk(q38fx_hint_ready(&ch, 1, 317) && q38fx_hint_ready(&ch, Q38_LAYERS - 2, 32),
       "a complete prompt stage on a fast link can reuse the placement tail");
    tk(!q38fx_hint_ready(&ch, 0, 317) && !q38fx_hint_ready(&ch, Q38_LAYERS - 1, 317) &&
       !q38fx_hint_ready(&ch, 4, 31) && !q38fx_hint_ready(&ch, 4, 318),
       "first, final, short and undersized stages keep the original transfer lists");
    {
        Q38FlashChain split = ch;
        split.placement.active = 0;
        split.placement.predicted_layer = 4;
        split.placement.info = NULL;
        const size_t bytes = fake_chain_dev_bytes;
        q38fx_place_begin(&split, NULL, 317, 1);
        tk(!split.placement.active && !split.placement.work && !split.placement.prior &&
           split.placement.predicted_layer == -1 && q38fx_hint_ready(&split, 4, 317) &&
           q38fx_place_layer(&split, NULL, 4, 317, Q38_ROWS_AHEAD) &&
           q38fx_place_finish(&split, NULL, 1) && !split.placement.n,
           "split hints reset predictions without granting placement or rollback rights");
        q38fx_place_begin(&split, NULL, 31, 1);
        tk(!q38fx_hint_ready(&split, 4, 317), "a previous mirror alone cannot re-enable prediction");
        cc_free(split.placement.info);
        tk(fake_chain_dev_bytes == bytes, "split hints leave no device allocation");
    }
    setenv("COLI_CUDA_Q38_ROUTER_PREFETCH", "0", 1);
    tk(!q38fx_hint_ready(&ch, 4, 317), "router prefetch opt-out");
    unsetenv("COLI_CUDA_Q38_ROUTER_PREFETCH");
    ch.prefetch_gbs = 18.99;
    tk(!q38fx_hint_ready(&ch, 4, 317), "slow links keep the original transfer lists");
    ch.prefetch_gbs = 26.;
    ch.rows_stg_now = 1;
    tk(!q38fx_hint_ready(&ch, 4, 317), "no estimates without the two prefetch banks");
    ch.rows_stg_now = 2;
    unsetenv("COLI_CUDA_Q38_WARM_FETCH");
    tk(!q38fx_warm_fetch(&ch, 0, 512), "a first turn keeps normal placement");
    ch.slru.had_prior_turn = 1;
    tk(q38fx_warm_fetch(&ch, 0, 32) && q38fx_warm_fetch(&ch, 0, 2048) &&
       !q38fx_warm_fetch(&ch, 0, 31) && !q38fx_warm_fetch(&ch, 0, 2049),
       "fetch without admission is limited to one eligible chunk");
    tk(!q38fx_warm_fetch(&ch, 1, 512), "a reused prefix retains the conversation policy");
    ch.placement.fresh_turn = 1;
    tk(!q38fx_warm_fetch(&ch, 0, 512), "normal replacement remains available under pressure");
    ch.placement.fresh_turn = 0;
    ch.prefetch_gbs = 12.;
    tk(!q38fx_warm_fetch(&ch, 0, 512), "warm fetch stays off on slower links");
    ch.prefetch_gbs = 26.;
    setenv("COLI_CUDA_Q38_WARM_FETCH", "0", 1);
    tk(!q38fx_warm_fetch(&ch, 0, 512), "warm fetch opt-out");
    unsetenv("COLI_CUDA_Q38_WARM_FETCH");
    setenv("COLI_CUDA_Q38_ROUTER_PREFETCH", "0", 1);
    tk(!q38fx_warm_fetch(&ch, 0, 512), "router opt-out also disables warm fetch");
    unsetenv("COLI_CUDA_Q38_ROUTER_PREFETCH");
    fake_chain_table.win_wait = NULL;
    tk(!q38fx_hint_ready(&ch, 4, 317) && !q38fx_warm_fetch(&ch, 0, 317),
       "the CPU must be able to wait for the estimates");
    fake_chain_table = saved;
}
static void test_prompt_stage(void) {
    Q38FlashChain ch = {0};
    ch.prefetch_gbs = 26.;
    CcBuf scratch = {0};
    scratch.bytes = (size_t)2560 * 12288 * 2;
    ch.dm_stage_rg = &scratch;
    ch.rows_stg_now = 2;
    unsetenv("COLI_CUDA_Q38_DENSE_CACHE");
    unsetenv("COLI_CUDA_Q38_STAGE_DENSE");
    tk(!q38fx_stage_dense(&ch, 2048), "manual setup leaves the prompt stage alone");
    tk(!q38fx_prompt_ctas(&ch, 1), "manual setup keeps normal staging");
    ch.q38_auto = 1;
    ch.dm_rg_bank_bytes = (size_t)224 << 20;
    tk(!q38fx_stage_dense(&ch, 128) && !q38fx_stage_dense(&ch, 513) && q38fx_stage_dense(&ch, 2047) &&
       q38fx_stage_dense(&ch, 2048) && !q38fx_stage_dense(&ch, 2049),
       "partial chunks need compute beyond the bank transfer");
    ch.dm_rg_bank_bytes = (size_t)q38fx_ahead_us(800) * 26000 - 524288;
    tk(!q38fx_stage_dense(&ch, 800) && q38fx_stage_dense(&ch, 801), "allow for half a MiB of rounding");
    ch.prefetch_gbs = 22.;
    tk(!q38fx_stage_dense(&ch, 801), "a slower transfer hides the arithmetic at the same row count");
    ch.prefetch_gbs = 26.;
    setenv("COLI_CUDA_Q38_STAGE_DENSE", "1", 1);
    tk(!q38fx_stage_dense(&ch, 128) && q38fx_stage_dense(&ch, 129), "override still requires the 256-row tile");
    unsetenv("COLI_CUDA_Q38_STAGE_DENSE");
    --scratch.bytes;
    tk(!q38fx_stage_dense(&ch, 2048), "the largest projection must fit beyond the two banks");
    ++scratch.bytes;
    ch.rows_stg_now = 1;
    tk(!q38fx_stage_dense(&ch, 2048), "ordinary staging may still own the slice");
    ch.rows_stg_now = 2;
    ch.dm_stage_rg = NULL;
    tk(!q38fx_stage_dense(&ch, 2048), "no dense pass with a missing slice");
    ch.dm_stage_rg = &scratch;
    setenv("COLI_CUDA_Q38_DENSE_CACHE", "0", 1);
    tk(!q38fx_stage_dense(&ch, 2048), "honor the dense cache opt-out");
    unsetenv("COLI_CUDA_Q38_DENSE_CACHE");
    setenv("COLI_CUDA_Q38_STAGE_DENSE", "0", 1);
    tk(!q38fx_stage_dense(&ch, 2048), "separate single-chunk opt-out");
    unsetenv("COLI_CUDA_Q38_STAGE_DENSE");
    tk(!q38fx_prompt_ctas(&ch, 0), "grouped and ordinary staging keep their schedule");
    tk(q38fx_prompt_ctas(&ch, 1) == 12, "one chunk with early copies on a fast link");
    ch.prefetch_gbs = 52.;
    tk(q38fx_prompt_ctas(&ch, 1) == 24, "faster interconnect can sustain more copy blocks");
    ch.prefetch_gbs = 1.e300;
    tk(q38fx_prompt_ctas(&ch, 1) == 32, "cap the grid before converting to an integer");
    const double rates[] = {0., 12.35, 18.99, INFINITY, NAN};
    for (size_t j = 0; j < sizeof rates / sizeof *rates; ++j) {
        ch.prefetch_gbs = rates[j];
        tk(!q38fx_stage_dense(&ch, 2048), "slow or unknown link keeps the original dense pass");
        tk(!q38fx_prompt_ctas(&ch, 1), "slow or unknown link keeps the original copy grid");
    }
    fake_chain_table.moe_stage = stage_legacy;
    fake_chain_table.moe_stage_prompt = stage_prompt;
    fake_chain_table.size = offsetof(ColiCudaChainOps, moe_stage_prompt);
    tk(cc_moe_stage_prompt(NULL, 256, 5, 12) == 1, "an older backend gets the ordinary binding");
    fake_chain_table.size = sizeof fake_chain_table;
    tk(cc_moe_stage_prompt(NULL, 256, 5, 12) == 12 && cc_moe_stage_prompt(NULL, 256, 5, 0) == 1,
       "pass a hint only on a tuned prompt binding");
    fake_chain_table.moe_stage_prompt = NULL;
    tk(cc_moe_stage_prompt(NULL, 256, 5, 12) == 1, "backend without the optional callback");
    fake_chain_table.moe_stage = NULL;
}

static int score_capability, score_calls, score_first, score_sizes[8];
static int score_device(void) { return score_capability; }
static int score_batch(CcBuf *src, CcBuf *w, CcBuf *pk, CcBuf *cs, CcBuf *sc, CcBuf *sel, const CcQsa *p) {
    const int first = score_first;
    if (!sel || p->pos_base != 123 + first || p->q_off != 4 + first * p->q_row ||
        p->sel_out != first * p->sel_row || score_calls >= 8 || p->S < 1 ||
        sel->bytes < (size_t)(first + p->S) * p->sel_row * 4) return 0;
    score_sizes[score_calls++] = p->S;
    score_first += p->S;
    for (int i = 0; i < p->S; ++i) sel->d[p->sel_out + (size_t)i * p->sel_row] = (float)(p->pos_base + i);
    return 1;
}
static void test_score_scratch(void) {
    const ColiCudaChainOps saved = fake_chain_table;
    const int gg = g_q38_gguf, mux = g_q38_mux_slots;
    g_q38_gguf = 1; g_q38_mux_slots = 1;
    fake_chain_table.sole_device_capability = score_device;
    fake_chain_table.qsa = score_batch;
    Cfg c = {0};
    c.idx_dim = 128; c.idx_ratio = 4; c.idx_budget = 2048; c.idx_qheads = 4;
    score_capability = 120;
    fake_chain_table.size = offsetof(ColiCudaChainOps, sole_device_capability);
    tk(q38fx_score_rows(&c, 2048, 65537) == 2048, "old backend keeps full QSA scratch");
    fake_chain_table.size = sizeof fake_chain_table;
    const int arch[] = {0, 75, 80, 86, 89, 90, 100, 120, 121};
    for (size_t a = 0; a < sizeof arch / sizeof *arch; ++a) {
        score_capability = arch[a];
        tk(q38fx_score_rows(&c, 2048, 65537) == (arch[a] >= 80 ? 512 : 2048),
           "only a known compatible device can batch long QSA scores");
    }
    g_q38_mux_slots = 2;
    tk(q38fx_score_rows(&c, 2048, 65537) == 2048, "multiplexing keeps full QSA scratch");
    g_q38_mux_slots = 1;
    score_capability = 86;
    tk(q38fx_score_rows(&c, 2048, 32767) == 2048 && q38fx_score_rows(&c, 2048, 32768) == 512 &&
       q38fx_score_rows(&c, 111, 65537) == 111, "bound only large prompt score planes");
    c.q_heads = 24; c.kv_heads = 2; c.head_dim = 256;
    c.hc_width = 10240; c.hidden = 2560; c.hc_count = 4;
    c.ngram_heads = 16; c.ngram_head_dim = 160; c.ple_layer = 2;
    const size_t normal = q38fx_row_floats(&c, 196736, 2048);
    const size_t narrow = q38fx_row_floats_for(&c, 196736, 2048, 256);
    const size_t credit = q38fx_score_credit(&c, 196736, 2048);
    tk(normal > narrow && credit && !(credit & 255) &&
       credit + 2 * Q38_SPEC_ROWS * c.hc_width * 4 <= (normal - narrow) * 2048 * 4,
       "bound the extra stage by the workspace difference, retaining PLE segments");
    tk(!q38fx_score_credit(&c, 8192, 2048) && !q38fx_score_credit(&c, 196736, 128),
       "short contexts and narrow lanes do not lend score memory");
    c.ngram_heads = 128;
    tk(!q38fx_score_credit(&c, 196736, 2048), "no credit when another workspace user is larger");
    c.ngram_heads = 16;
    score_capability = 75;
    tk(!q38fx_score_credit(&c, 196736, 2048), "an incompatible device keeps all score rows");
    score_capability = 86;
    const size_t bytes = fake_chain_dev_bytes;
    Q38FlashChain ch = {0};
    ch.rows = 2048; ch.score_rows = 512; ch.lane2.rows = 128; ch.lane2.score_rows = 128;
    q38fx_lane_use(&ch, 1);
    int ok = q38fx_score_count(&ch) == 128;
    q38fx_lane_use(&ch, 0);
    ch.verify_active = 1;
    ok = ok && q38fx_score_count(&ch) == Q38_SPEC_ROWS;
    ch.verify_active = 0;
    tk(ok && q38fx_score_count(&ch) == 512, "score stride follows lane and verification views");
    CcQsa p = {1, 128, 4, 0, 0, 1025, 123, 2048, 4, 4, 640, 65537, 2052, 1.e-6f, 0, 0, 0, 0, 0, 0};
    ch.sel = cc_buf((size_t)p.S * p.sel_row * 4 + 4, CC_DEV);
    Model m = {0}; m.c = c;
    ch.score_cap = 0;
    q38fx_score_init(&ch, &m);
    tk(ch.score_cap == 0, "starting the service before KV allocation leaves the QSA plan pending");
    m.kv_cap = 196736;
    ch.score_short = 1;
    q38fx_score_init(&ch, &m);
    int expected_start = q38cc_kv_start(&m);
    if (!getenv("COLI_CUDA_KV_START") && expected_start > Q38CC_KV_MIN_START) expected_start = Q38CC_KV_MIN_START;
    tk(ch.score_cap == expected_start && ch.score_cap > 1, "the first real capacity sets the QSA start");
    if (getenv("COLI_CUDA_KV_START") && !strcmp(getenv("COLI_CUDA_KV_START"), "0"))
        tk(ch.score_cap == m.kv_cap, "KV_START=0 uses the full context on the first pass");
    ch.score_cap = 131072;
    q38fx_score_init(&ch, &m);
    tk(ch.score_cap == 131072, "later requests keep the established capacity");
    ch.score_cap = 0; ch.score_short = 0;
    q38fx_score_init(&ch, &m);
    tk(ch.score_cap == q38cc_kv_start(&m), "resident and general chains start at the same capacity");
    m.kv_cap = 262144;
    ch.score_cap = 65536;
    score_calls = score_first = 0;
    ok = ch.sel && q38fx_score_rows_launch(&ch, &m, NULL, &p) && score_calls == 3 &&
         score_sizes[0] == 512 && score_sizes[1] == 481 && score_sizes[2] == 32;
    for (int i = 0; i < p.S && ok; ++i) ok = ch.sel->d[(size_t)i * p.sel_row] == (float)(123+i);
    tk(ok && !ch.sel->d[(size_t)p.S * p.sel_row], "QSA batches keep the correct input, output and causal offsets");
    score_calls = score_first = 0; ch.score_rows = 256;
    memset(ch.sel->d, 0, ch.sel->bytes);
    ok = q38fx_score_rows_launch(&ch, &m, NULL, &p) && score_calls == 5 &&
         score_sizes[3] == 225 && score_sizes[4] == 32;
    for (int i = 0; i < p.S && ok; ++i) ok = ch.sel->d[(size_t)i * p.sel_row] == (float)(123+i);
    tk(ok && !ch.sel->d[(size_t)p.S * p.sel_row], "narrow score planes preserve the last partial batch");
    tk(q38_kv_capacity(8192, 65536, 98432) == 65536 && q38_kv_capacity(65536, 65537, 98432) == 98432 &&
       q38_kv_capacity(98432, 1, 98432) == 98432 && q38_kv_capacity(262144, 262145, 524288) == 327680,
       "QSA capacity follows growth, clipping and later reuse of the same mirror");
    tk(q38_qsa_rows(&c, 65536, 1024, 1) == 255 && q38_qsa_rows(&c, 98432, 1024, 1) == 170 &&
       q38_qsa_rows(&c, 131072, 1024, 1) == 127 && q38_qsa_rows(&c, 65536, 1024, 0) == 1024,
       "the same score budget and block stride determine the logical launch size");
    const int lengths[] = {1024, 1020, 1051, 1052, 31, 32};
    const int tails[] = {4, 0, 31, 0, 0, 0};
    ch.score_rows = 2048; ch.score_short = 1;
    cc_free(ch.sel);
    ch.sel = cc_buf((size_t)1052 * p.sel_row * 4 + 4, CC_DEV);
    ok = ch.sel != NULL;
    for (size_t j = 0; ok && j < sizeof lengths / sizeof *lengths; j++) {
        p.S = lengths[j];
        score_calls = score_first = 0;
        memset(ch.sel->d, 0, ch.sel->bytes);
        ok = q38fx_score_rows_launch(&ch, &m, NULL, &p) && score_first == p.S &&
             score_calls == 1 + !!tails[j] && score_sizes[0] == p.S - tails[j] &&
             (!tails[j] || score_sizes[1] == tails[j]) && !ch.sel->d[(size_t)p.S * p.sel_row];
        for (int i = 0; i < p.S && ok; ++i) ok = ch.sel->d[(size_t)i * p.sel_row] == (float)(123+i);
    }
    tk(ok, "only a logical tail below 32 gets separate FP32 scores, including unaligned output rows");
    ch.prompt_end = 262016; ch.score_cap = 65536; ch.score_short = 0;
    tk(q38fx_score_begin(&ch, 262144, 0, 32768, 16384, 1) == 262144 &&
       q38fx_score_begin(&ch, 262144, 0, 32768, 16384, 0) == 65536,
       "a resident prompt takes its full score capacity only when the mirror hint is enabled");
    ch.score_cap = 8192; ch.score_short = 1;
    tk(q38fx_score_begin(&ch, 262144, 0, 32768, 16384, 1) == 16384,
       "a wider prefill starts with the first ordinary segment when the experts do not fit");
    const int strides[] = {32, 33, 63, 85, 127, 170, 255, 511, 1023, 2047, 8192};
    ok = 1;
    for (size_t j = 0; ok && j < sizeof strides / sizeof *strides; j++)
        for (int batch = 256; ok && batch <= 2048; batch *= 2)
            for (int n = 32; ok && n <= 8192; n++) {
                const int tail = q38fx_score_tail(n, strides[j]);
                const int last = (n - 1) % strides[j] + 1;
                for (int left = n; left > 0;) {
                    const int part = q38fx_score_part(left, batch, tail);
                    if (part <= 0 || part > left || part > batch ||
                        (part < 32) != (last < 32 && left <= last) ||
                        (last < 32 && left > last && left - part < last)) { ok = 0; break; }
                    left -= part;
                }
            }
    tk(ok, "all prompt sizes through 8192 keep the scorer of every row in wide and narrow workspaces");
    cc_free(ch.sel);
    tk(fake_chain_dev_bytes == bytes, "QSA views leave no live storage");
    g_q38_gguf = gg; g_q38_mux_slots = mux;
    fake_chain_table = saved;
}

static void test_automatic_cuda(void) {
    fake_chain_table.device_capability = portable_capability;
    fake_chain_table.size = offsetof(ColiCudaChainOps, device_capability);
    tk(cc_device_capability(3) == 0, "an older backend keeps its original options");
    fake_chain_table.size = sizeof fake_chain_table;
    tk(cc_device_capability(0) == 0 && cc_device_capability(3) == 89, "query the device selected by the chain");
    {
        Q38FlashChain ch = {0};
        Cfg c = {0};
        ch.dev = 3; ch.q38_auto = 1; ch.pool_n = Q38_KEYS;
        c.hc_width = 10240; c.hc_count = 4; c.hc_rank = 320;
        const size_t bytes = c.hc_width * sizeof(float);
        tk(!q38fx_router_preview(&ch, &c), "a preview never allocates a vocabulary buffer");
        ch.outdev = cc_buf(bytes - 4, CC_DEV);
        tk(!q38fx_router_preview(&ch, &c), "a preview must fit a whole normalized HC row");
        cc_free(ch.outdev);
        ch.outdev = cc_buf(bytes, CC_DEV);
        tk(q38fx_router_preview(&ch, &c), "a full host pool on Ada can preview the router input");
        ch.dev = 4;
        tk(q38fx_router_preview(&ch, &c), "a compatible Ampere pool reuses the idle output for the preview");
        ch.dev = 5;
        tk(q38fx_router_preview(&ch, &c), "a compatible Blackwell pool can preview before the attention residual");
        {
            Q38FlashChain warm = ch;
            warm.init_ar_n = Q38_KEYS / 5;
            tk(q38fx_router_preview(&warm, &c), "a small resident fraction still benefits from the router preview");
            warm.init_ar_n++;
            tk(!q38fx_router_preview(&warm, &c), "a large resident fraction keeps the original prediction");
            warm.ar_n = 1;
            tk(!q38fx_router_preview(&warm, &c), "temporary eviction cannot change the captured predictor");
            warm.dev = 3;
            tk(q38fx_router_preview(&warm, &c), "Ada retains its existing prediction schedule");
        }
        ch.dev = 6;
        tk(!q38fx_router_preview(&ch, &c), "an older backend keeps its existing expert prediction");
        ch.dev = 5;
        ch.pool_n--;
        tk(!q38fx_router_preview(&ch, &c), "a split pool keeps its existing transfer schedule");
        ch.pool_n++; ch.mtp_on = 1;
        tk(!q38fx_router_preview(&ch, &c), "drafts cannot lend their output buffer");
        ch.mtp_on = 0; ch.dev = 0;
        tk(!q38fx_router_preview(&ch, &c), "the preview is disabled on unrecognized devices");
        ch.dev = 3; ch.q38_auto = 0;
        tk(!q38fx_router_preview(&ch, &c), "respect the automatic policy opt-out");
        ch.q38_auto = 1; c.hc_rank = 256;
        tk(!q38fx_router_preview(&ch, &c), "keep the ordinary router on untested HC layouts");
        cc_free(ch.outdev);
    }
    {
        Q38FlashChain split = {0};
        int32_t slot = 0;
        split.dev = 3; split.q38_auto = split.own = split.ar_pinned = 1;
        split.pool_of = &slot; split.pool_n = Q38_KEYS / 2; split.ar_n = Q38_KEYS / 2;
        split.prefetch_gbs = 25.;
        tk(q38fx_join_split_stage(&split, split.ar_n, 480) &&
           q38fx_join_split_stage(&split, split.ar_n + 479, 480) &&
           q38fx_join_split_stage(&split, split.ar_n + 480, 480) &&
           q38fx_join_split_stage(&split, split.ar_n + 4799, 480) &&
           !q38fx_join_split_stage(&split, split.ar_n + 4800, 480) &&
           !q38fx_join_split_stage(&split, split.ar_n - 1, 480),
           "a covered Ada split shares idle storage below ten movable steps");
        {
            Q38FlashChain few = split;
            few.dev = 5;
            few.pool_n = Q38_KEYS - 480;
            tk(q38fx_join_split_stage(&few, 480, 480) &&
               q38fx_join_split_stage(&few, 8 * 480 - 1, 480) &&
               !q38fx_join_split_stage(&few, 8 * 480, 480) &&
               !q38fx_join_split_stage(&few, 479, 480),
               "share the ordinary decode stage on a covered, host-heavy split only");
            few.dev = 4;
            tk(q38fx_join_split_stage(&few, 960, 480), "Ampere may use the same idle space");
            const size_t saved_stage = g_q38fx_mapped_stage;
            const int saved_compact = g_q38fx_compact;
            g_q38fx_mapped_stage = (size_t)Q38FX_SHORT_STAGE_MIB << 20;
            tk(!q38fx_join_split_stage(&few, 960, 480), "keep the short bank available for shared KV windows");
            g_q38fx_mapped_stage = saved_stage;
            g_q38fx_compact = 1;
            tk(!q38fx_join_split_stage(&few, 960, 480), "the compact chunk still has its own layout");
            g_q38fx_compact = saved_compact;
            few.dev = 6;
            tk(!q38fx_join_split_stage(&few, 960, 480), "older devices keep the ordinary transfer bank");
            few.dev = 5; few.promo_partial = 1;
            tk(!q38fx_join_split_stage(&few, 960, 480), "a partial file cache cannot lend device slots");
        }
        {
            Q38FlashChain rank = split;
            int layer_class[Q38_LAYERS] = {0};
            uint8_t slot_class = 0;
            uint16_t *pre = calloc(Q38_KEYS, sizeof *pre);
            rank.ar_n += 480;
            rank.ar_lcls = layer_class;
            rank.ar_rcls = &slot_class;
            rank.ar_ncls = rank.slru.ncls = 1;
            rank.slru.nk = Q38_KEYS;
            rank.slru.pre = pre;
            rank.slru.turn_pre_rows = 128;
            rank.routes = 1280;
            rank.pool_reads = 319;
            tk(!q38fx_split_recency(&rank), "low traffic preserves the ordinary split admission policy");
            rank.pool_reads++;
            tk(pre && q38fx_split_recency(&rank), "a covered split can rank the movable class at sustained pressure");
            if (pre) {
                pre[1] = 4;
                q38fx_recency_init(&rank);
                tk(rank.placement.ranked && rank.retain_by_age && rank.placement.rank &&
                   rank.placement.rank->base[1] > rank.placement.rank->base[0],
                   "rank uses observed demand without a file prior");
                free(rank.placement.rank);
                rank.placement.rank = NULL;
            }
            rank.ar_n--;
            tk(!q38fx_split_recency(&rank), "a split with less than one replaceable step keeps its existing banks");
            rank.kv_shared = 1;
            rank.dev = 0;
            tk(q38fx_split_recency(&rank), "a small mapped split ranks scarce movable slots independently of SM");
            rank.ar_n = split.ar_n;
            tk(!q38fx_split_recency(&rank), "no ranking when every slot is pinned");
            rank.ar_n++;
            tk(q38fx_split_recency(&rank), "one movable mapped slot can still rank its candidates");
            Q38Row row = {0};
            rank.mx_rows = &row;
            tk(!q38fx_split_recency(&rank), "multiplexed rows keep their existing admission policy");
            rank.mx_rows = NULL;
            rank.prefetch_gbs = 12.;
            tk(!q38fx_split_recency(&rank), "a slow link keeps its original admission policy");
            rank.prefetch_gbs = 25.;
            rank.pool_reads--;
            tk(!q38fx_split_recency(&rank), "low traffic does not enable ranking on a small mapped split");
            rank.pool_reads++;
            rank.kv_shared = 0;
            rank.dev = 3;
            rank.ar_n = split.ar_n + 480;
            rank.promo_partial = 1;
            tk(!q38fx_split_recency(&rank), "never rank a file-backed split");
            free(pre);
        }
        tk(q38fx_split_ahead(&split) && q38fx_prefetch_limit(&split, 512, 0).mib == 47 &&
           !q38fx_prefetch_limit(&split, 0, 0).mib && q38fx_prefetch_limit(&split, 512, 11).experts == 11,
           "split prefetch shares the window without changing grouped or explicit limits");
        tk(q38fx_reuse_route_map(&split, Q38_CUDA_BATCH_SLOTS + 1, 0) &&
           !q38fx_reuse_route_map(&split, Q38_CUDA_BATCH_SLOTS, 0),
           "only a split with a wider bank can retain the route map during a prompt");
        Q38FlashChain gate = split;
        gate.mtp_on = 1;
        tk(!q38fx_reuse_route_map(&gate, 512, 0), "speculative execution keeps its own transfer map");
        gate = split; gate.pool_n = Q38_KEYS;
        tk(!q38fx_reuse_route_map(&gate, 512, 0), "a complete host pool keeps its existing transfer schedule");
        gate = split; gate.promo_partial = 1;
        tk(!q38fx_reuse_route_map(&gate, 512, 0), "a partial file cache must keep its own staging policy");
        split.prefetch_gbs = 12.;
        tk(!q38fx_split_ahead(&split), "a slow link keeps demand staging");
        tk(!q38fx_reuse_route_map(&split, 512, 0), "a slow link retains the original projection batches");
        split.prefetch_gbs = 25.; split.promo_partial = 1;
        tk(!q38fx_split_ahead(&split) && !q38fx_join_split_stage(&split, split.ar_n, 480),
           "a partial file cache cannot lend host pointers or qualify for a wider stage");
        split.promo_partial = 0; split.dev = 5;
        tk(!q38fx_split_ahead(&split), "an unknown transfer capacity cannot enable wider prefetch");
        split.pool_stride = 1u << 20;
        split.dm_stage_size = 2 * (CC_MOE_STAGE_MAP + (Q38_CUDA_BATCH_SLOTS + 1) * split.pool_stride);
        tk(!q38fx_split_prefetch_room(&split), "unknown device occupancy keeps demand transfer");
        split.init_ar_n = Q38_KEYS / 2;
        tk(q38fx_split_prefetch_room(&split) && q38fx_split_ahead(&split),
           "both lookahead banks leave more than a batch for routed misses on a fast split");
        split.prefetch_gbs = 12.;
        tk(!q38fx_split_ahead(&split), "a wide bank does not override the slow-link fallback");
        split.prefetch_gbs = 25.;
        split.dm_stage_size--;
        tk(!q38fx_split_prefetch_room(&split) && !q38fx_split_ahead(&split),
           "a one-byte shortfall keeps the ordinary prefetch policy");
        split.dev = 4;
        split.dm_stage_size++;
        tk(q38fx_split_ahead(&split), "an Ampere split can use two banks without shrinking the routed batch");
        split.init_ar_n = Q38_KEYS / 8 - 1;
        const int slots = (int)(split.dm_stage_size / split.pool_stride);
        split.dm_stage_cap = 2 * slots + 1;
        tk(q38fx_batch_split(&split) && q38fx_split_prefetch_room(&split) &&
           q38fx_split_chunk_ahead(&split, slots) && !q38fx_split_chunk_ahead(&split, slots + 1) &&
           !q38fx_reuse_route_map(&split, slots, 0),
           "a streaming layer uses demand copies once the prompt outgrows its bank");
        split.rows_stg_now = 2;
        tk(q38fx_reuse_route_map(&split, slots, slots / 2) &&
           !q38fx_reuse_route_map(&split, slots, slots / 2 + 1),
           "keep early fetches only while the routed rows fit beside both banks");
        split.rows_stg_now = 1;
        {
            Q38FlashChain warm = split;
            warm.init_ar_n = Q38_KEYS / 8;
            warm.ar_bytes = 3 * warm.ar_pinned;
            warm.prompt_end = warm.dm_stage_cap;
            tk(q38fx_reuse_route_map(&warm, slots, warm.prompt_end) &&
               !q38fx_reuse_route_map(&warm, slots, warm.prompt_end - 1),
               "one bank on a large backed split can retain a complete prompt but not a suffix");
            warm.prompt_end++;
            tk(!q38fx_reuse_route_map(&warm, slots, warm.prompt_end),
               "a prompt larger than the expert count keeps demand batches");
            warm.prompt_end--;
            warm.ar_pinned++;
            tk(!q38fx_reuse_route_map(&warm, slots, warm.prompt_end),
               "a large device-only area leaves the map to demand batches");
            warm.ar_pinned--;
            warm.init_ar_n--;
            tk(!q38fx_reuse_route_map(&warm, slots, warm.prompt_end),
               "a small resident set limits map retention to the actual bank width");
            warm.init_ar_n++;
            warm.rows_stg_now = 2;
            tk(!q38fx_reuse_route_map(&warm, slots, warm.prompt_end),
               "a second temporary bank keeps its own projection slots");
        }
        tk(q38fx_reuse_route_map(&split, slots, slots) &&
           !q38fx_reuse_route_map(&split, slots, slots + 1),
           "with no lookahead a small turn can use the whole routed slot map");
        split.rows_stg_now = 0;
        split.prefetch_gbs = 12.;
        tk(!q38fx_split_chunk_ahead(&split, slots / 2), "short rows never override the link fallback");
        split.prefetch_gbs = 25.;
        split.dm_stage_cap--;
        tk(!q38fx_batch_split(&split) && q38fx_split_prefetch_room(&split) &&
           q38fx_split_ahead(&split) && q38fx_reuse_route_map(&split, slots, 0),
           "exactly half a layer keeps lookahead and its routed slot map");
        const size_t ordinary = split.dm_stage_size;
        split.dm_stage_size = slots * split.pool_stride - 1;
        tk(q38fx_batch_split(&split), "a truncated slot does not increase coverage");
        CcExpert fixed_slot = {0};
        split.fixed_table = &fixed_slot;
        tk(!q38fx_batch_split(&split), "fixed slots keep their dedicated projection policy");
        split.fixed_table = NULL;
        split.dm_stage_size = ordinary;
        split.dm_stage_cap = 0;
        tk(!q38fx_batch_split(&split), "a missing transfer layout keeps the existing schedule");
        split.init_ar_n = Q38_KEYS / 8;
        split.init_ar_n = Q38_KEYS / 2 + 1;
        split.pool_n = Q38_KEYS * 3 / 4;
        tk(!q38fx_split_ahead(&split) && q38fx_reuse_route_map(&split, 200, 0),
           "host backups of resident experts do not require speculative copies");
        split.dev = 3;
        tk(q38fx_split_ahead(&split), "Ada keeps its existing split policy");
        split.pool_n = Q38_KEYS / 2;
        split.init_ar_n = Q38_KEYS / 2;
        split.dev = 6;
        tk(!q38fx_split_ahead(&split), "extra staging room does not enable prefetch on legacy devices");
        split.dev = 5;
        split.dm_stage_size = 2 * CC_MOE_STAGE_MAP;
        tk(!q38fx_split_prefetch_room(&split), "the staging map is never counted as a weight slot");
        split.dm_stage_size = split.pool_stride = 0;
        CcExpert fixed = {0};
        split.fixed_table = &fixed;
        tk(!q38fx_reuse_route_map(&split, 512, 0), "fixed experts keep the bank chosen by the loan planner");
        {
            Q38FlashChain narrow = split;
            narrow.dm_stage_cap = 450; narrow.pool_stride = 4096;
            narrow.dm_stage_size = 150 * narrow.pool_stride;
            narrow.prompt_end = 3 * Q38_EXPERTS;
            tk(q38fx_reuse_route_map(&narrow, 150, narrow.prompt_end),
               "three passes can cover the widest layer of fixed weights");
            narrow.dm_stage_size--;
            tk(!q38fx_reuse_route_map(&narrow, 149, narrow.prompt_end),
               "dense fixed prompts prefer projection batches beyond three passes");
            narrow.prompt_end = Q38_EXPERTS;
            tk(q38fx_reuse_route_map(&narrow, 149, narrow.prompt_end) &&
               !q38fx_reuse_route_map(&narrow, 149, narrow.prompt_end - 1),
               "short whole prompts still overlap copies in a narrow bank");
            narrow.prompt_end++;
            tk(!q38fx_reuse_route_map(&narrow, 149, narrow.prompt_end),
               "the narrow path applies above one row per expert");
        }
        split.prompt_end = 731;
        tk(q38fx_reuse_route_map(&split, Q38_CUDA_BATCH_SLOTS + 1, 731) &&
           !q38fx_reuse_route_map(&split, Q38_CUDA_BATCH_SLOTS, 731),
           "whole prompts may overlap copies on a fixed split with spare demand slots");
        tk(!q38fx_reuse_route_map(&split, 512, 730),
           "one reused prefix row keeps the existing fixed-weight batching schedule");
        split.fixed_batch = 1;
        tk(!q38fx_reuse_route_map(&split, 512, 731), "small fixed banks always use projection batches");
        split.fixed_batch = 0;
        split.prompt_end = 0;
        tk(q38fx_split_ahead(&split), "a fixed split keeps prefetch after widening the small transfer bank");
        split.fixed_batch = 1;
        tk(q38fx_split_ahead(&split) && !q38fx_join_split_stage(&split, split.ar_n, 480),
           "fixed weights on a fast Blackwell split permit prefetch without changing allocation");
        split.dev = 4;
        tk(q38fx_split_ahead(&split), "a partial bank on Ampere may prefetch from the registered pool");
        split.prefetch_gbs = 12.;
        tk(!q38fx_split_ahead(&split), "a constrained link keeps demand reads even with a partial bank");
        split.prefetch_gbs = 25.; split.npend = 1;
        tk(!q38fx_split_ahead(&split), "an outstanding promotion keeps both banks out of prefetch");
        split.npend = 0; split.dev = 6;
        tk(!q38fx_split_ahead(&split), "legacy devices keep demand reads with a partial bank");
        split.dev = 0;
        tk(!q38fx_split_ahead(&split) && !q38fx_join_split_stage(&split, split.ar_n, 480),
           "unknown devices keep the original transfer schedule and allocation order");
    }
    fake_chain_table.device_capability = NULL;
    tk(cc_device_capability(3) == 0, "absent capability query is safe");
    unsetenv("COLI_CUDA_Q38_AUTO");
    unsetenv("COLI_CUDA_Q38_DENSE_CACHE");
    unsetenv("GQ_EXACT");
    unsetenv("COLI_CUDA_BD_FLOAT");
    tk(q38_cuda_auto() && q38_cuda_option("COLI_CUDA_Q38_DENSE_CACHE", 1), "automatic CUDA preset");
    setenv("GQ_EXACT", "1", 1);
    tk(!q38_cuda_auto(), "float reference opts out");
    unsetenv("GQ_EXACT");
    setenv("COLI_CUDA_BD_FLOAT", "1", 1);
    tk(!q38_cuda_auto(), "block float path opts out");
    unsetenv("COLI_CUDA_BD_FLOAT");
    setenv("COLI_CUDA_Q38_DENSE_CACHE", "0", 1);
    tk(!q38_cuda_option("COLI_CUDA_Q38_DENSE_CACHE", 1), "explicit per-kernel opt-out wins");
    unsetenv("COLI_CUDA_Q38_DENSE_CACHE");
    unsetenv("COLI_CUDA_Q38_PROFILE");
    unsetenv("COLI_USAGE_BUILTIN");
    tk(!q38_profile_load(0), "an unrelated model has no automatic profile");
    Q38Prior *prior = q38_profile_load(1);
    tk(prior != NULL, "bundled Qwen3.8 CUDA profile");
    setenv("COLI_USAGE_BUILTIN", "0", 1);
    tk(!q38_profile_load(1), "no built-in CUDA seed when disabled");
    unsetenv("COLI_USAGE_BUILTIN");
    setenv("COLI_CUDA_Q38_PROFILE", "0", 1);
    tk(!q38_profile_load(1), "individual profile opt-out");
    setenv("COLI_CUDA_Q38_PROFILE", "missing-profile.q38", 1);
    tk(!q38_profile_load(1), "an invalid explicit profile keeps the ordinary path");
    unsetenv("COLI_CUDA_Q38_PROFILE");

    Q38FlashChain ch = {0};
    ch.q38_auto = 1;
    ch.placement.prior = prior;
    unsetenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX");
    tk(q38fx_moe_group_max_for(&ch) == 8192, "no arena loan keeps the small limit");
    CcBuf arena = {0};
    ch.ar_view = &arena;
    tk(q38fx_moe_group_max_for(&ch) == 32768, "profiled cold prompt can borrow a 32k group");
    ch.mtp_on = 1;
    tk(q38fx_moe_group_max_for(&ch) == 16384, "MTP keeps its existing group limit");
    setenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX", "4096", 1);
    tk(q38fx_moe_group_max_for(&ch) == 4096, "explicit group limit wins");
    unsetenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX");
    free(prior);
}

static void test_route_tail(void) {
    enum { ROWS = 256, K = 10, TAIL = 129, TOTAL = 2 * ROWS + TAIL };
    Q38FlashChain ch = {0};
    Model m = {0};
    m.c.layers = 2; m.c.experts = Q38_EXPERTS; m.c.topk = K;
    uint8_t residency[2 * Q38_EXPERTS] = {0};
    ch.dm_res = residency; ch.rows = ROWS; ch.q38_auto = ch.own = 1;
    ch.dm_idsd = cc_buf((size_t)2 * ROWS * K * sizeof(int), CC_DOWN);
    int *mirror = (int *)cc_ptr(ch.dm_idsd) + ROWS * K;
    int ids[TOTAL * K], nlast = 0;
    for (int j = 0; j < TOTAL * K; ++j) ids[j] = j % Q38_EXPERTS;
    for (int j = 0; j < ROWS * K; ++j) mirror[j] = -1;
    q38fx_retire_group(&ch, &m, 1, ids, TOTAL, ROWS, &nlast);
    tk(ch.routes == TOTAL * K && ch.dm_steps == 3 && ch.mg_chunks == 3 && nlast == TAIL,
       "group accounting stops at the last live route in a partial chunk");
    tk(!memcmp(mirror, ids + 2 * ROWS * K, TAIL * K * sizeof(int)) && mirror[TAIL * K] == -1,
       "the mirror starts with the final chunk and leaves its padding alone");
    q38fx_retire_group(&ch, &m, 1, ids, 2 * ROWS, ROWS, &nlast);
    tk(nlast == ROWS && !memcmp(mirror, ids + ROWS * K, ROWS * K * sizeof(int)),
       "a complete final chunk still replaces the entire mirror");
    cc_free(ch.dm_idsd);
    if (m.ehit) { free(m.ehit[0]); free(m.ehit[1]); free(m.ehit); }
    free(m.estep);
}
static void test_join_ids(void) {
    const size_t before = fake_chain_dev_bytes;
    Q38FlashChain ch = {0};
    tk(!q38fx_join_ids(&ch, 8192, 10) && !ch.placement.info,
       "manual mode leaves grouping alone");
    ch.q38_auto = q38_cuda_model(75, 1, 48, 4, 2560, 640, 10, 512);
    tk(!q38fx_join_ids(&ch, 8192, 10) && !ch.placement.info,
       "an unsupported device does not allocate a route mirror");
    ch.q38_auto = q38_cuda_model(89, 1, 48, 4, 2560, 640, 10, 512);
    ch.placement.layer = 17;
    tk(q38fx_join_ids(&ch, 8192, 10) && !ch.placement.active &&
       cc_bytes(ch.placement.info) >= CC_ROWS_HEADER + 8192u * 10 * sizeof(int),
       "an inactive placement can mirror the current segment independently of a stale layer");
    CcBuf *old = ch.placement.info;
    tk(q38fx_join_ids(&ch, 4096, 10) && ch.placement.info == old,
       "a smaller group uses the same mirror");
    tk(q38fx_join_ids(&ch, 32768, 10) &&
       cc_bytes(ch.placement.info) >= CC_ROWS_HEADER + 32768u * 10 * sizeof(int),
       "a larger group can publish all route IDs");
    ch.placement.active = 1; ch.q38_auto = 0;
    tk(q38fx_join_ids(&ch, 32768, 10) && ch.placement.layer == 17,
       "an existing placement keeps its original join path");
    cc_free(ch.placement.info);
    tk(fake_chain_dev_bytes == before, "the route mirror needs no extra device memory");
}
static void test_group_fit(void) {
    const size_t before = fake_chain_dev_bytes;
    Q38FlashChain ch = {0};
    Q38Prior prior = {0};
    Model m = {0};
    int backed = 0, seg = 128;
    ch.ar_bytes = 2u << 20;
    ch.ar_view = cc_buf(ch.ar_bytes, CC_DEV);
    ch.ar_floor = ch.ar_perm_lo = 700u << 10;
    ch.pool_of = &backed; ch.pool_n = Q38_KEYS;
    ch.placement.prior = &prior;
    ch.q38_auto = q38_cuda_model(86, 1, 48, 4, 2560, 640, 10, 512);
    m.c.hidden = 128; m.c.hc_width = 512; m.c.hc_count = 4;
    m.c.topk = 2; m.c.inter = 128; m.c.experts = 8;
    ch.prefetch_gbs = 12.;
    tk(!q38fx_arena_scratch_borrow(&ch, &m, &seg, 8) && seg == 128, "a slow link keeps the normal expert floor");
    ch.prefetch_gbs = 50.;
    ch.pool_n--;
    tk(!q38fx_arena_scratch_borrow(&ch, &m, &seg, 8), "partial host pools cannot lend the extra slots");
    ch.pool_n++;
    tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 8) && seg == 64 && ch.mg_x && ch.mg_y &&
       ch.ar_floor >= ch.ar_bytes / 8 && ch.ar_floor < ch.ar_bytes / 3, "a smaller complete group fits the temporary loan");
    q38fx_arena_scratch_release(&ch, &m);
    tk(ch.ar_floor == ch.ar_perm_lo && !ch.hyper_all && !ch.mg_x && !ch.mg_y &&
       !q38fx_arena_lower_floor(&ch, &m, ch.ar_bytes / 4), "return the group before decode and retain the permanent floor");
    cc_free(ch.ar_view);
    tk(before == fake_chain_dev_bytes, "the group left no live device storage");
}

static void test_shared_kv_residency(void) {
    Q38FlashChain tier = {0};
    Model shape = {0};
    shape.c.layers = 48; shape.c.experts = 512;
    tier.ar_bytes = 16000; tier.ar_loan_bytes = 10400;
    tier.ar_view = cc_buf(256, CC_DEV); tier.ar_pinned = 14000; tier.ar_n = 10698;
    tier.pool_n = Q38_KEYS - 9700;
    tk(!q38fx_hi_res(&tier, &shape), "the original KV arena estimate applies before the host window");
    tier.kv_shared = 1;
    tk(q38fx_hi_res(&tier, &shape), "a shared KV cannot evict device-only residents");
    tier.promo_partial = 1;
    tk(!q38fx_hi_res(&tier, &shape), "incomplete coverage cannot prove a device residency floor");
    tier.promo_partial = 0; tier.pool_n = Q38_KEYS - 2000;
    tk(!q38fx_hi_res(&tier, &shape), "a few device-only slots do not activate high residency");
    cc_free(tier.ar_view);
}

static void test_compact_windows(void) {
    const ColiCudaChainOps saved = fake_chain_table;
    const int compact = g_q38fx_compact;
    const size_t before = fake_chain_dev_bytes, limit = fake_chain_dev_cap;
    const size_t mib = 1u << 20;
    tk(q38fx_window_bank(50 * mib, 10 * mib, mib) == 24 * mib &&
       q38fx_window_bank(30 * mib + 255, 10 * mib, mib) == 20 * mib &&
       q38fx_window_bank(18 * mib, 10 * mib, mib) == 8 * mib &&
       !q38fx_window_bank(18 * mib - 1, 10 * mib, mib) &&
       !q38fx_window_bank(18 * mib, 10 * mib, 3 * mib) &&
       !q38fx_window_bank(18 * mib, SIZE_MAX, mib) &&
       !q38fx_window_bank(18 * mib, 10 * mib, 0),
       "the temporary bank fits its aligned suffix and at least three complete strides");
    const size_t stage = 4u << 20, plane = 3u << 20, total = stage + 2 * plane;
    Q38FlashChain ch = {0};
    Model m = {0};
    int backed = 0;
    size_t stride = 4u << 20;
    m.c.hidden = 128; m.c.hc_width = 512; m.c.hc_count = 4;
    m.c.topk = 2; m.c.inter = 128; m.c.experts = 8;
    ch.ar_bytes = 64u << 20;
    ch.ar_view = cc_buf(ch.ar_bytes, CC_DEV);
    ch.ar_floor = ch.ar_perm_lo = ch.ar_bytes;
    ch.ar_pinned = stride;
    ch.pool_of = &backed; ch.pool_n = Q38_KEYS - 1;
    ch.pool_stride = stride; ch.pool_lst = &stride;
    ch.q38_auto = 1; ch.dm_stage_cap = 8; ch.dm_stage_size = stage;
    CcBuf *old = ch.dm_stage = ch.dec_stage = cc_buf(stage, CC_DEV);
    fake_chain_table.moe_cols = fake_cols_decline;
    g_q38fx_compact = 1;
    ch.gr_captures = 1;
    tk(!q38fx_join_windows(&ch, &m.c, plane), "a captured graph keeps its original bank");
    ch.gr_captures = 0;
    tk(!q38fx_join_windows(&ch, &m.c, 256) && !q38fx_join_windows(&ch, &m.c, SIZE_MAX - 255),
       "an undersized or overflowing combined window is declined");
    fake_chain_dev_cap = fake_chain_dev_bytes + total - 1;
    tk(!q38fx_join_windows(&ch, &m.c, plane) && ch.dm_stage == old && ch.dec_stage == old &&
       !ch.kv_stage_store && !ch.kv_window_k && !ch.kv_window_v, "a refused block preserves the original stage");
    fake_chain_dev_cap = limit;
    const size_t reserved = before + ch.ar_bytes + total;
    int joined = q38fx_join_windows(&ch, &m.c, plane);
    tk(joined && fake_chain_dev_bytes == reserved && cc_bytes(ch.dm_stage) == stage &&
       (char *)cc_ptr(ch.dm_stage) + stage == (char *)cc_ptr(ch.kv_window_k) &&
       (char *)cc_ptr(ch.kv_window_k) + plane == (char *)cc_ptr(ch.kv_window_v),
       "decode, key and value slices own one block without overlapping");
    if (joined) {
        CcBuf *bank = ch.dm_stage;
        int seg = 8192;
        ch.kv_shared = 1;
        tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, Q38FX_SHORT_ROWS) && seg == Q38FX_WINDOW_GROUP &&
           ch.dm_stage_saved == bank && ch.dec_stage == bank && ch.ar_window_io && ch.ar_hid_loan &&
           cc_ptr(ch.dm_hid) == cc_ptr(ch.kv_stage_store) && cc_bytes(ch.dm_hid) > stage &&
           (uintptr_t)cc_ptr(ch.mg_w) + cc_bytes(ch.mg_w) <= (uintptr_t)cc_ptr(ch.dm_stage) &&
           fake_chain_dev_bytes == reserved && ch.ar_floor >= ch.ar_pinned,
           "compact rows reuse the idle bank and both windows without a second allocation");
        q38fx_arena_scratch_release(&ch, &m);
        tk(ch.dm_stage == bank && ch.dec_stage == bank && !ch.dm_hid && !ch.ar_window_io &&
           !ch.dm_stage_saved && !ch.mg_x && !ch.mg_y && ch.ar_floor == ch.ar_perm_lo,
           "decode gets the same bank and KV windows back");
        ch.ar_pinned = ch.ar_bytes - (20u << 20);
        seg = 8192;
        tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, Q38FX_SHORT_ROWS) && seg == Q38FX_SHORT_GROUP &&
           cc_ptr(ch.mg_x) == cc_ptr(ch.kv_window_k) && cc_ptr(ch.mg_y) == cc_ptr(ch.kv_window_v) &&
           ch.ar_floor >= ch.ar_pinned, "a tight arena keeps the separate window layout");
        q38fx_arena_scratch_release(&ch, &m);
    }
    q38fx_kv_window_free(&ch);
    cc_free(ch.dm_stage); cc_free(ch.kv_stage_store); cc_free(ch.ar_view);
    fake_chain_table = saved;
    g_q38fx_compact = compact;
    tk(fake_chain_dev_bytes == before, "the compact window owner is released exactly once");
}

static int exchange_unavailable(CcBuf *arena, CcBuf *const *pool, const CcRegion *r, int n) {
    (void)arena; (void)pool; (void)r; (void)n;
    return -1;
}

static void test_exclusive_experts(void) {
    {
        const ColiCudaChainOps api = fake_chain_table;
        Q38FlashChain link = {0};
        link.prefetch_gbs = 60.;
        link.pool_stride = 1500000;
        fake_chain_table.exchange_regions = exchange_unavailable;
        fake_chain_table.size = offsetof(ColiCudaChainOps, exchange_regions);
        tk(!cc_exchange_ready() && q38fx_exchange_limit(&link) == 6 &&
           cc_exchange_regions(NULL, NULL, NULL, 0) < 0, "a legacy backend keeps the original exchange limit");
        fake_chain_table.size = sizeof fake_chain_table;
        tk(cc_exchange_ready() && q38fx_exchange_limit(&link) == 18, "the fastest links respect the exchange batch bound");
        link.prefetch_gbs = 36.;
        tk(q38fx_exchange_limit(&link) == 12, "budget exchanges using the configured slot size and measured link");
        link.prefetch_gbs = 12.;
        tk(q38fx_exchange_limit(&link) == 6, "a slow link keeps its original exchange count");
        link.prefetch_gbs = NAN;
        tk(q38fx_exchange_limit(&link) == 6, "ignore a missing or invalid bandwidth estimate");
        fake_chain_table = api;
    }
    const size_t initial = fake_chain_dev_bytes;
    Q38FlashChain ch = {0};
    enum { SPAN = 768, KEYS = 2 * Q38_EXPERTS };
    int32_t owner[] = {0, 1, Q38_EXPERTS}, boot[] = {0, 1, Q38_EXPERTS};
    int32_t vslot[KEYS], places[KEYS], blocks[] = {0, 0, 0};
    uint8_t residents[KEYS] = {0}, busy[3] = {0}, cls[3] = {0}, ran[Q38_LAYERS] = {1, 1};
    uint8_t state[] = {Q38S_PIN, Q38S_PIN, Q38S_PIN};
    uint32_t seen[KEYS] = {0}, offsets[] = {0, SPAN, 2 * SPAN};
    int ids[Q38_LAYERS * 2] = {2, 3, 1, -1};
    size_t off[] = {0, SPAN, 2 * SPAN}, stride[] = {SPAN, SPAN};
    for (int i = 0; i < KEYS; ++i) places[i] = vslot[i] = -1;
    for (int i = 0; i < 3; ++i) { vslot[owner[i]] = i; residents[owner[i]] = 1; }
    residents[2] = residents[3] = residents[Q38_EXPERTS + 1] = 2;
    places[2] = 0; places[3] = 1; places[Q38_EXPERTS + 1] = 2;
    ch.ar_view = cc_buf(3 * SPAN, CC_DEV);
    CcBuf *host = cc_buf(3 * SPAN, CC_DOWN);
    ch.hyper = cc_buf(256, CC_DEV);
    ch.pool_nb = 1; ch.pool_n = 3; ch.pool_buf = &host;
    ch.pool_bi = blocks; ch.pool_bo = offsets; ch.pool_of = places; ch.pool_lst = stride;
    ch.ar_soff = off; ch.ar_rcls = cls; ch.ar_csl[0] = SPAN; ch.ar_floor = 3 * SPAN;
    ch.busy = busy; ch.owner = owner; ch.init_owner = boot; ch.init_ar_n = ch.ar_n = 3;
    ch.slru.seen = seen; ch.slru.st = state; ch.dm_res = residents; ch.vslot = vslot;
    ch.dm_ran = ran; ch.promo_rate = 2; ch.rows = 1;
    Q38Exchange plan[Q38FX_EXCHANGES];
    seen[0] = 3; seen[2] = 5; seen[3] = 7; seen[Q38_EXPERTS+1] = 9;
    tk(q38fx_exchange_plan(&ch, ids, 2, plan) == 2 && plan[0].slot == 2 && plan[0].in == Q38_EXPERTS+1 &&
       plan[1].slot == 1 && plan[1].in == 3 && plan[1].out == 1 && plan[1].place == 1,
       "rank single-copy replacements across layers while preserving the number of slots per layer");
    {
        Q38FlashChain mem = ch;
        uint64_t epoch[KEYS] = {0};
        size_t start[KEYS] = {0};
        const int routed = Q38_EXPERTS + 1;
        mem.surv_epoch = epoch; mem.surv_off = start;
        mem.ret_frame_active = mem.retain_by_age = 1;
        mem.ret_vnbanks = 8; mem.ret_total_bytes = 4 * SPAN;
        mem.ret_epoch = epoch[routed] = 5;
        start[routed] = CC_MOE_STAGE_MAP + mem.ret_total_bytes;
        mem.dm_stage_cap = 8; mem.dm_stage_size = SPAN * 8;
        mem.pool_stride = SPAN; mem.prefetch_gbs = 29.;
        mem.slru.turn_pre_rows = Q38FX_DECAY - 1;
        mem.routes = 2048; mem.pool_reads = 255;
        mem.early_routes0 = 1024; mem.early_pool0 = 0;
        tk(!q38fx_exchange_banked(&mem) && q38fx_exchange_plan(&mem, ids, 2, plan) == 2,
           "a short turn can still promote a retained expert");
        mem.slru.turn_pre_rows++;
        mem.pool_reads++;
        tk(!q38fx_exchange_banked(&mem) && q38fx_exchange_plan(&mem, ids, 2, plan) == 2,
           "a quarter of host misses needs ordinary replacements");
        mem.pool_reads--;
        tk(q38fx_exchange_banked(&mem) && q38fx_exchange_retained(&mem, routed) &&
           q38fx_exchange_plan(&mem, ids, 2, plan) == 1 && plan[0].in == 3,
           "a current per-layer bank hit does not evict a pinned peer");
        start[routed]--;
        tk(!q38fx_exchange_retained(&mem, routed), "the linear transfer tail is not a retained bank");
        start[routed]++;
        mem.ret_epoch++;
        tk(!q38fx_exchange_retained(&mem, routed) && q38fx_exchange_plan(&mem, ids, 2, plan) == 2,
           "a stale offset does not suppress an exchange");
        mem.ret_epoch--; mem.dm_stage_size = SPAN;
        tk(!q38fx_exchange_banked(&mem), "a narrow bank keeps its existing exchange policy");
        mem.dm_stage_size = SPAN * 8; mem.prefetch_gbs = 12.;
        tk(!q38fx_exchange_banked(&mem), "slow links keep the original retained policy");
    }
    busy[2] = 1; state[1] = Q38S_BUSY;
    tk(!q38fx_exchange_plan(&ch, ids, 2, plan), "leave busy slots alone and require repeated use above the incumbent");
    state[1] = Q38S_PIN; residents[3] = 3;
    tk(q38fx_exchange_plan(&ch, ids, 2, plan) == 1 && plan[0].in == 2,
       "a pending upload cannot be exchanged a second time");
    residents[3] = 2;
    tk(q38fx_exchange_valid(&ch, 1, 1, 0) && !q38fx_exchange_valid(&ch, 1, 3, 0) &&
       !q38fx_exchange_valid(&ch, 3, 1, 0), "both sides of an exchange must be in bounds");
    stride[0] -= 4; offsets[2] += 4;
    tk(!q38fx_exchange_valid(&ch, 0, 0, 0) && !q38fx_exchange_valid(&ch, 2, 2, 1),
       "reject a layout mismatch or a truncated pool block before writing anything");
    stride[0] += 4; offsets[2] -= 4;
    unsigned char *card = cc_ptr(ch.ar_view), *ram = cc_ptr(host);
    for (int i = 0; i < 3 * SPAN; ++i) {
        card[i] = (unsigned char)(i * 13 + 19);
        ram[i] = (unsigned char)(i * 17 + 27 + i / SPAN);
    }
    unsigned char saved[3 * SPAN], images[3 * SPAN];
    memcpy(saved, card, sizeof saved); memcpy(images, ram, sizeof images);
    for (int j = 0; j < 2; ++j) {
        tk(cc_begin() && q38fx_exchange_copy(&ch, ch.hyper, 1, j) && cc_submit(1) && cc_finish(),
           "a temporary buffer shorter than one weight preserves every stripe");
        places[owner[1]] = j; owner[1] = j + 2; places[owner[1]] = -1;
        vslot[j+1] = -1; vslot[j+2] = 1; residents[j+1] = 2; residents[j+2] = 1;
        ch.exchanged = 1;
        tk(!memcmp(card+SPAN, images+j*SPAN, SPAN) && !memcmp(ram, saved+SPAN, SPAN),
           "replacing a slot twice keeps its boot image and the most recent requested bytes");
    }
    seen[1] = UINT32_MAX; ids[0] = 1; ids[1] = -1;
    tk(!q38fx_exchange_plan(&ch, ids, 2, plan), "a displaced boot owner remains available for reset");
    /* The ordinary replacement policy can promote the displaced boot
     * expert into a different mirrored slot before the next reset. */
    owner[2] = 1; state[2] = Q38S_PROB; places[Q38_EXPERTS] = 2;
    tk(q38fx_exchange_restore(&ch) && !ch.exchanged && !memcmp(card, saved, sizeof saved) &&
       owner[0] == 0 && owner[1] == 1 && owner[2] == 1 && places[1] == -1 && places[2] == 1 && places[3] == 0 &&
       !memcmp(ram+SPAN, images, SPAN) && !memcmp(ram, images+SPAN, SPAN) &&
       !memcmp(ram+2*SPAN, images+2*SPAN, SPAN),
       "reset restores boot ownership and preserves every other weight at its recorded host offset");
    tk(q38fx_exchange_restore(&ch), "repeating the reset does not exchange a restored slot again");
    cc_free(ch.hyper); cc_free(host); cc_free(ch.ar_view);
    tk(initial == fake_chain_dev_bytes, "exclusive weights use existing scratch without allocating another slot");
}

static void test_prompt_stage_loan(void) {
    const size_t before = fake_chain_dev_bytes;
    Q38FlashChain ch = {0};
    Model m = {0};
    int backed = 0, seg = 128;
    size_t stride = (size_t)20 << 20;
    ch.ar_bytes = (size_t)276 << 20;
    ch.ar_view = cc_buf(ch.ar_bytes, CC_DEV);
    ch.ar_floor = ch.ar_perm_lo = ch.ar_bytes;
    ch.ar_pinned = 2 * stride;
    ch.pool_of = &backed; ch.pool_n = Q38_KEYS-1;
    ch.pool_stride = stride; ch.pool_lst = &stride;
    ch.q38_auto = q38_cuda_model(86, 1, 48, 4, 2560, 640, 10, 512);
    ch.dm_stage_cap = 8; ch.dm_stage_size = 1u << 20;
    CcBuf *old = ch.dm_stage = ch.dec_stage = cc_buf(ch.dm_stage_size, CC_DEV);
    const size_t with_stage = fake_chain_dev_bytes;
    m.c.hidden = 128; m.c.hc_width = 512; m.c.hc_count = 4;
    m.c.topk = 2; m.c.inter = 128; m.c.experts = 8;
    ch.prefetch_gbs = 50.;
    tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 8) && !ch.dm_stage_saved && ch.dm_stage == old,
       "a normal device mirror leaves the original stage in place");
    q38fx_arena_scratch_release(&ch, &m);
    ch.kv_shared = 1;
    tk(q38fx_prompt_stage_loan(&ch) == stride * ch.dm_stage_cap, "room for one exact layer");
    /* A 1 MiB bank covers more than four fifths of this layer but
     * falls just short of the seven eighths needed for a full pair. */
    ch.pool_stride = 150u << 10;
    tk(!q38fx_full_stage_pair(&ch) && !q38fx_prompt_stage_loan(&ch),
       "a movable pool keeps its staging policy between the two coverage thresholds");
    CcExpert fixed = {0};
    ch.fixed_table = &fixed;
    tk(q38fx_prompt_stage_loan(&ch) == (1200u << 10),
       "fixed experts can borrow a complete layer when the full pair still does not fit");
    const int saved_end = ch.prompt_end;
    ch.prompt_end = 32768;
    tk(q38fx_loan_group(&ch, 4096, 2048) && q38fx_loan_group(&ch, 8192, 2048) &&
       q38fx_loan_group(&ch, 32768, 2048) && !q38fx_loan_group(&ch, 32769, 2048),
       "an incomplete transfer bank on a fixed split can borrow within one segment");
    tk(!q38fx_loan_group(&ch, 2048, 2048) && !q38fx_loan_group(&ch, 3071, 2048) &&
       q38fx_loan_group(&ch, 3072, 2048) && q38fx_loan_group(&ch, 4095, 2048) &&
       !q38fx_loan_group(&ch, 4096, 1024),
       "a half-full second chunk can share the layer while a small tail stays on its usual path");
    ch.prompt_end = 65536;
    tk(!q38fx_loan_group(&ch, 3072, 2048) && !q38fx_loan_group(&ch, 4096, 2048),
       "the final partial segment does not split a long prompt into pairs");
    ch.prompt_end = 32768;
    ch.prefetch_gbs = 12.;
    tk(!q38fx_prompt_stage_loan(&ch), "a slower link does not acquire a new prompt loan");
    tk(!q38fx_loan_group(&ch, 3072, 2048) && !q38fx_loan_group(&ch, 4096, 2048),
       "a slower link cannot borrow for a short fixed split");
    ch.prompt_end = saved_end;
    ch.prefetch_gbs = 50.; ch.pool_stride = 144u << 10;
    tk(q38fx_full_stage_pair(&ch) && !q38fx_prompt_stage_loan(&ch),
       "a bank that already supports a full pair keeps its original allocation");
    tk(!q38fx_loan_group(&ch, 3072, 2048) && !q38fx_loan_group(&ch, 4096, 2048),
       "a full pair keeps its original buffer for short prompts");
    ch.ar_n = 128;
    tk(!q38fx_loan_fifo(&ch, 2048, 4096), "a permanent bank leaves pair routing alone");
    ch.dm_stage_saved = ch.dm_stage;
    const int fifo_built = ch.dm_fifo_built;
    ch.dm_fifo_built = 0;
    tk(!q38fx_loan_fifo(&ch, 2048, 4096), "the transfer plan must be available before using the loan FIFO");
    ch.dm_fifo_built = 1;
    tk(q38fx_loan_fifo(&ch, 2048, 4096) && q38fx_loan_fifo(&ch, 2048, 3072) &&
       !q38fx_loan_fifo(&ch, 2048, 2048) && !q38fx_loan_fifo(&ch, 2048, 4097),
       "an isolated pair can use both chunks of a complete fixed-weight loan");
    ch.dm_stage_saved = NULL; ch.dm_fifo_built = fifo_built;
    ch.fixed_table = NULL; ch.pool_stride = stride;
    tk(q38fx_split_fifo(&ch, 2048, 4096) && !q38fx_split_fifo(&ch, 2048, 6144) &&
       !q38fx_split_fifo(&ch, 1024, 2048), "the split FIFO only targets a pair of full groups");
    ch.promo_partial = 1;
    tk(!q38fx_split_fifo(&ch, 2048, 4096), "a partial pool retains its own routing path");
    ch.promo_partial = 0;
    setenv("COLI_CUDA_CHAIN_ROUTEGATE", "1", 1);
    tk(!q38fx_split_fifo(&ch, 2048, 4096), "explicit routing keeps priority over the split FIFO");
    unsetenv("COLI_CUDA_CHAIN_ROUTEGATE");
    ch.ar_n = Q38_KEYS / 8;
    tk(!q38fx_split_fifo(&ch, 2048, 4096), "a larger cache keeps its original staging plan");
    const size_t real_stride = ch.pool_stride;
    ch.pool_stride = 128u << 10;
    tk(q38fx_split_fifo(&ch, 2048, 4096), "a fast link can serve two chunks from a full stage");
    ch.prefetch_gbs = 12.;
    tk(!q38fx_split_fifo(&ch, 2048, 4096), "a slow link keeps its original path for a larger cache");
    ch.prefetch_gbs = 50.; ch.pool_stride = SIZE_MAX;
    tk(!q38fx_full_stage_pair(&ch), "overflow excludes the full staging option");
    ch.pool_stride = real_stride;
    ch.ar_n = 0;
    ch.ar_scratch_active = 1;
    ch.dm_stage_down = cc_slice(ch.ar_view, 0, stride);
    ch.stage_dirty = 0; ch.dm_rg_built = ch.prefill_stage_valid = 1;
    q38fx_arena_scratch_release(&ch, &m);
    tk(!ch.dm_stage_down && ch.dm_stage == old && ch.stage_dirty && !ch.dm_rg_built &&
       !ch.prefill_stage_valid && fake_chain_dev_bytes == with_stage,
       "returning the down bank invalidates its addresses without releasing the original stage");
    ch.pool_stride = SIZE_MAX;
    tk(!q38fx_prompt_stage_loan(&ch), "an overflowing layer size cannot trigger a loan");
    ch.pool_stride = stride;
    setenv("COLI_CUDA_STAGE_EXTRA_MB", "0", 1);
    tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 8) && !ch.dm_stage_saved && ch.dm_stage == old,
       "an explicit staging request is preserved");
    q38fx_arena_scratch_release(&ch, &m);
    unsetenv("COLI_CUDA_STAGE_EXTRA_MB");
    ch.ar_pinned = ch.ar_bytes - (2u << 20);
    tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 8) && !ch.dm_stage_saved &&
       ch.ar_floor >= ch.ar_pinned && ch.dm_stage == old,
       "a tight tail never displaces a device-only expert");
    q38fx_arena_scratch_release(&ch, &m);
    ch.ar_pinned = 2 * stride; seg = 128;
    const size_t old_limit = ch.ar_perm_lo;
    ch.ar_perm_lo = ch.ar_floor = ch.ar_bytes / 3 + (1u << 20);
    tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 8) && !ch.dm_stage_saved && seg == 128,
       "refusing a stage loan restores the original segment length");
    q38fx_arena_scratch_release(&ch, &m);
    ch.ar_perm_lo = ch.ar_floor = ch.ar_bytes / 3 + 6 * stride;
    seg = 24;
    tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 8) && ch.dm_stage_saved == old &&
       ch.dm_stage_size < stride * ch.dm_stage_cap && ch.dm_stage_size > 5 * stride &&
       ch.ar_floor >= ch.ar_pinned && ch.ar_floor >= ch.ar_bytes / 3,
       "a short group uses an aligned partial stage without crossing the expert floor");
    q38fx_arena_scratch_release(&ch, &m);
    ch.ar_perm_lo = ch.ar_floor = ch.ar_bytes / 3 + 8 * stride + (450u << 10);
    seg = 128;
    tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 8) && seg == 128 && ch.dm_stage_saved == old &&
       ch.dec_stage == old && ch.ar_hid_loan && ch.dm_hid && cc_ptr(ch.dm_hid) == cc_ptr(old) &&
       cc_bytes(ch.dm_hid) <= cc_bytes(old) && ch.dm_stage_size == stride * ch.dm_stage_cap &&
       ch.ar_floor >= ch.ar_pinned && fake_chain_dev_bytes == with_stage,
       "grouped intermediate can take the idle stage without another device allocation");
    q38fx_arena_scratch_release(&ch, &m);
    tk(ch.dm_stage == old && !ch.dm_hid && !ch.ar_hid_loan && !ch.dm_stage_saved &&
       fake_chain_dev_bytes == with_stage, "return views on the old and new staging buffers together");
    /* Expose enough memory for scratch but not the final staging
     * descriptor. The old buffer must be given back on this path. */
    const size_t view_bytes = ch.ar_view->bytes;
    ch.ar_view->bytes = ch.ar_perm_lo - stride * ch.dm_stage_cap;
    seg = 128;
    tk(!q38fx_arena_scratch_borrow(&ch, &m, &seg, 8) &&
       !ch.ar_scratch_active && !ch.ar_hid_loan && !ch.dm_stage_saved &&
       ch.dm_stage == old && ch.dec_stage == old && !ch.dm_hid &&
       ch.ar_floor == ch.ar_perm_lo && fake_chain_dev_bytes == with_stage,
       "a failed replacement cannot leave the old stage bound as hidden scratch");
    ch.ar_view->bytes = view_bytes;
    ch.pd_stg = 1;
    seg = 128;
    tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 8) && ch.dm_hid && cc_ptr(ch.dm_hid) != cc_ptr(old),
       "an active decode staging binding excludes the recycled buffer");
    q38fx_arena_scratch_release(&ch, &m);
    ch.pd_stg = 0;
    const int base_width = m.c.hc_width;
    m.c.hc_width = 262144; ch.pool_stride = (size_t)4 << 20;
    ch.ar_perm_lo = ch.ar_floor = ch.ar_bytes / 3 + ((size_t)65 << 20);
    seg = 56;
    tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 8) &&
       seg == 32 && ch.dm_stage_saved == old && ch.dm_stage_size == (32u << 20) &&
       ch.ar_floor >= ch.ar_bytes / 3 && ch.ar_floor >= ch.ar_pinned,
       "a seven-chunk tail fits the full stage with four chunks together");
    q38fx_arena_scratch_release(&ch, &m);
    m.c.hc_width = base_width; ch.pool_stride = stride;
    ch.ar_perm_lo = ch.ar_floor = old_limit;
    seg = 128;
    tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 8) && ch.dm_stage_saved == old &&
       ch.dec_stage == old && ch.dm_stage != old && ch.dm_stage_size == stride * ch.dm_stage_cap &&
       ch.ar_floor >= ch.ar_pinned && ch.stage_dirty && fake_chain_dev_bytes == with_stage,
       "prompt staging uses only view descriptors, leaving decode untouched");
    const uintptr_t base = (uintptr_t)cc_ptr(ch.ar_view);
    const uintptr_t dst = (uintptr_t)cc_ptr(ch.dm_stage);
    tk(dst >= base + ch.ar_scratch_lo && dst + ch.dm_stage_size == base + ch.ar_perm_lo &&
       (uintptr_t)cc_ptr(ch.mg_w) + cc_bytes(ch.mg_w) <= dst &&
       (uintptr_t)cc_ptr(ch.hyper_all) + cc_bytes(ch.hyper_all) <= dst,
       "prompt staging follows the last scratch allocation and ends at the permanent boundary");
    ch.dm_rg_built = ch.prefill_stage_valid = 1;
    ch.dm_stage_rg = cc_slice(ch.dm_stage, 0, 1024);
    ch.stage_dirty = 0;
    q38fx_arena_scratch_release(&ch, &m);
    q38fx_arena_scratch_release(&ch, &m);
    tk(!ch.dm_stage_saved && ch.dm_stage == old && ch.dec_stage == old &&
       ch.dm_stage_size == cc_bytes(old) && ch.ar_floor == ch.ar_perm_lo && !ch.ar_scratch_active &&
       !ch.dm_stage_rg && !ch.dm_rg_built && !ch.prefill_stage_valid && ch.stage_dirty,
       "release returns all slots to decode and invalidates addresses from the previous prompt");
    {
        const ColiCudaChainOps saved = fake_chain_table;
        fake_chain_table.moe_cols = fake_cols_decline;
        const int n = 12 * 2048;
        ch.dm_fmt = 100;
        ch.pool_stride = stride = (size_t)8 << 20;
        ch.dm_stage_size = (size_t)n * m.c.hidden * 4;
        CcBuf *bank = ch.dm_stage = ch.dec_stage = cc_buf(ch.dm_stage_size, CC_DEV);
        const size_t held = fake_chain_dev_bytes;
        seg = n;
        tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == n &&
           ch.ar_input_rows == n && ch.dm_stage_saved == bank && cc_ptr(ch.mg_x) == cc_ptr(bank) &&
           cc_ptr(ch.dm_hid) != cc_ptr(bank) && cc_bytes(ch.dm_stage) == ch.pool_stride * ch.dm_stage_cap &&
           q38fx_moe_group_rows(&ch, &m, 0, n, 2048) == n && fake_chain_dev_bytes == held,
           "a larger group can keep one complete layer and all its inputs without a new allocation");
        q38fx_arena_scratch_release(&ch, &m);
        tk(!ch.ar_input_rows && !ch.mg_x && ch.dm_stage == bank && q38fx_moe_group_max_for(&ch) == 16384,
           "returning the input view restores the prior group limit and decode bank");
        {
            const size_t saved_pin = ch.ar_pinned;
            ch.dm_stage = ch.dec_stage = old;
            ch.dm_stage_size = cc_bytes(old);
            ch.pool_stride = stride = (size_t)7 << 20;
            seg = n;
            tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == n &&
               ch.ar_input_rows == n && ch.dm_stage_saved == old && ch.dec_stage == old &&
               cc_ptr(ch.mg_x) != cc_ptr(old) && cc_bytes(ch.dm_stage) == stride * ch.dm_stage_cap &&
               (uintptr_t)cc_ptr(ch.mg_w) + cc_bytes(ch.mg_w) <= (uintptr_t)cc_ptr(ch.dm_stage) &&
               q38fx_moe_group_rows(&ch, &m, 0, n, 2048) == n && fake_chain_dev_bytes == held,
               "a small decode bank leaves the full input and transfer stage in the arena");
            const size_t both = ch.ar_scratch_lo;
            q38fx_arena_scratch_release(&ch, &m);
            ch.ar_pinned = both + 256;
            seg = n;
            tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && !ch.ar_input_rows &&
               ch.ar_floor >= ch.ar_pinned && ch.dm_stage_saved == old &&
               ch.dm_stage_size == stride * ch.dm_stage_cap && fake_chain_dev_bytes == held,
               "a group that would displace a staged weight keeps the original routing limit");
            q38fx_arena_scratch_release(&ch, &m);
            ch.ar_pinned = saved_pin;
            ch.dm_stage = ch.dec_stage = bank;
            ch.dm_stage_size = cc_bytes(bank);
            ch.pool_stride = stride = (size_t)8 << 20;
        }
        ch.kv_shared = 0;
        seg = n;
        tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == n &&
           ch.ar_input_rows == n && !ch.dm_stage_saved && ch.dm_stage == bank &&
           cc_ptr(ch.mg_x) != cc_ptr(bank) && q38fx_moe_group_rows(&ch, &m, 0, n, 2048) == n &&
           fake_chain_dev_bytes == held, "a split pool with device KV can route a complete segment in the arena");
        const size_t joined_floor = ch.ar_floor, pinned_floor = ch.ar_pinned;
        q38fx_arena_scratch_release(&ch, &m);
        ch.ar_pinned = joined_floor + 256;
        seg = n;
        tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == n &&
           !ch.ar_input_rows && q38fx_moe_group_max_for(&ch) == 16384 &&
           ch.ar_floor >= ch.ar_pinned && ch.dm_stage == bank && fake_chain_dev_bytes == held,
           "less usable arena space restores the original split groups without shortening the segment");
        q38fx_arena_scratch_release(&ch, &m);
        ch.ar_pinned = pinned_floor;
        ch.prefetch_gbs = 12.;
        seg = n;
        tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && !ch.ar_input_rows,
           "device KV retains the original group limit on a slower link");
        q38fx_arena_scratch_release(&ch, &m);
        ch.kv_shared = 1;
        ch.prefetch_gbs = 12.;
        seg = n;
        tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && !ch.ar_input_rows && cc_ptr(ch.mg_x) != cc_ptr(bank),
           "a slower link keeps its original group plan");
        q38fx_arena_scratch_release(&ch, &m);
        ch.prefetch_gbs = 50.;
        ch.ar_perm_lo = ch.ar_floor = ch.ar_bytes - (16u << 20);
        seg = n;
        tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && !ch.ar_input_rows &&
           cc_ptr(ch.mg_x) != cc_ptr(bank) && ch.ar_floor >= ch.ar_pinned && fake_chain_dev_bytes == held,
           "a larger input group cannot consume the bytes reserved for weights");
        q38fx_arena_scratch_release(&ch, &m);
        {
            const Cfg base = m.c;
            const size_t end = ch.ar_perm_lo, pinned = ch.ar_pinned;
            m.c.hidden = 512; m.c.hc_width = 1024; m.c.hc_count = 2;
            m.c.topk = 1; m.c.inter = 64;
            ch.pool_stride = (size_t)10 << 20;
            ch.dm_stage_size = (size_t)24 << 20;
            CcBuf *idle = ch.dm_stage = ch.dec_stage = cc_buf(ch.dm_stage_size, CC_DEV);
            const size_t bytes = fake_chain_dev_bytes;
            const int six = 6 * 2048;
            const size_t layer = ch.pool_stride * ch.dm_stage_cap;
            const size_t scratch = (size_t)six * (1024 + 2 * 512 + 2 + 2) * sizeof(float);
            ch.ar_perm_lo = ch.ar_floor = ch.ar_bytes;
            ch.ar_pinned = ch.ar_perm_lo - layer - scratch;
            seg = 32768;
            tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == six &&
               ch.ar_floor == ch.ar_pinned && ch.dm_stage_size == layer && ch.dm_stage_saved == idle &&
               ch.ar_hid_loan && cc_ptr(ch.dm_hid) == cc_ptr(idle) && cc_bytes(ch.dm_hid) <= cc_bytes(idle) &&
               q38fx_group_cols(&ch, &m, six) == 384 && q38fx_moe_group_rows(&ch, &m, 0, six, 2048) == six &&
               (char *)cc_ptr(ch.mg_w) + cc_bytes(ch.mg_w) == cc_ptr(ch.dm_stage) && fake_chain_dev_bytes == bytes,
               "six chunks and a full layer fit exactly with the intermediate in the idle bank");
            q38fx_arena_scratch_release(&ch, &m);
            tk(!ch.ar_min_cols && !ch.dm_hid && !ch.dm_stage_saved && ch.dm_stage == idle && ch.dec_stage == idle,
               "the narrow slice and temporary views end before the next request");
            for (int j = 0; j < 3; j++) {
                if (!j) ch.ar_pinned += 256;
                if (j == 1) ch.prefetch_gbs = 12.;
                if (j == 2) setenv("COLI_CUDA_Q38_GROUP_FIT", "0", 1);
                seg = 32768;
                tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == 8192 &&
                   !ch.ar_min_cols && ch.dm_stage_size == layer && ch.ar_floor >= ch.ar_pinned &&
                   fake_chain_dev_bytes == bytes, "a smaller arena, a slow link or an opt-out retains four chunks");
                q38fx_arena_scratch_release(&ch, &m);
                if (!j) ch.ar_pinned -= 256;
                if (j == 1) ch.prefetch_gbs = 50.;
                if (j == 2) unsetenv("COLI_CUDA_Q38_GROUP_FIT");
            }
            const int eight = 8 * 2048;
            m.c.hc_width = 512; m.c.hc_count = 1;
            ch.ar_pinned = ch.ar_perm_lo - layer - (size_t)eight * (512 + 2 * 512 + 1 + 2) * sizeof(float);
            seg = 32768;
            tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == eight &&
               ch.ar_floor == ch.ar_pinned && ch.dm_stage_size == layer && ch.dm_stage_saved == idle &&
               ch.ar_min_cols == 128 && cc_ptr(ch.dm_hid) == cc_ptr(idle) &&
               q38fx_group_cols(&ch, &m, eight) == 256 && q38fx_moe_group_rows(&ch, &m, 0, eight, 2048) == eight &&
               (char *)cc_ptr(ch.mg_w) + cc_bytes(ch.mg_w) == cc_ptr(ch.dm_stage) && fake_chain_dev_bytes == bytes,
               "eight chunks can use a wider slice within the original idle bank");
            q38fx_arena_scratch_release(&ch, &m);
            CcBuf *narrow = cc_slice(idle, 0, (size_t)16 << 20);
            ch.dm_stage = ch.dec_stage = narrow;
            ch.dm_stage_size = cc_bytes(narrow);
            seg = 32768;
            tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == eight &&
               ch.ar_min_cols == 128 && q38fx_group_cols(&ch, &m, eight) == 128 &&
               ch.dm_stage_saved == narrow && cc_bytes(ch.dm_hid) <= cc_bytes(narrow) &&
               ch.ar_floor == ch.ar_pinned && fake_chain_dev_bytes == bytes,
               "a smaller idle bank still holds eight chunks at the minimum stripe width");
            q38fx_arena_scratch_release(&ch, &m);
            cc_free(narrow);
            ch.dm_stage = ch.dec_stage = idle;
            ch.dm_stage_size = cc_bytes(idle);
            seg = 32768 - 128;
            tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == eight &&
               ch.ar_min_cols == 128 && ch.dm_stage_size == layer && ch.ar_floor == ch.ar_pinned &&
               q38fx_moe_group_rows(&ch, &m, eight, 2 * eight - 128, 2048) == eight - 128 &&
               fake_chain_dev_bytes == bytes,
               "a short final tile fits two balanced groups without a third layer fetch");
            q38fx_arena_scratch_release(&ch, &m);
            ch.ar_pinned += 256;
            seg = 32768;
            tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == six &&
               ch.ar_min_cols == 384 && ch.dm_stage_size == layer && ch.ar_floor >= ch.ar_pinned,
               "one block less space for weights selects six chunks and a wider slice");
            q38fx_arena_scratch_release(&ch, &m);
            {
                const size_t old_stride = ch.pool_stride;
                const int old_cap = ch.dm_stage_cap;
                const size_t pin = ch.ar_pinned;
                ch.pool_stride = (size_t)512 << 10;
                ch.dm_stage_cap = (int)(layer / ch.pool_stride);
                ch.ar_pinned = pin - 256 + layer / 8;
                seg = eight;
                tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == eight &&
                   ch.ar_floor == ch.ar_pinned && ch.dm_stage_size == layer - layer / 8 &&
                   ch.ar_min_cols == 128 && ch.dm_stage_saved == idle &&
                   (char *)cc_ptr(ch.mg_w) + cc_bytes(ch.mg_w) == cc_ptr(ch.dm_stage) &&
                   fake_chain_dev_bytes == bytes,
                   "a large partial bank keeps eight chunks at the pair coverage boundary");
                q38fx_arena_scratch_release(&ch, &m);
                tk(ch.dm_stage == idle && ch.dm_stage_size == cc_bytes(idle) && !ch.ar_min_cols &&
                   ch.ar_floor == ch.ar_perm_lo, "the next request regains its untrimmed bank");
                ch.ar_pinned += 256;
                seg = eight;
                tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == six &&
                   ch.dm_stage_size == layer && ch.ar_floor >= ch.ar_pinned,
                   "below the coverage boundary prefer a smaller group with a complete layer");
                q38fx_arena_scratch_release(&ch, &m);
                ch.ar_pinned = pin;
                ch.pool_stride = old_stride;
                ch.dm_stage_cap = old_cap;
            }
            cc_free(idle);
            ch.ar_perm_lo = ch.ar_floor = end; ch.ar_pinned = pinned;
            ch.dm_stage = ch.dec_stage = bank; ch.dm_stage_size = cc_bytes(bank);
            ch.pool_stride = stride;
            m.c = base;
        }
        {
            const Cfg base = m.c;
            const size_t end = ch.ar_perm_lo, pinned = ch.ar_pinned;
            m.c.hidden = 512; m.c.hc_width = 512; m.c.hc_count = 1;
            m.c.topk = 1; m.c.inter = 64;
            const int count = 9 * 2048;
            ch.dm_stage_size = (size_t)count * m.c.hidden * sizeof(float);
            CcBuf *idle = ch.dm_stage = ch.dec_stage = cc_buf(ch.dm_stage_size, CC_DEV);
            const size_t bytes = fake_chain_dev_bytes;
            const size_t layer = ch.pool_stride * ch.dm_stage_cap;
            const size_t scratch = (size_t)count * (512 + 512 + 1 + 2) * sizeof(float);
            const size_t wide = q38fx_pad256(cc_moe_hid_floats(count, 1, 512, 64, m.c.experts) * 4);
            ch.ar_perm_lo = ch.ar_floor = ch.ar_bytes;
            ch.ar_pinned = ch.ar_perm_lo - layer - scratch - wide;
            for (int j = 0; j < 2; j++) {
                seg = count;
                tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == count &&
                   ch.ar_input_rows == count && ch.dm_stage_size == layer && ch.dm_stage_saved == idle &&
                   cc_ptr(ch.mg_x) == cc_ptr(idle) && ch.ar_floor >= ch.ar_pinned &&
                   q38fx_group_cols(&ch, &m, count) == (j ? 256 : 512) &&
                   q38fx_moe_group_rows(&ch, &m, 0, count, 2048) == count && fake_chain_dev_bytes == bytes,
                   "the down slice uses spare bytes only after a complete layer and the inputs fit");
                q38fx_arena_scratch_release(&ch, &m);
                ch.ar_pinned += 256;
            }
            cc_free(idle);
            ch.ar_perm_lo = ch.ar_floor = end; ch.ar_pinned = pinned;
            ch.dm_stage = ch.dec_stage = bank; ch.dm_stage_size = cc_bytes(bank);
            m.c = base;
        }
        const size_t chunk = (size_t)2048 * m.c.hc_width * 4;
        ch.hyper = cc_buf(chunk, CC_DEV);
        CcBuf hid = {.bytes = cc_moe_hid_floats(6144, m.c.topk, 384, m.c.inter, m.c.experts) * 4};
        ch.dm_hid = &hid;
        ch.ar_pinned = ch.ar_perm_lo - 3 * chunk + 256;
        tk(!q38fx_backed_outputs(&ch, &m, 2048, 8192) && !ch.mg_y && !ch.hyper_all,
           "three chunks must fit above the last device-only expert");
        ch.ar_pinned = ch.ar_perm_lo - 4 * chunk;
        tk(!q38fx_backed_outputs(&ch, &m, 2048, 8192), "a fourth chunk without staging pressure retains the original planner");
        ch.ar_pinned = ch.ar_perm_lo - 3 * chunk;
        hid.bytes -= 4;
        tk(!q38fx_backed_outputs(&ch, &m, 2048, 8192), "the three-chunk plan needs a complete output slice");
        hid.bytes += 4;
        seg = 32768;
        tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == 6144 &&
           ch.ar_output_rows == seg && ch.ar_floor == ch.ar_pinned && ch.dm_stage == bank &&
           cc_ptr(ch.mg_y) == cc_ptr(ch.hyper) && cc_bytes(ch.hyper_all) == 3 * chunk &&
           cc_ptr(ch.hyper_all) == (char *)cc_ptr(ch.ar_view) + ch.ar_pinned &&
           fake_chain_dev_bytes == held + chunk, "three chunks borrow only backed bytes and keep all staging");
        q38fx_arena_scratch_release(&ch, &m);
        tk(!ch.ar_output_rows && !ch.mg_y && !ch.hyper_all && ch.dm_stage == bank && ch.dm_hid == &hid,
           "the next request regains its ordinary buffers and group width");
        uint8_t pool[8];
        memset(pool, 2, sizeof pool);
        m.c.layers = 1;
        ch.own = 1;
        ch.dm_res = pool;
        {
            const int built = ch.dm_fifo_built;
            const size_t size = hid.bytes;
            const size_t wide = cc_moe_hid_floats(8192, m.c.topk, 128, m.c.inter, m.c.experts) * 4;
            if (wide > hid.bytes) hid.bytes = wide;
            memset(pool, 1, sizeof pool);
            ch.dm_fifo_built = 1;
            ch.ar_pinned = ch.ar_perm_lo - 5 * chunk + 256;
            tk(q38fx_backed_outputs(&ch, &m, 2048, 32768) &&
               ch.ar_output_rows == 4 * 2048 && ch.ar_min_cols == 128 &&
               cc_ptr(ch.mg_y) == cc_ptr(ch.hyper) && ch.ar_floor >= ch.ar_pinned &&
               ch.dm_stage == bank && fake_chain_dev_bytes == held + chunk,
               "a narrow remainder with little mapped traffic keeps a complete routed group");
            q38fx_arena_scratch_release(&ch, &m);
            tk(!ch.mg_y && !ch.hyper_all && ch.ar_floor == ch.ar_perm_lo,
               "return the group without moving fixed slots or keeping an output view");
            ch.ar_pinned -= 256;
            tk(!q38fx_backed_outputs(&ch, &m, 2048, 32768),
               "room for the four inputs keeps the ordinary scratch planner");
            ch.dm_fifo_built = built;
            memset(pool, 2, sizeof pool);
            hid.bytes = size;
        }
        {
            const size_t top = ch.ar_perm_lo;
            const size_t in = (size_t)8 * 2048 * m.c.hidden * sizeof(float);
            ch.ar_perm_lo = ch.ar_floor = ch.ar_bytes;
            ch.ar_pinned = ch.ar_perm_lo - 8 * chunk;
            const size_t original_stride = ch.pool_stride;
            ch.pool_stride = ch.dm_stage_size / (size_t)ch.dm_stage_cap;
            tk(!q38fx_backed_outputs(&ch, &m, 2048, 32768),
               "a bank covering the pair keeps its wider grouping");
            ch.pool_stride = original_stride;
            ch.fixed_table = &fixed;
            tk(!q38fx_backed_outputs(&ch, &m, 2048, 32768),
               "fixed weights retain their existing staging plan at the eight-chunk boundary");
            ch.fixed_table = NULL;
            memset(pool, 1, sizeof pool);
            tk(!q38fx_backed_outputs(&ch, &m, 2048, 32768) && !ch.hyper_all && !ch.mg_y,
               "a small mapped share does not displace resident experts");
            memset(pool, 2, sizeof pool);
            const int resident = ch.init_ar_n;
            ch.init_ar_n = Q38_KEYS / 8;
            tk(!q38fx_backed_outputs(&ch, &m, 2048, 4096), "larger resident sets keep their ordinary pair");
            ch.init_ar_n--;
            for (int n = 3072; n <= 4096; n += 1024) {
                tk(q38fx_backed_outputs(&ch, &m, 2048, n) && ch.ar_output_rows == 4096 &&
                   ch.ar_floor == ch.ar_pinned && ch.dm_stage == bank &&
                   cc_bytes(ch.hyper_all) == 2 * chunk && cc_bytes(ch.lm_gu_tail) == 6 * chunk &&
                   cc_ptr(ch.mg_y) == cc_ptr(ch.hyper) && fake_chain_dev_bytes == held + chunk,
                   "a high-pressure pair shares its output and keeps the remaining gate/up area");
                q38fx_arena_scratch_release(&ch, &m);
            }
            ch.init_ar_n = resident;
            tk(q38fx_backed_outputs(&ch, &m, 2048, 32768) && ch.ar_output_rows == 8192 &&
               cc_bytes(ch.hyper_all) == 4 * chunk && cc_bytes(ch.lm_gu_tail) == 4 * chunk &&
               ch.ar_floor == ch.ar_pinned && ch.dm_stage == bank && fake_chain_dev_bytes == held + chunk,
               "eight residuals alone do not cover the routed inputs of a mapped group");
            q38fx_arena_scratch_release(&ch, &m);
            ch.ar_pinned -= in;
            tk(q38fx_backed_outputs(&ch, &m, 2048, 32768) && ch.ar_output_rows == 8192 &&
               cc_bytes(ch.lm_gu_tail) == 4 * chunk + in,
               "a single row matrix cannot hold both the routed inputs and outputs");
            q38fx_arena_scratch_release(&ch, &m);
            ch.ar_pinned -= in - 256;
            tk(q38fx_backed_outputs(&ch, &m, 2048, 32768) && ch.ar_output_rows == 8192 &&
               ch.ar_floor >= ch.ar_pinned, "one missing output block keeps the staged output plan");
            q38fx_arena_scratch_release(&ch, &m);
            ch.ar_pinned -= 256;
            tk(!q38fx_backed_outputs(&ch, &m, 2048, 32768) && !ch.hyper_all && !ch.lm_gu_tail &&
               !ch.mg_y && ch.ar_floor == ch.ar_perm_lo, "a complete eight-chunk input and output keeps the ordinary planner");
            ch.ar_perm_lo = ch.ar_floor = top;
        }
        ch.ar_pinned = ch.ar_perm_lo - 5 * chunk;
        setenv("COLI_CUDA_Q38_PHASE_STAGE", "0", 1);
        tk(!q38fx_backed_outputs(&ch, &m, 2048, 8192), "disabling two-pass staging preserves the down bank");
        unsetenv("COLI_CUDA_Q38_PHASE_STAGE");
        seg = 32768;
        tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == 8192 &&
           ch.ar_output_rows == seg && ch.ar_floor == ch.ar_pinned && ch.dm_stage == bank &&
           cc_ptr(ch.mg_y) == cc_ptr(ch.hyper) && cc_bytes(ch.hyper_all) == 4 * chunk &&
           cc_bytes(ch.lm_gu_tail) == chunk &&
           cc_ptr(ch.lm_gu_tail) == (char *)cc_ptr(ch.hyper_all) + 4 * chunk &&
           (char *)cc_ptr(ch.lm_gu_tail) + chunk == (char *)cc_ptr(ch.ar_view) + ch.ar_perm_lo &&
           fake_chain_dev_bytes == held + chunk, "four chunks leave a disjoint gate/up tail above the pinned experts");
        q38fx_arena_scratch_release(&ch, &m);
        tk(!ch.ar_output_rows && !ch.lm_gu_tail && ch.ar_floor == ch.ar_perm_lo,
           "ending the group restores the full arena and releases its tail view");
        {
            const size_t pin = ch.ar_pinned, limit = ch.ar_perm_lo;
            const int count = ch.pool_n;
            ch.pool_n = Q38_KEYS;
            ch.ar_pinned = 0;
            ch.ar_floor = ch.ar_perm_lo = ch.ar_bytes / 3 + 5 * chunk - 256;
            tk(!q38fx_backed_outputs(&ch, &m, 2048, 8192) && !ch.hyper_all && !ch.mg_x && !ch.mg_y,
               "the full pool needs room for residuals and inputs above the decode floor");
            ch.ar_floor = ch.ar_perm_lo += 256;
            ch.placement.active = 1;
            tk(!q38fx_backed_outputs(&ch, &m, 2048, 8192), "an active placement keeps its input and staging tables");
            ch.placement.active = 0;
            ch.prefetch_gbs = 12.;
            tk(!q38fx_backed_outputs(&ch, &m, 2048, 8192), "a slow connection keeps its ordinary full-pool groups");
            ch.prefetch_gbs = 50.;
            seg = 16384;
            tk(q38fx_arena_scratch_borrow(&ch, &m, &seg, 2048) && seg == 8192 &&
               ch.ar_input_rows == seg && ch.ar_output_rows == seg && ch.ar_min_cols == 128 &&
               !ch.lm_gu_tail && ch.ar_floor == ch.ar_bytes / 3 && ch.dm_stage == bank &&
               cc_ptr(ch.mg_y) == cc_ptr(ch.hyper) && cc_bytes(ch.mg_x) == chunk &&
               cc_ptr(ch.mg_x) == (char *)cc_ptr(ch.hyper_all) + 4 * chunk &&
               (char *)cc_ptr(ch.mg_x) + chunk == (char *)cc_ptr(ch.ar_view) + ch.ar_perm_lo &&
               fake_chain_dev_bytes == held + chunk, "full-pool groups keep the bank and use disjoint activation slices");
            q38fx_arena_scratch_release(&ch, &m);
            tk(!ch.ar_input_rows && !ch.ar_output_rows && !ch.mg_x && !ch.mg_y &&
               !ch.hyper_all && !ch.ar_min_cols && ch.ar_floor == ch.ar_perm_lo && ch.dm_stage == bank,
               "releasing a full-pool group restores the original widths and ownership");
            tk(!q38fx_backed_outputs(&ch, &m, 2048, 2048),
               "one chunk keeps the single-pass output buffer");
            for (int n = 2049; n <= 6145; n += 2048) {
                const int rounded = (n / 2048 + 1) * 2048;
                tk(q38fx_backed_outputs(&ch, &m, 2048, n) &&
                   ch.ar_input_rows == rounded && ch.ar_output_rows == rounded &&
                   cc_bytes(ch.hyper_all) == (size_t)rounded * m.c.hc_width * 4 &&
                   cc_bytes(ch.mg_x) == (size_t)rounded * m.c.hidden * 4,
                   "an incomplete group reserves only its live chunks");
                q38fx_arena_scratch_release(&ch, &m);
            }
            ch.ar_floor = ch.ar_perm_lo = limit;
            ch.ar_pinned = pin;
            ch.pool_n = count;
        }
        ch.dm_res = NULL;
        const size_t previous_stride = ch.pool_stride;
        ch.pool_stride = ch.dm_stage_size / (size_t)ch.dm_stage_cap;
        ch.fixed_batch = 1;
        tk(!q38fx_backed_outputs(&ch, &m, 2048, 8192), "partial-layer batches retain their own grouping");
        ch.fixed_batch = 0;
        ch.prefetch_gbs = 12.;
        tk(!q38fx_backed_outputs(&ch, &m, 2048, 8192), "a slow link keeps its ordinary staging");
        ch.prefetch_gbs = 50.;
        tk(q38fx_backed_outputs(&ch, &m, 2048, 8192) && ch.ar_output_rows == 8192 &&
           ch.ar_min_cols == 128 && !ch.lm_gu_tail && ch.dm_stage == bank &&
           cc_ptr(ch.mg_y) == cc_ptr(ch.hyper) && ch.ar_floor == ch.ar_perm_lo - 4 * chunk &&
           fake_chain_dev_bytes == held + chunk, "four chunks use a full bank before its table is rebuilt");
        q38fx_arena_scratch_release(&ch, &m);
        tk(!ch.ar_min_cols && !ch.ar_output_rows && !ch.mg_y && ch.ar_floor == ch.ar_perm_lo,
           "ending a full staged group returns its borrowed output and width");
        ch.pool_stride = previous_stride;
        ch.own = 0;
        ch.dm_hid = NULL;
        cc_free(ch.hyper);
        cc_free(bank);
        fake_chain_table = saved;
    }
    cc_free(old); cc_free(ch.ar_view);
    tk(before == fake_chain_dev_bytes, "the transient staging view owns no device memory");
}
static void test_prompt_stage_refill(void) {
    const size_t before = fake_chain_dev_bytes;
    const int old_on = G.on, old_nl = G.nl, old_wfmt = G.wfmt;
    int *old_g = G_gtg, *old_d = G_gtd;
    int formats[Q38_LAYERS], cls[Q38_LAYERS] = {0};
    size_t u[Q38_LAYERS], d[Q38_LAYERS];
    Q38FlashChain ch = {0};
    Model m = {0};
    Q38Fill fill = {0};
    m.c.hidden = m.c.inter = 128; m.c.layers = Q38_LAYERS;
    m.c.topk = 10; m.c.experts = Q38_EXPERTS;
    G.on = 1; G.nl = Q38_LAYERS; G.wfmt = QT_GGUF; G_gtg = G_gtd = formats;
    const size_t matrix = 128 * (size_t)gq_row_bytes(GQ_Q8_0, 128), stride = 3 * matrix;
    for (int i = 0; i < Q38_LAYERS; ++i) {
        formats[i] = GQ_Q8_0; u[i] = matrix; d[i] = 2 * matrix;
    }
    int32_t owner[] = {0, -1, -1}; uint8_t busy[] = {0,0,0}, rc[] = {0,0,0};
    size_t off[] = {0, stride, 2 * stride};
    CcBuf *pool[] = {cc_buf(stride, CC_DOWN)};
    ch.pool_buf = pool; ch.pool_per = ch.pool_n = 1; ch.pool_stride = stride;
    ch.slru.ready = 1; ch.slru.nk = Q38_KEYS; ch.slru.turn_pre_rows = 256;
    ch.slru.pre = calloc(Q38_KEYS, sizeof(*ch.slru.pre));
    ch.slru.sort_buf = calloc(Q38_KEYS, sizeof(*ch.slru.sort_buf));
    ch.vslot = calloc(Q38_KEYS, sizeof(*ch.vslot));
    ch.dm_res = calloc(Q38_KEYS, 1); ch.pool_of = calloc(Q38_KEYS, sizeof(*ch.pool_of));
    ch.ar_view = cc_buf(stride * 3, CC_DEV); ch.ar_base = cc_ptr(ch.ar_view);
    ch.ar_scratch_active = 1; ch.ar_n = 3; ch.ar_ncls = 1; ch.ar_soff = off;
    ch.ar_lcls = cls; ch.ar_rcls = rc; ch.ar_lou = u; ch.ar_lod = d; ch.ar_csl[0] = stride;
    ch.ar_scratch_lo = stride; ch.ar_perm_lo = stride * 2; ch.prefetch_gbs = 50.;
    ch.owner = owner; ch.busy = busy;
    ch.slru.pre[1] = 64; ch.vslot[1] = -1; ch.dm_res[1] = 2;
    memset(ch.ar_base, 0x16, 3 * stride); memset(cc_ptr(pool[0]), 0x5c, stride);
    tk(q38fx_fill_slots(&ch, &m, &fill, ch.ar_view, stride-1, 2*stride, 1024) && !fill.used &&
       q38fx_fill_slots(&ch, &m, &fill, ch.ar_view, stride, 2*stride+1, 1024) && !fill.used,
       "refill rejects both sides of the actual scratch interval");
    ch.dm_stage_saved = ch.ar_view;
    tk(q38fx_fill_slots(&ch, &m, &fill, ch.ar_view, stride, 2*stride, 2) &&
       !fill.used && ch.ar_base[stride] == 0x16,
       "a small cache leaves slots free when the final copy budget is below one expert");
    tk(q38fx_fill_slots(&ch, &m, &fill, ch.ar_view, stride, 2*stride, 3) &&
       fill.used == 1 && fill.picks[0].slot == 1 && fill.picks[0].key == 1 &&
       cc_host_up_done(fill.ticket) && !memcmp(ch.ar_base+stride, cc_ptr(pool[0]), stride) &&
       ch.ar_base[stride-1] == 0x16 && ch.ar_base[2*stride] == 0x16 && owner[1] == -1,
       "without a placement prior only the backed hot row lands, with ownership still unpublished");
    free(ch.slru.pre); free(ch.slru.sort_buf); free(ch.vslot); free(ch.dm_res); free(ch.pool_of);
    cc_free(ch.ar_view); cc_free(pool[0]);
    G.on = old_on; G.nl = old_nl; G.wfmt = old_wfmt; G_gtg = old_g; G_gtd = old_d;
    tk(before == fake_chain_dev_bytes, "the refill uses no persistent device storage");
}


static int kv_registers, kv_decline, kv_planes, kv_generic;
static CcBuf *kv_host_buffer(size_t bytes, int kind) {
    if (kind == CC_KV_PLANE) {
        ++kv_planes;
        if (kv_generic) return NULL;
        kind = CC_DOWN;
    }
    if (kind == CC_POOL) {
        ++kv_registers;
        if (kv_decline) return NULL;
        kind = CC_DOWN;
    }
    return fcc_buf(bytes, kind);
}
static void test_kv_pages(void) {
    CcBuf *(*normal)(size_t, int) = fake_chain_table.buf;
    fake_chain_table.buf = kv_host_buffer;
    int use = 0;
    kv_registers = kv_decline = 0;
    CcBuf *a = q38fx_mapped_plane(4096, &use);
    tk(a && !kv_registers && a->kind == CC_DOWN, "the ordinary allocation policy skips registration");
    use = 1;
    CcBuf *b = q38fx_mapped_plane(4096, &use);
    tk(b && kv_registers == 1 && use && b->kind == CC_DOWN, "a registered KV plane is a mapped download buffer");
    kv_decline = 1;
    CcBuf *c = q38fx_mapped_plane(4096, &use);
    CcBuf *d = q38fx_mapped_plane(8192, &use);
    tk(c && d && !use && kv_registers == 2 && c->kind == CC_DOWN && d->kind == CC_DOWN,
       "registration failure retries the same plane and uses ordinary buffers for the rest");
    cc_free(a); cc_free(b); cc_free(c); cc_free(d);
    Q38FlashChain ch = {0};
    kv_registers = kv_decline = 0;
    ch.n_attn = 2; ch.kv_plane = 4096; ch.kv_index = 2048; ch.kv_want = 6;
    for (int i = 0; i < 3; ++i) q38fx_kv_build_plane(&ch);
    tk(ch.kv_made == 3 && q38fx_kv_missing(&ch, 20480) == 10240 &&
       q38fx_kv_missing(&ch, 20481) == 20481,
       "count only matching reserved planes in the host memory budget");
    kv_decline = 1;
    q38fx_kv_build_plane(&ch);
    q38fx_kv_build_plane(&ch);
    tk(ch.kv_made == 3 && !ch.kv_want && kv_registers == 4,
       "a refused registration stops preparation without losing completed planes");
    use = 1;
    CcBuf *old = ch.kv_build[2];
    CcBuf *idx = q38fx_kv_take_plane(&ch, 2, 2048, &use);
    tk(idx && idx == old && !ch.kv_build[2] && kv_registers == 4 && use,
       "the mirror takes ownership of an exact-size index plane once");
    CcBuf *miss = q38fx_kv_take_plane(&ch, 0, 8192, &use);
    tk(miss && ch.kv_build[0] && cc_bytes(miss) == 8192 && !use && kv_registers == 5,
       "a different size takes the normal allocation path");
    q38fx_kv_stop_build(&ch);
    q38fx_kv_stop_build(&ch);
    tk(!ch.kv_made && !ch.kv_build[0] && !ch.kv_build[1] && cc_bytes(idx) == 2048 &&
       q38fx_kv_missing(&ch, 20480) == 20480, "cancellation releases only unclaimed host pages");
    cc_free(idx); cc_free(miss);
    kv_registers = kv_decline = 0;
    ch.kv_plane = 4096; ch.kv_index = 2048; ch.kv_want = 6;
    for (int i = 0; i < 9; ++i) q38fx_kv_build_plane(&ch);
    tk(kv_registers == 6 && !q38fx_kv_missing(&ch, 20480), "a complete reservation is bounded by the layer count");
    q38fx_kv_window_free(&ch);
    tk(!ch.kv_made && !ch.kv_want && !ch.kv_build[5], "chain teardown drops unfinished preparations");
    kv_registers = kv_planes = kv_generic = 0;
    ch.kv_plane = (size_t)16 << 20;
    ch.kv_want = 2;
    q38fx_kv_build_plane(&ch);
    tk(ch.kv_made == 1 && kv_planes == 1 && !kv_registers && ch.kv_build[0]->kind == CC_DOWN,
       "a large future KV plane can be populated during registration");
    kv_generic = 1;
    q38fx_kv_build_plane(&ch);
    tk(ch.kv_made == 2 && kv_planes == 2 && kv_registers == 1 &&
       cc_bytes(ch.kv_build[1]) == ch.kv_plane && ch.kv_build[1]->kind == CC_DOWN,
       "declining the optional mapping retries the same size in the ordinary pool");
    q38fx_kv_stop_build(&ch);
    fake_chain_table.buf = normal;
}
static int fake_kv_cache(CcBuf *wk, CcBuf *wv, CcBuf *k, CcBuf *v, CcBuf *sel, const CcAttn *p,
                         CcBuf *tags, int layer, int span) { return 1; }
static void test_shared_kv(void) {
    const size_t arena = (size_t)2 << 30;
    tk(q38fx_compact_fits(arena + 800, 900, 800, arena + 110., 100., 160.) &&
       !q38fx_compact_fits(arena + 800, 900, 800, arena + 111., 100., 160.) &&
       !q38fx_compact_fits(arena + 799, 900, 800, 100., 100., 160.) &&
       !q38fx_compact_fits(arena + 800, 800, 800, 100., 100., 160.) &&
       !q38fx_compact_fits(100, 900, 800, 100., 100., 160.),
       "compact prefill requires a real saving, a backed arena and sufficient combined memory");
    const int saved_kv16 = g_q38_kv16;
    const size_t before = fake_chain_dev_bytes, limit = fake_chain_dev_cap, room = fake_free_bytes;
    enum { CAP = 4353, PLANE = CAP * 1024, IDX = CAP * 512, POOL = (CAP / 4 + 1) * 512 };
    Q38FlashChain ch = {0};
    Model m = {0};
    uint8_t attn[] = {0, 1};
    int rows[3] = {0}, blocks[3] = {0}, synced[3] = {0};
    Q38Kv *k[] = {NULL, calloc(1, PLANE)}, *v[] = {NULL, calloc(1, PLANE)}; float *ik[] = {NULL, calloc(1, IDX)};
    CcBuf *kc[3] = {0}, *vc[3] = {0}, *idx[3] = {0}, *pk[3] = {0};
    m.flash_chain = &ch; m.c.layers = 2; m.c.is_attn = attn; m.c.kv_heads = 2; m.c.head_dim = 256;
    m.c.idx_dim = 128; m.c.idx_ratio = 4;
    m.kv_cap = CAP; g_q38_kv16 = 1; m.K = k; m.V = v; m.IK = ik;
    ch.kc = kc; ch.vc = vc; ch.ik = idx; ch.pk = pk; ch.kv_valid = rows; ch.pk_valid = blocks;
    ch.kv_host_synced = synced; ch.ok = ch.q38_auto = ch.kvh = ch.n_attn = 1;
    ch.ar_bytes = 4 * PLANE; ch.ar_view = cc_buf(256, CC_DEV);
    ch.pool_n = Q38_KEYS;
    tk(q38fx_small_full_pool(&ch), "a small arena can lend slots if every expert is backed on the host");
    ch.promo_partial = 1;
    tk(!q38fx_small_full_pool(&ch), "a partial promotion table cannot offer a small full pool");
    ch.promo_partial = 0;
    ch.ar_bytes = (size_t)2 << 30;
    tk(!q38fx_small_full_pool(&ch), "ordinary arenas retain the existing mirror growth policy");
    ch.ar_bytes = 4 * PLANE;
    ch.pool_n = 0;
    tk(!q38fx_small_full_pool(&ch), "small unbacked slots cannot be used for KV growth");
    ch.ar_pinned = ch.ar_bytes - (2 * PLANE + IDX + POOL);
    Q38Kv *original = k[1];
    tk(!q38fx_share_serve_kv(&ch, &m), "prefer a device bank that fits the backed tail exactly");
    ch.ar_pinned++;
    m.kv_len = 1;
    tk(!q38fx_share_serve_kv(&ch, &m), "never replace live host rows");
    m.kv_len = 0; g_q38_kv16 = 0;
    tk(!q38fx_share_serve_kv(&ch, &m), "leave unlike host and device KV formats separate");
    g_q38_kv16 = 1;
    fake_free_bytes = 2 * PLANE + POOL;
    tk(!q38fx_share_serve_kv(&ch, &m), "preserve graph headroom outside the loan");
    fake_free_bytes = 2ull << 30;
    fake_chain_dev_cap = fake_chain_dev_bytes + 2 * PLANE;
    tk(!q38fx_share_serve_kv(&ch, &m) && !ch.kv_shared && !ch.kv_window_k && !kc[1] && k[1] == original &&
       fake_chain_dev_bytes == before + 256, "a refused pooled-key allocation returns all new pages and preserves the host");
    fake_chain_dev_cap = limit;
    tk(q38fx_share_serve_kv(&ch, &m) && ch.kv_shared && ch.cap == CAP && !kc[0] &&
       k[1] == cc_ptr(kc[1]) && v[1] == cc_ptr(vc[1]) && ik[1] == cc_ptr(idx[1]) && cc_bytes(pk[1]) == POOL,
       "map the host cache once without changing the half-word or index strides");
    ((uint16_t *)k[1])[PLANE/2-1] = 0x7d09;
    ik[1][IDX/4-1] = -3.25f;
    tk(q38fx_push_kv(&ch, &m, 1, CAP) && q38fx_mirror_need(&ch, &m, CAP) && !q38fx_mirror_need(&ch, &m, CAP+1) &&
       ((uint16_t *)cc_ptr(kc[1]))[PLANE/2-1] == 0x7d09, "the last position survives host resume without a self-copy");
    q38fx_sync_kv(&m, CAP);
    q38fx_mirror_free(&ch, &m.c);
    tk(ch.kv_shared && !pk[1] && !ch.kv_window_k && ik[1][IDX/4-1] == -3.25f &&
       ((uint16_t *)k[1])[PLANE/2-1] == 0x7d09, "the CPU keeps the only KV copy after CUDA fallback");
    q38fx_release_serve_kv(&m);
    q38fx_release_serve_kv(&m);
    cc_free(ch.ar_view);
    tk(!ch.kv_shared && !k[1] && !v[1] && !ik[1] && !kc[1] && !idx[1] &&
       fake_chain_dev_bytes == before, "serve shutdown releases every shared allocation exactly once");
    fake_free_bytes = room;
    g_q38_kv16 = saved_kv16;
}
static void test_kv_loan(void) {
    const int saved_kv16 = g_q38_kv16;
    const size_t held = fake_chain_dev_bytes;
    {
        Q38FlashChain plan = {0};
        Cfg c = {0};
        c.hidden = 2560; c.hc_width = 10240; c.hc_count = 4;
        c.topk = 10; c.inter = 640; c.experts = 512;
        const size_t mib = 1u << 20;
        plan.ar_bytes = plan.ar_perm_lo = plan.ar_pinned = 12 * 1024 * mib;
        plan.pool_stride = 2 * mib;
        size_t full = q38fx_loan_size(&plan, &c, 32768, 2048, 900 * mib, 90 * mib, 60);
        size_t half = q38fx_loan_size(&plan, &c, 32768, 2048, 900 * mib, 55 * mib, 60);
        tk(full > half && half > 900 * mib && full <= 60 * 88 * mib && half <= 60 * 53 * mib,
           "as the context grows, lend a smaller whole group within the available host rows");
        tk(!q38fx_loan_size(&plan, &c, 32768, 2048, 900 * mib, 3 * mib, 60),
           "late segments keep the ordinary layout when the suffix is too small");
        {
            /* The estimate treats the movable end as empty. In a warm
             * cache these slots need to be saved like every other one. */
            Q38FlashChain warm = plan;
            warm.ar_pinned -= 720 * mib;
            const size_t tail = 64 * mib, stage = 900 * mib;
            Q38KvLoan occupied = {0};
            occupied.count = 60;
            const size_t need = q38fx_loan_size(&warm, &c, 32768, 2048, stage, tail, occupied.count);
            tk(need == full && need > tail * occupied.count && half < tail * occupied.count,
               "a warm suffix can overflow even with a valid initial estimate");
            const int count = (int)((need + warm.pool_stride - 1) / warm.pool_stride);
            occupied.slots = calloc(count, sizeof *occupied.slots);
            occupied.used = count;
            for (int j = 0; j < count; ++j) {
                occupied.slots[j].off = warm.ar_perm_lo - (size_t)(count - j) * warm.pool_stride;
                occupied.slots[j].bytes = warm.pool_stride;
            }
            const size_t floor = q38fx_loan_layout(&occupied, &warm, &c, 32768, 2048, stage, tail, need);
            const int keep = (int)((half + warm.pool_stride - 1) / warm.pool_stride);
            tk(floor == warm.ar_perm_lo - (size_t)keep * warm.pool_stride &&
               occupied.used == keep && occupied.count == (keep + 31) / 32,
               "retry the smaller group and retain its whole boundary slot");
            int intact = 1;
            for (int j = 0; j < occupied.used; ++j) {
                const Q38LoanSlot *s = &occupied.slots[j];
                const Q38LoanSpan *p = &occupied.spans[s->span];
                intact &= s->span == j / 32 && s->off >= p->from &&
                          s->off + s->bytes <= p->from + p->bytes && p->bytes <= tail;
            }
            tk(intact, "a retry resets every span before laying out its slots");
            free(occupied.slots);
        }
        plan.prefetch_gbs = 50.;
        plan.dm_stage_cap = 512;
        plan.dm_stage_size = 512 * plan.pool_stride;
        {
            const ColiCudaChainOps saved = fake_chain_table;
            fake_chain_table.size = sizeof fake_chain_table;
            fake_chain_table.device_capability = portable_capability;
            plan.dev = 3;
            plan.prompt_end = 32768;
            tk(q38fx_loan_group(&plan, 8192, 2048) && q38fx_loan_group(&plan, 12288, 2048) &&
               q38fx_loan_group(&plan, 32768, 2048),
               "a fast Ada split can use future KV space within the first segment");
            tk(!q38fx_loan_group(&plan, 6144, 2048) && !q38fx_loan_group(&plan, 8193, 2048) &&
               !q38fx_loan_group(&plan, 34816, 2048) && !q38fx_loan_group(&plan, 8192, 1024),
               "only complete groups of four through sixteen standard chunks qualify");
            plan.dev = 0;
            tk(!q38fx_loan_group(&plan, 16384, 2048), "other devices keep their short-prompt policy");
            plan.prompt_end = 65536;
            tk(q38fx_loan_group(&plan, 16384, 2048) && !q38fx_loan_group(&plan, 8192, 2048),
               "the original long-prompt threshold still applies");
            plan.prompt_end = 32768;
            plan.dev = 3;
            plan.prefetch_gbs = 12.;
            tk(!q38fx_loan_group(&plan, 8192, 2048), "keep the standard plan on a slow link");
            plan.prefetch_gbs = 50.;
            plan.dm_stage_size /= 2;
            tk(!q38fx_loan_group(&plan, 8192, 2048), "a partial stage needs its existing transfer space");
            CcExpert fixed = {0};
            plan.fixed_table = &fixed;
            tk(q38fx_loan_size(&plan, &c, 4096, 2048, 900 * mib, 90 * mib, 60) > 900 * mib &&
               !q38fx_loan_size(&plan, &c, 4096, 2048, 900 * mib, 3 * mib, 60),
               "a fixed split must fit the whole pair and its layer in the available KV suffix");
            plan.prefetch_gbs = 12.;
            tk(!q38fx_loan_size(&plan, &c, 4096, 2048, 900 * mib, 90 * mib, 60),
               "a wider fixed bank keeps its pair policy when the link is slow");
            plan.prefetch_gbs = 50.;
            plan.fixed_table = NULL;
            plan.fixed_batch = 1;
            plan.dev = 0;
            tk(q38fx_loan_group(&plan, 8192, 2048) && q38fx_loan_group(&plan, 8193, 2048) &&
               q38fx_loan_group(&plan, 32767, 2048) && !q38fx_loan_group(&plan, 32769, 2048) &&
               q38fx_loan_group(&plan, 8191, 2048) && !q38fx_loan_group(&plan, 16384, 1024),
               "a fast fixed-expert bank can cover an incomplete final chunk");
            tk(q38fx_loan_group(&plan, 4096, 2048) && !q38fx_loan_group(&plan, 4095, 2048) &&
               q38fx_loan_size(&plan, &c, 4096, 2048, 900 * mib, 90 * mib, 60) > 900 * mib &&
               !q38fx_loan_size(&plan, &c, 4096, 2048, 900 * mib, 3 * mib, 60),
               "a pair requires two full chunks and sufficient unused mapped space");
            plan.prefetch_gbs = 12.;
            tk(!q38fx_loan_group(&plan, 8193, 2048), "an incomplete loan must pay for its copies on the link");
            plan.prefetch_gbs = 50.;
            plan.prompt_end = 65536;
            tk(!q38fx_loan_group(&plan, 8193, 2048), "multi-segment prompts retain their loan policy");
            tk(q38fx_loan_group(&plan, 8192, 2048) && !q38fx_loan_group(&plan, 4096, 2048),
               "a long fixed-bank prompt can use four complete chunks without splitting into pairs");
            /* The same 32K span leaves another 12 MiB per head when
             * only the first 8K rows are committed. */
            tk(!q38fx_loan_size(&plan, &c, 32768, 2048, 900 * mib, 20 * mib, 60) &&
               !q38fx_loan_size(&plan, &c, 16384, 2048, 900 * mib, 28 * mib, 60) &&
               q38fx_loan_size(&plan, &c, 8192, 2048, 900 * mib, 32 * mib, 60) > 900 * mib,
               "only shorten a fixed-bank segment for a complete layer, never for scratch alone");
            plan.prefetch_gbs = 12.;
            tk(!q38fx_loan_group(&plan, 8192, 2048), "a slow link keeps the long segment intact");
            plan.prefetch_gbs = 50.;
            plan.prompt_end = 32768;
            plan.fixed_batch = 0;
            plan.dm_stage_size *= 2;
            fake_chain_table = saved;
        }
        tk(q38fx_loan_size(&plan, &c, 32768, 2048, 0, 90 * mib, 60) == full - 900 * mib,
           "a complete transfer stage needs only the group workspace from the arena");
        plan.prefetch_gbs = 12.;
        tk(!q38fx_loan_size(&plan, &c, 32768, 2048, 0, 90 * mib, 60),
           "a slow link keeps its direct group layout");
        plan.prefetch_gbs = 50.;
        plan.dm_stage_size = 64 * plan.pool_stride;
        tk(!q38fx_loan_size(&plan, &c, 32768, 2048, 0, 90 * mib, 60),
           "a partial stage cannot be treated as a full layer");
        plan.ar_pinned -= full;
        tk(!q38fx_loan_size(&plan, &c, 32768, 2048, 900 * mib, 90 * mib, 60),
           "an arena with enough free slots never moves weights");
        /* Four chunks fit even though no additional stage can fit. */
        const size_t scratch = 8192u * (10240 + 2 * 2560 + 4 + 2 * 10) * sizeof(float) +
                               q38fx_pad256(cc_moe_hid_floats(8192, 10, 512, 640, 512) * sizeof(float));
        plan.ar_perm_lo = plan.ar_pinned = plan.ar_bytes / 3 + 900 * mib;
        tk(q38fx_loan_size(&plan, &c, 32768, 2048, 900 * mib, 90 * mib, 60) == scratch &&
           scratch < 900 * mib,
           "a loan that cannot fit a layer can still cover all four chunks of activations");
        plan.ar_perm_lo = plan.ar_pinned = plan.ar_bytes / 3 + scratch;
        tk(q38fx_loan_size(&plan, &c, 32768, 2048, 900 * mib, 17 * mib, 60) == scratch &&
           !q38fx_loan_size(&plan, &c, 32768, 2048, 900 * mib, 16 * mib, 60),
           "activation loans are bounded by the usable host suffix after packing");
        plan.ar_perm_lo -= 256;
        plan.ar_pinned = plan.ar_perm_lo;
        tk(!q38fx_loan_size(&plan, &c, 32768, 2048, 900 * mib, 90 * mib, 60),
           "a loan cannot consume the resident floor");
        /* An eight-chunk group fits only if the hidden activations
         * borrow the original transfer bank. Test both boundaries. */
        CcBuf old = {0};
        const size_t inputs = 16384u * (10240 + 2 * 2560 + 4 + 2 * 10) * sizeof(float);
        const size_t bank = q38fx_pad256(cc_moe_hid_floats(16384, 10, 128, 640, 512) * sizeof(float));
        const size_t layer = 1400 * mib;
        plan.dm_stage = plan.dec_stage = &old;
        plan.dm_stage_size = old.bytes = bank;
        plan.ar_perm_lo = plan.ar_pinned = plan.ar_bytes / 3 + inputs + layer;
        tk(q38fx_loan_size(&plan, &c, 32768, 2048, layer, 50 * mib, 60) == inputs + layer,
           "count the idle bank only once when it can cover eight chunks");
        plan.dm_stage_size = old.bytes = bank - 256;
        tk(q38fx_loan_size(&plan, &c, 32768, 2048, layer, 50 * mib, 60) == scratch + layer,
           "a smaller bank falls back to four chunks with separate scratch");
        plan.dm_stage_size = old.bytes = bank;
        plan.pd_stg = 1;
        tk(q38fx_loan_size(&plan, &c, 32768, 2048, layer, 50 * mib, 60) == scratch + layer,
           "a live transfer must keep its buffer");
        plan.pd_stg = 0;
        plan.ar_perm_lo -= 256;
        plan.ar_pinned = plan.ar_perm_lo;
        tk(q38fx_loan_size(&plan, &c, 32768, 2048, layer, 50 * mib, 60) == scratch + layer,
           "aliasing cannot lower the resident floor");
    }
    enum { CAP = 8, ROW = 512, END = 7 };
    Q38FlashChain ch = {0};
    Model m = {0};
    Q38KvLoan loan = {0};
    uint8_t attn[] = {1};
    int rows[] = {END};
    CcBuf *k[] = {cc_buf(2 * CAP * ROW, CC_UP)}, *v[] = {cc_buf(2 * CAP * ROW, CC_UP)};
    CcBuf *idx[] = {cc_buf(CAP * ROW, CC_UP)};
    Q38Kv *hk[] = {cc_ptr(k[0])}, *hv[] = {cc_ptr(v[0])}; float *hi[] = {cc_ptr(idx[0])};
    m.c.layers = 1; m.c.is_attn = attn; m.c.kv_heads = 2; m.c.head_dim = 256;
    m.c.idx_dim = 128; m.c.idx_ratio = 4; m.c.experts = 2;
    m.K = hk; m.V = hv; m.IK = hi; m.kv_cap = CAP; m.kv_len = END; g_q38_kv16 = 1;
    ch.kc = k; ch.vc = v; ch.ik = idx; ch.kv_valid = rows;
    ch.kv_shared = ch.kvh = ch.n_attn = 1; ch.cap = CAP;
    tk(!q38fx_loan_tail(&loan, &ch, &m, CAP) && !q38fx_loan_tail(&loan, &ch, &m, END - 1),
       "a full context and a live host prefix cannot lend rows");
    rows[0] = CAP;
    tk(!q38fx_loan_tail(&loan, &ch, &m, END), "a longer device prefix cannot lend live rows");
    rows[0] = END;
    tk(q38fx_loan_tail(&loan, &ch, &m, END) == ROW && loan.count == 5 &&
       loan.spans[0].off == END * ROW && loan.spans[1].off == (CAP + END) * ROW &&
       loan.spans[2].buf == v[0] && loan.spans[4].buf == idx[0],
       "each KV head and the raw index have separate suffix bounds");

    Q38LoanSlot slots[] = {{0, ROW, 0, 0, 0}, {ROW, ROW, 1, 1, 0}};
    Q38KvLoan narrow = loan;
    narrow.slots = slots; narrow.used = 2; narrow.count = 1;
    int full = 0;
    tk(!q38fx_loan_pack(&narrow, ROW, &full) && full, "the last expert cannot cross a head boundary");
    slots[1].off = slots[0].off;
    tk(!q38fx_loan_pack(&narrow, 2 * ROW, &full) && !full, "overlap is not a capacity failure");
    slots[0].off = ROW; slots[1].off = 0;
    loan.used = 2;
    loan.slots = malloc(sizeof slots);
    memcpy(loan.slots, slots, sizeof slots);
    tk(q38fx_loan_pack(&loan, ROW, &full) && !full && loan.count == 2, "pack both experts into distinct free rows");

    ch.ar_view = cc_buf(2 * ROW, CC_DEV); ch.ar_base = cc_ptr(ch.ar_view);
    ch.ar_slot = ROW; ch.ar_off_u = 128; ch.ar_off_d = 256;
    unsigned char pattern[2 * ROW];
    for (size_t j = 0; j < sizeof pattern; ++j) pattern[j] = (unsigned char)(j * 17 + j / ROW);
    memcpy(ch.ar_base, pattern, sizeof pattern);
    memset(hk[0], 0x5C, 2 * CAP * ROW);
    tk(q38fx_loan_copy(&ch, &loan, 0), "copy complete slots to the reserved host rows");
    int intact = 1;
    for (int h = 0; h < 2; ++h) for (int j = 0; j < END * ROW; ++j)
        intact &= ((unsigned char *)hk[0])[h * CAP * ROW + j] == 0x5C;
    tk(intact && !memcmp((char *)hk[0] + END * ROW, pattern + ROW, ROW) &&
       !memcmp((char *)hk[0] + (CAP + END) * ROW, pattern, ROW),
       "both live prefixes are intact and both backup rows are exact");

    /* A STOP after scratch has already overwritten the whole loan. */
    int32_t of[2] = {-1, -1}, change[2] = {0};
    uint8_t res[] = {2, 2};
    CcExpert host[2] = {0};
    CcBuf *pool[] = {v[0]};
    loan.buf = pool; loan.of = of; loan.floor = 2 * ROW; loan.pinned = ROW;
    loan.nb = 1; loan.n = 1;
    ch.pool_buf = calloc(3, sizeof *ch.pool_buf); ch.pool_of = calloc(2, sizeof *ch.pool_of);
    ch.pool_bi = calloc(3, sizeof *ch.pool_bi); ch.pool_bo = calloc(3, sizeof *ch.pool_bo);
    ch.chg = change; ch.dm_res = res; ch.dm_host = host;
    ch.dm_tab = cc_buf(sizeof host, CC_DEV); ch.dm_rg_built = ch.prefill_stage_valid = 1;
    memset(ch.ar_base, 0xDE, sizeof pattern);
    tk(q38fx_loan_close(&ch, &m, &loan) && q38fx_loan_close(&ch, &m, &loan) &&
       !memcmp(ch.ar_base, pattern, sizeof pattern) && ch.pool_buf == pool && ch.pool_of == of &&
       ch.pool_n == 1 && ch.pool_nb == 1 && ch.ar_pinned == ROW && ch.ar_floor == 2 * ROW &&
       res[0] == 1 && res[1] == 1 && host[0].g == ch.ar_base && host[1].g == ch.ar_base + ROW &&
       !memcmp(cc_ptr(ch.dm_tab), host, sizeof host) && ch.stage_dirty && !ch.dm_rg_built &&
       !ch.prefill_stage_valid && !loan.slots && !loan.buf, "cancel restores owners, bytes and tables exactly once");
    cc_free(ch.ar_view); cc_free(ch.dm_tab); cc_free(k[0]); cc_free(v[0]); cc_free(idx[0]);
    tk(fake_chain_dev_bytes == held, "the KV loan leaves no additional device allocations");
    g_q38_kv16 = saved_kv16;
}
static void test_kv_trade(void) {
    const size_t h = 2u << 28;
    tk(!q38fx_kv_trade(100, 50, h, 12.e9, 6.e9, 12, 2051, 52.) &&
       !q38fx_kv_trade(100, 100, h, 12.e9, 6.e9, 12, 2051, 52.),
       "an ordinary or mandatory mirror stays on its original path");
    tk(!q38fx_kv_trade(100, 51, h, 12.e9, 6.e9, 12, 2051, 35.) &&
       !q38fx_kv_trade(100, 51, h, 12.e9, 6.e9, 12, 2051, NAN) &&
       !q38fx_kv_trade(100, 51, h, 12.e9, 6.e9, 24, 2051, 52.),
       "the whole list must fit the measured cold transfer budget");
    tk(!q38fx_kv_trade(100, 51, h, 10.e9 + h, 6.e9, 12, 2051, 52.) &&
       q38fx_kv_trade(100, 51, h, 12.e9, 6.e9, 12, 2051, 52.),
       "the optional mirror reserves room for the embedding table and system");
}
static void test_kv_layout(void) {
    const ColiCudaChainOps saved = fake_chain_table;
    const size_t before = fake_chain_dev_bytes;
    tk(!q38fx_kv_span(2048, 2052, 1) && !q38fx_kv_span(262144, 2052, 0) &&
       !q38fx_kv_span(4096, 2052, 12), "a short window cannot cache per-layer rows");
    int ok = 1;
    for (int cap = 4097; cap < 600000; cap += 673) {
        const int slots = q38fx_kv_span(cap, 2052, 12);
        if (!slots) continue;
        ok = ok && !(slots & (slots - 1)) && slots >= 2052 &&
             512u * (2052 + 12 * slots) + 8u * 12 * slots <= (size_t)cap * 512;
    }
    tk(ok, "the selector, layer slots and metadata fit without aliasing");
    const int dense_min = 2052 + 12 * 2048 * (512 + 8) / 512;
    tk(q38fx_kv_slots(dense_min, 2052, 12, 2048) == 2048 &&
       !q38fx_kv_slots(dense_min - 1, 2052, 12, 2048) &&
       !q38fx_kv_slots(dense_min, 2052, 12, 2049) &&
       !q38fx_kv_slots(dense_min, 2052, 12, 0) &&
       !q38fx_kv_span(dense_min, 2052, 12),
       "the last partial block fits without changing the offload threshold");
    fake_chain_table.size = offsetof(ColiCudaChainOps, kv_dense);
    tk(!q38fx_dense_kv_ready(), "a backend without dense staging leaves the original planes active");
    fake_chain_table = saved;
    Q38FlashChain ch = {0};
    Cfg c = {0};
    int ordinal = 0;
    ch.n_attn = 2; ch.attn_ord = &ordinal;
    c.kv_heads = 2; c.head_dim = 256; c.idx_budget = 2048; c.idx_ratio = 4;
    ch.kv_window_k = cc_buf(16384u * 1024, CC_DEV);
    fake_chain_table.kv_cache = fake_kv_cache;
    fake_chain_table.size = offsetof(ColiCudaChainOps, kv_cache);
    q38fx_kv_cache_init(&ch, &c, 16384);
    tk(!ch.kv_tags, "an older operations table keeps ordinary selected rows");
    fake_chain_table.size = sizeof fake_chain_table;
    q38fx_kv_cache_init(&ch, &c, 16384);
    tk(ch.kv_tags && ch.kv_span == 4096 && cc_bytes(ch.kv_tags) == 2u * 4096 * 8 &&
       fake_chain_dev_bytes == before + 16384u * 1024, "metadata reuses the tail of the key plane");
    ch.kv_next = 12;
    q38fx_kv_window_free(&ch);
    tk(!ch.kv_tags && !ch.kv_next && !ch.kv_span && fake_chain_dev_bytes == before,
       "releasing the window drops the tags and their contiguous prefix");
    fake_chain_table = saved;
}
static void test_kv_prefetch(void) {
    const size_t before = fake_chain_dev_bytes;
    enum { CAP = 19, SPAN = CAP * 512, BYTES = 2 * SPAN, ROWS = 13 };
    Q38FlashChain ch = {0};
    Cfg c = {0};
    uint8_t attn[2] = {0, 1};
    int valid[2] = {0, ROWS};
    CcBuf *k[2] = {NULL, cc_buf(BYTES, CC_DOWN)}, *v[2] = {NULL, cc_buf(BYTES, CC_DOWN)};
    c.layers = c.kv_heads = 2; c.head_dim = 256; c.is_attn = attn;
    ch.kc = k; ch.vc = v; ch.cap = CAP; ch.kv_valid = valid;
    ch.kv_window_k = cc_buf(BYTES, CC_DEV); ch.kv_window_v = cc_buf(BYTES, CC_DEV);
    ch.q38_auto = ch.kv_shared = 1;
    tk(q38fx_dense_window(&ch, &c, 0, 1, 0) && q38fx_dense_window(&ch, &c, 0, 0, ROWS),
       "a recurrent layer can lend the value window when there is no prefix transfer");
    tk(!q38fx_dense_window(&ch, &c, 0, 1, ROWS) && !q38fx_dense_window(&ch, &c, 1, 0, 0),
       "the next prefix transfer and the current attention layer keep their value windows");
    attn[1] = 0;
    tk(q38fx_dense_window(&ch, &c, 0, 1, ROWS) && q38fx_dense_window(&ch, &c, 1, 1, ROWS),
       "consecutive recurrent layers can reuse the value window");
    attn[1] = 1;
    ch.kv_want = 1;
    tk(!q38fx_dense_window(&ch, &c, 0, 0, ROWS), "pending mirror setup blocks the window loan");
    ch.kv_want = 0; ch.placement.active = 1;
    tk(!q38fx_dense_window(&ch, &c, 0, 0, ROWS), "placement keeps its existing workspace");
    ch.placement.active = 0; ch.kv_shared = 0;
    tk(!q38fx_dense_window(&ch, &c, 0, 0, ROWS), "a private value plane cannot be borrowed");
    ch.q38_auto = 0;
    for (int h = 0; h < 2; ++h) {
        memset((char *)cc_ptr(k[1]) + h * SPAN, 1 + h, SPAN);
        memset((char *)cc_ptr(v[1]) + h * SPAN, 3 + h, SPAN);
    }
    g_fs_n = g_fs_fail = 0;
    tk(!q38fx_kv_prefetch(&ch, &c, 0, ROWS) && !q38fx_kv_prefetch(&ch, &c, 2, ROWS) &&
       !q38fx_kv_prefetch(&ch, &c, 1, ROWS + 1) && !q38fx_kv_prefetch(&ch, &c, 1, 0) && !g_fs_n,
       "skip empty, invalid or not yet written prefixes");
    attn[0] = 1;
    tk(!q38fx_kv_prefetch(&ch, &c, 1, ROWS) && !g_fs_n, "the current attention layer still owns the window");
    attn[0] = 0;
    int ok = q38fx_kv_prefetch(&ch, &c, 1, ROWS) == 1 && g_fs_n == 2 && cc_fetch_wait();
    for (int h = 0; h < 2 && ok; ++h) {
        char *wk = (char *)cc_ptr(ch.kv_window_k) + h * SPAN;
        char *wv = (char *)cc_ptr(ch.kv_window_v) + h * SPAN;
        ok = !memcmp(wk, (char *)cc_ptr(k[1]) + h * SPAN, ROWS * 512) &&
             !memcmp(wv, (char *)cc_ptr(v[1]) + h * SPAN, ROWS * 512) &&
             !wk[ROWS * 512] && !wv[ROWS * 512];
    }
    tk(ok, "the two planes retain head strides and stop before the new rows");
    g_fs_fail = 1;
    tk(q38fx_kv_prefetch(&ch, &c, 1, ROWS) < 0, "a failed copy cannot publish a valid window");
    g_fs_n = g_fs_fail = 0;
    q38fx_kv_window_free(&ch); cc_free(k[1]); cc_free(v[1]);
    tk(fake_chain_dev_bytes == before, "prefetch reuses the existing device window");
}
static void test_kv_window(void) {
    {
        Model m = {0};
        float sample = 0, *pool[1] = {&sample};
        int blocks = 256, released = 896;
        m.c.layers = 1; m.c.idx_ratio = 4;
        m.ikp_on = 1; m.IKP = pool; m.ikp_n = &blocks; m.ik_rel = &released;
        q38_ik_cut(&m, 0, 1000);
        tk(blocks == 250 && released == 896, "appending does not advance the released index prefix");
        q38_ik_cut(&m, 0, 513);
        tk(blocks == 128 && released == 513, "rewriting a suffix reopens its raw index pages");
        q38_ik_cut(&m, 0, 0);
        tk(!blocks && !released, "a fresh prompt can release the same raw index pages again");
    }
    const size_t before = fake_chain_dev_bytes;
    enum { CAP = 16, D = 4, HEADS = 2, SPAN = CAP * D / 2, BYTES = SPAN * HEADS * 4 };
    Cfg c = {.head_dim = D, .kv_heads = HEADS};
    Q38FlashChain ch = {0};
    CcBuf *k[2], *v[2];
    ch.kc = k; ch.vc = v; ch.cap = CAP; ch.kvh = 1;
    for (int i = 0; i < 2; i++) {
        k[i] = cc_buf(BYTES, CC_DOWN); v[i] = cc_buf(BYTES, CC_DOWN);
        for (int j = 0; j < SPAN * HEADS; j++) {
            ((uint32_t *)cc_ptr(k[i]))[j] = 0x7e008000u + 256 * i + j;
            ((uint32_t *)cc_ptr(v[i]))[j] = 0x80007e00u + 256 * i + j;
        }
    }
    ch.kv_window_k = cc_buf(BYTES, CC_DEV); ch.kv_window_v = cc_buf(BYTES, CC_DEV);
    uint32_t *wk = cc_ptr(ch.kv_window_k), *wv = cc_ptr(ch.kv_window_v);
    tk(!q38fx_window_io(&ch, Q38FX_SHORT_ROWS, BYTES, BYTES), "private KV cannot lend its working windows");
    ch.kv_shared = 1;
    tk(q38fx_window_io(&ch, Q38FX_SHORT_ROWS, BYTES, BYTES) &&
       !q38fx_window_io(&ch, 2048, BYTES, BYTES) &&
       !q38fx_window_io(&ch, Q38FX_SHORT_ROWS, BYTES + 1, BYTES) &&
       !q38fx_window_io(&ch, Q38FX_SHORT_ROWS, BYTES, BYTES + 1),
       "compact prefill checks each mapped window and leaves the wider prefetch path alone");
    ch.kv_next = 1;
    tk(!q38fx_window_io(&ch, Q38FX_SHORT_ROWS, BYTES, BYTES), "a live decode cache keeps both windows");
    ch.kv_next = 0;
    ch.verify_active = 1;
    tk(!q38fx_window_io(&ch, Q38FX_SHORT_ROWS, BYTES, BYTES), "verification cannot lend the windows");
    ch.kv_shared = ch.verify_active = 0;
    tk(cc_begin() && q38fx_kv_window_load(&ch, &c, 0, 0, 6) && cc_submit(1) &&
       wk[SPAN + 11] == 0x7e008000u + SPAN + 11 && !wk[SPAN + 12] && !wv[12],
       "prefill transfers only live rows at each KV head stride");
    ((uint32_t *)cc_ptr(k[0]))[0] = 1234;
    tk(cc_begin() && q38fx_kv_window_load(&ch, &c, 0, 6, 10) && cc_submit(1) &&
       wk[0] == 0x7e008000u && !memcmp(wv, cc_ptr(v[0]), BYTES),
       "a contiguous chunk retains its device prefix and preserves half bits");
    tk(cc_begin() && q38fx_kv_window_load(&ch, &c, 0, 3, 5) && cc_submit(1) && wk[0] == 1234,
       "rewinding a layer reloads the mapped prefix");
    tk(cc_begin() && q38fx_kv_window_load(&ch, &c, 1, 8, 8) && cc_submit(1) &&
       !memcmp(wk, cc_ptr(k[1]), BYTES) && !memcmp(wv, cc_ptr(v[1]), BYTES),
       "a layer change cannot reuse its predecessor's keys or values");
    for (int j = 0; j < SPAN * HEADS; ++j) {
        wk[j] ^= 0xa5a5a5a5u; wv[j] ^= 0x5a5a5a5au;
    }
    int sent = cc_begin() && q38fx_kv_publish(&ch, &c, 1, 8, 5) && cc_submit(1);
    for (int j = 0; j < SPAN * HEADS && sent; ++j) {
        const int live = j % SPAN >= 16 && j % SPAN < 26;
        sent = ((uint32_t *)cc_ptr(k[1]))[j] == (live ? wk[j] : (wk[j] ^ 0xa5a5a5a5u)) &&
               ((uint32_t *)cc_ptr(v[1]))[j] == (live ? wv[j] : (wv[j] ^ 0x5a5a5a5au));
    }
    tk(sent && ch.kv_window_layer == 1 && ch.kv_window_end == 13,
       "publish the new device rows to both mapped planes without changing earlier or later rows");
    q38fx_kv_window_free(&ch);
    for (int i = 0; i < 2; i++) { cc_free(k[i]); cc_free(v[i]); }
    tk(before == fake_chain_dev_bytes && !ch.kv_window_k && !ch.kv_window_v && !ch.kv_window_end,
       "release both planes and invalidate the window");
}

static void test_iq4_host(void) {
    tk(!q38_iq4_team(25, 86) && q38_iq4_team(26, 86) == 24 && q38_iq4_team(60, 80) == 28 &&
       !q38_iq4_team(19, 89) && q38_iq4_team(20, 89) == 18 && q38_iq4_team(23, 89) == 21,
       "reserve CPUs for the device and limit the width of the worker team");
    tk(!q38_iq4_price(80., 12.35, 89) && !q38_iq4_price(180., 26., 89) &&
       !q38_iq4_price(NAN, 26., 86) && !q38_iq4_price(2., INFINITY, 80),
       "reject a slow CPU, a slow bus and unknown measurements");
    tk(q38_iq4_price(60., 26., 86) == 86 && q38_iq4_price(100., 26., 80) == 115 &&
       q38_iq4_price(36., 25., 89) == 47 && q38_iq4_price(100., 26., 89) == 115 &&
       q38_iq4_window(80000000, 26., 86, 4000.) &&
       !q38_iq4_window(80000000, 26., 86, 12000.) &&
       !q38_iq4_window(40000000, 26., 86, 2000.),
       "only send CPU work when enough independent transfers remain");
#if Q38_MMA_CPU
    if (!q38_iq4_supported()) return;
    CcDownRows *job = calloc(1, sizeof *job);
    unsigned char *w = calloc(2560, 360);
    tk(job && w, "allocate IQ4_NL test rows");
    if (job && w) {
        job->fmt = 120; job->threads = 2; job->rows = 2;
        for (int j = 0; j < 2560; ++j) {
            unsigned char *p = w + j*360;
            p[0] = 1; p[1] = (j & 1) ? 128 : 0; p[2] = 0x88;
            p[19] = (j & 2) ? 128 : 0;
        }
        for (int i = 0; i < 2; ++i) {
            job->weights[i] = w;
            job->input[i][0] = i ? 0x8001 : 1;
            job->input[i][32] = 0x7bff;
        }
        const unsigned csr = _mm_getcsr();
        q38_iq4_run(job);
        int exact = 1;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2560; ++j)
                exact &= job->output[i][j] == (0x27800000u | ((unsigned)(i ^ (j & 1)) << 31));
        tk(exact, "a signed zero scale leaves the preceding half product 2^-48 intact");
        tk((_mm_getcsr() & _MM_ROUND_MASK) == (csr & _MM_ROUND_MASK), "restore worker rounding mode");
    }
    free(w); free(job);
#endif
}
static void test_sparse_history(void) {
    Q38FlashChain ch = {0};
    CcBuf storage = {0};
    ch.ar_view = ch.kv_window_k = &storage;
    ch.ar_n = Q38_KEYS / 4 - 1;
    ch.routes = 121; ch.early_routes0 = 20;
    ch.pool_reads = 71; ch.early_pool0 = 20;
    tk(!q38fx_sparse_history(&ch, 480), "a mapped window alone does not change promotion");
    ch.kv_tags = &storage;
    tk(q38fx_sparse_history(&ch, 480), "a sparse cache uses bounded history under sustained transfer pressure");
    ch.ar_n++;
    tk(!q38fx_sparse_history(&ch, 480), "larger resident sets keep their promotion policy");
    ch.ar_n--; ch.pool_reads--;
    tk(!q38fx_sparse_history(&ch, 480), "half or fewer streamed routes keep the original history");
    ch.pool_reads = 19;
    tk(!q38fx_sparse_history(&ch, 480), "a reset cannot turn into a large unsigned count");
    ch.kv_window_k = NULL; ch.pool_reads = 71;
    tk(!q38fx_sparse_history(&ch, 480), "the ordinary arena uses its existing step threshold");
}
static void test_bound_heat(void) {
    Cfg c = {0};
    c.layers = 4; c.experts = 4; c.topk = 2;
    uint32_t heat[16] = {20000, 20000, 0, 40000, 2, 2, 0, 4,
                         UINT32_MAX, UINT32_MAX, 0, 0, 0, 0, 0, 0};
    q38fx_bound_heat(heat, &c);
    const unsigned total = 4 * (4 * Q38S_WIN) * c.topk;
    tk(heat[0] == total / 4 && heat[1] == heat[0] && heat[2] == 0 && heat[3] == total / 2 &&
       !memcmp(heat, heat + 4, 4 * sizeof *heat),
       "the same route frequencies have the same weight after different prompt lengths");
    tk(heat[8] == total / 2 && heat[9] == heat[8] && !(heat[10] | heat[11]) &&
       !(heat[12] | heat[13] | heat[14] | heat[15]),
       "bounded history handles full counters and an untouched layer");
    q38fx_bound_heat(heat, &c);
    tk(heat[0] == total / 4 && heat[9] == total / 2,
       "a complete normalized history keeps its distribution");
}
static void test_early_expert(void) {
    Q38FlashChain ch = {0};
    CcBuf arena = {0};
    int32_t owner[] = {7, -1, -1, -1, -1};
    uint8_t busy[] = {0, 0, 1, 0, 0};
    ch.ar_view = &arena; ch.ar_n = 5; ch.ar_floor = 1024; ch.ar_slot = 256;
    ch.owner = owner; ch.busy = busy;
    tk(q38fx_early_headroom(&ch, 2) && !q38fx_early_headroom(&ch, 3),
       "count free slots below the floor, excluding pending promotions");
    ch.ar_floor += ch.ar_slot;
    tk(q38fx_early_headroom(&ch, 3) && !q38fx_early_headroom(&ch, 4),
       "released slots reduce the pressure expected in decode");
    tk(!q38fx_early_pressure(0, 0) && !q38fx_early_pressure(81, 20) && !q38fx_early_pressure(40, 41),
       "an empty, hot or inconsistent routing window cannot enable advance copies");
    tk(q38fx_early_pressure(80, 20) && q38fx_early_pressure(81, 21),
       "pressure uses the observed share of host routes");
    tk(q38fx_early_streamed(41, 21, 79, 10) && !q38fx_early_streamed(41, 21, 80, 10) &&
       !q38fx_early_streamed(40, 20, 79, 10) && !q38fx_early_streamed(40, 41, 79, 10),
       "returned prompt slots still predict pressure when most routes have been streamed");
    tk(!q38fx_early_streamed(40, 21, -1, 10) && !q38fx_early_streamed(40, 21, 1, 0) &&
       !q38fx_early_streamed(0, 0, 1, 10),
       "unknown capacity or an empty step cannot enable speculative copies");
    tk(q38fx_early_slot(524800, 921600, 26.) && q38fx_early_slot(627200, 921600, 26.),
       "both transfer sizes fit on the fast link");
    tk(!q38fx_early_slot(524800, 921600, 12.35) && !q38fx_early_slot(524800, 921600, NAN) &&
       !q38fx_early_slot(524800, 921601, 26.) && !q38fx_early_slot(627200, 921600, 19.),
       "skip slow links, unknown rates, padded buffers and transfers that outlast the projections");
}
static void test_fresh_turn(void) {
    Q38FlashChain ch = {0};
    Q38Prior prior = {0};
    ch.q38_auto = 1;
    ch.prefetch_gbs = 26.;
    ch.pool_n = Q38_KEYS;
    ch.ar_n = Q38_KEYS / 3;
    ch.promo_rate = 128;
    ch.placement.prior = &prior;
    ch.placement.turn_weight = .9f;
    ch.slru.had_prior_turn = 1;
    q38fx_turn_prefix(&ch, 2048, 512);
    tk(ch.slru.had_prior_turn && !ch.placement.fresh_turn && ch.placement.turn_weight == .9f, "a prefix hit keeps the conversation");
    ch.slru.decode = 1;
    q38fx_turn_prefix(&ch, 0, 512);
    tk(ch.slru.had_prior_turn && !ch.placement.fresh_turn && ch.placement.turn_weight == .9f, "a decode row never starts another turn");
    ch.slru.decode = 0;
    ch.slru.turn_pre_rows = 256;
    q38fx_turn_prefix(&ch, 0, 512);
    tk(ch.slru.had_prior_turn && !ch.placement.fresh_turn, "do not reclassify a partly processed prompt");
    ch.slru.turn_pre_rows = 0;
    ch.prefetch_gbs = 12.35;
    q38fx_turn_prefix(&ch, 0, 512);
    tk(ch.slru.had_prior_turn && !ch.placement.fresh_turn, "slower links keep the old replacement policy");
    ch.prefetch_gbs = 26.;
    ch.pool_n--;
    q38fx_turn_prefix(&ch, 0, 512);
    tk(ch.slru.had_prior_turn && !ch.placement.fresh_turn, "a partial pool keeps its replacement policy");
    ch.pool_n++;
    setenv("COLI_CUDA_CHAIN_PREFILL_D2D", "0", 1);
    q38fx_turn_prefix(&ch, 0, 512);
    tk(ch.slru.had_prior_turn && !ch.placement.fresh_turn, "explicitly disabled prompt placement stays off");
    unsetenv("COLI_CUDA_CHAIN_PREFILL_D2D");
    ch.placement.turn_weight = .9f;
    q38fx_turn_prefix(&ch, 0, 512);
    tk(ch.slru.had_prior_turn && !ch.placement.turn_weight && ch.placement.fresh_turn,
       "a fresh request can use placement without erasing the earlier turn");
    q38fx_turn_prefix(&ch, 0, 127);
    tk(!ch.placement.fresh_turn, "a short follow-up keeps useful residents");
    ch.pr_wn = 1;
    ch.pr_wroute[0] = 100;
    ch.pr_wmiss[0] = 5;
    q38fx_turn_prefix(&ch, 0, 128);
    tk(!ch.placement.fresh_turn, "preserve a set serving at least 95 percent of routes");
    ch.pr_wmiss[0] = 6;
    q38fx_turn_prefix(&ch, 0, 128);
    tk(ch.placement.fresh_turn, "a fresh prompt can adapt under pressure");
    ch.placement.turn_weight = .8f;
    q38fx_turn_prefix(&ch, 512, 512);
    tk(!ch.placement.fresh_turn && ch.placement.turn_weight == .8f,
       "a prefix hit supersedes the earlier fresh request");
}

static void test_prompt_profile(void) {
    FILE *f = tmpfile();
    tk(f != NULL, "open a scratch profile");
    if (!f) return;
    const unsigned char row[] = {0, 4, 0, 0, 255, 255, 0, 240};
    fwrite("Q38EXP1", 1, 8, f);
    for (int k = 0; k < Q38_KEYS - 1; ++k) fwrite(row, 1, 8, f);
    rewind(f);
    tk(!q38_profile_read(f), "incomplete layer is rejected");
    fseek(f, 0, SEEK_END);
    fwrite(row, 1, 8, f);
    rewind(f);
    Q38Prior *prior = q38_profile_read(f);
    tk(prior && prior[0].count == 1024 && prior[0].margin == -1.f &&
       prior[Q38_KEYS - 1].reuse[0] == 0.f && prior[Q38_KEYS - 1].reuse[1] == 1.f,
       "read full profile, signed margin and both endpoints");
    fseek(f, 8, SEEK_SET);
    fputc(1, f);
    rewind(f);
    tk(!q38_profile_read(f), "reject a usage counter over 1024");
    fseek(f, 8, SEEK_SET);
    fputc(0, f);
    fseek(f, 0, SEEK_END);
    fputc(0, f);
    rewind(f);
    tk(!q38_profile_read(f), "reject trailing bytes after the last expert");
    fclose(f);
    if (!prior) return;

    Q38FlashChain ch = {0};
    uint8_t slot_class = 0;
    int layer_class = 0;
    ch.ar_rcls = &slot_class;
    ch.ar_lcls = &layer_class;
    ch.slru.nk = Q38_KEYS;
    ch.ar_n = Q38_KEYS / 6;
    Q38FetchLimit auto_group = q38fx_prefetch_limit(&ch, 0, 0);
    tk(!auto_group.experts && !auto_group.mib && q38fx_prefetch_limit(&ch, 512, 0).experts == 24,
       "unprofiled routing keeps the ordinary transfer policy");
    ch.placement.prior = prior;
    Q38FetchLimit limit = q38fx_prefetch_limit(&ch, 0, 0);
    tk(limit.mib == 160 && !limit.experts && q38fx_prefetch_limit(&ch, 0, 34).experts == 34,
       "group bank shares a byte budget by default and respects explicit counts");
    tk(q38fx_prefetch_limit(&ch, 100, 0).mib == 28 && q38fx_prefetch_limit(&ch, 800, 0).mib == 56 &&
       q38fx_prefetch_limit(&ch, 2048, 0).mib == 84, "single-chunk transfer budget is bounded");
    tk(q38fx_median_rate(8.67, 25.8, 26.1) == 25.8 &&
       q38fx_median_rate(25.8, 8.67, 26.1) == 25.8 &&
       q38fx_median_rate(26.1, 25.8, 8.67) == 25.8, "one interrupted copy cannot skew link tuning");
    tk(q38fx_median_rate(12.3, 26., 12.4) == 12.4 && q38fx_median_rate(12., 12., 12.) == 12. &&
       !q38fx_median_rate(26., 0., 26.) && !q38fx_median_rate(NAN, 26., 26.) &&
       !q38fx_median_rate(18.9, 21., 45.),
       "an isolated peak or failed timing cannot enable fast-link tuning");
    tk(q38fx_median_rate(14., 52., 54.) == 52. &&
       q38fx_median_rate(97., 12., 96.) == 96. &&
       q38fx_median_rate(44., 45., 100.) == 45. &&
       !q38fx_median_rate(18.9, 50., 70.) && !q38fx_median_rate(52., INFINITY, 51.),
       "consistent high bandwidth survives one outlier on any generation");
#if Q38_MMA_CPU
    tk(q38_price_for_bus(97, 12.35) == 97 && q38_price_for_bus(97, 98.8) == 776 &&
       q38_price_for_bus(180, 98.8) == 1000 && q38_price_for_bus(97, 1.e300) == 1000 &&
       q38_price_for_bus(97, INFINITY) == 97 && q38_price_for_bus(97, NAN) == 97,
       "CPU work is priced against the same link with a bounded planner cost");
#endif
    const double legacy_rates[] = {0., 6.4, 12.35, 18.99, INFINITY, NAN};
    for (size_t j = 0; j < sizeof legacy_rates / sizeof *legacy_rates; ++j) {
        ch.prefetch_gbs = legacy_rates[j];
        tk(q38fx_verify_bus(&ch, 12.355) == 12.355, "fallback estimate survives a slow or unknown link");
        ch.pc_bus_gbs = 11.;
        tk(q38fx_verify_bus(&ch, 12.355) == 11., "an existing decode probe remains authoritative");
        ch.pc_bus_gbs = 0.;
        tk(q38fx_prefetch_limit(&ch, 512, 0).mib == 28 &&
           q38fx_prefetch_limit(&ch, 0, 0).mib == 160, "slow or unknown link keeps transfer budgets");
        ch.placement.turn_weight = 1.f;
        tk(q38fx_prefetch_limit(&ch, 64, 0).mib == 20 &&
           q38fx_prefetch_limit(&ch, 0, 0).mib == 128, "slow link keeps the turn policy");
        ch.placement.turn_weight = 0.f;
    }
    ch.prefetch_gbs = 19.;
    tk(q38fx_prefetch_limit(&ch, 32, 0).mib == 20 &&
       q38fx_prefetch_limit(&ch, 512, 0).mib == 71, "measured link uses a time budget");
    ch.prefetch_gbs = 52.;
    tk(q38fx_verify_bus(&ch, 12.355) == 52. &&
       q38fx_prefetch_limit(&ch, 512, 0).mib == 195 &&
       q38fx_prefetch_limit(&ch, 2048, 0).mib == 224 &&
       q38fx_prefetch_limit(&ch, 512, 37).experts == 37,
       "faster links use the real rate with the same memory and override limits");
    ch.prefetch_gbs = 26.;
    tk(q38fx_verify_bus(&ch, 12.355) == 26., "verification uses measured upload throughput");
    tk(q38fx_prefetch_limit(&ch, 512, 0).mib == 97 &&
       q38fx_prefetch_limit(&ch, 2048, 0).mib == 224 &&
       q38fx_prefetch_limit(&ch, 0, 0).mib == 224, "fast link respects the staging bank capacity");
    tk(q38fx_prefetch_limit(&ch, 512, 37).experts == 37 &&
       !q38fx_prefetch_limit(&ch, 512, 37).mib, "an explicit count overrides calibration");
    unsetenv("COLI_CUDA_CHAIN_LM_TAIL");
    unsetenv("COLI_CUDA_CHAIN_ROUTEGATE");
    unsetenv("COLI_CUDA_CHAIN_ROUTEGATE_R");
    ch.dm_fifo_built = 1;
    ch.dm_fifo_bytes = (size_t)1 << 30;
    ch.pool_n = Q38_KEYS;
    ch.ar_n = Q38_KEYS / 3;
    tk(!q38fx_group_fifo(&ch, 2048, 2048) && q38fx_group_fifo(&ch, 2048, 2049) &&
       q38fx_group_fifo(&ch, 2048, 4096) && !q38fx_group_fifo(&ch, 2048, 4097) &&
       !q38fx_group_fifo(&ch, 1024, 1500), "automatic FIFO stays within a two-chunk group");
    tk(q38fx_suffix_scores(&ch, 2048) && !q38fx_suffix_scores(&ch, 2047),
       "a long prompt can use suffix scores on a fast sparse card");
    ch.placement.turn_weight = 1.f;
    tk(!q38fx_suffix_scores(&ch, 2048), "turn history keeps precedence");
    ch.placement.turn_weight = 0.f;
    const char *overrides[] = {"COLI_CUDA_CHAIN_LM_TAIL", "COLI_CUDA_CHAIN_ROUTEGATE", "COLI_CUDA_CHAIN_ROUTEGATE_R"};
    for (int j = 0; j < 3; j++) {
        setenv(overrides[j], j ? "1" : "0", 1);
        tk(!q38fx_group_fifo(&ch, 2048, 3000), "explicit staging policy keeps precedence");
        unsetenv(overrides[j]);
    }
    if (sizeof(size_t) > 4) {
        ch.dm_fifo_bytes = (size_t)UINT64_C(40000000000);
        tk(!q38fx_group_fifo(&ch, 2048, 2049) && q38fx_group_fifo(&ch, 2048, 4000),
           "packed quant size and rows determine the transfer budget");
    }
    ch.prefetch_gbs = 12.35;
    tk(!q38fx_group_fifo(&ch, 2048, 4096) && !q38fx_suffix_scores(&ch, 4096),
       "a slower link keeps routing and placement unchanged");
    ch.prefetch_gbs = 26.;
    ch.dm_fifo_bytes = 0;
    tk(!q38fx_group_fifo(&ch, 2048, 4096), "skip FIFO when a layer spills");
    ch.pool_n = 0;
    ch.dm_fifo_built = 0;
    ch.ar_n = Q38_KEYS / 6;
    ch.placement.prior = NULL;
    tk(q38fx_prefetch_limit(&ch, 512, 0).experts == 24, "no adaptive fetch without a profile");
    ch.placement.prior = prior;
    ch.prefetch_gbs = 0.;
    ch.placement.applied = 1;
    ch.placement.margin = 1;
    q38fx_recency_init(&ch);
    Q38Recency *r = ch.placement.rank;
    tk(ch.placement.ranked && r && r->decay == .985f && fabsf(r->base[7] - .07f) < .00001f,
       "a small arena retains the generated frequency longer");
    if (r) {
        r->hits[7] = 123.f;
        ch.ar_n = Q38_KEYS / 2;
        tk(q38fx_prefetch_limit(&ch, 0, 0).mib == limit.mib && !q38fx_prefetch_limit(&ch, 0, 9).mib &&
           q38fx_prefetch_limit(&ch, 512, 0).mib == 28 && q38fx_prefetch_limit(&ch, 513, 0).mib == 56,
           "the bank budget is independent of the number of resident experts");
        q38fx_recency_init(&ch);
        tk(ch.placement.ranked && r->hits[7] == 0.f && r->decay == .96f && r->base[7] == .5f,
           "new turn clears the old scores and uses the larger arena");
        ch.placement.margin = -1;
        q38fx_recency_init(&ch);
        tk(!ch.placement.ranked, "a narrative without suffix scores uses the ordinary history");
        ch.placement.use_suffix = 1;
        q38fx_recency_init(&ch);
        tk(ch.placement.ranked && fabsf(r->base[7] - .55f) < .00001f, "suffix scores are normalized");
        ch.slru.had_prior_turn = 1;
        q38fx_recency_init(&ch);
        tk(!ch.placement.ranked, "the default keeps the conversation policy");
        uint32_t *seen = calloc(Q38_KEYS, sizeof(*seen));
        tk(seen != NULL, "allocate turn counters");
        if (seen) {
            uint16_t *visits = calloc(Q38_KEYS, sizeof(*visits));
            tk(visits != NULL, "allocate prompt histogram");
            ch.slru.pre = visits;
            ch.slru.turn_pre_rows = 1024;
            if (visits) visits[7] = 2;
            ch.slru.seen = seen;
            ch.slru.t = 24;
            ch.slru.decode = 1;
            ch.slru.had_prior_turn = 0;
            for (int k = 0; k < Q38_LAYERS * 10; k++) seen[k] = 24;
            q38fx_turn_history(&ch, Q38_KEYS, 50);
            tk(ch.placement.previous && ch.placement.turn_weight == .5f,
               "first completed answer initializes the conversation history");
            if (ch.placement.previous) {
                uint32_t *votes = ch.slru.seen;
                tk(ch.placement.previous->reuse[7] == 1.f && ch.placement.previous->reuse[1024] == 0.f &&
                   q38fx_reuse_score(&ch.placement, 1024) == .5f,
                   "the configured weight blends observations with calibrated reuse");
                tk(ch.placement.previous->demand[7] == 1.f && ch.placement.previous->demand[0] == 0.f,
                   "the prompt histogram is independent of the generated rows");
                tk(q38fx_prefetch_limit(&ch, 0, 0).mib == 128 && q38fx_prefetch_limit(&ch, 27, 0).mib == 20 &&
                   q38fx_prefetch_limit(&ch, 900, 0).mib == 50 && q38fx_prefetch_limit(&ch, 32768, 0).mib == 145 &&
                   q38fx_prefetch_limit(&ch, 900, 8).experts == 8,
                   "the warm transfer budget scales with fresh rows and honours explicit settings");
                unsetenv("COLI_CUDA_CHAIN_LM_TAIL");
                tk(q38fx_lm_tail_for(&ch, NULL) == 0, "a warm tail can use the full group path");
                setenv("COLI_CUDA_CHAIN_LM_TAIL", "600", 1);
                tk(q38fx_lm_tail_for(&ch, NULL) == 600, "explicit tail overrides the warm policy");
                unsetenv("COLI_CUDA_CHAIN_LM_TAIL");
                ch.slru.had_prior_turn = 1;
                q38fx_recency_init(&ch);
                tk(ch.placement.ranked && r->base[7] > r->base[1024],
                   "a later turn can rank residents by the earlier answer");
                memset(votes, 0, Q38_KEYS * sizeof(*votes));
                for (int k = 0; k < Q38_LAYERS * 10; k++) votes[k + 1024] = 8;
                if (visits) { visits[7] = 0; visits[1] = 2; }
                q38fx_turn_history(&ch, Q38_KEYS, 100);
                tk(q38fx_reuse_score(&ch.placement, 7) == .5f && q38fx_reuse_score(&ch.placement, 1024) == .5f,
                   "two turns of different lengths have equal influence");
                tk(ch.placement.previous->demand[7] == .35f && ch.placement.previous->demand[1] == .65f,
                   "the prompt estimate favours the most recent request");
                ch.slru.decode = 0;
                q38fx_turn_prefix(&ch, 64, 128);
                tk(ch.placement.turn_weight == 1.f, "reused KV state retains the prior estimate");
                q38fx_turn_prefix(&ch, 0, 128);
                tk(ch.placement.turn_weight == 0.f, "a cold prompt drops the preceding conversation");
                ch.slru.decode = 1;
                ch.slru.had_prior_turn = 0;
                q38fx_turn_history(&ch, Q38_KEYS, 100);
                tk(q38fx_reuse_score(&ch.placement, 7) == 0.f && q38fx_reuse_score(&ch.placement, 1024) == 1.f,
                   "reset drops earlier observations");
                q38fx_turn_history(&ch, Q38_KEYS, 0);
                tk(ch.placement.turn_weight == 0.f, "zero disables the blend");
                q38fx_turn_history(&ch, Q38_KEYS, 101);
                tk(ch.placement.turn_weight == 0.f, "out-of-range percentage rejected");
                q38fx_turn_history(&ch, Q38_KEYS - 1, 50);
                tk(ch.placement.turn_weight == 0.f, "wrong expert count rejected");
                ch.mtp_on = 1;
                q38fx_turn_history(&ch, Q38_KEYS, 50);
                tk(ch.placement.turn_weight == 0.f, "MTP retains its own policy");
                ch.mtp_on = 0;
                memset(votes, 0, Q38_KEYS * sizeof(*votes));
                q38fx_turn_history(&ch, Q38_KEYS, 50);
                tk(!ch.placement.turn_weight, "an empty answer leaves placement unchanged");
            }
            free(visits);
            free(ch.placement.previous);
            free(seen);
        }
    }
    free(r);
    free(prior);
}

/* Qwen3.8 can reuse a prompt expert only after all three matrices arrive.
 * In particular, a host down operation leaves the last matrix untouched. */
static void test_prompt_admission(void) {
    enum { GU = 256, SPAN = 3 * GU, R = 17 };
    int hdr[CC_ROWS_HEADER / 4] = {0};
    Q38FlashChain ch = {0};
    ch.dm_stage_size = CC_ROWS_HEADER + 2 * SPAN;
    ch.dm_stage = cc_buf(ch.dm_stage_size, CC_DEV);
    char *base = (char *)cc_ptr(ch.dm_stage);
    size_t off = 0, down = 0;
    hdr[0] = 2; hdr[2] = R; hdr[CC_ROWS_PLACE + R] = 1;
    tk(q38fx_place_src(&ch, NULL, ch.dm_stage, hdr, R, GU, SPAN, 0, &off, &down) &&
       off == CC_ROWS_HEADER + SPAN && down == off + 2 * GU, "last complete sorted slot at the end of staging");
    for (int batch = 1; batch <= 2; ++batch) {
        hdr[CC_ROWS_CPU + R] = batch;
        tk(!q38fx_place_src(&ch, NULL, ch.dm_stage, hdr, R, GU, SPAN, 0, &off, &down),
           "neither CPU batch leaves a complete down matrix on the card");
    }
    hdr[CC_ROWS_CPU + R] = 0; hdr[2] = R - 1;
    tk(!q38fx_place_src(&ch, NULL, ch.dm_stage, hdr, R, GU, SPAN, 0, &off, &down),
       "a stale reverse map cannot admit another expert");
    CcExpert x = {0};
    x.g = base; x.u = base + GU; x.d = base + ch.dm_stage_size - GU;
    tk(q38fx_place_src(&ch, &x, NULL, NULL, R, GU, SPAN, 1, &off, &down) &&
       off == 0 && down == ch.dm_stage_size - GU, "FIFO may place down in a different bank");
    tk(!q38fx_place_src(&ch, &x, NULL, NULL, R, GU, SPAN, 0, &off, &down),
       "a single copy cannot span two FIFO banks");
    x.d = base + ch.dm_stage_size - GU + 4;
    tk(!q38fx_place_src(&ch, &x, NULL, NULL, R, GU, SPAN, 1, &off, &down),
       "FIFO down crossing the staging boundary is rejected");
    cc_free(ch.dm_stage);

    CcBuf *pool[] = {cc_buf(2 * SPAN, CC_DOWN)};
    int32_t pool_of[] = {0, 1};
    size_t offsets[] = {0, SPAN};
    uint8_t classes[] = {0, 0};
    ch.pool_buf = pool; ch.pool_of = pool_of; ch.pool_per = 2; ch.pool_stride = SPAN;
    ch.ar_soff = offsets; ch.ar_rcls = classes; ch.ar_csl[0] = SPAN;
    ch.ar_view = cc_buf(2 * SPAN, CC_DEV);
    memset(cc_ptr(pool[0]), 0xd7, SPAN);
    memset((char *)cc_ptr(pool[0]) + SPAN, 0x7d, SPAN);
    memset(cc_ptr(ch.ar_view), 0x21, 2 * SPAN);
    Q38Move move = {0, 1, 0, 0};
    ch.placement.active = 1; ch.placement.n = 1; ch.placement.work = &move;
    tk(q38fx_place_finish(&ch, NULL, 1) && !ch.placement.active && !ch.placement.applied,
       "cancellation completes without publishing the replacement");
    unsigned char untouched[SPAN];
    memset(untouched, 0x21, sizeof untouched);
    tk(!memcmp(cc_ptr(ch.ar_view), (char *)cc_ptr(pool[0]) + SPAN, SPAN) &&
       !memcmp((char *)cc_ptr(ch.ar_view) + SPAN, untouched, SPAN), "cancellation restores only the evicted slot");
    cc_free(ch.ar_view); cc_free(pool[0]);
}

static void test_prefetch_order(void) {
    enum { E = 6, GU = 256, SPAN = 3 * GU, BANK = 3 * SPAN };
    Q38FlashChain ch = {0};
    int elig[] = {0, 1, 2, 3, 4, 5};
    uint32_t score[] = {8, 3, 10, 0, 12, 8};
    int32_t pool_of[] = {0, 1, 2, 3, 4, 5, 5, 4, 0, 3, 1, 2};
    CcBuf *pool[] = {cc_buf(E * SPAN, CC_DOWN)};
    CcExpert table[2 * E] = {0};
    int off[] = {0, E}, n[] = {1, 0};
    CcFetch req[2 * E] = {0};
    char stage[2 * BANK];
    ch.pool_buf = pool; ch.pool_of = pool_of; ch.pool_per = E; ch.pool_stride = SPAN;
    ch.dm_rg_fro = off; ch.dm_rg_frn = n; ch.dm_rg_fr = req; ch.dm_host_rg = table;
    req[0].bytes = 777;
    q38fx_sort_for_fetch(&ch, 1, E, elig, E, 3, score);
    tk(elig[0] == 2 && elig[1] == 4 && elig[2] == 0,
       "rank by predicted reuse, break ties by ID, then order by pool offset");
    q38fx_rg_entries(&ch, 1, E, elig, 3, stage, BANK, SPAN, GU, GU, 1);
    tk(n[0] == 1 && req[0].bytes == 777 && n[1] == 2 && req[E].bytes == 2 * SPAN &&
       req[E].dst == BANK && req[E+1].dst == BANK + 2 * SPAN &&
       req[E+1].src == (char *)cc_ptr(pool[0]) + 5 * SPAN,
       "coalesce adjacent weights without disturbing a different layer's requests");
    tk(table[E+4].g == stage + BANK + SPAN && table[E+4].u == stage + BANK + SPAN + GU &&
       table[E+4].d == stage + BANK + SPAN + 2 * GU && !table[E+5].g,
       "gate, up and down land in the chosen bank with no alias of a skipped expert");
    cc_free(pool[0]);
}

static void test_large_group(void) {
    {
        const Cfg c = {.hidden=2560, .hc_width=10240, .hc_count=4, .topk=10, .inter=640, .experts=512};
        const size_t arena = (size_t)4 << 30;
        const size_t usable = arena - arena / 8;
        const size_t row = (10240 + 2 * 2560 + 4 + 2 * 10) * sizeof(float);
        const size_t fit = row * 24576 + q38fx_pad256(cc_moe_hid_floats(24576, 10, 256, 640, 512) * sizeof(float));
        const size_t normal = row * 32768 + q38fx_pad256(cc_moe_hid_floats(32768, 10, 512, 640, 512) * sizeof(float));
        const size_t smaller = row * 22528 + q38fx_pad256(cc_moe_hid_floats(22528, 10, 256, 640, 512) * sizeof(float));
        tk(q38fx_window_group(&c, arena, usable - fit) == 24576 &&
           q38fx_window_group(&c, arena, usable - fit + 256) == 22528,
           "a tighter mapped window can still fit eleven chunks when twelve no longer fit");
        tk(q38fx_window_group(&c, arena, usable - smaller) == 22528 &&
           !q38fx_window_group(&c, arena, usable - smaller + 1),
           "eleven chunks keep the same resident floor and require room for every byte");
        tk(!q38fx_window_group(&c, arena, usable - normal) &&
           q38fx_window_group(&c, arena, usable - normal + 256) == 15 * 2048,
           "a full 32K pass retains the default segmentation when it fits");
        tk(!q38fx_window_group(&c, 0, 0) && !q38fx_window_group(&c, arena, arena) &&
           !q38fx_window_group(&c, arena, SIZE_MAX) && !q38fx_window_group(&c, arena, usable),
           "an oversized window cannot wrap the scratch allowance");
    }
    tk(q38fx_group_tail(65536 - 128, 65536) && q38fx_group_tail(49152 + 256, 57344),
       "a large partial segment keeps full 128-row expert tiles");
    tk(!q38fx_group_tail(65536 - 127, 65536) && !q38fx_group_tail(49152 + 128, 57344) &&
       !q38fx_group_tail(49152, 65536) && !q38fx_group_tail(49152 - 256, 65536),
       "a partial expert tile or a tiny final chunk retains the original segmentation");
    tk(!q38fx_group_tail(65536 - 128, 0) && !q38fx_group_tail(65536 - 128, 57344),
       "the terminal chunk respects the arena budget");
    tk(q38fx_group_room(120, 115, 20, 60), "the larger group leaves one third of the original arena");
    tk(!q38fx_group_room(120, 115, 21, 60) && !q38fx_group_room(120, 99, 20, 60),
       "both the next KV growth and the current floor limit the group");
    tk(!q38fx_group_room(0, 0, 0, 0) && !q38fx_group_room(120, 121, 0, 1) &&
       !q38fx_group_room(120, 110, 121, 1) && !q38fx_group_room(120, 100, 40, SIZE_MAX),
       "the arena checks reject invalid capacities before subtracting");

    Q38FlashChain ch = {0};
    CcMoe full = {0};
    full.S = Q38_GROUP_ROWS; full.K = full.i_row = full.w_row = 10;
    full.E = Q38_EXPERTS; full.D = full.x_row = full.y_row = 2560;
    full.I = 640; full.h_off = -1; full.fmt = 117; full.fmt_d = 120;
    unsetenv("COLI_CUDA_MOE_HCM");
    ch.last_only = ch.placement.active = 1;
    CcMoe x = full;
    tk(!q38fx_last_rows(&ch, 47, &x), "a manual group size alone cannot release a large workspace");
    for (int rows = Q38_GROUP_MIN; rows <= Q38_GROUP_ROWS; rows += Q38_GROUP_STEP) {
        CcMoe tail = full;
        tail.S = ch.wide_group = rows;
        tk(q38fx_last_rows(&ch, 47, &tail) && tail.i_off == (rows - tail.S) * full.K &&
           tail.y_off == (rows - tail.S) * full.D, "each group width preserves the final expert offsets");
    }
    ch.wide_group = Q38_GROUP_ROWS;
    ch.placement.active = 0;
    tk(!q38fx_last_rows(&ch, 47, &x), "a group without placement needs an independent final pass");
    ch.final_group = 1;
    tk(!q38fx_last_rows(&ch, 46, &x) && x.S == full.S, "preserve all inputs before the final layer");
    const int live = CC_MOE_FRAME_ROWS + 1, drop = full.S - live;
    tk(q38fx_last_rows(&ch, 47, &x) && x.S == live && x.x_off == drop * full.D && x.y_off == x.x_off &&
       x.i_off == drop * full.K && x.w_off == x.i_off, "a complete group keeps the right trailing activations and routes");
    x = full; x.S++;
    tk(!q38fx_last_rows(&ch, 47, &x), "a partial extra chunk keeps the full workspace");
    Q38Fill f = {0};
    f.used = 1;
    tk(q38fx_fill_publish(&ch, NULL, &f), "a declined short MLP discards every unpublished copy");
}

static void test_fill_suffix(void) {
    Q38FlashChain ch = {0};
    Q38Prior prior = {0};
    ch.q38_auto = 1; ch.prompt_end = 65536; ch.rows = 2048;
    ch.dm_idsd = cc_buf(2048 * 10 * sizeof(int), CC_DOWN);
    ch.placement.prior = &prior; ch.pool_n = Q38_KEYS; ch.prefetch_gbs = 25.; ch.ar_n = 4200;
    tk(ch.dm_idsd && q38fx_fill_suffix(&ch, 65536, 32768, 2048) &&
       q38fx_fill_suffix(&ch, 65536, 16384, 2048), "complete terminal groups can reuse the host route rows");
    tk(q38fx_fill_suffix(&ch, 65536, 32640, 2048) && q38fx_fill_rows(32640, 2048) == 1920 &&
       q38fx_fill_rows(16384 + 256, 2048) == 256 && q38fx_fill_rows(32768, 2048) == 2048,
       "a short final chunk supplies only the rows retired by the grouped router");
    tk(q38fx_fill_suffix(&ch, 65536, 7 * 2048 + 256, 2048) &&
       q38fx_fill_suffix(&ch, 65536, 8 * 2048 - 128, 2048) &&
       !q38fx_fill_suffix(&ch, 65536, 7 * 2048 + 128, 2048) &&
       !q38fx_fill_suffix(&ch, 65536, 7 * 2048, 2048),
       "an eighth chunk with a complete suffix counts even when the last tile ends early");
    tk(!q38fx_fill_suffix(&ch, 32768, 32768, 2048) && !q38fx_fill_suffix(&ch, 65536, 32641, 2048) &&
       !q38fx_fill_suffix(&ch, 65536, 16384 + 128, 2048) && !q38fx_fill_rows(2048, 0) &&
       !q38fx_fill_suffix(&ch, 65536, 8192, 2048) && !q38fx_fill_suffix(&ch, 65536, 32768, 0),
       "an earlier segment, short group or partial tile does not consume suffix scores");
    ch.prefetch_gbs = 12.;
    tk(!q38fx_fill_suffix(&ch, 65536, 32768, 2048), "a slow link keeps the original fill policy");
    ch.prefetch_gbs = 48.; ch.pool_n--;
    tk(!q38fx_fill_suffix(&ch, 65536, 32768, 2048), "an incomplete pool cannot supply suffix fills");
    ch.pool_n++; ch.ar_n = Q38_KEYS / 4;
    tk(!q38fx_fill_suffix(&ch, 65536, 32768, 2048), "avoid extra transfers with enough ordinary slots");
    ch.wide_group = 65536;
    tk(q38fx_fill_suffix(&ch, 65536, 65536, 2048), "a wide group can rank the already scheduled copies");
    ch.ar_n = Q38_KEYS / 2;
    tk(!q38fx_fill_suffix(&ch, 65536, 32768, 2048), "a large expert budget keeps the ordinary scores");
    int *ids = (int *)cc_ptr(ch.dm_idsd);
    for (int j = 0; j < 2048 * 10; ++j)
        ids[j] = j < (2048 - 256) * 10 ? 2 : j < (2048 - 32) * 10 ? 3 : 4;
    ids[20480-2] = -1; ids[20480-1] = Q38_EXPERTS;
    uint16_t tail[Q38_EXPERTS] = {0}, recent[Q38_EXPERTS] = {0};
    q38fx_fill_counts(ids, 2048, tail, recent);
    tk(!tail[2] && tail[3] == 2240 && !recent[3] && tail[4] == 318 && recent[4] == 318,
       "both suffix windows count live routes and skip invalid IDs");
    memset(tail, 0, sizeof tail);
    memset(recent, 0, sizeof recent);
    q38fx_fill_counts(ids, q38fx_fill_rows(32640, 2048), tail, recent);
    tk(tail[2] == 1280 && tail[3] == 1280 && !tail[4] && !recent[2] && recent[3] == 320 && !recent[4],
       "a reused route mirror ignores stale IDs after the final live row");
    cc_free(ch.dm_idsd);
}

static void test_final_projection(void) {
    tk(q38fx_tail_logits(699, 1, 0), "single final logit remains eligible");
    for (int n = 2; n <= CC_MOE_FRAME_ROWS; n++) {
        const int boundary = 699 - n + 1;
        tk(q38fx_tail_logits(699, n, boundary), "saved answer and its full logit suffix fit in a sorted group");
        tk(!q38fx_tail_logits(699, n, boundary - 1) && !q38fx_tail_logits(699, n, boundary + 1),
           "mismatched answer boundary keeps full prefill");
        tk(!q38fx_tail_logits(699, n, 0), "ordinary multi-row request keeps full prefill");
    }
    tk(!q38fx_tail_logits(699, 0, 0) && !q38fx_tail_logits(699, CC_MOE_FRAME_ROWS + 1, 699 - CC_MOE_FRAME_ROWS) &&
       !q38fx_tail_logits(2, 3, 0), "incomplete or oversized logit requests keep full prefill");
    Q38FlashChain ch = {0};
    CcMoe full = {0};
    full.S = 32768; full.K = full.i_row = full.w_row = 10;
    full.E = 512; full.D = full.x_row = full.y_row = 2560;
    full.I = 640; full.h_off = -1; full.i_off = full.w_off = 160;
    full.fmt = 117; full.fmt_d = 120;
    unsetenv("COLI_CUDA_MOE_HCM");
    CcMoe x = full;
    ch.last_only = 1;
    tk(!q38fx_last_rows(&ch, 47, &x), "non-profiled prompt keeps every expert row");
    ch.placement.active = 1;
    tk(q38fx_answer_fetch(&ch, 47, 697, 24) == 24, "preserve explicit fetch count");
    ch.dm_rg_built_mb = 64;
    tk(q38fx_answer_fetch(&ch, 47, 697, 24) == 1 && q38fx_answer_fetch(&ch, 47, 697, 0) == 0,
       "answer suffix keeps the existing final fetch fence");
    tk(q38fx_answer_fetch(&ch, 46, 697, 24) == 24 && q38fx_answer_fetch(&ch, 47, 0, 24) == 24,
       "other layers and ordinary prompts keep their budget");
    ch.last_only = 0;
    tk(q38fx_answer_fetch(&ch, 47, 697, 24) == 24, "full MLP keeps its fetch budget");
    tk(!q38fx_last_rows(&ch, 47, &x), "other consumers keep every row");
    ch.last_only = 1;
    tk(!q38fx_last_rows(&ch, 46, &x) && x.S == full.S, "earlier layers remain intact");
    tk(q38fx_last_rows(&ch, 47, &x) && x.S == CC_MOE_FRAME_ROWS + 1 &&
       x.i_off + x.S * x.K == full.i_off + full.S * full.K && x.w_off == x.i_off &&
       x.y_off == x.x_off && x.x_off + x.S * x.D == full.S * full.D,
       "last sorted group retains the right input, output and route offsets");
    x = full; x.fmt_d = 114;
    tk(!q38fx_last_rows(&ch, 47, &x) && x.S == full.S, "ragged 640-wide down keeps the full prompt");
    x = full; x.fmt = 199;
    tk(!q38fx_last_rows(&ch, 47, &x), "unknown quant keeps full prefill arithmetic");
    x = full; setenv("COLI_CUDA_MOE_HCM", "0", 1);
    tk(!q38fx_last_rows(&ch, 47, &x), "disabled HCM keeps full prefill arithmetic");
    unsetenv("COLI_CUDA_MOE_HCM");
    x = full; x.S = 32;
    tk(!q38fx_last_rows(&ch, 47, &x), "short rows remain intact");
    x = full; x.lay_S = x.S;
    tk(!q38fx_last_rows(&ch, 47, &x), "separate sum pass keeps original layout");
}

static void test_moe_workspace(void) {
    Cfg c = {0};
    c.layers = 48; c.hc_width = 10240; c.hc_count = 4;
    c.hidden = 2560; c.inter = c.shared_inter = 640; c.topk = 10; c.experts = 512;
    c.ple_layer = 2; c.ngram_heads = 16; c.ngram_head_dim = 160;
    const size_t r = 2048, f = sizeof(float);
    const size_t off = q38fx_moe_ws_offset(&c, r);
    const size_t size = cc_moe_hid_floats(2048, 10, 2560, 640, 512) * f;
    tk(off == r * (512 + 3 * 640) * f && !(off & 255) &&
       off + size <= r * (2560 + 3 * 10240 + 2560) * f,
       "routed scratch fits in PLE after every live shared-expert buffer");
    tk(!q38fx_moe_ws_offset(&c, 1024) && !q38fx_moe_ws_offset(&c, 4096),
       "smaller and larger workspaces keep separate expert scratch");
    c.ngram_head_dim = 32;
    tk(!q38fx_moe_ws_offset(&c, r), "insufficient PLE space prevents sharing");
    c.ngram_head_dim = 160; c.ple_layer = -1;
    tk(!q38fx_moe_ws_offset(&c, r), "absent PLE prevents sharing");
    c.ple_layer = 2; c.shared_inter++;
    tk(!q38fx_moe_ws_offset(&c, r), "unknown shared projection keeps separate storage");

    Q38FlashChain ch = {0};
    size_t before = fake_chain_dev_bytes;
    ch.ws_arena = fcc_buf(2048, CC_DEV);
    CcExpert fixed = {0};
    ch.q38_auto = 1; ch.ar_pinned = 2048; ch.fixed_table = &fixed;
    tk(q38fx_norm_room(&ch, 2048, 2048, 1024, 1024, 1024) &&
       !q38fx_norm_room(&ch, 2048, 2048, 1025, 1024, 1024) &&
       !q38fx_norm_room(&ch, 2048, 2048, 1024, 1025, 1024) &&
       !q38fx_norm_room(&ch, 2048, 2048, 0, 0, SIZE_MAX),
       "mixing and shared experts keep disjoint workspace from normalization");
    ch.fixed_table = NULL;
    tk(!q38fx_norm_room(&ch, 2048, 2048, 64, 64, 1024), "ordinary pools keep normalization separate");
    ch.score_credit = 256;
    tk(q38fx_norm_room(&ch, 2048, 2048, 64, 64, 1024), "a full layer on a split pool can share normalization");
    ch.verify_store = ch.ws_arena;
    tk(!q38fx_norm_room(&ch, 2048, 2048, 64, 64, 1024), "verify snapshots keep their own layout");
    ch.verify_store = NULL; ch.fixed_table = NULL; ch.score_credit = 0; ch.ar_pinned = 0;
    ch.dm_hid = fcc_slice(ch.ws_arena, 256, 512);
    tk(ch.dm_hid && q38fx_in_ws(&ch, ch.dm_hid), "detect the current workspace view");
    q38fx_moe_ws_drop(&ch);
    tk(!ch.dm_hid && fake_chain_dev_bytes == before + 2048, "remove the view without freeing the backing buffer");
    ch.dm_hid_base = fcc_slice(ch.ws_arena, 256, 512);
    ch.ar_scratch_active = ch.ar_hid_loan = 1;
    CcBuf *loan = ch.dm_hid = fcc_buf(1024, CC_DEV);
    q38fx_moe_ws_drop(&ch);
    tk(!ch.dm_hid_base && ch.dm_hid == loan, "growth removes only the parked view during a loan");
    q38fx_arena_scratch_release(&ch, NULL);
    tk(!ch.dm_hid && !ch.dm_hid_base && !ch.ar_hid_loan, "returning a loan cannot restore an invalidated slice");
    ch.ar_scratch_active = ch.ar_hid_loan = 1;
    CcBuf *saved = ch.dm_hid_base = fcc_slice(ch.ws_arena, 256, 512);
    ch.dm_hid = fcc_buf(1024, CC_DEV);
    q38fx_arena_scratch_release(&ch, NULL);
    tk(saved && ch.dm_hid == saved && !ch.dm_hid_base, "return a grouped loan to an unchanged workspace");
    q38fx_moe_ws_drop(&ch);
    fcc_free(ch.ws_arena);
    tk(fake_chain_dev_bytes == before, "all workspace and loan allocations released");
}

static int fake_dense_gguf(const ColiCudaTensor *t, const void **p, const float **sc, int *gs) {
    if (!t || !t->w) return 0;
    *p = t->w; *sc = t->sc;
    return 1;
}
static void test_dense_residency(void) {
    ColiCudaChainOps saved = fake_chain_table;
    fake_chain_table.tensor_dev = fake_dense_gguf;
    enum { ROWS = 32, WIDTH = 64, RAW = ROWS * 68 };
    uint8_t bytes[RAW];
    for (int j = 0; j < RAW; ++j) bytes[j] = (uint8_t)(j * 17 + j / 64);
    gguf_tensor part = {0};
    part.type = GQ_Q8_0; part.ne[0] = WIDTH; part.nbytes = RAW / 2;
    /* The fake reports I*O logical bytes for all types. */
    ColiCudaTensor device = {.fmt = 100 + GQ_Q8_0, .I = 68, .O = ROWS, .w = bytes};
    for (int packed = 0; packed <= 1; ++packed) {
        Q38Weight w = {0};
        w.kind = Q38_WEIGHT_GGML; w.rows = ROWS; w.cols = WIDTH;
        w.gq_type = packed ? GQ_Q8_0_R16 : GQ_Q8_0;
        const size_t held = (size_t)q38_weight_bytes(&w);
        uint8_t *ref = malloc(held);
        if (packed) gq_r16_pack(w.gq_type, ref, bytes, ROWS, WIDTH);
        else memcpy(ref, bytes, held);
        w.data = malloc(held); w.owns_data = 1;
        memcpy(w.data, ref, held);
        w.cc = &device; w.gg_source[0] = &part;
        tk(!q38fx_trim_weight(&w, 0) && w.data, "a partial GGUF source retains its host matrix");
        w.gg_source[1] = &part;
        device.I++;
        tk(!q38fx_trim_weight(&w, 0) && w.data, "different device strides keep the original CPU layout");
        device.I--;
        tk(q38fx_trim_weight(&w, 0) == held && !w.data && w.cu_home && !w.owns_data,
           "only proved GGUF device copies can replace the host matrix");
        q38_cuda_restore_dense(&w);
        tk(w.owns_data && w.data && !memcmp(ref, w.data, held), "device readback restores the exact original CPU bytes");
        void *first = w.data;
        q38_cuda_restore_dense(&w);
        tk(w.data == first && !q38fx_trim_weight(&w, 0), "the CPU keeps the restored matrix through repeated reads");
        free(ref); q38_weight_free(&w);
    }
    fake_chain_table = saved;
}

static void test_split_pool(void) {
    Cfg small = {.hidden = 2560, .hc_count = 4, .hc_width = 10240, .topk = 10};
    const size_t residual = 16384u * 10240u * sizeof(float);
    const size_t pair = 4096u * (5120u + 4u + 20u) * sizeof(float);
    const size_t grouped = 8192u * (10240u + 4u + 20u) * sizeof(float) + ((size_t)192 << 20);
    tk(q38fx_standalone_rows(&small, 2048, 16384, grouped) == 8192 &&
       q38fx_standalone_rows(&small, 2048, 8192, grouped) == 8192 &&
       q38fx_standalone_rows(&small, 2048, 8192, grouped - 1) == 4096 &&
       q38fx_standalone_rows(&small, 2048, 8191, grouped) == 4096 &&
       q38fx_standalone_rows(&small, 2048, 16384, 0) == 4096 &&
       q38fx_standalone_rows(&small, 2048, 4095, 0) == 4095,
       "a standalone group preserves graph space and cannot strand one chunk");
    const size_t reserve = (size_t)192 << 20;
    tk(q38fx_segment_room(&small, 2048, residual, residual + pair + reserve) &&
       !q38fx_segment_room(&small, 2048, residual, residual + pair + reserve - 1) &&
       !q38fx_segment_room(&small, 2048, residual, residual + pair) &&
       !q38fx_segment_room(&small, 2048, 0, reserve - 1) &&
       !q38fx_segment_room(&small, 2048, SIZE_MAX, SIZE_MAX),
       "a standalone segment preserves graph space after the residuals and both row buffers");
    /* A layer can span multiple concurrently registered blocks. */
    const gguf_tensor *absent[3] = {NULL, NULL, NULL};
    int pending = 512;
    #pragma omp parallel for schedule(dynamic, 4) num_threads(4)
    for (int j = 0; j < 511; ++j) q38fx_pool_read_done(&pending, absent);
    tk(pending == 1, "the last reader still owns its layer while earlier copies finish");
    q38fx_pool_read_done(&pending, absent);
    tk(!pending, "a completed layer releases its read reservation exactly once");
    const size_t extra = (size_t)384 << 20;
    tk(q38fx_layer_credit(8192, 4096, 4096) == 4096 &&
       q38fx_layer_credit(8193, 4096, 4096) == 0 &&
       q38fx_layer_credit(2048, 4096, SIZE_MAX) == 0 &&
       q38fx_layer_credit(SIZE_MAX, SIZE_MAX - 1, 2) == 1,
       "stage exactly one complete layer when the available score workspace covers the gap");
    const size_t cap = 121391, pooled = (cap / 4 + 1) * 512 * 12;
    const size_t full = cap * 2560 * 12 + pooled;
    const size_t base = Q38FX_KV_BASE_CAP, base_bytes = (base * 2560 + (base / 4 + 1) * 512) * 12;
    tk(q38fx_split_stage(extra, (int)cap, 12, full) == extra &&
       q38fx_split_stage(extra, (int)base, 12, 0) == extra,
       "a complete device mirror or a short context keeps all the extra staging");
    tk(q38fx_split_stage(extra, (int)cap, 12, full - 1) == extra + base_bytes - cap * 2048 - pooled &&
       q38fx_split_stage(extra, 262144, 12, 0) == 0,
       "only the growth beyond the base mirror comes out of optional staging, down to zero");
    tk(q38fx_pool_room(70.e9, 64., 6.e9) == 58.e9 && q38fx_pool_room(53.e9, 64., 6.e9) == 53.e9,
       "use the smaller of free RAM and unused decimal RAM_GB, without charging RSS twice");
    tk(q38fx_pool_room(4.e9, 0., 11.e9) == 4.e9 && !q38fx_pool_room(4.e9, 11., 11.e9) &&
       !q38fx_pool_room(0., 96., 0.) && !q38fx_pool_room(NAN, 1., 0.), "no overcommit on an exhausted or unknown host");
    const size_t mib = (size_t)1 << 20;
    const size_t layer_bytes[] = {1440 * 1024, 1280 * 1024, 1344 * 1024};
    tk(!q38fx_stage_short(96, 96) && !q38fx_stage_short(120, 96) &&
       q38fx_stage_short(121, 96) && !q38fx_stage_short(SIZE_MAX, SIZE_MAX),
       "small deficits keep the full transfer bank at the loan boundary");
    tk(q38fx_phase_worthwhile(240 * mib, 120 * mib) &&
       !q38fx_phase_worthwhile(240 * mib - 1, 120 * mib) &&
       !q38fx_phase_worthwhile(192 * mib, 120 * mib) &&
       !q38fx_phase_worthwhile(256 * mib, 0) &&
       !q38fx_phase_worthwhile(SIZE_MAX, SIZE_MAX / 2 + 1),
       "only replace a sorted bank when two full projection batches still fit");
    tk(q38fx_phase_bank(640 * mib, 448 * mib, 128 * mib) == 416 * mib &&
       q38fx_phase_bank(640 * mib, 448 * mib, 400 * mib) == 192 * mib &&
       q38fx_phase_bank(640 * mib, 448 * mib, 448 * mib) == 192 * mib,
       "widening within the original staging budget keeps both scratch and the minimum bank");
    tk(!q38fx_phase_bank(640 * mib, 448 * mib, 448 * mib + 1) &&
       !q38fx_phase_bank(640 * mib, 448 * mib, 0) && !q38fx_phase_bank(0, 0, 1) &&
       !q38fx_phase_bank(640 * mib, 640 * mib, 128 * mib) &&
       !q38fx_phase_bank(0, SIZE_MAX, 1),
       "an oversized fixed table or missing budget keeps the small transfer bank");
    tk(q38fx_batch_stage(196 * mib, layer_bytes, 3) == 120 * mib &&
       q38fx_batch_stage(96 * mib, layer_bytes, 3) == 96 * mib &&
       q38fx_batch_stage(120 * mib, layer_bytes, 3) == 120 * mib &&
       q38fx_batch_stage(196 * mib, NULL, 3) == 196 * mib,
       "a partial layer fits the sorted transfer limit at every expert stride");
    tk(q38fx_mapped_budget(1000, 900, 200, 100, 800) &&
       !q38fx_mapped_budget(999, 900, 200, 100, 800) &&
       !q38fx_mapped_budget(1000, 200, 200, 100, 800) &&
       !q38fx_mapped_budget(1000, 900, 200, 100, 801) &&
       !q38fx_mapped_budget(1000, 900, 200, SIZE_MAX, 800) &&
       !q38fx_mapped_budget(200, 900, 200, 100, 800) &&
       !q38fx_mapped_budget(1000, 900, 200, 100, 0),
       "the smaller mapped bank has to save space and leave seven eighths of a top-k pass");
    g_q38fx_mapped_stage = 64 * mib;
    tk(Q38FX_PROMPT_STAGE == 64 * mib, "a mapped bank changes staging without changing chunk rows");
    g_q38fx_mapped_stage = 0;
    tk(Q38FX_PROMPT_STAGE == 512 * mib, "a later ordinary placement uses the regular bank");
    tk(q38fx_fixed_budget(512 * mib, 738 * mib, 0) == 320 * mib &&
       q38fx_fixed_budget(512 * mib, 738 * mib, 1) == 448 * mib &&
       q38fx_fixed_budget(640 * mib, 2048 * mib, 0) == 128 * mib &&
       q38fx_fixed_budget(640 * mib, 2048 * mib, 1) == 512 * mib &&
       !q38fx_fixed_budget(64 * mib, 512 * mib, 1) && !q38fx_fixed_budget(0, 0, 0),
       "small batches keep the larger of the minimum stage and the widest layer's share");
    /* Two misses, then a different ordering by layer and by byte offset.
     * The middle slot is wider. The small slot at the front stays put. */
    const size_t widths[] = {256, 512, 768};
    Q38FXHot hot[] = {{2, 1, 7, -1}, {1, 0, 3, -1}, {0, 0, 9, 0}, {2, 0, 2, 1}, {1, 1, 0, 4}};
    tk(q38fx_fixed_scratch(hot, widths, 0) == 0 &&
       q38fx_fixed_scratch(hot + 1, widths, 2) == 512 &&
       q38fx_fixed_scratch(hot + 1, widths, 4) == 768,
       "one upload buffer fits the widest selected expert across mixed layer sizes");
    /* Additional immutable slots live inside the scratch allowance.
     * A partial slot must never be treated as a resident expert. */
    size_t fixed_bytes = 99;
    tk(!q38fx_fixed_count(hot, widths, 5, 767, 767., &fixed_bytes) && !fixed_bytes &&
       !q38fx_fixed_count(hot, widths, 5, 1279, 769., &fixed_bytes) && !fixed_bytes &&
       !q38fx_fixed_count(hot, widths, 5, 1280, NAN, &fixed_bytes) && !fixed_bytes,
       "refuse an incomplete first or second slot and an invalid deficit");
    tk(q38fx_fixed_count(hot, widths, 5, 1279, 768., &fixed_bytes) == 1 && fixed_bytes == 768 &&
       q38fx_fixed_count(hot, widths, 5, 1280, 1280., &fixed_bytes) == 2 && fixed_bytes == 1280 &&
       hot[0].n == 7 && hot[1].n == 3, "the staging limit admits only complete slots in heat order");
    tk(!q38fx_fixed_count(hot, widths, 2, 1280, 1280., &fixed_bytes) && !fixed_bytes &&
       !q38fx_fixed_count(hot, widths, 5, 256, 257., &fixed_bytes) && !fixed_bytes &&
       !q38fx_fixed_count(hot, NULL, 5, 8192, 1., &fixed_bytes) && !fixed_bytes &&
       !q38fx_fixed_count(hot, widths, 5, 8192, 0., &fixed_bytes) && !fixed_bytes,
       "leave the original pool intact without a shortfall or a viable split");
    tk(!q38fx_pool_split(hot, 2, 5, widths, 0, -1., 1) &&
       q38fx_pool_split(hot, 2, 5, widths, 0, 0., 1) == 2 &&
       q38fx_pool_split(hot, 2, 5, widths, 0, 4096., 0) == 2, "misses alone fit exactly and explicit loan opt-out wins");
    tk(q38fx_pool_split(hot, 2, 5, widths, 0, 1279., 1) == 3 &&
       hot[0].n == 7 && hot[1].n == 3 && hot[2].slot == 4 && hot[3].slot == 1 && hot[4].slot == 0,
       "back a contiguous device tail without replacing the order of misses or skipping a large expert");
    tk(q38fx_pool_split(hot, 2, 5, widths, 0, 1280., 1) == 4 &&
       q38fx_pool_split(hot, 2, 5, NULL, 768, 1280., 1) == 3, "actual per-layer strides and padded slots have different limits");
    hot[4].slot = -1;
    tk(q38fx_pool_split(hot, 2, 5, widths, 0, 4096., 1) == 2, "a missing slot map declines the loan");
    Q38FlashChain ch = {0};
    Model m = {0};
    int32_t owner[] = {1, 0, 2}, backing[] = {-1, 0, 1}, slots[] = {1, 0, 2};
    size_t offsets[] = {256, 0, 1024};
    uint8_t cls[] = {2, 0, 1};
    ch.ar_view = cc_buf(1536, CC_DEV);
    ch.ar_bytes = ch.ar_perm_lo = ch.ar_floor = 1536;
    ch.ar_n = 3; ch.owner = owner; ch.pool_of = backing; ch.vslot = slots;
    ch.ar_soff = offsets; ch.ar_rcls = cls;
    memcpy(ch.ar_csl, widths, sizeof widths);
    m.c.experts = 3;
    ch.ar_pinned = q38fx_pinned_end(&ch);
    tk(ch.ar_pinned == 256 && !q38fx_arena_claim(&ch, &m, 255, 0) && owner[1] == 0 &&
       ch.ar_floor == 1536 && slots[0] == 1, "an unbacked device expert survives a refused loan");
    Q38FXPromo batch = {0};
    tk(!q38fx_promo_add_ex(&ch, &m, &batch, 0, 2, 1, 0, -1, NULL, 0, 0, 0, 0, NULL) &&
       !ch.npend && owner[1] == 0 && slots[0] == 1, "a promotion cannot evict the only copy");
    tk(q38fx_arena_claim(&ch, &m, 256, 0) && owner[0] == -1 && owner[1] == 0 && owner[2] == -1 &&
       slots[0] == 1 && slots[1] == -1 && slots[2] == -1, "backed slots alone can be lent, including the boundary slot");
    cc_free(ch.ar_view);
}

static void test_pool_reads(void) {
    setenv("COLI_CUDA_Q38_POOL_READ", "1", 1);
    tk(q38fx_pool_team(0, 40) == 1 && q38fx_pool_team(1, 1) == 1,
       "only a complete unified pool with multiple blocks can overlap reads");
    setenv("COLI_CUDA_Q38_POOL_READ", "0", 1);
    tk(q38fx_pool_team(1, 160) == 1, "the pool read override keeps separate allocation and read passes");
    unsetenv("COLI_CUDA_Q38_POOL_READ");
#ifndef _WIN32
    /* Unequal matrices, non-aligned tensor offsets, padding after every matrix. */
    enum { N = 5, G = 276, D = 140, BYTES = 2 * 512 + 256 };
    unsigned char src[7 + N * (2 * G + D)], got[N][BYTES], want[N][BYTES];
    for (size_t j = 0; j < sizeof src; ++j) src[j] = (unsigned char)(j * 73 + j / 13);
    memset(got, 0xab, sizeof got);
    memset(want, 0xab, sizeof want);
    FILE *f = tmpfile();
    int ok = f && fwrite(src, 1, sizeof src, f) == sizeof src && !fflush(f);
    tk(ok, "write the mock expert tensors");
    if (!ok) { if (f) fclose(f); return; }
    gguf_ctx prev = g_q38gg;
    int fd = fileno(f);
    memset(&g_q38gg, 0, sizeof g_q38gg);
    g_q38gg.n_files = 1; g_q38gg.fds = &fd;
    gguf_tensor t[3] = {0};
    Q38PoolLayer layer = {{t, t + 1, t + 2}, G, D};
    for (int j = 0; j < 3; ++j) {
        int size = j == 2 ? D : G;
        t[j].off = 7 + j * N * G; t[j].nbytes = N * size;
        for (int e = 0; e < N; ++e)
            memcpy(want[e] + j * 512, src + t[j].off + e * size, size);
    }
    #pragma omp parallel for num_threads(3)
    for (int e = N - 1; e >= 0; --e) q38fx_pool_fill(&layer, (char *)got[e], e);
    tk(!memcmp(got, want, sizeof got), "parallel expert reads preserve the matrices and leave padding intact");
    /* A shorter up has its own file stride. Keep down at its original
     * offset and clear the uncovered portion of the up slot. */
    enum { U = 212 };
    t[0].type = GQ_IQ2_S;
    t[1].type = GQ_IQ2_XXS; t[1].ne[2] = N; t[1].nbytes = U * N;
    memset(got, 0xab, sizeof got);
    for (int e = N - 1; e >= 0; --e) {
        memcpy(want[e] + 512, src + t[1].off + e * U, U);
        memset(want[e] + 512 + U, 0, G-U);
        q38fx_pool_fill(&layer, (char *)got[e], e);
    }
    tk(!memcmp(got, want, sizeof got), "mixed up file stride and padded pool slot are independent");
    g_q38gg = prev;
    fclose(f);
#endif
}

/* Capture each lane at its input boundary. Refuse the second copy only
 * after observing the result so the fixture needs no attention weights.
 * The pinned path has no caller-owned hyper array to read. */
static int lane_uploads, lane_writes;
static const float *lane_expected;
static int lane_no_broadcast(CcBuf *keys, CcBuf *hyp, CcBuf *val, CcBuf *prm, CcBuf *gated,
                             CcBuf *normv, CcBuf *conv, CcBuf *ring, const CcPle *p) {
    return 0;   /* exercise the portable copy fallback */
}
static int lane_capture(CcBuf *dst, CcBuf *src, const CcRegion *r, int n) {
    if (!fcc_copy_regions(dst, src, r, n)) return 0;
    return ++lane_uploads < 2;
}
static int lane_write(CcBuf *dst, size_t off, const void *src, size_t bytes) {
    if (!lane_expected || src!=lane_expected || !fcc_write(dst,off,src,bytes)) return 0;
    lane_expected+=bytes/sizeof(float);
    return ++lane_writes < 2;
}
static void test_lane_input(void) {
    enum { H=4, C=2, W=H*C, N=64, START=3, BASE=7, S=N+START };
    const ColiCudaChainOps original=fake_chain_table;
    Model m={0};
    Q38FlashChain ch={0};
    int ids[S], map[BASE+S];
    float embed[5][H], vision[H], streams[S][W], expected[N][W];
    m.c.hidden=H; m.c.hc_count=C; m.c.hc_width=W; m.c.ple_layer=-1;
    m.embed.kind=Q38_WEIGHT_F32; m.embed.data=embed; m.embed.rows=5; m.embed.cols=H;
    for (int i=0;i<5;i++) for (int h=0;h<H;h++) embed[i][h]=(float)(10*i+h);
    for (int h=0;h<H;h++) vision[h]=(float)(100+h);
    for (int i=0;i<BASE+S;i++) map[i]=-1;
    map[BASE+START+N/2]=0;
    m.vis_map=map; m.vis_map_len=BASE+S; m.vis_rows=vision; m.vis_rows_n=1;
    for (int s=0;s<S;s++) {
        ids[s]=(3*s+1)%5;
        for (int d=0;d<W;d++) streams[s][d]=(float)(s*W+d+1);
        if (s>=START) for (int d=0;d<W;d++)
            expected[s-START][d]=(s==START+N/2 ? vision : embed[ids[s]])[d%H];
    }
    const size_t size=sizeof(expected)/2;
    ch.rows=ch.lane2.rows=N/2;
    ch.hyper=cc_buf(size, CC_DEV); ch.lane2.hyper=cc_buf(size, CC_DEV);
    ch.routed=cc_buf(size, CC_UP); ch.lane2.routed=cc_buf(size, CC_UP);
    if (!ch.hyper || !ch.lane2.hyper || !ch.routed || !ch.lane2.routed) {
        tk(0,"lane fixture allocation");
    } else {
        fake_chain_table.ple=lane_no_broadcast;
        fake_chain_table.copy_regions=lane_capture;
        fake_chain_table.write=lane_write;
        for (int pinned=0;pinned<=1;pinned++) {
            lane_uploads=lane_writes=0;
            lane_expected=pinned?NULL:&streams[START][0];
            memset(cc_ptr(ch.hyper),0xff,size); memset(cc_ptr(ch.lane2.hyper),0xff,size);
            int ret=q38fx_chunk_lanes(&ch,&m,ids,START,N,BASE+START,S,1,
                                     pinned?NULL:&streams[0][0],0,NULL);
            const float *want=pinned?&expected[0][0]:&streams[START][0];
            tk(!ret && !ch.lane_cur && lane_uploads==(pinned?2:0) && lane_writes==(pinned?0:2) &&
               !memcmp(cc_ptr(ch.hyper),want,size) && !memcmp(cc_ptr(ch.lane2.hyper),want+N/2*W,size),
               pinned?"both lanes embed the correct token and absolute position without host streams":
                      "both lanes preserve supplied streams at a nonzero chunk offset");
        }
        fake_chain_table=original;
        lane_expected=NULL;
    }
    cc_free(ch.hyper); cc_free(ch.lane2.hyper); cc_free(ch.routed); cc_free(ch.lane2.routed);
}

int main(void) {
    printf("Lotto 8: STAGE_FIFO 3-phase partitioning, 4-bank verify cache & SNAP_UP\n");
    fake_chain_table.size = sizeof fake_chain_table;
    fake_chain_table.fetch = fake_fetch_stub;
    fake_chain_table.fetch_wait = fake_fetch_wait_stub;
    fake_chain_table.fetch_done = fake_fetch_done_stub;
    fake_chain_table.fetch_at = fake_fetch_at_stub;
    fake_chain_table.fetch_wait_at = fake_fetch_wait_at_stub;
    fake_chain_table.fetch_done_at = fake_fetch_done_at_stub;
    fake_chain_table.fetch_stage = fake_fetch_stage;
    fcc_init(0);

    test_lane_input();
    test_automatic_cuda();
    test_dn_prompt_fallback();
    test_dense_residency();
    test_split_pool();
    test_pool_reads();
    test_vocab_stage();
    test_prompt_stage();
    test_router_prefetch();
    test_early_expert();
    test_bound_heat();
    test_sparse_history();
    test_iq4_host();
    test_fresh_turn();
    test_prompt_profile();
    test_group_fit();
    test_shared_kv_residency();
    test_exclusive_experts();
    test_prompt_stage_loan();
    test_compact_windows();
    test_prompt_stage_refill();
    test_join_ids();
    test_route_tail();
    test_score_scratch();
    test_kv_window();
    test_kv_prefetch();
    test_kv_layout();
    test_kv_trade();
    test_shared_kv();
    test_kv_loan();
    test_kv_pages();
    test_moe_workspace();
    test_prefetch_order();
    test_large_group();
    test_fill_suffix();
    test_final_projection();
    test_prompt_admission();
    test_l8_2_stage_fifo();
    test_decode_views();
    test_stage_banks();
    test_l8_4_verify_cache_books();
    test_l8_1_snap_up_and_prefix_error();

    if (t_fails) { printf("test_l8_prefill_verify: %d failure(s)\n", t_fails); return 1; }
    printf("OK test_l8_prefill_verify: ALL Lotto 8 host-side invariants verified\n");
    return 0;
}
