/* Lotto 7: the per-class 16-bucket LFU-Main + 5% Window SLRU (q38fx_slru_*) and D2D promotions from the retained
 * decode stage, on a chain written by hand over the fake CUDA table. Every check can fail: slots are poisoned, copies
 * are compared byte for byte, and a refused scatter must leave the books as they were. */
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
static void tk(int ok, const char *what) { if (ok) { printf("  ok   %s\n", what); return; } printf("  FAIL %s\n", what); t_fails++; }

enum { TL = 2, TE = 16, TH = 64, TI = 64, TK = 2 };
static int t_scatter_fail, t_scatter_calls;
static int t_scatter(const CcByteBatch *b, unsigned *tkt) {
    t_scatter_calls++;
    if (t_scatter_fail || !b || !tkt) return 0;
    for (int i = 0; i < b->n; i++) memcpy(b->reg[i].dst, b->reg[i].src, b->reg[i].bytes);
    *tkt = ++fake_host_up_ticket;
    return 1;
}
typedef struct {
    Model m; Q38FlashChain c; int gtg[TL], gtd[TL];
    CcBuf *pool, *pbuf[1], *arena, *stage; size_t pst; int64_t gb, db; int nslots;
} T;
/* nslots slots, the first nres owned by keys 0..nres-1 (layer 0), the experts' bytes in the pool distinct per key */
static void th_make(T *t, int nslots, int nres) {
    memset(t, 0, sizeof *t);
    Model *m = &t->m; Q38FlashChain *c = &t->c;
    m->c.layers = TL; m->c.experts = TE; m->c.hidden = TH; m->c.inter = TI; m->c.topk = TK;
    for (int i = 0; i < TL; i++) t->gtg[i] = t->gtd[i] = GQ_Q8_0;
    G.on = 1; G.nl = TL; G.wfmt = QT_GGUF; G_gtg = t->gtg; G_gtd = t->gtd;
    m->flash_chain = c;
    (void)q38fx_pool_types(m, 0, &t->gb, &t->db);
    t->pst = 2 * Q38FX_PAD(t->gb) + Q38FX_PAD(t->db); t->nslots = nslots;
    const int NK = TL * TE;
    t->pbuf[0] = cc_buf((size_t)NK * t->pst, CC_DOWN);
    for (size_t i = 0; i < (size_t)NK * t->pst; i++) ((uint8_t *)cc_ptr(t->pbuf[0]))[i] = (uint8_t)((i * 31 + (i / t->pst) * 7 + 3) & 0xff);
    c->pool_buf = t->pbuf; c->pool_nb = 1; c->pool_per = NK; c->pool_stride = t->pst; c->pool_n = NK;
    c->pool_of = (int32_t *)malloc((size_t)NK * sizeof(int32_t));
    for (int j = 0; j < NK; j++) c->pool_of[j] = (j + 5) % NK;
    t->arena = cc_buf((size_t)nslots * t->pst, CC_DEV);
    memset(cc_ptr(t->arena), 0xEE, (size_t)nslots * t->pst);   /* poison: a slot nobody wrote stays 0xEE */
    c->ar_base = (char *)cc_ptr(t->arena);
    c->own = 1; c->promo_rate = 8; c->promo_hits = 0; c->rows = 1; c->rng = 12345u; c->ok = 1;
    c->ar_n = nslots; c->ar_slot = t->pst; c->ar_off_u = Q38FX_PAD(t->gb); c->ar_off_d = 2 * Q38FX_PAD(t->gb);
    c->vslot = (int32_t *)malloc((size_t)NK * sizeof(int32_t)); c->owner = (int32_t *)malloc((size_t)nslots * sizeof(int32_t));
    c->busy = (uint8_t *)calloc((size_t)nslots, 1); c->heat = (uint32_t *)calloc((size_t)NK, sizeof(uint32_t));
    c->chg = (int32_t *)malloc((size_t)NK * sizeof(int32_t)); c->chg_mark = (uint8_t *)calloc((size_t)NK, 1);
    c->dm_host = (CcExpert *)calloc((size_t)NK, sizeof(CcExpert)); c->dm_res = (uint8_t *)calloc((size_t)NK, 1);
    c->dm_ran = (uint8_t *)calloc(TL, 1); c->pr_fly = (uint8_t *)calloc((size_t)NK, 1);
    c->dm_idsd = cc_buf((size_t)TL * TK * 4, CC_DOWN);
    c->dm_tab = cc_buf((size_t)NK * sizeof(CcExpert), CC_DEV); c->dm_tabu = cc_buf((size_t)NK * sizeof(CcExpert), CC_UP);
    c->surv_epoch = (uint64_t *)calloc((size_t)NK, sizeof(uint64_t)); c->surv_off = (size_t *)calloc((size_t)NK, sizeof(size_t));
    for (int j = 0; j < NK; j++) { c->vslot[j] = -1; c->dm_res[j] = 2; }
    for (int r = 0; r < nslots; r++) c->owner[r] = -1;
    for (int r = 0; r < nres; r++) { c->owner[r] = r; c->vslot[r] = r; c->dm_res[r] = 1; }
    t->stage = cc_buf((size_t)CC_MOE_STAGE_MAP + 4 * t->pst, CC_DEV); c->dec_stage = t->stage;
    (void)q38fx_slru_init(c, m);
    c->slru.decode = 1;
}
static void th_free(T *t) {
    Q38FlashChain *c = &t->c;
    q38fx_slru_free(c);
    free(c->pool_of); free(c->vslot); free(c->owner); free(c->busy); free(c->heat); free(c->chg); free(c->chg_mark);
    free(c->dm_host); free(c->dm_res); free(c->dm_ran); free(c->pr_fly); free(c->pend); free(c->surv_epoch); free(c->surv_off);
    cc_free(c->dm_idsd); cc_free(c->dm_tab); cc_free(c->dm_tabu); cc_free(t->arena); cc_free(t->pbuf[0]); cc_free(t->stage);
}
/* one decode frame: layer 0 routes e0 and e1 (-1: none), layer 1 did not run */
static void th_frame(T *t, int e0, int e1) {
    int *ids = (int *)cc_ptr(t->c.dm_idsd);
    ids[0] = e0; ids[1] = e1; ids[2] = ids[3] = -1;
    t->c.dm_ran[0] = 1; t->c.dm_ran[1] = 0;
    q38fx_slru_decode_pick(&t->c, &t->m, 1);
}
static int th_list_chk(const Q38Slru *S, const Q38SlruList *l, int want_st, int want_b) {
    int n = 0, prev = -1;
    for (int r = l->head; r >= 0 && n <= S->cap; r = S->next[r]) {
        if (S->prev[r] != prev || S->st[r] != want_st) return 0;
        if (want_b >= 0 && S->sb[r] != want_b) return 0;
        prev = r; n++;
    }
    return n == l->n && prev == l->tail;
}
static int th_lists_ok(T *t) {   /* every slot in exactly the list/bucket its state names; prot_n and cap hold */
    Q38Slru *S = &t->c.slru; int ok = 1, seen_tot = 0;
    for (int cl = 0; cl < S->ncls; cl++) {
        const Q38SlruClass *C = &S->cls[cl];
        ok = ok && th_list_chk(S, &C->free, Q38S_FREE, -1);
        ok = ok && th_list_chk(S, &C->prob, Q38S_PROB, -1);
        int psum = 0;
        for (int b = 0; b < Q38S_HB; b++) {
            ok = ok && th_list_chk(S, &C->main_b[b], Q38S_PROT, b);
            psum += C->main_b[b].n;
        }
        ok = ok && psum == C->prot_n && C->prot_n <= (int32_t)C->cap;
        seen_tot += C->free.n + C->prob.n + psum;
    }
    int nonlist = 0;
    for (int r = 0; r < t->c.ar_n && r < S->cap; r++)
        if (S->st[r] == Q38S_BUSY || S->st[r] == Q38S_PIN) nonlist++;
    return ok && (seen_tot + nonlist == t->c.ar_n);
}

static void test_prompt_counts(void) {
    enum { E = Q38_EXPERTS, N = 213, K = 10 };
    Model m = {0};
    Q38FlashChain ch = {0};
    uint8_t res[E], used[E] = {0}, seen[E] = {0}, step[E] = {0}, *ehit[] = {seen};
    uint32_t heat[E] = {0}, before[E], *counts[] = {before}, hist[E] = {0};
    uint16_t pre[E] = {0};
    int ids[N*K];
    m.c.layers = 1; m.c.experts = E; m.c.topk = K; m.ehit = ehit; m.estep = step;
    ch.own = ch.q38_auto = ch.promo_rate = ch.slru.ready = 1;
    ch.dm_res = res; ch.heat = heat; ch.slru.pre = pre; ch.slru.conv_used = used;
    for (int j = 0; j < E; ++j) {
        res[j] = j % 3; heat[j] = UINT32_MAX - 2; pre[j] = 32765; before[j] = UINT32_MAX;
    }
    for (int j = 0; j < N*K; ++j) {
        int e = j % 7 == 0 ? -1 : (j * 3) % 387;
        ids[j] = e;
        if (e >= 0) hist[e]++;
    }
    uint32_t **saved = rt_c;
    int nl = rt_nl, ne = rt_ne;
    rt_c = counts; rt_nl = 0; rt_ne = E;
    q38fx_count_layer(&ch, &m, 0, ids, N, rt_counts(0));
    int ok = ch.slru.turn_pre_rows == N;
    unsigned nr = 0, misses = 0, pool = 0;
    for (int e = 0; e < E; ++e) {
        nr += hist[e];
        if (!res[e]) misses += hist[e];
        if (res[e] == 2) pool += hist[e];
        ok &= seen[e] == !!hist[e] && step[e] == !!hist[e] && used[e] == !!hist[e];
        ok &= before[e] == UINT32_MAX + hist[e];
        ok &= heat[e] == UINT32_MAX - 2 + (hist[e] > 2 ? 2 : hist[e]);
        ok &= pre[e] == 32765 + (hist[e] > 2 ? 2 : hist[e]);
    }
    tk(ok && ch.routes == nr && ch.pool_reads == pool && ch.host_misses == misses,
       "grouped prompt counts keep empty slots, heat saturation, wrapping counts and every residence class");

    const char *hp = getenv("Q38_HIST_PROMPT");
    const int keep = hp && *hp == '1';
    for (int grouped = 0; grouped <= 1; grouped++) {
        setenv("COLI_CUDA_Q38_COUNT_ROWS", grouped ? "1" : "0", 1);
        for (int e = 0; e < E; e++) before[e] = e + 1;
        ch.routes = ch.pool_reads = ch.host_misses = ch.slru.turn_pre_rows = 0;
        int last = 0;
        q38fx_lm_retire(&ch, &m, 0, ids, N, &last);
        ok = q38fx_count_prompt(&ch, &m.c, N) == grouped && last == N && ch.slru.turn_pre_rows == N;
        for (int e = 0; e < E; e++) ok &= before[e] == e + 1u + (keep ? hist[e] : 0);
        tk(ok && ch.routes == nr && ch.pool_reads == pool && ch.host_misses == misses,
           grouped ? "grouped prompt respects Q38_HIST_PROMPT" : "per-row prompt respects Q38_HIST_PROMPT");
    }
    unsetenv("COLI_CUDA_Q38_COUNT_ROWS");
    rt_c = saved; rt_nl = nl; rt_ne = ne;
}

int main(void) {
    test_prompt_counts();
    printf("Lotto 7: 16-bucket LFU-Main + 5%% Window SLRU and D2D promotions\n");
    fake_chain_table.size = sizeof fake_chain_table;
    fake_chain_table.promo_scatter = t_scatter;
    fcc_init(0);
    unsetenv("COLI_CUDA_CHAIN_PROMOTE_POLICY"); unsetenv("COLI_CUDA_CHAIN_PROMOTE_D2D");

    printf(" caps, 16-bucket Main, recency Window and cold-boot fast admit\n");
    {
        T t; th_make(&t, 6, 6); Q38Slru *S = &t.c.slru;
        tk(S->ready && S->cls[0].cap == 5 && S->cls[0].prob.n == 6 && S->cls[0].free.n == 0, "6 slots in one class: Main cap 5 (95%, 1 Window), all in PROB before decode rebuild");
        tk(th_lists_ok(&t) && S->cls[0].prob.head == 0 && S->cls[0].prob.tail == 5, "probation starts in key order");
        /* mark residents warm (conv_used=1, heat=2) to test warm Main promotion & LFU demotion */
        for (int r = 0; r < 6; r++) { S->conv_used[r] = 1; t.c.heat[r] = 2; }
        th_frame(&t, 2, -1); tk(S->t == 1 && S->st[2] == Q38S_PROB && S->prom_prot == 0, "first use: back of Window, not Main");
        th_frame(&t, 2, -1); tk(S->st[2] == Q38S_PROT && S->sb[2] == q38s_hb(2) && S->prom_prot == 1, "second use inside 16 frames: Main bucket 2");
        th_frame(&t, 0, 1); th_frame(&t, 0, 1); th_frame(&t, 3, 4); th_frame(&t, 3, 4);
        tk(S->cls[0].prot_n == 5 && S->cls[0].prob.n == 1 && S->demote_prot == 0 && S->prom_prot == 5 && th_lists_ok(&t), "Main fills to cap 5 (0,1,2,3,4), slot 5 stays in Window");
        t.c.heat[5] = 10;
        th_frame(&t, 5, -1); th_frame(&t, 5, -1);
        tk(S->cls[0].prot_n == 5 && S->demote_prot == 1 && S->st[5] == Q38S_PROT && S->sb[5] == q38s_hb(10) && S->st[2] == Q38S_PROB,
           "hotter Window hit (heat 10) demotes coldest Main slot (key 2, heat 2) to Window and enters bucket 9");
        tk(th_lists_ok(&t), "16-bucket lists consistent after promotions and demotion");

        /* cold-boot fast admit: untouched .coli_usage slot (conv_used==0) yields immediately on first sight */
        T cb; th_make(&cb, 6, 6);
        th_frame(&cb, 10, -1);
        tk(cb.c.promos == 1 && cb.c.owner[0] == 10 && cb.c.busy[0] == 1 && cb.c.slru.st[0] == Q38S_BUSY && th_lists_ok(&cb),
           "cold-boot slot (conv_used==0) fast-admits first sight over head");
        th_free(&cb);

        /* a class of one slot never protects */
        T u; th_make(&u, 1, 1); u.c.slru.conv_used[0] = 1; u.c.heat[0] = 2;
        th_frame(&u, 0, -1); th_frame(&u, 0, -1);
        tk(u.c.slru.cls[0].cap == 0 && u.c.slru.cls[0].prot_n == 0 && u.c.slru.prom_prot == 0, "one slot in a class: Main cap 0");
        th_free(&u);

        /* a pinned slot (no copy in the pool) is a hit, not a miss */
        T p; th_make(&p, 6, 6); p.c.pool_of[4] = -1; q38fx_slru_rebuild(&p.c, &p.m);
        tk(p.c.slru.st[4] == Q38S_PIN && p.c.slru.cls[0].cap == 4, "no pool copy: slot pinned, Main cap 4 from 5 eligible");
        th_frame(&p, 4, -1);
        tk(p.c.slru.cls[0].sum_miss == 0 && p.c.slru.cls[0].sum_visits == 1, "a hit on a pinned slot counts no miss");
        th_free(&p);

        printf(" admission: direct-to-Main LFU, W-TinyLFU rescue, seed, recency, pressure\n");
        /* on warm t: slot 2 is the only Window slot (owner 2, heat 2); Main holds 0,1,3,4 (heat 2) and 5 (heat 10) */
        t.c.heat[10] = 1;
        th_frame(&t, 10, -1);
        tk(t.c.promos == 0 && S->rejected == 1 && t.c.dm_res[10] == 2, "warm Window, first sight colder than Main and equal pre-bucket: refused");
        th_frame(&t, 10, -1);
        tk(t.c.promos == 1 && S->adm_recent == 1 && t.c.owner[2] == 10 && t.c.busy[2] == 1 && t.c.vslot[2] == -1 && S->st[2] == Q38S_BUSY,
           "second sight inside 16 frames: admitted over Window head (slot 2)");
        /* direct-to-Main LFU: candidate 11 has heat 50 > Main coldest (heat 2) -> enters Main directly */
        t.c.heat[11] = 50;
        th_frame(&t, 11, -1);
        int s11 = -1; for (int r = 0; r < 6; r++) if (t.c.owner[r] == 11) s11 = r;
        tk(t.c.promos == 2 && s11 >= 0 && s11 != 2 && S->sb[s11] == Q38S_PROT && t.c.busy[s11] == 1,
           "direct-to-Main LFU: hotter candidate (heat 50) evicts Main coldest directly with land_st=PROT");
        const int st_ok = q38fx_promote_settle(&t.c, &t.m, 1);
        tk(st_ok && t.c.vslot[10] == 2 && S->st[2] == Q38S_PROB && t.c.vslot[11] == s11 && S->st[s11] == Q38S_PROT && S->sb[s11] == q38s_hb(50) && th_lists_ok(&t),
           "settled newcomers: Window recruit lands in PROB, direct-LFU recruit lands in Main bucket 13");

        /* W-TinyLFU rescue: make Window head (slot 2, owner 10) hotter than Main coldest -> slot 2 rescued into Main, Main coldest evicted */
        t.c.heat[10] = 20; t.c.heat[12] = 1;
        {
            const int h = S->cls[0].prob.head;
            const int expected_main_victim = q38s_main_coldest(&t.c, 0, 0, S->t, rt_counts_all(), TE);
            const uint64_t pp0 = S->prom_prot;
            Q38SlruCand cd = {12, 0, 1}; int s = -1, v = -1, kind = -1, lst = -1, ost = -1;
            const int got = q38fx_slru_take(&t.c, &t.m, 0, 0, &cd, 0, &s, &v, &kind, &lst, &ost);
            tk(got == 1 && S->st[h] == Q38S_PROT && S->prom_prot == pp0 + 1 && s == expected_main_victim && lst == Q38S_PROB && th_lists_ok(&t),
               "W-TinyLFU rescue: hot Window head rescued to Main, Main coldest evicted instead");
            if (got) q38fx_slru_give_back(&t.c, s, v, ost);
        }

        /* truth table of Window admission rule straight on q38fx_slru_take (heat[12]=0 < all residents so direct-LFU off) */
        const int h = S->cls[0].prob.head, o = t.c.owner[h];
        t.c.heat[o] = 2; t.c.heat[12] = 0;
        struct { uint32_t tt; uint32_t sm, sv; uint16_t prek; uint16_t prev; int first, recent, want; const char *what; } cs[] = {
            {5,  0, 0, 1, 0, 1, 0, 1, "t<=16, bucket greater: seed"},
            {5,  0, 0, 1, 1, 1, 0, 0, "t<=16, equal bucket: refused"},
            {30, 9, 5, 4, 0, 1, 0, 1, "t>16, pressure and +3 buckets: seed"},
            {30, 9, 5, 2, 1, 1, 0, 0, "t>16, pressure but +1 bucket (b=2 vs b=1): refused"},
            {30, 1, 5, 4, 0, 1, 0, 0, "t>16, +3 buckets but no pressure: refused"},
            {30, 1, 5, 0, 3, 0, 1, 1, "recent: admitted whatever the buckets"},
            {30, 9, 5, 4, 0, 0, 0, 0, "not first, not recent: refused"},
        };
        for (unsigned j = 0; j < sizeof cs / sizeof cs[0]; j++) {
            S->t = cs[j].tt; S->cls[0].sum_miss = cs[j].sm; S->cls[0].sum_visits = cs[j].sv; S->pre[12] = cs[j].prek; S->pre[o] = cs[j].prev; S->last[o] = 0;
            Q38SlruCand cd = {12, (uint8_t)cs[j].first, (uint8_t)cs[j].recent}; int s = -1, v = -1, kind = -1, lst = -1, ost = -1;
            const int got = q38fx_slru_take(&t.c, &t.m, 0, 0, &cd, 0, &s, &v, &kind, &lst, &ost);
            tk(got == cs[j].want && (!got || (s == h && v == o)), cs[j].what);
            if (got) q38fx_slru_give_back(&t.c, s, v, ost);
        }
        S->t = 40; S->last[o] = 40; S->pre[12] = 9; S->pre[o] = 0;
        { Q38SlruCand cd = {12, 1, 1}; int s, v, kind, lst, ost; tk(!q38fx_slru_take(&t.c, &t.m, 0, 0, &cd, 0, &s, &v, &kind, &lst, &ost), "a Window head used in this very frame is not taken"); }
        tk(th_lists_ok(&t), "lists consistent after the rule's table");

        printf(" prefill top-pre batch, begin_decode, heat_tick decay and state hash\n");
        {
            T pf; th_make(&pf, 6, 6); Q38Slru *Sp = &pf.c.slru;
            q38fx_slru_begin_turn(&pf.m);
            /* make slot 0 cold-boot (conv_used=0), slots 1..5 warm (conv_used=1, heat=5) */
            for (int r = 1; r < 6; r++) { Sp->conv_used[r] = 1; pf.c.heat[r] = 5; }
            Sp->pre[14] = 80; pf.c.heat[14] = 80; Sp->conv_used[14] = 1;
            Sp->pre[15] = 20; pf.c.heat[15] = 20; Sp->conv_used[15] = 1;
            pf.c.promo_rate = 1;
            q38fx_slru_prefill_pick(&pf.c, &pf.m, 64, 64);
            tk(pf.c.promos == 1 && pf.c.owner[0] == 14 && pf.c.busy[0] == 1 && Sp->sb[0] == Q38S_PROT,
               "prefill top-pre batch picks highest pre[k] (14 over 15) into coldest slot (0) tagged PROT");
            q38fx_slru_begin_decode(&pf.m);
            tk(Sp->decode == 1 && Sp->cls[0].prot_n == 5 && Sp->st[0] == Q38S_BUSY && Sp->sb[0] == Q38S_PROT && th_lists_ok(&pf),
               "begin_decode puts warm slots in Main while preserving busy slot's PROT tag");
            tk(q38fx_promote_settle(&pf.c, &pf.m, 1) && pf.c.vslot[14] == 0 && Sp->st[0] == Q38S_PROT && Sp->sb[0] == q38s_hb(80) && Sp->cls[0].prot_n == 5 && th_lists_ok(&pf),
               "settled prefill winner (heat 80) enters Main bucket 14 and demotes colder slot to Window");
            /* decay re-bucketing in q38fx_heat_tick */
            const uint32_t h14_before = pf.c.heat[14];
            pf.c.heat_tick = Q38FX_DECAY - 1;
            q38fx_heat_tick(&pf.c, &pf.m, 1);
            tk(pf.c.heat[14] == (h14_before >> 1) && Sp->st[0] == Q38S_PROT && Sp->sb[0] == q38s_hb(h14_before >> 1) && th_lists_ok(&pf),
               "heat_tick halves heat and re-buckets Main slots cleanly");
            /* state hash determinism and sensitivity */
            const uint64_t f1 = q38fx_state_fnv64(&pf.c, &pf.m);
            q38fx_slru_rebuild(&pf.c, &pf.m); q38fx_slru_rebuild(&pf.c, &pf.m);
            tk(q38fx_state_fnv64(&pf.c, &pf.m) == f1, "two rebuilds in a row leave the same state hash");
            pf.c.heat[14] = 1; q38fx_slru_rebuild(&pf.c, &pf.m);
            tk(q38fx_state_fnv64(&pf.c, &pf.m) != f1, "the hash follows the bucket/list layout");
            th_free(&pf);
        }
        th_free(&t);
    }

    printf(" D2D promotions from the retained stage\n");
    {
        T t; th_make(&t, 6, 4); Q38FlashChain *c = &t.c;
        c->ret_frame_active = 1; c->ret_epoch = 5; c->ret_binding = 7; c->ret_vnbanks = 4;
        const size_t soff = CC_MOE_STAGE_MAP + t.pst;
        c->surv_epoch[10] = c->ret_epoch; c->surv_off[10] = soff;
        size_t off = 0;
        tk(q38fx_promo_source(c, &t.m, 1, 10, &off) == 1 && off == soff,
           "decode can promote a live retained image");
        q38fx_ret_unbind(c, 1);
        memset((char *)cc_ptr(t.stage) + soff, 0xA5, t.pst);
        tk(!c->ret_frame_active && !c->ret_vnbanks && c->ret_binding == 8,
           "layer-major prefill retires host offsets and device tags together");
        int clean = 1;
        for (int n = 1; n <= Q38FX_DM_ROWS; ++n)
            if (q38fx_promo_source(c, &t.m, n, 10, &off) != 0) clean = 0;
        tk(clean, "a short prompt tail cannot promote overwritten decode bytes");
        q38fx_ret_unbind(c, 0);
        tk(c->ret_binding == 8, "an idle unbind keeps the binding");
        c->ret_binding = UINT32_MAX;
        q38fx_ret_unbind(c, 1);
        tk(c->ret_binding == 1, "binding wrap skips the invalid zero tag");
        th_free(&t);
    }
    for (int mode = 0; mode <= 3; mode++) {
        char what[160]; char md[2] = {(char)('0' + mode), 0};
        setenv("COLI_CUDA_CHAIN_PROMOTE_D2D", md, 1);
        T t; th_make(&t, 6, 4); Q38FlashChain *c = &t.c;
        c->ret_frame_active = 1; c->ret_epoch = 5;
        /* key 10's expert is in the stage (its pool bytes copied there); key 11's is not */
        const size_t soff = CC_MOE_STAGE_MAP + t.pst;
        memcpy((char *)cc_ptr(t.stage) + soff, (char *)cc_ptr(t.pbuf[0]) + (size_t)t.c.pool_of[10] * t.pst, t.pst);
        c->surv_epoch[10] = 5; c->surv_off[10] = soff;
        t_scatter_fail = 0; t_scatter_calls = 0;
        th_frame(&t, 10, 11);   /* two free slots: both admitted whatever the rule */
        const uint8_t *a = (const uint8_t *)cc_ptr(t.arena);
        int s10 = -1, s11 = -1; for (int r = 0; r < 6; r++) { if (c->owner[r] == 10) s10 = r; if (c->owner[r] == 11) s11 = r; }
        if (mode == 0) { snprintf(what, sizeof what, "mode 0: both over the bus"); tk(c->promo_d2d == 0 && c->promo_h2d == 2 && t_scatter_calls == 0, what); }
        if (mode == 1) { snprintf(what, sizeof what, "mode 1: the survivor by scatter (bytes equal the pool's), the other over the bus");
            tk(c->promo_d2d == 1 && c->promo_h2d == 1 && t_scatter_calls == 1 && s10 >= 0 && !memcmp(a + (size_t)s10 * t.pst, (uint8_t *)cc_ptr(t.pbuf[0]) + (size_t)t.c.pool_of[10] * t.pst, t.pst), what); }
        if (mode == 2) { snprintf(what, sizeof what, "mode 2: a promotion the stage cannot serve is deferred before any slot is taken");
            tk(c->promo_d2d == 1 && c->promo_h2d == 0 && c->promo_defer == 1 && c->promos == 1 && s11 < 0 && c->slru.cls[0].free.n == 1 && c->promo_victims == 0, what); }
        if (mode == 3) { snprintf(what, sizeof what, "mode 3: stage bytes equal the pool's, still by scatter");
            tk(c->promo_d2d == 1 && c->promo_h2d == 1 && c->promo_audit_bad == 0, what); }
        tk(th_lists_ok(&t), "lists consistent after the planner");
        if (mode >= 1 && s10 >= 0) {   /* the slot's copy really is in the arena: poison cannot be mistaken for it */
            int clean = 1; for (size_t i = 0; i < t.pst && clean; i++) clean = a[(size_t)s10 * t.pst + i] != 0xEE || ((uint8_t *)cc_ptr(t.pbuf[0]))[(size_t)t.c.pool_of[10] * t.pst + i] == 0xEE;
            tk(clean, "the survivor's slot holds its bytes, not the poison");
        }
        th_free(&t);
    }
    {   /* a scatter the backend refuses: only the D2D entry is undone */
        setenv("COLI_CUDA_CHAIN_PROMOTE_D2D", "1", 1);
        T t; th_make(&t, 6, 4); Q38FlashChain *c = &t.c;
        c->ret_frame_active = 1; c->ret_epoch = 5;
        const size_t soff = CC_MOE_STAGE_MAP;
        memcpy((char *)cc_ptr(t.stage) + soff, (char *)cc_ptr(t.pbuf[0]) + (size_t)t.c.pool_of[10] * t.pst, t.pst);
        c->surv_epoch[10] = 5; c->surv_off[10] = soff;
        t_scatter_fail = 1; t_scatter_calls = 0;
        th_frame(&t, 10, 11);
        int s10 = -1; for (int r = 0; r < 6; r++) if (c->owner[r] == 10) s10 = r;
        tk(t_scatter_calls == 1 && c->promo_d2d == 0 && c->promo_h2d == 1 && c->npend == 1 && c->pend[0].k == 11 && s10 < 0, "scatter refused: the D2D entry is dropped, the bus entry stays queued");
        tk(c->dm_res[10] == 2 && c->vslot[10] == -1 && c->slru.cls[0].free.n == 1 && th_lists_ok(&t), "the refused slot is free again, its expert still the pool's");
        int busy_free = 0; for (int r = 0; r < 6; r++) busy_free += c->busy[r] && c->owner[r] < 0;
        tk(busy_free == 0, "no slot left busy without an owner");
        t_scatter_fail = 0;
        th_free(&t);
    }
    {   /* mode 3: one flipped byte in the stage is caught and the bus serves it */
        setenv("COLI_CUDA_CHAIN_PROMOTE_D2D", "3", 1);
        T t; th_make(&t, 6, 4); Q38FlashChain *c = &t.c;
        c->ret_frame_active = 1; c->ret_epoch = 5;
        const size_t soff = CC_MOE_STAGE_MAP;
        memcpy((char *)cc_ptr(t.stage) + soff, (char *)cc_ptr(t.pbuf[0]) + (size_t)t.c.pool_of[10] * t.pst, t.pst);
        ((uint8_t *)cc_ptr(t.stage))[soff + 5] ^= 0x01;
        c->surv_epoch[10] = 5; c->surv_off[10] = soff;
        t_scatter_calls = 0;
        th_frame(&t, 10, -1);
        tk(c->promo_audit_bad == 1 && c->promo_d2d == 0 && c->promo_h2d == 1 && t_scatter_calls == 0, "mode 3: a corrupted staged byte is counted and the bus serves the expert");
        th_free(&t);
    }
    unsetenv("COLI_CUDA_CHAIN_PROMOTE_D2D");

    printf(" the retained stage's logs: which experts survive\n");
    {
        T t; th_make(&t, 6, 4); Q38FlashChain *c = &t.c;
        const size_t ls = t.pst;   /* one expert's stride: 2 PAD(gb) + PAD(db), the same in both layers here */
        c->ret_total_bytes = 8 * ls; c->ret_tail_bytes = 2 * ls; c->ret_epoch = 9; c->ret_binding = 3; c->ret_frame_active = 1;
        c->ret_layer = cc_buf(8 * sizeof(CcStageLayer), CC_DOWN); c->ret_end = cc_buf(2 * sizeof(CcStageEnd), CC_DOWN); c->ret_layer_cap = 8;
        CcStageLayer *lg = (CcStageLayer *)cc_ptr(c->ret_layer); CcStageEnd *en = (CcStageEnd *)cc_ptr(c->ret_end);
        memset(lg, 0, 8 * sizeof(CcStageLayer)); memset(en, 0, 2 * sizeof(CcStageEnd));
        #define LAYER(j, ep, bd, bs, ser, nn, k0, k1) do { lg[j].epoch = (ep); lg[j].binding = (bd); lg[j].base = (bs); lg[j].serial = (ser); lg[j].n = (nn); \
            for (int q = 0; q < 64; q++) lg[j].eid[q] = -1; lg[j].eid[0] = (k0); lg[j].eid[1] = (k1); } while (0)
        LAYER(0, 9, 3, 0 * ls, 0, 2, 1, 2);            /* layer 0: keys 1, 2 at [0, 2): inside the prefix: survive */
        LAYER(1, 9, 3, 5 * ls, 0, 2, 17, 18);          /* [5, 6) ends at the cut (6): survives; [6, 7) is in the tail, not of the last serial: not */
        LAYER(2, 9, 3, 6 * ls, 1, 1, 19, -1);          /* layer 1: [6, 7) in the tail, the last serial: survives */
        LAYER(3, 9, 4, 0 * ls, 0, 1, 3, -1);           /* wrong binding: ignored */
        LAYER(4, 8, 3, 2 * ls, 0, 1, 4, -1);           /* stale epoch: ignored */
        en[1].epoch = 9; en[1].binding = 3; en[1].serial = 1; en[1].reserved = 5; en[1].spilled = 1;   /* the last end written */
        en[0].epoch = 9; en[0].binding = 3; en[0].serial = 0; en[0].reserved = 3;
        q38fx_ret_ingest(c, &t.m);
        tk(c->surv_epoch[1] == 9 && c->surv_epoch[2] == 9 && c->surv_off[1] == CC_MOE_STAGE_MAP && c->surv_off[2] == CC_MOE_STAGE_MAP + ls, "prefix layer: both survive, at their offsets");
        tk(c->surv_epoch[17] == 9 && c->surv_off[17] == CC_MOE_STAGE_MAP + 5 * ls, "an expert that ends at the cut survives, in a layer that is not the last");
        tk(c->surv_epoch[18] == 0, "the next one, in the tail of a layer that is not of the last serial, does not");
        tk(c->surv_epoch[19] == 9 && c->surv_off[19] == CC_MOE_STAGE_MAP + 6 * ls, "a tail layer of the last serial survives");
        tk(c->surv_epoch[3] == 0 && c->surv_epoch[4] == 0, "wrong binding and stale epoch are ignored");
        tk(c->promo_surv == 4, "four survivors counted (keys 1, 2, 17, 19)");
        c->ret_binding = 4; memset(c->surv_epoch, 0, (size_t)TL * TE * sizeof(uint64_t)); q38fx_ret_ingest(c, &t.m);
        tk(c->surv_epoch[1] == 0, "after a reset (binding changed) the old logs say nothing");
        /* the table-change marks: once per key */
        c->nchg = 0; q38fx_mark_chg(c, 7); q38fx_mark_chg(c, 7); q38fx_mark_chg(c, 9);
        tk(c->nchg == 2, "a key marked twice is rewritten once"); q38fx_chg_clear(c);
        tk(c->nchg == 0 && c->chg_mark[7] == 0 && c->chg_mark[9] == 0, "clear takes the marks off");
        cc_free(c->ret_layer); cc_free(c->ret_end); c->ret_layer = c->ret_end = NULL;
        th_free(&t);
    }

    printf(" the policy switch\n");
    {
        T t; th_make(&t, 6, 6);
        unsetenv("COLI_CUDA_CHAIN_PROMOTE_POLICY");
        tk(q38fx_slru_on(&t.c) == 1, "default: the class policy");
        setenv("COLI_CUDA_CHAIN_PROMOTE_POLICY", "legacy", 1);
        tk(q38fx_slru_on(&t.c) == 0, "legacy: the old picker");
        setenv("COLI_CUDA_CHAIN_PROMOTE_POLICY", "0", 1);
        tk(q38fx_slru_on(&t.c) == 0, "0: the old picker");
        setenv("COLI_CUDA_CHAIN_PROMOTE_POLICY", "class", 1);
        tk(q38fx_slru_on(&t.c) == 1, "class: the class policy");
        t.c.mx_rows = (const Q38Row *)&t;
        tk(q38fx_slru_on(&t.c) == 0, "a multiplexed step keeps the old picker");
        t.c.mx_rows = NULL;
        unsetenv("COLI_CUDA_CHAIN_PROMOTE_POLICY");
        th_free(&t);
    }

    printf(" warm-hit backbone guard, STAGE_RING per-layer floor, and CUDA dev_rolled rollback\n");
    {
        /* warm-hit (>=85%) blocks 1-hit decode noise from evicting untouched .coli_usage slots, while allowing recent/seed/heat>=2 */
        T w; th_make(&w, 6, 6); Q38FlashChain *c = &w.c; Q38Slru *S = &c->slru;
        c->pr_wn = 1; c->pr_wroute[0] = 1000; c->pr_wmiss[0] = 100; /* 90% hit >= 85% */
        Q38SlruCand cd1 = {10, 1, 0}; int s = -1, v = -1, kind = -1, lst = -1, ost = -1;
        /* Low-resident tier (6/32 = 18.8% < 35%, like 16G/24G): warm>=85% must NOT block cold-boot fast-admit */
        const int gl = q38fx_slru_take(c, &w.m, 0, 0, &cd1, 0, &s, &v, &kind, &lst, &ost);
        tk(gl == 1 && v == 0 && !S->conv_used[0], "low-resident (<35%) at warm >=85%: 1-hit decode miss still fast-admits over cold-boot slot");
        if (gl) q38fx_slru_give_back(c, s, v, ost);
        /* High-resident tier (>=35%, like 32G at 46%): warm>=85% refuses 1-hit miss over cold-boot, admits recent=1 */
        const int orig_ar_n = c->ar_n;
        c->ar_n = 12; /* 12/32 = 37.5% >= 35% */
        tk(!q38fx_slru_take(c, &w.m, 0, 0, &cd1, 0, &s, &v, &kind, &lst, &ost), "high-resident (>=35%) at warm >=85%: 1-hit decode miss refused over cold-boot slot");
        Q38SlruCand cdr = {10, 0, 1};
        const int gr = q38fx_slru_take(c, &w.m, 0, 0, &cdr, 0, &s, &v, &kind, &lst, &ost);
        tk(gr == 1 && v == 0 && !S->conv_used[0], "high-resident (>=35%) at warm >=85%: recurring miss (recent=1) admitted over cold-boot slot");
        if (gr) q38fx_slru_give_back(c, s, v, ost);
        c->ar_n = orig_ar_n;
        /* STAGE_RING floor: layer 0 has 6/16 residents (off=10); set dm_stage_cap=12 -> off=10 is in [sc-4, sc] = [8, 12] -> cross-layer from layer 1 blocked, same-layer 0 allowed */
        c->dm_stage = w.stage; c->dm_stage_cap = 12;
        tk(q38s_can_evict_layer(c, 0, 1, TE) == 0, "STAGE_RING floor blocks cross-layer eviction when off in [sc-4, sc]");
        tk(q38s_can_evict_layer(c, 0, 0, TE) == 1, "STAGE_RING floor allows same-layer replacement");
        c->dm_stage_cap = 9; /* off=10 > sc=9 (already overflows stage) -> allowed */
        tk(q38s_can_evict_layer(c, 0, 1, TE) == 1, "STAGE_RING floor does not block layers already above stage_cap");
        c->dm_stage = NULL;
        th_free(&w);

        /* q38_spec_rollback skips host DN_rec swap when q38fx_rollback handled rollback on device (0 virgin-page faults) */
        Model rm; Q38FlashChain rc; memset(&rm, 0, sizeof rm); memset(&rc, 0, sizeof rc);
        rm.c.layers = 1; rm.c.dn_vheads = 1; rm.c.dn_kdim = 4; rm.c.dn_vdim = 4; rm.c.dn_conv_dim = 4; rm.c.dn_convk = 2;
        rm.c.hc_width = 1; rm.c.ple_convk = 2; rm.c.ngram_size = 2;
        uint8_t is_a[1] = {0}; rm.c.is_attn = is_a;
        float dn0[16] = {0}, dn_s[16] = {0}, cv0[4] = {0}, cv_s[4] = {0}, pl0[2] = {0}, pl_s[2] = {0};
        float *dn_a[1] = {dn0}, *dn_sa[1] = {dn_s}, *cv_a[1] = {cv0}, *cv_sa[1] = {cv_s};
        rm.DN_rec = dn_a; rm.snap_rec[0] = dn_sa; rm.DN_conv = cv_a; rm.snap_conv[0] = cv_sa;
        rm.PLE_conv_state = pl0; rm.snap_ple[0] = pl_s;
        int64_t ph[2] = {99, 0}; rm.ple_history = ph; rm.ple_history_len = 1;
        uint8_t ddf[1] = {0}, dhs[1] = {0}; rm.dn_dev_fresh = ddf; rm.dn_host_stale = dhs;
        rm.snap_ple_history[0][0] = 42; rm.snap_ple_history_len[0] = 2;
        int kvv[2] = {5, 0}, pkv[2] = {5, 0};
        CcBuf *b_rec = cc_buf(64, CC_DEV), *b_recs = cc_buf(64, CC_DEV), *b_rng = cc_buf(16, CC_DEV), *b_rngs = cc_buf(16, CC_DEV), *b_ple = cc_buf(32, CC_DEV);
        CcBuf *ra[1] = {b_rec}, *rsa[1] = {b_recs}, *ga[1] = {b_rng}, *gsa[1] = {b_rngs};
        rc.ok = 1; rc.dn_where = Q38FX_DEV; rc.snap_valid = 1; rc.kv_valid = kvv; rc.pk_valid = pkv;
        rc.rec = ra; rc.rec_snap[0] = rsa; rc.ring = ga; rc.ring_snap[0] = gsa;
        rc.ple_ring = b_ple; rc.ple_slot[0] = 0; rc.ple_slot[1] = 1;
        rm.flash_chain = &rc; g_cuda_chain = 1;
        q38_spec_rollback(&rm, 3, 1);
        tk(rm.DN_rec[0] == dn0 && rm.DN_conv[0] == cv0 && rm.PLE_conv_state == pl0 && rc.rec[0] == b_recs && rc.ring[0] == b_rngs && rc.ple_slot[0] == 1 && rm.ple_history[0] == 42 && rm.ple_history_len == 2,
           "CUDA dev_rolled=2: device buffers swap, host DN_rec/DN_conv/PLE pointers stay untouched, ple_history restored");
        rc.dn_where = Q38FX_HOST; rc.snap_valid = 1;
        q38_spec_rollback(&rm, 2, 1);
        tk(rm.DN_rec[0] == dn_s && rm.DN_conv[0] == cv_s && rm.PLE_conv_state == pl_s,
           "host fallback (dn_where!=DEV): host DN_rec/DN_conv/PLE pointers swap as before");
        cc_free(b_rec); cc_free(b_recs); cc_free(b_rng); cc_free(b_rngs); cc_free(b_ple);
    }

    printf(" Lotto 1: VERIFY_BANKS=8/16, P2 vb_reuse/copied_u, PROMOTE_HITS=99 hi_res, and SLRU_ADAPT ghost\n");
    {
        T t; th_make(&t, 20, 20); Q38FlashChain *c = &t.c; Q38Slru *S = &c->slru;
        /* TL*TE = 32: ar_n=8 (25% < 35%) -> !hi_res; ar_n=12 (37.5% >= 35%) -> hi_res */
        unsetenv("COLI_CUDA_CHAIN_VERIFY_BANKS");
        unsetenv("COLI_CUDA_CHAIN_PROMOTE_HITS");
        c->ar_n = 8;
        tk(q38fx_verify_banks_max(c, &t.m) == 8 && q38fx_promote_hits_for(c, &t.m) == 97,
           "low-residency (<35%): default VERIFY_BANKS=8 and PROMOTE_HITS=97");
        c->ar_n = 12;
        tk(q38fx_verify_banks_max(c, &t.m) == 4 && q38fx_promote_hits_for(c, &t.m) == 99,
           "high-residency (>=35%): default VERIFY_BANKS=4 and PROMOTE_HITS=99");
        setenv("COLI_CUDA_CHAIN_VERIFY_BANKS", "16", 1);
        tk(q38fx_verify_banks_max(c, &t.m) == 16, "VERIFY_BANKS=16 override rounds to 16");
        setenv("COLI_CUDA_CHAIN_VERIFY_BANKS", "12", 1);
        tk(q38fx_verify_banks_max(c, &t.m) == 8, "VERIFY_BANKS=12 rounds down to power-of-two 8");
        unsetenv("COLI_CUDA_CHAIN_VERIFY_BANKS");

        /* P2: synthetic Region B log replay counts true vbank reuse hits and resets on binding change */
        c->ar_n = 20;
        c->ret_frame_active = 1; c->ret_vnbanks = 8; c->ret_total_bytes = 4 * t.pst; c->ret_tail_bytes = t.pst;
        c->ret_layer_cap = TL + 2;
        c->ret_layer = cc_buf((size_t)c->ret_layer_cap * sizeof(CcStageLayer), CC_DOWN);
        c->ret_end = cc_buf(2 * sizeof(CcStageEnd), CC_DOWN);
        c->ret_voff = cc_buf((size_t)c->ret_layer_cap * 64u * sizeof(uint32_t), CC_DOWN);
        c->ret_vbase_h = (uint64_t *)calloc(TL, sizeof(uint64_t));
        c->ret_vbase_h[0] = c->ret_total_bytes;
        c->ret_vbase_h[1] = c->ret_total_bytes + 8 * t.pst;
        CcStageEnd *ends = (CcStageEnd *)cc_ptr(c->ret_end);
        CcStageLayer *lg = (CcStageLayer *)cc_ptr(c->ret_layer);
        uint32_t *voff = (uint32_t *)cc_ptr(c->ret_voff);
        /* Frame 1 (epoch 1, binding 7): key 3 placed in layer 0 bank 3 -> fill, 0 reuse */
        c->ret_epoch = 1; c->ret_binding = 7;
        memset(ends, 0, 2 * sizeof *ends); memset(lg, 0, (size_t)c->ret_layer_cap * sizeof *lg);
        ends[0].epoch = 1; ends[0].binding = 7; ends[0].reserved = TL;
        lg[0].epoch = 1; lg[0].binding = 7; lg[0].n = 1; lg[0].eid[0] = 3;
        voff[0] = (uint32_t)((c->ret_vbase_h[0] + 3 * t.pst) >> 8);
        q38fx_ret_ingest(c, &t.m);
        tk(c->vb_reuse == 0 && c->vb_reuse_bytes == 0, "P2 frame 1: first Region B placement is a fill (0 reuse)");
        /* Frame 2 (epoch 2, binding 7): key 3 again in bank 3 -> 1 true reuse hit! */
        c->ret_epoch = 2; ends[0].epoch = 2; lg[0].epoch = 2;
        q38fx_ret_ingest(c, &t.m);
        tk(c->vb_reuse == 1 && c->vb_reuse_bytes == t.pst, "P2 frame 2: same expert in same bank counts 1 true reuse hit");
        /* Frame 3 (epoch 3, binding 8): binding changed -> reset, 0 additional reuse */
        c->ret_epoch = 3; c->ret_binding = 8; ends[0].epoch = 3; ends[0].binding = 8; lg[0].epoch = 3; lg[0].binding = 8;
        q38fx_ret_ingest(c, &t.m);
        tk(c->vb_reuse == 1, "P2 frame 3: binding change clears bank occupancy (no stale hit)");
        cc_free(c->ret_layer); cc_free(c->ret_end); cc_free(c->ret_voff); free(c->ret_vbase_h); free(c->vb_occ);
        c->ret_layer = c->ret_end = c->ret_voff = NULL; c->ret_vbase_h = NULL; c->vb_occ = NULL; c->ret_frame_active = 0;
        th_free(&t);

        /* P3: COLI_CUDA_CHAIN_SLRU_ADAPT=1 ghost steering & prot_n <= cap demotion invariant */
        setenv("COLI_CUDA_CHAIN_SLRU_ADAPT", "1", 1);
        T ad; th_make(&ad, 20, 20); c = &ad.c; S = &c->slru;
        /* 20/32 = 62.5% >= 35%: hi_res disables SLRU_ADAPT */
        tk(!q38s_adapt_on(c, &ad.m), "SLRU_ADAPT stays off on hi_res (>=35%)");
        /* Set TE high enough on Model so 20 slots < 35% (e.g. 20 / (2*64) = 15.6%) */
        ad.m.c.experts = 64;
        tk(q38s_adapt_on(c, &ad.m), "SLRU_ADAPT activates on low-residency (<35%)");
        ad.m.c.experts = TE;
        /* Test ghost hit shrinking Main cap when Main is full: prot_n must stay <= cap! */
        for (int r = 0; r < 20; r++) { S->conv_used[r] = 1; c->heat[r] = 5; }
        q38fx_slru_rebuild(c, &ad.m);
        tk(S->cls[0].cap == 19 && S->cls[0].prot_n == 19 && th_lists_ok(&ad), "20 warm slots: Main cap 19, prot_n 19");
        ad.m.c.experts = 64;
        /* Put key 21 in Window ghost (1) multiple times by simulating repeated ghost hits */
        S->cls[0].win_pm = 90; /* next Window ghost hit raises win_pm to 100 -> win=2, cap shrinks 19 -> 18! */
        S->ghost[21] = 1;
        int *ids = (int *)cc_ptr(c->dm_idsd);
        ids[0] = 21; ids[1] = -1; c->dm_ran[0] = 1; c->dm_ran[1] = 0;
        ad.m.c.experts = TE;
        /* Temporarily set layers=4 only for hi_res predicate? Easier: use 10 slots out of 32 (31.25% < 35%)! */
        th_free(&ad);

        T ad2; th_make(&ad2, 10, 10); c = &ad2.c; S = &c->slru; /* 10/32 = 31.25% < 35% */
        for (int r = 0; r < 10; r++) { S->conv_used[r] = 1; c->heat[r] = 5; }
        q38fx_slru_rebuild(c, &ad2.m);
        tk(q38s_adapt_on(c, &ad2.m) && S->cls[0].cap == 9 && S->cls[0].prot_n == 9 && S->cls[0].prob.head == 0 && th_lists_ok(&ad2),
           "10/32 (<35%): Main full at 9 (1..9), Window holds slot 0");
        /* Under SLRU_ADAPT=1, a cold non-recent non-seed miss (key 12) is admitted into Window head (evicting key 0) */
        c->promo_rate = 1;
        th_frame(&ad2, 12, -1);
        tk(c->promos == 1 && S->ghost[0] == 1 && th_lists_ok(&ad2),
           "SLRU_ADAPT=1 admits cold miss over Window victim (key 0) and records Window ghost");
        (void)q38fx_promote_settle(c, &ad2.m, 1);
        /* Force win_pm to 190 so a Window ghost hit on evicted key 0 raises win_pm to 200 -> win=2, cap 9->8 while prot_n==9! */
        S->cls[0].win_pm = 190;
        th_frame(&ad2, 0, -1);
        tk(S->cls[0].win_pm == 200 && S->cls[0].cap == 8 && S->cls[0].prot_n <= 8 && th_lists_ok(&ad2),
           "Window ghost hit on key 0 raises win_pm 190->200, shrinks Main cap 9->8 and demotes Main coldest so prot_n <= cap");
        /* Test SLRU_ADAPT=2: stays OFF on Turn 1 (had_prior_turn==0) and on long-prefill Turn 2 (>=1024 rows),
         * and activates on incremental multi-turn turns (had_prior_turn==1 && turn_pre_rows < 1024, covering chat8's 504 rows) */
        setenv("COLI_CUDA_CHAIN_SLRU_ADAPT", "2", 1);
        S->had_prior_turn = 0; S->turn_pre_rows = 32;
        tk(!q38s_adapt_on(c, &ad2.m), "SLRU_ADAPT=2 stays off on Turn 1 (had_prior_turn==0)");
        S->had_prior_turn = 1; S->turn_pre_rows = 1024;
        tk(!q38s_adapt_on(c, &ad2.m), "SLRU_ADAPT=2 stays off on >=1024-row prefill turn (e.g. p2048/32K)");
        g_cuda_chain = 1; ad2.m.flash_chain = c; c->ok = 1;
        q38fx_slru_begin_decode(&ad2.m);
        tk(S->cls[0].win_pm == 0 && S->cls[0].cap == 9 && th_lists_ok(&ad2),
           "SLRU_ADAPT=2 resets widened win_pm back to 5% on >=1024-row prefill turn");
        q38fx_slru_begin_turn(&ad2.m);
        int pre_ids[2 * TK] = {1, 2, 1, 2};
        for (int r = 0; r < 252; r++) q38fx_heat_layer_ids(c, &ad2.m, 0, pre_ids, 2); /* 504 prefill rows < 1024 (chat8 Turn 8) */
        tk(S->had_prior_turn == 1 && S->turn_pre_rows == 504 && q38s_adapt_on(c, &ad2.m),
           "SLRU_ADAPT=2 activates on incremental multi-turn turn (had_prior_turn==1, turn_pre_rows=504 < 1024)");
        unsetenv("COLI_CUDA_CHAIN_SLRU_ADAPT");
        th_free(&ad2);
    }

    if (t_fails) { printf("test_l7_slru_d2d: %d failure(s)\n", t_fails); return 1; }
    printf("OK test_l7_slru_d2d: the class policy and the D2D promotions keep their books\n");
    return 0;
}
