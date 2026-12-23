/* qwen38_flash_cuda.h -- Qwen3.8 Flash Next on CUDA.
 *
 * qwen38_core.h includes this file after the CPU forward. Its q38_flash_plan
 * picks one chain before the tier places the weights. GGUF models with the
 * right geometry and backend can use this one. The general chain, including
 * compressed K/V, lives in qwen38_cuda_chain.h. Each has its own state.
 *
 * Start at q38fx_forward_impl below. The four hyper-connection streams stay
 * on the card across layers. A layer reads their gated mix and adds its
 * output back to each stream with its own weight. The shared expert runs on
 * the card. The routed experts can run there too, or on the host while the
 * frame runs. The pool built by q38fx_pool_init_ex supplies the weights
 * missing from the card.
 *
 * q38_flash_layers.h sets up the weights and state and records a layer.
 * q38_flash_residency.h tracks which experts have a copy on the card.
 * q38_flash_stage.h supplies the rest by moving their weights or running
 * their share on the CPU. Long prompts run in q38_flash_prefill.h.
 * Decode, verification and the forward loop are below the pool setup. */

#include "coli_kv_plan.h"   /* COLI_KV_PLAN: the places at the whole context, planned at the tier */
#include "cuda_chain.h"

/* Optional routing profile for Qwen3.8 Flash, 48 layers of 512 experts.
 * These are replacement priorities only. No token, position, expert id or
 * activation comes from the profile. See docs/qwen38.md for the file layout. */
#ifndef COLI_Q38_PROFILE_H
#define COLI_Q38_PROFILE_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <unistd.h>
#endif

enum { Q38_LAYERS = 48, Q38_EXPERTS = 512, Q38_KEYS = Q38_LAYERS * Q38_EXPERTS };
typedef struct {
    uint16_t count;
    float reuse[2], margin;
} Q38Prior;

static Q38Prior *q38_profile_read(FILE *f) {
    unsigned char b[8];
    Q38Prior *p = NULL;
    int ok = fread(b, 1, 8, f) == 8 && !memcmp(b, "Q38EXP1", 8);
    if (ok) p = (Q38Prior *)calloc(Q38_KEYS, sizeof *p);
    for (int k = 0; p && k < Q38_KEYS; k++) {
        if (fread(b, 1, 8, f) != 8) { ok = 0; break; }
        p[k].count = (uint16_t)(b[0] + 256 * b[1]);
        if (p[k].count > 1024) { ok = 0; break; }
        p[k].reuse[0] = (b[2] + 256 * b[3]) / 65535.f;
        p[k].reuse[1] = (b[4] + 256 * b[5]) / 65535.f;
        p[k].margin = (b[6] + 256 * b[7] - (b[7] >= 128 ? 65536 : 0)) / 4096.f;
    }
    if (!ok || fgetc(f) != EOF || ferror(f)) { free(p); p = NULL; }
    return p;
}

static Q38Prior *q38_profile_open(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    Q38Prior *p = q38_profile_read(f);
    fclose(f);
    return p;
}

/* As with the built-in .coli_usage seed, support running from the
 * repository, c/, or an installation with profiles/ beside the binary.
 * An explicit path (including an unavailable one) never silently changes. */
static Q38Prior *q38_profile_load(int automatic) {
    const char *path = getenv("COLI_CUDA_Q38_PROFILE");
    if (path) return *path && strcmp(path, "0") ? q38_profile_open(path) : NULL;
    const char *builtin = getenv("COLI_USAGE_BUILTIN");
    if (!automatic || (builtin && *builtin == '0')) return NULL;
    static const char *const candidates[] = {
        "profiles/qwen38-cuda.q38", "c/profiles/qwen38-cuda.q38", "../c/profiles/qwen38-cuda.q38"
    };
#ifdef __linux__
    char exe[4200];
    const ssize_t len = readlink("/proc/self/exe", exe, sizeof exe - 64);
    if (len > 0 && (size_t)len < sizeof exe - 64) {
        exe[len] = '\0';
        char *slash = strrchr(exe, '/');
        if (slash) {
            snprintf(slash + 1, sizeof exe - (size_t)(slash + 1 - exe), "%s", candidates[0]);
            Q38Prior *p = q38_profile_open(exe);
            if (p) return p;
        }
    }
#endif
    for (size_t i = 0; i < sizeof candidates / sizeof *candidates; ++i) {
        Q38Prior *p = q38_profile_open(candidates[i]);
        if (p) return p;
    }
    return NULL;
}
#endif

#include "q38_cuda_policy.h"
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#define Q38FX_HOST 0
#define Q38FX_DEV  1
#define Q38FX_BOTH 2
#define Q38FX_PROMO_WIN 64   /* frames the brake looks back on (q38fx_braked) */
/* Each size class has its own eviction lists (COLI_CUDA_CHAIN_PROMOTE_POLICY).
 * FREE slots are vacant. PROB holds recent and untouched slots, with the
 * next victim at the head. PROT groups the rest by frequency. A BUSY slot
 * is being filled. A PIN slot has the only copy of an expert. Neither can
 * be evicted, so they stay off the lists. */
enum { Q38S_NONE = 0, Q38S_FREE, Q38S_PROB, Q38S_PROT, Q38S_BUSY, Q38S_PIN };
#define Q38S_WIN 16
#define Q38S_HB 16
typedef struct { int32_t head, tail, n; } Q38SlruList;
typedef struct {
    Q38SlruList free, prob, main_b[Q38S_HB]; int32_t prot_n; uint32_t cap, elig;
    uint32_t miss[Q38S_WIN], visits[Q38S_WIN], sum_miss, sum_visits, cur_miss, cur_visits;
    uint16_t win_pm;   /* COLI_CUDA_CHAIN_SLRU_ADAPT: Window share in per-mille (50..500), 0 = default */
} Q38SlruClass;
typedef struct { int32_t key; uint8_t first, recent; } Q38SlruCand;
typedef struct { uint64_t key; int32_t id; } Q38SlruSort;
typedef struct { int key, victim, slot; size_t down; } Q38Move;
typedef struct {
    float reuse[Q38_KEYS], demand[Q38_KEYS];
} Q38Turn;
typedef struct {
    Q38Prior *prior;
    struct Q38Recency *rank;
    int ranked, use_suffix, fresh_turn, fetch_only;
    Q38Turn *previous;
    float turn_weight;
    Q38Move *work;
    CcBuf *info;
    int active, applied, split, layer, n, first, recent;
    int predicted_layer, predicted_rows;
    size_t predicted_bytes;
    double margin;
} Q38Placement;
typedef struct {
    int ready, decode, ncls, cap, cands_cap, nl; size_t nk; uint32_t t, stamp;
    Q38SlruClass *cls; int32_t *prev, *next, *lres; uint8_t *st, *scls, *sb, *conv_used;
    uint32_t *last, *seen; uint16_t *pre; Q38SlruCand *cand; int *cand_n; Q38SlruSort *sort_buf;
    uint8_t *ghost; int32_t *gring; int gring_n, gring_h;   /* [nk] 1 evicted from Window, 2 from Main; FIFO of cap keys */
    int had_prior_turn, turn_pre_rows;   /* COLI_CUDA_CHAIN_SLRU_ADAPT=2: prior turn seen + new prefill rows in current turn */
    uint64_t adm_recent, adm_seed, adm_free, rejected, prom_prot, demote_prot, rebuilds;
    uint64_t rd_ar0, rd_as0, rd_af0, rd_rej0, rd_pp0, rd_dp0;
} Q38Slru;

/* A prompt chunk in two lanes (q38fx_chunk_lanes): every buffer that holds a lane's rows between
 * the ops of one step and the next, the other lane's kept here while one lane's ops are recorded
 * (q38fx_lane_use swaps them in); the host's arrays of rows too. */
#define Q38FX_LANE_BUFS(X) X(ws_arena) X(hyper) X(hn) X(low) X(mix) X(mixed) X(inj_a) X(inj_m) X(blk) X(q) X(k) X(v) X(ip) X(ctx) \
    X(qsc) X(sel) X(qkv) X(z) X(ab) X(cv) X(dny) X(lg) X(gs) X(us) X(hs) X(ds) X(sgd) X(keys) X(val) X(gated) X(normv) \
    X(mixd) X(lgd) X(kvd) X(routed) X(emb) X(embd) X(cs) X(pcs) X(gseg) X(nseg) X(dm_ids) X(dm_w) X(dm_idsd) X(dm_wd) \
    X(dm_hid) X(dm_y) X(dm_hy) X(dm_dfl) X(dm_hfl) X(hyper_up)
typedef struct {
#define Q38FX_LB(f) CcBuf *f;
    Q38FX_LANE_BUFS(Q38FX_LB)
#undef Q38FX_LB
    float *host_routed, *host_emb;
    size_t score_rows;
    int rows;   /* the lane's rows: its buffers' strides (kvd's, the routes' by layer) */
} Q38FXLane;
typedef struct {
    int n, ns, nlogits, greedy, pd_now, la_top2;
    uint64_t early_layers;
    int ret_active, ret_vnbanks, kvh, kv16, ple_direct, fuse_mask, skip_wd;
    int attn_mode, attn_nb, score_grid_x, qsa3_tiles, cap, rows;
    unsigned decode_opts;
    uint64_t ptr_hash;
} Q38FXGraphKey;
#define Q38FX_GRAPH_SLOTS 16
#ifndef Q38FX_DM_ROWS
#define Q38FX_DM_ROWS 8
#endif
typedef struct {
    int used;
    uint64_t lru;
    Q38FXGraphKey key;
    void *exec;
} Q38FXGraphSlot;
typedef struct {
    int ok, failed, rows, cap, dev;
    int q38_auto;   /* compatible CUDA GGUF, set once after cc_init */
    int q38_host_auto;  /* subset with bit-exact host dot products */
    int iq4_threads, iq4_us;
    int kvh;                          /* the K/V mirrors in float16 (q38fx_kvh) */
    int nl, head;                     /* every layer, and the final mixer and lm_head */
    size_t prm_floats;
    CcBuf *prm;
    size_t *o_an, *o_mn, *o_qn, *o_kn, *o_iqn, *o_ikn, *o_conv, *o_dn;
    size_t o_fn, o_ple, o_pconv;
    ColiCudaTensor **t_sg;            /* the shared expert's gate row, f32 */
    CcBuf **rec, **ring, **kc, **vc, **ik, **pk;
    CcBuf **rec_snap[Q38_SPEC_SNAPS], **ring_snap[Q38_SPEC_SNAPS];   /* a verify's copies, slot r after row r */
    CcBuf *dn_base_arena, *dn_snap_arena[Q38_SPEC_SNAPS];            /* contiguous DeltaNet state+ring per slot */
    CcBuf *ple_pin_dev; int pin_d2d_valid, pin_ple_len; int64_t pin_ple_hist[2]; /* PinState on the card */
    CcBuf *snap_tab;   /* each layer's copies' device addresses (q38fx_snap_tab): a verify's rows in one dispatch */
    int snap_slots;
    CcBuf *ple_ring;                  /* [ple_nslots][W][SL]: current at ple_slot[0], the copy after row r at ple_slot[1+r] */
    int ple_slot[Q38_SPEC_ROWS], ple_nslots;
    int *kv_valid, *pk_valid, *kv_host_synced, *attn_ord, n_attn;
    /* Reserved host buffers have no live rows until KV growth takes ownership. */
    CcBuf *kv_build[3 * Q38_LAYERS];
    int kv_made, kv_want, kv_shared;
    size_t kv_plane, kv_index;
    int dn_where, host_zero, snap_valid, kv_host_dirty;
    CcBuf *ws_arena;                  /* shared device scratch across mutually exclusive sub-layer phases */
    CcBuf *hyper, *hn, *low, *mix, *mixed, *inj_a, *inj_m, *blk, *q, *k, *v, *ip, *ctx, *qsc, *sel;
    CcBuf *hyper_all;                          /* every row's streams through a prompt run layer by layer (q38fx_forward_lm) */
    /* the streams the hyper-connections read and write (q38fx_gr_read, q38fx_gr_apply, q38fx_ple):
     * hyper, or (hyp) a prompt chunk's rows of hyper_all from row hoff, in place */
    CcBuf *hyp; int hoff;
    /* a group of a segment's chunks whose routed experts run in one call (q38fx_moe_group): their mixed
     * rows, injections, routes and weights, the experts' sums; the groups, their chunks, those that
     * went chunk by chunk after all */
    CcBuf *mg_x, *mg_y, *mg_inj, *mg_ids, *mg_w; unsigned long long mg_groups, mg_chunks, mg_declined;
    CcBuf *hyper_up, *ones_at; int ones_n;     /* a step's streams on their way in (q38fx_hyper_in); the rows of ones written in ones_at */
    /* a lane chunk's layer's pooled experts lane A routes most, copied over for the card's call
     * (q38fx_lane_stage): ls_i the layer (-1 none), ls_e its ls_n experts (ls_mark by expert:
     * left out of the host's serves), ls_ent their entries in mapped memory (ls_cap of them and a
     * zero one), ls_rg the copies of the entries into the table and back */
    int ls_i, ls_n, ls_cap; int *ls_cnt, *ls_e, *ls_cand; uint8_t *ls_mark; CcFetch *ls_fr; CcRegion *ls_rg; CcBuf *ls_ent;
    unsigned long long ls_experts, ls_layers;
    /* Q38_MISS_STAGE (q38fx_ms_stage): a prompt chunk's hybrid layer, the experts the host would compute
     * copied by it into page-locked RAM (ms_bounce) and over the bus into the prompt's staging
     * (dm_stage), the card's call of them on a table of their own (ms_img in mapped memory, ms_tab) into
     * ms_y (in dm_hid after the layer's sum), added to it; ms_want: the layer being served takes it, ms_n its experts */
    CcBuf *ms_bounce, *ms_tab, *ms_img, *ms_y; int *ms_cnt, *ms_cand; uint8_t *ms_mark; void **ms_slot;
    int ms_want, ms_n, ms_bad;
    unsigned long long ms_layers, ms_experts, ms_slots, ms_left; double ms_bytes, ms_copy_ms;
    int ms_seg, *lmh_ids; size_t lmh_cap;   /* Q38_LM_HYBRID: a segment's layer staged once (ms_mark kept), its routes */
    unsigned long long lmh_layers, lmh_prompts; double lmh_route_ms, lmh_stage_ms, lmh_chunk_ms;
    double lm_attn_ms, lm_moe_ms, lm_all_ms;   /* a layer-major prompt's first passes, its other layers' expert passes, all of it */
    CcBuf *ps; int ps_valid, ans_snap_ready, rows_stg_now;   /* a prompt-end snapshot's DeltaNet states and PLE ring, copied down by the frame (q38fx_snap_down) */
    Q38FXLane verify_views;
    CcBuf *verify_store;
    CcBuf *joined_storage, *wide_stage;
    int verify_active;
    Q38FXLane lane2; int lane_cur, lane_rows;  /* a prompt chunk's other lane (q38fx_chunk_lanes), the lane whose buffers are in, the rows its host arrays hold */
    unsigned long long lane_chunks;
    CcBuf *qkv, *z, *ab, *cv, *dny, *lg, *gs, *us, *hs, *ds, *sgd;
    CcBuf *emb, *embd, *keys, *val, *gated, *normv;   /* emb: the PLE rows the host writes, embd: on the device */
    CcBuf *mixd, *lgd, *kvd, *outd, *hypd, *find, *routed, *cs, *pcs;
    CcBuf *outdev, *gpick;   /* a greedy caller's logits on the card and their picks down (q38fx_greedy_ok) */
    unsigned long long greedy_rows;
    CcBuf *gseg, *nseg;               /* a deep verify's PLE rows past its first copy (q38fx_ple) */
    /* the MTP head's layer (index c.layers) on the device (q38fx_mtp_rows): its norms in prm, the
     * embedding rows in (fin), a one per stream (ones), the rows and drafts it ran */
    int mtp_on; size_t o_mtp_emb, o_mtp_hid, o_mtp_mix; CcBuf *fin, *ones;
    /* the head's routed experts in RAM for the pool's server (q38fx_head_pool): gate, up and down of
     * expert e at hd_base + e hd_stride, as the pool lays them; hd_k0 = layers x experts, the head's
     * keys from there (q38fx_srv_where); hd_res: every one in the pool */
    uint8_t *hd_base, *hd_res; size_t hd_stride; int hd_tg, hd_td, hd_k0;
    CcBuf *hd_ids, *hd_w, *hd_idsd, *hd_wd; unsigned long long hd_rows;
    /* or on the card in Q2_0 (q38fx_head_card): hd_dev their bytes, hd_tab their entries */
    CcBuf *hd_dev, *hd_tab; unsigned long long hd_card_rows;
    CcBuf *dv_ids, *dv_y, *dv_x, *dv_pick; unsigned long long dv_drafts;   /* the draft list scored on the card */
    unsigned long long mtp_rows, drafts;
    float *host_routed, *host_emb;
    unsigned long long forwards, frames, fault_at, dec_n;
    double host_ms, wait_ms, dec_wait_ms, dec_host_ms;
    /* the routed experts in the frame (q38fx_dm_*) */
    int dm_on, dm_fmt, dm_gs, dm_read, dm_held;
    int *dm_cap0;   /* the layers' RAM cache slots before q38fx_dm_recheck gave them more (q38fx_dm_caps_back) */
    unsigned dm_epoch, dm_seq;
    CcExpert *dm_host; uint8_t *dm_res, *dm_ran, *dm_dev; int *dm_part;   /* dm_ran: the step's layers that ran so */
    CcBuf *dm_ids, *dm_w, *dm_idsd, *dm_wd, *dm_hid, *dm_y, *dm_hy, *dm_dfl, *dm_hfl, *dm_tab;
    CcBuf *la_lg, *la_ids, *la_w, *la_idsd;   /* Q38_LOOKAHEAD / COLI_CUDA_LOOKAHEAD_TOP2: next-layer route buffers */
    float la_hit_ema; int la_hit_init;
    struct Q38FXLa *la;                          /* its reader thread (q38fx_la_*) */
    CcBuf *dm_tabu, *dm_tabdu;   /* dm_tab and dm_tabd in mapped memory: a settle's changed entries copied from there (q38fx_promote_settle) */
    /* pool_cpu: a decode step's pooled experts on the CPU (q38fx_dm_serve), from the decode table
     * dm_tabd that lacks them (dm_partd: a layer with any such slot); pc_*: the CPU's scratch */
    CcBuf *dm_tabd; int *dm_partd, pool_cpu, pc_cap; float *pc_gu, *pc_hh, *pc_dn;
    unsigned long long pc_pairs; double pc_ms;
    struct Q38FXSrv *srv; unsigned long long sv_jobs, sv_slots, sv_ns;   /* the pool's server (q38fx_srv_*) and its books merged so far */
    /* pc_prompt: a short prompt's chunks take the decode table too, their pooled slots on the CPU
     * by expert (q38fx_pool_groups) instead of every pooled expert staged over the bus; pg_*: the
     * scratch (slots in expert order, their gathered rows, an activation per expert) */
    int pc_prompt, dm_dev_cap, pg_cap, pg_ecap, pg_qcap, pg_scap; int *pg_a, *pg_pos, *pg_start, *pg_o; const uint8_t **pg_g;
    float *pg_x, *pg_gu, *pg_hh, *pg_dn; gq_act *pg_ax, *pg_ah;
    unsigned long long pg_pairs, pg_groups; double pg_ms;
    /* the choice (q38fx_pc_take): the bus's rate and a pooled slot's CPU time as measured at the
     * pool's start (q38fx_bus_probe, q38fx_cpu_probe), the routes the pool takes by the history, the bytes a chunk
     * stages; the prompts that took the CPU and those that staged */
    double pc_bus_gbs, pc_slot_us, pc_frac0, pc_stage_bytes;
    double host_bus_gbs;
    double prefetch_gbs;  /* measured host-to-device throughput for this chain */
    int pc_team;                         /* the grouped kernel's team the probe kept */
    unsigned long long pc_took, pc_staged;
    unsigned long long dm_steps, dm_hyb, dm_pairs;   /* layer steps in the frame, the hybrid ones, slots the host computed */
    double dm_host_ms, dm_spin_ms;
    /* a hybrid layer of a decode step without a slot of the host's: the device goes on without the
     * host's word (q38fx_dm_skips; dm_skip_on: the backend has cc_wait_host_if), dm_skip such steps */
    int dm_skip_on; unsigned long long dm_skip, sv_skips;
    /* a decode step's pooled experts: the CPU's or the bus's (q38fx_pd_*). pd_mode 0 measured, 1 the
     * CPU's, 2 the bus's; pd_dec 1 once decided (pd_bus), pd_now this forward's (1: the bus);
     * pd_stg the staging given to cc_moe; the round's steps (pd_k from pd_k0) and times by path
     * and rows, the next round at pd_next */
    int pd_mode, pd_dec, pd_bus, pd_now, pd_stg, pd_rounds, pd_st_n; size_t pd_st_slot;
    unsigned long long pd_k, pd_k0, pd_next;
    double pd_t[2][16], pd_ms[2]; int pd_n[2][16], pd_rows;
    /* the host pool (q38fx_pool_init): pool_n experts in pool_nb buffers of pool_per, pool_of[l*E+e] its slot or -1 */
    int pool_uva;   /* every host pool block has identical CPU and device addresses */
    CcBuf *fixed_buf; CcExpert *fixed_table; size_t fixed_bytes, score_credit; int fixed_n, fixed_batch;
    CcBuf **pool_buf; int pool_nb, pool_per, pool_n, pool_local; size_t pool_stride; int32_t *pool_of;
    /* the pool packed at each layer's own expert size (NULL: places of the largest layer's): a
     * place's block and offset in it, each layer's expert bytes there and in a staging */
    int32_t *pool_bi; uint32_t *pool_bo; size_t *pool_lst;
    CcBuf *pool_stage, *dec_stage;   /* a decode step's pooled experts copied here first (pool_stage, or dm_stage reused) */
    /* a prompt chunk's: a layer's pooled experts copied to dm_stage (cc_fetch) while the layers before it run */
    CcBuf *dm_stage, *dm_tabb; CcExpert *dm_hostb; CcFetch *dm_fr; int *dm_fro, *dm_frn, dm_stage_cap;
    size_t *dm_iv;                       /* layer i's places in dm_stage: bytes [iv[4i], iv[4i+1]) and [iv[4i+2], iv[4i+3]) (q38fx_stage_table) */
    /* Gate/up and down have separate copy queues. Four host windows let
     * prefill prepare one batch while the device reads another. */
    CcFetch *dm_fr_gu, *dm_fr_d; int *dm_fro_gu, *dm_frn_gu, *dm_fro_d, *dm_frn_d, *dm_staged_ord;
    size_t *dm_iv_gu, *dm_iv_d; int dm_fifo_built, lm_phase_rows;
    int lm_gu_count[Q38_LAYERS][4];  /* arena tail, routed output, normalization, value window */
    int lm_down_ahead[Q38_LAYERS];  /* first down copies sent during gate/up */
    CcBuf *lm_gu_tail;
    const void *lm_gu_output;
    size_t dm_fifo_bytes;  /* complete off-card pass, zero if any layer spills */
    /* RouteGate prefetches frequent experts and stages the other picks
     * on demand. A copy left intact at the end of prefill can be promoted. */
    CcBuf *dm_tab_rg, *dm_stage_rg; CcExpert *dm_host_rg; CcFetch *dm_rg_fr;
    int *dm_rg_fro, *dm_rg_frn, *dm_rg_ord;
    size_t dm_rg_ce_bytes, dm_rg_bank_bytes, dm_rg_built_sz;
    int dm_rg_built, dm_rg_built_r, dm_rg_built_mb, dm_rg_nlayers, lm_rg_active, prefill_stage_valid;
    CcBuf *cs_win[4], *pcs_win[4], *dm_idsd_win[4];
    struct { const void *ptr; int b0, nb, half_, R; float theta; } pcs_cache[6];
    int pcs_cache_w;
    unsigned long long dm_early, dm_early_bytes;   /* the copies started beside the layer before's experts (q38fx_stage_part) */
    CcBuf *dm_stage_down;    /* optional down-only FIFO in the backed end of the arena */
    CcBuf *dm_stage_saved;   /* decode buffer while a grouped prefill uses a backed slice */
    size_t dm_stage_size;                /* dm_stage's bytes */
    unsigned long long dm_staged; double dm_stage_bytes;
    unsigned long long lm_forwards;            /* prompts run layer by layer */
    /* adaptive promotion (q38fx_promote_*): the tier's arena is the chain's (own) */
    int own, promo_rate, stage_dirty;
    char *ar_base; size_t ar_slot, ar_off_u, ar_off_d; int ar_n;
    /* the exact arena (qt_chain_arena_exact; ar_soff NULL: slots of one size): a slot's byte offset
     * (ar_cap at most), each layer's slot bytes, gate/up/down offsets and size class, a class's slots,
     * the bytes carved (ar_bump) of the arena's */
    size_t *ar_soff, ar_bump, ar_bytes; const size_t *ar_lsl, *ar_lou, *ar_lod; const int *ar_lcls;
    int ar_cap, ar_ncls, **ar_cls, *ar_cn, *ar_cc;
    uint8_t *ar_rcls; size_t ar_csl[64], ar_loan_bytes;
    CcBuf *ar_view, *dm_hid_base;
    CcBuf **kc_base, **vc_base, **ik_base, **pk_base; int base_kv_cap;
    CcBuf *kv_window_k, *kv_window_v;   /* one layer of a mapped long context */
    int kv_window_layer, kv_window_end;
    CcBuf *kv_tags;  /* tail of the key window during single-row decode only */
    CcBuf *kv_stage_store;  /* parent of the decode bank and both mapped KV windows */
    int kv_span, kv_next;
    size_t score_rows;
    int score_cap, score_short;   /* logical QSA capacity across forwards, independent of mapped KV */
    size_t ar_kv_lo, ar_perm_lo, ar_scratch_lo, ar_floor;
    int ar_scratch_active, ar_hid_loan, ar_input_rows, ar_output_rows, ar_min_cols, ar_window_io;
    size_t ar_pinned;   /* end of the last expert whose only copy is on the card */
    int32_t *vslot, *owner;              /* [L*E] an expert's slot (-1), [ar_n] a slot's expert (-1) */
    int init_ar_n, *init_cn; size_t init_ar_bump; int32_t *init_owner;
    int exchanged;  /* device-only expert slots moved since the last reset */
    uint8_t *busy;                       /* [ar_n] a newcomer's bytes on their way */
    uint32_t *heat; uint32_t heat_tick;  /* [L*E] this conversation's routes, halved every Q38FX_DECAY rows */
    int promo_cursor, settle_pend;       /* round-robin layer cursor; table rewrites queued for the next frame */
    struct Q38FXPend { int k, slot; unsigned ticket; int ring; int d2d; } *pend; int npend, cpend;   /* d2d: its bytes come from the retained stage */
    /* The decode stage survives from one layer to the next. The kernel
     * records the copies in mapped host memory. Later layers may overwrite
     * the tail ring, so a promotion needs the surviving offset, the frame's
     * epoch and the current binding. chg_mark keeps duplicate entries out
     * of chg. */
    CcBuf *ret_layer, *ret_end; int ret_layer_cap, ret_frame_active; size_t ret_total_bytes, ret_tail_bytes;
    uint64_t ret_epoch; uint32_t ret_binding; uint64_t *surv_epoch; size_t *surv_off; uint8_t *chg_mark;
    /* Region B of dec_stage holds the direct-mapped verification banks. */
    CcBuf *ret_vtags, *ret_voff, *ret_vbase; int ret_vnbanks, ret_vpar, ret_vbase_nb; size_t ret_vbase_total;
    uint64_t *ret_vbase_h; int32_t *vb_occ; uint32_t vb_occ_binding;
    uint64_t vb_reuse, vb_reuse_bytes, rd_vbr0, rd_vbb0;
    int retain_by_age;
    uint64_t early_layers, early_routes0, early_pool0, early_bytes, early_hits, early_sent;
    double sg_frame_bytes;
    uint64_t promo_d2d, promo_h2d, promo_defer, promo_surv, promo_audit_bad;
    uint64_t rd_pd2d0, rd_ph2d0, rd_pdef0, rd_psurv0, rd_paud0;
    Q38Placement placement;
    int wide_group;   /* full layer group with room left for resident experts */
    int prompt_end;   /* exclusive end of the current served request */
    int final_group;  /* only the final logit suffix consumes this group's residuals */
    int fill_tail;    /* the final MLP actually used the short workspace */
    int last_only;   /* no consumer of earlier rows after the final router */
    Q38Slru slru;                        /* eviction lists by slot size */
    /* promotion with a partial pool (the SSD's regime, q38fx_promote_partial_on): an expert neither the card nor
     * the pool holds comes up from the file (its raw blocks read into pr_stage, a ring of page-locked places, then
     * over the bus), and a victim the pool lacks goes back to the host's step (dm_res 0) */
    int promo_partial, pr_nslots; CcBuf *pr_stage; size_t pr_slot_bytes; unsigned *pr_ticket;
    uint8_t *pr_fly;                     /* [L*E] an expert from the file on its way: the host's still (dm_res 0) until it lands */
    int pr_n, pr_i[64], pr_e[64], pr_ring[64]; int64_t pr_gb[64], pr_db[64];   /* a batch's reads from the file, made together */
    unsigned long long host_misses, pr_from_file;
    int32_t *chg; int nchg;              /* table entries rewritten since the last write ([L*E] at most) */
    unsigned rng;
    unsigned long long promos, promo_victims;
    unsigned long long pool_reads;   /* slots a step's table read from the pool */
    /* the brake (q38fx_braked): the routes and pool reads of the last Q38FX_PROMO_WIN frames;
     * at promo_hits percent on the card or more nothing moves (the baselines: the counters at
     * the last frame that was looked at) */
    int promo_hits, pr_wi, pr_wn; unsigned pr_wroute[Q38FX_PROMO_WIN], pr_wmiss[Q38FX_PROMO_WIN];
    unsigned long long routes, pr_routes0, pr_reads0, pr_braked;
    int ple_direct_ready;
    int last_stg[24]; int last_stg_w;
    FILE *rd_fp; int rd_phase;
    uint64_t rd_route_fnv[3], rd_m_act[3], rd_u_bytes[3], rd_promo_bytes[3], rd_promo_in_stg[3];
    uint64_t rd_promo_h2d_bytes[3], rd_promo_d2d_bytes[3];
    int lm_tail_stg;
    uint64_t rd_r0[2], rd_p0[2], rd_m0[2], rd_pr0[2], rd_pv0[2], rd_pb0[2], rd_fr0[2];
    uint64_t dm_wd_skipped, dm_wd_copied, rd_wds0, rd_wdc0;   /* decode layers whose dead dm_wd copy was skipped / still made (COLI_CUDA_SKIP_DEAD_WD) */
    double rd_w0[2];
    /* KV_SLOTS > 1 (qwen38.c's serve_mux): a place a conversation, its K/V, index and pooled keys, DeltaNet
     * state and PLE ring on the card (q38fx_conv_*); conv_cur the place the chain's arrays are now; a
     * multiplexed step's rows and their places (q38fx_mux_step) */
    struct Q38fxConv *conv; int nconv, conv_cur, conv_full;
    unsigned long long conv_clock, conv_handed, mux_steps, mux_rows, mux_host_steps;
    const Q38Row *mx_rows; struct Q38fxConv **mx_conv;
    CcBuf *mx_pcs[16];   /* a row's pooled keys' angles (q38fx_attention_mx): the host writes them before the frame runs */
    /* Decode and verify graphs, their step parameters and cache counters. */
    CcBuf *s1_step_up, *s1_step_dev;
    int s1_prewarmed, s1_prewarm_nb;
    Q38FXGraphSlot gr_slots[Q38FX_GRAPH_SLOTS];
    uint64_t gr_clock, gr_hits, gr_misses, gr_captures, gr_failed, gr_inval;
    size_t gr_capture_bytes; /* largest observed allocation on a cache miss */
    int gr_cached_slots;     /* live count before a graph free stayed in the driver */
    uint64_t rd_gh0, rd_gm0, rd_gc0, rd_gf0;
    int s1_sh_late;
} Q38FlashChain;

/* A reset can change the graph settings without reloading the model. */
static int q38fx_graph_on(void)      { const char *e = getenv("COLI_CUDA_GRAPH");          return !(e && *e == '0'); }
static int q38fx_graph_slots_cap(void) {
    const char *e = getenv("COLI_CUDA_GRAPH_SLOTS");
    int v = (e && *e) ? atoi(e) : 16;
    return v < 1 ? 1 : v > Q38FX_GRAPH_SLOTS ? Q38FX_GRAPH_SLOTS : v;
}
static int q38fx_dfuse_on(void)      { const char *e = getenv("COLI_CUDA_DEC_FUSE");       return !(e && *e == '0'); }
static int q38fx_dfuse_hc_on(void)   { if (!q38fx_dfuse_on()) return 0; const char *e = getenv("COLI_CUDA_DEC_FUSE_HC");   return !(e && *e == '0'); }
static int q38fx_dfuse_attn_on(void) { if (!q38fx_dfuse_on()) return 0; const char *e = getenv("COLI_CUDA_DEC_FUSE_ATTN"); return !(e && *e == '0'); }
static int q38fx_dfuse_dn_on(void)   { if (!q38fx_dfuse_on()) return 0; const char *e = getenv("COLI_CUDA_DEC_FUSE_DN");   return !(e && *e == '0'); }
static int q38fx_dfuse_moe_on(void)  { if (!q38fx_dfuse_on()) return 0; const char *e = getenv("COLI_CUDA_DEC_FUSE_MOE");  return !(e && *e == '0'); }
static int q38fx_bd_cs_on(void)      { const char *e = getenv("COLI_CUDA_BD_CS"); return e && *e == '1'; }
static int q38fx_moe_direct_slot_on(void) { const char *e = getenv("COLI_CUDA_MOE_DIRECT_SLOT"); return !(e && *e == '0'); }
static int q38fx_stage_mode_val(void) {
    const char *e = getenv("COLI_CUDA_STAGE_MODE");
    if (!e || !*e) return 3;
    int m = atoi(e);
    return (m >= 0 && m <= 3) ? m : 3;
}
static int q38fx_shared_late_join_on(void) { const char *e = getenv("COLI_CUDA_SHARED_LATE_JOIN"); return !(e && *e == '0'); }
static int q38fx_dnrec_fast_on(void)       { const char *e = getenv("COLI_CUDA_DNREC_FAST");       return !(e && *e == '0'); }
static int q38fx_fuse_hcmix_on(void)       { const char *e = getenv("COLI_CUDA_FUSE_HCMIX");       return !(e && *e == '0'); }
static int q38fx_multi_proj_on(void)       { const char *e = getenv("COLI_CUDA_MULTI_PROJ");       return !(e && *e == '0'); }
static int q38fx_side_mixer_on(void)       { const char *e = getenv("COLI_CUDA_SIDE_MIXER");       return !(e && *e == '0'); }
static int q38fx_moe_gu_pair2_on(void)     { const char *e = getenv("COLI_CUDA_MOE_GU_PAIR2");     return !(e && *e == '0'); }
static int q38fx_moe_preq_bdx_on(void)     { const char *e = getenv("COLI_CUDA_MOE_PREQ_BDX");     return !(e && *e == '0'); }
static int q38fx_moe_l2_evict_on(void)     { const char *e = getenv("COLI_CUDA_MOE_L2_EVICT");     return !(e && *e == '0'); }
static int q38fx_qsa_overlap_on(void)      { const char *e = getenv("COLI_CUDA_QSA_OVERLAP");      return !(e && *e == '0'); }
static int q38fx_pcie_arbiter_on(void)     { const char *e = getenv("COLI_CUDA_PCIE_ARBITER");     return !(e && *e == '0'); }
/* A reset may change kernel choices without changing buffer addresses.
 * A captured graph must match every such option on replay. */
static unsigned q38fx_decode_opts(void) {
    const char *names[] = { "COLI_CUDA_Q38_TRUNK_STAGE", "COLI_CUDA_Q38_HC_STAGE", "COLI_CUDA_Q38_GU",
                            "COLI_CUDA_Q38_DOWN", "COLI_CUDA_STAGE_PASS_ON_STG" };
    unsigned options = 0;
    for (unsigned j = 0; j < sizeof names / sizeof *names; j++) {
        const char *e = getenv(names[j]);
        if (!e || *e != '0') options |= 1u << j;
    }
    if (q38_cuda_split_stage()) options |= 1u << 5;
    if (q38_cuda_warp_route()) options |= 1u << 6;
    if (q38_cuda_warp_stage()) options |= 1u << 7;
    if (q38_cuda_hc_batch()) options |= 1u << 8;
    options |= q38_cuda_hc_pair_mode() << 9;
    if (q38_cuda_option("COLI_CUDA_Q38_GU_COMPACT", q38_cuda_auto())) options |= 1u << 11;
    if (q38_cuda_option("COLI_CUDA_QSA_REG", q38_cuda_auto())) options |= 1u << 12;
    if (q38_cuda_option("COLI_CUDA_Q38_SUM_FULL", q38_cuda_auto())) options |= 1u << 13;
    if (q38_cuda_option("COLI_CUDA_Q38_DOWN_PACK", q38_cuda_auto())) options |= 1u << 14;
    if (q38_cuda_option("COLI_CUDA_Q38_QSA_RADIX", q38_cuda_auto())) options |= 1u << 15;
    return options;
}
static int q38fx_routegate_max_s(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_ROUTEGATE");
    if (!e || !*e) return 4096;
    int v = atoi(e);
    if (v <= 0) return 0;
    return v == 1 ? 4096 : v;
}
static int q38fx_routegate_r_env(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_ROUTEGATE_R");
    if (!e || !*e) return 0;
    int v = atoi(e);
    return v > 0 ? v : 0;
}
static int q38fx_prefill_d2d_mode(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_PREFILL_D2D");
    if (!e || !*e) return 1;
    int v = atoi(e);
    return (v >= 0 && v <= 2) ? v : 1;
}
static int q38fx_cs_omp_on(void)         { const char *e = getenv("COLI_CUDA_CHAIN_CS_OMP");         return !(e && *e == '0'); }
static int q38fx_embed_bcast_on(void)    { const char *e = getenv("COLI_CUDA_EMBED_BCAST");          return !(e && *e == '0'); }
static int q38fx_p1_early_async_on(void) { const char *e = getenv("COLI_CUDA_CHAIN_P1_EARLY_ASYNC"); return !(e && *e == '0'); }
static int q38fx_pin_d2d_on(void)        { const char *e = getenv("COLI_CUDA_CHAIN_PIN_D2D");        return !(e && *e == '0'); }
static int q38fx_attn_prep_warp_on(void) { const char *e = getenv("COLI_CUDA_ATTN_PREP_WARP");     return !(e && *e == '0'); }
static int q38fx_hcmix_dual_f16_on(void) { const char *e = getenv("COLI_CUDA_HCMIX_DUAL_F16");     return !(e && *e == '0'); }
static int q38fx_moe_hc_apply_fused_on(void) { const char *e = getenv("COLI_CUDA_MOE_HC_APPLY_FUSED"); return !(e && *e == '0'); }
static void q38fx_graph_drop(Q38FlashChain *ch, int keep_cap) {
    if (!ch) return;
    int any = 0;
    for (int k = 0; k < Q38FX_GRAPH_SLOTS; k++) {
        const Q38FXGraphSlot *slot = &ch->gr_slots[k];
        if (keep_cap > 0 && slot->used && slot->exec && slot->key.cap == keep_cap) continue;
        if (slot->exec) { cc_graph_free(slot->exec); any = 1; }
        memset(&ch->gr_slots[k], 0, sizeof ch->gr_slots[k]);
    }
    if (any) ch->gr_inval++;
}
static void q38fx_graph_invalidate(Q38FlashChain *ch) { q38fx_graph_drop(ch, 0); }
/* The old graph and the replacement need not be resident simultaneously.
 * The previous step has completed before a new recording can start. Prefer
 * empty slots, otherwise evict in LRU order. Also consider entries outside a
 * newly reduced slot limit when reclaiming space. */
static int q38fx_graph_victim(const Q38FlashChain *ch, int cap, int prefer_empty) {
    int oldest = -1;
    for (int i = 0; i < cap; i++) {
        const Q38FXGraphSlot *slot = &ch->gr_slots[i];
        if (!slot->exec) {
            if (prefer_empty) return i;
        } else if (oldest < 0 || slot->lru < ch->gr_slots[oldest].lru) oldest = i;
    }
    return oldest;
}
static void q38fx_graph_evict(Q38FlashChain *ch, int i) {
    if (ch->gr_slots[i].exec) cc_graph_free(ch->gr_slots[i].exec);
    memset(&ch->gr_slots[i], 0, sizeof ch->gr_slots[i]);
}
/* Query VRAM only on a miss. A driver may retain graph storage even after
 * the KV arena returns a loan. In that case the free byte count can stay
 * low across many requests. Permit refilling previously observed slots
 * before discarding another live graph. Forget the hint on capture failure. */
static size_t q38fx_graph_prepare(Q38FlashChain *ch, int cap) {
    const int slot = q38fx_graph_victim(ch, cap, 1);
    int replace = slot >= 0 && ch->gr_slots[slot].exec;
    size_t avail, total;
    if (!ch->q38_auto || !coli_cuda_mem_info(ch->dev, &avail, &total)) {
        if (replace) q38fx_graph_evict(ch, slot);
        return 0;
    }
    int live = 0;
    for (int i = 0; i < Q38FX_GRAPH_SLOTS; i++) live += ch->gr_slots[i].exec != NULL;
    /* Keep a margin beyond the largest observed capture. A different
     * verification width can allocate more than all previous entries. */
    const size_t margin = (size_t)40 << 20;
    while (replace || ((avail < margin || avail - margin < ch->gr_capture_bytes) && live >= ch->gr_cached_slots)) {
        const int oldest = replace ? slot : q38fx_graph_victim(ch, Q38FX_GRAPH_SLOTS, 0);
        if (oldest < 0) break;
        q38fx_graph_evict(ch, oldest);
        const size_t before = avail;
        if (!coli_cuda_mem_info(ch->dev, &avail, &total)) return 0;
        if (avail <= before) {
            if (live > ch->gr_cached_slots) ch->gr_cached_slots = live;
            break;
        }
        replace = 0;
        live--;
    }
    return avail;
}
static void q38fx_graph_learn(Q38FlashChain *ch, size_t before) {
    size_t after, total;
    if (!before || !coli_cuda_mem_info(ch->dev, &after, &total) || after >= before) return;
    if (before - after > ch->gr_capture_bytes) ch->gr_capture_bytes = before - after;
}
/* A KV loan replaces only non-owning views into the arena. The base
 * allocations stay live. Keep their graphs across this transition, and
 * still require the complete launch key and buffer addresses on replay.
 * Owning allocations and conversation changes always use full invalidation. */
static void q38fx_graph_switch(Q38FlashChain *ch) {
    const int keep = ch->placement.prior && ch->ar_view && ch->kc_base && !ch->mtp_on &&
                     g_q38_mux_slots <= 1;
    q38fx_graph_drop(ch, keep ? ch->base_kv_cap : 0);
}
typedef struct Q38fxConv {
    int slot; unsigned long long used;
    CcBuf **rec, **ring, **kc, **vc, **ik, **pk, *ple_ring;
    int *kv_valid, *pk_valid, *kv_host_synced, cap, dn_where, host_zero;
} Q38fxConv;
static Q38FlashChain *q38fx_of(Model *m) { return (Q38FlashChain *)m->flash_chain; }
/* layer i is an attention layer: the MTP head's (i == c.layers) is */
static int q38fx_attn_at(const Cfg *c, int i) { return i < c->layers ? c->is_attn[i] != 0 : 1; }
/* the MTP head's layer beside the chain: the model has the head, Q38_MTP=0 does not turn it off and
 * Q38_MTP_CHAIN=0 does not keep it on the CPU (unset, the engine keeps its drafts where the head's
 * routed experts reached the card too: q38fx_head_on_card) */
static int q38fx_mtp_planned(Model *m) {
    const char *e = getenv("Q38_MTP"), *k = getenv("Q38_MTP_CHAIN");
    return m->mtp && !(e && *e == '0') && !(k && *k == '0');
}
static int q38fx_dm_able(Q38FlashChain *ch, Model *m);
static int q38fx_head_card(Q38FlashChain *ch, Model *m);
/* the MTP head's layer and its routed experts on the card (q38fx_head_card) */
static int q38fx_head_on_card(Model *m) { Q38FlashChain *ch = q38fx_of(m); return ch && ch->ok && ch->mtp_on && ch->hd_tab; }
static unsigned long long g_q38fx_mtp_rows;   /* the MTP head's rows the chain ran, every model (tests) */

/* COLI_CUDA_CHAIN=1 asks for the chain, 0 turns it off; unset, on for a GGUF (without it the
 * experts the card leaves run on the CPU, a round trip a matrix: Qwen3.8-Flash-Next IQ2_XS on
 * an RTX PRO 4000, prompt 19-21 and decode 11.6 tok/s, against 185-187 and 47-48 with it) */
static int q38fx_env_on(void) { const char *e = getenv("COLI_CUDA_CHAIN"); return e && *e ? *e == '1' : g_q38_gguf; }
/* The small working set trades attention rows for a larger expert
 * arena. Recover the bandwidth during the expert pass by grouping
 * rows only while a host-backed tail is available. */
enum { Q38FX_SHORT_ROWS = 256, Q38FX_SHORT_GROUP = 3072, Q38FX_WINDOW_GROUP = 4096, Q38FX_SHORT_STAGE_MIB = 64 };
static int q38fx_rows_env(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_ROWS");
    /* a chunk reads every pooled expert over the bus once: at 512 rows a 1628-token prompt read them four times
     * (90.8 GB on an RTX 4090), at 2048 once (22.8 GB), 148.7 -> 352.4 tok/s. Each row keeps ~0.6 MiB of the
     * card for the chain (q38fx_reserve_bytes): 2048 rows hold 0.9 GiB more than 512, fewer experts there */
    const int planned = g_q38fx_rows_plan > 0 ? g_q38fx_rows_plan : 2048;
    int r = e && *e ? atoi(e) : (g_q38fx_compact ? Q38FX_SHORT_ROWS : planned);
    return r < 1 ? 1 : r > 8192 ? 8192 : r;
}
/* Only storage and prewarming see the full reservation. Forwards,
 * split points and automatic checkpoints use q38fx_rows_env(). */
static int q38fx_storage_rows(void) {
    const char *rows = getenv("COLI_CUDA_CHAIN_ROWS");
    const int n = q38fx_rows_env();
    if ((rows && *rows) || g_q38fx_compact || g_q38fx_mapped_stage ||
        n != g_q38fx_rows_plan || n >= g_q38fx_mapped_scratch) return n;
    return g_q38fx_mapped_scratch;
}
/* COLI_CUDA_CHAIN_LAYERWISE (q38fx_forward_lm): 0 chunk by chunk */
static int q38fx_layer_major(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LAYERWISE"); on = !(e && *e == '0'); }
    return on;
}
/* a prompt run layer by layer goes in segments of this many rows (whole chunks, at least one):
 * a segment's streams on the device (hyper_all) stay bounded whatever the prompt's length.
 * COLI_CUDA_CHAIN_LAYERWISE_ROWS sets it (tests: two segments of a short prompt) */
enum { Q38_GROUP_ROWS = 65536, Q38_GROUP_MIN = 49152, Q38_GROUP_STEP = 8192 };
static int q38fx_lm32k_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_Q38_LM_32K"); on = !(e && *e == '0'); }
    return on;
}
static int q38fx_lm_rows(void) {
    static int r = -1;
    if (r < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS"); r = e && atoi(e) > 0 ? atoi(e) : (q38fx_lm32k_on() ? 32768 : 8192); }
    return r;
}
static int q38fx_arena_loan_on(void) {
    const char *e = getenv("COLI_CUDA_ARENA_LOAN");
    return !(e && *e == '0');
}
static int q38fx_usable_ar_n(const Q38FlashChain *ch);
static int q38fx_hi_res(const Q38FlashChain *ch, const Model *m);
/* A layer-major segment may take a short tail in addition to its full
 * chunks. The more experts the card holds, the less a second trip through
 * the layers costs. Recheck the override after a reset. */
static int q38fx_lm_tail_for(const Q38FlashChain *ch, const Model *m) {
    const char *e = getenv("COLI_CUDA_CHAIN_LM_TAIL");
    if (e && *e) { int v = atoi(e); return v > 0 ? v : 0; }
    /* A short second chunk still shares its staged weights with the first.
     * Keep the grouped path so the previous turn can guide the next fetch. */
    if (ch && ch->placement.turn_weight > 0.f) return 0;
    if (ch && ch->own && m && m->c.layers > 0 && m->c.experts > 0) {
        double all = (double)m->c.layers * (double)m->c.experts;
        double on = (double)q38fx_usable_ar_n(ch) / all;
        if (on < 0.0) on = 0.0;
        if (on > 0.70) on = 0.70;
        int v = (int)(1550.0 * (1.0 - on) + 0.5);
        return v < 512 ? 512 : (v > 1536 ? 1536 : v);
    }
    return 1024;
}
static int q38fx_lm_tail(void) { return q38fx_lm_tail_for(NULL, NULL); }
/* If the stage cannot hold every missing expert, pick by frequency
 * first. Then sort the winners by pool offset to copy adjacent runs. */
static int q38fx_stage_hot_first_on(void) {
    const char *e = getenv("COLI_CUDA_STAGE_HOT_FIRST");
    return !(e && *e == '0');
}
/* a prompt of up to this many rows may compute its pooled experts on the CPU (q38fx_pool_groups)
 * while the card computes its own (q38fx_pc_take decides): COLI_CUDA_CHAIN_POOL_CPU_ROWS sets
 * it, 0 stages them all over the bus as a longer prompt's chunks do */
#define Q38FX_PC_ROWS 2048
/* the CPU where its estimate is at most this many times the bus's copy: its share overlaps the
 * card's own experts, the copy the layers before. Qwen3.8-Flash-Next IQ2_XS on an RTX PRO 4000
 * (PCIe 4.0 x8, 11.8 GB/s, 14 cores): at 1912 rows the CPU's estimate was 1.41 times the copy's
 * and the prompt still 3.5% faster (418 -> 433 tok/s), at 452 rows 214 -> 406 */
#define Q38FX_PC_BUS 1.5
static int q38fx_pc_rows(void) {
    static int r = -1;
    if (r < 0) { const char *e = getenv("COLI_CUDA_CHAIN_POOL_CPU_ROWS"); r = e && *e ? atoi(e) : Q38FX_PC_ROWS; if (r < 0) r = 0; }
    return r;
}
static void q38fx_fatal(const char *what) {
    fprintf(stderr, "[chain] qwen38: %s -- stopping (COLI_CUDA_CHAIN=0 keeps the state on the CPU)\n", what);
    exit(1);
}
static int q38fx_geometry_ok(const Cfg *c) {
    int attn = 0, dn = 0, kd = c->dn_kdim;
    int kd_ok = kd == 4 || kd == 8 || kd == 16 || kd == 32 || kd == 64 || kd == 128 || kd == 256;
    for (int i = 0; i < c->layers; i++) { if (c->is_attn[i]) attn = 1; else dn = 1; }
    if (attn && (c->head_dim > 256 || c->q_heads % c->kv_heads || (c->rotary_dim & 1) || c->rotary_dim > c->head_dim ||
                 c->idx_kheads != 1 || c->idx_dim > 256 || c->rotary_dim > c->idx_dim || c->idx_ratio < 1)) return 0;
    if (dn && (c->dn_vdim > 128 || !kd_ok || c->dn_convk < 2 || c->dn_convk > 9 || c->dn_vheads % c->dn_kheads)) return 0;
    if (c->ple_layer >= 0 && c->ple_layer < c->layers && (c->ple_convk - 1) * c->ngram_size > 32) return 0;
    return c->hc_count > 0 && c->hc_width == c->hc_count * c->hidden;
}
static size_t q38fx_ple_cells(const Cfg *c) { return (size_t)c->hc_width * (c->ple_convk - 1) * c->ngram_size; }
static int q38fx_selrow(const Cfg *c) { return 1 + c->idx_budget + c->idx_ratio - 1; }
static size_t q38fx_kv_stride(Q38FlashChain *ch, const Cfg *c) {   /* per attention layer in kvd: K, V, IK rows */
    return (size_t)ch->rows * (2 * (size_t)c->kv_heads * c->head_dim + c->idx_dim);
}

#include "q38_flash_layers.h"
#include "q38_flash_residency.h"
