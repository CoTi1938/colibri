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
#include "q38_mma.h"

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

/* Building the host pool.
 *
 * q38fx_pool_init_ex can place the card's experts and fill the host pool
 * in one pass. Otherwise it starts with the tier's existing placement.
 * Popularity decides which experts get space. File order lets the loader
 * read neighbouring weights together. */
typedef struct { int i, e; uint32_t n; int slot; } Q38FXHot;
static int q38fx_hot_cmp(const void *a, const void *b) {
    const Q38FXHot *x = (const Q38FXHot *)a, *y = (const Q38FXHot *)b;
    if (x->n != y->n) return x->n > y->n ? -1 : 1;
    return x->i != y->i ? x->i - y->i : x->e - y->e;
}
static int q38fx_layer_cmp(const void *a, const void *b) {
    const Q38FXHot *x = (const Q38FXHot *)a, *y = (const Q38FXHot *)b;
    return x->i != y->i ? x->i - y->i : x->e - y->e;
}
/* The tier numbers an exact slot in 256-byte units, a fixed slot in
 * multiples of its stride. Both are monotonic in the device address. */
static int q38fx_tail_cmp(const void *a, const void *b) {
    const Q38FXHot *x = (const Q38FXHot *)a, *y = (const Q38FXHot *)b;
    return (x->slot < y->slot) - (x->slot > y->slot);
}
/* RAM_GB is a decimal process budget. MemAvailable already excludes
 * resident allocations. Subtract them only from the process limit. */
static double q38fx_pool_room(double available, double gb, double used) {
    if (!(available > 0.) || !isfinite(available)) return 0.;
    if (!(gb > 0.) || !isfinite(gb)) return available;
    if (!(used >= 0.) || used >= gb * 1.e9) return 0.;
    const double room = gb * 1.e9 - used;
    return room < available ? room : available;
}
static double q38fx_pool_resident(void) {
#if defined(__linux__)
    /* A cold start may already have freed the tier's upload buffers. */
    FILE *f = fopen("/proc/self/status", "r");
    if (f) {
        char line[256]; double rss = 0., pt = 0.;
        while (fgets(line, sizeof line, f)) {
            if (sscanf(line, "VmRSS: %lf", &rss) == 1) continue;
            if (sscanf(line, "VmPTE: %lf", &pt) == 1) break;
        }
        fclose(f);
        if (rss > 0.) return (rss + pt) * 1024.;
    }
#endif
    return compat_rss_gb() * 1073741824.;
}
/* The CPU gathers input embeddings by row. Release only dense matrices
 * the running chain already has in exactly the original block format.
 * The CPU can reconstruct the interleaved layout from those same bytes. */
static size_t q38fx_trim_weight(Q38Weight *w, int dev) {
    if (!w || !w->data || !w->owns_data || w->cu_home || w->kind != Q38_WEIGHT_GGML ||
        !w->gg_source[0] || w->q8 || w->q4 || w->scales || w->vk || w->vk_gone) return 0;
    const int base = gq_r16_base(w->gq_type), type = base >= 0 ? base : w->gq_type;
    const int64_t rb = gq_row_bytes(type, w->cols);
    if (rb <= 0 || rb % 4 || (base >= 0 && w->rows % 16)) return 0;
    const size_t bytes = (size_t)rb * w->rows;
    size_t sum = 0;
    for (int j = 0; j < 2 && w->gg_source[j]; ++j) {
        const gguf_tensor *t = w->gg_source[j];
        if (t->type != type || t->ne[0] != w->cols || t->nbytes <= 0 || (size_t)t->nbytes > bytes - sum) return 0;
        sum += (size_t)t->nbytes;
    }
    if (sum != bytes || !q38_cuda_dense_source(w, dev, bytes)) return 0;
    const size_t held = (size_t)q38_weight_bytes(w);
    free(w->data); w->data = NULL; w->owns_data = 0; w->cu_home = dev + 1;
    return held;
}
static size_t q38_cuda_trim_trunk(Model *m, int dev) {
    size_t total = 0;
    for (int i = 0; i < m->c.layers; ++i) {
        Q38Weight *w[Q38FX_MATS]; const char *names[Q38FX_MATS];
        const int n = q38fx_mats(m, i, w, names);
        for (int j = 0; j < n; ++j) total += q38fx_trim_weight(w[j], dev);
    }
    total += q38fx_trim_weight(&m->final_gr.down, dev);
    total += q38fx_trim_weight(&m->final_gr.up, dev);
    if (m->lm_head.data != m->embed.data) total += q38fx_trim_weight(&m->lm_head, dev);
    return total;
}
static size_t q38fx_trim_trunk(Q38FlashChain *ch, Model *m) {
    if (!ch->q38_auto || m->mtp || ch->mtp_on || g_q38_mux_slots > 1 || m->draft_vocab ||
        !q38_cuda_option("COLI_CUDA_Q38_TRUNK_DEVICE", 1) || !cc_finish()) return 0;
    return q38_cuda_trim_trunk(m, ch->dev);
}
/* No CPU LRU growth is needed when every miss has a pinned copy.
 * Cover the misses first. Back consecutive slots from the high end of
 * the arena with the rest, so KV and prefill can borrow exactly that
 * range. Stop at the first whole expert that would exceed the budget. */
static int q38fx_pool_split(Q38FXHot *hot, int left, int all, const size_t *lst, size_t stride,
                            double room, int loan) {
    if (!isfinite(room) || room < 0. || left < 0 || left > all) return 0;
    if (!loan || left == all) return left;
    for (int k = left; k < all; ++k) if (hot[k].slot < 0) return left;
    qsort(hot + left, (size_t)(all - left), sizeof *hot, q38fx_tail_cmp);
    int fit = left;
    while (fit < all) {
        size_t bytes = lst ? lst[hot[fit].i] : stride;
        if (!bytes || bytes > room) break;
        room -= bytes;
        ++fit;
    }
    return fit;
}
/* The tier may have awarded extra staging on the assumption that KV
 * would borrow from its expert arena. When the backed tail is smaller
 * than the mirror, set aside the standalone window's growth first. */
static size_t q38fx_split_stage(size_t extra, int cap, int layers, size_t backed) {
    if (!extra || cap <= Q38FX_KV_BASE_CAP || layers < 1 || layers > Q38_LAYERS) return extra;
    const size_t rows = (size_t)cap, base = Q38FX_KV_BASE_CAP;
    const size_t pooled = (rows / 4 + 1) * 512 * layers;
    if (backed >= rows * 2560 * layers + pooled) return extra;
    const size_t reserved = (base * 2560 + (base / 4 + 1) * 512) * layers;
    const size_t window = rows * 2048 + pooled;
    if (window <= reserved) return extra;
    return window - reserved < extra ? extra - (window - reserved) : 0;
}
/* Narrow the attention score batch only when it buys a complete
 * layer. Otherwise keep its larger batch and the existing transfers. */
static size_t q38fx_layer_credit(size_t peak, size_t stage, size_t spare) {
    return peak > stage && peak - stage <= spare ? peak - stage : 0;
}
static size_t q38_state_later(Model *m);   /* qwen38.c: the KV and state a serve allocates once it runs */
static size_t q38_ps_plan(const Model *m); /* qwen38.c: the prefix store's planned RAM budget */
/* A necessary bound, never an admission decision. At most one
 * sixteenth of the raw table can be credited by the rANS builder.
 * The actual size, page tables and resident process are checked again
 * before registering the pool. Leave the existing host reserve intact. */
static int q38fx_compact_fits(size_t room, size_t base, size_t price, double required,
                              double ceiling, double ple) {
    return price < base && room > price && room - price >= ((size_t)2 << 30) &&
           required - ple / 16. <= ceiling + (double)(room - price);
}
/* The pool holds every expert. Keep at least seven eighths of one
 * top-k pass on the card, in addition to the KV window and graph. */
static int q38fx_mapped_budget(size_t room, size_t regular, size_t small, size_t window, size_t pass) {
    return pass && small < regular && small < room && window < room - small &&
           room - small - window >= pass - pass / 8;
}
/* Below two GiB the expert arena used to be excluded from mirror
 * growth even though the reserve priced only the first 4352 rows.
 * A complete host pool allows a mapped cache with one device window.
 * Price it before committing slots, with at least the graph margin of
 * q38fx_share_serve_kv. The pool rechecks actual residency after load. */
static size_t q38fx_reserve_mapped(size_t room) {
    Model *m = g_q38cc_fit_model;
    if (!m || !g_q38_gguf || !m->ple_gg || m->mtp || g_q38_mux_slots > 1 ||
        !q38_cuda_auto() || !q38fx_arena_loan_planned(m) || !q38fx_kvh() ||
        !q38_host_kv16() || !q38fx_kv_lazy_on() || !q38_cuda_option("COLI_CUDA_Q38_MAPPED_KV", 1) ||
        q38fx_stage_mb_env() || getenv("COLI_CUDA_STAGE_EXTRA_MB") || getenv("COLI_CUDA_CHAIN_ROWS")) return 0;
    const size_t base = q38fx_reserve_bytes_impl(m, 1);
    if (room <= base || room - base >= ((size_t)2 << 30)) return 0;
    const ColiCudaChainOps *ops = cc_ops();
    const Cfg *c = &m->c;
    if (!ops || ops->size < offsetof(ColiCudaChainOps, sole_device_capability) + sizeof ops->sole_device_capability ||
        !ops->sole_device_capability || !q38_cuda_model(ops->sole_device_capability(), 1, c->layers,
             c->hc_count, c->hidden, c->inter, c->topk, c->experts) ||
        c->kv_heads != 2 || c->head_dim != 256 || c->idx_dim != 128 || c->idx_ratio != 4) return 0;
    int top = m->kv_cap > 0 ? m->kv_cap : m->max_t > 0 ? m->max_t : qwen38_max_ctx();
    if (c->max_positions > 0 && top > c->max_positions) top = c->max_positions;
    if (top <= Q38FX_KV_BASE_CAP) return 0;
    int layers = 0;
    size_t all = 0;
    for (int i = 0; i < c->layers; ++i) {
        const gguf_tensor *t[3];
        q38_gg_expert_tensors(m, i, t);
        const size_t g = (size_t)gq_row_bytes(t[0]->type, c->hidden) * c->inter;
        const size_t d = (size_t)gq_row_bytes(t[2]->type, c->inter) * c->hidden;
        if (!g || !d) return 0;
        all += (2 * Q38FX_PAD(g) + Q38FX_PAD(d)) * c->experts;
        layers += !!c->is_attn[i];
    }
    const char *limit = getenv("RAM_GB");
    const double ram = limit && *limit ? atof(limit) : 0.;
    const double available = q38fx_pool_room(compat_mem_available_gb() * 1.e9, ram, ram > 0. ? q38fx_pool_resident() : 0.);
    const double required = all + q38fx_kv_ple_bytes(m) + q38_state_later(m) + q38_ps_plan(m) + 2.5 * 1073741824.;
    const size_t window = (size_t)top * 2048 + (size_t)(top / 4 + 1) * 512 * layers;
    if (available < required) {
        if (m->ple_gg->type != GQ_IQ4_NL || m->ple_gg->ne[0] != 160 ||
            !q38_cuda_option("COLI_CUDA_Q38_PLE_PACK", 1) || !q38fx_moe_group_on() ||
            !q38fx_layer_major() || !cc_moe_stage_ready() || getenv("COLI_CUDA_CHAIN_LM_TAIL") ||
            getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS") || getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") ||
            !q38fx_ws_arena_on() || !cc_moe_cols_ready() || !cc_dev_addr_ready()) return 0;
        g_q38fx_compact = 1;
        size_t loan = 0;
        /* Leave room for graph capture and transient prefill allocations. */
        const size_t buffers = q38fx_reserve_bytes_ex(m, &loan) + window;
        const double ceiling = ram > 0. ? ram * 1.e9 : available;
        size_t price = buffers + ((size_t)160 << 20);
        if (!q38fx_compact_fits(room, base, price, required, ceiling, q38fx_kv_ple_bytes(m)))
            price = buffers + ((size_t)80 << 20);
        if (!q38fx_compact_fits(room, base, price, required, ceiling, q38fx_kv_ple_bytes(m))) {
            g_q38fx_compact = 0;
            return 0;
        }
        const size_t stage = q38fx_prompt_stage_bytes(m);
        qt_reserve_stage_loan(loan);
        qt_reserve_stage(stage, stage);
        fprintf(stderr, "[chain] qwen38: compact prefill, %d rows and %.1f MiB staging, %.3f GB for device experts\n",
                q38fx_rows_env(), stage / 1048576., (room - price) / 1.e9);
        return price;
    }
    const size_t floor = q38fx_gguf_stride(m) * c->layers * c->topk;
    size_t extra = window + ((size_t)256 << 20);
    if (extra >= room - base || room - base - extra < floor) extra = window + ((size_t)192 << 20);
    if (extra >= room - base || room - base - extra < floor) {
        /* Only the bank shrinks. Keep the attention shape, the host
         * pool and the full mapped cache, including its graph reserve. */
        if (!cc_moe_cols_ready() || !cc_moe_stage_ready() || !q38fx_layer_major() ||
            !q38fx_moe_group_on() || getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") ||
            getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS") || getenv("COLI_CUDA_CHAIN_LM_TAIL") ||
            getenv("COLI_CUDA_CHAIN_ROUTEGATE") || !q38_cuda_option("COLI_CUDA_MOE_HCM", 1)) return 0;
        size_t loan = 0;
        g_q38fx_mapped_stage = (size_t)Q38FX_SHORT_STAGE_MIB << 20;
        const size_t small = q38fx_reserve_bytes_ex(m, &loan);
        const size_t stage = q38fx_prompt_stage_bytes(m);
        if (!stage || !q38fx_mapped_budget(room, base, small, extra, floor)) {
            g_q38fx_mapped_stage = 0;
            return 0;
        }
        qt_reserve_stage_loan(loan);
        qt_reserve_stage(stage, stage);
        fprintf(stderr, "[chain] qwen38: %.1f MiB transfer bank for the full host pool and mapped KV window\n",
                g_q38fx_mapped_stage / 1048576.);
        return small + extra;
    }
    fprintf(stderr, "[chain] qwen38: reserving %.3f GB for the mapped KV window and graph before placing experts\n", extra / 1.e9);
    return base + extra;
}
/* The mapped-window reservation is priced at the largest row count.
 * It remains an upper bound when the common prompt limit is smaller.
 * Compact and reduced transfer banks have separate geometry contracts. */
static int q38fx_mapped_row_limit(size_t room, size_t experts, size_t reserve) {
    const char *rows = getenv("COLI_CUDA_CHAIN_ROWS");
    if (g_q38fx_compact || g_q38fx_mapped_stage || (rows && *rows)) return 0;
    const int limit = q38_prompt_row_limit(room, experts, reserve);
    return limit > 0 && limit < q38fx_rows_env() ? limit : 0;
}
static size_t q38fx_reserve_planned(size_t room) {
    Model *m = g_q38cc_fit_model;
    g_q38fx_score_short = m && g_q38_mux_slots <= 1 && room && q38_kv_plan(m, room, NULL, NULL);
    g_q38fx_rows_plan = g_q38fx_mapped_scratch = 0;
    const size_t mapped = q38fx_reserve_mapped(room);
    const char *rows = getenv("COLI_CUDA_CHAIN_ROWS");
    if (!m || !room || !g_q38_gguf || (rows && *rows)) return mapped;
    const size_t ex = (size_t)m->c.layers * (size_t)m->c.experts * q38fx_gguf_stride(m);
    if (mapped) {
        const int cap = q38fx_mapped_row_limit(room, ex, mapped);
        if (cap) {
            g_q38fx_mapped_scratch = q38fx_rows_env();
            g_q38fx_rows_plan = cap;
        }
        return mapped;
    }
    const int cap = q38_prompt_row_limit(room, ex, q38fx_reserve_bytes(m));
    if (!cap || cap >= q38fx_rows_env()) return 0;
    g_q38fx_rows_plan = cap;
    size_t loan = 0;
    const size_t bytes = q38fx_reserve_bytes_ex(m, &loan);
    qt_reserve_stage_loan(loan);
    return bytes;
}
/* the grouped kernel's team: COLI_CUDA_CHAIN_POOL_THREADS, else the one the CPU probe found faster
 * (g_q38fx_pg_team, q38fx_pool_init: OpenMP's team or every logical CPU), else OpenMP's. The
 * launcher's team is the performance cores (omp_tune.h); the kernel unpacks blocks more than it
 * reads memory, and on an i5-13500 the 12 threads of its 6 P-cores and all 20 took a 452-token
 * prompt to 482-486 tok/s against 455-458 with 6 */
static int g_q38fx_pg_team;
static int q38fx_pg_threads(void) {
    static int n = -1;
    if (n < 0) { const char *e = getenv("COLI_CUDA_CHAIN_POOL_THREADS"); n = e && atoi(e) > 0 ? atoi(e) : 0; }
#ifdef _OPENMP
    return n > 0 ? n : g_q38fx_pg_team > 0 ? g_q38fx_pg_team : omp_get_max_threads();
#else
    return 1;
#endif
}
static int q38fx_pg_reserve(Q38FlashChain *ch, Model *m, int npc);
static int q38fx_pool_groups(const uint8_t *const *g, const int *o, int ng, const float *xg, int H, int I, int tg, int tu, int td,
                             float *gu, float *hh, float *dn, gq_act *ax, gq_act *ah);
/* A descheduled host thread can inflate a single copy's elapsed time.
 * The median needs another fast sample within one eighth of the faster
 * reading. This works on links faster than PCIe 4 x16 as well. */
static double q38fx_median_rate(double a, double b, double c) {
    if (!(a > 0. && b > 0. && c > 0.) || !isfinite(a) || !isfinite(b) || !isfinite(c)) return 0.;
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { double t = b; b = c; c = t; }
    if (a > b) { double t = a; a = b; b = t; }
    if (b >= 19. && (a < 19. || a < .875 * b) && b < .875 * c) return 0.;
    return b;
}
/* Copy up to 256 MiB into staging after filling the pool. Discard the
 * warm-up. The CPU policy keeps its original single timed sample. */
static double q38_cuda_pool_rate(CcBuf *stage, CcBuf *pool, int robust) {
    if (!stage || !pool) return 0.;
    size_t b = cc_bytes(stage), pb = cc_bytes(pool);
    if (pb < b) b = pb;
    if (b > ((size_t)256 << 20)) b = (size_t)256 << 20;
    CcFetch f = {cc_ptr(pool), 0, b};
    if (!f.src || !b) return 0.;
    double rate[3];
    for (int k = -1; k < (robust ? 3 : 1); k++) {
        double t0 = now_s();
        if (!cc_begin() || !cc_fetch(stage, &f, 1) || !cc_fetch_wait() || !cc_fetch_done() || !cc_submit(1)) return 0.;
        double dt = now_s() - t0;
        if (k >= 0) rate[k] = dt > 0 ? (double)b / dt / 1e9 : 0.;
    }
    return robust ? q38fx_median_rate(rate[0], rate[1], rate[2]) : rate[0];
}
static double q38fx_measure_bus(Q38FlashChain *ch, int robust) {
    return ch->pool_nb > 0 ? q38_cuda_pool_rate(ch->dm_stage, ch->pool_buf[0], robust) : 0.;
}
/* The CPU: q38fx_pool_groups over nex of layer i's pooled experts ex (24 at most) at 7 rows each
 * (a 452-token prompt's experts averaged 5.5 to 6.9), twice; the second's time a slot in us, 0
 * when it did not run. A layer's types are its own: the caller spreads its layers. */
static double q38fx_cpu_probe(Q38FlashChain *ch, Model *m, int i, const int *ex, int nex) {
    Cfg *c = &m->c; int H = c->hidden, I = c->inter, E = c->experts, fg, fd;
    enum { R = 7, NX = 24 };
    if (nex > NX) nex = NX;
    if (nex < 1 || !qt_chain_layer_format(i, &fg, &fd) || fg < 100 || fd < 100 || !q38fx_pg_reserve(ch, m, nex * R)) return 0;
    const uint8_t *g[NX]; int o[NX + 1];
    for (int q = 0; q < nex; q++) { if (!(g[q] = (const uint8_t *)q38fx_pool_host(ch, i * E + ex[q]))) return 0; o[q] = q * R; }
    o[nex] = nex * R;
    for (size_t k = 0; k < (size_t)nex * R * H; k++) ch->pg_x[k] = (float)((k * 2654435761u >> 16) & 1023) / 512.f - 1.f;
    double us = 0;
    for (int k = 0; k < 2; k++) {
        double t0 = now_s();
        if (!q38fx_pool_groups(g, o, nex, ch->pg_x, H, I, fg - 100, qt_chain_up_type(i, fg - 100), fd - 100, ch->pg_gu, ch->pg_hh, ch->pg_dn, ch->pg_ax, ch->pg_ah)) return 0;
        us = (now_s() - t0) * 1e6 / (nex * R);
    }
    return us;
}
static void q38fx_srv_up(Q38FlashChain *ch, Model *m);
static void q38fx_head_pool(Q38FlashChain *ch, Model *m);
static int q38fx_ms_on(void);
#if Q38_MMA_CPU
/* Probe real, disjoint down matrices from the registered pool once at
 * startup. No token, lookup history or route from a request is involved. */
static void q38fx_iq4_probe(Q38FlashChain *ch, Model *m) {
    ch->iq4_threads = ch->iq4_us = 0;
    if (!ch->q38_auto || !ch->pool_uva || !ch->pool_of || ch->pool_n <= 0 ||
        !q38fx_fast_link(ch) || ch->promo_partial || !g_q38_gguf || ch->mtp_on || g_q38_mux_slots > 1 ||
        qt_chain_devices() != 1 || m->c.layers != Q38_LAYERS ||
        !q38_cuda_experts(m->c.hidden, m->c.inter, m->c.topk, m->c.experts) ||
        !q38_cuda_option("COLI_CUDA_Q38_CPU_AVX2", 1) || !q38_cuda_option("COLI_CUDA_Q38_CPU_TUNE", 1) ||
        !q38_iq4_supported()) return;
    const int cap = cc_device_capability(ch->dev);
    if (!q38_cuda_host_iq4(cap / 10, cap % 10) || (ch->q38_host_auto && q38_mma_supported())) return;
    const char *opt = getenv("COLI_CUDA_Q38_CPU_DOWN");
    if (opt && *opt && (atoi(opt) <= 0 || atoi(opt) > 1000)) return;
    const int budget = coli_cpu_budget();
    const int limit = omp_get_thread_limit();
    const int threads = q38_iq4_team(budget < limit ? budget : limit, cap);
    if (!threads) return;
    for (int i = 0; i < Q38_LAYERS; ++i) {
        int fg, fd;
        int64_t gb, db;
        if (!qt_chain_layer_format(i, &fg, &fd) || fd != 120 ||
            !q38fx_pool_types(m, i, &gb, &db) || db != 921600) continue;
        /* The first experts in a split layer often live on the card
         * alone. Only sample distinct weights actually in the pool. */
        int samples[32], count = 0;
        for (int e = 0; e < Q38_EXPERTS && count < 32; ++e) {
            const int k = ch->pool_of[i * Q38_EXPERTS + e];
            if ((unsigned)k < (unsigned)ch->pool_n) samples[count++] = k;
        }
        if (count < 32) continue;
        CcDownRows *job = calloc(1, sizeof *job);
        if (!job) return;
        job->fmt = 120; job->threads = threads; job->rows = count;
        for (unsigned r = 0; r < job->rows; ++r) {
            CcExpert x;
            if (!q38fx_pool_entry(ch, m, i, samples[r], &x)) {
                free(job);
                return;
            }
            job->weights[r] = (const unsigned char *)x.d;
            for (int k = 0; k < 640; ++k)
                job->input[r][k] = (uint16_t)(0x2400 + ((37 * k + r) & 1023));
        }
        q38_iq4_run(job);
        const double start = now_s();
        for (int run = 0; run < 3; ++run) q38_iq4_run(job);
        const double us = (now_s() - start) * 1.e6 / (3. * job->rows);
        free(job);
        ch->iq4_us = q38_iq4_price(us, ch->prefetch_gbs, cap);
        if (ch->iq4_us) ch->iq4_threads = threads;
        fprintf(stderr, "[chain] qwen38: IQ4_NL CPU probe, %d threads, %.1f us per row, budget %d us\n",
                threads, us, ch->iq4_us);
        return;
    }
}
#endif
/* the pool's blocks and books given back (the unified warm start found it did not fit): as before the pool */
static void q38fx_pool_abort(Q38FlashChain *ch) {
    for (int j = 0; ch->pool_buf && j < ch->pool_nb; j++) cc_free(ch->pool_buf[j]);
    free(ch->pool_buf); free(ch->pool_of); free(ch->pool_bi); free(ch->pool_bo); free(ch->pool_lst);
    ch->pool_buf = NULL; ch->pool_of = NULL; ch->pool_bi = NULL; ch->pool_bo = NULL; ch->pool_lst = NULL;
    ch->pool_uva = 0;
    ch->iq4_threads = ch->iq4_us = 0;
    ch->prefetch_gbs = 0.;
    ch->pool_local = ch->pool_nb = ch->pool_per = ch->pool_n = 0; ch->pool_stride = 0;
}
/* Allocate on the thread that owns the CUDA context. Once a block
 * has been pinned, CPU tasks can fill its places while registration
 * continues. Resolve GGUF metadata first, on the calling thread. */
typedef struct {
    const gguf_tensor *t[3];
    int64_t gb, db;
} Q38PoolLayer;
static int q38fx_pool_team(int unified, int blocks) {
#if defined(_OPENMP) && _OPENMP >= 200805
    if (!unified || blocks < 2 || omp_in_parallel()) return 1;
    const int budget = coli_cpu_budget(), limit = omp_get_max_threads();
    if (budget < 4 || limit < 3 || !q38_cuda_option("COLI_CUDA_Q38_POOL_READ", q38_cuda_auto() && blocks >= 8 && budget >= 12))
        return 1;
    const int n = budget < limit ? budget : limit;
    return n < 16 ? n : 16;
#else
    (void)unified; (void)blocks;
    return 1;
#endif
}
static void q38fx_pool_fill(const Q38PoolLayer *layer, char *dst, int e) {
    q38_gg_pool_read(layer->t, dst, e, layer->gb, layer->db);
}
/* A buffered GGUF read leaves another copy in the file cache. A cgroup
 * charges both copies, including during registration of the next blocks.
 * Only release data after the reader has its own copy. */
static void q38fx_release_pages(const gguf_ctx *g, const gguf_tensor *w) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (!g || !w || w->nbytes <= 0 || w->file < 0 || w->file >= g->n_files || g->fds[w->file] < 0) return;
    (void)posix_fadvise(g->fds[w->file], (off_t)w->off, (off_t)w->nbytes, POSIX_FADV_DONTNEED);
#else
    (void)g; (void)w;
#endif
}
/* The PLE can still serve arbitrary rows from its mapped file. All
 * other consumed tensors in the main GGUF were read into private buffers. */
static void q38fx_release_loaded(const Model *m) {
    for (int j = 0; j < g_q38gg.n_tensors; ++j) {
        const gguf_tensor *w = &g_q38gg.t[j];
        if (w->used && w != m->ple_gg && w->nbytes >= 65536) q38fx_release_pages(&g_q38gg, w);
    }
}
static void q38fx_pool_read_done(int *pending, const gguf_tensor *const t[3]) {
    int last;
    #pragma omp atomic capture
    last = --*pending;
    if (!last) for (int j = 0; j < 3; ++j)
        if (t[j]) q38fx_release_pages(q38_gg_ctx_of(t[j]), t[j]);
}

/* Keep enough space for a quarter of the widest layer where possible.
 * The sorted CUDA fetch can also operate in small batches. Price that
 * separately so a marginal fit never changes an existing placement. */
static size_t q38fx_fixed_budget(size_t total, size_t layer, int batch) {
    const size_t floor = (size_t)(batch ? Q38FX_SHORT_STAGE_MIB : 192) << 20;
    const size_t fraction = layer / (batch ? 16 : 4);
    const size_t least = fraction > floor ? fraction : floor;
    return total > least ? total - least : 0;
}
/* The sorted transfer kernel has a slot limit. A partly filled
 * layer with a larger bank can fall back to reading individual experts
 * over PCIe. Account for the smallest stride so every layer qualifies. */
static size_t q38fx_batch_stage(size_t limit, const size_t *widths, int layers) {
    if (!widths) return limit;
    for (int i = 0; i < layers; ++i)
        if (widths[i] && widths[i] <= limit / Q38_CUDA_BATCH_SLOTS)
            limit = widths[i] * Q38_CUDA_BATCH_SLOTS;
    return limit;
}
/* A fixed placement which still fits the ordinary transfer bank can
 * reuse it for gate/up and down in separate passes. Leave 96 MiB for
 * the four-chunk input, its routes and alignment, up to the spare
 * space above the minimum used to admit those fixed weights. */
static size_t q38fx_phase_bank(size_t staged, size_t normal_limit, size_t fixed) {
    if (!fixed || fixed > normal_limit || normal_limit >= staged) return 0;
    const size_t slack = normal_limit - fixed;
    const size_t scratch = (size_t)96 << 20;
    return staged - fixed - (slack < scratch ? slack : scratch);
}
/* Widen a sorted transfer bank only when the replacement can hold
 * two complete batches. Otherwise an exhausted KV loan can leave
 * the last group reading individual experts over the link. */
static int q38fx_phase_worthwhile(size_t want, size_t small) {
    return small && want / 2 >= small;
}
static int q38fx_small_stage_ok(const Q38FlashChain *ch, const Cfg *c) {
    if (!ch->q38_auto || g_q38fx_compact || ch->ws_arena || !g_q38_gguf ||
        !q38fx_layer_major() || !q38fx_moe_group_on() || !cc_moe_cols_ready() ||
        !cc_moe_stage_ready() || !q38_cuda_option("COLI_CUDA_MOE_HCM", 1) ||
        getenv("COLI_CUDA_CHAIN_ROWS") || getenv("COLI_CUDA_CHAIN_LM_TAIL") ||
        getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS") || getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX")) return 0;
    for (int i = 0; i < c->layers; ++i) {
        int fg, fd;
        if (!qt_chain_layer_format(i, &fg, &fd) || !q38_cuda_expert_formats(fg, fd)) return 0;
    }
    return 1;
}
/* At admission the tier is already warm. If the packed table still
 * leaves a small deficit, use part of the unallocated prompt stage for
 * immutable device-only experts. Their addresses are never slot owners. */
static size_t q38fx_fixed_room(Q38FlashChain *ch, Model *m, size_t *credit, size_t *batch_room) {
    if (batch_room) *batch_room = 0;
    if (!ch->kvh || !q38_host_kv16() || !q38fx_kv_lazy_on() ||
        !q38_cuda_option("COLI_CUDA_Q38_MAPPED_KV", 1) ||
        q38fx_stage_mb_env() || getenv("COLI_CUDA_STAGE_EXTRA_MB") ||
        !cc_dev_addr_ready() || ch->fixed_table || q38fx_promote_rate() <= 0 ||
        !q38fx_arena_loan_planned(m)) return 0;
    const Cfg *c = &m->c;
    if (c->kv_heads != 2 || c->head_dim != 256 || c->idx_dim != 128 || c->idx_ratio != 4) return 0;
    int top = m->kv_cap > 0 ? m->kv_cap : m->max_t > 0 ? m->max_t : qwen38_max_ctx();
    if (c->max_positions > 0 && top > c->max_positions) top = c->max_positions;
    if (!ch->ws_arena && top > 0) *credit = q38fx_score_credit(c, (size_t)top, q38fx_rows_env());
    const size_t total = q38fx_prompt_stage_bytes(m) + q38fx_split_stage(qt_stage_extra(), top, ch->n_attn, 0) + *credit;
    const size_t layer = (size_t)c->experts * q38fx_gguf_stride(m);
    const size_t normal = q38fx_fixed_budget(total, layer, 0);
    if (batch_room && normal && q38fx_small_stage_ok(ch, c))
        *batch_room = q38fx_fixed_budget(total, layer, 1);
    return normal;
}
static void q38fx_fixed_drop(Q38FlashChain *ch) {
    cc_free(ch->fixed_buf);
    free(ch->fixed_table);
    ch->fixed_buf = NULL;
    ch->fixed_table = NULL;
    ch->fixed_bytes = ch->score_credit = 0; ch->fixed_n = ch->fixed_batch = 0;
}
/* Put whole experts on the device. Leave enough host room to back a
 * contiguous tail of the original arena when that is possible. */
static int q38fx_fixed_count(const Q38FXHot *hot, const size_t *lst, int left,
                              size_t max, double deficit, size_t *taken) {
    *taken = 0;
    if (!hot || !lst || !max || !(deficit > 0.) || deficit > max || left < 2) return 0;
    const size_t margin = (size_t)32 << 20;
    const size_t target = max - (size_t)deficit < margin ? max : (size_t)deficit + margin;
    size_t bytes = 0;
    int n = 0;
    while (n < left && bytes < target && lst[hot[n].i] <= max - bytes) {
        bytes += lst[hot[n].i];
        n++;
    }
    if (!n || n >= left || bytes < deficit) return 0;
    *taken = bytes;
    return n;
}
/* Fixed weights are never read from the CPU after upload. The pageable
 * source of cc_write can be filled again as soon as the call returns. */
static size_t q38fx_fixed_scratch(const Q38FXHot *hot, const size_t *lst, int n) {
    size_t largest = 0;
    for (int j = 0; j < n; ++j) {
        const size_t size = lst[hot[j].i];
        if (size > largest) largest = size;
    }
    return largest;
}
static int q38fx_fixed_load(Q38FlashChain *ch, Model *m, Q38FXHot *hot, const size_t *lst,
                             int left, int all, size_t max, double deficit) {
    size_t bytes;
    int n = q38fx_fixed_count(hot, lst, left, max, deficit, &bytes);
    if (!n) return 0;
    CcBuf *buf = cc_buf(bytes, CC_DEV);
    const char *base = buf ? (const char *)cc_dev_addr(buf) : NULL;
    CcExpert *table = (CcExpert *)calloc((size_t)all, sizeof(CcExpert));
    const size_t scratch = q38fx_fixed_scratch(hot, lst, n);
    uint8_t *upload = (uint8_t *)malloc(scratch);
    const int begun = base && table && upload && cc_begin();
    int ok = begun;
    size_t pos = 0;
    for (int j = 0; j < n && ok; j++) {
        const int li = hot[j].i, ei = hot[j].e;
        int64_t gb = 0, db = 0;
        if (!q38fx_pool_types(m, li, &gb, &db) || gb <= 0 || db <= 0 ||
            2 * Q38FX_PAD(gb) + Q38FX_PAD(db) != lst[li]) { ok = 0; break; }
        Q38PoolLayer layer = {.gb = gb, .db = db};
        q38_gg_expert_tensors(m, li, layer.t);
        const size_t stride = Q38FX_PAD(gb);
        if (stride != (size_t)gb || Q38FX_PAD(db) != (size_t)db) memset(upload, 0, lst[li]);
        q38fx_pool_fill(&layer, (char *)upload, ei);
        if (!cc_write(buf, pos / sizeof(float), upload, lst[li])) { ok = 0; break; }
        CcExpert *x = &table[li * m->c.experts + ei];
        x->g = base + pos;
        x->u = base + pos + stride;
        x->d = base + pos + 2 * stride;
        pos += lst[li];
    }
    if (begun && !cc_submit(1)) ok = 0;
    free(upload);
    if (!ok) { cc_free(buf); free(table); return 0; }
    ch->fixed_buf = buf;
    ch->fixed_table = table;
    ch->fixed_bytes = bytes; ch->fixed_n = n;
    /* Remove the fixed places from the hot list before sort-by-layer.
     * Keep each global id untouched. */
    memmove(hot, hot+n, (size_t)(all-n) * sizeof(*hot));
    fprintf(stderr, "[chain] qwen38: %d additional fixed experts in %zu bytes of reserved device staging, "
                    "%zu bytes of host upload scratch\n", n, bytes, scratch);
    return n;
}


/* A second representation for a larger shortfall. No compressed input
 * is ever accepted from disk. Allocate up to the available budget and
 * bail out if the resulting table exceeds it. */
static int q38fx_pack_ple_ans(Model *m, const gguf_ctx *g, const gguf_tensor *t, double missing) {
    const size_t n = (size_t)t->ne[1], raw = n * Q38A_ROW;
    if (missing > (double)raw / 16 || n < Q38A_PAGE) return 0;
    const size_t pages = (n + Q38A_PAGE - 1) / Q38A_PAGE;
    const size_t book = sizeof(Q38Ans) + pages * sizeof(size_t);
    const size_t saved = (size_t)missing + book + raw/1024;
    if (saved >= raw) return 0;
    const size_t capacity = raw - saved;
    enum { BATCH = 16 };
    Q38Ans *a = (Q38Ans *)calloc(1, book);
    uint8_t *dst = (uint8_t *)malloc(capacity);
    uint8_t *buf = (uint8_t *)malloc(BATCH * Q38A_PAGE * Q38A_ROW);
    uint8_t *out = (uint8_t *)malloc(BATCH * Q38A_WORK);
    size_t sizes[BATCH];
#ifdef _OPENMP
    int team = coli_cpu_budget();
    if (team < 1 || omp_in_parallel()) team = 1;
    if (team > BATCH) team = BATCH;
#endif
    int ok = a && dst && buf && out;
    double start = now_s();
    for (size_t base = 0; base < pages && ok; base += BATCH) {
        size_t first = base * Q38A_PAGE, rows = n - first;
        if (rows > BATCH * Q38A_PAGE) rows = BATCH * Q38A_PAGE;
        const int count = (int)((rows + Q38A_PAGE - 1) / Q38A_PAGE);
        if (gguf_read(g, t, buf, (int64_t)first * Q38A_ROW, (int64_t)rows * Q38A_ROW)) {
            ok = 0;
            break;
        }
        if (!base) q38a_train(&a->model, buf, Q38A_PAGE);
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        (void)posix_fadvise(g->fds[t->file], (off_t)(t->off + first * Q38A_ROW),
                            (off_t)(rows * Q38A_ROW), POSIX_FADV_DONTNEED);
#endif
        #pragma omp parallel for schedule(static) num_threads(team)
        for (int j = 0; j < count; j++) {
            size_t rem = rows - j * Q38A_PAGE;
            int len = rem < Q38A_PAGE ? (int)rem : Q38A_PAGE;
            sizes[j] = q38a_page(&a->model, out + j * Q38A_WORK, buf + j * Q38A_PAGE * Q38A_ROW, len);
        }
        for (int j = 0; j < count; j++) {
            if (sizes[j] > capacity - a->size) { ok = 0; break; }
            a->offset[base+j] = a->size;
            memcpy(dst + a->size, out + j * Q38A_WORK, sizes[j]);
            a->size += sizes[j];
        }
        if (!base && (double)a->size / rows > (double)capacity / n + 0.25) ok = 0;
    }
    free(out);
    free(buf);
    if (!ok) {
        free(a);
        free(dst);
        return 0;
    }
    a->size += book;
    m->ple_pack.ans = a;
    m->ple_pack.rows = dst;
    m->ple_pack.count = n;
    fprintf(stderr, "[chain] qwen38: lossless PLE (rANS), %zu rows, %zu bytes in RAM, %.2f s\n",
            n, a->size, now_s() - start);
    return 1;
}

/* Read bounded batches within the space budgeted for the PLE. Only
 * publish a complete table. Loading a model on which these scales don't
 * pack must still work through the existing GGUF reader. */
static int q38fx_try_pack_ple(Model *m, double missing, size_t room) {
    const gguf_tensor *t = m->ple_gg;
    if (!t || t->type != GQ_IQ4_NL || t->ne[0] != 160 || t->ne[1] <= 0 ||
        t->ne[1] > INT64_MAX / Q38_PLE_RAW || t->nbytes != t->ne[1] * Q38_PLE_RAW ||
        (uint64_t)t->nbytes > SIZE_MAX || m->ple_mmap_tried || m->ple_pack.rows ||
        !q38_cuda_option("COLI_CUDA_Q38_PLE_PACK", 1)) return 0;
    const size_t n = (size_t)t->ne[1], bytes = q38_ple_pack_bytes(n);
    if (!bytes) return 0;
    const gguf_ctx *g = q38_gg_ctx_of(t);
    if (!g || t->file < 0 || t->file >= g->n_files || g->fds[t->file] < 0) return 0;
    if (missing > (double)t->nbytes - bytes - bytes / 512)
        return q38fx_pack_ple_ans(m, g, t, missing > room ? missing - room : 0.);
    Q38PlePack tmp = {0};
    if (!q38_ple_pack_init(&tmp, n)) return 0;
    const size_t chunk = (size_t)1 << 18;
    uint8_t *buf = (uint8_t *)malloc(chunk * Q38_PLE_RAW);
    int ok = buf != NULL;
    double start = now_s();
    for (size_t first = 0; first < n && ok; first += chunk) {
        const int rows = (int)(n-first < chunk ? n-first : chunk);
        const size_t offset = first * Q38_PLE_RAW, len = (size_t)rows * Q38_PLE_RAW;
        if (gguf_read(g, t, buf, (int64_t)offset, (int64_t)len)) { ok = 0; break; }
        int errors = 0;
        #pragma omp parallel for schedule(static) reduction(|:errors)
        for (int j = 0; j < rows; j++)
            errors |= !q38_ple_pack_row(&tmp, first + j, buf + j * Q38_PLE_RAW);
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        (void)posix_fadvise(g->fds[t->file], (off_t)(t->off + offset), (off_t)len, POSIX_FADV_DONTNEED);
#endif
        if (errors) ok = 0;
    }
    free(buf);
    if (!ok) {
        q38_ple_pack_free(&tmp);
        return 0;
    }
    m->ple_pack = tmp;
    fprintf(stderr, "[chain] qwen38: lossless PLE, %zu rows, %u escapes, %zu bytes in RAM, %.2f s\n",
            n, tmp.used, n * Q38_PLE_SMALL + (size_t)tmp.used * 5, now_s() - start);
    return 1;
}



/* The pool of the experts the card leaves, in RAM the device reads over the bus; when it is the whole GGUF
 * (the A100's case) the tier's warm start is folded in (unified, COLI_CUDA_TIER_WARM): every expert read ONCE,
 * straight into its place in the pinned pool, the ones the tier takes handed to it from there (the DMA from
 * pinned RAM overlaps the reads) -- the legacy flow read the planned residents into a bounce buffer, then
 * copied them back down from the card (a device-to-host copy a matrix) to fill the pool, then read the rest.
 * A unified call reports whether it ran. The legacy call reports whether the
 * pool is complete, so its caller can discard an unnecessary packed table. */
/* A split pool may have thousands of device slots, but only weights
 * also backed on the host can rotate. Before promotion setup the size
 * of this overlap follows from the two counts and complete coverage. */
static int q38fx_join_split_stage(const Q38FlashChain *ch, int resident, int step) {
    if (ch->pool_n <= 0 || ch->pool_n >= Q38_KEYS || resident <= 0 || resident > Q38_KEYS ||
        ch->fixed_table || ch->promo_partial || step <= 0) return 0;
    const int rotating = resident - (Q38_KEYS - ch->pool_n);
    /* With few resident experts, a decode step relies on the retained
     * banks. Reserve their views before allocating the prompt workspace
     * so we never need a second stage alongside the live one. Keep the
     * compact window layout and Ada's existing rotation policy. */
    if (rotating < 0 || rotating / step >= 10) return 0;
    const int sm = cc_device_capability(ch->dev);
    return sm == 89 || (sm >= 80 && !g_q38fx_mapped_stage && !g_q38fx_compact &&
                        resident / step < 8);
}
/* Reserve the stage and the ordinary chunk workspace together on the
 * first allocation. The idle snapshot area then extends a single-row
 * decode without fitting a second stage alongside the live one. */
static CcBuf *q38fx_pool_stage(Q38FlashChain *ch, Model *m, size_t bytes, int resident) {
    const Cfg *c = &m->c;
    const int step = c->layers * c->topk;
    if (bytes && ch->q38_auto && !ch->promo_partial && !ch->fixed_table &&
        ((ch->pool_n == Q38_KEYS && resident > 0 && resident < 8 * step) ||
         q38fx_join_split_stage(ch, resident, step)) && !m->mtp && g_q38_mux_slots <= 1 &&
        ch->kvh && c->kv_heads == 2 && c->head_dim == 256 && c->idx_dim == 128 && c->idx_ratio == 4 &&
        !ch->score_credit && !q38fx_stage_mb_env() && !getenv("COLI_CUDA_STAGE_EXTRA_MB") &&
        q38fx_stage_reuse_on() && q38fx_kv_lazy_on() && cc_slice_ready() &&
        q38fx_verify_propose(ch, m, q38fx_storage_rows())) {
        int top = m->kv_cap > 0 ? m->kv_cap : m->max_t > 0 ? m->max_t : qwen38_max_ctx();
        if (c->max_positions > 0 && top > c->max_positions) top = c->max_positions;
        const int nb = top / c->idx_ratio + 1;
        const size_t ws = q38fx_workspace_size(c, 2048, q38fx_score_rows(c, 2048, nb), nb, NULL, NULL);
        if (q38fx_verify_pack(ch, c, 2048, nb, ws, 0, bytes)) return ch->dm_stage;
    }
    return cc_buf(bytes, CC_DEV);
}

/* A full copy in RAM lets the card evict any expert. A pool holding
 * only the experts left off the card can also cover the model, but must
 * keep the card's set intact. A partial pool has its own promotion rules. */
static int q38fx_pool_init_ex(Model *m, int unified, int use_hist) {
    Q38FlashChain *ch = q38fx_of(m);
    const char *on = getenv("COLI_CUDA_CHAIN_POOL"), *gbs = getenv("COLI_CUDA_CHAIN_POOL_GB");
    if (!ch || !ch->ok || !ch->dm_on || ch->dm_fmt < 100 || !g_q38_gguf || (on && *on == '0') || !cc_fetch_ready()) return 0;
    if (unified) {
        const char *tw = getenv("COLI_CUDA_TIER_WARM"), *wu = getenv("COLI_CUDA_CHAIN_WARM_UNIFIED");
        if (!g_q38_gguf_tier || (tw && *tw == '0') || (wu && *wu == '0') || (gbs && *gbs) || q38fx_promote_rate() <= 0 || ch->pool_buf || ch->pool_of) return 0;
    }
    Cfg *c = &m->c; int L = c->layers, E = c->experts;
    size_t stride = 0;
    size_t *lst = (size_t *)malloc((size_t)L * sizeof(size_t));   /* each layer's expert bytes */
    if (!lst) return 0;
    for (int i = 0; i < L; i++) {
        int64_t gb, db;
        if (!q38fx_pool_types(m, i, &gb, &db)) { fprintf(stderr, "[chain] qwen38: layer %d's expert rows are not whole words; no host pool\n", i); free(lst); return 0; }
        size_t b = 2 * Q38FX_PAD(gb) + Q38FX_PAD(db);
        lst[i] = b;
        if (b > stride) stride = b;
    }
    /* the pool and a prompt's staging at each layer's own expert size: unsloth's UD-IQ2_XS has layers
     * of 1.45 to 2.09 MB experts, and places of the largest took 49.8 GiB of RAM for its 40.3 GiB of
     * experts. COLI_CUDA_CHAIN_POOL_EXACT=0: the largest layer's for every place */
    const char *pxe = getenv("COLI_CUDA_CHAIN_POOL_EXACT");
    const int packed = !(pxe && *pxe == '0');
    if (!packed) { free(lst); lst = NULL; }
    #define Q38FX_LST(i) (lst ? lst[(i)] : stride)
    /* the experts the card leaves, the history's most used first, then the card's own (the pool
     * takes those too where RAM holds every expert: the chain then moves them, below) */
    Q38FXHot *hot = (Q38FXHot *)malloc((size_t)L * E * sizeof *hot);
    if (!hot) { free(lst); return 0; }
    uint32_t **hist = rt_counts_all();
    int left = 0, all = L * E, on_card = 0;
    uint8_t *uin = NULL; int uplan = 0;   /* unified: the experts the tier planned for the card (1 a place g = layer * E + expert) */
    if (unified) {   /* every place in layer order; which the card takes is planned once the pool's blocks are there */
        for (int i = 0; i < L; i++) for (int e = 0; e < E; e++) hot[left++] = (Q38FXHot){i, e, hist && hist[i] ? hist[i][e] : 0, -1};
    } else {
    for (int i = 0; i < L; i++) for (int e = 0; e < E; e++) {
        ColiCudaTensor *g, *u, *d;
        if (qt_chain_resident(i, e, ch->dev, &g, &u, &d)) continue;
        hot[left++] = (Q38FXHot){i, e, hist && hist[i] ? hist[i][e] : 0, -1};
    }
    for (int i = 0; i < L; i++) for (int e = 0; e < E; e++) {
        ColiCudaTensor *g, *u, *d;
        if (qt_chain_resident(i, e, ch->dev, &g, &u, &d)) hot[left + on_card++] = (Q38FXHot){i, e, hist && hist[i] ? hist[i][e] : 0, -1};
    }
    }
    if (!left) { free(hot); free(lst); return 0; }
    if (!unified) qsort(hot, (size_t)left, sizeof *hot, q38fx_hot_cmp);   /* the hottest first; those the pool takes then by layer (below) */
    const double GiB = 1073741824.0;
    double grow = 0;   /* what the RAM cache may still take: the experts the card leaves, at most */
    for (int i = 0; i < L; i++) {
        int room = m->cache[i].cap - m->cache[i].n, out = 0;
        for (int k = 0; k < left; k++) out += hot[k].i == i;
        grow += (double)(room < out ? room : out) * (double)Q38FX_LST(i);
    }
    /* and the KV and state the serve allocates once it runs, which the free RAM does not show
     * yet (#2314: a host pool took the room of a 131072-token KV cache, whose allocation failed) */
    const double later = (double)q38_state_later(m), ps_b = (double)q38_ps_plan(m);
    double ple_b = q38fx_kv_ple_bytes(m);
    const char *limit = getenv("RAM_GB");
    const double ram = limit && *limit ? atof(limit) : 0.;
    double available = q38fx_pool_room(compat_mem_available_gb() * 1.e9, ram, ram > 0. ? q38fx_pool_resident() : 0.);
    double all_b = 0, left_b = 0;
    for (int i = 0; i < L; i++) all_b += (double)E * (double)Q38FX_LST(i);
    for (int k = 0; k < left; k++) left_b += (double)Q38FX_LST(hot[k].i);
    if (!unified && !(gbs && *gbs) && on_card && left + on_card == all && qt_chain_devices() == 1 &&
        q38fx_arena_loan_planned(m) && available < later + ps_b + ple_b + all_b + 2.5 * GiB) {
        size_t released = q38fx_trim_trunk(ch, m);
        if (released) {
#if defined(__GLIBC__)
            /* The pinned pool cannot reuse pages in malloc's free lists. */
            malloc_trim(0);
#endif
            double was = available;
            available = q38fx_pool_room(compat_mem_available_gb() * 1.e9, ram, ram > 0. ? q38fx_pool_resident() : 0.);
            fprintf(stderr, "[chain] qwen38: %.3f GB of dense GGUF weights kept on the card alone, "
                    "%.3f GB more host room after release\n", released / 1.e9, (available - was) / 1.e9);
        }
    }
    /* Account for the packed table before moving any experts. Only take
     * staging for a shortfall that would otherwise leave misses on disk. */
    int fixed = 0;
    const double need = left_b + later + ps_b + ple_b + 2.5 * GiB - available;
    const int eligible = !unified && !(gbs && *gbs) && on_card && left + on_card == all &&
        qt_chain_devices() == 1 && ch->q38_auto && !m->mtp && !ch->mtp_on && g_q38_mux_slots <= 1 &&
        available < all_b + later + ps_b + ple_b + 2.5 * GiB;
    size_t credit = 0, batch_room = 0;
    const size_t fixed_room = eligible && need > 0. ? q38fx_fixed_room(ch, m, &credit, &batch_room) : 0;
    const size_t pack_room = batch_room > fixed_room ? batch_room : fixed_room;
    if (eligible && q38fx_try_pack_ple(m, need, pack_room)) {
        const double after = q38fx_pool_room(compat_mem_available_gb() * 1.e9, ram,
                                             ram > 0. ? q38fx_pool_resident() : 0.);
        const size_t used = m->ple_pack.ans ? m->ple_pack.ans->size : q38_ple_pack_bytes(m->ple_pack.count);
        const double planned = available - (need > 0. ? used : ple_b);
        const double room_after = after < planned ? after : planned;
        const double shortfall = left_b + later + ps_b + 2.5 * GiB - room_after;
        if (shortfall > 0) {
            const size_t limit = shortfall > fixed_room ? pack_room : fixed_room;
            fixed = q38fx_fixed_load(ch, m, hot, lst, left, all, limit, shortfall);
            if (fixed) {
                ch->score_credit = credit;
                left -= fixed;
                on_card += fixed;
                left_b -= ch->fixed_bytes;
            }
        }
        if (room_after >= left_b + later + ps_b + 2.5 * GiB && (need > 0. || after >= planned)) {
            available = room_after;
            ple_b = 0.;
        } else {
            q38_ple_pack_free(&m->ple_pack);
        }
    }
    const double room = available - later - ps_b - ple_b;
    double want = gbs && *gbs ? atof(gbs) * GiB : room - 4.0 * GiB - grow;
    size_t blk = (size_t)256 << 20;
    int per = (int)(blk / stride);
    long long fit = 0;
    if (lst) { double b = 0; while (fit < left && b + (double)lst[hot[fit].i] <= want) b += (double)lst[hot[fit++].i]; }
    else fit = want > 0 ? (long long)(want / (double)stride) : 0;
    if (fit > left) fit = left;
    /* every expert, where RAM holds them (the CPU then computes none: no RAM cache to come) and
     * the chain may take the arena: an eviction then copies nothing back */
    int full = 0, split = 0;
    {   void *ab; size_t as, au, ad; int an; QtChainArena xa;
        const double free_pool = room - 2.5 * GiB;
        if (!(gbs && *gbs) && left + on_card == all) {
            const int arena = q38fx_promote_rate() > 0 &&
                (qt_chain_arena(&ab, &as, &au, &ad, &an) || qt_chain_arena_exact(&xa));
            if (arena && free_pool >= all_b) { full = 1; fit = all; }
            else if (!unified && free_pool >= left_b) {
                const int loan = arena && ch->q38_auto && q38fx_arena_loan_planned(m);
                if (loan) for (int k = left; k < all - fixed; ++k)
                    hot[k].slot = qt_chain_slot(hot[k].i, hot[k].e);
                fit = q38fx_pool_split(hot, left, all - fixed, lst, stride, free_pool - left_b, loan);
                split = fit > left;
            }
        }
    }
    if (unified && !full) { free(hot); free(lst); return 0; }   /* the unified flow is the whole GGUF in the pool or nothing: the legacy flow decides */
    if (per < 1 || fit < 1) {
        fprintf(stderr, "[chain] qwen38: no RAM for a host pool (%.3f GB available, %.3f GB off-card experts, "
                        "%.3f GB embeddings, %.3f GB KV and state, %.3f GB prefix store, %.3f GB reserve; "
                        "partial cache could grow by %.3f GB)\n",
                available / 1.e9, left_b / 1.e9, ple_b / 1.e9, later / 1.e9, ps_b / 1.e9, 2.5 * GiB / 1.e9, grow / 1.e9);
        free(hot); free(lst);
        return 0;
    }
    /* The complete host pool already fits. Return any redundant
     * dense CPU matrices before registering it, without spending the
     * recovered bytes on more slots or changing the tier's plan. */
    if (full && qt_chain_devices() == 1 && q38fx_arena_loan_planned(m)) {
        const size_t released = q38fx_trim_trunk(ch, m);
        if (released) {
#if defined(__GLIBC__)
            malloc_trim(0);
#endif
            fprintf(stderr, "[chain] qwen38: released %zu dense host bytes before loading the full expert pool\n", released);
        }
    }
    /* the routes the pool takes by the history (to the experts the card leaves), and each layer's of
     * them the pool holds (the hottest first: the first fit of them) */
    int *pl = (int *)calloc((size_t)L, sizeof(int));
    if (!unified) {   /* (unified: below, once the plan says which experts the card leaves) */
        double hl = 0, ha = 0;
        for (int k = 0; k < left + on_card - fixed; k++) { ha += hot[k].n; if (k < left) hl += hot[k].n; }
        ch->pc_frac0 = ha > 0 ? hl / ha : (double)left / all;
        for (int k = 0; pl && k < (fit < left ? fit : left); k++) pl[hot[k].i]++;
    }
    qsort(hot, (size_t)fit, sizeof *hot, q38fx_layer_cmp);   /* a layer's pooled experts side by side: a prompt chunk's copies in few runs */
    /* packed: each place at its layer's size, a block's places side by side up to blk */
    int32_t *pbi = NULL; uint32_t *pbo = NULL; size_t *bsz = NULL;
    int nb = (int)((fit + per - 1) / per);
    if (lst) {
        pbi = (int32_t *)malloc((size_t)(fit > 0 ? fit : 1) * sizeof(int32_t)); pbo = (uint32_t *)malloc((size_t)(fit > 0 ? fit : 1) * sizeof(uint32_t));
        bsz = (size_t *)calloc((size_t)(fit > 0 ? fit : 1), sizeof(size_t));
        if (!pbi || !pbo || !bsz) { free(pbi); free(pbo); free(bsz); free(hot); free(lst); free(pl); return 0; }
        size_t o = 0; int b = 0;
        for (long long k = 0; k < fit; k++) {
            const size_t e = lst[hot[k].i];
            if (o + e > blk) { bsz[b++] = o; o = 0; }
            pbi[k] = b; pbo[k] = (uint32_t)o; o += e;
        }
        bsz[b] = o; nb = fit > 0 ? b + 1 : 0;
    }
    double t0 = now_s();
    ch->pool_buf = (CcBuf **)calloc((size_t)(nb > 0 ? nb : 1), sizeof(CcBuf *));
    ch->pool_of = (int32_t *)malloc((size_t)L * E * sizeof(int32_t));
    if (!ch->pool_buf || !ch->pool_of) { free(ch->pool_buf); free(ch->pool_of); ch->pool_buf = NULL; ch->pool_of = NULL; free(hot); free(lst); free(pbi); free(pbo); free(bsz); free(pl); return 0; }
    for (size_t j = 0; j < (size_t)L * E; j++) ch->pool_of[j] = -1;
    int pending[Q38_LAYERS] = {0};
    int release_pages = 0;
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    release_pages = ch->q38_auto && L > 0 && L <= Q38_LAYERS && left + on_card == all && fit >= left &&
                    !(gbs && *gbs) && qt_chain_devices() == 1;
    if (release_pages) {
        for (int k = 0; k < (int)fit; ++k) pending[hot[k].i]++;
        /* In a split load the tier has finished copying its own experts.
         * Release that pass before allocating the pinned host pool. */
        q38fx_release_loaded(m);
    }
#endif
    int got = 0;
    const char *local_opt = getenv("COLI_CUDA_Q38_POOL_LOCAL");
    const int sm86 = cc_device_capability(ch->dev) == 86;
    /* Registration is a host capability. On other CUDA GPUs use two
     * pairs of actual blocks to find out if it pays for itself. Keep
     * the stock path for small pools and single-CPU containers. */
    const int auto_local = ch->q38_auto && (sm86 || (nb >= 8 && qt_chain_devices() == 1)) &&
                           compat_cgroup_cpu_limit(NULL) != 1;
    int first_touch = q38_cuda_option("COLI_CUDA_Q38_POOL_LOCAL", auto_local);
    const int compare = first_touch && !sm86 && (!local_opt || !*local_opt);
    double local_cost = 0., pinned_cost = 0.;
    int team = q38fx_pool_team(unified && fit == all, nb);
    Q38PoolLayer *layers = team > 1 ? (Q38PoolLayer *)calloc((size_t)L, sizeof *layers) : NULL;
    if (layers) {
        (void)q38_direct();
        for (int i = 0; i < L; ++i) {
            q38_gg_expert_tensors(m, i, layers[i].t);
            if (!q38fx_pool_types(m, i, &layers[i].gb, &layers[i].db)) { free(layers); layers = NULL; break; }
        }
    }
    if (!layers) team = 1;
    int posted = 0;
    #pragma omp parallel if(team > 1) num_threads(team)
    {
        #pragma omp master
        {
            for (; got < nb; got++) {
                size_t bytes = lst ? bsz[got] : (size_t)(fit - (long long)got * per < per ? fit - (long long)got * per : per) * stride;
                const int probe = compare && first_touch && got >= 1 && got <= 4;
                const int pinned = probe && (got == 1 || got == 4);
                const double started = probe ? now_s() : 0.;
                if (first_touch && !pinned && !(ch->pool_buf[got] = cc_buf(bytes, CC_POOL))) first_touch = 0;
                if (!first_touch || pinned) ch->pool_buf[got] = cc_buf(bytes, CC_DOWN);
                if (!ch->pool_buf[got] || !cc_dev_addr(ch->pool_buf[got])) { cc_free(ch->pool_buf[got]); ch->pool_buf[got] = NULL; break; }
                if (probe && first_touch) {
                    double cost = (now_s() - started) / (double)bytes;
                    if (pinned) pinned_cost += cost;
                    else local_cost += cost;
                    if (got == 4) first_touch = local_cost > 0. && local_cost < .90 * pinned_cost;
                }
                // Leave the registration probes free of competing reads.
                if (team > 1 && (!compare || got >= 4)) {
                    while (posted < all) {
                        const int bi = pbi ? pbi[posted] : posted / per;
                        if (bi > got) break;
                        char *base = (char *)cc_ptr(ch->pool_buf[bi]);
                        const int first = posted;
                        do { ++posted; } while (posted < all && (pbi ? pbi[posted] : posted / per) == bi);
                        for (int lo = first; lo < posted; lo += 4) {
                            const int end = posted - lo > 4 ? lo + 4 : posted;
                            #pragma omp task firstprivate(lo, end, base)
                            {
                                for (int k = lo; k < end; ++k) {
                                    const size_t off = pbo ? pbo[k] : (size_t)(k % per) * stride;
                                    q38fx_pool_fill(&layers[hot[k].i], base + off, hot[k].e);
                                    if (release_pages) q38fx_pool_read_done(&pending[hot[k].i], layers[hot[k].i].t);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    free(layers);
    const long long planned = fit;
    if (lst) { long long k = 0; while (k < fit && pbi[k] < got) k++; fit = k; }   /* the places in the blocks it got */
    else if ((long long)got * per < fit) fit = (long long)got * per;
    free(bsz);
    ch->pool_local = first_touch;
    ch->pool_nb = got; ch->pool_per = per; ch->pool_stride = stride; ch->pool_n = (int)fit;
    ch->pool_bi = pbi; ch->pool_bo = pbo; ch->pool_lst = lst;
    /* The sort by layer can interleave the backed tail with misses. A
     * truncated block list no longer guarantees even the first 'left'. */
    if ((split || fixed) && fit < planned) {
        q38fx_pool_abort(ch); free(hot); free(pl);
        return 0;
    }
#if Q38_MMA_CPU
    const int split_iq4 = !unified && fit >= left && left + on_card == all && ch->q38_auto &&
                          cc_device_capability(ch->dev) == 89 && q38_iq4_supported();
    ch->pool_uva = got && (fit == all || split_iq4) && (q38_mma_supported() || q38_iq4_supported());
    for (int k = 0; ch->pool_uva && k < ch->pool_n; ++k) {
        const int block = q38fx_pool_blk(ch, k);
        if (!k || block != q38fx_pool_blk(ch, k - 1)) {
            const char *ptr = (const char *)cc_dev_addr(ch->pool_buf[block]);
            if (!ptr || q38fx_pool_off(ch, k) || ptr != q38fx_pool_hptr(ch, k)) ch->pool_uva = 0;
        }
    }
#endif
    if (unified && fit < (long long)all) {   /* nothing of the tier touched yet: the legacy flow takes over */
        fprintf(stderr, "[chain] qwen38: the unified warm start: %lld of the %d places of the pinned pool fit; the legacy warm start runs\n", fit, all);
        q38fx_pool_abort(ch); free(hot); free(pl);
        return 0;
    }
    double pool_b = 0;   /* the bytes its places take */
    for (long long k = 0; k < fit; k++) pool_b += (double)Q38FX_LST(hot[k].i);
    double ta = now_s();
    if (unified) {
        uin = (uint8_t *)calloc((size_t)all, 1);
        int *pl0 = (int *)malloc((size_t)all * sizeof(int)), *pe0 = (int *)malloc((size_t)all * sizeof(int));
        Q38FXHot *th = (Q38FXHot *)malloc((size_t)all * sizeof *th);
        if (!uin || !pl0 || !pe0 || !th) {   /* still before the plan: the tier is untouched */
            free(uin); free(pl0); free(pe0); free(th);
            q38fx_pool_abort(ch); free(hot); free(pl);
            return 0;
        }
        if (use_hist) qt_heat_order(rt_counts_all(), L, E);
        uplan = qt_plan_fill(pl0, pe0, all);   /* from here the tier's budget is reserved: no way back */
        for (int i = 0; i < uplan; i++) uin[pl0[i] * E + pe0[i]] = 1;
        left = all - uplan; on_card = uplan;
        {   /* the routes the pool takes by the history, as the legacy order has them: the experts the card leaves, hottest first */
            int nl = 0, nc = 0;
            for (int g = 0; g < all; g++) if (!uin[g]) th[nl++] = hot[g];
            for (int g = 0; g < all; g++) if (uin[g]) th[left + nc++] = hot[g];
            qsort(th, (size_t)nl, sizeof *th, q38fx_hot_cmp);
            double hl = 0, ha = 0;
            for (int k = 0; k < all; k++) { ha += th[k].n; if (k < left) hl += th[k].n; }
            ch->pc_frac0 = ha > 0 ? hl / ha : (double)left / all;
            for (int k = 0; pl && k < left; k++) pl[th[k].i]++;
        }
        free(th);
        const double tw0 = posted ? t0 : now_s();
        #pragma omp parallel for schedule(dynamic, 4) if(posted < all)
        for (int g = posted; g < all; g++) {   /* hot[g] is (g / E, g % E): the places are in layer order */
            const int li = hot[g].i, ei = hot[g].e;
            const gguf_tensor *t[3]; q38_gg_expert_tensors(m, li, t);
            int64_t gb, db; q38fx_pool_types(m, li, &gb, &db);
            char *dst = (char *)q38fx_pool_hptr(ch, g);
            q38_gg_pool_read(t, dst, ei, gb, db);
            if (release_pages) q38fx_pool_read_done(&pending[li], t);
        }
        /* Upload planned VRAM slots in strict decreasing heat order (pl0[0..uplan-1]):
         * hottest backbone sits at the front [0, ar_floor) across all 48 layers, while the
         * loanable arena tail [ar_floor, ar_bytes) holds only the coldest marginal bonus experts. */
        for (int i = 0; i < uplan; i++) {
            const int li = pl0[i], ei = pe0[i], g = li * E + ei;
            int64_t gb, db; q38fx_pool_types(m, li, &gb, &db);
            const char *dst = q38fx_pool_hptr(ch, g);
            const size_t off[3] = {0, Q38FX_PAD(gb), 2 * Q38FX_PAD(gb)};
            qt_note_planned(li, ei, (const uint8_t *)dst, (const uint8_t *)dst + off[1], (const uint8_t *)dst + off[2], NULL, NULL, NULL);
        }
        free(pl0); free(pe0);
        qt_fill_wait();
        fprintf(stderr, "[qtier] qwen38: warm start, %d of the GGUF's experts in VRAM, the history's most used first (%s), unified with the host pool: "
                        "every expert read once into its pinned place -- %.1f s\n",
                uplan, use_hist ? ".coli_usage" : "no history: expert by expert across the layers", now_s() - tw0);
        free(uin); uin = NULL;
        if (!left) {   /* the card holds the whole GGUF: no pool to keep */
            q38fx_pool_abort(ch); free(hot); free(pl);
            return 1;
        }
    }
    else {
        const int d2h = q38fx_pool_d2h_on();
        uint8_t *vram_ok = d2h ? (uint8_t *)calloc((size_t)(fit > 0 ? fit : 1), 1) : NULL;
        if (vram_ok) {
            for (int k = 0; k < (int)fit; k++) {
                ColiCudaTensor *tg = NULL, *tu = NULL, *td = NULL;
                const void *dg = NULL, *du = NULL, *dd = NULL; const float *sc = NULL;
                int64_t gb, db;
                if (!qt_chain_resident(hot[k].i, hot[k].e, ch->dev, &tg, &tu, &td) ||
                    !q38fx_pool_types(m, hot[k].i, &gb, &db) ||
                    !cc_tensor_dev(tg, &dg, &sc, NULL) || !cc_tensor_dev(tu, &du, &sc, NULL) || !cc_tensor_dev(td, &dd, &sc, NULL))
                    continue;
                char *dst = (char *)q38fx_pool_hptr(ch, k);
                if (coli_cuda_pipe_download(ch->dev, dg, dst, (size_t)gb) &&
                    coli_cuda_pipe_download(ch->dev, du, dst + Q38FX_PAD(gb), (size_t)gb) &&
                    coli_cuda_pipe_download(ch->dev, dd, dst + 2 * Q38FX_PAD(gb), (size_t)db))
                    vram_ok[k] = 1;
            }
        }
        #pragma omp parallel for schedule(dynamic, 4)
        for (int k = 0; k < (int)fit; k++) {
            const gguf_tensor *t[3]; q38_gg_expert_tensors(m, hot[k].i, t);
            if (vram_ok && vram_ok[k]) {
                if (release_pages) q38fx_pool_read_done(&pending[hot[k].i], t);
                continue;
            }
            int64_t gb, db; q38fx_pool_types(m, hot[k].i, &gb, &db);
            char *dst = (char *)q38fx_pool_hptr(ch, k);
            q38_gg_pool_read(t, dst, hot[k].e, gb, db);
            if (release_pages) q38fx_pool_read_done(&pending[hot[k].i], t);
        }
        free(vram_ok);
    }
    for (int k = 0; k < (int)fit; k++) ch->pool_of[(size_t)hot[k].i * E + hot[k].e] = k;
    if (fit == planned && ch->pool_n >= left && left + on_card == all) {
        /* Readahead can bring back the end of a completed layer. */
        if (release_pages) q38fx_release_loaded(m);
        /* A complete pool already budgeted every uncompressed PLE row.
         * With a single CUDA stream the smaller resident form can replace
         * a reclaimable file mapping without competing with any experts. */
        if (full && ch->pool_n == all && ch->q38_auto && !m->mtp && !ch->mtp_on &&
            g_q38_mux_slots <= 1 && qt_chain_devices() == 1 && !m->ple_pack.rows &&
            ple_b > 0. && q38fx_arena_loan_planned(m))
            (void)q38fx_try_pack_ple(m, 0., 0);
        if (!ch->dm_cap0 && (ch->dm_cap0 = (int *)malloc((size_t)L * sizeof(int))))
            for (int i = 0; i < L; i++) ch->dm_cap0[i] = m->cache[i].cap;
        for (int i = 0; i < L; i++)
            if (!m->cache[i].n && m->cache[i].cap > 1) (void)q38_cache_slots_set(&m->cache[i], 1);
    }
    /* a decode step's pooled experts: COLI_CUDA_CHAIN_POOL_READ=1 the device's over the bus, 0 the
     * CPU's, else measured on the machine (q38fx_pd_begin). Prefill keeps ch->pool_cpu unless
     * COLI_CUDA_CHAIN_POOL_READ_PREFILL=1 asks for the bus on prompts too. */
    const char *pr = getenv("COLI_CUDA_CHAIN_POOL_READ"), *prp = getenv("COLI_CUDA_CHAIN_POOL_READ_PREFILL");
    ch->pool_cpu = !(pr && *pr == '1' && prp && *prp == '1');
    ch->pd_mode = pr && *pr == '1' ? 2 : pr && *pr == '0' ? 1 : 0;
    ch->dm_read = 0;   /* the table again, with the pool */
    /* a prompt chunk's staging: the most pooled experts any layer has, within Q38FX_PROMPT_STAGE
     * (the chain's reserve counted it) and what the expert budget gave it past that
     * (qt_stage_extra); a layer's past it are read where they are */
    int hmax = 0;
    size_t peak = 0;
    for (int i = 0, k = 0; i < L; i++) {
        const int start = k;
        while (k < (int)fit && hot[k].i == i) ++k;
        const int h = k - start;
        if (h > hmax) hmax = h;
        if (lst && (size_t)h * lst[i] > peak) peak = (size_t)h * lst[i];
    }
    size_t extra = qt_stage_extra();
    if (split && extra && !q38fx_stage_mb_env() && !getenv("COLI_CUDA_STAGE_EXTRA_MB") &&
        ch->kvh && q38_host_kv16() && q38fx_kv_lazy_on() && q38_cuda_option("COLI_CUDA_Q38_MAPPED_KV", 1) &&
        c->kv_heads == 2 && c->head_dim == 256 && c->idx_dim == 128 && c->idx_ratio == 4) {
        int top = m->kv_cap > 0 ? m->kv_cap : m->max_t > 0 ? m->max_t : qwen38_max_ctx();
        if (c->max_positions > 0 && top > c->max_positions) top = c->max_positions;
        extra = q38fx_split_stage(extra, top, ch->n_attn, (size_t)(pool_b - left_b));
    }
    const size_t base_stage = Q38FX_PROMPT_STAGE + extra;
    if (split && eligible && ch->pool_n >= left && fit == planned &&
        peak > base_stage && !ch->fixed_table && !ch->score_credit && !ch->ws_arena) {
        size_t spare = 0;
        if (q38fx_fixed_room(ch, m, &spare, NULL))
            ch->score_credit = q38fx_layer_credit(peak, base_stage, spare);
    }
    const size_t staged = base_stage + ch->score_credit;
    size_t stage_max = staged > ch->fixed_bytes ? staged - ch->fixed_bytes : 0;
    /* A small change in available host memory can push the fixed weights
     * across the admission threshold. What matters for prefill is whether
     * the largest remaining layer actually fits in the transfer buffer. */
    ch->fixed_batch = ch->fixed_n && batch_room > fixed_room && q38fx_stage_short(peak, stage_max);
    if (ch->fixed_batch) stage_max = q38fx_batch_stage(stage_max, lst, L);
    int pcap = (int)(stage_max / stride);
    if (pcap > hmax) pcap = hmax;
    size_t sbytes = (size_t)pcap * stride;
    if (lst) {   /* places at each layer's size: as many bytes as the layer that wants most has, within the same */
        sbytes = peak < stage_max ? peak : stage_max;
        pcap = hmax;
    }
    if (q38fx_ms_on() && sbytes < stage_max && left > 0 && (ch->dm_stage = q38fx_pool_stage(ch, m, stage_max, on_card))) {
        /* Q38_MISS_STAGE: the whole of it (the chain's reserve counted it), for a prompt chunk's missed experts */
        sbytes = stage_max;
        if (pcap < (int)(stage_max / stride)) pcap = (int)(stage_max / stride);
    }
    if (pcap > 0 && sbytes > 0 && (ch->dm_stage || (ch->dm_stage = q38fx_pool_stage(ch, m, sbytes, on_card)))) { ch->dm_stage_cap = pcap; ch->dm_stage_size = sbytes; }
    /* A mapped pool can use the copy engine independently of CPU ISA.
     * The same probe covers every supported GGUF expert format. */
    ch->prefetch_gbs = 0.;
    if (got && fit && ch->dm_stage && ch->q38_auto &&
        !ch->mtp_on && g_q38_mux_slots <= 1 && qt_chain_devices() == 1 &&
        q38_cuda_option("COLI_CUDA_Q38_LINK_TUNE", 1)) {
        ch->prefetch_gbs = q38fx_measure_bus(ch, 1);
        fprintf(stderr, "[chain] qwen38: SM%d host-to-device bandwidth %.2f GB/s (median of three copies)\n",
                cc_device_capability(ch->dev), ch->prefetch_gbs);
    }
    /* The link probe uses the small bank before decode or graphs acquire
     * views of it. Keep that bank on slow links, in a shared workspace,
     * or when the wider one cannot coexist with the graph reserve. */
    if (ch->fixed_batch && ch->dm_stage && !ch->ws_arena && !ch->verify_store &&
        q38fx_fast_link(ch) && q38fx_stage_fifo_on() && q38fx_ring_on() &&
        cc_fetch_stage_ready() && q38_cuda_option("COLI_CUDA_Q38_PHASE_STAGE", 1)) {
        const size_t want = q38fx_phase_bank(staged, fixed_room, ch->fixed_bytes);
        size_t avail = 0, total = 0;
        if (q38fx_phase_worthwhile(want, ch->dm_stage_size) && coli_cuda_mem_info(ch->dev, &avail, &total) &&
            avail >= want && avail - want >= ((size_t)192 << 20)) {
            CcBuf *next = cc_buf(want, CC_DEV);
            if (next) {
                cc_free(ch->dm_stage);
                ch->dm_stage = next;
                ch->dm_stage_size = want;
                ch->fixed_batch = 0;
            }
        }
    }
    /* the staging: the GEMV kernels' word loads over the bus came at a third of its rate, a
     * copy in 16-byte loads first at the whole of it (Q38FX_STAGE places; past them, a step's
     * pooled experts are read where they are). None where the CPU takes the pool's slots: a
     * decode step's table then holds none of them and a prompt chunk has more slots than the
     * staging maps, while its kernel scanned every step's routes for nothing (3.8 us a layer of
     * a Qwen3.8 decode step on an RTX PRO 4000). Where the path is measured (pd_mode 0) the
     * staging is there for the steps over the bus and cc_moe has it only in those (q38fx_pd_set) */
    const char *pst = getenv("COLI_CUDA_CHAIN_POOL_STAGE");   /* 0: the kernels read the pool where it is (A/B) */
    int nst = (pst && *pst == '0') || (ch->pool_cpu && ch->pd_mode == 1) ? 0 : Q38FX_STAGE;
    ch->dec_stage = NULL;
    if (nst && cc_moe_stage_ready()) {
        if (ch->dm_stage && q38fx_stage_reuse_on()) {
            size_t usable = ch->dm_stage_size > CC_MOE_STAGE_MAP ? ch->dm_stage_size - CC_MOE_STAGE_MAP : 0;
            int cap_slots = stride > 0 ? (int)(usable / stride) : 0;
            int want = Q38_SPEC_ROWS * c->topk;
            if (want > 64) want = 64;
            if (want > cap_slots) want = cap_slots;
            if (want > 0 && cc_moe_stage(ch->dm_stage, stride, want)) { ch->dec_stage = ch->dm_stage; nst = want; }
        }
        if (!ch->dec_stage && (ch->pool_stage = cc_buf(CC_MOE_STAGE_MAP + (size_t)nst * stride, CC_DEV))) {
            if (!cc_moe_stage(ch->pool_stage, stride, nst)) { cc_free(ch->pool_stage); ch->pool_stage = NULL; }
            else ch->dec_stage = ch->pool_stage;
        }
    }
    ch->pd_stg = ch->dec_stage != NULL; ch->pd_st_slot = stride; ch->pd_st_n = nst;
    if (ch->dec_stage && ch->pool_cpu && !cc_moe_stage(NULL, 0, 0)) {
        cc_free(ch->pool_stage); ch->pool_stage = NULL; ch->dec_stage = NULL; ch->pd_stg = 0;
    }
    else if (ch->pool_cpu) ch->pd_stg = 0;
    /* what a chunk stages, and the measures */
    ch->pc_stage_bytes = 0;
    for (int i = 0; pl && i < L; i++) ch->pc_stage_bytes += (double)(pl[i] < q38fx_stage_cap(ch, i) ? pl[i] : q38fx_stage_cap(ch, i)) * (double)q38fx_lstride(ch, i);
    free(pl);
    if (ch->pool_cpu && fit > 0 && (q38fx_pd_probe_on() || !q38fx_rows_stage_on() || !ch->dm_stage)) {   /* the CPU's time a slot over four layers spread (hot: by layer now), for each team */
        ch->pc_bus_gbs = q38fx_measure_bus(ch, 0);
        int teams[2] = {0, 0}, nt = 1;
#ifdef _OPENMP
        teams[0] = omp_get_max_threads();
        if (coli_cpu_budget() > teams[0]) teams[nt++] = coli_cpu_budget();   /* never past a container's CPU quota (#2914) */
#endif
        for (int ti = 0; ti < nt; ti++) {
            g_q38fx_pg_team = teams[ti];
            double us = 0; int nl = 0;
            for (int t = 0, k = 0; t < 4; t++) {
                int ex[24], nex = 0, li = t * L / 4;
                while (k < (int)fit && hot[k].i < li) k++;
                for (; k < (int)fit && hot[k].i == li; k++) if (nex < 24) ex[nex++] = hot[k].e;
                double u = nex ? q38fx_cpu_probe(ch, m, li, ex, nex) : 0;
                if (u > 0) { us += u; nl++; }
            }
            us = nl ? us / nl : 0;
            if (us > 0 && (ch->pc_slot_us <= 0 || us < ch->pc_slot_us)) { ch->pc_slot_us = us; ch->pc_team = teams[ti]; }
        }
        g_q38fx_pg_team = ch->pc_team;
    }
#if Q38_MMA_CPU
    q38fx_iq4_probe(ch, m);
    /* Reuse a successful initial bus probe. When decode calibration
     * is disabled, time the same local PCIe path without changing the
     * state visible to speculative decode. No copies during a turn. */
    ch->host_bus_gbs=ch->pc_bus_gbs > 0. ? ch->pc_bus_gbs : ch->prefetch_gbs;
    if (ch->pool_uva && fit && ch->dm_stage && ch->host_bus_gbs<=0. &&
        q38_cuda_option("COLI_CUDA_Q38_CPU_TUNE", ch->q38_host_auto) && omp_get_num_procs()>=7 &&
        !ch->promo_partial && !ch->mtp_on && g_q38_mux_slots<=1 && qt_chain_devices()==1 &&
        m->c.layers==48 && m->c.experts==512 && m->c.topk==10 && m->c.hidden==2560 && m->c.inter==640) {
        const char *opt=getenv("COLI_CUDA_Q38_CPU_DOWN");
        if (!opt || !*opt || (atoi(opt)>0 && atoi(opt)<=1000)) {
            ch->host_bus_gbs = q38fx_measure_bus(ch, 0);
        }
    }
#endif
    if (ch->pool_cpu && fit > 0 && !ch->srv) q38fx_srv_up(ch, m);
    if (ch->srv && !ch->hd_tab) q38fx_head_pool(ch, m);
    if (posted && ch->pool_n == all && full)
        fprintf(stderr, "[chain] qwen38: host pool, every expert (the %d the card leaves and its own %d) in %.2f GiB of page-locked RAM "
                        "the device reads over the bus (%.1f s to allocate and load with %d threads; COLI_CUDA_CHAIN_POOL=0 off)\n",
                left, on_card, pool_b / GiB, now_s() - t0, team);
    else if (ch->pool_n == all && full)
        fprintf(stderr, "[chain] qwen38: host pool, every expert (the %d the card leaves and its own %d) in %.2f GiB of page-locked RAM "
                        "the device reads over the bus (%.1f s to allocate, %.1f s to read; COLI_CUDA_CHAIN_POOL=0 off)\n",
                left, on_card, pool_b / GiB, ta - t0, now_s() - ta);
    else
        fprintf(stderr, "[chain] qwen38: host pool, %d of the %d experts the card leaves in %.2f GiB of page-locked RAM the device "
                        "reads over the bus, the history's most used first (%.1f s to allocate, %.1f s to read; COLI_CUDA_CHAIN_POOL=0 off, "
                        "COLI_CUDA_CHAIN_POOL_GB sets it)\n",
                split ? left : ch->pool_n, left, pool_b / GiB, ta - t0, now_s() - ta);
    if (ch->dec_stage) fprintf(stderr, "[chain] qwen38: a step's pooled experts copied to the device first (%d places, %.1f MiB%s%s)\n",
                                nst, ch->pool_stage ? (double)nst * stride / 1048576.0 : 0.0,
                                ch->dec_stage == ch->dm_stage ? ", sharing dm_stage" : "",
                                ch->pool_cpu ? "; in a decode step over the bus" : "");
    ch->dm_skip_on = cc_wait_host_if_ready();
    { const char *e = getenv("COLI_CUDA_CHAIN_HOST_SKIP"); if (e && *e == '0') ch->dm_skip_on = 0; }
    if (ch->pool_cpu && ch->pd_mode == 0)
        fprintf(stderr, "[chain] qwen38: a decode step's pooled experts on the CPU or read by the device over the bus, whichever "
                        "the first decode steps measure faster (COLI_CUDA_CHAIN_POOL_READ=1 the bus, 0 the CPU)\n");
    if (ch->dm_stage) {
        int pmin = q38fx_stage_cap(ch, 0), pmax = pmin;
        for (int i = 1; i < L; i++) { int q = q38fx_stage_cap(ch, i); if (q < pmin) pmin = q; if (q > pmax) pmax = q; }
        fprintf(stderr, "[chain] qwen38: a prompt chunk's layer's pooled experts copied to the device while the layers "
                        "before it run (%d to %d places a layer, %.1f MiB; the most a layer has: %d%s)\n",
                pmin, pmax, (double)ch->dm_stage_size / 1048576.0, hmax, ch->pool_lst ? "; each at its layer's size" : "");
    }
    if (ch->pool_cpu && ch->dm_stage && ch->pc_bus_gbs > 0 && ch->pc_slot_us > 0 && ch->pc_frac0 > 0) {
        const double slot_ms = (double)m->c.topk * L * ch->pc_frac0 * ch->pc_slot_us / 1e3;   /* a prompt row's on the CPU */
        const double rows = Q38FX_PC_BUS * ch->pc_stage_bytes / ch->pc_bus_gbs / 1e6 / slot_ms;
        fprintf(stderr, "[chain] qwen38: a prompt's pooled experts on the CPU where that takes at most %.1f times their copy (%.2f GB "
                        "a chunk at %.1f GB/s; %.1f us a slot on the CPU's %d threads, %.1f %% of the routes to the pool by the history): "
                        "prompts of up to about %d rows (COLI_CUDA_CHAIN_POOL_CPU_ROWS=%d at most, 0 off)\n",
                Q38FX_PC_BUS, ch->pc_stage_bytes / 1e9, ch->pc_bus_gbs, ch->pc_slot_us, q38fx_pg_threads(), 100.0 * ch->pc_frac0,
                rows < q38fx_pc_rows() ? (int)rows : q38fx_pc_rows(), q38fx_pc_rows());
    }
    free(hot);
    if (split || fixed) {
        if (q38fx_promote_init(ch, m))
            fprintf(stderr, "[chain] qwen38: %d additional experts back %.3f GB of the device arena for KV and scratch; "
                    "%.3f GB stay exclusively on the card\n", ch->pool_n - left,
                    (ch->ar_bytes - ch->ar_pinned) / 1.e9, ch->ar_pinned / 1.e9);
    } else if (ch->pool_n == all && full) {
        q38fx_promote_init(ch, m);
        if (L == Q38_LAYERS && E == Q38_EXPERTS && ch->own && !ch->placement.prior)
            ch->placement.prior = q38_profile_load(ch->q38_auto);
    }
    /* the partial pool's promotions where the pool lacks experts the card leaves (the SSD's regime). A pool that
     * holds every one of them but not the card's own (a RAM cap the card's set leaves room in) keeps the card's
     * set: a promotion there put out an expert RAM held nowhere else, which the file then gave back (an RTX 5090,
     * Qwen3.8 IQ1_M at --ram 16: 1671 of 1671 pooled, 0.3-1.4 GB read a request, decode 15-55% slower) */
    else if (q38fx_promote_partial_on() && q38fx_promote_rate() > 0 && g_q38_gguf && !(gbs && *gbs) && ch->pool_n > 0 && ch->pool_n >= left)
        fprintf(stderr, "[chain] qwen38: the host pool holds every expert the card leaves (%d): the card keeps its set, no "
                        "promotions from the file\n", ch->pool_n);
    else if (q38fx_promote_partial_on() && q38fx_promote_rate() > 0 && g_q38_gguf && !(gbs && *gbs) && ch->pool_n > 0 && ch->pool_of) {
        /* the SSD's regime: the card learns the conversation from the experts the pool and the file give it */
        size_t mx = 0;
        for (int i = 0; i < L; i++) { int64_t gb, db; if (q38fx_pool_types(m, i, &gb, &db) && 2 * Q38FX_PAD(gb) + (size_t)db > mx) mx = 2 * Q38FX_PAD(gb) + (size_t)db; }
        const int nr = 64;
        ch->pr_ticket = (unsigned *)calloc((size_t)nr, sizeof(unsigned));
        ch->pr_fly = (uint8_t *)calloc((size_t)all, 1);
        if (mx && ch->pr_ticket && ch->pr_fly && cc_reserve(&ch->pr_stage, (size_t)nr * mx, CC_UP)) {
            ch->pr_nslots = nr; ch->pr_slot_bytes = mx; ch->promo_partial = 1;
            if (q38fx_promote_init(ch, m))
                fprintf(stderr, "[chain] qwen38: promotions with %d of the %d experts the card leaves in the pool: the others come up from "
                                "the file (%d places of %.2f MiB in page-locked RAM; COLI_CUDA_CHAIN_PROMOTE_PARTIAL=0: none)\n",
                        ch->pool_n, left, nr, mx / 1048576.0);
            else { ch->promo_partial = 0; ch->pr_nslots = 0; cc_free(ch->pr_stage); ch->pr_stage = NULL; }
        }
    }
    #undef Q38FX_LST
    free(uin);
    return unified || (fit == planned && ch->pool_n >= left && left + on_card == all);
}
static void q38fx_pool_init(Model *m) {
    /* A failed host registration can still leave a partial pool. Let the
     * file-backed reader share its pages with the rest of the system then. */
    if (!q38fx_pool_init_ex(m, 0, 0) && m->ple_pack.rows) {
        Q38FlashChain *ch = q38fx_of(m);
        if (ch && ch->fixed_table) q38fx_fixed_drop(ch);
        q38_ple_pack_free(&m->ple_pack);
    }
}
/* the unified warm start + host pool (see q38fx_pool_init_ex): 1 when it ran, 0 when the legacy flow must run */
static int q38fx_warm_pool_init(Model *m, int hist) { return q38fx_pool_init_ex(m, 1, hist); }

#include "q38_flash_stage.h"
#include "q38_flash_prefill.h"

/* Decode, verification and graph capture.
 *
 * A verification step can contain several rows of one conversation.
 * A multiplexed step uses a separate place for each conversation's state.
 * q38fx_forward_impl decides which steps may use a recorded graph. */

/* A caller that only wants each logit row's argmax (m->greedy_out: a greedy decode's verify or
 * step) has the card pick them (cc_pick_rows) and copy down two words a row instead of the
 * rows' 248,320 logits, which the host copied and scanned again (Qwen3.8-Flash-Next on an RTX
 * PRO 4000: 4 MB a verify of four rows, then a row's copy and scan a token, 0.7-0.9 ms between
 * a verify and the next draft). A decode step's or verify's rows of one chunk.
 * COLI_CUDA_CHAIN_GREEDY_CARD=0: the logits down. */
static int q38fx_greedy_ok(Model *m, int S, int nlogits) {
    const char *e = getenv("COLI_CUDA_CHAIN_GREEDY_CARD");
    const int on = !(e && *e == '0');
    const Q38FlashChain *ch = g_cuda_chain ? q38fx_of(m) : NULL;
    return on && m->greedy_out && ch && ch->ok && !ch->failed && S <= Q38_SPEC_ROWS && nlogits >= 1 && nlogits <= S &&
           S <= q38fx_rows_env() && cc_pick_rows_ready();
}
/* A split pool can have enough RAM for the host KV already budgeted by
 * q38_state_later, yet too few replaceable experts for a second KV bank
 * in VRAM. Serve fixes its capacity before READY. At that one point the
 * zeroed host rows have no readers and can become the mapped planes
 * themselves. Keep the pooled keys and one layer's window on the device.
 * The ordinary device mirror stays preferable whenever it fits. */
static int q38fx_small_full_pool(const Q38FlashChain *ch) {
    return ch->ar_view && ch->q38_auto && !ch->promo_partial && ch->pool_n == Q38_KEYS &&
           ch->ar_bytes && ch->ar_bytes < ((size_t)2 << 30);
}
/* Allocate the same three regions consecutively before they are bound
 * to any graph or table. Once attention finishes, a compact expert
 * group can use the whole block for its intermediate. A failed
 * allocation leaves the decode stage and both window pointers intact. */
static int q38fx_join_windows(Q38FlashChain *ch, const Cfg *c, size_t bk) {
    const size_t stage = ch->dm_stage_size;
    if (!g_q38fx_compact || !ch->ar_pinned || !ch->dm_stage || ch->dm_stage != ch->dec_stage ||
        ch->kv_stage_store || ch->dm_stage_saved || ch->dm_stage_down || ch->fixed_table ||
        ch->dm_read || ch->dm_tabb || ch->pd_stg || ch->gr_captures || ch->ret_frame_active ||
        ch->joined_storage || ch->kv_window_k || ch->kv_window_v || !cc_slice_ready() ||
        !stage || stage != cc_bytes(ch->dm_stage) || (stage & 255) || !bk || (bk & 255) ||
        bk > (SIZE_MAX - stage) / 2 || !q38fx_moe_group_on() || !cc_moe_cols_ready() ||
        q38fx_stage_mb_env() || getenv("COLI_CUDA_STAGE_EXTRA_MB") ||
        getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") || getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS") ||
        !q38_cuda_option("COLI_CUDA_Q38_GROUP_FIT", 1)) return 0;
    const size_t size = stage + 2 * bk;
    const size_t hid = cc_moe_hid_floats(Q38FX_WINDOW_GROUP, c->topk, 128, c->inter, c->experts) * 4;
    if (size < hid || stage >= hid || !cc_finish()) return 0;
    CcBuf *store = cc_buf(size, CC_DEV);
    if (!store) return 0;
    CcBuf *bank = cc_slice(store, 0, stage);
    CcBuf *k = cc_slice(store, stage, bk);
    CcBuf *v = cc_slice(store, stage + bk, bk);
    if (!bank || !k || !v) {
        cc_free(bank); cc_free(k); cc_free(v); cc_free(store);
        return 0;
    }
    cc_free(ch->dm_stage);
    ch->dm_stage = ch->dec_stage = bank;
    ch->kv_window_k = k; ch->kv_window_v = v;
    ch->kv_stage_store = store;
    ch->stage_dirty = 1;
    return 1;
}
static int q38fx_share_serve_kv(Q38FlashChain *ch, Model *m) {
    const Cfg *c = &m->c;
    const int top = m->kv_cap, L = c->layers;
    if ((!ch->ar_pinned && !q38fx_small_full_pool(ch)) || ch->ar_pinned > ch->ar_bytes || !ch->ar_view || !ch->q38_auto ||
        ch->cap || ch->kc_base || ch->kv_shared || ch->kv_window_k || ch->kv_made || ch->promo_partial ||
        m->kv_len || m->mtp || ch->mtp_on || g_q38_mux_slots > 1 || m->mux_rows ||
        !q38_host_kv16() || !ch->kvh || !q38fx_kv_lazy_on() || top <= Q38FX_KV_BASE_CAP ||
        !m->K || !m->V || !m->IK || L > Q38_LAYERS || ch->n_attn < 1 ||
        c->kv_heads != 2 || c->head_dim != 256 || c->idx_dim != 128 || c->idx_ratio != 4 ||
        !q38_cuda_option("COLI_CUDA_Q38_MAPPED_KV", 1)) return 0;
    const size_t bk = (size_t)top * c->kv_heads * c->head_dim * 2;
    const size_t bi = (size_t)top * c->idx_dim * 4;
    const size_t bp = (size_t)(top / c->idx_ratio + 1) * c->idx_dim * 4;
    const size_t host = (size_t)ch->n_attn * (2 * bk + bi);
    const size_t pooled = (size_t)ch->n_attn * bp, dev = 2 * bk + pooled;
    if (host + pooled <= ch->ar_bytes - ch->ar_pinned && host + pooled <= ch->ar_bytes - ch->ar_bytes / 3)
        return 0;
    int count = 0;
    for (int i = 0; i < L; i++) if (q38fx_attn_at(c, i)) {
        if (!m->K[i] || !m->V[i] || !m->IK[i] || ch->kc[i] || ch->vc[i] || ch->ik[i] || ch->pk[i] ||
            ch->kv_valid[i] || ch->pk_valid[i]) return 0;
        count++;
    }
    if (count != ch->n_attn) return 0;
    size_t avail, total;
    if (!coli_cuda_mem_info(ch->dev, &avail, &total)) return 0;
    if (avail < dev + ((size_t)192 << 20)) {
        fprintf(stderr, "[chain] qwen38: shared KV needs %.3f GB outside the arena including graph headroom, %.3f GB free\n",
                (dev + ((size_t)192 << 20)) / 1.e9, avail / 1.e9);
        return 0;
    }
    int local = ch->pool_local;
    for (int i = 0; i < L; ++i) if (q38fx_attn_at(c, i)) {
        ch->pk[i] = cc_buf(bp, CC_DEV);
        ch->kc[i] = q38fx_mapped_plane(bk, &local);
        ch->vc[i] = q38fx_mapped_plane(bk, &local);
        ch->ik[i] = q38fx_mapped_plane(bi, &local);
        if (!ch->pk[i] || !ch->kc[i] || !ch->vc[i] || !ch->ik[i] ||
            !cc_ptr(ch->kc[i]) || !cc_ptr(ch->vc[i]) || !cc_ptr(ch->ik[i])) goto fail;
    }
    if (!q38fx_join_windows(ch, c, bk)) {
        ch->kv_window_k = cc_buf(bk, CC_DEV);
        ch->kv_window_v = cc_buf(bk, CC_DEV);
    }
    if (!ch->kv_window_k || !ch->kv_window_v) goto fail;
    /* Commit only after every allocation succeeds. The original host
     * pages have not been touched, so this needs one physical bank. */
    for (int i = 0; i < L; ++i) if (q38fx_attn_at(c, i)) {
        free(m->K[i]); free(m->V[i]); free(m->IK[i]);
        m->K[i] = cc_ptr(ch->kc[i]); m->V[i] = cc_ptr(ch->vc[i]); m->IK[i] = cc_ptr(ch->ik[i]);
    }
    ch->kv_shared = 1; ch->cap = top;
    q38fx_kv_cache_init(ch, c, top);
    fprintf(stderr, "[chain] qwen38: shared KV at %d positions, %.3f GB of host rows, %.3f GB device window and pooled keys\n",
            top, host / 1.e9, dev / 1.e9);
    return 1;
fail:
    q38fx_mirror_free(ch, c);
    return 0;
}
/* Called after the last served request and any prefix save. Even when
 * CUDA failed, the CPU used the mapped rows until this point. */
static void q38fx_release_serve_kv(Model *m) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!ch || !ch->kv_shared) return;
    for (int i = 0; i < m->c.layers; ++i) if (q38fx_attn_at(&m->c, i))
        { m->K[i] = m->V[i] = NULL; m->IK[i] = NULL; }
    ch->kv_shared = 0;
    q38fx_mirror_free(ch, &m->c);
}
/* A server's first long prompt grew the chain's buffers to a chunk's rows on its way: page-locked
 * host memory at 0.2 ms a MB (the K/V rows down, 122 MB, the streams down, 84 MB, a prompt-end
 * snapshot, 118 MB), and a growth frees the buffer it replaces, which waits for the stream (the
 * MTP head's ones: 32 ms of queued work). With the backend's module, which the runtime loads at the
 * first tile, a 4180-token prompt's first token came 0.25-0.3 s later as a server's first request
 * than as its second (unsloth UD-Q2_0 on an RTX PRO 4000). They are reserved before the first
 * request instead, at the sizes that prompt leaves, inside what q38fx_reserve_bytes kept for them. */
static void q38fx_prewarm(Model *m) {
    Q38FlashChain *ch = g_cuda_chain ? q38fx_of(m) : NULL;
    if (!ch || !ch->ok || ch->failed || cc_lost()) return;
    Cfg *c = &m->c; const int CH = q38fx_storage_rows(), W = c->hc_width, H = c->hidden, C = c->hc_count;
    if (CH > q38fx_rows_env())
        fprintf(stderr, "[chain] qwen38: %d prompt rows within the %d-row mapped reservation\n", q38fx_rows_env(), CH);
    const double t0 = now_s();
    /* On a split pool size the standalone KV window only after all
     * required chunk allocations are visible to the device. */
    const int share = ch->ar_pinned || q38fx_small_full_pool(ch);
    int ok = share || q38fx_mirror_need(ch, m, Q38FX_KV_BASE_CAP);
    if (ok) ok = q38fx_scratch(ch, m, CH);
    if (ok && m->mtp) ok = cc_reserve(&ch->hypd, (size_t)CH * W * 4, CC_DOWN);   /* q38fx_forward's want_streams */
    if (ok && ch->dm_on && c->experts > 0) ok = q38fx_dm_bufs(ch, m);
    if (ok && share)
        ok = q38fx_share_serve_kv(ch, m) || q38fx_mirror_need(ch, m, Q38FX_KV_BASE_CAP);
    if (ok && ch->mtp_on && m->mtp) ok = cc_reserve(&ch->fin, (size_t)CH * H * 4, CC_UP) && cc_reserve(&ch->ones, (size_t)CH * C * 4, CC_DEV);
    if (ok) ok = cc_reserve(&ch->ps, q38fx_snap_floats(ch, m) * 4, CC_DOWN);
    { const char *lk = getenv("COLI_LOOKUP");
      if (ok && g_q38_mux_slots <= 1 && (m->mtp || !(lk && *lk == '0'))) {
          if (ch->ar_view && !m->mtp) {
              /* Prewarm only the 24 MiB PLE ring so CUDA Graph pointer stays fixed; dn_snap_arena[1..5] carve on demand */
              if (ch->ple_ring && ch->ple_nslots < Q38_SPEC_ROWS) {
                  size_t pc = q38fx_ple_cells(c);
                  CcBuf *nb = cc_buf((size_t)Q38_SPEC_ROWS * pc * 4, CC_DEV);
                  if (nb && cc_begin() && cc_copy(nb, 0, ch->ple_ring, (size_t)ch->ple_slot[0] * pc, pc) && cc_submit(1)) {
                      cc_free(ch->ple_ring); ch->ple_ring = nb; ch->ple_nslots = Q38_SPEC_ROWS;
                      for (int r = 0; r < Q38_SPEC_ROWS; r++) ch->ple_slot[r] = r;
                      ch->snap_valid = 0;
                  } else cc_free(nb);
              }
          } else {
              (void)q38fx_spec_slots(ch, m, Q38_SPEC_SNAPS);
          }
          if (cc_s1_ready()) {
              (void)cc_reserve(&ch->s1_step_up, sizeof(CcS1Step), CC_UP);
              (void)cc_reserve(&ch->s1_step_dev, sizeof(CcS1Step), CC_DEV);
              if (c->ple_layer >= 0 && c->ple_layer < c->layers) {
                  (void)cc_reserve(&ch->gseg, (size_t)Q38_SPEC_ROWS * W * 4, CC_DEV);
                  (void)cc_reserve(&ch->nseg, (size_t)Q38_SPEC_ROWS * W * 4, CC_DEV);
              }
          }
          if (cc_pick_rows_ready()) {
              (void)cc_reserve(&ch->outdev, (size_t)Q38_SPEC_ROWS * c->vocab * 4, CC_DEV);
              (void)cc_reserve(&ch->gpick, (size_t)Q38_SPEC_ROWS * 8, CC_DOWN);
          }
      }
    }
    if (ok && q38fx_prefill_async_on() && cc_pf_prewarm_ready()) {
        size_t gmax = (size_t)(q38fx_moe_group_max() > CH ? q38fx_moe_group_max() : CH);
        size_t nx = gmax * (size_t)H, nh = gmax * (size_t)c->topk * (size_t)c->inter;
        size_t pf_need = (nx > nh ? nx : nh) * 2u + 256u;
        if (pf_need < ((size_t)64 << 20)) pf_need = (size_t)64 << 20;
        if (pf_need > ((size_t)96 << 20)) pf_need = (size_t)96 << 20;
        /* Compact groups use at most 2048 rows; the backend may grow
         * its cache on demand for a different projection. */
        if (g_q38fx_compact && pf_need > ((size_t)24 << 20)) pf_need = (size_t)24 << 20;
        if (!cc_pf_prewarm(pf_need) && pf_need > ((size_t)64 << 20)) (void)cc_pf_prewarm((size_t)64 << 20);
    }
    /* Before the first request the workspace is idle. A single device can
     * preload the cache even with a workspace slice. During prefill the
     * cache still requires its own separate loan (q38fx_forward_lm_run). */
    if (ok && CH == 2048 && ch->dm_hid &&
        (!q38fx_in_ws(ch, ch->dm_hid) || (ch->q38_auto &&
                                         !ch->mtp_on && g_q38_mux_slots <= 1 && qt_chain_devices() == 1)) &&
        q38_cuda_option("COLI_CUDA_Q38_DENSE_CACHE", ch->q38_auto) && cc_dense_cache(ch->dm_hid)) {
        (void)cc_dense_cache(NULL);
        ok = cc_finish();
    }
    const int loaded = ok && cc_preload();
    if (!ok) { fprintf(stderr, "[chain] qwen38: a chunk's buffers not reserved before the first request; its prompt grows them\n"); return; }
    fprintf(stderr, "[chain] qwen38: a %d-row chunk's buffers reserved%s before the first request (%.0f ms)\n", CH,
            loaded ? " and the backend's kernels loaded" : "", (now_s() - t0) * 1e3);
}
/* ---- a decode step's pooled experts: the CPU's or the bus's ----------------------------
 * The pool on the CPU (pool_cpu) makes a decode step's layer with a pooled expert a hybrid one:
 * the CPU computes the step's pooled slots while the card runs its own, and the card takes their
 * sums. Over the bus the card reads them itself, copied to the staging first (pool_stage). Which
 * is faster is the machine's: with Qwen3.8-Flash-Next IQ2_XS, MTP off, an i5-13500 beside an RTX
 * PRO 4000 on PCIe 4.0 x8 decoded at 57.0-57.6 tok/s with the CPU's and 53.4 over the bus, a Ryzen 7
 * 3700X beside a Radeon AI PRO R9700 at 35.7 to 36.1 with the CPU's and 40.6 to 41.0 over the bus
 * (#2757). So the decode steps (up to Q38FX_DM_ROWS rows: a verify's too) take the two by turns,
 * Q38FX_PD_BLK at a time, until both have Q38FX_PD_N of one row count, and the faster from there
 * (the bus where it is Q38FX_PD_MARGIN faster); again after Q38FX_PD_EVERY decode steps, the
 * residency having moved. A round whose row counts are too mixed for that compares, after
 * Q38FX_PD_MAX steps, each row count's means weighted by the fewer steps. Without the decode
 * table the bus's. COLI_CUDA_CHAIN_POOL_READ=1 the bus, 0 the CPU, without a measure. */
#define Q38FX_PD_BLK 4
#define Q38FX_PD_N 24
#define Q38FX_PD_MAX 512
#define Q38FX_PD_EVERY 4096
#define Q38FX_PD_MARGIN 0.02
_Static_assert(Q38FX_DM_ROWS < 16, "pd_t holds a time a row count up to 15");
/* this forward's path: pd_now, and cc_moe's staging (the pool's in a step over the bus) */
static void q38fx_pd_set(Q38FlashChain *ch, int bus) {
    ch->pd_now = bus;
    const int want = bus && ch->dec_stage;
    if (want != ch->pd_stg && cc_moe_stage(want ? ch->dec_stage : NULL, want ? ch->pd_st_slot : 0, want ? ch->pd_st_n : 0)) ch->pd_stg = want;
}
/* a forward of S rows: 0 the CPU's, 1 the bus's, -1 not a measured decode step */
static int q38fx_pd_begin(Q38FlashChain *ch, int S) {
    if (!ch->pool_of) return -1;
    if (!ch->pool_cpu) { q38fx_pd_set(ch, 1); return -1; }   /* the decode table refused (q38fx_dm_begin): the bus's */
    if (S > Q38FX_DM_ROWS) { q38fx_pd_set(ch, 0); return -1; }
    if (ch->pd_mode == 2) { q38fx_pd_set(ch, 1); return -1; }
    if (ch->pd_mode == 1) { q38fx_pd_set(ch, 0); return -1; }
    if (!q38fx_pd_probe_on() && ch->dec_stage) { q38fx_pd_set(ch, 1); return -1; }
    if (ch->pd_dec && ch->pd_k >= ch->pd_next) {   /* the next round */
        ch->pd_dec = 0; ch->pd_k0 = ch->pd_k;
        memset(ch->pd_t, 0, sizeof ch->pd_t); memset(ch->pd_n, 0, sizeof ch->pd_n);
    }
    const int bus = ch->pd_dec ? ch->pd_bus : (int)(((ch->pd_k - ch->pd_k0) / Q38FX_PD_BLK) & 1);
    q38fx_pd_set(ch, bus);
    return bus;
}
/* its end: the step's time (sec, 0 for none) on its path's books, the choice once both have enough */
static void q38fx_pd_end(Q38FlashChain *ch, int S, int pd, double sec) {
    if (pd < 0) return;
    q38fx_pd_set(ch, 0);
    ch->pd_k++;
    if (ch->pd_dec || sec <= 0) return;
    ch->pd_t[pd][S] += sec; ch->pd_n[pd][S]++;
    int r = 0;
    double cpu = 0, bus = 0, wt = 0;
    for (int s = 1; s <= Q38FX_DM_ROWS && !r; s++)
        if (ch->pd_n[0][s] >= Q38FX_PD_N && ch->pd_n[1][s] >= Q38FX_PD_N) { r = s; cpu = ch->pd_t[0][s] / ch->pd_n[0][s]; bus = ch->pd_t[1][s] / ch->pd_n[1][s]; }
    if (!r) {
        if (ch->pd_k - ch->pd_k0 < Q38FX_PD_MAX) return;
        for (int s = 1; s <= Q38FX_DM_ROWS; s++) {
            const int w = ch->pd_n[0][s] < ch->pd_n[1][s] ? ch->pd_n[0][s] : ch->pd_n[1][s];
            if (w > 0) { cpu += w * ch->pd_t[0][s] / ch->pd_n[0][s]; bus += w * ch->pd_t[1][s] / ch->pd_n[1][s]; wt += w; }
        }
        if (wt > 0) { cpu /= wt; bus /= wt; }
    }
    const int was = ch->pd_rounds ? ch->pd_bus : -1;
    ch->pd_bus = cpu > 0 && bus > 0 && bus < cpu * (1.0 - Q38FX_PD_MARGIN);
    ch->pd_dec = 1; ch->pd_next = ch->pd_k + Q38FX_PD_EVERY; ch->pd_rounds++;
    ch->pd_ms[0] = cpu * 1e3; ch->pd_ms[1] = bus * 1e3; ch->pd_rows = r;
    if (ch->pd_bus != was)
        fprintf(stderr, "[chain] qwen38: a decode step's pooled experts %s: %.2f ms a step%s%.0d with the CPU's, %.2f over the bus\n",
                ch->pd_bus ? "read by the device over the bus" : "on the CPU", cpu * 1e3, r ? " of " : "", r, bus * 1e3);
}
/* Every layer for S rows. hyper_h: the rows' streams in, the final ones out when
 * want_streams; mixed_h (or NULL): every row's final mixed row, for the prefill
 * read-out; logit: the last nlogits rows' logits (a greedy caller's picks instead, in
 * m->greedy_out, q38fx_greedy_ok). 0 = not taken (nothing changed, or the device was lost
 * and the state rebuilt: the CPU runs the step), 1 = done. */
/* ---- several conversations at once (KV_SLOTS > 1) ------------------------------
 * A place a conversation on the card: its attention layers' K/V (float16 with the chain's mirrors), index keys
 * and pooled keys at the whole context, its DeltaNet layers' state and conv ring, its PLE ring, as the chain's
 * own arrays hold one conversation's. The conversation the Model holds (q38_mux_bind) has its place's arrays in
 * the chain's (q38fx_conv_load), so its prompt runs as a lone conversation's. A decode step runs a row of each
 * conversation in one forward (q38fx_mux_step): the matrices, the router and the experts once for all of them,
 * each row's attention, DeltaNet and PLE on its own place. A conversation finds a place when it opens (the whole
 * context at once, never grown) or waits for one (qwen38.c's serve_mux, as qwen36's); a place a running
 * conversation holds is never handed to another (g_q38_mux_busy). With one conversation nothing here runs. */
static int g_q38fx_places = -1;   /* the planned places (q38fx_places_reserve), -1 unplanned */
static size_t q38fx_conv_bytes(const Q38FlashChain *ch, Model *m) {
    Cfg *c = &m->c;
    const size_t kvo = (size_t)c->kv_heads * c->head_dim, cap = (size_t)m->kv_cap;
    const size_t nb = cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    size_t b = 0;
    for (int i = 0; i < c->layers; i++)
        b += c->is_attn[i] ? 2 * kvo * cap * (ch->kvh ? 2 : 4) + ((size_t)c->idx_dim * cap + (size_t)c->idx_dim * nb) * 4
                           : (nr + nc) * 4;
    if (ch->ple_ring) b += (size_t)ch->ple_nslots * q38fx_ple_cells(c) * 4;
    return b;
}
static void q38fx_conv_free(Model *m, Q38fxConv *v) {
    const int L = m->c.layers;
    for (int i = 0; i <= L; i++) {
        if (i < L && v->rec) cc_free(v->rec[i]);
        if (i < L && v->ring) cc_free(v->ring[i]);
        if (v->kc) cc_free(v->kc[i]);
        if (v->vc) cc_free(v->vc[i]);
        if (v->ik) cc_free(v->ik[i]);
        if (v->pk) cc_free(v->pk[i]);
    }
    cc_free(v->ple_ring);
    free(v->rec); free(v->ring); free(v->kc); free(v->vc); free(v->ik); free(v->pk);
    free(v->kv_valid); free(v->pk_valid); free(v->kv_host_synced);
    memset(v, 0, sizeof *v); v->slot = -1;
}
static void q38fx_conv_save(Q38FlashChain *ch) {
    if (!ch->conv || ch->conv_cur < 0) return;
    Q38fxConv *v = &ch->conv[ch->conv_cur];
    v->rec = ch->rec; v->ring = ch->ring; v->kc = ch->kc; v->vc = ch->vc; v->ik = ch->ik; v->pk = ch->pk;
    v->ple_ring = ch->ple_ring; v->kv_valid = ch->kv_valid; v->pk_valid = ch->pk_valid; v->kv_host_synced = ch->kv_host_synced;
    v->cap = ch->cap;
    v->dn_where = ch->dn_where; v->host_zero = ch->host_zero;
}
static void q38fx_conv_load(Q38FlashChain *ch, int k) {
    q38fx_graph_invalidate(ch);
    Q38fxConv *v = &ch->conv[k];
    ch->rec = v->rec; ch->ring = v->ring; ch->kc = v->kc; ch->vc = v->vc; ch->ik = v->ik; ch->pk = v->pk;
    ch->ple_ring = v->ple_ring; ch->kv_valid = v->kv_valid; ch->pk_valid = v->pk_valid; ch->kv_host_synced = v->kv_host_synced;
    ch->cap = v->cap;
    ch->dn_where = v->dn_where; ch->host_zero = v->host_zero; ch->snap_valid = 0;
    ch->conv_cur = k;
}
/* the chain takes places: one device, every layer, no MTP head (nothing drafts with several conversations) */
static int q38fx_pool_ok(const Q38FlashChain *ch) {
    return ch && ch->ok && !ch->failed && g_q38_mux_slots > 1 && !ch->mtp_on;
}
/* One more place, when the card has the room for it (and 512 MiB besides): the whole context at once */
static int q38fx_conv_new(Q38FlashChain *ch, Model *m) {
    Cfg *c = &m->c; const int L = c->layers;
    if (ch->conv_full || ch->nconv >= g_q38_mux_slots) return -1;
    if (g_q38fx_places > 0 && ch->nconv >= g_q38fx_places) { ch->conv_full = 1; return -1; }   /* the plan's count */
    const size_t need = q38fx_conv_bytes(ch, m);
    size_t fr = 0, tot = 0;
    coli_cuda_mem_info(ch->dev, &fr, &tot);
    Q38fxConv v = {.slot = -1, .dn_where = Q38FX_HOST};
    int ok = need + ((size_t)512 << 20) <= fr;
    if (ok) {
        v.rec = calloc((size_t)L + 1, sizeof *v.rec); v.ring = calloc((size_t)L + 1, sizeof *v.ring);   /* the chain's own: L + 1 */
        v.kc = calloc((size_t)L + 1, sizeof *v.kc); v.vc = calloc((size_t)L + 1, sizeof *v.vc);
        v.ik = calloc((size_t)L + 1, sizeof *v.ik); v.pk = calloc((size_t)L + 1, sizeof *v.pk);
        v.kv_valid = calloc((size_t)L + 1, sizeof(int)); v.pk_valid = calloc((size_t)L + 1, sizeof(int));
        v.kv_host_synced = calloc((size_t)L + 1, sizeof(int));
        ok = v.rec && v.ring && v.kc && v.vc && v.ik && v.pk && v.kv_valid && v.pk_valid && v.kv_host_synced;
    }
    const size_t kvo = (size_t)c->kv_heads * c->head_dim, cap = (size_t)m->kv_cap;
    const size_t nb = cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    for (int i = 0; i < L && ok; i++) {
        if (c->is_attn[i])
            ok = (v.kc[i] = cc_buf(kvo * cap * (ch->kvh ? 2 : 4), CC_DEV)) && (v.vc[i] = cc_buf(kvo * cap * (ch->kvh ? 2 : 4), CC_DEV)) &&
                 (v.ik[i] = cc_buf((size_t)c->idx_dim * cap * 4, CC_DEV)) && (v.pk[i] = cc_buf((size_t)c->idx_dim * nb * 4, CC_DEV));
        else ok = (v.rec[i] = cc_buf(nr * 4, CC_DEV)) && (v.ring[i] = cc_buf(nc * 4, CC_DEV));
    }
    if (ok && ch->ple_ring) ok = (v.ple_ring = cc_buf((size_t)ch->ple_nslots * q38fx_ple_cells(c) * 4, CC_DEV)) != NULL;
    if (ok) { v.cap = m->kv_cap; ch->conv[ch->nconv] = v; return ch->nconv++; }
    q38fx_conv_free(m, &v);
    ch->conv_full = 1;
    fprintf(stderr, "[chain] qwen38: the state of %d conversation%s stays on the card (one more takes %.2f GiB, %.2f GiB are "
                    "free); the others wait for a place\n", ch->nconv, ch->nconv == 1 ? "" : "s", need / 1073741824.0, fr / 1073741824.0);
    return -1;
}
/* a place's DeltaNet state and PLE ring into its conversation's host arrays (the Model's while it holds it) */
static int q38fx_conv_down(Q38FlashChain *ch, Model *m, Q38fxConv *v) {
    if (v->slot < 0) return 1;
    Cfg *c = &m->c;
    const int held = v->slot == g_q38_mux_cur;
    if (v->kv_host_synced && v->kc) {
        Q38Kv **tK = held ? m->K : g_q38_mux_seq[v->slot].K, **tV = held ? m->V : g_q38_mux_seq[v->slot].V;
        float **tIK = held ? m->IK : g_q38_mux_seq[v->slot].IK;
        const int D = c->head_dim, KVH = c->kv_heads, ID = c->idx_dim;
        for (int i = 0; i < c->layers; i++) {
            if (!c->is_attn[i] || !v->kc[i] || !tK || !tK[i]) continue;
            int t0 = v->kv_host_synced[i], t1 = v->kv_valid[i];
            if (t1 <= t0) continue;
            int n = t1 - t0, okk = 1;
            for (int h = 0; h < KVH && okk; h++) {
                size_t dst = ((size_t)h * m->kv_cap + t0) * D, src = ((size_t)h * v->cap + t0) * D;
                okk = q38fx_kv_down_mirror(ch, v->kc[i], src, tK[i], dst, (size_t)n * D, q38_host_kv16()) &&
                      q38fx_kv_down_mirror(ch, v->vc[i], src, tV[i], dst, (size_t)n * D, q38_host_kv16());
            }
            okk = okk && cc_read(v->ik[i], (size_t)t0 * ID, tIK[i] + (size_t)t0 * ID, (size_t)n * ID * sizeof(float));
            if (!okk) return 0;
            v->kv_host_synced[i] = t1;
        }
    }
    if (v->dn_where != Q38FX_DEV) return 1;
    float **rec = held ? m->DN_rec : g_q38_mux_seq[v->slot].DN_rec, **cv = held ? m->DN_conv : g_q38_mux_seq[v->slot].DN_conv;
    float *ple = held ? m->PLE_conv_state : g_q38_mux_seq[v->slot].PLE_conv_state;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    int ok = rec && cv;
    for (int i = 0; i < c->layers && ok; i++) {
        if (c->is_attn[i]) continue;
        ok = cc_read(v->rec[i], 0, rec[i], nr * 4) && cc_read(v->ring[i], 0, cv[i], nc * 4);
    }
    if (ok && v->ple_ring && ple) ok = cc_read(v->ple_ring, (size_t)ch->ple_slot[0] * q38fx_ple_cells(c), ple, q38fx_ple_cells(c) * 4);
    if (ok) v->dn_where = Q38FX_BOTH;
    return ok;
}
/* slot's place: its own, a free one, one more, or the least recently used one whose conversation is not running
 * (evict: its state to its host arrays first; its K/V rows are the host's already); -1 none */
static int q38fx_conv_get(Q38FlashChain *ch, Model *m, int slot, int evict) {
    for (int k = 0; k < ch->nconv; k++) if (ch->conv[k].slot == slot) return k;
    int k = -1;
    for (int j = 0; j < ch->nconv && k < 0; j++) if (ch->conv[j].slot < 0) k = j;
    if (k < 0) k = q38fx_conv_new(ch, m);
    if (k < 0 && evict) {
        for (int j = 0; j < ch->nconv; j++) {
            const int s = ch->conv[j].slot;
            if (g_q38_mux_busy && s >= 0 && s < g_q38_mux_slots && g_q38_mux_busy[s]) continue;   /* a running conversation's */
            if (ch->conv[j].used != ch->conv_clock && (k < 0 || ch->conv[j].used < ch->conv[k].used)) k = j;
        }
        if (k < 0) return -1;
        if (k == ch->conv_cur) q38fx_conv_save(ch);
        if (!q38fx_conv_down(ch, m, &ch->conv[k])) return -1;
        ch->conv_handed++;
    }
    if (k < 0) return -1;
    Q38fxConv *v = &ch->conv[k];   /* the conversation's state is the host's: it goes up at its next step */
    v->slot = slot; v->dn_where = Q38FX_HOST; v->host_zero = 0;
    for (int i = 0; i <= m->c.layers; i++) {
        v->kv_valid[i] = 0; v->pk_valid[i] = 0;
        if (v->kv_host_synced) v->kv_host_synced[i] = 0;
    }
    return k;
}
/* KV_SLOTS > 1 with COLI_KV_PLAN: the places past the chain's own, their room kept out of the experts' budget when
 * the tier sets it (qt_reserve_fn, from the room the trunk leaves: half of it where experts share it, all but 1 GiB
 * without them), as qwen36's; past them a conversation waits for a place. g_q38fx_places: the planned count. */
static Model *g_q38fx_plan_model;
static size_t q38fx_place_bytes_est(Model *m) {   /* q38fx_conv_bytes before the chain exists: its element's guess */
    Cfg *c = &m->c;
    const int ctx = m->kv_cap > 0 ? m->kv_cap : m->max_t > 0 ? m->max_t : qwen38_max_ctx();
    const size_t kvo = (size_t)c->kv_heads * c->head_dim, cap = (size_t)(ctx > 0 ? ctx : 1);
    const size_t nb = cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    size_t b = 0;
    for (int i = 0; i < c->layers; i++)
        b += c->is_attn[i] ? 2 * kvo * cap * (q38fx_kvh() ? 2 : 4) + ((size_t)c->idx_dim * cap + (size_t)c->idx_dim * nb) * 4
                           : (nr + nc) * 4;
    if (c->ple_layer >= 0) b += 2 * q38fx_ple_cells(c) * 4;
    return b;
}
static size_t q38fx_places_reserve(size_t room, int experts) {
    Model *m = g_q38fx_plan_model;
    if (!m || g_q38_mux_slots < 2 || !coli_kv_plan()) return 0;
    const size_t per = q38fx_place_bytes_est(m), margin = (size_t)512 << 20, gib = (size_t)1 << 30;
    const size_t avail = experts ? room / 2 : (room > gib ? room - gib : 0);
    int p = 1;
    while (p < g_q38_mux_slots && (size_t)p * per + margin <= avail) p++;
    g_q38fx_places = p;
    fprintf(stderr, "[qwen38] KV plan: %d of KV_SLOTS=%d conversations keep their whole context on the card, %.2f GiB each%s\n",
            p, g_q38_mux_slots, per / 1073741824.0, p < g_q38_mux_slots ? "; the others wait for a place (a shorter --ctx holds more)" : "");
    return p > 1 ? (size_t)(p - 1) * per + margin : 0;
}
static void q38fx_places_plan_at_tier(Model *m) {
    if (g_q38_mux_slots < 2 || !coli_kv_plan()) return;
    g_q38fx_plan_model = m;
    qt_reserve_fn(q38fx_places_reserve);
}
/* can slot's conversation start now with its state on the card? (qwen38.c's serve_mux waits otherwise) */
static int q38fx_mux_room(Model *m, int slot) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!g_cuda_chain || !ch || !ch->conv || !q38fx_pool_ok(ch)) return 1;
    for (int k = 0; k < ch->nconv; k++) {
        const int s = ch->conv[k].slot;
        if (s == slot || s < 0 || s >= g_q38_mux_slots || !g_q38_mux_busy || !g_q38_mux_busy[s]) return 1;
    }
    return q38fx_conv_new(ch, m) >= 0;
}
/* serve_mux's start: the chain's own arrays (the mirrors at the whole context) become the held conversation's place */
static void q38fx_mux_init(Model *m) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!g_cuda_chain || !q38fx_pool_ok(ch) || ch->conv || !q38fx_mirror(ch, m)) return;
    if (!(ch->conv = calloc((size_t)g_q38_mux_slots, sizeof *ch->conv))) return;
    for (int k = 0; k < g_q38_mux_slots; k++) ch->conv[k].slot = -1;
    ch->nconv = 1; ch->conv_cur = 0;
    q38fx_conv_save(ch);
    ch->conv[0].slot = g_q38_mux_cur;
    ch->conv[0].used = ++ch->conv_clock;
    fprintf(stderr, "[chain] qwen38: KV_SLOTS=%d: each conversation's state on the card while there is room (%.2f GiB a "
                    "conversation at %d positions), its decode rows with the others' in one step\n",
            g_q38_mux_slots, q38fx_conv_bytes(ch, m) / 1073741824.0, m->kv_cap);
}
/* The device lost with places' state on it: each such conversation's state rebuilt on the CPU from its record */
static void q38fx_mux_lost(Model *m) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!ch || !ch->conv) return;
    q38fx_conv_save(ch);
    for (int k = 0; k < ch->nconv; k++) {
        Q38fxConv *v = &ch->conv[k];
        if (v->slot < 0 || v->dn_where != Q38FX_DEV) continue;
        const int held = v->slot == g_q38_mux_cur;
        if (!held) q38_seq_swap(m, &g_q38_mux_seq[v->slot]);
        q38fx_recover(m, m->kv_len);
        if (!held) q38_seq_swap(m, &g_q38_mux_seq[v->slot]);
        v->dn_where = Q38FX_HOST;
    }
}
/* The Model now holds slot's conversation (q38_mux_bind): its place's arrays become the chain's; -1 (every
 * conversation parked): the chain's arrays back into their place */
static void q38fx_mux_enter(Model *m, int slot) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!g_cuda_chain || !ch || !ch->conv || !q38fx_pool_ok(ch)) return;
    q38fx_conv_save(ch);
    if (slot < 0) return;
    ch->conv_clock++;
    int k = q38fx_conv_get(ch, m, slot, 1);
    if (k >= 0) { q38fx_conv_load(ch, k); ch->conv[k].used = ch->conv_clock; return; }
    /* no place (every one a running conversation's: serve_mux waits for one before it binds, so a prompt's
     * stop or the CPU's step got here): the chain's arrays stay where they are, the conversation's state the
     * host's, which the next forward uploads */
    ch->dn_where = Q38FX_HOST; ch->host_zero = 0; ch->snap_valid = 0;
    for (int i = 0; i <= m->c.layers; i++) {
        ch->kv_valid[i] = 0; ch->pk_valid[i] = 0;
        if (ch->kv_host_synced) ch->kv_host_synced[i] = 0;
    }
    if (ch->conv_cur >= 0) ch->conv[ch->conv_cur].slot = -1;   /* that place's conversation goes through the host */
}
/* A step on the CPU's path (q38_forward_rows) for these rows: their places' state to the host before, and after
 * it (after) the host's is the newer one */
static void q38fx_mux_host(Model *m, const Q38Row *rows, int S, int after) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!g_cuda_chain || !ch || !ch->conv || ch->failed) return;   /* lost: q38fx_mux_lost rebuilt every state already */
    q38fx_conv_save(ch);
    for (int s = 0; s < S; s++) {
        const int slot = (int)(rows[s].seq - g_q38_mux_seq);
        for (int k = 0; k < ch->nconv; k++) {
            Q38fxConv *v = &ch->conv[k];
            if (v->slot != slot) continue;
            if (!after) { if (!q38fx_conv_down(ch, m, v)) { q38fx_mux_lost(m); return; } }
            else {
                v->dn_where = Q38FX_HOST; v->host_zero = 0;
                for (int i = 0; i < m->c.layers; i++) if (m->c.is_attn[i] && v->kv_valid[i] > rows[s].pos) v->kv_valid[i] = rows[s].pos;
            }
        }
    }
    ch->mux_host_steps += after != 0;
    if (ch->conv_cur >= 0) q38fx_conv_load(ch, ch->conv_cur);
}
/* A multiplexed step's places, before its frame: a DeltaNet state and PLE ring the host holds go up, and every K/V
 * and index-key row a place lacks below its row's position (the rows a prompt or the CPU's path wrote) */
static int q38fx_mux_push(Q38FlashChain *ch, Model *m, int c0, int n) {
    Cfg *c = &m->c; int D = c->head_dim, KVH = c->kv_heads, ID = c->idx_dim, R = c->idx_ratio, ok = 1;
    const size_t nr = (size_t)c->dn_vheads * c->dn_kdim * c->dn_vdim, nc = (size_t)c->dn_conv_dim * (c->dn_convk - 1);
    for (int s = 0; s < n && ok; s++) {
        Q38fxConv *v = ch->mx_conv[c0 + s];
        const Q38Seq *q = ch->mx_rows[c0 + s].seq;
        const int pos = ch->mx_rows[c0 + s].pos;
        if (v->dn_where == Q38FX_HOST) {
            for (int i = 0; i < c->layers && ok; i++) {
                if (c->is_attn[i]) continue;
                if (v->host_zero) ok = cc_zero(v->rec[i], 0, nr) && cc_zero(v->ring[i], 0, nc);
                else ok = cc_write(v->rec[i], 0, q->DN_rec[i], nr * 4) && cc_write(v->ring[i], 0, q->DN_conv[i], nc * 4);
            }
            if (ok && v->ple_ring && q->PLE_conv_state) {
                const size_t pc = q38fx_ple_cells(c), off = (size_t)ch->ple_slot[0] * pc;
                ok = v->host_zero ? cc_zero(v->ple_ring, off, pc) : cc_write(v->ple_ring, off, q->PLE_conv_state, pc * 4);
            }
            v->dn_where = Q38FX_BOTH;
        }
        for (int i = 0; i < c->layers && ok; i++) {
            if (!c->is_attn[i]) continue;
            if (v->pk_valid[i] > pos / R) v->pk_valid[i] = pos / R;   /* blocks this step rewrites */
            if (v->kv_valid[i] >= pos) continue;
            const int t0 = v->kv_valid[i], k = pos - t0;
            for (int h = 0; h < KVH && ok; h++) {
                const size_t src = ((size_t)h * m->kv_cap + t0) * D, dst = ((size_t)h * v->cap + t0) * D;
                ok = q38fx_kv_up(ch, v->kc[i], dst, q->K[i], src, (size_t)k * D, q38_host_kv16()) &&
                     q38fx_kv_up(ch, v->vc[i], dst, q->V[i], src, (size_t)k * D, q38_host_kv16());
            }
            ok = ok && cc_write(v->ik[i], (size_t)t0 * ID, q->IK[i] + (size_t)t0 * ID, (size_t)k * ID * 4);
            v->kv_valid[i] = pos;
            if (v->kv_host_synced && v->kv_host_synced[i] < pos) v->kv_host_synced[i] = pos;
            if (v->pk_valid[i] > t0 / R) v->pk_valid[i] = t0 / R;
        }
    }
    return ok;
}
/* A multiplexed step's attention: the projections over every row, then each row's caches, pooled keys, selection
 * and attention on its own conversation's place at its own position (one row each, q38fx_attention's arithmetic) */
static int q38fx_attention_mx(Q38FlashChain *ch, Model *m, Layer *l, int i, int n, int c0) {
    Cfg *c = &m->c;
    int QH = c->q_heads, KVH = c->kv_heads, D = c->head_dim, kvo = KVH * D, qo = QH * 2 * D, half = c->rotary_dim / 2;
    int IQ = c->idx_qheads, ID = c->idx_dim, R = c->idx_ratio, ipw = (IQ + 1) * ID;
    int ok = cc_matmul(q38fx_t(ch, &l->q), ch->mixed, 0, ch->q, 0, n);
    if (ok) {
        const int kvp = (n <= Q38FX_DM_ROWS && q38fx_multi_proj_on() && cc_s1_ready())
                        ? cc_matmul_pair(q38fx_t(ch, &l->k), q38fx_t(ch, &l->v), ch->mixed, 0, ch->k, 0, ch->v, 0, n) : -1;
        if (kvp == 0) ok = 0;
        else if (kvp < 0) ok = cc_matmul(q38fx_t(ch, &l->k), ch->mixed, 0, ch->k, 0, n) &&
                               cc_matmul(q38fx_t(ch, &l->v), ch->mixed, 0, ch->v, 0, n);
    }
    ok = ok && cc_matmul(q38fx_t(ch, &l->idx_qk), ch->mixed, 0, ch->ip, 0, n);
    CcNorm kn = {n * KVH, D, KVH, 0, kvo, D, 0, kvo, D, (int)ch->o_kn[i], 0, CC_NORM_ADD1, c->eps, 1.f};
    CcNorm qn = {n * QH, D, QH, 0, qo, 2 * D, 0, qo, 2 * D, (int)ch->o_qn[i], 0, CC_NORM_ADD1, c->eps, 1.f};
    CcNorm in = {n * IQ, ID, IQ, 0, ipw, ID, 0, ipw, ID, (int)ch->o_iqn[i], 0, CC_NORM_ADD1, c->eps, 1.f};
    ok = ok && cc_norm(ch->k, ch->prm, ch->k, &kn) && cc_norm(ch->q, ch->prm, ch->q, &qn) && cc_norm(ch->ip, ch->prm, ch->ip, &in);
    if (ok && half) {
        CcRope rk = {n * KVH, KVH, 0, kvo, D, half, 0, 2 * half}, rq = {n * QH, QH, 0, qo, 2 * D, half, 0, 2 * half};
        CcRope ri = {n * IQ, IQ, 0, ipw, ID, half, 0, 2 * half};
        ok = cc_rope(ch->k, ch->cs, &rk) && cc_rope(ch->q, ch->cs, &rq) && cc_rope(ch->ip, ch->cs, &ri);
    }
    if (ok && q38_kv16()) {
        CcEw r = {CC_EW_F16, n * kvo, kvo, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
        ok = cc_ew(ch->k, ch->k, NULL, NULL, NULL, &r) && cc_ew(ch->v, ch->v, NULL, NULL, NULL, &r);
    }
    if (!ok) return 0;
    const size_t ko = (size_t)ch->attn_ord[i] * q38fx_kv_stride(ch, c);
    ok = cc_copy(ch->kvd, ko, ch->k, 0, (size_t)n * kvo) && cc_copy(ch->kvd, ko + (size_t)ch->rows * kvo, ch->v, 0, (size_t)n * kvo);
    CcRegion *rg = malloc(sizeof *rg * (size_t)(KVH > 1 ? KVH : 1)), ri[1];
    if (!rg) return 0;
    for (int s = 0; s < n && ok; s++) {   /* the index keys back, compact (q38fx_kv_down_mx reads them) */
        ri[0] = (CcRegion){ko + 2 * (size_t)ch->rows * kvo + (size_t)s * ID, (size_t)s * ipw + (size_t)IQ * ID, (size_t)ID};
        ok = cc_copy_regions(ch->kvd, ch->ip, ri, 1);
    }
    const int nbmax = (int)(cc_bytes(ch->qsc) / 4 / (2 * q38fx_score_count(ch)));
    for (int s = 0; s < n && ok; s++) {
        Q38fxConv *v = ch->mx_conv[c0 + s];
        const int pos = ch->mx_rows[c0 + s].pos;
        for (int h = 0; h < KVH; h++)
            rg[h] = (CcRegion){((size_t)h * v->cap + pos) * D, (size_t)s * kvo + (size_t)h * D, (size_t)D};
        ri[0] = (CcRegion){(size_t)pos * ID, (size_t)s * ipw + (size_t)IQ * ID, (size_t)ID};
        ok = (ch->kvh ? cc_copy_regions_h(v->kc[i], ch->k, rg, KVH) && cc_copy_regions_h(v->vc[i], ch->v, rg, KVH)
                      : cc_copy_regions(v->kc[i], ch->k, rg, KVH) && cc_copy_regions(v->vc[i], ch->v, rg, KVH)) &&
             cc_copy_regions(v->ik[i], ch->ip, ri, 1);
        const int nb = (pos + 1) / R, b0 = v->pk_valid[i];   /* the pooled keys of the blocks this row completes */
        /* each row its own angles' buffer (q38fx_mux_step reserved them before the frame): the frame runs after
         * every row's are written, and two conversations' blocks differ (the layers of one row write the same ones) */
        if (ok && nb > b0) {
            CcBuf *pcs = ch->mx_pcs[s];
            float *pc = (float *)cc_ptr(pcs);
            if (half) for (int b = b0; b < nb; b++) for (int j = 0; j < half; j++) {
                float ang = (float)(b * R) / powf(c->theta, (float)(2 * j) / c->rotary_dim);
                pc[((b - b0) * half + j) * 2] = cosf(ang); pc[((b - b0) * half + j) * 2 + 1] = sinf(ang);
            }
            CcQsa pp = {0, ID, R, b0, half, 0, 0, 0, 0, 0, 0, 0, 0, c->eps, 0, (int)ch->o_ikn[i], 0, nb - b0, 0, 0};
            ok = cc_qsa(v->ik[i], ch->prm, v->pk[i], pcs, NULL, NULL, &pp);
            v->pk_valid[i] = nb;
        }
        CcQsa ps = {1, ID, R, 0, 0, 1, pos, c->idx_budget, IQ, s * ipw, ipw, nbmax, q38fx_selrow(c), c->eps, 0, 0, 0, 0, 0, 0};
        CcAttn at = {1, QH, KVH, D, pos, v->cap, s * qo, qo, 2 * D, s * qo + D, qo, 2 * D, 1, s * QH * D, QH * D, 0, q38fx_selrow(c),
                     1.f / sqrtf((float)D), 0, 0};
        ok = ok && cc_qsa(ch->ip, NULL, v->pk[i], NULL, ch->qsc, ch->sel, &ps) &&
             (ch->kvh ? cc_attn_h(ch->q, v->kc[i], v->vc[i], ch->ctx, ch->q, ch->sel, &at)
                      : cc_attn(ch->q, v->kc[i], v->vc[i], ch->ctx, ch->q, ch->sel, &at));
    }
    free(rg);
    return ok && cc_matmul(q38fx_t(ch, &l->o), ch->ctx, 0, ch->blk, 0, n);
}
/* A multiplexed step's DeltaNet layer: each row's conv and recurrence on its own place's state */
static int q38fx_deltanet_mx(Q38FlashChain *ch, Model *m, Layer *l, int i, int n, int c0) {
    Cfg *c = &m->c;
    int VH = c->dn_vheads, CD = c->dn_conv_dim, V = VH * c->dn_vdim;
    int ok = cc_matmul(q38fx_t(ch, &l->dn_qkv), ch->mixed, 0, ch->qkv, 0, n) && cc_matmul(q38fx_t(ch, &l->dn_z), ch->mixed, 0, ch->z, 0, n);
    if (ok) {
        const int pr = (n <= Q38_SPEC_ROWS && q38fx_dfuse_dn_on() && cc_s1_ready())
                       ? cc_matmul_pair(q38fx_t(ch, &l->dn_b), q38fx_t(ch, &l->dn_a), ch->mixed, 0,
                                        ch->ab, 0, ch->ab, (size_t)ch->rows * VH, n) : -1;
        if (pr == 0) ok = 0;
        else if (pr < 0) ok = cc_matmul(q38fx_t(ch, &l->dn_b), ch->mixed, 0, ch->ab, 0, n) &&
                              cc_matmul(q38fx_t(ch, &l->dn_a), ch->mixed, 0, ch->ab, (size_t)ch->rows * VH, n);
    }
    for (int s = 0; s < n && ok; s++) {
        Q38fxConv *v = ch->mx_conv[c0 + s];
        CcDnConv cp = {1, CD, c->dn_convk, s * CD, CD, s * CD, CD, -1, 1, (int)ch->o_conv[i], 0, 0, 0};
        CcDnRec rp = {1, VH, c->dn_kheads, c->dn_vdim, c->dn_kheads * c->dn_kdim, s * CD, CD, s * VH, VH,
                      ch->rows * VH + s * VH, VH, s * V, V, s * V, V, -1,
                      1 | (g_q38_a_direct ? 2 : 0) | (g_q38_dn_tiled ? 4 : 0), c->eps,
                      1.f / sqrtf((float)c->dn_kdim), 0, 0, (int)ch->o_dn[i], 0};
        ok = cc_dnconv(ch->qkv, ch->prm, v->ring[i], ch->cv, NULL, &cp) &&
             cc_dnrec(c->dn_kdim, ch->cv, ch->ab, ch->z, v->rec[i], ch->prm, ch->dny, NULL, &rp);
    }
    return ok && cc_matmul(q38fx_t(ch, &l->dn_out), ch->dny, 0, ch->blk, 0, n);
}
/* A multiplexed step's PLE layer: the gate over every row, each row's conv on its own place's ring */
static int q38fx_ple_mx(Q38FlashChain *ch, Model *m, int n, int c0) {
    Cfg *c = &m->c; Layer *l = &m->L[c->ple_layer];
    int W = c->hc_width, H = c->hidden, E = c->ngram_heads * c->ngram_head_dim;
    const size_t pc = q38fx_ple_cells(c);
    int ok = cc_write(ch->emb, 0, ch->host_emb, (size_t)n * E * 4) && cc_copy(ch->embd, 0, ch->emb, 0, (size_t)n * E) &&
             cc_matmul(q38fx_tb(ch, &l->ple_key), ch->embd, 0, ch->keys, 0, n) &&
             cc_matmul(q38fx_tb(ch, &l->ple_value), ch->embd, 0, ch->val, 0, n);
    CcPle g = {0, n, c->hc_count, H, c->ple_convk, c->ngram_size, 0, q38fx_ho(ch, W), 0, -1, 0, c->eps, (int)ch->o_ple, 0, 0};
    ok = ok && cc_ple(ch->keys, q38fx_hb(ch), ch->val, ch->prm, ch->gated, ch->normv, NULL, NULL, &g);
    ok = ok && cc_reserve(&ch->gseg, (size_t)W * 4, CC_DEV) && cc_reserve(&ch->nseg, (size_t)W * 4, CC_DEV);
    for (int s = 0; s < n && ok; s++) {
        Q38fxConv *v = ch->mx_conv[c0 + s];
        CcBuf *gb = ch->gated, *nb = ch->normv;
        if (s) {
            ok = cc_copy(ch->gseg, 0, ch->gated, (size_t)s * W, (size_t)W) && cc_copy(ch->nseg, 0, ch->normv, (size_t)s * W, (size_t)W);
            gb = ch->gseg; nb = ch->nseg;
        }
        CcPle cv = {1, 1, c->hc_count, H, c->ple_convk, c->ngram_size, 0, q38fx_ho(ch, W) + s * W, 0, -1,
                    0, c->eps, 0, (int)ch->o_pconv, (int)((size_t)ch->ple_slot[0] * pc)};
        ok = ok && cc_ple(NULL, q38fx_hb(ch), NULL, NULL, gb, nb, ch->prm, v->ple_ring, &cv);
    }
    return ok;
}
/* A multiplexed step's K, V and index-key rows into each row's conversation's host arrays, at its position */
static void q38fx_kv_down_mx(Q38FlashChain *ch, Model *m, int i, int n, int c0) {
    Cfg *c = &m->c; int kvo = c->kv_heads * c->head_dim, ID = c->idx_dim;
    if (!q38fx_attn_at(c, i)) return;
    const float *kv = (const float *)cc_ptr(ch->kvd) + (size_t)ch->attn_ord[i] * q38fx_kv_stride(ch, c);
    for (int s = 0; s < n; s++) {
        Q38Seq *q = ch->mx_rows[c0 + s].seq;
        const int pos = ch->mx_rows[c0 + s].pos;
        for (int h = 0; h < c->kv_heads; h++) {
            size_t dst = ((size_t)h * m->kv_cap + pos) * c->head_dim, src = (size_t)s * kvo + (size_t)h * c->head_dim;
            if (q38_kv16()) {
                kv16_pack((uint16_t *)(float *)q->K[i] + dst, kv + src, c->head_dim);
                kv16_pack((uint16_t *)(float *)q->V[i] + dst, kv + (size_t)ch->rows * kvo + src, c->head_dim);
            } else {
                memcpy((float *)q->K[i] + dst, kv + src, c->head_dim * sizeof(float));
                memcpy((float *)q->V[i] + dst, kv + (size_t)ch->rows * kvo + src, c->head_dim * sizeof(float));
            }
        }
        memcpy(q->IK[i] + (size_t)pos * ID, kv + 2 * (size_t)ch->rows * kvo + (size_t)s * ID, ID * sizeof(float));
        if (ch->mx_conv && ch->mx_conv[c0 + s] && ch->mx_conv[c0 + s]->kv_host_synced &&
            ch->mx_conv[c0 + s]->kv_host_synced[i] == pos)
            ch->mx_conv[c0 + s]->kv_host_synced[i] = pos + 1;
    }
}
static int q38fx_forward(Model *m, const int *ids, int S, int pos_base, int nlogits, float *hyper_h,
                         int want_streams, float *mixed_h, float *logit);
/* One decode step of several conversations on the CUDA chain: row s the token ids[s] at rows[s].pos of
 * rows[s].seq, every conversation parked (q38_mux_bind(m, -1)). S rows of logits into logit; 0: not taken (the
 * CPU's path then, after q38fx_mux_host). */
static int q38fx_mux_step(Model *m, const Q38Row *rows, const int *ids, int S, float *logit) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!g_cuda_chain || !ch || !ch->conv || !q38fx_pool_ok(ch) || S < 1 || S > q38fx_rows_env() || S > 16) return 0;
    {   /* each row's pooled keys' angles, reserved here: a buffer grown inside the frame waits for the stream, which a
         * hybrid layer holds until the host serves it */
        Cfg *c = &m->c; const int R = c->idx_ratio > 0 ? c->idx_ratio : 1;
        const size_t pcb = (size_t)(m->kv_cap / R + 1) * (c->rotary_dim > 0 ? c->rotary_dim : 2) * 4;
        for (int s = 0; s < S; s++) if (!cc_reserve(&ch->mx_pcs[s], pcb, CC_UP)) return 0;
    }
    Q38fxConv **e = malloc((size_t)S * sizeof *e);
    if (!e) return 0;
    q38fx_conv_save(ch);
    ch->conv_clock++;
    int ok = 1;
    for (int s = 0; s < S && ok; s++) {
        int k = q38fx_conv_get(ch, m, (int)(rows[s].seq - g_q38_mux_seq), 1);
        if ((ok = k >= 0)) { ch->conv[k].used = ch->conv_clock; e[s] = &ch->conv[k]; }
    }
    int n = 0, failed_before = ch->failed;
    float *hyper = NULL;
    if (ok) {   /* each row's four streams, its token's embedding in each (q38_forward_rows' start) */
        Cfg *c = &m->c; const int H = c->hidden, W = c->hc_width, C = c->hc_count;
        ok = (hyper = falloc((int64_t)S * W)) != NULL;
        for (int s = 0; s < S && ok; s++) {
            if (ids[s] < 0 || ids[s] >= c->vocab) { ok = 0; break; }
            float *x = hyper + (int64_t)s * W;
            q38_weight_row(&m->embed, ids[s], x);
            for (int b = 1; b < C; b++) memcpy(x + (int64_t)b * H, x, (size_t)H * sizeof(float));
        }
    }
    if (ok) {
        ch->mx_rows = rows; ch->mx_conv = e;
        m->mux_rows = rows;   /* the host's PLE rows read each row's history (q38fx_ple_rows) */
        n = q38fx_forward(m, ids, S, 0, S, hyper, 0, NULL, logit);
        m->mux_rows = NULL;
        ch->mx_rows = NULL; ch->mx_conv = NULL;
    }
    free(hyper);
    free(e);
    if (ch->failed && !failed_before) return 0;   /* lost: every place's state rebuilt on the host */
    if (ch->conv_cur >= 0) q38fx_conv_load(ch, ch->conv_cur);
    if (n) {
        ch->mux_steps++; ch->mux_rows += (unsigned long long)S;
        for (int s = 0; s < S; s++) {   /* each conversation's record, as q38_forward_rows keeps it */
            Q38Seq *q = rows[s].seq;
            q->kv_len = rows[s].pos + 1;
            if (q->kvp.len > rows[s].pos) q->kvp.len = rows[s].pos;
            kv_prefix_record(&q->kvp, ids + s, rows[s].pos, 1);
        }
    }
    return n;
}
static void q38fx_mux_report(Model *m) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!ch || !ch->conv) return;
    fprintf(stderr, "[chain] qwen38: KV_SLOTS=%d: %llu decode steps of several conversations on the card (%llu rows, %.2f a step), "
                    "%llu on the CPU's path; %d conversation%s state on the card, %llu handed over\n",
            g_q38_mux_slots, ch->mux_steps, ch->mux_rows, ch->mux_steps ? (double)ch->mux_rows / (double)ch->mux_steps : 0.0,
            ch->mux_host_steps, ch->nconv, ch->nconv == 1 ? "'s" : "s'", ch->conv_handed);
}
static inline uint64_t q38fx_fnv64_u64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
    return h;
}
static inline uint64_t q38fx_fnv64_buf(uint64_t h, const CcBuf *b) {
    h = q38fx_fnv64_u64(h, b ? (uint64_t)(uintptr_t)cc_dev_addr(b) : 0ull);
    h = q38fx_fnv64_u64(h, b ? (uint64_t)cc_bytes(b) : 0ull);
    return h;
}
/* One graph can cover several attention lengths. Extra blocks leave
 * before doing any work. The active blocks must keep the eager reduction
 * tree and the same order for breaking ties in QSA. */
static void q38fx_s1_attn_plan(const Cfg *c, int n, int pb, int nbmax,
                               int *attn_mode, int *attn_nb, int *score_grid_x, int *qsa3_tiles) {
    const int R = c->idx_ratio > 0 ? c->idx_ratio : 1;
    const int sel_row = q38fx_selrow(c);
    const int nmax = pb + n;
    const int mb = nmax / R;
    const int take_cap = c->idx_budget / R;
    const char *edec = getenv("COLI_CUDA_ATTN_DEC"), *esel = getenv("COLI_CUDA_ATTN_DEC_SEL");
    const int dec_on = !(edec && *edec == '0') && !(esel && *esel == '0');
    int am = 0, anb = 0;
    if (dec_on && pb + 1 >= 128) {
        am = 1;
        const int nl = nmax < (sel_row - 1) ? nmax : (sel_row - 1);
        /* cc_attn_dec_len uses 32 positions up to 512 blocks over all
         * heads, then 64 or 128 up to 1024 blocks, then 256. A shorter
         * list can need more blocks. Cover both grouped and plain heads. */
        const int grouped = 4 * c->kv_heads;
        const int heads = grouped > 0 && grouped < c->q_heads ? grouped : c->q_heads;
        const int h = heads > 0 ? heads : 1;
        const int n32 = (nl + 31) / 32, n64 = (nl + 63) / 64;
        const int b32 = n32 < 512 / h ? n32 : 512 / h;
        const int b64 = n64 < 1024 / h ? n64 : 1024 / h;
        int raw_nb = b32 > b64 ? b32 : b64;
        if ((nl + 255) / 256 > raw_nb) raw_nb = (nl + 255) / 256;
        anb = raw_nb <= 16 ? 16 : ((raw_nb + 15) & ~15);
    }
    int sgx = 0;
    if (mb > take_cap) {
        /* Bucket across 1024 blocks (4096 tokens) with +1024 so power-of-two prompts (16K/32K) stay in one bucket. */
        sgx = ((mb + 1024) / 1024) * 32;
        const int min_g = (mb + 31) / 32;
        if (sgx < min_g) sgx = min_g;
    }
    int qt = 0;
    if (n == 1 && mb > take_cap && mb >= 4096 && mb <= 10240 && (q38fx_de_mask() & 8u) && nbmax >= mb) {
        const int raw_t = (mb + 255) / 256;
        int bt = raw_t <= 20 ? 20 : raw_t <= 28 ? 28 : raw_t <= 36 ? 36 : 40;
        const size_t sm = ((size_t)bt * 259 + 9) * sizeof(unsigned);
        if (sm <= 48 * 1024 && 1 + 2 * bt <= nbmax) qt = bt;
    }
    *attn_mode = am; *attn_nb = anb; *score_grid_x = sgx; *qsa3_tiles = qt;
}
static uint64_t q38fx_s1_ptr_hash(Q38FlashChain *ch, Model *m, int n, int ns, int greedy, int la_top2) {
    const Cfg *c = &m->c;
    const int L = c->layers;
    uint64_t h = 14695981039346656037ull;
    h = q38fx_fnv64_u64(h, cc_s1_scratch_hash());
    h = q38fx_fnv64_buf(h, ch->s1_step_up);
    h = q38fx_fnv64_buf(h, ch->s1_step_dev);
    if (ch->kv_window_k) {
        h = q38fx_fnv64_buf(h, ch->kv_window_k);
        h = q38fx_fnv64_buf(h, ch->kv_window_v);
        h = q38fx_fnv64_buf(h, ch->kv_tags);
        h = q38fx_fnv64_u64(h, (uint64_t)ch->kv_span);
    }
    h = q38fx_fnv64_buf(h, ch->routed);
    h = q38fx_fnv64_buf(h, ch->hyper);
    h = q38fx_fnv64_buf(h, ch->hn);
    h = q38fx_fnv64_buf(h, ch->low);
    h = q38fx_fnv64_buf(h, ch->mix);
    h = q38fx_fnv64_buf(h, ch->mixed);
    h = q38fx_fnv64_buf(h, ch->inj_a);
    h = q38fx_fnv64_buf(h, ch->inj_m);
    h = q38fx_fnv64_buf(h, ch->blk);
    h = q38fx_fnv64_buf(h, ch->prm);
    h = q38fx_fnv64_buf(h, ch->cs);
    h = q38fx_fnv64_buf(h, ch->pcs);
    h = q38fx_fnv64_buf(h, ch->q);
    h = q38fx_fnv64_buf(h, ch->k);
    h = q38fx_fnv64_buf(h, ch->v);
    h = q38fx_fnv64_buf(h, ch->ip);
    h = q38fx_fnv64_buf(h, ch->qsc);
    h = q38fx_fnv64_buf(h, ch->sel);
    h = q38fx_fnv64_buf(h, ch->ctx);
    h = q38fx_fnv64_buf(h, ch->qkv);
    h = q38fx_fnv64_buf(h, ch->cv);
    h = q38fx_fnv64_buf(h, ch->ab);
    h = q38fx_fnv64_buf(h, ch->z);
    h = q38fx_fnv64_buf(h, ch->dny);
    h = q38fx_fnv64_buf(h, ch->gs);
    h = q38fx_fnv64_buf(h, ch->us);
    h = q38fx_fnv64_buf(h, ch->hs);
    h = q38fx_fnv64_buf(h, ch->ds);
    h = q38fx_fnv64_buf(h, ch->sgd);
    h = q38fx_fnv64_buf(h, ch->lg);
    h = q38fx_fnv64_buf(h, ch->dm_ids);
    h = q38fx_fnv64_buf(h, ch->dm_w);
    h = q38fx_fnv64_buf(h, ch->dm_idsd);
    h = q38fx_fnv64_buf(h, ch->dm_wd);
    h = q38fx_fnv64_buf(h, ch->dm_hid);
    h = q38fx_fnv64_buf(h, ch->dm_y);
    h = q38fx_fnv64_buf(h, q38fx_dm_tab(ch, n));
    h = q38fx_fnv64_buf(h, greedy ? ch->outdev : ch->outd);
    if (greedy) h = q38fx_fnv64_buf(h, ch->gpick);
    else if (q38fx_vocab_stage(ch, c->vocab)) h = q38fx_fnv64_buf(h, ch->outdev);
    if (c->ple_layer >= 0 && c->ple_layer < L) {
        h = q38fx_fnv64_buf(h, ch->emb);
        h = q38fx_fnv64_buf(h, ch->embd);
        h = q38fx_fnv64_buf(h, ch->keys);
        h = q38fx_fnv64_buf(h, ch->val);
        h = q38fx_fnv64_buf(h, ch->gated);
        h = q38fx_fnv64_buf(h, ch->normv);
        h = q38fx_fnv64_buf(h, ch->ple_ring);
        if (ns > 1) {
            h = q38fx_fnv64_buf(h, ch->gseg);
            h = q38fx_fnv64_buf(h, ch->nseg);
        }
        h = q38fx_fnv64_u64(h, (uint64_t)(unsigned)ch->ple_slot[0]);
        const int pcnt = ns > 0 ? ns : 1;
        for (int r = 0; r < pcnt; r++) h = q38fx_fnv64_u64(h, (uint64_t)(unsigned)ch->ple_slot[1 + r]);
    }
    if (ch->ret_frame_active) {
        h = q38fx_fnv64_buf(h, ch->dec_stage);
        h = q38fx_fnv64_buf(h, ch->ret_layer);
        h = q38fx_fnv64_buf(h, ch->ret_end);
        h = q38fx_fnv64_buf(h, ch->ret_vtags);
        h = q38fx_fnv64_buf(h, ch->ret_voff);
        h = q38fx_fnv64_buf(h, ch->ret_vbase);
        h = q38fx_fnv64_u64(h, (uint64_t)ch->ret_total_bytes);
        h = q38fx_fnv64_u64(h, (uint64_t)ch->ret_tail_bytes);
    }
    if (la_top2) {
        h = q38fx_fnv64_buf(h, ch->la_ids);
        h = q38fx_fnv64_buf(h, ch->la_w);
    }
    if (ns > 1) h = q38fx_fnv64_buf(h, ch->snap_tab);
    for (int i = 0; i < L; i++) {
        if (c->is_attn[i]) {
            h = q38fx_fnv64_buf(h, ch->kc[i]);
            h = q38fx_fnv64_buf(h, ch->vc[i]);
            h = q38fx_fnv64_buf(h, ch->ik[i]);
            h = q38fx_fnv64_buf(h, ch->pk[i]);
        } else {
            h = q38fx_fnv64_buf(h, ch->rec[i]);
            h = q38fx_fnv64_buf(h, ch->ring[i]);
            for (int r = 0; r < ns; r++) {
                h = q38fx_fnv64_buf(h, ch->rec_snap[r][i]);
                h = q38fx_fnv64_buf(h, ch->ring_snap[r][i]);
            }
        }
    }
    return h;
}
static uint64_t q38fx_early_mask(const Q38FlashChain *ch, int n, int la_top2) {
    return ch->early_layers && n == 1 && !la_top2 && ch->pd_now && ch->dm_fmt >= 100 &&
           ch->ret_frame_active && ch->ret_vnbanks >= 2 && ch->outdev && q38fx_stage_async_on() ?
           ch->early_layers : 0;
}

/* Record a decode or verification step. The host fills the pinned input
 * rows and s1_step_up before launch. Capture must not allocate, write a
 * buffer from the host or wait for a copy back to it. */
static int q38fx_s1_step_record(Q38FlashChain *ch, Model *m, int n, int ns, int nlogits, int greedy, int la_top2,
                                int attn_mode, int attn_nb, int score_grid_x, int qsa3_tiles) {
    Cfg *c = &m->c;
    const int H = c->hidden, W = c->hc_width, C = c->hc_count, L = c->layers, E = c->experts, V = c->vocab;
    const int use_hc = q38fx_dfuse_hc_on() && cc_s1_ready();
    /* Node 0: copy per-step CcS1Step metadata from mapped CC_UP into device memory. */
    int ok = cc_copy(ch->s1_step_dev, 0, ch->s1_step_up, 0, sizeof(CcS1Step) / 4);
    /* Node 1: broadcast host-filled ch->routed embeddings into ch->hyper[0..n-1]. */
    if (ok) {
        CcRegion rg[64];
        if (n * C > 64) return 0;
        for (int s = 0; s < n; s++)
            for (int b = 0; b < C; b++)
                rg[s * C + b] = (CcRegion){(size_t)s * W + (size_t)b * H, (size_t)s * H, (size_t)H};
        ok = cc_copy_regions(ch->hyper, ch->routed, rg, n * C);
    }
    const uint64_t early = q38fx_early_mask(ch, n, la_top2);
    const int preview = early && q38fx_router_preview(ch, c);
    int pending = 0;
    CcBuf *routed = ch->routed;
    ch->s1_sh_late = (!la_top2 && q38fx_shared_late_join_on() && cc_sh_fork_ready()) ? 1 : 0;
    for (int i = 0; i < L && ok; i++) {
        Layer *l = &m->L[i];
        int attn_skip = 0, la_skip = 0;
        if (pending) {
            if (ch->s1_sh_late && !cc_sh_fork(2)) { ok = 0; break; }
            if (use_hc && i != c->ple_layer) {
                if (la_top2 && i > 0) {
                    ok = q38fx_hc_apply_norm_a2(ch, m, routed, ch->o_mn[i], n, 0);
                    la_skip = 1;
                } else {
                    ok = q38fx_hc_apply_norm_a2(ch, m, routed, ch->o_an[i], n, 0);
                    attn_skip = 1;
                }
            } else {
                ok = q38fx_moe_apply(ch, m, n, routed);
            }
        }
        if (ok && i == c->ple_layer) ok = q38fx_ple_ex(ch, m, n, 0, ns, 1);
        if (ok && la_top2 && i > 0) {
            int K = c->topk;
            CcRoute lrp = {1, E, K, 0, 0, E, 0, 0, 0, K, 0, K, 1, 1, 0, 1.f, 1.f, 0.f};
            CcMoe mp6 = {1, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 6, i * E, 0, H, 0, K, 0, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
            q38_gg_moe_formats(i, &mp6);
            ok = q38fx_gr_read_ex(ch, m, &l->mlp_gr, ch->o_mn[i], 1, NULL, la_skip) &&
                 cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, 1) &&
                 cc_route(ch->lg, NULL, ch->la_ids, ch->la_w, &lrp) &&
                 cc_moe(q38fx_dm_tab(ch, 1), ch->mixed, ch->la_ids, NULL, ch->dm_hid, NULL, NULL, &mp6);
        }
        const int predict = early && i < Q38_LAYERS && (early & (UINT64_C(1) << i)) && !q38fx_dm_hosted(ch, i, n);
        /* Preserve hn from the fused attention norm. The preview uses
         * idle vocabulary storage, consumed before early_pack reuses it
         * on this same stream. The real attention pass overwrites mixed. */
        if (predict && preview)
            ok = ok && q38fx_gr_read_into(ch, m, &l->mlp_gr, ch->o_mn[i], n, NULL, 0, ch->outdev);
        else
            ok = ok && q38fx_gr_read_ex(ch, m, &l->attn_gr, ch->o_an[i], n, ch->inj_a, attn_skip);
        if (ok && predict) {
            int64_t gu, dn;
            if (q38fx_pool_types(m, i, &gu, &dn))
                ok = cc_ops()->early_expert(q38fx_t(ch, &l->router), q38fx_dm_tab(ch, n), ch->mixed, ch->outdev,
                                             ch->ret_voff, ch->ret_layer_cap, i, (size_t)gu, (size_t)(2 * gu + dn));
            if (ok && preview)
                ok = q38fx_gr_read_ex(ch, m, &l->attn_gr, ch->o_an[i], n, ch->inj_a, attn_skip);
        }
        ok = ok && (c->is_attn[i] ? q38fx_attention_ex(ch, m, l, i, n, 0, ch->s1_step_dev, attn_mode, attn_nb, score_grid_x, qsa3_tiles)
                                  : q38fx_deltanet(ch, m, l, i, n, 0, ns));
        if (ok && use_hc) {
            ok = q38fx_hc_apply_norm_a1(ch, m, ch->inj_a, ch->o_mn[i], n) &&
                 q38fx_gr_read_ex(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m, 1);
        } else {
            ok = ok && q38fx_gr_apply(ch, m, ch->inj_a, n) &&
                 q38fx_gr_read_ex(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m, 0);
        }
        if (ok) {
            unsigned v = 0; int posted = 0;
            ok = q38fx_dm_layer(ch, m, l, i, n, &v, NULL, 0, &posted);
            if (ok && (v != 0 || posted != 0)) ok = 0;
            routed = ch->dm_y;
            pending = 1;
        }
    }
    const int lo0 = n - nlogits > 0 ? n - nlogits : 0, lo_n = n - lo0;
    const int need_final = (lo0 < n && nlogits > 0);
    if (ok && ch->s1_sh_late && !cc_sh_fork(2)) ok = 0;
    if (ok) {
        if (need_final && use_hc) {
            ok = q38fx_hc_apply_norm_a2(ch, m, routed, ch->o_fn, n, 0) &&
                 q38fx_gr_read_ex(ch, m, &m->final_gr, ch->o_fn, n, NULL, 1);
        } else {
            ok = q38fx_moe_apply(ch, m, n, routed);
            if (ok && need_final) ok = q38fx_gr_read_ex(ch, m, &m->final_gr, ch->o_fn, n, NULL, 0);
        }
    }
    if (ok && need_final && lo_n > 0) {
        ok = q38fx_vocab(ch, m, (size_t)lo0 * H, 0, lo_n, greedy);
        if (ok && greedy) ok = cc_pick_rows(ch->outdev, 0, ch->gpick, V, lo_n);
    }
    if (ch->s1_sh_late) { (void)cc_sh_fork(2); ch->s1_sh_late = 0; }
    return ok;
}

/* Run the forward pass. A prompt may reuse weights across its chunks
 * by running one layer at a time. In the ordinary loop below, a frame
 * runs the layers of one chunk. Decode and verify can replay that frame
 * when its buffers and launch parameters still match. */
static int q38fx_forward_impl(Model *m, const int *ids, int S, int pos_base, int nlogits, float *hyper_h,
                         int want_streams, float *mixed_h, float *logit) {
    Q38FlashChain *ch = q38fx_of(m);
    /* a multiplexed step only through q38fx_mux_step (its rows' places in ch->mx_conv) */
    if (!g_cuda_chain || (m->mux_rows && !(ch && ch->mx_rows))) return 0;
    if (!ch || !ch->ok || ch->failed) return 0;
    const int kv_continue = ch->kv_tags && S == 1 && pos_base > 0 && ch->kv_next == pos_base;
    ch->kv_window_end = ch->kv_next = 0;
    q38fx_turn_prefix(ch, pos_base, S);
    const Q38Row *mx = ch->mx_rows;
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, L = c->layers, E = c->experts, V = c->vocab;
    int CH = q38fx_rows_env(), rows = S < CH ? S : CH;
    if (m->snap_rows > 1 && !q38fx_spec_slots(ch, m, m->snap_rows)) {
        fprintf(stderr, "[chain] qwen38: device memory for a verify's %d copies refused; this verify on the CPU\n", m->snap_rows);
        return 0;
    }
    if ((!mx && !q38fx_mirror_need(ch, m, pos_base + S)) || !q38fx_scratch(ch, m, rows) || (want_streams && !cc_reserve(&ch->hypd, (size_t)rows * W * 4, CC_DOWN)) ||
        (nlogits > 2 && !cc_reserve(&ch->outd, (size_t)nlogits * V * 4, CC_DOWN)) ||
        (mixed_h && !cc_reserve(&ch->find, (size_t)rows * H * 4, CC_DOWN))) {
        fprintf(stderr, "[chain] qwen38: device memory for %d rows refused; the per-matrix path\n", rows);
        if (!mx && !cc_lost()) q38fx_sync_kv(m, m->kv_len);
        q38fx_mirror_free(ch, c);   /* the chain stays off (failed): its mirrors would hold the card until the process ends */
        ch->failed = 1;
        return 0;
    }
    if (!q38fx_verify_begin(ch, S, m->snap_rows)) return 0;
    q38fx_decode_views(ch, m, S);
    Q38FXSrv *sv = NULL;   /* a decode step's pooled slots on the server's threads (q38fx_srv_of) */
    int pd = -1; double pd_t0 = 0;   /* a decode step's path for its pooled experts (q38fx_pd_begin) and its start */
    const int greedy = !mixed_h && !mx && q38fx_greedy_ok(m, S, nlogits);   /* a multiplexed step's rows sample apart */   /* the rows' argmax only (q38_forward sized logit for it) */
    if (greedy && (!cc_reserve(&ch->outdev, (size_t)nlogits * V * 4, CC_DEV) || !cc_reserve(&ch->gpick, (size_t)nlogits * 8, CC_DOWN))) {
        if (cc_lost()) goto lost;
        fprintf(stderr, "[chain] qwen38: device memory for a greedy step's logits refused; this step on the CPU\n");
        return 0;
    }
    int half = c->rotary_dim / 2;
    int snapped = 0;
    if (q38fx_df(m)) {   /* DFlash2's drafter: a chunk's rows, or a layer-major segment's */
        int need = rows;
        if (S > rows && q38fx_layer_major()) { int SEG = (q38fx_lm_rows() / rows > 0 ? q38fx_lm_rows() / rows : 1) * rows; need = S < SEG ? S : SEG; }
        if (!df_reserve(&g_q38_df, need, m->kv_cap)) {   /* and its weights off the device, as qwen36's */
            fprintf(stderr, "[dflash] device memory for the drafter's rows refused: drafts off, the drafter's memory back to the chain\n");
            cc_finish(); df_free(&g_q38_df);
        }
    }
    double w0 = ch->wait_ms, h0 = ch->host_ms;
    ch->last_only = S > 32 && q38_cuda_option("COLI_CUDA_Q38_LAST_ROWS", ch->q38_auto) &&
                    q38fx_tail_logits(S, nlogits, m->ans_snap_at) && !hyper_h && !want_streams &&
                    !mixed_h && !mx && !m->snap_rows && !ch->mtp_on && !q38fx_df(m) &&
                    !m->mux_rows && g_q38_mux_slots <= 1;
    ch->ans_snap_ready = 0; ch->rows_stg_now = 0;
    ch->pc_prompt = q38fx_pc_take(ch, m, S);   /* a short prompt's pooled experts on the CPU */
    pd = q38fx_pd_begin(ch, S); pd_t0 = now_s();
    if (S > Q38FX_DM_ROWS && ch->pool_of) { if (ch->pc_prompt) ch->pc_took++; else ch->pc_staged++; }
    if (S > rows && rows > Q38FX_DM_ROWS && E > 0 && ch->dm_on && q38fx_layer_major() && !mixed_h &&
        m->snap_rows <= 0) {
        int r = q38fx_forward_lm(m, ch, ids, S, pos_base, nlogits, hyper_h, want_streams, logit, rows);
        ch->hyp = NULL; ch->hoff = 0;   /* the streams' ops back on hyper, however it ended */
        if (r < 0) goto lost;
        if (r == 2) { q38fx_dm_end(ch); return 0; }   /* stopped: not taken */
        if (r > 0) { q38fx_dm_end(ch); ch->snap_valid = 0; ch->forwards++; return 1; }
    }
    ch->rows_stg_now = (S > Q38FX_DM_ROWS && !ch->pc_prompt && !mx && q38fx_rows_stage_on() && ch->dm_stage && ch->pool_of && cc_moe_stage_ready());
    for (int c0 = 0; c0 < S; c0 += rows) {
        if (coli_prompt_break()) {
            if (ch->rows_stg_now) { ch->rows_stg_now = 0; ch->pd_stg = 0; (void)cc_moe_stage(NULL, 0, 0); }
            q38fx_pd_end(ch, S, pd, 0); q38fx_dm_end(ch); return 0;
        }   /* a served prompt's stop, between two chunks */
        int n = S - c0 < rows ? S - c0 : rows, pb = pos_base + c0;
        int ns = m->snap_rows - c0 < n ? m->snap_rows - c0 : n;   /* the rows of this chunk a verify copies */
        if (ns < 0) ns = 0;
        if (ns) snapped = c0 + ns;
        if (half) {
            float *cs = (float *)cc_ptr(ch->cs);
            for (int s = 0; s < n; s++) for (int j = 0; j < half; j++) {
                float ang = (float)(mx ? mx[c0 + s].pos : pb + s) / powf(c->theta, (float)(2 * j) / c->rotary_dim);
                cs[(s * half + j) * 2] = cosf(ang); cs[(s * half + j) * 2 + 1] = sinf(ang);
            }
        }
        if (c->ple_layer >= 0 && c->ple_layer < L) q38fx_ple_rows(m, ids, c0, n, ch->host_emb);
        /* the routed experts in the frame (the table before the frame): a decode-sized step's every
         * layer, a prompt chunk's layers whose experts are all on the device or in the host pool (a
         * layer with some on the host keeps the host's step there) */
        int dm = E > 0 && ch->dm_on;
        if (dm && !q38fx_dm_begin(ch, m, n)) {
            if (cc_lost()) goto lost;
            fprintf(stderr, "[chain] qwen38: the routed experts' buffers or table refused; the host's step from here on\n");
            q38fx_dm_end(ch); ch->dm_on = dm = 0;
            q38fx_dm_caps_back(ch, m);
        }
        if (dm) memset(ch->dm_ran, 0, (size_t)L);
        const int la_top2 = dm && n == 1 && ch->pd_now && q38fx_stage_async_on() && q38fx_lookahead_top2_on() &&
                            ch->dm_fmt >= 100 && ch->la_ids && ch->la_w && (!ch->la_hit_init || ch->la_hit_ema < 0.78f);
        /* Region A fills linearly. Region B keeps the same bank layout
         * across draft and verify frames. Invalidate the binding when
         * another use of the stage could leave stale entries behind. */
        {
            const int want_vb = q38fx_verify_reuse_on() && ch->ret_vtags && ch->ret_voff && ch->ret_vbase && cc_moe_stage_vbank_ready();
            int want_ret = n <= Q38FX_DM_ROWS && dm && ch->own && ch->pd_now && ch->dec_stage && ch->ret_layer && ch->ret_end && !la_top2 && !mx &&
                           (q38fx_promote_d2d_mode() > 0 || want_vb) && cc_moe_stage_retain_ready() && cc_dev_addr_ready();
            size_t ret_total = 0, ret_tail = 0;
            int nbanks = 0;
            if (want_ret) {
                const size_t sz = cc_bytes(ch->dec_stage);
                const size_t usable = sz > CC_MOE_STAGE_MAP + 256u ? (sz - CC_MOE_STAGE_MAP - 256u) & ~(size_t)255u : 0;
                const int mslots = Q38FX_DM_ROWS * c->topk < 64 ? Q38FX_DM_ROWS * c->topk : 64;
                const size_t max_tail = ((size_t)mslots * ch->pd_st_slot + 255u) & ~(size_t)255u;
                ret_tail = ((size_t)(n * c->topk < 64 ? n * c->topk : 64) * ch->pd_st_slot + 255u) & ~(size_t)255u;
                ret_total = usable;
                const int single = n == 1 && ch->q38_auto && !ch->mtp_on;
                if (want_vb && usable > (single ? ret_tail : max_tail)) {
                    size_t sum_ls = 0; int all_ok = 1;
                    for (int li = 0; li < L; li++) {
                        int64_t gb, db;
                        if (!q38fx_pool_types(m, li, &gb, &db)) { all_ok = 0; break; }
                        sum_ls += 2 * (size_t)Q38FX_PAD(gb) + (size_t)Q38FX_PAD(db);
                    }
                    if (all_ok) {
                        int limit = q38fx_verify_banks_max(ch, m);
                        if (single && ch->retain_by_age &&
                            (limit == 8 || (ch->placement.ranked && !ch->placement.prior)))
                            limit = Q38FX_VB_FIT;
                        nbanks = q38fx_stage_banks(limit, usable, sum_ls, max_tail, ret_tail, single);
                    }
                    if (nbanks > 0) {
                        ret_total = (usable - (size_t)nbanks * sum_ls) & ~(size_t)255u;
                        if (ch->ret_vbase_total != ret_total || ch->ret_vbase_nb != nbanks) {
                            uint64_t *vb = (uint64_t *)malloc((size_t)L * sizeof(uint64_t));
                            if (!vb) { nbanks = 0; ret_total = usable; }
                            else {
                                uint64_t cur_off = (uint64_t)ret_total;
                                for (int li = 0; li < L; li++) {
                                    int64_t gb, db;
                                    q38fx_pool_types(m, li, &gb, &db);
                                    const uint64_t ls = 2 * (uint64_t)Q38FX_PAD(gb) + (uint64_t)Q38FX_PAD(db);
                                    vb[li] = cur_off;
                                    cur_off += (uint64_t)nbanks * ls;
                                }
                                if (cc_begin() && cc_write(ch->ret_vbase, 0, vb, (size_t)L * sizeof(uint64_t)) && cc_submit(1)) {
                                    free(ch->ret_vbase_h); ch->ret_vbase_h = vb; vb = NULL;
                                    ch->ret_vbase_total = ret_total; ch->ret_vbase_nb = nbanks;
                                    if (++ch->ret_binding == 0) ch->ret_binding = 1;
                                } else {
                                    nbanks = 0; ret_total = usable;
                                }
                                free(vb);
                            }
                        }
                    }
                }
                want_ret = ret_tail > 0 && ret_total > ret_tail;
            }
            if (want_ret) {
                /* A wider frame without banks can overwrite the last single
                 * row's cache. Clear the backend pointers and expire its tags
                 * even if the next decode row resumes the same layout. */
                if (!nbanks && ch->ret_vnbanks) q38fx_ret_unbind(ch, 1);
                if (++ch->ret_epoch == 0) ch->ret_epoch = 1;
                ch->ret_frame_active = cc_moe_stage_retain(ch->dec_stage, ret_total, ret_tail, ch->ret_layer, ch->ret_end, ch->ret_epoch, ch->ret_binding);
                ch->ret_total_bytes = ret_total; ch->ret_tail_bytes = ret_tail;
                ch->ret_vnbanks = (ch->ret_frame_active && nbanks > 0 &&
                                   cc_moe_stage_vbank(ch->ret_vtags, ch->ret_voff, ch->ret_vbase, nbanks, ch->ret_vpar)) ? nbanks : 0;
            } else {
                q38fx_ret_unbind(ch, n > Q38FX_DM_ROWS);
            }
        }
        /* a short prompt's chunk with the pool's slots on the CPU: two lanes (q38fx_chunk_lanes) */
        int lanes = !mx && dm && q38fx_lanes_on() && n >= q38fx_lanes_min() && ns == 0 && q38fx_pc_step(ch, n) && q38fx_dm_tab(ch, n) == ch->dm_tabd;
        for (int i = 0; i < L && lanes; i++) lanes = !ch->dm_part[i];
        if (lanes && !q38fx_lane_ready(ch, m, n)) {
            if (cc_lost()) goto lost;
            lanes = 0;
        }
        if (lanes) {
            if (!q38fx_frame_begin(ch) || !q38fx_push_state(ch, m, pb) ||
                !q38fx_chunk_lanes(ch, m, ids, c0, n, pb, S, nlogits, hyper_h, want_streams, mixed_h)) goto lost;
            if (want_streams) memcpy(hyper_h + (size_t)c0 * W, cc_ptr(ch->hypd), (size_t)n * W * 4);
            if (mixed_h) memcpy(mixed_h + (size_t)c0 * H, cc_ptr(ch->find), (size_t)n * H * 4);
            for (int i = 0; i < L; i++) if (c->is_attn[i]) ch->kv_valid[i] = pb + n;
            ch->dn_where = Q38FX_DEV; ch->host_zero = 0;
            continue;
        }
        if (ch->la) q38fx_la_idle(ch->la);   /* Q38_LOOKAHEAD: no read of the last forward's in flight */
        /* Settle the staging choice before looking for a reusable graph. */
        int frame_started = 0;
        if (dm && !c0 && n == S && n >= 32 && ch->rows_stg_now &&
            q38fx_rows_stage_async_on() && ch->dm_fmt >= 100 && q38fx_dm_tab(ch, n) == ch->dm_tab) {
            const int split = q38fx_split_chunk_ahead(ch, n);
            if (split || (ch->placement.prior && !q38fx_routed_chunk(ch, c, n)))
                q38fx_place_begin(ch, m, n, split || q38fx_warm_fetch(ch, pos_base, n));
            if ((split || (ch->placement.active && !q38fx_turn_bank(ch, c, n))) &&
                n <= q38fx_routegate_max_s() && cc_fetch_stage_ready() &&
                cc_fetch_at_ready() && q38fx_rg_table_build(ch, m, 1, q38fx_prefetch_limit(ch, n, q38fx_routegate_r_env())) &&
                ch->dm_rg_nlayers == L)
                ch->rows_stg_now = 2;
        }
        {
            const char *eqf = getenv("COLI_CUDA_QSA_FAST");
            const int qf_on = !(eqf && *eqf == '0');
            int can_graph = (c0 == 0 && S >= 1 && S <= Q38_SPEC_ROWS && n == S &&
                             q38fx_graph_on() && cc_graph_ready() && cc_s1_ready() && cc_dev_addr_ready() && qf_on &&
                             !mx && !hyper_h && !want_streams && !mixed_h && dm && !ch->rows_stg_now && !lanes &&
                             !q38fx_pc_step(ch, n) && !q38fx_df(m) && m->ans_snap_at <= 0 && !ch->fault_at &&
                             q38fx_kv_lazy_on() && c->head_dim <= 256 && c->idx_dim <= 256 &&
                             q38fx_dm_tab(ch, n) != ch->dm_tabb && !(pb + 1 < 128 && pb + n >= 128));
            for (int i = 0; i < L && can_graph; i++)
                if (q38fx_dm_hosted(ch, i, n) || q38fx_ms_layer(ch, m, i, n)) can_graph = 0;
            if (can_graph) {
                const int R = c->idx_ratio > 0 ? c->idx_ratio : 1;
                const int nbmax = (int)(cc_bytes(ch->qsc) / 4 / (2 * q38fx_score_count(ch)));
                int attn_mode = 0, attn_nb = 0, score_grid_x = 0, qsa3_tiles = 0;
                q38fx_s1_attn_plan(c, n, pb, nbmax, &attn_mode, &attn_nb, &score_grid_x, &qsa3_tiles);
                int prep_ok = cc_reserve(&ch->s1_step_up, sizeof(CcS1Step), CC_UP) &&
                              cc_reserve(&ch->s1_step_dev, sizeof(CcS1Step), CC_DEV);
                if (prep_ok && c->ple_layer >= 0 && c->ple_layer < L && ns > 1)
                    prep_ok = cc_reserve(&ch->gseg, (size_t)n * W * 4, CC_DEV) &&
                              cc_reserve(&ch->nseg, (size_t)n * W * 4, CC_DEV);
                if (prep_ok && ns > 1) {
                    int ro = 0, rgo = 0;
                    for (int i = 0; i < L; i++)
                        if (!c->is_attn[i]) (void)q38fx_snap_tab(ch, m, i, 0, ns, &ro, &rgo);
                }
                if (prep_ok) {
                    if (!q38fx_frame_begin(ch) || !q38fx_push_state(ch, m, pb)) goto lost;
                    frame_started = 1;
                    if (!ch->s1_prewarmed || attn_nb > ch->s1_prewarm_nb) {
                        const int pw_nb = attn_nb > 42 ? attn_nb : 42;
                        (void)cc_s1_prewarm(Q38_SPEC_ROWS, c->q_heads, c->head_dim, pw_nb, 0, (size_t)1 << 20);
                        ch->s1_prewarmed = 1;
                        ch->s1_prewarm_nb = pw_nb;
                    }
                    int pk_ok = 1;
                    for (int i = 0; i < L && pk_ok; i++)
                        if (c->is_attn[i] && ch->pk_valid[i] != pb / R) pk_ok = 0;
                    if (pk_ok && cc_ptr(ch->routed) && cc_bytes(ch->routed) >= (size_t)n * H * sizeof(float)) {
                        /* Fill all CC_UP buffers on host before graph launch/capture. */
                        float *eb = (float *)cc_ptr(ch->routed);
                        for (int s = 0; s < n; s++) q38_embed_row(m, ids[s], pb + s, eb + (size_t)s * H);
                        const int pool_first = pb / R, pool_count = (pb + n) / R - pool_first;
                        if (pool_count > 0 && half) {
                            float *pc = (float *)cc_ptr(ch->pcs);
                            memset(ch->pcs_cache, 0, sizeof ch->pcs_cache);
                            for (int b = 0; b < pool_count; b++) for (int j = 0; j < half; j++) {
                                float ang = (float)((pool_first + b) * R) / powf(c->theta, (float)(2 * j) / c->rotary_dim);
                                pc[(b * half + j) * 2] = cosf(ang); pc[(b * half + j) * 2 + 1] = sinf(ang);
                            }
                        }
                        const int ple_direct = (c->ple_layer >= 0 && c->ple_layer < L && ch->ple_direct_ready && q38fx_ple_direct_able(m)) ? 1 : 0;
                        if (c->ple_layer >= 0 && c->ple_layer < L && !ple_direct) {
                            const size_t pe = (size_t)n * c->ngram_heads * c->ngram_head_dim * sizeof(float);
                            memcpy(cc_ptr(ch->emb), ch->host_emb, pe);
                        }
                        CcS1Step st;
                        memset(&st, 0, sizeof st);
                        st.pb = pb; st.visible = pb + n; st.blocks = (pb + n) / R;
                        st.pool_first = pool_first; st.pool_count = pool_count; st.n = n;
                        st.attn_nb = attn_nb; st.score_tiles = qsa3_tiles;
                        st.ret_epoch = ch->ret_frame_active ? ch->ret_epoch : 0;
                        st.ret_binding = ch->ret_frame_active ? ch->ret_binding : 0;
                        st.ret_vpar = ch->ret_frame_active ? (uint32_t)(ch->ret_vpar & 1) : 0;
                        if (n == 1 && ch->retain_by_age) st.flags |= Q38_STEP_ASSOCIATIVE;
                        memcpy(cc_ptr(ch->s1_step_up), &st, sizeof st);
                        const int skip_wd = q38fx_skip_dead_wd_on();
                        const int fuse_mask = (q38fx_dfuse_hc_on() ? 1 : 0) |
                                              (q38fx_dfuse_attn_on() ? 2 : 0) |
                                              (q38fx_dfuse_dn_on() ? 4 : 0) |
                                              (q38fx_dfuse_moe_on() ? 8 : 0) |
                                              (q38fx_stage_async_on() ? 16 : 0) |
                                              (q38fx_verify_reuse_on() ? 32 : 0) |
                                              (g_q38_a_direct ? 64 : 0) |
                                              (g_q38_dn_tiled ? 128 : 0) |
                                              ((int)(q38fx_de_mask() & 0xFFu) << 8) |
                                              (q38fx_bd_cs_on() ? (1 << 16) : 0) |
                                              (q38fx_moe_direct_slot_on() ? (1 << 17) : 0) |
                                              ((q38fx_stage_mode_val() & 3) << 18) |
                                              (q38fx_shared_late_join_on() ? (1 << 20) : 0) |
                                              (q38fx_dnrec_fast_on() ? (1 << 21) : 0) |
                                              (q38fx_fuse_hcmix_on() ? (1 << 22) : 0) |
                                              (q38fx_multi_proj_on() ? (1 << 23) : 0) |
                                              (q38fx_side_mixer_on() ? (1 << 24) : 0) |
                                              (q38fx_moe_gu_pair2_on() ? (1 << 25) : 0) |
                                              (q38fx_moe_preq_bdx_on() ? (1 << 26) : 0) |
                                              (q38fx_qsa_overlap_on() ? (1 << 27) : 0) |
                                              (q38fx_moe_l2_evict_on() ? (1 << 28) : 0);
                        Q38FXGraphKey gk;
                        memset(&gk, 0, sizeof gk);
                        gk.n = n; gk.ns = ns; gk.nlogits = nlogits; gk.greedy = greedy;
                        gk.pd_now = ch->pd_now; gk.la_top2 = la_top2;
                        gk.ret_active = ch->ret_frame_active; gk.ret_vnbanks = ch->ret_vnbanks;
                        gk.early_layers = q38fx_early_mask(ch, n, la_top2);
                        gk.kvh = ch->kvh; gk.kv16 = q38_kv16() ? 1 : 0;
                        gk.ple_direct = ple_direct; gk.fuse_mask = fuse_mask; gk.skip_wd = skip_wd;
                        gk.attn_mode = attn_mode; gk.attn_nb = attn_nb;
                        gk.score_grid_x = score_grid_x; gk.qsa3_tiles = qsa3_tiles;
                        gk.cap = ch->cap; gk.rows = ch->rows;
                        gk.decode_opts = q38fx_decode_opts();
                        gk.ptr_hash = q38fx_s1_ptr_hash(ch, m, n, ns, greedy, la_top2);
                        const int gcap = q38fx_graph_slots_cap();
                        int hit = -1;
                        for (int gi = 0; gi < gcap; gi++)
                            if (ch->gr_slots[gi].used && ch->gr_slots[gi].exec &&
                                memcmp(&ch->gr_slots[gi].key, &gk, sizeof gk) == 0) { hit = gi; break; }
                        void *exec = NULL;
                        int was_hit = 0;
                        if (hit >= 0) {
                            ch->gr_slots[hit].lru = ++ch->gr_clock;
                            ch->gr_hits++;
                            exec = ch->gr_slots[hit].exec;
                            was_hit = 1;
                        } else {
                            ch->gr_misses++;
                            const size_t free_before_capture = q38fx_graph_prepare(ch, gcap);
                            const unsigned long long dm_steps_0 = ch->dm_steps;
                            const unsigned long long wds_0 = ch->dm_wd_skipped, wdc_0 = ch->dm_wd_copied;
                            for (int gr_try = 0; gr_try < 2 && !exec; gr_try++) {
                                (void)cc_moe_stage_step_meta(ch->ret_frame_active ? ch->s1_step_dev : NULL);
                                int broke = 0;
                                if (cc_graph_begin()) {
                                    const int rec_ok = q38fx_s1_step_record(ch, m, n, ns, nlogits, greedy, la_top2,
                                                                            attn_mode, attn_nb, score_grid_x, qsa3_tiles);
                                    exec = cc_graph_end(&broke);
                                    if (!rec_ok && exec) { cc_graph_free(exec); exec = NULL; broke = 1; }
                                }
                                (void)cc_moe_stage_step_meta(NULL);
                                if (exec) break;
                                ch->gr_cached_slots = 0;
                                ch->dm_steps = dm_steps_0; ch->dm_wd_skipped = wds_0; ch->dm_wd_copied = wdc_0;
                                if (cc_lost()) goto lost;
                                /* Recording incremented ctx->ret_idx on host: re-arm retain before retry or eager fallthrough. */
                                if (ch->ret_frame_active) {
                                    (void)cc_moe_stage_retain(ch->dec_stage, ch->ret_total_bytes, ch->ret_tail_bytes,
                                                              ch->ret_layer, ch->ret_end, ch->ret_epoch, ch->ret_binding);
                                    if (ch->ret_vnbanks > 0)
                                        (void)cc_moe_stage_vbank(ch->ret_vtags, ch->ret_voff, ch->ret_vbase, ch->ret_vnbanks, ch->ret_vpar);
                                }
                                if (gr_try == 0) {
                                    /* Reclaim dead prefill hyper_all (>256 MiB) and/or cached graphs so instantiation fits. */
                                    int freed = 0;
                                    if (ch->hyper_all && cc_bytes(ch->hyper_all) > ((size_t)256 << 20)) {
                                        cc_free(ch->hyper_all); ch->hyper_all = NULL; freed = 1;
                                    }
                                    for (int gi = 0; gi < Q38FX_GRAPH_SLOTS; gi++)
                                        if (ch->gr_slots[gi].exec) { q38fx_graph_invalidate(ch); freed = 1; break; }
                                    if (!freed) break;
                                }
                            }
                            if (exec) {
                                q38fx_graph_learn(ch, free_before_capture);
                                const int vic = q38fx_graph_victim(ch, gcap, 1);
                                ch->gr_slots[vic].used = 1;
                                ch->gr_slots[vic].lru = ++ch->gr_clock;
                                ch->gr_slots[vic].key = gk;
                                ch->gr_slots[vic].exec = exec;
                                ch->gr_captures++;
                            } else {
                                ch->gr_failed++;
                            }
                        }
                        if (exec) {
                            double t0 = now_s();
                            /* The graph is reusable across requests. Its KV data is
                             * reusable only after a successful adjacent single step. */
                            const int cache = ch->kv_tags && n == 1 &&
                                              (score_grid_x > 0 ? attn_mode == 1 : q38fx_dense_kv_ready());
                            const int ok = (!cache || kv_continue || cc_zero(ch->kv_tags, 0, cc_bytes(ch->kv_tags) / 4)) &&
                                           cc_graph_launch(exec) && cc_submit(1);
                            if (ok && cache && S == 1) ch->kv_next = pb + 1;
                            m->timers.seconds[Q38_TM_DENSE_MATMUL] += now_s() - t0; ch->wait_ms += (now_s() - t0) * 1e3;
                            if (!ok) goto lost;
                            for (int i = 0; i < L; i++) ch->dm_ran[i] = 1;
                            if (was_hit) {
                                ch->dm_steps += (unsigned long long)L;
                                if (ch->pd_now && q38fx_stage_async_on() && ch->dm_fmt >= 100) {
                                    if (skip_wd) ch->dm_wd_skipped += (unsigned long long)L;
                                    else         ch->dm_wd_copied  += (unsigned long long)L;
                                }
                            }
                            q38fx_dm_books(ch, m, n, pb);
                            if (dm && !mx && !mixed_h && !want_streams && S == 1 && n == 1 && !q38fx_exchange_decode(ch, m)) goto lost;
                            for (int i = 0; i < L; i++)
                                if (c->is_attn[i]) { ch->kv_valid[i] = pb + n; ch->pk_valid[i] = (pb + n) / R; }
                            ch->dn_where = Q38FX_DEV; ch->host_zero = 0;
                            continue;
                        }
                    }
                }
            }
        }
        if (dm && (sv = q38fx_srv_of(ch, m, n)))
            q38fx_srv_open(sv, (const volatile unsigned *)cc_ptr(ch->dm_dfl), (volatile unsigned *)cc_ptr(ch->dm_hfl),
                           (const float *)cc_ptr(ch->mixd), (float *)cc_ptr(ch->dm_hy));
        if (dm) cc_host_wait_arm(ch->dm_hfl);
        if ((!frame_started && !q38fx_frame_begin(ch)) ||
            !(hyper_h ? q38fx_hyper_in(ch, hyper_h + (size_t)c0 * W, n, W) : q38fx_embed_chunk(ch, m, ids, c0, n, pos_base, ch->hyper, 0)) ||
            (!frame_started && !(mx ? q38fx_mux_push(ch, m, c0, n) : q38fx_push_state(ch, m, pb)))) goto lost;
        if (ch->rows_stg_now == 2 && !q38fx_rg_stage_from(ch, m, 0)) goto lost;
        if (dm && q38fx_dm_tab(ch, n) == ch->dm_tabb && !q38fx_stage_from(ch, m, 0)) goto lost;   /* the first staged layer's copy */
        int ok = 1, pending = 0, pend_i = -1;   /* pend_i: the hybrid layer the host serves after recording the next */
        unsigned pend_v = 0;
        const int hs = dm && q38fx_hs_on(ch, n);   /* a decode step's host shares on their own thread (q38fx_hs_post) */
        int hs_used = 0;
        const int use_hc = n <= Q38_SPEC_ROWS && q38fx_dfuse_hc_on() && cc_s1_ready();
        CcBuf *routed = ch->routed;              /* where the layer before left its routed sum */
        const int stage_dense = dm && !mx && !ns && !la_top2 && !ch->lane_cur && !m->mtp &&
                                q38fx_stage_dense(ch, n) && !q38fx_df(m);
        for (int i = 0; i < L && ok; i++) {
            Layer *l = &m->L[i];
            int attn_skip = 0, la_skip = 0;
            /* The previous copies and these projections run in order on
             * the main stream. Release the slice before staging any MoE
             * misses, including on an error in the dense pass. */
            const int cached = stage_dense && cc_dense_cache(ch->dm_stage_rg);
            const int attn_hc = cached && pending && i != c->ple_layer
                ? q38fx_prompt_inject(ch, m, n, ch->inj_m, routed, 1, ch->o_an[i], &l->attn_gr, ch->inj_a) : -1;
            if (!attn_hc) ok = 0;
            if (pending && attn_hc < 0) {
                if (use_hc && i != c->ple_layer && !q38fx_df(m)) {
                    if (la_top2 && i > 0 && !q38fx_dm_hosted(ch, i, 1)) {
                        ok = q38fx_hc_apply_norm_a2(ch, m, routed, ch->o_mn[i], n, 0);
                        la_skip = 1;
                    } else {
                        ok = q38fx_hc_apply_norm_a2(ch, m, routed, ch->o_an[i], n, 0);
                        attn_skip = 1;
                    }
                } else {
                    ok = q38fx_moe_apply(ch, m, n, routed);
                }
            }
            if (ok && pending) q38fx_df_tap(m, ch, i - 1, n, 0);   /* DFlash2's drafter: layer i - 1's rows */
            if (ok && i == c->ple_layer) ok = mx ? q38fx_ple_mx(ch, m, n, c0) : q38fx_ple(ch, m, n, c0, ns);
            if (ok && la_top2 && i > 0 && !q38fx_dm_hosted(ch, i, 1)) {
                int K = c->topk;
                CcRoute lrp = {1, E, K, 0, 0, E, 0, 0, 0, K, 0, K, 1, 1, 0, 1.f, 1.f, 0.f};
                CcMoe mp6 = {1, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 6, i * E, 0, H, 0, K, 0, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
                q38_gg_moe_formats(i, &mp6);
                ok = q38fx_gr_read_ex(ch, m, &l->mlp_gr, ch->o_mn[i], 1, NULL, la_skip) &&
                     cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, 1) &&
                     cc_route(ch->lg, NULL, ch->la_ids, ch->la_w, &lrp) &&
                     cc_moe(q38fx_dm_tab(ch, 1), ch->mixed, ch->la_ids, NULL, ch->dm_hid, NULL, NULL, &mp6);
            }
            if (ok && attn_hc != CC_HC_MIXED)
                ok = q38fx_gr_read_ex(ch, m, &l->attn_gr, ch->o_an[i], n, attn_hc > 0 ? NULL : ch->inj_a,
                                       attn_skip || attn_hc > 0);
            ok = ok && (c->is_attn[i] ? (mx ? q38fx_attention_mx(ch, m, l, i, n, c0) : q38fx_attention(ch, m, l, i, n, pb))
                                      : (mx ? q38fx_deltanet_mx(ch, m, l, i, n, c0) : q38fx_deltanet(ch, m, l, i, n, c0, ns)));
            const int mlp_hc = cached && ok
                ? q38fx_prompt_inject(ch, m, n, ch->inj_a, ch->blk, 0, ch->o_mn[i], &l->mlp_gr, ch->inj_m) : -1;
            if (mlp_hc >= 0) {
                ok = mlp_hc == CC_HC_MIXED || (mlp_hc > 0 && q38fx_gr_read_ex(ch, m, &l->mlp_gr, ch->o_mn[i], n, NULL, 1));
            } else if (ok && use_hc) {
                ok = q38fx_hc_apply_norm_a1(ch, m, ch->inj_a, ch->o_mn[i], n) &&
                     q38fx_gr_read_ex(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m, 1);
            } else {
                ok = ok && q38fx_gr_apply(ch, m, ch->inj_a, n) &&
                     q38fx_gr_read_ex(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m, 0);
            }
            if (cached) (void)cc_dense_cache(NULL);
            if (ok && dm && (n <= Q38FX_DM_ROWS || !ch->dm_part[i] || q38fx_prompt_hybrid())) {   /* routed in the frame; a hybrid layer's host share once the next is recorded */
                unsigned v = 0;
                ch->dm_ran[i] = 1;
                if (q38fx_ms_layer(ch, m, i, n)) {   /* Q38_MISS_STAGE: served before its sum, the card's call of the staged experts between */
                    ok = q38fx_ms_ready(ch, m) && q38fx_dm_layer_a(ch, m, l, i, n, &v);
                    if (ok && pend_v) { ok = q38fx_dm_serve(ch, m, pend_i, n, pend_v); pend_v = 0; }
                    ch->ms_n = 0;
                    ch->ms_want = !ch->ms_bad;
                    if (ok && v) ok = q38fx_dm_serve(ch, m, i, n, v);
                    ch->ms_want = 0;
                    ok = ok && q38fx_dm_layer_b(ch, m, i, n, v);   /* the card's and the host's slots; their copy lands meanwhile */
                    if (ok && ch->ms_n) {
                        CcEw add = {CC_EW_ADD, n * H, H, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
                        ok = q38fx_ms_card(ch, m, i, n) && cc_ew(ch->dm_y, ch->dm_y, ch->ms_y, NULL, NULL, &add);
                    }
                    ch->ms_n = 0;
                    pend_i = -1; routed = ch->dm_y; pending = 1;
                    continue;
                }
                ok = q38fx_dm_step(ch, m, l, i, n, sv, hs, &pend_i, &pend_v, &hs_used);   /* the share handed over at the signal */
                routed = ch->dm_y; pending = 1;
                continue;
            }
            ok = ok && cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) &&
                 cc_copy(ch->lgd, 0, ch->lg, 0, (size_t)n * E) && cc_copy(ch->mixd, 0, ch->mixed, 0, (size_t)n * H);
            if (ok && pend_v) { ok = q38fx_dm_serve(ch, m, pend_i, n, pend_v); pend_v = 0; }   /* before a wait for the frame */
            double t0 = now_s();
            ok = ok && cc_submit(1);   /* A1 */
            m->timers.seconds[Q38_TM_DENSE_MATMUL] += now_s() - t0; ch->wait_ms += (now_s() - t0) * 1e3;
            if (!ok) break;
            if (mx) q38fx_kv_down_mx(ch, m, i, n, c0); else q38fx_kv_down(ch, m, i, n, pb);
            ok = q38fx_frame_begin(ch) && q38fx_shared(ch, m, l, i, n) && cc_submit(0);   /* A2 */
            double t1 = now_s();
            if (ch->la) q38fx_la_idle(ch->la);
            q38_moe_ex(m, l, i, (const float *)cc_ptr(ch->mixd), n, ch->host_routed, (const float *)cc_ptr(ch->lgd), 1);
            memcpy(cc_ptr(ch->routed), ch->host_routed, (size_t)n * H * sizeof(float));
            ch->host_ms += (now_s() - t1) * 1e3;
            ok = ok && q38fx_frame_begin(ch);
            routed = ch->routed; pending = 1;
        }
        int lo0 = S - nlogits > c0 ? S - nlogits - c0 : 0, lo_n = n - lo0;   /* this chunk's logit rows */
        int need_final = mixed_h || (lo0 < n && c0 + n > S - nlogits);
        if (ok) {
            if (use_hc && need_final && !want_streams && !q38fx_df(m)) {
                ok = q38fx_hc_apply_norm_a2(ch, m, routed, ch->o_fn, n, 0) &&
                     q38fx_gr_read_ex(ch, m, &m->final_gr, ch->o_fn, n, NULL, 1);
            } else {
                ok = q38fx_moe_apply(ch, m, n, routed);
                if (ok) { q38fx_df_tap(m, ch, L - 1, n, 0); q38fx_df_ctx(m, n, pb); }
                if (ok && want_streams) ok = cc_copy(ch->hypd, 0, ch->hyper, 0, (size_t)n * W);
                if (ok && need_final) ok = q38fx_gr_read_ex(ch, m, &m->final_gr, ch->o_fn, n, NULL, 0);
            }
        }
        if (ok && mixed_h) ok = cc_copy(ch->find, 0, ch->mixed, 0, (size_t)n * H);
        if (ok && need_final && lo_n > 0 && c0 + n > S - nlogits) {
            int dst = c0 + lo0 - (S - nlogits);
            ok = q38fx_vocab(ch, m, (size_t)lo0 * H, dst, lo_n, greedy);
            if (ok && greedy) ok = cc_pick_rows(ch->outdev, (size_t)dst * V, ch->gpick, V, lo_n);   /* one chunk: dst 0 */
        }
        double t0 = now_s();
        ok = ok && cc_submit(0);
        if (ok && pend_v) ok = q38fx_dm_serve(ch, m, pend_i, n, pend_v);   /* the last hybrid layer's, the tail recorded */
        /* a decode step's or a verify's frame, waited for alone: cc_finish waits for the copy stream too,
         * the experts the chain promotes, which land on their own (q38fx_promote_settle); a prompt
         * chunk's, everything (its stagings) */
        ok = ok && (n > Q38FX_DM_ROWS ? cc_finish() : cc_submit(1));
        if (hs_used) ok = q38fx_hs_join(!ok) && ok;   /* the host-share thread's jobs, joined either way */
        if (ch->la) q38fx_la_idle(ch->la);
        if (sv) { ok = q38fx_srv_close(sv, ok, ch->dm_seq) && ok; q38fx_srv_books(ch); sv = NULL; }
        m->timers.seconds[Q38_TM_DENSE_MATMUL] += now_s() - t0; ch->wait_ms += (now_s() - t0) * 1e3;
        if (!ok || (dm && cc_host_wait_gave_up(ch->dm_hfl, "qwen38"))) goto lost;
        if (dm) q38fx_dm_books(ch, m, n, pb);
        if (dm && !mx && !mixed_h && !want_streams && S == 1 && n == 1 && !q38fx_exchange_decode(ch, m)) goto lost;
        if (ch->placement.active && !q38fx_place_finish(ch, m, 0)) goto lost;
        if (want_streams) memcpy(hyper_h + (size_t)c0 * W, cc_ptr(ch->hypd), (size_t)n * W * 4);
        if (mixed_h) memcpy(mixed_h + (size_t)c0 * H, cc_ptr(ch->find), (size_t)n * H * 4);
        if (mx) for (int s = 0; s < n; s++) {   /* each row's place: its row on the card, its state there */
            Q38fxConv *v = ch->mx_conv[c0 + s];
            for (int i = 0; i < L; i++) if (c->is_attn[i]) v->kv_valid[i] = mx[c0 + s].pos + 1;
            v->dn_where = Q38FX_DEV; v->host_zero = 0;
        } else {
            for (int i = 0; i < L; i++) if (c->is_attn[i]) ch->kv_valid[i] = pb + n;
            ch->dn_where = Q38FX_DEV; ch->host_zero = 0;
        }
    }
    if (ch->rows_stg_now) { ch->rows_stg_now = 0; ch->pd_stg = 0; (void)cc_moe_stage(NULL, 0, 0); }
    q38fx_dm_end(ch);
    if (greedy) {
        const int *pk = (const int *)cc_ptr(ch->gpick);
        for (int r = 0; r < nlogits; r++) m->greedy_out[r] = pk[2 * r];
        m->greedy_done = 1;
        ch->greedy_rows += (unsigned long long)nlogits;
    } else memcpy(logit, cc_ptr(ch->outd), (size_t)nlogits * V * sizeof(float));
    if (m->ans_snap_at > 0) ch->ans_snap_ready = 1;
    ch->snap_valid = snapped;
    ch->forwards++;
    if (S <= Q38_SPEC_ROWS) { ch->dec_n++; ch->dec_wait_ms += ch->wait_ms - w0; ch->dec_host_ms += ch->host_ms - h0; }   /* a decode step, or a verify's */
    q38fx_pd_end(ch, S, pd, now_s() - pd_t0);
    return 1;
lost:   /* a frame failed: the device is gone (or would not take a command); the CPU takes over */
    if (ch->ret_frame_active) { (void)cc_moe_stage_retain(NULL, 0, 0, NULL, NULL, 0, 0); ch->ret_frame_active = 0; }
    if (ch->rows_stg_now) { ch->rows_stg_now = 0; ch->pd_stg = 0; (void)cc_moe_stage(NULL, 0, 0); }
    ch->ans_snap_ready = 0;
    q38fx_pd_end(ch, S, pd, 0);
    if (sv) { q38fx_srv_close(sv, 0, ch->dm_seq); q38fx_srv_books(ch); }
    q38fx_hs_lost(ch);   /* the host-share thread's jobs given up, the device let go */
    if (!cc_lost()) cc_finish();
    q38fx_dm_end(ch);
    if (mx) {   /* a multiplexed step: every place's conversation rebuilt on the CPU, the Model holding none */
        const Q38Row *keep = m->mux_rows;
        m->mux_rows = NULL; ch->mx_rows = NULL;
        g_cuda_chain = 0; ch->failed = 1;
        fprintf(stderr, "[chain] qwen38: a frame of a %d-conversation step failed; the CPU runs from here on\n", S);
        q38fx_mux_lost(m);
        m->mux_rows = keep;
        return 0;
    }
    q38fx_recover(m, pos_base);
    return 0;
}
/* Always restore the prefill pointers, including early exits. The caller
 * can commit or roll back immediately after this call. No fresh prefill
 * writes to the overlay until that decision has been made. */
static int q38fx_forward(Model *m, const int *ids, int S, int pos_base, int nlogits, float *hyper_h,
                         int want_streams, float *mixed_h, float *logit) {
    Q38FlashChain *ch = q38fx_of(m);
    if (ch && ch->verify_active) return 0;
    if (ch && !ch->score_cap) q38fx_score_init(ch, m);
    /* A wider Flash forward may cover several ordinary segments. Resolve
     * later chunks by position, then retain the growth for the next call.
     * Updating inside attention would change the plan between layers. */
    if (ch && S > 1) {
        const int seg = coli_prompt_segment_rows(S > 8192 && q38cc_lend_on() ? Q38CC_LEND_SEG : 8192);
        ch->score_cap = q38fx_score_begin(ch, m->kv_cap, pos_base, S, seg, q38_kv_hint_on());
    }
    const int ok = q38fx_forward_impl(m, ids, S, pos_base, nlogits, hyper_h, want_streams, mixed_h, logit);
    if (ok && ch && pos_base + S > ch->score_cap)
        ch->score_cap = q38_kv_capacity(ch->score_cap, pos_base + S, m->kv_cap);
    if (ch) q38fx_verify_end(ch);
    return ok;
}

/* The MTP head's rows from head row pos on are the host's (the CPU ran them): the device's
 * mirror of its layer behind them */
static void q38fx_mtp_host(Model *m, int pos) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!ch || !ch->ok || !ch->mtp_on) return;
    int L = m->c.layers, R = m->c.idx_ratio > 0 ? m->c.idx_ratio : 1;
    if (ch->kv_valid[L] > pos) ch->kv_valid[L] = pos;
    if (ch->pk_valid[L] > pos / R) ch->pk_valid[L] = pos / R;
    if (ch->kv_host_synced && ch->kv_host_synced[L] > pos) ch->kv_host_synced[L] = pos;
}
/* The MTP head over S pairs on the device, as q38_mtp_rows runs them on the CPU (qwen38_chain.h's
 * q38c_mtp_rows, on CUDA): row s pairs the model's four streams (streams, row s) with the token
 * next[s], at head row pos_base+s. Its input: the embedding row's norm and fc_embedding added to
 * each stream's norm and fc_hidden (wiring a: one norm over the four streams); its layer:
 * attention over its own K/V mirror (its own RoPE base), the shared expert on the device and the
 * routed experts the host's step (q38_moe_ex over the head's own experts, the K/V rows down
 * meanwhile); with `logit`, the last row's mixer and lm_head; with `hidden`, the last row's
 * streams as the layer leaves them (what a deeper draft reads). settle: settled pairs (the
 * head's rows end there, mtp_len), else a deeper draft's tail row, which the settled pair at
 * that row overwrites before anything reads past it. With `pick` and the model's draft list
 * (draft_vocab.h), only the listed rows of lm_head are scored (cc_matmul_rows: each the bits the
 * whole lm_head gives it) and the card picks (cc_pick: the best, the lowest place on a tie, and its
 * probability): *pick and *pick_p, and 2 is returned; else 1 with logit. 0: not here (the CPU runs
 * it); a frame that fails gives the device up, the state on the CPU (q38fx_recover), and the CPU runs it. */
static int q38fx_mtp_rows(Model *m, const float *streams, const int *next, int S, int pos_base, float *logit,
                          float *hidden, int settle, int *pick, float *pick_p) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!g_cuda_chain || !ch || !ch->ok || ch->failed || !ch->mtp_on || S < 1 || cc_lost()) return 0;
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, C = c->hc_count, E = c->experts, V = c->vocab, L = c->layers;
    int half = c->rotary_dim / 2, R = c->idx_ratio > 0 ? c->idx_ratio : 1;
    Layer *l = &m->L[L];
    Q38FXSrv *sv = NULL;   /* the head's experts on the pool's server (q38fx_head_pool) */
    if (!q38fx_mirror(ch, m)) return 0;
    /* the draft list scored on the card: the list (rebuilt by a request, tokens appended after) into
     * host memory the card reads, the listed lm_head rows, the pick */
    DraftVocab *dv = pick ? m->draft_vocab : NULL;
    ColiCudaTensor *lmt = dv ? q38fx_t(ch, &m->lm_head) : NULL;
    int vn = dv ? dv->list_n : 0;   /* matmul_rows takes the lm_head as the card holds it: f32, int8 rows or a GGUF's blocks */
    int voc = logit && lmt && vn > 0 && cc_matmul_rows_ready() && cc_pick_ready() &&
              cc_reserve(&ch->dv_ids, (size_t)V * 4, CC_UP) && cc_reserve(&ch->dv_y, (size_t)V * 4, CC_DEV) &&
              cc_reserve(&ch->dv_x, (size_t)H * 4, CC_DEV) && cc_reserve(&ch->dv_pick, 64, CC_DOWN);
    if (voc) memcpy(cc_ptr(ch->dv_ids), dv->list, (size_t)vn * sizeof(int));
    int CH = q38fx_rows_env(), rows = S < CH ? S : CH;
    float *emb = (float *)malloc((size_t)rows * (H + C) * sizeof(float)), *ones = emb ? emb + (size_t)rows * H : NULL;
    if (!emb || !q38fx_scratch(ch, m, rows) || (hidden && !cc_reserve(&ch->hypd, (size_t)rows * W * 4, CC_DOWN)) ||
        !cc_reserve(&ch->fin, (size_t)rows * H * 4, CC_UP) || !cc_reserve(&ch->ones, (size_t)rows * C * 4, CC_DEV)) { free(emb); return 0; }
    if (ch->ones != ch->ones_at) { ch->ones_at = ch->ones; ch->ones_n = 0; }   /* a new buffer: its ones to write */
    /* the head's experts on the card (q38fx_head_card) for a prompt's rows too: their routes and
     * the routed experts' scratch for `rows` (a prompt's head on the host's step took 100 ms of a
     * 452-token prompt's 700 on an i5-13500) */
    const size_t K = (size_t)c->topk;
    const int card_ok = ch->hd_tab && cc_reserve(&ch->hd_ids, (size_t)rows * K * 4, CC_DEV) && cc_reserve(&ch->hd_w, (size_t)rows * K * 4, CC_DEV) &&
                        cc_reserve(&ch->dm_hid, cc_moe_hid_floats(rows, (int)K, H, c->inter, E) * 4, CC_DEV) &&
                        cc_reserve(&ch->dm_y, (size_t)rows * H * 4, CC_DEV);
    for (int k = 0; k < rows * C; k++) ones[k] = 1.f;
    /* the rows from pos_base on are rewritten: the mirror's watermarks behind them */
    if (ch->kv_valid[L] > pos_base) ch->kv_valid[L] = pos_base;
    if (ch->pk_valid[L] > pos_base / R) ch->pk_valid[L] = pos_base / R;
    for (int base = 0; base < S; base += rows) {
        int n = S - base < rows ? S - base : rows, pb = pos_base + base, last = base + n == S;
        for (int s = 0; s < n; s++) q38_embed_row(m, next[base + s], pb + s + 1, emb + (size_t)s * H);
        memcpy(cc_ptr(ch->fin), emb, (size_t)n * H * sizeof(float));
        if (half) {
            float *cs = (float *)cc_ptr(ch->cs);
            for (int s = 0; s < n; s++) for (int j = 0; j < half; j++) {
                float ang = (float)(pb + s) / powf(c->mtp_theta, (float)(2 * j) / c->rotary_dim);
                cs[(s * half + j) * 2] = cosf(ang); cs[(s * half + j) * 2 + 1] = sinf(ang);
            }
        }
        if (!q38fx_frame_begin(ch) || !q38fx_hyper_in(ch, streams + (size_t)base * W, n, W) ||
            (n > ch->ones_n && !cc_write(ch->ones, 0, ones, (size_t)n * C * 4)) || !q38fx_push_kv(ch, m, L, pb)) goto lost;
        if (n > ch->ones_n) ch->ones_n = n;   /* ones are ones: written once for as many rows */
        CcNorm en = {n, H, 1, 0, H, H, 0, H, H, (int)ch->o_mtp_emb, 0, CC_NORM_ADD1, c->eps, 1.f};
        CcNorm hn = m->mtp_wiring == Q38_MTP_WHOLE_NORM
                        ? (CcNorm){n, W, 1, 0, W, W, 0, W, W, (int)ch->o_mtp_hid, 0, CC_NORM_ADD1, c->eps, 1.f}
                        : (CcNorm){n * C, H, C, 0, W, H, 0, W, H, (int)ch->o_mtp_hid, C, CC_NORM_ADD1, c->eps, 1.f};
        CcEw add = {CC_EW_HC_APPLY, n * W, H, C, 0, 1, 0, 0, 0, 0, 0, 1.f};   /* each stream += the embedding's row */
        int ok = cc_norm(ch->fin, ch->prm, ch->mixed, &en) && cc_matmul(q38fx_t(ch, &m->mtp_fc_emb), ch->mixed, 0, ch->blk, 0, n) &&
                 cc_norm(ch->hyper, ch->prm, ch->hn, &hn) && cc_matmul(q38fx_t(ch, &m->mtp_fc_hid), ch->hn, 0, ch->hyper, 0, n * C) &&
                 cc_ew(ch->hyper, ch->ones, ch->blk, NULL, NULL, &add);
        ok = ok && q38fx_gr_read(ch, m, &l->attn_gr, ch->o_an[L], n, ch->inj_a) && q38fx_attention(ch, m, l, L, n, pb) &&
             q38fx_gr_apply(ch, m, ch->inj_a, n) && q38fx_gr_read(ch, m, &l->mlp_gr, ch->o_mn[L], n, ch->inj_m);
        const int card = card_ok;   /* the head's experts on the card */
        const int hyb = !card && ch->hd_base && ch->srv && ch->dm_dfl && n <= Q38FX_DM_ROWS;   /* on the pool's server */
        if (card) {   /* routed, computed and summed on the card, in Q2_0 (q38fx_head_card) */
            CcRoute rp = {n, E, c->topk, 0, 0, E, 0, 0, 0, c->topk, 0, c->topk, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
            CcMoe mp = {n, c->topk, H, c->inter, 100 + GQ_Q2_0, 0, 0, 3, 0, 0, H, 0, c->topk, 0, c->topk, 0, H, -1, E, 0, 100 + GQ_Q2_0, 0, 0, 0, 0.f, 0.f};
            ok = ok && cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) && cc_route(ch->lg, NULL, ch->hd_ids, ch->hd_w, &rp) &&
                 q38fx_shared(ch, m, l, L, n) && cc_moe(ch->hd_tab, ch->mixed, ch->hd_ids, ch->hd_w, ch->dm_hid, ch->dm_y, NULL, &mp) &&
                 q38fx_moe_apply(ch, m, n, ch->dm_y);
            ch->hd_card_rows += (unsigned long long)n;
        } else if (hyb) {   /* routed on the device, the server computes them while the card runs the shared expert, one frame */
            CcRoute rp = {n, E, c->topk, 0, 0, E, 0, 0, 0, c->topk, 0, c->topk, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
            const unsigned v = ++ch->dm_seq;
            const size_t nk = (size_t)n * c->topk;
            sv = ch->srv;
            cc_host_wait_arm(ch->dm_hfl);
            q38fx_srv_open(sv, (const volatile unsigned *)cc_ptr(ch->dm_dfl), (volatile unsigned *)cc_ptr(ch->dm_hfl),
                           (const float *)cc_ptr(ch->mixd), (float *)cc_ptr(ch->dm_hy));
            ok = ok && cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) && cc_route(ch->lg, NULL, ch->hd_ids, ch->hd_w, &rp) &&
                 cc_copy(ch->hd_idsd, 0, ch->hd_ids, 0, nk) && cc_copy(ch->hd_wd, 0, ch->hd_w, 0, nk) &&
                 cc_copy(ch->mixd, 0, ch->mixed, 0, (size_t)n * H) && cc_signal(ch->dm_dfl, 0, v);
            if (ok) q38fx_srv_post(sv, L, n, v, ch->hd_tg, ch->hd_td, (const int *)cc_ptr(ch->hd_idsd), (const float *)cc_ptr(ch->hd_wd), ch->hd_res, 0);
            ok = ok && q38fx_shared(ch, m, l, L, n) && cc_wait_host(ch->dm_hfl, 0, v) && q38fx_moe_apply(ch, m, n, ch->dm_hy);
            ch->hd_rows += (unsigned long long)n;
        } else {
            /* the routed experts the host's step: the frame ends at the router (A1), the shared expert
             * runs while the host routes them (A2) */
            ok = ok && cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) &&
                 cc_copy(ch->lgd, 0, ch->lg, 0, (size_t)n * E) && cc_copy(ch->mixd, 0, ch->mixed, 0, (size_t)n * H) && cc_submit(1);
            if (!ok) goto lost;
            q38fx_kv_down(ch, m, L, n, pb);
            ok = q38fx_frame_begin(ch) && q38fx_shared(ch, m, l, L, n) && cc_submit(0);
            double t1 = now_s();
            q38_moe_ex(m, l, L, (const float *)cc_ptr(ch->mixd), n, ch->host_routed, (const float *)cc_ptr(ch->lgd), 1);
            memcpy(cc_ptr(ch->routed), ch->host_routed, (size_t)n * H * sizeof(float));
            ch->host_ms += (now_s() - t1) * 1e3;
            ok = ok && q38fx_frame_begin(ch) && q38fx_moe_apply(ch, m, n, ch->routed);
        }
        if (ok && last && hidden) ok = cc_copy(ch->hypd, 0, ch->hyper, (size_t)(n - 1) * W, (size_t)W);
        if (ok && last && logit)
            ok = q38fx_gr_read(ch, m, &m->mtp_mixer, ch->o_mtp_mix, n, NULL) &&
                 (voc ? cc_copy(ch->dv_x, 0, ch->mixed, (size_t)(n - 1) * H, (size_t)H) && cc_matmul_rows(lmt, ch->dv_ids, ch->dv_x, ch->dv_y, vn) &&
                            cc_pick(ch->dv_y, ch->dv_pick, vn)
                      : cc_matmul(q38fx_t(ch, &m->lm_head), ch->mixed, (size_t)(n - 1) * H, ch->outd, 0, 1));
        ok = ok && cc_submit(1);
        if (sv) { ok = q38fx_srv_close(sv, ok, ch->dm_seq) && ok; q38fx_srv_books(ch); sv = NULL; }
        if (!ok || (hyb && cc_host_wait_gave_up(ch->dm_hfl, "qwen38"))) goto lost;
        if (hyb || card) q38fx_kv_down(ch, m, L, n, pb);
        if (settle) { ch->kv_valid[L] = pb + n; m->mtp_len = pb + n; }
        if (last && hidden) memcpy(hidden, cc_ptr(ch->hypd), (size_t)W * sizeof(float));
        if (last && logit && voc) {
            const void *pk = cc_ptr(ch->dv_pick);
            const int b = ((const int *)pk)[0];
            *pick = dv->list[b >= 0 && b < vn ? b : 0]; if (pick_p) *pick_p = ((const float *)pk)[1];
            ch->drafts++; ch->dv_drafts++;
        } else if (last && logit) { memcpy(logit, cc_ptr(ch->outd), (size_t)V * sizeof(float)); ch->drafts++; }
        ch->mtp_rows += (unsigned long long)n; g_q38fx_mtp_rows += (unsigned long long)n;
    }
    free(emb);
    return voc ? 2 : 1;
lost:   /* a frame failed: the device is gone; the CPU takes over, the head too */
    free(emb);
    if (sv) { q38fx_srv_close(sv, 0, ch->dm_seq); q38fx_srv_books(ch); }
    if (!cc_lost()) cc_finish();
    q38fx_recover(m, m->kv_len);
    return 0;
}

/* Chain statistics and per-request counters. */
static void q38fx_report(Model *m) {
    Q38FlashChain *ch = m ? q38fx_of(m) : NULL;
    if (!ch || !ch->ok || !ch->forwards) return;
    CcStats st; cc_stats(&st);
    fprintf(stderr, "[chain] qwen38: %llu forwards, %llu frames (%llu ops, %llu matmuls), %.1f ms waiting for the device, "
                    "%.1f ms of routed experts on the host, %.1f MiB on the device; per decode step %.2f ms waiting, %.2f ms of experts (%llu steps)\n",
            ch->forwards, st.frames, st.ops, st.matmuls, ch->wait_ms, ch->host_ms, st.dev_bytes / 1048576.0,
            ch->dec_n ? ch->dec_wait_ms / ch->dec_n : 0.0, ch->dec_n ? ch->dec_host_ms / ch->dec_n : 0.0, ch->dec_n);
    if (ch->dm_steps)
        fprintf(stderr, "[chain] qwen38: %llu layer steps with the routed experts in the frame, %llu of them hybrid "
                        "(%llu slots on the host in %.1f ms, %.1f ms waiting for the device's routes), %llu slots from the host pool\n",
                ch->dm_steps, ch->dm_hyb, ch->dm_pairs, ch->dm_host_ms, ch->dm_spin_ms, ch->pool_reads);
    if (ch->la)
        fprintf(stderr, "[chain] qwen38: look-ahead: %llu layers' guesses, %llu experts read one layer early (%.1f ms), %llu of them "
                        "routed there (%.0f%%), %.1f ms waited for the reads in %llu steps\n",
                ch->la->posted, ch->la->reads, ch->la->read_ms, ch->la->used,
                ch->la->reads ? 100.0 * (double)ch->la->used / (double)ch->la->reads : 0.0, ch->la->wait_ms, ch->la->wait_n);
    if (ch->ms_layers)
        fprintf(stderr, "[chain] qwen38: Q38_MISS_STAGE: %llu prompt layer steps had %llu missed experts (%.1f GiB) copied to the card "
                        "in %.1f ms, %llu slots computed there, %llu left to the host\n",
                ch->ms_layers, ch->ms_experts, ch->ms_bytes / 1073741824.0, ch->ms_copy_ms, ch->ms_slots, ch->ms_left);
    if (ch->lmh_prompts)
        fprintf(stderr, "[chain] qwen38: Q38_LM_HYBRID: %llu prompts layer by layer with hybrid layers, %llu of their layer steps "
                        "staged their missed experts once a segment (Q38_LM_HYBRID=0: chunk by chunk); %.1f ms routing the chunks, "
                        "%.1f ms staging (the RAM cache and the disk, the copies), %.1f ms recording the chunks and serving the host's slots\n",
                ch->lmh_prompts, ch->lmh_layers, ch->lmh_route_ms, ch->lmh_stage_ms, ch->lmh_chunk_ms);
    if (ch->lm_all_ms > 0)
        fprintf(stderr, "[chain] qwen38: layer-major prompts: %.1f ms in all, %.1f ms the layers' first passes (attention, DeltaNet), "
                        "%.1f ms the expert passes of layers not hybrid\n", ch->lm_all_ms, ch->lm_attn_ms, ch->lm_moe_ms);
    if (ch->dm_skip)
        fprintf(stderr, "[chain] qwen38: %llu hybrid layer steps without a slot of the host's: the device went on without its word "
                        "(COLI_CUDA_CHAIN_HOST_SKIP=0: it waits)\n", ch->dm_skip);
    if (ch->pd_rounds)
        fprintf(stderr, "[chain] qwen38: a decode step's pooled experts %s, as %llu measures found (the last: %.2f ms a step with the CPU's, "
                        "%.2f over the bus; COLI_CUDA_CHAIN_POOL_READ=1 the bus, 0 the CPU)\n", ch->pd_bus ? "over the bus" : "on the CPU",
                (unsigned long long)ch->pd_rounds, ch->pd_ms[0], ch->pd_ms[1]);
    if (ch->dv_drafts) fprintf(stderr, "[chain] qwen38: %llu drafts from the draft list's lm_head rows on the card\n", ch->dv_drafts);
    if (ch->hd_rows) fprintf(stderr, "[chain] qwen38: %llu MTP head rows with their routed experts on the pool's server\n", ch->hd_rows);
    if (ch->hd_card_rows) fprintf(stderr, "[chain] qwen38: %llu MTP head rows with their routed experts on the card (Q2_0)\n", ch->hd_card_rows);
    if (ch->srv && ch->sv_jobs)
        fprintf(stderr, "[chain] qwen38: the pool's server (%d threads): %llu layer steps, %llu pooled slots (%llu experts' groups) "
                        "in %.1f ms (%.1f us a slot)\n", ch->srv->started, ch->sv_jobs, ch->sv_slots, (unsigned long long)Q38FX_LD(&ch->srv->groups),
                ch->sv_ns / 1e6, ch->sv_slots ? ch->sv_ns / 1e3 / ch->sv_slots : 0.0);
    if (ch->pc_pairs)
        fprintf(stderr, "[chain] qwen38: %llu of a decode step's slots from the host pool on the CPU in %.1f ms (%.1f us a slot; "
                        "COLI_CUDA_CHAIN_POOL_READ=1: the device reads them over the bus)\n",
                ch->pc_pairs, ch->pc_ms, ch->pc_ms * 1e3 / (double)ch->pc_pairs);
    if (ch->pg_pairs)
        fprintf(stderr, "[chain] qwen38: %llu prompts' pooled experts on the CPU, %llu staged; %llu slots from the host pool on the CPU, "
                        "%llu experts, in %.1f ms (%.1f us a slot; COLI_CUDA_CHAIN_POOL_CPU_ROWS=0: the prompt's chunks stage them over the bus)\n",
                ch->pc_took, ch->pc_staged, ch->pg_pairs, ch->pg_groups, ch->pg_ms, ch->pg_ms * 1e3 / (double)ch->pg_pairs);
    if (ch->lane_chunks)
        fprintf(stderr, "[chain] qwen38: %llu prompt chunks in two lanes, one lane's pooled experts on the CPU while the card runs the other "
                        "(COLI_CUDA_CHAIN_LANES=0: one lane); %llu pooled experts copied over for the card in %llu layer steps "
                        "(COLI_CUDA_CHAIN_LANE_STAGE=0: none)\n", ch->lane_chunks, ch->ls_experts, ch->ls_layers);
    if (ch->dm_staged)
        fprintf(stderr, "[chain] qwen38: %llu prompt layer steps staged the host pool's experts (%.2f GB copied over the bus)\n",
                ch->dm_staged, ch->dm_stage_bytes / 1073741824.0);
    if (ch->lm_forwards)
        fprintf(stderr, "[chain] qwen38: %llu prompts layer by layer, each layer's host pool experts staged once "
                        "(COLI_CUDA_CHAIN_LAYERWISE=0: chunk by chunk)\n", ch->lm_forwards);
    if (ch->dm_early)
        fprintf(stderr, "[chain] qwen38: %llu prompt layer steps' copies started beside the layer before's experts (%.2f GB of them; "
                        "COLI_CUDA_CHAIN_STAGE_RING=0: after them)\n", ch->dm_early, ch->dm_early_bytes / 1073741824.0);
    if (ch->mg_groups)
        fprintf(stderr, "[chain] qwen38: %llu prompt layer steps' routed experts in one call for %llu chunks (%llu of them chunk by chunk "
                        "after all; COLI_CUDA_CHAIN_MOE_GROUP=0: each chunk's)\n", ch->mg_groups, ch->mg_chunks, ch->mg_declined);
    if (ch->mtp_rows)
        fprintf(stderr, "[chain] qwen38: %llu MTP head rows and %llu drafts' logits on the card\n", ch->mtp_rows, ch->drafts);
    if (ch->own)
        fprintf(stderr, "[chain] qwen38: %llu experts promoted to the card (%llu residents back to the pool), %d on their way; "
                        "%llu frames braked, %.1f %% of the routes on the card\n",
                ch->promos, ch->promo_victims, ch->npend, ch->pr_braked,
                ch->routes ? 100.0 * (double)(ch->routes - ch->pool_reads) / (double)ch->routes : 0.0);
    if (ch->greedy_rows) fprintf(stderr, "[chain] qwen38: %llu greedy rows picked on the card, no logits down (COLI_CUDA_CHAIN_GREEDY_CARD=0: the logits)\n", ch->greedy_rows);
    if (ch->gr_hits || ch->gr_misses || ch->gr_failed)
        fprintf(stderr, "[chain] qwen38: CUDA graph decode: %llu hits, %llu misses (%llu captured, %llu failed, %llu invalidations; COLI_CUDA_GRAPH=0: eager)\n",
                (unsigned long long)ch->gr_hits, (unsigned long long)ch->gr_misses,
                (unsigned long long)ch->gr_captures, (unsigned long long)ch->gr_failed, (unsigned long long)ch->gr_inval);
}

static double q38fx_frame_bus_bytes(Model *m) {
    Q38FlashChain *ch = g_cuda_chain && m ? q38fx_of(m) : NULL;
    return ch && ch->ok ? ch->sg_frame_bytes : 0.0;
}
static void q38fx_spec_det_inputs(Model *m, SpecGate *g, int pb) {
    Q38FlashChain *ch = g_cuda_chain && m ? q38fx_of(m) : NULL;
    if (!ch || !ch->ok || !g) return;
    const Cfg *c = &m->c;
    const int nbmax = (ch->qsc && ch->rows > 0) ? (int)(cc_bytes(ch->qsc) / 4 / (2 * q38fx_score_count(ch))) : 0;
    const int gcap = q38fx_graph_slots_cap();
    unsigned mask = 0;
    for (int r = 1; r <= Q38_SPEC_ROWS && r < 32; r++) {
        int am = 0, anb = 0, sgx = 0, qt = 0;
        q38fx_s1_attn_plan(c, r, pb, nbmax, &am, &anb, &sgx, &qt);
        for (int k = 0; k < gcap; k++) {
            if (ch->gr_slots[k].used && ch->gr_slots[k].exec &&
                ch->gr_slots[k].key.n == r && ch->gr_slots[k].key.cap == ch->cap &&
                ch->gr_slots[k].key.attn_mode == am &&
                ch->gr_slots[k].key.attn_nb == anb &&
                ch->gr_slots[k].key.score_grid_x == sgx &&
                (!ch->ret_vnbanks || ch->gr_slots[k].key.ret_vnbanks == ch->ret_vnbanks)) {
                mask |= 1u << r;
                break;
            }
        }
    }
    g->det_graphs = mask;
    g->det_bus_gbs = q38fx_verify_bus(ch, g->det_bus_gbs);
    const int hi_res = q38fx_hi_res(ch, m);
    g->det_capture_ms = hi_res ? 22.4 : (q38fx_usable_ar_n(ch) * 100 >= c->layers * c->experts * 20 ? 27.6 : 32.7);
}
static uint64_t q38fx_reset_state_hash(const Model *m) {
    const Q38FlashChain *ch = g_cuda_chain && m ? (const Q38FlashChain *)m->flash_chain : NULL;
    return q38fx_state_fnv64(ch, m);
}

static void q38fx_radio_edge(Model *m, const char *req_id, const char *phase) {
    Q38FlashChain *ch = g_cuda_chain && m ? q38fx_of(m) : NULL;
    const char *dmp = getenv("Q38_RADIO_DUMP");
    if (!ch || !ch->ok || !dmp || !*dmp || !strcmp(dmp, "off") || !req_id || strcmp(req_id, "profile")) return;
    if (!strcmp(phase, "prefill")) {
        memset(ch->rd_route_fnv, 0, sizeof ch->rd_route_fnv);
        memset(ch->rd_m_act, 0, sizeof ch->rd_m_act);
        memset(ch->rd_u_bytes, 0, sizeof ch->rd_u_bytes);
        memset(ch->rd_promo_bytes, 0, sizeof ch->rd_promo_bytes);
        memset(ch->rd_promo_h2d_bytes, 0, sizeof ch->rd_promo_h2d_bytes);
        memset(ch->rd_promo_d2d_bytes, 0, sizeof ch->rd_promo_d2d_bytes);
        memset(ch->rd_promo_in_stg, 0, sizeof ch->rd_promo_in_stg);
        ch->rd_route_fnv[1] = 14695981039346656037ULL;
        ch->rd_route_fnv[2] = 14695981039346656037ULL;
        ch->rd_r0[0] = ch->routes; ch->rd_p0[0] = ch->pool_reads; ch->rd_m0[0] = ch->host_misses;
        ch->rd_pr0[0] = ch->promos; ch->rd_pv0[0] = ch->promo_victims; ch->rd_pb0[0] = ch->pr_braked;
        ch->rd_fr0[0] = ch->frames; ch->rd_w0[0] = ch->wait_ms;
        ch->rd_phase = 1;
    } else if (!strcmp(phase, "decode")) {
        ch->rd_r0[1] = ch->routes; ch->rd_p0[1] = ch->pool_reads; ch->rd_m0[1] = ch->host_misses;
        ch->rd_pr0[1] = ch->promos; ch->rd_pv0[1] = ch->promo_victims; ch->rd_pb0[1] = ch->pr_braked;
        ch->rd_fr0[1] = ch->frames; ch->rd_w0[1] = ch->wait_ms;
        ch->rd_wds0 = ch->dm_wd_skipped; ch->rd_wdc0 = ch->dm_wd_copied;
        ch->rd_pd2d0 = ch->promo_d2d; ch->rd_ph2d0 = ch->promo_h2d; ch->rd_pdef0 = ch->promo_defer; ch->rd_psurv0 = ch->promo_surv; ch->rd_paud0 = ch->promo_audit_bad;
        ch->slru.rd_ar0 = ch->slru.adm_recent; ch->slru.rd_as0 = ch->slru.adm_seed; ch->slru.rd_af0 = ch->slru.adm_free;
        ch->slru.rd_rej0 = ch->slru.rejected; ch->slru.rd_pp0 = ch->slru.prom_prot; ch->slru.rd_dp0 = ch->slru.demote_prot;
        ch->rd_gh0 = ch->gr_hits; ch->rd_gm0 = ch->gr_misses; ch->rd_gc0 = ch->gr_captures; ch->rd_gf0 = ch->gr_failed;
        ch->rd_vbr0 = ch->vb_reuse; ch->rd_vbb0 = ch->vb_reuse_bytes;
        ch->rd_phase = 2;
    } else if (!strcmp(phase, "end")) {
        ch->rd_phase = 0;
        uint64_t pr_r = ch->rd_r0[1] - ch->rd_r0[0], dec_r = ch->routes - ch->rd_r0[1];
        uint64_t pr_p = ch->rd_p0[1] - ch->rd_p0[0], dec_p = ch->pool_reads - ch->rd_p0[1];
        uint64_t pr_m = ch->rd_m0[1] - ch->rd_m0[0], dec_m = ch->host_misses - ch->rd_m0[1];
        uint64_t pr_pr = ch->rd_pr0[1] - ch->rd_pr0[0], dec_pr = ch->promos - ch->rd_pr0[1];
        uint64_t pr_pv = ch->rd_pv0[1] - ch->rd_pv0[0], dec_pv = ch->promo_victims - ch->rd_pv0[1];
        uint64_t pr_pb = ch->rd_pb0[1] - ch->rd_pb0[0], dec_pb = ch->pr_braked - ch->rd_pb0[1];
        uint64_t pr_fr = ch->rd_fr0[1] - ch->rd_fr0[0], dec_fr = ch->frames - ch->rd_fr0[1];
        double pr_w = ch->rd_w0[1] - ch->rd_w0[0], dec_w = ch->wait_ms - ch->rd_w0[1];
        uint64_t dec_vbr = ch->vb_reuse - ch->rd_vbr0, dec_vbb = ch->vb_reuse_bytes - ch->rd_vbb0;
        uint64_t dec_copied_u = ch->rd_u_bytes[2] > dec_vbb ? ch->rd_u_bytes[2] - dec_vbb : 0;
        dec_copied_u += ch->early_bytes;
        uint64_t sh_end = q38fx_state_fnv64(ch, m);
        fprintf(stderr,
                "[qwen38 radio] {\"prefill\":{\"routes\":%llu,\"pool_reads\":%llu,\"host_misses\":%llu,"
                "\"promos\":%llu,\"victims\":%llu,\"braked\":%llu,\"promo_bytes\":%llu,"
                "\"promo_h2d_bytes\":%llu,\"promo_d2d_bytes\":%llu,"
                "\"frames\":%llu,\"wait_ms\":%.3f,\"route_fnv\":\"%016llx\"},"
                "\"decode\":{\"routes\":%llu,\"pool_reads\":%llu,\"host_misses\":%llu,"
                "\"promos\":%llu,\"victims\":%llu,\"braked\":%llu,\"promo_bytes\":%llu,"
                "\"promo_h2d_bytes\":%llu,\"promo_d2d_bytes\":%llu,"
                "\"promo_in_stage20\":%llu,\"mapped_m_act\":%llu,\"mapped_u_bytes\":%llu,"
                "\"vbank_nbanks\":%d,\"vbank_reuse\":%llu,\"vbank_reuse_bytes\":%llu,\"copied_u_bytes\":%llu,"
                "\"early_sent\":%llu,\"early_hits\":%llu,\"early_bytes\":%llu,"
                "\"frames\":%llu,\"wait_ms\":%.3f,\"route_fnv\":\"%016llx\","
                "\"dm_wd_skipped\":%llu,\"dm_wd_copied\":%llu,"
                "\"promo_d2d\":%llu,\"promo_h2d\":%llu,\"promo_defer\":%llu,\"promo_surv\":%llu,\"promo_audit_bad\":%llu,"
                "\"slru_admit_recent\":%llu,\"slru_admit_seed\":%llu,\"slru_admit_free\":%llu,\"slru_reject\":%llu,"
                "\"slru_prom_prot\":%llu,\"slru_demote_prot\":%llu,"
                "\"graph_hits\":%llu,\"graph_misses\":%llu,\"graph_captures\":%llu,\"graph_failed\":%llu,"
                "\"bd_cs\":%d,\"moe_direct\":%d,\"stage_mode\":%d,\"sh_late\":%d,\"dnrec_fast\":%d,\"fuse_hcmix\":%d,\"multi_proj\":%d,"
                "\"pcie_arb\":%d},"
                "\"end_state_fnv\":\"%016llx\"}\n",
                (unsigned long long)pr_r, (unsigned long long)pr_p, (unsigned long long)pr_m,
                (unsigned long long)pr_pr, (unsigned long long)pr_pv, (unsigned long long)pr_pb,
                (unsigned long long)ch->rd_promo_bytes[1],
                (unsigned long long)ch->rd_promo_h2d_bytes[1], (unsigned long long)ch->rd_promo_d2d_bytes[1],
                (unsigned long long)pr_fr, pr_w,
                (unsigned long long)ch->rd_route_fnv[1],
                (unsigned long long)dec_r, (unsigned long long)dec_p, (unsigned long long)dec_m,
                (unsigned long long)dec_pr, (unsigned long long)dec_pv, (unsigned long long)dec_pb,
                (unsigned long long)ch->rd_promo_bytes[2],
                (unsigned long long)ch->rd_promo_h2d_bytes[2], (unsigned long long)ch->rd_promo_d2d_bytes[2],
                (unsigned long long)ch->rd_promo_in_stg[2],
                (unsigned long long)ch->rd_m_act[2], (unsigned long long)ch->rd_u_bytes[2],
                ch->ret_vnbanks, (unsigned long long)dec_vbr, (unsigned long long)dec_vbb, (unsigned long long)dec_copied_u,
                (unsigned long long)ch->early_sent, (unsigned long long)ch->early_hits, (unsigned long long)ch->early_bytes,
                (unsigned long long)dec_fr, dec_w, (unsigned long long)ch->rd_route_fnv[2],
                (unsigned long long)(ch->dm_wd_skipped - ch->rd_wds0), (unsigned long long)(ch->dm_wd_copied - ch->rd_wdc0),
                (unsigned long long)(ch->promo_d2d - ch->rd_pd2d0), (unsigned long long)(ch->promo_h2d - ch->rd_ph2d0),
                (unsigned long long)(ch->promo_defer - ch->rd_pdef0), (unsigned long long)(ch->promo_surv - ch->rd_psurv0), (unsigned long long)(ch->promo_audit_bad - ch->rd_paud0),
                (unsigned long long)(ch->slru.adm_recent - ch->slru.rd_ar0), (unsigned long long)(ch->slru.adm_seed - ch->slru.rd_as0),
                (unsigned long long)(ch->slru.adm_free - ch->slru.rd_af0), (unsigned long long)(ch->slru.rejected - ch->slru.rd_rej0),
                (unsigned long long)(ch->slru.prom_prot - ch->slru.rd_pp0), (unsigned long long)(ch->slru.demote_prot - ch->slru.rd_dp0),
                (unsigned long long)(ch->gr_hits - ch->rd_gh0), (unsigned long long)(ch->gr_misses - ch->rd_gm0),
                (unsigned long long)(ch->gr_captures - ch->rd_gc0), (unsigned long long)(ch->gr_failed - ch->rd_gf0),
                q38fx_bd_cs_on(), q38fx_moe_direct_slot_on(),
                q38fx_stage_mode_val(), q38fx_shared_late_join_on(), q38fx_dnrec_fast_on(), q38fx_fuse_hcmix_on(), q38fx_multi_proj_on(),
                q38fx_pcie_arbiter_on(),
                (unsigned long long)sh_end);
        fflush(stderr);
    }
}
