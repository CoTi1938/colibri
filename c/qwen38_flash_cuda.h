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
