/* Lotto 9: host-side invariants for CUDA Graph S=1..6 decode, bucketed attention/QSA launch
 * planning, graph LRU invalidation, dynamic env toggles (non-cached), and D2D rollback
 * keeping ple_slot[0] invariant. Includes negative checks that fail on bad state. */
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

static int g_free_count;
static void *g_freed[32];
static size_t g_graph_bytes;
static int fake_graph_begin(void) { return 1; }
static void *fake_graph_end(int *b) { *b = 0; return NULL; }
static int fake_graph_launch(void *exec) { (void)exec; return 1; }
static void fake_graph_free(void *exec) {
    if (g_free_count < 32) g_freed[g_free_count] = exec;
    fake_free_bytes += g_graph_bytes;
    g_free_count++;
}

static void test_l9_structs_and_env(void) {
    printf(" L9.1: CcS1Step layout & dynamic env toggles\n");
    tk(sizeof(CcS1Step) == 64, "CcS1Step is exactly 64 bytes");
    tk(offsetof(CcS1Step, ret_epoch) % 8 == 0, "CcS1Step.ret_epoch is 8-byte aligned");

    const char *options[] = {"COLI_CUDA_Q38_TRUNK_STAGE", "COLI_CUDA_Q38_HC_STAGE", "COLI_CUDA_Q38_GU",
                             "COLI_CUDA_Q38_DOWN", "COLI_CUDA_STAGE_PASS_ON_STG", "COLI_CUDA_Q38_SPLIT_STAGE"};
    for (unsigned i = 0; i < 6; i++) unsetenv(options[i]);
    unsetenv("COLI_CUDA_Q38_AUTO");
    unsetenv("GQ_EXACT");
    unsetenv("COLI_CUDA_BD_FLOAT");
    unsetenv("COLI_CUDA_Q38_WARP_ROUTE");
    unsetenv("COLI_CUDA_Q38_WARP_STAGE");
    unsetenv("COLI_CUDA_Q38_HC_BATCH");
    unsetenv("COLI_CUDA_Q38_HC_PAIR");
    unsetenv("COLI_CUDA_Q38_GU_COMPACT");
    unsetenv("COLI_CUDA_QSA_REG");
    unsetenv("COLI_CUDA_Q38_SUM_FULL");
    unsetenv("COLI_CUDA_Q38_DOWN_PACK");
    unsetenv("COLI_CUDA_Q38_QSA_RADIX");
    const unsigned defaults = q38fx_decode_opts();
    setenv("COLI_CUDA_Q38_QSA_RADIX", "0", 1);
    tk((q38fx_decode_opts() ^ defaults) == (1u << 15), "a different QSA selector requires a fresh graph");
    unsetenv("COLI_CUDA_Q38_QSA_RADIX");
    setenv("COLI_CUDA_Q38_DOWN_PACK", "0", 1);
    tk((q38fx_decode_opts() ^ defaults) == (1u << 14), "packed down inputs require a fresh graph");
    unsetenv("COLI_CUDA_Q38_DOWN_PACK");
    setenv("COLI_CUDA_Q38_SUM_FULL", "0", 1);
    tk((q38fx_decode_opts() ^ defaults) == (1u << 13), "a different expert sum needs a fresh graph");
    unsetenv("COLI_CUDA_Q38_SUM_FULL");
    setenv("COLI_CUDA_QSA_REG", "0", 1);
    tk((q38fx_decode_opts() ^ defaults) == (1u << 12), "a different QSA decode tile needs a fresh graph");
    unsetenv("COLI_CUDA_QSA_REG");
    setenv("COLI_CUDA_Q38_GU_COMPACT", "0", 1);
    tk((q38fx_decode_opts() ^ defaults) == (1u << 11), "compact gate/up requires a fresh graph");
    unsetenv("COLI_CUDA_Q38_GU_COMPACT");
    setenv("COLI_CUDA_Q38_HC_PAIR", "0", 1);
    tk((q38fx_decode_opts() ^ defaults) == 512u, "old HC kernel needs a fresh graph");
    setenv("COLI_CUDA_Q38_HC_PAIR", "1", 1);
    tk((q38fx_decode_opts() ^ defaults) == (3u << 9), "forced paired HC differs from automatic selection");
    unsetenv("COLI_CUDA_Q38_HC_PAIR");
    setenv("COLI_CUDA_Q38_HC_BATCH", "0", 1);
    tk((q38fx_decode_opts() ^ defaults) == 256u, "batched HC projection needs a fresh graph");
    unsetenv("COLI_CUDA_Q38_HC_BATCH");
    setenv("COLI_CUDA_Q38_WARP_STAGE", "0", 1);
    tk((q38fx_decode_opts() ^ defaults) == 128u, "a different staging kernel needs a fresh graph");
    unsetenv("COLI_CUDA_Q38_WARP_STAGE");
    setenv("COLI_CUDA_Q38_WARP_ROUTE", "0", 1);
    tk((q38fx_decode_opts() ^ defaults) == 64u, "a different router requires a fresh graph");
    unsetenv("COLI_CUDA_Q38_WARP_ROUTE");
    tk(defaults == (1023u | (1u << 11) | (1u << 12) | (1u << 13) | (1u << 14) | (1u << 15)), "automatic decode choices recorded in graph key");
    setenv("COLI_CUDA_Q38_AUTO", "0", 1);
    tk((q38fx_decode_opts() ^ defaults) == (992u | (1u << 11) | (1u << 12) | (1u << 13) | (1u << 14) | (1u << 15)), "all automatic decode choices disabled");
    setenv("COLI_CUDA_Q38_QSA_RADIX", "1", 1);
    tk((q38fx_decode_opts() ^ defaults) == (992u | (1u << 11) | (1u << 12) | (1u << 13) | (1u << 14)), "explicit radix selection wins over automatic preset");
    setenv("COLI_CUDA_Q38_DOWN_PACK", "1", 1);
    tk((q38fx_decode_opts() ^ defaults) == (992u | (1u << 11) | (1u << 12) | (1u << 13)), "explicit input packing wins over automatic preset");
    setenv("COLI_CUDA_Q38_SUM_FULL", "1", 1);
    tk((q38fx_decode_opts() ^ defaults) == (992u | (1u << 11) | (1u << 12)), "explicit expert sum wins over automatic preset");
    setenv("COLI_CUDA_QSA_REG", "1", 1);
    tk((q38fx_decode_opts() ^ defaults) == (992u | (1u << 11)), "explicit QSA register tile wins over automatic preset");
    setenv("COLI_CUDA_Q38_GU_COMPACT", "1", 1);
    tk((q38fx_decode_opts() ^ defaults) == 992u, "explicit compact gate/up wins over automatic preset");
    setenv("COLI_CUDA_Q38_HC_BATCH", "1", 1);
    tk((q38fx_decode_opts() ^ defaults) == 736u, "explicit HC batching wins over automatic preset");
    setenv("COLI_CUDA_Q38_SPLIT_STAGE", "1", 1);
    tk((q38fx_decode_opts() ^ defaults) == 704u, "explicit split-stage wins over automatic preset");
    setenv("COLI_CUDA_Q38_WARP_ROUTE", "1", 1);
    tk((q38fx_decode_opts() ^ defaults) == 640u, "explicit router wins over automatic preset");
    setenv("COLI_CUDA_Q38_WARP_STAGE", "1", 1);
    tk((q38fx_decode_opts() ^ defaults) == 512u, "explicit staging kernel wins over automatic preset");
    unsetenv("COLI_CUDA_Q38_HC_BATCH");
    unsetenv("COLI_CUDA_Q38_WARP_STAGE");
    unsetenv("COLI_CUDA_Q38_WARP_ROUTE");
    unsetenv("COLI_CUDA_Q38_AUTO");
    unsetenv("COLI_CUDA_Q38_SPLIT_STAGE");
    unsetenv("COLI_CUDA_Q38_GU_COMPACT");
    unsetenv("COLI_CUDA_Q38_SUM_FULL");
    unsetenv("COLI_CUDA_QSA_REG");
    for (unsigned i = 0; i < 6; i++) {
        setenv(options[i], "0", 1);
        tk((q38fx_decode_opts() ^ defaults) == (1u << i), options[i]);
        unsetenv(options[i]);
    }
    unsetenv("COLI_CUDA_Q38_DOWN_PACK");
    unsetenv("COLI_CUDA_Q38_QSA_RADIX");
    tk(defaults == q38fx_decode_opts(), "decode options restored after a reset");

    unsetenv("COLI_CUDA_GRAPH");
    unsetenv("COLI_CUDA_DEC_FUSE");
    unsetenv("COLI_CUDA_DEC_FUSE_HC");
    unsetenv("COLI_CUDA_DEC_FUSE_ATTN");
    unsetenv("COLI_CUDA_DEC_FUSE_DN");
    unsetenv("COLI_CUDA_DEC_FUSE_MOE");

    tk(q38fx_graph_on() == 1, "COLI_CUDA_GRAPH default ON");
    tk(q38fx_dfuse_on() == 1 && q38fx_dfuse_hc_on() == 1 && q38fx_dfuse_attn_on() == 1 &&
       q38fx_dfuse_dn_on() == 1 && q38fx_dfuse_moe_on() == 1, "COLI_CUDA_DEC_FUSE* all default ON");

    setenv("COLI_CUDA_GRAPH", "0", 1);
    tk(q38fx_graph_on() == 0, "COLI_CUDA_GRAPH=0 flips dynamically without caching");
    setenv("COLI_CUDA_GRAPH", "1", 1);
    tk(q38fx_graph_on() == 1, "COLI_CUDA_GRAPH=1 re-enables dynamically");

    setenv("COLI_CUDA_DEC_FUSE", "0", 1);
    tk(q38fx_dfuse_hc_on() == 0 && q38fx_dfuse_attn_on() == 0 &&
       q38fx_dfuse_dn_on() == 0 && q38fx_dfuse_moe_on() == 0, "master COLI_CUDA_DEC_FUSE=0 gates all sub-fusions");
    setenv("COLI_CUDA_DEC_FUSE", "1", 1);
    setenv("COLI_CUDA_DEC_FUSE_HC", "0", 1);
    tk(q38fx_dfuse_hc_on() == 0 && q38fx_dfuse_attn_on() == 1 &&
       q38fx_dfuse_dn_on() == 1 && q38fx_dfuse_moe_on() == 1, "sub-toggle COLI_CUDA_DEC_FUSE_HC=0 isolates HC only");
    unsetenv("COLI_CUDA_DEC_FUSE_HC");
    unsetenv("COLI_CUDA_DEC_FUSE");
    unsetenv("COLI_CUDA_GRAPH");
}

static void test_l9_mirror_steps(void) {
    Cfg c = {0};
    c.kv_heads = 2; c.head_dim = 256; c.idx_dim = 128; c.idx_ratio = 4;
    const int top = 131200;
    const size_t a = q38fx_mirror_move_bytes(&c, 1, 33024);
    const size_t b = q38fx_mirror_move_bytes(&c, 1, 65792);
    tk(a == (size_t)33024 * 2688 + 512 && b == (size_t)65792 * 2688 + 512,
       "KV growth covers the head strides and the last pooled key");
    tk(q38fx_mirror_step_cap(top, 16640) == 16640 && q38fx_mirror_step_cap(top, 16641) == top,
       "the pre-existing cap steps stay available");
    tk(q38fx_mirror_long_cap(&c, 1, top, 16641, a) == 33024 &&
       q38fx_mirror_long_cap(&c, 1, top, 33024, b) == 33024 &&
       q38fx_mirror_long_cap(&c, 1, top, 33025, b) == 65792 &&
       q38fx_mirror_long_cap(&c, 1, top, 65792, b) == 65792 &&
       q38fx_mirror_long_cap(&c, 1, top, 65793, b) == top,
       "double the mirror only when the decode headroom runs out");
    tk(q38fx_mirror_long_cap(&c, 1, top, 32768, a - 1) == top &&
       q38fx_mirror_long_cap(&c, 1, top, 34000, b - 1) == top &&
       q38fx_mirror_long_cap(&c, 0, top, 34000, b) == top &&
       q38fx_mirror_long_cap(&c, 1, 45000, 34000, b) == 45000,
       "respect workspace, precision and the configured capacity");
}

static void test_l9_attn_plan_bucketing(void) {
    printf(" L9.2: q38fx_s1_attn_plan bucketing & 0-bit upper-bound invariants\n");
    Cfg c;
    memset(&c, 0, sizeof c);
    c.q_heads = 24; c.kv_heads = 2; c.head_dim = 256;
    c.idx_qheads = 4; c.idx_dim = 128; c.idx_ratio = 4; c.idx_budget = 2048;

    int am, anb, sgx, qt;
    unsetenv("COLI_CUDA_ATTN_DEC");
    unsetenv("COLI_CUDA_ATTN_DEC_SEL");
    unsetenv("COLI_CUDA_DECODE_EXACT");

    /* Short context (< 128): must select attn_mode=0 (cc_attn_k), sgx=0, qt=0 */
    q38fx_s1_attn_plan(&c, 1, 64, 4096, &am, &anb, &sgx, &qt);
    tk(am == 0 && anb == 0 && sgx == 0 && qt == 0, "pb=64 (<128) selects cc_attn_k (mode 0, no QSA scoring)");

    /* With two KV heads, all positions through 2048 use 32-position blocks. */
    int am0, anb0, sgx0, qt0;
    q38fx_s1_attn_plan(&c, 1, 512, 4096, &am0, &anb0, &sgx0, &qt0);
    int stable_p512 = (am0 == 1 && anb0 == 32 && sgx0 == 0 && qt0 == 0);
    for (int pb = 512; pb < 1024; pb++) {
        q38fx_s1_attn_plan(&c, 1, pb, 4096, &am, &anb, &sgx, &qt);
        if (am != am0 || anb != anb0 || sgx != sgx0 || qt != qt0) stable_p512 = 0;
    }
    tk(stable_p512, "p512-seq (pb=512..1023) reuses the 32-block graph");

    /* Check every possible prefix and list length, including the drop
     * from 64 blocks at 2048 keys to 33 at 2049 keys. */
    int covered = 1, high = 0;
    for (int keys = 1; keys <= c.idx_budget + c.idx_ratio - 1; keys++) {
        for (int grouped = 0; grouped <= 1; grouped++) {
            const int heads = grouped ? 4 * c.kv_heads : c.q_heads;
            int width = heads * ((keys + 31) / 32) <= 512 ? 32 : 64;
            while (width < 256 && heads * ((keys + width - 1) / width) > 1024) width *= 2;
            const int blocks = (keys + width - 1) / width;
            if (blocks > high) high = blocks;
        }
        if (keys < 128) continue;
        q38fx_s1_attn_plan(&c, 1, keys - 1, 4096, &am, &anb, &sgx, &qt);
        if (am != 1 || anb < high || anb - high >= 16) covered = 0;
    }
    tk(covered && high == 64, "graph covers every shorter list in both attention layouts");

    /* p32768 decode (pb=32768..33279, 512 tokens): ZERO recaptures across all 512 tokens! */
    const int nbmax_32k = 33792 / 4;
    q38fx_s1_attn_plan(&c, 1, 32768, nbmax_32k, &am0, &anb0, &sgx0, &qt0);
    int stable_32k = (am0 == 1 && anb0 == 64 && sgx0 == 288 && qt0 == 36);
    for (int pb = 32768; pb < 32768 + 512; pb++) {
        q38fx_s1_attn_plan(&c, 1, pb, nbmax_32k, &am, &anb, &sgx, &qt);
        if (am != am0 || anb != anb0 || sgx != sgx0 || qt != qt0) stable_32k = 0;
        const int mb = (pb + 1) / 4;
        if (sgx * 32 < mb) stable_32k = 0;
        if (qt * 256 < mb) stable_32k = 0;
    }
    tk(stable_32k, "p32768 (pb=32768..33279) reuses the 64-block graph and 36 QSA tiles");

    /* The three-kernel selector is only available for one row. */
    q38fx_s1_attn_plan(&c, 4, 32768, nbmax_32k, &am, &anb, &sgx, &qt);
    tk(am == 1 && anb == 64 && sgx == 288 && qt == 0, "S=4 verify at 32K keeps 64 blocks and disables qsa3");

    /* Negative: COLI_CUDA_ATTN_DEC=0 must force attn_mode=0 even at 32K */
    setenv("COLI_CUDA_ATTN_DEC", "0", 1);
    q38fx_s1_attn_plan(&c, 1, 32768, nbmax_32k, &am, &anb, &sgx, &qt);
    tk(am == 0 && anb == 0, "negative: COLI_CUDA_ATTN_DEC=0 forces attn_mode=0");
    unsetenv("COLI_CUDA_ATTN_DEC");

    /* Negative: COLI_CUDA_DECODE_EXACT=0 disables qsa3_tiles */
    setenv("COLI_CUDA_DECODE_EXACT", "0", 1);
    q38fx_s1_attn_plan(&c, 1, 32768, nbmax_32k, &am, &anb, &sgx, &qt);
    tk(qt == 0 && am == 1 && anb == 64, "negative: COLI_CUDA_DECODE_EXACT=0 disables qsa3_tiles");
    unsetenv("COLI_CUDA_DECODE_EXACT");
}

static void test_l9_graph_invalidation(void) {
    printf(" L9.3: LRU-%d graph cache invalidation\n", Q38FX_GRAPH_SLOTS);
    ColiCudaChainOps saved = fake_chain_table;
    fake_chain_table.size = offsetof(ColiCudaChainOps, dnrec_z);
    tk(!cc_dnrec_z_ready(), "an older backend runs the DeltaNet projection in sequence");
    fake_chain_table.size = offsetof(ColiCudaChainOps, moe_sum_full);
    tk(cc_moe_sum_full(NULL, NULL, 0, NULL, NULL, 1) == -1, "an older backend keeps the table sum");
    fake_chain_table.size = sizeof(ColiCudaChainOps);
    fake_chain_table.graph_begin = fake_graph_begin;
    fake_chain_table.graph_end = fake_graph_end;
    fake_chain_table.graph_launch = fake_graph_launch;
    fake_chain_table.graph_free = fake_graph_free;
    Q38FlashChain ch;
    memset(&ch, 0, sizeof ch);
    g_free_count = 0;
    q38fx_graph_invalidate(&ch);
    tk(g_free_count == 0 && ch.gr_inval == 0, "empty invalidation is a no-op (gr_inval stays 0)");
    for (int k = 0; k < 5 && k < Q38FX_GRAPH_SLOTS; k++) {
        ch.gr_slots[k].used = 1;
        ch.gr_slots[k].lru = (uint64_t)(k + 1);
        ch.gr_slots[k].exec = (void *)(uintptr_t)(0x1000u + (uintptr_t)k * 16u);
    }
    q38fx_graph_invalidate(&ch);
    int all_cleared = 1;
    for (int k = 0; k < Q38FX_GRAPH_SLOTS; k++)
        if (ch.gr_slots[k].used || ch.gr_slots[k].exec) all_cleared = 0;
    tk(g_free_count == 5 && ch.gr_inval == 1 && all_cleared,
       "populated invalidation frees all 5 graphs, clears all slots, increments gr_inval");
    Q38Prior prior = {0};
    CcBuf *base = NULL;
    ch.placement.prior = &prior;
    ch.ar_view = (CcBuf *)(uintptr_t)0x4000u;
    ch.kc_base = &base;
    ch.base_kv_cap = Q38FX_KV_BASE_CAP;
    for (int k = 0; k < 2; k++) {
        ch.gr_slots[k].used = 1;
        ch.gr_slots[k].key.cap = k ? 32768 : ch.base_kv_cap;
        ch.gr_slots[k].exec = (void *)(uintptr_t)(0x3000u + (uintptr_t)k * 16u);
    }
    q38fx_graph_switch(&ch);
    tk(ch.gr_slots[0].used && ch.gr_slots[0].exec && !ch.gr_slots[1].used && !ch.gr_slots[1].exec &&
       g_free_count == 6 && ch.gr_inval == 2, "changing a KV loan preserves only graphs for the live base allocation");
    q38fx_graph_switch(&ch);
    tk(ch.gr_slots[0].used && ch.gr_slots[0].exec && g_free_count == 6 && ch.gr_inval == 2,
       "returning the loan does not destroy a surviving graph");
    ch.placement.prior = NULL;
    q38fx_graph_switch(&ch);
    tk(!ch.gr_slots[0].exec && g_free_count == 7 && ch.gr_inval == 3,
       "a non-profiled chain still drops the entire graph cache");
    const size_t unit = (size_t)1 << 20;
    const size_t saved_free = fake_free_bytes;
    ch.q38_auto = 1;
    fake_free_bytes = 80 * unit;
    q38fx_graph_learn(&ch, 112 * unit);
    q38fx_graph_learn(&ch, 96 * unit);
    q38fx_graph_learn(&ch, 0);
    tk(ch.gr_capture_bytes == 32 * unit, "largest observed allocation survives smaller and unavailable samples");
    for (int k = 0; k < 4; k++) {
        ch.gr_slots[k].used = 1;
        ch.gr_slots[k].exec = (void *)(uintptr_t)(0x5000u + k * 16u);
        ch.gr_slots[k].lru = k == 1 ? 1 : k + 5;
    }
    g_graph_bytes = 16 * unit;
    tk(q38fx_graph_prepare(&ch, 4) == 96 * unit && g_free_count == 8 &&
       g_freed[7] == (void *)(uintptr_t)0x5010u && q38fx_graph_victim(&ch, 4, 1) == 1,
       "a full cache frees the oldest entry before instantiating the new graph");
    tk(q38fx_graph_prepare(&ch, 4) == 96 * unit && g_free_count == 8,
       "a free slot and sufficient memory preserve the other graphs");
    fake_free_bytes = 72 * unit;
    tk(q38fx_graph_prepare(&ch, 4) == 72 * unit && g_free_count == 8,
       "exactly enough space for the largest graph plus the capture margin preserves all entries");
    fake_free_bytes = 44 * unit;
    tk(q38fx_graph_prepare(&ch, 4) == 76 * unit && g_free_count == 10 &&
       ch.gr_slots[3].used && !ch.gr_slots[0].exec && !ch.gr_slots[2].exec,
       "memory pressure frees only enough old entries for the next graph");
    ch.gr_slots[0].exec = (void *)(uintptr_t)0x6000u;
    ch.gr_slots[0].used = 1;
    ch.gr_slots[0].lru = 20;
    g_graph_bytes = fake_free_bytes = 0;
    tk(q38fx_graph_prepare(&ch, 2) == 0 && g_free_count == 11 && ch.gr_slots[0].exec &&
       !ch.gr_slots[3].exec, "deferred frees stop reclamation even after reducing the slot limit");
    tk(ch.gr_cached_slots == 2 && q38fx_graph_prepare(&ch, 2) == 0 &&
       g_free_count == 11 && ch.gr_slots[0].exec,
       "driver-retained storage lets the cache refill under persistent pressure");
    ch.gr_slots[1].exec = (void *)(uintptr_t)0x7000u;
    ch.gr_slots[1].used = 1;
    ch.gr_slots[1].lru = 21;
    tk(q38fx_graph_prepare(&ch, 2) == 0 && g_free_count == 12 &&
       !ch.gr_slots[0].exec && ch.gr_slots[1].exec,
       "a full cache with deferred reclamation evicts just one old graph");
    tk(q38fx_graph_prepare(&ch, 4) == 0 && g_free_count == 12 && ch.gr_slots[1].exec,
       "a higher slot limit preserves the refill hint");
    ch.gr_slots[0].exec = (void *)(uintptr_t)0x8000u;
    ch.gr_slots[0].used = 1;
    ch.gr_slots[0].lru = 22;
    tk(q38fx_graph_prepare(&ch, 4) == 0 && g_free_count == 13 &&
       ch.gr_slots[0].exec && !ch.gr_slots[1].exec,
       "under pressure refilling stops at the previously observed count");
    q38fx_graph_invalidate(&ch);
    tk(q38fx_graph_victim(&ch, Q38FX_GRAPH_SLOTS, 0) == -1, "empty cache has no live victim");
    fake_free_bytes = saved_free;
    fake_chain_table = saved;
}

static void test_l9_replies(void) {
    Q38Replies r = {0};
    Q38Lookup q = {0};
    int out[5] = {0};
    const int past[] = {7, 9, 2, 1, 5, 6}, other[] = {8, 3, 5, 6, 4};
    const int prompt[] = {9, 2, 1}, boundary[] = {5, 6, 8};
    tk(q38_reply_lookup(&r, prompt, 3, 5, out, &q, 0) == 0, "no earlier reply");
    q38_reply_append(&r, past, 6);
    q38_reply_append(&r, other, 5);
    int n = q38_reply_lookup(&r, prompt, 3, 5, out, &q, 0);
    tk(n == 2 && out[0] == 5 && out[1] == 6 && q.length == 3 && q.agree[1] == 1,
       "previous continuation ends at a reply boundary");
    q = (Q38Lookup){0};
    tk(!q38_reply_lookup(&r, boundary, 3, 5, out, &q, 0), "match cannot span replies");
    q = (Q38Lookup){.length=3, .occurrences=2};
    out[0] = 4;
    tk(q38_reply_lookup(&r, prompt, 3, 5, out, &q, 1) == 1 && out[0] == 4 && q.occurrences == 2,
       "keep prompt for short ties");
    const int newer[] = {7, 9, 2, 1, 5, 8};
    q38_reply_append(&r, newer, 6);
    q = (Q38Lookup){.length=4, .occurrences=1};
    n = q38_reply_lookup(&r, past, 4, 5, out, &q, 1);
    tk(n == 2 && out[0] == 5 && out[1] == 8 && q.length == 4 &&
       q.occurrences == 2 && q.agree[0] == 2 && q.agree[1] == 1, "long tie uses latest reply");
    q = (Q38Lookup){0};
    tk(q38_reply_lookup(&r, prompt, 3, 1, out, &q, 0) == 1 && out[0] == 5, "respect remaining window");
    r.tail[0] = 7; r.tail[1] = 9; r.reply_tail_n = 2;
    tk(q38_reply_same_tail(&r, past, 2) && !q38_reply_same_tail(&r, past, 1) &&
       !q38_reply_same_tail(&r, other, 2) && !q38_reply_same_tail(&r, past, 9), "prompt tail identity");
    int ids[Q38_REPLY_KEEP+3];
    for (int i = 0; i < Q38_REPLY_KEEP+3; ++i) ids[i] = i;
    q38_reply_append(&r, ids, Q38_REPLY_KEEP+3);
    tk(r.used == Q38_REPLY_KEEP && r.data[0] == 4 && r.data[r.used-1] < 0, "bounded reply history");
    q38_reply_append(&r, past, 6);
    tk(r.used == Q38_REPLY_KEEP && r.data[0] == 11 && r.data[r.used-8] < 0, "oldest IDs leave first");
    g_q38_prefix.replies = r;
    q38_prefix_cache_invalidate();
    tk(!g_q38_prefix.replies.used && !q38_reply_same_tail(&g_q38_prefix.replies, past, 2),
       "prefix invalidation clears reply history");
}

static void test_l9_lookup(void) {
    printf(" L9: causal suffix lookup, agreement and gate\n");
    Q38Lookup q;
    int out[5] = {0};
    const int history[] = {7, 8, 1, 2, 9, 7, 8, 1, 3, 5, 7, 8};
    int n = q38_lookup_suffix(history, 12, 3, out, &q);
    tk(n == 3 && q.length == 2 && q.occurrences == 2 && out[0] == 1 && out[1] == 3 && out[2] == 5,
       "most recent occurrence provides the continuation");
    tk(q.agree[0] == 2 && q.agree[1] == 1 && q.agree[2] == 1, "prefix support stops at each disagreement");
    const int repeat[] = {1, 1, 1};
    tk(q38_lookup_suffix(repeat, 3, 5, out, &q) == 1 && out[0] == 1 && q.occurrences == 1, "never read a future token");
    tk(!q38_lookup_suffix(repeat, 2, 5, out, &q) && !q.occurrences, "no earlier bigram");
    tk(!q38_lookup_suffix(repeat, 3, SPEC_MAX_DRAFTS + 1, out, &q), "limit to the gate's capacity");
    int h[160], ref[5];
    unsigned seed = 41;
    int ok = 1, positive = 0;
    SpecGate gate;
    spec_gate_init(&gate, 0);
    gate.det = 2;
    spec_gate_forward(&gate, 1, .014);
    spec_gate_det_bytes(&gate, 1, 63e6);
    gate.det_graphs = 0;
    gate.det_capture_ms = 1000.;
    q38_lookup_suffix(history, 12, 3, out, &q);
    tk(!q38_lookup_pick(&gate, 3, &q, NULL), "do not propose a costly uncached verification");
    gate.det_capture_ms = 24.;
    gate.det_graphs = (1u << 7) - 1;
    for (int pass = 0; pass < 80; ++pass) {
        for (int j = 0; j < 160; ++j) {
            seed = 1664525u * seed + 1013904223u;
            h[j] = (int)(seed % (1u + pass % 17));
            if (j >= 51 && pass % 3 == 2 && j % 19 < 16) h[j] = h[j - 51];
        }
        for (int j = 0; j <= 160; ++j) {
            int m = 0, want = 1 + j % 5;
            const int a = spec_lookup_ex(h, j, 2, 24, want, ref, &m);
            n = q38_lookup_suffix(h, j, want, out, &q);
            if (a != n || m != q.length || memcmp(ref, out, n * sizeof(int))) ok = 0;
            if (!n) continue;
            int last = q.occurrences;
            for (int k = 0; k < n; ++k) {
                if (q.agree[k] < 1 || q.agree[k] > last) ok = 0;
                last = q.agree[k];
            }
            double value = 0;
            const int use = q38_lookup_pick(&gate, n, &q, &value);
            if (use < 0 || use > n || !isfinite(value) || value < 1.) ok = 0;
            positive += use > 0;
        }
    }
    tk(ok && positive, "reference suffixes and bounded draft decisions across 12880 histories");
    gate.since_plain = SPEC_REFRESH;
    q38_lookup_suffix(history, 12, 3, out, &q);
    tk(q38_lookup_pick(&gate, 3, &q, NULL) == 0, "plain refresh takes precedence");
}

static void test_mapped_prompt_rows(void) {
    const int plan = g_q38fx_rows_plan, compact = g_q38fx_compact;
    const size_t stage = g_q38fx_mapped_stage;
    g_q38fx_rows_plan = g_q38fx_compact = 0;
    g_q38fx_mapped_stage = 0;
    unsetenv("COLI_CUDA_CHAIN_ROWS");
    unsetenv("Q38_ROWS_SHORT");
    tk(!q38fx_mapped_row_limit(108, 100, 8) &&
       !q38fx_mapped_row_limit(0, 100, 8) &&
       q38fx_mapped_row_limit(107, 100, 8) == 1024,
       "a mapped window respects the common cap only when short of expert space");
    g_q38fx_rows_plan = q38fx_mapped_row_limit(107, 100, 8);
    tk(q38fx_rows_env() == 1024, "a mapped window can use a smaller prompt inside its existing reserve");
    const int scratch = g_q38fx_mapped_scratch;
    g_q38fx_mapped_scratch = 2048;
    tk(q38fx_storage_rows() == 2048 && q38fx_rows_env() == 1024,
       "the decode stage retains all allocated rows without changing the recurrent chunk");
    setenv("COLI_CUDA_CHAIN_ROWS", "512", 1);
    tk(q38fx_storage_rows() == 512, "a manual row count does not take the mapped workspace");
    unsetenv("COLI_CUDA_CHAIN_ROWS");
    g_q38fx_compact = 1;
    tk(q38fx_storage_rows() == 256, "a compact load cannot see a prior full workspace");
    g_q38fx_compact = 0;
    g_q38fx_mapped_scratch = 0;
    tk(q38fx_storage_rows() == 1024, "an ordinary small plan cannot enlarge its allocation");
    g_q38fx_mapped_scratch = scratch;
    g_q38fx_rows_plan = 0;
    setenv("Q38_ROWS_SHORT", "0", 1);
    tk(!q38fx_mapped_row_limit(107, 100, 8), "the caller can keep the card default");
    setenv("Q38_ROWS_SHORT", "4096", 1);
    tk(!q38fx_mapped_row_limit(107, 100, 8), "the shared cap never increases the reservation");
    setenv("Q38_ROWS_SHORT", "768", 1);
    tk(q38fx_mapped_row_limit(107, 100, 8) == 768, "a lower explicit short-card cap is honored");
    setenv("COLI_CUDA_CHAIN_ROWS", "1536", 1);
    tk(!q38fx_mapped_row_limit(107, 100, 8), "an explicit row count keeps precedence");
    unsetenv("COLI_CUDA_CHAIN_ROWS");
    g_q38fx_mapped_stage = 64u << 20;
    tk(!q38fx_mapped_row_limit(107, 100, 8), "a reduced staging bank keeps its own geometry");
    g_q38fx_mapped_stage = 0;
    g_q38fx_compact = 1;
    setenv("Q38_ROWS_SHORT", "128", 1);
    tk(!q38fx_mapped_row_limit(107, 100, 8) && q38fx_rows_env() == 256,
       "compact prefill remains at its existing row count");
    unsetenv("Q38_ROWS_SHORT");
    g_q38fx_rows_plan = plan;
    g_q38fx_compact = compact;
    g_q38fx_mapped_stage = stage;
}

static void test_l9_history_index(void) {
    char **saved = g_tok;
    const int saved_n = g_tok_n;
    char *tokens[] = {" ", " Root", "#Root", "Part", ".Next", " Rxx t", " Roat", "X", "ç", "."};
    g_tok = tokens;
    g_tok_n = (int)(sizeof tokens / sizeof *tokens);
    Q38Spec sp = {0};
    sp.lookup = 1;
    Q38HistoryIndex *index = &sp.history_index;
    tk(q38_history_key(1, g_tok_n) == q38_history_key(2, g_tok_n) &&
       q38_history_key(1, g_tok_n) == q38_history_key(6, g_tok_n),
       "equal identifier bodies and a deliberate hash collision share a bucket");
    const int stream[] = {0, 1, 3, 4, 0, 2, 3, 4, 9, 6, 7, 0, 8, 5, 0, 2, 3, 4};
    int ok = 1, found = 0;
    for (int pos = 0; pos < 16500; ++pos) {
        q38_spec_hist_push(&sp, stream[pos % (sizeof stream / sizeof *stream)], pos);
        if (pos < 1020 || (pos > 1080 && pos < 16375)) continue;
        const int n = sp.hist_n;
        const int *links = q38_history_links(index, sp.hist, n, sp.hist_cap, g_tok_n);
        if ((n >= 1024) != (links != NULL)) ok = 0;
        for (int want = 1; want <= SPEC_MAX_DRAFTS; ++want) {
            int a[SPEC_MAX_DRAFTS], b[SPEC_MAX_DRAFTS];
            Q38Lookup x, y;
            int u = q38_lookup_suffix(sp.hist, n, want, a, &x);
            int v = q38_lookup_suffix_from(sp.hist, n, want, b, &y, links);
            if (u != v || memcmp(a, b, u * sizeof(int)) || x.length != y.length ||
                x.occurrences != y.occurrences || memcmp(x.agree, y.agree, sizeof x.agree)) ok = 0;
            u = q38_lex_hint_from(sp.hist, n, a, want, g_tok_n, NULL);
            v = q38_lex_hint_from(sp.hist, n, b, want, g_tok_n, links);
            if (u != v || memcmp(a, b, u * sizeof(int))) ok = 0;
            found += v > 0;
        }
    }
    tk(ok && found, "the reverse index preserves ordered suffix votes and lexical matches across window boundaries");
    q38_spec_hist_push(&sp, 7, 1111);
    tk(!index->count, "rewinding committed history invalidates the index");
    const int *links = q38_history_links(index, sp.hist, sp.hist_n, sp.hist_cap, g_tok_n);
    tk(links && links[1111] == 1108, "a rebuilt index cannot see the previous continuation");
    tk(!q38_history_links(index, sp.hist, sp.hist_n, 1, g_tok_n), "unavailable storage selects the full scan");
    q38_spec_free(&sp);
    tk(!index->data && !index->count && !index->capacity, "the history index ends with its request");
    g_tok = saved;
    g_tok_n = saved_n;
}

static void test_answer_tap(void) {
    Model m = {0};
    Q38CChain general = {0};
    static Q38FlashChain flash;
    const int cuda = g_cuda_chain, echo = g_echo_k;
    g_cuda_chain = 1;
    g_echo_k = 0;
    unsetenv("COLI_Q38_PIN_SNAP");
    m.cchain = &general;
    general.ok = 1;
    tk(!q38_can_tap_answer(&m, 3), "the general chain has no mid-forward answer snapshot");
    general.kpg = 1;
    tk(!q38_can_tap_answer(&m, 3), "a paged mirror does not add the Flash answer tap");
    m.cchain = NULL;
    m.flash_chain = &flash;
    tk(q38_can_tap_answer(&m, 3) && q38_can_tap_answer(&m, 8) &&
       !q38_can_tap_answer(&m, 9), "Flash can tap a short answer suffix");
    m.mtp = 1;
    tk(!q38_can_tap_answer(&m, 3), "no answer tap with MTP");
    m.mtp = 0;
    g_echo_k = 1;
    tk(!q38_can_tap_answer(&m, 3), "no answer tap with prompt logprobs");
    g_echo_k = echo;
    g_cuda_chain = cuda;
}

static void test_prompt_rows(void) {
    unsetenv("Q38_ROWS_SHORT");
    unsetenv("COLI_CUDA_CHAIN_ROWS");
    tk(!q38_prompt_row_limit(0, 100, 8) && !q38_prompt_row_limit(64, 0, 8) &&
       !q38_prompt_row_limit(108, 100, 8) && q38_prompt_row_limit(107, 100, 8) == 1024 &&
       q38_prompt_row_limit(7, 100, 8) == 1024,
       "the shared prompt limit starts when the full expert set no longer fits");
    setenv("Q38_ROWS_SHORT", "0", 1);
    tk(!q38_prompt_row_limit(107, 100, 8), "the short-card limit can be disabled");
    setenv("Q38_ROWS_SHORT", "768", 1);
    g_q38fx_rows_plan = q38_prompt_row_limit(107, 100, 8);
    tk(q38fx_rows_env() == 768, "Flash reads the row count that the tier reserved");
    g_q38fx_compact = 1;
    tk(q38fx_rows_env() == Q38FX_SHORT_ROWS, "compact storage keeps its smaller row count");
    setenv("COLI_CUDA_CHAIN_ROWS", "1536", 1);
    tk(q38fx_rows_env() == 1536, "explicit rows take precedence");
    unsetenv("COLI_CUDA_CHAIN_ROWS");
    unsetenv("Q38_ROWS_SHORT");
    g_q38fx_compact = g_q38fx_rows_plan = 0;
    tk(q38fx_rows_env() == 2048, "a fresh unconstrained load uses full chunks");
}

static void test_paged_pin_chunks(void) {
    Model m = {0};
    Q38CChain ch = {0};
    const int saved = g_q38cc_paged_small;
    m.cchain = &ch;
    ch.ok = 1;
    g_q38cc_paged_small = 1;
    unsetenv("COLI_CUDA_CHAIN_ROWS");
    tk(!q38_pin_chunk_rows(&m), "the ordinary non-paged chain keeps its snapshot policy");
    ch.kpg = 1;
    const int rows = q38_pin_chunk_rows(&m);
    tk(rows == Q38CC_SMALL_ROWS && q38_pin_chunk_end(0, 172, rows, 8192) == 0 &&
       q38_pin_chunk_end(0, 1577, rows, 8192) == 1536 &&
       q38_pin_chunk_end(1536, 1743, rows, 8192) == 1536 &&
       q38_pin_chunk_end(1536, 2202, rows, 8192) == 2048,
       "paged pins resume at whole chunks, including a short turn in the same chunk");
    setenv("COLI_CUDA_CHAIN_ROWS", "512", 1);
    tk(q38_pin_chunk_rows(&m) == 512, "the paged pin follows the caller's row override");
    unsetenv("COLI_CUDA_CHAIN_ROWS");
    ch.failed = 1;
    tk(!q38_pin_chunk_rows(&m), "a failed paged chain cannot choose a chunk size");
    ch.failed = 0;
    m.mtp = 1;
    tk(!q38_pin_chunk_rows(&m), "MTP keeps its own snapshot policy");
    g_q38cc_paged_small = saved;
}

static void test_pin_chunks(void) {
    tk(q38_pin_chunk_end(0, -1, 1024, 8192) == 0 &&
       q38_pin_chunk_end(0, 172, 1024, 8192) == 0 &&
       q38_pin_chunk_end(0, 1023, 1024, 8192) == 0,
       "no partial recurrent chunk is saved as a reusable pin");
    tk(q38_pin_chunk_end(0, 1024, 1024, 8192) == 1024 &&
       q38_pin_chunk_end(0, 1577, 1024, 8192) == 1024 &&
       q38_pin_chunk_end(1024, 1743, 1024, 8192) == 1024 &&
       q38_pin_chunk_end(1024, 2202, 1024, 8192) == 2048,
       "short turns keep the previous full chunk until a new one completes");
    tk(q38_pin_chunk_end(2048, 5394, 2048, 32768) == 4096 &&
       q38_pin_chunk_end(317, 3390, 1024, 8192) == 3389 &&
       q38_pin_chunk_end(0, 4095, 1024, 1500) == 3000,
       "a restored pin and an explicit segment define the next chunk boundary");
}

int main(void) {
    printf("test_l9_graph_fusions\n");
    test_l9_structs_and_env();
    test_l9_mirror_steps();
    test_answer_tap();
    test_l9_attn_plan_bucketing();
    test_prompt_rows();
    test_pin_chunks();
    test_paged_pin_chunks();
    test_l9_graph_invalidation();
    test_l9_lookup();
    test_mapped_prompt_rows();
    test_l9_history_index();
    test_l9_replies();
    printf("%s (%d failures)\n", t_fails ? "FAIL" : "PASS", t_fails);
    return t_fails ? 1 : 0;
}
