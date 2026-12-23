/* q38_flash_prefill.h -- Long prompts in qwen38_flash_cuda.h.
 *
 * q38fx_forward_lm reuses a layer's weights across chunks. The two-lane
 * path at the end overlaps work on successive chunks. In either case
 * each layer must see the rows of a conversation in order. */

/* ---- a long prompt layer by layer (qwen38_chain.h's q38c_forward_lm, on CUDA) ----------
 * A prompt of more chunks than one staged every layer's host pool experts once a chunk.
 * Where every layer runs its experts in the frame (no hybrid layer) and a chunk stages them,
 * the prompt runs layer by layer: each layer's chunks in order, twice (the attention or
 * DeltaNet of every chunk, then the experts of every chunk), its experts' copy waited for at
 * the second pass's first chunk and the next staged layer's copy started after its last, so
 * that copy runs beside the next layer's whole first pass; every row's
 * streams on the device between layers (hyper_all), each layer's chunk a frame waited for
 * (the host's tables it writes and its K/V rows down are a chunk's, each chunk the bits it
 * gets chunk by chunk). The promotions' heat counts each layer's chunks as they run, and their
 * picks run at the end, one a chunk from each layer's last chunk's routes, as chunk by chunk
 * they ran after each chunk: without them the decode after a 4220-token prompt (Qwen3.8-Flash-
 * Next IQ2_XS, an RTX PRO 4000) ran at 63.3 tok/s against 69.2 chunk by chunk, with them at
 * 67.6 and 68.2 against 66.2 and 67.5. A caller that wants the rows' final streams (an MTP
 * head's prefill: want_streams) gets them as the chunk path gives them, each chunk's after the
 * last layer; such a prompt ran chunk by chunk, every chunk staging every layer again: 56 GB
 * over the bus for that prompt with its MTP head, 19 GB layer by layer.
 * COLI_CUDA_CHAIN_LAYERWISE: 0 chunk by chunk. */
/* layer i's routed experts for one chunk of a prompt run layer by layer: wait for the layer's
 * copy at its first chunk (first), start the next staged layer's after its last (last) */
static int q38fx_dm_layer_lm(Q38FlashChain *ch, Model *m, Layer *l, int i, int n, int first, int last, CcBuf *ids_dst, size_t ids_off) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk, io = i * ch->rows * K;
    CcBuf *tab = ch->lm_tail_stg ? ch->dm_tab : ch->dm_tabb;
    int stg = ch->lm_tail_stg ? 0 : (ch->dm_frn[i] > 0);
    const int fifo = stg && ch->dm_fifo_built && cc_fetch_stage_ready();
    CcRoute rp = {n, E, K, 0, 0, E, 0, 0, io, K, io, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
    CcMoe mp = {n, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 1, i * E, 0, H, io, K, io, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
    if (ch->dm_fmt >= 100) q38_gg_moe_formats(i, &mp);
    int ok = cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) && cc_route(ch->lg, NULL, ch->dm_ids, ch->dm_w, &rp) &&
             cc_copy(ids_dst, ids_off, ch->dm_ids, io, (size_t)n * K) && cc_copy(ch->dm_wd, io, ch->dm_w, io, (size_t)n * K);
    ok = ok && q38fx_shared(ch, m, l, i, n);
    if (ok && fifo) {
        const int p = ch->dm_staged_ord[i] & 1, gu_b = 2 * p, d_b = 2 * p + 1;
        ok = (!first || (cc_fetch_wait_at(gu_b) && cc_fetch_wait_at(d_b))) &&
             cc_moe(tab, ch->mixed, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &mp);
        if (ok && last) ok = cc_fetch_done_at(gu_b) && cc_fetch_done_at(d_b) && q38fx_stage_from_ex(ch, m, i + 1, d_b);
    } else {
        ok = ok && (!stg || !first || cc_fetch_wait()) &&
             cc_moe(tab, ch->mixed, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, NULL, &mp);
        if (ok && stg && last) ok = cc_fetch_done() && q38fx_stage_from(ch, m, i + 1);
    }
    CcMoe ms = mp; ms.parts = 2; ms.h_off = -1;
    ok = ok && cc_moe(tab, NULL, ch->dm_ids, ch->dm_w, ch->dm_hid, ch->dm_y, ch->dm_hy, &ms);
    ch->dm_steps++;
    return ok;
}
/* COLI_CUDA_CHAIN_PROMPT_HYBRID (on): a prompt chunk's hybrid layer (experts neither the card nor the
 * host pool holds: a RAM cap) as a decode step's: the card computes its residents, the host only the
 * rest, grouped by expert over the chunk (q38fx_dm_serve, q38_moe_decode_grouped with the card's
 * routes), each read once a chunk. 0: the host computes every expert of such a layer (q38_moe_ex), the
 * card's residents read from the file again, in groups of the RAM cache's cap / top-k rows:
 * Qwen3.8-Flash-Next UD-IQ2_XS under a 32 GB cap read 157 GB for a 9870-token prompt. */
static int q38fx_prompt_hybrid(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_PROMPT_HYBRID"); on = !(e && *e == '0'); }
    return on;
}
/* COLI_CUDA_CHAIN_MOE_GROUP=0: a long prompt's routed experts a chunk at a time */
static int q38fx_moe_group_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_MOE_GROUP"); on = !(e && *e == '0'); }
    return on;
}
/* Target for dynamic dm_hid growth, never a reservation. Only a
 * profiled, loanable arena tries the full long group automatically. */
static int q38fx_moe_group_max_for(const Q38FlashChain *ch) {
    const char *e = getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX");
    if (e && *e) { int v = atoi(e); return v < 0 ? 0 : v; }
    if (!ch || !ch->ar_view) return 8192;
    if (ch->ar_input_rows) return ch->ar_input_rows;
    if (ch->wide_group) return ch->wide_group;
    return ch->q38_auto && ch->placement.prior && !ch->mtp_on ? 32768 : 16384;
}
static int q38fx_moe_group_max(void) { return q38fx_moe_group_max_for(NULL); }
/* the outputs of down a slice G rows' routed experts take in a chunk's scratch (dm_hid): the gate's
 * and up's outputs of every slot, then down's for the slice (cc_moe_cols), a multiple of 128; 0 none */
static int q38fx_group_cols(const Q38FlashChain *ch, const Model *m, int G) {
    const Cfg *c = &m->c;
    const size_t A = (size_t)G * c->topk, cap = cc_bytes(ch->dm_hid) / 4, ints = cc_moe_hid_floats(G, c->topk, 0, 0, c->experts);
    if (!A || ints >= cap || (cap - ints) / A <= (size_t)c->inter) return 0;
    size_t cols = ((cap - ints) / A - (size_t)c->inter) / 128 * 128;
    const size_t all = ((size_t)c->hidden + 127) / 128 * 128;
    return (int)(cols < all ? cols : all);
}
/* The rows from c0 (a chunk's start) to end whose routed experts run in one call: whole chunks, as many
 * as leave a slice of 512 of down's outputs (all of them where hidden is smaller) in dm_hid, their
 * buffers reserved; 0: this chunk alone. A chunk's tiles decode each expert's weights for its rows: a
 * 4180-token prompt's chunks of 2048, 2048 and 84 rows decoded a layer's experts three times
 * (Qwen3.8's 512 experts of 2560 x 640 in Q2_0, test_cuda_bd's BENCH_MOE on an RTX PRO 4000: 9.4,
 * 9.4 and 4.4 ms, against 11.7 ms for the 4180 rows in one call) */
static int q38fx_moe_group_rows_min(Q38FlashChain *ch, Model *m, int c0, int end, int rows, int min_cols) {
    Cfg *c = &m->c; int H = c->hidden, C = c->hc_count, K = c->topk;
    if (!q38fx_moe_group_on() || !cc_moe_cols_ready() || end - c0 <= rows || ch->dm_fmt < 100) return 0;
    if (ch->ar_min_cols && min_cols > ch->ar_min_cols) min_cols = ch->ar_min_cols;
    const int want = H < min_cols ? (H + 127) / 128 * 128 : min_cols;
    const int gmax = q38fx_moe_group_max_for(ch);
    if (gmax > rows && !ch->ar_scratch_active && !ch->ar_min_cols) {
        const int want_g = end - c0 < gmax ? end - c0 : gmax;
        const int all_cols = (H + 127) / 128 * 128;
        const int try_cols[2] = { want_g <= 4096 ? all_cols : (all_cols < 896 ? all_cols : 896), want };
        size_t fr = 0, tot = 0;
        if (want_g > rows && q38fx_group_cols(ch, m, want_g) < try_cols[0] && coli_cuda_mem_info(ch->dev, &fr, &tot)) {
            const size_t mg_b = (size_t)want_g * (size_t)(2 * H + C + 2 * K) * 4;
            for (int ti = 0; ti < 2; ti++) {
                if (q38fx_group_cols(ch, m, want_g) >= try_cols[ti]) break;
                const size_t need_b = cc_moe_hid_floats(want_g, K, try_cols[ti], c->inter, c->experts) * 4;
                if (need_b > cc_bytes(ch->dm_hid) && fr >= need_b + mg_b + ((size_t)192 << 20)) {
                    if (cc_reserve(&ch->dm_hid, need_b, CC_DEV)) {
                        q38fx_graph_invalidate(ch);
                        break;
                    }
                }
            }
        }
    }
    const int total_chunks = (end - c0 + rows - 1) / rows;
    int k_max = 0;
    for (int k = total_chunks; k >= 2; k--) {
        const int G = end - c0 < k * rows ? end - c0 : k * rows;
        if (gmax >= 2 * rows && G > gmax) continue;
        if (q38fx_group_cols(ch, m, G) < want) continue;
        k_max = k;
        break;
    }
    if (k_max < 2) return 0;
    /* Divide the chunks evenly. A trailing group of one has no next
     * chunk to overlap with a copy. If one must run alone, run it first
     * so the last group can still share its weights. */
    const int ng = (total_chunks + k_max - 1) / k_max;
    const int k = total_chunks / ng;
    if (k < 2) return 0;
    const int G = end - c0 < k * rows ? end - c0 : k * rows;
    if (q38fx_group_cols(ch, m, G) < want) return 0;
    if (!cc_reserve(&ch->mg_x, (size_t)G * H * 4, CC_DEV) || !cc_reserve(&ch->mg_y, (size_t)G * H * 4, CC_DEV) ||
        !cc_reserve(&ch->mg_inj, (size_t)G * C * 4, CC_DEV) || !cc_reserve(&ch->mg_ids, (size_t)G * K * 4, CC_DEV) ||
        !cc_reserve(&ch->mg_w, (size_t)G * K * 4, CC_DEV)) return 0;
    return G;
}
static int q38fx_moe_group_rows(Q38FlashChain *ch, Model *m, int c0, int end, int rows) {
    return q38fx_moe_group_rows_min(ch, m, c0, end, rows, 512);
}
/* A partially staged layer rereads mapped expert weights for each tile.
 * Reuse the gate/up space for down when at least a fifth of the packed
 * weights would otherwise be served directly over the bus. A complete
 * layer keeps the overlapping FIFO, as does a separate down allocation. */
static int q38fx_mapped_pressure(const Q38FlashChain *ch, int layers, int experts) {
    if (!ch->dm_stage_size || !ch->pool_lst || !ch->dm_res) return 0;
    size_t staged = 0, mapped = 0;
    for (int i = 0; i < layers; ++i) {
        int count = 0;
        const uint8_t *r = ch->dm_res + (size_t)i * experts;
        for (int e = 0; e < experts; ++e) count += r[e] >= 2;
        if (!count) continue;
        const size_t stride = ch->pool_lst[i];
        if (!stride || stride > ch->dm_stage_size) return 0;
        const int cap = q38fx_stage_cap(ch, i);
        const int n = count < cap ? count : cap;
        staged += (size_t)n * stride;
        mapped += (size_t)(count - n) * stride;
    }
    return mapped && mapped >= staged / 4;
}
static int q38fx_phase_pressure(const Q38FlashChain *ch, int layers, int experts) {
    return ch->dm_fifo_built && !ch->dm_fifo_bytes && !ch->dm_stage_down &&
           q38fx_mapped_pressure(ch, layers, experts);
}
/* Keep the same split kernel for the whole segment. The ordinary group
 * planner can leave a single chunk at the front for odd chunk counts.
 * A pair and a shorter final group fit the same row buffers. */
static int q38fx_phase_width(int n, int rows, int group) {
    if (group <= rows || group > n) return 0;
    const int tail = n % group;
    if (tail && tail <= Q38FX_DM_ROWS && (rows <= Q38FX_DM_ROWS || group / rows < 2 || group % rows)) return 0;
    return group;
}
/* A decode-sized tail cannot run the two projection passes separately.
 * Move one whole chunk into that tail. The next group still fits and all
 * chunk boundaries used by the recurrent and attention passes stay put. */
static int q38fx_phase_take(int left, int rows, int group) {
    if (left <= group) return left;
    return left - group <= Q38FX_DM_ROWS ? group - rows : group;
}
static int q38fx_staged_group_allowed(const Q38FlashChain *ch, int n, int rows) {
    if (!ch->q38_auto || !ch->own || ch->mtp_on || ch->promo_partial || ch->placement.active ||
        n <= rows || !q38fx_fast_link(ch) || !cc_fetch_stage_ready() ||
        getenv("COLI_CUDA_CHAIN_ROUTEGATE") || getenv("COLI_CUDA_CHAIN_LM_TAIL") ||
        q38fx_routegate_r_env()) return 0;
    return 1;
}
static int q38fx_phase_allowed(const Q38FlashChain *ch, const Model *m, int n, int rows) {
    return q38fx_staged_group_allowed(ch, n, rows) &&
           q38fx_phase_pressure(ch, m->c.layers, m->c.experts) &&
           q38_cuda_option("COLI_CUDA_Q38_PHASE_STAGE", 1);
}
/* If the whole prompt is one pair, route before fetching a partial
 * layer. Longer prompts keep their overlapping multi-group schedule. */
static int q38fx_routed_pair(const Q38FlashChain *ch, const Model *m, int prompt, int n, int rows) {
    return n == prompt && rows == 2048 && n <= 2 * rows && ch->dm_stage && !ch->dm_stage_down &&
           ch->pool_n == Q38_KEYS && !ch->ar_output_rows && q38fx_staged_group_allowed(ch, n, rows) &&
           q38fx_mapped_pressure(ch, m->c.layers, m->c.experts);
}
/* Once there is a quarter tile per expert on average, two speculative
 * banks can leave too much of a layer mapped. Stage just the actual
 * routes in one bank. Small chunks still seed decode from the prior. */
static int q38fx_routed_chunk(const Q38FlashChain *ch, const Cfg *c, int n) {
    return ch->q38_auto && n > 0 && n <= 2048 && c->experts > 0 && c->topk > 0 &&
           (size_t)n * c->topk >= (size_t)16 * c->experts && ch->pool_n == Q38_KEYS &&
           !ch->promo_partial && !ch->mtp_on && !ch->dm_stage_down && q38fx_fast_link(ch) &&
           !q38fx_routegate_r_env() && !getenv("COLI_CUDA_CHAIN_ROUTEGATE") &&
           q38fx_mapped_pressure(ch, c->layers, c->experts);
}
/* Once the current turn has enough rows to occupy the smaller bank,
 * use its known routes for the whole stage. Keep the placement pass so
 * decode can retain the frequently selected experts from this turn. */
static int q38fx_turn_bank(const Q38FlashChain *ch, const Cfg *c, int n) {
    return ch->placement.active && ch->placement.turn_weight > 0.f && !ch->placement.fetch_only &&
           ch->q38_auto && ch->pool_n == Q38_KEYS && !ch->mtp_on && !ch->promo_partial &&
           !ch->dm_stage_down && ch->pool_stride && n > 0 && n <= 2048 &&
           (size_t)n >= ch->dm_stage_size / ch->pool_stride && q38fx_fast_link(ch) &&
           !q38fx_routegate_r_env() && !getenv("COLI_CUDA_CHAIN_ROUTEGATE") &&
           q38fx_mapped_pressure(ch, c->layers, c->experts);
}
/* A pinned split may have too few movable slots even for the two
 * residual chunks. A standalone pair can still route early when the
 * transfer bank covers the pair and the ordinary group planner fits. */
static int q38fx_standalone_pair(const Q38FlashChain *ch, int rows, int n) {
    return rows == 2048 && n > rows && n <= 2 * rows && !ch->fixed_table &&
           !ch->ar_scratch_active && !ch->dm_stage_saved && !ch->dm_stage_down &&
           !ch->verify_active && ch->dm_fifo_built && q38fx_full_stage_pair(ch) &&
           q38fx_split_fifo(ch, rows, 2 * rows) &&
           q38fx_staged_group_allowed(ch, n, rows) &&
           !getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") &&
           q38_cuda_option("COLI_CUDA_Q38_GROUP_FIT", 1);
}
/* A few unfilled slots do not require a separate projection pass.
 * The FIFO keeps valid host addresses for the remaining misses. */
static int q38fx_stream_output(const Q38FlashChain *ch) {
    return ch->dm_fifo_built && (ch->dm_fifo_bytes ||
           (!ch->fixed_batch && !ch->dm_stage_down && q38fx_full_stage_pair(ch)));
}
/* A multi-segment prompt keeps its residuals in hyper_all. The ordinary
 * chunk buffer can hold a whole group's routed outputs while the existing
 * per-window angle buffers serve attention. This leaves room for twice as
 * many input rows at the same activation budget. The down projection can
 * then use narrower slices without refetching the layer for each pair. */
static int q38fx_phase_output(Q38FlashChain *ch, const Model *m, int seg, int rows) {
    if (rows != 2048 || seg <= 2 * rows || seg > 4 * rows || seg % rows ||
        !ch->ar_pinned || ch->ar_scratch_active || ch->verify_active || ch->mg_y ||
        !ch->hyper || !cc_slice_ready() || !cc_moe_cols_ready() || !q38fx_moe_group_on() ||
        getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS") || getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") ||
        !q38_cuda_option("COLI_CUDA_Q38_GROUP_FIT", 1)) return 0;
    /* A complete FIFO needs only one pass. Borrowing the same output
     * lets the first pass route the entire group and overlap the next
     * layer's copies without growing the activation buffer. */
    const int full = ch->kv_shared && ch->pool_n < Q38_KEYS && !ch->dm_stage_down &&
                     q38fx_stream_output(ch) && q38fx_staged_group_allowed(ch, seg, rows);
    if (!full && !q38fx_phase_allowed(ch, m, seg, rows)) return 0;
    const size_t bytes = (size_t)seg * m->c.hidden * sizeof(float);
    const int cols = q38fx_group_cols(ch, m, seg);
    if (bytes > cc_bytes(ch->hyper) || cols < 128 || cols >= 512) return 0;
    ch->mg_y = cc_slice(ch->hyper, 0, bytes);
    if (full && ch->mg_y) ch->ar_min_cols = 128;
    return ch->mg_y ? seg : 0;
}
static int q38fx_phase_group(Q38FlashChain *ch, Model *m, int n, int rows, int output_rows) {
    if (!q38fx_phase_allowed(ch, m, n, rows)) return 0;
    int group = q38fx_moe_group_rows_min(ch, m, 0, n, rows, n <= output_rows ? 128 : 512);
    if (!group && n > 2 * rows)
        group = q38fx_moe_group_rows(ch, m, 0, 2 * rows, rows);
    return q38fx_phase_width(n, rows, group);
}
/* Placement already owns an ID mirror for the selected group. Later
 * groups need only the mirror, never the previous placement decision. */
static int q38fx_join_ids(Q38FlashChain *ch, int rows, int topk) {
    if (ch->placement.active) return 1;
    return ch->q38_auto &&
           cc_reserve(&ch->placement.info, CC_ROWS_HEADER + (size_t)rows * topk * sizeof(int), CC_DOWN);
}

/* Return -1 to keep the separate normalizer and projection. An injected
 * vector is consumed one block later in this same chunk, on the same stream. */
static int q38fx_prompt_inject(Q38FlashChain *ch, Model *m, int n, CcBuf *inj, CcBuf *block, int combine,
                               size_t norm, GatedResidual *next, CcBuf *dest) {
    if ((n != 2048 && !q38fx_stage_dense(ch, n)) || !q38_cuda_option("COLI_CUDA_Q38_INJECT", ch->q38_auto))
        return -1;
    Cfg *c = &m->c;
    CcHcPrompt p = {q38fx_hb(ch), inj, block, combine ? ch->ds : NULL, combine ? ch->sgd : NULL,
                    ch->prm, ch->hn, dest, q38fx_t(ch, &next->inject), (size_t)q38fx_ho(ch, c->hc_width),
                    norm, n, c->hidden, c->hc_count, c->eps,
                    ch->mixed, q38fx_t(ch, &next->down), q38fx_t(ch, &next->up)};
    return cc_hc_prompt(&p);
}
/* Prepare one chunk of a grouped router pass. The early path folds
 * the attention residual into normalization while its output is still
 * live. The actual expert products and their sums remain in rank order. */
static int q38fx_group_route(Q38FlashChain *ch, Model *m, Layer *l, int i, int r, int n, int early) {
    Cfg *c = &m->c;
    int H = c->hidden, C = c->hc_count, E = c->experts, K = c->topk;
    CcRoute rp = {n, E, K, 0, 0, E, 0, 0, r * K, K, r * K, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
    const size_t xo = (size_t)r * H * 4, io = (size_t)r * C * 4;
    CcBuf *mx = NULL, *mi = NULL;
    if (q38fx_moe_hc_apply_fused_on() && cc_moe_hc_apply_ready() && cc_slice_ready() && !((xo | io) & 255u)) {
        mx = cc_slice(ch->mg_x, xo, (size_t)n * H * 4);
        mi = cc_slice(ch->mg_inj, io, (size_t)n * C * 4);
    }
    const int direct = mx && mi;
    CcBuf *mixed = ch->mixed;
    if (direct) ch->mixed = mx;
    CcBuf *inj = direct ? mi : ch->inj_m;
    const int projected = early ? q38fx_prompt_inject(ch, m, n, ch->inj_a, ch->blk, 0,
                                                       ch->o_mn[i], &l->mlp_gr, inj) : -1;
    int ok = projected != 0 && (!early || projected > 0 || q38fx_hc_apply_norm_a1(ch, m, ch->inj_a, ch->o_mn[i], n)) &&
             (projected == CC_HC_MIXED || q38fx_gr_read_ex(ch, m, &l->mlp_gr, ch->o_mn[i], n, projected > 0 ? NULL : inj, early));
    if (!direct)
        ok = ok && cc_copy(ch->mg_x, (size_t)r * H, ch->mixed, 0, (size_t)n * H) &&
             cc_copy(ch->mg_inj, (size_t)r * C, ch->inj_m, 0, (size_t)n * C);
    ok = ok && cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) &&
         cc_route(ch->lg, NULL, ch->mg_ids, ch->mg_w, &rp);
    ch->mixed = mixed;
    cc_free(mx); cc_free(mi);
    return ok;
}
/* Layer i's routed experts for a group's G rows from segment row c0 - g0 in one call: each chunk's
 * mixer, router and routes first (the rows into mg_x, mg_inj, mg_ids and mg_w), then the experts of
 * all of them into mg_y (cc_moe_cols), the layer's staged copy waited for before (first) and the
 * next staged layer's started after (last), as q38fx_dm_layer_lm does around its chunk's. Where
 * moe_cols does not take the layer each chunk's call on the same rows, as before. 1 done, 0 failed */
static int q38fx_moe_group(Q38FlashChain *ch, Model *m, Layer *l, int i, int c0, int g0, int G, int rows, int first, int last, int ready) {
    Cfg *c = &m->c; int H = c->hidden, E = c->experts, K = c->topk;
    if (!ready) for (int r = 0; r < G; r += rows) {
        const int n = G - r < rows ? G - r : rows;
        if (!q38fx_frame_begin(ch)) return 0;
        ch->hyp = ch->hyper_all; ch->hoff = c0 + r - g0;
        if (!q38fx_group_route(ch, m, l, i, r, n, 0) || !cc_submit(0)) return 0;
    }
    CcMoe mp = {G, K, H, c->inter, ch->dm_fmt, ch->dm_gs, 0, 3, i * E, 0, H, 0, K, 0, K, 0, H, -1, E, 0, 0, 0, 0, 0, 0.f, 0.f};
    if (ch->dm_fmt >= 100) q38_gg_moe_formats(i, &mp);
    CcBuf *tab = ch->lm_rg_active ? ch->dm_tab_rg : (ch->lm_tail_stg ? ch->dm_tab : ch->dm_tabb);
    const int stg = (ch->lm_tail_stg || ch->lm_rg_active) ? 0 : (ch->dm_frn[i] > 0);
    const int fifo = stg && ch->dm_fifo_built && cc_fetch_stage_ready();
    const int cols = q38fx_group_cols(ch, m, G);
    /* A partial final chunk can miss early routing. The loop above has
     * now filled every row of mg_x, mg_ids and mg_w, including the saved
     * answer boundary. Keep the FIFO schedule unchanged in that case. */
    const int routed = ready || (ch->lm_rg_active && m->ans_snap_at > 0);
    const int tail = routed && first && last && (ch->lm_rg_active || fifo) && q38fx_last_rows(ch, i, &mp);
    if (ch->final_group && i == Q38_LAYERS - 1) ch->fill_tail = tail;
    if (ch->lm_rg_active) {
        const int rg_stg = ch->dm_rg_frn && ch->dm_rg_frn[i] > 0;
        const int cur_b = rg_stg ? (ch->dm_rg_ord[i] & 1) : 0;
        int nxt = -1;
        if (last && rg_stg) for (int j = i + 1; j < c->layers; j++) if (ch->dm_rg_frn[j] > 0) { nxt = j; break; }
        const int nxt_b = nxt >= 0 ? (ch->dm_rg_ord[nxt] & 1) : (cur_b ^ 1);
        if (!q38fx_frame_begin(ch)) return 0;
        if (rg_stg && first && !cc_fetch_wait_at(cur_b)) return 0;
        int used_split5 = 1;
        if (tail && !cc_zero(ch->mg_y, 0, mp.y_off)) return 0;
        int r = cc_moe_cols(tab, ch->mg_x, ch->mg_ids, ch->mg_w, ch->dm_hid, ch->mg_y, &mp, cols);
        if (r < 0) {
            used_split5 = 0;
            ch->mg_declined++; r = 1;
            for (int o = 0; o < G && r; o += rows) {
                CcMoe q = mp; q.S = G - o < rows ? G - o : rows; q.x_off = q.y_off = o * H; q.i_off = q.w_off = o * K;
                r = cc_moe(tab, ch->mg_x, ch->mg_ids, ch->mg_w, ch->dm_hid, ch->mg_y, NULL, &q);
            }
        }
        if (!r) return 0;
        if (rg_stg && last) {
            if (!cc_fetch_done_at(cur_b)) return 0;
            if (nxt >= 0) {
                const int wb = used_split5 ? (0x10 | nxt_b) : nxt_b;
                ch->dm_staged++;
                for (int k = 0; k < ch->dm_rg_frn[nxt]; k++) ch->dm_stage_bytes += (double)ch->dm_rg_fr[ch->dm_rg_fro[nxt] + k].bytes;
                if (!cc_fetch_stage(ch->dm_stage, ch->dm_rg_fr + ch->dm_rg_fro[nxt], ch->dm_rg_frn[nxt], wb, nxt_b)) return 0;
            }
        }
        if (last && used_split5 && !q38fx_place_layer(ch, m, i, G, Q38_GROUP_AHEAD)) return 0;
        if (!cc_submit(0)) return 0;
        ch->mg_groups++;
        return 1;
    }
    if (fifo) {
        const int p_cur = ch->dm_staged_ord[i] & 1, gu_cur = 2 * p_cur, d_cur = 2 * p_cur + 1;
        int nxt = -1;
        if (last) for (int j = i + 1; j < c->layers; j++) if (ch->dm_frn[j] > 0) { nxt = j; break; }
        const int p_nxt = nxt >= 0 ? (ch->dm_staged_ord[nxt] & 1) : (p_cur ^ 1);
        const int gu_nxt = 2 * p_nxt, d_nxt = 2 * p_nxt + 1;
        const int d_prev = ch->dm_staged_ord[i] > 0 ? (2 * (p_cur ^ 1) + 1) : -1;
        if (!q38fx_frame_begin(ch)) return 0;
        if (ch->lm_phase_rows) {
            /* The copy stream may overwrite a projection only after the
             * compute stream has consumed it. Refill gate/up for the same
             * layer if this segment still has another group of rows. */
            if (!q38fx_phase_fetch(ch, i, E, gu_cur) || !cc_fetch_wait_at(gu_cur)) return 0;
            const int early = i < Q38_LAYERS ? ch->lm_down_ahead[i] : 0;
            const CcFetch *down = ch->dm_fr_d + ch->dm_fro_d[i];
            if (early && !q38fx_start_down(ch, down, early, d_cur)) return 0;
            CcMoe part = mp; part.parts = 1;
            int r = cc_moe_cols(tab, ch->mg_x, ch->mg_ids, NULL, ch->dm_hid, NULL, &part, cols);
            if (!r || !cc_fetch_done_at(gu_cur) || (tail && !cc_zero(ch->mg_y, 0, mp.y_off))) return 0;
            if (r > 0 && ch->dm_frn_d[i] > early &&
                !cc_fetch_stage(ch->dm_stage, down + early, ch->dm_frn_d[i] - early, gu_cur, d_cur)) return 0;
            if ((r > 0 || early) && !cc_fetch_wait_at(d_cur)) return 0;
            if (r > 0) {
                part.parts = 2;
                r = cc_moe_cols(tab, NULL, ch->mg_ids, ch->mg_w, ch->dm_hid, ch->mg_y, &part, cols);
                if (!r) return 0;
            }
            if (r < 0) {
                /* The ordinary table has both projections intact. */
                ch->mg_declined++;
                for (int o = 0; o < G; o += rows) {
                    CcMoe q = mp; q.S = G - o < rows ? G - o : rows;
                    q.x_off = q.y_off = o * H; q.i_off = q.w_off = o * K;
                    if (!cc_moe(ch->dm_tab, ch->mg_x, ch->mg_ids, ch->mg_w, ch->dm_hid, ch->mg_y, NULL, &q)) return 0;
                }
            }
            if (!cc_fetch_done_at(d_cur) || !q38fx_stage_from_ex(ch, m, last ? i + 1 : i, d_cur) ||
                !cc_submit(0)) return 0;
            ch->mg_groups++;
            return 1;
        }
        if (!first && !last) {
            int r = cc_moe_cols(tab, ch->mg_x, ch->mg_ids, ch->mg_w, ch->dm_hid, ch->mg_y, &mp, cols);
            if (r < 0) {
                ch->mg_declined++; r = 1;
                for (int o = 0; o < G && r; o += rows) {
                    CcMoe q = mp; q.S = G - o < rows ? G - o : rows; q.x_off = q.y_off = o * H; q.i_off = q.w_off = o * K;
                    r = cc_moe(tab, ch->mg_x, ch->mg_ids, ch->mg_w, ch->dm_hid, ch->mg_y, NULL, &q);
                }
            }
            if (!r || !cc_submit(0)) return 0;
            ch->mg_groups++;
            return 1;
        }
        // The entire routing pass is on the main stream. Its upload
        // windows are no longer in use for this layer. Re-record slot 0
        // after the IDs so the host can choose admissions during gate/up.
        const int tagged = first && last && ready && G >= 8192 && ch->placement.active && cc_win_ready();
        if (tagged && (!cc_copy(ch->placement.info, CC_ROWS_HEADER / 4, ch->mg_ids, 0, (size_t)G * K) ||
                       !cc_win_mark(0))) return 0;
        if (first && !cc_fetch_wait_at(gu_cur)) return 0;
        if (nxt >= 0 && (!q38fx_stage_fifo_emit(ch, nxt, i, 0, d_prev, 0, gu_nxt) ||
                         !q38fx_stage_fifo_emit(ch, nxt, i, 0, d_prev, 1, d_nxt))) return 0;
        if (tail && !cc_zero(ch->mg_y, 0, mp.y_off)) return 0;
        CcMoe mp1 = mp; mp1.parts = 1;
        int r = cc_moe_cols(tab, ch->mg_x, ch->mg_ids, NULL, ch->dm_hid, NULL, &mp1, cols);
        if (r > 0) {
            if (last) {
                enum Q38StageSource source = tagged ? Q38_FIFO_TAGGED : Q38_FIFO_GU;
                if (!q38fx_place_layer(ch, m, i, G, source) || !cc_fetch_done_at(gu_cur)) return 0;
                if (nxt >= 0 && (!q38fx_stage_fifo_emit(ch, nxt, i, 1, gu_cur, 0, gu_nxt) ||
                                 !q38fx_stage_fifo_emit(ch, nxt, i, 1, gu_cur, 1, d_nxt))) return 0;
            }
            if (first && !cc_fetch_wait_at(d_cur)) return 0;
            CcMoe mp2 = mp; mp2.parts = 2;
            r = cc_moe_cols(tab, NULL, ch->mg_ids, ch->mg_w, ch->dm_hid, ch->mg_y, &mp2, cols);
            if (!r) return 0;
            if (last) {
                if (!q38fx_place_layer(ch, m, i, G, Q38_FIFO_DOWN) || !cc_fetch_done_at(d_cur)) return 0;
                if (nxt >= 0 && (!q38fx_stage_fifo_emit(ch, nxt, i, 2, d_cur, 0, gu_nxt) ||
                                 !q38fx_stage_fifo_emit(ch, nxt, i, 2, d_cur, 1, d_nxt))) return 0;
            }
        } else if (r < 0) {
            ch->mg_declined++;
            if (first && !cc_fetch_wait_at(d_cur)) return 0;
            r = 1;
            for (int o = 0; o < G && r; o += rows) {
                CcMoe q = mp; q.S = G - o < rows ? G - o : rows; q.x_off = q.y_off = o * H; q.i_off = q.w_off = o * K;
                r = cc_moe(tab, ch->mg_x, ch->mg_ids, ch->mg_w, ch->dm_hid, ch->mg_y, NULL, &q);
            }
            if (!r) return 0;
            if (last) {
                if (!cc_fetch_done_at(gu_cur) || !cc_fetch_done_at(d_cur)) return 0;
                if (nxt >= 0 && (!q38fx_stage_fifo_emit(ch, nxt, i, 1, d_cur, 0, gu_nxt) ||
                                 !q38fx_stage_fifo_emit(ch, nxt, i, 1, d_cur, 1, d_nxt) ||
                                 !q38fx_stage_fifo_emit(ch, nxt, i, 2, d_cur, 0, gu_nxt) ||
                                 !q38fx_stage_fifo_emit(ch, nxt, i, 2, d_cur, 1, d_nxt))) return 0;
            }
        } else return 0;
        if (!cc_submit(0)) return 0;
        ch->mg_groups++;
        return 1;
    }
    if (!q38fx_frame_begin(ch) || (stg && first && !cc_fetch_wait())) return 0;
    /* the next staged layer's copy where it does not cover this layer's places, beside these experts */
    const int early = stg && last && q38fx_ring_on();
    if (early && !q38fx_stage_part(ch, m, i + 1, i, 1)) return 0;
    int r = cc_moe_cols(tab, ch->mg_x, ch->mg_ids, ch->mg_w, ch->dm_hid, ch->mg_y, &mp, cols);
    if (r < 0) {   /* not taken: each chunk's rows as their own call, the same ops as q38fx_dm_layer_lm's */
        ch->mg_declined++;
        r = 1;
        for (int o = 0; o < G && r; o += rows) {
            CcMoe q = mp; q.S = G - o < rows ? G - o : rows; q.x_off = q.y_off = o * H; q.i_off = q.w_off = o * K;
            r = cc_moe(tab, ch->mg_x, ch->mg_ids, ch->mg_w, ch->dm_hid, ch->mg_y, NULL, &q);
        }
    }
    if (!r || (stg && last && !(cc_fetch_done() && q38fx_stage_part(ch, m, i + 1, i, early ? 2 : 0))) || !cc_submit(0)) return 0;
    ch->mg_groups++;
    return 1;
}
/* a group's chunk at row o of the group, n rows: its mixed rows and injection back, the shared expert,
 * its routes where the books read them (ids_dst at ids_off, dm_wd at layer i) and its experts' sums into dm_y */
static int q38fx_moe_group_take(Q38FlashChain *ch, Model *m, Layer *l, int i, int o, int n, CcBuf *ids_dst, size_t ids_off) {
    Cfg *c = &m->c; int H = c->hidden, C = c->hc_count, K = c->topk;
    const size_t io = (size_t)i * ch->rows * K;
    ch->dm_steps++; ch->mg_chunks++;
    return cc_copy(ch->mixed, 0, ch->mg_x, (size_t)o * H, (size_t)n * H) && cc_copy(ch->inj_m, 0, ch->mg_inj, (size_t)o * C, (size_t)n * C) &&
           q38fx_shared(ch, m, l, i, n) && cc_copy(ch->dm_y, 0, ch->mg_y, (size_t)o * H, (size_t)n * H) &&
           cc_copy(ids_dst, ids_off, ch->mg_ids, (size_t)o * K, (size_t)n * K) && cc_copy(ch->dm_wd, io, ch->mg_w, (size_t)o * K, (size_t)n * K);
}
/* Use mg_x in place and apply the result directly to mg_y and mg_inj.
 * Only a hybrid layer needs the routing weights back on the host. */
static int q38fx_moe_group_take_fused(Q38FlashChain *ch, Model *m, Layer *l, int i, int o, int n, int row_off, int need_wd,
                                      CcBuf *ids_dst, size_t ids_off) {
    Cfg *c = &m->c; int H = c->hidden, C = c->hc_count, W = c->hc_width, K = c->topk;
    const size_t io = (size_t)i * ch->rows * K;
    const size_t x_off_b = (size_t)o * H * 4;
    if ((x_off_b & 255u) != 0) return -1;
    CcBuf *mx_sl = cc_slice(ch->mg_x, x_off_b, (size_t)n * H * 4);
    if (!mx_sl) return -1;
    ch->dm_steps++; ch->mg_chunks++;
    CcBuf *orig_mixed = ch->mixed;
    ch->mixed = mx_sl;
    int ok = q38fx_shared(ch, m, l, i, n);
    ch->mixed = orig_mixed;
    cc_free(mx_sl);
    ok = ok && cc_copy(ids_dst, ids_off, ch->mg_ids, (size_t)o * K, (size_t)n * K) &&
         (!need_wd || cc_copy(ch->dm_wd, io, ch->mg_w, (size_t)o * K, (size_t)n * K)) &&
         cc_moe_hc_apply(ch->hyper_all, (size_t)row_off * W, ch->mg_inj, (size_t)o * C, ch->mg_y, (size_t)o * H,
                         ch->ds, ch->sgd, NULL, n, H, C);
    return ok ? 1 : 0;
}
/* 1 done, 0 declined before any layer ran, -1 lost */
/* DFlash2's drafter (dflash_cuda.h) while it takes this forward's rows: the mean of the four streams
 * after its target layers (their sum: its hidden_norm makes it the mean) */
static DfDrafter *q38fx_df(Model *m) { return g_q38_df.on && !m->mux_rows ? &g_q38_df : NULL; }
static void q38fx_df_tap(Model *m, Q38FlashChain *ch, int layer, int n, int row0) {
    DfDrafter *df = q38fx_df(m);
    int j = df ? df_tap_index(df, layer) : -1;
    if (j >= 0 && !df_tap(df, q38fx_hb(ch), (size_t)q38fx_ho(ch, m->c.hc_width), m->c.hc_width, m->c.hc_count, n, j, row0)) {
        fprintf(stderr, "[dflash] the drafter's rows failed: drafts off\n"); df->on = 0;
    }
}
static void q38fx_df_ctx(Model *m, int n, int pos0) {
    DfDrafter *df = q38fx_df(m);
    if (df && !df_ctx(df, n, pos0)) { fprintf(stderr, "[dflash] the drafter's rows failed: drafts off\n"); df->on = 0; }
}
/* ---- Q38_LM_HYBRID: a layer-major prompt's hybrid layers (local, on) -----------------------
 * Under a RAM cap every layer is hybrid, and q38fx_forward_lm declined the prompt: chunk by chunk,
 * each chunk's layer staged its missed experts again (Q38_MISS_STAGE), 64 GiB over the bus and 42 GB
 * from the disk for a 9.9k-token prompt whose experts are 40 GB. Layer by layer, a hybrid layer's
 * chunks route first (the mixer and the router, the same ops as their second pass), the experts
 * neither the card nor the host pool holds that the segment's rows take go over the bus once
 * (q38fx_lmh_stage), and then each chunk runs the layer as the chunk path's Q38_MISS_STAGE layer:
 * its residents on the card, the host's slots past the staging served before its sum, the staged
 * experts' call into ms_y added after. Q38_LM_HYBRID=0: such a prompt chunk by chunk. */
static int q38fx_lmh_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("Q38_LM_HYBRID"); on = !(e && *e == '0'); }
    return on;
}
/* a prompt with hybrid layers can go layer by layer: the staging the misses' alone, its buffers */
static int q38fx_lmh_ok(Q38FlashChain *ch, Model *m, int seg) {
    if (!q38fx_lmh_on() || !q38fx_ms_on() || ch->ms_bad || !ch->dm_stage || ch->ls_n > 0 || !cc_fetch_ready()) return 0;
    for (int j = 0; j < m->c.layers; j++) if (ch->dm_frn[j] > 0) return 0;
    if (!q38fx_ms_ready(ch, m) || ch->ms_bad) return 0;
    const size_t need = (size_t)seg * m->c.topk;
    if (ch->lmh_cap < need) {
        int *a = realloc(ch->lmh_ids, need * sizeof(int));
        if (!a) return 0;
        ch->lmh_ids = a; ch->lmh_cap = need;
    }
    return 1;
}
/* layer i's routes for the segment's chunks (their mixer and router, as their second pass will
 * compute them) into lmh_ids, then its missed experts staged once (q38fx_lmh_stage). 1, 0 lost */
static int q38fx_lmh_routes(Q38FlashChain *ch, Model *m, Layer *l, int i, int g0, int gn, int rows) {
    Cfg *c = &m->c; int E = c->experts, K = c->topk;
    const size_t io = (size_t)i * ch->rows * K;
    const double t0 = now_s();
    for (int c0 = g0; c0 < g0 + gn; c0 += rows) {
        const int n = g0 + gn - c0 < rows ? g0 + gn - c0 : rows;
        CcRoute rp = {n, E, K, 0, 0, E, 0, 0, (int)io, K, (int)io, K, 1, 1, c->norm_topk ? 1 : 0, 1.f, 1.f, 0.f};
        if (!q38fx_frame_begin(ch)) return 0;
        ch->hyp = ch->hyper_all; ch->hoff = c0 - g0;
        int ok = q38fx_gr_read(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m) &&
                 cc_matmul(q38fx_t(ch, &l->router), ch->mixed, 0, ch->lg, 0, n) && cc_route(ch->lg, NULL, ch->dm_ids, ch->dm_w, &rp) &&
                 cc_copy(ch->dm_idsd, io, ch->dm_ids, io, (size_t)n * K) && cc_submit(1);
        if (!ok) return 0;
        memcpy(ch->lmh_ids + (size_t)(c0 - g0) * K, (const int *)cc_ptr(ch->dm_idsd) + io, (size_t)n * K * sizeof(int));
    }
    const double t1 = now_s();
    const int ok = q38fx_lmh_stage(ch, m, i, gn, ch->lmh_ids);
    ch->lmh_route_ms += (t1 - t0) * 1e3; ch->lmh_stage_ms += (now_s() - t1) * 1e3;
    return ok;
}
/* a chunk's hybrid layer i, its mixer read: the card's residents, the host's slots past the
 * staging, the sum, the segment's staged experts into ms_y and added */
static int q38fx_lmh_chunk(Q38FlashChain *ch, Model *m, Layer *l, int i, int n) {
    unsigned v = 0;
    const double t0 = now_s();
    cc_host_wait_arm(ch->dm_hfl);
    int ok = q38fx_dm_layer_a(ch, m, l, i, n, &v);
    ch->ms_seg = 1;
    if (ok && v) ok = q38fx_dm_serve(ch, m, i, n, v);
    ch->ms_seg = 0;
    ok = ok && q38fx_dm_layer_b(ch, m, i, n, v);
    if (ok && ch->ms_n) {
        CcEw add = {CC_EW_ADD, n * m->c.hidden, m->c.hidden, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
        ok = q38fx_ms_card(ch, m, i, n) && cc_ew(ch->dm_y, ch->dm_y, ch->ms_y, NULL, NULL, &add);
    }
    ch->lmh_chunk_ms += (now_s() - t0) * 1e3;   /* recorded and the host's share served (the frame runs on after) */
    return ok;
}
static int q38fx_cs_dev_on(void) {
    const char *e = getenv("COLI_CUDA_CHAIN_CS_DEV");
    return !(e && *e == '0');
}
/* A single prompt group keeps its previous mixed rows, routed sums
 * and injection weights until this chunk reaches the next router. Apply
 * the shared expert on the way into that layer, then reuse the normalized
 * rows immediately. The PLE layer must see the completed residual first. */
static int q38fx_join_group(Q38FlashChain *ch, Model *m, int i, int offset, int n, int *projected) {
    Cfg *c = &m->c;
    const int H = c->hidden, C = c->hc_count, W = c->hc_width;
    const size_t xo = (size_t)offset * H, io = (size_t)offset * C;
    CcBuf *x = cc_slice(ch->mg_x, xo * 4, (size_t)n * H * 4);
    CcBuf *y = cc_slice(ch->mg_y, xo * 4, (size_t)n * H * 4);
    CcBuf *inj = cc_slice(ch->mg_inj, io * 4, (size_t)n * C * 4);
    CcBuf *mixed = ch->mixed;
    ch->mixed = x;
    int ok = x && y && inj && q38fx_shared(ch, m, &m->L[i-1], i-1, n);
    ch->mixed = mixed;
    if (ok && i == c->ple_layer)
        ok = cc_moe_hc_apply(ch->hyper_all, (size_t)offset * W, inj, 0, y, 0, ch->ds, ch->sgd, NULL, n, H, C);
    else if (ok) {
        int r = q38fx_prompt_inject(ch, m, n, inj, y, 1, ch->o_an[i], &m->L[i].attn_gr, ch->inj_a);
        *projected = r > 0 ? r : 0;
        ok = r >= 0 ? r > 0 : cc_hc_apply_norm(1, ch->hyper_all, (size_t)offset * W, inj, ch->blk, y, ch->ds, ch->sgd,
                                           ch->prm, ch->o_an[i], ch->hn, n, H, C, c->eps, 0);
    }
    cc_free(x); cc_free(y); cc_free(inj);
    return ok;
}

/* A larger layer pass avoids fetching the same host experts twice.
 * Reserve the complete KV mirror for this request, the four residual
 * streams, the slot sort, a down stripe and both sets of grouped rows.
 * Leave a third of the original arena to the resident experts. */
static int q38fx_group_room(size_t arena, size_t floor, size_t kv, size_t scratch) {
    if (!arena || floor > arena || kv > arena) return 0;
    const size_t limit = floor < arena - kv ? floor : arena - kv;
    return limit >= scratch && limit - scratch >= arena / 3;
}
/* Only a later segment can end in a partial attention tile. Keep
 * complete 128-row expert tiles and the early route's minimum tail. */
static int q38fx_group_tail(int remaining, int limit) {
    return remaining >= Q38_GROUP_MIN && remaining < limit && remaining % 128 == 0 &&
           remaining % 2048 > 128;
}
/* An obligatory mapped KV mirror leaves a predictable amount of room.
 * Use whole chunks and the existing full-pool floor. A smaller segment
 * is useful only if a 32K pass would otherwise need two layer fetches. */
static int q38fx_window_group(const Cfg *c, size_t arena, size_t window) {
    if (!arena || window >= arena || arena - window <= arena / 8) return 0;
    const size_t room = arena - window - arena / 8;
    const size_t row = (size_t)(c->hc_width + 2*c->hidden + c->hc_count + 2*c->topk) * 4;
    /* Eleven chunks cover two 32K segments in three passes instead of
     * four. A smaller group would need the fourth pass again. */
    for (int n = 32768; n >= 11*2048; n -= 2048) {
        const size_t hid = cc_moe_hid_floats(n, c->topk, n == 32768 ? 512 : 256, c->inter, c->experts) * 4;
        if ((size_t)n * row + q38fx_pad256(hid) <= room) return n == 32768 ? 0 : n;
    }
    return 0;
}
static int q38fx_large_group(Model *m, int end) {
    Q38FlashChain *ch = q38fx_of(m);
    if (!ch || !ch->ok || ch->failed || !ch->q38_auto || !ch->ar_view || !ch->ar_soff ||
        !ch->own || ch->promo_rate <= 0 || !q38fx_slru_on(ch) || !q38fx_prefill_d2d_mode() ||
        !cc_host_up_ready() || !cc_moe_cols_ready() || !cc_moe_hc_apply_ready() ||
        !ch->placement.prior || !ch->pool_of || ch->pool_n != Q38_KEYS || ch->promo_partial ||
        ch->mtp_on || ch->mx_rows || m->mux_rows || g_q38_mux_slots > 1 || q38fx_df(m) ||
        !ch->dm_hid || !ch->kvh || !ch->n_attn || !q38fx_fast_link(ch) ||
        !q38fx_lm32k_on() || !q38fx_layer_major() || !q38fx_arena_loan_on() ||
        !q38fx_moe_group_on() || !cc_slice_ready() || !cc_dev_addr_ready() ||
        !q38_cuda_option("COLI_CUDA_Q38_GROUP_FIT", 1) || !q38_cuda_option("COLI_CUDA_Q38_JOIN_GROUP", 1) ||
        !q38_cuda_option("COLI_CUDA_Q38_EARLY_ROUTE", 1) || !q38_cuda_option("COLI_CUDA_Q38_LAST_ROWS", 1) ||
        getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS") || getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") ||
        getenv("COLI_PROMPT_SEGMENT") || end < Q38_GROUP_MIN || end > m->kv_cap) return 0;
    const Cfg *c = &m->c;
    int cap = m->kv_cap;
    if (ch->cap >= end) cap = ch->cap;
    else if (q38_cuda_option("COLI_CUDA_Q38_KV_STEPS", 1))
        cap = q38fx_mirror_long_cap(c, ch->kvh, cap, end, cc_bytes(ch->dm_hid));
    const int ratio = c->idx_ratio > 0 ? c->idx_ratio : 1;
    const size_t plane = q38fx_pad256((size_t)c->kv_heads * c->head_dim * cap * 2);
    const size_t idx = q38fx_pad256((size_t)c->idx_dim * cap * 4);
    const size_t pooled = q38fx_pad256((size_t)c->idx_dim * (cap / ratio + 1) * 4);
    const size_t extra = !ch->verify_store && ch->snap_slots > 1 ? (size_t)ch->snap_slots - 1 : 0;
    size_t kv = (size_t)ch->n_attn * (2 * plane + idx + pooled) + extra * q38fx_pad256(q38fx_dn_slot_bytes(c));
    if (!extra && cap == m->kv_cap && end > 65536 + 256 &&
        (kv >= ch->ar_bytes || ch->ar_bytes - kv < ch->ar_bytes / 3) &&
        q38_cuda_option("COLI_CUDA_Q38_KV_STEPS", 1))
        return q38fx_window_group(c, ch->ar_bytes, 2 * plane + (size_t)ch->n_attn * pooled);
    /* A mapped mirror keeps just one raw layer and all pooled keys in
     * the arena. Use the same admission test before serving a long
     * request. Each segment rechecks the actual floor after KV growth. */
    if (ch->kv_window_k ||
        (!extra && cap == m->kv_cap && cap > ch->cap && ch->kc_base &&
         kv < ch->ar_bytes && ch->ar_bytes - kv >= ch->ar_bytes / 3 &&
         q38_cuda_option("COLI_CUDA_Q38_MAPPED_KV", 1) &&
         q38fx_kv_offload(ch, m, kv, (size_t)ch->n_attn * (2 * plane + idx))))
        kv = 2 * plane + (size_t)ch->n_attn * pooled;
    for (int rows = Q38_GROUP_ROWS; rows >= Q38_GROUP_MIN; rows -= Q38_GROUP_STEP) {
        const size_t hidden = cc_moe_hid_floats(rows, c->topk, 512, c->inter, c->experts) * 4;
        const size_t grouped = (size_t)rows * (c->hc_width + 2*c->hidden + c->hc_count + 2*c->topk) * 4;
        if (hidden && q38fx_group_room(ch->ar_bytes, ch->ar_perm_lo, kv, q38fx_pad256(hidden) + grouped))
            return rows;
    }
    return 0;
}

/* Only the final layer can return the unused workspace early. The
 * copy stream waits for the main stream before each batch. Do not
 * publish ownership until the last layer and its copies finish. */
enum { Q38_FILL_KEYS = 3072, Q38_FILL_BATCH = 96 };
typedef struct {
    int used, suffix_rows;
    unsigned ticket;
    struct { uint16_t key, slot; } picks[Q38_FILL_KEYS];
} Q38Fill;

/* The grouped router mirrors the last chunk of each preceding layer.
 * A short chunk has only its live rows at the start of the mirror.
 * Keep enough rows for the suffix counts and complete expert tiles. */
static int q38fx_fill_rows(int n, int rows) {
    if (rows != 2048 || n < rows) return 0;
    const int tail = n % rows;
    if (!tail) return rows;
    return tail >= 256 && tail % 128 == 0 ? tail : 0;
}
static int q38fx_fill_suffix(const Q38FlashChain *ch, int end, int n, int rows) {
    /* A wide pass already refills the loan. Add transfers to ordinary
     * groups only when the arena holds less than a quarter of the model. */
    return ch->q38_auto && ch->prompt_end == end && rows == 2048 && n > 7 * rows &&
           q38fx_fill_rows(n, rows) && ch->rows >= rows && ch->dm_idsd && ch->placement.prior &&
           ch->pool_n == Q38_KEYS && !ch->promo_partial && q38fx_fast_link(ch) &&
           ch->ar_n > 0 && (ch->wide_group || ch->ar_n < Q38_KEYS / 4) &&
           q38fx_suffix_scores(ch, n);
}
static void q38fx_fill_counts(const int *ids, int rows, uint16_t *tail, uint16_t *recent) {
    const int first = rows > 256 ? rows - 256 : 0;
    for (int j = first * 10; j < rows * 10; ++j) {
        const int e = ids[j];
        if ((unsigned)e < Q38_EXPERTS) {
            tail[e]++;
            if (j >= (rows - 32) * 10) recent[e]++;
        }
    }
}
/* The first span starts after the dense cache. The second covers only
 * residuals whose router and KV updates have already been submitted. */
static int q38fx_fill_slots(Q38FlashChain *ch, Model *m, Q38Fill *f, CcBuf *buffer,
                            size_t offset, size_t end, int remaining) {
    Q38Placement *p = &ch->placement;
    Q38Slru *s = &ch->slru;
    if (!s->ready || !s->pre || !s->sort_buf || !s->turn_pre_rows || s->nk != Q38_KEYS ||
        ch->npend || !ch->ar_rcls || !ch->ar_lcls || ch->ar_ncls > 64 || !ch->ar_base ||
        !ch->ar_scratch_active || !ch->ar_n || ch->ar_n > Q38_KEYS || !buffer ||
        offset >= end || end > cc_bytes(buffer) || remaining < 1) return 1;
    const uintptr_t start = (uintptr_t)cc_dev_addr(buffer), base = (uintptr_t)ch->ar_base;
    /* A whole-arena view can start below the loan. Check the actual
     * write interval, after proving both additions fit. */
    if (start < base || start - base > ch->ar_perm_lo ||
        end > ch->ar_perm_lo - (start - base) || start - base + offset < ch->ar_scratch_lo) return 1;
    const size_t lo = start - base + offset, hi = start - base + end;
    int16_t links[Q38_KEYS];
    int heads[64], nc = 0;
    memset(heads, -1, sizeof heads);
    for (int r = 0; r < ch->ar_n; ++r) {
        const int c = ch->ar_rcls[r];
        if ((unsigned)c >= 64u || ch->owner[r] >= 0 || ch->busy[r] ||
            q38fx_slot_off(ch, r) < lo || q38fx_slot_end(ch, r) > hi) continue;
        links[r] = heads[c]; heads[c] = r;
    }
    unsigned char reserved[Q38_KEYS] = {0};
    if (p->active) for (int j = 0; j < p->n; ++j) reserved[p->work[j].key] = 1;
    for (int j = 0; j < f->used; ++j) reserved[f->picks[j].key] = 1;
    // The final layer's own transfers and slot changes are still live.
    for (int i = 0; i < Q38_LAYERS - 1; ++i) {
        int64_t gu, down;
        const int c = ch->ar_lcls[i];
        if ((unsigned)c >= 64u || heads[c] < 0 || !q38fx_pool_types(m, i, &gu, &down) ||
            gu <= 0 || down <= 0 || q38fx_slot_u(ch, i) != (size_t)gu ||
            q38fx_slot_d(ch, i) != (size_t)gu * 2 || ch->ar_csl[c] != (size_t)(2 * gu + down) ||
            q38fx_lstride(ch, i) < ch->ar_csl[c]) continue;
        uint16_t tail[Q38_EXPERTS] = {0}, recent[Q38_EXPERTS] = {0};
        if (f->suffix_rows) {
            const int *ids = (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * 10;
            q38fx_fill_counts(ids, f->suffix_rows, tail, recent);
        }
        for (int e = 0; e < Q38_EXPERTS; ++e) {
            const int k = i * Q38_EXPERTS + e;
            if (reserved[k] || ch->vslot[k] >= 0 || ch->dm_res[k] != 2 || !s->pre[k] ||
                (unsigned)ch->pool_of[k] >= (unsigned)ch->pool_n) continue;
            const float h = log2f(1.f + (float)s->pre[k] * Q38_EXPERTS / s->turn_pre_rows);
            const float prior = p->prior ? p->prior[k].reuse[0] : 0.f;
            const float base = h + 4.f * prior;
            const float score = f->suffix_rows ?
                .5f * base + log2f(1.f + tail[e]) + log2f(1.f + recent[e]) : base;
            s->sort_buf[nc++] = (Q38SlruSort){(uint64_t)(fmaxf(score, 0.f)*65536.f), k};
        }
    }
    if (!nc) return 1;
    qsort(s->sort_buf, nc, sizeof *s->sort_buf, q38s_sort_desc);
    /* While the last layer is running, cap transfers at 0.8 us per
     * remaining row. A completed staging loan has no GPU readers left.
     * Use up to 2 us per row to seed decode. When fewer than one in
     * eight experts fit, leave most slots for actual decode routes. */
    const double ns = buffer == ch->ar_view && (ch->dm_stage_saved || ch->dm_stage_down) ?
        (ch->ar_n < Q38_KEYS / 8 ? 400. : 2000.) : 800.;
    size_t left = (size_t)fmin((double)(hi - lo), ch->prefetch_gbs * ns * remaining);
    void *dst[Q38_FILL_BATCH]; const void *src[Q38_FILL_BATCH]; size_t len[Q38_FILL_BATCH];
    int count = 0;
    for (int j = 0; j < nc && f->used < Q38_FILL_KEYS; ++j) {
        const int k = s->sort_buf[j].id, c = ch->ar_lcls[k / Q38_EXPERTS], r = heads[c];
        if (r < 0 || ch->ar_csl[c] > left) continue;
        heads[c] = links[r];
        f->picks[f->used].key = (uint16_t)k;
        f->picks[f->used++].slot = (uint16_t)r;
        dst[count] = ch->ar_base + q38fx_slot_off(ch, r);
        src[count] = q38fx_pool_hptr(ch, ch->pool_of[k]);
        len[count++] = ch->ar_csl[c];
        left -= ch->ar_csl[c];
        if (count == Q38_FILL_BATCH) {
            if (!cc_host_up_many(dst, src, len, count, &f->ticket)) return 0;
            count = 0;
        }
    }
    return !count || cc_host_up_many(dst, src, len, count, &f->ticket);
}
static int q38fx_fill_publish(Q38FlashChain *ch, Model *m, Q38Fill *f) {
    if (!f->used || !ch->fill_tail) return 1;
    if (!cc_host_up_done(f->ticket) || ch->ar_scratch_active) return 0;
    const int audit = q38fx_prefill_d2d_mode() == 2;
    for (int j = 0; j < f->used; ++j) {
        const int k = f->picks[j].key, r = f->picks[j].slot, i = k / Q38_EXPERTS;
        if (ch->vslot[k] >= 0 || ch->dm_res[k] != 2 || ch->owner[r] >= 0 || ch->busy[r] ||
            !q38fx_slot_usable(ch, r) || ch->ar_rcls[r] != ch->ar_lcls[i]) return 0;
        if (audit) {
            const size_t bytes = q38fx_slot_len(ch, r);
            void *tmp = malloc(bytes);
            const int same = tmp && cc_read(ch->ar_view, q38fx_slot_off(ch, r) / 4, tmp, bytes) &&
                             !memcmp(tmp, q38fx_pool_hptr(ch, ch->pool_of[k]), bytes);
            free(tmp);
            if (!same) { ch->promo_audit_bad++; return 0; }
        }
    }
    for (int j = 0; j < f->used; ++j) {
        const int k = f->picks[j].key, r = f->picks[j].slot, i = k / Q38_EXPERTS;
        ch->owner[r] = k; ch->vslot[k] = r; ch->dm_res[k] = 1;
        q38fx_vram_entry(ch, r, i, &ch->dm_host[k]);
        q38fx_mark_chg(ch, k);
        ch->promos++; ch->promo_h2d++;
        if (ch->rd_phase == 1) {
            ch->rd_promo_bytes[1] += q38fx_slot_len(ch, r);
            ch->rd_promo_h2d_bytes[1] += q38fx_slot_len(ch, r);
        }
    }
    if (audit) fprintf(stderr, "[chain] qwen38: verified %d experts in returned prompt slots\n", f->used);
    ch->stage_dirty = 1; ch->dm_rg_built = 0;
    q38fx_slru_rebuild(ch, m);
    return 1;
}

/* A standalone segment needs space for more than its residuals.
 * If the smallest grouped pass would use the graph reserve, keep four chunks
 * with their output in the idle chunk buffer instead. */
static int q38fx_segment_room(const Cfg *c, int rows, size_t residual, size_t free_bytes) {
    const size_t pair = (size_t)2 * rows * (2 * c->hidden + c->hc_count + 2 * c->topk) * sizeof(float);
    const size_t reserve = (size_t)192 << 20;
    return free_bytes >= reserve && residual <= free_bytes - reserve &&
           pair <= free_bytes - reserve - residual;
}
/* A standalone group can hold its two row matrices in the value
 * window and the idle chunk buffer. Only the residuals, routes and
 * injection need new space. Preserve the graph reserve in either case. */
static int q38fx_standalone_rows(const Cfg *c, int rows, int seg, size_t avail) {
    if (seg <= 2 * rows) return seg;
    const size_t reserve = (size_t)192 << 20;
    const size_t fields = (size_t)c->hc_width + c->hc_count + 2 * c->topk;
    const size_t need = (size_t)4 * rows * fields * sizeof(float);
    return seg >= 4 * rows && avail >= reserve && need <= avail - reserve ? 4 * rows : 2 * rows;
}

/* A split pool leaves some experts with their only copy on the card.
 * The shared KV mirror already owns mapped RAM for the entire context.
 * During one layer-major pass, save a suffix of the device arena beyond
 * the last row this pass can reach. Its owners and slot assignments stay
 * fixed. Restore their bytes before any promotion, return or cancellation.
 *
 * Included by qwen38_flash_cuda.h after the arena and pool helpers. */
#ifndef COLI_Q38_KV_LOAN_H
#define COLI_Q38_KV_LOAN_H

typedef struct {
    CcBuf *buf;
    size_t off, from, bytes;
} Q38LoanSpan;

typedef struct {
    size_t off, bytes;
    int key, slot, span;
} Q38LoanSlot;

typedef struct {
    Q38LoanSpan spans[5 * Q38_LAYERS];  /* two K heads, two V heads and the raw index */
    Q38LoanSlot *slots;
    int count, used;
    size_t floor, pinned;
    CcBuf **buf;
    int32_t *bi, *of;
    uint32_t *bo;
    int n, nb;
} Q38KvLoan;

/* Bound the loan separately for each head. Only the unused suffix of
 * mapped host storage is eligible, never a live row or a pooled key. */
static size_t q38fx_loan_tail(Q38KvLoan *loan, const Q38FlashChain *ch, const Model *m, int end) {
    const Cfg *c = &m->c;
    if (!ch->kv_shared || !ch->kvh || !q38_host_kv16() || end < 0 || end >= ch->cap ||
        ch->cap != m->kv_cap || m->kv_len > end || c->kv_heads != 2 || c->head_dim != 256 ||
        c->idx_dim != 128 || c->idx_ratio != 4 || !c->is_attn || !ch->kv_valid ||
        !ch->kc || !ch->vc || !ch->ik || !m->K || !m->V || !m->IK ||
        c->layers > Q38_LAYERS || ch->n_attn < 1 || ch->cap > (int)(UINT32_MAX / 1024)) return 0;
    /* Each head holds 256 halves per position, the index 128 floats. */
    const size_t stride = 512, plane = (size_t)ch->cap * stride;
    int count = 0;
    for (int i = 0; i < c->layers; ++i) if (c->is_attn[i]) {
        if (ch->kv_valid[i] < 0 || ch->kv_valid[i] > end) return 0;
        CcBuf *buf[] = {ch->kc[i], ch->vc[i], ch->ik[i]};
        const void *base[] = {m->K[i], m->V[i], m->IK[i]};
        for (int j = 0; j < 3; ++j) {
            const int heads = j == 2 ? 1 : 2;
            if (!buf[j] || !base[j] || cc_ptr(buf[j]) != base[j] || !cc_dev_addr(buf[j]) ||
                cc_bytes(buf[j]) < heads * plane) return 0;
            for (int h = 0; h < heads; ++h)
                loan->spans[count++] = (Q38LoanSpan){buf[j], h * plane + end * stride, 0, 0};
        }
    }
    if (count != 5 * ch->n_attn) return 0;
    loan->count = count;
    return (ch->cap - end) * stride;
}

/* Use the same allocation sizes as q38fx_arena_scratch_borrow. Leave
 * room for one incomplete slot per span and the ordinary device floor. */
static size_t q38fx_loan_size(const Q38FlashChain *ch, const Cfg *c, int n, int rows,
                              size_t stage, size_t tail, int spans) {
    /* A large transfer buffer already covers the layer. The group can
     * still need space for its activations and dense weight cache. In
     * that case leave the existing stage and the decode graph in place. */
    if (!stage && (!q38fx_full_stage_pair(ch) || ch->dm_stage_saved ||
                   q38fx_stage_mb_env() || getenv("COLI_CUDA_STAGE_EXTRA_MB"))) return 0;
    if (!ch->pool_stride || tail <= ch->pool_stride || spans < 1 ||
        ch->ar_perm_lo < ch->ar_pinned || ch->ar_perm_lo <= ch->ar_bytes / 3) return 0;
    const size_t room = ch->ar_perm_lo - ch->ar_pinned;
    const size_t available = (tail - ch->pool_stride) * spans;
    const size_t per = (size_t)(c->hc_width + 2 * c->hidden + c->hc_count + 2 * c->topk) * 4;
    const int pair = ch->fixed_batch || (ch->fixed_table && stage && q38fx_fast_link(ch));
    const int min_group = pair && n < 4 * rows ? 2 * rows : 4 * rows;
    for (int g = n; g >= min_group; g = (g / (2 * rows)) * rows) {
        size_t hid = cc_moe_hid_floats(g, c->topk, 512, c->inter, c->experts) * 4;
        /* Dense products outlive the first chunk. Match the scratch
         * planner's minimum so a pair keeps the complete transfer bank. */
        if (pair && g == 2 * rows && ch->dm_hid && q38fx_in_ws(ch, ch->dm_hid) &&
            q38_cuda_option("COLI_CUDA_Q38_DENSE_CACHE", ch->q38_auto) && hid < cc_bytes(ch->dm_hid))
            hid = cc_bytes(ch->dm_hid);
        const size_t need = g * per + q38fx_pad256(hid) + stage;
        if (room >= need) break;
        if (need <= ch->ar_perm_lo - ch->ar_bytes / 3 && need - room <= available) return need;
        /* The split-group planner can move transfers into this loan and
         * use the newly idle decode bank for the hidden activations.
         * Count that buffer once. Keep the same resident floor and
         * enough room for every transfer in the layer. */
        if (stage && g == 8 * rows && ch->dm_stage && ch->dm_stage == ch->dec_stage &&
            !ch->pd_stg && !ch->rows_stg_now && !ch->verify_active &&
            !q38fx_routegate_r_env() && !getenv("COLI_CUDA_CHAIN_ROUTEGATE") &&
            !getenv("COLI_CUDA_CHAIN_LM_TAIL")) {
            const size_t fit = g * per + stage;
            const size_t compact = cc_moe_hid_floats(g, c->topk, 128, c->inter, c->experts) * sizeof(float);
            if (room < fit && fit <= ch->ar_perm_lo - ch->ar_bytes / 3 && fit - room <= available &&
                q38fx_pad256(compact) <= ch->dm_stage_size && q38fx_pad256(hid) <= stage) return fit;
        }
        /* Even the smallest useful group can miss the full layer by
         * a large margin. Keep the existing transfer bank and lend
         * only the activations and dense scratch for four chunks. */
        const size_t scratch = need - stage;
        /* A narrow fixed bank still needs several batches for every
         * projection. In a long prompt, borrowing activations alone
         * displaces experts without removing those extra passes. */
        const int narrow = ch->fixed_batch && ch->prompt_end >= 2 * q38fx_lm_rows();
        if (!narrow && stage && g == 4 * rows && room < scratch &&
            scratch <= ch->ar_perm_lo - ch->ar_bytes / 3 && scratch - room <= available)
            return scratch;
    }
    return 0;
}

static int q38fx_loan_desc(const void *av, const void *bv) {
    const Q38LoanSlot *a = av, *b = bv;
    return a->off > b->off ? -1 : a->off < b->off;
}

/* Pack whole slots in descending address order. Adjacent slots use one
 * DMA per span in each direction, including any holes between owners. */
static int q38fx_loan_pack(Q38KvLoan *loan, size_t tail, int *full) {
    *full = 0;
    if (loan->used < 1 || loan->count < 1) return 0;
    qsort(loan->slots, loan->used, sizeof *loan->slots, q38fx_loan_desc);
    int j = 0;
    for (int k = 0; k < loan->used; ++k) {
        Q38LoanSlot *s = &loan->slots[k];
        if (!s->bytes || s->bytes > tail || (k && s->off + s->bytes > loan->slots[k - 1].off)) return 0;
        Q38LoanSpan *p = &loan->spans[j];
        if (p->bytes && p->from + p->bytes - s->off > tail) {
            if (++j >= loan->count) { *full = 1; return 0; }
            p = &loan->spans[j];
        }
        p->bytes = p->bytes ? p->from + p->bytes - s->off : s->bytes;
        p->from = s->off;
        s->span = j;
    }
    loan->count = j + 1;
    return 1;
}

/* The initial estimate subtracts the movable part of the arena. A
 * movable slot can still have an owner and must then be preserved too.
 * If actual packing exhausts the suffix, try a smaller group before
 * giving up the entire pass. No transfer or ownership change has begun. */
static size_t q38fx_loan_layout(Q38KvLoan *loan, const Q38FlashChain *ch, const Cfg *c,
                                int n, int rows, size_t stage, size_t tail, size_t need) {
    while (loan->used > 0) {
        int full;
        if (q38fx_loan_pack(loan, tail, &full)) {
            const size_t start = ch->ar_perm_lo - need;
            const size_t last = loan->slots[loan->used - 1].off;
            return start < last ? start : last;
        }
        if (!full) return 0;
        /* The slots are now sorted from the end of the arena. Only
         * drop complete slots that the smaller scratch cannot touch. */
        const size_t previous = need;
        do {
            n = n / (2 * rows) * rows;
            if (n < 4 * rows) return 0;
            need = q38fx_loan_size(ch, c, n, rows, stage, tail, loan->count);
        } while (need >= previous);
        if (!need) return 0;
        const size_t start = ch->ar_perm_lo - need;
        while (loan->used && loan->slots[loan->used - 1].off + loan->slots[loan->used - 1].bytes <= start)
            --loan->used;
        for (int j = 0; j < loan->count; ++j) loan->spans[j].bytes = loan->spans[j].from = 0;
    }
    return 0;
}

static int q38fx_loan_copy(Q38FlashChain *ch, const Q38KvLoan *loan, int restore) {
    if (!cc_begin()) return 0;
    int ok = 1;
    for (int j = 0; ok && j < loan->count; ++j) {
        const Q38LoanSpan *s = loan->spans + j;
        ok = restore ? cc_copy(ch->ar_view, s->from / 4, s->buf, s->off / 4, s->bytes / 4) :
                       cc_copy(s->buf, s->off / 4, ch->ar_view, s->from / 4, s->bytes / 4);
    }
    return cc_submit(1) && ok;
}

/* A nearly complete layer already has a transfer bank. When the movable
 * arena is small, borrowing just the group workspace from future KV rows
 * can avoid rereading mapped weights even within one prompt segment. */
static int q38fx_loan_group(const Q38FlashChain *ch, int n, int rows) {
    if (rows != 2048 || n <= rows || n > 16 * rows) return 0;
    /* A bank shortened to keep fixed experts cannot stage a whole
     * layer. A half-full second chunk can share that layer. The scratch
     * planner reserves both full chunks and never borrows a live KV row. */
    if (ch->prompt_end < 2 * q38fx_lm_rows() && q38fx_fast_link(ch)) {
        if (ch->fixed_batch && n >= 2 * rows) return 1;
        if (ch->fixed_table && n >= rows + rows / 2 && q38fx_prompt_stage_loan(ch)) return 1;
    }
    if (n < 4 * rows || n % rows) return 0;
    if (ch->prompt_end >= 2 * q38fx_lm_rows())
        return n >= 8 * rows || (ch->fixed_batch && q38fx_fast_link(ch));
    return q38fx_full_stage_pair(ch) && cc_device_capability(ch->dev) == 89;
}

static int q38fx_loan_allowed(const Q38FlashChain *ch, const Model *m, int pos, int n, int rows) {
    const Cfg *c = &m->c;
    if (!ch->kv_shared || !ch->ar_pinned || !ch->ar_view || !ch->ar_soff || !ch->ar_rcls ||
        !ch->own || !ch->pool_of || !ch->pool_buf || !ch->pool_lst || !ch->pool_bi || !ch->pool_bo ||
        !ch->dm_stage || !ch->owner || !ch->vslot || !ch->busy || !ch->chg || ch->ar_n < 1 ||
        ch->ar_floor != ch->ar_perm_lo || ch->ar_scratch_active || !ch->q38_auto || ch->mtp_on ||
        ch->promo_partial || ch->promo_rate <= 0 || ch->verify_active || ch->placement.active ||
        c->layers != Q38_LAYERS || c->hc_count != 4 || c->hc_width != 10240 ||
        !q38_cuda_experts(c->hidden, c->inter, c->topk, c->experts) ||
        !q38fx_loan_group(ch, n, rows) || pos < 0 || pos > ch->prompt_end - n ||
        ch->pool_n <= 0 || ch->pool_n >= Q38_KEYS || ch->pool_nb <= 0 ||
        !cc_dev_addr_ready() || !cc_slice_ready() || !q38fx_fast_link(ch) ||
        !q38fx_moe_group_on() || !q38fx_lm32k_on() || ch->wide_group || !cc_moe_cols_ready() ||
        !cc_fetch_stage_ready() || g_q38_mux_slots > 1 || ch->mx_rows || m->mux_rows ||
        !q38_cuda_option("COLI_CUDA_Q38_GROUP_FIT", 1) || getenv("COLI_PROMPT_SEGMENT") ||
        getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") || getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS")) return 0;
    return 1;
}

/* Near the live KV boundary, shortening one forward can leave enough
 * unused rows for a full layer. Probe whole groups only, without moving
 * weights. The opener checks the actual slot layout before any copy. */
static int q38fx_loan_segment(Model *m, int pos, int n) {
    Q38FlashChain *ch = q38fx_of(m);
    const int rows = 2048;
    if (!ch || !ch->fixed_batch || n != 16 * rows || ch->prompt_end < 2 * n ||
        !q38fx_loan_allowed(ch, m, pos, n, rows)) return n;
    const size_t stage = q38fx_prompt_stage_loan(ch);
    if (!stage) return n;
    Q38KvLoan check = {0};
    for (int g = n; g >= 4 * rows; g /= 2) {
        const size_t tail = q38fx_loan_tail(&check, ch, m, pos + g);
        if (tail && q38fx_loan_size(ch, &m->c, g, rows, stage, tail, check.count)) return g;
    }
    return n;
}

/* Save all pointers before publishing the temporary pool. A rejected
 * layout leaves the original pool intact. A failed transfer aborts the
 * forward rather than allowing a table to address incomplete weights. */
static int q38fx_loan_open(Q38FlashChain *ch, Model *m, Q38KvLoan *loan, int pos, int n, int rows) {
    const Cfg *c = &m->c;
    if (!q38fx_loan_allowed(ch, m, pos, n, rows)) return 0;
    const size_t tail = q38fx_loan_tail(loan, ch, m, pos + n);
    const size_t stage = q38fx_prompt_stage_loan(ch);
    /* Reserve a whole final chunk of scratch even for a short suffix.
     * The live KV boundary above always uses the actual prompt end. */
    const int padded = (n + rows - 1) / rows * rows;
    const size_t need = q38fx_loan_size(ch, c, padded, rows, stage, tail, loan->count);
    if (!need) return 0;
    if (!ch->dm_read && !q38fx_dm_begin(ch, m, rows)) return -1;
    if (!cc_finish()) return -1;
    for (int p = 0; p < ch->npend; ++p)
        if (ch->pend[p].ticket) while (!cc_host_up_done(ch->pend[p].ticket)) if (cc_lost()) return -1;
    if (!q38fx_promote_settle(ch, m, rows)) return -1;
    if (ch->npend || ch->nchg) return 0;

    const size_t start = ch->ar_perm_lo - need;
    loan->slots = malloc((size_t)ch->ar_n * sizeof *loan->slots);
    if (!loan->slots) return 0;
    for (int r = 0; r < ch->ar_n; ++r) if (q38fx_slot_end(ch, r) > start) {
        const int k = ch->owner[r];
        if (ch->busy[r] || q38fx_slot_end(ch, r) > ch->ar_perm_lo) goto skip;
        if (k < 0) continue;
        const int i = k / c->experts;
        int64_t gb = 0, db = 0;
        if (k >= Q38_KEYS || ch->vslot[k] != r || ch->dm_res[k] != 1 ||
            !q38fx_pool_types(m, i, &gb, &db) || q38fx_slot_u(ch, i) != Q38FX_PAD(gb) ||
            q38fx_slot_d(ch, i) != 2 * Q38FX_PAD(gb) || q38fx_slot_len(ch, r) != ch->pool_lst[i]) goto skip;
        const size_t off = q38fx_slot_off(ch, r);
        loan->slots[loan->used++] = (Q38LoanSlot){off, q38fx_slot_len(ch, r), k, r, 0};
    }
    if (loan->used >= Q38_KEYS - ch->pool_n) goto skip;
    const size_t floor = q38fx_loan_layout(loan, ch, c, padded, rows, stage, tail, need);
    if (!floor || floor < ch->ar_bytes / 3) goto skip;

    const int n0 = ch->pool_n, nb = ch->pool_nb;
    int32_t *of = malloc(sizeof *of * Q38_KEYS);
    int32_t *bi = malloc(sizeof *bi * (n0 + loan->used));
    uint32_t *bo = malloc(sizeof *bo * (n0 + loan->used));
    CcBuf **buf = malloc(sizeof *buf * (nb + loan->count));
    if (!of || !bi || !bo || !buf) {
        free(of); free(bi); free(bo); free(buf);
        goto skip;
    }
    memcpy(of, ch->pool_of, sizeof *of * Q38_KEYS);
    memcpy(bi, ch->pool_bi, sizeof *bi * n0);
    memcpy(bo, ch->pool_bo, sizeof *bo * n0);
    memcpy(buf, ch->pool_buf, sizeof *buf * nb);
    for (int j = 0; j < loan->count; ++j) buf[nb + j] = loan->spans[j].buf;
    for (int j = 0; j < loan->used; ++j) {
        const Q38LoanSlot *s = &loan->slots[j];
        const Q38LoanSpan *p = &loan->spans[s->span];
        of[s->key] = n0 + j;
        bi[n0 + j] = nb + s->span;
        bo[n0 + j] = (uint32_t)(p->off + s->off - p->from);
    }
    if (!q38fx_loan_copy(ch, loan, 0)) {
        free(of); free(bi); free(bo); free(buf); free(loan->slots);
        loan->slots = NULL;
        return -1;
    }
    loan->n = n0; loan->nb = nb; loan->bi = ch->pool_bi; loan->bo = ch->pool_bo;
    loan->buf = ch->pool_buf; loan->of = ch->pool_of;
    loan->pinned = ch->ar_pinned; loan->floor = ch->ar_floor;
    ch->pool_n = n0 + loan->used; ch->pool_nb = nb + loan->count;
    ch->pool_bi = bi; ch->pool_bo = bo; ch->pool_of = of; ch->pool_buf = buf;
    ch->ar_floor = ch->ar_pinned = floor;
    for (int j = 0; j < loan->used; ++j) {
        const int k = loan->slots[j].key;
        ch->dm_res[k] = 2;
        if (!q38fx_pool_entry(ch, m, k / c->experts, n0 + j, &ch->dm_host[k])) return -1;
        q38fx_mark_chg(ch, k);
    }
    ch->stage_dirty = 1;
    return 1;
skip:
    free(loan->slots);
    loan->slots = NULL;
    return 0;
}

/* Idempotent so the error/STOP path uses exactly the same cleanup as
 * normal completion. Drop staging pointers before the next decode. */
static int q38fx_loan_close(Q38FlashChain *ch, Model *m, Q38KvLoan *loan) {
    if (!loan->buf) return 1;
    const int ok = cc_finish() && q38fx_loan_copy(ch, loan, 1);
    free(ch->pool_buf); free(ch->pool_of); free(ch->pool_bi); free(ch->pool_bo);
    ch->pool_n = loan->n; ch->pool_nb = loan->nb;
    ch->pool_bi = loan->bi; ch->pool_bo = loan->bo; ch->pool_of = loan->of; ch->pool_buf = loan->buf;
    ch->ar_pinned = loan->pinned; ch->ar_floor = loan->floor;
    q38fx_chg_clear(ch);
    for (int j = 0; j < loan->used; ++j) {
        const Q38LoanSlot *s = &loan->slots[j];
        ch->dm_res[s->key] = 1;
        q38fx_vram_entry(ch, s->slot, s->key / m->c.experts, &ch->dm_host[s->key]);
        q38fx_mark_chg(ch, s->key);
    }
    ch->stage_dirty = 1;
    ch->dm_rg_built = ch->prefill_stage_valid = 0;
    free(loan->slots);
    loan->buf = NULL;
    loan->slots = NULL;
    return ok && q38fx_promote_settle(ch, m, Q38FX_DM_ROWS + 1);
}
#endif

static int q38fx_forward_lm_run(Model *m, Q38FlashChain *ch, const int *ids, int S, int pos_base, int nlogits,
                                float *hyper_h, int want_streams, float *logit, int rows, Q38KvLoan *loan);
/* q38fx_forward_lm_run, its time in lm_all_ms */
static int q38fx_forward_lm(Model *m, Q38FlashChain *ch, const int *ids, int S, int pos_base, int nlogits,
                            float *hyper_h, int want_streams, float *logit, int rows) {
    const double t0 = now_s();
    const int aligned = S % Q38_GROUP_STEP == 0 ||
        (pos_base > 0 && ch->prompt_end == pos_base + S && q38fx_group_tail(S, Q38_GROUP_ROWS));
    ch->wide_group = ch->last_only && S >= Q38_GROUP_MIN && aligned && rows == 2048 &&
                     !want_streams && !hyper_h && S <= q38fx_large_group(m, pos_base + S) ? S : 0;
    Q38KvLoan loan = {0};
    const int opened = !hyper_h && !want_streams ? q38fx_loan_open(ch, m, &loan, pos_base, S, rows) : 0;
    int r = opened < 0 ? -1 : q38fx_forward_lm_run(m, ch, ids, S, pos_base, nlogits, hyper_h, want_streams, logit, rows, &loan);
    if (ch->lm_phase_rows) {
        ch->lm_phase_rows = 0;
        ch->stage_dirty = 1;
    }
    ch->wide_group = ch->final_group = ch->fill_tail = 0;
    if (r == 2 && !q38fx_place_finish(ch, m, 1)) r = -1;
    (void)cc_dense_cache(NULL);  /* also on cancellation or a failed first pass */
    if (ch->lm_tail_stg || ch->lm_rg_active) { (void)cc_moe_stage(NULL, 0, 0); ch->lm_tail_stg = 0; ch->lm_rg_active = 0; }
    ch->prefill_stage_valid = 0;
    if (ch->ar_scratch_active) q38fx_arena_scratch_release(ch, m);
    if (ch->ar_pinned && ch->hyper_all) q38fx_prompt_buffers_free(ch);
    if (!q38fx_loan_close(ch, m, &loan)) r = -1;
    /* A mapped cache owns the live prefix in host memory. The prefill
     * kernels' workspace can go back to the desktop before decode.
     * A captured graph must never outlive a pointer it may have used. */
    if (r == 1 && ch->kv_shared && (g_q38fx_compact || ch->fixed_batch ||
        (ch->pool_n == Q38_KEYS && ch->ar_bytes < ((size_t)2 << 30))) &&
        !ch->mtp_on && !ch->verify_active && !want_streams && !hyper_h &&
        (!ch->prompt_end || pos_base + S == ch->prompt_end) && cc_pf_release_ready() && cc_finish()) {
        q38fx_graph_invalidate(ch);
        (void)cc_ops()->pf_release();
    }
    ch->lm_all_ms += (now_s() - t0) * 1e3;
    return r;
}
static int q38fx_embed_chunk_buf(Q38FlashChain *ch, Model *m, const int *ids, int c0, int n, int pos_base,
                                 CcBuf *dst, size_t dst_row0, CcBuf *eb_buf) {
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, C = c->hc_count;
    CcBuf *ub = eb_buf ? eb_buf : ch->routed;
    float *eb = (float *)cc_ptr(ub);
    if (!eb || cc_bytes(ub) < (size_t)n * H * sizeof(float)) return 0;
    #pragma omp parallel for schedule(static) if (n >= 64)
    for (int s = 0; s < n; s++) q38_embed_row(m, ids[c0 + s], pos_base + c0 + s, eb + (size_t)s * H);
    if (q38fx_embed_bcast_on()) {
        CcPle ep = {3, n, C, H, 0, 0, 0, (int)dst_row0, 0, -1, 0, 0.f, 0, 0, 0};
        if (cc_ple(ub, dst, NULL, NULL, NULL, NULL, NULL, NULL, &ep)) return 1;
    }
    CcRegion rg_st[64], *rg = (size_t)n * C <= 64 ? rg_st : (CcRegion *)malloc((size_t)n * C * sizeof *rg);
    if (!rg) return 0;
    for (int s = 0; s < n; s++)
        for (int b = 0; b < C; b++)
            rg[s * C + b] = (CcRegion){(dst_row0 + (size_t)s) * W + (size_t)b * H, (size_t)s * H, (size_t)H};
    int ok = cc_copy_regions(dst, ub, rg, n * C);
    if (rg != rg_st) free(rg);
    return ok;
}
static int q38fx_embed_chunk(Q38FlashChain *ch, Model *m, const int *ids, int c0, int n, int pos_base, CcBuf *dst, size_t dst_row0) {
    return q38fx_embed_chunk_buf(ch, m, ids, c0, n, pos_base, dst, dst_row0, ch->routed);
}
/* Keep PinState on the card so that a cancelled prompt can roll back
 * without a round trip through host memory. */
static int q38fx_pin_d2d_save(Model *m) {
    if (!g_cuda_chain || !q38fx_pin_d2d_on() || !m) return 0;
    Q38FlashChain *ch = q38fx_of(m);
    if (!ch || !ch->ok || ch->dn_where != Q38FX_DEV || !ch->dn_base_arena || !ch->dn_snap_arena[0]) return 0;
    const size_t dn_f = cc_bytes(ch->dn_base_arena) / sizeof(float);
    if (!dn_f || cc_bytes(ch->dn_snap_arena[0]) < cc_bytes(ch->dn_base_arena)) return 0;
    const size_t pc = q38fx_ple_cells(&m->c);
    if (pc > 0 && (!ch->ple_ring || !cc_reserve(&ch->ple_pin_dev, pc * sizeof(float), CC_DEV))) return 0;
    ch->snap_valid = 0; ch->pin_d2d_valid = 0;
    int ok = cc_begin() &&
             cc_copy(ch->dn_snap_arena[0], 0, ch->dn_base_arena, 0, dn_f) &&
             (pc == 0 || cc_copy(ch->ple_pin_dev, 0, ch->ple_ring, (size_t)ch->ple_slot[0] * pc, pc)) &&
             cc_submit(1);
    if (!ok) return 0;
    if (m->ple_history) {
        ch->pin_ple_len = m->ple_history_len;
        memcpy(ch->pin_ple_hist, m->ple_history, sizeof(ch->pin_ple_hist));
    } else {
        ch->pin_ple_len = 0;
    }
    ch->pin_d2d_valid = 1;
    return 1;
}
static int q38fx_pin_d2d_restore(Model *m) {
    if (!g_cuda_chain || !m) return 0;
    Q38FlashChain *ch = q38fx_of(m);
    if (!ch || !ch->ok || !ch->pin_d2d_valid || !ch->dn_base_arena || !ch->dn_snap_arena[0]) return 0;
    const size_t dn_f = cc_bytes(ch->dn_base_arena) / sizeof(float);
    const size_t pc = q38fx_ple_cells(&m->c);
    if (pc > 0 && (!ch->ple_ring || !ch->ple_pin_dev)) return 0;
    int ok = cc_begin() &&
             cc_copy(ch->dn_base_arena, 0, ch->dn_snap_arena[0], 0, dn_f) &&
             (pc == 0 || cc_copy(ch->ple_ring, (size_t)ch->ple_slot[0] * pc, ch->ple_pin_dev, 0, pc)) &&
             cc_submit(1);
    if (!ok) return 0;
    if (m->ple_history) {
        m->ple_history_len = ch->pin_ple_len;
        memcpy(m->ple_history, ch->pin_ple_hist, sizeof(ch->pin_ple_hist));
    }
    ch->dn_where = Q38FX_DEV; ch->host_zero = 0; ch->snap_valid = 0; ch->pin_d2d_valid = 0;
    return 1;
}
static void q38fx_lm_retire(Q38FlashChain *ch, Model *m, int i, const int *idv, int n, int *nlast) {
    const Cfg *c = &m->c; const int L = c->layers, E = c->experts, K = c->topk;
    q38fx_radio_rec_routes(ch, m, i, idv, n);
    /* Only the saved history is optional. The tier and this turn need every route. */
    const int history = q38_hist_prompt();
    if (q38fx_count_prompt(ch, c, n)) q38fx_count_layer(ch, m, i, idv, n, history ? rt_counts(i) : NULL);
    else {
        for (int s = 0; s < n; s++) {
            if (history) rt_count(i, idv + s * K, K);
            if (!ch->own) qt_chain_count(i, idv + s * K, K);
        }
        for (int j = 0; j < n * K; j++) if (idv[j] >= 0) {
            q38_ehit_mark(m, i, idv[j]);
            ch->routes++;
            if (ch->dm_res[(size_t)i * E + idv[j]] >= 2) ch->pool_reads++;
            else if (!ch->dm_res[(size_t)i * E + idv[j]]) ch->host_misses++;
        }
        if (ch->own && ch->promo_rate > 0) q38fx_heat_layer_ids(ch, m, i, idv, n);
    }
    if (ch->own && ch->promo_rate > 0) {
        if (i == L - 1) q38fx_heat_tick(ch, m, n > Q38FX_DM_ROWS && q38fx_promo_shield_on() ? 16 : n);
    }
    if (i == L - 1) *nlast = n;
    ch->dn_where = Q38FX_DEV; ch->host_zero = 0;
}
/* The last projection may be shorter than a full chunk. Retire only
 * the live rows and mirror exactly those the final router produced. */
static void q38fx_retire_group(Q38FlashChain *ch, Model *m, int i, const int *idv, int gn, int rows, int *nlast) {
    const int K = m->c.topk;
    for (int j = 0; j < gn; j += rows) {
        const int count = gn - j < rows ? gn - j : rows;
        q38fx_lm_retire(ch, m, i, idv + (size_t)j * K, count, nlast);
        ch->dm_steps++; ch->mg_chunks++;
        if (j + count == gn)
            memcpy((int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K,
                   idv + (size_t)j * K, (size_t)count * K * sizeof(int));
    }
}
static int q38fx_forward_lm_run(Model *m, Q38FlashChain *ch, const int *ids, int S, int pos_base, int nlogits,
                                float *hyper_h, int want_streams, float *logit, int rows, Q38KvLoan *loan) {
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, L = c->layers, V = c->vocab, K = c->topk;
    int half = c->rotary_dim / 2;
    ch->hyp = NULL; ch->hoff = 0;
    int SEG = ch->wide_group ? ch->wide_group : (q38fx_lm_rows() / rows > 0 ? q38fx_lm_rows() / rows : 1) * rows;
    int seg = (q38fx_lm32k_on() && S > SEG && S <= SEG + rows) ? S : (S < SEG ? S : SEG);
    if (q38fx_lm32k_on() && seg == S && S > SEG) SEG = S;
    if (g_q38fx_mapped_stage && ch->kv_shared && ch->pool_n == Q38_KEYS && rows == 2048 && seg > 2 * rows)
        SEG = seg = 2 * rows;
    int loaned_ok = q38fx_arena_scratch_borrow(ch, m, &seg, rows);
    if (loaned_ok && seg < SEG) SEG = seg;
    if (!q38fx_dm_begin(ch, m, rows)) return cc_lost() ? -1 : 0;
    if (q38fx_dm_tab(ch, rows) != ch->dm_tabb) return 0;   /* nothing stages: the chunks read it either way */
    q38fx_ret_unbind(ch, 1);
    int hyb = 0;
    for (int i = 0; i < L; i++) hyb |= ch->dm_part[i];
    int gr_evicted = 0;
    /* A temporary loan can replace the small bank with a complete
     * layer. Use that layer for as many rows as the loan can hold. */
    const int narrow = !hyb && ch->kv_shared && rows == 2048 && ch->dm_stage && !ch->dm_stage_saved &&
                       ((ch->fixed_batch && ch->ar_pinned) || (g_q38fx_mapped_stage && ch->pool_n == Q38_KEYS));
    /* The small bank works best in pairs unless the entire four-chunk
     * activation fits. Never extend a loan or reuse a live KV window. */
    int window_input = 0;
    if (narrow && seg > 2 * rows) {
        size_t avail = 0, total = 0;
        const int group = 4 * rows;
        const size_t bytes = (size_t)group * H * sizeof(float);
        const int idle = !loaned_ok && seg >= group && ch->kv_window_v && !ch->kv_next && !ch->kv_want &&
            !ch->dm_stage_down && !ch->placement.active && !ch->mtp_on && !ch->verify_active &&
            !ch->mg_x && !ch->mg_y && ch->hyper && cc_slice_ready() &&
            cc_bytes(ch->kv_window_v) >= bytes && cc_bytes(ch->hyper) >= bytes &&
            q38fx_group_cols(ch, m, group) >= 128 && !getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") &&
            !getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS") && q38_cuda_option("COLI_CUDA_Q38_GROUP_FIT", 1);
        if (idle && !coli_cuda_mem_info(ch->dev, &avail, &total)) avail = 0;
        SEG = seg = q38fx_standalone_rows(c, rows, seg, avail);
    }
    if (!loaned_ok) for (;;) {
        const size_t need = (size_t)seg * W * 4;
        if (ch->hyper_all && cc_bytes(ch->hyper_all) < need) { cc_free(ch->hyper_all); ch->hyper_all = NULL; }
        if (seg > 4 * rows && rows == 2048 && !ch->hyper_all && !hyb && ch->kv_shared &&
            ch->ar_pinned && !ch->mg_x && !ch->mg_y && ch->dm_fifo_built && !ch->dm_stage_down &&
            q38fx_staged_group_allowed(ch, seg, rows) && q38fx_moe_group_on() &&
            !getenv("COLI_CUDA_CHAIN_MOE_GROUP_MAX") && !getenv("COLI_CUDA_CHAIN_LAYERWISE_ROWS") &&
            q38_cuda_option("COLI_CUDA_Q38_GROUP_FIT", 1)) {
            size_t avail = 0, total = 0;
            if (coli_cuda_mem_info(ch->dev, &avail, &total) && !q38fx_segment_room(c, rows, need, avail)) {
                SEG = (seg / (2 * rows)) * rows;
                if (SEG < 4 * rows) SEG = 4 * rows;
                seg = SEG;
                continue;
            }
        }
        if (cc_reserve(&ch->hyper_all, need, CC_DEV)) break;
        if (!gr_evicted) {
            gr_evicted = 1;
            int had = 0;
            for (int gi = 0; gi < Q38FX_GRAPH_SLOTS; gi++) if (ch->gr_slots[gi].exec) { had = 1; break; }
            if (had) { q38fx_graph_invalidate(ch); continue; }
        }
        if (seg <= 2 * rows) return 0;
        SEG = ((seg / 2) / rows > 0 ? (seg / 2) / rows : 1) * rows;
        seg = S < SEG ? S : SEG;
    }
    if (hyb && !q38fx_lmh_ok(ch, m, seg)) return cc_lost() ? -1 : 0;   /* a hybrid layer: the chunks' host steps */
    int output_rows = loaned_ok ? ch->ar_output_rows :
                      !hyb && !narrow && S > seg ? q38fx_phase_output(ch, m, seg, rows) : 0;
    if (!loaned_ok && narrow && seg == 4 * rows) {
        const size_t bytes = (size_t)seg * H * sizeof(float);
        CcBuf *in = cc_slice(ch->kv_window_v, 0, bytes);
        CcBuf *out = cc_slice(ch->hyper, 0, bytes);
        if (in && out) {
            ch->mg_x = in;
            ch->mg_y = out;
            ch->ar_min_cols = 128;
            output_rows = seg;
            window_input = 1;
        } else {
            cc_free(in); cc_free(out);
            SEG = seg = 2 * rows;
        }
    }
    /* The residuals live in hyper_all until this layer-major pass ends.
     * Two input and output chunks fit in the otherwise idle chunk buffer.
     * output_rows keeps the angle upload off the same storage. */
    if (!loaned_ok && narrow && !output_rows && seg == 2 * rows &&
        !ch->mg_x && !ch->mg_y && ch->hyper_all && ch->hyper && cc_slice_ready() &&
        !ch->verify_active && cc_bytes(ch->hyper) >= (size_t)2 * seg * H * sizeof(float)) {
        const size_t bytes = (size_t)seg * H * sizeof(float);
        CcBuf *in = cc_slice(ch->hyper, 0, bytes);
        CcBuf *out = cc_slice(ch->hyper, bytes, bytes);
        if (in && out) {
            ch->mg_x = in;
            ch->mg_y = out;
            output_rows = seg;
        } else {
            cc_free(in);
            cc_free(out);
        }
    }
    int async_pf = q38fx_prefill_async_on() && cc_win_ready() && !hyb;
    if (async_pf) {
        const int rdim = c->rotary_dim > 0 ? c->rotary_dim : 2;
        const int nbmax = m->kv_cap / (c->idx_ratio > 0 ? c->idx_ratio : 1) + 1;
        for (int u = 0; u < 4 && async_pf; u++) {
            if (half && !cc_reserve(&ch->cs_win[u], (size_t)ch->rows * rdim * 4, CC_UP)) async_pf = 0;
            if (async_pf && !cc_reserve(&ch->pcs_win[u], (size_t)nbmax * rdim * 4, CC_UP)) async_pf = 0;
            if (async_pf && !cc_reserve(&ch->dm_idsd_win[u], (size_t)ch->rows * K * 4, CC_DOWN)) async_pf = 0;
        }
    }
    int nlast = 0;   /* the rows of the last chunk: each layer's routes in dm_idsd are its */
    float *cs_all = half ? malloc((size_t)S * half * 2 * sizeof(float)) : NULL;   /* every row's angles, once */
    if (half && !cs_all) return 0;
    if (half) {
        float pow_st[256], *pow_tab = half <= 256 ? pow_st : (float *)malloc((size_t)half * sizeof(float));
        if (!pow_tab) { free(cs_all); return 0; }
        for (int j = 0; j < half; j++) pow_tab[j] = powf(c->theta, (float)(2 * j) / c->rotary_dim);
        const int cs_omp = q38fx_cs_omp_on();
        #pragma omp parallel for schedule(static) if (S >= 64 && cs_omp)
        for (int r = 0; r < S; r++) {
            float *row = cs_all + (size_t)r * half * 2;
            const float pos = (float)(pos_base + r);
            for (int j = 0; j < half; j++) {
                float ang = pos / pow_tab[j];
                row[2 * j] = cosf(ang);
                row[2 * j + 1] = sinf(ang);
            }
        }
        if (pow_tab != pow_st) free(pow_tab);
    }
    Q38Fill fill = {0};
    ch->fill_tail = ch->final_group = 0;

    int last_seg_mode = 0;
    for (int g0 = 0, gn = 0; g0 < S; g0 += gn) {   /* a segment: its rows' streams up, the first staged layer's copy */
        gn = (q38fx_lm32k_on() && S - g0 <= SEG + rows && cc_bytes(ch->hyper_all) >= (size_t)(S - g0) * W * 4)
             ? (S - g0) : (S - g0 < SEG ? S - g0 : SEG);
        /* Give an isolated final chunk a partner without changing the
         * boundaries used by attention and the recurrent layers. */
        if (window_input && gn > SEG) gn = SEG;
        if ((ch->ar_output_rows || window_input) && S - g0 > SEG && S - g0 <= SEG + rows) gn = SEG - rows;
        const int standalone_pair = gn == S && q38fx_standalone_pair(ch, rows, gn);
        const int thin = (ch->dm_fifo_built && (S > gn || ch->dm_stage_down) && q38fx_split_fifo(ch, rows, gn)) ||
                         (loan->buf && q38fx_loan_fifo(ch, rows, gn));
        const int fifo = !hyb && (thin || standalone_pair || q38fx_group_fifo(ch, rows, gn)) && q38fx_moe_group_on() &&
                         cc_moe_cols_ready() && q38fx_moe_group_rows(ch, m, g0, g0 + gn, rows) == gn;
        /* With only a small fraction of a layer staged, route the
         * complete group before fetching its weights in batches. */
        const int batch = (!hyb && q38fx_routed_pair(ch, m, S, gn, rows)) ||
                          (narrow && gn <= (window_input ? 4 : 2) * rows) ||
                          (g_q38fx_compact && ch->kv_shared && ch->ar_pinned && gn <= Q38FX_WINDOW_GROUP);
        const int backed_io = ch->ar_output_rows && (ch->ar_input_rows ||
            (ch->ar_output_rows == 2 * rows && ch->lm_gu_tail));
        const int lm_t = batch ? gn : (fifo || backed_io) ? 0 : q38fx_lm_tail_for(ch, m);
        const int tail_stg = (lm_t > 0 && gn <= rows + lm_t && !hyb && ch->dm_stage && ch->pool_of &&
                              cc_moe_stage_ready() && ch->dm_fmt >= 100 &&
                              (gn <= rows || (q38fx_moe_group_on() && cc_moe_cols_ready() &&
                                              q38fx_moe_group_rows(ch, m, g0, g0 + gn, rows) == gn)));
        /* A declined group can start routing before attention ends.
         * Give the window back before that path reserves its own input. */
        if (window_input && !tail_stg) {
            cc_free(ch->mg_x); ch->mg_x = NULL;
            window_input = 0;
        }
        const int rg_max = fifo ? 0 : q38fx_routegate_max_s();
        const Q38FetchLimit limit = q38fx_prefetch_limit(ch, 0, q38fx_routegate_r_env());
        int rg_seg = (!tail_stg && !hyb && rg_max > 0 && gn > rows + lm_t && gn <= rg_max &&
                      ch->dm_stage && ch->pool_of && cc_moe_stage_ready() && cc_moe_cols_ready() &&
                      cc_fetch_stage_ready() && cc_slice_ready() && ch->dm_fmt >= 100 &&
                      q38fx_moe_group_on() && q38fx_moe_group_rows(ch, m, g0, g0 + gn, rows) == gn);
        if (rg_seg) {
            if (!ch->dm_rg_built || ch->dm_rg_built_sz != ch->dm_stage_size ||
                ch->dm_rg_built_r != limit.experts || ch->dm_rg_built_mb != limit.mib)
                rg_seg = q38fx_rg_table_build(ch, m, 0, limit);
            if (rg_seg && ch->dm_rg_nlayers <= 0) rg_seg = 0;
        }
        /* A speculative placement would disable the two projection
         * passes when this loan covers the entire request. */
        if (!backed_io && !loan->buf && !g0 && gn == S &&
            ch->placement.prior && !hyb && !tail_stg && (rg_seg || ch->dm_fifo_built))
            q38fx_place_begin(ch, m, gn, 0);
        const int phase = !hyb && !tail_stg ? q38fx_phase_group(ch, m, gn, rows, output_rows) : 0;
        const int rebuild = !!phase != !!ch->lm_phase_rows ||
                            (phase && ch->lm_gu_output != cc_dev_addr(ch->mg_y));
        ch->lm_phase_rows = phase;
        if (rebuild && !q38fx_stage_table(ch, m)) {
            ch->stage_dirty = 1;
            free(cs_all);
            return -1;
        }
        if (phase) rg_seg = 0;
        ch->lm_tail_stg = tail_stg;
        ch->lm_rg_active = rg_seg;
        /* Down overwrites gate/up. No complete expert survives for D2D. */
        last_seg_mode = rg_seg ? 2 : (!phase && !tail_stg && !hyb ? 1 : 0);
        const int early = q38_cuda_option("COLI_CUDA_Q38_EARLY_ROUTE", ch->q38_auto) &&
            !hyb && !tail_stg && !ch->mtp_on &&
            g_q38_mux_slots <= 1 && g_q38_gguf && (ch->ar_scratch_active || standalone_pair ||
            (output_rows && (phase || q38fx_stream_output(ch)))) && cc_s1_ready() &&
            c->layers == 48 && H == 2560 && c->hc_count == 4 && K == 10 && c->experts == 512 &&
            rows == 2048 && gn > rows &&
            (gn % rows == 0 || (gn % rows > 128 && !ch->placement.active && ch->q38_auto)) &&
            (phase ? phase == gn : q38fx_moe_group_rows(ch, m, g0, g0 + gn, rows) == gn);
        /* Later segments no longer admit experts. Their route IDs can
         * still be copied as a group. This lets the next attention input
         * consume the shared and routed results in one normalization pass. */
        const int join = early && q38_cuda_option("COLI_CUDA_Q38_JOIN_GROUP", ch->q38_auto) &&
                         !q38fx_df(m) && !hyper_h && !want_streams && cc_moe_hc_apply_ready() && cc_slice_ready() &&
                         q38fx_join_ids(ch, gn, K);
        const size_t cs_row_bytes = (size_t)half * 2 * sizeof(float);
        const int cs_nchunks = (gn + rows - 1) / rows;
        int cs_dev_ok = (!output_rows && q38fx_cs_dev_on() && half > 0 && cc_slice_ready() && ch->hyper &&
                         cs_nchunks > 0 && cs_nchunks <= 32 &&
                         ((size_t)rows * cs_row_bytes & 255u) == 0 &&
                         cc_bytes(ch->hyper) >= (size_t)gn * cs_row_bytes);
        CcBuf *cs_slices[32];
        int cs_nsl = 0;
        if (cs_dev_ok) {
            for (int ci = 0; ci < cs_nchunks; ci++) {
                int c0 = g0 + ci * rows, n = g0 + gn - c0 < rows ? g0 + gn - c0 : rows;
                cs_slices[ci] = cc_slice(ch->hyper, (size_t)(c0 - g0) * cs_row_bytes, (size_t)n * cs_row_bytes);
                if (!cs_slices[ci]) { cs_dev_ok = 0; break; }
                cs_nsl = ci + 1;
            }
            if (!cs_dev_ok) { for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]); cs_nsl = 0; }
        }
        if (!q38fx_frame_begin(ch) ||
            (cs_dev_ok && !cc_write(ch->hyper, 0, cs_all + (size_t)g0 * half * 2, (size_t)gn * cs_row_bytes)) ||
            (hyper_h && !cc_write(ch->hyper_all, 0, hyper_h + (size_t)g0 * W, (size_t)gn * W * 4)) ||
            !q38fx_push_state(ch, m, pos_base + g0) ||
            (rg_seg ? !q38fx_rg_stage_from(ch, m, 0) : (!tail_stg && !q38fx_stage_from(ch, m, 0))) ||
            !cc_submit(0)) {
            for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]);
            if (ch->lm_tail_stg || ch->lm_rg_active) { (void)cc_moe_stage(NULL, 0, 0); ch->lm_tail_stg = 0; ch->lm_rg_active = 0; }
            free(cs_all); return -1;
        }
        for (int i = 0; i < L; i++) {
            /* a served prompt's STOP or CANCEL between two layers (prompt_break.h): 2, the caller
             * declines the step and q38_serve_prefill puts back the state it copied */
            if (coli_prompt_break()) {
                cc_finish();
                for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]);
                if (ch->lm_tail_stg || ch->lm_rg_active) { (void)cc_moe_stage(NULL, 0, 0); ch->lm_tail_stg = 0; ch->lm_rg_active = 0; }
                free(cs_all); return 2;
            }
            Layer *l = &m->L[i];
            const double ta = now_s();
            const int p1_early = async_pf && q38fx_p1_early_async_on() && (!c->is_attn[i] || q38fx_kv_lazy_on());
            /* The first pass has no routed products. All users of dm_hid
             * before and after the loan run in submission order on the main stream. */
            CcBuf *front = NULL;
            const size_t keep = (size_t)384 << 20;
            const int suffix = i == Q38_LAYERS - 1 && join && ch->last_only && gn == S &&
                               q38fx_fill_suffix(ch, pos_base + S, gn, rows);
            int fg, fd;
            const int refill = suffix && !ch->placement.active && ch->dm_fifo_built && ch->dm_frn[i] > 0 &&
                               cc_fetch_stage_ready() && q38fx_prefill_d2d_mode() && cc_host_up_ready() &&
                               cc_dev_addr_ready() && q38_cuda_option("COLI_CUDA_MOE_HCM", 1) &&
                               qt_chain_layer_format(i, &fg, &fd) && q38_cuda_expert_formats(fg, fd);
            if (i == Q38_LAYERS - 1 && join && ch->last_only && gn == S && (ch->wide_group || refill) &&
                ch->ar_hid_loan && ch->dm_hid && cc_bytes(ch->dm_hid) > keep) {
                ch->final_group = 1;
                fill.suffix_rows = suffix ? q38fx_fill_rows(gn, rows) : 0;
                // Keep a disjoint prefix for the last dense products and the
                // short expert pass. Its cached device pointer outlives the view.
                front = cc_slice(ch->dm_hid, 0, keep);
                if (front && !q38fx_fill_slots(ch, m, &fill, ch->dm_hid, keep, cc_bytes(ch->dm_hid), gn)) {
                    cc_free(front);
                    for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]);
                    free(cs_all);
                    return -1;
                }
            }
            int cached = 0;
            if (gn >= 2 * rows && rows == 2048 && ch->dm_hid &&
                q38_cuda_option("COLI_CUDA_Q38_DENSE_CACHE", ch->q38_auto)) {
                if (!q38fx_in_ws(ch, ch->dm_hid)) cached = cc_dense_cache(front ? front : ch->dm_hid);
                else if (!hyb && !front && q38fx_dense_window(ch, c, i, join, pos_base + g0) &&
                         q38fx_fast_link(ch) && cc_dense_cache(ch->kv_window_v)) {
                    ch->kv_next = ch->kv_window_end = 0;
                    cached = 1;
                }
            }
            cc_free(front);
            // The first chunk records the actual unsplit product. The
            // backend checks both operands and the recurrence before use.
            const int project_z = cached && !c->is_attn[i] && cc_dnrec_z_ready() &&
                                  q38_cuda_option("COLI_CUDA_Q38_DN_Z", ch->q38_auto) &&
                                  q38_cuda_hcm(cc_device_capability(ch->dev) / 10);
            const int p1_u2_l0 = p1_early && (i == 0 && !hyper_h) && ch->routed && ch->dm_hy &&
                                 cc_bytes(ch->routed) >= (size_t)rows * H * sizeof(float) &&
                                 cc_bytes(ch->dm_hy) >= (size_t)rows * H * sizeof(float);
            const size_t ple_raw_need = (c->ngram_heads > 0 && c->ngram_head_dim > 0)
                                        ? (size_t)rows * (size_t)c->ngram_heads * (size_t)((c->ngram_head_dim / 32) * 18) : 0;
            const int p1_u2_ple = p1_early && (i == c->ple_layer) && q38fx_ple_direct_able(m) && !ch->mx_rows &&
                                  ple_raw_need > 0 && ch->emb && ch->routed &&
                                  cc_bytes(ch->emb) >= ple_raw_need && cc_bytes(ch->routed) >= ple_raw_need;
            const int p1_win_n = (p1_u2_l0 || p1_u2_ple) ? 2 : 4;
            const int p1_async = p1_u2_l0 || p1_u2_ple ||
                                 (async_pf && !(i == 0 && !hyper_h) && (i != c->ple_layer) && (!c->is_attn[i] || q38fx_kv_lazy_on()));
            /* A joined layer queues a full expert group after its last routing
             * chunk. Register the next unused host plane behind that longer
             * batch, before waiting for its IDs. Keep the existing chunk
             * overlap for unjoined layers and the final output layer. */
            const int pin_plane = p1_async && ch->kv_made < ch->kv_want;
            const int pin_after_group = pin_plane && join && i + 1 < L && gn >= 8 * rows;
            CcBuf *orig_cs = ch->cs, *orig_pcs = ch->pcs;
            int p1_ci = 0, kv_ahead = 0;
            for (int c0 = g0; c0 < g0 + gn; c0 += rows, p1_ci++) {
                int n = g0 + gn - c0 < rows ? g0 + gn - c0 : rows, pb = pos_base + c0;
                const int u = p1_ci % p1_win_n;
                if (p1_async) {
                    if (p1_ci >= p1_win_n) {
                        double tw = now_s();
                        int wok = cc_win_wait(u);
                        m->timers.seconds[Q38_TM_DENSE_MATMUL] += now_s() - tw; ch->wait_ms += (now_s() - tw) * 1e3;
                        if (!wok) { ch->cs = orig_cs; ch->pcs = orig_pcs; for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]); free(cs_all); return -1; }
                    }
                    if (half && !cs_dev_ok) ch->cs = ch->cs_win[u];
                    if (c->is_attn[i]) ch->pcs = ch->pcs_win[u];
                }
                if (half && cs_dev_ok) ch->cs = cs_slices[p1_ci];
                if (!q38fx_frame_begin(ch)) { ch->cs = orig_cs; ch->pcs = orig_pcs; for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]); free(cs_all); return -1; }
                if (half && !cs_dev_ok) memcpy(cc_ptr(ch->cs), cs_all + (size_t)c0 * half * 2, (size_t)n * half * 2 * sizeof(float));
                ch->hyp = ch->hyper_all; ch->hoff = c0 - g0;   /* the chunk's streams where they wait, in place */
                int ok = 1;
                if (!p1_ci && join && !ch->placement.active && ch->kv_window_k) {
                    kv_ahead = q38fx_kv_prefetch(ch, c, i + 1, pb);
                    ok = kv_ahead >= 0;
                }
                if (ok && i == 0 && !hyper_h) {
                    CcBuf *eb_b = (p1_u2_l0 && (u == 1)) ? ch->dm_hy : ch->routed;
                    ok = q38fx_embed_chunk_buf(ch, m, ids, c0, n, pos_base, ch->hyper_all, (size_t)(c0 - g0), eb_b);
                }
                int projected = 0;
                if (ok && join && i > 0) ok = q38fx_join_group(ch, m, i, c0 - g0, n, &projected);
                if (ok && i == c->ple_layer) {
                    CcBuf *pl_b = (p1_u2_ple && (u == 1)) ? ch->routed : ch->emb;
                    q38fx_ple_rows_buf(m, ids, c0, n, ch->host_emb, pl_b);
                    ok = q38fx_ple_ex_buf(ch, m, n, c0, 0, 0, pl_b);
                }
                if (projected != CC_HC_MIXED)
                    ok = ok && q38fx_gr_read_ex(ch, m, &l->attn_gr, ch->o_an[i], n, projected ? NULL : ch->inj_a,
                                                 join && i > 0 && i != c->ple_layer);
                ok = ok && (c->is_attn[i] ? q38fx_attention(ch, m, l, i, n, pb) :
                                                   q38fx_deltanet_ex(ch, m, l, i, n, c0, 0, project_z && p1_ci > 0));
                ok = ok && (early ? q38fx_group_route(ch, m, l, i, c0 - g0, n, 1)
                                  : q38fx_gr_apply(ch, m, ch->inj_a, n));
                /* Without a placement pass, the last routing chunk can
                 * publish the group's IDs before the expert products begin.
                 * The chunk fence already protects the host destination. */
                if (join && !ch->placement.active && i + 1 < L && c0 + n == g0 + gn)
                    ok = ok && cc_copy(ch->placement.info, CC_ROWS_HEADER / 4, ch->mg_ids, 0, (size_t)gn * K);
                if (ok && kv_ahead > 0 && c0 + n == g0 + gn) {
                    ok = cc_fetch_wait();
                    if (ok) { ch->kv_window_layer = i + 1; ch->kv_window_end = pos_base + g0; }
                }
                if (p1_async) {
                    ok = ok && cc_submit(0) && cc_win_mark(u);
                } else {
                    double t0 = now_s();
                    ok = ok && cc_submit(1);
                    m->timers.seconds[Q38_TM_DENSE_MATMUL] += now_s() - t0; ch->wait_ms += (now_s() - t0) * 1e3;
                }
                if (!ok) { ch->cs = orig_cs; ch->pcs = orig_pcs; for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]); free(cs_all); return -1; }
                if (pin_plane && !pin_after_group && c0 + n == g0 + gn)
                    q38fx_kv_build_plane(ch);
                if (ch->final_group && i == L - 1 && c0 - g0 < gn / 2 && c0 - g0 + n >= gn / 2 && fill.used &&
                    !q38fx_fill_slots(ch, m, &fill, ch->hyper_all, 0, (size_t)(gn / 2) * W * 4, gn / 2)) {
                    ch->cs = orig_cs; ch->pcs = orig_pcs;
                    for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]);
                    free(cs_all);
                    return -1;
                }
                q38fx_kv_down(ch, m, i, n, pb);
                if (c->is_attn[i]) ch->kv_valid[i] = pb + n;
            }
            ch->cs = orig_cs; ch->pcs = orig_pcs;
            if (i == Q38_LAYERS - 1 && fill.used && !cc_finish()) {
                for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]);
                free(cs_all);
                return -1;
            }
            if (cached) (void)cc_dense_cache(NULL);
            if (ch->ar_window_io || window_input) ch->kv_window_end = ch->kv_next = 0;
            ch->lm_attn_ms += (now_s() - ta) * 1e3;
            const double tm = now_s();
            const int hyb_i = hyb && ch->dm_part[i];   /* Q38_LM_HYBRID: its routes first, its misses staged once */
            if (hyb_i && !q38fx_lmh_routes(ch, m, l, i, g0, gn, rows)) { for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]); free(cs_all); return -1; }
            if (ch->lm_tail_stg || ch->lm_rg_active) {
                CcBuf *sbuf = ch->lm_rg_active ? ch->dm_stage_rg : ch->dm_stage;
                size_t ssz = sbuf ? cc_bytes(sbuf) : 0;
                size_t lst = q38fx_lstride(ch, i);
                int nsl = (lst > 0 && ssz > CC_MOE_STAGE_MAP) ? (int)((ssz - CC_MOE_STAGE_MAP) / lst) : 0;
                if (nsl > 512) nsl = 512;
                const int keep = (ch->lm_rg_active && ch->placement.active) ||
                                 q38fx_reuse_route_map(ch, nsl, 0) ? Q38_STAGE_KEEP_MAP : 0;
                if (cc_moe_stage_prompt(nsl > 0 ? sbuf : NULL, nsl > 0 ? lst : 0, nsl, keep) && nsl > 0 && ch->lm_rg_active)
                    q38fx_down_arm(ch, m, i);
                ch->pd_stg = 0;
            }
            if (join && i + 1 < L) {
                Q38Placement *p = &ch->placement;
                if (!q38fx_moe_group(ch, m, l, i, g0, g0, gn, rows, 1, 1, 1)) {
                    for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]);
                    free(cs_all); return -1;
                }
                if (pin_after_group) q38fx_kv_build_plane(ch);
                /* The admission pass has already synchronized its copy of the
                 * route IDs. A layer ineligible for admission needs a copy here.
                 * Account in original chunk order, including the final ID mirror. */
                const int ids_ready = p->active
                    ? p->layer == i || (cc_begin() && cc_copy(p->info, CC_ROWS_HEADER / 4, ch->mg_ids, 0, (size_t)gn * K)
                                        && cc_submit(1))
                    : !p1_async || cc_win_wait((p1_ci - 1) % p1_win_n);
                if (!ids_ready) {
                    for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]);
                    free(cs_all); return -1;
                }
                const int *idv = (const int *)cc_ptr(p->info) + CC_ROWS_HEADER / 4;
                q38fx_retire_group(ch, m, i, idv, gn, rows, &nlast);
                ch->lm_moe_ms += (now_s() - tm) * 1e3;
                continue;
            }
            const int p2_async = async_pf && !hyb_i && !(want_streams && i == L - 1);
            int p2_ci = 0, p2_wn[4] = {0, 0, 0, 0};
            for (int c0 = g0, gs = g0, ge = g0; c0 < g0 + gn; c0 += rows, p2_ci++) {
                int n = g0 + gn - c0 < rows ? g0 + gn - c0 : rows;
                const int u = p2_ci & 3;
                if (p2_async && p2_ci >= 4) {
                    double tw = now_s();
                    int wok = cc_win_wait(u);
                    m->timers.seconds[Q38_TM_DENSE_MATMUL] += now_s() - tw; ch->wait_ms += (now_s() - tw) * 1e3;
                    if (!wok) { free(cs_all); return -1; }
                    q38fx_lm_retire(ch, m, i, (const int *)cc_ptr(ch->dm_idsd_win[u]), p2_wn[u], &nlast);
                }
                if (c0 >= ge) {   /* the next chunks' routed experts in one call (q38fx_moe_group_rows), or this chunk's alone */
                    const int left = g0 + gn - c0;
                    const int G = early ? gn : phase ? q38fx_phase_take(left, rows, phase) :
                                  hyb_i ? 0 : q38fx_moe_group_rows(ch, m, c0, g0 + gn, rows);
                    gs = c0; ge = G > 0 ? c0 + G : c0;
                    if (G > 0 && !q38fx_moe_group(ch, m, l, i, c0, g0, G, rows, c0 == g0, c0 + G >= g0 + gn, early)) { free(cs_all); return -1; }
                }
                if (!q38fx_frame_begin(ch)) { free(cs_all); return -1; }
                ch->hyp = ch->hyper_all; ch->hoff = c0 - g0;
                CcBuf *ids_dst = p2_async ? ch->dm_idsd_win[u] : ch->dm_idsd;
                const size_t ids_off = p2_async ? 0 : (size_t)i * ch->rows * K;
                int ok = 1, apply_done = 0;
                if (c0 < ge && ch->final_group && i == L - 1 && ch->last_only && c0 + n <= S - nlogits) {
                    // Only the route accounting still consumes these rows.
                    ch->dm_steps++; ch->mg_chunks++;
                    ok = cc_copy(ids_dst, ids_off, ch->mg_ids, (size_t)(c0 - gs) * K, (size_t)n * K);
                    apply_done = 1;
                } else if (c0 < ge) {
                    if (q38fx_moe_hc_apply_fused_on() && cc_moe_hc_apply_ready() && cc_slice_ready()) {
                        int fr = q38fx_moe_group_take_fused(ch, m, l, i, c0 - gs, n, c0 - g0, hyb_i, ids_dst, ids_off);
                        if (fr >= 0) { ok = fr; apply_done = 1; }
                        else ok = q38fx_moe_group_take(ch, m, l, i, c0 - gs, n, ids_dst, ids_off);
                    } else {
                        ok = q38fx_moe_group_take(ch, m, l, i, c0 - gs, n, ids_dst, ids_off);
                    }
                } else if (hyb_i) ok = ok && q38fx_gr_read(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m) && q38fx_lmh_chunk(ch, m, l, i, n);
                else ok = ok && q38fx_gr_read(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m) &&
                          q38fx_dm_layer_lm(ch, m, l, i, n, c0 == g0, c0 + n >= g0 + gn, ids_dst, ids_off);
                if (ok && !apply_done) ok = q38fx_moe_apply(ch, m, n, ch->dm_y);
                if (ok) q38fx_df_tap(m, ch, i, n, c0 - g0);
                if (ok && want_streams && i == L - 1) ok = cc_copy(ch->hypd, 0, ch->hyper_all, (size_t)(c0 - g0) * W, (size_t)n * W);   /* q38fx_forward reserved it */
                int lo0 = S - nlogits > c0 ? S - nlogits - c0 : 0, lo_n = n - lo0;
                if (ok && i == L - 1 && lo0 < n && c0 + n > S - nlogits) {
                    int dst = c0 + lo0 - (S - nlogits);
                    ok = q38fx_gr_read(ch, m, &m->final_gr, ch->o_fn, n, NULL) &&
                         q38fx_vocab(ch, m, (size_t)lo0 * H, dst, lo_n, 0);
                }
                if (p2_async) {
                    ok = ok && cc_submit(0) && cc_win_mark(u);
                    if (!ok) { free(cs_all); return -1; }
                    p2_wn[u] = n;
                } else {
                    double t0 = now_s();
                    ok = ok && cc_submit(1);   /* the frame's stream: the next staged layer's copy goes on beside the next frames */
                    m->timers.seconds[Q38_TM_DENSE_MATMUL] += now_s() - t0; ch->wait_ms += (now_s() - t0) * 1e3;
                    if (!ok || (hyb_i && cc_host_wait_gave_up(ch->dm_hfl, "qwen38"))) { if (hyb_i) q38fx_lmh_end(ch); free(cs_all); return -1; }
                    if (want_streams && i == L - 1) memcpy(hyper_h + (size_t)c0 * W, cc_ptr(ch->hypd), (size_t)n * W * 4);   /* the frame is done */
                    q38fx_lm_retire(ch, m, i, (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K, n, &nlast);
                }
            }
            if (p2_async) {
                const int r0 = p2_ci > 4 ? p2_ci - 4 : 0;
                for (int r = r0; r < p2_ci; r++) {
                    const int u = r & 3;
                    double tw = now_s();
                    int wok = cc_win_wait(u);
                    m->timers.seconds[Q38_TM_DENSE_MATMUL] += now_s() - tw; ch->wait_ms += (now_s() - tw) * 1e3;
                    if (!wok) { free(cs_all); return -1; }
                    const int *idv = (const int *)cc_ptr(ch->dm_idsd_win[u]);
                    q38fx_lm_retire(ch, m, i, idv, p2_wn[u], &nlast);
                    if (r == p2_ci - 1)
                        memcpy((int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K, idv, (size_t)p2_wn[u] * K * sizeof(int));
                }
            }
            if (hyb_i) q38fx_lmh_end(ch);
            else ch->lm_moe_ms += (now_s() - tm) * 1e3;
        }
        if (q38fx_df(m)) {   /* the segment's rows into the drafter's cache */
            if (!q38fx_frame_begin(ch)) { for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]); free(cs_all); return -1; }
            ch->hyp = NULL; ch->hoff = 0;
            q38fx_df_ctx(m, gn, pos_base + g0);
            if (!cc_submit(0)) { for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]); free(cs_all); return -1; }
        }
        for (int k = 0; k < cs_nsl; k++) cc_free(cs_slices[k]);
    }
    if (ch->lm_tail_stg || ch->lm_rg_active) { (void)cc_moe_stage(NULL, 0, 0); ch->lm_tail_stg = 0; ch->lm_rg_active = 0; }
    free(cs_all);
    if (!cc_finish()) return -1;
    if (!q38fx_place_finish(ch, m, 0)) return -1;
    /* All kernels using the loan have finished. Return hot experts to
     * those empty slots before the first decode. No D2D promotion may
     * reference the temporary staging addresses after the release. */
    const int seed_pair = ch->ar_scratch_active && ch->ar_view && !ch->dm_stage_saved &&
        !ch->dm_stage_down && q38fx_split_fifo(ch, rows, 2 * rows) && q38fx_full_stage_pair(ch) &&
        seg >= 2 * rows && seg <= 3 * rows;
    if (ch->dm_stage_saved || ch->dm_stage_down || ch->lm_gu_tail || seed_pair) {
        if (!seed_pair) last_seg_mode = 0;
        if (!loan->buf && ch->prompt_end == pos_base + S && !fill.used &&
            ch->dm_idsd && ch->dm_res && ch->own &&
            ch->pool_of && ch->promo_rate > 0 && ch->ar_soff && !ch->npend && ch->q38_auto &&
            m->c.layers == Q38_LAYERS && m->c.experts == Q38_EXPERTS && K == 10 &&
            cc_host_up_ready() && !ch->placement.active && nlast > 0 && nlast <= ch->rows &&
            q38fx_fast_link(ch)) {
            fill.suffix_rows = nlast;
            if (!cc_begin()) return -1;
            const int copied = q38fx_fill_slots(ch, m, &fill, ch->ar_view,
                                               ch->ar_scratch_lo, ch->ar_perm_lo, S);
            if (!cc_submit(1) || !copied) return -1;
            if (fill.used) {
                while (!cc_host_up_done(fill.ticket)) if (cc_lost()) return -1;
                ch->fill_tail = 1;
            }
        }
    }
    if (ch->ar_scratch_active) q38fx_arena_scratch_release(ch, m);
    if (!q38fx_fill_publish(ch, m, &fill)) return -1;
    if (loan->buf) {
        /* The normal owners must be back before selecting decode weights.
         * The staged addresses belonged to the temporary table. */
        last_seg_mode = 0;
        if (!q38fx_loan_close(ch, m, loan)) return -1;
    }
    if (ch->own && ch->promo_rate > 0 && nlast > 0) {   /* the picks chunk by chunk ran after each chunk */
        memset(ch->dm_ran, 1, (size_t)L);
        ch->prefill_stage_valid = last_seg_mode;
        if (q38fx_slru_on(ch)) q38fx_slru_prefill_pick(ch, m, nlast, S);   /* top off-card prefill batch */
        else for (int k = 0; k < (S + rows - 1) / rows; k++) q38fx_promote_pick(ch, m, nlast);
        ch->prefill_stage_valid = 0;
    }
    memcpy(logit, cc_ptr(ch->outd), (size_t)nlogits * V * sizeof(float));
    if (m->ans_snap_at > 0) ch->ans_snap_ready = 1;
    ch->lm_forwards++;
    if (hyb) ch->lmh_prompts++;
    return 1;
}

/* ---- a prompt chunk in two lanes --------------------------------------------------------
 * A short prompt's chunk with the pool's slots on the CPU (q38fx_pc_step) left the card waiting
 * at every layer for the host's share of the routed experts: the next layer reads this one's
 * sum. Split in two lanes (the chunk's first rows and the rest), the device records a lane's
 * layer up to its own experts, then the other lane's, then each lane's sum once the host served
 * it, and the next layer's ops of a lane right after that lane's sum: while the host computes
 * lane A's slots of layer i the card runs lane B's layer i, and while it computes B's the card
 * runs A's sum and A's layer i + 1. Each lane's rows take the ops a chunk of its rows would (a
 * DeltaNet's or an attention's state and the PLE's ring see A's rows, then B's), each in its own
 * buffers (Q38FX_LANE_BUFS); COLI_CUDA_CHAIN_LANES=0 keeps one lane. */
#define Q38FX_LANE_ROWS 384   /* COLI_CUDA_CHAIN_LANES unset: a chunk of this many rows or more */
static int q38fx_lanes_min(void) {
    static int n = -1;
    if (n < 0) {
        const char *e = getenv("COLI_CUDA_CHAIN_LANES");
        n = e && *e ? atoi(e) : Q38FX_LANE_ROWS;
        if (n < 0) n = 0;
        if (n > 0 && n < 32) n = 32;   /* each lane a tile of rows at least */
    }
    return n;
}
static int q38fx_lanes_on(void) { return q38fx_lanes_min() > 0; }
/* lane k's buffers in (0: the chunk's first rows, 1: the rest) */
static void q38fx_lane_use(Q38FlashChain *ch, int k) {
    if (ch->lane_cur == k) return;
#define Q38FX_LS(f) { CcBuf *t = ch->f; ch->f = ch->lane2.f; ch->lane2.f = t; }
    Q38FX_LANE_BUFS(Q38FX_LS)
#undef Q38FX_LS
    float *t = ch->host_routed; ch->host_routed = ch->lane2.host_routed; ch->lane2.host_routed = t;
    t = ch->host_emb; ch->host_emb = ch->lane2.host_emb; ch->lane2.host_emb = t;
    int r = ch->rows; ch->rows = ch->lane2.rows; ch->lane2.rows = r;
    size_t sr = ch->score_rows; ch->score_rows = ch->lane2.score_rows; ch->lane2.score_rows = sr;
    ch->lane_cur = k;
}
/* the first lane's rows of a chunk of n: half, on a multiple of 16 */
static int q38fx_lane_split(int n) { int a = (n / 2 + 15) / 16 * 16; return a < n ? a : n / 2; }
/* whether a chunk of n rows can have its second lane's buffers (the first lane's are the chain's
 * own): they are there, or within the rows the chain's reserve counted (q38fx_reserve_bytes,
 * COLI_CUDA_CHAIN_ROWS of them), else where the card has their bytes and half a GiB besides (the
 * tier's allowance keeps a GiB of the card out of its own). With a GiB besides, after a long prompt
 * had the chain's rows at 2048, a 585-token prompt found 1.1-1.4 GB free (unsloth's UD-IQ2_XS on an
 * RTX PRO 4000) and ran in one lane with every pooled slot on the CPU: 320-353 tok/s against
 * 541 in two (UD-Q2_0: 376-392 against 681) */
static int q38fx_lane_fits(Q38FlashChain *ch, Model *m, int n) {
    Cfg *c = &m->c; int H = c->hidden;
    const int nb = n - q38fx_lane_split(n), rb = ch->lane2.rows > nb ? ch->lane2.rows : nb;
    if ((long long)ch->rows + rb <= q38fx_rows_env() || rb <= ch->lane2.rows) return 1;
    const size_t K = (size_t)c->topk, cap = (size_t)(m->kv_cap > 0 ? m->kv_cap : 1);
    const size_t per = (q38fx_row_floats(c, cap, (size_t)rb) + K * ((size_t)c->inter + (size_t)H) + (size_t)H + 2 * (size_t)c->layers * K) * 4;
    size_t fr = 0, tot = 0;
    return coli_cuda_mem_info(ch->dev, &fr, &tot) && fr >= (size_t)(rb - ch->lane2.rows) * per + ((size_t)1 << 29);
}
static int q38fx_lane_ready(Q38FlashChain *ch, Model *m, int n) {
    Cfg *c = &m->c; int H = c->hidden, Ep = c->ngram_heads * c->ngram_head_dim; if (Ep < 1) Ep = 1;
    const int nb = n - q38fx_lane_split(n), rb = ch->lane2.rows > nb ? ch->lane2.rows : nb;
    if (!q38fx_lane_fits(ch, m, n)) return 0;
    q38fx_lane_use(ch, 1);
    ch->rows = rb;
    int ok = q38fx_bufs(ch, m, rb) && q38fx_dm_begin(ch, m, nb);
    if (ok && ch->lane_rows < rb) {
        float *hr = realloc(ch->host_routed, (size_t)rb * H * sizeof(float)), *he;
        if (hr) ch->host_routed = hr;
        he = hr ? realloc(ch->host_emb, (size_t)rb * Ep * sizeof(float)) : NULL;
        if (he) ch->host_emb = he;
        ok = hr && he;
        if (ok) ch->lane_rows = rb;
    }
    q38fx_lane_use(ch, 0);
    return ok;
}
/* lane k's layer i up to its routes and shared expert (*v: its host word, 0 none); pending: the layer before left its sum in dm_y */
static int q38fx_lane_a(Q38FlashChain *ch, Model *m, int i, int n, int c0, int pb, int pending, unsigned *v, int r0) {
    Cfg *c = &m->c; Layer *l = &m->L[i];
    int ok = !pending || q38fx_moe_apply(ch, m, n, ch->dm_y);
    if (ok && pending) q38fx_df_tap(m, ch, i - 1, n, r0);   /* DFlash2's drafter: layer i - 1's rows of this lane */
    if (ok && i == c->ple_layer) ok = q38fx_ple(ch, m, n, c0, 0);
    ok = ok && q38fx_gr_read(ch, m, &l->attn_gr, ch->o_an[i], n, ch->inj_a);
    ok = ok && (c->is_attn[i] ? q38fx_attention(ch, m, l, i, n, pb) : q38fx_deltanet(ch, m, l, i, n, c0, 0));
    ok = ok && q38fx_gr_apply(ch, m, ch->inj_a, n);
    ok = ok && q38fx_gr_read(ch, m, &l->mlp_gr, ch->o_mn[i], n, ch->inj_m);
    ch->dm_ran[i] = 1;
    return ok && q38fx_dm_route(ch, m, l, i, n, v, NULL, 0, NULL);
}
/* both lanes' slots of layer i on the device in one call (lane A's buffers in): lane B's rows,
 * routes and weights after lane A's in A's buffers, the experts' weights read once for the chunk */
static int q38fx_lane_card(Q38FlashChain *ch, Model *m, int i, int na, int nb) {
    Cfg *c = &m->c; int H = c->hidden, K = c->topk;
    const Q38FXLane *b = &ch->lane2;
    const size_t io = (size_t)i * ch->rows * K, ib = (size_t)i * b->rows * K;   /* layer i's routes in each lane's layout */
    const int st = ch->ls_i == i && ch->ls_n > 0;   /* its staged experts' entries in the table for the call, then back */
    int ok = cc_copy(ch->mixed, (size_t)na * H, b->mixed, 0, (size_t)nb * H) && cc_copy(ch->dm_ids, io + (size_t)na * K, b->dm_ids, ib, (size_t)nb * K) &&
             cc_copy(ch->dm_w, io + (size_t)na * K, b->dm_w, ib, (size_t)nb * K);
    ok = ok && (!st || (cc_fetch_wait() && cc_copy_regions(ch->dm_tabd, ch->ls_ent, ch->ls_rg, ch->ls_n)));
    ok = ok && q38fx_dm_card(ch, m, i, na + nb);
    return ok && (!st || (cc_copy_regions(ch->dm_tabd, ch->ls_ent, ch->ls_rg + ch->ls_cap, ch->ls_n) && cc_fetch_done()));
}
/* Lane A's routes of layer i down, the layer's pooled experts it routes at least twice (the
 * most routed first, up to COLI_CUDA_CHAIN_LANE_STAGE, 0 none) go over the bus into the
 * staging (dm_stage) on the copy stream while the card runs lane B's layer, and the chunk's
 * call of the device's slots (q38fx_lane_card) holds them; the host's serves of both lanes
 * leave them out. A prompt's pooled slots gather on few experts (a 470-token prompt's, two
 * thirds on experts with 16 or more of them) and an expert's copy (1.44 MiB at 12.9 GB/s on
 * an RTX PRO 4000) costs a few of its slots on the CPU. */
static int q38fx_lane_stage_cap(void) {
    static int n = -1;
    if (n < 0) { const char *e = getenv("COLI_CUDA_CHAIN_LANE_STAGE"); n = e && *e ? atoi(e) : 24; if (n < 0) n = 0; }
    return n;
}
static int q38fx_lane_stage(Q38FlashChain *ch, Model *m, int i, int na) {
    Cfg *c = &m->c; int E = c->experts, K = c->topk;
    for (int j = 0; j < ch->ls_n; j++) ch->ls_mark[ch->ls_e[j]] = 0;
    ch->ls_n = 0; ch->ls_i = -1;
    int cap = q38fx_lane_stage_cap(); if (cap > q38fx_stage_cap(ch, i)) cap = q38fx_stage_cap(ch, i);
    int64_t gb, db;
    if (cap <= 0 || !ch->dm_stage || !ch->pool_of || !cc_fetch_ready() || !q38fx_pool_types(m, i, &gb, &db)) return 1;
    if (ch->ls_cap < cap) {
        free(ch->ls_cnt); free(ch->ls_e); free(ch->ls_cand); free(ch->ls_mark); free(ch->ls_fr); free(ch->ls_rg);
        ch->ls_cnt = calloc((size_t)E, sizeof(int)); ch->ls_e = malloc((size_t)cap * sizeof(int)); ch->ls_cand = malloc((size_t)E * sizeof(int));
        ch->ls_mark = calloc((size_t)E, 1); ch->ls_fr = malloc((size_t)cap * sizeof(CcFetch)); ch->ls_rg = malloc((size_t)2 * cap * sizeof(CcRegion));
        ch->ls_cap = 0;
        if (!ch->ls_cnt || !ch->ls_e || !ch->ls_cand || !ch->ls_mark || !ch->ls_fr || !ch->ls_rg ||
            !cc_reserve(&ch->ls_ent, (size_t)(cap + 1) * sizeof(CcExpert), CC_UP)) return 1;   /* no staging: the CPU serves them */
        memset((CcExpert *)cc_ptr(ch->ls_ent) + cap, 0, sizeof(CcExpert));   /* the entry a pooled expert has in the decode table */
        ch->ls_cap = cap;
    }
    const int *ids = (const int *)cc_ptr(ch->dm_idsd) + (size_t)i * ch->rows * K;
    const uint8_t *res = ch->dm_res + (size_t)i * E;
    const int *po = ch->pool_of + (size_t)i * E;
    int *cnt = ch->ls_cnt, *cand = ch->ls_cand, nc = 0;
    for (int a = 0; a < na * K; a++) {
        const int e = ids[a];
        if (e >= 0 && e < E && res[e] >= 2 && po[e] >= 0 && cnt[e]++ == 1) cand[nc++] = e;   /* its second slot */
    }
    int h = 0;
    for (int q = 0; q < nc && h < cap; q++) {   /* the most routed first: a selection over few */
        int best = q;
        for (int r = q + 1; r < nc; r++) if (cnt[cand[r]] > cnt[cand[best]] || (cnt[cand[r]] == cnt[cand[best]] && cand[r] < cand[best])) best = r;
        int t = cand[q]; cand[q] = cand[best]; cand[best] = t;
        ch->ls_e[h++] = cand[q];
    }
    for (int q = 0; q < nc; q++) cnt[cand[q]] = 0;
    for (int a = 0; a < na * K; a++) { const int e = ids[a]; if (e >= 0 && e < E) cnt[e] = 0; }
    if (!h) return 1;
    const size_t st = q38fx_lstride(ch, i), span = 2 * Q38FX_PAD(gb) + (size_t)db, EW = sizeof(CcExpert) / 4;
    const char *base = (const char *)cc_dev_addr(ch->dm_stage);
    CcExpert *ent = (CcExpert *)cc_ptr(ch->ls_ent);
    if (!base) return 1;
    for (int j = 0; j < h; j++) {
        const int e = ch->ls_e[j], ps = po[e];
        const char *g = base + (size_t)j * st;
        ch->ls_fr[j] = (CcFetch){q38fx_pool_hptr(ch, ps), (size_t)j * st, span};
        memset(&ent[j], 0, sizeof ent[j]);
        ent[j].g = g; ent[j].u = g + Q38FX_PAD(gb); ent[j].d = g + 2 * Q38FX_PAD(gb);
        const size_t dst = ((size_t)i * E + (size_t)e) * EW;
        ch->ls_rg[j] = (CcRegion){dst, (size_t)j * EW, EW};
        ch->ls_rg[ch->ls_cap + j] = (CcRegion){dst, (size_t)ch->ls_cap * EW, EW};
        ch->ls_mark[e] = 1;
    }
    ch->ls_n = h; ch->ls_i = i;
    ch->ls_experts += (unsigned long long)h; ch->ls_layers++;
    return cc_fetch(ch->dm_stage, ch->ls_fr, h);
}
/* the chunk [c0, c0 + n) in two lanes (the frame begun, the routed experts' table and buffers the
 * first lane's): 1 done, 0 lost; the logits, streams and mixed rows as q38fx_forward leaves them */
static int q38fx_chunk_lanes(Q38FlashChain *ch, Model *m, const int *ids, int c0, int n, int pb, int S, int nlogits,
                             float *hyper_h, int want_streams, float *mixed_h) {
    Cfg *c = &m->c; int H = c->hidden, W = c->hc_width, L = c->layers, half = c->rotary_dim / 2;
    const int na = q38fx_lane_split(n);
    const int cl[2] = {c0, c0 + na}, nl[2] = {na, n - na}, pl[2] = {pb, pb + na};
    int ok = 1;
    unsigned v[2] = {0, 0};
    for (int k = 0; k < 2 && ok; k++) {   /* each lane's rows: their angles, PLE rows and streams */
        q38fx_lane_use(ch, k);
        if (half) {
            float *cs = (float *)cc_ptr(ch->cs);
            for (int s = 0; s < nl[k]; s++) for (int j = 0; j < half; j++) {
                float ang = (float)(pl[k] + s) / powf(c->theta, (float)(2 * j) / c->rotary_dim);
                cs[(s * half + j) * 2] = cosf(ang); cs[(s * half + j) * 2 + 1] = sinf(ang);
            }
        }
        if (c->ple_layer >= 0 && c->ple_layer < L) q38fx_ple_rows(m, ids, cl[k], nl[k], ch->host_emb);
        /* With pinned embeddings there is no host array of expanded streams.
         * cl[k] indexes the whole forward, while pb includes the chunk offset. */
        ok = hyper_h ? q38fx_hyper_in(ch, hyper_h + (size_t)cl[k] * W, nl[k], W)
                     : q38fx_embed_chunk(ch, m, ids, cl[k], nl[k], pb - c0, ch->hyper, 0);
    }
    for (int k = 0; k < 2 && ok; k++) { q38fx_lane_use(ch, k); ok = q38fx_lane_a(ch, m, 0, nl[k], cl[k], pl[k], 0, &v[k], cl[k] - c0); }
    for (int i = 0; i < L && ok; i++)
        for (int k = 0; k < 2 && ok; k++) {
            q38fx_lane_use(ch, k);
            if (!k) {   /* lane A's routes down: its most routed pooled experts over the bus, then the chunk's slots on the card */
                if (v[0] && q38fx_lane_stage_cap() > 0) ok = q38fx_dm_wait(ch, i, v[0]) && q38fx_lane_stage(ch, m, i, nl[0]);
                ok = ok && q38fx_lane_card(ch, m, i, nl[0], nl[1]);
            }
            if (ok && v[k]) ok = q38fx_dm_serve(ch, m, i, nl[k], v[k]);   /* the device runs the other lane meanwhile */
            ok = ok && q38fx_dm_sum(ch, m, i, nl[k], v[k], k ? ch->lane2.dm_hid : ch->dm_hid, n, cl[k] - c0);   /* lane A's hid: the chunk's */
            if (ok && i + 1 < L) ok = q38fx_lane_a(ch, m, i + 1, nl[k], cl[k], pl[k], 1, &v[k], cl[k] - c0);
        }
    for (int j = 0; j < ch->ls_n; j++) ch->ls_mark[ch->ls_e[j]] = 0;
    ch->ls_n = 0; ch->ls_i = -1;
    for (int k = 0; k < 2 && ok; k++) {   /* each lane's last sum, its streams, mixed rows and logits */
        q38fx_lane_use(ch, k);
        const int r0 = cl[k] - c0, n1 = nl[k];
        ok = q38fx_moe_apply(ch, m, n1, ch->dm_y);
        if (ok) q38fx_df_tap(m, ch, L - 1, n1, r0);
        if (ok && want_streams) ok = cc_copy(ch->hypd, (size_t)r0 * W, ch->hyper, 0, (size_t)n1 * W);
        int lo0 = S - nlogits > cl[k] ? S - nlogits - cl[k] : 0, lo_n = n1 - lo0;
        int need_final = mixed_h || (lo0 < n1 && cl[k] + n1 > S - nlogits);
        if (ok && need_final) ok = q38fx_gr_read(ch, m, &m->final_gr, ch->o_fn, n1, NULL);
        if (ok && mixed_h) ok = cc_copy(ch->find, (size_t)r0 * H, ch->mixed, 0, (size_t)n1 * H);
        if (ok && need_final && lo_n > 0 && cl[k] + n1 > S - nlogits) {
            int dst = cl[k] + lo0 - (S - nlogits);
            ok = q38fx_vocab(ch, m, (size_t)lo0 * H, dst, lo_n, 0);
        }
    }
    if (ok) { q38fx_lane_use(ch, 0); q38fx_df_ctx(m, n, pb); }   /* both lanes' rows into the drafter's cache */
    ok = ok && cc_submit(0) && cc_finish();
    for (int k = 0; k < 2 && ok; k++) { q38fx_lane_use(ch, k); q38fx_dm_books(ch, m, nl[k], pl[k]); }
    q38fx_lane_use(ch, 0);
    ch->lane_chunks++;
    return ok;
}
