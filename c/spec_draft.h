/* spec_draft.h -- what a speculative verify should carry, and whether drafting pays.
 *
 * An engine with a verify forward (several rows in one forward, each computed the way a
 * decode step computes it, so the rows that stand give the logits plain decoding gives)
 * can take its drafts from any source: its MTP head, or the context itself. This header
 * holds the parts that do not depend on the engine; it has no engine state and no clock.
 *
 *   spec_lookup   prompt lookup: the longest n-gram (max_n down to min_n tokens) that ends
 *                 the token history and also occurs earlier in it, at its most recent earlier
 *                 occurrence; the up to k tokens that followed it there are the proposal.
 *                 Code edits, quotes and repeated structure give long runs of accepted
 *                 drafts; free text gives few proposals, and short ones.
 *
 *   SpecGate      how many drafts a verify should carry. Per source it keeps the running
 *                 probability a_j that draft j is accepted when the drafts before it were,
 *                 the measured seconds T(n) of a forward of n rows, and the measured seconds
 *                 d a source spends on each draft past its first. The depth k it picks
 *                 maximizes the expected tokens per second of a verify against a plain step:
 *                     value(k) = E(k) / cost(k)
 *                     E(k)     = 1 + a_1 + a_1 a_2 + ... + a_1 ... a_k   (tokens it yields)
 *                     cost(k)  = (T(k+1) + (k-1) d) / T(1)              (in decode steps)
 *                 and drafts only when value(k) > 1 (k = 0 is a plain step, value 1). A row
 *                 count not measured yet costs T(1) (1 + (n-1) rho), rho fitted from the
 *                 multi-row forwards that ran (SPEC_RHO0 until one has). Every SPEC_PROBE
 *                 picks the gate tries one draft deeper than its best (so an estimate the
 *                 gate stopped feeding can recover; every SPEC_PROBE_NEW while that deeper
 *                 verify's cost has fewer than 3 measurements), and after SPEC_REFRESH
 *                 forwards with no plain step it takes one, so T(1) stays measured.
 *
 *   per-draft     a source that can say how likely each of THIS step's drafts is to be
 *   estimates     accepted (DeepSeek V4.1's DSpark confidence head, an MTP head's probability
 *                 of its own token) passes them to spec_gate_pick_p, which picks the depth
 *                 from them instead of the running averages: a_j above is then the
 *                 acceptance the gate measured for drafts given that estimate (SPEC_PBINS
 *                 bins of p, each starting at the bin's own p, worth two verifies), and
 *                 cost(k) leaves out d: those drafts are already written. A step
 *                 whose drafts are sure verifies deeper, a doubtful one stops early or takes
 *                 a plain step (DeepSeek's "confidence-scheduled verification").
 *                 spec_gate_deeper_p says, while a source drafts one at a time, whether
 *                 the drafts written so far leave room for another: not when a shorter
 *                 verify is already worth more, or when no next draft could pass.
 *
 * Neither ever changes a token: every proposal goes through the engine's verify, which
 * keeps exactly what plain decoding produces. They change how many forwards that takes.
 *
 * Callers: qwen38_core.h (MTP drafts and prompt lookup, combined), qwen36.c (prompt lookup
 * and the MTP head), colibri.c (GLM's MTP head, its n-gram drafts) and deepseek_v41.c
 * (DSpark's depth). docs/speculative.md describes how another engine with a verify path
 * wires it. */
#ifndef COLI_SPEC_DRAFT_H
#define COLI_SPEC_DRAFT_H

#include <stdlib.h>
#include <string.h>

#define SPEC_MAX_DRAFTS 8          /* positions the gate tracks (an engine's verify may take fewer) */
#define SPEC_PROBE      16         /* every this many picks, one draft deeper than the best */
#define SPEC_PROBE_NEW  4          /* the same while that deeper row count is barely measured */
#define SPEC_REFRESH    64         /* forwards with no plain step before the gate takes one */
#define SPEC_RHO0       0.5        /* a row's extra cost, relative to one row, before any is measured */
#define SPEC_ACC_W      16.0       /* the acceptance's memory, in verifies */
#define SPEC_T_W        8.0        /* a forward time's memory, in forwards */
#define SPEC_PBINS      10         /* bins of a per-draft estimate p (spec_gate_pick_p) */
#define SPEC_P_W        64.0       /* a bin's memory, in judged drafts */
#define SPEC_DET_ROW_MS 3.5        /* non-PCIe ms of a verify's extra row (median 3.47 ms over 12 cells) */
#define SPEC_DET_AMORT  8.0        /* a CUDA-graph capture of a new row count, amortized over this many verifies */
#define SPEC_DET_MARGIN 0.05       /* plain steps a verify must save beyond its cost */
#define SPEC_DET_TIERS  2          /* 0: short 2-gram lookup match, 1: 3+-gram lookup match */

enum { SPEC_SRC_MTP = 0, SPEC_SRC_LOOKUP = 1, SPEC_NSRC = 2 };

typedef struct {
    double acc[SPEC_NSRC][SPEC_MAX_DRAFTS];   /* a_{j+1}: P(draft j+1 accepted | drafts 1..j accepted) */
    double acc_w[SPEC_NSRC][SPEC_MAX_DRAFTS]; /* weight behind it (a prior's pseudo-count first) */
    double t[SPEC_MAX_DRAFTS + 2];            /* T(n), seconds of a forward of n rows; t_w 0 = not measured */
    double t_w[SPEC_MAX_DRAFTS + 2];
    double rho, rho_w;                        /* a row's extra cost relative to one row */
    double d[SPEC_NSRC], d_w[SPEC_NSRC];      /* seconds a source spends per draft past its first */
    int picks[SPEC_NSRC];                     /* picks so far (the probe's clock) */
    int since_plain;                          /* forwards since the last plain step */
    int off;                                  /* 1: every proposal drafted in full (tests, fixed depths) */
    int det;                                  /* SpecGate-D: 1 = byte-counter cost + shadow judging, 2 = + n-gram match tier */
    double det_bus_gbs, det_capture_ms;       /* bus GB/s (decimal, e.g. 12.355), one graph capture's ms */
    double det_b1, det_b1_w;                  /* bytes over the bus of a plain step (EMA) */
    double det_bx[SPEC_MAX_DRAFTS + 2], det_bx_w[SPEC_MAX_DRAFTS + 2]; /* extra bus bytes of an n-row forward */
    double det_tacc[SPEC_DET_TIERS][SPEC_MAX_DRAFTS];   /* lookup acceptance by (match_n>=3, position) */
    double det_tacc_w[SPEC_DET_TIERS][SPEC_MAX_DRAFTS];
    unsigned det_graphs;                      /* bit n: a graph of n rows already captured for this context bucket */
    double pb[SPEC_NSRC][SPEC_PBINS];         /* P(accepted | its drafts before it were, estimate in bin b) */
    double pb_w[SPEC_NSRC][SPEC_PBINS];
    /* the run's counts, for the engines' report lines */
    unsigned long long prop[SPEC_NSRC][SPEC_MAX_DRAFTS], hit[SPEC_NSRC][SPEC_MAX_DRAFTS];
    unsigned long long verifies[SPEC_NSRC], probes[SPEC_NSRC], declined[SPEC_NSRC];
} SpecGate;

static inline void spec_gate_init(SpecGate *g, int off) {
    memset(g, 0, sizeof *g);
    g->off = off;
    for (int j = 0; j < SPEC_MAX_DRAFTS; j++) {
        /* priors, worth two verifies each: an MTP head is trained to be right, and each
         * draft past the first reads the head's own state instead of the model's */
        g->acc[SPEC_SRC_MTP][j] = j == 0 ? 0.8 : j == 1 ? 0.6 : 0.5;
        g->acc[SPEC_SRC_LOOKUP][j] = 0.5;
        g->acc_w[SPEC_SRC_MTP][j] = g->acc_w[SPEC_SRC_LOOKUP][j] = 2.0;
    }
    g->rho = SPEC_RHO0; g->rho_w = 1.0;
    g->det_bus_gbs = 12.355; g->det_capture_ms = 24.0;
    for (int j = 0; j < SPEC_MAX_DRAFTS; j++) {
        g->det_tacc[0][j] = 0.35; g->det_tacc_w[0][j] = 2.0;   /* 2-gram: noisy coincidence prior */
        g->det_tacc[1][j] = 0.50; g->det_tacc_w[1][j] = 2.0;   /* 3+-gram: neutral unverified prior (shadow raises on true repeats) */
    }
    for (int src = 0; src < SPEC_NSRC; src++)
        for (int b = 0; b < SPEC_PBINS; b++) { g->pb[src][b] = (b + 0.5) / SPEC_PBINS; g->pb_w[src][b] = 2.0; }
}

static inline void spec_ema(double *x, double *w, double v, double memory) {
    if (*w < memory) *w += 1.0;
    *x += (v - *x) / *w;
}

/* A gate that starts where the last one stopped (the engine's next request, the same model on the same machine):
 * the forwards' times, the drafts' cost and what each bin of an estimate was worth, each with at most `w` of its
 * weight so the new request's measures move them. The acceptances by position are the conversation's and start
 * from the priors; the counts start at zero. A request's first forwards are not its usual ones (Qwen4-35B-A3B on an
 * RTX PRO 4000: 17 ms the first plain step, 9.4 the others), and a gate that learned T(1) from them saw a second
 * row cost 2 % of a step for its first 64 forwards. */
static inline void spec_gate_carry(SpecGate *g, const SpecGate *from, double w) {
    if (g->off || from->off) return;
    for (int n = 0; n < SPEC_MAX_DRAFTS + 2; n++)
        if (from->t_w[n] > 0.0 && from->t[n] > 0.0) { g->t[n] = from->t[n]; g->t_w[n] = from->t_w[n] < w ? from->t_w[n] : w; }
    if (from->rho_w > 1.0) { g->rho = from->rho; g->rho_w = from->rho_w < w ? from->rho_w : w; }
    for (int src = 0; src < SPEC_NSRC; src++) {
        if (from->d_w[src] > 0.0) { g->d[src] = from->d[src]; g->d_w[src] = from->d_w[src] < w ? from->d_w[src] : w; }
        for (int b = 0; b < SPEC_PBINS; b++)
            if (from->pb_w[src][b] > 2.0) { g->pb[src][b] = from->pb[src][b]; g->pb_w[src][b] = from->pb_w[src][b] < 4.0 * w ? from->pb_w[src][b] : 4.0 * w; }
    }
}

/* A forward of `rows` rows took `seconds` (a plain step, or a verify). */
static inline void spec_gate_forward(SpecGate *g, int rows, double seconds) {
    if (rows < 1 || rows > SPEC_MAX_DRAFTS + 1 || !(seconds > 0.0)) return;
    spec_ema(&g->t[rows], &g->t_w[rows], seconds, SPEC_T_W);
    if (rows == 1) { g->since_plain = 0; return; }
    g->since_plain++;
    if (g->t_w[1] > 0.0 && g->t[1] > 0.0) {
        double r = (seconds / g->t[1] - 1.0) / (rows - 1);
        if (r < 0.0) r = 0.0;
        if (r > 4.0) r = 4.0;
        spec_ema(&g->rho, &g->rho_w, r, SPEC_T_W);
    }
}

/* A source spent `seconds` on one draft past its first (an MTP head's extra step). */
static inline void spec_gate_draft_cost(SpecGate *g, int src, double seconds) {
    if (src < 0 || src >= SPEC_NSRC || !(seconds >= 0.0)) return;
    spec_ema(&g->d[src], &g->d_w[src], seconds, SPEC_T_W);
}

/* A verify's drafts from `src` were judged: the first `accepted` stood, and `judged` of
 * them were looked at (accepted + 1 after a rejection; accepted when every draft stood, or
 * when the generation ended before the rest were reached: those say nothing). */
static inline void spec_gate_result(SpecGate *g, int src, int judged, int accepted) {
    if (src < 0 || src >= SPEC_NSRC || judged < 1) return;
    if (judged > SPEC_MAX_DRAFTS) judged = SPEC_MAX_DRAFTS;
    if (accepted > judged) accepted = judged;
    g->verifies[src]++;
    for (int j = 0; j < judged; j++) {
        g->prop[src][j]++;
        if (j < accepted) g->hit[src][j]++;
        spec_ema(&g->acc[src][j], &g->acc_w[src][j], j < accepted ? 1.0 : 0.0, SPEC_ACC_W);
    }
}

/* The bin of an estimate p in [0, 1] (NaN and the outside clamp to the ends). */
static inline int spec_gate_pbin(float p) {
    int b = p >= 0.0f ? (int)(p * SPEC_PBINS) : 0;
    return b < 0 ? 0 : b >= SPEC_PBINS ? SPEC_PBINS - 1 : b;
}
/* What the gate measured for a draft whose source estimated p. */
static inline double spec_gate_p_rate(const SpecGate *g, int src, float p) {
    return g->pb[src][spec_gate_pbin(p)];
}
/* spec_gate_result with the drafts' estimates: the bins learn from the judged drafts. */
static inline void spec_gate_result_p(SpecGate *g, int src, int judged, int accepted, const float *p) {
    spec_gate_result(g, src, judged, accepted);
    if (src < 0 || src >= SPEC_NSRC || judged < 1 || !p) return;
    if (judged > SPEC_MAX_DRAFTS) judged = SPEC_MAX_DRAFTS;
    for (int j = 0; j < judged; j++) {
        int b = spec_gate_pbin(p[j]);
        spec_ema(&g->pb[src][b], &g->pb_w[src][b], j < accepted ? 1.0 : 0.0, SPEC_P_W);
    }
}

static inline double spec_gate_det_extra_ms(const SpecGate *g, int rows);
static inline int spec_gate_det_pick(SpecGate *g, int src, int maxk, int mlen, double *value);

/* T(n) in units of T(1): measured, or the fitted line. */
static inline double spec_gate_rows_cost(const SpecGate *g, int rows) {
    if (rows <= 1) return 1.0;
    if (g->det && g->t_w[1] > 0.0 && g->t[1] > 0.0)
        return 1.0 + spec_gate_det_extra_ms(g, rows) / (1e3 * g->t[1]);
    if (rows <= SPEC_MAX_DRAFTS + 1 && g->t_w[rows] > 0.0 && g->t_w[1] > 0.0 && g->t[1] > 0.0)
        return g->t[rows] / g->t[1];
    return 1.0 + (rows - 1) * g->rho;
}

/* The expected tokens a verify of k drafts from src yields, and that per unit of time
 * against a plain step (value 1). */
static inline double spec_gate_value(const SpecGate *g, int src, int k, double *expect) {
    double e = 1.0, p = 1.0;
    for (int j = 0; j < k && j < SPEC_MAX_DRAFTS; j++) { p *= g->acc[src][j]; e += p; }
    double cost = spec_gate_rows_cost(g, k + 1);
    if (k > 1 && g->d_w[src] > 0.0 && g->t_w[1] > 0.0 && g->t[1] > 0.0) cost += (k - 1) * g->d[src] / g->t[1];
    if (expect) *expect = e;
    return k > 0 ? e / cost : 1.0;
}

/* The value of a verify of k drafts already made, whose acceptances are a[0..k) (each
 * given the ones before it stood): their draft cost is already spent. */
static inline double spec_gate_value_a(const SpecGate *g, int src, int k, const double *a) {
    (void)src;
    double e = 1.0, q = 1.0;
    for (int j = 0; j < k && j < SPEC_MAX_DRAFTS; j++) { q *= a[j]; e += q; }
    return k > 0 ? e / spec_gate_rows_cost(g, k + 1) : 1.0;
}

/* spec_gate_pick for drafts already made, with the source's estimate p[j] for each of the
 * maxk (DSpark's confidence, an MTP head's probability): the depth this step's drafts are
 * worth. The probe and the plain steps that keep T(1) measured are spec_gate_pick's. */
static inline int spec_gate_pick_p(SpecGate *g, int src, int maxk, const float *p, double *value) {
    if (value) *value = 1.0;
    if (maxk <= 0 || src < 0 || src >= SPEC_NSRC) return 0;
    if (maxk > SPEC_MAX_DRAFTS) maxk = SPEC_MAX_DRAFTS;
    if (g->off || !p) return maxk;
    if (g->since_plain >= SPEC_REFRESH) { g->declined[src]++; return 0; }
    double a[SPEC_MAX_DRAFTS] = {0};
    for (int j = 0; j < maxk; j++) a[j] = spec_gate_p_rate(g, src, p[j]);
    int best = 0; double bv = 1.0;
    for (int k = 1; k <= maxk; k++) {
        double v = spec_gate_value_a(g, src, k, a);
        if (v > bv) { bv = v; best = k; }
    }
    int every = best < maxk && g->t_w[best + 2] < 3.0 ? SPEC_PROBE_NEW : SPEC_PROBE;
    if (++g->picks[src] % every == 0 && best < maxk) {
        best++; bv = spec_gate_value_a(g, src, best, a); g->probes[src]++;
    }
    if (!best) g->declined[src]++;
    if (value) *value = bv;
    return best;
}

/* Whether another draft past the n already written is worth writing, from their
 * estimates p[0..n): not when a shorter verify is already worth more than n, or when
 * even a top-bin next draft would not beat n (or a plain step). 1 with the gate off
 * or no estimates. */
static inline int spec_gate_deeper_p(const SpecGate *g, int src, int n, const float *p) {
    if (g->off || !p || n < 1 || src < 0 || src >= SPEC_NSRC) return 1;
    if (n >= SPEC_MAX_DRAFTS) return 0;
    double a[SPEC_MAX_DRAFTS] = {0};
    for (int j = 0; j < n; j++) { if (p[j] < 0.0f) return 1; a[j] = spec_gate_p_rate(g, src, p[j]); }
    double vn = spec_gate_value_a(g, src, n, a);
    for (int k = 1; k < n; k++) if (spec_gate_value_a(g, src, k, a) > vn) return 0;
    for (int b = 0; b < SPEC_PBINS; b++) if (g->pb[src][b] > a[n]) a[n] = g->pb[src][b];
    double v = spec_gate_value_a(g, src, n + 1, a);
    return v > 1.0 && v > vn;
}

/* How many of the up to maxk drafts src can offer the next verify should carry: 0 for a
 * plain step. *value gets that depth's value (1 for a plain step). */
static inline int spec_gate_pick(SpecGate *g, int src, int maxk, double *value) {
    if (value) *value = 1.0;
    if (maxk <= 0 || src < 0 || src >= SPEC_NSRC) return 0;
    if (maxk > SPEC_MAX_DRAFTS) maxk = SPEC_MAX_DRAFTS;
    if (g->off) { if (value) *value = spec_gate_value(g, src, maxk, NULL); return maxk; }
    if (g->since_plain >= SPEC_REFRESH) { g->declined[src]++; return 0; }   /* keep T(1) measured */
    if (g->det) return spec_gate_det_pick(g, src, maxk, 0, value);          /* no probes: shadow judging feeds acc[] */
    int best = 0; double bv = 1.0;
    for (int k = 1; k <= maxk; k++) {
        double v = spec_gate_value(g, src, k, NULL);
        if (v > bv) { bv = v; best = k; }
    }
    /* explore one deeper: every SPEC_PROBE picks, every SPEC_PROBE_NEW while that row
     * count has fewer than 3 measurements (its cost is still the fitted line's guess) */
    int every = best < maxk && g->t_w[best + 2] < 3.0 ? SPEC_PROBE_NEW : SPEC_PROBE;
    if (++g->picks[src] % every == 0 && best < maxk) {
        best++; bv = spec_gate_value(g, src, best, NULL); g->probes[src]++;
    }
    if (!best) g->declined[src]++;
    if (value) *value = bv;
    return best;
}

/* What the gate measured, for a report line: T(1), the cost of the row counts seen (in
 * units of T(1)), the fitted rho, a source's cost per extra draft and its acceptance
 * estimates by position. */
#include <stdio.h>
static inline void spec_gate_describe(const SpecGate *g, int src, char *buf, size_t cap) {
    size_t at = 0;
    if (!cap) return;
    buf[0] = 0;
#define SPEC_PUT(...) do { int w_ = snprintf(buf + at, cap - at, __VA_ARGS__); \
                           if (w_ < 0 || (size_t)w_ >= cap - at) return; at += (size_t)w_; } while (0)
    SPEC_PUT("T(1) %.1f ms, rows", g->t_w[1] > 0.0 ? 1e3 * g->t[1] : 0.0);
    for (int n = 2; n <= SPEC_MAX_DRAFTS + 1; n++)
        if (g->t_w[n] > 0.0) SPEC_PUT(" %d:%.2f", n, spec_gate_rows_cost(g, n));
    SPEC_PUT(", rho %.2f", g->rho);
    if (g->d_w[src] > 0.0) SPEC_PUT(", %.1f ms per extra draft", 1e3 * g->d[src]);
    SPEC_PUT(", acceptance by position");
    int positions = 5;
    for (int j = positions; j < SPEC_MAX_DRAFTS; j++)
        if (g->prop[src][j]) positions = j + 1;
    for (int j = 0; j < positions; j++) SPEC_PUT(" %.2f", g->acc[src][j]);
#undef SPEC_PUT
}

/* Prompt lookup: up to k tokens proposed for what follows h[0..len), from the most recent
 * earlier occurrence of the longest suffix of n tokens, max_n >= n >= min_n, that has one
 * with at least one token after it. Returns how many were written to out, and sets *match_n
 * (when non-NULL) to the matched suffix length n. */
static inline int spec_lookup_ex(const int *h, int len, int min_n, int max_n, int k, int *out, int *match_n) {
    if (match_n) *match_n = 0;
    if (!h || !out || k < 1 || min_n < 1 || len < min_n + 1) return 0;
    if (max_n > len - 1) max_n = len - 1;
    for (int n = max_n; n >= min_n; n--) {
        const int *suf = h + len - n;
        for (int i = len - n - 1; i >= 0; i--) {   /* h[i..i+n) against the suffix, h[i+n] after it */
            if (h[i + n - 1] != suf[n - 1] || memcmp(h + i, suf, (size_t)n * sizeof(int))) continue;
            int g = 0;
            for (int j = i + n; j < len && g < k; j++) out[g++] = h[j];
            if (match_n) *match_n = n;
            return g;
        }
    }
    return 0;
}
static inline int spec_lookup(const int *h, int len, int min_n, int max_n, int k, int *out) {
    return spec_lookup_ex(h, len, min_n, max_n, k, out, NULL);
}

/* ---- SpecGate-D: deterministic byte-counter row cost + shadow judging of declined proposals ---- */
static inline void spec_gate_det_bytes(SpecGate *g, int rows, double bytes) {
    if (!g || !g->det || rows < 1 || rows > SPEC_MAX_DRAFTS + 1 || !(bytes >= 0.0)) return;
    if (rows == 1) { spec_ema(&g->det_b1, &g->det_b1_w, bytes, SPEC_T_W); return; }
    if (g->det_b1_w > 0.0)
        spec_ema(&g->det_bx[rows], &g->det_bx_w[rows], bytes > g->det_b1 ? bytes - g->det_b1 : 0.0, SPEC_T_W);
}

static inline void spec_gate_det_result_tier(SpecGate *g, int mlen, int judged, int accepted) {
    if (!g || judged < 1) return;
    int tier = mlen >= 3 ? 1 : 0;
    if (judged > SPEC_MAX_DRAFTS) judged = SPEC_MAX_DRAFTS;
    if (accepted > judged) accepted = judged;
    for (int j = 0; j < judged; j++)
        spec_ema(&g->det_tacc[tier][j], &g->det_tacc_w[tier][j], j < accepted ? 1.0 : 0.0, SPEC_ACC_W);
}

static inline double spec_gate_det_extra_ms(const SpecGate *g, int rows) {
    if (rows <= 1) return 0.0;
    const double xb = (rows <= SPEC_MAX_DRAFTS + 1 && g->det_bx_w[rows] > 0.0)
                      ? g->det_bx[rows] : (rows - 1) * 0.77 * g->det_b1;
    double ms = (rows - 1) * SPEC_DET_ROW_MS + (g->det_bus_gbs > 0.0 ? xb / (g->det_bus_gbs * 1e6) : 0.0);
    if (rows < 32 && !(g->det_graphs & (1u << rows))) ms += g->det_capture_ms / SPEC_DET_AMORT;
    return ms;
}

static inline int spec_gate_det_pick(SpecGate *g, int src, int maxk, int mlen, double *value) {
    if (value) *value = 1.0;
    if (maxk <= 0 || src < 0 || src >= SPEC_NSRC) return 0;
    if (maxk > SPEC_MAX_DRAFTS) maxk = SPEC_MAX_DRAFTS;
    if (g->off) { if (value) *value = spec_gate_value(g, src, maxk, NULL); return maxk; }
    if (g->since_plain >= SPEC_REFRESH) { g->declined[src]++; return 0; }
    int best = 0; double bg = 0.0, e = 0.0, p = 1.0;
    const double t1 = (g->t_w[1] > 0.0 && g->t[1] > 0.0) ? 1e3 * g->t[1] : 0.0;
    const int use_tier = (g->det >= 2 && src == SPEC_SRC_LOOKUP && mlen > 0);
    const int tier = mlen >= 3 ? 1 : 0;
    for (int k = 1; k <= maxk && t1 > 0.0; k++) {
        const double ak = use_tier ? g->det_tacc[tier][k - 1] : g->acc[src][k - 1];
        p *= ak; e += p;
        const double gain = e - spec_gate_det_extra_ms(g, k + 1) / t1 - SPEC_DET_MARGIN;
        if (gain > bg) { bg = gain; best = k; }
    }
    if (!best) g->declined[src]++;
    if (value) *value = 1.0 + bg;
    return best;
}

typedef struct { int on, pos, n, j, mlen; int d[SPEC_MAX_DRAFTS]; } SpecShadow;
static inline void spec_shadow_arm(SpecShadow *s, int pos, const int *d, int n, int mlen) {
    if (!s || s->on || n < 1) return;
    if (n > SPEC_MAX_DRAFTS) n = SPEC_MAX_DRAFTS;
    s->on = 1; s->pos = pos; s->n = n; s->j = 0; s->mlen = mlen;
    memcpy(s->d, d, (size_t)n * sizeof(int));
}
static inline void spec_shadow_feed(SpecShadow *s, SpecGate *g, int src, int tok, int pos) {
    if (!s || !s->on) return;
    if (pos != s->pos + 1 + s->j) { s->on = 0; return; }
    if (tok == s->d[s->j]) {
        if (++s->j == s->n) {
            spec_gate_result(g, src, s->n, s->n);
            if (src == SPEC_SRC_LOOKUP) spec_gate_det_result_tier(g, s->mlen, s->n, s->n);
            s->on = 0;
        }
        return;
    }
    spec_gate_result(g, src, s->j + 1, s->j);
    if (src == SPEC_SRC_LOOKUP) spec_gate_det_result_tier(g, s->mlen, s->j + 1, s->j);
    s->on = 0;
}

#endif /* COLI_SPEC_DRAFT_H */
