/* Qwen3.8 CUDA greedy lookup. The history ends at the committed token.
 * The latest occurrence of the longest suffix supplies a proposal.
 * Other equally long matches contribute evidence for each prefix of that
 * proposal. They never supply logits or bypass the ordinary verification. */
#ifndef COLI_Q38_LOOKUP_H
#define COLI_Q38_LOOKUP_H

#include "spec_draft.h"
#include <string.h>

typedef struct {
    int length, occurrences;
    int agree[SPEC_MAX_DRAFTS];
} Q38Lookup;

static inline int q38_lookup_suffix_from(const int *hist, int len, int want, int *out, Q38Lookup *q, const int *prev) {
    *q = (Q38Lookup){0};
    if (!hist || !out || len < 3 || want < 1 || want > SPEC_MAX_DRAFTS) return 0;
    int n = 0;
    for (int i = prev ? prev[len - 1] : len - 2; i >= 1; i = prev ? prev[i] : i - 1) {
        if (hist[i] != hist[len - 1] || hist[i - 1] != hist[len - 2]) continue;
        int m = 2;
        while (m <= i && m < 24 && hist[i - m] == hist[len - 1 - m]) ++m;
        if (m < q->length) continue;
        if (m > q->length) {
            *q = (Q38Lookup){.length = m};
            n = len - i - 1;
            if (n > want) n = want;
            for (int j = 0; j < n; ++j) out[j] = hist[i + 1 + j];
        }
        ++q->occurrences;
        for (int j = 0; j < n && i + 1 + j < len && hist[i + 1 + j] == out[j]; ++j)
            ++q->agree[j];
    }
    return n;
}

static inline int q38_lookup_suffix(const int *hist, int len, int want, int *out, Q38Lookup *q) {
    return q38_lookup_suffix_from(hist, len, want, out, q, NULL);
}

/* A bounded history of the model's previous greedy continuations for just
 * this prompt-end snapshot. A separator is outside the token vocabulary.
 * Only committed tokens enter here, never the unverified draft rows. */
enum { Q38_REPLY_KEEP = 1024 };
typedef struct {
    int used;
    int reply_tail_n, tail[8];  /* prompt IDs after the saved assistant boundary */
    int data[Q38_REPLY_KEEP];
} Q38Replies;

static inline void q38_reply_append(Q38Replies *r, const int *ids, int n) {
    if (!r || !ids || n < 4) return;
    if (n >= Q38_REPLY_KEEP) {
        ids += n - (Q38_REPLY_KEEP - 1);
        n = Q38_REPLY_KEEP - 1;
    }
    const int room = Q38_REPLY_KEEP - n - 1;
    if ((unsigned)r->used > Q38_REPLY_KEEP) r->used = 0;
    if (r->used > room) {
        memmove(r->data, r->data + r->used - room, (size_t)room * sizeof *ids);
        r->used = room;
    }
    memcpy(r->data + r->used, ids, (size_t)n * sizeof *ids);
    r->used += n;
    r->data[r->used++] = -1;
}

/* Search the longest earlier answer suffix, most recent first. At least
 * three tokens must match. Prefer the current prompt on a three-token
 * tie and keep its evidence if the other proposal is merely a prefix. */
static inline int q38_reply_lookup(const Q38Replies *r, const int *hist, int len, int want,
                                   int *out, Q38Lookup *q, int n) {
    const int minimum = 3;
    if (!r || r->used <= minimum || r->used > Q38_REPLY_KEEP || !hist || len < minimum ||
        !out || !q || want < 1 || want > SPEC_MAX_DRAFTS) return n;
    const int *a = r->data;
    Q38Lookup b = {0};
    int draft[SPEC_MAX_DRAFTS] = {0}, take = 0;
    for (int i = r->used - 2; i >= minimum - 1; --i) {
        if (a[i+1] < 0 || a[i] != hist[len-1] || a[i-1] != hist[len-2]) continue;
        int m = 2;
        while (m < len && m <= i && m < 24 && a[i-m] >= 0 && a[i-m] == hist[len-1-m]) ++m;
        if (m < minimum || m < b.length || m < q->length) continue;
        if (m == q->length && m < 4) continue;
        if (m > b.length) {
            b = (Q38Lookup){.length=m};
            take = 0;
            while (take < want && i+1+take < r->used && a[i+1+take] >= 0) {
                draft[take] = a[i+1+take];
                ++take;
            }
        }
        ++b.occurrences;
        for (int j = 0; j < take && i+1+j < r->used && a[i+1+j] == draft[j]; ++j) ++b.agree[j];
    }
    if (!take || (b.length == q->length && take <= n &&
                  !memcmp(out, draft, (size_t)take * sizeof *out))) return n;
    *q = b;
    memcpy(out, draft, (size_t)take * sizeof *out);
    return take;
}

static inline int q38_reply_same_tail(const Q38Replies *r, const int *tail, int n) {
    return r && r->used > 0 && tail && n > 0 && n <= 8 && n == r->reply_tail_n &&
           !memcmp(r->tail, tail, (size_t)n * sizeof *tail);
}

/* Blend the observed acceptance rate with a suffix-length estimate while
 * the gate is learning. Count only uninterrupted agreement. Charge for the
 * estimated extra PCIe traffic, computation and uncached graph captures. */
static inline int q38_lookup_pick(SpecGate *g, int n, const Q38Lookup *q, double *value) {
    const double t1 = g->t_w[1] > 0.0 ? g->t[1] * 1e3 : 0.0;
    int best = 0;
    double gain = 0.0;
    if (t1 > 0.0 && g->since_plain < SPEC_REFRESH && q->length >= 2 && q->occurrences > 0) {
        const double prior = q->length >= 8 ? .88 : q->length >= 5 ? .82 :
                             q->length >= 4 ? .71 : q->length >= 3 ? .56 : .35;
        const double bus = g->det_bus_gbs > 0.0 ? .77 * g->det_b1 / (g->det_bus_gbs * 1e6) : 0.0;
        double expected = 0.0, p = 1.0;
        for (int j = 0; j < n && j < SPEC_MAX_DRAFTS; ++j) {
            double accept = .40 * prior + .60 * g->det_tacc[q->length >= 3][j];
            if (j) accept = .60 * accept + .40 * prior;
            p *= accept;
            expected += p * ((1.0 + q->agree[j]) / (1.0 + q->occurrences));
            const int rows = j + 2;
            double base = (rows - 1) * (SPEC_DET_ROW_MS + bus);
            if (!(g->det_graphs & (1u << rows))) base += g->det_capture_ms / SPEC_DET_AMORT;
            const double cost = .60 * base + .40 * spec_gate_det_extra_ms(g, rows);
            const double score = expected - cost / t1 - SPEC_DET_MARGIN;
            if (score > gain) { gain = score; best = j + 1; }
        }
    }
    if (!best) ++g->declined[SPEC_SRC_LOOKUP];
    if (value) *value = 1.0 + gain;
    return best;
}
#endif

/* Optional format suggestions for Qwen tool calls. The caller only uses these
 * with the greedy CUDA lookup verifier. All ID tables belong to one request.
 * No draft chooses a function or supplies argument values. */
#ifndef COLI_Q38_TOOL_DRAFT_H
#define COLI_Q38_TOOL_DRAFT_H
#include <string.h>
enum { Q38_TOOL_MAX = 32, Q38_TOOL_WINDOW = 256 };
typedef struct {
    int prompt, ready, count;
    int start, end, nl, lt, gt, stop, fn, param, eq;
    struct { int name, joined, field, combined, required; } entry[Q38_TOOL_MAX];
} Q38ToolDraft;

static int q38_tool_id(const char *text, int vocab) {
    if (!text || !*text) return -1;
    int id = smap_get(&g_rev, text);
    if (id < 0) {
        for (int i = 0; i < g_nspecial; ++i)
            if (g_sp_str[i] && !strcmp(g_sp_str[i], text)) { id = g_sp_id[i]; break; }
    }
    return id >= 0 && id < vocab && id < g_tok_n && g_tok[id] &&
           !strcmp(g_tok[id], text) ? id : -1;
}

static int q38_tool_name(const char *s, int vocab) {
    if (!s || !*s) return -1;
    for (int i = 0; s[i]; ++i) {
        const unsigned c = (unsigned char)s[i];
        if (i >= 80 || !(c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                         (i && c >= '0' && c <= '9'))) return -1;
    }
    return q38_tool_id(s, vocab);
}

/* Some Qwen vocabularies have one piece for an equals sign followed by
 * the identifier. Only validated ASCII names enter this helper. */
static int q38_tool_joined(const char *s, int vocab) {
    char text[82];
    size_t n = strlen(s);
    if (!n || n > sizeof text - 2) return -1;
    text[0] = '=';
    memcpy(text + 1, s, n + 1);
    return q38_tool_id(text, vocab);
}

/* Read only the first required field of a bounded, single-line declaration.
 * A missing entry, a multi-piece identifier or a repeated name is not a hint. */
static void q38_tool_declaration(Q38ToolDraft *a, const char *s, int vocab) {
    if (*s != '{' || a->count >= Q38_TOOL_MAX) return;
    unsigned nodes = 0;
    for (const char *q = s; *q; ++q)
        if ((*q == '[' || *q == '{') && ++nodes > 96) return;
    jval *item = json_parse_checked(s);
    jval *fn = json_get(item, "function"), *params = json_get(fn, "parameters");
    jval *name = json_get(fn, "name"), *req = json_get(params, "required");
    if (name && name->t == J_STR && req && req->t == J_ARR && req->len && req->kids[0] &&
        req->kids[0]->t == J_STR && json_get(json_get(params, "properties"), req->kids[0]->str)) {
        const int nid = q38_tool_name(name->str, vocab);
        const int fid = q38_tool_name(req->kids[0]->str, vocab);
        if (nid >= 0 && fid >= 0) {
            a->entry[a->count].name = nid;
            a->entry[a->count].joined = q38_tool_joined(name->str, vocab);
            a->entry[a->count].field = fid;
            a->entry[a->count].combined = q38_tool_joined(req->kids[0]->str, vocab);
            a->entry[a->count++].required = req->len;
        }
    }
    json_free(item);
}

/* Defer parsing until a real tool start has been generated. Ignore incomplete
 * sections and oversized lines. Do not retain decoded prompt text. */
static int q38_tool_load(Q38ToolDraft *a, const int *prompt, int vocab) {
    a->count = 0;
    char line[4096]; unsigned char piece[256];
    int used = 0, inside = 0;
    for (int i = 0; i < a->prompt && i < 8192; ++i) {
        const int n = decode_id_to_bytes(prompt[i], piece, sizeof piece);
        if (n <= 0) break;
        for (int j = 0; j < n; ++j) {
            if (piece[j] != '\n') {
                if (piece[j] && used < (int)sizeof line - 1) line[used++] = (char)piece[j];
                else used = (int)sizeof line;
                continue;
            }
            if (used < (int)sizeof line) {
                if (used && line[used-1] == '\r') --used;
                line[used] = 0;
                if (!inside) inside = !strcmp(line, "<tools>");
                else if (!strcmp(line, "</tools>")) return 1;
                else q38_tool_declaration(a, line, vocab);
            }
            used = 0;
        }
    }
    a->count = 0;
    return 0;
}

static int q38_tool_start(Q38ToolDraft *a, int vocab) {
    a->ready = -1;
    if (!g_tok || !g_rev.cap || !byte_sym_utf8['\n'][0]) return 0;
    a->start = q38_tool_id("<tool_call>", vocab); a->end = q38_tool_id("</tool_call>", vocab);
    a->nl = q38_tool_id(byte_sym_utf8['\n'], vocab);
    a->lt = q38_tool_id("<", vocab); a->gt = q38_tool_id(">", vocab);
    a->stop = q38_tool_id("</", vocab);
    a->fn = q38_tool_id("function", vocab); a->param = q38_tool_id("parameter", vocab);
    a->eq = q38_tool_id("=", vocab);
    if (a->start < 0 || a->end < 0 || a->nl < 0 || a->lt < 0 || a->gt < 0 ||
        a->stop < 0 || a->fn < 0 || a->param < 0 || a->eq < 0) return 0;
    a->ready = 1;
    return 1;
}

static int q38_tool_continue(const int *pattern, int n, const int *tail, int used,
                             int *out, int room) {
    if (used < 1 || used >= n || memcmp(pattern, tail, (size_t)used * sizeof(int))) return 0;
    int k = n - used < room ? n - used : room;
    memcpy(out, pattern + used, (size_t)k * sizeof(int));
    return k;
}

static int q38_tool_hint(Q38ToolDraft *a, const int *hist, int n, int *out, int room, int vocab) {
    if (!a || a->prompt <= 0 || !hist || !out || room <= 0 || room > SPEC_MAX_DRAFTS ||
        n <= a->prompt || vocab < 1 || a->ready < 0) return 0;
    if (!a->ready && !q38_tool_start(a, vocab)) return 0;
    int at = n;
    while (at > a->prompt && n - at < Q38_TOOL_WINDOW) {
        int id = hist[--at];
        if (id == a->end) return 0;
        if (id == a->start) break;
    }
    if (at >= n || hist[at] != a->start) return 0;
    if (a->ready == 1) {
        a->ready = q38_tool_load(a, hist, vocab) ? 2 : -1;
        if (a->ready < 0) return 0;
    }
    const int *s = hist + at;
    const int size = n - at;
    const int open[] = { a->start, a->nl, a->lt, a->fn };
    if (size < 4) return q38_tool_continue(open, 4, s, size, out, room);
    if (size < 5 || memcmp(s, open, 4 * sizeof(int))) return 0;
    const int split = s[4] == a->eq, name = split ? 5 : 4;
    if (size <= name) return 0;
    int arg = -1, joined = -1, required = 0;
    if (size == name + 1 || s[name+1] == a->gt) {
        for (int i = 0; i < a->count; ++i) {
            const int id = split ? a->entry[i].name : a->entry[i].joined;
            if (id < 0 || s[name] != id) continue;
            if (arg >= 0) { arg = joined = -1; required = 0; break; }
            arg = a->entry[i].field;
            joined = a->entry[i].combined;
            required = a->entry[i].required;
        }
    }
    int begin = name + 1;
    while (begin < size && s[begin] != a->gt && begin < name + 33) ++begin;
    if (begin == name + 33) return 0;
    int mid[] = { a->gt, a->nl, a->lt, a->param, a->eq, arg, a->gt, a->nl };
    int count = arg >= 0 ? 8 : 4;
    if (joined >= 0) {
        mid[4] = joined; mid[5] = a->gt; mid[6] = a->nl;
        count = 7;
    }
    if (begin == size) {
        if (size != name + 1 || arg < 0) return 0;
        int k = room < count ? room : count;
        memcpy(out, mid, (size_t)k * sizeof(int));
        return k;
    }
    if (size - begin < count)
        return q38_tool_continue(mid, count, s + begin, size - begin, out, room);
    if (memcmp(s + begin, mid, 4 * sizeof(int))) return 0;
    const int close[] = { a->nl, a->stop, a->param, a->gt, a->nl,
                          a->stop, a->fn, a->gt, a->nl, a->end };
    for (int j = 9; j >= 2; --j) {
        if (j > size || memcmp(hist + n - j, close, (size_t)j * sizeof(int))) continue;
        int stop = j <= 5 && required != 1 ? 5 : 10;
        return q38_tool_continue(close, stop, hist + n - j, j, out, room);
    }
    return 0;
}

/* Keep the existing proposal if a tool hint disagrees. A replacement has
 * to justify the incremental cost of every additional row. As elsewhere,
 * an uncaptured graph is charged over the gate's amortization window. */
static int q38_tool_pick(const SpecGate *g, int mode, int *out, int k, const int *draft, int n,
                         const int *eos, int n_eos) {
    if (!g || g->off || g->det != 2 || !out || !draft || mode < 1 || mode > 2 ||
        (mode == 1 && k) || k < 0 || k >= n || n > SPEC_MAX_DRAFTS ||
        g->since_plain >= SPEC_REFRESH || !(g->t_w[1] > 0) || !(g->t[1] > 0)) return k;
    for (int j = 0; j < n; ++j)
        for (int e = 0; e < n_eos; ++e)
            if (draft[j] == eos[e]) { n = j; break; }
    if (k >= n || (k && memcmp(out, draft, (size_t)k * sizeof(int)))) return k;
    const double extra = spec_gate_det_extra_ms(g, n + 1) - spec_gate_det_extra_ms(g, k + 1);
    if (!(extra < .90 * (n - k) * g->t[1] * 1e3)) return k;
    memcpy(out, draft, (size_t)n * sizeof(int));
    return n;
}
#endif

/* Suggest repeated ASCII identifier fragments from this request's committed
 * prefix. A space, slash or quote can be part of the first BPE token. Only
 * that leading punctuation is ignored. Every proposed ID is copied exactly
 * and must go through the ordinary greedy verification and rollback. */
#ifndef COLI_Q38_LEX_DRAFT_H
#define COLI_Q38_LEX_DRAFT_H
#include <string.h>
#include <stdlib.h>
#include <stdint.h>

typedef struct {
    const char *body;
    int len, skip, letter, marked;
} Q38LexPiece;

static Q38LexPiece q38_lex_piece(int id, int vocab) {
    Q38LexPiece x = {0};
    if (!g_tok || id < 0 || id >= vocab || id >= g_tok_n || !g_tok[id]) return x;
    const char *s = g_tok[id];
    for (int j = 0; s[j]; ++j) {
        const unsigned c = (unsigned char)s[j];
        const int cap = c >= 'A' && c <= 'Z', lower = c >= 'a' && c <= 'z';
        if (j >= 96) return (Q38LexPiece){0};
        if (cap || lower || c == '_' || (c >= '0' && c <= '9')) {
            if (!x.body) { x.body = s + j; x.skip = j; }
            ++x.len;
            x.letter |= cap | lower;
            x.marked |= !lower;
        } else if (x.body) return (Q38LexPiece){0};
    }
    return x;
}

static int q38_lex_begin(const int *hist, int i, Q38LexPiece x, int vocab) {
    return x.skip || !i || !q38_lex_piece(hist[i - 1], vocab).body;
}

/* A request-local reverse list per hash bucket. Both search paths need
 * the final token of the match. Equal IDs, and equal identifier bodies
 * with different leading punctuation, must reach the same bucket.
 * Collisions are harmless: keep all of the original comparisons below. */
enum { Q38_LOOKUP_BITS = 12, Q38_LOOKUP_BUCKETS = 1 << Q38_LOOKUP_BITS };
typedef struct {
    int *data;
    int capacity, count;
} Q38HistoryIndex;

static inline unsigned q38_history_key(int token, int vocab) {
    const Q38LexPiece p = q38_lex_piece(token, vocab);
    const uint32_t v = p.body ? ((unsigned)p.len << 16) | ((unsigned char)p.body[0] << 8) |
                                (unsigned char)p.body[p.len - 1] : (uint32_t)token;
    return (v * 2654435761u) >> (32 - Q38_LOOKUP_BITS);
}

/* Index only committed tokens, on demand. The first words hold the
 * bucket heads. The remainder holds one predecessor for each position.
 * A rewind clears count. Missing memory falls back to the full scan. */
static inline const int *q38_history_links(Q38HistoryIndex *idx, const int *hist,
                                            int len, int cap, int vocab) {
    if (!hist || len < 1024 || len > cap || (size_t)cap > SIZE_MAX / sizeof(int) - Q38_LOOKUP_BUCKETS)
        return NULL;
    if (idx->capacity < len) {
        int *data = (int *)realloc(idx->data, ((size_t)cap + Q38_LOOKUP_BUCKETS) * sizeof(int));
        if (!data) return NULL;
        idx->data = data;
        idx->capacity = cap;
    }
    int *head = idx->data, *prev = head + Q38_LOOKUP_BUCKETS;
    if (!idx->count || idx->count > len) {
        for (int j = 0; j < Q38_LOOKUP_BUCKETS; ++j) head[j] = -1;
        idx->count = 0;
    }
    for (int j = idx->count; j < len; ++j) {
        const unsigned k = q38_history_key(hist[j], vocab);
        prev[j] = head[k];
        head[k] = j;
    }
    idx->count = len;
    return prev;
}

/* Return the length of the common proposal, or abstain. A candidate for
 * position j must agree with at least four fifths of all prior matches
 * through that position. End-of-word votes are part of the denominator. */
static int q38_lex_hint_from(const int *hist, int n, int *out, int room, int vocab, const int *prev) {
    enum { WINDOW = 16384, MATCHES = 64, MAX_WORD = 16 };
    if (!hist || !out || room <= 0 || room > SPEC_MAX_DRAFTS || n < 3 || vocab < 1) return 0;
    int start = n, chars = 0, letter = 0, marked = 0;
    Q38LexPiece first = {0};
    for (;;) {
        if (start == 0 || n - start == MAX_WORD) return 0;
        first = q38_lex_piece(hist[--start], vocab);
        if (!first.body) return 0;
        chars += first.len;
        letter |= first.letter;
        marked |= first.marked;
        if (q38_lex_begin(hist, start, first, vocab)) break;
    }
    if (chars < 2 || !letter) return 0;
    const int parts = n - start, lo = n > WINDOW ? n - WINDOW : 0;
    int at[MATCHES], count = 0;
    for (int last = prev ? prev[n - 1] : start - 2; last >= lo + parts - 1 && count < MATCHES;
         last = prev ? prev[last] : last - 1) {
        if (last > start - 2) continue;
        const int i = last - parts + 1;
        if (parts > 1 && (hist[i + parts - 1] != hist[n - 1] ||
            memcmp(hist + i + 1, hist + start + 1, (size_t)(parts - 1)*sizeof(int)))) continue;
        Q38LexPiece a = q38_lex_piece(hist[i], vocab);
        if (a.len != first.len || !a.body || memcmp(a.body, first.body, (size_t)first.len) ||
            !q38_lex_begin(hist, i, a, vocab)) continue;
        at[count++] = i + parts;
    }
    int length = 0, left = count, ids[SPEC_MAX_DRAFTS];
    for (int j = 0; left && j < room; ++j) {
        int vote = -1, balance = 0;
        for (int q = 0; q < left; ++q) {
            if (at[q] >= start) continue;
            const int v = hist[at[q]];
            if (!balance) vote = v;
            balance += v == vote ? 1 : -1;
        }
        Q38LexPiece piece = q38_lex_piece(vote, vocab);
        if (!piece.body || (piece.skip && !(piece.skip == 1 &&
            (piece.body[-1] == '.' || piece.body[-1] == '-')))) break;
        int k = 0;
        for (int q = 0; q < left; ++q)
            if (at[q] < start && hist[at[q]] == vote) at[k++] = at[q] + 1;
        if (5*k < 4*count) break;
        left = k;
        marked |= piece.marked || piece.skip;
        ids[length++] = vote;
    }
    if (!length || !marked) return 0;
    memcpy(out, ids, (size_t)length * sizeof(int));
    return length;
}

static inline int q38_lex_hint(const int *hist, int n, int *out, int room, int vocab) {
    return q38_lex_hint_from(hist, n, out, room, vocab, NULL);
}
#endif
