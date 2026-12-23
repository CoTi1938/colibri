/* Reversible packing of five GGML IQ4_NL blocks. The 80 bytes of codes and
 * the low byte of each binary16 scale are kept verbatim. Five signed scale
 * high bytes in 0..12 fit in one base-26 word (24 bits). Larger values use
 * the remaining codes as indices into a five-byte overflow array. */
#ifndef COLI_Q38_PLE_PACK_H
#define COLI_Q38_PLE_PACK_H
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* Independent packets let PLE fetch arbitrary rows. The stream is built
 * locally from native blocks. Neither the file format nor GPU kernels change. */
#ifndef COLI_Q38_PLE_ANS_H
#define COLI_Q38_PLE_ANS_H
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

enum {
    Q38A_BITS = 12, Q38A_M = 1 << Q38A_BITS, Q38A_LO = 1 << 23,
    Q38A_RAW = 1 << 23, Q38A_PAGE = 65536, Q38A_GROUP = 16,
    Q38A_ROW = 90, Q38A_WORK = Q38A_PAGE * (Q38A_ROW + 1),
    Q38A_BINS = 16 * 5
};
typedef struct {
    uint32_t dec[Q38A_M];
    uint16_t start[256], freq[256];
} Q38AnsTable;
typedef struct { Q38AnsTable scale, codes[Q38A_BINS]; } Q38AnsModel;
typedef struct {
    Q38AnsModel model;
    size_t size;
    size_t offset[];
} Q38Ans;

static inline void q38a_table(Q38AnsTable *t, const uint32_t *hist, uint64_t n) {
    unsigned base = 0;
    uint64_t total = 0;
    for (unsigned s = 0; s < 256; s++) {
        total += hist[s];
        unsigned end = (unsigned)((total * Q38A_M + n / 2) / n);
        unsigned freq = end - base;
        t->start[s] = base;
        t->freq[s] = freq;
        /* Entries for a degenerate alphabet are never used. */
        for (unsigned j = 0; j < freq; j++)
            t->dec[base + j] = s | (j << 8) | (freq << 20);
        base = end;
    }
}
/* The first endpoint of an IQ4_NL block is usually unique. After
 * it appears, another endpoint has a different probability. The scale
 * and the first part of the block select the same distribution in
 * either direction, without recording a selector in the stream. */
static inline int q38a_edge(uint8_t v) {
    return !(v & 15) || !(v >> 4);
}
static inline int q38a_bin(unsigned hi, int j, int seen) {
    /* Until the first endpoint, its likelihood rises near the end of
     * the block. The last byte has a distribution of its own. */
    return (hi & 15) * 5 + (seen ? 4 : (j >= 11) + (j >= 15) + (j >= 17));
}
/* A single unseen scale byte sends the whole packet to the raw path.
 * Cover the immediate neighbors of the sampled bytes without spending
 * probability mass on the rest of the alphabet. */
static inline void q38a_scales(Q38AnsTable *t, const uint32_t *hi, uint64_t n) {
    if (!n) { memset(t, 0, sizeof *t); return; }
    const uint32_t plus = (uint32_t)(n / (Q38A_M - 256)) + 1;
    uint32_t scales[256];
    uint64_t total = 0;
    for (int j = 0; j < 256; ++j) {
        if (hi[j] == n) { q38a_table(t, hi, n); return; }
        const int covered = hi[j] || (j && hi[j - 1]) || (j < 255 && hi[j + 1]);
        scales[j] = covered ? hi[j] + plus : 0;
        total += scales[j];
    }
    q38a_table(t, scales, total);
}
static inline void q38a_train(Q38AnsModel *c, const uint8_t *src, size_t rows) {
    uint32_t hi[256] = {0}, code[Q38A_BINS][256] = {{0}};
    for (size_t i = 0; i < rows * 5; i++, src += 18) {
        hi[src[1]]++;
        int seen = 0;
        for (int j = 2; j < 18; j++) {
            code[q38a_bin(src[1], j, seen)][src[j]]++;
            seen |= q38a_edge(src[j]);
        }
    }
    q38a_scales(&c->scale, hi, rows * 5);
    for (int k = 0; k < Q38A_BINS; ++k) {
        uint64_t count = 0;
        for (int j = 0; j < 256; ++j) count += code[k][j];
        const uint32_t plus = (uint32_t)(count / (Q38A_M - 256)) + 1;
        for (int j = 0; j < 256; ++j) code[k][j] += plus;
        q38a_table(&c->codes[k], code[k], count + 256 * plus);
    }
}
static inline int q38a_put(const Q38AnsTable *d, uint8_t sym, uint32_t *state, uint8_t **out) {
    const uint32_t f = d->freq[sym], b = d->start[sym];
    if (!f || f == Q38A_M) return 0;
    uint32_t x = *state;
    const uint32_t limit = ((Q38A_LO >> Q38A_BITS) << 8) * f;
    while (x >= limit) { *--*out = (uint8_t)x; x >>= 8; }
    *state = ((x / f) << Q38A_BITS) + x % f + b;
    return 1;
}
static inline uint8_t q38a_get(const Q38AnsTable *d, uint32_t *state, const uint8_t **in) {
    uint32_t x = *state;
    const uint32_t sym = d->dec[x & (Q38A_M - 1)];
    x = (sym >> 20) * (x >> Q38A_BITS) + ((sym >> 8) & (Q38A_M - 1));
    if (x < Q38A_LO) {
        x = (x << 8) | *(*in)++;
        if (x < Q38A_LO) x = (x << 8) | *(*in)++;
    }
    *state = x;
    return (uint8_t)sym;
}
/* Low scale bytes are almost uniform. The other bytes enter a byte-wise
 * range ANS stream in reverse order. A symbol emits at most two bytes. */
static inline size_t q38a_packet(const Q38AnsModel *c, uint8_t *out, const uint8_t *src, int rows) {
    uint8_t work[Q38A_GROUP * Q38A_ROW * 2], *end = work + sizeof work, *p = end;
    uint32_t st = Q38A_LO;
    const int count = rows * 5;
    for (int b = count - 1; b >= 0; b--) {
        const uint8_t *block = src + 18*b;
        int first = 2;
        while (first < 18 && !q38a_edge(block[first])) ++first;
        for (int i = 17; i >= 2; i--) {
            const int bin = q38a_bin(block[1], i, i > first);
            if (!q38a_put(&c->codes[bin], block[i], &st, &p)) return 0;
        }
        if (!q38a_put(&c->scale, src[18*b+1], &st, &p)) return 0;
        out[b] = src[18*b];
    }
    const size_t size = count + 4 + (size_t)(end - p);
    if (size >= (size_t)rows * Q38A_ROW) return 0;
    memcpy(out + count, &st, 4);
    memcpy(out + count + 4, p, (size_t)(end - p));
    return size;
}
/* Three little-endian bytes per packet. Bit 23 indicates an unencoded
 * packet (including any symbol absent from the sample). */
static inline size_t q38a_page(const Q38AnsModel *c, uint8_t *dst, const uint8_t *src, int rows) {
    size_t at = ((rows + Q38A_GROUP - 1) / Q38A_GROUP) * 3;
    for (int i = 0; i < rows; i += Q38A_GROUP) {
        const int n = rows - i < Q38A_GROUP ? rows - i : Q38A_GROUP;
        size_t bytes = q38a_packet(c, dst + at, src + i * Q38A_ROW, n);
        unsigned loc = (unsigned)at;
        if (!bytes) {
            loc |= Q38A_RAW;
            bytes = Q38A_ROW * n;
            memcpy(dst + at, src + i * Q38A_ROW, bytes);
        }
        uint8_t *ent = dst + (i / Q38A_GROUP) * 3;
        for (int k = 0; k < 3; k++) ent[k] = (uint8_t)(loc >> (8*k));
        at += bytes;
    }
    return at;
}
static inline void q38a_read(const Q38AnsModel *c, const uint8_t *page, int rows, int i, uint8_t *raw) {
    const int first = i / Q38A_GROUP * Q38A_GROUP, j = i - first;
    const int count = (rows - first < Q38A_GROUP ? rows - first : Q38A_GROUP) * 5;
    const uint8_t *d = page + i / Q38A_GROUP * 3;
    const unsigned off = d[0] | ((unsigned)d[1] << 8) | ((unsigned)d[2] << 16);
    if (off & Q38A_RAW) {
        memcpy(raw, page + (off & (Q38A_RAW - 1)) + j * Q38A_ROW, Q38A_ROW);
        return;
    }
    const uint8_t *s = page + off;
    uint32_t state;
    memcpy(&state, s + count, 4);
    const uint8_t *p = s + count + 4;
    for (int k = 0; k < (j + 1) * 5; ++k) {
        const uint8_t hi = q38a_get(&c->scale, &state, &p);
        uint8_t *dst = k < j * 5 ? NULL : raw + (k - j * 5) * 18;
        if (dst) { dst[0] = s[k]; dst[1] = hi; }
        int seen = 0;
        for (int b = 2; b < 18; ++b) {
            uint8_t value = q38a_get(&c->codes[q38a_bin(hi, b, seen)], &state, &p);
            if (dst) dst[b] = value;
            seen |= q38a_edge(value);
        }
    }
}
#endif

enum { Q38_PLE_RAW = 90, Q38_PLE_SMALL = 88,
       Q38_PLE_DIRECT = 26 * 26 * 26 * 26 * 26,
       Q38_PLE_SPILLS = (1 << 24) - Q38_PLE_DIRECT };

typedef struct {
    uint8_t *rows, *overflow;
    size_t count, limit;
    uint32_t used;
    Q38Ans *ans;
} Q38PlePack;

static inline void q38_ple_pack_free(Q38PlePack *p) {
    free(p->ans);
    free(p->rows);
    free(p->overflow);
    memset(p, 0, sizeof(*p));
}

static inline size_t q38_ple_pack_limit(size_t n) {
    const size_t lim = n / 64;
    return lim < Q38_PLE_SPILLS ? lim : Q38_PLE_SPILLS;
}
static inline size_t q38_ple_pack_bytes(size_t n) {
    if (!n || n > SIZE_MAX / Q38_PLE_RAW) return 0;
    return n * Q38_PLE_SMALL + 5 * q38_ple_pack_limit(n);
}
static inline int q38_ple_pack_init(Q38PlePack *p, size_t n) {
    if (p->rows || !q38_ple_pack_bytes(n)) return 0;
    p->count = n;
    p->limit = q38_ple_pack_limit(n);
    p->used = 0;
    p->rows = (uint8_t *)malloc(n * Q38_PLE_SMALL);
    if (p->limit) p->overflow = (uint8_t *)malloc(p->limit * 5);
    if (!p->rows || (p->limit && !p->overflow)) {
        q38_ple_pack_free(p);
        return 0;
    }
    return 1;
}

/* Called for disjoint rows at startup. Publish the table only after all
 * workers have succeeded. A bad fit falls back to the original GGUF. */
static inline int q38_ple_pack_row(Q38PlePack *p, size_t row, const uint8_t *src) {
    uint8_t *dst = p->rows + row * Q38_PLE_SMALL;
    uint32_t word = 0, spill = 0;
    for (int j = 0; j < 5; j++) {
        const uint8_t *b = src + j * 18;
        memcpy(dst + 16 * j, b + 2, 16);
        dst[80+j] = b[0];
        const unsigned hi = b[1] & 127;
        spill |= hi > 12;
        word = word * 26 + 2 * hi + (b[1] >> 7);
    }
    if (spill) {
        uint32_t slot = __atomic_fetch_add(&p->used, 1, __ATOMIC_RELAXED);
        if (slot >= p->limit) return 0;
        for (int j = 0; j < 5; j++) p->overflow[slot*5+j] = src[j*18+1];
        word = Q38_PLE_DIRECT + slot;
    }
    dst[85] = (uint8_t)word;
    dst[86] = (uint8_t)(word >> 8);
    dst[87] = (uint8_t)(word >> 16);
    return 1;
}
static inline void q38_ple_unpack(const Q38PlePack *p, size_t row, uint8_t *dst) {
    if (p->ans) {
        const size_t page = row / Q38A_PAGE;
        const size_t left = p->count - page * Q38A_PAGE;
        q38a_read(&p->ans->model, p->rows + p->ans->offset[page],
                  left < Q38A_PAGE ? (int)left : Q38A_PAGE, (int)(row % Q38A_PAGE), dst);
        return;
    }
    const uint8_t *src = p->rows + row * Q38_PLE_SMALL;
    const unsigned word = src[85] | ((unsigned)src[86] << 8) | ((unsigned)src[87] << 16);
    const uint8_t *high = word >= Q38_PLE_DIRECT ? p->overflow + 5 * (word-Q38_PLE_DIRECT) : NULL;
    unsigned w = word;
    for (int j = 4; j >= 0; j--) {
        uint8_t *b = dst + j * 18;
        b[0] = src[80+j];
        const unsigned sym = w % 26;
        b[1] = high ? high[j] : (uint8_t)((sym >> 1) | ((sym & 1) << 7));
        w /= 26;
        memcpy(b + 2, src + j * 16, 16);
    }
}
#endif
