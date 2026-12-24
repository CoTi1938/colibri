/* A streaming slot owns its storage. The engine lends only the GGUF
 * file descriptors and offsets, never a pointer into its RAM cache. */
#ifndef COLI_VK_METAL_READ_H
#define COLI_VK_METAL_READ_H
#include "vk_tier.h"
#include "ggml_quants.h"
#include "mac_read.h"

typedef struct {
    VktFileRange src;
    uint8_t *rows;
    float *scales;                 /* NULL for the GGUF layout */
    size_t bytes;                  /* destination rows, excluding scales */
} VktFileRead;

/* Return the exact destination stride, or zero to use the ordinary loader.
 * Check all three file ranges before changing any of the slot's views. */
static inline size_t vkt_file_stride(const VktFileRange *src, int fmt, int gs, int I, int O) {
    const int t = src->type;
    if (I <= 0 || O <= 0 || src->fd < 0 || t < 0 || t >= GQ_TYPE_MAX ||
        src->offset > INT64_MAX || src->bytes > INT64_MAX - src->offset) return 0;
    const int64_t rb = gq_row_bytes(t, I);
    if (rb <= 0 || (uint64_t)rb > SIZE_MAX / O || (size_t)rb * O != src->bytes) return 0;
    if (fmt == 100 + t) return (size_t)rb;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (fmt == 13 && gs == 32 && gq_neon32_ok(t) && rb <= I && (size_t)I <= SIZE_MAX / O)
        return (size_t)I;
#else
    (void)gs;
#endif
    return 0;
}

static inline int vkt_file_read(const VktFileRead *job) {
    const VktFileRange *src = &job->src;
    if (!job->rows || !src->bytes || job->bytes < src->bytes) return 0;
    uint8_t *in = job->rows + (job->bytes - src->bytes);
    if (coli_mac_pread(src->fd, in, src->offset, src->bytes)) return 0;
    if (!job->scales) return job->bytes == src->bytes;
#if defined(__aarch64__) && defined(__ARM_NEON)
    /* Input starts at the end of the destination. For N blocks, B input
     * bytes and L output bytes per block (B <= L), input j starts at
     * j*L + (N-j)*(L-B). Writing block j never touches input j+1.
     * Save j first if its scales or codes overlap the output. */
    const int t = src->type;
    if (!gq_neon32_ok(t)) return 0;
    const size_t bl = GQ_TYPES[t].blck, bytes = GQ_TYPES[t].bytes;
    uint8_t block[256];
    if (!bytes || bytes > bl || bl > sizeof block ||
        job->bytes % bl || job->bytes / bl * bytes != src->bytes) return 0;
    for (size_t j = 0; j < job->bytes; j += bl, in += bytes) {
        const uint8_t *data = in;
        if (in < job->rows + j + bl) { memcpy(block, in, bytes); data = block; }
        if (!gq_block_i8_neon(t, data, 1.f, (int8_t *)job->rows + j, job->scales + j/32)) return 0;
    }
    return 1;
#else
    return 0;
#endif
}
#endif
