/* Overlap GGUF reads with CPU work while a Metal chain is active. */
#ifndef COLI_MAC_EXPERT_IO_H
#define COLI_MAC_EXPERT_IO_H
#if defined(__APPLE__) && defined(__aarch64__) && defined(COLI_METAL) && defined(COLI_VULKAN) && defined(_OPENMP)
#define COLI_MAC_EXPERT_READS 1
#include <dispatch/dispatch.h>
#include <omp.h>
#include <stdint.h>

enum { COLI_IO_WINDOW = 16, COLI_IO_PARTS = 3, COLI_IO_AHEAD = 4 };

/* Identically sized, engine-owned weight buffers. Only the engine
 * thread transfers ownership. A detached slot keeps its position in
 * the LRU, and must be refilled before its bytes can be used again. */
typedef struct {
    uint8_t *storage[COLI_IO_WINDOW];
    int width, count;
} ColiExpertBuffers;
static inline uint8_t *coli_buffer_take(ColiExpertBuffers *p) {
    if (!p->count) return NULL;
    uint8_t *base = p->storage[--p->count];
    p->storage[p->count] = NULL;
    return base;
}
static inline int coli_buffer_park(ColiExpertBuffers *p, uint8_t *base) {
    if (!base || p->count >= p->width || p->count >= COLI_IO_WINDOW) return 0;
    p->storage[p->count++] = base;
    return 1;
}

/* The engine thread reserves the destinations in cache order. Each worker
 * fills one whole expert or a disjoint matrix. No weight buffers live in
 * the queue. Wait before reading a destination and advance only once the
 * next job can safely use its reservation. Drain before leaving the scope. */
typedef void (*ColiReadExpert)(void *ctx, int index, int part);
typedef struct {
    ColiReadExpert read;
    void *ctx;
    int index, part;
} ColiReadPart;
typedef struct {
    dispatch_group_t ready[COLI_IO_WINDOW];
    ColiReadPart task[COLI_IO_WINDOW][COLI_IO_PARTS];
    int total, width, parts, current;
} ColiExpertReads;

static void coli_read_part(void *ptr) {
    ColiReadPart *job = ptr;
    job->read(job->ctx, job->index, job->part);
}
static void coli_read_enqueue(ColiExpertReads *queue, int i) {
    const int slot = i % queue->width;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (int k = 0; k < queue->parts; k++) {
        ColiReadPart *job = &queue->task[slot][k];
        job->index = i;
        dispatch_group_async_f(queue->ready[slot], q, job, coli_read_part);
    }
}
static int coli_reads_start(ColiExpertReads *queue, void *ctx, ColiReadExpert read,
                            int count, int width, int parts) {
    if (count < 2 || width < 1 || width > COLI_IO_WINDOW || parts < 1 || parts > COLI_IO_PARTS ||
        omp_in_parallel() || omp_get_max_threads() < 2) return 0;
    queue->total = count;
    queue->width = width < count ? width : count;
    queue->parts = parts;
    queue->current = 0;
    for (int i = 0; i < queue->width; i++) {
        queue->ready[i] = dispatch_group_create();
        if (!queue->ready[i]) {
            for (int j = 0; j < i; j++) dispatch_release(queue->ready[j]);
            return 0;
        }
        for (int k = 0; k < parts; k++) queue->task[i][k] = (ColiReadPart){read, ctx, i, k};
    }
    for (int i = 0; i < queue->width; i++) coli_read_enqueue(queue, i);
    return 1;
}
static void coli_read_wait(ColiExpertReads *queue) {
    dispatch_group_wait(queue->ready[queue->current % queue->width], DISPATCH_TIME_FOREVER);
}
static void coli_read_advance(ColiExpertReads *queue) {
    const int i = queue->current++;
    if (i + queue->width < queue->total) coli_read_enqueue(queue, i + queue->width);
    else dispatch_release(queue->ready[i % queue->width]);
}
#endif
#endif
