/* Linux first touch for the large, independent blocks of a CUDA expert pool.
 * Only the short-lived workers change their affinity. Respect the caller's
 * allowed CPUs even when a container exposes the entire machine in sysfs. */
#ifndef COLI_Q38_POOL_H
#define COLI_Q38_POOL_H
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static inline int q38_pool_cpus(cpu_set_t *out, const cpu_set_t *allowed, const char *list) {
    CPU_ZERO(out);
    while (*list && *list != '\n') {
        char *end;
        long first = strtol(list, &end, 10), last = first;
        if (end == list || first < 0) return 0;
        if (*end == '-') {
            list = end + 1;
            last = strtol(list, &end, 10);
            if (end == list || last < first) return 0;
        }
        for (long i = first; i <= last && i < CPU_SETSIZE; ++i)
            if (CPU_ISSET(i, allowed)) CPU_SET(i, out);
        if (!*end || *end == '\n') break;
        if (*end != ',' || !end[1]) return 0;
        list = end + 1;
    }
    return CPU_COUNT(out);
}

static inline int q38_pool_local(cpu_set_t *out, const cpu_set_t *allowed, const char *pci) {
    if (!pci || !*pci || getenv("OMP_PROC_BIND") || getenv("OMP_PLACES")) return 0;
    char path[128], line[4096];
    int n = snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/local_cpulist", pci);
    if (n <= 0 || (size_t)n >= sizeof path) return 0;
    for (int i = 0; i < n; ++i) if (path[i] >= 'A' && path[i] <= 'F') path[i] += 'a' - 'A';
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    const int count = fgets(line, sizeof line, f) ? q38_pool_cpus(out, allowed, line) : 0;
    fclose(f);
    return count;
}

typedef struct {
    void *start;
    size_t size, page;
    const cpu_set_t *cpus;
} Q38PoolSpan;

/* Private anonymous mappings start zeroed. Write a single byte on each
 * page to establish placement without streaming a second full zero fill
 * through RAM. The volatile store also forces a private writable page. */
static inline void q38_pool_populate(const Q38PoolSpan *span) {
    volatile unsigned char *p = (volatile unsigned char *)span->start;
    for (size_t j = 0; j < span->size; j += span->page) p[j] = 0;
}

static inline void *q38_pool_touch(void *arg) {
    Q38PoolSpan *span = (Q38PoolSpan *)arg;
    if (span->cpus) (void)sched_setaffinity(0, sizeof(cpu_set_t), span->cpus);
    q38_pool_populate(span);
    return NULL;
}

/* Tune on real blocks of one pool, including CUDA registration time.
 * The first mapping warms up the allocator. Compare two matching pairs
 * before using extra CPU threads. Transparent huge pages can get costly
 * as memory fills up, so revert to base pages after two slower blocks. */
typedef struct {
    unsigned blocks, slow;
    double ordinary[2];
} Q38PoolPlan;

static inline int q38_pool_wide(const Q38PoolPlan *p) {
    if (p->blocks < 5) return p->blocks == 2 || p->blocks == 3;
    return p->ordinary[1] > 0. && p->ordinary[1] < .90 * p->ordinary[0];
}
static inline int q38_pool_large(const Q38PoolPlan *p) {
    return p->blocks >= 5 && p->slow < 2 && p->ordinary[q38_pool_wide(p)] > 0.;
}
static inline void q38_pool_sample(Q38PoolPlan *p, size_t bytes, double millis) {
    if (bytes < (16u << 20) || !(millis > 0.)) return;
    const double rate = millis / (double)bytes;
    const int wide = q38_pool_wide(p);
    if (p->blocks > 0 && p->blocks < 5) p->ordinary[wide] += rate * .5;
    else if (q38_pool_large(p)) p->slow = rate > p->ordinary[wide] ? p->slow + 1 : 0;
    ++p->blocks;
}

/* Only the GPU accesses a new KV plane before its first download.
 * Let the pinning operation populate anonymous pages directly, avoiding
 * migration of already touched pages under memory pressure. Keep the
 * affinitized workers when they would select a narrower set of CPUs. */
static inline void *q38_pool_plane(size_t bytes, const char *pci) {
#ifdef MADV_HUGEPAGE
    cpu_set_t allowed, local;
    if (bytes < (16u << 20) || sched_getaffinity(0, sizeof allowed, &allowed) ||
        !q38_pool_local(&local, &allowed, pci) || !CPU_EQUAL(&local, &allowed)) return NULL;
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return NULL;
    if (madvise(p, bytes, MADV_HUGEPAGE) == 0) return p;
    (void)munmap(p, bytes);
#else
    (void)bytes; (void)pci;
#endif
    return NULL;
}

/* Each mapping has private boundary pages. Registering adjacent heap
 * allocations separately could otherwise pin the same page twice. */
static inline void *q38_pool_pages(size_t bytes, const char *pci, const Q38PoolPlan *plan) {
    enum { workers = 16 };
    cpu_set_t allowed, local;
    if (bytes < (16u << 20) || sched_getaffinity(0, sizeof allowed, &allowed) != 0) return NULL;
    const int nearby = q38_pool_local(&local, &allowed, pci);
    int nt = nearby ? nearby : CPU_COUNT(&allowed);
    if (nt < 2) return NULL;
    const int limit = q38_pool_wide(plan) ? workers : 8;
    if (nt > limit) nt = limit;
    if (nt > (int)(bytes >> 23)) nt = (int)(bytes >> 23);
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || bytes / (size_t)page < (size_t)nt) return NULL;
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return NULL;
#ifdef MADV_HUGEPAGE
    /* A hint, never a requirement. The mapping and page walk work on
     * ordinary pages when the kernel cannot provide large ones. */
    if (q38_pool_large(plan)) (void)madvise(p, bytes, MADV_HUGEPAGE);
#endif
    pthread_t threads[workers];
    Q38PoolSpan spans[workers];
    int started = 0;
    const size_t chunk = bytes / nt / (size_t)page * (size_t)page;
    for (int j = 0; j < nt; ++j) {
        Q38PoolSpan *span = &spans[j];
        span->start = (char *)p + j * chunk;
        span->size = (j + 1 == nt) ? bytes - j * chunk : chunk;
        span->page = (size_t)page;
        span->cpus = nearby ? &local : NULL;
        if (!pthread_create(&threads[started], NULL, q38_pool_touch, span)) ++started;
        else q38_pool_populate(span);
    }
    for (int j = 0; j < started; ++j) pthread_join(threads[j], NULL);
    return p;
}
#endif
