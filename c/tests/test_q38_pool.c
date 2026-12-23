/* Host-side checks for the Linux pool mapping. No CUDA runtime required. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#if defined(__linux__)
#include "../q38_pool.h"
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)
int main(void) {
    cpu_set_t allowed, selected, before, after;
    CPU_ZERO(&allowed);
    CPU_SET(1, &allowed);
    CPU_SET(7, &allowed);
    CPU_SET(42, &allowed);
    CPU_SET(144, &allowed);
    CHECK(q38_pool_cpus(&selected, &allowed, "0-7,41-44,96-127\n") == 3);
    CHECK(CPU_ISSET(1, &selected) && CPU_ISSET(7, &selected) && CPU_ISSET(42, &selected));
    CHECK(q38_pool_cpus(&selected, &allowed, "11,144,3072-4096") == 1 && CPU_ISSET(144, &selected));
    CHECK(!q38_pool_cpus(&selected, &allowed, "0,8-40,1024"));
    CHECK(!q38_pool_cpus(&selected, &allowed, ""));
    CHECK(!q38_pool_cpus(&selected, &allowed, "0-9,11-"));
    CHECK(!q38_pool_cpus(&selected, &allowed, "7-2"));
    CHECK(!q38_pool_cpus(&selected, &allowed, "-1"));
    CHECK(!q38_pool_cpus(&selected, &allowed, "1:2"));
    /* A non-page-aligned tail must be touched without crossing either
     * boundary. Existing zero-filled bytes need no second full write. */
    unsigned char guard[269];
    memset(guard, 0x5a, sizeof guard);
    Q38PoolSpan slice = {guard + 1, sizeof guard - 2, 64, NULL};
    q38_pool_populate(&slice);
    for (size_t j = 0; j < sizeof guard; ++j)
        CHECK(guard[j] == (j && j + 1 < sizeof guard && (j - 1) % 64 == 0 ? 0 : 0x5a));
    const size_t block = 256u << 20;
    Q38PoolPlan plan = {0};
    CHECK(!q38_pool_pages(4096, NULL, &plan));
    CHECK(!q38_pool_large(&plan) && !q38_pool_wide(&plan));
    q38_pool_sample(&plan, 4096, 10.);
    q38_pool_sample(&plan, block, 0.);
    CHECK(!plan.blocks);
    q38_pool_sample(&plan, block, 500.); /* warm-up */
    q38_pool_sample(&plan, block, 60.);
    CHECK(q38_pool_wide(&plan) && !q38_pool_large(&plan));
    q38_pool_sample(&plan, block, 45.);
    q38_pool_sample(&plan, block / 2, 22.5);
    CHECK(!q38_pool_wide(&plan) && !q38_pool_large(&plan));
    Q38PoolPlan narrow = plan;
    q38_pool_sample(&narrow, block, 38.);
    CHECK(!q38_pool_wide(&narrow));
    q38_pool_sample(&plan, block, 60.);
    CHECK(q38_pool_wide(&plan) && q38_pool_large(&plan));
    q38_pool_sample(&plan, block, 70.);
    CHECK(q38_pool_large(&plan));
    q38_pool_sample(&plan, block, 15.);
    q38_pool_sample(&plan, block, 55.);
    CHECK(q38_pool_large(&plan));
    q38_pool_sample(&plan, block / 2, 28.);
    CHECK(!q38_pool_large(&plan));
    q38_pool_sample(&plan, block, 10.);
    CHECK(!q38_pool_large(&plan) && q38_pool_wide(&plan));
    if (sched_getaffinity(0, sizeof before, &before) == 0) {
        size_t bytes = (16u << 20) + 35;
        unsigned char *p = (unsigned char *)q38_pool_pages(bytes, NULL, &plan);
        if (CPU_COUNT(&before) < 2) CHECK(!p);
        else {
            CHECK(p);
            for (size_t i = 0; i < bytes; ++i) CHECK(!p[i]);
            p[bytes - 1] = 37;
            CHECK(munmap(p, bytes) == 0);
        }
        CHECK(!sched_getaffinity(0, sizeof after, &after) && CPU_EQUAL(&before, &after));
    }
    puts("q38_pool: OK");
    return 0;
}
#else
int main(void) { puts("q38_pool: requires Linux"); return 0; }
#endif
