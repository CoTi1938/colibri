/* The same regular region layouts on Vulkan and Metal. */
#ifndef COLI_VK_COPY_GRID_H
#define COLI_VK_COPY_GRID_H
#include "vk_chain.h"

typedef struct { uint32_t d0, s0; int32_t dh, sh, dq, sq; uint32_t len, per, n; } VkcCp2;
/* the regions' grid, when they are one: region i = (q, h) = (i / per, i % per) */
static inline int cp2_grid(const VkcRegion *r, int n, VkcCp2 *g, int min) {
    if (n < min || n < 2 || !r[0].n) return 0;
    long long L = (long long)r[0].n, d0 = (long long)r[0].dst, s0 = (long long)r[0].src;
    long long dh = (long long)r[1].dst - d0, sh = (long long)r[1].src - s0;
    int per = 1;
    while (per < n && (long long)r[per].dst - (long long)r[per - 1].dst == dh && (long long)r[per].src - (long long)r[per - 1].src == sh) per++;
    if (n % per) return 0;
    int Q = n / per;
    long long dq = Q > 1 ? (long long)r[per].dst - d0 : 0, sq = Q > 1 ? (long long)r[per].src - s0 : 0;
    const long long I32 = 2147483647LL;
    if (llabs(dh) * (per - 1) + llabs(dq) * (Q - 1) > I32 || llabs(sh) * (per - 1) + llabs(sq) * (Q - 1) > I32) return 0;
    if ((long long)n * L > 4294967295LL) return 0;
    for (int i = 0; i < n; i++) {
        long long q = i / per, h = i % per;
        if ((long long)r[i].n != L || (long long)r[i].dst != d0 + q * dq + h * dh || (long long)r[i].src != s0 + q * sq + h * sh) return 0;
        if ((long long)r[i].dst + L > 4294967295LL || (long long)r[i].src + L > 4294967295LL) return 0;
    }
    *g = (VkcCp2){(uint32_t)d0, (uint32_t)s0, (int32_t)dh, (int32_t)sh, (int32_t)dq, (int32_t)sq, (uint32_t)L, (uint32_t)per, (uint32_t)n};
    return 1;
}
#endif
