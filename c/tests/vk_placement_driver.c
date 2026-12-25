/* Replay single-token dispatches without a device or model. The two
 * includes are taken from the tested revision by test_vk_placement.py.
 * Each bit describes a distinct rank, in router order. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

enum { WIDTH = 32 };
static int in_ram(void *context, int layer, int rank) {
    (void)layer;
    return (*(const unsigned *)context >> rank) & 1u;
}

static struct {
    int balance, can_balance, hy_n;
    unsigned long long handed;
    float share;
    int touched[WIDTH], grp[WIDTH], brows[WIDTH], bex[WIDTH], map[WIDTH];
    struct {
        void *ram_ctx;
        int (*in_ram)(void *, int, int);
    } c;
} T;
static void ats_drop(void) { abort(); } /* A nonempty batch keeps its first group. */

static unsigned assign(int n, int layer, unsigned resident, unsigned eligible) {
    int ng = 0, total = 0;
    T.c.in_ram = in_ram;
    T.c.ram_ctx = &eligible;
    T.can_balance = 0;
    T.handed = 0;
    for (int i = 0; i < n; ++i) {
        T.map[i] = -1;
        if (!(resident & (1u << i))) continue;
        T.grp[i] = T.map[i] = ng;
        T.touched[ng] = T.bex[ng] = i;
        T.brows[ng++] = 1;
        ++total;
    }
    if (!ng) return 0;
#include "select.inc"
    unsigned device = 0;
    int at = 0;
    for (int i = 0; i < n; ++i) {
        if (T.map[i] < 0) continue;
        if (T.map[i] != at || T.bex[at] != i || T.touched[at] != i || T.brows[at] != 1) abort();
        device |= 1u << i;
        ++at;
    }
    if (at != ng || total != ng || (device & ~resident) || ((resident ^ device) & ~eligible)) abort();
    return device;
}

static void feedback(double tc, double tw, double dms) {
#include "feedback.inc"
}

int main(void) {
    int layer, n, balance, count = 0;
    unsigned resident, eligible;
    double tc, tw, dms;
    T.share = 1.f;
    for (;;) {
        int got = scanf("%d %d %d %u %u %lf %lf %lf", &layer, &n, &balance, &resident, &eligible, &tc, &tw, &dms);
        if (got == EOF) break;
        if (got != 8 || layer < 0 || n < 1 || n > WIDTH || (balance != 0 && balance != 1)
            || (eligible & ~resident) || (n < WIDTH && resident >> n)
            || !isfinite(tc) || !isfinite(tw) || !isfinite(dms) || tc < 0 || tw < 0 || dms < 0) return 2;
        T.balance = balance;
        float before = T.share;
        unsigned gpu = assign(n, layer, resident, eligible);
        feedback(tc, tw, dms);
        printf("%.9g %u %llu %.9g\n", before, gpu, T.handed, T.share);
        ++count;
    }
    return count == 0 ? 2 : 0;
}
