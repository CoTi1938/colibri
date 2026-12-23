/* Host-only test for native INT4 and GGUF expert dispatch dimensions. */
#include "../qwen36_expert_grid.h"
#include <stdio.h>
#include <stdlib.h>

static void check(const uint32_t counts[8]) {
    Q36ExpertGrid grid = q36_expert_grid(counts);
    unsigned last_direct = 0, last_staged = 0, max_staged = 0;
    for (unsigned s = 0; s < 8; ++s) {
        /* Follow the actual 64-choice tiles, including empty interior slots. */
        for (unsigned start = 0; start < counts[s]; start += 64) {
            unsigned size = counts[s] - start;
            if (size > 64) size = 64;
            unsigned blocks = (size + 7) / 8;
            if (blocks <= 4) last_direct = s + 1;
            else {
                last_staged = s + 1;
                if (max_staged <= start / 64) max_staged = start / 64 + 1;
            }
        }
    }
    if (grid.direct_slots != last_direct || grid.staged_slots != last_staged || grid.staged_tiles != max_staged) {
        fprintf(stderr, "grid mismatch: %u/%u/%u vs %u/%u/%u\n", grid.direct_slots, grid.staged_slots,
                grid.staged_tiles, last_direct, last_staged, max_staged);
        exit(1);
    }
}

int main(void) {
    for (unsigned s = 0; s < 8; ++s) {
        for (unsigned n = 0; n <= 1024; ++n) {
            uint32_t cnt[8] = {0};
            cnt[s] = n;
            check(cnt);
        }
    }
    const uint32_t edge[] = {0, 1, 32, 33, 63, 64, 65, 96, 97, 128, 129};
    for (unsigned mask = 0; mask < 256; ++mask) {
        for (unsigned shift = 0; shift < 11; ++shift) {
            uint32_t cnt[8] = {0};
            for (unsigned i = 0; i < 8; ++i)
                if (mask & (1u << i)) cnt[i] = edge[(i + shift) % 11];
            check(cnt);
        }
    }
    puts("Metal expert grid passed");
    return 0;
}
