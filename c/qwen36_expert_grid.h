/* Prompt grids shared by the native and GGUF Metal experts. The z axis
 * addresses slots directly, including any holes before the last used slot. */
#ifndef QWEN36_EXPERT_GRID_H
#define QWEN36_EXPERT_GRID_H
#include <stdint.h>

typedef struct {
    uint32_t direct_slots, staged_slots, staged_tiles;
} Q36ExpertGrid;

/* A slot's complete tiles and any tail of 33..63 choices use the staged
 * kernel. Only a final tile with 1..32 choices needs the direct kernel. */
static inline Q36ExpertGrid q36_expert_grid(const uint32_t count[8]) {
    Q36ExpertGrid grid = {0, 0, 0};
    for (uint32_t slot = 0; slot < 8; ++slot) {
        uint32_t tail = count[slot] % 64;
        uint32_t staged = count[slot] / 64 + (tail > 32);
        if (tail && tail <= 32) grid.direct_slots = slot + 1;
        if (staged) grid.staged_slots = slot + 1;
        if (staged > grid.staged_tiles) grid.staged_tiles = staged;
    }
    return grid;
}
#endif
