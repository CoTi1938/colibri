/* Test the representation without loading a model or requiring CUDA. */
#include "../q38_ple_pack.h"
#include <stdio.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

static void make_row(uint8_t *raw, unsigned id) {
    for (unsigned j = 0; j < 5; j++) {
        unsigned digit = id % 26;
        raw[18*j+1] = (uint8_t)((digit >> 1) | ((digit & 1) << 7));
        raw[18*j] = (uint8_t)(id * 73 + j);
        for (unsigned i = 0; i < 16; i++) raw[18*j+2+i] = (uint8_t)(id + 47*i + 29*j);
        id /= 26;
    }
}

int main(void) {
    Q38PlePack p = {0};
    uint8_t raw[Q38_PLE_RAW], copy[Q38_PLE_RAW];
    CHECK(!q38_ple_pack_init(&p, 0));
    CHECK(!q38_ple_pack_init(&p, SIZE_MAX));
    CHECK(!q38_ple_pack_bytes(SIZE_MAX / Q38_PLE_RAW + 1));
    CHECK(q38_ple_pack_limit((size_t)1 << 30) == Q38_PLE_SPILLS);
    CHECK(q38_ple_pack_bytes(8192) < 8192 * Q38_PLE_RAW);
    CHECK(q38_ple_pack_init(&p, 8192));
    CHECK(!q38_ple_pack_init(&p, 8192));
    /* Boundaries of the direct range, low bytes, signs and all payloads. */
    for (unsigned i = 0; i < 8192; i++) {
        make_row(raw, i == 8191 ? Q38_PLE_DIRECT-1 : (i*19260817u) % Q38_PLE_DIRECT);
        CHECK(q38_ple_pack_row(&p, i, raw));
        q38_ple_unpack(&p, i, copy);
        CHECK(!memcmp(raw, copy, sizeof raw));
    }
    CHECK(!p.used);
    /* Include zero, negative zero, subnormals, infinities and all NaN payloads. */
    for (unsigned bits = 0; bits < 65536; bits++) {
        p.used = 0;
        make_row(raw, bits);
        size_t j = (bits % 5) * 18;
        raw[j] = (uint8_t)bits;
        raw[j+1] = (uint8_t)(bits >> 8);
        CHECK(q38_ple_pack_row(&p, 0, raw));
        q38_ple_unpack(&p, 0, copy);
        CHECK(!memcmp(raw, copy, sizeof raw));
    }
    p.used = 0;
    int bad = 0;
    #ifdef _OPENMP
    #pragma omp parallel for reduction(|:bad)
    #endif
    for (int i = 0; i < 8192; i++) {
        uint8_t row[Q38_PLE_RAW];
        make_row(row, (unsigned)i);
        if (i % 64 == 0) row[37] = 255;
        bad |= !q38_ple_pack_row(&p, (size_t)i, row);
    }
    CHECK(!bad && p.used == p.limit);
    for (int i = 8191; i >= 0; i--) {
        make_row(raw, (unsigned)i);
        if (i % 64 == 0) raw[37] = 255;
        q38_ple_unpack(&p, (size_t)i, copy);
        CHECK(!memcmp(raw, copy, sizeof raw));
    }
    raw[1] = 13;
    CHECK(!q38_ple_pack_row(&p, 0, raw));
    q38_ple_pack_free(&p);
    q38_ple_pack_free(&p);
    CHECK(!p.rows && !p.overflow && !p.used && !p.limit && !p.count);
    puts("Qwen3.8 lossless PLE packing OK");
    return 0;
}
