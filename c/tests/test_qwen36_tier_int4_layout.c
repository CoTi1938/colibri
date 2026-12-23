/* Each row has planar blocks of 64 and a pair-ordered remainder.
 * Check both the ordinary upload and the signed promotion layout. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../compat.h"
#include "qwen36_fake_cuda.h"
#include "../qwen36_tier.c"

static int layout(int d, int h) {
    const size_t mb = (size_t)d * h / 2;
    const size_t gu = (size_t)h * ((d + 63) / 64), down = (size_t)d * ((h + 63) / 64);
    const size_t sb = sizeof(float) * (2 * gu + down);
    uint8_t *src = calloc(3, mb), *ref = calloc(3, mb), *out = malloc(3 * mb + sb);
    float *sc = malloc(sb), *scout = malloc(sb);
    if (!src || !ref || !out || !sc || !scout) exit(3);
    G.wfmt = 4; G.D = d; G.Ih = h; G.egs = 64;
    G.sc_gu = gu; G.sc_d = down;
    qt_source_planar(1);
    for (size_t i = 0; i < 2 * gu + down; ++i) sc[i] = 0.125f * (float)(i + 1);
    for (int k = 0; k < 3; ++k) {
        const int rows = k == 2 ? d : h, cols = k == 2 ? h : d;
        for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) {
            const size_t row = k * mb + (size_t)r * (cols / 2);
            const int z = (13*c + 5*r + 3*k + c/7) & 15;
            const int planar = c < (cols/64)*64;
            const int ix = planar ? (c/64)*32 + c%32 : c/2;
            const int shift = 4 * (planar ? (c/32)%2 : c%2);
            src[row+ix] |= (uint8_t)(z << shift);
            ref[row+c/2] |= (uint8_t)(z << (4 * (c%2)));
        }
    }
    stage(out, scout, 0, src, src+mb, src+2*mb, sc, sc+gu, sc+2*gu);
    int ok1 = !memcmp(out,ref,3*mb) && !memcmp(scout,sc,sb);
    QtPromo p = {0};
    p.g = src; p.u = src + mb; p.d = src + 2*mb;
    p.gs = sc; p.us = sc + gu; p.ds = sc + 2*gu;
    p.mb = mb; p.sb_gu = gu*sizeof(float); p.sb_d = down*sizeof(float);
    memset(out,0,3*mb+sb);
    qt_chain_promote_stage(out,&p);
    for (size_t j = 0; j < 3*mb; ++j) ref[j] ^= 0x88;
    int ok2 = !memcmp(out,ref,3*mb) && !memcmp(out+3*mb,sc,sb);
    printf("%d x %d   upload=%s  promotion=%s\n",d,h,ok1?"ok":"FAIL",ok2?"ok":"FAIL");
    free(src);free(ref);free(out);free(sc);free(scout);
    return !(ok1 && ok2);
}
int main(void) {
    int bad = 0;
    setenv("COLI_CUDA", "1", 1);
    qt_source_planar(1);
    /* Padded odd rows cannot use the tier's shared matrix size. */
    if (qt_init(1, 4, 33, 8, 4, 2, 64, 1) || qt_init(1, 4, 32, 9, 4, 2, 64, 1)) return 2;
    const int shape[][2] = {{32,8},{8,32},{64,64},{128,64},{64,32},{32,64},{96,72},{128,96},{2560,640}};
    for (size_t i=0; i<sizeof shape/sizeof shape[0]; ++i) bad += layout(shape[i][0],shape[i][1]);
    return bad != 0;
}
