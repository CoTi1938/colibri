/* Round trip complete packets, short tails and out-of-sample symbols. */
#include "../q38_ple_pack.h"
#include <stdio.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n",__FILE__,__LINE__,#x); return 1; } } while (0)
static uint32_t mix(uint32_t *s) {
    uint32_t x=*s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *s=x;
}
int main(void) {
    Q38AnsModel *m = (Q38AnsModel *)calloc(1,sizeof *m);
    uint8_t *input = (uint8_t *)malloc(Q38A_PAGE * Q38A_ROW);
    uint8_t *block = (uint8_t *)malloc(Q38A_WORK);
    uint8_t row[Q38A_ROW];
    CHECK(m && input && block);
    CHECK(Q38A_WORK < Q38A_RAW);
    uint32_t seed=125634;
    for (int pattern=0; pattern<4; pattern++) {
        for (int i=0;i<Q38A_PAGE*Q38A_ROW;i++) {
            unsigned x=mix(&seed);
            if (pattern==0) input[i]=0;
            if (pattern==1) input[i]=(uint8_t)x;
            if (pattern==2) input[i]=(uint8_t)(x & (i%18==1 ? 7 : 127));
            if (pattern==3) input[i]=(uint8_t)((x & 127) ? 0x80 : x>>24);
        }
        q38a_train(m,input,Q38A_PAGE);
        if(pattern==2) input[Q38A_ROW*Q38A_GROUP+1]=255;
        for (int k=1; k<=Q38A_GROUP*2+2; k++) {
            int n=(k<=Q38A_GROUP*2) ? k : (k==Q38A_GROUP*2+1 ? Q38A_PAGE-3 : Q38A_PAGE);
            size_t bytes=q38a_page(m,block,input,n);
            CHECK(bytes <= (size_t)n*Q38A_ROW + 3*((n+Q38A_GROUP-1)/Q38A_GROUP));
            if (pattern==0) CHECK(block[2]&0x80);
            if (pattern==2 && n>Q38A_GROUP) {
                CHECK(!(block[2]&0x80));
                CHECK(block[5]&0x80);
            }
            if (pattern==2 && n>100) CHECK(bytes < (size_t)n*Q38A_ROW);
            for (int i=n; i>0; --i) {
                q38a_read(m,block,n,i-1,row);
                CHECK(!memcmp(input+(i-1)*Q38A_ROW,row,Q38A_ROW));
            }
        }
    }
    /* Exercise every possible first zero nibble, including both ends
     * of the packet, repeated zeroes, and a block without an endpoint. */
    const int n = 3 * Q38A_GROUP + 1;
    for (int k = 0; k < n * 5; ++k) {
        uint8_t *b = input + 18*k;
        memset(b + 2, 0x78, 16);
        b[0] = (uint8_t)k;
        b[1] = (uint8_t)(k & 15);
        const int j = k % 17;
        if (j < 16) b[2+j] = k & 1 ? 0x08 : 0x80;
        if (k % 3 == 0) b[17] = 0;
    }
    q38a_train(m, input, n);
    for (int i = 0; i < Q38A_BINS; ++i) {
        unsigned sum = 0;
        for (int j = 0; j < 256; ++j) {
            CHECK(m->codes[i].freq[j] > 0);
            sum += m->codes[i].freq[j];
        }
        CHECK(sum == Q38A_M);
    }
    CHECK(q38a_page(m,block,input,n) < (size_t)n * Q38A_ROW);
    CHECK(!(block[2] & 0x80));
    for (int i = n - 1; i >= 0; --i) {
        q38a_read(m,block,n,i,row);
        CHECK(!memcmp(row, input + i * Q38A_ROW, Q38A_ROW));
    }
    /* A high byte adjacent to the training range should not turn its
     * entire packet into raw rows. Values further away still can. */
    for (int b = 0; b < n * 5; ++b) input[b * 18 + 1] = (uint8_t)(63 + (b & 1));
    q38a_train(m, input, n);
    CHECK(m->scale.freq[62] && m->scale.freq[65]);
    CHECK(!m->scale.freq[61] && !m->scale.freq[66]);
    input[1] = 62;
    input[19] = 65;
    input[Q38A_ROW * Q38A_GROUP + 1] = 66;
    CHECK(q38a_page(m, block, input, n) <= Q38A_WORK);
    CHECK(!(block[2] & 0x80) && (block[5] & 0x80));
    for (int i = 0; i < n; ++i) {
        q38a_read(m, block, n, i, row);
        CHECK(!memcmp(row, input + i * Q38A_ROW, Q38A_ROW));
    }
    uint32_t hi[256] = {0};
    hi[0] = hi[255] = 1;
    q38a_scales(&m->scale, hi, 2);
    CHECK(m->scale.freq[0] && m->scale.freq[1] && m->scale.freq[254] && m->scale.freq[255]);
    q38a_train(m, NULL, 0);
    CHECK(!q38a_packet(m, block, input, Q38A_GROUP));
    free(input); free(block); free(m);
    puts("Qwen3.8 PLE entropy coding OK");
    return 0;
}
