/* Qwen3.8 CUDA prefill, CPU fallback for selected IQ4_NL, Q2_0 and Q5_0 down
 * products on SM80. The host reads only registered, CPU-addressable weights.
 * The callback never calls the CUDA runtime. */
#ifndef COLI_Q38_MMA_H
#define COLI_Q38_MMA_H
#include "cuda_chain.h"

#if defined(__x86_64__) && defined(__linux__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 10 && defined(_OPENMP)
#include <immintrin.h>
#include <omp.h>
#define Q38_MMA_CPU 1
#define Q38_AVX __attribute__((target("avx2,avx512f,avx512bw,avx512dq,f16c")))
typedef struct { float value; int exponent; } Q38Term;
_Static_assert(sizeof(Q38Term) == 8 && offsetof(Q38Term, exponent) == 4, "packed MMA operands");

static inline Q38_AVX __attribute__((always_inline)) __m512i
q38_accumulate8(__m512i acc, __m512i top, const __m512 *v) {
    top = _mm512_and_si512(top, _mm512_set1_epi32(255 << 23));
    const __m512i bias = _mm512_sub_epi32(top, _mm512_set1_epi32(151u << 23));
    const __m512 align = _mm512_castsi512_ps(_mm512_sub_epi32(_mm512_set1_epi32(127 << 23), bias));
    __m512i sum = _mm512_cvttps_epi32(_mm512_mul_ps(_mm512_castsi512_ps(acc), align));
    #pragma GCC unroll 8
    for (int j = 0; j < 8; ++j)
        sum = _mm512_add_epi32(sum, _mm512_cvttps_epi32(_mm512_mul_ps(v[j], align)));
    __m512i bits = _mm512_castps_si512(_mm512_cvt_roundepi32_ps(sum, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
    return _mm512_maskz_add_epi32(_mm512_test_epi32_mask(bits, bits), bits, bias);
}

/* SM80 adds eight exact half products and the previous accumulator in
 * fixed point. The alignment exponent comes from the two input exponents
 * before product normalization. Subnormals retain the minimum half
 * exponent. Multiplication by a power of two and conversion toward zero
 * drop the bits beyond the 24th fractional bit of the aligned mantissa.
 * The final conversion to binary32 also rounds toward zero. */
static inline Q38_AVX __attribute__((always_inline)) void
q38_mma8_table(__m512i *acc, __m512 scale, __m512i codes, __m512i upper, int shift, const Q38Term *x, const int *floor8, int iq4, int nr, __m512 lut) {
    /* A nonzero product of finite halves has exponent >= -48. The
     * lower bound keeps the alignment factor finite on an all-zero row. */
    /* Compare magnitudes with the exponents still in bits 23..30.
     * Each activation's exponent has the same shift. Only the maximum
     * needs its mantissa removed. */
    const __m512i absbits = _mm512_set1_epi32(0x7fffffff);
    /* Distribute max(e_w, MIN_HALF) + e_x over the eight products.
     * Every IQ4 level is nonzero if the scale is nonzero. Its group
     * lower bound is shared by all columns. Q2 has actual zero levels. */
    /* Up to four visits share the weight decoding. The exponents,
     * rounded products and accumulators stay separate for each row. */
    __m512i top[4];
    __m512 v[4][8];
    #pragma GCC unroll 4
    for (int t = 0; t < nr; ++t) {
        const int base = iq4 && floor8 ? floor8[t*(shift < 0 ? 320 : 80)] : (64<<23);
        top[t] = _mm512_max_epi32(_mm512_and_si512(acc[t], absbits), _mm512_set1_epi32(base));
    }
    #pragma GCC unroll 8
    for (int j = 0; j < 8; ++j) {
        const __m512i ix = shift < 0 ? _mm512_srli_epi32(codes,4*j) :
                           iq4 ? _mm512_srlv_epi32(j < 4 ? codes : upper, _mm512_set1_epi32(shift + 8*(j%4))) :
                                 _mm512_srli_epi32(codes,2*j);
        __m512 w = _mm512_mul_ps(_mm512_permutexvar_ps(ix, lut), scale);
        /* IQ4_NL rounds the scaled code to half before the dot. Q2_0's
         * multipliers are -1, 0, 1 or 2 and preserve the significand. */
        if (iq4) w = _mm512_cvtph_ps(_mm512_cvtps_ph(w, _MM_FROUND_TO_NEAREST_INT));
        __m512i mag = _mm512_and_si512(_mm512_castps_si512(w), absbits);
        const __m512i limit = _mm512_set1_epi32(113 << 23);
        const __m512i e = iq4 ? (floor8 ? mag : _mm512_max_epi32(limit, mag)) :
            _mm512_maskz_max_epi32(_mm512_test_epi32_mask(mag, mag), limit, mag);
        #pragma GCC unroll 4
        for (int t = 0; t < nr; ++t) {
            top[t] = _mm512_max_epi32(top[t], _mm512_add_epi32(e, _mm512_set1_epi32(x[j + (shift < 0 ? 2560 : 640)*t].exponent)));
            v[t][j] = _mm512_mul_ps(w, _mm512_set1_ps(x[j + (shift < 0 ? 2560 : 640)*t].value));
        }
    }
    #pragma GCC unroll 4
    for (int t = 0; t < nr; ++t) {
        acc[t] = q38_accumulate8(acc[t], top[t], v[t]);
    }
}

static inline Q38_AVX __attribute__((always_inline)) void
q38_mma_input(Q38Term *q, const void *src, int n, int iq4) {
    /* Prepare sixteen halves per load. Interleaving the two nibbles
     * only permutes products within one exact fixed-point accumulation.
     * Each eight-element permutation stays inside its own 128-bit lane. */
    const __m128i order = _mm_setr_epi8(0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15);
    const __m512i interleave = _mm512_setr_epi32(0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23);
    for (int i = 0; i < n; i += 16) {
        __m256i bits = _mm256_loadu_si256((const __m256i *)((const char *)src + i * 2));
        if (iq4) bits = _mm256_shuffle_epi8(bits, _mm256_broadcastsi128_si256(order));
        const __m512i v = _mm512_castps_si512(_mm512_cvtph_ps(bits));
        const __m512i mag = _mm512_and_si512(_mm512_cvtepu16_epi32(bits), _mm512_set1_epi32(32767));
        const __m512i field = _mm512_max_epi32(_mm512_srli_epi32(mag, 10), _mm512_set1_epi32(1));
        const __m512i exponent = _mm512_mask_sub_epi32(_mm512_set1_epi32(-100), _mm512_test_epi32_mask(mag, mag),
                                                        field, _mm512_set1_epi32(15));
        const __m512i e = _mm512_slli_epi32(exponent, 23);
        Q38Term *p = q + i;
        _mm512_store_si512(p, _mm512_permutex2var_epi32(v, interleave, e));
        _mm512_store_si512(p + 8, _mm512_permutex2var_epi32(v, _mm512_add_epi32(interleave, _mm512_set1_epi32(8)), e));
    }
}

/* IQ2_S and IQ2_XXS use only three nonzero magnitudes. Convert these
 * once at the original scale, then insert the sign while selecting
 * the three pre-rounded magnitudes for each of the 16 columns. */
typedef struct { __m512i m8,m25,m43,sign; } Q38Levels;
static inline Q38_AVX __attribute__((always_inline)) Q38Levels q38_levels(__m512 d) {
    const __m512i raw = _mm512_castps_si512(d);
    const __m512 pos = _mm512_castsi512_ps(_mm512_and_si512(raw, _mm512_set1_epi32(0x7fffffff)));
    Q38Levels a;
    a.sign = _mm512_and_si512(_mm512_srai_epi32(raw, 31), _mm512_set1_epi32((int)0x88888888u));
#define Q38_GRID_VALUE(V) _mm512_castps_si512(_mm512_cvtph_ps(_mm512_cvtps_ph(_mm512_mul_ps(pos, _mm512_set1_ps(V)), _MM_FROUND_TO_NEAREST_INT)))
    a.m8 = Q38_GRID_VALUE(8.f);
    a.m25 = Q38_GRID_VALUE(25.f);
    a.m43 = Q38_GRID_VALUE(43.f);
#undef Q38_GRID_VALUE
    return a;
}
static inline Q38_AVX __attribute__((always_inline)) __m512i
q38_pair8(__m512i acc, Q38Levels a, __m512i codes, const Q38Term *x, int floor) {
    const __m512i sign = _mm512_set1_epi32((int)0x80000000u);
    const __m512i sel = _mm512_xor_si512(codes,a.sign);
    __m512i high;
    __m512 v[8];
    #pragma GCC unroll 8
    for (int j = 0;j < 8; ++j) {
        const __mmask16 k1 = _mm512_test_epi32_mask(sel,_mm512_set1_epi32(1u << (4*j)));
        const __mmask16 k2 = _mm512_test_epi32_mask(sel,_mm512_set1_epi32(2u << (4*j)));
        const __m512i y = _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(a.m8,k1,a.m25),k2,a.m43);
        const __m512i w = _mm512_ternarylogic_epi32(y,_mm512_slli_epi32(sel,28-4*j),sign,0x78);
        const __m512i exp = _mm512_add_epi32(y,_mm512_set1_epi32(x[j].exponent));
        high = j == 0 ? exp : _mm512_max_epi32(high,exp);
        v[j] = _mm512_mul_ps(_mm512_castsi512_ps(w),_mm512_set1_ps(x[j].value));
    }
    high = _mm512_max_epi32(high,_mm512_set1_epi32(floor));
    const __m512i top = _mm512_and_si512(_mm512_max_epi32(high,_mm512_and_si512(acc,_mm512_set1_epi32(0x7fffffff))),
                                         _mm512_set1_epi32(255<<23));
    const __m512i bias = _mm512_sub_epi32(top,_mm512_set1_epi32(151u<<23));
    const __m512 align = _mm512_castsi512_ps(_mm512_sub_epi32(_mm512_set1_epi32(127<<23),bias));
    __m512i sum = _mm512_cvttps_epi32(_mm512_mul_ps(_mm512_castsi512_ps(acc),align));
    #pragma GCC unroll 8
    for (int j = 0; j < 8; ++j)
        sum = _mm512_add_epi32(sum,_mm512_cvttps_epi32(_mm512_mul_ps(v[j],align)));
    __m512i bits = _mm512_castps_si512(_mm512_cvt_roundepi32_ps(sum,_MM_FROUND_TO_ZERO|_MM_FROUND_NO_EXC));
    return _mm512_maskz_add_epi32(_mm512_test_epi32_mask(bits,bits),bits,bias);
}
/* A single visit per expert. The sorted GPU path gives the host the
 * half input used by HCM and consumes both raw dot products. The device
 * still applies SiLU, multiplication and rounding to half. */
#include "ggml_grids.h"

typedef struct {
    int index[1024];
} Q38Book;

/* Each nibble selects one of eight magnitudes and a sign. Keep all
 * eight products within the original SM80 accumulator group. */
static void q38_book_init(Q38Book *b, int fmt) {
    const uint8_t *grid = fmt == 122 ? GGML_IQ2S_GRID : fmt == 116 ? GGML_IQ2XXS_GRID : GGML_IQ3XXS_GRID;
    const int width = fmt == 118 ? 4 : 8, count = fmt == 122 ? 1024 : 256;
    for (int j = 0; j < count; ++j) {
        uint32_t v = 0;
        for (int i = 0; i < width; ++i) {
            uint32_t x = grid[width * j + i];
            v |= (x >> (fmt == 118 ? 3 : 4)) << (4 * i);
        }
        b->index[j] = v;
    }

}

static inline Q38_AVX __attribute__((always_inline)) void
q38_gate_cols(uint32_t (*y)[2560], int pidx, int nr, const unsigned char *w, const Q38Term *x, const int *floor8, const Q38Book *book,
              int first, int end, int fmt) {
    const __m512 lut = fmt == 118 ?
        _mm512_set_ps(-62,-52,-44,-36,-28,-20,-12,-4,62,52,44,36,28,20,12,4) :
        _mm512_set_ps(0,0,0,0,0,-43,-25,-8,0,0,0,0,0,43,25,8);
    const int block = fmt == 122 ? 82 : fmt == 116 ? 66 : 98;
    const __m512i lanes = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const __m512i stride = _mm512_mullo_epi32(lanes,_mm512_set1_epi32(block*10));
    const __m512i byte = _mm512_set1_epi32(255);
    /* Each nibble contributes its four signs and, for the seven-bit tables,
     * its contribution to the parity of the eighth sign. XOR merges them. */
    const __m512i lo_sign = fmt == 122 ? _mm512_setr_epi32(0x00000000, 0x00000008, 0x00000080, 0x00000088, 0x00000800, 0x00000808, 0x00000880, 0x00000888, 0x00008000, 0x00008008, 0x00008080, 0x00008088, 0x00008800, 0x00008808, 0x00008880, 0x00008888) :
        _mm512_setr_epi32(0x00000000, 0x80000008, 0x80000080, 0x00000088, 0x80000800, 0x00000808, 0x00000880, 0x80000888, 0x80008000, 0x00008008, 0x00008080, 0x80008088, 0x00008800, 0x80008808, 0x80008880, 0x00008888);
    const __m512i hi_sign = fmt == 122 ? _mm512_setr_epi32(0x00000000, 0x00080000, 0x00800000, 0x00880000, 0x08000000, 0x08080000, 0x08800000, 0x08880000, 0x80000000, 0x80080000, 0x80800000, 0x80880000, 0x88000000, 0x88080000, 0x88800000, 0x88880000) :
        _mm512_setr_epi32(0x00000000, 0x80080000, 0x80800000, 0x00880000, 0x88000000, 0x08080000, 0x08800000, 0x88880000, 0x00000000, 0x80080000, 0x80800000, 0x00880000, 0x88000000, 0x08080000, 0x08800000, 0x88880000);
    const __m512 f = _mm512_set1_ps(fmt == 118 ? .5f : .25f);
    for (int col = first; col < end; col += 16) {
        __m512i acc[2] = {0};
        for (int ib = 0; ib < 10; ++ib) {
            const unsigned char *base = w + ((size_t)col * 10 + ib) * block;
            const __m512i h = _mm512_i32gather_epi32(stride, base, 1);
            const __m512 d = _mm512_mul_ps(f,_mm512_cvtph_ps(_mm512_cvtepi32_epi16(h)));
            for (int sub = 0; sub < 8; ++sub) {
                const unsigned char *p = base + 2;
                __m512i q,hi,sg,sc;
                if (fmt == 122) {
                    q  = _mm512_i32gather_epi32(stride, p + 4*sub, 1);
                    sg = _mm512_i32gather_epi32(stride, p + 32 + 4*sub, 1);
                    hi = _mm512_i32gather_epi32(stride, p + 64 + sub, 1);
                    const int off = sub < 5 ? sub : 4;
                    sc = _mm512_srlv_epi32(_mm512_i32gather_epi32(stride, p + 72 + off, 1),
                                            _mm512_set1_epi32(8*(sub-off)));
                } else {
                    q = _mm512_i32gather_epi32(stride, p + sub*8, 1);
                    hi = fmt == 118 ? _mm512_i32gather_epi32(stride, p + sub*8 + 4, 1) : _mm512_setzero_si512();
                    sg = _mm512_i32gather_epi32(stride, p + (fmt == 118 ? 64 + sub*4 : sub*8 + 4), 1);
                    sc = _mm512_srli_epi32(sg, 28);
                }
                /* First round the sub-block's scale to half. The product
                 * of that scale and each grid value is rounded once more. */
                __m512 scale = _mm512_setzero_ps();
                Q38Levels levels = {0};
                for (int j = 0; j < 4; ++j) {
                    if (j == 0 || (fmt == 122 && j == 2)) {
                        const __m512 r = _mm512_cvtepi32_ps(_mm512_and_si512(sc,_mm512_set1_epi32(15)));
                        const __m512 v = _mm512_mul_ps(d,_mm512_add_ps(r,_mm512_set1_ps(.5f)));
                        scale = _mm512_cvtph_ps(_mm512_cvtps_ph(v,_MM_FROUND_TO_NEAREST_INT));
                        if (fmt != 118) levels = q38_levels(scale);
                        if (fmt == 122) sc = _mm512_srli_epi32(sc,4);
                    }
                    __m512i ix = _mm512_and_si512(q,byte);
                    if (fmt == 122) {
                        ix = _mm512_or_si512(ix,_mm512_slli_epi32(_mm512_and_si512(hi,_mm512_set1_epi32(3)),8));
                        hi = _mm512_srli_epi32(hi,2);
                    }
                    __m512i code = _mm512_i32gather_epi32(ix,book->index,4);
                    q = _mm512_srli_epi32(q,8);
                    if (fmt == 118) {
                        const __m512i y1 = _mm512_i32gather_epi32(_mm512_and_si512(q,byte),book->index,4);
                        code = _mm512_or_si512(code,_mm512_slli_epi32(y1,16));
                        q = j == 1 ? hi : _mm512_srli_epi32(q,8);
                    }
                    const __m512i neg = _mm512_xor_si512(
                        _mm512_permutexvar_epi32(sg,lo_sign),
                        _mm512_permutexvar_epi32(_mm512_srli_epi32(sg,4),hi_sign));
                    sg = _mm512_srli_epi32(sg,fmt == 122 ? 8 : 7);
                    __m512i v[2];
                    const int row = ib*32 + sub*4 + j;
                    #pragma GCC unroll 2
                    for (int t=0; t<nr; ++t) v[t]=acc[t];
                    if (fmt != 118) {
                        #pragma GCC unroll 2
                        for (int t=0; t<nr; ++t)
                            v[t] = q38_pair8(v[t], levels, _mm512_or_si512(code,neg),
                                             x + 8*row + 2560*t, floor8[row + 320*t]);
                    } else {
                        q38_mma8_table(v, scale, _mm512_or_si512(code,neg), code, -1,
                                       x + 8*row, floor8 + row, 1, nr, lut);
                    }
                    const __mmask16 nz = _mm512_test_epi32_mask(_mm512_castps_si512(scale),
                                                                 _mm512_set1_epi32(0x7fffffff));
                    #pragma GCC unroll 2
                    for (int t=0; t<nr; ++t) acc[t]=_mm512_mask_mov_epi32(acc[t],nz,v[t]);
                }
            }
        }
        #pragma GCC unroll 2
        for (int t=0; t<nr; ++t) _mm512_storeu_si512(y[t] + 1280 + pidx * 640 + col, acc[t]);
    }
}

/* The first half of each output row holds 2,560 half inputs. The
 * remaining words receive 640 gate logits and 640 up logits. */
static inline Q38_AVX __attribute__((always_inline)) void q38_gate_slice(CcDownRows *job, const Q38Book *book, int row, int nr, int first, int end) {
    Q38Term x[2560*2] __attribute__((aligned(64)));
    for (int t=0;t<nr;++t) q38_mma_input(x + 2560*t, job->output[row+t], 2560, 0);
    /* No IQ2 or IQ3 level is zero once the sub-block scale is nonzero.
     * Factor out max_j(MIN_HALF + exp(x_j)) across both projections.
     * The scale-zero mask still preserves the previous accumulator. */
    int floor8[320*2] __attribute__((aligned(64)));
    for (int i = 0; i < 320*nr; ++i) {
        int f = 64 << 23;
        for (int j = 0; j < 8; ++j) {
            const int v = (113 << 23) + x[8*i+j].exponent;
            if (v > f) f = v;
        }
        floor8[i] = f;
    }
    for (int p = 0; p < 2; ++p) {
        uint32_t (*dst)[2560] = job->output + row;
        const unsigned char *w = job->weights[2*row+p];
        if (job->fmt == 122) q38_gate_cols(dst,p,nr,w,x,floor8,book,first,end,122);
        else if (job->fmt == 116) q38_gate_cols(dst,p,nr,w,x,floor8,book,first,end,116);
        else q38_gate_cols(dst,p,nr,w,x,floor8,book,first,end,118);
    }
}
static Q38_AVX __attribute__((noinline)) void q38_gate_one(CcDownRows *job, const Q38Book *book,
                                                        int row, int first, int end) {
    q38_gate_slice(job, book, row, 1, first, end);
}
static Q38_AVX __attribute__((noinline)) void q38_gate_two(CcDownRows *job, const Q38Book *book,
                                                        int row, int first, int end) {
    q38_gate_slice(job, book, row, 2, first, end);
}
static void q38_gate_run(CcDownRows *job) {
    Q38Book book;
    q38_book_init(&book, job->fmt);
    int base[CC_DOWN_ROWS/2 + 1], groups=0;
    for (int i=0; i<(int)job->rows;) {
        base[groups++] = i;
        i += (i+1 < (int)job->rows && job->weights[2*i] == job->weights[2*i+2] &&
              job->weights[2*i+1] == job->weights[2*i+3]) ? 2 : 1;
    }
    base[groups]=(int)job->rows;
    const int slices = groups >= 64 ? 1 : groups >= 32 ? 2 : groups >= 16 ? 4 : 8;
    const int width = 640/slices;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(job->threads)
    for (int j = 0; j < groups*slices; ++j) {
        const int start = (j%slices)*width, group=j/slices, row=base[group];
        if (base[group+1]-row==2) q38_gate_two(job, &book, row, start, start+width);
        else q38_gate_one(job, &book, row, start, start+width);
    }
}

/* Fold the two binary shifts of Q2_0 into the activation. The quant
 * level is -1, 0, 1 or 2. A table for each pair of input positions
 * stores the two maximum exponents in lexicographic order. A doubling
 * raises a normal weight's exponent exactly one, but *never* raises a
 * subnormal weight's clamped exponent. On a tie of the high words the
 * larger original exponent wins. */
typedef struct {
    __m512i e[4];
    __m512 v[8];
} Q38Pair8;

static inline Q38_AVX __attribute__((always_inline)) void
q38_pairs(Q38Pair8 *p, const Q38Term *x) {
    const int sh=1<<23;
    const __m512i a2 = _mm512_setr_epi32(0,0,0,sh, 0,0,0,sh, 0,0,0,sh, 0,0,0,sh);
    const __m512i b2 = _mm512_setr_epi32(0,0,0,0, 0,0,0,0, 0,0,0,0, sh,sh,sh,sh);
    for(int j=0;j<4;j++) {
        const int ax = x[2*j  ].exponent + (100<<23), bx = x[2*j+1].exponent + (100<<23);
        const __m512i a = _mm512_maskz_add_epi32(0xdddd, _mm512_set1_epi32(ax|(ax>>23)),a2);
        const __m512i b = _mm512_maskz_add_epi32(0xff0f, _mm512_set1_epi32(bx|(bx>>23)),b2);
        p->e[j] = _mm512_max_epi32(a,b);
        const float u=x[2*j].value, v=x[2*j+1].value;
        p->v[2*j] = _mm512_set_ps(2*u,u,0,-u, 2*u,u,0,-u, 2*u,u,0,-u, 2*u,u,0,-u);
        p->v[2*j+1] = _mm512_set_ps(2*v,2*v,2*v,2*v, v,v,v,v, 0,0,0,0, -v,-v,-v,-v);
    }
}

static inline Q38_AVX __attribute__((always_inline)) void
q38_pair_dot(__m512i *acc, __m512 d, __m512i h, __m512i codes, const Q38Pair8 *p, int nr) {
    const __m512i absbits=_mm512_set1_epi32(0x7fffffff);
    const __m512i field=_mm512_and_si512(_mm512_srli_epi32(h,10),_mm512_set1_epi32(31));
    const __mmask16 sub=(__mmask16)~_mm512_test_epi32_mask(field,field);
    const __mmask16 alive=_mm512_test_epi32_mask(h,_mm512_set1_epi32(32767));
    const __m512i pre=_mm512_add_epi32(_mm512_max_epi32(field,_mm512_set1_epi32(1)),_mm512_set1_epi32(12));
    const __m512i de=_mm512_slli_epi32(_mm512_mask_mov_epi32(_mm512_set1_epi32(-100),alive,pre),23);
    #pragma GCC unroll 4
    for(int t=0;t<nr;++t){
        const Q38Pair8 *q=p+t*8;
        __m512i ix[4], hit[4];
        #pragma GCC unroll 4
        for(int j=0;j<4;++j) {
            ix[j]=_mm512_srli_epi32(codes,4*j);
            hit[j]=_mm512_permutexvar_epi32(ix[j],q->e[j]);
        }
        const __m512i hi=_mm512_max_epi32(_mm512_max_epi32(hit[0],hit[1]),_mm512_max_epi32(hit[2],hit[3]));
        const __m512i ex=_mm512_add_epi32(de,_mm512_mask_mov_epi32(hi,sub,_mm512_slli_epi32(hi,23)));
        const __m512i at=_mm512_max_epi32(_mm512_and_si512(acc[t],absbits),_mm512_set1_epi32(64<<23));
        const __m512i top=_mm512_and_si512(_mm512_max_epi32(at,ex),_mm512_set1_epi32(255<<23));
        const __m512i bias=_mm512_sub_epi32(top,_mm512_set1_epi32(151u<<23));
        const __m512 align=_mm512_castsi512_ps(_mm512_sub_epi32(_mm512_set1_epi32(127<<23),bias));
        const __m512 factor=_mm512_mul_ps(d,align);
        __m512i sum=_mm512_cvttps_epi32(_mm512_mul_ps(_mm512_castsi512_ps(acc[t]),align));
        __m512i pair[4];
        #pragma GCC unroll 4
        for(int j=0;j<4;++j) {
            const __m512 x=_mm512_permutexvar_ps(ix[j],q->v[j*2]);
            const __m512 y=_mm512_permutexvar_ps(ix[j],q->v[j*2+1]);
            pair[j]=_mm512_add_epi32(_mm512_cvttps_epi32(_mm512_mul_ps(x,factor)),
                                      _mm512_cvttps_epi32(_mm512_mul_ps(y,factor)));
        }
        sum=_mm512_add_epi32(sum,_mm512_add_epi32(_mm512_add_epi32(pair[0],pair[1]),_mm512_add_epi32(pair[2],pair[3])));
        const __m512i bits=_mm512_castps_si512(_mm512_cvt_roundepi32_ps(sum,_MM_FROUND_TO_ZERO|_MM_FROUND_NO_EXC));
        acc[t]=_mm512_maskz_add_epi32(_mm512_test_epi32_mask(bits,bits),bits,bias);
    }
}



static inline Q38_AVX __attribute__((always_inline)) void
q38_mma_cols(uint32_t (*y)[2560], const unsigned char *w, uint16_t (*x)[640], int first, int end, int iq4, int nr) {
    Q38Term q[640 * 4] __attribute__((aligned(64)));
    const __m512 lut = iq4 ? _mm512_set_ps(113, 89, 69, 53, 38, 25, 13, 1, -10, -22, -35, -49, -65, -83, -104, -127)
                           : _mm512_set_ps(2, 1, 0, -1, 2, 1, 0, -1, 2, 1, 0, -1, 2, 1, 0, -1);
    for (int t = 0; t < nr; ++t) q38_mma_input(q + t * 640, x[t], 640, 0);
    int floor8[80*4];
    if (iq4) for (int i = 0; i < nr*80; i++) {
        int f = 64 << 23;
        for (int j = 0; j < 8; j++) {
            const int v = (113 << 23) + q[8*i+j].exponent;
            if (v>f)f=v;
        }
        floor8[i]=f;
    }
    const int block = iq4 ? 32 : 64, stride = 640 / block * 18;
    const __m512i rows = _mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m512i ix = _mm512_mullo_epi32(rows, _mm512_set1_epi32(stride));
    for (int n = first; n < end; n += 16) {
        __m512i acc[4] = {0};
        for (int k = 0; k < 640; k += block) {
            const unsigned char *p = w + n * stride + (k / block) * 18;
            const __m512i h = _mm512_i32gather_epi32(ix, p, 1);
            const __m512 d = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(h));
            __m512i packed[4];
            #pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) packed[j] = _mm512_i32gather_epi32(ix, p + 2 + j * 4, 1);
            __m512i u[4];
            #pragma GCC unroll 4
            for (int t = 0; t < nr; ++t) u[t] = acc[t];
            /* Work directly on the two four-byte halves of each group.
             * The low nibbles of a 16-byte block precede its high nibbles.
             * Preserve the group and vector lane of every dot product. */
            #pragma GCC unroll 4
            for (int r=0; r < block/8; ++r) {
                const __m512i code = iq4 ? packed[2*(r%2)] : _mm512_srlv_epi32(packed[r/2],_mm512_set1_epi32(16*(r%2)));
                const __m512i upper = iq4 ? packed[2*(r%2)+1] : code;
                q38_mma8_table(u,d,code,upper,4*(r/2),q+k+8*r,floor8+k/8+r,iq4,nr,lut);
            }
            /* A zero IQ4 scale cancels the complete 32-element block. */
            #pragma GCC unroll 4
            for (int t=0;t<nr;++t)
                acc[t] = iq4 ? _mm512_mask_mov_epi32(acc[t],_mm512_test_epi32_mask(h,_mm512_set1_epi32(32767)),u[t]) : u[t];
        }
        for (int t = 0; t < nr; ++t) _mm512_storeu_si512(y[t] + n, acc[t]);
    }
}

/* Only one 64-value column band of the Q2 table is live at a time.
 * Slices are disjoint, so partials can use the result slot directly. */
static inline Q38_AVX __attribute__((always_inline)) void
q38_pair_cols(uint32_t (*y)[2560], const unsigned char *w, uint16_t (*x)[640], int first, int end, int nr) {
    const __m512i rows = _mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const int stride = 180;
    const __m512i ix = _mm512_mullo_epi32(rows, _mm512_set1_epi32(stride));
    Q38Pair8 pairs[8*4] __attribute__((aligned(64)));
    for (int k = 0; k < 640; k += 64) {
        for (int t = 0; t < nr; ++t) {
            Q38Term q[64] __attribute__((aligned(64)));
            q38_mma_input(q, x[t]+k, 64, 0);
            for (int j = 0; j < 8; ++j) q38_pairs(pairs+t*8+j,q+8*j);
        }
        for (int n = first; n < end; n += 16) {
            __m512i acc[4] = {0};
            if (k) for (int t=0;t<nr;++t) acc[t]=_mm512_loadu_si512(y[t]+n);
            const unsigned char *p = w + n * stride + (k / 64) * 18;
            const __m512i h = _mm512_i32gather_epi32(ix, p, 1);
            const __m512 d = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(h));
            __m512i packed[4];
            #pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) packed[j] = _mm512_i32gather_epi32(ix, p + 2 + j * 4, 1);
            for (int r = 0; r < 8; ++r) {
                const __m512i code = _mm512_srlv_epi32(packed[r/2],_mm512_set1_epi32(16*(r%2)));
                q38_pair_dot(acc,d,h,code,pairs+r,nr);
            }
            for (int t = 0; t < nr; ++t) _mm512_storeu_si512(y[t] + n, acc[t]);
        }
    }
}

/* GGUF Q5_0. A block holds a half scale, 32 high bits and 16 bytes
 * of paired nibbles. Code 16 is zero. Its exponent must never advance
 * the alignment, even when the corresponding activation is large. */
#ifndef COLI_Q38_Q5_H
#define COLI_Q38_Q5_H
static inline Q38_AVX __attribute__((always_inline)) void
q38_q5_cols(uint32_t (*y)[2560], const unsigned char *w, uint16_t (*x)[640], int first, int end, int nr) {
    Q38Term q[640 * 4] __attribute__((aligned(64)));
    for (int t = 0; t < nr; ++t) q38_mma_input(q + t * 640, x[t], 640, 0);
    const int stride = (640 / 32) * 22;
    const __m512 lut = _mm512_set_ps(-1,-2,-3,-4,-5,-6,-7,-8,-9,-10,-11,-12,-13,-14,-15,-16);
    const __m512 pos = _mm512_set_ps(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m512i rows = _mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m512i ix = _mm512_mullo_epi32(rows, _mm512_set1_epi32(stride));
    const __m512i absbits = _mm512_set1_epi32(0x7fffffff);
    const __m512i limit = _mm512_set1_epi32(113 << 23);
    for (int n = first; n < end; n += 16) {
        __m512i acc[4] = {0};
        for (int k = 0; k < 640; k += 32) {
            const unsigned char *p = w + n * stride + (k / 32) * 22;
            const __m512i h = _mm512_i32gather_epi32(ix, p, 1);
            const __m512 scale = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(h));
            const __m512i high = _mm512_i32gather_epi32(ix, p + 2, 1);
            __m512i packed[4];
            #pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) packed[j] = _mm512_i32gather_epi32(ix, p + 6 + j * 4, 1);
            #pragma GCC unroll 4
            for (int r = 0; r < 4; ++r) {
                __m512i top[4];
                __m512 v[4][8];
                #pragma GCC unroll 4
                for (int t = 0; t < nr; ++t)
                    top[t] = _mm512_max_epi32(_mm512_and_si512(acc[t], absbits), _mm512_set1_epi32(64 << 23));
                #pragma GCC unroll 8
                for (int j = 0; j < 8; ++j) {
                    const int col = 8 * r + j;
                    const __m512i lo = _mm512_srlv_epi32(packed[(col % 16) / 4], _mm512_set1_epi32(8 * (col % 4) + 4 * (r / 2)));
                    const __m512i hi = col < 4 ? _mm512_sllv_epi32(high, _mm512_set1_epi32(4-col)) :
                                                      _mm512_srlv_epi32(high, _mm512_set1_epi32(col-4));
                    const __m512i code = _mm512_ternarylogic_epi32(_mm512_set1_epi32(16), hi, lo, 0xca);
                    const __m512 val = _mm512_permutex2var_ps(lut, code, pos);
                    const __m512 wt = _mm512_cvtph_ps(_mm512_cvtps_ph(_mm512_mul_ps(val, scale), _MM_FROUND_TO_NEAREST_INT));
                    const __m512i mag = _mm512_and_si512(_mm512_castps_si512(wt), absbits);
                    const __m512i e = _mm512_maskz_max_epi32(_mm512_test_epi32_mask(mag, mag), limit, mag);
                    #pragma GCC unroll 4
                    for (int t = 0; t < nr; ++t) {
                        const Q38Term term = q[t * 640 + k + col];
                        top[t] = _mm512_max_epi32(top[t], _mm512_add_epi32(e, _mm512_set1_epi32(term.exponent)));
                        v[t][j] = _mm512_mul_ps(wt, _mm512_set1_ps(term.value));
                    }
                }
                #pragma GCC unroll 4
                for (int t = 0; t < nr; ++t) acc[t] = q38_accumulate8(acc[t], top[t], v[t]);
            }
        }
        for (int t = 0; t < nr; ++t) _mm512_storeu_si512(y[t] + n, acc[t]);
    }
}
#endif

/* Keep the trip count and quantization constant in each dot product. */
#define Q38_MMA_TASK(N) \
static Q38_AVX __attribute__((noinline)) void q38_mma_task##N(CcDownRows *job, int j, int start, int end) { \
    if (job->fmt == 120) q38_mma_cols(job->output + j, job->weights[j], job->input + j, start, end, 1, N); \
    else if (job->fmt == 106) q38_q5_cols(job->output + j, job->weights[j], job->input + j, start, end, N); \
    else q38_pair_cols(job->output + j, job->weights[j], job->input + j, start, end, N); \
}
Q38_MMA_TASK(1)
Q38_MMA_TASK(2)
Q38_MMA_TASK(3)
Q38_MMA_TASK(4)
#undef Q38_MMA_TASK

static void q38_mma_run(void *ptr) {
    CcDownRows *job = (CcDownRows *)ptr;
    if (!job->rows) return;
    if (job->fmt == 116 || job->fmt == 118 || job->fmt == 122) {
        q38_gate_run(job);
        return;
    }
    /* q38_choose_k emits all rows of an expert consecutively. Split a
     * run longer than four into groups as evenly as possible. Dynamic
     * assignment balances layers mixing several different group sizes. */
    int base[CC_DOWN_ROWS + 1], groups = 0;
    for (int j = 0; j < (int)job->rows;) {
        int end = j + 1;
        while (end < (int)job->rows && job->weights[j] == job->weights[end]) end++;
        while (j < end) {
            const int parts = (end - j + 3) / 4;
            base[groups++] = j;
            j += (end - j + parts - 1) / parts;
        }
    }
    base[groups] = (int)job->rows;
    const int slices = groups < 40 ? 8 : groups < 100 ? 4 : 2;
    const int count = groups * slices, width = 2560 / slices;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(job->threads)
    for (int i = 0; i < count; ++i) {
        const int start = i % slices * width, t = i / slices, j = base[t];
        switch (base[t + 1] - j) {
        case 1: q38_mma_task1(job, j, start, start + width); break;
        case 2: q38_mma_task2(job, j, start, start + width); break;
        case 3: q38_mma_task3(job, j, start, start + width); break;
        case 4: q38_mma_task4(job, j, start, start + width); break;
        }
    }
}
static int q38_mma_supported(void) {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("f16c");
}
#undef Q38_AVX
#else
#define Q38_MMA_CPU 0
#endif
#endif

/* IQ4_NL down products for wide AVX2 teams. Each lane holds one output
 * column. Eight half products and the previous accumulator are aligned
 * and truncated together, as in q38_mma8_table. */
#ifndef COLI_Q38_IQ4_HOST_H
#define COLI_Q38_IQ4_HOST_H
#include <math.h>
#include <string.h>

/* Leave a pair of CPUs for CUDA submission and request processing.
 * The price includes time for dispatching the two host batches. */
static inline int q38_iq4_team(int budget, int cap) {
    const int minimum = cap == 89 ? 20 : 26;
    return budget < minimum ? 0 : budget < 30 ? budget - 2 : 28;
}
static inline int q38_iq4_price(double us, double gbs, int cap) {
    if (!(us > 0.) || !isfinite(us) || !(gbs >= 19.) || !isfinite(gbs)) return 0;
    const double transfer = 921600. / (1000. * gbs);
    if (us > 4. * transfer) return 0;
    /* With the shorter Ada copy window, price a row at its measured
     * service time or one transfer plus dispatch slack, whichever is larger. */
    return (int)ceil(fmax((cap == 89 ? 1.25 : 2.4) * transfer, 1.15 * us));
}
static inline int q38_iq4_window(size_t bytes, double gbs, int price, double ahead) {
    if (price < 1 || price > 1000 || !(gbs >= 19.) || !isfinite(gbs) || !(ahead > 0.)) return 0;
    const double us = (double)bytes / (1000. * gbs);
    return us >= 24. * price && us >= .55 * ahead;
}

#if Q38_MMA_CPU
#define Q38_AVX2 __attribute__((target("avx2,f16c")))
typedef struct __attribute__((aligned(32))) {
    float x[640];
    int exponent[640], floor8[80];
} Q38Iq4Input;

static inline Q38_AVX2 void q38_iq4_input(Q38Iq4Input *v, const uint16_t *src) {
    for (int i = 0; i < 80; ++i) {
        const __m128i in = _mm_loadu_si128((const __m128i *)(src + 8*i));
        const __m256i mag = _mm256_and_si256(_mm256_cvtepu16_epi32(in), _mm256_set1_epi32(32767));
        const __m256i field = _mm256_max_epi32(_mm256_srli_epi32(mag, 10), _mm256_set1_epi32(1));
        const __m256i ex = _mm256_blendv_epi8(_mm256_sub_epi32(field, _mm256_set1_epi32(15)),
            _mm256_set1_epi32(-100), _mm256_cmpeq_epi32(mag, _mm256_setzero_si256()));
        const __m256i e = _mm256_slli_epi32(ex, 23);
        _mm256_store_ps(v->x + 8*i, _mm256_cvtph_ps(in));
        _mm256_store_si256((__m256i *)(v->exponent + 8*i), e);
        /* Account for the smallest half exponent once for each eight
         * inputs. Keep the alignment factor finite on all-zero rows. */
        const __m256i base = _mm256_add_epi32(e, _mm256_set1_epi32(113 << 23));
        __m128i m = _mm_max_epi32(_mm256_castsi256_si128(base), _mm256_extracti128_si256(base, 1));
        m = _mm_max_epi32(m, _mm_srli_si128(m, 8));
        m = _mm_max_epi32(m, _mm_srli_si128(m, 4));
        int high = _mm_cvtsi128_si32(m);
        v->floor8[i] = high > (64 << 23) ? high : (64 << 23);
    }
}

/* Each register now holds two adjacent codes from eight packed rows. */
static inline Q38_AVX2 void q38_iq4_transpose(__m128i *dst, const __m128i *src) {
    __m128i a[4], b[4];
    #pragma GCC unroll 2
    for (int t = 0; t < 2; ++t) {
        #pragma GCC unroll 4
        for (int j = 0; j < 4; ++j)
            a[j] = t ? _mm_unpackhi_epi8(src[2*j], src[2*j+1]) : _mm_unpacklo_epi8(src[2*j], src[2*j+1]);
        #pragma GCC unroll 2
        for (int k = 0; k < 2; ++k) {
            b[2*k] = _mm_unpacklo_epi16(a[2*k], a[2*k+1]);
            b[2*k+1] = _mm_unpackhi_epi16(a[2*k], a[2*k+1]);
        }
        #pragma GCC unroll 2
        for (int k = 0; k < 2; ++k) {
            dst[4*t+2*k] = _mm_unpacklo_epi32(b[k], b[k+2]);
            dst[4*t+2*k+1] = _mm_unpackhi_epi32(b[k], b[k+2]);
        }
    }
}

static inline Q38_AVX2 __m256i q38_iq4_accumulate(__m256i acc, __m256 scale, const __m128i *codes,
                                                   const Q38Iq4Input *x, int r) {
    const __m256i absbits = _mm256_set1_epi32(0x7fffffff);
    __m256i high = _mm256_max_epi32(_mm256_and_si256(acc, absbits), _mm256_set1_epi32(x->floor8[r/8]));
    __m256 products[8];
    #pragma GCC unroll 8
    for (int j = 0; j < 8; ++j) {
        const __m128i packed = j & 1 ? _mm_srli_si128(codes[j/2], 8) : codes[j/2];
        const __m256 level = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(packed));
        const __m256 w = _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_mul_ps(level, scale), _MM_FROUND_TO_NEAREST_INT));
        const __m256i mag = _mm256_and_si256(_mm256_castps_si256(w), absbits);
        high = _mm256_max_epi32(high, _mm256_add_epi32(mag, _mm256_set1_epi32(x->exponent[r+j])));
        products[j] = _mm256_mul_ps(w, _mm256_set1_ps(x->x[r+j]));
    }
    const __m256i top = _mm256_and_si256(high, _mm256_set1_epi32(255 << 23));
    const __m256i bias = _mm256_sub_epi32(top, _mm256_set1_epi32(151 << 23));
    const __m256 align = _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_set1_epi32(127 << 23), bias));
    __m256i sum = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_castsi256_ps(acc), align));
    #pragma GCC unroll 8
    for (int j = 0; j < 8; ++j)
        sum = _mm256_add_epi32(sum, _mm256_cvttps_epi32(_mm256_mul_ps(align, products[j])));
    const __m256i out = _mm256_add_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(sum)), bias);
    return _mm256_andnot_si256(_mm256_cmpeq_epi32(sum, _mm256_setzero_si256()), out);
}

static inline Q38_AVX2 void q38_iq4_slice(const unsigned char *w, const Q38Iq4Input *x, uint32_t *y) {
    const __m128i levels = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    for (int i = 0; i < 64; i += 8) {
        __m256i acc = _mm256_setzero_si256();
        for (int k = 0; k < 20; ++k) {
            const unsigned char *p = w + i*360 + k*18;
            uint16_t d[8];
            __m128i src[8], trans[8], lookup[8];
            #pragma GCC unroll 8
            for (int j = 0; j < 8; ++j) {
                memcpy(&d[j], p + 360*j, 2);
                src[j] = _mm_loadu_si128((const __m128i *)(p + 360*j + 2));
            }
            const __m256 scale = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)d));
            q38_iq4_transpose(trans, src);
            const __m256i before = acc;
            #pragma GCC unroll 2
            for (int h = 0; h < 2; ++h) {
                #pragma GCC unroll 8
                for (int j = 0; j < 8; ++j) {
                    const __m128i bits = h ? _mm_srli_epi16(trans[j], 4) : trans[j];
                    lookup[j] = _mm_shuffle_epi8(levels, _mm_and_si128(bits, _mm_set1_epi8(15)));
                }
                #pragma GCC unroll 2
                for (int j = 0; j < 2; ++j)
                    acc = q38_iq4_accumulate(acc, scale, lookup + 4*j, x, k*32 + h*16 + j*8);
            }
            /* A zero scale makes every product exactly zero. In those
             * columns the activation exponents must not round away bits
             * already accumulated by the previous block. */
            const __m256 zero = _mm256_cmp_ps(scale, _mm256_setzero_ps(), _CMP_EQ_OQ);
            acc = _mm256_blendv_epi8(acc, before, _mm256_castps_si256(zero));
        }
        _mm256_storeu_si256((__m256i *)(y + i), acc);
    }
}

static Q38_AVX2 void q38_iq4_run(void *ptr) {
    CcDownRows *job = (CcDownRows *)ptr;
    if (!job->rows) return;
    #pragma omp parallel num_threads(job->threads)
    {
        /* Only the fixed-point sum converts to float with truncation.
         * The conversion of scaled codes to half explicitly requests RN. */
        const unsigned csr = _mm_getcsr();
        _mm_setcsr((csr & ~_MM_ROUND_MASK) | _MM_ROUND_TOWARD_ZERO);
        Q38Iq4Input x;
        int previous = -1;
        #pragma omp for schedule(dynamic, 3) nowait
        for (int n = 0; n < (int)job->rows * 40; ++n) {
            const int r = n / 40, first = (n % 40) * 64;
            if (previous != r) {
                q38_iq4_input(&x, job->input[r]);
                previous = r;
            }
            q38_iq4_slice(job->weights[r] + first*360, &x, job->output[r] + first);
        }
        _mm_setcsr(csr);
    }
}

static int q38_iq4_supported(void) {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
}
#undef Q38_AVX2
#endif
#endif
