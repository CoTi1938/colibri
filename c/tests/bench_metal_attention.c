/* Standard and relative-position attention, including single-token decode.
 * Compare full outputs across Metal revisions before measuring each shape. */
#include "../qwen36_gpu.h"
#include "../vk_chain.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d failed: %s\n", __LINE__, #x); exit(1); } } while (0)
enum { H = 8, KV = 2, MAX_D = 256, MAX_S = 32, CAP = 2050, EXT = 32, REL = 8 };
static q36_tensor *b[8], *kc[2], *vc[2];
static unsigned seed = 123456;

static q36_tensor *values(int n, int half) {
    q36_tensor *t = q36_tensor_new((size_t)n * (half ? 2 : 4));
    CHECK(t);
    void *p = q36_tensor_data(t);
    for (int i = 0; i < n; ++i) {
        seed = 1664525u * seed + 1013904223u;
        float v = (int)(seed >> 16) / 16384.f - 2;
        if (half) ((_Float16 *)p)[i] = (_Float16)v;
        else ((float *)p)[i] = v;
    }
    return t;
}

static void run(FILE *f, int rows, int pos, int d, int relative, int half) {
    CHECK(rows <= MAX_S && d <= MAX_D && pos + rows <= CAP);
    VkcAttnW a = {.a = {.S = rows, .H = H, .KVH = KV, .hd = d, .pos_base = pos, .cap = CAP,
                       .q_row = d * H, .q_seg = d, .o_row = H * d, .scale = 1.f / sqrtf(d)}, .vd = d};
    struct { VkcRelAttn args; int s0, mode, nc; } r = {
        .args = {.S = rows, .H = H, .KVH = KV, .hd = d, .pos_base = pos, .cap = CAP, .ext = EXT, .d_rel = REL,
                 .q_row = H * d, .o_row = H * d, .vs_off = rows * KV * d, .kv_row = KV * d,
                 .r_row = H * REL, .scale = a.a.scale, .has_sink = 1, .sink_off = rows}};
    b[1] = kc[half]; b[2] = vc[half];
    const char *name = relative ? (half ? "vkc_relattn_h" : "vkc_relattn") : (half ? "vkc_attn_h" : "vkc_attn");
    int repeats = f ? 1 : pos > 512 || rows > 8 ? 2 : 12;
    double ms = 0;
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    for (int j = 0; j < repeats; j++)
        CHECK(q36_chain_run(name, b, relative ? 8 : 7, relative ? (void *)&r : (void *)&a,
                            relative ? sizeof r : sizeof a, H, rows, 1, 128, 1, 1));
    CHECK(q36_gpu_flush_timed(&ms) && q36_gpu_sync());
    uint64_t ns = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start;
    if (f) {
        size_t n = (size_t)rows * H * d;
        const float *out = q36_tensor_data(b[3]);
        for (size_t i = 0; i < n; ++i) CHECK(isfinite(out[i]));
        CHECK(fwrite(out, sizeof(float), n, f) == n);
    } else printf("%c%d-s%d-p%d-d%d %.1f %.1f\n", relative ? 'r' : 'a', half ? 16 : 32, rows, pos, d,
                  ms * 1e6 / repeats, (double)ns / repeats);
}

static void sample(FILE *f) {
    for (int rel = 0; rel < 2; rel++) for (int half = 0; half < 2; half++) {
        run(f, 1, 63, 64, rel, half);
        run(f, 1, 512, 128, rel, half);
        run(f, 1, 2048, 128, rel, half);
        run(f, 32, 0, 128, rel, half);
        run(f, 32, 256, 128, rel, half);
        run(f, 3, 511, 256, rel, half);
    }
}

int main(int argc, char **argv) {
    CHECK(argc == 2 && q36_gpu_completes(5) && q36_gpu_init());
    fprintf(stderr, "Metal device: %s\n", q36_gpu_device_name());
    for (int k = 0; k < 2; k++) {
        kc[k] = values(KV * MAX_D * CAP, k);
        vc[k] = values(KV * MAX_D * CAP, k);
    }
    b[0] = values(MAX_S * H * MAX_D, 0); b[3] = values(MAX_S * H * MAX_D, 0);
    b[4] = values(MAX_S * 2 * KV * MAX_D, 0); b[5] = values(MAX_S * H * REL, 0);
    b[6] = values(EXT * REL, 0); b[7] = values(MAX_S * (H + 1), 0);
    FILE *f = fopen(argv[1], "wb");
    CHECK(f);
    sample(f);
    CHECK(!fclose(f));
    while (getchar() != EOF) {
        sample(NULL);
        puts("ok");
        fflush(stdout);
    }
    b[1] = b[2] = NULL;
    for (int i = 0; i < 8; i++) q36_tensor_free(b[i]);
    for (int k = 0; k < 2; k++) { q36_tensor_free(kc[k]); q36_tensor_free(vc[k]); }
    q36_gpu_cleanup();
    return 0;
}
