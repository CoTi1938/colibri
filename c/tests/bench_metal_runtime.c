/* Small Metal recording benchmarks. See c/tools/bench_metal_runtime.py.
 * Each line on stdin requests another sample of every case. The parent
 * alternates two warm processes. No weights, downloads or keep-alive. */
#include "../qwen36_gpu.h"
#include "../vk_chain.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { D = 2048, PAD = 16, PARTS = 64, BYTES = D * sizeof(float), PART = BYTES / PARTS };
static q36_tensor *x, *y, *z, *base;
static const VkcEw add = {.op = VKC_EW_ADD, .n = D};
static const VkcNorm norm = {.nseg = 1, .D = D, .per_row = 1, .flags = VKC_NORM_NOW, .post = 1.f};

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); exit(1); } } while (0)

static uint64_t ns(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC); }

static void ew(q36_tensor *out, q36_tensor *a, q36_tensor *b) {
    q36_tensor *args[] = {out, a, b, NULL, NULL};
    CHECK(q36_chain_run("vkc_ew", args, 5, &add, sizeof add, D / 256, 1, 1, 256, 1, 1));
}

static float sign_at(int i) { return i % 7 < 3 ? 1.f : -1.f; }

static void verify(q36_tensor *t, float scale) {
    float *v = q36_tensor_data(t);
    for (int i = 0; i < D; ++i) {
        float expected = scale * sign_at(i);
        if (v[i] != expected) {
            fprintf(stderr, "element %d: got %g, expected %g\n", i, v[i], expected);
            exit(1);
        }
    }
    float *guard = q36_tensor_data(base);
    for (int i = 0; i < PAD; ++i) CHECK(guard[i] == 17.f && guard[PAD + D + i] == 17.f);
}

/* Both chain and native compute entry points can follow a blit. Reuse
 * one name buffer for multiple kernels, as the DeltaNet caller does. */
static void check_order(void) {
    char name[32] = "vkc_norm";
    CHECK(q36_chain_ready(name));
    strcpy(name, "vkc_ew");
    CHECK(q36_chain_ready(name));
    CHECK(!q36_chain_run(name, NULL, 0, NULL, 0, 1, 1, 1, 16384, 1, 1));
    CHECK(q36_chain_fill(y, 0, BYTES, 0));
    CHECK(q36_chain_copy(y, 0, x, 0, BYTES));
    CHECK(q36_chain_copy(z, 0, y, 0, BYTES));
    CHECK(q36_chain_fill(y, 0, BYTES, 0));
    CHECK(q36_add(y, x, z, D));
    CHECK(q36_chain_copy(z, 0, y, 0, BYTES));
    ew(y, z, x);
    int mark = q36_gpu_mark();
    CHECK(mark && q36_gpu_wait_mark(mark));
    verify(y, 3.f);
    CHECK(q36_chain_copy(z, 0, x, 0, BYTES));
    q36_gpu_concurrent(1);
    ew(y, z, x);
    q36_gpu_barrier();
    q36_gpu_concurrent(0);
    CHECK(q36_chain_copy(z, 0, y, 0, BYTES));
    CHECK(q36_gpu_sync());
    verify(z, 2.f);
}

static void result(const char *label, int ops, uint64_t t0, uint64_t recorded) {
    CHECK(q36_gpu_sync());
    uint64_t done = ns();
    printf("%s %.3f %.3f\n", label, (double)(recorded - t0) / ops, (double)(done - t0) / ops);
}

static void sample(void) {
    const char *names[] = {"vkc_ew", "vkc_norm", "vkc_rope", "vkc_qmv"};
    uint64_t t = ns();
    for (int i = 0; i < 8192; ++i) CHECK(q36_chain_ready(names[i % 4]));
    result("lookup", 8192, t, ns());

    memset(q36_tensor_data(y), 0, BYTES);
    t = ns();
    for (int i = 0; i < PARTS; ++i) {
        size_t off = (size_t)i * PART;
        CHECK(q36_chain_copy(y, off, x, off, PART));
    }
    result("copy", PARTS, t, ns());
    verify(y, 1.f);

    t = ns();
    for (int i = 0; i < 64; ++i) ew(i % 2 ? y : z, i % 2 ? z : y, x);
    result("add", 64, t, ns());
    verify(y, 65.f);

    /* A synthetic frame switches between the native and chain pipelines,
     * interleaves copies and reads back the result only once. */
    t = ns();
    for (int i = 0; i < 8; ++i) {
        CHECK(q36_chain_fill(y, 0, BYTES, 0));
        CHECK(q36_chain_copy(y, 0, x, 0, BYTES));
        ew(z, y, x);
        q36_tensor *args[] = {z, NULL, y};
        CHECK(q36_chain_run("vkc_norm", args, 3, &norm, sizeof norm, 1, 1, 1, 256, 1, 1));
        CHECK(q36_add(z, x, y, D));
        ew(y, z, x);
    }
    result("mixed", 48, t, ns());
    verify(y, 3.f);
    puts("ok");
    fflush(stdout);
}

int main(void) {
    CHECK(q36_gpu_completes(5) && q36_gpu_init());
    fprintf(stderr, "Metal device: %s\n", q36_gpu_device_name());
    x = q36_tensor_new(BYTES);
    z = q36_tensor_new(BYTES);
    base = q36_tensor_new(BYTES + 2 * PAD * sizeof(float));
    y = q36_tensor_view(base, PAD * sizeof(float), BYTES);
    CHECK(x && y && z);
    float *a = q36_tensor_data(x), *b = q36_tensor_data(base);
    for (int i = 0; i < D + 2 * PAD; ++i) CHECK(b[i] == 0.f);
    for (int i = 0; i < D; ++i) a[i] = sign_at(i);
    for (int i = 0; i < D + 2 * PAD; ++i) b[i] = 17.f;
    check_order();
    while (getchar() != EOF) sample();
    q36_tensor_free(x);
    q36_tensor_free(y);
    q36_tensor_free(z);
    q36_tensor_free(base);
    q36_gpu_cleanup();
    return 0;
}
