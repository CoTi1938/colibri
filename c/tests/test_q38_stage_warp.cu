/* Check the real CUDA route planner, including collisions, stale bindings,
 * a recycled host pointer, spill addresses, repeated routes and graph metadata.
 * Build in c with nvcc -I. -O2 -arch=native tests/test_q38_stage_warp.cu -o stage_test */
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <initializer_list>
#define COLI_CUDA_CHAIN_NO_WRAPPERS
#include "cuda_chain.h"
#include "blockdec_host.h"
#include "q38_cuda_policy.h"
#define COLI_PDL_WAIT() ((void)0)
#include "q38_stage.cuh"

#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); std::exit(1); } } while (0)
#define GPU(expr) do { cudaError_t err = (expr); if (err != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); std::exit(1); } } while (0)

enum { GU = 256, STRIDE = 3 * GU, SPILL = 32 * STRIDE };
struct Fixture {
    CcExpert table[512];
    int ids[32];
    CcStageEnd start, end;
    CcStageLayer log;
    CcS1Step step;
    CcVerifyTag tags[32];
    uint32_t offsets[64];
    uint64_t base;
    alignas(256) char weight[512][STRIDE];
    alignas(256) char buffer[CC_MOE_STAGE_MAP + SPILL + 16 * STRIDE];
};

/* A repeated prediction must find an earlier demand fill even if the
 * hash slot collided. Invalid bindings, spans and moved sources miss. */
__global__ static void check_retained(Fixture *f, int n) {
    const unsigned i = threadIdx.x / 32;
    const bool hit = q38_stage_contains(f->tags, n, i == 1 ? 6 : 7, i == 2 ? 35 : 34,
                                        f->weight[i == 3 ? 35 : 34], i == 4 ? GU : STRIDE);
    if (!(threadIdx.x & 31)) f->ids[i] = hit;
}

static void check_prediction(Fixture *f, int n) {
    std::memset(f, 0, sizeof(*f));
    const int slot = n ? (q38_cuda_bank(34, n) + 1) % n : 0;
    f->tags[slot].binding = 7;
    f->tags[slot].src_addr = (uintptr_t)f->weight[34];
    f->tags[slot].span = STRIDE;
    f->tags[slot].eid = 34;
    check_retained<<<1, 5 * 32>>>(f, n);
    GPU(cudaDeviceSynchronize());
    REQUIRE(f->ids[0] == (n > 0));
    for (int i = 1; i < 5; i++) REQUIRE(!f->ids[i]);
}

static void check(Fixture *f, int banks, int rows, bool by_age) {
    std::memset(f, 0, sizeof(*f));
    f->base = SPILL;
    CcMoe p = {};
    p.E = 512; p.S = rows; p.K = 10; p.i_row = 10;
    for (int i = 0; i < p.E; ++i) {
        char *g = f->weight[i];
        for (int j = 0; j < STRIDE; ++j) g[j] = (char)(i * 13 + j + (i >> 8));
        f->table[i].g = g; f->table[i].u = g + GU; f->table[i].d = g + 2 * GU;
        f->table[i].host = i != 0;
    }
    for (int step = 0; step < 32; ++step) {
        const int n = rows * 10, par = step & 1;
        const unsigned binding = 1u + step / 7;
        CcVerifyTag *in = f->tags + par * banks, *out = f->tags + (1 - par) * banks;
        for (int i = 0; i < n; ++i) {
            // The first two calls repeat colliding keys in reverse order.
            int e = step < 2 ? 1 + (step ? n - 1 - i : i) * 16 :
                    ((i * 3 + step / 3) % 17) * 16 + 1;
            f->ids[i] = step > 1 && i == 2 ? f->ids[0] : step > 1 && i == 4 ? 0 : e;
        }
        if (step == 2 && banks) in[0].src_addr ^= 256;
        if (step == 3 && banks) in[0].span = 0;
        f->step.ret_epoch = 1 + step; f->step.ret_binding = binding; f->step.ret_vpar = par;
        f->step.flags = by_age ? Q38_STEP_ASSOCIATIVE : 0;
        const bool dynamic = by_age || (step & 2);
        const bool associative = rows == 1 && (banks == 10 || by_age);
        q38_stage_warp_k<<<12, 256>>>(f->table, f->ids, p, f->buffer, SPILL, SPILL - n * STRIDE,
            STRIDE, &f->start, &f->end, &f->log, f->offsets, in, out, &f->base, banks,
            dynamic ? 0 : 1 + step, dynamic ? 0 : binding, 1, GU, dynamic ? &f->step : nullptr,
            f->tags, 1, 0, 3);
        GPU(cudaGetLastError());
        GPU(cudaDeviceSynchronize());
        unsigned miss = 0, seen = 0;
        int *map = reinterpret_cast<int *>(f->buffer);
        for (int i = 0; i < n; ++i) {
            const int e = f->ids[i];
            if (!f->table[e].host) { REQUIRE(map[i] == -1); continue; }
            int j = 0;
            while (j < i && f->ids[j] != e) ++j;
            if (j != i) { REQUIRE(map[i] == map[j]); continue; }
            const unsigned off = (unsigned)map[i] * 256u;
            REQUIRE(off % STRIDE == 0 && off < SPILL + banks * STRIDE);
            REQUIRE(f->offsets[seen] == (unsigned)map[i] && f->log.eid[seen] == e);
            REQUIRE(!std::memcmp(f->buffer + CC_MOE_STAGE_MAP + off, f->weight[e], 2 * GU));
            for (int k = 0; k < i; ++k) REQUIRE(map[k] != map[i]);
            bool found = false;
            for (int b = 0; b < banks; ++b) {
                if (!associative && b != q38_cuda_bank(e, banks)) continue;
                if (in[b].binding == binding && in[b].eid == e && in[b].span == STRIDE &&
                    in[b].src_addr == (uintptr_t)f->weight[e]) found = true;
            }
            if (!found) miss |= 1u << i;
            if (off >= SPILL) {
                const auto t = out[(off - SPILL) / STRIDE];
                REQUIRE(t.binding == binding && t.eid == e && t.span == STRIDE && t.src_addr == (uintptr_t)f->weight[e]);
            }
            ++seen;
        }
        REQUIRE(f->log.n == seen && f->log.binding == binding && f->end.used <= SPILL);
        REQUIRE(reinterpret_cast<uint64_t *>(f->buffer)[CC_MOE_STAGE_MAP / 8 - 1] == miss);
        if (associative && step == 1) {
            unsigned count = 0;
            for (unsigned m = miss; m; m &= m - 1) ++count;
            REQUIRE(count == 10 - (banks < 10 ? banks : 10));
        }
    }
}

int main() {
    Fixture *f = nullptr;
    GPU(cudaMallocManaged(&f, sizeof(*f)));
    for (int n = 0; n <= 16; ++n) {
        if (n == 1) continue;
        check_prediction(f, n);
        for (int rows = 1; rows <= 3; ++rows) {
            check(f, n, rows, false);
            check(f, n, rows, true);
        }
    }
    GPU(cudaFree(f));
    std::puts("OK test_q38_stage_warp");
}
