/* vk_metal_int.h -- what vk_metal.c (the chain on Metal) and vk_metal_tier.c (the routed-expert tier's device
 * side on Metal) share: a tensor in a Metal buffer, the device's opening, and the product of a tensor with rows. */
#ifndef COLI_VK_METAL_INT_H
#define COLI_VK_METAL_INT_H
#include <stddef.h>
#include "backend_vulkan.h"
#include "qwen36_gpu.h"

/* A matrix on Metal: its rows (w) and scales (sc) in buffers the CPU and the GPU share. pool 0 is the engines'
 * resident weights (coli_vk_tensor_ensure, counted by coli_vk_mem_info), 1 the tier's experts, 4 its extra
 * layers'; wcap and scap are the bytes the two buffers hold (a padded tier tensor takes another format later).
 * A tier expert of a GGUF's blocks keeps its three matrices in one buffer (slot, role 0 gate, 1 up, 2 down: w a view
 * of it, gate first, then up, then down, each at its rows' bytes), the layout the Qwen3.6 graph's fused kernels
 * read (q36_expert_gate_up_gq, q36_expert_down_gq). */
typedef struct VkmSlot VkmSlot;
struct ColiVkTensor {
    q36_tensor *w, *sc;
    int fmt, I, O, gs;
    size_t bytes;
    int pool;
    size_t wcap, scap;
    VkmSlot *slot;
    int role;
    int imported;  /* read-only resident rows borrowed from the engine */
};

int coli_vk_xb_sub_ready(int h);     /* nonblocking, the join still owns the mark */
/* Pack the step's sub-batch outputs into successive rows of the shared
 * result buffer when it can be imported. A refused view still uses the
 * ordinary sub-batch copy. */
int vkm_xb_sub_into(int h, ColiVkExpert *const *ex, const int *rows, int count,
                    const float *const *xrows, const float *wrows, q36_tensor *buffer, int first);
int vkm_open(void);                  /* the Metal device and the chain's library, once; 1 when usable */
int vkm_sync(void);                  /* every batch committed done: q36_gpu_sync, spun first (COLI_METAL_SPIN_MS) */
/* y (S rows of O floats) = x (S rows of I floats) times t's rows, encoded on the current batch: q36_dot_gq for
 * a GGUF's blocks, chain.metal's vkc_qmv for the per-row formats; xo and yo count floats. 0 for a format it does not
 * take. */
int vkm_mm(const ColiVkTensor *t, q36_tensor *x, size_t xo, q36_tensor *y, size_t yo, int S);
int vkm_fmt_ok(int fmt, int gs);     /* vkm_mm takes fmt (with gs for the grouped ones) */
void vkm_pool_release(ColiVkTensor *t);   /* a tier tensor's bytes back to its pool (coli_vk_tensor_free) */
#endif
