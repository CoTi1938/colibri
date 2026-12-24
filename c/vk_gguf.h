/* Resident GGUF matrices used by a dense chain. CPU caches that recycle their
 * slots must never lend those slots to a persistent device tensor. */
#ifndef COLI_VK_GGUF_H
#define COLI_VK_GGUF_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef COLI_VULKAN
#include "backend_vulkan.h"
#if defined(__APPLE__) && defined(COLI_METAL)
#include <malloc/malloc.h>
#endif
#endif

/* Ask for whole pages only when they fit the original allocation exactly.
 * The result is always owned by the loader and released with free(). */
static inline uint8_t *coli_vk_gguf_alloc(size_t bytes, int resident) {
#if defined(COLI_METAL) && defined(COLI_VULKAN)
    const char *on = getenv("COLI_VULKAN");
    if (resident && bytes && on && *on && strcmp(on, "0")) {
        const size_t page = coli_vk_import_alignment();
        void *ptr = NULL;
        if (page && bytes % page == 0 && !posix_memalign(&ptr, page, bytes)) return (uint8_t *)ptr;
    }
#else
    (void)resident;
#endif
    return (uint8_t *)malloc(bytes);
}

#ifdef COLI_VULKAN
/* immutable_bytes is the byte count available from rows until the tensor
 * is released. Pass zero for scratch rows. allocation_base means that rows
 * is the original malloc or posix_memalign result, never a slice of it. */
static inline int coli_vk_gguf_ensure(ColiVkTensor **tensor, const void *rows, size_t immutable_bytes,
                                      int allocation_base, int fmt, int I, int O, int dev) {
#if defined(__APPLE__) && defined(COLI_METAL)
    /* Darwin may already back an irregular payload with a complete last
     * page. Register it only for a whole, owned matrix. The tensor and
     * its accounting still cover just the weights. No padded allocation. */
    if (!dev && allocation_base && rows && immutable_bytes && I > 0 && O > 0) {
        const size_t page = coli_vk_import_alignment();
        if (page && (uintptr_t)rows % page == 0 && immutable_bytes % page &&
            immutable_bytes == coli_vk_tensor_payload(fmt, I, O, 0)) {
            const size_t span = malloc_size(rows);
            if (span > immutable_bytes) immutable_bytes = span;
        }
    }
#else
    (void)allocation_base;
#endif
#ifdef COLI_METAL
    if (!dev && immutable_bytes &&
        coli_vk_tensor_import(tensor, rows, immutable_bytes, NULL, fmt, I, O, 0)) return 1;
#else
    (void)immutable_bytes;
#endif
    return dev ? coli_vk_tensor_ensure2(tensor, rows, NULL, fmt, I, O, 0)
               : coli_vk_tensor_ensure(tensor, rows, NULL, fmt, I, O, 0);
}
#endif
#endif
