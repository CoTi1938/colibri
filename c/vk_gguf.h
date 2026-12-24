/* Resident GGUF matrices used by a dense chain. CPU caches that recycle their
 * slots must never lend those slots to a persistent device tensor. */
#ifndef COLI_VK_GGUF_H
#define COLI_VK_GGUF_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef COLI_VULKAN
#include "backend_vulkan.h"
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
/* immutable_bytes is the allocation that will remain intact until the tensor
 * is released. Pass zero for scratch rows, including unpacked CPU layouts. */
static inline int coli_vk_gguf_ensure(ColiVkTensor **tensor, const void *rows, size_t immutable_bytes,
                                      int fmt, int I, int O, int dev) {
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
