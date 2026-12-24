/* A descriptor opened with F_NOCACHE accepts the requested byte range and
 * the caller's destination directly. Neither needs Linux O_DIRECT padding. */
#ifndef COLI_MAC_READ_H
#define COLI_MAC_READ_H
#ifdef __APPLE__
#include <errno.h>
#include <stdint.h>
#include <unistd.h>

/* A short read is retried in place. On failure the caller can still read
 * the complete range from its ordinary descriptor. */
static inline int coli_mac_pread(int fd, void *dst, uint64_t pos, size_t bytes) {
    if (fd < 0 || pos > INT64_MAX || bytes > INT64_MAX - pos || (!dst && bytes)) return -1;
    uint8_t *p = (uint8_t *)dst;
    while (bytes) {
        size_t chunk = bytes > (1u << 30) ? (1u << 30) : bytes;
        ssize_t n = pread(fd, p, chunk, (off_t)pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        p += n;
        pos += (size_t)n;
        bytes -= (size_t)n;
    }
    return 0;
}
#endif
#endif
