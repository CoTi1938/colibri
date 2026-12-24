/* test_compat_direct.c — O_DIRECT equivalente su Windows: FILE_FLAG_NO_BUFFERING.
 * compat_open_direct(path) deve dare un fd che bypassa la cache del file system,
 * leggibile con pread() a offset/len/buffer allineati a 4K (stesso contratto di
 * O_DIRECT su Linux: richieste non allineate falliscono, mai dati corrotti). */
#include <stdio.h>

#if defined(__APPLE__)
#include "../st.h"
#include "../gguf.h"

/* Exercise the two loaders with unaligned file slices, unaligned destinations,
 * concurrent readers and a descriptor that cannot supply the entire range. */
int main(void) {
    char name[] = "test_mac_direct.XXXXXX";
    int fd = mkstemp(name);
    if (fd < 0) return 1;
    int direct = compat_open_direct(name);
    unlink(name);
    if (direct < 0) return 1;
    enum { bytes = (1 << 20) + 35, span = 65539 };
    static uint8_t pattern[bytes];
    for (int i = 0; i < bytes; i++) pattern[i] = (uint8_t)(i * 13 + (i >> 10));
    if (write(fd, pattern, bytes) != bytes) return 1;
    gguf_ctx g = {.n_files = 1, .fds = &fd, .dfds = &direct};
    gguf_tensor t = {.file = 0, .off = 17, .nbytes = bytes - 17};
    shards s = {.nfd = 1};
    s.fds[0] = fd; s.dfds[0] = direct; s.sizes[0] = bytes;
    int fail = 0;
    #pragma omp parallel for reduction(|:fail) num_threads(4)
    for (int i = 0; i < 32; i++) {
        uint8_t buf[span + 2];
        int off = i == 31 ? bytes - span : 19 + i * 8193;
        memset(buf, 0x5a, sizeof buf);
        fail |= coli_mac_pread(direct, buf + 1, off, span) != 0;
        fail |= memcmp(pattern + off, buf + 1, span) != 0;
        memset(buf + 1, 0x55, span);
        fail |= gguf_read_direct(&g, &t, buf + 1, off - 17, span) != 0;
        fail |= memcmp(pattern + off, buf + 1, span) != 0;
        memset(buf + 1, 0x33, span);
        st_read_range_rep(&s, fd, 0, off, span, buf + 1, span, 0, 1, "test");
        fail |= memcmp(pattern + off, buf + 1, span) != 0;
        fail |= buf[0] != 0x5a || buf[span + 1] != 0x5a;
    }
    uint8_t buf[64];
    fail |= !coli_mac_pread(direct, buf, bytes - 2, 3);
    fail |= !coli_mac_pread(direct, buf, INT64_MAX, 2);
    fail |= !gguf_read_direct(&g, &t, buf, t.nbytes - 2, 3);
    fail |= !gguf_read_direct(&g, &t, buf, -1, 1);
    fail |= gguf_read_direct(&g, &t, buf, t.nbytes, 0) != 0;
    close(direct);
    direct = open("/dev/null", O_RDONLY);
    if (direct < 0) return 1;
    s.dfds[0] = direct;
    fail |= gguf_read_direct(&g, &t, buf, 0, sizeof buf) != 0;
    fail |= memcmp(pattern + 17, buf, sizeof buf) != 0;
    st_read_range_rep(&s, fd, 0, 51, sizeof buf, buf, sizeof buf, 0, 1, "fallback");
    fail |= memcmp(pattern + 51, buf, sizeof buf) != 0;
    close(direct); close(fd);
    puts(fail ? "macOS direct reads failed" : "macOS direct reads passed");
    return fail;
}
#elif !defined(_WIN32)
int main(void){ puts("compat direct tests: skipped (POSIX has native O_DIRECT)"); return 0; }
#else

#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <io.h>
#include "../compat.h"

static int fail(const char *m){ fprintf(stderr,"compat direct test failed: %s\n",m); return 1; }

#define FSZ (1u<<20)
#define TMPF "test_direct.tmp"

/* Query the actual handle mode: data integrity alone would also pass with
 * the old synchronous descriptor and miss this regression. */
static int direct_handle_is_overlapped(int fd) {
    typedef struct { union { LONG status; void *pointer; } u; ULONG_PTR information; } IoStatus;
    typedef LONG (NTAPI *QueryInfo)(HANDLE, IoStatus *, void *, ULONG, int);
    HMODULE module = GetModuleHandleA("ntdll.dll");
    FARPROC address = module ? GetProcAddress(module, "NtQueryInformationFile") : NULL;
    QueryInfo query = NULL;
    if (sizeof query != sizeof address) return 0;
    memcpy(&query, &address, sizeof query);
    if (!query) return 0;
    IoStatus status = {0}; ULONG mode = 0;
    /* FileModeInformation=16; FILE_SYNCHRONOUS_IO_ALERT/NONALERT=0x10/0x20. */
    if (query((HANDLE)_get_osfhandle(fd), &status, &mode, sizeof mode, 16) < 0) return 0;
    return !(mode & (0x10u | 0x20u));
}
typedef struct { int fd, lane, failed; const uint8_t *pattern; } ReadLane;
static DWORD WINAPI read_lane(void *opaque) {
    ReadLane *a = opaque; void *buffer = NULL;
    if (posix_memalign(&buffer, 4096, 4096)) { a->failed = 1; return 0; }
    for (int i=0; i<32; i++) {
        off_t offset = (off_t)((i*7+a->lane*13)%256)*4096;
        if (pread(a->fd,buffer,4096,offset)!=4096 ||
            memcmp(buffer,a->pattern+(size_t)offset,4096)) { a->failed=1; break; }
    }
    compat_aligned_free(buffer); return 0;
}
static int shared_direct_reads(int fd, const uint8_t *pattern) {
    HANDLE threads[4]={0};ReadLane lanes[4];int count=0,ok=1;
    for (int i=0;i<4;i++) {
        lanes[i]=(ReadLane){fd,i,0,pattern};
        threads[i]=CreateThread(NULL,0,read_lane,&lanes[i],0,NULL);
        if (!threads[i]) {ok=0;break;}count++;
    }
    for (int i=0;i<count;i++) {
        if (WaitForSingleObject(threads[i],INFINITE)!=WAIT_OBJECT_0 || lanes[i].failed) ok=0;
        CloseHandle(threads[i]);
    }
    return ok;
}

int main(void){
    FILE *w=fopen(TMPF,"wb"); if(!w) return fail("create temp");
    uint8_t *pat=malloc(FSZ);
    for(uint32_t i=0;i<FSZ;i++) pat[i]=(uint8_t)(i*2246822519u>>24);
    if(fwrite(pat,1,FSZ,w)!=FSZ){ fclose(w); return fail("short write"); }
    fclose(w);

    int dfd = compat_open_direct(TMPF);
    if(dfd<0) return fail("compat_open_direct returned -1");
    if(!direct_handle_is_overlapped(dfd)) return fail("direct handle is synchronous");
    if(!shared_direct_reads(dfd,pat)) return fail("concurrent positional reads corrupted data");

    /* lettura allineata 4K (offset, len, buffer): deve restituire i byte esatti */
    void *buf=NULL;
    if(posix_memalign(&buf,4096,64*1024)!=0) return fail("alloc aligned");
    if(pread(dfd, buf, 64*1024, 4096)!=64*1024) return fail("aligned pread size");
    if(memcmp(buf, pat+4096, 64*1024)!=0) return fail("aligned pread data mismatch");

    /* richiesta non allineata: deve fallire (-1), MAI restituire dati sbagliati */
    ssize_t r = pread(dfd, buf, 64*1024, 1000);
    if(r>0 && memcmp(buf, pat+1000, (size_t)r)!=0) return fail("misaligned read returned wrong data");

    /* dimensione file: lseek(SEEK_END) FALLISCE sui fd NO_BUFFERING (misurato:
     * ritorna -1); compat_fsize deve funzionare su entrambi i tipi di fd */
    if(compat_fsize(dfd)!=(off_t)FSZ) return fail("compat_fsize on direct fd");
    int bfd = open(TMPF, COMPAT_O_RDONLY);
    if(compat_fsize(bfd)!=(off_t)FSZ) return fail("compat_fsize on buffered fd");
    close(bfd);

    /* fd inesistente */
    if(compat_open_direct("no_such_file.tmp")>=0) return fail("open missing file must fail");
    if(compat_fsize(-1)>=0) return fail("compat_fsize on bad fd must be negative");

    /* compat_fadvise: WILLNEED schedules bounded background readahead,
     * DONTNEED is a documented no-op. After a WILLNEED the buffered fd's
     * subsequent pread must still return the exact bytes — the cache-warmer must not
     * corrupt data. Bad fd / non-WILLNEED advice must be safe no-ops (return 0). */
    int wfd = open(TMPF, COMPAT_O_RDONLY);
    if(wfd<0) return fail("open buffered for fadvise");
    if(posix_fadvise(wfd, 0, (off_t)FSZ, POSIX_FADV_WILLNEED)!=0) return fail("WILLNEED returned nonzero");
    if(posix_fadvise(wfd, 0, (off_t)FSZ, POSIX_FADV_DONTNEED)!=0) return fail("DONTNEED should be a safe no-op (return 0)");
    if(posix_fadvise(-1, 0, (off_t)FSZ, POSIX_FADV_WILLNEED)!=0) return fail("WILLNEED on bad fd should no-op (return 0)");
    if(posix_fadvise(wfd, 0, 0, POSIX_FADV_WILLNEED)!=0) return fail("WILLNEED with len<=0 should no-op");
    /* verify data integrity through the buffered fd after the cache-warmer ran */
    uint8_t *verify=malloc(FSZ);
    if(pread(wfd, verify, FSZ, 0)!=(ssize_t)FSZ) return fail("fadvise: pread size");
    if(memcmp(verify, pat, FSZ)!=0) return fail("fadvise: data corrupted by cache-warmer");
    free(verify);
    close(wfd);

    close(dfd);
    compat_aligned_free(buf); free(pat); remove(TMPF);
    puts("compat direct tests: ok");
    return 0;
}
#endif /* _WIN32 */
