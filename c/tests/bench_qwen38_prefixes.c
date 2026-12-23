/* Map token counts on stdin to exact byte boundaries in one source text.
 * The server accepts bytes, so verify each prefix using its own encoder. */
#define _GNU_SOURCE
#define QWEN38_NO_MAIN
#define COLI_EDGE_ADAPTER
#include "../qwen38.c"

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s tokenizer.json prompt.txt < lengths.txt\n", argv[0]);
        return 2;
    }
    if (load_tokenizer(argv[1])) return 1;
    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 1; }
    unsigned char buf[16384], *text = NULL;
    size_t count, size = 0, cap = 0;
    while ((count = fread(buf, 1, sizeof buf, f))) {
        if (size > INT_MAX - count || q38_bytes_append(&text, &size, &cap, buf, count)) {
            fprintf(stderr, "cannot load prompt\n");
            fclose(f); free(text); return 1;
        }
    }
    const int bad = ferror(f);
    fclose(f);
    if (bad || !size) { fprintf(stderr, "unreadable or empty prompt\n"); free(text); return 1; }
    int *ids = NULL, n = 0, at = 0, rc = 1;
    encode_text_n((const char *)text, size, &ids, &n);
    size_t end = 0;
    char line[64];
    while (fgets(line, sizeof line, stdin)) {
        char *tail;
        long want = strtol(line, &tail, 10);
        if ((*tail && strcmp(tail, "\n")) || want <= at || want > n) {
            fprintf(stderr, "expected increasing lengths up to %d tokens, got %ld\n", n, want);
            goto done;
        }
        for (; at < want; at++) {
            unsigned char *piece = NULL;
            int len = 0;
            if (decode_id_alloc(ids[at], &piece, &len) || len <= 0 ||
                (size_t)len > size - end || memcmp(text + end, piece, (size_t)len)) {
                fprintf(stderr, "token %d does not round-trip. Use NFC plain text.\n", at);
                free(piece); goto done;
            }
            end += (size_t)len;
            free(piece);
        }
        int *check = NULL, got = 0;
        encode_text_n((const char *)text, end, &check, &got);
        const int exact = got == at && !memcmp(ids, check, (size_t)at * sizeof *ids);
        free(check);
        if (!exact) {
            fprintf(stderr, "prefix of %d tokens changes when encoded alone\n", at);
            goto done;
        }
        printf("%d %zu\n", at, end);
    }
    rc = !at || ferror(stdin) || fflush(stdout) == EOF;
done:
    free(text); free(ids); free_tokenizer();
    return rc;
}
