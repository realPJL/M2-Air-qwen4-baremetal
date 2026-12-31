#include "q4_engram.h"
#include "q4_quant.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define Q4_IO_ALIGN 4096U
#define Q4_ENGRAM_MAX_ASYNC_BATCH 4

struct q4_engram {
    int            fd;
    q4eng_header_t hdr;
    q4_hparams_t   hp;

    /* Background prefetch worker thread */
    pthread_t       pf_thread;
    pthread_mutex_t pf_mu;
    pthread_cond_t  pf_cv_req;
    pthread_cond_t  pf_cv_done;
    int             pf_has_req;
    int             pf_done;
    int             pf_shutdown;
    int             pf_err;
    int             pf_n_tokens;
    uint32_t        pf_rows[Q4_ENGRAM_MAX_ASYNC_BATCH * Q4_MAX_PLE_HEADS];
    float          *pf_buf; /* Q4_ENGRAM_MAX_ASYNC_BATCH * ple_n_heads * ple_head_dim floats */

    /* Stats */
    double   total_wait_us;
    uint64_t total_reads;
};

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

void q4_engram_hash_rows(
    const q4_hparams_t *hp,
    int32_t tok_cur,
    int32_t tok_prev1,
    int32_t tok_prev2,
    uint32_t *out_rows) {
    const uint32_t n_gram   = hp->ple_ngram_size;       /* 3 */
    const uint32_t per_gram = hp->ple_heads_per_ngram;  /* 8 */
    const int32_t  eos      = (int32_t)hp->ple_eos_token_id;

    int64_t ctx[Q4_MAX_PLE_NGRAM];
    int32_t prev[2] = { tok_prev1, tok_prev2 };

    /* Exact Qwen4-Exp window semantics:
     * EOS at current token does NOT cut its own context;
     * EOS or missing (<0) predecessor cuts that position and everything earlier to EOS. */
    ctx[0] = (int64_t)tok_cur;
    int cut = 0;
    for (uint32_t s = 1; s < n_gram; s++) {
        int32_t t = (s - 1 < 2 && !cut) ? prev[s - 1] : -1;
        if (t < 0 || t == eos) {
            cut = 1;
        }
        ctx[s] = cut ? (int64_t)eos : (int64_t)t;
    }

    for (uint32_t n = 2; n <= n_gram; n++) {
        uint64_t mixed = (uint64_t)ctx[0] * hp->ple_multipliers[0];
        for (uint32_t j = 1; j < n; j++) {
            mixed ^= (uint64_t)ctx[j] * hp->ple_multipliers[j];
        }
        uint32_t base = (n - 2) * per_gram;
        for (uint32_t g = 0; g < per_gram; g++) {
            uint32_t h = base + g;
            out_rows[h] = (uint32_t)(mixed % (uint64_t)hp->ple_head_vocab[h]) + hp->ple_head_offsets[h];
        }
    }
}

/* 4KB-aligned uncached pread() for a single row (works cleanly with macOS F_NOCACHE) */
static int read_single_row(const q4_engram_t *eng, uint32_t row_idx, float *dst) {
    if ((uint64_t)row_idx >= eng->hdr.n_rows) {
        memset(dst, 0, (size_t)eng->hdr.row_dim * sizeof(float));
        return -1;
    }
    const uint64_t row_bytes = eng->hdr.row_bytes;
    const uint64_t abs_off   = eng->hdr.data_offset + (uint64_t)row_idx * row_bytes;
    const uint64_t aligned_off = abs_off & ~((uint64_t)Q4_IO_ALIGN - 1ULL);
    const size_t   delta       = (size_t)(abs_off - aligned_off);
    size_t         read_len    = ((delta + (size_t)row_bytes + Q4_IO_ALIGN - 1U) & ~(Q4_IO_ALIGN - 1U));
    if (aligned_off + read_len > eng->hdr.file_size) {
        read_len = (size_t)(eng->hdr.file_size - aligned_off);
    }

    _Alignas(4096) uint8_t io_buf[8192];
    if (read_len > sizeof(io_buf)) return -1;

    ssize_t got = pread(eng->fd, io_buf, read_len, (off_t)aligned_off);
    if (got < (ssize_t)(delta + row_bytes)) {
        return -1;
    }
    q4_dequantize_row((q4_dtype_t)eng->hdr.dtype, io_buf + delta, dst, (int)eng->hdr.row_dim);
    return 0;
}

static void *prefetch_worker(void *arg) {
    q4_engram_t *eng = (q4_engram_t *)arg;
    for (;;) {
        pthread_mutex_lock(&eng->pf_mu);
        while (!eng->pf_has_req && !eng->pf_shutdown) {
            pthread_cond_wait(&eng->pf_cv_req, &eng->pf_mu);
        }
        if (eng->pf_shutdown) {
            pthread_mutex_unlock(&eng->pf_mu);
            return NULL;
        }
        uint32_t rows[Q4_ENGRAM_MAX_ASYNC_BATCH * Q4_MAX_PLE_HEADS];
        uint32_t n_heads = eng->hp.ple_n_heads;
        uint32_t n_tok   = (uint32_t)eng->pf_n_tokens;
        uint32_t n_rows  = n_tok * n_heads;
        memcpy(rows, eng->pf_rows, n_rows * sizeof(uint32_t));
        eng->pf_has_req = 0;
        pthread_mutex_unlock(&eng->pf_mu);

        int err = 0;
        for (uint32_t h = 0; h < n_rows; h++) {
            /* Deduplicate tiny B<=4 batch in-place (e.g., overlapping bigrams/trigrams!) */
            int dup = -1;
            for (uint32_t p = 0; p < h; p++) {
                if (rows[p] == rows[h]) { dup = (int)p; break; }
            }
            if (dup >= 0) {
                memcpy(eng->pf_buf + (size_t)h * eng->hdr.row_dim,
                       eng->pf_buf + (size_t)dup * eng->hdr.row_dim,
                       (size_t)eng->hdr.row_dim * sizeof(float));
            } else {
                if (read_single_row(eng, rows[h], eng->pf_buf + (size_t)h * eng->hdr.row_dim) != 0) {
                    err = -1;
                }
            }
        }

        pthread_mutex_lock(&eng->pf_mu);
        eng->pf_err = err;
        eng->pf_done = 1;
        eng->total_reads += n_rows;
        pthread_cond_signal(&eng->pf_cv_done);
        pthread_mutex_unlock(&eng->pf_mu);
    }
}

q4_engram_t *q4_engram_open(const char *path, const q4_hparams_t *hp) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror("q4_engram_open: open");
        return NULL;
    }
#ifdef F_NOCACHE
    /* Crucial on 16GB macOS: bypass unified buffer cache so 11GB Engram never evicts MoE trunk! */
    if (fcntl(fd, F_NOCACHE, 1) != 0) {
        perror("q4_engram_open: F_NOCACHE warning");
    }
#endif
    q4eng_header_t hdr;
    if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
        fprintf(stderr, "q4_engram_open: failed to read header\n");
        close(fd);
        return NULL;
    }
    if (hdr.magic != Q4ENG_MAGIC || hdr.version != Q4ENG_VERSION) {
        fprintf(stderr, "q4_engram_open: invalid magic/version (0x%08x v%u)\n", hdr.magic, hdr.version);
        close(fd);
        return NULL;
    }
    if (hdr.row_dim != hp->ple_head_dim) {
        fprintf(stderr, "q4_engram_open: row_dim mismatch (%u vs %u)\n", hdr.row_dim, hp->ple_head_dim);
        close(fd);
        return NULL;
    }

    q4_engram_t *eng = (q4_engram_t *)calloc(1, sizeof(q4_engram_t));
    if (!eng) {
        close(fd);
        return NULL;
    }
    eng->fd  = fd;
    eng->hdr = hdr;
    eng->hp  = *hp;
    eng->pf_buf = (float *)calloc((size_t)Q4_ENGRAM_MAX_ASYNC_BATCH * hp->ple_n_heads * hdr.row_dim, sizeof(float));
    pthread_mutex_init(&eng->pf_mu, NULL);
    pthread_cond_init(&eng->pf_cv_req, NULL);
    pthread_cond_init(&eng->pf_cv_done, NULL);
    pthread_create(&eng->pf_thread, NULL, prefetch_worker, eng);
    return eng;
}

void q4_engram_close(q4_engram_t *eng) {
    if (!eng) return;
    pthread_mutex_lock(&eng->pf_mu);
    eng->pf_shutdown = 1;
    pthread_cond_signal(&eng->pf_cv_req);
    pthread_mutex_unlock(&eng->pf_mu);
    pthread_join(eng->pf_thread, NULL);
    pthread_cond_destroy(&eng->pf_cv_req);
    pthread_cond_destroy(&eng->pf_cv_done);
    pthread_mutex_destroy(&eng->pf_mu);
    free(eng->pf_buf);
    if (eng->fd >= 0) close(eng->fd);
    free(eng);
}

int q4_engram_fetch_sync(
    q4_engram_t *eng,
    int32_t tok_cur,
    int32_t tok_prev1,
    int32_t tok_prev2,
    float *out_emb) {
    uint32_t rows[Q4_MAX_PLE_HEADS];
    q4_engram_hash_rows(&eng->hp, tok_cur, tok_prev1, tok_prev2, rows);
    double t0 = now_us();
    for (uint32_t h = 0; h < eng->hp.ple_n_heads; h++) {
        if (read_single_row(eng, rows[h], out_emb + h * eng->hdr.row_dim) != 0) {
            return -1;
        }
    }
    eng->total_wait_us += (now_us() - t0);
    eng->total_reads += eng->hp.ple_n_heads;
    return 0;
}

void q4_engram_prefetch_async(
    q4_engram_t *eng,
    int32_t tok_cur,
    int32_t tok_prev1,
    int32_t tok_prev2) {
    uint32_t rows[Q4_MAX_PLE_HEADS];
    q4_engram_hash_rows(&eng->hp, tok_cur, tok_prev1, tok_prev2, rows);
    pthread_mutex_lock(&eng->pf_mu);
    eng->pf_n_tokens = 1;
    memcpy(eng->pf_rows, rows, eng->hp.ple_n_heads * sizeof(uint32_t));
    eng->pf_done = 0;
    eng->pf_has_req = 1;
    pthread_cond_signal(&eng->pf_cv_req);
    pthread_mutex_unlock(&eng->pf_mu);
}

int q4_engram_prefetch_wait(q4_engram_t *eng, float *out_emb) {
    double t0 = now_us();
    pthread_mutex_lock(&eng->pf_mu);
    while (!eng->pf_done) {
        pthread_cond_wait(&eng->pf_cv_done, &eng->pf_mu);
    }
    int err = eng->pf_err;
    memcpy(out_emb, eng->pf_buf, (size_t)eng->pf_n_tokens * eng->hp.ple_n_heads * eng->hdr.row_dim * sizeof(float));
    pthread_mutex_unlock(&eng->pf_mu);
    eng->total_wait_us += (now_us() - t0);
    return err;
}

void q4_engram_prefetch_batch_async(
    q4_engram_t *eng,
    const int32_t *tokens,
    int n_tokens,
    int32_t prev1_before_batch,
    int32_t prev2_before_batch) {
    if (!eng || n_tokens <= 0 || n_tokens > Q4_ENGRAM_MAX_ASYNC_BATCH) return;
    uint32_t rows[Q4_ENGRAM_MAX_ASYNC_BATCH * Q4_MAX_PLE_HEADS];
    const uint32_t n_heads = eng->hp.ple_n_heads;
    for (int i = 0; i < n_tokens; i++) {
        int32_t p1 = (i >= 1) ? tokens[i - 1] : prev1_before_batch;
        int32_t p2 = (i >= 2) ? tokens[i - 2] : ((i == 1) ? prev1_before_batch : prev2_before_batch);
        q4_engram_hash_rows(&eng->hp, tokens[i], p1, p2, rows + (size_t)i * n_heads);
    }
    pthread_mutex_lock(&eng->pf_mu);
    eng->pf_n_tokens = n_tokens;
    memcpy(eng->pf_rows, rows, (size_t)n_tokens * n_heads * sizeof(uint32_t));
    eng->pf_done = 0;
    eng->pf_has_req = 1;
    pthread_cond_signal(&eng->pf_cv_req);
    pthread_mutex_unlock(&eng->pf_mu);
}

int q4_engram_prefetch_batch_wait(q4_engram_t *eng, float *out_embs) {
    return q4_engram_prefetch_wait(eng, out_embs);
}

/* Batch prefill reader: deduplicate + sort row IDs, read in parallel with 8 I/O threads */
typedef struct {
    uint32_t row_id;
    uint32_t slot; /* i * ple_n_heads + h */
} q4_row_req_t;

static int cmp_row_req(const void *a, const void *b) {
    uint32_t ra = ((const q4_row_req_t *)a)->row_id;
    uint32_t rb = ((const q4_row_req_t *)b)->row_id;
    return (ra > rb) - (ra < rb);
}

typedef struct {
    const q4_engram_t  *eng;
    const uint32_t     *uniq_rows;
    float              *uniq_out;
    size_t              n_uniq;
    atomic_size_t       next_idx;
} q4_batch_io_t;

static void *batch_io_worker(void *arg) {
    q4_batch_io_t *b = (q4_batch_io_t *)arg;
    const uint32_t dim = b->eng->hdr.row_dim;
    for (;;) {
        size_t idx = atomic_fetch_add_explicit(&b->next_idx, 1, memory_order_relaxed);
        if (idx >= b->n_uniq) break;
        read_single_row(b->eng, b->uniq_rows[idx], b->uniq_out + idx * dim);
    }
    return NULL;
}

int q4_engram_fetch_batch(
    q4_engram_t *eng,
    const int32_t *tokens,
    int n_tokens,
    int32_t prev1_before_batch,
    int32_t prev2_before_batch,
    float *out_embs) {
    if (n_tokens <= 0) return 0;
    if (n_tokens == 1) {
        return q4_engram_fetch_sync(eng, tokens[0], prev1_before_batch, prev2_before_batch, out_embs);
    }
    double t0 = now_us();
    const uint32_t n_heads = eng->hp.ple_n_heads;
    const uint32_t dim     = eng->hdr.row_dim;
    const size_t   total   = (size_t)n_tokens * n_heads;

    q4_row_req_t *reqs = (q4_row_req_t *)malloc(total * sizeof(q4_row_req_t));
    uint32_t     *uniq = (uint32_t *)malloc(total * sizeof(uint32_t));
    if (!reqs || !uniq) { free(reqs); free(uniq); return -1; }

    for (int i = 0; i < n_tokens; i++) {
        int32_t p1 = (i >= 1) ? tokens[i - 1] : prev1_before_batch;
        int32_t p2 = (i >= 2) ? tokens[i - 2] : ((i == 1) ? prev1_before_batch : prev2_before_batch);
        uint32_t rows[Q4_MAX_PLE_HEADS];
        q4_engram_hash_rows(&eng->hp, tokens[i], p1, p2, rows);
        for (uint32_t h = 0; h < n_heads; h++) {
            reqs[(size_t)i * n_heads + h].row_id = rows[h];
            reqs[(size_t)i * n_heads + h].slot   = (uint32_t)((size_t)i * n_heads + h);
        }
    }

    qsort(reqs, total, sizeof(q4_row_req_t), cmp_row_req);

    /* Deduplicate sorted row IDs */
    size_t n_uniq = 0;
    for (size_t i = 0; i < total; i++) {
        if (i == 0 || reqs[i].row_id != reqs[i - 1].row_id) {
            uniq[n_uniq++] = reqs[i].row_id;
        }
    }

    float *uniq_out = (float *)malloc(n_uniq * dim * sizeof(float));
    if (!uniq_out) { free(reqs); free(uniq); return -1; }

    q4_batch_io_t bio = {
        .eng       = eng,
        .uniq_rows = uniq,
        .uniq_out  = uniq_out,
        .n_uniq    = n_uniq,
    };
    atomic_init(&bio.next_idx, 0);

    int n_io_threads = (n_uniq >= 64) ? 8 : 4;
    pthread_t th[8];
    for (int t = 0; t < n_io_threads; t++) pthread_create(&th[t], NULL, batch_io_worker, &bio);
    for (int t = 0; t < n_io_threads; t++) pthread_join(th[t], NULL);

    /* Scatter deduplicated rows back to each token's embedding slot */
    size_t u = 0;
    for (size_t i = 0; i < total; i++) {
        if (i > 0 && reqs[i].row_id != reqs[i - 1].row_id) u++;
        memcpy(out_embs + (size_t)reqs[i].slot * dim, uniq_out + u * dim, dim * sizeof(float));
    }

    eng->total_wait_us += (now_us() - t0);
    eng->total_reads += n_uniq;
    free(uniq_out);
    free(uniq);
    free(reqs);
    return 0;
}

double q4_engram_wait_ms(const q4_engram_t *eng) {
    return eng ? eng->total_wait_us * 1e-3 : 0.0;
}

uint64_t q4_engram_reads_count(const q4_engram_t *eng) {
    return eng ? eng->total_reads : 0;
}
