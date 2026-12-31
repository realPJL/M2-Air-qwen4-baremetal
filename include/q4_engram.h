#ifndef Q4_ENGRAM_H
#define Q4_ENGRAM_H

#include "q4_format.h"
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_engram q4_engram_t;

/* Compute the exact Qwen4-Exp PLE row indices (ple_n_heads = 16) for a token and its predecessors.
 * tok_cur = token at t, tok_prev1 = token at t-1 (or -1), tok_prev2 = token at t-2 (or -1).
 */
void q4_engram_hash_rows(
    const q4_hparams_t *hp,
    int32_t tok_cur,
    int32_t tok_prev1,
    int32_t tok_prev2,
    uint32_t *out_rows);

/* Open model.engram with F_NOCACHE (no page-cache pollution) + background prefetch thread */
q4_engram_t *q4_engram_open(const char *path, const q4_hparams_t *hp);
void         q4_engram_close(q4_engram_t *eng);

/* Synchronous single-token fetch: reads ple_n_heads rows via 4KB-aligned pread() & dequantizes to out_emb[hidden_size] */
int q4_engram_fetch_sync(
    q4_engram_t *eng,
    int32_t tok_cur,
    int32_t tok_prev1,
    int32_t tok_prev2,
    float *out_emb);

/* Kick off async SSD prefetch before Layer 0 so Engram I/O overlaps with Layer 0 compute */
void q4_engram_prefetch_async(
    q4_engram_t *eng,
    int32_t tok_cur,
    int32_t tok_prev1,
    int32_t tok_prev2);

/* Wait for async prefetch and copy dequantized embedding into out_emb[hidden_size] */
int q4_engram_prefetch_wait(q4_engram_t *eng, float *out_emb);

/* Async batch prefetch for speculative verification (1 <= B <= 4) on the persistent background thread
 * (zero pthread_create / zero malloc; overlaps SSD I/O with Layer 0 compute!) */
void q4_engram_prefetch_batch_async(
    q4_engram_t *eng,
    const int32_t *tokens,
    int n_tokens,
    int32_t prev1_before_batch,
    int32_t prev2_before_batch);
int q4_engram_prefetch_batch_wait(q4_engram_t *eng, float *out_embs);

/* Batch prefill fetch: deduplicates & offset-sorts rows across n_tokens and reads in parallel */
int q4_engram_fetch_batch(
    q4_engram_t *eng,
    const int32_t *tokens,
    int n_tokens,
    int32_t prev1_before_batch,
    int32_t prev2_before_batch,
    float *out_embs);

/* Cumulative SSD I/O timing stats (microseconds) */
double q4_engram_wait_ms(const q4_engram_t *eng);
uint64_t q4_engram_reads_count(const q4_engram_t *eng);

#ifdef __cplusplus
}
#endif

#endif /* Q4_ENGRAM_H */
