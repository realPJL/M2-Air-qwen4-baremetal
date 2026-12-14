#ifndef Q4_THREAD_H
#define Q4_THREAD_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_pool q4_pool_t;

/* Callback executed by worker threads: tid in [0, n_threads) */
typedef void (*q4_task_fn)(int tid, int n_threads, void *ctx);

/* Create a P-Core-tuned pthread pool (default 4 threads on Apple M2) with lock-free spin barrier */
q4_pool_t *q4_pool_create(int n_threads);

/* Create a phase-aware hybrid pthread pool:
 *  - tid 0..n_primary-1: always-active P-Core cluster (used for low-latency Decode & Prefill)
 *  - tid n_primary..n_max-1: E-Core helper cluster kept on a separate condvar/cache-line so they
 *    sleep at 0% CPU with zero cross-cluster cache bounce during Decode, and wake up for Prefill! */
q4_pool_t *q4_pool_create_hybrid(int n_primary, int n_max);

void       q4_pool_destroy(q4_pool_t *pool);
void       q4_pool_set_active(q4_pool_t *pool, int n_active);
int        q4_pool_nthreads(const q4_pool_t *pool);
int        q4_pool_max_threads(const q4_pool_t *pool);

/* Dispatch fn across all currently active threads (calling thread acts as tid 0) and wait until done */
void       q4_pool_run(q4_pool_t *pool, q4_task_fn fn, void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* Q4_THREAD_H */
