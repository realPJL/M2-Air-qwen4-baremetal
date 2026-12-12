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
void       q4_pool_destroy(q4_pool_t *pool);
int        q4_pool_nthreads(const q4_pool_t *pool);

/* Dispatch fn across all n_threads (calling thread acts as tid 0) and wait until all finish */
void       q4_pool_run(q4_pool_t *pool, q4_task_fn fn, void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* Q4_THREAD_H */
