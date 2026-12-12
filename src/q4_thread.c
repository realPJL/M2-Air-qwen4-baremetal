#include "q4_thread.h"
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#include <stdatomic.h>
#include <stdlib.h>
#include <sched.h>

/*
 * Ultra-low-latency pthread pool for Apple Silicon (4 P-Cores on M2).
 * Uses atomic generation counters + short ARM64 yield spin before falling back
 * to pthread_cond_wait when idle, avoiding 5-10 ms/token OS wakeup overhead
 * across ~100 sync points per token while keeping idle CPU usage at 0%.
 */

#define Q4_MAX_THREADS 16
#define Q4_SPIN_ITERS  40000

struct q4_pool {
    int n_threads;
    pthread_t threads[Q4_MAX_THREADS];

    /* Cache-line separated atomic dispatch state (128B on Apple M2) */
    _Alignas(128) _Atomic uint64_t gen;
    _Alignas(128) atomic_int      remaining;
    _Alignas(128) atomic_int      shutdown;
    _Alignas(128) atomic_int      sleeping;

    q4_task_fn fn;
    void      *ctx;

    pthread_mutex_t mu;
    pthread_cond_t  cv;
};

typedef struct {
    q4_pool_t *pool;
    int        tid;
} q4_worker_arg_t;

static inline void cpu_yield(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    sched_yield();
#endif
}

static void *worker_main(void *arg) {
    q4_worker_arg_t wa = *(q4_worker_arg_t *)arg;
    free(arg);

#ifdef __APPLE__
    /* Hint macOS XNU scheduler to keep worker threads on high-clock Apple Silicon P-Cores */
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

    q4_pool_t *p = wa.pool;
    int tid = wa.tid;
    uint64_t seen_gen = 0;

    for (;;) {
        uint64_t cur_gen = atomic_load_explicit(&p->gen, memory_order_acquire);
        if (cur_gen == seen_gen) {
            int spun = 0;
            while ((cur_gen = atomic_load_explicit(&p->gen, memory_order_acquire)) == seen_gen) {
                if (atomic_load_explicit(&p->shutdown, memory_order_relaxed)) {
                    return NULL;
                }
                if (++spun >= Q4_SPIN_ITERS) {
                    pthread_mutex_lock(&p->mu);
                    atomic_fetch_add_explicit(&p->sleeping, 1, memory_order_seq_cst);
                    while ((cur_gen = atomic_load_explicit(&p->gen, memory_order_seq_cst)) == seen_gen &&
                           !atomic_load_explicit(&p->shutdown, memory_order_seq_cst)) {
                        pthread_cond_wait(&p->cv, &p->mu);
                    }
                    atomic_fetch_sub_explicit(&p->sleeping, 1, memory_order_seq_cst);
                    pthread_mutex_unlock(&p->mu);
                    break;
                }
                cpu_yield();
            }
        }
        if (atomic_load_explicit(&p->shutdown, memory_order_acquire)) {
            return NULL;
        }
        seen_gen = cur_gen;

        q4_task_fn fn = p->fn;
        void *ctx = p->ctx;
        if (fn) {
            fn(tid, p->n_threads, ctx);
        }
        atomic_fetch_sub_explicit(&p->remaining, 1, memory_order_release);
    }
}

q4_pool_t *q4_pool_create(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > Q4_MAX_THREADS) n_threads = Q4_MAX_THREADS;

#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

    q4_pool_t *p = NULL;
    if (posix_memalign((void **)&p, 128, sizeof(q4_pool_t)) != 0 || !p) {
        return NULL;
    }
    p->n_threads = n_threads;
    atomic_init(&p->gen, 0);
    atomic_init(&p->remaining, 0);
    atomic_init(&p->shutdown, 0);
    atomic_init(&p->sleeping, 0);
    p->fn = NULL;
    p->ctx = NULL;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);

    for (int i = 1; i < n_threads; i++) {
        q4_worker_arg_t *wa = (q4_worker_arg_t *)malloc(sizeof(q4_worker_arg_t));
        wa->pool = p;
        wa->tid = i;
        pthread_create(&p->threads[i], NULL, worker_main, wa);
    }
    return p;
}

void q4_pool_destroy(q4_pool_t *p) {
    if (!p) return;
    atomic_store_explicit(&p->shutdown, 1, memory_order_release);
    pthread_mutex_lock(&p->mu);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int i = 1; i < p->n_threads; i++) {
        pthread_join(p->threads[i], NULL);
    }
    pthread_cond_destroy(&p->cv);
    pthread_mutex_destroy(&p->mu);
    free(p);
}

int q4_pool_nthreads(const q4_pool_t *p) {
    return p ? p->n_threads : 1;
}

void q4_pool_run(q4_pool_t *p, q4_task_fn fn, void *ctx) {
    if (!p || p->n_threads <= 1) {
        fn(0, 1, ctx);
        return;
    }
    p->fn = fn;
    p->ctx = ctx;
    atomic_store_explicit(&p->remaining, p->n_threads - 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_seq_cst);

    if (atomic_load_explicit(&p->sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
    }

    /* Calling thread executes slice 0 */
    fn(0, p->n_threads, ctx);

    /* Spin-wait for remaining worker threads (with safety re-wake if any worker went to sleep) */
    int wait_spins = 0;
    while (atomic_load_explicit(&p->remaining, memory_order_acquire) > 0) {
        if ((++wait_spins & 0xFFFF) == 0 && atomic_load_explicit(&p->sleeping, memory_order_seq_cst) > 0) {
            pthread_mutex_lock(&p->mu);
            pthread_cond_broadcast(&p->cv);
            pthread_mutex_unlock(&p->mu);
        }
        cpu_yield();
    }
}
