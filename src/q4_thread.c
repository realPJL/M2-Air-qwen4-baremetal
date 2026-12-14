#include "q4_thread.h"
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#include <stdatomic.h>
#include <stdlib.h>
#include <sched.h>

/*
 * Ultra-low-latency phase-aware pthread pool for Apple Silicon (P-Cores + E-Cores).
 *
 * Uses TWO cache-line-separated wakeup channels (128B aligned for Apple Silicon):
 *  - Primary channel (tid 1..n_primary-1): stays hot in the P-Core cluster (shared L2)
 *    during latency-sensitive Decode (~350 short barriers/token).
 *  - Secondary channel (tid n_primary..n_max-1): E-Core helpers woken ONLY when
 *    active_threads > n_primary (e.g. compute-bound Batched Prefill). During Decode
 *    they sleep on their own condvar with 0% CPU and zero cross-cluster cache snooping.
 */

#define Q4_MAX_THREADS    16
#define Q4_SPIN_ITERS_PRI 40000
#define Q4_SPIN_ITERS_SEC 8000

struct q4_pool {
    int n_primary;
    int n_max;
    int active_threads;
    pthread_t threads[Q4_MAX_THREADS];

    /* Primary (P-Core) wakeup channel — untouched by sleeping E-Core helpers */
    _Alignas(128) _Atomic uint64_t gen_pri;
    atomic_int                     sleeping_pri;
    pthread_mutex_t                mu_pri;
    pthread_cond_t                 cv_pri;

    /* Secondary (E-Core helper) wakeup channel — untouched during Decode */
    _Alignas(128) _Atomic uint64_t gen_sec;
    atomic_int                     sleeping_sec;
    pthread_mutex_t                mu_sec;
    pthread_cond_t                 cv_sec;

    /* Shared dispatch state */
    _Alignas(128) atomic_int       remaining;
    _Alignas(128) atomic_int       shutdown;
    q4_task_fn                     fn;
    void                          *ctx;
    int                            dispatch_n;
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
    /* High QoS lets macOS XNU place primary threads on P-Cores and overflow helpers cleanly onto E-Cores */
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

    q4_pool_t *p = wa.pool;
    const int tid = wa.tid;
    const int is_sec = (tid >= p->n_primary);
    const int spin_limit = is_sec ? Q4_SPIN_ITERS_SEC : Q4_SPIN_ITERS_PRI;

    _Atomic uint64_t *my_gen   = is_sec ? &p->gen_sec      : &p->gen_pri;
    atomic_int       *my_sleep = is_sec ? &p->sleeping_sec : &p->sleeping_pri;
    pthread_mutex_t  *my_mu    = is_sec ? &p->mu_sec       : &p->mu_pri;
    pthread_cond_t   *my_cv    = is_sec ? &p->cv_sec       : &p->cv_pri;

    uint64_t seen_gen = 0;

    for (;;) {
        uint64_t cur_gen = atomic_load_explicit(my_gen, memory_order_acquire);
        if (cur_gen == seen_gen) {
            int spun = 0;
            while ((cur_gen = atomic_load_explicit(my_gen, memory_order_acquire)) == seen_gen) {
                if (atomic_load_explicit(&p->shutdown, memory_order_relaxed)) {
                    return NULL;
                }
                if (++spun >= spin_limit) {
                    pthread_mutex_lock(my_mu);
                    atomic_fetch_add_explicit(my_sleep, 1, memory_order_seq_cst);
                    while ((cur_gen = atomic_load_explicit(my_gen, memory_order_seq_cst)) == seen_gen &&
                           !atomic_load_explicit(&p->shutdown, memory_order_seq_cst)) {
                        pthread_cond_wait(my_cv, my_mu);
                    }
                    atomic_fetch_sub_explicit(my_sleep, 1, memory_order_seq_cst);
                    pthread_mutex_unlock(my_mu);
                    break;
                }
                cpu_yield();
            }
        }
        if (atomic_load_explicit(&p->shutdown, memory_order_acquire)) {
            return NULL;
        }
        seen_gen = cur_gen;

        const int dn = p->dispatch_n;
        if (tid < dn) {
            q4_task_fn fn = p->fn;
            void *ctx = p->ctx;
            if (fn) {
                fn(tid, dn, ctx);
            }
            atomic_fetch_sub_explicit(&p->remaining, 1, memory_order_release);
        }
    }
}

q4_pool_t *q4_pool_create_hybrid(int n_primary, int n_max) {
    if (n_primary < 1) n_primary = 1;
    if (n_primary > Q4_MAX_THREADS) n_primary = Q4_MAX_THREADS;
    if (n_max < n_primary) n_max = n_primary;
    if (n_max > Q4_MAX_THREADS) n_max = Q4_MAX_THREADS;

#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

    q4_pool_t *p = NULL;
    if (posix_memalign((void **)&p, 128, sizeof(q4_pool_t)) != 0 || !p) {
        return NULL;
    }
    p->n_primary      = n_primary;
    p->n_max          = n_max;
    p->active_threads = n_primary;
    p->dispatch_n     = n_primary;

    atomic_init(&p->gen_pri, 0);
    atomic_init(&p->sleeping_pri, 0);
    pthread_mutex_init(&p->mu_pri, NULL);
    pthread_cond_init(&p->cv_pri, NULL);

    atomic_init(&p->gen_sec, 0);
    atomic_init(&p->sleeping_sec, 0);
    pthread_mutex_init(&p->mu_sec, NULL);
    pthread_cond_init(&p->cv_sec, NULL);

    atomic_init(&p->remaining, 0);
    atomic_init(&p->shutdown, 0);
    p->fn = NULL;
    p->ctx = NULL;

    for (int i = 1; i < n_max; i++) {
        q4_worker_arg_t *wa = (q4_worker_arg_t *)malloc(sizeof(q4_worker_arg_t));
        wa->pool = p;
        wa->tid = i;
        pthread_create(&p->threads[i], NULL, worker_main, wa);
    }
    return p;
}

q4_pool_t *q4_pool_create(int n_threads) {
    return q4_pool_create_hybrid(n_threads, n_threads);
}

void q4_pool_destroy(q4_pool_t *p) {
    if (!p) return;
    atomic_store_explicit(&p->shutdown, 1, memory_order_release);

    pthread_mutex_lock(&p->mu_pri);
    pthread_cond_broadcast(&p->cv_pri);
    pthread_mutex_unlock(&p->mu_pri);

    pthread_mutex_lock(&p->mu_sec);
    pthread_cond_broadcast(&p->cv_sec);
    pthread_mutex_unlock(&p->mu_sec);

    for (int i = 1; i < p->n_max; i++) {
        pthread_join(p->threads[i], NULL);
    }
    pthread_cond_destroy(&p->cv_pri);
    pthread_mutex_destroy(&p->mu_pri);
    pthread_cond_destroy(&p->cv_sec);
    pthread_mutex_destroy(&p->mu_sec);
    free(p);
}

void q4_pool_set_active(q4_pool_t *p, int n_active) {
    if (!p) return;
    if (n_active < 1) n_active = 1;
    if (n_active > p->n_max) n_active = p->n_max;
    p->active_threads = n_active;
}

int q4_pool_nthreads(const q4_pool_t *p) {
    return p ? p->active_threads : 1;
}

int q4_pool_max_threads(const q4_pool_t *p) {
    return p ? p->n_max : 1;
}

void q4_pool_run(q4_pool_t *p, q4_task_fn fn, void *ctx) {
    if (!p || p->active_threads <= 1) {
        fn(0, 1, ctx);
        return;
    }
    const int n_act = p->active_threads;
    const int use_sec = (n_act > p->n_primary);

    p->fn = fn;
    p->ctx = ctx;
    p->dispatch_n = n_act;
    atomic_store_explicit(&p->remaining, n_act - 1, memory_order_relaxed);

    /* Wake Primary (P-Core) workers */
    atomic_fetch_add_explicit(&p->gen_pri, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&p->sleeping_pri, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&p->mu_pri);
        pthread_cond_broadcast(&p->cv_pri);
        pthread_mutex_unlock(&p->mu_pri);
    }

    /* Wake Secondary (E-Core helper) workers ONLY when active_threads > n_primary */
    if (use_sec) {
        atomic_fetch_add_explicit(&p->gen_sec, 1, memory_order_seq_cst);
        if (atomic_load_explicit(&p->sleeping_sec, memory_order_seq_cst) > 0) {
            pthread_mutex_lock(&p->mu_sec);
            pthread_cond_broadcast(&p->cv_sec);
            pthread_mutex_unlock(&p->mu_sec);
        }
    }

    /* Calling thread executes slice 0 */
    fn(0, n_act, ctx);

    /* Spin-wait for active workers (with safety re-wake if a worker raced into sleep) */
    int wait_spins = 0;
    while (atomic_load_explicit(&p->remaining, memory_order_acquire) > 0) {
        if ((++wait_spins & 0xFFFF) == 0) {
            if (atomic_load_explicit(&p->sleeping_pri, memory_order_seq_cst) > 0) {
                pthread_mutex_lock(&p->mu_pri);
                pthread_cond_broadcast(&p->cv_pri);
                pthread_mutex_unlock(&p->mu_pri);
            }
            if (use_sec && atomic_load_explicit(&p->sleeping_sec, memory_order_seq_cst) > 0) {
                pthread_mutex_lock(&p->mu_sec);
                pthread_cond_broadcast(&p->cv_sec);
                pthread_mutex_unlock(&p->mu_sec);
            }
        }
        cpu_yield();
    }
}
