#include "q4_model.h"

#include <mach/mach.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#include <time.h>

static int detect_auto_prefill_threads(int decode_threads) {
#ifdef __APPLE__
    int p_cores = 0, e_cores = 0;
    size_t sz = sizeof(int);
    sysctlbyname("hw.perflevel0.physicalcpu", &p_cores, &sz, NULL, 0);
    sz = sizeof(int);
    sysctlbyname("hw.perflevel1.physicalcpu", &e_cores, &sz, NULL, 0);
    if (p_cores > 0 && e_cores > 0) {
        /* Use all P-Cores + E-Cores for compute-bound Batched Prefill (e.g. 4P+4E = 8 on M2 Air) */
        int pf = p_cores + e_cores;
        if (pf > 16) pf = 16;
        return (pf > decode_threads) ? pf : decode_threads;
    }
#endif
    return decode_threads;
}

static volatile sig_atomic_t g_stop_gen = 0;

static void handle_stop_signal(int sig) {
    (void)sig;
    g_stop_gen = 1;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    double cpu_sec;
    long   majflt;
    long   minflt;
} proc_rusage_t;

static proc_rusage_t process_rusage(void) {
    proc_rusage_t r = { 0.0, 0, 0 };
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        r.cpu_sec = (double)ru.ru_utime.tv_sec + (double)ru.ru_utime.tv_usec * 1e-6 +
                    (double)ru.ru_stime.tv_sec + (double)ru.ru_stime.tv_usec * 1e-6;
        r.majflt = ru.ru_majflt;
        r.minflt = ru.ru_minflt;
    }
    return r;
}

static double process_cpu_sec(void) {
    return process_rusage().cpu_sec;
}

static double current_rss_gib(void) {
    struct mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (double)info.resident_size / (1024.0 * 1024.0 * 1024.0);
    }
    return 0.0;
}

/* Write a JSON-escaped string (with surrounding quotes) to stdout */
static void print_json_str(const char *s, int len) {
    putchar('"');
    for (int i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  fputs("\\\"", stdout); break;
            case '\\': fputs("\\\\", stdout); break;
            case '\b': fputs("\\b", stdout);  break;
            case '\f': fputs("\\f", stdout);  break;
            case '\n': fputs("\\n", stdout);  break;
            case '\r': fputs("\\r", stdout);  break;
            case '\t': fputs("\\t", stdout);  break;
            default:
                if (c < 0x20) {
                    printf("\\u%04x", (unsigned)c);
                } else {
                    putchar((int)c);
                }
                break;
        }
    }
    putchar('"');
}

/* Return number of leading bytes in buf[0..len) that form complete UTF-8 sequences */
static int utf8_complete_prefix(const char *buf, int len) {
    int i = 0;
    while (i < len) {
        unsigned char c = (unsigned char)buf[i];
        int need = 1;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { i++; continue; } /* invalid lead byte: flush it */
        if (i + need > len) break;
        i += need;
    }
    return i;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --model <model.q4bin> --engram <model.engram> [options]\n"
        "Options:\n"
        "  -p <prompt>     User prompt (wrapped in Qwen ChatML unless --raw)\n"
        "  --raw           Send prompt verbatim without ChatML template\n"
        "  --chat          Interactive multi-turn chat loop\n"
        "  --serve         Persistent JSON-lines stdio mode for Dashboard UI\n"
        "  -n <tokens>     Max tokens to generate (default: 512)\n"
        "  --ctx <size>    Max KV cache context length (default: 8192)\n"
        "  -t <threads>            Decode worker threads (default: 4 for Apple Silicon P-Cores)\n"
        "  --prefill-threads <n>   Batched prefill threads (default: 0 = auto hybrid P+E cores)\n"
        "  --temp <f>      Temperature (default: 0.7; 0 = greedy)\n"
        "  --top-k <k>     Top-K (default: 20)\n"
        "  --top-p <p>     Top-P (default: 0.95)\n"
        "  --seed <u64>       RNG seed (default: 42)\n"
        "  --no-think         Disable Qwen4 thinking block (prefill empty <think>)\n"
        "  --pin-non-experts       Pin ~1.66 GiB always-active non-expert weights in anonymous RAM\n"
        "  --pin-experts-gb <f>    Pin up to <f> GiB of 3D routed-expert layers (0..K-1) in RAM (default: 0)\n"
        "  --no-expert-prefetch    Disable post-router MADV_WILLNEED expert prefetching\n"
        "  --no-madv-random        Disable MADV_RANDOM on 3D routed-expert tensors\n"
        "  --mtp <model.mtp>       Enable native blk.40 Multi-Token Prediction speculative decoding\n"
        "  --mtp-drafts <1|2|3|auto> Speculative drafts per cycle (default: 1; 'auto' = confidence-gated 1D<->3D)\n"
        "  --mtp-vocab <N>         Draft lm_head prefix scan limit (default: 98304; 0 = full vocab, 100%% lossless)\n"
        "  --exp-min-hits <N>      Min expert hits before Fill-Once RAM admission (default: 3)\n",
        prog);
}

/* Speculative decode cycle state (shared between CLI run_generation and Dashboard run_serve_loop) */
typedef struct {
    float   *sync_h;        /* [Q4_MTP_MAX_BATCH * hc_dim] */
    float   *chain_h;       /* [hc_dim] */
    int32_t  sync_tok[Q4_MTP_MAX_BATCH];
    int      n_sync;
    int32_t  cur_tok;
    int      max_drafts;
} mtp_loop_t;

static int mtp_loop_init(const q4_model_t *m, mtp_loop_t *st, int max_drafts, int32_t first_tok) {
    const size_t hc_dim = (size_t)m->hp.hc_count * m->hp.hidden_size;
    memset(st, 0, sizeof(*st));
    st->sync_h  = (float *)malloc((size_t)Q4_MTP_MAX_BATCH * hc_dim * sizeof(float));
    st->chain_h = (float *)malloc(hc_dim * sizeof(float));
    if (!st->sync_h || !st->chain_h) {
        free(st->sync_h); free(st->chain_h);
        st->sync_h = st->chain_h = NULL;
        return -1;
    }
    memcpy(st->sync_h, m->mtp->prev_h, hc_dim * sizeof(float));
    st->sync_tok[0] = first_tok;
    st->n_sync      = 1;
    st->cur_tok     = first_tok;
    st->max_drafts  = max_drafts;
    return 0;
}

static void mtp_loop_finish(q4_model_t *m, mtp_loop_t *st) {
    /* Sync any committed-in-trunk pairs that haven't been flushed to blk.40 KV yet (for multi-turn!) */
    if (m && m->mtp && st->n_sync > 1 && m->mtp->pos + (st->n_sync - 1) <= m->max_ctx) {
        q4_mtp_forward_batch(m, st->sync_h, st->sync_tok, st->n_sync - 1, 0);
        st->n_sync = 0;
    }
    free(st->sync_h);
    free(st->chain_h);
    st->sync_h = st->chain_h = NULL;
}

static int mtp_spec_cycle(
    q4_model_t *m, mtp_loop_t *st, q4_sampler_t *sampler,
    const int32_t *hist, int hist_len, int rem_tokens,
    int32_t *out_toks, int *out_n, int *out_hit_eos) {
    const int V = (int)m->hp.vocab_size;
    const size_t hc_dim = (size_t)m->hp.hc_count * m->hp.hidden_size;
    const int32_t eos = (int32_t)m->hp.eos_token_id;
    const int32_t eot = (int32_t)m->hp.eot_token_id;

    *out_n = 0;
    *out_hit_eos = 0;
    if (rem_tokens <= 0 || m->pos >= m->max_ctx) return -1;

    int K_eff = st->max_drafts;
    if (K_eff > rem_tokens - 1) K_eff = rem_tokens - 1;
    int max_k_ctx = m->max_ctx - m->pos - 1;
    if (K_eff > max_k_ctx) K_eff = max_k_ctx;
    int max_k_mtp = m->max_ctx - m->mtp->pos - st->n_sync;
    if (K_eff > max_k_mtp) K_eff = max_k_mtp;
    if (K_eff < 0) K_eff = 0;

    /* Tail single-token step when only 1 token remains */
    if (K_eff == 0) {
        if (st->n_sync > 0 && m->mtp->pos + st->n_sync <= m->max_ctx) {
            q4_mtp_forward_batch(m, st->sync_h, st->sync_tok, st->n_sync, 0);
        }
        float *l = q4_forward_token(m, st->cur_tok, 1);
        if (!l) return -1;
        int32_t t = q4_sample(l, V, hist, hist_len, sampler);
        st->n_sync = 0;
        if (t == eos || t == eot) { *out_hit_eos = 1; return 0; }
        out_toks[0] = t;
        *out_n = 1;
        memcpy(st->sync_h, m->mtp->prev_h, hc_dim * sizeof(float));
        st->sync_tok[0] = t;
        st->n_sync = 1;
        st->cur_tok = t;
        return 0;
    }

    /* 1. Sync exact trunk pairs + draft token 1 in ONE batched blk.40 pass */
    float *d1_logits = q4_mtp_forward_batch(m, st->sync_h, st->sync_tok, st->n_sync, 1);
    if (!d1_logits) return -1;
    int mtp_committed_pos = m->mtp->pos;

    /* Copy last 64 history tokens into scratch for exact repeat_penalty across drafts */
    int32_t tmp_hist[80];
    int base_len = (hist_len > 64) ? 64 : hist_len;
    if (base_len > 0) memcpy(tmp_hist, hist + (hist_len - base_len), (size_t)base_len * sizeof(int32_t));
    int tmp_len = base_len;

    int32_t draft_toks[Q4_MTP_MAX_DRAFTS];
    int32_t q_ids[Q4_MTP_MAX_DRAFTS][128];
    float   q_probs[Q4_MTP_MAX_DRAFTS][128];
    int     q_k[Q4_MTP_MAX_DRAFTS];

    q_k[0] = q4_sample_dist(d1_logits, V, tmp_hist, tmp_len, sampler, q_ids[0], q_probs[0], 128, &draft_toks[0]);
    tmp_hist[tmp_len++] = draft_toks[0];

    /* Helper: fast exact top-1 probability of chosen draft token (only expf within 10.0 of max -> <0.02 ms!) */
    int adaptive = m->mtp->adaptive;
    int actual_K = 1;
    if (K_eff >= 2 && draft_toks[0] != eos && draft_toks[0] != eot) {
        int do_chain = 1;
        if (adaptive) {
            float mx = d1_logits[draft_toks[0]];
            int V_lim = (m->mtp->draft_vocab_active > 0 && m->mtp->draft_vocab_active < V) ? m->mtp->draft_vocab_active : V;
            float sum = 0.0f;
            float cut = mx - 10.0f;
            for (int i = 0; i < V_lim; i++) {
                float v = d1_logits[i];
                if (v > cut) sum += expf(v - mx);
            }
            for (int e = 0; e < m->mtp->n_extra_vocab; e++) {
                int32_t id = m->mtp->extra_vocab_ids[e];
                if (id >= V_lim && id < V && d1_logits[id] > cut) sum += expf(d1_logits[id] - mx);
            }
            float p0 = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            do_chain = (p0 >= 0.92f);
        }
        /* 2. Chained drafts 2..K_eff (confidence-gated in adaptive mode, stop early on EOS) */
        for (int d = 1; d < K_eff && do_chain; d++) {
            if (draft_toks[d - 1] == eos || draft_toks[d - 1] == eot) break;
            memcpy(st->chain_h, m->mtp->draft_h, hc_dim * sizeof(float));
            float *dk_logits = q4_mtp_step(m, st->chain_h, draft_toks[d - 1], 1);
            if (!dk_logits) break;
            q_k[d] = q4_sample_dist(dk_logits, V, tmp_hist, tmp_len, sampler, q_ids[d], q_probs[d], 128, &draft_toks[d]);
            if (adaptive) {
                float mx = dk_logits[draft_toks[d]];
                int V_lim = (m->mtp->draft_vocab_active > 0 && m->mtp->draft_vocab_active < V) ? m->mtp->draft_vocab_active : V;
                float sum = 0.0f;
                float cut = mx - 10.0f;
                for (int i = 0; i < V_lim; i++) {
                    float v = dk_logits[i];
                    if (v > cut) sum += expf(v - mx);
                }
                for (int e = 0; e < m->mtp->n_extra_vocab; e++) {
                    int32_t id = m->mtp->extra_vocab_ids[e];
                    if (id >= V_lim && id < V && dk_logits[id] > cut) sum += expf(dk_logits[id] - mx);
                }
                float pd = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                if (pd < 0.84f) {
                    /* Draft d+1 not confident enough to justify wider B=3/B=4 verify: drop it! */
                    break;
                }
                tmp_hist[tmp_len++] = draft_toks[d];
                actual_K++;
                if (pd < 0.92f) break; /* Only chain Draft 3 (B=4) if Draft 2 is also >= 92% confident */
            } else {
                tmp_hist[tmp_len++] = draft_toks[d];
                actual_K++;
            }
        }
    }

    /* 3. Batched trunk verification of [cur_tok, draft_0, ..., draft_{actual_K-1}] */
    int     saved_pos = m->pos;
    int32_t saved_p1  = m->prev_tok1;
    int32_t v_toks[Q4_MTP_MAX_BATCH];
    v_toks[0] = st->cur_tok;
    for (int d = 0; d < actual_K; d++) v_toks[1 + d] = draft_toks[d];

    float *v_logits = q4_verify_batch(m, v_toks, 1 + actual_K);
    if (!v_logits) return -1;
    m->mtp->proposed += (uint64_t)actual_K;

    /* 4. Exact lossless acceptance (greedy or Leviathan et al. rejection sampling) */
    tmp_len = base_len;
    int n_acc = 0;
    int32_t bonus_tok = -1;
    int eos_on_draft = 0;
    int greedy = (!sampler || sampler->temperature <= 0.0f);

    for (int k = 0; k < actual_K; k++) {
        const float *Lk = v_logits + (size_t)k * V;
        if (greedy) {
            int32_t t_true = q4_sample(Lk, V, tmp_hist, tmp_len, sampler);
            if (t_true == draft_toks[k]) {
                if (t_true == eos || t_true == eot) { eos_on_draft = 1; break; }
                n_acc++;
                tmp_hist[tmp_len++] = t_true;
            } else {
                bonus_tok = t_true;
                break;
            }
        } else {
            int32_t p_ids[128];
            float   p_probs[128];
            int p_k = q4_sample_dist(Lk, V, tmp_hist, tmp_len, sampler, p_ids, p_probs, 128, NULL);
            float p_val = 0.0f, q_val = 0.0f;
            for (int i = 0; i < p_k; i++)    if (p_ids[i]    == draft_toks[k]) { p_val = p_probs[i];    break; }
            for (int i = 0; i < q_k[k]; i++) if (q_ids[k][i] == draft_toks[k]) { q_val = q_probs[k][i]; break; }
            float u = q4_sampler_rand_u01(sampler);
            if (q_val > 0.0f && u * q_val <= p_val) {
                if (draft_toks[k] == eos || draft_toks[k] == eot) { eos_on_draft = 1; break; }
                n_acc++;
                tmp_hist[tmp_len++] = draft_toks[k];
            } else {
                bonus_tok = q4_sample_residual(p_ids, p_probs, p_k, q_ids[k], q_probs[k], q_k[k], sampler);
                break;
            }
        }
    }
    m->mtp->accepted += (uint64_t)(n_acc + (eos_on_draft ? 1 : 0));

    if (!eos_on_draft && bonus_tok < 0 && n_acc == actual_K) {
        bonus_tok = q4_sample(v_logits + (size_t)actual_K * V, V, tmp_hist, tmp_len, sampler);
    }

    /* 5. Roll back trunk ONLY on rejection (or accepted EOS so EOS stays out of KV for multi-turn) */
    if (n_acc < actual_K) {
        int new_pos = saved_pos + n_acc + 1;
        int32_t new_p1 = v_toks[n_acc];
        int32_t new_p2 = (n_acc >= 1) ? v_toks[n_acc - 1] : saved_p1;
        q4_rollback_state(m, n_acc, new_pos, new_p1, new_p2);
    }

    /* 6. Rewind MTP KV-cache to exact committed pos and emit accepted + bonus tokens */
    m->mtp->pos = mtp_committed_pos;
    for (int j = 0; j < n_acc; j++) {
        out_toks[(*out_n)++] = draft_toks[j];
    }

    if (eos_on_draft || bonus_tok == eos || bonus_tok == eot) {
        *out_hit_eos = 1;
        if (n_acc > 0 && m->mtp->pos + n_acc <= m->max_ctx) {
            q4_mtp_forward_batch(m, m->mtp->verify_res_hc, draft_toks, n_acc, 0);
        }
        st->n_sync = 0;
        return 0;
    }

    out_toks[(*out_n)++] = bonus_tok;
    q4_mtp_track_token(m, bonus_tok);
    for (int j = 0; j < n_acc; j++) {
        q4_mtp_track_token(m, draft_toks[j]);
        memcpy(st->sync_h + (size_t)j * hc_dim, m->mtp->verify_res_hc + (size_t)j * hc_dim, hc_dim * sizeof(float));
        st->sync_tok[j] = draft_toks[j];
    }
    memcpy(st->sync_h + (size_t)n_acc * hc_dim, m->mtp->verify_res_hc + (size_t)n_acc * hc_dim, hc_dim * sizeof(float));
    st->sync_tok[n_acc] = bonus_tok;
    st->n_sync  = n_acc + 1;
    st->cur_tok = bonus_tok;
    return 0;
}

static void run_generation(
    q4_model_t *m,
    const char *formatted_prompt,
    int max_gen,
    q4_sampler_t *sampler,
    int32_t *hist,
    int *hist_len,
    int hist_cap) {
    int cap = m->max_ctx - m->pos;
    if (cap <= 0) {
        fprintf(stderr, "Error: context limit %d reached (use /compact or /reset).\n", m->max_ctx);
        return;
    }
    int32_t *prompt_ids = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    int n_prompt = prompt_ids ? q4_tok_encode(m->tok, formatted_prompt, prompt_ids, cap) : 0;
    if (n_prompt <= 0) {
        free(prompt_ids);
        fprintf(stderr, "Error: prompt encoded to 0 tokens.\n");
        return;
    }

    double eng_ms0 = q4_engram_wait_ms(m->engram);
    uint64_t eng_rd0 = q4_engram_reads_count(m->engram);
    uint64_t ec_hits0 = m->exp_cache_hits;
    uint64_t ec_tot0  = m->exp_cache_total;
    uint64_t mtp_acc0  = m->mtp ? m->mtp->accepted : 0;
    uint64_t mtp_prop0 = m->mtp ? m->mtp->proposed : 0;
    proc_rusage_t ru0 = process_rusage();

    fprintf(stderr, "Prefilling %d prompt tokens...\n", n_prompt);
    double t_pf0 = now_sec();
    float *logits = q4_prefill(m, prompt_ids, n_prompt);
    double t_pf = now_sec() - t_pf0;
    fprintf(stderr, "Prefill done in %.2fs (%.1f tok/s). Generating...\n", t_pf, t_pf > 0 ? n_prompt / t_pf : 0.0);

    for (int i = 0; i < n_prompt && *hist_len < hist_cap; i++) {
        hist[(*hist_len)++] = prompt_ids[i];
    }
    free(prompt_ids);

    double t_dec0 = now_sec();
    int generated = 0;
    char piece[256];

    if (m->mtp && logits && max_gen > 0) {
        int32_t first = q4_sample(logits, (int)m->hp.vocab_size, hist, *hist_len, sampler);
        if (first != (int32_t)m->hp.eos_token_id && first != (int32_t)m->hp.eot_token_id) {
            int len = q4_tok_decode_piece(m->tok, first, piece, (int)sizeof(piece));
            if (len > 0) { fwrite(piece, 1, (size_t)len, stdout); fflush(stdout); }
            if (*hist_len < hist_cap) hist[(*hist_len)++] = first;
            generated++;

            mtp_loop_t st;
            if (mtp_loop_init(m, &st, m->mtp->max_drafts, first) == 0) {
                while (generated < max_gen) {
                    int32_t out_toks[Q4_MTP_MAX_BATCH];
                    int n_out = 0, hit_eos = 0;
                    if (mtp_spec_cycle(m, &st, sampler, hist, *hist_len, max_gen - generated,
                                       out_toks, &n_out, &hit_eos) != 0) {
                        break;
                    }
                    for (int j = 0; j < n_out; j++) {
                        int plen = q4_tok_decode_piece(m->tok, out_toks[j], piece, (int)sizeof(piece));
                        if (plen > 0) { fwrite(piece, 1, (size_t)plen, stdout); fflush(stdout); }
                        if (*hist_len < hist_cap) hist[(*hist_len)++] = out_toks[j];
                        generated++;
                    }
                    if (hit_eos) break;
                }
                mtp_loop_finish(m, &st);
            }
        }
    } else {
        for (int step = 0; step < max_gen; step++) {
            if (!logits) break;
            int32_t next = q4_sample(logits, (int)m->hp.vocab_size, hist, *hist_len, sampler);
            if (next == (int32_t)m->hp.eos_token_id || next == (int32_t)m->hp.eot_token_id) {
                break;
            }
            int len = q4_tok_decode_piece(m->tok, next, piece, (int)sizeof(piece));
            if (len > 0) {
                fwrite(piece, 1, (size_t)len, stdout);
                fflush(stdout);
            }
            if (*hist_len < hist_cap) hist[(*hist_len)++] = next;
            generated++;

            if (step + 1 < max_gen) {
                logits = q4_forward_token(m, next, 1);
            }
        }
    }
    double t_dec = now_sec() - t_dec0;
    proc_rusage_t ru1 = process_rusage();
    uint64_t ec_h = m->exp_cache_hits - ec_hits0;
    uint64_t ec_t = m->exp_cache_total - ec_tot0;
    double ec_pct = (ec_t > 0) ? (100.0 * (double)ec_h / (double)ec_t) : 0.0;
    if (m->mtp) {
        uint64_t ma = m->mtp->accepted - mtp_acc0;
        uint64_t mp = m->mtp->proposed - mtp_prop0;
        double mpct = (mp > 0) ? (100.0 * (double)ma / (double)mp) : 0.0;
        printf("\n\n[stats] prefill: %d tok in %.2fs (%.1f tok/s) | decode: %d tok in %.2fs (%.2f tok/s) | mtp(%dD): %.1f%% (%llu/%llu) | exp_cache: %.1f%% (%llu/%llu) | engram wait: %.1f ms (%llu reads) | majflt: %ld | RSS: %.2f GiB\n",
               n_prompt, t_pf, (t_pf > 0 ? n_prompt / t_pf : 0.0),
               generated, t_dec, (t_dec > 0 ? generated / t_dec : 0.0),
               m->mtp->max_drafts, mpct, (unsigned long long)ma, (unsigned long long)mp,
               ec_pct, (unsigned long long)ec_h, (unsigned long long)ec_t,
               q4_engram_wait_ms(m->engram) - eng_ms0,
               (unsigned long long)(q4_engram_reads_count(m->engram) - eng_rd0),
               ru1.majflt - ru0.majflt,
               current_rss_gib());
    } else {
        printf("\n\n[stats] prefill: %d tok in %.2fs (%.1f tok/s) | decode: %d tok in %.2fs (%.2f tok/s) | exp_cache: %.1f%% (%llu/%llu) | engram wait: %.1f ms (%llu reads) | majflt: %ld | RSS: %.2f GiB\n",
               n_prompt, t_pf, (t_pf > 0 ? n_prompt / t_pf : 0.0),
               generated, t_dec, (t_dec > 0 ? generated / t_dec : 0.0),
               ec_pct, (unsigned long long)ec_h, (unsigned long long)ec_t,
               q4_engram_wait_ms(m->engram) - eng_ms0,
               (unsigned long long)(q4_engram_reads_count(m->engram) - eng_rd0),
               ru1.majflt - ru0.majflt,
               current_rss_gib());
    }
}

/* Persistent JSON-lines stdio server for live Dashboard & Chat UI */
static void run_serve_loop(q4_model_t *m, double load_ms, int max_ctx, int n_threads) {
    signal(SIGUSR1, handle_stop_signal);

    printf("{\"type\":\"ready\",\"layers\":%u,\"dim\":%u,\"hc\":%u,\"experts\":%u,"
           "\"experts_used\":%u,\"vocab\":%u,\"threads\":%d,\"prefill_threads\":%d,\"ctx\":%d,"
           "\"load_ms\":%.2f,\"rss_gib\":%.3f,\"pin_non_experts\":%d,"
           "\"pinned_gib\":%.3f,\"pinned_exp_gib\":%.3f,\"pinned_exp_layers\":%d,\"exp_cache_slots\":%d,"
           "\"expert_prefetch\":%d,\"expert_madv_random\":%d,\"mtp_enabled\":%d,\"mtp_drafts\":%d,\"mtp_adaptive\":%d}\n",
           m->hp.n_layers, m->hp.hidden_size, m->hp.hc_count,
           m->hp.n_experts, m->hp.n_experts_used, m->hp.vocab_size,
           n_threads, m->prefill_threads, max_ctx, load_ms, current_rss_gib(),
           m->pin_non_experts, (double)m->pinned_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)m->pinned_exp_bytes / (1024.0 * 1024.0 * 1024.0), m->pinned_exp_layers, m->exp_cache_slots,
           m->expert_prefetch, m->expert_madv_random,
           m->mtp ? 1 : 0, m->mtp ? m->mtp->max_drafts : 0, m->mtp ? m->mtp->adaptive : 0);
    fflush(stdout);

    int32_t *hist = (int32_t *)malloc((size_t)max_ctx * sizeof(int32_t));
    int hist_len = 0;
    int turn = 0;
    char cmd_line[512];

    while (fgets(cmd_line, sizeof(cmd_line), stdin)) {
        if (strncmp(cmd_line, "QUIT", 4) == 0) {
            break;
        }
        if (strncmp(cmd_line, "RESET", 5) == 0) {
            q4_model_reset(m);
            hist_len = 0;
            turn = 0;
            printf("{\"type\":\"reset_ok\",\"rss_gib\":%.3f,\"ctx_used\":0}\n", current_rss_gib());
            fflush(stdout);
            continue;
        }
        if (strncmp(cmd_line, "SEED ", 5) == 0) {
            int save_prefix = 1;
            size_t payload_bytes = 0;
            if (sscanf(cmd_line + 5, "%d %zu", &save_prefix, &payload_bytes) != 2) {
                printf("{\"type\":\"error\",\"message\":\"invalid SEED command\"}\n");
                fflush(stdout);
                continue;
            }
            char *payload = (char *)malloc(payload_bytes + 1);
            if (!payload || fread(payload, 1, payload_bytes, stdin) != payload_bytes) {
                free(payload);
                printf("{\"type\":\"error\",\"message\":\"failed reading SEED payload\"}\n");
                fflush(stdout);
                continue;
            }
            payload[payload_bytes] = '\0';

            q4_model_reset(m);
            hist_len = 0;
            turn = 0; /* seeded payload ends with <|im_end|>\n, so next GEN starts cleanly with <|im_start|>user */

            int32_t *seed_ids = (int32_t *)malloc((size_t)max_ctx * sizeof(int32_t));
            int n_seed = seed_ids ? q4_tok_encode(m->tok, payload, seed_ids, max_ctx) : 0;
            free(payload);

            if (n_seed <= 0) {
                free(seed_ids);
                printf("{\"type\":\"error\",\"message\":\"SEED encoded to 0 tokens\"}\n");
                fflush(stdout);
                continue;
            }

            double t_s0 = now_sec();
            q4_prefill_ex(m, seed_ids, n_seed, 0);
            if (save_prefix) q4_prefix_save(m);
            double t_s = (now_sec() - t_s0) * 1e3;

            hist_len = (n_seed < max_ctx) ? n_seed : max_ctx;
            memcpy(hist, seed_ids, (size_t)hist_len * sizeof(int32_t));
            free(seed_ids);

            printf("{\"type\":\"seed_ok\",\"prompt_tokens\":%d,\"prefill_ms\":%.2f,\"ctx_used\":%d,\"rss_gib\":%.3f}\n",
                   n_seed, t_s, m->pos, current_rss_gib());
            fflush(stdout);
            continue;
        }
        if (strncmp(cmd_line, "GEN ", 4) == 0 || strncmp(cmd_line, "GENC ", 5) == 0) {
            int is_cached_cmd = (strncmp(cmd_line, "GENC ", 5) == 0);
            int max_gen = 512, top_k = 20, no_think = 1, raw_mode = 0;
            float temp = 0.6f, top_p = 0.95f;
            unsigned long long seed = 42ULL;
            size_t save_prefix_bytes = 0;
            size_t prompt_bytes = 0;
            if (is_cached_cmd) {
                if (sscanf(cmd_line + 5, "%d %f %d %f %llu %zu %zu",
                           &max_gen, &temp, &top_k, &top_p, &seed, &save_prefix_bytes, &prompt_bytes) != 7) {
                    printf("{\"type\":\"error\",\"message\":\"invalid GENC command\"}\n");
                    fflush(stdout);
                    continue;
                }
                raw_mode = 1;
            } else {
                if (sscanf(cmd_line + 4, "%d %f %d %f %llu %d %d %zu",
                           &max_gen, &temp, &top_k, &top_p, &seed, &no_think, &raw_mode, &prompt_bytes) != 8) {
                    printf("{\"type\":\"error\",\"message\":\"invalid GEN command\"}\n");
                    fflush(stdout);
                    continue;
                }
            }
            char *raw_prompt = (char *)malloc(prompt_bytes + 1);
            if (!raw_prompt || fread(raw_prompt, 1, prompt_bytes, stdin) != prompt_bytes) {
                free(raw_prompt);
                printf("{\"type\":\"error\",\"message\":\"failed reading prompt payload\"}\n");
                fflush(stdout);
                continue;
            }
            raw_prompt[prompt_bytes] = '\0';

            int32_t *prompt_ids = (int32_t *)malloc((size_t)max_ctx * sizeof(int32_t));
            int n_prompt = 0;
            int save_prefix_len = 0;

            if (is_cached_cmd) {
                if (save_prefix_bytes > 0 && save_prefix_bytes < prompt_bytes) {
                    char saved_ch = raw_prompt[save_prefix_bytes];
                    raw_prompt[save_prefix_bytes] = '\0';
                    save_prefix_len = q4_tok_encode(m->tok, raw_prompt, prompt_ids, max_ctx);
                    raw_prompt[save_prefix_bytes] = saved_ch;
                    int n_suf = (save_prefix_len < max_ctx)
                        ? q4_tok_encode(m->tok, raw_prompt + save_prefix_bytes, prompt_ids + save_prefix_len, max_ctx - save_prefix_len)
                        : 0;
                    n_prompt = save_prefix_len + n_suf;
                } else {
                    n_prompt = q4_tok_encode(m->tok, raw_prompt, prompt_ids, max_ctx);
                }
                free(raw_prompt);
            } else {
                size_t fmt_cap = prompt_bytes + 256;
                char *fmt = (char *)malloc(fmt_cap);
                if (raw_mode) {
                    memcpy(fmt, raw_prompt, prompt_bytes + 1);
                } else if (turn == 0) {
                    snprintf(fmt, fmt_cap,
                             "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                             raw_prompt, no_think ? "<think>\n\n</think>\n\n" : "");
                } else {
                    snprintf(fmt, fmt_cap,
                             "<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                             raw_prompt, no_think ? "<think>\n\n</think>\n\n" : "");
                }
                free(raw_prompt);
                n_prompt = q4_tok_encode(m->tok, fmt, prompt_ids, max_ctx - m->pos);
                free(fmt);
            }

            if (n_prompt <= 0) {
                free(prompt_ids);
                printf("{\"type\":\"error\",\"message\":\"prompt encoded to 0 tokens or context full\"}\n");
                fflush(stdout);
                continue;
            }

            g_stop_gen = 0;
            double eng_ms_start = q4_engram_wait_ms(m->engram);
            uint64_t eng_rd_start = q4_engram_reads_count(m->engram);
            uint64_t ec_hits_start = m->exp_cache_hits;
            uint64_t ec_tot_start  = m->exp_cache_total;
            uint64_t mtp_acc_start  = m->mtp ? m->mtp->accepted : 0;
            uint64_t mtp_prop_start = m->mtp ? m->mtp->proposed : 0;
            proc_rusage_t ru_start = process_rusage();
            double t_req0 = now_sec();

            printf("{\"type\":\"prefill_start\",\"prompt_tokens\":%d,\"ctx_used\":%d}\n", n_prompt, m->pos);
            fflush(stdout);

            int cached_tokens = 0;
            double t_pf0 = now_sec();
            float *logits = is_cached_cmd
                ? q4_prefill_cached(m, prompt_ids, n_prompt, save_prefix_len, &cached_tokens)
                : q4_prefill(m, prompt_ids, n_prompt);
            double t_pf = now_sec() - t_pf0;
            double eng_ms_after_pf = q4_engram_wait_ms(m->engram);
            uint64_t eng_rd_after_pf = q4_engram_reads_count(m->engram);
            proc_rusage_t ru_after_pf = process_rusage();

            if (is_cached_cmd) {
                hist_len = (n_prompt < max_ctx) ? n_prompt : max_ctx;
                memcpy(hist, prompt_ids, (size_t)hist_len * sizeof(int32_t));
            } else {
                for (int i = 0; i < n_prompt && hist_len < max_ctx; i++) {
                    hist[hist_len++] = prompt_ids[i];
                }
            }
            free(prompt_ids);

            int new_pf_tokens = n_prompt - cached_tokens;
            if (new_pf_tokens < 1) new_pf_tokens = 1;

            printf("{\"type\":\"prefill_done\",\"prompt_tokens\":%d,\"cached_tokens\":%d,\"prefill_ms\":%.2f,"
                   "\"prefill_tps\":%.2f,\"engram_wait_ms\":%.2f,\"engram_reads\":%llu,"
                   "\"majflt\":%ld,\"rss_gib\":%.3f,\"ctx_used\":%d}\n",
                   n_prompt, cached_tokens, t_pf * 1e3, (t_pf > 0 ? new_pf_tokens / t_pf : 0.0),
                   eng_ms_after_pf - eng_ms_start,
                   (unsigned long long)(eng_rd_after_pf - eng_rd_start),
                   ru_after_pf.majflt - ru_start.majflt,
                   current_rss_gib(), m->pos);
            fflush(stdout);

            q4_sampler_t sampler = {
                .temperature    = temp,
                .top_k          = top_k,
                .top_p          = top_p,
                .repeat_penalty = 1.05f,
                .rng_state      = (uint64_t)seed,
            };

            double t_dec0 = now_sec();
            double t_prev = t_dec0;
            double t_first_tok = -1.0;
            double prev_eng_ms = eng_ms_after_pf;
            double prev_cpu = process_cpu_sec();
            double prev_wall = t_dec0;

            int generated = 0;
            const char *stop_reason = "length";
            char utf8_pending[512];
            int pending_len = 0;
            char piece[256];

            if (m->mtp && logits && max_gen > 0) {
                /* Speculative MTP decode loop: emits 1..(K+1) verified tokens per cycle! */
                int32_t first = q4_sample(logits, (int)m->hp.vocab_size, hist, hist_len, &sampler);
                if (first == (int32_t)m->hp.eos_token_id || first == (int32_t)m->hp.eot_token_id) {
                    stop_reason = "eos";
                } else {
                    double t_now = now_sec();
                    t_first_tok = (t_now - t_req0) * 1e3;
                    int plen = q4_tok_decode_piece(m->tok, first, piece, (int)sizeof(piece));
                    if (plen > 0 && pending_len + plen < (int)sizeof(utf8_pending)) {
                        memcpy(utf8_pending + pending_len, piece, (size_t)plen);
                        pending_len += plen;
                    }
                    int emit_len = utf8_complete_prefix(utf8_pending, pending_len);
                    if (hist_len < max_ctx) hist[hist_len++] = first;
                    generated++;
                    t_prev = t_now;

                    fputs("{\"type\":\"token\",\"text\":", stdout);
                    print_json_str(utf8_pending, emit_len);
                    printf(",\"token_id\":%d,\"step\":%d,\"elapsed_ms\":%.2f,\"inst_tps\":0.00,"
                           "\"avg_tps\":0.00,\"engram_delta_ms\":0.000,\"rss_gib\":%.3f,\"cpu_pct\":0.0}\n",
                           first, generated, (t_now - t_dec0) * 1e3, current_rss_gib());
                    fflush(stdout);
                    if (emit_len > 0) {
                        memmove(utf8_pending, utf8_pending + emit_len, (size_t)(pending_len - emit_len));
                        pending_len -= emit_len;
                    }

                    mtp_loop_t st;
                    if (mtp_loop_init(m, &st, m->mtp->max_drafts, first) == 0) {
                        while (generated < max_gen) {
                            if (g_stop_gen) { stop_reason = "stopped"; break; }
                            if (m->pos >= max_ctx) { stop_reason = "ctx_limit"; break; }

                            int32_t out_toks[Q4_MTP_MAX_BATCH];
                            int n_out = 0, hit_eos = 0;
                            if (mtp_spec_cycle(m, &st, &sampler, hist, hist_len, max_gen - generated,
                                               out_toks, &n_out, &hit_eos) != 0) {
                                stop_reason = "ctx_limit";
                                break;
                            }

                            double t_cyc = now_sec();
                            double cyc_dt = t_cyc - t_prev;
                            double dec_elapsed = t_cyc - t_dec0;
                            double inst_tps = (cyc_dt > 1e-6 && n_out > 0) ? ((double)n_out / cyc_dt) : 0.0;
                            double cur_eng_ms = q4_engram_wait_ms(m->engram);
                            double eng_delta = (n_out > 0) ? ((cur_eng_ms - prev_eng_ms) / (double)n_out) : 0.0;
                            prev_eng_ms = cur_eng_ms;
                            t_prev = t_cyc;

                            double cur_cpu = process_cpu_sec();
                            double wall_dt = t_cyc - prev_wall;
                            double cpu_pct = (wall_dt > 1e-4) ? (((cur_cpu - prev_cpu) / wall_dt) * 100.0 / 8.0) : 0.0;
                            if (cpu_pct > 100.0) cpu_pct = 100.0;
                            if (wall_dt > 0.25) { prev_cpu = cur_cpu; prev_wall = t_cyc; }
                            double rss_now = current_rss_gib();

                            for (int j = 0; j < n_out; j++) {
                                int32_t tok = out_toks[j];
                                int p_l = q4_tok_decode_piece(m->tok, tok, piece, (int)sizeof(piece));
                                if (p_l > 0 && pending_len + p_l < (int)sizeof(utf8_pending)) {
                                    memcpy(utf8_pending + pending_len, piece, (size_t)p_l);
                                    pending_len += p_l;
                                }
                                int e_l = utf8_complete_prefix(utf8_pending, pending_len);
                                if (hist_len < max_ctx) hist[hist_len++] = tok;
                                generated++;
                                double avg_tps = (dec_elapsed > 1e-6 && generated > 1) ? ((generated - 1) / dec_elapsed) : inst_tps;

                                fputs("{\"type\":\"token\",\"text\":", stdout);
                                print_json_str(utf8_pending, e_l);
                                printf(",\"token_id\":%d,\"step\":%d,\"elapsed_ms\":%.2f,\"inst_tps\":%.2f,"
                                       "\"avg_tps\":%.2f,\"engram_delta_ms\":%.3f,\"rss_gib\":%.3f,\"cpu_pct\":%.1f}\n",
                                       tok, generated, dec_elapsed * 1e3, inst_tps, avg_tps,
                                       eng_delta, rss_now, cpu_pct);
                                fflush(stdout);
                                if (e_l > 0) {
                                    memmove(utf8_pending, utf8_pending + e_l, (size_t)(pending_len - e_l));
                                    pending_len -= e_l;
                                }
                            }
                            if (hit_eos) { stop_reason = "eos"; break; }
                        }
                        mtp_loop_finish(m, &st);
                    }
                }
            } else {
                for (int step = 0; step < max_gen; step++) {
                    if (g_stop_gen) { stop_reason = "stopped"; break; }
                    if (!logits || m->pos >= max_ctx) { stop_reason = "ctx_limit"; break; }

                    int32_t next = q4_sample(logits, (int)m->hp.vocab_size, hist, hist_len, &sampler);
                    if (next == (int32_t)m->hp.eos_token_id || next == (int32_t)m->hp.eot_token_id) {
                        stop_reason = "eos";
                        break;
                    }

                    double t_now = now_sec();
                    if (t_first_tok < 0.0) t_first_tok = (t_now - t_req0) * 1e3;

                    int plen = q4_tok_decode_piece(m->tok, next, piece, (int)sizeof(piece));
                    if (plen > 0 && pending_len + plen < (int)sizeof(utf8_pending)) {
                        memcpy(utf8_pending + pending_len, piece, (size_t)plen);
                        pending_len += plen;
                    }
                    int emit_len = utf8_complete_prefix(utf8_pending, pending_len);

                    if (hist_len < max_ctx) hist[hist_len++] = next;
                    generated++;

                    double tok_dt = t_now - t_prev;
                    double dec_elapsed = t_now - t_dec0;
                    double inst_tps = (tok_dt > 1e-6) ? (1.0 / tok_dt) : 0.0;
                    double avg_tps  = (dec_elapsed > 1e-6 && generated > 1) ? ((generated - 1) / dec_elapsed) : inst_tps;
                    double cur_eng_ms = q4_engram_wait_ms(m->engram);
                    double eng_delta = cur_eng_ms - prev_eng_ms;
                    prev_eng_ms = cur_eng_ms;
                    t_prev = t_now;

                    double cur_cpu = process_cpu_sec();
                    double wall_dt = t_now - prev_wall;
                    double cpu_pct = (wall_dt > 1e-4) ? (((cur_cpu - prev_cpu) / wall_dt) * 100.0 / 8.0) : 0.0;
                    if (cpu_pct > 100.0) cpu_pct = 100.0;
                    if (wall_dt > 0.25) { prev_cpu = cur_cpu; prev_wall = t_now; }

                    fputs("{\"type\":\"token\",\"text\":", stdout);
                    print_json_str(utf8_pending, emit_len);
                    printf(",\"token_id\":%d,\"step\":%d,\"elapsed_ms\":%.2f,\"inst_tps\":%.2f,"
                           "\"avg_tps\":%.2f,\"engram_delta_ms\":%.3f,\"rss_gib\":%.3f,\"cpu_pct\":%.1f}\n",
                           next, generated, dec_elapsed * 1e3, inst_tps, avg_tps,
                           eng_delta, current_rss_gib(), cpu_pct);
                    fflush(stdout);

                    if (emit_len > 0) {
                        memmove(utf8_pending, utf8_pending + emit_len, (size_t)(pending_len - emit_len));
                        pending_len -= emit_len;
                    }

                    if (step + 1 < max_gen && !g_stop_gen) {
                        logits = q4_forward_token(m, next, 1);
                    }
                }
            }

            /* Flush any remaining bytes */
            if (pending_len > 0) {
                fputs("{\"type\":\"token\",\"text\":", stdout);
                print_json_str(utf8_pending, pending_len);
                printf(",\"token_id\":-1,\"step\":%d,\"elapsed_ms\":%.2f,\"inst_tps\":0,\"avg_tps\":0,\"engram_delta_ms\":0,\"rss_gib\":%.3f,\"cpu_pct\":0}\n",
                       generated, (now_sec() - t_dec0) * 1e3, current_rss_gib());
                fflush(stdout);
            }

            double t_end = now_sec();
            double t_dec = t_end - t_dec0;
            double total_wall = t_end - t_req0;
            proc_rusage_t ru_end = process_rusage();
            double total_cpu = ru_end.cpu_sec - ru_start.cpu_sec;
            long total_majflt = ru_end.majflt - ru_start.majflt;
            long total_minflt = ru_end.minflt - ru_start.minflt;
            double avg_cpu_pct = (total_wall > 1e-4) ? ((total_cpu / total_wall) * 100.0 / 8.0) : 0.0;
            if (avg_cpu_pct > 100.0) avg_cpu_pct = 100.0;
            double total_eng_ms = q4_engram_wait_ms(m->engram) - eng_ms_start;
            uint64_t total_eng_rd = q4_engram_reads_count(m->engram) - eng_rd_start;
            uint64_t ec_hits_run = m->exp_cache_hits - ec_hits_start;
            uint64_t ec_tot_run  = m->exp_cache_total - ec_tot_start;
            double ec_hit_pct = (ec_tot_run > 0) ? (100.0 * (double)ec_hits_run / (double)ec_tot_run) : -1.0;
            uint64_t mtp_acc_run  = m->mtp ? (m->mtp->accepted - mtp_acc_start) : 0;
            uint64_t mtp_prop_run = m->mtp ? (m->mtp->proposed - mtp_prop_start) : 0;
            double mtp_accept_pct = (mtp_prop_run > 0) ? (100.0 * (double)mtp_acc_run / (double)mtp_prop_run) : -1.0;
            if (t_first_tok < 0.0) t_first_tok = t_pf * 1e3;

            printf("{\"type\":\"done\",\"stop_reason\":\"%s\",\"prompt_tokens\":%d,\"cached_tokens\":%d,\"gen_tokens\":%d,"
                   "\"prefill_ms\":%.2f,\"prefill_tps\":%.2f,\"decode_ms\":%.2f,\"decode_tps\":%.2f,"
                   "\"ttft_ms\":%.2f,\"total_ms\":%.2f,\"engram_wait_ms\":%.2f,\"engram_reads\":%llu,"
                   "\"majflt\":%ld,\"minflt\":%ld,\"exp_cache_hit_pct\":%.1f,"
                   "\"mtp_enabled\":%d,\"mtp_drafts\":%d,\"mtp_adaptive\":%d,\"mtp_accepted\":%llu,\"mtp_proposed\":%llu,\"mtp_accept_pct\":%.1f,"
                   "\"rss_gib\":%.3f,\"cpu_pct\":%.1f,\"ctx_used\":%d}\n",
                   stop_reason, n_prompt, cached_tokens, generated,
                   t_pf * 1e3, (t_pf > 0 ? new_pf_tokens / t_pf : 0.0),
                   t_dec * 1e3, (t_dec > 0 ? generated / t_dec : 0.0),
                   t_first_tok, total_wall * 1e3,
                   total_eng_ms, (unsigned long long)total_eng_rd,
                   total_majflt, total_minflt, ec_hit_pct,
                   m->mtp ? 1 : 0, m->mtp ? m->mtp->max_drafts : 0, m->mtp ? m->mtp->adaptive : 0,
                   (unsigned long long)mtp_acc_run, (unsigned long long)mtp_prop_run, mtp_accept_pct,
                   current_rss_gib(), avg_cpu_pct, m->pos);
            fflush(stdout);
            turn++;
        }
    }

    free(hist);
}

int main(int argc, char **argv) {
    const char *model_path  = NULL;
    const char *engram_path = NULL;
    const char *mtp_path    = NULL;
    const char *prompt      = NULL;
    int raw_mode   = 0;
    int chat_mode  = 0;
    int serve_mode = 0;
    int no_think   = 0;
    int max_gen    = 512;
    int max_ctx    = 8192;
    int n_threads  = 4;
    int mtp_drafts = 1;
    int mtp_adaptive = 0;
    int mtp_vocab  = -1;   /* -1 = model default (98304), 0 = full vocab */
    int exp_min_hits = -1; /* -1 = model default (3) */
    q4_load_opts_t load_opts = q4_load_opts_default();

    q4_sampler_t sampler = {
        .temperature    = 0.7f,
        .top_k          = 20,
        .top_p          = 0.95f,
        .repeat_penalty = 1.05f,
        .rng_state      = 42ULL,
    };

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc)        model_path = argv[++i];
        else if (!strcmp(argv[i], "--engram") && i + 1 < argc)  engram_path = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc)        prompt = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc)        max_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc)     max_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc)        n_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prefill-threads") && i + 1 < argc) load_opts.prefill_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc)    sampler.temperature = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc)   sampler.top_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc)   sampler.top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc)    sampler.rng_state = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--raw"))                     raw_mode = 1;
        else if (!strcmp(argv[i], "--chat"))                    chat_mode = 1;
        else if (!strcmp(argv[i], "--serve"))                   serve_mode = 1;
        else if (!strcmp(argv[i], "--no-think"))                no_think = 1;
        else if (!strcmp(argv[i], "--pin-non-experts"))         load_opts.pin_non_experts = 1;
        else if (!strcmp(argv[i], "--pin-experts-gb") && i + 1 < argc) load_opts.pin_experts_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--no-expert-prefetch"))      load_opts.expert_prefetch = 0;
        else if (!strcmp(argv[i], "--no-madv-random"))          load_opts.expert_madv_random = 0;
        else if (!strcmp(argv[i], "--mtp") && i + 1 < argc)     mtp_path = argv[++i];
        else if (!strcmp(argv[i], "--mtp-drafts") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "auto")) { mtp_adaptive = 1; mtp_drafts = 3; }
            else { mtp_adaptive = 0; mtp_drafts = atoi(v); }
        }
        else if (!strcmp(argv[i], "--mtp-vocab") && i + 1 < argc)  mtp_vocab = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--exp-min-hits") && i + 1 < argc) exp_min_hits = atoi(argv[++i]);
        else { usage(argv[0]); return 1; }
    }

    if (!model_path) {
        usage(argv[0]);
        return 1;
    }

    if (load_opts.prefill_threads <= 0) {
        load_opts.prefill_threads = detect_auto_prefill_threads(n_threads);
    }

    double t0 = now_sec();
    fprintf(stderr, "Loading %s (ctx=%d, threads=%d, prefill_threads=%d, pin=%d, pin_exp=%.2fG, prefetch=%d, madv_random=%d)...\n",
            model_path, max_ctx, n_threads, load_opts.prefill_threads,
            load_opts.pin_non_experts, load_opts.pin_experts_gb,
            load_opts.expert_prefetch, load_opts.expert_madv_random);
    q4_model_t *m = q4_model_load_ex(model_path, engram_path, max_ctx, n_threads, &load_opts);
    if (!m) return 1;
    if (exp_min_hits >= 1) m->exp_cache_min_hits = exp_min_hits;
    if (mtp_path && mtp_path[0] != '\0') {
        if (q4_mtp_load(m, mtp_path, mtp_drafts) != 0) {
            fprintf(stderr, "Failed to load MTP drafter '%s'\n", mtp_path);
            q4_model_free(m);
            return 1;
        }
        m->mtp->adaptive = mtp_adaptive;
        if (mtp_vocab >= 0) {
            m->mtp->draft_vocab_limit  = (mtp_vocab == 0 || mtp_vocab > (int)m->hp.vocab_size) ? (int)m->hp.vocab_size : mtp_vocab;
            m->mtp->draft_vocab_active = m->mtp->draft_vocab_limit;
        }
    }
    double load_ms = (now_sec() - t0) * 1e3;
    fprintf(stderr, "Loaded in %.2f ms | layers=%u dim=%u hc=%u experts=%ux%u vocab=%u | pinned=%.2f+%.2f GiB (%d exp slots/L across %dL) | mtp=%s(%dD) | RSS=%.2f GiB\n",
            load_ms, m->hp.n_layers, m->hp.hidden_size, m->hp.hc_count,
            m->hp.n_experts, m->hp.moe_ff_size, m->hp.vocab_size,
            (double)m->pinned_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)m->pinned_exp_bytes / (1024.0 * 1024.0 * 1024.0),
            m->exp_cache_slots > 0 ? m->exp_cache_slots : (m->pinned_exp_layers > 0 ? (int)m->hp.n_experts : 0),
            m->pinned_exp_layers, m->mtp ? "ON" : "OFF", m->mtp ? m->mtp->max_drafts : 0, current_rss_gib());

    if (serve_mode) {
        run_serve_loop(m, load_ms, max_ctx, n_threads);
        q4_model_free(m);
        return 0;
    }

    int32_t *hist = (int32_t *)malloc((size_t)max_ctx * sizeof(int32_t));
    int hist_len = 0;

    if (chat_mode) {
        char line[4096];
        char turn_buf[8192];
        int turn = 0;
        printf("Qwen4 Bare-Metal Chat (type 'exit' or Ctrl-D to quit, '/reset' to clear context)\n");
        for (;;) {
            printf("\nYou> ");
            fflush(stdout);
            if (!fgets(line, sizeof(line), stdin)) break;
            size_t l = strlen(line);
            while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
            if (l == 0) continue;
            if (!strcmp(line, "exit") || !strcmp(line, "quit")) break;
            if (!strcmp(line, "/reset")) {
                q4_model_reset(m);
                hist_len = 0;
                turn = 0;
                printf("[context cleared]\n");
                continue;
            }
            if (turn == 0) {
                snprintf(turn_buf, sizeof(turn_buf),
                         "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                         line, no_think ? "<think>\n\n</think>\n\n" : "");
            } else {
                snprintf(turn_buf, sizeof(turn_buf),
                         "<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                         line, no_think ? "<think>\n\n</think>\n\n" : "");
            }
            printf("\nQwen4> ");
            fflush(stdout);
            run_generation(m, turn_buf, max_gen, &sampler, hist, &hist_len, max_ctx);
            turn++;
        }
    } else {
        if (!prompt) prompt = "Hello! Explain how ARM64 NEON DotProd accelerates quantized inference in 3 sentences.";
        char fmt[16384];
        if (raw_mode) {
            snprintf(fmt, sizeof(fmt), "%s", prompt);
        } else {
            snprintf(fmt, sizeof(fmt),
                     "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                     prompt, no_think ? "<think>\n\n</think>\n\n" : "");
        }
        run_generation(m, fmt, max_gen, &sampler, hist, &hist_len, max_ctx);
    }

    free(hist);
    q4_model_free(m);
    return 0;
}
