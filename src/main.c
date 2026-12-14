#include "q4_model.h"

#include <mach/mach.h>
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
        "  --ctx <size>    Max KV cache context length (default: 4096)\n"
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
        "  --no-madv-random        Disable MADV_RANDOM on 3D routed-expert tensors\n",
        prog);
}

static void run_generation(
    q4_model_t *m,
    const char *formatted_prompt,
    int max_gen,
    q4_sampler_t *sampler,
    int32_t *hist,
    int *hist_len,
    int hist_cap) {
    int32_t prompt_ids[8192];
    int n_prompt = q4_tok_encode(m->tok, formatted_prompt, prompt_ids, 8192);
    if (n_prompt <= 0) {
        fprintf(stderr, "Error: prompt encoded to 0 tokens.\n");
        return;
    }

    double eng_ms0 = q4_engram_wait_ms(m->engram);
    uint64_t eng_rd0 = q4_engram_reads_count(m->engram);
    proc_rusage_t ru0 = process_rusage();

    fprintf(stderr, "Prefilling %d prompt tokens...\n", n_prompt);
    double t_pf0 = now_sec();
    float *logits = q4_prefill(m, prompt_ids, n_prompt);
    double t_pf = now_sec() - t_pf0;
    fprintf(stderr, "Prefill done in %.2fs (%.1f tok/s). Generating...\n", t_pf, t_pf > 0 ? n_prompt / t_pf : 0.0);

    for (int i = 0; i < n_prompt && *hist_len < hist_cap; i++) {
        hist[(*hist_len)++] = prompt_ids[i];
    }

    double t_dec0 = now_sec();
    int generated = 0;
    char piece[256];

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
    double t_dec = now_sec() - t_dec0;
    proc_rusage_t ru1 = process_rusage();
    printf("\n\n[stats] prefill: %d tok in %.2fs (%.1f tok/s) | decode: %d tok in %.2fs (%.2f tok/s) | engram wait: %.1f ms (%llu reads) | majflt: %ld | RSS: %.2f GiB\n",
           n_prompt, t_pf, (t_pf > 0 ? n_prompt / t_pf : 0.0),
           generated, t_dec, (t_dec > 0 ? generated / t_dec : 0.0),
           q4_engram_wait_ms(m->engram) - eng_ms0,
           (unsigned long long)(q4_engram_reads_count(m->engram) - eng_rd0),
           ru1.majflt - ru0.majflt,
           current_rss_gib());
}

/* Persistent JSON-lines stdio server for live Dashboard & Chat UI */
static void run_serve_loop(q4_model_t *m, double load_ms, int max_ctx, int n_threads) {
    signal(SIGUSR1, handle_stop_signal);

    printf("{\"type\":\"ready\",\"layers\":%u,\"dim\":%u,\"hc\":%u,\"experts\":%u,"
           "\"experts_used\":%u,\"vocab\":%u,\"threads\":%d,\"prefill_threads\":%d,\"ctx\":%d,"
           "\"load_ms\":%.2f,\"rss_gib\":%.3f,\"pin_non_experts\":%d,"
           "\"pinned_gib\":%.3f,\"pinned_exp_gib\":%.3f,\"pinned_exp_layers\":%d,"
           "\"expert_prefetch\":%d,\"expert_madv_random\":%d}\n",
           m->hp.n_layers, m->hp.hidden_size, m->hp.hc_count,
           m->hp.n_experts, m->hp.n_experts_used, m->hp.vocab_size,
           n_threads, m->prefill_threads, max_ctx, load_ms, current_rss_gib(),
           m->pin_non_experts, (double)m->pinned_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)m->pinned_exp_bytes / (1024.0 * 1024.0 * 1024.0), m->pinned_exp_layers,
           m->expert_prefetch, m->expert_madv_random);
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
        if (strncmp(cmd_line, "GEN ", 4) == 0) {
            int max_gen = 512, top_k = 20, no_think = 1, raw_mode = 0;
            float temp = 0.6f, top_p = 0.95f;
            unsigned long long seed = 42ULL;
            size_t prompt_bytes = 0;
            if (sscanf(cmd_line + 4, "%d %f %d %f %llu %d %d %zu",
                       &max_gen, &temp, &top_k, &top_p, &seed, &no_think, &raw_mode, &prompt_bytes) != 8) {
                printf("{\"type\":\"error\",\"message\":\"invalid GEN command\"}\n");
                fflush(stdout);
                continue;
            }
            char *raw_prompt = (char *)malloc(prompt_bytes + 1);
            if (!raw_prompt || fread(raw_prompt, 1, prompt_bytes, stdin) != prompt_bytes) {
                free(raw_prompt);
                printf("{\"type\":\"error\",\"message\":\"failed reading prompt payload\"}\n");
                fflush(stdout);
                continue;
            }
            raw_prompt[prompt_bytes] = '\0';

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

            int32_t *prompt_ids = (int32_t *)malloc((size_t)max_ctx * sizeof(int32_t));
            int n_prompt = q4_tok_encode(m->tok, fmt, prompt_ids, max_ctx - m->pos);
            free(fmt);

            if (n_prompt <= 0) {
                free(prompt_ids);
                printf("{\"type\":\"error\",\"message\":\"prompt encoded to 0 tokens or context full\"}\n");
                fflush(stdout);
                continue;
            }

            g_stop_gen = 0;
            double eng_ms_start = q4_engram_wait_ms(m->engram);
            uint64_t eng_rd_start = q4_engram_reads_count(m->engram);
            proc_rusage_t ru_start = process_rusage();
            double t_req0 = now_sec();

            printf("{\"type\":\"prefill_start\",\"prompt_tokens\":%d,\"ctx_used\":%d}\n", n_prompt, m->pos);
            fflush(stdout);

            double t_pf0 = now_sec();
            float *logits = q4_prefill(m, prompt_ids, n_prompt);
            double t_pf = now_sec() - t_pf0;
            double eng_ms_after_pf = q4_engram_wait_ms(m->engram);
            uint64_t eng_rd_after_pf = q4_engram_reads_count(m->engram);
            proc_rusage_t ru_after_pf = process_rusage();

            for (int i = 0; i < n_prompt && hist_len < max_ctx; i++) {
                hist[hist_len++] = prompt_ids[i];
            }
            free(prompt_ids);

            printf("{\"type\":\"prefill_done\",\"prompt_tokens\":%d,\"prefill_ms\":%.2f,"
                   "\"prefill_tps\":%.2f,\"engram_wait_ms\":%.2f,\"engram_reads\":%llu,"
                   "\"majflt\":%ld,\"rss_gib\":%.3f,\"ctx_used\":%d}\n",
                   n_prompt, t_pf * 1e3, (t_pf > 0 ? n_prompt / t_pf : 0.0),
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
            if (t_first_tok < 0.0) t_first_tok = t_pf * 1e3;

            printf("{\"type\":\"done\",\"stop_reason\":\"%s\",\"prompt_tokens\":%d,\"gen_tokens\":%d,"
                   "\"prefill_ms\":%.2f,\"prefill_tps\":%.2f,\"decode_ms\":%.2f,\"decode_tps\":%.2f,"
                   "\"ttft_ms\":%.2f,\"total_ms\":%.2f,\"engram_wait_ms\":%.2f,\"engram_reads\":%llu,"
                   "\"majflt\":%ld,\"minflt\":%ld,\"rss_gib\":%.3f,\"cpu_pct\":%.1f,\"ctx_used\":%d}\n",
                   stop_reason, n_prompt, generated,
                   t_pf * 1e3, (t_pf > 0 ? n_prompt / t_pf : 0.0),
                   t_dec * 1e3, (t_dec > 0 ? generated / t_dec : 0.0),
                   t_first_tok, total_wall * 1e3,
                   total_eng_ms, (unsigned long long)total_eng_rd,
                   total_majflt, total_minflt,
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
    const char *prompt      = NULL;
    int raw_mode   = 0;
    int chat_mode  = 0;
    int serve_mode = 0;
    int no_think   = 0;
    int max_gen    = 512;
    int max_ctx    = 4096;
    int n_threads  = 4;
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
    double load_ms = (now_sec() - t0) * 1e3;
    fprintf(stderr, "Loaded in %.2f ms | layers=%u dim=%u hc=%u experts=%ux%u vocab=%u | pinned=%.2f+%.2f GiB (%d exp layers) | RSS=%.2f GiB\n",
            load_ms, m->hp.n_layers, m->hp.hidden_size, m->hp.hc_count,
            m->hp.n_experts, m->hp.moe_ff_size, m->hp.vocab_size,
            (double)m->pinned_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)m->pinned_exp_bytes / (1024.0 * 1024.0 * 1024.0),
            m->pinned_exp_layers, current_rss_gib());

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
