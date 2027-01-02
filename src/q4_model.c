#include "q4_model.h"

#include <arm_neon.h>
#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ============================================================================
 * Bare-Metal Qwen4-35B-A3B Inference Runtime (C11 + ARM64 NEON + pthreads)
 * Implements: Hyper-Connections (hc=4), PLE/Engram (Layer 1, dilated conv),
 *             Gated DeltaNet (30 layers), Qwen Sparse Attention + Chunk-4 Indexer
 *             (10 layers), Sparse MoE (256 experts, top-8, single-barrier parallel)
 *             + Sigmoid-Gated Shared Expert.
 * ============================================================================ */

static void *aligned_calloc(size_t count, size_t size) {
    size_t total = count * size;
    if (total == 0) total = 128;
    total = (total + 127U) & ~127U;
    void *p = NULL;
    if (posix_memalign(&p, 128, total) != 0 || !p) return NULL;
    memset(p, 0, total);
    return p;
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float fast_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

/* NEON RMSNorm: out[i] = (x[i] / sqrt(mean(x^2) + eps)) * w[i] */
static void rms_norm_f32(const float * restrict x, const float * restrict w, float * restrict out, int n, float eps) {
    float32x4_t vss = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        vss = vfmaq_f32(vss, vx, vx);
    }
    float ss = vaddvq_f32(vss);
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);

    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vw = vld1q_f32(w + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vx, vinv), vw));
    }
    for (; i < n; i++) out[i] = x[i] * inv * w[i];
}

/* Grouped RMSNorm across hc parallel streams of length H */
static void grouped_rms_norm_f32(const float * restrict x, const float * restrict w, float * restrict out, int hc, int H, float eps) {
    for (int c = 0; c < hc; c++) {
        rms_norm_f32(x + c * H, w + c * H, out + c * H, H, eps);
    }
}

/* FLA L2 norm: x / sqrt(sum(x^2) + eps) (note: sum, NOT mean!) */
static void l2_norm_f32(float * restrict x, int n, float eps) {
    float32x4_t vss = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        vss = vfmaq_f32(vss, vx, vx);
    }
    float ss = vaddvq_f32(vss);
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 3 < n; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
    }
    for (; i < n; i++) x[i] *= inv;
}

/* Half-rotated Partial RoPE on first rope_dim elements of head vector */
static void apply_partial_rope(float * restrict v, const float * restrict cos_p, const float * restrict sin_p, int rope_dim) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; i++) {
        float x0 = v[i];
        float x1 = v[i + half];
        float c  = cos_p[i];
        float s  = sin_p[i];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x1 * c + x0 * s;
    }
}

static void softmax_f32(float * restrict x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - mx);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

/* ----------------------------------------------------------------------------
 * Model Loading (mmap model.q4bin + F_NOCACHE model.engram)
 * ---------------------------------------------------------------------------- */

static const q4_tensor_entry_t *find_tensor(const q4_tensor_entry_t *dir, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; i++) {
        if (strcmp(dir[i].name, name) == 0) return &dir[i];
    }
    return NULL;
}

static size_t align128(size_t x) {
    return (x + 127U) & ~127U;
}

static int pread_all(int fd, void *buf, size_t nbytes, off_t offset) {
    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0;
    while (done < nbytes) {
        size_t chunk = nbytes - done;
        if (chunk > (128U << 20)) chunk = (128U << 20); /* 128 MiB max per syscall */
        ssize_t r = pread(fd, dst + done, chunk, offset + (off_t)done);
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

/* Advise strictly interior pages [align_up(base+off, ps), align_down(base+off+len, ps))
 * so adjacent tensors sharing a boundary 16 KB page are never disturbed. */
static void madvise_interior(const uint8_t *base, uint64_t off, uint64_t len, size_t ps, int advice) {
    uintptr_t p0 = ((uintptr_t)(base + off) + ps - 1U) & ~(ps - 1U);
    uintptr_t p1 = ((uintptr_t)(base + off + len)) & ~(ps - 1U);
    if (p1 > p0) {
        madvise((void *)p0, (size_t)(p1 - p0), advice);
    }
}

typedef struct {
    int      pin_fd;
    uint8_t *pin_buf;
    size_t   pin_cap;
    size_t   pin_used;
    size_t   page_size;
} q4_pin_ctx_t;

static int bind_tensor(
    const uint8_t *base,
    const q4_tensor_entry_t *dir,
    uint32_t n,
    const char *name,
    q4_tensor_t *out,
    int required,
    int allow_pin,
    q4_pin_ctx_t *pin) {
    const q4_tensor_entry_t *e = find_tensor(dir, n, name);
    if (!e) {
        if (required) fprintf(stderr, "q4_model_load: missing required tensor '%s'\n", name);
        return required ? -1 : 0;
    }
    out->data = base + e->offset;
    out->dtype = (q4_dtype_t)e->dtype;
    memcpy(out->dims, e->dims, sizeof(out->dims));
    out->expert_stride = e->expert_stride;
    out->slice_bytes   = e->slice_bytes ? e->slice_bytes : e->expert_stride;
    out->file_offset   = e->offset;

    if (allow_pin && pin && pin->pin_buf && e->nbytes > 0) {
        size_t need = align128((size_t)e->nbytes);
        if (pin->pin_used + need <= pin->pin_cap) {
            uint8_t *dst = pin->pin_buf + pin->pin_used;
            if (pin->pin_fd >= 0 && pread_all(pin->pin_fd, dst, (size_t)e->nbytes, (off_t)e->offset) == 0) {
                out->data = dst;
                pin->pin_used += need;
                /* Release any clean mmap pages for this tensor so it is not double-cached */
                madvise_interior(base, e->offset, e->nbytes, pin->page_size, MADV_DONTNEED);
            } else {
                memcpy(dst, base + e->offset, (size_t)e->nbytes);
                out->data = dst;
                pin->pin_used += need;
                madvise_interior(base, e->offset, e->nbytes, pin->page_size, MADV_DONTNEED);
            }
        }
    }
    return 0;
}

q4_model_t *q4_model_load(const char *q4bin_path, const char *engram_path, int max_ctx, int n_threads) {
    q4_load_opts_t def = q4_load_opts_default();
    return q4_model_load_ex(q4bin_path, engram_path, max_ctx, n_threads, &def);
}

q4_model_t *q4_model_load_ex(const char *q4bin_path, const char *engram_path, int max_ctx, int n_threads, const q4_load_opts_t *opts_in) {
    q4_load_opts_t opts = opts_in ? *opts_in : q4_load_opts_default();

    int fd = open(q4bin_path, O_RDONLY);
    if (fd < 0) {
        perror("q4_model_load: open q4bin");
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        perror("q4_model_load: fstat");
        close(fd);
        return NULL;
    }
    size_t fsize = (size_t)st.st_size;
    void *base = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        perror("q4_model_load: mmap");
        close(fd);
        return NULL;
    }

    long ps_raw = sysconf(_SC_PAGESIZE);
    size_t page_size = (ps_raw > 0) ? (size_t)ps_raw : 16384U;

    const q4bin_header_t *hdr = (const q4bin_header_t *)base;
    if (hdr->magic != Q4BIN_MAGIC || hdr->version != Q4BIN_VERSION) {
        if (hdr->magic == Q4BIN_MAGIC && hdr->version == 1U) {
            fprintf(stderr, "q4_model_load: legacy q4bin v1 detected (%s).\n"
                            "  Upgrade locally in ~20s (no download) with:\n"
                            "    python3 tools/pack_q4bin.py --upgrade-v2 --out-dir weights\n", q4bin_path);
        } else {
            fprintf(stderr, "q4_model_load: bad magic/version 0x%08x v%u (expected v%u)\n",
                    hdr->magic, hdr->version, Q4BIN_VERSION);
        }
        munmap(base, fsize);
        close(fd);
        return NULL;
    }

    q4_model_t *m = (q4_model_t *)calloc(1, sizeof(q4_model_t));
    if (!m) { munmap(base, fsize); close(fd); return NULL; }
    m->fd                 = fd;
    m->nocache_fd         = -1;
    m->mmap_base          = base;
    m->mmap_size          = fsize;
    m->page_size          = page_size;
    m->pin_non_experts    = opts.pin_non_experts ? 1 : 0;
    m->expert_prefetch    = opts.expert_prefetch ? 1 : 0;
    m->expert_madv_random = opts.expert_madv_random ? 1 : 0;
    m->hp                 = hdr->hp;
    m->max_ctx            = (max_ctx > 0) ? max_ctx : 4096;
    m->prev_tok1          = -1;
    m->prev_tok2          = -1;

    const uint8_t *b = (const uint8_t *)base;
    m->tok = q4_tok_init(b + hdr->tok_offset, (size_t)hdr->tok_size);
    if (!m->tok) {
        fprintf(stderr, "q4_model_load: tokenizer init failed\n");
        q4_model_free(m);
        return NULL;
    }

    if (engram_path && engram_path[0] != '\0') {
        m->engram = q4_engram_open(engram_path, &m->hp);
        if (!m->engram) {
            fprintf(stderr, "q4_model_load: failed to open engram '%s'\n", engram_path);
            q4_model_free(m);
            return NULL;
        }
    }

    int dec_t = (n_threads > 0) ? n_threads : 4;
    int pf_t  = (opts.prefill_threads > 0) ? opts.prefill_threads : dec_t;
    if (pf_t < dec_t) pf_t = dec_t;
    m->pool            = q4_pool_create_hybrid(dec_t, pf_t);
    m->decode_threads  = q4_pool_nthreads(m->pool);
    m->prefill_threads = q4_pool_max_threads(m->pool);

    /* Apply targeted madvise hints and optionally allocate anonymous RAM for hot non-expert weights:
     *  - 3D routed experts (expert_stride > 0) & token_embd: MADV_RANDOM (disables wasteful OS read-ahead)
     *  - Hot always-active non-experts (HC, DeltaNet, QSA, Shared Experts, Routers, PLE, lm_head):
     *    either pinned via F_NOCACHE pread into anonymous RAM (--pin-non-experts) or warmed with MADV_WILLNEED. */
    const q4_tensor_entry_t *dir = (const q4_tensor_entry_t *)(b + hdr->dir_offset);
    uint32_t nt = hdr->n_tensors;

    /* Determine expert RAM budget:
     *  - If budget fits ALL experts of ALL layers (e.g. >= 8.7 GiB on 24-32GB Macs): full static pin.
     *  - Otherwise: allocate a Dynamic Cross-Layer Hot-Expert Cache across ALL 40 layers
     *    (e.g. 2 GiB = ~60 hot slots/layer x 40 layers -> ~85% RAM hit rate vs 25% for static L0..9!). */
    size_t layer_exp_bytes[Q4_MAX_LAYERS];
    size_t layer_slot_bytes[Q4_MAX_LAYERS];
    memset(layer_exp_bytes, 0, sizeof(layer_exp_bytes));
    memset(layer_slot_bytes, 0, sizeof(layer_slot_bytes));
    for (uint32_t i = 0; i < nt; i++) {
        const q4_tensor_entry_t *e = &dir[i];
        if (e->expert_stride > 0 && strncmp(e->name, "blk.", 4) == 0) {
            unsigned il_u = (unsigned)atoi(e->name + 4);
            if (il_u < m->hp.n_layers) {
                layer_exp_bytes[il_u]  += align128((size_t)e->nbytes);
                layer_slot_bytes[il_u] += align128((size_t)(e->slice_bytes ? e->slice_bytes : e->expert_stride));
            }
        }
    }
    size_t total_all_exp_bytes = 0;
    size_t one_slot_all_layers = 0;
    for (uint32_t il = 0; il < m->hp.n_layers; il++) {
        total_all_exp_bytes += layer_exp_bytes[il];
        one_slot_all_layers += layer_slot_bytes[il];
    }

    int n_pin_exp_layers = 0;
    int dyn_slots_per_layer = 0;
    size_t exp_pin_bytes = 0;
    if (opts.pin_experts_gb > 0.0 && one_slot_all_layers > 0) {
        /* 2% rounding grace so --pin-experts-gb 1/2/3 aligns cleanly */
        size_t budget = (size_t)(opts.pin_experts_gb * 1024.0 * 1024.0 * 1024.0 * 1.02);
        if (budget >= total_all_exp_bytes && total_all_exp_bytes > 0) {
            n_pin_exp_layers = (int)m->hp.n_layers;
            exp_pin_bytes    = total_all_exp_bytes;
        } else {
            int slots = (int)(budget / one_slot_all_layers);
            if (slots > (int)m->hp.n_experts) slots = (int)m->hp.n_experts;
            if (slots >= (int)m->hp.n_experts) {
                n_pin_exp_layers = (int)m->hp.n_layers;
                exp_pin_bytes    = total_all_exp_bytes;
            } else if (slots >= 1) {
                dyn_slots_per_layer = slots;
                exp_pin_bytes       = (size_t)slots * one_slot_all_layers;
            }
        }
    }

    size_t hot_bytes = 0;
    for (uint32_t i = 0; i < nt; i++) {
        const q4_tensor_entry_t *e = &dir[i];
        int is_exp = (e->expert_stride > 0);
        int is_cold_lookup = is_exp || (strcmp(e->name, "token_embd.weight") == 0);
        if (is_cold_lookup) {
            int will_pin_exp = 0;
            if (is_exp && n_pin_exp_layers > 0 && strncmp(e->name, "blk.", 4) == 0) {
                if (atoi(e->name + 4) < n_pin_exp_layers) will_pin_exp = 1;
            }
            if (m->expert_madv_random && !will_pin_exp && e->nbytes > 0) {
                madvise_interior(b, e->offset, e->nbytes, page_size, MADV_RANDOM);
            }
        } else {
            if (m->pin_non_experts) {
                hot_bytes += align128((size_t)e->nbytes);
            } else {
                /* Warm only the ~1.66 GiB always-active non-experts without flooding 8.67 GiB of experts */
                uintptr_t p0 = ((uintptr_t)(b + e->offset)) & ~(page_size - 1U);
                uintptr_t p1 = ((uintptr_t)(b + e->offset + e->nbytes) + page_size - 1U) & ~(page_size - 1U);
                if (p1 > p0) madvise((void *)p0, (size_t)(p1 - p0), MADV_WILLNEED);
            }
        }
    }

    int nocache_fd = -1;
    if ((m->pin_non_experts && hot_bytes > 0) || (exp_pin_bytes > 0)) {
        nocache_fd = open(q4bin_path, O_RDONLY);
        if (nocache_fd >= 0) {
#ifdef F_NOCACHE
            fcntl(nocache_fd, F_NOCACHE, 1);
#endif
        }
    }

    q4_pin_ctx_t pin_ctx = { .pin_fd = nocache_fd, .pin_buf = NULL, .pin_cap = 0, .pin_used = 0, .page_size = page_size };
    if (m->pin_non_experts && hot_bytes > 0) {
        void *pbuf = NULL;
        if (posix_memalign(&pbuf, 128, hot_bytes) == 0 && pbuf) {
            m->pinned_buf   = (uint8_t *)pbuf;
            m->pinned_bytes = hot_bytes;
            pin_ctx.pin_buf = m->pinned_buf;
            pin_ctx.pin_cap = hot_bytes;
        } else {
            fprintf(stderr, "q4_model_load: warning: failed to allocate %.2f GiB for --pin-non-experts, falling back to mmap\n",
                    (double)hot_bytes / (1024.0 * 1024.0 * 1024.0));
            m->pin_non_experts = 0;
        }
    }

    q4_pin_ctx_t exp_pin_ctx = { .pin_fd = nocache_fd, .pin_buf = NULL, .pin_cap = 0, .pin_used = 0, .page_size = page_size };
    if (exp_pin_bytes > 0) {
        void *ebuf = NULL;
        if (posix_memalign(&ebuf, 128, exp_pin_bytes) == 0 && ebuf) {
            m->pinned_exp_buf    = (uint8_t *)ebuf;
            m->pinned_exp_bytes  = exp_pin_bytes;
            if (n_pin_exp_layers > 0) {
                m->pinned_exp_layers = n_pin_exp_layers;
                exp_pin_ctx.pin_buf  = m->pinned_exp_buf;
                exp_pin_ctx.pin_cap  = exp_pin_bytes;
            } else {
                m->exp_cache_slots   = dyn_slots_per_layer;
                m->pinned_exp_layers = (int)m->hp.n_layers; /* all layers covered dynamically */
            }
        } else {
            fprintf(stderr, "q4_model_load: warning: failed to allocate %.2f GiB for --pin-experts-gb, falling back to mmap\n",
                    (double)exp_pin_bytes / (1024.0 * 1024.0 * 1024.0));
            n_pin_exp_layers    = 0;
            dyn_slots_per_layer = 0;
            exp_pin_bytes       = 0;
        }
    }

    /* Bind tensors from directory */
    int err = 0;
    err |= bind_tensor(b, dir, nt, "token_embd.weight",     &m->token_embd,     1, 0, &pin_ctx);
    err |= bind_tensor(b, dir, nt, "output_hc_norm.weight", &m->output_hc_norm, 1, 1, &pin_ctx);
    err |= bind_tensor(b, dir, nt, "output_hc_down.weight", &m->output_hc_down, 1, 1, &pin_ctx);
    err |= bind_tensor(b, dir, nt, "output_hc_up.weight",   &m->output_hc_up,   1, 1, &pin_ctx);
    err |= bind_tensor(b, dir, nt, "output.weight",         &m->output_weight,  1, 1, &pin_ctx);

    char tname[96];
    for (uint32_t il = 0; il < m->hp.n_layers; il++) {
        q4_layer_t *L = &m->layers[il];
        L->is_recurrent = m->hp.is_recurrent[il];
        L->is_ple       = (il == m->hp.ple_layer && m->hp.ple_n_heads > 0);

        #define BIND_L(field, suffix, req, pin_ok) do { \
            snprintf(tname, sizeof(tname), "blk.%u.%s", il, suffix); \
            err |= bind_tensor(b, dir, nt, tname, &L->field, req, pin_ok, &pin_ctx); \
        } while (0)

        BIND_L(hc_attn_norm,        "hc_attn_norm.weight",        1, 1);
        BIND_L(hc_attn_down_inject, "hc_attn_down_inject.weight", 1, 1);
        BIND_L(hc_attn_up,          "hc_attn_up.weight",          1, 1);
        BIND_L(hc_ffn_norm,         "hc_ffn_norm.weight",         1, 1);
        BIND_L(hc_ffn_down_inject,  "hc_ffn_down_inject.weight",  1, 1);
        BIND_L(hc_ffn_up,           "hc_ffn_up.weight",           1, 1);

        if (L->is_recurrent) {
            BIND_L(attn_qkv_gate,  "attn_qkv_gate.weight",  1, 1);
            BIND_L(ssm_conv1d,     "ssm_conv1d.weight",     1, 1);
            BIND_L(ssm_beta_alpha, "ssm_beta_alpha.weight", 1, 1);
            BIND_L(ssm_a,          "ssm_a",                 1, 1);
            BIND_L(ssm_dt_bias,    "ssm_dt.bias",           1, 1);
            BIND_L(ssm_norm,       "ssm_norm.weight",       1, 1);
            BIND_L(ssm_out,        "ssm_out.weight",        1, 1);
        } else {
            BIND_L(attn_q,         "attn_q.weight",         1, 1);
            BIND_L(attn_k,         "attn_k.weight",         1, 1);
            BIND_L(attn_v,         "attn_v.weight",         1, 1);
            BIND_L(attn_output,    "attn_output.weight",    1, 1);
            BIND_L(attn_q_norm,    "attn_q_norm.weight",    1, 1);
            BIND_L(attn_k_norm,    "attn_k_norm.weight",    1, 1);
            BIND_L(indexer_q_proj, "indexer.q_proj.weight", 1, 1);
            BIND_L(indexer_k_proj, "indexer.k_proj.weight", 1, 1);
            BIND_L(indexer_q_norm, "indexer.q_norm.weight", 1, 1);
            BIND_L(indexer_k_norm, "indexer.k_norm.weight", 1, 1);
        }

        if (L->is_ple) {
            q4_tensor_t ple_conv_raw;
            BIND_L(ple_key,        "ple_key.weight",        1, 1);
            BIND_L(ple_value,      "ple_value.weight",      1, 1);
            BIND_L(ple_norm_key,   "ple_norm_key.weight",   1, 1);
            BIND_L(ple_norm_query, "ple_norm_query.weight", 1, 1);
            BIND_L(ple_norm_conv,  "ple_norm_conv.weight",  1, 1);
            snprintf(tname, sizeof(tname), "blk.%u.ple_conv1d.weight", il);
            err |= bind_tensor(b, dir, nt, tname, &ple_conv_raw, 1, 0, &pin_ctx);
            if (!err) {
                size_t elems = (size_t)ple_conv_raw.dims[0] * (size_t)ple_conv_raw.dims[1];
                L->ple_conv1d_f32 = (float *)aligned_calloc(elems, sizeof(float));
                q4_dequantize_row(ple_conv_raw.dtype, ple_conv_raw.data, L->ple_conv1d_f32, (int)elems);
            }
        }

        BIND_L(ffn_gate_inp,       "ffn_gate_inp.weight",       1, 1);
        int pin_e = ((int)il < n_pin_exp_layers) ? 1 : 0;
        L->exps_pinned = pin_e;
        snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_exps.weight", il);
        err |= bind_tensor(b, dir, nt, tname, &L->ffn_gate_exps, 1, pin_e, &exp_pin_ctx);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_up_exps.weight", il);
        err |= bind_tensor(b, dir, nt, tname, &L->ffn_up_exps,   1, 0,     &exp_pin_ctx);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_down_exps.weight", il);
        err |= bind_tensor(b, dir, nt, tname, &L->ffn_down_exps, 1, 0,     &exp_pin_ctx);
        if (pin_e && !err && L->ffn_gate_exps.data != (const void *)(b + L->ffn_gate_exps.file_offset)) {
            /* v2 interleaved experts: gate_exps pinned the entire contiguous [gate|up|down] region */
            const uint8_t *gbase = (const uint8_t *)L->ffn_gate_exps.data;
            L->ffn_up_exps.data   = gbase + (L->ffn_up_exps.file_offset   - L->ffn_gate_exps.file_offset);
            L->ffn_down_exps.data = gbase + (L->ffn_down_exps.file_offset - L->ffn_gate_exps.file_offset);
        }
        BIND_L(ffn_gate_inp_shexp, "ffn_gate_inp_shexp.weight", 1, 1);
        BIND_L(ffn_gate_shexp,     "ffn_gate_shexp.weight",     1, 1);
        BIND_L(ffn_up_shexp,       "ffn_up_shexp.weight",       1, 1);
        BIND_L(ffn_down_shexp,     "ffn_down_shexp.weight",     1, 1);
        #undef BIND_L
    }
    if (m->exp_cache_slots > 0 && m->pinned_exp_buf) {
        /* Partition anonymous RAM buffer into per-layer 128B-aligned dynamic hot-expert caches */
        uint8_t *cur_pool = m->pinned_exp_buf;
        for (uint32_t il = 0; il < m->hp.n_layers; il++) {
            q4_layer_t *L = &m->layers[il];
            q4_exp_cache_t *ec = &L->exp_cache;
            ec->capacity   = m->exp_cache_slots;
            ec->used       = 0;
            ec->clock_hand = 0;
            ec->access_tick = 0;
            ec->off_up     = (size_t)(L->ffn_up_exps.file_offset   - L->ffn_gate_exps.file_offset);
            ec->off_down   = (size_t)(L->ffn_down_exps.file_offset - L->ffn_gate_exps.file_offset);
            ec->slot_bytes = align128(ec->off_down + (size_t)L->ffn_down_exps.slice_bytes);
            ec->pool       = cur_pool;
            ec->mmap_base  = (const uint8_t *)m->mmap_base;
            cur_pool      += (size_t)ec->capacity * ec->slot_bytes;
            for (int e = 0; e < 256; e++) {
                ec->exp_to_slot[e] = -1;
                ec->slot_to_exp[e] = -1;
                ec->hits[e]        = 0;
                ec->slot_ref[e]    = 0;
                ec->slot_pinned[e] = 0;
            }
        }
        /* Keep F_NOCACHE fd open for thread-safe parallel pread() promotions into RAM cache! */
        m->nocache_fd = nocache_fd;
        nocache_fd = -1;
        /* Frequency-gated Fill-Once: skip 1-hit wonders so multi-domain hot experts get the RAM slots */
        m->exp_cache_min_hits = (m->hp.n_experts >= 64) ? 3 : 1;
    }
    if (nocache_fd >= 0) close(nocache_fd);
    if (m->pin_non_experts) m->pinned_bytes = pin_ctx.pin_used;
    if (n_pin_exp_layers > 0) m->pinned_exp_bytes = exp_pin_ctx.pin_used;
    if (err) {
        q4_model_free(m);
        return NULL;
    }

    /* Allocate compact runtime states & caches */
    const q4_hparams_t *hp = &m->hp;
    const size_t H      = hp->hidden_size;
    const size_t hc_dim = (size_t)hp->hc_count * H;
    const size_t conv_dim = (size_t)hp->ssm_n_k_heads * hp->ssm_state_size * 2 +
                            (size_t)hp->ssm_n_v_heads * hp->ssm_state_size;
    const size_t val_dim  = (size_t)hp->ssm_n_v_heads * hp->ssm_state_size;
    const size_t max_blocks = ((size_t)m->max_ctx / hp->indexer_compress) + 4;

    for (uint32_t il = 0; il < hp->n_layers; il++) {
        if (m->layers[il].is_recurrent) {
            m->ssm_state[il]     = (float *)aligned_calloc((size_t)hp->ssm_n_v_heads * hp->ssm_state_size * hp->ssm_state_size, sizeof(float));
            m->ssm_conv_hist[il] = (float *)aligned_calloc((size_t)(hp->ssm_conv_kernel - 1) * conv_dim, sizeof(float));
        } else {
            m->k_cache[il]      = (uint16_t *)aligned_calloc((size_t)m->max_ctx * hp->n_kv_heads * hp->head_dim, sizeof(uint16_t));
            m->v_cache[il]      = (uint16_t *)aligned_calloc((size_t)m->max_ctx * hp->n_kv_heads * hp->head_dim, sizeof(uint16_t));
            m->idx_raw_k[il]    = (float *)aligned_calloc((size_t)m->max_ctx * hp->indexer_head_dim, sizeof(float));
            m->idx_pooled_k[il] = (float *)aligned_calloc(max_blocks * hp->indexer_head_dim, sizeof(float));
        }
    }

    m->ple_conv_hist_len = (int)((hp->ple_conv_kernel - 1) * hp->ple_ngram_size);
    m->ple_conv_hist     = (float *)aligned_calloc((size_t)m->ple_conv_hist_len * hc_dim, sizeof(float));
    m->cached_toks       = (int32_t *)aligned_calloc((size_t)m->max_ctx, sizeof(int32_t));

    /* Precompute partial RoPE cos/sin tables (+4 extra slots for MTP rope_offset) */
    const int half_rope = (int)(hp->rope_dim / 2);
    const int rope_cap  = m->max_ctx + 4;
    m->rope_cos = (float *)aligned_calloc((size_t)rope_cap * half_rope, sizeof(float));
    m->rope_sin = (float *)aligned_calloc((size_t)rope_cap * half_rope, sizeof(float));
    for (int i = 0; i < half_rope; i++) {
        double inv_freq = 1.0 / pow((double)hp->rope_theta, (double)(2 * i) / (double)hp->rope_dim);
        for (int p = 0; p < rope_cap; p++) {
            double ang = (double)p * inv_freq;
            m->rope_cos[(size_t)p * half_rope + i] = (float)cos(ang);
            m->rope_sin[(size_t)p * half_rope + i] = (float)sin(ang);
        }
    }

    /* Scratch buffers */
    size_t qkv_max = conv_dim + val_dim;
    if ((size_t)hp->n_heads * hp->head_dim * 2 > qkv_max) qkv_max = (size_t)hp->n_heads * hp->head_dim * 2;
    size_t max_k = hc_dim;
    if (val_dim > max_k) max_k = val_dim;
    if ((size_t)hp->n_heads * hp->head_dim > max_k) max_k = (size_t)hp->n_heads * hp->head_dim;

    m->res_hc        = (float *)aligned_calloc(hc_dim, sizeof(float));
    m->xn            = (float *)aligned_calloc(hc_dim, sizeof(float));
    m->hc_lo_inj     = (float *)aligned_calloc(hp->hc_low_rank + hp->hc_count, sizeof(float));
    m->hc_gate       = (float *)aligned_calloc(hc_dim, sizeof(float));
    m->cur           = (float *)aligned_calloc(H, sizeof(float));
    m->block_out     = (float *)aligned_calloc(H, sizeof(float));
    m->qkvz          = (float *)aligned_calloc(qkv_max, sizeof(float));
    m->conv_out      = (float *)aligned_calloc(conv_dim, sizeof(float));
    m->ba_buf        = (float *)aligned_calloc(2 * hp->ssm_n_v_heads, sizeof(float));
    m->ssm_out_buf   = (float *)aligned_calloc(val_dim, sizeof(float));
    m->q_buf         = (float *)aligned_calloc((size_t)hp->n_heads * hp->head_dim, sizeof(float));
    m->gate_buf      = (float *)aligned_calloc((size_t)hp->n_heads * hp->head_dim, sizeof(float));
    m->k_buf         = (float *)aligned_calloc((size_t)hp->n_kv_heads * hp->head_dim, sizeof(float));
    m->v_buf         = (float *)aligned_calloc((size_t)hp->n_kv_heads * hp->head_dim, sizeof(float));
    m->attn_out_buf  = (float *)aligned_calloc((size_t)hp->n_heads * hp->head_dim, sizeof(float));
    m->idx_q_buf     = (float *)aligned_calloc((size_t)hp->indexer_n_heads * hp->indexer_head_dim, sizeof(float));
    m->idx_scores    = (float *)aligned_calloc(max_blocks + 8, sizeof(float));
    m->sel_cells     = (int32_t *)aligned_calloc(hp->indexer_top_k + 16, sizeof(int32_t));
    m->ple_emb       = (float *)aligned_calloc(H, sizeof(float));
    m->ple_key_buf   = (float *)aligned_calloc(hc_dim, sizeof(float));
    m->ple_val_buf   = (float *)aligned_calloc(H, sizeof(float));
    m->ple_q_buf     = (float *)aligned_calloc(hc_dim, sizeof(float));
    m->ple_gated     = (float *)aligned_calloc(hc_dim, sizeof(float));
    m->ple_conv_in   = (float *)aligned_calloc(hc_dim, sizeof(float));
    m->ple_conv_out  = (float *)aligned_calloc(hc_dim, sizeof(float));
    m->router_logits = (float *)aligned_calloc(hp->n_experts, sizeof(float));
    m->sh_gate_buf   = (float *)aligned_calloc(hp->shared_ff_size, sizeof(float));
    m->sh_up_buf     = (float *)aligned_calloc(hp->shared_ff_size, sizeof(float));
    m->sh_out_buf    = (float *)aligned_calloc(H, sizeof(float));
    m->logits        = (float *)aligned_calloc(hp->vocab_size, sizeof(float));
    m->scratch_q8_k  = (q4_block_q8_k_t *)aligned_calloc((max_k + 255) / 256 + 1, sizeof(q4_block_q8_k_t));
    m->scratch_q8_0  = (q4_block_q8_0_t *)aligned_calloc((max_k + 31) / 32 + 1, sizeof(q4_block_q8_0_t));

    int nt_pool = q4_pool_max_threads(m->pool);
    size_t max_ff = (hp->moe_ff_size > hp->shared_ff_size) ? hp->moe_ff_size : hp->shared_ff_size;
    for (int t = 0; t < nt_pool; t++) {
        m->moe_thr_acc[t]  = (float *)aligned_calloc(H, sizeof(float));
        m->moe_thr_gate[t] = (float *)aligned_calloc(max_ff, sizeof(float));
        m->moe_thr_up[t]   = (float *)aligned_calloc(max_ff, sizeof(float));
        m->moe_thr_q8k[t]  = (q4_block_q8_k_t *)aligned_calloc((max_ff + 255) / 256 + 1, sizeof(q4_block_q8_k_t));
        m->moe_thr_q80[t]  = (q4_block_q8_0_t *)aligned_calloc((max_ff + 31) / 32 + 1, sizeof(q4_block_q8_0_t));
    }

    return m;
}

void q4_model_reset(q4_model_t *m) {
    if (!m) return;
    const q4_hparams_t *hp = &m->hp;
    const size_t hc_dim   = (size_t)hp->hc_count * hp->hidden_size;
    const size_t conv_dim = (size_t)hp->ssm_n_k_heads * hp->ssm_state_size * 2 +
                            (size_t)hp->ssm_n_v_heads * hp->ssm_state_size;
    for (uint32_t il = 0; il < hp->n_layers; il++) {
        if (m->layers[il].is_recurrent) {
            memset(m->ssm_state[il], 0, (size_t)hp->ssm_n_v_heads * hp->ssm_state_size * hp->ssm_state_size * sizeof(float));
            memset(m->ssm_conv_hist[il], 0, (size_t)(hp->ssm_conv_kernel - 1) * conv_dim * sizeof(float));
            m->ssm_conv_head[il] = 0;
        }
    }
    memset(m->ple_conv_hist, 0, (size_t)m->ple_conv_hist_len * hc_dim * sizeof(float));
    m->ple_conv_head = 0;
    m->pos = 0;
    m->prev_tok1 = -1;
    m->prev_tok2 = -1;
    m->prefix_cache.valid = 0; /* full reset invalidates append-only KV backing */
    if (m->mtp) {
        m->mtp->pos = 0;
        m->mtp->has_prev_h = 0;
        m->mtp->n_extra_vocab = 0;
        m->mtp->draft_vocab_active = m->mtp->draft_vocab_limit;
        q4_mtp_track_token(m, (int32_t)m->hp.eos_token_id);
        q4_mtp_track_token(m, (int32_t)m->hp.eot_token_id);
        if (m->hp.vocab_size > 248070) {
            q4_mtp_track_token(m, 248068); /* <think> */
            q4_mtp_track_token(m, 248069); /* </think> */
        }
    }
}

void q4_model_free(q4_model_t *m) {
    if (!m) return;
    q4_prefix_clear(m);
    for (uint32_t il = 0; il < m->hp.n_layers; il++) {
        free(m->prefix_cache.state.ssm_state[il]);
        free(m->prefix_cache.state.ssm_conv_hist[il]);
    }
    free(m->prefix_cache.state.ple_conv_hist);
    free(m->prefix_cache.tokens);
    free(m->prefix_cache.mtp_prev_h);
    free(m->cached_toks);
    q4_mtp_free(m);
    int nt_pool = m->pool ? q4_pool_max_threads(m->pool) : 0;
    for (int t = 0; t < nt_pool; t++) {
        free(m->moe_thr_acc[t]);
        free(m->moe_thr_gate[t]);
        free(m->moe_thr_up[t]);
        free(m->moe_thr_q8k[t]);
        free(m->moe_thr_q80[t]);
    }
    for (uint32_t il = 0; il < m->hp.n_layers; il++) {
        free(m->layers[il].ple_conv1d_f32);
        free(m->ssm_state[il]);
        free(m->ssm_conv_hist[il]);
        free(m->k_cache[il]);
        free(m->v_cache[il]);
        free(m->idx_raw_k[il]);
        free(m->idx_pooled_k[il]);
    }
    free(m->ple_conv_hist);
    free(m->rope_cos); free(m->rope_sin);
    free(m->res_hc); free(m->xn); free(m->hc_lo_inj); free(m->hc_gate);
    free(m->cur); free(m->block_out); free(m->qkvz); free(m->conv_out);
    free(m->ba_buf); free(m->ssm_out_buf);
    free(m->q_buf); free(m->gate_buf); free(m->k_buf); free(m->v_buf); free(m->attn_out_buf);
    free(m->idx_q_buf); free(m->idx_scores); free(m->sel_cells);
    free(m->ple_emb); free(m->ple_key_buf); free(m->ple_val_buf); free(m->ple_q_buf);
    free(m->ple_gated); free(m->ple_conv_in); free(m->ple_conv_out);
    free(m->router_logits); free(m->sh_gate_buf); free(m->sh_up_buf); free(m->sh_out_buf);
    free(m->logits); free(m->scratch_q8_k); free(m->scratch_q8_0);
    q4_pool_destroy(m->pool);
    q4_engram_close(m->engram);
    q4_tok_free(m->tok);
    free(m->pinned_buf);
    free(m->pinned_exp_buf);
    if (m->mmap_base && m->mmap_base != MAP_FAILED) munmap(m->mmap_base, m->mmap_size);
    if (m->nocache_fd >= 0) close(m->nocache_fd);
    if (m->fd >= 0) close(m->fd);
    free(m);
}

/* ----------------------------------------------------------------------------
 * Sub-layer Implementations
 * ---------------------------------------------------------------------------- */

/* Parallel fused RMSNorm + activation quantization across the hc=4 Hyper-Connection streams */
typedef struct {
    const float      *res_hc;
    const float      *w_norm;
    float            *xn;
    q4_block_q8_0_t  *q80;
    q4_block_q8_k_t  *q8k;
    int               hc;
    int               H;
    float             eps;
} q4_hc_nq_ctx_t;

static void hc_norm_quant_worker(int tid, int n_threads, void *arg) {
    const q4_hc_nq_ctx_t *c = (const q4_hc_nq_ctx_t *)arg;
    const int H = c->H;
    for (int s = tid; s < c->hc; s += n_threads) {
        float *xs = c->xn + (size_t)s * H;
        rms_norm_f32(c->res_hc + (size_t)s * H, c->w_norm + (size_t)s * H, xs, H, c->eps);
        if (c->q80) q4_quantize_q8_0(xs, c->q80 + (size_t)s * (H / QK8_0), H);
        if (c->q8k) q4_quantize_q8_k(xs, c->q8k + (size_t)s * (H / QK_K),  H);
    }
}

static void run_hc_mix(
    q4_model_t *m,
    const q4_tensor_t *w_norm,
    const q4_tensor_t *w_down,
    const q4_tensor_t *w_up,
    int has_inject,
    float *out_mixed,
    float *out_inject) {
    const int H = (int)m->hp.hidden_size;
    const int hc = (int)m->hp.hc_count;
    const int hc_dim = hc * H;
    const int lr = (int)m->hp.hc_low_rank;
    const float inv_hc = 1.0f / (float)hc;

    int down_q8k = q4_dtype_needs_q8k(w_down->dtype);
    int down_q80 = q4_dtype_needs_q80(w_down->dtype);
    q4_hc_nq_ctx_t nq = {
        .res_hc = m->res_hc,
        .w_norm = (const float *)w_norm->data,
        .xn     = m->xn,
        .q80    = down_q80 ? m->scratch_q8_0 : NULL,
        .q8k    = down_q8k ? m->scratch_q8_k : NULL,
        .hc     = hc,
        .H      = H,
        .eps    = m->hp.rms_norm_eps,
    };
    if (m->pool && H >= 512 && hc >= 2) {
        q4_pool_run(m->pool, hc_norm_quant_worker, &nq);
    } else {
        hc_norm_quant_worker(0, 1, &nq);
    }

    int out_rows = has_inject ? (lr + hc) : lr;
    q4_matvec_prequant(m->pool, w_down->dtype, w_down->data, m->xn,
                       nq.q80, nq.q8k, m->hc_lo_inj, out_rows, hc_dim);

    int i = 0;
    float32x4_t vinv = vdupq_n_f32(inv_hc);
    for (; i + 3 < lr; i += 4) {
        vst1q_f32(m->hc_lo_inj + i, q4_neon_silu(vmulq_f32(vld1q_f32(m->hc_lo_inj + i), vinv)));
    }
    for (; i < lr; i++) {
        m->hc_lo_inj[i] = fast_silu(m->hc_lo_inj[i] * inv_hc);
    }
    if (has_inject && out_inject) {
        for (int c = 0; c < hc; c++) {
            out_inject[c] = m->hc_lo_inj[lr + c] * inv_hc;
        }
    }

    /* Quantize low-rank vector (lr=256 -> 1 single Q8_K block!) and run fused parallel W_up + sigmoid + mix */
    q4_block_q8_0_t *up_q80 = NULL;
    q4_block_q8_k_t *up_q8k = NULL;
    if (q4_dtype_needs_q8k(w_up->dtype)) {
        up_q8k = m->scratch_q8_k;
        q4_quantize_q8_k(m->hc_lo_inj, up_q8k, lr);
    } else if (q4_dtype_needs_q80(w_up->dtype)) {
        up_q80 = m->scratch_q8_0;
        q4_quantize_q8_0(m->hc_lo_inj, up_q80, lr);
    }
    q4_hc_up_sigmoid_mix(m->pool, w_up->dtype, w_up->data, m->hc_lo_inj, up_q80, up_q8k, m->xn, out_mixed, hc, H, lr);
}

static void run_hc_combine(q4_model_t *m, const float * restrict block_out, const float * restrict inject) {
    const int H = (int)m->hp.hidden_size;
    const int hc = (int)m->hp.hc_count;
    for (int c = 0; c < hc; c++) {
        float w = 2.0f * fast_sigmoid(inject[c]);
        float *rc = m->res_hc + c * H;
        float32x4_t vw = vdupq_n_f32(w);
        int d = 0;
        for (; d + 3 < H; d += 4) {
            vst1q_f32(rc + d, vfmaq_f32(vld1q_f32(rc + d), vld1q_f32(block_out + d), vw));
        }
        for (; d < H; d++) rc[d] += w * block_out[d];
    }
}

/* PLE / Engram Injection at Layer 1 (exact qwen4exp.cpp lines 1559-1643) */
static void run_ple_layer(q4_model_t *m, const q4_layer_t *L, const float *ple_emb) {
    const int H = (int)m->hp.hidden_size;
    const int hc = (int)m->hp.hc_count;
    const int hc_dim = hc * H;
    const float eps = m->hp.rms_norm_eps;

    q4_matvec(m->pool, L->ple_key.dtype,   L->ple_key.data,   ple_emb, m->ple_key_buf, hc_dim, H, m->scratch_q8_k);
    q4_matvec(m->pool, L->ple_value.dtype, L->ple_value.data, ple_emb, m->ple_val_buf, H,      H, m->scratch_q8_k);

    grouped_rms_norm_f32(m->ple_key_buf, (const float *)L->ple_norm_key.data,   m->ple_key_buf, hc, H, eps);
    grouped_rms_norm_f32(m->res_hc,      (const float *)L->ple_norm_query.data, m->ple_q_buf,   hc, H, eps);

    const float inv_sqrt_h = 1.0f / sqrtf((float)H);
    for (int c = 0; c < hc; c++) {
        float s = q4_vec_dot_f32(H, m->ple_key_buf + c * H, m->ple_q_buf + c * H) * inv_sqrt_h;
        float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        float gate = fast_sigmoid(sgn * mag);
        float *gc = m->ple_gated + c * H;
        for (int d = 0; d < H; d++) gc[d] = m->ple_val_buf[d] * gate;
    }

    grouped_rms_norm_f32(m->ple_gated, (const float *)L->ple_norm_conv.data, m->ple_conv_in, hc, H, eps);

    /* Dilated causal depthwise conv1d: kernel=4, dilation=3, hist_len=9 */
    const int K = (int)m->hp.ple_conv_kernel; /* 4 */
    const int dil = (int)m->hp.ple_ngram_size; /* 3 */
    const int HL = m->ple_conv_hist_len;       /* 9 */
    const int head = m->ple_conv_head;
    const float *w = L->ple_conv1d_f32;

    const float *taps[8];
    for (int k = 0; k < K - 1; k++) {
        int slot = (head + k * dil) % HL;
        taps[k] = m->ple_conv_hist + (size_t)slot * hc_dim;
    }
    taps[K - 1] = m->ple_conv_in;

    for (int i = 0; i < hc_dim; i++) {
        const float *wi = w + (size_t)i * K;
        float sum = 0.0f;
        for (int k = 0; k < K; k++) sum += wi[k] * taps[k][i];
        m->ple_conv_out[i] = sum;
    }
    {
        int i = 0;
        for (; i + 3 < hc_dim; i += 4) {
            vst1q_f32(m->ple_conv_out + i, q4_neon_silu(vld1q_f32(m->ple_conv_out + i)));
        }
        for (; i < hc_dim; i++) m->ple_conv_out[i] = fast_silu(m->ple_conv_out[i]);
    }

    /* Update ring buffer with current ple_conv_in */
    memcpy(m->ple_conv_hist + (size_t)head * hc_dim, m->ple_conv_in, (size_t)hc_dim * sizeof(float));
    m->ple_conv_head = (head + 1) % HL;

    /* Residual update: res_hc += ple_gated + silu(conv_out) */
    for (int i = 0; i < hc_dim; i++) {
        m->res_hc[i] += m->ple_gated[i] + m->ple_conv_out[i];
    }
}

/* Gated DeltaNet Recurrent State Update (Parallel over 32 value heads, NEON FMA) */
typedef struct {
    q4_model_t       *m;
    const q4_layer_t *L;
    int               il;
    const float      *q;
    const float      *k;
    const float      *v;
    const float      *z;
    const float      *beta;
    const float      *g;
    float            *out;
    _Alignas(128) atomic_int next_head;
} q4_gdn_ctx_t;

static void gdn_heads_worker(int tid, int n_threads, void *arg) {
    q4_gdn_ctx_t *c = (q4_gdn_ctx_t *)arg;
    const q4_hparams_t *hp = &c->m->hp;
    const int nv = (int)hp->ssm_n_v_heads;
    const int nk = (int)hp->ssm_n_k_heads;
    const int d  = (int)hp->ssm_state_size; /* 128 */
    const int rep = nv / nk;                /* 2 */
    const float *ssm_norm = (const float *)c->L->ssm_norm.data;
    const float eps = hp->rms_norm_eps;

    int h0 = (nv * tid) / n_threads;
    int h1 = (nv * (tid + 1)) / n_threads;
    const int dynamic = (n_threads > 4);

    float kv_mem[256];
    float delta[256];

    for (int iter = 0; ; iter++) {
        int vh = dynamic ? atomic_fetch_add_explicit(&c->next_head, 1, memory_order_relaxed) : (h0 + iter);
        if (vh >= (dynamic ? nv : h1)) break;
        /* GGUF _LinearAttentionVReorderBase (Qwen3.5/Qwen4Exp) stores V/Z/alpha/beta in tiled order:
         * [k0_v0, k1_v1, ..., k(nk-1)_v(nk-1), k0_v(nk), ...] so kh = vh % nk! */
        const int kh = vh % nk;
        (void)rep;
        const float *qh = c->q + kh * d;
        const float *khp = c->k + kh * d;
        const float *vhp = c->v + vh * d;
        const float *zhp = c->z + vh * d;
        float *S = c->m->ssm_state[c->il] + (size_t)vh * d * d;
        float *oh = c->out + vh * d;

        const float decay = expf(c->g[vh]);
        const float beta  = c->beta[vh];
        const float32x4_t vdec = vdupq_n_f32(decay);

        /* Pass 1: S *= decay and kv_mem = S^T @ k (fused single memory pass!) */
        memset(kv_mem, 0, (size_t)d * sizeof(float));
        for (int ki = 0; ki < d; ki++) {
            float *row = S + (size_t)ki * d;
            float32x4_t vk = vdupq_n_f32(khp[ki]);
            for (int j = 0; j < d; j += 4) {
                float32x4_t sv = vmulq_f32(vld1q_f32(row + j), vdec);
                vst1q_f32(row + j, sv);
                float32x4_t acc = vld1q_f32(kv_mem + j);
                vst1q_f32(kv_mem + j, vfmaq_f32(acc, sv, vk));
            }
        }

        /* delta = (v - kv_mem) * beta */
        for (int j = 0; j < d; j++) {
            delta[j] = (vhp[j] - kv_mem[j]) * beta;
        }

        /* Pass 2: S += k * delta^T and oh = S^T @ q (fused single memory pass!) */
        memset(oh, 0, (size_t)d * sizeof(float));
        for (int ki = 0; ki < d; ki++) {
            float *row = S + (size_t)ki * d;
            float32x4_t vk = vdupq_n_f32(khp[ki]);
            float32x4_t vq = vdupq_n_f32(qh[ki]);
            for (int j = 0; j < d; j += 4) {
                float32x4_t sv = vfmaq_f32(vld1q_f32(row + j), vk, vld1q_f32(delta + j));
                vst1q_f32(row + j, sv);
                float32x4_t oa = vld1q_f32(oh + j);
                vst1q_f32(oh + j, vfmaq_f32(oa, sv, vq));
            }
        }

        /* Gated RMSNorm with sigmoid output gate (NEON 4-wide sigmoid!) */
        rms_norm_f32(oh, ssm_norm, oh, d, eps);
        int j = 0;
        for (; j + 3 < d; j += 4) {
            vst1q_f32(oh + j, vmulq_f32(vld1q_f32(oh + j), q4_neon_sigmoid(vld1q_f32(zhp + j))));
        }
        for (; j < d; j++) {
            oh[j] *= fast_sigmoid(zhp[j]);
        }
    }
}

static void run_gated_deltanet(q4_model_t *m, const q4_layer_t *L, int il) {
    const q4_hparams_t *hp = &m->hp;
    const int H = (int)hp->hidden_size;
    const int d = (int)hp->ssm_state_size;
    const int nk = (int)hp->ssm_n_k_heads;
    const int nv = (int)hp->ssm_n_v_heads;
    const int key_dim  = nk * d;
    const int val_dim  = nv * d;
    const int conv_dim = 2 * key_dim + val_dim;

    /* Pre-quantize cur ONLY for the formats actually needed by qkv_gate / beta_alpha */
    if (q4_dtype_needs_q8k(L->attn_qkv_gate.dtype) || q4_dtype_needs_q8k(L->ssm_beta_alpha.dtype)) {
        q4_quantize_q8_k(m->cur, m->scratch_q8_k, H);
    }
    if (q4_dtype_needs_q80(L->attn_qkv_gate.dtype) || q4_dtype_needs_q80(L->ssm_beta_alpha.dtype)) {
        q4_quantize_q8_0(m->cur, m->scratch_q8_0, H);
    }

    q4_matvec_prequant(m->pool, L->attn_qkv_gate.dtype, L->attn_qkv_gate.data,
                       m->cur, m->scratch_q8_0, m->scratch_q8_k, m->qkvz, conv_dim + val_dim, H);
    q4_matvec_prequant(m->pool, L->ssm_beta_alpha.dtype, L->ssm_beta_alpha.data,
                       m->cur, m->scratch_q8_0, m->scratch_q8_k, m->ba_buf, 2 * nv, H);

    const float *qkv_mixed = m->qkvz;
    const float *z         = m->qkvz + conv_dim;

    float beta[64], g[64];
    const float *ssm_a  = (const float *)L->ssm_a.data;
    const float *ssm_dt = (const float *)L->ssm_dt_bias.data;
    for (int vh = 0; vh < nv; vh++) {
        beta[vh] = fast_sigmoid(m->ba_buf[vh]);
        float alpha = m->ba_buf[nv + vh];
        g[vh] = fast_softplus(alpha + ssm_dt[vh]) * ssm_a[vh];
    }

    /* Causal depthwise conv1d (kernel=4, history=3) + SiLU */
    const int K = (int)hp->ssm_conv_kernel; /* 4 */
    const int HL = K - 1;                   /* 3 */
    const int head = m->ssm_conv_head[il];
    const float *w = (const float *)L->ssm_conv1d.data;

    const float *t0 = m->ssm_conv_hist[il] + (size_t)((head + 0) % HL) * conv_dim;
    const float *t1 = m->ssm_conv_hist[il] + (size_t)((head + 1) % HL) * conv_dim;
    const float *t2 = m->ssm_conv_hist[il] + (size_t)((head + 2) % HL) * conv_dim;

    for (int i = 0; i < conv_dim; i++) {
        const float *wi = w + (size_t)i * K;
        m->conv_out[i] = wi[0] * t0[i] + wi[1] * t1[i] + wi[2] * t2[i] + wi[3] * qkv_mixed[i];
    }
    {
        int i = 0;
        for (; i + 3 < conv_dim; i += 4) {
            vst1q_f32(m->conv_out + i, q4_neon_silu(vld1q_f32(m->conv_out + i)));
        }
        for (; i < conv_dim; i++) m->conv_out[i] = fast_silu(m->conv_out[i]);
    }
    memcpy(m->ssm_conv_hist[il] + (size_t)head * conv_dim, qkv_mixed, (size_t)conv_dim * sizeof(float));
    m->ssm_conv_head[il] = (head + 1) % HL;

    float *q = m->conv_out;
    float *k = m->conv_out + key_dim;
    float *v = m->conv_out + 2 * key_dim;

    /* L2 norm on Q and K heads, plus Q scaling by 1/sqrt(d) */
    const float q_scale = 1.0f / sqrtf((float)d);
    for (int kh = 0; kh < nk; kh++) {
        l2_norm_f32(q + kh * d, d, hp->rms_norm_eps);
        l2_norm_f32(k + kh * d, d, hp->rms_norm_eps);
        float *qh = q + kh * d;
        for (int j = 0; j < d; j++) qh[j] *= q_scale;
    }

    q4_gdn_ctx_t gctx = {
        .m = m, .L = L, .il = il,
        .q = q, .k = k, .v = v, .z = z, .beta = beta, .g = g,
        .out = m->ssm_out_buf,
    };
    atomic_init(&gctx.next_head, 0);
    q4_pool_run(m->pool, gdn_heads_worker, &gctx);

    void *sc = q4_dtype_needs_q8k(L->ssm_out.dtype) ? (void *)m->scratch_q8_k : (void *)m->scratch_q8_0;
    q4_matvec(m->pool, L->ssm_out.dtype, L->ssm_out.data, m->ssm_out_buf, m->block_out, H, val_dim, sc);
}

/* Qwen Sparse Attention (QSA) + Chunk-4 Indexer */
typedef struct {
    uint16_t *k_cache;
    uint16_t *v_cache;
    float    *idx_raw_k;
    float    *idx_pooled_k;
} q4_qsa_cache_t;

typedef struct {
    const q4_model_t *m;
    const uint16_t   *k_cache;
    const uint16_t   *v_cache;
    int               n_sel;
    const int32_t    *sel_cells;
    float             scale;
    _Alignas(128) atomic_int next_head;
} q4_qsa_ctx_t;

static void qsa_heads_worker(int tid, int n_threads, void *arg) {
    q4_qsa_ctx_t *c = (q4_qsa_ctx_t *)arg;
    const q4_model_t   *m = c->m;
    const q4_hparams_t *hp = &m->hp;
    const int n_heads   = (int)hp->n_heads;
    const int n_kv      = (int)hp->n_kv_heads;
    const int hd        = (int)hp->head_dim;
    const int kv_group  = n_heads / n_kv;
    const uint16_t *k_cache = c->k_cache;
    const uint16_t *v_cache = c->v_cache;

    int h0 = (n_heads * tid) / n_threads;
    int h1 = (n_heads * (tid + 1)) / n_threads;
    const int dynamic = (n_threads > 4);

    /* Streaming FlashAttention-style online softmax (zero O(seq_len) score buffer needed!) */
    for (int iter = 0; ; iter++) {
        int h = dynamic ? atomic_fetch_add_explicit(&c->next_head, 1, memory_order_relaxed) : (h0 + iter);
        if (h >= (dynamic ? n_heads : h1)) break;
        const int kvh = h / kv_group;
        const float *qh = m->q_buf + h * hd;
        float *oh = m->attn_out_buf + h * hd;
        memset(oh, 0, (size_t)hd * sizeof(float));

        float max_s = -INFINITY;
        float sum_exp = 0.0f;

        for (int si = 0; si < c->n_sel; si++) {
            int cell = c->sel_cells[si];
            const uint16_t *kc = k_cache + ((size_t)cell * n_kv + kvh) * hd;
            const uint16_t *vc = v_cache + ((size_t)cell * n_kv + kvh) * hd;

            float score = q4_vec_dot_f16(hd, kc, qh) * c->scale;
            if (score > max_s) {
                float rescale = (max_s == -INFINITY) ? 0.0f : expf(max_s - score);
                sum_exp = sum_exp * rescale + 1.0f;
                max_s = score;
                float32x4_t vr = vdupq_n_f32(rescale);
                int j = 0;
                for (; j + 7 < hd; j += 8) {
                    float16x8_t vh16 = vld1q_f16((const __fp16 *)(vc + j));
                    vst1q_f32(oh + j + 0, vfmaq_f32(vcvt_f32_f16(vget_low_f16(vh16)),  vld1q_f32(oh + j + 0), vr));
                    vst1q_f32(oh + j + 4, vfmaq_f32(vcvt_f32_f16(vget_high_f16(vh16)), vld1q_f32(oh + j + 4), vr));
                }
                for (; j < hd; j++) oh[j] = oh[j] * rescale + q4_fp16_to_fp32(vc[j]);
            } else {
                float p = expf(score - max_s);
                sum_exp += p;
                float32x4_t vp = vdupq_n_f32(p);
                int j = 0;
                for (; j + 7 < hd; j += 8) {
                    float16x8_t vh16 = vld1q_f16((const __fp16 *)(vc + j));
                    vst1q_f32(oh + j + 0, vfmaq_f32(vld1q_f32(oh + j + 0), vcvt_f32_f16(vget_low_f16(vh16)),  vp));
                    vst1q_f32(oh + j + 4, vfmaq_f32(vld1q_f32(oh + j + 4), vcvt_f32_f16(vget_high_f16(vh16)), vp));
                }
                for (; j < hd; j++) oh[j] += p * q4_fp16_to_fp32(vc[j]);
            }
        }
        float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        const float *gh = m->gate_buf + h * hd;
        float32x4_t vinv = vdupq_n_f32(inv);
        int j = 0;
        for (; j + 3 < hd; j += 4) {
            vst1q_f32(oh + j, vmulq_f32(vmulq_f32(vld1q_f32(oh + j), vinv), q4_neon_sigmoid(vld1q_f32(gh + j))));
        }
        for (; j < hd; j++) {
            oh[j] = (oh[j] * inv) * fast_sigmoid(gh[j]);
        }
    }
}

typedef struct { float score; int32_t idx; } q4_score_idx_t;
static int cmp_score_desc(const void *a, const void *b) {
    float sa = ((const q4_score_idx_t *)a)->score;
    float sb = ((const q4_score_idx_t *)b)->score;
    return (sb > sa) - (sb < sa);
}

static void run_qsa_attention_ex(q4_model_t *m, const q4_layer_t *L, const q4_qsa_cache_t *cache, int pos, int rope_offset) {
    const q4_hparams_t *hp = &m->hp;
    const int H        = (int)hp->hidden_size;
    const int n_heads  = (int)hp->n_heads;
    const int n_kv     = (int)hp->n_kv_heads;
    const int hd       = (int)hp->head_dim;
    const int rope_dim = (int)hp->rope_dim;
    const int half_r   = rope_dim / 2;
    const int rope_pos = pos + rope_offset;
    const int idx_dim  = (int)hp->indexer_head_dim;
    const int idx_h    = (int)hp->indexer_n_heads;
    const int comp     = (int)hp->indexer_compress;

    /* 1. Update QSA Indexer raw key cache & pool newly completed 4-token blocks */
    float *k_raw = cache->idx_raw_k + (size_t)pos * idx_dim;
    q4_matvec(m->pool, L->indexer_k_proj.dtype, L->indexer_k_proj.data, m->cur, k_raw, idx_dim, H, m->scratch_q8_k);

    if (((pos + 1) % comp) == 0) {
        int b = pos / comp;
        float *pk = cache->idx_pooled_k + (size_t)b * idx_dim;
        memset(pk, 0, (size_t)idx_dim * sizeof(float));
        for (int c = 0; c < comp; c++) {
            const float *rk = cache->idx_raw_k + (size_t)(b * comp + c) * idx_dim;
            for (int j = 0; j < idx_dim; j++) pk[j] += rk[j];
        }
        float inv_c = 1.0f / (float)comp;
        for (int j = 0; j < idx_dim; j++) pk[j] *= inv_c;
        rms_norm_f32(pk, (const float *)L->indexer_k_norm.data, pk, idx_dim, hp->rms_norm_eps);
        int b_pos = b * comp + rope_offset;
        apply_partial_rope(pk, m->rope_cos + (size_t)b_pos * half_r, m->rope_sin + (size_t)b_pos * half_r, rope_dim);
    }

    /* Select KV cells: dense if pos+1 <= budget, else top-(budget/comp) compressed blocks + tail */
    int n_sel = 0;
    const int budget = (int)hp->indexer_top_k;
    if (pos + 1 <= budget) {
        for (int t = 0; t <= pos; t++) m->sel_cells[n_sel++] = t;
    } else {
        q4_matvec(m->pool, L->indexer_q_proj.dtype, L->indexer_q_proj.data, m->cur, m->idx_q_buf, idx_h * idx_dim, H, m->scratch_q8_k);
        const float *cos_p = m->rope_cos + (size_t)rope_pos * half_r;
        const float *sin_p = m->rope_sin + (size_t)rope_pos * half_r;
        for (int h = 0; h < idx_h; h++) {
            float *qh = m->idx_q_buf + h * idx_dim;
            rms_norm_f32(qh, (const float *)L->indexer_q_norm.data, qh, idx_dim, hp->rms_norm_eps);
            apply_partial_rope(qh, cos_p, sin_p, rope_dim);
        }
        int n_blocks = (pos + 1) / comp;
        float inv_s = 1.0f / sqrtf((float)idx_dim);
        q4_score_idx_t *si_arr = (q4_score_idx_t *)malloc((size_t)n_blocks * sizeof(q4_score_idx_t));
        for (int b = 0; b < n_blocks; b++) {
            const float *pk = cache->idx_pooled_k + (size_t)b * idx_dim;
            float sc = 0.0f;
            for (int h = 0; h < idx_h; h++) {
                float dot = q4_vec_dot_f32(idx_dim, m->idx_q_buf + h * idx_dim, pk);
                if (dot > 0.0f) sc += dot;
            }
            si_arr[b].score = sc * inv_s;
            si_arr[b].idx   = b;
        }
        qsort(si_arr, (size_t)n_blocks, sizeof(q4_score_idx_t), cmp_score_desc);
        int top_b = budget / comp;
        if (top_b > n_blocks) top_b = n_blocks;
        for (int i = 0; i < top_b; i++) {
            int base_c = si_arr[i].idx * comp;
            for (int c = 0; c < comp; c++) m->sel_cells[n_sel++] = base_c + c;
        }
        free(si_arr);
        /* Always append incomplete tail cells */
        for (int t = n_blocks * comp; t <= pos; t++) m->sel_cells[n_sel++] = t;
    }

    /* 2. Q (interleaved with gate), K, V projections (quantize only formats actually needed!) */
    if (q4_dtype_needs_q8k(L->attn_q.dtype) || q4_dtype_needs_q8k(L->attn_k.dtype) || q4_dtype_needs_q8k(L->attn_v.dtype)) {
        q4_quantize_q8_k(m->cur, m->scratch_q8_k, H);
    }
    if (q4_dtype_needs_q80(L->attn_q.dtype) || q4_dtype_needs_q80(L->attn_k.dtype) || q4_dtype_needs_q80(L->attn_v.dtype)) {
        q4_quantize_q8_0(m->cur, m->scratch_q8_0, H);
    }
    q4_matvec_prequant(m->pool, L->attn_q.dtype, L->attn_q.data, m->cur, m->scratch_q8_0, m->scratch_q8_k, m->qkvz,  n_heads * hd * 2, H);
    q4_matvec_prequant(m->pool, L->attn_k.dtype, L->attn_k.data, m->cur, m->scratch_q8_0, m->scratch_q8_k, m->k_buf, n_kv * hd,        H);
    q4_matvec_prequant(m->pool, L->attn_v.dtype, L->attn_v.data, m->cur, m->scratch_q8_0, m->scratch_q8_k, m->v_buf, n_kv * hd,        H);

    /* Unpack interleaved [Q | gate] per head, apply QK RMSNorm + Partial RoPE */
    const float *cos_p = m->rope_cos + (size_t)rope_pos * half_r;
    const float *sin_p = m->rope_sin + (size_t)rope_pos * half_r;
    for (int h = 0; h < n_heads; h++) {
        float *qh = m->q_buf + h * hd;
        float *gh = m->gate_buf + h * hd;
        memcpy(qh, m->qkvz + (size_t)h * 2 * hd,      (size_t)hd * sizeof(float));
        memcpy(gh, m->qkvz + (size_t)h * 2 * hd + hd, (size_t)hd * sizeof(float));
        rms_norm_f32(qh, (const float *)L->attn_q_norm.data, qh, hd, hp->rms_norm_eps);
        apply_partial_rope(qh, cos_p, sin_p, rope_dim);
    }
    uint16_t *k_dst = cache->k_cache + (size_t)pos * n_kv * hd;
    uint16_t *v_dst = cache->v_cache + (size_t)pos * n_kv * hd;
    for (int kvh = 0; kvh < n_kv; kvh++) {
        float *kh = m->k_buf + kvh * hd;
        const float *vh = m->v_buf + kvh * hd;
        rms_norm_f32(kh, (const float *)L->attn_k_norm.data, kh, hd, hp->rms_norm_eps);
        apply_partial_rope(kh, cos_p, sin_p, rope_dim);
        for (int j = 0; j < hd; j++) {
            k_dst[kvh * hd + j] = q4_fp32_to_fp16(kh[j]);
            v_dst[kvh * hd + j] = q4_fp32_to_fp16(vh[j]);
        }
    }

    /* 3. Parallel GQA attention + sigmoid gate */
    q4_qsa_ctx_t actx = {
        .m = m, .k_cache = cache->k_cache, .v_cache = cache->v_cache,
        .n_sel = n_sel, .sel_cells = m->sel_cells,
        .scale = 1.0f / sqrtf((float)hd),
    };
    atomic_init(&actx.next_head, 0);
    q4_pool_run(m->pool, qsa_heads_worker, &actx);

    /* 4. Output projection */
    void *sc = q4_dtype_needs_q8k(L->attn_output.dtype) ? (void *)m->scratch_q8_k : (void *)m->scratch_q8_0;
    q4_matvec(m->pool, L->attn_output.dtype, L->attn_output.data, m->attn_out_buf, m->block_out, H, n_heads * hd, sc);
}

static void run_qsa_attention(q4_model_t *m, const q4_layer_t *L, int il) {
    q4_qsa_cache_t cache = {
        .k_cache      = m->k_cache[il],
        .v_cache      = m->v_cache[il],
        .idx_raw_k    = m->idx_raw_k[il],
        .idx_pooled_k = m->idx_pooled_k[il],
    };
    run_qsa_attention_ex(m, L, &cache, m->pos, 0);
}

/* Dynamic Per-Layer Hot-Expert Cache helpers (q4bin v2: 1 contiguous 16KB-aligned region per expert!) */
static inline void prefetch_expert_mmap(const q4_model_t *m, const q4_layer_t *L, int e) {
    if (!m->expert_prefetch || L->exps_pinned) return;
    const size_t pm = m->page_size - 1U;
    const size_t stride = (size_t)L->ffn_gate_exps.expert_stride;
    uintptr_t a0 = (uintptr_t)((const uint8_t *)L->ffn_gate_exps.data + (size_t)e * stride);
    uintptr_t a1 = a0 + stride;
    uintptr_t p0 = a0 & ~pm;
    uintptr_t p1 = (a1 + pm) & ~pm;
    madvise((void *)p0, (size_t)(p1 - p0), MADV_WILLNEED);
}

/* Thread-safe parallel fill of a single expert's contiguous [gate|up|down] into its RAM cache slot:
 * q4bin v2 reduces this from 3 random seeks + 3 memcpy + 3 madvise to ONE contiguous DMA read,
 * ONE memcpy, and ONE page-exact MADV_DONTNEED releasing 100% of clean mmap pages! */
static inline void exp_cache_fill_slot(const q4_model_t *m, const q4_layer_t *L, int e, int slot) {
    const q4_exp_cache_t *ec = &L->exp_cache;
    uint8_t *dst = ec->pool + (size_t)slot * ec->slot_bytes;
    const size_t stride = (size_t)L->ffn_gate_exps.expert_stride;

    prefetch_expert_mmap(m, L, e);
    memcpy(dst, (const uint8_t *)L->ffn_gate_exps.data + (size_t)e * stride, ec->slot_bytes);

    /* Release 100% of this expert's 16KB-aligned mmap pages (0 double-caching, 0 neighbor spillover!) */
    const uint8_t *base = ec->mmap_base ? ec->mmap_base : (const uint8_t *)m->mmap_base;
    madvise_interior(base, L->ffn_gate_exps.file_offset + (uint64_t)e * stride, stride, m->page_size, MADV_DONTNEED);
}

/* Frequency-Gated Fill-Once Cross-Layer Hot-Expert Pinning on Main Thread:
 * Only admits experts once hits[e] >= min_hits (skipping one-off warmup experts!) until
 * `capacity` (e.g. 60/layer) slots are filled, then NEVER evicts (0 L2 page-cache thrash!). */
static int exp_cache_acquire(q4_exp_cache_t *ec, int e, int weight, int min_hits, int *needs_fill) {
    *needs_fill = 0;
    if (ec->capacity <= 0 || e < 0 || e >= 256) return -1;

    uint32_t nh = (uint32_t)ec->hits[e] + (uint32_t)weight;
    ec->hits[e] = (nh > 65535U) ? 65535U : (uint16_t)nh;

    int s = ec->exp_to_slot[e];
    if (s >= 0) {
        return s;
    }

    /* Admit into an empty slot only once this expert has proven recurring frequency */
    if (ec->used < ec->capacity && (int)ec->hits[e] >= min_hits) {
        s = ec->used++;
        ec->exp_to_slot[e] = (int16_t)s;
        ec->slot_to_exp[s] = (int16_t)e;
        *needs_fill = 1;
        return s;
    }

    /* Leave cold / one-off experts to macOS's L2 mmap page cache (0 eviction thrash!) */
    return -1;
}

/* Fused Single-Barrier Dynamic Work-Stealing MoE:
 * Runs ALL 8 routed experts + 1 shared expert (9 tasks total) in ONE barrier across 4 P-Cores!
 * Uses 4-row NEON fused dual gate+up SwiGLU, direct 4-row NEON weighted accumulation,
 * Dynamic Cross-Layer Hot-Expert RAM Cache, and parallel worker-side NVMe loading! */
typedef struct {
    q4_model_t       *m;
    const q4_layer_t *L;
    int               n_used;
    int               exp_ids[16];
    float             exp_w[16];
    int16_t           exp_slot[16];
    uint8_t           exp_fill[16];
    float             sh_gate;
    _Alignas(128) atomic_int next_task;
} q4_moe_ctx_t;

static void moe_experts_worker(int tid, int n_threads, void *arg) {
    (void)n_threads;
    q4_moe_ctx_t *c = (q4_moe_ctx_t *)arg;
    q4_model_t *m = c->m;
    const q4_layer_t *L = c->L;
    const int H     = (int)m->hp.hidden_size;
    const int FF    = (int)m->hp.moe_ff_size;
    const int sh_ff = (int)m->hp.shared_ff_size;
    const int total_tasks = c->n_used + 1; /* 0 = shared expert, 1..n_used = routed experts */

    float           *acc  = m->moe_thr_acc[tid];
    float           *gate = m->moe_thr_gate[tid];
    float           *up   = m->moe_thr_up[tid];
    q4_block_q8_k_t *hq8k = m->moe_thr_q8k[tid];
    q4_block_q8_0_t *hq80 = m->moe_thr_q80[tid];
    memset(acc, 0, (size_t)H * sizeof(float));

    for (;;) {
        int k = atomic_fetch_add_explicit(&c->next_task, 1, memory_order_relaxed);
        if (k >= total_tasks) break;

        if (k == 0) {
            /* Task 0: Run RAM-hot Sigmoid-Gated Shared Expert FIRST so compute overlaps
             * with parallel worker-side NVMe reads for any cold routed experts! */
            if (L->ffn_gate_shexp.dtype == L->ffn_up_shexp.dtype) {
                q4_dual_matvec_swiglu(L->ffn_gate_shexp.dtype, L->ffn_gate_shexp.data, L->ffn_up_shexp.data,
                                      m->cur, m->scratch_q8_0, m->scratch_q8_k, gate, sh_ff, H);
            } else {
                q4_matvec_prequant(NULL, L->ffn_gate_shexp.dtype, L->ffn_gate_shexp.data, m->cur, m->scratch_q8_0, m->scratch_q8_k, gate, sh_ff, H);
                q4_matvec_prequant(NULL, L->ffn_up_shexp.dtype,   L->ffn_up_shexp.data,   m->cur, m->scratch_q8_0, m->scratch_q8_k, up,   sh_ff, H);
                for (int i = 0; i < sh_ff; i++) gate[i] = fast_silu(gate[i]) * up[i];
            }

            if (q4_dtype_needs_q8k(L->ffn_down_shexp.dtype))      q4_quantize_q8_k(gate, hq8k, sh_ff);
            else if (q4_dtype_needs_q80(L->ffn_down_shexp.dtype)) q4_quantize_q8_0(gate, hq80, sh_ff);

            q4_matvec_acc(L->ffn_down_shexp.dtype, L->ffn_down_shexp.data, gate, hq80, hq8k, c->sh_gate, acc, H, sh_ff);
        } else {
            /* Tasks 1..n_used: Routed Expert (k - 1) */
            int r = k - 1;
            int e = c->exp_ids[r];
            float w = c->exp_w[r];
            int slot = c->exp_slot[r];
            const uint8_t *wg, *wu, *wd;

            if (slot >= 0) {
                if (c->exp_fill[r]) {
                    /* Parallel F_NOCACHE pread() into RAM cache slot (0 OS page-cache pollution!) */
                    exp_cache_fill_slot(m, L, e, slot);
                }
                const uint8_t *base = L->exp_cache.pool + (size_t)slot * L->exp_cache.slot_bytes;
                wg = base;
                wu = base + L->exp_cache.off_up;
                wd = base + L->exp_cache.off_down;
            } else {
                /* Cold miss: trigger MADV_WILLNEED in parallel on this worker thread (never stalls Main Thread!) */
                prefetch_expert_mmap(m, L, e);
                wg = (const uint8_t *)L->ffn_gate_exps.data + (size_t)e * L->ffn_gate_exps.expert_stride;
                wu = (const uint8_t *)L->ffn_up_exps.data   + (size_t)e * L->ffn_up_exps.expert_stride;
                wd = (const uint8_t *)L->ffn_down_exps.data + (size_t)e * L->ffn_down_exps.expert_stride;
            }

            if (L->ffn_gate_exps.dtype == L->ffn_up_exps.dtype) {
                q4_dual_matvec_swiglu(L->ffn_gate_exps.dtype, wg, wu, m->cur, m->scratch_q8_0, m->scratch_q8_k, gate, FF, H);
            } else {
                q4_matvec_prequant(NULL, L->ffn_gate_exps.dtype, wg, m->cur, m->scratch_q8_0, m->scratch_q8_k, gate, FF, H);
                q4_matvec_prequant(NULL, L->ffn_up_exps.dtype,   wu, m->cur, m->scratch_q8_0, m->scratch_q8_k, up,   FF, H);
                for (int i = 0; i < FF; i++) gate[i] = fast_silu(gate[i]) * up[i];
            }

            if (q4_dtype_needs_q8k(L->ffn_down_exps.dtype))      q4_quantize_q8_k(gate, hq8k, FF);
            else if (q4_dtype_needs_q80(L->ffn_down_exps.dtype)) q4_quantize_q8_0(gate, hq80, FF);

            q4_matvec_acc(L->ffn_down_exps.dtype, wd, gate, hq80, hq8k, w, acc, H, FF);
        }
    }
}

static void run_moe_ffn(q4_model_t *m, q4_layer_t *L) {
    const int H      = (int)m->hp.hidden_size;
    const int n_exp  = (int)m->hp.n_experts;
    const int n_used = (int)m->hp.n_experts_used;

    /* 1. Router logits -> Softmax -> Top-K + Renormalize */
    q4_matvec(m->pool, L->ffn_gate_inp.dtype, L->ffn_gate_inp.data, m->cur, m->router_logits, n_exp, H, m->scratch_q8_0);
    softmax_f32(m->router_logits, n_exp);

    q4_moe_ctx_t mctx;
    mctx.m = m;
    mctx.L = L;
    mctx.n_used = n_used;
    mctx.sh_gate = fast_sigmoid(q4_vec_dot_f32(H, (const float *)L->ffn_gate_inp_shexp.data, m->cur));
    atomic_init(&mctx.next_task, 0);

    for (int k = 0; k < n_used; k++) {
        int best = -1;
        float best_v = -1.0f;
        for (int e = 0; e < n_exp; e++) {
            if (m->router_logits[e] > best_v) {
                best_v = m->router_logits[e];
                best = e;
            }
        }
        mctx.exp_ids[k] = best;
        mctx.exp_w[k]   = best_v;
        m->router_logits[best] = -2.0f;
    }
    float w_sum = 0.0f;
    for (int k = 0; k < n_used; k++) w_sum += mctx.exp_w[k];
    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
    for (int k = 0; k < n_used; k++) mctx.exp_w[k] *= inv_w;

    /* 1b. Resolve Dynamic Hot-Expert RAM Cache slots on Main Thread (0 syscalls, 0 locks in workers!) */
    if (L->exp_cache.capacity > 0) {
        /* Pass 1: pin all already-cached hits so no miss in this token can evict an active hit */
        for (int k = 0; k < n_used; k++) {
            int s = L->exp_cache.exp_to_slot[mctx.exp_ids[k]];
            if (s >= 0) L->exp_cache.slot_pinned[s] = 1;
        }
        /* Pass 2: lookup / frequency-gated fill-once admit */
        int mh = (m->exp_cache_min_hits > 0) ? m->exp_cache_min_hits : 1;
        for (int k = 0; k < n_used; k++) {
            int fill = 0;
            int s = exp_cache_acquire(&L->exp_cache, mctx.exp_ids[k], 1, mh, &fill);
            mctx.exp_slot[k] = (int16_t)s;
            mctx.exp_fill[k] = (uint8_t)fill;
            m->exp_cache_total++;
            if (s >= 0 && !fill) m->exp_cache_hits++;
        }
    } else {
        for (int k = 0; k < n_used; k++) {
            mctx.exp_slot[k] = -1;
            mctx.exp_fill[k] = 0;
        }
    }

    /* 2. Quantize cur ONCE ONLY for formats actually needed by routed + shared experts */
    if (q4_dtype_needs_q8k(L->ffn_gate_exps.dtype) || q4_dtype_needs_q8k(L->ffn_up_exps.dtype) ||
        q4_dtype_needs_q8k(L->ffn_gate_shexp.dtype) || q4_dtype_needs_q8k(L->ffn_up_shexp.dtype)) {
        q4_quantize_q8_k(m->cur, m->scratch_q8_k, H);
    }
    if (!q4_dtype_needs_q80(L->ffn_gate_inp.dtype) &&
        (q4_dtype_needs_q80(L->ffn_gate_exps.dtype) || q4_dtype_needs_q80(L->ffn_up_exps.dtype) ||
         q4_dtype_needs_q80(L->ffn_gate_shexp.dtype) || q4_dtype_needs_q80(L->ffn_up_shexp.dtype))) {
        q4_quantize_q8_0(m->cur, m->scratch_q8_0, H);
    }

    /* 3. Execute ALL 8 routed experts + 1 shared expert across P-Cores in ONE single barrier! */
    q4_pool_run(m->pool, moe_experts_worker, &mctx);

    /* Unpin active cache slots */
    if (L->exp_cache.capacity > 0) {
        for (int k = 0; k < n_used; k++) {
            if (mctx.exp_slot[k] >= 0) L->exp_cache.slot_pinned[mctx.exp_slot[k]] = 0;
        }
    }

    /* Reduce thread accumulators into m->block_out (NEON) */
    int nt = q4_pool_nthreads(m->pool);
    memcpy(m->block_out, m->moe_thr_acc[0], (size_t)H * sizeof(float));
    for (int t = 1; t < nt; t++) {
        const float *at = m->moe_thr_acc[t];
        int i = 0;
        for (; i + 3 < H; i += 4) {
            vst1q_f32(m->block_out + i, vaddq_f32(vld1q_f32(m->block_out + i), vld1q_f32(at + i)));
        }
        for (; i < H; i++) m->block_out[i] += at[i];
    }
}

/* ----------------------------------------------------------------------------
 * Full Forward Pass (Single Token & Batch Prefill)
 * ---------------------------------------------------------------------------- */

static float *forward_internal(q4_model_t *m, int32_t token_id, const float *preloaded_ple_emb, int compute_logits) {
    if (m->pos >= m->max_ctx) {
        fprintf(stderr, "q4_forward_token: context limit %d reached!\n", m->max_ctx);
        return NULL;
    }
    const q4_hparams_t *hp = &m->hp;
    const int H  = (int)hp->hidden_size;
    const int hc = (int)hp->hc_count;

    /* 1. Kick off async SSD Engram prefetch BEFORE Layer 0 starts! */
    int use_async_ple = (m->engram != NULL && preloaded_ple_emb == NULL && hp->ple_n_heads > 0);
    if (use_async_ple) {
        q4_engram_prefetch_async(m->engram, token_id, m->prev_tok1, m->prev_tok2);
    }

    /* 2. Token embedding -> replicate across hc=4 residual streams */
    size_t emb_rb = q4_row_bytes(m->token_embd.dtype, (uint64_t)H);
    const uint8_t *emb_row = (const uint8_t *)m->token_embd.data + (size_t)token_id * emb_rb;
    q4_dequantize_row(m->token_embd.dtype, emb_row, m->cur, H);
    for (int c = 0; c < hc; c++) {
        memcpy(m->res_hc + c * H, m->cur, (size_t)H * sizeof(float));
    }

    /* 3. Execute all 40 transformer blocks */
    float inject[8];
    for (uint32_t il = 0; il < hp->n_layers; il++) {
        q4_layer_t *L = &m->layers[il];

        /* PLE / Engram at Layer 1 (before attn HC mix) */
        if (L->is_ple && (m->engram != NULL || preloaded_ple_emb != NULL)) {
            const float *ple_vec = preloaded_ple_emb;
            if (use_async_ple) {
                q4_engram_prefetch_wait(m->engram, m->ple_emb);
                ple_vec = m->ple_emb;
            }
            run_ple_layer(m, L, ple_vec);
        }

        /* Pre-Attention HC mix */
        run_hc_mix(m, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, 1, m->cur, inject);

        /* Sequence Mixer: Gated DeltaNet (30 layers) or QSA (10 layers) */
        if (L->is_recurrent) {
            run_gated_deltanet(m, L, (int)il);
        } else {
            run_qsa_attention(m, L, (int)il);
        }

        /* Post-Attention HC combine */
        run_hc_combine(m, m->block_out, inject);

        /* Pre-FFN HC mix */
        run_hc_mix(m, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, 1, m->cur, inject);

        /* MoE FFN + Shared Expert */
        run_moe_ffn(m, L);

        /* Post-FFN HC combine */
        run_hc_combine(m, m->block_out, inject);
    }

    /* Update sequence tracking */
    if (m->cached_toks && m->pos < m->max_ctx) m->cached_toks[m->pos] = token_id;
    m->prev_tok2 = m->prev_tok1;
    m->prev_tok1 = token_id;
    m->pos++;

    if (m->mtp) {
        /* If single-token forward is called directly while MTP is attached, keep prev_h up to date */
        memcpy(m->mtp->prev_h, m->res_hc, (size_t)hc * H * sizeof(float));
        m->mtp->has_prev_h = 1;
    }

    if (!compute_logits) return NULL;

    /* 4. Final Output HC mix (replaces output_norm) -> lm_head (selective hybrid 7T on 350MB RAM weight!) */
    run_hc_mix(m, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up, 0, m->cur, NULL);
    void *sc = q4_dtype_needs_q8k(m->output_weight.dtype) ? (void *)m->scratch_q8_k : (void *)m->scratch_q8_0;
    const int lm_t = (m->prefill_threads >= 7) ? 7 : m->prefill_threads;
    const int switch_lm = (lm_t > m->decode_threads && q4_pool_nthreads(m->pool) == m->decode_threads && (int)hp->vocab_size >= 16384);
    if (switch_lm) q4_pool_set_active(m->pool, lm_t);
    q4_matvec(m->pool, m->output_weight.dtype, m->output_weight.data, m->cur, m->logits, (int)hp->vocab_size, H, sc);
    if (switch_lm) q4_pool_set_active(m->pool, m->decode_threads);
    return m->logits;
}

float *q4_forward_token(q4_model_t *m, int32_t token_id, int compute_logits) {
    return forward_internal(m, token_id, NULL, compute_logits);
}

/* ============================================================================
 * Batched Prefill Pipeline (Chunk-64 Multi-Token GEMM + Token-Grouped MoE)
 * Reads all dense weights ONCE per chunk (up to 64x less RAM traffic!) and
 * groups routed MoE tokens by expert so each active expert is read ONCE!
 * Uses temporary workspace freed immediately after q4_prefill() -> 0 extra RAM.
 * ============================================================================ */

#define Q4_PREFILL_CHUNK 256

struct q4_batch_ws {
    int              B_max;
    int              nt;
    float           *res_hc;        /* [B * hc_dim] */
    float           *xn;            /* [B * hc_dim] */
    float           *hc_lo_inj;     /* [B * (lr + hc)] */
    float           *hc_lo;         /* [B * lr] */
    float           *hc_gate;       /* [B * hc_dim] */
    float           *inject;        /* [B * hc] */
    float           *cur;           /* [B * H] */
    float           *block_out;     /* [B * H] */
    float           *qkvz;          /* [B * qkv_max] */
    float           *conv_out;      /* [B * conv_dim] */
    float           *ba;            /* [B * 2 * nv] */
    float           *beta;          /* [B * nv] */
    float           *g;             /* [B * nv] */
    float           *ssm_out;       /* [B * val_dim] */
    float           *q_buf;         /* [B * n_heads * hd] */
    float           *gate_buf;      /* [B * n_heads * hd] */
    float           *k_buf;         /* [B * n_kv * hd] */
    float           *v_buf;         /* [B * n_kv * hd] */
    float           *attn_out;      /* [B * n_heads * hd] */
    float           *idx_q;         /* [B * idx_h * idx_dim] */
    float           *router_logits; /* [B * n_exp] */
    float           *sh_gate;       /* [B] */
    q4_block_q8_k_t *q8k;           /* [B * (max_k / 256)] */
    q4_block_q8_0_t *q80;           /* [B * (max_k / 32)] */

    /* Token-grouped MoE buckets */
    int             *bucket_cnt;    /* [n_exp] */
    int             *bucket_tok;    /* [n_exp * B] */
    float           *bucket_w;      /* [n_exp * B] */
    int             *active_exps;   /* [n_exp] */
    int16_t         *active_slot;   /* [n_exp] dynamic cache slot or -1 */
    uint8_t         *active_fill;   /* [n_exp] 1 = worker fills slot via F_NOCACHE pread */

    /* Per-thread MoE batch buffers */
    float           *thr_acc[16];      /* [B * H] */
    float           *thr_gate[16];     /* [B * max_ff] */
    float           *thr_up[16];       /* [B * max_ff] */
    float           *thr_down[16];     /* [B * H] */
    float           *thr_in_f32[16];   /* [B * H] */
    q4_block_q8_k_t *thr_in_q8k[16];   /* [B * (H / 256)] */
    q4_block_q8_0_t *thr_in_q80[16];   /* [B * (H / 32)] */
    q4_block_q8_k_t *thr_mid_q8k[16];  /* [B * (max_ff / 256)] */
    q4_block_q8_0_t *thr_mid_q80[16];  /* [B * (max_ff / 32)] */
};

static int batch_ws_alloc(const q4_model_t *m, int B_max, q4_batch_ws_t *ws) {
    memset(ws, 0, sizeof(*ws));
    const q4_hparams_t *hp = &m->hp;
    const size_t B      = (size_t)B_max;
    const size_t H      = hp->hidden_size;
    const size_t hc     = hp->hc_count;
    const size_t hc_dim = hc * H;
    const size_t lr     = hp->hc_low_rank;
    const size_t conv_dim = (size_t)hp->ssm_n_k_heads * hp->ssm_state_size * 2 +
                            (size_t)hp->ssm_n_v_heads * hp->ssm_state_size;
    const size_t val_dim  = (size_t)hp->ssm_n_v_heads * hp->ssm_state_size;
    size_t qkv_max = conv_dim + val_dim;
    if ((size_t)hp->n_heads * hp->head_dim * 2 > qkv_max) qkv_max = (size_t)hp->n_heads * hp->head_dim * 2;
    size_t max_k = hc_dim;
    if (val_dim > max_k) max_k = val_dim;
    if ((size_t)hp->n_heads * hp->head_dim > max_k) max_k = (size_t)hp->n_heads * hp->head_dim;
    size_t max_ff = (hp->moe_ff_size > hp->shared_ff_size) ? hp->moe_ff_size : hp->shared_ff_size;

    ws->B_max = B_max;
    ws->nt    = q4_pool_max_threads(m->pool);

    ws->res_hc        = (float *)aligned_calloc(B * hc_dim, sizeof(float));
    ws->xn            = (float *)aligned_calloc(B * hc_dim, sizeof(float));
    ws->hc_lo_inj     = (float *)aligned_calloc(B * (lr + hc), sizeof(float));
    ws->hc_lo         = (float *)aligned_calloc(B * lr, sizeof(float));
    ws->hc_gate       = (float *)aligned_calloc(B * hc_dim, sizeof(float));
    ws->inject        = (float *)aligned_calloc(B * hc, sizeof(float));
    ws->cur           = (float *)aligned_calloc(B * H, sizeof(float));
    ws->block_out     = (float *)aligned_calloc(B * H, sizeof(float));
    ws->qkvz          = (float *)aligned_calloc(B * qkv_max, sizeof(float));
    ws->conv_out      = (float *)aligned_calloc(B * conv_dim, sizeof(float));
    ws->ba            = (float *)aligned_calloc(B * 2 * hp->ssm_n_v_heads, sizeof(float));
    ws->beta          = (float *)aligned_calloc(B * hp->ssm_n_v_heads, sizeof(float));
    ws->g             = (float *)aligned_calloc(B * hp->ssm_n_v_heads, sizeof(float));
    ws->ssm_out       = (float *)aligned_calloc(B * val_dim, sizeof(float));
    ws->q_buf         = (float *)aligned_calloc(B * hp->n_heads * hp->head_dim, sizeof(float));
    ws->gate_buf      = (float *)aligned_calloc(B * hp->n_heads * hp->head_dim, sizeof(float));
    ws->k_buf         = (float *)aligned_calloc(B * hp->n_kv_heads * hp->head_dim, sizeof(float));
    ws->v_buf         = (float *)aligned_calloc(B * hp->n_kv_heads * hp->head_dim, sizeof(float));
    ws->attn_out      = (float *)aligned_calloc(B * hp->n_heads * hp->head_dim, sizeof(float));
    ws->idx_q         = (float *)aligned_calloc(B * hp->indexer_n_heads * hp->indexer_head_dim, sizeof(float));
    ws->router_logits = (float *)aligned_calloc(B * hp->n_experts, sizeof(float));
    ws->sh_gate       = (float *)aligned_calloc(B, sizeof(float));
    ws->q8k           = (q4_block_q8_k_t *)aligned_calloc(B * ((max_k + 255) / 256 + 1), sizeof(q4_block_q8_k_t));
    ws->q80           = (q4_block_q8_0_t *)aligned_calloc(B * ((max_k + 31) / 32 + 1), sizeof(q4_block_q8_0_t));

    ws->bucket_cnt    = (int *)aligned_calloc(hp->n_experts, sizeof(int));
    ws->bucket_tok    = (int *)aligned_calloc((size_t)hp->n_experts * B, sizeof(int));
    ws->bucket_w      = (float *)aligned_calloc((size_t)hp->n_experts * B, sizeof(float));
    ws->active_exps   = (int *)aligned_calloc(hp->n_experts, sizeof(int));
    ws->active_slot   = (int16_t *)aligned_calloc(hp->n_experts, sizeof(int16_t));
    ws->active_fill   = (uint8_t *)aligned_calloc(hp->n_experts, sizeof(uint8_t));

    for (int t = 0; t < ws->nt; t++) {
        ws->thr_acc[t]     = (float *)aligned_calloc(B * H, sizeof(float));
        ws->thr_gate[t]    = (float *)aligned_calloc(B * max_ff, sizeof(float));
        ws->thr_up[t]      = (float *)aligned_calloc(B * max_ff, sizeof(float));
        ws->thr_down[t]    = (float *)aligned_calloc(B * H, sizeof(float));
        ws->thr_in_f32[t]  = (float *)aligned_calloc(B * H, sizeof(float));
        ws->thr_in_q8k[t]  = (q4_block_q8_k_t *)aligned_calloc(B * ((H + 255) / 256 + 1), sizeof(q4_block_q8_k_t));
        ws->thr_in_q80[t]  = (q4_block_q8_0_t *)aligned_calloc(B * ((H + 31) / 32 + 1), sizeof(q4_block_q8_0_t));
        ws->thr_mid_q8k[t] = (q4_block_q8_k_t *)aligned_calloc(B * ((max_ff + 255) / 256 + 1), sizeof(q4_block_q8_k_t));
        ws->thr_mid_q80[t] = (q4_block_q8_0_t *)aligned_calloc(B * ((max_ff + 31) / 32 + 1), sizeof(q4_block_q8_0_t));
    }

    if (!ws->res_hc || !ws->qkvz || !ws->q8k || !ws->thr_acc[ws->nt - 1]) return -1;
    return 0;
}

static void batch_ws_free(q4_batch_ws_t *ws) {
    for (int t = 0; t < ws->nt; t++) {
        free(ws->thr_acc[t]);
        free(ws->thr_gate[t]);
        free(ws->thr_up[t]);
        free(ws->thr_down[t]);
        free(ws->thr_in_f32[t]);
        free(ws->thr_in_q8k[t]);
        free(ws->thr_in_q80[t]);
        free(ws->thr_mid_q8k[t]);
        free(ws->thr_mid_q80[t]);
    }
    free(ws->res_hc); free(ws->xn); free(ws->hc_lo_inj); free(ws->hc_lo);
    free(ws->hc_gate); free(ws->inject); free(ws->cur); free(ws->block_out);
    free(ws->qkvz); free(ws->conv_out); free(ws->ba); free(ws->beta); free(ws->g);
    free(ws->ssm_out); free(ws->q_buf); free(ws->gate_buf); free(ws->k_buf);
    free(ws->v_buf); free(ws->attn_out); free(ws->idx_q); free(ws->router_logits);
    free(ws->sh_gate); free(ws->q8k); free(ws->q80);
    free(ws->bucket_cnt); free(ws->bucket_tok); free(ws->bucket_w);
    free(ws->active_exps); free(ws->active_slot); free(ws->active_fill);
}

/* Parallel fused RMSNorm + activation quantization for batched HC mix */
typedef struct {
    const float      *res_hc;
    const float      *w_norm;
    float            *xn;
    q4_block_q8_0_t  *q80;
    q4_block_q8_k_t  *q8k;
    int               B;
    int               hc;
    int               H;
    float             eps;
} q4_hc_nq_batch_ctx_t;

static void hc_norm_quant_batch_worker(int tid, int n_threads, void *arg) {
    const q4_hc_nq_batch_ctx_t *c = (const q4_hc_nq_batch_ctx_t *)arg;
    const int H = c->H, hc = c->hc, total = c->B * hc;
    for (int idx = tid; idx < total; idx += n_threads) {
        int b = idx / hc;
        int s = idx % hc;
        const size_t off = ((size_t)b * hc + s) * H;
        float *xs = c->xn + off;
        rms_norm_f32(c->res_hc + off, c->w_norm + (size_t)s * H, xs, H, c->eps);
        if (c->q80) q4_quantize_q8_0(xs, c->q80 + ((size_t)b * hc + s) * (H / QK8_0), H);
        if (c->q8k) q4_quantize_q8_k(xs, c->q8k + ((size_t)b * hc + s) * (H / QK_K),  H);
    }
}

static void run_hc_mix_batch(
    q4_model_t *m, q4_batch_ws_t *ws, int B,
    const q4_tensor_t *w_norm, const q4_tensor_t *w_down, const q4_tensor_t *w_up, int has_inject) {
    const int H      = (int)m->hp.hidden_size;
    const int hc     = (int)m->hp.hc_count;
    const int hc_dim = hc * H;
    const int lr     = (int)m->hp.hc_low_rank;
    const float inv_hc = 1.0f / (float)hc;
    const int out_rows = has_inject ? (lr + hc) : lr;

    int down_q8k = q4_dtype_needs_q8k(w_down->dtype);
    int down_q80 = q4_dtype_needs_q80(w_down->dtype);
    q4_hc_nq_batch_ctx_t nq = {
        .res_hc = ws->res_hc,
        .w_norm = (const float *)w_norm->data,
        .xn     = ws->xn,
        .q80    = down_q80 ? ws->q80 : NULL,
        .q8k    = down_q8k ? ws->q8k : NULL,
        .B      = B,
        .hc     = hc,
        .H      = H,
        .eps    = m->hp.rms_norm_eps,
    };
    if (m->pool && H >= 512 && B * hc >= 4) {
        q4_pool_run(m->pool, hc_norm_quant_batch_worker, &nq);
    } else {
        hc_norm_quant_batch_worker(0, 1, &nq);
    }

    q4_matmul_prequant(m->pool, w_down->dtype, w_down->data, ws->xn, nq.q80, nq.q8k, ws->hc_lo_inj, B, out_rows, hc_dim, out_rows);

    float32x4_t vinv = vdupq_n_f32(inv_hc);
    for (int b = 0; b < B; b++) {
        const float *src = ws->hc_lo_inj + (size_t)b * out_rows;
        float *dst_lo    = ws->hc_lo     + (size_t)b * lr;
        int i = 0;
        for (; i + 3 < lr; i += 4) vst1q_f32(dst_lo + i, q4_neon_silu(vmulq_f32(vld1q_f32(src + i), vinv)));
        for (; i < lr; i++) dst_lo[i] = fast_silu(src[i] * inv_hc);
        if (has_inject) {
            float *dst_inj = ws->inject + (size_t)b * hc;
            for (int c = 0; c < hc; c++) dst_inj[c] = src[lr + c] * inv_hc;
        }
    }

    q4_block_q8_0_t *up_q80 = NULL;
    q4_block_q8_k_t *up_q8k = NULL;
    if (q4_dtype_needs_q8k(w_up->dtype)) {
        up_q8k = ws->q8k;
        size_t nb = (size_t)(lr / QK_K);
        for (int b = 0; b < B; b++) q4_quantize_q8_k(ws->hc_lo + (size_t)b * lr, up_q8k + (size_t)b * nb, lr);
    } else if (q4_dtype_needs_q80(w_up->dtype)) {
        up_q80 = ws->q80;
        size_t nb = (size_t)(lr / QK8_0);
        for (int b = 0; b < B; b++) q4_quantize_q8_0(ws->hc_lo + (size_t)b * lr, up_q80 + (size_t)b * nb, lr);
    }
    q4_hc_up_sigmoid_mix_batch(m->pool, w_up->dtype, w_up->data, ws->hc_lo, up_q80, up_q8k, ws->xn, ws->cur, B, hc, H, lr);
}

static void run_hc_combine_batch(q4_model_t *m, q4_batch_ws_t *ws, int B) {
    const int H      = (int)m->hp.hidden_size;
    const int hc     = (int)m->hp.hc_count;
    const int hc_dim = hc * H;
    for (int b = 0; b < B; b++) {
        const float *bo  = ws->block_out + (size_t)b * H;
        const float *inj = ws->inject    + (size_t)b * hc;
        float *rb        = ws->res_hc    + (size_t)b * hc_dim;
        for (int c = 0; c < hc; c++) {
            float w = 2.0f * fast_sigmoid(inj[c]);
            float *rc = rb + c * H;
            float32x4_t vw = vdupq_n_f32(w);
            int d = 0;
            for (; d + 3 < H; d += 4) {
                vst1q_f32(rc + d, vfmaq_f32(vld1q_f32(rc + d), vld1q_f32(bo + d), vw));
            }
            for (; d < H; d++) rc[d] += w * bo[d];
        }
    }
}

static void run_ple_layer_batch(q4_model_t *m, const q4_layer_t *L, q4_batch_ws_t *ws, const float *ple_emb_b, int B, q4_state_ckpt_t *ckpts) {
    const int H      = (int)m->hp.hidden_size;
    const int hc     = (int)m->hp.hc_count;
    const int hc_dim = hc * H;
    const float eps  = m->hp.rms_norm_eps;

    /* Reuse ws->xn for ple_key [B * hc_dim] and ws->cur for ple_val [B * H] */
    const size_t nb8k = (size_t)(H / QK_K);
    const size_t nb80 = (size_t)(H / QK8_0);
    int need_k = q4_dtype_needs_q8k(L->ple_key.dtype) || q4_dtype_needs_q8k(L->ple_value.dtype);
    int need_0 = q4_dtype_needs_q80(L->ple_key.dtype) || q4_dtype_needs_q80(L->ple_value.dtype);
    for (int b = 0; b < B; b++) {
        if (need_k) q4_quantize_q8_k(ple_emb_b + (size_t)b * H, ws->q8k + (size_t)b * nb8k, H);
        if (need_0) q4_quantize_q8_0(ple_emb_b + (size_t)b * H, ws->q80 + (size_t)b * nb80, H);
    }
    q4_matmul_prequant(m->pool, L->ple_key.dtype,   L->ple_key.data,   ple_emb_b, ws->q80, ws->q8k, ws->xn,  B, hc_dim, H, hc_dim);
    q4_matmul_prequant(m->pool, L->ple_value.dtype, L->ple_value.data, ple_emb_b, ws->q80, ws->q8k, ws->cur, B, H,      H, H);

    const float inv_sqrt_h = 1.0f / sqrtf((float)H);
    const int K   = (int)m->hp.ple_conv_kernel;
    const int dil = (int)m->hp.ple_ngram_size;
    const int HL  = m->ple_conv_hist_len;
    const float *w = L->ple_conv1d_f32;

    for (int b = 0; b < B; b++) {
        float *pk = ws->xn     + (size_t)b * hc_dim;
        float *pv = ws->cur    + (size_t)b * H;
        float *rh = ws->res_hc + (size_t)b * hc_dim;

        grouped_rms_norm_f32(pk, (const float *)L->ple_norm_key.data,   m->ple_key_buf, hc, H, eps);
        grouped_rms_norm_f32(rh, (const float *)L->ple_norm_query.data, m->ple_q_buf,   hc, H, eps);

        for (int c = 0; c < hc; c++) {
            float s   = q4_vec_dot_f32(H, m->ple_key_buf + c * H, m->ple_q_buf + c * H) * inv_sqrt_h;
            float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            float gate = fast_sigmoid(sgn * mag);
            float *gc = m->ple_gated + c * H;
            for (int d = 0; d < H; d++) gc[d] = pv[d] * gate;
        }

        grouped_rms_norm_f32(m->ple_gated, (const float *)L->ple_norm_conv.data, m->ple_conv_in, hc, H, eps);

        const int head = m->ple_conv_head;
        const float *taps[8];
        for (int k = 0; k < K - 1; k++) {
            int slot = (head + k * dil) % HL;
            taps[k] = m->ple_conv_hist + (size_t)slot * hc_dim;
        }
        taps[K - 1] = m->ple_conv_in;

        for (int i = 0; i < hc_dim; i++) {
            const float *wi = w + (size_t)i * K;
            float sum = 0.0f;
            for (int k = 0; k < K; k++) sum += wi[k] * taps[k][i];
            m->ple_conv_out[i] = fast_silu(sum);
        }

        memcpy(m->ple_conv_hist + (size_t)head * hc_dim, m->ple_conv_in, (size_t)hc_dim * sizeof(float));
        m->ple_conv_head = (head + 1) % HL;

        if (ckpts && b < B - 1) {
            memcpy(ckpts[b].ple_conv_hist, m->ple_conv_hist, (size_t)HL * hc_dim * sizeof(float));
            ckpts[b].ple_conv_head = m->ple_conv_head;
        }

        for (int i = 0; i < hc_dim; i++) {
            rh[i] += m->ple_gated[i] + m->ple_conv_out[i];
        }
    }
}

/* Single-barrier parallel DeltaNet recurrent pass over B tokens:
 * Each thread grabs V-heads (statically for <=4 P-Cores, dynamically for >4 Hybrid Cores)
 * and steps b = 0..B-1 keeping each [128x128] S matrix hot in L2 cache!
 * When ckpts != NULL, snapshots each head's S matrix after b = 0..B-2 in parallel from L2! */
typedef struct {
    q4_model_t       *m;
    const q4_layer_t *L;
    q4_batch_ws_t    *ws;
    q4_state_ckpt_t  *ckpts;
    int               il;
    int               B;
    _Alignas(128) atomic_int next_head;
} q4_gdn_batch_ctx_t;

static void gdn_batch_heads_worker(int tid, int n_threads, void *arg) {
    q4_gdn_batch_ctx_t *c = (q4_gdn_batch_ctx_t *)arg;
    const q4_hparams_t *hp = &c->m->hp;
    const q4_batch_ws_t *ws = c->ws;
    const int nv       = (int)hp->ssm_n_v_heads;
    const int nk       = (int)hp->ssm_n_k_heads;
    const int d        = (int)hp->ssm_state_size;
    const int key_dim  = nk * d;
    const int val_dim  = nv * d;
    const int conv_dim = 2 * key_dim + val_dim;
    const int qkv_stride = conv_dim + val_dim;
    const float *ssm_norm = (const float *)c->L->ssm_norm.data;
    const float eps = hp->rms_norm_eps;
    const int B = c->B;

    int h0 = (nv * tid) / n_threads;
    int h1 = (nv * (tid + 1)) / n_threads;
    const int dynamic = (n_threads > 4);

    float kv_mem[256];
    float delta[256];

    for (int iter = 0; ; iter++) {
        int vh = dynamic ? atomic_fetch_add_explicit(&c->next_head, 1, memory_order_relaxed) : (h0 + iter);
        if (vh >= (dynamic ? nv : h1)) break;
        const int kh = vh % nk;
        float *S = c->m->ssm_state[c->il] + (size_t)vh * d * d;

        for (int b = 0; b < B; b++) {
            const float *cb  = ws->conv_out + (size_t)b * conv_dim;
            const float *qh  = cb + kh * d;
            const float *khp = cb + key_dim + kh * d;
            const float *vhp = cb + 2 * key_dim + vh * d;
            const float *zhp = ws->qkvz + (size_t)b * qkv_stride + conv_dim + vh * d;
            float *oh        = ws->ssm_out + (size_t)b * val_dim + vh * d;

            const float decay = expf(ws->g[(size_t)b * nv + vh]);
            const float beta  = ws->beta[(size_t)b * nv + vh];
            const float32x4_t vdec = vdupq_n_f32(decay);

            memset(kv_mem, 0, (size_t)d * sizeof(float));
            for (int ki = 0; ki < d; ki++) {
                float *row = S + (size_t)ki * d;
                float32x4_t vk = vdupq_n_f32(khp[ki]);
                for (int j = 0; j < d; j += 4) {
                    float32x4_t sv = vmulq_f32(vld1q_f32(row + j), vdec);
                    vst1q_f32(row + j, sv);
                    vst1q_f32(kv_mem + j, vfmaq_f32(vld1q_f32(kv_mem + j), sv, vk));
                }
            }

            for (int j = 0; j < d; j++) delta[j] = (vhp[j] - kv_mem[j]) * beta;

            memset(oh, 0, (size_t)d * sizeof(float));
            for (int ki = 0; ki < d; ki++) {
                float *row = S + (size_t)ki * d;
                float32x4_t vk = vdupq_n_f32(khp[ki]);
                float32x4_t vq = vdupq_n_f32(qh[ki]);
                for (int j = 0; j < d; j += 4) {
                    float32x4_t sv = vfmaq_f32(vld1q_f32(row + j), vk, vld1q_f32(delta + j));
                    vst1q_f32(row + j, sv);
                    vst1q_f32(oh + j, vfmaq_f32(vld1q_f32(oh + j), sv, vq));
                }
            }

            rms_norm_f32(oh, ssm_norm, oh, d, eps);
            int j = 0;
            for (; j + 3 < d; j += 4) {
                vst1q_f32(oh + j, vmulq_f32(vld1q_f32(oh + j), q4_neon_sigmoid(vld1q_f32(zhp + j))));
            }
            for (; j < d; j++) oh[j] *= fast_sigmoid(zhp[j]);

            if (c->ckpts && b < B - 1) {
                memcpy(c->ckpts[b].ssm_state[c->il] + (size_t)vh * d * d, S, (size_t)d * d * sizeof(float));
            }
        }
    }
}

static void run_gated_deltanet_batch(q4_model_t *m, const q4_layer_t *L, q4_batch_ws_t *ws, int il, int B, q4_state_ckpt_t *ckpts) {
    const q4_hparams_t *hp = &m->hp;
    const int H = (int)hp->hidden_size;
    const int d = (int)hp->ssm_state_size;
    const int nk = (int)hp->ssm_n_k_heads;
    const int nv = (int)hp->ssm_n_v_heads;
    const int key_dim  = nk * d;
    const int val_dim  = nv * d;
    const int conv_dim = 2 * key_dim + val_dim;
    const int qkv_stride = conv_dim + val_dim;

    const size_t nb8k = (size_t)(H / QK_K);
    const size_t nb80 = (size_t)(H / QK8_0);
    int need_k = q4_dtype_needs_q8k(L->attn_qkv_gate.dtype) || q4_dtype_needs_q8k(L->ssm_beta_alpha.dtype);
    int need_0 = q4_dtype_needs_q80(L->attn_qkv_gate.dtype) || q4_dtype_needs_q80(L->ssm_beta_alpha.dtype);
    for (int b = 0; b < B; b++) {
        if (need_k) q4_quantize_q8_k(ws->cur + (size_t)b * H, ws->q8k + (size_t)b * nb8k, H);
        if (need_0) q4_quantize_q8_0(ws->cur + (size_t)b * H, ws->q80 + (size_t)b * nb80, H);
    }

    q4_matmul_prequant(m->pool, L->attn_qkv_gate.dtype,  L->attn_qkv_gate.data,
                       ws->cur, ws->q80, ws->q8k, ws->qkvz, B, qkv_stride, H, qkv_stride);
    q4_matmul_prequant(m->pool, L->ssm_beta_alpha.dtype, L->ssm_beta_alpha.data,
                       ws->cur, ws->q80, ws->q8k, ws->ba,   B, 2 * nv,     H, 2 * nv);

    const float *ssm_a  = (const float *)L->ssm_a.data;
    const float *ssm_dt = (const float *)L->ssm_dt_bias.data;
    const int K   = (int)hp->ssm_conv_kernel;
    const int HL  = K - 1;
    const float *cw = (const float *)L->ssm_conv1d.data;
    const float q_scale = 1.0f / sqrtf((float)d);

    for (int b = 0; b < B; b++) {
        const float *bab = ws->ba + (size_t)b * 2 * nv;
        float *betab = ws->beta + (size_t)b * nv;
        float *gb    = ws->g    + (size_t)b * nv;
        for (int vh = 0; vh < nv; vh++) {
            betab[vh] = fast_sigmoid(bab[vh]);
            gb[vh]    = fast_softplus(bab[nv + vh] + ssm_dt[vh]) * ssm_a[vh];
        }

        const float *qkv_mixed = ws->qkvz + (size_t)b * qkv_stride;
        float *cb = ws->conv_out + (size_t)b * conv_dim;
        const int head = m->ssm_conv_head[il];
        const float *t0 = m->ssm_conv_hist[il] + (size_t)((head + 0) % HL) * conv_dim;
        const float *t1 = m->ssm_conv_hist[il] + (size_t)((head + 1) % HL) * conv_dim;
        const float *t2 = m->ssm_conv_hist[il] + (size_t)((head + 2) % HL) * conv_dim;

        for (int i = 0; i < conv_dim; i++) {
            const float *wi = cw + (size_t)i * K;
            cb[i] = wi[0] * t0[i] + wi[1] * t1[i] + wi[2] * t2[i] + wi[3] * qkv_mixed[i];
        }
        {
            int i = 0;
            for (; i + 3 < conv_dim; i += 4) vst1q_f32(cb + i, q4_neon_silu(vld1q_f32(cb + i)));
            for (; i < conv_dim; i++) cb[i] = fast_silu(cb[i]);
        }
        memcpy(m->ssm_conv_hist[il] + (size_t)head * conv_dim, qkv_mixed, (size_t)conv_dim * sizeof(float));
        m->ssm_conv_head[il] = (head + 1) % HL;

        if (ckpts && b < B - 1) {
            memcpy(ckpts[b].ssm_conv_hist[il], m->ssm_conv_hist[il], (size_t)HL * conv_dim * sizeof(float));
            ckpts[b].ssm_conv_head[il] = m->ssm_conv_head[il];
        }

        float *q = cb;
        float *k = cb + key_dim;
        for (int kh = 0; kh < nk; kh++) {
            l2_norm_f32(q + kh * d, d, hp->rms_norm_eps);
            l2_norm_f32(k + kh * d, d, hp->rms_norm_eps);
            float *qh = q + kh * d;
            for (int j = 0; j < d; j++) qh[j] *= q_scale;
        }
    }

    q4_gdn_batch_ctx_t gctx = { .m = m, .L = L, .ws = ws, .ckpts = ckpts, .il = il, .B = B };
    atomic_init(&gctx.next_head, 0);
    q4_pool_run(m->pool, gdn_batch_heads_worker, &gctx);

    void *sc = q4_dtype_needs_q8k(L->ssm_out.dtype) ? (void *)ws->q8k : (void *)ws->q80;
    q4_matmul(m->pool, L->ssm_out.dtype, L->ssm_out.data, ws->ssm_out, ws->block_out, B, H, val_dim, H, sc);
}

/* Parallel dense causal attention across (b, head) for all tokens with pos + 1 <= budget */
typedef struct {
    const q4_model_t *m;
    q4_batch_ws_t    *ws;
    const uint16_t   *k_cache;
    const uint16_t   *v_cache;
    int               pos0;
    int               n_dense;
    float             scale;
    _Alignas(128) atomic_int next_idx;
} q4_qsa_batch_ctx_t;

static void qsa_batch_dense_worker(int tid, int n_threads, void *arg) {
    q4_qsa_batch_ctx_t *c = (q4_qsa_batch_ctx_t *)arg;
    const q4_model_t   *m  = c->m;
    const q4_hparams_t *hp = &m->hp;
    const int n_heads  = (int)hp->n_heads;
    const int n_kv     = (int)hp->n_kv_heads;
    const int hd       = (int)hp->head_dim;
    const int kv_group = n_heads / n_kv;
    const uint16_t *k_cache = c->k_cache;
    const uint16_t *v_cache = c->v_cache;

    const int total = c->n_dense * n_heads;
    const int dynamic = (n_threads > 4);
    const int step = (total > 128) ? 4 : 1;

    for (;;) {
        int t0, t1;
        if (dynamic) {
            t0 = atomic_fetch_add_explicit(&c->next_idx, step, memory_order_relaxed);
            if (t0 >= total) break;
            t1 = t0 + step;
            if (t1 > total) t1 = total;
        } else {
            t0 = (total * tid) / n_threads;
            t1 = (total * (tid + 1)) / n_threads;
        }

        for (int idx = t0; idx < t1; idx++) {
            int b = idx / n_heads;
            int h = idx % n_heads;
            int pos = c->pos0 + b;
            int kvh = h / kv_group;

            const float *qh = c->ws->q_buf    + ((size_t)b * n_heads + h) * hd;
            const float *gh = c->ws->gate_buf + ((size_t)b * n_heads + h) * hd;
            float *oh       = c->ws->attn_out + ((size_t)b * n_heads + h) * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));

            float max_s = -INFINITY;
            float sum_exp = 0.0f;

            for (int cell = 0; cell <= pos; cell++) {
                const uint16_t *kc = k_cache + ((size_t)cell * n_kv + kvh) * hd;
                const uint16_t *vc = v_cache + ((size_t)cell * n_kv + kvh) * hd;

                float score = q4_vec_dot_f16(hd, kc, qh) * c->scale;
                if (score > max_s) {
                    float rescale = (max_s == -INFINITY) ? 0.0f : expf(max_s - score);
                    sum_exp = sum_exp * rescale + 1.0f;
                    max_s = score;
                    float32x4_t vr = vdupq_n_f32(rescale);
                    int j = 0;
                    for (; j + 7 < hd; j += 8) {
                        float16x8_t vh16 = vld1q_f16((const __fp16 *)(vc + j));
                        vst1q_f32(oh + j + 0, vfmaq_f32(vcvt_f32_f16(vget_low_f16(vh16)),  vld1q_f32(oh + j + 0), vr));
                        vst1q_f32(oh + j + 4, vfmaq_f32(vcvt_f32_f16(vget_high_f16(vh16)), vld1q_f32(oh + j + 4), vr));
                    }
                    for (; j < hd; j++) oh[j] = oh[j] * rescale + q4_fp16_to_fp32(vc[j]);
                } else {
                    float p = expf(score - max_s);
                    sum_exp += p;
                    float32x4_t vp = vdupq_n_f32(p);
                    int j = 0;
                    for (; j + 7 < hd; j += 8) {
                        float16x8_t vh16 = vld1q_f16((const __fp16 *)(vc + j));
                        vst1q_f32(oh + j + 0, vfmaq_f32(vld1q_f32(oh + j + 0), vcvt_f32_f16(vget_low_f16(vh16)),  vp));
                        vst1q_f32(oh + j + 4, vfmaq_f32(vld1q_f32(oh + j + 4), vcvt_f32_f16(vget_high_f16(vh16)), vp));
                    }
                    for (; j < hd; j++) oh[j] += p * q4_fp16_to_fp32(vc[j]);
                }
            }
            float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            float32x4_t vinv = vdupq_n_f32(inv);
            int j = 0;
            for (; j + 3 < hd; j += 4) {
                vst1q_f32(oh + j, vmulq_f32(vmulq_f32(vld1q_f32(oh + j), vinv), q4_neon_sigmoid(vld1q_f32(gh + j))));
            }
            for (; j < hd; j++) oh[j] = (oh[j] * inv) * fast_sigmoid(gh[j]);
        }
        if (!dynamic) break;
    }
}

static void run_qsa_attention_batch_ex(
    q4_model_t *m, const q4_layer_t *L, q4_batch_ws_t *ws,
    const q4_qsa_cache_t *cache, int pos0, int rope_offset, int B) {
    const q4_hparams_t *hp = &m->hp;
    const int H        = (int)hp->hidden_size;
    const int n_heads  = (int)hp->n_heads;
    const int n_kv     = (int)hp->n_kv_heads;
    const int hd       = (int)hp->head_dim;
    const int rope_dim = (int)hp->rope_dim;
    const int half_r   = rope_dim / 2;
    const int idx_dim  = (int)hp->indexer_head_dim;
    const int idx_h    = (int)hp->indexer_n_heads;
    const int comp     = (int)hp->indexer_compress;
    const int budget   = (int)hp->indexer_top_k;

    /* 1. Pre-quantize cur ONCE only for formats needed by indexer_k, Q, K, V, indexer_q */
    const size_t nb8k = (size_t)(H / QK_K);
    const size_t nb80 = (size_t)(H / QK8_0);
    int need_k = q4_dtype_needs_q8k(L->indexer_k_proj.dtype) || q4_dtype_needs_q8k(L->indexer_q_proj.dtype) ||
                 q4_dtype_needs_q8k(L->attn_q.dtype) || q4_dtype_needs_q8k(L->attn_k.dtype) || q4_dtype_needs_q8k(L->attn_v.dtype);
    int need_0 = q4_dtype_needs_q80(L->indexer_k_proj.dtype) || q4_dtype_needs_q80(L->indexer_q_proj.dtype) ||
                 q4_dtype_needs_q80(L->attn_q.dtype) || q4_dtype_needs_q80(L->attn_k.dtype) || q4_dtype_needs_q80(L->attn_v.dtype);
    for (int b = 0; b < B; b++) {
        if (need_k) q4_quantize_q8_k(ws->cur + (size_t)b * H, ws->q8k + (size_t)b * nb8k, H);
        if (need_0) q4_quantize_q8_0(ws->cur + (size_t)b * H, ws->q80 + (size_t)b * nb80, H);
    }

    q4_matmul_prequant(m->pool, L->indexer_k_proj.dtype, L->indexer_k_proj.data,
                       ws->cur, ws->q80, ws->q8k, cache->idx_raw_k + (size_t)pos0 * idx_dim, B, idx_dim, H, idx_dim);
    q4_matmul_prequant(m->pool, L->attn_q.dtype, L->attn_q.data,
                       ws->cur, ws->q80, ws->q8k, ws->qkvz,  B, n_heads * hd * 2, H, n_heads * hd * 2);
    q4_matmul_prequant(m->pool, L->attn_k.dtype, L->attn_k.data,
                       ws->cur, ws->q80, ws->q8k, ws->k_buf, B, n_kv * hd,        H, n_kv * hd);
    q4_matmul_prequant(m->pool, L->attn_v.dtype, L->attn_v.data,
                       ws->cur, ws->q80, ws->q8k, ws->v_buf, B, n_kv * hd,        H, n_kv * hd);

    /* 2. Pool Indexer K blocks, unpack [Q | gate], QK RMSNorm + Partial RoPE, populate KV cache */
    for (int b = 0; b < B; b++) {
        int pos = pos0 + b;
        int rope_pos = pos + rope_offset;
        if (((pos + 1) % comp) == 0) {
            int blk = pos / comp;
            float *pk = cache->idx_pooled_k + (size_t)blk * idx_dim;
            memset(pk, 0, (size_t)idx_dim * sizeof(float));
            for (int c = 0; c < comp; c++) {
                const float *rk = cache->idx_raw_k + (size_t)(blk * comp + c) * idx_dim;
                for (int j = 0; j < idx_dim; j++) pk[j] += rk[j];
            }
            float inv_c = 1.0f / (float)comp;
            for (int j = 0; j < idx_dim; j++) pk[j] *= inv_c;
            rms_norm_f32(pk, (const float *)L->indexer_k_norm.data, pk, idx_dim, hp->rms_norm_eps);
            int b_pos = blk * comp + rope_offset;
            apply_partial_rope(pk, m->rope_cos + (size_t)b_pos * half_r, m->rope_sin + (size_t)b_pos * half_r, rope_dim);
        }

        const float *cos_p = m->rope_cos + (size_t)rope_pos * half_r;
        const float *sin_p = m->rope_sin + (size_t)rope_pos * half_r;
        const float *qkv_b = ws->qkvz + (size_t)b * n_heads * hd * 2;
        float *qb = ws->q_buf    + (size_t)b * n_heads * hd;
        float *gb = ws->gate_buf + (size_t)b * n_heads * hd;
        for (int h = 0; h < n_heads; h++) {
            float *qh = qb + h * hd;
            float *gh = gb + h * hd;
            memcpy(qh, qkv_b + (size_t)h * 2 * hd,      (size_t)hd * sizeof(float));
            memcpy(gh, qkv_b + (size_t)h * 2 * hd + hd, (size_t)hd * sizeof(float));
            rms_norm_f32(qh, (const float *)L->attn_q_norm.data, qh, hd, hp->rms_norm_eps);
            apply_partial_rope(qh, cos_p, sin_p, rope_dim);
        }

        uint16_t *k_dst = cache->k_cache + (size_t)pos * n_kv * hd;
        uint16_t *v_dst = cache->v_cache + (size_t)pos * n_kv * hd;
        float *kb = ws->k_buf + (size_t)b * n_kv * hd;
        const float *vb = ws->v_buf + (size_t)b * n_kv * hd;
        for (int kvh = 0; kvh < n_kv; kvh++) {
            float *kh = kb + kvh * hd;
            const float *vh = vb + kvh * hd;
            rms_norm_f32(kh, (const float *)L->attn_k_norm.data, kh, hd, hp->rms_norm_eps);
            apply_partial_rope(kh, cos_p, sin_p, rope_dim);
            for (int j = 0; j < hd; j++) {
                k_dst[kvh * hd + j] = q4_fp32_to_fp16(kh[j]);
                v_dst[kvh * hd + j] = q4_fp32_to_fp16(vh[j]);
            }
        }
    }

    /* 3. Causal attention: dense batch for pos+1 <= budget, exact Chunk-4 Indexer for pos+1 > budget */
    int n_dense = budget - pos0;
    if (n_dense < 0) n_dense = 0;
    if (n_dense > B) n_dense = B;

    const float scale = 1.0f / sqrtf((float)hd);
    if (n_dense > 0) {
        q4_qsa_batch_ctx_t actx = {
            .m = m, .ws = ws, .k_cache = cache->k_cache, .v_cache = cache->v_cache,
            .pos0 = pos0, .n_dense = n_dense, .scale = scale,
        };
        atomic_init(&actx.next_idx, 0);
        q4_pool_run(m->pool, qsa_batch_dense_worker, &actx);
    }

    if (n_dense < B) {
        int n_sparse = B - n_dense;
        q4_matmul_prequant(m->pool, L->indexer_q_proj.dtype, L->indexer_q_proj.data,
                           ws->cur + (size_t)n_dense * H,
                           ws->q80 + (size_t)n_dense * nb80,
                           ws->q8k + (size_t)n_dense * nb8k,
                           ws->idx_q, n_sparse, idx_h * idx_dim, H, idx_h * idx_dim);
        float inv_s = 1.0f / sqrtf((float)idx_dim);
        for (int si = 0; si < n_sparse; si++) {
            int b = n_dense + si;
            int pos = pos0 + b;
            int rope_pos = pos + rope_offset;
            const float *cos_p = m->rope_cos + (size_t)rope_pos * half_r;
            const float *sin_p = m->rope_sin + (size_t)rope_pos * half_r;
            float *iq = ws->idx_q + (size_t)si * idx_h * idx_dim;
            for (int h = 0; h < idx_h; h++) {
                float *qh = iq + h * idx_dim;
                rms_norm_f32(qh, (const float *)L->indexer_q_norm.data, qh, idx_dim, hp->rms_norm_eps);
                apply_partial_rope(qh, cos_p, sin_p, rope_dim);
            }
            int n_blocks = (pos + 1) / comp;
            q4_score_idx_t *si_arr = (q4_score_idx_t *)malloc((size_t)n_blocks * sizeof(q4_score_idx_t));
            for (int blk = 0; blk < n_blocks; blk++) {
                const float *pk = cache->idx_pooled_k + (size_t)blk * idx_dim;
                float sc = 0.0f;
                for (int h = 0; h < idx_h; h++) {
                    float dot = q4_vec_dot_f32(idx_dim, iq + h * idx_dim, pk);
                    if (dot > 0.0f) sc += dot;
                }
                si_arr[blk].score = sc * inv_s;
                si_arr[blk].idx   = blk;
            }
            qsort(si_arr, (size_t)n_blocks, sizeof(q4_score_idx_t), cmp_score_desc);
            int top_b = budget / comp;
            if (top_b > n_blocks) top_b = n_blocks;
            int n_sel = 0;
            for (int i = 0; i < top_b; i++) {
                int base_c = si_arr[i].idx * comp;
                for (int c = 0; c < comp; c++) m->sel_cells[n_sel++] = base_c + c;
            }
            free(si_arr);
            for (int t = n_blocks * comp; t <= pos; t++) m->sel_cells[n_sel++] = t;

            /* Reuse qsa_heads_worker by temporarily copying this token's Q and gate */
            memcpy(m->q_buf,    ws->q_buf    + (size_t)b * n_heads * hd, (size_t)n_heads * hd * sizeof(float));
            memcpy(m->gate_buf, ws->gate_buf + (size_t)b * n_heads * hd, (size_t)n_heads * hd * sizeof(float));
            q4_qsa_ctx_t actx = {
                .m = m, .k_cache = cache->k_cache, .v_cache = cache->v_cache,
                .n_sel = n_sel, .sel_cells = m->sel_cells, .scale = scale,
            };
            atomic_init(&actx.next_head, 0);
            q4_pool_run(m->pool, qsa_heads_worker, &actx);
            memcpy(ws->attn_out + (size_t)b * n_heads * hd, m->attn_out_buf, (size_t)n_heads * hd * sizeof(float));
        }
    }

    /* 4. Batched output projection */
    void *sc = q4_dtype_needs_q8k(L->attn_output.dtype) ? (void *)ws->q8k : (void *)ws->q80;
    q4_matmul(m->pool, L->attn_output.dtype, L->attn_output.data, ws->attn_out, ws->block_out, B, H, n_heads * hd, H, sc);
}

static void run_qsa_attention_batch(q4_model_t *m, const q4_layer_t *L, q4_batch_ws_t *ws, int il, int pos0, int B) {
    q4_qsa_cache_t cache = {
        .k_cache      = m->k_cache[il],
        .v_cache      = m->v_cache[il],
        .idx_raw_k    = m->idx_raw_k[il],
        .idx_pooled_k = m->idx_pooled_k[il],
    };
    run_qsa_attention_batch_ex(m, L, ws, &cache, pos0, 0, B);
}

/* Token-Grouped Single-Barrier Batched MoE:
 * Groups all B*8 routed activations by expert ID so every active expert is loaded ONCE
 * from RAM/SSD for ALL tokens routed to it, and uses 1x4 unpack-once NEON GEMM! */
typedef struct {
    q4_model_t       *m;
    const q4_layer_t *L;
    q4_batch_ws_t    *ws;
    int               B;
    int               n_active;
    _Alignas(128) atomic_int next_task;
} q4_moe_batch_ctx_t;

static void moe_batch_worker(int tid, int n_threads, void *arg) {
    (void)n_threads;
    q4_moe_batch_ctx_t *c = (q4_moe_batch_ctx_t *)arg;
    q4_model_t *m = c->m;
    const q4_layer_t *L = c->L;
    q4_batch_ws_t *ws = c->ws;
    const int B     = c->B;
    const int B_max = ws->B_max;
    const int H     = (int)m->hp.hidden_size;
    const int FF    = (int)m->hp.moe_ff_size;
    const int sh_ff = (int)m->hp.shared_ff_size;
    const size_t nb8k_H  = (size_t)(H / QK_K);
    const size_t nb80_H  = (size_t)(H / QK8_0);
    const size_t nb8k_FF = (size_t)(FF / QK_K);
    const size_t nb80_FF = (size_t)(FF / QK8_0);
    const size_t nb8k_SH = (size_t)(sh_ff / QK_K);
    const size_t nb80_SH = (size_t)(sh_ff / QK8_0);
    const int total_tasks = 1 + c->n_active;

    float           *acc    = ws->thr_acc[tid];
    float           *tgate  = ws->thr_gate[tid];
    float           *tup    = ws->thr_up[tid];
    float           *tdown  = ws->thr_down[tid];
    float           *in_f32 = ws->thr_in_f32[tid];
    q4_block_q8_k_t *in_q8k = ws->thr_in_q8k[tid];
    q4_block_q8_0_t *in_q80 = ws->thr_in_q80[tid];
    q4_block_q8_k_t *m_q8k  = ws->thr_mid_q8k[tid];
    q4_block_q8_0_t *m_q80  = ws->thr_mid_q80[tid];

    memset(acc, 0, (size_t)B * H * sizeof(float));

    for (;;) {
        int task = atomic_fetch_add_explicit(&c->next_task, 1, memory_order_relaxed);
        if (task >= total_tasks) break;

        if (task == 0) {
            /* Task 0: Shared Expert for ALL B tokens at once (RAM-hot, 1x4 batched GEMM!) */
            q4_matmul_prequant(NULL, L->ffn_gate_shexp.dtype, L->ffn_gate_shexp.data,
                               ws->cur, ws->q80, ws->q8k, tgate, B, sh_ff, H, sh_ff);
            q4_matmul_prequant(NULL, L->ffn_up_shexp.dtype,   L->ffn_up_shexp.data,
                               ws->cur, ws->q80, ws->q8k, tup,   B, sh_ff, H, sh_ff);
            for (int b = 0; b < B; b++) {
                float *gb = tgate + (size_t)b * sh_ff;
                const float *ub = tup + (size_t)b * sh_ff;
                int i = 0;
                for (; i + 3 < sh_ff; i += 4) vst1q_f32(gb + i, vmulq_f32(q4_neon_silu(vld1q_f32(gb + i)), vld1q_f32(ub + i)));
                for (; i < sh_ff; i++) gb[i] = fast_silu(gb[i]) * ub[i];
                if (q4_dtype_needs_q8k(L->ffn_down_shexp.dtype))
                    q4_quantize_q8_k(gb, m_q8k + (size_t)b * nb8k_SH, sh_ff);
                else if (q4_dtype_needs_q80(L->ffn_down_shexp.dtype))
                    q4_quantize_q8_0(gb, m_q80 + (size_t)b * nb80_SH, sh_ff);
            }
            q4_matmul_prequant(NULL, L->ffn_down_shexp.dtype, L->ffn_down_shexp.data,
                               tgate, m_q80, m_q8k, tdown, B, H, sh_ff, H);
            for (int b = 0; b < B; b++) {
                float s = ws->sh_gate[b];
                float32x4_t vs = vdupq_n_f32(s);
                float *dst = acc + (size_t)b * H;
                const float *src = tdown + (size_t)b * H;
                int d = 0;
                for (; d + 3 < H; d += 4) vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vs));
                for (; d < H; d++) dst[d] += s * src[d];
            }
        } else {
            int ai = task - 1;
            int e = ws->active_exps[ai];
            int slot = ws->active_slot[ai];
            int m_toks = ws->bucket_cnt[e];
            const int   *toks = ws->bucket_tok + (size_t)e * B_max;
            const float *ws_w = ws->bucket_w   + (size_t)e * B_max;

            const uint8_t *wg, *wu, *wd;
            if (slot >= 0) {
                if (ws->active_fill[ai]) {
                    /* Parallel F_NOCACHE pread() warms the RAM cache during prefill! */
                    exp_cache_fill_slot(m, L, e, slot);
                }
                const uint8_t *base = L->exp_cache.pool + (size_t)slot * L->exp_cache.slot_bytes;
                wg = base;
                wu = base + L->exp_cache.off_up;
                wd = base + L->exp_cache.off_down;
            } else {
                prefetch_expert_mmap(m, L, e);
                wg = (const uint8_t *)L->ffn_gate_exps.data + (size_t)e * L->ffn_gate_exps.expert_stride;
                wu = (const uint8_t *)L->ffn_up_exps.data   + (size_t)e * L->ffn_up_exps.expert_stride;
                wd = (const uint8_t *)L->ffn_down_exps.data + (size_t)e * L->ffn_down_exps.expert_stride;
            }

            if (m_toks == 1) {
                /* Single token routed to this expert: zero-copy fast 4-row fused dual SwiGLU + acc! */
                int b = toks[0];
                float w = ws_w[0];
                const float           *xf = ws->cur + (size_t)b * H;
                const q4_block_q8_0_t *x0 = ws->q80 + (size_t)b * nb80_H;
                const q4_block_q8_k_t *xk = ws->q8k + (size_t)b * nb8k_H;
                if (L->ffn_gate_exps.dtype == L->ffn_up_exps.dtype) {
                    q4_dual_matvec_swiglu(L->ffn_gate_exps.dtype, wg, wu, xf, x0, xk, tgate, FF, H);
                } else {
                    q4_matvec_prequant(NULL, L->ffn_gate_exps.dtype, wg, xf, x0, xk, tgate, FF, H);
                    q4_matvec_prequant(NULL, L->ffn_up_exps.dtype,   wu, xf, x0, xk, tup,   FF, H);
                    for (int i = 0; i < FF; i++) tgate[i] = fast_silu(tgate[i]) * tup[i];
                }
                if (q4_dtype_needs_q8k(L->ffn_down_exps.dtype))      q4_quantize_q8_k(tgate, m_q8k, FF);
                else if (q4_dtype_needs_q80(L->ffn_down_exps.dtype)) q4_quantize_q8_0(tgate, m_q80, FF);
                q4_matvec_acc(L->ffn_down_exps.dtype, wd, tgate, m_q80, m_q8k, w, acc + (size_t)b * H, H, FF);
            } else {
                /* Multiple tokens routed to expert e: gather pre-quantized inputs and read W ONCE! */
                int need_k = q4_dtype_needs_q8k(L->ffn_gate_exps.dtype) || q4_dtype_needs_q8k(L->ffn_up_exps.dtype);
                int need_0 = q4_dtype_needs_q80(L->ffn_gate_exps.dtype) || q4_dtype_needs_q80(L->ffn_up_exps.dtype);
                int need_f = !need_k && !need_0;
                for (int j = 0; j < m_toks; j++) {
                    int b = toks[j];
                    if (need_k) memcpy(in_q8k + (size_t)j * nb8k_H, ws->q8k + (size_t)b * nb8k_H, nb8k_H * sizeof(q4_block_q8_k_t));
                    if (need_0) memcpy(in_q80 + (size_t)j * nb80_H, ws->q80 + (size_t)b * nb80_H, nb80_H * sizeof(q4_block_q8_0_t));
                    if (need_f) memcpy(in_f32 + (size_t)j * H,      ws->cur + (size_t)b * H,      (size_t)H * sizeof(float));
                }
                q4_matmul_prequant(NULL, L->ffn_gate_exps.dtype, wg, in_f32, in_q80, in_q8k, tgate, m_toks, FF, H, FF);
                q4_matmul_prequant(NULL, L->ffn_up_exps.dtype,   wu, in_f32, in_q80, in_q8k, tup,   m_toks, FF, H, FF);

                for (int j = 0; j < m_toks; j++) {
                    float *gj = tgate + (size_t)j * FF;
                    const float *uj = tup + (size_t)j * FF;
                    int i = 0;
                    for (; i + 3 < FF; i += 4) vst1q_f32(gj + i, vmulq_f32(q4_neon_silu(vld1q_f32(gj + i)), vld1q_f32(uj + i)));
                    for (; i < FF; i++) gj[i] = fast_silu(gj[i]) * uj[i];
                    if (q4_dtype_needs_q8k(L->ffn_down_exps.dtype))
                        q4_quantize_q8_k(gj, m_q8k + (size_t)j * nb8k_FF, FF);
                    else if (q4_dtype_needs_q80(L->ffn_down_exps.dtype))
                        q4_quantize_q8_0(gj, m_q80 + (size_t)j * nb80_FF, FF);
                }

                q4_matmul_prequant(NULL, L->ffn_down_exps.dtype, wd, tgate, m_q80, m_q8k, tdown, m_toks, H, FF, H);

                for (int j = 0; j < m_toks; j++) {
                    int b = toks[j];
                    float w = ws_w[j];
                    float32x4_t vw = vdupq_n_f32(w);
                    float *dst = acc + (size_t)b * H;
                    const float *src = tdown + (size_t)j * H;
                    int d = 0;
                    for (; d + 3 < H; d += 4) vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
                    for (; d < H; d++) dst[d] += w * src[d];
                }
            }
        }
    }
}

static void run_moe_ffn_batch(q4_model_t *m, q4_layer_t *L, q4_batch_ws_t *ws, int B) {
    const int H      = (int)m->hp.hidden_size;
    const int n_exp  = (int)m->hp.n_experts;
    const int n_used = (int)m->hp.n_experts_used;
    const int B_max  = ws->B_max;

    /* 1. Pre-quantize cur ONCE only for formats actually needed by router + shared + routed experts */
    const size_t nb8k = (size_t)(H / QK_K);
    const size_t nb80 = (size_t)(H / QK8_0);
    int need_k = q4_dtype_needs_q8k(L->ffn_gate_inp.dtype) || q4_dtype_needs_q8k(L->ffn_gate_exps.dtype) ||
                 q4_dtype_needs_q8k(L->ffn_up_exps.dtype) || q4_dtype_needs_q8k(L->ffn_gate_shexp.dtype) ||
                 q4_dtype_needs_q8k(L->ffn_up_shexp.dtype);
    int need_0 = q4_dtype_needs_q80(L->ffn_gate_inp.dtype) || q4_dtype_needs_q80(L->ffn_gate_exps.dtype) ||
                 q4_dtype_needs_q80(L->ffn_up_exps.dtype) || q4_dtype_needs_q80(L->ffn_gate_shexp.dtype) ||
                 q4_dtype_needs_q80(L->ffn_up_shexp.dtype);
    for (int b = 0; b < B; b++) {
        if (need_k) q4_quantize_q8_k(ws->cur + (size_t)b * H, ws->q8k + (size_t)b * nb8k, H);
        if (need_0) q4_quantize_q8_0(ws->cur + (size_t)b * H, ws->q80 + (size_t)b * nb80, H);
    }

    /* 2. Batched Router GEMM */
    q4_matmul_prequant(m->pool, L->ffn_gate_inp.dtype, L->ffn_gate_inp.data,
                       ws->cur, ws->q80, ws->q8k, ws->router_logits, B, n_exp, H, n_exp);

    /* 3. Top-K selection + Token Grouping by Expert ID */
    memset(ws->bucket_cnt, 0, (size_t)n_exp * sizeof(int));
    for (int b = 0; b < B; b++) {
        ws->sh_gate[b] = fast_sigmoid(q4_vec_dot_f32(H, (const float *)L->ffn_gate_inp_shexp.data, ws->cur + (size_t)b * H));
        float *rl = ws->router_logits + (size_t)b * n_exp;
        softmax_f32(rl, n_exp);

        int   ids[16];
        float wts[16];
        float w_sum = 0.0f;
        for (int k = 0; k < n_used; k++) {
            int best = -1;
            float best_v = -1.0f;
            for (int e = 0; e < n_exp; e++) {
                if (rl[e] > best_v) { best_v = rl[e]; best = e; }
            }
            ids[k] = best;
            wts[k] = best_v;
            rl[best] = -2.0f;
            w_sum += best_v;
        }
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        for (int k = 0; k < n_used; k++) {
            int e = ids[k];
            int idx = ws->bucket_cnt[e]++;
            ws->bucket_tok[(size_t)e * B_max + idx] = b;
            ws->bucket_w[(size_t)e * B_max + idx]   = wts[k] * inv_w;
        }
    }

    int n_active = 0;
    for (int e = 0; e < n_exp; e++) {
        if (ws->bucket_cnt[e] > 0) ws->active_exps[n_active++] = e;
    }

    /* Sort active experts descending by token count (LPT scheduling + hottest experts admitted to cache first!) */
    for (int i = 1; i < n_active; i++) {
        int key = ws->active_exps[i];
        int kc  = ws->bucket_cnt[key];
        int j   = i - 1;
        while (j >= 0 && ws->bucket_cnt[ws->active_exps[j]] < kc) {
            ws->active_exps[j + 1] = ws->active_exps[j];
            j--;
        }
        ws->active_exps[j + 1] = key;
    }

    /* Resolve Dynamic Hot-Expert RAM Cache slots before worker dispatch */
    if (L->exp_cache.capacity > 0) {
        for (int ai = 0; ai < n_active; ai++) {
            int s = L->exp_cache.exp_to_slot[ws->active_exps[ai]];
            if (s >= 0) L->exp_cache.slot_pinned[s] = 1;
        }
        int mh = (m->exp_cache_min_hits > 0) ? m->exp_cache_min_hits : 1;
        for (int ai = 0; ai < n_active; ai++) {
            int e = ws->active_exps[ai];
            int cnt = ws->bucket_cnt[e];
            int fill = 0;
            int s = exp_cache_acquire(&L->exp_cache, e, cnt, mh, &fill);
            ws->active_slot[ai] = (int16_t)s;
            ws->active_fill[ai] = (uint8_t)fill;
            m->exp_cache_total += (uint64_t)cnt;
            if (s >= 0 && !fill) m->exp_cache_hits += (uint64_t)cnt;
        }
    } else {
        for (int ai = 0; ai < n_active; ai++) {
            ws->active_slot[ai] = -1;
            ws->active_fill[ai] = 0;
        }
    }

    /* 4. Execute Shared Expert + ALL active routed experts in ONE single barrier! */
    q4_moe_batch_ctx_t mctx = { .m = m, .L = L, .ws = ws, .B = B, .n_active = n_active };
    atomic_init(&mctx.next_task, 0);
    q4_pool_run(m->pool, moe_batch_worker, &mctx);

    if (L->exp_cache.capacity > 0) {
        for (int ai = 0; ai < n_active; ai++) {
            if (ws->active_slot[ai] >= 0) L->exp_cache.slot_pinned[ws->active_slot[ai]] = 0;
        }
    }

    /* 5. Reduce per-thread accumulators into ws->block_out (NEON) */
    const int nt_run  = q4_pool_nthreads(m->pool);
    const int total_f = B * H;
    memcpy(ws->block_out, ws->thr_acc[0], (size_t)total_f * sizeof(float));
    for (int t = 1; t < nt_run; t++) {
        const float *at = ws->thr_acc[t];
        int i = 0;
        for (; i + 3 < total_f; i += 4) {
            vst1q_f32(ws->block_out + i, vaddq_f32(vld1q_f32(ws->block_out + i), vld1q_f32(at + i)));
        }
        for (; i < total_f; i++) ws->block_out[i] += at[i];
    }
}

static float *prefill_chunk(
    q4_model_t *m, q4_batch_ws_t *ws,
    const int32_t *tokens, const float *ple_emb_chunk,
    int B, int compute_last_logits) {
    const q4_hparams_t *hp = &m->hp;
    const int H      = (int)hp->hidden_size;
    const int hc     = (int)hp->hc_count;
    const int hc_dim = hc * H;
    const int pos0   = m->pos;

    /* 1. Token embeddings -> replicate across hc=4 residual streams */
    size_t emb_rb = q4_row_bytes(m->token_embd.dtype, (uint64_t)H);
    for (int b = 0; b < B; b++) {
        const uint8_t *emb_row = (const uint8_t *)m->token_embd.data + (size_t)tokens[b] * emb_rb;
        float *cb = ws->cur + (size_t)b * H;
        q4_dequantize_row(m->token_embd.dtype, emb_row, cb, H);
        float *rb = ws->res_hc + (size_t)b * hc_dim;
        for (int c = 0; c < hc; c++) memcpy(rb + c * H, cb, (size_t)H * sizeof(float));
    }

    /* 2. All 40 transformer blocks (each weight matrix loaded ONCE for the entire chunk!) */
    for (uint32_t il = 0; il < hp->n_layers; il++) {
        q4_layer_t *L = &m->layers[il];

        if (L->is_ple && ple_emb_chunk != NULL) {
            run_ple_layer_batch(m, L, ws, ple_emb_chunk, B, NULL);
        }

        run_hc_mix_batch(m, ws, B, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, 1);

        if (L->is_recurrent) {
            run_gated_deltanet_batch(m, L, ws, (int)il, B, NULL);
        } else {
            run_qsa_attention_batch(m, L, ws, (int)il, pos0, B);
        }

        run_hc_combine_batch(m, ws, B);

        run_hc_mix_batch(m, ws, B, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, 1);

        run_moe_ffn_batch(m, L, ws, B);

        run_hc_combine_batch(m, ws, B);
    }

    /* 2b. Sync native blk.40 MTP KV-cache over all completed (H[t], tok[t+1]) prompt pairs! */
    if (m->mtp) {
        q4_mtp_t *mtp = m->mtp;
        int n_pairs = mtp->has_prev_h ? B : (B - 1);
        if (n_pairs > 0) {
            float *h_pairs = (float *)malloc((size_t)n_pairs * hc_dim * sizeof(float));
            const int32_t *t_pairs = mtp->has_prev_h ? tokens : (tokens + 1);
            if (h_pairs) {
                if (mtp->has_prev_h) {
                    memcpy(h_pairs, mtp->prev_h, (size_t)hc_dim * sizeof(float));
                    if (B > 1) {
                        memcpy(h_pairs + hc_dim, ws->res_hc, (size_t)(B - 1) * hc_dim * sizeof(float));
                    }
                } else {
                    memcpy(h_pairs, ws->res_hc, (size_t)(B - 1) * hc_dim * sizeof(float));
                }
                q4_mtp_forward_batch(m, h_pairs, t_pairs, n_pairs, 0);
                free(h_pairs);
            }
        }
        memcpy(mtp->prev_h, ws->res_hc + (size_t)(B - 1) * hc_dim, (size_t)hc_dim * sizeof(float));
        mtp->has_prev_h = 1;
    }

    /* 3. Advance sequence state */
    if (m->cached_toks && m->pos + B <= m->max_ctx) {
        memcpy(m->cached_toks + m->pos, tokens, (size_t)B * sizeof(int32_t));
    }
    if (B >= 2) {
        m->prev_tok2 = tokens[B - 2];
        m->prev_tok1 = tokens[B - 1];
    } else if (B == 1) {
        m->prev_tok2 = m->prev_tok1;
        m->prev_tok1 = tokens[0];
    }
    m->pos += B;

    if (!compute_last_logits) return NULL;

    /* 4. Final Output HC mix + lm_head ONLY on the very last prompt token */
    memcpy(m->res_hc, ws->res_hc + (size_t)(B - 1) * hc_dim, (size_t)hc_dim * sizeof(float));
    run_hc_mix(m, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up, 0, m->cur, NULL);
    void *sc = q4_dtype_needs_q8k(m->output_weight.dtype) ? (void *)m->scratch_q8_k : (void *)m->scratch_q8_0;
    q4_matvec(m->pool, m->output_weight.dtype, m->output_weight.data, m->cur, m->logits, (int)hp->vocab_size, H, sc);
    return m->logits;
}

float *q4_prefill_ex(q4_model_t *m, const int32_t *tokens, int n_tokens, int compute_last_logits) {
    if (!m || !tokens || n_tokens <= 0) return NULL;
    if (n_tokens == 1 && !m->mtp) return q4_forward_token(m, tokens[0], compute_last_logits);
    if (m->pos + n_tokens > m->max_ctx) {
        fprintf(stderr, "q4_prefill: context limit %d exceeded (%d + %d)!\n", m->max_ctx, m->pos, n_tokens);
        return NULL;
    }

    /* Auto-configure lossless draft vocab pruning for this prompt:
     * If >15% of non-special prompt tokens fall outside draft_vocab_limit (e.g. CJK/Arabic/Cyrillic),
     * automatically widen draft scan to full vocab; otherwise augment prefix with all rare prompt tokens! */
    if (m->mtp && m->mtp->draft_vocab_limit > 0 && m->mtp->draft_vocab_limit < (int)m->hp.vocab_size) {
        int lim = m->mtp->draft_vocab_limit;
        int n_reg = 0, n_out = 0;
        for (int i = 0; i < n_tokens; i++) {
            int32_t t = tokens[i];
            if (t >= 0 && t < 248000) {
                n_reg++;
                if (t >= lim) n_out++;
            }
            if (t >= lim) q4_mtp_track_token(m, t);
        }
        if (n_reg >= 6 && n_out * 100 > n_reg * 15) {
            m->mtp->draft_vocab_active = (int)m->hp.vocab_size;
        }
    }

    /* Batch-parallel deduplicated SSD fetch for all prompt tokens' Engram rows! */
    float *batch_ple = NULL;
    const size_t H = m->hp.hidden_size;
    if (m->engram && m->hp.ple_n_heads > 0) {
        batch_ple = (float *)malloc((size_t)n_tokens * H * sizeof(float));
        if (batch_ple) {
            q4_engram_fetch_batch(m->engram, tokens, n_tokens, m->prev_tok1, m->prev_tok2, batch_ple);
        }
    }

    /* Phase-Aware Hybrid Scheduling: wake E-Core helpers for compute-bound Batched Prefill! */
    const int use_hybrid_pf = (n_tokens >= 4 && m->prefill_threads > m->decode_threads);
    if (use_hybrid_pf) {
        q4_pool_set_active(m->pool, m->prefill_threads);
    }

    int chunk_max = (n_tokens < Q4_PREFILL_CHUNK) ? n_tokens : Q4_PREFILL_CHUNK;
    q4_batch_ws_t ws;
    if (batch_ws_alloc(m, chunk_max, &ws) != 0) {
        /* Fallback to token-by-token if out of memory */
        batch_ws_free(&ws);
        if (use_hybrid_pf) q4_pool_set_active(m->pool, m->decode_threads);
        float *res = NULL;
        for (int i = 0; i < n_tokens; i++) {
            int is_last = (i == n_tokens - 1);
            const float *ple = batch_ple ? (batch_ple + (size_t)i * H) : NULL;
            res = forward_internal(m, tokens[i], ple, is_last);
        }
        free(batch_ple);
        return res;
    }

    float *res = NULL;
    for (int off = 0; off < n_tokens; off += chunk_max) {
        int B = n_tokens - off;
        if (B > chunk_max) B = chunk_max;
        int is_last_chunk = (compute_last_logits && (off + B == n_tokens));
        const float *ple_c = batch_ple ? (batch_ple + (size_t)off * H) : NULL;
        res = prefill_chunk(m, &ws, tokens + off, ple_c, B, is_last_chunk);
    }

    batch_ws_free(&ws);
    free(batch_ple);
    /* Return immediately to low-latency P-Core cluster for Decode (E-Cores sleep at 0% CPU) */
    if (use_hybrid_pf) {
        q4_pool_set_active(m->pool, m->decode_threads);
    }
    return res;
}

float *q4_prefill(q4_model_t *m, const int32_t *tokens, int n_tokens) {
    return q4_prefill_ex(m, tokens, n_tokens, 1);
}

/* ----------------------------------------------------------------------------
 * Sampler (Greedy / Temperature / Top-K / Top-P / Repeat Penalty)
 * ---------------------------------------------------------------------------- */

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s ? *s : 88172645463325252ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static float rand_u01(uint64_t *s) {
    return (float)((xorshift64(s) >> 11) * (1.0 / 9007199254740992.0));
}

float q4_sampler_rand_u01(q4_sampler_t *s) {
    return rand_u01(&s->rng_state);
}

int32_t q4_sample(const float *logits, int vocab_size, const int32_t *history, int hist_len, q4_sampler_t *s) {
    /* Greedy fast path */
    if (!s || s->temperature <= 0.0f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    int k = (s->top_k > 0 && s->top_k < vocab_size) ? s->top_k : 64;
    q4_score_idx_t *top = (q4_score_idx_t *)malloc((size_t)k * sizeof(q4_score_idx_t));
    for (int i = 0; i < k; i++) { top[i].score = -INFINITY; top[i].idx = 0; }
    float min_top = -INFINITY;
    int min_pos = 0;

    float inv_t = 1.0f / s->temperature;
    for (int i = 0; i < vocab_size; i++) {
        float v = logits[i];
        if (s->repeat_penalty > 1.0f && history && hist_len > 0) {
            int start = (hist_len > 64) ? (hist_len - 64) : 0;
            for (int h = start; h < hist_len; h++) {
                if (history[h] == i) {
                    v = (v > 0.0f) ? (v / s->repeat_penalty) : (v * s->repeat_penalty);
                    break;
                }
            }
        }
        v *= inv_t;
        if (v > min_top) {
            top[min_pos].score = v;
            top[min_pos].idx = i;
            min_top = top[0].score;
            min_pos = 0;
            for (int j = 1; j < k; j++) {
                if (top[j].score < min_top) { min_top = top[j].score; min_pos = j; }
            }
        }
    }

    qsort(top, (size_t)k, sizeof(q4_score_idx_t), cmp_score_desc);
    float mx = top[0].score;
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
        top[i].score = expf(top[i].score - mx);
        sum += top[i].score;
    }
    for (int i = 0; i < k; i++) top[i].score /= sum;

    /* Nucleus (Top-P) cutoff */
    int cut = k;
    if (s->top_p > 0.0f && s->top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < k; i++) {
            cum += top[i].score;
            if (cum >= s->top_p) { cut = i + 1; break; }
        }
    }
    float csum = 0.0f;
    for (int i = 0; i < cut; i++) csum += top[i].score;
    float r = rand_u01(&s->rng_state) * csum;
    float acc = 0.0f;
    int32_t chosen = top[0].idx;
    for (int i = 0; i < cut; i++) {
        acc += top[i].score;
        if (r <= acc) { chosen = top[i].idx; break; }
    }
    free(top);
    return chosen;
}

int q4_sample_dist(
    const float *logits, int vocab_size,
    const int32_t *history, int hist_len,
    q4_sampler_t *s,
    int32_t *out_ids, float *out_probs, int max_k,
    int32_t *out_tok) {
    if (!s || s->temperature <= 0.0f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        if (out_ids && max_k > 0)   out_ids[0] = best;
        if (out_probs && max_k > 0) out_probs[0] = 1.0f;
        if (out_tok) *out_tok = best;
        return 1;
    }

    int k = (s->top_k > 0 && s->top_k < vocab_size) ? s->top_k : 64;
    if (k > max_k) k = max_k;
    q4_score_idx_t top[128];
    if (k > 128) k = 128;
    for (int i = 0; i < k; i++) { top[i].score = -INFINITY; top[i].idx = 0; }
    float min_top = -INFINITY;
    int min_pos = 0;

    float inv_t = 1.0f / s->temperature;
    int h_start = (hist_len > 64) ? (hist_len - 64) : 0;
    for (int i = 0; i < vocab_size; i++) {
        float v = logits[i];
        if (s->repeat_penalty > 1.0f && history && hist_len > 0) {
            for (int h = h_start; h < hist_len; h++) {
                if (history[h] == i) {
                    v = (v > 0.0f) ? (v / s->repeat_penalty) : (v * s->repeat_penalty);
                    break;
                }
            }
        }
        v *= inv_t;
        if (v > min_top) {
            top[min_pos].score = v;
            top[min_pos].idx = i;
            min_top = top[0].score;
            min_pos = 0;
            for (int j = 1; j < k; j++) {
                if (top[j].score < min_top) { min_top = top[j].score; min_pos = j; }
            }
        }
    }

    qsort(top, (size_t)k, sizeof(q4_score_idx_t), cmp_score_desc);
    float mx = top[0].score;
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
        top[i].score = expf(top[i].score - mx);
        sum += top[i].score;
    }
    float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    for (int i = 0; i < k; i++) top[i].score *= inv_sum;

    int cut = k;
    if (s->top_p > 0.0f && s->top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < k; i++) {
            cum += top[i].score;
            if (cum >= s->top_p) { cut = i + 1; break; }
        }
    }
    float csum = 0.0f;
    for (int i = 0; i < cut; i++) csum += top[i].score;
    float inv_csum = (csum > 0.0f) ? (1.0f / csum) : 1.0f;
    for (int i = 0; i < cut; i++) {
        out_ids[i]   = top[i].idx;
        out_probs[i] = top[i].score * inv_csum;
    }

    if (out_tok) {
        float r = rand_u01(&s->rng_state);
        float acc = 0.0f;
        int32_t chosen = out_ids[0];
        for (int i = 0; i < cut; i++) {
            acc += out_probs[i];
            if (r <= acc) { chosen = out_ids[i]; break; }
        }
        *out_tok = chosen;
    }
    return cut;
}

int32_t q4_sample_residual(
    const int32_t *p_ids, const float *p_probs, int p_k,
    const int32_t *q_ids, const float *q_probs, int q_k,
    q4_sampler_t *s) {
    float res[128];
    float sum = 0.0f;
    int n = (p_k > 128) ? 128 : p_k;
    for (int i = 0; i < n; i++) {
        float qp = 0.0f;
        int32_t id = p_ids[i];
        for (int j = 0; j < q_k; j++) {
            if (q_ids[j] == id) { qp = q_probs[j]; break; }
        }
        float diff = p_probs[i] - qp;
        res[i] = (diff > 0.0f) ? diff : 0.0f;
        sum += res[i];
    }
    if (sum <= 1e-12f) {
        return p_ids[0];
    }
    float r = rand_u01(&s->rng_state) * sum;
    float acc = 0.0f;
    for (int i = 0; i < n; i++) {
        acc += res[i];
        if (r <= acc) return p_ids[i];
    }
    return p_ids[n - 1];
}

/* ============================================================================
 * Native blk.40 Multi-Token Prediction (MTP) Speculative Decoding
 * ============================================================================ */

void q4_mtp_free(q4_model_t *m) {
    if (!m || !m->mtp) return;
    q4_mtp_t *mtp = m->mtp;
    for (int k = 0; k < mtp->max_drafts; k++) {
        for (uint32_t il = 0; il < m->hp.n_layers; il++) {
            free(mtp->ckpt[k].ssm_state[il]);
            free(mtp->ckpt[k].ssm_conv_hist[il]);
        }
        free(mtp->ckpt[k].ple_conv_hist);
    }
    if (mtp->verify_ws) {
        batch_ws_free(mtp->verify_ws);
        free(mtp->verify_ws);
    }
    free(mtp->k_cache);
    free(mtp->v_cache);
    free(mtp->idx_raw_k);
    free(mtp->idx_pooled_k);
    free(mtp->prev_h);
    free(mtp->eh_in);
    free(mtp->draft_h);
    free(mtp->draft_logits);
    free(mtp->verify_logits);
    free(mtp->verify_res_hc);
    free(mtp->verify_ple_emb);
    free(mtp->pinned_buf);
    free(mtp->pinned_exp_buf);
    if (mtp->mmap_base && mtp->mmap_base != MAP_FAILED) munmap(mtp->mmap_base, mtp->mmap_size);
    if (mtp->fd >= 0) close(mtp->fd);
    free(mtp);
    m->mtp = NULL;
}

int q4_mtp_load(q4_model_t *m, const char *mtp_path, int max_drafts) {
    if (!m || !mtp_path || mtp_path[0] == '\0') return -1;
    if (m->mtp) q4_mtp_free(m);

    if (max_drafts < 1) max_drafts = 1;
    if (max_drafts > Q4_MTP_MAX_DRAFTS) max_drafts = Q4_MTP_MAX_DRAFTS;

    int fd = open(mtp_path, O_RDONLY);
    if (fd < 0) {
        perror("q4_mtp_load: open");
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        perror("q4_mtp_load: fstat");
        close(fd);
        return -1;
    }
    size_t fsize = (size_t)st.st_size;
    void *base = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        perror("q4_mtp_load: mmap");
        close(fd);
        return -1;
    }

    const q4bin_header_t *hdr = (const q4bin_header_t *)base;
    if (hdr->magic != Q4MTP_MAGIC || hdr->version != Q4MTP_VERSION) {
        if (hdr->magic == Q4MTP_MAGIC && hdr->version == 1U) {
            fprintf(stderr, "q4_mtp_load: legacy q4mtp v1 detected (%s).\n"
                            "  Upgrade locally in ~20s (no download) with:\n"
                            "    python3 tools/pack_q4bin.py --upgrade-v2 --out-dir weights\n", mtp_path);
        } else {
            fprintf(stderr, "q4_mtp_load: bad magic/version 0x%08x v%u (expected v%u)\n",
                    hdr->magic, hdr->version, Q4MTP_VERSION);
        }
        munmap(base, fsize);
        close(fd);
        return -1;
    }
    if (hdr->hp.hidden_size != m->hp.hidden_size ||
        hdr->hp.hc_count    != m->hp.hc_count ||
        hdr->hp.n_heads     != m->hp.n_heads ||
        hdr->hp.n_kv_heads  != m->hp.n_kv_heads ||
        hdr->hp.head_dim    != m->hp.head_dim ||
        hdr->hp.n_experts   != m->hp.n_experts ||
        hdr->hp.vocab_size  != m->hp.vocab_size) {
        fprintf(stderr, "q4_mtp_load: hyperparameters in %s do not match trunk model\n", mtp_path);
        munmap(base, fsize);
        close(fd);
        return -1;
    }

    q4_mtp_t *mtp = (q4_mtp_t *)calloc(1, sizeof(q4_mtp_t));
    if (!mtp) { munmap(base, fsize); close(fd); return -1; }
    mtp->fd         = fd;
    mtp->mmap_base  = base;
    mtp->mmap_size  = fsize;
    mtp->max_drafts = max_drafts;
    mtp->eh_order    = 0; /* [enorm(e); hnorm(h)[c]] — verified 93.3% vs 0.0% on real weights */
    mtp->rope_offset = 1; /* token_{p+1} position alignment — verified on real weights */
    mtp->draft_vocab_limit  = (m->hp.vocab_size >= 100000) ? 98304 : (int)m->hp.vocab_size;
    mtp->draft_vocab_active = mtp->draft_vocab_limit;
    mtp->n_extra_vocab      = 0;
    mtp->adaptive           = 0;
    m->mtp = mtp;
    q4_mtp_track_token(m, (int32_t)m->hp.eos_token_id);
    q4_mtp_track_token(m, (int32_t)m->hp.eot_token_id);
    if (m->hp.vocab_size > 248070) {
        q4_mtp_track_token(m, 248068); /* <think> */
        q4_mtp_track_token(m, 248069); /* </think> */
    }

    const uint8_t *b = (const uint8_t *)base;
    const q4_tensor_entry_t *dir = (const q4_tensor_entry_t *)(b + hdr->dir_offset);
    uint32_t nt = hdr->n_tensors;
    uint32_t mtp_il = m->hp.n_layers; /* 40 for real Qwen4, 4 for synthetic */

    /* Calculate ~32.2 MiB always-active non-expert size & expert slot size */
    size_t hot_bytes = 0;
    size_t one_slot_bytes = 0;
    size_t all_exp_bytes = 0;
    for (uint32_t i = 0; i < nt; i++) {
        const q4_tensor_entry_t *e = &dir[i];
        if (e->expert_stride > 0) {
            one_slot_bytes += align128((size_t)(e->slice_bytes ? e->slice_bytes : e->expert_stride));
            all_exp_bytes  += align128((size_t)e->nbytes);
            if (m->expert_madv_random && e->nbytes > 0) {
                madvise_interior(b, e->offset, e->nbytes, m->page_size, MADV_RANDOM);
            }
        } else {
            hot_bytes += align128((size_t)e->nbytes);
        }
    }

    int nocache_fd = open(mtp_path, O_RDONLY);
    if (nocache_fd >= 0) {
#ifdef F_NOCACHE
        fcntl(nocache_fd, F_NOCACHE, 1);
#endif
    }

    /* Always pin the ~32.2 MiB non-expert weights of blk.40 in anonymous RAM */
    q4_pin_ctx_t pin_ctx = { .pin_fd = nocache_fd, .pin_buf = NULL, .pin_cap = 0, .pin_used = 0, .page_size = m->page_size };
    if (hot_bytes > 0) {
        void *pbuf = NULL;
        if (posix_memalign(&pbuf, 128, hot_bytes) == 0 && pbuf) {
            mtp->pinned_buf   = (uint8_t *)pbuf;
            mtp->pinned_bytes = hot_bytes;
            pin_ctx.pin_buf   = mtp->pinned_buf;
            pin_ctx.pin_cap   = hot_bytes;
        }
    }

    /* Optional hot-expert cache for blk.40 (up to 48 slots ~81 MiB when trunk uses exp_cache,
     * or full static pin when trunk statically pinned 100% of all experts) */
    int full_pin_exp = (m->pinned_exp_layers == (int)m->hp.n_layers && m->exp_cache_slots == 0 && m->pinned_exp_bytes > 0);
    int dyn_slots = 0;
    if (!full_pin_exp && m->exp_cache_slots > 0 && one_slot_bytes > 0) {
        dyn_slots = m->exp_cache_slots;
        if (dyn_slots > 48) dyn_slots = 48;
        if (dyn_slots > (int)m->hp.n_experts) dyn_slots = (int)m->hp.n_experts;
    }

    q4_pin_ctx_t exp_pin_ctx = { .pin_fd = nocache_fd, .pin_buf = NULL, .pin_cap = 0, .pin_used = 0, .page_size = m->page_size };
    if (full_pin_exp && all_exp_bytes > 0) {
        void *ebuf = NULL;
        if (posix_memalign(&ebuf, 128, all_exp_bytes) == 0 && ebuf) {
            mtp->pinned_exp_buf   = (uint8_t *)ebuf;
            mtp->pinned_exp_bytes = all_exp_bytes;
            exp_pin_ctx.pin_buf   = mtp->pinned_exp_buf;
            exp_pin_ctx.pin_cap   = all_exp_bytes;
        } else {
            full_pin_exp = 0;
        }
    } else if (dyn_slots > 0) {
        size_t ebytes = (size_t)dyn_slots * one_slot_bytes;
        void *ebuf = NULL;
        if (posix_memalign(&ebuf, 128, ebytes) == 0 && ebuf) {
            mtp->pinned_exp_buf   = (uint8_t *)ebuf;
            mtp->pinned_exp_bytes = ebytes;
            mtp->exp_cache_slots  = dyn_slots;
        } else {
            dyn_slots = 0;
        }
    }

    q4_layer_t *L = &mtp->layer;
    L->is_recurrent = 0;
    L->is_ple       = 0;
    L->exps_pinned  = full_pin_exp;

    int err = 0;
    char tname[96];
    #define BIND_M(field, suffix) do { \
        snprintf(tname, sizeof(tname), "blk.%u.%s", mtp_il, suffix); \
        err |= bind_tensor(b, dir, nt, tname, &L->field, 1, 1, &pin_ctx); \
    } while (0)
    #define BIND_N(field, suffix) do { \
        snprintf(tname, sizeof(tname), "blk.%u.%s", mtp_il, suffix); \
        err |= bind_tensor(b, dir, nt, tname, &mtp->field, 1, 1, &pin_ctx); \
    } while (0)

    BIND_N(nextn_enorm,        "nextn.enorm.weight");
    BIND_N(nextn_hnorm,        "nextn.hnorm.weight");
    BIND_N(nextn_eh_proj,      "nextn.eh_proj.weight");
    BIND_N(nextn_hc_head_norm, "nextn.hc_head_norm.weight");
    BIND_N(nextn_hc_head_down, "nextn.hc_head_down.weight");
    BIND_N(nextn_hc_head_up,   "nextn.hc_head_up.weight");

    BIND_M(hc_attn_norm,        "hc_attn_norm.weight");
    BIND_M(hc_attn_down_inject, "hc_attn_down_inject.weight");
    BIND_M(hc_attn_up,          "hc_attn_up.weight");
    BIND_M(hc_ffn_norm,         "hc_ffn_norm.weight");
    BIND_M(hc_ffn_down_inject,  "hc_ffn_down_inject.weight");
    BIND_M(hc_ffn_up,           "hc_ffn_up.weight");

    BIND_M(attn_q,         "attn_q.weight");
    BIND_M(attn_k,         "attn_k.weight");
    BIND_M(attn_v,         "attn_v.weight");
    BIND_M(attn_output,    "attn_output.weight");
    BIND_M(attn_q_norm,    "attn_q_norm.weight");
    BIND_M(attn_k_norm,    "attn_k_norm.weight");
    BIND_M(indexer_q_proj, "indexer.q_proj.weight");
    BIND_M(indexer_k_proj, "indexer.k_proj.weight");
    BIND_M(indexer_q_norm, "indexer.q_norm.weight");
    BIND_M(indexer_k_norm, "indexer.k_norm.weight");

    BIND_M(ffn_gate_inp,       "ffn_gate_inp.weight");
    snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_exps.weight", mtp_il);
    err |= bind_tensor(b, dir, nt, tname, &L->ffn_gate_exps, 1, full_pin_exp, &exp_pin_ctx);
    snprintf(tname, sizeof(tname), "blk.%u.ffn_up_exps.weight", mtp_il);
    err |= bind_tensor(b, dir, nt, tname, &L->ffn_up_exps,   1, 0,            &exp_pin_ctx);
    snprintf(tname, sizeof(tname), "blk.%u.ffn_down_exps.weight", mtp_il);
    err |= bind_tensor(b, dir, nt, tname, &L->ffn_down_exps, 1, 0,            &exp_pin_ctx);
    if (full_pin_exp && !err && L->ffn_gate_exps.data != (const void *)(b + L->ffn_gate_exps.file_offset)) {
        const uint8_t *gbase = (const uint8_t *)L->ffn_gate_exps.data;
        L->ffn_up_exps.data   = gbase + (L->ffn_up_exps.file_offset   - L->ffn_gate_exps.file_offset);
        L->ffn_down_exps.data = gbase + (L->ffn_down_exps.file_offset - L->ffn_gate_exps.file_offset);
    }
    BIND_M(ffn_gate_inp_shexp, "ffn_gate_inp_shexp.weight");
    BIND_M(ffn_gate_shexp,     "ffn_gate_shexp.weight");
    BIND_M(ffn_up_shexp,       "ffn_up_shexp.weight");
    BIND_M(ffn_down_shexp,     "ffn_down_shexp.weight");
    #undef BIND_M
    #undef BIND_N

    if (nocache_fd >= 0) close(nocache_fd);
    if (pin_ctx.pin_buf) mtp->pinned_bytes = pin_ctx.pin_used;

    if (dyn_slots > 0 && mtp->pinned_exp_buf) {
        q4_exp_cache_t *ec = &L->exp_cache;
        ec->capacity   = dyn_slots;
        ec->used       = 0;
        ec->clock_hand = 0;
        ec->access_tick = 0;
        ec->off_up     = (size_t)(L->ffn_up_exps.file_offset   - L->ffn_gate_exps.file_offset);
        ec->off_down   = (size_t)(L->ffn_down_exps.file_offset - L->ffn_gate_exps.file_offset);
        ec->slot_bytes = align128(ec->off_down + (size_t)L->ffn_down_exps.slice_bytes);
        ec->pool       = mtp->pinned_exp_buf;
        ec->mmap_base  = (const uint8_t *)mtp->mmap_base;
        for (int e = 0; e < 256; e++) {
            ec->exp_to_slot[e] = -1;
            ec->slot_to_exp[e] = -1;
            ec->hits[e]        = 0;
            ec->slot_ref[e]    = 0;
            ec->slot_pinned[e] = 0;
        }
    }

    if (err) {
        q4_mtp_free(m);
        return -1;
    }

    /* Allocate blk.40 KV-cache + Indexer cache */
    const q4_hparams_t *hp = &m->hp;
    const size_t H      = hp->hidden_size;
    const size_t hc     = hp->hc_count;
    const size_t hc_dim = hc * H;
    const size_t max_blocks = ((size_t)m->max_ctx / hp->indexer_compress) + 4;

    mtp->k_cache      = (uint16_t *)aligned_calloc((size_t)m->max_ctx * hp->n_kv_heads * hp->head_dim, sizeof(uint16_t));
    mtp->v_cache      = (uint16_t *)aligned_calloc((size_t)m->max_ctx * hp->n_kv_heads * hp->head_dim, sizeof(uint16_t));
    mtp->idx_raw_k    = (float *)aligned_calloc((size_t)m->max_ctx * hp->indexer_head_dim, sizeof(float));
    mtp->idx_pooled_k = (float *)aligned_calloc(max_blocks * hp->indexer_head_dim, sizeof(float));

    mtp->prev_h         = (float *)aligned_calloc(hc_dim, sizeof(float));
    mtp->eh_in          = (float *)aligned_calloc(hc * 2 * H, sizeof(float));
    mtp->draft_h        = (float *)aligned_calloc(hc_dim, sizeof(float));
    mtp->draft_logits   = (float *)aligned_calloc(hp->vocab_size, sizeof(float));
    mtp->verify_logits  = (float *)aligned_calloc((size_t)Q4_MTP_MAX_BATCH * hp->vocab_size, sizeof(float));
    mtp->verify_res_hc  = (float *)aligned_calloc((size_t)Q4_MTP_MAX_BATCH * hc_dim, sizeof(float));
    mtp->verify_ple_emb = (float *)aligned_calloc((size_t)Q4_MTP_MAX_BATCH * H, sizeof(float));

    mtp->verify_ws = (q4_batch_ws_t *)calloc(1, sizeof(q4_batch_ws_t));
    if (!mtp->verify_ws || batch_ws_alloc(m, Q4_MTP_MAX_BATCH, mtp->verify_ws) != 0) {
        q4_mtp_free(m);
        return -1;
    }

    /* Allocate max_drafts DeltaNet + PLE rollback checkpoints (~63 MiB each on 35B) */
    const size_t conv_dim = (size_t)hp->ssm_n_k_heads * hp->ssm_state_size * 2 +
                            (size_t)hp->ssm_n_v_heads * hp->ssm_state_size;
    const size_t ssm_elems  = (size_t)hp->ssm_n_v_heads * hp->ssm_state_size * hp->ssm_state_size;
    const size_t conv_elems = (size_t)(hp->ssm_conv_kernel - 1) * conv_dim;
    for (int k = 0; k < max_drafts; k++) {
        for (uint32_t il = 0; il < hp->n_layers; il++) {
            if (m->layers[il].is_recurrent) {
                mtp->ckpt[k].ssm_state[il]     = (float *)aligned_calloc(ssm_elems, sizeof(float));
                mtp->ckpt[k].ssm_conv_hist[il] = (float *)aligned_calloc(conv_elems, sizeof(float));
                if (!mtp->ckpt[k].ssm_state[il] || !mtp->ckpt[k].ssm_conv_hist[il]) {
                    q4_mtp_free(m);
                    return -1;
                }
            }
        }
        mtp->ckpt[k].ple_conv_hist = (float *)aligned_calloc((size_t)m->ple_conv_hist_len * hc_dim, sizeof(float));
        if (!mtp->ckpt[k].ple_conv_hist) {
            q4_mtp_free(m);
            return -1;
        }
    }

    return 0;
}

static void mtp_build_eh_proj(q4_model_t *m, const float *h_in, int32_t tok_in, float *out_res_hc) {
    q4_mtp_t *mtp = m->mtp;
    const q4_hparams_t *hp = &m->hp;
    const int H  = (int)hp->hidden_size;
    const int hc = (int)hp->hc_count;

    /* 1. enorm(token_embd[tok_in]) -> m->block_out [H] */
    size_t emb_rb = q4_row_bytes(m->token_embd.dtype, (uint64_t)H);
    const uint8_t *emb_row = (const uint8_t *)m->token_embd.data + (size_t)tok_in * emb_rb;
    q4_dequantize_row(m->token_embd.dtype, emb_row, m->cur, H);
    rms_norm_f32(m->cur, (const float *)mtp->nextn_enorm.data, m->block_out, H, hp->rms_norm_eps);

    /* 2. grouped hnorm(h_in) -> m->xn [hc * H] */
    grouped_rms_norm_f32(h_in, (const float *)mtp->nextn_hnorm.data, m->xn, hc, H, hp->rms_norm_eps);

    /* 3. Per-stream concat -> eh_in [hc * 2 * H] */
    for (int c = 0; c < hc; c++) {
        float *dst = mtp->eh_in + (size_t)c * 2 * H;
        const float *hc_vec = m->xn + (size_t)c * H;
        if (mtp->eh_order == 0) {
            memcpy(dst,     m->block_out, (size_t)H * sizeof(float));
            memcpy(dst + H, hc_vec,       (size_t)H * sizeof(float));
        } else {
            memcpy(dst,     hc_vec,       (size_t)H * sizeof(float));
            memcpy(dst + H, m->block_out, (size_t)H * sizeof(float));
        }
    }

    /* 4. Batched eh_proj over all hc=4 streams (reads 4.5 MiB weight ONCE!) */
    void *sc = q4_dtype_needs_q8k(mtp->nextn_eh_proj.dtype)
               ? (void *)mtp->verify_ws->q8k
               : (void *)mtp->verify_ws->q80;
    q4_matmul(m->pool, mtp->nextn_eh_proj.dtype, mtp->nextn_eh_proj.data,
              mtp->eh_in, out_res_hc, hc, H, 2 * H, H, sc);
}

void q4_mtp_track_token(q4_model_t *m, int32_t tok) {
    if (!m || !m->mtp) return;
    q4_mtp_t *mtp = m->mtp;
    if (tok < 0 || tok >= (int32_t)m->hp.vocab_size) return;
    if (mtp->draft_vocab_limit <= 0 || tok < mtp->draft_vocab_limit) return;
    if (mtp->n_extra_vocab >= 256) return;
    for (int i = 0; i < mtp->n_extra_vocab; i++) {
        if (mtp->extra_vocab_ids[i] == tok) return;
    }
    mtp->extra_vocab_ids[mtp->n_extra_vocab++] = tok;
}

static void mtp_compute_draft_logits(q4_model_t *m) {
    q4_mtp_t *mtp = m->mtp;
    const q4_hparams_t *hp = &m->hp;
    const int H      = (int)hp->hidden_size;
    const int hc_dim = (int)hp->hc_count * H;
    const int V      = (int)hp->vocab_size;

    memcpy(m->res_hc, mtp->draft_h, (size_t)hc_dim * sizeof(float));
    run_hc_mix(m, &mtp->nextn_hc_head_norm, &mtp->nextn_hc_head_down, &mtp->nextn_hc_head_up, 0, m->cur, NULL);

    void *sc = q4_dtype_needs_q8k(m->output_weight.dtype) ? (void *)m->scratch_q8_k : (void *)m->scratch_q8_0;
    const int V_scan = (mtp->draft_vocab_active > 0 && mtp->draft_vocab_active < V) ? mtp->draft_vocab_active : V;
    const int lm_t = (m->prefill_threads >= 7) ? 7 : m->prefill_threads;
    const int switch_lm = (lm_t > m->decode_threads && q4_pool_nthreads(m->pool) == m->decode_threads && V_scan >= 16384);
    if (switch_lm) q4_pool_set_active(m->pool, lm_t);
    q4_matvec(m->pool, m->output_weight.dtype, m->output_weight.data, m->cur, mtp->draft_logits, V_scan, H, sc);
    if (switch_lm) q4_pool_set_active(m->pool, m->decode_threads);

    if (V_scan < V) {
        /* Mask unscanned rare tail rows to -1e9f and score special + prompt/context extra rows (~0.002 ms) */
        const float32x4_t vneg = vdupq_n_f32(-1e9f);
        int i = V_scan;
        for (; i + 3 < V; i += 4) vst1q_f32(mtp->draft_logits + i, vneg);
        for (; i < V; i++) mtp->draft_logits[i] = -1e9f;

        const size_t rb = q4_row_bytes(m->output_weight.dtype, (uint64_t)H);
        const uint8_t *Wbase = (const uint8_t *)m->output_weight.data;
        const q4_block_q8_0_t *x0 = q4_dtype_needs_q80(m->output_weight.dtype) ? m->scratch_q8_0 : NULL;
        const q4_block_q8_k_t *xk = q4_dtype_needs_q8k(m->output_weight.dtype) ? m->scratch_q8_k : NULL;
        for (int e = 0; e < mtp->n_extra_vocab; e++) {
            int32_t id = mtp->extra_vocab_ids[e];
            if (id >= V_scan && id < V) {
                float val = -1e9f;
                q4_matvec_prequant(NULL, m->output_weight.dtype, Wbase + (size_t)id * rb,
                                   m->cur, x0, xk, &val, 1, H);
                mtp->draft_logits[id] = val;
            }
        }
    }
}

float *q4_mtp_forward_batch(q4_model_t *m, const float *h_in_batch, const int32_t *tok_in_batch, int B, int compute_last_logits) {
    if (!m || !m->mtp || !h_in_batch || !tok_in_batch || B <= 0) return NULL;
    q4_mtp_t *mtp = m->mtp;
    const q4_hparams_t *hp = &m->hp;
    const int H      = (int)hp->hidden_size;
    const int hc     = (int)hp->hc_count;
    const int hc_dim = hc * H;

    if (mtp->pos + B > m->max_ctx) {
        fprintf(stderr, "q4_mtp_forward_batch: context limit %d exceeded (%d + %d)\n", m->max_ctx, mtp->pos, B);
        return NULL;
    }

    q4_qsa_cache_t cache = {
        .k_cache      = mtp->k_cache,
        .v_cache      = mtp->v_cache,
        .idx_raw_k    = mtp->idx_raw_k,
        .idx_pooled_k = mtp->idx_pooled_k,
    };

    if (B == 1) {
        /* Ultra-fast single-token path using fused q4_hc_up_sigmoid_mix */
        mtp_build_eh_proj(m, h_in_batch, tok_in_batch[0], m->res_hc);
        q4_layer_t *L = &mtp->layer;
        float inject[8];
        run_hc_mix(m, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, 1, m->cur, inject);
        run_qsa_attention_ex(m, L, &cache, mtp->pos, mtp->rope_offset);
        run_hc_combine(m, m->block_out, inject);
        run_hc_mix(m, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, 1, m->cur, inject);
        run_moe_ffn(m, L);
        run_hc_combine(m, m->block_out, inject);

        memcpy(mtp->draft_h, m->res_hc, (size_t)hc_dim * sizeof(float));
        mtp->pos++;

        if (!compute_last_logits) return NULL;
        mtp_compute_draft_logits(m);
        return mtp->draft_logits;
    }

    /* Batched blk.40 path (reads blk.40 weights ONCE across all B tokens!) */
    q4_batch_ws_t tmp_ws;
    q4_batch_ws_t *ws = NULL;
    int owns_ws = 0;
    if (B <= Q4_MTP_MAX_BATCH) {
        ws = mtp->verify_ws;
    } else {
        if (batch_ws_alloc(m, B, &tmp_ws) != 0) {
            batch_ws_free(&tmp_ws);
            return NULL;
        }
        ws = &tmp_ws;
        owns_ws = 1;
    }

    for (int b = 0; b < B; b++) {
        mtp_build_eh_proj(m, h_in_batch + (size_t)b * hc_dim, tok_in_batch[b], ws->res_hc + (size_t)b * hc_dim);
    }

    q4_layer_t *L = &mtp->layer;
    run_hc_mix_batch(m, ws, B, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, 1);
    run_qsa_attention_batch_ex(m, L, ws, &cache, mtp->pos, mtp->rope_offset, B);
    run_hc_combine_batch(m, ws, B);
    run_hc_mix_batch(m, ws, B, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, 1);
    run_moe_ffn_batch(m, L, ws, B);
    run_hc_combine_batch(m, ws, B);

    memcpy(mtp->draft_h, ws->res_hc + (size_t)(B - 1) * hc_dim, (size_t)hc_dim * sizeof(float));
    mtp->pos += B;

    if (owns_ws) batch_ws_free(&tmp_ws);

    if (!compute_last_logits) return NULL;
    mtp_compute_draft_logits(m);
    return mtp->draft_logits;
}

float *q4_mtp_step(q4_model_t *m, const float *h_in, int32_t tok_in, int compute_logits) {
    return q4_mtp_forward_batch(m, h_in, &tok_in, 1, compute_logits);
}

float *q4_verify_batch(q4_model_t *m, const int32_t *tokens, int B) {
    if (!m || !m->mtp || !tokens || B <= 0 || B > Q4_MTP_MAX_BATCH) return NULL;
    q4_mtp_t *mtp = m->mtp;
    const q4_hparams_t *hp = &m->hp;
    const int H      = (int)hp->hidden_size;
    const int hc     = (int)hp->hc_count;
    const int hc_dim = hc * H;

    if (m->pos + B > m->max_ctx) {
        fprintf(stderr, "q4_verify_batch: context limit %d exceeded (%d + %d)\n", m->max_ctx, m->pos, B);
        return NULL;
    }

    if (B == 1) {
        float *l = q4_forward_token(m, tokens[0], 1);
        if (!l) return NULL;
        memcpy(mtp->verify_res_hc, mtp->prev_h, (size_t)hc_dim * sizeof(float));
        memcpy(mtp->verify_logits, l, (size_t)hp->vocab_size * sizeof(float));
        return mtp->verify_logits;
    }

    /* Wake Hybrid P+E helpers for compute-rich B>=2 speculative verification (7T for B=2/3, all P+E for B=4)! */
    const int orig_t = q4_pool_nthreads(m->pool);
    const int ver_t  = (B >= 4) ? m->prefill_threads : ((m->prefill_threads >= 7) ? 7 : m->prefill_threads);
    const int switch_ver = (ver_t > orig_t && (int)hp->hidden_size >= 1024);
    if (switch_ver) q4_pool_set_active(m->pool, ver_t);

    /* 1. Kick off async SSD Engram prefetch BEFORE Layer 0 (0 pthread_create, overlaps Layer 0 compute!) */
    int use_async_ple = (m->engram != NULL && hp->ple_n_heads > 0);
    if (use_async_ple) {
        q4_engram_prefetch_batch_async(m->engram, tokens, B, m->prev_tok1, m->prev_tok2);
    }

    q4_batch_ws_t *ws = mtp->verify_ws;
    const int pos0 = m->pos;

    /* 2. Token embeddings -> replicate across hc=4 streams */
    size_t emb_rb = q4_row_bytes(m->token_embd.dtype, (uint64_t)H);
    for (int b = 0; b < B; b++) {
        const uint8_t *emb_row = (const uint8_t *)m->token_embd.data + (size_t)tokens[b] * emb_rb;
        float *cb = ws->cur + (size_t)b * H;
        q4_dequantize_row(m->token_embd.dtype, emb_row, cb, H);
        float *rb = ws->res_hc + (size_t)b * hc_dim;
        for (int c = 0; c < hc; c++) memcpy(rb + c * H, cb, (size_t)H * sizeof(float));
    }

    /* 3. All 40 trunk layers with parallel per-token DeltaNet+PLE checkpointing after b = 0..B-2 */
    for (uint32_t il = 0; il < hp->n_layers; il++) {
        q4_layer_t *L = &m->layers[il];

        if (L->is_ple && use_async_ple) {
            q4_engram_prefetch_batch_wait(m->engram, mtp->verify_ple_emb);
            run_ple_layer_batch(m, L, ws, mtp->verify_ple_emb, B, mtp->ckpt);
        }

        run_hc_mix_batch(m, ws, B, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, 1);

        if (L->is_recurrent) {
            run_gated_deltanet_batch(m, L, ws, (int)il, B, mtp->ckpt);
        } else {
            run_qsa_attention_batch(m, L, ws, (int)il, pos0, B);
        }

        run_hc_combine_batch(m, ws, B);

        run_hc_mix_batch(m, ws, B, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, 1);

        run_moe_ffn_batch(m, L, ws, B);

        run_hc_combine_batch(m, ws, B);
    }

    /* 4. Save all B Layer-39 residual states for MTP syncing & next-cycle drafting */
    memcpy(mtp->verify_res_hc, ws->res_hc, (size_t)B * hc_dim * sizeof(float));
    memcpy(mtp->prev_h, ws->res_hc + (size_t)(B - 1) * hc_dim, (size_t)hc_dim * sizeof(float));
    mtp->has_prev_h = 1;

    /* Advance trunk sequence state to post-batch position (rolled back only if a draft is rejected) */
    if (m->cached_toks && m->pos + B <= m->max_ctx) {
        memcpy(m->cached_toks + m->pos, tokens, (size_t)B * sizeof(int32_t));
    }
    m->prev_tok2 = tokens[B - 2];
    m->prev_tok1 = tokens[B - 1];
    m->pos += B;

    /* 5. Batched Output HC mix + ONE single lm_head GEMM for ALL B tokens (already running at ver_t!) */
    run_hc_mix_batch(m, ws, B, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up, 0);
    void *sc = q4_dtype_needs_q8k(m->output_weight.dtype) ? (void *)ws->q8k : (void *)ws->q80;
    q4_matmul(m->pool, m->output_weight.dtype, m->output_weight.data,
              ws->cur, mtp->verify_logits, B, (int)hp->vocab_size, H, (int)hp->vocab_size, sc);
    if (switch_ver) q4_pool_set_active(m->pool, orig_t);

    return mtp->verify_logits;
}

typedef struct {
    q4_model_t            *m;
    const q4_state_ckpt_t *ckpt;
    size_t                 ssm_bytes;
    size_t                 conv_bytes;
} q4_rollback_ctx_t;

static void rollback_ssm_worker(int tid, int n_threads, void *arg) {
    const q4_rollback_ctx_t *c = (const q4_rollback_ctx_t *)arg;
    q4_model_t *m = c->m;
    const q4_state_ckpt_t *ck = c->ckpt;
    const int n_layers = (int)m->hp.n_layers;
    for (int il = tid; il < n_layers; il += n_threads) {
        if (m->layers[il].is_recurrent) {
            memcpy(m->ssm_state[il],     ck->ssm_state[il],     c->ssm_bytes);
            memcpy(m->ssm_conv_hist[il], ck->ssm_conv_hist[il], c->conv_bytes);
            m->ssm_conv_head[il] = ck->ssm_conv_head[il];
        }
    }
}

void q4_rollback_state(q4_model_t *m, int ckpt_idx, int new_pos, int32_t prev1, int32_t prev2) {
    if (!m || !m->mtp || ckpt_idx < 0 || ckpt_idx >= m->mtp->max_drafts) return;
    const q4_hparams_t *hp = &m->hp;
    const q4_state_ckpt_t *ck = &m->mtp->ckpt[ckpt_idx];
    const size_t hc_dim   = (size_t)hp->hc_count * hp->hidden_size;
    const size_t conv_dim = (size_t)hp->ssm_n_k_heads * hp->ssm_state_size * 2 +
                            (size_t)hp->ssm_n_v_heads * hp->ssm_state_size;

    q4_rollback_ctx_t rctx = {
        .m          = m,
        .ckpt       = ck,
        .ssm_bytes  = (size_t)hp->ssm_n_v_heads * hp->ssm_state_size * hp->ssm_state_size * sizeof(float),
        .conv_bytes = (size_t)(hp->ssm_conv_kernel - 1) * conv_dim * sizeof(float),
    };
    q4_pool_run(m->pool, rollback_ssm_worker, &rctx);

    memcpy(m->ple_conv_hist, ck->ple_conv_hist, (size_t)m->ple_conv_hist_len * hc_dim * sizeof(float));
    m->ple_conv_head = ck->ple_conv_head;

    memcpy(m->mtp->prev_h, m->mtp->verify_res_hc + (size_t)ckpt_idx * hc_dim, hc_dim * sizeof(float));
    m->mtp->has_prev_h = 1;

    m->pos       = new_pos;
    m->prev_tok1 = prev1;
    m->prev_tok2 = prev2;
}

/* ============================================================================
 * Prefix Caching (DeltaNet + PLE ~63 MiB Snapshot + Append-Only KV Prefix Reuse)
 * ============================================================================ */

static void save_ssm_worker(int tid, int n_threads, void *arg) {
    const q4_rollback_ctx_t *c = (const q4_rollback_ctx_t *)arg;
    const q4_model_t *m = c->m;
    q4_state_ckpt_t *ck = (q4_state_ckpt_t *)c->ckpt;
    const int n_layers = (int)m->hp.n_layers;
    for (int il = tid; il < n_layers; il += n_threads) {
        if (m->layers[il].is_recurrent) {
            memcpy(ck->ssm_state[il],     m->ssm_state[il],     c->ssm_bytes);
            memcpy(ck->ssm_conv_hist[il], m->ssm_conv_hist[il], c->conv_bytes);
            ck->ssm_conv_head[il] = m->ssm_conv_head[il];
        }
    }
}

void q4_prefix_clear(q4_model_t *m) {
    if (!m) return;
    m->prefix_cache.valid = 0;
    m->prefix_cache.pos   = 0;
}

int q4_prefix_save(q4_model_t *m) {
    if (!m || m->pos <= 0 || m->pos > m->max_ctx) return -1;
    const q4_hparams_t *hp = &m->hp;
    const size_t hc_dim   = (size_t)hp->hc_count * hp->hidden_size;
    const size_t conv_dim = (size_t)hp->ssm_n_k_heads * hp->ssm_state_size * 2 +
                            (size_t)hp->ssm_n_v_heads * hp->ssm_state_size;
    const size_t ssm_elems  = (size_t)hp->ssm_n_v_heads * hp->ssm_state_size * hp->ssm_state_size;
    const size_t conv_elems = (size_t)(hp->ssm_conv_kernel - 1) * conv_dim;

    q4_prefix_cache_t *pc = &m->prefix_cache;
    /* Lazily allocate ~63 MiB DeltaNet+PLE snapshot buffers only when prefix caching is used */
    if (!pc->tokens) {
        pc->tokens = (int32_t *)aligned_calloc((size_t)m->max_ctx, sizeof(int32_t));
        if (!pc->tokens) return -1;
    }
    if (!pc->state.ple_conv_hist) {
        pc->state.ple_conv_hist = (float *)aligned_calloc((size_t)m->ple_conv_hist_len * hc_dim, sizeof(float));
        if (!pc->state.ple_conv_hist) return -1;
    }
    for (uint32_t il = 0; il < hp->n_layers; il++) {
        if (m->layers[il].is_recurrent) {
            if (!pc->state.ssm_state[il]) {
                pc->state.ssm_state[il] = (float *)aligned_calloc(ssm_elems, sizeof(float));
                if (!pc->state.ssm_state[il]) return -1;
            }
            if (!pc->state.ssm_conv_hist[il]) {
                pc->state.ssm_conv_hist[il] = (float *)aligned_calloc(conv_elems, sizeof(float));
                if (!pc->state.ssm_conv_hist[il]) return -1;
            }
        }
    }
    if (m->mtp && !pc->mtp_prev_h) {
        pc->mtp_prev_h = (float *)aligned_calloc(hc_dim, sizeof(float));
        if (!pc->mtp_prev_h) return -1;
    }

    /* Parallel multi-threaded copy across P-Cores (~2 ms for 63 MiB!) */
    q4_rollback_ctx_t sctx = {
        .m          = m,
        .ckpt       = &pc->state,
        .ssm_bytes  = ssm_elems * sizeof(float),
        .conv_bytes = conv_elems * sizeof(float),
    };
    q4_pool_run(m->pool, save_ssm_worker, &sctx);

    memcpy(pc->state.ple_conv_hist, m->ple_conv_hist, (size_t)m->ple_conv_hist_len * hc_dim * sizeof(float));
    pc->state.ple_conv_head = m->ple_conv_head;

    memcpy(pc->tokens, m->cached_toks, (size_t)m->pos * sizeof(int32_t));
    pc->pos       = m->pos;
    pc->prev_tok1 = m->prev_tok1;
    pc->prev_tok2 = m->prev_tok2;

    if (m->mtp) {
        pc->mtp_pos        = m->mtp->pos;
        pc->mtp_has_prev_h = m->mtp->has_prev_h;
        if (m->mtp->has_prev_h && pc->mtp_prev_h) {
            memcpy(pc->mtp_prev_h, m->mtp->prev_h, hc_dim * sizeof(float));
        }
    } else {
        pc->mtp_pos        = 0;
        pc->mtp_has_prev_h = 0;
    }

    pc->valid = 1;
    return 0;
}

static int prefix_restore_internal(q4_model_t *m) {
    q4_prefix_cache_t *pc = &m->prefix_cache;
    if (!m || !pc->valid || pc->pos <= 0 || pc->pos > m->max_ctx) return -1;
    const q4_hparams_t *hp = &m->hp;
    const size_t hc_dim   = (size_t)hp->hc_count * hp->hidden_size;
    const size_t conv_dim = (size_t)hp->ssm_n_k_heads * hp->ssm_state_size * 2 +
                            (size_t)hp->ssm_n_v_heads * hp->ssm_state_size;

    q4_rollback_ctx_t rctx = {
        .m          = m,
        .ckpt       = &pc->state,
        .ssm_bytes  = (size_t)hp->ssm_n_v_heads * hp->ssm_state_size * hp->ssm_state_size * sizeof(float),
        .conv_bytes = (size_t)(hp->ssm_conv_kernel - 1) * conv_dim * sizeof(float),
    };
    q4_pool_run(m->pool, rollback_ssm_worker, &rctx);

    memcpy(m->ple_conv_hist, pc->state.ple_conv_hist, (size_t)m->ple_conv_hist_len * hc_dim * sizeof(float));
    m->ple_conv_head = pc->state.ple_conv_head;

    memcpy(m->cached_toks, pc->tokens, (size_t)pc->pos * sizeof(int32_t));
    m->pos       = pc->pos;
    m->prev_tok1 = pc->prev_tok1;
    m->prev_tok2 = pc->prev_tok2;

    if (m->mtp) {
        m->mtp->pos        = pc->mtp_pos;
        m->mtp->has_prev_h = pc->mtp_has_prev_h;
        if (pc->mtp_has_prev_h && pc->mtp_prev_h) {
            memcpy(m->mtp->prev_h, pc->mtp_prev_h, hc_dim * sizeof(float));
        }
    }
    return 0;
}

float *q4_prefill_cached(
    q4_model_t *m,
    const int32_t *tokens,
    int n_tokens,
    int save_prefix_len,
    int *out_cached_tokens) {
    if (out_cached_tokens) *out_cached_tokens = 0;
    if (!m || !tokens || n_tokens <= 0 || n_tokens > m->max_ctx) return NULL;

    /* 1. Check exact continuation on LIVE KV/DeltaNet state (0 ms rewind!) */
    int live_match = 0;
    if (m->pos > 0 && m->pos < n_tokens && m->cached_toks) {
        int ok = 1;
        for (int i = 0; i < m->pos; i++) {
            if (m->cached_toks[i] != tokens[i]) { ok = 0; break; }
        }
        if (ok) {
            /* Verify MTP lockstep if MTP is active */
            if (!m->mtp || (m->mtp->pos == m->pos - 1 && m->mtp->has_prev_h)) {
                live_match = m->pos;
            }
        }
    }

    int start_pos = 0;
    if (live_match > 0) {
        start_pos = live_match;
    } else {
        /* 2. Check saved DeltaNet+PLE prefix snapshot (~2 ms parallel restore, append-only KV intact!) */
        q4_prefix_cache_t *pc = &m->prefix_cache;
        int snap_ok = 0;
        if (pc->valid && pc->pos > 0 && pc->pos < n_tokens && pc->tokens) {
            snap_ok = 1;
            for (int i = 0; i < pc->pos; i++) {
                if (pc->tokens[i] != tokens[i]) { snap_ok = 0; break; }
            }
            if (snap_ok && m->mtp && !(pc->mtp_pos == pc->pos - 1 && pc->mtp_has_prev_h)) {
                snap_ok = 0;
            }
        }
        if (snap_ok && prefix_restore_internal(m) == 0) {
            start_pos = pc->pos;
        } else {
            /* 3. Cache miss: full reset and prefill from token 0 */
            q4_model_reset(m);
            start_pos = 0;
        }
    }

    if (out_cached_tokens) *out_cached_tokens = start_pos;

    /* If caller specified a shared prefix boundary (e.g. system prompt / repo context) beyond start_pos,
     * prefill up to save_prefix_len without wasting lm_head logits, save snapshot, then prefill the rest! */
    if (save_prefix_len > start_pos && save_prefix_len < n_tokens) {
        q4_prefill_ex(m, tokens + start_pos, save_prefix_len - start_pos, 0);
        q4_prefix_save(m);
        start_pos = save_prefix_len;
    }

    return q4_prefill_ex(m, tokens + start_pos, n_tokens - start_pos, 1);
}
