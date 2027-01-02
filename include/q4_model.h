#ifndef Q4_MODEL_H
#define Q4_MODEL_H

#include "q4_format.h"
#include "q4_quant.h"
#include "q4_thread.h"
#include "q4_engram.h"
#include "q4_tokenizer.h"

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *data;
    q4_dtype_t  dtype;
    uint64_t    dims[4];
    uint64_t    expert_stride;
    uint64_t    slice_bytes;
    uint64_t    file_offset;
} q4_tensor_t;

/* Per-layer dynamic hot-expert RAM cache (CLOCK-LFU across all 40 layers, 128B aligned) */
typedef struct {
    int       capacity;           /* slots allocated in anonymous RAM (0 = disabled) */
    int       used;               /* populated slots [0..capacity] */
    int       clock_hand;         /* CLOCK-LFU replacement hand */
    uint32_t  access_tick;        /* periodic hit-counter aging counter */
    size_t    slot_bytes;         /* total 128B-aligned bytes per expert (gate + up + down) */
    size_t    off_up;             /* byte offset of up_exps within a slot */
    size_t    off_down;           /* byte offset of down_exps within a slot */
    uint8_t  *pool;               /* slice of pinned_exp_buf (capacity * slot_bytes) */
    const uint8_t *mmap_base;     /* backing mmap base (trunk or mtp) for MADV_DONTNEED */
    int16_t   exp_to_slot[256];   /* expert id -> slot [0..capacity-1], or -1 */
    int16_t   slot_to_exp[256];   /* slot -> expert id [0..255], or -1 */
    uint16_t  hits[256];          /* routing frequency counter per expert (aged periodically) */
    uint8_t   slot_ref[256];      /* CLOCK-LFU reference count [0..3] */
    uint8_t   slot_pinned[256];   /* 1 while actively read by current token/batch (never evict) */
} q4_exp_cache_t;

typedef struct {
    int is_recurrent;
    int is_ple;
    int exps_pinned;              /* 1 = all experts statically pinned in RAM (full budget) */
    q4_exp_cache_t exp_cache;     /* dynamic per-layer hot-expert cache when partially budgeted */

    /* Hyper-connections (4 streams) */
    q4_tensor_t hc_attn_norm;
    q4_tensor_t hc_attn_down_inject;
    q4_tensor_t hc_attn_up;
    q4_tensor_t hc_ffn_norm;
    q4_tensor_t hc_ffn_down_inject;
    q4_tensor_t hc_ffn_up;

    /* Gated DeltaNet (linear attention) */
    q4_tensor_t attn_qkv_gate;
    q4_tensor_t ssm_conv1d;
    q4_tensor_t ssm_beta_alpha;
    q4_tensor_t ssm_a;
    q4_tensor_t ssm_dt_bias;
    q4_tensor_t ssm_norm;
    q4_tensor_t ssm_out;

    /* QSA (sparse full attention) */
    q4_tensor_t attn_q;
    q4_tensor_t attn_k;
    q4_tensor_t attn_v;
    q4_tensor_t attn_output;
    q4_tensor_t attn_q_norm;
    q4_tensor_t attn_k_norm;
    q4_tensor_t indexer_q_proj;
    q4_tensor_t indexer_k_proj;
    q4_tensor_t indexer_q_norm;
    q4_tensor_t indexer_k_norm;

    /* PLE / Engram (only on ple_layer) */
    q4_tensor_t ple_key;
    q4_tensor_t ple_value;
    q4_tensor_t ple_norm_key;
    q4_tensor_t ple_norm_query;
    q4_tensor_t ple_norm_conv;
    float      *ple_conv1d_f32; /* converted from F16 at load time (~64 KB) */

    /* Sparse MoE + Shared Expert */
    q4_tensor_t ffn_gate_inp;
    q4_tensor_t ffn_gate_exps;
    q4_tensor_t ffn_up_exps;
    q4_tensor_t ffn_down_exps;
    q4_tensor_t ffn_gate_inp_shexp;
    q4_tensor_t ffn_gate_shexp;
    q4_tensor_t ffn_up_shexp;
    q4_tensor_t ffn_down_shexp;
} q4_layer_t;

#define Q4_MTP_MAX_DRAFTS 3
#define Q4_MTP_MAX_BATCH  (Q4_MTP_MAX_DRAFTS + 1)

/* Forward-declared batch workspace for persistent speculative verification */
typedef struct q4_batch_ws q4_batch_ws_t;

/* Per-step DeltaNet + PLE rollback checkpoint (saved in parallel during verify batch) */
typedef struct {
    float *ssm_state[Q4_MAX_LAYERS];     /* [n_v_heads * d * d] for recurrent layers */
    float *ssm_conv_hist[Q4_MAX_LAYERS]; /* [(kernel-1) * conv_dim] for recurrent layers */
    int    ssm_conv_head[Q4_MAX_LAYERS];
    float *ple_conv_hist;                /* [ple_conv_hist_len * hc_dim] */
    int    ple_conv_head;
} q4_state_ckpt_t;

/* Saved reusable prefix checkpoint (DeltaNet + PLE + MTP prev_h, ~63 MiB, lazily allocated) */
typedef struct {
    int             valid;
    int             pos;          /* exact number of tokens in saved snapshot */
    int32_t         prev_tok1;
    int32_t         prev_tok2;
    int32_t        *tokens;       /* [max_ctx] exact token IDs in snapshot */
    q4_state_ckpt_t state;        /* DeltaNet + PLE recurrent state snapshot */
    int             mtp_pos;
    int             mtp_has_prev_h;
    float          *mtp_prev_h;   /* [hc * H] */
} q4_prefix_cache_t;

/* Native blk.40 Multi-Token Prediction (MTP) drafter & speculative verifier state */
typedef struct {
    int       fd;
    void     *mmap_base;
    size_t    mmap_size;
    uint8_t  *pinned_buf;        /* ~32.2 MiB always-active blk.40 non-experts */
    size_t    pinned_bytes;
    uint8_t  *pinned_exp_buf;    /* optional hot-expert cache for blk.40 */
    size_t    pinned_exp_bytes;
    int       exp_cache_slots;

    /* blk.40 QSA + HC + MoE layer + 6 MTP-specific nextn.* tensors */
    q4_layer_t  layer;
    q4_tensor_t nextn_enorm;        /* [H] F32 */
    q4_tensor_t nextn_hnorm;        /* [hc * H] F32 */
    q4_tensor_t nextn_eh_proj;      /* [2*H, H] Q4_K */
    q4_tensor_t nextn_hc_head_norm; /* [hc * H] F32 */
    q4_tensor_t nextn_hc_head_down; /* [hc * H, lr] Q4_K */
    q4_tensor_t nextn_hc_head_up;   /* [lr, hc * H] Q4_K */

    /* blk.40 own FP16 KV cache + Indexer cache */
    uint16_t *k_cache;
    uint16_t *v_cache;
    float    *idx_raw_k;
    float    *idx_pooled_k;
    int       pos;               /* committed/current MTP KV position */

    /* Last committed trunk Layer-39 res_hc (for multi-chunk prefill & multi-turn sync) */
    float    *prev_h;            /* [hc * H] */
    int       has_prev_h;

    /* Reusable scratch for MTP draft & speculative verify (B <= Q4_MTP_MAX_BATCH) */
    float    *eh_in;             /* [hc * 2 * H] */
    float    *draft_h;           /* [hc * H] output res_hc of latest blk.40 step */
    float    *draft_logits;      /* [vocab_size] */
    float    *verify_logits;     /* [Q4_MTP_MAX_BATCH * vocab_size] */
    float    *verify_res_hc;     /* [Q4_MTP_MAX_BATCH * hc * H] */
    float    *verify_ple_emb;    /* [Q4_MTP_MAX_BATCH * H] */
    q4_batch_ws_t *verify_ws;    /* persistent tiny B=4 workspace (~4 MiB) */

    /* Rollback checkpoints after verify token b = 0 .. max_drafts-1 */
    int             max_drafts;
    q4_state_ckpt_t ckpt[Q4_MTP_MAX_DRAFTS];

    /* Wiring config (empirically verified against weights/model.mtp):
     *   eh_order:    0 = [enorm(e); hnorm(h)[c]], 1 = [hnorm(h)[c]; enorm(e)]
     *   rope_offset: RoPE position offset relative to mtp_pos (0 or 1) */
    int       eh_order;
    int       rope_offset;

    /* Frequency-pruned + context-augmented draft lm_head (100% lossless!) */
    int       draft_vocab_limit;    /* e.g. 65536 (0 or >= vocab_size = full scan) */
    int       draft_vocab_active;   /* active scan limit for current prompt (auto-full for CJK/etc.) */
    int32_t   extra_vocab_ids[256]; /* special tokens + prompt/context rare tokens >= limit */
    int       n_extra_vocab;

    /* Confidence-gated adaptive drafting (0 = fixed max_drafts, 1 = adaptive 1D<->3D) */
    int       adaptive;

    /* Telemetry */
    uint64_t  proposed;
    uint64_t  accepted;
} q4_mtp_t;

typedef struct {
    /* mmap backing for model.q4bin + optional pinned anonymous RAM for hot non-experts */
    int          fd;
    int          nocache_fd;      /* persistent F_NOCACHE fd for thread-safe parallel pread() into exp_cache */
    void        *mmap_base;
    size_t       mmap_size;
    size_t       page_size;
    uint8_t     *pinned_buf;
    size_t       pinned_bytes;
    uint8_t     *pinned_exp_buf;
    size_t       pinned_exp_bytes;
    int          pinned_exp_layers; /* full static layers (if all 256 fit) or dynamic slots/layer */
    int          exp_cache_slots;   /* dynamic slots per layer across all layers (0 = static/off) */
    int          exp_cache_min_hits;/* frequency threshold before pinning an expert into RAM slot */
    uint64_t     exp_cache_hits;    /* telemetry: total routed expert lookups served from RAM cache */
    uint64_t     exp_cache_total;   /* telemetry: total routed expert lookups */
    int          pin_non_experts;
    int          expert_prefetch;
    int          expert_madv_random;

    q4_hparams_t    hp;
    q4_tokenizer_t *tok;
    q4_engram_t    *engram;
    q4_pool_t      *pool;
    int             decode_threads;
    int             prefill_threads;

    /* Global tensors */
    q4_tensor_t token_embd;
    q4_tensor_t output_hc_norm;
    q4_tensor_t output_hc_down;
    q4_tensor_t output_hc_up;
    q4_tensor_t output_weight;
    q4_layer_t  layers[Q4_MAX_LAYERS];

    /* Runtime state */
    int max_ctx;
    int pos;
    int32_t prev_tok1;
    int32_t prev_tok2;
    int32_t *cached_toks;           /* [max_ctx] exact token IDs currently in live KV/DeltaNet state */
    q4_prefix_cache_t prefix_cache; /* lazy 63 MiB snapshot for instant system/repo prefix reuse */

    /* Per-layer DeltaNet states (only allocated for recurrent layers) */
    float *ssm_state[Q4_MAX_LAYERS];    /* [n_v_heads * d * d] FP32 */
    float *ssm_conv_hist[Q4_MAX_LAYERS];/* [(kernel-1) * conv_dim] FP32 */
    int    ssm_conv_head[Q4_MAX_LAYERS];

    /* PLE dilated conv history: [(ple_conv_kernel-1)*ple_ngram_size * hc_dim] */
    float *ple_conv_hist;
    int    ple_conv_head;
    int    ple_conv_hist_len;

    /* Per-layer QSA FP16 KV caches + Indexer caches (only allocated for QSA layers) */
    uint16_t *k_cache[Q4_MAX_LAYERS];       /* [max_ctx * n_kv_heads * head_dim] FP16 */
    uint16_t *v_cache[Q4_MAX_LAYERS];       /* [max_ctx * n_kv_heads * head_dim] FP16 */
    float    *idx_raw_k[Q4_MAX_LAYERS];     /* [max_ctx * idx_dim] FP32 */
    float    *idx_pooled_k[Q4_MAX_LAYERS];  /* [(max_ctx/compress) * idx_dim] FP32 */

    /* Precomputed partial RoPE cos/sin tables [max_ctx * (rope_dim/2)] */
    float *rope_cos;
    float *rope_sin;

    /* Reusable scratch buffers */
    float           *res_hc;        /* [hc * H] */
    float           *xn;            /* [hc * H] */
    float           *hc_lo_inj;     /* [hc_lr + hc] */
    float           *hc_gate;       /* [hc * H] */
    float           *cur;           /* [H] */
    float           *block_out;     /* [H] */
    float           *qkvz;          /* [max(conv_dim + val_dim, n_heads*head_dim*2)] */
    float           *conv_out;      /* [conv_dim] */
    float           *ba_buf;        /* [2 * n_v_heads] */
    float           *ssm_out_buf;   /* [val_dim] */
    float           *q_buf;         /* [n_heads * head_dim] */
    float           *gate_buf;      /* [n_heads * head_dim] */
    float           *k_buf;         /* [n_kv_heads * head_dim] */
    float           *v_buf;         /* [n_kv_heads * head_dim] */
    float           *attn_out_buf;  /* [n_heads * head_dim] */
    float           *idx_q_buf;     /* [idx_n_heads * idx_dim] */
    float           *idx_scores;    /* [max_ctx / compress + 8] */
    int32_t         *sel_cells;     /* [indexer_top_k + 16] */
    float           *ple_emb;       /* [H] */
    float           *ple_key_buf;   /* [hc * H] */
    float           *ple_val_buf;   /* [H] */
    float           *ple_q_buf;     /* [hc * H] */
    float           *ple_gated;     /* [hc * H] */
    float           *ple_conv_in;   /* [hc * H] */
    float           *ple_conv_out;  /* [hc * H] */
    float           *router_logits; /* [n_experts] */
    float           *sh_gate_buf;   /* [shared_ff] */
    float           *sh_up_buf;     /* [shared_ff] */
    float           *sh_out_buf;    /* [H] */
    float           *logits;        /* [vocab_size] */
    q4_block_q8_k_t *scratch_q8_k;  /* [max_dim / 256] */
    q4_block_q8_0_t *scratch_q8_0;  /* [max_dim / 32] */

    /* Per-thread MoE buffers (up to 16 threads) */
    float           *moe_thr_acc[16];  /* [H] */
    float           *moe_thr_gate[16]; /* [max(moe_ff, shared_ff)] */
    float           *moe_thr_up[16];   /* [max(moe_ff, shared_ff)] */
    q4_block_q8_k_t *moe_thr_q8k[16];  /* [max_ff / 256] */
    q4_block_q8_0_t *moe_thr_q80[16];  /* [max_ff / 32] */

    /* Optional native blk.40 Multi-Token Prediction (MTP) speculative decoder */
    q4_mtp_t        *mtp;
} q4_model_t;

typedef struct {
    float    temperature;    /* 0.0 = greedy */
    int      top_k;          /* e.g. 20 */
    float    top_p;          /* e.g. 0.95 */
    float    repeat_penalty; /* e.g. 1.05 */
    uint64_t rng_state;
} q4_sampler_t;

typedef struct {
    int    pin_non_experts;    /* 1 = copy ~1.66 GiB hot non-expert weights into anonymous RAM (default: 0) */
    double pin_experts_gb;     /* GiB of 3D routed-expert layers (0..K-1) to pin in anonymous RAM (default: 0.0) */
    int    expert_prefetch;    /* 1 = madvise(MADV_WILLNEED) on chosen top-k experts after router (default: 1) */
    int    expert_madv_random; /* 1 = madvise(MADV_RANDOM) on 3D routed-expert tensors only (default: 1) */
    int    prefill_threads;    /* Threads for batched prefill (0 = same as n_threads; > n_threads wakes E-Core helpers) */
} q4_load_opts_t;

static inline q4_load_opts_t q4_load_opts_default(void) {
    q4_load_opts_t o = {
        .pin_non_experts    = 0,
        .pin_experts_gb     = 0.0,
        .expert_prefetch    = 1,
        .expert_madv_random = 1,
        .prefill_threads    = 0,
    };
    return o;
}

/* Load model.q4bin + model.engram and initialize runtime state for up to max_ctx tokens */
q4_model_t *q4_model_load_ex(const char *q4bin_path, const char *engram_path, int max_ctx, int n_threads, const q4_load_opts_t *opts);
q4_model_t *q4_model_load(const char *q4bin_path, const char *engram_path, int max_ctx, int n_threads);
void        q4_model_free(q4_model_t *m);

/* Reset conversation KV cache & DeltaNet / PLE recurrent states */
void        q4_model_reset(q4_model_t *m);

/* Run forward pass for a single token at current position m->pos (advances m->pos).
 * If compute_logits == 0 (e.g. non-final prefill tokens), skips final lm_head matmul!
 * Returns pointer to m->logits (if compute_logits != 0) or NULL. */
float      *q4_forward_token(q4_model_t *m, int32_t token_id, int compute_logits);

/* Prefill a sequence of n_tokens (uses batch-parallel Engram SSD fetch, only computes logits for last token) */
float      *q4_prefill(q4_model_t *m, const int32_t *tokens, int n_tokens);
float      *q4_prefill_ex(q4_model_t *m, const int32_t *tokens, int n_tokens, int compute_last_logits);

/* Prefix Caching API (DeltaNet + PLE ~63 MiB snapshot + append-only KV prefix matching):
 * Reuses live KV/DeltaNet state on multi-turn continuations (0 ms rewind) and restores
 * saved system/repo prefix checkpoints (~2 ms parallel memcpy) across new chats! */
int         q4_prefix_save(q4_model_t *m);
void        q4_prefix_clear(q4_model_t *m);
float      *q4_prefill_cached(q4_model_t *m, const int32_t *tokens, int n_tokens, int save_prefix_len, int *out_cached_tokens);

/* Load optional native blk.40 MTP drafter (model.mtp) onto an already-loaded model.
 * max_drafts: 1..Q4_MTP_MAX_DRAFTS (allocates max_drafts rollback checkpoints).
 * Returns 0 on success, -1 on error. */
int         q4_mtp_load(q4_model_t *m, const char *mtp_path, int max_drafts);
void        q4_mtp_free(q4_model_t *m);
void        q4_mtp_track_token(q4_model_t *m, int32_t tok);

/* Run blk.40 MTP over B consecutive (h_in[b], tok_in[b]) pairs starting at m->mtp->pos.
 * Advances m->mtp->pos by B, stores last blk.40 res_hc into m->mtp->draft_h, and if
 * compute_last_logits != 0 computes m->mtp->draft_logits via nextn.hc_head + output.weight. */
float      *q4_mtp_forward_batch(q4_model_t *m, const float *h_in_batch, const int32_t *tok_in_batch, int B, int compute_last_logits);

/* Single-step convenience wrapper for MTP drafting */
float      *q4_mtp_step(q4_model_t *m, const float *h_in, int32_t tok_in, int compute_logits);

/* Speculative trunk verification of B tokens (1 <= B <= Q4_MTP_MAX_BATCH):
 * Runs trunk batched over tokens[0..B-1], saves DeltaNet+PLE rollback checkpoints after
 * b = 0..B-2, copies Layer-39 res_hc[0..B-1] into m->mtp->verify_res_hc, and computes
 * ALL B output logit vectors in m->mtp->verify_logits (reading output.weight ONCE!).
 * Returns pointer to m->mtp->verify_logits (row stride = vocab_size). */
float      *q4_verify_batch(q4_model_t *m, const int32_t *tokens, int B);

/* Roll back trunk state to checkpoint ckpt_idx (0..B-2) saved during the most recent
 * q4_verify_batch() call, restoring m->pos, m->prev_tok1, m->prev_tok2, DeltaNet & PLE state. */
void        q4_rollback_state(q4_model_t *m, int ckpt_idx, int new_pos, int32_t prev1, int32_t prev2);

/* Sample next token ID from logits[vocab_size] */
int32_t     q4_sample(const float *logits, int vocab_size, const int32_t *history, int hist_len, q4_sampler_t *s);

/* Speculative sampling helpers (exact Leviathan et al. lossless rejection sampling):
 * - q4_sample_dist: computes filtered top-K probability distribution into out_ids/out_probs
 *   (length <= max_k), returns actual k_eff, and optionally samples a token into *out_tok.
 * - q4_sample_residual: samples from normalized max(0, p(x) - q(x)) on draft rejection. */
int         q4_sample_dist(const float *logits, int vocab_size, const int32_t *history, int hist_len,
                           q4_sampler_t *s, int32_t *out_ids, float *out_probs, int max_k, int32_t *out_tok);
int32_t     q4_sample_residual(const int32_t *p_ids, const float *p_probs, int p_k,
                               const int32_t *q_ids, const float *q_probs, int q_k, q4_sampler_t *s);
float       q4_sampler_rand_u01(q4_sampler_t *s);

#ifdef __cplusplus
}
#endif

#endif /* Q4_MODEL_H */
