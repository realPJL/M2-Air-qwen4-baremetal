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
} q4_tensor_t;

typedef struct {
    int is_recurrent;
    int is_ple;
    int exps_pinned;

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

typedef struct {
    /* mmap backing for model.q4bin + optional pinned anonymous RAM for hot non-experts */
    int          fd;
    void        *mmap_base;
    size_t       mmap_size;
    size_t       page_size;
    uint8_t     *pinned_buf;
    size_t       pinned_bytes;
    uint8_t     *pinned_exp_buf;
    size_t       pinned_exp_bytes;
    int          pinned_exp_layers;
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

/* Sample next token ID from logits[vocab_size] */
int32_t     q4_sample(const float *logits, int vocab_size, const int32_t *history, int hist_len, q4_sampler_t *s);

#ifdef __cplusplus
}
#endif

#endif /* Q4_MODEL_H */
