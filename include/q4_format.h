#ifndef Q4_FORMAT_H
#define Q4_FORMAT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4BIN_MAGIC        0x4E423451U /* "Q4BN" little-endian */
#define Q4BIN_VERSION      2U          /* v2: contiguous 16KB-page-aligned [gate|up|down] experts */
#define Q4BIN_HEADER_SIZE  4096U
#define Q4BIN_ALIGN        128U        /* Apple Silicon cache line size */
#define Q4BIN_PAGE_ALIGN   16384U      /* Apple Silicon 16 KB VM page size (page-isolated experts) */

#define Q4ENG_MAGIC        0x47453451U /* "Q4EG" little-endian */
#define Q4ENG_VERSION      1U
#define Q4ENG_HEADER_SIZE  4096U

#define Q4MTP_MAGIC        0x544D3451U /* "Q4MT" little-endian (same q4bin_header_t layout, tok_size=0) */
#define Q4MTP_VERSION      2U          /* v2: contiguous 16KB-page-aligned [gate|up|down] experts */

#define Q4_MAX_LAYERS      64
#define Q4_MAX_PLE_NGRAM   8
#define Q4_MAX_PLE_HEADS   32
#define Q4_TENSOR_NAME_LEN 56

/* Quantization data types (matching raw GGML block payloads for 0% re-quant loss) */
typedef enum q4_dtype {
    Q4_DTYPE_F32     = 0,
    Q4_DTYPE_F16     = 1,
    Q4_DTYPE_BF16    = 2,
    Q4_DTYPE_Q8_0    = 3,
    Q4_DTYPE_Q4_K    = 4,
    Q4_DTYPE_Q5_K    = 5,
    Q4_DTYPE_Q6_K    = 6,
    Q4_DTYPE_IQ4_NL  = 7,
    Q4_DTYPE_IQ2_XXS = 8,
    Q4_DTYPE_IQ2_XS  = 9,
    Q4_DTYPE_IQ2_S   = 10,
    Q4_DTYPE_IQ3_XXS = 11,
    Q4_DTYPE_IQ3_S   = 12,
    Q4_DTYPE_COUNT   = 13
} q4_dtype_t;

/* Model hyperparameters stored in model.q4bin header */
typedef struct q4_hparams {
    uint32_t vocab_size;         /* 248320 */
    uint32_t hidden_size;        /* 2048 */
    uint32_t n_layers;           /* 40 */
    uint32_t hc_count;           /* 4 (hyper-connection residual streams) */
    uint32_t hc_low_rank;        /* 256 */

    /* QSA (full sparse attention) */
    uint32_t n_heads;            /* 16 */
    uint32_t n_kv_heads;         /* 2 */
    uint32_t head_dim;           /* 256 */
    uint32_t rope_dim;           /* 64 */
    uint32_t full_attn_interval; /* 4 (layers 3, 7, 11, ..., 39) */
    uint32_t indexer_n_heads;    /* 4 */
    uint32_t indexer_head_dim;   /* 128 */
    uint32_t indexer_top_k;      /* 2048 */
    uint32_t indexer_compress;   /* 4 */

    /* Gated DeltaNet (linear attention) */
    uint32_t ssm_conv_kernel;    /* 4 */
    uint32_t ssm_inner_size;     /* 4096 */
    uint32_t ssm_state_size;     /* 128 (head_k_dim = head_v_dim) */
    uint32_t ssm_n_k_heads;      /* 16 (ssm_group_count) */
    uint32_t ssm_n_v_heads;      /* 32 (ssm_time_step_rank) */

    /* MoE */
    uint32_t n_experts;          /* 256 */
    uint32_t n_experts_used;     /* 8 */
    uint32_t moe_ff_size;        /* 512 */
    uint32_t shared_ff_size;     /* 512 */

    /* PLE / Engram */
    uint32_t ple_layer;          /* 1 (0-indexed: blk.1) */
    uint32_t ple_ngram_size;     /* 3 */
    uint32_t ple_heads_per_ngram;/* 8 */
    uint32_t ple_n_heads;        /* 16 */
    uint32_t ple_head_dim;       /* 128 */
    uint32_t ple_conv_kernel;    /* 4 */
    uint32_t ple_eos_token_id;   /* 248044 */
    uint32_t ple_image_token_id; /* 248056 */

    /* Special tokens */
    uint32_t bos_token_id;       /* 248044 */
    uint32_t eos_token_id;       /* 248046 (<|im_end|>) */
    uint32_t eot_token_id;       /* 248044 (<|endoftext|>) */
    uint32_t max_context;        /* 1048576 */

    float    rms_norm_eps;       /* 1e-6 */
    float    rope_theta;         /* 10000000.0 */

    /* Layer flags: 1 = linear attention (DeltaNet), 0 = QSA full attention */
    uint8_t  is_recurrent[Q4_MAX_LAYERS];

    /* Exact PLE hash parameters */
    uint64_t ple_multipliers[Q4_MAX_PLE_NGRAM];
    uint32_t ple_head_vocab[Q4_MAX_PLE_HEADS];
    uint32_t ple_head_offsets[Q4_MAX_PLE_HEADS];
} q4_hparams_t;

/* Fixed-size 4096-byte header at offset 0 of model.q4bin */
typedef struct q4bin_header {
    uint32_t     magic;
    uint32_t     version;
    uint32_t     n_tensors;
    uint32_t     reserved0;
    uint64_t     tok_offset;      /* 128-byte aligned offset to tokenizer blob */
    uint64_t     tok_size;
    uint64_t     dir_offset;      /* 128-byte aligned offset to tensor directory */
    uint64_t     dir_size;
    uint64_t     data_offset;     /* 128-byte aligned offset to tensor payloads */
    uint64_t     file_size;       /* Total expected bytes of model.q4bin */
    q4_hparams_t hp;
} q4bin_header_t;

/* 128-byte tensor directory entry */
typedef struct q4_tensor_entry {
    char     name[Q4_TENSOR_NAME_LEN];
    uint32_t dtype;
    uint32_t ndims;
    uint64_t dims[4];        /* GGML order: dims[0]=in_dim(K), dims[1]=out_dim(N), dims[2]=experts */
    uint64_t offset;         /* Absolute byte offset in model.q4bin (128B / 16KB aligned) */
    uint64_t nbytes;         /* Total payload bytes (v2 experts: gate holds full span, up/down=0) */
    uint64_t expert_stride;  /* Stride between expert e and e+1 (v2: 16KB-aligned [gate|up|down]) */
    uint64_t slice_bytes;    /* v2: 128B-aligned byte size of THIS sub-tensor per expert */
} q4_tensor_entry_t;

/* Tokenizer section binary header (at tok_offset in model.q4bin) */
typedef struct q4_tok_header {
    uint32_t magic;          /* 0x4B4F5451 "QTOK" */
    uint32_t n_vocab;
    uint32_t n_merges;
    uint32_t vocab_bytes;    /* Total bytes in string arena */
} q4_tok_header_t;

typedef struct q4_tok_merge {
    uint32_t left_id;
    uint32_t right_id;
    uint32_t merged_id;
} q4_tok_merge_t;

/* Header at offset 0 of model.engram (padded to 4096 bytes) */
typedef struct q4eng_header {
    uint32_t magic;
    uint32_t version;
    uint32_t dtype;          /* Q4_DTYPE_IQ4_NL */
    uint32_t row_dim;        /* 128 */
    uint32_t row_bytes;      /* 72 */
    uint32_t reserved0;
    uint64_t n_rows;         /* 160003584 */
    uint64_t data_offset;    /* 4096 */
    uint64_t file_size;
} q4eng_header_t;

_Static_assert(sizeof(q4_tensor_entry_t) == 128, "q4_tensor_entry_t must be 128 bytes");
_Static_assert(sizeof(q4bin_header_t) <= Q4BIN_HEADER_SIZE, "q4bin_header_t exceeds 4096 bytes");
_Static_assert(sizeof(q4eng_header_t) <= Q4ENG_HEADER_SIZE, "q4eng_header_t exceeds 4096 bytes");

static inline size_t q4_dtype_block_elems(q4_dtype_t t) {
    switch (t) {
        case Q4_DTYPE_F32:
        case Q4_DTYPE_F16:
        case Q4_DTYPE_BF16:    return 1;
        case Q4_DTYPE_Q8_0:
        case Q4_DTYPE_IQ4_NL:  return 32;
        case Q4_DTYPE_Q4_K:
        case Q4_DTYPE_Q5_K:
        case Q4_DTYPE_Q6_K:
        case Q4_DTYPE_IQ2_XXS:
        case Q4_DTYPE_IQ2_XS:
        case Q4_DTYPE_IQ2_S:
        case Q4_DTYPE_IQ3_XXS:
        case Q4_DTYPE_IQ3_S:   return 256;
        default:               return 0;
    }
}

static inline size_t q4_dtype_block_bytes(q4_dtype_t t) {
    switch (t) {
        case Q4_DTYPE_F32:     return 4;
        case Q4_DTYPE_F16:     return 2;
        case Q4_DTYPE_BF16:    return 2;
        case Q4_DTYPE_Q8_0:    return 34;
        case Q4_DTYPE_Q4_K:    return 144;
        case Q4_DTYPE_Q5_K:    return 176;
        case Q4_DTYPE_Q6_K:    return 210;
        case Q4_DTYPE_IQ4_NL:  return 18;
        case Q4_DTYPE_IQ2_XXS: return 66;
        case Q4_DTYPE_IQ2_XS:  return 74;
        case Q4_DTYPE_IQ2_S:   return 82;
        case Q4_DTYPE_IQ3_XXS: return 98;
        case Q4_DTYPE_IQ3_S:   return 110;
        default:               return 0;
    }
}

static inline size_t q4_row_bytes(q4_dtype_t t, uint64_t ne0) {
    size_t be = q4_dtype_block_elems(t);
    size_t bb = q4_dtype_block_bytes(t);
    return (size_t)((ne0 / be) * bb);
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_FORMAT_H */
