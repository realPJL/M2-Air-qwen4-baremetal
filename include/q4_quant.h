#ifndef Q4_QUANT_H
#define Q4_QUANT_H

#include "q4_format.h"
#include <stdint.h>
#include <stddef.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define QK8_0    32
#define QK4_NL   32
#define QK_K     256
#define K_SCALE_SIZE 12

/* Packed block structs matching GGUF / .q4bin binary layout */
typedef struct __attribute__((packed)) {
    uint16_t d;           /* FP16 scale */
    int8_t   qs[QK8_0];
} q4_block_q8_0_t;

typedef struct {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
} q4_block_q8_k_t;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qs[QK_K / 2];
} q4_block_q4_k_t;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qh[QK_K / 8];
    uint8_t  qs[QK_K / 2];
} q4_block_q5_k_t;

typedef struct __attribute__((packed)) {
    uint8_t  ql[QK_K / 2];
    uint8_t  qh[QK_K / 4];
    int8_t   scales[QK_K / 16];
    uint16_t d;
} q4_block_q6_k_t;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t  qs[QK4_NL / 2];
} q4_block_iq4_nl_t;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint16_t qs[QK_K / 8];
} q4_block_iq2_xxs_t;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint16_t qs[QK_K / 8];
    uint8_t  scales[QK_K / 32];
} q4_block_iq2_xs_t;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t  qs[QK_K / 4];
    uint8_t  qh[QK_K / 32];
    uint8_t  scales[QK_K / 32];
} q4_block_iq2_s_t;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t  qs[3 * QK_K / 8];
} q4_block_iq3_xxs_t;

typedef struct __attribute__((packed)) {
    uint16_t d;           /* FP16 scale */
    uint8_t  qs[QK_K / 4];    /* 3-bit grid indices, low 8 bits (64 bytes) */
    uint8_t  qh[QK_K / 32];   /* bit 8 of each group's index (8 bytes) */
    uint8_t  signs[QK_K / 8]; /* one sign bit per element (32 bytes) */
    uint8_t  scales[QK_K / 64]; /* 4-bit scales, 8 sub-blocks of 32 elems (4 bytes) */
} q4_block_iq3_s_t;

/* Codebook lookup tables (defined in q4_quant_tables.c) */
extern const uint64_t q4_iq2xxs_grid[256];
extern const uint64_t q4_iq2xs_grid[512];
extern const uint64_t q4_iq2s_grid[1024];
extern const uint32_t q4_iq3xxs_grid[256];
extern const uint32_t q4_iq3s_grid[512];
extern const uint8_t  q4_ksigns_iq2xs[128];
extern const int8_t   q4_kvalues_iq4nl[16];
extern const uint64_t q4_sign_mask8[256]; /* bit i == 1 -> byte i = 0xFF, else 0x00 */
extern const uint64_t q4_ksign_mask7[128]; /* direct 7-bit ksigns -> 8-byte mask (single LUT!) */

/* FP16 / BF16 conversion helpers */
static inline float q4_fp16_to_fp32(uint16_t h) {
    __fp16 f;
    __builtin_memcpy(&f, &h, sizeof(f));
    return (float)f;
}

static inline uint16_t q4_fp32_to_fp16(float x) {
    __fp16 f = (__fp16)x;
    uint16_t h;
    __builtin_memcpy(&h, &f, sizeof(h));
    return h;
}

static inline float q4_bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

#if defined(__aarch64__)
/* Fast pure-NEON 4-wide expf / sigmoid / silu (Cephes deg-5 polynomial, max_err < 6e-8, finite for all x) */
static inline float32x4_t q4_neon_expf(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.33654475f)); /* fx >= -126 -> emm0 >= 1 (strictly normal positive) */
    x = vminq_f32(x, vdupq_n_f32( 88.00000000f)); /* fx <=  127 -> emm0 <= 254 (strictly finite) */
    float32x4_t fx = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r  = vfmsq_n_f32(x, fx, 0.693359375f);
    r              = vfmaq_n_f32(r, fx, 2.12194440e-4f);
    float32x4_t y  = vdupq_n_f32(1.9875691500e-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), y, r);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), y, r);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), y, r);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), y, r);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), y, r);
    float32x4_t r2 = vmulq_f32(r, r);
    y = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), y, r2);
    int32x4_t emm0 = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(emm0, 23));
    return vmulq_f32(y, pow2n);
}

static inline float32x4_t q4_neon_sigmoid(float32x4_t x) {
    float32x4_t one = vdupq_n_f32(1.0f);
    return vdivq_f32(one, vaddq_f32(one, q4_neon_expf(vnegq_f32(x))));
}

static inline float32x4_t q4_neon_silu(float32x4_t x) {
    return vmulq_f32(x, q4_neon_sigmoid(x));
}
#endif

/* Activation quantization */
void q4_quantize_q8_0(const float * restrict x, q4_block_q8_0_t * restrict y, int k);
void q4_quantize_q8_k(const float * restrict x, q4_block_q8_k_t * restrict y, int k);

/* Dequantize a single row of k elements into fp32 */
void q4_dequantize_row(q4_dtype_t dtype, const void * restrict src, float * restrict dst, int k);

/* Single-row NEON dot product: dot(W_row, x_quantized_or_f32) */
float q4_vec_dot_q8_0(int k, const q4_block_q8_0_t * restrict w, const q4_block_q8_0_t * restrict x);
float q4_vec_dot_q4_k(int k, const q4_block_q4_k_t * restrict w, const q4_block_q8_k_t * restrict x);
float q4_vec_dot_q5_k(int k, const q4_block_q5_k_t * restrict w, const q4_block_q8_k_t * restrict x);
float q4_vec_dot_q6_k(int k, const q4_block_q6_k_t * restrict w, const q4_block_q8_k_t * restrict x);
float q4_vec_dot_iq4_nl(int k, const q4_block_iq4_nl_t * restrict w, const q4_block_q8_0_t * restrict x);
float q4_vec_dot_iq2_xxs(int k, const q4_block_iq2_xxs_t * restrict w, const q4_block_q8_k_t * restrict x);
float q4_vec_dot_iq2_xs(int k, const q4_block_iq2_xs_t * restrict w, const q4_block_q8_k_t * restrict x);
float q4_vec_dot_iq2_s(int k, const q4_block_iq2_s_t * restrict w, const q4_block_q8_k_t * restrict x);
float q4_vec_dot_iq3_xxs(int k, const q4_block_iq3_xxs_t * restrict w, const q4_block_q8_k_t * restrict x);
float q4_vec_dot_iq3_s(int k, const q4_block_iq3_s_t * restrict w, const q4_block_q8_k_t * restrict x);
float q4_vec_dot_bf16(int k, const uint16_t * restrict w, const float * restrict x);
float q4_vec_dot_f16(int k, const uint16_t * restrict w, const float * restrict x);
float q4_vec_dot_f32(int k, const float * restrict w, const float * restrict x);

/* I8MM (vmmlaq_s32) 2x2 batched Q8_0 kernel for prefill */
void q4_vec_dot_q8_0_2x2_i8mm(
    int k,
    const q4_block_q8_0_t * restrict w0, const q4_block_q8_0_t * restrict w1,
    const q4_block_q8_0_t * restrict x0, const q4_block_q8_0_t * restrict x1,
    float out[2][2]);

/* Forward declaration of thread pool */
struct q4_pool;

/* Matrix-vector y[N] = W[N, K] * x[K] using thread pool (single token) */
void q4_matvec(
    struct q4_pool *pool,
    q4_dtype_t dtype,
    const void * restrict W,
    const float * restrict x,
    float * restrict y,
    int N, int K,
    void *scratch_q8);

/* Pre-quantized matrix-vector (reuses already-quantized x_q8 across multiple matmuls / experts!) */
void q4_matvec_prequant(
    struct q4_pool *pool,
    q4_dtype_t dtype,
    const void * restrict W,
    const float * restrict x_f32,
    const q4_block_q8_0_t * restrict x_q8_0,
    const q4_block_q8_k_t * restrict x_q8_k,
    float * restrict y,
    int N, int K);

/* Fused single-thread dual matvec + SwiGLU: out[r] = silu(dot(W_gate[r], x)) * dot(W_up[r], x)
 * Processes 2 rows of W_gate + 2 rows of W_up simultaneously reusing x in NEON registers! */
void q4_dual_matvec_swiglu(
    q4_dtype_t dtype,
    const void * restrict W_gate,
    const void * restrict W_up,
    const float * restrict x_f32,
    const q4_block_q8_0_t * restrict x_q8_0,
    const q4_block_q8_k_t * restrict x_q8_k,
    float * restrict out,
    int N, int K);

/* Single-thread 4-row NEON matvec with direct weighted accumulation: acc[r] += scale * dot(W[r], x) */
void q4_matvec_acc(
    q4_dtype_t dtype,
    const void * restrict W,
    const float * restrict x_f32,
    const q4_block_q8_0_t * restrict x_q8_0,
    const q4_block_q8_k_t * restrict x_q8_k,
    float scale,
    float * restrict acc,
    int N, int K);

/* Fused parallel Hyper-Connection up-projection + NEON sigmoid + stream mix:
 *   out_mixed[d] = (1 / hc) * sum_{c=0..hc-1} xn[c*H + d] * sigmoid(dot(W_up[c*H + d], x))
 * Runs in ONE thread-pool barrier and eliminates the intermediate hc_gate buffer completely! */
void q4_hc_up_sigmoid_mix(
    struct q4_pool *pool,
    q4_dtype_t dtype,
    const void * restrict W_up,
    const float * restrict x_f32,
    const q4_block_q8_0_t * restrict x_q8_0,
    const q4_block_q8_k_t * restrict x_q8_k,
    const float * restrict xn,
    float * restrict out_mixed,
    int hc, int H, int lr);

void q4_hc_up_sigmoid_mix_batch(
    struct q4_pool *pool,
    q4_dtype_t dtype,
    const void * restrict W_up,
    const float * restrict X_f32,
    const q4_block_q8_0_t * restrict X_q8_0,
    const q4_block_q8_k_t * restrict X_q8_k,
    const float * restrict Xn,
    float * restrict Out_mixed,
    int B, int hc, int H, int lr);

/* Batched matrix-matrix Y[b * y_stride + r] = dot(W[r], X[b]) for b = 0..B-1.
 * Unpacks each quantized weight block ONCE per 4 tokens (NEON DotProd 1x4)
 * or uses hardware ARMv8.6 I8MM vmmlaq_s32 2x4 tiles for Q8_0 on M2+. */
void q4_matmul_prequant(
    struct q4_pool *pool,
    q4_dtype_t dtype,
    const void * restrict W,
    const float * restrict X_f32,
    const q4_block_q8_0_t * restrict X_q8_0,
    const q4_block_q8_k_t * restrict X_q8_k,
    float * restrict Y,
    int B, int N, int K, int y_stride);

/* Convenience batched matmul: quantizes X[B, K] into scratch_q8 then runs q4_matmul_prequant */
void q4_matmul(
    struct q4_pool *pool,
    q4_dtype_t dtype,
    const void * restrict W,
    const float * restrict X,
    float * restrict Y,
    int B, int N, int K, int y_stride,
    void *scratch_q8);

/* Does this dtype need Q8_K, Q8_0, or F32 input? */
static inline int q4_dtype_needs_q8k(q4_dtype_t t) {
    return t == Q4_DTYPE_Q4_K || t == Q4_DTYPE_Q5_K || t == Q4_DTYPE_Q6_K ||
           t == Q4_DTYPE_IQ2_XXS || t == Q4_DTYPE_IQ2_XS || t == Q4_DTYPE_IQ2_S ||
           t == Q4_DTYPE_IQ3_XXS || t == Q4_DTYPE_IQ3_S;
}
static inline int q4_dtype_needs_q80(q4_dtype_t t) {
    return t == Q4_DTYPE_Q8_0 || t == Q4_DTYPE_IQ4_NL;
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_QUANT_H */
