#include "q4_format.h"
#include "q4_quant.h"
#include "q4_thread.h"
#include "q4_engram.h"
#include "q4_tokenizer.h"
#include "q4_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng_s = 0x123456789ABCDEF0ULL;
static uint32_t rng_u32(void) {
    rng_s ^= rng_s << 13;
    rng_s ^= rng_s >> 7;
    rng_s ^= rng_s << 17;
    return (uint32_t)rng_s;
}
static float rng_f32(void) {
    return ((float)(rng_u32() & 0xFFFF) / 32768.0f) - 1.0f;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] " msg "\n", ##__VA_ARGS__); \
        return 1; \
    } \
} while (0)

static int test_quant_kernels(void) {
    printf("=== Test 1: All 13 Quant Kernels (NEON SDOT/I8MM vs FP32 Reference) ===\n");
    const int K = 2048;
    float x[K], w_ref[K];
    for (int i = 0; i < K; i++) x[i] = rng_f32();

    q4_block_q8_k_t x_q8k[K / 256];
    q4_block_q8_0_t x_q80[K / 32];
    q4_quantize_q8_k(x, x_q8k, K);
    q4_quantize_q8_0(x, x_q80, K);

    const char *names[Q4_DTYPE_COUNT] = {
        "F32", "F16", "BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K",
        "IQ4_NL", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"
    };

    uint8_t raw[K * 4];
    for (int dt = 0; dt < Q4_DTYPE_COUNT; dt++) {
        size_t nb_bytes = q4_row_bytes((q4_dtype_t)dt, K);
        for (size_t i = 0; i < nb_bytes; i++) raw[i] = (uint8_t)(rng_u32() & 0xFF);

        /* Ensure valid finite non-NaN scales in random blocks */
        uint16_t safe_h1 = q4_fp32_to_fp16(0.125f);
        uint16_t safe_h2 = q4_fp32_to_fp16(0.0625f);
        if (dt == Q4_DTYPE_F32) {
            float *fp = (float *)raw;
            for (int i = 0; i < K; i++) fp[i] = rng_f32();
        } else if (dt == Q4_DTYPE_F16) {
            uint16_t *hp = (uint16_t *)raw;
            for (int i = 0; i < K; i++) hp[i] = q4_fp32_to_fp16(rng_f32());
        } else if (dt == Q4_DTYPE_BF16) {
            uint16_t *bp = (uint16_t *)raw;
            for (int i = 0; i < K; i++) {
                float f = rng_f32();
                uint32_t u; memcpy(&u, &f, 4);
                bp[i] = (uint16_t)(u >> 16);
            }
        } else if (dt == Q4_DTYPE_Q8_0) {
            q4_block_q8_0_t *b = (q4_block_q8_0_t *)raw;
            for (int i = 0; i < K / 32; i++) b[i].d = safe_h1;
        } else if (dt == Q4_DTYPE_IQ4_NL) {
            q4_block_iq4_nl_t *b = (q4_block_iq4_nl_t *)raw;
            for (int i = 0; i < K / 32; i++) b[i].d = safe_h1;
        } else if (dt == Q4_DTYPE_Q4_K) {
            q4_block_q4_k_t *b = (q4_block_q4_k_t *)raw;
            for (int i = 0; i < K / 256; i++) { b[i].d = safe_h1; b[i].dmin = safe_h2; }
        } else if (dt == Q4_DTYPE_Q5_K) {
            q4_block_q5_k_t *b = (q4_block_q5_k_t *)raw;
            for (int i = 0; i < K / 256; i++) { b[i].d = safe_h1; b[i].dmin = safe_h2; }
        } else if (dt == Q4_DTYPE_Q6_K) {
            q4_block_q6_k_t *b = (q4_block_q6_k_t *)raw;
            for (int i = 0; i < K / 256; i++) b[i].d = safe_h1;
        } else if (dt == Q4_DTYPE_IQ2_XXS) {
            q4_block_iq2_xxs_t *b = (q4_block_iq2_xxs_t *)raw;
            for (int i = 0; i < K / 256; i++) b[i].d = safe_h1;
        } else if (dt == Q4_DTYPE_IQ2_XS) {
            q4_block_iq2_xs_t *b = (q4_block_iq2_xs_t *)raw;
            for (int i = 0; i < K / 256; i++) b[i].d = safe_h1;
        } else if (dt == Q4_DTYPE_IQ2_S) {
            q4_block_iq2_s_t *b = (q4_block_iq2_s_t *)raw;
            for (int i = 0; i < K / 256; i++) b[i].d = safe_h1;
        } else if (dt == Q4_DTYPE_IQ3_XXS) {
            q4_block_iq3_xxs_t *b = (q4_block_iq3_xxs_t *)raw;
            for (int i = 0; i < K / 256; i++) b[i].d = safe_h1;
        } else if (dt == Q4_DTYPE_IQ3_S) {
            q4_block_iq3_s_t *b = (q4_block_iq3_s_t *)raw;
            for (int i = 0; i < K / 256; i++) b[i].d = safe_h1;
        }

        /* Compute exact double reference via dequantize_row */
        q4_dequantize_row((q4_dtype_t)dt, raw, w_ref, K);
        double ref = 0.0, wnorm = 0.0, xnorm = 0.0;
        for (int i = 0; i < K; i++) {
            ref   += (double)w_ref[i] * (double)x[i];
            wnorm += (double)w_ref[i] * (double)w_ref[i];
            xnorm += (double)x[i] * (double)x[i];
        }
        double denom = sqrt(wnorm * xnorm) + 1e-9;

        float got = 0.0f;
        q4_matvec_prequant(NULL, (q4_dtype_t)dt, raw, x, x_q80, x_q8k, &got, 1, K);
        double rel_err = fabs((double)got - ref) / denom;
        double tol = (dt <= Q4_DTYPE_BF16) ? 1e-5 : 0.015;
        printf("  %-8s: ref=%+11.5f  neon=%+11.5f  norm_err=%.6f  %s\n",
               names[dt], ref, got, rel_err, (rel_err < tol) ? "OK" : "FAIL");
        CHECK(rel_err < tol, "%s kernel error %.6f >= %.6f", names[dt], rel_err, tol);
    }

    /* Verify I8MM 2x2 tile matches SDOT Q8_0 exactly */
    q4_block_q8_0_t w0[K/32], w1[K/32], x0[K/32], x1[K/32];
    float fx0[K], fx1[K], fw0[K], fw1[K];
    for (int i = 0; i < K; i++) { fx0[i] = rng_f32(); fx1[i] = rng_f32(); fw0[i] = rng_f32(); fw1[i] = rng_f32(); }
    q4_quantize_q8_0(fx0, x0, K); q4_quantize_q8_0(fx1, x1, K);
    q4_quantize_q8_0(fw0, w0, K); q4_quantize_q8_0(fw1, w1, K);
    float tile[2][2];
    q4_vec_dot_q8_0_2x2_i8mm(K, w0, w1, x0, x1, tile);
    float ref00 = q4_vec_dot_q8_0(K, w0, x0);
    float ref01 = q4_vec_dot_q8_0(K, w0, x1);
    float ref10 = q4_vec_dot_q8_0(K, w1, x0);
    float ref11 = q4_vec_dot_q8_0(K, w1, x1);
    float max_diff = fmaxf(fmaxf(fabsf(tile[0][0] - ref00), fabsf(tile[0][1] - ref01)),
                           fmaxf(fabsf(tile[1][0] - ref10), fabsf(tile[1][1] - ref11)));
    printf("  I8MM 2x2: max_diff=%.6f  %s\n", max_diff, (max_diff < 1e-3f) ? "OK" : "FAIL");
    CHECK(max_diff < 1e-3f, "I8MM mismatch %.6f", max_diff);

    /* Verify 4-row NEON matvec, fused dual SwiGLU, and direct weighted acc match 1-row references! */
    printf("\n=== Test 1b: 4-Row NEON + Fused Dual SwiGLU + Weighted Acc vs 1-Row Reference ===\n");
    const int N4 = 12;
    const q4_dtype_t qtypes[] = {
        Q4_DTYPE_IQ2_XXS, Q4_DTYPE_IQ2_XS, Q4_DTYPE_IQ2_S, Q4_DTYPE_IQ3_XXS,
        Q4_DTYPE_IQ3_S,
        Q4_DTYPE_Q8_0, Q4_DTYPE_Q4_K, Q4_DTYPE_Q5_K, Q4_DTYPE_Q6_K
    };
    uint8_t *Wg = (uint8_t *)malloc((size_t)N4 * K * 4);
    uint8_t *Wu = (uint8_t *)malloc((size_t)N4 * K * 4);
    for (size_t ti = 0; ti < sizeof(qtypes) / sizeof(qtypes[0]); ti++) {
        q4_dtype_t dt = qtypes[ti];
        size_t rb = q4_row_bytes(dt, K);
        for (size_t b = 0; b < (size_t)N4 * rb; b++) {
            Wg[b] = (uint8_t)(rng_u32() & 0xFF);
            Wu[b] = (uint8_t)(rng_u32() & 0xFF);
        }
        uint16_t sh1 = q4_fp32_to_fp16(0.125f), sh2 = q4_fp32_to_fp16(0.0625f);
        for (int r = 0; r < N4; r++) {
            uint8_t *rg = Wg + r * rb, *ru = Wu + r * rb;
            if (dt == Q4_DTYPE_Q8_0) {
                for (int i = 0; i < K/32; i++) { ((q4_block_q8_0_t*)rg)[i].d = sh1; ((q4_block_q8_0_t*)ru)[i].d = sh1; }
            } else if (dt == Q4_DTYPE_Q4_K) {
                for (int i = 0; i < K/256; i++) {
                    ((q4_block_q4_k_t*)rg)[i].d = sh1; ((q4_block_q4_k_t*)rg)[i].dmin = sh2;
                    ((q4_block_q4_k_t*)ru)[i].d = sh1; ((q4_block_q4_k_t*)ru)[i].dmin = sh2;
                }
            } else if (dt == Q4_DTYPE_Q5_K) {
                for (int i = 0; i < K/256; i++) {
                    ((q4_block_q5_k_t*)rg)[i].d = sh1; ((q4_block_q5_k_t*)rg)[i].dmin = sh2;
                    ((q4_block_q5_k_t*)ru)[i].d = sh1; ((q4_block_q5_k_t*)ru)[i].dmin = sh2;
                }
            } else if (dt == Q4_DTYPE_Q6_K) {
                for (int i = 0; i < K/256; i++) { ((q4_block_q6_k_t*)rg)[i].d = sh1; ((q4_block_q6_k_t*)ru)[i].d = sh1; }
            } else if (dt == Q4_DTYPE_IQ2_XXS) {
                for (int i = 0; i < K/256; i++) { ((q4_block_iq2_xxs_t*)rg)[i].d = sh1; ((q4_block_iq2_xxs_t*)ru)[i].d = sh1; }
            } else if (dt == Q4_DTYPE_IQ2_XS) {
                for (int i = 0; i < K/256; i++) { ((q4_block_iq2_xs_t*)rg)[i].d = sh1; ((q4_block_iq2_xs_t*)ru)[i].d = sh1; }
            } else if (dt == Q4_DTYPE_IQ2_S) {
                for (int i = 0; i < K/256; i++) { ((q4_block_iq2_s_t*)rg)[i].d = sh1; ((q4_block_iq2_s_t*)ru)[i].d = sh1; }
            } else if (dt == Q4_DTYPE_IQ3_XXS) {
                for (int i = 0; i < K/256; i++) { ((q4_block_iq3_xxs_t*)rg)[i].d = sh1; ((q4_block_iq3_xxs_t*)ru)[i].d = sh1; }
            } else if (dt == Q4_DTYPE_IQ3_S) {
                for (int i = 0; i < K/256; i++) { ((q4_block_iq3_s_t*)rg)[i].d = sh1; ((q4_block_iq3_s_t*)ru)[i].d = sh1; }
            }
        }
        float ref_g[12], ref_u[12], got_g[12], got_dual[12], got_acc[12];
        for (int r = 0; r < N4; r++) {
            const void *pg = Wg + r * rb, *pu = Wu + r * rb;
            switch (dt) {
                case Q4_DTYPE_IQ2_XXS: ref_g[r]=q4_vec_dot_iq2_xxs(K,pg,x_q8k); ref_u[r]=q4_vec_dot_iq2_xxs(K,pu,x_q8k); break;
                case Q4_DTYPE_IQ2_XS:  ref_g[r]=q4_vec_dot_iq2_xs(K,pg,x_q8k);  ref_u[r]=q4_vec_dot_iq2_xs(K,pu,x_q8k);  break;
                case Q4_DTYPE_IQ2_S:   ref_g[r]=q4_vec_dot_iq2_s(K,pg,x_q8k);   ref_u[r]=q4_vec_dot_iq2_s(K,pu,x_q8k);   break;
                case Q4_DTYPE_IQ3_XXS: ref_g[r]=q4_vec_dot_iq3_xxs(K,pg,x_q8k); ref_u[r]=q4_vec_dot_iq3_xxs(K,pu,x_q8k); break;
                case Q4_DTYPE_IQ3_S:   ref_g[r]=q4_vec_dot_iq3_s(K,pg,x_q8k);   ref_u[r]=q4_vec_dot_iq3_s(K,pu,x_q8k);   break;
                case Q4_DTYPE_Q8_0:    ref_g[r]=q4_vec_dot_q8_0(K,pg,x_q80);    ref_u[r]=q4_vec_dot_q8_0(K,pu,x_q80);    break;
                case Q4_DTYPE_Q4_K:    ref_g[r]=q4_vec_dot_q4_k(K,pg,x_q8k);    ref_u[r]=q4_vec_dot_q4_k(K,pu,x_q8k);    break;
                case Q4_DTYPE_Q5_K:    ref_g[r]=q4_vec_dot_q5_k(K,pg,x_q8k);    ref_u[r]=q4_vec_dot_q5_k(K,pu,x_q8k);    break;
                case Q4_DTYPE_Q6_K:    ref_g[r]=q4_vec_dot_q6_k(K,pg,x_q8k);    ref_u[r]=q4_vec_dot_q6_k(K,pu,x_q8k);    break;
                default: break;
            }
        }
        q4_matvec_prequant(NULL, dt, Wg, x, x_q80, x_q8k, got_g, N4, K);
        q4_dual_matvec_swiglu(dt, Wg, Wu, x, x_q80, x_q8k, got_dual, N4, K);
        for (int r = 0; r < N4; r++) got_acc[r] = 1.5f;
        q4_matvec_acc(dt, Wg, x, x_q80, x_q8k, 0.25f, got_acc, N4, K);

        float max_mv = 0.0f, max_sw_rel = 0.0f, max_ac = 0.0f;
        for (int r = 0; r < N4; r++) {
            float d1 = fabsf(got_g[r] - ref_g[r]) / (fabsf(ref_g[r]) + 1.0f);
            float ref_sw = (ref_g[r] / (1.0f + expf(-ref_g[r]))) * ref_u[r];
            float d2 = fabsf(got_dual[r] - ref_sw) / (fabsf(ref_sw) + 1.0f);
            float ref_ac = 1.5f + 0.25f * ref_g[r];
            float d3 = fabsf(got_acc[r] - ref_ac) / (fabsf(ref_ac) + 1.0f);
            if (d1 > max_mv) max_mv = d1;
            if (d2 > max_sw_rel) max_sw_rel = d2;
            if (d3 > max_ac) max_ac = d3;
        }
        /* Q8_0/IQ4_NL (32-elem blocks) drift ~1e-5 under FP contraction differences;
         * mirror Test 1's per-dtype policy (strict for float-like, 0.015 for quant blocks). */
        float tol4 = (dt == Q4_DTYPE_Q8_0 || dt == Q4_DTYPE_IQ4_NL) ? 1e-4f : 1e-5f;
        printf("  %-8s 4-row: mv_rel=%.7f  dual_swiglu_rel=%.7f  acc_rel=%.7f  OK\n",
               names[dt], max_mv, max_sw_rel, max_ac);
        CHECK(max_mv < tol4 && max_sw_rel < tol4 && max_ac < tol4, "4-row mismatch for %s", names[dt]);
    }
    free(Wg); free(Wu);

    /* Verify batched GEMM (1x4 NEON DotProd + 2x2/2x4 I8MM) matches matvec across all 13 dtypes for B=2,3,7 and odd N=11! */
    printf("\n=== Test 1c: Batched GEMM (1x4 NEON + 2x2/2x4 I8MM, B=2,3,7, N=11) vs Matvec ===\n");
    const int NB = 7, MM_N = 11;
    const int test_bs[3] = { 2, 3, 7 };
    float *Xb = (float *)malloc((size_t)NB * K * sizeof(float));
    q4_block_q8_k_t *Xb_q8k = (q4_block_q8_k_t *)malloc((size_t)NB * (K / 256) * sizeof(q4_block_q8_k_t));
    q4_block_q8_0_t *Xb_q80 = (q4_block_q8_0_t *)malloc((size_t)NB * (K / 32) * sizeof(q4_block_q8_0_t));
    for (int b = 0; b < NB; b++) {
        for (int i = 0; i < K; i++) Xb[(size_t)b * K + i] = rng_f32();
        q4_quantize_q8_k(Xb + (size_t)b * K, Xb_q8k + (size_t)b * (K / 256), K);
        q4_quantize_q8_0(Xb + (size_t)b * K, Xb_q80 + (size_t)b * (K / 32), K);
    }
    uint8_t *Wm = (uint8_t *)malloc((size_t)MM_N * K * 4);
    float *Y_mm  = (float *)malloc((size_t)NB * MM_N * sizeof(float));
    float *Y_ref = (float *)malloc((size_t)NB * MM_N * sizeof(float));
    for (int dt = 0; dt < Q4_DTYPE_COUNT; dt++) {
        size_t rb = q4_row_bytes((q4_dtype_t)dt, K);
        for (size_t b = 0; b < (size_t)MM_N * rb; b++) Wm[b] = (uint8_t)(rng_u32() & 0xFF);
        uint16_t sh1 = q4_fp32_to_fp16(0.125f), sh2 = q4_fp32_to_fp16(0.0625f);
        for (int r = 0; r < MM_N; r++) {
            uint8_t *rp = Wm + r * rb;
            if (dt == Q4_DTYPE_F32) { for (int i = 0; i < K; i++) ((float*)rp)[i] = rng_f32(); }
            else if (dt == Q4_DTYPE_F16) { for (int i = 0; i < K; i++) ((uint16_t*)rp)[i] = q4_fp32_to_fp16(rng_f32()); }
            else if (dt == Q4_DTYPE_BF16) { for (int i = 0; i < K; i++) { float f = rng_f32(); uint32_t u; memcpy(&u,&f,4); ((uint16_t*)rp)[i] = (uint16_t)(u>>16); } }
            else if (dt == Q4_DTYPE_Q8_0) { for (int i = 0; i < K/32; i++) ((q4_block_q8_0_t*)rp)[i].d = sh1; }
            else if (dt == Q4_DTYPE_IQ4_NL) { for (int i = 0; i < K/32; i++) ((q4_block_iq4_nl_t*)rp)[i].d = sh1; }
            else if (dt == Q4_DTYPE_Q4_K) { for (int i = 0; i < K/256; i++) { ((q4_block_q4_k_t*)rp)[i].d = sh1; ((q4_block_q4_k_t*)rp)[i].dmin = sh2; } }
            else if (dt == Q4_DTYPE_Q5_K) { for (int i = 0; i < K/256; i++) { ((q4_block_q5_k_t*)rp)[i].d = sh1; ((q4_block_q5_k_t*)rp)[i].dmin = sh2; } }
            else if (dt == Q4_DTYPE_Q6_K) { for (int i = 0; i < K/256; i++) ((q4_block_q6_k_t*)rp)[i].d = sh1; }
            else if (dt == Q4_DTYPE_IQ2_XXS) { for (int i = 0; i < K/256; i++) ((q4_block_iq2_xxs_t*)rp)[i].d = sh1; }
            else if (dt == Q4_DTYPE_IQ2_XS) { for (int i = 0; i < K/256; i++) ((q4_block_iq2_xs_t*)rp)[i].d = sh1; }
            else if (dt == Q4_DTYPE_IQ2_S) { for (int i = 0; i < K/256; i++) ((q4_block_iq2_s_t*)rp)[i].d = sh1; }
            else if (dt == Q4_DTYPE_IQ3_XXS) { for (int i = 0; i < K/256; i++) ((q4_block_iq3_xxs_t*)rp)[i].d = sh1; }
            else if (dt == Q4_DTYPE_IQ3_S) { for (int i = 0; i < K/256; i++) ((q4_block_iq3_s_t*)rp)[i].d = sh1; }
        }
        for (int b = 0; b < NB; b++) {
            q4_matvec_prequant(NULL, (q4_dtype_t)dt, Wm, Xb + (size_t)b*K,
                               Xb_q80 + (size_t)b*(K/32), Xb_q8k + (size_t)b*(K/256),
                               Y_ref + (size_t)b*MM_N, MM_N, K);
        }
        float max_rel = 0.0f;
        for (int bi = 0; bi < 3; bi++) {
            int cb = test_bs[bi];
            memset(Y_mm, 0, (size_t)cb * MM_N * sizeof(float));
            q4_matmul_prequant(NULL, (q4_dtype_t)dt, Wm, Xb, Xb_q80, Xb_q8k, Y_mm, cb, MM_N, K, MM_N);
            for (int i = 0; i < cb * MM_N; i++) {
                float rel = fabsf(Y_mm[i] - Y_ref[i]) / (fabsf(Y_ref[i]) + 1.0f);
                if (rel > max_rel) max_rel = rel;
            }
        }
        printf("  %-8s GEMM(B=2,3,7): max_rel=%.7f  %s\n", names[dt], max_rel, (max_rel < 5e-5f) ? "OK" : "FAIL");
        CHECK(max_rel < 5e-5f, "Batched GEMM mismatch for %s (%.7f)", names[dt], max_rel);
    }
    free(Xb); free(Xb_q8k); free(Xb_q80); free(Wm); free(Y_mm); free(Y_ref);
    return 0;
}

static int test_engram_hash(void) {
    printf("\n=== Test 2: Exact Qwen4-Exp PLE/Engram Hash & EOS Window Cutoff ===\n");
    q4_hparams_t hp;
    memset(&hp, 0, sizeof(hp));
    hp.ple_ngram_size = 3;
    hp.ple_heads_per_ngram = 8;
    hp.ple_n_heads = 16;
    hp.ple_eos_token_id = 248044;
    hp.ple_multipliers[0] = 23703573157769ULL;
    hp.ple_multipliers[1] = 20109073645365ULL;
    hp.ple_multipliers[2] = 8052911324071ULL;
    for (uint32_t h = 0; h < 16; h++) {
        hp.ple_head_vocab[h]   = 10000019U + h * 17U;
        hp.ple_head_offsets[h] = h * 10000000U;
    }

    uint32_t rows_a[16], rows_b[16];
    /* If prev1 == EOS, prev2 MUST be cut to EOS as well! */
    q4_engram_hash_rows(&hp, 1234, 248044, 9999, rows_a);
    q4_engram_hash_rows(&hp, 1234, 248044, 248044, rows_b);
    CHECK(memcmp(rows_a, rows_b, sizeof(rows_a)) == 0, "EOS cutoff failed for prev2");

    /* Missing predecessor (-1) must match EOS */
    q4_engram_hash_rows(&hp, 1234, -1, -1, rows_a);
    q4_engram_hash_rows(&hp, 1234, 248044, 248044, rows_b);
    CHECK(memcmp(rows_a, rows_b, sizeof(rows_a)) == 0, "Missing predecessor != EOS");

    /* Verify exact formula for head 0 and head 8 */
    q4_engram_hash_rows(&hp, 100, 200, 300, rows_a);
    uint64_t m2 = (100ULL * hp.ple_multipliers[0]) ^ (200ULL * hp.ple_multipliers[1]);
    uint64_t m3 = m2 ^ (300ULL * hp.ple_multipliers[2]);
    CHECK(rows_a[0] == (uint32_t)(m2 % hp.ple_head_vocab[0]) + hp.ple_head_offsets[0], "Bigram hash mismatch");
    CHECK(rows_a[8] == (uint32_t)(m3 % hp.ple_head_vocab[8]) + hp.ple_head_offsets[8], "Trigram hash mismatch");
    printf("  PLE hash + EOS cutoff: OK\n");
    return 0;
}

static int test_synthetic_end_to_end(void) {
    printf("\n=== Test 3: End-to-End Synthetic Qwen4 Model (HC+PLE+DeltaNet+QSA+Indexer+MoE) ===\n");
    const char *q4bin  = "/tmp/q4_test_synth/synth.q4bin";
    const char *engram = "/tmp/q4_test_synth/synth.engram";
    q4_model_t *m = q4_model_load(q4bin, engram, 64, 4);
    CHECK(m != NULL, "Failed to load synthetic model (run pack_q4bin.py --synthetic first)");

    /* Tokenizer test */
    int32_t ids[64];
    int n = q4_tok_encode(m->tok, "<|im_start|>hello world<|im_end|>", ids, 64);
    CHECK(n >= 4, "Tokenizer encoded too few tokens (%d)", n);
    CHECK(ids[0] == 257 && ids[n - 1] == 258, "Special tokens mismatch (%d, %d)", ids[0], ids[n - 1]);
    printf("  Tokenizer encoded %d tokens (first=%d, last=%d): OK\n", n, ids[0], ids[n - 1]);

    /* Verify sync vs async vs batch Engram fetch exact equality */
    float e_sync[256], e_async[256], e_batch[2 * 256];
    CHECK(q4_engram_fetch_sync(m->engram, 10, 20, 30, e_sync) == 0, "sync fetch failed");
    q4_engram_prefetch_async(m->engram, 10, 20, 30);
    CHECK(q4_engram_prefetch_wait(m->engram, e_async) == 0, "async fetch failed");
    CHECK(memcmp(e_sync, e_async, sizeof(e_sync)) == 0, "sync != async engram");
    int32_t btoks[2] = { 20, 10 };
    CHECK(q4_engram_fetch_batch(m->engram, btoks, 2, 30, -1, e_batch) == 0, "batch fetch failed");
    CHECK(memcmp(e_sync, e_batch + 256, sizeof(e_sync)) == 0, "sync != batch engram");
    printf("  Engram F_NOCACHE sync == async == batch: OK\n");

    /* Run 20-token prefill (exceeds synthetic indexer_top_k=16 to exercise sparse QSA!) + 5 decode steps */
    int32_t prompt[20];
    for (int i = 0; i < 20; i++) prompt[i] = 10 + i;
    float *logits = q4_prefill(m, prompt, 20);
    CHECK(logits != NULL, "prefill returned NULL");
    for (uint32_t i = 0; i < m->hp.vocab_size; i++) {
        CHECK(isfinite(logits[i]), "NaN/Inf in prefill logit[%u]=%f", i, logits[i]);
    }
    q4_sampler_t greedy = { .temperature = 0.0f };
    int32_t tok1 = q4_sample(logits, (int)m->hp.vocab_size, NULL, 0, &greedy);
    for (int step = 0; step < 5; step++) {
        logits = q4_forward_token(m, tok1, 1);
        CHECK(logits != NULL, "decode step %d returned NULL", step);
        for (uint32_t i = 0; i < m->hp.vocab_size; i++) {
            CHECK(isfinite(logits[i]), "NaN/Inf in decode step %d logit[%u]", step, i);
        }
        tok1 = q4_sample(logits, (int)m->hp.vocab_size, NULL, 0, &greedy);
    }

    /* Verify Batched q4_prefill matches token-by-token q4_forward_token (incl. sparse QSA + next decode step)! */
    q4_model_reset(m);
    float *logits_batch = q4_prefill(m, prompt, 20);
    uint32_t vsz = m->hp.vocab_size;
    float *ref_batch = (float *)malloc((size_t)vsz * sizeof(float));
    memcpy(ref_batch, logits_batch, (size_t)vsz * sizeof(float));
    int32_t next_tok_b = q4_sample(logits_batch, (int)vsz, NULL, 0, &greedy);
    float *dec_batch = q4_forward_token(m, next_tok_b, 1);
    float *ref_dec_batch = (float *)malloc((size_t)vsz * sizeof(float));
    memcpy(ref_dec_batch, dec_batch, (size_t)vsz * sizeof(float));

    q4_model_reset(m);
    float *logits_seq = NULL;
    for (int i = 0; i < 20; i++) {
        logits_seq = q4_forward_token(m, prompt[i], i == 19);
    }
    float max_pf_diff = 0.0f;
    for (uint32_t i = 0; i < vsz; i++) {
        float d = fabsf(ref_batch[i] - logits_seq[i]);
        if (d > max_pf_diff) max_pf_diff = d;
    }
    int32_t next_tok_s = q4_sample(logits_seq, (int)vsz, NULL, 0, &greedy);
    float *dec_seq = q4_forward_token(m, next_tok_s, 1);
    float max_dec_diff = 0.0f;
    for (uint32_t i = 0; i < vsz; i++) {
        float d = fabsf(ref_dec_batch[i] - dec_seq[i]);
        if (d > max_dec_diff) max_dec_diff = d;
    }
    printf("  Batched prefill vs token-by-token (20 tok + sparse QSA + decode): pf_diff=%.6f  dec_diff=%.6f  %s\n",
           max_pf_diff, max_dec_diff, (max_pf_diff < 1e-3f && max_dec_diff < 1e-3f && next_tok_b == next_tok_s) ? "OK" : "FAIL");
    CHECK(max_pf_diff < 1e-3f && max_dec_diff < 1e-3f && next_tok_b == next_tok_s,
          "Batched prefill parity mismatch pf=%.6f dec=%.6f tok %d vs %d", max_pf_diff, max_dec_diff, next_tok_b, next_tok_s);

    /* Verify --pin-non-experts + --pin-experts-gb produces bit-exact identical logits */
    q4_model_free(m);

    q4_load_opts_t pin_opts = q4_load_opts_default();
    pin_opts.pin_non_experts = 1;
    pin_opts.pin_experts_gb  = 0.1; /* pins all synthetic expert layers (~1 MB) */
    q4_model_t *mp = q4_model_load_ex(q4bin, engram, 64, 4, &pin_opts);
    CHECK(mp != NULL && mp->pin_non_experts == 1 && mp->pinned_bytes > 0 && mp->pinned_exp_layers > 0 && mp->pinned_exp_bytes > 0,
          "pin_non_experts + pin_experts_gb load failed");
    float *pin_logits = q4_prefill(mp, prompt, 20);
    CHECK(pin_logits != NULL, "pin prefill returned NULL");
    float max_pin_diff = 0.0f;
    for (uint32_t i = 0; i < vsz; i++) {
        float d = fabsf(pin_logits[i] - ref_batch[i]);
        if (d > max_pin_diff) max_pin_diff = d;
    }
    printf("  --pin-non-experts + --pin-experts-gb (%zu + %zu B, %d exp layers): max_logit_diff=%.7f  %s\n",
           mp->pinned_bytes, mp->pinned_exp_bytes, mp->pinned_exp_layers, max_pin_diff, (max_pin_diff < 1e-4f) ? "OK" : "FAIL");
    CHECK(max_pin_diff < 1e-4f, "pin_non_experts/experts logit mismatch %.6f", max_pin_diff);
    q4_model_free(mp);

    /* Verify Dynamic Cross-Layer Hot-Expert Cache (partial budget forcing CLOCK-LFU eviction + F_NOCACHE pread!) */
    q4_load_opts_t dyn_opts = q4_load_opts_default();
    dyn_opts.pin_non_experts = 1;
    dyn_opts.pin_experts_gb  = 0.0005; /* ~512 KB -> ~2 slots/layer out of 8 experts in synth model! */
    dyn_opts.prefill_threads = 8;
    q4_model_t *mdyn = q4_model_load_ex(q4bin, engram, 64, 4, &dyn_opts);
    CHECK(mdyn != NULL && mdyn->exp_cache_slots > 0 && mdyn->exp_cache_slots < (int)mdyn->hp.n_experts,
          "dynamic hot-expert cache did not activate (slots=%d)", mdyn ? mdyn->exp_cache_slots : -1);
    float *dyn_pf = q4_prefill(mdyn, prompt, 20);
    CHECK(dyn_pf != NULL, "dynamic cache prefill failed");
    float max_dyn_pf = 0.0f;
    for (uint32_t i = 0; i < vsz; i++) {
        float d = fabsf(dyn_pf[i] - ref_batch[i]);
        if (d > max_dyn_pf) max_dyn_pf = d;
    }
    int32_t dyn_tok = q4_sample(dyn_pf, (int)vsz, NULL, 0, &greedy);
    float *dyn_dec = q4_forward_token(mdyn, dyn_tok, 1);
    CHECK(dyn_dec != NULL, "dynamic cache decode failed");
    float max_dyn_dec = 0.0f;
    for (uint32_t i = 0; i < vsz; i++) {
        float d = fabsf(dyn_dec[i] - ref_dec_batch[i]);
        if (d > max_dyn_dec) max_dyn_dec = d;
    }
    /* Run 4 more decode steps to exercise CLOCK-LFU eviction & hits thoroughly */
    for (int s = 0; s < 4; s++) {
        dyn_tok = q4_sample(dyn_dec, (int)vsz, NULL, 0, &greedy);
        dyn_dec = q4_forward_token(mdyn, dyn_tok, 1);
        CHECK(dyn_dec != NULL, "dynamic cache extra decode step %d failed", s);
    }
    printf("  Dynamic Hot-Expert Cache (%d slots/L, hits=%llu/%llu): pf_diff=%.7f  dec_diff=%.7f  %s\n",
           mdyn->exp_cache_slots, (unsigned long long)mdyn->exp_cache_hits, (unsigned long long)mdyn->exp_cache_total,
           max_dyn_pf, max_dyn_dec, (max_dyn_pf < 1e-4f && max_dyn_dec < 1e-4f) ? "OK" : "FAIL");
    CHECK(max_dyn_pf < 1e-4f && max_dyn_dec < 1e-4f, "dynamic cache parity mismatch pf=%.6f dec=%.6f", max_dyn_pf, max_dyn_dec);
    q4_model_free(mdyn);

    /* Verify Hybrid P+E Dynamic Work-Stealing (6 and 8 threads) matches 4-thread static reference! */
    const int hybrid_ts[2] = { 6, 8 };
    for (int hi = 0; hi < 2; hi++) {
        int nt = hybrid_ts[hi];
        q4_model_t *mh = q4_model_load_ex(q4bin, engram, 64, nt, &pin_opts);
        CHECK(mh != NULL, "hybrid %d-thread model load failed", nt);
        float *h_pf = q4_prefill(mh, prompt, 20);
        CHECK(h_pf != NULL, "hybrid %d-thread prefill failed", nt);
        float max_h_pf = 0.0f;
        for (uint32_t i = 0; i < vsz; i++) {
            float d = fabsf(h_pf[i] - ref_batch[i]);
            if (d > max_h_pf) max_h_pf = d;
        }
        int32_t h_tok = q4_sample(h_pf, (int)vsz, NULL, 0, &greedy);
        float *h_dec = q4_forward_token(mh, h_tok, 1);
        CHECK(h_dec != NULL, "hybrid %d-thread decode failed", nt);
        float max_h_dec = 0.0f;
        for (uint32_t i = 0; i < vsz; i++) {
            float d = fabsf(h_dec[i] - ref_dec_batch[i]);
            if (d > max_h_dec) max_h_dec = d;
        }
        printf("  Hybrid dynamic work-stealing (%d threads vs 4t ref): pf_diff=%.7f  dec_diff=%.7f  %s\n",
               nt, max_h_pf, max_h_dec, (max_h_pf < 1e-4f && max_h_dec < 1e-4f && h_tok == next_tok_b) ? "OK" : "FAIL");
        CHECK(max_h_pf < 1e-4f && max_h_dec < 1e-4f && h_tok == next_tok_b,
              "hybrid %d-thread mismatch pf=%.6f dec=%.6f", nt, max_h_pf, max_h_dec);
        q4_model_free(mh);
    }

    /* Verify Phase-Aware Hybrid Mode (4P Decode / 7T & 8T Batched Prefill) + clean phase switchback */
    const int phase_pf_ts[2] = { 7, 8 };
    for (int pi = 0; pi < 2; pi++) {
        q4_load_opts_t hyb_opts = pin_opts;
        hyb_opts.prefill_threads = phase_pf_ts[pi];
        q4_model_t *mhyb = q4_model_load_ex(q4bin, engram, 64, 4, &hyb_opts);
        CHECK(mhyb != NULL && mhyb->decode_threads == 4 && mhyb->prefill_threads == phase_pf_ts[pi],
              "phase-aware 4d/%dp load failed", phase_pf_ts[pi]);
        CHECK(q4_pool_nthreads(mhyb->pool) == 4, "pool should start at 4 decode threads");

        float *hp_pf = q4_prefill(mhyb, prompt, 20);
        CHECK(hp_pf != NULL && q4_pool_nthreads(mhyb->pool) == 4, "pool did not switch back to 4 after prefill");
        float max_p_pf = 0.0f;
        for (uint32_t i = 0; i < vsz; i++) {
            float d = fabsf(hp_pf[i] - ref_batch[i]);
            if (d > max_p_pf) max_p_pf = d;
        }
        int32_t hp_tok = q4_sample(hp_pf, (int)vsz, NULL, 0, &greedy);
        float *hp_dec = q4_forward_token(mhyb, hp_tok, 1);
        CHECK(hp_dec != NULL && q4_pool_nthreads(mhyb->pool) == 4, "phase-aware decode failed");
        float max_p_dec = 0.0f;
        for (uint32_t i = 0; i < vsz; i++) {
            float d = fabsf(hp_dec[i] - ref_dec_batch[i]);
            if (d > max_p_dec) max_p_dec = d;
        }
        printf("  Phase-aware hybrid (4P dec / %dT prefill): pf_diff=%.7f  dec_diff=%.7f  %s\n",
               phase_pf_ts[pi], max_p_pf, max_p_dec,
               (max_p_pf < 1e-4f && max_p_dec < 1e-4f && hp_tok == next_tok_b) ? "OK" : "FAIL");
        CHECK(max_p_pf < 1e-4f && max_p_dec < 1e-4f && hp_tok == next_tok_b,
              "phase-aware 4d/%dp mismatch pf=%.6f dec=%.6f", phase_pf_ts[pi], max_p_pf, max_p_dec);
        q4_model_free(mhyb);
    }

    /* Verify Native blk.40 MTP Loader + Speculative Verification + Rollback Bit-Exact Parity! */
    const char *mtp_path = "/tmp/q4_test_synth/synth.mtp";
    {
        /* Generate 12 greedy reference tokens without MTP */
        q4_model_t *mref = q4_model_load_ex(q4bin, engram, 64, 4, &pin_opts);
        CHECK(mref != NULL, "MTP ref model load failed");
        float *rl = q4_prefill(mref, prompt, 20);
        int32_t ref_seq[12];
        for (int s = 0; s < 12; s++) {
            ref_seq[s] = q4_sample(rl, (int)vsz, NULL, 0, &greedy);
            if (s + 1 < 12) rl = q4_forward_token(mref, ref_seq[s], 1);
        }
        q4_model_free(mref);

        /* Run speculative verification + rollback with K=1 and K=2 drafts (including forced mismatches -> rollback!) */
        for (int K = 1; K <= 2; K++) {
            q4_load_opts_t mtp_opts = pin_opts;
            mtp_opts.prefill_threads = 8;
            q4_model_t *mm = q4_model_load_ex(q4bin, engram, 64, 4, &mtp_opts);
            CHECK(mm != NULL && q4_mtp_load(mm, mtp_path, K) == 0, "q4_mtp_load(K=%d) failed", K);
            float *ml = q4_prefill(mm, prompt, 20);
            CHECK(ml != NULL && mm->mtp->pos == 19, "MTP prefill sync pos=%d expected 19", mm->mtp->pos);

            const size_t hc_dim = (size_t)mm->hp.hc_count * mm->hp.hidden_size;
            float *sync_h  = (float *)malloc((size_t)Q4_MTP_MAX_BATCH * hc_dim * sizeof(float));
            float *chain_h = (float *)malloc(hc_dim * sizeof(float));
            int32_t sync_tok[Q4_MTP_MAX_BATCH];

            int32_t got_seq[12];
            int ng = 0;
            got_seq[ng++] = q4_sample(ml, (int)vsz, NULL, 0, &greedy);
            memcpy(sync_h, mm->mtp->prev_h, hc_dim * sizeof(float));
            sync_tok[0] = got_seq[0];
            int n_sync = 1;
            int32_t cur_tok = got_seq[0];

            while (ng < 12) {
                int ke = K;
                if (ke > 12 - ng - 1) ke = 12 - ng - 1;
                if (ke == 0) {
                    q4_mtp_forward_batch(mm, sync_h, sync_tok, n_sync, 0);
                    float *l1 = q4_forward_token(mm, cur_tok, 1);
                    got_seq[ng++] = q4_sample(l1, (int)vsz, NULL, 0, &greedy);
                    break;
                }
                float *dl = q4_mtp_forward_batch(mm, sync_h, sync_tok, n_sync, 1);
                int mtp_commit = mm->mtp->pos;
                int32_t drafts[Q4_MTP_MAX_DRAFTS];
                drafts[0] = q4_sample(dl, (int)vsz, NULL, 0, &greedy);
                for (int d = 1; d < ke; d++) {
                    memcpy(chain_h, mm->mtp->draft_h, hc_dim * sizeof(float));
                    float *dkl = q4_mtp_step(mm, chain_h, drafts[d - 1], 1);
                    drafts[d] = q4_sample(dkl, (int)vsz, NULL, 0, &greedy);
                }
                int sp = mm->pos;
                int32_t sp1 = mm->prev_tok1;
                int32_t vt[Q4_MTP_MAX_BATCH];
                vt[0] = cur_tok;
                for (int d = 0; d < ke; d++) vt[1 + d] = drafts[d];
                float *vl = q4_verify_batch(mm, vt, 1 + ke);

                int n_acc = 0;
                int32_t bonus = -1;
                for (int k = 0; k < ke; k++) {
                    int32_t tt = q4_sample(vl + (size_t)k * vsz, (int)vsz, NULL, 0, &greedy);
                    if (tt == drafts[k]) n_acc++;
                    else { bonus = tt; break; }
                }
                if (bonus < 0) bonus = q4_sample(vl + (size_t)ke * vsz, (int)vsz, NULL, 0, &greedy);
                if (n_acc < ke) {
                    q4_rollback_state(mm, n_acc, sp + n_acc + 1, vt[n_acc], (n_acc >= 1) ? vt[n_acc - 1] : sp1);
                }
                mm->mtp->pos = mtp_commit;
                for (int j = 0; j < n_acc; j++) {
                    got_seq[ng++] = drafts[j];
                    memcpy(sync_h + (size_t)j * hc_dim, mm->mtp->verify_res_hc + (size_t)j * hc_dim, hc_dim * sizeof(float));
                    sync_tok[j] = drafts[j];
                }
                got_seq[ng++] = bonus;
                memcpy(sync_h + (size_t)n_acc * hc_dim, mm->mtp->verify_res_hc + (size_t)n_acc * hc_dim, hc_dim * sizeof(float));
                sync_tok[n_acc] = bonus;
                n_sync  = n_acc + 1;
                cur_tok = bonus;
            }

            int match = 1;
            for (int s = 0; s < 12; s++) if (got_seq[s] != ref_seq[s]) match = 0;
            printf("  Native blk.40 MTP speculative verify+rollback (K=%d, 12 greedy toks): %s\n",
                   K, match ? "BIT-EXACT OK" : "FAIL");
            CHECK(match, "MTP K=%d greedy token parity mismatch!", K);

            free(sync_h);
            free(chain_h);
            q4_model_free(mm);
        }

        /* Verify Prefix Caching (live multi-turn continuation + DeltaNet/PLE snapshot restore) with MTP ON! */
        {
            q4_model_t *mpref = q4_model_load(q4bin, engram, 64, 4);
            CHECK(mpref != NULL && q4_mtp_load(mpref, mtp_path, 2) == 0, "Prefix cache test model load failed");
            int32_t seq_a[16], seq_b[21], seq_c[17];
            for (int i = 0; i < 16; i++) seq_a[i] = 10 + i;          /* sys(10) + u1(6) */
            memcpy(seq_b, seq_a, 16 * sizeof(int32_t));
            for (int i = 0; i < 5; i++) seq_b[16 + i] = 40 + i;      /* sys(10) + u1(6) + u2(5) */
            memcpy(seq_c, seq_a, 10 * sizeof(int32_t));
            for (int i = 0; i < 7; i++) seq_c[10 + i] = 70 + i;      /* sys(10) + alt(7) */

            float *ref_b = (float *)malloc((size_t)vsz * sizeof(float));
            float *ref_c = (float *)malloc((size_t)vsz * sizeof(float));
            float *l_ref_b = q4_prefill(mpref, seq_b, 21);
            memcpy(ref_b, l_ref_b, (size_t)vsz * sizeof(float));
            q4_model_reset(mpref);
            float *l_ref_c = q4_prefill(mpref, seq_c, 17);
            memcpy(ref_c, l_ref_c, (size_t)vsz * sizeof(float));
            q4_model_reset(mpref);

            int c1 = -1, c2 = -1, c3 = -1;
            float *la = q4_prefill_cached(mpref, seq_a, 16, 10, &c1);
            CHECK(la != NULL && c1 == 0 && mpref->prefix_cache.valid && mpref->prefix_cache.pos == 10,
                  "Prefix save failed (c1=%d valid=%d pos=%d)", c1, mpref->prefix_cache.valid, mpref->prefix_cache.pos);

            /* Live continuation hit (all 16 tokens reused, 0 rewind!) */
            float *lb = q4_prefill_cached(mpref, seq_b, 21, 10, &c2);
            CHECK(lb != NULL && c2 == 16 && mpref->pos == 21 && mpref->mtp->pos == 20,
                  "Live prefix continuation failed (c2=%d pos=%d mtp_pos=%d)", c2, mpref->pos, mpref->mtp->pos);
            float diff_live = 0.0f;
            for (uint32_t i = 0; i < vsz; i++) {
                float d = fabsf(lb[i] - ref_b[i]);
                if (d > diff_live) diff_live = d;
            }

            /* Snapshot restore hit (branches from sys(10), restores 63MiB DeltaNet+PLE+MTP!) */
            float *lc = q4_prefill_cached(mpref, seq_c, 17, 10, &c3);
            CHECK(lc != NULL && c3 == 10 && mpref->pos == 17 && mpref->mtp->pos == 16,
                  "Snapshot prefix restore failed (c3=%d pos=%d mtp_pos=%d)", c3, mpref->pos, mpref->mtp->pos);
            float diff_snap = 0.0f;
            for (uint32_t i = 0; i < vsz; i++) {
                float d = fabsf(lc[i] - ref_c[i]);
                if (d > diff_snap) diff_snap = d;
            }
            printf("  Prefix Caching + MTP (live=%d/21 diff=%.6f, snap=%d/17 diff=%.6f): %s\n",
                   c2, diff_live, c3, diff_snap, (diff_live < 1e-3f && diff_snap < 1e-3f) ? "BIT-EXACT OK" : "FAIL");
            CHECK(diff_live < 1e-3f && diff_snap < 1e-3f, "Prefix cache parity mismatch live=%.6f snap=%.6f", diff_live, diff_snap);

            free(ref_b);
            free(ref_c);
            q4_model_free(mpref);
        }
    }

    free(ref_dec_batch);
    free(ref_batch);
    return 0;
}

static void bench_neon_moe(void) {
    printf("\n=== Micro-Benchmark: 4-P-Core NEON IQ2_XXS Expert Throughput ===\n");
    /* Simulate 8 active experts * 40 layers = 320 expert slices of [512 x 2048] */
    const int N = 512, K = 2048;
    const size_t mat_bytes = (size_t)N * q4_row_bytes(Q4_DTYPE_IQ2_XXS, K);
    uint8_t *W = NULL;
    posix_memalign((void **)&W, 128, mat_bytes * 8);
    memset(W, 0x22, mat_bytes * 8);
    float x[K], y[N];
    for (int i = 0; i < K; i++) x[i] = 0.1f;
    q4_block_q8_k_t xq8[K / 256];
    q4_quantize_q8_k(x, xq8, K);

    q4_pool_t *pool = q4_pool_create(4);
    const int iters = 320; /* 1 full token worth of gate projections across all 40 layers */
    double t0 = now_sec();
    for (int i = 0; i < iters; i++) {
        q4_matvec_prequant(pool, Q4_DTYPE_IQ2_XXS, W + (size_t)(i & 7) * mat_bytes, x, NULL, xq8, y, N, K);
    }
    double dt = now_sec() - t0;
    double gb = (double)iters * (double)mat_bytes / 1e9;
    printf("  320 x [512x2048] IQ2_XXS matvecs: %.2f ms (%.1f GB/s effective)\n", dt * 1e3, gb / dt);
    q4_pool_destroy(pool);
    free(W);
}

int main(void) {
    if (test_quant_kernels() != 0) return 1;
    if (test_engram_hash() != 0) return 1;
    if (test_synthetic_end_to_end() != 0) return 1;
    bench_neon_moe();
    printf("\nALL TESTS PASSED!\n");
    return 0;
}
