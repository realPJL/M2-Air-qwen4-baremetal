#include "q4_quant.h"
#include "q4_thread.h"

#include <arm_neon.h>
#include <math.h>
#include <stdatomic.h>
#include <string.h>
#include <stdlib.h>

/* ============================================================================
 * Pure C11 + ARM64 NEON (DotProd vdotq_s32 / I8MM vmmlaq_s32 / vqtbl1q_s8)
 * Zero external dependencies. Tuned for Apple M2.
 * ============================================================================ */

static inline void get_scale_min_k4(int j, const uint8_t * restrict q, uint8_t * restrict d, uint8_t * restrict m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

/* Branchless bulk unpack of all 8 scales & 8 mins of a Q4_K / Q5_K superblock (6 ALU ops, 0 branches!) */
static inline void unpack_k4_scales(const uint8_t scales[12], uint8_t sc[8], uint8_t mn[8]) {
    uint32_t u0, u1, u2;
    memcpy(&u0, scales + 0, 4);
    memcpy(&u1, scales + 4, 4);
    memcpy(&u2, scales + 8, 4);
    uint32_t sc_lo = u0 & 0x3f3f3f3fU;
    uint32_t mn_lo = u1 & 0x3f3f3f3fU;
    uint32_t sc_hi = (u2 & 0x0f0f0f0fU) | ((u0 >> 2) & 0x30303030U);
    uint32_t mn_hi = ((u2 >> 4) & 0x0f0f0f0fU) | ((u1 >> 2) & 0x30303030U);
    memcpy(sc + 0, &sc_lo, 4); memcpy(sc + 4, &sc_hi, 4);
    memcpy(mn + 0, &mn_lo, 4); memcpy(mn + 4, &mn_hi, 4);
}

/* ----------------------------------------------------------------------------
 * Activation Quantization (NEON accelerated)
 * ---------------------------------------------------------------------------- */

void q4_quantize_q8_0(const float * restrict x, q4_block_q8_0_t * restrict y, int k) {
    const int nb = k / QK8_0;
    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * QK8_0;
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int j = 0; j < 32; j += 4) {
            float32x4_t v = vabsq_f32(vld1q_f32(xb + j));
            vmax = vmaxq_f32(vmax, v);
        }
        float amax = vmaxvq_f32(vmax);
        float d = amax / 127.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[i].d = q4_fp32_to_fp16(d);

        float32x4_t vid = vdupq_n_f32(id);
        for (int j = 0; j < 32; j += 16) {
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j +  0), vid));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j +  4), vid));
            int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j +  8), vid));
            int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 12), vid));
            int16x8_t p0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t p1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            int8x16_t b0 = vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1));
            vst1q_s8(y[i].qs + j, b0);
        }
    }
}

void q4_quantize_q8_k(const float * restrict x, q4_block_q8_k_t * restrict y, int k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * QK_K;
        /* Branchless NEON abs-max tracking (preserves exact signed max_val for -127/max_val) */
        float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
        float32x4_t vraw0 = vdupq_n_f32(0.0f), vraw1 = vdupq_n_f32(0.0f);
        for (int j = 0; j < QK_K; j += 8) {
            float32x4_t x0 = vld1q_f32(xb + j + 0);
            float32x4_t x1 = vld1q_f32(xb + j + 4);
            float32x4_t a0 = vabsq_f32(x0);
            float32x4_t a1 = vabsq_f32(x1);
            uint32x4_t m0 = vcgtq_f32(a0, vmax0);
            uint32x4_t m1 = vcgtq_f32(a1, vmax1);
            vmax0 = vbslq_f32(m0, a0, vmax0);
            vraw0 = vbslq_f32(m0, x0, vraw0);
            vmax1 = vbslq_f32(m1, a1, vmax1);
            vraw1 = vbslq_f32(m1, x1, vraw1);
        }
        uint32x4_t mm = vcgtq_f32(vmax1, vmax0);
        vmax0 = vbslq_f32(mm, vmax1, vmax0);
        vraw0 = vbslq_f32(mm, vraw1, vraw0);
        float amax_arr[4], raw_arr[4];
        vst1q_f32(amax_arr, vmax0);
        vst1q_f32(raw_arr,  vraw0);
        float amax = amax_arr[0], max_val = raw_arr[0];
        for (int lane = 1; lane < 4; lane++) {
            if (amax_arr[lane] > amax) { amax = amax_arr[lane]; max_val = raw_arr[lane]; }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, QK_K);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.0f / max_val;
        float32x4_t visc = vdupq_n_f32(iscale);
        for (int g = 0; g < 16; g++) {
            const float *xg = xb + g * 16;
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  0), visc));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  4), visc));
            int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  8), visc));
            int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + 12), visc));
            int16x8_t p0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t p1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            int8x16_t b0 = vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1));
            vst1q_s8(y[i].qs + g * 16, b0);
            y[i].bsums[g] = (int16_t)vaddlvq_s8(b0);
        }
        y[i].d = 1.0f / iscale;
    }
}

/* ----------------------------------------------------------------------------
 * Exact Reference Dequantizers (for embeddings + unit-test validation)
 * ---------------------------------------------------------------------------- */

void q4_dequantize_row(q4_dtype_t dtype, const void * restrict src, float * restrict dst, int k) {
    switch (dtype) {
        case Q4_DTYPE_F32:
            memcpy(dst, src, (size_t)k * sizeof(float));
            return;
        case Q4_DTYPE_F16: {
            const uint16_t *s = (const uint16_t *)src;
            for (int i = 0; i < k; i++) dst[i] = q4_fp16_to_fp32(s[i]);
            return;
        }
        case Q4_DTYPE_BF16: {
            const uint16_t *s = (const uint16_t *)src;
            for (int i = 0; i < k; i++) dst[i] = q4_bf16_to_fp32(s[i]);
            return;
        }
        case Q4_DTYPE_Q8_0: {
            const q4_block_q8_0_t *b = (const q4_block_q8_0_t *)src;
            int nb = k / QK8_0;
            for (int i = 0; i < nb; i++) {
                float d = q4_fp16_to_fp32(b[i].d);
                for (int j = 0; j < QK8_0; j++) dst[i * QK8_0 + j] = d * (float)b[i].qs[j];
            }
            return;
        }
        case Q4_DTYPE_IQ4_NL: {
            const q4_block_iq4_nl_t *b = (const q4_block_iq4_nl_t *)src;
            int nb = k / QK4_NL;
            const int8x16_t lut = vld1q_s8(q4_kvalues_iq4nl);
            const uint8x16_t low_mask = vdupq_n_u8(0x0F);
            for (int i = 0; i < nb; i++) {
                float d = q4_fp16_to_fp32(b[i].d);
                uint8x16_t raw = vld1q_u8(b[i].qs);
                int8x16_t lo = vqtbl1q_s8(lut, vandq_u8(raw, low_mask));
                int8x16_t hi = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
                float32x4_t vd = vdupq_n_f32(d);
                float *out = dst + i * QK4_NL;
                int16x8_t lo0 = vmovl_s8(vget_low_s8(lo));
                int16x8_t lo1 = vmovl_s8(vget_high_s8(lo));
                int16x8_t hi0 = vmovl_s8(vget_low_s8(hi));
                int16x8_t hi1 = vmovl_s8(vget_high_s8(hi));
                vst1q_f32(out +  0, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0)))));
                vst1q_f32(out +  4, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0)))));
                vst1q_f32(out +  8, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1)))));
                vst1q_f32(out + 12, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1)))));
                vst1q_f32(out + 16, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0)))));
                vst1q_f32(out + 20, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0)))));
                vst1q_f32(out + 24, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1)))));
                vst1q_f32(out + 28, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1)))));
            }
            return;
        }
        case Q4_DTYPE_Q4_K: {
            const q4_block_q4_k_t *b = (const q4_block_q4_k_t *)src;
            int nb = k / QK_K;
            float *y = dst;
            for (int i = 0; i < nb; i++) {
                const uint8_t *q = b[i].qs;
                const float d = q4_fp16_to_fp32(b[i].d);
                const float min = q4_fp16_to_fp32(b[i].dmin);
                int is = 0;
                uint8_t sc, m;
                for (int j = 0; j < QK_K; j += 64) {
                    get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
                    float d1 = d * sc, m1 = min * m;
                    get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
                    float d2 = d * sc, m2 = min * m;
                    for (int l = 0; l < 32; l++) *y++ = d1 * (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; l++) *y++ = d2 * (q[l] >>  4) - m2;
                    q += 32; is += 2;
                }
            }
            return;
        }
        case Q4_DTYPE_Q5_K: {
            const q4_block_q5_k_t *b = (const q4_block_q5_k_t *)src;
            int nb = k / QK_K;
            float *y = dst;
            for (int i = 0; i < nb; i++) {
                const uint8_t *ql = b[i].qs;
                const uint8_t *qh = b[i].qh;
                const float d = q4_fp16_to_fp32(b[i].d);
                const float min = q4_fp16_to_fp32(b[i].dmin);
                int is = 0;
                uint8_t sc, m;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < QK_K; j += 64) {
                    get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
                    float d1 = d * sc, m1 = min * m;
                    get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
                    float d2 = d * sc, m2 = min * m;
                    for (int l = 0; l < 32; l++) *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; l++) *y++ = d2 * ((ql[l] >>  4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                    ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
                }
            }
            return;
        }
        case Q4_DTYPE_Q6_K: {
            const q4_block_q6_k_t *b = (const q4_block_q6_k_t *)src;
            int nb = k / QK_K;
            float *y = dst;
            for (int i = 0; i < nb; i++) {
                const float d = q4_fp16_to_fp32(b[i].d);
                const uint8_t *ql = b[i].ql;
                const uint8_t *qh = b[i].qh;
                const int8_t  *sc = b[i].scales;
                for (int n = 0; n < QK_K; n += 128) {
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128; ql += 64; qh += 32; sc += 8;
                }
            }
            return;
        }
        case Q4_DTYPE_IQ2_XXS: {
            const q4_block_iq2_xxs_t *b = (const q4_block_iq2_xxs_t *)src;
            int nb = k / QK_K;
            float *y = dst;
            uint32_t aux32[2];
            const uint8_t *aux8 = (const uint8_t *)aux32;
            for (int i = 0; i < nb; i++) {
                float d = q4_fp16_to_fp32(b[i].d);
                for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                    memcpy(aux32, b[i].qs + 4 * ib32, 8);
                    float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
                    for (int l = 0; l < 4; l++) {
                        const uint8_t *grid = (const uint8_t *)(q4_iq2xxs_grid + aux8[l]);
                        uint8_t signs = q4_ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                        for (int j = 0; j < 8; j++) {
                            y[j] = db * (float)grid[j] * ((signs & (1u << j)) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
            }
            return;
        }
        case Q4_DTYPE_IQ2_XS: {
            const q4_block_iq2_xs_t *b = (const q4_block_iq2_xs_t *)src;
            int nb = k / QK_K;
            float *y = dst;
            for (int i = 0; i < nb; i++) {
                float d = q4_fp16_to_fp32(b[i].d);
                for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                    float db[2] = {
                        d * (0.5f + (float)(b[i].scales[ib32] & 0xF)) * 0.25f,
                        d * (0.5f + (float)(b[i].scales[ib32] >>  4)) * 0.25f,
                    };
                    for (int l = 0; l < 4; l++) {
                        uint16_t qv = b[i].qs[4 * ib32 + l];
                        const uint8_t *grid = (const uint8_t *)(q4_iq2xs_grid + (qv & 511));
                        uint8_t signs = q4_ksigns_iq2xs[qv >> 9];
                        float dl = db[l >> 1];
                        for (int j = 0; j < 8; j++) {
                            y[j] = dl * (float)grid[j] * ((signs & (1u << j)) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
            }
            return;
        }
        case Q4_DTYPE_IQ2_S: {
            const q4_block_iq2_s_t *b = (const q4_block_iq2_s_t *)src;
            int nb = k / QK_K;
            float *y = dst;
            for (int i = 0; i < nb; i++) {
                float d = q4_fp16_to_fp32(b[i].d);
                const uint8_t *qs = b[i].qs;
                const uint8_t *qh = b[i].qh;
                const uint8_t *signs = qs + QK_K / 8;
                for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                    float db[2] = {
                        d * (0.5f + (float)(b[i].scales[ib32] & 0xF)) * 0.25f,
                        d * (0.5f + (float)(b[i].scales[ib32] >>  4)) * 0.25f,
                    };
                    for (int l = 0; l < 4; l++) {
                        float dl = db[l >> 1];
                        uint32_t gidx = qs[l] | (((uint32_t)qh[ib32] << (8 - 2 * l)) & 0x300u);
                        const uint8_t *grid = (const uint8_t *)(q4_iq2s_grid + gidx);
                        for (int j = 0; j < 8; j++) {
                            y[j] = dl * (float)grid[j] * ((signs[l] & (1u << j)) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 4;
                    signs += 4;
                }
            }
            return;
        }
        case Q4_DTYPE_IQ3_XXS: {
            const q4_block_iq3_xxs_t *b = (const q4_block_iq3_xxs_t *)src;
            int nb = k / QK_K;
            float *y = dst;
            uint32_t aux32;
            for (int i = 0; i < nb; i++) {
                float d = q4_fp16_to_fp32(b[i].d);
                const uint8_t *qs = b[i].qs;
                const uint8_t *scales_and_signs = qs + QK_K / 4;
                for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                    memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
                    float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; l++) {
                        uint8_t signs = q4_ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                        const uint8_t *g1 = (const uint8_t *)(q4_iq3xxs_grid + qs[2 * l + 0]);
                        const uint8_t *g2 = (const uint8_t *)(q4_iq3xxs_grid + qs[2 * l + 1]);
                        for (int j = 0; j < 4; j++) {
                            y[j + 0] = db * (float)g1[j] * ((signs & (1u << (j + 0))) ? -1.0f : 1.0f);
                            y[j + 4] = db * (float)g2[j] * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                }
            }
            return;
        }
        case Q4_DTYPE_IQ3_S: {
            const q4_block_iq3_s_t *b = (const q4_block_iq3_s_t *)src;
            int nb = k / QK_K;
            float *y = dst;
            for (int i = 0; i < nb; i++) {
                float d = q4_fp16_to_fp32(b[i].d);
                const uint8_t *qs = b[i].qs;
                const uint8_t *qh = b[i].qh;
                const uint8_t *signs = b[i].signs;
                for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                    float db1 = d * (1 + 2 * (b[i].scales[ib32 / 2] & 0xf));
                    float db2 = d * (1 + 2 * (b[i].scales[ib32 / 2] >>  4));
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t *grid1 = (const uint8_t *)(q4_iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
                        const uint8_t *grid2 = (const uint8_t *)(q4_iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db1 * (float)grid1[j] * ((signs[l] & (1u << (j + 0))) ? -1.0f : 1.0f);
                            y[j + 4] = db1 * (float)grid2[j] * ((signs[l] & (1u << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                    signs += 4;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t *grid1 = (const uint8_t *)(q4_iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
                        const uint8_t *grid2 = (const uint8_t *)(q4_iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db2 * (float)grid1[j] * ((signs[l] & (1u << (j + 0))) ? -1.0f : 1.0f);
                            y[j + 4] = db2 * (float)grid2[j] * ((signs[l] & (1u << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qh += 2;
                    qs += 8;
                    signs += 4;
                }
            }
            return;
        }
        default:
            return;
    }
}

/* ----------------------------------------------------------------------------
 * ARM64 NEON DotProd (vdotq_s32) & I8MM (vmmlaq_s32) Vector Dot Kernels
 * ---------------------------------------------------------------------------- */

static inline int8x16_t neon_apply_signs16(uint64_t g0, uint64_t g1, uint8_t s0, uint8_t s1) {
    int8x16_t g = vcombine_s8(vcreate_s8(g0), vcreate_s8(g1));
    int8x16_t m = vcombine_s8(vcreate_s8(q4_sign_mask8[s0]), vcreate_s8(q4_sign_mask8[s1]));
    return vsubq_s8(veorq_s8(g, m), m);
}

static inline int8x16_t neon_apply_signs16_7(uint64_t g0, uint64_t g1, uint32_t idx0, uint32_t idx1) {
    int8x16_t g = vcombine_s8(vcreate_s8(g0), vcreate_s8(g1));
    int8x16_t m = vcombine_s8(vcreate_s8(q4_ksign_mask7[idx0]), vcreate_s8(q4_ksign_mask7[idx1]));
    return vsubq_s8(veorq_s8(g, m), m);
}

/* Reduce 4 int32x4_t accumulators into a single int32x4_t = [sum(a0), sum(a1), sum(a2), sum(a3)]
 * Stays 100% in NEON registers (zero SIMD->GPR cross-domain stalls!). */
static inline int32x4_t neon_hsum4_s32(int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3) {
    int32x4_t p01 = vpaddq_s32(a0, a1);
    int32x4_t p23 = vpaddq_s32(a2, a3);
    return vpaddq_s32(p01, p23);
}

static inline float32x4_t neon_load_4_fp16(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) {
    uint16_t tmp[4] = { h0, h1, h2, h3 };
    return vcvt_f32_f16(vld1_f16((const __fp16 *)tmp));
}

/* ----------------------------------------------------------------------------
 * 4-Row NEON DotProd Kernels (x loaded ONCE per 4 weight rows, in-register vpaddq!)
 * ---------------------------------------------------------------------------- */

static inline void vec_dot_iq2_xxs_4row(
    int k,
    const q4_block_iq2_xxs_t * restrict r0,
    const q4_block_iq2_xxs_t * restrict r1,
    const q4_block_iq2_xxs_t * restrict r2,
    const q4_block_iq2_xxs_t * restrict r3,
    const q4_block_q8_k_t * restrict x,
    float out[4]) {
    const int nb = k / QK_K;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 1 < nb) {
            __builtin_prefetch(&r0[i + 1], 0, 1);
            __builtin_prefetch(&r1[i + 1], 0, 1);
            __builtin_prefetch(&r2[i + 1], 0, 1);
            __builtin_prefetch(&r3[i + 1], 0, 1);
        }
        const float32x4_t dv = vmulq_n_f32(neon_load_4_fp16(r0[i].d, r1[i].d, r2[i].d, r3[i].d), x[i].d * 0.125f);
        const int8_t *xq = x[i].qs;
        int32x4_t isum = vdupq_n_s32(0);

        for (int ib32 = 0; ib32 < 8; ib32++) {
            const int8x16_t x0 = vld1q_s8(xq + 0);
            const int8x16_t x1 = vld1q_s8(xq + 16);
            xq += 32;

            uint32_t a0[2], a1[2], a2[2], a3[2];
            memcpy(a0, r0[i].qs + 4 * ib32, 8);
            memcpy(a1, r1[i].qs + 4 * ib32, 8);
            memcpy(a2, r2[i].qs + 4 * ib32, 8);
            memcpy(a3, r3[i].qs + 4 * ib32, 8);

            const uint8_t *g0 = (const uint8_t *)a0;
            const uint8_t *g1 = (const uint8_t *)a1;
            const uint8_t *g2 = (const uint8_t *)a2;
            const uint8_t *g3 = (const uint8_t *)a3;

            int8x16_t w00 = neon_apply_signs16_7(q4_iq2xxs_grid[g0[0]], q4_iq2xxs_grid[g0[1]], (a0[1] >>  0) & 127, (a0[1] >>  7) & 127);
            int8x16_t w01 = neon_apply_signs16_7(q4_iq2xxs_grid[g0[2]], q4_iq2xxs_grid[g0[3]], (a0[1] >> 14) & 127, (a0[1] >> 21) & 127);
            int32x4_t acc0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w00, x0), w01, x1);

            int8x16_t w10 = neon_apply_signs16_7(q4_iq2xxs_grid[g1[0]], q4_iq2xxs_grid[g1[1]], (a1[1] >>  0) & 127, (a1[1] >>  7) & 127);
            int8x16_t w11 = neon_apply_signs16_7(q4_iq2xxs_grid[g1[2]], q4_iq2xxs_grid[g1[3]], (a1[1] >> 14) & 127, (a1[1] >> 21) & 127);
            int32x4_t acc1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w10, x0), w11, x1);

            int8x16_t w20 = neon_apply_signs16_7(q4_iq2xxs_grid[g2[0]], q4_iq2xxs_grid[g2[1]], (a2[1] >>  0) & 127, (a2[1] >>  7) & 127);
            int8x16_t w21 = neon_apply_signs16_7(q4_iq2xxs_grid[g2[2]], q4_iq2xxs_grid[g2[3]], (a2[1] >> 14) & 127, (a2[1] >> 21) & 127);
            int32x4_t acc2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w20, x0), w21, x1);

            int8x16_t w30 = neon_apply_signs16_7(q4_iq2xxs_grid[g3[0]], q4_iq2xxs_grid[g3[1]], (a3[1] >>  0) & 127, (a3[1] >>  7) & 127);
            int8x16_t w31 = neon_apply_signs16_7(q4_iq2xxs_grid[g3[2]], q4_iq2xxs_grid[g3[3]], (a3[1] >> 14) & 127, (a3[1] >> 21) & 127);
            int32x4_t acc3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w30, x0), w31, x1);

            int32_t sc_arr[4] = {
                1 + 2 * (int32_t)(a0[1] >> 28),
                1 + 2 * (int32_t)(a1[1] >> 28),
                1 + 2 * (int32_t)(a2[1] >> 28),
                1 + 2 * (int32_t)(a3[1] >> 28),
            };
            isum = vmlaq_s32(isum, neon_hsum4_s32(acc0, acc1, acc2, acc3), vld1q_s32(sc_arr));
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), dv);
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_iq2_xs_4row(
    int k,
    const q4_block_iq2_xs_t * restrict r0,
    const q4_block_iq2_xs_t * restrict r1,
    const q4_block_iq2_xs_t * restrict r2,
    const q4_block_iq2_xs_t * restrict r3,
    const q4_block_q8_k_t * restrict x,
    float out[4]) {
    const int nb = k / QK_K;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 1 < nb) {
            __builtin_prefetch(&r0[i + 1], 0, 1);
            __builtin_prefetch(&r1[i + 1], 0, 1);
            __builtin_prefetch(&r2[i + 1], 0, 1);
            __builtin_prefetch(&r3[i + 1], 0, 1);
        }
        const float32x4_t dv = vmulq_n_f32(neon_load_4_fp16(r0[i].d, r1[i].d, r2[i].d, r3[i].d), x[i].d * 0.125f);
        const int8_t *xq = x[i].qs;
        int32x4_t isum = vdupq_n_s32(0);

        for (int ib32 = 0; ib32 < 8; ib32++) {
            const int8x16_t x0 = vld1q_s8(xq + 0);
            const int8x16_t x1 = vld1q_s8(xq + 16);
            xq += 32;

            const uint16_t *q0 = r0[i].qs + 4 * ib32;
            const uint16_t *q1 = r1[i].qs + 4 * ib32;
            const uint16_t *q2 = r2[i].qs + 4 * ib32;
            const uint16_t *q3 = r3[i].qs + 4 * ib32;

            int32x4_t a0_lo = vdotq_s32(vdupq_n_s32(0), neon_apply_signs16_7(q4_iq2xs_grid[q0[0]&511], q4_iq2xs_grid[q0[1]&511], q0[0]>>9, q0[1]>>9), x0);
            int32x4_t a1_lo = vdotq_s32(vdupq_n_s32(0), neon_apply_signs16_7(q4_iq2xs_grid[q1[0]&511], q4_iq2xs_grid[q1[1]&511], q1[0]>>9, q1[1]>>9), x0);
            int32x4_t a2_lo = vdotq_s32(vdupq_n_s32(0), neon_apply_signs16_7(q4_iq2xs_grid[q2[0]&511], q4_iq2xs_grid[q2[1]&511], q2[0]>>9, q2[1]>>9), x0);
            int32x4_t a3_lo = vdotq_s32(vdupq_n_s32(0), neon_apply_signs16_7(q4_iq2xs_grid[q3[0]&511], q4_iq2xs_grid[q3[1]&511], q3[0]>>9, q3[1]>>9), x0);

            int32x4_t a0_hi = vdotq_s32(vdupq_n_s32(0), neon_apply_signs16_7(q4_iq2xs_grid[q0[2]&511], q4_iq2xs_grid[q0[3]&511], q0[2]>>9, q0[3]>>9), x1);
            int32x4_t a1_hi = vdotq_s32(vdupq_n_s32(0), neon_apply_signs16_7(q4_iq2xs_grid[q1[2]&511], q4_iq2xs_grid[q1[3]&511], q1[2]>>9, q1[3]>>9), x1);
            int32x4_t a2_hi = vdotq_s32(vdupq_n_s32(0), neon_apply_signs16_7(q4_iq2xs_grid[q2[2]&511], q4_iq2xs_grid[q2[3]&511], q2[2]>>9, q2[3]>>9), x1);
            int32x4_t a3_hi = vdotq_s32(vdupq_n_s32(0), neon_apply_signs16_7(q4_iq2xs_grid[q3[2]&511], q4_iq2xs_grid[q3[3]&511], q3[2]>>9, q3[3]>>9), x1);

            uint8_t s0 = r0[i].scales[ib32], s1 = r1[i].scales[ib32], s2 = r2[i].scales[ib32], s3 = r3[i].scales[ib32];
            int32_t sc_lo[4] = { 1 + 2*(s0&0xF), 1 + 2*(s1&0xF), 1 + 2*(s2&0xF), 1 + 2*(s3&0xF) };
            int32_t sc_hi[4] = { 1 + 2*(s0>>4),  1 + 2*(s1>>4),  1 + 2*(s2>>4),  1 + 2*(s3>>4)  };

            isum = vmlaq_s32(isum, neon_hsum4_s32(a0_lo, a1_lo, a2_lo, a3_lo), vld1q_s32(sc_lo));
            isum = vmlaq_s32(isum, neon_hsum4_s32(a0_hi, a1_hi, a2_hi, a3_hi), vld1q_s32(sc_hi));
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), dv);
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_iq2_s_4row(
    int k,
    const q4_block_iq2_s_t * restrict r0,
    const q4_block_iq2_s_t * restrict r1,
    const q4_block_iq2_s_t * restrict r2,
    const q4_block_iq2_s_t * restrict r3,
    const q4_block_q8_k_t * restrict x,
    float out[4]) {
    const int nb = k / QK_K;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 1 < nb) {
            __builtin_prefetch(&r0[i + 1], 0, 1);
            __builtin_prefetch(&r1[i + 1], 0, 1);
            __builtin_prefetch(&r2[i + 1], 0, 1);
            __builtin_prefetch(&r3[i + 1], 0, 1);
        }
        const float32x4_t dv = vmulq_n_f32(neon_load_4_fp16(r0[i].d, r1[i].d, r2[i].d, r3[i].d), x[i].d * 0.125f);
        const int8_t *xq = x[i].qs;
        int32x4_t isum = vdupq_n_s32(0);

        for (int ib32 = 0; ib32 < 8; ib32++) {
            const int8x16_t x0 = vld1q_s8(xq + 0);
            const int8x16_t x1 = vld1q_s8(xq + 16);
            xq += 32;

            #define IQ2S_ROW(R, a_lo, a_hi) do { \
                const uint8_t *qs_ = (R)[i].qs + 4 * ib32; \
                const uint8_t *sg_ = (R)[i].qs + (QK_K / 8) + 4 * ib32; \
                const uint32_t qhb_ = (R)[i].qh[ib32]; \
                int8x16_t wl_ = neon_apply_signs16( \
                    q4_iq2s_grid[qs_[0] | ((qhb_ << 8) & 0x300u)], \
                    q4_iq2s_grid[qs_[1] | ((qhb_ << 6) & 0x300u)], sg_[0], sg_[1]); \
                int8x16_t wh_ = neon_apply_signs16( \
                    q4_iq2s_grid[qs_[2] | ((qhb_ << 4) & 0x300u)], \
                    q4_iq2s_grid[qs_[3] | ((qhb_ << 2) & 0x300u)], sg_[2], sg_[3]); \
                a_lo = vdotq_s32(vdupq_n_s32(0), wl_, x0); \
                a_hi = vdotq_s32(vdupq_n_s32(0), wh_, x1); \
            } while (0)

            int32x4_t a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
            IQ2S_ROW(r0, a0_lo, a0_hi);
            IQ2S_ROW(r1, a1_lo, a1_hi);
            IQ2S_ROW(r2, a2_lo, a2_hi);
            IQ2S_ROW(r3, a3_lo, a3_hi);
            #undef IQ2S_ROW

            uint8_t s0 = r0[i].scales[ib32], s1 = r1[i].scales[ib32], s2 = r2[i].scales[ib32], s3 = r3[i].scales[ib32];
            int32_t sc_lo[4] = { 1 + 2*(s0&0xF), 1 + 2*(s1&0xF), 1 + 2*(s2&0xF), 1 + 2*(s3&0xF) };
            int32_t sc_hi[4] = { 1 + 2*(s0>>4),  1 + 2*(s1>>4),  1 + 2*(s2>>4),  1 + 2*(s3>>4)  };

            isum = vmlaq_s32(isum, neon_hsum4_s32(a0_lo, a1_lo, a2_lo, a3_lo), vld1q_s32(sc_lo));
            isum = vmlaq_s32(isum, neon_hsum4_s32(a0_hi, a1_hi, a2_hi, a3_hi), vld1q_s32(sc_hi));
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), dv);
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_iq3_xxs_4row(
    int k,
    const q4_block_iq3_xxs_t * restrict r0,
    const q4_block_iq3_xxs_t * restrict r1,
    const q4_block_iq3_xxs_t * restrict r2,
    const q4_block_iq3_xxs_t * restrict r3,
    const q4_block_q8_k_t * restrict x,
    float out[4]) {
    const int nb = k / QK_K;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 1 < nb) {
            __builtin_prefetch(&r0[i + 1], 0, 1);
            __builtin_prefetch(&r1[i + 1], 0, 1);
            __builtin_prefetch(&r2[i + 1], 0, 1);
            __builtin_prefetch(&r3[i + 1], 0, 1);
        }
        const float32x4_t dv = vmulq_n_f32(neon_load_4_fp16(r0[i].d, r1[i].d, r2[i].d, r3[i].d), x[i].d * 0.25f);
        const int8_t *xq = x[i].qs;
        int32x4_t isum = vdupq_n_s32(0);

        for (int ib32 = 0; ib32 < 8; ib32++) {
            const int8x16_t x0 = vld1q_s8(xq + 0);
            const int8x16_t x1 = vld1q_s8(xq + 16);
            xq += 32;

            #define IQ3_ROW(R, acc_out, sc_out) do { \
                const uint8_t *qs_ = (R)[i].qs + 8 * ib32; \
                uint32_t aux_; \
                memcpy(&aux_, (R)[i].qs + (QK_K / 4) + 4 * ib32, 4); \
                sc_out = 1 + 2 * (int32_t)(aux_ >> 28); \
                uint64_t g0_ = (uint64_t)q4_iq3xxs_grid[qs_[0]] | ((uint64_t)q4_iq3xxs_grid[qs_[1]] << 32); \
                uint64_t g1_ = (uint64_t)q4_iq3xxs_grid[qs_[2]] | ((uint64_t)q4_iq3xxs_grid[qs_[3]] << 32); \
                uint64_t g2_ = (uint64_t)q4_iq3xxs_grid[qs_[4]] | ((uint64_t)q4_iq3xxs_grid[qs_[5]] << 32); \
                uint64_t g3_ = (uint64_t)q4_iq3xxs_grid[qs_[6]] | ((uint64_t)q4_iq3xxs_grid[qs_[7]] << 32); \
                int8x16_t wl_ = neon_apply_signs16_7(g0_, g1_, (aux_ >>  0) & 127, (aux_ >>  7) & 127); \
                int8x16_t wh_ = neon_apply_signs16_7(g2_, g3_, (aux_ >> 14) & 127, (aux_ >> 21) & 127); \
                acc_out = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl_, x0), wh_, x1); \
            } while (0)

            int32x4_t a0, a1, a2, a3;
            int32_t sc_arr[4];
            IQ3_ROW(r0, a0, sc_arr[0]);
            IQ3_ROW(r1, a1, sc_arr[1]);
            IQ3_ROW(r2, a2, sc_arr[2]);
            IQ3_ROW(r3, a3, sc_arr[3]);
            #undef IQ3_ROW

            isum = vmlaq_s32(isum, neon_hsum4_s32(a0, a1, a2, a3), vld1q_s32(sc_arr));
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), dv);
    }
    vst1q_f32(out, sumf);
}

/* IQ3_S: 4 weight rows x 256 elems vs Q8_K. No x4/0.5f compensation: grid magnitudes are already 1..15,
 * per-32-elem sub-block scale is (1 + 2*nibble). 8 sub-blocks, each 8 qs bytes + 4 sign bytes + 1 qh byte. */
static inline void vec_dot_iq3_s_4row(
    int k,
    const q4_block_iq3_s_t * restrict r0,
    const q4_block_iq3_s_t * restrict r1,
    const q4_block_iq3_s_t * restrict r2,
    const q4_block_iq3_s_t * restrict r3,
    const q4_block_q8_k_t * restrict x,
    float out[4]) {
    const int nb = k / QK_K;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 1 < nb) {
            __builtin_prefetch(&r0[i + 1], 0, 1);
            __builtin_prefetch(&r1[i + 1], 0, 1);
            __builtin_prefetch(&r2[i + 1], 0, 1);
            __builtin_prefetch(&r3[i + 1], 0, 1);
        }
        const float32x4_t dv = vmulq_n_f32(neon_load_4_fp16(r0[i].d, r1[i].d, r2[i].d, r3[i].d), x[i].d);
        const int8_t *xq = x[i].qs;
        int32x4_t isum = vdupq_n_s32(0);

        for (int ib32 = 0; ib32 < 8; ib32++) {
            const int8x16_t x0 = vld1q_s8(xq + 0);
            const int8x16_t x1 = vld1q_s8(xq + 16);
            xq += 32;
            const int sh = 4 * (ib32 & 1);
            const int scl = ib32 >> 1;

            #define IQ3S_ROW(R, acc_out, sc_out) do { \
                const uint8_t *qs_ = (R)[i].qs + 8 * ib32; \
                const uint8_t *sg_ = (R)[i].signs + 4 * ib32; \
                const uint32_t qh_ = (R)[i].qh[ib32]; \
                uint64_t g0_ = (uint64_t)q4_iq3s_grid[qs_[0] | ((qh_ << 8) & 256u)] | ((uint64_t)q4_iq3s_grid[qs_[1] | ((qh_ << 7) & 256u)] << 32); \
                uint64_t g1_ = (uint64_t)q4_iq3s_grid[qs_[2] | ((qh_ << 6) & 256u)] | ((uint64_t)q4_iq3s_grid[qs_[3] | ((qh_ << 5) & 256u)] << 32); \
                uint64_t g2_ = (uint64_t)q4_iq3s_grid[qs_[4] | ((qh_ << 4) & 256u)] | ((uint64_t)q4_iq3s_grid[qs_[5] | ((qh_ << 3) & 256u)] << 32); \
                uint64_t g3_ = (uint64_t)q4_iq3s_grid[qs_[6] | ((qh_ << 2) & 256u)] | ((uint64_t)q4_iq3s_grid[qs_[7] | ((qh_ << 1) & 256u)] << 32); \
                int8x16_t wl_ = neon_apply_signs16(g0_, g1_, sg_[0], sg_[1]); \
                int8x16_t wh_ = neon_apply_signs16(g2_, g3_, sg_[2], sg_[3]); \
                acc_out = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl_, x0), wh_, x1); \
                sc_out = 1 + 2 * (int32_t)(((R)[i].scales[scl] >> sh) & 0xF); \
            } while (0)

            int32x4_t a0, a1, a2, a3;
            int32_t sc_arr[4];
            IQ3S_ROW(r0, a0, sc_arr[0]);
            IQ3S_ROW(r1, a1, sc_arr[1]);
            IQ3S_ROW(r2, a2, sc_arr[2]);
            IQ3S_ROW(r3, a3, sc_arr[3]);
            #undef IQ3S_ROW

            isum = vmlaq_s32(isum, neon_hsum4_s32(a0, a1, a2, a3), vld1q_s32(sc_arr));
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), dv);
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_q8_0_4row(
    int k,
    const q4_block_q8_0_t * restrict r0,
    const q4_block_q8_0_t * restrict r1,
    const q4_block_q8_0_t * restrict r2,
    const q4_block_q8_0_t * restrict r3,
    const q4_block_q8_0_t * restrict x,
    float out[4]) {
    const int nb = k / QK8_0;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const int8x16_t x0 = vld1q_s8(x[i].qs + 0);
        const int8x16_t x1 = vld1q_s8(x[i].qs + 16);
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(r0[i].qs), x0), vld1q_s8(r0[i].qs + 16), x1);
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(r1[i].qs), x0), vld1q_s8(r1[i].qs + 16), x1);
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(r2[i].qs), x0), vld1q_s8(r2[i].qs + 16), x1);
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(r3[i].qs), x0), vld1q_s8(r3[i].qs + 16), x1);
        float32x4_t dv = vmulq_n_f32(neon_load_4_fp16(r0[i].d, r1[i].d, r2[i].d, r3[i].d), q4_fp16_to_fp32(x[i].d));
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(neon_hsum4_s32(a0, a1, a2, a3)), dv);
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_q4_k_4row(
    int k,
    const q4_block_q4_k_t * restrict r0,
    const q4_block_q4_k_t * restrict r1,
    const q4_block_q4_k_t * restrict r2,
    const q4_block_q4_k_t * restrict r3,
    const q4_block_q8_k_t * restrict x,
    float out[4]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&r0[i + 2], 0, 1);
            __builtin_prefetch(&r1[i + 2], 0, 1);
            __builtin_prefetch(&r2[i + 2], 0, 1);
            __builtin_prefetch(&r3[i + 2], 0, 1);
        }
        const float xd = x[i].d;
        const float32x4_t dv  = vmulq_n_f32(neon_load_4_fp16(r0[i].d,    r1[i].d,    r2[i].d,    r3[i].d),    xd);
        const float32x4_t dmv = vmulq_n_f32(neon_load_4_fp16(r0[i].dmin, r1[i].dmin, r2[i].dmin, r3[i].dmin), xd);

        uint8_t s0[8], m0[8], s1[8], m1[8], s2[8], m2[8], s3[8], m3[8];
        unpack_k4_scales(r0[i].scales, s0, m0);
        unpack_k4_scales(r1[i].scales, s1, m1);
        unpack_k4_scales(r2[i].scales, s2, m2);
        unpack_k4_scales(r3[i].scales, s3, m3);

        const int8_t *q8 = x[i].qs;
        int32x4_t sum_i = vdupq_n_s32(0);
        int32x4_t sum_m = vdupq_n_s32(0);

        for (int j = 0; j < 4; j++) {
            const int8x16_t x0 = vld1q_s8(q8 +  0);
            const int8x16_t x1 = vld1q_s8(q8 + 16);
            const int8x16_t x2 = vld1q_s8(q8 + 32);
            const int8x16_t x3 = vld1q_s8(q8 + 48);
            q8 += 64;

            const int32_t bs_lo = (int32_t)x[i].bsums[4 * j + 0] + (int32_t)x[i].bsums[4 * j + 1];
            const int32_t bs_hi = (int32_t)x[i].bsums[4 * j + 2] + (int32_t)x[i].bsums[4 * j + 3];
            const int j2 = 2 * j;

            #define Q4K_ROW(R, al, ah) do { \
                uint8x16_t b0_ = vld1q_u8((R)[i].qs + 32 * j +  0); \
                uint8x16_t b1_ = vld1q_u8((R)[i].qs + 32 * j + 16); \
                al = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b0_, m4b)), x0), vreinterpretq_s8_u8(vandq_u8(b1_, m4b)), x1); \
                ah = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(b0_, 4)), x2), vreinterpretq_s8_u8(vshrq_n_u8(b1_, 4)), x3); \
            } while (0)

            int32x4_t a0l, a0h, a1l, a1h, a2l, a2h, a3l, a3h;
            Q4K_ROW(r0, a0l, a0h);
            Q4K_ROW(r1, a1l, a1h);
            Q4K_ROW(r2, a2l, a2h);
            Q4K_ROW(r3, a3l, a3h);
            #undef Q4K_ROW

            int32x4_t vsca = { (int32_t)s0[j2],     (int32_t)s1[j2],     (int32_t)s2[j2],     (int32_t)s3[j2]     };
            int32x4_t vscb = { (int32_t)s0[j2 + 1], (int32_t)s1[j2 + 1], (int32_t)s2[j2 + 1], (int32_t)s3[j2 + 1] };
            int32x4_t vma  = { (int32_t)m0[j2],     (int32_t)m1[j2],     (int32_t)m2[j2],     (int32_t)m3[j2]     };
            int32x4_t vmb  = { (int32_t)m0[j2 + 1], (int32_t)m1[j2 + 1], (int32_t)m2[j2 + 1], (int32_t)m3[j2 + 1] };

            sum_i = vmlaq_s32(sum_i, neon_hsum4_s32(a0l, a1l, a2l, a3l), vsca);
            sum_i = vmlaq_s32(sum_i, neon_hsum4_s32(a0h, a1h, a2h, a3h), vscb);
            sum_m = vmlaq_n_s32(sum_m, vma, bs_lo);
            sum_m = vmlaq_n_s32(sum_m, vmb, bs_hi);
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(sum_i), dv);
        sumf = vfmsq_f32(sumf, vcvtq_f32_s32(sum_m), dmv);
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_q5_k_4row(
    int k,
    const q4_block_q5_k_t * restrict r0,
    const q4_block_q5_k_t * restrict r1,
    const q4_block_q5_k_t * restrict r2,
    const q4_block_q5_k_t * restrict r3,
    const q4_block_q8_k_t * restrict x,
    float out[4]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const uint8x16_t v16 = vdupq_n_u8(16);
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&r0[i + 2], 0, 1);
            __builtin_prefetch(&r1[i + 2], 0, 1);
            __builtin_prefetch(&r2[i + 2], 0, 1);
            __builtin_prefetch(&r3[i + 2], 0, 1);
        }
        const float xd = x[i].d;
        const float32x4_t dv  = vmulq_n_f32(neon_load_4_fp16(r0[i].d,    r1[i].d,    r2[i].d,    r3[i].d),    xd);
        const float32x4_t dmv = vmulq_n_f32(neon_load_4_fp16(r0[i].dmin, r1[i].dmin, r2[i].dmin, r3[i].dmin), xd);

        uint8_t s0[8], m0[8], s1[8], m1[8], s2[8], m2[8], s3[8], m3[8];
        unpack_k4_scales(r0[i].scales, s0, m0);
        unpack_k4_scales(r1[i].scales, s1, m1);
        unpack_k4_scales(r2[i].scales, s2, m2);
        unpack_k4_scales(r3[i].scales, s3, m3);

        const int8_t *q8 = x[i].qs;
        int32x4_t sum_i = vdupq_n_s32(0);
        int32x4_t sum_m = vdupq_n_s32(0);

        uint8x16_t h00 = vld1q_u8(r0[i].qh), h01 = vld1q_u8(r0[i].qh + 16);
        uint8x16_t h10 = vld1q_u8(r1[i].qh), h11 = vld1q_u8(r1[i].qh + 16);
        uint8x16_t h20 = vld1q_u8(r2[i].qh), h21 = vld1q_u8(r2[i].qh + 16);
        uint8x16_t h30 = vld1q_u8(r3[i].qh), h31 = vld1q_u8(r3[i].qh + 16);

        for (int j = 0; j < 4; j++) {
            const int8x16_t x0 = vld1q_s8(q8 +  0);
            const int8x16_t x1 = vld1q_s8(q8 + 16);
            const int8x16_t x2 = vld1q_s8(q8 + 32);
            const int8x16_t x3 = vld1q_s8(q8 + 48);
            q8 += 64;

            const int32_t bs_lo = (int32_t)x[i].bsums[4 * j + 0] + (int32_t)x[i].bsums[4 * j + 1];
            const int32_t bs_hi = (int32_t)x[i].bsums[4 * j + 2] + (int32_t)x[i].bsums[4 * j + 3];
            const int j2 = 2 * j;

            /* Extract bit 0 into bit 4 (<<4 & 16) and bit 1 into bit 4 (<<3 & 16), then shift right by 2! */
            #define Q5K_ROW(R, H0, H1, al, ah) do { \
                uint8x16_t b0_ = vld1q_u8((R)[i].qs + 32 * j +  0); \
                uint8x16_t b1_ = vld1q_u8((R)[i].qs + 32 * j + 16); \
                int8x16_t l0_ = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b0_, m4b), vandq_u8(vshlq_n_u8(H0, 4), v16))); \
                int8x16_t l1_ = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b1_, m4b), vandq_u8(vshlq_n_u8(H1, 4), v16))); \
                int8x16_t k0_ = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b0_, 4), vandq_u8(vshlq_n_u8(H0, 3), v16))); \
                int8x16_t k1_ = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b1_, 4), vandq_u8(vshlq_n_u8(H1, 3), v16))); \
                H0 = vshrq_n_u8(H0, 2); \
                H1 = vshrq_n_u8(H1, 2); \
                al = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0_, x0), l1_, x1); \
                ah = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0_, x2), k1_, x3); \
            } while (0)

            int32x4_t a0l, a0h, a1l, a1h, a2l, a2h, a3l, a3h;
            Q5K_ROW(r0, h00, h01, a0l, a0h);
            Q5K_ROW(r1, h10, h11, a1l, a1h);
            Q5K_ROW(r2, h20, h21, a2l, a2h);
            Q5K_ROW(r3, h30, h31, a3l, a3h);
            #undef Q5K_ROW

            int32x4_t vsca = { (int32_t)s0[j2],     (int32_t)s1[j2],     (int32_t)s2[j2],     (int32_t)s3[j2]     };
            int32x4_t vscb = { (int32_t)s0[j2 + 1], (int32_t)s1[j2 + 1], (int32_t)s2[j2 + 1], (int32_t)s3[j2 + 1] };
            int32x4_t vma  = { (int32_t)m0[j2],     (int32_t)m1[j2],     (int32_t)m2[j2],     (int32_t)m3[j2]     };
            int32x4_t vmb  = { (int32_t)m0[j2 + 1], (int32_t)m1[j2 + 1], (int32_t)m2[j2 + 1], (int32_t)m3[j2 + 1] };

            sum_i = vmlaq_s32(sum_i, neon_hsum4_s32(a0l, a1l, a2l, a3l), vsca);
            sum_i = vmlaq_s32(sum_i, neon_hsum4_s32(a0h, a1h, a2h, a3h), vscb);
            sum_m = vmlaq_n_s32(sum_m, vma, bs_lo);
            sum_m = vmlaq_n_s32(sum_m, vmb, bs_hi);
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(sum_i), dv);
        sumf = vfmsq_f32(sumf, vcvtq_f32_s32(sum_m), dmv);
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_q6_k_4row(
    int k,
    const q4_block_q6_k_t * restrict r0,
    const q4_block_q6_k_t * restrict r1,
    const q4_block_q6_k_t * restrict r2,
    const q4_block_q6_k_t * restrict r3,
    const q4_block_q8_k_t * restrict x,
    float out[4]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const uint8x16_t m2b = vdupq_n_u8(0x03);
    const int8x16_t sub32 = vdupq_n_s8(32);
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&r0[i + 2], 0, 1);
            __builtin_prefetch(&r1[i + 2], 0, 1);
            __builtin_prefetch(&r2[i + 2], 0, 1);
            __builtin_prefetch(&r3[i + 2], 0, 1);
        }
        const float32x4_t dv = vmulq_n_f32(neon_load_4_fp16(r0[i].d, r1[i].d, r2[i].d, r3[i].d), x[i].d);
        const int8_t *q8 = x[i].qs;
        int32x4_t isum = vdupq_n_s32(0);

        for (int n = 0; n < 2; n++) {
            const int qlo = n * 64, qho = n * 32, sco = n * 8;
            const int8_t *sc0 = r0[i].scales + sco;
            const int8_t *sc1 = r1[i].scales + sco;
            const int8_t *sc2 = r2[i].scales + sco;
            const int8_t *sc3 = r3[i].scales + sco;
            for (int is = 0; is < 2; is++) {
                const int off = is * 16;
                const int8x16_t x1 = vld1q_s8(q8 +  0 + off);
                const int8x16_t x2 = vld1q_s8(q8 + 32 + off);
                const int8x16_t x3 = vld1q_s8(q8 + 64 + off);
                const int8x16_t x4 = vld1q_s8(q8 + 96 + off);

                #define Q6K_ROW(R, a1_, a2_, a3_, a4_) do { \
                    uint8x16_t ql0_ = vld1q_u8((R)[i].ql + qlo + off); \
                    uint8x16_t ql1_ = vld1q_u8((R)[i].ql + qlo + 32 + off); \
                    uint8x16_t qhv_ = vld1q_u8((R)[i].qh + qho + off); \
                    int8x16_t q1_ = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0_, m4b), vshlq_n_u8(vandq_u8(qhv_, m2b), 4))), sub32); \
                    int8x16_t q2_ = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1_, m4b), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv_, 2), m2b), 4))), sub32); \
                    int8x16_t q3_ = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0_, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv_, 4), m2b), 4))), sub32); \
                    int8x16_t q4_ = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1_, 4), vshlq_n_u8(vshrq_n_u8(qhv_, 6), 4))), sub32); \
                    a1_ = vdotq_s32(vdupq_n_s32(0), q1_, x1); \
                    a2_ = vdotq_s32(vdupq_n_s32(0), q2_, x2); \
                    a3_ = vdotq_s32(vdupq_n_s32(0), q3_, x3); \
                    a4_ = vdotq_s32(vdupq_n_s32(0), q4_, x4); \
                } while (0)

                int32x4_t a01,a02,a03,a04, a11,a12,a13,a14, a21,a22,a23,a24, a31,a32,a33,a34;
                Q6K_ROW(r0, a01, a02, a03, a04);
                Q6K_ROW(r1, a11, a12, a13, a14);
                Q6K_ROW(r2, a21, a22, a23, a24);
                Q6K_ROW(r3, a31, a32, a33, a34);
                #undef Q6K_ROW

                int32x4_t vs0 = { sc0[is+0], sc1[is+0], sc2[is+0], sc3[is+0] };
                int32x4_t vs2 = { sc0[is+2], sc1[is+2], sc2[is+2], sc3[is+2] };
                int32x4_t vs4 = { sc0[is+4], sc1[is+4], sc2[is+4], sc3[is+4] };
                int32x4_t vs6 = { sc0[is+6], sc1[is+6], sc2[is+6], sc3[is+6] };

                isum = vmlaq_s32(isum, neon_hsum4_s32(a01, a11, a21, a31), vs0);
                isum = vmlaq_s32(isum, neon_hsum4_s32(a02, a12, a22, a32), vs2);
                isum = vmlaq_s32(isum, neon_hsum4_s32(a03, a13, a23, a33), vs4);
                isum = vmlaq_s32(isum, neon_hsum4_s32(a04, a14, a24, a34), vs6);
            }
            q8 += 128;
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), dv);
    }
    vst1q_f32(out, sumf);
}

/* 4-row NEON F32 x F32 dot product (reuses x in registers across 4 rows — accelerates MoE router!) */
static inline void vec_dot_f32_4row(
    int k,
    const float * restrict r0,
    const float * restrict r1,
    const float * restrict r2,
    const float * restrict r3,
    const float * restrict x,
    float out[4]) {
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f);
    float32x4_t b1 = vdupq_n_f32(0.0f);
    float32x4_t b2 = vdupq_n_f32(0.0f);
    float32x4_t b3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 7 < k; i += 8) {
        float32x4_t x0 = vld1q_f32(x + i + 0);
        float32x4_t x1 = vld1q_f32(x + i + 4);
        a0 = vfmaq_f32(a0, vld1q_f32(r0 + i + 0), x0);
        a1 = vfmaq_f32(a1, vld1q_f32(r1 + i + 0), x0);
        a2 = vfmaq_f32(a2, vld1q_f32(r2 + i + 0), x0);
        a3 = vfmaq_f32(a3, vld1q_f32(r3 + i + 0), x0);
        b0 = vfmaq_f32(b0, vld1q_f32(r0 + i + 4), x1);
        b1 = vfmaq_f32(b1, vld1q_f32(r1 + i + 4), x1);
        b2 = vfmaq_f32(b2, vld1q_f32(r2 + i + 4), x1);
        b3 = vfmaq_f32(b3, vld1q_f32(r3 + i + 4), x1);
    }
    a0 = vaddq_f32(a0, b0);
    a1 = vaddq_f32(a1, b1);
    a2 = vaddq_f32(a2, b2);
    a3 = vaddq_f32(a3, b3);
    float32x4_t s01 = vpaddq_f32(a0, a1);
    float32x4_t s23 = vpaddq_f32(a2, a3);
    float32x4_t sum = vpaddq_f32(s01, s23);
    vst1q_f32(out, sum);
    for (; i < k; i++) {
        float xv = x[i];
        out[0] += r0[i] * xv;
        out[1] += r1[i] * xv;
        out[2] += r2[i] * xv;
        out[3] += r3[i] * xv;
    }
}

/* Dispatch 4 arbitrary row pointers of any quantized dtype into out[4] */
static inline void vec_dot_4row_dispatch(
    q4_dtype_t dtype, int K,
    const void *p0, const void *p1, const void *p2, const void *p3,
    const float *x_f32, const q4_block_q8_0_t *x_q8_0, const q4_block_q8_k_t *x_q8_k,
    float out[4]) {
    switch (dtype) {
        case Q4_DTYPE_IQ2_XXS:
            vec_dot_iq2_xxs_4row(K, (const q4_block_iq2_xxs_t *)p0, (const q4_block_iq2_xxs_t *)p1,
                                    (const q4_block_iq2_xxs_t *)p2, (const q4_block_iq2_xxs_t *)p3, x_q8_k, out);
            return;
        case Q4_DTYPE_IQ2_XS:
            vec_dot_iq2_xs_4row(K, (const q4_block_iq2_xs_t *)p0, (const q4_block_iq2_xs_t *)p1,
                                   (const q4_block_iq2_xs_t *)p2, (const q4_block_iq2_xs_t *)p3, x_q8_k, out);
            return;
        case Q4_DTYPE_IQ2_S:
            vec_dot_iq2_s_4row(K, (const q4_block_iq2_s_t *)p0, (const q4_block_iq2_s_t *)p1,
                                  (const q4_block_iq2_s_t *)p2, (const q4_block_iq2_s_t *)p3, x_q8_k, out);
            return;
        case Q4_DTYPE_IQ3_XXS:
            vec_dot_iq3_xxs_4row(K, (const q4_block_iq3_xxs_t *)p0, (const q4_block_iq3_xxs_t *)p1,
                                    (const q4_block_iq3_xxs_t *)p2, (const q4_block_iq3_xxs_t *)p3, x_q8_k, out);
            return;
        case Q4_DTYPE_IQ3_S:
            vec_dot_iq3_s_4row(K, (const q4_block_iq3_s_t *)p0, (const q4_block_iq3_s_t *)p1,
                                  (const q4_block_iq3_s_t *)p2, (const q4_block_iq3_s_t *)p3, x_q8_k, out);
            return;
        case Q4_DTYPE_Q8_0:
            vec_dot_q8_0_4row(K, (const q4_block_q8_0_t *)p0, (const q4_block_q8_0_t *)p1,
                                 (const q4_block_q8_0_t *)p2, (const q4_block_q8_0_t *)p3, x_q8_0, out);
            return;
        case Q4_DTYPE_Q4_K:
            vec_dot_q4_k_4row(K, (const q4_block_q4_k_t *)p0, (const q4_block_q4_k_t *)p1,
                                 (const q4_block_q4_k_t *)p2, (const q4_block_q4_k_t *)p3, x_q8_k, out);
            return;
        case Q4_DTYPE_Q5_K:
            vec_dot_q5_k_4row(K, (const q4_block_q5_k_t *)p0, (const q4_block_q5_k_t *)p1,
                                 (const q4_block_q5_k_t *)p2, (const q4_block_q5_k_t *)p3, x_q8_k, out);
            return;
        case Q4_DTYPE_Q6_K:
            vec_dot_q6_k_4row(K, (const q4_block_q6_k_t *)p0, (const q4_block_q6_k_t *)p1,
                                 (const q4_block_q6_k_t *)p2, (const q4_block_q6_k_t *)p3, x_q8_k, out);
            return;
        case Q4_DTYPE_IQ4_NL:
            out[0] = q4_vec_dot_iq4_nl(K, (const q4_block_iq4_nl_t *)p0, x_q8_0);
            out[1] = q4_vec_dot_iq4_nl(K, (const q4_block_iq4_nl_t *)p1, x_q8_0);
            out[2] = q4_vec_dot_iq4_nl(K, (const q4_block_iq4_nl_t *)p2, x_q8_0);
            out[3] = q4_vec_dot_iq4_nl(K, (const q4_block_iq4_nl_t *)p3, x_q8_0);
            return;
        case Q4_DTYPE_BF16:
            out[0] = q4_vec_dot_bf16(K, (const uint16_t *)p0, x_f32);
            out[1] = q4_vec_dot_bf16(K, (const uint16_t *)p1, x_f32);
            out[2] = q4_vec_dot_bf16(K, (const uint16_t *)p2, x_f32);
            out[3] = q4_vec_dot_bf16(K, (const uint16_t *)p3, x_f32);
            return;
        case Q4_DTYPE_F16:
            out[0] = q4_vec_dot_f16(K, (const uint16_t *)p0, x_f32);
            out[1] = q4_vec_dot_f16(K, (const uint16_t *)p1, x_f32);
            out[2] = q4_vec_dot_f16(K, (const uint16_t *)p2, x_f32);
            out[3] = q4_vec_dot_f16(K, (const uint16_t *)p3, x_f32);
            return;
        case Q4_DTYPE_F32:
            vec_dot_f32_4row(K, (const float *)p0, (const float *)p1,
                                (const float *)p2, (const float *)p3, x_f32, out);
            return;
        default:
            out[0] = out[1] = out[2] = out[3] = 0.0f;
            return;
    }
}

/* IQ2_XXS x Q8_K using NEON vdotq_s32 (core MoE routed expert kernel!) */
float q4_vec_dot_iq2_xxs(int k, const q4_block_iq2_xxs_t * restrict w, const q4_block_q8_k_t * restrict x) {
    const int nb = k / QK_K;
    float sumf = 0.0f;
    uint32_t aux32[2];
    const uint8_t *aux8 = (const uint8_t *)aux32;

    for (int i = 0; i < nb; i++) {
        const float d = q4_fp16_to_fp32(w[i].d) * x[i].d * 0.25f;
        const int8_t *xq = x[i].qs;
        int32_t isum = 0;

        for (int ib32 = 0; ib32 < 8; ib32++) {
            memcpy(aux32, w[i].qs + 4 * ib32, 8);
            const int32_t sc = 1 + 2 * (int32_t)(aux32[1] >> 28); /* 2 * (0.5 + sc4) */

            uint8_t s0 = q4_ksigns_iq2xs[(aux32[1] >>  0) & 127];
            uint8_t s1 = q4_ksigns_iq2xs[(aux32[1] >>  7) & 127];
            uint8_t s2 = q4_ksigns_iq2xs[(aux32[1] >> 14) & 127];
            uint8_t s3 = q4_ksigns_iq2xs[(aux32[1] >> 21) & 127];

            int8x16_t w0 = neon_apply_signs16(q4_iq2xxs_grid[aux8[0]], q4_iq2xxs_grid[aux8[1]], s0, s1);
            int8x16_t w1 = neon_apply_signs16(q4_iq2xxs_grid[aux8[2]], q4_iq2xxs_grid[aux8[3]], s2, s3);

            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, w0, vld1q_s8(xq + 0));
            acc = vdotq_s32(acc, w1, vld1q_s8(xq + 16));
            isum += sc * vaddvq_s32(acc);
            xq += 32;
        }
        sumf += d * 0.5f * (float)isum;
    }
    return sumf;
}

/* IQ2_XS x Q8_K using NEON vdotq_s32 */
float q4_vec_dot_iq2_xs(int k, const q4_block_iq2_xs_t * restrict w, const q4_block_q8_k_t * restrict x) {
    const int nb = k / QK_K;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = q4_fp16_to_fp32(w[i].d) * x[i].d * 0.125f;
        const int8_t *xq = x[i].qs;
        int32_t isum = 0;

        for (int ib32 = 0; ib32 < 8; ib32++) {
            const uint16_t *qs = w[i].qs + 4 * ib32;
            const int32_t sc0 = 1 + 2 * (int32_t)(w[i].scales[ib32] & 0xF);
            const int32_t sc1 = 1 + 2 * (int32_t)(w[i].scales[ib32] >>  4);

            int8x16_t w0 = neon_apply_signs16(
                q4_iq2xs_grid[qs[0] & 511], q4_iq2xs_grid[qs[1] & 511],
                q4_ksigns_iq2xs[qs[0] >> 9], q4_ksigns_iq2xs[qs[1] >> 9]);
            int8x16_t w1 = neon_apply_signs16(
                q4_iq2xs_grid[qs[2] & 511], q4_iq2xs_grid[qs[3] & 511],
                q4_ksigns_iq2xs[qs[2] >> 9], q4_ksigns_iq2xs[qs[3] >> 9]);

            int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xq + 0));
            int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(xq + 16));
            isum += sc0 * vaddvq_s32(a0) + sc1 * vaddvq_s32(a1);
            xq += 32;
        }
        sumf += d * (float)isum;
    }
    return sumf;
}

/* IQ2_S x Q8_K using NEON vdotq_s32 */
float q4_vec_dot_iq2_s(int k, const q4_block_iq2_s_t * restrict w, const q4_block_q8_k_t * restrict x) {
    const int nb = k / QK_K;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = q4_fp16_to_fp32(w[i].d) * x[i].d * 0.125f;
        const uint8_t *qs = w[i].qs;
        const uint8_t *qh = w[i].qh;
        const uint8_t *signs = qs + QK_K / 8;
        const int8_t *xq = x[i].qs;
        int32_t isum = 0;

        for (int ib32 = 0; ib32 < 8; ib32++) {
            const int32_t sc0 = 1 + 2 * (int32_t)(w[i].scales[ib32] & 0xF);
            const int32_t sc1 = 1 + 2 * (int32_t)(w[i].scales[ib32] >>  4);
            const uint32_t qhb = qh[ib32];

            uint32_t i0 = qs[0] | ((qhb << 8) & 0x300u);
            uint32_t i1 = qs[1] | ((qhb << 6) & 0x300u);
            uint32_t i2 = qs[2] | ((qhb << 4) & 0x300u);
            uint32_t i3 = qs[3] | ((qhb << 2) & 0x300u);

            int8x16_t w0 = neon_apply_signs16(q4_iq2s_grid[i0], q4_iq2s_grid[i1], signs[0], signs[1]);
            int8x16_t w1 = neon_apply_signs16(q4_iq2s_grid[i2], q4_iq2s_grid[i3], signs[2], signs[3]);

            int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xq + 0));
            int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(xq + 16));
            isum += sc0 * vaddvq_s32(a0) + sc1 * vaddvq_s32(a1);
            qs += 4;
            signs += 4;
            xq += 32;
        }
        sumf += d * (float)isum;
    }
    return sumf;
}

/* IQ3_XXS x Q8_K using NEON vdotq_s32 */
float q4_vec_dot_iq3_xxs(int k, const q4_block_iq3_xxs_t * restrict w, const q4_block_q8_k_t * restrict x) {
    const int nb = k / QK_K;
    float sumf = 0.0f;
    uint32_t aux32;

    for (int i = 0; i < nb; i++) {
        const float d = q4_fp16_to_fp32(w[i].d) * x[i].d * 0.25f;
        const uint8_t *qs = w[i].qs;
        const uint8_t *scales_and_signs = qs + QK_K / 4;
        const int8_t *xq = x[i].qs;
        int32_t isum = 0;

        for (int ib32 = 0; ib32 < 8; ib32++) {
            memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
            const int32_t sc = 1 + 2 * (int32_t)(aux32 >> 28);

            uint64_t g0 = (uint64_t)q4_iq3xxs_grid[qs[0]] | ((uint64_t)q4_iq3xxs_grid[qs[1]] << 32);
            uint64_t g1 = (uint64_t)q4_iq3xxs_grid[qs[2]] | ((uint64_t)q4_iq3xxs_grid[qs[3]] << 32);
            uint64_t g2 = (uint64_t)q4_iq3xxs_grid[qs[4]] | ((uint64_t)q4_iq3xxs_grid[qs[5]] << 32);
            uint64_t g3 = (uint64_t)q4_iq3xxs_grid[qs[6]] | ((uint64_t)q4_iq3xxs_grid[qs[7]] << 32);

            uint8_t s0 = q4_ksigns_iq2xs[(aux32 >>  0) & 127];
            uint8_t s1 = q4_ksigns_iq2xs[(aux32 >>  7) & 127];
            uint8_t s2 = q4_ksigns_iq2xs[(aux32 >> 14) & 127];
            uint8_t s3 = q4_ksigns_iq2xs[(aux32 >> 21) & 127];

            int8x16_t w0 = neon_apply_signs16(g0, g1, s0, s1);
            int8x16_t w1 = neon_apply_signs16(g2, g3, s2, s3);

            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, w0, vld1q_s8(xq + 0));
            acc = vdotq_s32(acc, w1, vld1q_s8(xq + 16));
            isum += sc * vaddvq_s32(acc);
            qs += 8;
            xq += 32;
        }
        sumf += d * (float)isum;
    }
    return sumf;
}

/* IQ3_S x Q8_K using NEON vdotq_s32 (grid magnitudes 1..15, scale = 1 + 2*nibble per 32-elem sub-block) */
float q4_vec_dot_iq3_s(int k, const q4_block_iq3_s_t * restrict w, const q4_block_q8_k_t * restrict x) {
    const int nb = k / QK_K;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = q4_fp16_to_fp32(w[i].d) * x[i].d;
        const uint8_t *qs = w[i].qs;
        const uint8_t *qh = w[i].qh;
        const uint8_t *signs = w[i].signs;
        const int8_t *xq = x[i].qs;
        int32_t isum = 0;

        for (int ib32 = 0; ib32 < 8; ib32++) {
            const int32_t sc = 1 + 2 * (int32_t)((w[i].scales[ib32 >> 1] >> (4 * (ib32 & 1))) & 0xF);
            const uint32_t qhb = qh[ib32];

            uint64_t g0 = (uint64_t)q4_iq3s_grid[qs[0] | ((qhb << 8) & 256u)] | ((uint64_t)q4_iq3s_grid[qs[1] | ((qhb << 7) & 256u)] << 32);
            uint64_t g1 = (uint64_t)q4_iq3s_grid[qs[2] | ((qhb << 6) & 256u)] | ((uint64_t)q4_iq3s_grid[qs[3] | ((qhb << 5) & 256u)] << 32);
            uint64_t g2 = (uint64_t)q4_iq3s_grid[qs[4] | ((qhb << 4) & 256u)] | ((uint64_t)q4_iq3s_grid[qs[5] | ((qhb << 3) & 256u)] << 32);
            uint64_t g3 = (uint64_t)q4_iq3s_grid[qs[6] | ((qhb << 2) & 256u)] | ((uint64_t)q4_iq3s_grid[qs[7] | ((qhb << 1) & 256u)] << 32);

            int8x16_t w0 = neon_apply_signs16(g0, g1, signs[0], signs[1]);
            int8x16_t w1 = neon_apply_signs16(g2, g3, signs[2], signs[3]);

            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, w0, vld1q_s8(xq + 0));
            acc = vdotq_s32(acc, w1, vld1q_s8(xq + 16));
            isum += sc * vaddvq_s32(acc);
            qs += 8;
            signs += 4;
            xq += 32;
        }
        sumf += d * (float)isum;
    }
    return sumf;
}

/* Q8_0 x Q8_0 using NEON vdotq_s32 */
float q4_vec_dot_q8_0(int k, const q4_block_q8_0_t * restrict w, const q4_block_q8_0_t * restrict x) {
    const int nb = k / QK8_0;
    float32x4_t acc_f = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 1 < nb; i += 2) {
        int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[i].qs +  0), vld1q_s8(x[i].qs +  0));
        a0           = vdotq_s32(a0,             vld1q_s8(w[i].qs + 16), vld1q_s8(x[i].qs + 16));
        int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[i+1].qs +  0), vld1q_s8(x[i+1].qs +  0));
        a1           = vdotq_s32(a1,             vld1q_s8(w[i+1].qs + 16), vld1q_s8(x[i+1].qs + 16));
        float s0 = q4_fp16_to_fp32(w[i].d)   * q4_fp16_to_fp32(x[i].d);
        float s1 = q4_fp16_to_fp32(w[i+1].d) * q4_fp16_to_fp32(x[i+1].d);
        acc_f = vmlaq_n_f32(acc_f, vcvtq_f32_s32(a0), s0);
        acc_f = vmlaq_n_f32(acc_f, vcvtq_f32_s32(a1), s1);
    }
    float sumf = vaddvq_f32(acc_f);
    for (; i < nb; i++) {
        int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[i].qs +  0), vld1q_s8(x[i].qs +  0));
        a0           = vdotq_s32(a0,             vld1q_s8(w[i].qs + 16), vld1q_s8(x[i].qs + 16));
        sumf += q4_fp16_to_fp32(w[i].d) * q4_fp16_to_fp32(x[i].d) * (float)vaddvq_s32(a0);
    }
    return sumf;
}

/* Q8_0 x Q8_0 batched 2x2 tile using ARMv8.6 I8MM vmmlaq_s32 (with M1 NEON SDOT fallback) */
void q4_vec_dot_q8_0_2x2_i8mm(
    int k,
    const q4_block_q8_0_t * restrict w0, const q4_block_q8_0_t * restrict w1,
    const q4_block_q8_0_t * restrict x0, const q4_block_q8_0_t * restrict x1,
    float out[2][2]) {
#ifdef __ARM_FEATURE_MATMUL_INT8
    const int nb = k / QK8_0;
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;

    for (int i = 0; i < nb; i++) {
        int32x4_t acc = vdupq_n_s32(0);
        /* Process 32 elements in 4 steps of 8 via SMMLA (2x8 * 8x2 -> 2x2) */
        for (int j = 0; j < 32; j += 8) {
            int8x16_t wm = vcombine_s8(vld1_s8(w0[i].qs + j), vld1_s8(w1[i].qs + j));
            int8x16_t xm = vcombine_s8(vld1_s8(x0[i].qs + j), vld1_s8(x1[i].qs + j));
            acc = vmmlaq_s32(acc, wm, xm);
        }
        float dw0 = q4_fp16_to_fp32(w0[i].d), dw1 = q4_fp16_to_fp32(w1[i].d);
        float dx0 = q4_fp16_to_fp32(x0[i].d), dx1 = q4_fp16_to_fp32(x1[i].d);
        s00 += dw0 * dx0 * (float)vgetq_lane_s32(acc, 0);
        s01 += dw0 * dx1 * (float)vgetq_lane_s32(acc, 1);
        s10 += dw1 * dx0 * (float)vgetq_lane_s32(acc, 2);
        s11 += dw1 * dx1 * (float)vgetq_lane_s32(acc, 3);
    }
    out[0][0] = s00; out[0][1] = s01;
    out[1][0] = s10; out[1][1] = s11;
#else
    out[0][0] = q4_vec_dot_q8_0(k, w0, x0);
    out[0][1] = q4_vec_dot_q8_0(k, w0, x1);
    out[1][0] = q4_vec_dot_q8_0(k, w1, x0);
    out[1][1] = q4_vec_dot_q8_0(k, w1, x1);
#endif
}

/* IQ4_NL x Q8_0 using NEON vqtbl1q_s8 + vdotq_s32 */
float q4_vec_dot_iq4_nl(int k, const q4_block_iq4_nl_t * restrict w, const q4_block_q8_0_t * restrict x) {
    const int nb = k / QK4_NL;
    const int8x16_t lut = vld1q_s8(q4_kvalues_iq4nl);
    const uint8x16_t low_mask = vdupq_n_u8(0x0F);
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        uint8x16_t raw = vld1q_u8(w[i].qs);
        int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(raw, low_mask));
        int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x[i].qs +  0));
        acc           = vdotq_s32(acc,            w1, vld1q_s8(x[i].qs + 16));
        sumf += q4_fp16_to_fp32(w[i].d) * q4_fp16_to_fp32(x[i].d) * (float)vaddvq_s32(acc);
    }
    return sumf;
}

/* Q4_K x Q8_K using NEON vdotq_s32 */
float q4_vec_dot_q4_k(int k, const q4_block_q4_k_t * restrict w, const q4_block_q8_k_t * restrict x) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = q4_fp16_to_fp32(w[i].d) * x[i].d;
        const float dmin = q4_fp16_to_fp32(w[i].dmin) * x[i].d;
        const uint8_t *q4 = w[i].qs;
        const int8_t  *q8 = x[i].qs;
        int32_t sum_i = 0;
        int32_t sum_m = 0;
        uint8_t sc1, m1, sc2, m2;

        for (int j = 0; j < 4; j++) {
            get_scale_min_k4(2 * j + 0, w[i].scales, &sc1, &m1);
            get_scale_min_k4(2 * j + 1, w[i].scales, &sc2, &m2);

            uint8x16_t b0 = vld1q_u8(q4 +  0);
            uint8x16_t b1 = vld1q_u8(q4 + 16);

            int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(b0, m4b));
            int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(b1, m4b));
            int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
            int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));

            int32x4_t a_lo = vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(q8 +  0));
            a_lo           = vdotq_s32(a_lo,           lo1, vld1q_s8(q8 + 16));
            int32x4_t a_hi = vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(q8 + 32));
            a_hi           = vdotq_s32(a_hi,           hi1, vld1q_s8(q8 + 48));

            sum_i += (int32_t)sc1 * vaddvq_s32(a_lo) + (int32_t)sc2 * vaddvq_s32(a_hi);
            sum_m += (int32_t)m1 * (x[i].bsums[4 * j + 0] + x[i].bsums[4 * j + 1])
                   + (int32_t)m2 * (x[i].bsums[4 * j + 2] + x[i].bsums[4 * j + 3]);

            q4 += 32;
            q8 += 64;
        }
        sumf += d * (float)sum_i - dmin * (float)sum_m;
    }
    return sumf;
}

/* Q5_K x Q8_K using NEON vdotq_s32 */
float q4_vec_dot_q5_k(int k, const q4_block_q5_k_t * restrict w, const q4_block_q8_k_t * restrict x) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = q4_fp16_to_fp32(w[i].d) * x[i].d;
        const float dmin = q4_fp16_to_fp32(w[i].dmin) * x[i].d;
        const uint8_t *ql = w[i].qs;
        const uint8_t *qh = w[i].qh;
        const int8_t  *q8 = x[i].qs;
        int32_t sum_i = 0;
        int32_t sum_m = 0;
        uint8_t sc1, m1, sc2, m2;

        uint8x16_t h0 = vld1q_u8(qh +  0);
        uint8x16_t h1 = vld1q_u8(qh + 16);
        uint8_t u1 = 1, u2 = 2;

        for (int j = 0; j < 4; j++) {
            get_scale_min_k4(2 * j + 0, w[i].scales, &sc1, &m1);
            get_scale_min_k4(2 * j + 1, w[i].scales, &sc2, &m2);

            uint8x16_t b0 = vld1q_u8(ql +  0);
            uint8x16_t b1 = vld1q_u8(ql + 16);

            uint8x16_t hm1 = vdupq_n_u8(u1);
            uint8x16_t hm2 = vdupq_n_u8(u2);
            uint8x16_t hb_lo0 = vandq_u8(vtstq_u8(h0, hm1), vdupq_n_u8(16));
            uint8x16_t hb_lo1 = vandq_u8(vtstq_u8(h1, hm1), vdupq_n_u8(16));
            uint8x16_t hb_hi0 = vandq_u8(vtstq_u8(h0, hm2), vdupq_n_u8(16));
            uint8x16_t hb_hi1 = vandq_u8(vtstq_u8(h1, hm2), vdupq_n_u8(16));

            int8x16_t lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b0, m4b), hb_lo0));
            int8x16_t lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b1, m4b), hb_lo1));
            int8x16_t hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b0, 4), hb_hi0));
            int8x16_t hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b1, 4), hb_hi1));

            int32x4_t a_lo = vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(q8 +  0));
            a_lo           = vdotq_s32(a_lo,           lo1, vld1q_s8(q8 + 16));
            int32x4_t a_hi = vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(q8 + 32));
            a_hi           = vdotq_s32(a_hi,           hi1, vld1q_s8(q8 + 48));

            sum_i += (int32_t)sc1 * vaddvq_s32(a_lo) + (int32_t)sc2 * vaddvq_s32(a_hi);
            sum_m += (int32_t)m1 * (x[i].bsums[4 * j + 0] + x[i].bsums[4 * j + 1])
                   + (int32_t)m2 * (x[i].bsums[4 * j + 2] + x[i].bsums[4 * j + 3]);

            ql += 32;
            q8 += 64;
            u1 <<= 2;
            u2 <<= 2;
        }
        sumf += d * (float)sum_i - dmin * (float)sum_m;
    }
    return sumf;
}

/* Q6_K x Q8_K using NEON vdotq_s32 */
float q4_vec_dot_q6_k(int k, const q4_block_q6_k_t * restrict w, const q4_block_q8_k_t * restrict x) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const uint8x16_t m2b = vdupq_n_u8(0x03);
    const int8x16_t  sub32 = vdupq_n_s8(32);
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = q4_fp16_to_fp32(w[i].d) * x[i].d;
        const uint8_t *ql = w[i].ql;
        const uint8_t *qh = w[i].qh;
        const int8_t  *sc = w[i].scales;
        const int8_t  *q8 = x[i].qs;
        int32_t isum = 0;

        for (int n = 0; n < 2; n++) {
            for (int is = 0; is < 2; is++) {
                int off = is * 16;
                uint8x16_t ql0 = vld1q_u8(ql + off);
                uint8x16_t ql1 = vld1q_u8(ql + 32 + off);
                uint8x16_t qhv = vld1q_u8(qh + off);

                int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4b), vshlq_n_u8(vandq_u8(qhv, m2b), 4))), sub32);
                int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4b), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m2b), 4))), sub32);
                int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m2b), 4))), sub32);
                int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), sub32);

                isum += (int32_t)sc[is + 0] * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(q8 +  0 + off)));
                isum += (int32_t)sc[is + 2] * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(q8 + 32 + off)));
                isum += (int32_t)sc[is + 4] * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(q8 + 64 + off)));
                isum += (int32_t)sc[is + 6] * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(q8 + 96 + off)));
            }
            ql += 64; qh += 32; sc += 8; q8 += 128;
        }
        sumf += d * (float)isum;
    }
    return sumf;
}

/* BF16 x F32 using NEON vfmaq_f32 */
float q4_vec_dot_bf16(int k, const uint16_t * restrict w, const float * restrict x) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 7 < k; i += 8) {
        uint16x8_t b = vld1q_u16(w + i);
        float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
        float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16));
        acc0 = vfmaq_f32(acc0, f0, vld1q_f32(x + i + 0));
        acc1 = vfmaq_f32(acc1, f1, vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < k; i++) sum += q4_bf16_to_fp32(w[i]) * x[i];
    return sum;
}

/* F16 x F32 using NEON vcvt_f32_f16 + vfmaq_f32 */
float q4_vec_dot_f16(int k, const uint16_t * restrict w, const float * restrict x) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 7 < k; i += 8) {
        float16x8_t h = vld1q_f16((const __fp16 *)(w + i));
        acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(h)),  vld1q_f32(x + i + 0));
        acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(h)), vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < k; i++) sum += q4_fp16_to_fp32(w[i]) * x[i];
    return sum;
}

/* F32 x F32 using NEON vfmaq_f32 */
float q4_vec_dot_f32(int k, const float * restrict w, const float * restrict x) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 7 < k; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(w + i + 0), vld1q_f32(x + i + 0));
        acc1 = vfmaq_f32(acc1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < k; i++) sum += w[i] * x[i];
    return sum;
}

/* ----------------------------------------------------------------------------
 * Parallel Matrix-Vector Dispatch (Static for <=4 P-Cores, Dynamic Work-Stealing for >4 Hybrid Cores)
 * ---------------------------------------------------------------------------- */

typedef struct {
    q4_dtype_t             dtype;
    const uint8_t         *W;
    const float           *x_f32;
    const q4_block_q8_0_t *x_q8_0;
    const q4_block_q8_k_t *x_q8_k;
    float                 *y;
    int                    N;
    int                    K;
    int                    chunk_rows;
    size_t                 row_bytes;
    _Alignas(128) atomic_int next_row;
} q4_mv_ctx_t;

static inline void mv_run_range(const q4_mv_ctx_t *c, int r0, int r1) {
    const int K = c->K;
    const size_t rb = c->row_bytes;
    const uint8_t *wp = c->W + (size_t)r0 * rb;
    float *yp = c->y;

    int r = r0;
    for (; r + 3 < r1; r += 4, wp += 4 * rb) {
        vec_dot_4row_dispatch(
            c->dtype, K,
            wp, wp + rb, wp + 2 * rb, wp + 3 * rb,
            c->x_f32, c->x_q8_0, c->x_q8_k,
            yp + r);
    }
    /* Tail (< 4 remaining rows) */
    for (; r < r1; r++, wp += rb) {
        switch (c->dtype) {
            case Q4_DTYPE_IQ2_XXS: yp[r] = q4_vec_dot_iq2_xxs(K, (const q4_block_iq2_xxs_t *)wp, c->x_q8_k); break;
            case Q4_DTYPE_IQ2_XS:  yp[r] = q4_vec_dot_iq2_xs(K,  (const q4_block_iq2_xs_t *)wp,  c->x_q8_k); break;
            case Q4_DTYPE_IQ2_S:   yp[r] = q4_vec_dot_iq2_s(K,   (const q4_block_iq2_s_t *)wp,   c->x_q8_k); break;
            case Q4_DTYPE_IQ3_XXS: yp[r] = q4_vec_dot_iq3_xxs(K, (const q4_block_iq3_xxs_t *)wp, c->x_q8_k); break;
            case Q4_DTYPE_IQ3_S:   yp[r] = q4_vec_dot_iq3_s(K,   (const q4_block_iq3_s_t *)wp,   c->x_q8_k); break;
            case Q4_DTYPE_Q8_0:    yp[r] = q4_vec_dot_q8_0(K,    (const q4_block_q8_0_t *)wp,    c->x_q8_0); break;
            case Q4_DTYPE_Q4_K:    yp[r] = q4_vec_dot_q4_k(K,    (const q4_block_q4_k_t *)wp,    c->x_q8_k); break;
            case Q4_DTYPE_Q5_K:    yp[r] = q4_vec_dot_q5_k(K,    (const q4_block_q5_k_t *)wp,    c->x_q8_k); break;
            case Q4_DTYPE_Q6_K:    yp[r] = q4_vec_dot_q6_k(K,    (const q4_block_q6_k_t *)wp,    c->x_q8_k); break;
            case Q4_DTYPE_IQ4_NL:  yp[r] = q4_vec_dot_iq4_nl(K,  (const q4_block_iq4_nl_t *)wp,  c->x_q8_0); break;
            case Q4_DTYPE_BF16:    yp[r] = q4_vec_dot_bf16(K,    (const uint16_t *)wp,           c->x_f32);  break;
            case Q4_DTYPE_F16:     yp[r] = q4_vec_dot_f16(K,     (const uint16_t *)wp,           c->x_f32);  break;
            case Q4_DTYPE_F32:     yp[r] = q4_vec_dot_f32(K,     (const float *)wp,              c->x_f32);  break;
            default: break;
        }
    }
}

static void mv_worker(int tid, int n_threads, void *arg) {
    q4_mv_ctx_t *c = (q4_mv_ctx_t *)arg;
    const int N = c->N;

    if (n_threads <= 4) {
        /* Homogeneous P-Core static partition (zero atomic overhead, sequential weight streams) */
        int r0 = (int)(((int64_t)N * tid) / n_threads);
        int r1 = (int)(((int64_t)N * (tid + 1)) / n_threads);
        mv_run_range(c, r0, r1);
        return;
    }

    /* Hybrid P+E Core dynamic chunk work-stealing (prevents slow E-Cores from stalling barriers!) */
    const int chunk = c->chunk_rows;
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&c->next_row, chunk, memory_order_relaxed);
        if (r0 >= N) break;
        int r1 = r0 + chunk;
        if (r1 > N) r1 = N;
        mv_run_range(c, r0, r1);
    }
}

/* Fused single-thread dual matvec + SwiGLU:
 * Computes 2 rows of W_gate + 2 rows of W_up simultaneously in ONE 4-row NEON pass
 * reusing x_q8 in registers, then immediately writes out[r] = silu(g) * u! */
void q4_dual_matvec_swiglu(
    q4_dtype_t dtype,
    const void * restrict W_gate,
    const void * restrict W_up,
    const float * restrict x_f32,
    const q4_block_q8_0_t * restrict x_q8_0,
    const q4_block_q8_k_t * restrict x_q8_k,
    float * restrict out,
    int N, int K) {
    const size_t rb = q4_row_bytes(dtype, (uint64_t)K);
    const uint8_t *wg = (const uint8_t *)W_gate;
    const uint8_t *wu = (const uint8_t *)W_up;

    int r = 0;
    for (; r + 3 < N; r += 4, wg += 4 * rb, wu += 4 * rb) {
        float g_u0[4], g_u1[4];
        vec_dot_4row_dispatch(dtype, K, wg,          wg + rb,     wu,          wu + rb,     x_f32, x_q8_0, x_q8_k, g_u0);
        vec_dot_4row_dispatch(dtype, K, wg + 2 * rb, wg + 3 * rb, wu + 2 * rb, wu + 3 * rb, x_f32, x_q8_0, x_q8_k, g_u1);
        float g4[4] = { g_u0[0], g_u0[1], g_u1[0], g_u1[1] };
        float u4[4] = { g_u0[2], g_u0[3], g_u1[2], g_u1[3] };
        vst1q_f32(out + r, vmulq_f32(q4_neon_silu(vld1q_f32(g4)), vld1q_f32(u4)));
    }
    for (; r + 1 < N; r += 2, wg += 2 * rb, wu += 2 * rb) {
        float g_u[4];
        vec_dot_4row_dispatch(dtype, K, wg, wg + rb, wu, wu + rb, x_f32, x_q8_0, x_q8_k, g_u);
        float g0 = g_u[0], g1 = g_u[1], u0 = g_u[2], u1 = g_u[3];
        out[r + 0] = (g0 / (1.0f + expf(-g0))) * u0;
        out[r + 1] = (g1 / (1.0f + expf(-g1))) * u1;
    }
    if (r < N) {
        float g_u[4];
        vec_dot_4row_dispatch(dtype, K, wg, wg, wu, wu, x_f32, x_q8_0, x_q8_k, g_u);
        out[r] = (g_u[0] / (1.0f + expf(-g_u[0]))) * g_u[2];
    }
}

/* Single-thread 4-row NEON matvec with direct weighted accumulation: acc[r] += scale * dot(W[r], x) */
void q4_matvec_acc(
    q4_dtype_t dtype,
    const void * restrict W,
    const float * restrict x_f32,
    const q4_block_q8_0_t * restrict x_q8_0,
    const q4_block_q8_k_t * restrict x_q8_k,
    float scale,
    float * restrict acc,
    int N, int K) {
    const size_t rb = q4_row_bytes(dtype, (uint64_t)K);
    const uint8_t *wp = (const uint8_t *)W;
    const float32x4_t vs = vdupq_n_f32(scale);

    int r = 0;
    for (; r + 3 < N; r += 4, wp += 4 * rb) {
        float tmp[4];
        vec_dot_4row_dispatch(dtype, K, wp, wp + rb, wp + 2 * rb, wp + 3 * rb, x_f32, x_q8_0, x_q8_k, tmp);
        vst1q_f32(acc + r, vfmaq_f32(vld1q_f32(acc + r), vld1q_f32(tmp), vs));
    }
    for (; r < N; r++, wp += rb) {
        float tmp[4];
        vec_dot_4row_dispatch(dtype, K, wp, wp, wp, wp, x_f32, x_q8_0, x_q8_k, tmp);
        acc[r] += scale * tmp[0];
    }
}

void q4_matvec_prequant(
    q4_pool_t *pool,
    q4_dtype_t dtype,
    const void * restrict W,
    const float * restrict x_f32,
    const q4_block_q8_0_t * restrict x_q8_0,
    const q4_block_q8_k_t * restrict x_q8_k,
    float * restrict y,
    int N, int K) {
    q4_mv_ctx_t ctx = {
        .dtype      = dtype,
        .W          = (const uint8_t *)W,
        .x_f32      = x_f32,
        .x_q8_0     = x_q8_0,
        .x_q8_k     = x_q8_k,
        .y          = y,
        .N          = N,
        .K          = K,
        .chunk_rows = (N >= 32768) ? 256 : ((N >= 2048) ? 64 : ((N >= 512) ? 32 : 16)),
        .row_bytes  = q4_row_bytes(dtype, (uint64_t)K),
    };
    atomic_init(&ctx.next_row, 0);
    /* Skip thread pool dispatch overhead for tiny matmuls (e.g. [64 x 2048]) */
    if (!pool || (int64_t)N * K < 131072) {
        mv_worker(0, 1, &ctx);
    } else {
        q4_pool_run(pool, mv_worker, &ctx);
    }
}

void q4_matvec(
    q4_pool_t *pool,
    q4_dtype_t dtype,
    const void * restrict W,
    const float * restrict x,
    float * restrict y,
    int N, int K,
    void *scratch_q8) {
    q4_block_q8_0_t *q80 = NULL;
    q4_block_q8_k_t *q8k = NULL;
    if (q4_dtype_needs_q8k(dtype)) {
        q8k = (q4_block_q8_k_t *)scratch_q8;
        q4_quantize_q8_k(x, q8k, K);
    } else if (q4_dtype_needs_q80(dtype)) {
        q80 = (q4_block_q8_0_t *)scratch_q8;
        q4_quantize_q8_0(x, q80, K);
    }
    q4_matvec_prequant(pool, dtype, W, x, q80, q8k, y, N, K);
}

/* Fused parallel Hyper-Connection up-projection + NEON sigmoid + stream mix in ONE barrier! */
typedef struct {
    q4_dtype_t             dtype;
    const uint8_t         *W_up;
    const float           *x_f32;
    const q4_block_q8_0_t *x_q8_0;
    const q4_block_q8_k_t *x_q8_k;
    const float           *xn;
    float                 *out_mixed;
    int                    hc;
    int                    H;
    int                    lr;
    size_t                 row_bytes;
} q4_hc_up_ctx_t;

static void hc_up_mix_worker(int tid, int n_threads, void *arg) {
    const q4_hc_up_ctx_t *c = (const q4_hc_up_ctx_t *)arg;
    const int hc = c->hc;
    const int H  = c->H;
    const int lr = c->lr;
    const size_t rb = c->row_bytes;
    const size_t stream_w_bytes = (size_t)H * rb;
    const float inv_hc = 1.0f / (float)hc;
    const float32x4_t vinv = vdupq_n_f32(inv_hc);

    int d0 = ((H / 4) * tid / n_threads) * 4;
    int d1 = (tid + 1 == n_threads) ? H : (((H / 4) * (tid + 1) / n_threads) * 4);

    int d = d0;
    for (; d + 3 < d1; d += 4) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        const uint8_t *wp = c->W_up + (size_t)d * rb;
        const float   *xp = c->xn + d;
        for (int s = 0; s < hc; s++, wp += stream_w_bytes, xp += H) {
            float g4[4];
            vec_dot_4row_dispatch(c->dtype, lr, wp, wp + rb, wp + 2 * rb, wp + 3 * rb,
                                  c->x_f32, c->x_q8_0, c->x_q8_k, g4);
            acc = vfmaq_f32(acc, vld1q_f32(xp), q4_neon_sigmoid(vld1q_f32(g4)));
        }
        vst1q_f32(c->out_mixed + d, vmulq_f32(acc, vinv));
    }
    for (; d < d1; d++) {
        float acc = 0.0f;
        const uint8_t *wp = c->W_up + (size_t)d * rb;
        const float   *xp = c->xn + d;
        for (int s = 0; s < hc; s++, wp += stream_w_bytes, xp += H) {
            float g4[4];
            vec_dot_4row_dispatch(c->dtype, lr, wp, wp, wp, wp, c->x_f32, c->x_q8_0, c->x_q8_k, g4);
            acc += (*xp) * (1.0f / (1.0f + expf(-g4[0])));
        }
        c->out_mixed[d] = acc * inv_hc;
    }
}

void q4_hc_up_sigmoid_mix(
    q4_pool_t *pool,
    q4_dtype_t dtype,
    const void * restrict W_up,
    const float * restrict x_f32,
    const q4_block_q8_0_t * restrict x_q8_0,
    const q4_block_q8_k_t * restrict x_q8_k,
    const float * restrict xn,
    float * restrict out_mixed,
    int hc, int H, int lr) {
    q4_hc_up_ctx_t ctx = {
        .dtype     = dtype,
        .W_up      = (const uint8_t *)W_up,
        .x_f32     = x_f32,
        .x_q8_0    = x_q8_0,
        .x_q8_k    = x_q8_k,
        .xn        = xn,
        .out_mixed = out_mixed,
        .hc        = hc,
        .H         = H,
        .lr        = lr,
        .row_bytes = q4_row_bytes(dtype, (uint64_t)lr),
    };
    if (!pool || H < 64) {
        hc_up_mix_worker(0, 1, &ctx);
    } else {
        q4_pool_run(pool, hc_up_mix_worker, &ctx);
    }
}

/* ============================================================================
 * Batched Prefill GEMM Kernels (1-Row x 4-Token Unpack-Once NEON DotProd
 *                               + 2-Row x 4-Token ARMv8.6 I8MM vmmlaq_s32)
 * ============================================================================ */

static inline void vec_dot_iq2_xxs_1x4(
    int k,
    const q4_block_iq2_xxs_t * restrict w,
    const q4_block_q8_k_t * restrict x0,
    const q4_block_q8_k_t * restrict x1,
    const q4_block_q8_k_t * restrict x2,
    const q4_block_q8_k_t * restrict x3,
    float out[4]) {
    const int nb = k / QK_K;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const float wd = q4_fp16_to_fp32(w[i].d) * 0.125f;
        const float xd_arr[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t dv = vmulq_n_f32(vld1q_f32(xd_arr), wd);
        const int8_t *q0 = x0[i].qs, *q1 = x1[i].qs, *q2 = x2[i].qs, *q3 = x3[i].qs;
        int32x4_t isum = vdupq_n_s32(0);

        for (int ib32 = 0; ib32 < 8; ib32++) {
            uint32_t aux32[2];
            memcpy(aux32, w[i].qs + 4 * ib32, 8);
            const uint8_t *g = (const uint8_t *)aux32;
            const int32_t sc = 1 + 2 * (int32_t)(aux32[1] >> 28);

            int8x16_t w0 = neon_apply_signs16_7(q4_iq2xxs_grid[g[0]], q4_iq2xxs_grid[g[1]], (aux32[1] >>  0) & 127, (aux32[1] >>  7) & 127);
            int8x16_t w1 = neon_apply_signs16_7(q4_iq2xxs_grid[g[2]], q4_iq2xxs_grid[g[3]], (aux32[1] >> 14) & 127, (aux32[1] >> 21) & 127);

            int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q0)), w1, vld1q_s8(q0 + 16));
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q1)), w1, vld1q_s8(q1 + 16));
            int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q2)), w1, vld1q_s8(q2 + 16));
            int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q3)), w1, vld1q_s8(q3 + 16));

            isum = vmlaq_n_s32(isum, neon_hsum4_s32(a0, a1, a2, a3), sc);
            q0 += 32; q1 += 32; q2 += 32; q3 += 32;
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), dv);
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_iq2_xs_1x4(
    int k,
    const q4_block_iq2_xs_t * restrict w,
    const q4_block_q8_k_t * restrict x0,
    const q4_block_q8_k_t * restrict x1,
    const q4_block_q8_k_t * restrict x2,
    const q4_block_q8_k_t * restrict x3,
    float out[4]) {
    const int nb = k / QK_K;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const float wd = q4_fp16_to_fp32(w[i].d) * 0.125f;
        const float xd_arr[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t dv = vmulq_n_f32(vld1q_f32(xd_arr), wd);
        const int8_t *q0 = x0[i].qs, *q1 = x1[i].qs, *q2 = x2[i].qs, *q3 = x3[i].qs;
        int32x4_t isum = vdupq_n_s32(0);

        for (int ib32 = 0; ib32 < 8; ib32++) {
            const uint16_t *qs = w[i].qs + 4 * ib32;
            const int32_t sc0 = 1 + 2 * (int32_t)(w[i].scales[ib32] & 0xF);
            const int32_t sc1 = 1 + 2 * (int32_t)(w[i].scales[ib32] >>  4);

            int8x16_t w0 = neon_apply_signs16_7(q4_iq2xs_grid[qs[0]&511], q4_iq2xs_grid[qs[1]&511], qs[0]>>9, qs[1]>>9);
            int8x16_t w1 = neon_apply_signs16_7(q4_iq2xs_grid[qs[2]&511], q4_iq2xs_grid[qs[3]&511], qs[2]>>9, qs[3]>>9);

            int32x4_t l0 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q0));
            int32x4_t l1 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q1));
            int32x4_t l2 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q2));
            int32x4_t l3 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q3));

            int32x4_t h0 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(q0 + 16));
            int32x4_t h1 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(q1 + 16));
            int32x4_t h2 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(q2 + 16));
            int32x4_t h3 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(q3 + 16));

            isum = vmlaq_n_s32(isum, neon_hsum4_s32(l0, l1, l2, l3), sc0);
            isum = vmlaq_n_s32(isum, neon_hsum4_s32(h0, h1, h2, h3), sc1);
            q0 += 32; q1 += 32; q2 += 32; q3 += 32;
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), dv);
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_iq2_s_1x4(
    int k,
    const q4_block_iq2_s_t * restrict w,
    const q4_block_q8_k_t * restrict x0,
    const q4_block_q8_k_t * restrict x1,
    const q4_block_q8_k_t * restrict x2,
    const q4_block_q8_k_t * restrict x3,
    float out[4]) {
    const int nb = k / QK_K;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const float wd = q4_fp16_to_fp32(w[i].d) * 0.125f;
        const float xd_arr[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t dv = vmulq_n_f32(vld1q_f32(xd_arr), wd);
        const int8_t *q0 = x0[i].qs, *q1 = x1[i].qs, *q2 = x2[i].qs, *q3 = x3[i].qs;
        int32x4_t isum = vdupq_n_s32(0);

        for (int ib32 = 0; ib32 < 8; ib32++) {
            const uint8_t *qs = w[i].qs + 4 * ib32;
            const uint8_t *sg = w[i].qs + (QK_K / 8) + 4 * ib32;
            const uint32_t qhb = w[i].qh[ib32];
            const int32_t sc0 = 1 + 2 * (int32_t)(w[i].scales[ib32] & 0xF);
            const int32_t sc1 = 1 + 2 * (int32_t)(w[i].scales[ib32] >>  4);

            int8x16_t w0 = neon_apply_signs16(
                q4_iq2s_grid[qs[0] | ((qhb << 8) & 0x300u)],
                q4_iq2s_grid[qs[1] | ((qhb << 6) & 0x300u)], sg[0], sg[1]);
            int8x16_t w1 = neon_apply_signs16(
                q4_iq2s_grid[qs[2] | ((qhb << 4) & 0x300u)],
                q4_iq2s_grid[qs[3] | ((qhb << 2) & 0x300u)], sg[2], sg[3]);

            int32x4_t l0 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q0));
            int32x4_t l1 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q1));
            int32x4_t l2 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q2));
            int32x4_t l3 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q3));

            int32x4_t h0 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(q0 + 16));
            int32x4_t h1 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(q1 + 16));
            int32x4_t h2 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(q2 + 16));
            int32x4_t h3 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(q3 + 16));

            isum = vmlaq_n_s32(isum, neon_hsum4_s32(l0, l1, l2, l3), sc0);
            isum = vmlaq_n_s32(isum, neon_hsum4_s32(h0, h1, h2, h3), sc1);
            q0 += 32; q1 += 32; q2 += 32; q3 += 32;
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), dv);
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_iq3_xxs_1x4(
    int k,
    const q4_block_iq3_xxs_t * restrict w,
    const q4_block_q8_k_t * restrict x0,
    const q4_block_q8_k_t * restrict x1,
    const q4_block_q8_k_t * restrict x2,
    const q4_block_q8_k_t * restrict x3,
    float out[4]) {
    const int nb = k / QK_K;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const float wd = q4_fp16_to_fp32(w[i].d) * 0.25f;
        const float xd_arr[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t dv = vmulq_n_f32(vld1q_f32(xd_arr), wd);
        const uint8_t *qs = w[i].qs;
        const uint8_t *ss = qs + QK_K / 4;
        const int8_t *q0 = x0[i].qs, *q1 = x1[i].qs, *q2 = x2[i].qs, *q3 = x3[i].qs;
        int32x4_t isum = vdupq_n_s32(0);

        for (int ib32 = 0; ib32 < 8; ib32++) {
            uint32_t aux32;
            memcpy(&aux32, ss + 4 * ib32, 4);
            const int32_t sc = 1 + 2 * (int32_t)(aux32 >> 28);

            uint64_t g0 = (uint64_t)q4_iq3xxs_grid[qs[0]] | ((uint64_t)q4_iq3xxs_grid[qs[1]] << 32);
            uint64_t g1 = (uint64_t)q4_iq3xxs_grid[qs[2]] | ((uint64_t)q4_iq3xxs_grid[qs[3]] << 32);
            uint64_t g2 = (uint64_t)q4_iq3xxs_grid[qs[4]] | ((uint64_t)q4_iq3xxs_grid[qs[5]] << 32);
            uint64_t g3 = (uint64_t)q4_iq3xxs_grid[qs[6]] | ((uint64_t)q4_iq3xxs_grid[qs[7]] << 32);

            int8x16_t w0 = neon_apply_signs16_7(g0, g1, (aux32 >>  0) & 127, (aux32 >>  7) & 127);
            int8x16_t w1 = neon_apply_signs16_7(g2, g3, (aux32 >> 14) & 127, (aux32 >> 21) & 127);

            int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q0)), w1, vld1q_s8(q0 + 16));
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q1)), w1, vld1q_s8(q1 + 16));
            int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q2)), w1, vld1q_s8(q2 + 16));
            int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q3)), w1, vld1q_s8(q3 + 16));

            isum = vmlaq_n_s32(isum, neon_hsum4_s32(a0, a1, a2, a3), sc);
            qs += 8;
            q0 += 32; q1 += 32; q2 += 32; q3 += 32;
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), dv);
    }
    vst1q_f32(out, sumf);
}

/* IQ3_S: one weight row x 4 Q8_K token rows (unpack weight ONCE per 4 tokens) */
static inline void vec_dot_iq3_s_1x4(
    int k,
    const q4_block_iq3_s_t * restrict w,
    const q4_block_q8_k_t * restrict x0,
    const q4_block_q8_k_t * restrict x1,
    const q4_block_q8_k_t * restrict x2,
    const q4_block_q8_k_t * restrict x3,
    float out[4]) {
    const int nb = k / QK_K;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const float wd = q4_fp16_to_fp32(w[i].d);
        const float xd_arr[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t dv = vmulq_n_f32(vld1q_f32(xd_arr), wd);
        const uint8_t *qs = w[i].qs;
        const uint8_t *qh = w[i].qh;
        const uint8_t *signs = w[i].signs;
        const int8_t *q0 = x0[i].qs, *q1 = x1[i].qs, *q2 = x2[i].qs, *q3 = x3[i].qs;
        int32x4_t isum = vdupq_n_s32(0);

        for (int ib32 = 0; ib32 < 8; ib32++) {
            const int32_t sc = 1 + 2 * (int32_t)((w[i].scales[ib32 >> 1] >> (4 * (ib32 & 1))) & 0xF);
            const uint32_t qhb = qh[ib32];

            uint64_t g0 = (uint64_t)q4_iq3s_grid[qs[0] | ((qhb << 8) & 256u)] | ((uint64_t)q4_iq3s_grid[qs[1] | ((qhb << 7) & 256u)] << 32);
            uint64_t g1 = (uint64_t)q4_iq3s_grid[qs[2] | ((qhb << 6) & 256u)] | ((uint64_t)q4_iq3s_grid[qs[3] | ((qhb << 5) & 256u)] << 32);
            uint64_t g2 = (uint64_t)q4_iq3s_grid[qs[4] | ((qhb << 4) & 256u)] | ((uint64_t)q4_iq3s_grid[qs[5] | ((qhb << 3) & 256u)] << 32);
            uint64_t g3 = (uint64_t)q4_iq3s_grid[qs[6] | ((qhb << 2) & 256u)] | ((uint64_t)q4_iq3s_grid[qs[7] | ((qhb << 1) & 256u)] << 32);

            int8x16_t w0 = neon_apply_signs16(g0, g1, signs[0], signs[1]);
            int8x16_t w1 = neon_apply_signs16(g2, g3, signs[2], signs[3]);

            int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q0)), w1, vld1q_s8(q0 + 16));
            int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q1)), w1, vld1q_s8(q1 + 16));
            int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q2)), w1, vld1q_s8(q2 + 16));
            int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q3)), w1, vld1q_s8(q3 + 16));

            isum = vmlaq_n_s32(isum, neon_hsum4_s32(a0, a1, a2, a3), sc);
            qs += 8;
            signs += 4;
            q0 += 32; q1 += 32; q2 += 32; q3 += 32;
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), dv);
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_q4_k_1x4(
    int k,
    const q4_block_q4_k_t * restrict w,
    const q4_block_q8_k_t * restrict x0,
    const q4_block_q8_k_t * restrict x1,
    const q4_block_q8_k_t * restrict x2,
    const q4_block_q8_k_t * restrict x3,
    float out[4]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) __builtin_prefetch(&w[i + 2], 0, 1);
        const float wd    = q4_fp16_to_fp32(w[i].d);
        const float wdmin = q4_fp16_to_fp32(w[i].dmin);
        const float xd_arr[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t xd = vld1q_f32(xd_arr);
        const uint8_t *q4 = w[i].qs;
        const int8_t *p0 = x0[i].qs, *p1 = x1[i].qs, *p2 = x2[i].qs, *p3 = x3[i].qs;
        int32x4_t sum_i = vdupq_n_s32(0);
        int32x4_t sum_m = vdupq_n_s32(0);
        uint8_t sc[8], mn[8];
        unpack_k4_scales(w[i].scales, sc, mn);

        for (int j = 0; j < 4; j++) {
            uint8x16_t b0 = vld1q_u8(q4 +  0);
            uint8x16_t b1 = vld1q_u8(q4 + 16);
            int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(b0, m4b));
            int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(b1, m4b));
            int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
            int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));

            int32x4_t l0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(p0 +  0)), lo1, vld1q_s8(p0 + 16));
            int32x4_t l1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(p1 +  0)), lo1, vld1q_s8(p1 + 16));
            int32x4_t l2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(p2 +  0)), lo1, vld1q_s8(p2 + 16));
            int32x4_t l3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(p3 +  0)), lo1, vld1q_s8(p3 + 16));

            int32x4_t h0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(p0 + 32)), hi1, vld1q_s8(p0 + 48));
            int32x4_t h1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(p1 + 32)), hi1, vld1q_s8(p1 + 48));
            int32x4_t h2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(p2 + 32)), hi1, vld1q_s8(p2 + 48));
            int32x4_t h3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(p3 + 32)), hi1, vld1q_s8(p3 + 48));

            sum_i = vmlaq_n_s32(sum_i, neon_hsum4_s32(l0, l1, l2, l3), (int32_t)sc[2 * j + 0]);
            sum_i = vmlaq_n_s32(sum_i, neon_hsum4_s32(h0, h1, h2, h3), (int32_t)sc[2 * j + 1]);

            int32_t bs_lo[4] = {
                x0[i].bsums[4*j+0] + x0[i].bsums[4*j+1],
                x1[i].bsums[4*j+0] + x1[i].bsums[4*j+1],
                x2[i].bsums[4*j+0] + x2[i].bsums[4*j+1],
                x3[i].bsums[4*j+0] + x3[i].bsums[4*j+1],
            };
            int32_t bs_hi[4] = {
                x0[i].bsums[4*j+2] + x0[i].bsums[4*j+3],
                x1[i].bsums[4*j+2] + x1[i].bsums[4*j+3],
                x2[i].bsums[4*j+2] + x2[i].bsums[4*j+3],
                x3[i].bsums[4*j+2] + x3[i].bsums[4*j+3],
            };
            sum_m = vmlaq_n_s32(sum_m, vld1q_s32(bs_lo), (int32_t)mn[2 * j + 0]);
            sum_m = vmlaq_n_s32(sum_m, vld1q_s32(bs_hi), (int32_t)mn[2 * j + 1]);

            q4 += 32;
            p0 += 64; p1 += 64; p2 += 64; p3 += 64;
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(sum_i), vmulq_n_f32(xd, wd));
        sumf = vfmsq_f32(sumf, vcvtq_f32_s32(sum_m), vmulq_n_f32(xd, wdmin));
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_q5_k_1x4(
    int k,
    const q4_block_q5_k_t * restrict w,
    const q4_block_q8_k_t * restrict x0,
    const q4_block_q8_k_t * restrict x1,
    const q4_block_q8_k_t * restrict x2,
    const q4_block_q8_k_t * restrict x3,
    float out[4]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const uint8x16_t c16 = vdupq_n_u8(16);
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) __builtin_prefetch(&w[i + 2], 0, 1);
        const float wd    = q4_fp16_to_fp32(w[i].d);
        const float wdmin = q4_fp16_to_fp32(w[i].dmin);
        const float xd_arr[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t xd = vld1q_f32(xd_arr);
        const uint8_t *ql = w[i].qs;
        uint8x16_t h0 = vld1q_u8(w[i].qh +  0);
        uint8x16_t h1 = vld1q_u8(w[i].qh + 16);
        const int8_t *p0 = x0[i].qs, *p1 = x1[i].qs, *p2 = x2[i].qs, *p3 = x3[i].qs;
        int32x4_t sum_i = vdupq_n_s32(0);
        int32x4_t sum_m = vdupq_n_s32(0);
        uint8_t sc[8], mn[8];
        unpack_k4_scales(w[i].scales, sc, mn);

        for (int j = 0; j < 4; j++) {
            uint8x16_t b0 = vld1q_u8(ql +  0);
            uint8x16_t b1 = vld1q_u8(ql + 16);
            int8x16_t lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b0, m4b), vandq_u8(vshlq_n_u8(h0, 4), c16)));
            int8x16_t lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b1, m4b), vandq_u8(vshlq_n_u8(h1, 4), c16)));
            int8x16_t hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b0, 4), vandq_u8(vshlq_n_u8(h0, 3), c16)));
            int8x16_t hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b1, 4), vandq_u8(vshlq_n_u8(h1, 3), c16)));
            h0 = vshrq_n_u8(h0, 2);
            h1 = vshrq_n_u8(h1, 2);

            int32x4_t l0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(p0 +  0)), lo1, vld1q_s8(p0 + 16));
            int32x4_t l1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(p1 +  0)), lo1, vld1q_s8(p1 + 16));
            int32x4_t l2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(p2 +  0)), lo1, vld1q_s8(p2 + 16));
            int32x4_t l3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(p3 +  0)), lo1, vld1q_s8(p3 + 16));

            int32x4_t r0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(p0 + 32)), hi1, vld1q_s8(p0 + 48));
            int32x4_t r1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(p1 + 32)), hi1, vld1q_s8(p1 + 48));
            int32x4_t r2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(p2 + 32)), hi1, vld1q_s8(p2 + 48));
            int32x4_t r3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(p3 + 32)), hi1, vld1q_s8(p3 + 48));

            sum_i = vmlaq_n_s32(sum_i, neon_hsum4_s32(l0, l1, l2, l3), (int32_t)sc[2 * j + 0]);
            sum_i = vmlaq_n_s32(sum_i, neon_hsum4_s32(r0, r1, r2, r3), (int32_t)sc[2 * j + 1]);

            int32_t bs_lo[4] = {
                x0[i].bsums[4*j+0] + x0[i].bsums[4*j+1],
                x1[i].bsums[4*j+0] + x1[i].bsums[4*j+1],
                x2[i].bsums[4*j+0] + x2[i].bsums[4*j+1],
                x3[i].bsums[4*j+0] + x3[i].bsums[4*j+1],
            };
            int32_t bs_hi[4] = {
                x0[i].bsums[4*j+2] + x0[i].bsums[4*j+3],
                x1[i].bsums[4*j+2] + x1[i].bsums[4*j+3],
                x2[i].bsums[4*j+2] + x2[i].bsums[4*j+3],
                x3[i].bsums[4*j+2] + x3[i].bsums[4*j+3],
            };
            sum_m = vmlaq_n_s32(sum_m, vld1q_s32(bs_lo), (int32_t)mn[2 * j + 0]);
            sum_m = vmlaq_n_s32(sum_m, vld1q_s32(bs_hi), (int32_t)mn[2 * j + 1]);

            ql += 32;
            p0 += 64; p1 += 64; p2 += 64; p3 += 64;
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(sum_i), vmulq_n_f32(xd, wd));
        sumf = vfmsq_f32(sumf, vcvtq_f32_s32(sum_m), vmulq_n_f32(xd, wdmin));
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_q6_k_1x4(
    int k,
    const q4_block_q6_k_t * restrict w,
    const q4_block_q8_k_t * restrict x0,
    const q4_block_q8_k_t * restrict x1,
    const q4_block_q8_k_t * restrict x2,
    const q4_block_q8_k_t * restrict x3,
    float out[4]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const uint8x16_t m2b = vdupq_n_u8(0x03);
    const int8x16_t  sub32 = vdupq_n_s8(32);
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const float wd = q4_fp16_to_fp32(w[i].d);
        const float xd_arr[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        const float32x4_t dv = vmulq_n_f32(vld1q_f32(xd_arr), wd);
        const uint8_t *ql = w[i].ql;
        const uint8_t *qh = w[i].qh;
        const int8_t  *sc = w[i].scales;
        const int8_t *p0 = x0[i].qs, *p1 = x1[i].qs, *p2 = x2[i].qs, *p3 = x3[i].qs;
        int32x4_t isum = vdupq_n_s32(0);

        for (int n = 0; n < 2; n++) {
            for (int is = 0; is < 2; is++) {
                int off = is * 16;
                uint8x16_t ql0 = vld1q_u8(ql + off);
                uint8x16_t ql1 = vld1q_u8(ql + 32 + off);
                uint8x16_t qhv = vld1q_u8(qh + off);

                int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4b), vshlq_n_u8(vandq_u8(qhv, m2b), 4))), sub32);
                int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4b), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m2b), 4))), sub32);
                int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m2b), 4))), sub32);
                int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), sub32);

                #define Q6K_1X4(QV, OF, SC) do { \
                    int32x4_t t0_ = vdotq_s32(vdupq_n_s32(0), (QV), vld1q_s8(p0 + (OF) + off)); \
                    int32x4_t t1_ = vdotq_s32(vdupq_n_s32(0), (QV), vld1q_s8(p1 + (OF) + off)); \
                    int32x4_t t2_ = vdotq_s32(vdupq_n_s32(0), (QV), vld1q_s8(p2 + (OF) + off)); \
                    int32x4_t t3_ = vdotq_s32(vdupq_n_s32(0), (QV), vld1q_s8(p3 + (OF) + off)); \
                    isum = vmlaq_n_s32(isum, neon_hsum4_s32(t0_, t1_, t2_, t3_), (int32_t)(SC)); \
                } while (0)

                Q6K_1X4(q1,  0, sc[is + 0]);
                Q6K_1X4(q2, 32, sc[is + 2]);
                Q6K_1X4(q3, 64, sc[is + 4]);
                Q6K_1X4(q4, 96, sc[is + 6]);
                #undef Q6K_1X4
            }
            ql += 64; qh += 32; sc += 8;
            p0 += 128; p1 += 128; p2 += 128; p3 += 128;
        }
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), dv);
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_q8_0_1x4(
    int k,
    const q4_block_q8_0_t * restrict w,
    const q4_block_q8_0_t * restrict x0,
    const q4_block_q8_0_t * restrict x1,
    const q4_block_q8_0_t * restrict x2,
    const q4_block_q8_0_t * restrict x3,
    float out[4]) {
    const int nb = k / QK8_0;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        int8x16_t w0 = vld1q_s8(w[i].qs +  0);
        int8x16_t w1 = vld1q_s8(w[i].qs + 16);
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x0[i].qs)), w1, vld1q_s8(x0[i].qs + 16));
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x1[i].qs)), w1, vld1q_s8(x1[i].qs + 16));
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x2[i].qs)), w1, vld1q_s8(x2[i].qs + 16));
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x3[i].qs)), w1, vld1q_s8(x3[i].qs + 16));
        float32x4_t dv = vmulq_n_f32(neon_load_4_fp16(x0[i].d, x1[i].d, x2[i].d, x3[i].d), q4_fp16_to_fp32(w[i].d));
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(neon_hsum4_s32(a0, a1, a2, a3)), dv);
    }
    vst1q_f32(out, sumf);
}

#ifdef __ARM_FEATURE_MATMUL_INT8
static inline int8x16_t zip_lo64_s8(int8x16_t a, int8x16_t b) {
    return vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
}

static inline int8x16_t zip_hi64_s8(int8x16_t a, int8x16_t b) {
    return vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
}

#define I8MM_ACC16_2X2(acc, w0v, w1v, x0v, x1v) do { \
    (acc) = vmmlaq_s32((acc), zip_lo64_s8((w0v), (w1v)), zip_lo64_s8((x0v), (x1v))); \
    (acc) = vmmlaq_s32((acc), zip_hi64_s8((w0v), (w1v)), zip_hi64_s8((x0v), (x1v))); \
} while (0)

#define I8MM_ACC16_2X4(a01, a23, w0v, w1v, x0v, x1v, x2v, x3v) do { \
    int8x16_t wm_lo_ = zip_lo64_s8((w0v), (w1v)); \
    int8x16_t wm_hi_ = zip_hi64_s8((w0v), (w1v)); \
    (a01) = vmmlaq_s32((a01), wm_lo_, zip_lo64_s8((x0v), (x1v))); \
    (a01) = vmmlaq_s32((a01), wm_hi_, zip_hi64_s8((x0v), (x1v))); \
    (a23) = vmmlaq_s32((a23), wm_lo_, zip_lo64_s8((x2v), (x3v))); \
    (a23) = vmmlaq_s32((a23), wm_hi_, zip_hi64_s8((x2v), (x3v))); \
} while (0)

/* Hardware ARMv8.6 I8MM 2-row x 4-token Q8_0 GEMM tile using vmmlaq_s32! */
static inline void vec_dot_q8_0_2x4_i8mm(
    int k,
    const q4_block_q8_0_t * restrict w0,
    const q4_block_q8_0_t * restrict w1,
    const q4_block_q8_0_t * restrict x0,
    const q4_block_q8_0_t * restrict x1,
    const q4_block_q8_0_t * restrict x2,
    const q4_block_q8_0_t * restrict x3,
    float out0[4], float out1[4]) {
    const int nb = k / QK8_0;
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        int32x4_t a01 = vdupq_n_s32(0);
        int32x4_t a23 = vdupq_n_s32(0);
        for (int j = 0; j < 32; j += 8) {
            int8x16_t wm  = vcombine_s8(vld1_s8(w0[i].qs + j), vld1_s8(w1[i].qs + j));
            int8x16_t x01 = vcombine_s8(vld1_s8(x0[i].qs + j), vld1_s8(x1[i].qs + j));
            int8x16_t x23 = vcombine_s8(vld1_s8(x2[i].qs + j), vld1_s8(x3[i].qs + j));
            a01 = vmmlaq_s32(a01, wm, x01);
            a23 = vmmlaq_s32(a23, wm, x23);
        }
        int32x4_t r0 = vcombine_s32(vget_low_s32(a01),  vget_low_s32(a23));
        int32x4_t r1 = vcombine_s32(vget_high_s32(a01), vget_high_s32(a23));
        float32x4_t xd = neon_load_4_fp16(x0[i].d, x1[i].d, x2[i].d, x3[i].d);
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(r0), vmulq_n_f32(xd, q4_fp16_to_fp32(w0[i].d)));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(r1), vmulq_n_f32(xd, q4_fp16_to_fp32(w1[i].d)));
    }
    vst1q_f32(out0, s0);
    vst1q_f32(out1, s1);
}

/* Hardware ARMv8.6 I8MM 2x2 & 2x4 GEMM tiles for Q4_K (attn_qkv_gate, blk.40 QSA/MoE) */
static inline void vec_dot_q4_k_2x2_i8mm(
    int k,
    const q4_block_q4_k_t * restrict w0, const q4_block_q4_k_t * restrict w1,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1,
    float out0[2], float out1[2]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float32x4_t sumf = vdupq_n_f32(0.0f); /* [r0t0, r0t1, r1t0, r1t1] */

    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&w0[i + 2], 0, 1);
            __builtin_prefetch(&w1[i + 2], 0, 1);
        }
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        unpack_k4_scales(w0[i].scales, sc0, mn0);
        unpack_k4_scales(w1[i].scales, sc1, mn1);
        const uint8_t *q0 = w0[i].qs, *q1 = w1[i].qs;
        const int8_t  *p0 = x0[i].qs, *p1 = x1[i].qs;
        int32x4_t sum_i = vdupq_n_s32(0);
        int32x4_t sum_m = vdupq_n_s32(0);

        for (int j = 0; j < 4; j++) {
            uint8x16_t a0 = vld1q_u8(q0 + 0), a1 = vld1q_u8(q0 + 16);
            uint8x16_t b0 = vld1q_u8(q1 + 0), b1 = vld1q_u8(q1 + 16);

            int32x4_t al = vdupq_n_s32(0);
            I8MM_ACC16_2X2(al, vreinterpretq_s8_u8(vandq_u8(a0, m4b)), vreinterpretq_s8_u8(vandq_u8(b0, m4b)),
                           vld1q_s8(p0 +  0), vld1q_s8(p1 +  0));
            I8MM_ACC16_2X2(al, vreinterpretq_s8_u8(vandq_u8(a1, m4b)), vreinterpretq_s8_u8(vandq_u8(b1, m4b)),
                           vld1q_s8(p0 + 16), vld1q_s8(p1 + 16));

            int32x4_t ah = vdupq_n_s32(0);
            I8MM_ACC16_2X2(ah, vreinterpretq_s8_u8(vshrq_n_u8(a0, 4)), vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)),
                           vld1q_s8(p0 + 32), vld1q_s8(p1 + 32));
            I8MM_ACC16_2X2(ah, vreinterpretq_s8_u8(vshrq_n_u8(a1, 4)), vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)),
                           vld1q_s8(p0 + 48), vld1q_s8(p1 + 48));

            const int j2 = 2 * j;
            int32x4_t vscl = { (int32_t)sc0[j2],     (int32_t)sc0[j2],     (int32_t)sc1[j2],     (int32_t)sc1[j2]     };
            int32x4_t vsch = { (int32_t)sc0[j2 + 1], (int32_t)sc0[j2 + 1], (int32_t)sc1[j2 + 1], (int32_t)sc1[j2 + 1] };
            sum_i = vmlaq_s32(sum_i, al, vscl);
            sum_i = vmlaq_s32(sum_i, ah, vsch);

            int32_t b0l = (int32_t)x0[i].bsums[4*j+0] + (int32_t)x0[i].bsums[4*j+1];
            int32_t b1l = (int32_t)x1[i].bsums[4*j+0] + (int32_t)x1[i].bsums[4*j+1];
            int32_t b0h = (int32_t)x0[i].bsums[4*j+2] + (int32_t)x0[i].bsums[4*j+3];
            int32_t b1h = (int32_t)x1[i].bsums[4*j+2] + (int32_t)x1[i].bsums[4*j+3];
            int32x4_t vbsl = { b0l, b1l, b0l, b1l };
            int32x4_t vbsh = { b0h, b1h, b0h, b1h };
            int32x4_t vmnl = { (int32_t)mn0[j2],     (int32_t)mn0[j2],     (int32_t)mn1[j2],     (int32_t)mn1[j2]     };
            int32x4_t vmnh = { (int32_t)mn0[j2 + 1], (int32_t)mn0[j2 + 1], (int32_t)mn1[j2 + 1], (int32_t)mn1[j2 + 1] };
            sum_m = vmlaq_s32(sum_m, vbsl, vmnl);
            sum_m = vmlaq_s32(sum_m, vbsh, vmnh);

            q0 += 32; q1 += 32; p0 += 64; p1 += 64;
        }
        float xd0 = x0[i].d, xd1 = x1[i].d;
        float wd0 = q4_fp16_to_fp32(w0[i].d),    wd1 = q4_fp16_to_fp32(w1[i].d);
        float wm0 = q4_fp16_to_fp32(w0[i].dmin), wm1 = q4_fp16_to_fp32(w1[i].dmin);
        float32x4_t vd  = { wd0 * xd0, wd0 * xd1, wd1 * xd0, wd1 * xd1 };
        float32x4_t vdm = { wm0 * xd0, wm0 * xd1, wm1 * xd0, wm1 * xd1 };
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(sum_i), vd);
        sumf = vfmsq_f32(sumf, vcvtq_f32_s32(sum_m), vdm);
    }
    float tmp[4];
    vst1q_f32(tmp, sumf);
    out0[0] = tmp[0]; out0[1] = tmp[1];
    out1[0] = tmp[2]; out1[1] = tmp[3];
}

static inline void vec_dot_q4_k_2x4_i8mm(
    int k,
    const q4_block_q4_k_t * restrict w0, const q4_block_q4_k_t * restrict w1,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1,
    const q4_block_q8_k_t * restrict x2, const q4_block_q8_k_t * restrict x3,
    float out0[4], float out1[4]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float32x4_t sf0 = vdupq_n_f32(0.0f), sf1 = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&w0[i + 2], 0, 1);
            __builtin_prefetch(&w1[i + 2], 0, 1);
        }
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        unpack_k4_scales(w0[i].scales, sc0, mn0);
        unpack_k4_scales(w1[i].scales, sc1, mn1);
        const uint8_t *q0 = w0[i].qs, *q1 = w1[i].qs;
        const int8_t  *p0 = x0[i].qs, *p1 = x1[i].qs, *p2 = x2[i].qs, *p3 = x3[i].qs;
        int32x4_t si0 = vdupq_n_s32(0), si1 = vdupq_n_s32(0);
        int32x4_t sm0 = vdupq_n_s32(0), sm1 = vdupq_n_s32(0);

        for (int j = 0; j < 4; j++) {
            uint8x16_t a0 = vld1q_u8(q0 + 0), a1 = vld1q_u8(q0 + 16);
            uint8x16_t b0 = vld1q_u8(q1 + 0), b1 = vld1q_u8(q1 + 16);

            int32x4_t al01 = vdupq_n_s32(0), al23 = vdupq_n_s32(0);
            I8MM_ACC16_2X4(al01, al23, vreinterpretq_s8_u8(vandq_u8(a0, m4b)), vreinterpretq_s8_u8(vandq_u8(b0, m4b)),
                           vld1q_s8(p0 +  0), vld1q_s8(p1 +  0), vld1q_s8(p2 +  0), vld1q_s8(p3 +  0));
            I8MM_ACC16_2X4(al01, al23, vreinterpretq_s8_u8(vandq_u8(a1, m4b)), vreinterpretq_s8_u8(vandq_u8(b1, m4b)),
                           vld1q_s8(p0 + 16), vld1q_s8(p1 + 16), vld1q_s8(p2 + 16), vld1q_s8(p3 + 16));

            int32x4_t ah01 = vdupq_n_s32(0), ah23 = vdupq_n_s32(0);
            I8MM_ACC16_2X4(ah01, ah23, vreinterpretq_s8_u8(vshrq_n_u8(a0, 4)), vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)),
                           vld1q_s8(p0 + 32), vld1q_s8(p1 + 32), vld1q_s8(p2 + 32), vld1q_s8(p3 + 32));
            I8MM_ACC16_2X4(ah01, ah23, vreinterpretq_s8_u8(vshrq_n_u8(a1, 4)), vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)),
                           vld1q_s8(p0 + 48), vld1q_s8(p1 + 48), vld1q_s8(p2 + 48), vld1q_s8(p3 + 48));

            const int j2 = 2 * j;
            si0 = vmlaq_n_s32(si0, vcombine_s32(vget_low_s32(al01),  vget_low_s32(al23)),  (int32_t)sc0[j2]);
            si1 = vmlaq_n_s32(si1, vcombine_s32(vget_high_s32(al01), vget_high_s32(al23)), (int32_t)sc1[j2]);
            si0 = vmlaq_n_s32(si0, vcombine_s32(vget_low_s32(ah01),  vget_low_s32(ah23)),  (int32_t)sc0[j2 + 1]);
            si1 = vmlaq_n_s32(si1, vcombine_s32(vget_high_s32(ah01), vget_high_s32(ah23)), (int32_t)sc1[j2 + 1]);

            int32x4_t vbsl = {
                (int32_t)x0[i].bsums[4*j+0] + (int32_t)x0[i].bsums[4*j+1],
                (int32_t)x1[i].bsums[4*j+0] + (int32_t)x1[i].bsums[4*j+1],
                (int32_t)x2[i].bsums[4*j+0] + (int32_t)x2[i].bsums[4*j+1],
                (int32_t)x3[i].bsums[4*j+0] + (int32_t)x3[i].bsums[4*j+1],
            };
            int32x4_t vbsh = {
                (int32_t)x0[i].bsums[4*j+2] + (int32_t)x0[i].bsums[4*j+3],
                (int32_t)x1[i].bsums[4*j+2] + (int32_t)x1[i].bsums[4*j+3],
                (int32_t)x2[i].bsums[4*j+2] + (int32_t)x2[i].bsums[4*j+3],
                (int32_t)x3[i].bsums[4*j+2] + (int32_t)x3[i].bsums[4*j+3],
            };
            sm0 = vmlaq_n_s32(sm0, vbsl, (int32_t)mn0[j2]);
            sm1 = vmlaq_n_s32(sm1, vbsl, (int32_t)mn1[j2]);
            sm0 = vmlaq_n_s32(sm0, vbsh, (int32_t)mn0[j2 + 1]);
            sm1 = vmlaq_n_s32(sm1, vbsh, (int32_t)mn1[j2 + 1]);

            q0 += 32; q1 += 32; p0 += 64; p1 += 64; p2 += 64; p3 += 64;
        }
        float32x4_t xd = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        sf0 = vfmaq_f32(sf0, vcvtq_f32_s32(si0), vmulq_n_f32(xd, q4_fp16_to_fp32(w0[i].d)));
        sf0 = vfmsq_f32(sf0, vcvtq_f32_s32(sm0), vmulq_n_f32(xd, q4_fp16_to_fp32(w0[i].dmin)));
        sf1 = vfmaq_f32(sf1, vcvtq_f32_s32(si1), vmulq_n_f32(xd, q4_fp16_to_fp32(w1[i].d)));
        sf1 = vfmsq_f32(sf1, vcvtq_f32_s32(sm1), vmulq_n_f32(xd, q4_fp16_to_fp32(w1[i].dmin)));
    }
    vst1q_f32(out0, sf0);
    vst1q_f32(out1, sf1);
}

/* Hardware ARMv8.6 I8MM 2x2 & 2x4 GEMM tiles for Q5_K (333 MB output.weight lm_head!) */
static inline void vec_dot_q5_k_2x2_i8mm(
    int k,
    const q4_block_q5_k_t * restrict w0, const q4_block_q5_k_t * restrict w1,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1,
    float out0[2], float out1[2]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F), c16 = vdupq_n_u8(16);
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&w0[i + 2], 0, 1);
            __builtin_prefetch(&w1[i + 2], 0, 1);
        }
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        unpack_k4_scales(w0[i].scales, sc0, mn0);
        unpack_k4_scales(w1[i].scales, sc1, mn1);
        const uint8_t *q0 = w0[i].qs, *q1 = w1[i].qs;
        uint8x16_t h00 = vld1q_u8(w0[i].qh + 0), h01 = vld1q_u8(w0[i].qh + 16);
        uint8x16_t h10 = vld1q_u8(w1[i].qh + 0), h11 = vld1q_u8(w1[i].qh + 16);
        const int8_t  *p0 = x0[i].qs, *p1 = x1[i].qs;
        int32x4_t sum_i = vdupq_n_s32(0), sum_m = vdupq_n_s32(0);

        for (int j = 0; j < 4; j++) {
            uint8x16_t a0 = vld1q_u8(q0 + 0), a1 = vld1q_u8(q0 + 16);
            uint8x16_t b0 = vld1q_u8(q1 + 0), b1 = vld1q_u8(q1 + 16);
            const int j2 = 2 * j;

            /* Unpack and consume lo half FIRST to keep NEON register pressure <= 24 regs (0 spills!) */
            int32x4_t al = vdupq_n_s32(0);
            I8MM_ACC16_2X2(al,
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a0, m4b), vandq_u8(vshlq_n_u8(h00, 4), c16))),
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b0, m4b), vandq_u8(vshlq_n_u8(h10, 4), c16))),
                vld1q_s8(p0 +  0), vld1q_s8(p1 +  0));
            I8MM_ACC16_2X2(al,
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a1, m4b), vandq_u8(vshlq_n_u8(h01, 4), c16))),
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b1, m4b), vandq_u8(vshlq_n_u8(h11, 4), c16))),
                vld1q_s8(p0 + 16), vld1q_s8(p1 + 16));
            int32x4_t vscl = { (int32_t)sc0[j2], (int32_t)sc0[j2], (int32_t)sc1[j2], (int32_t)sc1[j2] };
            sum_i = vmlaq_s32(sum_i, al, vscl);

            /* Unpack and consume hi half */
            int32x4_t ah = vdupq_n_s32(0);
            I8MM_ACC16_2X2(ah,
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a0, 4), vandq_u8(vshlq_n_u8(h00, 3), c16))),
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b0, 4), vandq_u8(vshlq_n_u8(h10, 3), c16))),
                vld1q_s8(p0 + 32), vld1q_s8(p1 + 32));
            I8MM_ACC16_2X2(ah,
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a1, 4), vandq_u8(vshlq_n_u8(h01, 3), c16))),
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b1, 4), vandq_u8(vshlq_n_u8(h11, 3), c16))),
                vld1q_s8(p0 + 48), vld1q_s8(p1 + 48));
            h00 = vshrq_n_u8(h00, 2); h01 = vshrq_n_u8(h01, 2);
            h10 = vshrq_n_u8(h10, 2); h11 = vshrq_n_u8(h11, 2);
            int32x4_t vsch = { (int32_t)sc0[j2 + 1], (int32_t)sc0[j2 + 1], (int32_t)sc1[j2 + 1], (int32_t)sc1[j2 + 1] };
            sum_i = vmlaq_s32(sum_i, ah, vsch);

            int32_t b0l = (int32_t)x0[i].bsums[4*j+0] + (int32_t)x0[i].bsums[4*j+1];
            int32_t b1l = (int32_t)x1[i].bsums[4*j+0] + (int32_t)x1[i].bsums[4*j+1];
            int32_t b0h = (int32_t)x0[i].bsums[4*j+2] + (int32_t)x0[i].bsums[4*j+3];
            int32_t b1h = (int32_t)x1[i].bsums[4*j+2] + (int32_t)x1[i].bsums[4*j+3];
            int32x4_t vbsl = { b0l, b1l, b0l, b1l };
            int32x4_t vbsh = { b0h, b1h, b0h, b1h };
            int32x4_t vmnl = { (int32_t)mn0[j2],     (int32_t)mn0[j2],     (int32_t)mn1[j2],     (int32_t)mn1[j2]     };
            int32x4_t vmnh = { (int32_t)mn0[j2 + 1], (int32_t)mn0[j2 + 1], (int32_t)mn1[j2 + 1], (int32_t)mn1[j2 + 1] };
            sum_m = vmlaq_s32(sum_m, vbsl, vmnl);
            sum_m = vmlaq_s32(sum_m, vbsh, vmnh);

            q0 += 32; q1 += 32; p0 += 64; p1 += 64;
        }
        float xd0 = x0[i].d, xd1 = x1[i].d;
        float wd0 = q4_fp16_to_fp32(w0[i].d),    wd1 = q4_fp16_to_fp32(w1[i].d);
        float wm0 = q4_fp16_to_fp32(w0[i].dmin), wm1 = q4_fp16_to_fp32(w1[i].dmin);
        float32x4_t vd  = { wd0 * xd0, wd0 * xd1, wd1 * xd0, wd1 * xd1 };
        float32x4_t vdm = { wm0 * xd0, wm0 * xd1, wm1 * xd0, wm1 * xd1 };
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(sum_i), vd);
        sumf = vfmsq_f32(sumf, vcvtq_f32_s32(sum_m), vdm);
    }
    float tmp[4];
    vst1q_f32(tmp, sumf);
    out0[0] = tmp[0]; out0[1] = tmp[1];
    out1[0] = tmp[2]; out1[1] = tmp[3];
}

static inline void vec_dot_q5_k_2x4_i8mm(
    int k,
    const q4_block_q5_k_t * restrict w0, const q4_block_q5_k_t * restrict w1,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1,
    const q4_block_q8_k_t * restrict x2, const q4_block_q8_k_t * restrict x3,
    float out0[4], float out1[4]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F), c16 = vdupq_n_u8(16);
    float32x4_t sf0 = vdupq_n_f32(0.0f), sf1 = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&w0[i + 2], 0, 1);
            __builtin_prefetch(&w1[i + 2], 0, 1);
        }
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        unpack_k4_scales(w0[i].scales, sc0, mn0);
        unpack_k4_scales(w1[i].scales, sc1, mn1);
        const uint8_t *q0 = w0[i].qs, *q1 = w1[i].qs;
        uint8x16_t h00 = vld1q_u8(w0[i].qh + 0), h01 = vld1q_u8(w0[i].qh + 16);
        uint8x16_t h10 = vld1q_u8(w1[i].qh + 0), h11 = vld1q_u8(w1[i].qh + 16);
        const int8_t  *p0 = x0[i].qs, *p1 = x1[i].qs, *p2 = x2[i].qs, *p3 = x3[i].qs;
        int32x4_t si0 = vdupq_n_s32(0), si1 = vdupq_n_s32(0);
        int32x4_t sm0 = vdupq_n_s32(0), sm1 = vdupq_n_s32(0);

        for (int j = 0; j < 4; j++) {
            uint8x16_t a0 = vld1q_u8(q0 + 0), a1 = vld1q_u8(q0 + 16);
            uint8x16_t b0 = vld1q_u8(q1 + 0), b1 = vld1q_u8(q1 + 16);
            const int j2 = 2 * j;

            /* Unpack and consume lo half FIRST (avoids NEON register spills!) */
            int32x4_t al01 = vdupq_n_s32(0), al23 = vdupq_n_s32(0);
            I8MM_ACC16_2X4(al01, al23,
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a0, m4b), vandq_u8(vshlq_n_u8(h00, 4), c16))),
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b0, m4b), vandq_u8(vshlq_n_u8(h10, 4), c16))),
                vld1q_s8(p0 +  0), vld1q_s8(p1 +  0), vld1q_s8(p2 +  0), vld1q_s8(p3 +  0));
            I8MM_ACC16_2X4(al01, al23,
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a1, m4b), vandq_u8(vshlq_n_u8(h01, 4), c16))),
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b1, m4b), vandq_u8(vshlq_n_u8(h11, 4), c16))),
                vld1q_s8(p0 + 16), vld1q_s8(p1 + 16), vld1q_s8(p2 + 16), vld1q_s8(p3 + 16));
            si0 = vmlaq_n_s32(si0, vcombine_s32(vget_low_s32(al01),  vget_low_s32(al23)),  (int32_t)sc0[j2]);
            si1 = vmlaq_n_s32(si1, vcombine_s32(vget_high_s32(al01), vget_high_s32(al23)), (int32_t)sc1[j2]);

            /* Unpack and consume hi half */
            int32x4_t ah01 = vdupq_n_s32(0), ah23 = vdupq_n_s32(0);
            I8MM_ACC16_2X4(ah01, ah23,
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a0, 4), vandq_u8(vshlq_n_u8(h00, 3), c16))),
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b0, 4), vandq_u8(vshlq_n_u8(h10, 3), c16))),
                vld1q_s8(p0 + 32), vld1q_s8(p1 + 32), vld1q_s8(p2 + 32), vld1q_s8(p3 + 32));
            I8MM_ACC16_2X4(ah01, ah23,
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a1, 4), vandq_u8(vshlq_n_u8(h01, 3), c16))),
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b1, 4), vandq_u8(vshlq_n_u8(h11, 3), c16))),
                vld1q_s8(p0 + 48), vld1q_s8(p1 + 48), vld1q_s8(p2 + 48), vld1q_s8(p3 + 48));
            h00 = vshrq_n_u8(h00, 2); h01 = vshrq_n_u8(h01, 2);
            h10 = vshrq_n_u8(h10, 2); h11 = vshrq_n_u8(h11, 2);
            si0 = vmlaq_n_s32(si0, vcombine_s32(vget_low_s32(ah01),  vget_low_s32(ah23)),  (int32_t)sc0[j2 + 1]);
            si1 = vmlaq_n_s32(si1, vcombine_s32(vget_high_s32(ah01), vget_high_s32(ah23)), (int32_t)sc1[j2 + 1]);

            int32x4_t vbsl = {
                (int32_t)x0[i].bsums[4*j+0] + (int32_t)x0[i].bsums[4*j+1],
                (int32_t)x1[i].bsums[4*j+0] + (int32_t)x1[i].bsums[4*j+1],
                (int32_t)x2[i].bsums[4*j+0] + (int32_t)x2[i].bsums[4*j+1],
                (int32_t)x3[i].bsums[4*j+0] + (int32_t)x3[i].bsums[4*j+1],
            };
            int32x4_t vbsh = {
                (int32_t)x0[i].bsums[4*j+2] + (int32_t)x0[i].bsums[4*j+3],
                (int32_t)x1[i].bsums[4*j+2] + (int32_t)x1[i].bsums[4*j+3],
                (int32_t)x2[i].bsums[4*j+2] + (int32_t)x2[i].bsums[4*j+3],
                (int32_t)x3[i].bsums[4*j+2] + (int32_t)x3[i].bsums[4*j+3],
            };
            sm0 = vmlaq_n_s32(sm0, vbsl, (int32_t)mn0[j2]);
            sm1 = vmlaq_n_s32(sm1, vbsl, (int32_t)mn1[j2]);
            sm0 = vmlaq_n_s32(sm0, vbsh, (int32_t)mn0[j2 + 1]);
            sm1 = vmlaq_n_s32(sm1, vbsh, (int32_t)mn1[j2 + 1]);

            q0 += 32; q1 += 32; p0 += 64; p1 += 64; p2 += 64; p3 += 64;
        }
        float32x4_t xd = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        sf0 = vfmaq_f32(sf0, vcvtq_f32_s32(si0), vmulq_n_f32(xd, q4_fp16_to_fp32(w0[i].d)));
        sf0 = vfmsq_f32(sf0, vcvtq_f32_s32(sm0), vmulq_n_f32(xd, q4_fp16_to_fp32(w0[i].dmin)));
        sf1 = vfmaq_f32(sf1, vcvtq_f32_s32(si1), vmulq_n_f32(xd, q4_fp16_to_fp32(w1[i].d)));
        sf1 = vfmsq_f32(sf1, vcvtq_f32_s32(sm1), vmulq_n_f32(xd, q4_fp16_to_fp32(w1[i].dmin)));
    }
    vst1q_f32(out0, sf0);
    vst1q_f32(out1, sf1);
}

/* Hardware ARMv8.6 I8MM 2x2 & 2x4 GEMM tiles for Q6_K (410 MB ssm_out + QSA attn!) */
static inline void vec_dot_q6_k_2x2_i8mm(
    int k,
    const q4_block_q6_k_t * restrict w0, const q4_block_q6_k_t * restrict w1,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1,
    float out0[2], float out1[2]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F), m2b = vdupq_n_u8(0x03);
    const int8x16_t sub32 = vdupq_n_s8(32);
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&w0[i + 2], 0, 1);
            __builtin_prefetch(&w1[i + 2], 0, 1);
        }
        const uint8_t *ql0_p = w0[i].ql, *qh0_p = w0[i].qh;
        const uint8_t *ql1_p = w1[i].ql, *qh1_p = w1[i].qh;
        const int8_t  *sc0 = w0[i].scales, *sc1 = w1[i].scales;
        const int8_t  *p0 = x0[i].qs, *p1 = x1[i].qs;
        int32x4_t isum = vdupq_n_s32(0);

        for (int n = 0; n < 2; n++) {
            for (int is = 0; is < 2; is++) {
                const int off = is * 16;
                uint8x16_t a_l0 = vld1q_u8(ql0_p + off), a_l1 = vld1q_u8(ql0_p + 32 + off), a_h = vld1q_u8(qh0_p + off);
                uint8x16_t b_l0 = vld1q_u8(ql1_p + off), b_l1 = vld1q_u8(ql1_p + 32 + off), b_h = vld1q_u8(qh1_p + off);

                #define Q6K_2X2_CHUNK(qa, qb, OF, SK) do { \
                    int32x4_t acc_ = vdupq_n_s32(0); \
                    I8MM_ACC16_2X2(acc_, (qa), (qb), vld1q_s8(p0 + (OF) + off), vld1q_s8(p1 + (OF) + off)); \
                    int32x4_t vsc_ = { (int32_t)sc0[is + (SK)], (int32_t)sc0[is + (SK)], (int32_t)sc1[is + (SK)], (int32_t)sc1[is + (SK)] }; \
                    isum = vmlaq_s32(isum, acc_, vsc_); \
                } while (0)

                Q6K_2X2_CHUNK(
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_l0, m4b), vshlq_n_u8(vandq_u8(a_h, m2b), 4))), sub32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_l0, m4b), vshlq_n_u8(vandq_u8(b_h, m2b), 4))), sub32),
                    0, 0);
                Q6K_2X2_CHUNK(
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_l1, m4b), vshlq_n_u8(vandq_u8(vshrq_n_u8(a_h, 2), m2b), 4))), sub32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_l1, m4b), vshlq_n_u8(vandq_u8(vshrq_n_u8(b_h, 2), m2b), 4))), sub32),
                    32, 2);
                Q6K_2X2_CHUNK(
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(a_h, 4), m2b), 4))), sub32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(b_h, 4), m2b), 4))), sub32),
                    64, 4);
                Q6K_2X2_CHUNK(
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_l1, 4), vshlq_n_u8(vshrq_n_u8(a_h, 6), 4))), sub32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_l1, 4), vshlq_n_u8(vshrq_n_u8(b_h, 6), 4))), sub32),
                    96, 6);
                #undef Q6K_2X2_CHUNK
            }
            ql0_p += 64; qh0_p += 32; sc0 += 8;
            ql1_p += 64; qh1_p += 32; sc1 += 8;
            p0 += 128; p1 += 128;
        }
        float xd0 = x0[i].d, xd1 = x1[i].d;
        float wd0 = q4_fp16_to_fp32(w0[i].d), wd1 = q4_fp16_to_fp32(w1[i].d);
        float32x4_t vd = { wd0 * xd0, wd0 * xd1, wd1 * xd0, wd1 * xd1 };
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), vd);
    }
    float tmp[4];
    vst1q_f32(tmp, sumf);
    out0[0] = tmp[0]; out0[1] = tmp[1];
    out1[0] = tmp[2]; out1[1] = tmp[3];
}

static inline void vec_dot_q6_k_2x4_i8mm(
    int k,
    const q4_block_q6_k_t * restrict w0, const q4_block_q6_k_t * restrict w1,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1,
    const q4_block_q8_k_t * restrict x2, const q4_block_q8_k_t * restrict x3,
    float out0[4], float out1[4]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F), m2b = vdupq_n_u8(0x03);
    const int8x16_t sub32 = vdupq_n_s8(32);
    float32x4_t sf0 = vdupq_n_f32(0.0f), sf1 = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            __builtin_prefetch(&w0[i + 2], 0, 1);
            __builtin_prefetch(&w1[i + 2], 0, 1);
        }
        const uint8_t *ql0_p = w0[i].ql, *qh0_p = w0[i].qh;
        const uint8_t *ql1_p = w1[i].ql, *qh1_p = w1[i].qh;
        const int8_t  *sc0 = w0[i].scales, *sc1 = w1[i].scales;
        const int8_t  *p0 = x0[i].qs, *p1 = x1[i].qs, *p2 = x2[i].qs, *p3 = x3[i].qs;
        int32x4_t si0 = vdupq_n_s32(0), si1 = vdupq_n_s32(0);

        for (int n = 0; n < 2; n++) {
            for (int is = 0; is < 2; is++) {
                const int off = is * 16;
                uint8x16_t a_l0 = vld1q_u8(ql0_p + off), a_l1 = vld1q_u8(ql0_p + 32 + off), a_h = vld1q_u8(qh0_p + off);
                uint8x16_t b_l0 = vld1q_u8(ql1_p + off), b_l1 = vld1q_u8(ql1_p + 32 + off), b_h = vld1q_u8(qh1_p + off);

                #define Q6K_2X4_CHUNK(qa, qb, OF, SK) do { \
                    int32x4_t a01_ = vdupq_n_s32(0), a23_ = vdupq_n_s32(0); \
                    I8MM_ACC16_2X4(a01_, a23_, (qa), (qb), \
                                   vld1q_s8(p0 + (OF) + off), vld1q_s8(p1 + (OF) + off), \
                                   vld1q_s8(p2 + (OF) + off), vld1q_s8(p3 + (OF) + off)); \
                    si0 = vmlaq_n_s32(si0, vcombine_s32(vget_low_s32(a01_),  vget_low_s32(a23_)),  (int32_t)sc0[is + (SK)]); \
                    si1 = vmlaq_n_s32(si1, vcombine_s32(vget_high_s32(a01_), vget_high_s32(a23_)), (int32_t)sc1[is + (SK)]); \
                } while (0)

                Q6K_2X4_CHUNK(
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_l0, m4b), vshlq_n_u8(vandq_u8(a_h, m2b), 4))), sub32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_l0, m4b), vshlq_n_u8(vandq_u8(b_h, m2b), 4))), sub32),
                    0, 0);
                Q6K_2X4_CHUNK(
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_l1, m4b), vshlq_n_u8(vandq_u8(vshrq_n_u8(a_h, 2), m2b), 4))), sub32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_l1, m4b), vshlq_n_u8(vandq_u8(vshrq_n_u8(b_h, 2), m2b), 4))), sub32),
                    32, 2);
                Q6K_2X4_CHUNK(
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(a_h, 4), m2b), 4))), sub32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(b_h, 4), m2b), 4))), sub32),
                    64, 4);
                Q6K_2X4_CHUNK(
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_l1, 4), vshlq_n_u8(vshrq_n_u8(a_h, 6), 4))), sub32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_l1, 4), vshlq_n_u8(vshrq_n_u8(b_h, 6), 4))), sub32),
                    96, 6);
                #undef Q6K_2X4_CHUNK
            }
            ql0_p += 64; qh0_p += 32; sc0 += 8;
            ql1_p += 64; qh1_p += 32; sc1 += 8;
            p0 += 128; p1 += 128; p2 += 128; p3 += 128;
        }
        float32x4_t xd = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        sf0 = vfmaq_f32(sf0, vcvtq_f32_s32(si0), vmulq_n_f32(xd, q4_fp16_to_fp32(w0[i].d)));
        sf1 = vfmaq_f32(sf1, vcvtq_f32_s32(si1), vmulq_n_f32(xd, q4_fp16_to_fp32(w1[i].d)));
    }
    vst1q_f32(out0, sf0);
    vst1q_f32(out1, sf1);
}

/* Hardware ARMv8.6 I8MM 2x2 & 2x4 GEMM tiles for IQ2_XXS & IQ2_XS (routed MoE in prefill & MTP!) */
static inline void vec_dot_iq2_xxs_2x2_i8mm(
    int k,
    const q4_block_iq2_xxs_t * restrict w0, const q4_block_iq2_xxs_t * restrict w1,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1,
    float out0[2], float out1[2]) {
    const int nb = k / QK_K;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const int8_t *p0 = x0[i].qs, *p1 = x1[i].qs;
        int32x4_t isum = vdupq_n_s32(0);
        for (int ib32 = 0; ib32 < 8; ib32++) {
            uint32_t a0[2], a1[2];
            memcpy(a0, w0[i].qs + 4 * ib32, 8);
            memcpy(a1, w1[i].qs + 4 * ib32, 8);
            const uint8_t *g0 = (const uint8_t *)a0, *g1 = (const uint8_t *)a1;

            int8x16_t r0_a = neon_apply_signs16_7(q4_iq2xxs_grid[g0[0]], q4_iq2xxs_grid[g0[1]], (a0[1] >>  0) & 127, (a0[1] >>  7) & 127);
            int8x16_t r0_b = neon_apply_signs16_7(q4_iq2xxs_grid[g0[2]], q4_iq2xxs_grid[g0[3]], (a0[1] >> 14) & 127, (a0[1] >> 21) & 127);
            int8x16_t r1_a = neon_apply_signs16_7(q4_iq2xxs_grid[g1[0]], q4_iq2xxs_grid[g1[1]], (a1[1] >>  0) & 127, (a1[1] >>  7) & 127);
            int8x16_t r1_b = neon_apply_signs16_7(q4_iq2xxs_grid[g1[2]], q4_iq2xxs_grid[g1[3]], (a1[1] >> 14) & 127, (a1[1] >> 21) & 127);

            int32x4_t acc = vdupq_n_s32(0);
            I8MM_ACC16_2X2(acc, r0_a, r1_a, vld1q_s8(p0 +  0), vld1q_s8(p1 +  0));
            I8MM_ACC16_2X2(acc, r0_b, r1_b, vld1q_s8(p0 + 16), vld1q_s8(p1 + 16));
            int32_t s0 = 1 + 2 * (int32_t)(a0[1] >> 28);
            int32_t s1 = 1 + 2 * (int32_t)(a1[1] >> 28);
            int32x4_t vsc = { s0, s0, s1, s1 };
            isum = vmlaq_s32(isum, acc, vsc);
            p0 += 32; p1 += 32;
        }
        float xd0 = x0[i].d, xd1 = x1[i].d;
        float wd0 = q4_fp16_to_fp32(w0[i].d) * 0.125f, wd1 = q4_fp16_to_fp32(w1[i].d) * 0.125f;
        float32x4_t vd = { wd0 * xd0, wd0 * xd1, wd1 * xd0, wd1 * xd1 };
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), vd);
    }
    float tmp[4];
    vst1q_f32(tmp, sumf);
    out0[0] = tmp[0]; out0[1] = tmp[1];
    out1[0] = tmp[2]; out1[1] = tmp[3];
}

static inline void vec_dot_iq2_xxs_2x4_i8mm(
    int k,
    const q4_block_iq2_xxs_t * restrict w0, const q4_block_iq2_xxs_t * restrict w1,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1,
    const q4_block_q8_k_t * restrict x2, const q4_block_q8_k_t * restrict x3,
    float out0[4], float out1[4]) {
    const int nb = k / QK_K;
    float32x4_t sf0 = vdupq_n_f32(0.0f), sf1 = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const int8_t *p0 = x0[i].qs, *p1 = x1[i].qs, *p2 = x2[i].qs, *p3 = x3[i].qs;
        int32x4_t si0 = vdupq_n_s32(0), si1 = vdupq_n_s32(0);
        for (int ib32 = 0; ib32 < 8; ib32++) {
            uint32_t a0[2], a1[2];
            memcpy(a0, w0[i].qs + 4 * ib32, 8);
            memcpy(a1, w1[i].qs + 4 * ib32, 8);
            const uint8_t *g0 = (const uint8_t *)a0, *g1 = (const uint8_t *)a1;

            int8x16_t r0_a = neon_apply_signs16_7(q4_iq2xxs_grid[g0[0]], q4_iq2xxs_grid[g0[1]], (a0[1] >>  0) & 127, (a0[1] >>  7) & 127);
            int8x16_t r0_b = neon_apply_signs16_7(q4_iq2xxs_grid[g0[2]], q4_iq2xxs_grid[g0[3]], (a0[1] >> 14) & 127, (a0[1] >> 21) & 127);
            int8x16_t r1_a = neon_apply_signs16_7(q4_iq2xxs_grid[g1[0]], q4_iq2xxs_grid[g1[1]], (a1[1] >>  0) & 127, (a1[1] >>  7) & 127);
            int8x16_t r1_b = neon_apply_signs16_7(q4_iq2xxs_grid[g1[2]], q4_iq2xxs_grid[g1[3]], (a1[1] >> 14) & 127, (a1[1] >> 21) & 127);

            int32x4_t a01 = vdupq_n_s32(0), a23 = vdupq_n_s32(0);
            I8MM_ACC16_2X4(a01, a23, r0_a, r1_a, vld1q_s8(p0 +  0), vld1q_s8(p1 +  0), vld1q_s8(p2 +  0), vld1q_s8(p3 +  0));
            I8MM_ACC16_2X4(a01, a23, r0_b, r1_b, vld1q_s8(p0 + 16), vld1q_s8(p1 + 16), vld1q_s8(p2 + 16), vld1q_s8(p3 + 16));

            si0 = vmlaq_n_s32(si0, vcombine_s32(vget_low_s32(a01),  vget_low_s32(a23)),  1 + 2 * (int32_t)(a0[1] >> 28));
            si1 = vmlaq_n_s32(si1, vcombine_s32(vget_high_s32(a01), vget_high_s32(a23)), 1 + 2 * (int32_t)(a1[1] >> 28));
            p0 += 32; p1 += 32; p2 += 32; p3 += 32;
        }
        float32x4_t xd = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        sf0 = vfmaq_f32(sf0, vcvtq_f32_s32(si0), vmulq_n_f32(xd, q4_fp16_to_fp32(w0[i].d) * 0.125f));
        sf1 = vfmaq_f32(sf1, vcvtq_f32_s32(si1), vmulq_n_f32(xd, q4_fp16_to_fp32(w1[i].d) * 0.125f));
    }
    vst1q_f32(out0, sf0);
    vst1q_f32(out1, sf1);
}

static inline void vec_dot_iq2_xs_2x2_i8mm(
    int k,
    const q4_block_iq2_xs_t * restrict w0, const q4_block_iq2_xs_t * restrict w1,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1,
    float out0[2], float out1[2]) {
    const int nb = k / QK_K;
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const int8_t *p0 = x0[i].qs, *p1 = x1[i].qs;
        int32x4_t isum = vdupq_n_s32(0);
        for (int ib32 = 0; ib32 < 8; ib32++) {
            const uint16_t *q0 = w0[i].qs + 4 * ib32;
            const uint16_t *q1 = w1[i].qs + 4 * ib32;
            int8x16_t r0_a = neon_apply_signs16_7(q4_iq2xs_grid[q0[0]&511], q4_iq2xs_grid[q0[1]&511], q0[0]>>9, q0[1]>>9);
            int8x16_t r0_b = neon_apply_signs16_7(q4_iq2xs_grid[q0[2]&511], q4_iq2xs_grid[q0[3]&511], q0[2]>>9, q0[3]>>9);
            int8x16_t r1_a = neon_apply_signs16_7(q4_iq2xs_grid[q1[0]&511], q4_iq2xs_grid[q1[1]&511], q1[0]>>9, q1[1]>>9);
            int8x16_t r1_b = neon_apply_signs16_7(q4_iq2xs_grid[q1[2]&511], q4_iq2xs_grid[q1[3]&511], q1[2]>>9, q1[3]>>9);

            int32x4_t al = vdupq_n_s32(0), ah = vdupq_n_s32(0);
            I8MM_ACC16_2X2(al, r0_a, r1_a, vld1q_s8(p0 +  0), vld1q_s8(p1 +  0));
            I8MM_ACC16_2X2(ah, r0_b, r1_b, vld1q_s8(p0 + 16), vld1q_s8(p1 + 16));

            int32_t s0l = 1 + 2 * (int32_t)(w0[i].scales[ib32] & 0xF);
            int32_t s0h = 1 + 2 * (int32_t)(w0[i].scales[ib32] >>  4);
            int32_t s1l = 1 + 2 * (int32_t)(w1[i].scales[ib32] & 0xF);
            int32_t s1h = 1 + 2 * (int32_t)(w1[i].scales[ib32] >>  4);
            int32x4_t vscl = { s0l, s0l, s1l, s1l };
            int32x4_t vsch = { s0h, s0h, s1h, s1h };
            isum = vmlaq_s32(isum, al, vscl);
            isum = vmlaq_s32(isum, ah, vsch);
            p0 += 32; p1 += 32;
        }
        float xd0 = x0[i].d, xd1 = x1[i].d;
        float wd0 = q4_fp16_to_fp32(w0[i].d) * 0.125f, wd1 = q4_fp16_to_fp32(w1[i].d) * 0.125f;
        float32x4_t vd = { wd0 * xd0, wd0 * xd1, wd1 * xd0, wd1 * xd1 };
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(isum), vd);
    }
    float tmp[4];
    vst1q_f32(tmp, sumf);
    out0[0] = tmp[0]; out0[1] = tmp[1];
    out1[0] = tmp[2]; out1[1] = tmp[3];
}

static inline void vec_dot_iq2_xs_2x4_i8mm(
    int k,
    const q4_block_iq2_xs_t * restrict w0, const q4_block_iq2_xs_t * restrict w1,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1,
    const q4_block_q8_k_t * restrict x2, const q4_block_q8_k_t * restrict x3,
    float out0[4], float out1[4]) {
    const int nb = k / QK_K;
    float32x4_t sf0 = vdupq_n_f32(0.0f), sf1 = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const int8_t *p0 = x0[i].qs, *p1 = x1[i].qs, *p2 = x2[i].qs, *p3 = x3[i].qs;
        int32x4_t si0 = vdupq_n_s32(0), si1 = vdupq_n_s32(0);
        for (int ib32 = 0; ib32 < 8; ib32++) {
            const uint16_t *q0 = w0[i].qs + 4 * ib32;
            const uint16_t *q1 = w1[i].qs + 4 * ib32;
            int8x16_t r0_a = neon_apply_signs16_7(q4_iq2xs_grid[q0[0]&511], q4_iq2xs_grid[q0[1]&511], q0[0]>>9, q0[1]>>9);
            int8x16_t r0_b = neon_apply_signs16_7(q4_iq2xs_grid[q0[2]&511], q4_iq2xs_grid[q0[3]&511], q0[2]>>9, q0[3]>>9);
            int8x16_t r1_a = neon_apply_signs16_7(q4_iq2xs_grid[q1[0]&511], q4_iq2xs_grid[q1[1]&511], q1[0]>>9, q1[1]>>9);
            int8x16_t r1_b = neon_apply_signs16_7(q4_iq2xs_grid[q1[2]&511], q4_iq2xs_grid[q1[3]&511], q1[2]>>9, q1[3]>>9);

            int32x4_t al01 = vdupq_n_s32(0), al23 = vdupq_n_s32(0);
            int32x4_t ah01 = vdupq_n_s32(0), ah23 = vdupq_n_s32(0);
            I8MM_ACC16_2X4(al01, al23, r0_a, r1_a, vld1q_s8(p0 +  0), vld1q_s8(p1 +  0), vld1q_s8(p2 +  0), vld1q_s8(p3 +  0));
            I8MM_ACC16_2X4(ah01, ah23, r0_b, r1_b, vld1q_s8(p0 + 16), vld1q_s8(p1 + 16), vld1q_s8(p2 + 16), vld1q_s8(p3 + 16));

            si0 = vmlaq_n_s32(si0, vcombine_s32(vget_low_s32(al01),  vget_low_s32(al23)),  1 + 2 * (int32_t)(w0[i].scales[ib32] & 0xF));
            si1 = vmlaq_n_s32(si1, vcombine_s32(vget_high_s32(al01), vget_high_s32(al23)), 1 + 2 * (int32_t)(w1[i].scales[ib32] & 0xF));
            si0 = vmlaq_n_s32(si0, vcombine_s32(vget_low_s32(ah01),  vget_low_s32(ah23)),  1 + 2 * (int32_t)(w0[i].scales[ib32] >>  4));
            si1 = vmlaq_n_s32(si1, vcombine_s32(vget_high_s32(ah01), vget_high_s32(ah23)), 1 + 2 * (int32_t)(w1[i].scales[ib32] >>  4));
            p0 += 32; p1 += 32; p2 += 32; p3 += 32;
        }
        float32x4_t xd = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
        sf0 = vfmaq_f32(sf0, vcvtq_f32_s32(si0), vmulq_n_f32(xd, q4_fp16_to_fp32(w0[i].d) * 0.125f));
        sf1 = vfmaq_f32(sf1, vcvtq_f32_s32(si1), vmulq_n_f32(xd, q4_fp16_to_fp32(w1[i].d) * 0.125f));
    }
    vst1q_f32(out0, sf0);
    vst1q_f32(out1, sf1);
}
#endif

static inline void vec_dot_iq4_nl_1x4(
    int k,
    const q4_block_iq4_nl_t * restrict w,
    const q4_block_q8_0_t * restrict x0,
    const q4_block_q8_0_t * restrict x1,
    const q4_block_q8_0_t * restrict x2,
    const q4_block_q8_0_t * restrict x3,
    float out[4]) {
    const int nb = k / QK4_NL;
    const int8x16_t lut = vld1q_s8(q4_kvalues_iq4nl);
    const uint8x16_t low_mask = vdupq_n_u8(0x0F);
    float32x4_t sumf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        uint8x16_t raw = vld1q_u8(w[i].qs);
        int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(raw, low_mask));
        int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x0[i].qs)), w1, vld1q_s8(x0[i].qs + 16));
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x1[i].qs)), w1, vld1q_s8(x1[i].qs + 16));
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x2[i].qs)), w1, vld1q_s8(x2[i].qs + 16));
        int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x3[i].qs)), w1, vld1q_s8(x3[i].qs + 16));
        float32x4_t dv = vmulq_n_f32(neon_load_4_fp16(x0[i].d, x1[i].d, x2[i].d, x3[i].d), q4_fp16_to_fp32(w[i].d));
        sumf = vfmaq_f32(sumf, vcvtq_f32_s32(neon_hsum4_s32(a0, a1, a2, a3)), dv);
    }
    vst1q_f32(out, sumf);
}

static inline void vec_dot_bf16_1x4(
    int k, const uint16_t * restrict w,
    const float * restrict x0, const float * restrict x1,
    const float * restrict x2, const float * restrict x3,
    float out[4]) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 7 < k; i += 8) {
        uint16x8_t b = vld1q_u16(w + i);
        float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
        float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16));
        a0 = vfmaq_f32(vfmaq_f32(a0, f0, vld1q_f32(x0 + i)), f1, vld1q_f32(x0 + i + 4));
        a1 = vfmaq_f32(vfmaq_f32(a1, f0, vld1q_f32(x1 + i)), f1, vld1q_f32(x1 + i + 4));
        a2 = vfmaq_f32(vfmaq_f32(a2, f0, vld1q_f32(x2 + i)), f1, vld1q_f32(x2 + i + 4));
        a3 = vfmaq_f32(vfmaq_f32(a3, f0, vld1q_f32(x3 + i)), f1, vld1q_f32(x3 + i + 4));
    }
    float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
    for (; i < k; i++) {
        float wf = q4_bf16_to_fp32(w[i]);
        s0 += wf * x0[i]; s1 += wf * x1[i]; s2 += wf * x2[i]; s3 += wf * x3[i];
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline void vec_dot_f16_1x4(
    int k, const uint16_t * restrict w,
    const float * restrict x0, const float * restrict x1,
    const float * restrict x2, const float * restrict x3,
    float out[4]) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 7 < k; i += 8) {
        float16x8_t h = vld1q_f16((const __fp16 *)(w + i));
        float32x4_t f0 = vcvt_f32_f16(vget_low_f16(h));
        float32x4_t f1 = vcvt_f32_f16(vget_high_f16(h));
        a0 = vfmaq_f32(vfmaq_f32(a0, f0, vld1q_f32(x0 + i)), f1, vld1q_f32(x0 + i + 4));
        a1 = vfmaq_f32(vfmaq_f32(a1, f0, vld1q_f32(x1 + i)), f1, vld1q_f32(x1 + i + 4));
        a2 = vfmaq_f32(vfmaq_f32(a2, f0, vld1q_f32(x2 + i)), f1, vld1q_f32(x2 + i + 4));
        a3 = vfmaq_f32(vfmaq_f32(a3, f0, vld1q_f32(x3 + i)), f1, vld1q_f32(x3 + i + 4));
    }
    float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
    for (; i < k; i++) {
        float wf = q4_fp16_to_fp32(w[i]);
        s0 += wf * x0[i]; s1 += wf * x1[i]; s2 += wf * x2[i]; s3 += wf * x3[i];
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static inline void vec_dot_f32_1x4(
    int k, const float * restrict w,
    const float * restrict x0, const float * restrict x1,
    const float * restrict x2, const float * restrict x3,
    float out[4]) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    float32x4_t b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 7 < k; i += 8) {
        float32x4_t wf0 = vld1q_f32(w + i + 0);
        float32x4_t wf1 = vld1q_f32(w + i + 4);
        a0 = vfmaq_f32(a0, wf0, vld1q_f32(x0 + i + 0));
        a1 = vfmaq_f32(a1, wf0, vld1q_f32(x1 + i + 0));
        a2 = vfmaq_f32(a2, wf0, vld1q_f32(x2 + i + 0));
        a3 = vfmaq_f32(a3, wf0, vld1q_f32(x3 + i + 0));
        b0 = vfmaq_f32(b0, wf1, vld1q_f32(x0 + i + 4));
        b1 = vfmaq_f32(b1, wf1, vld1q_f32(x1 + i + 4));
        b2 = vfmaq_f32(b2, wf1, vld1q_f32(x2 + i + 4));
        b3 = vfmaq_f32(b3, wf1, vld1q_f32(x3 + i + 4));
    }
    a0 = vaddq_f32(a0, b0); a1 = vaddq_f32(a1, b1);
    a2 = vaddq_f32(a2, b2); a3 = vaddq_f32(a3, b3);
    float32x4_t sum = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
    vst1q_f32(out, sum);
    for (; i < k; i++) {
        float wf = w[i];
        out[0] += wf * x0[i]; out[1] += wf * x1[i]; out[2] += wf * x2[i]; out[3] += wf * x3[i];
    }
}

/* Dedicated unpack-once 1x2 and 1x3 NEON DotProd kernels for B=2 (MTP 1D) & B=3 (MTP 2D)
 * Unpacks every weight block ONCE from RAM instead of 2x/3x, slashing verify bandwidth & CPU! */
static inline void vec_dot_q4_k_1x2(
    int k, const q4_block_q4_k_t * restrict w,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1, float out[2]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) __builtin_prefetch(&w[i + 2], 0, 1);
        const float wd = q4_fp16_to_fp32(w[i].d), wdmin = q4_fp16_to_fp32(w[i].dmin);
        const uint8_t *q4 = w[i].qs;
        const int8_t *p0 = x0[i].qs, *p1 = x1[i].qs;
        int32_t si0 = 0, si1 = 0, sm0 = 0, sm1 = 0;
        uint8_t sc[8], mn[8];
        unpack_k4_scales(w[i].scales, sc, mn);
        for (int j = 0; j < 4; j++) {
            uint8x16_t b0 = vld1q_u8(q4 + 0), b1 = vld1q_u8(q4 + 16);
            int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(b0, m4b));
            int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(b1, m4b));
            int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
            int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
            int32x4_t l0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(p0 +  0)), lo1, vld1q_s8(p0 + 16));
            int32x4_t l1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(p1 +  0)), lo1, vld1q_s8(p1 + 16));
            int32x4_t h0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(p0 + 32)), hi1, vld1q_s8(p0 + 48));
            int32x4_t h1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(p1 + 32)), hi1, vld1q_s8(p1 + 48));
            si0 += vaddvq_s32(l0) * (int32_t)sc[2*j+0] + vaddvq_s32(h0) * (int32_t)sc[2*j+1];
            si1 += vaddvq_s32(l1) * (int32_t)sc[2*j+0] + vaddvq_s32(h1) * (int32_t)sc[2*j+1];
            sm0 += (x0[i].bsums[4*j+0] + x0[i].bsums[4*j+1]) * (int32_t)mn[2*j+0] + (x0[i].bsums[4*j+2] + x0[i].bsums[4*j+3]) * (int32_t)mn[2*j+1];
            sm1 += (x1[i].bsums[4*j+0] + x1[i].bsums[4*j+1]) * (int32_t)mn[2*j+0] + (x1[i].bsums[4*j+2] + x1[i].bsums[4*j+3]) * (int32_t)mn[2*j+1];
            q4 += 32; p0 += 64; p1 += 64;
        }
        s0 += (float)si0 * (wd * x0[i].d) - (float)sm0 * (wdmin * x0[i].d);
        s1 += (float)si1 * (wd * x1[i].d) - (float)sm1 * (wdmin * x1[i].d);
    }
    out[0] = s0; out[1] = s1;
}

static inline void vec_dot_q5_k_1x2(
    int k, const q4_block_q5_k_t * restrict w,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1, float out[2]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F), c16 = vdupq_n_u8(16);
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) __builtin_prefetch(&w[i + 2], 0, 1);
        const float wd = q4_fp16_to_fp32(w[i].d), wdmin = q4_fp16_to_fp32(w[i].dmin);
        const uint8_t *ql = w[i].qs;
        uint8x16_t h0 = vld1q_u8(w[i].qh + 0), h1 = vld1q_u8(w[i].qh + 16);
        const int8_t *p0 = x0[i].qs, *p1 = x1[i].qs;
        int32_t si0 = 0, si1 = 0, sm0 = 0, sm1 = 0;
        uint8_t sc[8], mn[8];
        unpack_k4_scales(w[i].scales, sc, mn);
        for (int j = 0; j < 4; j++) {
            uint8x16_t b0 = vld1q_u8(ql + 0), b1 = vld1q_u8(ql + 16);
            int8x16_t lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b0, m4b), vandq_u8(vshlq_n_u8(h0, 4), c16)));
            int8x16_t lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b1, m4b), vandq_u8(vshlq_n_u8(h1, 4), c16)));
            int8x16_t hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b0, 4), vandq_u8(vshlq_n_u8(h0, 3), c16)));
            int8x16_t hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b1, 4), vandq_u8(vshlq_n_u8(h1, 3), c16)));
            h0 = vshrq_n_u8(h0, 2); h1 = vshrq_n_u8(h1, 2);
            int32x4_t l0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(p0 +  0)), lo1, vld1q_s8(p0 + 16));
            int32x4_t l1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(p1 +  0)), lo1, vld1q_s8(p1 + 16));
            int32x4_t r0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(p0 + 32)), hi1, vld1q_s8(p0 + 48));
            int32x4_t r1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(p1 + 32)), hi1, vld1q_s8(p1 + 48));
            si0 += vaddvq_s32(l0) * (int32_t)sc[2*j+0] + vaddvq_s32(r0) * (int32_t)sc[2*j+1];
            si1 += vaddvq_s32(l1) * (int32_t)sc[2*j+0] + vaddvq_s32(r1) * (int32_t)sc[2*j+1];
            sm0 += (x0[i].bsums[4*j+0] + x0[i].bsums[4*j+1]) * (int32_t)mn[2*j+0] + (x0[i].bsums[4*j+2] + x0[i].bsums[4*j+3]) * (int32_t)mn[2*j+1];
            sm1 += (x1[i].bsums[4*j+0] + x1[i].bsums[4*j+1]) * (int32_t)mn[2*j+0] + (x1[i].bsums[4*j+2] + x1[i].bsums[4*j+3]) * (int32_t)mn[2*j+1];
            ql += 32; p0 += 64; p1 += 64;
        }
        s0 += (float)si0 * (wd * x0[i].d) - (float)sm0 * (wdmin * x0[i].d);
        s1 += (float)si1 * (wd * x1[i].d) - (float)sm1 * (wdmin * x1[i].d);
    }
    out[0] = s0; out[1] = s1;
}

static inline void vec_dot_q6_k_1x2(
    int k, const q4_block_q6_k_t * restrict w,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1, float out[2]) {
    const int nb = k / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0F), m2b = vdupq_n_u8(0x03);
    const int8x16_t sub32 = vdupq_n_s8(32);
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = 0; i < nb; i++) {
        if (i + 2 < nb) __builtin_prefetch(&w[i + 2], 0, 1);
        const float wd = q4_fp16_to_fp32(w[i].d);
        const uint8_t *ql = w[i].ql, *qh = w[i].qh;
        const int8_t *sc = w[i].scales;
        const int8_t *p0 = x0[i].qs, *p1 = x1[i].qs;
        /* Lanes [0, 2] accumulate token 0; lanes [1, 3] accumulate token 1! */
        int32x4_t acc = vdupq_n_s32(0);
        for (int n = 0; n < 2; n++) {
            for (int is = 0; is < 2; is++) {
                int off = is * 16;
                uint8x16_t ql0 = vld1q_u8(ql + off), ql1 = vld1q_u8(ql + 32 + off), qhv = vld1q_u8(qh + off);
                int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4b), vshlq_n_u8(vandq_u8(qhv, m2b), 4))), sub32);
                int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4b), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m2b), 4))), sub32);
                int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m2b), 4))), sub32);
                int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), sub32);

                int32x4_t d10 = vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(p0 +  0 + off));
                int32x4_t d11 = vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(p1 +  0 + off));
                int32x4_t d20 = vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(p0 + 32 + off));
                int32x4_t d21 = vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(p1 + 32 + off));
                int32_t sc12[4] = { (int32_t)sc[is + 0], (int32_t)sc[is + 0], (int32_t)sc[is + 2], (int32_t)sc[is + 2] };
                acc = vmlaq_s32(acc, neon_hsum4_s32(d10, d11, d20, d21), vld1q_s32(sc12));

                int32x4_t d30 = vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(p0 + 64 + off));
                int32x4_t d31 = vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(p1 + 64 + off));
                int32x4_t d40 = vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(p0 + 96 + off));
                int32x4_t d41 = vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(p1 + 96 + off));
                int32_t sc34[4] = { (int32_t)sc[is + 4], (int32_t)sc[is + 4], (int32_t)sc[is + 6], (int32_t)sc[is + 6] };
                acc = vmlaq_s32(acc, neon_hsum4_s32(d30, d31, d40, d41), vld1q_s32(sc34));
            }
            ql += 64; qh += 32; sc += 8; p0 += 128; p1 += 128;
        }
        int32_t tmp[4];
        vst1q_s32(tmp, acc);
        s0 += (float)(tmp[0] + tmp[2]) * (wd * x0[i].d);
        s1 += (float)(tmp[1] + tmp[3]) * (wd * x1[i].d);
    }
    out[0] = s0; out[1] = s1;
}

static inline void vec_dot_iq2_xxs_1x2(
    int k, const q4_block_iq2_xxs_t * restrict w,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1, float out[2]) {
    const int nb = k / QK_K;
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float wd = q4_fp16_to_fp32(w[i].d) * 0.125f;
        const int8_t *q0 = x0[i].qs, *q1 = x1[i].qs;
        int32_t is0 = 0, is1 = 0;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            uint32_t aux32[2];
            memcpy(aux32, w[i].qs + 4 * ib32, 8);
            const uint8_t *g = (const uint8_t *)aux32;
            const int32_t sc = 1 + 2 * (int32_t)(aux32[1] >> 28);
            int8x16_t w0 = neon_apply_signs16_7(q4_iq2xxs_grid[g[0]], q4_iq2xxs_grid[g[1]], (aux32[1] >>  0) & 127, (aux32[1] >>  7) & 127);
            int8x16_t w1 = neon_apply_signs16_7(q4_iq2xxs_grid[g[2]], q4_iq2xxs_grid[g[3]], (aux32[1] >> 14) & 127, (aux32[1] >> 21) & 127);
            is0 += vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q0)), w1, vld1q_s8(q0 + 16))) * sc;
            is1 += vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q1)), w1, vld1q_s8(q1 + 16))) * sc;
            q0 += 32; q1 += 32;
        }
        s0 += (float)is0 * (wd * x0[i].d);
        s1 += (float)is1 * (wd * x1[i].d);
    }
    out[0] = s0; out[1] = s1;
}

static inline void vec_dot_iq2_xs_1x2(
    int k, const q4_block_iq2_xs_t * restrict w,
    const q4_block_q8_k_t * restrict x0, const q4_block_q8_k_t * restrict x1, float out[2]) {
    const int nb = k / QK_K;
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float wd = q4_fp16_to_fp32(w[i].d) * 0.125f;
        const int8_t *q0 = x0[i].qs, *q1 = x1[i].qs;
        int32_t is0 = 0, is1 = 0;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            const uint16_t *qs = w[i].qs + 4 * ib32;
            const int32_t sc0 = 1 + 2 * (int32_t)(w[i].scales[ib32] & 0xF);
            const int32_t sc1 = 1 + 2 * (int32_t)(w[i].scales[ib32] >>  4);
            int8x16_t w0 = neon_apply_signs16_7(q4_iq2xs_grid[qs[0]&511], q4_iq2xs_grid[qs[1]&511], qs[0]>>9, qs[1]>>9);
            int8x16_t w1 = neon_apply_signs16_7(q4_iq2xs_grid[qs[2]&511], q4_iq2xs_grid[qs[3]&511], qs[2]>>9, qs[3]>>9);
            is0 += vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q0))) * sc0
                 + vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(q0 + 16))) * sc1;
            is1 += vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q1))) * sc0
                 + vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(q1 + 16))) * sc1;
            q0 += 32; q1 += 32;
        }
        s0 += (float)is0 * (wd * x0[i].d);
        s1 += (float)is1 * (wd * x1[i].d);
    }
    out[0] = s0; out[1] = s1;
}

static inline void vec_dot_f32_1x2(
    int k, const float * restrict w, const float * restrict x0, const float * restrict x1, float out[2]) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 7 < k; i += 8) {
        float32x4_t wf0 = vld1q_f32(w + i + 0);
        float32x4_t wf1 = vld1q_f32(w + i + 4);
        a0 = vfmaq_f32(a0, wf0, vld1q_f32(x0 + i + 0));
        a1 = vfmaq_f32(a1, wf0, vld1q_f32(x1 + i + 0));
        b0 = vfmaq_f32(b0, wf1, vld1q_f32(x0 + i + 4));
        b1 = vfmaq_f32(b1, wf1, vld1q_f32(x1 + i + 4));
    }
    float s0 = vaddvq_f32(vaddq_f32(a0, b0)), s1 = vaddvq_f32(vaddq_f32(a1, b1));
    for (; i < k; i++) { float wf = w[i]; s0 += wf * x0[i]; s1 += wf * x1[i]; }
    out[0] = s0; out[1] = s1;
}

static inline void vec_dot_1xN_dispatch(
    q4_dtype_t dtype, int K, const void *wp,
    const float *X_f32, const q4_block_q8_0_t *X_q8_0, const q4_block_q8_k_t *X_q8_k,
    int b0, int count, float out[4]) {
    const size_t nb80 = (size_t)(K / QK8_0);
    const size_t nb8k = (size_t)(K / QK_K);
    if (count == 2) {
        switch (dtype) {
            case Q4_DTYPE_Q4_K:
                vec_dot_q4_k_1x2(K, (const q4_block_q4_k_t *)wp, X_q8_k + (size_t)b0*nb8k, X_q8_k + (size_t)(b0+1)*nb8k, out);
                return;
            case Q4_DTYPE_Q5_K:
                vec_dot_q5_k_1x2(K, (const q4_block_q5_k_t *)wp, X_q8_k + (size_t)b0*nb8k, X_q8_k + (size_t)(b0+1)*nb8k, out);
                return;
            case Q4_DTYPE_Q6_K:
                vec_dot_q6_k_1x2(K, (const q4_block_q6_k_t *)wp, X_q8_k + (size_t)b0*nb8k, X_q8_k + (size_t)(b0+1)*nb8k, out);
                return;
            case Q4_DTYPE_IQ2_XXS:
                vec_dot_iq2_xxs_1x2(K, (const q4_block_iq2_xxs_t *)wp, X_q8_k + (size_t)b0*nb8k, X_q8_k + (size_t)(b0+1)*nb8k, out);
                return;
            case Q4_DTYPE_IQ2_XS:
                vec_dot_iq2_xs_1x2(K, (const q4_block_iq2_xs_t *)wp, X_q8_k + (size_t)b0*nb8k, X_q8_k + (size_t)(b0+1)*nb8k, out);
                return;
            case Q4_DTYPE_F32:
                vec_dot_f32_1x2(K, (const float *)wp, X_f32 + (size_t)b0*K, X_f32 + (size_t)(b0+1)*K, out);
                return;
            default: break;
        }
    }
    /* Unpack-once 1x4 (for count==4, count==3 with lane3=lane2, or rare dtypes with count==2) */
    const int i0 = b0;
    const int i1 = (count > 1) ? (b0 + 1) : b0;
    const int i2 = (count > 2) ? (b0 + 2) : i1;
    const int i3 = (count > 3) ? (b0 + 3) : i2;
    switch (dtype) {
        case Q4_DTYPE_IQ2_XXS:
            vec_dot_iq2_xxs_1x4(K, (const q4_block_iq2_xxs_t *)wp,
                                X_q8_k + (size_t)i0*nb8k, X_q8_k + (size_t)i1*nb8k,
                                X_q8_k + (size_t)i2*nb8k, X_q8_k + (size_t)i3*nb8k, out);
            return;
        case Q4_DTYPE_IQ2_XS:
            vec_dot_iq2_xs_1x4(K, (const q4_block_iq2_xs_t *)wp,
                               X_q8_k + (size_t)i0*nb8k, X_q8_k + (size_t)i1*nb8k,
                               X_q8_k + (size_t)i2*nb8k, X_q8_k + (size_t)i3*nb8k, out);
            return;
        case Q4_DTYPE_IQ2_S:
            vec_dot_iq2_s_1x4(K, (const q4_block_iq2_s_t *)wp,
                              X_q8_k + (size_t)i0*nb8k, X_q8_k + (size_t)i1*nb8k,
                              X_q8_k + (size_t)i2*nb8k, X_q8_k + (size_t)i3*nb8k, out);
            return;
        case Q4_DTYPE_IQ3_XXS:
            vec_dot_iq3_xxs_1x4(K, (const q4_block_iq3_xxs_t *)wp,
                                X_q8_k + (size_t)i0*nb8k, X_q8_k + (size_t)i1*nb8k,
                                X_q8_k + (size_t)i2*nb8k, X_q8_k + (size_t)i3*nb8k, out);
            return;
        case Q4_DTYPE_IQ3_S:
            vec_dot_iq3_s_1x4(K, (const q4_block_iq3_s_t *)wp,
                              X_q8_k + (size_t)i0*nb8k, X_q8_k + (size_t)i1*nb8k,
                              X_q8_k + (size_t)i2*nb8k, X_q8_k + (size_t)i3*nb8k, out);
            return;
        case Q4_DTYPE_Q4_K:
            vec_dot_q4_k_1x4(K, (const q4_block_q4_k_t *)wp,
                             X_q8_k + (size_t)i0*nb8k, X_q8_k + (size_t)i1*nb8k,
                             X_q8_k + (size_t)i2*nb8k, X_q8_k + (size_t)i3*nb8k, out);
            return;
        case Q4_DTYPE_Q5_K:
            vec_dot_q5_k_1x4(K, (const q4_block_q5_k_t *)wp,
                             X_q8_k + (size_t)i0*nb8k, X_q8_k + (size_t)i1*nb8k,
                             X_q8_k + (size_t)i2*nb8k, X_q8_k + (size_t)i3*nb8k, out);
            return;
        case Q4_DTYPE_Q6_K:
            vec_dot_q6_k_1x4(K, (const q4_block_q6_k_t *)wp,
                             X_q8_k + (size_t)i0*nb8k, X_q8_k + (size_t)i1*nb8k,
                             X_q8_k + (size_t)i2*nb8k, X_q8_k + (size_t)i3*nb8k, out);
            return;
        case Q4_DTYPE_Q8_0:
            vec_dot_q8_0_1x4(K, (const q4_block_q8_0_t *)wp,
                             X_q8_0 + (size_t)i0*nb80, X_q8_0 + (size_t)i1*nb80,
                             X_q8_0 + (size_t)i2*nb80, X_q8_0 + (size_t)i3*nb80, out);
            return;
        case Q4_DTYPE_IQ4_NL:
            vec_dot_iq4_nl_1x4(K, (const q4_block_iq4_nl_t *)wp,
                               X_q8_0 + (size_t)i0*nb80, X_q8_0 + (size_t)i1*nb80,
                               X_q8_0 + (size_t)i2*nb80, X_q8_0 + (size_t)i3*nb80, out);
            return;
        case Q4_DTYPE_BF16:
            vec_dot_bf16_1x4(K, (const uint16_t *)wp,
                             X_f32 + (size_t)i0*K, X_f32 + (size_t)i1*K,
                             X_f32 + (size_t)i2*K, X_f32 + (size_t)i3*K, out);
            return;
        case Q4_DTYPE_F16:
            vec_dot_f16_1x4(K, (const uint16_t *)wp,
                            X_f32 + (size_t)i0*K, X_f32 + (size_t)i1*K,
                            X_f32 + (size_t)i2*K, X_f32 + (size_t)i3*K, out);
            return;
        case Q4_DTYPE_F32:
            vec_dot_f32_1x4(K, (const float *)wp,
                            X_f32 + (size_t)i0*K, X_f32 + (size_t)i1*K,
                            X_f32 + (size_t)i2*K, X_f32 + (size_t)i3*K, out);
            return;
        default:
            out[0] = out[1] = out[2] = out[3] = 0.0f;
            return;
    }
}

typedef struct {
    q4_dtype_t             dtype;
    const uint8_t         *W;
    const float           *X_f32;
    const q4_block_q8_0_t *X_q8_0;
    const q4_block_q8_k_t *X_q8_k;
    float                 *Y;
    int                    B;
    int                    N;
    int                    K;
    int                    y_stride;
    int                    chunk_rows;
    size_t                 row_bytes;
    _Alignas(128) atomic_int next_row;
} q4_mm_ctx_t;

static inline void mm_run_range(const q4_mm_ctx_t *c, int r0, int r1) {
    const int B  = c->B;
    const int K  = c->K;
    const int ys = c->y_stride;
    const size_t rb   = c->row_bytes;
    const size_t nb80 = (size_t)(K / QK8_0);
    const size_t nb8k = (size_t)(K / QK_K);
    const int b4_end = B & ~3;

    int r = r0;

#ifdef __ARM_FEATURE_MATMUL_INT8
    /* Fast hardware I8MM 2-row x 4-token / 2x3 / 2x2 paths for Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS! */
    const int b_rem_mm = B - b4_end;
    if (c->dtype == Q4_DTYPE_Q8_0) {
        for (; r + 1 < r1; r += 2) {
            const q4_block_q8_0_t *w0 = (const q4_block_q8_0_t *)(c->W + (size_t)(r + 0) * rb);
            const q4_block_q8_0_t *w1 = (const q4_block_q8_0_t *)(c->W + (size_t)(r + 1) * rb);
            for (int b = 0; b < b4_end; b += 4) {
                float o0[4], o1[4];
                vec_dot_q8_0_2x4_i8mm(
                    K, w0, w1,
                    c->X_q8_0 + (size_t)(b+0)*nb80, c->X_q8_0 + (size_t)(b+1)*nb80,
                    c->X_q8_0 + (size_t)(b+2)*nb80, c->X_q8_0 + (size_t)(b+3)*nb80,
                    o0, o1);
                for (int j = 0; j < 4; j++) {
                    c->Y[(size_t)(b + j) * ys + (r + 0)] = o0[j];
                    c->Y[(size_t)(b + j) * ys + (r + 1)] = o1[j];
                }
            }
            if (b_rem_mm == 3) {
                float o0[4], o1[4];
                vec_dot_q8_0_2x4_i8mm(
                    K, w0, w1,
                    c->X_q8_0 + (size_t)(b4_end+0)*nb80, c->X_q8_0 + (size_t)(b4_end+1)*nb80,
                    c->X_q8_0 + (size_t)(b4_end+2)*nb80, c->X_q8_0 + (size_t)(b4_end+2)*nb80,
                    o0, o1);
                for (int j = 0; j < 3; j++) {
                    c->Y[(size_t)(b4_end + j) * ys + (r + 0)] = o0[j];
                    c->Y[(size_t)(b4_end + j) * ys + (r + 1)] = o1[j];
                }
            } else if (b_rem_mm == 2) {
                float tile[2][2];
                q4_vec_dot_q8_0_2x2_i8mm(K, w0, w1, c->X_q8_0 + (size_t)b4_end*nb80, c->X_q8_0 + (size_t)(b4_end+1)*nb80, tile);
                c->Y[(size_t)(b4_end + 0) * ys + (r + 0)] = tile[0][0];
                c->Y[(size_t)(b4_end + 1) * ys + (r + 0)] = tile[0][1];
                c->Y[(size_t)(b4_end + 0) * ys + (r + 1)] = tile[1][0];
                c->Y[(size_t)(b4_end + 1) * ys + (r + 1)] = tile[1][1];
            } else if (b_rem_mm == 1) {
                c->Y[(size_t)b4_end * ys + (r + 0)] = q4_vec_dot_q8_0(K, w0, c->X_q8_0 + (size_t)b4_end*nb80);
                c->Y[(size_t)b4_end * ys + (r + 1)] = q4_vec_dot_q8_0(K, w1, c->X_q8_0 + (size_t)b4_end*nb80);
            }
        }
    } else if (c->dtype == Q4_DTYPE_Q4_K || c->dtype == Q4_DTYPE_Q5_K || c->dtype == Q4_DTYPE_Q6_K ||
               c->dtype == Q4_DTYPE_IQ2_XXS || c->dtype == Q4_DTYPE_IQ2_XS) {
        #define I8MM_K_LOOP(BLK_T, FN_2X4, FN_2X2, FN_1X1) do { \
            for (; r + 1 < r1; r += 2) { \
                const BLK_T *w0 = (const BLK_T *)(c->W + (size_t)(r + 0) * rb); \
                const BLK_T *w1 = (const BLK_T *)(c->W + (size_t)(r + 1) * rb); \
                for (int b = 0; b < b4_end; b += 4) { \
                    float o0[4], o1[4]; \
                    FN_2X4(K, w0, w1, \
                           c->X_q8_k + (size_t)(b+0)*nb8k, c->X_q8_k + (size_t)(b+1)*nb8k, \
                           c->X_q8_k + (size_t)(b+2)*nb8k, c->X_q8_k + (size_t)(b+3)*nb8k, \
                           o0, o1); \
                    for (int j = 0; j < 4; j++) { \
                        c->Y[(size_t)(b + j) * ys + (r + 0)] = o0[j]; \
                        c->Y[(size_t)(b + j) * ys + (r + 1)] = o1[j]; \
                    } \
                } \
                if (b_rem_mm == 3) { \
                    float o0[4], o1[4]; \
                    FN_2X4(K, w0, w1, \
                           c->X_q8_k + (size_t)(b4_end+0)*nb8k, c->X_q8_k + (size_t)(b4_end+1)*nb8k, \
                           c->X_q8_k + (size_t)(b4_end+2)*nb8k, c->X_q8_k + (size_t)(b4_end+2)*nb8k, \
                           o0, o1); \
                    for (int j = 0; j < 3; j++) { \
                        c->Y[(size_t)(b4_end + j) * ys + (r + 0)] = o0[j]; \
                        c->Y[(size_t)(b4_end + j) * ys + (r + 1)] = o1[j]; \
                    } \
                } else if (b_rem_mm == 2) { \
                    float o0[2], o1[2]; \
                    FN_2X2(K, w0, w1, \
                           c->X_q8_k + (size_t)(b4_end+0)*nb8k, c->X_q8_k + (size_t)(b4_end+1)*nb8k, \
                           o0, o1); \
                    c->Y[(size_t)(b4_end + 0) * ys + (r + 0)] = o0[0]; \
                    c->Y[(size_t)(b4_end + 1) * ys + (r + 0)] = o0[1]; \
                    c->Y[(size_t)(b4_end + 0) * ys + (r + 1)] = o1[0]; \
                    c->Y[(size_t)(b4_end + 1) * ys + (r + 1)] = o1[1]; \
                } else if (b_rem_mm == 1) { \
                    c->Y[(size_t)b4_end * ys + (r + 0)] = FN_1X1(K, w0, c->X_q8_k + (size_t)b4_end*nb8k); \
                    c->Y[(size_t)b4_end * ys + (r + 1)] = FN_1X1(K, w1, c->X_q8_k + (size_t)b4_end*nb8k); \
                } \
            } \
        } while (0)

        switch (c->dtype) {
            case Q4_DTYPE_Q4_K:    I8MM_K_LOOP(q4_block_q4_k_t,    vec_dot_q4_k_2x4_i8mm,    vec_dot_q4_k_2x2_i8mm,    q4_vec_dot_q4_k);    break;
            case Q4_DTYPE_Q5_K:    I8MM_K_LOOP(q4_block_q5_k_t,    vec_dot_q5_k_2x4_i8mm,    vec_dot_q5_k_2x2_i8mm,    q4_vec_dot_q5_k);    break;
            case Q4_DTYPE_Q6_K:    I8MM_K_LOOP(q4_block_q6_k_t,    vec_dot_q6_k_2x4_i8mm,    vec_dot_q6_k_2x2_i8mm,    q4_vec_dot_q6_k);    break;
            case Q4_DTYPE_IQ2_XXS: I8MM_K_LOOP(q4_block_iq2_xxs_t, vec_dot_iq2_xxs_2x4_i8mm, vec_dot_iq2_xxs_2x2_i8mm, q4_vec_dot_iq2_xxs); break;
            case Q4_DTYPE_IQ2_XS:  I8MM_K_LOOP(q4_block_iq2_xs_t,  vec_dot_iq2_xs_2x4_i8mm,  vec_dot_iq2_xs_2x2_i8mm,  q4_vec_dot_iq2_xs);  break;
            default: break;
        }
        #undef I8MM_K_LOOP
    }
#endif

    /* General unpack-once 1x2 / 1x3 / 1x4 NEON DotProd path (keeps each weight row unpacked ONCE!) */
    const int b_rem = B - b4_end;
    for (; r + 3 < r1; r += 4) {
        const uint8_t *wp0 = c->W + (size_t)(r + 0) * rb;
        const uint8_t *wp1 = wp0 + rb;
        const uint8_t *wp2 = wp0 + 2 * rb;
        const uint8_t *wp3 = wp0 + 3 * rb;

        for (int b = 0; b < b4_end; b += 4) {
            float o0[4], o1[4], o2[4], o3[4];
            vec_dot_1xN_dispatch(c->dtype, K, wp0, c->X_f32, c->X_q8_0, c->X_q8_k, b, 4, o0);
            vec_dot_1xN_dispatch(c->dtype, K, wp1, c->X_f32, c->X_q8_0, c->X_q8_k, b, 4, o1);
            vec_dot_1xN_dispatch(c->dtype, K, wp2, c->X_f32, c->X_q8_0, c->X_q8_k, b, 4, o2);
            vec_dot_1xN_dispatch(c->dtype, K, wp3, c->X_f32, c->X_q8_0, c->X_q8_k, b, 4, o3);
            for (int j = 0; j < 4; j++) {
                float *yb = c->Y + (size_t)(b + j) * ys + r;
                yb[0] = o0[j]; yb[1] = o1[j]; yb[2] = o2[j]; yb[3] = o3[j];
            }
        }
        if (b_rem >= 2) {
            /* Unpack-once for B=2 or B=3 tail (critical for MTP speculative verification!) */
            float o0[4], o1[4], o2[4], o3[4];
            vec_dot_1xN_dispatch(c->dtype, K, wp0, c->X_f32, c->X_q8_0, c->X_q8_k, b4_end, b_rem, o0);
            vec_dot_1xN_dispatch(c->dtype, K, wp1, c->X_f32, c->X_q8_0, c->X_q8_k, b4_end, b_rem, o1);
            vec_dot_1xN_dispatch(c->dtype, K, wp2, c->X_f32, c->X_q8_0, c->X_q8_k, b4_end, b_rem, o2);
            vec_dot_1xN_dispatch(c->dtype, K, wp3, c->X_f32, c->X_q8_0, c->X_q8_k, b4_end, b_rem, o3);
            for (int j = 0; j < b_rem; j++) {
                float *yb = c->Y + (size_t)(b4_end + j) * ys + r;
                yb[0] = o0[j]; yb[1] = o1[j]; yb[2] = o2[j]; yb[3] = o3[j];
            }
        } else if (b_rem == 1) {
            const float           *xf = c->X_f32  ? (c->X_f32  + (size_t)b4_end * K)    : NULL;
            const q4_block_q8_0_t *x0 = c->X_q8_0 ? (c->X_q8_0 + (size_t)b4_end * nb80) : NULL;
            const q4_block_q8_k_t *xk = c->X_q8_k ? (c->X_q8_k + (size_t)b4_end * nb8k) : NULL;
            vec_dot_4row_dispatch(c->dtype, K, wp0, wp1, wp2, wp3, xf, x0, xk, c->Y + (size_t)b4_end * ys + r);
        }
    }

    /* Row tail (< 4 remaining rows) */
    for (; r < r1; r++) {
        const uint8_t *wp = c->W + (size_t)r * rb;
        for (int b = 0; b < b4_end; b += 4) {
            float o[4];
            vec_dot_1xN_dispatch(c->dtype, K, wp, c->X_f32, c->X_q8_0, c->X_q8_k, b, 4, o);
            for (int j = 0; j < 4; j++) c->Y[(size_t)(b + j) * ys + r] = o[j];
        }
        if (b_rem >= 2) {
            float o[4];
            vec_dot_1xN_dispatch(c->dtype, K, wp, c->X_f32, c->X_q8_0, c->X_q8_k, b4_end, b_rem, o);
            for (int j = 0; j < b_rem; j++) c->Y[(size_t)(b4_end + j) * ys + r] = o[j];
        } else if (b_rem == 1) {
            float tmp[4];
            const float           *xf = c->X_f32  ? (c->X_f32  + (size_t)b4_end * K)    : NULL;
            const q4_block_q8_0_t *x0 = c->X_q8_0 ? (c->X_q8_0 + (size_t)b4_end * nb80) : NULL;
            const q4_block_q8_k_t *xk = c->X_q8_k ? (c->X_q8_k + (size_t)b4_end * nb8k) : NULL;
            vec_dot_4row_dispatch(c->dtype, K, wp, wp, wp, wp, xf, x0, xk, tmp);
            c->Y[(size_t)b4_end * ys + r] = tmp[0];
        }
    }
}

static void mm_worker(int tid, int n_threads, void *arg) {
    q4_mm_ctx_t *c = (q4_mm_ctx_t *)arg;
    const int N = c->N;

    if (n_threads <= 4) {
        int r0 = (int)(((int64_t)N * tid) / n_threads);
        int r1 = (int)(((int64_t)N * (tid + 1)) / n_threads);
        mm_run_range(c, r0, r1);
        return;
    }

    const int chunk = c->chunk_rows;
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&c->next_row, chunk, memory_order_relaxed);
        if (r0 >= N) break;
        int r1 = r0 + chunk;
        if (r1 > N) r1 = N;
        mm_run_range(c, r0, r1);
    }
}

void q4_matmul_prequant(
    q4_pool_t *pool,
    q4_dtype_t dtype,
    const void * restrict W,
    const float * restrict X_f32,
    const q4_block_q8_0_t * restrict X_q8_0,
    const q4_block_q8_k_t * restrict X_q8_k,
    float * restrict Y,
    int B, int N, int K, int y_stride) {
    if (B <= 0 || N <= 0) return;
    if (B == 1) {
        q4_matvec_prequant(pool, dtype, W, X_f32, X_q8_0, X_q8_k, Y, N, K);
        return;
    }
    q4_mm_ctx_t ctx = {
        .dtype      = dtype,
        .W          = (const uint8_t *)W,
        .X_f32      = X_f32,
        .X_q8_0     = X_q8_0,
        .X_q8_k     = X_q8_k,
        .Y          = Y,
        .B          = B,
        .N          = N,
        .K          = K,
        .y_stride   = y_stride,
        .chunk_rows = (N >= 4096) ? 32 : ((N >= 256) ? 16 : 8),
        .row_bytes  = q4_row_bytes(dtype, (uint64_t)K),
    };
    atomic_init(&ctx.next_row, 0);
    if (!pool || (int64_t)B * N * K < 131072) {
        mm_worker(0, 1, &ctx);
    } else {
        q4_pool_run(pool, mm_worker, &ctx);
    }
}

void q4_matmul(
    q4_pool_t *pool,
    q4_dtype_t dtype,
    const void * restrict W,
    const float * restrict X,
    float * restrict Y,
    int B, int N, int K, int y_stride,
    void *scratch_q8) {
    if (B <= 0 || N <= 0) return;
    if (B == 1) {
        q4_matvec(pool, dtype, W, X, Y, N, K, scratch_q8);
        return;
    }
    q4_block_q8_0_t *q80 = NULL;
    q4_block_q8_k_t *q8k = NULL;
    if (q4_dtype_needs_q8k(dtype)) {
        q8k = (q4_block_q8_k_t *)scratch_q8;
        size_t nb = (size_t)(K / QK_K);
        for (int b = 0; b < B; b++) q4_quantize_q8_k(X + (size_t)b * K, q8k + (size_t)b * nb, K);
    } else if (q4_dtype_needs_q80(dtype)) {
        q80 = (q4_block_q8_0_t *)scratch_q8;
        size_t nb = (size_t)(K / QK8_0);
        for (int b = 0; b < B; b++) q4_quantize_q8_0(X + (size_t)b * K, q80 + (size_t)b * nb, K);
    }
    q4_matmul_prequant(pool, dtype, W, X, q80, q8k, Y, B, N, K, y_stride);
}

/* Fused parallel batched HC up-projection + NEON sigmoid + stream mix (0 hc_gate buffer traffic!) */
typedef struct {
    q4_dtype_t             dtype;
    const uint8_t         *W_up;
    const float           *X_f32;
    const q4_block_q8_0_t *X_q8_0;
    const q4_block_q8_k_t *X_q8_k;
    const float           *Xn;
    float                 *Out;
    int                    B;
    int                    hc;
    int                    H;
    int                    lr;
    size_t                 row_bytes;
    _Alignas(128) atomic_int next_d;
} q4_hc_up_batch_ctx_t;

static void hc_up_mix_batch_range(const q4_hc_up_batch_ctx_t *c, int d0, int d1) {
    const int B  = c->B;
    const int hc = c->hc;
    const int H  = c->H;
    const int lr = c->lr;
    const int hc_dim = hc * H;
    const size_t rb = c->row_bytes;
    const size_t stream_w_bytes = (size_t)H * rb;
    const float inv_hc = 1.0f / (float)hc;
    const float32x4_t vinv = vdupq_n_f32(inv_hc);

    for (int d = d0; d + 3 < d1; d += 4) {
        for (int b0 = 0; b0 < B; b0 += 4) {
            int cnt = B - b0;
            if (cnt > 4) cnt = 4;
            float32x4_t acc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
            const uint8_t *wp = c->W_up + (size_t)d * rb;
            for (int s = 0; s < hc; s++, wp += stream_w_bytes) {
                float o0[4], o1[4], o2[4], o3[4];
                if (cnt >= 2) {
#ifdef __ARM_FEATURE_MATMUL_INT8
                    if (c->dtype == Q4_DTYPE_Q4_K) {
                        const size_t nb8k = (size_t)(lr / QK_K);
                        const q4_block_q4_k_t *w0 = (const q4_block_q4_k_t *)(wp);
                        const q4_block_q4_k_t *w1 = (const q4_block_q4_k_t *)(wp + rb);
                        const q4_block_q4_k_t *w2 = (const q4_block_q4_k_t *)(wp + 2 * rb);
                        const q4_block_q4_k_t *w3 = (const q4_block_q4_k_t *)(wp + 3 * rb);
                        if (cnt == 2) {
                            vec_dot_q4_k_2x2_i8mm(lr, w0, w1, c->X_q8_k + (size_t)b0*nb8k, c->X_q8_k + (size_t)(b0+1)*nb8k, o0, o1);
                            vec_dot_q4_k_2x2_i8mm(lr, w2, w3, c->X_q8_k + (size_t)b0*nb8k, c->X_q8_k + (size_t)(b0+1)*nb8k, o2, o3);
                        } else {
                            int i3 = (cnt > 3) ? (b0 + 3) : (b0 + 2);
                            vec_dot_q4_k_2x4_i8mm(lr, w0, w1,
                                c->X_q8_k + (size_t)(b0+0)*nb8k, c->X_q8_k + (size_t)(b0+1)*nb8k,
                                c->X_q8_k + (size_t)(b0+2)*nb8k, c->X_q8_k + (size_t)i3*nb8k, o0, o1);
                            vec_dot_q4_k_2x4_i8mm(lr, w2, w3,
                                c->X_q8_k + (size_t)(b0+0)*nb8k, c->X_q8_k + (size_t)(b0+1)*nb8k,
                                c->X_q8_k + (size_t)(b0+2)*nb8k, c->X_q8_k + (size_t)i3*nb8k, o2, o3);
                        }
                    } else
#endif
                    {
                        vec_dot_1xN_dispatch(c->dtype, lr, wp,          c->X_f32, c->X_q8_0, c->X_q8_k, b0, cnt, o0);
                        vec_dot_1xN_dispatch(c->dtype, lr, wp + rb,     c->X_f32, c->X_q8_0, c->X_q8_k, b0, cnt, o1);
                        vec_dot_1xN_dispatch(c->dtype, lr, wp + 2 * rb, c->X_f32, c->X_q8_0, c->X_q8_k, b0, cnt, o2);
                        vec_dot_1xN_dispatch(c->dtype, lr, wp + 3 * rb, c->X_f32, c->X_q8_0, c->X_q8_k, b0, cnt, o3);
                    }
                } else {
                    const float           *xf = c->X_f32  ? (c->X_f32  + (size_t)b0 * lr)            : NULL;
                    const q4_block_q8_0_t *x0 = c->X_q8_0 ? (c->X_q8_0 + (size_t)b0 * (lr / QK8_0))  : NULL;
                    const q4_block_q8_k_t *xk = c->X_q8_k ? (c->X_q8_k + (size_t)b0 * (lr / QK_K))   : NULL;
                    float g4[4];
                    vec_dot_4row_dispatch(c->dtype, lr, wp, wp + rb, wp + 2 * rb, wp + 3 * rb, xf, x0, xk, g4);
                    o0[0] = g4[0]; o1[0] = g4[1]; o2[0] = g4[2]; o3[0] = g4[3];
                }
                for (int j = 0; j < cnt; j++) {
                    float g4[4] = { o0[j], o1[j], o2[j], o3[j] };
                    const float *xp = c->Xn + (size_t)(b0 + j) * hc_dim + (size_t)s * H + d;
                    acc[j] = vfmaq_f32(acc[j], vld1q_f32(xp), q4_neon_sigmoid(vld1q_f32(g4)));
                }
            }
            for (int j = 0; j < cnt; j++) {
                vst1q_f32(c->Out + (size_t)(b0 + j) * H + d, vmulq_f32(acc[j], vinv));
            }
        }
    }
}

static void hc_up_mix_batch_worker(int tid, int n_threads, void *arg) {
    q4_hc_up_batch_ctx_t *c = (q4_hc_up_batch_ctx_t *)arg;
    const int H = c->H;
    if (n_threads <= 4) {
        int d0 = ((H / 4) * tid / n_threads) * 4;
        int d1 = (tid + 1 == n_threads) ? H : (((H / 4) * (tid + 1) / n_threads) * 4);
        hc_up_mix_batch_range(c, d0, d1);
        return;
    }
    const int chunk = 32;
    for (;;) {
        int d0 = atomic_fetch_add_explicit(&c->next_d, chunk, memory_order_relaxed);
        if (d0 >= H) break;
        int d1 = d0 + chunk;
        if (d1 > H) d1 = H;
        hc_up_mix_batch_range(c, d0, d1);
    }
}

void q4_hc_up_sigmoid_mix_batch(
    q4_pool_t *pool,
    q4_dtype_t dtype,
    const void * restrict W_up,
    const float * restrict X_f32,
    const q4_block_q8_0_t * restrict X_q8_0,
    const q4_block_q8_k_t * restrict X_q8_k,
    const float * restrict Xn,
    float * restrict Out_mixed,
    int B, int hc, int H, int lr) {
    q4_hc_up_batch_ctx_t ctx = {
        .dtype     = dtype,
        .W_up      = (const uint8_t *)W_up,
        .X_f32     = X_f32,
        .X_q8_0    = X_q8_0,
        .X_q8_k    = X_q8_k,
        .Xn        = Xn,
        .Out       = Out_mixed,
        .B         = B,
        .hc        = hc,
        .H         = H,
        .lr        = lr,
        .row_bytes = q4_row_bytes(dtype, (uint64_t)lr),
    };
    atomic_init(&ctx.next_d, 0);
    if (!pool || H < 64) {
        hc_up_mix_batch_worker(0, 1, &ctx);
    } else {
        q4_pool_run(pool, hc_up_mix_batch_worker, &ctx);
    }
}
