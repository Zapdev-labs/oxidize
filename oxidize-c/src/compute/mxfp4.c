/*
 * mxfp4.c — GGML MXFP4 (type 39) and Q8_0 (type 8) planar repacking and CPU
 * GEMM/dequant kernels.
 */
#include "oxidize/mxfp4.h"

#include <string.h>

static const int8_t MX_E2M1_2X[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

static inline float e8m0_to_fp32_half(uint8_t e)
{
    uint32_t bits = e < 2u ? (0x00200000u << e) : ((uint32_t)(e - 1u) << 23);
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static inline float fp16_to_fp32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

/* ─── MXFP4 ─────────────────────────────────────────────────────────────── */

size_t oc_mxfp4_row_bytes(size_t cols)
{
    return (cols / OC_MXFP4_BLOCK) * OC_MXFP4_BLOCK_BYTES;
}

size_t oc_mxfp4_planar_bytes(size_t rows, size_t cols)
{
    /* 64 values per macro-block: 32 nibble bytes + 4 scale bytes (e0 | e1<<8). */
    const size_t nb = cols / 64u;
    return rows * nb * 36u;
}

void oc_mxfp4_planar(const uint8_t *w, size_t rows, size_t cols, uint8_t *out)
{
    const size_t nb = cols / 64u;
    const size_t rb = oc_mxfp4_row_bytes(cols);
    uint8_t *qdst = out;
    uint32_t *sdst = (uint32_t *)(out + rows * nb * 32u);
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *row = w + r * rb;
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *b0 = row + (2u * b) * OC_MXFP4_BLOCK_BYTES;
            const uint8_t *b1 = row + (2u * b + 1u) * OC_MXFP4_BLOCK_BYTES;
            const size_t idx = r * nb + b;
            memcpy(qdst + idx * 32u, b0 + 1, 16);
            memcpy(qdst + idx * 32u + 16, b1 + 1, 16);
            sdst[idx] = (uint32_t)b0[0] | ((uint32_t)b1[0] << 8);
        }
    }
}

void oc_mxfp4_dequant_row(const uint8_t *row, size_t cols, float *out)
{
    const size_t nb = cols / OC_MXFP4_BLOCK;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * OC_MXFP4_BLOCK_BYTES;
        const float d = e8m0_to_fp32_half(blk[0]);
        float *dst = out + b * OC_MXFP4_BLOCK;
        for (size_t j = 0; j < 16; j++) {
            const uint8_t byte = blk[1 + j];
            dst[j]      = (float)MX_E2M1_2X[byte & 0x0Fu] * d;
            dst[j + 16] = (float)MX_E2M1_2X[byte >> 4] * d;
        }
    }
}

static inline int32_t act_at(const int8_t *aq_blk, size_t i)
{
    const size_t s = i >> 4, off = i & 15u;
    return (int32_t)aq_blk[off < 8u ? (s * 8u + off) : (32u + s * 8u + (off - 8u))];
}

void oc_mxfp4_gemm_rows(const uint8_t *w, size_t cols, size_t r0, size_t r1,
                        const OcNvfp4Act *acts, size_t n, float *y, size_t y_stride)
{
    const size_t rb = oc_mxfp4_row_bytes(cols);
    const size_t nb = cols / 64u;
    for (size_t v = 0; v < n; v++) {
        const int8_t *aq = acts[v].q;
        const float  *ad = acts[v].d;
        float *yv = y + v * y_stride;
        for (size_t r = r0; r < r1; r++) {
            const uint8_t *row = w + r * rb;
            float sum = 0.0f;
            for (size_t b = 0; b < nb; b++) {
                const uint8_t *b0 = row + (2u * b) * OC_MXFP4_BLOCK_BYTES;
                const uint8_t *b1 = row + (2u * b + 1u) * OC_MXFP4_BLOCK_BYTES;
                const int8_t *ab = aq + b * 64u;
                int32_t s0 = 0, s1 = 0;
                for (size_t j = 0; j < 16; j++) {
                    s0 += (int32_t)MX_E2M1_2X[b0[1 + j] & 0x0Fu] * act_at(ab, j) +
                          (int32_t)MX_E2M1_2X[b0[1 + j] >> 4]    * act_at(ab, j + 16);
                    s1 += (int32_t)MX_E2M1_2X[b1[1 + j] & 0x0Fu] * act_at(ab, j + 32) +
                          (int32_t)MX_E2M1_2X[b1[1 + j] >> 4]    * act_at(ab, j + 48);
                }
                sum += ((float)s0 * e8m0_to_fp32_half(b0[0]) +
                        (float)s1 * e8m0_to_fp32_half(b1[0])) * ad[b];
            }
            yv[r] = sum;
        }
    }
}

/* ─── Q8_0 ──────────────────────────────────────────────────────────────── */

size_t oc_q8_0_row_bytes(size_t cols)
{
    return (cols / OC_Q8_0_BLOCK) * OC_Q8_0_BLOCK_BYTES;
}

size_t oc_q8_0_planar_bytes(size_t rows, size_t cols)
{
    /* 64 values per macro-block: 64 int8 bytes + 4 scale bytes (2 FP16s). */
    const size_t nb = cols / 64u;
    return rows * nb * 68u;
}

void oc_q8_0_planar(const uint8_t *w, size_t rows, size_t cols, uint8_t *out)
{
    const size_t nb = cols / 64u;
    const size_t rb = oc_q8_0_row_bytes(cols);
    uint8_t *qdst = out;
    uint32_t *sdst = (uint32_t *)(out + rows * nb * 64u);
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *row = w + r * rb;
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *b0 = row + (2u * b) * OC_Q8_0_BLOCK_BYTES;
            const uint8_t *b1 = row + (2u * b + 1u) * OC_Q8_0_BLOCK_BYTES;
            const size_t idx = r * nb + b;
            memcpy(qdst + idx * 64u, b0 + 2, 32);
            memcpy(qdst + idx * 64u + 32, b1 + 2, 32);
            uint16_t d0, d1;
            memcpy(&d0, b0, 2);
            memcpy(&d1, b1, 2);
            sdst[idx] = (uint32_t)d0 | ((uint32_t)d1 << 16);
        }
    }
}

void oc_q8_0_dequant_row(const uint8_t *row, size_t cols, float *out)
{
    const size_t nb = cols / OC_Q8_0_BLOCK;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * OC_Q8_0_BLOCK_BYTES;
        uint16_t h;
        memcpy(&h, blk, 2);
        const float d = fp16_to_fp32(h);
        const int8_t *qs = (const int8_t *)(blk + 2);
        float *dst = out + b * OC_Q8_0_BLOCK;
        for (size_t j = 0; j < OC_Q8_0_BLOCK; j++) dst[j] = (float)qs[j] * d;
    }
}

void oc_q8_0_gemm_rows(const uint8_t *w, size_t cols, size_t r0, size_t r1,
                       const OcNvfp4Act *acts, size_t n, float *y, size_t y_stride)
{
    const size_t rb = oc_q8_0_row_bytes(cols);
    const size_t nb = cols / 64u;
    for (size_t v = 0; v < n; v++) {
        const int8_t *aq = acts[v].q;
        const float  *ad = acts[v].d;
        float *yv = y + v * y_stride;
        for (size_t r = r0; r < r1; r++) {
            const uint8_t *row = w + r * rb;
            float sum = 0.0f;
            for (size_t b = 0; b < nb; b++) {
                const uint8_t *b0 = row + (2u * b) * OC_Q8_0_BLOCK_BYTES;
                const uint8_t *b1 = row + (2u * b + 1u) * OC_Q8_0_BLOCK_BYTES;
                uint16_t h0, h1;
                memcpy(&h0, b0, 2);
                memcpy(&h1, b1, 2);
                const int8_t *q0 = (const int8_t *)(b0 + 2);
                const int8_t *q1 = (const int8_t *)(b1 + 2);
                const int8_t *ab = aq + b * 64u;
                int32_t s0 = 0, s1 = 0;
                for (size_t j = 0; j < 32; j++) {
                    s0 += (int32_t)q0[j] * act_at(ab, j);
                    s1 += (int32_t)q1[j] * act_at(ab, j + 32);
                }
                sum += ((float)s0 * fp16_to_fp32(h0) + (float)s1 * fp16_to_fp32(h1)) * ad[b];
            }
            yv[r] = sum;
        }
    }
}
