#ifndef OC_APEX_UNPACK_H
#define OC_APEX_UNPACK_H
#include <stdint.h>

/* A row can be decoded in parallel, without materializing a float weight
 * matrix. The host version is used to test the CUDA layout against the
 * scalar oxidize-c quantizers. */
#ifdef __CUDACC__
#include <cuda_fp16.h>
#define APEX_INLINE static __device__ __forceinline__
APEX_INLINE float read_half(const uint8_t *p)
{
    return __half2float(__ushort_as_half((unsigned short)(p[0] + 256u * p[1])));
}
APEX_INLINE float read_bfloat(const uint8_t *p)
{
    return __uint_as_float((unsigned)p[0] << 16 | (unsigned)p[1] << 24);
}
#else
#include <string.h>
#include "oxidize/oxk.h"
#define APEX_INLINE static inline
APEX_INLINE float read_half(const uint8_t *p)
{
    return oc_oxk_f16_le_to_f32(p);
}
APEX_INLINE float read_bfloat(const uint8_t *p)
{
    uint32_t bits = (uint32_t)p[0] << 16 | (uint32_t)p[1] << 24;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
#endif

APEX_INLINE float apex_coefficient(const uint8_t *row, int type, int i, const uint64_t *grid,
                                   const uint8_t *signs)
{
    if (type == 0) return ((const float *)row)[i];
    if (type == 30) return read_bfloat(row + 2 * i);
    if (type == 8) {
        const uint8_t *p = row + 34 * (i / 32);
        return read_half(p) * (int8_t)p[2 + i % 32];
    }
    int lane = i % 32, band = i % 256 / 32, block = i / 256;
    if (type == 12) { /* Q4_K */
        const uint8_t *p = row + 144 * block, *s = p + 4;
        int scale = band < 4 ? s[band] & 63 : (s[band + 4] & 15) + 16 * (s[band - 4] >> 6);
        int zero = band < 4 ? s[band + 4] & 63 : (s[band + 4] >> 4) + 16 * (s[band] >> 6);
        int q = (p[16 + 32 * (band / 2) + lane] >> (4 * (band % 2))) & 15;
        return read_half(p) * scale * q - read_half(p + 2) * zero;
    }
    if (type == 10) { /* Q2_K */
        const uint8_t *p = row + 84 * block;
        int code = p[2 * band + lane / 16],
            q = (p[16 + 32 * (band / 4) + lane] >> (2 * (band % 4))) & 3;
        return read_half(p + 80) * (code & 15) * q - read_half(p + 82) * (code >> 4);
    }
    /* IQ2_XXS. Sign and grid tables belong to oxidize-c's quant module. */
    const uint8_t *p = row + 66 * block, *g = p + 2 + 8 * band;
    uint32_t packed = g[4] | (uint32_t)g[5] << 8 | (uint32_t)g[6] << 16 | (uint32_t)g[7] << 24;
    int tile = lane / 8, j = lane % 8;
    int magnitude = (int)((grid[g[tile]] >> (8 * j)) & 255);
    int sign = signs[(packed >> (7 * tile)) & 127] & (1 << j);
    return read_half(p) * (0.125f + 0.25f * (packed >> 28)) * (sign ? -magnitude : magnitude);
}
#undef APEX_INLINE
#endif
