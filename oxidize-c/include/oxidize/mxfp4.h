/*
 * mxfp4.h — GGML MXFP4 (type 39) and Q8_0 (type 8) planar repacking and CPU
 * GEMM/dequant kernels for Inkling-2 / Zero-Cool-Mini.
 */
#ifndef OXIDIZE_MXFP4_H
#define OXIDIZE_MXFP4_H

#include <stddef.h>
#include <stdint.h>

#include "oxidize/nvfp4.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OC_MXFP4_BLOCK       32u
#define OC_MXFP4_BLOCK_BYTES 17u  /* 1 byte E8M0 + 16 bytes packed E2M1 */
#define OC_Q8_0_BLOCK        32u
#define OC_Q8_0_BLOCK_BYTES  34u  /* 2 bytes FP16 + 32 bytes int8 */

size_t oc_mxfp4_row_bytes(size_t cols);
size_t oc_mxfp4_planar_bytes(size_t rows, size_t cols);
void   oc_mxfp4_planar(const uint8_t *w, size_t rows, size_t cols, uint8_t *out);
void   oc_mxfp4_dequant_row(const uint8_t *row, size_t cols, float *out);
void   oc_mxfp4_gemm_rows(const uint8_t *w, size_t cols, size_t r0, size_t r1,
                          const OcNvfp4Act *acts, size_t n, float *y, size_t y_stride);

size_t oc_q8_0_row_bytes(size_t cols);
size_t oc_q8_0_planar_bytes(size_t rows, size_t cols);
void   oc_q8_0_planar(const uint8_t *w, size_t rows, size_t cols, uint8_t *out);
void   oc_q8_0_dequant_row(const uint8_t *row, size_t cols, float *out);
void   oc_q8_0_gemm_rows(const uint8_t *w, size_t cols, size_t r0, size_t r1,
                         const OcNvfp4Act *acts, size_t n, float *y, size_t y_stride);

#ifdef __cplusplus
}
#endif

#endif
