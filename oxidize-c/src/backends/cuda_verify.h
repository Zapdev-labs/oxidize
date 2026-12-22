#pragma once

#include "oxidize/cuda.h"
#include <cuda_runtime.h>

/* Ampere and newer: a lossless on-device layout change, not requantization.
 * Each 16-row weight tile feeds one warp's m16n8 integer MMA fragments.
 * The same layout expands to FP16 for large prefill without keeping a second
 * resident target. All functions use the target's ordered CUDA stream. */
bool oc_verify_supported(void);
bool oc_verify_repack(OcCudaWeight *w, cudaStream_t stream);
/* Only for assistant weights. Quantize a device BF16 matrix into fresh
 * four-bit MMA tiles; the caller still owns the source. */
bool oc_verify_quantize_draft(OcCudaWeight *out, const void *bf16,
                              uint32_t rows, uint32_t cols, cudaStream_t stream);
bool oc_verify_expand(const OcCudaWeight *w, void *out, cudaStream_t stream);
/* Expand straight into the channel-balanced signed INT8 prompt matrix. */
#define OC_VERIFY_INT8_MAX_COLS 24576u
bool oc_verify_pack_int8(const OcCudaWeight *w, const float *smooth, int8_t *out,
                         float *scales, cudaStream_t stream);
/* Reuse the half-activation arena: each group of 8 x 32 inputs packs into
 * 320 bytes, versus 512 as half. Round arena capacity up to 16 tokens;
 * even a 32-token tile at 49+ tokens still fits in that allocation. */
bool oc_verify_inputs(const float *x, void *out, uint32_t tokens,
                      uint32_t cols, cudaStream_t stream);
bool oc_verify_project(const OcCudaWeight *w, const void *x, float *out,
                       uint32_t tokens, cudaStream_t stream);
/* Project the same packed input into the two GQA caches. */
bool oc_verify_kv(const OcCudaWeight *k, const OcCudaWeight *v, const void *x,
                  float *keys, float *values, uint32_t tokens, cudaStream_t stream);
