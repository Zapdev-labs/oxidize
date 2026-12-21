#pragma once

#include "oxidize/cuda.h"
#include <cuda_runtime.h>

/* Ampere and newer: a lossless on-device layout change, not requantization.
 * Each 16-row weight tile feeds one warp's m16n8 integer MMA fragments.
 * The same layout expands to FP16 for large prefill without keeping a second
 * resident target. All functions use the target's ordered CUDA stream. */
bool oc_verify_supported(void);
size_t oc_verify_workspace(uint32_t tokens, uint32_t cols);
bool oc_verify_repack(OcCudaWeight *w, cudaStream_t stream);
bool oc_verify_expand(const OcCudaWeight *w, void *out, cudaStream_t stream);
bool oc_verify_inputs(const int8_t *q, const float *scale_sum, void *out,
                      uint32_t tokens, uint32_t cols, cudaStream_t stream);
bool oc_verify_project(const OcCudaWeight *w, const void *x, float *out,
                       uint32_t tokens, cudaStream_t stream);
