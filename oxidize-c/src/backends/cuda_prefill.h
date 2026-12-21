#pragma once

#include "oxidize/cuda.h"
#include <cuda_runtime.h>

/* Only used for large prompt tiles. Expand one packed projection at a time
 * into the same scratch, never a second copy of the whole model. */
struct OcCudaPrefill;
OcCudaPrefill *oc_prefill_create(size_t max_weights, cudaStream_t stream);
void oc_prefill_destroy(OcCudaPrefill *p);
bool oc_prefill_cast(const float *x, void *half_x, size_t count, cudaStream_t stream);
bool oc_prefill_gemm(OcCudaPrefill *p, const OcCudaWeight *w,
                     const void *half_x, float *out, uint32_t tokens);
