#pragma once

#include "oxidize/cuda.h"
#include <cuda_runtime.h>

/* Only used for large prompt tiles. Expand one packed projection at a time
 * into the same scratch, never a second copy of the whole model. */
struct OcCudaPrefill;
/* width bounds every projection dimension. A zero integer_tokens disables
 * the additional int8 workspace. Prepare each input once before submitting
 * its projections, all on the stream supplied at creation. */
OcCudaPrefill *oc_prefill_create(size_t max_weights, uint32_t width,
                                uint32_t integer_tokens, cudaStream_t stream);
void oc_prefill_destroy(OcCudaPrefill *p);
bool oc_prefill_int8(const OcCudaPrefill *p, uint32_t tokens);
/* From the current balanced input, project gate and up, then prepare
 * the balanced SwiGLU input for down without materializing FP32 tiles. */
bool oc_prefill_swiglu(OcCudaPrefill *p, const OcCudaWeight *gate, const OcCudaWeight *up,
                       float *g, float *u, void *half_x, uint32_t tokens);
bool oc_prefill_expand(const OcCudaWeight *w, void *half_w, cudaStream_t stream);
bool oc_prefill_cast(OcCudaPrefill *p, const float *x, void *half_x,
                     uint32_t tokens, uint32_t cols);
bool oc_prefill_gemm(OcCudaPrefill *p, const OcCudaWeight *w,
                     const void *half_x, float *out, uint32_t tokens);
