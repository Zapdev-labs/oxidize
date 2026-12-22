#pragma once

#include "oxidize/cuda.h"
#include <cuda_runtime.h>

/* Only used for large prompt tiles. Expand one packed projection at a time
 * into the same scratch, never a second copy of the whole model. */
struct OcCudaPrefill;
constexpr uint32_t OC_PREFILL_MIN = 256;
/* These small projections use the original half tile and leave the
 * preceding integer projection's rescaling factors intact. */
constexpr uint32_t OC_PREFILL_HALF_ROWS = 256;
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
/* Use the still-live QKV input to gate the attention result, preparing
 * the next projection directly from the scaled integer dot products. */
bool oc_prefill_gate(OcCudaPrefill *p, const OcCudaWeight *gate, const float *attn,
                     float *g, void *half_x, uint32_t tokens);
bool oc_prefill_expand(const OcCudaWeight *w, void *half_w, cudaStream_t stream);
/* x == nullptr means the preceding fused norm already wrote half_x.
 * Channel balancing, when enabled, still needs that tile's statistics. */
bool oc_prefill_cast(OcCudaPrefill *p, const float *x, void *half_x,
                     uint32_t tokens, uint32_t cols);
/* Optional consumer for the integer epilogue. The returned device scales
 * are valid until the next integer projection or input preparation,
 * or null for FP32 output. */
struct OcPrefillScales { const float *x, *w; };
bool oc_prefill_gemm(OcCudaPrefill *p, const OcCudaWeight *w,
                     const void *half_x, float *out, uint32_t tokens,
                     OcPrefillScales *defer = nullptr);
