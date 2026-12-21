#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SM80+, fixed GQA geometry: Q and output are FP32 [n,32,128]; the
 * absolute-position K and V caches are FP16 [context,2,128]. A zero window
 * means global causal attention. For CUDA graphs d_pos[t] replaces pos0+t.
 * Positions must increase. The same scratch can be reused by all layers on
 * one stream; NULL disables split KV. No host synchronization. */
size_t oc_glimmer_attn_scratch(uint32_t n_ctx);
void oc_glimmer_attn(const float *q, const void *k, const void *v, float *out,
                     uint32_t n, uint32_t pos0, const uint32_t *d_pos,
                     uint32_t window, void *scratch, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
