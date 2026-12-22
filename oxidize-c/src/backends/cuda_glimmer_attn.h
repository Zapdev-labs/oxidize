#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The ring must retain both an entire prefill tile and all earlier
 * positions still visible to its first query. */
#define OC_GLIMMER_TILE 4096u
struct OcGlimmerSpan {
    size_t first;   /* row index within each KV allocation */
    uint32_t mask;  /* absolute position & mask; UINT32_MAX for full history */
};

/* SM80+, fixed GQA geometry: Q and output are FP32 [n,32,128]; the
 * K and V caches are FP16 [capacity,2,128]. A zero window
 * means global causal attention. For CUDA graphs d_pos[t] replaces pos0+t.
 * In verification, tree maps the logical suffix to its branch's physical
 * KV slots instead. Scratch is reusable across layers on the same stream;
 * NULL disables split KV. No host synchronization. */
struct OcDraftTree;
size_t oc_glimmer_attn_scratch(uint32_t n_ctx);
void oc_glimmer_attn(const float *q, const void *k, const void *v, float *out,
                     uint32_t n, uint32_t pos0, const uint32_t *d_pos,
                     uint32_t window, uint32_t mask, const struct OcDraftTree *tree,
                     void *scratch, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
