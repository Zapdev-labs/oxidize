/*
 * qwen4_vk.h - Vulkan offload of the qwen4exp output head (prototype).
 *
 * The first stage of the qwen4exp GPU path: the lm_head is one dense,
 * dependency-free GEMV over the whole vocabulary, it is the largest single
 * tensor read per token, and a Vulkan buffer keeps it resident. The rest of
 * the model stays on the CPU for now.
 */
#ifndef OXIDIZE_QWEN4_VK_H
#define OXIDIZE_QWEN4_VK_H

#include "oxidize/error.h"

#ifdef __cplusplus
extern "C" {
#endif

struct OcLlamaSession;

typedef struct OcQ4Gpu OcQ4Gpu;

/* Attach a Vulkan output-head offload to a qwen4exp session. Returns
 * OC_ERR_BACKEND when the build has no Vulkan, the head's quant type has no
 * shader, or the device cannot host it; the session then keeps the CPU path. */
OcError oc_q4_vk_attach(struct OcLlamaSession *s);

/* y = lm_head * x on the GPU. OC_ERR_BACKEND when g is NULL or a submit fails. */
OcError oc_q4_vk_lm_head(OcQ4Gpu *g, const float *x, float *y);

/* Debug: copy the shader's per-lane partial tail (lane 0..n-1 of one row). */
OcError oc_q4_vk_tail(OcQ4Gpu *g, float *dst, uint32_t n);

void oc_q4_vk_free(OcQ4Gpu *g);

#ifdef __cplusplus
}
#endif

#endif
