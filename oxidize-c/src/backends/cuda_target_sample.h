#pragma once

#include "oxidize/error.h"
#include <cuda_runtime.h>
#include <stdint.h>

struct OcDraftTree;
struct OcTargetSampler;

/* Sort and sample the target distribution. Each row is one conditional
 * distribution in a single sequence, never a separate request. */
OcError oc_target_sampler_create(OcTargetSampler **out, unsigned vocab, unsigned rows,
                                 cudaStream_t stream);
void oc_target_sampler_free(OcTargetSampler *sampler);
OcError oc_target_sample(OcTargetSampler *sampler, const float *logits, unsigned rows,
                         const OcDraftTree *tree, unsigned step, float temperature,
                         unsigned top_k, float top_p, uint64_t seed, uint32_t *tokens);
