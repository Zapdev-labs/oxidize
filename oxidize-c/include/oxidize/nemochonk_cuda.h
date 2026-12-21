#pragma once

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    OC_NEMOCHONK_GDP_HEADS = 24,
    OC_NEMOCHONK_GDP_DK = 128,
    OC_NEMOCHONK_GDP_DV = 64,
    OC_NEMOCHONK_GDP_STEPS = 3,
};

/* One token, all heads, contiguous FP32 device arrays (no aliasing):
 * state[head][dv][dk], q[head][dk], keys[head][step][dk],
 * values[head][step][dv], beta[head][step], decay[head], output[head][dv].
 * Zero state for a new sequence. q/keys are normalized by the caller;
 * values/beta/decay are post-activation. State updates in place.
 * Launch is asynchronous on stream; the return value checks launch status. */
cudaError_t oc_cuda_nemochonk_gdp_step(float *state, const float *q,
                                      const float *keys, const float *values,
                                      const float *beta, const float *decay,
                                      float query_scale, float *output,
                                      cudaStream_t stream);

#ifdef __cplusplus
}
#endif
