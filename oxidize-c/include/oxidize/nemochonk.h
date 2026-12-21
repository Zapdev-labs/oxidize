#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "oxidize/error.h"

typedef enum {
    OC_NEMOCHONK_GDP,
    OC_NEMOCHONK_SPARSE_MQA,
} OcNemoChonkMixer;

typedef enum {
    OC_NEMOCHONK_NO_FFN,
    OC_NEMOCHONK_DENSE_FFN,
    OC_NEMOCHONK_LATENT_MOE,
} OcNemoChonkFfn;

typedef struct {
    OcNemoChonkMixer mixer;
    OcNemoChonkFfn ffn;
    size_t mixer_index;
    size_t ffn_index;        /* Pattern position, or SIZE_MAX for no FFN. */
    size_t ffn_tensor_index; /* Native layers.N index, or SIZE_MAX for no FFN. */
} OcNemoChonkBlock;

/* expected_sublayers is n_layers from native params.json (not the block
 * count). Native Megatron naming stores shortcut MoE tensors under the
 * preceding mixer, not the E slot. Dense FFNs use their own slot.
 * Pass NULL blocks and capacity 0 to count blocks without writing.
 * Neither blocks nor block_count is modified on error. */
OcError oc_nemochonk_parse_layout(const char *pattern, size_t expected_sublayers,
                                OcNemoChonkBlock *blocks, size_t capacity,
                                size_t *block_count);

enum { OC_NEMOCHONK_RESIDUAL_STREAMS = 3 };

typedef struct {
    float read[OC_NEMOCHONK_RESIDUAL_STREAMS];
    float write[OC_NEMOCHONK_RESIDUAL_STREAMS];
    float retain[OC_NEMOCHONK_RESIDUAL_STREAMS];
    bool has_writer;
} OcNemoChonkResidual;

/* Precompute static coefficients once per site at model load. Pass both
 * writer logits as NULL for the read-only shortcut or final readout. */
OcError oc_nemochonk_residual_init(OcNemoChonkResidual *site, const float *read_logit,
                                 const float *write_logit, const float *retention_logit,
                                 float max_forget);

/* One token, stream-major FP32 state [3][width]. Arrays do not overlap.
 * Read performs the mix before the caller's RMSNorm. Write injects the
 * computed branch output while retaining the original wide state in place. */
OcError oc_nemochonk_residual_read(const OcNemoChonkResidual *site, const float *state,
                                 size_t width, float *mixed);
OcError oc_nemochonk_residual_write(const OcNemoChonkResidual *site, float *state,
                                  size_t width, const float *branch);

/* One token, one GDP head. Arrays must not overlap. state[dv][dk] is
 * zero-initialized for a new sequence and updated in place. q[dk] and
 * keys[steps][dk] are already L2-normalized; query_scale is applied to the
 * output. values[steps][dv], beta[steps] and decay are post-activation.
 * The token decay is applied once, before the first update. */
OcError oc_nemochonk_gdp_step(float *state, const float *q, const float *keys,
                            const float *values, const float *beta, float decay,
                            float query_scale, size_t dk, size_t dv, size_t steps,
                            float *output);
