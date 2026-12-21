#include "oxidize/nemochonk.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

OcError oc_nemochonk_parse_layout(const char *pattern, size_t expected_sublayers,
                                OcNemoChonkBlock *blocks, size_t capacity,
                                size_t *block_count)
{
    if (!pattern || !block_count || (!blocks && capacity))
        return OC_ERR_INVALID_ARG;

    size_t n = strlen(pattern);
    if (!n || n != expected_sublayers) return OC_ERR_FORMAT;

    size_t count = 0;
    bool can_attach_ffn = false;
    for (size_t i = 0; i < n; ++i) {
        switch (pattern[i]) {
        case 'M':
        case '*':
            ++count;
            can_attach_ffn = true;
            break;
        case '-':
        case 'E':
            if (!can_attach_ffn) return OC_ERR_FORMAT;
            can_attach_ffn = false;
            break;
        default:
            return OC_ERR_FORMAT;
        }
    }
    if (blocks) {
        if (capacity < count) return OC_ERR_INVALID_ARG;
        size_t j = 0;
        for (size_t i = 0; i < n; ++i) {
            char c = pattern[i];
            if (c == 'M' || c == '*') {
                blocks[j++] = (OcNemoChonkBlock){
                    .mixer = c == 'M' ? OC_NEMOCHONK_GDP : OC_NEMOCHONK_SPARSE_MQA,
                    .ffn = OC_NEMOCHONK_NO_FFN,
                    .mixer_index = i,
                    .ffn_index = SIZE_MAX,
                    .ffn_tensor_index = SIZE_MAX,
                };
            } else {
                blocks[j - 1].ffn = c == '-' ? OC_NEMOCHONK_DENSE_FFN
                                              : OC_NEMOCHONK_LATENT_MOE;
                blocks[j - 1].ffn_index = i;
                blocks[j - 1].ffn_tensor_index = c == '-' ? i : blocks[j - 1].mixer_index;
            }
        }
    }
    *block_count = count;
    return OC_OK;
}

OcError oc_nemochonk_gdp_step(float *restrict state, const float *restrict q,
                            const float *restrict keys, const float *restrict values,
                            const float *restrict beta, float decay, float query_scale,
                            size_t dk, size_t dv, size_t steps, float *restrict output)
{
    const size_t max_elems = SIZE_MAX / sizeof(float);
    if (!state || !q || !keys || !values || !beta || !output || !dk || !dv || !steps ||
        dv > max_elems / dk || steps > max_elems / dk || steps > max_elems / dv)
        return OC_ERR_INVALID_ARG;

    /* Rows are independent. Apply every Householder update while the row is
     * hot instead of sweeping the full recurrent matrix for each update. */
    for (size_t i = 0; i < dv; ++i) {
        float *row = state + i * dk;
        float prediction = 0.0f;
        for (size_t j = 0; j < dk; ++j) {
            row[j] *= decay;
            prediction += row[j] * keys[j];
        }
        float delta = beta[0] * (values[i] - prediction);
        for (size_t s = 1; s < steps; ++s) {
            const float *prev = keys + (s - 1) * dk;
            const float *next = prev + dk;
            prediction = 0.0f;
            for (size_t j = 0; j < dk; ++j) {
                row[j] += delta * prev[j];
                prediction += row[j] * next[j];
            }
            delta = beta[s] * (values[s * dv + i] - prediction);
        }
        const float *last = keys + (steps - 1) * dk;
        float result = 0.0f;
        for (size_t j = 0; j < dk; ++j) {
            row[j] += delta * last[j];
            result += row[j] * q[j];
        }
        output[i] = query_scale * result;
    }
    return OC_OK;
}
