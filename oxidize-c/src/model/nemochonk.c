#include "oxidize/nemochonk.h"

#include <math.h>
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

static float sigmoid(float x)
{
    const float z = expf(-fabsf(x));
    return x < 0 ? z / (1.0f + z) : 1.0f / (1.0f + z);
}

OcError oc_nemochonk_residual_init(OcNemoChonkResidual *site, const float *read_logit,
                                 const float *write_logit, const float *retention_logit,
                                 float max_forget)
{
    if (!site || !read_logit || (!!write_logit != !!retention_logit) ||
        !isfinite(max_forget) || max_forget < 0.0f || max_forget > 1.0f)
        return OC_ERR_INVALID_ARG;
    OcNemoChonkResidual next = {.has_writer = write_logit != NULL};
    for (size_t i = 0; i < OC_NEMOCHONK_RESIDUAL_STREAMS; ++i) {
        if (!isfinite(read_logit[i])) return OC_ERR_INVALID_ARG;
        next.read[i] = sigmoid(read_logit[i]);
        if (next.has_writer) {
            if (!isfinite(write_logit[i]) || !isfinite(retention_logit[i]))
                return OC_ERR_INVALID_ARG;
            next.write[i] = 2.0f * sigmoid(write_logit[i]);
            next.retain[i] = 1.0f - max_forget * sigmoid(-retention_logit[i]);
        }
    }
    *site = next;
    return OC_OK;
}

static bool residual_width_valid(size_t width)
{
    return width && width <= SIZE_MAX / sizeof(float) / OC_NEMOCHONK_RESIDUAL_STREAMS;
}

OcError oc_nemochonk_residual_read(const OcNemoChonkResidual *restrict site,
                                 const float *restrict state, size_t width,
                                 float *restrict mixed)
{
    if (!site || !state || !mixed || !residual_width_valid(width))
        return OC_ERR_INVALID_ARG;
    const float *s0 = state, *s1 = state + width, *s2 = state + 2 * width;
    const float a0 = site->read[0], a1 = site->read[1], a2 = site->read[2];
    for (size_t i = 0; i < width; ++i)
        mixed[i] = (a0 * s0[i] + a1 * s1[i]) + a2 * s2[i];
    return OC_OK;
}

OcError oc_nemochonk_residual_write(const OcNemoChonkResidual *restrict site,
                                  float *restrict state, size_t width,
                                  const float *restrict branch)
{
    if (!site || !site->has_writer || !state || !branch || !residual_width_valid(width))
        return OC_ERR_INVALID_ARG;
    float *s0 = state, *s1 = state + width, *s2 = state + 2 * width;
    const float w0 = site->write[0], w1 = site->write[1], w2 = site->write[2];
    const float r0 = site->retain[0], r1 = site->retain[1], r2 = site->retain[2];
    for (size_t i = 0; i < width; ++i) {
        float y = branch[i];
        s0[i] = r0 * s0[i] + w0 * y;
        s1[i] = r1 * s1[i] + w1 * y;
        s2[i] = r2 * s2[i] + w2 * y;
    }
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
