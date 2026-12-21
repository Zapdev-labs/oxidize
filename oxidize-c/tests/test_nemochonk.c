#include <criterion/criterion.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "oxidize/nemochonk.h"

Test(nemochonk, released_layout)
{
    const char *pattern =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    size_t n = 0;
    cr_assert_eq(oc_nemochonk_parse_layout(pattern, 72, NULL, 0, &n), OC_OK);
    cr_assert_eq(n, 40);
    OcNemoChonkBlock blocks[40];
    cr_assert_eq(oc_nemochonk_parse_layout(pattern, 72, blocks, 40, &n), OC_OK);
    size_t mixers[2] = {0}, ffns[3] = {0}, next_sublayer = 0;
    for (size_t b = 0; b < n; ++b) {
        const OcNemoChonkBlock *block = &blocks[b];
        cr_assert_eq(block->mixer_index, next_sublayer++);
        cr_assert_eq(pattern[block->mixer_index],
                     block->mixer == OC_NEMOCHONK_GDP ? 'M' : '*');
        ++mixers[block->mixer];
        ++ffns[block->ffn];
        if (block->ffn == OC_NEMOCHONK_NO_FFN) {
            cr_assert_eq(block->ffn_index, SIZE_MAX);
            cr_assert_eq(block->ffn_tensor_index, SIZE_MAX);
        } else {
            cr_assert_eq(block->ffn_index, next_sublayer++);
            cr_assert_eq(pattern[block->ffn_index],
                         block->ffn == OC_NEMOCHONK_DENSE_FFN ? '-' : 'E');
            cr_assert_eq(block->ffn_tensor_index, block->ffn == OC_NEMOCHONK_DENSE_FFN
                                                 ? block->ffn_index : block->mixer_index);
        }
    }
    cr_assert_eq(next_sublayer, 72);
    cr_assert_eq(mixers[OC_NEMOCHONK_GDP], 32);
    cr_assert_eq(mixers[OC_NEMOCHONK_SPARSE_MQA], 8);
    cr_assert_eq(ffns[OC_NEMOCHONK_DENSE_FFN], 4);
    cr_assert_eq(ffns[OC_NEMOCHONK_LATENT_MOE], 28);
    cr_assert_eq(ffns[OC_NEMOCHONK_NO_FFN], 8);
}

Test(nemochonk, rejects_invalid_layout_without_partial_output)
{
    OcNemoChonkBlock block = {.mixer_index = 99};
    size_t n = 99;
    const char *invalid[] = {"", "-M", "M--", "ME-", "M?"};
    for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); ++i)
        cr_assert_eq(oc_nemochonk_parse_layout(invalid[i], strlen(invalid[i]),
                                              &block, 1, &n), OC_ERR_FORMAT);
    cr_assert_eq(oc_nemochonk_parse_layout("M-", 1, &block, 1, &n), OC_ERR_FORMAT);
    cr_assert_eq(oc_nemochonk_parse_layout("M*", 2, &block, 1, &n), OC_ERR_INVALID_ARG);
    cr_assert_eq(block.mixer_index, 99);
    cr_assert_eq(n, 99);
}

Test(nemochonk, wide_residual_read_and_write)
{
    const float read[] = {0.0f, logf(3.0f), -logf(3.0f)};
    const float write[] = {-logf(3.0f), 0.0f, logf(3.0f)};
    const float retain[] = {0.0f, logf(3.0f), -logf(3.0f)};
    float state[] = {4, 8, 10, 20, -8, -16}, mixed[2];
    const float branch[] = {2, -2};
    OcNemoChonkResidual site;
    cr_assert_eq(oc_nemochonk_residual_init(&site, read, write, retain, 0.1f), OC_OK);
    cr_assert_eq(oc_nemochonk_residual_read(&site, state, 2, mixed), OC_OK);
    cr_assert_float_eq(mixed[0], 7.5f, 1e-6f);
    cr_assert_float_eq(mixed[1], 15.0f, 1e-6f);
    cr_assert_eq(oc_nemochonk_residual_write(&site, state, 2, branch), OC_OK);
    const float expected[] = {4.8f, 6.6f, 11.75f, 17.5f, -4.4f, -17.8f};
    for (size_t j = 0; j < 6; ++j) cr_assert_float_eq(state[j], expected[j], 2e-6f);
}

Test(nemochonk, wide_residual_readout_and_invalid_writer)
{
    const float logits[] = {-100.0f, 0.0f, 100.0f};
    float state[] = {4, 8, 16}, mixed = 0;
    OcNemoChonkResidual site;
    cr_assert_eq(oc_nemochonk_residual_init(&site, logits, NULL, NULL, 0), OC_OK);
    cr_assert_eq(oc_nemochonk_residual_read(&site, state, 1, &mixed), OC_OK);
    cr_assert_float_eq(mixed, 20.0f, 1e-6f);
    cr_assert_eq(oc_nemochonk_residual_write(&site, state, 1, &mixed), OC_ERR_INVALID_ARG);
    cr_assert_eq(oc_nemochonk_residual_init(&site, logits, logits, NULL, 0.1f), OC_ERR_INVALID_ARG);
    cr_assert_eq(oc_nemochonk_residual_init(&site, logits, logits, logits, NAN), OC_ERR_INVALID_ARG);
    cr_assert_eq(oc_nemochonk_residual_read(&site, state, SIZE_MAX, &mixed), OC_ERR_INVALID_ARG);
    cr_assert_float_eq(state[1], 8.0f, 1e-6f);
}

static void reference_step(float *state, const float *q, const float *keys,
                           const float *values, const float *beta, float decay,
                           float scale, size_t dk, size_t dv, size_t steps, float *out)
{
    for (size_t j = 0; j < dk * dv; ++j) state[j] *= decay;
    for (size_t s = 0; s < steps; ++s) {
        for (size_t i = 0; i < dv; ++i) {
            float prediction = 0.0f;
            for (size_t j = 0; j < dk; ++j)
                prediction += state[i * dk + j] * keys[s * dk + j];
            float correction = beta[s] * (values[s * dv + i] - prediction);
            for (size_t j = 0; j < dk; ++j)
                state[i * dk + j] += correction * keys[s * dk + j];
        }
    }
    for (size_t i = 0; i < dv; ++i) {
        float dot = 0.0f;
        for (size_t j = 0; j < dk; ++j) dot += state[i * dk + j] * q[j];
        out[i] = scale * dot;
    }
}

Test(nemochonk, gdp_matches_step_major_recurrence)
{
    enum { DK = 128, DV = 64, STEPS = 3 };
    float state[DK * DV], ref[DK * DV], q[DK], keys[STEPS * DK], values[STEPS * DV];
    float out[DV], expected[DV], beta[] = {0.7f, 0.2f, 0.9f};
    for (size_t j = 0; j < DK * DV; ++j)
        state[j] = ((int)(j % 17) - 8) * 0.03125f;
    memcpy(ref, state, sizeof(state));
    for (size_t j = 0; j < DK; ++j) q[j] = (j & 1) ? -0.08838835f : 0.08838835f;
    for (size_t j = 0; j < STEPS * DK; ++j)
        keys[j] = (j % (3 + j / DK)) ? 0.08838835f : -0.08838835f;
    for (size_t j = 0; j < STEPS * DV; ++j) values[j] = ((int)(j % 11) - 5) * 0.125f;

    for (size_t t = 0; t < 8; ++t) {
        size_t steps = t == 0 ? 1 : STEPS;
        float decay = t == 7 ? 0.0f : 0.85f;
        float scale = 0.08838835f;
        reference_step(ref, q, keys, values, beta, decay, scale, DK, DV, steps, expected);
        cr_assert_eq(oc_nemochonk_gdp_step(state, q, keys, values, beta,
                                          decay, scale, DK, DV, steps, out), OC_OK);
        for (size_t j = 0; j < DK * DV; ++j)
            cr_assert_float_eq(state[j], ref[j], 1e-6f);
        for (size_t j = 0; j < DV; ++j)
            cr_assert_float_eq(out[j], expected[j], 1e-6f);
    }
}

Test(nemochonk, gdp_applies_decay_once_and_preserves_update_order)
{
    float state = 8, q = 1, keys[] = {1, 1, 1}, values[] = {0, 6, 10};
    float beta[] = {0.5f, 0.5f, 0.5f}, out = 0;
    /* 8 * .5 = 4, then 4 -> 2 -> 4 -> 7. */
    cr_assert_eq(oc_nemochonk_gdp_step(&state, &q, keys, values, beta, 0.5f, 0.25f,
                                      1, 1, 3, &out), OC_OK);
    cr_assert_float_eq(state, 7.0f, 1e-6f);
    cr_assert_float_eq(out, 1.75f, 1e-6f);
    cr_assert_eq(oc_nemochonk_gdp_step(&state, &q, keys, values, beta, 0.5f, 0.25f,
                                      SIZE_MAX, 1, 3, &out), OC_ERR_INVALID_ARG);
    cr_assert_float_eq(state, 7.0f, 1e-6f);
}
