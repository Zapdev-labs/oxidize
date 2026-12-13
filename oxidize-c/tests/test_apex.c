#include <criterion/criterion.h>
#include <math.h>
#include <stdlib.h>
#include "oxidize/quant.h"
#include "../src/compute/quant_tables.h"
#include "../src/backends/apex/routing.h"
#include "../src/backends/apex/unpack.h"

Test(apex, cuda_row_layout_matches_scalar)
{
    const int types[] = {8, 10, 12, 16, 30};
    uint8_t data[1024];
    float expected[512];
    for (int i = 0; i < 1024; i++)
        data[i] = (uint8_t)(i * 97 + 19);
    for (size_t j = 0; j < sizeof types / sizeof *types; j++) {
        int type = types[j];
        OcGgufQuantizationType q = oc_quant_type_from_ggml_id(type);
        size_t bytes = oc_quantized_size(q, 512);
        cr_assert_eq(oc_quant_dequant_row_scalar(q, data, bytes, expected, 512), OC_OK);
        for (int k = 0; k < 512; k++) {
            float x = apex_coefficient(data, type, k, IQ2XXS_GRID, KSIGNS_IQ2XS);
            cr_assert(x == expected[k] || (isnan(x) && isnan(expected[k])),
                      "ggml type %d, element %d, got %g vs %g", type, k, x, expected[k]);
        }
    }
}

Test(apex, correction_bias_selects_but_does_not_scale_experts)
{
    float logits[EXPERTS] = {0}, bias[EXPERTS] = {0}, weights[ACTIVE];
    int ids[ACTIVE];
    bias[220] = 20;
    logits[12] = logf(3);
    apex_route(logits, bias, ids, weights);
    cr_assert_eq(ids[0], 220);
    cr_assert_eq(ids[1], 12);
    cr_assert_float_eq(weights[1] / weights[0], 1.5f, 1e-5f);
    float sum = 0;
    for (int j = 0; j < ACTIVE; j++)
        sum += weights[j];
    cr_assert_float_eq(sum, 2.5f, 1e-5f);
}

Test(apex, complete_pools_and_causal_tail)
{
    float scores[MAX_CTX / POOL];
    int selected[WINDOW + POOL];
    for (int i = 0; i < MAX_CTX / POOL; i++)
        scores[i] = (float)i;
    cr_assert_eq(apex_select_keys(scores, selected, 2051), 2051);
    for (int i = 0; i < 2051; i++)
        cr_assert_eq(selected[i], i);
    int n = apex_select_keys(scores, selected, MAX_CTX - 1);
    cr_assert_eq(n, 2051);
    bool seen[MAX_CTX] = {0};
    for (int j = 0; j < n; j++) {
        int id = selected[j];
        cr_assert(id >= MAX_CTX - 1 - n && id < MAX_CTX - 1 && !seen[id]);
        seen[id] = true;
    }
    for (int i = 0; i < 3; i++)
        cr_assert_eq(selected[WINDOW + i], MAX_CTX - 4 + i);
}

Test(apex, connector_conserves_both_axes)
{
    float a[4][4] = {{2, 1, 0, -1}, {-1, 0, 1, 2}, {-2, 0, 2, 1}, {1, -2, -1, 0}};
    apex_balance(a);
    for (int i = 0; i < 4; i++) {
        float r = 0, c = 0;
        for (int j = 0; j < 4; j++) {
            r += a[i][j];
            c += a[j][i];
        }
        cr_assert_float_eq(r, 1.f, 1e-4f);
        cr_assert_float_eq(c, 1.f, 1e-4f);
    }
}
