/* test_merge.c — checkpoint merge tests. */
#define _POSIX_C_SOURCE 200809L
#include <criterion/criterion.h>
#include "oxidize/merge.h"
#include "oxidize/gguf.h"
#include "oxidize/gguf_writer.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static void write_f32_gguf(const char *path, const float *v, uint64_t n)
{
    OcGgufWriter w;
    cr_assert_eq(oc_gguf_writer_init(path, "llama", &w), OC_OK);
    uint64_t dims[1] = { n };
    cr_assert_eq(oc_gguf_writer_add_tensor(&w, "t", 1, dims, 0, v,
                                           n * sizeof(float)), OC_OK);
    cr_assert_eq(oc_gguf_writer_finalize(&w), OC_OK);
    oc_gguf_writer_free(&w);
}

/* SLERP-merge one-tensor checkpoints `a` and `b` and read back the result. */
static void slerp_one_tensor(const float *a, const float *b, uint64_t n,
                             float t, float *out)
{
    char pa[128], pb[128], po[128];
    snprintf(pa, sizeof(pa), "/tmp/oc_merge_test_%d_a.gguf", (int)getpid());
    snprintf(pb, sizeof(pb), "/tmp/oc_merge_test_%d_b.gguf", (int)getpid());
    snprintf(po, sizeof(po), "/tmp/oc_merge_test_%d_o.gguf", (int)getpid());
    write_f32_gguf(pa, a, n);
    write_f32_gguf(pb, b, n);
    cr_assert_eq(oc_merge_slerp(pa, pb, t, po), OC_OK);

    OcGgufMmappedFile mf;
    cr_assert_eq(oc_gguf_map_open(po, &mf), OC_OK);
    const OcGgufTensorInfo *ti = oc_gguf_map_tensor_get(&mf, "t");
    cr_assert_not_null(ti);
    cr_assert_eq(ti->ggml_type, 0u);
    memcpy(out, oc_gguf_map_tensor_data(&mf, ti), n * sizeof(float));
    oc_gguf_map_free(&mf);
    unlink(pa);
    unlink(pb);
    unlink(po);
}

Test(merge, strategy_name)
{
    cr_assert_str_eq(oc_merge_strategy_name(OC_MERGE_LINEAR), "linear");
    cr_assert_str_eq(oc_merge_strategy_name(OC_MERGE_SLERP), "slerp");
    cr_assert_str_eq(oc_merge_strategy_name(OC_MERGE_TIES), "ties");
    cr_assert_str_eq(oc_merge_strategy_name(OC_MERGE_DARE), "dare");
}

Test(merge, null_config)
{
    cr_assert_neq(oc_merge_models(NULL), OC_OK);
}

Test(merge, linear_too_few_inputs)
{
    OcMergeInput inputs[] = {{"a.gguf", 1.0f}};
    cr_assert_neq(oc_merge_linear(inputs, 1, "out.gguf"), OC_OK);
}

Test(merge, slerp_null_paths)
{
    cr_assert_neq(oc_merge_slerp(NULL, NULL, 0.5f, NULL), OC_OK);
}

Test(merge, slerp_antipodal_tensors_fall_back_to_linear)
{
    /* b = -2a: the tensors point in opposite directions (theta = pi), where
     * the great circle is undefined and SLERP must not divide by sin(pi). */
    const float a[2] = { 1.0f, 2.0f };
    const float b[2] = { -2.0f, -4.0f };
    float out[2];
    slerp_one_tensor(a, b, 2, 0.5f, out);
    cr_assert_float_eq(out[0], 0.5f * a[0] + 0.5f * b[0], 1e-6f);
    cr_assert_float_eq(out[1], 0.5f * a[1] + 0.5f * b[1], 1e-6f);
}

Test(merge, slerp_interpolates_whole_tensor_along_great_circle)
{
    /* Orthogonal unit tensors: the midpoint lies at 45 degrees on the unit
     * circle, so both components are cos(pi/4) = sqrt(1/2). */
    const float a[2] = { 1.0f, 0.0f };
    const float b[2] = { 0.0f, 1.0f };
    float out[2];
    slerp_one_tensor(a, b, 2, 0.5f, out);
    cr_assert_float_eq(out[0], (float)sqrt(0.5), 1e-5f);
    cr_assert_float_eq(out[1], (float)sqrt(0.5), 1e-5f);
}
