#define _POSIX_C_SOURCE 200809L
/* test_lora.c — LoRA adapter inference tests. */
#include <criterion/criterion.h>
#include "oxidize/finetune.h"
#include "oxidize/lora.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

Test(lora, model_init_free)
{
    OcLoraModel lm;
    cr_assert_eq(oc_lora_model_init(&lm, 4), OC_OK);
    cr_assert_eq(lm.n_layers, 4);
    cr_assert_not_null(lm.q_adapters);
    cr_assert(!oc_lora_is_active(&lm));
    oc_lora_model_free(&lm);
    cr_assert_null(lm.q_adapters);
}

Test(lora, set_adapter)
{
    OcLoraModel lm;
    cr_assert_eq(oc_lora_model_init(&lm, 2), OC_OK);

    /* Create a simple rank-2 adapter for q_proj of layer 0.
     * a: [2, 4] (rank=2, cols=4)
     * b: [3, 2] (rows=3, rank=2) */
    float a[] = {1, 0, 0, 0,  /* row 0 */
                 0, 1, 0, 0}; /* row 1 */
    float b[] = {1, 0,  /* row 0 */
                 0, 1,  /* row 1 */
                 1, 1}; /* row 2 */
    /* We need to malloc since lora takes ownership. */
    float *a_copy = malloc(sizeof(a));
    float *b_copy = malloc(sizeof(b));
    cr_assert_not_null(a_copy, "malloc");
    cr_assert_not_null(b_copy, "malloc");
    memcpy(a_copy, a, sizeof(a));
    memcpy(b_copy, b, sizeof(b));

    cr_assert_eq(oc_lora_set_adapter(&lm, 0, "q_proj",
        a_copy, b_copy, 2, 3, 4, 2.0f), OC_OK);
    cr_assert(oc_lora_is_active(&lm));
    cr_assert_eq(lm.q_adapters[0].rank, 2);
    cr_assert_eq(lm.q_adapters[0].rows, 3);
    cr_assert_eq(lm.q_adapters[0].cols, 4);
    cr_assert_float_eq(lm.q_adapters[0].alpha, 2.0f, 1e-6f);

    oc_lora_model_free(&lm);
}

Test(lora, apply_identity)
{
    /* A is identity (rank=2, cols=2), B is identity (rows=2, rank=2).
     * delta = alpha * B @ (A @ x) = alpha * x. */
    float a[] = {1, 0, 0, 1};
    float b[] = {1, 0, 0, 1};
    OcLoraAdapter adapter = {
        .a = a, .b = b, .rank = 2, .rows = 2, .cols = 2, .alpha = 1.0f
    };

    float x[] = {3.0f, 5.0f};
    float out[] = {0.0f, 0.0f};
    float temp[2];
    oc_lora_apply(&adapter, x, out, temp);

    cr_assert_float_eq(out[0], 3.0f, 1e-5f);
    cr_assert_float_eq(out[1], 5.0f, 1e-5f);
}

Test(lora, apply_scaling)
{
    /* With alpha=2, output should be 2x. */
    float a[] = {1, 0, 0, 1};
    float b[] = {1, 0, 0, 1};
    OcLoraAdapter adapter = {
        .a = a, .b = b, .rank = 2, .rows = 2, .cols = 2, .alpha = 2.0f
    };
    float x[] = {3.0f, 5.0f};
    float out[] = {10.0f, 20.0f}; /* existing values */
    float temp[2];
    oc_lora_apply(&adapter, x, out, temp);
    /* out += 2 * x */
    cr_assert_float_eq(out[0], 16.0f, 1e-5f);
    cr_assert_float_eq(out[1], 30.0f, 1e-5f);
}

Test(lora, apply_null_safety)
{
    /* Should not crash with NULL inputs. */
    OcLoraAdapter adapter = {0};
    float x[] = {1.0f};
    float out[] = {0.0f};
    float temp[1];
    oc_lora_apply(&adapter, x, out, temp);
    /* out should be unchanged. */
    cr_assert_float_eq(out[0], 0.0f, 1e-6f);
}

Test(lora, set_invalid_weight_name)
{
    OcLoraModel lm;
    cr_assert_eq(oc_lora_model_init(&lm, 1), OC_OK);
    float dummy[1] = {0};
    cr_assert_neq(oc_lora_set_adapter(&lm, 0, "invalid_proj",
        dummy, dummy, 1, 1, 1, 1.0f), OC_OK);
    oc_lora_model_free(&lm);
}

/* ─── LoRA plan tests ───────────────────────────────────────────────── */

Test(lora_plan, basic_match)
{
    const char *base[] = {"blk.0.attn_q.weight", "blk.0.attn_v.weight"};
    const char *adapter[] = {
        "blk.0.attn_q.weight.lora_a.weight",
        "blk.0.attn_q.weight.lora_b.weight",
    };

    OcLoraPlan plan;
    OcLoraPlanError e = oc_lora_plan_application(base, 2, adapter, 2, 0, &plan);
    cr_assert_eq(e, OC_LORA_PLAN_OK);
    cr_assert_eq(plan.kind, OC_ADAPTER_LORA);
    cr_assert_eq(plan.n_targets, 1);
    cr_assert_str_eq(plan.targets[0].base_tensor, "blk.0.attn_q.weight");
    cr_assert_eq(plan.n_missing, 0);
    oc_lora_plan_free(&plan);
}

Test(lora_plan, qlora_kind)
{
    const char *base[] = {"blk.0.attn_q.weight"};
    const char *adapter[] = {
        "blk.0.attn_q.weight.lora_a.weight",
        "blk.0.attn_q.weight.lora_b.weight",
    };

    OcLoraPlan plan;
    /* base_qtype=1 means quantized -> Qlora */
    OcLoraPlanError e = oc_lora_plan_application(base, 1, adapter, 2, 1, &plan);
    cr_assert_eq(e, OC_LORA_PLAN_OK);
    cr_assert_eq(plan.kind, OC_ADAPTER_QLORA);
    oc_lora_plan_free(&plan);
}

Test(lora_plan, missing_base_tensor)
{
    const char *base[] = {"blk.0.attn_q.weight"};
    const char *adapter[] = {
        "blk.0.attn_q.weight.lora_a.weight",
        "blk.0.attn_q.weight.lora_b.weight",
        "blk.0.attn_v.weight.lora_a.weight",
        "blk.0.attn_v.weight.lora_b.weight",
    };

    OcLoraPlan plan;
    OcLoraPlanError e = oc_lora_plan_application(base, 1, adapter, 4, 0, &plan);
    cr_assert_eq(e, OC_LORA_PLAN_OK);
    cr_assert_eq(plan.n_targets, 2);
    cr_assert_eq(plan.n_missing, 1);
    cr_assert_str_eq(plan.missing_base_tensors[0], "blk.0.attn_v.weight");
    oc_lora_plan_free(&plan);
}

Test(lora_plan, missing_pair_for_a)
{
    const char *base[] = {"blk.0.attn_q.weight"};
    const char *adapter[] = {
        "blk.0.attn_q.weight.lora_a.weight",
        /* no lora_b */
    };

    OcLoraPlan plan;
    OcLoraPlanError e = oc_lora_plan_application(base, 1, adapter, 1, 0, &plan);
    cr_assert_eq(e, OC_LORA_PLAN_MISSING_PAIR_FOR_A);
}

Test(lora_plan, missing_pair_for_b)
{
    const char *base[] = {"blk.0.attn_q.weight"};
    const char *adapter[] = {
        "blk.0.attn_q.weight.lora_b.weight",
        /* no lora_a */
    };

    OcLoraPlan plan;
    OcLoraPlanError e = oc_lora_plan_application(base, 1, adapter, 1, 0, &plan);
    cr_assert_eq(e, OC_LORA_PLAN_MISSING_PAIR_FOR_B);
}

/* LeakSanitizer flags these if the strings copied for the already-matched
 * attn_q pair outlive the failed plan. */
Test(lora_plan, missing_pair_for_a_after_match_frees_targets)
{
    const char *base[] = {"blk.0.attn_q.weight"};
    const char *adapter[] = {
        "blk.0.attn_q.weight.lora_a.weight",
        "blk.0.attn_q.weight.lora_b.weight",
        "blk.0.attn_v.weight.lora_a.weight",
    };

    OcLoraPlan plan;
    OcLoraPlanError e = oc_lora_plan_application(base, 1, adapter, 3, 0, &plan);
    cr_assert_eq(e, OC_LORA_PLAN_MISSING_PAIR_FOR_A);
}

Test(lora_plan, missing_pair_for_b_after_match_frees_targets)
{
    const char *base[] = {"blk.0.attn_q.weight"};
    const char *adapter[] = {
        "blk.0.attn_q.weight.lora_a.weight",
        "blk.0.attn_q.weight.lora_b.weight",
        "blk.0.attn_v.weight.lora_b.weight",
    };

    OcLoraPlan plan;
    OcLoraPlanError e = oc_lora_plan_application(base, 1, adapter, 3, 0, &plan);
    cr_assert_eq(e, OC_LORA_PLAN_MISSING_PAIR_FOR_B);
}

Test(lora_plan, duplicate_pair)
{
    const char *base[] = {"blk.0.attn_q.weight"};
    const char *adapter[] = {
        "blk.0.attn_q.weight.lora_a.weight",
        "blk.0.attn_q.weight.lora_a.weight",
        "blk.0.attn_q.weight.lora_b.weight",
    };

    OcLoraPlan plan;
    OcLoraPlanError e = oc_lora_plan_application(base, 1, adapter, 3, 0, &plan);
    cr_assert_eq(e, OC_LORA_PLAN_DUPLICATE_PAIR);
}

Test(lora_plan, multi_pair)
{
    const char *base[] = {
        "blk.0.attn_q.weight",
        "blk.0.attn_v.weight",
        "blk.1.ffn_gate.weight",
    };
    const char *adapter[] = {
        "blk.0.attn_q.weight.lora_a.weight",
        "blk.0.attn_q.weight.lora_b.weight",
        "blk.0.attn_v.weight.lora_a.weight",
        "blk.0.attn_v.weight.lora_b.weight",
        "blk.1.ffn_gate.weight.lora_a.weight",
        "blk.1.ffn_gate.weight.lora_b.weight",
    };

    OcLoraPlan plan;
    OcLoraPlanError e = oc_lora_plan_application(base, 3, adapter, 6, 0, &plan);
    cr_assert_eq(e, OC_LORA_PLAN_OK);
    cr_assert_eq(plan.n_targets, 3);
    cr_assert_eq(plan.n_missing, 0);
    oc_lora_plan_free(&plan);
}

Test(lora_plan, empty_adapters)
{
    const char *base[] = {"blk.0.attn_q.weight"};

    OcLoraPlan plan;
    OcLoraPlanError e = oc_lora_plan_application(base, 1, NULL, 0, 0, &plan);
    cr_assert_eq(e, OC_LORA_PLAN_OK);
    cr_assert_eq(plan.n_targets, 0);
    oc_lora_plan_free(&plan);
}

Test(lora_plan, null_safety)
{
    OcLoraPlan plan;
    cr_assert_eq(oc_lora_plan_application(NULL, 0, NULL, 0, 0, NULL), OC_LORA_PLAN_INVALID_ARG);
    const char *base[] = {"x"};
    cr_assert_eq(oc_lora_plan_application(base, 1, NULL, 0, 0, NULL), OC_LORA_PLAN_INVALID_ARG);
}

Test(lora_plan, no_adapters_on_base)
{
    /* adapter has no lora tensors, should produce empty plan. */
    const char *base[] = {"blk.0.attn_q.weight"};
    const char *adapter[] = {"blk.0.attn_q.weight"};

    OcLoraPlan plan;
    OcLoraPlanError e = oc_lora_plan_application(base, 1, adapter, 1, 0, &plan);
    cr_assert_eq(e, OC_LORA_PLAN_OK);
    cr_assert_eq(plan.n_targets, 0);
    oc_lora_plan_free(&plan);
}

Test(lora, extra_adapter_names)
{
    OcLoraModel lm;
    cr_assert_eq(oc_lora_model_init(&lm, 1), OC_OK);

    float *a = calloc(2u * 4u, sizeof(float));
    float *b = calloc(3u * 2u, sizeof(float));
    cr_assert(a && b);
    cr_assert_eq(oc_lora_set_adapter(&lm, 0, "shexp_gate", a, b, 2, 3, 4, 2.0f),
                 OC_OK);
    cr_assert_eq(lm.shexp_gate_adapters[0].rank, 2);
    cr_assert_eq(lm.max_rank, 2);
    cr_assert_float_eq(lm.scale, 2.0f, 1e-6f);

    float *a2 = calloc(2u * 4u, sizeof(float));
    float *b2 = calloc(8u * 2u, sizeof(float));
    cr_assert(a2 && b2);
    cr_assert_eq(oc_lora_set_adapter(&lm, 0, "in_proj_qkv", a2, b2, 2, 8, 4, 2.0f),
                 OC_OK);
    cr_assert_eq(lm.ssm_qkv_adapters[0].rows, 8);
    oc_lora_model_free(&lm);
}

Test(lora, load_safetensors_q_proj)
{
    float a[8] = {1, 0, 0, 0, 0, 1, 0, 0};
    float b[6] = {1, 0, 0, 1, 1, 1};
    char path[] = "/tmp/oc_lora_XXXXXX";
    int fd = mkstemp(path);
    cr_assert(fd >= 0);
    FILE *fp = fdopen(fd, "wb");
    cr_assert_not_null(fp);
    const char *json =
        "{\"language_model.model.layers.0.self_attn.q_proj.lora_A.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[0,32]},"
        "\"language_model.model.layers.0.self_attn.q_proj.lora_B.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[3,2],\"data_offsets\":[32,56]}}";
    uint64_t hdr = (uint64_t)strlen(json);
    cr_assert_eq(fwrite(&hdr, 1, 8, fp), 8);
    cr_assert_eq(fwrite(json, 1, (size_t)hdr, fp), (size_t)hdr);
    cr_assert_eq(fwrite(a, sizeof(float), 8, fp), 8);
    cr_assert_eq(fwrite(b, sizeof(float), 6, fp), 6);
    fclose(fp);

    OcLoraModel lm;
    cr_assert_eq(oc_lora_model_init(&lm, 2), OC_OK);
    cr_assert_eq(oc_lora_load_safetensors(&lm, path, 0.0f), OC_OK);
    cr_assert(oc_lora_is_active(&lm));
    cr_assert_eq(lm.q_adapters[0].rank, 2);
    cr_assert_eq(lm.q_adapters[0].rows, 3);
    cr_assert_eq(lm.q_adapters[0].cols, 4);
    cr_assert_float_eq(lm.q_adapters[0].alpha, 2.0f, 1e-6f);
    oc_lora_model_free(&lm);
    unlink(path);
}

static void checkpoint_fixture(OcLoraModel *lm, const char *name)
{
    cr_assert_eq(oc_lora_model_init(lm, 1), OC_OK);
    float *a = calloc(4, sizeof(float));
    float *b = calloc(6, sizeof(float));
    cr_assert(a && b);
    a[3] = 3.5f;
    b[5] = -2.0f;
    cr_assert_eq(oc_lora_set_adapter(lm, 0, name, a, b, 2, 3, 2, 1.5f), OC_OK);
}

Test(lora_checkpoint, atomic_private_replacement_and_roundtrip)
{
    char path[] = "/tmp/oc_ckpt_XXXXXX";
    int fd = mkstemp(path);
    cr_assert_geq(fd, 0);
    struct stat before, after;
    cr_assert_eq(fstat(fd, &before), 0);
    OcLoraModel lm, loaded;
    checkpoint_fixture(&lm, "ssm_beta");
    cr_assert_eq(oc_lora_save(&lm, path), OC_OK);
    cr_assert_eq(stat(path, &after), 0);
    cr_assert_neq(before.st_ino, after.st_ino);
    cr_assert_eq(after.st_mode & 0777, 0600);
    close(fd);

    /* The last adapter fails validation after all previous slots were
     * written. The last good checkpoint must still be in place. */
    lm.ssm_beta_adapters[0].b[5] = NAN;
    cr_assert_eq(oc_lora_save(&lm, path), OC_ERR_INVALID_ARG);
    free(lm.ssm_beta_adapters[0].b);
    lm.ssm_beta_adapters[0].b = NULL;
    cr_assert_eq(oc_lora_save(&lm, path), OC_ERR_INVALID_ARG);
    oc_lora_model_free(&lm);
    cr_assert_eq(oc_lora_load(path, &loaded), OC_OK);
    cr_assert(loaded.active);
    cr_assert_eq(loaded.max_rank, 2);
    cr_assert_eq(loaded.ssm_beta_adapters[0].a[3], 3.5f);
    cr_assert_eq(loaded.ssm_beta_adapters[0].b[5], -2.0f);
    oc_lora_model_free(&loaded);
    unlink(path);
}

Test(lora_checkpoint, legacy_seven_kinds)
{
    char path[] = "/tmp/oc_ckpt_XXXXXX";
    int fd = mkstemp(path);
    cr_assert_geq(fd, 0);
    close(fd);
    OcLoraModel lm, loaded;
    checkpoint_fixture(&lm, "q_proj");
    cr_assert_eq(oc_lora_save(&lm, path), OC_OK);
    oc_lora_model_free(&lm);
    /* LORA ends after the seven original arrays. */
    const uint32_t magic = 0x4C4F5241;
    FILE *f = fopen(path, "r+b");
    cr_assert_not_null(f);
    cr_assert_eq(fwrite(&magic, sizeof(magic), 1, f), 1);
    cr_assert_eq(fclose(f), 0);
    struct stat st;
    cr_assert_eq(stat(path, &st), 0);
    cr_assert_eq(truncate(path, st.st_size - 8 * (3 * sizeof(uint32_t) + sizeof(float))), 0);
    cr_assert_eq(oc_lora_load(path, &loaded), OC_OK);
    cr_assert_eq(loaded.max_rank, 2);
    cr_assert_eq(loaded.q_adapters[0].b[5], -2.0f);
    cr_assert_eq(loaded.ssm_beta_adapters[0].rank, 0);
    oc_lora_model_free(&loaded);
    unlink(path);
}

Test(lora_checkpoint, reject_malformed_without_publishing_partial_state)
{
    char path[] = "/tmp/oc_ckpt_XXXXXX";
    int fd = mkstemp(path);
    cr_assert_geq(fd, 0);
    close(fd);
    OcLoraModel lm, loaded = { .n_layers = 47 };
    checkpoint_fixture(&lm, "q_proj");
    const long flag = sizeof(uint32_t) + sizeof(size_t);
    const long shape = flag + sizeof(bool);
    const long alpha = shape + 3 * sizeof(uint32_t);
    const uint32_t huge = UINT32_MAX, zero = 0;
    const unsigned char bad_flag = 2;
    const float inf = INFINITY;
    struct { long offset; const void *bytes; size_t size; } cases[] = {
        {flag, &bad_flag, sizeof(bad_flag)},
        {shape, &huge, sizeof(huge)},
        {shape + sizeof(uint32_t), &zero, sizeof(zero)},
        {alpha, &inf, sizeof(inf)},
        {alpha + sizeof(float), &inf, sizeof(inf)},
        {-1, &bad_flag, sizeof(bad_flag)}, /* trailing garbage */
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        cr_assert_eq(oc_lora_save(&lm, path), OC_OK);
        FILE *f = fopen(path, "r+b");
        cr_assert_not_null(f);
        if (cases[i].offset < 0) cr_assert_eq(fseek(f, 0, SEEK_END), 0);
        else cr_assert_eq(fseek(f, cases[i].offset, SEEK_SET), 0);
        cr_assert_eq(fwrite(cases[i].bytes, cases[i].size, 1, f), 1);
        cr_assert_eq(fclose(f), 0);
        cr_assert_eq(oc_lora_load(path, &loaded), OC_ERR_FORMAT, "case %zu", i);
        cr_assert_eq(loaded.n_layers, 47);
    }
    cr_assert_eq(truncate(path, shape), 0);
    cr_assert_eq(oc_lora_load(path, &loaded), OC_ERR_FORMAT);
    cr_assert_eq(loaded.n_layers, 47);
    oc_lora_model_free(&lm);
    unlink(path);
}
