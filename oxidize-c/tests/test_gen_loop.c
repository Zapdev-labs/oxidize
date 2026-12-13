/* test_gen_loop.c — Full generation loop tests. */
#include <criterion/criterion.h>
#include "oxidize/generation.h"
#include "oxidize/inf_model.h"
#include "oxidize/weight_storage.h"
#include "oxidize/layer_weights.h"
#include "oxidize/inference.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void fill_tiny_layer(OcLayerWeights *layer_out)
{
    OcLayerWeights layer;
    oc_layer_weights_init(&layer);

    layer.attn_norm = malloc(4 * sizeof(float));
    for (size_t i = 0; i < 4; i++) layer.attn_norm[i] = 1.0f;
    layer.n_attn_norm = 4;

    float *q_w = malloc(16 * sizeof(float));
    memset(q_w, 0, 16 * sizeof(float));
    for (size_t i = 0; i < 4; i++) q_w[i * 4 + i] = 1.0f;
    oc_weight_storage_f32(&layer.attn_q, q_w, 16);

    float *k_w = malloc(16 * sizeof(float));
    memset(k_w, 0, 16 * sizeof(float));
    for (size_t i = 0; i < 4; i++) k_w[i * 4 + i] = 1.0f;
    oc_weight_storage_f32(&layer.attn_k, k_w, 16);

    float *v_w = malloc(16 * sizeof(float));
    memset(v_w, 0, 16 * sizeof(float));
    for (size_t i = 0; i < 4; i++) v_w[i * 4 + i] = 1.0f;
    oc_weight_storage_f32(&layer.attn_v, v_w, 16);

    float *ao_w = malloc(16 * sizeof(float));
    memset(ao_w, 0, 16 * sizeof(float));
    for (size_t i = 0; i < 4; i++) ao_w[i * 4 + i] = 1.0f;
    oc_weight_storage_f32(&layer.attn_output, ao_w, 16);

    layer.ffn_norm = malloc(4 * sizeof(float));
    for (size_t i = 0; i < 4; i++) layer.ffn_norm[i] = 1.0f;
    layer.n_ffn_norm = 4;

    float *fg_w = malloc(32 * sizeof(float));
    memset(fg_w, 0, 32 * sizeof(float));
    for (size_t i = 0; i < 4; i++) fg_w[i * 4 + i] = 1.0f;
    oc_weight_storage_f32(&layer.ffn_gate, fg_w, 32);

    float *fu_w = malloc(32 * sizeof(float));
    memset(fu_w, 0, 32 * sizeof(float));
    for (size_t i = 0; i < 4; i++) fu_w[i * 4 + i] = 1.0f;
    oc_weight_storage_f32(&layer.ffn_up, fu_w, 32);

    float *fd_w = malloc(32 * sizeof(float));
    memset(fd_w, 0, 32 * sizeof(float));
    for (size_t i = 0; i < 4; i++) fd_w[i * 8 + i] = 1.0f;
    oc_weight_storage_f32(&layer.ffn_down, fd_w, 32);

    *layer_out = layer;
}

/* Reuse the tiny model setup from test_inf_forward.c. */
static void setup_tiny_model(OcInferenceModel *m)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    cfg.hidden_size = 4;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.key_value_head_dim = 0;
    cfg.intermediate_size = 8;
    cfg.vocab_size = 16;
    cfg.context_size = 64;
    cfg.layer_count = 2;
    cfg.rms_norm_eps = 1e-5f;
    cfg.rope_theta = 10000.0f;
    cfg.embedding_scale = 1.0f;
    cfg.gelu_ffn = false;
    cfg.sandwich_norm = false;
    cfg.num_experts = 0;
    cfg.num_experts_per_tok = 0;

    oc_inf_model_init(m, &cfg);

    /* Token embeddings: token i -> [i, i, i, i]. */
    float *embed = malloc(64 * sizeof(float));
    for (size_t i = 0; i < 16; i++)
        for (size_t j = 0; j < 4; j++)
            embed[i * 4 + j] = (float)i;
    oc_weight_storage_f32(&m->tok_embeddings, embed, 64);

    /* Norm weight: all ones. */
    m->norm_weight = malloc(4 * sizeof(float));
    for (size_t i = 0; i < 4; i++) m->norm_weight[i] = 1.0f;

    /* Output weight: identity-ish. */
    float *out_w = malloc(64 * sizeof(float));
    memset(out_w, 0, 64 * sizeof(float));
    for (size_t i = 0; i < 16; i++)
        out_w[i * 4 + (i % 4)] = 1.0f;
    oc_weight_storage_f32(&m->output_weight, out_w, 64);

    /* Create 2 layers (same as test_inf_forward.c). */
    for (size_t li = 0; li < 2; li++) {
        OcLayerWeights layer;
        fill_tiny_layer(&layer);
        oc_inf_model_add_layer(m, &layer);
    }

    m->loaded = true;
}

static int s_callback_count = 0;
static int token_cb(uint32_t token, const char *piece, void *user)
{
    (void)token; (void)piece; (void)user;
    s_callback_count++;
    return 0;
}

/* Attach a usable MTP block to the tiny model: eh_proj sums the embedding
 * and hidden halves, followed by one tiny attention + FFN layer. */
static void attach_tiny_mtp(OcInferenceModel *m)
{
    OcMtpWeights *mtp = malloc(sizeof(*mtp));
    oc_mtp_weights_init(mtp);
    float *eh = calloc(32, sizeof(float));
    for (size_t i = 0; i < 4; i++) {
        eh[i * 8 + i] = 1.0f;
        eh[i * 8 + 4 + i] = 1.0f;
    }
    oc_weight_storage_f32(&mtp->eh_proj, eh, 32);
    mtp->enorm = malloc(4 * sizeof(float));
    mtp->hnorm = malloc(4 * sizeof(float));
    for (size_t i = 0; i < 4; i++) mtp->enorm[i] = mtp->hnorm[i] = 1.0f;
    fill_tiny_layer(&mtp->layer);
    oc_inf_model_set_mtp(m, mtp);
    cr_assert(oc_inf_model_has_mtp(m), "fixture must take the MTP path");
}

Test(gen_loop, basic_run)
{
    OcInferenceModel m;
    setup_tiny_model(&m);

    OcGenConfig cfg;
    oc_gen_config_init(&cfg);
    cfg.max_tokens = 5;
    cfg.temperature = 0.0f;  /* greedy */
    cfg.stop_on_eos = false;

    OcGenResult result;
    oc_gen_result_init(&result, 256);

    uint32_t prompt[] = {1, 2, 3};
    s_callback_count = 0;
    OcError e = oc_gen_run(&m, prompt, 3, &cfg, &result, token_cb, NULL);
    cr_assert_eq(e, OC_OK);
    cr_assert_eq(result.n_tokens, 5);
    cr_assert_eq(result.n_prompt_tokens, 3);
    cr_assert_eq(s_callback_count, 5);
    cr_assert_gt(result.tokens_per_sec, 0.0);

    oc_gen_result_free(&result);
    oc_inf_model_free(&m);
}

Test(gen_loop, stop_on_eos)
{
    OcInferenceModel m;
    setup_tiny_model(&m);

    /* Set token 0 as stop by using greedy with stop_on_eos. */
    OcGenConfig cfg;
    oc_gen_config_init(&cfg);
    cfg.max_tokens = 10;
    cfg.temperature = 0.0f;
    cfg.stop_on_eos = true;

    OcGenResult result;
    oc_gen_result_init(&result, 256);

    uint32_t prompt[] = {1, 2};
    OcError e = oc_gen_run(&m, prompt, 2, &cfg, &result, NULL, NULL);
    cr_assert_eq(e, OC_OK);
    /* Should stop when token 0 is generated (or at max_tokens). */
    cr_assert_leq(result.n_tokens, 10);
    cr_assert_geq(result.n_tokens, 1);

    oc_gen_result_free(&result);
    oc_inf_model_free(&m);
}

Test(gen_loop, no_prompt)
{
    OcInferenceModel m;
    setup_tiny_model(&m);

    OcGenConfig cfg;
    oc_gen_config_init(&cfg);
    cfg.max_tokens = 3;
    cfg.temperature = 0.0f;
    cfg.stop_on_eos = false;

    OcGenResult result;
    oc_gen_result_init(&result, 256);

    s_callback_count = 0;
    OcError e = oc_gen_run(&m, NULL, 0, &cfg, &result, token_cb, NULL);
    cr_assert_eq(e, OC_OK);
    cr_assert_eq(result.n_tokens, 3);
    cr_assert_eq(s_callback_count, 3);

    oc_gen_result_free(&result);
    oc_inf_model_free(&m);
}

Test(gen_loop, mtp_fallback)
{
    OcInferenceModel m;
    setup_tiny_model(&m);

    /* Model has no MTP -> should fall back to standard gen. */
    OcGenConfig cfg;
    oc_gen_config_init(&cfg);
    cfg.max_tokens = 4;
    cfg.temperature = 0.0f;
    cfg.stop_on_eos = false;

    OcGenResult result;
    oc_gen_result_init(&result, 256);

    uint32_t prompt[] = {5};
    OcError e = oc_gen_run_mtp(&m, prompt, 1, &cfg, 4, &result, NULL, NULL);
    cr_assert_eq(e, OC_OK);
    cr_assert_eq(result.n_tokens, 4);

    oc_gen_result_free(&result);
    oc_inf_model_free(&m);
}

/* A failed prefill must be returned before any token is sampled from the
 * missing logits. Removing the final norm makes the output head fail. */
Test(gen_loop, mtp_prefill_head_error_is_returned)
{
    OcInferenceModel m;
    setup_tiny_model(&m);
    attach_tiny_mtp(&m);
    free(m.norm_weight);
    m.norm_weight = NULL;

    OcGenConfig cfg;
    oc_gen_config_init(&cfg);
    cfg.max_tokens = 4;
    cfg.temperature = 0.0f;
    cfg.stop_on_eos = false;

    OcGenResult result;
    oc_gen_result_init(&result, 256);

    uint32_t prompt[] = {1, 2};
    s_callback_count = 0;
    OcError e = oc_gen_run_mtp(&m, prompt, 2, &cfg, 4, &result, token_cb, NULL);
    cr_assert_eq(e, OC_ERR_MODEL, "expected the head error, got %d", e);
    cr_assert_eq(result.n_tokens, 0);
    cr_assert_eq(s_callback_count, 0);

    oc_gen_result_free(&result);
    oc_inf_model_free(&m);
}

/* Same for the empty-prompt branch, whose forward pass fails when the
 * context has no room for position 0. */
Test(gen_loop, mtp_empty_prompt_forward_error_is_returned)
{
    OcInferenceModel m;
    setup_tiny_model(&m);
    attach_tiny_mtp(&m);
    m.config.context_size = 0;

    OcGenConfig cfg;
    oc_gen_config_init(&cfg);
    cfg.max_tokens = 4;
    cfg.temperature = 0.0f;
    cfg.stop_on_eos = false;

    OcGenResult result;
    oc_gen_result_init(&result, 256);

    s_callback_count = 0;
    OcError e = oc_gen_run_mtp(&m, NULL, 0, &cfg, 4, &result, token_cb, NULL);
    cr_assert_eq(e, OC_ERR_INVALID_ARG, "expected the forward error, got %d", e);
    cr_assert_eq(result.n_tokens, 0);
    cr_assert_eq(s_callback_count, 0);

    oc_gen_result_free(&result);
    oc_inf_model_free(&m);
}

/* Speculative decoding must be lossless: draft tokens decide only what is
 * accepted, so greedy MTP output equals target-only greedy output. */
Test(gen_loop, mtp_greedy_matches_target_only)
{
    OcGenConfig cfg;
    oc_gen_config_init(&cfg);
    cfg.max_tokens = 6;
    cfg.temperature = 0.0f;
    cfg.stop_on_eos = false;
    uint32_t prompt[] = {3, 7};

    OcInferenceModel target;
    setup_tiny_model(&target);
    OcGenResult expected;
    oc_gen_result_init(&expected, 256);
    cr_assert_eq(oc_gen_run(&target, prompt, 2, &cfg, &expected, NULL, NULL),
                 OC_OK);

    OcInferenceModel mtp;
    setup_tiny_model(&mtp);
    attach_tiny_mtp(&mtp);
    OcGenResult got;
    oc_gen_result_init(&got, 256);
    cr_assert_eq(oc_gen_run_mtp(&mtp, prompt, 2, &cfg, 3, &got, NULL, NULL),
                 OC_OK);

    cr_assert_eq(got.n_tokens, expected.n_tokens);
    for (size_t i = 0; i < expected.n_tokens; i++)
        cr_assert_eq(got.tokens[i], expected.tokens[i],
                     "token %zu: mtp %u, target %u", i, got.tokens[i],
                     expected.tokens[i]);

    oc_gen_result_free(&got);
    oc_gen_result_free(&expected);
    oc_inf_model_free(&mtp);
    oc_inf_model_free(&target);
}

/* All-zero logits make greedy pick token 0 (EOS) first. MTP generation must
 * stop there, as oc_gen_run does. */
Test(gen_loop, mtp_stops_on_eos_first_token)
{
    OcGenConfig cfg;
    oc_gen_config_init(&cfg);
    cfg.max_tokens = 6;
    cfg.temperature = 0.0f;
    cfg.stop_on_eos = true;
    uint32_t prompt[] = {3, 7};

    OcInferenceModel target;
    setup_tiny_model(&target);
    memset(target.output_weight.f32_data, 0, 64 * sizeof(float));
    OcGenResult expected;
    oc_gen_result_init(&expected, 256);
    cr_assert_eq(oc_gen_run(&target, prompt, 2, &cfg, &expected, NULL, NULL),
                 OC_OK);
    cr_assert(expected.stopped_on_eos);
    cr_assert_eq(expected.n_tokens, 1u);

    OcInferenceModel mtp;
    setup_tiny_model(&mtp);
    memset(mtp.output_weight.f32_data, 0, 64 * sizeof(float));
    attach_tiny_mtp(&mtp);
    OcGenResult got;
    oc_gen_result_init(&got, 256);
    s_callback_count = 0;
    cr_assert_eq(oc_gen_run_mtp(&mtp, prompt, 2, &cfg, 3, &got, token_cb, NULL),
                 OC_OK);
    cr_assert(got.stopped_on_eos);
    cr_assert_eq(got.n_tokens, 1u, "generated %zu tokens past EOS",
                 got.n_tokens - 1);
    cr_assert_eq(got.tokens[0], 0u);
    cr_assert_eq(s_callback_count, 1);

    oc_gen_result_free(&got);
    oc_gen_result_free(&expected);
    oc_inf_model_free(&mtp);
    oc_inf_model_free(&target);
}

Test(gen_loop, null_safety)
{
    OcGenConfig cfg;
    oc_gen_config_init(&cfg);
    OcGenResult result;
    oc_gen_result_init(&result, 256);

    cr_assert_neq(oc_gen_run(NULL, NULL, 0, &cfg, &result, NULL, NULL), OC_OK);
    cr_assert_neq(oc_gen_run(NULL, NULL, 0, NULL, &result, NULL, NULL), OC_OK);
    cr_assert_neq(oc_gen_run_mtp(NULL, NULL, 0, &cfg, 4, &result, NULL, NULL), OC_OK);

    oc_gen_result_free(&result);
}

Test(gen_loop, result_init_free)
{
    OcGenResult result;
    OcError e = oc_gen_result_init(&result, 128);
    cr_assert_eq(e, OC_OK);
    cr_assert_not_null(result.tokens);
    cr_assert_eq(result.n_tokens, 0);
    oc_gen_result_free(&result);
    cr_assert_null(result.tokens);
}

Test(gen_loop, config_init_defaults)
{
    OcGenConfig cfg;
    oc_gen_config_init(&cfg);
    cr_assert_eq(cfg.max_tokens, 256);
    cr_assert_float_eq(cfg.temperature, 0.8f, 0.001f);
    cr_assert_float_eq(cfg.top_p, 0.9f, 0.001f);
    cr_assert_eq(cfg.top_k, 40);
    cr_assert_float_eq(cfg.repeat_penalty, 1.1f, 0.001f);
    cr_assert(cfg.stream);
    cr_assert(cfg.stop_on_eos);
}

Test(gen_loop, stop_reason)
{
    OcGenResult result;
    memset(&result, 0, sizeof(result));
    cr_assert_str_eq(oc_gen_stop_reason(&result), "error");

    result.n_tokens = 5;
    result.stopped_on_eos = false;
    cr_assert_str_eq(oc_gen_stop_reason(&result), "length");

    result.stopped_on_eos = true;
    cr_assert_str_eq(oc_gen_stop_reason(&result), "stop");

    cr_assert_str_eq(oc_gen_stop_reason(NULL), "unknown");
}
