/* test_phi_arch.c — Phi-2/3 architecture forward pass tests. */
#include <criterion/criterion.h>
#include "oxidize/phi_arch.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

Test(phi, config_init_defaults)
{
    OcPhiConfig cfg;
    cr_assert_eq(oc_phi_config_init(&cfg), OC_OK);
    cr_assert_eq(cfg.n_layers, 24);
    cr_assert_eq(cfg.n_heads, 32);
    cr_assert_eq(cfg.head_dim, 80);
    cr_assert_eq(cfg.hidden_dim, 2560);
    cr_assert_eq(cfg.intermediate_dim, 10240);
    cr_assert_eq(cfg.vocab_size, 51200);
    cr_assert_float_eq(cfg.rope_theta, 10000.0f, 0.001f);
}

Test(phi, config_init_null)
{
    cr_assert_eq(oc_phi_config_init(NULL), OC_ERR_INVALID_ARG);
}

Test(phi, model_init_default)
{
    OcPhiModel model;
    cr_assert_eq(oc_phi_model_init(&model, NULL), OC_OK);
    cr_assert(model.initialized);
    cr_assert_eq(model.config.n_layers, 24);
    cr_assert_eq(model.config.vocab_size, 51200);
    cr_assert_neq(model.layers, NULL);
    cr_assert_neq(model.tok_emb, NULL);
    cr_assert_neq(model.output_norm, NULL);
    cr_assert_neq(model.output, NULL);
    oc_phi_free(&model);
}

Test(phi, model_init_custom_config)
{
    OcPhiConfig cfg;
    oc_phi_config_init(&cfg);
    cfg.n_layers = 2;
    cfg.vocab_size = 100;
    cfg.hidden_dim = 16;
    OcPhiModel model;
    cr_assert_eq(oc_phi_model_init(&model, &cfg), OC_OK);
    cr_assert(model.initialized);
    cr_assert_eq(model.config.n_layers, 2);
    cr_assert_eq(model.config.vocab_size, 100);
    oc_phi_free(&model);
}

Test(phi, model_init_null)
{
    cr_assert_eq(oc_phi_model_init(NULL, NULL), OC_ERR_INVALID_ARG);
}

Test(phi, model_init_bad_config)
{
    OcPhiConfig cfg;
    oc_phi_config_init(&cfg);
    cfg.n_layers = 0;
    OcPhiModel model;
    cr_assert_eq(oc_phi_model_init(&model, &cfg), OC_ERR_INVALID_ARG);

    oc_phi_config_init(&cfg);
    cfg.vocab_size = 0;
    cr_assert_eq(oc_phi_model_init(&model, &cfg), OC_ERR_INVALID_ARG);

    oc_phi_config_init(&cfg);
    cfg.hidden_dim = 0;
    cr_assert_eq(oc_phi_model_init(&model, &cfg), OC_ERR_INVALID_ARG);
}

Test(phi, forward_zeros_logits)
{
    OcPhiConfig cfg;
    oc_phi_config_init(&cfg);
    cfg.n_layers = 1;
    cfg.vocab_size = 32;
    cfg.hidden_dim = 8;
    OcPhiModel model;
    cr_assert_eq(oc_phi_model_init(&model, &cfg), OC_OK);
    float *logits = malloc(32 * sizeof(float));
    for (uint32_t i = 0; i < 32; i++) logits[i] = 1.0f;
    cr_assert_eq(oc_phi_forward(&model, 7, logits), OC_OK);
    for (uint32_t i = 0; i < 32; i++)
        cr_assert_float_eq(logits[i], 0.0f, 0.0001f);
    free(logits);
    oc_phi_free(&model);
}

Test(phi, forward_null_args)
{
    cr_assert_neq(oc_phi_forward(NULL, 0, NULL), OC_OK);
    OcPhiModel model;
    oc_phi_model_init(&model, NULL);
    cr_assert_neq(oc_phi_forward(&model, 0, NULL), OC_OK);
    oc_phi_free(&model);
}

Test(phi, forward_uninitialized)
{
    OcPhiModel model;
    memset(&model, 0, sizeof(model));
    float logits[8] = {0};
    cr_assert_neq(oc_phi_forward(&model, 0, logits), OC_OK);
}

Test(phi, free_null)
{
    oc_phi_free(NULL);
}

Test(phi, free_idempotent_safe)
{
    OcPhiModel model;
    oc_phi_model_init(&model, NULL);
    oc_phi_free(&model);
    oc_phi_free(&model);
}

Test(phi, dense_attention_no_gqa)
{
    OcPhiConfig cfg;
    oc_phi_config_init(&cfg);
    /* Phi-2 uses dense multi-head attention. There is no separate
     * n_kv_heads knob in the Phi config (unlike Mistral/Gemma). */
    cr_assert_eq(cfg.n_heads, 32);
    cr_assert(cfg.head_dim * cfg.n_heads == cfg.hidden_dim);
}

Test(phi, forward_custom_vocab)
{
    OcPhiConfig cfg;
    oc_phi_config_init(&cfg);
    cfg.n_layers = 1;
    cfg.vocab_size = 4;
    cfg.hidden_dim = 8;
    OcPhiModel model;
    cr_assert_eq(oc_phi_model_init(&model, &cfg), OC_OK);
    float logits[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
    cr_assert_eq(oc_phi_forward(&model, 42, logits), OC_OK);
    for (uint32_t i = 0; i < 4; i++)
        cr_assert_float_eq(logits[i], 0.0f, 0.0001f);
    oc_phi_free(&model);
}

Test(phi, model_init_zeroed_layers)
{
    OcPhiModel model;
    cr_assert_eq(oc_phi_model_init(&model, NULL), OC_OK);
    /* After init the per-layer pointers should be NULL until weights
     * are attached. */
    for (uint32_t i = 0; i < model.config.n_layers; i++) {
        cr_assert_eq(model.layers[i].input_norm, NULL);
        cr_assert_eq(model.layers[i].post_attn_norm, NULL);
        cr_assert_eq(model.layers[i].wq, NULL);
        cr_assert_eq(model.layers[i].wk, NULL);
        cr_assert_eq(model.layers[i].wv, NULL);
        cr_assert_eq(model.layers[i].wo, NULL);
        cr_assert_eq(model.layers[i].w_gate, NULL);
        cr_assert_eq(model.layers[i].w_up, NULL);
        cr_assert_eq(model.layers[i].w_down, NULL);
    }
    oc_phi_free(&model);
}

/* ─── Decode KV cache ─────────────────────────────────────────────────── */

#define KV_HIDDEN 4
#define KV_HEADS 2
#define KV_HD 2
#define KV_FF 4
#define KV_VOCAB 5

typedef struct {
    float input_norm[KV_HIDDEN], post_attn_norm[KV_HIDDEN];
    float wq[KV_HEADS * KV_HD * KV_HIDDEN];
    float wk[KV_HEADS * KV_HD * KV_HIDDEN];
    float wv[KV_HEADS * KV_HD * KV_HIDDEN];
    float wo[KV_HIDDEN * KV_HEADS * KV_HD];
    float w_gate[KV_FF * KV_HIDDEN], w_up[KV_FF * KV_HIDDEN];
    float w_down[KV_HIDDEN * KV_FF];
} PhiKvLayer;

static void kv_fill(float *p, size_t n, uint32_t *seed, float offset)
{
    for (size_t i = 0; i < n; i++) {
        *seed = *seed * 1664525u + 1013904223u;
        p[i] = offset + (float)(*seed >> 8) / 16777216.0f - 0.5f;
    }
}

static void phi_kv_layer_init(PhiKvLayer *w)
{
    uint32_t seed = 11;
    kv_fill(w->input_norm, KV_HIDDEN, &seed, 1.0f);
    kv_fill(w->post_attn_norm, KV_HIDDEN, &seed, 1.0f);
    kv_fill(w->wq, sizeof(w->wq) / sizeof(float), &seed, 0.0f);
    kv_fill(w->wk, sizeof(w->wk) / sizeof(float), &seed, 0.0f);
    kv_fill(w->wv, sizeof(w->wv) / sizeof(float), &seed, 0.0f);
    kv_fill(w->wo, sizeof(w->wo) / sizeof(float), &seed, 0.0f);
    kv_fill(w->w_gate, sizeof(w->w_gate) / sizeof(float), &seed, 0.0f);
    kv_fill(w->w_up, sizeof(w->w_up) / sizeof(float), &seed, 0.0f);
    kv_fill(w->w_down, sizeof(w->w_down) / sizeof(float), &seed, 0.0f);
}

/* `n_layers` layers; only the last one carries weights. A layer with no
 * weights adds nothing to the residual stream, so every such model must
 * produce the same logits as the 1-layer one. */
static void phi_kv_model_init(OcPhiModel *m, uint32_t n_layers, PhiKvLayer *w)
{
    OcPhiConfig cfg;
    oc_phi_config_init(&cfg);
    cfg.n_layers = n_layers;
    cfg.n_heads = KV_HEADS;
    cfg.head_dim = KV_HD;
    cfg.hidden_dim = KV_HIDDEN;
    cfg.intermediate_dim = KV_FF;
    cfg.vocab_size = KV_VOCAB;
    cr_assert_eq(oc_phi_model_init(m, &cfg), OC_OK);
    uint32_t seed = 3;
    kv_fill(m->tok_emb, KV_VOCAB * KV_HIDDEN, &seed, 0.0f);
    kv_fill(m->output, KV_VOCAB * KV_HIDDEN, &seed, 0.0f);
    for (size_t i = 0; i < KV_HIDDEN; i++) m->output_norm[i] = 1.0f;
    OcPhiLayer *L = &m->layers[n_layers - 1];
    L->input_norm = w->input_norm;
    L->post_attn_norm = w->post_attn_norm;
    L->wq = w->wq;
    L->wk = w->wk;
    L->wv = w->wv;
    L->wo = w->wo;
    L->w_gate = w->w_gate;
    L->w_up = w->w_up;
    L->w_down = w->w_down;
}

Test(phi, kv_cache_advances_once_per_token)
{
    PhiKvLayer w;
    phi_kv_layer_init(&w);
    OcPhiModel one, two;
    phi_kv_model_init(&one, 1, &w);
    phi_kv_model_init(&two, 2, &w);
    const uint32_t toks[3] = { 1, 4, 2 };
    for (size_t t = 0; t < 3; t++) {
        float a[KV_VOCAB], b[KV_VOCAB];
        cr_assert_eq(oc_phi_forward(&one, toks[t], a), OC_OK);
        cr_assert_eq(oc_phi_forward(&two, toks[t], b), OC_OK);
        for (size_t i = 0; i < KV_VOCAB; i++)
            cr_assert_float_eq(b[i], a[i], 1e-5f,
                               "token %zu logit %zu: 2-layer %f vs 1-layer %f",
                               t, i, b[i], a[i]);
    }
    oc_phi_free(&one);
    oc_phi_free(&two);
}

Test(phi, kv_cache_is_per_model)
{
    PhiKvLayer w;
    phi_kv_layer_init(&w);
    OcPhiModel a, b;
    phi_kv_model_init(&a, 1, &w);
    phi_kv_model_init(&b, 1, &w);
    float la[2][KV_VOCAB], lb[KV_VOCAB];
    cr_assert_eq(oc_phi_forward(&a, 1, la[0]), OC_OK);
    cr_assert_eq(oc_phi_forward(&a, 4, la[1]), OC_OK);
    /* A fresh model starts at position 0 whatever another model decoded. */
    cr_assert_eq(oc_phi_forward(&b, 1, lb), OC_OK);
    for (size_t i = 0; i < KV_VOCAB; i++)
        cr_assert_float_eq(lb[i], la[0][i], 1e-5f, "logit %zu", i);
    cr_assert_eq(oc_phi_forward(&b, 4, lb), OC_OK);
    for (size_t i = 0; i < KV_VOCAB; i++)
        cr_assert_float_eq(lb[i], la[1][i], 1e-5f, "logit %zu", i);
    oc_phi_free(&a);
    oc_phi_free(&b);
}

/* Two sequences that differ only at position 258 give different logits at
 * position 261 only if that token was cached and attended to. */
Test(phi, kv_cache_keeps_positions_past_256)
{
    PhiKvLayer w;
    phi_kv_layer_init(&w);
    OcPhiModel a, b;
    phi_kv_model_init(&a, 1, &w);
    phi_kv_model_init(&b, 1, &w);
    float la[KV_VOCAB], lb[KV_VOCAB];
    for (uint32_t t = 0; t < 262; t++) {
        cr_assert_eq(oc_phi_forward(&a, t % 3, la), OC_OK, "token %u", t);
        cr_assert_eq(oc_phi_forward(&b, t == 258 ? 4 : t % 3, lb), OC_OK,
                     "token %u", t);
    }
    float diff = 0.0f;
    for (size_t i = 0; i < KV_VOCAB; i++) diff += fabsf(la[i] - lb[i]);
    cr_assert(diff > 0.0f, "position 258 did not reach position 261");
    oc_phi_free(&a);
    oc_phi_free(&b);
}

Test(phi, forward_stops_at_context_length)
{
    PhiKvLayer w;
    phi_kv_layer_init(&w);
    OcPhiModel m;
    phi_kv_model_init(&m, 1, &w);
    m.config.max_position = 3;
    float logits[KV_VOCAB];
    for (uint32_t t = 0; t < 3; t++)
        cr_assert_eq(oc_phi_forward(&m, 1, logits), OC_OK, "token %u", t);
    cr_assert_eq(oc_phi_forward(&m, 1, logits), OC_ERR_INVALID_ARG);
    oc_phi_free(&m);
}
