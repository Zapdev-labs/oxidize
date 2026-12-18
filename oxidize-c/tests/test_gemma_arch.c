/* test_gemma_arch.c — Gemma architecture forward pass tests. */
#include <criterion/criterion.h>
#include "oxidize/gemma_arch.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

Test(gemma, config_init_defaults)
{
    OcGemmaConfig cfg;
    cr_assert_eq(oc_gemma_config_init(&cfg), OC_OK);
    cr_assert_eq(cfg.n_layers, 18);
    cr_assert_eq(cfg.n_heads, 8);
    cr_assert_eq(cfg.n_kv_heads, 1);
    cr_assert_eq(cfg.head_dim, 256);
    cr_assert_eq(cfg.hidden_dim, 2048);
    cr_assert_eq(cfg.intermediate_dim, 16384);
    cr_assert_eq(cfg.vocab_size, 256000);
    /* embedding_scale must default to sqrt(hidden_dim). */
    cr_assert_float_eq(cfg.embedding_scale, sqrtf((float)cfg.hidden_dim),
                       0.001f);
    cr_assert_float_eq(cfg.rope_theta, 10000.0f, 0.001f);
}

Test(gemma, config_init_null)
{
    cr_assert_eq(oc_gemma_config_init(NULL), OC_ERR_INVALID_ARG);
}

Test(gemma, embedding_scale_is_sqrt_hidden)
{
    OcGemmaConfig cfg;
    oc_gemma_config_init(&cfg);
    /* Gemma's signature quirk: embeddings are scaled by sqrt(hidden_dim). */
    cr_assert_float_eq(cfg.embedding_scale, sqrtf(2048.0f), 0.001f);
    cr_assert(cfg.embedding_scale > 1.0f);
}

Test(gemma, model_init_default)
{
    OcGemmaModel model;
    cr_assert_eq(oc_gemma_model_init(&model, NULL), OC_OK);
    cr_assert(model.initialized);
    cr_assert_eq(model.config.n_layers, 18);
    cr_assert_eq(model.config.vocab_size, 256000);
    cr_assert_neq(model.layers, NULL);
    cr_assert_neq(model.tok_emb, NULL);
    cr_assert_neq(model.output_norm, NULL);
    cr_assert_neq(model.output, NULL);
    oc_gemma_free(&model);
}

Test(gemma, model_init_custom_config)
{
    OcGemmaConfig cfg;
    oc_gemma_config_init(&cfg);
    cfg.n_layers = 2;
    cfg.vocab_size = 100;
    cfg.hidden_dim = 16;
    cfg.embedding_scale = sqrtf(16.0f);
    OcGemmaModel model;
    cr_assert_eq(oc_gemma_model_init(&model, &cfg), OC_OK);
    cr_assert(model.initialized);
    cr_assert_eq(model.config.n_layers, 2);
    cr_assert_eq(model.config.vocab_size, 100);
    oc_gemma_free(&model);
}

Test(gemma, model_init_null)
{
    cr_assert_eq(oc_gemma_model_init(NULL, NULL), OC_ERR_INVALID_ARG);
}

Test(gemma, model_init_bad_config)
{
    OcGemmaConfig cfg;
    oc_gemma_config_init(&cfg);
    cfg.n_layers = 0;
    OcGemmaModel model;
    cr_assert_eq(oc_gemma_model_init(&model, &cfg), OC_ERR_INVALID_ARG);

    oc_gemma_config_init(&cfg);
    cfg.vocab_size = 0;
    cr_assert_eq(oc_gemma_model_init(&model, &cfg), OC_ERR_INVALID_ARG);

    oc_gemma_config_init(&cfg);
    cfg.hidden_dim = 0;
    cr_assert_eq(oc_gemma_model_init(&model, &cfg), OC_ERR_INVALID_ARG);
}

Test(gemma, model_init_defaults_embedding_scale)
{
    /* Caller passes a config with embedding_scale = 0; the model should
     * re-derive it as sqrt(hidden_dim). */
    OcGemmaConfig cfg;
    oc_gemma_config_init(&cfg);
    cfg.n_layers = 1;
    cfg.vocab_size = 4;
    cfg.hidden_dim = 25;
    cfg.embedding_scale = 0.0f;
    OcGemmaModel model;
    cr_assert_eq(oc_gemma_model_init(&model, &cfg), OC_OK);
    cr_assert_float_eq(model.config.embedding_scale, sqrtf(25.0f), 0.001f);
    oc_gemma_free(&model);
}

Test(gemma, forward_zeros_logits)
{
    OcGemmaConfig cfg;
    oc_gemma_config_init(&cfg);
    cfg.n_layers = 1;
    cfg.vocab_size = 32;
    cfg.hidden_dim = 8;
    OcGemmaModel model;
    cr_assert_eq(oc_gemma_model_init(&model, &cfg), OC_OK);
    float *logits = malloc(32 * sizeof(float));
    for (uint32_t i = 0; i < 32; i++) logits[i] = 1.0f;
    cr_assert_eq(oc_gemma_forward(&model, 7, logits), OC_OK);
    for (uint32_t i = 0; i < 32; i++)
        cr_assert_float_eq(logits[i], 0.0f, 0.0001f);
    free(logits);
    oc_gemma_free(&model);
}

Test(gemma, forward_null_args)
{
    cr_assert_neq(oc_gemma_forward(NULL, 0, NULL), OC_OK);
    OcGemmaModel model;
    oc_gemma_model_init(&model, NULL);
    cr_assert_neq(oc_gemma_forward(&model, 0, NULL), OC_OK);
    oc_gemma_free(&model);
}

Test(gemma, forward_uninitialized)
{
    OcGemmaModel model;
    memset(&model, 0, sizeof(model));
    float logits[8] = {0};
    cr_assert_neq(oc_gemma_forward(&model, 0, logits), OC_OK);
}

Test(gemma, free_null)
{
    oc_gemma_free(NULL);
}

Test(gemma, free_idempotent_safe)
{
    OcGemmaModel model;
    oc_gemma_model_init(&model, NULL);
    oc_gemma_free(&model);
    oc_gemma_free(&model);
}

Test(gemma, mqa_single_kv_head)
{
    OcGemmaConfig cfg;
    oc_gemma_config_init(&cfg);
    /* Gemma-2B uses multi-query attention: a single KV head. */
    cr_assert_eq(cfg.n_kv_heads, 1);
    cr_assert(cfg.n_kv_heads < cfg.n_heads);
}

/* ─── Decode KV cache ─────────────────────────────────────────────────── */

#define KV_HIDDEN 4
#define KV_HEADS 2
#define KV_KV_HEADS 1
#define KV_HD 2
#define KV_FF 4
#define KV_VOCAB 5

typedef struct {
    float attn_norm[KV_HIDDEN], ffn_norm[KV_HIDDEN];
    float wq[KV_HEADS * KV_HD * KV_HIDDEN];
    float wk[KV_KV_HEADS * KV_HD * KV_HIDDEN];
    float wv[KV_KV_HEADS * KV_HD * KV_HIDDEN];
    float wo[KV_HIDDEN * KV_HEADS * KV_HD];
    float w_gate[KV_FF * KV_HIDDEN], w_up[KV_FF * KV_HIDDEN];
    float w_down[KV_HIDDEN * KV_FF];
} GemmaKvLayer;

static void kv_fill(float *p, size_t n, uint32_t *seed, float offset)
{
    for (size_t i = 0; i < n; i++) {
        *seed = *seed * 1664525u + 1013904223u;
        p[i] = offset + (float)(*seed >> 8) / 16777216.0f - 0.5f;
    }
}

static void gemma_kv_layer_init(GemmaKvLayer *w)
{
    uint32_t seed = 11;
    kv_fill(w->attn_norm, KV_HIDDEN, &seed, 1.0f);
    kv_fill(w->ffn_norm, KV_HIDDEN, &seed, 1.0f);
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
static void gemma_kv_model_init(OcGemmaModel *m, uint32_t n_layers,
                                GemmaKvLayer *w)
{
    OcGemmaConfig cfg;
    oc_gemma_config_init(&cfg);
    cfg.n_layers = n_layers;
    cfg.n_heads = KV_HEADS;
    cfg.n_kv_heads = KV_KV_HEADS;
    cfg.head_dim = KV_HD;
    cfg.hidden_dim = KV_HIDDEN;
    cfg.intermediate_dim = KV_FF;
    cfg.vocab_size = KV_VOCAB;
    cfg.embedding_scale = 1.0f;
    cr_assert_eq(oc_gemma_model_init(m, &cfg), OC_OK);
    uint32_t seed = 3;
    kv_fill(m->tok_emb, KV_VOCAB * KV_HIDDEN, &seed, 0.0f);
    kv_fill(m->output, KV_VOCAB * KV_HIDDEN, &seed, 0.0f);
    for (size_t i = 0; i < KV_HIDDEN; i++) m->output_norm[i] = 1.0f;
    OcGemmaLayer *L = &m->layers[n_layers - 1];
    L->attention_norm = w->attn_norm;
    L->ffn_norm = w->ffn_norm;
    L->wq = w->wq;
    L->wk = w->wk;
    L->wv = w->wv;
    L->wo = w->wo;
    L->w_gate = w->w_gate;
    L->w_up = w->w_up;
    L->w_down = w->w_down;
}

Test(gemma, kv_cache_advances_once_per_token)
{
    GemmaKvLayer w;
    gemma_kv_layer_init(&w);
    OcGemmaModel one, two;
    gemma_kv_model_init(&one, 1, &w);
    gemma_kv_model_init(&two, 2, &w);
    const uint32_t toks[3] = { 1, 4, 2 };
    for (size_t t = 0; t < 3; t++) {
        float a[KV_VOCAB], b[KV_VOCAB];
        cr_assert_eq(oc_gemma_forward(&one, toks[t], a), OC_OK);
        cr_assert_eq(oc_gemma_forward(&two, toks[t], b), OC_OK);
        for (size_t i = 0; i < KV_VOCAB; i++)
            cr_assert_float_eq(b[i], a[i], 1e-5f,
                               "token %zu logit %zu: 2-layer %f vs 1-layer %f",
                               t, i, b[i], a[i]);
    }
    oc_gemma_free(&one);
    oc_gemma_free(&two);
}

Test(gemma, kv_cache_is_per_model)
{
    GemmaKvLayer w;
    gemma_kv_layer_init(&w);
    OcGemmaModel a, b;
    gemma_kv_model_init(&a, 1, &w);
    gemma_kv_model_init(&b, 1, &w);
    float la[2][KV_VOCAB], lb[KV_VOCAB];
    cr_assert_eq(oc_gemma_forward(&a, 1, la[0]), OC_OK);
    cr_assert_eq(oc_gemma_forward(&a, 4, la[1]), OC_OK);
    /* A fresh model starts at position 0 whatever another model decoded. */
    cr_assert_eq(oc_gemma_forward(&b, 1, lb), OC_OK);
    for (size_t i = 0; i < KV_VOCAB; i++)
        cr_assert_float_eq(lb[i], la[0][i], 1e-5f, "logit %zu", i);
    cr_assert_eq(oc_gemma_forward(&b, 4, lb), OC_OK);
    for (size_t i = 0; i < KV_VOCAB; i++)
        cr_assert_float_eq(lb[i], la[1][i], 1e-5f, "logit %zu", i);
    oc_gemma_free(&a);
    oc_gemma_free(&b);
}

/* Two sequences that differ only at position 258 give different logits at
 * position 261 only if that token was cached and attended to. */
Test(gemma, kv_cache_keeps_positions_past_256)
{
    GemmaKvLayer w;
    gemma_kv_layer_init(&w);
    OcGemmaModel a, b;
    gemma_kv_model_init(&a, 1, &w);
    gemma_kv_model_init(&b, 1, &w);
    float la[KV_VOCAB], lb[KV_VOCAB];
    for (uint32_t t = 0; t < 262; t++) {
        cr_assert_eq(oc_gemma_forward(&a, t % 3, la), OC_OK, "token %u", t);
        cr_assert_eq(oc_gemma_forward(&b, t == 258 ? 4 : t % 3, lb), OC_OK,
                     "token %u", t);
    }
    float diff = 0.0f;
    for (size_t i = 0; i < KV_VOCAB; i++) diff += fabsf(la[i] - lb[i]);
    cr_assert(diff > 0.0f, "position 258 did not reach position 261");
    oc_gemma_free(&a);
    oc_gemma_free(&b);
}

Test(gemma, forward_stops_at_context_length)
{
    GemmaKvLayer w;
    gemma_kv_layer_init(&w);
    OcGemmaModel m;
    gemma_kv_model_init(&m, 1, &w);
    m.config.max_position = 3;
    float logits[KV_VOCAB];
    for (uint32_t t = 0; t < 3; t++)
        cr_assert_eq(oc_gemma_forward(&m, 1, logits), OC_OK, "token %u", t);
    cr_assert_eq(oc_gemma_forward(&m, 1, logits), OC_ERR_INVALID_ARG);
    oc_gemma_free(&m);
}

/* The KV cache starts small and doubles as tokens are decoded; a grown
 * cache must give the same logits as one sized for the full context up
 * front, which only holds if every growth step keeps the decoded rows. */
Test(gemma, kv_cache_grows_and_preserves_rows)
{
    GemmaKvLayer w;
    gemma_kv_layer_init(&w);
    OcGemmaModel grown, full;
    gemma_kv_model_init(&grown, 2, &w);
    gemma_kv_model_init(&full, 2, &w);
    const size_t n_tok = 70;
    const size_t kv_len = KV_KV_HEADS * KV_HD;
    full.config.max_position = (uint32_t)n_tok;
    full.kv_cache_k = calloc(2 * n_tok * kv_len, sizeof(float));
    full.kv_cache_v = calloc(2 * n_tok * kv_len, sizeof(float));
    cr_assert(full.kv_cache_k && full.kv_cache_v);
    full.kv_cache_cap = n_tok;

    float a[KV_VOCAB], b[KV_VOCAB];
    cr_assert_eq(oc_gemma_forward(&grown, 1, a), OC_OK);
    cr_assert(grown.kv_cache_cap < grown.config.max_position,
              "first forward sized the cache to max_position (%zu)",
              grown.kv_cache_cap);
    cr_assert_eq(oc_gemma_forward(&full, 1, b), OC_OK);
    for (uint32_t t = 1; t < n_tok; t++) {
        uint32_t tok = (t * 7u) % KV_VOCAB;
        cr_assert_eq(oc_gemma_forward(&grown, tok, a), OC_OK, "token %u", t);
        cr_assert_eq(oc_gemma_forward(&full, tok, b), OC_OK, "token %u", t);
        for (size_t i = 0; i < KV_VOCAB; i++)
            cr_assert_float_eq(a[i], b[i], 1e-5f, "token %u logit %zu", t, i);
    }
    cr_assert_geq(grown.kv_cache_cap, n_tok);
    cr_assert_eq(full.kv_cache_cap, n_tok);
    oc_gemma_free(&grown);
    oc_gemma_free(&full);
}
