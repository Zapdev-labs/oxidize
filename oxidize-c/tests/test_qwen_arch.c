/* test_qwen_arch.c — Qwen architecture tests. */
#include <criterion/criterion.h>
#include "oxidize/qwen_arch.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

Test(qwen, config_init)
{
    OcQwenConfig cfg;
    cr_assert_eq(oc_qwen_config_init(&cfg), OC_OK);
    cr_assert_eq(cfg.n_layers, 28);
    cr_assert_eq(cfg.n_heads, 28);
    cr_assert_eq(cfg.n_kv_heads, 4);
    cr_assert_eq(cfg.head_dim, 128);
    cr_assert_eq(cfg.hidden_dim, 3584);
    cr_assert_eq(cfg.intermediate_dim, 18944);
    cr_assert_eq(cfg.vocab_size, 152064);
    cr_assert_float_eq(cfg.rope_theta, 1000000.0f, 0.1f);
    cr_assert(!cfg.use_qk_norm);
    cr_assert(!cfg.tie_word_embeddings);
}

Test(qwen, config_init_null)
{
    cr_assert_neq(oc_qwen_config_init(NULL), OC_OK);
}

Test(qwen, config_qwen3_06b)
{
    OcQwenConfig cfg;
    cr_assert_eq(oc_qwen_config_qwen3_06b(&cfg), OC_OK);
    cr_assert_eq(cfg.n_layers, 28);
    cr_assert_eq(cfg.n_heads, 16);
    cr_assert_eq(cfg.n_kv_heads, 8);
    cr_assert_eq(cfg.hidden_dim, 1024);
    cr_assert_eq(cfg.intermediate_dim, 3072);
    cr_assert_eq(cfg.vocab_size, 151936);
    cr_assert(cfg.use_qk_norm);
    cr_assert(cfg.tie_word_embeddings);
}

Test(qwen, config_qwen25_7b)
{
    OcQwenConfig cfg;
    cr_assert_eq(oc_qwen_config_qwen25_7b(&cfg), OC_OK);
    cr_assert_eq(cfg.n_layers, 28);
    cr_assert_eq(cfg.hidden_dim, 3584);
    cr_assert_eq(cfg.vocab_size, 152064);
}

Test(qwen, model_init)
{
    OcQwenModel model;
    OcQwenConfig cfg;
    oc_qwen_config_qwen3_06b(&cfg);
    cr_assert_eq(oc_qwen_model_init(&model, &cfg), OC_OK);
    cr_assert(model.initialized);
    cr_assert_not_null(model.layers);
    cr_assert_not_null(model.tok_emb);
    cr_assert_not_null(model.output_norm);
    cr_assert_null(model.output); /* tied embeddings */
    oc_qwen_free(&model);
}

Test(qwen, model_init_default)
{
    OcQwenModel model;
    cr_assert_eq(oc_qwen_model_init(&model, NULL), OC_OK);
    cr_assert(model.initialized);
    cr_assert_not_null(model.output); /* not tied */
    oc_qwen_free(&model);
}

Test(qwen, model_init_null)
{
    cr_assert_neq(oc_qwen_model_init(NULL, NULL), OC_OK);
}

Test(qwen, model_init_bad_config)
{
    OcQwenModel model;
    OcQwenConfig cfg = {0};
    cr_assert_neq(oc_qwen_model_init(&model, &cfg), OC_OK);
}

Test(qwen, model_init_bad_heads)
{
    OcQwenModel model;
    OcQwenConfig cfg;
    oc_qwen_config_init(&cfg);
    cfg.n_heads = 7;
    cfg.hidden_dim = 3583; /* not divisible by 7 */
    cr_assert_neq(oc_qwen_model_init(&model, &cfg), OC_OK);
}

Test(qwen, forward_zeros)
{
    OcQwenModel model;
    cr_assert_eq(oc_qwen_model_init(&model, NULL), OC_OK);
    float *logits = calloc(model.config.vocab_size, sizeof(float));
    /* Fill with garbage. */
    memset(logits, 0x42, model.config.vocab_size * sizeof(float));
    cr_assert_eq(oc_qwen_forward(&model, 0, logits), OC_OK);
    /* Check first few are zero. */
    for (int i = 0; i < 10; i++)
        cr_assert_float_eq(logits[i], 0.0f, 0.001f);
    free(logits);
    oc_qwen_free(&model);
}

Test(qwen, forward_uninit)
{
    OcQwenModel model = {0};
    float logits[10];
    cr_assert_neq(oc_qwen_forward(&model, 0, logits), OC_OK);
}

Test(qwen, forward_null)
{
    cr_assert_neq(oc_qwen_forward(NULL, 0, NULL), OC_OK);
}

Test(qwen, free_null)
{
    oc_qwen_free(NULL);
}

Test(qwen, free_reuse)
{
    OcQwenModel model;
    oc_qwen_model_init(&model, NULL);
    oc_qwen_free(&model);
    oc_qwen_free(&model); /* should not crash */
}

Test(qwen, gqa_ratio)
{
    OcQwenConfig cfg;
    oc_qwen_config_init(&cfg);
    /* Qwen2.5-7B: 28 heads, 4 KV heads = 7:1 GQA ratio. */
    cr_assert_eq(cfg.n_heads / cfg.n_kv_heads, 7);
}

Test(qwen, qwen3_gqa_ratio)
{
    OcQwenConfig cfg;
    oc_qwen_config_qwen3_06b(&cfg);
    /* Qwen3-0.6B: 16 heads, 8 KV heads = 2:1 GQA ratio. */
    cr_assert_eq(cfg.n_heads / cfg.n_kv_heads, 2);
}

Test(qwen, model_init_tied)
{
    OcQwenModel model;
    OcQwenConfig cfg;
    oc_qwen_config_qwen3_06b(&cfg);
    cr_assert_eq(oc_qwen_model_init(&model, &cfg), OC_OK);
    cr_assert(model.config.tie_word_embeddings);
    cr_assert_null(model.output);
    oc_qwen_free(&model);
}

Test(qwen, model_init_not_tied)
{
    OcQwenModel model;
    cr_assert_eq(oc_qwen_model_init(&model, NULL), OC_OK);
    cr_assert(!model.config.tie_word_embeddings);
    cr_assert_not_null(model.output);
    oc_qwen_free(&model);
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
    float attn_q[KV_HEADS * KV_HD * KV_HIDDEN];
    float attn_k[KV_KV_HEADS * KV_HD * KV_HIDDEN];
    float attn_v[KV_KV_HEADS * KV_HD * KV_HIDDEN];
    float attn_output[KV_HIDDEN * KV_HEADS * KV_HD];
    float ffn_gate[KV_FF * KV_HIDDEN], ffn_up[KV_FF * KV_HIDDEN];
    float ffn_down[KV_HIDDEN * KV_FF];
} QwenKvLayer;

static void kv_fill(float *p, size_t n, uint32_t *seed, float offset)
{
    for (size_t i = 0; i < n; i++) {
        *seed = *seed * 1664525u + 1013904223u;
        p[i] = offset + (float)(*seed >> 8) / 16777216.0f - 0.5f;
    }
}

static void qwen_kv_layer_init(QwenKvLayer *w)
{
    uint32_t seed = 11;
    kv_fill(w->attn_norm, KV_HIDDEN, &seed, 1.0f);
    kv_fill(w->ffn_norm, KV_HIDDEN, &seed, 1.0f);
    kv_fill(w->attn_q, sizeof(w->attn_q) / sizeof(float), &seed, 0.0f);
    kv_fill(w->attn_k, sizeof(w->attn_k) / sizeof(float), &seed, 0.0f);
    kv_fill(w->attn_v, sizeof(w->attn_v) / sizeof(float), &seed, 0.0f);
    kv_fill(w->attn_output, sizeof(w->attn_output) / sizeof(float), &seed, 0.0f);
    kv_fill(w->ffn_gate, sizeof(w->ffn_gate) / sizeof(float), &seed, 0.0f);
    kv_fill(w->ffn_up, sizeof(w->ffn_up) / sizeof(float), &seed, 0.0f);
    kv_fill(w->ffn_down, sizeof(w->ffn_down) / sizeof(float), &seed, 0.0f);
}

/* `n_layers` layers; only the last one carries weights. A layer with no
 * weights adds nothing to the residual stream, so every such model must
 * produce the same logits as the 1-layer one. */
static void qwen_kv_model_init(OcQwenModel *m, uint32_t n_layers,
                               QwenKvLayer *w)
{
    OcQwenConfig cfg;
    oc_qwen_config_init(&cfg);
    cfg.n_layers = n_layers;
    cfg.n_heads = KV_HEADS;
    cfg.n_kv_heads = KV_KV_HEADS;
    cfg.head_dim = KV_HD;
    cfg.hidden_dim = KV_HIDDEN;
    cfg.intermediate_dim = KV_FF;
    cfg.vocab_size = KV_VOCAB;
    cfg.rope_theta = 10000.0f;
    cr_assert_eq(oc_qwen_model_init(m, &cfg), OC_OK);
    uint32_t seed = 3;
    kv_fill(m->tok_emb, KV_VOCAB * KV_HIDDEN, &seed, 0.0f);
    kv_fill(m->output, KV_VOCAB * KV_HIDDEN, &seed, 0.0f);
    for (size_t i = 0; i < KV_HIDDEN; i++) m->output_norm[i] = 1.0f;
    OcQwenLayer *L = &m->layers[n_layers - 1];
    L->attn_norm = w->attn_norm;
    L->ffn_norm = w->ffn_norm;
    L->attn_q = w->attn_q;
    L->attn_k = w->attn_k;
    L->attn_v = w->attn_v;
    L->attn_output = w->attn_output;
    L->ffn_gate = w->ffn_gate;
    L->ffn_up = w->ffn_up;
    L->ffn_down = w->ffn_down;
}

Test(qwen, kv_cache_advances_once_per_token)
{
    QwenKvLayer w;
    qwen_kv_layer_init(&w);
    OcQwenModel one, two;
    qwen_kv_model_init(&one, 1, &w);
    qwen_kv_model_init(&two, 2, &w);
    const uint32_t toks[3] = { 1, 4, 2 };
    for (size_t t = 0; t < 3; t++) {
        float a[KV_VOCAB], b[KV_VOCAB];
        cr_assert_eq(oc_qwen_forward(&one, toks[t], a), OC_OK);
        cr_assert_eq(oc_qwen_forward(&two, toks[t], b), OC_OK);
        for (size_t i = 0; i < KV_VOCAB; i++)
            cr_assert_float_eq(b[i], a[i], 1e-5f,
                               "token %zu logit %zu: 2-layer %f vs 1-layer %f",
                               t, i, b[i], a[i]);
    }
    oc_qwen_free(&one);
    oc_qwen_free(&two);
}

Test(qwen, kv_cache_is_per_model)
{
    QwenKvLayer w;
    qwen_kv_layer_init(&w);
    OcQwenModel a, b;
    qwen_kv_model_init(&a, 1, &w);
    qwen_kv_model_init(&b, 1, &w);
    float la[2][KV_VOCAB], lb[KV_VOCAB];
    cr_assert_eq(oc_qwen_forward(&a, 1, la[0]), OC_OK);
    cr_assert_eq(oc_qwen_forward(&a, 4, la[1]), OC_OK);
    /* A fresh model starts at position 0 whatever another model decoded. */
    cr_assert_eq(oc_qwen_forward(&b, 1, lb), OC_OK);
    for (size_t i = 0; i < KV_VOCAB; i++)
        cr_assert_float_eq(lb[i], la[0][i], 1e-5f, "logit %zu", i);
    cr_assert_eq(oc_qwen_forward(&b, 4, lb), OC_OK);
    for (size_t i = 0; i < KV_VOCAB; i++)
        cr_assert_float_eq(lb[i], la[1][i], 1e-5f, "logit %zu", i);
    oc_qwen_free(&a);
    oc_qwen_free(&b);
}

/* Two sequences that differ only at position 258 give different logits at
 * position 261 only if that token was cached and attended to. */
Test(qwen, kv_cache_keeps_positions_past_256)
{
    QwenKvLayer w;
    qwen_kv_layer_init(&w);
    OcQwenModel a, b;
    qwen_kv_model_init(&a, 1, &w);
    qwen_kv_model_init(&b, 1, &w);
    float la[KV_VOCAB], lb[KV_VOCAB];
    for (uint32_t t = 0; t < 262; t++) {
        cr_assert_eq(oc_qwen_forward(&a, t % 3, la), OC_OK, "token %u", t);
        cr_assert_eq(oc_qwen_forward(&b, t == 258 ? 4 : t % 3, lb), OC_OK,
                     "token %u", t);
    }
    float diff = 0.0f;
    for (size_t i = 0; i < KV_VOCAB; i++) diff += fabsf(la[i] - lb[i]);
    cr_assert(diff > 0.0f, "position 258 did not reach position 261");
    oc_qwen_free(&a);
    oc_qwen_free(&b);
}

Test(qwen, forward_stops_at_context_length)
{
    QwenKvLayer w;
    qwen_kv_layer_init(&w);
    OcQwenModel m;
    qwen_kv_model_init(&m, 1, &w);
    m.config.max_position = 3;
    float logits[KV_VOCAB];
    for (uint32_t t = 0; t < 3; t++)
        cr_assert_eq(oc_qwen_forward(&m, 1, logits), OC_OK, "token %u", t);
    cr_assert_eq(oc_qwen_forward(&m, 1, logits), OC_ERR_INVALID_ARG);
    oc_qwen_free(&m);
}

/* The KV cache starts small and doubles as tokens are decoded; a grown
 * cache must give the same logits as one sized for the full context up
 * front, which only holds if every growth step keeps the decoded rows. */
Test(qwen, kv_cache_grows_and_preserves_rows)
{
    QwenKvLayer w;
    qwen_kv_layer_init(&w);
    OcQwenModel grown, full;
    qwen_kv_model_init(&grown, 2, &w);
    qwen_kv_model_init(&full, 2, &w);
    const size_t n_tok = 70;
    const size_t kv_len = KV_KV_HEADS * KV_HD;
    full.config.max_position = (uint32_t)n_tok;
    full.kv_cache_k = calloc(2 * n_tok * kv_len, sizeof(float));
    full.kv_cache_v = calloc(2 * n_tok * kv_len, sizeof(float));
    cr_assert(full.kv_cache_k && full.kv_cache_v);
    full.kv_cache_cap = n_tok;

    float a[KV_VOCAB], b[KV_VOCAB];
    cr_assert_eq(oc_qwen_forward(&grown, 1, a), OC_OK);
    cr_assert(grown.kv_cache_cap < grown.config.max_position,
              "first forward sized the cache to max_position (%zu)",
              grown.kv_cache_cap);
    cr_assert_eq(oc_qwen_forward(&full, 1, b), OC_OK);
    for (uint32_t t = 1; t < n_tok; t++) {
        uint32_t tok = (t * 7u) % KV_VOCAB;
        cr_assert_eq(oc_qwen_forward(&grown, tok, a), OC_OK, "token %u", t);
        cr_assert_eq(oc_qwen_forward(&full, tok, b), OC_OK, "token %u", t);
        for (size_t i = 0; i < KV_VOCAB; i++)
            cr_assert_float_eq(a[i], b[i], 1e-5f, "token %u logit %zu", t, i);
    }
    cr_assert_geq(grown.kv_cache_cap, n_tok);
    cr_assert_eq(full.kv_cache_cap, n_tok);
    oc_qwen_free(&grown);
    oc_qwen_free(&full);
}
