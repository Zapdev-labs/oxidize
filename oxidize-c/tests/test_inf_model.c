/* test_inf_model.c — Inference model struct tests. */
#include <criterion/criterion.h>
#include "oxidize/inf_model.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

Test(infm, init)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    OcInferenceModel m;
    cr_assert_eq(oc_inf_model_init(&m, &cfg), OC_OK);
    cr_assert_not_null(m.layers);
    cr_assert_eq(m.n_layers, 0);
    cr_assert_not_null(m.kv_layer_map);
    cr_assert_not_null(m.last_output_hidden);
    cr_assert_not_null(m.workspace.x);
    cr_assert_null(m.mtp);
    cr_assert(!m.loaded);
    oc_inf_model_free(&m);
}

Test(infm, init_null)
{
    cr_assert_neq(oc_inf_model_init(NULL, NULL), OC_OK);
}

Test(infm, init_bad_config)
{
    OcInferenceModel m;
    OcInferenceConfig cfg = {0};
    /* hidden_size=0 -> workspace_for_config will fail */
    cr_assert_neq(oc_inf_model_init(&m, &cfg), OC_OK);
}

Test(infm, add_layer)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    OcInferenceModel m;
    oc_inf_model_init(&m, &cfg);

    OcLayerWeights lw;
    oc_layer_weights_init(&lw);
    cr_assert_eq(oc_inf_model_add_layer(&m, &lw), OC_OK);
    cr_assert_eq(m.n_layers, 1);
    oc_inf_model_free(&m);
}

Test(infm, add_layer_grows)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    cfg.layer_count = 2;
    OcInferenceModel m;
    oc_inf_model_init(&m, &cfg);

    /* Add more layers than initial cap. */
    for (int i = 0; i < 5; i++) {
        OcLayerWeights lw;
        oc_layer_weights_init(&lw);
        cr_assert_eq(oc_inf_model_add_layer(&m, &lw), OC_OK);
    }
    cr_assert_eq(m.n_layers, 5);
    oc_inf_model_free(&m);
}

Test(infm, add_layer_null)
{
    cr_assert_neq(oc_inf_model_add_layer(NULL, NULL), OC_OK);
}

Test(infm, set_mtp)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    OcInferenceModel m;
    oc_inf_model_init(&m, &cfg);

    OcMtpWeights *mtp = malloc(sizeof(OcMtpWeights));
    oc_mtp_weights_init(mtp);
    cr_assert_eq(oc_inf_model_set_mtp(&m, mtp), OC_OK);
    cr_assert_not_null(m.mtp);
    oc_inf_model_free(&m);
}

Test(infm, set_mtp_replaces)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    OcInferenceModel m;
    oc_inf_model_init(&m, &cfg);

    OcMtpWeights *mtp1 = malloc(sizeof(OcMtpWeights));
    oc_mtp_weights_init(mtp1);
    oc_inf_model_set_mtp(&m, mtp1);

    OcMtpWeights *mtp2 = malloc(sizeof(OcMtpWeights));
    oc_mtp_weights_init(mtp2);
    oc_inf_model_set_mtp(&m, mtp2);
    cr_assert_eq(m.mtp, mtp2);
    oc_inf_model_free(&m);
}

Test(infm, config)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    cfg.hidden_size = 2048;
    OcInferenceModel m;
    oc_inf_model_init(&m, &cfg);
    const OcInferenceConfig *c = oc_inf_model_config(&m);
    cr_assert_eq(c->hidden_size, 2048);
    oc_inf_model_free(&m);
}

Test(infm, config_null)
{
    cr_assert_null(oc_inf_model_config(NULL));
}

Test(infm, kv_layer_count)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    cfg.layer_count = 16;
    OcInferenceModel m;
    oc_inf_model_init(&m, &cfg);
    cr_assert_eq(oc_inf_model_kv_layer_count(&m), 16);
    oc_inf_model_free(&m);
}

Test(infm, kv_row_len)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    /* num_key_value_heads=32, head_dim=128 -> kv_row_len=32*128=4096 */
    OcInferenceModel m;
    oc_inf_model_init(&m, &cfg);
    size_t rlen = oc_inf_model_kv_row_len(&m);
    cr_assert_gt(rlen, 0);
    oc_inf_model_free(&m);
}

Test(infm, is_loaded)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    OcInferenceModel m;
    oc_inf_model_init(&m, &cfg);
    cr_assert(!oc_inf_model_is_loaded(&m));
    m.loaded = true;
    cr_assert(oc_inf_model_is_loaded(&m));
    oc_inf_model_free(&m);
}

Test(infm, free_null)
{
    oc_inf_model_free(NULL);
}

Test(infm, batched_decode_default)
{
    /* Should be false by default (no env var set). */
    cr_assert(!oc_inf_model_batched_decode_enabled());
}

Test(infm, kv_layer_map_default)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    cfg.layer_count = 8;
    OcInferenceModel m;
    oc_inf_model_init(&m, &cfg);
    /* Default: all layers are attention layers (identity map). */
    for (size_t i = 0; i < 8; i++)
        cr_assert_eq(m.kv_layer_map[i], (int32_t)i);
    oc_inf_model_free(&m);
}

Test(infm, workspace_allocated)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    OcInferenceModel m;
    oc_inf_model_init(&m, &cfg);
    cr_assert_not_null(m.workspace.x);
    cr_assert_not_null(m.workspace.logits);
    cr_assert_not_null(m.workspace.hidden_a);
    cr_assert_eq(m.workspace.hidden_size, 4096);
    cr_assert_eq(m.workspace.vocab_size, 32000);
    oc_inf_model_free(&m);
}

Test(infm, last_output_hidden)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    OcInferenceModel m;
    oc_inf_model_init(&m, &cfg);
    cr_assert_not_null(m.last_output_hidden);
    cr_assert_eq(m.last_output_hidden_len, cfg.hidden_size);
    /* Should be zero-initialized. */
    cr_assert_float_eq(m.last_output_hidden[0], 0.0f, 0.001f);
    oc_inf_model_free(&m);
}

/* ─── Synthetic GQA model checked against a naive reference ─────────────
 *
 * Four query heads share two KV heads, so every cached position holds both
 * KV heads side by side. The reference keeps K/V as [pos][kv_head][dim] and
 * runs attention with an explicit softmax, in double precision.
 * intermediate_size < hidden_size, so a hidden-sized vector written into
 * intermediate scratch overflows it. */

#define G_H      16u
#define G_NH     4u
#define G_KVH    2u
#define G_HD     (G_H / G_NH)
#define G_KV     (G_KVH * G_HD)
#define G_FF     8u
#define G_VOCAB  8u
#define G_CTX    8u
#define G_LAYERS 2u
#define G_EPS    1e-5f
#define G_THETA  10000.0f

static const uint32_t g_tokens[] = {3, 1, 4, 1, 5};
#define G_NTOK (sizeof(g_tokens) / sizeof(g_tokens[0]))

typedef struct {
    float attn_norm[G_H];
    float wq[G_NH * G_HD * G_H];
    float wk[G_KV * G_H];
    float wv[G_KV * G_H];
    float wo[G_H * G_NH * G_HD];
    float ffn_norm[G_H];
    float wg[G_FF * G_H];
    float wu[G_FF * G_H];
    float wd[G_H * G_FF];
} GqaLayer;

typedef struct {
    float    emb[G_VOCAB * G_H];
    GqaLayer layers[G_LAYERS];
    GqaLayer mtp;
    float    eh_proj[G_H * 2 * G_H];
    float    enorm[G_H];
    float    hnorm[G_H];
    float    out_norm[G_H];
    float    wout[G_VOCAB * G_H];
    bool     gelu;
} GqaWeights;

typedef struct {
    float k[G_CTX][G_KVH][G_HD];
    float v[G_CTX][G_KVH][G_HD];
} RefKv;

static void fill_uniform(float *p, size_t n, uint32_t *state, float lo, float hi)
{
    for (size_t i = 0; i < n; i++) {
        *state = *state * 1664525u + 1013904223u;
        p[i] = lo + (hi - lo) * (float)(*state >> 8) / 16777216.0f;
    }
}

#define FILL(arr, s, lo, hi) \
    fill_uniform((arr), sizeof(arr) / sizeof(float), (s), (lo), (hi))

static void gqa_layer_fill(GqaLayer *L, uint32_t *s)
{
    FILL(L->attn_norm, s, 0.5f, 1.5f);
    FILL(L->wq, s, -0.5f, 0.5f);
    FILL(L->wk, s, -0.5f, 0.5f);
    FILL(L->wv, s, -0.5f, 0.5f);
    FILL(L->wo, s, -0.5f, 0.5f);
    FILL(L->ffn_norm, s, 0.5f, 1.5f);
    FILL(L->wg, s, -0.5f, 0.5f);
    FILL(L->wu, s, -0.5f, 0.5f);
    FILL(L->wd, s, -0.3f, 0.3f);
}

static void gqa_weights_fill(GqaWeights *w, bool gelu)
{
    uint32_t s = 0x2545F491u;
    FILL(w->emb, &s, -1.0f, 1.0f);
    for (size_t l = 0; l < G_LAYERS; l++) gqa_layer_fill(&w->layers[l], &s);
    gqa_layer_fill(&w->mtp, &s);
    FILL(w->eh_proj, &s, -0.3f, 0.3f);
    FILL(w->enorm, &s, 0.5f, 1.5f);
    FILL(w->hnorm, &s, 0.5f, 1.5f);
    FILL(w->out_norm, &s, 0.5f, 1.5f);
    FILL(w->wout, &s, -0.5f, 0.5f);
    w->gelu = gelu;
}

static float *dup_f32(const float *src, size_t n)
{
    float *p = malloc(n * sizeof(float));
    cr_assert_not_null(p);
    memcpy(p, src, n * sizeof(float));
    return p;
}

#define DUP(arr) dup_f32((arr), sizeof(arr) / sizeof(float))
#define BIND(ws, arr) \
    oc_weight_storage_f32((ws), DUP(arr), sizeof(arr) / sizeof(float))

static void gqa_layer_bind(OcLayerWeights *lw, const GqaLayer *L)
{
    oc_layer_weights_init(lw);
    lw->attn_norm = DUP(L->attn_norm);
    lw->n_attn_norm = G_H;
    BIND(&lw->attn_q, L->wq);
    BIND(&lw->attn_k, L->wk);
    BIND(&lw->attn_v, L->wv);
    BIND(&lw->attn_output, L->wo);
    lw->ffn_norm = DUP(L->ffn_norm);
    lw->n_ffn_norm = G_H;
    BIND(&lw->ffn_gate, L->wg);
    BIND(&lw->ffn_up, L->wu);
    BIND(&lw->ffn_down, L->wd);
}

static void gqa_model_init(OcInferenceModel *m, const GqaWeights *w)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    cfg.hidden_size = G_H;
    cfg.num_attention_heads = G_NH;
    cfg.num_key_value_heads = G_KVH;
    cfg.intermediate_size = G_FF;
    cfg.vocab_size = G_VOCAB;
    cfg.context_size = G_CTX;
    cfg.layer_count = G_LAYERS;
    cfg.rms_norm_eps = G_EPS;
    cfg.rope_theta = G_THETA;
    cfg.gelu_ffn = w->gelu;
    cr_assert_eq(oc_inf_model_init(m, &cfg), OC_OK);

    BIND(&m->tok_embeddings, w->emb);
    m->norm_weight = DUP(w->out_norm);
    BIND(&m->output_weight, w->wout);
    for (size_t l = 0; l < G_LAYERS; l++) {
        OcLayerWeights lw;
        gqa_layer_bind(&lw, &w->layers[l]);
        cr_assert_eq(oc_inf_model_add_layer(m, &lw), OC_OK);
    }
    m->loaded = true;
}

static void ref_rms(const float *x, const float *w, float *out, size_t n)
{
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    double inv = 1.0 / sqrt(ss / (double)n + G_EPS);
    for (size_t i = 0; i < n; i++) out[i] = (float)(x[i] * inv * w[i]);
}

static void ref_matvec(const float *w, size_t rows, size_t cols,
                       const float *x, float *y)
{
    for (size_t r = 0; r < rows; r++) {
        double acc = 0.0;
        for (size_t c = 0; c < cols; c++) acc += (double)w[r * cols + c] * x[c];
        y[r] = (float)acc;
    }
}

/* NeoX RoPE over the whole head: pair (i, i + d/2) turns by
 * pos * theta^(-2i/d). */
static void ref_rope(float *v, size_t pos)
{
    const size_t half = G_HD / 2;
    for (size_t i = 0; i < half; i++) {
        double a = (double)pos * pow(G_THETA, -2.0 * (double)i / G_HD);
        double x0 = v[i], x1 = v[half + i];
        v[i] = (float)(x0 * cos(a) - x1 * sin(a));
        v[half + i] = (float)(x0 * sin(a) + x1 * cos(a));
    }
}

/* Pre-norm causal attention block with residual, query head h reading KV
 * head h / (G_NH / G_KVH). */
static void ref_attention(const GqaLayer *L, RefKv *kv, size_t pos, float *x)
{
    float n[G_H], q[G_NH * G_HD], k[G_KV], v[G_KV], att[G_NH * G_HD], o[G_H];
    ref_rms(x, L->attn_norm, n, G_H);
    ref_matvec(L->wq, G_NH * G_HD, G_H, n, q);
    ref_matvec(L->wk, G_KV, G_H, n, k);
    ref_matvec(L->wv, G_KV, G_H, n, v);
    for (size_t h = 0; h < G_NH; h++) ref_rope(q + h * G_HD, pos);
    for (size_t g = 0; g < G_KVH; g++) {
        ref_rope(k + g * G_HD, pos);
        memcpy(kv->k[pos][g], k + g * G_HD, sizeof(kv->k[pos][g]));
        memcpy(kv->v[pos][g], v + g * G_HD, sizeof(kv->v[pos][g]));
    }
    for (size_t h = 0; h < G_NH; h++) {
        const size_t g = h / (G_NH / G_KVH);
        double p[G_CTX], mx = -INFINITY, sum = 0.0;
        for (size_t t = 0; t <= pos; t++) {
            double d = 0.0;
            for (size_t i = 0; i < G_HD; i++)
                d += (double)q[h * G_HD + i] * kv->k[t][g][i];
            p[t] = d / sqrt((double)G_HD);
            if (p[t] > mx) mx = p[t];
        }
        for (size_t t = 0; t <= pos; t++) {
            p[t] = exp(p[t] - mx);
            sum += p[t];
        }
        for (size_t i = 0; i < G_HD; i++) {
            double acc = 0.0;
            for (size_t t = 0; t <= pos; t++) acc += p[t] / sum * kv->v[t][g][i];
            att[h * G_HD + i] = (float)acc;
        }
    }
    ref_matvec(L->wo, G_H, G_NH * G_HD, att, o);
    for (size_t i = 0; i < G_H; i++) x[i] += o[i];
}

/* Pre-norm gated FFN with residual: down(act(gate) * up). */
static void ref_ffn(const GqaLayer *L, bool gelu, float *x)
{
    float n[G_H], g[G_FF], u[G_FF], a[G_FF], d[G_H];
    ref_rms(x, L->ffn_norm, n, G_H);
    ref_matvec(L->wg, G_FF, G_H, n, g);
    ref_matvec(L->wu, G_FF, G_H, n, u);
    for (size_t i = 0; i < G_FF; i++) {
        double gi = g[i];
        double act = gelu ? 0.5 * gi * (1.0 + erf(gi / sqrt(2.0)))
                          : gi / (1.0 + exp(-gi));
        a[i] = (float)(act * u[i]);
    }
    ref_matvec(L->wd, G_H, G_FF, a, d);
    for (size_t i = 0; i < G_H; i++) x[i] += d[i];
}

/* Hidden state after the last layer for `token` at `pos`. */
static void ref_forward(const GqaWeights *w, RefKv kv[G_LAYERS],
                        uint32_t token, size_t pos, float *x)
{
    memcpy(x, w->emb + (size_t)token * G_H, G_H * sizeof(float));
    for (size_t l = 0; l < G_LAYERS; l++) {
        ref_attention(&w->layers[l], &kv[l], pos, x);
        ref_ffn(&w->layers[l], w->gelu, x);
    }
}

static void assert_close(const float *got, const float *want, size_t n,
                         const char *what, size_t pos)
{
    for (size_t i = 0; i < n; i++)
        cr_assert_float_eq(got[i], want[i], 1e-4f * (1.0f + fabsf(want[i])),
                           "%s pos %zu [%zu]: got %f, want %f",
                           what, pos, i, (double)got[i], (double)want[i]);
}

Test(infm, forward_token_gqa_matches_reference)
{
    GqaWeights w;
    gqa_weights_fill(&w, false);
    OcInferenceModel m;
    gqa_model_init(&m, &w);
    RefKv kv[G_LAYERS];
    float want[G_H];
    for (size_t pos = 0; pos < G_NTOK; pos++) {
        cr_assert_eq(oc_inf_model_forward_token(&m, g_tokens[pos], pos), OC_OK);
        ref_forward(&w, kv, g_tokens[pos], pos, want);
        assert_close(oc_inf_model_hidden_state(&m), want, G_H,
                     "forward_token", pos);
    }
    oc_inf_model_free(&m);
}

Test(infm, forward_token_reaches_last_context_position)
{
    GqaWeights w;
    gqa_weights_fill(&w, false);
    OcInferenceModel m;
    gqa_model_init(&m, &w);
    RefKv kv[G_LAYERS];
    float want[G_H];
    for (size_t pos = 0; pos < G_CTX; pos++) {
        const uint32_t tok = g_tokens[pos % G_NTOK];
        cr_assert_eq(oc_inf_model_forward_token(&m, tok, pos), OC_OK,
                     "forward_token pos %zu", pos);
        ref_forward(&w, kv, tok, pos, want);
        assert_close(oc_inf_model_hidden_state(&m), want, G_H,
                     "forward_token", pos);
    }
    oc_inf_model_free(&m);
}

Test(infm, run_layer_range_gqa_matches_reference)
{
    GqaWeights w;
    gqa_weights_fill(&w, false);
    OcInferenceModel m;
    gqa_model_init(&m, &w);
    RefKv kv[G_LAYERS];
    float want[G_H];
    for (size_t pos = 0; pos < G_NTOK; pos++) {
        oc_inf_model_embed_token(&m, g_tokens[pos]);
        cr_assert_eq(oc_inf_model_run_layer_range(&m, 0, G_LAYERS, pos), OC_OK);
        ref_forward(&w, kv, g_tokens[pos], pos, want);
        assert_close(oc_inf_model_hidden_state(&m), want, G_H,
                     "run_layer_range", pos);
    }
    oc_inf_model_free(&m);
}

Test(infm, forward_tokens_applies_ffn_activation_once)
{
    /* One token, so attention is a pass-through of V and only the FFN
     * decides the result. */
    for (int gelu = 0; gelu < 2; gelu++) {
        GqaWeights w;
        gqa_weights_fill(&w, gelu != 0);
        OcInferenceModel m;
        gqa_model_init(&m, &w);
        cr_assert(oc_inf_model_layers_supported_for_batched(&m));
        cr_assert_eq(oc_inf_model_forward_tokens(&m, g_tokens, 1, 0, false,
                                                 NULL, NULL), OC_OK);
        RefKv kv[G_LAYERS];
        float want[G_H];
        ref_forward(&w, kv, g_tokens[0], 0, want);
        assert_close(oc_inf_model_hidden_state(&m), want, G_H,
                     gelu ? "forward_tokens geglu" : "forward_tokens swiglu", 0);
        oc_inf_model_free(&m);
    }
}

Test(infm, forward_tokens_gqa_matches_reference)
{
    GqaWeights w;
    gqa_weights_fill(&w, false);
    OcInferenceModel m;
    gqa_model_init(&m, &w);
    cr_assert(oc_inf_model_layers_supported_for_batched(&m));
    cr_assert_eq(oc_inf_model_forward_tokens(&m, g_tokens, G_NTOK, 0, false,
                                             NULL, NULL), OC_OK);
    RefKv kv[G_LAYERS];
    float want[G_H];
    for (size_t pos = 0; pos < G_NTOK; pos++)
        ref_forward(&w, kv, g_tokens[pos], pos, want);
    assert_close(oc_inf_model_hidden_state(&m), want, G_H,
                 "forward_tokens", G_NTOK - 1);
    oc_inf_model_free(&m);
}

Test(infm, forward_batch_gqa_matches_reference)
{
    GqaWeights w;
    gqa_weights_fill(&w, false);
    OcInferenceModel m;
    gqa_model_init(&m, &w);
    OcSeqKv seq;
    cr_assert_eq(oc_seq_kv_init(&seq, G_LAYERS, G_CTX, G_KV), OC_OK);
    RefKv kv[G_LAYERS];
    float want[G_H];
    for (size_t pos = 0; pos < G_NTOK; pos++) {
        const size_t p = pos;
        cr_assert_eq(oc_inf_model_forward_batch(&m, &g_tokens[pos], &p, &seq, 1,
                                                false, NULL), OC_OK);
        ref_forward(&w, kv, g_tokens[pos], pos, want);
        assert_close(oc_inf_model_hidden_state(&m), want, G_H,
                     "forward_batch", pos);
    }
    oc_seq_kv_free(&seq);
    oc_inf_model_free(&m);
}

Test(infm, mtp_draft_gqa_matches_reference)
{
    GqaWeights w;
    gqa_weights_fill(&w, false);
    OcInferenceModel m;
    gqa_model_init(&m, &w);

    OcMtpWeights *mtp = malloc(sizeof(*mtp));
    cr_assert_not_null(mtp);
    oc_mtp_weights_init(mtp);
    gqa_layer_bind(&mtp->layer, &w.mtp);
    BIND(&mtp->eh_proj, w.eh_proj);
    mtp->enorm = DUP(w.enorm);
    mtp->hnorm = DUP(w.hnorm);
    cr_assert_eq(oc_inf_model_set_mtp(&m, mtp), OC_OK);
    cr_assert(oc_inf_model_has_mtp(&m));

    enum { STEPS = 3 };
    const uint32_t start_token = 2;
    float start[G_H];
    uint32_t seed = 7;
    fill_uniform(start, G_H, &seed, -1.0f, 1.0f);
    uint32_t toks[STEPS];
    float logits[STEPS * G_VOCAB];
    size_t n = 0;
    cr_assert_eq(oc_inf_model_draft_mtp_tokens(&m, start_token, start, G_H,
                                               STEPS, toks, logits, &n), OC_OK);
    cr_assert_eq(n, STEPS);

    /* Each step: [enorm(embed(tok)), hnorm(prev)] -> eh_proj -> attention
     * over the MTP block's own positions 0..step -> FFN -> output norm ->
     * lm_head; the greedy token and the normed hidden feed the next step. */
    RefKv kv;
    float prev[G_H];
    memcpy(prev, start, sizeof(prev));
    uint32_t tok = start_token;
    for (size_t step = 0; step < STEPS; step++) {
        float cat[2 * G_H], f[G_H], hid[G_H], want[G_VOCAB];
        ref_rms(w.emb + (size_t)tok * G_H, w.enorm, cat, G_H);
        ref_rms(prev, w.hnorm, cat + G_H, G_H);
        ref_matvec(w.eh_proj, G_H, 2 * G_H, cat, f);
        ref_attention(&w.mtp, &kv, step, f);
        ref_ffn(&w.mtp, w.gelu, f);
        ref_rms(f, w.out_norm, hid, G_H);
        ref_matvec(w.wout, G_VOCAB, G_H, hid, want);
        assert_close(logits + step * G_VOCAB, want, G_VOCAB, "mtp logits", step);
        uint32_t best = 0;
        for (uint32_t v = 1; v < G_VOCAB; v++)
            if (want[v] > want[best]) best = v;
        cr_assert_eq(toks[step], best, "mtp step %zu token", step);
        tok = best;
        memcpy(prev, hid, sizeof(prev));
    }
    oc_inf_model_free(&m);
}

/* One expert with softmax routing gets weight 1. Its gate and up rows
 * pick x[0] and its down column is all ones, so every channel gains
 * silu(x0) * x0. */
static void check_moe_one_expert(size_t h, uint32_t intermediate_size)
{
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    cfg.hidden_size = (uint32_t)h;
    cfg.num_attention_heads = 1;
    cfg.num_key_value_heads = 1;
    cfg.intermediate_size = intermediate_size;
    cfg.expert_intermediate_size = 1;
    cfg.num_experts = 1;
    cfg.num_experts_per_tok = 1;
    cfg.vocab_size = 1;
    cfg.context_size = 1;
    cfg.layer_count = 1;
    OcInferenceModel m;
    cr_assert_eq(oc_inf_model_init(&m, &cfg), OC_OK);

    const float x0 = 2.0f;
    float *emb = malloc(h * sizeof(float));
    float *router = calloc(h, sizeof(float));
    float *gate = calloc(h, sizeof(float));
    float *up = calloc(h, sizeof(float));
    float *down = malloc(h * sizeof(float));
    cr_assert(emb && router && gate && up && down);
    for (size_t i = 0; i < h; i++) {
        emb[i] = 1.0f;
        down[i] = 1.0f;
    }
    emb[0] = x0;
    gate[0] = 1.0f;
    up[0] = 1.0f;
    oc_weight_storage_f32(&m.tok_embeddings, emb, h);
    OcLayerWeights lw;
    oc_layer_weights_init(&lw);
    oc_weight_storage_f32(&lw.ffn_gate_inp, router, h);
    oc_weight_storage_f32(&lw.ffn_gate_exps, gate, h);
    oc_weight_storage_f32(&lw.ffn_up_exps, up, h);
    oc_weight_storage_f32(&lw.ffn_down_exps, down, h);
    cr_assert_eq(oc_inf_model_add_layer(&m, &lw), OC_OK);

    const float moe = x0 / (1.0f + expf(-x0)) * x0;

    cr_assert_eq(oc_inf_model_forward_token(&m, 0, 0), OC_OK);
    const float *x = oc_inf_model_hidden_state(&m);
    cr_assert_float_eq(x[0], x0 + moe, 1e-4f, "forward_token x[0] = %f", (double)x[0]);
    cr_assert_float_eq(x[h - 1], 1.0f + moe, 1e-4f,
                       "forward_token x[h-1] = %f", (double)x[h - 1]);

    oc_inf_model_embed_token(&m, 0);
    cr_assert_eq(oc_inf_model_run_layer_range(&m, 0, 1, 0), OC_OK);
    cr_assert_float_eq(x[0], x0 + moe, 1e-4f, "run_layer_range x[0] = %f", (double)x[0]);
    cr_assert_float_eq(x[h - 1], 1.0f + moe, 1e-4f,
                       "run_layer_range x[h-1] = %f", (double)x[h - 1]);

    oc_inf_model_free(&m);
}

Test(infm, moe_ffn_hidden_above_4096)
{
    check_moe_one_expert(4100, 4100);
}

Test(infm, moe_ffn_intermediate_below_hidden)
{
    check_moe_one_expert(16, 1);
}

static float *filled_f32(size_t n, float value)
{
    float *p = malloc(n * sizeof(float));
    cr_assert_not_null(p);
    for (size_t i = 0; i < n; i++) p[i] = value;
    return p;
}

static void assert_sandwich_hidden(const OcInferenceModel *m, size_t h,
                                   double want0, double want_last,
                                   const char *path)
{
    const float *x = oc_inf_model_hidden_state(m);
    cr_assert_float_eq(x[0], want0, 1e-4 * (1.0 + fabs(want0)),
                       "%s x[0] = %f, want %f", path, (double)x[0], want0);
    cr_assert_float_eq(x[h - 1], want_last, 1e-4 * (1.0 + fabs(want_last)),
                       "%s x[h-1] = %f, want %f", path, (double)x[h - 1],
                       want_last);
}

Test(infm, sandwich_norms_hidden_above_4096)
{
    /* One token, so attention returns V. Q and K are zero, V picks x[0],
     * and only output-projection entry (0, 0) is set, so the attention
     * branch is [x0, 0, ...]. The FFN gate and up rows pick normed[0] and
     * its down column is all ones. Every norm weight is 1 and there is no
     * pre-attention norm. */
    const size_t h = 4100;
    const double eps = 1e-5;
    OcInferenceConfig cfg;
    oc_inference_config_init(&cfg);
    cfg.hidden_size = (uint32_t)h;
    cfg.num_attention_heads = (uint32_t)h;
    cfg.num_key_value_heads = 1;
    cfg.intermediate_size = 1;
    cfg.vocab_size = 1;
    cfg.context_size = 1;
    cfg.layer_count = 1;
    cfg.rms_norm_eps = (float)eps;
    cfg.sandwich_norm = true;
    OcInferenceModel m;
    cr_assert_eq(oc_inf_model_init(&m, &cfg), OC_OK);

    const float x0 = 2.0f;
    float *emb = filled_f32(h, 1.0f);
    emb[0] = x0;
    oc_weight_storage_f32(&m.tok_embeddings, emb, h);

    OcLayerWeights lw;
    oc_layer_weights_init(&lw);
    float *wq = calloc(h * h, sizeof(float));
    float *wk = calloc(h, sizeof(float));
    float *wv = calloc(h, sizeof(float));
    float *wo = calloc(h * h, sizeof(float));
    float *wg = calloc(h, sizeof(float));
    float *wu = calloc(h, sizeof(float));
    cr_assert(wq && wk && wv && wo && wg && wu);
    wv[0] = 1.0f;
    wo[0] = 1.0f;
    wg[0] = 1.0f;
    wu[0] = 1.0f;
    oc_weight_storage_f32(&lw.attn_q, wq, h * h);
    oc_weight_storage_f32(&lw.attn_k, wk, h);
    oc_weight_storage_f32(&lw.attn_v, wv, h);
    oc_weight_storage_f32(&lw.attn_output, wo, h * h);
    oc_weight_storage_f32(&lw.ffn_gate, wg, h);
    oc_weight_storage_f32(&lw.ffn_up, wu, h);
    oc_weight_storage_f32(&lw.ffn_down, filled_f32(h, 1.0f), h);
    lw.post_attention_norm = filled_f32(h, 1.0f);
    lw.n_post_attn_norm = h;
    lw.ffn_norm = filled_f32(h, 1.0f);
    lw.n_ffn_norm = h;
    lw.post_ffn_norm = filled_f32(h, 1.0f);
    lw.n_post_ffn_norm = h;
    cr_assert_eq(oc_inf_model_add_layer(&m, &lw), OC_OK);
    m.loaded = true;

    /* Post-attention norm of [x0, 0, ...]. */
    const double attn0 = x0 / sqrt((double)x0 * x0 / (double)h + eps);
    const double x1_0 = x0 + attn0;
    /* FFN norm of x1 = [x1_0, 1, ...], then the gated FFN, whose output is
     * one value c in every channel; the post-FFN norm turns it into
     * c / sqrt(c^2 + eps). */
    const double n0 = x1_0 / sqrt((x1_0 * x1_0 + (double)(h - 1)) / (double)h + eps);
    const double c = n0 / (1.0 + exp(-n0)) * n0;
    const double ffn = c / sqrt(c * c + eps);
    const double want0 = x1_0 + ffn;
    const double want_last = 1.0 + ffn;

    cr_assert_eq(oc_inf_model_forward_token(&m, 0, 0), OC_OK);
    assert_sandwich_hidden(&m, h, want0, want_last, "forward_token");

    oc_kv_cache_clear(&m.kv_cache);
    oc_inf_model_embed_token(&m, 0);
    cr_assert_eq(oc_inf_model_run_layer_range(&m, 0, 1, 0), OC_OK);
    assert_sandwich_hidden(&m, h, want0, want_last, "run_layer_range");

    oc_kv_cache_clear(&m.kv_cache);
    cr_assert(oc_inf_model_layers_supported_for_batched(&m));
    const uint32_t tok = 0;
    cr_assert_eq(oc_inf_model_forward_tokens(&m, &tok, 1, 0, false, NULL, NULL),
                 OC_OK);
    assert_sandwich_hidden(&m, h, want0, want_last, "forward_tokens");

    oc_inf_model_free(&m);
}
