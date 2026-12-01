/* test_arch_forward.c — GPT-2 / GPT-NeoX / Falcon forward pass tests. */
#include <criterion/criterion.h>
#include "oxidize/arch_forward.h"
#include "oxidize/llama.h"
#include "oxidize/model.h"

#include <math.h>
#include <stdbool.h>
#include <string.h>

/* ─── GPT-NeoX residual layout ────────────────────────────────────────────
 *
 * A 1-layer NeoX model with hand-set f32 weights, checked against a
 * reference written from HF GPTNeoXLayer / llama.cpp's gptneox graph:
 *   parallel:   x + attn(ln1(x)) + mlp(ln2(x))
 *   sequential: h = x + attn(ln1(x)); h + mlp(ln2(h))
 * One token at position 0, so each head's attention output is its own V. */

#define NX_EMBD 4
#define NX_HEAD 2
#define NX_HD 2
#define NX_FF 6
#define NX_VOCAB 5
#define NX_EPS 1e-5f

typedef struct {
    OcLlamaModel model;
    OcLlamaLayer layer;
    float emb[NX_VOCAB * NX_EMBD], out[NX_VOCAB * NX_EMBD];
    float final_norm[NX_EMBD], final_bias[NX_EMBD];
    float ln1[NX_EMBD], ln1_b[NX_EMBD], ln2[NX_EMBD], ln2_b[NX_EMBD];
    float wq[NX_EMBD * NX_EMBD], wk[NX_EMBD * NX_EMBD];
    float wv[NX_EMBD * NX_EMBD], wo[NX_EMBD * NX_EMBD];
    float up[NX_FF * NX_EMBD], down[NX_EMBD * NX_FF];
} NeoxModel;

static void nx_fill(float *p, size_t n, uint32_t *seed, float offset)
{
    for (size_t i = 0; i < n; i++) {
        *seed = *seed * 1664525u + 1013904223u;
        p[i] = offset + (float)(*seed >> 8) / 16777216.0f - 0.5f;
    }
}

static OcWeightView nx_view(const float *p, size_t rows, size_t cols)
{
    OcWeightView v;
    memset(&v, 0, sizeof(v));
    v.data = (const uint8_t *)p;
    v.qtype = OC_QUANT_F32;
    v.rows = rows;
    v.cols = cols;
    v.row_bytes = cols * sizeof(float);
    return v;
}

static void nx_init(NeoxModel *t, bool parallel)
{
    memset(t, 0, sizeof(*t));
    uint32_t seed = 5;
    nx_fill(t->emb, NX_VOCAB * NX_EMBD, &seed, 0.0f);
    nx_fill(t->out, NX_VOCAB * NX_EMBD, &seed, 0.0f);
    nx_fill(t->final_norm, NX_EMBD, &seed, 1.0f);
    nx_fill(t->final_bias, NX_EMBD, &seed, 0.0f);
    nx_fill(t->ln1, NX_EMBD, &seed, 1.0f);
    nx_fill(t->ln1_b, NX_EMBD, &seed, 0.0f);
    nx_fill(t->ln2, NX_EMBD, &seed, 1.0f);
    nx_fill(t->ln2_b, NX_EMBD, &seed, 0.0f);
    nx_fill(t->wq, NX_EMBD * NX_EMBD, &seed, 0.0f);
    nx_fill(t->wk, NX_EMBD * NX_EMBD, &seed, 0.0f);
    nx_fill(t->wv, NX_EMBD * NX_EMBD, &seed, 0.0f);
    nx_fill(t->wo, NX_EMBD * NX_EMBD, &seed, 0.0f);
    nx_fill(t->up, NX_FF * NX_EMBD, &seed, 0.0f);
    nx_fill(t->down, NX_EMBD * NX_FF, &seed, 0.0f);

    OcLlamaConfig *c = &t->model.cfg;
    c->vocab_size = NX_VOCAB;
    c->n_embd = NX_EMBD;
    c->n_layer = 1;
    c->n_head = NX_HEAD;
    c->n_head_kv = NX_HEAD;
    c->n_ff = NX_FF;
    c->n_ctx = 4;
    c->head_dim = NX_HD;
    c->kv_head_dim = NX_HD;
    c->rope_dim = NX_HD;
    c->rope_theta = 10000.0f;
    c->rms_norm_eps = NX_EPS;
    c->norm_scale = 1.0f;
    c->use_parallel_residual = parallel;

    t->model.arch = OC_ARCH_GPTNEOX;
    t->model.tok_embeddings = nx_view(t->emb, NX_VOCAB, NX_EMBD);
    t->model.output = nx_view(t->out, NX_VOCAB, NX_EMBD);
    t->model.final_norm = t->final_norm;
    t->model.final_norm_bias = t->final_bias;
    t->model.layers = &t->layer;

    OcLlamaLayer *L = &t->layer;
    L->attn_norm = t->ln1;
    L->attn_norm_bias = t->ln1_b;
    L->ffn_norm = t->ln2;
    L->ffn_norm_bias = t->ln2_b;
    L->attn_q = nx_view(t->wq, NX_EMBD, NX_EMBD);
    L->attn_k = nx_view(t->wk, NX_EMBD, NX_EMBD);
    L->attn_v = nx_view(t->wv, NX_EMBD, NX_EMBD);
    L->attn_output = nx_view(t->wo, NX_EMBD, NX_EMBD);
    L->ffn_up = nx_view(t->up, NX_FF, NX_EMBD);
    L->ffn_down = nx_view(t->down, NX_EMBD, NX_FF);
}

static void nx_layer_norm(const double *x, const float *w, const float *b,
                          double *out)
{
    double mean = 0.0, var = 0.0;
    for (size_t i = 0; i < NX_EMBD; i++) mean += x[i];
    mean /= NX_EMBD;
    for (size_t i = 0; i < NX_EMBD; i++) var += (x[i] - mean) * (x[i] - mean);
    var /= NX_EMBD;
    for (size_t i = 0; i < NX_EMBD; i++)
        out[i] = (x[i] - mean) / sqrt(var + NX_EPS) * w[i] + b[i];
}

static void nx_matvec(const float *w, size_t rows, size_t cols,
                      const double *in, double *out)
{
    for (size_t r = 0; r < rows; r++) {
        double acc = 0.0;
        for (size_t c = 0; c < cols; c++) acc += (double)w[r * cols + c] * in[c];
        out[r] = acc;
    }
}

static void nx_mlp(const NeoxModel *t, const double *in, double *out)
{
    double h[NX_FF];
    nx_matvec(t->up, NX_FF, NX_EMBD, in, h);
    for (size_t i = 0; i < NX_FF; i++) {
        const double g = h[i];
        h[i] = 0.5 * g * (1.0 + tanh(0.7978845608028654 *
                                     (g + 0.044715 * g * g * g)));
    }
    nx_matvec(t->down, NX_EMBD, NX_FF, h, out);
}

static void nx_reference(const NeoxModel *t, uint32_t tok, bool parallel,
                         double *logits)
{
    double x[NX_EMBD], ln[NX_EMBD], v[NX_EMBD], attn[NX_EMBD], mlp[NX_EMBD];
    for (size_t i = 0; i < NX_EMBD; i++) x[i] = t->emb[tok * NX_EMBD + i];
    nx_layer_norm(x, t->ln1, t->ln1_b, ln);
    nx_matvec(t->wv, NX_EMBD, NX_EMBD, ln, v);
    nx_matvec(t->wo, NX_EMBD, NX_EMBD, v, attn);
    if (parallel) {
        nx_layer_norm(x, t->ln2, t->ln2_b, ln);
        nx_mlp(t, ln, mlp);
        for (size_t i = 0; i < NX_EMBD; i++) x[i] += attn[i] + mlp[i];
    } else {
        for (size_t i = 0; i < NX_EMBD; i++) x[i] += attn[i];
        nx_layer_norm(x, t->ln2, t->ln2_b, ln);
        nx_mlp(t, ln, mlp);
        for (size_t i = 0; i < NX_EMBD; i++) x[i] += mlp[i];
    }
    nx_layer_norm(x, t->final_norm, t->final_bias, ln);
    nx_matvec(t->out, NX_VOCAB, NX_EMBD, ln, logits);
}

static void nx_check(bool parallel)
{
    static NeoxModel t;
    nx_init(&t, parallel);
    OcLlamaSession s;
    cr_assert_eq(oc_llama_session_init_kv(&t.model, &s, OC_KV_F32), OC_OK);
    float logits[NX_VOCAB];
    double ref[NX_VOCAB];
    cr_assert_eq(oc_arch_forward_gpt_neox(&s, 3, logits), OC_OK);
    nx_reference(&t, 3, parallel, ref);
    for (size_t i = 0; i < NX_VOCAB; i++)
        cr_assert(fabs((double)logits[i] - ref[i]) < 1e-4,
                  "%s residual, logit %zu: got %f want %f",
                  parallel ? "parallel" : "sequential", i, logits[i], ref[i]);
    oc_llama_session_free(&s);
}

Test(arch_forward, gpt_neox_parallel_residual_matches_reference)
{
    nx_check(true);
}

Test(arch_forward, gpt_neox_sequential_residual_matches_reference)
{
    nx_check(false);
}
