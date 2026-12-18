/*
 * gemma_arch.c — Gemma architecture forward pass implementation.
 *
 * GeGLU + RoPE + GQA + embedding scaling.
 */
#include "oxidize/gemma_arch.h"
#include "oxidize/flash_attention.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

OcError oc_gemma_config_init(OcGemmaConfig *cfg)
{
    if (!cfg) return OC_ERR_INVALID_ARG;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_layers         = 18;
    cfg->n_heads          = 8;
    cfg->n_kv_heads       = 1;
    cfg->head_dim         = 256;
    cfg->hidden_dim       = 2048;
    cfg->intermediate_dim = 16384;
    cfg->vocab_size       = 256000;
    cfg->embedding_scale  = sqrtf((float)cfg->hidden_dim);
    cfg->rope_theta       = 10000.0f;
    cfg->max_position     = 8192;
    return OC_OK;
}

OcError oc_gemma_model_init(OcGemmaModel *model, const OcGemmaConfig *cfg)
{
    if (!model) return OC_ERR_INVALID_ARG;
    memset(model, 0, sizeof(*model));
    if (cfg) {
        model->config = *cfg;
    } else {
        oc_gemma_config_init(&model->config);
    }

    if (model->config.n_layers == 0 || model->config.vocab_size == 0 ||
        model->config.hidden_dim == 0) {
        return OC_ERR_INVALID_ARG;
    }

    /* If embedding_scale or max_position was not set (caller passed a partial
     * config), fall back to the defaults from oc_gemma_config_init(). */
    if (model->config.embedding_scale <= 0.0f) {
        model->config.embedding_scale = sqrtf((float)model->config.hidden_dim);
    }
    if (model->config.max_position == 0) {
        model->config.max_position = 8192;
    }

    model->layers = calloc(model->config.n_layers, sizeof(OcGemmaLayer));
    if (!model->layers) return OC_ERR_OOM;

    size_t tok_emb_size = (size_t)model->config.vocab_size *
                          (size_t)model->config.hidden_dim;
    model->tok_emb = calloc(tok_emb_size, sizeof(float));
    if (!model->tok_emb) {
        free(model->layers);
        model->layers = NULL;
        return OC_ERR_OOM;
    }

    model->output_norm = calloc(model->config.hidden_dim, sizeof(float));
    if (!model->output_norm) {
        free(model->tok_emb);
        free(model->layers);
        model->layers = NULL;
        model->tok_emb = NULL;
        return OC_ERR_OOM;
    }

    model->output = calloc(tok_emb_size, sizeof(float));
    if (!model->output) {
        free(model->output_norm);
        free(model->tok_emb);
        free(model->layers);
        model->layers = NULL;
        model->tok_emb = NULL;
        model->output_norm = NULL;
        return OC_ERR_OOM;
    }

    model->initialized = true;
    return OC_OK;
}

/* Tanh-approximated GELU (same as PyTorch's default). */
static float gelu_tanh(float x)
{
    float c = 0.7978845608028654f; /* sqrt(2/pi) */
    float inner = c * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

/* Ensure the decode KV cache holds at least `need` positions. Capacity
 * grows geometrically (16, 32, 64, ...) up to config.max_position, so a
 * short decode never pays for the full context window. Existing rows
 * [0, kv_seq_len) are preserved per layer. All size products are
 * overflow-checked before allocating. */
static OcError gemma_kv_reserve(OcGemmaModel *model, size_t need)
{
    const size_t n_layers = model->config.n_layers;
    const size_t n_kv_heads = model->config.n_kv_heads;
    const size_t head_dim = model->config.head_dim;
    const size_t max_pos = model->config.max_position;
    if (model->kv_cache_k && need <= model->kv_cache_cap) return OC_OK;
    if (need > max_pos || n_layers == 0 || n_kv_heads == 0 || head_dim == 0)
        return OC_ERR_INVALID_ARG;
    if (head_dim > SIZE_MAX / n_kv_heads) return OC_ERR_OOM;
    const size_t kv_len = n_kv_heads * head_dim;

    size_t new_cap = model->kv_cache_cap ? model->kv_cache_cap : 16;
    while (new_cap < need) {
        if (new_cap > max_pos / 2) { new_cap = max_pos; break; }
        new_cap *= 2;
    }
    if (new_cap > max_pos) new_cap = max_pos;

    if (new_cap > SIZE_MAX / kv_len) return OC_ERR_OOM;
    size_t layer_len = new_cap * kv_len;
    if (layer_len > SIZE_MAX / sizeof(float) / n_layers) return OC_ERR_OOM;
    size_t cache_len = n_layers * layer_len;

    float *nk = calloc(cache_len, sizeof(float));
    float *nv = calloc(cache_len, sizeof(float));
    if (!nk || !nv) {
        free(nk);
        free(nv);
        return OC_ERR_OOM;
    }
    if (model->kv_cache_k) {
        size_t old_layer = model->kv_cache_cap * kv_len;
        size_t used = model->kv_seq_len * kv_len;
        for (size_t li = 0; li < n_layers; li++) {
            memcpy(nk + li * layer_len, model->kv_cache_k + li * old_layer,
                   used * sizeof(float));
            memcpy(nv + li * layer_len, model->kv_cache_v + li * old_layer,
                   used * sizeof(float));
        }
    } else {
        model->kv_seq_len = 0;
    }
    free(model->kv_cache_k);
    free(model->kv_cache_v);
    model->kv_cache_k = nk;
    model->kv_cache_v = nv;
    model->kv_cache_cap = new_cap;
    return OC_OK;
}

OcError oc_gemma_forward(OcGemmaModel *model, uint32_t token, float *logits)
{
    if (!model || !model->initialized || !logits) return OC_ERR_INVALID_ARG;
    if (model->config.vocab_size == 0) return OC_ERR_MODEL;
    if (model->kv_seq_len >= model->config.max_position)
        return OC_ERR_INVALID_ARG;

    OcGemmaConfig *cfg = &model->config;
    size_t h = cfg->hidden_dim;
    size_t hd = cfg->head_dim;
    size_t n_heads = cfg->n_heads;
    size_t n_kv_heads = cfg->n_kv_heads;
    size_t q_size = n_heads * hd;
    size_t kv_size = n_kv_heads * hd;
    size_t kv_len = n_kv_heads * hd;
    size_t inter = cfg->intermediate_dim;
    size_t vocab = cfg->vocab_size;
    float eps = 1e-6f;

    /* Token embedding lookup * embedding_scale. */
    float *hidden = malloc(h * sizeof(float));
    if (!hidden) return OC_ERR_OOM;
    size_t tok_idx = (size_t)token;
    if (tok_idx >= vocab) tok_idx = vocab - 1;
    if (model->tok_emb) {
        memcpy(hidden, model->tok_emb + tok_idx * h, h * sizeof(float));
        float scale = cfg->embedding_scale;
        for (size_t i = 0; i < h; i++) hidden[i] *= scale;
    } else {
        memset(hidden, 0, h * sizeof(float));
    }

    {
        OcError re = gemma_kv_reserve(model, model->kv_seq_len + 1);
        if (re != OC_OK) {
            free(hidden);
            return re;
        }
    }
    size_t cap = model->kv_cache_cap;
    size_t pos = model->kv_seq_len;

    for (uint32_t li = 0; li < cfg->n_layers; li++) {
        OcGemmaLayer *layer = &model->layers[li];

        /* Attention norm. */
        float *normed = malloc(h * sizeof(float));
        if (!normed) { free(hidden); return OC_ERR_OOM; }
        if (layer->attention_norm) {
            float ss = 0.0f;
            for (size_t i = 0; i < h; i++) ss += hidden[i] * hidden[i];
            float rms = 1.0f / sqrtf(ss / h + eps);
            for (size_t i = 0; i < h; i++) normed[i] = hidden[i] * rms * layer->attention_norm[i];
        } else {
            memcpy(normed, hidden, h * sizeof(float));
        }

        /* QKV. */
        float *q = calloc(q_size, sizeof(float));
        float *k = calloc(kv_size, sizeof(float));
        float *v = calloc(kv_size, sizeof(float));
        if (!q || !k || !v) { free(hidden); free(normed); free(q); free(k); free(v); return OC_ERR_OOM; }

        if (layer->wq)
            for (size_t r = 0; r < q_size; r++) {
                float dot = 0.0f;
                for (size_t c = 0; c < h; c++) dot += layer->wq[r * h + c] * normed[c];
                q[r] = dot;
            }
        if (layer->wk)
            for (size_t r = 0; r < kv_size; r++) {
                float dot = 0.0f;
                for (size_t c = 0; c < h; c++) dot += layer->wk[r * h + c] * normed[c];
                k[r] = dot;
            }
        if (layer->wv)
            for (size_t r = 0; r < kv_size; r++) {
                float dot = 0.0f;
                for (size_t c = 0; c < h; c++) dot += layer->wv[r * h + c] * normed[c];
                v[r] = dot;
            }

        /* RoPE. */
        float theta = cfg->rope_theta;
        for (size_t hh = 0; hh < n_heads; hh++) {
            float *qh = q + hh * hd;
            for (size_t d = 0; d < hd; d += 2) {
                float freq = pos / powf(theta, (float)(d / 2) / (float)(hd / 2));
                float c = cosf(freq), s = sinf(freq);
                float q0 = qh[d], q1 = qh[d + 1];
                qh[d] = q0 * c - q1 * s; qh[d + 1] = q0 * s + q1 * c;
            }
        }
        for (size_t hh = 0; hh < n_kv_heads; hh++) {
            float *kh = k + hh * hd;
            for (size_t d = 0; d < hd; d += 2) {
                float freq = pos / powf(theta, (float)(d / 2) / (float)(hd / 2));
                float c = cosf(freq), s = sinf(freq);
                float k0 = kh[d], k1 = kh[d + 1];
                kh[d] = k0 * c - k1 * s; kh[d + 1] = k0 * s + k1 * c;
            }
        }

        /* KV cache append. */
        float *layer_k = model->kv_cache_k + (size_t)li * cap * kv_len;
        float *layer_v = model->kv_cache_v + (size_t)li * cap * kv_len;
        memcpy(layer_k + pos * kv_len, k, kv_size * sizeof(float));
        memcpy(layer_v + pos * kv_len, v, kv_size * sizeof(float));

        /* Attention decode. */
        float *attn_out = calloc(q_size, sizeof(float));
        if (!attn_out) { free(hidden); free(normed); free(q); free(k); free(v); return OC_ERR_OOM; }
        oc_flash_attention_decode_heads_f32(q, layer_k, layer_v,
            pos + 1, hd, kv_len, n_heads, n_kv_heads, attn_out);

        /* Output proj + residual. */
        float *attn_resid = calloc(h, sizeof(float));
        if (!attn_resid) { free(hidden); free(normed); free(q); free(k); free(v); free(attn_out); return OC_ERR_OOM; }
        if (layer->wo)
            for (size_t r = 0; r < h; r++) {
                float dot = 0.0f;
                for (size_t c = 0; c < q_size; c++) dot += layer->wo[r * q_size + c] * attn_out[c];
                attn_resid[r] = dot;
            }
        for (size_t i = 0; i < h; i++) hidden[i] += attn_resid[i];

        /* FFN norm. */
        if (layer->ffn_norm) {
            float ss = 0.0f;
            for (size_t i = 0; i < h; i++) ss += hidden[i] * hidden[i];
            float rms = 1.0f / sqrtf(ss / h + eps);
            for (size_t i = 0; i < h; i++) normed[i] = hidden[i] * rms * layer->ffn_norm[i];
        } else {
            memcpy(normed, hidden, h * sizeof(float));
        }

        /* GeGLU FFN: down(gelu(gate(normed)) * up(normed)). */
        float *gate_out = malloc(inter * sizeof(float));
        float *up_out = malloc(inter * sizeof(float));
        float *act = malloc(inter * sizeof(float));
        float *mlp_out = calloc(h, sizeof(float));
        if (!gate_out || !up_out || !act || !mlp_out) {
            free(hidden); free(normed); free(q); free(k); free(v); free(attn_out); free(attn_resid);
            free(gate_out); free(up_out); free(act); free(mlp_out);
            return OC_ERR_OOM;
        }
        if (layer->w_gate)
            for (size_t r = 0; r < inter; r++) {
                float dot = 0.0f;
                for (size_t c = 0; c < h; c++) dot += layer->w_gate[r * h + c] * normed[c];
                gate_out[r] = dot;
            }
        if (layer->w_up)
            for (size_t r = 0; r < inter; r++) {
                float dot = 0.0f;
                for (size_t c = 0; c < h; c++) dot += layer->w_up[r * h + c] * normed[c];
                up_out[r] = dot;
            }
        for (size_t i = 0; i < inter; i++) act[i] = gelu_tanh(gate_out[i]) * up_out[i];
        if (layer->w_down)
            for (size_t r = 0; r < h; r++) {
                float dot = 0.0f;
                for (size_t c = 0; c < inter; c++) dot += layer->w_down[r * inter + c] * act[c];
                mlp_out[r] = dot;
            }
        for (size_t i = 0; i < h; i++) hidden[i] += mlp_out[i];

        free(normed); free(q); free(k); free(v); free(attn_out); free(attn_resid);
        free(gate_out); free(up_out); free(act); free(mlp_out);
    }

    model->kv_seq_len++;

    /* Final norm + output. */
    float *normed = malloc(h * sizeof(float));
    if (!normed) { free(hidden); return OC_ERR_OOM; }
    if (model->output_norm) {
        float ss = 0.0f;
        for (size_t i = 0; i < h; i++) ss += hidden[i] * hidden[i];
        float rms = 1.0f / sqrtf(ss / h + eps);
        for (size_t i = 0; i < h; i++) normed[i] = hidden[i] * rms * model->output_norm[i];
    } else {
        memcpy(normed, hidden, h * sizeof(float));
    }

    if (model->output) {
        for (size_t r = 0; r < vocab; r++) {
            float dot = 0.0f;
            for (size_t c = 0; c < h; c++) dot += model->output[r * h + c] * normed[c];
            logits[r] = dot;
        }
    } else {
        memset(logits, 0, vocab * sizeof(float));
    }

    free(hidden);
    free(normed);
    return OC_OK;
}

void oc_gemma_free(OcGemmaModel *model)
{
    if (!model) return;
    free(model->layers);
    free(model->tok_emb);
    free(model->output_norm);
    free(model->output);
    free(model->kv_cache_k);
    free(model->kv_cache_v);
    memset(model, 0, sizeof(*model));
}
