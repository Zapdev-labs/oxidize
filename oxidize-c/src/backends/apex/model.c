#define _POSIX_C_SOURCE 200809L
/* Native GLM5-Next text decoder. Projection layouts follow GGUF's innermost
 * dimension first convention. The checkpoint includes a separate draft
 * module at layer 45. It is never part of the 45-layer causal trunk.
 *
 * Model specification: cantina-security/apex-flash-1-abliterated, cecb5eeb.
 * Equations: GLM5-Next (Transformers model definition 3924b12e), Kimi
 * Linear (KDA recurrence), mHC (arXiv 2512.24880). */
#include "glm.h"
#include "ops.h"
#include "routing.h"
#include "oxidize/quant.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    Matrix fn, base, scale, norm;
} Connector;
typedef struct {
    Connector attn, ffn;
    Matrix q, k, v, conv[3], beta, dt, log_a, fa, fb, ga, gb, o_norm;
    Matrix qa, qnorm, qb, kv, kvnorm, kb, vb;
    Matrix iq, ik, inorm, ibias, mix, position, pool_gate;
    Matrix output, gate, up, down, router, bias, gates, ups, downs;
    float *memory, *pooled;
    float keys[POOL][KEY], gates_history[POOL][KEY];
    float history[3][3][LINEAR];
} Layer;

typedef struct {
    float stream[4][WIDTH], input[WIDTH], result[WIDTH], post[4], combine[4][4];
    float gate[FF], up[FF], output[WIDTH];
    float q[LINEAR], k[LINEAR], v[LINEAR], decay[LINEAR], beta[HEADS], z[LINEAR];
    float head[HEADS * 256], query[HEADS * RANK], weighted[HEADS * RANK], low[REDUCED];
    float score[MAX_CTX / POOL];
    int selected[WINDOW + POOL];
    float logits[VOCAB];
} Workspace;

struct OcGlm {
    Matrix embed, head, norm;
    Layer layer[LAYERS];
    Matrix *resident[1500];
    int count, ctx;
    Device *device;
    ApexHf *hf;
    OcGlmStats *stats;
    Workspace w;
};

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static bool bind_gguf(const OcGgufMmappedFile *map, Matrix *v, int layer, const char *role,
                      int type, int cols, int rows, int groups)
{
    char name[128];
    if (layer >= 0)
        snprintf(name, sizeof name, "blk.%d.%s", layer, role);
    else
        snprintf(name, sizeof name, "%s", role);
    const OcGgufTensorInfo *t = oc_gguf_map_tensor_get(map, name);
    size_t stride = oc_quantized_size(oc_quant_type_from_ggml_id(type), cols);
    size_t bytes = stride * rows * groups;
    int rank = groups > 1 ? 3 : rows > 1 ? 2 : 1;
    if (!t || t->ggml_type != (unsigned)type || t->n_dims != (unsigned)rank ||
        t->dims[0] != (unsigned)cols || (rank >= 2 && t->dims[1] != (unsigned)rows) ||
        (rank == 3 && t->dims[2] != (unsigned)groups) || !stride ||
        t->shard_index >= map->n_shards || t->absolute_offset % 4 ||
        t->absolute_offset > map->shards[t->shard_index].len ||
        bytes > map->shards[t->shard_index].len - t->absolute_offset) {
        fprintf(stderr, "apex: missing, incompatible or truncated %s\n", name);
        return false;
    }
    *v = (Matrix){oc_gguf_map_tensor_data(map, t), stride, type, cols, rows, groups, NULL, NULL};
    return v->data != NULL;
}

static bool bind_matrix(OcGlm *m, const OcGgufMmappedFile *map, Matrix *v, int layer,
                        const char *role, int type, int cols, int rows, int groups)
{
    if (m->hf) {
        if (!apex_hf_bind(m->hf, v, layer, role, type, cols, rows, groups)) {
            fprintf(stderr, "apex: invalid SafeTensors projection at layer %d, %s\n", layer, role);
            return false;
        }
    } else if (!bind_gguf(map, v, layer, role, type, cols, rows, groups))
        return false;
    if (rows > 1 && groups != EXPERTS && v != &m->embed) {
        if (m->count >= (int)(sizeof m->resident / sizeof *m->resident)) return false;
        m->resident[m->count++] = v;
    }
    return true;
}

static bool bind_all(OcGlm *m, const OcGgufMmappedFile *map)
{
    uint32_t layers, count, top;
    const OcGgufFile *f = map ? &map->unified : NULL;
    if (!m->hf &&
        (!f || !oc_gguf_metadata_get_u32(f, "glm5-next.trunk_block_count", &layers) ||
         layers != LAYERS || !oc_gguf_metadata_get_u32(f, "glm5-next.expert_count", &count) ||
         count != EXPERTS || !oc_gguf_metadata_get_u32(f, "glm5-next.expert_used_count", &top) ||
         top != ACTIVE))
        return false;
    int i = -1;
#define GET(dst, name, type, x, y, z)                                                              \
    do {                                                                                           \
        if (!bind_matrix(m, map, &(dst), i, name, type, x, y, z)) return false;                    \
    } while (0)
#define MAT(dst, name, type, x, y) GET(dst, name ".weight", type, x, y, 1)
#define VEC(dst, name, x) MAT(dst, name, 0, x, 1)
    MAT(m->embed, "token_embd", 8, WIDTH, VOCAB);
    MAT(m->head, "output", 8, WIDTH, VOCAB);
    VEC(m->norm, "output_norm", WIDTH);
    for (i = 0; i < LAYERS; ++i) {
        Layer *l = &m->layer[i];
#define HC(field, name)                                                                            \
    do {                                                                                           \
        MAT(l->field.fn, "hc_" name "_fn", 30, 4 * WIDTH, 24);                                     \
        VEC(l->field.base, "hc_" name "_base", 24);                                                \
        VEC(l->field.scale, "hc_" name "_scale", 3);                                               \
        VEC(l->field.norm, name "_norm", WIDTH);                                                   \
    } while (0)
        HC(attn, "attn");
        HC(ffn, "ffn");
#undef HC
        if (i % 4 != 3) {
            MAT(l->q, "kda_q", 12, WIDTH, LINEAR);
            MAT(l->k, "kda_k", 12, WIDTH, LINEAR);
            MAT(l->v, "kda_v", 8, WIDTH, LINEAR);
            GET(l->conv[0], "kda_q_conv.weight", 0, 4, 1, LINEAR);
            GET(l->conv[1], "kda_k_conv.weight", 0, 4, 1, LINEAR);
            GET(l->conv[2], "kda_v_conv.weight", 0, 4, 1, LINEAR);
            MAT(l->fa, "kda_f_a", 8, WIDTH, KEY);
            MAT(l->fb, "kda_f_b", 8, KEY, LINEAR);
            MAT(l->ga, "kda_g_a", 8, WIDTH, KEY);
            MAT(l->gb, "kda_g_b", 8, KEY, LINEAR);
            MAT(l->beta, "kda_beta", 8, WIDTH, HEADS);
            VEC(l->log_a, "kda_a_log", HEADS);
            VEC(l->dt, "kda_dt_bias", LINEAR);
            VEC(l->o_norm, "kda_o_norm", KEY);
            MAT(l->output, "kda_output", 8, LINEAR, WIDTH);
        } else {
            MAT(l->qa, "attn_q_a", 8, WIDTH, REDUCED);
            VEC(l->qnorm, "attn_q_a_norm", REDUCED);
            MAT(l->qb, "attn_q_b", 8, REDUCED, HEADS * 256);
            MAT(l->kv, "attn_kv_a_mqa", 8, WIDTH, RANK);
            VEC(l->kvnorm, "attn_kv_a_norm", RANK);
            GET(l->kb, "attn_k_b.weight", 8, 256, RANK, HEADS);
            GET(l->vb, "attn_v_b.weight", 8, RANK, 256, HEADS);
            MAT(l->output, "attn_output", 8, HEADS * 256, WIDTH);
            MAT(l->iq, "indexer.attn_q_b", 30, REDUCED, 32 * KEY);
            MAT(l->ik, "indexer.attn_k", 30, WIDTH, KEY);
            VEC(l->inorm, "indexer.k_norm", KEY);
            GET(l->ibias, "indexer.k_norm.bias", 0, KEY, 1, 1);
            MAT(l->mix, "indexer.proj", 30, WIDTH, 32);
            MAT(l->position, "indexer.pool_ape", 30, KEY, POOL);
            MAT(l->pool_gate, "indexer.pool_gate", 30, WIDTH, KEY);
        }
        if (i < 3) {
            MAT(l->gate, "ffn_gate", 8, WIDTH, FF);
            MAT(l->up, "ffn_up", 8, WIDTH, FF);
            MAT(l->down, "ffn_down", 8, FF, WIDTH);
        } else {
            MAT(l->gate, "ffn_gate_shexp", 8, WIDTH, MIDDLE);
            MAT(l->up, "ffn_up_shexp", 8, WIDTH, MIDDLE);
            MAT(l->down, "ffn_down_shexp", 8, MIDDLE, WIDTH);
            MAT(l->router, "ffn_gate_inp", 0, WIDTH, EXPERTS);
            GET(l->bias, "exp_probs_b.bias", 0, EXPERTS, 1, 1);
            GET(l->gates, "ffn_gate_exps.weight", 16, WIDTH, MIDDLE, EXPERTS);
            GET(l->ups, "ffn_up_exps.weight", 16, WIDTH, MIDDLE, EXPERTS);
            GET(l->downs, "ffn_down_exps.weight", 10, MIDDLE, WIDTH, EXPERTS);
        }
    }
#undef VEC
#undef MAT
#undef GET
    return true;
}

static const float *values(const Matrix *w)
{
    return (const float *)w->data;
}
static float dot(const float *a, const float *b, int n)
{
    float sum = 0;
#pragma omp simd reduction(+ : sum)
    for (int i = 0; i < n; i++)
        sum += a[i] * b[i];
    return sum;
}

static void rms(float *x, int n, const float *scale)
{
    float inv = 1.0f / sqrtf(dot(x, x, n) / n + 1e-5f);
    for (int j = 0; j < n; j++)
        x[j] *= inv * scale[j];
}

static bool row(const Matrix *v, size_t i, float *out)
{
    return oc_quant_dequant_row(oc_quant_type_from_ggml_id(v->type), v->data + i * v->stride,
                                v->stride, out, v->cols) == OC_OK;
}

static bool project(OcGlm *m, const Matrix *v, const float *input, float *output)
{
#ifdef OC_APEX_CUDA
    return apex_project(m->device, v, input, output);
#else
    (void)m;
    int failed = 0;
#pragma omp parallel for schedule(static) reduction(| : failed) if (v->rows >= 64)
    for (int i = 0; i < v->rows * v->groups; i++) {
        float coeff[STREAMS * WIDTH];
        if (!row(v, i, coeff)) {
            failed = 1;
            continue;
        }
        output[i] = dot(coeff, input + (i / v->rows) * v->cols, v->cols);
    }
    return !failed;
#endif
}

#define MV(matrix, x, y)                                                                           \
    do {                                                                                           \
        if (!project(m, &(matrix), (x), (y))) return false;                                        \
    } while (0)

static bool collapse(OcGlm *m, Connector *hc)
{
    Workspace *w = &m->w;
    float a[24], pre[4], energy = 0;
    for (int i = 0; i < 4; i++)
        energy += dot(w->stream[i], w->stream[i], WIDTH);
    float inv = 1.0f / sqrtf(energy / (4 * WIDTH) + 1e-5f);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < WIDTH; j++)
            w->head[i * WIDTH + j] = w->stream[i][j] * inv;
    MV(hc->fn, w->head, a);
    const float *s = values(&hc->scale), *base = values(&hc->base);
    for (int i = 0; i < 4; i++) {
        pre[i] = apex_sigmoid(s[0] * a[i] + base[i]) + 1e-6f;
        w->post[i] = 2 * apex_sigmoid(s[1] * a[4 + i] + base[4 + i]);
        for (int j = 0; j < 4; j++) {
            int k = 8 + 4 * i + j;
            w->combine[i][j] = s[2] * a[k] + base[k];
        }
    }
    apex_balance(w->combine);
    for (int j = 0; j < WIDTH; j++) {
        float v = 0;
        for (int i = 0; i < 4; i++)
            v += pre[i] * w->stream[i][j];
        w->input[j] = v;
    }
    rms(w->input, WIDTH, values(&hc->norm));
    return true;
}

static void expand(Workspace *w)
{
    for (int j = 0; j < WIDTH; j++) {
        float old[4];
        for (int i = 0; i < 4; i++)
            old[i] = w->stream[i][j];
        for (int i = 0; i < 4; i++) {
            float v = w->post[i] * w->result[j];
            for (int k = 0; k < 4; k++)
                v += w->combine[k][i] * old[k];
            w->stream[i][j] = v;
        }
    }
}

static void convolve(float *x, float history[3][LINEAR], const float *kernel, int pos)
{
    for (int j = 0; j < LINEAR; j++) {
        float raw = x[j], y = kernel[4 * j + 3] * raw;
        for (int r = 0; r < 3; r++)
            y += kernel[4 * j + r] * history[(pos + r) % 3][j];
        history[pos % 3][j] = raw;
        x[j] = y * apex_sigmoid(y);
    }
}

#ifndef OC_APEX_CUDA
static void recurrence(float *memory, const float *q, const float *k, float *v, const float *decay,
                       const float *beta)
{
#pragma omp parallel for schedule(static)
    for (int h = 0; h < HEADS; h++) {
        float residual[KEY] = {0}, out[KEY] = {0};
        int b = h * KEY;
        for (int i = 0; i < KEY; i++) {
            float *s = memory + (b + i) * KEY;
            for (int j = 0; j < KEY; j++) {
                s[j] *= decay[b + i];
                residual[j] += s[j] * k[b + i];
            }
        }
        for (int j = 0; j < KEY; j++)
            residual[j] = beta[h] * (v[b + j] - residual[j]);
        for (int i = 0; i < KEY; i++) {
            float *s = memory + (b + i) * KEY;
            for (int j = 0; j < KEY; j++) {
                s[j] += k[b + i] * residual[j];
                out[j] += q[b + i] * s[j];
            }
        }
        memcpy(v + b, out, sizeof out);
    }
}
#endif

static bool linear(OcGlm *m, int i, int pos)
{
    Layer *l = &m->layer[i];
    Workspace *w = &m->w;
    MV(l->q, w->input, w->q);
    MV(l->k, w->input, w->k);
    MV(l->v, w->input, w->v);
    convolve(w->q, l->history[0], values(&l->conv[0]), pos);
    convolve(w->k, l->history[1], values(&l->conv[1]), pos);
    convolve(w->v, l->history[2], values(&l->conv[2]), pos);
    MV(l->fa, w->input, w->low);
    MV(l->fb, w->low, w->decay);
    MV(l->ga, w->input, w->low);
    MV(l->gb, w->low, w->z);
    MV(l->beta, w->input, w->beta);
    for (int h = 0; h < HEADS; h++) {
        int b = h * KEY;
        float qn = 1 / sqrtf(KEY * (dot(w->q + b, w->q + b, KEY) + 1e-6f));
        float kn = 1 / sqrtf(dot(w->k + b, w->k + b, KEY) + 1e-6f);
        float rate = expf(values(&l->log_a)[h]);
        w->beta[h] = apex_sigmoid(w->beta[h]);
        for (int j = b; j < b + KEY; j++) {
            w->q[j] *= qn;
            w->k[j] *= kn;
            w->decay[j] = expf(-5 * apex_sigmoid(rate * (w->decay[j] + values(&l->dt)[j])));
        }
    }
#ifdef OC_APEX_CUDA
    if (!apex_recur(m->device, i, pos, w->q, w->k, w->v, w->decay, w->beta, w->v)) return false;
#else
    recurrence(l->memory, w->q, w->k, w->v, w->decay, w->beta);
#endif
    for (int h = 0; h < HEADS; h++)
        rms(w->v + h * KEY, KEY, values(&l->o_norm));
    for (int j = 0; j < LINEAR; j++)
        w->v[j] *= apex_sigmoid(w->z[j]);
    MV(l->output, w->v, w->result);
    return true;
}

static bool index_token(OcGlm *m, Layer *l, int pos)
{
    Workspace *w = &m->w;
    int r = pos % POOL;
    float *key = l->keys[r], *weights = l->gates_history[r], ape[KEY];
    MV(l->ik, w->input, key);
    MV(l->pool_gate, w->input, weights);
    if (!row(&l->position, r, ape)) return false;
    float mean = 0;
    for (int j = 0; j < KEY; j++)
        mean += key[j] / KEY;
    for (int j = 0; j < KEY; j++)
        key[j] -= mean;
    float inv = 1 / sqrtf(dot(key, key, KEY) / KEY + 1e-6f);
    for (int j = 0; j < KEY; j++) {
        key[j] = key[j] * inv * values(&l->inorm)[j] + values(&l->ibias)[j];
        weights[j] += ape[j];
    }
    if (r == POOL - 1) {
        for (int j = 0; j < KEY; j++) {
            float peak = -FLT_MAX, num = 0, den = 0;
            for (int a = 0; a < POOL; a++)
                peak = fmaxf(peak, l->gates_history[a][j]);
            for (int a = 0; a < POOL; a++) {
                float p = expf(l->gates_history[a][j] - peak);
                num += p * l->keys[a][j];
                den += p;
            }
            l->pooled[(pos / POOL) * KEY + j] = num / den;
        }
    }
    if ((pos + 1) / POOL > WINDOW / POOL) {
        float mix[32];
        MV(l->iq, w->low, w->q);
        MV(l->mix, w->input, mix);
#pragma omp parallel for schedule(static)
        for (int g = 0; g < (pos + 1) / POOL; g++) {
            float score = 0;
            for (int h = 0; h < 32; h++)
                score += mix[h] * fmaxf(0, dot(w->q + h * KEY, l->pooled + g * KEY, KEY));
            w->score[g] = score / sqrtf(32 * KEY);
        }
    }
    return true;
}

static bool attention(OcGlm *m, int i, int pos)
{
    Layer *l = &m->layer[i];
    Workspace *w = &m->w;
    MV(l->qa, w->input, w->low);
    rms(w->low, REDUCED, values(&l->qnorm));
    if (l->pooled && !index_token(m, l, pos)) return false;
    int n = apex_select_keys(w->score, w->selected, pos + 1);
    MV(l->qb, w->low, w->head);
    MV(l->kb, w->head, w->query);
    MV(l->kv, w->input, w->low);
    rms(w->low, RANK, values(&l->kvnorm));
#ifdef OC_APEX_CUDA
    if (!apex_attend(m->device, i, pos, w->query, w->low, w->selected, n, w->weighted))
        return false;
#else
    memcpy(l->memory + pos * RANK, w->low, RANK * sizeof(float));
#pragma omp parallel for schedule(static)
    for (int h = 0; h < HEADS; h++) {
        float score[WINDOW + POOL], peak = -FLT_MAX, sum = 0;
        float *out = w->weighted + h * RANK;
        memset(out, 0, RANK * sizeof(float));
        for (int j = 0; j < n; j++) {
            score[j] = dot(w->query + h * RANK, l->memory + w->selected[j] * RANK, RANK) / 16;
            peak = fmaxf(peak, score[j]);
        }
        for (int j = 0; j < n; j++) {
            float a = expf(score[j] - peak);
            const float *v = l->memory + w->selected[j] * RANK;
            for (int k = 0; k < RANK; k++)
                out[k] += a * v[k];
            sum += a;
        }
        for (int k = 0; k < RANK; k++)
            out[k] /= sum;
    }
#endif
    MV(l->vb, w->weighted, w->head);
    MV(l->output, w->head, w->result);
    return true;
}

static bool mlp(OcGlm *m, Matrix gate, Matrix up, Matrix down, float *result)
{
    Workspace *w = &m->w;
    MV(gate, w->input, w->gate);
    MV(up, w->input, w->up);
    for (int j = 0; j < gate.rows; j++) {
        float x = fminf(10, w->gate[j]);
        w->gate[j] = x * apex_sigmoid(x) * fmaxf(-10, fminf(10, w->up[j]));
    }
    MV(down, w->gate, result);
    return true;
}

#ifndef OC_APEX_CUDA
static Matrix expert(Matrix a, int e)
{
    a.data = a.parts ? a.parts[e] : a.data + e * a.rows * a.stride;
    a.groups = 1;
    return a;
}
#endif

static bool feed_forward(OcGlm *m, int i)
{
    Layer *l = &m->layer[i];
    Workspace *w = &m->w;
    if (!mlp(m, l->gate, l->up, l->down, w->result)) return false;
    if (i < 3) return true;
    float logits[EXPERTS], weights[ACTIVE] = {0};
    int ids[ACTIVE] = {0};
    MV(l->router, w->input, logits);
    for (int j = 0; j < EXPERTS; j++)
        if (!isfinite(logits[j])) return false;
    apex_route(logits, values(&l->bias), ids, weights);
#ifdef OC_APEX_CUDA
    return apex_experts(m->device, i, &l->gates, &l->ups, &l->downs, w->input, ids, weights,
                        w->result, &m->stats->hits, &m->stats->misses);
#else
    for (int j = 0; j < ACTIVE; j++) {
        int id = ids[j];
        if (!mlp(m, expert(l->gates, id), expert(l->ups, id), expert(l->downs, id), w->output))
            return false;
        for (int k = 0; k < WIDTH; k++)
            w->result[k] += weights[j] * w->output[k];
    }
    return true;
#endif
}

static bool step(OcGlm *m, uint32_t token, int pos, bool need_logits)
{
    Workspace *w = &m->w;
    if (token >= VOCAB || !row(&m->embed, token, w->stream[0])) return false;
    for (int j = 1; j < 4; j++)
        memcpy(w->stream[j], w->stream[0], sizeof w->stream[j]);
    for (int i = 0; i < LAYERS; i++) {
        Layer *l = &m->layer[i];
        if (!collapse(m, &l->attn)) return false;
        if (!(i % 4 == 3 ? attention(m, i, pos) : linear(m, i, pos))) return false;
        expand(w);
        if (!collapse(m, &l->ffn) || !feed_forward(m, i)) return false;
        expand(w);
    }
    if (need_logits) {
        for (int j = 0; j < WIDTH; j++)
            w->input[j] =
                0.25f * (w->stream[0][j] + w->stream[1][j] + w->stream[2][j] + w->stream[3][j]);
        rms(w->input, WIDTH, values(&m->norm));
        MV(m->head, w->input, w->logits);
    }
    return true;
}

void oc_glm_close(OcGlm *m)
{
    if (!m) return;
#ifdef OC_APEX_CUDA
    apex_device_free(m->device);
#endif
    for (int i = 0; i < LAYERS; i++) {
        free(m->layer[i].memory);
        free(m->layer[i].pooled);
    }
    free(m);
}

OcError oc_glm_open(const OcGgufMmappedFile *map, ApexHf *hf, uint32_t ctx, bool inspect,
                    OcGlm **out)
{
    *out = NULL;
    if (!ctx || ctx > MAX_CTX) return OC_ERR_INVALID_ARG;
    OcGlm *m = calloc(1, sizeof *m);
    if (!m) return OC_ERR_OOM;
    m->ctx = (int)ctx;
    m->hf = hf;
    if (!bind_all(m, map)) {
        oc_glm_close(m);
        return OC_ERR_MODEL;
    }
    size_t bytes = 0;
    for (int i = 0; i < m->count; i++) {
        Matrix *v = m->resident[i];
        bytes += v->stride * v->rows * v->groups;
    }
    fprintf(stderr, "apex: %d layers, 34 KDA, 11 MLA, top %d/%d, ctx %u, dense matrices %.2f GiB\n",
            LAYERS, ACTIVE, EXPERTS, ctx, (double)bytes / 1073741824);
    if (inspect) {
        oc_glm_close(m);
        return OC_OK;
    }
    for (int i = 0; i < LAYERS; i++) {
        Layer *l = &m->layer[i];
        bool sparse = i % 4 == 3;
        if (sparse && ctx > WINDOW + POOL - 1) {
            l->pooled = calloc((size_t)(ctx / POOL) * KEY, sizeof(float));
            if (!l->pooled) {
                oc_glm_close(m);
                return OC_ERR_OOM;
            }
        }
#ifndef OC_APEX_CUDA
        l->memory = calloc(sparse ? (size_t)ctx * RANK : LINEAR * KEY, sizeof(float));
        if (!l->memory) {
            oc_glm_close(m);
            return OC_ERR_OOM;
        }
#endif
    }
#ifdef OC_APEX_CUDA
    m->device = apex_device_new(m->resident, m->count, m->ctx);
    if (!m->device) {
        oc_glm_close(m);
        return OC_ERR_BACKEND;
    }
#endif
    *out = m;
    return OC_OK;
}

static int sample(float *logits, float temperature, unsigned *seed)
{
    int best = 0;
    /* The checkpoint pads its output matrix beyond the last tokenizer ID. */
    const int valid = 154856;
    for (int i = 0; i < valid; i++) {
        if (!isfinite(logits[i])) return -1;
        if (logits[i] > logits[best]) best = i;
    }
    if (!temperature) return best;
    float maximum = logits[best];
    double sum = 0;
    for (int i = 0; i < valid; i++)
        sum += (logits[i] = expf((logits[i] - maximum) / temperature));
    double draw = sum * rand_r(seed) / ((double)RAND_MAX + 1);
    for (int i = 0; i < valid; i++)
        if ((draw -= logits[i]) < 0) return i;
    return best;
}

OcError oc_glm_generate(OcGlm *m, const uint32_t *ids, size_t count, uint32_t limit,
                        float temperature, OcGlmEmit emit, void *user, OcGlmStats *st)
{
    if (!m || !ids || !emit || !st || !count || count > (size_t)m->ctx || !limit ||
        limit > m->ctx - count || !isfinite(temperature) || temperature < 0)
        return OC_ERR_INVALID_ARG;
    *st = (OcGlmStats){0};
    m->stats = st;
    for (int i = 0; i < LAYERS; i++)
        if (i % 4 != 3) {
            memset(m->layer[i].history, 0, sizeof m->layer[i].history);
#ifndef OC_APEX_CUDA
            memset(m->layer[i].memory, 0, LINEAR * KEY * sizeof(float));
#endif
        }
    double start = now(), first = start;
    unsigned seed = (unsigned)(start * 1e6);
    for (size_t i = 0; i < count; i++)
        if (!step(m, ids[i], (int)i, i + 1 == count)) return OC_ERR_BACKEND;
    for (uint32_t i = 0; i < limit; i++) {
        int token = sample(m->w.logits, temperature, &seed);
        if (token < 0) return OC_ERR_MODEL;
        if (i == 0) first = now();
        ++st->generated;
        if (token == 154820 || token == 154827 || token == 154829) {
            st->stopped = true;
            break;
        }
        if (!emit((uint32_t)token, user)) return OC_ERR_IO;
        if (i + 1 < limit && !step(m, (uint32_t)token, (int)count + i, true)) return OC_ERR_BACKEND;
    }
    st->prefill_sec = first - start;
    st->decode_sec = now() - first;
    return OC_OK;
}
