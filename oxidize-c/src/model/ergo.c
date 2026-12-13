/*
 * ergo.c — Amazon Ergo forward pass over native EXL3 checkpoints.
 * See ergo.h for the architecture and the checkpoint layouts.
 */
#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif

#include "oxidize/ergo.h"

#include "oxidize/arena.h"
#include "oxidize/exl3.h"
#include "oxidize/flash_attention.h"
#include "oxidize/gguf.h"
#include "oxidize/json.h"
#include "oxidize/log.h"
#include "oxidize/matvec.h"
#include "oxidize/parallel.h"
#include "oxidize/safetensors.h"
#include "oxidize/util/file.h"
#include "oxidize/util/mmap.h"

#include <dirent.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { DT_F32 = 0, DT_BF16 = 1, DT_F16 = 2, DT_BAD = -1 };
enum { P_UP_T = 0, P_UP_SUH, P_UP_SVH, P_DN_T, P_DN_SUH, P_DN_SVH, N_EXPERT_PARTS };

/* ─── scalar helpers ────────────────────────────────────────────────────── */

static int dtype_of(const char *s)
{
    if (!strcmp(s, "F32")) return DT_F32;
    if (!strcmp(s, "BF16")) return DT_BF16;
    if (!strcmp(s, "F16")) return DT_F16;
    return DT_BAD;
}

static size_t dtype_size(int dt) { return dt == DT_F32 ? 4 : 2; }

static float bf16_to_f32(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* n little-endian elements of dtype dt to f32. */
static void to_f32(const uint8_t *src, int dt, size_t n, float *out)
{
    if (dt == DT_F32) { memcpy(out, src, n * 4); return; }
    for (size_t i = 0; i < n; ++i) {
        uint16_t b = (uint16_t)(src[2 * i] | (uint16_t)src[2 * i + 1] << 8);
        out[i] = dt == DT_BF16 ? bf16_to_f32(b) : oc_f16_to_f32_bits(b);
    }
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ─── config ────────────────────────────────────────────────────────────── */

static bool num(const OcJson *o, const char *key, double *out)
{
    const OcJson *v = oc_json_get(o, key);
    if (!v || v->type != OC_JSON_NUMBER) return false;
    *out = v->number;
    return true;
}

static bool u32_field(const OcJson *o, const char *key, uint32_t def, uint32_t *out)
{
    double d;
    *out = def;
    if (!num(o, key, &d)) return true;   /* absent or null: default */
    if (!(d >= 0) || d > 4294967295.0 || d != floor(d)) return false;
    *out = (uint32_t)d;
    return true;
}

OcError oc_ergo_config_parse(const char *json, size_t len, OcErgoConfig *out)
{
    if (!json || !out) return OC_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    OcArena *arena = oc_arena_new(1 << 16);
    if (!arena) return OC_ERR_OOM;
    OcJson *root = NULL;
    OcError e = oc_json_parse(json, len, arena, &root);
    if (e == OC_OK && (!root || root->type != OC_JSON_OBJECT)) e = OC_ERR_FORMAT;
    if (e != OC_OK) { oc_arena_free(arena); return e; }

    OcErgoConfig c = {0};
    double d;
    /* Defaults follow the reference ErgoConfig. */
    bool ok = u32_field(root, "vocab_size", 262144, &c.vocab_size) &&
              u32_field(root, "hidden_size", 2048, &c.hidden_size) &&
              u32_field(root, "num_hidden_layers", 16, &c.n_layers) &&
              u32_field(root, "num_attention_heads", 16, &c.n_heads) &&
              u32_field(root, "num_key_value_heads", 16, &c.n_kv_heads) &&
              u32_field(root, "head_dim", 128, &c.head_dim) &&
              u32_field(root, "max_position_embeddings", 16384, &c.max_positions) &&
              u32_field(root, "global_attention_every_n_layers", 4, &c.global_every) &&
              u32_field(root, "local_attention_window", 512, &c.local_window) &&
              u32_field(root, "intermediate_size", 5504, &c.intermediate_size) &&
              u32_field(root, "num_experts", 0, &c.n_experts) &&
              u32_field(root, "num_experts_per_tok", 8, &c.top_k) &&
              u32_field(root, "num_dense_blocks", 1, &c.n_dense_blocks) &&
              u32_field(root, "first_dense_intermediate_size", 0, &c.first_dense_intermediate) &&
              u32_field(root, "moe_intermediate_size", 0, &c.moe_intermediate) &&
              u32_field(root, "shared_intermediate_size", 0, &c.shared_intermediate);
    c.rope_theta = num(root, "rope_theta", &d) ? (float)d : 1e6f;
    c.rms_eps = num(root, "rms_norm_eps", &d) ? (float)d : 1e-12f;
    c.global_scale = num(root, "global_attention_scale", &d) ? (float)d : 1.0f;
    c.routed_scale = num(root, "moe_routed_scaling_factor", &d) ? (float)d : 1.0f;

    c.codebook = 2;   /* mul1 */
    const OcJson *q = oc_json_get(root, "quantization_config");
    const OcJson *cb = q && q->type == OC_JSON_OBJECT ? oc_json_get(q, "codebook") : NULL;
    if (cb && cb->type == OC_JSON_STRING) {
        if (!strcmp(cb->string, "3inst")) c.codebook = 0;
        else if (!strcmp(cb->string, "mcg")) c.codebook = 1;
        else if (strcmp(cb->string, "mul1")) ok = false;
    }

    const OcJson *eos = oc_json_get(root, "eos_token_id");
    if (eos && eos->type == OC_JSON_NUMBER) {
        ok = ok && u32_field(root, "eos_token_id", 0, &c.eos[0]);
        c.n_eos = 1;
    } else if (eos && eos->type == OC_JSON_ARRAY) {
        for (const OcJson *it = eos->child; it; it = it->next) {
            if (it->type != OC_JSON_NUMBER || !(it->number >= 0 && it->number < 4294967296.0) ||
                floor(it->number) != it->number || c.n_eos >= OC_ERGO_MAX_EOS) {
                ok = false;
                break;
            }
            c.eos[c.n_eos++] = (uint32_t)it->number;
        }
    }
    oc_arena_free(arena);

    bool moe = c.n_experts > 0;
    if (!ok || !c.vocab_size || !c.hidden_size || !c.n_layers || c.n_layers > 4096 ||
        !c.n_heads || !c.n_kv_heads || c.n_heads % c.n_kv_heads || !c.head_dim ||
        (c.head_dim & 1) || !c.global_every || !c.local_window ||
        !(c.rope_theta > 0) || !(c.rms_eps >= 0) || !isfinite(c.global_scale) ||
        !isfinite(c.routed_scale) ||
        (moe && (!c.top_k || c.top_k > c.n_experts || c.n_dense_blocks > c.n_layers ||
                 !c.moe_intermediate || !c.shared_intermediate ||
                 (c.n_dense_blocks && !c.first_dense_intermediate))) ||
        (!moe && !c.intermediate_size))
        return OC_ERR_MODEL;
    /* Bound batched scratch dimensions before forming size_t products. */
    const uint64_t heads = (uint64_t)c.n_heads + 2ull * c.n_kv_heads;
    const size_t batch_limit = SIZE_MAX / sizeof(float) / OC_ERGO_MAX_BATCH;
    if (heads > batch_limit / c.head_dim ||
        c.hidden_size > batch_limit / OC_ERGO_MAX_TAPS ||
        c.n_experts > batch_limit || c.top_k > batch_limit / 4 ||
        c.intermediate_size > batch_limit / 2 || c.moe_intermediate > batch_limit ||
        c.shared_intermediate > batch_limit || c.first_dense_intermediate > batch_limit)
        return OC_ERR_MODEL;
    *out = c;
    return OC_OK;
}

bool oc_ergo_layer_is_local(const OcErgoConfig *c, uint32_t layer)
{
    return c && c->global_every && (layer + 1) % c->global_every != 0;
}

/* ─── KV sizing ─────────────────────────────────────────────────────────── */

float oc_ergo_swa_ratio(uint32_t context_length)
{
    if (context_length < 8192) return 0.8f;
    float r = 4096.0f / (float)context_length;
    if (r < 0.03f) r = 0.03f;
    return r > 0.8f ? 0.8f : r;
}

void oc_ergo_kv_plan(const OcErgoConfig *c, uint32_t context_length, uint32_t n_seqs,
                     uint32_t elem_bytes, OcErgoKvPlan *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!c) return;
    for (uint32_t l = 0; l < c->n_layers; ++l) {
        if (oc_ergo_layer_is_local(c, l)) out->n_local++; else out->n_global++;
    }
    uint64_t slack = (uint64_t)c->local_window + 2ull * OC_ERGO_MAX_BATCH;
    uint32_t win = slack < context_length ? (uint32_t)slack : context_length;
    out->row_bytes = 2ull * c->n_kv_heads * c->head_dim * elem_bytes;
    out->global_tokens = (uint64_t)context_length * n_seqs;
    out->local_tokens = (uint64_t)win * n_seqs;
    out->global_bytes = out->row_bytes * out->n_global * out->global_tokens;
    out->local_bytes = out->row_bytes * out->n_local * out->local_tokens;
    out->total_bytes = out->global_bytes + out->local_bytes;
    out->uniform_bytes = out->row_bytes * c->n_layers * out->global_tokens;
}

/* ─── fused kernels ─────────────────────────────────────────────────────── */

void oc_ergo_relu2_inplace(float *x, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        float r = x[i] > 0.0f ? x[i] : 0.0f;
        x[i] = r * r;
    }
}

void oc_ergo_residual_coefficients(const float *scale, size_t h, float *branch,
                                   float *residual)
{
    for (size_t i = 0; i < h; ++i) {
        double s = scale[i], sig = 1.0 / (1.0 + exp(-s));
        branch[i] = (float)sig;
        /* sqrt(1 - sig^2) loses every digit once sig rounds to 1. */
        residual[i] = (float)(s < 1.0 ? sqrt(1.0 - sig * sig)
                                      : sig * sqrt(2.0 * exp(-s) + exp(-2.0 * s)));
    }
}

static float inv_rms(const float *x, size_t n, float eps)
{
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    return (float)(1.0 / sqrt(ss / (double)n + (double)eps));
}

void oc_ergo_norm_residual_norm(const float *branch, const float *res,
                                const float *branch_w, const float *bc, const float *rc,
                                const float *next_w, float eps, size_t h,
                                float *res_out, float *next_in)
{
    float ib = inv_rms(branch, h, eps);
    double ss = 0.0;
    for (size_t i = 0; i < h; ++i) {
        float r = bc[i] * (branch[i] * ib * branch_w[i]) + rc[i] * res[i];
        res_out[i] = r;
        ss += (double)r * (double)r;
    }
    float ir = (float)(1.0 / sqrt(ss / (double)h + (double)eps));
    for (size_t i = 0; i < h; ++i) next_in[i] = res_out[i] * ir * next_w[i];
}

void oc_ergo_rmsnorm_scale_weighted_add(const float *y, const float *scale, float weight,
                                        float eps, size_t h, float *acc)
{
    float f = inv_rms(y, h, eps) * weight;
    for (size_t i = 0; i < h; ++i) acc[i] += y[i] * scale[i] * f;
}

void oc_ergo_route(const float *logits, const float *bias, uint32_t n_experts,
                   uint32_t top_k, float routed_scale, uint32_t *ids, float *weights)
{
    double sum = 0.0;
    for (uint32_t k = 0; k < top_k; ++k) {
        uint32_t best = UINT32_MAX;
        float best_v = 0.0f, best_s = 0.0f;
        for (uint32_t e = 0; e < n_experts; ++e) {
            bool taken = false;
            for (uint32_t j = 0; j < k && !taken; ++j) taken = ids[j] == e;
            if (taken) continue;
            float s = 1.0f / (1.0f + expf(-logits[e]));
            float v = s + (bias ? bias[e] : 0.0f);
            if (best == UINT32_MAX || v > best_v) { best = e; best_v = v; best_s = s; }
        }
        ids[k] = best;
        weights[k] = best_s;
        sum += best_s;
    }
    for (uint32_t k = 0; k < top_k; ++k)
        weights[k] = (float)((double)weights[k] / (sum + 1e-20)) * routed_scale;
}

/* ─── weights ───────────────────────────────────────────────────────────── */

typedef struct Lin {
    size_t         in, out;
    bool           quant;
    OcExl3Matrix   q;       /* q.suh / q.svh are owned f32 copies      */
    const uint8_t *dense;   /* [out][in], little-endian elements of dt */
    int            dt;
} Lin;

typedef struct Rows {
    const uint8_t *data;
    int            dt;
    size_t         rows, cols;
} Rows;

typedef struct ErgoLayer {
    bool   local, moe;
    float *attn_norm, *ffn_norm, *q_norm, *k_norm, *post_attn_norm, *post_ffn_norm;
    float *attn_bc, *attn_rc, *ffn_bc, *ffn_rc;
    Lin    wqkv, wo;
    Lin    up, down;              /* dense FFN; `up` is up_gate when gated */
    bool   gated;
    float *gate_kernel;           /* [n_experts][hidden] */
    float *router_bias;
    Rows   expert_norm;           /* [n_experts][hidden] */
    Lin    shared_up, shared_down;
    float *shared_norm;
    unsigned up_bits2, dn_bits2, codebook;
    size_t   part_off[N_EXPERT_PARTS], part_bytes[N_EXPERT_PARTS];
} ErgoLayer;

struct OcErgoModel {
    OcErgoConfig       cfg;
    OcSafetensorsFile *files;
    char             **paths;
    size_t             n_files;
    bool               have_patch;   /* files[0] */
    Rows               tok_embd;
    float             *final_norm;
    Lin                output;
    ErgoLayer         *layers;
    OcExpertTier      *tier;
    uint32_t           cache_update_max;
    float             *rope_freq;    /* head_dim / 2 */
    void             **owned;
    size_t             n_owned, cap_owned;
    size_t             max_dim;      /* widest linear input */
};

static void *own(OcErgoModel *m, size_t bytes)
{
    if (m->n_owned == m->cap_owned) {
        size_t cap = m->cap_owned ? m->cap_owned * 2 : 256;
        void **n = realloc(m->owned, cap * sizeof(*n));
        if (!n) return NULL;
        m->owned = n;
        m->cap_owned = cap;
    }
    void *p = malloc(bytes ? bytes : 1);
    if (p) m->owned[m->n_owned++] = p;
    return p;
}

typedef struct Found {
    const OcSafetensorsTensor *t;
    const uint8_t             *data;
    size_t                     file;
} Found;

static bool find_in(const OcErgoModel *m, size_t file, const char *name, Found *out)
{
    const OcSafetensorsTensor *t = NULL;
    const void *data = NULL;
    if (oc_safetensors_get_tensor(&m->files[file], name, &t) != OC_OK || !t) return false;
    if (oc_safetensors_get_tensor_data(&m->files[file], t, &data) != OC_OK) return false;
    *out = (Found){t, data, file};
    return true;
}

/* The hint is a fast path, not a constraint on checkpoint layout. */
static bool find_base(const OcErgoModel *m, long hint, const char *name, Found *out)
{
    if (hint >= 0 && find_in(m, (size_t)hint, name, out)) return true;
    for (size_t f = m->have_patch ? 1 : 0; f < m->n_files; ++f)
        if ((long)f != hint && find_in(m, f, name, out)) return true;
    return false;
}

static bool find(const OcErgoModel *m, long hint, const char *name, Found *out)
{
    return (m->have_patch && find_in(m, 0, name, out)) ||
           find_base(m, hint, name, out);
}

static uint64_t n_elems(const OcSafetensorsTensor *t)
{
    uint64_t n = 1;
    for (uint32_t i = 0; i < t->n_dims; ++i) {
        if (t->shape[i] && n > UINT64_MAX / t->shape[i]) return 0;
        n *= t->shape[i];
    }
    return n;
}

static OcError missing(const char *name)
{
    oc_log(OC_LOG_ERROR, "ergo: missing or malformed tensor %s", name);
    return OC_ERR_MODEL;
}

/* Owned f32 copy of a float tensor with exactly `count` elements. */
static OcError vec(OcErgoModel *m, long hint, const char *name, size_t count, float **out)
{
    Found f;
    if (!find(m, hint, name, &f)) return missing(name);
    int dt = dtype_of(f.t->dtype);
    if (dt == DT_BAD || count > SIZE_MAX / sizeof(float) ||
        n_elems(f.t) != count || f.t->data_length != count * dtype_size(dt))
        return missing(name);
    float *v = own(m, count * sizeof(float));
    if (!v) return OC_ERR_OOM;
    to_f32(f.data, dt, count, v);
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(v[i])) return missing(name);
    *out = v;
    return OC_OK;
}

static OcError rows_load(OcErgoModel *m, long hint, const char *name, size_t rows,
                         size_t cols, Rows *out)
{
    Found f;
    if (!find(m, hint, name, &f)) return missing(name);
    int dt = dtype_of(f.t->dtype);
    if (dt == DT_BAD || !cols || rows > SIZE_MAX / dtype_size(dt) / cols ||
        f.t->n_dims != 2 || f.t->shape[0] != rows || f.t->shape[1] != cols ||
        f.t->data_length != (uint64_t)rows * cols * dtype_size(dt))
        return missing(name);
    *out = (Rows){f.data, dt, rows, cols};
    return OC_OK;
}

static void rows_get(const Rows *r, size_t row, float *out)
{
    to_f32(r->data + row * r->cols * dtype_size(r->dt), r->dt, r->cols, out);
}

/* EXL3 scale vector (F16) as owned f32. */
static OcError exl3_scale(OcErgoModel *m, const Found *f, size_t count, const float **out)
{
    if (count > SIZE_MAX / sizeof(float) || strcmp(f->t->dtype, "F16") ||
        n_elems(f->t) != count || f->t->data_length != count * 2)
        return OC_ERR_FORMAT;
    float *v = own(m, count * sizeof(float));
    if (!v) return OC_ERR_OOM;
    to_f32(f->data, DT_F16, count, v);
    *out = v;
    return OC_OK;
}

/* bits_twice of a trellis tensor [in/16][out/16][16 * bits], 0 if malformed. */
static unsigned trellis_bits2(const OcSafetensorsTensor *t, size_t in, size_t out)
{
    if (strcmp(t->dtype, "I16") || t->n_dims != 3 || in % 16 || out % 16 ||
        t->shape[0] != in / 16 || t->shape[1] != out / 16 ||
        !t->shape[0] || !t->shape[1] || !t->shape[2] || t->shape[2] % 8 || t->shape[2] > 128 ||
        t->shape[0] > SIZE_MAX / 2 / t->shape[1] / t->shape[2] ||
        t->data_length != t->shape[0] * t->shape[1] * t->shape[2] * 2)
        return 0;
    return (unsigned)(t->shape[2] / 8);
}

/* A linear layer under `key`: key.trellis (EXL3), key.weight ([out][in]) or
 * a bare key ([in][out]). A patch file overrides the checkpoint whichever
 * form it uses. */
static OcError lin_load(OcErgoModel *m, long hint, const char *key, size_t in, size_t out,
                        Lin *lin)
{
    char name[OC_SAFETENSORS_NAME_LEN];
    *lin = (Lin){.in = in, .out = out};
    if (in > m->max_dim) m->max_dim = in;
    for (int pass = m->have_patch ? 0 : 1; pass < 2; ++pass) {
        Found f, s;
#define PROBE(suffix, dst) \
    (snprintf(name, sizeof(name), "%s%s", key, suffix) < (int)sizeof(name) && \
     (pass == 0 ? find_in(m, 0, name, dst) \
                : find_base(m, hint, name, dst)))
        if (PROBE(".trellis", &f)) {
            unsigned b2 = trellis_bits2(f.t, in, out);
            if (!b2) return missing(name);
            OcExl3Matrix *q = &lin->q;
            *q = (OcExl3Matrix){.input_dim = in, .output_dim = out, .packed = f.data,
                                .packed_size = (size_t)f.t->data_length, .bits_twice = b2,
                                .codebook = m->cfg.codebook};
            /* Resolve companion tensors independently, retaining patch precedence. */
#define COMPANION(suffix, dst) \
    (snprintf(name, sizeof(name), "%s%s", key, suffix) < (int)sizeof(name) && \
     find(m, hint, name, dst))
            bool mul1 = COMPANION(".mul1", &s);
            size_t mul1_file = mul1 ? s.file : SIZE_MAX;
            bool mcg = COMPANION(".mcg", &s);
            if (mul1 && mcg && (mul1_file == s.file || (mul1_file != 0 && s.file != 0) ||
                                !m->have_patch)) return missing(key);
            if (mul1 && (!mcg || mul1_file == 0)) q->codebook = 2;
            else if (mcg) q->codebook = 1;
            OcError e = COMPANION(".suh", &s) ? exl3_scale(m, &s, in, &q->suh) : OC_ERR_FORMAT;
            if (e == OC_OK) e = COMPANION(".svh", &s) ? exl3_scale(m, &s, out, &q->svh) : OC_ERR_FORMAT;
#undef COMPANION
            if (e == OC_OK) e = oc_exl3_validate(q);
            if (e != OC_OK) {
                oc_log(OC_LOG_ERROR, "ergo: %s: bad EXL3 matrix (%s)", key, oc_error_msg(e));
                return e == OC_ERR_OOM ? e : OC_ERR_MODEL;
            }
            lin->quant = true;
            return OC_OK;
        }
        bool plain = PROBE(".weight", &f);
        bool flipped = !plain && PROBE("", &f);
#undef PROBE
        if (!plain && !flipped) continue;
        int dt = dtype_of(f.t->dtype);
        size_t es = dt == DT_BAD ? 0 : dtype_size(dt);
        if (dt == DT_BAD || !out || in > SIZE_MAX / es / out ||
            f.t->n_dims != 2 || f.t->shape[0] != (plain ? out : in) ||
            f.t->shape[1] != (plain ? in : out) || f.t->data_length != (uint64_t)in * out * es)
            return missing(name);
        lin->dt = dt;
        lin->dense = f.data;
        /* Rows are read as 2- or 4-byte elements, so they must be aligned. */
        if (flipped || ((uintptr_t)f.data & (es - 1))) {
            uint8_t *copy = own(m, in * out * es);
            if (!copy) return OC_ERR_OOM;
            if (!flipped) memcpy(copy, f.data, in * out * es);
            else
                for (size_t o = 0; o < out; ++o)
                    for (size_t i = 0; i < in; ++i)
                        memcpy(copy + (o * in + i) * es, f.data + (i * out + o) * es, es);
            lin->dense = copy;
        }
        return OC_OK;
    }
    return missing(key);
}

static OcError lin_apply(const Lin *l, const float *in, size_t in_stride, float *out,
                         size_t out_stride, size_t batch, float *temp)
{
    if (l->quant) return oc_exl3_matmul(&l->q, in, in_stride, out, out_stride, batch);
    if (l->dt == DT_F32) {
        /* lin_load realigned any matrix whose elements were not aligned. */
        oc_matvec_f32_batch((const float *)(const void *)l->dense, l->out, l->in, in,
                            in_stride, out, out_stride, batch);
        return OC_OK;
    }
    oc_matvec_quantized_batch(l->dt == DT_BF16 ? OC_QUANT_BF16 : OC_QUANT_F16, l->dense,
                              l->out, l->in, l->in * 2, in, in_stride, out, out_stride,
                              batch, temp, NULL, 0);
    return OC_OK;
}

/* ─── loading ───────────────────────────────────────────────────────────── */

void oc_ergo_load_options_init(OcErgoLoadOptions *opt)
{
    if (!opt) return;
    memset(opt, 0, sizeof(*opt));
    oc_expert_tier_config_init(&opt->cache);
    opt->cache_update_max_tokens = 16;
}

static OcError read_config(const char *dir, OcErgoConfig *cfg, bool *is_ergo)
{
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/config.json", dir) >= (int)sizeof(path))
        return OC_ERR_INVALID_ARG;
    uint8_t *data = NULL;
    size_t len = 0;
    OcError e = oc_file_read_all(path, &data, &len);
    if (e != OC_OK) return e;
    if (is_ergo) {
        OcArena *arena = oc_arena_new(1 << 16);
        OcJson *root = NULL;
        *is_ergo = false;
        if (arena && oc_json_parse((const char *)data, len, arena, &root) == OC_OK && root &&
            root->type == OC_JSON_OBJECT) {
            const OcJson *mt = oc_json_get(root, "model_type");
            const OcJson *ar = oc_json_get(root, "architectures");
            if (mt && mt->type == OC_JSON_STRING && !strcmp(mt->string, "ergo")) *is_ergo = true;
            if (ar && ar->type == OC_JSON_ARRAY)
                for (const OcJson *it = ar->child; it; it = it->next)
                    if (it->type == OC_JSON_STRING && !strcmp(it->string, "ErgoForCausalLM"))
                        *is_ergo = true;
        }
        oc_arena_free(arena);
    }
    e = cfg ? oc_ergo_config_parse((const char *)data, len, cfg) : OC_OK;
    free(data);
    return e;
}

bool oc_ergo_dir_is_ergo(const char *dir)
{
    bool is = false;
    return dir && read_config(dir, NULL, &is) == OC_OK && is;
}

static int path_cmp(const void *a, const void *b)
{
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static OcError open_files(OcErgoModel *m, const char *dir, const char *patch)
{
    size_t cap = 0, n = 0;
    char **paths = NULL;
    DIR *d = opendir(dir);
    if (!d) return OC_ERR_IO;
    OcError e = OC_OK;
    for (struct dirent *ent; e == OC_OK && (ent = readdir(d));) {
        size_t len = strlen(ent->d_name);
        if (len < 13 || strcmp(ent->d_name + len - 12, ".safetensors")) continue;
        if (n == cap) {
            cap = cap ? cap * 2 : 128;
            char **np = realloc(paths, cap * sizeof(*np));
            if (!np) { e = OC_ERR_OOM; break; }
            paths = np;
        }
        size_t bytes = strlen(dir) + len + 2;
        paths[n] = malloc(bytes);
        if (!paths[n]) { e = OC_ERR_OOM; break; }
        snprintf(paths[n++], bytes, "%s/%s", dir, ent->d_name);
    }
    closedir(d);
    if (e == OC_OK && !n) e = OC_ERR_MODEL;
    if (e == OC_OK) {
        qsort(paths, n, sizeof(*paths), path_cmp);
        m->files = calloc(n + 1, sizeof(*m->files));
        m->paths = calloc(n + 1, sizeof(*m->paths));
        if (!m->files || !m->paths) e = OC_ERR_OOM;
    }
    if (e == OC_OK && patch) {
        size_t bytes = strlen(patch) + 1;
        m->paths[0] = malloc(bytes);
        if (!m->paths[0]) e = OC_ERR_OOM;
        else {
            memcpy(m->paths[0], patch, bytes);
            e = oc_safetensors_open(patch, &m->files[0]);
            if (e != OC_OK) oc_log(OC_LOG_ERROR, "ergo: cannot open patch file %s", patch);
            m->n_files = 1;
            m->have_patch = e == OC_OK;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (e == OC_OK) {
            e = oc_safetensors_open(paths[i], &m->files[m->n_files]);
            if (e != OC_OK) oc_log(OC_LOG_ERROR, "ergo: cannot open %s", paths[i]);
            else { m->paths[m->n_files++] = paths[i]; continue; }
        }
        free(paths[i]);
    }
    free(paths);
    return e;
}

/* Which expert tensor `rest` (the name after "layers.L.feed_forward.")
 * names: writes the expert id and part, or returns false. Accepts
 * "up_proj.E.part" and "experts.E.up_proj.part". marker is set for the
 * codebook tags, which carry no part. */
static bool expert_name(const char *rest, uint32_t *expert, int *part, int *marker)
{
    const char *proj, *leaf, *id;
    char *end = NULL;
    if (!strncmp(rest, "experts.", 8)) {
        id = rest + 8;
        unsigned long e = strtoul(id, &end, 10);
        if (end == id || *end != '.' || e > UINT32_MAX) return false;
        *expert = (uint32_t)e;
        proj = end + 1;
        leaf = strchr(proj, '.');
        if (!leaf) return false;
        leaf++;
    } else {
        proj = rest;
        id = strchr(rest, '.');
        if (!id) return false;
        id++;
        unsigned long e = strtoul(id, &end, 10);
        if (end == id || *end != '.' || e > UINT32_MAX) return false;
        *expert = (uint32_t)e;
        leaf = end + 1;
    }
    int base;
    if (!strncmp(proj, "up_proj.", 8)) base = P_UP_T;
    else if (!strncmp(proj, "down_proj.", 10)) base = P_DN_T;
    else return false;
    *marker = -1;
    if (!strcmp(leaf, "trellis")) *part = base;
    else if (!strcmp(leaf, "suh")) *part = base + 1;
    else if (!strcmp(leaf, "svh")) *part = base + 2;
    else if (!strcmp(leaf, "mul1")) { *part = -1; *marker = 2; }
    else if (!strcmp(leaf, "mcg")) { *part = -1; *marker = 1; }
    else return false;
    return true;
}

static OcError index_experts(OcErgoModel *m, uint32_t l, size_t file)
{
    const OcErgoConfig *c = &m->cfg;
    ErgoLayer *L = &m->layers[l];
    const OcSafetensorsFile *st = &m->files[file];
    size_t count = (size_t)c->n_experts * N_EXPERT_PARTS;
    OcTierPartLoc *locs = calloc(count, sizeof(*locs));
    if (!locs) return OC_ERR_OOM;
    char prefix[64];
    int plen = snprintf(prefix, sizeof(prefix), "layers.%u.feed_forward.", l);
    const size_t h = c->hidden_size, mi = c->moe_intermediate;
    const size_t want[N_EXPERT_PARTS] = {0, h, mi, 0, mi, h};
    OcError e = OC_OK;
    L->codebook = c->codebook;
    for (size_t i = 0; i < st->n_tensors && e == OC_OK; ++i) {
        const OcSafetensorsTensor *t = &st->tensors[i];
        uint32_t ex;
        int part, marker;
        if (strncmp(t->name, prefix, (size_t)plen) ||
            !expert_name(t->name + plen, &ex, &part, &marker))
            continue;
        if (ex >= c->n_experts) { e = OC_ERR_MODEL; break; }
        if (part < 0) { L->codebook = (unsigned)marker; continue; }
        unsigned b2 = 0;
        if (part == P_UP_T) b2 = trellis_bits2(t, h, mi);
        else if (part == P_DN_T) b2 = trellis_bits2(t, mi, h);
        else if (strcmp(t->dtype, "F16") || n_elems(t) != want[part] ||
                 t->data_length != want[part] * 2)
            e = OC_ERR_MODEL;
        if (part == P_UP_T || part == P_DN_T) {
            unsigned *slot = part == P_UP_T ? &L->up_bits2 : &L->dn_bits2;
            if (!b2 || (*slot && *slot != b2)) e = OC_ERR_MODEL;
            *slot = b2;
        }
        locs[(size_t)ex * N_EXPERT_PARTS + part] =
            (OcTierPartLoc){st->data_start + t->data_offset, t->data_length};
    }
    for (size_t i = 0; i < count && e == OC_OK; ++i)
        if (!locs[i].nbytes) e = OC_ERR_MODEL;
    if (e == OC_OK)
        e = oc_expert_tier_add_layer(m->tier, l, m->paths[file], c->n_experts,
                                     N_EXPERT_PARTS, locs);
    if (e != OC_OK)
        oc_log(OC_LOG_ERROR, "ergo: layer %u: incomplete or malformed routed experts in %s",
               l, m->paths[file]);
    free(locs);
    return e;
}

static OcError load_layer(OcErgoModel *m, uint32_t l)
{
    const OcErgoConfig *c = &m->cfg;
    ErgoLayer *L = &m->layers[l];
    const size_t h = c->hidden_size, hd = c->head_dim;
    char name[OC_SAFETENSORS_NAME_LEN];
    Found f;
    long hint = -1;

    snprintf(name, sizeof(name), "layers.%u.attention_norm.weight", l);
    for (size_t i = m->have_patch ? 1 : 0; i < m->n_files && hint < 0; ++i)
        if (find_in(m, i, name, &f)) hint = (long)i;
    if (hint < 0) return missing(name);

    L->local = oc_ergo_layer_is_local(c, l);
    L->moe = c->n_experts > 0 && l >= c->n_dense_blocks;
    L->gated = c->n_experts == 0;

    OcError e = OC_OK;
    float *scale = NULL;
#define NAME(suffix) (snprintf(name, sizeof(name), "layers.%u." suffix, l), name)
#define VEC(suffix, count, dst) \
    do { if (e == OC_OK) e = vec(m, hint, NAME(suffix), (count), (dst)); } while (0)
#define LIN(suffix, in, out, dst) \
    do { if (e == OC_OK) e = lin_load(m, hint, NAME(suffix), (in), (out), (dst)); } while (0)
#define BLEND(suffix, bc, rc) \
    do { \
        VEC(suffix, h, &scale); \
        if (e == OC_OK) { \
            *(bc) = own(m, h * sizeof(float)); \
            *(rc) = own(m, h * sizeof(float)); \
            if (!*(bc) || !*(rc)) e = OC_ERR_OOM; \
            else oc_ergo_residual_coefficients(scale, h, *(bc), *(rc)); \
        } \
    } while (0)

    VEC("attention_norm.weight", h, &L->attn_norm);
    VEC("ffn_norm.weight", h, &L->ffn_norm);
    VEC("attention.q_norm.weight", hd, &L->q_norm);
    VEC("attention.k_norm.weight", hd, &L->k_norm);
    VEC("post_attention_norm.weight", h, &L->post_attn_norm);
    VEC("post_ffn_norm.weight", h, &L->post_ffn_norm);
    BLEND("post_attention_residual.scale", &L->attn_bc, &L->attn_rc);
    BLEND("post_ffn_residual.scale", &L->ffn_bc, &L->ffn_rc);
    LIN("attention.wqkv", h, ((size_t)c->n_heads + 2 * (size_t)c->n_kv_heads) * hd, &L->wqkv);
    LIN("attention.wo", (size_t)c->n_heads * hd, h, &L->wo);

    if (!L->moe) {
        if (L->gated) {
            LIN("feed_forward.up_gate", h, 2 * (size_t)c->intermediate_size, &L->up);
            LIN("feed_forward.down", c->intermediate_size, h, &L->down);
        } else {
            LIN("feed_forward.up", h, c->first_dense_intermediate, &L->up);
            LIN("feed_forward.down", c->first_dense_intermediate, h, &L->down);
        }
    } else {
        /* The router is stored [hidden][n_experts]; keep it expert-major. */
        Rows gk = {0};
        if (e == OC_OK)
            e = rows_load(m, hint, NAME("feed_forward.gate_kernel"), h, c->n_experts, &gk);
        if (e == OC_OK && h > SIZE_MAX / sizeof(float) / c->n_experts)
            e = OC_ERR_MODEL;
        if (e == OC_OK) {
            float *row = malloc((size_t)c->n_experts * sizeof(float));
            L->gate_kernel = own(m, h * c->n_experts * sizeof(float));
            if (!row || !L->gate_kernel) e = OC_ERR_OOM;
            for (size_t i = 0; i < h && e == OC_OK; ++i) {
                rows_get(&gk, i, row);
                for (size_t x = 0; x < c->n_experts; ++x) {
                    if (!isfinite(row[x])) { e = missing(name); break; }
                    L->gate_kernel[x * h + i] = row[x];
                }
            }
            free(row);
        }
        VEC("feed_forward.router_bias", c->n_experts, &L->router_bias);
        if (e == OC_OK)
            e = rows_load(m, hint, NAME("feed_forward.expert_output_norm.scale"), c->n_experts,
                          h, &L->expert_norm);
        LIN("feed_forward.shared_up_proj", h, c->shared_intermediate, &L->shared_up);
        LIN("feed_forward.shared_down_proj", c->shared_intermediate, h, &L->shared_down);
        VEC("feed_forward.shared_expert_output_norm.scale", h, &L->shared_norm);
        if (e == OC_OK) e = index_experts(m, l, (size_t)hint);
    }
#undef NAME
#undef VEC
#undef LIN
#undef BLEND
    return e;
}

OcError oc_ergo_load(const char *dir, const OcErgoLoadOptions *opt_in, OcErgoModel **out)
{
    if (!dir || !out) return OC_ERR_INVALID_ARG;
    *out = NULL;
    OcErgoLoadOptions opt;
    if (opt_in) opt = *opt_in; else oc_ergo_load_options_init(&opt);

    OcErgoModel *m = calloc(1, sizeof(*m));
    if (!m) return OC_ERR_OOM;
    double t0 = now_s();
    OcError e = read_config(dir, &m->cfg, NULL);
    if (e != OC_OK) {
        oc_log(OC_LOG_ERROR, "ergo: %s/config.json: %s", dir, oc_error_msg(e));
        free(m);
        return e;
    }
    const OcErgoConfig *c = &m->cfg;
    m->cache_update_max = opt.cache_update_max_tokens ? opt.cache_update_max_tokens : 16;
    m->max_dim = c->hidden_size;
    e = open_files(m, dir, opt.patch_file);

    if (e == OC_OK) {
        m->layers = calloc(c->n_layers, sizeof(*m->layers));
        m->rope_freq = own(m, (c->head_dim / 2) * sizeof(float));
        if (!m->layers || !m->rope_freq) e = OC_ERR_OOM;
        else
            for (uint32_t i = 0; i < c->head_dim / 2; ++i)
                m->rope_freq[i] = (float)pow((double)c->rope_theta,
                                             -2.0 * (double)i / (double)c->head_dim);
    }
    if (e == OC_OK && c->n_experts && c->n_dense_blocks < c->n_layers) {
        OcExpertTierConfig tc = opt.cache;
        if (!tc.n_devices && !tc.ram_bytes) {
            /* Leave room for the mapped resident weights and the KV cache. */
            uint64_t avail = 0, fallback = 4ull << 30;
            if (oc_linux_mem_available_bytes(&avail)) fallback = avail / 2;
            tc.ram_bytes = oc_expert_tier_default_ram(8ull << 30, 1ull << 30, fallback);
        }
        if (tc.staging_slots < c->top_k) tc.staging_slots = c->top_k < 16 ? 16 : c->top_k;
        e = oc_expert_tier_new(&tc, &m->tier);
    }
    if (e == OC_OK)
        e = rows_load(m, -1, "tok_embeddings.weight", c->vocab_size, c->hidden_size,
                      &m->tok_embd);
    if (e == OC_OK) e = vec(m, -1, "norm.weight", c->hidden_size, &m->final_norm);
    if (e == OC_OK) e = lin_load(m, -1, "output", c->hidden_size, c->vocab_size, &m->output);
    for (uint32_t l = 0; l < c->n_layers && e == OC_OK; ++l) e = load_layer(m, l);

    if (e == OC_OK && m->tier) {
        e = oc_expert_tier_finalize(m->tier);
        for (uint32_t l = c->n_dense_blocks; l < c->n_layers && e == OC_OK; ++l)
            for (uint32_t p = 0; p < N_EXPERT_PARTS && e == OC_OK; ++p)
                e = oc_expert_tier_part(m->tier, l, p, &m->layers[l].part_off[p],
                                        &m->layers[l].part_bytes[p]);
        if (e == OC_OK && opt.preload) e = oc_expert_tier_preload(m->tier);
    }
    if (e != OC_OK) { oc_ergo_free(m); return e; }
    oc_log(OC_LOG_INFO, "ergo: %u layers, hidden %u, %u experts (top %u), %zu files in %.1f s",
           c->n_layers, c->hidden_size, c->n_experts, c->top_k, m->n_files, now_s() - t0);
    *out = m;
    return OC_OK;
}

void oc_ergo_free(OcErgoModel *m)
{
    if (!m) return;
    oc_expert_tier_free(m->tier);
    for (size_t i = 0; i < m->n_files; ++i) {
        oc_safetensors_close(&m->files[i]);
        free(m->paths[i]);
    }
    for (size_t i = 0; i < m->n_owned; ++i) free(m->owned[i]);
    free(m->owned); free(m->files); free(m->paths); free(m->layers);
    free(m);
}

const OcErgoConfig *oc_ergo_config(const OcErgoModel *m) { return m ? &m->cfg : NULL; }
OcExpertTier *oc_ergo_expert_cache(const OcErgoModel *m) { return m ? m->tier : NULL; }

/* ─── session ───────────────────────────────────────────────────────────── */

typedef struct Route {
    uint32_t expert, token;
    float    weight;
} Route;

struct OcErgoSession {
    const OcErgoModel *m;
    uint32_t n_ctx, pos, last_n, ring;
    bool taps_valid;
    float  **k, **v;               /* per layer, rows of n_kv_heads * head_dim */
    uint64_t kv_bytes;
    uint32_t taps[OC_ERGO_MAX_TAPS], n_taps;
    float   *tap_buf;              /* [MAX_BATCH][n_taps][hidden] */
    /* scratch, MAX_BATCH rows each */
    float   *res, *x, *branch, *qkv, *attn, *mid, *y, *gather, *temp, *route_logits;
    float   *sc_up_in, *sc_up_out, *sc_dn_in, *sc_dn_out, *norm_row, *route_w;
    uint32_t *route_ids;
    Route   *routes;
    size_t   mid_dim;
};

static uint32_t kv_rows(const OcErgoSession *s, const ErgoLayer *L)
{
    return L->local && s->ring < s->n_ctx ? s->ring : s->n_ctx;
}

OcError oc_ergo_session_new(const OcErgoModel *m, uint32_t n_ctx, const uint32_t *tap_layers,
                            uint32_t n_taps, OcErgoSession **out)
{
    if (!m || !out || !n_ctx || n_taps > OC_ERGO_MAX_TAPS || (n_taps && !tap_layers))
        return OC_ERR_INVALID_ARG;
    *out = NULL;
    const OcErgoConfig *c = &m->cfg;
    for (uint32_t i = 0; i < n_taps; ++i)
        if (tap_layers[i] >= c->n_layers) return OC_ERR_INVALID_ARG;
    OcErgoSession *s = calloc(1, sizeof(*s));
    if (!s) return OC_ERR_OOM;
    s->m = m;
    s->n_ctx = n_ctx;
    /* Keep the previous rollback window even if the next full batch fails
     * after writing local KV. A window plus two batches is sufficient. */
    uint64_t ring = (uint64_t)c->local_window + 2ull * OC_ERGO_MAX_BATCH;
    s->ring = ring < n_ctx ? (uint32_t)ring : n_ctx;
    s->n_taps = n_taps;
    if (n_taps) memcpy(s->taps, tap_layers, n_taps * sizeof(*tap_layers));

    const size_t B = OC_ERGO_MAX_BATCH, h = c->hidden_size;
    const size_t kvw = (size_t)c->n_kv_heads * c->head_dim;
    const size_t qkvw = ((size_t)c->n_heads + 2 * (size_t)c->n_kv_heads) * c->head_dim;
    size_t mid = c->moe_intermediate;
    if (c->shared_intermediate > mid) mid = c->shared_intermediate;
    if (c->first_dense_intermediate > mid) mid = c->first_dense_intermediate;
    if (!c->n_experts && 2 * (size_t)c->intermediate_size > mid) mid = 2 * (size_t)c->intermediate_size;
    s->mid_dim = mid;
    size_t tmp = m->max_dim > mid ? m->max_dim : mid;

    bool ok = true;
#define ALLOC(field, count) \
    do { size_t count_ = (count); s->field = calloc(count_ ? count_ : 1, sizeof(*s->field)); \
         ok = ok && s->field; } while (0)
    ALLOC(k, c->n_layers);
    ALLOC(v, c->n_layers);
    ALLOC(res, B * h); ALLOC(x, B * h); ALLOC(branch, B * h); ALLOC(y, B * h);
    ALLOC(gather, B * h);
    ALLOC(qkv, B * qkvw);
    ALLOC(attn, B * (size_t)c->n_heads * c->head_dim);
    ALLOC(mid, B * mid);
    ALLOC(temp, tmp);
    ALLOC(tap_buf, B * n_taps * h);
    ALLOC(route_logits, B * (size_t)c->n_experts);
    ALLOC(route_ids, B * (size_t)c->top_k);
    ALLOC(route_w, B * (size_t)c->top_k);
    ALLOC(routes, B * (size_t)c->top_k);
    ALLOC(sc_up_in, h); ALLOC(sc_dn_out, h); ALLOC(norm_row, h);
    ALLOC(sc_up_out, c->moe_intermediate); ALLOC(sc_dn_in, c->moe_intermediate);
    for (uint32_t l = 0; ok && l < c->n_layers; ++l) {
        size_t rows = kv_rows(s, &m->layers[l]);
        if (rows > SIZE_MAX / sizeof(float) / kvw ||
            rows > (UINT64_MAX - s->kv_bytes) / 2 / sizeof(float) / kvw) {
            ok = false;
            break;
        }
        s->k[l] = calloc(rows * kvw, sizeof(float));
        s->v[l] = calloc(rows * kvw, sizeof(float));
        ok = s->k[l] && s->v[l];
        s->kv_bytes += 2ull * rows * kvw * sizeof(float);
    }
#undef ALLOC
    if (!ok) { oc_ergo_session_free(s); return OC_ERR_OOM; }
    *out = s;
    return OC_OK;
}

void oc_ergo_session_free(OcErgoSession *s)
{
    if (!s) return;
    for (uint32_t l = 0; l < s->m->cfg.n_layers; ++l) {
        if (s->k) free(s->k[l]);
        if (s->v) free(s->v[l]);
    }
    free(s->k); free(s->v); free(s->tap_buf);
    free(s->res); free(s->x); free(s->branch); free(s->y); free(s->gather); free(s->qkv);
    free(s->attn); free(s->mid); free(s->temp); free(s->route_logits); free(s->route_ids);
    free(s->route_w); free(s->routes); free(s->sc_up_in); free(s->sc_up_out);
    free(s->sc_dn_in); free(s->sc_dn_out); free(s->norm_row);
    free(s);
}

void oc_ergo_session_reset(OcErgoSession *s)
{
    if (s) { s->pos = s->last_n = 0; s->taps_valid = false; }
}
uint32_t oc_ergo_session_pos(const OcErgoSession *s) { return s ? s->pos : 0; }
uint64_t oc_ergo_session_kv_bytes(const OcErgoSession *s) { return s ? s->kv_bytes : 0; }

const float *oc_ergo_taps(const OcErgoSession *s, size_t i)
{
    if (!s || !s->taps_valid || !s->n_taps || i >= s->last_n) return NULL;
    return s->tap_buf + i * s->n_taps * s->m->cfg.hidden_size;
}

/* ─── attention ─────────────────────────────────────────────────────────── */

static void norm_head(float *x, const float *w, size_t hd, float eps)
{
    float ir = inv_rms(x, hd, eps);
    for (size_t i = 0; i < hd; ++i) x[i] = x[i] * ir * w[i];
}

/* Interleaved rotation of pairs (2i, 2i + 1). */
static void rope(float *x, const float *freq, size_t hd, uint32_t pos)
{
    for (size_t i = 0; i < hd / 2; ++i) {
        float a = (float)pos * freq[i], cs = cosf(a), sn = sinf(a);
        float x1 = x[2 * i], x2 = x[2 * i + 1];
        x[2 * i] = x1 * cs - x2 * sn;
        x[2 * i + 1] = x2 * cs + x1 * sn;
    }
}

typedef struct AttnJob {
    const OcErgoSession *s;
    const ErgoLayer     *L;
    const float         *k, *v;
    uint32_t             rows;
    size_t               n;
    atomic_bool          failed;
} AttnJob;

/* One (token, head) pair per iteration. */
static void attn_slice(size_t begin, size_t end, size_t tid, void *ud)
{
    AttnJob *j = ud;
    const OcErgoSession *s = j->s;
    const OcErgoConfig *c = &s->m->cfg;
    const size_t hd = c->head_dim, nh = c->n_heads, kvw = (size_t)c->n_kv_heads * hd;
    const size_t qkvw = (nh + 2 * (size_t)c->n_kv_heads) * hd, group = nh / c->n_kv_heads;
    const float scale = (1.0f / sqrtf((float)hd)) * (j->L->local ? 1.0f : c->global_scale);
    for (size_t it = begin; it < end; ++it) {
        size_t i = it / nh, head = it % nh, g = head / group;
        uint32_t p = s->pos + (uint32_t)i;
        uint32_t lo = j->L->local && p + 1 > c->local_window ? p + 1 - c->local_window : 0;
        size_t span = (size_t)p - lo + 1;
        float *out = s->attn + i * nh * hd + head * hd;
        float *score = oc_parallel_scratch(tid, span * sizeof(float));
        memset(out, 0, hd * sizeof(float));
        if (!score) { atomic_store(&j->failed, true); continue; }
        const float *q = s->qkv + i * qkvw + head * hd;
        float best = -INFINITY;
        for (size_t t = 0; t < span; ++t) {
            const float *kr = j->k + (size_t)((lo + t) % j->rows) * kvw + g * hd;
            float d = 0.0f;
            for (size_t e = 0; e < hd; ++e) d += q[e] * kr[e];
            score[t] = d * scale;
            if (score[t] > best) best = score[t];
        }
        double sum = 0.0;
        for (size_t t = 0; t < span; ++t) { score[t] = expf(score[t] - best); sum += score[t]; }
        float inv = (float)(1.0 / sum);
        for (size_t t = 0; t < span; ++t) {
            const float *vr = j->v + (size_t)((lo + t) % j->rows) * kvw + g * hd;
            float a = score[t] * inv;
            for (size_t e = 0; e < hd; ++e) out[e] += a * vr[e];
        }
    }
}

static OcError attention(OcErgoSession *s, uint32_t l, size_t n)
{
    const OcErgoModel *m = s->m;
    const OcErgoConfig *c = &m->cfg;
    const ErgoLayer *L = &m->layers[l];
    const size_t h = c->hidden_size, hd = c->head_dim, nh = c->n_heads, nkv = c->n_kv_heads;
    const size_t qkvw = (nh + 2 * nkv) * hd, kvw = nkv * hd;
    OcError e = lin_apply(&L->wqkv, s->x, h, s->qkv, qkvw, n, s->temp);
    if (e != OC_OK) return e;
    uint32_t rows = kv_rows(s, L);
    for (size_t i = 0; i < n; ++i) {
        uint32_t p = s->pos + (uint32_t)i;
        float *q = s->qkv + i * qkvw, *k = q + nh * hd, *v = k + kvw;
        for (size_t a = 0; a < nh; ++a) {
            norm_head(q + a * hd, L->q_norm, hd, c->rms_eps);
            if (L->local) rope(q + a * hd, m->rope_freq, hd, p);
        }
        for (size_t a = 0; a < nkv; ++a) {
            norm_head(k + a * hd, L->k_norm, hd, c->rms_eps);
            if (L->local) rope(k + a * hd, m->rope_freq, hd, p);
        }
        memcpy(s->k[l] + (size_t)(p % rows) * kvw, k, kvw * sizeof(float));
        memcpy(s->v[l] + (size_t)(p % rows) * kvw, v, kvw * sizeof(float));
    }
    AttnJob job = {.s = s, .L = L, .k = s->k[l], .v = s->v[l], .rows = rows, .n = n};
    atomic_init(&job.failed, false);
    oc_parallel_for(n * nh, attn_slice, &job);
    if (atomic_load(&job.failed)) return OC_ERR_OOM;
    return lin_apply(&L->wo, s->attn, nh * hd, s->branch, h, n, s->temp);
}

/* ─── feed-forward ──────────────────────────────────────────────────────── */

static OcError dense_ffn(OcErgoSession *s, const ErgoLayer *L, size_t n)
{
    const OcErgoConfig *c = &s->m->cfg;
    const size_t h = c->hidden_size, md = s->mid_dim;
    OcError e = lin_apply(&L->up, s->x, h, s->mid, md, n, s->temp);
    if (e != OC_OK) return e;
    if (!L->gated) {
        for (size_t i = 0; i < n; ++i) oc_ergo_relu2_inplace(s->mid + i * md, L->up.out);
    } else {
        const size_t d = c->intermediate_size;
        for (size_t i = 0; i < n; ++i) {
            float *up = s->mid + i * md, *gate = up + d;
            for (size_t t = 0; t < d; ++t) up[t] *= gate[t] / (1.0f + expf(-gate[t]));
        }
    }
    return lin_apply(&L->down, s->mid, md, s->branch, h, n, s->temp);
}

static int route_cmp(const void *a, const void *b)
{
    const Route *x = a, *y = b;
    if (x->expert != y->expert) return x->expert < y->expert ? -1 : 1;
    return x->token < y->token ? -1 : x->token > y->token;
}

/* One routed expert over the tokens that picked it. */
static OcError run_expert(OcErgoSession *s, const ErgoLayer *L, const uint8_t *slot,
                          const Route *r, size_t cnt)
{
    const OcErgoConfig *c = &s->m->cfg;
    const size_t h = c->hidden_size, mi = c->moe_intermediate;
    to_f32(slot + L->part_off[P_UP_SUH], DT_F16, h, s->sc_up_in);
    to_f32(slot + L->part_off[P_UP_SVH], DT_F16, mi, s->sc_up_out);
    to_f32(slot + L->part_off[P_DN_SUH], DT_F16, mi, s->sc_dn_in);
    to_f32(slot + L->part_off[P_DN_SVH], DT_F16, h, s->sc_dn_out);
    const OcExl3Matrix up = {.input_dim = h, .output_dim = mi,
                             .packed = slot + L->part_off[P_UP_T],
                             .packed_size = L->part_bytes[P_UP_T], .bits_twice = L->up_bits2,
                             .codebook = L->codebook, .suh = s->sc_up_in, .svh = s->sc_up_out};
    const OcExl3Matrix dn = {.input_dim = mi, .output_dim = h,
                             .packed = slot + L->part_off[P_DN_T],
                             .packed_size = L->part_bytes[P_DN_T], .bits_twice = L->dn_bits2,
                             .codebook = L->codebook, .suh = s->sc_dn_in, .svh = s->sc_dn_out};
    for (size_t j = 0; j < cnt; ++j)
        memcpy(s->gather + j * h, s->x + (size_t)r[j].token * h, h * sizeof(float));
    OcError e = oc_exl3_matmul(&up, s->gather, h, s->mid, s->mid_dim, cnt);
    if (e != OC_OK) return e;
    for (size_t j = 0; j < cnt; ++j) oc_ergo_relu2_inplace(s->mid + j * s->mid_dim, mi);
    e = oc_exl3_matmul(&dn, s->mid, s->mid_dim, s->y, h, cnt);
    if (e != OC_OK) return e;
    rows_get(&L->expert_norm, r[0].expert, s->norm_row);
    for (size_t j = 0; j < cnt; ++j)
        oc_ergo_rmsnorm_scale_weighted_add(s->y + j * h, s->norm_row, r[j].weight, c->rms_eps,
                                           h, s->branch + (size_t)r[j].token * h);
    return OC_OK;
}

static OcError moe_ffn(OcErgoSession *s, uint32_t l, size_t n)
{
    const OcErgoModel *m = s->m;
    const OcErgoConfig *c = &m->cfg;
    const ErgoLayer *L = &m->layers[l];
    const size_t h = c->hidden_size, md = s->mid_dim, ne = c->n_experts, k = c->top_k;

    /* Shared expert. */
    OcError e = lin_apply(&L->shared_up, s->x, h, s->mid, md, n, s->temp);
    if (e != OC_OK) return e;
    for (size_t i = 0; i < n; ++i) oc_ergo_relu2_inplace(s->mid + i * md, c->shared_intermediate);
    e = lin_apply(&L->shared_down, s->mid, md, s->y, h, n, s->temp);
    if (e != OC_OK) return e;
    memset(s->branch, 0, n * h * sizeof(float));
    for (size_t i = 0; i < n; ++i)
        oc_ergo_rmsnorm_scale_weighted_add(s->y + i * h, L->shared_norm, 1.0f, c->rms_eps, h,
                                           s->branch + i * h);

    /* Route, then group the (token, expert) pairs by expert. */
    oc_matvec_f32_batch(L->gate_kernel, ne, h, s->x, h, s->route_logits, ne, n);
    size_t n_routes = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t *ids = s->route_ids + i * k;
        float *w = s->route_w + i * k;
        oc_ergo_route(s->route_logits + i * ne, L->router_bias, c->n_experts, c->top_k,
                      c->routed_scale, ids, w);
        for (size_t t = 0; t < k; ++t)
            s->routes[n_routes++] = (Route){ids[t], (uint32_t)i, w[t]};
    }
    qsort(s->routes, n_routes, sizeof(*s->routes), route_cmp);

    /* Wide forwards (prefill) stream experts without disturbing the cache. */
    const bool update = n <= m->cache_update_max;
    const uint32_t wave = oc_expert_tier_wave(m->tier);
    OcTierRef refs[64];
    uint32_t ids[64];
    size_t start[65];
    const uint32_t cap = wave < 64 ? wave : 64;
    for (size_t at = 0; at < n_routes && e == OC_OK;) {
        uint32_t nw = 0;
        size_t end = at;
        while (end < n_routes && nw < cap) {
            ids[nw] = s->routes[end].expert;
            start[nw++] = end;
            while (end < n_routes && s->routes[end].expert == ids[nw - 1]) end++;
        }
        start[nw] = end;
        e = oc_expert_tier_acquire(m->tier, l, ids, nw, update, refs);
        if (e != OC_OK) break;
        for (uint32_t i = 0; i < nw && e == OC_OK; ++i)
            e = refs[i].host ? run_expert(s, L, refs[i].host, s->routes + start[i],
                                          start[i + 1] - start[i])
                             : OC_ERR_BACKEND;   /* device-only slot: no CPU view */
        oc_expert_tier_release(m->tier, l, refs, nw);
        at = end;
    }
    return e;
}

/* ─── forward ───────────────────────────────────────────────────────────── */

/* The shared parallel compute state is not reentrant across Ergo sessions. */
static pthread_mutex_t ergo_forward_mu = PTHREAD_MUTEX_INITIALIZER;

static OcError ergo_forward_locked(OcErgoSession *s, const uint32_t *tokens, size_t n, float *logits,
                                   bool all_logits)
{
    if (!s || !tokens || !n || n > OC_ERGO_MAX_BATCH) return OC_ERR_INVALID_ARG;
    const OcErgoModel *m = s->m;
    const OcErgoConfig *c = &m->cfg;
    if ((uint64_t)s->pos + n > s->n_ctx) return OC_ERR_INVALID_ARG;
    const size_t h = c->hidden_size;
    for (size_t i = 0; i < n; ++i) {
        if (tokens[i] >= c->vocab_size) return OC_ERR_INVALID_ARG;
        rows_get(&m->tok_embd, tokens[i], s->res + i * h);
        float ir = inv_rms(s->res + i * h, h, c->rms_eps);
        for (size_t t = 0; t < h; ++t)
            s->x[i * h + t] = s->res[i * h + t] * ir * m->layers[0].attn_norm[t];
    }
    s->taps_valid = false;
    for (uint32_t l = 0; l < c->n_layers; ++l) {
        const ErgoLayer *L = &m->layers[l];
        OcError e = attention(s, l, n);
        if (e != OC_OK) return e;
        for (size_t i = 0; i < n; ++i)
            oc_ergo_norm_residual_norm(s->branch + i * h, s->res + i * h, L->post_attn_norm,
                                       L->attn_bc, L->attn_rc, L->ffn_norm, c->rms_eps, h,
                                       s->res + i * h, s->x + i * h);
        e = L->moe ? moe_ffn(s, l, n) : dense_ffn(s, L, n);
        if (e != OC_OK) return e;
        const float *next = l + 1 < c->n_layers ? m->layers[l + 1].attn_norm : m->final_norm;
        for (size_t i = 0; i < n; ++i)
            oc_ergo_norm_residual_norm(s->branch + i * h, s->res + i * h, L->post_ffn_norm,
                                       L->ffn_bc, L->ffn_rc, next, c->rms_eps, h,
                                       s->res + i * h, s->x + i * h);
        for (uint32_t t = 0; t < s->n_taps; ++t)
            if (s->taps[t] == l)
                for (size_t i = 0; i < n; ++i)
                    memcpy(s->tap_buf + (i * s->n_taps + t) * h, s->res + i * h,
                           h * sizeof(float));
    }
    if (logits) {
        OcError e = all_logits
            ? lin_apply(&m->output, s->x, h, logits, c->vocab_size, n, s->temp)
            : lin_apply(&m->output, s->x + (n - 1) * h, h, logits, c->vocab_size, 1, s->temp);
        if (e != OC_OK) return e;
    }
    s->pos += (uint32_t)n;
    s->last_n = (uint32_t)n;
    s->taps_valid = true;
    return OC_OK;
}

OcError oc_ergo_forward(OcErgoSession *s, const uint32_t *tokens, size_t n, float *logits,
                        bool all_logits)
{
    pthread_mutex_lock(&ergo_forward_mu);
    OcError e = ergo_forward_locked(s, tokens, n, logits, all_logits);
    pthread_mutex_unlock(&ergo_forward_mu);
    return e;
}

OcError oc_ergo_prefill(OcErgoSession *s, const uint32_t *tokens, size_t n, float *logits)
{
    if (!s || !tokens || !n) return OC_ERR_INVALID_ARG;
    for (size_t at = 0; at < n;) {
        size_t chunk = n - at < OC_ERGO_MAX_BATCH ? n - at : OC_ERGO_MAX_BATCH;
        bool last = at + chunk == n;
        OcError e = oc_ergo_forward(s, tokens + at, chunk, last ? logits : NULL, false);
        if (e != OC_OK) return e;
        at += chunk;
    }
    return OC_OK;
}

OcError oc_ergo_rollback(OcErgoSession *s, size_t n_keep)
{
    if (!s || n_keep > s->last_n) return OC_ERR_INVALID_ARG;
    s->pos -= s->last_n - (uint32_t)n_keep;
    s->last_n = (uint32_t)n_keep;
    return OC_OK;
}

/* ─── generation ────────────────────────────────────────────────────────── */

uint32_t oc_ergo_ngram_draft(void *user, const uint32_t *history, size_t n_history,
                             uint32_t anchor, uint32_t n_max, uint32_t *out)
{
    const OcErgoNgramDrafter *d = user;
    const size_t g = d && d->ngram ? d->ngram : 3, n = n_history;
    if (!history || !out || !n_max || n < g) return 0;
#define SEQ(i) ((i) < n ? history[i] : anchor)
    /* j is the last index of an earlier copy of the trailing n-gram. */
    for (size_t j = n; j-- > g - 1;) {
        bool same = true;
        for (size_t t = 0; t < g && same; ++t) same = SEQ(j - t) == SEQ(n - t);
        if (!same) continue;
        uint32_t count = 0;
        for (size_t i = j + 1; i <= n && count < n_max; ++i) out[count++] = SEQ(i);
        return count;
    }
#undef SEQ
    return 0;
}

static uint32_t argmax(const float *x, size_t n)
{
    size_t best = 0;
    for (size_t i = 1; i < n; ++i)
        if (x[i] > x[best]) best = i;
    return (uint32_t)best;
}

static bool is_eos(const OcErgoConfig *c, uint32_t tok)
{
    for (uint32_t i = 0; i < c->n_eos; ++i)
        if (c->eos[i] == tok) return true;
    return false;
}

OcError oc_ergo_generate(OcErgoSession *s, const uint32_t *prompt, size_t n_prompt,
                         uint32_t n_predict, OcErgoDraftFn draft, void *draft_user,
                         uint32_t draft_max, OcErgoTokenCb cb, void *user,
                         OcErgoGenStats *stats)
{
    if (!s || !prompt || !n_prompt || n_prompt > s->n_ctx) return OC_ERR_INVALID_ARG;
    const OcErgoConfig *c = &s->m->cfg;
    const size_t vocab = c->vocab_size;
    if (!draft) draft_max = 0;
    if (draft_max > OC_ERGO_MAX_BATCH - 1) draft_max = OC_ERGO_MAX_BATCH - 1;
    OcErgoGenStats st = {.n_prompt = n_prompt};

    size_t room_hist = (size_t)s->n_ctx - n_prompt;
    size_t cap_hist = n_prompt + (n_predict < room_hist ? n_predict : room_hist);
    size_t n_hist = n_prompt;
    if (cap_hist > SIZE_MAX / sizeof(uint32_t) ||
        vocab > SIZE_MAX / sizeof(float) / ((size_t)draft_max + 1))
        return OC_ERR_INVALID_ARG;
    uint32_t *hist = malloc(cap_hist * sizeof(*hist));
    float *logits = malloc(((size_t)draft_max + 1) * vocab * sizeof(*logits));
    if (!hist || !logits) { free(hist); free(logits); return OC_ERR_OOM; }
    memcpy(hist, prompt, n_prompt * sizeof(*hist));

    oc_ergo_session_reset(s);
    double t0 = now_s();
    OcError e = oc_ergo_prefill(s, prompt, n_prompt, logits);
    st.t_prefill = now_s() - t0;
    t0 = now_s();
    uint32_t next = e == OC_OK ? argmax(logits, vocab) : 0;
    bool stop = false;
    while (e == OC_OK && !stop && st.emitted < n_predict && !is_eos(c, next) &&
           s->pos < s->n_ctx) {
        uint32_t block[OC_ERGO_MAX_BATCH];
        uint64_t room = n_predict - st.emitted - 1;
        if (room > draft_max) room = draft_max;
        if (room > (uint64_t)s->n_ctx - s->pos - 1) room = (uint64_t)s->n_ctx - s->pos - 1;
        uint32_t k = room ? draft(draft_user, hist, n_hist, next, (uint32_t)room, block + 1) : 0;
        if (k > room) k = (uint32_t)room;
        for (uint32_t i = 1; i <= k; ++i)
            if (block[i] >= vocab) { k = i - 1; break; }
        block[0] = next;
        e = oc_ergo_forward(s, block, (size_t)k + 1, logits, true);
        if (e != OC_OK) break;

        /* Token i + 1 stands if it is what the target predicts after token i. */
        uint32_t ok = 0;
        while (ok < k && argmax(logits + (size_t)ok * vocab, vocab) == block[ok + 1] &&
               !is_eos(c, block[ok + 1]))
            ok++;
        st.rounds++;
        st.drafted += k;
        st.accepted += ok;
        uint32_t kept = 0;
        for (uint32_t i = 0; i <= ok && !stop; ++i) {
            hist[n_hist++] = block[i];
            st.emitted++;
            kept++;
            if ((cb && !cb(block[i], user)) || st.emitted == n_predict) stop = true;
        }
        next = argmax(logits + (size_t)(kept - 1) * vocab, vocab);
        if (kept < k + 1) e = oc_ergo_rollback(s, kept);
    }
    st.t_decode = now_s() - t0;
    if (stats) *stats = st;
    free(hist);
    free(logits);
    return e;
}
