#define _POSIX_C_SOURCE 200809L  /* mkdtemp */
#include <criterion/criterion.h>

#include "../src/cli/args.h"
#include "oxidize/cli_commands.h"
#include "oxidize/ergo.h"
#include "oxidize/exl3.h"
#include "oxidize/flash_attention.h"
#include "oxidize/parallel.h"

#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ─── tiny model geometry ───────────────────────────────────────────────── */

enum {
    H = 128, NL = 5, NH = 4, NKV = 2, HD = 32, VOCAB = 256,
    NE = 6, TOPK = 2, FDI = 256, MI = 128, SI = 256,
    GEVERY = 2, WINDOW = 4, EOS = 255,
    QKV = (NH + 2 * NKV) * HD,
};
static const float EPS = 1e-6f, THETA = 10000.0f, GSCALE = 0.75f, RSCALE = 1.5f;
/* One cached expert in each of the four MoE layers: up and down trellis at
 * 6 bits between them (2048 bytes per bit) plus four F16 scale vectors. */
#define ROW_BYTES (4ull * (2048 * 6 + 4 * 256))

static const char CONFIG_JSON[] =
    "{\"architectures\":[\"ErgoForCausalLM\"],\"model_type\":\"ergo\","
    "\"vocab_size\":256,\"hidden_size\":128,\"num_hidden_layers\":5,"
    "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":32,"
    "\"max_position_embeddings\":4096,\"rope_theta\":10000.0,\"rms_norm_eps\":1e-6,"
    "\"global_attention_every_n_layers\":2,\"local_attention_window\":4,"
    "\"global_attention_scale\":0.75,\"num_experts\":6,\"num_experts_per_tok\":2,"
    "\"num_dense_blocks\":1,\"first_dense_intermediate_size\":256,"
    "\"moe_intermediate_size\":128,\"shared_intermediate_size\":256,"
    "\"moe_routed_scaling_factor\":1.5,\"eos_token_id\":255,\"pad_token_id\":0,"
    "\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\","
    "\"layout\":\"ergoq-1\",\"widths\":{\"dense\":6,\"expert_up\":[3,2]}}}";

/* ─── random data ───────────────────────────────────────────────────────── */

static uint32_t rng_state;
static uint32_t rnd_u32(void)
{
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state >> 8;
}
static float rnd(void) { return (float)(rnd_u32() & 0xffff) / 32768.0f - 1.0f; }

static float bf16_round(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    u &= 0xffff0000u;
    memcpy(&f, &u, 4);
    return f;
}

/* ─── safetensors writer ────────────────────────────────────────────────── */

typedef struct Writer {
    char    *header;
    size_t   hlen, hcap;
    uint8_t *data;
    size_t   dlen, dcap;
    int      count;
} Writer;

static void w_add(Writer *w, const char *name, const char *dtype, const size_t *shape,
                  int n_dims, const void *bytes, size_t n)
{
    char entry[512];
    int len = snprintf(entry, sizeof(entry), "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                       w->count ? "," : "", name, dtype);
    if (len < 0 || (size_t)len >= sizeof(entry)) abort();
    for (int i = 0; i < n_dims; ++i) {
        int added = snprintf(entry + len, sizeof(entry) - (size_t)len,
                             "%s%zu", i ? "," : "", shape[i]);
        if (added < 0 || (size_t)added >= sizeof(entry) - (size_t)len) abort();
        len += added;
    }
    int added = snprintf(entry + len, sizeof(entry) - (size_t)len,
                         "],\"data_offsets\":[%zu,%zu]}", w->dlen, w->dlen + n);
    if (added < 0 || (size_t)added >= sizeof(entry) - (size_t)len) abort();
    len += added;
    if (w->hlen + (size_t)len + 16 > w->hcap) {
        w->hcap = (w->hcap + (size_t)len + 16) * 2;
        w->header = realloc(w->header, w->hcap);
    }
    memcpy(w->header + w->hlen, entry, (size_t)len);
    w->hlen += (size_t)len;
    if (w->dlen + n > w->dcap) {
        w->dcap = (w->dcap + n) * 2;
        w->data = realloc(w->data, w->dcap);
    }
    memcpy(w->data + w->dlen, bytes, n);
    w->dlen += n;
    w->count++;
}

static void w_save(Writer *w, const char *dir, const char *file)
{
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, file);
    FILE *f = fopen(path, "wb");
    cr_assert_not_null(f);
    size_t body = w->hlen + 2, padded = (body + 7) & ~(size_t)7;
    uint64_t n = padded;
    uint8_t le[8];
    for (int i = 0; i < 8; ++i) le[i] = (uint8_t)(n >> (8 * i));
    fwrite(le, 1, 8, f);
    fputc('{', f);
    fwrite(w->header, 1, w->hlen, f);
    fputc('}', f);
    for (size_t i = body; i < padded; ++i) fputc(' ', f);
    fwrite(w->data, 1, w->dlen, f);
    fclose(f);
    free(w->header);
    free(w->data);
    memset(w, 0, sizeof(*w));
}

static void w_f32(Writer *w, const char *name, const float *v, size_t rows, size_t cols)
{
    size_t shape[2] = {rows, cols};
    w_add(w, name, "F32", cols ? shape : shape, cols ? 2 : 1, v, rows * (cols ? cols : 1) * 4);
}

static void w_bf16(Writer *w, const char *name, const float *v, size_t rows, size_t cols)
{
    size_t n = rows * cols, shape[2] = {rows, cols};
    uint8_t *b = malloc(n * 2);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        memcpy(&u, &v[i], 4);
        b[2 * i] = (uint8_t)(u >> 16);
        b[2 * i + 1] = (uint8_t)(u >> 24);
    }
    w_add(w, name, "BF16", shape, 2, b, n * 2);
    free(b);
}

/* ─── reference model ───────────────────────────────────────────────────── */

typedef struct RefLayer {
    float attn_norm[H], ffn_norm[H], q_norm[HD], k_norm[HD], pan[H], pfn[H], ars[H], frs[H];
    float *wqkv, *wo;             /* [out][in] */
    float *up, *down;             /* layer 0 */
    float *gate, rbias[NE], *enorm, *sup, *sdown, snorm[H];
    float *eup[NE], *edn[NE];
} RefLayer;

typedef struct Ref {
    float   *embd, norm[H], *head;
    RefLayer layers[NL];
} Ref;

static float *vec_fill(float *v, size_t n, float base, float amp)
{
    for (size_t i = 0; i < n; ++i) v[i] = base + amp * rnd();
    return v;
}

/* A random EXL3 matrix: writes key.{trellis,suh,svh,mul1} and returns the
 * dense [out][in] map it encodes. */
static float *gen_exl3(Writer *w, const char *key, size_t in, size_t out, unsigned bits)
{
    char name[160];
    size_t tb = (in / 16) * (out / 16) * 16 * bits * 2;
    uint8_t *packed = malloc(tb);
    for (size_t i = 0; i < tb; ++i) packed[i] = (uint8_t)rnd_u32();
    float *suh = malloc(in * sizeof(float)), *svh = malloc(out * sizeof(float));
    uint8_t *h_in = malloc(in * 2), *h_out = malloc(out * 2);
    static const float mags[3] = {0.25f, 0.5f, 1.0f};
    for (size_t i = 0; i < in + out; ++i) {
        float v = mags[rnd_u32() % 3] * ((rnd_u32() & 1) ? 1.0f : -1.0f);
        uint16_t b = oc_f32_to_f16_bits(v);
        uint8_t *dst = i < in ? h_in + 2 * i : h_out + 2 * (i - in);
        dst[0] = (uint8_t)b; dst[1] = (uint8_t)(b >> 8);
        if (i < in) suh[i] = v; else svh[i - in] = v;
    }
    size_t tshape[3] = {in / 16, out / 16, 16 * bits};
    int32_t one = 1;
    snprintf(name, sizeof(name), "%s.trellis", key);
    w_add(w, name, "I16", tshape, 3, packed, tb);
    snprintf(name, sizeof(name), "%s.suh", key);
    w_add(w, name, "F16", &in, 1, h_in, in * 2);
    snprintf(name, sizeof(name), "%s.svh", key);
    w_add(w, name, "F16", &out, 1, h_out, out * 2);
    snprintf(name, sizeof(name), "%s.mul1", key);
    w_add(w, name, "I32", NULL, 0, &one, 4);

    OcExl3Matrix m = {.input_dim = in, .output_dim = out, .packed = packed, .packed_size = tb,
                      .bits_twice = bits * 2, .codebook = 2, .suh = suh, .svh = svh};
    float *dense = malloc(in * out * sizeof(float));
    cr_assert_eq(oc_exl3_dequant_f32(&m, dense), OC_OK);
    free(packed); free(suh); free(svh); free(h_in); free(h_out);
    return dense;
}

/* A random BF16 matrix stored as key.weight [out][in]. */
static float *gen_bf16(Writer *w, const char *key, size_t in, size_t out)
{
    char name[160];
    float *dense = malloc(in * out * sizeof(float));
    for (size_t i = 0; i < in * out; ++i) dense[i] = bf16_round(0.3f * rnd());
    snprintf(name, sizeof(name), "%s.weight", key);
    w_bf16(w, name, dense, out, in);
    return dense;
}

typedef struct Variant {
    bool     hf_shards;       /* model-NNNNN-of-MMMMM + experts.E.up_proj      */
    uint32_t seed;
    uint32_t wo_seed_layer2;  /* nonzero: reseed layer 2's attention.wo        */
    const char *patch_dir;    /* also write that wo to patch.safetensors there  */
} Variant;

static void gen_model(const char *dir, const Variant *var, Ref *ref)
{
    char name[160], file[64];
    Writer w = {0}, patch = {0};
    rng_state = var->seed;
    memset(ref, 0, sizeof(*ref));

    FILE *cf;
    snprintf(name, sizeof(name), "%s/config.json", dir);
    cf = fopen(name, "wb");
    cr_assert_not_null(cf);
    fwrite(CONFIG_JSON, 1, sizeof(CONFIG_JSON) - 1, cf);
    fclose(cf);

    /* Embeddings and head: F32 + EXL3 (ergoq-1), BF16 + BF16 (HF shards). */
    ref->embd = malloc((size_t)VOCAB * H * sizeof(float));
    for (size_t i = 0; i < (size_t)VOCAB * H; ++i) ref->embd[i] = bf16_round(rnd());
    if (var->hf_shards) {
        w_bf16(&w, "tok_embeddings.weight", ref->embd, VOCAB, H);
        w_save(&w, dir, "model-00001-of-00007.safetensors");
    } else {
        w_f32(&w, "tok_embeddings.weight", ref->embd, VOCAB, H);
    }
    w_f32(&w, "norm.weight", vec_fill(ref->norm, H, 1.0f, 0.1f), H, 0);
    ref->head = var->hf_shards ? gen_bf16(&w, "output", H, VOCAB)
                               : gen_exl3(&w, "output", H, VOCAB, 6);
    w_save(&w, dir, var->hf_shards ? "model-00007-of-00007.safetensors" : "top.safetensors");

    for (unsigned l = 0; l < NL; ++l) {
        RefLayer *L = &ref->layers[l];
#define KEY(suffix) (snprintf(name, sizeof(name), "layers.%u." suffix, l), name)
        w_f32(&w, KEY("attention_norm.weight"), vec_fill(L->attn_norm, H, 1.0f, 0.1f), H, 0);
        w_f32(&w, KEY("ffn_norm.weight"), vec_fill(L->ffn_norm, H, 1.0f, 0.1f), H, 0);
        w_f32(&w, KEY("attention.q_norm.weight"), vec_fill(L->q_norm, HD, 1.0f, 0.2f), HD, 0);
        w_f32(&w, KEY("attention.k_norm.weight"), vec_fill(L->k_norm, HD, 1.0f, 0.2f), HD, 0);
        w_f32(&w, KEY("post_attention_norm.weight"), vec_fill(L->pan, H, 1.0f, 0.1f), H, 0);
        w_f32(&w, KEY("post_ffn_norm.weight"), vec_fill(L->pfn, H, 1.0f, 0.1f), H, 0);
        w_f32(&w, KEY("post_attention_residual.scale"), vec_fill(L->ars, H, 0.0f, 2.0f), H, 0);
        w_f32(&w, KEY("post_ffn_residual.scale"), vec_fill(L->frs, H, 0.0f, 2.0f), H, 0);
        L->wqkv = gen_exl3(&w, KEY("attention.wqkv"), H, QKV, 4);
        if (l == 2 && var->wo_seed_layer2) {
            /* Draw the usual matrix too, so every later tensor is unchanged. */
            Writer skip = {0};
            free(gen_exl3(&skip, KEY("attention.wo"), NH * HD, H, 6));
            free(skip.header);
            free(skip.data);
            uint32_t saved = rng_state;
            rng_state = var->wo_seed_layer2;
            L->wo = gen_exl3(&w, KEY("attention.wo"), NH * HD, H, 6);
            rng_state = saved;
        } else {
            L->wo = gen_exl3(&w, KEY("attention.wo"), NH * HD, H, 6);
        }
        if (l == 0) {
            /* The dense block is BF16 in the shard layout, EXL3 in ergoq-1. */
            L->up = var->hf_shards ? gen_bf16(&w, KEY("feed_forward.up"), H, FDI)
                                   : gen_exl3(&w, KEY("feed_forward.up"), H, FDI, 6);
            L->down = var->hf_shards ? gen_bf16(&w, KEY("feed_forward.down"), FDI, H)
                                     : gen_exl3(&w, KEY("feed_forward.down"), FDI, H, 6);
        } else {
            /* gate_kernel is stored [hidden][n_experts]. */
            float *gk = malloc((size_t)H * NE * sizeof(float));
            L->gate = malloc((size_t)NE * H * sizeof(float));
            for (size_t i = 0; i < (size_t)H * NE; ++i) gk[i] = bf16_round(rnd());
            for (size_t i = 0; i < H; ++i)
                for (size_t e = 0; e < NE; ++e) L->gate[e * H + i] = gk[i * NE + e];
            w_bf16(&w, KEY("feed_forward.gate_kernel"), gk, H, NE);
            free(gk);
            w_f32(&w, KEY("feed_forward.router_bias"), vec_fill(L->rbias, NE, 0.0f, 0.2f), NE, 0);
            L->enorm = malloc((size_t)NE * H * sizeof(float));
            w_f32(&w, KEY("feed_forward.expert_output_norm.scale"),
                  vec_fill(L->enorm, (size_t)NE * H, 1.0f, 0.3f), NE, H);
            L->sup = gen_exl3(&w, KEY("feed_forward.shared_up_proj"), H, SI, 6);
            L->sdown = gen_exl3(&w, KEY("feed_forward.shared_down_proj"), SI, H, 6);
            w_f32(&w, KEY("feed_forward.shared_expert_output_norm.scale"),
                  vec_fill(L->snorm, H, 1.0f, 0.3f), H, 0);
            unsigned up_bits = l & 1 ? 3 : 2, dn_bits = l & 1 ? 3 : 4;
            for (unsigned e = 0; e < NE; ++e) {
                if (var->hf_shards)
                    snprintf(name, sizeof(name), "layers.%u.feed_forward.experts.%u.up_proj", l, e);
                else
                    snprintf(name, sizeof(name), "layers.%u.feed_forward.up_proj.%u", l, e);
                char key[160];
                strcpy(key, name);
                L->eup[e] = gen_exl3(&w, key, H, MI, up_bits);
                if (var->hf_shards)
                    snprintf(key, sizeof(key), "layers.%u.feed_forward.experts.%u.down_proj", l, e);
                else
                    snprintf(key, sizeof(key), "layers.%u.feed_forward.down_proj.%u", l, e);
                L->edn[e] = gen_exl3(&w, key, MI, H, dn_bits);
            }
        }
#undef KEY
        if (var->hf_shards) snprintf(file, sizeof(file), "model-%05u-of-00007.safetensors", l + 2);
        else snprintf(file, sizeof(file), "layer-%03u.safetensors", l);
        w_save(&w, dir, file);
    }

    if (var->patch_dir) {
        /* The same generator calls as a model built with these seeds. */
        rng_state = var->wo_seed_layer2;
        free(gen_exl3(&patch, "layers.2.attention.wo", NH * HD, H, 6));
        w_save(&patch, var->patch_dir, "patch.safetensors");
    }
}

static void ref_free(Ref *r)
{
    free(r->embd); free(r->head);
    for (unsigned l = 0; l < NL; ++l) {
        RefLayer *L = &r->layers[l];
        free(L->wqkv); free(L->wo); free(L->up); free(L->down); free(L->gate);
        free(L->enorm); free(L->sup); free(L->sdown);
        for (unsigned e = 0; e < NE; ++e) { free(L->eup[e]); free(L->edn[e]); }
    }
}

/* ─── naive reference forward ───────────────────────────────────────────── */

static void mv(const float *w, size_t out, size_t in, const float *x, float *y)
{
    for (size_t o = 0; o < out; ++o) {
        double acc = 0.0;
        for (size_t i = 0; i < in; ++i) acc += (double)w[o * in + i] * x[i];
        y[o] = (float)acc;
    }
}

static void ref_rms(const float *x, const float *w, size_t n, float *y)
{
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    double inv = 1.0 / sqrt(ss / (double)n + (double)EPS);
    for (size_t i = 0; i < n; ++i) y[i] = (float)(x[i] * inv) * (w ? w[i] : 1.0f);
}

static void ref_blend(const float *branch, const float *norm_w, const float *scale, float *res)
{
    float nb[H];
    ref_rms(branch, norm_w, H, nb);
    for (size_t i = 0; i < H; ++i) {
        double sig = 1.0 / (1.0 + exp(-(double)scale[i]));
        res[i] = (float)(sig * nb[i] + sqrt(1.0 - sig * sig) * res[i]);
    }
}

static void ref_relu2(float *x, size_t n)
{
    for (size_t i = 0; i < n; ++i) x[i] = x[i] > 0 ? x[i] * x[i] : 0.0f;
}

/* Full recompute over T tokens: logits [T][VOCAB]. */
static float *ref_forward(const Ref *r, const uint32_t *tokens, size_t T)
{
    float *res = malloc(T * H * sizeof(float)), *x = malloc(T * H * sizeof(float));
    float *q = malloc(T * NH * HD * sizeof(float)), *k = malloc(T * NKV * HD * sizeof(float));
    float *v = malloc(T * NKV * HD * sizeof(float)), *score = malloc(T * sizeof(float));
    float *logits = malloc(T * VOCAB * sizeof(float));
    for (size_t t = 0; t < T; ++t) {
        memcpy(res + t * H, r->embd + (size_t)tokens[t] * H, H * sizeof(float));
        ref_rms(res + t * H, r->layers[0].attn_norm, H, x + t * H);
    }
    for (unsigned l = 0; l < NL; ++l) {
        const RefLayer *L = &r->layers[l];
        bool local = (l + 1) % GEVERY != 0;
        for (size_t t = 0; t < T; ++t) {
            float qkv[QKV];
            mv(L->wqkv, QKV, H, x + t * H, qkv);
            for (unsigned a = 0; a < NH + NKV; ++a) {
                float *hv = qkv + a * HD;
                ref_rms(hv, a < NH ? L->q_norm : L->k_norm, HD, hv);
                if (local)
                    for (unsigned i = 0; i < HD / 2; ++i) {
                        float ang = (float)t * (float)pow(THETA, -2.0 * i / HD);
                        float c = cosf(ang), s = sinf(ang), x1 = hv[2 * i], x2 = hv[2 * i + 1];
                        hv[2 * i] = x1 * c - x2 * s;
                        hv[2 * i + 1] = x2 * c + x1 * s;
                    }
            }
            memcpy(q + t * NH * HD, qkv, NH * HD * sizeof(float));
            memcpy(k + t * NKV * HD, qkv + NH * HD, NKV * HD * sizeof(float));
            memcpy(v + t * NKV * HD, qkv + (NH + NKV) * HD, NKV * HD * sizeof(float));
        }
        for (size_t t = 0; t < T; ++t) {
            float attn[NH * HD] = {0}, branch[H];
            size_t lo = local && t + 1 > WINDOW ? t + 1 - WINDOW : 0;
            double sc = (1.0 / sqrt((double)HD)) * (local ? 1.0 : GSCALE);
            for (unsigned a = 0; a < NH; ++a) {
                unsigned g = a / (NH / NKV);
                double mx = -1e30, sum = 0.0;
                for (size_t j = lo; j <= t; ++j) {
                    double d = 0.0;
                    for (unsigned e = 0; e < HD; ++e)
                        d += (double)q[t * NH * HD + a * HD + e] * k[j * NKV * HD + g * HD + e];
                    score[j] = (float)(d * sc);
                    if (score[j] > mx) mx = score[j];
                }
                for (size_t j = lo; j <= t; ++j) sum += exp(score[j] - mx);
                for (size_t j = lo; j <= t; ++j) {
                    float p = (float)(exp(score[j] - mx) / sum);
                    for (unsigned e = 0; e < HD; ++e)
                        attn[a * HD + e] += p * v[j * NKV * HD + g * HD + e];
                }
            }
            mv(L->wo, H, NH * HD, attn, branch);
            ref_blend(branch, L->pan, L->ars, res + t * H);
            float fin[H];
            ref_rms(res + t * H, L->ffn_norm, H, fin);

            if (l == 0) {
                float mid[FDI];
                mv(L->up, FDI, H, fin, mid);
                ref_relu2(mid, FDI);
                mv(L->down, H, FDI, mid, branch);
            } else {
                float mid[SI], y[H], yn[H];
                mv(L->sup, SI, H, fin, mid);
                ref_relu2(mid, SI);
                mv(L->sdown, H, SI, mid, y);
                ref_rms(y, L->snorm, H, branch);
                float sig[NE], biased[NE];
                bool used[NE] = {false};
                unsigned pick[TOPK];
                double wsum = 0.0;
                for (unsigned e = 0; e < NE; ++e) {
                    float lg;
                    mv(L->gate + (size_t)e * H, 1, H, fin, &lg);
                    sig[e] = (float)(1.0 / (1.0 + exp(-(double)lg)));
                    biased[e] = sig[e] + L->rbias[e];
                }
                for (unsigned n = 0; n < TOPK; ++n) {
                    int best = -1;
                    for (unsigned e = 0; e < NE; ++e)
                        if (!used[e] && (best < 0 || biased[e] > biased[best])) best = (int)e;
                    used[best] = true;
                    pick[n] = (unsigned)best;
                    wsum += sig[best];
                }
                for (unsigned n = 0; n < TOPK; ++n) {
                    unsigned e = pick[n];
                    float em[MI];
                    mv(L->eup[e], MI, H, fin, em);
                    ref_relu2(em, MI);
                    mv(L->edn[e], H, MI, em, y);
                    ref_rms(y, L->enorm + (size_t)e * H, H, yn);
                    float wgt = (float)(sig[e] / wsum) * RSCALE;
                    for (unsigned i = 0; i < H; ++i) branch[i] += wgt * yn[i];
                }
            }
            ref_blend(branch, L->pfn, L->frs, res + t * H);
            ref_rms(res + t * H, l + 1 < NL ? r->layers[l + 1].attn_norm : r->norm, H, x + t * H);
        }
    }
    for (size_t t = 0; t < T; ++t) mv(r->head, VOCAB, H, x + t * H, logits + t * VOCAB);
    free(res); free(x); free(q); free(k); free(v); free(score);
    return logits;
}

/* ─── helpers ───────────────────────────────────────────────────────────── */

static void make_dir(char *out, size_t cap)
{
    snprintf(out, cap, "/tmp/oc_ergo_XXXXXX");
    cr_assert_not_null(mkdtemp(out));
}

static void remove_dir(const char *dir)
{
    DIR *d = opendir(dir);
    if (!d) return;
    for (struct dirent *e; (e = readdir(d));) {
        char path[512];
        if (e->d_name[0] == '.') continue;
        snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
        unlink(path);
    }
    closedir(d);
    rmdir(dir);
}

static void tokens_fill(uint32_t *t, size_t n, uint32_t seed)
{
    rng_state = seed;
    for (size_t i = 0; i < n; ++i) t[i] = rnd_u32() % (VOCAB - 1);   /* never EOS */
}

static size_t argmax(const float *x, size_t n)
{
    size_t b = 0;
    for (size_t i = 1; i < n; ++i) if (x[i] > x[b]) b = i;
    return b;
}

static void assert_logits_close(const float *got, const float *want, const char *what, size_t t)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < VOCAB; ++i) {
        num += ((double)got[i] - want[i]) * ((double)got[i] - want[i]);
        den += (double)want[i] * want[i];
    }
    cr_assert(isfinite(num) && den > 0.0, "%s token %zu: degenerate logits", what, t);
    cr_assert(sqrt(num / den) < 2e-3, "%s token %zu: relative error %g", what, t, sqrt(num / den));
    cr_assert_eq(argmax(got, VOCAB), argmax(want, VOCAB), "%s token %zu: argmax", what, t);
}

static OcErgoModel *load(const char *dir, uint64_t ram_slots, uint32_t dev_slots, bool preload,
                         const char *patch)
{
    OcErgoLoadOptions opt;
    oc_ergo_load_options_init(&opt);
    opt.cache.io_threads = 3;
    opt.cache.read_chunk_bytes = 4096;
    opt.cache.ram_bytes = ram_slots * ROW_BYTES;
    opt.cache.n_devices = dev_slots ? 1 : 0;
    opt.cache.device_bytes[0] = (uint64_t)dev_slots * ROW_BYTES;
    opt.preload = preload;
    opt.patch_file = patch;
    OcErgoModel *m = NULL;
    cr_assert_eq(oc_ergo_load(dir, &opt, &m), OC_OK);
    const uint32_t dev = dev_slots < NE ? dev_slots : NE;
    const uint64_t ram = ram_slots < NE - dev ? ram_slots : NE - dev;
    cr_assert_eq(oc_expert_tier_device_slots(oc_ergo_expert_cache(m), 0), dev);
    cr_assert_eq(oc_expert_tier_ram_slots(oc_ergo_expert_cache(m)), ram);
    return m;
}

/* ─── kernels and config ────────────────────────────────────────────────── */

Test(ergo, config_parse)
{
    OcErgoConfig c;
    cr_assert_eq(oc_ergo_config_parse(CONFIG_JSON, sizeof(CONFIG_JSON) - 1, &c), OC_OK);
    cr_assert_eq(c.hidden_size, H);
    cr_assert_eq(c.n_layers, NL);
    cr_assert_eq(c.n_experts, NE);
    cr_assert_eq(c.top_k, TOPK);
    cr_assert_eq(c.local_window, WINDOW);
    cr_assert_eq(c.codebook, 2);
    cr_assert_eq(c.n_eos, 1);
    cr_assert_eq(c.eos[0], EOS);
    cr_assert_float_eq(c.global_scale, GSCALE, 1e-6);
    cr_assert_float_eq(c.routed_scale, RSCALE, 1e-6);
    cr_assert(oc_ergo_layer_is_local(&c, 0));
    cr_assert(!oc_ergo_layer_is_local(&c, 1));
    cr_assert(!oc_ergo_layer_is_local(&c, 3));

    /* null means "unset", as in the released configs */
    static const char nulls[] =
        "{\"num_experts\":4,\"num_experts_per_tok\":2,\"moe_intermediate_size\":128,"
        "\"shared_intermediate_size\":128,\"first_dense_intermediate_size\":128,"
        "\"global_attention_scale\":null,\"moe_routed_scaling_factor\":null,"
        "\"eos_token_id\":[7,9]}";
    cr_assert_eq(oc_ergo_config_parse(nulls, sizeof(nulls) - 1, &c), OC_OK);
    cr_assert_float_eq(c.global_scale, 1.0f, 0);
    cr_assert_float_eq(c.routed_scale, 1.0f, 0);
    cr_assert_eq(c.n_eos, 2);
    cr_assert_eq(c.eos[1], 9);
    cr_assert_eq(c.global_every, 4);
    cr_assert_eq(c.local_window, 512);

#define BAD(text) cr_assert_neq(oc_ergo_config_parse(text, sizeof(text) - 1, &c), OC_OK, text)
    BAD("[]");
    BAD("{\"hidden_size\":0}");
    BAD("{\"num_attention_heads\":6,\"num_key_value_heads\":4}");
    BAD("{\"head_dim\":31}");
    BAD("{\"num_experts\":4,\"num_experts_per_tok\":5,\"moe_intermediate_size\":128,"
        "\"shared_intermediate_size\":128,\"first_dense_intermediate_size\":128}");
    BAD("{\"num_experts\":4}");
    BAD("{\"vocab_size\":-1}");
    BAD("{\"eos_token_id\":[1.5]}");
    BAD("{\"quantization_config\":{\"codebook\":\"nope\"}}");
    BAD("{\"global_attention_every_n_layers\":0}");
#undef BAD
    cr_assert_neq(oc_ergo_config_parse(NULL, 0, &c), OC_OK);
}

Test(ergo, kv_plan_matches_hybrid_layout)
{
    /* The released 1.1T configuration. */
    OcErgoConfig c = {.n_layers = 64, .n_kv_heads = 8, .head_dim = 128, .global_every = 4,
                      .local_window = 512};
    OcErgoKvPlan p;
    oc_ergo_kv_plan(&c, 65536, 1, 2, &p);
    cr_assert_eq(p.n_global, 16);
    cr_assert_eq(p.n_local, 48);
    cr_assert_eq(p.row_bytes, 4096);
    cr_assert_eq(p.global_bytes, 4ull << 30);        /* 16 layers x 64K tokens  */
    cr_assert_eq(p.local_bytes, 120ull << 20);       /* 48 layers x (window + two batches) */
    cr_assert_eq(p.total_bytes, p.global_bytes + p.local_bytes);
    cr_assert_eq(p.uniform_bytes, 16ull << 30);
    oc_ergo_kv_plan(&c, 100, 3, 4, &p);
    cr_assert_eq(p.local_tokens, 300);
    cr_assert_eq(p.total_bytes, p.uniform_bytes);    /* shorter than the window */

    cr_assert_float_eq(oc_ergo_swa_ratio(4096), 0.8f, 0);
    cr_assert_float_eq(oc_ergo_swa_ratio(8192), 0.5f, 0);
    cr_assert_float_eq(oc_ergo_swa_ratio(65536), 0.0625f, 0);
    cr_assert_float_eq(oc_ergo_swa_ratio(131072), 0.03125f, 0);
    cr_assert_float_eq(oc_ergo_swa_ratio(1u << 20), 0.03f, 0);
}

Test(ergo, residual_coefficients_stay_on_unit_circle)
{
    const float s[6] = {-30.0f, -1.0f, 0.0f, 0.999f, 1.0f, 40.0f};
    float b[6], r[6];
    oc_ergo_residual_coefficients(s, 6, b, r);
    for (int i = 0; i < 6; ++i)
        cr_assert_float_eq((double)b[i] * b[i] + (double)r[i] * r[i], 1.0, 1e-6, "s=%g", s[i]);
    cr_assert_float_eq(b[2], 0.5f, 1e-7);
    /* 1 - sigmoid(40)^2 underflows to 0 in the direct form. */
    cr_assert(r[5] > 0.0f);
    cr_assert_float_eq(r[5], sqrtf(2.0f) * expf(-20.0f), 1e-12);
    cr_assert_float_eq(r[3], r[4], 1e-3);
}

Test(ergo, fused_kernels_match_unfused)
{
    enum { N = 96 };
    float branch[N], res[N], bw[N], bc[N], rc[N], nw[N], scale[N], out[N], next[N], acc[N];
    rng_state = 99;
    for (int i = 0; i < N; ++i) {
        branch[i] = 3.0f * rnd(); res[i] = rnd(); bw[i] = 1.0f + 0.1f * rnd();
        nw[i] = 1.0f + 0.1f * rnd(); scale[i] = rnd(); acc[i] = 0.25f;
    }
    oc_ergo_residual_coefficients(scale, N, bc, rc);
    oc_ergo_norm_residual_norm(branch, res, bw, bc, rc, nw, 1e-6f, N, out, next);
    double ss = 0.0, ss2 = 0.0;
    for (int i = 0; i < N; ++i) ss += (double)branch[i] * branch[i];
    float want[N];
    for (int i = 0; i < N; ++i) {
        want[i] = bc[i] * (float)(branch[i] / sqrt(ss / N + 1e-6)) * bw[i] + rc[i] * res[i];
        ss2 += (double)want[i] * want[i];
    }
    for (int i = 0; i < N; ++i) {
        cr_assert_float_eq(out[i], want[i], 1e-5);
        cr_assert_float_eq(next[i], (float)(want[i] / sqrt(ss2 / N + 1e-6)) * nw[i], 1e-5);
    }
    /* res_out may alias res */
    oc_ergo_norm_residual_norm(branch, res, bw, bc, rc, nw, 1e-6f, N, res, next);
    cr_assert_eq(memcmp(res, out, sizeof(out)), 0);

    oc_ergo_rmsnorm_scale_weighted_add(branch, scale, 0.5f, 1e-6f, N, acc);
    for (int i = 0; i < N; ++i)
        cr_assert_float_eq(acc[i], 0.25f + 0.5f * (float)(branch[i] / sqrt(ss / N + 1e-6)) * scale[i],
                           1e-5);

    float x[4] = {-2.0f, 0.0f, 0.5f, 3.0f};
    oc_ergo_relu2_inplace(x, 4);
    cr_assert_float_eq(x[0], 0.0f, 0);
    cr_assert_float_eq(x[2], 0.25f, 0);
    cr_assert_float_eq(x[3], 9.0f, 0);
}

Test(ergo, router_picks_biased_top_k)
{
    /* sigmoid scores .5 .73 .27 .88; the bias lifts expert 2 over expert 0 */
    const float logits[4] = {0.0f, 1.0f, -1.0f, 2.0f}, bias[4] = {0.0f, 0.0f, 0.3f, -0.5f};
    uint32_t ids[3];
    float w[3];
    oc_ergo_route(logits, bias, 4, 3, 2.0f, ids, w);
    cr_assert_eq(ids[0], 1);
    cr_assert_eq(ids[1], 2);
    cr_assert_eq(ids[2], 0);
    const float s1 = 1.0f / (1.0f + expf(-1.0f)), s2 = 1.0f / (1.0f + expf(1.0f)), s0 = 0.5f;
    cr_assert_float_eq(w[0], 2.0f * s1 / (s1 + s2 + s0), 1e-6);
    cr_assert_float_eq(w[0] + w[1] + w[2], 2.0f, 1e-6);   /* weights use the unbiased scores */
    oc_ergo_route(logits, NULL, 4, 1, 1.0f, ids, w);
    cr_assert_eq(ids[0], 3);
    cr_assert_float_eq(w[0], 1.0f, 1e-6);
}

Test(ergo, ngram_drafter_copies_earlier_continuation)
{
    const uint32_t hist[9] = {5, 6, 7, 8, 9, 1, 5, 6, 7};
    OcErgoNgramDrafter d = {.ngram = 3};
    uint32_t out[8];
    /* "6 7 8" (anchor 8) occurred at 1..3; what followed is 9 1 5 6 7 8 */
    cr_assert_eq(oc_ergo_ngram_draft(&d, hist, 9, 8, 4, out), 4);
    cr_assert_eq(out[0], 9);
    cr_assert_eq(out[1], 1);
    cr_assert_eq(out[3], 6);
    cr_assert_eq(oc_ergo_ngram_draft(&d, hist, 9, 8, 8, out), 6);
    cr_assert_eq(out[5], 8);   /* the copy may run up to the anchor itself */
    cr_assert_eq(oc_ergo_ngram_draft(&d, hist, 9, 4, 4, out), 0, "no earlier match");
    cr_assert_eq(oc_ergo_ngram_draft(&d, hist, 2, 7, 4, out), 0, "history too short");
    cr_assert_eq(oc_ergo_ngram_draft(NULL, hist, 9, 8, 0, out), 0);
}

/* ─── model ─────────────────────────────────────────────────────────────── */

static void check_against_reference(bool hf_shards)
{
    enum { T = 90, CTX = 128 };
    char dir[64];
    make_dir(dir, sizeof(dir));
    Ref ref;
    Variant var = {.hf_shards = hf_shards, .seed = hf_shards ? 4242u : 1717u};
    gen_model(dir, &var, &ref);
    cr_assert(oc_ergo_dir_is_ergo(dir));

    uint32_t tokens[T];
    tokens_fill(tokens, T, 31337);
    float *want = ref_forward(&ref, tokens, T);

    /* Two cached experts per layer out of six: most lookups stream from disk. */
    OcErgoModel *m = load(dir, 2, 0, false, NULL);
    cr_assert_not_null(oc_ergo_expert_cache(m));
    OcErgoSession *s = NULL;
    cr_assert_eq(oc_ergo_session_new(m, CTX, NULL, 0, &s), OC_OK);

    /* Token by token: every position, the local ring wrapping past 68 rows. */
    float *logits = malloc((size_t)OC_ERGO_MAX_BATCH * VOCAB * sizeof(float));
    for (size_t t = 0; t < T; ++t) {
        cr_assert_eq(oc_ergo_forward(s, &tokens[t], 1, logits, false), OC_OK);
        assert_logits_close(logits, want + t * VOCAB, "decode", t);
    }
    cr_assert_eq(oc_ergo_session_pos(s), T);

    /* Batched: 64 + 26 tokens, all rows of the second call. */
    oc_ergo_session_reset(s);
    cr_assert_eq(oc_ergo_forward(s, tokens, 64, logits, false), OC_OK);
    assert_logits_close(logits, want + 63 * VOCAB, "batch", 63);
    cr_assert_eq(oc_ergo_forward(s, tokens + 64, T - 64, logits, true), OC_OK);
    for (size_t t = 64; t < T; ++t)
        assert_logits_close(logits + (t - 64) * VOCAB, want + t * VOCAB, "batch", t);

    /* Rolling a call back and replaying its tail one token at a time. */
    cr_assert_eq(oc_ergo_rollback(s, 10), OC_OK);
    cr_assert_eq(oc_ergo_session_pos(s), 74);
    for (size_t t = 74; t < T; ++t) {
        cr_assert_eq(oc_ergo_forward(s, &tokens[t], 1, logits, false), OC_OK);
        assert_logits_close(logits, want + t * VOCAB, "replay", t);
    }

    oc_ergo_session_reset(s);
    cr_assert_eq(oc_ergo_prefill(s, tokens, T, logits), OC_OK);
    assert_logits_close(logits, want + (T - 1) * VOCAB, "prefill", T - 1);

    OcExpertTierStats st;
    oc_expert_tier_stats(oc_ergo_expert_cache(m), &st);
    cr_assert(st.disk_reads > 0);
    cr_assert(st.ram_hits > 0);

    free(logits);
    free(want);
    oc_ergo_session_free(s);
    oc_ergo_free(m);
    ref_free(&ref);
    remove_dir(dir);
}

Test(ergo, ergoq1_layout_matches_reference) { check_against_reference(false); }
Test(ergo, hf_shard_layout_matches_reference) { check_against_reference(true); }

Test(ergo, cache_tiers_do_not_change_results)
{
    enum { T = 24 };
    char dir[64];
    make_dir(dir, sizeof(dir));
    Ref ref;
    Variant var = {.seed = 555u};
    gen_model(dir, &var, &ref);
    uint32_t tokens[T];
    tokens_fill(tokens, T, 808);

    float *base = NULL;
    const struct { uint64_t ram; uint32_t dev; bool preload; } cases[4] = {
        {1, 0, false},    /* one RAM slot: nearly everything streams */
        {2, 2, false},    /* device + RAM, promotions under way      */
        {64, 0, true},    /* everything preloaded into RAM           */
        {64, 3, true},    /* preloaded across device and RAM         */
    };
    for (int ci = 0; ci < 4; ++ci) {
        OcErgoModel *m = load(dir, cases[ci].ram, cases[ci].dev, cases[ci].preload, NULL);
        OcErgoSession *s = NULL;
        cr_assert_eq(oc_ergo_session_new(m, 64, NULL, 0, &s), OC_OK);
        float *all = malloc((size_t)T * VOCAB * sizeof(float));
        for (size_t t = 0; t < T; ++t)
            cr_assert_eq(oc_ergo_forward(s, &tokens[t], 1, all + t * VOCAB, false), OC_OK);
        OcExpertTierStats st;
        oc_expert_tier_stats(oc_ergo_expert_cache(m), &st);
        if (cases[ci].preload) {
            cr_assert(oc_expert_tier_all_in_memory(oc_ergo_expert_cache(m)));
            cr_assert_eq(st.disk_reads, 0, "case %d", ci);
        } else {
            cr_assert(st.disk_reads > 0, "case %d", ci);
        }
        if (!base) base = all;
        else {
            cr_assert_eq(memcmp(base, all, (size_t)T * VOCAB * sizeof(float)), 0, "case %d", ci);
            free(all);
        }
        oc_ergo_session_free(s);
        oc_ergo_free(m);
    }
    free(base);
    ref_free(&ref);
    remove_dir(dir);
}

Test(ergo, worker_threads_do_not_change_results)
{
    enum { T = 40 };
    char dir[64];
    make_dir(dir, sizeof(dir));
    Ref ref;
    Variant var = {.hf_shards = true, .seed = 6060u};
    gen_model(dir, &var, &ref);
    uint32_t tokens[T];
    tokens_fill(tokens, T, 17);
    float *want = ref_forward(&ref, tokens, T);

    float *runs[2];
    for (int r = 0; r < 2; ++r) {
        cr_assert_eq(oc_parallel_set_threads(r ? 4 : 1), OC_OK);
        OcErgoModel *m = load(dir, 2, 1, false, NULL);
        OcErgoSession *s = NULL;
        cr_assert_eq(oc_ergo_session_new(m, 64, NULL, 0, &s), OC_OK);
        runs[r] = malloc((size_t)T * VOCAB * sizeof(float));
        /* A wide call, then single tokens: both paths under the pool. */
        cr_assert_eq(oc_ergo_forward(s, tokens, 24, runs[r], true), OC_OK);
        for (size_t t = 24; t < T; ++t)
            cr_assert_eq(oc_ergo_forward(s, &tokens[t], 1, runs[r] + t * VOCAB, false), OC_OK);
        for (size_t t = 0; t < T; ++t)
            assert_logits_close(runs[r] + t * VOCAB, want + t * VOCAB, r ? "4 threads" : "1 thread", t);
        oc_ergo_session_free(s);
        oc_ergo_free(m);
    }
    cr_assert_eq(memcmp(runs[0], runs[1], (size_t)T * VOCAB * sizeof(float)), 0);
    cr_assert_eq(oc_parallel_set_threads(1), OC_OK);
    oc_parallel_shutdown();
    free(runs[0]); free(runs[1]); free(want);
    ref_free(&ref);
    remove_dir(dir);
}

Test(ergo, patch_file_overrides_checkpoint_tensors)
{
    enum { T = 12 };
    char dir_a[64], dir_b[64], patch[128];
    make_dir(dir_a, sizeof(dir_a));
    make_dir(dir_b, sizeof(dir_b));
    Ref ref_a, ref_b;
    Variant a = {.seed = 2024u}, b = {.seed = 2024u, .wo_seed_layer2 = 77u};
    gen_model(dir_a, &a, &ref_a);
    /* B differs from A only in layer 2's attention.wo; the patch carries it. */
    b.patch_dir = dir_b;
    gen_model(dir_b, &b, &ref_b);
    snprintf(patch, sizeof(patch), "%s/patch.safetensors", dir_b);
    char moved[160];
    snprintf(moved, sizeof(moved), "%s.keep", patch);   /* out of B's own scan */
    cr_assert_eq(rename(patch, moved), 0);

    uint32_t tokens[T];
    tokens_fill(tokens, T, 5);
    float la[VOCAB], lb[VOCAB], lp[VOCAB];
    OcErgoModel *models[3] = {load(dir_a, 8, 0, false, NULL), load(dir_b, 8, 0, false, NULL),
                              load(dir_a, 8, 0, false, moved)};
    float *outs[3] = {la, lb, lp};
    for (int i = 0; i < 3; ++i) {
        OcErgoSession *s = NULL;
        cr_assert_eq(oc_ergo_session_new(models[i], 32, NULL, 0, &s), OC_OK);
        cr_assert_eq(oc_ergo_prefill(s, tokens, T, outs[i]), OC_OK);
        oc_ergo_session_free(s);
        oc_ergo_free(models[i]);
    }
    cr_assert_neq(memcmp(la, lb, sizeof(la)), 0, "the edit must matter");
    cr_assert_eq(memcmp(lp, lb, sizeof(lp)), 0, "A + patch == B");

    OcErgoLoadOptions opt;
    oc_ergo_load_options_init(&opt);
    opt.patch_file = "/nonexistent/patch.safetensors";
    OcErgoModel *m = NULL;
    cr_assert_neq(oc_ergo_load(dir_a, &opt, &m), OC_OK);
    cr_assert_null(m);

    unlink(moved);
    ref_free(&ref_a);
    ref_free(&ref_b);
    remove_dir(dir_a);
    remove_dir(dir_b);
}

/* ─── generation ────────────────────────────────────────────────────────── */

typedef struct Sink { uint32_t tok[64]; uint32_t n, stop_at; } Sink;
static bool sink_cb(uint32_t token, void *user)
{
    Sink *s = user;
    s->tok[s->n++] = token;
    return !s->stop_at || s->n < s->stop_at;
}

/* Replays a known continuation: every draft is right. */
typedef struct Oracle { const uint32_t *full; size_t n_full, n_prompt; } Oracle;
static uint32_t oracle_draft(void *user, const uint32_t *hist, size_t n_hist, uint32_t anchor,
                             uint32_t n_max, uint32_t *out)
{
    const Oracle *o = user;
    (void)hist;
    size_t at = n_hist - o->n_prompt;   /* index of the anchor in the continuation */
    cr_assert_eq(o->full[at], anchor);
    uint32_t n = 0;
    while (n < n_max && at + 1 + n < o->n_full) { out[n] = o->full[at + 1 + n]; n++; }
    return n;
}

/* Always wrong in the first slot, and claims more than it was offered. */
static uint32_t junk_draft(void *user, const uint32_t *hist, size_t n_hist, uint32_t anchor,
                           uint32_t n_max, uint32_t *out)
{
    const Oracle *o = user;
    (void)hist;
    size_t at = n_hist - o->n_prompt;
    uint32_t truth = at + 1 < o->n_full ? o->full[at + 1] : anchor;
    for (uint32_t i = 0; i < n_max; ++i) out[i] = (truth + 1u + i) % (VOCAB - 1);
    return n_max + 5;
}

Test(ergo, speculative_generation_is_lossless)
{
    enum { NP = 6, NGEN = 20 };
    char dir[64];
    make_dir(dir, sizeof(dir));
    Ref ref;
    Variant var = {.hf_shards = true, .seed = 909u};
    gen_model(dir, &var, &ref);
    OcErgoModel *m = load(dir, 3, 1, false, NULL);
    const uint32_t taps[2] = {1, 4};
    OcErgoSession *s = NULL;
    cr_assert_eq(oc_ergo_session_new(m, 64, taps, 2, &s), OC_OK);
    uint32_t prompt[NP];
    tokens_fill(prompt, NP, 12);

    Sink plain = {0}, spec = {0}, junk = {0}, gram = {0}, cut = {0};
    OcErgoGenStats st;
    cr_assert_eq(oc_ergo_generate(s, prompt, NP, NGEN, NULL, NULL, 0, sink_cb, &plain, &st), OC_OK);
    cr_assert_eq(plain.n, NGEN);
    cr_assert_eq(st.emitted, NGEN);
    cr_assert_eq(st.rounds, NGEN);
    cr_assert_eq(st.drafted, 0);

    /* The greedy continuation agrees with the reference model. */
    uint32_t seq[NP + NGEN];
    memcpy(seq, prompt, sizeof(prompt));
    memcpy(seq + NP, plain.tok, NGEN * sizeof(uint32_t));
    float *want = ref_forward(&ref, seq, NP + NGEN);
    for (size_t i = 0; i < NGEN; ++i)
        cr_assert_eq(argmax(want + (NP - 1 + i) * VOCAB, VOCAB), plain.tok[i], "token %zu", i);
    free(want);

    Oracle oracle = {plain.tok, NGEN, NP};
    cr_assert_eq(oc_ergo_generate(s, prompt, NP, NGEN, oracle_draft, &oracle, 7, sink_cb, &spec,
                                  &st), OC_OK);
    cr_assert_eq(spec.n, NGEN);
    cr_assert_eq(memcmp(spec.tok, plain.tok, NGEN * sizeof(uint32_t)), 0);
    cr_assert_eq(st.accepted, st.drafted);
    cr_assert_eq(st.rounds, 3);          /* 8 + 8 + 4 tokens */
    cr_assert_not_null(oc_ergo_taps(s, 0));

    cr_assert_eq(oc_ergo_generate(s, prompt, NP, NGEN, junk_draft, &oracle, 5, sink_cb, &junk, &st),
                 OC_OK);
    cr_assert_eq(memcmp(junk.tok, plain.tok, NGEN * sizeof(uint32_t)), 0);
    cr_assert_eq(junk.n, NGEN);
    cr_assert_eq(st.accepted, 0);
    cr_assert_eq(st.rounds, NGEN);

    OcErgoNgramDrafter nd = {.ngram = 2};
    cr_assert_eq(oc_ergo_generate(s, prompt, NP, NGEN, oc_ergo_ngram_draft, &nd, 6, sink_cb,
                                  &gram, &st), OC_OK);
    cr_assert_eq(memcmp(gram.tok, plain.tok, NGEN * sizeof(uint32_t)), 0);

    /* A callback that stops mid-block ends generation there. */
    cut.stop_at = 5;
    cr_assert_eq(oc_ergo_generate(s, prompt, NP, NGEN, oracle_draft, &oracle, 7, sink_cb, &cut,
                                  &st), OC_OK);
    cr_assert_eq(cut.n, 5);
    cr_assert_eq(memcmp(cut.tok, plain.tok, 5 * sizeof(uint32_t)), 0);

    oc_ergo_session_free(s);
    oc_ergo_free(m);
    ref_free(&ref);
    remove_dir(dir);
}

Test(ergo, taps_capture_layer_residuals)
{
    char dir[64];
    make_dir(dir, sizeof(dir));
    Ref ref;
    Variant var = {.seed = 31u};
    gen_model(dir, &var, &ref);
    OcErgoModel *m = load(dir, 8, 0, false, NULL);
    const uint32_t taps[2] = {NL - 1, 0}, bad[1] = {NL};
    OcErgoSession *s = NULL, *plain = NULL;
    cr_assert_neq(oc_ergo_session_new(m, 16, bad, 1, &s), OC_OK);
    cr_assert_eq(oc_ergo_session_new(m, 16, taps, 2, &s), OC_OK);
    cr_assert_eq(oc_ergo_session_new(m, 16, NULL, 0, &plain), OC_OK);
    cr_assert_null(oc_ergo_taps(s, 0), "nothing run yet");

    uint32_t tokens[3];
    tokens_fill(tokens, 3, 3);
    float logits[VOCAB];
    cr_assert_eq(oc_ergo_forward(s, tokens, 3, logits, false), OC_OK);
    const float *t2 = oc_ergo_taps(s, 2);
    cr_assert_not_null(t2);
    cr_assert_null(oc_ergo_taps(s, 3));
    cr_assert_null(oc_ergo_taps(plain, 0));
    /* The last layer's residual, normed, is what the head reads. */
    const OcErgoConfig *c = oc_ergo_config(m);
    double ss = 0.0, dot_tap = 0.0;
    for (size_t i = 0; i < H; ++i) ss += (double)t2[i] * t2[i];
    cr_assert(ss > 0.0 && isfinite(ss));
    for (size_t i = 0; i < H; ++i)
        dot_tap += t2[i] / sqrt(ss / H + c->rms_eps) * ref.norm[i] * ref.head[7 * H + i];
    cr_assert_float_eq(dot_tap, logits[7], 2e-3 * (1.0 + fabs(logits[7])));
    /* Tap 1 is layer 0, a different row. */
    cr_assert_neq(memcmp(t2, t2 + H, H * sizeof(float)), 0);

    oc_ergo_session_free(s);
    oc_ergo_session_free(plain);
    oc_ergo_free(m);
    ref_free(&ref);
    remove_dir(dir);
}

Test(ergo, rejects_bad_calls_and_checkpoints)
{
    char dir[64], path[160];
    make_dir(dir, sizeof(dir));
    OcErgoModel *m = NULL;
    cr_assert_neq(oc_ergo_load(dir, NULL, &m), OC_OK, "no config");
    cr_assert(!oc_ergo_dir_is_ergo(dir));
    cr_assert(!oc_ergo_dir_is_ergo("/nonexistent/oc_ergo"));

    Ref ref;
    Variant var = {.seed = 1u};
    gen_model(dir, &var, &ref);
    m = load(dir, 8, 0, false, NULL);
    OcErgoSession *s = NULL;
    cr_assert_neq(oc_ergo_session_new(m, 0, NULL, 0, &s), OC_OK);
    cr_assert_eq(oc_ergo_session_new(m, 4, NULL, 0, &s), OC_OK);
    cr_assert(oc_ergo_session_kv_bytes(s) > 0);
    uint32_t tokens[5] = {1, 2, 3, 4, 5}, big[1] = {VOCAB};
    float logits[VOCAB];
    cr_assert_neq(oc_ergo_forward(s, tokens, 5, logits, false), OC_OK, "past n_ctx");
    cr_assert_neq(oc_ergo_forward(s, big, 1, logits, false), OC_OK, "token out of range");
    cr_assert_neq(oc_ergo_forward(s, tokens, 0, logits, false), OC_OK);
    cr_assert_eq(oc_ergo_session_pos(s), 0);
    cr_assert_eq(oc_ergo_forward(s, tokens, 4, NULL, false), OC_OK);
    cr_assert_neq(oc_ergo_forward(s, tokens, 1, logits, false), OC_OK, "context full");
    cr_assert_neq(oc_ergo_rollback(s, 5), OC_OK);
    cr_assert_eq(oc_ergo_rollback(s, 0), OC_OK);
    cr_assert_eq(oc_ergo_session_pos(s), 0);
    cr_assert_neq(oc_ergo_generate(s, tokens, 0, 4, NULL, NULL, 0, NULL, NULL, NULL), OC_OK);
    oc_ergo_session_free(s);
    oc_ergo_free(m);

    /* A layer file that vanished. */
    snprintf(path, sizeof(path), "%s/layer-003.safetensors", dir);
    cr_assert_eq(unlink(path), 0);
    m = NULL;
    cr_assert_eq(oc_ergo_load(dir, NULL, &m), OC_ERR_MODEL);
    cr_assert_null(m);

    oc_ergo_free(NULL);
    oc_ergo_session_free(NULL);
    ref_free(&ref);
    remove_dir(dir);
}

/* The KV actually allocated follows the hybrid plan: local layers hold a
 * window plus two calls, not the context. */
Test(ergo, session_kv_is_hybrid)
{
    char dir[64];
    make_dir(dir, sizeof(dir));
    Ref ref;
    Variant var = {.seed = 11u};
    gen_model(dir, &var, &ref);
    OcErgoModel *m = load(dir, 8, 0, false, NULL);
    enum { CTX = 4096 };
    OcErgoSession *s = NULL;
    cr_assert_eq(oc_ergo_session_new(m, CTX, NULL, 0, &s), OC_OK);
    const uint64_t row = 2ull * NKV * HD * sizeof(float);
    const uint64_t n_global = 2, n_local = 3;   /* layers 1, 3 / 0, 2, 4 */
    cr_assert_eq(oc_ergo_session_kv_bytes(s),
                 row * (n_global * CTX + n_local * (WINDOW + 2 * OC_ERGO_MAX_BATCH)));
    OcErgoKvPlan p;
    oc_ergo_kv_plan(oc_ergo_config(m), CTX, 1, sizeof(float), &p);
    cr_assert_eq(p.n_global, n_global);
    cr_assert_eq(p.row_bytes, row);
    cr_assert_eq(p.total_bytes, oc_ergo_session_kv_bytes(s));
    cr_assert(oc_ergo_session_kv_bytes(s) < p.uniform_bytes / 2);
    oc_ergo_session_free(s);
    oc_ergo_free(m);
    ref_free(&ref);
    remove_dir(dir);
}

/* ─── CLI ───────────────────────────────────────────────────────────────── */

Test(ergo, cli_parses_and_runs)
{
    char dir[64];
    make_dir(dir, sizeof(dir));
    Ref ref;
    Variant var = {.hf_shards = true, .seed = 73u};
    gen_model(dir, &var, &ref);

    char *argv[] = {"oxidize-c", "ergo", "--model", dir, "--prompt", "3, 14 15\t92",
                    "--n-predict", "6", "--expert-cache-gb", "0.0001", "--io-threads", "2",
                    "--preload", "--draft-max", "3", "--json"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse((int)(sizeof(argv) / sizeof(argv[0])), argv, &ctx));
    cr_assert_eq(ctx.command, OC_CLI_CMD_ERGO);
    cr_assert_str_eq(oc_cli_command_name(ctx.command), "ergo");
    cr_assert(ctx.ergo_preload);
    cr_assert_eq(ctx.ergo_io_threads, 2);
    cr_assert_float_eq(ctx.ergo_cache_gb, 0.0001f, 1e-9);
    cr_assert_null(ctx.ergo_patch);
    cr_assert_eq(oc_cli_command_run(&ctx), OC_OK);

    /* The automatic budget, a patch flag, and ids that are not ids. */
    char *bad_ids[] = {"oxidize-c", "ergo", "--model", dir, "--prompt", "hello"};
    cr_assert(oc_cli_context_parse(6, bad_ids, &ctx));
    cr_assert_float_eq(ctx.ergo_cache_gb, -1.0f, 0);
    cr_assert_neq(oc_cli_command_run(&ctx), OC_OK);
    char *no_fit[] = {"oxidize-c", "ergo", "--model", dir, "--prompt", "1 2 3", "--ctx", "3"};
    cr_assert(oc_cli_context_parse(8, no_fit, &ctx));
    cr_assert_eq(oc_cli_command_run(&ctx), OC_ERR_INVALID_ARG);
    char *no_model[] = {"oxidize-c", "ergo", "--prompt", "1 2 3", "--patch", "p.safetensors"};
    cr_assert(oc_cli_context_parse(6, no_model, &ctx));
    cr_assert_str_eq(ctx.ergo_patch, "p.safetensors");
    cr_assert_eq(oc_cli_command_run(&ctx), OC_ERR_INVALID_ARG);
    char *no_dir[] = {"oxidize-c", "ergo", "--model", "/nonexistent/oc_ergo", "--prompt", "1"};
    cr_assert(oc_cli_context_parse(6, no_dir, &ctx));
    cr_assert_neq(oc_cli_command_run(&ctx), OC_OK);

    ref_free(&ref);
    remove_dir(dir);
}
