/* Direct mapping for Cantina Apex Flash 1. Expert slices can straddle
 * shard boundaries. Only small vectors and absorbed MLA matrices are
 * rearranged on the host, never the entire checkpoint. */
#include "hf.h"
#include "oxidize/json.h"
#include "oxidize/quant.h"
#include "oxidize/safetensors.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SHARDS = 62 };
typedef struct {
    const OcSafetensorsTensor *t;
    const uint8_t *ptr;
} Item;
struct ApexHf {
    OcSafetensorsFile shards[SHARDS];
    Item *index;
    size_t count;
    OcArena *arena;
    bool inspect;
};

static int compare(const void *left, const void *right)
{
    return strcmp(((const Item *)left)->t->name, ((const Item *)right)->t->name);
}

void apex_hf_close(ApexHf *hf)
{
    if (!hf) return;
    for (int i = 0; i < SHARDS; i++)
        oc_safetensors_close(&hf->shards[i]);
    oc_arena_free(hf->arena);
    free(hf->index);
    free(hf);
}

OcError apex_hf_open(const char *dir, bool inspect, ApexHf **out)
{
    *out = NULL;
    ApexHf *hf = calloc(1, sizeof *hf);
    if (!hf) return OC_ERR_OOM;
    hf->inspect = inspect;
    hf->arena = oc_arena_new(1 << 20);
    if (!hf->arena) goto oom;
    for (int i = 0; i < SHARDS; i++) {
        char path[4096];
        int n =
            snprintf(path, sizeof path, "%s/model-%05d-of-%05d.safetensors", dir, i + 1, SHARDS);
        if (n < 0 || (size_t)n >= sizeof path) goto invalid;
        OcSafetensorsFile *file = &hf->shards[i];
        OcError e = oc_safetensors_open(path, file);
        if (e != OC_OK) {
            fprintf(stderr, "apex: unable to read %s\n", path);
            apex_hf_close(hf);
            return e;
        }
        if (file->n_tensors > 100000 - hf->count) goto invalid;
        hf->count += file->n_tensors;
    }
    hf->index = calloc(hf->count, sizeof(Item));
    if (!hf->index) goto oom;
    size_t n = 0;
    for (int i = 0; i < SHARDS; i++) {
        OcSafetensorsFile *file = &hf->shards[i];
        uint64_t span = file->file_size - file->data_start;
        for (size_t j = 0; j < file->n_tensors; j++) {
            const OcSafetensorsTensor *t = file->tensors + j;
            if (t->data_offset > span || t->data_length > span - t->data_offset) goto invalid;
            hf->index[n++] = (Item){t, (const uint8_t *)file->raw_data + t->data_offset};
        }
    }
    qsort(hf->index, n, sizeof(Item), compare);
    for (size_t j = 1; j < n; j++)
        if (!compare(hf->index + j - 1, hf->index + j)) goto invalid;
    fprintf(stderr, "apex: %d SafeTensors files mapped, %zu tensors\n", SHARDS, n);
    *out = hf;
    return OC_OK;
invalid:
    apex_hf_close(hf);
    return OC_ERR_FORMAT;
oom:
    apex_hf_close(hf);
    return OC_ERR_OOM;
}

static const Item *lookup(const ApexHf *hf, int layer, const char *name, int x, int y, int z)
{
    OcSafetensorsTensor key = {0};
    if (layer < 0)
        snprintf(key.name, sizeof key.name, "%s", name);
    else
        snprintf(key.name, sizeof key.name, "model.language_model.layers.%d.%s", layer, name);
    Item search = {&key, NULL};
    const Item *it = bsearch(&search, hf->index, hf->count, sizeof(Item), compare);
    if (!it) return NULL;
    const OcSafetensorsTensor *t = it->t;
    int dims = z > 1 ? 3 : y > 1 ? 2 : 1;
    int bytes = !strcmp(t->dtype, "BF16") ? 2 : !strcmp(t->dtype, "F32") ? 4 : 0;
    if (!bytes || t->n_dims != (unsigned)dims || t->shape[dims - 1] != (unsigned)x ||
        (dims >= 2 && t->shape[dims - 2] != (unsigned)y) ||
        (dims == 3 && t->shape[0] != (unsigned)z) || t->data_length != (size_t)bytes * x * y * z ||
        (uintptr_t)it->ptr % bytes)
        return NULL;
    return it;
}

static const char *source_name(const char *name)
{
    static const struct {
        const char *role, *source;
    } names[] = {{"token_embd.weight", "model.language_model.embed_tokens.weight"},
                 {"output.weight", "lm_head.weight"},
                 {"output_norm.weight", "model.language_model.norm.weight"},
                 {"hc_attn_fn.weight", "hc_attn_fn"},
                 {"hc_attn_base.weight", "hc_attn_base"},
                 {"hc_attn_scale.weight", "hc_attn_scale"},
                 {"hc_ffn_fn.weight", "hc_ffn_fn"},
                 {"hc_ffn_base.weight", "hc_ffn_base"},
                 {"hc_ffn_scale.weight", "hc_ffn_scale"},
                 {"attn_norm.weight", "input_layernorm.weight"},
                 {"ffn_norm.weight", "post_attention_layernorm.weight"},
                 {"kda_q.weight", "self_attn.q_proj.weight"},
                 {"kda_k.weight", "self_attn.k_proj.weight"},
                 {"kda_v.weight", "self_attn.v_proj.weight"},
                 {"kda_q_conv.weight", "self_attn.q_conv1d.weight"},
                 {"kda_k_conv.weight", "self_attn.k_conv1d.weight"},
                 {"kda_v_conv.weight", "self_attn.v_conv1d.weight"},
                 {"kda_f_a.weight", "self_attn.f_a_proj.weight"},
                 {"kda_f_b.weight", "self_attn.f_b_proj.weight"},
                 {"kda_g_a.weight", "self_attn.g_a_proj.weight"},
                 {"kda_g_b.weight", "self_attn.g_b_proj.weight"},
                 {"kda_dt_bias.weight", "self_attn.dt_bias"},
                 {"kda_a_log.weight", "self_attn.A_log"},
                 {"kda_beta.weight", "self_attn.b_proj.weight"},
                 {"kda_o_norm.weight", "self_attn.o_norm.weight"},
                 {"kda_output.weight", "self_attn.o_proj.weight"},
                 {"attn_output.weight", "self_attn.o_proj.weight"},
                 {"attn_q_a.weight", "self_attn.q_a_proj.weight"},
                 {"attn_q_b.weight", "self_attn.q_b_proj.weight"},
                 {"attn_q_a_norm.weight", "self_attn.q_a_layernorm.weight"},
                 {"attn_kv_a_mqa.weight", "self_attn.kv_a_proj_with_mqa.weight"},
                 {"attn_kv_a_norm.weight", "self_attn.kv_a_layernorm.weight"},
                 {"indexer.attn_q_b.weight", "self_attn.indexer.wq_b.weight"},
                 {"indexer.attn_k.weight", "self_attn.indexer.wk.weight"},
                 {"indexer.proj.weight", "self_attn.indexer.weights_proj.weight"},
                 {"indexer.pool_ape.weight", "self_attn.indexer.index_kpool_compress_ape"},
                 {"indexer.pool_gate.weight", "self_attn.indexer.index_kpool_compress_gate"},
                 {"indexer.k_norm.weight", "self_attn.indexer.k_norm.weight"},
                 {"indexer.k_norm.bias", "self_attn.indexer.k_norm.bias"},
                 {"ffn_gate.weight", "mlp.gate_proj.weight"},
                 {"ffn_up.weight", "mlp.up_proj.weight"},
                 {"ffn_down.weight", "mlp.down_proj.weight"},
                 {"ffn_gate_inp.weight", "mlp.gate.weight"},
                 {"ffn_gate_shexp.weight", "mlp.shared_experts.gate_proj.weight"},
                 {"ffn_up_shexp.weight", "mlp.shared_experts.up_proj.weight"},
                 {"ffn_down_shexp.weight", "mlp.shared_experts.down_proj.weight"},
                 {"exp_probs_b.bias", "mlp.gate.e_score_correction_bias"}};
    for (size_t i = 0; i < sizeof names / sizeof *names; i++)
        if (!strcmp(name, names[i].role)) return names[i].source;
    return NULL;
}

bool apex_hf_bind(ApexHf *hf, Matrix *v, int layer, const char *role, int type, int cols, int rows,
                  int groups)
{
    *v = (Matrix){NULL, 2u * cols, 30, cols, rows, groups, NULL, NULL};
    if (groups == EXPERTS) {
        v->parts = oc_arena_alloc_bytes(hf->arena, EXPERTS * sizeof *v->parts);
        if (!v->parts) return false;
        const char *what = !strcmp(role, "ffn_down_exps.weight") ? "down"
                           : !strcmp(role, "ffn_up_exps.weight") ? "up"
                                                                 : "gate";
        for (int e = 0; e < EXPERTS; e++) {
            char name[64];
            snprintf(name, sizeof name, "mlp.experts.%d.%s_proj.weight", e, what);
            const Item *it = lookup(hf, layer, name, cols, rows, 1);
            if (!it || strcmp(it->t->dtype, "BF16")) return false;
            v->parts[e] = it->ptr;
        }
        v->data = v->parts[0];
        return true;
    }
    if (groups == HEADS) {
        const Item *it = lookup(hf, layer, "self_attn.kv_b_proj.weight", RANK, HEADS * 512, 1);
        if (!it || strcmp(it->t->dtype, "BF16")) return false;
        if (hf->inspect) return true;
        uint16_t *dst = oc_arena_alloc_bytes(hf->arena, v->stride * rows * groups);
        if (!dst) return false;
        v->data = (const uint8_t *)dst;
        for (int h = 0; h < HEADS; h++) {
            const uint16_t *src = (const uint16_t *)it->ptr + h * 512 * RANK;
            if (cols == RANK)
                memcpy(dst, src + 256 * RANK, 256 * RANK * 2);
            else
                for (int j = 0; j < 256; j++)
                    for (int k = 0; k < RANK; k++)
                        dst[k * 256 + j] = src[j * RANK + k];
            dst += 256 * RANK;
        }
        return true;
    }
    const char *name = source_name(role);
    const Item *it = name ? lookup(hf, layer, name, cols, rows, groups) : NULL;
    if (!it) return false;
    v->data = it->ptr;
    if (!strcmp(it->t->dtype, "F32")) {
        v->type = 0;
        v->stride = 4u * cols;
        return type == 0;
    }
    if (type == 0 && rows == 1) {
        float *dst = oc_arena_alloc_bytes(hf->arena, 4u * cols * groups);
        if (!dst || oc_quant_dequant_row(OC_QUANT_BF16, v->data, v->stride * groups, dst,
                                         cols * groups) != OC_OK)
            return false;
        v->data = (const uint8_t *)dst;
        v->type = 0;
        v->stride = 4u * cols;
    }
    return true;
}

/* Feed the existing BPE loader in memory. No GGUF conversion or extra
 * tokenizer file is required when loading the original model directory. */
static OcGgufMetadataValue string_value(char *s)
{
    return (OcGgufMetadataValue){.type = OC_GGUF_MT_STRING, .v.str = {s, strlen(s)}};
}

static OcError make_tokenizer(const OcJson *root, OcArena *a, OcTokenizer *tok)
{
    const OcJson *model = oc_json_get(root, "model"), *added = oc_json_get(root, "added_tokens");
    const OcJson *vocab = oc_json_get(model, "vocab"), *merges = oc_json_get(model, "merges");
    if (!vocab || vocab->type != OC_JSON_OBJECT || !merges || merges->type != OC_JSON_ARRAY ||
        !added || added->type != OC_JSON_ARRAY || vocab->count != 154820 || added->count != 36 ||
        merges->count != 321649)
        return OC_ERR_FORMAT;
    const size_t n = vocab->count + added->count;
    OcGgufMetadataValue *words = calloc(n, sizeof *words);
    OcGgufMetadataValue *types = calloc(n, sizeof *types);
    OcGgufMetadataValue *pairs = calloc(merges->count, sizeof *pairs);
    OcError err = OC_ERR_OOM;
    if (!words || !types || !pairs) goto done;
    err = OC_ERR_FORMAT;
    for (const OcJson *t = vocab->child; t; t = t->next) {
        uint32_t id;
        if (!oc_json_u32(t, &id) || id >= vocab->count || words[id].type) goto done;
        words[id] = string_value(t->key);
        types[id] = (OcGgufMetadataValue){.type = OC_GGUF_MT_INT32, .v.i32 = 1};
    }
    for (const OcJson *t = added->child; t; t = t->next) {
        uint32_t id;
        const OcJson *content = oc_json_get(t, "content");
        if (!content || content->type != OC_JSON_STRING ||
            !oc_json_u32(oc_json_get(t, "id"), &id) || id < vocab->count || id >= n ||
            words[id].type)
            goto done;
        words[id] = string_value(content->string);
        types[id] = (OcGgufMetadataValue){.type = OC_GGUF_MT_INT32, .v.i32 = 3};
    }
    size_t i = 0;
    for (const OcJson *t = merges->child; t; t = t->next) {
        if (t->type != OC_JSON_ARRAY || t->count != 2 || t->child->type != OC_JSON_STRING ||
            t->child->next->type != OC_JSON_STRING)
            goto done;
        char *s = oc_arena_printf(a, "%s %s", t->child->string, t->child->next->string);
        if (!s) {
            err = OC_ERR_OOM;
            goto done;
        }
        pairs[i++] = string_value(s);
    }
    OcGgufMetadataKV meta[] = {
        {"tokenizer.ggml.model", string_value("gpt2")},
        {"tokenizer.ggml.pre", string_value("glm4")},
        {"tokenizer.ggml.tokens",
         {.type = OC_GGUF_MT_ARRAY, .v.arr = {OC_GGUF_MT_STRING, n, words}}},
        {"tokenizer.ggml.token_type",
         {.type = OC_GGUF_MT_ARRAY, .v.arr = {OC_GGUF_MT_INT32, n, types}}},
        {"tokenizer.ggml.merges",
         {.type = OC_GGUF_MT_ARRAY, .v.arr = {OC_GGUF_MT_STRING, merges->count, pairs}}},
        {"tokenizer.ggml.bos_token_id", {.type = OC_GGUF_MT_UINT32, .v.u32 = 154822}},
        {"tokenizer.ggml.eos_token_id", {.type = OC_GGUF_MT_UINT32, .v.u32 = 154820}}};
    OcGgufFile info = {.metadata = meta, .metadata_kv_count = sizeof meta / sizeof *meta};
    err = oc_tokenizer_load_from_gguf(&info, tok);
done:
    free(words);
    free(types);
    free(pairs);
    return err;
}

OcError apex_tokenizer(const char *dir, OcTokenizer *tok)
{
    char path[4096];
    int n = snprintf(path, sizeof path, "%s/tokenizer.json", dir);
    if (n < 0 || (size_t)n >= sizeof path) return OC_ERR_INVALID_ARG;
    FILE *fp = fopen(path, "rb");
    if (!fp) return OC_ERR_IO;
    OcError err = OC_ERR_IO;
    OcArena *a = oc_arena_new(1 << 20);
    char *data = NULL;
    if (!a || fseek(fp, 0, SEEK_END)) goto done;
    long len = ftell(fp);
    if (len <= 0 || len > 64L * 1024 * 1024 || fseek(fp, 0, SEEK_SET)) goto done;
    data = malloc(len);
    if (!data || fread(data, 1, len, fp) != (size_t)len) goto done;
    OcJson *root = NULL;
    err = oc_json_parse(data, len, a, &root);
    if (err == OC_OK) err = make_tokenizer(root, a, tok);
done:
    fclose(fp);
    free(data);
    oc_arena_free(a);
    return err;
}
