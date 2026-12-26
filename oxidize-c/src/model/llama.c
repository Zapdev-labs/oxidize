#define _POSIX_C_SOURCE 200809L
/*
 * llama.c — Llama-family dense forward pass (CPU).
 *
 * Port of oxidize-core/src/model/inference.rs (Llama/Mistral path of
 * `InferenceModel::forward_single`) + inference/{forward,layers,load}.rs.
 *
 * Weight matrices are read zero-copy from the mmap'd GGUF. The matvec
 * dequantizes one weight row at a time via the SIMD-accelerated
 * `oc_quant_dequant_row`, then does an f32 dot with the activation.
 *
 * Bit-exactness target (VAL-FWD-001..004): RMSNorm, RoPE, SwiGLU, attention
 * match the Rust scalar reference. F32-accumulated RMSNorm (not f64) to
 * mirror Rust's `x.iter().map(|v| v*v).sum::<f32>()`.
 */
#include "oxidize/llama.h"
#include "oxidize/util/checked.h"
#include "qwen35_delta_internal.h"
#include "oxidize/exl3_overlay.h"
#include "oxidize/exl3.h"
#include "oxidize/rope_scaling.h"

#include "oxidize/activation.h"
#include "oxidize/arch_forward.h"
#include "oxidize/arena.h"
#include "oxidize/attn_kernels.h"
#include "oxidize/expert_stream.h"
#include "oxidize/gguf.h"
#include "oxidize/k2_arch.h"
#include "oxidize/kv_rq.h"
#include "oxidize/attn_flash.h"
#include "oxidize/log.h"
#include "oxidize/lora.h"
#include "oxidize/matvec.h"
#include "oxidize/model.h"
#include "oxidize/parallel.h"
#include "oxidize/prerouter.h"
#include "oxidize/quant.h"
#include "oxidize/qwen4_vk.h"
#include "oxidize/sampling.h"
#include "oxidize/util/mmap.h"
#include "oxidize/util/clock.h"

#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <time.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

struct OcK2Mtp;
static void k2_mtp_free(struct OcK2Mtp *k);
static void k2_mtp_resync(struct OcK2Mtp *k, int64_t synced_pos);
static void q4e_mtp_free(struct OcQ4eMtp *k);
static void q4e_mtp_resync(struct OcQ4eMtp *k, int64_t synced_pos);

/* qwen4exp MTP verify: per-row snapshots of the mutable recurrent and PLE
 * convolution state, indexed [row][flat state across all recurrent
 * layers]. The batched layer paths fill row j right after stepping it, so
 * the accepted-prefix rollback restores the matching row exactly. */
struct OcQ4eSnap {
    float *conv;         /* [cap][conv_total]                            */
    float *recr;         /* [cap][recr_total]                            */
    float *ple;          /* [cap][ple_floats], NULL when PLE is off      */
    size_t conv_total, recr_total, ple_floats;
};

/* ─── Helpers ──────────────────────────────────────────────────────────── */

static inline size_t oc_max_sz(size_t a, size_t b) { return a > b ? a : b; }

/* Extra RQ exact-ring slots: a batch of up to this many rows (MTP verify,
 * OC_FEW_ROWS_MAX) stores its K/V before attention without evicting any
 * position still inside an earlier row's exact window. */
#define OC_KV_RQ_RING_EXTRA 8u

static void *xcalloc(size_t n, size_t sz)
{
    void *p = calloc(n, sz);
    return p;
}

static uint32_t cfg_u32(const OcGgufFile *f, const char *key, uint32_t def)
{
    uint32_t v;
    return oc_gguf_metadata_get_u32(f, key, &v) ? v : def;
}

static float cfg_f32(const OcGgufFile *f, const char *key, float def)
{
    float v;
    return oc_gguf_metadata_get_f32(f, key, &v) ? v : def;
}

static const char *cfg_str(const OcGgufFile *f, const char *key, const char *def)
{
    const char *v;
    return oc_gguf_metadata_get_str(f, key, &v, NULL) ? v : def;
}

/* Build a weight view from a resolved tensor info. dims[0]=cols, dims[1]=rows
 * for 2-D; for 1-D (norms) dims[0]=n. */
static OcWeightView view_from_info(const OcGgufMmappedFile *m,
                                   const OcGgufTensorInfo *info)
{
    OcWeightView v = {0};
    if (info == NULL) return v;
    v.data = oc_gguf_map_tensor_data(m, info);
    v.qtype = oc_quant_type_from_ggml_id(info->ggml_type);
    if (info->n_dims == 1) {
        v.rows = 1;
        v.cols = (size_t)info->dims[0];
    } else if (info->n_dims >= 2) {
        v.rows = (size_t)info->dims[1];
        v.cols = (size_t)info->dims[0];
    }
    v.row_bytes = oc_quantized_size(v.qtype, v.cols);
    if (v.row_bytes == 0) v.row_bytes = v.cols * sizeof(float);  /* F32 etc. */
    return v;
}

/* A row range [r0, r0+n) of a 2-D weight view. llama.cpp's converter fuses
 * tensors that share an input (qkv|gate, beta|alpha, down|inject); the
 * forward code wants them as separate views over the same mapping. */
static OcWeightView view_rows(OcWeightView base, size_t r0, size_t n)
{
    OcWeightView v = base;
    if (base.data == NULL || r0 > base.rows || n > base.rows - r0) {
        v.data = NULL;
        v.rows = 0;
        return v;
    }
    v.data = base.data + r0 * base.row_bytes;
    v.rows = n;
    return v;
}

/* Dequantize a 1-D norm tensor (length n) into a freshly malloc'd f32 array.
 * Norms are almost always stored as F32 in practice; this also handles the
 * rare quantized case. Returns NULL on OOM. */
static float *load_norm(const OcGgufMmappedFile *m, const OcGgufTensorInfo *info,
                        size_t n)
{
    if (info == NULL) return NULL;
    float *out = xcalloc(n, sizeof(float));
    if (out == NULL) return NULL;
    OcWeightView v = view_from_info(m, info);
    if (v.qtype == OC_QUANT_F32) {
        memcpy(out, v.data, n * sizeof(float));
    } else {
        oc_quant_dequant_row(v.qtype, v.data, v.row_bytes, out, n);
    }
    return out;
}

/* Dequantize an entire weight view to a fresh f32 buffer and redirect the
 * view at it (data/qtype/row_bytes updated). Returns the owned buffer —
 * NULL on OOM or when the view was already F32. Small tensors only: this
 * is for qwen4exp's F16 ssm_conv1d/ssm_dt/ssm_norm and ple_conv1d. */
static float *view_dequant_f32(OcWeightView *v)
{
    if (v == NULL || v->data == NULL || v->qtype == OC_QUANT_F32) return NULL;
    const size_t ne = v->rows * v->cols;
    float *buf = xcalloc(ne, sizeof(float));
    if (buf == NULL) return NULL;
    for (size_t r = 0; r < v->rows; r++) {
        oc_quant_dequant_row(v->qtype, v->data + r * v->row_bytes,
                             v->row_bytes, buf + r * v->cols, v->cols);
    }
    v->data = (const uint8_t *)buf;
    v->qtype = OC_QUANT_F32;
    v->row_bytes = v->cols * sizeof(float);
    return buf;
}

/* Same but leaves the view untouched: returns a flat f32 copy of the
 * tensor in [row][col] order (rows = dims[1], cols = dims[0]). */
static float *load_f32_2d(const OcGgufMmappedFile *m,
                          const OcGgufTensorInfo *info)
{
    if (info == NULL) return NULL;
    OcWeightView v = view_from_info(m, info);
    const size_t ne = v.rows * v.cols;
    float *buf = xcalloc(ne, sizeof(float));
    if (buf == NULL) return NULL;
    if (v.qtype == OC_QUANT_F32) {
        memcpy(buf, v.data, ne * sizeof(float));
    } else {
        for (size_t r = 0; r < v.rows; r++) {
            oc_quant_dequant_row(v.qtype, v.data + r * v.row_bytes,
                                 v.row_bytes, buf + r * v.cols, v.cols);
        }
    }
    return buf;
}

/* ─── Config parsing ──────────────────────────────────────────────────── */

/* Read element `idx` of a u32-ish metadata array, falling back to `def` when
 * the key is missing, is not an array, or is too short.
 *
 * Gemma 4 stores attention.head_count_kv and attention.sliding_window_pattern
 * as per-layer arrays rather than scalars, which the cfg_u32 getters cannot
 * see at all — they ask for a scalar and get nothing. GGUF writers are not
 * consistent about the integer width used for such arrays, so accept any of
 * the unsigned/signed 32-and-under types rather than requiring UINT32. */
static uint32_t cfg_u32_at(const OcGgufFile *f, const char *key, size_t idx,
                           uint32_t def)
{
    const OcGgufMetadataValue *val = oc_gguf_metadata_get(f, key);
    if (val == NULL || val->type != OC_GGUF_MT_ARRAY) return def;
    const OcGgufMetadataArray *arr = &val->v.arr;
    if (idx >= arr->len || arr->values == NULL) return def;
    const OcGgufMetadataValue *e = &arr->values[idx];
    switch (e->type) {
    case OC_GGUF_MT_UINT8:  return (uint32_t)e->v.u8;
    case OC_GGUF_MT_INT8:   return (uint32_t)e->v.i8;
    case OC_GGUF_MT_UINT16: return (uint32_t)e->v.u16;
    case OC_GGUF_MT_INT16:  return (uint32_t)e->v.i16;
    case OC_GGUF_MT_UINT32: return e->v.u32;
    case OC_GGUF_MT_INT32:  return (uint32_t)e->v.i32;
    case OC_GGUF_MT_BOOL:   return e->v.b ? 1u : 0u;
    default:                return def;
    }
}

/* Length of a metadata array, or 0 if the key is absent or not an array. */
static size_t cfg_array_len(const OcGgufFile *f, const char *key)
{
    const OcGgufMetadataValue *val = oc_gguf_metadata_get(f, key);
    if (val == NULL || val->type != OC_GGUF_MT_ARRAY) return 0;
    return val->v.arr.len;
}

/* Array element read for the wide integer types the PLE hash constants use
 * (ple.layer_multipliers / head_offsets / head_vocab_sizes are i64). */
static uint64_t cfg_u64_at(const OcGgufFile *f, const char *key, size_t idx,
                           uint64_t def)
{
    const OcGgufMetadataValue *val = oc_gguf_metadata_get(f, key);
    if (val == NULL || val->type != OC_GGUF_MT_ARRAY) return def;
    const OcGgufMetadataArray *arr = &val->v.arr;
    if (idx >= arr->len || arr->values == NULL) return def;
    const OcGgufMetadataValue *e = &arr->values[idx];
    switch (e->type) {
    case OC_GGUF_MT_UINT8:  return e->v.u8;
    case OC_GGUF_MT_INT8:   return (uint64_t)e->v.i8;
    case OC_GGUF_MT_UINT16: return e->v.u16;
    case OC_GGUF_MT_INT16:  return (uint64_t)e->v.i16;
    case OC_GGUF_MT_UINT32: return e->v.u32;
    case OC_GGUF_MT_INT32:  return (uint64_t)e->v.i32;
    case OC_GGUF_MT_UINT64: return e->v.u64;
    case OC_GGUF_MT_INT64:  return (uint64_t)e->v.i64;
    case OC_GGUF_MT_BOOL:   return e->v.b ? 1u : 0u;
    default:                return def;
    }
}

static bool is_qwen35_arch(const char *arch)
{
    return arch != NULL &&
        (strcmp(arch, "qwen35moe") == 0 || strcmp(arch, "qwen35") == 0 ||
         strcmp(arch, "qwen3_5") == 0 || strcmp(arch, "qwen3_5_text") == 0 ||
         strcmp(arch, "qwen3_5_moe") == 0 || strcmp(arch, "qwen35_text") == 0 ||
         strcmp(arch, "qwen3_5_moe_text") == 0);
}

static bool is_qwen4exp_arch(const char *arch)
{
    return arch != NULL &&
        (strcmp(arch, "qwen4exp") == 0 || strcmp(arch, "qwen4_exp") == 0 ||
         strcmp(arch, "qwen4exp_text") == 0 ||
         strcmp(arch, "qwen4_exp_text") == 0);
}

static bool is_longcat_arch(const char *arch)
{
    return arch != NULL &&
        (strcmp(arch, "longcat") == 0 || strcmp(arch, "longcat2") == 0 ||
         strcmp(arch, "longcat_2") == 0 || strcmp(arch, "longcat_flash") == 0 ||
         strcmp(arch, "longcatflash") == 0);
}

static OcError parse_config(const OcGgufFile *f, const char *arch_str,
                            OcLlamaConfig *cfg)
{
    /* The metadata keys are namespaced by architecture string ("llama.",
     * "qwen2.", "mistral.", ...). Build the key prefix. */
    char prefix[64];
    snprintf(prefix, sizeof(prefix), "%s.", arch_str ? arch_str : "llama");

    char key[160];
    /* Build keys with the arch prefix. */
    snprintf(key, sizeof(key), "%svocab_size", prefix);
    cfg->vocab_size  = cfg_u32(f, key, 32000);
    snprintf(key, sizeof(key), "%scontext_length", prefix);
    cfg->n_ctx       = cfg_u32(f, key, 4096);
    snprintf(key, sizeof(key), "%sblock_count", prefix);
    cfg->n_layer     = cfg_u32(f, key, 32);
    snprintf(key, sizeof(key), "%sembedding_length", prefix);
    cfg->n_embd      = cfg_u32(f, key, 4096);
    snprintf(key, sizeof(key), "%sfeed_forward_length", prefix);
    cfg->n_ff        = cfg_u32(f, key, 11008);
    snprintf(key, sizeof(key), "%sattention.head_count", prefix);
    cfg->n_head      = cfg_u32(f, key, 32);
    snprintf(key, sizeof(key), "%sattention.head_count_kv", prefix);
    cfg->n_head_kv   = cfg_u32(f, key, cfg->n_head);
    if (cfg->n_head == 0 || cfg->n_head_kv == 0 || cfg->n_embd == 0 ||
        cfg->n_head_kv > cfg->n_head || cfg->n_head % cfg->n_head_kv != 0 ||
        (!is_qwen35_arch(arch_str) && !is_qwen4exp_arch(arch_str) &&
         cfg->n_embd % cfg->n_head != 0))
        return OC_ERR_MODEL;
    snprintf(key, sizeof(key), "%sattention.key_length", prefix);
    uint32_t key_len = cfg_u32(f, key, 0);
    snprintf(key, sizeof(key), "%srope.dimension_count", prefix);
    uint32_t rope_dim = cfg_u32(f, key, 0);
    snprintf(key, sizeof(key), "%srope.freq_base", prefix);
    cfg->rope_theta   = cfg_f32(f, key, 10000.0f);
    snprintf(key, sizeof(key), "%sattention.layer_norm_rms_epsilon", prefix);
    cfg->rms_norm_eps = cfg_f32(f, key, 1e-5f);

    /* MoE config (Qwen3-MoE / Mixtral). Defaults: no MoE, softmax gating,
     * no routed scaling. The bare-name fallback matches Mixtral which uses
     * unprefixed `expert_count` etc. */
    snprintf(key, sizeof(key), "%sexpert_count", prefix);
    cfg->num_experts = cfg_u32(f, key, 0);
    if (cfg->num_experts == 0) {
        cfg->num_experts = cfg_u32(f, "expert_count", 0);
    }
    snprintf(key, sizeof(key), "%sexpert_used_count", prefix);
    cfg->num_experts_per_tok = cfg_u32(f, key, 0);
    if (cfg->num_experts_per_tok == 0) {
        cfg->num_experts_per_tok = cfg_u32(f, "expert_used_count", 0);
    }
    snprintf(key, sizeof(key), "%sexpert_feed_forward_length", prefix);
    cfg->expert_intermediate_size = cfg_u32(f, key, 0);
    snprintf(key, sizeof(key), "%sexpert_shared_feed_forward_length", prefix);
    cfg->shared_expert_intermediate_size = cfg_u32(f, key, 0);
    snprintf(key, sizeof(key), "%sexpert_gating_func", prefix);
    uint32_t gating = cfg_u32(f, key, 1);
    cfg->expert_gating_sigmoid = (gating == 2);
    snprintf(key, sizeof(key), "%sexpert_weights_scale", prefix);
    float scale = cfg_f32(f, key, 1.0f);
    cfg->expert_weights_scale = (scale > 0.0f) ? scale : 1.0f;

    /* Gemma-specific: GeGLU FFN + norm scaling. */
    bool no_rope = false;   /* GPT-2/J: learned positional embeddings */
    cfg->uses_geglu = false;
    cfg->norm_scale = 1.0f;
    cfg->sliding_window = 0;
    cfg->sliding_window_pattern = 1;
    /* YaRN long-context scaling. */
    cfg->yarn_factor = 0.0f;
    cfg->yarn_orig_ctx = 0;
    cfg->uses_gemma4 = false;
    cfg->head_dim_swa = 0;
    cfg->n_head_kv_swa = 0;
    cfg->rope_dim_swa = 0;
    cfg->rope_theta_swa = 0.0f;
    cfg->layer_is_swa = NULL;
    cfg->logit_softcap = 0.0f;
    cfg->k_eq_v = false;
    cfg->attn_scale = 0.0f;
    cfg->v_rms_norm = false;
    cfg->embd_rms_norm = false;
    cfg->attn_out_gate = false;
    cfg->rope_swa_only = false;
    cfg->post_norm_eps = 0.0f;
    cfg->logit_scale = 0.0f;
    cfg->rope_norm_pairs = false;
    cfg->attn_gate_kind = OC_ATTN_GATE_SIGMOID;
    cfg->is_k2 = false;
    cfg->norm_groups = 1;
    cfg->value_expert_count = 0;
    cfg->value_expert_used = 0;
    cfg->expert_weights_norm = true;
    cfg->leading_dense_block_count = 0;
    if (arch_str) {
        /* Checked before the generic "gemma" prefix below, which would
         * otherwise match "gemma4" and apply the Gemma-2 single-geometry
         * interpretation to a dual-geometry model. */
        if (strcmp(arch_str, "gemma4") == 0) {
            cfg->uses_geglu = true;
            cfg->uses_gemma4 = true;
            /* Gemma scales the token embedding by sqrt(n_embd); it is applied
             * once after the embedding lookup, not inside each RMSNorm. */
            cfg->norm_scale = sqrtf((float)cfg->n_embd);

            snprintf(key, sizeof(key), "%sfinal_logit_softcapping", prefix);
            cfg->logit_softcap = cfg_f32(f, key, 0.0f);
            snprintf(key, sizeof(key), "%sattention.sliding_window", prefix);
            cfg->sliding_window = cfg_u32(f, key, 0);

            /* Sliding geometry. The *_swa metadata keys are the sliding-layer
             * values; the unsuffixed ones already parsed above are global. */
            snprintf(key, sizeof(key), "%sattention.key_length_swa", prefix);
            cfg->head_dim_swa = cfg_u32(f, key, 0);
            snprintf(key, sizeof(key), "%srope.dimension_count_swa", prefix);
            cfg->rope_dim_swa = cfg_u32(f, key, 0);
            snprintf(key, sizeof(key), "%srope.freq_base_swa", prefix);
            cfg->rope_theta_swa = cfg_f32(f, key, cfg->rope_theta);

            /* Per-layer attention kind. The pattern is an explicit array
             * (1 = sliding, 0 = global) — read it rather than assuming the
             * documented 5:1 repeat, so an unusual layout still loads. */
            snprintf(key, sizeof(key), "%sattention.sliding_window_pattern",
                     prefix);
            const size_t pat_len = cfg_array_len(f, key);
            cfg->layer_is_swa = xcalloc(cfg->n_layer, sizeof(uint8_t));
            if (cfg->layer_is_swa == NULL) return OC_ERR_OOM;
            for (uint32_t l = 0; l < cfg->n_layer; l++) {
                /* Absent pattern → treat every layer as sliding, which is the
                 * majority kind and keeps the window bound in play. */
                cfg->layer_is_swa[l] =
                    (uint8_t)(pat_len > 0 ? (cfg_u32_at(f, key, l, 1u) != 0u)
                                          : 1u);
            }

            /* KV head counts are a per-layer array. Take the global and
             * sliding values from the first layer of each kind actually
             * present rather than assuming which index is which. */
            char kvkey[128];
            snprintf(kvkey, sizeof(kvkey), "%sattention.head_count_kv", prefix);
            uint32_t kv_swa = 0, kv_glb = 0;
            for (uint32_t l = 0; l < cfg->n_layer; l++) {
                const uint32_t kv = cfg_u32_at(f, kvkey, l, 0);
                if (kv == 0) continue;
                if (cfg->layer_is_swa[l]) { if (!kv_swa) kv_swa = kv; }
                else                      { if (!kv_glb) kv_glb = kv; }
            }
            /* Scalar fallback for a writer that emitted one value. */
            if (kv_swa == 0 && kv_glb == 0)
                kv_swa = kv_glb = cfg_u32(f, kvkey, cfg->n_head);
            if (kv_glb == 0) kv_glb = kv_swa;
            if (kv_swa == 0) kv_swa = kv_glb;
            cfg->n_head_kv     = kv_glb;
            cfg->n_head_kv_swa = kv_swa;

            /* Global layers carry no attn_v tensor: V is the K projection
             * (config.json attention_k_eq_v). resolve_weights() aliases them
             * and asserts the tensor really is absent. */
            cfg->k_eq_v = true;
            /* Gemma 4 applies no 1/sqrt(head_dim) factor, and RMS-normalizes
             * V (weightless) after projection. Both come from llama.cpp's
             * gemma4 builder; neither is expressible in GGUF metadata. */
            cfg->attn_scale = 1.0f;
            cfg->v_rms_norm = true;
        } else if (strcmp(arch_str, "muse-glimmer") == 0 ||
                   strcmp(arch_str, "muse_glimmer") == 0) {
            /* Muse Glimmer: dense SwiGLU, sandwich norms, per-head QK-norm,
             * gated attention output, [local,local,local,global] attention
             * with RoPE on the local layers only, and a scaled + softcapped
             * lm_head. See llama.cpp src/models/muse-glimmer.cpp. */
            cfg->embd_rms_norm = true;
            cfg->attn_out_gate = true;
            cfg->rope_swa_only = true;
            /* llama.cpp assigns this arch LLAMA_ROPE_TYPE_NORM. */
            cfg->rope_norm_pairs = true;
            /* llama.cpp hardcodes 1e-8 for the two sandwich norms; it is not
             * in the metadata. */
            cfg->post_norm_eps = 1e-8f;

            snprintf(key, sizeof(key), "%sfinal_logit_softcapping", prefix);
            cfg->logit_softcap = cfg_f32(f, key, 0.0f);
            snprintf(key, sizeof(key), "%slogit_scale", prefix);
            cfg->logit_scale = cfg_f32(f, key, 1.0f);
            snprintf(key, sizeof(key), "%sattention.sliding_window", prefix);
            cfg->sliding_window = cfg_u32(f, key, 0);

            /* Per-layer sliding/global pattern. The metadata carries the
             * period (4), and llama.cpp's set_swa_pattern makes layer il
             * sliding when il % period < period - 1 — i.e. three local layers
             * then one global, repeating. Materialize it per layer so the
             * forward passes never re-derive it. */
            snprintf(key, sizeof(key), "%sattention.sliding_window_pattern",
                     prefix);
            uint32_t period = cfg_u32(f, key, 4);
            if (period == 0) period = 4;
            cfg->sliding_window_pattern = period;
            cfg->layer_is_swa = xcalloc(cfg->n_layer, sizeof(uint8_t));
            if (cfg->layer_is_swa == NULL) return OC_ERR_OOM;
            for (uint32_t l = 0; l < cfg->n_layer; l++)
                cfg->layer_is_swa[l] = (uint8_t)((l % period) < (period - 1));

        } else if (oc_k2_arch_match(arch_str)) {
            /* K2-Horizon: grouped norms, MoVA values, softplus gate. The MoE
             * FFN keys (sigmoid gating, x2.5, shared expert) were read
             * above. */
            OcError ke = oc_k2_parse_config(f, prefix, cfg);
            if (ke != OC_OK) return ke;
        } else if (strncmp(arch_str, "gemma", 5) == 0) {
            cfg->uses_geglu = true;
            cfg->norm_scale = sqrtf((float)cfg->n_embd);
            /* Gemma2 sliding window: alternating global/sliding layers. */
            snprintf(key, sizeof(key), "%sattention.sliding_window", prefix);
            uint32_t sw = cfg_u32(f, key, 0);
            if (sw > 0) {
                cfg->sliding_window = sw;
                cfg->sliding_window_pattern = 2; /* alternating */
            }
        } else if (strncmp(arch_str, "phi", 3) == 0) {
            /* Phi-3 uses GELU activation (same as GeGLU) but no norm scaling. */
            cfg->uses_geglu = true;
            cfg->norm_scale = 1.0f;
        } else if (strncmp(arch_str, "gpt2", 4) == 0) {
            /* GPT-2: GELU FFN, learned positional embeddings, no RoPE. */
            cfg->uses_gpt2 = true;
            cfg->uses_par_attn = true;
            cfg->norm_scale = 1.0f;
            no_rope = true;
        } else if (strncmp(arch_str, "gptj", 4) == 0) {
            /* GPT-J: GELU FFN, interleaved RoPE, no learned WPE. */
            cfg->uses_par_attn = true;
            cfg->norm_scale = 1.0f;
        } else if (strncmp(arch_str, "gptneox", 7) == 0 ||
                   strncmp(arch_str, "falcon", 6) == 0) {
            /* NeoX/Falcon: LayerNorm + GeLU MLP with (partial) RoPE.
             * Dispatched to arch_forward.c; rope_dim comes from
             * rope.dimension_count metadata (falls back to head_dim). */
            cfg->uses_par_attn = true;
        }
    }
    /* YaRN: read from GGUF metadata if present. */
    snprintf(key, sizeof(key), "%srope.scaling.type", prefix);
    const char *scale_type = cfg_str(f, key, NULL);
    if (scale_type) {
        if (strcmp(scale_type, "yarn") == 0) {
            snprintf(key, sizeof(key), "%srope.scaling.factor", prefix);
            cfg->yarn_factor = cfg_f32(f, key, 1.0f);
            snprintf(key, sizeof(key),
                     "%srope.scaling.original_context_length", prefix);
            cfg->yarn_orig_ctx = cfg_u32(f, key, cfg->n_ctx);
        }
    }

    /* Also accept general.vocab_size as a fallback. */
    if (cfg->vocab_size == 32000) {
        uint32_t gv;
        if (oc_gguf_metadata_get_u32(f, "general.vocab_size", &gv)) {
            cfg->vocab_size = gv;
        }
    }

    /* DeepSeek MLA config. */
    cfg->uses_mla = false;
    cfg->mla_q_lora_dim = 0;
    cfg->mla_kv_lora_dim = 0;
    cfg->mla_q_rope_dim = 0;
    cfg->mla_kv_nope_head_dim = 0;
    cfg->mla_v_head_dim = 0;
    cfg->is_longcat = false;
    cfg->zero_expert_count = 0;
    cfg->yarn_mscale = 0.0f;
    cfg->yarn_mscale_all_dim = 0.0f;
    cfg->ngram_n_grams = 0;
    cfg->ngram_split_num = 0;
    cfg->is_qwen35 = is_qwen35_arch(arch_str);
    cfg->is_qwen4exp = is_qwen4exp_arch(arch_str);
    cfg->nextn_predict_layers = 0;
    cfg->full_attention_interval = 0;
    cfg->n_full_attention_layers = 0;
    cfg->n_recurrent_layers = 0;
    cfg->ssm_conv_kernel = 0;
    cfg->ssm_state_size = 0;
    cfg->ssm_group_count = 0;
    cfg->ssm_value_heads = 0;
    cfg->ssm_inner_size = 0;
    cfg->expert_latent_dim = 0;
    cfg->expert_latent_group_count = 0;
    cfg->hc_mult = 0;
    cfg->hc_low_rank = 0;
    cfg->recurrent_layers = NULL;
    memset(cfg->rope_sections, 0, sizeof(cfg->rope_sections));
    cfg->indexer_n_head = 0;
    cfg->indexer_head_size = 0;
    cfg->indexer_top_k = 0;
    cfg->indexer_kpool = 0;
    cfg->ple_enabled = false;
    cfg->ple_layer = 0;
    cfg->ple_ngram = 0;
    cfg->ple_heads_per_ngram = 0;
    cfg->ple_n_heads = 0;
    cfg->ple_conv_kernel = 0;
    cfg->ple_embd_dim = 0;
    cfg->ple_eos = 0;
    cfg->ple_img = 0;
    memset(cfg->ple_mult, 0, sizeof(cfg->ple_mult));
    memset(cfg->ple_head_off, 0, sizeof(cfg->ple_head_off));
    memset(cfg->ple_head_vocab, 0, sizeof(cfg->ple_head_vocab));
    if (cfg->is_qwen35) {
        snprintf(key, sizeof(key), "%snextn_predict_layers", prefix);
        cfg->nextn_predict_layers = cfg_u32(f, key, 0);
        if (cfg->nextn_predict_layers >= cfg->n_layer) return OC_ERR_MODEL;
        cfg->n_layer -= cfg->nextn_predict_layers;
        snprintf(key, sizeof(key), "%sfull_attention_interval", prefix);
        cfg->full_attention_interval = cfg_u32(f, key, 0);
        snprintf(key, sizeof(key), "%sssm.conv_kernel", prefix);
        cfg->ssm_conv_kernel = cfg_u32(f, key, 0);
        snprintf(key, sizeof(key), "%sssm.state_size", prefix);
        cfg->ssm_state_size = cfg_u32(f, key, 0);
        snprintf(key, sizeof(key), "%sssm.group_count", prefix);
        cfg->ssm_group_count = cfg_u32(f, key, 0);
        snprintf(key, sizeof(key), "%sssm.time_step_rank", prefix);
        cfg->ssm_value_heads = cfg_u32(f, key, 0);
        snprintf(key, sizeof(key), "%sssm.inner_size", prefix);
        cfg->ssm_inner_size = cfg_u32(f, key, 0);
        const bool has_recurrent_layers = cfg->full_attention_interval > 1 ||
            cfg->ssm_conv_kernel > 0 || cfg->ssm_state_size > 0 ||
            cfg->ssm_group_count > 0 || cfg->ssm_value_heads > 0 ||
            cfg->ssm_inner_size > 0;
        if (cfg->full_attention_interval == 0)
            cfg->full_attention_interval = 1;
        if (has_recurrent_layers &&
            (cfg->ssm_conv_kernel < 2 || cfg->ssm_state_size == 0 ||
             cfg->ssm_group_count == 0 || cfg->ssm_value_heads == 0 ||
             cfg->ssm_inner_size == 0 ||
             cfg->ssm_inner_size % cfg->ssm_value_heads != 0 ||
             cfg->ssm_value_heads % cfg->ssm_group_count != 0)) {
            return OC_ERR_MODEL;
        }
    }
    /* qwen4exp: the same recurrent geometry keys as qwen35, plus
     * hyper-connections, an explicit per-layer kind map, MRoPE sections,
     * the QSA indexer and PLE. */
    if (cfg->is_qwen4exp) {
        snprintf(key, sizeof(key), "%sexpert_latent_length", prefix);
        cfg->expert_latent_dim = cfg_u32(f, key, 0);
        if (cfg->expert_latent_dim == 0)
            cfg->expert_latent_dim = cfg_u32(f,
                "qwen4exp.expert_latent_length", 0);
        if (cfg->expert_latent_dim == 0)
            cfg->expert_latent_dim = cfg_u32(f,
                "qwen4_exp.expert_latent_length", 0);
        snprintf(key, sizeof(key), "%sexpert_latent_group_count", prefix);
        cfg->expert_latent_group_count = cfg_u32(f, key, 0);
        if (cfg->expert_latent_group_count == 0)
            cfg->expert_latent_group_count = cfg_u32(f,
                "qwen4exp.expert_latent_group_count", 0);
        if (cfg->expert_latent_group_count == 0)
            cfg->expert_latent_group_count = cfg_u32(f,
                "qwen4_exp.expert_latent_group_count", 0);
        if (cfg->expert_latent_group_count == 0 && cfg->expert_latent_dim > 0)
            cfg->expert_latent_group_count = cfg_u32(f,
                "qwen4exp.expert_group_count", 0);
        if ((cfg->expert_latent_dim == 0) !=
                (cfg->expert_latent_group_count == 0) ||
            (cfg->expert_latent_dim > 0 &&
             (cfg->num_experts == 0 ||
              cfg->expert_latent_dim > cfg->n_embd ||
              cfg->expert_latent_group_count > cfg->num_experts))) {
            oc_log(OC_LOG_ERROR,
                   "llama: partial or invalid qwen4exp latent-MoE metadata");
            return OC_ERR_MODEL;
        }

        /* RoPE here is the standard half-split (rotate_half) convention —
         * verified against the transformers reference: normed-q dims pair
         * (i, i+rope_len/2), not adjacent pairs. Only the [q|gate] weight
         * interleave is head-local. */
        cfg->rope_norm_pairs = false;
        cfg->attn_out_gate = false;

        /* A merged file stores the nextn draft head as the last block, same
         * convention as K2-Horizon: drop it from the main layer count so
         * blk.N routes to m->mtp.layer instead. */
        snprintf(key, sizeof(key), "%snextn_predict_layers", prefix);
        cfg->nextn_predict_layers = cfg_u32(f, key, 0);
        if (cfg->nextn_predict_layers >= cfg->n_layer) return OC_ERR_MODEL;
        cfg->n_layer -= cfg->nextn_predict_layers;

        snprintf(key, sizeof(key), "%sfull_attention_interval", prefix);
        cfg->full_attention_interval = cfg_u32(f, key, 0);
        if (cfg->full_attention_interval == 0) cfg->full_attention_interval = 1;

        snprintf(key, sizeof(key), "%sattention.recurrent_layers", prefix);
        if (cfg_array_len(f, key) >= cfg->n_layer) {
            cfg->recurrent_layers = xcalloc(cfg->n_layer, sizeof(uint8_t));
            if (cfg->recurrent_layers == NULL) return OC_ERR_OOM;
            for (uint32_t l = 0; l < cfg->n_layer; l++)
                cfg->recurrent_layers[l] =
                    (uint8_t)(cfg_u32_at(f, key, l, 0u) != 0u);
        }

        snprintf(key, sizeof(key), "%sssm.conv_kernel", prefix);
        cfg->ssm_conv_kernel = cfg_u32(f, key, 0);
        snprintf(key, sizeof(key), "%sssm.state_size", prefix);
        cfg->ssm_state_size = cfg_u32(f, key, 0);
        snprintf(key, sizeof(key), "%sssm.group_count", prefix);
        cfg->ssm_group_count = cfg_u32(f, key, 0);
        snprintf(key, sizeof(key), "%sssm.time_step_rank", prefix);
        cfg->ssm_value_heads = cfg_u32(f, key, 0);
        snprintf(key, sizeof(key), "%sssm.inner_size", prefix);
        cfg->ssm_inner_size = cfg_u32(f, key, 0);
        if (cfg->ssm_conv_kernel < 2 || cfg->ssm_state_size == 0 ||
            cfg->ssm_group_count == 0 || cfg->ssm_value_heads == 0 ||
            cfg->ssm_inner_size == 0 ||
            cfg->ssm_inner_size % cfg->ssm_value_heads != 0 ||
            cfg->ssm_value_heads % cfg->ssm_group_count != 0) {
            oc_log(OC_LOG_ERROR, "llama: invalid qwen4exp recurrent geometry");
            return OC_ERR_MODEL;
        }

        snprintf(key, sizeof(key), "%shyper_connection.count", prefix);
        cfg->hc_mult = cfg_u32(f, key, 0);
        snprintf(key, sizeof(key), "%shyper_connection.low_rank", prefix);
        cfg->hc_low_rank = cfg_u32(f, key, 0);
        if (cfg->hc_mult == 0 || cfg->hc_mult > 8u || cfg->hc_low_rank == 0) {
            oc_log(OC_LOG_ERROR, "llama: invalid qwen4exp hyper-connection "
                   "geometry (count %u, low_rank %u)",
                   cfg->hc_mult, cfg->hc_low_rank);
            return OC_ERR_MODEL;
        }

        snprintf(key, sizeof(key), "%srope.dimension_sections", prefix);
        for (size_t i = 0; i < 4; i++)
            cfg->rope_sections[i] = cfg_u32_at(f, key, i, 0u);

        snprintf(key, sizeof(key), "%sattention.indexer.head_count", prefix);
        cfg->indexer_n_head = cfg_u32(f, key, 0);
        snprintf(key, sizeof(key), "%sattention.indexer.key_length", prefix);
        cfg->indexer_head_size = cfg_u32(f, key, 0);
        snprintf(key, sizeof(key), "%sattention.indexer.top_k", prefix);
        cfg->indexer_top_k = cfg_u32(f, key, 0);
        /* attention.compress_ratios: per QSA layer, the first non-zero entry
         * is the key-pool block size. */
        snprintf(key, sizeof(key), "%sattention.compress_ratios", prefix);
        const size_t n_cr = cfg_array_len(f, key);
        for (size_t i = 0; i < n_cr; i++) {
            const uint32_t r = cfg_u32_at(f, key, i, 0u);
            if (r > 0) { cfg->indexer_kpool = r; break; }
        }

        /* PLE n-gram embeddings — only one PLE layer is supported, matching
         * llama.cpp's single set of hash constants. */
        snprintf(key, sizeof(key), "%sple.layers", prefix);
        if (cfg_array_len(f, key) > 0) {
            if (cfg_array_len(f, key) != 1) {
                oc_log(OC_LOG_ERROR, "llama: qwen4exp ple.layers lists %zu "
                       "layers; only one PLE layer is supported",
                       cfg_array_len(f, key));
                return OC_ERR_MODEL;
            }
            cfg->ple_layer = cfg_u32_at(f, key, 0, 0);
            if (cfg->ple_layer >= cfg->n_layer) return OC_ERR_MODEL;

            snprintf(key, sizeof(key), "%sple.ngram_size", prefix);
            cfg->ple_ngram = cfg_u32(f, key, 0);
            snprintf(key, sizeof(key), "%sple.heads_per_ngram", prefix);
            cfg->ple_heads_per_ngram = cfg_u32(f, key, 0);
            snprintf(key, sizeof(key), "%sple.conv_kernel", prefix);
            cfg->ple_conv_kernel = cfg_u32(f, key, 0);
            snprintf(key, sizeof(key), "%sple.eos_token_id", prefix);
            cfg->ple_eos = cfg_u32(f, key, 0);
            snprintf(key, sizeof(key), "%sple.image_token_id", prefix);
            cfg->ple_img = cfg_u32(f, key, 0);
            snprintf(key, sizeof(key), "%sembedding_length_per_layer_input",
                   prefix);
            cfg->ple_embd_dim = cfg_u32(f, key, 0);

            cfg->ple_n_heads =
                (cfg->ple_ngram > 0) ? (cfg->ple_ngram - 1u) *
                                       cfg->ple_heads_per_ngram : 0;
            if (cfg->ple_ngram < 2 || cfg->ple_ngram > OC_Q4E_PLE_MAX_NGRAM ||
                cfg->ple_n_heads == 0 ||
                cfg->ple_n_heads > OC_Q4E_PLE_MAX_HEADS ||
                cfg->ple_conv_kernel < 2 || cfg->ple_embd_dim == 0) {
                oc_log(OC_LOG_ERROR, "llama: invalid qwen4exp PLE geometry");
                return OC_ERR_MODEL;
            }
            snprintf(key, sizeof(key), "%sple.layer_multipliers", prefix);
            if (cfg_array_len(f, key) < cfg->ple_ngram) return OC_ERR_MODEL;
            for (uint32_t i = 0; i < cfg->ple_ngram; i++)
                cfg->ple_mult[i] = cfg_u64_at(f, key, i, 0);
            snprintf(key, sizeof(key), "%sple.head_offsets", prefix);
            if (cfg_array_len(f, key) < cfg->ple_n_heads) return OC_ERR_MODEL;
            for (uint32_t i = 0; i < cfg->ple_n_heads; i++)
                cfg->ple_head_off[i] = cfg_u64_at(f, key, i, 0);
            snprintf(key, sizeof(key), "%sple.head_vocab_sizes", prefix);
            if (cfg_array_len(f, key) < cfg->ple_n_heads) return OC_ERR_MODEL;
            for (uint32_t i = 0; i < cfg->ple_n_heads; i++) {
                cfg->ple_head_vocab[i] = cfg_u64_at(f, key, i, 0);
                if (cfg->ple_head_vocab[i] == 0) return OC_ERR_MODEL;
            }
            cfg->ple_enabled = true;
        }
    }
    /* K2-Horizon MTP: a merged file stores the nextn head as the last block
     * (block_count = base + nextn_predict_layers), so the main stack is the
     * first block_count - nextn blocks and blk.{n_layer} binds to m->mtp. */
    if (cfg->is_k2) {
        snprintf(key, sizeof(key), "%snextn_predict_layers", prefix);
        const uint32_t nextn = cfg_u32(f, key, 0);
        if (nextn > 0) {
            if (nextn != 1 || nextn >= cfg->n_layer) {
                oc_log(OC_LOG_ERROR, "k2: nextn_predict_layers=%u unsupported "
                       "(only 1)", nextn);
                return OC_ERR_MODEL;
            }
            cfg->nextn_predict_layers = nextn;
            cfg->n_layer -= nextn;
            snprintf(key, sizeof(key), "%snextn.base_block_count", prefix);
            const uint32_t base = cfg_u32(f, key, cfg->n_layer);
            if (base != cfg->n_layer) {
                oc_log(OC_LOG_ERROR, "k2: nextn.base_block_count %u != %u",
                       base, cfg->n_layer);
                return OC_ERR_MODEL;
            }
        }
    }
    if (is_longcat_arch(arch_str)) {
        /* LongCat states its MLA geometry directly rather than through
         * DeepSeek's key_length_mla, and splits each block into two
         * sub-blocks. */
        cfg->uses_mla   = true;
        cfg->is_longcat = true;

        snprintf(key, sizeof(key), "%sattention.q_lora_rank", prefix);
        cfg->mla_q_lora_dim = cfg_u32(f, key, 1536);
        snprintf(key, sizeof(key), "%sattention.kv_lora_rank", prefix);
        cfg->mla_kv_lora_dim = cfg_u32(f, key, 512);
        cfg->mla_q_rope_dim = (rope_dim > 0) ? rope_dim : 64;
        /* key_length (192) = nope (128) + rope (64). */
        cfg->mla_kv_nope_head_dim =
            (key_len > cfg->mla_q_rope_dim) ? key_len - cfg->mla_q_rope_dim : 128;
        snprintf(key, sizeof(key), "%sattention.value_length", prefix);
        cfg->mla_v_head_dim = cfg_u32(f, key, cfg->mla_kv_nope_head_dim);
        cfg->n_head_kv = 1;             /* MLA caches one shared latent */

        /* Each GGUF block holds two sub-blocks. */
        cfg->n_layer *= 2;

        snprintf(key, sizeof(key), "%szero_expert_count", prefix);
        cfg->zero_expert_count = cfg_u32(f, key, 0);

        /* deepseek_yarn mscale constants are not written to GGUF metadata;
         * these are LongCat's config.json values. */
        cfg->yarn_mscale         = 1.0f;
        cfg->yarn_mscale_all_dim = 1.0f;

        snprintf(key, sizeof(key), "%sngram.neighbor_num", prefix);
        uint32_t nn = cfg_u32(f, key, 0);
        snprintf(key, sizeof(key), "%sngram.split_num", prefix);
        uint32_t sn = cfg_u32(f, key, 0);
        cfg->ngram_split_num = sn;
        cfg->ngram_n_grams   = (nn > 1 && sn > 0) ? (nn - 1) * sn : 0;
        if (cfg->ngram_n_grams > OC_LONGCAT_MAX_NGRAM) return OC_ERR_MODEL;
    } else if (arch_str && (strncmp(arch_str, "deepseek", 8) == 0)) {
        snprintf(key, sizeof(key), "%sattention.key_length_mla", prefix);
        uint32_t mla_key_len = cfg_u32(f, key, 0);
        if (mla_key_len > 0) {
            cfg->uses_mla = true;
            snprintf(key, sizeof(key), "%sattention.lora_q", prefix);
            cfg->mla_q_lora_dim = cfg_u32(f, key, 512);
            snprintf(key, sizeof(key), "%sattention.lora_kv", prefix);
            cfg->mla_kv_lora_dim = cfg_u32(f, key, 512);
            snprintf(key, sizeof(key), "%sattention.key_length_rope", prefix);
            cfg->mla_q_rope_dim = cfg_u32(f, key, 64);
            cfg->mla_kv_nope_head_dim = mla_key_len - cfg->mla_q_rope_dim;
            cfg->mla_v_head_dim = cfg->mla_kv_nope_head_dim;
            /* For MLA, head_dim is the full per-head dim. */
            cfg->head_dim = mla_key_len;
            cfg->kv_head_dim = mla_key_len;
            cfg->n_head_kv = 1; /* MLA uses MQA (single KV head) */
        }
    }

    cfg->head_dim   = (key_len > 0) ? key_len : (cfg->n_embd / cfg->n_head);
    cfg->kv_head_dim = cfg->head_dim;   /* Llama: same; attention.key_length
                                         * applies to both. */
    cfg->rope_dim   = (rope_dim > 0) ? rope_dim : cfg->kv_head_dim;
    if (cfg->rope_dim > cfg->kv_head_dim) cfg->rope_dim = cfg->kv_head_dim;

    /* Gemma 4: fill in any sliding-geometry field the metadata left unset, and
     * validate both geometries. Done here because head_dim/rope_dim above are
     * the global values these fall back to. */
    if (cfg->uses_gemma4) {
        if (cfg->head_dim_swa == 0)   cfg->head_dim_swa = cfg->head_dim;
        if (cfg->n_head_kv_swa == 0)  cfg->n_head_kv_swa = cfg->n_head_kv;
        if (cfg->rope_theta_swa == 0.0f) cfg->rope_theta_swa = cfg->rope_theta;
        if (cfg->rope_dim_swa == 0)   cfg->rope_dim_swa = cfg->head_dim_swa;
        if (cfg->rope_dim_swa > cfg->head_dim_swa)
            cfg->rope_dim_swa = cfg->head_dim_swa;
        /* Both KV head counts must divide the (shared) query head count, or
         * the GQA grouping in the attention kernels is undefined. */
        if (cfg->n_head_kv == 0 || cfg->n_head_kv_swa == 0 ||
            cfg->n_head_kv > cfg->n_head || cfg->n_head_kv_swa > cfg->n_head ||
            cfg->n_head % cfg->n_head_kv != 0 ||
            cfg->n_head % cfg->n_head_kv_swa != 0) {
            free(cfg->layer_is_swa);
            cfg->layer_is_swa = NULL;
            return OC_ERR_MODEL;
        }
    }
    /* Muse Glimmer has a single attention geometry — sliding and global
     * layers differ only in window and RoPE/NoPE — so the _swa fields mirror
     * the base ones. Done here, after head_dim/rope_dim are resolved. */
    if (cfg->layer_is_swa != NULL && !cfg->uses_gemma4) {
        cfg->head_dim_swa   = cfg->head_dim;
        cfg->n_head_kv_swa  = cfg->n_head_kv;
        cfg->rope_dim_swa   = cfg->rope_dim;
        cfg->rope_theta_swa = cfg->rope_theta;
    }
    if (no_rope) cfg->rope_dim = 0;   /* preserve arch-specific no-RoPE */
    cfg->tied_embeddings = false;
    cfg->moe_layer_start = 0;
    /* MoE per-token top-k: default to 1 when experts exist but no top-k set. */
    if (cfg->num_experts > 0) {
        if (cfg->num_experts_per_tok == 0) cfg->num_experts_per_tok = 1;
        if (cfg->num_experts_per_tok > cfg->num_experts) {
            cfg->num_experts_per_tok = cfg->num_experts;
        }
        if (cfg->expert_intermediate_size == 0) cfg->expert_intermediate_size = cfg->n_ff;
        /* Parse moe_layer_start (default 0 = all layers are MoE). */
        snprintf(key, sizeof(key), "%smoe_layer_start", prefix);
        cfg->moe_layer_start = cfg_u32(f, key, 0);
        if (cfg->moe_layer_start == 0) {
            cfg->moe_layer_start = cfg_u32(f, "moe_layer_start", 0);
        }
        /* Also check hunyuan-specific key. */
        snprintf(key, sizeof(key), "%smoe_layer_start", prefix);
        uint32_t mlstart = cfg_u32(f, key, 0);
        if (mlstart > 0) cfg->moe_layer_start = mlstart;
    }
    return OC_OK;
}

/* ─── Weight resolution ───────────────────────────────────────────────── */

/* Match a canonical tensor name against the per-layer / global pattern set
 * and store into the model. Returns true if matched. */
static bool assign_tensor(OcLlamaModel *m, const char *cname,
                          const OcGgufMmappedFile *mm,
                          const OcGgufTensorInfo *info)
{
    /* Global tensors. */
    if (strcmp(cname, "tok_embeddings.weight") == 0 ||
        strcmp(cname, "token_embd.weight") == 0) {
        m->tok_embeddings = view_from_info(mm, info);
        return true;
    }
    if (strcmp(cname, "output.weight") == 0) {
        m->output = view_from_info(mm, info);
        return true;
    }
    if (strcmp(cname, "norm.weight") == 0 ||
        strcmp(cname, "output_norm.weight") == 0 ||
        strcmp(cname, "token_embd_norm.weight") == 0) {
        m->final_norm = load_norm(mm, info, m->cfg.n_embd);
        return true;
    }
    /* Final-LayerNorm bias (GPT-2/NeoX/Falcon). */
    if (strcmp(cname, "norm.bias") == 0 ||
        strcmp(cname, "output_norm.bias") == 0) {
        m->final_norm_bias = load_norm(mm, info, m->cfg.n_embd);
        return true;
    }
    /* qwen4exp global tensors: the PLE table stays an mmap view (it is far
     * too large to dequantize) and the hyper-connection head replaces the
     * ordinary output_norm. */
    if (m->cfg.is_qwen4exp) {
        const size_t hc_dim = (size_t)m->cfg.hc_mult * m->cfg.n_embd;
        if (strcmp(cname, "per_layer_token_embd.weight") == 0) {
            m->per_layer_tok_embd = view_from_info(mm, info);
            return true;
        }
        if (strcmp(cname, "output_hc_norm.weight") == 0 ||
            strcmp(cname, "hc_head_norm.weight") == 0) {
            m->output_hc_norm = load_norm(mm, info, hc_dim);
            return true;
        }
        if (strcmp(cname, "output_hc_down.weight") == 0 ||
            strcmp(cname, "hc_head_down.weight") == 0) {
            m->output_hc_down = view_from_info(mm, info);
            return true;
        }
        if (strcmp(cname, "output_hc_up.weight") == 0 ||
            strcmp(cname, "hc_head_up.weight") == 0) {
            m->output_hc_up = view_from_info(mm, info);
            return true;
        }
    }
    /* LongCat n-gram over-embedding: ngram_embd_<i>.weight / ngram_proj_<i>. */
    if (m->cfg.is_longcat && strncmp(cname, "ngram_", 6) == 0) {
        const char *rest = cname + 6;
        bool is_embd = strncmp(rest, "embd_", 5) == 0;
        bool is_proj = strncmp(rest, "proj_", 5) == 0;
        if (is_embd || is_proj) {
            char *nend = NULL;
            unsigned long ti = strtoul(rest + 5, &nend, 10);
            if (nend != rest + 5 && strcmp(nend, ".weight") == 0 &&
                ti < OC_LONGCAT_MAX_NGRAM) {
                if (is_embd) m->ngram_embd[ti] = view_from_info(mm, info);
                else         m->ngram_proj[ti] = view_from_info(mm, info);
                return true;
            }
        }
        return false;
    }
    /* Per-layer: blk.<N>.<suffix> */
    if (strncmp(cname, "blk.", 4) == 0) {
        char *end = NULL;
        unsigned long layer_idx = strtoul(cname + 4, &end, 10);
        if (end == cname + 4 || *end != '.') return false;
        const char *suf = end + 1;
        /* LongCat ScMoE: one GGUF block holds two attention+FFN sub-blocks.
         * Sub-block tensors carry a `_0`/`_1` marker on the stem (before
         * `.weight`/`.bias`); everything else in the block — router, router
         * bias, expert pool, indexer — exists once and belongs to the even
         * sub-layer. */
        char stem[96];
        if (m->cfg.is_longcat) {
            const char *dot = strrchr(suf, '.');
            size_t base = dot ? (size_t)(dot - suf) : strlen(suf);
            if (base >= 2 && suf[base - 2] == '_' &&
                (suf[base - 1] == '0' || suf[base - 1] == '1')) {
                size_t keep = base - 2;
                size_t tail = dot ? strlen(dot) : 0;
                if (keep + tail + 1 > sizeof stem) return false;
                memcpy(stem, suf, keep);
                if (dot) memcpy(stem + keep, dot, tail);
                stem[keep + tail] = '\0';
                layer_idx = layer_idx * 2 + (unsigned long)(suf[base - 1] - '0');
                suf = stem;
            } else {
                layer_idx = layer_idx * 2;
            }
        }
        const bool mtp_block = (m->cfg.nextn_predict_layers > 0 &&
                                layer_idx == m->cfg.n_layer);
        if (layer_idx > m->cfg.n_layer ||
            (layer_idx == m->cfg.n_layer && !mtp_block))
            return false;
        OcLlamaLayer *L = mtp_block ? &m->mtp.layer : &m->layers[layer_idx];
        if (mtp_block && strncmp(suf, "nextn.", 6) == 0) {
            suf += 6;
            if (strcmp(suf, "eh_proj.weight") == 0) {
                m->mtp.eh_proj = view_from_info(mm, info);
            } else if (strcmp(suf, "enorm.weight") == 0) {
                m->mtp.enorm = load_norm(mm, info, m->cfg.n_embd);
            } else if (strcmp(suf, "hnorm.weight") == 0) {
                /* qwen4exp's hnorm is hc_mult wide — it norms each stream
                 * of the hc residual separately (llama.cpp reshapes it to
                 * [n_embd, hc]). */
                m->mtp.hnorm = load_norm(mm, info,
                    m->cfg.is_qwen4exp
                        ? (size_t)m->cfg.hc_mult * m->cfg.n_embd
                        : m->cfg.n_embd);
            } else if (strcmp(suf, "hc_head_norm.weight") == 0) {
                m->mtp.hc_head_norm = load_norm(mm, info,
                    (size_t)m->cfg.hc_mult * m->cfg.n_embd);
            } else if (strcmp(suf, "hc_head_down.weight") == 0) {
                m->mtp.hc_head_down = view_from_info(mm, info);
            } else if (strcmp(suf, "hc_head_up.weight") == 0) {
                m->mtp.hc_head_up = view_from_info(mm, info);
            } else if (strcmp(suf, "shared_head_norm.weight") == 0) {
                m->mtp.shared_head_norm = load_norm(mm, info, m->cfg.n_embd);
            } else if (strcmp(suf, "embed_tokens.weight") == 0) {
                m->mtp.embed_tokens = view_from_info(mm, info);
            } else if (strcmp(suf, "shared_head.weight") == 0 ||
                       strcmp(suf, "shared_head_head.weight") == 0) {
                /* llama.cpp / oxidize-core spell it shared_head_head; older
                 * oxidize-c Qwen3.5 exports used shared_head. */
                m->mtp.shared_head_head = view_from_info(mm, info);
            }
            return true;
        }
        if (strcmp(suf, "attn_norm.weight") == 0) {
            L->attn_norm = load_norm(mm, info, m->cfg.n_embd);
        } else if (strcmp(suf, "ffn_norm.weight") == 0) {
            L->ffn_norm = load_norm(mm, info, m->cfg.n_embd);
        } else if (strcmp(suf, "attn_norm.bias") == 0) {
            L->attn_norm_bias = load_norm(mm, info, m->cfg.n_embd);
        } else if (strcmp(suf, "ffn_norm.bias") == 0) {
            L->ffn_norm_bias = load_norm(mm, info, m->cfg.n_embd);
        } else if (strcmp(suf, "attn_q.weight") == 0) {
            L->attn_q = view_from_info(mm, info);
        } else if (strcmp(suf, "attn_k.weight") == 0) {
            L->attn_k = view_from_info(mm, info);
        } else if (strcmp(suf, "attn_v.weight") == 0) {
            L->attn_v = view_from_info(mm, info);
        } else if (strcmp(suf, "attn_q_norm.weight") == 0) {
            /* Gemma per-head Q/K RMSNorm. Length is the LAYER's head_dim, not
             * the model-wide one — 256 on sliding layers and 512 on global
             * ones — so take it from the tensor's own shape. */
            L->attn_q_norm = load_norm(mm, info, (size_t)info->dims[0]);
        } else if (strcmp(suf, "attn_k_norm.weight") == 0) {
            L->attn_k_norm = load_norm(mm, info, (size_t)info->dims[0]);
        } else if (strcmp(suf, "post_attention_norm.weight") == 0) {
            L->post_attention_norm = load_norm(mm, info, m->cfg.n_embd);
        } else if (strcmp(suf, "post_ffw_norm.weight") == 0) {
            L->post_ffw_norm = load_norm(mm, info, m->cfg.n_embd);
        } else if (strcmp(suf, "layer_output_scale.weight") == 0) {
            /* Single f32 scalar per layer. */
            float *s = load_norm(mm, info, 1);
            if (s != NULL) { L->layer_output_scale = s[0]; free(s); }
        } else if (strcmp(suf, "attn_q.bias") == 0) {
            L->attn_q_bias = load_norm(mm, info, (size_t)info->dims[0]);
        } else if (strcmp(suf, "attn_k.bias") == 0) {
            L->attn_k_bias = load_norm(mm, info, (size_t)info->dims[0]);
        } else if (strcmp(suf, "attn_v.bias") == 0) {
            L->attn_v_bias = load_norm(mm, info, (size_t)info->dims[0]);
        } else if (strcmp(suf, "attn_output.weight") == 0) {
            L->attn_output = view_from_info(mm, info);
        } else if (strcmp(suf, "attn_gate.weight") == 0) {
            L->attn_gate = view_from_info(mm, info);
        } else if (strcmp(suf, "attn_v_exps.weight") == 0) {
            /* K2 MoVA: 3-D [n_embd, kv_row, n_value_experts]; the view's
             * rows are one expert's. */
            L->attn_v_exps = view_from_info(mm, info);
        } else if (strcmp(suf, "attn_v_gate.weight") == 0) {
            L->attn_v_gate = view_from_info(mm, info);
        } else if (strcmp(suf, "attn_v_gate.bias") == 0) {
            free(L->attn_v_gate_b);
            L->attn_v_gate_b = load_norm(mm, info, (size_t)info->dims[0]);
        } else if (strcmp(suf, "attn_qkv.weight") == 0) {
            L->attn_qkv = view_from_info(mm, info);
        } else if (strcmp(suf, "ssm_a") == 0) {
            L->ssm_a = view_from_info(mm, info);
            if (m->cfg.is_qwen4exp && L->ssm_a.qtype != OC_QUANT_F32)
                L->ssm_a_f32 = view_dequant_f32(&L->ssm_a);
        } else if (strcmp(suf, "ssm_alpha.weight") == 0) {
            L->ssm_alpha = view_from_info(mm, info);
        } else if (strcmp(suf, "ssm_beta.weight") == 0) {
            L->ssm_beta = view_from_info(mm, info);
        } else if (strcmp(suf, "ssm_beta_alpha.weight") == 0) {
            /* llama.cpp converter: beta rows then alpha rows in one tensor */
            const OcWeightView ba = view_from_info(mm, info);
            const size_t n_v = m->cfg.ssm_value_heads;
            L->ssm_beta = view_rows(ba, 0, n_v);
            L->ssm_alpha = view_rows(ba, n_v, n_v);
        } else if (strcmp(suf, "attn_qkv_gate.weight") == 0) {
            /* llama.cpp converter: qkv rows then the output-gate rows */
            const OcWeightView qg = view_from_info(mm, info);
            const size_t key_dim = (size_t)m->cfg.ssm_group_count *
                                   m->cfg.ssm_state_size;
            const size_t n_qkv = 2u * key_dim + m->cfg.ssm_inner_size;
            L->attn_qkv = view_rows(qg, 0, n_qkv);
            L->attn_gate = view_rows(qg, n_qkv, m->cfg.ssm_inner_size);
        } else if (strcmp(suf, "ssm_conv1d.weight") == 0) {
            L->ssm_conv1d = view_from_info(mm, info);
            /* oxidize-convert flattens HF [channels, 1, kernel] conv weights
             * to one GGUF dimension. Restore the logical row geometry here. */
            if (info->n_dims == 1 && m->cfg.ssm_conv_kernel != 0 &&
                info->dims[0] % m->cfg.ssm_conv_kernel == 0) {
                L->ssm_conv1d.cols = m->cfg.ssm_conv_kernel;
                L->ssm_conv1d.rows =
                    (size_t)info->dims[0] / m->cfg.ssm_conv_kernel;
                L->ssm_conv1d.row_bytes = oc_quantized_size(
                    L->ssm_conv1d.qtype, L->ssm_conv1d.cols);
            }
            /* qwen4exp files (llama.cpp converter) keep the conv kernel in
             * F16; the delta-net step wants f32, so dequantize once and
             * redirect the view at the owned copy. */
            if (m->cfg.is_qwen4exp &&
                L->ssm_conv1d.qtype != OC_QUANT_F32) {
                L->ssm_conv_f32 = view_dequant_f32(&L->ssm_conv1d);
            }
        } else if (strcmp(suf, "ssm_dt.bias") == 0) {
            L->ssm_dt_bias = view_from_info(mm, info);
            if (m->cfg.is_qwen4exp &&
                L->ssm_dt_bias.qtype != OC_QUANT_F32)
                L->ssm_dt_f32 = view_dequant_f32(&L->ssm_dt_bias);
        } else if (strcmp(suf, "ssm_norm.weight") == 0) {
            L->ssm_norm = view_from_info(mm, info);
            if (m->cfg.is_qwen4exp &&
                L->ssm_norm.qtype != OC_QUANT_F32)
                L->ssm_norm_f32 = view_dequant_f32(&L->ssm_norm);
        } else if (strcmp(suf, "ssm_out.weight") == 0) {
            L->ssm_out = view_from_info(mm, info);
        } else if (strcmp(suf, "ffn_gate.weight") == 0) {
            L->ffn_gate = view_from_info(mm, info);
        } else if (strcmp(suf, "ffn_up.weight") == 0) {
            L->ffn_up = view_from_info(mm, info);
        } else if (strcmp(suf, "ffn_down.weight") == 0) {
            L->ffn_down = view_from_info(mm, info);
        } else if (strcmp(suf, "ffn_gate_inp.weight") == 0) {
            L->ffn_gate_inp = view_from_info(mm, info);
        } else if (strcmp(suf, "ffn_gate_exps.weight") == 0) {
            L->ffn_gate_exps = view_from_info(mm, info);
            if (m->cfg.expert_latent_dim > 0 &&
                (info->n_dims != 3 || info->dims[0] != m->cfg.expert_latent_dim ||
                 info->dims[1] != m->cfg.expert_intermediate_size ||
                 info->dims[2] != m->cfg.num_experts))
                L->latent_tensor_shape_invalid = true;
        } else if (strcmp(suf, "ffn_up_exps.weight") == 0) {
            L->ffn_up_exps = view_from_info(mm, info);
            if (m->cfg.expert_latent_dim > 0 &&
                (info->n_dims != 3 || info->dims[0] != m->cfg.expert_latent_dim ||
                 info->dims[1] != m->cfg.expert_intermediate_size ||
                 info->dims[2] != m->cfg.num_experts))
                L->latent_tensor_shape_invalid = true;
        } else if (strcmp(suf, "ffn_down_exps.weight") == 0) {
            L->ffn_down_exps = view_from_info(mm, info);
            if (m->cfg.expert_latent_dim > 0 &&
                (info->n_dims != 3 || info->dims[0] != m->cfg.expert_intermediate_size ||
                 info->dims[1] != m->cfg.expert_latent_dim ||
                 info->dims[2] != m->cfg.num_experts))
                L->latent_tensor_shape_invalid = true;
        } else if (strcmp(suf, "ffn_latent_d.weight") == 0) {
            L->ffn_latent_d = view_from_info(mm, info);
            if (info->n_dims != 3 || info->dims[0] != m->cfg.n_embd ||
                info->dims[1] != m->cfg.expert_latent_dim ||
                info->dims[2] != m->cfg.expert_latent_group_count)
                L->latent_tensor_shape_invalid = true;
        } else if (strcmp(suf, "ffn_latent_u.weight") == 0) {
            L->ffn_latent_u = view_from_info(mm, info);
            if (info->n_dims != 3 || info->dims[0] != m->cfg.expert_latent_dim ||
                info->dims[1] != m->cfg.n_embd ||
                info->dims[2] != m->cfg.expert_latent_group_count)
                L->latent_tensor_shape_invalid = true;
        } else if (strcmp(suf, "ffn_latent_labels") == 0 ||
                   strcmp(suf, "ffn_latent_labels.weight") == 0) {
            L->ffn_latent_labels = view_from_info(mm, info);
            const bool flat_labels = info->n_dims == 1 &&
                                     info->dims[0] == m->cfg.num_experts;
            const bool row_labels = info->n_dims == 2 && info->dims[0] == 1 &&
                                    info->dims[1] == m->cfg.num_experts;
            if ((!flat_labels && !row_labels) ||
                L->ffn_latent_labels.qtype != OC_QUANT_F32) {
                L->latent_tensor_shape_invalid = true;
            } else {
                L->ffn_latent_labels.rows = 1;
                L->ffn_latent_labels.cols = m->cfg.num_experts;
                L->ffn_latent_labels.row_bytes =
                    (size_t)m->cfg.num_experts * sizeof(float);
            }
        } else if (strcmp(suf, "ffn_gate_shexp.weight") == 0) {
            L->ffn_gate_shexp = view_from_info(mm, info);
        } else if (strcmp(suf, "ffn_up_shexp.weight") == 0) {
            L->ffn_up_shexp = view_from_info(mm, info);
        } else if (strcmp(suf, "ffn_down_shexp.weight") == 0) {
            L->ffn_down_shexp = view_from_info(mm, info);
        } else if (strcmp(suf, "ffn_gate_inp_shexp.weight") == 0) {
            L->ffn_gate_inp_shexp = view_from_info(mm, info);
        } else if (strcmp(suf, "attn_q_a.weight") == 0) {
            L->mla_q_a = view_from_info(mm, info);
        } else if (strcmp(suf, "attn_q_a_norm.weight") == 0) {
            L->mla_q_a_norm = load_norm(mm, info, m->cfg.mla_q_lora_dim);
        } else if (strcmp(suf, "attn_q_b.weight") == 0) {
            L->mla_q_b = view_from_info(mm, info);
        } else if (strcmp(suf, "attn_kv_a_mqa.weight") == 0) {
            L->mla_kv_a_mqa = view_from_info(mm, info);
        } else if (strcmp(suf, "attn_kv_a_norm.weight") == 0) {
            L->mla_kv_a_norm = load_norm(mm, info, m->cfg.mla_kv_lora_dim);
        } else if (strcmp(suf, "attn_k_b.weight") == 0) {
            L->mla_k_b = view_from_info(mm, info);
        } else if (strcmp(suf, "attn_v_b.weight") == 0) {
            L->mla_v_b = view_from_info(mm, info);
        } else if (strcmp(suf, "exp_probs_b.bias") == 0) {
            /* Length is num_experts + zero_expert_count; take it from the
             * tensor rather than recomputing, so a model with a different
             * zero-expert split still binds. */
            L->exp_probs_b = load_norm(mm, info, (size_t)info->dims[0]);
        /* ── qwen4exp: hyper-connection, indexer and PLE suffixes ── */
        } else if (strcmp(suf, "hc_attn_norm.weight") == 0) {
            L->hc_attn_norm = load_norm(mm, info,
                (size_t)m->cfg.hc_mult * m->cfg.n_embd);
        } else if (strcmp(suf, "hc_attn_down.weight") == 0) {
            L->hc_attn_down = view_from_info(mm, info);
        } else if (strcmp(suf, "hc_attn_down_inject.weight") == 0) {
            /* llama.cpp converter fuses down and inject along rows */
            const OcWeightView di = view_from_info(mm, info);
            L->hc_attn_down = view_rows(di, 0, m->cfg.hc_low_rank);
            L->hc_attn_inject = view_rows(di, m->cfg.hc_low_rank, m->cfg.hc_mult);
        } else if (strcmp(suf, "hc_ffn_down_inject.weight") == 0) {
            const OcWeightView di = view_from_info(mm, info);
            L->hc_ffn_down = view_rows(di, 0, m->cfg.hc_low_rank);
            L->hc_ffn_inject = view_rows(di, m->cfg.hc_low_rank, m->cfg.hc_mult);
        } else if (strcmp(suf, "hc_attn_up.weight") == 0) {
            L->hc_attn_up = view_from_info(mm, info);
        } else if (strcmp(suf, "hc_attn_inject.weight") == 0) {
            L->hc_attn_inject = view_from_info(mm, info);
        } else if (strcmp(suf, "hc_ffn_norm.weight") == 0) {
            L->hc_ffn_norm = load_norm(mm, info,
                (size_t)m->cfg.hc_mult * m->cfg.n_embd);
        } else if (strcmp(suf, "hc_ffn_down.weight") == 0) {
            L->hc_ffn_down = view_from_info(mm, info);
        } else if (strcmp(suf, "hc_ffn_up.weight") == 0) {
            L->hc_ffn_up = view_from_info(mm, info);
        } else if (strcmp(suf, "hc_ffn_inject.weight") == 0) {
            L->hc_ffn_inject = view_from_info(mm, info);
        } else if (strcmp(suf, "indexer.q_proj.weight") == 0) {
            L->indexer_q_proj = view_from_info(mm, info);
        } else if (strcmp(suf, "indexer.k_proj.weight") == 0) {
            L->indexer_k_proj = view_from_info(mm, info);
        } else if (strcmp(suf, "indexer.q_norm.weight") == 0) {
            L->indexer_q_norm = load_norm(mm, info, (size_t)info->dims[0]);
        } else if (strcmp(suf, "indexer.k_norm.weight") == 0) {
            L->indexer_k_norm = load_norm(mm, info, (size_t)info->dims[0]);
        } else if (strcmp(suf, "ple_key.weight") == 0) {
            L->ple_key = view_from_info(mm, info);
        } else if (strcmp(suf, "ple_value.weight") == 0) {
            L->ple_value = view_from_info(mm, info);
        } else if (strcmp(suf, "ple_norm_key.weight") == 0) {
            L->ple_norm_key = load_norm(mm, info,
                (size_t)m->cfg.hc_mult * m->cfg.n_embd);
        } else if (strcmp(suf, "ple_norm_query.weight") == 0) {
            L->ple_norm_query = load_norm(mm, info,
                (size_t)m->cfg.hc_mult * m->cfg.n_embd);
        } else if (strcmp(suf, "ple_norm_conv.weight") == 0) {
            L->ple_norm_conv = load_norm(mm, info,
                (size_t)m->cfg.hc_mult * m->cfg.n_embd);
        } else if (strcmp(suf, "ple_conv1d.weight") == 0) {
            /* [kernel, hc_dim] view; the conv math wants f32 even when the
             * file keeps it in F16. */
            L->ple_conv1d = view_from_info(mm, info);
            L->ple_conv_w = load_f32_2d(mm, info);
        } else {
            return false;   /* unrecognized suffix; not an error */
        }
        return true;
    }
    return false;
}

/* K2-Horizon MTP head (SPEC.md): nextn.{eh_proj,enorm,hnorm,shared_head_norm}
 * plus one dense K2 block (grouped norms, plain attn_v, softplus attn_gate,
 * SwiGLU FFN of width n_ff). It reuses the target's token_embd and output.
 * Returns OC_OK with mtp.present = false when no MTP tensors were bound. */
static OcError k2_mtp_bind(OcLlamaModel *m)
{
    const OcLlamaConfig *c = &m->cfg;
    OcLlamaLayer *M = &m->mtp.layer;
    const bool any = M->attn_q.data || m->mtp.eh_proj.data || M->attn_norm;
    if (!any) {
        oc_log(OC_LOG_WARN, "k2: nextn_predict_layers set but no blk.%u "
               "tensors; MTP disabled", c->n_layer);
        m->mtp.present = false;
        return OC_OK;
    }
    const size_t D = c->n_embd;
    const size_t nq = (size_t)c->n_head * c->head_dim;
    const size_t kv = (size_t)c->n_head_kv * c->head_dim;
#define K2M_CHECK(v, r, cc) ((v).data != NULL && (v).rows == (r) && (v).cols == (cc))
    const bool ok =
        K2M_CHECK(m->mtp.eh_proj, D, 2u * D) &&
        m->mtp.enorm && m->mtp.hnorm && m->mtp.shared_head_norm &&
        M->attn_norm && M->ffn_norm &&
        K2M_CHECK(M->attn_q, nq, D) && K2M_CHECK(M->attn_k, kv, D) &&
        K2M_CHECK(M->attn_v, kv, D) && K2M_CHECK(M->attn_gate, nq, D) &&
        K2M_CHECK(M->attn_output, D, nq) &&
        K2M_CHECK(M->ffn_gate, c->n_ff, D) && K2M_CHECK(M->ffn_up, c->n_ff, D) &&
        K2M_CHECK(M->ffn_down, D, c->n_ff) &&
        M->ffn_gate_inp.data == NULL && M->attn_v_exps.data == NULL &&
        c->head_dim == c->kv_head_dim;
#undef K2M_CHECK
    if (!ok) {
        oc_log(OC_LOG_ERROR, "k2: MTP block blk.%u tensors missing or "
               "mis-shaped", c->n_layer);
        m->mtp.present = false;
        return OC_ERR_TENSOR;
    }
    if (m->mtp.embed_tokens.data != NULL &&
        (m->mtp.embed_tokens.cols != D ||
         m->mtp.embed_tokens.rows != m->tok_embeddings.rows)) {
        oc_log(OC_LOG_ERROR, "k2: nextn.embed_tokens mis-shaped");
        return OC_ERR_TENSOR;
    }
    if (m->mtp.shared_head_head.data != NULL &&
        (m->mtp.shared_head_head.cols != D ||
         m->mtp.shared_head_head.rows != m->output.rows)) {
        oc_log(OC_LOG_ERROR, "k2: nextn.shared_head_head mis-shaped");
        return OC_ERR_TENSOR;
    }
    M->kind = OC_LLAMA_LAYER_FULL_ATTENTION;
    M->head_dim = c->head_dim;
    M->n_head_kv = c->n_head_kv;
    M->rope_dim = c->rope_dim;
    M->rope_theta = c->rope_theta;
    M->sliding_window = 0;
    M->use_rope = true;
    M->kv_cache_index = c->n_layer;
    if (M->layer_output_scale == 0.0f) M->layer_output_scale = 1.0f;
    m->mtp.present = true;
    oc_log(OC_LOG_INFO, "k2: MTP/nextn head bound (blk.%u)", c->n_layer);
    return OC_OK;
}

static OcError resolve_weights(OcLlamaModel *m)
{
    OcArena *arena = oc_arena_new(1u << 20);   /* 1 MiB for mapped names */
    if (arena == NULL) return OC_ERR_OOM;
    OcGgufTensorInfo *infos = NULL;
    size_t n = 0;
    OcError e = oc_gguf_map_mapped_tensor_infos(&m->gguf, arena, &infos, &n);
    if (e != OC_OK) { oc_arena_free(arena); return e; }

    /* Per-layer defaults, applied before binding so a tensor that is present
     * simply overwrites them. layer_output_scale must start at 1.0 (identity),
     * not the 0.0 that calloc gives — a zero scale silently zeroes the layer. */
    for (uint32_t l = 0; l < m->cfg.n_layer; l++) {
        m->layers[l].layer_output_scale = 1.0f;
    }
    m->mtp.layer.layer_output_scale = 1.0f;

    for (size_t i = 0; i < n; i++) {
        const char *cname = infos[i].name;   /* already canonical-mapped */
        if (m->cfg.is_qwen4exp &&
            (strstr(cname, ".hc_attn_down_inject.weight") ||
             strstr(cname, ".hc_ffn_down_inject.weight")) &&
            (infos[i].n_dims != 2 ||
             infos[i].dims[1] != (uint64_t)m->cfg.hc_low_rank + m->cfg.hc_mult ||
             infos[i].dims[0] != (uint64_t)m->cfg.hc_mult * m->cfg.n_embd)) {
            oc_log(OC_LOG_ERROR, "llama: invalid fused hyper-connection shape: %s", cname);
            oc_arena_free(arena);
            return OC_ERR_TENSOR;
        }
        if (m->cfg.is_qwen35 && strstr(cname, "_exps.weight") != NULL &&
            (infos[i].n_dims != 3 ||
             infos[i].dims[2] != m->cfg.num_experts)) {
            oc_log(OC_LOG_ERROR, "llama: qwen35 expert tensor shape mismatch: %s",
                   cname);
            oc_arena_free(arena);
            return OC_ERR_TENSOR;
        }
        if (m->cfg.is_k2 &&
            ((strstr(cname, "attn_v_exps.weight") != NULL &&
              (infos[i].n_dims != 3 ||
               infos[i].dims[2] != m->cfg.value_expert_count)) ||
             (strstr(cname, "attn_v_gate.bias") != NULL &&
              infos[i].dims[0] != m->cfg.value_expert_count))) {
            oc_log(OC_LOG_ERROR, "llama: k2 value-expert tensor shape "
                   "mismatch: %s", cname);
            oc_arena_free(arena);
            return OC_ERR_TENSOR;
        }
        assign_tensor(m, cname, &m->gguf, &infos[i]);
    }
    oc_arena_free(arena);

    /* Validate critical tensors. */
    if (m->tok_embeddings.data == NULL) {
        oc_log(OC_LOG_ERROR, "llama: tok_embeddings.weight not found");
        return OC_ERR_MODEL;
    }
    /* If output.weight absent → tied embeddings. */
    if (m->output.data == NULL) {
        m->output = m->tok_embeddings;
        m->cfg.tied_embeddings = true;
    }
    /* qwen4exp has no output_norm: the final hyper-connection head is the
     * normalizer. Its presence is asserted by the is_qwen4exp block below. */
    if (m->final_norm == NULL && !m->cfg.is_qwen4exp) {
        oc_log(OC_LOG_ERROR, "llama: norm.weight not found");
        return OC_ERR_MODEL;
    }
    /* Infer n_ff from ffn_gate if metadata was absent. */
    if (m->cfg.n_ff == 0 && m->layers[0].ffn_gate.rows > 0) {
        m->cfg.n_ff = (uint32_t)m->layers[0].ffn_gate.rows;
    }

    /* Resolve each layer's attention geometry once, here, so neither forward
     * pass has to re-derive it from the layer index. For everything except
     * Gemma 4 this is just the model-wide values copied down. */
    for (uint32_t l = 0; l < m->cfg.n_layer; l++) {
        OcLlamaLayer *L = &m->layers[l];
        const bool swa = m->cfg.layer_is_swa != NULL && m->cfg.layer_is_swa[l];
        L->head_dim   = swa ? m->cfg.head_dim_swa   : m->cfg.head_dim;
        L->n_head_kv  = swa ? m->cfg.n_head_kv_swa  : m->cfg.n_head_kv;
        L->rope_dim   = swa ? m->cfg.rope_dim_swa   : m->cfg.rope_dim;
        L->rope_theta = swa ? m->cfg.rope_theta_swa : m->cfg.rope_theta;
        L->sliding_window = swa ? m->cfg.sliding_window : 0u;
        /* Muse Glimmer runs RoPE on sliding layers and NoPE on global ones;
         * every other architecture ropes every layer. */
        L->use_rope = !m->cfg.rope_swa_only || swa;

        /* Gemma 4 global layers reuse the K projection as V, and so ship no
         * attn_v tensor. Alias rather than special-casing every consumer.
         * Only do this when attn_v is genuinely absent: a model that has both
         * must keep them distinct even if the flag is set. */
        if (m->cfg.k_eq_v && L->attn_v.data == NULL && L->attn_k.data != NULL) {
            L->attn_v = L->attn_k;
        }

        /* Every layer must now have a coherent shape, or the forward passes
         * would read past a projection. Catch it at load with a clear
         * message rather than as a segfault mid-generation. */
        if (L->attn_q.data != NULL && !m->cfg.is_qwen35 &&
            !m->cfg.is_qwen4exp) {
            if (L->head_dim == 0 || L->n_head_kv == 0 ||
                L->attn_q.rows != (size_t)m->cfg.n_head * L->head_dim ||
                L->attn_k.rows != (size_t)L->n_head_kv * L->head_dim) {
                oc_log(OC_LOG_ERROR,
                       "llama: layer %u geometry mismatch: attn_q rows=%zu "
                       "(expected %u*%u), attn_k rows=%zu (expected %u*%u)",
                       l, L->attn_q.rows, m->cfg.n_head, L->head_dim,
                       L->attn_k.rows, L->n_head_kv, L->head_dim);
                return OC_ERR_MODEL;
            }
        }
    }
    if (m->cfg.is_qwen35) {
        const bool has_recurrent_layers = m->cfg.full_attention_interval > 1;
        if (m->cfg.full_attention_interval == 0 ||
            (has_recurrent_layers &&
             (m->cfg.ssm_group_count == 0 || m->cfg.ssm_state_size == 0 ||
              m->cfg.ssm_value_heads == 0 || m->cfg.ssm_inner_size == 0 ||
              m->cfg.ssm_conv_kernel == 0 ||
              m->cfg.ssm_inner_size % m->cfg.ssm_value_heads != 0 ||
              m->cfg.ssm_group_count > SIZE_MAX / m->cfg.ssm_state_size))) {
            oc_log(OC_LOG_ERROR, "llama: invalid qwen35 recurrent geometry");
            return OC_ERR_MODEL;
        }
        uint32_t state_index = 0;
        uint32_t kv_index = 0;
        const size_t key_dim = (size_t)m->cfg.ssm_group_count *
                               m->cfg.ssm_state_size;
        if (key_dim > (SIZE_MAX - m->cfg.ssm_inner_size) / 2u) {
            oc_log(OC_LOG_ERROR, "llama: qwen35 recurrent geometry overflow");
            return OC_ERR_MODEL;
        }
        const size_t conv_dim = 2 * key_dim + m->cfg.ssm_inner_size;
        const size_t value_dim = has_recurrent_layers
            ? m->cfg.ssm_inner_size / m->cfg.ssm_value_heads
            : 0;
        for (uint32_t l = 0; l < m->cfg.n_layer; l++) {
            OcLlamaLayer *L = &m->layers[l];
            const bool has_full = L->attn_q.data || L->attn_k.data ||
                                  L->attn_v.data || L->attn_output.data;
            const bool has_recurrent = L->attn_qkv.data || L->attn_gate.data ||
                                       L->ssm_alpha.data || L->ssm_conv1d.data;
            if (has_full == has_recurrent) {
                const bool scheduled_full =
                    (l + 1u) % m->cfg.full_attention_interval == 0;
                oc_log(OC_LOG_ERROR, "llama: missing qwen35 tensor blk.%u.%s",
                       l, scheduled_full ? "attn_q.weight" :
                                           "ssm_alpha.weight");
                return OC_ERR_TENSOR;
            }
            if (has_recurrent) {
                L->kind = OC_LLAMA_LAYER_QWEN35_RECURRENT;
                L->state_index = state_index++;
                if (!L->ssm_alpha.data) {
                    oc_log(OC_LOG_ERROR,
                           "llama: missing qwen35 tensor blk.%u.ssm_alpha.weight",
                           l);
                    return OC_ERR_TENSOR;
                }
                if (!L->attn_gate.data || L->attn_gate.cols != m->cfg.n_embd ||
                    L->attn_gate.rows != m->cfg.ssm_inner_size ||
                    !L->attn_qkv.data || L->attn_qkv.cols != m->cfg.n_embd ||
                    L->attn_qkv.rows != conv_dim || !L->ssm_a.data ||
                    L->ssm_a.cols != m->cfg.ssm_value_heads ||
                    L->ssm_alpha.cols != m->cfg.n_embd ||
                    L->ssm_alpha.rows != m->cfg.ssm_value_heads ||
                    !L->ssm_beta.data || L->ssm_beta.cols != m->cfg.n_embd ||
                    L->ssm_beta.rows != m->cfg.ssm_value_heads ||
                    !L->ssm_conv1d.data || L->ssm_conv1d.qtype != OC_QUANT_F32 ||
                    L->ssm_conv1d.cols != m->cfg.ssm_conv_kernel ||
                    L->ssm_conv1d.rows != conv_dim || !L->ssm_dt_bias.data ||
                    L->ssm_dt_bias.qtype != OC_QUANT_F32 ||
                    L->ssm_dt_bias.cols != m->cfg.ssm_value_heads ||
                    !L->ssm_norm.data || L->ssm_norm.qtype != OC_QUANT_F32 ||
                    L->ssm_norm.cols != value_dim ||
                    L->ssm_a.qtype != OC_QUANT_F32 ||
                    !L->ssm_out.data ||
                    L->ssm_out.cols != m->cfg.ssm_inner_size ||
                    L->ssm_out.rows != m->cfg.n_embd) {
                    oc_log(OC_LOG_ERROR,
                           "llama: qwen35 recurrent tensor shape mismatch in blk.%u",
                           l);
                    return OC_ERR_TENSOR;
                }
            } else {
                L->kind = OC_LLAMA_LAYER_FULL_ATTENTION;
                L->kv_cache_index = kv_index++;
                const size_t q_rows = 2u * (size_t)m->cfg.n_head *
                                      m->cfg.head_dim;
                const size_t kv_rows = (size_t)m->cfg.n_head_kv *
                                       m->cfg.head_dim;
                if (!L->attn_q.data || L->attn_q.cols != m->cfg.n_embd ||
                    L->attn_q.rows != q_rows ||
                    !L->attn_k.data || L->attn_k.cols != m->cfg.n_embd ||
                    L->attn_k.rows != kv_rows ||
                    !L->attn_v.data || L->attn_v.cols != m->cfg.n_embd ||
                    L->attn_v.rows != kv_rows ||
                    !L->attn_output.data ||
                    L->attn_output.cols !=
                        (size_t)m->cfg.n_head * m->cfg.head_dim ||
                    L->attn_output.rows != m->cfg.n_embd ||
                    !L->attn_q_norm || !L->attn_k_norm) {
                    oc_log(OC_LOG_ERROR,
                           "llama: qwen35 full-attention tensor shape mismatch in blk.%u",
                           l);
                    return OC_ERR_TENSOR;
                }
            }
            const bool invalid_moe = m->cfg.num_experts > 0 &&
                (!L->ffn_gate_inp.data || !L->ffn_gate_exps.data ||
                 !L->ffn_up_exps.data || !L->ffn_down_exps.data ||
                 !L->ffn_gate_shexp.data || !L->ffn_up_shexp.data ||
                 !L->ffn_down_shexp.data || !L->ffn_gate_inp_shexp.data ||
                 L->ffn_gate_inp.cols != m->cfg.n_embd ||
                 L->ffn_gate_inp.rows != m->cfg.num_experts ||
                 L->ffn_gate_exps.cols != m->cfg.n_embd ||
                 L->ffn_gate_exps.rows != m->cfg.expert_intermediate_size ||
                 L->ffn_up_exps.cols != m->cfg.n_embd ||
                 L->ffn_up_exps.rows != m->cfg.expert_intermediate_size ||
                 L->ffn_down_exps.cols != m->cfg.expert_intermediate_size ||
                 L->ffn_down_exps.rows != m->cfg.n_embd ||
                 L->ffn_gate_shexp.cols != m->cfg.n_embd ||
                 L->ffn_gate_shexp.rows !=
                     m->cfg.shared_expert_intermediate_size ||
                 L->ffn_up_shexp.cols != m->cfg.n_embd ||
                 L->ffn_up_shexp.rows !=
                     m->cfg.shared_expert_intermediate_size ||
                 L->ffn_down_shexp.cols !=
                     m->cfg.shared_expert_intermediate_size ||
                 L->ffn_down_shexp.rows != m->cfg.n_embd ||
                 L->ffn_gate_inp_shexp.cols != m->cfg.n_embd);
            const bool invalid_dense = m->cfg.num_experts == 0 &&
                (!L->ffn_gate.data || !L->ffn_up.data || !L->ffn_down.data ||
                 L->ffn_gate.cols != m->cfg.n_embd ||
                 L->ffn_gate.rows != m->cfg.n_ff ||
                 L->ffn_up.cols != m->cfg.n_embd ||
                 L->ffn_up.rows != m->cfg.n_ff ||
                 L->ffn_down.cols != m->cfg.n_ff ||
                 L->ffn_down.rows != m->cfg.n_embd);
            if (!L->attn_norm || !L->post_attention_norm || invalid_moe ||
                invalid_dense) {
                oc_log(OC_LOG_ERROR, "llama: incomplete qwen35 block %u", l);
                return OC_ERR_TENSOR;
            }
        }
        m->cfg.n_recurrent_layers = state_index;
        m->cfg.n_full_attention_layers = kv_index;
        OcLlamaLayer *M = &m->mtp.layer;
        const bool mtp_full = M->attn_q.data && M->attn_k.data &&
                              M->attn_v.data && M->attn_output.data &&
                              M->attn_norm && m->mtp.eh_proj.data &&
                              m->mtp.enorm && m->mtp.hnorm;
        if (mtp_full) {
            const size_t q_rows = 2u * (size_t)m->cfg.n_head * m->cfg.head_dim;
            const size_t kv_rows = (size_t)m->cfg.n_head_kv * m->cfg.head_dim;
            const bool dense_ok = m->cfg.num_experts > 0 ||
                (M->ffn_gate.data && M->ffn_up.data && M->ffn_down.data);
            if (M->attn_q.rows == q_rows && M->attn_k.rows == kv_rows &&
                M->attn_v.rows == kv_rows && dense_ok &&
                m->mtp.eh_proj.cols == 2u * m->cfg.n_embd &&
                m->mtp.eh_proj.rows == m->cfg.n_embd) {
                M->kind = OC_LLAMA_LAYER_FULL_ATTENTION;
                M->head_dim = m->cfg.head_dim;
                M->n_head_kv = m->cfg.n_head_kv;
                M->rope_dim = m->cfg.rope_dim;
                M->rope_theta = m->cfg.rope_theta;
                M->use_rope = true;
                M->kv_cache_index = kv_index;
                m->mtp.present = true;
                oc_log(OC_LOG_INFO, "llama: MTP/nextn block loaded (draft k=%u)",
                       OC_MTP_DEFAULT_DRAFT);
            }
        }
    }
    if (m->cfg.is_qwen4exp) {
        /* Same layer-kind split as qwen35 — the tensors decide, but the
         * GGUF's attention.recurrent_layers map (or the interval, when the
         * array is absent) must agree with what was actually bound. The
         * hc_* blocks replace both attn_norm and ffn_norm; the shared-expert
         * gate (ffn_gate_inp_shexp) is mandatory on this arch. */
        const size_t key_dim = (size_t)m->cfg.ssm_group_count *
                               m->cfg.ssm_state_size;
        const size_t conv_dim = 2 * key_dim + m->cfg.ssm_inner_size;
        const size_t value_dim = m->cfg.ssm_inner_size / m->cfg.ssm_value_heads;
        const size_t hc_dim = (size_t)m->cfg.hc_mult * m->cfg.n_embd;
        uint32_t state_index = 0;
        uint32_t kv_index = 0;
        for (uint32_t l = 0; l < m->cfg.n_layer; l++) {
            OcLlamaLayer *L = &m->layers[l];
            L->expert_latent_dim = m->cfg.expert_latent_dim;
            const bool has_full = L->attn_q.data || L->attn_k.data ||
                                  L->attn_v.data || L->attn_output.data;
            const bool has_recurrent = L->attn_qkv.data || L->attn_gate.data ||
                                       L->ssm_alpha.data || L->ssm_conv1d.data;
            if (has_full == has_recurrent) {
                const bool scheduled_recr = m->cfg.recurrent_layers
                    ? m->cfg.recurrent_layers[l] != 0
                    : (l + 1u) % m->cfg.full_attention_interval != 0;
                oc_log(OC_LOG_ERROR, "llama: missing qwen4exp tensor blk.%u.%s",
                       l, scheduled_recr ? "ssm_alpha.weight" :
                                           "attn_q.weight");
                return OC_ERR_TENSOR;
            }
            if (has_recurrent) {
                L->kind = OC_LLAMA_LAYER_QWEN35_RECURRENT;
                L->state_index = state_index++;
                /* ssm_conv1d/ssm_dt_bias/ssm_norm/ssm_a arrive here already
                 * redirected to f32 copies when the file quantized them, so
                 * the qtype checks below see OC_QUANT_F32 either way. */
                if (!L->attn_gate.data || L->attn_gate.cols != m->cfg.n_embd ||
                    L->attn_gate.rows != m->cfg.ssm_inner_size ||
                    !L->attn_qkv.data || L->attn_qkv.cols != m->cfg.n_embd ||
                    L->attn_qkv.rows != conv_dim || !L->ssm_a.data ||
                    L->ssm_a.cols != m->cfg.ssm_value_heads ||
                    L->ssm_alpha.cols != m->cfg.n_embd ||
                    L->ssm_alpha.rows != m->cfg.ssm_value_heads ||
                    !L->ssm_beta.data || L->ssm_beta.cols != m->cfg.n_embd ||
                    L->ssm_beta.rows != m->cfg.ssm_value_heads ||
                    !L->ssm_conv1d.data ||
                    L->ssm_conv1d.qtype != OC_QUANT_F32 ||
                    L->ssm_conv1d.cols != m->cfg.ssm_conv_kernel ||
                    L->ssm_conv1d.rows != conv_dim || !L->ssm_dt_bias.data ||
                    L->ssm_dt_bias.qtype != OC_QUANT_F32 ||
                    L->ssm_dt_bias.cols != m->cfg.ssm_value_heads ||
                    !L->ssm_norm.data || L->ssm_norm.qtype != OC_QUANT_F32 ||
                    L->ssm_norm.cols != value_dim ||
                    !L->ssm_out.data ||
                    L->ssm_out.cols != m->cfg.ssm_inner_size ||
                    L->ssm_out.rows != m->cfg.n_embd) {
                    oc_log(OC_LOG_ERROR,
                           "llama: qwen4exp recurrent tensor shape mismatch in blk.%u",
                           l);
                    return OC_ERR_TENSOR;
                }
            } else {
                L->kind = OC_LLAMA_LAYER_FULL_ATTENTION;
                L->kv_cache_index = kv_index++;
                const size_t q_rows = 2u * (size_t)m->cfg.n_head *
                                      m->cfg.head_dim;
                const size_t kv_rows = (size_t)m->cfg.n_head_kv *
                                       m->cfg.head_dim;
                if (!L->attn_q.data || L->attn_q.cols != m->cfg.n_embd ||
                    L->attn_q.rows != q_rows ||
                    !L->attn_k.data || L->attn_k.cols != m->cfg.n_embd ||
                    L->attn_k.rows != kv_rows ||
                    !L->attn_v.data || L->attn_v.cols != m->cfg.n_embd ||
                    L->attn_v.rows != kv_rows ||
                    !L->attn_output.data ||
                    L->attn_output.cols !=
                        (size_t)m->cfg.n_head * m->cfg.head_dim ||
                    L->attn_output.rows != m->cfg.n_embd ||
                    !L->attn_q_norm || !L->attn_k_norm) {
                    oc_log(OC_LOG_ERROR,
                           "llama: qwen4exp full-attention tensor shape mismatch in blk.%u",
                           l);
                    return OC_ERR_TENSOR;
                }
                /* QSA indexer weights are bound but optional: the dense
                 * attention path is exact while fewer than indexer_top_k
                 * positions exist. Missing indexer weights just pin the
                 * layer to dense attention for now. */
            }
            /* Hyper-connection block sanity, both sublayers. */
            if (!L->hc_attn_norm || !L->hc_ffn_norm ||
                !L->hc_attn_down.data || L->hc_attn_down.rows != m->cfg.hc_low_rank ||
                L->hc_attn_down.cols != hc_dim ||
                !L->hc_attn_up.data || L->hc_attn_up.rows != hc_dim ||
                L->hc_attn_up.cols != m->cfg.hc_low_rank ||
                !L->hc_ffn_down.data || L->hc_ffn_down.rows != m->cfg.hc_low_rank ||
                L->hc_ffn_down.cols != hc_dim ||
                !L->hc_ffn_up.data || L->hc_ffn_up.rows != hc_dim ||
                L->hc_ffn_up.cols != m->cfg.hc_low_rank ||
                (L->hc_attn_inject.data != NULL &&
                 (L->hc_attn_inject.rows != m->cfg.hc_mult ||
                  L->hc_attn_inject.cols != hc_dim)) ||
                (L->hc_ffn_inject.data != NULL &&
                 (L->hc_ffn_inject.rows != m->cfg.hc_mult ||
                  L->hc_ffn_inject.cols != hc_dim))) {
                oc_log(OC_LOG_ERROR,
                       "llama: qwen4exp hyper-connection tensors missing or "
                       "mis-shaped in blk.%u", l);
                return OC_ERR_TENSOR;
            }
            /* Native per-expert EXL3 replaces the stacked expert views; the
             * router, shared expert and its gate keep their ordinary views. */
            const bool moe_exl3 =
                L->exl3_gate && L->exl3_up && L->exl3_down;
            const bool latent = m->cfg.expert_latent_dim > 0;
            const bool any_latent_tensor = L->ffn_latent_d.data != NULL ||
                L->ffn_latent_u.data != NULL ||
                L->ffn_latent_labels.data != NULL;
            bool bad_latent_labels = false;
            if (latent && !L->latent_tensor_shape_invalid &&
                L->ffn_latent_labels.data != NULL &&
                L->ffn_latent_labels.qtype == OC_QUANT_F32 &&
                L->ffn_latent_labels.rows == 1 &&
                L->ffn_latent_labels.cols == m->cfg.num_experts) {
                const float *labels = (const float *)L->ffn_latent_labels.data;
                for (uint32_t e = 0; e < m->cfg.num_experts; e++) {
                    const float label = labels[e];
                    if (!isfinite(label) || label < 0.0f ||
                        label >= (float)m->cfg.expert_latent_group_count ||
                        floorf(label) != label) {
                        bad_latent_labels = true;
                        break;
                    }
                }
            } else if (latent) {
                bad_latent_labels = true;
            }
            const size_t routed_input = latent ? m->cfg.expert_latent_dim
                                               : m->cfg.n_embd;
            const size_t routed_output = latent ? m->cfg.expert_latent_dim
                                                : m->cfg.n_embd;
            const bool invalid_latent = latent
                ? (moe_exl3 || L->latent_tensor_shape_invalid ||
                   !L->ffn_latent_d.data ||
                   L->ffn_latent_d.cols != m->cfg.n_embd ||
                   L->ffn_latent_d.rows != m->cfg.expert_latent_dim ||
                   !L->ffn_latent_u.data ||
                   L->ffn_latent_u.cols != m->cfg.expert_latent_dim ||
                   L->ffn_latent_u.rows != m->cfg.n_embd ||
                   bad_latent_labels)
                : any_latent_tensor;
            const bool invalid_moe = m->cfg.num_experts > 0 && !moe_exl3 &&
                (!L->ffn_gate_inp.data || !L->ffn_gate_exps.data ||
                 !L->ffn_up_exps.data || !L->ffn_down_exps.data ||
                 !L->ffn_gate_shexp.data || !L->ffn_up_shexp.data ||
                 !L->ffn_down_shexp.data || !L->ffn_gate_inp_shexp.data ||
                 L->ffn_gate_inp.cols != m->cfg.n_embd ||
                 L->ffn_gate_inp.rows != m->cfg.num_experts ||
                 L->ffn_gate_exps.cols != routed_input ||
                 L->ffn_gate_exps.rows != m->cfg.expert_intermediate_size ||
                 L->ffn_up_exps.cols != routed_input ||
                 L->ffn_up_exps.rows != m->cfg.expert_intermediate_size ||
                 L->ffn_down_exps.cols != m->cfg.expert_intermediate_size ||
                 L->ffn_down_exps.rows != routed_output ||
                 L->ffn_gate_shexp.cols != m->cfg.n_embd ||
                 L->ffn_gate_shexp.rows !=
                     m->cfg.shared_expert_intermediate_size ||
                 L->ffn_up_shexp.cols != m->cfg.n_embd ||
                 L->ffn_up_shexp.rows !=
                     m->cfg.shared_expert_intermediate_size ||
                 L->ffn_down_shexp.cols !=
                     m->cfg.shared_expert_intermediate_size ||
                 L->ffn_down_shexp.rows != m->cfg.n_embd ||
                 L->ffn_gate_inp_shexp.cols != m->cfg.n_embd);
            if (invalid_moe || invalid_latent) {
                oc_log(OC_LOG_ERROR,
                       "llama: incomplete or mis-shaped qwen4exp %s block %u",
                       latent ? "latent-MoE" : "MoE", l);
                return OC_ERR_TENSOR;
            }
        }
        m->cfg.n_recurrent_layers = state_index;
        m->cfg.n_full_attention_layers = kv_index;
        /* MTP head (blk.n_layer): a full-attention HC block of the same
         * tensor family plus nextn.*. Its KV cache is one slot past the
         * compacted attention caches. Attention/delta state inside it is
         * keyed off mtp.layer, reached through layer_for_attn. */
        {
            OcLlamaLayer *M = &m->mtp.layer;
            const size_t q_rows = 2u * (size_t)m->cfg.n_head * m->cfg.head_dim;
            const size_t kv_rows = (size_t)m->cfg.n_head_kv * m->cfg.head_dim;
            const bool m_moe_exl3 =
                M->exl3_gate && M->exl3_up && M->exl3_down;
            const bool m_full_width_experts = !M->ffn_latent_d.data &&
                !M->ffn_latent_u.data && !M->ffn_latent_labels.data &&
                (m_moe_exl3 ||
                 (M->ffn_gate_exps.cols == m->cfg.n_embd &&
                  M->ffn_gate_exps.rows == m->cfg.expert_intermediate_size &&
                  M->ffn_up_exps.cols == m->cfg.n_embd &&
                  M->ffn_up_exps.rows == m->cfg.expert_intermediate_size &&
                  M->ffn_down_exps.cols == m->cfg.expert_intermediate_size &&
                  M->ffn_down_exps.rows == m->cfg.n_embd));
            const bool mtp_full =
                M->attn_q.data && M->attn_q.rows == q_rows &&
                M->attn_q.cols == m->cfg.n_embd &&
                M->attn_k.data && M->attn_k.rows == kv_rows &&
                M->attn_v.data && M->attn_v.rows == kv_rows &&
                M->attn_output.data &&
                M->attn_output.cols == (size_t)m->cfg.n_head * m->cfg.head_dim &&
                M->attn_output.rows == m->cfg.n_embd &&
                M->attn_q_norm && M->attn_k_norm &&
                M->hc_attn_norm && M->hc_ffn_norm &&
                M->hc_attn_down.data && M->hc_attn_up.data &&
                M->hc_ffn_down.data && M->hc_ffn_up.data &&
                M->ffn_gate_inp.data &&
                (m_moe_exl3 ||
                 (M->ffn_gate_exps.data &&
                  M->ffn_up_exps.data && M->ffn_down_exps.data)) &&
                M->ffn_gate_shexp.data && M->ffn_up_shexp.data &&
                M->ffn_down_shexp.data && M->ffn_gate_inp_shexp.data &&
                m->mtp.eh_proj.data &&
                m->mtp.eh_proj.cols == 2u * m->cfg.n_embd &&
                m->mtp.eh_proj.rows == m->cfg.n_embd &&
                m->mtp.enorm && m->mtp.hnorm && m->mtp.hc_head_norm &&
                m->mtp.hc_head_down.data &&
                m->mtp.hc_head_down.rows == m->cfg.hc_low_rank &&
                m->mtp.hc_head_down.cols == hc_dim &&
                m->mtp.hc_head_up.data &&
                m->mtp.hc_head_up.rows == hc_dim &&
                m->mtp.hc_head_up.cols == m->cfg.hc_low_rank;
            if (mtp_full && !m_full_width_experts) {
                oc_log(OC_LOG_WARN,
                       "llama: qwen4exp MTP block has latent tensors or "
                       "routed experts that are not full width — running "
                       "without speculative decoding");
            } else if (mtp_full) {
                M->kind = OC_LLAMA_LAYER_FULL_ATTENTION;
                M->head_dim = m->cfg.head_dim;
                M->n_head_kv = m->cfg.n_head_kv;
                M->rope_dim = m->cfg.rope_dim;
                M->rope_theta = m->cfg.rope_theta;
                M->use_rope = true;
                M->kv_cache_index = kv_index;
                m->mtp.present = true;
                oc_log(OC_LOG_INFO,
                       "llama: qwen4exp MTP/nextn block loaded (draft k=%u)",
                       OC_MTP_DEFAULT_DRAFT);
            } else if (M->attn_q.data || m->mtp.eh_proj.data ||
                       m->mtp.enorm != NULL) {
                oc_log(OC_LOG_WARN,
                       "llama: partial qwen4exp MTP block — running without "
                       "speculative decoding");
            }
        }
        /* The final hc head replaces output_norm. */
        if (m->output_hc_norm == NULL || !m->output_hc_down.data ||
            !m->output_hc_up.data ||
            m->output_hc_down.rows != m->cfg.hc_low_rank ||
            m->output_hc_down.cols != hc_dim ||
            m->output_hc_up.rows != hc_dim ||
            m->output_hc_up.cols != m->cfg.hc_low_rank) {
            oc_log(OC_LOG_ERROR, "llama: qwen4exp output_hc_* tensors missing "
                   "or mis-shaped");
            return OC_ERR_TENSOR;
        }
        if (m->cfg.ple_enabled) {
            OcLlamaLayer *P = &m->layers[m->cfg.ple_layer];
            const uint32_t n_recr = state_index;
            if (!m->per_layer_tok_embd.data ||
                m->per_layer_tok_embd.cols != m->cfg.ple_embd_dim ||
                !P->ple_key.data || P->ple_key.rows != hc_dim ||
                P->ple_key.cols != m->cfg.n_embd ||
                !P->ple_value.data || P->ple_value.rows != m->cfg.n_embd ||
                P->ple_value.cols != m->cfg.n_embd ||
                !P->ple_norm_key || !P->ple_norm_query ||
                !P->ple_norm_conv || !P->ple_conv_w ||
                !P->ple_conv1d.data ||
                P->ple_conv1d.cols != m->cfg.ple_conv_kernel ||
                P->ple_conv1d.rows != hc_dim ||
                P->kind != OC_LLAMA_LAYER_QWEN35_RECURRENT) {
                oc_log(OC_LOG_ERROR, "llama: qwen4exp PLE tensors missing or "
                       "mis-shaped (PLE layer must be a linear layer)");
                return OC_ERR_TENSOR;
            }
            (void)n_recr;
        }
    }
    if (m->cfg.is_k2) {
        OcError ke = oc_k2_validate_layers(m);
        if (ke != OC_OK) return ke;
        if (m->cfg.nextn_predict_layers > 0) {
            ke = k2_mtp_bind(m);
            if (ke != OC_OK) return ke;
        }
    }
    if (m->tok_embeddings.rows == 0 || m->tok_embeddings.rows > UINT32_MAX ||
        m->tok_embeddings.cols != m->cfg.n_embd ||
        m->output.rows != m->tok_embeddings.rows ||
        m->output.cols != m->cfg.n_embd)
        return OC_ERR_MODEL;
    m->cfg.vocab_size = (uint32_t)m->tok_embeddings.rows;
    return OC_OK;
}

/* ─── Load ─────────────────────────────────────────────────────────────── */

OcError oc_llama_load(const char *path, OcLlamaModel *out)
{
    return oc_llama_load_flags(path, 0u, out);
}

OcError oc_llama_load_flags(const char *path, unsigned flags, OcLlamaModel *out)
{
    if (path == NULL || out == NULL) return OC_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    out->load_flags = flags;
    struct stat checkpoint_stat;
    if (stat(path, &checkpoint_stat) == 0) {
        size_t len = strlen(path);
        bool directory = S_ISDIR(checkpoint_stat.st_mode);
        bool safetensors = S_ISREG(checkpoint_stat.st_mode) && len >= 12 &&
            strcmp(path + len - 12, ".safetensors") == 0;
        if (directory || safetensors) {
            if (flags & OC_LLAMA_LOAD_STREAM) return OC_ERR_MODEL;
            if (directory) return oc_llama_load_exl3_native(path, out);
            const char *slash = strrchr(path, '/');
            size_t prefix = slash ? (size_t)(slash - path) : 0;
            char *dir = malloc(prefix + 2);
            if (!dir) return OC_ERR_OOM;
            if (prefix) { memcpy(dir, path, prefix); dir[prefix] = 0; }
            else { dir[0] = slash ? '/' : '.'; dir[1] = 0; }
            OcError native_error = oc_llama_load_exl3_native(dir, out);
            free(dir);
            return native_error;
        }
    }

    /* K2-Horizon is a large MoE that is usually close to the RAM limit.
     * WILLNEED faults the whole file in at once, so map it with the kernel's
     * default advice instead. OC_LLAMA_LOAD_STREAM keeps NO_READAHEAD and
     * wins over this. The arch is peeked from the header because the advice
     * is set at open. */
    if (!(flags & OC_LLAMA_LOAD_STREAM) && oc_k2_gguf_path_is_k2(path))
        flags |= OC_LLAMA_LOAD_NORMAL_ADVICE;
    out->load_flags = flags;
    unsigned mmap_flags = (flags & OC_LLAMA_LOAD_STREAM) ? OC_MMAP_F_NO_READAHEAD : 0u;
    if (flags & OC_LLAMA_LOAD_NORMAL_ADVICE) mmap_flags |= OC_MMAP_F_NORMAL_ADVICE;
    OcError e = oc_gguf_map_open_flags(path, mmap_flags, &out->gguf);
    if (e != OC_OK) return e;

    out->arch = oc_gguf_arch_from_file(&out->gguf.unified);
    /* Read the raw `general.architecture` string for the config-key prefix
     * (must match the GGUF on-disk value exactly: "qwen2", not "qwen";
     * "deepseek2", not "deepseek"). Fall back to the enum name only if the
     * metadata key is absent. */
    const char *arch_str = NULL;
    size_t arch_len = 0;
    if (!oc_gguf_metadata_get_str(&out->gguf.unified, "general.architecture",
                                  &arch_str, &arch_len)) {
        arch_str = oc_model_arch_name(out->arch);
    }
    if (arch_str == NULL) arch_str = "llama";
    if (strcmp(arch_str, "llama") != 0 && strcmp(arch_str, "mistral") != 0 &&
        strcmp(arch_str, "qwen2") != 0 && strcmp(arch_str, "qwen3") != 0 &&
        strcmp(arch_str, "gpt2") != 0 &&
        strcmp(arch_str, "gptj") != 0 &&
        strcmp(arch_str, "gptneox") != 0 && strcmp(arch_str, "falcon") != 0 &&
        strcmp(arch_str, "gemma4") != 0 && !is_longcat_arch(arch_str) &&
        strcmp(arch_str, "qwen3moe") != 0 &&
        strcmp(arch_str, "muse-glimmer") != 0 &&
        strcmp(arch_str, "muse_glimmer") != 0 &&
        !oc_k2_arch_match(arch_str) &&
        !is_qwen35_arch(arch_str) && !is_qwen4exp_arch(arch_str)) {
        /* Log before unmapping: arch_str points into the mapped header. */
        oc_log(OC_LOG_ERROR, "llama: unsupported architecture \"%s\"", arch_str);
        oc_gguf_map_free(&out->gguf);
        return OC_ERR_MODEL;
    }

    OcError e2 = parse_config(&out->gguf.unified, arch_str, &out->cfg);
    if (e2 != OC_OK) { oc_gguf_map_free(&out->gguf); return e2; }

    out->layers = xcalloc(out->cfg.n_layer, sizeof(OcLlamaLayer));
    if (out->layers == NULL) {
        oc_gguf_map_free(&out->gguf);
        return OC_ERR_OOM;
    }

    e = resolve_weights(out);
    if (e != OC_OK) {
        oc_llama_free(out);
        return e;
    }
    oc_log(OC_LOG_INFO, "llama: loaded %s n_layer=%u n_embd=%u n_head=%u "
           "n_head_kv=%u head_dim=%u n_ff=%u vocab=%u ctx=%u%s%s",
           arch_str, out->cfg.n_layer, out->cfg.n_embd, out->cfg.n_head,
           out->cfg.n_head_kv, out->cfg.head_dim, out->cfg.n_ff,
           out->cfg.vocab_size, out->cfg.n_ctx,
           out->cfg.tied_embeddings ? " (tied)" : "",
           out->mtp.present ? " (MTP)" : "");
    if (out->cfg.is_longcat && out->cfg.ngram_n_grams > 0)
        oc_log(OC_LOG_WARN,
               "llama: LongCat n-gram tables are bound but not applied in forward");
    if (out->cfg.uses_mla || out->cfg.is_longcat)
        oc_log(OC_LOG_INFO,
               "llama: batched prefill unavailable for this architecture; using per-token prefill");
    if (flags & OC_LLAMA_LOAD_STREAM)
        oc_log(OC_LOG_INFO, "llama: mmap opened without readahead (expert stream)");
    return OC_OK;
}

OcError oc_llama_load_mtp_sidecar(OcLlamaModel *m, const char *path)
{
    if (m == NULL || path == NULL) return OC_ERR_INVALID_ARG;
    if (m->live_sessions > 0 || m->mtp.present || m->mtp_gguf_open)
        return OC_ERR_INVALID_ARG;
    if (!m->cfg.is_k2) {
        oc_log(OC_LOG_ERROR, "mtp sidecar: only K2-Horizon is supported");
        return OC_ERR_MODEL;
    }
    OcError e = oc_gguf_map_open(path, &m->mtp_gguf);
    if (e != OC_OK) return e;
    m->mtp_gguf_open = true;
    const OcGgufFile *f = &m->mtp_gguf.unified;
    const char *arch = NULL;
    size_t arch_len = 0;
    if (!oc_gguf_metadata_get_str(f, "general.architecture", &arch, &arch_len) ||
        !oc_k2_arch_match(arch)) {
        oc_log(OC_LOG_ERROR, "mtp sidecar: architecture is not k2-horizon");
        e = OC_ERR_MODEL;
        goto fail;
    }
    char key[160];
    snprintf(key, sizeof key, "%s.block_count", arch);
    const uint32_t blocks = cfg_u32(f, key, 0);
    snprintf(key, sizeof key, "%s.nextn_predict_layers", arch);
    const uint32_t nextn = cfg_u32(f, key, 0);
    snprintf(key, sizeof key, "%s.nextn.base_block_count", arch);
    const uint32_t base = cfg_u32(f, key, blocks - nextn);
    snprintf(key, sizeof key, "%s.embedding_length", arch);
    const uint32_t embd = cfg_u32(f, key, 0);
    if (nextn != 1 || blocks != m->cfg.n_layer + 1 || base != m->cfg.n_layer ||
        embd != m->cfg.n_embd) {
        oc_log(OC_LOG_ERROR, "mtp sidecar: block_count=%u nextn=%u base=%u "
               "n_embd=%u do not match base model (n_layer=%u n_embd=%u)",
               blocks, nextn, base, embd, m->cfg.n_layer, m->cfg.n_embd);
        e = OC_ERR_MODEL;
        goto fail;
    }

    OcArena *arena = oc_arena_new(1u << 16);
    if (arena == NULL) { e = OC_ERR_OOM; goto fail; }
    OcGgufTensorInfo *infos = NULL;
    size_t n = 0;
    e = oc_gguf_map_mapped_tensor_infos(&m->mtp_gguf, arena, &infos, &n);
    if (e != OC_OK) { oc_arena_free(arena); goto fail; }
    char pfx[32];
    const int pl = snprintf(pfx, sizeof pfx, "blk.%u.", m->cfg.n_layer);
    const uint32_t saved_nextn = m->cfg.nextn_predict_layers;
    m->cfg.nextn_predict_layers = 1;   /* makes assign_tensor route blk.N */
    m->mtp.layer.layer_output_scale = 1.0f;
    size_t bound = 0;
    for (size_t i = 0; i < n; i++) {
        if (strncmp(infos[i].name, pfx, (size_t)pl) != 0) continue;
        if (assign_tensor(m, infos[i].name, &m->mtp_gguf, &infos[i])) bound++;
    }
    oc_arena_free(arena);
    e = bound > 0 ? k2_mtp_bind(m) : OC_ERR_TENSOR;
    if (e != OC_OK || !m->mtp.present) {
        m->cfg.nextn_predict_layers = saved_nextn;
        if (e == OC_OK) e = OC_ERR_TENSOR;
        goto fail_unbind;
    }
    oc_log(OC_LOG_INFO, "mtp sidecar: %zu tensors from %s", bound, path);
    return OC_OK;

fail_unbind:
    free(m->mtp.layer.attn_norm);
    free(m->mtp.layer.ffn_norm);
    free(m->mtp.enorm);
    free(m->mtp.hnorm);
    free(m->mtp.shared_head_norm);
    memset(&m->mtp, 0, sizeof m->mtp);
fail:
    oc_gguf_map_free(&m->mtp_gguf);
    m->mtp_gguf_open = false;
    return e;
}

OcError oc_llama_enable_expert_stream(OcLlamaModel *model,
                                      const OcExpertStreamConfig *cfg)
{
    if (!model) return OC_ERR_INVALID_ARG;
    if (model->live_sessions > 0) return OC_ERR_INVALID_ARG;
    if (model->expert_stream) {
        oc_expert_stream_free(model->expert_stream);
        model->expert_stream = NULL;
    }
    OcError e = oc_expert_stream_new(model, cfg, &model->expert_stream);
    if (e != OC_OK) return e;
    return oc_expert_stream_prepare_mapping(model->expert_stream);
}

OcError oc_llama_session_load_prerouter(OcLlamaSession *sess, const char *path,
                                        bool replace_routing)
{
    if (!sess || !sess->model || !path) return OC_ERR_INVALID_ARG;
    const OcLlamaConfig *c = &sess->model->cfg;
    if (c->num_experts == 0) return OC_ERR_MODEL;
    if (sess->prerouter) {
        oc_prerouter_free(sess->prerouter);
        sess->prerouter = NULL;
    }
    uint32_t k = c->num_experts_per_tok ? c->num_experts_per_tok : 1;
    OcError e = oc_prerouter_new(c->n_layer, c->num_experts, c->n_embd, k,
                                 &sess->prerouter);
    if (e != OC_OK) return e;
    e = oc_prerouter_load_safetensors(sess->prerouter, path);
    if (e != OC_OK) {
        oc_prerouter_free(sess->prerouter);
        sess->prerouter = NULL;
        return e;
    }
    oc_prerouter_set_replace_routing(sess->prerouter, replace_routing);
    oc_prerouter_set_stream(sess->prerouter, sess->expert_stream);
    return OC_OK;
}

OcError oc_llama_session_load_lora(OcLlamaSession *sess, const char *path)
{
    if (!sess || !sess->model || !path) return OC_ERR_INVALID_ARG;
    if (sess->lora) {
        oc_lora_model_free(sess->lora);
        free(sess->lora);
        sess->lora = NULL;
    }
    OcLoraModel *lm = calloc(1, sizeof(*lm));
    if (!lm) return OC_ERR_OOM;
    OcError e = oc_lora_model_init(lm, sess->model->cfg.n_layer);
    if (e != OC_OK) {
        free(lm);
        return e;
    }
    e = oc_lora_load_safetensors(lm, path, 2.0f);
    if (e != OC_OK) {
        oc_lora_model_free(lm);
        free(lm);
        return e;
    }
    sess->lora = lm;
    return OC_OK;
}

/* ─── Session ─────────────────────────────────────────────────────────── */

/* ─── Q8 KV cache helpers ─────────────────────────────────────────────────
 *
 * Symmetric per-group int8, the same scheme as Q8_0 weights: one f32 scale
 * per (layer, position, kv head), codes in [-127, 127]. 127 rather than 128
 * keeps it symmetric so negation is exact and there is no asymmetric overflow.
 */
#define OC_KV_Q8_QMAX 127.0f

static void kv_q8_encode(const float *src, int8_t *codes, float *scale_out,
                         size_t n)
{
    float amax = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        /* All-zero group: any nonzero scale reconstructs zeros exactly. */
        *scale_out = 1.0f;
        memset(codes, 0, n);
        return;
    }
    const float scale = amax / OC_KV_Q8_QMAX;
    const float inv = 1.0f / scale;
    for (size_t i = 0; i < n; i++) {
        float q = roundf(src[i] * inv);
        if (q >  OC_KV_Q8_QMAX) q =  OC_KV_Q8_QMAX;
        if (q < -OC_KV_Q8_QMAX) q = -OC_KV_Q8_QMAX;
        codes[i] = (int8_t)q;
    }
    *scale_out = scale;
}

/* Write one position's K and V rows ([n_head_kv][kv_head_dim] each) into the
 * session cache, whatever its type. `scratch` holds >= 2*kv_head_dim floats
 * (RQ only). The single place that knows the three cache layouts. */
static void kv_store_pos(OcLlamaSession *s, size_t cache_layer, int64_t pos,
                         const float *k, const float *v, float *scratch)
{
    const OcLlamaConfig *c = &s->model->cfg;
    if (s->kv_type == OC_KV_RQ) {
        oc_kvrq_store(s->kv_rq, cache_layer, pos, k, v, scratch);
        return;
    }
    const size_t kv_off = (cache_layer * c->n_ctx + (size_t)pos) *
                          s->kv_row_floats;
    if (s->kv_type == OC_KV_Q8) {
        /* One scale per kv head, so each head's row quantizes against its
         * own magnitude rather than the whole row's. */
        const size_t g = s->kv_group;
        const size_t sc_off = (cache_layer * c->n_ctx + (size_t)pos) *
                              c->n_head_kv;
        for (uint32_t h = 0; h < c->n_head_kv; h++) {
            kv_q8_encode(k + h * g, s->kv_k_q + kv_off + h * g,
                         &s->kv_k_scale[sc_off + h], g);
            kv_q8_encode(v + h * g, s->kv_v_q + kv_off + h * g,
                         &s->kv_v_scale[sc_off + h], g);
        }
    } else {
        memcpy(s->kv_k + kv_off, k, s->kv_row_floats * sizeof(float));
        memcpy(s->kv_v + kv_off, v, s->kv_row_floats * sizeof(float));
    }
}

/* Environment default for the KV type; F32 unless OX_KV_TYPE=q8. */
static OcKvCacheType kv_type_from_env(void)
{
    const char *v = getenv("OX_KV_TYPE");
    if (v == NULL) return OC_KV_F32;
    if (strcmp(v, "q8") == 0 || strcmp(v, "Q8") == 0) return OC_KV_Q8;
    if (strncmp(v, "rq", 2) == 0) return OC_KV_RQ;
    return OC_KV_F32;
}

/* Process-wide RQ defaults set by CLI flags (0 = keep, -1 = disable for
 * sinks/window). Consulted after the environment, before per-session opts. */
static int g_rq_k_bits, g_rq_v_bits, g_rq_sinks, g_rq_window;

void oc_llama_set_rq_defaults(int k_bits, int v_bits, int sinks, int window)
{
    if (k_bits) g_rq_k_bits = k_bits;
    if (v_bits) g_rq_v_bits = v_bits;
    if (sinks) g_rq_sinks = sinks;
    if (window) g_rq_window = window;
}

OcKvCacheType oc_llama_select_kv_type(uint32_t n_ctx, const char *explicit)
{
    if (explicit != NULL) {
        if (strcmp(explicit, "q8") == 0 || strcmp(explicit, "Q8") == 0)
            return OC_KV_Q8;
        if (strcmp(explicit, "f32") == 0 || strcmp(explicit, "F32") == 0 ||
            strcmp(explicit, "f16") == 0)
            return OC_KV_F32;
        OcKvOptions o = {0};
        if (strncmp(explicit, "rq", 2) == 0 &&
            oc_llama_parse_kv_type(explicit, &o)) {
            if (o.rq_k_bits) oc_llama_set_rq_defaults((int)o.rq_k_bits,
                                                      (int)o.rq_v_bits, 0, 0);
            return OC_KV_RQ;
        }
    }
    if (getenv("OX_KV_TYPE") != NULL) return kv_type_from_env();
    /* Past 128K an int8 cache no longer fits next to the weights on the
     * machines this targets (K2: 26.6 GB at 262K); RQ falls back to Q8 by
     * itself where the geometry is unsupported. */
    if (n_ctx >= 131072u) return OC_KV_RQ;
    return n_ctx >= 8192u ? OC_KV_Q8 : OC_KV_F32;
}

/* Floats per cached position per layer.
 *
 * The cache is indexed at a single uniform stride across layers, so on a model
 * whose layers disagree it must be the MAXIMUM, not any one layer's value.
 * Gemma 4 is exactly that case: sliding layers hold 16 KV heads x 256 = 4096
 * floats while global layers hold 4 x 512 = 2048. Sizing from cfg.n_head_kv
 * (the global count) would under-allocate every sliding layer by 2x and
 * corrupt the cache. Global layers leave the upper half of their row unused,
 * which is the price of a uniform stride. */
static size_t kv_row_floats_for(const OcLlamaModel *model)
{
    /* MLA caches the COMPRESSED latent [c_kv | k_pe], not the expanded
     * per-head K/V. Every head's K and V are linear in these same numbers,
     * so forward_mla_attention folds k_b into the query and applies v_b to
     * the attention-weighted latent. On LongCat-2.0 that is 576 floats per
     * row instead of 64*192 = 12288 -- 21x less cache, and less arithmetic
     * per step besides. */
    if (model->cfg.uses_mla)
        return (size_t)model->cfg.mla_kv_lora_dim + model->cfg.mla_q_rope_dim;

    size_t row = (size_t)model->cfg.n_head_kv * model->cfg.kv_head_dim;
    if (model->cfg.uses_gemma4) {
        const size_t swa_row =
            (size_t)model->cfg.n_head_kv_swa * model->cfg.head_dim_swa;
        const size_t glb_row =
            (size_t)model->cfg.n_head_kv * model->cfg.head_dim;
        row = (swa_row > glb_row) ? swa_row : glb_row;
    }
    return row;
}

static size_t kv_cache_layer_count(const OcLlamaModel *model)
{
    size_t cache_layers = (model->cfg.is_qwen35 || model->cfg.is_qwen4exp)
                            ? model->cfg.n_full_attention_layers
                            : model->cfg.n_layer;
    if (model->mtp.present) cache_layers += 1;
    return cache_layers;
}

static void rq_params_resolve(const OcKvOptions *o, OcKvRqParams *p);

/* Bytes an RQ session reserves: the per-layer code map plus the exact-slot
 * ring and (by default) the page-mean tables. Matches oc_kvrq_cache_init
 * for the resolved defaults, so a long context is not priced as f32. */
static size_t rq_reservation_bytes(const OcLlamaModel *model)
{
    OcKvRqParams p;
    rq_params_resolve(NULL, &p);
    const size_t d = model->cfg.kv_head_dim;
    const size_t n_kv = model->cfg.n_head_kv;
    const size_t n_ctx = model->cfg.n_ctx;
    const size_t n_layers = kv_cache_layer_count(model);
    if (p.k_bits < 2 || p.k_bits > 4 || p.v_bits < 2 || p.v_bits > 4)
        return SIZE_MAX;
    if (!(d == 64 || d == 128 || d == 256) || n_kv == 0 || n_ctx == 0 ||
        n_layers == 0)
        return SIZE_MAX;
    const size_t kblk = 2u + d * p.k_bits / 8u;
    const size_t vblk = 2u + d * p.v_bits / 8u;
    size_t blk, layer_bytes, total;
    if (!oc_size_add(kblk, vblk, &blk) || !oc_size_mul(n_ctx, blk, &layer_bytes) ||
        !oc_size_mul(n_kv, layer_bytes, &layer_bytes) ||
        !oc_size_mul(n_layers, layer_bytes, &total))
        return SIZE_MAX;
    size_t ring = 0;
    if (p.window > 0) {
        if (!oc_size_add((size_t)p.window, (size_t)p.ring_extra, &ring))
            return SIZE_MAX;
    }
    if ((size_t)p.n_sink > SIZE_MAX - ring) return SIZE_MAX;
    const size_t n_slots = (size_t)p.n_sink + ring;
    if (n_slots > 0) {
        size_t xq, xs, tags, aux;
        if (!oc_size_mul(n_layers, 2u, &xq) || !oc_size_mul(xq, n_kv, &xq) ||
            !oc_size_mul(xq, n_slots, &xq) || !oc_size_mul(xq, d, &xq))
            return SIZE_MAX;
        if (!oc_size_mul(n_layers, 2u, &xs) || !oc_size_mul(xs, n_kv, &xs) ||
            !oc_size_mul(xs, n_slots, &xs) || !oc_size_mul(xs, sizeof(float), &xs))
            return SIZE_MAX;
        if (!oc_size_mul(n_layers, n_slots, &tags) ||
            !oc_size_mul(tags, sizeof(int64_t), &tags))
            return SIZE_MAX;
        if (!oc_size_add(xq, xs, &aux) || !oc_size_add(aux, tags, &aux) ||
            !oc_size_add(total, aux, &total))
            return SIZE_MAX;
    }
    if (p.window > 0 && getenv("OC_KVRQ_NO_CENTER") == NULL) {
        const size_t page = p.window;
        if (page == 0 || n_ctx > SIZE_MAX - (page - 1)) return SIZE_MAX;
        const size_t n_pages = (n_ctx + page - 1) / page;
        size_t mu, flags;
        if (!oc_size_mul(n_layers, n_pages, &mu) || !oc_size_mul(mu, 2u, &mu) ||
            !oc_size_mul(mu, n_kv, &mu) || !oc_size_mul(mu, d, &mu) ||
            !oc_size_mul(mu, sizeof(float), &mu) || !oc_size_add(total, mu, &total))
            return SIZE_MAX;
        if (!oc_size_mul(n_layers, n_pages, &flags) || !oc_size_add(total, flags, &total))
            return SIZE_MAX;
    }
    return total;
}

size_t oc_llama_kv_cache_bytes(const OcLlamaModel *model, OcKvCacheType kv_type)
{
    if (model == NULL) return 0;
    size_t row = kv_row_floats_for(model);
    size_t cache_layers = kv_cache_layer_count(model);
    size_t elems;
    if (!oc_size_mul(cache_layers, model->cfg.n_ctx, &elems) ||
        !oc_size_mul(elems, row, &elems))
        return SIZE_MAX;
    if (kv_type == OC_KV_Q8) {
        size_t groups, group_bytes, bytes;
        if (!oc_size_mul(cache_layers, model->cfg.n_ctx, &groups) ||
            !oc_size_mul(groups, model->cfg.n_head_kv, &groups) ||
            !oc_size_mul(groups, sizeof(float), &group_bytes) ||
            elems > SIZE_MAX - group_bytes ||
            !oc_size_mul(elems + group_bytes, 2u, &bytes))
            return SIZE_MAX;
        return bytes;
    }
    if (kv_type == OC_KV_RQ) return rq_reservation_bytes(model);
    size_t buffers = model->cfg.uses_mla ? 1u : 2u;
    size_t bytes;
    return oc_size_mul(elems, buffers * sizeof(float), &bytes) ? bytes : SIZE_MAX;
}

OcError oc_llama_session_init(OcLlamaModel *model, OcLlamaSession *out)
{
    return oc_llama_session_init_kv(model, out, kv_type_from_env());
}

/* RQ needs the plain llama attention path (every KV write and read goes
 * through kv_store_pos / the flash kernels) and a codec-friendly head size. */
static bool rq_supported(const OcLlamaModel *m)
{
    const OcLlamaConfig *c = &m->cfg;
    if (c->uses_mla || c->uses_gemma4 || c->is_longcat) return false;
    if (m->arch == OC_ARCH_GPT2 || m->arch == OC_ARCH_GPTJ ||
        m->arch == OC_ARCH_GPTNEOX || m->arch == OC_ARCH_FALCON)
        return false;
    if (c->head_dim != c->kv_head_dim) return false;
    return c->kv_head_dim == 64 || c->kv_head_dim == 128 ||
           c->kv_head_dim == 256;
}

static void rq_params_resolve(const OcKvOptions *o, OcKvRqParams *p)
{
    memset(p, 0, sizeof(*p));
    /* K3/V3 + 1024 exact recent positions (also the centering page): on
     * K2-Horizon wikitext-2 (ctx 4096) K3V3 costs +8% ppl vs f32 at 38 KB
     * per token (10 GB at 262K); K4V4 is within 0.5% at 51 KB; V is the
     * more sensitive half (K4V2 +13%, K2V2 +23%). */
    p->k_bits = 3; p->v_bits = 3;
    p->n_sink = 4; p->window = 1024;
    /* Ring headroom for batched verify rows (see OC_FEW_ROWS_MAX). */
    p->ring_extra = OC_KV_RQ_RING_EXTRA;
    p->rot = OC_KVRQ_ROT_HADAMARD;
    p->seed = 0x4B32u;
    const char *e = getenv("OC_KV_RQ_BITS");
    if (e != NULL) {
        unsigned kb = 0, vb = 0;
        if (sscanf(e, "%u,%u", &kb, &vb) == 2) { p->k_bits = kb; p->v_bits = vb; }
    }
    if ((e = getenv("OC_KV_RQ_ROT")) != NULL)
        p->rot = strcmp(e, "iso") == 0 ? OC_KVRQ_ROT_ISO
               : strcmp(e, "none") == 0 ? OC_KVRQ_ROT_NONE
               : OC_KVRQ_ROT_HADAMARD;
    if ((e = getenv("OC_KV_RQ_WINDOW")) != NULL) p->window = (uint32_t)atoi(e);
    if ((e = getenv("OC_KV_RQ_SINKS")) != NULL) p->n_sink = (uint32_t)atoi(e);
    if (g_rq_k_bits) p->k_bits = (unsigned)g_rq_k_bits;
    if (g_rq_v_bits) p->v_bits = (unsigned)g_rq_v_bits;
    if (g_rq_sinks) p->n_sink = g_rq_sinks < 0 ? 0u : (uint32_t)g_rq_sinks;
    if (g_rq_window) p->window = g_rq_window < 0 ? 0u : (uint32_t)g_rq_window;
    if (o != NULL) {
        if (o->rq_k_bits) p->k_bits = o->rq_k_bits;
        if (o->rq_v_bits) p->v_bits = o->rq_v_bits;
        if (o->rq_sinks < 0) p->n_sink = 0;
        else if (o->rq_sinks > 0) p->n_sink = (uint32_t)o->rq_sinks;
        if (o->rq_window < 0) p->window = 0;
        else if (o->rq_window > 0) p->window = (uint32_t)o->rq_window;
        if (o->rq_rot == 1) p->rot = OC_KVRQ_ROT_ISO;
    }
}

static OcError session_init_kv_impl2(OcLlamaModel *model, OcLlamaSession *out,
                                     OcKvCacheType kv_type, int skip_dense_kv,
                                     const OcKvOptions *opts);

static OcError session_init_kv_impl(OcLlamaModel *model, OcLlamaSession *out,
                                    OcKvCacheType kv_type, int skip_dense_kv)
{
    return session_init_kv_impl2(model, out, kv_type, skip_dense_kv, NULL);
}

static OcError session_init_kv_impl2(OcLlamaModel *model, OcLlamaSession *out,
                                     OcKvCacheType kv_type, int skip_dense_kv,
                                     const OcKvOptions *opts)
{
    if (model == NULL || out == NULL) return OC_ERR_INVALID_ARG;
    /* uses_geglu is fully handled by forward_dense_ffn (GeGLU vs SwiGLU),
     * so it is NOT rejected here. MLA is handled by forward_mla_attention
     * with its compressed [c_kv | k_pe] cache. */
    if (model->cfg.num_experts > 0 && model->cfg.expert_intermediate_size == 0) {
        if (model->cfg.n_ff == 0) return OC_ERR_MODEL;
        model->cfg.expert_intermediate_size = model->cfg.n_ff;
    }
    memset(out, 0, sizeof(*out));
    out->model = model;
    out->expert_stream = model->expert_stream;
    /* For MLA, each head has its own K/V (no GQA sharing); for Gemma 4 this is
     * the max over the two layer geometries. See kv_row_floats_for(). */
    out->kv_row_floats = kv_row_floats_for(model);
    size_t per_layer;
    size_t cache_layers = kv_cache_layer_count(model);
    size_t total;
    if (!oc_size_mul(model->cfg.n_ctx, out->kv_row_floats, &per_layer) ||
        !oc_size_mul(cache_layers, per_layer, &total))
        return OC_ERR_MODEL;

    /* The Q8 quantization group is one kv head's row; the attention read
     * strides by head_dim. If those disagree the offsets would not line up,
     * so fall back to f32 rather than compute the wrong thing. */
    out->kv_group = model->cfg.kv_head_dim;
    /* RQ is rejected before the Q8 checks so the fallback is re-validated.
     * Gemma 4, MLA, and mismatched head dims cannot use Q8 either; leaving
     * them on Q8 (kv_k NULL, or a single scale stride) crashes or corrupts
     * attention. */
    if (kv_type == OC_KV_RQ && (skip_dense_kv || !rq_supported(model))) {
        oc_log(OC_LOG_WARN, "llama: RQ KV is not supported for this model "
               "geometry/arch; falling back");
        kv_type = OC_KV_Q8;
    }
    /* Q8 KV indexes its scale array at a single (n_head_kv, kv_head_dim)
     * stride. Gemma 4's two layer geometries give two different strides, so
     * the scales for sliding and global layers would alias. Rather than carry
     * a per-layer scale layout for a path that is not the bottleneck, use f32
     * KV there. */
    if (kv_type == OC_KV_Q8 && model->cfg.uses_gemma4) {
        oc_log(OC_LOG_WARN, "llama: Q8 KV does not support Gemma 4's "
               "per-layer KV geometry; using f32 KV");
        kv_type = OC_KV_F32;
    }
    /* MLA does not store per-head K/V at all -- it caches the [c_kv | k_pe]
     * latent, which has no kv-head structure for Q8's per-head scales to key
     * off, and forward_mla_attention writes s->kv_k directly rather than
     * going through kv_q8_encode. Q8 here would dereference the NULL kv_k
     * that the Q8 path leaves behind. The latent is already 21x smaller than
     * the expanded cache, so there is little left for Q8 to win. */
    if (kv_type == OC_KV_Q8 && model->cfg.uses_mla) {
        oc_log(OC_LOG_WARN, "llama: Q8 KV does not apply to MLA's compressed "
               "latent cache; using f32 KV");
        kv_type = OC_KV_F32;
    }
    if (kv_type == OC_KV_Q8 && model->cfg.head_dim != model->cfg.kv_head_dim) {
        oc_log(OC_LOG_WARN, "llama: Q8 KV needs head_dim == kv_head_dim "
               "(%u vs %u); using f32 KV",
               model->cfg.head_dim, model->cfg.kv_head_dim);
        kv_type = OC_KV_F32;
    }
    out->kv_type = kv_type;
    if (kv_type == OC_KV_RQ) skip_dense_kv = 1;

    if (!skip_dense_kv && kv_type == OC_KV_Q8) {
        size_t groups;
        if (!oc_size_mul(cache_layers, model->cfg.n_ctx, &groups) ||
            !oc_size_mul(groups, model->cfg.n_head_kv, &groups))
            return OC_ERR_MODEL;
        out->kv_k_q = xcalloc(total, sizeof(int8_t));
        out->kv_v_q = xcalloc(total, sizeof(int8_t));
        out->kv_k_scale = xcalloc(groups, sizeof(float));
        out->kv_v_scale = xcalloc(groups, sizeof(float));
        if (!out->kv_k_q || !out->kv_v_q || !out->kv_k_scale ||
            !out->kv_v_scale) {
            oc_llama_session_free(out);
            return OC_ERR_OOM;
        }
    } else if (!skip_dense_kv) {
        out->kv_k = xcalloc(total, sizeof(float));
        /* MLA has no separate V cache: forward_mla_attention stores the
         * [c_kv | k_pe] latent in kv_k and reconstructs V from it via v_b at
         * the end of each head. Allocating kv_v would silently double the
         * cache for a buffer nothing reads -- 171 KB per token on
         * LongCat-2.0, i.e. 22 GB at a 128k context. */
        if (!model->cfg.uses_mla)
            out->kv_v = xcalloc(total, sizeof(float));
    }
    size_t maxw = model->cfg.n_embd > model->cfg.n_ff ? model->cfg.n_embd
                                                     : model->cfg.n_ff;
    if (model->cfg.expert_intermediate_size > maxw) {
        maxw = model->cfg.expert_intermediate_size;
    }
    if (model->cfg.shared_expert_intermediate_size > maxw)
        maxw = model->cfg.shared_expert_intermediate_size;
    if (model->cfg.n_embd * 2u > maxw)
        maxw = model->cfg.n_embd * 2u;
    /* attn_output's input width (n_head*head_dim) can exceed all of the
     * above on a small-FFN model, and a quantized row dequantizes here. */
    if ((size_t)model->cfg.n_head * model->cfg.head_dim > maxw)
        maxw = (size_t)model->cfg.n_head * model->cfg.head_dim;
    /* qwen4exp: the hc_up/hc_down matvecs span the hc_mult-wide residual. */
    if ((size_t)model->cfg.hc_mult * model->cfg.n_embd > maxw)
        maxw = (size_t)model->cfg.hc_mult * model->cfg.n_embd;
    out->x = xcalloc(model->cfg.n_embd, sizeof(float));
    out->normed = xcalloc(model->cfg.n_embd, sizeof(float));
    out->q = xcalloc((size_t)model->cfg.n_head * model->cfg.head_dim, sizeof(float));
    out->k = xcalloc(out->kv_row_floats, sizeof(float));
    out->v = xcalloc(out->kv_row_floats, sizeof(float));
    /* n_head*head_dim is what attention writes, but the Gemma-style sandwich
     * norms reuse this buffer as an n_embd-wide scratch for the branch
     * output. On a heavily-GQA model (Muse Glimmer: 32*128 = 4096 vs
     * n_embd 6656) that is the larger of the two, so size it for both. */
    out->attn_out = xcalloc(oc_max_sz((size_t)model->cfg.n_head *
                                      model->cfg.head_dim,
                                      (size_t)model->cfg.n_embd),
                            sizeof(float));
    out->ffn_gate = xcalloc(model->cfg.n_ff, sizeof(float));
    out->ffn_up = xcalloc(model->cfg.n_ff, sizeof(float));
    out->dequant_temp = xcalloc(maxw, sizeof(float));
    out->logits = xcalloc((size_t)model->cfg.vocab_size > model->output.rows
        ? model->cfg.vocab_size : (model->output.rows ? model->output.rows : 1u), sizeof(float));
    out->last_hidden = xcalloc(model->cfg.n_embd, sizeof(float));
    /* qwen4exp's MTP head consumes the hc_mult-wide residual. */
    out->mtp_hidden = xcalloc(model->cfg.is_qwen4exp
        ? (size_t)model->cfg.hc_mult * model->cfg.n_embd
        : model->cfg.n_embd, sizeof(float));
    out->mtp_concat = xcalloc((size_t)model->cfg.n_embd * 2u, sizeof(float));
    /* MoE temporaries (only allocated when num_experts > 0). */
    if (model->cfg.num_experts > 0) {
        /* The router spans routed AND zero-expert slots. Sizing this to
         * num_experts alone overruns it by zero_expert_count floats on every
         * MoE layer of every token -- 512 bytes per layer on LongCat-2.0. */
        out->router_logits = xcalloc((size_t)model->cfg.num_experts
                                     + model->cfg.zero_expert_count,
                                     sizeof(float));
        out->expert_gate = xcalloc(model->cfg.expert_intermediate_size, sizeof(float));
        out->expert_up   = xcalloc(model->cfg.expert_intermediate_size, sizeof(float));
        out->expert_out  = xcalloc(model->cfg.n_embd, sizeof(float));
        /* One slot past num_experts_per_tok: forward_moe_ffn runs a
         * same-shaped shared expert through the routed experts' fused calls
         * and needs somewhere to put it. */
        out->expert_gate_all = xcalloc(
            ((size_t)model->cfg.num_experts_per_tok + 1u) *
            model->cfg.expert_intermediate_size, sizeof(float));
        out->expert_up_all = xcalloc(
            ((size_t)model->cfg.num_experts_per_tok + 1u) *
            model->cfg.expert_intermediate_size, sizeof(float));
        out->expert_down_all = xcalloc(
            ((size_t)model->cfg.num_experts_per_tok + 1u) * model->cfg.n_embd,
            sizeof(float));
        if (model->cfg.expert_latent_dim > 0) {
            out->expert_latent_input = xcalloc(model->cfg.expert_latent_dim,
                                                sizeof(float));
            out->expert_latent_sum = xcalloc(model->cfg.expert_latent_dim,
                                              sizeof(float));
            out->expert_latent_output = xcalloc(model->cfg.n_embd,
                                                 sizeof(float));
        }
        out->selected_experts = xcalloc(
            (size_t)model->cfg.num_experts + model->cfg.zero_expert_count,
            sizeof(uint32_t));
        const size_t shexp_size = model->cfg.shared_expert_intermediate_size
                                    ? model->cfg.shared_expert_intermediate_size
                                    : model->cfg.expert_intermediate_size;
        out->shexp_gate  = xcalloc(shexp_size, sizeof(float));
        out->shexp_up    = xcalloc(shexp_size, sizeof(float));
        out->shexp_out   = xcalloc(model->cfg.n_embd, sizeof(float));
    }
    if (kv_type == OC_KV_RQ) {
        OcKvRqParams rp;
        rq_params_resolve(opts, &rp);
        out->kv_rq = calloc(1, sizeof(*out->kv_rq));
        OcError re = out->kv_rq == NULL ? OC_ERR_OOM
            : oc_kvrq_cache_init(out->kv_rq, cache_layers, model->cfg.n_head_kv,
                                 model->cfg.kv_head_dim, model->cfg.n_ctx, &rp);
        if (re != OC_OK) {
            free(out->kv_rq);
            out->kv_rq = NULL;
            oc_llama_session_free(out);
            return re;
        }
        const double per_tok = (double)oc_kvrq_bytes_per_token(out->kv_rq);
        oc_log(OC_LOG_INFO, "llama: KV cache RQ K%u/V%u (%s rotation), sinks %u, "
               "exact window %u; %.1f KB/token, %.1f MB at n_ctx %u "
               "(committed lazily)",
               rp.k_bits, rp.v_bits,
               rp.rot == OC_KVRQ_ROT_ISO ? "iso" :
               rp.rot == OC_KVRQ_ROT_NONE ? "no" : "hadamard",
               rp.n_sink, rp.window, per_tok / 1024.0,
               per_tok * model->cfg.n_ctx / 1e6, model->cfg.n_ctx);
    } else if (skip_dense_kv) {
        oc_log(OC_LOG_INFO, "llama: dense KV skipped (compressed cache)");
    } else {
        oc_log(OC_LOG_INFO, "llama: KV cache %s, %.1f MB (%.1f MB as f32)",
               out->kv_type == OC_KV_Q8 ? "int8" : "f32",
               (double)oc_llama_kv_cache_bytes(model, out->kv_type) / 1e6,
               (double)oc_llama_kv_cache_bytes(model, OC_KV_F32) / 1e6);
    }

    /* Q8 leaves kv_k/kv_v NULL; its buffers were checked at allocation. */
    if ((!skip_dense_kv && out->kv_type == OC_KV_F32 &&
         (!out->kv_k || (!out->kv_v && !model->cfg.uses_mla))) ||
        !out->x || !out->normed || !out->q ||
        !out->k || !out->v || !out->attn_out || !out->ffn_gate ||
        !out->ffn_up || !out->dequant_temp || !out->logits ||
        !out->last_hidden || !out->mtp_hidden || !out->mtp_concat) {
        oc_llama_session_free(out);
        return OC_ERR_OOM;
    }
    if (model->cfg.num_experts > 0 &&
        (!out->router_logits || !out->expert_gate || !out->expert_up ||
         !out->expert_out || !out->expert_gate_all || !out->expert_up_all ||
         !out->expert_down_all || !out->selected_experts ||
         (model->cfg.expert_latent_dim > 0 &&
          (!out->expert_latent_input || !out->expert_latent_sum ||
           !out->expert_latent_output)) ||
         !out->shexp_gate || !out->shexp_up || !out->shexp_out)) {
        oc_llama_session_free(out);
        return OC_ERR_OOM;
    }
    if (model->cfg.attn_out_gate) {
        out->muse_gate = xcalloc((size_t)model->cfg.n_head *
                                 model->cfg.head_dim, sizeof(float));
        if (out->muse_gate == NULL) {
            oc_llama_session_free(out);
            return OC_ERR_OOM;
        }
    }
    if (model->cfg.value_expert_count > 0) {
        const size_t ne = model->cfg.value_expert_count;
        const size_t nk = model->cfg.value_expert_used ?
                          model->cfg.value_expert_used : 1u;
        out->mova_probs = xcalloc(ne, sizeof(float));
        out->mova_sel = xcalloc(ne, sizeof(uint32_t));
        out->mova_w = xcalloc(nk, sizeof(float));
        out->mova_out_all = xcalloc(nk * out->kv_row_floats, sizeof(float));
        if (!out->mova_probs || !out->mova_sel || !out->mova_w ||
            !out->mova_out_all) {
            oc_llama_session_free(out);
            return OC_ERR_OOM;
        }
    }
    if (model->cfg.is_k2) {
        const size_t half = model->cfg.rope_dim / 2u + 1u;
        out->rope_cos = xcalloc(half, sizeof(float));
        out->rope_sin = xcalloc(half, sizeof(float));
        if (!out->rope_cos || !out->rope_sin) {
            oc_llama_session_free(out);
            return OC_ERR_OOM;
        }
    }

    /* MLA temporaries. */
    if (model->cfg.uses_mla) {
        out->mla_c_q = xcalloc(model->cfg.mla_q_lora_dim, sizeof(float));
        out->mla_c_kv = xcalloc(model->cfg.mla_kv_lora_dim, sizeof(float));
        out->mla_q_full = xcalloc((size_t)model->cfg.n_head * model->cfg.head_dim, sizeof(float));
        out->mla_kv_compressed = xcalloc(model->cfg.mla_kv_lora_dim + model->cfg.mla_q_rope_dim, sizeof(float));
        size_t mla_per_head = (size_t)model->cfg.n_head * model->cfg.mla_kv_lora_dim;
        out->mla_q_absorbed = xcalloc(mla_per_head, sizeof(float));
        out->mla_ctx_latent = xcalloc(mla_per_head, sizeof(float));
        out->mla_run_max = xcalloc(model->cfg.n_head, sizeof(float));
        out->mla_run_sum = xcalloc(model->cfg.n_head, sizeof(float));
        if (!out->mla_c_q || !out->mla_c_kv || !out->mla_q_full ||
            !out->mla_kv_compressed || !out->mla_q_absorbed ||
            !out->mla_ctx_latent || !out->mla_run_max || !out->mla_run_sum) {
            oc_llama_session_free(out);
            return OC_ERR_OOM;
        }
    }
    if (model->cfg.is_qwen35 || model->cfg.is_qwen4exp) {
        OcQwen35DeltaGeometry geometry = {
            .n_key_heads = model->cfg.ssm_group_count,
            .n_value_heads = model->cfg.ssm_value_heads,
            .key_head_dim = model->cfg.ssm_state_size,
            .value_head_dim = model->cfg.ssm_inner_size /
                              model->cfg.ssm_value_heads,
            .conv_kernel = model->cfg.ssm_conv_kernel,
        };
        const size_t conv_dim = 2 * geometry.n_key_heads *
                                geometry.key_head_dim + model->cfg.ssm_inner_size;
        size_t conv_per_layer, recurrent_per_layer, conv_total, recurrent_total;
        size_t full_qgate;
        if (!oc_size_mul(conv_dim, geometry.conv_kernel - 1u, &conv_per_layer) ||
            !oc_size_mul(model->cfg.ssm_inner_size, model->cfg.ssm_state_size, &recurrent_per_layer) ||
            !oc_size_mul(model->cfg.n_recurrent_layers, conv_per_layer, &conv_total) ||
            !oc_size_mul(model->cfg.n_recurrent_layers, recurrent_per_layer, &recurrent_total) ||
            !oc_size_mul(model->cfg.n_head, model->cfg.head_dim, &full_qgate) ||
            !oc_size_mul(full_qgate, 2u, &full_qgate)) {
            oc_llama_session_free(out);
            return OC_ERR_MODEL;
        }
        const size_t qkv_scratch = conv_dim > full_qgate
                                     ? conv_dim : full_qgate;
        const size_t full_gate = (size_t)model->cfg.n_head *
                                 model->cfg.head_dim;
        const size_t gate_scratch = model->cfg.ssm_inner_size > full_gate
                                      ? model->cfg.ssm_inner_size : full_gate;
        out->qwen35_delta = xcalloc(model->cfg.n_layer,
                                    sizeof(*out->qwen35_delta));
        out->qwen35_conv_state = xcalloc(
            conv_total,
            sizeof(*out->qwen35_conv_state));
        out->qwen35_recurrent_state = xcalloc(
            recurrent_total,
            sizeof(*out->qwen35_recurrent_state));
        out->qwen35_qkv = xcalloc(qkv_scratch, sizeof(*out->qwen35_qkv));
        out->qwen35_gate = xcalloc(gate_scratch, sizeof(*out->qwen35_gate));
        out->qwen35_beta = xcalloc(geometry.n_value_heads,
                                   sizeof(*out->qwen35_beta));
        out->qwen35_alpha = xcalloc(geometry.n_value_heads,
                                    sizeof(*out->qwen35_alpha));
        out->qwen35_conv_output = xcalloc(conv_dim,
                                          sizeof(*out->qwen35_conv_output));
        out->qwen35_delta_output = xcalloc(model->cfg.ssm_inner_size,
                                           sizeof(*out->qwen35_delta_output));
        if (!out->qwen35_delta || !out->qwen35_conv_state ||
            !out->qwen35_recurrent_state || !out->qwen35_qkv ||
            !out->qwen35_gate || !out->qwen35_beta || !out->qwen35_alpha ||
            !out->qwen35_conv_output || !out->qwen35_delta_output) {
            oc_llama_session_free(out);
            return OC_ERR_OOM;
        }
        for (uint32_t l = 0; l < model->cfg.n_layer; l++) {
            if (model->layers[l].kind != OC_LLAMA_LAYER_QWEN35_RECURRENT)
                continue;
            const size_t slot = model->layers[l].state_index;
            OcError state_error = oc_qwen35_delta_state_init(
                &out->qwen35_delta[l], &geometry,
                out->qwen35_conv_state + slot * conv_per_layer,
                conv_per_layer,
                out->qwen35_recurrent_state + slot * recurrent_per_layer,
                recurrent_per_layer);
            if (state_error != OC_OK) {
                oc_llama_session_free(out);
                return state_error;
            }
        }
    }
    if (model->cfg.is_qwen4exp) {
        const size_t hc_dim = (size_t)model->cfg.hc_mult * model->cfg.n_embd;
        const size_t ple_hist = model->cfg.ple_enabled
            ? (size_t)(model->cfg.ple_conv_kernel - 1u) * model->cfg.ple_ngram
            : 0;
        out->hc_resid  = xcalloc(hc_dim, sizeof(float));
        out->hc_xn     = xcalloc(hc_dim, sizeof(float));
        out->hc_gate   = xcalloc(hc_dim, sizeof(float));
        out->hc_lo     = xcalloc(model->cfg.hc_low_rank, sizeof(float));
        out->hc_inject = xcalloc(model->cfg.hc_mult, sizeof(float));
        out->hc_block  = xcalloc(model->cfg.n_embd, sizeof(float));
        if (model->cfg.ple_enabled) {
            out->ple_emb = xcalloc((size_t)model->cfg.ple_n_heads *
                                   model->cfg.ple_embd_dim, sizeof(float));
            out->ple_key_buf = xcalloc(hc_dim, sizeof(float));
            out->ple_val_buf = xcalloc(model->cfg.n_embd, sizeof(float));
            out->ple_gated   = xcalloc(hc_dim, sizeof(float));
            out->ple_conv_state = xcalloc(ple_hist * hc_dim, sizeof(float));
            out->ple_conv_out   = xcalloc(hc_dim, sizeof(float));
        }
        if (!out->hc_resid || !out->hc_xn || !out->hc_gate || !out->hc_lo ||
            !out->hc_inject || !out->hc_block ||
            (model->cfg.ple_enabled &&
             (!out->ple_emb || !out->ple_key_buf || !out->ple_val_buf ||
              !out->ple_gated || !out->ple_conv_state || !out->ple_conv_out))) {
            oc_llama_session_free(out);
            return OC_ERR_OOM;
        }
    }
    /* KV cache quantization (Q8_0-style: 32-element blocks with f16 scale). */
    out->pos = 0;
    out->kv_compress = NULL;
    if (model->live_sessions < UINT32_MAX) model->live_sessions++;
    return OC_OK;
}

OcError oc_llama_session_init_kv(OcLlamaModel *model, OcLlamaSession *out,
                                 OcKvCacheType kv_type)
{
    return session_init_kv_impl(model, out, kv_type, 0);
}

OcError oc_llama_session_init_kv_opts(OcLlamaModel *model, OcLlamaSession *out,
                                      const OcKvOptions *opts)
{
    return session_init_kv_impl2(model, out, opts ? opts->type : OC_KV_F32, 0,
                                 opts);
}

bool oc_llama_parse_kv_type(const char *name, OcKvOptions *opts)
{
    if (name == NULL || opts == NULL) return false;
    if (strcmp(name, "f32") == 0 || strcmp(name, "F32") == 0 ||
        strcmp(name, "f16") == 0) {
        opts->type = OC_KV_F32;
        return true;
    }
    if (strcmp(name, "q8") == 0 || strcmp(name, "Q8") == 0) {
        opts->type = OC_KV_Q8;
        return true;
    }
    if (strncmp(name, "rq", 2) == 0) {
        opts->type = OC_KV_RQ;
        unsigned kb = 0, vb = 0;
        if (name[2] == ':' && sscanf(name + 3, "%u,%u", &kb, &vb) == 2) {
            if (kb < 2 || kb > 4 || vb < 2 || vb > 4) return false;
            opts->rq_k_bits = kb;
            opts->rq_v_bits = vb;
        } else if (name[2] != '\0') {
            return false;
        }
        return true;
    }
    return false;
}

OcError oc_llama_session_fake_fill(OcLlamaSession *sess, int64_t depth)
{
    if (sess == NULL || sess->model == NULL || sess->pos < 1 ||
        depth > (int64_t)sess->model->cfg.n_ctx)
        return OC_ERR_INVALID_ARG;
    const OcLlamaConfig *c = &sess->model->cfg;
    const int64_t p0 = sess->pos;
    if (depth <= p0) return OC_OK;
    const size_t layers = kv_cache_layer_count(sess->model);
    const size_t row = sess->kv_row_floats;
    for (size_t l = 0; l < layers; l++) {
        if (sess->kv_type == OC_KV_RQ) {
            OcKvRqCache *q = sess->kv_rq;
            oc_kvrq_flush(q, l);
            for (size_t h = 0; h < q->n_kv; h++) {
                uint8_t *kb = (uint8_t *)oc_kvrq_kblocks(q, l, h);
                uint8_t *vb = (uint8_t *)oc_kvrq_vblocks(q, l, h);
                for (int64_t t = p0; t < depth; t++) {
                    memcpy(kb + (size_t)t * q->kc.block_bytes,
                           kb + (size_t)(t % p0) * q->kc.block_bytes,
                           q->kc.block_bytes);
                    memcpy(vb + (size_t)t * q->vc.block_bytes,
                           vb + (size_t)(t % p0) * q->vc.block_bytes,
                           q->vc.block_bytes);
                }
            }
            /* A real run has fixed the mean of every complete page, and
             * decode then pays the centered q.mu / V-mean terms on each of
             * them; leaving the tiled pages unfixed made --depth benches
             * skip that work. Tiled blocks were encoded against their
             * source page's mean, so that is the mean to give them. */
            if (oc_kvrq_centered(q)) {
                for (size_t pg = oc_kvrq_page_of(q, p0 - 1) + 1;
                     (int64_t)((pg + 1) * q->page) <= depth; pg++) {
                    const size_t src = oc_kvrq_page_of(
                        q, (int64_t)(pg * q->page) % p0);
                    if (!q->mu_fixed[l * q->n_pages + src]) continue;
                    for (size_t kind = 0; kind < 2; kind++)
                        for (size_t h = 0; h < q->n_kv; h++)
                            memcpy((float *)oc_kvrq_mu(q, l, pg, kind, h),
                                   oc_kvrq_mu(q, l, src, kind, h),
                                   q->d * sizeof(float));
                    q->mu_fixed[l * q->n_pages + pg] = 1;
                }
            }
            /* The exact ring must describe the newest positions. */
            if (q->p.window > 0) {
                float tmp[OC_KVRQ_DIM_MAX];
                int64_t lo = depth - (int64_t)q->p.window;
                if (lo < p0) lo = p0;
                if (lo < (int64_t)q->p.n_sink) lo = q->p.n_sink;
                for (int64_t t = lo; t < depth; t++) {
                    const size_t slot = q->p.n_sink + (size_t)(t % q->ring);
                    for (size_t h = 0; h < q->n_kv; h++) {
                        for (size_t kind = 0; kind < 2; kind++) {
                            oc_kvrq_decode_pos(q, l, kind, h, t, tmp);
                            oc_kvq8_encode_row(tmp, q->d,
                                (int8_t *)oc_kvrq_xq(q, l, kind, h) + slot * q->d,
                                (float *)oc_kvrq_xs(q, l, kind, h) + slot);
                        }
                    }
                    q->tag[l * q->n_slots + slot] = t;
                }
            }
            continue;
        }
        for (int64_t t = p0; t < depth; t++) {
            const size_t dst = (l * c->n_ctx + (size_t)t) * row;
            const size_t src = (l * c->n_ctx + (size_t)(t % p0)) * row;
            if (sess->kv_type == OC_KV_Q8) {
                memcpy(sess->kv_k_q + dst, sess->kv_k_q + src, row);
                memcpy(sess->kv_v_q + dst, sess->kv_v_q + src, row);
                const size_t sd = (l * c->n_ctx + (size_t)t) * c->n_head_kv;
                const size_t ssrc = (l * c->n_ctx + (size_t)(t % p0)) *
                                    c->n_head_kv;
                memcpy(sess->kv_k_scale + sd, sess->kv_k_scale + ssrc,
                       c->n_head_kv * sizeof(float));
                memcpy(sess->kv_v_scale + sd, sess->kv_v_scale + ssrc,
                       c->n_head_kv * sizeof(float));
            } else {
                memcpy(sess->kv_k + dst, sess->kv_k + src, row * sizeof(float));
                memcpy(sess->kv_v + dst, sess->kv_v + src, row * sizeof(float));
            }
        }
    }
    sess->pos = depth;
    return OC_OK;
}

size_t oc_llama_kv_bytes_per_token(const OcLlamaSession *sess)
{
    if (sess == NULL || sess->model == NULL) return 0;
    if (sess->kv_type == OC_KV_RQ && sess->kv_rq != NULL)
        return oc_kvrq_bytes_per_token(sess->kv_rq);
    const OcLlamaConfig *c = &sess->model->cfg;
    const size_t layers = kv_cache_layer_count(sess->model);
    if (sess->kv_type == OC_KV_Q8)
        return layers * 2u * (sess->kv_row_floats + c->n_head_kv * sizeof(float));
    return layers * 2u * sess->kv_row_floats * sizeof(float);
}

static int layer_uses_legacy_sliding_window(const OcLlamaModel *m, uint32_t layer)
{
    const OcLlamaConfig *c;
    if (!m) return 0;
    c = &m->cfg;
    if (c->uses_gemma4 || c->layer_is_swa != NULL) return 0;
    if (c->sliding_window == 0 || c->sliding_window_pattern <= 1) return 0;
    return (layer % c->sliding_window_pattern) == 1;
}

static int arch_refuses_compressed_kv(const OcLlamaModel *m)
{
    if (!m) return 1;
    if (m->cfg.uses_mla || m->cfg.is_qwen35 || m->cfg.uses_gemma4) return 1;
    if (m->arch == OC_ARCH_GPT2 || m->arch == OC_ARCH_GPTJ ||
        m->arch == OC_ARCH_GPTNEOX || m->arch == OC_ARCH_FALCON)
        return 1;
    return 0;
}

static int layer_qualifies_compressed(const OcLlamaModel *m, uint32_t layer)
{
    const OcLlamaLayer *L;
    if (!m || !m->layers || layer >= m->cfg.n_layer) return 0;
    if (arch_refuses_compressed_kv(m)) return 0;
    L = &m->layers[layer];
    if (!L->use_rope || m->cfg.yarn_factor > 0.0f)
        return 0;
    if (L->sliding_window > 0) return 0;
    if (layer_uses_legacy_sliding_window(m, layer)) return 0;
    return 1;
}

static int model_all_layers_compressed(const OcLlamaModel *m)
{
    uint32_t l;
    if (!m || !m->layers || m->cfg.n_layer == 0) return 0;
    if (arch_refuses_compressed_kv(m)) return 0;
    if (m->cfg.yarn_factor > 0.0f) return 0;
    for (l = 0; l < m->cfg.n_layer; l++) {
        if (!layer_qualifies_compressed(m, l)) return 0;
    }
    return 1;
}

static void release_dense_kv(OcLlamaSession *sess)
{
    if (!sess) return;
    free(sess->kv_k); sess->kv_k = NULL;
    free(sess->kv_v); sess->kv_v = NULL;
    free(sess->kv_k_q); sess->kv_k_q = NULL;
    free(sess->kv_v_q); sess->kv_v_q = NULL;
    free(sess->kv_k_scale); sess->kv_k_scale = NULL;
    free(sess->kv_v_scale); sess->kv_v_scale = NULL;
}

OcError oc_llama_session_enable_kv_compress(OcLlamaSession *sess,
                                            OcKvScheme scheme)
{
    OcCompressedKvCache *cache;
    OcError e;
    size_t page_size, head_dim, rope_dim;
    float theta;
    if (!sess || !sess->model) return OC_ERR_INVALID_ARG;
    if (sess->pos > 0) return OC_ERR_INVALID_ARG;
    if (scheme != OC_KV_SCHEME_ROTOR && scheme != OC_KV_SCHEME_HELIX)
        return OC_ERR_INVALID_ARG;
    head_dim = sess->model->cfg.head_dim;
    if (head_dim == 0) return OC_ERR_INVALID_ARG;
    if (scheme == OC_KV_SCHEME_HELIX && (head_dim % 8) != 0)
        return OC_ERR_INVALID_ARG;
    if (arch_refuses_compressed_kv(sess->model))
        return OC_ERR_INVALID_ARG;
    page_size = OC_COMPRESSED_KV_PAGE_SIZE;
    theta = sess->model->cfg.rope_theta > 0.0f ? sess->model->cfg.rope_theta
                                               : 10000.0f;
    cache = (OcCompressedKvCache *)calloc(1, sizeof(*cache));
    if (!cache) return OC_ERR_OOM;
    e = oc_compressed_kv_init(cache, head_dim, scheme, page_size, theta);
    if (e != OC_OK) {
        free(cache);
        return e;
    }
    oc_compressed_kv_set_rope_layout(
        cache, sess->model->cfg.rope_norm_pairs ? OC_KV_ROPE_INTERLEAVED
                                                : OC_KV_ROPE_SPLIT_HALVES);
    rope_dim = sess->model->cfg.rope_dim;
    if (rope_dim == 0) rope_dim = head_dim;
    e = oc_compressed_kv_set_rope_dim(cache, rope_dim);
    if (e != OC_OK) {
        oc_compressed_kv_free(cache);
        free(cache);
        return e;
    }
    if (sess->kv_compress) {
        oc_compressed_kv_free(sess->kv_compress);
        free(sess->kv_compress);
        sess->kv_compress = NULL;
    }
    sess->kv_compress = cache;
    if (model_all_layers_compressed(sess->model))
        release_dense_kv(sess);
    oc_log(OC_LOG_INFO, "llama: compressed KV %s (head_dim=%zu)",
           scheme == OC_KV_SCHEME_HELIX ? "helix" : "rotor", head_dim);
    return OC_OK;
}

OcError oc_llama_session_enable_kv_compress_name(OcLlamaSession *sess,
                                                 const char *name)
{
    if (!name || name[0] == '\0' || strcmp(name, "none") == 0) return OC_OK;
    if (strcmp(name, "rotor") == 0)
        return oc_llama_session_enable_kv_compress(sess, OC_KV_SCHEME_ROTOR);
    if (strcmp(name, "helix") == 0)
        return oc_llama_session_enable_kv_compress(sess, OC_KV_SCHEME_HELIX);
    return OC_ERR_INVALID_ARG;
}

OcError oc_llama_session_init_compressed(OcLlamaModel *model,
                                         OcLlamaSession *out,
                                         OcKvScheme scheme)
{
    OcError e;
    int skip = model && model_all_layers_compressed(model);
    e = session_init_kv_impl(model, out, OC_KV_F32, skip);
    if (e != OC_OK) return e;
    e = oc_llama_session_enable_kv_compress(out, scheme);
    if (e != OC_OK) {
        oc_llama_session_free(out);
        return e;
    }
    return OC_OK;
}

OcError oc_llama_session_init_with_compress(OcLlamaModel *model,
                                            OcLlamaSession *out,
                                            OcKvCacheType kv_type,
                                            const char *name)
{
    if (!name || name[0] == '\0' || strcmp(name, "none") == 0)
        return oc_llama_session_init_kv(model, out, kv_type);
    if (strcmp(name, "rotor") == 0)
        return oc_llama_session_init_compressed(model, out, OC_KV_SCHEME_ROTOR);
    if (strcmp(name, "helix") == 0)
        return oc_llama_session_init_compressed(model, out, OC_KV_SCHEME_HELIX);
    return OC_ERR_INVALID_ARG;
}

void oc_llama_session_reset(OcLlamaSession *sess)
{
    if (sess == NULL) return;
    sess->pos = 0;
    sess->mtp_pos = 0;
    k2_mtp_resync(sess->k2mtp, 0);
    q4e_mtp_resync(sess->q4emtp, 0);
    if (sess->kv_compress) oc_compressed_kv_clear(sess->kv_compress);
    if (sess->kv_rq) oc_kvrq_cache_clear(sess->kv_rq);
    if (sess->qwen35_delta && sess->model) {
        for (uint32_t l = 0; l < sess->model->cfg.n_layer; l++)
            oc_qwen35_delta_state_reset(&sess->qwen35_delta[l]);
    }
    if (sess->ple_conv_state && sess->model) {
        const OcLlamaConfig *c = &sess->model->cfg;
        const size_t hist = (size_t)(c->ple_conv_kernel - 1u) * c->ple_ngram;
        memset(sess->ple_conv_state, 0,
               hist * c->hc_mult * c->n_embd * sizeof(float));
        memset(sess->ple_hist, 0, sizeof(sess->ple_hist));
    }
    if (sess->prerouter) oc_prerouter_reset(sess->prerouter);
}

void oc_llama_session_rewind(OcLlamaSession *sess, uint32_t pos)
{
    if (!sess) return;
    sess->pos = pos;
    /* The MTP heads need h_{pos-1}, which a rewind does not restore; the
     * steps refuse until the next prefill from position 0. */
    k2_mtp_resync(sess->k2mtp, -1);
    q4e_mtp_resync(sess->q4emtp, -1);
    if (sess->kv_compress)
        oc_compressed_kv_rewind(sess->kv_compress, (size_t)pos);
    if (sess->kv_rq) oc_kvrq_cache_rewind(sess->kv_rq, (int64_t)pos);
    if (sess->prerouter) oc_prerouter_reset(sess->prerouter);
}

static void rope_table_free(OcLlamaSession *s);

void oc_llama_session_free(OcLlamaSession *sess)
{
    if (sess == NULL) return;
    oc_q4_vk_free((OcQ4Gpu *)sess->q4gpu);
    sess->q4gpu = NULL;
    free(sess->kv_k); free(sess->kv_v);
    free(sess->kv_k_q); free(sess->kv_v_q);
    free(sess->kv_k_scale); free(sess->kv_v_scale);
    free(sess->x); free(sess->normed);
    free(sess->q); free(sess->k); free(sess->v);
    free(sess->attn_out);
    free(sess->ffn_gate); free(sess->ffn_up);
    free(sess->dequant_temp);
    free(sess->logits);
    free(sess->last_hidden);
    free(sess->mtp_hidden);
    free(sess->mtp_concat);
    free(sess->router_logits);
    free(sess->expert_gate); free(sess->expert_up); free(sess->expert_out);
    free(sess->expert_gate_all); free(sess->expert_up_all);
    free(sess->expert_down_all); free(sess->selected_experts);
    free(sess->expert_latent_input); free(sess->expert_latent_sum);
    free(sess->expert_latent_output);
    free(sess->shexp_gate); free(sess->shexp_up); free(sess->shexp_out);
    free(sess->mla_c_q); free(sess->mla_c_kv);
    free(sess->mla_q_full); free(sess->mla_kv_compressed);
    free(sess->mla_q_absorbed); free(sess->mla_ctx_latent);
    free(sess->mla_run_max); free(sess->mla_run_sum);
    if (sess->qwen35_delta && sess->model) {
        for (uint32_t l = 0; l < sess->model->cfg.n_layer; l++)
            oc_qwen35_delta_state_free(&sess->qwen35_delta[l]);
    }
    free(sess->qwen35_delta);
    free(sess->qwen35_conv_state);
    free(sess->qwen35_recurrent_state);
    free(sess->qwen35_qkv);
    free(sess->qwen35_gate);
    free(sess->qwen35_beta);
    free(sess->qwen35_alpha);
    free(sess->qwen35_conv_output);
    free(sess->qwen35_delta_output);
    free(sess->hc_resid); free(sess->hc_xn); free(sess->hc_gate);
    free(sess->hc_lo); free(sess->hc_inject); free(sess->hc_block);
    free(sess->ple_emb); free(sess->ple_key_buf); free(sess->ple_val_buf);
    free(sess->ple_gated); free(sess->ple_conv_state);
    free(sess->ple_conv_out);
    free(sess->muse_gate);
    free(sess->mova_probs);
    free(sess->mova_sel);
    free(sess->mova_w);
    free(sess->mova_out_all);
    free(sess->rope_cos);
    free(sess->rope_sin);
    k2_mtp_free(sess->k2mtp);
    sess->k2mtp = NULL;
    q4e_mtp_free(sess->q4emtp);
    sess->q4emtp = NULL;
    rope_table_free(sess);
    if (sess->kv_compress) {
        oc_compressed_kv_free(sess->kv_compress);
        free(sess->kv_compress);
    }
    if (sess->kv_rq) {
        oc_kvrq_cache_free(sess->kv_rq);
        free(sess->kv_rq);
    }
    free(sess->flash_part);
    if (sess->prerouter) oc_prerouter_free(sess->prerouter);
    if (sess->lora) {
        oc_lora_model_free(sess->lora);
        free(sess->lora);
    }
    if (sess->model && sess->model->live_sessions > 0)
        sess->model->live_sessions--;
    memset(sess, 0, sizeof(*sess));
}

void oc_llama_free(OcLlamaModel *model)
{
    if (model == NULL) return;
    oc_exl3_overlay_free(model->exl3_overlay);
    if (model->layers) {
        for (uint32_t i = 0; i < model->cfg.n_layer; i++) {
            free(model->layers[i].attn_norm);
            free(model->layers[i].ffn_norm);
            free(model->layers[i].attn_norm_bias);
            free(model->layers[i].ffn_norm_bias);
            free(model->layers[i].attn_q_bias);
            free(model->layers[i].attn_k_bias);
            free(model->layers[i].attn_v_bias);
            free(model->layers[i].mla_q_a_norm);
            free(model->layers[i].mla_kv_a_norm);
            free(model->layers[i].exp_probs_b);
            free(model->layers[i].attn_v_gate_b);
            free(model->layers[i].attn_q_norm);
            free(model->layers[i].attn_k_norm);
            free(model->layers[i].post_attention_norm);
            free(model->layers[i].post_ffw_norm);
            free(model->layers[i].hc_attn_norm);
            free(model->layers[i].hc_ffn_norm);
            free(model->layers[i].indexer_q_norm);
            free(model->layers[i].indexer_k_norm);
            free(model->layers[i].ple_norm_key);
            free(model->layers[i].ple_norm_query);
            free(model->layers[i].ple_norm_conv);
            free(model->layers[i].ple_conv_w);
            free(model->layers[i].ssm_conv_f32);
            free(model->layers[i].ssm_a_f32);
            free(model->layers[i].ssm_dt_f32);
            free(model->layers[i].ssm_norm_f32);
            /* The exl3_* struct arrays are layer-owned; the matrices'
             * packed backing data is owned by the EXL3 overlay's
             * ownership list and freed there. */
            free(model->layers[i].exl3_gate);
            free(model->layers[i].exl3_up);
            free(model->layers[i].exl3_down);
        }
        free(model->layers);
    }
    free(model->mtp.layer.attn_norm);
    free(model->mtp.layer.ffn_norm);
    free(model->mtp.layer.attn_q_norm);
    free(model->mtp.layer.attn_k_norm);
    free(model->mtp.layer.hc_attn_norm);
    free(model->mtp.layer.hc_ffn_norm);
    free(model->mtp.layer.post_attention_norm);
    free(model->mtp.layer.post_ffw_norm);
    free(model->mtp.layer.exl3_gate);
    free(model->mtp.layer.exl3_up);
    free(model->mtp.layer.exl3_down);
    free(model->mtp.enorm);
    free(model->mtp.hnorm);
    free(model->mtp.shared_head_norm);
    free(model->mtp.hc_head_norm);
    free(model->final_norm);
    free(model->final_norm_bias);
    free(model->output_hc_norm);
    free(model->cfg.layer_is_swa);
    free(model->cfg.recurrent_layers);
    if (model->expert_stream) oc_expert_stream_free(model->expert_stream);
    if (model->mtp_gguf_open) oc_gguf_map_free(&model->mtp_gguf);
    oc_gguf_map_free(&model->gguf);
    memset(model, 0, sizeof(*model));
}

/* ─── Forward pass ─────────────────────────────────────────────────────── */

/* Embed one token: dequantize row `token` of tok_embeddings into `dst`. */
static void embed_token_into(OcLlamaSession *s, uint32_t token, float *dst)
{
    OcWeightView *w = &s->model->tok_embeddings;
    if (token >= s->model->cfg.vocab_size) token = s->model->cfg.vocab_size - 1;
    if (w->qtype == OC_QUANT_F32) {
        memcpy(dst, w->data + (size_t)token * w->row_bytes,
               s->model->cfg.n_embd * sizeof(float));
    } else {
        oc_quant_dequant_row(w->qtype,
            w->data + (size_t)token * w->row_bytes, w->row_bytes,
            dst, s->model->cfg.n_embd);
    }
    /* Gemma scales the token embedding by sqrt(n_embd) once, here — it is a
     * property of the embedding, not of each RMSNorm. The pre-existing
     * `norm_scale` handling in forward_layer multiplies every normed
     * activation instead, which is a different (and for Gemma 4, wrong)
     * computation; uses_gemma4 takes this path and leaves that one alone. */
    if (s->model->cfg.uses_gemma4 && s->model->cfg.norm_scale != 1.0f) {
        const float sc = s->model->cfg.norm_scale;
        for (size_t i = 0; i < s->model->cfg.n_embd; i++) dst[i] *= sc;
    }
    /* Muse Glimmer RMS-normalizes the embedding itself — no weight, no
     * scale — before layer 0 sees it. */
    if (s->model->cfg.embd_rms_norm) {
        const size_t n = s->model->cfg.n_embd;
        double ss = 0.0;
        for (size_t i = 0; i < n; i++) ss += (double)dst[i] * dst[i];
        const float inv = 1.0f / sqrtf((float)(ss / (double)n) +
                                       s->model->cfg.rms_norm_eps);
        for (size_t i = 0; i < n; i++) dst[i] *= inv;
    }
}

static void embed_token(OcLlamaSession *s, uint32_t token)
{
    embed_token_into(s, token, s->x);
}

/* matvec wrapper: pick f32 or quantized path based on qtype. */
static _Thread_local OcError exl3_compute_error;

static void matvec(const OcWeightView *w, const float *in, float *out,
                   float *temp)
{
    if (w->exl3) {
        OcError e = oc_exl3_matvec(w->exl3, in, out);
        if (e != OC_OK) {
            exl3_compute_error = e;
            memset(out, 0, w->rows * sizeof(float));
        }
    } else if (w->qtype == OC_QUANT_F32) {
        oc_matvec_f32((const float *)w->data, w->rows, w->cols, in, out);
    } else {
        oc_matvec_quantized(w->qtype, w->data, w->rows, w->cols, w->row_bytes,
                            in, out, temp);
    }
}

/* The model's hidden-state RMSNorm: grouped on K2-Horizon, plain everywhere
 * else (norm_groups <= 1 is exactly oc_rms_norm_f32). */
static inline void model_rms_norm(const OcLlamaConfig *c, const float *x,
                                  const float *w, float *out)
{
    if (c->norm_groups > 1)
        oc_k2_grouped_rms_norm(x, w, out, c->n_embd, c->norm_groups,
                               c->rms_norm_eps);
    else
        oc_rms_norm_f32(x, w, out, c->n_embd, c->rms_norm_eps);
}

/* ─── RoPE position tables ───────────────────────────────────────────────
 *
 * oc_apply_rope_f32 computes the angle ladder position*freq[i] with libm
 * trig per pair — repeated for every head of every layer of every token.
 * The ladder depends only on (rope_dim, theta, pos), so one table row per
 * position removes the entire per-head-per-layer trig cost.
 *
 * Bit-exactness: the frequency ladder replicates the scalar loop's
 * `freq *= freq_mul` float recurrence, and each entry is the same
 * cosf/sinf((float)pos * freq) expression the loop evaluates, so a table
 * apply produces identical outputs. */

typedef struct OcRopeTable {
    float    theta;
    uint32_t rope_dim;
    uint32_t half;
    size_t   n_pos;    /* filled rows (positions 0..n_pos-1) */
    size_t   cap;      /* allocated rows */
    float   *freqs;    /* half floats, the theta^(-2i/rope_dim) ladder */
    float   *cos_t;    /* [cap][half] */
    float   *sin_t;
} OcRopeTable;

/* The (cos, sin) rows for `pos`, filling rows up to it on first sight.
 * NULL on OOM — callers fall back to the scalar trig apply. */
static const float *rope_row(OcLlamaSession *s, float theta,
                             uint32_t rope_dim, int64_t pos,
                             const float **sin_row)
{
    if (pos < 0 || rope_dim < 2) return NULL;
    OcRopeTable *t = NULL;
    for (int i = 0; i < s->rope_tabs_n; i++) {
        if (s->rope_tabs[i].rope_dim == rope_dim &&
            s->rope_tabs[i].theta == theta) {
            t = &s->rope_tabs[i];
            break;
        }
    }
    if (t == NULL) {
        if (s->rope_tabs_n == s->rope_tabs_cap) {
            const int cap = s->rope_tabs_cap ? s->rope_tabs_cap * 2 : 4;
            OcRopeTable *nt =
                realloc(s->rope_tabs, (size_t)cap * sizeof(*nt));
            if (nt == NULL) return NULL;
            s->rope_tabs = nt;
            s->rope_tabs_cap = cap;
        }
        t = &s->rope_tabs[s->rope_tabs_n];
        memset(t, 0, sizeof(*t));
        const uint32_t half = rope_dim / 2u;
        t->freqs = malloc(half * sizeof(float));
        if (t->freqs == NULL) return NULL;
        s->rope_tabs_n++;
        t->theta = theta;
        t->rope_dim = rope_dim;
        t->half = half;
        /* Same recurrence as oc_apply_rope_f32: freq *= freq_mul. */
        const float fm = powf(theta, -2.0f / (float)rope_dim);
        float f = 1.0f;
        for (uint32_t i = 0; i < half; i++) { t->freqs[i] = f; f *= fm; }
    }
    if ((size_t)pos >= t->cap) {
        size_t cap = t->cap ? t->cap : 256u;
        while (cap <= (size_t)pos) {
            if (cap > SIZE_MAX / 2u) return NULL;
            cap *= 2u;
        }
        /* Transactional grow: a failed realloc leaves the old block live,
         * a successful one must be adopted — never freed and left
         * dangling in `t`. */
        float *nc = realloc(t->cos_t, cap * t->half * sizeof(float));
        if (nc == NULL) return NULL;
        t->cos_t = nc;
        float *ns = realloc(t->sin_t, cap * t->half * sizeof(float));
        if (ns == NULL) return NULL;
        t->sin_t = ns;
        t->cap = cap;
    }
    while (t->n_pos <= (size_t)pos) {
        const size_t p = t->n_pos;
        float *cr = t->cos_t + p * t->half;
        float *sr = t->sin_t + p * t->half;
        for (uint32_t i = 0; i < t->half; i++) {
            const float a = (float)(int64_t)p * t->freqs[i];
            cr[i] = cosf(a);
            sr[i] = sinf(a);
        }
        t->n_pos++;
    }
    *sin_row = t->sin_t + (size_t)pos * t->half;
    return t->cos_t + (size_t)pos * t->half;
}

/* Read-only variant for use inside oc_parallel_for slices: returns the row
 * only if it is already materialized, so workers never grow the table.
 * Callers pre-fill via rope_row() on the dispatching thread. */
static const float *rope_row_peek(const OcLlamaSession *s, float theta,
                                  uint32_t rope_dim, int64_t pos,
                                  const float **sin_row)
{
    if (pos < 0) return NULL;
    for (int i = 0; i < s->rope_tabs_n; i++) {
        const OcRopeTable *t = &s->rope_tabs[i];
        if (t->rope_dim == rope_dim && t->theta == theta &&
            (size_t)pos < t->n_pos) {
            *sin_row = t->sin_t + (size_t)pos * t->half;
            return t->cos_t + (size_t)pos * t->half;
        }
    }
    return NULL;
}

/* In-place applies matching oc_apply_rope_f32 / oc_apply_rope_norm_f32 for
 * the rotated prefix only — every call site passes in == out, so the
 * unrotated tail those functions copy is already in place. */
static void rope_apply_pairs(float *x, uint32_t half,
                             const float *ct, const float *st)
{
    for (uint32_t i = 0; i < half; i++) {
        const float x0 = x[i];
        const float x1 = x[half + i];
        x[i]        = x0 * ct[i] - x1 * st[i];
        x[half + i] = x0 * st[i] + x1 * ct[i];
    }
}

static void rope_apply_interleaved(float *x, uint32_t half,
                                   const float *ct, const float *st)
{
    for (uint32_t i = 0; i < half; i++) {
        const float x0 = x[2 * i];
        const float x1 = x[2 * i + 1];
        x[2 * i]     = x0 * ct[i] - x1 * st[i];
        x[2 * i + 1] = x0 * st[i] + x1 * ct[i];
    }
}

static void rope_table_free(OcLlamaSession *s)
{
    for (int i = 0; i < s->rope_tabs_n; i++) {
        free(s->rope_tabs[i].freqs);
        free(s->rope_tabs[i].cos_t);
        free(s->rope_tabs[i].sin_t);
    }
    free(s->rope_tabs);
    s->rope_tabs = NULL;
    s->rope_tabs_n = s->rope_tabs_cap = 0;
}

/* out[0..cols) = W^T @ in, i.e. sum over rows of in[r] * W[r][:].
 *
 * This is the "absorption" step of MLA: folding k_b into the query so that
 * scoring can run against the cached latent directly instead of
 * reconstructing per-head K for every past position. Row-major access, so a
 * quantized W is walked exactly as matvec() walks it. `out` must be `cols`
 * long, `in` must be `rows` long. */
static void matvec_transpose_acc(const OcWeightView *w, const float *in,
                                 float *out, float *temp)
{
    for (size_t c = 0; c < w->cols; c++) out[c] = 0.0f;
    for (size_t r = 0; r < w->rows; r++) {
        const float x = in[r];
        if (x == 0.0f) continue;
        const float *row;
        if (w->qtype == OC_QUANT_F32) {
            row = (const float *)w->data + r * w->cols;
        } else {
            oc_quant_dequant_row_scalar(w->qtype, w->data + r * w->row_bytes,
                                        w->row_bytes, temp, w->cols);
            row = temp;
        }
        for (size_t c = 0; c < w->cols; c++) out[c] += x * row[c];
    }
}

/* Online-softmax attention for one Q head against all cached K/V up to `pos`.
 * GQA: Q head h attends to KV head (h / group_size). */
static OcError forward_layer(OcLlamaSession *s, uint32_t layer);
static void forward_dense_ffn(OcLlamaSession *s, const OcLlamaLayer *L);
/* `query_pos` is the position of the query token: attention runs over cached
 * positions [start, query_pos]. Split out from attention_head() so batched
 * prefill can drive many query positions concurrently — the single-token
 * path always passes s->pos. */
static const OcLlamaLayer *layer_for_attn(const OcLlamaSession *s, uint32_t layer)
{
    if (s->model->mtp.present && layer >= s->model->cfg.n_layer)
        return &s->model->mtp.layer;
    return &s->model->layers[layer];
}

static void attention_head_at(const OcLlamaSession *s, uint32_t head,
                              uint32_t layer, int64_t query_pos,
                              const float *q_vec, float *out_vec)
{
    const OcLlamaConfig *c = &s->model->cfg;
    /* Geometry is per-layer: on Gemma 4 a sliding layer has head_dim 256 with
     * 16 KV heads while a global layer has 512 with 4. The loader resolved
     * both into the layer, so read them rather than the model-wide config. */
    const OcLlamaLayer *GL = layer_for_attn(s, layer);
    const uint32_t cache_layer =
        (c->is_qwen35 || c->is_qwen4exp) ? GL->kv_cache_index : layer;
    size_t hd = GL->head_dim ? (size_t)GL->head_dim : (size_t)c->head_dim;
    uint32_t n_kv = GL->n_head_kv ? GL->n_head_kv : c->n_head_kv;
    uint32_t group = c->n_head / n_kv;
    uint32_t kv_head = head / group;
    size_t kv_off = ((size_t)cache_layer * c->n_ctx + 0) * s->kv_row_floats
                  + (size_t)kv_head * hd;
    const float *k_layer = s->kv_k;
    const float *v_layer = s->kv_v;
    /* Gemma 4 uses no pre-attention scaling; everything else uses the usual
     * 1/sqrt(head_dim). */
    float scale = (c->attn_scale > 0.0f) ? c->attn_scale
                                         : (1.0f / sqrtf((float)hd));

    /* Online softmax (Milakov & Gimelshein 2018). seq_len = pos+1. */
    float run_max = -INFINITY;
    float run_sum = 0.0f;
    for (size_t i = 0; i < hd; i++) out_vec[i] = 0.0f;

    /* Sliding window: only attend to the last `sliding_window` tokens
     * for layers matching the alternating pattern. Layer L uses sliding
     * window when (L % pattern) == 1 (i.e., every other layer for pattern=2). */
    int64_t seq_len = query_pos + 1;
    /* K2 MTP layer: no entry exists at position 0 (slot p is built from
     * (emb(t_p), h_{p-1})), so its attention starts at 1. */
    int64_t start = (layer >= c->n_layer && (c->is_k2 || c->is_qwen4exp)) ? 1 : 0;
    if (GL->sliding_window > 0) {
        /* Gemma 4 (and any model whose loader filled in a per-layer window):
         * the pattern came from metadata, so trust the resolved value rather
         * than re-deriving it from a modulus. */
        int64_t sw = (int64_t)GL->sliding_window;
        start = (seq_len > sw) ? (seq_len - sw) : 0;
    } else if (!c->uses_gemma4 && c->layer_is_swa == NULL &&
               c->sliding_window > 0 && c->sliding_window_pattern > 1) {
        if (layer % c->sliding_window_pattern == 1) {
            /* Sliding window layer: only attend to recent tokens. */
            int64_t sw = (int64_t)c->sliding_window;
            start = (seq_len > sw) ? (seq_len - sw) : 0;
        }
    }

    /* Q8: the dot product runs against the int8 codes and is scaled once at
     * the end, and the V accumulation folds the scale into exp_score — so
     * neither K nor V is ever materialized back to f32. */
    const bool q8 = (s->kv_type == OC_KV_Q8);
    const size_t sc_stride = c->n_head_kv;
    const size_t sc_base = (size_t)cache_layer * c->n_ctx * sc_stride + kv_head;

    for (int64_t t = start; t < seq_len; t++) {
        float dot = 0.0f;
        const int8_t *kq_t = NULL;
        const int8_t *vq_t = NULL;
        float v_scale = 0.0f;
        if (q8) {
            kq_t = s->kv_k_q + kv_off + (size_t)t * s->kv_row_floats;
            vq_t = s->kv_v_q + kv_off + (size_t)t * s->kv_row_floats;
            dot = oc_attn_dot_q8(q_vec, kq_t, hd);
            dot *= s->kv_k_scale[sc_base + (size_t)t * sc_stride];
            v_scale = s->kv_v_scale[sc_base + (size_t)t * sc_stride];
        } else {
            const float *k_t = k_layer + kv_off + (size_t)t * s->kv_row_floats;
            dot = oc_attn_dot_f32(q_vec, k_t, hd);
        }
        float score = dot * scale;
        float new_max = (score > run_max) ? score : run_max;
        float exp_factor = expf(run_max - new_max);
        float exp_score = expf(score - new_max);
        oc_attn_scale_f32(out_vec, exp_factor, hd);
        if (q8) {
            oc_attn_axpy_q8(out_vec, vq_t, exp_score * v_scale, hd);
        } else {
            const float *v_t = v_layer + kv_off + (size_t)t * s->kv_row_floats;
            oc_attn_axpy_f32(out_vec, v_t, exp_score, hd);
        }
        run_sum = run_sum * exp_factor + exp_score;
        run_max = new_max;
    }
    if (run_sum > 0.0f)
        oc_attn_scale_f32(out_vec, 1.0f / run_sum, hd);
}

typedef struct {
    const OcLlamaSession *s;
    uint32_t layer;
    int64_t start;
    int64_t seq_len;
    size_t hd;
    uint32_t group;
    uint32_t n_kv;
    float scale;
    bool q8;
    /* K2-Horizon: softplus(beta = ln2) output gate, applied to each head's
     * output inside the parallel region (it is ~200k transcendental calls
     * per token, which serially cost ~2% of decode). NULL otherwise. */
    const float *softplus_gate;
} AttnDecodeJob;

/* Position-outer GQA attention: each KV head's rows are read once and
 * scored against every query head in the group. At long context this
 * cuts KV traffic by the GQA ratio (typically 4x on Qwen3-27B). */
static void attn_decode_kv_slice(size_t begin, size_t end, size_t tid, void *ud)
{
    (void)tid;
    const AttnDecodeJob *j = (const AttnDecodeJob *)ud;
    const OcLlamaSession *s = j->s;
    const OcLlamaConfig *c = &s->model->cfg;
    const OcLlamaLayer *GL = layer_for_attn(s, j->layer);
    const uint32_t cache_layer =
        (c->is_qwen35 || c->is_qwen4exp) ? GL->kv_cache_index : j->layer;
    const size_t hd = j->hd;
    const size_t sc_stride = c->n_head_kv;
    const size_t kv_row = s->kv_row_floats;

    for (size_t kv_head = begin; kv_head < end; kv_head++) {
        if (kv_head >= j->n_kv) break;
        const uint32_t h0 = (uint32_t)kv_head * j->group;
        const uint32_t h1 = h0 + j->group;
        float *outs[64];
        const float *qs[64];
        float run_max[64];
        float run_sum[64];
        const uint32_t nq = h1 - h0;
        if (nq > 64) {
            for (uint32_t h = h0; h < h1; h++) {
                attention_head_at(s, h, j->layer, s->pos,
                                  s->q + h * hd, s->attn_out + h * hd);
                if (j->softplus_gate != NULL)
                    oc_k2_softplus_gate_apply(s->attn_out + h * hd,
                                              j->softplus_gate + h * hd, hd);
            }
            continue;
        }
        for (uint32_t g = 0; g < nq; g++) {
            qs[g] = s->q + (h0 + g) * hd;
            outs[g] = s->attn_out + (h0 + g) * hd;
            run_max[g] = -INFINITY;
            run_sum[g] = 0.0f;
            for (size_t i = 0; i < hd; i++) outs[g][i] = 0.0f;
        }
        const size_t kv_off = ((size_t)cache_layer * c->n_ctx + 0) * kv_row
                            + kv_head * hd;
        const size_t sc_base = (size_t)cache_layer * c->n_ctx * sc_stride
                             + kv_head;
        for (int64_t t = j->start; t < j->seq_len; t++) {
            if (j->q8) {
                const int8_t *kq = s->kv_k_q + kv_off + (size_t)t * kv_row;
                const int8_t *vq = s->kv_v_q + kv_off + (size_t)t * kv_row;
                const float k_scale = s->kv_k_scale[sc_base + (size_t)t * sc_stride];
                const float v_scale = s->kv_v_scale[sc_base + (size_t)t * sc_stride];
                for (uint32_t g = 0; g < nq; g++) {
                    float score = oc_attn_dot_q8(qs[g], kq, hd) * k_scale * j->scale;
                    float new_max = (score > run_max[g]) ? score : run_max[g];
                    float exp_factor = expf(run_max[g] - new_max);
                    float exp_score = expf(score - new_max);
                    oc_attn_scale_f32(outs[g], exp_factor, hd);
                    oc_attn_axpy_q8(outs[g], vq, exp_score * v_scale, hd);
                    run_sum[g] = run_sum[g] * exp_factor + exp_score;
                    run_max[g] = new_max;
                }
            } else {
                const float *k_t = s->kv_k + kv_off + (size_t)t * kv_row;
                const float *v_t = s->kv_v + kv_off + (size_t)t * kv_row;
                for (uint32_t g = 0; g < nq; g++) {
                    float score = oc_attn_dot_f32(qs[g], k_t, hd) * j->scale;
                    float new_max = (score > run_max[g]) ? score : run_max[g];
                    float exp_factor = expf(run_max[g] - new_max);
                    float exp_score = expf(score - new_max);
                    oc_attn_scale_f32(outs[g], exp_factor, hd);
                    oc_attn_axpy_f32(outs[g], v_t, exp_score, hd);
                    run_sum[g] = run_sum[g] * exp_factor + exp_score;
                    run_max[g] = new_max;
                }
            }
        }
        for (uint32_t g = 0; g < nq; g++) {
            if (run_sum[g] > 0.0f)
                oc_attn_scale_f32(outs[g], 1.0f / run_sum[g], hd);
            if (j->softplus_gate != NULL)
                oc_k2_softplus_gate_apply(outs[g],
                                          j->softplus_gate + (h0 + g) * hd, hd);
        }
    }
}

static int use_compressed_attn(const OcLlamaSession *s, uint32_t layer)
{
    if (!s || !s->kv_compress || !s->model) return 0;
    return layer_qualifies_compressed(s->model, layer);
}

static void rewind_compressed_to(OcLlamaSession *s, size_t n_keep)
{
    if (!s || !s->kv_compress) return;
    (void)oc_compressed_kv_rewind(s->kv_compress, n_keep);
}

static OcError store_compressed_token(OcLlamaSession *s, uint32_t layer,
                                      uint32_t n_kv, size_t hd, const float *k,
                                      const float *v, size_t pos)
{
    uint32_t h;
    for (h = 0; h < n_kv; h++) {
        OcError e = oc_compressed_kv_append(s->kv_compress, layer, h,
                                            k + h * hd, v + h * hd, &pos,
                                            1);
        if (e != OC_OK) return e;
    }
    return OC_OK;
}

/* ─── Flash attention over any cache type ─────────────────────────────── */

/* OC_ATTN_LEGACY=1 restores the per-position f32/q8 kernels (before/after
 * benchmarks). RQ has no legacy path. */
static bool attn_legacy(void)
{
    static int v = -1;
    if (v < 0) v = getenv("OC_ATTN_LEGACY") != NULL;
    return v != 0;
}

static OcKvView kv_view_for(const OcLlamaSession *s, size_t cache_layer,
                            size_t kvh, size_t hd, int64_t hi_written)
{
    const OcLlamaConfig *c = &s->model->cfg;
    OcKvView v;
    memset(&v, 0, sizeof(v));
    v.d = hd;
    v.hi_written = hi_written;
    const size_t row = s->kv_row_floats;
    if (s->kv_type == OC_KV_RQ) {
        v.kind = OC_KVV_RQ;
        v.rq = s->kv_rq;
        v.layer = cache_layer;
        v.head = kvh;
    } else if (s->kv_type == OC_KV_Q8) {
        v.kind = OC_KVV_Q8;
        const size_t off = cache_layer * c->n_ctx * row + kvh * hd;
        v.kq = s->kv_k_q + off;
        v.vq = s->kv_v_q + off;
        v.qs = row;
        const size_t so = cache_layer * c->n_ctx * c->n_head_kv + kvh;
        v.ksc = s->kv_k_scale + so;
        v.vsc = s->kv_v_scale + so;
        v.ss = c->n_head_kv;
    } else {
        v.kind = OC_KVV_F32;
        const size_t off = cache_layer * c->n_ctx * row + kvh * hd;
        v.kf = s->kv_k + off;
        v.vf = s->kv_v + off;
        v.fs = row;
    }
    return v;
}

/* Prepare one query head: scale, and rotate into the RQ domain. */
static void flash_prep_q(const OcLlamaSession *s, const float *q, size_t hd,
                         float scale, float *out)
{
    for (size_t i = 0; i < hd; i++) out[i] = q[i] * scale;
    if (s->kv_type == OC_KV_RQ) oc_kvrq_rotate(&s->kv_rq->rot, out, out);
}

typedef struct {
    OcLlamaSession *s;
    size_t cache_layer, hd, G, n_kv, nc;
    int64_t start, seq_len, chunk_len;
    const float *qs;          /* [n_kv*G][hd] prepared queries */
    float *out;               /* [n_head][hd] attention output */
    float *part;
    size_t part_stride;
    const float *softplus_gate;
} FlashDecJob;

static void flash_dec_task(size_t begin, size_t end, size_t tid, void *ud)
{
    const FlashDecJob *j = (const FlashDecJob *)ud;
    const size_t G = j->G, hd = j->hd, nc = j->nc;
    float *scr = (float *)oc_parallel_scratch(
        tid, oc_attn_flash_decode_scratch(G) * sizeof(float));
    if (scr == NULL) return;
    for (size_t i = begin; i < end; i++) {
        const size_t kvh = i / nc, ch = i % nc;
        if (kvh >= j->n_kv) break;
        float *base = j->part + kvh * j->part_stride;
        float *M = base + ch * G;
        float *L = base + nc * G + ch * G;
        float *A = base + 2 * nc * G + ch * G * hd;
        const int64_t t0 = j->start + (int64_t)ch * j->chunk_len;
        int64_t t1 = t0 + j->chunk_len;
        if (t1 > j->seq_len) t1 = j->seq_len;
        if (t0 >= t1) {
            for (size_t g = 0; g < G; g++) { M[g] = -INFINITY; L[g] = 0.0f; }
            continue;
        }
        const OcKvView v = kv_view_for(j->s, j->cache_layer, kvh, hd,
                                       j->seq_len - 1);
        oc_attn_flash_decode_range(&v, j->qs + kvh * G * hd, G, t0, t1, M, L,
                                   A, scr);
    }
}

static void flash_merge_task(size_t begin, size_t end, size_t tid, void *ud)
{
    (void)tid;
    const FlashDecJob *j = (const FlashDecJob *)ud;
    const size_t G = j->G, hd = j->hd, nc = j->nc;
    for (size_t kvh = begin; kvh < end && kvh < j->n_kv; kvh++) {
        const float *base = j->part + kvh * j->part_stride;
        float *out = j->out + kvh * G * hd;
        oc_attn_flash_merge(G, hd, nc, base, base + nc * G, base + 2 * nc * G,
                            out);
        for (size_t g = 0; g < G; g++) {
            float *o = out + g * hd;
            if (j->s->kv_type == OC_KV_RQ)
                oc_kvrq_unrotate(&j->s->kv_rq->rot, o, o);
            if (j->softplus_gate != NULL)
                oc_k2_softplus_gate_apply(o, j->softplus_gate +
                                          (kvh * G + g) * hd, hd);
        }
    }
}

static OcError attention_decode_flash(OcLlamaSession *s, uint32_t layer,
                                      size_t hd, uint32_t n_kv, uint32_t group,
                                      int64_t start, int64_t seq_len,
                                      float scale, const float *softplus_gate,
                                      const float *q, float *out)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const OcLlamaLayer *GL = layer_for_attn(s, layer);
    const size_t cache_layer =
        (c->is_qwen35 || c->is_qwen4exp) ? GL->kv_cache_index : layer;
    const size_t nt = oc_parallel_n_threads();
    const int64_t len = seq_len - start;
    size_t nc = (2 * nt + n_kv - 1) / n_kv;
    if (nc * n_kv < 8) nc = (8 + n_kv - 1) / n_kv;
    const size_t max_nc = (size_t)((len + 63) / 64);
    if (nc > max_nc) nc = max_nc;
    if (nc == 0) nc = 1;
    int64_t chunk = (len + (int64_t)nc - 1) / (int64_t)nc;
    chunk = (chunk + 63) / 64 * 64;
    const size_t part_stride = nc * group * (hd + 2);
    const size_t need = n_kv * part_stride + (size_t)n_kv * group * hd;
    if (need > s->flash_part_cap) {
        float *np = realloc(s->flash_part, need * sizeof(float));
        if (np == NULL) return OC_ERR_OOM;
        s->flash_part = np;
        s->flash_part_cap = need;
    }
    float *qs = s->flash_part + n_kv * part_stride;
    for (size_t h = 0; h < (size_t)n_kv * group; h++)
        flash_prep_q(s, q + h * hd, hd, scale, qs + h * hd);
    FlashDecJob job = {
        .s = s, .cache_layer = cache_layer, .hd = hd, .G = group,
        .n_kv = n_kv, .nc = nc, .start = start, .seq_len = seq_len,
        .chunk_len = chunk, .qs = qs, .out = out, .part = s->flash_part,
        .part_stride = part_stride, .softplus_gate = softplus_gate,
    };
    oc_parallel_for(n_kv * nc, flash_dec_task, &job);
    oc_parallel_for(n_kv < 8u ? 8u : n_kv, flash_merge_task, &job);
    return OC_OK;
}

static OcError attention_decode_layer(OcLlamaSession *s, uint32_t layer)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const OcLlamaLayer *GL = layer_for_attn(s, layer);
    size_t hd = GL->head_dim ? (size_t)GL->head_dim : (size_t)c->head_dim;
    uint32_t n_kv = GL->n_head_kv ? GL->n_head_kv : c->n_head_kv;
    uint32_t group = c->n_head / n_kv;
    /* K2's softplus output gate is applied here, per head, rather than by
     * the caller (see AttnDecodeJob.softplus_gate). */
    const float *softplus_gate =
        (c->attn_out_gate && c->attn_gate_kind == OC_ATTN_GATE_SOFTPLUS_LN2 &&
         GL->attn_gate.data != NULL)
        ? s->muse_gate : NULL;
    if (use_compressed_attn(s, layer)) {
        uint32_t kh, g, h;
        for (kh = 0; kh < n_kv; kh++) {
            for (g = 0; g < group; g++) {
                OcError e;
                h = kh * group + g;
                if (h >= c->n_head) break;
                e = oc_compressed_kv_attention(s->kv_compress, layer, kh,
                                               s->q + h * hd, hd, (size_t)s->pos,
                                               s->attn_out + h * hd);
                if (e != OC_OK) {
                    rewind_compressed_to(s, (size_t)s->pos);
                    return e;
                }
            }
        }
        if (softplus_gate != NULL)
            oc_k2_softplus_gate_apply(s->attn_out, softplus_gate,
                                      (size_t)c->n_head * hd);
        return OC_OK;
    }
    float scale = (c->attn_scale > 0.0f) ? c->attn_scale
                                         : (1.0f / sqrtf((float)hd));
    int64_t seq_len = s->pos + 1;
    int64_t start = 0;
    if (GL->sliding_window > 0) {
        int64_t sw = (int64_t)GL->sliding_window;
        start = (seq_len > sw) ? (seq_len - sw) : 0;
    } else if (!c->uses_gemma4 && c->layer_is_swa == NULL &&
               c->sliding_window > 0 && c->sliding_window_pattern > 1) {
        if (layer % c->sliding_window_pattern == 1) {
            int64_t sw = (int64_t)c->sliding_window;
            start = (seq_len > sw) ? (seq_len - sw) : 0;
        }
    }
    if (s->kv_type == OC_KV_RQ || !attn_legacy())
        return attention_decode_flash(s, layer, hd, n_kv, group, start,
                                      seq_len, scale, softplus_gate, s->q,
                                      s->attn_out);
    AttnDecodeJob job = {
        .s = s,
        .layer = layer,
        .start = start,
        .seq_len = seq_len,
        .hd = hd,
        .group = group,
        .n_kv = n_kv,
        .scale = scale,
        .q8 = (s->kv_type == OC_KV_Q8),
        .softplus_gate = softplus_gate,
    };
    /* The pool refuses to split below 8 items (matvec dispatch overhead).
     * Qwen3.5/3.8 often have 4 KV heads, which would otherwise stay serial
     * at 262k context. Pad the iteration space so groups still fan out. */
    oc_parallel_for(n_kv < 8u ? 8u : n_kv, attn_decode_kv_slice, &job);
    return OC_OK;
}

/* Epsilon for the sandwich (post-attention / post-FFN) norms. Muse Glimmer
 * uses 1e-8 there rather than the model's attention epsilon; every other
 * architecture leaves post_norm_eps at 0 and gets rms_norm_eps. */
static inline float post_norm_eps(const OcLlamaConfig *c)
{
    return c->post_norm_eps > 0.0f ? c->post_norm_eps : c->rms_norm_eps;
}

/* ─── Dense FFN (Llama/Mistral/Qwen2-dense path) ──────────────────────── */

static void swiglu_parallel(float *gate, const float *up, size_t n);
static void geglu_parallel(float *gate, const float *up, size_t n);

static void forward_dense_ffn(OcLlamaSession *s, const OcLlamaLayer *L)
{
    const OcLlamaConfig *c = &s->model->cfg;
    /* FFN: gate = act(W_gate·x) * (W_up·x); out = W_down·gate.
     * Llama/Mistral/Qwen use SwiGLU (silu). Gemma uses GeGLU (gelu). */
    if (!L->ffn_gate.exl3 && !L->ffn_up.exl3 &&
        L->ffn_gate.qtype != OC_QUANT_F32 &&
        L->ffn_up.qtype != OC_QUANT_F32) {
        OcGgufQuantizationType qtypes[2] = {
            L->ffn_gate.qtype, L->ffn_up.qtype,
        };
        const uint8_t *data[2] = { L->ffn_gate.data, L->ffn_up.data };
        size_t rows[2] = { L->ffn_gate.rows, L->ffn_up.rows };
        size_t row_bytes[2] = { L->ffn_gate.row_bytes, L->ffn_up.row_bytes };
        float *outputs[2] = { s->ffn_gate, s->ffn_up };
        oc_matvec_quantized_fused(qtypes, data, rows, c->n_embd,
                                  row_bytes, 2, s->normed, outputs,
                                  s->dequant_temp);
    } else if (!L->ffn_gate.exl3 && !L->ffn_up.exl3 &&
               L->ffn_gate.qtype == OC_QUANT_F32 &&
               L->ffn_up.qtype == OC_QUANT_F32) {
        /* F32 gate/up: one worker region over both matrices instead of two
         * (the quantized fused path above does the same for packed types). */
        const float *datas[2] = { (const float *)L->ffn_gate.data,
                                  (const float *)L->ffn_up.data };
        size_t rows[2] = { L->ffn_gate.rows, L->ffn_up.rows };
        float *outs[2] = { s->ffn_gate, s->ffn_up };
        oc_matvec_f32_multi(datas, rows, c->n_embd, 2, s->normed, outs);
    } else {
        matvec(&L->ffn_gate, s->normed, s->ffn_gate, s->dequant_temp);
        matvec(&L->ffn_up,   s->normed, s->ffn_up,   s->dequant_temp);
    }
    if (c->uses_geglu) {
        geglu_parallel(s->ffn_gate, s->ffn_up, c->n_ff);
    } else {
        swiglu_parallel(s->ffn_gate, s->ffn_up, c->n_ff);
    }
    matvec(&L->ffn_down, s->ffn_gate, s->normed, s->dequant_temp);
    /* Gemma sandwich norm on the FFN branch output, mirroring the attention
     * branch in forward_layer. */
    if (L->post_ffw_norm != NULL) {
        oc_rms_norm_f32(s->normed, L->post_ffw_norm, s->attn_out,
                        c->n_embd, post_norm_eps(c));
        memcpy(s->normed, s->attn_out, c->n_embd * sizeof(float));
    }
    oc_attn_add_f32(s->x, s->normed, c->n_embd);
}

static uint32_t moe_layer_index(const OcLlamaSession *s, const OcLlamaLayer *L)
{
    if (!s || !s->model || !s->model->layers || !L) return UINT32_MAX;
    /* The MTP/nextn block is not in the layers array; its expert stream
     * slot sits one past the last main layer. */
    if (s->model->mtp.present && L == &s->model->mtp.layer)
        return s->model->cfg.n_layer;
    if (L < s->model->layers) return UINT32_MAX;
    ptrdiff_t d = L - s->model->layers;
    if (d < 0 || (size_t)d >= s->model->cfg.n_layer) return UINT32_MAX;
    return (uint32_t)d;
}

static OcError latent_moe_routed(const OcLlamaConfig *c,
                                 const OcLlamaLayer *L, const float *input,
                                 const uint32_t *selected,
                                 const float *weights, uint32_t n_selected,
                                 float *output, float *latent_input,
                                 float *latent_sum, float *latent_output,
                                 float *gate, float *up, float *temp)
{
    const size_t D = c->n_embd;
    const size_t Z = c->expert_latent_dim;
    const size_t I = c->expert_intermediate_size;
    const float *labels = (const float *)L->ffn_latent_labels.data;
    if (Z == 0 || Z > D || c->expert_latent_group_count == 0 ||
        L->latent_tensor_shape_invalid ||
        !L->ffn_latent_d.data || !L->ffn_latent_u.data ||
        !L->ffn_latent_labels.data ||
        L->ffn_latent_labels.qtype != OC_QUANT_F32 ||
        L->ffn_latent_labels.rows != 1 ||
        L->ffn_latent_labels.cols != c->num_experts ||
        L->ffn_latent_d.rows != Z || L->ffn_latent_d.cols != D ||
        L->ffn_latent_u.rows != D || L->ffn_latent_u.cols != Z ||
        L->ffn_gate_exps.rows != I || L->ffn_up_exps.rows != I ||
        L->ffn_gate_exps.cols != Z || L->ffn_up_exps.cols != Z ||
        L->ffn_down_exps.rows != Z || L->ffn_down_exps.cols != I)
        return OC_ERR_TENSOR;
    for (uint32_t i = 0; i < n_selected; i++) {
        if (selected[i] >= c->num_experts) return OC_ERR_MODEL;
        const float label = labels[selected[i]];
        if (!isfinite(label) || label < 0.0f ||
            label >= (float)c->expert_latent_group_count || floorf(label) != label)
            return OC_ERR_MODEL;
    }

    memset(output, 0, D * sizeof(float));
    const size_t d_group_bytes = Z * L->ffn_latent_d.row_bytes;
    const size_t u_group_bytes = D * L->ffn_latent_u.row_bytes;
    const size_t gate_expert_bytes = I * L->ffn_gate_exps.row_bytes;
    const size_t up_expert_bytes = I * L->ffn_up_exps.row_bytes;
    const size_t down_expert_bytes = Z * L->ffn_down_exps.row_bytes;
    for (uint32_t i = 0; i < n_selected; i++) {
        const uint32_t group = (uint32_t)labels[selected[i]];
        bool first = true;
        for (uint32_t j = 0; j < i; j++) {
            if ((uint32_t)labels[selected[j]] == group) {
                first = false;
                break;
            }
        }
        if (!first) continue;

        const OcWeightView d = {
            .data = L->ffn_latent_d.data + (size_t)group * d_group_bytes,
            .qtype = L->ffn_latent_d.qtype, .rows = Z, .cols = D,
            .row_bytes = L->ffn_latent_d.row_bytes,
        };
        matvec(&d, input, latent_input, temp);
        memset(latent_sum, 0, Z * sizeof(float));
        for (uint32_t j = i; j < n_selected; j++) {
            const uint32_t expert = selected[j];
            if ((uint32_t)labels[expert] != group) continue;
            OcWeightView gate_v = L->ffn_gate_exps;
            gate_v.data += (size_t)expert * gate_expert_bytes;
            gate_v.cols = Z;
            OcWeightView up_v = L->ffn_up_exps;
            up_v.data += (size_t)expert * up_expert_bytes;
            up_v.cols = Z;
            OcWeightView down_v = L->ffn_down_exps;
            down_v.data += (size_t)expert * down_expert_bytes;
            down_v.rows = Z;
            if (gate_v.qtype != OC_QUANT_F32 && up_v.qtype != OC_QUANT_F32) {
                const OcGgufQuantizationType types[2] = {
                    gate_v.qtype, up_v.qtype,
                };
                const uint8_t *data[2] = {gate_v.data, up_v.data};
                const size_t rows[2] = {I, I};
                const size_t strides[2] = {gate_v.row_bytes, up_v.row_bytes};
                float *outputs[2] = {gate, up};
                oc_matvec_quantized_fused(types, data, rows, Z, strides, 2,
                                          latent_input, outputs, temp);
            } else {
                matvec(&gate_v, latent_input, gate, temp);
                matvec(&up_v, latent_input, up, temp);
            }
            oc_swiglu_inplace_f32(gate, up, I);
            matvec(&down_v, gate, latent_output, temp);
            for (size_t z = 0; z < Z; z++)
                latent_sum[z] += weights[j] * latent_output[z];
        }
        const OcWeightView u = {
            .data = L->ffn_latent_u.data + (size_t)group * u_group_bytes,
            .qtype = L->ffn_latent_u.qtype, .rows = D, .cols = Z,
            .row_bytes = L->ffn_latent_u.row_bytes,
        };
        matvec(&u, latent_sum, latent_output, temp);
        for (size_t d = 0; d < D; d++) output[d] += latent_output[d];
    }
    return OC_OK;
}

#ifdef OC_TESTING
OcError oc_llama_test_latent_moe_decode(const OcLlamaConfig *cfg,
                                        const OcLlamaLayer *layer,
                                        const float *input,
                                        const uint32_t *selected,
                                        const float *weights, uint32_t k,
                                        float *output)
{
    if (!cfg || !layer || !input || (!selected && k) || (!weights && k) ||
        !output) return OC_ERR_INVALID_ARG;
    size_t n_temp = cfg->n_embd;
    if (cfg->expert_intermediate_size > n_temp)
        n_temp = cfg->expert_intermediate_size;
    float *latent_input = xcalloc(cfg->expert_latent_dim, sizeof(float));
    float *latent_sum = xcalloc(cfg->expert_latent_dim, sizeof(float));
    float *latent_output = xcalloc(cfg->n_embd, sizeof(float));
    float *gate = xcalloc(cfg->expert_intermediate_size, sizeof(float));
    float *up = xcalloc(cfg->expert_intermediate_size, sizeof(float));
    float *temp = xcalloc(n_temp, sizeof(float));
    if (!latent_input || !latent_sum || !latent_output || !gate || !up ||
        !temp) {
        free(latent_input); free(latent_sum); free(latent_output);
        free(gate); free(up); free(temp);
        return OC_ERR_OOM;
    }
    OcError e = latent_moe_routed(cfg, layer, input, selected, weights, k,
        output, latent_input, latent_sum, latent_output, gate, up, temp);
    free(latent_input); free(latent_sum); free(latent_output);
    free(gate); free(up); free(temp);
    return e;
}
#endif

static void apply_lora_at(OcLlamaSession *s, const OcLoraAdapter *arr,
                          uint32_t layer, const float *x, float *out)
{
    if (!s || !s->lora || !oc_lora_is_active(s->lora) || !arr) return;
    if ((size_t)layer >= s->lora->n_layers) return;
    oc_lora_apply(&arr[layer], x, out, s->dequant_temp);
}

/* ─── MoE FFN (Qwen3-MoE / Mixtral path) ────────────────────────────────
 *
 * Port of oxidize-core inference.rs::moe_ffn_forward_weights +
 * layers.rs MoE branch. For Qwen3-MoE: softmax gating over all experts,
 * top-k selection, renormalize top-k weights, per-expert SwiGLU FFN,
 * weighted sum, then add the shared expert (optionally sigmoid-gated).
 *
 * Expert weights are STACKED in ffn_gate_exps/ffn_up_exps/ffn_down_exps.
 * Expert i occupies rows [i*exp_i_size, (i+1)*exp_i_size) in gate/up and
 * [i*n_embd, (i+1)*n_embd) in down. We synthesize a per-expert OcWeightView
 * by slicing the stacked tensor's data pointer + per-expert row count.
 *
 * Each expert's down-projection output goes into s->shexp_out as a temp
 * (n_embd-sized), then is scaled by w and accumulated into s->expert_out.
 */
typedef struct {
    float       *gate;
    const float *up;
    bool         geglu;
} SwigluJob;

static void swiglu_slice(size_t begin, size_t end, size_t tid, void *ud)
{
    (void)tid;
    const SwigluJob *j = (const SwigluJob *)ud;
    if (j->geglu)
        oc_geglu_inplace_f32(j->gate + begin, j->up + begin, end - begin);
    else
        oc_swiglu_inplace_f32(j->gate + begin, j->up + begin, end - begin);
}

/* oc_swiglu_inplace_f32 split across the pool. Elementwise, so the result is
 * bit-identical to the serial call; it matters on MoE decode, where the
 * ~7k expf per layer (8 routed experts + shared, 768 wide) otherwise run on
 * the calling thread between two parallel matvecs. */
static void swiglu_parallel(float *gate, const float *up, size_t n)
{
    if (n < 2048) {
        oc_swiglu_inplace_f32(gate, up, n);
        return;
    }
    SwigluJob job = { gate, up, false };
    oc_parallel_for(n, swiglu_slice, &job);
}

/* Same for GeGLU (Gemma): the tanh inner loop is heavier than silu's, and
 * n_ff is large on dense models, so serial elementwise work between the
 * parallel fused gate/up matvec and the parallel down matvec serializes a
 * real slice of every layer on high thread counts. */
static void geglu_parallel(float *gate, const float *up, size_t n)
{
    if (n < 2048) {
        oc_geglu_inplace_f32(gate, up, n);
        return;
    }
    SwigluJob job = { gate, up, true };
    oc_parallel_for(n, swiglu_slice, &job);
}

/* ── qwen4exp phase profiler (OC_Q4E_PROF=1) ─────────────────────────
 * Coarse wall-clock split of one decode token. Accumulates across the
 * layer loop and prints one line per token from forward_qwen4exp. */
typedef struct {
    uint64_t embed, ple, hc, attn_rec, attn_full, moe, moe_hc, head, mtp;
    uint64_t moe_router, moe_fault, moe_gu, moe_sw, moe_down;
} Q4eProf;
static _Thread_local Q4eProf g_q4e_prof;
static _Thread_local int g_q4e_prof_on = -1;

static bool q4e_prof_on(void)
{
    if (g_q4e_prof_on < 0) {
        const char *v = getenv("OC_Q4E_PROF");
        g_q4e_prof_on = v != NULL && strcmp(v, "1") == 0;
    }
    return g_q4e_prof_on != 0;
}

static inline uint64_t q4e_now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static void forward_moe_ffn(OcLlamaSession *s, const OcLlamaLayer *L)
{
    const bool q4e_prof = q4e_prof_on();
    uint64_t q4e_t = q4e_prof ? q4e_now_ns() : 0;
    const OcLlamaConfig *c = &s->model->cfg;
    uint32_t n_exp = c->num_experts;
    uint32_t n_zero = c->zero_expert_count;
    uint32_t n_slots = n_exp + n_zero;
    uint32_t k = c->num_experts_per_tok;
    if (k > n_slots) k = n_slots;
    uint32_t i_size = c->expert_intermediate_size;
    if (i_size == 0) i_size = c->n_ff;
    uint32_t layer = moe_layer_index(s, L);
    uint32_t *sel = s->selected_experts;
    if (sel == NULL) { forward_dense_ffn(s, L); return; }

    bool predicted = false;
    if (s->prerouter && layer != UINT32_MAX &&
        oc_prerouter_has_prediction(s->prerouter, layer)) {
        if (oc_prerouter_consume(s->prerouter, layer, sel, k,
                                 s->router_logits) == OC_OK) {
            predicted = true;
        }
    }

    if (!predicted) {
        /* 1. Router logits: ffn_gate_inp @ normed → [n_slots]. */
        matvec(&L->ffn_gate_inp, s->normed, s->router_logits, s->dequant_temp);

        /* 2. Gating: softmax (Qwen3-MoE) or sigmoid (DeepSeek). */
        if (!c->expert_gating_sigmoid) {
            float mx = s->router_logits[0];
            for (uint32_t i = 1; i < n_slots; i++) {
                if (s->router_logits[i] > mx) mx = s->router_logits[i];
            }
            double sum = 0.0;
            for (uint32_t i = 0; i < n_slots; i++) {
                s->router_logits[i] = expf(s->router_logits[i] - mx);
                sum += (double)s->router_logits[i];
            }
            if (sum > 0.0) {
                float inv = (float)(1.0 / sum);
                for (uint32_t i = 0; i < n_slots; i++) s->router_logits[i] *= inv;
            }
        } else {
            for (uint32_t i = 0; i < n_slots; i++) {
                s->router_logits[i] = 1.0f / (1.0f + expf(-s->router_logits[i]));
            }
        }

        /* 3. Top-k selection by descending weight (partial selection sort). */
        for (uint32_t i = 0; i < n_slots; i++) sel[i] = i;
        /* exp_probs_b steers WHICH slots win top-k without changing how much
         * their output counts, so ranking uses logit + bias while the applied
         * gate below stays the unbiased probability. */
        for (uint32_t i = 0; i < k; i++) {
            uint32_t best = i;
            for (uint32_t j = i + 1; j < n_slots; j++) {
                float sj = s->router_logits[sel[j]];
                float sb = s->router_logits[sel[best]];
                if (L->exp_probs_b) {
                    sj += L->exp_probs_b[sel[j]];
                    sb += L->exp_probs_b[sel[best]];
                }
                if (sj > sb) best = j;
            }
            uint32_t tmp = sel[i]; sel[i] = sel[best]; sel[best] = tmp;
        }
    }

    if (q4e_prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.moe_router += t - q4e_t; q4e_t = t; }

    if (s->expert_stream && layer != UINT32_MAX)
        (void)oc_expert_stream_touch(s->expert_stream, layer, sel, k, false);
    if (q4e_prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.moe_fault += t - q4e_t; q4e_t = t; }

    /* OC_MOE_DUMP=<path>: append "pos layer sel..." per MoE routing — used
     * offline to measure expert-set overlap across tokens/layers. */
    if (getenv("OC_MOE_DUMP")) {
        static FILE *mdf = NULL;
        if (mdf == NULL) mdf = fopen(getenv("OC_MOE_DUMP"), "ab");
        if (mdf) {
            fprintf(mdf, "%lld %u", (long long)s->pos, layer);
            for (uint32_t i = 0; i < k; i++) fprintf(mdf, " %u", sel[i]);
            fputc('\n', mdf);
            fflush(mdf);
        }
    }

    /* 4. Renormalize top-k weights (norm_topk_prob).
     *
     * NOT for zero-expert models: their softmax already spans every slot and
     * routed mass summing to less than 1 is exactly how a token skips work.
     * Rescaling to 1 would force every token through a full-strength FFN. */
    double weight_norm = 1.0;
    if (n_zero == 0) {
        weight_norm = 0.0;
        for (uint32_t i = 0; i < k; i++)
            weight_norm += (double)s->router_logits[sel[i]];
        if (weight_norm <= 0.0) weight_norm = 1.0;
    }
    float routed_scale = c->expert_weights_scale;

    /* 5. Per-expert SwiGLU FFN, accumulated into s->expert_out (zeroed).
     *    Each expert's down output goes into s->shexp_out (temp, n_embd),
     *    then is scaled by w and added to s->expert_out. */
    memset(s->expert_out, 0, c->n_embd * sizeof(float));
    size_t gate_row_bytes = L->ffn_gate_exps.row_bytes;
    size_t up_row_bytes   = L->ffn_up_exps.row_bytes;
    size_t down_row_bytes = L->ffn_down_exps.row_bytes;

#if defined(OC_MOE_SERIAL)
    bool grouped = false;
#else
    bool grouped = s->expert_gate_all && s->expert_up_all &&
                   s->expert_down_all &&
                   L->ffn_gate_exps.qtype != OC_QUANT_F32 &&
                   L->ffn_up_exps.qtype != OC_QUANT_F32 &&
                   L->ffn_down_exps.qtype != OC_QUANT_F32;
#endif
    uint32_t n_routed = 0;
    for (uint32_t ei = 0; ei < k; ei++)
        if (sel[ei] < n_exp) n_routed++;

    /* A shared expert with the routed experts' shape and types rides along
     * in their fused calls: its gate/up rows join the gate/up region and its
     * down rows the down region, instead of three more small parallel
     * regions. Same kernels and the same single activation quantization, so
     * its output is bit-identical to the separate path below. LoRA adapters
     * hook the separate path, so they keep it. */
    const bool shexp_fused = L->expert_latent_dim == 0 &&
        grouped && n_routed > 0 && s->lora == NULL &&
        L->ffn_gate_shexp.data != NULL && L->ffn_up_shexp.data != NULL &&
        L->ffn_down_shexp.data != NULL &&
        c->shared_expert_intermediate_size == i_size &&
        L->ffn_gate_shexp.rows == i_size && L->ffn_up_shexp.rows == i_size &&
        L->ffn_gate_shexp.cols == c->n_embd && L->ffn_up_shexp.cols == c->n_embd &&
        L->ffn_down_shexp.rows == c->n_embd && L->ffn_down_shexp.cols == i_size &&
        L->ffn_gate_shexp.qtype == L->ffn_gate_exps.qtype &&
        L->ffn_up_shexp.qtype == L->ffn_up_exps.qtype &&
        L->ffn_down_shexp.qtype == L->ffn_down_exps.qtype &&
        L->ffn_gate_shexp.row_bytes == gate_row_bytes &&
        L->ffn_up_shexp.row_bytes == up_row_bytes &&
        L->ffn_down_shexp.row_bytes == down_row_bytes;
    const uint32_t n_mm = n_routed + (shexp_fused ? 1u : 0u);

    const bool latent_active = c->expert_latent_dim > 0 && layer < c->n_layer;
    if (latent_active) {
        float *weights = s->expert_down_all;
        for (uint32_t ei = 0; ei < k; ei++)
            weights[ei] = routed_scale *
                (float)(s->router_logits[sel[ei]] / weight_norm);
        OcError le = latent_moe_routed(c, L, s->normed, sel, weights, k,
            s->expert_out, s->expert_latent_input, s->expert_latent_sum,
            s->expert_latent_output, s->expert_gate, s->expert_up,
            s->dequant_temp);
        if (le != OC_OK) { exl3_compute_error = le; return; }
    } else if (L->exl3_gate) {
        /* Native per-expert EXL3: each projection is its own trellis matrix,
         * so instead of slicing stacked views the routed experts run through
         * the fused per-expert runner (one parallel region per phase). */
        if (n_routed > 0) {
            OcExl3Expert *ex = malloc((size_t)n_routed * sizeof(*ex));
            if (!ex) { exl3_compute_error = OC_ERR_OOM; return; }
            uint32_t routed = 0;
            for (uint32_t ei = 0; ei < k; ei++) {
                const uint32_t idx = sel[ei];
                if (idx >= n_exp) continue;
                ex[routed].gate = &L->exl3_gate[idx];
                ex[routed].up   = &L->exl3_up[idx];
                ex[routed].down = &L->exl3_down[idx];
                routed++;
            }
            OcError ee = oc_exl3_experts_gate_up(ex, routed, s->normed,
                c->n_embd, NULL, NULL, s->expert_gate_all, s->expert_up_all,
                i_size);
            if (ee == OC_OK) {
                swiglu_parallel(s->expert_gate_all, s->expert_up_all,
                                (size_t)routed * i_size);
                ee = oc_exl3_experts_down(ex, routed, s->expert_gate_all,
                                          i_size, NULL, NULL,
                                          s->expert_down_all, c->n_embd);
            }
            free(ex);
            if (ee != OC_OK) { exl3_compute_error = ee; return; }
            memset(s->expert_out, 0, c->n_embd * sizeof(float));
            routed = 0;
            for (uint32_t ei = 0; ei < k; ei++) {
                const uint32_t idx = sel[ei];
                const float w = routed_scale *
                    (float)(s->router_logits[idx] / weight_norm);
                if (idx < n_exp) {
                    const float *down = s->expert_down_all +
                        (size_t)routed * c->n_embd;
                    for (size_t i = 0; i < c->n_embd; i++)
                        s->expert_out[i] += w * down[i];
                    routed++;
                } else {
                    for (size_t i = 0; i < c->n_embd; i++)
                        s->expert_out[i] += w * s->normed[i];
                }
            }
        } else {
            memset(s->expert_out, 0, c->n_embd * sizeof(float));
        }
    } else if (grouped && n_routed > 0) {
        const size_t n_gate_up = (size_t)n_mm * 2;
        OcGgufQuantizationType gate_up_qtypes[n_gate_up];
        const uint8_t *gate_up_data[n_gate_up];
        size_t gate_up_rows[n_gate_up];
        size_t gate_up_strides[n_gate_up];
        float *gate_up_outputs[n_gate_up];
        OcGgufQuantizationType down_qtypes[n_mm];
        const uint8_t *down_data[n_mm];
        const float *down_inputs[n_mm];
        float *down_outputs[n_mm];
        size_t down_rows[n_mm];
        size_t down_strides[n_mm];

        uint32_t routed = 0;
        for (uint32_t ei = 0; ei < k; ei++) {
            const uint32_t idx = sel[ei];
            if (idx >= n_exp) continue;
            const size_t gate_slot = (size_t)routed * 2;
            gate_up_qtypes[gate_slot] = L->ffn_gate_exps.qtype;
            gate_up_qtypes[gate_slot + 1] = L->ffn_up_exps.qtype;
            gate_up_data[gate_slot] = L->ffn_gate_exps.data +
                (size_t)idx * i_size * gate_row_bytes;
            gate_up_data[gate_slot + 1] = L->ffn_up_exps.data +
                (size_t)idx * i_size * up_row_bytes;
            gate_up_rows[gate_slot] = i_size;
            gate_up_rows[gate_slot + 1] = i_size;
            gate_up_strides[gate_slot] = gate_row_bytes;
            gate_up_strides[gate_slot + 1] = up_row_bytes;
            gate_up_outputs[gate_slot] = s->expert_gate_all +
                (size_t)routed * i_size;
            gate_up_outputs[gate_slot + 1] = s->expert_up_all +
                (size_t)routed * i_size;
            routed++;
        }
        if (shexp_fused) {
            const size_t gs = (size_t)n_routed * 2;
            gate_up_qtypes[gs] = L->ffn_gate_shexp.qtype;
            gate_up_qtypes[gs + 1] = L->ffn_up_shexp.qtype;
            gate_up_data[gs] = L->ffn_gate_shexp.data;
            gate_up_data[gs + 1] = L->ffn_up_shexp.data;
            gate_up_rows[gs] = i_size;
            gate_up_rows[gs + 1] = i_size;
            gate_up_strides[gs] = gate_row_bytes;
            gate_up_strides[gs + 1] = up_row_bytes;
            gate_up_outputs[gs] = s->expert_gate_all + (size_t)n_routed * i_size;
            gate_up_outputs[gs + 1] = s->expert_up_all + (size_t)n_routed * i_size;
        }
        oc_matvec_quantized_fused(
            gate_up_qtypes, gate_up_data, gate_up_rows, c->n_embd,
            gate_up_strides, n_gate_up, s->normed, gate_up_outputs,
            s->dequant_temp);
        if (q4e_prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.moe_gu += t - q4e_t; q4e_t = t; }

        /* The n_mm gate/up outputs are contiguous, so one elementwise pass
         * covers them all. */
        swiglu_parallel(s->expert_gate_all, s->expert_up_all,
                        (size_t)n_mm * i_size);
        if (q4e_prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.moe_sw += t - q4e_t; q4e_t = t; }

        routed = 0;
        for (uint32_t ei = 0; ei < k; ei++) {
            const uint32_t idx = sel[ei];
            if (idx >= n_exp) continue;
            down_qtypes[routed] = L->ffn_down_exps.qtype;
            down_data[routed] = L->ffn_down_exps.data +
                (size_t)idx * c->n_embd * down_row_bytes;
            down_inputs[routed] = s->expert_gate_all +
                (size_t)routed * i_size;
            down_outputs[routed] = s->expert_down_all +
                (size_t)routed * c->n_embd;
            down_rows[routed] = c->n_embd;
            down_strides[routed] = down_row_bytes;
            routed++;
        }
        if (shexp_fused) {
            down_qtypes[n_routed] = L->ffn_down_shexp.qtype;
            down_data[n_routed] = L->ffn_down_shexp.data;
            down_inputs[n_routed] = s->expert_gate_all + (size_t)n_routed * i_size;
            down_outputs[n_routed] = s->expert_down_all +
                (size_t)n_routed * c->n_embd;
            down_rows[n_routed] = c->n_embd;
            down_strides[n_routed] = down_row_bytes;
        }
        oc_matvec_quantized_multi_input(
            down_qtypes, down_data, down_rows, i_size, down_strides,
            n_mm, down_inputs, down_outputs, s->dequant_temp);
        if (q4e_prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.moe_down += t - q4e_t; q4e_t = t; }

        routed = 0;
        for (uint32_t ei = 0; ei < k; ei++) {
            const uint32_t idx = sel[ei];
            const float w = routed_scale *
                (float)(s->router_logits[idx] / weight_norm);
            if (idx < n_exp) {
                const float *down = s->expert_down_all +
                    (size_t)routed * c->n_embd;
                for (size_t i = 0; i < c->n_embd; i++)
                    s->expert_out[i] += w * down[i];
                routed++;
            } else {
                /* Identity ("zero") expert: holds no weights and returns its
                 * input, gated like any other expert. Same contract as the
                 * batched path in prefill_moe_ffn(). */
                for (size_t i = 0; i < c->n_embd; i++)
                    s->expert_out[i] += w * s->normed[i];
            }
        }
    } else {
        for (uint32_t ei = 0; ei < k; ei++) {
            uint32_t idx = sel[ei];
            float w = routed_scale *
                (float)(s->router_logits[idx] / weight_norm);
            if (idx >= n_exp) {
                /* Identity ("zero") expert: passthrough, gated. */
                for (size_t i = 0; i < c->n_embd; i++)
                    s->expert_out[i] += w * s->normed[i];
                continue;
            }
            OcWeightView gate_v = L->ffn_gate_exps;
            gate_v.data += (size_t)idx * i_size * gate_row_bytes;
            gate_v.rows = i_size;
            OcWeightView up_v = L->ffn_up_exps;
            up_v.data += (size_t)idx * i_size * up_row_bytes;
            up_v.rows = i_size;
            OcWeightView down_v = L->ffn_down_exps;
            down_v.data += (size_t)idx * c->n_embd * down_row_bytes;
            down_v.rows = c->n_embd;
            matvec(&gate_v, s->normed, s->expert_gate, s->dequant_temp);
            matvec(&up_v, s->normed, s->expert_up, s->dequant_temp);
            oc_swiglu_inplace_f32(s->expert_gate, s->expert_up, i_size);
            matvec(&down_v, s->expert_gate, s->shexp_out, s->dequant_temp);
            for (size_t i = 0; i < c->n_embd; i++)
                s->expert_out[i] += w * s->shexp_out[i];
        }
    }

    /* 6. Shared expert (always active, added with weight 1.0). Optional
     *    sigmoid gate via ffn_gate_inp_shexp (Qwen2-MoE shared_expert_gate). */
    if (shexp_fused) {
        /* Computed alongside the routed experts above. */
        memcpy(s->shexp_out, s->expert_down_all + (size_t)n_routed * c->n_embd,
               c->n_embd * sizeof(float));
        if (L->ffn_gate_inp_shexp.data != NULL) {
            float gate_logit = 0.0f;
            matvec(&L->ffn_gate_inp_shexp, s->normed, &gate_logit, s->dequant_temp);
            float scale = 1.0f / (1.0f + expf(-gate_logit));
            for (size_t i = 0; i < c->n_embd; i++) s->shexp_out[i] *= scale;
        }
        for (size_t i = 0; i < c->n_embd; i++) s->expert_out[i] += s->shexp_out[i];
    } else if (L->ffn_gate_shexp.data != NULL && L->ffn_up_shexp.data != NULL &&
        L->ffn_down_shexp.data != NULL) {
        matvec(&L->ffn_gate_shexp, s->normed, s->shexp_gate, s->dequant_temp);
        matvec(&L->ffn_up_shexp,   s->normed, s->shexp_up,   s->dequant_temp);
        if (s->lora && layer != UINT32_MAX) {
            apply_lora_at(s, s->lora->shexp_gate_adapters, layer,
                          s->normed, s->shexp_gate);
            apply_lora_at(s, s->lora->shexp_up_adapters, layer,
                          s->normed, s->shexp_up);
        }
        const size_t shared_size = c->shared_expert_intermediate_size;
        oc_swiglu_inplace_f32(s->shexp_gate, s->shexp_up, shared_size);
        matvec(&L->ffn_down_shexp, s->shexp_gate, s->shexp_out, s->dequant_temp);
        if (s->lora && layer != UINT32_MAX)
            apply_lora_at(s, s->lora->shexp_down_adapters, layer,
                          s->shexp_gate, s->shexp_out);
        /* Optional sigmoid gate. */
        if (L->ffn_gate_inp_shexp.data != NULL) {
            float gate_logit = 0.0f;
            matvec(&L->ffn_gate_inp_shexp, s->normed, &gate_logit, s->dequant_temp);
            float scale = 1.0f / (1.0f + expf(-gate_logit));
            for (size_t i = 0; i < c->n_embd; i++) s->shexp_out[i] *= scale;
        }
        for (size_t i = 0; i < c->n_embd; i++) s->expert_out[i] += s->shexp_out[i];
    }

    if (s->prerouter && layer != UINT32_MAX)
        (void)oc_prerouter_commit(s->prerouter, layer, s->normed, sel, k);

    /* 7. Residual add: x += ffn_out. */
    for (size_t i = 0; i < c->n_embd; i++) s->x[i] += s->expert_out[i];
}

/* ─── DeepSeek MLA (Multi-head Latent Attention) forward ────────────────
 *
 * Port of oxidize-core inference/layers.rs::deepseek_mla_layer.
 *
 * Q path:  x → q_a_proj → q_a_norm → q_b_proj → split (q_nope | q_pe)
 * KV path: x → kv_a_proj_with_mqa → [kv_a_norm'd latent | k_pe]
 *          per-head: k_b_proj (k_nope), v_b_proj (v)
 * RoPE on q_pe and k_pe (decoupled), then standard attention.
 */
static void forward_mla_attention(OcLlamaSession *s, uint32_t layer)
{
    const OcLlamaConfig *c = &s->model->cfg;
    OcLlamaLayer *L = &s->model->layers[layer];
    uint32_t n_embd = c->n_embd;
    uint32_t n_head = c->n_head;
    uint32_t q_lora = c->mla_q_lora_dim;
    uint32_t kv_lora = c->mla_kv_lora_dim;
    uint32_t q_rope = c->mla_q_rope_dim;
    uint32_t k_nope_hd = c->mla_kv_nope_head_dim;
    uint32_t v_hd = c->mla_v_head_dim;
    uint32_t q_hd = c->head_dim;

    /* 1. Q down-projection: q_a_proj @ normed → c_q [q_lora] */
    matvec(&L->mla_q_a, s->normed, s->mla_c_q, s->dequant_temp);

    /* 2. RMSNorm c_q with q_a_norm. */
    oc_rms_norm_f32(s->mla_c_q, L->mla_q_a_norm, s->mla_c_q,
                    q_lora, c->rms_norm_eps);

    /* 3. Q up-projection: q_b_proj @ c_q → q_full [n_head * q_hd] */
    matvec(&L->mla_q_b, s->mla_c_q, s->mla_q_full, s->dequant_temp);

    /* 4. KV down-projection: kv_a_proj_with_mqa @ normed → kv_compressed */
    matvec(&L->mla_kv_a_mqa, s->normed, s->mla_kv_compressed, s->dequant_temp);

    /* 5. RMSNorm the kv_lora portion of kv_compressed. */
    oc_rms_norm_f32(s->mla_kv_compressed, L->mla_kv_a_norm,
                    s->mla_c_kv, kv_lora, c->rms_norm_eps);
    memcpy(s->mla_kv_compressed, s->mla_c_kv, kv_lora * sizeof(float));

    /* Resolve the deepseek_yarn split ONCE: how much of the correction rides
     * on cos/sin (rope_amp) versus the attention logits (attn_scale).
     * DeepSeek-V3 (mscale_all_dim 0) puts it on cos/sin; LongCat (both terms
     * 1) cancels the RoPE share to exactly 1.0 and puts it all on the
     * logits. Applying the standard YaRN mscale here as well would
     * double-count -- inflating the 64 rope dims against the 128 nope dims
     * AND scaling the logits. */
    float rope_amp = -1.0f;   /* < 0 = standard YaRN mscale */
    float attn_scale = 1.0f / sqrtf((float)q_hd);
    if (c->yarn_factor > 1.0f && c->yarn_mscale_all_dim > 0.0f) {
        oc_rope_deepseek_yarn_scales(c->yarn_factor, c->yarn_mscale,
                                      c->yarn_mscale_all_dim, q_hd,
                                      &rope_amp, &attn_scale);
    }

    /* 6. RoPE on k_pe (the trailing q_rope slots of kv_compressed).
     *
     * YaRN changes the ROTATION FREQUENCIES, not just an amplitude, so it is
     * still required here even for LongCat where the amplitude cancels to
     * 1.0 -- a 120x context extension without the frequency ramp would place
     * every position wrong. */
    float *k_pe = s->mla_kv_compressed + kv_lora;
    if (c->yarn_factor > 1.0f) {
        oc_apply_rope_yarn_scaled_f32(k_pe, k_pe, q_rope, q_rope, s->pos,
                                      c->rope_theta, c->yarn_factor,
                                      c->yarn_orig_ctx, rope_amp);
    } else {
        oc_apply_rope_f32(k_pe, k_pe, q_rope, q_rope, s->pos, c->rope_theta);
    }

    /* 7. Cache the LATENT, not the expanded per-head K/V.
     *
     * The obvious implementation decompresses c_kv into 64 heads of K and V
     * and caches those: 64 * 192 floats for K plus the same for V, i.e.
     * 7.5 MB per token on LongCat-2.0, which puts even an 8k context out of
     * reach. But every head's K and V are linear functions of the SAME 576
     * cached numbers, so storing [c_kv | k_pe] and folding the projections
     * into the query instead costs 576 floats per token per layer -- 21x
     * smaller -- and is also less arithmetic per step, because k_b and v_b
     * are then applied once per token rather than once per cached position.
     *
     *   score_t = q_nope . (k_b[h] @ c_kv_t) + q_pe . k_pe_t
     *           = (k_b[h]^T @ q_nope) . c_kv_t + q_pe . k_pe_t
     *   out     = v_b[h] @ (sum_t p_t * c_kv_t)
     *
     * so k_b is absorbed into the query up front and v_b is applied once to
     * the attention-weighted latent at the end. Both are exact -- this is a
     * re-association, not an approximation. */
    size_t kv_off = ((size_t)layer * c->n_ctx + (size_t)s->pos) * s->kv_row_floats;
    float *latent_row = s->kv_k + kv_off;
    memcpy(latent_row, s->mla_c_kv, kv_lora * sizeof(float));
    memcpy(latent_row + kv_lora, k_pe, q_rope * sizeof(float));

    /* 8. RoPE on q_pe (the trailing q_rope slots of each q head). Must match
     * the k_pe treatment above exactly, or Q and K rotate apart. */
    for (uint32_t h = 0; h < n_head; h++) {
        float *q_pe = s->mla_q_full + h * q_hd + k_nope_hd;
        if (c->yarn_factor > 1.0f) {
            oc_apply_rope_yarn_scaled_f32(q_pe, q_pe, q_rope, q_rope, s->pos,
                                          c->rope_theta, c->yarn_factor,
                                          c->yarn_orig_ctx, rope_amp);
        } else {
            oc_apply_rope_f32(q_pe, q_pe, q_rope, q_rope, s->pos, c->rope_theta);
        }
    }

    /* 9. Attention, scoring against the cached latent.
     *
     * The position loop is OUTER and the head loop INNER. That ordering is
     * the whole point: all 64 heads score against the SAME cached row, so a
     * head-outer loop re-reads the entire layer cache once per head. At an
     * 8k context that is 76 * 64 * 8192 * 2304 B = 92 GB of KV traffic per
     * token, five times the ~18.5 GB of weight traffic the model itself
     * moves. Read each row once and fan it out across heads instead: 1.4 GB.
     *
     * The cost is carrying per-head online-softmax state (running max, sum,
     * and a kv_lora accumulator) concurrently rather than one head at a
     * time -- 64 * 512 floats each for the absorbed queries and the
     * accumulators, 256 KB total. */
    const float scale = attn_scale;
    const size_t layer_base = (size_t)layer * c->n_ctx * s->kv_row_floats;
    const int64_t seq_len = s->pos + 1;

    /* Absorb k_b into every head's query up front: q_abs[h] = k_b[h]^T @ q_nope. */
    for (uint32_t h = 0; h < n_head; h++) {
        const float *q_nope = s->mla_q_full + (size_t)h * q_hd;
        OcWeightView k_b_h = L->mla_k_b;
        k_b_h.data = L->mla_k_b.data + (size_t)h * k_nope_hd * L->mla_k_b.row_bytes;
        k_b_h.rows = k_nope_hd;
        matvec_transpose_acc(&k_b_h, q_nope,
                             s->mla_q_absorbed + (size_t)h * kv_lora,
                             s->dequant_temp);
        s->mla_run_max[h] = -INFINITY;
        s->mla_run_sum[h] = 0.0f;
        float *ctx = s->mla_ctx_latent + (size_t)h * kv_lora;
        for (size_t i = 0; i < kv_lora; i++) ctx[i] = 0.0f;
    }

    for (int64_t t = 0; t < seq_len; t++) {
        const float *row = s->kv_k + layer_base + (size_t)t * s->kv_row_floats;
        const float *row_pe = row + kv_lora;
        for (uint32_t h = 0; h < n_head; h++) {
            const float *q_abs = s->mla_q_absorbed + (size_t)h * kv_lora;
            const float *q_pe  = s->mla_q_full + (size_t)h * q_hd + k_nope_hd;
            float dot = 0.0f;
            for (size_t i = 0; i < kv_lora; i++) dot += q_abs[i] * row[i];
            for (size_t i = 0; i < q_rope; i++) dot += q_pe[i] * row_pe[i];

            const float score = dot * scale;
            float *ctx = s->mla_ctx_latent + (size_t)h * kv_lora;
            const float run_max = s->mla_run_max[h];
            const float new_max = (score > run_max) ? score : run_max;
            const float exp_factor = expf(run_max - new_max);
            const float exp_score = expf(score - new_max);
            for (size_t i = 0; i < kv_lora; i++)
                ctx[i] = ctx[i] * exp_factor + exp_score * row[i];
            s->mla_run_sum[h] = s->mla_run_sum[h] * exp_factor + exp_score;
            s->mla_run_max[h] = new_max;
        }
    }

    /* out[h] = v_b[h] @ context_latent. Packed at v_hd, because o_proj takes
     * n_head * v_hd inputs -- writing at the Q stride would feed it every
     * head interleaved with dead floats. */
    for (uint32_t h = 0; h < n_head; h++) {
        float *ctx = s->mla_ctx_latent + (size_t)h * kv_lora;
        const float inv = (s->mla_run_sum[h] > 0.0f) ? 1.0f / s->mla_run_sum[h] : 0.0f;
        for (size_t i = 0; i < kv_lora; i++) ctx[i] *= inv;

        OcWeightView v_b_h = L->mla_v_b;
        v_b_h.data = L->mla_v_b.data + (size_t)h * v_hd * L->mla_v_b.row_bytes;
        v_b_h.rows = v_hd;
        matvec(&v_b_h, ctx, s->attn_out + (size_t)h * v_hd, s->dequant_temp);
    }

    /* 10. Output projection. */
    matvec(&L->attn_output, s->attn_out, s->normed, s->dequant_temp);
    oc_attn_add_f32(s->x, s->normed, n_embd);
}

static float qwen35_sigmoid(float value)
{
    if (value >= 0.0f) return 1.0f / (1.0f + expf(-value));
    const float exponential = expf(value);
    return exponential / (1.0f + exponential);
}

static OcError forward_qwen35_recurrent(OcLlamaSession *s, uint32_t layer)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const OcLlamaLayer *weights = &s->model->layers[layer];
    const size_t key_dim = (size_t)c->ssm_group_count * c->ssm_state_size;
    const size_t conv_dim = 2u * key_dim + c->ssm_inner_size;

    const OcWeightView *projections[] = {
        &weights->attn_qkv, &weights->attn_gate,
        &weights->ssm_beta, &weights->ssm_alpha,
    };
    float *outputs[] = {
        s->qwen35_qkv, s->qwen35_gate,
        s->qwen35_beta, s->qwen35_alpha,
    };
    if (weights->attn_qkv.qtype != OC_QUANT_F32 &&
        weights->attn_gate.qtype != OC_QUANT_F32 &&
        weights->ssm_beta.qtype != OC_QUANT_F32 &&
        weights->ssm_alpha.qtype != OC_QUANT_F32) {
        OcGgufQuantizationType qtypes[4];
        const uint8_t *data[4];
        size_t rows[4];
        size_t row_bytes[4];
        for (size_t i = 0; i < 4; i++) {
            qtypes[i] = projections[i]->qtype;
            data[i] = projections[i]->data;
            rows[i] = projections[i]->rows;
            row_bytes[i] = projections[i]->row_bytes;
        }
        oc_matvec_quantized_fused(qtypes, data, rows, c->n_embd,
                                  row_bytes, 4, s->normed, outputs,
                                  s->dequant_temp);
    } else {
        for (size_t i = 0; i < 4; i++)
            matvec(projections[i], s->normed, outputs[i], s->dequant_temp);
    }
    if (s->lora) {
        apply_lora_at(s, s->lora->ssm_qkv_adapters, layer, s->normed, s->qwen35_qkv);
        apply_lora_at(s, s->lora->ssm_gate_adapters, layer, s->normed, s->qwen35_gate);
        apply_lora_at(s, s->lora->ssm_beta_adapters, layer, s->normed, s->qwen35_beta);
        apply_lora_at(s, s->lora->ssm_alpha_adapters, layer, s->normed, s->qwen35_alpha);
    }

    OcQwen35DeltaParams params = {
        .conv_weight = (const float *)weights->ssm_conv1d.data,
        .conv_weight_len = weights->ssm_conv1d.rows *
                           weights->ssm_conv1d.cols,
        .ssm_a = (const float *)weights->ssm_a.data,
        .ssm_a_len = weights->ssm_a.rows * weights->ssm_a.cols,
        .dt_bias = (const float *)weights->ssm_dt_bias.data,
        .dt_bias_len = weights->ssm_dt_bias.rows * weights->ssm_dt_bias.cols,
        .norm_weight = (const float *)weights->ssm_norm.data,
        .norm_weight_len = weights->ssm_norm.rows * weights->ssm_norm.cols,
        .norm_eps = c->rms_norm_eps,
        /* qwen4exp gates the normalized delta output with sigmoid; Qwen3.5
         * keeps the SiLU it was written with. */
        .sigmoid_gate = c->is_qwen4exp,
    };
    OcQwen35DeltaInput input = {
        .qkv = s->qwen35_qkv,
        .qkv_len = conv_dim,
        .gate = s->qwen35_gate,
        .gate_len = c->ssm_inner_size,
        .beta = s->qwen35_beta,
        .beta_len = c->ssm_value_heads,
        .alpha = s->qwen35_alpha,
        .alpha_len = c->ssm_value_heads,
    };
    OcError error = oc_qwen35_delta_single_token_step(
        &s->qwen35_delta[layer], &params, &input,
        s->qwen35_conv_output, conv_dim,
        s->qwen35_delta_output, c->ssm_inner_size);
    if (error != OC_OK) return error;
    matvec(&weights->ssm_out, s->qwen35_delta_output, s->normed,
           s->dequant_temp);
    if (s->lora)
        apply_lora_at(s, s->lora->ssm_out_adapters, layer,
                      s->qwen35_delta_output, s->normed);
    oc_attn_add_f32(s->x, s->normed, c->n_embd);
    return OC_OK;
}

static void forward_qwen35_full_attention_w(OcLlamaSession *s,
                                            OcLlamaLayer *weights,
                                            uint32_t attn_layer,
                                            int64_t rope_pos)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const size_t head_dim = weights->head_dim;
    const size_t kv_dim = (size_t)weights->n_head_kv * head_dim;

    if (weights->attn_q.qtype != OC_QUANT_F32 &&
        weights->attn_k.qtype != OC_QUANT_F32 &&
        weights->attn_v.qtype != OC_QUANT_F32) {
        OcGgufQuantizationType qtypes[3] = {
            weights->attn_q.qtype, weights->attn_k.qtype, weights->attn_v.qtype,
        };
        const uint8_t *data[3] = {
            weights->attn_q.data, weights->attn_k.data, weights->attn_v.data,
        };
        size_t rows[3] = {
            weights->attn_q.rows, weights->attn_k.rows, weights->attn_v.rows,
        };
        size_t row_bytes[3] = {
            weights->attn_q.row_bytes, weights->attn_k.row_bytes,
            weights->attn_v.row_bytes,
        };
        float *outputs[3] = { s->qwen35_qkv, s->k, s->v };
        oc_matvec_quantized_fused(qtypes, data, rows, c->n_embd,
                                  row_bytes, 3, s->normed, outputs,
                                  s->dequant_temp);
    } else {
        matvec(&weights->attn_q, s->normed, s->qwen35_qkv, s->dequant_temp);
        matvec(&weights->attn_k, s->normed, s->k, s->dequant_temp);
        matvec(&weights->attn_v, s->normed, s->v, s->dequant_temp);
    }
    if (s->lora) {
        uint32_t lidx = moe_layer_index(s, weights);
        if (lidx != UINT32_MAX) {
            apply_lora_at(s, s->lora->q_adapters, lidx, s->normed, s->qwen35_qkv);
            apply_lora_at(s, s->lora->k_adapters, lidx, s->normed, s->k);
            apply_lora_at(s, s->lora->v_adapters, lidx, s->normed, s->v);
        }
    }
    /* Same position-table fast path as forward_layer's RoPE: with YaRN off
     * the scaled helper is exactly oc_apply_rope_f32, so one trig row serves
     * every head. */
    const uint32_t rope_len = weights->rope_dim > head_dim
        ? head_dim : weights->rope_dim;
    const float *rs = NULL;
    const float *rc =
        (c->yarn_factor > 1.0f && c->yarn_orig_ctx > 0)
            ? NULL
            : rope_row(s, weights->rope_theta, rope_len, rope_pos, &rs);
    const uint32_t rhalf = rope_len / 2u;
    for (uint32_t head = 0; head < c->n_head; head++) {
        const float *packed = s->qwen35_qkv + 2u * head * head_dim;
        memcpy(s->q + (size_t)head * head_dim, packed,
               head_dim * sizeof(float));
        memcpy(s->qwen35_gate + (size_t)head * head_dim, packed + head_dim,
               head_dim * sizeof(float));
        oc_rms_norm_f32(s->q + (size_t)head * head_dim,
                        weights->attn_q_norm, s->qwen35_conv_output,
                        head_dim, c->rms_norm_eps);
        memcpy(s->q + (size_t)head * head_dim, s->qwen35_conv_output,
               head_dim * sizeof(float));
        /* YaRN when the GGUF asks for it. qwen35 ships
         * rope.scaling.type=yarn (factor 4, original_context 262144) and this
         * path used to call the unscaled RoPE, silently ignoring cfg's
         * yarn_factor -- fine at short positions, wrong past orig_ctx.
         * attn_factor -1 selects the standard mscale = 1 + 0.1*ln(factor),
         * matching llama.cpp's rope_yarn() with its default attn_factor 1.0.
         * The helper falls back to plain RoPE when yarn_factor <= 1. */
        if (rc != NULL) {
            /* IMROPE (qwen4exp) rotates adjacent pairs; the split-half
             * convention is for Qwen3.5. */
            if (c->rope_norm_pairs)
                rope_apply_interleaved(s->q + (size_t)head * head_dim,
                                       rhalf, rc, rs);
            else
                rope_apply_pairs(s->q + (size_t)head * head_dim,
                                 rhalf, rc, rs);
        } else
            oc_apply_rope_yarn_scaled_f32(s->q + (size_t)head * head_dim,
                          s->q + (size_t)head * head_dim, head_dim,
                          weights->rope_dim, rope_pos, weights->rope_theta,
                          c->yarn_factor, c->yarn_orig_ctx, -1.0f);
    }
    for (uint32_t head = 0; head < weights->n_head_kv; head++) {
        oc_rms_norm_f32(s->k + (size_t)head * head_dim,
                        weights->attn_k_norm, s->qwen35_conv_output,
                        head_dim, c->rms_norm_eps);
        memcpy(s->k + (size_t)head * head_dim, s->qwen35_conv_output,
               head_dim * sizeof(float));
        if (rc != NULL) {
            if (c->rope_norm_pairs)
                rope_apply_interleaved(s->k + (size_t)head * head_dim,
                                       rhalf, rc, rs);
            else
                rope_apply_pairs(s->k + (size_t)head * head_dim,
                                 rhalf, rc, rs);
        }
        else
            oc_apply_rope_yarn_scaled_f32(s->k + (size_t)head * head_dim,
                          s->k + (size_t)head * head_dim, head_dim,
                          weights->rope_dim, rope_pos, weights->rope_theta,
                          c->yarn_factor, c->yarn_orig_ctx, -1.0f);
    }

    (void)kv_dim;
    kv_store_pos(s, weights->kv_cache_index, s->pos, s->k, s->v,
                 s->dequant_temp);

    (void)attention_decode_layer(s, attn_layer);
    for (uint32_t head = 0; head < c->n_head; head++) {
        float *head_output = s->attn_out + (size_t)head * head_dim;
        const float *gate = s->qwen35_gate + (size_t)head * head_dim;
        for (size_t i = 0; i < head_dim; i++)
            head_output[i] *= qwen35_sigmoid(gate[i]);
    }
    matvec(&weights->attn_output, s->attn_out, s->normed,
           s->dequant_temp);
    if (s->lora) {
        uint32_t lidx = moe_layer_index(s, weights);
        if (lidx != UINT32_MAX)
            apply_lora_at(s, s->lora->o_adapters, lidx, s->attn_out, s->normed);
    }
    oc_attn_add_f32(s->x, s->normed, c->n_embd);
}

static void forward_qwen35_full_attention(OcLlamaSession *s, uint32_t layer)
{
    forward_qwen35_full_attention_w(s, &s->model->layers[layer], layer,
                                    s->pos);
}

/* K2-Horizon attention projections for one token: Q, K, the output gate and
 * (on the leading dense blocks) V share one normed input, so they go through
 * one fused call — a single activation quantization and a single parallel
 * region when the qtypes line up. MoVA layers then build V from the routed
 * value experts. */
static void k2_project_attn(OcLlamaSession *s, const OcLlamaLayer *L)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const OcWeightView *views[4];
    float *outs[4];
    size_t n = 0;
    views[n] = &L->attn_q; outs[n++] = s->q;
    views[n] = &L->attn_k; outs[n++] = s->k;
    if (L->attn_gate.data != NULL && s->muse_gate != NULL) {
        views[n] = &L->attn_gate; outs[n++] = s->muse_gate;
    }
    const bool mova = L->attn_v_exps.data != NULL && s->mova_probs != NULL;
    if (!mova) { views[n] = &L->attn_v; outs[n++] = s->v; }

    bool fused = true;
    for (size_t i = 0; i < n; i++)
        if (views[i]->qtype == OC_QUANT_F32) fused = false;
    if (fused) {
        /* Group by qtype: the fused kernel shares one activation
         * quantization only across matrices of the same type (the dense
         * blocks' attn_v is Q4_K next to IQ3_S Q/K/gate). */
        bool done[4] = { false, false, false, false };
        for (size_t i = 0; i < n; i++) {
            if (done[i]) continue;
            OcGgufQuantizationType qt[4];
            const uint8_t *data[4];
            size_t rows[4], rb[4];
            float *grp_outs[4];
            size_t g = 0;
            for (size_t j = i; j < n; j++) {
                if (done[j] || views[j]->qtype != views[i]->qtype) continue;
                qt[g] = views[j]->qtype;
                data[g] = views[j]->data;
                rows[g] = views[j]->rows;
                rb[g] = views[j]->row_bytes;
                grp_outs[g++] = outs[j];
                done[j] = true;
            }
            oc_matvec_quantized_fused(qt, data, rows, c->n_embd, rb, g,
                                      s->normed, grp_outs, s->dequant_temp);
        }
    } else {
        for (size_t i = 0; i < n; i++)
            matvec(views[i], s->normed, outs[i], s->dequant_temp);
    }
    if (mova)
        oc_k2_mova_value(c, L, s->normed, s->v, s->mova_probs, s->mova_sel,
                         s->mova_w, s->mova_out_all, s->dequant_temp);
}

static OcError forward_layer(OcLlamaSession *s, uint32_t layer)
{
    const OcLlamaConfig *c = &s->model->cfg;
    OcLlamaLayer *L = &s->model->layers[layer];
    /* Per-layer geometry (see attention_head). */
    size_t hd = L->head_dim ? (size_t)L->head_dim : (size_t)c->head_dim;
    const uint32_t n_kv = L->n_head_kv ? L->n_head_kv : c->n_head_kv;
    const uint32_t rope_dim = L->head_dim ? L->rope_dim : c->rope_dim;
    const float rope_theta = L->head_dim ? L->rope_theta : c->rope_theta;

    /* Pre-attention RMSNorm (+ Gemma scaling).
     * Gemma 4 folds its sqrt(n_embd) factor into the embedding instead (see
     * embed_token), so norm_scale must not be applied again per layer. */
    model_rms_norm(c, s->x, L->attn_norm, s->normed);
    if (!c->uses_gemma4 && c->norm_scale != 1.0f) {
        for (size_t i = 0; i < c->n_embd; i++) s->normed[i] *= c->norm_scale;
    }

    if (c->is_qwen35 && L->kind == OC_LLAMA_LAYER_QWEN35_RECURRENT) {
        OcError error = forward_qwen35_recurrent(s, layer);
        if (error != OC_OK) return error;
    } else if (c->is_qwen35) {
        forward_qwen35_full_attention(s, layer);
    } else if (c->uses_mla && L->mla_kv_a_mqa.data != NULL) {
        forward_mla_attention(s, layer);
    } else {
        /* Q/K/V projections, plus the optional projection biases that
         * Qwen2-family models carry. The bias is added before RoPE, as in
         * llama.cpp's build_qkv / HF's q_proj(x) + b_q. */
        if (c->is_k2) {
            k2_project_attn(s, L);
        } else {
            /* Q/K/V (and Muse Glimmer's attention gate) all read the same
             * normed input and usually share a quant type, so one fused
             * call quantizes the activation once and opens one parallel
             * region instead of three or four. Mixed or F32 types fall
             * back to per-tensor calls inside the fused dispatcher. */
            const bool has_gate =
                c->attn_out_gate && L->attn_gate.data != NULL;
            const bool fusable =
                !L->attn_q.exl3 && !L->attn_k.exl3 && !L->attn_v.exl3 &&
                L->attn_q.qtype != OC_QUANT_F32 &&
                L->attn_k.qtype != OC_QUANT_F32 &&
                L->attn_v.qtype != OC_QUANT_F32 &&
                (!has_gate || L->attn_gate.qtype != OC_QUANT_F32);
            if (fusable) {
                const OcGgufQuantizationType qts[4] = {
                    L->attn_q.qtype, L->attn_k.qtype, L->attn_v.qtype,
                    L->attn_gate.qtype };
                const uint8_t *d[4] = {
                    L->attn_q.data, L->attn_k.data, L->attn_v.data,
                    L->attn_gate.data };
                const size_t rws[4] = {
                    L->attn_q.rows, L->attn_k.rows, L->attn_v.rows,
                    L->attn_gate.rows };
                const size_t rbs[4] = {
                    L->attn_q.row_bytes, L->attn_k.row_bytes,
                    L->attn_v.row_bytes, L->attn_gate.row_bytes };
                float *oo[4] = { s->q, s->k, s->v, s->muse_gate };
                oc_matvec_quantized_fused(qts, d, rws, c->n_embd, rbs,
                                          has_gate ? 4u : 3u, s->normed,
                                          oo, s->dequant_temp);
            } else if (!L->attn_q.exl3 && !L->attn_k.exl3 &&
                       !L->attn_v.exl3 &&
                       (!has_gate || !L->attn_gate.exl3) &&
                       L->attn_q.qtype == OC_QUANT_F32 &&
                       L->attn_k.qtype == OC_QUANT_F32 &&
                       L->attn_v.qtype == OC_QUANT_F32 &&
                       (!has_gate || L->attn_gate.qtype == OC_QUANT_F32)) {
                /* All-F32 projections: same single-region idea, no
                 * activation quantization involved. */
                const float *d[4] = {
                    (const float *)L->attn_q.data,
                    (const float *)L->attn_k.data,
                    (const float *)L->attn_v.data,
                    (const float *)L->attn_gate.data };
                const size_t rws[4] = {
                    L->attn_q.rows, L->attn_k.rows, L->attn_v.rows,
                    L->attn_gate.rows };
                float *oo[4] = { s->q, s->k, s->v, s->muse_gate };
                oc_matvec_f32_multi(d, rws, c->n_embd, has_gate ? 4u : 3u,
                                    s->normed, oo);
            } else {
                matvec(&L->attn_q, s->normed, s->q, s->dequant_temp);
                matvec(&L->attn_k, s->normed, s->k, s->dequant_temp);
                matvec(&L->attn_v, s->normed, s->v, s->dequant_temp);
                if (has_gate)
                    matvec(&L->attn_gate, s->normed, s->muse_gate,
                           s->dequant_temp);
            }
        }
        if (s->lora) {
            apply_lora_at(s, s->lora->q_adapters, layer, s->normed, s->q);
            apply_lora_at(s, s->lora->k_adapters, layer, s->normed, s->k);
            apply_lora_at(s, s->lora->v_adapters, layer, s->normed, s->v);
        }
        if (L->attn_q_bias != NULL) {
            size_t nq = (size_t)c->n_head * hd;
            for (size_t i = 0; i < nq; i++) s->q[i] += L->attn_q_bias[i];
        }
        if (L->attn_k_bias != NULL) {
            for (size_t i = 0; i < s->kv_row_floats; i++)
                s->k[i] += L->attn_k_bias[i];
        }
        if (L->attn_v_bias != NULL) {
            for (size_t i = 0; i < s->kv_row_floats; i++)
                s->v[i] += L->attn_v_bias[i];
        }

        /* Gemma Q/K RMSNorm: applied per head, after projection and BEFORE
         * RoPE. The norm weight is the layer's own head_dim long. */
        if (L->attn_q_norm != NULL) {
            for (uint32_t h = 0; h < c->n_head; h++) {
                oc_rms_norm_f32(s->q + h * hd, L->attn_q_norm,
                                s->dequant_temp, hd, c->rms_norm_eps);
                memcpy(s->q + h * hd, s->dequant_temp, hd * sizeof(float));
            }
        }
        if (L->attn_k_norm != NULL) {
            for (uint32_t h = 0; h < n_kv; h++) {
                oc_rms_norm_f32(s->k + h * hd, L->attn_k_norm,
                                s->dequant_temp, hd, c->rms_norm_eps);
                memcpy(s->k + h * hd, s->dequant_temp, hd * sizeof(float));
            }
        }

        /* Gemma 4 RMS-normalizes V too, with no weight — a plain
         * normalization applied per KV head, before the cache write. V never
         * gets RoPE, so this is the last thing that touches it. */
        if (c->v_rms_norm) {
            for (uint32_t h = 0; h < n_kv; h++) {
                float *vh = s->v + (size_t)h * hd;
                double ss = 0.0;
                for (size_t i = 0; i < hd; i++) ss += (double)vh[i] * vh[i];
                const float inv =
                    1.0f / sqrtf((float)(ss / (double)hd) + c->rms_norm_eps);
                for (size_t i = 0; i < hd; i++) vh[i] *= inv;
            }
        }

        /* RoPE on Q (per head) and K (per kv head). YaRN when configured.
         * rope_dim/rope_theta are the layer's: Gemma 4 rotates 256 dims at
         * base 1e4 on sliding layers and 512 at 1e6 on global ones. */
        /* Compressed path stores pre-RoPE K/V; the facade owns RoPE. */
        if (use_compressed_attn(s, layer)) {
            OcError se = store_compressed_token(s, layer, n_kv, hd, s->k, s->v,
                                                (size_t)s->pos);
            if (se != OC_OK) {
                rewind_compressed_to(s, (size_t)s->pos);
                return se;
            }
        } else if (L->use_rope && c->is_k2) {
            /* NEOX over rope_dim from the per-position double-precision
             * table built in oc_llama_forward. */
            for (uint32_t h = 0; h < c->n_head; h++)
                oc_k2_rope_apply(s->q + h * hd, rope_dim, s->rope_cos,
                                 s->rope_sin);
            for (uint32_t h = 0; h < n_kv; h++)
                oc_k2_rope_apply(s->k + h * hd, rope_dim, s->rope_cos,
                                 s->rope_sin);
        } else if (L->use_rope) {
        /* The (cos,sin) ladder depends only on (rope_dim, theta, pos) — pay
         * the trig once per position and rotate every head from the cached
         * row. YaRN and OOM keep the per-head scalar trig path. */
        const uint32_t rope_len = rope_dim > hd ? hd : rope_dim;
        const float *rs = NULL;
        const float *rc = (c->yarn_factor > 0.0f)
            ? NULL
            : rope_row(s, rope_theta, rope_len, s->pos, &rs);
        const uint32_t rhalf = rope_len / 2u;
        for (uint32_t h = 0; h < c->n_head; h++) {
            float *qh = s->q + h * hd;
            if (rc != NULL) {
                if (c->rope_norm_pairs)
                    rope_apply_interleaved(qh, rhalf, rc, rs);
                else
                    rope_apply_pairs(qh, rhalf, rc, rs);
            } else if (c->yarn_factor > 0.0f) {
                oc_apply_rope_yarn_f32(qh, qh, hd, rope_dim, s->pos,
                                       rope_theta, c->yarn_factor,
                                       c->yarn_orig_ctx);
            } else if (c->rope_norm_pairs) {
                oc_apply_rope_norm_f32(qh, qh, hd, rope_dim, s->pos,
                                       rope_theta);
            } else {
                oc_apply_rope_f32(qh, qh, hd, rope_dim, s->pos, rope_theta);
            }
        }
        for (uint32_t h = 0; h < n_kv; h++) {
            float *kh = s->k + h * hd;
            if (rc != NULL) {
                if (c->rope_norm_pairs)
                    rope_apply_interleaved(kh, rhalf, rc, rs);
                else
                    rope_apply_pairs(kh, rhalf, rc, rs);
            } else if (c->yarn_factor > 0.0f) {
                oc_apply_rope_yarn_f32(kh, kh, hd, rope_dim, s->pos,
                                       rope_theta, c->yarn_factor,
                                       c->yarn_orig_ctx);
            } else if (c->rope_norm_pairs) {
                oc_apply_rope_norm_f32(kh, kh, hd, rope_dim, s->pos,
                                       rope_theta);
            } else {
                oc_apply_rope_f32(kh, kh, hd, rope_dim, s->pos, rope_theta);
            }
        }
        }

        /* KV cache write at position `pos`. */
        if (!use_compressed_attn(s, layer))
            kv_store_pos(s, layer, s->pos, s->k, s->v, s->dequant_temp);

        /* Attention: KV streamed once per GQA group. */
        {
            OcError ae = attention_decode_layer(s, layer);
            if (ae != OC_OK) return ae;
        }

        /* Attention output gate: out *= sigmoid(gate), elementwise over the
         * whole n_head*head_dim vector, before the output projection. */
        if (c->attn_out_gate && L->attn_gate.data != NULL) {
            const size_t nq = (size_t)c->n_head * hd;
            if (c->attn_gate_kind == OC_ATTN_GATE_SOFTPLUS_LN2) {
                /* Already applied per head by attention_decode_layer. */
                (void)nq;
            } else {
                for (size_t i = 0; i < nq; i++)
                    s->attn_out[i] *= qwen35_sigmoid(s->muse_gate[i]);
            }
        }

        /* Output projection. */
        matvec(&L->attn_output, s->attn_out, s->normed, s->dequant_temp);
        if (s->lora)
            apply_lora_at(s, s->lora->o_adapters, layer, s->attn_out, s->normed);
        /* Gemma "sandwich" norm: the attention branch output is normed again
         * before it rejoins the residual stream (HF post_attention_layernorm
         * on the branch, not on the input). Skipped when the tensor is absent,
         * which is every non-Gemma model. */
        if (L->post_attention_norm != NULL) {
            oc_rms_norm_f32(s->normed, L->post_attention_norm,
                            s->attn_out, c->n_embd, post_norm_eps(c));
            memcpy(s->normed, s->attn_out, c->n_embd * sizeof(float));
        }
        oc_attn_add_f32(s->x, s->normed, c->n_embd);
    }

    /* Pre-FFN RMSNorm (+ Gemma scaling; see the pre-attention norm above). */
    const float *ffn_norm = c->is_qwen35 ? L->post_attention_norm : L->ffn_norm;
    model_rms_norm(c, s->x, ffn_norm, s->normed);
    if (!c->uses_gemma4 && c->norm_scale != 1.0f) {
        for (size_t i = 0; i < c->n_embd; i++) s->normed[i] *= c->norm_scale;
    }

    /* FFN branch: MoE when the layer has a router, dense otherwise. */
    if (c->num_experts > 0 && L->ffn_gate_inp.data != NULL &&
        L->ffn_gate_exps.data != NULL) {
        forward_moe_ffn(s, L);
    } else {
        forward_dense_ffn(s, L);
    }

    /* Gemma 4 per-layer output scale. It multiplies the layer's whole output
     * — the running residual stream after the FFN residual add — not just one
     * branch. (llama.cpp gemma4.cpp: `cur = ggml_mul(cur, out_scale)` right
     * before `inpL = cur`.) 1.0 when the tensor is absent. */
    /* 0 means "unset", not "scale by zero". resolve_weights() seeds this to
     * 1.0, but a hand-built OcLlamaModel (tests, embedders) is typically
     * memset to zero, and treating that as a real scale silently zeroes the
     * whole residual stream — all-zero logits with no error anywhere. */
    if (L->layer_output_scale != 0.0f && L->layer_output_scale != 1.0f) {
        const float os = L->layer_output_scale;
        for (size_t i = 0; i < c->n_embd; i++) s->x[i] *= os;
    }
    return OC_OK;
}

/* ─── qwen4exp ─────────────────────────────────────────────────────────
 *
 * Qwen3.8-Flash-Next (CYBER-FROST-3.8): a qwen35-style hybrid of gated
 * delta-net and periodic full attention, wrapped in DeepSeek-V4-style
 * hyper-connections: the residual is hc_mult (4) streams of n_embd, and
 * every sublayer is bracketed by a learned mix (hc_*_norm/down/up) and a
 * gated combine (hc_*_inject). PLE n-gram hash embeddings inject into the
 * residual at cfg.ple_layer, and a QSA sparse indexer selects the KV cells
 * each full-attention layer reads — the dense path is exact while fewer
 * than indexer_top_k positions exist, which is what this implementation
 * runs. Reference: llama.cpp src/models/qwen4exp.cpp. */

/* Per-stream RMSNorm + folded gamma: xn[c*D + e] =
 * rmsnorm(res[c])[e] * gamma[c*D + e]. The GGUF gammas already carry the
 * converter's (1 + w) fold. */
static void q4e_norm_streams(const OcLlamaConfig *c, const float *res,
                             const float *gamma, float *xn)
{
    const size_t D = c->n_embd;
    const uint32_t H = c->hc_mult;
    float inv[8];   /* hc_mult <= 8 is asserted at load */
    for (uint32_t cc = 0; cc < H; cc++) {
        const float *rc = res + (size_t)cc * D;
        double ss = 0.0;
        for (size_t e = 0; e < D; e++) ss += (double)rc[e] * rc[e];
        inv[cc] = 1.0f / sqrtf((float)(ss / (double)D) + c->rms_norm_eps);
    }
    for (uint32_t cc = 0; cc < H; cc++) {
        const float *rc = res + (size_t)cc * D;
        const float *g = gamma + (size_t)cc * D;
        float *xo = xn + (size_t)cc * D;
        for (size_t e = 0; e < D; e++) xo[e] = rc[e] * inv[cc] * g[e];
    }
}

/* hc_mix: fold the hc_mult-wide residual into the n_embd block input.
 * xn = norm(res); lo = silu(W_down·xn / hc); gate = W_up·lo;
 * out[e] = (1/hc) Σ_c xn[c][e]·sigmoid(gate[c][e]).
 * When inject_w is present, inject_out gets W_inject·xn for hc_combine. */
typedef struct {
    const float *xn, *gate;
    float *out;
    uint32_t hc;
    size_t d;
    float inv_h;
} HcFoldJob;

/* out[e] = (1/H) * sum_c xn[c][e] * sigmoid(gate[c][e]) */
static void hc_fold_slice(size_t begin, size_t end, size_t tid, void *ud)
{
    (void)tid;
    const HcFoldJob *j = (const HcFoldJob *)ud;
    for (size_t e = begin; e < end; e++) {
        float acc = 0.0f;
        for (uint32_t cc = 0; cc < j->hc; cc++)
            acc += j->xn[(size_t)cc * j->d + e] *
                   qwen35_sigmoid(j->gate[(size_t)cc * j->d + e]);
        j->out[e] = acc * j->inv_h;
    }
}

static void q4e_hc_mix_row(OcLlamaSession *s, const float *resid,
                           const float *norm_w, const OcWeightView *down,
                           const OcWeightView *up,
                           const OcWeightView *inject_w, float *inject_out,
                           float *out)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const size_t D = c->n_embd;
    const uint32_t H = c->hc_mult;
    const float inv_h = 1.0f / (float)H;

    q4e_norm_streams(c, resid, norm_w, s->hc_xn);
    matvec(down, s->hc_xn, s->hc_lo, s->dequant_temp);
    for (uint32_t i = 0; i < c->hc_low_rank; i++) {
        const float lo = s->hc_lo[i] * inv_h;
        s->hc_lo[i] = lo * qwen35_sigmoid(lo);          /* silu */
    }
    matvec(up, s->hc_lo, s->hc_gate, s->dequant_temp);
    /* The sigmoid-weighted stream mean is H*D scalar expf on the caller
     * thread, twice per layer; split it across the pool like the matvecs. */
    HcFoldJob fold = { s->hc_xn, s->hc_gate, out, H, D, inv_h };
    oc_parallel_for(D, hc_fold_slice, &fold);
    if (inject_out != NULL) {
        if (inject_w != NULL && inject_w->data != NULL)
            matvec(inject_w, s->hc_xn, inject_out, s->dequant_temp);
        else
            memset(inject_out, 0, H * sizeof(float));
    }
}

static void q4e_hc_mix(OcLlamaSession *s, const float *norm_w,
                       const OcWeightView *down, const OcWeightView *up,
                       const OcWeightView *inject_w, float *inject_out,
                       float *out)
{
    q4e_hc_mix_row(s, s->hc_resid, norm_w, down, up, inject_w, inject_out,
                   out);
}

/* hc_combine: res[c][e] += block[e] * (2·sigmoid(inject[c]/hc)). */
static void q4e_hc_combine_row(const OcLlamaConfig *c, float *resid,
                               const float *block, const float *inject)
{
    const size_t D = c->n_embd;
    const uint32_t H = c->hc_mult;
    for (uint32_t cc = 0; cc < H; cc++) {
        const float w = 2.0f * qwen35_sigmoid(inject[cc] / (float)H);
        float *rc = resid + (size_t)cc * D;
        for (size_t e = 0; e < D; e++) rc[e] += block[e] * w;
    }
}

static void q4e_hc_combine(OcLlamaSession *s, const float *block,
                           const float *inject)
{
    q4e_hc_combine_row(&s->model->cfg, s->hc_resid, block, inject);
}

/* PLE: hash the current token + its predecessors into per-layer-embedding
 * row ids, gather them from the mmap'd table, and add a gated + convolved
 * value into every residual stream. Matches llm_graph_input_qwen4exp_ple
 * and build_ple in llama.cpp.
 *
 * The caller supplies ctx[0] = current token and ctx[s] = the token s
 * positions back (already eos-cut), plus the hc_mult-wide residual row to
 * update — that lets the batched prefill path run this per chunk row. */
static void q4e_ple_ctx(OcLlamaSession *s, const OcLlamaLayer *L,
                        float *resid, const uint32_t *ctx)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const OcWeightView *tbl = &s->model->per_layer_tok_embd;
    const size_t D = c->n_embd;
    const uint32_t H = c->hc_mult;
    const uint32_t ngram = c->ple_ngram;
    const uint32_t per = c->ple_heads_per_ngram;
    const uint32_t nh = c->ple_n_heads;
    const size_t pd = c->ple_embd_dim;
    const size_t hc_dim = (size_t)H * D;

    /* One gather row per head: heads 0..per-1 hash a bigram, the next per
     * heads a trigram, and so on. */
    for (uint32_t h = 0; h < nh; h++) {
        const uint32_t n = 2u + h / per;
        uint64_t mixed = (uint64_t)ctx[0] * c->ple_mult[0];
        for (uint32_t j = 1; j < n; j++)
            mixed ^= (uint64_t)ctx[j] * c->ple_mult[j];
        const uint64_t row = mixed % c->ple_head_vocab[h] +
                             c->ple_head_off[h];
        oc_quant_dequant_row(tbl->qtype,
                             tbl->data + (size_t)row * tbl->row_bytes,
                             tbl->row_bytes, s->ple_emb + (size_t)h * pd, pd);
    }

    matvec(&L->ple_key, s->ple_emb, s->ple_key_buf, s->dequant_temp);
    matvec(&L->ple_value, s->ple_emb, s->ple_val_buf, s->dequant_temp);

    /* key/query are per-stream RMSNorm'd with their own gammas; the query
     * is the residual itself. s[c] = key_n[c]·query_n[c] / sqrt(n_embd). */
    q4e_norm_streams(c, s->ple_key_buf, L->ple_norm_key, s->ple_gated);
    q4e_norm_streams(c, resid, L->ple_norm_query, s->hc_xn);
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);
    for (uint32_t cc = 0; cc < H; cc++) {
        const float *kn = s->ple_gated + (size_t)cc * D;
        const float *qn = s->hc_xn + (size_t)cc * D;
        double acc = 0.0;
        for (size_t e = 0; e < D; e++) acc += (double)kn[e] * qn[e];
        const float sc = (float)acc * inv_sqrt_d;
        /* signed square root, then sigmoid */
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        const float sgn = sc < 0.0f ? -1.0f : 1.0f;
        const float gate = qwen35_sigmoid(sgn * mag);
        /* Reuse ple_key_buf as the gated-value buffer. */
        float *gated = s->ple_key_buf + (size_t)cc * D;
        for (size_t e = 0; e < D; e++) gated[e] = s->ple_val_buf[e] * gate;
    }

    /* normalized = grouped rmsnorm(gated) * ple_norm_conv */
    q4e_norm_streams(c, s->ple_key_buf, L->ple_norm_conv, s->ple_gated);

    /* Depthwise causal conv, kernel ple_conv_kernel dilated by ngram: tap k
     * reads (kern-1-k)*ngram positions back. ple_conv_state is the oldest-
     * first ring of hist = (kern-1)*ngram previous conv inputs. */
    const uint32_t kern = c->ple_conv_kernel;
    const uint32_t dil = ngram;
    const size_t hist = (size_t)(kern - 1u) * dil;
    for (size_t ch = 0; ch < hc_dim; ch++) {
        float acc = 0.0f;
        for (uint32_t k = 0; k + 1 < kern; k++) {
            const size_t back = (size_t)(kern - 1u - k) * dil;
            acc += L->ple_conv_w[ch * kern + k] *
                   s->ple_conv_state[(hist - back) * hc_dim + ch];
        }
        acc += L->ple_conv_w[ch * kern + (kern - 1u)] *
               s->ple_gated[ch];
        /* silu, then add to the residual together with the gated value */
        const float co = acc * qwen35_sigmoid(acc);
        s->ple_conv_out[ch] = co;
    }
    for (size_t i = 0; i < hc_dim; i++)
        resid[i] += s->ple_key_buf[i] + s->ple_conv_out[i];

    /* Shift the conv ring left and append this token's conv input. */
    memmove(s->ple_conv_state, s->ple_conv_state + hc_dim,
            (hist - 1u) * hc_dim * sizeof(float));
    memcpy(s->ple_conv_state + (hist - 1u) * hc_dim, s->ple_gated,
           hc_dim * sizeof(float));
}

/* Decode-side wrapper: build the n-gram context from the running history
 * and apply PLE to the session residual. */
static void q4e_ple(OcLlamaSession *s, const OcLlamaLayer *L)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const uint32_t ngram = c->ple_ngram;
    /* ctx[0] = current token; ctx[s] = the token s positions back, cut to
     * ple_eos when it is missing (before the sequence start) or EOS itself
     * — the cut propagates to all older entries. The current token's own
     * EOS does not cut its context, matching the reference. */
    uint32_t ctx[OC_Q4E_PLE_MAX_NGRAM];
    ctx[0] = s->ple_cur;
    bool cut = false;
    for (uint32_t t = 1; t < ngram; t++) {
        const bool have = (s->pos >= (int64_t)t);
        const uint32_t tok = have ? s->ple_hist[t - 1] : c->ple_eos;
        if (cut || !have || tok == c->ple_eos) {
            ctx[t] = c->ple_eos;
            cut = true;
        } else {
            ctx[t] = tok;
        }
    }
    q4e_ple_ctx(s, L, s->hc_resid, ctx);
}

static OcError forward_layer_qwen4exp(OcLlamaSession *s, uint32_t layer)
{
    const OcLlamaConfig *c = &s->model->cfg;
    OcLlamaLayer *L = &s->model->layers[layer];
    const size_t D = c->n_embd;
    const bool prof = q4e_prof_on();
    uint64_t t0 = prof ? q4e_now_ns() : 0;

    if (c->ple_enabled && layer == c->ple_layer)
        q4e_ple(s, L);
    if (prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.ple += t - t0; t0 = t; }

    /* The reused qwen35 sublayer functions read s->normed and accumulate
     * their output into s->x. Swap in the zeroed hc_block accumulator so
     * the block output lands there untouched, then combine it into the
     * wide residual with the inject weights from the mix. */
    float *const save_x = s->x;

    q4e_hc_mix(s, L->hc_attn_norm, &L->hc_attn_down, &L->hc_attn_up,
               &L->hc_attn_inject, s->hc_inject, s->normed);
    if (prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.hc += t - t0; t0 = t; }
    memset(s->hc_block, 0, D * sizeof(float));
    s->x = s->hc_block;
    OcError e = OC_OK;
    if (L->kind == OC_LLAMA_LAYER_QWEN35_RECURRENT) {
        e = forward_qwen35_recurrent(s, layer);
        if (prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.attn_rec += t - t0; t0 = t; }
    } else if (c->indexer_top_k > 0 && s->pos >= c->indexer_top_k) {
        /* Past the QSA budget the reference model routes attention through
         * the sparse indexer (top_k KV cells); dense full-prefix attention
         * would silently produce different logits. No QSA implementation
         * exists yet, so fail loudly instead. */
        oc_log(OC_LOG_ERROR,
               "llama: qwen4exp context %lld reached QSA budget %u; "
               "sparse indexer attention is not implemented",
               (long long)s->pos, c->indexer_top_k);
        return OC_ERR_MODEL;
    } else {
        /* Dense attention over the whole prefix — exact while
         * s->pos < cfg.indexer_top_k (the QSA budget). */
        forward_qwen35_full_attention(s, layer);
        if (prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.attn_full += t - t0; t0 = t; }
    }
    s->x = save_x;
    if (e != OC_OK) return e;
    q4e_hc_combine(s, s->hc_block, s->hc_inject);
    if (prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.hc += t - t0; t0 = t; }

    q4e_hc_mix(s, L->hc_ffn_norm, &L->hc_ffn_down, &L->hc_ffn_up,
               &L->hc_ffn_inject, s->hc_inject, s->normed);
    if (prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.moe_hc += t - t0; t0 = t; }
    memset(s->hc_block, 0, D * sizeof(float));
    s->x = s->hc_block;
    forward_moe_ffn(s, L);
    if (prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.moe += t - t0; t0 = t; }
    s->x = save_x;
    q4e_hc_combine(s, s->hc_block, s->hc_inject);
    if (prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.moe_hc += t - t0; }
    return OC_OK;
}

/* Full single-token forward for qwen4exp: broadcast embedding into all
 * hc streams, run the layer stack, and finish with the output-side hc
 * mix (there is no output_norm). */
static OcError forward_qwen4exp(OcLlamaSession *s, uint32_t token,
                                float *logits_out)
{
    OcLlamaModel *m = s->model;
    const OcLlamaConfig *c = &m->cfg;
    const size_t D = c->n_embd;
    const bool prof = q4e_prof_on();
    const uint64_t prof_t0 = prof ? q4e_now_ns() : 0;
    uint64_t prof_t = prof_t0;
    const long prof_maj = prof ? oc_linux_major_faults() : 0;
    if (prof) memset(&g_q4e_prof, 0, sizeof g_q4e_prof);

    s->ple_cur = token;
    embed_token(s, token);                    /* s->x = emb */
    for (uint32_t cc = 0; cc < c->hc_mult; cc++)
        memcpy(s->hc_resid + (size_t)cc * D, s->x, D * sizeof(float));
    if (prof) { const uint64_t t = q4e_now_ns(); g_q4e_prof.embed += t - prof_t; prof_t = t; }

    for (uint32_t l = 0; l < c->n_layer; l++) {
        const OcError e = forward_layer_qwen4exp(s, l);
        if (e != OC_OK) return e;
    }
    if (prof) prof_t = q4e_now_ns();

    /* The MTP head is fed the hc-wide residual BEFORE the output mix. */
    if (s->q4emtp != NULL)
        memcpy(s->mtp_hidden, s->hc_resid,
               (size_t)c->hc_mult * D * sizeof(float));

    /* The final hyper-connection mix IS the output normalizer. */
    q4e_hc_mix(s, m->output_hc_norm, &m->output_hc_down,
               &m->output_hc_up, NULL, NULL, s->normed);
    if (s->last_hidden != NULL)
        memcpy(s->last_hidden, s->normed, D * sizeof(float));
    s->last_token = token;
    if (logits_out != NULL) {
        bool gpu_head = false;
        if (s->q4gpu != NULL)
            gpu_head = oc_q4_vk_lm_head((OcQ4Gpu *)s->q4gpu, s->normed,
                                       logits_out) == OC_OK;
        if (!gpu_head)
            matvec(&m->output, s->normed, logits_out, s->dequant_temp);
        const char *gpu_check = getenv("OC_Q4E_GPU_CHECK");
        if (gpu_head && gpu_check != NULL && strcmp(gpu_check, "1") == 0) {
            /* A/B against the CPU head: max abs diff and top-1 agreement. */
            float *ref = malloc(m->output.rows * sizeof(float));
            if (ref != NULL) {
                matvec(&m->output, s->normed, ref, s->dequant_temp);
                double maxd = 0.0;
                size_t top_cpu = 0, top_gpu = 0;
                float vcpu = -INFINITY, vgpu = -INFINITY;
                for (size_t i = 0; i < m->output.rows; i++) {
                    const double d = fabs((double)ref[i] - logits_out[i]);
                    if (d > maxd) maxd = d;
                    if (ref[i] > vcpu) { vcpu = ref[i]; top_cpu = i; }
                    if (logits_out[i] > vgpu) { vgpu = logits_out[i]; top_gpu = i; }
                }
                fprintf(stderr,
                        "[q4e-gpu-check] max|diff|=%.6g top1 cpu=%zu(%.4f) gpu=%zu(%.4f) %s\n",
                        maxd, top_cpu, vcpu, top_gpu, vgpu,
                        top_cpu == top_gpu ? "OK" : "MISMATCH");
                const char *dump = getenv("OC_Q4E_GPU_CHECK_FILE");
                if (dump != NULL) {
                    /* Prompt-derived logits and activations: owner-only. */
                    FILE *fp = NULL;
                    const int fd = open(dump, O_WRONLY | O_CREAT | O_APPEND,
                                        0600);
                    if (fd >= 0) fp = fdopen(fd, "ab");
                    if (fp == NULL && fd >= 0) close(fd);
                    if (fp != NULL) {
                        fwrite(ref, sizeof(float), m->output.rows, fp);
                        fwrite(logits_out, sizeof(float), m->output.rows, fp);
                        fwrite(s->normed, sizeof(float), m->cfg.n_embd, fp);
                        fclose(fp);
                    }
                }
                free(ref);
            }
        }
        if (c->logit_scale > 0.0f && c->logit_scale != 1.0f) {
            for (size_t i = 0; i < c->vocab_size; i++)
                logits_out[i] *= c->logit_scale;
        }
        if (c->logit_softcap > 0.0f) {
            const float cap = c->logit_softcap;
            const float inv = 1.0f / cap;
            for (size_t i = 0; i < c->vocab_size; i++)
                logits_out[i] = tanhf(logits_out[i] * inv) * cap;
        }
    }
    if (prof) {
        const uint64_t t = q4e_now_ns();
        g_q4e_prof.head += t - prof_t;
        const Q4eProf *p = &g_q4e_prof;
        const long faults = oc_linux_major_faults();
        fprintf(stderr,
                "[q4e-prof] pos=%lld embed=%.1f ple=%.1f hc=%.1f "
                "attn_rec=%.1f attn_full=%.1f moe_hc=%.1f moe=%.1f "
                "head=%.1f total=%.1f ms majflt=%ld "
                "[moe: rt=%.1f flt=%.1f gu=%.1f sw=%.1f dn=%.1f]\n",
                (long long)s->pos, p->embed * 1e-6, p->ple * 1e-6,
                p->hc * 1e-6, p->attn_rec * 1e-6, p->attn_full * 1e-6,
                p->moe_hc * 1e-6, p->moe * 1e-6, p->head * 1e-6,
                (double)(t - prof_t0) * 1e-6, prof_maj >= 0 && faults >= prof_maj ? faults - prof_maj : -1L,
                p->moe_router * 1e-6, p->moe_fault * 1e-6, p->moe_gu * 1e-6,
                p->moe_sw * 1e-6, p->moe_down * 1e-6);
    }
    /* PLE history: shift right, newest first. */
    memmove(&s->ple_hist[1], &s->ple_hist[0],
            (OC_Q4E_PLE_MAX_NGRAM - 1u) * sizeof(uint32_t));
    s->ple_hist[0] = token;
    s->pos++;
    return OC_OK;
}

OcError oc_llama_forward(OcLlamaSession *sess, uint32_t token, float *logits_out)
{
    exl3_compute_error = OC_OK;
    if (sess == NULL || sess->model == NULL) return OC_ERR_INVALID_ARG;
    if ((uint64_t)sess->pos >= sess->model->cfg.n_ctx) return OC_ERR_INVALID_ARG;

    /* Promote last token's staged prerouter heads. pos==0 is the first
     * prompt token and has nothing to consume; decode steps (and later
     * prompt tokens on the per-token fallback) get a one-token lead. */
    if (sess->prerouter && sess->pos > 0)
        oc_prerouter_advance(sess->prerouter);

    /* qwen4exp keeps the real residual in sess->hc_resid (hc_mult streams)
     * and runs its own layer loop, including the output-side hc mix that
     * replaces output_norm. */
    if (sess->model->cfg.is_qwen4exp)
        return forward_qwen4exp(sess, token, logits_out);

    /* Architecture dispatch: LayerNorm-family models use the dedicated
     * forward passes in arch_forward.c. */
    switch (sess->model->arch) {
    case OC_ARCH_GPT2:
        return oc_arch_forward_gpt2(sess, token, logits_out);
    case OC_ARCH_GPTJ:
        return oc_arch_forward_gptj(sess, token, logits_out);
    case OC_ARCH_GPTNEOX: return oc_arch_forward_gpt_neox(sess, token, logits_out);
    case OC_ARCH_FALCON:  return oc_arch_forward_falcon(sess, token, logits_out);
    default: break;
    }

    embed_token(sess, token);
    if (sess->model->cfg.is_k2 && sess->rope_cos != NULL)
        oc_k2_rope_table(sess->pos, sess->model->cfg.rope_theta,
                         sess->model->cfg.rope_dim, sess->rope_cos,
                         sess->rope_sin);
    for (uint32_t l = 0; l < sess->model->cfg.n_layer; l++) {
        OcError error = forward_layer(sess, l);
        if (error != OC_OK) return error;
    }
    /* Final RMSNorm + lm_head. */
    OcLlamaModel *m = sess->model;
    if (sess->last_hidden != NULL)
        memcpy(sess->last_hidden, sess->x, m->cfg.n_embd * sizeof(float));
    model_rms_norm(&m->cfg, sess->x, m->final_norm, sess->normed);
    if (!m->cfg.uses_gemma4 && m->cfg.norm_scale != 1.0f) {
        for (size_t i = 0; i < m->cfg.n_embd; i++) sess->normed[i] *= m->cfg.norm_scale;
    }
    sess->last_token = token;
    if (logits_out != NULL) {
        matvec(&m->output, sess->normed, logits_out, sess->dequant_temp);
        /* Muse Glimmer scales the lm_head output before the softcap. 0 means
         * "unset" — treat it as 1.0, not as zeroing the logits. */
        if (m->cfg.logit_scale > 0.0f && m->cfg.logit_scale != 1.0f) {
            const float ls = m->cfg.logit_scale;
            for (size_t i = 0; i < m->cfg.vocab_size; i++)
                logits_out[i] *= ls;
        }
        /* Gemma 4 softcaps the final logits: l = tanh(l/c) * c. This bounds
         * them to (-c, c) and materially reshapes the sampling distribution,
         * so it is part of the model, not an optional nicety. */
        if (m->cfg.logit_softcap > 0.0f) {
            const float cap = m->cfg.logit_softcap;
            const float inv = 1.0f / cap;
            for (size_t i = 0; i < m->cfg.vocab_size; i++)
                logits_out[i] = tanhf(logits_out[i] * inv) * cap;
        }
    }
    sess->pos++;
    return exl3_compute_error;
}

bool oc_llama_mtp_present(const OcLlamaModel *model)
{
    return model != NULL && model->mtp.present;
}

static OcError mtp_forward_one(OcLlamaSession *sess, uint32_t token,
                               const float *prev_hidden, float *logits_out)
{
    OcLlamaModel *m = sess->model;
    OcLlamaLayer *L = &m->mtp.layer;
    const size_t h = m->cfg.n_embd;
    OcWeightView *emb = m->mtp.embed_tokens.data ? &m->mtp.embed_tokens
                                                 : &m->tok_embeddings;
    if (token >= m->cfg.vocab_size) token = m->cfg.vocab_size - 1;
    if (emb->qtype == OC_QUANT_F32) {
        memcpy(sess->dequant_temp, emb->data + (size_t)token * emb->row_bytes,
               h * sizeof(float));
    } else {
        oc_quant_dequant_row(emb->qtype,
            emb->data + (size_t)token * emb->row_bytes, emb->row_bytes,
            sess->dequant_temp, h);
    }
    oc_rms_norm_f32(sess->dequant_temp, m->mtp.enorm, sess->mtp_concat, h,
                    m->cfg.rms_norm_eps);
    oc_rms_norm_f32(prev_hidden, m->mtp.hnorm, sess->mtp_concat + h, h,
                    m->cfg.rms_norm_eps);
    matvec(&m->mtp.eh_proj, sess->mtp_concat, sess->x, sess->dequant_temp);

    const int64_t saved_pos = sess->pos;
    sess->pos = (int64_t)sess->mtp_pos;
    oc_rms_norm_f32(sess->x, L->attn_norm, sess->normed, h, m->cfg.rms_norm_eps);
    forward_qwen35_full_attention_w(sess, L, m->cfg.n_layer,
                                    saved_pos + (int64_t)sess->mtp_pos);
    const float *ffn_norm = L->post_attention_norm ? L->post_attention_norm
                                                   : L->ffn_norm;
    oc_rms_norm_f32(sess->x, ffn_norm, sess->normed, h, m->cfg.rms_norm_eps);
    if (m->cfg.num_experts > 0 && L->ffn_gate_inp.data != NULL)
        forward_moe_ffn(sess, L);
    else
        forward_dense_ffn(sess, L);
    sess->pos = saved_pos;
    sess->mtp_pos++;

    memcpy(sess->mtp_hidden, sess->x, h * sizeof(float));
    const float *hn = m->mtp.shared_head_norm ? m->mtp.shared_head_norm
                                              : m->final_norm;
    oc_rms_norm_f32(sess->x, hn, sess->normed, h, m->cfg.rms_norm_eps);
    OcWeightView *head = m->mtp.shared_head_head.data ? &m->mtp.shared_head_head
                                                      : &m->output;
    matvec(head, sess->normed, logits_out, sess->dequant_temp);
    return OC_OK;
}

static float mtp_pairwise_conf(const float *logits, size_t vocab)
{
    if (logits == NULL || vocab == 0) return 0.0f;
    float b1 = logits[0], b2 = -INFINITY;
    for (size_t i = 1; i < vocab; i++) {
        float v = logits[i];
        if (v > b1) { b2 = b1; b1 = v; }
        else if (v > b2) b2 = v;
    }
    return 1.0f / (1.0f + expf(b2 - b1));
}

OcError oc_llama_mtp_draft_tokens(OcLlamaSession *sess, uint32_t k,
                                  uint32_t *out_tokens, float *out_conf,
                                  uint32_t *n_out)
{
    if (sess == NULL || out_tokens == NULL || n_out == NULL)
        return OC_ERR_INVALID_ARG;
    *n_out = 0;
    if (!sess->model || !sess->model->mtp.present || sess->last_hidden == NULL)
        return OC_ERR_MODEL;
    /* The K2/qwen4exp heads are driven by oc_llama_mtp_step
     * (mtp_forward_one is the Qwen3.5 layer). */
    if (sess->model->cfg.is_k2 || sess->model->cfg.is_qwen4exp)
        return OC_ERR_MODEL;
    if (k == 0) return OC_OK;
    if (k > 8) k = 8;
    OcLlamaModel *m = sess->model;
    uint64_t remaining = sess->pos < (int64_t)m->cfg.n_ctx
        ? (uint64_t)m->cfg.n_ctx - (uint64_t)sess->pos : 0;
    if ((uint64_t)k > remaining) k = (uint32_t)remaining;
    if (k == 0) return OC_OK;
    memcpy(sess->mtp_hidden, sess->last_hidden, m->cfg.n_embd * sizeof(float));
    uint32_t cur = sess->last_token;
    sess->mtp_pos = 0;
    float *logits = sess->logits;
    for (uint32_t i = 0; i < k; i++) {
        OcError e = mtp_forward_one(sess, cur, sess->mtp_hidden, logits);
        if (e != OC_OK) return e;
        out_tokens[i] = oc_argmax(logits, m->cfg.vocab_size);
        if (out_conf) out_conf[i] = mtp_pairwise_conf(logits, m->cfg.vocab_size);
        cur = out_tokens[i];
        (*n_out)++;
    }
    return OC_OK;
}

OcError oc_llama_mtp_greedy_advance(OcLlamaSession *sess, float *logits,
                                    uint32_t *out_tokens, size_t max_out,
                                    size_t *n_out)
{
    if (sess == NULL || logits == NULL || out_tokens == NULL || n_out == NULL)
        return OC_ERR_INVALID_ARG;
    *n_out = 0;
    if (sess->model == NULL)
        return OC_ERR_INVALID_ARG;
    if (max_out == 0) return OC_OK;
    OcLlamaModel *m = sess->model;
    const uint32_t vocab = m->cfg.vocab_size;
    if (!m->mtp.present || m->cfg.is_k2 || m->cfg.is_qwen4exp ||
        sess->last_hidden == NULL || max_out == 1) {
        uint32_t t = oc_argmax(logits, vocab);
        out_tokens[(*n_out)++] = t;
        return oc_llama_forward(sess, t, logits);
    }

    const uint32_t target0 = oc_argmax(logits, vocab);
    uint32_t drafts[8];
    size_t k = OC_MTP_DEFAULT_DRAFT;
    if (k > 8) k = 8;
    if (k > max_out) k = max_out;
    uint64_t remaining = sess->pos < (int64_t)m->cfg.n_ctx
        ? (uint64_t)m->cfg.n_ctx - (uint64_t)sess->pos : 0;
    if ((uint64_t)k > remaining) k = (size_t)remaining;
    if (k == 0) return OC_ERR_INVALID_ARG;

    memcpy(sess->mtp_hidden, sess->last_hidden, m->cfg.n_embd * sizeof(float));
    uint32_t cur = sess->last_token;
    sess->mtp_pos = 0;
    for (size_t i = 0; i < k; i++) {
        OcError e = mtp_forward_one(sess, cur, sess->mtp_hidden, logits);
        if (e != OC_OK) return e;
        drafts[i] = oc_argmax(logits, vocab);
        cur = drafts[i];
    }

    out_tokens[(*n_out)++] = target0;
    OcError e = oc_llama_forward(sess, target0, logits);
    if (e != OC_OK) return e;
    if (drafts[0] != target0) return OC_OK;
    size_t accepted = 1;
    while (accepted < k && *n_out < max_out) {
        uint32_t t = oc_argmax(logits, vocab);
        if (t != drafts[accepted]) break;
        out_tokens[(*n_out)++] = t;
        e = oc_llama_forward(sess, t, logits);
        if (e != OC_OK) return e;
        accepted++;
    }
    return OC_OK;
}

/* ─── Batched prefill ────────────────────────────────────────────────────
 *
 * Prompt processing is throughput work, not latency work: every prompt token
 * is known up front, so they can share one pass over the weights instead of
 * each dragging the whole model through DRAM. The per-token path costs one
 * full weight sweep per token — on Qwen3-30B-A3B that is ~1.5 GB per token,
 * which measured 2.9 tok/s against llama.cpp's 129 tok/s for the same file.
 *
 * The arithmetic here is deliberately IDENTICAL to forward_layer(): same
 * norms, same RoPE, same online-softmax attention (reused verbatim, one
 * token at a time), same routing. Only the *matmuls* change shape — they go
 * through oc_matvec_*_batch(), which dots each weight row against a tile of
 * activations while the row is in cache. Attention itself is left per-token
 * because it touches the KV cache, not the weights, so it was never the
 * bottleneck.
 *
 * For the MoE FFN the win needs one extra step: tokens are grouped BY EXPERT
 * (a counting sort over the top-k choices) so each expert's weights are read
 * once for all the tokens that routed to it. Without that grouping a batch
 * of 512 tokens would still touch 512 * 8 expert weight sets independently
 * and nothing would be amortized.
 */

/* Tokens per prefill chunk. Larger amortizes the weight sweep further —
 * especially for MoE, where the win scales with tokens-per-expert — at a
 * linear cost in scratch (~127 KB/token on a 30B MoE, so ~65 MB here). */
#define OC_PREFILL_CHUNK 512u

/* Per-phase prefill timers. Prefill is a mix of weight-bound matmuls,
 * cache-bound attention and plain memory shuffling, and which one dominates
 * is not guessable — it moves with chunk size, expert count and thread
 * count. Accumulated per oc_llama_prefill() call and reported at DEBUG. */
typedef struct {
    double norm, qkv, rope_kv, attn, proj, router, gather, expert_mm, scatter,
           ffn;
} PrefillTimers;

static PrefillTimers g_pf_t;


typedef struct {
    size_t cap;             /* tokens per chunk                          */
    size_t n_embd, n_qo, kv_row, ffw, n_slots, k;
    float *x, *normed, *q, *k_buf, *v_buf, *attn_out, *proj;
    float *ffn_a, *ffn_b, *gath, *expert_out, *router;
    float *dequant_temp;
    float *q35_qgate, *q35_rqkv, *q35_rgate, *q35_rbeta, *q35_ralpha;
    float *q35_delta;
    float *mgate;           /* [cap][n_qo] Muse attention-output gate    */
    uint8_t *act;           /* oc_matvec_quantized_batch scratch         */
    size_t   act_bytes;
    uint32_t *sel;          /* [cap][k] chosen expert slots              */
    float    *sel_w;        /* [cap][k] applied gate weights             */
    uint32_t *ex_tok;       /* [cap*k] token ids, grouped by expert      */
    float    *ex_w;         /* [cap*k] matching gate weights             */
    uint32_t *ex_off;       /* [n_slots+1] group offsets                 */
    uint32_t *ex_fill;      /* [n_slots] cursor while filling            */
    OcK2MovaBatch mova;     /* K2 routed-value scratch (empty otherwise) */
    float    *rope_cos;     /* [cap][rope_dim/2] K2 angle table          */
    float    *rope_sin;
    size_t    rope_half;
    /* qwen4exp only: hc_mult-stream residual and the hc_mix temporaries,
     * all [cap][hc_dim] except hc_lo [cap][hc_low_rank] and hc_inj
     * [cap][hc_mult]. b->x is reused as the narrow block accumulator. */
    float    *hcx, *hc_xn, *hc_gate, *hc_lo, *hc_inj;
    const uint32_t *toks;   /* current chunk's token ids (PLE context)  */
    /* Native per-expert EXL3 (qwen4exp): routed (expert, token) pair
     * scratch, pair-indexed — [cap*k] rows of i_size (gate/up/act) and
     * n_embd (down). */
    float    *exl3_ga, *exl3_ub, *exl3_dn;
    float    *latent_in, *latent_sum, *latent_dn;
    uint32_t *latent_row;
} PrefillBuf;

static void prefill_buf_free(PrefillBuf *b)
{
    free(b->x); free(b->normed); free(b->q); free(b->k_buf); free(b->v_buf);
    free(b->attn_out); free(b->proj); free(b->ffn_a); free(b->ffn_b);
    free(b->gath); free(b->expert_out); free(b->router);
    free(b->dequant_temp); free(b->act);
    free(b->q35_qgate); free(b->q35_rqkv); free(b->q35_rgate);
    free(b->q35_rbeta); free(b->q35_ralpha); free(b->q35_delta);
    free(b->mgate);
    free(b->sel); free(b->sel_w); free(b->ex_tok); free(b->ex_w);
    free(b->ex_off); free(b->ex_fill);
    oc_k2_mova_batch_free(&b->mova);
    free(b->rope_cos); free(b->rope_sin);
    free(b->hcx); free(b->hc_xn); free(b->hc_gate);
    free(b->hc_lo); free(b->hc_inj);
    free(b->exl3_ga); free(b->exl3_ub); free(b->exl3_dn);
    free(b->latent_in); free(b->latent_sum); free(b->latent_dn);
    free(b->latent_row);
    memset(b, 0, sizeof(*b));
}

static OcError prefill_buf_init(const OcLlamaModel *m, size_t cap,
                                PrefillBuf *b)
{
    const OcLlamaConfig *c = &m->cfg;
    memset(b, 0, sizeof(*b));
    b->cap     = cap;
    b->n_embd  = c->n_embd;
    b->n_qo    = (size_t)c->n_head * c->head_dim;
    b->kv_row  = (size_t)c->n_head_kv * c->kv_head_dim;
    size_t i_size = c->expert_intermediate_size ? c->expert_intermediate_size
                                                : c->n_ff;
    b->ffw     = c->n_ff > i_size ? c->n_ff : i_size;
    if (c->shared_expert_intermediate_size > b->ffw)
        b->ffw = c->shared_expert_intermediate_size;
    b->n_slots = (size_t)c->num_experts + c->zero_expert_count;
    b->k       = c->num_experts_per_tok;
    if (b->k > b->n_slots) b->k = b->n_slots;

    /* Widest matmul input across the pass — the dequant buffer and the fused
     * activation scratch must both cover it. attn_output's input is n_qo,
     * which on a GQA model exceeds n_embd. */
    size_t max_cols = b->n_embd;
    if (b->n_qo > max_cols) max_cols = b->n_qo;
    if (b->ffw  > max_cols) max_cols = b->ffw;
    if (c->ssm_inner_size > max_cols) max_cols = c->ssm_inner_size;
    const size_t hc_dim = (size_t)c->hc_mult * c->n_embd;
    if (c->is_qwen4exp && hc_dim > max_cols) max_cols = hc_dim;

    b->x          = xcalloc(cap * b->n_embd, sizeof(float));
    b->normed     = xcalloc(cap * b->n_embd, sizeof(float));
    b->proj       = xcalloc(cap * b->n_embd, sizeof(float));
    b->gath       = xcalloc(cap * b->n_embd, sizeof(float));
    b->q          = xcalloc(cap * b->n_qo, sizeof(float));
    b->attn_out   = xcalloc(cap * b->n_qo, sizeof(float));
    b->k_buf      = xcalloc(cap * b->kv_row, sizeof(float));
    b->v_buf      = xcalloc(cap * b->kv_row, sizeof(float));
    b->ffn_a      = xcalloc(cap * b->ffw, sizeof(float));
    b->ffn_b      = xcalloc(cap * b->ffw, sizeof(float));
    b->dequant_temp = xcalloc(max_cols, sizeof(float));
    if (!b->x || !b->normed || !b->proj || !b->gath || !b->q || !b->attn_out ||
        !b->k_buf || !b->v_buf || !b->ffn_a || !b->ffn_b || !b->dequant_temp) {
        prefill_buf_free(b);
        return OC_ERR_OOM;
    }

    if (c->attn_out_gate) {
        b->mgate = xcalloc(cap * b->n_qo, sizeof(float));
        if (b->mgate == NULL) { prefill_buf_free(b); return OC_ERR_OOM; }
    }
    if (c->value_expert_count > 0 &&
        oc_k2_mova_batch_init(&b->mova, c, cap) != OC_OK) {
        prefill_buf_free(b);
        return OC_ERR_OOM;
    }
    if (c->is_k2) {
        b->rope_half = c->rope_dim / 2u;
        b->rope_cos = xcalloc(cap * (b->rope_half + 1u), sizeof(float));
        b->rope_sin = xcalloc(cap * (b->rope_half + 1u), sizeof(float));
        if (!b->rope_cos || !b->rope_sin) {
            prefill_buf_free(b);
            return OC_ERR_OOM;
        }
    }

    if (c->is_qwen35 || c->is_qwen4exp) {
        const size_t key_dim = (size_t)c->ssm_group_count * c->ssm_state_size;
        const size_t conv_dim = 2u * key_dim + c->ssm_inner_size;
        b->q35_qgate  = xcalloc(cap * 2u * b->n_qo, sizeof(float));
        b->q35_rqkv   = xcalloc(cap * conv_dim, sizeof(float));
        b->q35_rgate  = xcalloc(cap * c->ssm_inner_size, sizeof(float));
        b->q35_rbeta  = xcalloc(cap * c->ssm_value_heads, sizeof(float));
        b->q35_ralpha = xcalloc(cap * c->ssm_value_heads, sizeof(float));
        b->q35_delta  = xcalloc(cap * c->ssm_inner_size, sizeof(float));
        if (!b->q35_qgate || !b->q35_rqkv || !b->q35_rgate ||
            !b->q35_rbeta || !b->q35_ralpha || !b->q35_delta) {
            prefill_buf_free(b);
            return OC_ERR_OOM;
        }
    }

    if (c->is_qwen4exp) {
        b->hcx     = xcalloc(cap * hc_dim, sizeof(float));
        b->hc_xn   = xcalloc(cap * hc_dim, sizeof(float));
        b->hc_gate = xcalloc(cap * hc_dim, sizeof(float));
        b->hc_lo   = xcalloc(cap * (size_t)c->hc_low_rank, sizeof(float));
        b->hc_inj  = xcalloc(cap * (size_t)c->hc_mult, sizeof(float));
        if (!b->hcx || !b->hc_xn || !b->hc_gate || !b->hc_lo || !b->hc_inj) {
            prefill_buf_free(b);
            return OC_ERR_OOM;
        }
        if (c->expert_latent_dim > 0) {
            size_t latent_rows;
            if (!oc_size_mul(cap, c->expert_latent_group_count, &latent_rows) ||
                latent_rows > SIZE_MAX / sizeof(uint32_t)) {
                prefill_buf_free(b);
                return OC_ERR_OOM;
            }
            b->latent_in = xcalloc(cap * c->expert_latent_dim, sizeof(float));
            b->latent_sum = xcalloc(cap * c->expert_latent_dim, sizeof(float));
            b->latent_dn = xcalloc(cap * c->expert_latent_dim, sizeof(float));
            b->latent_row = xcalloc(latent_rows, sizeof(uint32_t));
            if (!b->latent_in || !b->latent_sum || !b->latent_dn ||
                !b->latent_row) {
                prefill_buf_free(b);
                return OC_ERR_OOM;
            }
        }
        /* Native per-expert EXL3 needs pair-indexed routed scratch. */
        if (m->layers && m->layers[0].exl3_gate && b->n_slots > 0) {
            const size_t pairs = cap * b->k;
            size_t i2 = i_size;
            if (pairs && pairs <= SIZE_MAX / i2 / sizeof(float) &&
                pairs <= SIZE_MAX / b->n_embd / sizeof(float)) {
                b->exl3_ga = xcalloc(pairs * i2, sizeof(float));
                b->exl3_ub = xcalloc(pairs * i2, sizeof(float));
                b->exl3_dn = xcalloc(pairs * b->n_embd, sizeof(float));
            }
            if (!b->exl3_ga || !b->exl3_ub || !b->exl3_dn) {
                prefill_buf_free(b);
                return OC_ERR_OOM;
            }
        }
    }

    /* One fused-activation buffer covering every matmul in the pass. Its size
     * is a function of the widest input only — the kernel clamps its tile to
     * fit — so it does not grow with `cap`. */
    b->act_bytes = oc_matvec_batch_scratch_bytes(max_cols);
    if (b->act_bytes > 0) {
        b->act = (uint8_t *)malloc(b->act_bytes);
        if (b->act == NULL) { prefill_buf_free(b); return OC_ERR_OOM; }
    }

    if (b->n_slots > 0) {
        b->expert_out = xcalloc(cap * b->n_embd, sizeof(float));
        b->router     = xcalloc(cap * b->n_slots, sizeof(float));
        b->sel        = xcalloc(cap * (b->k ? b->k : 1), sizeof(uint32_t));
        b->sel_w      = xcalloc(cap * (b->k ? b->k : 1), sizeof(float));
        b->ex_tok     = xcalloc(cap * (b->k ? b->k : 1), sizeof(uint32_t));
        b->ex_w       = xcalloc(cap * (b->k ? b->k : 1), sizeof(float));
        b->ex_off     = xcalloc(b->n_slots + 1, sizeof(uint32_t));
        b->ex_fill    = xcalloc(b->n_slots, sizeof(uint32_t));
        if (!b->expert_out || !b->router || !b->sel || !b->sel_w ||
            !b->ex_tok || !b->ex_w || !b->ex_off || !b->ex_fill) {
            prefill_buf_free(b);
            return OC_ERR_OOM;
        }
    }
    return OC_OK;
}

/* Batched weight × activations. Mirrors matvec()'s f32/quantized dispatch. */
static void mm_batch(const OcWeightView *w, const float *in, size_t in_stride,
                     float *out, size_t out_stride, size_t n, PrefillBuf *b)
{
    if (w->exl3) {
        OcError e = oc_exl3_matmul(w->exl3, in, in_stride, out, out_stride, n);
        if (e != OC_OK) {
            exl3_compute_error = e;
            for (size_t i = 0; i < n; i++)
                memset(out + i * out_stride, 0, w->rows * sizeof(float));
        }
    } else if (w->qtype == OC_QUANT_F32) {
        oc_matvec_f32_batch((const float *)w->data, w->rows, w->cols,
                            in, in_stride, out, out_stride, n);
    } else {
        oc_matvec_quantized_batch(w->qtype, w->data, w->rows, w->cols,
                                  w->row_bytes, in, in_stride, out, out_stride,
                                  n, b->dequant_temp, b->act, b->act_bytes);
    }
}

static OcError prefill_latent_moe_ffn(OcLlamaSession *s,
                                      const OcLlamaLayer *L, PrefillBuf *b,
                                      size_t n, uint32_t k, uint32_t i_size)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const size_t D = c->n_embd;
    const size_t Z = c->expert_latent_dim;
    const size_t G = c->expert_latent_group_count;
    const size_t I = i_size;
    const size_t group_map_n = b->cap * G;
    const size_t gate_expert_bytes = (size_t)i_size * L->ffn_gate_exps.row_bytes;
    const size_t up_expert_bytes = (size_t)i_size * L->ffn_up_exps.row_bytes;
    const size_t down_expert_bytes = Z * L->ffn_down_exps.row_bytes;
    const size_t d_group_bytes = Z * L->ffn_latent_d.row_bytes;
    const size_t u_group_bytes = D * L->ffn_latent_u.row_bytes;
    const float *labels = (const float *)L->ffn_latent_labels.data;

    if (Z == 0 || Z > D || G == 0 || L->latent_tensor_shape_invalid ||
        !L->ffn_latent_d.data || L->ffn_latent_d.rows != Z ||
        L->ffn_latent_d.cols != D || !L->ffn_latent_u.data ||
        L->ffn_latent_u.rows != D || L->ffn_latent_u.cols != Z ||
        !L->ffn_latent_labels.data ||
        L->ffn_latent_labels.qtype != OC_QUANT_F32 ||
        L->ffn_latent_labels.rows != 1 ||
        L->ffn_latent_labels.cols != c->num_experts ||
        L->ffn_gate_exps.rows != I || L->ffn_up_exps.rows != I ||
        L->ffn_gate_exps.cols != Z || L->ffn_up_exps.cols != Z ||
        L->ffn_down_exps.rows != Z || L->ffn_down_exps.cols != I)
        return OC_ERR_TENSOR;
    memset(b->expert_out, 0, n * D * sizeof(float));
    for (size_t i = 0; i < group_map_n; i++) b->latent_row[i] = UINT32_MAX;
    for (uint32_t e = 0; e < c->num_experts; e++) {
        const float label = labels[e];
        if (!isfinite(label) || label < 0.0f ||
            label >= (float)G || floorf(label) != label)
            return OC_ERR_MODEL;
    }
    for (size_t pair = 0; pair < n * k; pair++)
        if (b->sel[pair] >= c->num_experts) return OC_ERR_MODEL;

    for (uint32_t group = 0; group < G; group++) {
        size_t n_group_tokens = 0;
        for (size_t j = 0; j < n; j++) {
            bool selected_group = false;
            for (uint32_t i = 0; i < k; i++) {
                if ((uint32_t)labels[b->sel[j * k + i]] == group) {
                    selected_group = true;
                    break;
                }
            }
            if (!selected_group) continue;
            b->ex_tok[n_group_tokens] = (uint32_t)j;
            b->latent_row[j * G + group] = (uint32_t)n_group_tokens++;
            memcpy(b->proj + (n_group_tokens - 1u) * D,
                   b->normed + j * D, D * sizeof(float));
        }
        if (n_group_tokens == 0) continue;

        OcWeightView d = L->ffn_latent_d;
        d.data += (size_t)group * d_group_bytes;
        mm_batch(&d, b->proj, D, b->latent_in, Z, n_group_tokens, b);
        memset(b->latent_sum, 0, n_group_tokens * Z * sizeof(float));

        for (uint32_t expert = 0; expert < c->num_experts; expert++) {
            if ((uint32_t)labels[expert] != group) continue;
            size_t n_expert_tokens = 0;
            for (size_t j = 0; j < n; j++) {
                for (uint32_t i = 0; i < k; i++) {
                    const size_t pair = j * k + i;
                    if (b->sel[pair] != expert) continue;
                    const uint32_t row = b->latent_row[j * G + group];
                    if (row == UINT32_MAX) return OC_ERR_MODEL;
                    b->ex_tok[n_expert_tokens] = (uint32_t)j;
                    b->ex_w[n_expert_tokens] = b->sel_w[pair];
                    memcpy(b->proj + n_expert_tokens * D,
                           b->latent_in + (size_t)row * Z,
                           Z * sizeof(float));
                    n_expert_tokens++;
                }
            }
            if (n_expert_tokens == 0) continue;

            OcWeightView gate_v = L->ffn_gate_exps;
            gate_v.data += (size_t)expert * gate_expert_bytes;
            gate_v.cols = Z;
            OcWeightView up_v = L->ffn_up_exps;
            up_v.data += (size_t)expert * up_expert_bytes;
            up_v.cols = Z;
            OcWeightView down_v = L->ffn_down_exps;
            down_v.data += (size_t)expert * down_expert_bytes;
            down_v.rows = Z;

            mm_batch(&gate_v, b->proj, D, b->ffn_a, b->ffw,
                     n_expert_tokens, b);
            mm_batch(&up_v, b->proj, D, b->ffn_b, b->ffw,
                     n_expert_tokens, b);
            for (size_t t = 0; t < n_expert_tokens; t++)
                oc_swiglu_inplace_f32(b->ffn_a + t * b->ffw,
                                      b->ffn_b + t * b->ffw, i_size);
            mm_batch(&down_v, b->ffn_a, b->ffw, b->latent_dn, Z,
                     n_expert_tokens, b);
            for (size_t t = 0; t < n_expert_tokens; t++) {
                const size_t token = b->ex_tok[t];
                const size_t row = b->latent_row[token * G + group];
                float *sum = b->latent_sum + row * Z;
                const float *dn = b->latent_dn + t * Z;
                for (size_t z = 0; z < Z; z++)
                    sum[z] += b->ex_w[t] * dn[z];
            }
        }

        OcWeightView u = L->ffn_latent_u;
        u.data += (size_t)group * u_group_bytes;
        mm_batch(&u, b->latent_sum, Z, b->gath, D, n_group_tokens, b);
        for (size_t j = 0; j < n; j++) {
            const uint32_t row = b->latent_row[j * G + group];
            if (row == UINT32_MAX) continue;
            float *dst = b->expert_out + j * D;
            const float *src = b->gath + (size_t)row * D;
            for (size_t d = 0; d < D; d++) dst[d] += src[d];
        }
    }
    return OC_OK;
}

#ifdef OC_TESTING
OcError oc_llama_test_latent_moe_prefill(const OcLlamaConfig *cfg,
                                         const OcLlamaLayer *layer,
                                         const float *inputs, size_t n,
                                         const uint32_t *selected,
                                         const float *weights, uint32_t k,
                                         float *outputs)
{
    if (!cfg || !layer || (!inputs && n) || (!selected && n && k) ||
        (!weights && n && k) || (!outputs && n) || k == 0)
        return OC_ERR_INVALID_ARG;
    OcLlamaModel model = { .cfg = *cfg };
    OcLlamaSession session = { .model = &model };
    PrefillBuf b = { .cap = n, .n_embd = cfg->n_embd,
                     .ffw = cfg->expert_intermediate_size, .k = k };
    const size_t D = cfg->n_embd, Z = cfg->expert_latent_dim;
    const size_t I = cfg->expert_intermediate_size;
    const size_t G = cfg->expert_latent_group_count;
    size_t map_n;
    if (!oc_size_mul(n, G, &map_n)) return OC_ERR_OOM;
    b.normed = xcalloc(n * D, sizeof(float));
    b.proj = xcalloc(n * D, sizeof(float));
    b.gath = xcalloc(n * D, sizeof(float));
    b.expert_out = xcalloc(n * D, sizeof(float));
    b.ffn_a = xcalloc(n * I, sizeof(float));
    b.ffn_b = xcalloc(n * I, sizeof(float));
    b.latent_in = xcalloc(n * Z, sizeof(float));
    b.latent_sum = xcalloc(n * Z, sizeof(float));
    b.latent_dn = xcalloc(n * Z, sizeof(float));
    b.latent_row = xcalloc(map_n, sizeof(uint32_t));
    b.ex_tok = xcalloc(n * k, sizeof(uint32_t));
    b.ex_w = xcalloc(n * k, sizeof(float));
    b.sel = xcalloc(n * k, sizeof(uint32_t));
    b.sel_w = xcalloc(n * k, sizeof(float));
    size_t temp_n = D > I ? D : I;
    if (Z > temp_n) temp_n = Z;
    b.dequant_temp = xcalloc(temp_n, sizeof(float));
    b.act_bytes = oc_matvec_batch_scratch_bytes(temp_n);
    b.act = b.act_bytes ? malloc(b.act_bytes) : NULL;
    if (!b.normed || !b.proj || !b.gath || !b.expert_out || !b.ffn_a ||
        !b.ffn_b || !b.latent_in || !b.latent_sum || !b.latent_dn ||
        !b.latent_row || !b.ex_tok || !b.ex_w || !b.sel || !b.sel_w ||
        !b.dequant_temp || (b.act_bytes && !b.act)) {
        prefill_buf_free(&b);
        return OC_ERR_OOM;
    }
    memcpy(b.normed, inputs, n * D * sizeof(float));
    memcpy(b.sel, selected, n * k * sizeof(uint32_t));
    memcpy(b.sel_w, weights, n * k * sizeof(float));
    OcError e = prefill_latent_moe_ffn(&session, layer, &b, n, k,
                                       cfg->expert_intermediate_size);
    if (e == OC_OK) memcpy(outputs, b.expert_out, n * D * sizeof(float));
    prefill_buf_free(&b);
    return e;
}
#endif

/* Batched MoE FFN. Same routing decision per token as forward_moe_ffn(); the
 * difference is that the expert matmuls run once per expert over all of its
 * tokens instead of once per (token, expert) pair. */
static void prefill_moe_ffn(OcLlamaSession *s, const OcLlamaLayer *L,
                            PrefillBuf *b, size_t n)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const uint32_t n_exp = c->num_experts;
    const uint32_t n_zero = c->zero_expert_count;
    const uint32_t n_slots = n_exp + n_zero;
    const uint32_t k = (uint32_t)b->k;
    uint32_t i_size = c->expert_intermediate_size;
    if (i_size == 0) i_size = c->n_ff;
    const float routed_scale = c->expert_weights_scale;
    uint32_t layer = moe_layer_index(s, L);

    /* 1. Router logits for every token in one matmul. */
    double t_r0 = oc_clock_mono_sec();
    mm_batch(&L->ffn_gate_inp, b->normed, b->n_embd, b->router, b->n_slots,
             n, b);

    g_pf_t.router += oc_clock_mono_sec() - t_r0;
    memset(b->expert_out, 0, n * b->n_embd * sizeof(float));
    memset(b->ex_fill, 0, n_slots * sizeof(uint32_t));
    for (uint32_t e = 0; e <= n_slots; e++) b->ex_off[e] = 0;

    /* 2-4. Gating, top-k and weight normalization, per token. Identical to
     *      the single-token path — this is cheap and touches no weights. */
    for (size_t j = 0; j < n; j++) {
        float *rl = b->router + j * b->n_slots;
        if (!c->expert_gating_sigmoid) {
            float mx = rl[0];
            for (uint32_t i = 1; i < n_slots; i++) if (rl[i] > mx) mx = rl[i];
            double sum = 0.0;
            for (uint32_t i = 0; i < n_slots; i++) {
                rl[i] = expf(rl[i] - mx);
                sum += (double)rl[i];
            }
            if (sum > 0.0) {
                float inv = (float)(1.0 / sum);
                for (uint32_t i = 0; i < n_slots; i++) rl[i] *= inv;
            }
        } else {
            for (uint32_t i = 0; i < n_slots; i++)
                rl[i] = 1.0f / (1.0f + expf(-rl[i]));
        }

        uint32_t *sel = b->sel + j * k;
        for (uint32_t i = 0; i < n_slots && i < k; i++) sel[i] = i;
        /* Partial selection sort over a scratch index list, matching the
         * single-token path's ordering exactly (including exp_probs_b
         * steering selection but not the applied gate). */
        uint32_t idx_buf[256];
        uint32_t *idx = (n_slots <= 256)
                      ? idx_buf
                      : (uint32_t *)malloc(n_slots * sizeof(uint32_t));
        if (idx == NULL) { /* fall back to no routing for this token */
            for (uint32_t i = 0; i < k; i++) { b->sel[j * k + i] = 0; }
            continue;
        }
        for (uint32_t i = 0; i < n_slots; i++) idx[i] = i;
        for (uint32_t i = 0; i < k; i++) {
            uint32_t best = i;
            for (uint32_t jj = i + 1; jj < n_slots; jj++) {
                float sj = rl[idx[jj]];
                float sb = rl[idx[best]];
                if (L->exp_probs_b) {
                    sj += L->exp_probs_b[idx[jj]];
                    sb += L->exp_probs_b[idx[best]];
                }
                if (sj > sb) best = jj;
            }
            uint32_t tmp = idx[i]; idx[i] = idx[best]; idx[best] = tmp;
            sel[i] = idx[i];
        }
        if (idx != idx_buf) free(idx);

        double weight_norm = 1.0;
        if (n_zero == 0) {
            weight_norm = 0.0;
            for (uint32_t i = 0; i < k; i++) weight_norm += (double)rl[sel[i]];
            if (weight_norm <= 0.0) weight_norm = 1.0;
        }
        for (uint32_t i = 0; i < k; i++) {
            b->sel_w[j * k + i] =
                routed_scale * (float)(rl[sel[i]] / weight_norm);
            b->ex_off[sel[i] + 1]++;      /* histogram for the counting sort */
        }
    }

    /* Fault only the experts this batch actually routed to. Prefetching the
     * whole stacked tensor would pull the entire MoE checkpoint into RAM. */
    if (s->expert_stream && layer != UINT32_MAX && n_exp > 0) {
        uint32_t *uniq = (uint32_t *)malloc((size_t)n_exp * sizeof(uint32_t));
        uint8_t *seen = (uint8_t *)calloc(n_exp, 1);
        if (uniq && seen) {
            uint32_t nu = 0;
            for (size_t j = 0; j < n; j++) {
                for (uint32_t i = 0; i < k; i++) {
                    uint32_t idx = b->sel[j * k + i];
                    if (idx >= n_exp || seen[idx]) continue;
                    seen[idx] = 1;
                    uniq[nu++] = idx;
                }
            }
            if (nu > 0)
                (void)oc_expert_stream_touch(s->expert_stream, layer,
                                             uniq, nu, false);
        }
        free(uniq);
        free(seen);
    }

    if (s->prerouter && layer != UINT32_MAX) {
        for (size_t j = 0; j < n; j++) {
            (void)oc_prerouter_commit(s->prerouter, layer,
                                      b->normed + j * b->n_embd,
                                      b->sel + j * k, k);
        }
    }

    /* 5. Counting sort of (token, weight) pairs into per-expert groups. */
    for (uint32_t e = 0; e < n_slots; e++) b->ex_off[e + 1] += b->ex_off[e];
    for (size_t j = 0; j < n; j++) {
        for (uint32_t i = 0; i < k; i++) {
            uint32_t e = b->sel[j * k + i];
            uint32_t at = b->ex_off[e] + b->ex_fill[e]++;
            b->ex_tok[at] = (uint32_t)j;
            b->ex_w[at]   = b->sel_w[j * k + i];
        }
    }

    /* 6. One pass per expert over all of its tokens. */
    const size_t gate_rb = L->ffn_gate_exps.row_bytes;
    const size_t up_rb   = L->ffn_up_exps.row_bytes;
    const size_t down_rb = L->ffn_down_exps.row_bytes;

    const bool latent_active = c->expert_latent_dim > 0 && layer < c->n_layer;
    if (latent_active) {
        OcError le = prefill_latent_moe_ffn(s, L, b, n, k, i_size);
        if (le != OC_OK) { exl3_compute_error = le; return; }
    } else if (L->exl3_gate) {
        /* Native per-expert EXL3: compact the routed experts (zero-width
         * ranges drop out; the pair offsets stay the global pair indices)
         * and run the whole routed MoE in two parallel regions. */
        if (n_zero != 0 || !b->exl3_ga) {
            oc_log(OC_LOG_ERROR,
                   "llama: per-expert EXL3 MoE with zero-experts or missing "
                   "scratch is unsupported");
            exl3_compute_error = OC_ERR_MODEL;
            return;
        }
        uint32_t ne = 0;
        OcExl3Expert *ex = malloc((size_t)n_exp * sizeof(*ex));
        uint32_t *off = malloc(((size_t)n_exp + 1) * sizeof(*off));
        if (!ex || !off) { free(ex); free(off); exl3_compute_error = OC_ERR_OOM; return; }
        for (uint32_t e = 0; e < n_exp; e++) {
            if (b->ex_off[e + 1] == b->ex_off[e]) continue;
            ex[ne].gate = &L->exl3_gate[e];
            ex[ne].up   = &L->exl3_up[e];
            ex[ne].down = &L->exl3_down[e];
            off[ne] = b->ex_off[e];
            ne++;
        }
        off[ne] = b->ex_off[n_slots];
        const uint32_t pairs = off[ne];
        if (ne > 0) {
            OcError ee = oc_exl3_experts_gate_up(ex, ne, b->normed,
                b->n_embd, b->ex_tok, off, b->exl3_ga, b->exl3_ub, i_size);
            if (ee == OC_OK) {
                swiglu_parallel(b->exl3_ga, b->exl3_ub,
                                (size_t)pairs * i_size);
                ee = oc_exl3_experts_down(ex, ne, b->exl3_ga, i_size,
                                          b->ex_tok, off, b->exl3_dn,
                                          b->n_embd);
            }
            if (ee != OC_OK) {
                exl3_compute_error = ee;
                free(ex); free(off);
                return;
            }
            for (uint32_t p = 0; p < pairs; p++) {
                float *dst = b->expert_out + (size_t)b->ex_tok[p] * b->n_embd;
                const float *src = b->exl3_dn + (size_t)p * b->n_embd;
                const float w = b->ex_w[p];
                for (size_t i = 0; i < b->n_embd; i++) dst[i] += w * src[i];
            }
        }
        free(ex); free(off);
    } else for (uint32_t e = 0; e < n_slots; e++) {
        const uint32_t m = b->ex_off[e + 1] - b->ex_off[e];
        if (m == 0) continue;
        const uint32_t *toks = b->ex_tok + b->ex_off[e];
        const float    *ws   = b->ex_w   + b->ex_off[e];

        /* Zero ("identity") experts hold no weights: they return their input,
         * gated like any other expert. */
        if (e >= n_exp) {
            for (uint32_t t = 0; t < m; t++) {
                const float *src = b->normed + (size_t)toks[t] * b->n_embd;
                float *dst = b->expert_out + (size_t)toks[t] * b->n_embd;
                const float w = ws[t];
                for (size_t i = 0; i < b->n_embd; i++) dst[i] += w * src[i];
            }
            continue;
        }

        /* Gather this expert's tokens so the matmul sees them contiguously. */
        double t_g0 = oc_clock_mono_sec();
        for (uint32_t t = 0; t < m; t++) {
            memcpy(b->gath + (size_t)t * b->n_embd,
                   b->normed + (size_t)toks[t] * b->n_embd,
                   b->n_embd * sizeof(float));
        }
        g_pf_t.gather += oc_clock_mono_sec() - t_g0;

        OcWeightView gate_v = L->ffn_gate_exps;
        gate_v.data = L->ffn_gate_exps.data + (size_t)e * i_size * gate_rb;
        gate_v.rows = i_size;
        OcWeightView up_v = L->ffn_up_exps;
        up_v.data = L->ffn_up_exps.data + (size_t)e * i_size * up_rb;
        up_v.rows = i_size;
        OcWeightView down_v = L->ffn_down_exps;
        down_v.data = L->ffn_down_exps.data + (size_t)e * b->n_embd * down_rb;
        down_v.rows = b->n_embd;

        double t_m0 = oc_clock_mono_sec();
        mm_batch(&gate_v, b->gath, b->n_embd, b->ffn_a, b->ffw, m, b);
        mm_batch(&up_v,   b->gath, b->n_embd, b->ffn_b, b->ffw, m, b);
        for (uint32_t t = 0; t < m; t++) {
            oc_swiglu_inplace_f32(b->ffn_a + (size_t)t * b->ffw,
                                  b->ffn_b + (size_t)t * b->ffw, i_size);
        }
        /* down → gath (free again now that gate/up have consumed it). */
        mm_batch(&down_v, b->ffn_a, b->ffw, b->gath, b->n_embd, m, b);
        g_pf_t.expert_mm += oc_clock_mono_sec() - t_m0;
        double t_s0 = oc_clock_mono_sec();
        for (uint32_t t = 0; t < m; t++) {
            const float *src = b->gath + (size_t)t * b->n_embd;
            float *dst = b->expert_out + (size_t)toks[t] * b->n_embd;
            const float w = ws[t];
            for (size_t i = 0; i < b->n_embd; i++) dst[i] += w * src[i];
        }
        g_pf_t.scatter += oc_clock_mono_sec() - t_s0;
    }

    /* 7. Shared expert (always active), batched over every token. */
    if (L->ffn_gate_shexp.data != NULL && L->ffn_up_shexp.data != NULL &&
        L->ffn_down_shexp.data != NULL) {
        mm_batch(&L->ffn_gate_shexp, b->normed, b->n_embd, b->ffn_a, b->ffw,
                 n, b);
        mm_batch(&L->ffn_up_shexp,   b->normed, b->n_embd, b->ffn_b, b->ffw,
                 n, b);
        const size_t shared_size = c->shared_expert_intermediate_size
                                     ? c->shared_expert_intermediate_size
                                     : i_size;
        if (s->lora && layer != UINT32_MAX) {
            for (size_t j = 0; j < n; j++) {
                const float *x = b->normed + j * b->n_embd;
                apply_lora_at(s, s->lora->shexp_gate_adapters, layer, x,
                              b->ffn_a + j * b->ffw);
                apply_lora_at(s, s->lora->shexp_up_adapters, layer, x,
                              b->ffn_b + j * b->ffw);
            }
        }
        for (size_t j = 0; j < n; j++) {
            oc_swiglu_inplace_f32(b->ffn_a + j * b->ffw,
                                  b->ffn_b + j * b->ffw, shared_size);
        }
        mm_batch(&L->ffn_down_shexp, b->ffn_a, b->ffw, b->gath, b->n_embd,
                 n, b);
        if (s->lora && layer != UINT32_MAX) {
            for (size_t j = 0; j < n; j++) {
                apply_lora_at(s, s->lora->shexp_down_adapters, layer,
                              b->ffn_a + j * b->ffw,
                              b->gath + j * b->n_embd);
            }
        }
        if (L->ffn_gate_inp_shexp.data != NULL) {
            /* One logit per token; rows == 1, so this is a cheap batched dot. */
            mm_batch(&L->ffn_gate_inp_shexp, b->normed, b->n_embd,
                     b->ffn_a, 1, n, b);
            for (size_t j = 0; j < n; j++) {
                const float sc = 1.0f / (1.0f + expf(-b->ffn_a[j]));
                float *g = b->gath + j * b->n_embd;
                for (size_t i = 0; i < b->n_embd; i++) g[i] *= sc;
            }
        }
        for (size_t j = 0; j < n; j++) {
            const float *src = b->gath + j * b->n_embd;
            float *dst = b->expert_out + j * b->n_embd;
            for (size_t i = 0; i < b->n_embd; i++) dst[i] += src[i];
        }
    }

    /* 8. Residual add. */
    for (size_t j = 0; j < n; j++) {
        const float *src = b->expert_out + j * b->n_embd;
        float *dst = b->x + j * b->n_embd;
        for (size_t i = 0; i < b->n_embd; i++) dst[i] += src[i];
    }
}

static void prefill_dense_ffn(OcLlamaSession *s, const OcLlamaLayer *L,
                              PrefillBuf *b, size_t n)
{
    const OcLlamaConfig *c = &s->model->cfg;
    mm_batch(&L->ffn_gate, b->normed, b->n_embd, b->ffn_a, b->ffw, n, b);
    mm_batch(&L->ffn_up,   b->normed, b->n_embd, b->ffn_b, b->ffw, n, b);
    for (size_t j = 0; j < n; j++) {
        if (c->uses_geglu) {
            oc_geglu_inplace_f32(b->ffn_a + j * b->ffw,
                                 b->ffn_b + j * b->ffw, c->n_ff);
        } else {
            oc_swiglu_inplace_f32(b->ffn_a + j * b->ffw,
                                  b->ffn_b + j * b->ffw, c->n_ff);
        }
    }
    mm_batch(&L->ffn_down, b->ffn_a, b->ffw, b->proj, b->n_embd, n, b);
    for (size_t j = 0; j < n; j++) {
        float *p = b->proj + j * b->n_embd;
        if (L->post_ffw_norm != NULL) {
            oc_rms_norm_f32(p, L->post_ffw_norm, b->gath, c->n_embd,
                            post_norm_eps(c));
            memcpy(p, b->gath, c->n_embd * sizeof(float));
        }
        float *x = b->x + j * b->n_embd;
        for (size_t i = 0; i < c->n_embd; i++) x[i] += p[i];
    }
}

/* Parallel region body for batched attention: index i encodes the (token,
 * head) pair as token = i / n_head, head = i % n_head. */
typedef struct {
    OcLlamaSession *s;
    PrefillBuf     *b;
    uint32_t        layer;
    int64_t         pos0;
    size_t          hd;
    uint32_t        n_head;
    /* qwen35 only: the fused attn_q output, whose odd half per head is the
     * sigmoid output gate. NULL on every other architecture. */
    const float    *qgate;
    /* Muse Glimmer / K2: a separate n_qo-wide gate per token, laid out
     * exactly like `q`. NULL on every other architecture. */
    const float    *mgate;
    _Atomic int     error;
    OcAttnGateKind  gate_kind;   /* function applied through mgate      */
} AttnJob;

static void attention_slice(size_t begin, size_t end, size_t tid, void *ud)
{
    (void)tid;
    AttnJob *j = (AttnJob *)ud;
    const OcLlamaLayer *GL = layer_for_attn(j->s, j->layer);
    const int compressed = use_compressed_attn(j->s, j->layer);
    uint32_t n_kv = 0, group = 1;
    if (compressed) {
        n_kv = GL->n_head_kv ? GL->n_head_kv : j->s->model->cfg.n_head_kv;
        if (n_kv == 0) n_kv = 1;
        group = j->n_head / n_kv;
        if (group == 0) group = 1;
    }
    for (size_t i = begin; i < end; i++) {
        const size_t tok = i / j->n_head;
        const uint32_t h = (uint32_t)(i % j->n_head);
        float *out = j->b->attn_out + tok * j->b->n_qo + h * j->hd;
        if (compressed) {
            uint32_t kv_head = h / group;
            OcError e = oc_compressed_kv_attention(
                j->s->kv_compress, j->layer, kv_head,
                j->b->q + tok * j->b->n_qo + h * j->hd, j->hd,
                (size_t)(j->pos0 + (int64_t)tok), out);
            if (e != OC_OK) {
                int expected = OC_OK;
                atomic_compare_exchange_strong(&j->error, &expected, (int)e);
                continue;
            }
        } else {
            attention_head_at(j->s, h, j->layer, j->pos0 + (int64_t)tok,
                              j->b->q + tok * j->b->n_qo + h * j->hd, out);
        }
        if (j->qgate != NULL) {
            const float *gate = j->qgate + tok * 2u * (size_t)j->n_head * j->hd
                              + (2u * (size_t)h + 1u) * j->hd;
            for (size_t d = 0; d < j->hd; d++)
                out[d] *= qwen35_sigmoid(gate[d]);
        } else if (j->mgate != NULL) {
            const float *gate = j->mgate + tok * j->b->n_qo + h * j->hd;
            if (j->gate_kind == OC_ATTN_GATE_SOFTPLUS_LN2) {
                oc_k2_softplus_gate_apply(out, gate, j->hd);
            } else {
                for (size_t d = 0; d < j->hd; d++)
                    out[d] *= qwen35_sigmoid(gate[d]);
            }
        }
    }
}

/* Output gate for one (token, head) of a prefill chunk: qwen35's sigmoid
 * half of the fused Q projection, or the separate Muse/K2 gate. */
static void prefill_out_gate(const AttnJob *j, size_t tok, uint32_t h,
                             float *out)
{
    if (j->qgate != NULL) {
        const float *gate = j->qgate + tok * 2u * (size_t)j->n_head * j->hd
                          + (2u * (size_t)h + 1u) * j->hd;
        for (size_t d = 0; d < j->hd; d++)
            out[d] *= qwen35_sigmoid(gate[d]);
    } else if (j->mgate != NULL) {
        const float *gate = j->mgate + tok * j->b->n_qo + h * j->hd;
        if (j->gate_kind == OC_ATTN_GATE_SOFTPLUS_LN2) {
            oc_k2_softplus_gate_apply(out, gate, j->hd);
        } else {
            for (size_t d = 0; d < j->hd; d++)
                out[d] *= qwen35_sigmoid(gate[d]);
        }
    }
}

/* Flash prefill: one task = one kv head x a block of FP_TQ query tokens.
 * All G query heads of the kv head share each K/V tile read. */
#define FP_TQ 16u

typedef struct {
    const AttnJob *aj;
    size_t cache_layer, n, G, n_kv, nb;
    float scale;
    int64_t sw;
    int64_t t_min;            /* first attended position (K2 MTP head: 1) */
} FlashPreJob;

static void flash_pre_task(size_t begin, size_t end, size_t tid, void *ud)
{
    const FlashPreJob *fj = (const FlashPreJob *)ud;
    const AttnJob *j = fj->aj;
    OcLlamaSession *s = j->s;
    const size_t hd = j->hd, G = fj->G, nb = fj->nb;
    const size_t Rmax = FP_TQ * G;
    const size_t need = 2 * Rmax * hd + Rmax * 2 +
                        oc_attn_flash_prefill_scratch(Rmax, hd);
    float *scr = (float *)oc_parallel_scratch(tid, need * sizeof(float));
    if (scr == NULL) {
        int expected = OC_OK;
        atomic_compare_exchange_strong(&((AttnJob *)j)->error, &expected,
                                       (int)OC_ERR_OOM);
        return;
    }
    float *Q = scr, *O = Q + Rmax * hd;
    int64_t *rpos = (int64_t *)(void *)(O + Rmax * hd);
    float *fs = O + Rmax * hd + Rmax * 2;
    for (size_t i = begin; i < end; i++) {
        const size_t kvh = i / nb, bi = i % nb;
        if (kvh >= fj->n_kv) break;
        /* Pair cheap and expensive (late) blocks so static slices balance. */
        const size_t blk = (bi % 2 == 0) ? bi / 2 : nb - 1 - bi / 2;
        const size_t j0 = blk * FP_TQ;
        const size_t j1 = j0 + FP_TQ < fj->n ? j0 + FP_TQ : fj->n;
        const size_t R = (j1 - j0) * G;
        for (size_t tok = j0; tok < j1; tok++) {
            for (size_t g = 0; g < G; g++) {
                const size_t r = (tok - j0) * G + g;
                const size_t h = kvh * G + g;
                flash_prep_q(s, j->b->q + tok * j->b->n_qo + h * hd, hd,
                             fj->scale, Q + r * hd);
                rpos[r] = j->pos0 + (int64_t)tok;
            }
        }
        OcKvView v = kv_view_for(s, fj->cache_layer, kvh, hd,
                                 j->pos0 + (int64_t)fj->n - 1);
        v.t_min = fj->t_min;
        oc_attn_flash_prefill(&v, Q, R, rpos, fj->sw, O, fs);
        for (size_t tok = j0; tok < j1; tok++) {
            for (size_t g = 0; g < G; g++) {
                const size_t r = (tok - j0) * G + g;
                const uint32_t h = (uint32_t)(kvh * G + g);
                float *out = j->b->attn_out + tok * j->b->n_qo + h * hd;
                if (s->kv_type == OC_KV_RQ)
                    oc_kvrq_unrotate(&s->kv_rq->rot, O + r * hd, out);
                else
                    memcpy(out, O + r * hd, hd * sizeof(float));
                prefill_out_gate(j, tok, h, out);
            }
        }
    }
}

/* Attention for a whole prefill chunk. Flash (all cache types) unless the
 * legacy path is forced or the compressed facade owns the layer. */
static OcError prefill_attention(AttnJob *aj, size_t n)
{
    OcLlamaSession *s = aj->s;
    const OcLlamaConfig *c = &s->model->cfg;
    const OcLlamaLayer *GL = layer_for_attn(s, aj->layer);
    if (use_compressed_attn(s, aj->layer) ||
        (attn_legacy() && s->kv_type != OC_KV_RQ)) {
        oc_parallel_for(n * aj->n_head, attention_slice, aj);
        return (OcError)atomic_load(&aj->error);
    }
    const uint32_t n_kv = GL->n_head_kv ? GL->n_head_kv : c->n_head_kv;
    int64_t sw = 0;
    if (GL->sliding_window > 0) {
        sw = (int64_t)GL->sliding_window;
    } else if (!c->uses_gemma4 && c->layer_is_swa == NULL &&
               c->sliding_window > 0 && c->sliding_window_pattern > 1 &&
               aj->layer % c->sliding_window_pattern == 1) {
        sw = (int64_t)c->sliding_window;
    }
    FlashPreJob fj = {
        .aj = aj,
        .cache_layer = (c->is_qwen35 || c->is_qwen4exp) ? GL->kv_cache_index
                                                      : aj->layer,
        .n = n,
        .G = aj->n_head / n_kv,
        .n_kv = n_kv,
        .nb = (n + FP_TQ - 1) / FP_TQ,
        .scale = (c->attn_scale > 0.0f) ? c->attn_scale
                                        : (1.0f / sqrtf((float)aj->hd)),
        .sw = sw,
        /* K2 MTP layer: slot 0 has no entry (see attention_head_at). */
        .t_min = (aj->layer >= c->n_layer && (c->is_k2 || c->is_qwen4exp)) ? 1 : 0,
    };
    oc_parallel_for(fj.n_kv * fj.nb, flash_pre_task, &fj);
    return (OcError)atomic_load(&aj->error);
}

/* Few-row attention (speculative verify, MTP catch-up): one task per KV
 * head sweeps that head's cache ONCE for every (row, grouped query head)
 * pair, instead of once per pair as attention_slice does. At long context
 * the per-pair sweep reads the cache n_rows * group times. Arithmetic per
 * query is the decode kernel's (same online-softmax order), so results are
 * bit-identical to attention_head_at: the rescale is skipped only when the
 * running max is unchanged, where the decode kernel scales by expf(0) = 1
 * exactly, and a new max contributes expf(0) = 1 exactly. That halves the
 * expf calls and drops almost every full-vector rescale. */
#define OC_FEW_ROWS_MAX 8u
#define OC_FEW_Q_MAX    64u

typedef struct {
    OcLlamaSession *s;
    PrefillBuf     *b;
    uint32_t        layer;
    int64_t         pos0;
    size_t          n;
    size_t          hd;
    uint32_t        n_head, n_kv, group;
    int64_t         start;
    float           scale;
    const float    *mgate;
    OcAttnGateKind  gate_kind;
} FewRowsAttnJob;

static void attention_few_rows_slice(size_t begin, size_t end, size_t tid,
                                     void *ud)
{
    (void)tid;
    const FewRowsAttnJob *j = (const FewRowsAttnJob *)ud;
    const OcLlamaSession *s = j->s;
    const OcLlamaConfig *c = &s->model->cfg;
    const size_t hd = j->hd, kv_row = s->kv_row_floats;
    const bool q8 = s->kv_type == OC_KV_Q8;
    const size_t sc_stride = c->n_head_kv;
    for (size_t kvh = begin; kvh < end; kvh++) {
        const float *qs[OC_FEW_Q_MAX];
        float *outs[OC_FEW_Q_MAX];
        float run_max[OC_FEW_Q_MAX], run_sum[OC_FEW_Q_MAX];
        int64_t qpos[OC_FEW_Q_MAX];
        size_t nq = 0;
        for (size_t t = 0; t < j->n; t++) {
            for (uint32_t g = 0; g < j->group; g++) {
                const uint32_t h = (uint32_t)kvh * j->group + g;
                qs[nq] = j->b->q + t * j->b->n_qo + (size_t)h * hd;
                outs[nq] = j->b->attn_out + t * j->b->n_qo + (size_t)h * hd;
                run_max[nq] = -INFINITY;
                run_sum[nq] = 0.0f;
                qpos[nq] = j->pos0 + (int64_t)t;
                for (size_t i = 0; i < hd; i++) outs[nq][i] = 0.0f;
                nq++;
            }
        }
        const size_t kv_off = (size_t)j->layer * c->n_ctx * kv_row + kvh * hd;
        const size_t sc_base = (size_t)j->layer * c->n_ctx * sc_stride + kvh;
        const int64_t last = j->pos0 + (int64_t)j->n - 1;
        for (int64_t t = j->start; t <= last; t++) {
            /* Rows are ordered by position, so the queries that may see
             * position t are a suffix of the list. */
            const size_t first = t <= j->pos0 ? 0
                               : (size_t)(t - j->pos0) * j->group;
            if (q8) {
                const int8_t *kq = s->kv_k_q + kv_off + (size_t)t * kv_row;
                const int8_t *vq = s->kv_v_q + kv_off + (size_t)t * kv_row;
                const float ks = s->kv_k_scale[sc_base + (size_t)t * sc_stride];
                const float vs = s->kv_v_scale[sc_base + (size_t)t * sc_stride];
                for (size_t q = first; q < nq; q++) {
                    float score = oc_attn_dot_q8(qs[q], kq, hd) * ks * j->scale;
                    if (score > run_max[q]) {
                        float ef = expf(run_max[q] - score);
                        oc_attn_scale_f32(outs[q], ef, hd);
                        oc_attn_axpy_q8(outs[q], vq, vs, hd);
                        run_sum[q] = run_sum[q] * ef + 1.0f;
                        run_max[q] = score;
                    } else {
                        float es = expf(score - run_max[q]);
                        oc_attn_axpy_q8(outs[q], vq, es * vs, hd);
                        run_sum[q] += es;
                    }
                }
            } else {
                const float *kt = s->kv_k + kv_off + (size_t)t * kv_row;
                const float *vt = s->kv_v + kv_off + (size_t)t * kv_row;
                for (size_t q = first; q < nq; q++) {
                    float score = oc_attn_dot_f32(qs[q], kt, hd) * j->scale;
                    if (score > run_max[q]) {
                        float ef = expf(run_max[q] - score);
                        oc_attn_scale_f32(outs[q], ef, hd);
                        oc_attn_axpy_f32(outs[q], vt, 1.0f, hd);
                        run_sum[q] = run_sum[q] * ef + 1.0f;
                        run_max[q] = score;
                    } else {
                        float es = expf(score - run_max[q]);
                        oc_attn_axpy_f32(outs[q], vt, es, hd);
                        run_sum[q] += es;
                    }
                }
            }
        }
        for (size_t q = 0; q < nq; q++) {
            (void)qpos[q];
            if (run_sum[q] > 0.0f)
                oc_attn_scale_f32(outs[q], 1.0f / run_sum[q], hd);
            if (j->mgate != NULL) {
                const size_t t = q / j->group;
                const uint32_t h = (uint32_t)kvh * j->group +
                                   (uint32_t)(q % j->group);
                const float *gate = j->mgate + t * j->b->n_qo + (size_t)h * hd;
                if (j->gate_kind == OC_ATTN_GATE_SOFTPLUS_LN2) {
                    oc_k2_softplus_gate_apply(outs[q], gate, hd);
                } else {
                    for (size_t d = 0; d < hd; d++)
                        outs[q][d] *= qwen35_sigmoid(gate[d]);
                }
            }
        }
    }
}

/* Whether attention_few_rows_slice can replace attention_slice here: plain
 * full-attention layers on the dense f32/q8 cache only. */
static bool few_rows_attention_ok(const OcLlamaSession *s, uint32_t layer,
                                  size_t n)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const OcLlamaLayer *GL = layer_for_attn(s, layer);
    if (n < 1 || n > OC_FEW_ROWS_MAX || use_compressed_attn(s, layer)) return false;
    if (s->kv_type != OC_KV_F32 && s->kv_type != OC_KV_Q8) return false;
    if (c->is_qwen35 || c->is_qwen4exp || c->uses_mla || c->uses_gemma4)
        return false;
    if (GL->sliding_window > 0 || c->sliding_window > 0) return false;
    const uint32_t n_kv = GL->n_head_kv ? GL->n_head_kv : c->n_head_kv;
    if (n_kv == 0 || c->n_head % n_kv != 0) return false;
    return n * (c->n_head / n_kv) <= OC_FEW_Q_MAX;
}

/* Whether a few-row chunk on the RQ cache can run as per-row decode
 * attention (attention_decode_flash): plain full-attention layers whose
 * rows fit the ring headroom. */
static bool few_rows_rq_ok(const OcLlamaSession *s, uint32_t layer, size_t n)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const OcLlamaLayer *GL = layer_for_attn(s, layer);
    if (s->kv_type != OC_KV_RQ || s->kv_rq == NULL) return false;
    if (n < 1 || n > OC_FEW_ROWS_MAX || use_compressed_attn(s, layer)) return false;
    if (s->kv_rq->ring > 0 && n > (size_t)s->kv_rq->p.ring_extra + 1u) return false;
    if (c->is_qwen35 || c->uses_mla || c->uses_gemma4) return false;
    if (GL->sliding_window > 0 || c->sliding_window > 0) return false;
    const uint32_t n_kv = GL->n_head_kv ? GL->n_head_kv : c->n_head_kv;
    return n_kv > 0 && c->n_head % n_kv == 0;
}

/* Per-token half of a qwen35 full-attention layer: split Q out of the fused
 * attn_q output, per-head QK RMSNorm, partial RoPE, then the KV cache store. */
typedef struct {
    OcLlamaSession     *s;
    PrefillBuf         *b;
    const OcLlamaLayer *L;
    int64_t             pos0;
    size_t              hd, kvdim;
    uint32_t            n_head, n_head_kv;
    uint32_t            kv_scale_stride;   /* cfg.n_head_kv: kv scale row */
    size_t              qdim;
    float               eps;
    uint32_t            n_ctx;
    uint32_t            rope_len;         /* min(L->rope_dim, hd)          */
    float               yarn_factor;      /* 0 or <=1 means plain RoPE   */
    uint32_t            yarn_orig_ctx;
    int                 norm_pairs;       /* qwen4exp interleaved RoPE    */
} Qwen35QkJob;

static void qwen35_qk_slice(size_t begin, size_t end, size_t tid, void *ud)
{
    const Qwen35QkJob *j = (const Qwen35QkJob *)ud;
    OcLlamaSession *s = j->s;
    PrefillBuf *b = j->b;
    const OcLlamaLayer *L = j->L;
    const size_t hd = j->hd;
    float *tmp = (float *)oc_parallel_scratch(tid, 3 * hd * sizeof(float));
    if (tmp == NULL) return;

    for (size_t t = begin; t < end; t++) {
        const float *packed = b->q35_qgate + t * 2u * j->qdim;
        float *q = b->q + t * b->n_qo;
        float *k = b->k_buf + t * b->kv_row;
        const int64_t pos = j->pos0 + (int64_t)t;
        const float *rs = NULL;
        const float *rc =
            (j->yarn_factor > 1.0f && j->yarn_orig_ctx > 0)
                ? NULL
                : rope_row_peek(s, L->rope_theta, j->rope_len, pos, &rs);
        for (uint32_t h = 0; h < j->n_head; h++) {
            float *qh = q + (size_t)h * hd;
            memcpy(qh, packed + 2u * (size_t)h * hd, hd * sizeof(float));
            oc_rms_norm_f32(qh, L->attn_q_norm, tmp, hd, j->eps);
            memcpy(qh, tmp, hd * sizeof(float));
            /* Same YaRN treatment as the per-token path above, so
             * prefill and decode agree on every position. */
            if (rc != NULL) {
                if (j->norm_pairs)
                    rope_apply_interleaved(qh, j->rope_len / 2u, rc, rs);
                else
                    rope_apply_pairs(qh, j->rope_len / 2u, rc, rs);
            } else {
                oc_apply_rope_yarn_scaled_f32(qh, qh, hd, L->rope_dim, pos,
                                              L->rope_theta, j->yarn_factor,
                                              j->yarn_orig_ctx, -1.0f);
            }
        }
        for (uint32_t h = 0; h < j->n_head_kv; h++) {
            float *kh = k + (size_t)h * hd;
            oc_rms_norm_f32(kh, L->attn_k_norm, tmp, hd, j->eps);
            memcpy(kh, tmp, hd * sizeof(float));
            if (rc != NULL) {
                if (j->norm_pairs)
                    rope_apply_interleaved(kh, j->rope_len / 2u, rc, rs);
                else
                    rope_apply_pairs(kh, j->rope_len / 2u, rc, rs);
            } else {
                oc_apply_rope_yarn_scaled_f32(kh, kh, hd, L->rope_dim, pos,
                                              L->rope_theta, j->yarn_factor,
                                              j->yarn_orig_ctx, -1.0f);
            }
        }
        /* The RQ cache is stored in position order after the parallel
         * region: a store that completes a centering page encodes the whole
         * page from the exact ring, so every earlier position of the page
         * must already be there (and ring slots must not be raced). */
        if (s->kv_type == OC_KV_RQ) continue;
        const float *v = b->v_buf + t * b->kv_row;
        kv_store_pos(s, L->kv_cache_index, pos, k, v, tmp + hd);
    }
}

static void prefill_qwen35_ffn(OcLlamaSession *s, const OcLlamaLayer *L,
                               PrefillBuf *b, size_t n)
{
    const OcLlamaConfig *c = &s->model->cfg;
    for (size_t j = 0; j < n; j++)
        oc_rms_norm_f32(b->x + j * b->n_embd, L->post_attention_norm,
                        b->normed + j * b->n_embd, c->n_embd,
                        c->rms_norm_eps);
    /* Dense when the layer has no router — Qwen3.6-27B (arch qwen35) ships a
     * plain SwiGLU FFN on every block, MoE variants (qwen35moe) a routed one. */
    if (c->num_experts > 0 && L->ffn_gate_inp.data != NULL &&
        L->ffn_gate_exps.data != NULL) {
        prefill_moe_ffn(s, L, b, n);
    } else {
        prefill_dense_ffn(s, L, b, n);
    }
}

static OcError prefill_qwen35_recurrent(OcLlamaSession *s, uint32_t layer,
                                        PrefillBuf *b, size_t n)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const OcLlamaLayer *L = &s->model->layers[layer];
    const size_t key_dim = (size_t)c->ssm_group_count * c->ssm_state_size;
    const size_t conv_dim = 2u * key_dim + c->ssm_inner_size;

    double t_n0 = oc_clock_mono_sec();
    for (size_t j = 0; j < n; j++)
        oc_rms_norm_f32(b->x + j * b->n_embd, L->attn_norm,
                        b->normed + j * b->n_embd, c->n_embd,
                        c->rms_norm_eps);
    g_pf_t.norm += oc_clock_mono_sec() - t_n0;

    double t_q0 = oc_clock_mono_sec();
    mm_batch(&L->attn_qkv, b->normed, b->n_embd, b->q35_rqkv, conv_dim, n, b);
    mm_batch(&L->attn_gate, b->normed, b->n_embd, b->q35_rgate,
             c->ssm_inner_size, n, b);
    mm_batch(&L->ssm_beta, b->normed, b->n_embd, b->q35_rbeta,
             c->ssm_value_heads, n, b);
    mm_batch(&L->ssm_alpha, b->normed, b->n_embd, b->q35_ralpha,
             c->ssm_value_heads, n, b);
    if (s->lora) {
        for (size_t j = 0; j < n; j++) {
            const float *x = b->normed + j * b->n_embd;
            apply_lora_at(s, s->lora->ssm_qkv_adapters, layer, x,
                          b->q35_rqkv + j * conv_dim);
            apply_lora_at(s, s->lora->ssm_gate_adapters, layer, x,
                          b->q35_rgate + j * c->ssm_inner_size);
            apply_lora_at(s, s->lora->ssm_beta_adapters, layer, x,
                          b->q35_rbeta + j * c->ssm_value_heads);
            apply_lora_at(s, s->lora->ssm_alpha_adapters, layer, x,
                          b->q35_ralpha + j * c->ssm_value_heads);
        }
    }
    g_pf_t.qkv += oc_clock_mono_sec() - t_q0;

    const OcQwen35DeltaParams params = {
        .conv_weight = (const float *)L->ssm_conv1d.data,
        .conv_weight_len = L->ssm_conv1d.rows * L->ssm_conv1d.cols,
        .ssm_a = (const float *)L->ssm_a.data,
        .ssm_a_len = L->ssm_a.rows * L->ssm_a.cols,
        .dt_bias = (const float *)L->ssm_dt_bias.data,
        .dt_bias_len = L->ssm_dt_bias.rows * L->ssm_dt_bias.cols,
        .norm_weight = (const float *)L->ssm_norm.data,
        .norm_weight_len = L->ssm_norm.rows * L->ssm_norm.cols,
        .norm_eps = c->rms_norm_eps,
    };
    double t_d0 = oc_clock_mono_sec();
    for (size_t j = 0; j < n; j++) {
        const OcQwen35DeltaInput input = {
            .qkv = b->q35_rqkv + j * conv_dim,
            .qkv_len = conv_dim,
            .gate = b->q35_rgate + j * c->ssm_inner_size,
            .gate_len = c->ssm_inner_size,
            .beta = b->q35_rbeta + j * c->ssm_value_heads,
            .beta_len = c->ssm_value_heads,
            .alpha = b->q35_ralpha + j * c->ssm_value_heads,
            .alpha_len = c->ssm_value_heads,
        };
        OcError e = oc_qwen35_delta_step(
            &s->qwen35_delta[layer], &params, &input,
            s->qwen35_conv_output, conv_dim,
            b->q35_delta + j * c->ssm_inner_size, c->ssm_inner_size);
        if (e != OC_OK) return e;
    }
    g_pf_t.attn += oc_clock_mono_sec() - t_d0;
    double t_p0 = oc_clock_mono_sec();
    mm_batch(&L->ssm_out, b->q35_delta, c->ssm_inner_size,
             b->proj, b->n_embd, n, b);
    if (s->lora) {
        for (size_t j = 0; j < n; j++) {
            apply_lora_at(s, s->lora->ssm_out_adapters, layer,
                          b->q35_delta + j * c->ssm_inner_size,
                          b->proj + j * b->n_embd);
        }
    }
    for (size_t j = 0; j < n; j++) {
        float *x = b->x + j * b->n_embd;
        const float *p = b->proj + j * b->n_embd;
        for (size_t i = 0; i < b->n_embd; i++) x[i] += p[i];
    }
    g_pf_t.proj += oc_clock_mono_sec() - t_p0;
    double t_f0 = oc_clock_mono_sec();
    prefill_qwen35_ffn(s, L, b, n);
    g_pf_t.expert_mm += oc_clock_mono_sec() - t_f0;
    return OC_OK;
}

static void prefill_qwen35_attention(OcLlamaSession *s, uint32_t layer,
                                     PrefillBuf *b, size_t n, int64_t pos0)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const OcLlamaLayer *L = &s->model->layers[layer];
    const size_t hd = L->head_dim;
    const size_t qdim = (size_t)c->n_head * hd;
    const size_t kvdim = (size_t)L->n_head_kv * hd;

    for (size_t j = 0; j < n; j++)
        oc_rms_norm_f32(b->x + j * b->n_embd, L->attn_norm,
                        b->normed + j * b->n_embd, c->n_embd,
                        c->rms_norm_eps);
    mm_batch(&L->attn_q, b->normed, b->n_embd, b->q35_qgate,
             2u * qdim, n, b);
    mm_batch(&L->attn_k, b->normed, b->n_embd, b->k_buf, b->kv_row, n, b);
    mm_batch(&L->attn_v, b->normed, b->n_embd, b->v_buf, b->kv_row, n, b);
    if (s->lora) {
        for (size_t j = 0; j < n; j++) {
            const float *x = b->normed + j * b->n_embd;
            apply_lora_at(s, s->lora->q_adapters, layer, x,
                          b->q35_qgate + j * 2u * qdim);
            apply_lora_at(s, s->lora->k_adapters, layer, x,
                          b->k_buf + j * b->kv_row);
            apply_lora_at(s, s->lora->v_adapters, layer, x,
                          b->v_buf + j * b->kv_row);
        }
    }

    /* Per-token QK-norm + RoPE + KV store. Every token is independent, and at
     * a 512-token chunk this is 512*24 head-sized RMSNorms — enough that
     * running it on one thread showed up as half the cost of the whole
     * full-attention layer. Each worker needs its own head-sized scratch, so
     * reserve it up front (a failure inside the region could not be reported)
     * and fall back to serial if the pool cannot provide it. */
    const uint32_t qk_rope_len =
        L->rope_dim > hd ? (uint32_t)hd : L->rope_dim;
    /* Workers can only read the rope table — fill every row this region
     * needs now, on the calling thread, while still serial. */
    const float *rs0;
    if (!(c->yarn_factor > 1.0f && c->yarn_orig_ctx > 0))
        (void)rope_row(s, L->rope_theta, qk_rope_len,
                       pos0 + (int64_t)n - 1, &rs0);
    Qwen35QkJob qjob = { s, b, L, pos0, hd, kvdim, c->n_head, L->n_head_kv,
                         c->n_head_kv, (size_t)qdim, c->rms_norm_eps,
                         c->n_ctx, qk_rope_len,
                         c->yarn_factor, c->yarn_orig_ctx,
                         c->rope_norm_pairs };
    const size_t qk_scratch = hd * sizeof(float);
    bool qk_serial = false;
    const size_t nt = oc_parallel_n_threads();
    for (size_t t = 0; t < nt; t++) {
        if (oc_parallel_scratch(t, qk_scratch) == NULL) { qk_serial = true; break; }
    }
    if (qk_serial) qwen35_qk_slice(0, n, 0, &qjob);
    else           oc_parallel_for(n, qwen35_qk_slice, &qjob);
    if (s->kv_type == OC_KV_RQ)
        for (size_t t = 0; t < n; t++)
            kv_store_pos(s, L->kv_cache_index, pos0 + (int64_t)t,
                         b->k_buf + t * b->kv_row, b->v_buf + t * b->kv_row,
                         b->dequant_temp);

    /* attention_slice applies the sigmoid output gate per head, so the gating
     * rides along on the same parallel region instead of a serial sweep. */
    AttnJob ajob = { s, b, layer, pos0, hd, c->n_head, b->q35_qgate, NULL, OC_OK,
                     OC_ATTN_GATE_SIGMOID };
    (void)prefill_attention(&ajob, n);
    mm_batch(&L->attn_output, b->attn_out, b->n_qo,
             b->proj, b->n_embd, n, b);
    if (s->lora) {
        for (size_t j = 0; j < n; j++) {
            apply_lora_at(s, s->lora->o_adapters, layer,
                          b->attn_out + j * b->n_qo,
                          b->proj + j * b->n_embd);
        }
    }
    for (size_t j = 0; j < n; j++) {
        float *x = b->x + j * b->n_embd;
        const float *p = b->proj + j * b->n_embd;
        for (size_t i = 0; i < b->n_embd; i++) x[i] += p[i];
    }
    prefill_qwen35_ffn(s, L, b, n);
}

/* Scale + softcap exactly as the per-token lm_head path does. */
static void logits_post(const OcLlamaConfig *c, float *lg)
{
    if (c->logit_scale > 0.0f && c->logit_scale != 1.0f) {
        const float ls = c->logit_scale;
        for (size_t i = 0; i < c->vocab_size; i++) lg[i] *= ls;
    }
    if (c->logit_softcap > 0.0f) {
        const float cap = c->logit_softcap;
        const float inv = 1.0f / cap;
        for (size_t i = 0; i < c->vocab_size; i++)
            lg[i] = tanhf(lg[i] * inv) * cap;
    }
}

/* Logits for chunk-local tokens of a prefill chunk are emitted in
 * sub-batches so the lm_head weights are read once per sub-batch. */
#define PF_LOGIT_BATCH 32u

/* ─── qwen4exp batched prefill ──────────────────────────────────────────
 *
 * Same math as forward_layer_qwen4exp(), but every weight read is batched
 * over the chunk: projections run as one mm_batch over all n rows and the
 * routed experts are faulted and grouped once per layer — the difference
 * that matters when the expert weights live on disk. The sequential pieces
 * (delta-net state step, PLE conv history, the hc residual streams) still
 * walk tokens in order; only the weight-bound work batches.
 *
 * b->x is reused as the narrow block accumulator: hc_mix writes the
 * sublayer input into b->normed, the sublayer's own "x += out" tail builds
 * the block output in the zeroed b->x, and hc_combine folds it back into
 * the hc_mult streams of b->hcx. */

/* Batched hc_mix: b->normed[j] = mix(hcx[j]) and b->hc_inj[j] = inject
 * logits, for n tokens. */
static void q4e_hc_mix_batch(OcLlamaSession *s, PrefillBuf *b, size_t n,
                             const float *norm_w, const OcWeightView *down,
                             const OcWeightView *up,
                             const OcWeightView *inject_w)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const size_t D = c->n_embd;
    const uint32_t H = c->hc_mult;
    const size_t hc_dim = (size_t)H * D;
    const size_t lr = c->hc_low_rank;
    const float inv_h = 1.0f / (float)H;

    for (size_t j = 0; j < n; j++)
        q4e_norm_streams(c, b->hcx + j * hc_dim, norm_w,
                         b->hc_xn + j * hc_dim);
    mm_batch(down, b->hc_xn, hc_dim, b->hc_lo, lr, n, b);
    for (size_t i = 0; i < n * lr; i++) {
        const float lo = b->hc_lo[i] * inv_h;
        b->hc_lo[i] = lo * qwen35_sigmoid(lo);          /* silu */
    }
    mm_batch(up, b->hc_lo, lr, b->hc_gate, hc_dim, n, b);
    for (size_t j = 0; j < n; j++) {
        float *out = b->normed + j * D;
        memset(out, 0, D * sizeof(float));
        for (uint32_t cc = 0; cc < H; cc++) {
            const float *xn = b->hc_xn + j * hc_dim + (size_t)cc * D;
            const float *gt = b->hc_gate + j * hc_dim + (size_t)cc * D;
            for (size_t e = 0; e < D; e++)
                out[e] += xn[e] * qwen35_sigmoid(gt[e]);
        }
        for (size_t e = 0; e < D; e++) out[e] *= inv_h;
    }
    if (inject_w != NULL && inject_w->data != NULL)
        mm_batch(inject_w, b->hc_xn, hc_dim, b->hc_inj, H, n, b);
    else
        memset(b->hc_inj, 0, n * H * sizeof(float));
}

/* Batched hc_combine: hcx[j][c][e] += x[j][e] * 2·sigmoid(hc_inj[j][c]/H). */
static void q4e_hc_combine_batch(const OcLlamaConfig *c, PrefillBuf *b,
                                 size_t n)
{
    const size_t hc_dim = (size_t)c->hc_mult * c->n_embd;
    for (size_t j = 0; j < n; j++)
        q4e_hc_combine_row(c, b->hcx + j * hc_dim, b->x + j * b->n_embd,
                           b->hc_inj + j * c->hc_mult);
}

/* Recurrent delta-net sublayer over the chunk: batched projections, then
 * the sequential state step per token (same order as decode), then the
 * batched output projection. qwen4exp gates the delta output with sigmoid
 * where qwen35 uses silu. */
static OcError prefill_qwen4exp_recurrent(OcLlamaSession *s, uint32_t layer,
                                          PrefillBuf *b, size_t n)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const OcLlamaLayer *L = &s->model->layers[layer];
    const size_t key_dim = (size_t)c->ssm_group_count * c->ssm_state_size;
    const size_t conv_dim = 2u * key_dim + c->ssm_inner_size;

    mm_batch(&L->attn_qkv, b->normed, b->n_embd, b->q35_rqkv, conv_dim, n, b);
    mm_batch(&L->attn_gate, b->normed, b->n_embd, b->q35_rgate,
             c->ssm_inner_size, n, b);
    mm_batch(&L->ssm_beta, b->normed, b->n_embd, b->q35_rbeta,
             c->ssm_value_heads, n, b);
    mm_batch(&L->ssm_alpha, b->normed, b->n_embd, b->q35_ralpha,
             c->ssm_value_heads, n, b);

    const OcQwen35DeltaParams params = {
        .conv_weight = (const float *)L->ssm_conv1d.data,
        .conv_weight_len = L->ssm_conv1d.rows * L->ssm_conv1d.cols,
        .ssm_a = (const float *)L->ssm_a.data,
        .ssm_a_len = L->ssm_a.rows * L->ssm_a.cols,
        .dt_bias = (const float *)L->ssm_dt_bias.data,
        .dt_bias_len = L->ssm_dt_bias.rows * L->ssm_dt_bias.cols,
        .norm_weight = (const float *)L->ssm_norm.data,
        .norm_weight_len = L->ssm_norm.rows * L->ssm_norm.cols,
        .norm_eps = c->rms_norm_eps,
        .sigmoid_gate = true,
    };
    for (size_t j = 0; j < n; j++) {
        const OcQwen35DeltaInput input = {
            .qkv = b->q35_rqkv + j * conv_dim,
            .qkv_len = conv_dim,
            .gate = b->q35_rgate + j * c->ssm_inner_size,
            .gate_len = c->ssm_inner_size,
            .beta = b->q35_rbeta + j * c->ssm_value_heads,
            .beta_len = c->ssm_value_heads,
            .alpha = b->q35_ralpha + j * c->ssm_value_heads,
            .alpha_len = c->ssm_value_heads,
        };
        OcError e = oc_qwen35_delta_step(
            &s->qwen35_delta[layer], &params, &input,
            s->qwen35_conv_output, conv_dim,
            b->q35_delta + j * c->ssm_inner_size, c->ssm_inner_size);
        if (e != OC_OK) return e;
        /* MTP verify: snapshot this layer's post-row state so the
         * accepted-prefix rollback can restore it exactly. Regions are
         * disjoint across (layer, row). */
        if (s->q4e_snap != NULL) {
            const OcQwen35DeltaState *st = &s->qwen35_delta[layer];
            memcpy(s->q4e_snap->conv + j * s->q4e_snap->conv_total +
                       L->state_index * st->conv_state_len,
                   st->conv_state, st->conv_state_len * sizeof(float));
            memcpy(s->q4e_snap->recr + j * s->q4e_snap->recr_total +
                       L->state_index * st->recurrent_state_len,
                   st->recurrent_state,
                   st->recurrent_state_len * sizeof(float));
        }
    }
    mm_batch(&L->ssm_out, b->q35_delta, c->ssm_inner_size,
             b->proj, b->n_embd, n, b);
    for (size_t j = 0; j < n; j++) {
        float *x = b->x + j * b->n_embd;
        const float *p = b->proj + j * b->n_embd;
        for (size_t i = 0; i < b->n_embd; i++) x[i] += p[i];
    }
    return OC_OK;
}

/* Full-attention sublayer over the chunk: fused Q+gate projection, QK-norm
 * + interleaved RoPE + KV store per token, then flash prefill attention
 * with the sigmoid output gate riding on the same parallel region. */
static OcError prefill_qwen4exp_attention(OcLlamaSession *s, uint32_t layer,
                                          PrefillBuf *b, size_t n,
                                          int64_t pos0)
{
    const OcLlamaConfig *c = &s->model->cfg;
    /* layer == n_layer resolves to the MTP/nextn block so the draft head
     * shares this path. */
    const OcLlamaLayer *L = layer_for_attn(s, layer);
    const size_t hd = L->head_dim;
    const size_t qdim = (size_t)c->n_head * hd;
    const size_t kvdim = (size_t)L->n_head_kv * hd;

    mm_batch(&L->attn_q, b->normed, b->n_embd, b->q35_qgate,
             2u * qdim, n, b);
    mm_batch(&L->attn_k, b->normed, b->n_embd, b->k_buf, b->kv_row, n, b);
    mm_batch(&L->attn_v, b->normed, b->n_embd, b->v_buf, b->kv_row, n, b);

    const uint32_t qk_rope_len =
        L->rope_dim > hd ? (uint32_t)hd : L->rope_dim;
    const float *rs0;
    if (!(c->yarn_factor > 1.0f && c->yarn_orig_ctx > 0))
        (void)rope_row(s, L->rope_theta, qk_rope_len,
                       pos0 + (int64_t)n - 1, &rs0);
    Qwen35QkJob qjob = { s, b, L, pos0, hd, kvdim, c->n_head, L->n_head_kv,
                         c->n_head_kv, (size_t)qdim, c->rms_norm_eps,
                         c->n_ctx, qk_rope_len,
                         c->yarn_factor, c->yarn_orig_ctx,
                         c->rope_norm_pairs };
    const size_t qk_scratch = 3 * hd * sizeof(float);
    bool qk_serial = false;
    const size_t nt = oc_parallel_n_threads();
    for (size_t t = 0; t < nt; t++) {
        if (oc_parallel_scratch(t, qk_scratch) == NULL) {
            qk_serial = true;
            break;
        }
    }
    if (qk_serial) qwen35_qk_slice(0, n, 0, &qjob);
    else           oc_parallel_for(n, qwen35_qk_slice, &qjob);
    if (s->kv_type == OC_KV_RQ)
        for (size_t t = 0; t < n; t++)
            kv_store_pos(s, L->kv_cache_index, pos0 + (int64_t)t,
                         b->k_buf + t * b->kv_row, b->v_buf + t * b->kv_row,
                         b->dequant_temp);

    AttnJob ajob = { s, b, layer, pos0, hd, c->n_head, b->q35_qgate, NULL,
                     OC_OK, OC_ATTN_GATE_SIGMOID };
    const OcError ae = prefill_attention(&ajob, n);
    if (ae != OC_OK) return ae;
    mm_batch(&L->attn_output, b->attn_out, b->n_qo,
             b->proj, b->n_embd, n, b);
    for (size_t j = 0; j < n; j++) {
        float *x = b->x + j * b->n_embd;
        const float *p = b->proj + j * b->n_embd;
        for (size_t i = 0; i < b->n_embd; i++) x[i] += p[i];
    }
    return OC_OK;
}

static OcError prefill_qwen4exp_layer(OcLlamaSession *s, uint32_t layer,
                                      PrefillBuf *b, size_t n, int64_t pos0)
{
    const OcLlamaConfig *c = &s->model->cfg;
    const OcLlamaLayer *L = &s->model->layers[layer];
    const size_t hc_dim = (size_t)c->hc_mult * c->n_embd;

    if (c->ple_enabled && layer == c->ple_layer) {
        /* Sequential: the conv ring and the eos-cut context both depend on
         * token order. Same rule as decode — a predecessor that is missing
         * or is itself EOS cuts every older entry. */
        uint32_t ctx[OC_Q4E_PLE_MAX_NGRAM];
        for (size_t j = 0; j < n; j++) {
            const int64_t pos = pos0 + (int64_t)j;
            ctx[0] = b->toks[j];
            bool cut = false;
            for (uint32_t t = 1; t < c->ple_ngram; t++) {
                const bool have = (pos >= (int64_t)t);
                const uint32_t tok = !have ? c->ple_eos
                    : ((int64_t)t <= (int64_t)j) ? b->toks[j - t]
                    : s->ple_hist[t - 1u - j];
                if (cut || !have || tok == c->ple_eos) {
                    ctx[t] = c->ple_eos;
                    cut = true;
                } else {
                    ctx[t] = tok;
                }
            }
            q4e_ple_ctx(s, L, b->hcx + j * hc_dim, ctx);
            if (s->q4e_snap != NULL && s->q4e_snap->ple != NULL)
                memcpy(s->q4e_snap->ple + j * s->q4e_snap->ple_floats,
                       s->ple_conv_state,
                       s->q4e_snap->ple_floats * sizeof(float));
        }
    }

    memset(b->x, 0, n * b->n_embd * sizeof(float));
    q4e_hc_mix_batch(s, b, n, L->hc_attn_norm, &L->hc_attn_down,
                     &L->hc_attn_up, &L->hc_attn_inject);
    OcError e = (L->kind == OC_LLAMA_LAYER_QWEN35_RECURRENT)
              ? prefill_qwen4exp_recurrent(s, layer, b, n)
              : prefill_qwen4exp_attention(s, layer, b, n, pos0);
    if (e != OC_OK) return e;
    q4e_hc_combine_batch(c, b, n);

    memset(b->x, 0, n * b->n_embd * sizeof(float));
    q4e_hc_mix_batch(s, b, n, L->hc_ffn_norm, &L->hc_ffn_down,
                     &L->hc_ffn_up, &L->hc_ffn_inject);
    prefill_moe_ffn(s, L, b, n);
    q4e_hc_combine_batch(c, b, n);
    return OC_OK;
}

/* The output-side hc mix for one hcx row (the output_norm replacement),
 * into a D-wide vector ready for the lm_head matvec. */
static void q4e_out_norm_row(OcLlamaSession *s, const float *resid,
                             float *out)
{
    const OcLlamaModel *m = s->model;
    q4e_hc_mix_row(s, resid, m->output_hc_norm, &m->output_hc_down,
                   &m->output_hc_up, NULL, NULL, out);
}

static OcError q4e_mtp_prefill_chunk(OcLlamaSession *s, PrefillBuf *b,
                                     const uint32_t *toks, size_t n,
                                     int64_t pos0);

static OcError prefill_qwen4exp(OcLlamaSession *sess,
                                const uint32_t *tokens, size_t n_tokens,
                                size_t chunk, float *logits_out,
                                size_t first_logit, OcLogitsFn cb, void *ud)
{
    OcLlamaModel *m = sess->model;
    const OcLlamaConfig *c = &m->cfg;
    const size_t D = c->n_embd;
    const size_t hc_dim = (size_t)c->hc_mult * D;
    const size_t V = c->vocab_size;

    if (chunk == 0 || chunk > OC_PREFILL_CHUNK) chunk = OC_PREFILL_CHUNK;
    if (chunk > n_tokens) chunk = n_tokens;

    PrefillBuf buf;
    OcError e = prefill_buf_init(m, chunk, &buf);
    if (e != OC_OK) {
        /* No scratch — the per-token path needs none and is exact. */
        for (size_t i = 0; i < n_tokens; i++) {
            float *lg = (i + 1 == n_tokens) ? logits_out : NULL;
            OcError e2 = oc_llama_forward(sess, tokens[i], lg);
            if (e2 != OC_OK) return e2;
        }
        return OC_OK;
    }

    float *lg = NULL;
    if (cb != NULL) {
        lg = malloc(PF_LOGIT_BATCH * V * sizeof(float));
        if (lg == NULL) {
            prefill_buf_free(&buf);
            return OC_ERR_OOM;
        }
    }

    for (size_t base = 0; base < n_tokens; base += chunk) {
        const size_t n = (n_tokens - base < chunk) ? n_tokens - base : chunk;
        const int64_t pos0 = sess->pos;

        /* Broadcast each token embedding into every hc stream — the same
         * init the decode path applies to s->hc_resid. */
        for (size_t j = 0; j < n; j++) {
            embed_token_into(sess, tokens[base + j], buf.x + j * buf.n_embd);
            for (uint32_t cc = 0; cc < c->hc_mult; cc++)
                memcpy(buf.hcx + j * hc_dim + (size_t)cc * D,
                       buf.x + j * D, D * sizeof(float));
        }
        buf.toks = tokens + base;

        for (uint32_t l = 0; l < c->n_layer; l++) {
            e = prefill_qwen4exp_layer(sess, l, &buf, n, pos0);
            if (e != OC_OK) {
                free(lg);
                prefill_buf_free(&buf);
                return e;
            }
        }

        sess->pos = pos0 + (int64_t)n;

        /* ple_hist[0] is the newest token; fill from the chunk's tail and
         * carry the old tail forward. */
        {
            uint32_t nh[OC_Q4E_PLE_MAX_NGRAM];
            for (uint32_t i = 0; i < OC_Q4E_PLE_MAX_NGRAM; i++)
                nh[i] = (i < n) ? tokens[base + n - 1u - i]
                                : sess->ple_hist[i - (uint32_t)n];
            memcpy(sess->ple_hist, nh, sizeof(nh));
        }
        sess->last_token = tokens[n_tokens - 1];

        /* MTP: fill the head's KV for this chunk's positions — slot p is
         * built from (emb(t_p), h_{p-1}) — and carry the last row's
         * residual forward. */
        if (sess->q4emtp != NULL) {
            e = q4e_mtp_prefill_chunk(sess, &buf, tokens + base, n, pos0);
            if (e != OC_OK) {
                free(lg);
                prefill_buf_free(&buf);
                return e;
            }
        }

        /* Logits for chunk-local tokens [j0, n): the final hc mix replaces
         * output_norm, then the lm_head weights are read once per
         * PF_LOGIT_BATCH rows. */
        if (cb != NULL && base + n > first_logit) {
            const size_t j0 = first_logit > base ? first_logit - base : 0;
            for (size_t a = j0; a < n; a += PF_LOGIT_BATCH) {
                const size_t nb = n - a < PF_LOGIT_BATCH ? n - a
                                                         : PF_LOGIT_BATCH;
                for (size_t j = 0; j < nb; j++)
                    q4e_out_norm_row(sess, buf.hcx + (a + j) * hc_dim,
                                     buf.normed + j * buf.n_embd);
                mm_batch(&m->output, buf.normed, buf.n_embd, lg, V, nb,
                         &buf);
                for (size_t j = 0; j < nb; j++) {
                    logits_post(c, lg + j * V);
                    cb(ud, base + a + j, lg + j * V);
                }
            }
        }

        if (base + n == n_tokens) {
            q4e_out_norm_row(sess, buf.hcx + (n - 1u) * hc_dim, sess->normed);
            if (sess->last_hidden != NULL)
                memcpy(sess->last_hidden, sess->normed, D * sizeof(float));
            if (logits_out != NULL) {
                matvec(&m->output, sess->normed, logits_out, sess->dequant_temp);
                logits_post(c, logits_out);
            }
        }
    }

    free(lg);
    prefill_buf_free(&buf);
    return OC_OK;
}

static OcError prefill_layer(OcLlamaSession *s, uint32_t layer, PrefillBuf *b,
                             size_t n, int64_t pos0)
{
    const OcLlamaConfig *c = &s->model->cfg;
    /* layer == n_layer is the MTP/nextn block (K2 MTP rows); its KV lives
     * in the extra cache layer the session reserves for it. */
    OcLlamaLayer *L = layer < c->n_layer ? &s->model->layers[layer]
                                         : &s->model->mtp.layer;
    const size_t hd = L->head_dim ? (size_t)L->head_dim : (size_t)c->head_dim;
    const uint32_t n_kv = L->n_head_kv ? L->n_head_kv : c->n_head_kv;
    const uint32_t rope_dim = L->head_dim ? L->rope_dim : c->rope_dim;
    const float rope_theta = L->head_dim ? L->rope_theta : c->rope_theta;

    if (c->is_qwen35) {
        if (L->kind == OC_LLAMA_LAYER_QWEN35_RECURRENT)
            return prefill_qwen35_recurrent(s, layer, b, n);
        double t_a0 = oc_clock_mono_sec();
        prefill_qwen35_attention(s, layer, b, n, pos0);
        g_pf_t.rope_kv += oc_clock_mono_sec() - t_a0;
        return OC_OK;
    }

    /* Pre-attention RMSNorm. */
    for (size_t j = 0; j < n; j++) {
        model_rms_norm(c, b->x + j * b->n_embd, L->attn_norm,
                       b->normed + j * b->n_embd);
        if (!c->uses_gemma4 && c->norm_scale != 1.0f) {
            float *nm = b->normed + j * b->n_embd;
            for (size_t i = 0; i < c->n_embd; i++) nm[i] *= c->norm_scale;
        }
    }

    /* Q/K/V for the whole chunk. */
    double t_qkv0 = oc_clock_mono_sec();
    mm_batch(&L->attn_q, b->normed, b->n_embd, b->q,     b->n_qo,   n, b);
    mm_batch(&L->attn_k, b->normed, b->n_embd, b->k_buf, b->kv_row, n, b);
    if (L->attn_v_exps.data != NULL && b->mova.n_exp > 0) {
        /* K2 MoVA: V is a routed mixture of value experts. */
        oc_k2_mova_value_batch(&b->mova, c, L, b->normed, b->n_embd,
                               b->v_buf, b->kv_row, n, b->dequant_temp,
                               b->act, b->act_bytes);
    } else {
        mm_batch(&L->attn_v, b->normed, b->n_embd, b->v_buf, b->kv_row, n, b);
    }
    /* Muse Glimmer's attention-output gate is a fourth projection of the same
     * normed input; attention_slice applies the sigmoid per head. */
    if (c->attn_out_gate && L->attn_gate.data != NULL) {
        mm_batch(&L->attn_gate, b->normed, b->n_embd, b->mgate, b->n_qo, n, b);
    }
    g_pf_t.qkv += oc_clock_mono_sec() - t_qkv0;
    double t_rk0 = oc_clock_mono_sec();

    /* Per-token: biases, Q/K norms, RoPE, KV cache write. */
    for (size_t j = 0; j < n; j++) {
        float *qj = b->q + j * b->n_qo;
        float *kj = b->k_buf + j * b->kv_row;
        float *vj = b->v_buf + j * b->kv_row;
        const int64_t pos = pos0 + (int64_t)j;

        if (L->attn_q_bias != NULL) {
            const size_t nq = (size_t)c->n_head * hd;
            for (size_t i = 0; i < nq; i++) qj[i] += L->attn_q_bias[i];
        }
        if (L->attn_k_bias != NULL)
            for (size_t i = 0; i < b->kv_row; i++) kj[i] += L->attn_k_bias[i];
        if (L->attn_v_bias != NULL)
            for (size_t i = 0; i < b->kv_row; i++) vj[i] += L->attn_v_bias[i];

        if (L->attn_q_norm != NULL) {
            for (uint32_t h = 0; h < c->n_head; h++) {
                oc_rms_norm_f32(qj + h * hd, L->attn_q_norm, b->dequant_temp,
                                hd, c->rms_norm_eps);
                memcpy(qj + h * hd, b->dequant_temp, hd * sizeof(float));
            }
        }
        if (L->attn_k_norm != NULL) {
            for (uint32_t h = 0; h < n_kv; h++) {
                oc_rms_norm_f32(kj + h * hd, L->attn_k_norm, b->dequant_temp,
                                hd, c->rms_norm_eps);
                memcpy(kj + h * hd, b->dequant_temp, hd * sizeof(float));
            }
        }
        if (c->v_rms_norm) {
            for (uint32_t h = 0; h < n_kv; h++) {
                float *vh = vj + (size_t)h * hd;
                double ss = 0.0;
                for (size_t i = 0; i < hd; i++) ss += (double)vh[i] * vh[i];
                const float inv =
                    1.0f / sqrtf((float)(ss / (double)hd) + c->rms_norm_eps);
                for (size_t i = 0; i < hd; i++) vh[i] *= inv;
            }
        }

        if (use_compressed_attn(s, layer)) {
            OcError se = store_compressed_token(s, layer, n_kv, hd, kj, vj,
                                                (size_t)pos);
            if (se != OC_OK) {
                rewind_compressed_to(s, (size_t)pos0);
                return se;
            }
            continue;
        }

        if (L->use_rope && c->is_k2 && b->rope_cos != NULL) {
            const float *rc = b->rope_cos + j * (b->rope_half + 1u);
            const float *rs = b->rope_sin + j * (b->rope_half + 1u);
            for (uint32_t h = 0; h < c->n_head; h++)
                oc_k2_rope_apply(qj + h * hd, rope_dim, rc, rs);
            for (uint32_t h = 0; h < n_kv; h++)
                oc_k2_rope_apply(kj + h * hd, rope_dim, rc, rs);
        } else if (L->use_rope) {
        /* Same per-position table as decode: prefill fills rows sequentially
         * as it walks pos0+j, so each position still pays the trig once. */
        const uint32_t rope_len = rope_dim > hd ? hd : rope_dim;
        const float *rs = NULL;
        const float *rc = (c->yarn_factor > 0.0f)
            ? NULL
            : rope_row(s, rope_theta, rope_len, pos, &rs);
        const uint32_t rhalf = rope_len / 2u;
        for (uint32_t h = 0; h < c->n_head; h++) {
            float *qh = qj + h * hd;
            if (rc != NULL) {
                if (c->rope_norm_pairs)
                    rope_apply_interleaved(qh, rhalf, rc, rs);
                else
                    rope_apply_pairs(qh, rhalf, rc, rs);
            } else if (c->yarn_factor > 0.0f)
                oc_apply_rope_yarn_f32(qh, qh, hd, rope_dim, pos, rope_theta,
                                       c->yarn_factor, c->yarn_orig_ctx);
            else if (c->rope_norm_pairs)
                oc_apply_rope_norm_f32(qh, qh, hd, rope_dim, pos, rope_theta);
            else
                oc_apply_rope_f32(qh, qh, hd, rope_dim, pos, rope_theta);
        }
        for (uint32_t h = 0; h < n_kv; h++) {
            float *kh = kj + h * hd;
            if (rc != NULL) {
                if (c->rope_norm_pairs)
                    rope_apply_interleaved(kh, rhalf, rc, rs);
                else
                    rope_apply_pairs(kh, rhalf, rc, rs);
            } else if (c->yarn_factor > 0.0f)
                oc_apply_rope_yarn_f32(kh, kh, hd, rope_dim, pos, rope_theta,
                                       c->yarn_factor, c->yarn_orig_ctx);
            else if (c->rope_norm_pairs)
                oc_apply_rope_norm_f32(kh, kh, hd, rope_dim, pos, rope_theta);
            else
                oc_apply_rope_f32(kh, kh, hd, rope_dim, pos, rope_theta);
        }
        }

        /* Every token's K/V must land in the cache before ANY token attends:
         * token j attends over 0..j, which includes tokens later in this
         * same chunk's prefix. */
        kv_store_pos(s, layer, pos, kj, vj, b->dequant_temp);
    }

    g_pf_t.rope_kv += oc_clock_mono_sec() - t_rk0;

    /* Attention over the whole chunk, parallel across (token, head).
     *
     * This has to be threaded, not just looped: prefill attention is
     * quadratic in the chunk length, and every (token, head) pair sweeps its
     * own slice of the KV cache. Left serial it dominates everything the
     * batched matmuls just saved — for a 500-token chunk it is ~200 GB of
     * cache reads on one core. Each pair writes only its own head slice of
     * attn_out, so there is nothing to synchronize. */
    double t0 = oc_clock_mono_sec();
    AttnJob ajob = { s, b, layer, pos0, hd, c->n_head, NULL,
                     c->attn_out_gate ? b->mgate : NULL, OC_OK,
                     c->attn_gate_kind };
    if (few_rows_attention_ok(s, layer, n)) {
        FewRowsAttnJob fj = {
            .s = s, .b = b, .layer = layer, .pos0 = pos0, .n = n, .hd = hd,
            .n_head = c->n_head, .n_kv = n_kv, .group = c->n_head / n_kv,
            .start = (layer >= c->n_layer && (c->is_k2 || c->is_qwen4exp)) ? 1 : 0,
            .scale = (c->attn_scale > 0.0f) ? c->attn_scale
                                            : (1.0f / sqrtf((float)hd)),
            .mgate = (c->attn_out_gate && L->attn_gate.data != NULL)
                   ? b->mgate : NULL,
            .gate_kind = c->attn_gate_kind,
        };
        oc_parallel_for(n_kv, attention_few_rows_slice, &fj);
    } else if (few_rows_rq_ok(s, layer, n)) {
        /* RQ verify rows: each row is a decode step (flash-decoding over
         * its own exact window, integer RQ scores), so a batched verify
         * attends exactly like n single-row steps. */
        const float scale = (c->attn_scale > 0.0f) ? c->attn_scale
                                                   : (1.0f / sqrtf((float)hd));
        const int64_t start = (layer >= c->n_layer && (c->is_k2 || c->is_qwen4exp)) ? 1 : 0;
        for (size_t t = 0; t < n && atomic_load(&ajob.error) == OC_OK; t++) {
            float *out = b->attn_out + t * b->n_qo;
            OcError ae = attention_decode_flash(
                s, layer, hd, n_kv, c->n_head / n_kv, start,
                pos0 + (int64_t)t + 1, scale, NULL, b->q + t * b->n_qo, out);
            if (ae != OC_OK) {
                atomic_store(&ajob.error, (int)ae);
                break;
            }
            for (uint32_t h = 0; h < c->n_head; h++)
                prefill_out_gate(&ajob, t, h, out + (size_t)h * hd);
        }
    } else {
        (void)prefill_attention(&ajob, n);
    }
    g_pf_t.attn += oc_clock_mono_sec() - t0;
    if (atomic_load(&ajob.error) != OC_OK) {
        OcError ae = (OcError)atomic_load(&ajob.error);
        if (use_compressed_attn(s, layer))
            rewind_compressed_to(s, (size_t)pos0);
        return ae;
    }

    /* Output projection + residual. */
    double t_pr0 = oc_clock_mono_sec();
    mm_batch(&L->attn_output, b->attn_out, b->n_qo, b->proj, b->n_embd, n, b);
    g_pf_t.proj += oc_clock_mono_sec() - t_pr0;
    for (size_t j = 0; j < n; j++) {
        float *p = b->proj + j * b->n_embd;
        if (L->post_attention_norm != NULL) {
            oc_rms_norm_f32(p, L->post_attention_norm, b->gath, c->n_embd,
                            post_norm_eps(c));
            memcpy(p, b->gath, c->n_embd * sizeof(float));
        }
        float *x = b->x + j * b->n_embd;
        for (size_t i = 0; i < c->n_embd; i++) x[i] += p[i];
    }

    /* Pre-FFN RMSNorm. */
    for (size_t j = 0; j < n; j++) {
        model_rms_norm(c, b->x + j * b->n_embd, L->ffn_norm,
                       b->normed + j * b->n_embd);
        if (!c->uses_gemma4 && c->norm_scale != 1.0f) {
            float *nm = b->normed + j * b->n_embd;
            for (size_t i = 0; i < c->n_embd; i++) nm[i] *= c->norm_scale;
        }
    }

    double t_f0 = oc_clock_mono_sec();
    if (c->num_experts > 0 && L->ffn_gate_inp.data != NULL &&
        L->ffn_gate_exps.data != NULL) {
        prefill_moe_ffn(s, L, b, n);
    } else {
        prefill_dense_ffn(s, L, b, n);
    }
    g_pf_t.ffn += oc_clock_mono_sec() - t_f0;

    if (L->layer_output_scale != 0.0f && L->layer_output_scale != 1.0f) {
        const float os = L->layer_output_scale;
        for (size_t j = 0; j < n; j++) {
            float *x = b->x + j * b->n_embd;
            for (size_t i = 0; i < c->n_embd; i++) x[i] *= os;
        }
    }
    return OC_OK;
}

static OcError k2_mtp_prefill_chunk(OcLlamaSession *s, PrefillBuf *b,
                                    const uint32_t *toks, size_t n,
                                    int64_t pos0);

/* Whether the batched path covers this model. Everything it does not cover
 * falls back to the per-token loop, which is unchanged. MLA, Gemma 4's dual
 * geometry (per-layer head_dim / k_eq_v aliasing) and the LayerNorm archs
 * with their own forward passes each need their own batched form; none of
 * them is the MoE prefill case this targets. */
static bool prefill_batch_supported(const OcLlamaModel *m)
{
    if (m->arch == OC_ARCH_GPT2 || m->arch == OC_ARCH_GPTJ ||
        m->arch == OC_ARCH_GPTNEOX ||
        m->arch == OC_ARCH_FALCON) return false;
    if (m->cfg.uses_mla || m->cfg.is_longcat) return false;
    if (m->cfg.uses_gemma4) return false;
    /* qwen4exp runs its own chunked path (prefill_qwen4exp), dispatched
     * before the generic batch machinery is reached. */
    if (m->cfg.is_qwen4exp) return false;
    return true;
}

static OcError prefill_emit_logits(OcLlamaSession *sess, PrefillBuf *b,
                                   size_t j0, size_t n, size_t base,
                                   OcLogitsFn cb, void *ud)
{
    OcLlamaModel *m = sess->model;
    const OcLlamaConfig *c = &m->cfg;
    const size_t V = c->vocab_size;
    float *lg = malloc(PF_LOGIT_BATCH * V * sizeof(float));
    if (lg == NULL) return OC_ERR_OOM;
    for (size_t a = j0; a < n; a += PF_LOGIT_BATCH) {
        const size_t nb = n - a < PF_LOGIT_BATCH ? n - a : PF_LOGIT_BATCH;
        for (size_t j = 0; j < nb; j++) {
            float *nm = b->normed + j * b->n_embd;
            model_rms_norm(c, b->x + (a + j) * b->n_embd, m->final_norm, nm);
            if (!c->uses_gemma4 && c->norm_scale != 1.0f)
                for (size_t i = 0; i < c->n_embd; i++) nm[i] *= c->norm_scale;
        }
        mm_batch(&m->output, b->normed, b->n_embd, lg, V, nb, b);
        for (size_t j = 0; j < nb; j++) {
            logits_post(c, lg + j * V);
            cb(ud, base + a + j, lg + j * V);
        }
    }
    free(lg);
    return OC_OK;
}

static OcError prefill_impl(OcLlamaSession *sess, const uint32_t *tokens,
                            size_t n_tokens, size_t chunk, float *logits_out,
                            size_t first_logit, OcLogitsFn cb, void *ud);

OcError oc_llama_prefill(OcLlamaSession *sess, const uint32_t *tokens,
                         size_t n_tokens, size_t chunk, float *logits_out)
{
    exl3_compute_error = OC_OK;
    OcError e = prefill_impl(sess, tokens, n_tokens, chunk, logits_out, 0, NULL,
                             NULL);
    return e == OC_OK ? exl3_compute_error : e;
}

OcError oc_llama_prefill_all_logits(OcLlamaSession *sess,
                                    const uint32_t *tokens, size_t n_tokens,
                                    size_t first_logit, OcLogitsFn cb,
                                    void *ud)
{
    if (cb == NULL) return OC_ERR_INVALID_ARG;
    exl3_compute_error = OC_OK;
    OcError e = prefill_impl(sess, tokens, n_tokens, 0, NULL, first_logit, cb, ud);
    return e == OC_OK ? exl3_compute_error : e;
}

static OcError prefill_impl(OcLlamaSession *sess, const uint32_t *tokens,
                            size_t n_tokens, size_t chunk, float *logits_out,
                            size_t first_logit, OcLogitsFn cb, void *ud)
{
    if (sess == NULL || sess->model == NULL || tokens == NULL)
        return OC_ERR_INVALID_ARG;
    if (n_tokens == 0) return OC_OK;

    OcLlamaModel *m = sess->model;
    if ((uint64_t)sess->pos + n_tokens > m->cfg.n_ctx) return OC_ERR_INVALID_ARG;

    /* qwen4exp has its own chunked path: the hyper-connection residual is
     * hc_mult streams wide, so the generic PrefillBuf.x rows cannot carry
     * it. The sequential state (delta-net, PLE conv, KV) still advances per
     * token in order inside the chunk. */
    if (m->cfg.is_qwen4exp)
        return prefill_qwen4exp(sess, tokens, n_tokens, chunk, logits_out,
                                first_logit, cb, ud);

    /* Fall back to the per-token path when batching cannot help or is not
     * supported: identical results, just the old speed. A one-token prefill
     * of a supported model is the normal call, so that case stays at DEBUG. */
    const int unsupported = !prefill_batch_supported(m);
    const int single = n_tokens < 2 && sess->k2mtp == NULL;
    if (cb != NULL && (unsupported || single)) {
        oc_log(unsupported ? OC_LOG_INFO : OC_LOG_DEBUG,
               "prefill: fallback per-token path (all-logits, unsupported=%d n<2=%d)",
               unsupported, n_tokens < 2);
        float *lg = malloc(m->cfg.vocab_size * sizeof(float));
        if (lg == NULL) return OC_ERR_OOM;
        for (size_t i = 0; i < n_tokens; i++) {
            OcError e = oc_llama_forward(sess, tokens[i],
                                         i >= first_logit ? lg : NULL);
            if (e != OC_OK) { free(lg); return e; }
            if (i >= first_logit) cb(ud, i, lg);
        }
        free(lg);
        return OC_OK;
    }
    if (unsupported || single) {
        oc_log(unsupported ? OC_LOG_INFO : OC_LOG_DEBUG,
               "prefill: fallback per-token path (unsupported=%d n<2=%d)",
               unsupported, n_tokens < 2);
        for (size_t i = 0; i < n_tokens; i++) {
            float *lg = (i + 1 == n_tokens) ? logits_out : NULL;
            OcError e = oc_llama_forward(sess, tokens[i], lg);
            if (e != OC_OK) return e;
        }
        return OC_OK;
    }

    if (chunk == 0) chunk = OC_PREFILL_CHUNK;
    if (chunk > n_tokens) chunk = n_tokens;
    memset(&g_pf_t, 0, sizeof(g_pf_t));

    PrefillBuf buf;
    OcError e = prefill_buf_init(m, chunk, &buf);
    if (e != OC_OK) {
        oc_log(OC_LOG_INFO, "prefill: fallback per-token path (scratch init OOM)");
        /* Out of scratch — the per-token path needs none, so use it. */
        for (size_t i = 0; i < n_tokens; i++) {
            float *lg = (i + 1 == n_tokens) ? logits_out : NULL;
            OcError e2 = oc_llama_forward(sess, tokens[i], lg);
            if (e2 != OC_OK) return e2;
        }
        return OC_OK;
    }

    for (size_t base = 0; base < n_tokens; base += chunk) {
        const size_t n = (n_tokens - base < chunk) ? (n_tokens - base) : chunk;
        const int64_t pos0 = sess->pos;

        for (size_t j = 0; j < n; j++)
            embed_token_into(sess, tokens[base + j], buf.x + j * buf.n_embd);
        if (m->cfg.is_k2 && buf.rope_cos != NULL) {
            for (size_t j = 0; j < n; j++)
                oc_k2_rope_table(pos0 + (int64_t)j, m->cfg.rope_theta,
                                 m->cfg.rope_dim,
                                 buf.rope_cos + j * (buf.rope_half + 1u),
                                 buf.rope_sin + j * (buf.rope_half + 1u));
        }

        for (uint32_t l = 0; l < m->cfg.n_layer; l++) {
            e = prefill_layer(sess, l, &buf, n, pos0);
            if (e != OC_OK) {
                prefill_buf_free(&buf);
                return e;
            }
        }

        sess->pos = pos0 + (int64_t)n;

        if (cb != NULL && base + n > first_logit) {
            const size_t j0 = first_logit > base ? first_logit - base : 0;
            e = prefill_emit_logits(sess, &buf, j0, n, base, cb, ud);
            if (e != OC_OK) {
                prefill_buf_free(&buf);
                return e;
            }
        }

        /* Logits only for the very last token of the prompt: the lm_head is a
         * vocab_size × n_embd matmul and nothing reads the others. */
        const bool last_chunk = (base + n == n_tokens);
        if (last_chunk) {
            const float *xl = buf.x + (n - 1) * buf.n_embd;
            if (sess->last_hidden != NULL)
                memcpy(sess->last_hidden, xl, m->cfg.n_embd * sizeof(float));
            sess->last_token = tokens[n_tokens - 1];
            if (logits_out != NULL) {
            model_rms_norm(&m->cfg, xl, m->final_norm, sess->normed);
            if (!m->cfg.uses_gemma4 && m->cfg.norm_scale != 1.0f) {
                for (size_t i = 0; i < m->cfg.n_embd; i++)
                    sess->normed[i] *= m->cfg.norm_scale;
            }
            sess->last_token = tokens[n_tokens - 1];
            matvec(&m->output, sess->normed, logits_out, sess->dequant_temp);
            /* Mirrors the per-token path: scale, then softcap. */
            if (m->cfg.logit_scale > 0.0f && m->cfg.logit_scale != 1.0f) {
                const float ls = m->cfg.logit_scale;
                for (size_t i = 0; i < m->cfg.vocab_size; i++)
                    logits_out[i] *= ls;
            }
            if (m->cfg.logit_softcap > 0.0f) {
                const float cap = m->cfg.logit_softcap;
                const float inv = 1.0f / cap;
                for (size_t i = 0; i < m->cfg.vocab_size; i++)
                    logits_out[i] = tanhf(logits_out[i] * inv) * cap;
            }
            }
        }

        /* K2 MTP: fill the head's KV for this chunk's positions, slot p from
         * (emb(t_p), h_{p-1}), and carry h of the chunk's last row. */
        if (sess->k2mtp != NULL) {
            e = k2_mtp_prefill_chunk(sess, &buf, tokens + base, n, pos0);
            if (e != OC_OK) {
                prefill_buf_free(&buf);
                return e;
            }
        }
    }

    prefill_buf_free(&buf);
    oc_log(OC_LOG_DEBUG,
           "prefill phases (s): norm=%.2f qkv=%.2f rope_kv=%.2f attn=%.2f "
           "proj=%.2f router=%.2f gather=%.2f expert_mm=%.2f scatter=%.2f "
           "ffn=%.2f",
           g_pf_t.norm, g_pf_t.qkv, g_pf_t.rope_kv, g_pf_t.attn, g_pf_t.proj,
           g_pf_t.router, g_pf_t.gather, g_pf_t.expert_mm, g_pf_t.scatter,
           g_pf_t.ffn);
    return OC_OK;
}

OcError oc_llama_session_copy_prefix(OcLlamaSession *dst,
                                     const OcLlamaSession *src)
{
    if (dst == NULL || src == NULL || dst->model == NULL ||
        dst->model != src->model || dst->kv_type != src->kv_type ||
        src->pos < 0 || (uint64_t)src->pos > src->model->cfg.n_ctx ||
        dst->kv_row_floats != src->kv_row_floats)
        return OC_ERR_INVALID_ARG;
    if (dst->kv_compress || src->kv_compress)
        return OC_ERR_INVALID_ARG;
    if (dst->kv_rq || src->kv_rq)
        return OC_ERR_INVALID_ARG;

    const OcLlamaConfig *c = &src->model->cfg;
    const size_t cache_layers = c->is_qwen35
                              ? c->n_full_attention_layers : c->n_layer;
    size_t rows, elems;
    if (!oc_size_mul(cache_layers, (size_t)src->pos, &rows) ||
        !oc_size_mul(rows, src->kv_row_floats, &elems))
        return OC_ERR_MODEL;
    if (src->kv_type == OC_KV_Q8) {
        memcpy(dst->kv_k_q, src->kv_k_q, elems * sizeof(*src->kv_k_q));
        memcpy(dst->kv_v_q, src->kv_v_q, elems * sizeof(*src->kv_v_q));
        size_t groups;
        if (!oc_size_mul(rows, c->n_head_kv, &groups)) return OC_ERR_MODEL;
        memcpy(dst->kv_k_scale, src->kv_k_scale,
               groups * sizeof(*src->kv_k_scale));
        memcpy(dst->kv_v_scale, src->kv_v_scale,
               groups * sizeof(*src->kv_v_scale));
    } else {
        memcpy(dst->kv_k, src->kv_k, elems * sizeof(*src->kv_k));
        if (!c->uses_mla)
            memcpy(dst->kv_v, src->kv_v, elems * sizeof(*src->kv_v));
    }

    if (c->is_qwen35) {
        const size_t key_dim = (size_t)c->ssm_group_count * c->ssm_state_size;
        const size_t conv_dim = 2u * key_dim + c->ssm_inner_size;
        size_t conv_per_layer, recurrent_per_layer, conv_total, recurrent_total;
        if (!oc_size_mul(conv_dim, c->ssm_conv_kernel - 1u, &conv_per_layer) ||
            !oc_size_mul(c->ssm_inner_size, c->ssm_state_size, &recurrent_per_layer) ||
            !oc_size_mul(c->n_recurrent_layers, conv_per_layer, &conv_total) ||
            !oc_size_mul(c->n_recurrent_layers, recurrent_per_layer, &recurrent_total))
            return OC_ERR_MODEL;
        memcpy(dst->qwen35_conv_state, src->qwen35_conv_state,
               conv_total * sizeof(*src->qwen35_conv_state));
        memcpy(dst->qwen35_recurrent_state, src->qwen35_recurrent_state,
               recurrent_total * sizeof(*src->qwen35_recurrent_state));
    }
    memcpy(dst->logits, src->logits, c->vocab_size * sizeof(*src->logits));
    dst->pos = src->pos;
    dst->last_token = src->last_token;
    dst->mtp_pos = src->mtp_pos;
    if (dst->last_hidden != NULL && src->last_hidden != NULL)
        memcpy(dst->last_hidden, src->last_hidden,
               c->n_embd * sizeof(*src->last_hidden));
    if (dst->mtp_hidden != NULL && src->mtp_hidden != NULL)
        memcpy(dst->mtp_hidden, src->mtp_hidden,
               (c->is_qwen4exp ? (size_t)c->hc_mult * c->n_embd : c->n_embd) *
               sizeof(*src->mtp_hidden));
    return OC_OK;
}

/* ─── K2-Horizon MTP speculative decoding ────────────────────────────────
 *
 * The head (SPEC.md) is one dense K2 block fed with
 *     x = eh_proj · [GRMS(E[t_p], enorm) ; GRMS(h_{p-1}, hnorm)]
 * at RoPE position p, followed by shared_head_norm and the target's own
 * output.weight. Its KV lives in the session's extra cache layer n_layer;
 * slot p is filled for every prompt and accepted token (catch-up), and
 * position 0 has no entry.
 *
 * One oc_llama_mtp_step():
 *   t     = argmax(logits)                   the target's next token (P = pos)
 *   d_1   = pending draft from the previous step's catch-up (or a fresh
 *           1-row MTP pass on (t, h_{P-1}) at slot P)
 *   d_i   = chained MTP pass on (d_{i-1}, s_{i-1}) at slot P+i-1
 *   verify: the main model runs [t, d_1..d_k] at P..P+k in ONE batched
 *           forward (the prefill path), giving logits and h for every row
 *   accept the longest prefix with d_i == argmax(row i-1), rewind the main
 *   position to P+1+m, then one MTP pass over the verified rows
 *   [d_1..d_m, t'] with [h_P..h_{P+m}] at slots P+1..P+1+m rewrites the
 *   head's KV with real inputs and yields the next step's d_1.
 * Rejected rows leave stale KV above the new position in both caches; every
 * attention is bounded by its query position, so they are never read and
 * get overwritten. */

struct OcK2Mtp {
    PrefillBuf buf;          /* cap = OC_K2_MTP_MAX_K + 1 rows            */
    float   *hid;            /* [cap][D] post-norm hidden of verify rows  */
    float   *lg;             /* [cap][V] verify logits                    */
    float   *s;              /* [cap][D] MTP shared_head_norm outputs     */
    float   *s_prev;         /* [D] chain input for the next draft        */
    float   *lg_draft;       /* [V] draft logits                          */
    float   *cat;            /* [cap][2D] eh_proj input rows              */
    float   *pf_h;           /* [pf_cap+1][D] prefill hidden rows         */
    size_t   pf_cap;
    void    *rq_ckpt;        /* RQ exact-ring checkpoint of a step's rows */
    size_t   rq_ckpt_cap;
    uint32_t draft;          /* pending d_1 (valid when have_draft)       */
    bool     have_draft;
    int64_t  synced_pos;     /* sess->pos that mtp_hidden belongs to      */
#ifdef OC_TESTING
    OcMtpDraftHook hook;     /* test-only draft override                  */
    void    *hook_ud;
#endif
};

#ifdef OC_TESTING
void oc_llama_mtp_test_set_draft_hook(OcLlamaSession *sess, OcMtpDraftHook fn,
                                      void *ud)
{
    if (sess == NULL || sess->k2mtp == NULL) return;
    sess->k2mtp->hook = fn;
    sess->k2mtp->hook_ud = ud;
}
#define K2_MTP_HOOK(K, pos, d) \
    ((K)->hook ? (K)->hook((K)->hook_ud, (pos), (d)) : (d))
#else
#define K2_MTP_HOOK(K, pos, d) (d)
#endif

static void k2_mtp_resync(struct OcK2Mtp *k, int64_t synced_pos)
{
    if (k == NULL) return;
    k->synced_pos = synced_pos;
    k->have_draft = false;
}

static void k2_mtp_free(struct OcK2Mtp *k)
{
    if (k == NULL) return;
    prefill_buf_free(&k->buf);
    free(k->hid); free(k->lg); free(k->s); free(k->s_prev);
    free(k->lg_draft); free(k->cat); free(k->pf_h); free(k->rq_ckpt);
    free(k);
}

/* ─── qwen4exp MTP speculative decoding ──────────────────────────────────
 *
 * Same draft/verify skeleton as the K2 head, but the draft block is a
 * full hyper-connection layer fed by the hc_mult-wide residual (llama.cpp
 * t_h_nextn — the streams BEFORE the output-side hc mix), not a D-wide
 * hidden:
 *     res_hc[j][c] = eh_proj · [enorm(E[t_j]) ; hnorm(h_j)[c]]
 * then one full-attention HC block (own KV slot, one past the compacted
 * attention caches) + MoE, and logits come from the nextn hc_head mix.
 *
 * Verify runs the main batched prefill over [t, d_1..d_k]. Unlike K2 the
 * recurrent layers carry sequential delta-net state, so the layer path
 * snapshots it per row (sess->q4e_snap) and the accepted-prefix rollback
 * restores the matching row. Stale KV rows above the new position are
 * never read — the same invariant as K2 — with the RQ cache additionally
 * checkpointed per page.
 */

struct OcQ4eMtp {
    PrefillBuf buf;              /* cap = OC_K2_MTP_MAX_K + 1 rows        */
    struct OcQ4eSnap snap;
    float   *hid;        /* [cap][hc_dim] hc residual of the verify rows  */
    float   *lg;         /* [cap][V] verify logits                        */
    float   *s;          /* [cap][hc_dim] head residual outputs           */
    float   *s_prev;     /* [hc_dim] chain input for the next draft       */
    float   *lg_draft;   /* [V]                                           */
    float   *cat;        /* [cap*hc_mult][2D] eh_proj input rows          */
    float   *pf_h;       /* [pf_cap+1][hc_dim] prefill residual rows      */
    size_t   pf_cap;
    uint32_t hist_save[OC_Q4E_PLE_MAX_NGRAM];
    uint32_t cur_save;
    void    *rq_ckpt;    /* RQ exact-ring checkpoint of a step's rows     */
    size_t   rq_ckpt_cap;
    uint32_t draft;      /* pending d_1 (valid when have_draft)           */
    bool     have_draft;
    int64_t  synced_pos; /* sess->pos that mtp_hidden belongs to          */
};

static void q4e_mtp_free(struct OcQ4eMtp *k)
{
    if (k == NULL) return;
    prefill_buf_free(&k->buf);
    free(k->snap.conv); free(k->snap.recr); free(k->snap.ple);
    free(k->hid); free(k->lg); free(k->s); free(k->s_prev);
    free(k->lg_draft); free(k->cat); free(k->pf_h); free(k->rq_ckpt);
    free(k);
}

static void q4e_mtp_resync(struct OcQ4eMtp *k, int64_t synced_pos)
{
    if (k == NULL) return;
    k->synced_pos = synced_pos;
    k->have_draft = false;
}

/* The draft block over n rows at head positions pos0..pos0+n-1:
 * tokens[j] (the token at that position) with hidden[j] (the hc-wide
 * residual of the previous position). Writes the head's KV and leaves
 * each row's post-block residual in k->s. */
static OcError q4e_mtp_rows(OcLlamaSession *s, struct OcQ4eMtp *k,
                            const uint32_t *toks, const float *hidden,
                            size_t n, int64_t pos0)
{
    OcLlamaModel *m = s->model;
    const OcLlamaConfig *c = &m->cfg;
    const OcLlamaLayer *M = &m->mtp.layer;
    PrefillBuf *b = &k->buf;
    const size_t D = c->n_embd;
    const uint32_t H = c->hc_mult;
    const size_t hc_dim = (size_t)H * D;
    if (n == 0) return OC_OK;
    if (n > b->cap || pos0 < 1 || (uint64_t)pos0 + n > c->n_ctx)
        return OC_ERR_INVALID_ARG;
    const OcWeightView *emb = m->mtp.embed_tokens.data ? &m->mtp.embed_tokens
                                                       : &m->tok_embeddings;
    /* eh_proj input, one row per (token, stream): [enorm(emb) ‖ hnorm(h_c)].
     * hcx's stream-major layout means row j*H+c lands exactly at stream c
     * of residual row j. */
    for (size_t j = 0; j < n; j++) {
        uint32_t t = toks[j];
        if (t >= c->vocab_size) t = c->vocab_size - 1;
        float *e = b->x + j * D;           /* scratch; x is zeroed below */
        if (emb->qtype == OC_QUANT_F32)
            memcpy(e, emb->data + (size_t)t * emb->row_bytes,
                   D * sizeof(float));
        else
            oc_quant_dequant_row(emb->qtype,
                                 emb->data + (size_t)t * emb->row_bytes,
                                 emb->row_bytes, e, D);
        model_rms_norm(c, e, m->mtp.enorm, e);      /* e_norm */
        const float *h = hidden + j * hc_dim;
        for (uint32_t cc = 0; cc < H; cc++) {
            float *cat = k->cat + (j * H + cc) * 2u * D;
            memcpy(cat, e, D * sizeof(float));
            model_rms_norm(c, h + (size_t)cc * D,
                           m->mtp.hnorm + (size_t)cc * D, cat + D);
        }
    }
    mm_batch(&m->mtp.eh_proj, k->cat, 2u * D, b->hcx, D, n * H, b);

    memset(b->x, 0, n * b->n_embd * sizeof(float));
    q4e_hc_mix_batch(s, b, n, M->hc_attn_norm, &M->hc_attn_down,
                     &M->hc_attn_up, &M->hc_attn_inject);
    OcError e = prefill_qwen4exp_attention(s, c->n_layer, b, n, pos0);
    if (e != OC_OK) return e;
    q4e_hc_combine_batch(c, b, n);

    memset(b->x, 0, n * b->n_embd * sizeof(float));
    q4e_hc_mix_batch(s, b, n, M->hc_ffn_norm, &M->hc_ffn_down,
                     &M->hc_ffn_up, &M->hc_ffn_inject);
    prefill_moe_ffn(s, M, b, n);
    q4e_hc_combine_batch(c, b, n);

    for (size_t j = 0; j < n; j++)
        memcpy(k->s + j * hc_dim, b->hcx + j * hc_dim,
               hc_dim * sizeof(float));
    return OC_OK;
}

/* Draft token from one head residual: the nextn hc_head mix replaces the
 * output-side mix, then the shared lm_head. */
static uint32_t q4e_mtp_head_argmax(OcLlamaSession *s, const float *hc_res,
                                    float *lg)
{
    OcLlamaModel *m = s->model;
    q4e_hc_mix_row(s, hc_res, m->mtp.hc_head_norm, &m->mtp.hc_head_down,
                   &m->mtp.hc_head_up, NULL, NULL, s->normed);
    matvec(&m->output, s->normed, lg, s->dequant_temp);
    return oc_argmax(lg, m->cfg.vocab_size);
}

/* Main model over n rows at sess->pos: per-row logits, per-row hc
 * residuals (hid), and — through s->q4e_snap — per-row recurrent/PLE
 * state snapshots. Advances sess->pos by n. */
static OcError q4e_verify_rows(OcLlamaSession *s, struct OcQ4eMtp *k,
                               const uint32_t *toks, size_t n)
{
    OcLlamaModel *m = s->model;
    const OcLlamaConfig *c = &m->cfg;
    PrefillBuf *b = &k->buf;
    const size_t D = c->n_embd;
    const size_t hc_dim = (size_t)c->hc_mult * D;
    const int64_t pos0 = s->pos;
    if (n == 0 || n > b->cap || (uint64_t)pos0 + n > c->n_ctx)
        return OC_ERR_INVALID_ARG;
    for (size_t j = 0; j < n; j++) {
        embed_token_into(s, toks[j], b->x + j * D);
        for (uint32_t cc = 0; cc < c->hc_mult; cc++)
            memcpy(b->hcx + j * hc_dim + (size_t)cc * D,
                   b->x + j * D, D * sizeof(float));
    }
    b->toks = toks;
    memcpy(k->hist_save, s->ple_hist, sizeof(k->hist_save));
    k->cur_save = s->ple_cur;
    s->q4e_snap = &k->snap;
    OcError e = OC_OK;
    for (uint32_t l = 0; l < c->n_layer && e == OC_OK; l++)
        e = prefill_qwen4exp_layer(s, l, b, n, pos0);
    s->q4e_snap = NULL;
    if (e != OC_OK) return e;
    for (size_t j = 0; j < n; j++) {
        memcpy(k->hid + j * hc_dim, b->hcx + j * hc_dim,
               hc_dim * sizeof(float));
        q4e_out_norm_row(s, b->hcx + j * hc_dim, b->normed + j * D);
    }
    mm_batch(&m->output, b->normed, D, k->lg, c->vocab_size, n, b);
    for (size_t j = 0; j < n; j++)
        logits_post(c, k->lg + j * (size_t)c->vocab_size);
    s->pos = pos0 + (int64_t)n;
    s->last_token = toks[n - 1];
    return OC_OK;
}

/* Prompt-prefill hook: fill the head's KV for this chunk's positions —
 * slot p pairs toks[p] with the residual h_{p-1} — and carry the last
 * row's residual forward. */
static OcError q4e_mtp_prefill_chunk(OcLlamaSession *s, PrefillBuf *b,
                                     const uint32_t *toks, size_t n,
                                     int64_t pos0)
{
    struct OcQ4eMtp *k = s->q4emtp;
    const OcLlamaConfig *c = &s->model->cfg;
    const size_t hc_dim = (size_t)c->hc_mult * c->n_embd;
    if (pos0 != k->synced_pos) {
        oc_log(OC_LOG_ERROR, "q4e mtp: prefill at pos %lld but head synced "
               "at %lld (was the session advanced without MTP?)",
               (long long)pos0, (long long)k->synced_pos);
        return OC_ERR_INVALID_ARG;
    }
    if (k->pf_cap < n) {
        free(k->pf_h);
        k->pf_h = xcalloc((n + 1) * hc_dim, sizeof(float));
        if (k->pf_h == NULL) { k->pf_cap = 0; return OC_ERR_OOM; }
        k->pf_cap = n;
    }
    /* Row 0 = h_{pos0-1}; row j+1 = this chunk's row j. */
    memcpy(k->pf_h, s->mtp_hidden, hc_dim * sizeof(float));
    for (size_t j = 0; j < n; j++)
        memcpy(k->pf_h + (j + 1) * hc_dim, b->hcx + j * hc_dim,
               hc_dim * sizeof(float));
    /* Slot 0 has no h_{-1} — same as K2. */
    const size_t skip = pos0 == 0 ? 1u : 0u;
    for (size_t base = skip; base < n; base += k->buf.cap) {
        const size_t r = (n - base < k->buf.cap) ? n - base : k->buf.cap;
        OcError e = q4e_mtp_rows(s, k, toks + base,
                                 k->pf_h + base * hc_dim, r,
                                 pos0 + (int64_t)base);
        if (e != OC_OK) return e;
        /* OC_MTP_DEBUG: head predictions during prompt prefill are scored
         * against the known next tokens — isolates head wiring from the
         * h input path. */
        if (getenv("OC_MTP_DEBUG")) {
            for (size_t j = 0; j < r; j++) {
                const uint32_t pred = q4e_mtp_head_argmax(
                    s, k->s + j * hc_dim, k->lg_draft);
                const uint32_t gold = (base + j + 1 < n)
                    ? toks[base + j + 1] : UINT32_MAX;
                size_t rank = (size_t)-1;
                float pl = 0, gl = 0;
                if (gold != UINT32_MAX) {
                    rank = 0;
                    gl = k->lg_draft[gold];
                    pl = k->lg_draft[pred];
                    for (size_t v = 0; v < s->model->cfg.vocab_size; v++)
                        if (k->lg_draft[v] > gl) rank++;
                }
                /* off-by-N check: is pred actually the token at p+2/p? */
                const uint32_t g2 = (base + j + 2 < n) ? toks[base + j + 2]
                                                     : UINT32_MAX;
                const uint32_t g0 = toks[base + j];
                fprintf(stderr, "q4e head p=%lld tok=%u pred=%u(%.2f) "
                        "gold=%u(%.2f) rank=%zu %s%s%s\n",
                        (long long)(pos0 + (int64_t)base + (int64_t)j),
                        toks[base + j], pred, pl, gold, gl, rank,
                        pred == gold ? "HIT" : "miss",
                        pred == g2 ? " (=t_{p+2}!)" : "",
                        pred == g0 ? " (=t_p!)" : "");
            }
        }
    }
    memcpy(s->mtp_hidden, k->pf_h + n * hc_dim, hc_dim * sizeof(float));
    k->synced_pos = pos0 + (int64_t)n;
    k->have_draft = false;
    return OC_OK;
}

static OcError q4e_mtp_step(OcLlamaSession *sess, uint32_t k, float *logits,
                          uint32_t *out_tokens, size_t max_out,
                          size_t *n_out, OcMtpStats *st)
{
    struct OcQ4eMtp *K = sess->q4emtp;
    OcLlamaModel *m = sess->model;
    const OcLlamaConfig *c = &m->cfg;
    const size_t D = c->n_embd, V = c->vocab_size;
    const size_t hc_dim = (size_t)c->hc_mult * D;
    const int64_t P = sess->pos;
    if (max_out == 0) return OC_OK;
    if (P < 1 || P != K->synced_pos) {
        oc_log(OC_LOG_ERROR, "q4e mtp: step at pos %lld, head synced at %lld",
               (long long)P, (long long)K->synced_pos);
        return OC_ERR_INVALID_ARG;
    }
    if ((uint64_t)P + 1 > c->n_ctx) return OC_ERR_INVALID_ARG;
    if (k > OC_K2_MTP_MAX_K) k = OC_K2_MTP_MAX_K;
    if ((size_t)k > max_out - 1) k = (uint32_t)(max_out - 1);
    if ((uint64_t)P + 1 + k > c->n_ctx)
        k = (uint32_t)(c->n_ctx - (uint64_t)P - 1);

    const uint32_t t = oc_argmax(logits, V);
    uint32_t d[OC_K2_MTP_MAX_K];
    uint32_t g[OC_K2_MTP_MAX_K + 1];
    double t0 = oc_clock_mono_sec();

    /* RQ cache: this step stores main rows at P..P+k and head rows up to
     * P+1+k. Checkpoint the ring pages so rejected rows can be undone
     * exactly; the head cache is the extra slot mtp.layer.kv_cache_index. */
    size_t ck_n = 0;
    if (sess->kv_type == OC_KV_RQ && sess->kv_rq != NULL) {
        ck_n = (size_t)k + 2u;
        if ((uint64_t)P + ck_n > c->n_ctx) ck_n = (size_t)(c->n_ctx - (uint64_t)P);
        const size_t w = sess->kv_rq->p.window;
        if (w > 0 && ck_n > w) {
            /* The ring aliases the rows the checkpoint would cover, so the
             * undo cannot be exact: shrink the draft to what fits. */
            const uint32_t maxk = w > 2 ? (uint32_t)(w - 2) : 0;
            if (k > maxk) k = maxk;
            ck_n = (size_t)k + 2u;
            if (ck_n > w) {
                oc_log(OC_LOG_ERROR,
                       "q4e mtp: RQ window %zu is too small for speculative decode",
                       w);
                return OC_ERR_INVALID_ARG;
            }
        }
        if (ck_n > 0) {
            const size_t need = oc_kvrq_ckpt_bytes(sess->kv_rq, ck_n);
            if (need > K->rq_ckpt_cap) {
                void *nb = realloc(K->rq_ckpt, need);
                if (nb == NULL) return OC_ERR_OOM;
                K->rq_ckpt = nb;
                K->rq_ckpt_cap = need;
            }
            oc_kvrq_ckpt_save(sess->kv_rq, P, ck_n, K->rq_ckpt);
        }
    }
#define Q4E_MTP_RQ_UNDO(keep_main, keep_head)                                \
    do {                                                                     \
        if (ck_n > 0) {                                                      \
            for (uint32_t l_ = 0; l_ < c->n_full_attention_layers; l_++)     \
                oc_kvrq_ckpt_restore(sess->kv_rq, P, ck_n, K->rq_ckpt, l_,   \
                                     (keep_main));                           \
            oc_kvrq_ckpt_restore(sess->kv_rq, P, ck_n, K->rq_ckpt,           \
                                 m->mtp.layer.kv_cache_index, (keep_head));  \
        }                                                                    \
    } while (0)

    /* Step-1 entry at slot P from (t, h_{P-1}) — unless the previous
     * step's catch-up already wrote it and produced d_1. The head's own
     * residual at slot P seeds the chained draft of d_2. */
    if (!K->have_draft) {
        OcError e = q4e_mtp_rows(sess, K, &t, sess->mtp_hidden, 1, P);
        if (e != OC_OK) { Q4E_MTP_RQ_UNDO(P, P); return e; }
        memcpy(K->s_prev, K->s, hc_dim * sizeof(float));
        K->draft = q4e_mtp_head_argmax(sess, K->s_prev, K->lg_draft);
        K->have_draft = true;
    }
    double t1 = oc_clock_mono_sec();
    if (st) st->t_mtp += t1 - t0;
    if (k > 0) {
        d[0] = K->draft;
        for (uint32_t i = 1; i < k; i++) {
            /* Chained: hidden = previous head residual, token = previous
             * draft, at slot P+i. */
            OcError e = q4e_mtp_rows(sess, K, &d[i - 1], K->s_prev, 1,
                                     P + (int64_t)i);
            if (e != OC_OK) {
                K->have_draft = false;
                Q4E_MTP_RQ_UNDO(P, P);
                return e;
            }
            memcpy(K->s_prev, K->s, hc_dim * sizeof(float));
            d[i] = q4e_mtp_head_argmax(sess, K->s_prev, K->lg_draft);
        }
    }
    double t2 = oc_clock_mono_sec();
    if (st) st->t_draft += t2 - t1;

    /* Verify [t, d_1..d_k] in one batched forward with per-row state
     * snapshots. */
    uint32_t rows[OC_K2_MTP_MAX_K + 1];
    rows[0] = t;
    for (uint32_t i = 0; i < k; i++) rows[i + 1] = d[i];
    OcError e = q4e_verify_rows(sess, K, rows, (size_t)k + 1);
    if (e != OC_OK) {
        sess->pos = P;
        K->have_draft = false;
        /* Recurrent/PLE state advanced through the failed verify and the
         * pre-verify snapshot is not kept: poison the head so a retry on
         * this session fails loudly instead of decoding on corrupt state. */
        K->synced_pos = -1;
        Q4E_MTP_RQ_UNDO(P, P);
        return e;
    }
    for (uint32_t i = 0; i <= k; i++)
        g[i] = oc_argmax(K->lg + (size_t)i * V, V);
    const uint32_t acc = oc_mtp_accept_prefix(d, g, k);
    double t3 = oc_clock_mono_sec();
    if (st) st->t_verify += t3 - t2;
    {
        static int dbg = -1;
        if (dbg < 0) dbg = getenv("OC_MTP_DEBUG") != NULL;
        if (dbg) {
            fprintf(stderr, "q4e mtp P=%lld t=%u d=[", (long long)P, t);
            for (uint32_t i = 0; i < k; i++) fprintf(stderr, "%u ", d[i]);
            fprintf(stderr, "] g=[");
            for (uint32_t i = 0; i <= k; i++) fprintf(stderr, "%u ", g[i]);
            fprintf(stderr, "] acc=%u\n", acc);
        }
    }

    out_tokens[(*n_out)++] = t;
    for (uint32_t i = 0; i < acc; i++) out_tokens[(*n_out)++] = d[i];
    const int64_t P2 = P + 1 + (int64_t)acc;
    sess->pos = P2;                       /* roll back rejected rows */
    sess->last_token = rows[acc];
    /* Recurrent/PLE state: restore the snapshot taken after row acc — the
     * verify pass recorded each row's post-state as it ran. */
    memcpy(sess->qwen35_conv_state,
           K->snap.conv + (size_t)acc * K->snap.conv_total,
           K->snap.conv_total * sizeof(float));
    memcpy(sess->qwen35_recurrent_state,
           K->snap.recr + (size_t)acc * K->snap.recr_total,
           K->snap.recr_total * sizeof(float));
    if (K->snap.ple != NULL)
        memcpy(sess->ple_conv_state,
               K->snap.ple + (size_t)acc * K->snap.ple_floats,
               K->snap.ple_floats * sizeof(float));
    /* ple_hist[i] = token at position P2-1-i: rows[acc-i] while in range,
     * else the pre-verify history. */
    for (uint32_t i = 0; i < OC_Q4E_PLE_MAX_NGRAM; i++)
        sess->ple_hist[i] = ((int64_t)i <= (int64_t)acc)
            ? rows[acc - i] : K->hist_save[i - acc - 1u];
    sess->ple_cur = rows[acc];
    if (sess->last_hidden != NULL)
        q4e_out_norm_row(sess, K->hid + (size_t)acc * hc_dim,
                         sess->last_hidden);
    memcpy(logits, K->lg + (size_t)acc * V, V * sizeof(float));
    if (sess->prerouter) oc_prerouter_reset(sess->prerouter);

    /* Catch-up + next draft: head slots P+1..P2 from
     * ([d_1..d_acc, t'], [h_P..h_{P+acc}]); the last row's output drafts
     * the next d_1. The chained draft rows may have completed a head page
     * at those positions — drop them first so the rewrite is exact. */
    const uint32_t tn = g[acc];
    uint32_t crow[OC_K2_MTP_MAX_K + 1];
    for (uint32_t i = 0; i < acc; i++) crow[i] = d[i];
    crow[acc] = tn;
    size_t nc = (size_t)acc + 1;
    if ((uint64_t)P2 >= c->n_ctx) nc--;
    K->have_draft = false;
    if (ck_n > 0 && k > 1)
        oc_kvrq_ckpt_restore(sess->kv_rq, P, ck_n, K->rq_ckpt,
                             m->mtp.layer.kv_cache_index, P + 1);
    if (nc > 0) {
        e = q4e_mtp_rows(sess, K, crow, K->hid, nc, P + 1);
        if (e != OC_OK) {
            Q4E_MTP_RQ_UNDO(P2, P + 1);
            K->synced_pos = -1;        /* head KV above P is unknown */
            return e;
        }
        if (nc == (size_t)acc + 1) {
            memcpy(K->s_prev, K->s + acc * hc_dim, hc_dim * sizeof(float));
            K->draft = q4e_mtp_head_argmax(sess, K->s_prev, K->lg_draft);
            K->have_draft = true;
        }
    }
    /* The main cache is real below P2, the head's below P+1+nc. */
    Q4E_MTP_RQ_UNDO(P2, P + 1 + (int64_t)nc);
#undef Q4E_MTP_RQ_UNDO
    memcpy(sess->mtp_hidden, K->hid + (size_t)acc * hc_dim,
           hc_dim * sizeof(float));
    K->synced_pos = P2;
    if (st) {
        st->t_mtp += oc_clock_mono_sec() - t3;
        st->steps++;
        st->drafted += k;
        st->accepted += acc;
        st->emitted += *n_out;
        st->accept_hist[acc < 8 ? acc : 8]++;
    }
    return OC_OK;
}

OcError oc_llama_mtp_enable(OcLlamaSession *sess, bool on)
{
    if (sess == NULL || sess->model == NULL) return OC_ERR_INVALID_ARG;
    if (!on) {
        k2_mtp_free(sess->k2mtp);
        sess->k2mtp = NULL;
        q4e_mtp_free(sess->q4emtp);
        sess->q4emtp = NULL;
        return OC_OK;
    }
    const OcLlamaModel *m = sess->model;
    /* The head's cache is the extra layer of the f32/q8/RQ cache;
     * compressed KV has no slot for it. */
    if (sess->kv_compress != NULL) return OC_ERR_INVALID_ARG;
    if (sess->kv_rq && sess->kv_rq->p.window == 1) {
        oc_log(OC_LOG_WARN, "mtp: requires an RQ window of at least two rows");
        return OC_ERR_INVALID_ARG;
    }
    if (m->cfg.is_qwen4exp) {
        if (!m->mtp.present) return OC_ERR_MODEL;
        if (sess->q4emtp != NULL) return OC_OK;
        /* NOTE: on CYBER-FROST-3.8 (freakyskittle Q2_K_S GGUF) the shipped
         * blk.48 head yields 0% draft acceptance — confirmed identical in
         * upstream llama.cpp (draft-mtp) and an independent numpy reference,
         * so the head weights in that file do not track its trunk. The
         * machinery here is correct for a healthy head; OC_MTP_DEBUG prints
         * pred-vs-gold ranks during prefill to check a given model file. */
        const OcLlamaConfig *c = &m->cfg;
        const size_t D = c->n_embd, V = c->vocab_size;
        const size_t hc_dim = (size_t)c->hc_mult * D;
        const size_t cap = OC_K2_MTP_MAX_K + 1u;
        const size_t key_dim = (size_t)c->ssm_group_count *
                               c->ssm_state_size;
        const size_t conv_dim = 2u * key_dim + c->ssm_inner_size;
        size_t conv_per_layer, recr_per_layer;
        if (!oc_size_mul(conv_dim, c->ssm_conv_kernel - 1u, &conv_per_layer) ||
            !oc_size_mul(c->ssm_inner_size, c->ssm_state_size, &recr_per_layer))
            return OC_ERR_MODEL;
        struct OcQ4eMtp *k = xcalloc(1, sizeof *k);
        if (k == NULL) return OC_ERR_OOM;
        k->snap.conv_total = (size_t)c->n_recurrent_layers * conv_per_layer;
        k->snap.recr_total = (size_t)c->n_recurrent_layers * recr_per_layer;
        k->snap.ple_floats = c->ple_enabled
            ? (size_t)(c->ple_conv_kernel - 1u) * c->ple_ngram * hc_dim : 0;
        if (prefill_buf_init(m, cap, &k->buf) != OC_OK) {
            free(k);
            return OC_ERR_OOM;
        }
        k->hid      = xcalloc(cap * hc_dim, sizeof(float));
        k->lg       = xcalloc(cap * V, sizeof(float));
        k->s        = xcalloc(cap * hc_dim, sizeof(float));
        k->s_prev   = xcalloc(hc_dim, sizeof(float));
        k->lg_draft = xcalloc(V, sizeof(float));
        k->cat      = xcalloc(cap * c->hc_mult * 2u * D, sizeof(float));
        k->snap.conv = xcalloc(cap * k->snap.conv_total, sizeof(float));
        k->snap.recr = xcalloc(cap * k->snap.recr_total, sizeof(float));
        if (k->snap.ple_floats > 0)
            k->snap.ple = xcalloc(cap * k->snap.ple_floats, sizeof(float));
        if (!k->hid || !k->lg || !k->s || !k->s_prev || !k->lg_draft ||
            !k->cat || !k->snap.conv || !k->snap.recr ||
            (k->snap.ple_floats > 0 && !k->snap.ple)) {
            q4e_mtp_free(k);
            return OC_ERR_OOM;
        }
        /* Mid-sequence: h_{pos-1} is unknown until a forward runs. */
        k->synced_pos = sess->pos == 0 ? 0 : -1;
        sess->q4emtp = k;
        return OC_OK;
    }
    if (!m->cfg.is_k2 || !m->mtp.present) return OC_ERR_MODEL;
    if (sess->k2mtp != NULL) return OC_OK;
    struct OcK2Mtp *k = xcalloc(1, sizeof *k);
    if (k == NULL) return OC_ERR_OOM;
    const size_t cap = OC_K2_MTP_MAX_K + 1u;
    const size_t D = m->cfg.n_embd, V = m->cfg.vocab_size;
    if (prefill_buf_init(m, cap, &k->buf) != OC_OK) { free(k); return OC_ERR_OOM; }
    k->hid      = xcalloc(cap * D, sizeof(float));
    k->lg       = xcalloc(cap * V, sizeof(float));
    k->s        = xcalloc(cap * D, sizeof(float));
    k->s_prev   = xcalloc(D, sizeof(float));
    k->lg_draft = xcalloc(V, sizeof(float));
    k->cat      = xcalloc(cap * 2u * D, sizeof(float));
    if (!k->hid || !k->lg || !k->s || !k->s_prev || !k->lg_draft || !k->cat) {
        k2_mtp_free(k);
        return OC_ERR_OOM;
    }
    k->synced_pos = sess->pos == 0 ? 0 : -1;   /* mid-sequence: unknown h */
    sess->k2mtp = k;
    return OC_OK;
}

uint32_t oc_mtp_accept_prefix(const uint32_t *draft, const uint32_t *target,
                              uint32_t k)
{
    if (draft == NULL || target == NULL) return 0;
    uint32_t m = 0;
    while (m < k && draft[m] == target[m]) m++;
    return m;
}

/* The MTP head over n rows at MTP positions pos0..pos0+n-1: tokens[j] with
 * hidden[j] (post-norm, row stride D). Writes shared_head_norm outputs to
 * s_out and the head's KV. Uses (and clobbers) b. */
static OcError k2_mtp_rows(OcLlamaSession *s, PrefillBuf *b, float *cat,
                           const uint32_t *toks, const float *hidden,
                           size_t n, int64_t pos0, float *s_out)
{
    OcLlamaModel *m = s->model;
    const OcLlamaConfig *c = &m->cfg;
    const size_t D = c->n_embd;
    if (n == 0) return OC_OK;
    if (n > b->cap || pos0 < 1 || (uint64_t)pos0 + n > c->n_ctx)
        return OC_ERR_INVALID_ARG;
    const OcWeightView *emb = m->mtp.embed_tokens.data ? &m->mtp.embed_tokens
                                                       : &m->tok_embeddings;
    for (size_t j = 0; j < n; j++) {
        float *e = b->gath + j * D;
        uint32_t t = toks[j];
        if (t >= c->vocab_size) t = c->vocab_size - 1;
        if (emb->qtype == OC_QUANT_F32)
            memcpy(e, emb->data + (size_t)t * emb->row_bytes, D * sizeof(float));
        else
            oc_quant_dequant_row(emb->qtype, emb->data + (size_t)t * emb->row_bytes,
                                 emb->row_bytes, e, D);
        /* Embedding FIRST, hidden SECOND. */
        model_rms_norm(c, e, m->mtp.enorm, cat + j * 2u * D);
        model_rms_norm(c, hidden + j * D, m->mtp.hnorm, cat + j * 2u * D + D);
    }
    mm_batch(&m->mtp.eh_proj, cat, 2u * D, b->x, D, n, b);
    if (b->rope_cos != NULL) {
        for (size_t j = 0; j < n; j++)
            oc_k2_rope_table(pos0 + (int64_t)j, c->rope_theta, c->rope_dim,
                             b->rope_cos + j * (b->rope_half + 1u),
                             b->rope_sin + j * (b->rope_half + 1u));
    }
    OcError e = prefill_layer(s, c->n_layer, b, n, pos0);
    if (e != OC_OK) return e;
    for (size_t j = 0; j < n; j++)
        model_rms_norm(c, b->x + j * D, m->mtp.shared_head_norm, s_out + j * D);
    return OC_OK;
}

/* Draft token from one shared_head_norm output. */
static uint32_t k2_mtp_head_argmax(OcLlamaSession *s, const float *sv,
                                   float *lg)
{
    OcLlamaModel *m = s->model;
    const OcWeightView *head = m->mtp.shared_head_head.data
                             ? &m->mtp.shared_head_head : &m->output;
    matvec(head, sv, lg, s->dequant_temp);
    return oc_argmax(lg, m->cfg.vocab_size);
}

/* Main model over n rows at sess->pos (the prefill path): post-norm hidden
 * of every row into hid and, when lg != NULL, logits of every row. Advances
 * sess->pos by n. */
static OcError k2_main_rows(OcLlamaSession *s, PrefillBuf *b,
                            const uint32_t *toks, size_t n, float *hid,
                            float *lg)
{
    OcLlamaModel *m = s->model;
    const OcLlamaConfig *c = &m->cfg;
    const size_t D = c->n_embd;
    const int64_t pos0 = s->pos;
    if (n == 0 || n > b->cap || (uint64_t)pos0 + n > c->n_ctx)
        return OC_ERR_INVALID_ARG;
    for (size_t j = 0; j < n; j++)
        embed_token_into(s, toks[j], b->x + j * D);
    if (b->rope_cos != NULL) {
        for (size_t j = 0; j < n; j++)
            oc_k2_rope_table(pos0 + (int64_t)j, c->rope_theta, c->rope_dim,
                             b->rope_cos + j * (b->rope_half + 1u),
                             b->rope_sin + j * (b->rope_half + 1u));
    }
    memset(&g_pf_t, 0, sizeof g_pf_t);
    const double t0 = oc_clock_mono_sec();
    for (uint32_t l = 0; l < c->n_layer; l++) {
        OcError e = prefill_layer(s, l, b, n, pos0);
        if (e != OC_OK) return e;
    }
    const double t1 = oc_clock_mono_sec();
    for (size_t j = 0; j < n; j++)
        model_rms_norm(c, b->x + j * D, m->final_norm, hid + j * D);
    if (lg != NULL) {
        mm_batch(&m->output, hid, D, lg, c->vocab_size, n, b);
        oc_log(OC_LOG_DEBUG,
               "mtp verify n=%zu (ms): layers=%.1f head=%.1f | qkv=%.1f "
               "rope_kv=%.1f attn=%.1f proj=%.1f router=%.1f gather=%.1f "
               "expert_mm=%.1f scatter=%.1f", n, (t1 - t0) * 1e3,
               (oc_clock_mono_sec() - t1) * 1e3, g_pf_t.qkv * 1e3, g_pf_t.rope_kv * 1e3,
               g_pf_t.attn * 1e3, g_pf_t.proj * 1e3, g_pf_t.router * 1e3,
               g_pf_t.gather * 1e3, g_pf_t.expert_mm * 1e3,
               g_pf_t.scatter * 1e3);
        for (size_t j = 0; j < n; j++) {
            float *l = lg + j * (size_t)c->vocab_size;
            if (c->logit_scale > 0.0f && c->logit_scale != 1.0f)
                for (size_t i = 0; i < c->vocab_size; i++) l[i] *= c->logit_scale;
            if (c->logit_softcap > 0.0f) {
                const float inv = 1.0f / c->logit_softcap;
                for (size_t i = 0; i < c->vocab_size; i++)
                    l[i] = tanhf(l[i] * inv) * c->logit_softcap;
            }
        }
    }
    s->pos = pos0 + (int64_t)n;
    s->last_token = toks[n - 1];
    return OC_OK;
}

static OcError k2_mtp_prefill_chunk(OcLlamaSession *s, PrefillBuf *b,
                                    const uint32_t *toks, size_t n,
                                    int64_t pos0)
{
    struct OcK2Mtp *k = s->k2mtp;
    const OcLlamaConfig *c = &s->model->cfg;
    const size_t D = c->n_embd;
    if (pos0 != k->synced_pos) {
        oc_log(OC_LOG_ERROR, "k2 mtp: prefill at pos %lld but head synced at "
               "%lld (was the session advanced without MTP?)",
               (long long)pos0, (long long)k->synced_pos);
        return OC_ERR_INVALID_ARG;
    }
    if (k->pf_cap < n) {
        free(k->pf_h);
        free(k->cat);
        k->pf_h = xcalloc((n + 1) * D, sizeof(float));
        k->cat = xcalloc((n > OC_K2_MTP_MAX_K + 1 ? n : OC_K2_MTP_MAX_K + 1) *
                         2u * D, sizeof(float));
        if (k->pf_h == NULL || k->cat == NULL) { k->pf_cap = 0; return OC_ERR_OOM; }
        k->pf_cap = n;
    }
    /* Row 0 = h_{pos0-1}; row j+1 = h of this chunk's row j. */
    memcpy(k->pf_h, s->mtp_hidden, D * sizeof(float));
    for (size_t j = 0; j < n; j++)
        model_rms_norm(c, b->x + j * D, s->model->final_norm,
                       k->pf_h + (j + 1) * D);
    /* Slot p = pos0 + j pairs toks[j] with pf_h row j; slot 0 has none. */
    const size_t skip = pos0 == 0 ? 1u : 0u;
    if (n > skip) {
        /* The MTP rows reuse the chunk's buffer; its s_out goes to b->proj's
         * sibling scratch (gath is the embedding scratch, so use ffn_b). */
        OcError e = k2_mtp_rows(s, b, k->cat, toks + skip, k->pf_h + skip * D,
                                n - skip, pos0 + (int64_t)skip, b->ffn_b);
        if (e != OC_OK) return e;
    }
    memcpy(s->mtp_hidden, k->pf_h + n * D, D * sizeof(float));
    k->synced_pos = pos0 + (int64_t)n;
    k->have_draft = false;
    return OC_OK;
}

OcError oc_llama_mtp_forward_rows(OcLlamaSession *sess, const uint32_t *tokens,
                                  const float *hidden, size_t n, int64_t pos0,
                                  float *s_out)
{
    if (sess == NULL || sess->k2mtp == NULL || tokens == NULL ||
        hidden == NULL || s_out == NULL)
        return OC_ERR_INVALID_ARG;
    struct OcK2Mtp *k = sess->k2mtp;
    const size_t D = sess->model->cfg.n_embd;
    for (size_t base = 0; base < n; base += k->buf.cap) {
        const size_t r = n - base < k->buf.cap ? n - base : k->buf.cap;
        OcError e = k2_mtp_rows(sess, &k->buf, k->cat, tokens + base,
                                hidden + base * D, r, pos0 + (int64_t)base,
                                s_out + base * D);
        if (e != OC_OK) return e;
    }
    return OC_OK;
}

OcError oc_llama_mtp_kv_row(const OcLlamaSession *sess, int64_t pos,
                            float *kk, float *vv)
{
    if (sess == NULL || sess->model == NULL || !sess->model->mtp.present ||
        kk == NULL || vv == NULL || sess->kv_type != OC_KV_F32 ||
        sess->kv_k == NULL || pos < 0 || (uint64_t)pos >= sess->model->cfg.n_ctx)
        return OC_ERR_INVALID_ARG;
    const OcLlamaConfig *c = &sess->model->cfg;
    const size_t off = ((size_t)c->n_layer * c->n_ctx + (size_t)pos) *
                       sess->kv_row_floats;
    memcpy(kk, sess->kv_k + off, sess->kv_row_floats * sizeof(float));
    memcpy(vv, sess->kv_v + off, sess->kv_row_floats * sizeof(float));
    return OC_OK;
}

OcError oc_llama_mtp_step(OcLlamaSession *sess, uint32_t k, float *logits,
                          uint32_t *out_tokens, size_t max_out, size_t *n_out,
                          OcMtpStats *st)
{
    if (sess == NULL || sess->model == NULL || logits == NULL ||
        out_tokens == NULL || n_out == NULL)
        return OC_ERR_INVALID_ARG;
    *n_out = 0;
    if (sess->q4emtp != NULL)
        return q4e_mtp_step(sess, k, logits, out_tokens, max_out, n_out, st);
    struct OcK2Mtp *K = sess->k2mtp;
    if (K == NULL) return OC_ERR_MODEL;
    if (max_out == 0) return OC_OK;
    OcLlamaModel *m = sess->model;
    const OcLlamaConfig *c = &m->cfg;
    const size_t D = c->n_embd, V = c->vocab_size;
    const int64_t P = sess->pos;
    if (P < 1 || P != K->synced_pos) {
        oc_log(OC_LOG_ERROR, "k2 mtp: step at pos %lld, head synced at %lld",
               (long long)P, (long long)K->synced_pos);
        return OC_ERR_INVALID_ARG;
    }
    if ((uint64_t)P + 1 > c->n_ctx) return OC_ERR_INVALID_ARG;
    if (k > OC_K2_MTP_MAX_K) k = OC_K2_MTP_MAX_K;
    if ((size_t)k > max_out - 1) k = (uint32_t)(max_out - 1);
    if ((uint64_t)P + 1 + k > c->n_ctx) k = (uint32_t)(c->n_ctx - (uint64_t)P - 1);

    const uint32_t t = oc_argmax(logits, V);
    uint32_t d[OC_K2_MTP_MAX_K];
    uint32_t g[OC_K2_MTP_MAX_K + 1];
    double t0 = oc_clock_mono_sec();

    /* RQ cache: this step stores rows at P..P+k+1 (main verify rows up to
     * P+k, head rows up to P+1+k). Each overwrites the exact-ring slot of
     * position - window and may complete a page; checkpoint them so the
     * rejected rows can be undone exactly (k2_mtp_rq_undo). */
    size_t ck_n = 0;
    if (sess->kv_type == OC_KV_RQ && sess->kv_rq != NULL) {
        ck_n = (size_t)k + 2u;
        if ((uint64_t)P + ck_n > c->n_ctx) ck_n = (size_t)(c->n_ctx - (uint64_t)P);
        const size_t w = sess->kv_rq->p.window;
        if (w > 0 && ck_n > w) {
            /* The ring aliases the rows the checkpoint would cover, so the
             * undo cannot be exact: shrink the draft to what fits. */
            const uint32_t maxk = w > 2 ? (uint32_t)(w - 2) : 0;
            if (k > maxk) k = maxk;
            ck_n = (size_t)k + 2u;
            if (ck_n > w) {
                oc_log(OC_LOG_ERROR,
                       "q4e mtp: RQ window %zu is too small for speculative decode",
                       w);
                return OC_ERR_INVALID_ARG;
            }
        }   /* tiny ring: cannot checkpoint */
        if (ck_n > 0) {
            const size_t need = oc_kvrq_ckpt_bytes(sess->kv_rq, ck_n);
            if (need > K->rq_ckpt_cap) {
                void *nb = realloc(K->rq_ckpt, need);
                if (nb == NULL) return OC_ERR_OOM;
                K->rq_ckpt = nb;
                K->rq_ckpt_cap = need;
            }
            oc_kvrq_ckpt_save(sess->kv_rq, P, ck_n, K->rq_ckpt);
        }
    }
#define K2_MTP_RQ_UNDO(keep_main, keep_head)                                 \
    do {                                                                     \
        if (ck_n > 0) {                                                      \
            for (uint32_t l_ = 0; l_ < c->n_layer; l_++)                     \
                oc_kvrq_ckpt_restore(sess->kv_rq, P, ck_n, K->rq_ckpt, l_,   \
                                     (keep_main));                           \
            oc_kvrq_ckpt_restore(sess->kv_rq, P, ck_n, K->rq_ckpt,           \
                                 c->n_layer, (keep_head));                   \
        }                                                                    \
    } while (0)

    /* Step-1 entry at slot P from (t, h_{P-1}) — unless the previous step's
     * catch-up already wrote it and produced d_1. */
    if (!K->have_draft) {
        OcError e = k2_mtp_rows(sess, &K->buf, K->cat, &t, sess->mtp_hidden,
                                1, P, K->s_prev);
        if (e != OC_OK) { K2_MTP_RQ_UNDO(P, P); return e; }
        K->draft = k2_mtp_head_argmax(sess, K->s_prev, K->lg_draft);
        K->have_draft = true;
    }
    double t1 = oc_clock_mono_sec();
    if (st) st->t_mtp += t1 - t0;
    if (k > 0) {
        d[0] = K2_MTP_HOOK(K, P + 1, K->draft);
        for (uint32_t i = 1; i < k; i++) {
            /* Chained: hidden = previous s, token = previous draft, at P+i. */
            OcError e = k2_mtp_rows(sess, &K->buf, K->cat, &d[i - 1], K->s_prev,
                                    1, P + (int64_t)i, K->s);
            if (e != OC_OK) {
                K->have_draft = false;
                K2_MTP_RQ_UNDO(P, P);
                return e;
            }
            memcpy(K->s_prev, K->s, D * sizeof(float));
            d[i] = k2_mtp_head_argmax(sess, K->s_prev, K->lg_draft);
            d[i] = K2_MTP_HOOK(K, P + 1 + (int64_t)i, d[i]);
        }
    }
    double t2 = oc_clock_mono_sec();
    if (st) st->t_draft += t2 - t1;

    /* Verify [t, d_1..d_k] in one batched forward. */
    uint32_t rows[OC_K2_MTP_MAX_K + 1];
    rows[0] = t;
    for (uint32_t i = 0; i < k; i++) rows[i + 1] = d[i];
    OcError e = k2_main_rows(sess, &K->buf, rows, (size_t)k + 1, K->hid, K->lg);
    if (e != OC_OK) {
        sess->pos = P;
        K->have_draft = false;
        K2_MTP_RQ_UNDO(P, P);
        return e;
    }
    for (uint32_t i = 0; i <= k; i++) g[i] = oc_argmax(K->lg + (size_t)i * V, V);
    const uint32_t acc = oc_mtp_accept_prefix(d, g, k);
    double t3 = oc_clock_mono_sec();
    if (st) st->t_verify += t3 - t2;

    out_tokens[(*n_out)++] = t;
    for (uint32_t i = 0; i < acc; i++) out_tokens[(*n_out)++] = d[i];
    const int64_t P2 = P + 1 + (int64_t)acc;
    sess->pos = P2;                       /* roll back rejected rows */
    sess->last_token = rows[acc];
    if (sess->last_hidden != NULL)
        memcpy(sess->last_hidden, K->buf.x + (size_t)acc * D, D * sizeof(float));
    memcpy(logits, K->lg + (size_t)acc * V, V * sizeof(float));
    if (sess->prerouter) oc_prerouter_reset(sess->prerouter);

    /* Catch-up + next draft: slots P+1..P2 from ([d_1..d_acc, t'],
     * [h_P..h_{P+acc}]); the last row's output drafts the next d_1. */
    const uint32_t tn = g[acc];
    uint32_t crow[OC_K2_MTP_MAX_K + 1];
    for (uint32_t i = 0; i < acc; i++) crow[i] = d[i];
    crow[acc] = tn;
    size_t nc = (size_t)acc + 1;
    if ((uint64_t)P2 >= c->n_ctx) nc--;   /* no slot for the next draft */
    K->have_draft = false;
    /* The chained draft rows wrote head slots P+1..P+k-1 from draft inputs
     * and may have completed (fixed the mean of) a head page there; the
     * catch-up rewrites those positions, and a page it completes again
     * would keep that draft-derived mean. Drop them first. */
    if (ck_n > 0 && k > 1)
        oc_kvrq_ckpt_restore(sess->kv_rq, P, ck_n, K->rq_ckpt, c->n_layer,
                             P + 1);
    if (nc > 0) {
        e = k2_mtp_rows(sess, &K->buf, K->cat, crow, K->hid, nc, P + 1, K->s);
        if (e != OC_OK) {
            K2_MTP_RQ_UNDO(P2, P + 1);
            K->synced_pos = -1;          /* head KV above P is unknown */
            return e;
        }
        if (nc == (size_t)acc + 1) {
            memcpy(K->s_prev, K->s + acc * D, D * sizeof(float));
            K->draft = k2_mtp_head_argmax(sess, K->s_prev, K->lg_draft);
            K->have_draft = true;
        }
    }
    /* Undo the rejected rows: the main cache is real below P2, the head's
     * below P+1+nc (the catch-up rows P+1..P+nc). */
    K2_MTP_RQ_UNDO(P2, P + 1 + (int64_t)nc);
#undef K2_MTP_RQ_UNDO
    memcpy(sess->mtp_hidden, K->hid + (size_t)acc * D, D * sizeof(float));
    K->synced_pos = P2;
    if (st) {
        st->t_mtp += oc_clock_mono_sec() - t3;
        st->steps++;
        st->drafted += k;
        st->accepted += acc;
        st->emitted += *n_out;
        st->accept_hist[acc < 8 ? acc : 8]++;
        for (uint32_t i = 0; i < k && i < 8; i++) {
            st->draft_at[i]++;
            if (i < acc) st->accept_at[i]++;
        }
    }
    return OC_OK;
}

/* ─── Batched decode ─────────────────────────────────────────────────── */

OcError oc_batch_session_init(OcLlamaModel *model, size_t max_seqs,
                               OcBatchSession *out)
{
    if (model == NULL || out == NULL) return OC_ERR_INVALID_ARG;
    /* Batch decode only implements the RMSNorm Llama-family layer; reject
     * LayerNorm architectures (they use oc_llama_forward's dispatch). */
    if (model->arch == OC_ARCH_GPT2 || model->arch == OC_ARCH_GPTJ ||
        model->arch == OC_ARCH_GPTNEOX ||
        model->arch == OC_ARCH_FALCON)
        return OC_ERR_MODEL;
    /* K2-Horizon needs per-session MoVA / RoPE-table / gate scratch that the
     * shared batch workspace does not carry; qwen4exp's recurrent state is
     * sequential across the batch and equally unsupported. */
    if (model->cfg.is_k2 || model->cfg.is_qwen4exp) return OC_ERR_MODEL;
    if (model->cfg.num_experts > 0 && model->cfg.expert_intermediate_size == 0) {
        if (model->cfg.n_ff == 0) return OC_ERR_MODEL;
        model->cfg.expert_intermediate_size = model->cfg.n_ff;
    }
    if (max_seqs == 0) max_seqs = 1;
    if (max_seqs > OC_MAX_BATCH_SEQ) max_seqs = OC_MAX_BATCH_SEQ;
    memset(out, 0, sizeof(*out));
    out->model = model;
    out->max_seqs = max_seqs;
    if (model->cfg.uses_mla) {
        /* Must agree with kv_row_floats_for(): the latent, not the expanded
         * per-head K/V. Sizing this the old way allocated 12288 floats per
         * row per sequence -- about 76 GB for a 2-sequence 8k-context
         * LongCat batch, against the 3.6 GB the latent needs. */
        out->kv_row_floats = kv_row_floats_for(model);
    } else {
        out->kv_row_floats = (size_t)model->cfg.n_head_kv * model->cfg.kv_head_dim;
    }
    size_t per_layer, total;
    if (!oc_size_mul(model->cfg.n_ctx, out->kv_row_floats, &per_layer) ||
        !oc_size_mul(per_layer, max_seqs, &per_layer) ||
        !oc_size_mul(model->cfg.n_layer, per_layer, &total))
        return OC_ERR_MODEL;
    out->kv_k = xcalloc(total, sizeof(float));
    /* MLA reconstructs V from the cached latent; see the session path. */
    if (!model->cfg.uses_mla)
        out->kv_v = xcalloc(total, sizeof(float));
    size_t maxw = model->cfg.n_embd > model->cfg.n_ff ? model->cfg.n_embd : model->cfg.n_ff;
    if (model->cfg.expert_intermediate_size > maxw)
        maxw = model->cfg.expert_intermediate_size;
    if ((size_t)model->cfg.n_head * model->cfg.head_dim > maxw)
        maxw = (size_t)model->cfg.n_head * model->cfg.head_dim;
    out->x = xcalloc(model->cfg.n_embd, sizeof(float));
    out->normed = xcalloc(model->cfg.n_embd, sizeof(float));
    out->q = xcalloc((size_t)model->cfg.n_head * model->cfg.head_dim, sizeof(float));
    out->k = xcalloc(out->kv_row_floats, sizeof(float));
    out->v = xcalloc(out->kv_row_floats, sizeof(float));
    /* n_head*head_dim is what attention writes, but the Gemma-style sandwich
     * norms reuse this buffer as an n_embd-wide scratch for the branch
     * output. On a heavily-GQA model (Muse Glimmer: 32*128 = 4096 vs
     * n_embd 6656) that is the larger of the two, so size it for both. */
    out->attn_out = xcalloc(oc_max_sz((size_t)model->cfg.n_head *
                                      model->cfg.head_dim,
                                      (size_t)model->cfg.n_embd),
                            sizeof(float));
    out->ffn_gate = xcalloc(model->cfg.n_ff, sizeof(float));
    out->ffn_up = xcalloc(model->cfg.n_ff, sizeof(float));
    out->dequant_temp = xcalloc(maxw, sizeof(float));
    if (model->cfg.num_experts > 0) {
        /* The router spans routed AND zero-expert slots. Sizing this to
         * num_experts alone overruns it by zero_expert_count floats on every
         * MoE layer of every token -- 512 bytes per layer on LongCat-2.0. */
        out->router_logits = xcalloc((size_t)model->cfg.num_experts
                                     + model->cfg.zero_expert_count,
                                     sizeof(float));
        out->expert_gate = xcalloc(model->cfg.expert_intermediate_size, sizeof(float));
        out->expert_up = xcalloc(model->cfg.expert_intermediate_size, sizeof(float));
        out->expert_out = xcalloc(model->cfg.n_embd, sizeof(float));
        const size_t shexp_size = model->cfg.shared_expert_intermediate_size
                                    ? model->cfg.shared_expert_intermediate_size
                                    : model->cfg.expert_intermediate_size;
        out->shexp_gate = xcalloc(shexp_size, sizeof(float));
        out->shexp_up = xcalloc(shexp_size, sizeof(float));
        out->shexp_out = xcalloc(model->cfg.n_embd, sizeof(float));
    }
    /* MLA workspace: same shapes as oc_llama_session_init. Shared across
     * sequences, so it must be sized for one sequence only. */
    if (model->cfg.uses_mla) {
        out->mla_c_q = xcalloc(model->cfg.mla_q_lora_dim, sizeof(float));
        out->mla_c_kv = xcalloc(model->cfg.mla_kv_lora_dim, sizeof(float));
        out->mla_q_full = xcalloc((size_t)model->cfg.n_head * model->cfg.head_dim,
                                  sizeof(float));
        out->mla_kv_compressed = xcalloc(model->cfg.mla_kv_lora_dim +
                                         model->cfg.mla_q_rope_dim, sizeof(float));
        size_t mla_per_head = (size_t)model->cfg.n_head * model->cfg.mla_kv_lora_dim;
        out->mla_q_absorbed = xcalloc(mla_per_head, sizeof(float));
        out->mla_ctx_latent = xcalloc(mla_per_head, sizeof(float));
        out->mla_run_max = xcalloc(model->cfg.n_head, sizeof(float));
        out->mla_run_sum = xcalloc(model->cfg.n_head, sizeof(float));
        if (!out->mla_c_q || !out->mla_c_kv || !out->mla_q_full ||
            !out->mla_kv_compressed || !out->mla_q_absorbed ||
            !out->mla_ctx_latent || !out->mla_run_max || !out->mla_run_sum) {
            oc_batch_session_free(out);
            return OC_ERR_OOM;
        }
    }
    if (!out->kv_k || (!out->kv_v && !model->cfg.uses_mla) ||
        !out->x || !out->normed || !out->q ||
        !out->k || !out->v || !out->attn_out || !out->ffn_gate ||
        !out->ffn_up || !out->dequant_temp ||
        (model->cfg.num_experts > 0 &&
         (!out->router_logits || !out->expert_gate || !out->expert_up ||
          !out->expert_out || !out->shexp_gate || !out->shexp_up ||
          !out->shexp_out))) {
        oc_batch_session_free(out);
        return OC_ERR_OOM;
    }
    return OC_OK;
}

OcError oc_batch_forward(OcBatchSession *bs, OcBatchSeq *seqs)
{
    exl3_compute_error = OC_OK;
    if (bs == NULL || seqs == NULL) return OC_ERR_INVALID_ARG;
    OcLlamaModel *m = bs->model;
    /* Process each active sequence sequentially through the same weights.
     * This is a simple batch implementation - true parallel batch (multiple
     * sequences through the same matvec) requires a batched matvec. */
    for (size_t s = 0; s < bs->max_seqs; s++) {
        if (!seqs[s].active) continue;
        if (seqs[s].pos < 0 || (uint64_t)seqs[s].pos >= m->cfg.n_ctx)
            return OC_ERR_INVALID_ARG;
        /* Set up a temporary session view sharing the workspace. */
        /* Zeroed, not just field-by-field assigned: this struct has grown
         * several times (MLA scratch, Q8 KV code/scale pointers) and each
         * time the un-assigned tail became stack garbage that the forward
         * pass then wrote through. kv_type 0 is OC_KV_F32, which is what the
         * batch path uses. */
        OcLlamaSession tmp;
        memset(&tmp, 0, sizeof tmp);
        tmp.model = m;
        size_t sequence_stride;
        if (!oc_size_mul(m->cfg.n_layer, m->cfg.n_ctx, &sequence_stride) ||
            !oc_size_mul(sequence_stride, bs->kv_row_floats, &sequence_stride))
            return OC_ERR_MODEL;
        tmp.kv_k = bs->kv_k + s * sequence_stride;
        tmp.kv_v = bs->kv_v ? bs->kv_v + s * sequence_stride : NULL;
        tmp.kv_row_floats = bs->kv_row_floats;
        tmp.pos = seqs[s].pos;
        tmp.x = bs->x;
        tmp.normed = bs->normed;
        tmp.q = bs->q;
        tmp.k = bs->k;
        tmp.v = bs->v;
        tmp.attn_out = bs->attn_out;
        tmp.ffn_gate = bs->ffn_gate;
        tmp.ffn_up = bs->ffn_up;
        tmp.dequant_temp = bs->dequant_temp;
        tmp.logits = NULL;
        tmp.router_logits = bs->router_logits;
        tmp.expert_gate = bs->expert_gate;
        tmp.expert_up = bs->expert_up;
        tmp.expert_out = bs->expert_out;
        tmp.shexp_gate = bs->shexp_gate;
        tmp.shexp_up = bs->shexp_up;
        tmp.shexp_out = bs->shexp_out;
        tmp.mla_c_q = bs->mla_c_q;
        tmp.mla_c_kv = bs->mla_c_kv;
        tmp.mla_q_full = bs->mla_q_full;
        tmp.mla_kv_compressed = bs->mla_kv_compressed;
        tmp.mla_q_absorbed = bs->mla_q_absorbed;
        tmp.mla_ctx_latent = bs->mla_ctx_latent;
        tmp.mla_run_max = bs->mla_run_max;
        tmp.mla_run_sum = bs->mla_run_sum;

        /* Embed and forward. */
        embed_token(&tmp, seqs[s].token);
        for (uint32_t l = 0; l < m->cfg.n_layer; l++) {
            OcError error = forward_layer(&tmp, l);
            if (error != OC_OK) return error;
        }
        /* Final RMSNorm + lm_head. */
        oc_rms_norm_f32(tmp.x, m->final_norm, tmp.normed, m->cfg.n_embd,
                        m->cfg.rms_norm_eps);
        if (!m->cfg.uses_gemma4 && m->cfg.norm_scale != 1.0f) {
            for (size_t i = 0; i < m->cfg.n_embd; i++) tmp.normed[i] *= m->cfg.norm_scale;
        }
        if (seqs[s].logits != NULL) {
            matvec(&m->output, tmp.normed, seqs[s].logits, tmp.dequant_temp);
        }
        seqs[s].pos++;
        bs->pos[s] = seqs[s].pos;
    }
    return exl3_compute_error;
}

void oc_batch_session_free(OcBatchSession *bs)
{
    if (bs == NULL) return;
    free(bs->kv_k); free(bs->kv_v);
    free(bs->x); free(bs->normed);
    free(bs->q); free(bs->k); free(bs->v);
    free(bs->attn_out);
    free(bs->ffn_gate); free(bs->ffn_up);
    free(bs->dequant_temp);
    free(bs->router_logits);
    free(bs->expert_gate); free(bs->expert_up); free(bs->expert_out);
    free(bs->shexp_gate); free(bs->shexp_up); free(bs->shexp_out);
    free(bs->mla_c_q); free(bs->mla_c_kv);
    free(bs->mla_q_full); free(bs->mla_kv_compressed);
    free(bs->mla_q_absorbed); free(bs->mla_ctx_latent);
    free(bs->mla_run_max); free(bs->mla_run_sum);
    memset(bs, 0, sizeof(*bs));
}
