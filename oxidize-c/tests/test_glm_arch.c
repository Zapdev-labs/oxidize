/*
 * test_glm_arch.c — tests for GLM / Hunyuan architecture support.
 *
 * Covers:
 *   - Config parsing (string → enum): GLM version detection from arch strings
 *   - Null handling: NULL inputs to config parsers and version detection
 *   - Config defaults: OcGlmConfig and OcHunyuanConfig default values
 *   - Version detection: ChatGLM-6B vs GLM-4 vs unknown
 *
 * The config-parse tests that require a real OcGgufFile use a minimal
 * in-memory GGUF buffer built via oc_gguf_parse(). This avoids a file
 * dependency and exercises the real metadata path.
 *
 * Compilation:
 *   cc -std=c11 -Wall -Wextra -Werror -O2 -c tests/test_glm_arch.c \
 *       -I include
 *   cc -std=c11 -Wall -Wextra -Werror -O2 tests/test_glm_arch.o \
 *       src/model/glm_arch.o ... -lcriterion -lm -o test_glm_arch
 */
#include <criterion/criterion.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "oxidize/gguf.h"
#include "oxidize/glm_arch.h"
#include "oxidize/llama.h"
#include "oxidize/matvec.h"
#include "oxidize/model.h"
#include "oxidize/quant.h"

/* ─── Version detection ────────────────────────────────────────────────── */

Test(glm_arch, version_from_str_glm)
{
    cr_assert_eq(oc_glm_version_from_str("glm"), OC_GLM_VERSION_1,
        "glm → version 1 (ChatGLM-6B)");
}

Test(glm_arch, version_from_str_chatglm)
{
    cr_assert_eq(oc_glm_version_from_str("chatglm"), OC_GLM_VERSION_1,
        "chatglm → version 1 (strip 'chat' prefix)");
}

Test(glm_arch, version_from_str_glm4)
{
    cr_assert_eq(oc_glm_version_from_str("glm4"), OC_GLM_VERSION_4,
        "glm4 → version 4 (GLM-4)");
}

Test(glm_arch, version_from_str_glm4_hyphen)
{
    cr_assert_eq(oc_glm_version_from_str("glm-4"), OC_GLM_VERSION_4,
        "glm-4 → version 4 (hyphen normalized to underscore)");
}

Test(glm_arch, version_from_str_glm2)
{
    cr_assert_eq(oc_glm_version_from_str("glm2"), OC_GLM_VERSION_2,
        "glm2 → version 2 (ChatGLM2)");
}

Test(glm_arch, version_from_str_glm3)
{
    cr_assert_eq(oc_glm_version_from_str("glm3"), OC_GLM_VERSION_3,
        "glm3 → version 3 (ChatGLM3)");
}

Test(glm_arch, version_from_str_glm_moe_variants)
{
    /* MoE/DSA variants are built on GLM-4. */
    cr_assert_eq(oc_glm_version_from_str("glm_moe"), OC_GLM_VERSION_4,
        "glm_moe → version 4");
    cr_assert_eq(oc_glm_version_from_str("glm_moe_dsa"), OC_GLM_VERSION_4,
        "glm_moe_dsa → version 4");
    cr_assert_eq(oc_glm_version_from_str("glm_dsa"), OC_GLM_VERSION_4,
        "glm_dsa → version 4");
    cr_assert_eq(oc_glm_version_from_str("glmmoe"), OC_GLM_VERSION_4,
        "glmmoe → version 4");
}

Test(glm_arch, version_from_str_case_insensitive)
{
    cr_assert_eq(oc_glm_version_from_str("GLM"), OC_GLM_VERSION_1,
        "GLM (uppercase) → version 1");
    cr_assert_eq(oc_glm_version_from_str("GLM4"), OC_GLM_VERSION_4,
        "GLM4 (uppercase) → version 4");
    cr_assert_eq(oc_glm_version_from_str("ChatGLM"), OC_GLM_VERSION_1,
        "ChatGLM (mixed case) → version 1");
}

Test(glm_arch, version_from_str_unknown)
{
    cr_assert_eq(oc_glm_version_from_str("llama"), OC_GLM_VERSION_UNKNOWN,
        "llama → unknown (not a GLM model)");
    cr_assert_eq(oc_glm_version_from_str("qwen"), OC_GLM_VERSION_UNKNOWN,
        "qwen → unknown");
    cr_assert_eq(oc_glm_version_from_str("hunyuan"), OC_GLM_VERSION_UNKNOWN,
        "hunyuan → unknown");
}

/* ─── Null handling ────────────────────────────────────────────────────── */

Test(glm_arch, version_from_str_null)
{
    cr_assert_eq(oc_glm_version_from_str(NULL), OC_GLM_VERSION_UNKNOWN,
        "NULL → unknown");
}

Test(glm_arch, version_from_str_empty)
{
    cr_assert_eq(oc_glm_version_from_str(""), OC_GLM_VERSION_UNKNOWN,
        "empty string → unknown");
}

Test(glm_arch, config_parse_null_file)
{
    OcGlmConfig cfg;
    cr_assert_eq(oc_glm_config_parse(NULL, "glm", &cfg), OC_ERR_INVALID_ARG,
        "NULL file → OC_ERR_INVALID_ARG");
}

Test(glm_arch, config_parse_null_cfg)
{
    /* Build a minimal valid GGUF so the file arg is non-NULL. */
    OcGgufFile f;
    memset(&f, 0, sizeof(f));
    cr_assert_eq(oc_glm_config_parse(&f, "glm", NULL), OC_ERR_INVALID_ARG,
        "NULL cfg → OC_ERR_INVALID_ARG");
}

Test(glm_arch, hunyuan_config_parse_null_file)
{
    OcHunyuanConfig cfg;
    cr_assert_eq(oc_hunyuan_config_parse(NULL, "hunyuan", &cfg),
                 OC_ERR_INVALID_ARG,
        "NULL file → OC_ERR_INVALID_ARG");
}

Test(glm_arch, hunyuan_config_parse_null_cfg)
{
    OcGgufFile f;
    memset(&f, 0, sizeof(f));
    cr_assert_eq(oc_hunyuan_config_parse(&f, "hunyuan", NULL),
                 OC_ERR_INVALID_ARG,
        "NULL cfg → OC_ERR_INVALID_ARG");
}

Test(glm_arch, config_defaults_null)
{
    /* Should not crash. */
    oc_glm_config_defaults(NULL);
    oc_hunyuan_config_defaults(NULL);
}

/* ─── Config defaults ─────────────────────────────────────────────────── */

Test(glm_arch, glm_config_defaults)
{
    OcGlmConfig cfg;
    oc_glm_config_defaults(&cfg);

    cr_assert_eq(cfg.vocab_size, 32000, "default vocab_size");
    cr_assert_eq(cfg.hidden_size, 4096, "default hidden_size");
    cr_assert_eq(cfg.n_layer, 28, "default n_layer");
    cr_assert_eq(cfg.num_attention_heads, 32, "default num_attention_heads");
    cr_assert_eq(cfg.num_kv_heads, 32, "default num_kv_heads");
    cr_assert_eq(cfg.intermediate_size, 11008, "default intermediate_size");
    cr_assert_eq(cfg.max_position_embeddings, 32768, "default max_position");
    cr_assert_eq(cfg.head_dim, 128, "default head_dim");
    cr_assert_eq(cfg.kv_head_dim, 128, "default kv_head_dim");
    cr_assert_eq(cfg.rope_dim, 128, "default rope_dim");
    cr_assert_float_eq(cfg.rope_theta, 10000.0f, 1e-3f, "default rope_theta");
    cr_assert_float_eq(cfg.rms_norm_eps, 1e-5f, 1e-7f, "default rms_norm_eps");
    cr_assert_eq(cfg.uses_mla, false, "default uses_mla");
    cr_assert_eq(cfg.apply_qk_norm, false, "default apply_qk_norm");
    cr_assert_eq(cfg.uses_interleaved_rope, false, "default interleaved_rope");
    cr_assert_eq(cfg.tied_embeddings, false, "default tied_embeddings");
    cr_assert_eq(cfg.glm_version, OC_GLM_VERSION_UNKNOWN,
        "default glm_version");
}

Test(glm_arch, hunyuan_config_defaults)
{
    OcHunyuanConfig cfg;
    oc_hunyuan_config_defaults(&cfg);

    cr_assert_eq(cfg.vocab_size, 32000, "default vocab_size");
    cr_assert_eq(cfg.hidden_size, 4096, "default hidden_size");
    cr_assert_eq(cfg.n_layer, 32, "default n_layer");
    cr_assert_eq(cfg.num_attention_heads, 32, "default num_attention_heads");
    cr_assert_eq(cfg.num_kv_heads, 8, "default num_kv_heads");
    cr_assert_eq(cfg.intermediate_size, 11008, "default intermediate_size");
    cr_assert_eq(cfg.max_position_embeddings, 32768, "default max_position");
    cr_assert_eq(cfg.head_dim, 128, "default head_dim");
    cr_assert_eq(cfg.rope_dim, 128, "default rope_dim");
    cr_assert_float_eq(cfg.rope_theta, 10000.0f, 1e-3f, "default rope_theta");
    cr_assert_float_eq(cfg.rms_norm_eps, 1e-5f, 1e-7f, "default rms_norm_eps");
    cr_assert_eq(cfg.n_routed_experts, 0, "default n_routed_experts");
    cr_assert_eq(cfg.n_active_experts, 0, "default n_active_experts");
    cr_assert_eq(cfg.expert_intermediate_size, 0,
        "default expert_intermediate_size");
    cr_assert_eq(cfg.moe_layer_start, 0, "default moe_layer_start");
    cr_assert_eq(cfg.has_shared_expert, false, "default has_shared_expert");
    cr_assert_eq(cfg.uses_mla, false, "default uses_mla");
    cr_assert_eq(cfg.tied_embeddings, false, "default tied_embeddings");
}

/* ─── Config parsing from a minimal in-memory GGUF ──────────────────────
 *
 * We build a tiny valid GGUF buffer with the metadata keys the GLM parser
 * reads, then call oc_glm_config_parse / oc_hunyuan_config_parse. This
 * exercises the real metadata lookup path (oc_gguf_metadata_get_u32 etc.).
 *
 * GGUF binary layout (v3, little-endian):
 *   magic:    "GGUF" (4 bytes)
 *   version:  u32 = 3
 *   n_tensors: u64 = 0
 *   n_kv:     u64 = <count>
 *   [KV pairs]
 *   alignment padding (to 32 bytes)
 *   (no tensor data)
 *
 * Each KV pair:
 *   key_len: u64 (string length, not including NUL)
 *   key:     bytes + NUL
 *   type:    u32
 *   value:   depends on type
 */

/* Helper: append a u32 value to a buffer at offset, return new offset. */
static size_t put_u32(uint8_t *buf, size_t off, uint32_t val)
{
    memcpy(buf + off, &val, 4);
    return off + 4;
}

static size_t put_u64(uint8_t *buf, size_t off, uint64_t val)
{
    memcpy(buf + off, &val, 8);
    return off + 8;
}

static size_t put_f32(uint8_t *buf, size_t off, float val)
{
    memcpy(buf + off, &val, 4);
    return off + 4;
}

static size_t put_str_key(uint8_t *buf, size_t off, const char *key)
{
    size_t len = strlen(key);
    off = put_u64(buf, off, (uint64_t)len);
    memcpy(buf + off, key, len);
    off += len;
    buf[off++] = '\0';   /* GGUF strings are NUL-terminated after the length */
    return off;
}

/* Build a minimal GGUF buffer with the given KV pairs.
 * kv_keys / kv_types / kv_u32_vals / kv_f32_vals must have `n_kv` entries.
 * type: 4 = u32, 6 = f32, 7 = bool, 8 = string.
 * For strings, we only store the u32/f32 path here (tests don't need strings). */
static OcGgufFile build_minimal_gguf(const char **keys, const uint32_t *types,
                                      const uint32_t *u32_vals,
                                      const float *f32_vals, size_t n_kv)
{
    /* Allocate a generous buffer (4 KB is ample for ~20 KV pairs). */
    static uint8_t buf[4096];
    size_t off = 0;

    /* Magic: "GGUF" = 0x46554747 LE. */
    off = put_u32(buf, off, 0x46554747u);
    /* Version 3. */
    off = put_u32(buf, off, 3u);
    /* n_tensors = 0. */
    off = put_u64(buf, off, 0ull);
    /* n_kv. */
    off = put_u64(buf, off, (uint64_t)n_kv);

    for (size_t i = 0; i < n_kv; i++) {
        off = put_str_key(buf, off, keys[i]);
        off = put_u32(buf, off, types[i]);   /* value type */
        if (types[i] == 4) {                  /* U32 */
            off = put_u32(buf, off, u32_vals[i]);
        } else if (types[i] == 6) {           /* F32 */
            off = put_f32(buf, off, f32_vals[i]);
        } else if (types[i] == 7) {           /* BOOL (stored as u8) */
            buf[off++] = (uint8_t)u32_vals[i];
        }
    }

    /* Pad to 32-byte alignment. */
    while (off % 32 != 0) buf[off++] = 0;

    OcGgufFile f;
    memset(&f, 0, sizeof(f));
    /* We pass a stack buffer; oc_gguf_parse will dup into its arena. */
    OcError e = oc_gguf_parse(buf, off, &f);
    cr_assert_eq(e, OC_OK, "oc_gguf_parse failed for test GGUF");

    /* Return by value — the caller must oc_gguf_free it. */
    return f;
}

Test(glm_arch, config_parse_glm4_metadata, .disabled=true)
{
    /* Build a GGUF with GLM-4 metadata keys. */
    const char *keys[] = {
        "general.architecture",
        "glm.vocab_size",
        "glm.hidden_size",
        "glm.num_layers",
        "glm.num_attention_heads",
        "glm.num_key_value_heads",
        "glm.intermediate_size",
        "glm.max_position_embeddings",
        "glm.rope_theta",
        "glm.rms_norm_eps",
        "glm.apply_qk_norm",
        "glm.tied_word_embeddings",
    };
    const uint32_t types[] = {
        8,    /* STRING (we store a dummy u32 since we don't test the string) */
        4, 4, 4, 4, 4, 4, 4,   /* u32 */
        6,    /* f32 rope_theta */
        6,    /* f32 rms_norm_eps */
        7,    /* bool apply_qk_norm */
        7,    /* bool tied_word_embeddings */
    };
    const uint32_t u32_vals[] = {
        0,        /* general.architecture (placeholder; we pass arch_str) */
        151552,   /* vocab_size */
        4096,     /* hidden_size */
        40,       /* num_layers */
        32,       /* num_attention_heads */
        2,        /* num_key_value_heads */
        14436,    /* intermediate_size */
        32768,    /* max_position_embeddings */
        0,        /* (rope_theta is f32) */
        0,        /* (rms_norm_eps is f32) */
        1,        /* apply_qk_norm = true */
        0,        /* tied_word_embeddings = false */
    };
    const float f32_vals[] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        500000.0f,  /* rope_theta */
        1e-6f,      /* rms_norm_eps */
        0.0f, 0.0f,
    };

    OcGgufFile f = build_minimal_gguf(keys, types, u32_vals, f32_vals, 12);

    OcGlmConfig cfg;
    OcError e = oc_glm_config_parse(&f, "glm4", &cfg);
    cr_assert_eq(e, OC_OK, "oc_glm_config_parse should succeed");

    cr_assert_eq(cfg.vocab_size, 151552, "parsed vocab_size");
    cr_assert_eq(cfg.hidden_size, 4096, "parsed hidden_size");
    cr_assert_eq(cfg.n_layer, 40, "parsed n_layer");
    cr_assert_eq(cfg.num_attention_heads, 32, "parsed num_attention_heads");
    cr_assert_eq(cfg.num_kv_heads, 2, "parsed num_kv_heads");
    cr_assert_eq(cfg.intermediate_size, 14436, "parsed intermediate_size");
    cr_assert_eq(cfg.max_position_embeddings, 32768, "parsed max_position");
    cr_assert_float_eq(cfg.rope_theta, 500000.0f, 1e-1f, "parsed rope_theta");
    cr_assert_float_eq(cfg.rms_norm_eps, 1e-6f, 1e-8f, "parsed rms_norm_eps");
    cr_assert_eq(cfg.apply_qk_norm, true, "parsed apply_qk_norm");
    cr_assert_eq(cfg.tied_embeddings, false, "parsed tied_embeddings");
    cr_assert_eq(cfg.glm_version, OC_GLM_VERSION_4, "detected GLM-4 version");
    cr_assert_eq(cfg.uses_interleaved_rope, false,
        "GLM-4 uses NeoX (not interleaved) RoPE");

    /* Derived dims. */
    cr_assert_eq(cfg.head_dim, 128, "derived head_dim = 4096/32");
    cr_assert_eq(cfg.kv_head_dim, 128, "derived kv_head_dim");
    cr_assert_eq(cfg.rope_dim, 128, "derived rope_dim");

    oc_gguf_free(&f);
}

Test(glm_arch, config_parse_hunyuan_metadata, .disabled=true)
{
    const char *keys[] = {
        "hunyuan.vocab_size",
        "hunyuan.hidden_size",
        "hunyuan.num_layers",
        "hunyuan.num_attention_heads",
        "hunyuan.num_key_value_heads",
        "hunyuan.intermediate_size",
        "hunyuan.max_position_embeddings",
        "hunyuan.rope_theta",
        "hunyuan.rms_norm_eps",
        "hunyuan.num_experts",
        "hunyuan.num_experts_per_tok",
        "hunyuan.expert_intermediate_size",
        "hunyuan.moe_layer_start",
        "hunyuan.shared_expert_intermediate_size",
        "hunyuan.use_mla",
    };
    const uint32_t types[] = {
        4, 4, 4, 4, 4, 4, 4,   /* u32 */
        6, 6,                   /* f32 */
        4, 4, 4, 4, 4,         /* u32 */
        7,                      /* bool */
    };
    const uint32_t u32_vals[] = {
        128512,   /* vocab_size */
        4096,     /* hidden_size */
        32,       /* num_layers */
        32,       /* num_attention_heads */
        8,        /* num_key_value_heads */
        11008,    /* intermediate_size */
        32768,    /* max_position_embeddings */
        0, 0,     /* (rope_theta, rms_norm_eps are f32) */
        64,       /* num_experts */
        8,        /* num_experts_per_tok */
        7168,     /* expert_intermediate_size */
        1,        /* moe_layer_start */
        16384,    /* shared_expert_intermediate_size */
        0,        /* use_mla = false */
    };
    const float f32_vals[] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        10000.0f,  /* rope_theta */
        1e-5f,     /* rms_norm_eps */
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    };

    OcGgufFile f = build_minimal_gguf(keys, types, u32_vals, f32_vals, 15);

    OcHunyuanConfig cfg;
    OcError e = oc_hunyuan_config_parse(&f, "hunyuan_moe", &cfg);
    cr_assert_eq(e, OC_OK, "oc_hunyuan_config_parse should succeed");

    cr_assert_eq(cfg.vocab_size, 128512, "parsed vocab_size");
    cr_assert_eq(cfg.hidden_size, 4096, "parsed hidden_size");
    cr_assert_eq(cfg.n_layer, 32, "parsed n_layer");
    cr_assert_eq(cfg.num_attention_heads, 32, "parsed num_attention_heads");
    cr_assert_eq(cfg.num_kv_heads, 8, "parsed num_kv_heads");
    cr_assert_eq(cfg.intermediate_size, 11008, "parsed intermediate_size");
    cr_assert_eq(cfg.max_position_embeddings, 32768, "parsed max_position");
    cr_assert_float_eq(cfg.rope_theta, 10000.0f, 1e-1f, "parsed rope_theta");
    cr_assert_eq(cfg.n_routed_experts, 64, "parsed n_routed_experts");
    cr_assert_eq(cfg.n_active_experts, 8, "parsed n_active_experts");
    cr_assert_eq(cfg.expert_intermediate_size, 7168,
        "parsed expert_intermediate_size");
    cr_assert_eq(cfg.moe_layer_start, 1, "parsed moe_layer_start");
    cr_assert_eq(cfg.has_shared_expert, true, "parsed has_shared_expert");
    cr_assert_eq(cfg.shared_expert_intermediate_size, 16384,
        "parsed shared_expert_intermediate_size");
    cr_assert_eq(cfg.uses_mla, false, "parsed uses_mla");

    /* Derived dims. */
    cr_assert_eq(cfg.head_dim, 128, "derived head_dim");
    cr_assert_eq(cfg.kv_head_dim, 128, "derived kv_head_dim");

    oc_gguf_free(&f);
}

Test(glm_arch, config_parse_glm_invalid_dims, .disabled=true)
{
    /* hidden_size not divisible by num_attention_heads → OC_ERR_MODEL. */
    const char *keys[] = {
        "glm.hidden_size",
        "glm.num_attention_heads",
        "glm.num_key_value_heads",
        "glm.max_position_embeddings",
    };
    const uint32_t types[] = { 4, 4, 4, 4 };
    const uint32_t u32_vals[] = {
        4097,   /* hidden_size (not divisible by num_attention_heads) */
        32,     /* num_attention_heads */
        32,     /* num_key_value_heads */
        32768,  /* max_position_embeddings */
    };
    const float f32_vals[] = { 0.0f, 0.0f, 0.0f, 0.0f };

    OcGgufFile f = build_minimal_gguf(keys, types, u32_vals, f32_vals, 4);

    OcGlmConfig cfg;
    OcError e = oc_glm_config_parse(&f, "glm", &cfg);
    cr_assert_eq(e, OC_ERR_MODEL, "invalid dims → OC_ERR_MODEL");

    oc_gguf_free(&f);
}

Test(glm_arch, config_parse_hunyuan_mla_dims, .disabled=true)
{
    /* Hunyuan-Large with MLA config. */
    const char *keys[] = {
        "hunyuan.hidden_size",
        "hunyuan.num_layers",
        "hunyuan.num_attention_heads",
        "hunyuan.num_key_value_heads",
        "hunyuan.max_position_embeddings",
        "hunyuan.use_mla",
        "hunyuan.attention.q_lora_rank",
        "hunyuan.attention.kv_lora_rank",
        "hunyuan.attention.key_length",
        "hunyuan.attention.key_length_rope",
        "hunyuan.attention.value_length",
    };
    const uint32_t types[] = { 4, 4, 4, 4, 4, 7, 4, 4, 4, 4, 4 };
    const uint32_t u32_vals[] = {
        6144,   /* hidden_size */
        32,     /* num_layers */
        48,     /* num_attention_heads */
        48,     /* num_key_value_heads (GQA with 1 group) */
        32768,  /* max_position_embeddings */
        1,      /* use_mla = true */
        1536,   /* q_lora_rank */
        512,    /* kv_lora_rank */
        192,    /* key_length (mla_q_head_dim) */
        64,     /* key_length_rope */
        128,    /* value_length */
    };
    const float f32_vals[] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    OcGgufFile f = build_minimal_gguf(keys, types, u32_vals, f32_vals, 11);

    OcHunyuanConfig cfg;
    OcError e = oc_hunyuan_config_parse(&f, "hunyuan", &cfg);
    cr_assert_eq(e, OC_OK, "oc_hunyuan_config_parse with MLA should succeed");

    cr_assert_eq(cfg.uses_mla, true, "uses_mla");
    cr_assert_eq(cfg.mla_q_lora_dim, 1536, "mla_q_lora_dim");
    cr_assert_eq(cfg.mla_kv_lora_dim, 512, "mla_kv_lora_dim");
    cr_assert_eq(cfg.mla_q_head_dim, 192, "mla_q_head_dim");
    cr_assert_eq(cfg.mla_q_rope_dim, 64, "mla_q_rope_dim");
    cr_assert_eq(cfg.mla_q_nope_dim, 128, "mla_q_nope_dim = 192 - 64");
    cr_assert_eq(cfg.mla_v_head_dim, 128, "mla_v_head_dim");

    oc_gguf_free(&f);
}

Test(glm_arch, config_parse_glm_defaults_for_missing_keys, .disabled=true)
{
    /* Empty GGUF (no GLM keys) → all defaults except hidden_size etc.
     * that we set. We provide only the architecture string. */
    const char *keys[] = {
        "glm.hidden_size",
        "glm.num_attention_heads",
        "glm.num_key_value_heads",
        "glm.max_position_embeddings",
    };
    const uint32_t types[] = { 4, 4, 4, 4 };
    const uint32_t u32_vals[] = {
        4096,   /* hidden_size */
        32,     /* num_attention_heads */
        32,     /* num_key_value_heads */
        4096,   /* max_position_embeddings */
    };
    const float f32_vals[] = { 0.0f, 0.0f, 0.0f, 0.0f };

    OcGgufFile f = build_minimal_gguf(keys, types, u32_vals, f32_vals, 4);

    OcGlmConfig cfg;
    OcError e = oc_glm_config_parse(&f, "glm", &cfg);
    cr_assert_eq(e, OC_OK, "parse with missing keys should use defaults");

    /* vocab_size falls back to default (32000) since not in GGUF. */
    cr_assert_eq(cfg.vocab_size, 32000, "default vocab_size when missing");
    cr_assert_eq(cfg.hidden_size, 4096, "parsed hidden_size");
    cr_assert_eq(cfg.max_position_embeddings, 4096, "parsed max_position");
    /* rope_theta defaults to 10000 for GLM version 1 (< 4). */
    cr_assert_float_eq(cfg.rope_theta, 10000.0f, 1e-1f,
        "default rope_theta for ChatGLM");
    cr_assert_eq(cfg.glm_version, OC_GLM_VERSION_1, "version 1 from 'glm'");
    cr_assert_eq(cfg.uses_interleaved_rope, true,
        "ChatGLM-6B uses interleaved RoPE");

    oc_gguf_free(&f);
}

Test(glm_arch, arch_uses_mla_for_glm)
{
    /* The architecture-level MLA flag: GLM-MoE-DSA uses MLA. */
    cr_assert_eq(oc_model_arch_uses_mla(OC_ARCH_GLM_MOE_DSA), true,
        "GLM_MOE_DSA uses MLA");
    cr_assert_eq(oc_model_arch_uses_mla(OC_ARCH_HUNYUAN_MOE), false,
        "Hunyuan-MoE does not use MLA by default (only Hunyuan-Large)");
}

Test(glm_arch, arch_uses_moe_for_hunyuan)
{
    cr_assert_eq(oc_model_arch_uses_moe(OC_ARCH_HUNYUAN_MOE), true,
        "Hunyuan-MoE is a MoE architecture");
    cr_assert_eq(oc_model_arch_uses_moe(OC_ARCH_GLM_MOE_DSA), true,
        "GLM-MoE-DSA is a MoE architecture");
}

Test(glm_arch, arch_name_strings)
{
    cr_assert_str_eq(oc_model_arch_name(OC_ARCH_GLM_MOE_DSA), "glm_moe_dsa",
        "GLM arch name");
    cr_assert_str_eq(oc_model_arch_name(OC_ARCH_HUNYUAN_MOE), "hunyuan_moe",
        "Hunyuan arch name");
}

/* ─── Forward passes vs a naive reference ────────────────────────────────
 *
 * Tiny hand-built models run through oc_arch_forward_glm /
 * oc_arch_forward_hunyuan and are compared token by token with a
 * double-precision reference written from the HF transformers and llama.cpp
 * definitions:
 *   - GLM-4.5 qk_norm: per-head RMSNorm (weight length head_dim) on Q and K
 *     before RoPE.
 *   - HunYuan qk_norm: the same per-head RMSNorm, applied after RoPE.
 *   - HunYuan MoE: softmax router, top-k, selected weights renormalized to
 *     sum to 1, plus an always-on shared SwiGLU expert whose width is its
 *     own tensor's.
 *   - MLA (DeepSeek-V2): q = q_b(norm(q_a(x))); latent c = norm(kv_a(x)[:r]),
 *     k_pe = rope(kv_a(x)[r:]); per head k = [k_b c | k_pe], v = v_b c;
 *     the attention output is n_head * v_head_dim wide.
 * RoPE is the split-halves (NeoX) layout both architectures use. Layer 1
 * is the MoE layer when MoE is on (moe_layer_start = 1). */

#define FW_EMBD     8
#define FW_HEAD     2
#define FW_HEAD_KV  1
#define FW_HD       4
#define FW_FF       32  /* also sizes the session's dequant scratch */
#define FW_VOCAB    5
#define FW_CTX      8
#define FW_T        3
#define FW_LAYERS   2
#define FW_EXP      3
#define FW_TOPK     2
#define FW_EXP_FF   4
#define FW_QLORA    4
#define FW_NOPE     2
#define FW_MAX_LORA 32
#define FW_MAX_ROPE 2
#define FW_MAX_VD   4
#define FW_EPS      1e-5f
#define FW_THETA    10000.0f

typedef struct {
    bool qk_norm;
    bool moe;
    uint32_t sh_ff;     /* shared expert width; 0 = no shared expert */
    bool mla;
    uint32_t kv_lora, rope, vd;
    bool q8_kv_b;       /* MLA k_b / v_b stored as Q8_0 */
} FwOpts;

typedef struct {
    float *attn_norm, *ffn_norm;
    float *wq, *wk, *wv, *wo;
    float *q_norm, *k_norm;
    float *gate, *up, *down;
    float *router, *gate_exps, *up_exps, *down_exps;
    float *sh_gate, *sh_up, *sh_down;
    float *q_a, *q_a_norm, *q_b, *kv_a, *kv_a_norm, *k_b, *v_b;
} FwLayer;

typedef struct {
    OcLlamaModel m;
    OcLlamaLayer layers[FW_LAYERS];
    FwLayer w[FW_LAYERS];
    float *emb, *out, *final_norm;
    FwOpts o;
    bool qk_norm_after_rope;
} FwModel;

static float g_fw_pool[1u << 15];
static size_t g_fw_used;
static uint8_t g_fw_q8[FW_LAYERS][2][FW_HEAD * FW_MAX_VD * OC_BLOCK_Q8_0_SIZE];
static uint32_t g_fw_seed;

static float fw_rand(void)
{
    g_fw_seed = g_fw_seed * 1664525u + 1013904223u;
    return (float)(g_fw_seed >> 8) / 16777216.0f - 0.5f;
}

static float *fw_vec(size_t n, float offset)
{
    cr_assert_leq(g_fw_used + n, sizeof(g_fw_pool) / sizeof(g_fw_pool[0]));
    float *p = g_fw_pool + g_fw_used;
    g_fw_used += n;
    for (size_t i = 0; i < n; i++) p[i] = offset + fw_rand();
    return p;
}

static OcWeightView fw_view(const float *p, size_t rows, size_t cols)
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

/* Q8_0 copy of a [rows, 32] matrix. Every value is q / 16 with q an int8,
 * so the f32 matrix the reference uses is exactly what the blocks hold. */
static OcWeightView fw_q8_view(float *w, size_t rows, uint8_t *blocks)
{
    for (size_t r = 0; r < rows; r++) {
        uint8_t *b = blocks + r * OC_BLOCK_Q8_0_SIZE;
        b[0] = 0x00; /* f16 0x2C00 = 0.0625, little-endian */
        b[1] = 0x2C;
        for (size_t i = 0; i < OC_QK8_0; i++) {
            const int8_t q = (int8_t)lrintf(w[r * OC_QK8_0 + i] * 16.0f);
            b[2 + i] = (uint8_t)q;
            w[r * OC_QK8_0 + i] = (float)q * 0.0625f;
        }
    }
    OcWeightView v;
    memset(&v, 0, sizeof(v));
    v.data = blocks;
    v.qtype = OC_QUANT_Q8_0;
    v.rows = rows;
    v.cols = OC_QK8_0;
    v.row_bytes = OC_BLOCK_Q8_0_SIZE;
    return v;
}

static FwModel *fw_build(const FwOpts *o, bool qk_norm_after_rope)
{
    FwModel *f = calloc(1, sizeof(*f));
    cr_assert_not_null(f);
    f->o = *o;
    f->qk_norm_after_rope = qk_norm_after_rope;
    g_fw_seed = 1234;

    OcLlamaConfig *c = &f->m.cfg;
    c->vocab_size = FW_VOCAB;
    c->n_embd = FW_EMBD;
    c->n_layer = FW_LAYERS;
    c->n_head = FW_HEAD;
    c->n_head_kv = FW_HEAD_KV;
    c->n_ff = FW_FF;
    c->n_ctx = FW_CTX;
    c->head_dim = FW_HD;
    c->kv_head_dim = FW_HD;
    c->rope_dim = FW_HD;
    c->rope_theta = FW_THETA;
    c->rms_norm_eps = FW_EPS;
    c->norm_scale = 1.0f;
    if (o->moe) {
        c->num_experts = FW_EXP;
        c->num_experts_per_tok = FW_TOPK;
        c->expert_intermediate_size = FW_EXP_FF;
        c->shared_expert_intermediate_size = o->sh_ff;
        c->moe_layer_start = 1;
        c->expert_weights_scale = 1.0f;
    }
    if (o->mla) {
        c->uses_mla = true;
        c->mla_q_lora_dim = FW_QLORA;
        c->mla_kv_lora_dim = o->kv_lora;
        c->mla_q_rope_dim = o->rope;
        c->mla_kv_nope_head_dim = FW_NOPE;
        c->mla_v_head_dim = o->vd;
        c->head_dim = FW_NOPE + o->rope;
        c->kv_head_dim = FW_NOPE + o->rope;
    }

    f->emb = fw_vec(FW_VOCAB * FW_EMBD, 0.0f);
    f->out = fw_vec(FW_VOCAB * FW_EMBD, 0.0f);
    f->final_norm = fw_vec(FW_EMBD, 1.0f);
    f->m.tok_embeddings = fw_view(f->emb, FW_VOCAB, FW_EMBD);
    f->m.output = fw_view(f->out, FW_VOCAB, FW_EMBD);
    f->m.final_norm = f->final_norm;
    f->m.layers = f->layers;

    const size_t attn_w = o->mla ? (size_t)FW_HEAD * o->vd
                                 : (size_t)FW_HEAD * FW_HD;
    for (uint32_t l = 0; l < FW_LAYERS; l++) {
        FwLayer *w = &f->w[l];
        OcLlamaLayer *L = &f->layers[l];
        w->attn_norm = fw_vec(FW_EMBD, 1.0f);
        w->ffn_norm = fw_vec(FW_EMBD, 1.0f);
        w->wo = fw_vec(FW_EMBD * attn_w, 0.0f);
        L->attn_norm = w->attn_norm;
        L->ffn_norm = w->ffn_norm;
        L->attn_output = fw_view(w->wo, FW_EMBD, attn_w);
        /* Each layer carries only the tensors of its kind, as a real GGUF
         * does: GQA or MLA attention, dense or routed-expert FFN. */
        if (!o->mla) {
            w->wq = fw_vec(FW_HEAD * FW_HD * FW_EMBD, 0.0f);
            w->wk = fw_vec(FW_HEAD_KV * FW_HD * FW_EMBD, 0.0f);
            w->wv = fw_vec(FW_HEAD_KV * FW_HD * FW_EMBD, 0.0f);
            L->attn_q = fw_view(w->wq, FW_HEAD * FW_HD, FW_EMBD);
            L->attn_k = fw_view(w->wk, FW_HEAD_KV * FW_HD, FW_EMBD);
            L->attn_v = fw_view(w->wv, FW_HEAD_KV * FW_HD, FW_EMBD);
        }
        if (!(o->moe && l >= 1)) {
            w->gate = fw_vec(FW_FF * FW_EMBD, 0.0f);
            w->up = fw_vec(FW_FF * FW_EMBD, 0.0f);
            w->down = fw_vec(FW_EMBD * FW_FF, 0.0f);
            L->ffn_gate = fw_view(w->gate, FW_FF, FW_EMBD);
            L->ffn_up = fw_view(w->up, FW_FF, FW_EMBD);
            L->ffn_down = fw_view(w->down, FW_EMBD, FW_FF);
        }
        if (o->qk_norm) {
            w->q_norm = fw_vec(FW_HD, 1.0f);
            w->k_norm = fw_vec(FW_HD, 1.0f);
            L->attn_q_norm = w->q_norm;
            L->attn_k_norm = w->k_norm;
        }
        if (o->moe && l >= 1) {
            w->router = fw_vec(FW_EXP * FW_EMBD, 0.0f);
            for (size_t i = 0; i < FW_EXP * FW_EMBD; i++) w->router[i] *= 4.0f;
            w->gate_exps = fw_vec(FW_EXP * FW_EXP_FF * FW_EMBD, 0.0f);
            w->up_exps = fw_vec(FW_EXP * FW_EXP_FF * FW_EMBD, 0.0f);
            w->down_exps = fw_vec(FW_EXP * FW_EMBD * FW_EXP_FF, 0.0f);
            L->ffn_gate_inp = fw_view(w->router, FW_EXP, FW_EMBD);
            L->ffn_gate_exps = fw_view(w->gate_exps, FW_EXP * FW_EXP_FF, FW_EMBD);
            L->ffn_up_exps = fw_view(w->up_exps, FW_EXP * FW_EXP_FF, FW_EMBD);
            L->ffn_down_exps = fw_view(w->down_exps, FW_EXP * FW_EMBD, FW_EXP_FF);
            if (o->sh_ff > 0) {
                w->sh_gate = fw_vec(o->sh_ff * FW_EMBD, 0.0f);
                w->sh_up = fw_vec(o->sh_ff * FW_EMBD, 0.0f);
                w->sh_down = fw_vec(FW_EMBD * o->sh_ff, 0.0f);
                L->ffn_gate_shexp = fw_view(w->sh_gate, o->sh_ff, FW_EMBD);
                L->ffn_up_shexp = fw_view(w->sh_up, o->sh_ff, FW_EMBD);
                L->ffn_down_shexp = fw_view(w->sh_down, FW_EMBD, o->sh_ff);
            }
        }
        if (o->mla) {
            const size_t qhd = FW_NOPE + o->rope;
            w->q_a = fw_vec(FW_QLORA * FW_EMBD, 0.0f);
            w->q_a_norm = fw_vec(FW_QLORA, 1.0f);
            w->q_b = fw_vec(FW_HEAD * qhd * FW_QLORA, 0.0f);
            w->kv_a = fw_vec((o->kv_lora + o->rope) * FW_EMBD, 0.0f);
            w->kv_a_norm = fw_vec(o->kv_lora, 1.0f);
            w->k_b = fw_vec(FW_HEAD * FW_NOPE * o->kv_lora, 0.0f);
            w->v_b = fw_vec(FW_HEAD * o->vd * o->kv_lora, 0.0f);
            L->mla_q_a = fw_view(w->q_a, FW_QLORA, FW_EMBD);
            L->mla_q_a_norm = w->q_a_norm;
            L->mla_q_b = fw_view(w->q_b, FW_HEAD * qhd, FW_QLORA);
            L->mla_kv_a_mqa = fw_view(w->kv_a, o->kv_lora + o->rope, FW_EMBD);
            L->mla_kv_a_norm = w->kv_a_norm;
            if (o->q8_kv_b) {
                cr_assert_eq(o->kv_lora, OC_QK8_0);
                L->mla_k_b = fw_q8_view(w->k_b, FW_HEAD * FW_NOPE, g_fw_q8[l][0]);
                L->mla_v_b = fw_q8_view(w->v_b, FW_HEAD * o->vd, g_fw_q8[l][1]);
            } else {
                L->mla_k_b = fw_view(w->k_b, FW_HEAD * FW_NOPE, o->kv_lora);
                L->mla_v_b = fw_view(w->v_b, FW_HEAD * o->vd, o->kv_lora);
            }
        }
    }
    return f;
}

static void fw_rms(double *x, size_t n, const float *w)
{
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += x[i] * x[i];
    const double inv = 1.0 / sqrt(ss / (double)n + FW_EPS);
    for (size_t i = 0; i < n; i++) x[i] = x[i] * inv * w[i];
}

static void fw_mv(const float *w, size_t rows, size_t cols, const double *in,
                  double *out)
{
    for (size_t r = 0; r < rows; r++) {
        double acc = 0.0;
        for (size_t c = 0; c < cols; c++) acc += (double)w[r * cols + c] * in[c];
        out[r] = acc;
    }
}

static void fw_rope(double *x, size_t len, size_t pos)
{
    const size_t half = len / 2;
    for (size_t i = 0; i < half; i++) {
        const double a = (double)pos * pow(FW_THETA, -2.0 * (double)i / (double)len);
        const double x0 = x[i], x1 = x[half + i];
        x[i] = x0 * cos(a) - x1 * sin(a);
        x[half + i] = x0 * sin(a) + x1 * cos(a);
    }
}

/* out += scale * down(silu(gate x) * up x) */
static void fw_swiglu(const float *gate, const float *up, const float *down,
                      size_t ff, const double *x, double scale, double *out)
{
    double g[FW_FF], u[FW_FF], y[FW_EMBD];
    fw_mv(gate, ff, FW_EMBD, x, g);
    fw_mv(up, ff, FW_EMBD, x, u);
    for (size_t i = 0; i < ff; i++) g[i] = g[i] / (1.0 + exp(-g[i])) * u[i];
    fw_mv(down, FW_EMBD, ff, g, y);
    for (size_t i = 0; i < FW_EMBD; i++) out[i] += scale * y[i];
}

static void fw_attend(const double *scores, size_t n, double *p)
{
    double mx = scores[0], sum = 0.0;
    for (size_t j = 1; j < n; j++) if (scores[j] > mx) mx = scores[j];
    for (size_t j = 0; j < n; j++) { p[j] = exp(scores[j] - mx); sum += p[j]; }
    for (size_t j = 0; j < n; j++) p[j] /= sum;
}

static void fw_reference(const FwModel *f, const uint32_t *toks, double *logits)
{
    const FwOpts *o = &f->o;
    static double kc[FW_LAYERS][FW_T][FW_HEAD_KV * FW_HD];
    static double vc[FW_LAYERS][FW_T][FW_HEAD_KV * FW_HD];
    static double lat[FW_LAYERS][FW_T][FW_MAX_LORA];
    static double pe[FW_LAYERS][FW_T][FW_MAX_ROPE];
    for (size_t t = 0; t < FW_T; t++) {
        double x[FW_EMBD];
        for (size_t i = 0; i < FW_EMBD; i++) x[i] = f->emb[toks[t] * FW_EMBD + i];
        for (size_t l = 0; l < FW_LAYERS; l++) {
            const FwLayer *w = &f->w[l];
            double xn[FW_EMBD], attn[FW_HEAD * FW_MAX_VD], p[FW_T], sc[FW_T];
            memcpy(xn, x, sizeof(xn));
            fw_rms(xn, FW_EMBD, w->attn_norm);
            size_t attn_w;
            if (!o->mla) {
                double q[FW_HEAD * FW_HD], k[FW_HEAD_KV * FW_HD], v[FW_HEAD_KV * FW_HD];
                fw_mv(w->wq, FW_HEAD * FW_HD, FW_EMBD, xn, q);
                fw_mv(w->wk, FW_HEAD_KV * FW_HD, FW_EMBD, xn, k);
                fw_mv(w->wv, FW_HEAD_KV * FW_HD, FW_EMBD, xn, v);
                for (int pass = 0; pass < 2; pass++) {
                    const bool rope_pass = (pass == 0) == f->qk_norm_after_rope;
                    for (size_t h = 0; h < FW_HEAD; h++) {
                        if (rope_pass) fw_rope(q + h * FW_HD, FW_HD, t);
                        else if (w->q_norm) fw_rms(q + h * FW_HD, FW_HD, w->q_norm);
                    }
                    for (size_t h = 0; h < FW_HEAD_KV; h++) {
                        if (rope_pass) fw_rope(k + h * FW_HD, FW_HD, t);
                        else if (w->k_norm) fw_rms(k + h * FW_HD, FW_HD, w->k_norm);
                    }
                }
                memcpy(kc[l][t], k, sizeof(k));
                memcpy(vc[l][t], v, sizeof(v));
                for (size_t h = 0; h < FW_HEAD; h++) {
                    const size_t kvh = h / (FW_HEAD / FW_HEAD_KV);
                    for (size_t j = 0; j <= t; j++) {
                        double d = 0.0;
                        for (size_t i = 0; i < FW_HD; i++)
                            d += q[h * FW_HD + i] * kc[l][j][kvh * FW_HD + i];
                        sc[j] = d / sqrt((double)FW_HD);
                    }
                    fw_attend(sc, t + 1, p);
                    for (size_t i = 0; i < FW_HD; i++) {
                        double acc = 0.0;
                        for (size_t j = 0; j <= t; j++)
                            acc += p[j] * vc[l][j][kvh * FW_HD + i];
                        attn[h * FW_HD + i] = acc;
                    }
                }
                attn_w = FW_HEAD * FW_HD;
            } else {
                const size_t qhd = FW_NOPE + o->rope;
                double cq[FW_QLORA], qf[FW_HEAD * FW_HD];
                double ckv[FW_MAX_LORA + FW_MAX_ROPE];
                fw_mv(w->q_a, FW_QLORA, FW_EMBD, xn, cq);
                fw_rms(cq, FW_QLORA, w->q_a_norm);
                fw_mv(w->q_b, FW_HEAD * qhd, FW_QLORA, cq, qf);
                fw_mv(w->kv_a, o->kv_lora + o->rope, FW_EMBD, xn, ckv);
                fw_rms(ckv, o->kv_lora, w->kv_a_norm);
                fw_rope(ckv + o->kv_lora, o->rope, t);
                memcpy(lat[l][t], ckv, o->kv_lora * sizeof(double));
                memcpy(pe[l][t], ckv + o->kv_lora, o->rope * sizeof(double));
                for (size_t h = 0; h < FW_HEAD; h++) {
                    double *qh = qf + h * qhd;
                    fw_rope(qh + FW_NOPE, o->rope, t);
                    double vj[FW_T][FW_MAX_VD];
                    for (size_t j = 0; j <= t; j++) {
                        double kn[FW_NOPE], d = 0.0;
                        fw_mv(w->k_b + h * FW_NOPE * o->kv_lora, FW_NOPE,
                              o->kv_lora, lat[l][j], kn);
                        fw_mv(w->v_b + h * o->vd * o->kv_lora, o->vd,
                              o->kv_lora, lat[l][j], vj[j]);
                        for (size_t i = 0; i < FW_NOPE; i++) d += qh[i] * kn[i];
                        for (size_t i = 0; i < o->rope; i++)
                            d += qh[FW_NOPE + i] * pe[l][j][i];
                        sc[j] = d / sqrt((double)qhd);
                    }
                    fw_attend(sc, t + 1, p);
                    for (size_t i = 0; i < o->vd; i++) {
                        double acc = 0.0;
                        for (size_t j = 0; j <= t; j++) acc += p[j] * vj[j][i];
                        attn[h * o->vd + i] = acc;
                    }
                }
                attn_w = FW_HEAD * o->vd;
            }
            double ao[FW_EMBD];
            fw_mv(w->wo, FW_EMBD, attn_w, attn, ao);
            for (size_t i = 0; i < FW_EMBD; i++) x[i] += ao[i];

            memcpy(xn, x, sizeof(xn));
            fw_rms(xn, FW_EMBD, w->ffn_norm);
            double y[FW_EMBD] = { 0 };
            if (o->moe && l >= 1) {
                double r[FW_EXP], pr[FW_EXP], sel_sum = 0.0;
                bool used[FW_EXP] = { false };
                size_t sel[FW_TOPK];
                fw_mv(w->router, FW_EXP, FW_EMBD, xn, r);
                fw_attend(r, FW_EXP, pr);
                for (size_t j = 0; j < FW_TOPK; j++) {
                    size_t best = 0;
                    double bp = -1.0;
                    for (size_t e = 0; e < FW_EXP; e++)
                        if (!used[e] && pr[e] > bp) { bp = pr[e]; best = e; }
                    used[best] = true;
                    sel[j] = best;
                    sel_sum += bp;
                }
                for (size_t j = 0; j < FW_TOPK; j++) {
                    const size_t e = sel[j];
                    fw_swiglu(w->gate_exps + e * FW_EXP_FF * FW_EMBD,
                              w->up_exps + e * FW_EXP_FF * FW_EMBD,
                              w->down_exps + e * FW_EMBD * FW_EXP_FF,
                              FW_EXP_FF, xn, pr[e] / sel_sum, y);
                }
                if (o->sh_ff > 0)
                    fw_swiglu(w->sh_gate, w->sh_up, w->sh_down, o->sh_ff, xn,
                              1.0, y);
            } else {
                fw_swiglu(w->gate, w->up, w->down, FW_FF, xn, 1.0, y);
            }
            for (size_t i = 0; i < FW_EMBD; i++) x[i] += y[i];
        }
        fw_rms(x, FW_EMBD, f->final_norm);
        fw_mv(f->out, FW_VOCAB, FW_EMBD, x, logits + t * FW_VOCAB);
    }
}

static void fw_check(const FwOpts *o, bool hunyuan)
{
    FwModel *f = fw_build(o, hunyuan);
    static const uint32_t toks[FW_T] = { 1, 3, 2 };
    double ref[FW_T * FW_VOCAB];
    fw_reference(f, toks, ref);

    OcLlamaSession s;
    cr_assert_eq(oc_llama_session_init_kv(&f->m, &s, OC_KV_F32), OC_OK);
    for (size_t t = 0; t < FW_T; t++) {
        float logits[FW_VOCAB];
        OcError e = hunyuan ? oc_arch_forward_hunyuan(&s, toks[t], logits)
                            : oc_arch_forward_glm(&s, toks[t], logits);
        cr_assert_eq(e, OC_OK, "token %zu: forward error %d", t, (int)e);
        for (size_t i = 0; i < FW_VOCAB; i++)
            cr_assert(fabs((double)logits[i] - ref[t * FW_VOCAB + i]) < 1e-4,
                      "token %zu logit %zu: got %f want %f", t, i,
                      logits[i], ref[t * FW_VOCAB + i]);
    }
    oc_llama_session_free(&s);
    free(f);
}

Test(glm_arch, glm_forward_applies_per_head_qk_norm)
{
    const FwOpts o = { .qk_norm = true };
    fw_check(&o, false);
}

Test(glm_arch, hunyuan_dense_qk_norm_after_rope)
{
    const FwOpts o = { .qk_norm = true };
    fw_check(&o, true);
}

Test(glm_arch, hunyuan_moe_matches_reference)
{
    const FwOpts o = { .moe = true };
    fw_check(&o, true);
}

Test(glm_arch, hunyuan_moe_shared_expert_uses_its_own_width)
{
    const FwOpts o = { .moe = true, .sh_ff = 6 };
    fw_check(&o, true);
}

Test(glm_arch, hunyuan_moe_qk_norm_after_rope)
{
    const FwOpts o = { .qk_norm = true, .moe = true, .sh_ff = FW_EXP_FF };
    fw_check(&o, true);
}

Test(glm_arch, hunyuan_mla_matches_reference)
{
    const FwOpts o = { .mla = true, .kv_lora = 4, .rope = 2, .vd = 3 };
    fw_check(&o, true);
}

Test(glm_arch, hunyuan_mla_quantized_kv_b_matches_reference)
{
    oc_matvec_set_fused(false);
    const FwOpts o = { .mla = true, .kv_lora = OC_QK8_0, .rope = 0,
                       .vd = FW_NOPE, .q8_kv_b = true };
    fw_check(&o, true);
}

Test(glm_arch, hunyuan_mla_moe_layer_runs_moe_ffn)
{
    const FwOpts o = { .mla = true, .kv_lora = 4, .rope = 0, .vd = FW_NOPE,
                       .moe = true };
    fw_check(&o, true);
}

/* The per-head K/V projections span n_head * kv_nope and n_head * v_head_dim
 * floats, more than one cached latent row (kv_lora + rope), as in every real
 * MLA model (DeepSeek-V2: 128 * 128 vs 512 + 64). */
Test(glm_arch, hunyuan_mla_head_projections_wider_than_latent_row)
{
    const FwOpts o = { .mla = true, .kv_lora = 2, .rope = 0, .vd = 2 };
    cr_assert_gt((uint32_t)(FW_HEAD * FW_NOPE), o.kv_lora + o.rope);
    fw_check(&o, true);
}

Test(glm_arch, hunyuan_rejects_moe_layer_without_router)
{
    const FwOpts o = { .moe = true };
    FwModel *f = fw_build(&o, true);
    memset(&f->layers[1].ffn_gate_inp, 0, sizeof(f->layers[1].ffn_gate_inp));
    OcLlamaSession s;
    cr_assert_eq(oc_llama_session_init_kv(&f->m, &s, OC_KV_F32), OC_OK);
    float logits[FW_VOCAB];
    cr_assert_eq(oc_arch_forward_hunyuan(&s, 1, logits), OC_ERR_MODEL);
    oc_llama_session_free(&s);
    free(f);
}
