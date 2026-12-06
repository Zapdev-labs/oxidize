/*
 * llama.h — Llama-family dense forward pass (CPU, scalar + SIMD dequant).
 *
 * Port of oxidize-core/src/model/inference.rs (the Llama/Mistral path of
 * `InferenceModel::forward_single`). Implements: token embedding lookup,
 * per-layer RMSNorm → GQA attention (RoPE, online softmax) → SwiGLU FFN,
 * final RMSNorm + lm_head. Weight matrices are read zero-copy from the
 * mmap'd GGUF; matvec dequantizes one row at a time via the SIMD-accelerated
 * `oc_quant_dequant_row`.
 *
 * Scope of the `cpu-llama-forward` feature: the standard Llama/Mistral
 * dense path. MoE (Qwen3-MoE), MLA (DeepSeek), Gemma sandwich-norm, and
 * YaRN scaling are added by later features. Tied embeddings (output.weight
 * absent) are supported.
 */
#ifndef OXIDIZE_LLAMA_H
#define OXIDIZE_LLAMA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "oxidize/error.h"
#include "oxidize/expert_stream.h"
#include "oxidize/gguf.h"
#include "oxidize/kv_compressed.h"
#include "oxidize/quant.h"
#include "oxidize/qwen35_delta.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OcPrerouter OcPrerouter;
typedef struct OcExl3Matrix OcExl3Matrix;
typedef struct OcExl3Overlay OcExl3Overlay;
typedef struct OcLoraModel OcLoraModel;

/* Attention-output gate function. SIGMOID is Muse Glimmer's
 * sigmoid(W_gate·x); SOFTPLUS_LN2 is K2-Horizon's softplus with beta = ln 2,
 * i.e. log2(1 + 2^g), which is exactly 1 at g = 0. */
typedef enum OcAttnGateKind {
    OC_ATTN_GATE_SIGMOID      = 0,
    OC_ATTN_GATE_SOFTPLUS_LN2 = 1,
} OcAttnGateKind;

/* qwen4exp PLE: llama.cpp's LLAMA_MAX_PLE_NGRAM is 8 and
 * LLAMA_MAX_PLE_HEADS is 32 (e.g. (3-1)*8 = 16 heads for an n-gram of 3). */
#define OC_Q4E_PLE_MAX_NGRAM 8
#define OC_Q4E_PLE_MAX_HEADS 32

/* ─── Config (port of InferenceConfig, Llama-relevant subset) ──────────── */
typedef struct OcLlamaConfig {
    uint32_t vocab_size;
    uint32_t n_embd;        /* hidden_size                          */
    uint32_t n_layer;      /* layer_count                          */
    uint32_t n_head;       /* num_attention_heads                  */
    uint32_t n_head_kv;    /* num_key_value_heads (GQA)            */
    uint32_t n_ff;         /* intermediate_size (dense FFN)        */
    uint32_t n_ctx;        /* context_size                         */
    uint32_t head_dim;     /* n_embd / n_head (or attention.key_length) */
    uint32_t kv_head_dim;  /* usually == head_dim                  */
    uint32_t rope_dim;     /* effective rope dims (0 → full kv_head_dim) */
    float    rope_theta;
    float    rms_norm_eps;
    bool     tied_embeddings;  /* output.weight absent → tok_embeddings */
    /* MoE (Qwen3-MoE / Mixtral). When num_experts > 0, the FFN branch uses
     * the MoE path (router + top-k experts + optional shared expert). */
    uint32_t num_experts;          /* 0 = dense FFN                       */
    uint32_t num_experts_per_tok;  /* top-k (0 → 1 when num_experts>0)    */
    uint32_t expert_intermediate_size;  /* 0 → falls back to n_ff          */
    uint32_t moe_layer_start;       /* first MoE layer (0 = all layers MoE) */
    bool     expert_gating_sigmoid;     /* false = softmax (Qwen3-MoE)     */
    float    expert_weights_scale;      /* 1.0 = no routed scaling          */
    bool     uses_geglu;                /* true = Gemma GeGLU FFN (vs SwiGLU) */
    float    norm_scale;               /* RMSNorm scale factor (Gemma: sqrt(n_embd)) */
    /* GPT-2/Falcon specific flags. */
    bool     uses_gpt2;                /* true = GPT-2 architecture            */
    bool     uses_par_attn;           /* true = parallel QKV (GPT-2/J/NeoX)   */
    /* Sliding window attention (Gemma2/Phi). Layers alternate between
     * global (full) and sliding-window attention. `sliding_window` is the
     * window size in tokens (0 = no sliding window). */
    uint32_t sliding_window;            /* 0 = disabled                         */
    uint32_t sliding_window_pattern;   /* 1 = all global, 2 = alternating     */
    /* ── Gemma 4 dual-geometry attention ──────────────────────────────────
     *
     * Gemma 4 does not merely alternate *window size* between layers the way
     * Gemma 2 does — sliding and global layers have genuinely different
     * attention shapes, so a single head_dim/n_head_kv cannot describe the
     * model. In gemma-4-31B-it, 50 sliding layers use head_dim 256 with 16 KV
     * heads and rope theta 1e4, while 10 global layers use head_dim 512 with
     * 4 KV heads and rope theta 1e6. The GGUF reflects this by storing
     * attention.head_count_kv as a 60-element ARRAY rather than a scalar.
     *
     * The non-suffixed fields above (head_dim, n_head_kv, rope_dim,
     * rope_theta) carry the GLOBAL-layer geometry; the _swa fields here carry
     * the sliding-layer geometry. `layer_is_swa` gives the per-layer pattern
     * directly from metadata rather than inferring it from a modulus, because
     * the pattern is data, not arithmetic.
     *
     * When uses_gemma4 is false every _swa field mirrors its base field, so
     * geometry lookups are uniform for all other architectures. */
    bool     uses_gemma4;
    uint32_t head_dim_swa;             /* sliding-layer head dim (256)         */
    uint32_t n_head_kv_swa;            /* sliding-layer KV heads (16)          */
    uint32_t rope_dim_swa;             /* sliding-layer rotary dims (256)      */
    float    rope_theta_swa;           /* sliding-layer rope base (1e4)        */
    /* Per-layer attention kind, n_layer entries: 1 = sliding, 0 = global.
     * Owned by the model (freed in oc_llama_free); NULL when uses_gemma4 is
     * false. */
    uint8_t *layer_is_swa;
    /* Softcap applied to the final logits: logits = tanh(l/c)*c. 0 = off.
     * Gemma 4 uses 30.0; skipping it measurably distorts the sampling
     * distribution, so it is correctness, not a tuning knob. */
    float    logit_softcap;
    /* Global layers ship no attn_v tensor at all — V is the same projection
     * as K (config.json `attention_k_eq_v`). The loader aliases attn_v onto
     * attn_k for those layers, and the KV cache stores one buffer instead of
     * two, halving global-layer cache footprint. */
    bool     k_eq_v;
    /* Pre-attention score scale. Gemma 4 sets this to 1.0 — it applies NO
     * 1/sqrt(head_dim) factor (llama.cpp: hparams.f_attention_scale = 1.0f,
     * "Gemma4 uses self.scaling = 1.0"). 0 means "use the usual
     * 1/sqrt(head_dim)", which is every other architecture. Getting this wrong
     * is not subtle: dividing scores by sqrt(512) flattens the softmax toward
     * uniform, so attention returns roughly the mean of V. */
    float    attn_scale;
    /* Gemma 4 RMS-normalizes V after projection with NO weight tensor —
     * a plain normalization, not a learned one. */
    bool     v_rms_norm;
    /* YaRN long-context RoPE scaling. */
    float    yarn_factor;               /* scaling factor (0 = no YaRN)            */
    uint32_t yarn_orig_ctx;             /* original context length (for YaRN)      */
    /* DeepSeek MLA (Multi-head Latent Attention). */
    bool     uses_mla;                  /* true = DeepSeek-V2/V3 MLA attention      */
    uint32_t mla_q_lora_dim;           /* q_a_proj output dim (latent dim)         */
    uint32_t mla_kv_lora_dim;          /* kv_a_proj latent dim (without kv_pe)     */
    uint32_t mla_q_rope_dim;           /* RoPE dim for q_pe                        */
    uint32_t mla_kv_nope_head_dim;     /* per-head nope dim (k_b output / n_heads) */
    uint32_t mla_v_head_dim;           /* per-head v dim (v_b output / n_heads)    */
    /* LongCat (ScMoE + MLA + n-gram over-embedding).
     *
     * LongCat packs TWO attention+FFN sub-blocks into each GGUF `blk.N`, so
     * `n_layer` is 2 * longcat.block_count and per-sub-block tensors carry a
     * `_0`/`_1` suffix. Router, expert pool and indexer appear once per
     * `blk.N` and attach to the even sub-layer 2N. */
    bool     is_longcat;
    uint32_t zero_expert_count;        /* identity experts appended after routed  */
    /* deepseek_yarn parameters. Absent from GGUF metadata — LongCat's
     * config.json sets both mscale terms to 1, which makes
     * the RoPE attn factor exactly 1.0 and folds a 1.4787^2 term into the
     * softmax scale instead. See oc_rope_deepseek_yarn_scales(). */
    float    yarn_mscale;
    float    yarn_mscale_all_dim;
    /* n-gram over-embedding: (neighbor_num - 1) * split_num tables. */
    uint32_t ngram_n_grams;
    uint32_t ngram_split_num;
    /* Qwen3.5 hybrid attention. block_count includes optional trailing MTP
     * blocks; n_layer is the executable transformer-layer count. */
    bool     is_qwen35;
    uint32_t nextn_predict_layers;
    uint32_t full_attention_interval;
    uint32_t n_full_attention_layers;
    uint32_t n_recurrent_layers;
    uint32_t ssm_conv_kernel;
    uint32_t ssm_state_size;
    uint32_t ssm_group_count;
    uint32_t ssm_value_heads;
    uint32_t ssm_inner_size;
    uint32_t shared_expert_intermediate_size;
    /* ── Muse Glimmer ─────────────────────────────────────────────────────
     *
     * Meta's Muse-Glimmer-30B (GGUF arch "muse-glimmer") is a dense
     * transformer that reuses pieces already present here — Gemma's sandwich
     * norms, Gemma 4's per-layer sliding-window pattern, Gemma's per-head
     * QK-norm, Gemma's final-logit softcap — plus four things nothing else
     * needed. They are expressed as behaviour flags rather than an
     * `is_muse` switch so each one reads as what it does. */
    /* The token embedding is RMS-normalized (no weight) before layer 0.
     * llama.cpp: build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1). */
    bool     embd_rms_norm;
    /* sigmoid(W_gate · attn_norm(x)) gates the attention output elementwise
     * before the output projection. The gate is n_head*head_dim wide and is
     * computed from the PRE-attention normed hidden state, not from the
     * attention output. */
    bool     attn_out_gate;
    /* RoPE runs only on sliding-window layers; global layers are NoPE.
     * Resolved per layer into OcLlamaLayer.use_rope. */
    bool     rope_swa_only;
    /* The sandwich (post-attention / post-FFN) norms use their own epsilon,
     * 1e-8, not attention.layer_norm_rms_epsilon. 0 → use rms_norm_eps,
     * which is what every other architecture wants. */
    float    post_norm_eps;
    /* Final logits are multiplied by this before the softcap. 0 = 1.0. */
    float    logit_scale;
    /* RoPE pairs dimensions (2i, 2i+1) instead of (i, i + rope_dim/2) —
     * llama.cpp's LLAMA_ROPE_TYPE_NORM. The two conventions assign different
     * frequencies to the same dimension, so this is correctness, not style:
     * with the wrong one the model stays locally fluent and drifts within a
     * couple of dozen tokens. */
    bool     rope_norm_pairs;
    /* Which function the attention-output gate applies (only consulted when
     * attn_out_gate is set). Zero is SIGMOID so hand-built configs and Muse
     * Glimmer keep their behaviour. */
    OcAttnGateKind attn_gate_kind;
    /* ── K2-Horizon (GGUF arch "k2-horizon") ─────────────────────────────
     *
     * Grouped RMSNorm at every norm site, MoVA routed values on the MoE
     * layers (V is a sigmoid-routed mixture of value experts instead of one
     * projection), a per-element softplus(beta=ln2) attention-output gate,
     * NEOX RoPE computed from a double-precision angle table, and a
     * DeepSeek-style sigmoid MoE FFN with a shared expert. See k2_arch.h. */
    bool     is_k2;
    /* RMSNorm groups (attention.group_norm_groups): the hidden vector is cut
     * into this many contiguous slices that are normalized independently.
     * 0 or 1 = ordinary RMSNorm. */
    uint32_t norm_groups;
    /* MoVA value experts (attention.value_expert_count / _used_count). 0 =
     * no routed values. */
    uint32_t value_expert_count;
    uint32_t value_expert_used;
    /* Normalize the selected expert weights to sum 1 before scaling. */
    bool     expert_weights_norm;
    /* First N blocks use a dense FFN + a plain attn_v projection. */
    uint32_t leading_dense_block_count;
    /* ── qwen4exp (GGUF arch "qwen4exp", e.g. Qwen3.8-Flash-Next) ─────────
     *
     * A qwen35-family hybrid — gated delta-net layers plus a full-attention
     * layer every full_attention_interval blocks — where the residual is
     * hc_mult streams wide (hyper-connections) instead of a single n_embd
     * vector, and the ordinary attn_norm/ffn_norm are replaced by per-stream
     * RMSNorms inside each hc_* block. The delta-net differs from Qwen3.5's
     * in one place only: the output gate is sigmoid, not SiLU.
     *
     * Full-attention layers additionally carry a DeepSeek-DSA-style sparse
     * indexer (QSA). One early layer (ple_layer) carries PLE n-gram hash
     * embeddings that add a token-context signal into the wide residual. */
    bool     is_qwen4exp;
    uint32_t expert_latent_dim;
    uint32_t expert_latent_group_count;
    uint32_t hc_mult;            /* hyper_connection.count (4)           */
    uint32_t hc_low_rank;        /* hyper_connection.low_rank            */
    /* attention.recurrent_layers — explicit per-layer kind map (n_layer
     * entries, owned by the model and freed in oc_llama_free). NULL means
     * "derive the kind from full_attention_interval". */
    uint8_t *recurrent_layers;
    /* rope.dimension_sections: interleaved MRoPE section boundaries.
     * For text-only inference all positions are equal, which degenerates
     * to plain interleaved RoPE over the first rope_dim dims. */
    uint32_t rope_sections[4];
    /* QSA sparse-indexer geometry (full-attention layers). The dense
     * attention path is bit-identical while pos < indexer_top_k. */
    uint32_t indexer_n_head;
    uint32_t indexer_head_size;
    uint32_t indexer_top_k;
    uint32_t indexer_kpool;
    /* PLE geometry. Hashes the current token with its predecessors into
     * n-gram table rows and injects a gated dilated conv into the wide
     * residual. Only one layer is supported. */
    bool     ple_enabled;
    uint32_t ple_layer;          /* the single PLE layer index            */
    uint32_t ple_ngram;          /* token window (3)                      */
    uint32_t ple_heads_per_ngram;
    uint32_t ple_conv_kernel;    /* dilated depthwise conv width (4)      */
    uint32_t ple_n_heads;        /* (ngram-1) * ple_heads_per_ngram       */
    uint32_t ple_embd_dim;       /* n-gram table width per head           */
    uint32_t ple_eos;            /* n-gram history is cut at this id      */
    uint32_t ple_img;            /* image placeholder token id            */
    uint64_t ple_mult[OC_Q4E_PLE_MAX_NGRAM];
    uint64_t ple_head_off[OC_Q4E_PLE_MAX_HEADS];
    uint64_t ple_head_vocab[OC_Q4E_PLE_MAX_HEADS];
} OcLlamaConfig;

/* Upper bound on LongCat n-gram tables. LongCat-2.0 has
 * (neighbor_num - 1) * split_num = (5-1)*4 = 16. */
#define OC_LONGCAT_MAX_NGRAM 32

/* Non-owning view over a mmap'd GGUF tensor. */
typedef struct OcWeightView {
    const uint8_t *data;
    OcGgufQuantizationType qtype;
    size_t rows;
    size_t cols;
    size_t row_bytes;       /* bytes per row (quantized or f32 stride) */
    const OcExl3Matrix *exl3;
} OcWeightView;

typedef enum OcLlamaLayerKind {
    OC_LLAMA_LAYER_FULL_ATTENTION = 0,
    OC_LLAMA_LAYER_QWEN35_RECURRENT = 1,
} OcLlamaLayerKind;

typedef struct OcLlamaLayer {
    OcLlamaLayerKind kind;
    uint32_t state_index;
    uint32_t kv_cache_index;
    OcWeightView attn_q, attn_k, attn_v, attn_output;
    OcWeightView attn_gate, attn_qkv;
    OcWeightView ssm_a, ssm_alpha, ssm_beta, ssm_conv1d;
    OcWeightView ssm_dt_bias, ssm_norm, ssm_out;
    OcWeightView ffn_gate, ffn_up, ffn_down;     /* dense FFN (when num_experts==0) */
    /* MoE (Qwen3-MoE / Mixtral). Stacked expert tensors: expert i occupies
     * bytes [i * per_expert_row_bytes, (i+1) * per_expert_row_bytes) per row.
     * `ffn_gate_exps.rows` = num_experts * expert_intermediate_size. */
    OcWeightView ffn_gate_inp;            /* router: [num_experts, n_embd]        */
    OcWeightView ffn_gate_exps;           /* [num_experts*exp_i_size, n_embd]    */
    OcWeightView ffn_up_exps;             /* [num_experts*exp_i_size, n_embd]    */
    OcWeightView ffn_down_exps;           /* [num_experts*n_embd, exp_i_size]    */
    OcWeightView ffn_latent_d;
    OcWeightView ffn_latent_u;
    OcWeightView ffn_latent_labels;
    uint32_t expert_latent_dim;
    bool latent_tensor_shape_invalid;
    /* Native per-expert EXL3 (qwen4exp SafeTensors): one trellis matrix per
     * expert projection instead of a stacked view. Arrays of num_experts
     * entries; the matrices' packed backing data is owned by the model's
     * EXL3 overlay while the struct arrays are layer-owned. Non-NULL
     * only when the layer is a routed-EXL3 MoE (the stacked views above are
     * then left empty). */
    OcExl3Matrix *exl3_gate, *exl3_up, *exl3_down;
    /* Shared expert (always active, added with weight 1.0). */
    OcWeightView ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    OcWeightView ffn_gate_inp_shexp;     /* optional sigmoid gate for shared    */
    /* DeepSeek MLA weights (used when cfg.uses_mla is true). */
    OcWeightView mla_q_a;               /* q_a_proj: [q_lora_dim, n_embd]        */
    OcWeightView mla_q_b;               /* q_b_proj: [n_heads*q_head_dim, q_lora_dim] */
    OcWeightView mla_kv_a_mqa;         /* kv_a_proj_with_mqa: [kv_lora+kv_pe, n_embd] */
    OcWeightView mla_k_b;               /* k_b_proj: [n_heads*k_nope_dim, kv_lora_dim] */
    OcWeightView mla_v_b;               /* v_b_proj: [n_heads*v_head_dim, kv_lora_dim] */
    float *mla_q_a_norm;                /* owned f32, length q_lora_dim */
    float *mla_kv_a_norm;               /* owned f32, length kv_lora_dim */
    /* LongCat router bias (`blk.N.exp_probs_b.bias`), owned f32 of length
     * num_experts + zero_expert_count. Added to the router logits for
     * SELECTION only — the gate weight applied to an expert's output is the
     * unbiased probability. NULL when absent. */
    float *exp_probs_b;
    float *attn_norm;       /* owned f32, length n_embd              */
    float *ffn_norm;       /* owned f32, length n_embd              */
    /* K2-Horizon MoVA (routed values). attn_v_exps is the stacked 3-D
     * [n_embd, kv_row, value_expert_count] tensor: `rows` is ONE expert's
     * row count (kv_row) and expert e starts at data + e*rows*row_bytes.
     * attn_v_gate is the [value_expert_count, n_embd] router (F32 in
     * practice); attn_v_gate_b is its selection-only bias (owned f32, length
     * value_expert_count). All empty on dense layers. */
    OcWeightView attn_v_exps;
    OcWeightView attn_v_gate;
    float *attn_v_gate_b;
    /* LayerNorm biases (beta) for GPT-2/NeoX/Falcon; NULL for RMSNorm
     * architectures (Llama-family has no norm bias). Owned f32, n_embd. */
    float *attn_norm_bias;
    float *ffn_norm_bias;
    /* Attention Q/K/V projection biases. Present in Qwen2-family models
     * (and any arch whose GGUF carries attn_{q,k,v}.bias); NULL otherwise.
     * Owned f32, lengths n_head*head_dim / n_head_kv*kv_head_dim. */
    float *attn_q_bias;
    float *attn_k_bias;
    float *attn_v_bias;
    /* ── Gemma-family extra norms (all owned f32, NULL when absent) ────────
     *
     * Gemma applies RMSNorm to Q and K per head *after* projection and before
     * RoPE (lengths are the layer's own head_dim — 256 on sliding layers, 512
     * on global ones, so these are not interchangeable between layers), and
     * wraps each residual branch in a second "sandwich" norm applied to the
     * branch output before it is added back. */
    float *attn_q_norm;         /* length = this layer's head_dim   */
    float *attn_k_norm;         /* length = this layer's head_dim   */
    float *post_attention_norm; /* length n_embd, applied to attn branch out */
    float *post_ffw_norm;       /* length n_embd, applied to FFN branch out  */
    /* Gemma 4 per-layer output scale (blk.N.layer_output_scale.weight, a
     * single f32). Multiplies the layer's contribution; 1.0 when absent. */
    float  layer_output_scale;
    /* Resolved geometry for this layer, filled by the loader so the forward
     * passes never re-derive it from the layer index. For non-Gemma-4 models
     * every layer gets the model-wide values. */
    uint32_t head_dim;      /* per-head query/key width               */
    uint32_t n_head_kv;     /* KV heads in this layer                 */
    uint32_t rope_dim;      /* rotary dims in this layer              */
    float    rope_theta;    /* rope base in this layer                */
    uint32_t sliding_window;/* 0 = global (full) attention            */
    /* Whether RoPE applies in this layer. False only on Muse Glimmer's
     * global (NoPE) layers; true everywhere else. */
    bool     use_rope;
    /* ── qwen4exp hyper-connections (all layers when cfg.is_qwen4exp) ──
     * hc_*_norm are owned f32 of length hc_mult*n_embd in stream-major
     * order: the gamma for stream c element e sits at [c*n_embd + e], and
     * the GGUF already carries the converter's pre-folded (1+w). The
     * down/up/inject views are [hc_low_rank, hc_dim], [hc_dim, hc_low_rank]
     * and [hc_mult, hc_dim]; inject may be absent. */
    float *hc_attn_norm;
    OcWeightView hc_attn_down, hc_attn_up, hc_attn_inject;
    float *hc_ffn_norm;
    OcWeightView hc_ffn_down, hc_ffn_up, hc_ffn_inject;
    /* QSA sparse indexer (full-attention layers; bound but unused while
     * the dense path runs). Norms are owned f32 of indexer_head_size. */
    OcWeightView indexer_q_proj, indexer_k_proj;
    float *indexer_q_norm, *indexer_k_norm;
    /* PLE (present on cfg.ple_layer only). ple_conv_w is the dilated
     * depthwise kernel dequantized to owned f32, [hc_dim][kernel]
     * row-major. ple_norm_* are owned f32 of hc_dim. */
    OcWeightView ple_key, ple_value, ple_conv1d;
    float *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv_w;
    /* Owned f32 copies for recurrent tensors the GGUF quantizes
     * (CYBER-FROST ships ssm_conv1d as F16): when non-NULL the
     * corresponding view's data pointer is redirected here and marked
     * OC_QUANT_F32, so the shared forward code sees plain floats. */
    float *ssm_conv_f32, *ssm_a_f32, *ssm_dt_f32, *ssm_norm_f32;
} OcLlamaLayer;

#define OC_MTP_DEFAULT_DRAFT 3u

typedef struct OcLlamaMtp {
    bool present;
    OcLlamaLayer layer;
    OcWeightView eh_proj;
    OcWeightView embed_tokens;
    OcWeightView shared_head_head;
    float *enorm;
    float *hnorm;               /* n_embd; hc_mult*n_embd on qwen4exp */
    float *shared_head_norm;
    /* qwen4exp: the head's logits come from a third hyper-connection mix
     * (hc_head_*) instead of shared_head_norm. hc_head_norm is owned f32
     * of length hc_mult*n_embd. */
    float *hc_head_norm;
    OcWeightView hc_head_down, hc_head_up;
} OcLlamaMtp;

typedef struct OcLlamaModel {
    OcLlamaConfig    cfg;
    OcGgufMmappedFile gguf;   /* owns the mmap + per-shard arenas    */
    OcWeightView     tok_embeddings;
    OcWeightView     output;        /* aliases tok_embeddings if tied */
    float           *final_norm;    /* owned f32, length n_embd       */
    float           *final_norm_bias; /* LayerNorm beta (GPT-2/NeoX/Falcon),
                                       * NULL for RMSNorm archs. Owned.  */
    OcLlamaLayer    *layers;        /* n_layer entries                */
    OcLlamaMtp       mtp;
    OcModelArchitecture arch;
    /* GPT-2 learned positional embeddings (wpe), resolved lazily on first
     * forward. Per-model (views into this model's mmap). */
    OcWeightView     gpt2_pos_embed;
    bool             gpt2_pos_resolved;
    /* LongCat n-gram over-embedding. `cfg.ngram_n_grams` tables (16 for
     * LongCat-2.0), each a hashed embedding of width mla_kv_lora_dim (512)
     * projected back up to n_embd. Row counts differ per table and are read
     * from each tensor's own shape, never recomputed. Unused views are
     * zeroed. */
    OcWeightView     ngram_embd[OC_LONGCAT_MAX_NGRAM];
    OcWeightView     ngram_proj[OC_LONGCAT_MAX_NGRAM];
    /* qwen4exp: the PLE n-gram table ([ple_embd_dim, rows], gathered by
     * row index — never dequantized whole) and the final hyper-connection
     * head that replaces output_norm. */
    OcWeightView     per_layer_tok_embd;
    float           *output_hc_norm;
    OcWeightView     output_hc_down, output_hc_up;
    unsigned         load_flags;
    OcExpertStreamPool *expert_stream; /* owned; SSD expert offload        */
    uint32_t         live_sessions;
    /* MTP sidecar (oc_llama_load_mtp_sidecar): a second mapping whose blk.N
     * tensors back m->mtp. Owned; unmapped by oc_llama_free. */
    OcGgufMmappedFile mtp_gguf;
    bool             mtp_gguf_open;
    OcExl3Overlay *exl3_overlay;
} OcLlamaModel;

/* KV cache element type.
 *
 * The cache is allocated for the full n_ctx up front, so on long-context
 * models it can dwarf the weights — a 128k-context model can want tens of GB
 * of f32 KV. Q8 stores one int8 per element plus one f32 scale per
 * (layer, position, kv head), cutting that ~4x for a quantization error far
 * below the model's own weight quantization.
 *
 * F32 is the default so existing behaviour is bit-for-bit unchanged; select
 * Q8 explicitly with oc_llama_session_init_kv(), or set OX_KV_TYPE=q8. */
typedef enum {
    OC_KV_F32 = 0,
    OC_KV_Q8  = 1,
    /* RotorQuant: rotated Lloyd-Max codes, separate K/V bit widths, lazily
     * committed per-layer mmap regions (see kv_rq.h). kv_k/kv_v/kv_k_q/...
     * are all NULL; the cache lives in `kv_rq`. */
    OC_KV_RQ  = 2,
} OcKvCacheType;

/* Full KV cache selection. Zero-initialised fields take the defaults:
 * rq_k_bits/rq_v_bits 3/3 (or OC_KV_RQ_BITS env "K,V"), rq_sinks 4,
 * rq_window 1024, Hadamard rotation (OC_KV_RQ_ROT=iso for the 4-D rotor). Use
 * rq_window = -1 / rq_sinks = -1 to disable the exact window / sinks. */
typedef struct OcKvOptions {
    OcKvCacheType type;
    unsigned rq_k_bits, rq_v_bits;
    int      rq_sinks;
    int      rq_window;
    int      rq_rot;        /* 0 Hadamard, 1 iso */
} OcKvOptions;

struct OcKvRqCache;

/* Per-sequence KV cache + scratch workspace. One session = one sequence. */
typedef struct OcLlamaSession {
    OcLlamaModel *model;
    /* KV cache: [n_layer][n_ctx][n_head_kv * kv_head_dim].
     * kv_type == OC_KV_F32: kv_k/kv_v hold f32 values; the quantized code
     *   and scale pointers are NULL.
     * kv_type == OC_KV_Q8:  kv_k_q/kv_v_q hold int8 codes with the same
     *   indexing, kv_k_scale/kv_v_scale hold one f32 per
     *   (layer, pos, kv_head), and kv_k/kv_v are NULL. */
    float *kv_k;
    float *kv_v;
    OcKvCacheType kv_type;
    int8_t *kv_k_q;
    int8_t *kv_v_q;
    float  *kv_k_scale;      /* [n_layer][n_ctx][n_head_kv]         */
    float  *kv_v_scale;
    size_t kv_group;         /* elements per scale (kv_head_dim)    */
    size_t kv_row_floats;     /* n_head_kv * kv_head_dim             */
    int64_t pos;              /* next position to fill               */
    /* Scratch workspace (sized to the model, owned). */
    float *x;                /* n_embd                              */
    float *normed;           /* n_embd                              */
    float *q;                /* n_head * head_dim                   */
    float *k;                /* n_head_kv * kv_head_dim              */
    float *v;                /* n_head_kv * kv_head_dim             */
    float *attn_out;         /* n_head * head_dim                   */
    float *ffn_gate;         /* n_ff (dense) or exp_i_size (MoE per-expert) */
    float *ffn_up;           /* n_ff or exp_i_size                          */
    float *dequant_temp;     /* max(n_embd, n_ff, exp_i_size)               */
    float *logits;           /* vocab_size                          */
    /* MoE temporaries. */
    float *router_logits;    /* num_experts                         */
    float *expert_gate;      /* expert_intermediate_size            */
    float *expert_up;        /* expert_intermediate_size            */
    float *expert_out;       /* n_embd                              */
    float *expert_gate_all;
    float *expert_up_all;
    float *expert_down_all;
    float *expert_latent_input;
    float *expert_latent_sum;
    float *expert_latent_output;
    uint32_t *selected_experts;
    float *shexp_gate;       /* expert_intermediate_size (shared)   */
    float *shexp_up;         /* expert_intermediate_size (shared)   */
    float *shexp_out;        /* n_embd                             */
    /* MLA temporaries. */
    float *mla_c_q;          /* q_lora_dim                          */
    float *mla_c_kv;         /* kv_lora_dim                          */
    float *mla_q_full;       /* n_heads * q_head_dim                */
    float *mla_kv_compressed; /* kv_lora + kv_pe                     */
    /* Per-head, held concurrently so the cache can be swept once for all
     * heads rather than once per head. n_head * kv_lora_dim each. */
    float *mla_q_absorbed;   /* k_b[h]^T @ q_nope, per head          */
    float *mla_ctx_latent;   /* attention-weighted c_kv, per head    */
    float *mla_run_max;      /* n_head online-softmax running max    */
    float *mla_run_sum;      /* n_head online-softmax running sum    */
    /* Qwen3.5 persistent state. Entries correspond to model layers; only
     * recurrent entries are bound to the contiguous backing stores. */
    OcQwen35DeltaState *qwen35_delta;
    float *qwen35_conv_state;
    float *qwen35_recurrent_state;
    float *qwen35_qkv;
    float *qwen35_gate;
    float *qwen35_beta;
    float *qwen35_alpha;
    float *qwen35_conv_output;
    float *qwen35_delta_output;
    /* qwen4exp persistent state and scratch (NULL for other archs).
     * hc_resid is the real model residual — hc_mult streams of n_embd;
     * s->x stays n_embd-wide so the shared logits path is untouched.
     * hc_block is the zeroed accumulator the reused qwen35 sublayer
     * functions write their output into (they do x += out, so s->x is
     * swapped for it while they run). */
    float *hc_resid;             /* hc_mult * n_embd                      */
    float *hc_xn;                /* hc_mult * n_embd: normed streams      */
    float *hc_gate;              /* hc_mult * n_embd                      */
    float *hc_lo;                /* hc_low_rank                           */
    float *hc_inject;            /* hc_mult                               */
    float *hc_block;             /* n_embd                                */
    /* PLE scratch + the dilated conv ring: ple_conv_state holds
     * (ple_conv_kernel-1)*ngram positions of hc_dim, oldest first.
     * ple_hist holds the last ple_ngram-1 input token ids (plus pad),
     * newest first, for the n-gram hash. */
    float *ple_emb;              /* ple_n_heads * ple_embd_dim            */
    float *ple_key_buf;          /* hc_mult * n_embd                      */
    float *ple_val_buf;          /* n_embd                                */
    float *ple_gated;            /* hc_mult * n_embd                      */
    float *ple_conv_state;       /* hist * hc_dim                         */
    float *ple_conv_out;         /* hc_mult * n_embd                      */
    uint32_t ple_hist[OC_Q4E_PLE_MAX_NGRAM];
    uint32_t ple_cur;            /* current token id, for the hash        */
    /* Muse Glimmer attention-output gate, n_head * head_dim. Allocated only
     * when cfg.attn_out_gate is set. */
    float *muse_gate;
    float *last_hidden;
    float *mtp_hidden;
    float *mtp_concat;
    uint32_t last_token;
    uint32_t mtp_pos;
    /* Optional compressed KV (RotorQuant / Helix). NULL keeps the f32/q8
     * path. When set, dense decode stores pre-RoPE K/V and attends through
     * the facade. */
    OcCompressedKvCache *kv_compress;
    /* OC_KV_RQ cache (owned), NULL otherwise. */
    struct OcKvRqCache *kv_rq;
    /* Flash-decoding partials: [n_kv][n_chunks][group] of (m, l, acc[hd]). */
    float  *flash_part;
    size_t  flash_part_cap;   /* floats */
    OcExpertStreamPool *expert_stream; /* borrowed from model              */
    OcPrerouter        *prerouter;     /* owned                            */
    OcLoraModel        *lora;          /* owned                            */
    /* K2-Horizon scratch (NULL for every other architecture). */
    float    *mova_probs;    /* value_expert_count router probabilities   */
    uint32_t *mova_sel;      /* value_expert_count selection scratch      */
    float    *mova_w;        /* value_expert_used applied weights         */
    float    *mova_out_all;  /* value_expert_used * kv_row expert outputs */
    float    *rope_cos;      /* rope_dim/2, current position (K2)          */
    float    *rope_sin;
    /* K2 MTP speculative state (oc_llama_mtp_enable). NULL when off. While
     * on, mtp_hidden holds h_{pos-1} after output_norm. For qwen4exp it
     * holds the hc_mult-wide residual (the pre-output-mix streams) and is
     * allocated at hc_mult*n_embd. */
    struct OcK2Mtp *k2mtp;
    /* qwen4exp MTP speculative state, NULL when off. */
    struct OcQ4eMtp *q4emtp;
    /* Non-NULL only inside a qwen4exp MTP verify pass: hooks the batched
     * layer functions into per-row recurrent/PLE state snapshots so the
     * rejected-suffix rollback is exact. */
    struct OcQ4eSnap *q4e_snap;
    /* Per-position RoPE cos/sin caches for the non-K2 rope paths, keyed by
     * (rope_dim, theta). Lazily grown to the highest position seen; each
     * entry pays the trig once per position instead of once per head per
     * layer per token. Opaque to callers; owned by the session. */
    struct OcRopeTable *rope_tabs;
    int                 rope_tabs_n;
    int                 rope_tabs_cap;
} OcLlamaSession;

/* ─── Batched decode ─────────────────────────────────────────────────────
 *
 * Processes multiple sequences in a single forward pass. Each sequence has
 * its own KV cache view and position, but they share the weight matrices
 * (better cache locality than sequential processing).
 */

#define OC_MAX_BATCH_SEQ 16

typedef struct OcBatchSeq {
    uint32_t token;       /* input token for this step             */
    int64_t  pos;        /* current position in sequence          */
    float   *logits;     /* output logits (vocab_size per seq)    */
    bool     active;     /* true if this sequence needs forward   */
} OcBatchSeq;

typedef struct OcBatchSession {
    OcLlamaModel *model;
    /* KV cache: [n_layer][n_ctx][n_head_kv * kv_head_dim * OC_MAX_BATCH_SEQ]. */
    float *kv_k;
    float *kv_v;
    size_t kv_row_floats;
    size_t max_seqs;
    /* Per-sequence positions. */
    int64_t pos[OC_MAX_BATCH_SEQ];
    bool active[OC_MAX_BATCH_SEQ];
    /* Shared workspace (reused across sequences in the batch). */
    float *x;
    float *normed;
    float *q;
    float *k;
    float *v;
    float *attn_out;
    float *ffn_gate;
    float *ffn_up;
    float *dequant_temp;
    /* MoE temporaries (shared). */
    float *router_logits;
    float *expert_gate;
    float *expert_up;
    float *expert_out;
    float *shexp_gate;
    float *shexp_up;
    float *shexp_out;
    /* MLA temporaries (shared; NULL unless model->cfg.uses_mla). */
    float *mla_c_q;
    float *mla_c_kv;
    float *mla_q_full;
    float *mla_kv_compressed;
    float *mla_q_absorbed;
    float *mla_ctx_latent;
    float *mla_run_max;
    float *mla_run_sum;
} OcBatchSession;

OcError oc_batch_session_init(OcLlamaModel *model, size_t max_seqs,
                               OcBatchSession *out);

/* Run one forward step for each active sequence in the batch.
 * `seqs` is an array of `max_seqs` entries. Only sequences with
 * `active=true` are processed; their `logits` will be filled. */
OcError oc_batch_forward(OcBatchSession *bs, OcBatchSeq *seqs);

void oc_batch_session_free(OcBatchSession *bs);

/* Load a Llama-family GGUF (mmap, zero-copy weights). Returns OC_OK,
 * OC_ERR_IO, OC_ERR_FORMAT, OC_ERR_MODEL (unsupported arch / missing
 * tensors), or OC_ERR_OOM. */
OcError oc_llama_load(const char *path, OcLlamaModel *out);

/* Attach native EXL3 shards before creating sessions; base GGUF supplies
 * configuration, tokenizer and tensors not present in the overlay. */
OcError oc_llama_load_exl3(OcLlamaModel *model, const char *path);

/* Skip kernel readahead of the whole GGUF so routed experts can stream
 * from SSD (Edge0-style). Combine with oc_llama_enable_expert_stream(). */
#define OC_LLAMA_LOAD_STREAM 1u
/* Map the GGUF with the kernel's default (MADV_NORMAL) advice instead of
 * the loader default MADV_WILLNEED. WILLNEED faults the whole file in;
 * MADV_NORMAL keeps demand paging so hot routed experts can stay resident
 * on a large MoE that does not comfortably fit in RAM. Applied automatically
 * to K2-Horizon files unless OC_LLAMA_LOAD_STREAM is set (streaming maps
 * with NO_READAHEAD instead). */
#define OC_LLAMA_LOAD_NORMAL_ADVICE 2u

OcError oc_llama_load_flags(const char *path, unsigned flags, OcLlamaModel *out);

/* Whether a GGUF of this `general.architecture` rotates adjacent RoPE pairs
 * (llama.cpp LLAMA_ROPE_TYPE_NORM) rather than NeoX halves. Arch-specific
 * config may still override it (Muse Glimmer). */
bool oc_llama_arch_rope_norm_pairs(const char *arch);

OcError oc_llama_enable_expert_stream(OcLlamaModel *model,
                                      const OcExpertStreamConfig *cfg);

OcError oc_llama_session_load_prerouter(OcLlamaSession *sess, const char *path,
                                        bool replace_routing);

OcError oc_llama_session_load_lora(OcLlamaSession *sess, const char *path);

/* Initialize a session with a fresh KV cache for `model`. */
/* Initialize a session with an f32 KV cache, unless OX_KV_TYPE=q8 is set in
 * the environment. Equivalent to oc_llama_session_init_kv() with the
 * environment-derived default. */
OcError oc_llama_session_init(OcLlamaModel *model, OcLlamaSession *out);

/* Initialize a session with an explicit KV cache type. Q8 is refused (falls
 * back to f32) when head_dim != kv_head_dim, since the quantization group and
 * the attention read stride must agree. */
OcError oc_llama_session_init_kv(OcLlamaModel *model, OcLlamaSession *out,
                                 OcKvCacheType kv_type);

/* Initialize a session from full KV options (the only way to get OC_KV_RQ
 * with explicit bit widths). */
OcError oc_llama_session_init_kv_opts(OcLlamaModel *model, OcLlamaSession *out,
                                      const OcKvOptions *opts);

/* Parse "f32" | "q8" | "rq" | "rq:K,V" into opts->type (+ bits). Returns
 * false on an unknown name. */
bool oc_llama_parse_kv_type(const char *name, OcKvOptions *opts);

/* Bytes of KV one cached token costs for the session's cache type. */
size_t oc_llama_kv_bytes_per_token(const OcLlamaSession *sess);

/* Pretend the first `depth` positions are filled by tiling the KV entries
 * of positions [0, sess->pos) (at least 1) over [sess->pos, depth), then set
 * pos = depth. For decode-speed measurements at a given depth without paying
 * for a real prefill: attention cost does not depend on the cache contents.
 * Touches (commits) the memory like a real fill would. */
OcError oc_llama_session_fake_fill(OcLlamaSession *sess, int64_t depth);

/* Prefill that also returns logits for every token j >= first_logit (in
 * this call's numbering): cb(ud, j, logits) is called in order of j with a
 * vocab_size buffer valid only during the call. Used for perplexity. */
typedef void (*OcLogitsFn)(void *ud, size_t j, const float *logits);
OcError oc_llama_prefill_all_logits(OcLlamaSession *sess,
                                    const uint32_t *tokens, size_t n_tokens,
                                    size_t first_logit, OcLogitsFn cb,
                                    void *ud);

/* Attach a compressed KV cache. Decode stays on the f32/q8 path until this
 * is called. `name` is "none" | "rotor" | "helix". Refused while
 * `sess->pos > 0` (call oc_llama_session_reset first); there is no migrate
 * path. Also refused for GPT-2 / GPT-J / GPT-NeoX / Falcon, MLA, Qwen3.5,
 * and Gemma 4. */
OcError oc_llama_session_enable_kv_compress(OcLlamaSession *sess,
                                            OcKvScheme scheme);
OcError oc_llama_session_enable_kv_compress_name(OcLlamaSession *sess,
                                                 const char *name);

/* Session init that attaches compressed KV without first allocating the
 * context-sized f32/q8 cache when every layer can use the facade. */
OcError oc_llama_session_init_compressed(OcLlamaModel *model,
                                         OcLlamaSession *out,
                                         OcKvScheme scheme);

/* `name` is NULL/"none" (dense `kv_type`) or "rotor"/"helix" (skips the
 * context-sized cache when every layer can use the facade). */
OcError oc_llama_session_init_with_compress(OcLlamaModel *model,
                                            OcLlamaSession *out,
                                            OcKvCacheType kv_type,
                                            const char *name);

/* Resolve KV type from `--kv` / OX_KV_TYPE / context length.
 * explicit: "q8", "f32" ("f16" is an alias), "rq", "rq:K,V", or NULL.
 * Contexts >= 8192 default to Q8, >= 131072 to RQ. An "rq:K,V" explicit
 * value also sets the process-wide RQ bit-width defaults (same effect as
 * oc_llama_set_rq_defaults) for later sessions that do not pass bits. */
OcKvCacheType oc_llama_select_kv_type(uint32_t n_ctx,
                                      const char *explicit_value);

/* Bytes the KV cache occupies for `model` under `kv_type`. Useful for
 * reporting and for deciding whether a context length is affordable.
 * OC_KV_RQ is the reserved code map plus the exact-slot ring and page-mean
 * tables at the current RQ defaults, not the f32 estimate. */
size_t oc_llama_kv_cache_bytes(const OcLlamaModel *model, OcKvCacheType kv_type);

/* Process-wide RQ defaults from the CLI (--kv-k-bits/--kv-v-bits/--kv-sinks/
 * --kv-window). 0 keeps the current value; -1 disables sinks / window. */
void oc_llama_set_rq_defaults(int k_bits, int v_bits, int sinks, int window);

/* Run one forward step: embed `token`, advance position, write logits_out
 * (length model->cfg.vocab_size). Returns OC_OK or OC_ERR_INVALID_ARG.
 * `logits_out` may be NULL to skip the lm_head projection (useful for
 * prompt prefill where only the KV cache matters). */
OcError oc_llama_forward(OcLlamaSession *sess, uint32_t token, float *logits_out);

bool oc_llama_mtp_present(const OcLlamaModel *model);

/* Overlay a K2-Horizon MTP sidecar (`mtp-*.gguf`: block_count = base + 1,
 * nextn_predict_layers = 1, only blk.{base}.* tensors) onto a loaded base
 * model. Must be called before any session is created. Refused when the
 * model already has an MTP head, when the architecture or base block count
 * differ, or when the head's tensors are missing or mis-shaped. */
OcError oc_llama_load_mtp_sidecar(OcLlamaModel *model, const char *path);

/* ─── K2-Horizon MTP speculative decoding (greedy) ───────────────────────
 *
 * DeepSeek-style nextn pairing (SPEC.md): the MTP entry at position p is
 * built from (emb(t_p), h_{p-1}), with h the post-output_norm hidden state,
 * and predicts t_{p+1}. The head has its own KV layer (index n_layer).
 *
 * Usage: oc_llama_mtp_enable(sess, true) before the prompt, then
 * oc_llama_prefill() (which also fills the MTP KV), then repeated
 * oc_llama_mtp_step(). Each step emits the greedy token of `logits` plus
 * every accepted draft, verifying [t, d_1..d_k] in one batched forward and
 * rolling rejected rows back. `logits` is updated to the distribution after
 * the last emitted token, exactly as a plain greedy loop would leave it. */
typedef struct OcMtpStats {
    uint64_t steps;          /* oc_llama_mtp_step calls                   */
    uint64_t drafted;        /* draft tokens proposed                     */
    uint64_t accepted;       /* draft tokens accepted                     */
    uint64_t emitted;        /* tokens returned                           */
    uint64_t accept_hist[9]; /* steps that accepted exactly i drafts      */
    uint64_t draft_at[8];    /* drafts proposed at depth i                */
    uint64_t accept_at[8];   /* drafts accepted at depth i                */
    double   t_draft;        /* seconds in MTP drafting (chain steps)     */
    double   t_verify;       /* seconds in the batched main forward       */
    double   t_mtp;          /* seconds in MTP catch-up + first draft     */
} OcMtpStats;

OcError oc_llama_mtp_enable(OcLlamaSession *sess, bool on);

/* Drafts per step are capped here. A larger `k` is clamped, so n_out and
 * stats reflect at most this many drafts. */
#define OC_K2_MTP_MAX_K 4u

/* `k` above OC_K2_MTP_MAX_K is silently clamped. */
OcError oc_llama_mtp_step(OcLlamaSession *sess, uint32_t k, float *logits,
                          uint32_t *out_tokens, size_t max_out, size_t *n_out,
                          OcMtpStats *stats);

/* Greedy acceptance: the number of leading drafts that equal the target's
 * argmax at the same row (draft[i] is checked against target[i]). */
uint32_t oc_mtp_accept_prefix(const uint32_t *draft, const uint32_t *target,
                              uint32_t k);

/* Test/parity hook: run the K2 MTP head over `n` rows at MTP positions
 * pos0 .. pos0+n-1 (pos0 >= 1) with explicit tokens and hidden states
 * (n x n_embd, post-output_norm), writing each row's shared_head_norm
 * output to s_out (n x n_embd) and filling the MTP KV. Requires
 * oc_llama_mtp_enable(). */
OcError oc_llama_mtp_forward_rows(OcLlamaSession *sess, const uint32_t *tokens,
                                  const float *hidden, size_t n, int64_t pos0,
                                  float *s_out);

#ifdef OC_TESTING
OcError oc_llama_test_latent_moe_decode(const OcLlamaConfig *cfg,
                                        const OcLlamaLayer *layer,
                                        const float *input,
                                        const uint32_t *selected,
                                        const float *weights, uint32_t k,
                                        float *output);
OcError oc_llama_test_latent_moe_prefill(const OcLlamaConfig *cfg,
                                         const OcLlamaLayer *layer,
                                         const float *inputs, size_t n,
                                         const uint32_t *selected,
                                         const float *weights, uint32_t k,
                                         float *outputs);
/* Test-only: replace each draft before verification. Called with the
 * position the draft would occupy and the head's proposal. */
typedef uint32_t (*OcMtpDraftHook)(void *ud, int64_t pos, uint32_t proposed);
void oc_llama_mtp_test_set_draft_hook(OcLlamaSession *sess, OcMtpDraftHook fn,
                                      void *ud);
#endif

/* Read one MTP KV row (after RoPE) at position pos into k/v (n_head_kv *
 * head_dim floats each). F32 KV only. */
OcError oc_llama_mtp_kv_row(const OcLlamaSession *sess, int64_t pos,
                            float *k, float *v);

/* Greedy MTP: emit 1 + accepted drafts. Updates session and logits. */
OcError oc_llama_mtp_greedy_advance(OcLlamaSession *sess, float *logits,
                                    uint32_t *out_tokens, size_t max_out,
                                    size_t *n_out);

/* Draft up to `k` MTP tokens from last_token/last_hidden. Does not touch the
 * backbone KV. Writes pairwise confidence per draft into out_conf (nullable). */
OcError oc_llama_mtp_draft_tokens(OcLlamaSession *sess, uint32_t k,
                                  uint32_t *out_tokens, float *out_conf,
                                  uint32_t *n_out);

/* Prefill a whole prompt, processing `chunk` tokens per pass so they share
 * one sweep over the weights instead of one sweep each.
 *
 * Equivalent to calling oc_llama_forward() for tokens[0..n_tokens), with
 * `logits_out` receiving the LAST token's logits (NULL to skip the lm_head).
 * KV cache entries are written for positions sess->pos .. sess->pos+n-1 and
 * the position advances by n_tokens.
 *
 * `chunk` of 0 selects the default. Models the batched path does not cover
 * (MLA, LongCat, Gemma 4, and the LayerNorm architectures with their own
 * forward passes) fall back to the per-token loop transparently, as does a
 * scratch allocation failure — the result is the same either way.
 *
 * Numerics: every matmul quantizes each activation exactly as the
 * single-vector path does (tiling changes only how many are in flight), so
 * dense models come out bit-identical. MoE models differ at float-rounding
 * level and only there: grouping tokens by expert means a token's expert
 * contributions are summed in expert-index order rather than in descending
 * gate order, and float addition is not associative. */
OcError oc_llama_prefill(OcLlamaSession *sess, const uint32_t *tokens,
                         size_t n_tokens, size_t chunk, float *logits_out);

/* Copy the already-prefilled prefix state from `src` into `dst`. Both
 * sessions must belong to the same model and use the same KV type.
 * Compressed KV sessions are not supported. */
OcError oc_llama_session_copy_prefix(OcLlamaSession *dst,
                                     const OcLlamaSession *src);

/* Reset position to 0 (start a new sequence; KV cache is overwritten on
 * subsequent forwards). Does NOT zero the cache. */
void oc_llama_session_reset(OcLlamaSession *sess);

/* Rewind position to `pos` (for speculative decoding cache rollback).
 * KV cache entries at positions >= pos will be overwritten on subsequent
 * forwards. Does NOT zero the cache.
 *
 * Only the KV position is restored. Recurrent state (Qwen3.5 DeltaNet conv
 * and recurrent matrices) has already absorbed every token stepped through,
 * and no snapshot of it is kept, so a rewind cannot undo it. That is why
 * oc_speculative_generate() refuses is_qwen35 models outright.
 * Prerouter predictions are reset so rejected draft tokens cannot leak. */
void oc_llama_session_rewind(OcLlamaSession *sess, uint32_t pos);

void oc_llama_session_free(OcLlamaSession *sess);
/* Load a full native (SafeTensors directory) checkpoint — e.g. a qwen4exp
 * EXL3 tree with config.json, tokenizer and one or more .safetensors
 * shards — into `out`. Unlike oc_llama_load_exl3(), which attaches an EXL3
 * overlay directory onto an already-loaded GGUF model, this reads the
 * complete model: embeddings, heads, MoE experts, hyper-connections and
 * the optional MTP draft head all come from the SafeTensors files. */
OcError oc_llama_load_exl3_native(const char *directory, OcLlamaModel *out);

void oc_llama_free(OcLlamaModel *model);

#ifdef __cplusplus
}
#endif

#endif /* OXIDIZE_LLAMA_H */
