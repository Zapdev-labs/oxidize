/*
 * ergo.h — Amazon Ergo (ErgoForCausalLM) from native EXL3 checkpoints.
 *
 * Ergo is a sparse MoE transformer: num_dense_blocks dense ReLU^2 layers,
 * then MoE layers with a sigmoid top-k router, per-expert output norms and
 * one shared expert. Every global_attention_every_n_layers-th layer attends
 * over the whole context with no positional encoding; the others use RoPE
 * inside a local_attention_window sliding window. Branches join the
 * residual stream through a norm and a learned blend:
 *
 *   res  = sigmoid(s) * rms_norm(branch) + sqrt(1 - sigmoid(s)^2) * res
 *
 * Checkpoints (ergoq-1 `layer-NNN.safetensors` + `top.safetensors`, or the
 * Hugging Face `model-NNNNN-of-MMMMM.safetensors` shards) are read in
 * place. Attention, shared-expert and head matrices stay mapped; routed
 * experts go through the tiered cache in expert_tier.h, so a model far
 * larger than memory streams the experts each token routes to.
 *
 * The session keeps hybrid KV: full-context rows for global layers and a
 * window-sized ring for local ones, which is what makes long contexts
 * cheap on this architecture (three layers in four are local).
 *
 * CPU only. Tokenization is not included: Ergo ships a SentencePiece
 * model, callers pass token ids.
 */
#ifndef OXIDIZE_ERGO_H
#define OXIDIZE_ERGO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "oxidize/error.h"
#include "oxidize/expert_tier.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OC_ERGO_MAX_BATCH 64u   /* tokens per forward call */
#define OC_ERGO_MAX_TAPS  8u
#define OC_ERGO_MAX_EOS   4u

/* ─── config ────────────────────────────────────────────────────────────── */

typedef struct OcErgoConfig {
    uint32_t vocab_size, hidden_size, n_layers, n_heads, n_kv_heads, head_dim;
    uint32_t max_positions;
    uint32_t global_every;       /* layer l is global when (l + 1) % global_every == 0 */
    uint32_t local_window;       /* tokens a local layer sees, itself included */
    uint32_t intermediate_size;  /* gated dense FFN (models without experts)   */
    uint32_t n_experts, top_k, n_dense_blocks;
    uint32_t first_dense_intermediate, moe_intermediate, shared_intermediate;
    float    rope_theta, rms_eps;
    float    global_scale;       /* extra attention scale on global layers, 1 if unset */
    float    routed_scale;       /* 1 if unset */
    unsigned codebook;           /* EXL3 codebook when a tensor carries no marker */
    uint32_t eos[OC_ERGO_MAX_EOS], n_eos;
} OcErgoConfig;

OcError oc_ergo_config_parse(const char *json, size_t len, OcErgoConfig *out);
bool    oc_ergo_layer_is_local(const OcErgoConfig *c, uint32_t layer);

/* ─── KV sizing ─────────────────────────────────────────────────────────── */

/* Share of full-context KV slots a serving pool should give local layers:
 * 0.8 below 8192 tokens of context, otherwise enough for ~4096 window
 * tokens, at least 0.03. */
float oc_ergo_swa_ratio(uint32_t context_length);

typedef struct OcErgoKvPlan {
    uint32_t n_global, n_local;
    uint64_t row_bytes;        /* K + V of one layer for one token              */
    uint64_t global_tokens;    /* context_length * n_seqs                       */
    uint64_t local_tokens;     /* min(context_length, window + 2 batches) * n_seqs    */
    uint64_t global_bytes, local_bytes, total_bytes;
    uint64_t uniform_bytes;    /* every layer at full context, for comparison   */
} OcErgoKvPlan;

/* Hypothetical elem_bytes: 2 for BF16/F16 KV, 4 for F32. Current sessions
 * use F32 only; pass sizeof(float) to size an actual session. */
void oc_ergo_kv_plan(const OcErgoConfig *c, uint32_t context_length, uint32_t n_seqs,
                     uint32_t elem_bytes, OcErgoKvPlan *out);

/* ─── fused kernels ─────────────────────────────────────────────────────── */

void oc_ergo_relu2_inplace(float *x, size_t n);

/* branch = sigmoid(scale), residual = sqrt(1 - sigmoid(scale)^2), the
 * latter computed without cancellation for large scales. */
void oc_ergo_residual_coefficients(const float *scale, size_t h, float *branch,
                                   float *residual);

/* One pass over a row: res_out = bc * rms_norm(branch) * branch_w + rc * res
 * and next_in = rms_norm(res_out) * next_w. res_out may alias res. */
void oc_ergo_norm_residual_norm(const float *branch, const float *res,
                                const float *branch_w, const float *bc, const float *rc,
                                const float *next_w, float eps, size_t h,
                                float *res_out, float *next_in);

/* acc += weight * rms_norm(y) * scale, with no intermediate row. */
void oc_ergo_rmsnorm_scale_weighted_add(const float *y, const float *scale, float weight,
                                        float eps, size_t h, float *acc);

/* Sigmoid router: top_k of sigmoid(logits) + bias, weighted by the plain
 * sigmoid scores renormalized to sum 1 and scaled by routed_scale. ids come
 * out in descending biased score, ties to the lower id. */
void oc_ergo_route(const float *logits, const float *bias, uint32_t n_experts,
                   uint32_t top_k, float routed_scale, uint32_t *ids, float *weights);

/* ─── model ─────────────────────────────────────────────────────────────── */

typedef struct OcErgoLoadOptions {
    /* Optional safetensors whose tensors override same-named ones in the
     * checkpoint (e.g. spliced attention.wo matrices and an EXL3 head). */
    const char *patch_file;
    /* Expert cache. cache.n_devices == 0 and cache.ram_bytes == 0 picks a
     * RAM budget from the cgroup limit. */
    OcExpertTierConfig cache;
    bool     preload;                  /* fill the cache before returning       */
    uint32_t cache_update_max_tokens;  /* forwards wider than this stream experts
                                        * without touching the cache; 0 = 16   */
} OcErgoLoadOptions;

void oc_ergo_load_options_init(OcErgoLoadOptions *opt);

typedef struct OcErgoModel OcErgoModel;

OcError oc_ergo_load(const char *dir, const OcErgoLoadOptions *opt, OcErgoModel **out);
void    oc_ergo_free(OcErgoModel *m);
bool    oc_ergo_dir_is_ergo(const char *dir);

const OcErgoConfig *oc_ergo_config(const OcErgoModel *m);
OcExpertTier       *oc_ergo_expert_cache(const OcErgoModel *m);   /* NULL without experts */

/* ─── session ───────────────────────────────────────────────────────────── */

typedef struct OcErgoSession OcErgoSession;

/* n_ctx: most positions. tap_layers: layers whose output residual the
 * forward keeps per token (features for a drafter). Calls using one session
 * must be serialized by its owner. Ergo forwards serialize with one another;
 * callers must also serialize against other users of shared parallel compute
 * state and changes to the process-wide thread configuration. */
OcError  oc_ergo_session_new(const OcErgoModel *m, uint32_t n_ctx,
                             const uint32_t *tap_layers, uint32_t n_taps,
                             OcErgoSession **out);
void     oc_ergo_session_free(OcErgoSession *s);
void     oc_ergo_session_reset(OcErgoSession *s);
uint32_t oc_ergo_session_pos(const OcErgoSession *s);
uint64_t oc_ergo_session_kv_bytes(const OcErgoSession *s);

/* Run n tokens (n <= OC_ERGO_MAX_BATCH) at the next positions. With
 * all_logits, logits receives n rows of vocab_size; otherwise the last
 * token's row. logits may be NULL. */
OcError oc_ergo_forward(OcErgoSession *s, const uint32_t *tokens, size_t n,
                        float *logits, bool all_logits);

/* Any number of tokens in OC_ERGO_MAX_BATCH chunks; last logits out. */
OcError oc_ergo_prefill(OcErgoSession *s, const uint32_t *tokens, size_t n, float *logits);

/* Keep the first n_keep tokens of the most recent forward call and drop
 * the rest. */
OcError oc_ergo_rollback(OcErgoSession *s, size_t n_keep);

/* Tap rows of token i of the most recent successful forward: [n_taps][hidden].
 * NULL after a forward fails during computation, until another succeeds. */
const float *oc_ergo_taps(const OcErgoSession *s, size_t i);

/* ─── generation ────────────────────────────────────────────────────────── */

/* A drafter proposes up to n_max tokens that follow `anchor`, the sampled
 * token the target has not run yet. history holds every token before the
 * anchor. Returns how many it wrote. */
typedef uint32_t (*OcErgoDraftFn)(void *user, const uint32_t *history, size_t n_history,
                                  uint32_t anchor, uint32_t n_max, uint32_t *out);

/* Model-free drafter: finds the most recent earlier occurrence of the last
 * `ngram` tokens (anchor included) and proposes what followed it. Useful
 * on code and on text that quotes its context. user is a
 * const OcErgoNgramDrafter *. */
typedef struct OcErgoNgramDrafter {
    uint32_t ngram;       /* 0 = 3 */
} OcErgoNgramDrafter;
uint32_t oc_ergo_ngram_draft(void *user, const uint32_t *history, size_t n_history,
                             uint32_t anchor, uint32_t n_max, uint32_t *out);

typedef struct OcErgoGenStats {
    uint64_t n_prompt, rounds, drafted, accepted, emitted;
    double   t_prefill, t_decode;
} OcErgoGenStats;

typedef bool (*OcErgoTokenCb)(uint32_t token, void *user);

/* Greedy generation after prefilling prompt into a fresh session. With a
 * drafter, each round verifies the anchor plus up to draft_max drafted
 * tokens in one forward and keeps the longest prefix the target agrees
 * with, so the output equals plain greedy decoding. Stops after n_predict
 * tokens, on an end-of-sequence token, or when cb returns false.
 * Token callbacks must not inspect or mutate the active session: speculative
 * verification can advance its internal position ahead of token delivery. */
OcError oc_ergo_generate(OcErgoSession *s, const uint32_t *prompt, size_t n_prompt,
                         uint32_t n_predict, OcErgoDraftFn draft, void *draft_user,
                         uint32_t draft_max, OcErgoTokenCb cb, void *user,
                         OcErgoGenStats *stats);

#ifdef __cplusplus
}
#endif

#endif /* OXIDIZE_ERGO_H */
