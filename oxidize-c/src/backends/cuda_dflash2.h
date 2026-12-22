/*
 * cuda_dflash2.h - internal CUDA DFlash2 draft backbone + selector.
 *
 * Implemented in cuda_dflash2.cu and consumed by cuda_fast.cu, which drives
 * the target's verify loop around it. Everything here is device-resident:
 * narrow projections use four-bit tiles, wide context uses BF16 GEMM.
 * Each layer has a sliding-window KV ring. Inputs and outputs are
 * contiguous row-major FP32 unless a function says otherwise.
 *
 * The math mirrors the CPU reference in src/model/dflash2.c (itself a port
 * of z-lab/dflash DFlash2DraftModel), so a CPU-vs-GPU comparison of the
 * same inputs is a valid parity check:
 *
 *   context row  = hidden_norm( fc @ concat(target hidden @ target_layer_ids) )
 *   K/V(seq)     = rope( rmsnorm_head( k_proj/v_proj @ context row ) )
 *   draft row    = noise_embedding (anchor, then mask tokens)
 *   per layer    = x = rmsnorm(h, input_layernorm)
 *                  dyn = kernel_proj @ x
 *                  y = grouped_conv(x, dyn[side 0], base[side 0])
 *                  q/k/v = q_proj/k_proj/v_proj @ y
 *                  q/k = rope(rmsnorm_head(q/k, q_norm/k_norm))
 *                  attn = softmax(q k^T / sqrt(head_dim)) v  (bidirectional,
 *                         |pos_q - pos_k| < sliding_window)
 *                  h += grouped_conv(o_proj @ attn, dyn[side 1], base[side 1])
 *                  ... same around the MLP (gate/up, silu, down)
 *   output       = rmsnorm(h, norm)
 *
 * Tap offsets: `d_concat` rows are the target decoder block *outputs* for
 * target_layer_ids in the listed order (HF-style post-layer taps, i.e. the
 * ids are 0-based layer indices and the captured tensor is the layer's
 * output hidden). No per-tap normalization is applied: each 6656-wide slice
 * is raw, and the single hidden_norm RMSNorm happens after `fc`.
 *
 * Noise convention: `d_noise` rows are the target's raw input embeddings,
 * row 0 = embedding(anchor token), rows 1..n-1 = embedding(mask token).
 * No embedding RMSNorm and no embedding scale is applied here.
 *
 * Head convention: `d_logits` is the raw target lm_head projection
 * [n, vocab] (no logit scale / softcap applied by the draft). The selector
 * consumes rows 1..n-1 only; row 0 is the anchor and is ignored.
 */
#ifndef OXIDIZE_CUDA_DFLASH2_H
#define OXIDIZE_CUDA_DFLASH2_H

#include <cuda_runtime.h>
#include <stdint.h>

#include "oxidize/dflash2.h"
#include "oxidize/error.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque draft handle. Owns the device weights, the per-layer KV rings and
 * the per-step workspace. */
typedef struct OcCudaDraft OcCudaDraft;

/* Load `weights` (SafeTensors) + `config` (config.json) onto the device and
 * prepare `stream` (all work, including the initial uploads, runs on it; the
 * function synchronizes the stream before returning). `out` is set only on
 * success. The caller's stream must outlive the draft. */
OcError oc_draft_create(OcCudaDraft **out, const char *weights,
                        const char *config, cudaStream_t stream);

/* Release device memory. Safe on NULL. Does not touch the stream. */
void oc_draft_destroy(OcCudaDraft *draft);

/* Parsed checkpoint config (valid for the draft's lifetime). */
const OcDFlash2Config *oc_draft_config(const OcCudaDraft *draft);

/* Append n committed target rows to the draft KV of every layer.
 *
 *   d_concat  [n, n_target_layer_ids * hidden] device FP32, row-major; row i
 *             is the concatenated target hidden for absolute position
 *             first_pos + i, in target_layer_ids order.
 *
 * Each row is fused to a context row (fc + hidden_norm) and projected to
 * K/V, per-head normalized and RoPE'd at its absolute position. Positions
 * must be strictly increasing across appends; first_pos == 0 resets the
 * rings first (a new sequence), and a first append at a nonzero first_pos
 * is supported (e.g. only the last sliding-window rows of a long prompt).
 * n <= sliding_window. */
OcError oc_draft_append(OcCudaDraft *draft, const float *d_concat,
                        uint32_t first_pos, uint32_t n);

/* Run the 5-layer draft backbone for n noise rows starting at absolute
 * position `pos` (2 <= n <= block_size).
 *
 *   d_noise   [n, hidden] device FP32 (anchor embedding, then masks)
 *   d_hidden  [n, hidden] device FP32 out (final-normed draft rows)
 *
 * Read the committed window and the bidirectional noise rows directly;
 * the speculative rows never enter the rings. The last hidden rows are
 * retained for oc_draft_select. */
OcError oc_draft_forward(OcCudaDraft *draft, const float *d_noise,
                         uint32_t pos, uint32_t n, float *d_hidden);

/* Verification slots are topologically ordered. path[t][j] gives the
 * physical slot at logical depth j on t's path, including the anchor and
 * t itself. The target writes the final accepted slot during verification. */
#define OC_DRAFT_SLOTS 16
typedef struct OcDraftTree {
    uint8_t depth[OC_DRAFT_SLOTS];
    uint8_t path[OC_DRAFT_SLOTS][OC_DRAFT_SLOTS];
    uint32_t accepted;
} OcDraftTree;

/* Device regression used by --cuda-selftest without a checkpoint. */
bool oc_draft_lookup_selftest(void);

/* Select n nodes by cumulative conditional log-probability from raw target
 * head scores [n, vocab]. Slot zero is the anchor, not a proposed token. */
OcError oc_draft_select(OcCudaDraft *draft, const float *d_logits,
                        uint32_t anchor, uint32_t n, uint32_t *d_ids,
                        OcDraftTree *tree);

#ifdef __cplusplus
}
#endif

#endif /* OXIDIZE_CUDA_DFLASH2_H */
