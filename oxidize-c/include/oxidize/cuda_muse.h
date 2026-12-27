#ifndef OXIDIZE_CUDA_MUSE_H
#define OXIDIZE_CUDA_MUSE_H
/*
 * cuda_muse.h — CUDA engine for Muse Glimmer EXL3 (Auren-Flash) with optional
 * DFlash2 speculative decoding. Weights stay on the GPU in EXL3 form and all
 * attention/FFN runs on device; the KV cache is f16 with sliding-window rings
 * for the local layers and full linear storage for the global layers.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "oxidize/error.h"
#include "oxidize/llama.h"
#include "oxidize/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OcMuseGpu OcMuseGpu;

typedef struct OcMuseGpuOptions {
    uint32_t n_ctx;            /* context capacity (0 = model default, max 1M) */
    const char *draft_dir;     /* DFlash2 draft checkpoint dir (NULL = off)   */
    int draft_block;           /* override block size (0 = draft config)      */
    int log;                   /* verbosity                                   */
} OcMuseGpuOptions;

/* Build the engine from a loaded native EXL3 Muse Glimmer model. */
OcError oc_muse_gpu_init(OcMuseGpu **out, const OcLlamaModel *model,
                         const OcMuseGpuOptions *opt);
void oc_muse_gpu_free(OcMuseGpu *g);

/* Number of input IDs reused by the last successful generation. Read
 * before releasing the engine's single-generation lock. */
size_t oc_muse_gpu_cached_tokens(const OcMuseGpu *g);

/* Process prompt tokens (prefill) and generate up to max_tokens greedy tokens.
 * When stop_ids contains token ids those terminate generation. text_cb, if
 * non-NULL, receives complete UTF-8 pieces incrementally and returns false
 * to stop. Neither output IDs nor the callback include stop tokens. */
typedef bool (*OcMuseTextFn)(const char *text, void *user);
OcError oc_muse_gpu_generate(OcMuseGpu *g, const OcTokenizer *tok,
                             const uint32_t *prompt, size_t n_prompt,
                             size_t max_tokens,
                             const uint32_t *stop_ids, size_t n_stop,
                             uint32_t *out_ids, size_t *out_len,
                             OcMuseTextFn text_cb, void *text_user);

/* Benchmark: prefill n_prompt synthetic tokens and run n_gen decode tokens;
 * returns wall seconds for the decode phase and tokens/sec in *tps. */
OcError oc_muse_gpu_bench(OcMuseGpu *g, size_t n_prompt, size_t n_gen,
                          double *prefill_s, double *decode_s,
                          double *tps, double *accept_len);

#ifdef __cplusplus
}
#endif
#endif
