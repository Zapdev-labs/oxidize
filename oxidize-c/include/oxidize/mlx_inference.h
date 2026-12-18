/*
 * mlx_inference.h — MLX (Apple Metal) inference engine, macOS stub.
 *
 * Port of oxidize-core/src/model/mlx_inference.rs. No MLX binding is
 * linked on any platform, macOS included: oc_mlx_is_available() returns
 * false, and oc_mlx_engine_load() / oc_mlx_engine_generate() return
 * OC_ERR_BACKEND once their arguments pass validation (OC_ERR_INVALID_ARG
 * otherwise). oc_mlx_engine_init() still succeeds so an engine object can
 * be constructed and freed; the config/name/free helpers behave normally.
 * The structs and ABI are identical regardless of platform so that
 * callers can compile against this header unconditionally.
 */
#ifndef OXIDIZE_MLX_INFERENCE_H
#define OXIDIZE_MLX_INFERENCE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "oxidize/error.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ─── Config ──────────────────────────────────────────────────────────── */

typedef struct {
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t n_layers;
    bool     use_metal;
    char     model_path[256];
} OcMlxConfig;

/* ─── Engine ──────────────────────────────────────────────────────────── */

typedef struct {
    OcMlxConfig config;
    bool        loaded;
    bool        available;   /* false on non-macOS */
} OcMlxEngine;

/* Initialize a config with defaults:
 *   hidden_size=4096, vocab_size=32000, n_layers=32,
 *   use_metal=true, model_path="". */
void oc_mlx_config_init(OcMlxConfig *cfg);

/* Initialize an engine from a config. Sets `available` from
 * oc_mlx_is_available(). Returns OC_OK (the engine object is valid but
 * unavailable); load/generate fail later. Returns OC_ERR_INVALID_ARG if
 * any pointer is NULL. */
OcError oc_mlx_engine_init(OcMlxEngine *engine, const OcMlxConfig *cfg);

/* Load a model from `model_path`. A NULL engine or a NULL or empty path
 * returns OC_ERR_INVALID_ARG. Otherwise returns OC_ERR_BACKEND and leaves
 * `loaded` false. */
OcError oc_mlx_engine_load(OcMlxEngine *engine, const char *model_path);

/* Generate tokens. `tokens` is the prompt of length n_tokens; up to
 * `max_new` new tokens are written to `out_tokens` and the actual
 * count to `out_n`. Returns OC_ERR_INVALID_ARG on NULL pointers,
 * n_tokens==0 or max_new==0; otherwise OC_ERR_BACKEND. */
OcError oc_mlx_engine_generate(OcMlxEngine *engine,
                                const uint32_t *tokens, size_t n_tokens,
                                size_t max_new,
                                uint32_t *out_tokens, size_t *out_n);

/* True iff the MLX backend is usable on this host. Always false. */
bool oc_mlx_is_available(void);

/* Static backend name string. Always "mlx". */
const char *oc_mlx_backend_name(void);

/* Free an engine. Safe on NULL. Resets loaded/available flags. */
void oc_mlx_engine_free(OcMlxEngine *engine);

#ifdef __cplusplus
}
#endif

#endif /* OXIDIZE_MLX_INFERENCE_H */
