/*
 * mlx_inference.c — MLX (Apple Metal) inference engine, macOS stub.
 *
 * Port of oxidize-core/src/model/mlx_inference.rs. Every operation is a
 * stub that returns OC_ERR_BACKEND on every host, macOS included; the
 * engine object is still constructible so callers can compile and link
 * unconditionally.
 */
#define _POSIX_C_SOURCE 200809L

#include "oxidize/mlx_inference.h"

#include <stddef.h>
#include <string.h>

/* ─── Defaults ───────────────────────────────────────────────────────── */

#define OC_MLX_DEFAULT_HIDDEN_SIZE 4096u
#define OC_MLX_DEFAULT_VOCAB_SIZE  32000u
#define OC_MLX_DEFAULT_N_LAYERS    32u

/* ─── Config ────────────────────────────────────────────────────────── */

void oc_mlx_config_init(OcMlxConfig *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->hidden_size = OC_MLX_DEFAULT_HIDDEN_SIZE;
    cfg->vocab_size  = OC_MLX_DEFAULT_VOCAB_SIZE;
    cfg->n_layers    = OC_MLX_DEFAULT_N_LAYERS;
    cfg->use_metal   = true;
    cfg->model_path[0] = '\0';
}

/* ─── Engine lifecycle ───────────────────────────────────────────────── */

OcError oc_mlx_engine_init(OcMlxEngine *engine, const OcMlxConfig *cfg)
{
    if (engine == NULL || cfg == NULL) {
        return OC_ERR_INVALID_ARG;
    }
    engine->config    = *cfg;
    engine->loaded    = false;
    engine->available = oc_mlx_is_available();
    return OC_OK;
}

OcError oc_mlx_engine_load(OcMlxEngine *engine, const char *model_path)
{
    if (engine == NULL) {
        return OC_ERR_INVALID_ARG;
    }
    if (model_path == NULL || model_path[0] == '\0') {
        return OC_ERR_INVALID_ARG;
    }
    engine->loaded = false;
    return OC_ERR_BACKEND;
}

OcError oc_mlx_engine_generate(OcMlxEngine *engine,
                                const uint32_t *tokens, size_t n_tokens,
                                size_t max_new,
                                uint32_t *out_tokens, size_t *out_n)
{
    if (engine == NULL || tokens == NULL || out_tokens == NULL ||
        out_n == NULL) {
        return OC_ERR_INVALID_ARG;
    }
    if (n_tokens == 0 || max_new == 0) {
        return OC_ERR_INVALID_ARG;
    }
    if (!engine->loaded) {
        return OC_ERR_BACKEND;
    }
    /* Unreachable: load() always fails in this stub. */
    *out_n = 0;
    return OC_ERR_BACKEND;
}

/* ─── Platform info ─────────────────────────────────────────────────── */

bool oc_mlx_is_available(void)
{
    return false;
}

const char *oc_mlx_backend_name(void)
{
    return "mlx";
}

void oc_mlx_engine_free(OcMlxEngine *engine)
{
    if (engine == NULL) {
        return;
    }
    engine->loaded    = false;
    engine->available = false;
    /* No owned heap resources in the current stub. */
}
