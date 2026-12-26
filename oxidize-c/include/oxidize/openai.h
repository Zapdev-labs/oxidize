/*
 * openai.h — OpenAI-compatible HTTP route handlers.
 *
 * Implements the `server-openai-routes` feature on top of server-http-core.
 * Exposes the OpenAI-compatible endpoints:
 *   GET  /v1/models               → list loaded model(s)
 *   POST /v1/completions           → text completion
 *   POST /v1/chat/completions      → chat with message array
 *   POST /v1/embeddings            → embedding vectors
 *   POST /v1/responses             → Responses API
 *   POST /v1/mesh/chat/completions → chat routed across the mesh cluster
 * plus the operational routes documented further down (/healthz, /livez,
 * /readyz, /metrics, /openapi.json).
 *
 * JSON parsing is dependency-free and tailored to the OpenAI request shape.
 *
 * The handler drives oc_llama_forward + oc_sample for generation, so a real
 * loaded model is required. When no model is loaded, /v1/models returns a
 * placeholder and completions return 503.
 */
#ifndef OXIDIZE_OPENAI_H
#define OXIDIZE_OPENAI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "oxidize/error.h"
#include "oxidize/autotune.h"
#include "oxidize/http.h"
#include "oxidize/llama.h"
#include "oxidize/middleware.h"
#include "oxidize/scheduler.h"
#include "oxidize/tokenizer.h"

struct OcMuseGpu;

#ifdef __cplusplus
extern "C" {
#endif

/* Server-side state shared across requests. The model + tokenizer are
 * loaded once at startup; the session is created per-request (or pooled
 * by a later feature — for now each request gets a fresh session, which
 * is correct but not optimal for concurrent requests). */
typedef struct OcOpenaiState {
    OcLlamaModel *model;
    OcTokenizer *tokenizer;
    char         *model_id;     /* e.g. "qwen2.5-7b-instruct" (owned)    */
    bool          model_loaded;
    /* Optional middleware stack (auth, rate limit, metrics, audit, CORS).
     * NULL disables all of it — the handler then behaves exactly as before.
     * Not owned; the caller initializes and frees it. */
    OcMiddleware *mw;
    /* Applied autotune plan (has_plan=false until --auto copies one in). */
    bool           has_plan;
    OcTuningPlan   plan;
    OcSchedConfig  sched;
    OcKvCacheType  kv_type;
    bool           kv_set;     /* true when kv_type is an explicit choice */
    /* Muse Glimmer CUDA engine (native EXL3 + DFlash2); non-NULL routes
     * generation here instead of the CPU OcLlamaSession path. */
    struct OcMuseGpu *muse;
} OcOpenaiState;

/* ─── Operational endpoints ───────────────────────────────────────────────
 *
 * Beyond the OpenAI surface, the handler serves the probe/observability
 * routes a Kubernetes deployment needs, matching the Rust server's router:
 *
 *   GET /healthz      → 200 always (process is up)
 *   GET /livez        → 200 always (process is not wedged)
 *   GET /readyz       → 200 once a model is loaded, else 503
 *   GET /metrics      → Prometheus text exposition (503 without middleware)
 *   GET /openapi.json → OpenAPI 3.1 description of the above
 *
 * `readyz` is deliberately distinct from `healthz`: it gates traffic until
 * the (slow) model load finishes, so a pod is not sent requests it would
 * answer with 503. */

/* Build the OpenAPI 3.1 spec as a malloc'd JSON string. Caller frees.
 * Returns NULL on OOM. */
char *oc_openai_openapi_json(void);

/* The HTTP handler entry point. Pass this to oc_http_server_start as the
 * handler with an OcOpenaiState* as user_data. */
void oc_openai_handler(const OcHttpRequest *req,
                       int *out_status,
                       const char **out_content_type,
                       const char **out_body,
                       size_t *out_body_len,
                       void *user_data);

void oc_openai_attach_http(OcHttpServer *srv, OcOpenaiState *st);

bool oc_openai_stream_authorize(const OcHttpRequest *req, int *out_status,
                                const char **out_body, void *user_data);

/* Convenience: build a JSON error response body (malloc'd, caller frees). */
char *oc_openai_error_json(const char *message, const char *type);

/* ─── Muse answer shaping ────────────────────────────────────────────────
 *
 * The native Muse Glimmer checkpoint answers in a multi-message turn format:
 * it emits `<|start|>assistant to=<recipient><|message|>`, may reason in
 * private `to=self` messages (each closed by `<|eom|>`), and finally answers
 * with `to=user` closed by `<|eot|>`. An OpenAI-compatible reply exposes only
 * the answer text, so this filter drops everything before the answer header
 * and stops at the turn end. It is incremental (markers may span decoded
 * deltas and only a marker-sized tail is held back) and is shared by the
 * server and the CLI.
 *
 * When no answer header ever appears (a plain text completion) the buffered
 * text is returned verbatim at flush. A `to=user` message is emitted as soon
 * as it arrives (only a possible turn-end marker is held back); a private
 * message that is cut off by max_tokens is dropped, never emitted.
 */
typedef struct OcMuseAnswerStream {
    char  *carry;        /* bytes not yet classified (owned)          */
    size_t carry_len;
    size_t carry_cap;
    bool   done;         /* turn end seen                            */
    int    state;        /* internal parser state                    */
    size_t scanned;      /* header search already done up to here    */
    bool   seeded;       /* prompt opened the header, not yet used   */
    bool   open_header;  /* header consumed, <|message|> not yet seen */
} OcMuseAnswerStream;

/* Receives NUL-terminated answer text. Return false to stop generation. */
typedef bool (*OcMuseEmitFn)(const char *text, void *user);

void oc_muse_answer_init(OcMuseAnswerStream *s);
/* Seed the parser from the generation prompt. When it already ends with
 * `<|start|>assistant` the model continues that header instead of repeating
 * it, so the parser must not wait for another one. */
void oc_muse_answer_seed(OcMuseAnswerStream *s, const char *prompt);
/* Feed one decoded delta. Returns false when `emit` asked to stop. */
bool oc_muse_answer_feed(OcMuseAnswerStream *s, const char *delta, size_t n,
                         OcMuseEmitFn emit, void *user);
/* Emit whatever is still held back. */
bool oc_muse_answer_flush(OcMuseAnswerStream *s, OcMuseEmitFn emit,
                          void *user);
void oc_muse_answer_free(OcMuseAnswerStream *s);

/* Forward the GPU's UTF-8 deltas through the same recipient filter for
 * the CLI and the OpenAI server. `generated` includes private tokens. */
OcError oc_muse_generate_answer(struct OcMuseGpu *gpu, const OcTokenizer *tok,
                                const char *prompt, const uint32_t *ids,
                                size_t n_ids, size_t limit, size_t *generated,
                                OcMuseEmitFn emit, void *user);

/* Copy a tuning plan onto server state and/or explicit CLI overrides.
 * `plan` may be NULL (overrides only). explicit_prefill_chunk > 0 and
 * recognized explicit_kv ("f32"/"q8"/"rq"/"rq:K,V") win over the plan.
 * Unrecognized `--kv` values are ignored so they do not force F32. Plan KV
 * is applied only when plan->kv_turboquant is set (Hopper Q8), so a
 * zero-init F32 plan does not override oc_llama_select_kv_type. When no
 * explicit type is set, sessions use oc_llama_select_kv_type (Q8 at 8K,
 * RQ at 128K). */
OcError oc_openai_apply_tuning_plan(OcOpenaiState *st, const OcTuningPlan *plan,
                                      uint32_t explicit_prefill_chunk,
                                      const char *explicit_kv);

#ifdef __cplusplus
}
#endif

#endif /* OXIDIZE_OPENAI_H */
