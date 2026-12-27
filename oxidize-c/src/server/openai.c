/*
 * openai.c — OpenAI-compatible HTTP route handlers.
 *
 * Implements GET /v1/models, POST /v1/completions, POST /v1/chat/completions
 * on top of the server-http-core. JSON parsing is minimal (substring search
 * for the fields we need) — robust for the OpenAI request shape, no JSON dep.
 *
 * Generation drives oc_llama_forward + oc_sample. Each request gets a fresh
 * OcLlamaSession (correct, not optimal — concurrent-request pooling is a
 * later feature). When no model is loaded, /v1/models returns a placeholder
 * and completions return 503.
 */
#define _POSIX_C_SOURCE 200809L   /* strdup */
#include "oxidize/openai.h"
#include "oxidize/cuda_muse.h"

#include "oxidize/autotune.h"
#include "oxidize/error.h"
#include "oxidize/chat.h"
#include "oxidize/gguf.h"
#include "oxidize/llama.h"
#include "oxidize/log.h"
#include "oxidize/model.h"
#include "oxidize/sampling.h"
#include "oxidize/scheduler.h"
#include "oxidize/version.h"
#include "oxidize/tokenizer.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    pthread_mutex_t mutex;
    OcLlamaModel *model;
    OcLlamaSession session;
    uint32_t *tokens;
    size_t n_tokens;
    bool valid;
} OcPromptPrefixCache;

static OcPromptPrefixCache g_prompt_prefix_cache = {
    .mutex = PTHREAD_MUTEX_INITIALIZER,
};

static OcError openai_session_init(OcOpenaiState *st, OcLlamaSession *sess)
{
    if (st != NULL && st->kv_set)
        return oc_llama_session_init_kv(st->model, sess, st->kv_type);
    /* Same resolution as the CLI: OX_KV_TYPE, else Q8 at 8K and RQ at 128K.
     * session_init() only reads the environment and would allocate a dense
     * f32 cache for a long-context server. */
    if (st != NULL && st->model != NULL) {
        OcKvCacheType kv = oc_llama_select_kv_type(st->model->cfg.n_ctx, NULL);
        return oc_llama_session_init_kv(st->model, sess, kv);
    }
    return oc_llama_session_init(st != NULL ? st->model : NULL, sess);
}

static size_t openai_prefill_chunk(const OcOpenaiState *st)
{
    if (st != NULL && st->sched.prefill_chunk_size > 0)
        return st->sched.prefill_chunk_size;
    return 0;
}

static bool kv_override_recognized(const char *s)
{
    OcKvOptions o;
    return oc_llama_parse_kv_type(s, &o);
}

OcError oc_openai_apply_tuning_plan(OcOpenaiState *st, const OcTuningPlan *plan,
                                      uint32_t explicit_prefill_chunk,
                                      const char *explicit_kv)
{
    if (st == NULL) return OC_ERR_INVALID_ARG;
    if (plan != NULL) {
        st->plan = *plan;
        st->has_plan = true;
        oc_sched_config_init(&st->sched);
        oc_autotune_apply_sched(plan, &st->sched);
        if (plan->kv_turboquant) {
            st->kv_type = plan->kv_cache;
            st->kv_set = true;
        }
    }
    if (explicit_prefill_chunk > 0)
        st->sched.prefill_chunk_size = explicit_prefill_chunk;
    if (kv_override_recognized(explicit_kv)) {
        uint32_t n_ctx = (st->model != NULL) ? st->model->cfg.n_ctx : 0;
        st->kv_type = oc_llama_select_kv_type(n_ctx, explicit_kv);
        st->kv_set = true;
    }
    return OC_OK;
}

/* The model workspace and persistent compute pool are process-global. HTTP
 * workers must not enter inference concurrently: a second dispatch replaces
 * the first region's function and stack-backed job pointer while its compute
 * workers are still using them. */
static pthread_mutex_t g_generation_mutex = PTHREAD_MUTEX_INITIALIZER;

/* A request prompt can be as large as the request body the HTTP core accepts
 * (16 MiB), so prompt buffers are sized from the body instead of a fixed
 * stack copy. The rendered Muse chat prompt adds its preamble and turn
 * markers around the message text, hence the slack. */
#define OC_OPENAI_PROMPT_SLACK (64u * 1024u)

static size_t prompt_capacity(const OcHttpRequest *req)
{
    size_t body = req != NULL && req->body != NULL ? strlen(req->body) : 0;
    if (body > OC_HTTP_MAX_REQUEST_BYTES) body = OC_HTTP_MAX_REQUEST_BYTES;
    if (body < OC_OPENAI_PROMPT_SLACK) return OC_OPENAI_PROMPT_SLACK;
    return body + OC_OPENAI_PROMPT_SLACK;
}

static OcChatTemplate chat_template_for_state(const OcOpenaiState *st)
{
    const char *tmpl = NULL;
    size_t tmpl_len = 0;
    const char *arch = NULL;
    if (st != NULL && st->model != NULL) {
        arch = oc_model_arch_name(st->model->arch);
        (void)oc_gguf_metadata_get_str(&st->model->gguf.unified,
                                       "tokenizer.chat_template",
                                       &tmpl, &tmpl_len);
    }
    return oc_chat_detect_full(arch, st != NULL ? st->model_id : NULL, tmpl);
}

/* ─── Minimal JSON field extraction ──────────────────────────────────────
 *
 * Finds "key":"value" or "key":number in a JSON body. Returns a pointer to
 * the start of the value (NUL-terminated via a local copy) or NULL. For
 * strings, handles escaped quotes minimally (no \\uXXXX). For numbers,
 * returns a pointer to the digits.
 */

static const char *find_json_string_field(const char *json, const char *key,
                                          char *out, size_t out_cap)
{
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *p = json;
    for (;;) {
        p = strstr(p, pattern);
        if (p == NULL) return NULL;
        p += strlen(pattern);
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p != ':') continue;
        p++;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p == '"') break;
    }
    p++;   /* skip opening quote */
    size_t i = 0;
    while (*p && i + 1 < out_cap) {
        if (*p == '\\' && p[1] != '\0') {
            char esc = p[1];
            if (esc == '"' || esc == '\\' || esc == '/')
                out[i++] = esc;
            else if (esc == 'n')
                out[i++] = '\n';
            else if (esc == 't')
                out[i++] = '\t';
            else if (esc == 'r')
                out[i++] = '\r';
            else if (esc == 'b')
                out[i++] = '\b';
            else if (esc == 'f')
                out[i++] = '\f';
            else if (esc == 'u') {
                unsigned cp = 0;
                int ok_u = 1;
                for (int d = 0; d < 4; d++) {
                    char h = p[2 + d];
                    if (!isxdigit((unsigned char)h)) { ok_u = 0; break; }
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                    else cp |= (unsigned)(h - 'A' + 10);
                }
                if (!ok_u) {
                    out[i++] = 'u';
                    p += 2;
                    continue;
                }
                if (cp < 0x80) {
                    if (i + 1 >= out_cap) break;
                    out[i++] = (char)cp;
                } else if (cp < 0x800) {
                    if (i + 2 >= out_cap) break;
                    out[i++] = (char)(0xC0 | (cp >> 6));
                    out[i++] = (char)(0x80 | (cp & 0x3F));
                } else {
                    if (i + 3 >= out_cap) break;
                    out[i++] = (char)(0xE0 | (cp >> 12));
                    out[i++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    out[i++] = (char)(0x80 | (cp & 0x3F));
                }
                p += 6;
                continue;
            } else
                out[i++] = esc;
            p += 2;
            continue;
        }
        if (*p == '"') break;
        out[i++] = *p++;
    }
    if (*p != '"') return NULL;
    out[i] = '\0';
    return out;
}

/* Largest prompt the HTTP core can deliver: a 16 MiB body of JSON-escaped
 * text unescapes to just under the body size, so the limit plus one for the
 * NUL holds any prompt. Small prompts only allocate what they need. */
#define OC_OPENAI_MAX_PROMPT_BYTES (OC_HTTP_MAX_REQUEST_BYTES + 1u)

/* A request prompt with its own buffer. */
typedef struct OcPromptText {
    char  *data;
    size_t cap;
} OcPromptText;

static void prompt_text_free(OcPromptText *p)
{
    free(p->data);
    p->data = NULL;
    p->cap = 0;
}

static bool prompt_text_alloc(OcPromptText *p, size_t cap)
{
    p->data = cap > 0 ? malloc(cap) : NULL;
    p->cap = p->data != NULL ? cap : 0;
    if (p->data != NULL) p->data[0] = '\0';
    return p->data != NULL;
}

/* Extract the LAST "prompt" string field, or the first "input" string field
 * (the Responses API accepts either), into `scratch`. Returns the prompt, or
 * NULL when the body has no prompt or it does not fit. */
static const char *extract_prompt(const char *json, OcPromptText *scratch)
{
    if (json == NULL || scratch == NULL) return NULL;
    if (!prompt_text_alloc(scratch, OC_OPENAI_MAX_PROMPT_BYTES)) return NULL;
    const char *pattern = "\"prompt\"";
    const char *found = NULL;
    for (const char *p = strstr(json, pattern); p != NULL;
         p = strstr(p + strlen(pattern), pattern))
        found = p;
    const char *key = "prompt";
    if (found == NULL) {
        found = strstr(json, "\"input\"");
        key = "input";
    }
    if (found == NULL) return NULL;
    return find_json_string_field(json, key, scratch->data, scratch->cap);
}

static int find_json_int_field(const char *json, const char *key, int def)
{
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *p = strstr(json, pattern);
    if (p == NULL) return def;
    p += strlen(pattern);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    return (int)strtol(p, NULL, 10);
}

static double find_json_double_field(const char *json, const char *key, double def)
{
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *p = strstr(json, pattern);
    if (p == NULL) return def;
    p += strlen(pattern);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    return strtod(p, NULL);
}

/* Extract the content of the LAST "assistant"/"user"/"system" message's
 * "content" field. For chat completions we render the full message array
 * as plain text (a real chat-template renderer is wired by the tokenizer
 * feature — for now we concatenate contents). */
static bool next_message_object(const char **cursor, const char **start,
                                const char **end)
{
    const char *p = *cursor;
    bool in_string = false;
    bool escaped = false;
    size_t depth = 0;
    const char *object = NULL;
    for (; *p; p++) {
        if (in_string) {
            if (escaped) escaped = false;
            else if (*p == '\\') escaped = true;
            else if (*p == '"') in_string = false;
            continue;
        }
        if (*p == '"') { in_string = true; continue; }
        if (*p == ']' && depth == 0) return false;
        if (*p == '{') {
            if (depth++ == 0) object = p;
        } else if (*p == '}' && depth > 0 && --depth == 0) {
            *start = object;
            *end = p + 1;
            *cursor = p + 1;
            return true;
        }
    }
    return false;
}

static bool find_message_content(const char *object, char *out, size_t out_cap)
{
    if (find_json_string_field(object, "content", out, out_cap) != NULL)
        return true;
    const char *field = strstr(object, "\"content\"");
    const char *cursor = field ? strchr(field, '[') : NULL;
    if (cursor == NULL) return false;
    cursor++;
    size_t used = 0;
    const char *part_start;
    const char *part_end;
    while (next_message_object(&cursor, &part_start, &part_end)) {
        const size_t part_len = (size_t)(part_end - part_start);
        char *part = malloc(part_len + 1u);
        if (part == NULL) return false;
        memcpy(part, part_start, part_len);
        part[part_len] = '\0';
        char type[32];
        char *text = malloc(out_cap - used);
        const bool text_part = text != NULL &&
            find_json_string_field(part, "type", type, sizeof(type)) != NULL &&
            (strcmp(type, "text") == 0 || strcmp(type, "input_text") == 0) &&
            find_json_string_field(part, "text", text, out_cap - used) != NULL;
        free(part);
        if (text_part) {
            const size_t n = strlen(text);
            memcpy(out + used, text, n);
            used += n;
        }
        free(text);
    }
    if (used == 0) return false;
    out[used] = '\0';
    return true;
}

/* Muse needs the whole conversation as an array (its template folds a system
 * message into a preamble and appends the generation prompt at the end), so
 * the request's message objects are collected first and rendered once.
 * `out` receives the rendered prompt; other templates keep the incremental
 * per-message path. */
static bool extract_messages_content(const char *json, OcChatTemplate template,
                                     char *out, size_t out_cap,
                                     size_t *system_prefix_chars)
{
    size_t out_i = 0;
    size_t message_count = 0;
    if (system_prefix_chars != NULL) *system_prefix_chars = 0;
    const char *messages = strstr(json, "\"messages\"");
    const char *p = messages ? strchr(messages, '[') : NULL;
    if (!p) return false;
    p++;
    char role[64];
    char *content = malloc(out_cap);
    if (content == NULL) return false;
    if (template == OC_CHAT_MUSE) {
        /* Each message is parsed into the shared `content` buffer and kept
         * as one strdup'd role/content pair; roles[i]/contents[i] are the
         * only owners, so there is no second table to keep in sync. */
        size_t cap = 8;
        const char **roles = malloc(cap * sizeof(*roles));
        const char **contents = malloc(cap * sizeof(*contents));
        bool ok = roles != NULL && contents != NULL;
        const char *object_start;
        const char *object_end;
        while (ok && next_message_object(&p, &object_start, &object_end)) {
            size_t object_len = (size_t)(object_end - object_start);
            char *object = malloc(object_len + 1);
            if (!object) { ok = false; break; }
            memcpy(object, object_start, object_len);
            object[object_len] = '\0';
            const bool parsed =
                find_json_string_field(object, "role", role, sizeof(role)) &&
                find_message_content(object, content, out_cap);
            free(object);
            if (!parsed) { ok = false; break; }
            if (message_count == cap) {
                size_t want = cap * 2;
                const char **nr = realloc(roles, want * sizeof(*nr));
                if (nr == NULL) { ok = false; break; }
                roles = nr;
                const char **nc = realloc(contents, want * sizeof(*nc));
                if (nc == NULL) { ok = false; break; }
                contents = nc;
                cap = want;
            }
            char *role_copy = strdup(role);
            char *content_copy = strdup(content);
            if (role_copy == NULL || content_copy == NULL) {
                free(role_copy);
                free(content_copy);
                ok = false;
                break;
            }
            roles[message_count] = role_copy;
            contents[message_count] = content_copy;
            message_count++;
        }
        if (ok && message_count > 0) {
            out_i = oc_chat_render_messages(template, roles, contents,
                                            message_count, out, out_cap);
            ok = out_i > 0;
        } else {
            ok = false;
        }
        for (size_t i = 0; i < message_count; i++) {
            free((char *)roles[i]);
            free((char *)contents[i]);
        }
        free(roles);
        free(contents);
        free(content);
        return ok;
    }
    const char *object_start;
    const char *object_end;
    while (next_message_object(&p, &object_start, &object_end)) {
        size_t object_len = (size_t)(object_end - object_start);
        char *object = malloc(object_len + 1);
        if (!object) {
            free(content);
            return false;
        }
        memcpy(object, object_start, object_len);
        object[object_len] = '\0';
        bool parsed = find_json_string_field(object, "role", role, sizeof(role)) &&
                      find_message_content(object, content, out_cap);
        free(object);
        if (!parsed) {
            free(content);
            return false;
        }
        const char *lookahead = p;
        const char *next_start;
        const char *next_end;
        bool is_last = !next_message_object(&lookahead, &next_start, &next_end);
        size_t written = oc_chat_render_message(template, role, content,
                                                out + out_i, out_cap - out_i,
                                                message_count == 0,
                                                is_last);
        if (written == OC_CHAT_RENDER_SKIP) continue;
        if (written == 0) {
            free(content);
            return false;
        }
        out_i += written;
        if (!is_last && system_prefix_chars != NULL)
            *system_prefix_chars = out_i;
        message_count++;
    }
    out[out_i] = '\0';
    free(content);
    return message_count > 0;
}

/* ─── Helpers ──────────────────────────────────────────────────────────── */

static char *json_escape(const char *src)
{
    if (src == NULL) src = "";
    size_t cap = 1;
    for (const unsigned char *p = (const unsigned char *)src; *p; p++) {
        if (*p == '"' || *p == '\\' || *p == '\b' || *p == '\f' ||
            *p == '\n' || *p == '\r' || *p == '\t')
            cap += 2;
        else if (*p < 0x20)
            cap += 6;
        else
            cap++;
    }
    char *out = malloc(cap);
    if (out == NULL) return NULL;
    char *dst = out;
    static const char hex[] = "0123456789abcdef";
    for (const unsigned char *p = (const unsigned char *)src; *p; p++) {
        switch (*p) {
        case '"': *dst++ = '\\'; *dst++ = '"'; break;
        case '\\': *dst++ = '\\'; *dst++ = '\\'; break;
        case '\b': *dst++ = '\\'; *dst++ = 'b'; break;
        case '\f': *dst++ = '\\'; *dst++ = 'f'; break;
        case '\n': *dst++ = '\\'; *dst++ = 'n'; break;
        case '\r': *dst++ = '\\'; *dst++ = 'r'; break;
        case '\t': *dst++ = '\\'; *dst++ = 't'; break;
        default:
            if (*p < 0x20) {
                *dst++ = '\\'; *dst++ = 'u'; *dst++ = '0'; *dst++ = '0';
                *dst++ = hex[*p >> 4]; *dst++ = hex[*p & 0x0f];
            } else {
                *dst++ = (char)*p;
            }
        }
    }
    *dst = '\0';
    return out;
}

static char *completion_stream_body(const char *text, const char *model,
                                    bool chat)
{
    char *escaped_text = json_escape(text);
    char *escaped_model = json_escape(model ? model : "unknown");
    if (escaped_text == NULL || escaped_model == NULL) {
        free(escaped_text);
        free(escaped_model);
        return NULL;
    }
    size_t cap = strlen(escaped_text) + strlen(escaped_model) * 2u + 1024u;
    char *body = malloc(cap);
    if (body == NULL) {
        free(escaped_text);
        free(escaped_model);
        return NULL;
    }
    if (chat) {
        snprintf(body, cap,
            "data: {\"id\":\"chatcmpl-oxidize\",\"object\":\"chat.completion.chunk\","
            "\"created\":0,\"model\":\"%s\",\"choices\":[{\"index\":0,"
            "\"delta\":{\"role\":\"assistant\",\"content\":\"%s\"},"
            "\"finish_reason\":null}]}\n\n"
            "data: {\"id\":\"chatcmpl-oxidize\",\"object\":\"chat.completion.chunk\","
            "\"created\":0,\"model\":\"%s\",\"choices\":[{\"index\":0,"
            "\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n",
            escaped_model, escaped_text, escaped_model);
    } else {
        snprintf(body, cap,
            "data: {\"id\":\"cmpl-oxidize\",\"object\":\"text_completion\","
            "\"created\":0,\"model\":\"%s\",\"choices\":[{\"index\":0,"
            "\"text\":\"%s\",\"finish_reason\":null}]}\n\n"
            "data: {\"id\":\"cmpl-oxidize\",\"object\":\"text_completion\","
            "\"created\":0,\"model\":\"%s\",\"choices\":[{\"index\":0,"
            "\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n",
            escaped_model, escaped_text, escaped_model);
    }
    free(escaped_text);
    free(escaped_model);
    return body;
}

typedef struct OcCompletionStream {
    const OcHttpRequest *request;
    const char *model;
    bool chat;
    bool sent_role;
    bool connected;
} OcCompletionStream;

static bool send_completion_delta(const char *text, void *context)
{
    OcCompletionStream *stream = context;
    char *escaped_text = json_escape(text);
    char *escaped_model = json_escape(stream->model ? stream->model : "unknown");
    if (escaped_text == NULL || escaped_model == NULL) {
        free(escaped_text);
        free(escaped_model);
        return false;
    }
    size_t cap = strlen(escaped_text) + strlen(escaped_model) + 512u;
    char *event = malloc(cap);
    if (event == NULL) {
        free(escaped_text);
        free(escaped_model);
        return false;
    }
    if (stream->chat) {
        snprintf(event, cap,
            "data: {\"id\":\"chatcmpl-oxidize\",\"object\":\"chat.completion.chunk\","
            "\"created\":0,\"model\":\"%s\",\"choices\":[{\"index\":0,"
            "\"delta\":{%s\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
            escaped_model,
            stream->sent_role ? "" : "\"role\":\"assistant\",",
            escaped_text);
        stream->sent_role = true;
    } else {
        snprintf(event, cap,
            "data: {\"id\":\"cmpl-oxidize\",\"object\":\"text_completion\","
            "\"created\":0,\"model\":\"%s\",\"choices\":[{\"index\":0,"
            "\"text\":\"%s\",\"finish_reason\":null}]}\n\n",
            escaped_model, escaped_text);
    }
    stream->connected = stream->request->stream_write(
        stream->request->stream_context, event, strlen(event));
    free(event);
    free(escaped_text);
    free(escaped_model);
    return stream->connected;
}

static void finish_completion_stream(OcCompletionStream *stream)
{
    const char *finish = stream->chat
        ? "data: {\"id\":\"chatcmpl-oxidize\",\"object\":\"chat.completion.chunk\","
          "\"created\":0,\"model\":\"oxidize\",\"choices\":[{\"index\":0,"
          "\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
          "data: [DONE]\n\n"
        : "data: {\"id\":\"cmpl-oxidize\",\"object\":\"text_completion\","
          "\"created\":0,\"model\":\"oxidize\",\"choices\":[{\"index\":0,"
          "\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\n"
          "data: [DONE]\n\n";
    if (stream->connected)
        stream->connected = stream->request->stream_write(
            stream->request->stream_context, finish, strlen(finish));
}

char *oc_openai_error_json(const char *message, const char *type)
{
    if (type == NULL) type = "invalid_request_error";
    char *escaped_message = json_escape(message);
    char *escaped_type = json_escape(type);
    if (escaped_message == NULL || escaped_type == NULL) {
        free(escaped_message);
        free(escaped_type);
        return NULL;
    }
    size_t cap = strlen(escaped_message) + strlen(escaped_type) + 64;
    char *buf = malloc(cap);
    if (buf == NULL) {
        free(escaped_message);
        free(escaped_type);
        return NULL;
    }
    snprintf(buf, cap, "{\"error\":{\"message\":\"%s\",\"type\":\"%s\"}}",
             escaped_message, escaped_type);
    free(escaped_message);
    free(escaped_type);
    return buf;
}

/* ─── Generation core ──────────────────────────────────────────────────── */

/* Run generation for `prompt` and return a malloc'd completion string. */
static bool restore_system_prefix(OcOpenaiState *st, OcLlamaSession *sess,
                                  const uint32_t *tokens, size_t n_tokens)
{
    if (n_tokens < 32) return false;
    OcPromptPrefixCache *cache = &g_prompt_prefix_cache;
    pthread_mutex_lock(&cache->mutex);
    bool match = cache->valid && cache->model == st->model &&
                 cache->n_tokens == n_tokens &&
                 memcmp(cache->tokens, tokens,
                        n_tokens * sizeof(*tokens)) == 0;
    if (!match) {
        if (cache->valid) {
            oc_llama_session_free(&cache->session);
            free(cache->tokens);
            memset(&cache->session, 0, sizeof(cache->session));
            cache->tokens = NULL;
            cache->valid = false;
        }
        if (openai_session_init(st, &cache->session) == OC_OK &&
            oc_llama_prefill(&cache->session, tokens, n_tokens,
                             openai_prefill_chunk(st),
                             cache->session.logits) == OC_OK) {
            cache->tokens = malloc(n_tokens * sizeof(*tokens));
            if (cache->tokens != NULL) {
                memcpy(cache->tokens, tokens, n_tokens * sizeof(*tokens));
                cache->model = st->model;
                cache->n_tokens = n_tokens;
                cache->valid = true;
                match = true;
            }
        }
        if (!match) oc_llama_session_free(&cache->session);
    }
    const bool restored = match &&
        oc_llama_session_copy_prefix(sess, &cache->session) == OC_OK;
    pthread_mutex_unlock(&cache->mutex);
    return restored;
}

/* Prompt BOS policy for the Muse engine: the checkpoint's
 * tokenizer.ggml.add_bos_token (its HF post-processor inserts
 * <|begin_of_text|>), else the tokenizer's own default. Other architectures
 * keep the historical has_add_bos_token check below. */
static OcSpecialTokenPolicy muse_prompt_policy(const OcTokenizer *tok)
{
    if (tok->has_add_bos_token && tok->add_bos_token) return OC_TOK_ADD_BOS;
    if (oc_tokenizer_add_bos_default(tok)) return OC_TOK_ADD_BOS;
    return OC_TOK_DEFAULT;
}

/* Grow `*buf` to hold `need` bytes (plus NUL) and append `n` bytes of `src`.
 * Returns false on OOM. */
static bool text_append(char **buf, size_t *len, size_t *cap,
                        const char *src, size_t n)
{
    if (*len + n + 1 > *cap) {
        size_t want = *cap ? *cap : 256;
        while (want < *len + n + 1) want *= 2;
        char *grown = realloc(*buf, want);
        if (grown == NULL) return false;
        *buf = grown;
        *cap = want;
    }
    memcpy(*buf + *len, src, n);
    *len += n;
    (*buf)[*len] = '\0';
    return true;
}

typedef struct {
    char *text;
    size_t len, cap;
    bool (*on_text)(const char *, void *);
    void *on_text_context;
} MuseTextSink;

static bool muse_text_sink(const char *text, void *user)
{
    MuseTextSink *sink = user;
    if (sink->on_text != NULL)
        return sink->on_text(text, sink->on_text_context);
    return text_append(&sink->text, &sink->len, &sink->cap, text, strlen(text));
}

/* Token counts of one generation, for the OpenAI usage object. */
typedef struct OcGenerationUsage {
    size_t prompt_tokens;
    size_t completion_tokens;
    size_t cached_tokens;
} OcGenerationUsage;

typedef struct MuseAnswerSink {
    OcMuseAnswerStream answer;
    OcMuseEmitFn emit;
    void *user;
    bool ok;
} MuseAnswerSink;

static bool muse_answer_cb(const char *text, void *user)
{
    MuseAnswerSink *sink = user;
    sink->ok = oc_muse_answer_feed(&sink->answer, text, strlen(text), sink->emit, sink->user);
    return sink->ok && !sink->answer.done;
}

OcError oc_muse_generate_answer(OcMuseGpu *gpu, const OcTokenizer *tok,
                                const char *prompt, const uint32_t *ids,
                                size_t n_ids, size_t limit, size_t *generated,
                                OcMuseEmitFn emit, void *user)
{
    MuseAnswerSink sink = { .emit = emit, .user = user, .ok = true };
    oc_muse_answer_init(&sink.answer);
    oc_muse_answer_seed(&sink.answer, prompt);
    OcError e = oc_muse_gpu_generate(gpu, tok, ids, n_ids, limit, NULL, 0,
                                     NULL, generated, muse_answer_cb, &sink);
    if (e == OC_OK && sink.ok)
        sink.ok = oc_muse_answer_flush(&sink.answer, emit, user);
    oc_muse_answer_free(&sink.answer);
    return sink.ok ? e : OC_ERR_IO;
}

/* Run the Muse engine once and shape its live output. Each piece the engine's
 * text callback delivers is forwarded through the answer filter as it
 * arrives (no ids are stored and nothing is decoded twice); the filtered
 * answer is also accumulated for the non-streaming reply. Returns the
 * malloc'd answer or NULL on failure. */
static char *muse_generate_answer(OcOpenaiState *st, const char *prompt,
                                  int max_tokens,
                                  bool (*on_text)(const char *, void *),
                                  void *on_text_context,
                                  OcGenerationUsage *usage)
{
    uint32_t *ids = NULL;
    size_t n_ids = 0;
    OcError ge = oc_tokenizer_encode(st->tokenizer, prompt,
                                     muse_prompt_policy(st->tokenizer),
                                     &ids, &n_ids);
    if (ge != OC_OK || n_ids == 0) {
        free(ids);
        return NULL;
    }
    if (max_tokens < 0) max_tokens = 0;
    MuseTextSink collect = { NULL, 0, 0, on_text, on_text_context };
    size_t n_gen = 0;
    ge = oc_muse_generate_answer(st->muse, st->tokenizer, prompt, ids, n_ids,
                                 (size_t)max_tokens, &n_gen, muse_text_sink, &collect);
    free(ids);
    if (usage != NULL) {
        usage->prompt_tokens = n_ids;
        usage->completion_tokens = n_gen;
        usage->cached_tokens = max_tokens > 0 ? oc_muse_gpu_cached_tokens(st->muse) : 0;
    }
    if (ge != OC_OK) {
        free(collect.text);
        return NULL;
    }
    return collect.text ? collect.text : strdup("");
}

/* Returns the completion text, or NULL on failure. `usage` (optional)
 * receives the token counts when the path can report them. */
static char *generate_completion_unlocked(OcOpenaiState *st,
                                          const char *prompt,
                                          size_t system_prefix_chars,
                                          int max_tokens, float temperature,
                                          float top_p,
                                          bool (*on_text)(const char *, void *),
                                          void *on_text_context,
                                          OcGenerationUsage *usage)
{
    if (usage != NULL) *usage = (OcGenerationUsage){ 0 };
    if (st == NULL || !st->model_loaded || st->model == NULL || st->tokenizer == NULL) {
        return NULL;
    }
    if (st->muse != NULL) {
        /* The greedy CUDA engine owns its KV storage and prefix matching. */
        (void)system_prefix_chars;
        (void)temperature;
        (void)top_p;
        return muse_generate_answer(st, prompt, max_tokens, on_text,
                                    on_text_context, usage);
    }
    OcLlamaSession sess;
    if (openai_session_init(st, &sess) != OC_OK) {
        return NULL;
    }
    uint32_t *ids = NULL;
    size_t n_ids = 0;
    OcSpecialTokenPolicy pol = st->tokenizer->has_add_bos_token && st->tokenizer->add_bos_token
        ? OC_TOK_ADD_BOS : OC_TOK_DEFAULT;
    if (oc_tokenizer_encode(st->tokenizer, prompt, pol, &ids, &n_ids) != OC_OK || n_ids == 0) {
        oc_llama_session_free(&sess);
        return NULL;
    }
    if (max_tokens < 0) max_tokens = 0;
    {
        size_t n_ctx = st->model->cfg.n_ctx;
        size_t remaining = n_ctx > n_ids ? n_ctx - n_ids : 0;
        if ((size_t)max_tokens > remaining) max_tokens = (int)remaining;
        if ((size_t)max_tokens > SIZE_MAX - n_ids ||
            (n_ids + (size_t)max_tokens) > SIZE_MAX / sizeof(*ids)) {
            free(ids);
            oc_llama_session_free(&sess);
            return NULL;
        }
    }
    uint32_t *grown = realloc(ids, (n_ids + (size_t)max_tokens) * sizeof(*ids));
    if (grown == NULL) {
        free(ids);
        oc_llama_session_free(&sess);
        return NULL;
    }
    ids = grown;

    OcSamplerConfig scfg = OC_SAMPLER_DEFAULT;
    scfg.temperature = temperature;
    scfg.repeat_penalty = 1.1f;
    if (temperature > 0.0f) {
        scfg.type = OC_SAMPLER_TOP_P;
        scfg.top_p = top_p > 0.0f && top_p <= 1.0f ? top_p : 0.95f;
    }

    size_t consumed = 0;
    if (system_prefix_chars > 0 && system_prefix_chars <= strlen(prompt)) {
        char *prefix = strndup(prompt, system_prefix_chars);
        uint32_t *prefix_ids = NULL;
        size_t n_prefix_ids = 0;
        if (prefix != NULL &&
            oc_tokenizer_encode(st->tokenizer, prefix, pol, &prefix_ids,
                                &n_prefix_ids) == OC_OK &&
            n_prefix_ids <= n_ids &&
            memcmp(prefix_ids, ids, n_prefix_ids * sizeof(*ids)) == 0 &&
            restore_system_prefix(st, &sess, prefix_ids, n_prefix_ids))
            consumed = n_prefix_ids;
        free(prefix_ids);
        free(prefix);
    }
    if (consumed < n_ids &&
        oc_llama_prefill(&sess, ids + consumed, n_ids - consumed,
                         openai_prefill_chunk(st),
                         sess.logits) != OC_OK) {
        free(ids); oc_llama_session_free(&sess);
        return NULL;
    }

    size_t cap = 4096, len = 0;
    char *result = malloc(cap);
    if (result == NULL) { free(ids); oc_llama_session_free(&sess); return NULL; }
    result[0] = '\0';

    size_t n_hist = n_ids;
    size_t n_out = 0;
    for (int t = 0; t < max_tokens; t++) {
        uint32_t tok = oc_sample(sess.logits, st->model->cfg.vocab_size, &scfg,
                                 ids, n_hist);
        if (oc_tokenizer_is_eog(st->tokenizer, tok)) break;
        ids[n_hist++] = tok;
        n_out++;
        char *piece = NULL;
        if (oc_tokenizer_decode(st->tokenizer, &tok, 1, &piece) == OC_OK && piece) {
            size_t plen = strlen(piece);
            if (len + plen + 1 >= cap) {
                cap = (len + plen + 1) * 2;
                char *nr = realloc(result, cap);
                if (nr == NULL) { free(piece); break; }
                result = nr;
            }
            memcpy(result + len, piece, plen);
            len += plen;
            result[len] = '\0';
            bool keep_generating = on_text == NULL || plen == 0 ||
                                   on_text(piece, on_text_context);
            free(piece);
            if (!keep_generating) break;
        }
        if (oc_llama_forward(&sess, tok, sess.logits) != OC_OK) break;
    }
    if (usage != NULL) {
        usage->prompt_tokens = n_ids;
        usage->completion_tokens = n_out;
        usage->cached_tokens = consumed;
    }
    free(ids);
    oc_llama_session_free(&sess);
    return result;
}

static char *generate_completion(OcOpenaiState *st, const char *prompt,
                                 size_t system_prefix_chars,
                                 int max_tokens, float temperature, float top_p,
                                 bool (*on_text)(const char *, void *),
                                 void *on_text_context,
                                 OcGenerationUsage *usage)
{
    pthread_mutex_lock(&g_generation_mutex);
    char *result = generate_completion_unlocked(st, prompt,
                                                system_prefix_chars,
                                                max_tokens, temperature, top_p,
                                                on_text, on_text_context,
                                                usage);
    pthread_mutex_unlock(&g_generation_mutex);
    return result;
}

/* ─── Route handlers ──────────────────────────────────────────────────── */

static void handle_list_models(OcOpenaiState *st, int *out_status,
                               const char **out_body)
{
    const char *model_id = st->model_loaded && st->model_id
        ? st->model_id : "placeholder";
    char *escaped_model_id = json_escape(model_id);
    if (escaped_model_id == NULL) { *out_status = 500; return; }
    size_t cap = strlen(escaped_model_id) + 96;
    char *buf = malloc(cap);
    if (buf == NULL) { free(escaped_model_id); *out_status = 500; return; }
    snprintf(buf, cap,
        "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"oxidize\"}]}",
        escaped_model_id);
    free(escaped_model_id);
    *out_status = 200;
    *out_body = buf;
}

bool oc_openai_stream_authorize(const OcHttpRequest *req, int *out_status,
                                const char **out_body, void *user_data)
{
    OcOpenaiState *st = user_data;
    OcRequestContext rctx = {
        .method      = req->method,
        .path        = req->path,
        .auth_header = req->auth_header,
        .client_ip   = req->client_ip,
    };
    bool ok = true;
    if (st != NULL && st->mw != NULL) {
        int reject = oc_middleware_process_request(st->mw, &rctx);
        if (reject != 0) {
            *out_status = reject;
            *out_body = oc_openai_error_json(
                reject == 401 ? "unauthorized" : "rate limit exceeded",
                reject == 401 ? "authentication_error" : "rate_limit_error");
            ok = false;
        }
    }
    if (ok && strcmp(req->path, "/v1/completions") == 0) {
        OcPromptText scratch = { 0 };
        if (extract_prompt(req->body, &scratch) == NULL) {
            *out_status = 400;
            *out_body = oc_openai_error_json("missing 'prompt' field", "invalid_request_error");
            ok = false;
        }
        prompt_text_free(&scratch);
    } else if (ok && strcmp(req->path, "/v1/chat/completions") == 0) {
        const size_t cap = prompt_capacity(req);
        char *prompt = malloc(cap);
        if (prompt == NULL) {
            *out_status = 500;
            *out_body = oc_openai_error_json("out of memory", "server_error");
            ok = false;
        } else {
            size_t prefix = 0;
            const bool valid = extract_messages_content(req->body,
                chat_template_for_state(st), prompt, cap, &prefix);
            free(prompt);
            if (!valid) {
                *out_status = 400;
                *out_body = oc_openai_error_json("invalid or oversized messages", "invalid_request_error");
                ok = false;
            }
        }
    }
    if (ok && (st == NULL || !st->model_loaded || st->model == NULL ||
               st->tokenizer == NULL)) {
        *out_status = 503;
        *out_body = oc_openai_error_json("no model loaded", "server_error");
        ok = false;
    }
    if (!ok && st != NULL && st->mw != NULL) {
        OcResponseContext resp = {
            .status = *out_status,
            .duration_ms = 0,
            .tokens_generated = 0,
        };
        oc_middleware_process_response(st->mw, &rctx, &resp);
    }
    return ok;
}

/* Loopback SSE for the chat gateway. The detokenizer emits a special token
 * in one callback. Never reinterpret markup embedded in ordinary text as
 * a recipient change, or send private message bodies across this boundary. */
typedef struct {
    OcCompletionStream *stream;
    enum { CHANNEL_HEADER, CHANNEL_BODY, CHANNEL_SKIP, CHANNEL_BETWEEN } state;
    char header[160];
    size_t len;
} MuseChannel;

static bool channel_send(MuseChannel *ch, const char *data)
{
    const OcHttpRequest *req = ch->stream->request;
    return req->stream_write(req->stream_context, data, strlen(data));
}

static bool channel_token(const char *piece, void *ctx)
{
    MuseChannel *ch = ctx;
    if (!strcmp(piece, "<|eot|>")) return false;
    if (!strcmp(piece, "<|eom|>")) {
        bool open = ch->state == CHANNEL_BODY;
        ch->state = CHANNEL_BETWEEN;
        return !open || channel_send(ch, "data: {\"end\":true}\n\n");
    }
    if (!strcmp(piece, "<|start|>")) {
        if (ch->state != CHANNEL_BETWEEN && ch->state != CHANNEL_HEADER)
            return false;
        ch->len = 0;
        ch->state = CHANNEL_HEADER;
        return true;
    }
    if (ch->state == CHANNEL_HEADER) {
        if (strcmp(piece, "<|message|>")) {
            size_t n = strlen(piece);
            if (n >= sizeof(ch->header) - ch->len) {
                ch->state = CHANNEL_SKIP;
                return true;
            }
            memcpy(ch->header + ch->len, piece, n);
            ch->len += n;
            return true;
        }
        ch->header[ch->len] = '\0';
        ch->state = CHANNEL_SKIP;
        const char prefix[] = "assistant to=";
        if (strncmp(ch->header, prefix, sizeof(prefix) - 1)) return true;
        const char *name = ch->header + sizeof(prefix) - 1;
        if (!*name || !strcmp(name, "self") || !strcmp(name, "commentary")) return true;
        for (const char *p = name; *p; ++p)
            if (!isalnum((unsigned char)*p) && !strchr("._-", *p)) return true;
        char line[224];
        snprintf(line, sizeof(line), "data: {\"recipient\":\"%s\"}\n\n", name);
        ch->state = CHANNEL_BODY;
        return channel_send(ch, line);
    }
    return ch->state != CHANNEL_BODY || send_completion_delta(piece, ch->stream);
}

static void stream_muse_channels(OcOpenaiState *st, OcCompletionStream *stream,
                                 const char *prompt, int limit)
{
    MuseChannel ch = { .stream = stream, .state = CHANNEL_HEADER,
                       .header = "assistant", .len = sizeof("assistant") - 1 };
    uint32_t *ids = NULL;
    size_t n = 0, generated = 0;
    pthread_mutex_lock(&g_generation_mutex);
    OcError err = oc_tokenizer_encode(st->tokenizer, prompt,
                                      muse_prompt_policy(st->tokenizer), &ids, &n);
    if (err == OC_OK && limit > 0 && n && n + (size_t)limit <= st->model->cfg.n_ctx)
        err = oc_muse_gpu_generate(st->muse, st->tokenizer, ids, n, (size_t)limit,
                                   NULL, 0, NULL, &generated, channel_token, &ch);
    else
        err = OC_ERR_INVALID_ARG;
    size_t cached = oc_muse_gpu_cached_tokens(st->muse);
    pthread_mutex_unlock(&g_generation_mutex);
    free(ids);
    if (err != OC_OK) {
        channel_send(&ch, "data: {\"error\":true}\n\n");
        return;
    }
    char final[192];
    snprintf(final, sizeof(final),
             "data: {\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"cached_tokens\":%zu}\n\n",
             n, generated, cached);
    channel_send(&ch, final);
}

static void handle_completion(OcOpenaiState *st, const OcHttpRequest *req,
                              int *out_status, const char **out_body)
{
    if (!st) {
        *out_body = oc_openai_error_json("no model loaded", "server_error");
        *out_status = 503;
        return;
    }
    OcPromptText prompt = { 0 };
    if (extract_prompt(req->body, &prompt) == NULL) {
        prompt_text_free(&prompt);
        *out_body = oc_openai_error_json("missing 'prompt' field", "invalid_request_error");
        *out_status = 400;
        return;
    }
    if (!st->model_loaded || st->model == NULL || st->tokenizer == NULL) {
        prompt_text_free(&prompt);
        *out_body = oc_openai_error_json("no model loaded", "server_error");
        *out_status = 503;
        return;
    }
    int max_tokens = find_json_int_field(req->body, "max_tokens", 128);
    double temp = find_json_double_field(req->body, "temperature", 0.0);
    double top_p = find_json_double_field(req->body, "top_p", 0.95);
    bool stream = oc_http_json_bool_field(req->body, "stream", false);

    OcCompletionStream stream_ctx = {
        .request = req, .model = st->model_id, .chat = false,
        .connected = stream && req->stream_write != NULL,
    };
    const char *channels = st->muse ? getenv("OC_MUSE_CHANNELS") : NULL;
    if (stream_ctx.connected && channels && !strcmp(channels, "1") &&
        st->mw && st->mw->auth.enabled && req->client_ip &&
        !strcmp(req->client_ip, "127.0.0.1") &&
        oc_http_json_bool_field(req->body, "muse_channels", false)) {
        stream_muse_channels(st, &stream_ctx, prompt.data, max_tokens);
        prompt_text_free(&prompt);
        *out_body = NULL;
        *out_status = 200;
        return;
    }
    OcGenerationUsage usage = { 0 };
    char *text = generate_completion(st, prompt.data, 0, max_tokens,
                                     (float)temp, (float)top_p,
                                     stream_ctx.connected
                                         ? send_completion_delta : NULL,
                                     &stream_ctx, &usage);
    prompt_text_free(&prompt);
    if (text == NULL) {
        *out_body = oc_openai_error_json("generation failed", "server_error");
        *out_status = 500;
        return;
    }
    if (stream) {
        if (req->stream_write != NULL) {
            finish_completion_stream(&stream_ctx);
            free(text);
            *out_body = NULL;
            *out_status = 200;
            return;
        }
        *out_body = completion_stream_body(text, st->model_id, false);
        free(text);
        *out_status = *out_body != NULL ? 200 : 500;
        return;
    }
    /* Build the OpenAI completion response JSON. */
    char *escaped_text = json_escape(text);
    char *escaped_model = json_escape(st->model_id ? st->model_id : "unknown");
    free(text);
    if (escaped_text == NULL || escaped_model == NULL) {
        free(escaped_text); free(escaped_model); *out_status = 500; return;
    }
    size_t cap = strlen(escaped_text) + strlen(escaped_model) + 512;
    char *buf = malloc(cap);
    if (buf == NULL) { free(escaped_text); free(escaped_model); *out_status = 500; return; }
    snprintf(buf, cap,
        "{\"id\":\"cmpl-oxidize\",\"object\":\"text_completion\",\"created\":0,"
        "\"model\":\"%s\",\"choices\":[{\"text\":\"%s\",\"index\":0,\"finish_reason\":\"stop\"}],"
        "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu,"
        "\"prompt_tokens_details\":{\"cached_tokens\":%zu}}}",
        escaped_model, escaped_text, usage.prompt_tokens, usage.completion_tokens,
        usage.prompt_tokens + usage.completion_tokens, usage.cached_tokens);
    free(escaped_text);
    free(escaped_model);
    *out_status = 200;
    *out_body = buf;
}

static void handle_chat_completion(OcOpenaiState *st, const OcHttpRequest *req,
                                   int *out_status, const char **out_body)
{
    if (!st) {
        *out_body = oc_openai_error_json("no model loaded", "server_error");
        *out_status = 503;
        return;
    }
    bool stream = oc_http_json_bool_field(req->body, "stream", false);
    const size_t prompt_cap = prompt_capacity(req);
    char *prompt = malloc(prompt_cap);
    if (prompt == NULL) {
        *out_body = oc_openai_error_json("out of memory", "server_error");
        *out_status = 500;
        return;
    }
    size_t system_prefix_chars = 0;
    OcChatTemplate template = chat_template_for_state(st);
    if (!extract_messages_content(req->body, template, prompt, prompt_cap,
                                  &system_prefix_chars)) {
        free(prompt);
        *out_body = oc_openai_error_json("invalid or oversized messages", "invalid_request_error");
        *out_status = 400;
        return;
    }
    if (!st->model_loaded || !st->model || st->tokenizer == NULL) {
        free(prompt);
        *out_body = oc_openai_error_json("no model loaded", "server_error");
        *out_status = 503;
        return;
    }
    int max_tokens = find_json_int_field(req->body, "max_tokens", 128);
    double temp = find_json_double_field(req->body, "temperature", 0.0);
    double top_p = find_json_double_field(req->body, "top_p", 0.95);
    OcCompletionStream stream_ctx = {
        .request = req, .model = st->model_id, .chat = true,
        .connected = stream && req->stream_write != NULL,
    };
    OcGenerationUsage usage = { 0 };
    char *text = generate_completion(st, prompt, system_prefix_chars,
                                     max_tokens, (float)temp, (float)top_p,
                                     stream_ctx.connected
                                         ? send_completion_delta : NULL,
                                     &stream_ctx, &usage);
    free(prompt);
    if (text == NULL) {
        *out_body = oc_openai_error_json("generation failed", "server_error");
        *out_status = 500;
        return;
    }
    if (stream) {
        if (req->stream_write != NULL) {
            finish_completion_stream(&stream_ctx);
            free(text);
            *out_body = NULL;
            *out_status = 200;
            return;
        }
        *out_body = completion_stream_body(text, st->model_id, true);
        free(text);
        *out_status = *out_body != NULL ? 200 : 500;
        return;
    }
    char *escaped_text = json_escape(text);
    char *escaped_model = json_escape(st->model_id ? st->model_id : "unknown");
    free(text);
    if (escaped_text == NULL || escaped_model == NULL) {
        free(escaped_text); free(escaped_model); *out_status = 500; return;
    }
    size_t cap = strlen(escaped_text) + strlen(escaped_model) + 640;
    char *buf = malloc(cap);
    if (buf == NULL) { free(escaped_text); free(escaped_model); *out_status = 500; return; }
    snprintf(buf, cap,
        "{\"id\":\"chatcmpl-oxidize\",\"object\":\"chat.completion\",\"created\":0,"
        "\"model\":\"%s\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
        "\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
        "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu,"
        "\"prompt_tokens_details\":{\"cached_tokens\":%zu}}}",
        escaped_model, escaped_text, usage.prompt_tokens, usage.completion_tokens,
        usage.prompt_tokens + usage.completion_tokens, usage.cached_tokens);
    free(escaped_text);
    free(escaped_model);
    *out_status = 200;
    *out_body = buf;
}

/* ─── POST /v1/embeddings ────────────────────────────────────────────── */

static void handle_embeddings(OcOpenaiState *st, const OcHttpRequest *req,
                              int *out_status, const char **out_body)
{
    if (!st->model_loaded) {
        *out_body = oc_openai_error_json("no model loaded", "server_error");
        *out_status = 503;
        return;
    }
    if (st->muse != NULL) {
        /* The Muse CUDA engine has no hidden-state export, and the CPU
         * session would need a second copy of the weights. Say so instead of
         * falling into the generic session path. */
        *out_body = oc_openai_error_json(
            "embeddings are not supported by the Muse CUDA engine",
            "invalid_request_error");
        *out_status = 400;
        return;
    }
    char input[8192];
    if (!find_json_string_field(req->body, "input", input, sizeof(input))) {
        *out_body = oc_openai_error_json("missing 'input' field", "invalid_request_error");
        *out_status = 400;
        return;
    }

    uint32_t *ids = NULL;
    size_t n_ids = 0;
    OcSpecialTokenPolicy pol = st->tokenizer->has_add_bos_token && st->tokenizer->add_bos_token
        ? OC_TOK_ADD_BOS : OC_TOK_DEFAULT;
    OcError e = oc_tokenizer_encode(st->tokenizer, input, pol, &ids, &n_ids);
    if (e != OC_OK || n_ids == 0) {
        free(ids);
        *out_body = oc_openai_error_json("tokenization failed", "server_error");
        *out_status = 500;
        return;
    }

    pthread_mutex_lock(&g_generation_mutex);
    OcLlamaSession sess;
    e = openai_session_init(st, &sess);
    if (e != OC_OK) {
        pthread_mutex_unlock(&g_generation_mutex);
        free(ids);
        *out_body = oc_openai_error_json("session init failed", "server_error");
        *out_status = 500;
        return;
    }

    e = oc_llama_prefill(&sess, ids, n_ids, openai_prefill_chunk(st), NULL);
    if (e != OC_OK) {
        oc_llama_session_free(&sess);
        pthread_mutex_unlock(&g_generation_mutex);
        free(ids);
        *out_body = oc_openai_error_json("forward pass failed", "server_error");
        *out_status = 500;
        return;
    }

    uint32_t n_embd = st->model->cfg.n_embd;
    float *embedding = calloc(n_embd, sizeof(float));
    if (!embedding) {
        oc_llama_session_free(&sess); free(ids);
        pthread_mutex_unlock(&g_generation_mutex);
        *out_body = oc_openai_error_json("allocation failed", "server_error");
        *out_status = 500; return;
    }
    for (uint32_t i = 0; i < n_embd; i++)
        embedding[i] = (sess.last_hidden != NULL) ? sess.last_hidden[i] : sess.x[i];
    oc_llama_session_free(&sess);
    pthread_mutex_unlock(&g_generation_mutex);
    free(ids);

    /* L2 normalize. */
    float norm = 0.0f;
    for (uint32_t i = 0; i < n_embd; i++) norm += embedding[i] * embedding[i];
    norm = sqrtf(norm);
    if (norm > 0.0f) {
        float inv = 1.0f / norm;
        for (uint32_t i = 0; i < n_embd; i++) embedding[i] *= inv;
    }

    char *escaped_model = json_escape(st->model_id ? st->model_id : "unknown");
    if (!escaped_model) { free(embedding); *out_status = 500; return; }
    size_t cap = (size_t)n_embd * 16 + strlen(escaped_model) + 512;
    char *buf = malloc(cap);
    if (!buf) { free(embedding); free(escaped_model); *out_status = 500; return; }
    size_t pos = 0;
    pos += snprintf(buf + pos, cap - pos,
        "{\"object\":\"list\",\"data\":[{\"object\":\"embedding\",\"index\":0,\"embedding\":[");
    for (uint32_t i = 0; i < n_embd && pos + 24 < cap; i++) {
        pos += snprintf(buf + pos, cap - pos, "%s%.7f", i > 0 ? "," : "", embedding[i]);
    }
    pos += snprintf(buf + pos, cap - pos,
        "]}],\"model\":\"%s\",\"usage\":{\"prompt_tokens\":%zu,\"total_tokens\":%zu}}",
        escaped_model, n_ids, n_ids);
    free(escaped_model);
    free(embedding);
    *out_status = 200;
    *out_body = buf;
}

/* ─── POST /v1/responses ──────────────────────────────────────────────── */

static void handle_responses(OcOpenaiState *st, const OcHttpRequest *req,
                              int *out_status, const char **out_body)
{
    if (!st->model_loaded) {
        *out_body = oc_openai_error_json("no model loaded", "server_error");
        *out_status = 503;
        return;
    }
    OcPromptText prompt = { 0 };
    if (extract_prompt(req->body, &prompt) == NULL) {
        prompt_text_free(&prompt);
        *out_body = oc_openai_error_json("missing 'input' field", "invalid_request_error");
        *out_status = 400;
        return;
    }
    int max_tokens = find_json_int_field(req->body, "max_output_tokens", 128);
    if (max_tokens == 128)
        max_tokens = find_json_int_field(req->body, "max_tokens", 128);
    double temp = find_json_double_field(req->body, "temperature", 0.0);
    double top_p = find_json_double_field(req->body, "top_p", 0.95);
    char *text = generate_completion(st, prompt.data, 0, max_tokens,
                                     (float)temp, (float)top_p, NULL, NULL, NULL);
    prompt_text_free(&prompt);
    if (!text) {
        *out_body = oc_openai_error_json("generation failed", "server_error");
        *out_status = 500; return;
    }
    char *escaped = json_escape(text);
    char *escaped_model = json_escape(st->model_id ? st->model_id : "unknown");
    free(text);
    if (!escaped || !escaped_model) {
        free(escaped); free(escaped_model); *out_status = 500; return;
    }
    size_t cap = strlen(escaped) + strlen(escaped_model) + 512;
    char *buf = malloc(cap);
    if (!buf) { free(escaped); free(escaped_model); *out_status = 500; return; }
    snprintf(buf, cap,
        "{\"id\":\"resp-oxidize\",\"object\":\"response\",\"created\":0,"
        "\"model\":\"%s\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\","
        "\"content\":[{\"type\":\"output_text\",\"text\":\"%s\"}]}],"
        "\"status\":\"completed\",\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}",
        escaped_model, escaped);
    free(escaped);
    free(escaped_model);
    *out_status = 200;
    *out_body = buf;
}

/* ─── Operational endpoints ─────────────────────────────────────────────── */

/* A 200/503 probe reply. Bodies are always malloc'd — http.c frees them. */
static void handle_probe(bool ready, int *out_status, const char **out_body)
{
    *out_status = ready ? 200 : 503;
    *out_body = strdup(ready ? "{\"status\":\"ok\"}"
                                : "{\"status\":\"not ready\"}");
}

static void handle_metrics(OcOpenaiState *st, int *out_status,
                           const char **out_content_type,
                           const char **out_body)
{
    if (st->mw == NULL) {
        /* No middleware stack means nothing is recording. Say so rather than
         * serving an all-zero scrape, which would look like a healthy but
         * idle server. */
        *out_status = 503;
        *out_body = oc_openai_error_json("metrics not enabled", "server_error");
        return;
    }
    /* Sized for the fixed set of counters plus 8 histogram buckets. */
    char *buf = malloc(4096);
    if (!buf) { *out_status = 500; return; }
    size_t n = oc_metrics_format_prometheus(&st->mw->metrics, buf, 4096);
    if (n == 0) { free(buf); *out_status = 500; return; }
    *out_status = 200;
    /* The version parameter is part of the Prometheus text format contract;
     * scrapers use it to pick a parser. */
    *out_content_type = "text/plain; version=0.0.4; charset=utf-8";
    *out_body = buf;
}

char *oc_openai_openapi_json(void)
{
    static const char spec[] =
    "{\"openapi\":\"3.1.0\","
    "\"info\":{\"title\":\"oxidize-c API\",\"version\":\"" OC_VERSION "\","
    "\"description\":\"OpenAI-compatible endpoints exposed by oxidize-c.\"},"
    "\"servers\":[{\"url\":\"/\"}],"
    "\"paths\":{"
    "\"/healthz\":{\"get\":{\"summary\":\"Health check\","
        "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/livez\":{\"get\":{\"summary\":\"Liveness check\","
        "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/readyz\":{\"get\":{\"summary\":\"Readiness check\","
        "\"responses\":{\"200\":{\"description\":\"Model loaded\"},"
        "\"503\":{\"description\":\"No model loaded\"}}}},"
    "\"/metrics\":{\"get\":{\"summary\":\"Prometheus metrics\","
        "\"responses\":{\"200\":{\"description\":\"Exposition text\"},"
        "\"503\":{\"description\":\"Metrics not enabled\"}}}},"
    "\"/v1/models\":{\"get\":{\"summary\":\"List models\","
        "\"responses\":{\"200\":{\"description\":\"Model list\"}}}},"
    "\"/v1/completions\":{\"post\":{\"summary\":\"Create completion\","
        "\"responses\":{\"200\":{\"description\":\"Completion\"},"
        "\"503\":{\"description\":\"No model loaded\"}}}},"
    "\"/v1/chat/completions\":{\"post\":{\"summary\":\"Create chat completion\","
        "\"responses\":{\"200\":{\"description\":\"Chat completion\"},"
        "\"503\":{\"description\":\"No model loaded\"}}}},"
    "\"/v1/embeddings\":{\"post\":{\"summary\":\"Create embeddings\","
        "\"responses\":{\"200\":{\"description\":\"Embedding vectors\"}}}},"
    "\"/v1/responses\":{\"post\":{\"summary\":\"Create response\","
        "\"responses\":{\"200\":{\"description\":\"Response\"}}}},"
    "\"/v1/mesh/chat/completions\":{\"post\":{"
        "\"summary\":\"Chat completion routed across the mesh cluster\","
        "\"responses\":{\"200\":{\"description\":\"Chat completion\"},"
        "\"503\":{\"description\":\"Mesh not configured\"}}}}"
    "}}";
    return strdup(spec);
}

void oc_openai_handler(const OcHttpRequest *req,
                       int *out_status,
                       const char **out_content_type,
                       const char **out_body,
                       size_t *out_body_len,
                       void *user_data)
{
    OcOpenaiState *st = (OcOpenaiState *)user_data;
    *out_status = 404;
    *out_content_type = "application/json";
    *out_body = NULL;
    *out_body_len = 0;

    /* Pre-handler middleware: auth, then rate limit. A rejection short-circuits
     * the route table but still falls through to the post-handler block below,
     * so 401s and 429s show up in metrics and the audit log. */
    struct timespec t_start;
    (void)clock_gettime(CLOCK_MONOTONIC, &t_start);
    OcRequestContext rctx = {
        .method      = req->method,
        .path        = req->path,
        .auth_header = req->auth_header,
        .client_ip   = req->client_ip,
    };
    int reject = 0;
    if (st->mw != NULL && req->stream_write == NULL) {
        reject = oc_middleware_process_request(st->mw, &rctx);
    }

    if (reject != 0) {
        *out_status = reject;
        *out_body = oc_openai_error_json(
            reject == 401 ? "unauthorized" : "rate limit exceeded",
            reject == 401 ? "authentication_error" : "rate_limit_error");
    } else if (req->method == OC_HTTP_GET &&
               strcmp(req->path, "/healthz") == 0) {
        handle_probe(true, out_status, out_body);
    } else if (req->method == OC_HTTP_GET &&
               strcmp(req->path, "/livez") == 0) {
        handle_probe(true, out_status, out_body);
    } else if (req->method == OC_HTTP_GET &&
               strcmp(req->path, "/readyz") == 0) {
        handle_probe(st->model_loaded, out_status, out_body);
    } else if (req->method == OC_HTTP_GET &&
               strcmp(req->path, "/metrics") == 0) {
        handle_metrics(st, out_status, out_content_type, out_body);
    } else if (req->method == OC_HTTP_GET &&
               strcmp(req->path, "/openapi.json") == 0) {
        *out_status = 200;
        *out_body = oc_openai_openapi_json();
    } else if (req->method == OC_HTTP_GET && strcmp(req->path, "/v1/models") == 0) {
        handle_list_models(st, out_status, out_body);
    } else if (req->method == OC_HTTP_POST &&
               strcmp(req->path, "/v1/completions") == 0) {
        handle_completion(st, req, out_status, out_body);
    } else if (req->method == OC_HTTP_POST &&
               strcmp(req->path, "/v1/chat/completions") == 0) {
        handle_chat_completion(st, req, out_status, out_body);
    } else if (req->method == OC_HTTP_POST &&
               strcmp(req->path, "/v1/embeddings") == 0) {
        handle_embeddings(st, req, out_status, out_body);
    } else if (req->method == OC_HTTP_POST &&
               strcmp(req->path, "/v1/responses") == 0) {
        handle_responses(st, req, out_status, out_body);
    } else {
        *out_body = oc_openai_error_json("not found", "invalid_request_error");
        *out_status = 404;
    }

    if (*out_status == 200 && req->method == OC_HTTP_POST &&
        oc_http_json_bool_field(req->body, "stream", false) &&
        (strcmp(req->path, "/v1/completions") == 0 ||
         strcmp(req->path, "/v1/chat/completions") == 0))
        *out_content_type = "text/event-stream";

    /* Compute body length if a body was set. */
    if (*out_body != NULL) {
        *out_body_len = strlen(*out_body);
    }

    /* Post-handler middleware: record metrics + audit. Runs for every path
     * including rejections and 404s, so the counters match what the socket
     * actually saw. */
    if (st->mw != NULL) {
        struct timespec t_end;
        (void)clock_gettime(CLOCK_MONOTONIC, &t_end);
        uint64_t ms = (uint64_t)((t_end.tv_sec - t_start.tv_sec) * 1000 +
                                 (t_end.tv_nsec - t_start.tv_nsec) / 1000000);
        OcResponseContext resp = {
            .status           = *out_status,
            .duration_ms      = ms,
            /* Token accounting is owned by the generation path; the handler
             * does not see a count, so this stays 0 until generate_completion
             * reports one. */
            .tokens_generated = 0,
        };
        oc_middleware_process_response(st->mw, &rctx, &resp);
    }
    /* The HTTP server core (http.c) frees the response body after write()
     * when body_len > 0. Handlers always return malloc'd buffers. */
}

/* ─── Muse answer shaping ──────────────────────────────────────────────── */

enum {
    MUSE_ANS_HEADER = 0,  /* before an assistant header            */
    MUSE_ANS_SKIP,        /* private message (to=self/commentary)  */
    MUSE_ANS_TEXT,        /* answer text                           */
};

static const char k_muse_header[] = "<|start|>assistant";
static const char k_muse_message[] = "<|message|>";
static const char k_muse_eom[] = "<|eom|>";
static const char k_muse_eot[] = "<|eot|>";

/* First occurrence of `needle` in p[0..n), or NULL (memmem is GNU-only and
 * this file is POSIX). */
static const char *muse_find(const char *p, size_t n, const char *needle)
{
    size_t ml = strlen(needle);
    if (ml == 0 || n < ml) return NULL;
    for (size_t i = 0; i + ml <= n; i++) {
        if (p[i] == needle[0] && memcmp(p + i, needle, ml) == 0)
            return p + i;
    }
    return NULL;
}

/* Longest marker prefix held back at the end of the buffer, so a marker split
 * across deltas is still recognized. */
static size_t muse_holdback(const char *p, size_t n, const char *marker)
{
    size_t ml = strlen(marker);
    size_t max = n < ml - 1 ? n : ml - 1;
    for (size_t k = max; k > 0; k--) {
        if (memcmp(p + n - k, marker, k) == 0) return k;
    }
    return 0;
}

static bool muse_carry_append(OcMuseAnswerStream *s, const char *delta, size_t n)
{
    if (s->carry_len + n + 1 > s->carry_cap) {
        size_t want = s->carry_cap ? s->carry_cap : 128;
        while (want < s->carry_len + n + 1) want *= 2;
        char *grown = realloc(s->carry, want);
        if (grown == NULL) return false;
        s->carry = grown;
        s->carry_cap = want;
    }
    memcpy(s->carry + s->carry_len, delta, n);
    s->carry_len += n;
    s->carry[s->carry_len] = '\0';
    return true;
}

static void muse_carry_drop(OcMuseAnswerStream *s, size_t n)
{
    if (n >= s->carry_len) { s->carry_len = 0; return; }
    memmove(s->carry, s->carry + n, s->carry_len - n);
    s->carry_len -= n;
}

static bool muse_emit_text(OcMuseEmitFn emit, void *user, char *text, size_t n)
{
    if (emit == NULL || n == 0) return true;
    /* carry has a spare byte. Temporarily terminate the emitted prefix. */
    char saved = text[n];
    text[n] = '\0';
    bool more = emit(text, user);
    text[n] = saved;
    return more;
}

/* Consume as much of the carried text as is unambiguous. */
static bool muse_answer_consume(OcMuseAnswerStream *s, OcMuseEmitFn emit, void *user)
{
    for (;;) {
        if (s->done) { s->carry_len = 0; return true; }
        char *p = s->carry;
        size_t n = s->carry_len;
        if (s->state == MUSE_ANS_TEXT) {
            const char *end = muse_find(p, n, k_muse_eot);
            /* Emit the answer as soon as it arrives; only a possible partial
             * <|eot|> is held back. */
            size_t emit_n = end ? (size_t)(end - p)
                                : n - muse_holdback(p, n, k_muse_eot);
            bool more = muse_emit_text(emit, user, p, emit_n);
            muse_carry_drop(s, emit_n);
            if (!more) return false;
            if (end) {
                /* Drop through the end marker. */
                muse_carry_drop(s, strlen(k_muse_eot));
                s->done = true;
            }
            return true;
        }
        if (s->state == MUSE_ANS_HEADER) {
            if (s->seeded) {
                /* The prompt already opened the header, so the model
                 * continues it with a recipient instead of repeating it. */
                s->seeded = false;
                s->open_header = true;
            }
            if (s->open_header) {
                /* Recipient text follows the header; the answer starts after
                 * <|message|>. A repeated header is tolerated. */
                const size_t hlen = strlen(k_muse_header);
                if (n >= hlen && memcmp(p, k_muse_header, hlen) == 0) {
                    muse_carry_drop(s, hlen);
                    continue;
                }
                const char *msg = muse_find(p, n, k_muse_message);
                if (msg == NULL) {
                    /* Only an explicit public recipient opens an answer. */
                    if (n <= 64) return true;
                    s->open_header = false;
                    s->state = MUSE_ANS_SKIP;
                    continue;
                }
                size_t hdr_n = (size_t)(msg - p);
                const char *r = p;
                size_t rn = hdr_n;
                while (rn > 0 && (*r == ' ' || *r == '\t')) { r++; rn--; }
                bool to_user = rn == strlen("to=user") &&
                               memcmp(r, "to=user", rn) == 0;
                muse_carry_drop(s, hdr_n + strlen(k_muse_message));
                s->open_header = false;
                s->state = to_user ? MUSE_ANS_TEXT : MUSE_ANS_SKIP;
                continue;
            }
            /* Skip assistant headers for private messages; stop at the first
             * to=user one. Any non-header text before a header is dropped
             * (the model must open with a header). */
            const size_t hlen = strlen(k_muse_header);
            const size_t from = s->scanned > hlen - 1 ? s->scanned - (hlen - 1) : 0;
            const char *h = from < n ? muse_find(p + from, n - from, k_muse_header)
                                     : NULL;
            if (h == NULL) {
                /* Keep the text: if no header ever arrives this is a plain
                 * completion, and flush returns it verbatim. Bounded by the
                 * generated length; the scan resumes where it stopped so the
                 * retained text is not rescanned on every delta. */
                s->scanned = n;
                return true;
            }
            muse_carry_drop(s, (size_t)(h - p) + hlen);
            s->scanned = 0;
            s->open_header = true;
            continue;
        }
        if (s->state == MUSE_ANS_SKIP) {
            const char *eom = muse_find(p, n, k_muse_eom);
            const char *eot = muse_find(p, n, k_muse_eot);
            const char *end = eom && (!eot || eom < eot) ? eom : eot;
            if (end == NULL) {
                size_t keep = muse_holdback(p, n, k_muse_eom);
                size_t keep2 = muse_holdback(p, n, k_muse_eot);
                if (keep2 > keep) keep = keep2;
                muse_carry_drop(s, n - keep);
                return true;
            }
            size_t skip = (size_t)(end - p) +
                strlen(end == eom ? k_muse_eom : k_muse_eot);
            bool turn_end = end == eot;
            muse_carry_drop(s, skip);
            if (turn_end) { s->done = true; return true; }
            s->state = MUSE_ANS_HEADER;
            s->scanned = 0;   /* new data: search it from the start */
            continue;
        }
        return true;
    }
}

void oc_muse_answer_init(OcMuseAnswerStream *s)
{
    if (s == NULL) return;
    memset(s, 0, sizeof(*s));
    s->state = MUSE_ANS_HEADER;
}

void oc_muse_answer_seed(OcMuseAnswerStream *s, const char *prompt)
{
    if (s == NULL || prompt == NULL) return;
    const char *last = NULL;
    for (const char *p = strstr(prompt, k_muse_header); p != NULL;
         p = strstr(p + 1, k_muse_header))
        last = p;
    if (last == NULL) return;
    const char *tail = last + strlen(k_muse_header);
    const char *msg = strstr(tail, k_muse_message);
    if (msg != NULL) {
        /* The prompt already closed a header: answer or skip its message. */
        size_t rn = (size_t)(msg - tail);
        while (rn > 0 && (*tail == ' ' || *tail == '\t')) { tail++; rn--; }
        s->state = rn == strlen("to=user") && memcmp(tail, "to=user", rn) == 0
            ? MUSE_ANS_TEXT : MUSE_ANS_SKIP;
        return;
    }
    if (*tail == '\0') {
        s->seeded = true;
        return;
    }
    /* A partial recipient: let the parser finish it with the next deltas. */
    if (muse_carry_append(s, tail, strlen(tail))) s->open_header = true;
}

bool oc_muse_answer_feed(OcMuseAnswerStream *s, const char *delta, size_t n,
                         OcMuseEmitFn emit, void *user)
{
    if (s == NULL || (delta == NULL && n > 0)) return false;
    if (s->done) return true;
    if (!muse_carry_append(s, delta, n)) return false;
    return muse_answer_consume(s, emit, user);
}

bool oc_muse_answer_flush(OcMuseAnswerStream *s, OcMuseEmitFn emit, void *user)
{
    if (s == NULL) return false;
    if (s->done) return true;
    if (s->state == MUSE_ANS_TEXT) {
        /* Generation stopped (max_tokens): a trailing fragment of <|eot|> is
         * a truncated marker, not answer text, so only the rest is emitted. */
        size_t emit_n = s->carry_len - muse_holdback(s->carry, s->carry_len,
                                                    k_muse_eot);
        bool more = muse_emit_text(emit, user, s->carry, emit_n);
        s->carry_len = 0;
        s->done = true;
        return more;
    }
    if (s->state == MUSE_ANS_HEADER && s->open_header) {
        /* The turn was cut before <|message|>: there is no answer text yet,
         * and the recipient line must not leak. */
        s->carry_len = 0;
        s->done = true;
        return true;
    }
    if (s->state == MUSE_ANS_HEADER && s->carry_len > 0) {
        /* No assistant header at all: plain text (a completion-style prompt).
         * Return it verbatim rather than swallowing the whole answer. */
        bool more = muse_emit_text(emit, user, s->carry, s->carry_len);
        s->carry_len = 0;
        s->done = true;
        return more;
    }
    /* A private message was cut off mid-turn (max_tokens): keep the text the
     * model spent on reasoning out of the answer, as the reference parser
     * does, and emit nothing. */
    s->carry_len = 0;
    s->done = true;
    return true;
}

void oc_muse_answer_free(OcMuseAnswerStream *s)
{
    if (s == NULL) return;
    free(s->carry);
    memset(s, 0, sizeof(*s));
}

void oc_openai_attach_http(OcHttpServer *srv, OcOpenaiState *st)
{
    if (srv == NULL) return;
    oc_http_server_set_stream_authorizer(srv, oc_openai_stream_authorize);
    if (st == NULL || st->mw == NULL) return;
    char cors[384];
    if (oc_middleware_cors_headers(st->mw, cors, sizeof(cors)) > 0)
        oc_http_server_set_extra_headers(srv, cors);
}
