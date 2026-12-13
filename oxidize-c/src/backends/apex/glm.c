#define _POSIX_C_SOURCE 200809L
/* Single-session GLM-5.3-Flash. A single HTTP worker owns the mutable model
 * state. Binding only to loopback keeps remote access behind an SSH tunnel. */
#include "glm.h"
#include "ops.h"
#include "oxidize/gguf.h"
#include "oxidize/http.h"
#include "oxidize/json.h"
#include "oxidize/tokenizer.h"
#include "oxidize/util/mmap.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>

typedef struct {
    OcTokenizer tok;
    OcGlm *model;
    uint32_t ctx;
} Session;

typedef struct {
    Session *s;
    uint32_t *ids;
    size_t n;
} Prompt;

/* Never let arbitrary user text introduce role or tool markers. */
static bool append(Prompt *p, const char *text, OcSpecialTokenPolicy policy)
{
    uint32_t *ids = NULL;
    size_t n = 0;
    if (!*text) return true;
    if (oc_tokenizer_encode(&p->s->tok, text, policy, &ids, &n) != OC_OK) return false;
    bool fits = n <= p->s->ctx - p->n;
    if (fits && n) {
        memcpy(p->ids + p->n, ids, n * sizeof(*ids));
        p->n += n;
    }
    free(ids);
    return fits;
}

static bool render(Prompt *p, const OcJson *messages, bool think)
{
    if (!messages || messages->type != OC_JSON_ARRAY || !messages->count ||
        !append(p, "[gMASK]<sop><|system|>Reasoning Effort: Low", OC_TOK_DEFAULT))
        return false;
    for (const OcJson *m = messages->child; m; m = m->next) {
        const OcJson *role = oc_json_get(m, "role"), *body = oc_json_get(m, "content");
        if (!role || role->type != OC_JSON_STRING || !body || body->type != OC_JSON_STRING)
            return false;
        const char *prefix = NULL;
        if (!strcmp(role->string, "user")) prefix = "<|user|>";
        if (!strcmp(role->string, "system")) prefix = "<|system|>";
        if (!strcmp(role->string, "assistant")) prefix = "<|assistant|><think></think>";
        if (!prefix || !append(p, prefix, OC_TOK_DEFAULT) ||
            !append(p, body->string, OC_TOK_DISALLOW_SPECIAL))
            return false;
    }
    return append(p, think ? "<|assistant|><think>" : "<|assistant|><think></think>",
                  OC_TOK_DEFAULT);
}

typedef struct {
    OcStreamingDetokenizer det;
    const OcHttpRequest *req;
    FILE *content, *reason;
    bool thinking;
    time_t created;
} Output;

static void escaped(FILE *f, const char *s, size_t len)
{
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 32)
            fprintf(f, "\\u%04x", c);
        else {
            if (c == '"' || c == '\\') fputc('\\', f);
            fputc(c, f);
        }
    }
}

static bool send_delta(Output *out, const char *text, size_t n, const char *finish)
{
    const OcHttpRequest *r = out->req;
    if (!r->stream_write) {
        FILE *f = out->thinking ? out->reason : out->content;
        escaped(f, text, n);
        return !ferror(f);
    }
    char *data = NULL;
    size_t size = 0;
    FILE *f = open_memstream(&data, &size);
    if (!f) return false;
    fprintf(f,
            "data: {\"id\":\"chatcmpl-%ld\",\"object\":\"chat.completion.chunk\","
            "\"created\":%ld,\"model\":\"glm5-next\",\"choices\":[{\"index\":0,\"delta\":{",
            (long)out->created, (long)out->created);
    if (finish) {
        fprintf(f, "},\"finish_reason\":\"%s\"}]}\n\ndata: [DONE]\n\n", finish);
    } else {
        fprintf(f, "\"%s\":\"", out->thinking ? "reasoning_content" : "content");
        escaped(f, text, n);
        fputs("\"},\"finish_reason\":null}]}\n\n", f);
    }
    bool ok = fclose(f) == 0 && r->stream_write(r->stream_context, data, size);
    free(data);
    return ok;
}

static bool emit(uint32_t id, void *user)
{
    Output *out = user;
    if (id == 154841 || id == 154842) {
        out->thinking = id == 154841;
        return true;
    }
    const char *delta;
    size_t n;
    return oc_streaming_detok_push(&out->det, id, &delta, &n) == OC_OK &&
           (!n || send_delta(out, delta, n, NULL));
}

static void handle(const OcHttpRequest *r, int *status, const char **type, const char **body,
                   size_t *len, void *user)
{
    Session *s = user;
    *type = "application/json";
    *body = NULL;
    *status = 200;
    if (r->method == OC_HTTP_GET && !strcmp(r->path, "/healthz")) {
        *body = strdup("{\"status\":\"ok\"}");
    } else if (r->method == OC_HTTP_GET && !strcmp(r->path, "/v1/models")) {
        *body =
            strdup("{\"object\":\"list\",\"data\":[{\"id\":\"glm5-next\",\"object\":\"model\"}]}");
    } else if (r->method != OC_HTTP_POST || strcmp(r->path, "/v1/chat/completions")) {
        *status = 404;
        *body = strdup("{\"error\":{\"message\":\"Unknown route\"}}");
    } else {
        OcArena *a = oc_arena_new(4096);
        OcJson *root = NULL;
        Prompt p = {s, calloc(s->ctx, sizeof(uint32_t)), 0};
        uint32_t max = 256;
        Output out = {.req = r, .created = time(NULL)};
        size_t nc = 0, nr = 0;
        char *content = NULL, *reason = NULL;
        *status = 500;
        if (!a || !p.ids) goto done;
        *status = 400;
        if (oc_json_parse(r->body, r->content_length, a, &root) != OC_OK ||
            root->type != OC_JSON_OBJECT)
            goto done;
        const OcJson *limit = oc_json_get(root, "max_tokens");
        const OcJson *stream = oc_json_get(root, "stream");
        const OcJson *temp = oc_json_get(root, "temperature");
        const OcJson *think = oc_json_get(root, "enable_thinking");
        if ((limit && !oc_json_u32(limit, &max)) || !max || max > s->ctx ||
            (temp && (temp->type != OC_JSON_NUMBER || temp->number < 0 || temp->number > 2)) ||
            (think && think->type != OC_JSON_BOOL) || (stream && stream->type != OC_JSON_BOOL))
            goto done;
        out.thinking = think && think->boolean;
        if (!render(&p, oc_json_get(root, "messages"), out.thinking) || max > s->ctx - p.n)
            goto done;

        *status = 500;
        out.content = open_memstream(&content, &nc);
        out.reason = open_memstream(&reason, &nr);
        if (!out.content || !out.reason) goto done;
        oc_streaming_detok_init(&out.det, &s->tok);
        OcGlmStats st;
        OcError e = oc_glm_generate(s->model, p.ids, p.n, max, temp ? (float)temp->number : 0, emit,
                                    &out, &st);
        const char *tail;
        size_t n;
        if (e == OC_OK && (oc_streaming_detok_flush(&out.det, &tail, &n) != OC_OK ||
                           (n && !send_delta(&out, tail, n, NULL))))
            e = OC_ERR_IO;
        oc_streaming_detok_free(&out.det);
        if (e != OC_OK) goto done;
        const char *finish = st.stopped ? "stop" : "length";
        double speed = st.decode_sec > 0 ? (st.generated - 1) / st.decode_sec : 0;
        fprintf(stderr,
                "glm: prompt=%zu first=%.3fs generated=%zu decode=%.2f tok/s "
                "hits=%" PRIu64 " misses=%" PRIu64 "\n",
                p.n, st.prefill_sec, st.generated, speed, st.hits, st.misses);
        if (r->stream_write) {
            if (!send_delta(&out, "", 0, finish)) goto done;
        } else {
            if (fflush(out.content) || fflush(out.reason)) goto done;
            char *json = NULL;
            size_t size = 0;
            FILE *f = open_memstream(&json, &size);
            if (!f) goto done;
            fprintf(f,
                    "{\"id\":\"chatcmpl-%ld\",\"created\":%ld,\"model\":\"glm5-next\","
                    "\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{"
                    "\"role\":\"assistant\",\"content\":\"%s\",\"reasoning_content\":\"%s\"},"
                    "\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%zu,"
                    "\"completion_tokens\":%zu,\"total_tokens\":%zu},\"timings\":{"
                    "\"first_token_s\":%.6f,\"decode_tps\":%.4f,"
                    "\"cache_misses\":%" PRIu64 "}}",
                    (long)out.created, (long)out.created, content, reason, finish, p.n,
                    st.generated, p.n + st.generated, st.prefill_sec, speed, st.misses);
            if (fclose(f)) {
                free(json);
                goto done;
            }
            *body = json;
        }
        *status = 200;
    done:
        if (out.content) fclose(out.content);
        if (out.reason) fclose(out.reason);
        free(content);
        free(reason);
        free(p.ids);
        oc_arena_free(a);
        if (*status != 200) {
            const char *msg = *status == 400 ? "Invalid text chat or context limit exceeded"
                                             : "GLM generation failed";
            char json[192];
            snprintf(json, sizeof(json), "%s{\"error\":{\"message\":\"%s\"}}%s",
                     r->stream_write ? "data: " : "", msg,
                     r->stream_write ? "\n\ndata: [DONE]\n\n" : "");
            /* The HTTP worker sends SSE headers before invoking the handler. */
            if (r->stream_write)
                r->stream_write(r->stream_context, json, strlen(json));
            else
                *body = strdup(json);
        }
    }
    *len = *body ? strlen(*body) : 0;
}

static bool positive(const char *arg, uint32_t max, uint32_t *out)
{
    char *end;
    errno = 0;
    unsigned long n = strtoul(arg, &end, 10);
    if (errno || *end || !n || n > max) return false;
    *out = (uint32_t)n;
    return true;
}

int oc_glm_main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        puts("Apex Flash text chat on 127.0.0.1\n"
             "  glm --model HF_DIR|MODEL.gguf [--ctx 32768] [--port 8080] [--inspect]\n"
             "HF_DIR must contain Cantina's 62 SafeTensors shards and tokenizer.json.\n"
             "The compact layout uses IQ2_XXS gate/up and Q2_K down experts.\n"
             "--inspect checks tensor layouts and tokenizer data without starting a server.");
        return 0;
    }
    const char *path = NULL;
    bool inspect = false;
    Session s = {.ctx = 32768};
    uint32_t port = 8080;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--inspect")) {
            inspect = true;
            continue;
        }
        if (i + 1 >= argc) goto usage;
        const char *arg = argv[i++];
        if (!strcmp(arg, "--model"))
            path = argv[i];
        else if (!strcmp(arg, "--ctx") && positive(argv[i], MAX_CTX, &s.ctx))
            continue;
        else if (!strcmp(arg, "--port") && positive(argv[i], 65535, &port))
            continue;
        else
            goto usage;
    }
    if (!path) goto usage;
    OcGgufMmappedFile map = {0};
    ApexHf *hf = NULL;
    struct stat fs;
    OcError e;
    if (stat(path, &fs) == 0 && S_ISDIR(fs.st_mode)) {
        e = apex_hf_open(path, inspect, &hf);
        if (e == OC_OK) e = apex_tokenizer(path, &s.tok);
    } else {
        e = oc_gguf_map_open_flags(path, OC_MMAP_F_NORMAL_ADVICE, &map);
        const char *arch = NULL;
        size_t len = 0;
        if (e == OC_OK &&
            (!oc_gguf_metadata_get_str(&map.unified, "general.architecture", &arch, &len) ||
             len != 9 || memcmp(arch, "glm5-next", 9)))
            e = OC_ERR_MODEL;
        if (e == OC_OK) e = oc_tokenizer_load_from_gguf(&map.unified, &s.tok);
    }
    if (e == OC_OK) e = oc_glm_open(&map, hf, s.ctx, inspect, &s.model);
    if (e == OC_OK && !inspect) {
        OcHttpServer server;
        e = oc_http_server_start("127.0.0.1", (uint16_t)port, 1, handle, &s, &server);
        if (e == OC_OK) {
            fprintf(stderr, "glm: ready at http://127.0.0.1:%u/v1\n", port);
            e = oc_http_server_join(&server);
        }
    }
    oc_glm_close(s.model);
    oc_tokenizer_free(&s.tok);
    oc_gguf_map_free(&map);
    apex_hf_close(hf);
    if (e != OC_OK) fprintf(stderr, "glm: %s\n", oc_error_msg(e));
    return e == OC_OK ? 0 : 1;
usage:
    fprintf(stderr, "usage: oxidize-c glm --model MODEL.gguf|HF_DIR [--inspect] "
                    "[--ctx 32768] [--port 8080]\n");
    return 2;
}
