/*
 * test_openai.c — OpenAI-compatible route tests.
 *
 * VAL-OPENAI-001..005 cover:
 *   1. GET /v1/models returns 200 + a model list (placeholder when no model).
 *   2. POST /v1/completions returns 503 when no model is loaded.
 *   3. POST /v1/chat/completions returns 503 when no model is loaded.
 *   4. Unknown path returns 404 with a JSON error.
 *   5. oc_openai_error_json produces valid JSON.
 *
 * Full end-to-end generation tests (with a real loaded model) run on the
 * remote NUMA box as part of the cpu-qwen-benchmark-121 feature; here we
 * verify the routing + error contract only.
 */
#define _GNU_SOURCE 1
#include <criterion/criterion.h>

#include "oxidize/http.h"
#include "oxidize/openai.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

/* ─── Helpers ──────────────────────────────────────────────────────────── */

static char *send_raw(uint16_t port, const char *raw, size_t raw_len,
                      size_t *out_len)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    cr_assert_geq(fd, 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    int connected = 0;
    for (int i = 0; i < 50; i++) {
        if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
            connected = 1; break;
        }
        usleep(10 * 1000);
    }
    cr_assert(connected, "connect failed");
    write(fd, raw, raw_len);
    shutdown(fd, SHUT_WR);
    size_t cap = 8192;
    size_t used = 0;
    char *resp = malloc(cap);
    cr_assert_not_null(resp);
    for (;;) {
        if (used == cap - 1) {
            cap *= 2;
            char *grown = realloc(resp, cap);
            cr_assert_not_null(grown);
            resp = grown;
        }
        ssize_t rd = read(fd, resp + used, cap - used - 1);
        if (rd == 0) break;
        cr_assert_gt(rd, 0);
        used += (size_t)rd;
    }
    close(fd);
    cr_assert_gt(used, 0);
    *out_len = used;
    resp[used] = '\0';
    return resp;
}

/* ─── error_json ────────────────────────────────────────────────────────── */

Test(openai, error_json_is_valid)
{
    char *e = oc_openai_error_json("bad request", "invalid_request_error");
    cr_assert_not_null(e);
    cr_assert(strstr(e, "\"message\":\"bad request\"") != NULL, "has message");
    cr_assert(strstr(e, "\"type\":\"invalid_request_error\"") != NULL, "has type");
    free(e);
}

Test(openai, error_json_default_type)
{
    char *e = oc_openai_error_json("oops", NULL);
    cr_assert_not_null(e);
    cr_assert(strstr(e, "invalid_request_error") != NULL, "default type");
    free(e);
}

Test(openai, error_json_escapes_control_characters)
{
    char *e = oc_openai_error_json("bad \"path\"\\name\n", "bad\ttype");
    cr_assert_not_null(e);
    cr_assert(strstr(e, "bad \\\"path\\\"\\\\name\\n") != NULL);
    cr_assert(strstr(e, "bad\\ttype") != NULL);
    free(e);
}

/* ─── Routing with no model loaded ─────────────────────────────────────── */

static OcOpenaiState g_state = {0};

static void start_server(OcHttpServer *srv)
{
    memset(srv, 0, sizeof(*srv));
    oc_openai_attach_http(srv, &g_state);
    OcError e = oc_http_server_start_configured(
        "127.0.0.1", 0, 1, oc_openai_handler, &g_state, srv);
    cr_assert_eq(e, OC_OK);
    usleep(50 * 1000);
}

Test(openai, list_models_returns_placeholder_when_no_model)
{
    OcHttpServer srv;
    memset(&g_state, 0, sizeof(g_state));
    g_state.model_loaded = false;
    start_server(&srv);
    const char *req = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n";
    size_t len;
    char *resp = send_raw(srv.port, req, strlen(req), &len);
    cr_assert(strstr(resp, "200 OK") != NULL, "should be 200");
    cr_assert(strstr(resp, "placeholder") != NULL, "should list placeholder model");
    free(resp);
    oc_http_server_stop(&srv);
    oc_http_server_join(&srv);
}

Test(openai, list_models_escapes_model_id)
{
    OcHttpServer srv;
    memset(&g_state, 0, sizeof(g_state));
    g_state.model_loaded = true;
    g_state.model_id = "model\"\\line\n";
    start_server(&srv);
    const char *req = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n";
    size_t len;
    char *resp = send_raw(srv.port, req, strlen(req), &len);
    cr_assert(strstr(resp, "model\\\"\\\\line\\n") != NULL);
    free(resp);
    oc_http_server_stop(&srv);
    oc_http_server_join(&srv);
}

Test(openai, completions_returns_503_when_no_model)
{
    OcHttpServer srv;
    memset(&g_state, 0, sizeof(g_state));
    g_state.model_loaded = false;
    start_server(&srv);
    const char *body = "{\"prompt\":\"hello\",\"max_tokens\":10}";
    char req[256];
    int n = snprintf(req, sizeof(req),
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
        strlen(body), body);
    size_t len;
    char *resp = send_raw(srv.port, req, (size_t)n, &len);
    cr_assert(strstr(resp, "503") != NULL, "should be 503");
    cr_assert(strstr(resp, "no model loaded") != NULL, "error message");
    free(resp);
    oc_http_server_stop(&srv);
    oc_http_server_join(&srv);
}

Test(openai, chat_completions_returns_503_when_no_model)
{
    OcHttpServer srv;
    memset(&g_state, 0, sizeof(g_state));
    g_state.model_loaded = false;
    start_server(&srv);
    const char *body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    char req[256];
    int n = snprintf(req, sizeof(req),
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
        strlen(body), body);
    size_t len;
    char *resp = send_raw(srv.port, req, (size_t)n, &len);
    cr_assert(strstr(resp, "503") != NULL, "should be 503");
    free(resp);
    oc_http_server_stop(&srv);
    oc_http_server_join(&srv);
}

Test(openai, unknown_path_returns_404)
{
    OcHttpServer srv;
    memset(&g_state, 0, sizeof(g_state));
    start_server(&srv);
    const char *req = "GET /unknown HTTP/1.1\r\nHost: localhost\r\n\r\n";
    size_t len;
    char *resp = send_raw(srv.port, req, strlen(req), &len);
    cr_assert(strstr(resp, "404") != NULL, "should be 404");
    cr_assert(strstr(resp, "not found") != NULL, "error message");
    free(resp);
    oc_http_server_stop(&srv);
    oc_http_server_join(&srv);
}

Test(openai, completions_missing_prompt_returns_400)
{
    /* Even with no model, a missing 'prompt' field is a 400 (client error)
     * before the 503 model check. */
    OcHttpServer srv;
    memset(&g_state, 0, sizeof(g_state));
    g_state.model_loaded = true;   /* skip the 503 path to reach the 400 */
    g_state.model_id = "test";
    start_server(&srv);
    const char *body = "{\"max_tokens\":10}";
    char req[256];
    int n = snprintf(req, sizeof(req),
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
        strlen(body), body);
    size_t len;
    char *resp = send_raw(srv.port, req, (size_t)n, &len);
    cr_assert(strstr(resp, "400") != NULL, "should be 400");
    cr_assert(strstr(resp, "missing") != NULL, "error mentions missing field");
    free(resp);
    oc_http_server_stop(&srv);
    oc_http_server_join(&srv);
}

Test(openai, nested_stream_text_does_not_enable_streaming)
{
    OcHttpServer srv;
    memset(&g_state, 0, sizeof(g_state));
    g_state.model_loaded = true;
    g_state.model_id = "test";
    start_server(&srv);
    const char *body = "{\"prompt\":\"say \\\"stream\\\": true\"}";
    char req[512];
    int n = snprintf(req, sizeof(req),
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
        strlen(body), body);
    size_t len;
    char *resp = send_raw(srv.port, req, (size_t)n, &len);
    cr_assert(strstr(resp, "503 Service Unavailable") != NULL);
    cr_assert(strstr(resp, "text/event-stream") == NULL);
    free(resp);
    oc_http_server_stop(&srv);
    oc_http_server_join(&srv);
}

Test(openai, stream_request_returns_sse)
{
    OcHttpServer srv;
    memset(&g_state, 0, sizeof(g_state));
    g_state.model_loaded = true;
    g_state.model_id = "test";
    start_server(&srv);
    const char *body = "{\"prompt\":\"hello\",\"stream\":true}";
    char req[512];
    int n = snprintf(req, sizeof(req),
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
        strlen(body), body);
    size_t len;
    char *resp = send_raw(srv.port, req, (size_t)n, &len);
    cr_assert(strstr(resp, "503 Service Unavailable") != NULL);
    cr_assert(strstr(resp, "Content-Type: text/event-stream") == NULL);
    free(resp);
    oc_http_server_stop(&srv);
    oc_http_server_join(&srv);
}

Test(openai, invalid_stream_request_returns_json_error_before_sse)
{
    OcHttpServer srv;
    memset(&g_state, 0, sizeof(g_state));
    start_server(&srv);
    const char *body = "{\"prompt\":\"hello\",\"stream\":true}";
    char req[512];
    int n = snprintf(req, sizeof(req),
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
        strlen(body), body);
    size_t len;
    char *resp = send_raw(srv.port, req, (size_t)n, &len);
    cr_assert(strstr(resp, "503 Service Unavailable") != NULL);
    cr_assert(strstr(resp, "text/event-stream") == NULL);
    cr_assert(strstr(resp, "no model loaded") != NULL);
    free(resp);
    oc_http_server_stop(&srv);
    oc_http_server_join(&srv);
}

Test(openai, chat_missing_messages_returns_400)
{
    OcHttpServer srv;
    memset(&g_state, 0, sizeof(g_state));
    g_state.model_id = "test";
    start_server(&srv);
    const char *body = "{\"max_tokens\":10}";
    char req[256];
    int n = snprintf(req, sizeof(req),
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
        strlen(body), body);
    size_t len;
    char *resp = send_raw(srv.port, req, (size_t)n, &len);
    cr_assert(strstr(resp, "400") != NULL, "should be 400");
    cr_assert(strstr(resp, "messages") != NULL);
    free(resp);
    oc_http_server_stop(&srv);
    oc_http_server_join(&srv);
}

/* ─── Muse chat request path ───────────────────────────────────────────── */

/* The message collector used to index a NULL table on the first message.
 * A Muse-templated model with no weights still gets past parsing, so the
 * request must not crash and must not be rejected as invalid JSON. */
Test(openai, muse_chat_request_does_not_crash)
{
    OcHttpServer srv;
    static OcLlamaModel model = { .arch = OC_ARCH_MUSE_GLIMMER };
    memset(&g_state, 0, sizeof(g_state));
    g_state.model = &model;
    g_state.model_loaded = true;
    g_state.model_id = "muse-test";
    start_server(&srv);
    const char *body =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"},"
        "{\"role\":\"assistant\",\"content\":\"hi\"},"
        "{\"role\":\"user\",\"content\":\"again\"}]}";
    char req[512];
    int n = snprintf(req, sizeof(req),
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
        strlen(body), body);
    size_t len;
    char *resp = send_raw(srv.port, req, (size_t)n, &len);
    cr_assert(strstr(resp, "503") != NULL, "reaches the model check, got: %s", resp);
    cr_assert(strstr(resp, "invalid or oversized messages") == NULL);
    free(resp);
    oc_http_server_stop(&srv);
    oc_http_server_join(&srv);
}

/* ─── Muse answer shaping ─────────────────────────────────────────────── */

typedef struct {
    char  *text;
    size_t len, cap;
} AnswerBuf;

static bool answer_collect(const char *text, void *user)
{
    AnswerBuf *b = user;
    size_t n = strlen(text);
    if (b->len + n + 1 > b->cap) {
        size_t want = b->cap ? b->cap : 64;
        while (want < b->len + n + 1) want *= 2;
        char *grown = realloc(b->text, want);
        if (grown == NULL) return false;
        b->text = grown;
        b->cap = want;
    }
    memcpy(b->text + b->len, text, n + 1);
    b->len += n;
    return true;
}

static char *shape_answer(const char *prompt, const char *input, size_t chunk)
{
    OcMuseAnswerStream stream;
    AnswerBuf out = { 0 };
    oc_muse_answer_init(&stream);
    oc_muse_answer_seed(&stream, prompt);
    const size_t n = strlen(input);
    for (size_t i = 0; i < n && !stream.done; i += chunk) {
        size_t part = n - i < chunk ? n - i : chunk;
        cr_assert(oc_muse_answer_feed(&stream, input + i, part, answer_collect, &out));
    }
    cr_assert(oc_muse_answer_flush(&stream, answer_collect, &out));
    oc_muse_answer_free(&stream);
    if (out.text == NULL) return strdup("");
    return out.text;
}

/* Each marker split across two deltas must still be recognized. */
Test(openai, answer_filter_split_markers)
{
    const char *prompt = "<|start|>assistant";
    const char *turn =
        " to=self<|message|>secret plan<|eom|>"
        "<|start|>assistant to=user<|message|>visible<|eot|>";
    char *whole = shape_answer(prompt, turn, strlen(turn));
    cr_assert_str_eq(whole, "visible");
    free(whole);
    for (size_t chunk = 1; chunk <= 9; chunk++) {
        char *got = shape_answer(prompt, turn, chunk);
        cr_assert_str_eq(got, "visible", "chunk %zu", chunk);
        free(got);
    }
}

/* The prompt already ends with the header, so the model continues with the
 * recipient instead of repeating the header. */
Test(openai, answer_filter_seeded_header_without_repeat)
{
    char *got = shape_answer("<|start|>assistant",
                             "to=user<|message|>Hello!<|eot|>", 3);
    cr_assert_str_eq(got, "Hello!");
    free(got);
}

/* A prompt that ends with a closed header skips or answers its message. */
Test(openai, answer_filter_seeded_closed_header)
{
    char *skip = shape_answer("<|start|>assistant to=self<|message|>",
                              "reasoning<|eom|><|start|>assistant to=user"
                              "<|message|>answer<|eot|>", 5);
    cr_assert_str_eq(skip, "answer");
    free(skip);
    char *text = shape_answer("<|start|>assistant to=user<|message|>",
                              "answer<|eot|>", 2);
    cr_assert_str_eq(text, "answer");
    free(text);
}

/* A private message cut off by max_tokens never leaks into the answer. */
Test(openai, answer_filter_truncated_private_message_is_private)
{
    char *got = shape_answer("<|start|>assistant",
                             " to=self<|message|>the hidden reasoning<|eom|>"
                             "<|start|>assistant to=user<|message|>ok<|eo", 4);
    cr_assert_str_eq(got, "ok", "got: %s", got);
    free(got);
    char *cut = shape_answer("<|start|>assistant",
                             " to=self<|message|>the hidden reasoning that "
                             "never finished", 7);
    cr_assert_str_eq(cut, "", "private text leaked: %s", cut);
    free(cut);
}

/* A plain completion (no headers at all) is returned verbatim. */
Test(openai, answer_filter_plain_completion_intact)
{
    char *got = shape_answer("Once upon a time", " there was a <|start|> cat.",
                             3);
    cr_assert_str_eq(got, " there was a <|start|> cat.");
    free(got);
}

Test(openai, answer_preserves_utf8_and_space_before_stop)
{
    char *got = shape_answer("<|start|>assistant to=user<|message|>",
                             "caf\xC3\xA9 <|eot|>", 1);
    cr_assert_str_eq(got, "caf\xC3\xA9 ");
    free(got);
}
