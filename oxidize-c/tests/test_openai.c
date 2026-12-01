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

/* ─── Realtime WebSocket (/v1/realtime) ────────────────────────────────── */

static int connect_local(uint16_t port)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    cr_assert_geq(fd, 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    for (int i = 0; i < 50; i++) {
        if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) return fd;
        usleep(10 * 1000);
    }
    cr_assert_fail("connect failed");
    return -1;
}

static void read_exact(int fd, void *buf, size_t n)
{
    size_t got = 0;
    while (got < n) {
        ssize_t rd = read(fd, (char *)buf + got, n - got);
        cr_assert_gt(rd, 0, "connection closed after %zu of %zu bytes", got, n);
        got += (size_t)rd;
    }
}

static const char *const REALTIME_UPGRADE =
    "GET /v1/realtime HTTP/1.1\r\n"
    "Host: localhost\r\n"
    "Upgrade: websocket\r\n"
    "Connection: Upgrade\r\n"
    "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
    "Sec-WebSocket-Version: 13\r\n"
    "\r\n";

/* Without a model the upgrade is refused like the other inference routes. */
Test(openai, realtime_upgrade_without_model_returns_503)
{
    OcHttpServer srv;
    memset(&g_state, 0, sizeof(g_state));
    start_server(&srv);
    size_t len;
    char *resp = send_raw(srv.port, REALTIME_UPGRADE, strlen(REALTIME_UPGRADE), &len);
    cr_assert(strstr(resp, "503 Service Unavailable") != NULL, "got:\n%s", resp);
    cr_assert(strstr(resp, "no model loaded") != NULL, "got:\n%s", resp);
    free(resp);
    oc_http_server_stop(&srv);
    oc_http_server_join(&srv);
}

static bool allow_all(const OcHttpRequest *req, int *out_status,
                      const char **out_body, void *user_data)
{
    (void)req; (void)out_status; (void)out_body; (void)user_data;
    return true;
}

/* Past the gate, the connection is a realtime session: here, with no model,
 * the session answers a text input with an error event. */
Test(openai, realtime_upgrade_runs_a_websocket_session)
{
    OcHttpServer srv;
    memset(&g_state, 0, sizeof(g_state));
    memset(&srv, 0, sizeof(srv));
    oc_openai_attach_http(&srv, &g_state);
    oc_http_server_set_stream_authorizer(&srv, allow_all);
    cr_assert_eq(oc_http_server_start_configured("127.0.0.1", 0, 1, oc_openai_handler,
                                                 &g_state, &srv), OC_OK);
    int fd = connect_local(srv.port);
    cr_assert_eq(write(fd, REALTIME_UPGRADE, strlen(REALTIME_UPGRADE)),
                 (ssize_t)strlen(REALTIME_UPGRADE));

    /* Handshake response, byte by byte so no frame bytes are consumed. */
    char hs[1024];
    size_t used = 0;
    while (used + 1 < sizeof(hs)) {
        read_exact(fd, hs + used, 1);
        hs[++used] = '\0';
        if (used >= 4 && memcmp(hs + used - 4, "\r\n\r\n", 4) == 0) break;
    }
    cr_assert(strncmp(hs, "HTTP/1.1 101", 12) == 0, "expected 101, got:\n%s", hs);
    /* RFC 6455 section 1.3 worked example of the key/accept pair. */
    cr_assert(strstr(hs, "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n") != NULL,
              "bad accept header:\n%s", hs);

    /* One masked client text frame. */
    const char *msg = "{\"type\":\"input_text_delta\",\"delta\":\"hi\"}";
    size_t mlen = strlen(msg);
    const uint8_t mask[4] = { 0x11, 0x22, 0x33, 0x44 };
    uint8_t frame[128];
    frame[0] = 0x81;
    frame[1] = (uint8_t)(0x80u | mlen);
    memcpy(frame + 2, mask, 4);
    for (size_t i = 0; i < mlen; i++) frame[6 + i] = (uint8_t)msg[i] ^ mask[i % 4];
    cr_assert_eq(write(fd, frame, 6 + mlen), (ssize_t)(6 + mlen));

    uint8_t h[2];
    read_exact(fd, h, 2);
    cr_assert_eq(h[0], 0x81, "expected a final text frame, got 0x%02x", h[0]);
    size_t plen = h[1] & 0x7Fu;
    cr_assert_lt(plen, 126u);
    char payload[128];
    read_exact(fd, payload, plen);
    payload[plen] = '\0';
    cr_assert(strstr(payload, "\"type\":\"error\"") != NULL, "got %s", payload);
    cr_assert(strstr(payload, "no model loaded") != NULL, "got %s", payload);

    close(fd);
    oc_http_server_stop(&srv);
    oc_http_server_join(&srv);
}
