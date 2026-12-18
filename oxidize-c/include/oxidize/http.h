/*
 * http.h — minimal dependency-free HTTP/1.1 server.
 *
 * A thread-pooled TCP server that parses HTTP/1.1 requests and dispatches
 * them to a caller-provided handler.
 * Uses only libc + libpthread (no external HTTP library), matching the
 * project's dependency-free convention.
 *
 * Scope: enough to serve the OpenAI-compatible routes (POST JSON, GET
 * /v1/models). NOT a general-purpose HTTP server — no keep-alive pipelining,
 * no chunked transfer-encoding (responses are sent with Content-Length and
 * Connection: close). Sufficient for single-client dev use and the
 * `oxidize run`/`--serve-api` workflow.
 *
 * Thread model: a fixed-size worker pool accepts connections from a listening
 * socket. Each request is handled synchronously in the worker thread. The
 * caller's handler receives the parsed method, path, headers, and body, and
 * writes the response status + JSON body.
 */
#ifndef OXIDIZE_HTTP_H
#define OXIDIZE_HTTP_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdatomic.h>
#include <stdint.h>

#include "oxidize/error.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum supported request size (header + body). Requests larger than this
 * are rejected with 413 Payload Too Large. 16 MiB covers the largest OpenAI
 * request we expect (a long prompt + image). */
#define OC_HTTP_MAX_REQUEST_BYTES (16u * 1024u * 1024u)

/* An upgraded WebSocket whose peer sends nothing for this long is closed,
 * releasing its worker thread. */
#define OC_HTTP_WS_IDLE_TIMEOUT_SEC 300

typedef enum {
    OC_HTTP_GET,
    OC_HTTP_POST,
    OC_HTTP_OPTIONS,
    OC_HTTP_OTHER,
} OcHttpMethod;

typedef bool (*OcHttpStreamWrite)(void *context, const char *data, size_t len);

/* A parsed HTTP request. `body` is NUL-terminated for convenience (the
 * additional NUL is appended beyond content_length). All string fields
 * alias into the request buffer owned by the server (valid for the duration
 * of the handler call only). */
typedef struct OcHttpRequest {
    OcHttpMethod method;
    const char *path;             /* e.g. "/v1/chat/completions"            */
    const char *query;            /* after '?' or NULL                       */
    const char *body;             /* NUL-terminated request body             */
    size_t      content_length;
    /* Authorization header value ("Bearer sk-..."), or NULL when absent.
     * Points into the request buffer — do not retain past the handler. */
    const char *auth_header;
    /* Sec-WebSocket-Key of a GET carrying `Upgrade: websocket` and a
     * Connection header listing the "Upgrade" token, else NULL. Points into
     * the request buffer. */
    const char *ws_key;
    /* Origin and Host header values, or NULL when absent. Point into the
     * request buffer. */
    const char *origin;
    const char *host;
    /* Peer address as a numeric string ("127.0.0.1"), or NULL if it could
     * not be determined. Points at worker-thread stack storage. */
    const char *client_ip;
    OcHttpStreamWrite stream_write;
    void             *stream_context;
} OcHttpRequest;

/* Caller-provided handler. Writes the response status code, Content-Type
 * (defaults to application/json), and JSON body. `body` may be NULL for an
 * empty 204 response. The handler must NOT retain pointers into `req` after
 * returning (the buffer is reused for the next request). */
typedef void (*OcHttpHandler)(const OcHttpRequest *req,
                              int *out_status,
                              const char **out_content_type,
                              const char **out_body,
                              size_t *out_body_len,
                              void *user_data);

typedef bool (*OcHttpStreamAuthorize)(const OcHttpRequest *req,
                                      int *out_status,
                                      const char **out_body,
                                      void *user_data);

/* Serves an upgraded WebSocket connection on `fd`. The server has already
 * sent 101 Switching Protocols; it closes `fd` when the handler returns.
 * Runs on the worker thread for the connection's lifetime, so at most
 * n_threads - 1 sessions (1 when n_threads is 1) run at once and further
 * upgrades get 503; this keeps a worker free for plain HTTP routes. Before
 * the handler runs, `fd` gets a receive timeout of
 * OC_HTTP_WS_IDLE_TIMEOUT_SEC and a 30 s send timeout, so an idle or
 * stalled peer fails its reads/writes and frees the worker.
 *
 * `fd` is plaintext TCP: this server has no TLS support. Anything beyond
 * loopback (bearer tokens, prompts) must go through a TLS-terminating
 * reverse proxy in front of it. */
typedef void (*OcHttpUpgradeHandler)(int fd, const OcHttpRequest *req,
                                     void *user_data);

typedef struct OcHttpServer {
    int          listen_fd;
    uint16_t     port;
    size_t       n_threads;
    pthread_t   *threads;       /* worker pool                            */
    OcHttpHandler handler;
    OcHttpStreamAuthorize stream_authorize;
    OcHttpUpgradeHandler upgrade;
    const char  *upgrade_path;
    void        *user_data;
    char         extra_headers[384];
    _Atomic bool stop;           /* set by oc_http_server_stop              */
    _Atomic size_t active_upgrades; /* WebSocket sessions holding a worker */
    bool         joined;        /* true after oc_http_server_join          */
} OcHttpServer;

/* Start a server bound to `host`:`port` with `n_threads` worker threads.
 * `host` may be NULL (binds to 0.0.0.0) or "127.0.0.1". Returns OC_OK and
 * fills `*out`, or OC_ERR_NETWORK (bind/listen failed), OC_ERR_OOM, or
 * OC_ERR_INVALID_ARG. The server runs until oc_http_server_stop(). */
OcError oc_http_server_start(const char *host, uint16_t port, size_t n_threads,
                             OcHttpHandler handler, void *user_data,
                             OcHttpServer *out);

/* Start while preserving stream_authorize and extra_headers from a
 * caller-zeroed `out`. Use this only after pre-start configuration; the
 * ordinary start entry point accepts an uninitialized output object. */
OcError oc_http_server_start_configured(const char *host, uint16_t port,
                                        size_t n_threads,
                                        OcHttpHandler handler,
                                        void *user_data, OcHttpServer *out);

void oc_http_server_set_stream_authorizer(OcHttpServer *s,
                                          OcHttpStreamAuthorize authorize);

/* Route WebSocket upgrades of GET `path` (a static string) to `upgrade`.
 * Browser requests whose Origin is not loopback or this server's own Host
 * get 403 (see oc_http_origin_allowed); the stream authorizer, when set,
 * then vets the request before the handshake.
 * Configure like the stream authorizer, before
 * oc_http_server_start_configured. */
void oc_http_server_set_upgrade_handler(OcHttpServer *s, const char *path,
                                        OcHttpUpgradeHandler upgrade);

/* Extra response headers (typically CORS). Empty string omits them.
 * Configure a zeroed OcHttpServer, then start with
 * oc_http_server_start_configured. oc_http_server_start memsets `out`
 * and drops extra_headers and stream_authorize. Returns
 * OC_ERR_INVALID_ARG if the block does not fit (no silent truncation). */
OcError oc_http_server_set_extra_headers(OcHttpServer *s, const char *headers);

/* Block until the server stops (or returns immediately if already stopped).
 * Internally joins all worker threads. */
OcError oc_http_server_join(OcHttpServer *s);

/* Signal the server to stop accepting new connections and shut down. Safe
 * to call from any thread. */
OcError oc_http_server_stop(OcHttpServer *s);

/* Build a canonical HTTP/1.1 response string for `status` + `body`. Writes
 * into `buf` (cap bytes); returns the bytes written (0 on overflow). The
 * caller owns `buf`. Used internally by the worker; exposed for tests. */
size_t oc_http_format_response(char *buf, size_t cap,
                               int status, const char *content_type,
                               const char *body, size_t body_len,
                               const char *extra_headers);

/* Read a boolean at the top level of a JSON object. Keys inside strings or
 * nested values are ignored. Returns `def` when the key is absent or is not
 * a JSON boolean. */
bool oc_http_json_bool_field(const char *json, const char *key, bool def);

/* WebSocket Origin policy. True when `origin` is NULL (non-browser client),
 * an http(s) origin on a loopback host (localhost, 127.x, [::1]), or the
 * same authority as the request's `host` header. False otherwise, including
 * the opaque "null" origin. Exposed for tests. */
bool oc_http_origin_allowed(const char *origin, const char *host);

/* Human-readable status line for a code ("200 OK", "404 Not Found", ...). */
const char *oc_http_status_line(int status);

#ifdef __cplusplus
}
#endif

#endif /* OXIDIZE_HTTP_H */
