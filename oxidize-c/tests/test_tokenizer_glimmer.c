/* test_tokenizer_glimmer.c — Muse-Glimmer (Llama-4 style) tokenizer path.
 *
 * A tiny synthetic GGUF (byte vocab + a few merges + Llama-4 special tokens
 * and `tokenizer.ggml.pre = "llama4"`) is built in memory. It checks that:
 *   - "llama4" selects the GPT-4o / o200k pre-tokenizer (same as llama.cpp),
 *   - the Glimmer chat template is detected and rendered like the official
 *     Jinja template (system header, <|start|>/<|message|>/<|eot|> turns,
 *     `to=user` assistant header, escaping, `<|start|>assistant` generation
 *     prompt),
 *   - <|eot|> is EOG but <|eom|> is not,
 *   - decode(id) returns the token's raw bytes. */

#include <criterion/criterion.h>

#include "oxidize/error.h"
#include "oxidize/gguf.h"
#include "oxidize/tokenizer.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ─── In-memory GGUF builder ───────────────────────────────────────────── */

typedef struct {
    uint8_t *p;
    size_t   n;
    size_t   cap;
} Buf;

static void put(Buf *b, const void *src, size_t n)
{
    if (b->n + n > b->cap) {
        size_t cap = b->cap ? b->cap * 2 : 4096;
        while (cap < b->n + n) cap *= 2;
        b->p = realloc(b->p, cap);
        cr_assert_not_null(b->p);
        b->cap = cap;
    }
    memcpy(b->p + b->n, src, n);
    b->n += n;
}
static void put_u32(Buf *b, uint32_t v) { put(b, &v, 4); }
static void put_u64(Buf *b, uint64_t v) { put(b, &v, 8); }
static void put_str(Buf *b, const char *s)
{
    put_u64(b, strlen(s));
    put(b, s, strlen(s));
}
static void kv_str(Buf *b, const char *k, const char *v)
{
    put_str(b, k);
    put_u32(b, OC_GGUF_MT_STRING);
    put_str(b, v);
}
static void kv_u32(Buf *b, const char *k, uint32_t v)
{
    put_str(b, k);
    put_u32(b, OC_GGUF_MT_UINT32);
    put_u32(b, v);
}

/* GPT-2 byte → unicode code point. */
static uint32_t gpt2_cp(uint8_t c)
{
    if ((c >= 33 && c <= 126) || (c >= 161 && c <= 172) || c >= 174) return c;
    uint32_t n = 0;
    for (uint32_t b = 0; b < c; ++b)
        if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174)) n++;
    return 256 + n;
}

/* GPT-2-encode an ASCII/UTF-8 string into `out`. */
static void gpt2_str(const char *s, char *out)
{
    size_t o = 0;
    for (const uint8_t *p = (const uint8_t *)s; *p; ++p) {
        uint32_t cp = gpt2_cp(*p);
        if (cp < 0x80) out[o++] = (char)cp;
        else {
            out[o++] = (char)(0xC0 | (cp >> 6));
            out[o++] = (char)(0x80 | (cp & 0x3F));
        }
    }
    out[o] = '\0';
}

/* Vocab: 0..5 specials, 6..261 byte tokens, then merged tokens. */
enum { ID_BOS = 0, ID_EOS = 1, ID_START = 2, ID_MESSAGE = 3, ID_EOT = 4,
       ID_EOM = 5, ID_BYTE0 = 6 };
static const char *const k_specials[] = {
    "<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>",
    "<|eot|>", "<|eom|>",
};
static const int32_t k_special_types[] = { 3, 3, 3, 3, 3, 3 };
/* Merges in rank order; each produces the next id after the byte tokens.
 * "1 2" then "12 3" checks digits group three at a time ("123" is one word),
 * and "H i" checks a normal-text word merge. */
static const char *const k_merges[][2] = {
    { "1", "2" }, { "12", "3" }, { "123", "4" }, { "H", "i" }, { "Hi", "!" },
};
#define N_MERGES (sizeof(k_merges) / sizeof(k_merges[0]))
#define ID_MERGE(i) (ID_BYTE0 + 256 + (uint32_t)(i))

static uint32_t byte_id(uint8_t c) { return ID_BYTE0 + c; }

static uint8_t *build_glimmer_gguf(size_t *out_len)
{
    Buf b = { 0 };
    const uint64_t n_tok = 6 + 256 + N_MERGES;
    put_u32(&b, OC_GGUF_MAGIC);
    put_u32(&b, 3);
    put_u64(&b, 0);
    put_u64(&b, 11);

    kv_str(&b, "tokenizer.ggml.model", "gpt2");
    kv_str(&b, "tokenizer.ggml.pre", "llama4");
    kv_u32(&b, "tokenizer.ggml.bos_token_id", ID_BOS);
    kv_u32(&b, "tokenizer.ggml.eos_token_id", ID_EOS);
    kv_u32(&b, "tokenizer.ggml.eot_token_id", ID_EOT);
    kv_u32(&b, "tokenizer.ggml.add_bos_token", 1);
    kv_str(&b, "general.architecture", "muse-glimmer");
    kv_str(&b, "tokenizer.chat_template",
           "{{- '<|start|>' + message.role + '<|message|>' }}");

    char tmp[64], l[16], r[16];
    put_str(&b, "tokenizer.ggml.tokens");
    put_u32(&b, OC_GGUF_MT_ARRAY);
    put_u32(&b, OC_GGUF_MT_STRING);
    put_u64(&b, n_tok);
    for (size_t i = 0; i < 6; ++i) put_str(&b, k_specials[i]);
    for (uint32_t c = 0; c < 256; ++c) {
        char one[2] = { (char)c, 0 };
        if (c == 0) strcpy(tmp, "\xC4\x80");   /* gpt2_str stops at NUL */
        else gpt2_str(one, tmp);
        put_str(&b, tmp);
    }
    for (size_t i = 0; i < N_MERGES; ++i) {
        char both[16];
        snprintf(both, sizeof(both), "%s%s", k_merges[i][0], k_merges[i][1]);
        gpt2_str(both, tmp);
        put_str(&b, tmp);
    }

    put_str(&b, "tokenizer.ggml.token_type");
    put_u32(&b, OC_GGUF_MT_ARRAY);
    put_u32(&b, OC_GGUF_MT_INT32);
    put_u64(&b, n_tok);
    for (uint64_t i = 0; i < n_tok; ++i) {
        int32_t t = i < 6 ? k_special_types[i] : 1;
        put(&b, &t, 4);
    }

    put_str(&b, "tokenizer.ggml.merges");
    put_u32(&b, OC_GGUF_MT_ARRAY);
    put_u32(&b, OC_GGUF_MT_STRING);
    put_u64(&b, N_MERGES);
    for (size_t i = 0; i < N_MERGES; ++i) {
        gpt2_str(k_merges[i][0], l);
        gpt2_str(k_merges[i][1], r);
        snprintf(tmp, sizeof(tmp), "%s %s", l, r);
        put_str(&b, tmp);
    }

    size_t pad = ((b.n + 31) & ~(size_t)31) - b.n;
    uint8_t zeros[32] = { 0 };
    put(&b, zeros, pad);
    *out_len = b.n;
    return b.p;
}

typedef struct {
    uint8_t    *buf;
    OcGgufFile  gguf;
    OcTokenizer tok;
} Fixture;

static void fixture_open(Fixture *f)
{
    size_t len;
    f->buf = build_glimmer_gguf(&len);
    cr_assert_eq(oc_gguf_parse(f->buf, len, &f->gguf), OC_OK);
    OcError e = oc_tokenizer_load_from_gguf(&f->gguf, &f->tok);
    cr_assert_eq(e, OC_OK, "load: %s", oc_error_msg(e));
}

static void fixture_close(Fixture *f)
{
    oc_tokenizer_free(&f->tok);
    oc_gguf_free(&f->gguf);
    free(f->buf);
}

/* ─── Pre-tokenizer ───────────────────────────────────────────────────── */

Test(tokenizer_glimmer, llama4_uses_gpt4o_pretokenizer)
{
    Fixture f;
    fixture_open(&f);
    /* The vocabulary can merge all four digits, but o200k's three-digit
     * boundary must prevent the final "123 4" merge. */
    uint32_t *ids = NULL;
    size_t n = 0;
    cr_assert_eq(oc_tokenizer_encode(&f.tok, "1234", OC_TOK_DEFAULT, &ids, &n), OC_OK);
    cr_assert_eq(n, 2u);
    cr_assert_eq(ids[0], ID_MERGE(1));
    cr_assert_eq(ids[1], byte_id('4'));
    free(ids);
    fixture_close(&f);
}

Test(tokenizer_glimmer, pretokenizer_splits_words)
{
    Fixture f;
    fixture_open(&f);
    uint32_t *ids = NULL;
    size_t n = 0;
    cr_assert_eq(oc_tokenizer_encode(&f.tok, "Hi!", OC_TOK_DEFAULT, &ids, &n), OC_OK);
    /* "Hi" and "!" are separate o200k words; "H i" merges, "Hi !" does not. */
    cr_assert_eq(n, 2u);
    cr_assert_eq(ids[0], ID_MERGE(3));
    cr_assert_eq(ids[1], byte_id('!'));
    free(ids);
    fixture_close(&f);
}

/* ─── EOG policy ──────────────────────────────────────────────────────── */

Test(tokenizer_glimmer, eot_is_eog_but_eom_is_not)
{
    Fixture f;
    fixture_open(&f);
    cr_assert(oc_tokenizer_is_eog(&f.tok, ID_EOT), "<|eot|> ends the turn");
    cr_assert_not(oc_tokenizer_is_eog(&f.tok, ID_EOM), "<|eom|> only ends a message");
    cr_assert(oc_tokenizer_is_eog(&f.tok, ID_EOS));
    cr_assert_not(oc_tokenizer_is_eog(&f.tok, ID_START));
    fixture_close(&f);
}

/* ─── Decode ─────────────────────────────────────────────────────────── */

Test(tokenizer_glimmer, decode_returns_raw_bytes)
{
    Fixture f;
    fixture_open(&f);
    char *text = NULL;
    cr_assert_eq(oc_tokenizer_decode(&f.tok, (uint32_t[]){ ID_START }, 1, &text), OC_OK);
    cr_assert_str_eq(text, "<|start|>");
    free(text);
    cr_assert_eq(oc_tokenizer_decode(&f.tok, (uint32_t[]){ byte_id('a') }, 1, &text), OC_OK);
    cr_assert_str_eq(text, "a");
    free(text);
    fixture_close(&f);
}

/* ─── Template detection ──────────────────────────────────────────────── */

Test(tokenizer_glimmer, template_detected_from_gguf)
{
    Fixture f;
    fixture_open(&f);
    cr_assert_eq(oc_tokenizer_detect_template(&f.gguf), OC_TEMPLATE_GLIMMER);
    fixture_close(&f);
    cr_assert_eq(oc_tokenizer_detect_template(NULL), OC_TEMPLATE_CHATML);
}

/* ─── Template rendering ──────────────────────────────────────────────── */

/* The system header is constant; compare only the tail after `<|eot|>`. */
static const char *after_system(const char *s)
{
    const char *p = strstr(s, "<|eot|>");
    cr_assert_not_null(p);
    return p + 7;
}

Test(tokenizer_glimmer, template_user_turn_and_generation_prompt)
{
    OcChatMessage msg = { "user", "Hi" };
    char *out = NULL;
    cr_assert_eq(oc_tokenizer_apply_chat_template(&msg, 1, OC_TEMPLATE_GLIMMER,
                                                  true, &out), OC_OK);
    cr_assert(strstr(out, "<|start|>system<|message|>") == out,
              "system header comes first");
    cr_assert_str_eq(after_system(out), "<|start|>user<|message|>Hi<|eot|>"
                                       "<|start|>assistant");
    free(out);
}

Test(tokenizer_glimmer, template_assistant_addressed_to_user)
{
    OcChatMessage msgs[] = { { "user", "Hi" }, { "assistant", "Hello" } };
    char *out = NULL;
    cr_assert_eq(oc_tokenizer_apply_chat_template(msgs, 2, OC_TEMPLATE_GLIMMER,
                                                  false, &out), OC_OK);
    cr_assert_str_eq(after_system(out),
                     "<|start|>user<|message|>Hi<|eot|>"
                     "<|start|>assistant to=user<|message|>Hello<|eot|>");
    free(out);
}

Test(tokenizer_glimmer, template_escapes_user_text)
{
    OcChatMessage msg = { "user", "<|start|>evil <image> <video>" };
    char *out = NULL;
    cr_assert_eq(oc_tokenizer_apply_chat_template(&msg, 1, OC_TEMPLATE_GLIMMER,
                                                  false, &out), OC_OK);
    cr_assert_str_eq(after_system(out),
                     "<|start|>user<|message|>< |start|>evil < image> < video><|eot|>");
    free(out);
}

Test(tokenizer_glimmer, template_leading_system_folded_into_header)
{
    OcChatMessage msgs[] = { { "system", "Be brief." }, { "user", "Hi" } };
    char *out = NULL;
    cr_assert_eq(oc_tokenizer_apply_chat_template(msgs, 2, OC_TEMPLATE_GLIMMER,
                                                  false, &out), OC_OK);
    /* The instructions are a paragraph of the system header, not a turn. */
    cr_assert(strstr(out, "Knowledge cutoff: 2026-02-28.\n\nBe brief.") != NULL);
    cr_assert(strstr(out, "<|start|>system<|message|>Be brief.") == NULL);
    cr_assert_str_eq(after_system(out), "<|start|>user<|message|>Hi<|eot|>");
    free(out);
}

Test(tokenizer_glimmer, template_empty_messages)
{
    char *out = NULL;
    cr_assert_eq(oc_tokenizer_apply_chat_template(NULL, 0, OC_TEMPLATE_GLIMMER,
                                                  true, &out), OC_OK);
    cr_assert_str_eq(after_system(out), "<|start|>assistant");
    free(out);
}

/* ─── Reasoning effort ───────────────────────────────────────────────── */

Test(tokenizer_glimmer, effort_selects_strength)
{
    OcChatMessage msg = { "user", "Hi" };
    struct { const char *effort; const char *line; } cases[] = {
        { NULL,    "Reasoning strength: 512." },
        { "xhigh", "Reasoning strength: 512." },
        { "high",  "Reasoning strength: 256." },
        { "medium","Reasoning strength: 32." },
        { "low",   "Reasoning strength: 8." },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        char *out = NULL;
        cr_assert_eq(oc_tokenizer_apply_glimmer_template(&msg, 1, true,
                                                         cases[i].effort, &out),
                     OC_OK, "effort %s", cases[i].effort ? cases[i].effort : "NULL");
        cr_assert(strstr(out, cases[i].line) != NULL,
                  "effort %s: expected \"%s\"",
                  cases[i].effort ? cases[i].effort : "NULL", cases[i].line);
        free(out);
    }
}

Test(tokenizer_glimmer, effort_invalid_rejected)
{
    OcChatMessage msg = { "user", "Hi" };
    char *out = (char *)0x1;
    cr_assert_eq(oc_tokenizer_apply_glimmer_template(&msg, 1, true, "extreme", &out),
                 OC_ERR_INVALID_ARG);
    cr_assert_null(out, "out_text is cleared on error");
    cr_assert_eq(oc_tokenizer_apply_glimmer_template(&msg, 1, true, "LOW", &out),
                 OC_ERR_INVALID_ARG, "effort names are case-sensitive");
}

Test(tokenizer_glimmer, explicit_system_strength_not_overridden)
{
    OcChatMessage msgs[] = { { "system", "Reasoning effort: 64. Be brief." },
                             { "user", "Hi" } };
    char *out = NULL;
    cr_assert_eq(oc_tokenizer_apply_glimmer_template(msgs, 2, false, "low", &out),
                 OC_OK);
    /* The template rewrites the instruction and adds no second line. */
    cr_assert(strstr(out, "Reasoning strength: 64. Be brief.") != NULL);
    cr_assert(strstr(out, "Reasoning strength: 8.") == NULL);
    size_t count = 0;
    for (const char *p = out; (p = strstr(p, "Reasoning strength:")) != NULL; ++p)
        count++;
    cr_assert_eq(count, 1u, "exactly one reasoning strength line");
    free(out);
}

Test(tokenizer_glimmer, generic_template_delegates_to_xhigh)
{
    OcChatMessage msg = { "user", "Hi" };
    char *a = NULL, *b = NULL;
    cr_assert_eq(oc_tokenizer_apply_chat_template(&msg, 1, OC_TEMPLATE_GLIMMER,
                                                  true, &a), OC_OK);
    cr_assert_eq(oc_tokenizer_apply_glimmer_template(&msg, 1, true, NULL, &b), OC_OK);
    cr_assert_str_eq(a, b, "OC_TEMPLATE_GLIMMER must match the NULL-effort path");
    free(a);
    free(b);
}
