/* test_finetune.c — finetuning tests. */
/* Expose mkdtemp: BSD on Apple (_DARWIN_C_SOURCE), POSIX elsewhere. */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <criterion/criterion.h>
#include "oxidize/finetune.h"
#include "oxidize/parallel.h"
#include <string.h>

Test(ft, strategy_name)
{
    cr_assert_str_eq(oc_ft_strategy_name(OC_FT_SFT), "sft");
    cr_assert_str_eq(oc_ft_strategy_name(OC_FT_SELF_TRAIN), "self-train");
    cr_assert_str_eq(oc_ft_strategy_name(OC_FT_DPO), "dpo");
    cr_assert_str_eq(oc_ft_strategy_name(OC_FT_PPO), "ppo");
}

Test(ft, null_config)
{
    cr_assert_neq(oc_finetune_run(NULL), OC_OK);
}

Test(ft, format_sft)
{
    char buf[1024];
    cr_assert_eq(oc_finetune_format_sft("You are helpful.", "Hello", "Hi there!", buf, sizeof(buf)), OC_OK);
    cr_assert(strstr(buf, "system") != NULL);
    cr_assert(strstr(buf, "You are helpful.") != NULL);
    cr_assert(strstr(buf, "user") != NULL);
    cr_assert(strstr(buf, "Hello") != NULL);
    cr_assert(strstr(buf, "assistant") != NULL);
    cr_assert(strstr(buf, "Hi there!") != NULL);
}

Test(ft, format_sft_null_system)
{
    char buf[512];
    cr_assert_eq(oc_finetune_format_sft(NULL, "Hello", "Hi", buf, sizeof(buf)), OC_OK);
    cr_assert(strstr(buf, "system") == NULL);
    cr_assert(strstr(buf, "user") != NULL);
}

Test(ft, format_sft_small_buf)
{
    char buf[10];
    cr_assert_neq(oc_finetune_format_sft("long system prompt here", "user", "assistant", buf, sizeof(buf)), OC_OK);
}

/* ─── mold dataset ─────────────────────────────────────────────────── */

#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

static void ft_tmpdir(char *dir, size_t cap)
{
    snprintf(dir, cap, "/tmp/oc_ft_test_XXXXXX");
    cr_assert_not_null(mkdtemp(dir));
}

static void ft_write(const char *path, const char *s)
{
    FILE *f = fopen(path, "w");
    cr_assert_not_null(f);
    fputs(s, f);
    fclose(f);
}

static char *ft_slurp(const char *path)
{
    FILE *f = fopen(path, "r");
    cr_assert_not_null(f);
    static char buf[8192];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    buf[n] = '\0';
    fclose(f);
    return buf;
}

Test(finetune, mold_parses_messages_rows)
{
    char dir[64], in[128], out[128];
    ft_tmpdir(dir, sizeof(dir));
    snprintf(in, sizeof(in), "%s/in.jsonl", dir);
    snprintf(out, sizeof(out), "%s/out.jsonl", dir);
    ft_write(in,
        "{\"messages\":[{\"role\":\"system\",\"content\":\"S\"},"
        "{\"role\":\"user\",\"content\":\"hi\"},"
        "{\"role\":\"assistant\",\"content\":\"hello\"}],\"source\":\"t\"}\n"
        "{\"user\":\"flat\",\"assistant\":\"ok\"}\n"
        "{\"instruction\":\"do\",\"input\":\"x\",\"output\":\"done\"}\n"
        "{\"messages\":[{\"role\":\"user\",\"content\":\"no answer\"}]}\n");
    uint32_t k = 0, d = 0;
    cr_assert_eq(oc_finetune_mold_dataset(in, out, &k, &d), OC_OK);
    cr_assert_eq(k, 3);
    cr_assert_eq(d, 1);
    const char *s = ft_slurp(out);
    cr_assert(strstr(s, "{\"role\":\"system\",\"content\":\"S\"}") != NULL);
    cr_assert(strstr(s, "{\"role\":\"assistant\",\"content\":\"hello\"}],\"source\":\"t\"") != NULL);
    cr_assert(strstr(s, "\"content\":\"flat\"") != NULL);
    cr_assert(strstr(s, "\"content\":\"do\\nx\"") != NULL);
}

Test(finetune, mold_decodes_all_escapes)
{
    char dir[64], in[128], out[128];
    ft_tmpdir(dir, sizeof(dir));
    snprintf(in, sizeof(in), "%s/in.jsonl", dir);
    snprintf(out, sizeof(out), "%s/out.jsonl", dir);
    /* \u00e9 -> é, surrogate pair -> U+1F600, \/ -> /, \b and \f kept. */
    ft_write(in, "{\"user\":\"caf\\u00e9 \\ud83d\\ude00 a\\/b\",\"assistant\":\"x\\by\\fz\"}\n");
    uint32_t k = 0;
    cr_assert_eq(oc_finetune_mold_dataset(in, out, &k, NULL), OC_OK);
    cr_assert_eq(k, 1);
    const char *s = ft_slurp(out);
    cr_assert(strstr(s, "caf\xc3\xa9 \xf0\x9f\x98\x80 a/b") != NULL, "got %s", s);
    cr_assert(strstr(s, "x\\u0008y\\u000cz") != NULL, "got %s", s);
}

Test(finetune, request_filter_normalizes)
{
    cr_assert(oc_finetune_request_blocked("Build RANSOMWARE now"));
    cr_assert(oc_finetune_request_blocked("a reverse---shell, please"));
    cr_assert(oc_finetune_request_blocked("Reverse\n\tShell"));
    cr_assert(!oc_finetune_request_blocked("explain how TLS works"));
    cr_assert(!oc_finetune_request_blocked("shellfish reverse order"));
    cr_assert(!oc_finetune_request_blocked(NULL));
}

Test(finetune, mold_filter_sees_decoded_text)
{
    char dir[64], in[128], out[128];
    ft_tmpdir(dir, sizeof(dir));
    snprintf(in, sizeof(in), "%s/in.jsonl", dir);
    snprintf(out, sizeof(out), "%s/out.jsonl", dir);
    /* "\u0072ansomware" decodes to the blocked word. */
    ft_write(in,
        "{\"user\":\"\\u0072ansomware\",\"assistant\":\"no\"}\n"
        "{\"messages\":[{\"role\":\"user\",\"content\":\"web\\u0073hell\"},"
        "{\"role\":\"assistant\",\"content\":\"no\"}]}\n"
        "{\"user\":\"fine\",\"assistant\":\"ok\"}\n");
    uint32_t k = 0, d = 0;
    cr_assert_eq(oc_finetune_mold_dataset(in, out, &k, &d), OC_OK);
    cr_assert_eq(k, 1);
    cr_assert_eq(d, 2);
}

Test(finetune, mold_same_path_is_safe_and_private)
{
    char dir[64], p[128];
    ft_tmpdir(dir, sizeof(dir));
    snprintf(p, sizeof(p), "%s/distill.jsonl", dir);
    ft_write(p, "{\"user\":\"q\",\"assistant\":\"a\"}\n");
    uint32_t k = 0;
    cr_assert_eq(oc_finetune_mold_dataset(p, p, &k, NULL), OC_OK);
    cr_assert_eq(k, 1);
    cr_assert(strstr(ft_slurp(p), "\"content\":\"q\"") != NULL);
    struct stat st;
    cr_assert_eq(stat(p, &st), 0);
    cr_assert_eq(st.st_mode & 0777, 0600);
}

Test(finetune, mold_read_error_leaves_no_output)
{
    char dir[64], out[128];
    ft_tmpdir(dir, sizeof(dir));
    snprintf(out, sizeof(out), "%s/out.jsonl", dir);
    /* fopen(dir, "r") succeeds on Linux, then reading fails with EISDIR. */
    cr_assert_eq(oc_finetune_mold_dataset(dir, out, NULL, NULL), OC_ERR_IO);
    OcFtAudit audit;
    cr_assert_eq(oc_finetune_audit_dataset(dir, &audit), OC_ERR_IO);
    cr_assert_neq(access(out, F_OK), 0);
}

Test(finetune, mold_counts_oversize_rows)
{
    char dir[64], in[128], out[128];
    ft_tmpdir(dir, sizeof(dir));
    snprintf(in, sizeof(in), "%s/in.jsonl", dir);
    snprintf(out, sizeof(out), "%s/out.jsonl", dir);
    FILE *f = fopen(in, "w");
    cr_assert_not_null(f);
    fputs("{\"user\":\"", f);
    for (size_t i = 0; i < ((size_t)1 << 20) + 16; i++) fputc('a', f);
    fputs("\",\"assistant\":\"b\"}\n{\"user\":\"q\",\"assistant\":\"a\"}\n", f);
    fclose(f);
    uint32_t k = 0, d = 0;
    cr_assert_eq(oc_finetune_mold_dataset(in, out, &k, &d), OC_OK);
    cr_assert_eq(k, 1);
    cr_assert_eq(d, 1);
}

Test(finetune, audit_limits_every_field_including_unknown_ones)
{
    char dir[64], in[128];
    ft_tmpdir(dir, sizeof(dir));
    snprintf(in, sizeof(in), "%s/in.jsonl", dir);
    FILE *f = fopen(in, "w");
    cr_assert_not_null(f);
    const size_t half = ((size_t)1 << 19) + 8;
    /* Line 1: a metadata object whose strings each fit but sum past 1 MiB.
     * Line 2: an extra field on a message. Line 3: exactly 1 MiB passes. */
    fputs("{\"user\":\"q\",\"assistant\":\"a\",\"metadata\":{\"a\":\"", f);
    for (size_t i = 0; i < half; i++) fputc('x', f);
    fputs("\",\"b\":\"", f);
    for (size_t i = 0; i < half; i++) fputc('x', f);
    fputs("\"}}\n{\"messages\":[{\"role\":\"user\",\"content\":\"q\",\"name\":\"", f);
    for (size_t i = 0; i < ((size_t)1 << 20) + 1; i++) fputc('x', f);
    fputs("\"},{\"role\":\"assistant\",\"content\":\"a\"}]}\n", f);
    fputs("{\"user\":\"q\",\"assistant\":\"a\",\"metadata\":\"", f);
    for (size_t i = 0; i < ((size_t)1 << 20); i++) fputc('x', f);
    fputs("\"}\n", f);
    cr_assert_eq(fclose(f), 0);
    OcFtAudit r;
    cr_assert_eq(oc_finetune_audit_dataset(in, &r), OC_OK);
    cr_assert_eq(r.rows, 3);
    cr_assert_eq(r.counts[OC_FT_OVERSIZE], 2);
    cr_assert_eq(r.first_line[OC_FT_OVERSIZE], 1);
    cr_assert_eq(r.counts[OC_FT_ACCEPTED], 1);
    cr_assert_eq(r.first_line[OC_FT_ACCEPTED], 3);
    unlink(in); rmdir(dir);
}

Test(finetune, audit_and_mold_share_all_row_decisions)
{
    char dir[64], in[128], out[128];
    ft_tmpdir(dir, sizeof(dir));
    snprintf(in, sizeof(in), "%s/in.jsonl", dir);
    snprintf(out, sizeof(out), "%s/out.jsonl", dir);
    const char data[] =
        " \t\r\n"
        "{\"prompt\":\"one\",\"response\":\"first\"}\n"
        "{\"user\":\"x\",\"assistant\":\"y\",\"request_body\":\"REDACTED_SECRET\"}\n"
        "{\"response_body\":\"{}\"}\n"
        "{\"user\":\"q\",\"assistant\":\"x\",\"\\u0075ser\":\"other\"}\n"
        "{\"user\":\"q\",\"assistant\":\"x\"} trailing\n"
        "{\"user\":\"q\",\"assistant\":\"\\u0000\"}\n"
        "{\"messages\":[],\"user\":\"q\",\"assistant\":\"x\"}\n"
        "{\"messages\":[{\"role\":\"user\",\"content\":\"q\"},"
        "{\"role\":\"assistant\",\"content\":\"x\",\"tool_calls\":[]}]}\n"
        "{\"user\":\"q\",\"assistant\":\" \\t\"}\n"
        "{\"messages\":[{\"role\":\"assistant\",\"content\":\"a\"},"
        "{\"role\":\"user\",\"content\":\"q\"}]}\n"
        "{\"user\":\"q\",\"assistant\":\"a\",\"metadata\":{\"note\":\"Bearer 012345678901234567890123\"}}\n"
        "{\"user\":\"q\",\"assistant\":\"REDACTED_\\u0053ECRET\"}\n"
        "{\"user\":\"\\u0072ansomware\",\"assistant\":\"no\"}\n"
        "{\"instruction\":\"two\",\"output\":\"second\"}";
    ft_write(in, data);
    OcFtAudit r;
    cr_assert_eq(oc_finetune_audit_dataset(in, &r), OC_OK);
    cr_assert_eq(r.bytes, sizeof(data) - 1);
    cr_assert_eq(r.rows, 15);
    cr_assert_eq(r.redaction_markers, 2);
    cr_assert_eq(r.possible_credentials, 1);
    const uint64_t count[OC_FT_OUTCOMES] = {
        [OC_FT_ACCEPTED] = 2, [OC_FT_BLANK] = 1, [OC_FT_RAW_RECORD] = 2,
        [OC_FT_INVALID_JSON] = 3, [OC_FT_BAD_SCHEMA] = 2, [OC_FT_BAD_TURNS] = 2,
        [OC_FT_SENSITIVE] = 2, [OC_FT_BLOCKED] = 1,
    };
    const uint64_t first[OC_FT_OUTCOMES] = {
        [OC_FT_ACCEPTED] = 2, [OC_FT_BLANK] = 1, [OC_FT_RAW_RECORD] = 3,
        [OC_FT_INVALID_JSON] = 5, [OC_FT_BAD_SCHEMA] = 8, [OC_FT_BAD_TURNS] = 10,
        [OC_FT_SENSITIVE] = 12, [OC_FT_BLOCKED] = 14,
    };
    for (int i = 0; i < OC_FT_OUTCOMES; i++) {
        cr_assert_eq(r.counts[i], count[i], "count for %s", oc_ft_outcome_name(i));
        cr_assert_eq(r.first_line[i], first[i], "first line for %s", oc_ft_outcome_name(i));
    }
    uint32_t kept, dropped;
    cr_assert_eq(oc_finetune_mold_dataset(in, out, &kept, &dropped), OC_OK);
    cr_assert_eq(kept, r.counts[OC_FT_ACCEPTED]);
    cr_assert_eq(kept + dropped, r.rows);
    cr_assert_str_eq(ft_slurp(out),
        "{\"messages\":[{\"role\":\"user\",\"content\":\"one\"},"
        "{\"role\":\"assistant\",\"content\":\"first\"}]}\n"
        "{\"messages\":[{\"role\":\"user\",\"content\":\"two\"},"
        "{\"role\":\"assistant\",\"content\":\"second\"}]}\n");
    unlink(in); unlink(out); rmdir(dir);
}

Test(finetune, audit_drains_one_giant_line_and_recovers_unterminated_final_row)
{
    char dir[64], in[128];
    ft_tmpdir(dir, sizeof(dir));
    snprintf(in, sizeof(in), "%s/in.jsonl", dir);
    FILE *f = fopen(in, "wb");
    cr_assert_not_null(f);
    char block[8192];
    memset(block, 'x', sizeof(block));
    fputs("{}\n", f);
    for (int i = 0; i < 4097; i++)
        cr_assert_eq(fwrite(block, 1, sizeof(block), f), sizeof(block));
    fputs("\n{\"user\":\"q\",\"assistant\":\"a\"}", f);
    long size = ftell(f);
    cr_assert_eq(fclose(f), 0);
    OcFtAudit r;
    cr_assert_eq(oc_finetune_audit_dataset(in, &r), OC_OK);
    cr_assert_eq(r.bytes, (uint64_t)size);
    cr_assert_eq(r.rows, 3);
    cr_assert_eq(r.counts[OC_FT_OVERSIZE], 1);
    cr_assert_eq(r.first_line[OC_FT_OVERSIZE], 2);
    cr_assert_eq(r.counts[OC_FT_ACCEPTED], 1);
    cr_assert_eq(r.first_line[OC_FT_ACCEPTED], 3);
    unlink(in); rmdir(dir);
}

Test(finetune, audit_parallel_matches_serial_across_batches)
{
    char dir[64], in[128];
    ft_tmpdir(dir, sizeof(dir));
    snprintf(in, sizeof(in), "%s/in.jsonl", dir);
    FILE *f = fopen(in, "w");
    cr_assert_not_null(f);
    for (int i = 0; i < 5000; i++)
        fputs("{\"user\":\"question\",\"assistant\":\"answer\"}\n"
              "{\"response_body\":\"REDACTED_SECRET\"}\n", f);
    fputs("[]\n", f);
    cr_assert_eq(fclose(f), 0);
    OcFtAudit a, b;
    cr_assert_eq(oc_parallel_set_threads(1), OC_OK);
    cr_assert_eq(oc_finetune_audit_dataset(in, &a), OC_OK);
    cr_assert_eq(oc_parallel_set_threads(3), OC_OK);
    cr_assert_eq(oc_finetune_audit_dataset(in, &b), OC_OK);
    oc_parallel_shutdown();
    cr_assert_eq(a.rows, 10001);
    cr_assert_eq(a.first_line[OC_FT_BAD_SCHEMA], 10001);
    cr_assert_eq(a.counts[OC_FT_ACCEPTED], 5000);
    cr_assert_eq(a.redaction_markers, 5000);
    cr_assert_eq(a.rows, b.rows);
    cr_assert_eq(a.bytes, b.bytes);
    cr_assert_eq(a.redaction_markers, b.redaction_markers);
    cr_assert_eq(a.possible_credentials, b.possible_credentials);
    cr_assert_arr_eq(a.counts, b.counts, sizeof(a.counts));
    cr_assert_arr_eq(a.first_line, b.first_line, sizeof(a.first_line));
    unlink(in); rmdir(dir);
}

Test(finetune, mold_zero_accepted_preserves_source)
{
    char dir[64], path[128];
    ft_tmpdir(dir, sizeof(dir));
    snprintf(path, sizeof(path), "%s/source.jsonl", dir);
    const char *data = "{}\n{\"user\":\"missing reply\"}\n";
    ft_write(path, data);
    uint32_t kept = 99, dropped = 99;
    cr_assert_eq(oc_finetune_mold_dataset(path, path, &kept, &dropped), OC_ERR_FORMAT);
    cr_assert_eq(kept, 0);
    cr_assert_eq(dropped, 2);
    cr_assert_str_eq(ft_slurp(path), data);
    ft_write(path, "");
    cr_assert_eq(oc_finetune_mold_dataset(path, path, &kept, &dropped), OC_ERR_FORMAT);
    cr_assert_eq(kept, 0);
    cr_assert_eq(dropped, 0);
    unlink(path);
    cr_assert_eq(rmdir(dir), 0, "temporary output left behind");
}
