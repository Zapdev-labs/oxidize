/*
 * args.c — CLI argument parsing (extracted from main.c for testability).
 *
 * OcCliArgs + oc_cli_parse_args live here (no main()) so they link into both
 * the oxidize-c binary (via main.c) and the test_runner (via tests/test_cli.c).
 */
#include "args.h"

#include "oxidize/cli_commands.h"
#include "oxidize/llama.h"
#include "oxidize/util/string.h"

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

int oc_cli_kv_compress_enabled(const char *name)
{
    return name && name[0] != '\0' && strcmp(name, "none") != 0;
}

int oc_cli_kv_compress_valid(const char *name)
{
    if (!name || name[0] == '\0' || strcmp(name, "none") == 0) return 1;
    return strcmp(name, "rotor") == 0 || strcmp(name, "helix") == 0;
}

int oc_cli_cuda_conflicts_kv_compress(const char *backend,
                                      const char *kv_compress)
{
    return backend && strcmp(backend, "cuda") == 0 &&
           oc_cli_kv_compress_enabled(kv_compress);
}

int oc_cli_kv_compress_reject(const char *backend, const char *kv_compress,
                              const char *server_label)
{
    if (oc_cli_cuda_conflicts_kv_compress(backend, kv_compress)) {
        fprintf(stderr,
                "error: --kv-compress is not supported with --backend cuda\n");
        return 1;
    }
    if (!oc_cli_kv_compress_valid(kv_compress)) {
        fprintf(stderr,
                "error: --kv-compress must be none, rotor, or helix\n");
        return 1;
    }
    if (server_label && server_label[0] != '\0' &&
        oc_cli_kv_compress_enabled(kv_compress)) {
        fprintf(stderr,
                "error: --kv-compress is not supported with %s\n",
                server_label);
        return 1;
    }
    return 0;
}

void oc_cli_args_defaults(OcCliArgs *a)
{
    memset(a, 0, sizeof(*a));
    a->n_predict      = 128;
    a->threads        = 0;
    a->numa           = "none";
    a->temperature    = 0.0f;
    a->top_k          = 40;
    a->top_p          = 0.95f;
    a->repeat_penalty = 1.1f;
    a->seed           = 0;
    a->host           = "127.0.0.1";
    a->port           = 8080;
    a->bench_iterations = 3;
    a->min_p          = 0.0f;
    a->mirostat_tau   = 0.0f;
    a->mirostat_eta   = 0.1f;
}

static int g_cli_parse_error;

int oc_cli_exl3_reject(const char *path, const char *backend,
                        bool incompatible, bool has_model)
{
    if (!path) return 0;
    if (!path[0] || !has_model || incompatible ||
        (backend && strcmp(backend, "cpu") != 0)) {
        fprintf(stderr, "error: EXL3 requires a native checkpoint directory or "
                "a matching --model GGUF plus --exl3 and "
                "CPU prompt/bench/perplexity inference; server, GPU, "
                "MTP, draft decoding and expert streaming are unsupported\n");
        return 1;
    }
    return 0;
}

bool oc_cli_native_model_path(const char *path)
{
    if (!path) return false;
    struct stat st;
    if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) return true;
    size_t n = strlen(path);
    return n >= 12 && strcmp(path + n - 12, ".safetensors") == 0;
}

int oc_cli_parse_failed(void)
{
    return g_cli_parse_error;
}

static bool match(const char *arg, const char *long_name)
{
    return strcmp(arg, long_name) == 0;
}

static void cli_bad_value(const char *flag, const char *val)
{
    fprintf(stderr, "error: invalid %s '%s'\n", flag, val ? val : "");
    g_cli_parse_error = 1;
}

/* 2..4, the whole string. */
static int parse_rq_bits(const char *flag, const char *val)
{
    uint32_t n;
    if (!oc_parse_u32(val, &n) || n < 2 || n > 4) {
        cli_bad_value(flag, val);
        return 0;
    }
    return (int)n;
}

/* Non-negative integer. 0 disables (returned as -1 for set_rq_defaults).
 * Returns 0 and sets the parse error when the text is not a complete
 * integer; a successful 0-disable is -1, so callers treat 0 as failure. */
static int parse_rq_count(const char *flag, const char *val, int *out)
{
    uint32_t n;
    if (!oc_parse_u32(val, &n) || n > (uint32_t)INT_MAX) {
        cli_bad_value(flag, val);
        return 0;
    }
    *out = n == 0 ? -1 : (int)n;
    return 1;
}

static void parse_prefill_chunk_size(uint32_t *dst, const char *val)
{
    uint32_t n;
    if (oc_parse_u32(val, &n)) {
        *dst = n;
        return;
    }
    fprintf(stderr,
            "warning: invalid --prefill-chunk-size '%s' (ignored)\n",
            val ? val : "");
}

static bool parse_value_flag(OcCliArgs *a, const char *arg, const char *val,
                             bool *consumed_val)
{
    *consumed_val = false;
    if (val == NULL) return false;
    if (match(arg, "--model"))          { a->model_path = val; *consumed_val = true; }
    else if (match(arg, "--prompt"))     { a->prompt = val; *consumed_val = true; }
    else if (match(arg, "--prompt-file")){ a->prompt_file = val; *consumed_val = true; }
    else if (match(arg, "--n-predict")) {
        if (!oc_parse_u32(val, &a->n_predict)) cli_bad_value(arg, val);
        a->n_predict_set = true;
        *consumed_val = true;
    }
    else if (match(arg, "--ctx"))        { a->n_ctx = val[0] == '-' ? 0u : (uint32_t)strtoul(val, NULL, 10); *consumed_val = true; }
    else if (match(arg, "--kv") || match(arg, "--kv-type")) { a->kv_type = val; *consumed_val = true; }
    else if (match(arg, "--kv-k-bits")) {
        int n = parse_rq_bits("--kv-k-bits", val);
        if (n) oc_llama_set_rq_defaults(n, 0, 0, 0);
        *consumed_val = true;
    }
    else if (match(arg, "--kv-v-bits")) {
        int n = parse_rq_bits("--kv-v-bits", val);
        if (n) oc_llama_set_rq_defaults(0, n, 0, 0);
        *consumed_val = true;
    }
    else if (match(arg, "--kv-sinks")) {
        int n;
        if (parse_rq_count("--kv-sinks", val, &n))
            oc_llama_set_rq_defaults(0, 0, n, 0);
        *consumed_val = true;
    }
    else if (match(arg, "--kv-window")) {
        int n;
        if (parse_rq_count("--kv-window", val, &n))
            oc_llama_set_rq_defaults(0, 0, 0, n);
        *consumed_val = true;
    }
    else if (match(arg, "--kv-compress")){ a->kv_compress = val; *consumed_val = true; }
    else if (match(arg, "--threads"))    { a->threads = atoi(val); *consumed_val = true; }
    else if (match(arg, "--batch-size")) { a->batch_size = val[0] == '-' ? 0u : (uint32_t)strtoul(val, NULL, 10); *consumed_val = true; }
    else if (match(arg, "--prefill-chunk-size")) {
        parse_prefill_chunk_size(&a->prefill_chunk_size, val);
        *consumed_val = true;
    }
    else if (match(arg, "--numa"))       { a->numa = val; *consumed_val = true; }
    else if (match(arg, "--temperature")||match(arg,"--temp")){a->temperature=(float)atof(val);*consumed_val=true; }
    else if (match(arg, "--top-k"))       { a->top_k = val[0] == '-' ? 0u : (uint32_t)strtoul(val, NULL, 10); *consumed_val = true; }
    else if (match(arg, "--top-p"))       { a->top_p = (float)atof(val); *consumed_val = true; }
    else if (match(arg, "--repeat-penalty")) { a->repeat_penalty = (float)atof(val); *consumed_val = true; }
    else if (match(arg, "--seed"))        { a->seed = strtoull(val, NULL, 10); *consumed_val = true; }
    else if (match(arg, "--host"))        { a->host = val; *consumed_val = true; }
    else if (match(arg, "--port"))        { a->port = atoi(val); *consumed_val = true; }
    else if (match(arg, "--api-key"))     { a->api_key = val; *consumed_val = true; }
    else if (match(arg, "--rate-limit"))  { a->rate_limit_rpm = atoi(val); *consumed_val = true; }
    else if (match(arg, "--cors-origin")) { a->cors_origin = val; *consumed_val = true; }
    else if (match(arg, "--draft-model"))  { a->draft_model = val; *consumed_val = true; }
    else if (match(arg, "--draft-tokens")) {
        uint32_t n;
        if (!oc_parse_u32(val, &n) || n > 16) cli_bad_value(arg, val);
        else a->draft_tokens = (int)n;
        *consumed_val = true;
    }
    else if (match(arg, "--spec-type"))    { a->spec_type = val; *consumed_val = true; }
    else if (match(arg, "--reasoning-effort")) { a->reasoning_effort = val; *consumed_val = true; }
    else if (match(arg, "--mtp-model"))    { a->mtp_model = val; *consumed_val = true; }
    else if (match(arg, "--quantize"))     { a->quantize_input = val; *consumed_val = true; }
    else if (match(arg, "--output"))       { a->quantize_output = val; *consumed_val = true; }
    else if (match(arg, "--quant-type"))   { a->quantize_type = val; *consumed_val = true; }
    else if (match(arg, "--backend"))       { a->backend = val; *consumed_val = true; }
    else if (match(arg, "--min-p"))         { a->min_p = (float)atof(val); *consumed_val = true; }
    else if (match(arg, "--mirostat-tau"))  { a->mirostat_tau = (float)atof(val); *consumed_val = true; }
    else if (match(arg, "--mirostat-eta"))  { a->mirostat_eta = (float)atof(val); *consumed_val = true; }
    else if (match(arg, "--bench-iters"))   { a->bench_iterations = val[0] == '-' ? 0 : atoi(val); *consumed_val = true; }
    else if (match(arg, "--expert-cache-mb")) {
        uint32_t n;
        if (!oc_parse_u32(val, &n) || n > (1u << 20)) {
            fprintf(stderr, "warning: invalid --expert-cache-mb '%s' (ignored)\n",
                    val ? val : "");
        } else {
            a->expert_cache_mb = n;
        }
        *consumed_val = true;
    }
    else if (match(arg, "--prerouter"))     { a->prerouter_path = val; *consumed_val = true; }
    else if (match(arg, "--lora"))          { a->lora_path = val; *consumed_val = true; }
    else if (match(arg, "--exl3"))          { a->exl3_path = val; *consumed_val = true; }
    else if (match(arg, "--experts-per-tok")) {
        uint32_t n;
        if (!oc_parse_u32(val, &n) || n == 0) {
            fprintf(stderr, "warning: invalid --experts-per-tok '%s' (ignored)\n",
                    val ? val : "");
        } else {
            a->experts_per_tok = n;
        }
        *consumed_val = true;
    }
    else return false;
    return true;
}

void oc_cli_parse_args(int argc, char **argv, OcCliArgs *a)
{
    g_cli_parse_error = 0;
    oc_cli_args_defaults(a);
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (match(arg, "--auto"))            { a->auto_tune = true; continue; }
        if (match(arg, "--no-auto"))         { a->no_auto = true; continue; }
        if (match(arg, "--print-plan"))     { a->print_plan = true; continue; }
        if (match(arg, "--serve-api"))       { a->serve_api = true; continue; }
        if (match(arg, "--stream"))          { a->stream = true; continue; }
        if (match(arg, "--chat"))            { a->chat = true; continue; }
        if (match(arg, "--mtp"))             { a->mtp = true; continue; }
        if (match(arg, "--bench"))           { a->bench = true; continue; }
        if (match(arg, "--inspect"))         { a->inspect = true; continue; }
        if (match(arg, "--perplexity") || match(arg, "--ppl")) { a->perplexity = true; continue; }
        if (match(arg, "--cuda-selftest"))   { a->cuda_selftest = true; continue; }
        if (match(arg, "--verbose") || match(arg, "-v")) { a->verbose = true; continue; }
        if (match(arg, "--help") || match(arg, "-h"))    { a->show_help = true; continue; }
        if (match(arg, "--version"))         { a->show_version = true; continue; }
        if (match(arg, "--stream-experts"))  { a->stream_experts = true; continue; }
        if (match(arg, "--gpu"))             { a->gpu = true; continue; }
        if (match(arg, "--prerouter-prefetch")) { a->prerouter_prefetch = true; continue; }

        bool consumed_val = false;
        const char *val = (i + 1 < argc) ? argv[i + 1] : NULL;
        if ((match(arg, "--exl3") || match(arg, "--draft-model") || match(arg, "--n-predict") ||
             match(arg, "--draft-tokens") || match(arg, "--spec-type") ||
             match(arg, "--reasoning-effort")) && (!val || val[0] == '-')) {
            cli_bad_value(arg, val);
            continue;
        }
        if (parse_value_flag(a, arg, val, &consumed_val)) {
            if (consumed_val) i++;
            continue;
        }
        if (arg[0] == '-' && arg[1] == '-') {
            /* unknown --flag: ignored (would log, but args.c has no logger to
             * keep it dependency-free for the test_runner link) */
        } else if (a->prompt == NULL) {
            a->prompt = arg;
        }
    }
    if (a->reasoning_effort && !a->chat)
        cli_bad_value("--reasoning-effort requires --chat", a->reasoning_effort);
}

/* ─── Subcommand parsing ──────────────────────────────────────────────────
 *
 * `oxidize-c <subcommand> [flags]` populates an OcCliContext directly rather
 * than going through OcCliArgs, which only carries the flags the legacy
 * flag-only invocation needs. The two paths coexist: main() tries the
 * subcommand form first and falls back to the flag form when argv[1] is not
 * a recognized subcommand name, so `oxidize-c --model m.gguf --prompt hi`
 * keeps working unchanged. */

bool oc_cli_context_parse(int argc, char **argv, OcCliContext *ctx)
{
    g_cli_parse_error = 0;
    oc_cli_context_defaults(ctx);
    if (argc < 2 || argv[1][0] == '-') return false;
    OcCliCommand cmd = oc_cli_command_parse(argv[1]);
    if (cmd == OC_CLI_CMD_NONE) return false;
    ctx->command = cmd;

    for (int i = 2; i < argc; i++) {
        const char *arg = argv[i];
        /* Valueless flags. */
        if (match(arg, "--auto"))       { ctx->auto_tune = true; continue; }
        if (match(arg, "--no-auto"))    { ctx->no_auto = true; continue; }
        if (match(arg, "--json"))       { ctx->output_format = OC_CLI_OUTPUT_JSON; continue; }
        if (match(arg, "--no-special")) { ctx->tokens_no_special = true; continue; }
        if (match(arg, "--bench-no-eos")) { ctx->bench_no_eos = true; continue; }
        if (match(arg, "--lm-materialize")) { ctx->bench_lm_materialize = true; continue; }
        if (match(arg, "--verbose") || match(arg, "-v")) { ctx->verbose = true; continue; }
        if (match(arg, "--stream-experts")) { ctx->stream_experts = true; continue; }
        if (match(arg, "--prerouter-prefetch")) { ctx->prerouter_prefetch = true; continue; }
        if (match(arg, "--mtp"))        { ctx->mtp = true; continue; }
        if (match(arg, "--chat"))       { ctx->chat = true; continue; }
        if (match(arg, "--cache-prompt")) {
            if (cmd != OC_CLI_CMD_SERVE) cli_bad_value("--cache-prompt requires serve", arg);
            ctx->cache_prompt = true;
            continue;
        }
        if (match(arg, "--gpu"))        { ctx->gpu = true; continue; }

        const char *val = (i + 1 < argc) ? argv[i + 1] : NULL;
        if ((match(arg, "--exl3") || match(arg, "--expert-type") || match(arg, "--n-predict") ||
             match(arg, "--draft-tokens") || match(arg, "--draft-model") ||
             match(arg, "--spec-type") || match(arg, "--reasoning-effort")) &&
            (!val || val[0] == '-')) {
            cli_bad_value(arg, val);
            continue;
        }
        if (val == NULL) {
            /* A trailing bare word is the prompt for generation commands. */
            if (arg[0] != '-' && ctx->prompt == NULL) ctx->prompt = arg;
            continue;
        }

        /* Model + generation. */
        if      (match(arg, "--model"))          { ctx->model_path = val; i++; }
        else if (match(arg, "--prompt"))         { ctx->prompt = val; i++; }
        else if (match(arg, "--prompt-file"))    { ctx->prompt_file = val; i++; }
        else if (match(arg, "--n-predict")) {
            if (!oc_parse_u32(val, &ctx->n_predict)) cli_bad_value(arg, val);
            ctx->n_predict_set = true;
            i++;
        }
        else if (match(arg, "--ctx"))            { ctx->n_ctx = (uint32_t)strtoul(val, NULL, 10); i++; }
        else if (match(arg, "--kv") || match(arg, "--kv-type")) { ctx->kv_type = val; i++; }
        else if (match(arg, "--kv-k-bits")) {
            int n = parse_rq_bits("--kv-k-bits", val);
            if (n) oc_llama_set_rq_defaults(n, 0, 0, 0);
            i++;
        }
        else if (match(arg, "--kv-v-bits")) {
            int n = parse_rq_bits("--kv-v-bits", val);
            if (n) oc_llama_set_rq_defaults(0, n, 0, 0);
            i++;
        }
        else if (match(arg, "--kv-sinks")) {
            int n;
            if (parse_rq_count("--kv-sinks", val, &n))
                oc_llama_set_rq_defaults(0, 0, n, 0);
            i++;
        }
        else if (match(arg, "--kv-window")) {
            int n;
            if (parse_rq_count("--kv-window", val, &n))
                oc_llama_set_rq_defaults(0, 0, 0, n);
            i++;
        }
        else if (match(arg, "--mtp-model"))      { ctx->mtp_model = val; i++; }
        else if (match(arg, "--draft-model"))    { ctx->draft_model = val; i++; }
        else if (match(arg, "--spec-type"))      { ctx->spec_type = val; i++; }
        else if (match(arg, "--reasoning-effort")) { ctx->reasoning_effort = val; i++; }
        else if (match(arg, "--draft-tokens")) {
            uint32_t n;
            if (!oc_parse_u32(val, &n) || n > 16) cli_bad_value(arg, val);
            else ctx->draft_tokens = (int)n;
            i++;
        }
        else if (match(arg, "--kv-compress"))    { ctx->kv_compress = val; i++; }
        else if (match(arg, "--prefill-chunk-size")) {
            parse_prefill_chunk_size(&ctx->prefill_chunk_size, val);
            i++;
        }
        else if (match(arg, "--threads"))        { ctx->threads = atoi(val); ctx->threads_set = true; i++; }
        else if (match(arg, "--numa"))           { ctx->numa = val; i++; }
        else if (match(arg, "--backend"))        { ctx->backend = val; i++; }
        /* Sampling. */
        else if (match(arg, "--temperature") || match(arg, "--temp")) { ctx->temperature = (float)atof(val); i++; }
        else if (match(arg, "--top-k"))          { ctx->top_k = (uint32_t)strtoul(val, NULL, 10); i++; }
        else if (match(arg, "--top-p"))          { ctx->top_p = (float)atof(val); i++; }
        else if (match(arg, "--repeat-penalty")) { ctx->repeat_penalty = (float)atof(val); i++; }
        else if (match(arg, "--seed"))           { ctx->seed = strtoull(val, NULL, 10); i++; }
        else if (match(arg, "--min-p"))          { ctx->min_p = (float)atof(val); i++; }
        else if (match(arg, "--mirostat-tau"))   { ctx->mirostat_tau = (float)atof(val); i++; }
        else if (match(arg, "--mirostat-eta"))   { ctx->mirostat_eta = (float)atof(val); i++; }
        /* Server. */
        else if (match(arg, "--host"))           { ctx->host = val; i++; }
        else if (match(arg, "--port"))           { ctx->port = atoi(val); i++; }
        else if (match(arg, "--api-key"))        { ctx->api_key = val; i++; }
        else if (match(arg, "--rate-limit"))     { ctx->rate_limit_rpm = (uint32_t)strtoul(val, NULL, 10); i++; }
        else if (match(arg, "--cors-origin"))    { ctx->cors_origin = val; i++; }
        /* Benchmark. */
        else if (match(arg, "--bench-iters"))    { ctx->bench_iterations = val[0] == '-' ? 0 : atoi(val); ctx->bench_iters_set = true; i++; }
        else if (match(arg, "--bench-warmup"))   { ctx->bench_warmup = (uint32_t)strtoul(val, NULL, 10); ctx->bench_warmup_set = true; i++; }
        else if (match(arg, "--bench-tokens"))   { ctx->bench_tokens = (uint32_t)strtoul(val, NULL, 10); i++; }
        else if (match(arg, "--bench-prompt-tokens")) { ctx->bench_prompt_tokens = (uint32_t)strtoul(val, NULL, 10); i++; }
        else if (match(arg, "--bench-decode-tokens")) { ctx->bench_decode_tokens = (uint32_t)strtoul(val, NULL, 10); i++; }
        /* Quantize / convert / merge / prune. */
        else if (match(arg, "--input"))          { ctx->input_path = val; i++; }
        else if (match(arg, "--output"))         { ctx->output_path = val; i++; }
        else if (match(arg, "--quant-type") || match(arg, "--target")) { ctx->target_type = val; i++; }
        else if (match(arg, "--arch"))           { ctx->arch = val; i++; }
        else if (match(arg, "--strategy")) {
            /* Shared spelling: merge, prune, and finetune each read it into
             * their own field, and only one of them runs per invocation. */
            ctx->merge_strategy = val; ctx->prune_strategy = val;
            ctx->ft_strategy = val; i++;
        }
        else if (match(arg, "--slerp-t"))        { ctx->merge_slerp_t = (float)atof(val); i++; }
        else if (match(arg, "--density"))        { ctx->merge_density = (float)atof(val); i++; }
        else if (match(arg, "--sparsity"))       { ctx->prune_sparsity = (float)atof(val); i++; }
        /* Finetune. */
        else if (match(arg, "--dataset"))        { ctx->dataset_path = val; i++; }
        else if (match(arg, "--output-dir"))     { ctx->output_dir = val; i++; }
        else if (match(arg, "--resume-from"))    { ctx->resume_from = val; i++; }
        else if (match(arg, "--lora-rank"))      { ctx->lora_rank = (uint32_t)strtoul(val, NULL, 10); i++; }
        else if (match(arg, "--lora-alpha"))     { ctx->lora_alpha = (uint32_t)strtoul(val, NULL, 10); i++; }
        else if (match(arg, "--epochs"))         { ctx->epochs = (uint32_t)strtoul(val, NULL, 10); i++; }
        else if (match(arg, "--batch-size"))     { ctx->batch_size = (uint32_t)strtoul(val, NULL, 10); i++; }
        else if (match(arg, "--lr"))             { ctx->learning_rate = (float)atof(val); i++; }
        /* Download. */
        else if (match(arg, "--repo"))           { ctx->hf_repo = val; i++; }
        else if (match(arg, "--file"))           { ctx->hf_file = val; i++; }
        else if (match(arg, "--cache-dir"))      { ctx->cache_dir = val; i++; }
        /* Perplexity / tokenize. */
        else if (match(arg, "--max-tokens"))     { ctx->ppl_max_tokens = (size_t)strtoull(val, NULL, 10); i++; }
        else if (match(arg, "--ids"))            { ctx->token_ids_str = val; i++; }
        else if (match(arg, "--expert-cache-mb")) {
            uint32_t n;
            if (!oc_parse_u32(val, &n) || n > (1u << 20)) {
                fprintf(stderr, "warning: invalid --expert-cache-mb '%s' (ignored)\n",
                        val ? val : "");
            } else {
                ctx->expert_cache_mb = n;
            }
            i++;
        }
        else if (match(arg, "--prerouter"))      { ctx->prerouter_path = val; i++; }
        else if (match(arg, "--lora"))           { ctx->lora_path = val; i++; }
        else if (match(arg, "--exl3"))           { ctx->exl3_path = val; i++; }
        else if (match(arg, "--draft"))          { ctx->draft_path = val; i++; }
        else if (match(arg, "--draft-out"))      { ctx->draft_out = val; i++; }
        else if (match(arg, "--lm-type"))        { ctx->lm_type = val; i++; }
        else if (match(arg, "--expert-type"))    { ctx->expert_type = val; i++; }
        else if (match(arg, "--draft-type"))     { ctx->draft_type = val; i++; }
        else if (match(arg, "--draft-max"))      { ctx->draft_max = (uint32_t)strtoul(val, NULL, 10); i++; }
        else if (match(arg, "--p-min"))          { ctx->draft_p_min = strtof(val, NULL); i++; }
        else if (match(arg, "--effort"))         { ctx->effort = strtof(val, NULL); i++; }
        else if (match(arg, "--experts-per-tok")) {
            uint32_t n;
            if (!oc_parse_u32(val, &n) || n == 0) {
                fprintf(stderr, "warning: invalid --experts-per-tok '%s' (ignored)\n",
                        val ? val : "");
            } else {
                ctx->experts_per_tok = n;
            }
            i++;
        }
        else if (arg[0] != '-' && ctx->prompt == NULL) { ctx->prompt = arg; }
    }
    if (ctx->reasoning_effort && !ctx->chat)
        cli_bad_value("--reasoning-effort requires --chat", ctx->reasoning_effort);
    return true;
}
