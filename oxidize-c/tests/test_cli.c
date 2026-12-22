/*
 * test_cli.c — CLI argument parser tests.
 *
 * The flag parser (oc_cli_parse_args) is extracted from main.c into
 * src/cli/args.h so it can be unit-tested without invoking the binary.
 * VAL-CLI-001..006 cover defaults, value flags, boolean flags, positional
 * prompt, unknown-flag tolerance, and sampler-config wiring.
 *
 * main.c's run_generation is exercised end-to-end by running the built
 * `oxidize-c` binary with --help / --version / --prompt (smoke, manual).
 */
#include <criterion/criterion.h>

#include "../src/cli/args.h"
#include "oxidize/cli_commands.h"

#include <stddef.h>
#include <string.h>

Test(cli, exl3_overlay_flags_and_mode_guards)
{
    char *legacy[] = {"oxidize-c", "--model", "base.gguf", "--exl3", "weights/"};
    OcCliArgs a;
    oc_cli_parse_args(5, legacy, &a);
    cr_assert_not(oc_cli_parse_failed());
    cr_assert_str_eq(a.exl3_path, "weights/");
    char *sub[] = {"oxidize-c", "prompt", "--model", "base.gguf", "--exl3", "w.safetensors"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse(6, sub, &ctx));
    cr_assert_not(oc_cli_parse_failed());
    cr_assert_str_eq(ctx.exl3_path, "w.safetensors");
    cr_assert_eq(oc_cli_exl3_reject(a.exl3_path, "cpu", false, true), 0);
    cr_assert_eq(oc_cli_exl3_reject(a.exl3_path, "cuda", false, true), 1);
    cr_assert_eq(oc_cli_exl3_reject(a.exl3_path, "cpu", true, true), 1);
    cr_assert_eq(oc_cli_exl3_reject(a.exl3_path, "cpu", false, false), 1);
}

Test(cli, exl3_missing_value_is_error)
{
    char *legacy[] = {"oxidize-c", "--exl3"};
    OcCliArgs a;
    oc_cli_parse_args(2, legacy, &a);
    cr_assert(oc_cli_parse_failed());
    char *sub[] = {"oxidize-c", "prompt", "--exl3", "--model", "base.gguf"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse(5, sub, &ctx));
    cr_assert(oc_cli_parse_failed());
}

Test(cli, inkling_expert_type_requires_value)
{
    char *args[] = {"oxidize-c", "inkling-convert", "--expert-type", "--verbose"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse(3, args, &ctx));
    cr_assert(oc_cli_parse_failed());
    cr_assert(oc_cli_context_parse(4, args, &ctx));
    cr_assert(oc_cli_parse_failed());
    args[3] = "nv3";
    cr_assert(oc_cli_context_parse(4, args, &ctx));
    cr_assert_not(oc_cli_parse_failed());
    cr_assert_str_eq(ctx.expert_type, "nv3");
}

Test(cli, defaults_are_sensible)
{
    OcCliArgs a;
    oc_cli_args_defaults(&a);
    cr_assert_eq(a.n_predict, 128, "default n_predict");
    cr_assert_eq(a.top_k, 40, "default top_k");
    cr_assert_float_eq(a.top_p, 0.95f, 1e-6f, "default top_p");
    cr_assert_float_eq(a.repeat_penalty, 1.1f, 1e-6f, "default penalty");
    cr_assert_float_eq(a.temperature, 0.0f, 1e-6f, "default temp (greedy)");
    cr_assert_str_eq(a.numa, "none", "default numa");
    cr_assert_str_eq(a.host, "127.0.0.1", "default host");
    cr_assert_eq(a.port, 8080, "default port");
    cr_assert(a.model_path == NULL, "no default model");
}

Test(cli, parses_value_flags)
{
    char *argv[] = {"oxidize-c",
                    "--model", "model.gguf",
                    "--prompt", "hello",
                    "--n-predict", "50",
                    "--threads", "8",
                    "--numa", "interleave",
                    "--temperature", "0.7",
                    "--top-k", "10",
                    "--seed", "12345"};
    OcCliArgs a;
    oc_cli_parse_args(17, argv, &a);
    cr_assert_str_eq(a.model_path, "model.gguf");
    cr_assert_str_eq(a.prompt, "hello");
    cr_assert_eq(a.n_predict, 50);
    cr_assert_eq(a.threads, 8);
    cr_assert_str_eq(a.numa, "interleave");
    cr_assert_float_eq(a.temperature, 0.7f, 1e-4f);
    cr_assert_eq(a.top_k, 10);
    cr_assert_eq(a.seed, 12345ull);
}

Test(cli, parses_boolean_flags)
{
    char *argv[] = {"oxidize-c", "--auto", "--print-plan", "-v"};
    OcCliArgs a;
    oc_cli_parse_args(4, argv, &a);
    cr_assert(a.auto_tune, "--auto sets auto_tune");
    cr_assert(a.print_plan, "--print-plan sets print_plan");
    cr_assert(a.verbose, "-v sets verbose");
}

Test(cli, positional_prompt_when_no_prompt_flag)
{
    char *argv[] = {"oxidize-c", "--model", "m.gguf", "some prompt text"};
    OcCliArgs a;
    oc_cli_parse_args(4, argv, &a);
    cr_assert_str_eq(a.model_path, "m.gguf");
    cr_assert_str_eq(a.prompt, "some prompt text", "positional arg becomes prompt");
}

Test(cli, temp_short_alias_works)
{
    char *argv[] = {"oxidize-c", "--temp", "0.5"};
    OcCliArgs a;
    oc_cli_parse_args(3, argv, &a);
    cr_assert_float_eq(a.temperature, 0.5f, 1e-4f, "--temp aliases --temperature");
}

Test(cli, no_auto_flag)
{
    char *argv[] = {"oxidize-c", "--no-auto"};
    OcCliArgs a;
    oc_cli_parse_args(2, argv, &a);
    cr_assert(a.no_auto, "--no-auto sets no_auto");
    cr_assert_not(a.auto_tune, "auto_tune stays false");
}

Test(cli, help_and_version_flags)
{
    char *argv1[] = {"oxidize-c", "--help"};
    OcCliArgs a;
    oc_cli_parse_args(2, argv1, &a);
    cr_assert(a.show_help, "--help sets show_help");
    char *argv2[] = {"oxidize-c", "--version"};
    oc_cli_parse_args(2, argv2, &a);
    cr_assert(a.show_version, "--version sets show_version");
}

Test(cli, cuda_selftest_flag)
{
    char *argv[] = {"oxidize-c", "--cuda-selftest"};
    OcCliArgs a;
    oc_cli_parse_args(2, argv, &a);
    cr_assert(a.cuda_selftest);
}

Test(cli, unknown_double_dash_flag_is_ignored)
{
    /* Unknown --foo bar should NOT consume "bar" as a value, and should not
     * crash. It logs a warning and continues. */
    char *argv[] = {"oxidize-c", "--unknown-flag", "--model", "x.gguf"};
    OcCliArgs a;
    oc_cli_parse_args(4, argv, &a);
    cr_assert_str_eq(a.model_path, "x.gguf", "parsing continues after unknown flag");
}

Test(cli, serve_api_flag)
{
    char *argv[] = {"oxidize-c", "--serve-api", "--host", "0.0.0.0", "--port", "9999"};
    OcCliArgs a;
    oc_cli_parse_args(6, argv, &a);
    cr_assert(a.serve_api, "--serve-api sets serve_api");
    cr_assert_str_eq(a.host, "0.0.0.0");
    cr_assert_eq(a.port, 9999);
}

Test(cli, bench_parses_fixed_workload_flags)
{
    char *argv[] = {"oxidize-c", "bench", "--model", "m.gguf",
                    "--bench-prompt-tokens", "64",
                    "--bench-decode-tokens", "32", "--bench-no-eos",
                    "--bench-warmup", "2", "--bench-iters", "5"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse(13, argv, &ctx));
    cr_assert_eq(ctx.bench_prompt_tokens, 64);
    cr_assert_eq(ctx.bench_decode_tokens, 32);
    cr_assert(ctx.bench_no_eos);
    cr_assert_eq(ctx.bench_warmup, 2);
    cr_assert_eq(ctx.bench_iterations, 5);
}

Test(cli, parses_kv_type)
{
    char *argv[] = {"oxidize-c", "--model", "m.gguf", "--kv", "q8"};
    OcCliArgs a;
    oc_cli_parse_args(5, argv, &a);
    cr_assert_str_eq(a.kv_type, "q8");
}

Test(cli, parses_kv_compress)
{
    char *argv[] = {"oxidize-c", "--model", "m.gguf", "--kv-compress", "rotor"};
    OcCliArgs a;
    oc_cli_parse_args(5, argv, &a);
    cr_assert_str_eq(a.kv_compress, "rotor");
}

Test(cli, kv_compress_defaults_to_none)
{
    OcCliArgs a;
    oc_cli_args_defaults(&a);
    cr_assert(a.kv_compress == NULL, "default compressed KV is off");
}

Test(cli, subcommand_parses_kv_compress)
{
    char *argv[] = {"oxidize-c", "bench", "--model", "m.gguf",
                    "--kv-compress", "helix"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse(6, argv, &ctx));
    cr_assert_str_eq(ctx.kv_compress, "helix");
}

Test(cli, kv_compress_conflicts_with_cuda)
{
    cr_assert(oc_cli_cuda_conflicts_kv_compress("cuda", "rotor"));
    cr_assert(oc_cli_cuda_conflicts_kv_compress("cuda", "helix"));
    cr_assert(!oc_cli_cuda_conflicts_kv_compress("cuda", "none"));
    cr_assert(!oc_cli_cuda_conflicts_kv_compress("cuda", NULL));
    cr_assert(!oc_cli_cuda_conflicts_kv_compress("cpu", "rotor"));
    cr_assert(!oc_cli_cuda_conflicts_kv_compress(NULL, "helix"));
    cr_assert(oc_cli_kv_compress_enabled("rotor"));
    cr_assert(!oc_cli_kv_compress_enabled("none"));
    cr_assert(!oc_cli_kv_compress_enabled(NULL));
}

Test(cli, kv_compress_valid_names)
{
    cr_assert(oc_cli_kv_compress_valid(NULL));
    cr_assert(oc_cli_kv_compress_valid(""));
    cr_assert(oc_cli_kv_compress_valid("none"));
    cr_assert(oc_cli_kv_compress_valid("rotor"));
    cr_assert(oc_cli_kv_compress_valid("helix"));
    cr_assert(!oc_cli_kv_compress_valid("turbo"));
    cr_assert(!oc_cli_kv_compress_valid("ROTORS"));
}

Test(cli, kv_compress_reject_helper_matches_paths)
{
    cr_assert_eq(oc_cli_kv_compress_reject("cpu", "rotor", NULL), 0);
    cr_assert_eq(oc_cli_kv_compress_reject("cuda", "rotor", NULL), 1);
    cr_assert_eq(oc_cli_kv_compress_reject("cpu", "rotr", NULL), 1);
    cr_assert_eq(oc_cli_kv_compress_reject("cpu", "helix", "serve-realtime"),
                 1);
    cr_assert_eq(oc_cli_kv_compress_reject("cpu", "none", "serve"), 0);
}

Test(cli, command_name_identifies_serve_realtime)
{
    cr_assert_str_eq(oc_cli_command_name(OC_CLI_CMD_SERVE), "serve");
    cr_assert_str_eq(oc_cli_command_name(OC_CLI_CMD_SERVE_REALTIME),
                     "serve-realtime");
}

Test(cli, parses_edge0_stream_flags)
{
    char *argv[] = {"oxidize-c", "--model", "m.gguf",
                    "--stream-experts", "--expert-cache-mb", "512",
                    "--prerouter", "pre.safetensors",
                    "--lora", "lora.safetensors",
                    "--experts-per-tok", "4",
                    "--prerouter-prefetch"};
    OcCliArgs a;
    oc_cli_parse_args(13, argv, &a);
    cr_assert(a.stream_experts);
    cr_assert_eq(a.expert_cache_mb, 512);
    cr_assert_str_eq(a.prerouter_path, "pre.safetensors");
    cr_assert_str_eq(a.lora_path, "lora.safetensors");
    cr_assert_eq(a.experts_per_tok, 4);
    cr_assert(a.prerouter_prefetch);
}

Test(cli, parses_edge0_stream_flags_subcommand)
{
    char *argv[] = {"oxidize-c", "prompt", "--model", "m.gguf",
                    "--stream-experts", "--prerouter", "p.st",
                    "--experts-per-tok", "4",
                    "--lora", "lora.st",
                    "--expert-cache-mb", "256",
                    "--prerouter-prefetch"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse(14, argv, &ctx));
    cr_assert(ctx.stream_experts);
    cr_assert_str_eq(ctx.prerouter_path, "p.st");
    cr_assert_eq(ctx.experts_per_tok, 4);
    cr_assert_str_eq(ctx.lora_path, "lora.st");
    cr_assert_eq(ctx.expert_cache_mb, 256);
    cr_assert(ctx.prerouter_prefetch);
}

Test(cli, parses_prefill_chunk_size)
{
    char *argv[] = {"oxidize-c", "--prefill-chunk-size", "1024"};
    OcCliArgs a;
    oc_cli_parse_args(3, argv, &a);
    cr_assert_eq(a.prefill_chunk_size, 1024u);
}

Test(cli, context_parses_prefill_chunk_size)
{
    char *argv[] = {"oxidize-c", "serve", "--prefill-chunk-size", "1024"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse(4, argv, &ctx));
    cr_assert_eq(ctx.prefill_chunk_size, 1024u);
}

Test(cli, rejects_invalid_prefill_chunk_size)
{
    char *argv[] = {"oxidize-c", "--prefill-chunk-size", "notanumber"};
    OcCliArgs a;
    oc_cli_parse_args(3, argv, &a);
    cr_assert_eq(a.prefill_chunk_size, 0u);

    char *neg[] = {"oxidize-c", "--prefill-chunk-size", "-1"};
    oc_cli_parse_args(3, neg, &a);
    cr_assert_eq(a.prefill_chunk_size, 0u);

    char *partial[] = {"oxidize-c", "--prefill-chunk-size", "1024abc"};
    oc_cli_parse_args(3, partial, &a);
    cr_assert_eq(a.prefill_chunk_size, 0u);

    char *overflow[] = {"oxidize-c", "--prefill-chunk-size", "4294967296"};
    oc_cli_parse_args(3, overflow, &a);
    cr_assert_eq(a.prefill_chunk_size, 0u);

    char *ws[] = {"oxidize-c", "--prefill-chunk-size", " 1024"};
    oc_cli_parse_args(3, ws, &a);
    cr_assert_eq(a.prefill_chunk_size, 0u);
}

Test(cli, context_rejects_invalid_prefill_chunk_size)
{
    char *argv[] = {"oxidize-c", "serve", "--prefill-chunk-size", "4294967296"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse(4, argv, &ctx));
    cr_assert_eq(ctx.prefill_chunk_size, 0u);
}

Test(cli, context_prefill_chunk_size_is_append_only)
{
    const size_t order[] = {
        offsetof(OcCliContext, command),
        offsetof(OcCliContext, output_format),
        offsetof(OcCliContext, verbose),
        offsetof(OcCliContext, model_path),
        offsetof(OcCliContext, prompt),
        offsetof(OcCliContext, prompt_file),
        offsetof(OcCliContext, n_predict),
        offsetof(OcCliContext, n_ctx),
        offsetof(OcCliContext, threads),
        offsetof(OcCliContext, numa),
        offsetof(OcCliContext, auto_tune),
        offsetof(OcCliContext, no_auto),
        offsetof(OcCliContext, temperature),
        offsetof(OcCliContext, top_k),
        offsetof(OcCliContext, top_p),
        offsetof(OcCliContext, repeat_penalty),
        offsetof(OcCliContext, seed),
        offsetof(OcCliContext, min_p),
        offsetof(OcCliContext, mirostat_tau),
        offsetof(OcCliContext, mirostat_eta),
        offsetof(OcCliContext, backend),
        offsetof(OcCliContext, kv_type),
        offsetof(OcCliContext, kv_compress),
        offsetof(OcCliContext, host),
        offsetof(OcCliContext, port),
        offsetof(OcCliContext, api_key),
        offsetof(OcCliContext, rate_limit_rpm),
        offsetof(OcCliContext, cors_origin),
        offsetof(OcCliContext, bench_iterations),
        offsetof(OcCliContext, bench_warmup),
        offsetof(OcCliContext, bench_tokens),
        offsetof(OcCliContext, bench_prompt_tokens),
        offsetof(OcCliContext, bench_decode_tokens),
        offsetof(OcCliContext, bench_no_eos),
        offsetof(OcCliContext, bench_lm_materialize),
        offsetof(OcCliContext, bench_iters_set),
        offsetof(OcCliContext, bench_warmup_set),
        offsetof(OcCliContext, threads_set),
        offsetof(OcCliContext, input_path),
        offsetof(OcCliContext, output_path),
        offsetof(OcCliContext, target_type),
        offsetof(OcCliContext, arch),
        offsetof(OcCliContext, merge_strategy),
        offsetof(OcCliContext, merge_slerp_t),
        offsetof(OcCliContext, merge_density),
        offsetof(OcCliContext, prune_sparsity),
        offsetof(OcCliContext, prune_strategy),
        offsetof(OcCliContext, dataset_path),
        offsetof(OcCliContext, output_dir),
        offsetof(OcCliContext, resume_from),
        offsetof(OcCliContext, ft_strategy),
        offsetof(OcCliContext, lora_rank),
        offsetof(OcCliContext, lora_alpha),
        offsetof(OcCliContext, epochs),
        offsetof(OcCliContext, batch_size),
        offsetof(OcCliContext, learning_rate),
        offsetof(OcCliContext, hf_repo),
        offsetof(OcCliContext, hf_file),
        offsetof(OcCliContext, cache_dir),
        offsetof(OcCliContext, ppl_max_tokens),
        offsetof(OcCliContext, token_ids_str),
        offsetof(OcCliContext, tokens_no_special),
        offsetof(OcCliContext, stream_experts),
        offsetof(OcCliContext, expert_cache_mb),
        offsetof(OcCliContext, prerouter_path),
        offsetof(OcCliContext, lora_path),
        offsetof(OcCliContext, experts_per_tok),
        offsetof(OcCliContext, prerouter_prefetch),
        offsetof(OcCliContext, prefill_chunk_size),
        offsetof(OcCliContext, mtp_model),
        offsetof(OcCliContext, mtp),
        offsetof(OcCliContext, chat),
        offsetof(OcCliContext, exl3_path),
        offsetof(OcCliContext, gpu),
        offsetof(OcCliContext, draft_path),
        offsetof(OcCliContext, draft_out),
        offsetof(OcCliContext, draft_max),
        offsetof(OcCliContext, draft_p_min),
        offsetof(OcCliContext, lm_type),
        offsetof(OcCliContext, draft_type),
        offsetof(OcCliContext, effort),
        offsetof(OcCliContext, expert_type),
        offsetof(OcCliContext, draft_tokens),
        offsetof(OcCliContext, draft_model),
        offsetof(OcCliContext, spec_type),
        offsetof(OcCliContext, reasoning_effort),
    };
    for (size_t i = 1; i < sizeof(order) / sizeof(order[0]); i++) {
        cr_assert(order[i] > order[i - 1],
                  "OcCliContext member %zu is not after the previous field",
                  i);
    }
}

Test(cli, dflash2_bench_keeps_the_assistant_separate_from_the_target)
{
    char *args[] = {"oxidize-c", "bench", "--model", "target.gguf", "--backend", "cuda",
                    "--spec-type", "dflash2", "--draft-tokens", "16", "--draft-model", "assistant"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse(12, args, &ctx));
    cr_assert_not(oc_cli_parse_failed());
    cr_assert_str_eq(ctx.model_path, "target.gguf");
    cr_assert_str_eq(ctx.draft_model, "assistant");
    cr_assert_str_eq(ctx.spec_type, "dflash2");
    cr_assert_eq(ctx.draft_tokens, 16);
    cr_assert(oc_cli_context_parse(11, args, &ctx));
    cr_assert(oc_cli_parse_failed());
}

Test(cli, glimmer_effort_needs_a_chat_prompt_and_value)
{
    char *argv[] = {"oxidize-c", "bench", "--reasoning-effort", "low", "--chat"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse(5, argv, &ctx));
    cr_assert_not(oc_cli_parse_failed());
    cr_assert_str_eq(ctx.reasoning_effort, "low");
    cr_assert(oc_cli_context_parse(4, argv, &ctx));
    cr_assert(oc_cli_parse_failed());
    cr_assert(oc_cli_context_parse(3, argv, &ctx));
    cr_assert(oc_cli_parse_failed());
}

Test(cli, draft_tokens_requires_a_valid_block_size)
{
    char *args[] = {"oxidize-c", "prompt", "--mtp", "--draft-tokens", "4"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse(5, args, &ctx));
    cr_assert_not(oc_cli_parse_failed());
    cr_assert_eq(ctx.draft_tokens, 4);
    cr_assert(oc_cli_context_parse(4, args, &ctx));
    cr_assert(oc_cli_parse_failed());
    args[4] = "17";
    cr_assert(oc_cli_context_parse(5, args, &ctx));
    cr_assert(oc_cli_parse_failed());
}

Test(cli, context_parses_mtp_and_chat)
{
    char *argv[] = {"oxidize-c", "prompt", "--mtp", "--chat",
                    "--mtp-model", "head.gguf", "--prompt", "hi"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse(8, argv, &ctx));
    cr_assert(ctx.mtp);
    cr_assert(ctx.chat);
    cr_assert_str_eq(ctx.mtp_model, "head.gguf");
    cr_assert_str_eq(ctx.prompt, "hi");
    cr_assert_not(oc_cli_parse_failed());
}

Test(cli, rejects_malformed_rq_counts)
{
    char *argv[] = {"oxidize-c", "--kv-k-bits", "abc"};
    OcCliArgs a;
    oc_cli_parse_args(3, argv, &a);
    cr_assert(oc_cli_parse_failed());

    char *sinks[] = {"oxidize-c", "serve", "--kv-sinks", "12abc"};
    OcCliContext ctx;
    cr_assert(oc_cli_context_parse(4, sinks, &ctx));
    cr_assert(oc_cli_parse_failed());
}
