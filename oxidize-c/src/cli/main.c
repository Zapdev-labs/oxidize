/* strdup is POSIX.1-2008; needs _POSIX_C_SOURCE to be declared. Must be
 * the first non-comment thing in the file, before any system header. */
#define _POSIX_C_SOURCE 200809L

/*
 * main.c — oxidize-c CLI entry point.
 *
 * Implements the `cli-flags-modes` feature: flag parsing, prompt/prefill
 * generation, and scaffolds for --serve-api / --print-plan / --auto.
 *
 * Wires oc_llama_load → oc_tokenizer_load_from_gguf → oc_llama_session_init
 * → encode(prompt) → prefill forward loop → sample → decode → print, looping
 * until --n-predict tokens are emitted or EOS is reached.
 *
 * Flag set mirrors the Rust `oxidize-cli` conventions and the learned user
 * preferences (--numa, --auto/--no-auto, --print-plan, --serve-api,
 * --threads). --threads/--numa override the autotune plan and are applied
 * by oc_autotune_apply_thread_numa().
 */
#include "oxidize/activation.h"   /* ensure link for forward deps */
#include "oxidize/autotune.h"
#include "oxidize/parallel.h"
#include "oxidize/version.h"
#include "oxidize/chat.h"
#include "oxidize/cli_commands.h"
#include "oxidize/cuda.h"
#include "oxidize/cuda_muse.h"
#include "oxidize/dspark.h"
#include "oxidize/error.h"
#include "oxidize/expert_stream.h"
#include "oxidize/exl3_overlay.h"
#include "oxidize/gguf.h"
#include "oxidize/http.h"
#include "oxidize/llama.h"
#include "oxidize/log.h"
#include "oxidize/oc.h"
#include "oxidize/openai.h"
#include "oxidize/perplexity.h"
#include "oxidize/quantize_tool.h"
#include "oxidize/qwen4_vk.h"
#include "oxidize/sampling.h"
#include "oxidize/tokenizer.h"
#include "oxidize/util/clock.h"

#include "args.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Kept as an alias so the existing call sites read unchanged; the value
 * itself lives in version.h, shared with the server's /openapi.json. */
#define OC_CLI_VERSION OC_VERSION

/* Apply the context cap to an already-loaded model. `requested` is the --ctx
 * value (0 = use the default cap). Shared by every path in this file that
 * loads a model; the server especially needs it, because a session — and so a
 * full KV cache — is created per request. */
static void cap_model_ctx(OcLlamaModel *model, uint32_t requested)
{
    if (model == NULL || model->cfg.n_ctx == 0) return;
    uint32_t want = requested > 0 ? requested : OC_CLI_DEFAULT_MAX_CTX;
    if (want >= model->cfg.n_ctx) return;
    oc_log(OC_LOG_INFO, "ctx: capping context %u -> %u%s",
           model->cfg.n_ctx, want,
           requested > 0 ? "" : " (default; --ctx N to change)");
    model->cfg.n_ctx = want;
}

/* The Muse CUDA engine owns its own KV storage sized from --ctx, so it must
 * not inherit the CPU-oriented default cap: a native Muse checkpoint with no
 * --ctx keeps the model's advertised length (up to 1M). */
static uint32_t muse_ctx(const OcCliArgs *args, const OcLlamaModel *model)
{
    uint32_t want = args->n_ctx > 0 ? args->n_ctx : model->cfg.n_ctx;
    if (want == 0) want = OC_CLI_DEFAULT_MAX_CTX;
    if (model->cfg.n_ctx > 0 && want > model->cfg.n_ctx) want = model->cfg.n_ctx;
    return want;
}

/* True when this invocation must run on the dedicated Muse CUDA engine:
 * a native EXL3 Muse Glimmer checkpoint with --backend cuda. Anything else
 * keeps its existing path. */
static bool muse_cuda_path(const char *model_path, const char *backend,
                           const OcLlamaModel *model)
{
    return backend && strcmp(backend, "cuda") == 0 &&
           oc_cli_native_model_path(model_path) &&
           model->arch == OC_ARCH_MUSE_GLIMMER;
}

/* Prompt special-token policy for generation: Muse checkpoints set
 * tokenizer.ggml.add_bos_token (their HF post-processor inserts
 * <|begin_of_text|>), so honor it; otherwise keep the historical default. */
static OcSpecialTokenPolicy prompt_policy(const OcTokenizer *tok)
{
    if (tok->has_add_bos_token && tok->add_bos_token) return OC_TOK_ADD_BOS;
    if (oc_tokenizer_add_bos_default(tok)) return OC_TOK_ADD_BOS;
    return OC_TOK_DEFAULT;
}

/* Render one user turn for --chat. Muse uses OC_CHAT_MUSE, every other
 * architecture keeps the GGUF-detected template. */
static OcError render_chat_prompt(const OcLlamaModel *model,
                                  const char *prompt, char **out)
{
    *out = NULL;
    OcChatMessage msg = { "user", prompt };
    if (model->arch == OC_ARCH_MUSE_GLIMMER) {
        const char *roles[] = { msg.role };
        const char *contents[] = { msg.content };
        /* The preamble is fixed text and the turn is the prompt plus
         * delimiters, so the prompt length bounds the render. */
        const size_t cap = strlen(prompt) + 4096;
        char *buf = malloc(cap);
        if (!buf) return OC_ERR_OOM;
        size_t n = oc_chat_render_messages(OC_CHAT_MUSE, roles, contents, 1,
                                           buf, cap);
        if (n == 0) { free(buf); return OC_ERR_INVALID_ARG; }
        *out = buf;
        return OC_OK;
    }
    return oc_tokenizer_apply_chat_template(
        &msg, 1, oc_tokenizer_detect_template(&model->gguf.unified), true, out);
}

/* Size and start the compute pool. Called once, early, so that every mode —
 * generation, bench, serve, and the subcommands — gets a threaded forward
 * pass; previously only the autotune path touched threading and the forward
 * pass ran on a single core regardless.
 *
 * Default is physical cores, not logical: these kernels are memory-bandwidth
 * bound, so the second SMT thread on a core mostly adds contention. --threads
 * overrides, and --auto may refine it later once the model is fingerprinted. */
static void init_compute_threads(int requested)
{
    size_t n;
    if (requested > 0) {
        n = (size_t)requested;
    } else {
        OcCpuInfo cpu;
        if (oc_autotune_detect_cpu(&cpu) == OC_OK && cpu.physical_cores > 0) {
            n = cpu.physical_cores;
        } else {
            n = 0;   /* let the pool ask the OS */
        }
    }
    if (oc_parallel_set_threads(n) != OC_OK) {
        oc_log(OC_LOG_WARN, "parallel: pool init failed; running inline");
        return;
    }
    oc_log(OC_LOG_INFO, "parallel: %zu compute threads",
           oc_parallel_n_threads());
}

/* Flag parsing + OcCliArgs live in args.c (extracted for testability). */

static void print_help(void)
{
    printf(
"oxidize-c v%s — dependency-free C11 LLM inference\n"
"\n"
"USAGE:\n"
"  oxidize-c --model <path.gguf> --prompt \"text\" [OPTIONS]\n"
"\n"
"OPTIONS:\n"
"  --model PATH           GGUF file or native EXL3 checkpoint directory/file\n"
"  --exl3 PATH            EXL3 SafeTensors file/directory over matching GGUF (CPU)\n"
"  --prompt TEXT          Prompt text (also accepted as positional arg)\n"
"  --prompt-file PATH     Read prompt from a file\n"
"  --n-predict N          Max tokens to generate (default 128)\n"
"  --ctx N                Cap KV context below the model's advertised length\n"
"  --kv, --kv-type T      f32 | q8 | rq | rq:K,V  KV cache type (default:\n"
"                         q8 when ctx>=8192, rq when ctx>=131072)\n"
"  --kv-k-bits N          RQ key bits 2..4 (default 3)\n"
"  --kv-v-bits N          RQ value bits 2..4 (default 3)\n"
"  --kv-window N          RQ exact int8 window of recent tokens (default 1024, 0 = off)\n"
"  --kv-sinks N           RQ exact int8 attention-sink tokens (0 = off)\n"
"  --kv-compress MODE     none | rotor | helix (default none)\n"
"  --prefill-chunk-size N Prefill chunk (0 = unset; --auto may fill this)\n"
"  --threads N            CPU thread hint (0 = auto)\n"
"  --numa MODE            single | interleave | none (default none)\n"
"  --auto                 Enable autotune (detect + plan)\n"
"  --no-auto              Disable autotune\n"
"  --print-plan           Print the autotune plan and exit\n"
"  --serve-api            Start the OpenAI-compatible HTTP server\n"
"  --host HOST            Server bind host (default 127.0.0.1)\n"
"  --port PORT            Server bind port (default 8080)\n"
"  --api-key KEY          Require `Authorization: Bearer KEY` (default off)\n"
"  --rate-limit N         Per-IP request/minute cap (default off)\n"
"  --cors-origin ORIGIN   Send CORS headers for ORIGIN (default off)\n"
"  --temperature T        Sampling temperature (0 = greedy, default 0)\n"
"  --top-k K              Top-K sampling (default 40, 0 = disabled)\n"
"  --top-p P              Top-P / nucleus (default 0.95)\n"
"  --repeat-penalty P     Repeat penalty (default 1.1; --mtp forces 1)\n"
"  --seed S               Sampling seed (default 0)\n"
"  --draft-model PATH     Draft/DFlash2 checkpoint for speculative decoding\n"
"  --draft-tokens K       Draft tokens per step (MTP/dspark block size)\n"
"  --spec-type T          none | mtp | dspark (default: auto)\n"
"  --mtp-model PATH       K2 nextn MTP sidecar GGUF\n"
"  --mtp                  Enable K2 MTP speculative decoding\n"
"  --chat                 Wrap --prompt as one user turn (chat template)\n"
"  --backend B            cpu | cuda (native Muse EXL3 on CUDA: --backend cuda)\n"
"  --gpu                  Offload the qwen4exp output head to Vulkan\n"
"  --stream-experts       Stream MoE experts from disk\n"
"  --expert-cache-mb N    Expert cache budget (0 = kernel-managed)\n"
"  --prerouter PATH       Prerouter weights\n"
"  --prerouter-prefetch   Prefetch prerouter weights\n"
"  --lora PATH            LoRA adapter\n"
"  --experts-per-tok N    Override experts per token\n"
"  --bench                Benchmark mode\n"
"  --bench-iters N        Benchmark iterations (default 3)\n"
"  --perplexity, --ppl    Perplexity mode\n"
"  --inspect              Print model metadata and exit\n"
"  --cuda-selftest        Run the CUDA self-test and exit\n"
"  --quantize PATH        Quantize the given GGUF\n"
"  --output PATH          Quantized output path\n"
"  --quant-type TYPE      Target quant type (default Q4_K_M)\n"
"  --verbose, -v          Debug logging\n"
"  --version              Print version and exit\n"
"  --help, -h             This help\n",
    OC_CLI_VERSION);
}

static uint32_t clamp_experts_per_tok(const OcLlamaModel *model, uint32_t k)
{
    uint32_t max = model->cfg.num_experts + model->cfg.zero_expert_count;
    if (max == 0) return k;
    return k > max ? max : k;
}

/* ─── Muse Glimmer CUDA engine ─────────────────────────────────────────── */

static bool muse_stdout_cb(const char *text, void *user)
{
    (void)user;
    fputs(text, stdout);
    fflush(stdout);
    return true;
}

/* Run the Muse engine once for a CLI invocation, then release it. */
static OcError muse_cli_run(const OcCliArgs *args, const OcLlamaModel *model,
                            const OcTokenizer *tok, const char *prompt)
{
    OcMuseGpuOptions mo;
    memset(&mo, 0, sizeof(mo));
    mo.n_ctx = muse_ctx(args, model);
    mo.draft_dir = args->draft_model;
    mo.draft_block = args->draft_tokens;
    mo.log = args->verbose ? 1 : 0;
    OcMuseGpu *muse = NULL;
    OcError e = oc_muse_gpu_init(&muse, model, &mo);
    if (e != OC_OK) {
        fprintf(stderr, "error: muse CUDA engine init failed (%s)\n",
                oc_error_msg(e));
        return e;
    }
    oc_log(OC_LOG_INFO, "muse: ctx %u%s%s", mo.n_ctx,
           args->draft_model ? ", draft " : "",
           args->draft_model ? args->draft_model : "");
    uint32_t *ids = NULL;
    size_t n_ids = 0, generated = 0;
    e = oc_tokenizer_encode(tok, prompt, prompt_policy(tok), &ids, &n_ids);
    if (e == OC_OK)
        e = oc_muse_generate_answer(muse, tok, prompt, ids, n_ids,
                                    (size_t)args->n_predict, &generated, muse_stdout_cb, NULL);
    free(ids);
    if (e == OC_OK) fputs("\n", stdout);
    else fprintf(stderr, "error: muse generation failed (%s)\n", oc_error_msg(e));
    oc_muse_gpu_free(muse);
    return e;
}

/* ─── generation ───────────────────────────────────────────────────────── */

static OcError run_generation(const OcCliArgs *args)
{
    char *file_prompt = NULL;
    const char *prompt = args->prompt;
    if (prompt == NULL && args->prompt_file != NULL) {
        FILE *pf = fopen(args->prompt_file, "rb");
        if (pf == NULL) {
            fprintf(stderr, "error: cannot open prompt file %s\n", args->prompt_file);
            return OC_ERR_INVALID_ARG;
        }
        fseek(pf, 0, SEEK_END);
        long size = ftell(pf);
        fseek(pf, 0, SEEK_SET);
        if (size < 0) { fclose(pf); return OC_ERR_INVALID_ARG; }
        file_prompt = malloc((size_t)size + 1);
        if (!file_prompt) { fclose(pf); return OC_ERR_OOM; }
        size_t got = fread(file_prompt, 1, (size_t)size, pf);
        fclose(pf);
        file_prompt[got] = '\0';
        prompt = file_prompt;
    }
    if (prompt == NULL) prompt = "";

    oc_log(OC_LOG_INFO, "loading model: %s", args->model_path);
    OcLlamaModel model;
    unsigned load_flags = args->stream_experts ? OC_LLAMA_LOAD_STREAM : 0u;
    OcError e = oc_llama_load_flags(args->model_path, load_flags, &model);
    if (e != OC_OK) {
        fprintf(stderr, "error: failed to load model (%s)\n", oc_error_msg(e));
        free(file_prompt);
        return e;
    }
    if (args->exl3_path) {
        e = oc_llama_load_exl3(&model, args->exl3_path);
        if (e != OC_OK) {
            fprintf(stderr, "error: EXL3 overlay failed (%s)\n", oc_error_msg(e));
            oc_llama_free(&model);
            free(file_prompt);
            return e;
        }
    }
    if (args->mtp_model != NULL) {
        e = oc_llama_load_mtp_sidecar(&model, args->mtp_model);
        if (e != OC_OK) {
            fprintf(stderr, "error: failed to load MTP head %s (%s)\n",
                    args->mtp_model, oc_error_msg(e));
            oc_llama_free(&model);
            free(file_prompt);
            return e;
        }
    }

    /* Clamp the context before anything sizes a KV cache off it. Models now
     * advertise context lengths far beyond what their cache can occupy:
     * Gemma 4 reports 262144, which at its 4096-element KV row needs 515 GB
     * of f32 cache. Never raise it above the model's own value — the RoPE
     * tables and the cache indexing both assume positions stay in range. */
    /* Without --ctx, fall back to OC_CLI_DEFAULT_MAX_CTX rather than the
     * advertised value. Defaulting to the model's own number means an 8B
     * Llama-3.1 tries to allocate 34 GB of KV cache before emitting a token,
     * which is the difference between "slow" and "unusable". */
    const bool muse_cuda = muse_cuda_path(args->model_path, args->backend, &model);
    if (!muse_cuda) cap_model_ctx(&model, args->n_ctx);
    if (args->experts_per_tok > 0 && model.cfg.num_experts > 0) {
        uint32_t k = clamp_experts_per_tok(&model, args->experts_per_tok);
        oc_log(OC_LOG_INFO, "moe: experts-per-tok %u -> %u",
               model.cfg.num_experts_per_tok, k);
        model.cfg.num_experts_per_tok = k;
    }

    /* Autotune plan is computed before CUDA so hopper flags can be stored
     * on the CUDA context. Explicit --threads/--numa still win. */
    OcCpuInfo cpu;
    OcModelFingerprint fp;
    OcTuningPlan plan;
    memset(&plan, 0, sizeof(plan));
    bool have_plan = false;
    if (oc_autotune_detect_cpu(&cpu) == OC_OK &&
        model.gguf.n_shards > 0 &&
        oc_autotune_fingerprint_gguf(&model.gguf, &fp) == OC_OK) {
        plan = oc_autotune_plan(&cpu, &fp);
        have_plan = true;
    }

    /* CUDA backend: upload weights to GPU and use GPU forward path. */
    bool use_cuda = (args->backend && strcmp(args->backend, "cuda") == 0);
    if (use_cuda && (args->stream_experts || args->prerouter_path ||
                     args->lora_path)) {
        fprintf(stderr,
                "error: --stream-experts, --prerouter, and --lora require "
                "--backend cpu\n");
        oc_llama_free(&model);
        free(file_prompt);
        return OC_ERR_INVALID_ARG;
    }
    OcCudaContext cuda_ctx;
    memset(&cuda_ctx, 0, sizeof(cuda_ctx));
    if (use_cuda && !muse_cuda) {
        if (!oc_cuda_available()) {
            fprintf(stderr, "error: CUDA not available (compiled without OC_CUDA or no GPU)\n");
            oc_llama_free(&model);
            free(file_prompt);
            return OC_ERR_BACKEND;
        }
        e = oc_cuda_init(&cuda_ctx, &model);
        if (e != OC_OK) {
            fprintf(stderr, "error: CUDA init failed (%s), falling back to CPU\n",
                    oc_error_msg(e));
            use_cuda = false;
        } else {
            if (have_plan && args->auto_tune) {
                cuda_ctx.cuda_graphs = plan.cuda_graphs;
                cuda_ctx.persistent_decode_kernels = plan.persistent_decode_kernels;
                if (plan.cuda_graphs || plan.persistent_decode_kernels) {
                    oc_log(OC_LOG_INFO,
                           "cuda: graphs=%s persistent_decode=%s "
                           "(flags stored; no graph capture runtime)",
                           plan.cuda_graphs ? "yes" : "no",
                           plan.persistent_decode_kernels ? "yes" : "no");
                }
            }
            oc_log(OC_LOG_INFO, "cuda: model uploaded to GPU, using CUDA forward");
        }
    }

    if (have_plan && args->auto_tune && !use_cuda)
        oc_autotune_clear_gpu_runtime(&plan);

    if (have_plan && (args->auto_tune || args->threads > 0 ||
        (args->numa && strcmp(args->numa, "none") != 0))) {
        if (args->auto_tune && !args->stream_experts)
            oc_autotune_apply(&plan, &model.gguf);
        oc_autotune_apply_thread_numa(&plan, &cpu,
                                     args->stream_experts ? NULL : &model.gguf,
                                     args->threads, args->numa, args->auto_tune,
                                     true);
    }

    if (args->stream_experts) {
        OcExpertStreamConfig scfg;
        oc_expert_stream_config_init(&scfg);
        if (args->expert_cache_mb > 0) {
            scfg.cache_bytes = (uint64_t)args->expert_cache_mb << 20;
        } else {
            /* No explicit budget: disable residency tracking and reclaim.
             * Expert spans are clean file-backed pages — the kernel's LRU
             * already evicts them under pressure, and it makes strictly
             * better keep/drop decisions than the pool's FIFO cap (which
             * measured slower: it discards pages the kernel would keep). */
            scfg.cache_bytes = UINT64_MAX;
        }
        e = oc_llama_enable_expert_stream(&model, &scfg);
        if (e != OC_OK) {
            fprintf(stderr, "error: expert stream init failed (%s)\n",
                    oc_error_msg(e));
            oc_llama_free(&model);
            free(file_prompt);
            return e;
        }
    }

    /* Tokenizer (loaded from the same GGUF metadata). */
    OcTokenizer tok;
    e = oc_tokenizer_load_from_gguf(&model.gguf.unified, &tok);
    if (e != OC_OK) {
        fprintf(stderr, "error: tokenizer load failed (%s)\n", oc_error_msg(e));
        oc_llama_free(&model);
        free(file_prompt);
        return e;
    }

    char *chat_prompt = NULL;
    if (args->chat) {
        e = render_chat_prompt(&model, prompt, &chat_prompt);
        if (e == OC_OK) prompt = chat_prompt;
    }

    /* Native EXL3 Muse Glimmer on CUDA: the dedicated GPU engine owns
     * prefill and decode (DFlash2 speculation when --draft-model is set).
     * oc_cuda_init refuses EXL3 overlays, so this is a separate path, never
     * a fallback to the CPU session. */
    if (muse_cuda) {
        e = muse_cli_run(args, &model, &tok, prompt);
        free(chat_prompt);
        oc_tokenizer_free(&tok);
        oc_llama_free(&model);
        free(file_prompt);
        return e;
    }

    OcLlamaSession sess;
    OcKvCacheType kv = oc_llama_select_kv_type(model.cfg.n_ctx, args->kv_type);
    if (!oc_cli_kv_compress_enabled(args->kv_compress) &&
        args->auto_tune && args->kv_type == NULL && have_plan &&
        plan.kv_turboquant)
        kv = plan.kv_cache;
    e = oc_llama_session_init_with_compress(&model, &sess, kv, args->kv_compress);
    if (e != OC_OK) {
        fprintf(stderr, "error: session init failed (%s)\n", oc_error_msg(e));
        free(chat_prompt);
        oc_tokenizer_free(&tok);
        oc_llama_free(&model);
        free(file_prompt);
        return e;
    }

    /* qwen4exp: --gpu offloads the output head to Vulkan (prototype; the
     * rest of the model stays on the CPU). */
    if (args->gpu && !use_cuda && model.cfg.is_qwen4exp) {
        OcError ge = oc_q4_vk_attach(&sess);
        if (ge != OC_OK)
            oc_log(OC_LOG_WARN, "gpu: qwen4exp head offload unavailable (%s)",
                   oc_error_msg(ge));
    }

    /* K2-Horizon MTP is opt-in (--mtp or --spec-type mtp): with the current
     * head it is not faster than plain decode on CPU (see oc_llama_mtp_step
     * docs). Greedy only. The default repeat penalty is 1.1, which would
     * otherwise disable MTP; force 1 so --mtp actually runs. Verify compares
     * raw argmaxes, so a non-zero temperature still opts out. */
    float repeat_penalty = args->repeat_penalty;
    bool k2_mtp = false;
    const bool want_k2_mtp = (model.cfg.is_k2 || model.cfg.is_qwen4exp) &&
        oc_llama_mtp_present(&model) &&
        (args->mtp || (args->spec_type && strcmp(args->spec_type, "mtp") == 0));
    if (want_k2_mtp) {
        if (use_cuda || args->temperature > 0.0f) {
            oc_log(OC_LOG_WARN, "mtp: needs CPU greedy decoding "
                   "(--temperature 0); decoding without it");
        } else if (oc_llama_mtp_enable(&sess, true) == OC_OK) {
            k2_mtp = true;
        } else {
            oc_log(OC_LOG_WARN, "mtp: could not enable (compressed KV?)");
        }
    }
    /* Only override the user's penalty once MTP is actually on; when it
     * stays off, plain sampling keeps --repeat-penalty as given. */
    if (k2_mtp && repeat_penalty != 1.0f) {
        oc_log(OC_LOG_WARN, "mtp: forcing --repeat-penalty 1 (was %.3f)",
               repeat_penalty);
        repeat_penalty = 1.0f;
    }

    if (args->prerouter_path) {
        e = oc_llama_session_load_prerouter(&sess, args->prerouter_path,
                                            !args->prerouter_prefetch);
        if (e != OC_OK) {
            fprintf(stderr, "error: prerouter load failed (%s)\n",
                    oc_error_msg(e));
            oc_llama_session_free(&sess);
            free(chat_prompt);
            oc_tokenizer_free(&tok);
            oc_llama_free(&model);
            free(file_prompt);
            return e;
        }
    }
    if (args->lora_path) {
        e = oc_llama_session_load_lora(&sess, args->lora_path);
        if (e != OC_OK) {
            fprintf(stderr, "error: lora load failed (%s)\n",
                    oc_error_msg(e));
            oc_llama_session_free(&sess);
            free(chat_prompt);
            oc_tokenizer_free(&tok);
            oc_llama_free(&model);
            free(file_prompt);
            return e;
        }
    }

    /* Encode prompt. */
    uint32_t *ids = NULL;
    size_t n_ids = 0;
    OcSpecialTokenPolicy policy = prompt_policy(&tok);
    if (e == OC_OK) e = oc_tokenizer_encode(&tok, prompt, policy, &ids, &n_ids);
    free(chat_prompt);
    if (e != OC_OK || n_ids == 0) {
        fprintf(stderr, "error: prompt encode failed (%s)\n", oc_error_msg(e));
        oc_llama_session_free(&sess);
        oc_tokenizer_free(&tok);
        oc_llama_free(&model);
        free(file_prompt);
        return e != OC_OK ? e : OC_ERR_TOKENIZER;
    }

    oc_log(OC_LOG_INFO, "prompt: %zu tokens, generating up to %d",
           n_ids, args->n_predict);

    /* Build sampler config. */
    OcSamplerConfig scfg = OC_SAMPLER_DEFAULT;
    scfg.temperature    = args->temperature;
    scfg.repeat_penalty = repeat_penalty;
    scfg.seed           = args->seed;
    scfg.min_p = args->min_p;
    scfg.tau = args->mirostat_tau;
    scfg.eta = args->mirostat_eta;
    scfg.mu = 2.0f * args->mirostat_tau;
    if (args->temperature <= 0.0f) {
        scfg.type = OC_SAMPLER_GREEDY;
    } else if (args->mirostat_tau > 0.0f) {
        scfg.type = OC_SAMPLER_MIROSTAT_V2;
    } else if (args->min_p > 0.0f) {
        scfg.type = OC_SAMPLER_MIN_P;
    } else if (args->top_k > 0) {
        scfg.type   = OC_SAMPLER_TOP_K;
        scfg.top_k  = args->top_k;
        scfg.top_p  = args->top_p;
    } else {
        scfg.type   = OC_SAMPLER_TOP_P;
        scfg.top_k  = 0;
        scfg.top_p  = args->top_p;
    }

    /* Recent-token ring buffer for repeat penalty (last 64 tokens). */
    #define RECENT_CAP 64
    uint32_t recent[RECENT_CAP];
    size_t recent_len = 0;

    /* CUDA fast path: whole-token device-resident decode + batched prefill.
     * Greedy-without-penalty additionally keeps the sampling on the GPU —
     * a repeat-penalized greedy still computes on the fast path but samples
     * on the host so the penalty sees the logits. */
    const bool fast_cuda = use_cuda && oc_cuda_fast_supported(&cuda_ctx);
    const bool fast_greedy = fast_cuda &&
        scfg.type == OC_SAMPLER_GREEDY && repeat_penalty == 1.0f;
    if (fast_cuda) {
        oc_log(OC_LOG_INFO, "cuda: fast path%s",
               fast_greedy ? " (device-resident greedy decode)"
                           : " (batched prefill, host sampling)");
    }

    /* Prefill. Every prompt token is known up front, so on CPU they go
     * through oc_llama_prefill(), which pushes a chunk of them through each
     * weight matrix together instead of sweeping the whole model once per
     * token. The last token's logits seed the generation loop.
     *
     * The CUDA path keeps the per-token loop: its forward already uploads the
     * weights once and the batched CPU scratch would not help it. Hopper
     * chunked_prefill_tokens is a CPU/OpenAI scheduler knob; there is no
     * CUDA batched prefill runtime. */
    float *logits = sess.logits;
    uint32_t next_tok = ids[n_ids - 1];
    const double prefill_start = oc_clock_wall_sec();
    if (use_cuda) {
        if (fast_cuda) {
            /* One async submission for the whole prompt: batched weight
             * sweeps, no per-token sync. emit_first leaves the first
             * generated token in the device ring for greedy decode. */
            e = oc_cuda_fast_prefill(&cuda_ctx, ids, n_ids,
                                     (uint32_t)sess.pos, fast_greedy);
            if (e == OC_OK) {
                sess.pos += (int64_t)n_ids;
                e = oc_cuda_fast_wait(&cuda_ctx);
            }
            if (e == OC_OK && !fast_greedy)
                e = oc_cuda_fast_logits(&cuda_ctx, logits);
        } else {
        uint32_t advertised = args->prefill_chunk_size;
        if (advertised == 0 && have_plan && args->auto_tune)
            advertised = plan.chunked_prefill_tokens;
        if (advertised > 0) {
            oc_log(OC_LOG_INFO,
                   "cuda: prompt prefill stays per-token "
                   "(chunked_prefill=%u is CPU/OpenAI; no CUDA batched prefill)",
                   advertised);
        }
        for (size_t i = 0; i + 1 < n_ids; i++) {
            e = oc_cuda_forward(&cuda_ctx, ids[i], sess.pos, NULL);
            if (e != OC_OK) {
                fprintf(stderr,
                        "error: prefill forward failed at token %zu (%s)\n",
                        i, oc_error_msg(e));
                break;
            }
            sess.pos++;
        }
        if (e == OC_OK) {
            e = oc_cuda_forward(&cuda_ctx, next_tok, sess.pos, logits);
            sess.pos++;
        }
        }
    } else {
        uint32_t prefill_chunk = args->prefill_chunk_size;
        if (prefill_chunk == 0) prefill_chunk = args->batch_size;
        e = oc_llama_prefill(&sess, ids, n_ids, prefill_chunk, logits);
        if (e != OC_OK) {
            fprintf(stderr, "error: prefill failed (%s)\n", oc_error_msg(e));
        }
    }
    if (e == OC_OK) {
        const double pf = oc_clock_wall_sec() - prefill_start;
        if (pf > 0.0) {
            oc_log(OC_LOG_INFO, "prefill: %zu tokens in %.3fs = %.2f tok/s",
                   n_ids, pf, (double)n_ids / pf);
        }
    }
    /* Seed the repeat-penalty ring with the prompt. */
    for (size_t i = 0; i + 1 < n_ids && e == OC_OK; i++) {
        if (recent_len < RECENT_CAP) recent[recent_len++] = ids[i];
        else recent[i % RECENT_CAP] = ids[i];
    }
    if (e != OC_OK) {
        fprintf(stderr, "error: seed forward failed (%s)\n", oc_error_msg(e));
    } else {
        if (recent_len < RECENT_CAP) recent[recent_len++] = next_tok;
        else recent[sess.pos % RECENT_CAP] = next_tok;
        /* Decode + print the prompt's last token context implicitly; generate. */
        size_t emitted = 0;
        bool eos_reached = false;
        OcMtpStats mtp_stats;
        memset(&mtp_stats, 0, sizeof mtp_stats);
        /* Fast greedy decode pulls finished tokens out of the device ring in
         * 64-token harvests; the GPU stays several chunks ahead because each
         * oc_cuda_fast_decode call enqueues its whole sequence async. */
        uint32_t fast_ring[64];
        size_t fast_have = 0, fast_idx = 0;
        if (fast_greedy) {
            e = oc_cuda_fast_take(&cuda_ctx, 1, fast_ring);
            if (e == OC_OK) fast_have = 1;
        }
        double decode_start = oc_clock_wall_sec();
        while (emitted < (size_t)args->n_predict && !eos_reached && e == OC_OK) {
            uint32_t sampled;
            if (k2_mtp) {
                uint32_t toks[8];
                size_t n = 0;
                size_t want = (size_t)args->n_predict - emitted;
                if (want > 8) want = 8;
                uint32_t k = args->draft_tokens > 0 ? (uint32_t)args->draft_tokens : 1u;
                e = oc_llama_mtp_step(&sess, k, logits, toks, want, &n, &mtp_stats);
                if (e != OC_OK || n == 0) {
                    if (e == OC_ERR_INVALID_ARG) {
                        oc_log(OC_LOG_WARN, "context window full at position %lld",
                               (long long)sess.pos);
                        e = OC_OK;
                    }
                    break;
                }
                for (size_t i = 0; i < n; i++) {
                    sampled = toks[i];
                    if (oc_tokenizer_is_eog(&tok, sampled)) { eos_reached = true; break; }
                    char *piece = NULL;
                    if (oc_tokenizer_decode(&tok, &sampled, 1, &piece) == OC_OK && piece) {
                        fputs(piece, stdout);
                        fflush(stdout);
                        free(piece);
                    }
                    emitted++;
                    if (emitted >= (size_t)args->n_predict) break;
                }
                continue;
            }
            if (!use_cuda && scfg.type == OC_SAMPLER_GREEDY &&
                !model.cfg.is_k2 && !model.cfg.is_qwen4exp &&
                oc_llama_mtp_present(&model) &&
                !(args->spec_type && strcmp(args->spec_type, "none") == 0)) {
                uint32_t toks[8];
                size_t n = 0;
                size_t want = (size_t)args->n_predict - emitted;
                if (want > 8) want = 8;
                OcDsparkConfig dcfg;
                oc_dspark_config_init(&dcfg);
                if (args->draft_tokens > 0) dcfg.block_size = (uint32_t)args->draft_tokens;
                if (args->spec_type && strcmp(args->spec_type, "mtp") == 0)
                    dcfg.p_min = 0.0f;
                OcDsparkStats st;
                e = oc_dspark_advance(&sess, logits, &dcfg, toks, want, &n, &st);
                if (e != OC_OK || n == 0) break;
                for (size_t i = 0; i < n; i++) {
                    sampled = toks[i];
                    if (oc_tokenizer_is_eog(&tok, sampled)) {
                        eos_reached = true;
                        break;
                    }
                    char *piece = NULL;
                    if (oc_tokenizer_decode(&tok, &sampled, 1, &piece) == OC_OK && piece) {
                        fputs(piece, stdout);
                        fflush(stdout);
                        free(piece);
                    }
                    emitted++;
                    if (recent_len < RECENT_CAP) recent[recent_len++] = sampled;
                    else recent[emitted % RECENT_CAP] = sampled;
                    if (emitted >= (size_t)args->n_predict) break;
                }
                continue;
            }
            if (fast_greedy) {
                /* Harvested tokens arrive from the device ring; submit the
                 * next chunk as soon as the buffer drains so the GPU never
                 * waits on the host. */
                if (fast_idx >= fast_have) {
                    /* Cap the submission by remaining KV room: the device
                     * state has no n_ctx bound, so the host (which mirrors
                     * pos 1:1) must stop the chain before overflow. */
                    int64_t room = (int64_t)cuda_ctx.n_ctx - sess.pos;
                    if (room <= 0) {
                        oc_log(OC_LOG_WARN,
                               "context window full at position %lld",
                               (long long)sess.pos);
                        break;
                    }
                    uint32_t want = (uint32_t)args->n_predict -
                                    (uint32_t)emitted;
                    if (want > 64u) want = 64u;
                    if ((int64_t)want > room) want = (uint32_t)room;
                    e = oc_cuda_fast_decode(&cuda_ctx, want);
                    if (e != OC_OK) break;
                    e = oc_cuda_fast_take(&cuda_ctx, want, fast_ring);
                    if (e != OC_OK) break;
                    fast_have = want;
                    fast_idx = 0;
                }
                sampled = fast_ring[fast_idx++];
            } else {
            sampled = oc_sample(logits, model.cfg.vocab_size, &scfg,
                                        recent, recent_len);
            scfg.seed++;
            }
            if (oc_tokenizer_is_eog(&tok, sampled)) { eos_reached = true; break; }

            /* Decode + print the sampled token. */
            char *piece = NULL;
            if (oc_tokenizer_decode(&tok, &sampled, 1, &piece) == OC_OK && piece) {
                fputs(piece, stdout);
                fflush(stdout);
                free(piece);
            }
            emitted++;

            /* Update recent ring. */
            if (recent_len < RECENT_CAP) recent[recent_len++] = sampled;
            else recent[emitted % RECENT_CAP] = sampled;

            /* Forward the sampled token to get next logits. */
            if (fast_greedy) {
                /* Ring slot 0 is the prefill argmax, which no decode step has
                 * consumed yet. Later tokens each mirror one device step. */
                if (emitted > 1) sess.pos++;
            } else if (fast_cuda) {
                if (sess.pos >= (int64_t)cuda_ctx.n_ctx) {
                    oc_log(OC_LOG_WARN,
                           "context window full at position %lld",
                           (long long)sess.pos);
                    break;
                }
                e = oc_cuda_fast_feed(&cuda_ctx, sampled);
                if (e == OC_OK) e = oc_cuda_fast_step(&cuda_ctx);
                if (e == OC_OK)
                    e = oc_cuda_fast_logits(&cuda_ctx, logits);
                sess.pos++;
            } else if (use_cuda) {
                e = oc_cuda_forward(&cuda_ctx, sampled, sess.pos, logits);
                sess.pos++;
            } else {
                e = oc_llama_forward(&sess, sampled, logits);
            }
            if (e == OC_ERR_INVALID_ARG) {
                /* Context window exhausted. */
                oc_log(OC_LOG_WARN, "context window full at position %lld",
                       (long long)sess.pos);
                e = OC_OK;
                break;
            }
        }
        if (emitted > 0) fputs("\n", stdout);
        oc_log(OC_LOG_INFO, "generated %zu tokens", emitted);
        if (k2_mtp && mtp_stats.steps > 0)
            oc_log(OC_LOG_INFO, "mtp: %llu steps, %llu/%llu drafts accepted "
                   "(%.1f%%), %.2f tokens/step",
                   (unsigned long long)mtp_stats.steps,
                   (unsigned long long)mtp_stats.accepted,
                   (unsigned long long)mtp_stats.drafted,
                   mtp_stats.drafted ? 100.0 * (double)mtp_stats.accepted /
                                       (double)mtp_stats.drafted : 0.0,
                   (double)mtp_stats.emitted / (double)mtp_stats.steps);
        if (model.expert_stream) {
            oc_log(OC_LOG_INFO,
                   "expert-stream: resident=%.1f MiB prefetch=%.1f MiB reclaim=%.1f MiB fault=%.1f MiB fault_ms=%.0f",
                   oc_expert_stream_resident_bytes(model.expert_stream) /
                       (1024.0 * 1024.0),
                   oc_expert_stream_prefetch_bytes(model.expert_stream) /
                       (1024.0 * 1024.0),
                   oc_expert_stream_reclaim_bytes(model.expert_stream) /
                       (1024.0 * 1024.0),
                   oc_expert_stream_fault_bytes(model.expert_stream) /
                       (1024.0 * 1024.0),
                   oc_expert_stream_fault_ms(model.expert_stream));
        }
        if (decode_start > 0 && emitted > 0) {
            double elapsed = oc_clock_wall_sec() - decode_start;
            if (elapsed > 0) {
                double tps = (double)emitted / elapsed;
                fprintf(stderr, "\n%.2f tok/s (%zu tokens in %.3fs)\n",
                        tps, emitted, elapsed);
                oc_log(OC_LOG_INFO, "speed: %.2f tok/s", tps);
            }
        }
    }

    free(ids);
    if (use_cuda) oc_cuda_free(&cuda_ctx);
    oc_llama_session_free(&sess);
    oc_tokenizer_free(&tok);
    oc_llama_free(&model);
    free(file_prompt);
    return e;
}

static void print_metadata_value(const OcGgufMetadataValue *value)
{
    switch (value->type) {
    case OC_GGUF_MT_UINT8: printf("%u", value->v.u8); break;
    case OC_GGUF_MT_INT8: printf("%d", value->v.i8); break;
    case OC_GGUF_MT_UINT16: printf("%u", value->v.u16); break;
    case OC_GGUF_MT_INT16: printf("%d", value->v.i16); break;
    case OC_GGUF_MT_UINT32: printf("%u", value->v.u32); break;
    case OC_GGUF_MT_INT32: printf("%d", value->v.i32); break;
    case OC_GGUF_MT_FLOAT32: printf("%g", value->v.f32); break;
    case OC_GGUF_MT_BOOL: printf("%s", value->v.b ? "true" : "false"); break;
    case OC_GGUF_MT_STRING:
        printf("\"%.*s\"", (int)(value->v.str.len > 80 ? 80 : value->v.str.len),
               value->v.str.data);
        break;
    case OC_GGUF_MT_ARRAY:
        putchar('[');
        for (size_t i = 0; i < value->v.arr.len; i++) {
            if (i > 0) printf(", ");
            print_metadata_value(&value->v.arr.values[i]);
        }
        putchar(']');
        break;
    case OC_GGUF_MT_UINT64: printf("%llu", (unsigned long long)value->v.u64); break;
    case OC_GGUF_MT_INT64: printf("%lld", (long long)value->v.i64); break;
    case OC_GGUF_MT_FLOAT64: printf("%.17g", value->v.f64); break;
    default: printf("(%u)", value->type); break;
    }
}

/* ─── Entrypoint ──────────────────────────────────────────────────────── */

int main(int argc, char **argv)
{
    oc_log_init_from_env();

    /* Subcommand form (`oxidize-c quantize --input ... --output ...`) takes
     * precedence. Falls through to the flag-only form when argv[1] is not a
     * known subcommand, so the original `--model/--prompt` invocation and
     * every existing script keep working. */
    OcCliContext ctx;
    if (oc_cli_context_parse(argc, argv, &ctx)) {
        const char *server = NULL;
        if (ctx.command == OC_CLI_CMD_SERVE ||
            ctx.command == OC_CLI_CMD_SERVE_REALTIME)
            server = oc_cli_command_name(ctx.command);
        if (oc_cli_parse_failed()) return 2;
        bool exl3_command = ctx.command == OC_CLI_CMD_PROMPT ||
            ctx.command == OC_CLI_CMD_BENCH ||
            ctx.command == OC_CLI_CMD_PERPLEXITY;
        const char *exl3_source = ctx.exl3_path ? ctx.exl3_path :
            oc_cli_native_model_path(ctx.model_path) ? ctx.model_path : NULL;
        /* dflash2 takes a SafeTensors dir or file as --model; the EXL3
         * native-path check does not apply to it. An explicit --exl3
         * still goes through the gate so it is rejected, not ignored.
         * The native Muse CUDA engine is likewise exempt, but only for
         * prompt: the serve subcommands have no Muse wiring. */
        const bool muse_cuda_command = !ctx.exl3_path &&
            oc_cli_native_model_path(ctx.model_path) &&
            ctx.backend && strcmp(ctx.backend, "cuda") == 0;
        if (!((ctx.command == OC_CLI_CMD_DFLASH2 ||
               ctx.command == OC_CLI_CMD_EAGLE4 ||
               ctx.command == OC_CLI_CMD_EAGLE4_TRAIN ||
               ctx.command == OC_CLI_CMD_EAGLE4_EXPORT) && !ctx.exl3_path) &&
            !(muse_cuda_command && exl3_command) &&
            oc_cli_exl3_reject(exl3_source, ctx.backend,
                !exl3_command || ctx.stream_experts || ctx.mtp || ctx.mtp_model,
                ctx.model_path != NULL)) return 1;
        if (oc_cli_kv_compress_reject(ctx.backend, ctx.kv_compress, server))
            return 1;
        if (ctx.command == OC_CLI_CMD_PROMPT) {
            OcCliArgs args;
            oc_cli_args_defaults(&args);
            args.model_path = ctx.model_path;
            args.prompt = ctx.prompt;
            args.prompt_file = ctx.prompt_file;
            args.n_predict = ctx.n_predict;
            args.n_ctx = ctx.n_ctx;
            args.kv_type = ctx.kv_type;
            args.kv_compress = ctx.kv_compress;
            args.threads = ctx.threads;
            args.numa = ctx.numa;
            args.auto_tune = ctx.auto_tune;
            args.no_auto = ctx.no_auto;
            args.temperature = ctx.temperature;
            args.top_k = ctx.top_k;
            args.top_p = ctx.top_p;
            args.repeat_penalty = ctx.repeat_penalty;
            args.seed = ctx.seed;
            args.min_p = ctx.min_p;
            args.mirostat_tau = ctx.mirostat_tau;
            args.mirostat_eta = ctx.mirostat_eta;
            args.backend = ctx.backend;
            args.verbose = ctx.verbose;
            args.prefill_chunk_size = ctx.prefill_chunk_size;
            args.stream_experts = ctx.stream_experts;
            args.expert_cache_mb = ctx.expert_cache_mb;
            args.prerouter_path = ctx.prerouter_path;
            args.lora_path = ctx.lora_path;
            args.exl3_path = ctx.exl3_path;
            args.experts_per_tok = ctx.experts_per_tok;
            args.prerouter_prefetch = ctx.prerouter_prefetch;
            args.mtp = ctx.mtp;
            args.mtp_model = ctx.mtp_model;
            args.draft_tokens = ctx.draft_tokens;
            args.chat = ctx.chat;
            args.gpu = ctx.gpu;
            if (args.verbose) oc_log_set_level(OC_LOG_DEBUG);
            init_compute_threads(args.threads);
            OcError ge = run_generation(&args);
            oc_parallel_shutdown();
            return ge == OC_OK ? 0 : 1;
        }
        init_compute_threads(ctx.threads);
        OcError ce = oc_cli_command_run(&ctx);
        oc_parallel_shutdown();
        return ce == OC_OK ? 0 : 1;
    }

    OcCliArgs args;
    oc_cli_parse_args(argc, argv, &args);
    if (oc_cli_parse_failed()) return 2;

    /* After the early exits: neither help nor --version does any compute, and
     * starting a pool only to tear it down would just add startup latency. */
    if (args.show_help)    { print_help(); return 0; }
    if (args.show_version) { printf("oxidize-c v%s\n", OC_CLI_VERSION); return 0; }
    const char *exl3_source = args.exl3_path ? args.exl3_path :
        oc_cli_native_model_path(args.model_path) ? args.model_path : NULL;
    /* --spec-type none only disables speculative decoding; it does not
     * opt into an unsupported EXL3 mode. */
    const bool spec_active = args.spec_type &&
        strcmp(args.spec_type, "none") != 0;
    /* The native EXL3 Muse Glimmer CUDA engine supports server, draft
     * speculation and GPU execution, so the CPU-only EXL3 restrictions do
     * not apply to it. Other architectures still go through the gate. */
    const bool native_muse_cuda = !args.exl3_path &&
        oc_cli_native_model_path(args.model_path) &&
        args.backend && strcmp(args.backend, "cuda") == 0;
    if (!native_muse_cuda &&
        oc_cli_exl3_reject(exl3_source, args.backend,
            args.serve_api || args.stream_experts || args.mtp || args.mtp_model ||
            args.draft_model || spec_active || args.quantize_input ||
            args.inspect || args.cuda_selftest || args.print_plan,
            args.model_path != NULL)) return 1;
    if (oc_cli_kv_compress_reject(args.backend, args.kv_compress,
                                  args.serve_api ? "--serve-api" : NULL))
        return 1;
    if (args.cuda_selftest) {
        OcError se = oc_cuda_selftest();
        if (se != OC_OK) {
            fprintf(stderr, "error: CUDA self-test failed (%s)\n",
                    oc_error_msg(se));
            return 1;
        }
        return 0;
    }
    init_compute_threads(args.threads);

    if (args.print_plan) {
        OcCpuInfo cpu;
        oc_autotune_detect_cpu(&cpu);
        OcModelFingerprint model;
        memset(&model, 0, sizeof(model));
        if (args.model_path) {
            OcGgufMmappedFile m;
            if (oc_gguf_map_open(args.model_path, &m) == OC_OK) {
                oc_autotune_fingerprint_gguf(&m, &model);
                OcTuningPlan plan = oc_autotune_plan(&cpu, &model);
                oc_autotune_plan_dump(&plan, &cpu, &model);
                oc_gguf_map_free(&m);
                return 0;
            } else {
                fprintf(stderr, "error: could not open model for fingerprint: %s\n",
                        args.model_path);
                return 1;
            }
        }
        /* No model: dump CPU-only plan. */
        OcTuningPlan plan = oc_autotune_plan(&cpu, &model);
        oc_autotune_plan_dump(&plan, &cpu, NULL);
        return 0;
    }

    if (args.serve_api) {
        /* Start the OpenAI-compatible HTTP server. If --model is given,
         * load it; otherwise serve placeholder responses. */
        OcOpenaiState st;
        memset(&st, 0, sizeof(st));
        st.model_loaded = false;
        if (args.model_path) {
            OcLlamaModel *model = calloc(1, sizeof(OcLlamaModel));
            OcTokenizer *tok = calloc(1, sizeof(OcTokenizer));
            if (model && tok &&
                oc_llama_load(args.model_path, model) == OC_OK &&
                oc_tokenizer_load_from_gguf(&model->gguf.unified, tok) == OC_OK) {
                st.model = model;
                st.tokenizer = tok;
                st.model_loaded = true;
                /* Native EXL3 Muse Glimmer on CUDA runs on the dedicated GPU
                 * engine; everything else keeps the CPU OpenAI sessions. */
                if (muse_cuda_path(args.model_path, args.backend, model)) {
                    OcMuseGpuOptions mo;
                    memset(&mo, 0, sizeof(mo));
                    mo.n_ctx = muse_ctx(&args, model);
                    mo.draft_dir = args.draft_model;
                    mo.draft_block = args.draft_tokens;
                    mo.log = args.verbose ? 1 : 0;
                    OcError me = oc_muse_gpu_init(&st.muse, model, &mo);
                    if (me != OC_OK) {
                        fprintf(stderr,
                                "error: muse CUDA engine init failed (%s)\n",
                                oc_error_msg(me));
                        oc_tokenizer_free(tok);
                        oc_llama_free(model);
                        free(tok);
                        free(model);
                        return 1;
                    }
                } else {
                    cap_model_ctx(model, args.n_ctx);
                }
                /* Derive a model id from the filename. */
                const char *slash = strrchr(args.model_path, '/');
                st.model_id = strdup(slash ? slash + 1 : args.model_path);
                oc_log(OC_LOG_INFO, "serve: model loaded, starting server on %s:%d",
                       args.host, args.port);
                if (args.auto_tune) {
                    OcCpuInfo cpu;
                    OcModelFingerprint fp;
                    if (oc_autotune_detect_cpu(&cpu) == OC_OK &&
                        oc_autotune_fingerprint_gguf(&model->gguf, &fp) == OC_OK) {
                        OcTuningPlan plan = oc_autotune_plan(&cpu, &fp);
                        /* Serve has no CUDA init; do not apply Hopper knobs
                         * to CPU OpenAI sessions. */
                        oc_autotune_clear_gpu_runtime(&plan);
                        oc_autotune_apply(&plan, &model->gguf);
                        oc_autotune_apply_thread_numa(&plan, &cpu, &model->gguf,
                                                     args.threads, args.numa,
                                                     true, false);
                        oc_openai_apply_tuning_plan(&st, &plan,
                                                   args.prefill_chunk_size,
                                                   args.kv_type);
                    } else if (args.prefill_chunk_size > 0 ||
                               args.kv_type != NULL) {
                        oc_openai_apply_tuning_plan(&st, NULL,
                                                   args.prefill_chunk_size,
                                                   args.kv_type);
                    }
                } else if (args.prefill_chunk_size > 0 || args.kv_type != NULL) {
                    oc_openai_apply_tuning_plan(&st, NULL,
                                                 args.prefill_chunk_size,
                                                 args.kv_type);
                }
            } else {
                fprintf(stderr, "error: failed to load model for serve mode\n");
                free(model); free(tok);
                return 1;
            }
        } else {
            oc_log(OC_LOG_INFO, "serve: no model — starting placeholder server on %s:%d",
                   args.host, args.port);
        }
        /* Middleware stack. Metrics + audit are always on so /metrics has
         * something to serve; auth and rate limiting engage only when their
         * flag is given, leaving the default local invocation unchanged. */
        OcMiddleware mw;
        uint32_t mw_enabled = OC_MW_METRICS | OC_MW_AUDIT;
        if (args.api_key != NULL)       mw_enabled |= OC_MW_AUTH;
        if (args.rate_limit_rpm > 0)    mw_enabled |= OC_MW_RATE_LIMIT;
        if (args.cors_origin != NULL)   mw_enabled |= OC_MW_CORS;
        OcRateLimitConfig rl = {
            .requests_per_minute = (uint32_t)(args.rate_limit_rpm > 0
                                              ? args.rate_limit_rpm : 0),
            /* One second's worth of burst (min 1), so a browser opening
             * several connections at once is not throttled. */
            .burst_size = (uint32_t)(args.rate_limit_rpm > 0
                                     ? args.rate_limit_rpm / 60 + 1 : 1),
            .per_ip = true,
        };
        OcError me = oc_middleware_init(&mw, mw_enabled, args.api_key, &rl,
                                        args.cors_origin);
        if (me != OC_OK) {
            fprintf(stderr, "error: middleware init failed (%s)\n",
                    oc_error_msg(me));
            if (st.model_loaded) {
                if (st.muse) oc_muse_gpu_free(st.muse);
                free(st.model_id);
                oc_tokenizer_free(st.tokenizer);
                oc_llama_free(st.model);
                free(st.tokenizer);
                free(st.model);
            }
            return 1;
        }
        st.mw = &mw;

        OcHttpServer srv;
        memset(&srv, 0, sizeof(srv));
        oc_openai_attach_http(&srv, &st);
        OcError e = oc_http_server_start_configured(
            args.host, (uint16_t)args.port, 4, oc_openai_handler, &st, &srv);
        if (e != OC_OK) {
            fprintf(stderr, "error: server start failed (%s)\n", oc_error_msg(e));
            oc_middleware_free(&mw);
            if (st.model_loaded) {
                if (st.muse) oc_muse_gpu_free(st.muse);
                free(st.model_id);
                oc_tokenizer_free(st.tokenizer);
                oc_llama_free(st.model);
                free(st.tokenizer);
                free(st.model);
            }
            return 1;
        }
        char muse_line[256];
        muse_line[0] = '\0';
        if (st.muse != NULL) {
            snprintf(muse_line, sizeof(muse_line),
                     "  engine: Muse CUDA (native EXL3%s), ctx %u\n",
                     args.draft_model ? " + DFlash2 draft" : "",
                     muse_ctx(&args, st.model));
        }
        printf("oxidize-c server listening on http://%s:%u\n"
               "  GET  /healthz  /livez  /readyz\n"
               "  GET  /metrics  /openapi.json\n"
               "  GET  /v1/models\n"
               "  POST /v1/completions\n"
               "  POST /v1/chat/completions\n"
               "  POST /v1/embeddings\n"
               "  POST /v1/responses\n"
               "%s%s%s"
               "(Ctrl+C to stop)\n", args.host, srv.port,
               muse_line,
               args.api_key ? "  auth: enabled (Bearer token required)\n" : "",
               args.rate_limit_rpm > 0 ? "  rate limit: enabled (per-IP)\n" : "");
        fflush(stdout);
        oc_http_server_join(&srv);
        oc_middleware_free(&mw);
        /* Cleanup (only reached after stop). */
        if (st.model_loaded) {
            if (st.muse) oc_muse_gpu_free(st.muse);
            free(st.model_id);
            oc_tokenizer_free(st.tokenizer);
            oc_llama_free(st.model);
            free(st.tokenizer);
            free(st.model);
        }
        return 0;
    }

    if (args.inspect && args.model_path) {
        /* Inspect mode: print model info and exit. */
        OcGgufMmappedFile mf;
        OcError ie = oc_gguf_map_open(args.model_path, &mf);
        if (ie != OC_OK) {
            fprintf(stderr, "error: cannot open GGUF (%s)\n", oc_error_msg(ie));
            return 1;
        }
        const OcGgufFile *gf = &mf.unified;
        OcModelArchitecture arch = oc_gguf_arch_from_file(gf);
        printf("=== oxidize-c model inspection ===\n");
        printf("File: %s\n", args.model_path);
        printf("GGUF version: %u\n", gf->version);
        printf("Tensors: %llu\n", (unsigned long long)gf->tensor_count);
        printf("Metadata KV pairs: %llu\n", (unsigned long long)gf->metadata_kv_count);
        printf("Architecture: %s\n", oc_model_arch_name(arch));
        printf("Alignment: %llu\n", (unsigned long long)gf->alignment);
        printf("\n--- Metadata ---\n");
        for (uint64_t i = 0; i < gf->metadata_kv_count && i < 50; i++) {
            const OcGgufMetadataKV *kv = &gf->metadata[i];
            printf("  %s = ", kv->key);
            print_metadata_value(&kv->value);
            putchar('\n');
        }
        printf("\n--- Tensors (first 20) ---\n");
        for (uint64_t i = 0; i < gf->tensor_count && i < 20; i++) {
            const OcGgufTensorInfo *t = &gf->tensors[i];
            printf("  %-40s type=%-3u dims=[", t->name, t->ggml_type);
            for (uint32_t d = 0; d < t->n_dims; d++) {
                printf("%llu%s", (unsigned long long)t->dims[d],
                       d + 1 < t->n_dims ? "," : "");
            }
            printf("]\n");
        }
        if (gf->tensor_count > 20)
            printf("  ... (%llu more tensors)\n", (unsigned long long)(gf->tensor_count - 20));
        printf("\n=== Total file size: %llu bytes ===\n",
               (unsigned long long)oc_gguf_map_total_bytes(&mf));
        oc_gguf_map_free(&mf);
        return 0;
    }

    if (args.quantize_input) {
        const char *target = args.quantize_type ? args.quantize_type : "Q4_K_M";
        OcQuantizeConfig qcfg = {
            .input_path  = args.quantize_input,
            .output_path = args.quantize_output ? args.quantize_output : "quantized.gguf",
            .target_type = target,
            .verbose     = args.verbose,
        };
        OcError qe = oc_quantize_model(&qcfg);
        if (qe != OC_OK) {
            fprintf(stderr, "error: quantization failed (%s)\n", oc_error_msg(qe));
            return 1;
        }
        printf("quantization complete: %s → %s (%s)\n",
               args.quantize_input, qcfg.output_path, target);
        return 0;
    }

    if (args.model_path == NULL) {
        /* Placeholder behavior (mirrors Rust CLI when no model is given). */
        printf("oxidize-c v%s (no --model given; echoing prompt)\n", OC_CLI_VERSION);
        if (args.prompt) printf("%s\n", args.prompt);
        return 0;
    }

    if (args.perplexity && args.model_path) {
        /* Perplexity evaluation mode. */
        OcLlamaModel model;
        OcError e = oc_llama_load(args.model_path, &model);
        if (e == OC_OK && args.exl3_path) {
            e = oc_llama_load_exl3(&model, args.exl3_path);
            if (e != OC_OK) oc_llama_free(&model);
        }
        if (e != OC_OK) {
            fprintf(stderr, "error: failed to load model (%s)\n", oc_error_msg(e));
            return 1;
        }
        cap_model_ctx(&model, args.n_ctx);
        OcTokenizer tok;
        e = oc_tokenizer_load_from_gguf(&model.gguf.unified, &tok);
        if (e != OC_OK) {
            fprintf(stderr, "error: tokenizer load failed (%s)\n", oc_error_msg(e));
            oc_llama_free(&model);
            return 1;
        }
        const char *text = args.prompt;
        char *owned_text = NULL;
        if (!text && args.prompt_file) {
            FILE *pf = fopen(args.prompt_file, "rb");
            if (!pf || fseek(pf, 0, SEEK_END) != 0) {
                if (pf) fclose(pf);
                oc_tokenizer_free(&tok);
                oc_llama_free(&model);
                return 1;
            }
            long sz = ftell(pf);
            if (sz < 0 || fseek(pf, 0, SEEK_SET) != 0) {
                fclose(pf);
                oc_tokenizer_free(&tok);
                oc_llama_free(&model);
                return 1;
            }
            owned_text = malloc((size_t)sz + 1);
            if (!owned_text || fread(owned_text, 1, (size_t)sz, pf) != (size_t)sz) {
                free(owned_text);
                fclose(pf);
                oc_tokenizer_free(&tok);
                oc_llama_free(&model);
                return 1;
            }
            fclose(pf);
            owned_text[sz] = '\0';
            text = owned_text;
        }
        if (!text) text = "The quick brown fox jumps over the lazy dog.";

        OcPerplexityResult result;
        e = oc_perplexity_evaluate(&model, &tok, text, 0, &result);
        if (e != OC_OK) {
            fprintf(stderr, "error: perplexity evaluation failed (%s)\n", oc_error_msg(e));
        } else {
            char fmt[256];
            oc_perplexity_format(&result, fmt, sizeof(fmt));
            printf("%s\n", fmt);
        }
        free(owned_text);
        oc_tokenizer_free(&tok);
        oc_llama_free(&model);
        return (e == OC_OK) ? 0 : 1;
    }

    if (args.bench) {
        if (args.bench_iterations <= 0) {
            fprintf(stderr, "error: --bench-iters must be greater than zero\n");
            return 1;
        }
        /* Benchmark mode: run N iterations and report tok/s. */
        OcLlamaModel model;
        OcError e = oc_llama_load(args.model_path, &model);
        if (e == OC_OK && args.exl3_path) {
            e = oc_llama_load_exl3(&model, args.exl3_path);
            if (e != OC_OK) oc_llama_free(&model);
        }
        if (e != OC_OK) {
            fprintf(stderr, "error: failed to load model (%s)\n", oc_error_msg(e));
            return 1;
        }
        cap_model_ctx(&model, args.n_ctx);
        OcKvCacheType bench_kv = oc_llama_select_kv_type(model.cfg.n_ctx, args.kv_type);
        OcTokenizer tok;
        e = oc_tokenizer_load_from_gguf(&model.gguf.unified, &tok);
        if (e != OC_OK) {
            fprintf(stderr, "error: tokenizer load failed (%s)\n", oc_error_msg(e));
            oc_llama_free(&model);
            return 1;
        }
        char *bench_file_prompt = NULL;
        const char *prompt = args.prompt;
        if (!prompt && args.prompt_file) {
            FILE *f = fopen(args.prompt_file, "rb");
            if (!f || fseek(f, 0, SEEK_END) != 0) {
                if (f) fclose(f);
                oc_tokenizer_free(&tok);
                oc_llama_free(&model);
                return 1;
            }
            long size = ftell(f);
            if (size < 0 || fseek(f, 0, SEEK_SET) != 0) {
                fclose(f);
                oc_tokenizer_free(&tok);
                oc_llama_free(&model);
                return 1;
            }
            bench_file_prompt = malloc((size_t)size + 1);
            if (!bench_file_prompt) {
                fclose(f);
                oc_tokenizer_free(&tok);
                oc_llama_free(&model);
                return 1;
            }
            size_t read = fread(bench_file_prompt, 1, (size_t)size, f);
            bench_file_prompt[read] = '\0';
            fclose(f);
            prompt = bench_file_prompt;
        }
        if (!prompt) prompt = "The quick brown fox jumps over the lazy dog.";
        uint32_t *ids = NULL;
        size_t n_ids = 0;
        OcSpecialTokenPolicy pol = tok.has_add_bos_token && tok.add_bos_token
            ? OC_TOK_ADD_BOS : OC_TOK_DEFAULT;
        e = oc_tokenizer_encode(&tok, prompt, pol, &ids, &n_ids);
        if (e != OC_OK || n_ids == 0) {
            free(bench_file_prompt);
            oc_tokenizer_free(&tok);
            oc_llama_free(&model);
            return 1;
        }

        printf("benchmark: %zu prompt tokens, %d iterations, %d max tokens\n",
               n_ids, args.bench_iterations, args.n_predict);
        double best_tps = 0.0, sum_tps = 0.0;
        int completed_iterations = 0;
        int setup_failed = 0;
        for (int iter = 0; iter < args.bench_iterations; iter++) {
            OcLlamaSession sess;
            OcError se = oc_llama_session_init_with_compress(&model, &sess,
                                                             bench_kv,
                                                             args.kv_compress);
            if (se != OC_OK) {
                fprintf(stderr, "error: benchmark session init failed (%s)\n",
                        oc_error_msg(se));
                setup_failed = 1;
                break;
            }
            float *logits = sess.logits;
            for (size_t i = 0; i + 1 < n_ids && e == OC_OK; i++)
                e = oc_llama_forward(&sess, ids[i], NULL);
            if (e == OC_OK) e = oc_llama_forward(&sess, ids[n_ids - 1], logits);
            if (e != OC_OK) {
                fprintf(stderr, "error: benchmark prefill failed (%s)\n", oc_error_msg(e));
                oc_llama_session_free(&sess);
                setup_failed = 1;
                break;
            }
            double start = oc_clock_wall_sec();
            size_t emitted = 0;
            while (emitted < (size_t)args.n_predict) {
                uint32_t sampled = oc_argmax(logits, model.cfg.vocab_size);
                if (oc_tokenizer_is_eog(&tok, sampled)) break;
                emitted++;
                if (oc_llama_forward(&sess, sampled, logits) != OC_OK) break;
            }
            double elapsed = oc_clock_wall_sec() - start;
            double tps = (elapsed > 0) ? (double)emitted / elapsed : 0.0;
            /* Also measure prompt processing (prefill) speed. */
            double pf_start = oc_clock_wall_sec();
            OcLlamaSession pf_sess;
            memset(&pf_sess, 0, sizeof(pf_sess));
            if (oc_llama_session_init_with_compress(&model, &pf_sess, bench_kv,
                                                    args.kv_compress) == OC_OK) {
                for (size_t i = 0; i < n_ids; i++)
                    oc_llama_forward(&pf_sess, ids[i], NULL);
            }
            double pf_elapsed = oc_clock_wall_sec() - pf_start;
            double pf_tps = (pf_elapsed > 0) ? (double)n_ids / pf_elapsed : 0.0;
            oc_llama_session_free(&pf_sess);
            printf("  iter %d: %zu tokens in %.3fs = %.2f tok/s (prefill: %.2f tok/s)\n",
                   iter + 1, emitted, elapsed, tps, pf_tps);
            if (tps > best_tps) best_tps = tps;
            sum_tps += tps;
            completed_iterations++;
            oc_llama_session_free(&sess);
        }
        free(ids);
        free(bench_file_prompt);
        oc_tokenizer_free(&tok);
        oc_llama_free(&model);
        if (setup_failed || completed_iterations == 0 ||
            completed_iterations != args.bench_iterations)
            return 1;
        printf("benchmark: best=%.2f tok/s, avg=%.2f tok/s\n",
               best_tps, sum_tps / completed_iterations);
        return 0;
    }

    OcError e = run_generation(&args);
    return (e == OC_OK) ? 0 : 1;
}
