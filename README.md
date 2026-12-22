# oxidize

`oxidize` is a local-first LLM inference stack. Its main engine is
**`oxidize-c`**, a dependency-free C11 runtime: the default build links only
libc, libm and libpthread, loads GGUF and native EXL3 checkpoints, and serves
an OpenAI-compatible API from the same binary. Optional CUDA and Vulkan builds
add GPU paths.

The repository also contains the Rust workspace (`oxidize-core` and its
CLI/server) and ports to Go, Python and C++. They are listed under
[Rest of the workspace](#rest-of-the-workspace).

## Quick start

```bash
git clone https://github.com/Zapdev-labs/oxidize.git oxidize
cd oxidize
make -C oxidize-c            # produces ./oxidize-c/oxidize-c

./oxidize-c/oxidize-c --model /path/to/model.gguf \
  --prompt "What is 2+2?" --n-predict 64 --threads 16
```

The only requirements for the default build are a C11 compiler (`gcc` or
`clang`) and `make`.

## Builds

| Command | Result |
|---------|--------|
| `make` / `make build` | CPU-only binary `oxidize-c` (libc + libm + libpthread) |
| `make avx512` | AVX-512 BW/VNNI build for Cascade Lake class CPUs |
| `make cuda` | CUDA backend (`OC_CUDA`), needs `nvcc`, cuBLAS and `CUDA_HOME` |
| `make vulkan` | Vulkan compute backend (`OC_VULKAN`), needs `glslc` and `libvulkan` |
| `make lib` | Static library `liboxidize-c.a` |
| `make oc-eval` | Token-id eval / llama-bench style timing driver |
| `make oc-tokenize` | Tokenizer-only parity driver |
| `make oc-vkbench` | Vulkan kernel benchmark + CPU parity check |
| `make test` | Criterion test suite under ASan + UBSan (`SANITIZE=0` to skip sanitizers) |
| `make lint` | clang-tidy over library sources |

If the Vulkan headers are not installed system-wide:

```bash
make -C oxidize-c vulkan VULKAN_INCLUDE=$HOME/vulkan-prefix/include
```

All builds run from inside `oxidize-c/` (or with `make -C oxidize-c`).

## Usage

`oxidize-c` accepts subcommands, or the legacy flag form
`oxidize-c --model <path> --prompt "text"`. Run `oxidize-c help <subcommand>`
for per-command options.

| Subcommand | What it does |
|------------|--------------|
| `prompt` | Generate from a prompt (default) |
| `chat` | Interactive chat session |
| `bench` | Prefill/decode throughput benchmark |
| `inspect` | Print model metadata and architecture |
| `serve` | OpenAI-compatible HTTP server |
| `serve-realtime` | WebSocket realtime server |
| `quantize` / `convert` | Re-quantize GGUF; SafeTensors to GGUF |
| `merge` / `prune` / `finetune` | Checkpoint merging, Wanda/magnitude pruning, LoRA/SFT |
| `list` / `download` | Local model cache; Hugging Face downloads |
| `tokenize` / `detokenize` / `perplexity` | Tokenizer and eval tools |
| `inkling` / `inkling-convert` | Inkling-2 generation and checkpoint conversion |
| `eagle4` / `eagle4-train` / `eagle4-export` | EAGLE-4 drafter bench, training, GGUF export |
| `dflash2` | DFlash2 draft propose benchmark |

### Examples

```bash
# Chat-templated one-shot prompt
./oxidize-c/oxidize-c prompt --model model.gguf --chat --prompt "Write a haiku"

# Interactive chat
./oxidize-c/oxidize-c chat --model model.gguf --temperature 0.7

# Benchmark with an exact workload
./oxidize-c/oxidize-c bench --model model.gguf \
  --bench-prompt-tokens 512 --bench-decode-tokens 128 --bench-no-eos

# Autotune: print the plan, then run with it
./oxidize-c/oxidize-c --model model.gguf --print-plan
./oxidize-c/oxidize-c --model model.gguf --auto --prompt "hello"

# Long context with RotorQuant KV cache
./oxidize-c/oxidize-c --model model.gguf --ctx 131072 --kv rq:3,3 --prompt-file long.txt

# Large MoE with experts streamed from SSD
./oxidize-c/oxidize-c --model big-moe.gguf --stream-experts --threads 16 --prompt "hello"

# CUDA build
./oxidize-c/oxidize-c --model model.gguf --backend cuda --prompt "hello"
```

### Muse Glimmer 1.5 BRISK on one A40

Use the [BRISK Q4_K_M checkpoint](https://huggingface.co/Zapdev-Labs/Muse-Glimmer-1.5-30B-DERISKED-BRISK-GGUF)
with the [Glimmer 1.5 DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant).
From the repo root, with Bash, CUDA 12.8 and the Hugging Face CLI:

```bash
make -C oxidize-c cuda CUDA_ARCHS=86
./oxidize-c/oxidize-c --cuda-selftest
hf download Zapdev-Labs/Muse-Glimmer-1.5-30B-DERISKED-BRISK-GGUF \
  Q4_K_M/brisk-Q4_K_M.gguf --revision b07d05550ba5da099f700b5ae77e923345a4f42d --local-dir brisk
hf download meta-models/Muse-Glimmer-1.5-30B-assistant \
  config.json model.safetensors --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c --local-dir assistant

shared=(--model brisk/Q4_K_M/brisk-Q4_K_M.gguf --backend cuda --ctx 65536
        --spec-type dflash2 --draft-model assistant --draft-tokens 16)
question='Write a concise Python function for binary search on a sorted list of integers. Return -1 when not found. Include two tests.'
./oxidize-c/oxidize-c prompt "${shared[@]}" --chat --prompt "$question" \
  --temperature 0 --repeat-penalty 1 --reasoning-effort low --n-predict 3072
./oxidize-c/oxidize-c bench "${shared[@]}" --chat --prompt "$question" \
  --bench-warmup 1 --bench-iters 3 --bench-decode-tokens 3071 --json
./oxidize-c/oxidize-c serve "${shared[@]}" --host 127.0.0.1 --port 8080
```

- `--draft-tokens` includes the anchor (2–16). Remove all three draft flags to
  time the target alone. CUDA `bench` is greedy. Prefill runs through the
  first output token; decode counts subsequent target tokens, not guesses.
  Speed depends on the prompt and how many proposed tokens the target accepts.
  With 16 draft slots and greedy decoding on Ampere, the verifier can also
  propose spans from the current prompt or earlier output. It checks up to
  128 positions at once and stops at the first difference. Editing a file
  with long unchanged spans can be much faster than writing new code.
  This works without caching between requests. Narrow assistant projections
  are packed to four bits at load; the target stays in its original Q4/Q6.
- Glimmer chat defaults to `low` effort. The token budget includes reasoning
  before the visible answer; raise it if the response ends early. Use
  `--temperature 0.7 --top-k 0 --top-p 0.95 --seed 42` for sampled generation.
  DFlash2 samples on the GPU and uses a repeat penalty of 1.
- `serve --cache-prompt` can reuse matching prefixes on greedy CUDA requests.
  Short DFlash2 prompts reuse individual rows; large prompts reuse whole
  tiles. An identical DFlash2 prompt can reuse all input rows and first-token
  logits if the KV window is intact. The answer is still generated anew.
  **Use only with a trusted single user**: the server retains
  the last prompt and does not separate cache entries by client. Check
  `usage.prompt_tokens_details.cached_tokens` on non-streaming chat responses.
  Leave it off to measure uncached prompts.

To time a prompt in the browser, keep `serve` running and start the local
console in another terminal:

```bash
# Set OXIDIZE_URL to the local end of an SSH tunnel for a remote GPU.
OXIDIZE_URL=http://127.0.0.1:8080 bun scripts/bench-web/server.ts
```

Open http://127.0.0.1:18986/ (`PORT` overrides the port). The console uses
`stream: true, timings: true` on `/v1/chat/completions`. It shows model TTFT
from the start of generation on the server and measures first visible text
separately in the browser. Decode includes private reasoning, not rejected
guesses. Compare **Binary search** (new code) with **Edit HTML** or **Edit
JavaScript** (full-file edits of this console). The retrieval presets test
long prompts. Prefix reuse is off by default in the console (`cache_prompt: false`);
enable it only with a trusted `--cache-prompt` server. JSON exports contain
the prompts and answers. For an authenticated server set `OXIDIZE_API_KEY`
on the Bun process, not in the browser.

### Server

```bash
./oxidize-c/oxidize-c serve --model model.gguf --host 127.0.0.1 --port 8080
```

Endpoints: `POST /v1/chat/completions` (SSE streaming), `POST /v1/completions`,
`POST /v1/responses`, `POST /v1/embeddings`, `GET /v1/models`,
`POST /v1/mesh/chat/completions`, `GET /healthz`. Hardening flags:
`--api-key KEY` (requires `Authorization: Bearer KEY`), `--rate-limit N`
(per-IP requests per minute), `--cors-origin ORIGIN`. Binding to a non-loopback
host without `--api-key` prints a warning.

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"default","messages":[{"role":"user","content":"hi"}],"stream":true}'
```

## Features

- **Formats:** GGUF (memory-mapped) and native EXL3 SafeTensors checkpoints;
  SentencePiece, WordPiece, BPE and Tiktoken tokenizers.
- **Architectures:** Llama, Mistral, Qwen2/Qwen3/Qwen3.5/Qwen3.6 (dense, MoE,
  DeltaNet hybrids), `qwen4exp`, Gemma 1–4, Phi, GLM (incl. MoE/DSA), DeepSeek
  V2/V3, LongCat-Flash, MiniMax, LFM2, K2-Horizon, Inkling-2, Muse Glimmer 1.5.
- **Quantization:** F32/F16/BF16, `Q4_0`–`Q8_0`, k-quants, i-quants
  (`IQ1`–`IQ4`), NVFP4, the custom `AL5`/`AL5_XS`/`AL6`/`AL8` family, and
  `IQ2_VQ`. CPU matmuls run on the OXK kernels (AVX2, AVX-512, NEON).
- **KV cache:** `f32`, `q8`, and RotorQuant `rq` with configurable K/V bits,
  an exact int8 recent window and sink tokens; optional `rotor`/`helix`
  compression. `q8` is picked automatically from 8K context and `rq` from 128K.
- **Speculative decoding:** in-GGUF MTP heads, DSpark (default when the GGUF
  carries an MTP head), DFlash/DFlash2, EAGLE-3/EAGLE-4 drafters.
- **MoE:** SSD expert streaming (`--stream-experts`), Edge0 prerouter and
  Recover-LoRA, top-k override, grouped latent experts.
- **Backends:** CPU (default), CUDA with a device-resident decode path and
  int8/fp16 tensor-core prefill GEMMs, Vulkan compute for integrated GPUs.
- **Autotune:** hardware detection + GGUF fingerprint pick threads, NUMA mode,
  KV type and prefill chunking (`--auto`, `--no-auto`, `--print-plan`).
- **Serving:** OpenAI-compatible HTTP + WebSocket realtime, continuous
  batching, paged attention with a prefix cache, distributed mesh inference.

## Inkling-2

Convert the NVFP4 Hugging Face checkpoint, optionally with its DSpark drafter:

```bash
./oxidize-c/oxidize-c inkling-convert --input /path/to/inkling-hf \
  --output inkling.gguf --draft-out dspark.gguf \
  --quant-type nvfp4 --lm-type bf16 --draft-type nvfp4
```

Experts are copied bit for bit; `--quant-type` sets the attention projections,
`--lm-type` the LM head, `--draft-type` the drafter.

```bash
# Generate (add --gpu on a `make vulkan` build)
./oxidize-c/oxidize-c inkling --model inkling.gguf --draft dspark.gguf \
  --chat --effort 0.5 --prompt "Explain RoPE" --n-predict 256

# Serve the Inkling chat API
./oxidize-c/oxidize-c serve --model inkling.gguf --draft dspark.gguf --gpu --ctx 32768
```

`serve` detects an Inkling GGUF and exposes an OpenAI-compatible chat API with
`reasoning_content`, `tool_calls`, and prompt caching across turns.
`--effort` (0 to 0.99, default 0.9) sets reasoning effort, `--draft-max`
(default 5) and `--p-min` (default 0.5) control drafting. On integrated GPUs
the loader checks available RAM; set `OC_INK_NO_RAM_CHECK=1` to skip it.

## EXL3 on CPU

Point `--model` at a native EXL3 checkpoint directory (or one of its shards):

```bash
./oxidize-c/oxidize-c --model /path/to/exl3/ \
  --prompt "Hello" --n-predict 64 --threads 16
```

The directory supplies `config.json`, `tokenizer.json`, optional tokenizer
config and the `.safetensors` shards. No companion GGUF or conversion is
needed. The older overlay form `--model matching.gguf --exl3 /path/to/exl3/`
still works; both inputs must come from the same model and revision.

Trellis weights stay compressed: activations get 128-point Hadamard
transforms and tiles are decoded during multiplication. Supported: 3inst, MCG
and mul1 codebooks, integer rates 1 to 8 bits, mul1 rates 1.5/2.5/3.5, FP16
channel scales, legacy packed signs. Architectures: dense Llama/Mistral/Qwen2
and `qwen4exp` hybrid MoE (EXL3 experts, DeltaNet and full-attention layers,
hyper-connections, MTP head). Tokenizers: byte-level BPE (GPT-2, Llama 3, Qwen2
split rules) and raw Unigram. Unsupported architectures, tokenizer pipelines
and RoPE scaling fail explicitly. GPU execution, expert streaming, speculative
decoding and serving are not available for EXL3.

Format reference: [ExLlamaV3 CPU oracle](https://github.com/turboderp-org/exllamav3/blob/058b8630fd081f3ff46fce6246955b157c3a2e3b/tests/testlib/trellis.py).

## Grouped latent MoE and IQ2_VQ

`qwen4exp` GGUFs can use grouped latent experts. Set
`qwen4exp.expert_latent_length` and `qwen4exp.expert_latent_group_count` and
provide per-layer `ffn_latent_d.weight`, `ffn_latent_u.weight` (3-D grouped
projections) and `ffn_latent_labels.weight` (F32 group IDs, shaped
`[n_experts]` or `[1, n_experts]`). Routed experts use the latent width; the
shared expert and MTP head stay full-width. A file whose MTP head carries
latent experts loads without speculative decoding.

```bash
./oxidize-c/oxidize-c --model /path/to/latent.gguf \
  --threads 16 --stream-experts --kv f32 --spec-type none --prompt "Hello"
```

`IQ2_VQ` is custom GGML type **70**: 128 weights in 38 bytes (2.375 bpw). The
runtime dequantizes it and runs fused Q8_0-activation matmuls, but does not
encode it; use a compatible converter.

## Testing

```bash
make -C oxidize-c test            # full suite, ASan + UBSan
make -C oxidize-c test SANITIZE=0 # hosts without libasan
make -C oxidize-c manual-tests    # DFlash2 parity validators (needs a checkpoint)
```

Every `src/<module>.c` has a paired `tests/test_<module>.c`. Code conventions,
test rules and backend gating are in
[`oxidize-c/CONTRIBUTING.md`](oxidize-c/CONTRIBUTING.md); CPU kernel notes are
in [`oxidize-c/cpu_kernels_spec.md`](oxidize-c/cpu_kernels_spec.md).

## Source layout

```
oxidize-c/
├── include/oxidize/   public headers
├── src/
│   ├── core/          arena, errors, logging, SIMD dispatch
│   ├── format/        GGUF reader/writer, SafeTensors, tokenizers
│   ├── compute/       OXK kernels, quantization, KV caches, attention, EXL3, NVFP4
│   ├── model/         architectures, generation, sampling, MoE, speculative decoding
│   ├── backends/      CUDA (.cu), Vulkan (vk.c + vk_shaders/), dispatch
│   ├── server/        HTTP, SSE, WebSocket, OpenAI and Inkling APIs
│   ├── paged/         paged attention, scheduler, prefix cache
│   ├── autotune/      detect, fingerprint, plan
│   ├── mesh/ cluster/ distributed inference
│   ├── vision/ video/ multimodal encoders
│   ├── util/          mmap, HF hub, conversion, quantize/merge/prune tools
│   └── cli/           argument parsing and subcommands
├── tests/             Criterion suite (vendored in tests/criterion/)
└── scripts/           eval/tokenizer drivers, microbenches, table generators
```

## Rest of the workspace

| Directory | What it is |
|-----------|------------|
| `oxidize-core`, `oxidize-cli`, `oxidize-server` | Rust engine, `oxidize` CLI and OpenAI-compatible server (`make build`, `make test`) |
| `oxidize-quantize`, `oxidize-convert`, `oxidize-prune`, `oxidize-merge` | Rust offline weight tools |
| `oxidize-finetuning`, `oxidize-train`, `oxidize-training` | Fine-tuning and training stacks |
| `oxidize-kernels`, `oxidize-ffi`, `oxidize-py` | OXK Rust kernels, C ABI, PyO3 bindings |
| `oxidize-cpp` | C++20 Llama-family engine with CUDA/ROCm options |
| `oxidize-golang`, `oxidize-python` | Go and pure-Python ports |
| `oxidize-tui` | Bun terminal UI over the HTTP/SSE API |

See [HOW_TO_INSTALL.md](HOW_TO_INSTALL.md) and [QUICKSTART.md](QUICKSTART.md)
for the Rust toolchain.

## Security

See [SECURITY_MODEL.md](SECURITY_MODEL.md).

## License

MIT. See [LICENSE](LICENSE).
