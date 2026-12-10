# oxidize

`oxidize` is a local-first LLM inference engine written in C11. The default
build has no dependencies beyond libc, libm and pthreads. It loads GGUF models
and native EXL3 checkpoints, runs them on CPU (AVX2, AVX-512, NEON) or on a GPU
(CUDA, Vulkan), and serves an OpenAI-compatible HTTP and WebSocket API.

The engine lives in [`oxidize-c/`](oxidize-c/).
[`oxidize-training/`](oxidize-training/) is a separate from-scratch GPT trainer
in C (CPU, OpenBLAS) with its corpus and evaluation tools.

## Build

```bash
git clone https://github.com/Zapdev-labs/oxidize.git
cd oxidize
make            # CPU build, writes oxidize-c/oxidize-c
```

The root `Makefile` forwards every target to `oxidize-c/Makefile`.

| Target | Result |
|---|---|
| `make` / `make build` | CPU binary `oxidize-c/oxidize-c` |
| `make lib` | Static library `oxidize-c/liboxidize-c.a` |
| `make avx512` | CPU binary with the AVX-512 kernels compiled in |
| `make cuda` | CUDA build (needs `nvcc`; `CUDA_ARCHS=89` for a single-arch build) |
| `make vulkan` | Vulkan compute build (needs `glslc` and `libvulkan`) |
| `make test` | Build and run the test suite under ASan and UBSan |
| `make lint` | clang-tidy over the library sources |
| `make clean` | Remove build output |

For a tuned CPU binary, override the flags:

```bash
make -C oxidize-c clean build CFLAGS='-std=c11 -O3 -march=native -DNDEBUG'
```

## Run

The commands below are run from `oxidize-c/`.

```bash
# One-shot prompt
./oxidize-c --model /path/to/model.gguf --prompt "Hello" --n-predict 64

# Wrap the prompt with the model's chat template
./oxidize-c --model /path/to/model.gguf --chat --prompt "Explain mmap in two sentences."

# Let autotune pick threads and NUMA policy, or just print its plan
./oxidize-c --model /path/to/model.gguf --auto --prompt "Hello"
./oxidize-c --model /path/to/model.gguf --print-plan

# GPU
./oxidize-c --model /path/to/model.gguf --backend cuda --prompt "Hello"

# Benchmark prefill and decode throughput
./oxidize-c bench --model /path/to/model.gguf --threads 16 \
  --bench-prompt-tokens 64 --bench-decode-tokens 32 --json
```

Other subcommands: `chat`, `serve`, `serve-realtime`, `inspect`, `tokenize`,
`detokenize`, `perplexity`, `quantize`, `convert`, `merge`, `prune`, `finetune`,
`list`, `download`, and the `eagle4` drafter tools. `./oxidize-c --help` lists
every flag.

### Server

```bash
./oxidize-c --model /path/to/model.gguf --serve-api --host 127.0.0.1 --port 8080
```

Routes: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
`/v1/embeddings`, `/v1/models`, the realtime WebSocket at `/v1/realtime`, and
`/healthz`, `/livez`, `/readyz`, `/metrics`. The server binds to localhost by
default. `--api-key`, `--rate-limit` and `--cors-origin` are off until set.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}]}'
```

### Speculative decoding

`--spec-type none|mtp|dspark` selects the mode, and `--draft-tokens N` sets the
draft block size. A GGUF that carries an MTP head defaults to `dspark`.
K2-Horizon models take `--mtp`, with the head loaded from a sidecar via
`--mtp-model`.

### Large MoE models

`--stream-experts` turns on SSD expert offload: expert weights stay
memory-mapped with no whole-file readahead or mlock, and the kernel page cache
holds the working set. `--expert-cache-mb` sets an explicit budget for it.

## Layout

```
oxidize-c/
├── include/oxidize/   public headers (oc.h is the umbrella)
├── src/
│   ├── core/          arena, errors, logging, SIMD dispatch
│   ├── format/        GGUF reader and writer, SafeTensors, tokenizers
│   ├── compute/       quantization, fused GEMV kernels, attention, KV caches
│   ├── model/         architectures, generation, sampling, speculative decoding
│   ├── backends/      CUDA (.cu) and Vulkan (GLSL compute shaders)
│   ├── server/        HTTP, SSE, WebSocket, OpenAI-compatible routes
│   ├── paged/         paged attention and continuous batching
│   ├── autotune/      hardware detection and the tuning plan
│   ├── vision/ video/ multimodal encoders
│   ├── mesh/ cluster/ distributed inference
│   ├── util/          mmap, NUMA, Hugging Face hub client, conversion tools
│   └── cli/           argument parsing and the entry point
├── tests/             Criterion suite, one test_<module>.c per source file
└── scripts/           parity and benchmark drivers
oxidize-training/      standalone C GPT trainer (own Makefile, needs OpenBLAS)
scripts/               remote benchmark, quantization and Modal GPU harnesses
docs/                  research notes and design reports
notebooks/             Colab and Kaggle notebooks
```

## Testing

```bash
make test                                   # everything, ASan + UBSan
make -C oxidize-c test TEST_FILTER='gguf/*' # one suite
make -C oxidize-c test SANITIZE=0           # hosts without libasan
```

Each Criterion worker can use about 3 GB. On a machine with less than 64 GB of
RAM, cap the workers instead of running the suite at its default parallelism:

```bash
cd oxidize-c && make test_runner && ./test_runner --jobs 3
```

See [`oxidize-c/CONTRIBUTING.md`](oxidize-c/CONTRIBUTING.md) for code and test
conventions.

## EXL3 on CPU

Load the native EXL3 checkpoint directory:

```bash
./oxidize-c --model /path/to/exl3/ \
  --prompt "Hello" --n-predict 64 --threads 16
```

The directory supplies `config.json`, `tokenizer.json`, optional tokenizer
configuration, and the `.safetensors` weight shards. A path to a shard is also
accepted; companion assets and other shards are resolved in its directory.
No companion GGUF or weight conversion is required. Packed EXL3 projections,
ordinary embeddings, norms and unquantized projections come from the same
checkpoint.

Native tokenizer import supports byte-level BPE with recognized GPT-2,
Llama 3 and Qwen2 split rules, including `ignore_merges`, and raw Unigram
tokenizers. Unsupported normalization/Metaspace pipelines and RoPE scaling
configurations are rejected explicitly.

The earlier `--model matching.gguf --exl3 /path/to/exl3/` overlay form remains
available for explicit mixed-checkpoint use. Those inputs must come from the
same model and revision.

The CPU path keeps native trellis weights compressed, applies 128-point
Hadamard transforms to activations, and decodes tiles during multiplication.
It supports the 3inst, MCG and mul1 codebooks, integer rates 1–8 bits, and
mul1 rates 1.5/2.5/3.5 bits, including FP16 channel scales and legacy packed
signs. Initial model integration supports dense Llama/Mistral/Qwen2 projections
and the output head, plus qwen4_exp checkpoints natively — those are hybrid
MoE models (EXL3 experts, delta-net and full-attention layers,
hyper-connections, and the MTP draft head), not dense. Unsupported
architectures, tensor groups and execution modes fail explicitly. GPU
execution, expert streaming, speculative decoding
and serving with EXL3 are unavailable. Speed and model-quality claims
require full-checkpoint benchmarks; fewer stored bits do not guarantee faster
CPU decoding.

Format reference: [ExLlamaV3 CPU oracle](https://github.com/turboderp-org/exllamav3/blob/058b8630fd081f3ff46fce6246955b157c3a2e3b/tests/testlib/trellis.py).

## Grouped latent MoE and IQ2_VQ

The C CPU runtime supports grouped latent experts in `qwen4exp` GGUFs.
Set `qwen4exp.expert_latent_length` and `qwen4exp.expert_latent_group_count`, and
provide each layer's `ffn_latent_d.weight`, `ffn_latent_u.weight`, and
`ffn_latent_labels.weight` tensors. D/U are three-dimensional grouped projections;
labels are an F32 array of integral group IDs, one per expert, shaped
`[n_experts]` or `[1, n_experts]` as in Edge0 GGUFs (the name without
`.weight` is also accepted).
Routed gate/up/down weights use the latent width; the shared expert and the
MTP (nextn) head stay full-width, and a file whose MTP head carries latent
experts loads without speculative decoding. Decode and batched prefill project
each selected group once,
combine its weighted expert outputs, then project back to the residual width.

```bash
./oxidize-c --model /path/to/latent.gguf \
  --threads 16 --stream-experts --kv f32 --spec-type none --prompt "Hello"
```

IQ2_VQ is a custom GGML type **70**, with 128 weights in 38 bytes
(2.375 bits/weight). The C runtime supports CPU dequantization and fused
Q8_0-activation multiplication, but does not encode it. It is distinct from
standard IQ2 formats and requires a compatible converter. Reduced file size
does not establish a speed or quality improvement; compare the same checkpoint
and workload before replacing a higher-precision model.

## History

This repository used to hold a Rust workspace and ports of the engine to Go,
Python and C++. They were removed so the C code is the whole project. The
last commit with all of them is tagged `pre-c-only`. Source comments that say
"port of `oxidize-core/src/...`" refer to files at that tag, and so do the
older reports in `docs/` and some scripts under `scripts/`.

## Security

See [SECURITY_MODEL.md](SECURITY_MODEL.md) for the threat model and trust
boundaries. It was written for the multi-language tree; the sections on the C
server and parsers are the ones that still apply.

## License

MIT. See [LICENSE](LICENSE).
