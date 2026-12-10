# PROJECT KNOWLEDGE BASE

**Workspace:** Local-first LLM inference in C11. The Rust workspace and the Go, Python and C++ ports were removed; the git tag `pre-c-only` is the last commit that has them.

## OVERVIEW
`oxidize-c/` is the product: a dependency-free C11 inference engine (GGUF + native EXL3, CPU SIMD kernels, optional CUDA and Vulkan backends, OpenAI-compatible server). `oxidize-training/` is a separate from-scratch GPT trainer in C. Everything else is tooling and notes around those two.

## STRUCTURE
```
.
├── oxidize-c/             # The engine (own Makefile; see oxidize-c/CONTRIBUTING.md)
│   ├── include/oxidize/   # Public headers; oc.h is the umbrella
│   ├── src/core/          # Arena, errors, logging, SIMD dispatch
│   ├── src/format/        # GGUF reader/writer, SafeTensors, tokenizers (SP, WordPiece, BPE, Tiktoken)
│   ├── src/compute/       # Quantization, fused GEMV (OXK), attention, KV caches
│   ├── src/model/         # Architectures, generation, sampling, speculative decoding
│   ├── src/backends/      # CUDA (.cu), Vulkan (vk.c + vk_shaders/*.comp)
│   ├── src/server/        # HTTP, SSE, WebSocket, OpenAI-compatible routes
│   ├── src/paged/         # Paged attention, continuous batching
│   ├── src/autotune/      # Hardware detect + fingerprint + tuning plan
│   ├── src/vision/ video/ # Multimodal encoders
│   ├── src/mesh/ cluster/ # Distributed inference
│   ├── src/util/          # mmap, NUMA, HF hub client, convert/quantize/merge/prune tools
│   ├── src/cli/           # args.c, commands.c, main.c
│   ├── tests/             # Criterion suite (vendored), fixtures in tests/fixtures/
│   └── scripts/           # Parity + benchmark drivers (oc_eval, oc_tokenize, oc_vkbench)
├── oxidize-training/      # Standalone C GPT trainer (CPU OpenBLAS) + corpus/eval tools
├── scripts/               # Remote bench, quant/publish, Modal harnesses (see scripts/AGENTS.md)
├── docs/                  # Research notes; many predate the C-only tree
└── notebooks/             # Colab / Kaggle notebooks
```

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Add model architecture | `oxidize-c/src/model/*_arch.c`, `arch.c`, `llama.c` | `llama.c` is the 9.5k-line main forward path |
| Add quantization type | `oxidize-c/src/compute/quantization.c` | Also the type enum in `include/oxidize/gguf.h` |
| Fused CPU kernels | `oxidize-c/src/compute/oxk*.c`, `matvec.c` | Must match the scalar reference bit-exactly |
| CUDA fast path | `oxidize-c/src/backends/cuda*.cu` | `make cuda`; `cuda_stub.c` is the CPU-build stand-in |
| Vulkan path | `oxidize-c/src/backends/vk.c`, `vk_shaders/` | `make vulkan`; shaders compile to `*.spv.h` |
| Tokenizer change | `oxidize-c/src/format/tokenizer_*.c` | Parity driver: `scripts/tokenizer_parity.py` |
| Server route | `oxidize-c/src/server/openai.c`, `http.c` | |
| CLI flag / subcommand | `oxidize-c/src/cli/args.c`, `commands.c` | |
| Speculative decoding | `oxidize-c/src/model/{mtp,dspark,dflash,dflash2,eagle3,eagle4}.c` | |
| MoE expert streaming | `oxidize-c/src/model/expert_stream.c`, `moe.c`, `prerouter.c` | |
| Autotune | `oxidize-c/src/autotune/` | `--auto --no-auto --print-plan` |
| Training from scratch | `oxidize-training/src/train_gpt.c` | |

## COMMANDS
```bash
make                      # CPU build -> oxidize-c/oxidize-c (root Makefile forwards to oxidize-c/)
make lib                  # oxidize-c/liboxidize-c.a
make avx512 | cuda | vulkan
make lint                 # clang-tidy

# Tests (run from oxidize-c/)
make test_runner && ./test_runner --jobs 3          # full suite, capped workers
make test TEST_FILTER='gguf/*'                      # one suite
make test_runner SANITIZE=0 && ./test_runner --jobs 3   # hosts without libasan

# Run
./oxidize-c/oxidize-c --model model.gguf --prompt "hi"
./oxidize-c/oxidize-c --model model.gguf --serve-api --port 8080

# Trainer
make -C oxidize-training && make -C oxidize-training smoke
```

## CONVENTIONS
- C11, `-Wall -Wextra -Werror`. The default build links only libc, libm, libpthread; every backend is behind a build flag (`OC_CUDA`, `OC_VULKAN`, `OC_AVX512`).
- `OcPascalCase` types, `oc_snake_case` functions, `OC_SCREAMING_CASE` macros. Public functions return `OcError`.
- One `tests/test_<module>.c` per `src/<module>.c`; Criterion provides `main()`.
- Kernel parity is a hard invariant: SIMD and GPU kernels match the scalar reference exactly (integer) or within 1e-4 relative (FP).
- Comments that say "port of `oxidize-core/src/...`" point at the removed Rust engine (tag `pre-c-only`).
- Scripts go in `scripts/`; local scratch in `scripts/local/` (gitignored). Never dump one-off scripts at the repo root.
- Commit subjects: `oxidize-c: <what changed>`. Topic branches, PRs against `master`.

## NOTES
- The dev desktop has no libasan: use `SANITIZE=0` locally. CI runs the ASan + UBSan build.
- `models/` is gitignored.
- `docs/`, `SECURITY_MODEL.md`, `PRD.md` and several `scripts/` (for example `modal_app.py`, `bench-ai-box.sh`, `bench_iq_remote.sh`, `bench_al5_remote.sh`) still describe or drive the removed Rust/C++ code and need the tag `pre-c-only` to work.

## Learned User Preferences
- Never run the full `oxidize-c/test_runner` suite at default parallelism: each Criterion worker peaks near 3 GB and the default worker count OOMs the 28 GiB desktop. Use `--jobs 3` or less (or `CRITERION_JOBS=3`), and prefer `--filter` for targeted runs.
- Treat llama.cpp as the speed baseline; benchmark CPU deployments on the remote NUMA box `ai@192.168.1.132` when tuning.
- Prefer building and testing over starting development servers unless the user explicitly asks to run or serve; for long-running remote/Kaggle/cloud jobs, keep periodic status checks (about every 5 minutes) rather than fire-and-forget, and do not leave failing jobs unattended.
- For new MoE-style models, prefer from-scratch custom architectures with day-0 oxidize support (llama.cpp later), not only finetuning third-party bases; finish training with oxidize's custom training stack when possible and push throughput without quality collapse.
- Custom Hugging Face repos for quant/model publishing should be private unless the user explicitly requests public; uploads must include full weight artifacts (safetensors/GGUF), not only config/tokenizer files.
- Contributions should keep tests passing and use clear, ethical PR/markdown descriptions; include benchmarks when claiming performance changes.
- Avoid creating extra markdown documentation files unless asked; update README when needed.
- On feature branches, stage and commit only files related to the task; exclude unrelated workspace changes.
- One-off scripts should be gitignored (`scripts/local/`; root `/modal_*.py` is ignored). Do not leave Modal or bench scripts at the repo root.

## Learned Workspace Facts
- `oxidize-c/` has an optional `OC_CUDA` fast path and a Vulkan compute path for iGPUs; MoE-style (Edge0 / custom A3B–A4B) day-0 support for from-scratch custom arches is an active focus.
- Custom AL-family quants (`AL5`, `AL5_XS`, `AL6`, `AL8`; ggml types 240–243): AL5 is MSE-optimized 4-bit; prioritize speed without quality loss when tuning them. See `oxidize-c/cpu_kernels_spec.md`.
- Remote hosts: `ai@192.168.1.132` (primary NUMA bench: 2× Xeon Gold 5220R, 96 logical, 376 GB RAM); `ai@192.168.1.121` (~20 TB storage for large-model quant + HF publish, Cascade Lake AVX-512); `dih@192.168.1.15` (Omarchy: Ryzen/680M for oxidize-c, downloads, and local training before cloud scale-up); heavy training may move to RunPod L4-class GPUs.
- Modal harnesses need `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` in the environment; `scripts/modal_c_app.py` is the one CI uses.
