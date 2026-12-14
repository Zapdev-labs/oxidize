# Cyber-Frost-35B (qwen4exp) in oxidize-c: performance research

Status: working draft. All numbers below were measured or derived on the GMKtec NucBox M7
(Ryzen 7 PRO 6850H, Radeon 680M, 28 GiB) and the Omarchy box `dih@192.168.1.15`
(Ryzen 6850H / Radeon 680M, 23 GiB). Where a number is an estimate it is labelled.

Model: `freakyskittle/Cyber-Frost-35B-GGUF`, architecture `qwen4exp`
(Qwen4-35B-A3B base, 35B total / 3B active MoE, hyper-connections, QSA sparse
attention, PLE n-gram table, MTP head). Test file: `Cyber-Frost-35B-Q4_K_M.gguf`
(33.5 GB, 912 tensors).

---

## TL;DR

- oxidize-c could not load the llama.cpp-converted Cyber-Frost GGUF at all on master:
  the converter fuses four tensor families (`attn_qkv_gate`, `ssm_beta_alpha`,
  `hc_*_down_inject`) that the loader did not split. Fixed in this work.
- The model is completely memory-bound: 2.29 GB of weights are read per decode
  token at Q4_K_M. Roofline: 28.4 tok/s at the iGPU's measured 64.9 GB/s,
  19 tok/s at the CPU's measured 43 GB/s.
- Measured on a memory-starved box: 0.24 tok/s decode. 150k+ major page faults
  per token - the engine runs at ~600 MB/s of effective storage throughput.
  In this regime the kernel is not the bottleneck; memory is.
- Per-token phase split (same box): recurrent attention 1.56 s (30 layers),
  output mix + lm_head 1.34 s, MoE 0.74-0.89 s (40 layers), full attention
  0.36 s (10 layers), PLE 0.05 s, hyper-connections 0.05 s.
- `--gpu` had no effect on qwen4exp: the Vulkan backend only served the
  Inkling architecture. A prototype now offloads the output head to Vulkan
  behind `--gpu` (section 7.5); the full path is greenfield but can reuse the
  runtime, the grouped-MoE scaffolding, and the NVFP4 matvec/matmul shaders.
- Biggest levers, in order: fit the working set in memory (quant + residency),
  speculative decoding to amortize weight reads (MTP is already 1.6 tok/step at
  60% acceptance), kernel rewrites for the quant types that lack fused dots
  (IQ4_NL, IQ4_XS, IQ2_*), QSA sparse attention for long context, then Vulkan
  offload of the dense per-token weights.

---

## 1. Hardware envelope

Measured with `oc-vkbench` (Vulkan) and a pthread streaming kernel (CPU) on the 680M:

| Metric | Measured | Notes |
|---|---:|---|
| iGPU read bandwidth | 64.9 GB/s | device-local heap; host heap and stream heap 64.5-64.8 |
| CPU read bandwidth | 43.3 GB/s | 8 threads, 512 MiB x 2 arrays |
| CPU triad (NT stores) | 14-20 GB/s | write bandwidth is much lower than read |
| GPU dispatch + barrier | 2.24 us | GPU-side timestamp, 2.31 us wall |
| GPU submit + fence wait | 43.1 us | one command buffer round trip |
| LDS per workgroup | 64 KiB | maxComputeSharedMemorySize |
| Subgroup size | 64 (wave64) | wave32 only via `RADV_PERFTEST=cs_wave_32` |
| fp16 / int8 / dp4a | yes | packed fp16 ~2x fp32; dp4a ~13 TOPS |
| Cooperative matrix | not usable on RDNA2 | extension listing on the 680M comes from RADV's llvmpipe device; llama.cpp reports "matrix cores: none" |
| Timestamp period | 10 ns | |

Note: the `dih@192.168.1.15` 680M measured only 10.5 GB/s in `oc-vkbench`
because RADV spills into GTT by default there; `RADV_PERFTEST=nogttspill`
gives 53.6 GB/s (5x). `oc_vk_init` now sets that default before instance
creation, keeping any explicit `RADV_PERFTEST` from the user. The iGPU clock
also idles at 200-400 MHz but ramps to 2200 MHz under sustained load, so the
clock is not the cap. GPU numbers in this report come from the full-clock
680M (64.9 GB/s) unless the .15 box is named.

Memory on `.15` (23.8 GB total): about 6.6 GB of process RSS, ~4.6 GB of RAM
held by zram-compressed swap (21.5 GB of swap in use overall), and only
3-4 GB available. A user cgroup reservation is possible without root:
`systemd-run --user --scope -p MemoryMin=2G ...` writes `memory.min` in the
delegated user slice, which protects the model's hot pages from reclaim by
other workloads.

Decode is far below the machine balance point (roughly 55 FLOP/byte), so every
decision follows bandwidth, not FLOPs.

## 2. The model

### 2.1 GGUF metadata (Q4_K_M, direct read of the header)

| Property | Value |
|---|---|
| Blocks | 41 (40 trunk + 1 MTP/nextn), embedding 2048, vocab 248320 |
| Attention | 16 Q heads, 2 KV heads, head_dim 256, RoPE dim 64 (sections 11/11/10), theta 1e7 |
| Layer pattern | 30 Gated DeltaNet (recurrent) + 10 QSA full attention, one full layer every 4 |
| GDN | conv kernel 4, state 128, group count 16, dt rank 32, inner size 4096 |
| QSA indexer | 4 heads, key length 128, top-k budget 2048, compress ratio 4 |
| Hyper-connections | 4 streams, low rank 256 (hc_dim 8192) |
| MoE | 256 experts, top-8, expert FFN 512, shared expert 512, all layers |
| PLE | 1 layer, 16 heads x 128 dim, n-gram 3, 8 heads per n-gram, conv kernel 4, table [128, 160003584] |
| MTP | 1 nextn block, draft k=3 |

### 2.2 Per-token weight traffic (Q4_K_M, from the tensor table)

Experts are counted at top-8/256; the PLE table counts 24 gathered rows; embeddings
count one row.

| Component | MB/token |
|---|---:|
| Dense block weights, all 40 layers (attention, GDN, QSA, HC, shared expert, SSM/PLE projections) | 1242 |
|   of which hyper-connections | 214 |
|   of which shared expert | 79 |
|   of which SSM/PLE projections and convs | 160 |
| Routed experts (8/256 of the 20.0 GB expert tensors) | 626 |
| lm_head (Q6_K, read in full) | 420 |
| Embedding (one row), PLE table (24 rows of 72 B) | ~0 |
| **Total** | **~2290** |

The 1242 MB row sums non-expert tensors in `blk.0`–`blk.39`, excluding the MTP block; the three
"of which" rows are its breakdown and must not be added again.

Roofline at 64.9 GB/s: **28.4 tok/s**. At the CPU's 43.3 GB/s: **19.0 tok/s**.

The counterintuitive part: routed experts are 87% of the parameter count but only
27% of per-token traffic because 248 of 256 are skipped. Dense per-token weights,
above all the attention projections and the lm_head, dominate.

## 3. Engine status (oxidize-c master, 97b31a05)

- The qwen4exp CPU path is complete for dense attention and GDN, with grouped
  latent MoE, expert streaming, MTP and hyper-connections. Model-free coverage:
  `tests/test_exl3_qwen4exp.c` and `tests/test_latent_moe.c`.
- **Loader gap (fixed here):** llama.cpp's converter writes fused
  `attn_qkv_gate`, `ssm_beta_alpha` and `hc_{attn,ffn}_down_inject` tensors;
  oxidize-c expected the unfused names. The model failed with
  `qwen4exp recurrent tensor shape mismatch in blk.0`.
- **QSA is not implemented**: decode rejects positions at or beyond the
  2048-token indexer budget. Batched prefill still uses dense attention there,
  so longer prompts can produce different logits.
- **No GPU path**: `--gpu` is parsed but only the Inkling driver consumes it.
  The Vulkan shader set has no K-quant GEMV (weights are NVFP4 in the Inkling
  driver), no GDN kernel, no HC kernel, no PLE gather and no QSA indexer.
- Quant kernel coverage (CPU): Q4_K/Q6_K/Q3_K/Q2_K/Q8_0/Q5_K have fused AVX2
  dots; IQ4_NL, IQ4_XS and the IQ2 family do not (scalar dequant + f32 dot),
  which matters because PLE is IQ4_NL and IQ2_M is the smallest quant.

## 4. Measured baseline and profile

Box: `dih@192.168.1.15`, Q4_K_M, `--threads 8 --ctx 512 --stream-experts`.
The box had ~3 GB of usable page cache (23 GB RAM, 15 GB held by zram swap of
other workloads), so the 33 GB checkpoint cannot be cached.

| Run | Result |
|---|---|
| prompt "Hello", 1 token prefill | 5.49 s (0.18 tok/s) |
| 8 decode tokens | 33.1 s = **0.24 tok/s** (cold) / **0.35 tok/s** (warm page cache) |
| 8 tokens with `--mtp` | 32.5 s = 0.25 tok/s (cold), **0.56 tok/s** (warm) |
| MTP acceptance (`OC_MTP_DEBUG`) | 3/5 drafts accepted (60%), 1.60 tokens/step |
| 256-token prefill (warm) | 9.93 tok/s |
| Major faults | 150k-160k per token (~600 MB/token re-read from storage) |

Reference on the same box, llama.cpp Vulkan (`qwen4-dflash2.service`:
Qwen4-35B-A3B UD-IQ2_XS + DFlash2, 100% GPU-resident, 14.7 GB GPU memory,
262k ctx): **12.7 tok/s decode** (32 tokens in 2.51 s, i.e. 2.67 tokens per
decode call with the drafter; the server's own gauge reported 12.3 tok/s) and
**28.1 tok/s prefill** on a 30-token prompt. That is
the number an oxidize-c Vulkan path has to beat or match on this hardware.

`bench` reports zero decode tokens for this model: the synthetic prompt makes the
greedy next token EOS, and `oc_dspark_advance` returns no tokens. Use the
`prompt` subcommand for decode timing, or `bench` only for prefill.

Phase profile per token (`OC_Q4E_PROF=1`, ~4.1 s/token):

| Phase | ms/token | Share | Notes |
|---|---:|---:|---|
| Recurrent attention (30 layers) | 1564 | 38% | ~52 ms/layer, ~615 MB/s effective |
| Output HC mix + lm_head + softcap | 1342 | 33% | 417 MB at ~310 MB/s |
| MoE FFN (40 layers) | 737-890 | 18-22% | ~19-22 ms/layer |
| Full attention (10 layers) | 364 | 9% | ~36 ms/layer |
| PLE | 47 | 1% | |
| HC + MoE HC | 50-55 | 1% | |
| Embedding | 0.2 | 0% | |

MoE sub-profile (same box, one fully cached token, `moe` split by
`OC_Q4E_PROF`):

| Sub-phase | ms | Notes |
|---|---:|---|
| expert stream touch (populate) | 76-175 | page-table walks over resident spans |
| gate/up fused matvec | 15-26 | 18 projections, one Q8_K activation |
| down multi-input matvec | 9-17 | 9 projections |
| router matvec + softmax + top-8 | 2.5-3.5 | serial selection over 256 slots |
| SwiGLU | 0.1 | already parallel |

The eager `MADV_POPULATE_READ` pass dominates MoE whenever the page cache
already holds the weights. `oc_expert_stream_touch` now tracks major faults
and re-arms eager population after 64 or more major fault events between demand touches, with
`OC_EXPERT_POPULATE=always|never` to override. Measured on .15: fault time
drops to 0.2 ms on a cached token while a memory-starved run still populates
(350-420 ms), which is the intended behaviour.

Every phase runs at 300-1000 MB/s of effective weight throughput, i.e. storage
speed, not DRAM speed. The profile is what a disk-bound engine looks like.

## 5. Gap analysis

Three regimes matter:

- **R1, memory-starved (<= 4 GB cache, what we could measure):** 0.24 tok/s.
  Ceiling is set by storage; the only wins are fewer bytes per token
  (smaller quant, speculative decoding) and keeping the hottest tensors resident.
- **R2, fits in DRAM, CPU only (28 GB box):** roofline 19 tok/s. The engine's
  kernel efficiency decides how close we get; the gap to llama.cpp-class
  numbers (11-23 tok/s reported for comparable 30B-A3B MoEs on a 680M) is the
  target.
- **R3, Vulkan offload on the 680M:** roofline 28 tok/s, but the dense weights
  alone exceed the ~12 GB device heap, so the realistic design is dense
  weights on GPU + experts/PLE on CPU, with a ceiling around 22-26 tok/s if
  the engines overlap and ~15-18 tok/s if not.

## 6. Optimization catalog

Ranked by expected value across regimes. R1 = memory-starved (measured), R2 = fits in
28 GB DRAM CPU-only, R3 = Vulkan offload. Gains are estimates from the cost model
unless marked measured.

| # | Change | Regime gain | Effort | Risk |
|---|---|---|---|---|
| P0 | **Resident hot set + streaming policy**: pin lm_head + HC + shared (0.71 GB) first, then the recurrent attention dense set (1.24 GB); keep experts cold-streamed | R1 1.5-3.5x | M | low, no numerics |
| P1 | **Quant choice**: Q3_K_M (~27 GB) is the largest quant that can fit R2; IQ2_M only if fused IQ2 dots land | R1 1.25x, enables R2 | S | medium (quality) |
| P2 | **Fault/IO overhead**: hugepage-backed page cache, readahead tuning, batched reads, drop DONTNEED-after-use | R1 1.1-1.3x | S | low |
| P3 | **Spec-decode repair (MTP)**: verify the full draft chain in one batched forward, cap the expert union, adaptive k | R1/R2/R3 1.1-1.6x | M | medium |
| P4 | **AVX2 kernel rewrites**: Q4_K x Q8_K GEMV first, then Q6_K (lm_head), Q5_K, Q8_0; fused IQ4_NL/IQ4_XS/IQ2 later | R2 1.15-1.3x | M | low (bit-exact tests) |
| P5 | **Layer pipeline + prefetch**, HC folded into matmul epilogue | R2 1.1-1.2x | M | low-medium |
| P6 | **Vulkan qwen4exp path** (section 7) | R3 1.3-1.8x over CPU | L | high |
| P7 | **DFlash2 395M drafter** pairing (only if hidden size matches) | R2 1.3-1.7x | M-L | medium |
| P8 | **QSA indexer**: correctness gate past 2048 tokens, cuts KV bytes at long context | enables long ctx | M-L | medium |
| P9 | **HC fusion**: one pass, down+inject in one matvec, branchless AVX2 sigmoid fold | 1.02-1.05x | S-M | low |
| P10 | PLE row cache | **skip** - rows rarely repeat; prefetch + huge pages instead | S | low |

Key quantitative warnings from the analysis:

- In R1 the working set (2.29 GB) is close to the usable cache (~3 GB), so plain LRU
  thrashes. Pinning pays only with a policy that prevents streamed experts from
  evicting the pinned pages.
- Multi-draft verification multiplies the *expert union*: 4 positions x top-8/256
  is ~30 distinct experts without routing correlation, i.e. ~2.34 GB of expert
  reads per step (30 x 20.0 GB / 256); correlated MTP routing cuts it to ~12-16
  experts. That is why cold MTP runs showed no gain. Cap k so the union stays
  <= 2x top-8.
- QSA is a correctness gate that changes the attention op in both backends, so it
  should land before the Vulkan path, not after.
- `RLIMIT_MEMLOCK` is 8 MiB (hard limit) on both test boxes, so `mlock()` of the
  multi-GB dense set fails unless `LimitMEMLOCK` is raised in the systemd unit or
  `/etc/security/limits.conf`. A failed lock leaves the range mapped but
  unlocked. The helper does not copy weights into anonymous memory.
- The 15 GB held by zram on the test box is an environment issue, not an oxidize-c
  bug. Reclaiming it increases the available page cache, but the 33.5 GB
  checkpoint still exceeds the machine's 23.8 GB of RAM.

## 7. Vulkan design for qwen4exp

The measured hardware envelope (section 1) rules out compute-bound tricks: dp4a is
13 TOPS but decode needs only ~1-2% of it. The only thing that matters is streaming
2.29 GB/token at as close to 65 GB/s as possible, and the only place Vulkan wins over
the CPU is that the GPU reaches 65 GB/s where the CPU reaches 43 GB/s (and, on a
memory-starved box, where the GPU buffer is pinned while the CPU page cache thrashes).

### 7.1 Offload order

1. **lm_head + output mix** (0.42 GB/token). One dependency-free GEMV over 248320
   rows; on the measured box it was the worst CPU phase (1.3 s, ~0.3 GB/s). It is
   also the smallest upload and the easiest correctness check (logit diff vs CPU).
2. **Dense attention/GDN/QSA projections + hyper-connections + shared experts**
   (1.33 GB/token). Same GEMV shape, plus HC kernels.
3. **Routed experts** (0.63 GB/token) once the expert cache fits the device heap;
   until then, resident experts on GPU and overflow experts on CPU in the same
   layer (fork-join), never copied to GTT.
4. **PLE stays on the CPU forever**: it is a random 72-byte row gather from an
   11.5 GB table, latency-bound, with a conv ring that depends on history.

### 7.2 New code

`src/model/qwen4_vk.c` (+ `include/oxidize/qwen4_vk.h`), parallel to
`inkling_vk.c` rather than folded into it:

- `kquant_mv.comp` / `kquant_mm.comp`: K-quant x int8 GEMV/GEMM, one pipeline per
  type (Q4_K, Q6_K, Q8_0 first), modelled on `nvfp4_mv.comp` (activations in int8,
  dp4a, f32 dequant tail).
- `hc_mix.comp`: fused multi-stream RMSNorm -> down -> SiLU -> up -> sigmoid-gated
  mean, plus the combine.
- `gdn_step.comp` (stage 3): delta-rule state update, one workgroup per value
  head; reuse `conv.comp` for the 4-tap conv.
- Attention: reuse `attn_body.glsl` with qwen4 specialization constants (no sink,
  no relative bias, IMROPE, int8 KV).

The runtime `vk.c` needs one extension: a 2-slot submit ring so the CPU can do
prerouter prefetch and sampling while the GPU runs the current token.

### 7.3 Residency and synchronization

- Dense weights + KV + activations fit in the ~12 GB device heap; experts go to a
  LRU cache in the remainder; PLE and overflow experts stay in the CPU mmap.
- Never copy an expert to GTT "just in case": that is double traffic for the same
  math and double-counts against page cache.
- Keep the BIOS carveout modest; a large carveout starves the page cache the PLE
  and expert streams still need.
- Target 1 submit per token (43 us = 0.1-0.4% of a token at 18-28 tok/s). Dispatch
  count is the real cost: 2.24 us x ~2000 dispatches is 4.5-5.5 ms, so fuse HC,
  norm+quant+linear and use indirect MoE dispatch.
- Host-written buffers that can be rewritten while the GPU reads must be
  HOST_COHERENT (cached), never STREAM; double-buffer per slot, weights immutable.
  This is the discipline that avoids the 680M async corruption llama.cpp hits.
- The 680M's integer-dot path has a known llama.cpp NaN bug (#31509). Defend:
  f32 activation scale/sum, all operands provably int8, `precise` on scale chains,
  and a per-block non-finite canary.

### 7.4 Expected throughput

Ceiling 28.4 tok/s (2.29 GB at 65 GB/s). Staged estimates at ~50 GB/s sustained
GPU + CPU remainder:

| Stage | Scope | tok/s (healthy box) |
|---|---|---|
| 0 | CPU today | 3.5-19 (roofline-dependent; 0.24 measured in R1) |
| 1 | lm_head on GPU | +15-20% |
| 2 | + dense projections, HC, shared experts | 8-10 |
| 3 | + MoE and GDN on GPU, 1 submit | 15-21 |
| 4 | + MTP batched verify | 25-40 effective |

### 7.5 Prototype built and validated

`qwen4_vk.c` + `kquant_mv.comp` (Q6_K x f32 GEMV) offload the lm_head behind
`--gpu`; the weights are repacked once into 16-byte-aligned blocks and stay
resident in a Vulkan buffer.

- Correctness: `OC_Q4E_GPU_CHECK=1` runs both heads and compares. After fixing
  the qh byte offset, top-1 agrees and the GPU value equals the exact-f32 dot
  (16.0320) against the CPU's int8-quantized reference (16.1626); max|diff| over
  248k logits is 0.44, which is the CPU path's activation quantization error.
- Speed on .15: GPU head 45 ms before the RADV fix and 23.6 ms with `nogttspill`
  (now the runtime default), versus 12-14 ms for the CPU head with a warm page
  cache and ~1300 ms when the box is memory-starved (the CPU head re-reads
  417 MB from disk; the Vulkan buffer stays resident). The shader is now
  instruction-bound rather than bandwidth-bound, so dp4a and vectorized
  activation loads are the next step.
- The .15 iGPU measured 10.5 GB/s under RADV's default GTT spill and 53.6 GB/s
  with `RADV_PERFTEST=nogttspill`, now set by `oc_vk_init`. On a full-clock
  680M (64.9 GB/s) the same kernel is expected at ~8 ms including dispatch and
  readback.
- Lesson recorded: 16-bit buffer-reference loads over 2-byte-aligned Q6_K blocks
  were not reliable; the 16-byte-aligned repack plus 32-bit word loads is the
  layout to keep.

## 8. QSA (sparse attention) implementation map

QSA is fully specified by the llama.cpp reference and oxidize-c already binds all
four indexer tensors but never uses them. Summary of the design worked out:

- Separate MQA indexer cache per QSA layer, one cell per position holding
  `[raw key | pooled key]` (128-wide each). Pools are `kpool = 4` consecutive
  cells; a pool's pooled key is the RMSNorm+RoPE'd mean of its members' raw keys,
  stored at the pool's last member and rotated at the first member's position.
- Score `pool = 1/sqrt(128) * sum_h ReLU(q_h . pooled)`, top-k over pools
  (2048/4 = 512) plus the incomplete tail of `(pos+1) % kpool` cells.
- Feed attention a sorted cell list, never a dense mask. Decode: extend
  `OcKvView` with `cells/n_cells` and add a list-driven variant beside
  `oc_attn_flash_decode_range`. Prefill: pass per-row `[lo,hi]` range lists into
  `oc_attn_flash_prefill` and mask tile columns against them (monotonic cursors).
- oxidize-c gaps found: prefill has no QSA budget guard (decode does); indexer
  tensor shapes are never validated; the native EXL3 loader refuses indexer
  checkpoints; only one compress ratio is kept (needs a per-layer map).
- Memory at 1M context: f16 indexer cache for 11 cache layers is 5.9 GB, +48%
  over a Q8 main KV, and must be folded into `oc_llama_kv_cache_bytes`.
- Work order: config/shape validation -> indexer cache and pooling -> bounded
  min-heap top-k -> list-driven decode attention (reuse the range kernel plus
  merge first as a correctness reference) -> prefill range lists -> rewind,
  prefix-copy and EXL3 integration. Verify dense-vs-QSA equality below budget
  with the existing synthetic qwen4exp fixture.

## 9. Kernel design notes

- **No cooperative matrix on RDNA2.** A direct per-device probe settles it: the
  `VK_KHR_cooperative_matrix` entries seen in vulkaninfo belong to llvmpipe
  (the CPU Vulkan device); RADV gates the extension on GFX11+. RDNA2 has no WMMA.
  Kernels must use packed FMA and dp4a.
- **Decode GEMV**: one 16-lane clique per 256-weight superblock, 2 rows per
  256-thread workgroup, 4 dp4a per 16 weights, weight-hoisted across columns
  (`R x C <= 16` accumulators). Expect 80-90% of DRAM read bandwidth; ALU is
  ~10% utilized at decode, so never trade memory-level parallelism for ALU.
- **Prefill GEMM**: 128x64x32 tiles with 4 waves, 8x8 or 8x16 per-lane register
  tiles, SoA LDS staging (removes the measured 2-way bank conflict), Q8_K
  activation quantized once, Q4_K unpacked in-register, one fp32 rescale per
  32-weight sub-block. Expect 50-65% of the 13 TOPS dp4a peak.
- **QSA attention**: gather selected cells (no mask), int8 K with dp4a QK,
  fp16 V, clustered subgroup reductions, double-buffered K tile. At 100k context
  this is a ~50x work reduction versus dense.

## 10. Speculative decoding

MTP is implemented for qwen4exp (`--mtp`, greedy only). Measured on
Dark-Frost-35B Q4_K_M (same architecture), per-draft acceptance falls with
depth while tokens/step plateaus at 1.50 from draft depth 2:

| `--draft-tokens` | acceptance | tokens/step |
|---|---:|---:|
| 1 | 33% | 1.33 |
| 2 | 27% | 1.50 |
| 3 | 19% | 1.50 |

`--draft-tokens` used to be silently ignored by the subcommand form (it was
missing from `OcCliContext`), so every run drafted once; that is fixed. The
economics:

- The CLI defaults `--draft-tokens` to **1** (`main.c:603`). The help text,
  `args.h` and `OC_MTP_DEFAULT_DRAFT` disagree (4, 0=4, 3); the qwen4exp path
  actually uses 1 unless asked.
- Per round: `k+1` target verify rows (one batched lm_head read), `k-1` extra
  nextn-block passes and **`k-1` extra full lm_head matvecs** (417 MB each),
  plus a catch-up pass. At k=4 that is ~1.25 GB of extra lm_head reads per step,
  which is why more drafts is not automatically better on a bandwidth-bound box.
- The expert union also grows: 4 verify positions x top-8/256 is ~30 distinct
  experts without routing correlation (~2.34 GB of expert reads at 20.0 GB /
  256 experts), versus ~12-16 with correlated routing. Cap k so the union
  stays <= 2x top-8.
- The obvious fix for draft cost: `q4e_mtp_head_argmax` always runs a full
  vocab matvec. Threading the top-k candidate ids from the last verify logits
  into it (vLLM-style index sharing) reduces a 417 MB read to k x 2048 weights
  per draft. The verify `mm_batch` must stay full for exact greedy acceptance.
- Robustness bugs found and fixed in this branch: the verify error path left
  recurrent/PLE state past P (the head is now poisoned so a retry fails
  loudly), RQ KV with `window <= k+1` could silently corrupt the ring (the
  draft is now shrunk to the window or refused), and the debug print read
  uninitialized `g[k+1..4]` (now prints only initialized entries).

DFlash2 is the stronger drafter (395M params, 5 layers, block 8, AL ~4.3 on the
official card) and its GGUF on this box is hidden-size compatible with the target
(2048) with taps at layers 20/24/28/32/36. oxidize-c has `dflash2.c`, but no
qwen4exp tap plumbing, so pairing it is a separate medium-large project. On a
bandwidth-bound box it is the highest-upside speculative option: 8 verify rows
read the weights once, and the drafter's own 0.8 GB is paid once per step.

## 11. Validation plan

Run these commands from `oxidize-c/`.

- Model-free: `make test TEST_FILTER='exl3_qwen4exp/*'` and `make test TEST_FILTER='latent_moe/*'`.
- Real model: `./oxidize-c bench --model Cyber-Frost-35B-Q4_K_M.gguf
  --threads 8 --ctx 2048 --stream-experts --bench-prompt-tokens 512
  --bench-decode-tokens 64 --bench-warmup 0 --bench-iters 3 --bench-no-eos --json`.
- Phase profile: `OC_Q4E_PROF=1` (added in this work).
- MTP: `OC_MTP_DEBUG=1`.
- Routing: `OC_MOE_DUMP=<file>`.
- Vulkan kernels: `make oc-vkbench` then `./oc-vkbench bw disp mm moe`.

## Appendix: commands used

```bash
cd oxidize-c
# build (on dih@192.168.1.15, Vulkan headers from ~/vulkan-prefix/include)
make -j8
make vulkan VULKAN_INCLUDE=$HOME/vulkan-prefix/include -j8

# run
./oxidize-c prompt --model ~/models/cyber-frost-35b/gguf/Cyber-Frost-35B-Q4_K_M.gguf \
  --prompt "Hello" --n-predict 8 --threads 8 --ctx 512 --stream-experts
OC_Q4E_PROF=1 ./oxidize-c prompt ...   # phase timing
OC_MTP_DEBUG=1 ./oxidize-c prompt ... --mtp --temperature 0

# bench
./oxidize-c bench --model ... --threads 8 --ctx 2048 --stream-experts \
  --bench-prompt-tokens 512 --bench-decode-tokens 64 --bench-warmup 0 \
  --bench-iters 3 --bench-no-eos --json
```
