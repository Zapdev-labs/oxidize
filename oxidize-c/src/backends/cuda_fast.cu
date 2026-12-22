/*
 * cuda_fast.cu — fully-asynchronous forward path for dense llama-family
 * models.
 *
 * The legacy per-token forward (cuda.cu::oc_cuda_forward) submits ~400
 * kernels through the synchronizing default stream and drains three compute
 * streams twice per layer — on the order of sixty host synchronizations plus
 * a vocab-sized logits copy per token. On a virtualized GPU the launch and
 * sync latency dominates the actual bandwidth-bound work by nearly an order
 * of magnitude.
 *
 * This file removes the host from the loop entirely:
 *
 *   - A 16-byte state {token, pos, step} lives in device memory. Every
 *     dynamic value a kernel needs — the token to embed, the absolute
 *     position for RoPE / KV-cache addressing / attention length, the ring
 *     slot for the emitted token — is read from it at execution time.
 *   - One non-blocking stream carries the whole sequence. A decode step is
 *     a fixed kernel chain (embed -> 28 layers -> final norm -> lm_head ->
 *     argmax), and the argmax kernel itself writes the winning token back
 *     into the state and bumps pos/step, so step N+1 needs nothing from the
 *     host. Greedy decode becomes a self-driving device program.
 *   - Because every kernel's parameters are static pointers, the step can be
 *     captured once into a CUDA graph and replayed per token, which cuts
 *     host launch overhead to a single cudaGraphLaunch and shrinks the
 *     GPU-side inter-kernel gaps to sub-microsecond graph-node latency.
 *   - The prompt is batched: oc_cuda_mmq_matvec_batch dots each weight row
 *     against up to FAST_BATCH activation vectors per fetch, so prefill
 *     pays ~one weight sweep per chunk instead of per token.
 *
 * The emitted tokens land in a device ring buffer the host copies back in
 * chunks — no logits ever round-trip for greedy sampling.
 *
 * Prefill, decode and sampled steps use the same dense layer implementation.
 * Glimmer has uniform head geometry but varies window and RoPE per layer.
 */
#include "oxidize/cuda.h"
#include "oxidize/cuda_kernels.h"
#include "oxidize/cuda_mmq.h"
#include "oxidize/log.h"
#include "oxidize/quant.h"
#include "cuda_prefill.h"
#include "cuda_dflash2.h"
#include "cuda_target_sample.h"
#include "cuda_verify.h"
#include "cuda_glimmer_attn.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FAST_BLOCK         256u
#define FAST_ATTN_THREADS  128u
#define FAST_ATTN_SMEM_SCORE_CAP 4096u
#define FAST_RING_CAP      8192u
#define FAST_BATCH         128u

/* Device-resident step state. token/pos are consumed by embed/rope/KV/
 * attention; step indexes the emitted-token ring. Written only by the
 * argmax kernel (decode), k_f_set (prefill advance / sampled feed), or a
 * host memcpy at seed time. */
typedef struct {
    uint32_t token;
    uint32_t pos;
    uint32_t step;
    uint32_t pad;
} OcFastState;

/* A short exact continuation is cheap to check. Only widen after the
 * entire first span was accepted. Stay on the same MMA arithmetic as a
 * single target token, never the dynamically quantized prefill path. */
constexpr unsigned LookupMatch = 8, LookupProbe = 32, LookupRows = 128;
static_assert(LookupRows < OC_PREFILL_MIN && LookupRows + 2 <= FAST_RING_CAP);
static_assert(OC_DRAFT_SLOTS <= LookupProbe);

struct OcCudaSpec {
    OcCudaDraft *draft;
    const OcDFlash2Config *cfg;
    uint32_t block;
    float *taps;          /* verification block, followed by the prompt window */
    float *prompt_taps;   /* preserved while rejected branches are compacted */
    uint32_t prompt_len;
    float *logits;        /* reused for draft and target [capacity, vocab] */
    OcDraftTree *tree;
    uint32_t capacity;
    uint32_t *history;    /* current prompt + committed target tokens on device */
    uint32_t match;       /* start of a continuation, zero for a draft tree */
    uint32_t result[LookupRows + 2]; /* count, winning IDs, match at n + 1 */
    uint32_t next;
    OcTargetSampler *sampler;
    float temperature, top_p;
    uint32_t top_k, origin;
    uint64_t seed;
};

static void free_spec(OcCudaSpec *spec)
{
    if (!spec) return;
    oc_draft_destroy(spec->draft);
    oc_target_sampler_free(spec->sampler);
    cudaFree(spec->taps);
    cudaFree(spec->history);
    cudaFree(spec->logits);
    cudaFree(spec->tree);
    free(spec);
}

/* ─── Reductions ─────────────────────────────────────────────────────────── */

__device__ __forceinline__ float f_warp_sum(float v)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float f_warp_max(float v)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float f_block_sum(float v, float *red)
{
    v = f_warp_sum(v);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) red[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float total = 0.0f;
        const uint32_t nwarps = blockDim.x >> 5;
        for (uint32_t w = 0u; w < nwarps; w++) total += red[w];
        red[0] = total;
    }
    __syncthreads();
    return red[0];
}

__device__ __forceinline__ float f_block_max(float v, float *red)
{
    v = f_warp_max(v);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) red[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float m = red[0];
        const uint32_t nwarps = blockDim.x >> 5;
        for (uint32_t w = 1u; w < nwarps; w++) m = fmaxf(m, red[w]);
        red[0] = m;
    }
    __syncthreads();
    return red[0];
}

/* ─── State kernels ──────────────────────────────────────────────────────── */

/* Prefill advance / sampled feed: adopt `token`, step the position. */
__global__ void k_f_set(OcFastState *st, uint32_t token)
{
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        st->token = token;
        st->pos++;
    }
}

/* Rewind the ring cursor at the head of each decode submission so emitted
 * tokens always land at ring[0..n). */
__global__ void k_f_reset_step(OcFastState *st)
{
    if (blockIdx.x == 0u && threadIdx.x == 0u) st->step = 0u;
}

/* ─── Embed (f32 table fallback; packed goes through mmq getrow) ─────────── */

__global__ void k_f_embed_f32(const float *emb, const OcFastState *st,
                              float *out, size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = emb[(size_t)st->token * n + i];
}

__global__ void k_f_embed_f32_batch(const float *emb, const uint32_t *ids,
                                    float *out, size_t n, size_t stride)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[(size_t)blockIdx.y * stride + i] =
        emb[(size_t)ids[blockIdx.y] * n + i];
}

/* ─── Elementwise / norm kernels (grid.y = token index, stride = row) ────── */

/* out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i] * scale, per token row. */
__global__ void k_f_rmsnorm(const float *x, const float *w, float *out,
                            size_t n, float eps, float scale, size_t stride)
{
    const float *xr = x + (size_t)blockIdx.y * stride;
    float *orow = out + (size_t)blockIdx.y * stride;
    extern __shared__ float red[];
    const uint32_t tid = threadIdx.x;
    float acc = 0.0f;
    for (size_t i = tid; i < n; i += blockDim.x) acc += xr[i] * xr[i];
    const float inv = rsqrtf(f_block_sum(acc, red) / (float)n + eps) * scale;
    for (size_t i = tid; i < n; i += blockDim.x)
        orow[i] = xr[i] * inv * (w ? w[i] : 1.0f);
}

__global__ void k_f_logits(float *logits, uint32_t n, float scale, float cap)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = logits[i] * scale;
        logits[i] = cap > 0.0f ? cap * tanhf(v / cap) : v;
    }
}

/* x += add, then out = rmsnorm(x)*w. Aliased out==x is safe: the sum is
 * consumed into the reduction before out is written. */
__global__ void k_f_residual_rms(float *x, const float *add, const float *w,
                                 float *out, size_t n, float eps,
                                 float scale, size_t stride)
{
    float *xr = x + (size_t)blockIdx.y * stride;
    const float *ar = add + (size_t)blockIdx.y * stride;
    float *orow = out + (size_t)blockIdx.y * stride;
    extern __shared__ float red[];
    const uint32_t tid = threadIdx.x;
    float acc = 0.0f;
    for (size_t i = tid; i < n; i += blockDim.x) {
        const float v = xr[i] + ar[i];
        xr[i] = v;
        acc += v * v;
    }
    const float inv = rsqrtf(f_block_sum(acc, red) / (float)n + eps) * scale;
    for (size_t i = tid; i < n; i += blockDim.x)
        orow[i] = xr[i] * inv * w[i];
}

/* Glimmer applies a second RMSNorm after each attention/FFN projection,
 * adds the residual, then normalizes the sum for the next projection.
 * Keep a row in registers across both reductions. Use the same 256 lanes,
 * summation order and multiply rounding as the separate kernels. The
 * unnormalized residual stays available for the assistant's feature taps. */
constexpr unsigned GLIMMER_DIM = 6656;
__global__ void k_glimmer_post(float *x, float *y, const float *post, const float *next,
                               float post_eps, float eps, float scale, OcPrefillScales scales,
                               __half *next_tile)
{
    constexpr unsigned count = GLIMMER_DIM / FAST_BLOCK;
    static_assert(count * FAST_BLOCK == GLIMMER_DIM);
    __shared__ float sums[2][FAST_BLOCK / 32];
    const unsigned lane = threadIdx.x;
    const unsigned base = blockIdx.x * GLIMMER_DIM + lane;
    float row[count], ss = 0.f;
    if (scales.x) {
        const float dx = scales.x[blockIdx.x];
        #pragma unroll
        for (unsigned i = 0; i < count; i++)
            row[i] = dx * scales.w[lane + i * FAST_BLOCK] * ((const int *)y)[base + i * FAST_BLOCK];
    } else {
        #pragma unroll
        for (unsigned i = 0; i < count; i++) row[i] = y[base + i * FAST_BLOCK];
    }
    #pragma unroll
    for (unsigned i = 0; i < count; i++) ss += row[i] * row[i];
    const float r = rsqrtf(f_block_sum(ss, sums[0]) / GLIMMER_DIM + post_eps);
    ss = 0.f;
    #pragma unroll
    for (unsigned i = 0; i < count; i++) {
        const unsigned at = base + i * FAST_BLOCK;
        row[i] = x[at] + __fmul_rn(row[i] * r, post[lane + i * FAST_BLOCK]);
        x[at] = row[i];
        ss += row[i] * row[i];
    }
    if (!next) return;
    const float inv = rsqrtf(f_block_sum(ss, sums[1]) / GLIMMER_DIM + eps) * scale;
    #pragma unroll
    for (unsigned i = 0; i < count; i++) {
        const float z = row[i] * inv * next[lane + i * FAST_BLOCK];
        if (next_tile) next_tile[base + i * FAST_BLOCK] = __float2half_rn(z);
        else y[base + i * FAST_BLOCK] = z;
    }
}

/* x[i] += y[i] over the whole [n_tok, n] tile. */
__global__ void k_f_resadd(float *x, const float *y, size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

/* ─── Fused per-head [bias] -> [RMSNorm] -> RoPE over Q and K ─────────────
 *
 * One launch covers every Q and KV head of every token in the batch:
 * blockIdx.x in [0, n_head + n_kv) picks the head, blockIdx.y the token row.
 * The Qwen2-family q/k projection biases fold in here (they precede the norm
 * and rotation anyway); the v bias rides along in k_f_kvwrite below.
 *
 * pos comes from device state in decode mode (st != NULL, blockIdx.y == 0)
 * or pos0 + blockIdx.y in batched-prefill mode (st == NULL). */
__global__ void k_f_rope_qk(float *q, float *k,
                            const float *qb, const float *kb,
                            const float *qn, const float *kn,
                            uint32_t n_head, uint32_t n_kv,
                            uint32_t head_dim, uint32_t rope_dim,
                            float theta, float eps,
                            float yarn_factor, uint32_t yarn_orig_ctx,
                            uint32_t pos0, const OcFastState *st,
                            size_t tq, size_t tk, bool adjacent, const OcDraftTree *tree,
                            OcPrefillScales qs)
{
    uint32_t b = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const int64_t pos = st ? st->pos : pos0 + (tree ? tree->depth[t] : t);

    float *h;
    const float *bias, *norm;
    if (b < n_head) {
        h = q + t * tq + (size_t)b * head_dim;
        bias = qb ? qb + (size_t)b * head_dim : NULL;
        norm = qn;
    } else {
        b -= n_head;
        h = k + t * tk + (size_t)b * head_dim;
        bias = kb ? kb + (size_t)b * head_dim : NULL;
        norm = kn;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t nthreads = blockDim.x;
    extern __shared__ float red[];

    if (qs.x && blockIdx.x < n_head)
        for (uint32_t i = tid; i < head_dim; i += nthreads)
            h[i] = qs.x[t] * qs.w[blockIdx.x * head_dim + i] * ((const int *)h)[i];
    if (bias)
        for (uint32_t i = tid; i < head_dim; i += nthreads) h[i] += bias[i];
    __syncthreads();

    if (norm) {
        float sum = 0.0f;
        for (uint32_t i = tid; i < head_dim; i += nthreads)
            sum += h[i] * h[i];
        const float inv = rsqrtf(f_block_sum(sum, red) / (float)head_dim + eps);
        for (uint32_t i = tid; i < head_dim; i += nthreads)
            h[i] = h[i] * inv * norm[i];
        __syncthreads();
    }

    if (rope_dim < 2u) return;
    const uint32_t half = rope_dim / 2u;
    const float freq_mul = powf(theta, -2.0f / (float)rope_dim);
    const bool yarn = yarn_factor > 1.0f && yarn_orig_ctx > 0u;
    const float mscale = yarn ? (1.0f + 0.1f * logf(yarn_factor)) : 1.0f;
    float corr_lo = 0.0f, corr_hi = 0.0f, denom = 0.001f;
    if (yarn) {
        const float base_log = 2.0f * logf(theta);
        const float ratio_fast =
            (float)yarn_orig_ctx / (32.0f * 2.0f * 3.14159265f);
        const float ratio_slow =
            (float)yarn_orig_ctx / (1.0f * 2.0f * 3.14159265f);
        corr_lo = floorf((float)rope_dim * logf(ratio_fast) / base_log);
        corr_hi = ceilf((float)rope_dim * logf(ratio_slow) / base_log);
        if (corr_lo < 0.0f) corr_lo = 0.0f;
        if (corr_hi > (float)rope_dim - 1.0f) corr_hi = (float)rope_dim - 1.0f;
        denom = corr_hi - corr_lo;
        if (denom < 0.001f) denom = 0.001f;
    }

    if (!yarn && pos == 0) return;

    for (uint32_t i = tid; i < half; i += nthreads) {
        const float freq = powf(freq_mul, (float)i);
        float angle = (float)pos * freq;
        if (yarn) {
            if (pos == 0) {
                h[i] *= mscale;
                h[half + i] *= mscale;
                continue;
            }
            const float theta_extrap = (float)pos * freq;
            const float theta_interp = theta_extrap / yarn_factor;
            float ramp = 1.0f - ((float)i - corr_lo) / denom;
            if (ramp < 0.0f) ramp = 0.0f;
            if (ramp > 1.0f) ramp = 1.0f;
            angle = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
        }
        const float c = cosf(angle) * mscale;
        const float s = sinf(angle) * mscale;
        const uint32_t a = adjacent ? 2u * i : i;
        const uint32_t b1 = adjacent ? a + 1u : half + i;
        const float x0 = h[a], x1 = h[b1];
        h[a] = x0 * c - x1 * s;
        h[b1] = x0 * s + x1 * c;
    }
}

/* K/V cache write for a whole token row, folding in the optional v bias.
 * grid.x covers n_kv*head_dim elements, grid.y the token index. */
__global__ void k_f_kvwrite(__half *kk, __half *vv,
                            const float *k, const float *v,
                            const float *vbias,
                            size_t kv_row, uint32_t n,
                            uint32_t pos0, const OcFastState *st,
                            size_t stride, uint32_t mask)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t pos = (st ? st->pos : pos0 + blockIdx.y) & mask;
    const size_t off = (size_t)pos * kv_row + i;
    kk[off] = __float2half(k[(size_t)blockIdx.y * stride + i]);
    vv[off] = __float2half(v[(size_t)blockIdx.y * stride + i]
                           + (vbias ? vbias[i] : 0.0f));
}

/* ─── Attention, all heads × all tokens, one launch ───────────────────────
 *
 * Same structure as cuda.cu's k_attention_all_heads: per-head scratch row in
 * `scores` (stride score_stride), shared-memory query + reductions, f16 KV
 * cache. n_past is state.pos + 1 in decode or pos0 + t + 1 in prefill. */
__global__ void k_f_attention(const float *q,
                              const __half *kv_k, const __half *kv_v,
                              float *out, float *scores,
                              size_t score_stride,
                              uint32_t n_head, uint32_t n_kv,
                              uint32_t head_dim, float scale,
                              size_t kv_row,
                              uint32_t pos0, const OcFastState *st,
                              size_t tq, size_t to, uint32_t window)
{
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= n_head) return;

    const uint32_t n_past = st ? (st->pos + 1u) : (pos0 + t + 1u);
    const uint32_t kv_start = window && n_past > window ? n_past - window : 0u;

    const uint32_t tid = threadIdx.x;
    const uint32_t nthreads = blockDim.x;
    const uint32_t kv_head = h / (n_head / n_kv);
    const size_t kv_off = (size_t)kv_head * head_dim;

    extern __shared__ float smem[];
    float *qs = smem;
    float *red = smem + head_dim;

    float *sc = scores + ((size_t)t * n_head + h) * score_stride;
    float *ss = (score_stride <= FAST_ATTN_SMEM_SCORE_CAP)
              ? (red + nthreads) : sc;
    float *orow = out + t * to + (size_t)h * head_dim;
    const float *qh = q + t * tq + (size_t)h * head_dim;

    for (uint32_t d = tid; d < head_dim; d += nthreads) qs[d] = qh[d];
    __syncthreads();

    const bool pair = ((head_dim & 1u) == 0u) && ((kv_off & 1u) == 0u);
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nw = nthreads >> 5;
    if (gridDim.y > 1u) {
        /* Prefill: plenty of (head, token) blocks already saturate the
         * GPU, so make each position's K row a coalesced warp-wide read
         * with a shuffle reduction instead of thread-per-position. */
        for (uint32_t p = kv_start + warp; p < n_past; p += nw) {
            const __half *k = kv_k + (size_t)p * kv_row + kv_off;
            float s = 0.0f;
            if (pair) {
                const __half2 *k2 = reinterpret_cast<const __half2 *>(k);
                for (uint32_t d = lane; d < head_dim / 2u; d += 32u) {
                    const float2 kv = __half22float2(__ldg(&k2[d]));
                    s += qs[2u * d] * kv.x + qs[2u * d + 1u] * kv.y;
                }
            } else {
                for (uint32_t d = lane; d < head_dim; d += 32u)
                    s += qs[d] * __half2float(__ldg(&k[d]));
            }
            s = f_warp_sum(s);
            if (lane == 0u) {
                const float sv = s * scale;
                ss[p] = sv;
            }
        }
    } else {
        /* Decode: only n_head blocks are in flight — maximize memory
         * parallelism with one position per thread instead. */
        for (uint32_t p = kv_start + tid; p < n_past; p += nthreads) {
            const __half *k = kv_k + (size_t)p * kv_row + kv_off;
            float s = 0.0f;
            if (pair) {
                const __half2 *k2 = reinterpret_cast<const __half2 *>(k);
                for (uint32_t d = 0; d < head_dim / 2u; d++) {
                    const float2 kv = __half22float2(__ldg(&k2[d]));
                    s += qs[2u * d] * kv.x + qs[2u * d + 1u] * kv.y;
                }
            } else {
                for (uint32_t d = 0; d < head_dim; d++)
                    s += qs[d] * __half2float(__ldg(&k[d]));
            }
            const float sv = s * scale;
            ss[p] = sv;
        }
    }
    __syncthreads();

    float m = -INFINITY;
    for (uint32_t p = kv_start + tid; p < n_past; p += nthreads)
        m = fmaxf(m, ss[p]);
    const float max_score = f_block_max(m, red);
    __syncthreads();

    float local_sum = 0.0f;
    for (uint32_t p = kv_start + tid; p < n_past; p += nthreads) {
        const float e = __expf(ss[p] - max_score);
        ss[p] = e;
        local_sum += e;
    }
    const float denom = f_block_sum(local_sum, red);
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    if (pair) {
        const size_t vs = (size_t)kv_row >> 1;
        for (uint32_t d2 = tid; d2 < head_dim / 2u; d2 += nthreads) {
            float acc0 = 0.0f, acc1 = 0.0f;
            const __half2 *vb = reinterpret_cast<const __half2 *>(
                kv_v + kv_off) + (size_t)d2;
            uint32_t p = kv_start;
            for (; p + 4u <= n_past; p += 4u) {
                const __half2 v0 = __ldg(vb + (size_t)p * vs);
                const __half2 v1 = __ldg(vb + (size_t)(p + 1u) * vs);
                const __half2 v2 = __ldg(vb + (size_t)(p + 2u) * vs);
                const __half2 v3 = __ldg(vb + (size_t)(p + 3u) * vs);
                const float2 f0 = __half22float2(v0);
                const float2 f1 = __half22float2(v1);
                const float2 f2 = __half22float2(v2);
                const float2 f3 = __half22float2(v3);
                acc0 += ss[p] * f0.x + ss[p + 1u] * f1.x
                      + ss[p + 2u] * f2.x + ss[p + 3u] * f3.x;
                acc1 += ss[p] * f0.y + ss[p + 1u] * f1.y
                      + ss[p + 2u] * f2.y + ss[p + 3u] * f3.y;
            }
            for (; p < n_past; p++) {
                const float2 fv = __half22float2(
                    __ldg(vb + (size_t)p * vs));
                acc0 += ss[p] * fv.x;
                acc1 += ss[p] * fv.y;
            }
            orow[(size_t)d2 * 2u]     = acc0 * inv_denom;
            orow[(size_t)d2 * 2u + 1u] = acc1 * inv_denom;
        }
    } else {
        for (uint32_t d = tid; d < head_dim; d += nthreads) {
            float acc = 0.0f;
            const __half *vb = kv_v + kv_off + d;
            uint32_t p = kv_start;
            for (; p + 4u <= n_past; p += 4u) {
                const float v0 = __half2float(__ldg(vb + (size_t)p * kv_row));
                const float v1 = __half2float(
                    __ldg(vb + (size_t)(p + 1u) * kv_row));
                const float v2 = __half2float(
                    __ldg(vb + (size_t)(p + 2u) * kv_row));
                const float v3 = __half2float(
                    __ldg(vb + (size_t)(p + 3u) * kv_row));
                acc += ss[p] * v0 + ss[p + 1u] * v1
                     + ss[p + 2u] * v2 + ss[p + 3u] * v3;
            }
            for (; p < n_past; p++)
                acc += ss[p] * __half2float(
                    __ldg(vb + (size_t)p * kv_row));
            orow[d] = acc * inv_denom;
        }
    }
}

/* ─── SwiGLU over the whole [n_tok, n_ff] tile ───────────────────────────── */

__global__ void k_f_swiglu(float *gate, const float *up, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        const float s = 1.0f / (1.0f + expf(-g));
        gate[i] = g * s * up[i];
    }
}

/* ─── Argmax -> ring + state advance ──────────────────────────────────────
 *
 * Single block, warp-shuffle argmax over the vocab. Strictly-greater
 * comparisons keep the first maximum's index, matching oc_argmax. The
 * winning token is appended to the emitted-token ring AND written back into
 * the state — the next decode step embeds it without any host involvement.
 * pos and step advance as a side effect, which is what makes the whole
 * decode step a static kernel sequence. */
__global__ void k_f_argmax(const float *logits, uint32_t n,
                           uint32_t *ring, OcFastState *st)
{
    extern __shared__ float sred[];
    uint32_t *ired = (uint32_t *)(sred + blockDim.x);
    logits += (size_t)blockIdx.x * n;

    const uint32_t tid = threadIdx.x;
    float bv = -INFINITY;
    uint32_t bi = 0u;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    /* Warp reduce: larger value wins, smaller index wins ties. */
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const uint32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    if (lane == 0u) { sred[warp] = bv; ired[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float m = sred[0];
        uint32_t idx = ired[0];
        const uint32_t nwarps = blockDim.x >> 5;
        for (uint32_t w = 1u; w < nwarps; w++) {
            if (sred[w] > m || (sred[w] == m && ired[w] < idx)) {
                m = sred[w];
                idx = ired[w];
            }
        }
        if (!st) {
            ring[blockIdx.x] = idx;
            return;
        }
        const uint32_t slot = st->step;
        ring[slot] = idx;
        st->token = idx;
        st->pos++;
        st->step = slot + 1u;
    }
}

__global__ void k_spec_first(const uint32_t *ring, OcFastState *st)
{
    st->token = ring[0];
    st->pos++;
    st->step = 1;
}

__global__ void k_spec_noise(uint32_t *ids, uint32_t anchor, uint32_t mask,
                             const uint32_t *continuation)
{
    const unsigned i = threadIdx.x;
    ids[i] = i == 0 ? anchor : continuation ? continuation[i - 1] : mask;
}

/* Find the latest exact suffix with at least a probe's worth of known
 * successors. Repeated matches are resolved deterministically. The search
 * and the following D2H copy share the existing verification stream. */
__global__ void k_spec_lookup(const uint32_t *history, unsigned pos, unsigned n,
                              uint32_t *result)
{
    const unsigned length = pos + result[0] + 1;
    const unsigned end = blockIdx.x * blockDim.x + threadIdx.x + LookupMatch;
    if (end + LookupProbe > length) return;
    #pragma unroll
    for (unsigned i = 1; i <= LookupMatch; i++)
        if (history[end - i] != history[length - i]) return;
    atomicMax(result + n + 1, end);
}

/* Follow only edges matching the target's prediction. At the first miss
 * the last target token is the next anchor. A path is strictly increasing,
 * so compacting predictions in place never destroys a future source. */
__global__ void k_spec_accept(const uint32_t *ids, uint32_t n, uint32_t *result,
                              uint32_t pos, OcFastState *st, OcDraftTree *tree,
                              uint32_t *history)
{
    unsigned count = 1;
    if (tree) {
        unsigned node = 0;
        for (unsigned i = 1; i < n; i++) {
            if (tree->depth[i] != count || tree->path[i][count - 1] != node ||
                ids[i] != result[count]) continue;
            node = i;
            result[++count] = result[i + 1];
        }
        tree->accepted = node;
    } else {
        /* A linear continuation has no alternative branches. The target
         * correction at the first mismatch is already in result[count]. */
        while (count < n && ids[count] == result[count]) count++;
    }
    if (history) {
        history[pos] = ids[0];
        for (unsigned i = 1; i <= count; i++) history[pos + i] = result[i];
    }
    result[n + 1] = 0;
    result[0] = count;
    st->token = result[count];
    st->pos = pos + count;
    st->step = 0;
}

bool oc_draft_lookup_selftest(void)
{
    constexpr unsigned pos = 320, n = LookupRows;
    struct Fixture {
        OcFastState state;
        uint32_t history[pos + n + 1], ids[n], result[n + 2];
    };
    Fixture *d = nullptr;
    if (cudaMalloc(&d, sizeof(Fixture)) != cudaSuccess) return false;
    bool ok = true;
    /* A later match after a rejected ID must not resurrect the suffix.
     * A fully accepted run must retain its target-predicted bonus token. */
    const unsigned counts[] = {1, LookupMatch + 1, n - 1, n};
    for (unsigned count : counts) {
        Fixture h = {};
        for (unsigned i = 0; i <= n; i++) h.result[i] = 1000 + i;
        for (unsigned i = 0; i < n; i++) h.ids[i] = h.result[i];
        if (count < n) h.ids[count] = 42;
        const unsigned expected = count < LookupMatch ? 0 : min(pos, pos + count + 1 - LookupProbe);
        if (expected) {
            /* The second occurrence is the latest eligible one in the prompt. */
            for (unsigned i = 0; i < LookupMatch; i++) {
                h.history[i] = h.result[count - LookupMatch + 1 + i];
                h.history[expected - LookupMatch + i] = h.history[i];
            }
        }
        if (cudaMemcpy(d, &h, sizeof(h), cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false;
            break;
        }
        k_spec_accept<<<1, 1>>>(d->ids, n, d->result, pos, &d->state, nullptr, d->history);
        k_spec_lookup<<<2, 256>>>(d->history, pos, n, d->result);
        ok = cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess &&
             h.result[0] == count && h.result[n + 1] == expected &&
             h.state.pos == pos + count && h.state.token == 1000 + count &&
             h.history[pos + count] == h.state.token &&
             (count == n || h.history[pos + count + 1] == 0);
        if (!ok) break;
    }
    cudaFree(d);
    return ok;
}

/* Gather the accepted path into contiguous KV and hidden rows. Each thread
 * owns a fixed column across all rows, making the forward copy overlap-safe. */
__global__ void k_spec_compact(const OcDraftTree *tree, uint4 *k, uint4 *v,
                               const OcGlimmerSpan *spans, uint32_t pos, uint32_t layers,
                               float4 *taps, uint32_t width)
{
    const unsigned last = tree->accepted, depth = tree->depth[last];
    if (depth == last) return;
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned c = tid % 32; // 256 half values per KV row
    for (unsigned i = 1; i <= depth; i++) {
        const unsigned src = tree->path[last][i];
        if (src == i) continue;
        if (tid < layers * 32) {
            const OcGlimmerSpan layer = spans[tid / 32];
            const size_t to = (layer.first + ((pos + i) & layer.mask)) * 32 + c;
            const size_t from = (layer.first + ((pos + src) & layer.mask)) * 32 + c;
            k[to] = k[from];
            v[to] = v[from];
        }
        if (tid < width) taps[i * width + tid] = taps[src * width + tid];
    }
}

/* ─── Launch helpers ─────────────────────────────────────────────────────── */

static cudaStream_t fast_stream(OcCudaContext *ctx)
{
    return (cudaStream_t)ctx->fast_stream;
}

/* Quantize an activation tile into the shared xq scratch. Every matvec that
 * consumes this tile must be submitted before the next fast_qx — the
 * scratch is single-buffered, which is safe because stream order is also
 * program order on the fast stream. */
static bool fast_qx(OcCudaContext *ctx, const float *d_x, size_t cols,
                    uint32_t n_tok, cudaStream_t s)
{
    if (ctx->prefill && n_tok >= OC_PREFILL_MIN)
        return oc_prefill_cast(ctx->prefill, d_x, ctx->d_xh, n_tok, cols);
    if (ctx->d_output.tiled)
        return oc_verify_inputs(d_x, ctx->d_xh, n_tok, cols, s);
    return oc_cuda_mmq_quantize_x(d_x, ctx->d_xq, ctx->d_xs,
                                  ctx->d_xqsum, ctx->d_xh, n_tok, cols, cols, s);
}

/* One matvec through the dp4a path when the weight type supports it (the
 * activation must already be in the xq scratch), else the f32 mmq path —
 * single-token or batch. d_x is only read by the f32 fallback. */
static bool fast_mv(OcCudaContext *ctx, const OcCudaWeight *w,
                    const float *x, float *out, uint32_t n, cudaStream_t s,
                    OcPrefillScales *defer = nullptr)
{
    if (ctx->prefill && n >= OC_PREFILL_MIN)
        return oc_prefill_gemm(ctx->prefill, w, ctx->d_xh, out, n, defer);
    if (w->tiled)
        return oc_verify_project(w, ctx->d_xh, out, n, s);
    if (oc_cuda_mmq_xq_supported(w->qtype, w->cols))
        return oc_cuda_mmq_matvec_xq(w->qtype, w->data, ctx->d_xq, ctx->d_xs,
                                     ctx->d_xqsum, ctx->d_xh, out, n, w->rows,
                                     w->rows, w->cols, s);
    if (n == 1)
        return oc_cuda_mmq_matvec(w->qtype, w->data, x, out, w->rows, w->cols, s);
    return oc_cuda_mmq_matvec_batch(w->qtype, w->data, x, out, n,
                                    w->cols, w->rows, w->rows, w->cols, s);
}

static bool fast_argmax(OcCudaContext *ctx, cudaStream_t s)
{
    const uint32_t block = 1024;
    const size_t smem = block * (sizeof(float) + sizeof(uint32_t));
    k_f_argmax<<<1, block, smem, s>>>(ctx->d_logits, ctx->vocab_size,
                                       ctx->d_fast_ring, (OcFastState *)ctx->d_fast_state);
    return cudaGetLastError() == cudaSuccess;
}

/* Final norm -> lm_head -> scale/softcap -> optional argmax. */
static bool fast_submit_head(OcCudaContext *ctx, cudaStream_t s, bool argmax,
                             const float *x)
{
    const uint32_t embd = ctx->n_embd;
    const uint32_t block = FAST_BLOCK;
    k_f_rmsnorm<<<dim3(1, 1), block, block * sizeof(float), s>>>(
        x, ctx->d_final_norm, ctx->d_normed, embd,
        ctx->rms_norm_eps, ctx->norm_scale, 0);
    if (!fast_qx(ctx, ctx->d_normed, embd, 1u, s) ||
        !fast_mv(ctx, &ctx->d_output, ctx->d_normed, ctx->d_logits, 1u, s))
        return false;
    if (ctx->glimmer) {
        k_f_logits<<<(ctx->vocab_size + block - 1) / block, block, 0, s>>>(
            ctx->d_logits, ctx->vocab_size, ctx->logit_scale, ctx->logit_softcap);
    }
    return argmax ? fast_argmax(ctx, s) : cudaGetLastError() == cudaSuccess;
}

/* A graph replay reads its position from st. A prompt tile has a host
 * position and one row per token. Both paths use exactly the same layer. */
static bool fast_layer(OcCudaContext *ctx, uint32_t l, uint32_t n_tok,
                       uint32_t pos0, const OcFastState *st, cudaStream_t s,
                       const OcDraftTree *tree, bool linear)
{
    const uint32_t embd = ctx->n_embd;
    const uint32_t hd = ctx->head_dim;
    const uint32_t nh = ctx->n_head;
    const uint32_t nkv = ctx->n_head_kv;
    const uint32_t n_ff = ctx->n_ff;
    const float eps = ctx->rms_norm_eps;
    const uint32_t block = FAST_BLOCK;
    const uint32_t qd = nh * hd, kd = nkv * hd;

    const bool fused = ctx->glimmer && embd == GLIMMER_DIM;
    if (!fused || !l)
        k_f_rmsnorm<<<dim3(1, n_tok), block, block * sizeof(float), s>>>(
            ctx->d_bx, ctx->d_attn_norm[l], ctx->d_bnormed, embd, eps,
            ctx->norm_scale, embd);

    /* During prefill each fused norm can write the next GEMM's half tile
     * directly. The first norm and narrow verifier still produce FP32. */
    const float *x = ctx->d_bnormed;
    __half *prepared = fused && ctx->prefill && n_tok >= OC_PREFILL_MIN
        ? (__half *)ctx->d_xh : nullptr;
    /* K/V must not reuse Q's scale buffers before the rotary kernel. */
    OcPrefillScales qs = {};
    if (!fast_qx(ctx, prepared && l ? nullptr : x, embd, n_tok, s) ||
        !fast_mv(ctx, &ctx->d_attn_q[l], x, ctx->d_bq, n_tok, s,
                 kd <= OC_PREFILL_HALF_ROWS ? &qs : nullptr))
        return false;
    if (ctx->d_output.tiled && n_tok < OC_PREFILL_MIN) {
        if (!oc_verify_kv(&ctx->d_attn_k[l], &ctx->d_attn_v[l], ctx->d_xh,
                          ctx->d_bk, ctx->d_bv, n_tok, s)) return false;
    } else if (!fast_mv(ctx, &ctx->d_attn_k[l], x, ctx->d_bk, n_tok, s) ||
               !fast_mv(ctx, &ctx->d_attn_v[l], x, ctx->d_bv, n_tok, s)) {
        return false;
    }
    {
        dim3 grid(nh + nkv, n_tok);
        const unsigned threads = ctx->glimmer && hd == 128 ? hd : block;
        k_f_rope_qk<<<grid, threads, threads * sizeof(float), s>>>(
            ctx->d_bq, ctx->d_bk,
            ctx->d_attn_q_bias ? ctx->d_attn_q_bias[l] : NULL,
            ctx->d_attn_k_bias ? ctx->d_attn_k_bias[l] : NULL,
            ctx->d_attn_q_norm ? ctx->d_attn_q_norm[l] : NULL,
            ctx->d_attn_k_norm ? ctx->d_attn_k_norm[l] : NULL,
            nh, nkv, hd, ctx->l_rope_dim ? ctx->l_rope_dim[l] : ctx->rope_dim,
            ctx->rope_theta, eps, ctx->yarn_factor, ctx->yarn_orig_ctx,
            pos0, st, qd, kd, ctx->glimmer, tree, qs);
    }

    {
        const OcGlimmerSpan span = ctx->glimmer_kv ? ctx->glimmer_kv[l]
            : OcGlimmerSpan{(size_t)l * ctx->n_ctx, UINT32_MAX};
        const uint32_t kv_n = nkv * hd;
        __half *kkl = (__half *)ctx->d_kv_k + span.first * ctx->kv_row;
        __half *vvl = (__half *)ctx->d_kv_v + span.first * ctx->kv_row;
        dim3 grid((kv_n + block - 1) / block, n_tok);
        k_f_kvwrite<<<grid, block, 0, s>>>(
            kkl, vvl, ctx->d_bk, ctx->d_bv,
            ctx->d_attn_v_bias ? ctx->d_attn_v_bias[l] : NULL,
            ctx->kv_row, kv_n, pos0, st, kd, span.mask);

        const uint32_t window = ctx->l_sliding ? ctx->l_sliding[l] : 0u;
        if (ctx->glimmer_kv) {
            /* Reuse the verifier's split-KV scratch and reduction order.
             * A single wide attention launch would use prefill arithmetic. */
            const unsigned tile = linear ? OC_DRAFT_SLOTS : n_tok;
            for (unsigned i = 0; i < n_tok; i += tile)
                oc_glimmer_attn(ctx->d_bq + i * qd, kkl, vvl, ctx->d_battn + i * qd,
                                min(tile, n_tok - i), pos0 + i, st ? &st->pos : NULL,
                                window, span.mask, tree, ctx->d_bscores, s);
        } else {
            const size_t nsc = ctx->n_ctx <= FAST_ATTN_SMEM_SCORE_CAP
                             ? ctx->n_ctx : 0u;
            const size_t asmem = ((size_t)hd + FAST_ATTN_THREADS + nsc)
                               * sizeof(float);
            /* Scores are reused across tiles, independent of the GEMM width. */
            for (uint32_t t = 0; t < n_tok; t += FAST_BATCH) {
                const uint32_t rows = min(n_tok - t, FAST_BATCH);
                k_f_attention<<<dim3(nh, rows), FAST_ATTN_THREADS, asmem, s>>>(
                    ctx->d_bq + t * qd, kkl, vvl, ctx->d_battn + t * qd, ctx->d_bscores,
                    ctx->n_ctx, nh, nkv, hd,
                    ctx->attn_scale > 0.0f ? ctx->attn_scale : rsqrtf((float)hd),
                    ctx->kv_row, pos0 + t, st, qd, qd, window);
            }
        }
    }

    /* QKV's packed activation is still live. Reuse the FFN gate buffer,
     * and for INT8 combine the gate epilogue with packing the attention. */
    const bool integer = oc_prefill_int8(ctx->prefill, n_tok);
    if (integer) {
        if (!oc_prefill_gate(ctx->prefill, &ctx->d_attn_gate[l], ctx->d_battn,
                              ctx->d_bg, ctx->d_xh, n_tok))
            return false;
    } else {
        if (ctx->glimmer &&
            (!fast_mv(ctx, &ctx->d_attn_gate[l], x, ctx->d_bg, n_tok, s) ||
             !oc_cuda_sigmoid_gate(ctx->d_battn, ctx->d_bg, (size_t)n_tok * qd, s)))
            return false;
        if (!fast_qx(ctx, ctx->d_battn, qd, n_tok, s)) return false;
    }
    OcPrefillScales scales = {};
    if (!fast_mv(ctx, &ctx->d_attn_output[l], ctx->d_battn, ctx->d_bnormed, n_tok, s,
                 fused ? &scales : nullptr))
        return false;
    if (fused) {
        k_glimmer_post<<<n_tok, block, 0, s>>>(
            ctx->d_bx, ctx->d_bnormed, ctx->d_post_attn_norm[l], ctx->d_ffn_norm[l],
            ctx->post_norm_eps, eps, ctx->norm_scale, scales, prepared);
    } else {
        if (ctx->glimmer)
            k_f_rmsnorm<<<dim3(1, n_tok), block, block * sizeof(float), s>>>(
                ctx->d_bnormed, ctx->d_post_attn_norm[l], ctx->d_bnormed, embd,
                ctx->post_norm_eps, 1.0f, embd);
        k_f_residual_rms<<<dim3(1, n_tok), block, block * sizeof(float), s>>>(
            ctx->d_bx, ctx->d_bnormed, ctx->d_ffn_norm[l], ctx->d_bnormed,
            embd, eps, ctx->norm_scale, embd);
    }

    if (!fast_qx(ctx, prepared ? nullptr : x, embd, n_tok, s)) return false;
    if (integer) {
        if (!oc_prefill_swiglu(ctx->prefill, &ctx->d_ffn_gate[l], &ctx->d_ffn_up[l],
                                ctx->d_bg, ctx->d_bu, ctx->d_xh, n_tok))
            return false;
    } else {
        if (!fast_mv(ctx, &ctx->d_ffn_gate[l], x, ctx->d_bg, n_tok, s) ||
            !fast_mv(ctx, &ctx->d_ffn_up[l], x, ctx->d_bu, n_tok, s))
            return false;
        k_f_swiglu<<<(n_tok * n_ff + block - 1) / block, block, 0, s>>>(
            ctx->d_bg, ctx->d_bu, (size_t)n_tok * n_ff);
        if (!fast_qx(ctx, ctx->d_bg, n_ff, n_tok, s)) return false;
    }
    if (!fast_mv(ctx, &ctx->d_ffn_down[l], ctx->d_bg, ctx->d_bnormed, n_tok, s,
                 fused ? &scales : nullptr))
        return false;
    if (fused) {
        const float *next = l + 1 < ctx->n_layer ? ctx->d_attn_norm[l + 1] : NULL;
        k_glimmer_post<<<n_tok, block, 0, s>>>(
            ctx->d_bx, ctx->d_bnormed, ctx->d_post_ffw_norm[l], next,
            ctx->post_norm_eps, eps, ctx->norm_scale, scales, prepared);
    } else {
        if (ctx->glimmer)
            k_f_rmsnorm<<<dim3(1, n_tok), block, block * sizeof(float), s>>>(
                ctx->d_bnormed, ctx->d_post_ffw_norm[l], ctx->d_bnormed, embd,
                ctx->post_norm_eps, 1.0f, embd);
        k_f_resadd<<<(n_tok * embd + block - 1) / block, block, 0, s>>>(
            ctx->d_bx, ctx->d_bnormed, (size_t)n_tok * embd);
    }
    return cudaGetLastError() == cudaSuccess;
}

/* Capture only rows inside the assistant window. target_layer_ids in the
 * SafeTensors config index decoder block outputs, not the embedding input. */
static bool fast_body(OcCudaContext *ctx, uint32_t n, uint32_t pos0,
                      const OcFastState *st, cudaStream_t s,
                      float *taps = NULL, uint32_t first = 0,
                      const OcDraftTree *tree = NULL, bool linear = false)
{
    if (ctx->glimmer)
        k_f_rmsnorm<<<dim3(1, n), FAST_BLOCK, FAST_BLOCK * sizeof(float), s>>>(
            ctx->d_bx, NULL, ctx->d_bx, ctx->n_embd, ctx->rms_norm_eps, 1.0f,
            ctx->n_embd);
    for (uint32_t l = 0; l < ctx->n_layer; l++) {
        if (!fast_layer(ctx, l, n, pos0, st, s, tree, linear)) return false;
        if (!taps || pos0 + n <= first) continue;
        const OcDFlash2Config *cfg = ctx->spec->cfg;
        const size_t nt = cfg->n_target_layer_ids;
        for (size_t k = 0; k < nt; k++) {
            if (l != cfg->target_layer_ids[k]) continue;
            const size_t start = max(pos0, first);
            const size_t row = ctx->n_embd * sizeof(float);
            float *dst = taps + ((start - first) * nt + k) * ctx->n_embd;
            if (cudaMemcpy2DAsync(dst, row * nt, ctx->d_bx + (start - pos0) * ctx->n_embd,
                                  row, row, pos0 + n - start, cudaMemcpyDeviceToDevice,
                                  s) != cudaSuccess) return false;
        }
    }
    return true;
}

static bool fast_submit_step(OcCudaContext *ctx, cudaStream_t s, bool argmax)
{
    const OcFastState *st = (const OcFastState *)ctx->d_fast_state;
    const OcCudaWeight *emb = &ctx->d_tok_embeddings;
    if (emb->packed) {
        if (!oc_cuda_mmq_get_row_dev(emb->qtype, emb->data, &st->token,
                                     ctx->d_bx, emb->cols, s))
            return false;
    } else {
        k_f_embed_f32<<<(emb->cols + FAST_BLOCK - 1) / FAST_BLOCK, FAST_BLOCK, 0, s>>>(
            (const float *)emb->data, st, ctx->d_bx, emb->cols);
    }
    return fast_body(ctx, 1, 0, st, s) && fast_submit_head(ctx, s, argmax, ctx->d_bx);
}

/* ─── Host API ───────────────────────────────────────────────────────────── */

extern "C" bool oc_cuda_fast_supported(const OcCudaContext *ctx)
{
    return ctx && ctx->initialized && ctx->fast_ok;
}

extern "C" OcError oc_cuda_fast_wait(OcCudaContext *ctx)
{
    if (!ctx || !ctx->fast_stream) return OC_ERR_BACKEND;
    return cudaStreamSynchronize(fast_stream(ctx)) == cudaSuccess
         ? OC_OK : OC_ERR_BACKEND;
}

extern "C" OcError oc_cuda_fast_take(OcCudaContext *ctx, uint32_t n,
                                     uint32_t *out)
{
    if (!ctx || !ctx->fast_stream || !out) return OC_ERR_INVALID_ARG;
    if (n > ctx->fast_ring_cap) return OC_ERR_INVALID_ARG;
    if (cudaStreamSynchronize(fast_stream(ctx)) != cudaSuccess)
        return OC_ERR_BACKEND;
    if (n > 0 && cudaMemcpy(out, ctx->d_fast_ring, n * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost) != cudaSuccess)
        return OC_ERR_BACKEND;
    return OC_OK;
}

extern "C" OcError oc_cuda_fast_logits(OcCudaContext *ctx, float *out)
{
    if (!ctx || !ctx->fast_stream || !out) return OC_ERR_INVALID_ARG;
    if (cudaStreamSynchronize(fast_stream(ctx)) != cudaSuccess)
        return OC_ERR_BACKEND;
    if (cudaMemcpy(out, ctx->d_logits,
                   ctx->vocab_size * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        return OC_ERR_BACKEND;
    return OC_OK;
}

extern "C" OcError oc_cuda_fast_feed(OcCudaContext *ctx, uint32_t token)
{
    if (!ctx || !ctx->fast_stream || token >= ctx->vocab_size)
        return OC_ERR_INVALID_ARG;
    k_f_set<<<1, 1, 0, fast_stream(ctx)>>>(
        (OcFastState *)ctx->d_fast_state, token);
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

extern "C" OcError oc_cuda_fast_step(OcCudaContext *ctx)
{
    if (!ctx || !ctx->fast_stream) return OC_ERR_INVALID_ARG;
    cudaStream_t s = fast_stream(ctx);
    if (ctx->spec) ctx->spec->prompt_len = 0;
    return fast_submit_step(ctx, s, false) ? OC_OK : OC_ERR_BACKEND;
}

/* Capture the single-token decode step (body + head + argmax) into a CUDA
 * graph. Everything the step touches is device-resident, so the captured
 * sequence is identical every replay — pos/token/step advance via the state
 * struct and the ring cursor, never via kernel arguments. */
static bool fast_build_graph(OcCudaContext *ctx)
{
    cudaStream_t s = fast_stream(ctx);
    cudaGraph_t g = NULL;
    cudaGraphExec_t exec = NULL;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal) != cudaSuccess)
        return false;
    const bool ok = fast_submit_step(ctx, s, true);
    if (cudaStreamEndCapture(s, &g) != cudaSuccess || g == NULL)
        return false;
    if (!ok) {
        cudaGraphDestroy(g);
        return false;
    }
    if (cudaGraphInstantiateWithFlags(&exec, g, 0ull) != cudaSuccess) {
        cudaGraphDestroy(g);
        return false;
    }
    ctx->fast_graph = (void *)g;
    ctx->fast_graph_exec = (void *)exec;
    return true;
}

extern "C" OcError oc_cuda_fast_decode(OcCudaContext *ctx, uint32_t n)
{
    if (!ctx || !ctx->fast_stream) return OC_ERR_INVALID_ARG;
    if (n == 0 || n > ctx->fast_ring_cap) return OC_ERR_INVALID_ARG;
    if (ctx->spec) ctx->spec->prompt_len = 0;
    cudaStream_t s = fast_stream(ctx);

    k_f_reset_step<<<1, 1, 0, s>>>((OcFastState *)ctx->d_fast_state);

    if (!ctx->fast_graph_exec && !ctx->fast_graph_failed) {
        const bool ok = fast_build_graph(ctx);
        ctx->fast_graph_failed = !ok;
        oc_log(ok ? OC_LOG_INFO : OC_LOG_WARN,
               "cuda: fast decode CUDA graph capture %s",
               ok ? "enabled" : "failed; unrolled submission");
    }
    if (ctx->fast_graph_exec) {
        for (uint32_t i = 0; i < n; i++)
            if (cudaGraphLaunch((cudaGraphExec_t)ctx->fast_graph_exec, s)
                != cudaSuccess)
                return OC_ERR_BACKEND;
    } else {
        for (uint32_t i = 0; i < n; i++) {
            if (!fast_submit_step(ctx, s, true)) return OC_ERR_BACKEND;
        }
    }
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

/* The embedding lookup retains the original packed GGUF layout. Convert
 * only the matrix projections, one at a time, to limit peak device memory. */
static bool prepare_verifier(OcCudaContext *ctx)
{
    /* All narrow projections consume the same activation format. The wide
     * path already checked each layer's K quant; only repack an untied,
     * compatible head and complete 16-row tiles. */
    const OcCudaWeight &head = ctx->d_output;
    if (!ctx->glimmer_kv || !ctx->prefill || head.tiled ||
        head.data == ctx->d_tok_embeddings.data || head.rows % 16 ||
        (head.qtype != OC_QUANT_Q4_K_S && head.qtype != OC_QUANT_Q4_K_M &&
         head.qtype != OC_QUANT_Q6_K)) return true;
    for (uint32_t l = 0; l < ctx->n_layer; l++) {
        OcCudaWeight *weights[] = {
            &ctx->d_attn_q[l], &ctx->d_attn_k[l], &ctx->d_attn_v[l],
            &ctx->d_attn_gate[l], &ctx->d_attn_output[l], &ctx->d_ffn_gate[l],
            &ctx->d_ffn_up[l], &ctx->d_ffn_down[l], l == 0 ? &ctx->d_output : NULL,
        };
        for (OcCudaWeight *w : weights) {
            if (!w) continue;
            const size_t bytes = w->rows * w->row_bytes;
            if (!oc_verify_repack(w, fast_stream(ctx))) return false;
            ctx->vram_weight_bytes = ctx->vram_weight_bytes - bytes + w->rows * w->row_bytes;
        }
    }
    oc_log(OC_LOG_INFO, "cuda: integer MMA verifier, %.1f MiB of target weights",
           ctx->vram_weight_bytes / (1024.0 * 1024.0));
    return true;
}

extern "C" OcError oc_cuda_enable_dflash2(OcCudaContext *ctx, const char *dir,
                                           uint32_t block)
{
    /* Enable only before the first decode. All target projections were
     * already prepared at attach, independently of draft selection. */
    if (!oc_cuda_fast_supported(ctx) || !ctx->glimmer_kv || ctx->spec || ctx->fast_graph ||
        !ctx->d_tok_embeddings.packed || !dir || !*dir) return OC_ERR_INVALID_ARG;
    OcCudaSpec *spec = (OcCudaSpec *)calloc(1, sizeof(*spec));
    if (!spec) return OC_ERR_OOM;
    const size_t len = strlen(dir) + sizeof("/model.safetensors");
    char *paths = (char *)malloc(2 * len);
    if (!paths) { free(spec); return OC_ERR_OOM; }
    snprintf(paths, len, "%s/model.safetensors", dir);
    snprintf(paths + len, len, "%s/config.json", dir);
    OcError e = oc_draft_create(&spec->draft, paths, paths + len, fast_stream(ctx));
    free(paths);
    if (e != OC_OK) { free(spec); return e; }
    const OcDFlash2Config *cfg = oc_draft_config(spec->draft);
    if (!block) block = (uint32_t)cfg->block_size;
    if (cfg->hidden_size != ctx->n_embd || cfg->vocab_size != ctx->vocab_size ||
        cfg->num_target_layers != ctx->n_layer || cfg->mask_token_id >= ctx->vocab_size ||
        block < 2 || block > cfg->block_size || block > OC_DRAFT_SLOTS ||
        block > ctx->fast_batch || block > cfg->sliding_window) {
        free_spec(spec);
        return OC_ERR_MODEL;
    }
    for (size_t i = 0; i < cfg->n_target_layer_ids; i++) {
        if (cfg->target_layer_ids[i] >= ctx->n_layer) {
            free_spec(spec);
            return OC_ERR_MODEL;
        }
    }
    spec->cfg = cfg;
    spec->block = block;
    const size_t width = cfg->n_target_layer_ids * ctx->n_embd;
    const bool lookup = block == OC_DRAFT_SLOTS && ctx->d_output.tiled &&
                        cfg->sliding_window >= LookupRows && ctx->fast_batch >= LookupRows;
    const size_t capacity = spec->capacity = lookup ? LookupRows : block;
    /* The last target prediction is allowed to land just beyond the
     * final KV row. No new forward pass will be run there. */
    const size_t history_bytes = ((size_t)ctx->n_ctx + 1) * sizeof(uint32_t);
    if (cudaMalloc(&spec->tree, sizeof(OcDraftTree)) != cudaSuccess ||
        (lookup && cudaMalloc(&spec->history, history_bytes) != cudaSuccess) ||
        cudaMalloc(&spec->taps, (cfg->sliding_window + capacity) * width * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&spec->logits, capacity * ctx->vocab_size * sizeof(float)) != cudaSuccess) {
        free_spec(spec);
        return OC_ERR_OOM;
    }
    spec->prompt_taps = spec->taps + capacity * width;
    ctx->spec = spec;
    oc_log(OC_LOG_INFO, "cuda: DFlash2 enabled, block=%u, context window=%zu",
           block, cfg->sliding_window);
    return OC_OK;
}

extern "C" OcError oc_cuda_dflash2_sampling(OcCudaContext *ctx, float temperature,
                                             uint32_t top_k, float top_p, uint64_t seed)
{
    if (!ctx || !ctx->spec || !isfinite(temperature) || temperature < 0 ||
        (temperature > 0 && !(top_p > 0 && top_p <= 1)))
        return OC_ERR_INVALID_ARG;
    OcCudaSpec *spec = ctx->spec;
    if (temperature > 0 && !spec->sampler) {
        OcError e = oc_target_sampler_create(&spec->sampler, ctx->vocab_size,
                                              spec->block, fast_stream(ctx));
        if (e != OC_OK) return e;
    }
    spec->temperature = temperature;
    spec->top_k = top_k;
    spec->top_p = top_p;
    spec->seed = seed;
    return OC_OK;
}

static OcError verify_block(OcCudaContext *ctx, uint32_t anchor,
                            uint32_t pos, uint32_t n)
{
    OcCudaSpec *spec = ctx->spec;
    cudaStream_t s = fast_stream(ctx);
    const OcCudaWeight *emb = &ctx->d_tok_embeddings;
    const uint32_t d = ctx->n_embd, v = ctx->vocab_size;
    uint32_t *ids = ctx->d_bprompt;

    /* Append the committed rows of the preceding verify only. Rejected
     * target KV rows sit beyond pos and are overwritten before use. */
    const uint32_t previous = spec->result[0];
    if (previous) {
        OcError e = oc_draft_append(spec->draft, spec->taps, pos - previous, previous);
        if (e != OC_OK) return e;
    }
    uint32_t *history = spec->temperature == 0 && spec->prompt_len ? spec->history : nullptr;
    const bool linear = history && spec->match && n > spec->block;
    if (linear) {
        /* Only a full probe can promote a match to a longer burst. */
        const unsigned limit = previous >= LookupProbe ? LookupRows : LookupProbe;
        n = min(n, min(limit, pos + 2 - spec->match));
    } else {
        n = min(n, spec->block);
    }
    OcDraftTree *tree = !linear && n > 1 ? spec->tree : nullptr;
    k_spec_noise<<<1, n, 0, s>>>(ids, anchor, spec->cfg->mask_token_id,
                                  linear ? history + spec->match : nullptr);
    if (tree) {
        /* The assistant consumes raw input embeddings and the unscaled head.
         * Glimmer's weightless embedding norm belongs to the target only. */
        if (!oc_cuda_mmq_get_row_batch(emb->qtype, emb->data, ids, ctx->d_bx, d, d, n, s))
            return OC_ERR_BACKEND;
        OcError e = oc_draft_forward(spec->draft, ctx->d_bx, pos, n, ctx->d_bnormed);
        if (e != OC_OK) return e;
        if (!fast_qx(ctx, ctx->d_bnormed, d, n, s) ||
            !fast_mv(ctx, &ctx->d_output, ctx->d_bnormed, spec->logits, n, s))
            return OC_ERR_BACKEND;
        e = oc_draft_select(spec->draft, spec->logits, anchor, n, ids, tree);
        if (e != OC_OK) return e;
    }
    if (!oc_cuda_mmq_get_row_batch(emb->qtype, emb->data, ids, ctx->d_bx, d, d, n, s) ||
        !fast_body(ctx, n, pos, NULL, s, spec->taps, pos, tree, linear))
        return OC_ERR_BACKEND;
    k_f_rmsnorm<<<dim3(1, n), FAST_BLOCK, FAST_BLOCK * sizeof(float), s>>>(
        ctx->d_bx, ctx->d_final_norm, ctx->d_bnormed, d,
        ctx->rms_norm_eps, ctx->norm_scale, d);
    if (!fast_qx(ctx, ctx->d_bnormed, d, n, s) ||
        !fast_mv(ctx, &ctx->d_output, ctx->d_bnormed, spec->logits, n, s))
        return OC_ERR_BACKEND;
    k_f_logits<<<((size_t)n * v + 255) / 256, 256, 0, s>>>(
        spec->logits, n * v, ctx->logit_scale, ctx->logit_softcap);
    if (spec->temperature > 0) {
        OcError e = oc_target_sample(spec->sampler, spec->logits, n, tree,
                                     pos - spec->origin + 1, spec->temperature,
                                     spec->top_k, spec->top_p, spec->seed, ctx->d_fast_ring + 1);
        if (e != OC_OK) return e;
    } else {
        k_f_argmax<<<n, 1024, 1024 * (sizeof(float) + sizeof(uint32_t)), s>>>(
            spec->logits, v, ctx->d_fast_ring + 1, NULL);
    }
    k_spec_accept<<<1, 1, 0, s>>>(ids, n, ctx->d_fast_ring, pos,
                                   (OcFastState *)ctx->d_fast_state, tree, history);
    if (tree) {
        const unsigned width = spec->cfg->n_target_layer_ids * d / 4;
        const unsigned threads = max(ctx->n_layer * 32, width);
        k_spec_compact<<<(threads + 255) / 256, 256, 0, s>>>(
            tree, (uint4 *)ctx->d_kv_k, (uint4 *)ctx->d_kv_v, ctx->d_glimmer_kv, pos,
            ctx->n_layer, (float4 *)spec->taps, width);
    }
    if (history)
        k_spec_lookup<<<(pos + n + 256) / 256, 256, 0, s>>>(history, pos, n, ctx->d_fast_ring);
    if (cudaGetLastError() != cudaSuccess ||
        oc_cuda_fast_take(ctx, n + 2, spec->result) != OC_OK)
        return OC_ERR_BACKEND;
    spec->match = spec->result[n + 1];
    spec->next = 1;
    ctx->verify_steps++;
    return OC_OK;
}

extern "C" OcError oc_cuda_fast_next(OcCudaContext *ctx, uint32_t pos,
                                      uint32_t remaining, uint32_t *token)
{
    if (!ctx || !token || !remaining || pos >= ctx->n_ctx) return OC_ERR_INVALID_ARG;
    OcCudaSpec *spec = ctx->spec;
    if (!spec) {
        OcError e = oc_cuda_fast_decode(ctx, 1);
        return e == OC_OK ? oc_cuda_fast_take(ctx, 1, token) : e;
    }
    if (spec->next > spec->result[0]) {
        const uint32_t n = min(remaining, ctx->n_ctx - pos);
        OcError e = verify_block(ctx, *token, pos, n);
        if (e != OC_OK) return e;
    }
    *token = spec->result[spec->next++];
    return OC_OK;
}

extern "C" size_t oc_cuda_fast_reusable(const OcCudaContext *ctx, size_t common,
                                         size_t n_ids, size_t high_water)
{
    if (!ctx || !ctx->glimmer_kv || !ctx->fast_batch || !common || !n_ids) return 0;
    const OcCudaSpec *spec = ctx->spec;
    if (spec && (!spec->prompt_len || spec->temperature > 0)) return 0;
    size_t pos;
    if (spec && common == n_ids && spec->prompt_len == n_ids) {
        /* Verification uses separate logits and taps. The exact same
         * prompt can reuse both, subject to the KV overwrite check below. */
        pos = n_ids;
    } else if (spec && ctx->d_output.tiled && spec->prompt_len < OC_PREFILL_MIN &&
               n_ids < OC_PREFILL_MIN && spec->prompt_len <= spec->cfg->sliding_window &&
               n_ids <= spec->cfg->sliding_window) {
        /* Narrow projections reduce each token independently. Recompute
         * the last row if the new prompt is a strict prefix of the old. */
        pos = min(common, n_ids - 1);
    } else {
        /* Wide quantization can use whole-tile statistics. Only reuse
         * complete tiles and replay enough taps to seed the draft ring. */
        const size_t refresh = ctx->spec ? ctx->spec->cfg->sliding_window : 1;
        if (n_ids <= refresh) return 0;
        pos = min(common, n_ids - refresh) / ctx->fast_batch * ctx->fast_batch;
    }
    if (!pos) return 0;

    /* Even rejected tree slots have written physical KV rows. Every
     * local layer must still contain the oldest key the suffix can see. */
    const size_t end = high_water + (ctx->spec ? ctx->spec->capacity : 0);
    for (unsigned l = 0; l < ctx->n_layer; l++) {
        const unsigned mask = ctx->glimmer_kv[l].mask;
        if (mask == UINT32_MAX) continue;
        const size_t window = ctx->l_sliding[l];
        const size_t first = pos + 1 > window ? pos + 1 - window : 0;
        if (end > first + mask + 1) return 0;
    }
    return pos;
}

extern "C" OcError oc_cuda_fast_prefill(OcCudaContext *ctx,
                                        const uint32_t *ids, size_t n_ids,
                                        uint32_t pos0, bool emit_first)
{
    if (!ctx || !ctx->fast_stream || !ids || n_ids > ctx->n_ctx || pos0 > ctx->n_ctx - n_ids)
        return OC_ERR_INVALID_ARG;
    OcCudaSpec *spec = emit_first ? ctx->spec : NULL;
    const bool replay = !n_ids;
    if (replay && (!spec || spec->temperature > 0 || !pos0 || spec->prompt_len != pos0))
        return OC_ERR_INVALID_ARG;
    for (size_t i = 0; i < n_ids; i++)
        if (ids[i] >= ctx->vocab_size) return OC_ERR_INVALID_ARG;
    cudaStream_t s = fast_stream(ctx);
    const uint32_t embd = ctx->n_embd;
    const uint32_t block = FAST_BLOCK;
    const uint32_t T = ctx->fast_batch;
    const uint32_t end = pos0 + (uint32_t)n_ids;
    const bool known_prefix = spec && pos0 <= spec->prompt_len;
    const bool resume = known_prefix && pos0 &&
        spec->prompt_len < OC_PREFILL_MIN && end < OC_PREFILL_MIN &&
        spec->prompt_len <= spec->cfg->sliding_window && end <= spec->cfg->sliding_window;
    const uint32_t available = replay || resume ? end : (uint32_t)n_ids;
    const uint32_t keep = spec ? min(available, (uint32_t)spec->cfg->sliding_window) : available;
    const uint32_t first = end - keep;
    if (ctx->spec) ctx->spec->prompt_len = 0;
    ctx->verify_steps = 0;

    for (size_t base = 0; base < n_ids; base += T) {
        const uint32_t tn = (uint32_t)((n_ids - base < T)
                                       ? (n_ids - base) : T);
        const uint32_t p0 = pos0 + (uint32_t)base;

        uint32_t *input = spec && spec->history ? spec->history + p0 : ctx->d_bprompt;
        if (cudaMemcpyAsync(input, ids + base,
                            tn * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, s) != cudaSuccess)
            return OC_ERR_BACKEND;

        /* Embed the chunk. */
        const OcCudaWeight *emb = &ctx->d_tok_embeddings;
        if (emb->packed) {
            if (!oc_cuda_mmq_get_row_batch(emb->qtype, emb->data,
                                           input, ctx->d_bx,
                                           embd, embd, tn, s))
                return OC_ERR_BACKEND;
        } else {
            dim3 grid((embd + block - 1) / block, tn);
            k_f_embed_f32_batch<<<grid, block, 0, s>>>(
                (const float *)emb->data, input, ctx->d_bx,
                embd, embd);
        }

        if (!fast_body(ctx, tn, p0, NULL, s, spec ? spec->prompt_taps : NULL, first))
            return OC_ERR_BACKEND;
    }

    if (spec) {
        spec->result[0] = 0;
        spec->match = 0;
        spec->next = 1;
        OcError e = oc_draft_append(spec->draft, spec->prompt_taps, first, keep);
        if (e != OC_OK) return e;
    }

    /* Seed the decode state: pos = pos0 + n_ids - 1, so the argmax's pos++
     * (or a feed's) leaves the next generated token at pos0 + n_ids. */
    {
        OcFastState seed = { 0u, pos0 + (uint32_t)n_ids - 1u, 0u, 0u };
        if (cudaMemcpyAsync(ctx->d_fast_state, &seed, sizeof(seed),
                            cudaMemcpyHostToDevice, s) != cudaSuccess)
            return OC_ERR_BACKEND;
    }

    const bool draw = spec && spec->temperature > 0;
    if (replay) {
        if (!fast_argmax(ctx, s)) return OC_ERR_BACKEND;
    } else if (!fast_submit_head(ctx, s, emit_first && !draw,
                                 ctx->d_bx + ((n_ids - 1u) % T) * embd)) {
        return OC_ERR_BACKEND;
    }
    if (known_prefix && !draw && (!first || keep == spec->cfg->sliding_window))
        spec->prompt_len = end;
    if (draw) {
        spec->origin = pos0 + (uint32_t)n_ids;
        OcError e = oc_target_sample(spec->sampler, ctx->d_logits, 1, nullptr, 0,
                                     spec->temperature, spec->top_k, spec->top_p,
                                     spec->seed, ctx->d_fast_ring);
        if (e != OC_OK) return e;
        k_spec_first<<<1, 1, 0, s>>>(ctx->d_fast_ring, (OcFastState *)ctx->d_fast_state);
        if (cudaGetLastError() != cudaSuccess) return OC_ERR_BACKEND;
    }
    return OC_OK;
}

/* ─── Attach / detach ────────────────────────────────────────────────────── */

static bool fast_packed(const OcCudaWeight *w)
{
    return w->data && w->packed && oc_cuda_mmq_supported(w->qtype, w->cols);
}

static bool fast_model_ok(const OcCudaContext *ctx)
{
    /* Architectures the fast forward does not implement. */
    if (ctx->num_experts > 0 || ctx->uses_gemma4 || ctx->is_qwen35 ||
        ctx->uses_geglu || ctx->v_rms_norm)
        return false;
    if (ctx->l_head_dim || ctx->l_n_head_kv || ctx->l_rope_theta)
        return false;
    if (!ctx->glimmer && (ctx->logit_softcap > 0.0f || ctx->l_rope_dim || ctx->l_sliding))
        return false;
    if (ctx->glimmer && ctx->n_ff < ctx->n_head * ctx->head_dim)
        return false;
    if (ctx->kv_row != (size_t)ctx->n_head_kv * ctx->head_dim)
        return false;
    if (ctx->rope_dim > ctx->head_dim || ctx->rope_dim < 2u)
        return false;
    for (uint32_t l = 0; l < ctx->n_layer; l++) {
        if (ctx->l_out_scale && ctx->l_out_scale[l] != 0.0f &&
            ctx->l_out_scale[l] != 1.0f)
            return false;
        if (ctx->glimmer) {
            const OcCudaWeight *gate = &ctx->d_attn_gate[l];
            if (!fast_packed(gate) || gate->rows != ctx->n_head * ctx->head_dim ||
                gate->cols != ctx->n_embd || !ctx->d_post_attn_norm[l] ||
                !ctx->d_post_ffw_norm[l] || !ctx->d_attn_q_norm[l] ||
                !ctx->d_attn_k_norm[l])
                return false;
        } else if (ctx->d_post_attn_norm[l] || ctx->d_post_ffw_norm[l]) {
            return false;
        }
        if (!ctx->d_attn_norm[l] || !ctx->d_ffn_norm[l]) return false;
        if (!fast_packed(&ctx->d_attn_q[l]) ||
            !fast_packed(&ctx->d_attn_k[l]) ||
            !fast_packed(&ctx->d_attn_v[l]) ||
            !fast_packed(&ctx->d_attn_output[l]) ||
            !fast_packed(&ctx->d_ffn_gate[l]) ||
            !fast_packed(&ctx->d_ffn_up[l]) ||
            !fast_packed(&ctx->d_ffn_down[l]))
            return false;
    }
    if (!fast_packed(&ctx->d_output)) return false;
    if (!ctx->d_final_norm) return false;
    /* The embedding table may stay f32 (k_f_embed_f32 covers it), but a
     * packed table must be an mmq type get_row_dev understands. */
    if (ctx->d_tok_embeddings.packed &&
        !oc_cuda_mmq_supported(ctx->d_tok_embeddings.qtype,
                               ctx->d_tok_embeddings.cols))
        return false;
    if (!ctx->d_tok_embeddings.packed &&
        ctx->d_tok_embeddings.qtype != OC_QUANT_F32)
        return false;
    return true;
}

/* The head is always a narrow projection. Check all the other weights
 * before selecting a batch size above the packed kernels' limit. */
static size_t wide_workspace(const OcCudaContext *ctx)
{
    if (!ctx->glimmer || ctx->n_ctx < OC_PREFILL_MIN) return 0;
    size_t largest = 0;
    for (uint32_t l = 0; l < ctx->n_layer; l++) {
        const OcCudaWeight *weights[] = {
            &ctx->d_attn_q[l], &ctx->d_attn_k[l], &ctx->d_attn_v[l],
            &ctx->d_attn_gate[l], &ctx->d_attn_output[l], &ctx->d_ffn_gate[l],
            &ctx->d_ffn_up[l], &ctx->d_ffn_down[l],
        };
        for (const OcCudaWeight *w : weights) {
            if (w->qtype != OC_QUANT_Q4_K_S && w->qtype != OC_QUANT_Q4_K_M &&
                w->qtype != OC_QUANT_Q6_K) return 0;
            const size_t elements = (size_t)w->rows * w->cols;
            if (elements > largest) largest = elements;
        }
    }
    return largest;
}

extern "C" void oc_cuda_fast_attach(OcCudaContext *ctx)
{
    if (!ctx || !ctx->initialized || ctx->fast_ok) return;
    if (!fast_model_ok(ctx)) return;

    const uint32_t embd = ctx->n_embd;
    const uint32_t qd = ctx->n_head * ctx->head_dim;
    const uint32_t kd = ctx->n_head_kv * ctx->head_dim;
    const uint32_t n_ff = ctx->n_ff;

    cudaStream_t s = NULL;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
        return;
    ctx->fast_stream = (void *)s;
    const size_t wide = wide_workspace(ctx);
    if (wide) {
        const unsigned tokens = ctx->glimmer_kv ? min(ctx->n_ctx, OC_GLIMMER_TILE) : 0;
        ctx->prefill = oc_prefill_create(wide, max(qd, max(embd, n_ff)), tokens, s);
    }
    const uint32_t T = min(ctx->n_ctx, ctx->prefill ? OC_GLIMMER_TILE : FAST_BATCH);
    const size_t attn_bytes = ctx->glimmer_kv ? oc_glimmer_attn_scratch(ctx->n_ctx)
        : (size_t)min(T, FAST_BATCH) * ctx->n_head * ctx->n_ctx * sizeof(float);
    /* Use precisely the same reductions with and without a draft. Pack
     * before graph capture, which retains the projection addresses. */
    if (!prepare_verifier(ctx)) goto fail;

#define FAST_ALLOC(ptr, bytes)                                              \
    do {                                                                    \
        if (cudaMalloc((void **)&(ptr), (bytes)) != cudaSuccess)            \
            goto fail;                                                      \
    } while (0)

    FAST_ALLOC(ctx->d_fast_state, sizeof(OcFastState));
    FAST_ALLOC(ctx->d_fast_ring, FAST_RING_CAP * sizeof(uint32_t));
    FAST_ALLOC(ctx->d_bx,      (size_t)T * embd * sizeof(float));
    FAST_ALLOC(ctx->d_bnormed, (size_t)T * embd * sizeof(float));
    FAST_ALLOC(ctx->d_bq,      (size_t)T * qd * sizeof(float));
    FAST_ALLOC(ctx->d_bk,      (size_t)T * kd * sizeof(float));
    FAST_ALLOC(ctx->d_bv,      (size_t)T * kd * sizeof(float));
    FAST_ALLOC(ctx->d_battn,   (size_t)T * qd * sizeof(float));
    FAST_ALLOC(ctx->d_bg,      (size_t)T * n_ff * sizeof(float));
    FAST_ALLOC(ctx->d_bu,      (size_t)T * n_ff * sizeof(float));
    if (attn_bytes) FAST_ALLOC(ctx->d_bscores, attn_bytes);
    FAST_ALLOC(ctx->d_bprompt, T * sizeof(uint32_t));

    /* int8-activation scratch for the dp4a matvecs. Sized for the widest
     * activation any matvec consumes: n_embd (normed), n_head*head_dim
     * (attn out), n_ff (swiglu out). */
    {
        uint32_t max_cols = embd > n_ff ? embd : n_ff;
        if (qd > max_cols) max_cols = qd;
        const uint32_t mg = max_cols / 32u;
        ctx->xq_max_groups = mg;
        const size_t groups = (size_t)min(T, OC_PREFILL_MIN) * mg;
        if (!ctx->d_output.tiled) {
            FAST_ALLOC(ctx->d_xq,    groups * 32u);
            FAST_ALLOC(ctx->d_xs,    groups * 2u * sizeof(float));
            FAST_ALLOC(ctx->d_xqsum, groups * 2u * sizeof(int32_t));
        }
        /* The packed input kernel clears the unused slots in its last
         * tile, including for contexts shorter than one 16-token tile. */
        const uint32_t rows = ctx->d_output.tiled ? (T + 15u) & ~15u : T;
        FAST_ALLOC(ctx->d_xh,    (size_t)rows * mg * 64u);
    }
#undef FAST_ALLOC

    ctx->fast_ring_cap = FAST_RING_CAP;
    ctx->fast_batch = T;
    ctx->fast_ok = true;
    return;

fail:
    oc_log(OC_LOG_WARN, "cuda: fast path workspace allocation failed");
    oc_cuda_fast_detach(ctx);
}

extern "C" void oc_cuda_fast_detach(OcCudaContext *ctx)
{
    if (!ctx) return;
    if (ctx->fast_graph_exec) {
        cudaGraphExecDestroy((cudaGraphExec_t)ctx->fast_graph_exec);
        ctx->fast_graph_exec = NULL;
    }
    if (ctx->fast_graph) {
        cudaGraphDestroy((cudaGraph_t)ctx->fast_graph);
        ctx->fast_graph = NULL;
    }
    free_spec(ctx->spec);
    ctx->spec = NULL;
    oc_prefill_destroy(ctx->prefill);
    ctx->prefill = NULL;
    cudaFree(ctx->d_fast_state); ctx->d_fast_state = NULL;
    cudaFree(ctx->d_fast_ring);  ctx->d_fast_ring = NULL;
    cudaFree(ctx->d_bx);      ctx->d_bx = NULL;
    cudaFree(ctx->d_bnormed); ctx->d_bnormed = NULL;
    cudaFree(ctx->d_bq);      ctx->d_bq = NULL;
    cudaFree(ctx->d_bk);      ctx->d_bk = NULL;
    cudaFree(ctx->d_bv);      ctx->d_bv = NULL;
    cudaFree(ctx->d_battn);   ctx->d_battn = NULL;
    cudaFree(ctx->d_bg);      ctx->d_bg = NULL;
    cudaFree(ctx->d_bu);      ctx->d_bu = NULL;
    cudaFree(ctx->d_bscores); ctx->d_bscores = NULL;
    cudaFree(ctx->d_bprompt); ctx->d_bprompt = NULL;
    cudaFree(ctx->d_xq);     ctx->d_xq = NULL;
    cudaFree(ctx->d_xs);     ctx->d_xs = NULL;
    cudaFree(ctx->d_xqsum);  ctx->d_xqsum = NULL;
    cudaFree(ctx->d_xh);     ctx->d_xh = NULL;
    if (ctx->fast_stream) {
        cudaStreamDestroy((cudaStream_t)ctx->fast_stream);
        ctx->fast_stream = NULL;
    }
    ctx->fast_ok = false;
    ctx->fast_ring_cap = 0;
    ctx->fast_batch = 0;
    ctx->xq_max_groups = 0;
}
