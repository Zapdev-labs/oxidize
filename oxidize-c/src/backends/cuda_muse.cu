/*
 * cuda_muse.cu — GPU engine for Muse Glimmer EXL3 models (Auren-Flash) with
 * DFlash2 speculative decoding.
 *
 * Target: 52-layer dense transformer, hidden 6656, 32 Q / 2 KV heads,
 * head_dim 128, SwiGLU 19968, vocab 202048. Sliding-window layers (2048,
 * RoPE theta 500000) and global NoPE layers from config layer_types. EXL3
 * weights stay resident on the GPU; every target linear runs through the
 * Split-K EXL3 kernel, with wider tiles for prefill and matching source spans.
 *
 * Each stage owns its layers' f16 KV during both prefill and verification.
 * Sliding layers use a bounded ring. Global layers grow with live context.
 *
 * DFlash2 draft (optional): 5-layer block-diffusion model, block 16, reads
 * concatenated target hidden states at layers {1,13,25,37,49}, drafts a block
 * in one pass and walks a top-16 candidate lattice. The draft can use EXL3
 * or dense weights; its context K/V is cached in a ring keyed by position.
 */
#define _POSIX_C_SOURCE 200809L
#include "oxidize/cuda_muse.h"
#include "oxidize/cuda_exl3.h"
#include "oxidize/exl3.h"
#include "oxidize/log.h"
#include "oxidize/safetensors.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "muse_mma.cuh"
#include "muse_attention.cuh"
#include "muse_vocab.cuh"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <new>

#define OC_MUSE_MAX_LAYERS 64
#define OC_MUSE_MAX_TAPS   8
#define OC_MUSE_MAX_CHUNK  256
#define OC_MUSE_DRAFT_ROWS muse_tree::depth
#define OC_MUSE_MAX_K      37888
#define OC_MUSE_DRAFT_MAX_LAYERS 8

static double muse_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int muse_trace(void)
{
    static int v = -1;
    if (v < 0) { const char *e = getenv("OC_MUSE_TRACE"); v = e && *e && *e != '0'; }
    return v;
}

#define CUCHK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    oc_log(OC_LOG_ERROR, "cuda-muse: %s (%s)", cudaGetErrorString(_e), #x); \
    return OC_ERR_BACKEND; } } while (0)

/* ─── kernels ──────────────────────────────────────────────────────────── */

__device__ __forceinline__ float mwarp_sum(float v)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

/* BF16 and FP16 are the same width. Convert after the DMA, in place,
 * instead of expanding a multi-GB checkpoint to FP32 in host memory. */
__global__ void k_convert_weights(__half *dst, const float *fp32, bool bf16,
                                  size_t n, int *invalid)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half v = fp32 ? __float2half(fp32[i]) : dst[i];
    if (bf16) v = __float2half(__uint_as_float((unsigned)__half_as_ushort(v) << 16));
    if (!isfinite(__half2float(v))) atomicExch(invalid, 1);
    dst[i] = v;
}

__global__ void k_embed_gather(const __half *emb, const int32_t *tokens, float *out,
                               size_t n, uint32_t anchor = 0, uint32_t mask = 0)
{
    unsigned token = tokens ? tokens[blockIdx.y] : (blockIdx.y ? mask : anchor);
    const __half *row = emb + (size_t)token * n;
    out += blockIdx.y * n;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        out[i] = __half2float(row[i]);
}

/* Weightless RMSNorm: out = x / rms(x). One block per row. */
__global__ void k_rmsnorm_plain(const float *x, float *out, float eps,
                                size_t n)
{
    x += blockIdx.x * n;
    out += blockIdx.x * n;
    const size_t tid = threadIdx.x, nt = blockDim.x;
    float acc = 0.0f;
    for (size_t i = tid; i < n; i += nt) acc += x[i] * x[i];
    acc = mwarp_sum(acc);
    __shared__ float red[32];
    const unsigned lane = tid & 31u, warp = tid >> 5;
    if (lane == 0u) red[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        float t = 0.0f;
        for (unsigned w = 0; w < (nt >> 5); w++) t += red[w];
        red[0] = t;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float)n + eps);
    for (size_t i = tid; i < n; i += nt) out[i] = x[i] * inv;
}

/* One 256-thread block per row. Keep up to 8192 features in registers
 * across the reduction; larger widths stream only their remaining tail. */
template<bool Residual = false>
__global__ void k_rmsnorm_w(const float *x, const float *w, float *out,
                            float eps, unsigned n)
{
    x += blockIdx.x * n;
    out += blockIdx.x * n;
    constexpr unsigned cached = 32;
    unsigned tid = threadIdx.x;
    float v[cached], acc = 0.0f;
    #pragma unroll
    for (unsigned j = 0; j < cached; ++j) {
        unsigned i = tid + j * 256;
        v[j] = i < n ? x[i] : 0.0f;
        acc += v[j] * v[j];
    }
    for (unsigned i = tid + cached * 256; i < n; i += 256) acc += x[i] * x[i];
    acc = mwarp_sum(acc);
    __shared__ float red[8];
    if (!(tid & 31)) red[tid >> 5] = acc;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) sum += red[i];
    float inv = rsqrtf(sum / (float)n + eps);
    /* The former separate residual kernel added an already-rounded value. */
    auto store = [&](unsigned i, float value) {
        float y = __fmul_rn(value * inv, w[i]);
        out[i] = Residual ? out[i] + y : y;
    };
    #pragma unroll
    for (unsigned j = 0; j < cached; ++j) {
        unsigned i = tid + j * 256;
        if (i < n) store(i, v[j]);
    }
    for (unsigned i = tid + cached * 256; i < n; i += 256) store(i, x[i]);
}

/* Fuse adjacent RMSNorms without folding the residual add into an FMA.
 * The two reductions retain the reference's 256-way column partition. */
template<unsigned Width>
static __global__ void k_residual_norm(const float *x, const float *post, float *res,
                                        const float *pre, float *out, float post_eps, float eps)
{
    static_assert(Width % 256 == 0);
    constexpr unsigned count = Width / 256;
    unsigned tid = threadIdx.x;
    x += blockIdx.x * Width;
    res += blockIdx.x * Width;
    out += blockIdx.x * Width;
    __shared__ float red[8];
    auto inverse = [&](float sum, float epsilon) {
        sum = mwarp_sum(sum);
        if (!(tid & 31)) red[tid / 32] = sum;
        __syncthreads();
        float total = 0;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) total += red[i];
        return rsqrtf(total / (float)Width + epsilon);
    };
    float v[count], residual[count], a[count], b[count], sum = 0;
    #pragma unroll
    for (unsigned i = 0; i < count; ++i) {
        unsigned k = i * 256 + tid;
        v[i] = x[k];
        residual[i] = res[k];
        a[i] = post[k];
        b[i] = pre[k];
        sum += v[i] * v[i];
    }
    float r = inverse(sum, post_eps);
    __syncthreads();
    sum = 0;
    #pragma unroll
    for (unsigned i = 0; i < count; ++i) {
        v[i] = residual[i] + __fmul_rn(v[i] * r, a[i]);
        res[i * 256 + tid] = v[i];
        sum += v[i] * v[i];
    }
    float s = inverse(sum, eps);
    #pragma unroll
    for (unsigned i = 0; i < count; ++i)
        out[i * 256 + tid] = __fmul_rn(v[i] * s, b[i]);
}

__global__ void k_muse_residual_add(float *x, const float *y, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

__global__ void k_sigmoid_gate_mul(float *x, const float *gate, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

__global__ void k_silu_mul(float *gate, const float *up, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

/* Per-head weightless QK RMSNorm, plus optional split-half (NeoX) RoPE.
 * q: [rows, n_head, hd]; k: [rows, n_kv, hd]. One block per (row, head). */
__global__ void k_qk_norm_rope(float *q, float *k, size_t rows,
                               uint32_t n_head, uint32_t n_kv, uint32_t hd,
                               const int64_t *pos, float theta, float eps,
                               bool rope)
{
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    const size_t job = blockIdx.x;
    const size_t total_q = rows * n_head, total_k = rows * n_kv;
    float *vec;
    if (job < total_q) vec = q + job * hd;
    else if (job < total_q + total_k) vec = k + (job - total_q) * hd;
    else return;
    float acc = 0.0f;
    for (uint32_t i = tid; i < hd; i += nt) acc += vec[i] * vec[i];
    acc = mwarp_sum(acc);
    __shared__ float red[32];
    const unsigned lane = tid & 31u, warp = tid >> 5;
    if (lane == 0u) red[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        float t = 0.0f;
        for (unsigned w = 0; w < (nt >> 5); w++) t += red[w];
        red[0] = t;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float)hd + eps);
    for (uint32_t i = tid; i < hd; i += nt) vec[i] *= inv;
    __syncthreads();
    if (!rope || tid >= hd / 2) return;
    const size_t row = job < total_q ? job / n_head : (job - total_q) / n_kv;
    const float ang = (float)pos[row] *
        powf(theta, -2.0f * (float)tid / (float)hd);
    const float c = cosf(ang), s = sinf(ang);
    const uint32_t half = hd / 2;
    float x0 = vec[tid], x1 = vec[tid + half];
    vec[tid] = x0 * c - x1 * s;
    vec[tid + half] = x0 * s + x1 * c;
}

/* Weighted per-head QK RMSNorm + RoPE for the DFlash2 draft. */
__global__ void k_qk_norm_rope_w(float *q, float *k, size_t qrows,
                                 size_t krows, uint32_t n_head, uint32_t n_kv,
                                 uint32_t hd, const float *q_norm,
                                 const float *k_norm, const int64_t *qpos,
                                 const int64_t *kpos, float theta, float eps,
                                 bool rope)
{
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    const size_t job = blockIdx.x;
    const size_t total_q = qrows * n_head, total_k = krows * n_kv;
    float *vec; const float *w; int64_t p;
    if (job < total_q) {
        vec = q + job * hd; w = q_norm;
        p = qpos[job / n_head];
    } else if (job < total_q + total_k) {
        size_t j = job - total_q;
        vec = k + j * hd; w = k_norm;
        p = kpos[j / n_kv];
    } else return;
    float acc = 0.0f;
    for (uint32_t i = tid; i < hd; i += nt) acc += vec[i] * vec[i];
    acc = mwarp_sum(acc);
    __shared__ float red[32];
    const unsigned lane = tid & 31u, warp = tid >> 5;
    if (lane == 0u) red[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        float t = 0.0f;
        for (unsigned ww = 0; ww < (nt >> 5); ww++) t += red[ww];
        red[0] = t;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float)hd + eps);
    for (uint32_t i = tid; i < hd; i += nt) vec[i] = vec[i] * inv * w[i];
    __syncthreads();
    if (!rope || tid >= hd / 2) return;
    const float ang = (float)p * powf(theta, -2.0f * (float)tid / (float)hd);
    const float c = cosf(ang), s = sinf(ang);
    const uint32_t half = hd / 2;
    float x0 = vec[tid], x1 = vec[tid + half];
    vec[tid] = x0 * c - x1 * s;
    vec[tid + half] = x0 * s + x1 * c;
}

/* Write f32 K/V rows into the f16 cache, keyed by absolute position.
 * slot = ring ? pos % cap : pos. slot_pos[slot] records the position. */
__global__ void k_kv_write(__half *k_cache, __half *v_cache,
                           int64_t *slot_pos, const float *k, const float *v,
                           const int64_t *pos, size_t cap, size_t rows,
                           uint32_t n_kv, uint32_t hd, bool ring)
{
    const size_t row = blockIdx.y;
    if (row >= rows) return;
    /* Even siblings at the same logical depth need distinct physical slots. */
    const int64_t p = pos[0] + row;
    const size_t slot = ring ? (size_t)(p % (int64_t)cap) : (size_t)p;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n = (size_t)n_kv * hd;
    if (i == 0 && slot_pos) slot_pos[slot] = p;
    if (i < n) {
        k_cache[slot * n + i] = __float2half(k[row * n + i]);
        v_cache[slot * n + i] = __float2half(v[row * n + i]);
    }
}

/* Attention over the f16 cache: one warp per (query row, head), lane owns 4
 * dims of a 128-wide head. bidi: symmetric sliding window [qpos-win+1,
 * qpos+win-1] (draft) vs causal sliding/global (target). slot_pos, when
 * non-NULL, validates that a ring slot really holds position kp. */
__global__ void k_attn_warp(const float *q, const __half *k_cache,
                            const __half *v_cache, float *out,
                            const int64_t *pos, const int64_t *slot_pos,
                            size_t rows, size_t cap, uint32_t n_head,
                            uint32_t n_kv, uint32_t hd, uint32_t window,
                            int64_t kmin, int64_t kmax, bool ring,
                            bool bidi, float scale)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nwarp = blockDim.x >> 5;
    const size_t row = blockIdx.y;
    const uint32_t head = blockIdx.x * nwarp + warp;
    if (row >= rows || head >= n_head) return;
    const int64_t qpos = pos[row];
    const uint32_t group = n_head / n_kv;
    const size_t vec = (size_t)n_kv * hd;
    const uint32_t kvh_off = (head / group) * hd;
    const float *qh = q + (row * n_head + head) * hd;

    const float q0 = qh[lane * 4 + 0], q1 = qh[lane * 4 + 1];
    const float q2 = qh[lane * 4 + 2], q3 = qh[lane * 4 + 3];
    float m = -INFINITY, l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    int64_t kstart, kend;
    if (bidi) {
        kstart = qpos - (int64_t)window + 1;
        kend = qpos + (int64_t)window - 1;
    } else {
        kstart = kmin;
        kend = qpos;
        if (window > 0 && qpos - kstart + 1 > (int64_t)window)
            kstart = qpos - (int64_t)window + 1;
    }
    if (kstart < kmin) kstart = kmin;
    if (kend > kmax) kend = kmax;

    for (int64_t kp = kstart; kp <= kend; kp++) {
        size_t slot;
        if (ring) {
            slot = (size_t)(kp % (int64_t)cap);
            if (slot_pos && slot_pos[slot] != kp) continue;
        } else {
            if (kp >= (int64_t)cap) break;
            slot = (size_t)kp;
            if (slot_pos && slot_pos[slot] != kp) continue;
        }
        const __half *kh = k_cache + slot * vec + kvh_off;
        float s = 0.0f;
        s += q0 * __half2float(kh[lane * 4 + 0]);
        s += q1 * __half2float(kh[lane * 4 + 1]);
        s += q2 * __half2float(kh[lane * 4 + 2]);
        s += q3 * __half2float(kh[lane * 4 + 3]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, off);
        s *= scale;
        if (s > m) {
            float r = (m == -INFINITY) ? 0.0f : expf(m - s);
            a0 *= r; a1 *= r; a2 *= r; a3 *= r;
            l *= r; m = s;
        }
        float w = expf(s - m);
        l += w;
        const __half *vh = v_cache + slot * vec + kvh_off;
        a0 += w * __half2float(vh[lane * 4 + 0]);
        a1 += w * __half2float(vh[lane * 4 + 1]);
        a2 += w * __half2float(vh[lane * 4 + 2]);
        a3 += w * __half2float(vh[lane * 4 + 3]);
    }
    const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    float *oh = out + (row * n_head + head) * hd;
    oh[lane * 4 + 0] = a0 * inv;
    oh[lane * 4 + 1] = a1 * inv;
    oh[lane * 4 + 2] = a2 * inv;
    oh[lane * 4 + 3] = a3 * inv;
}

/* A graph is reused for four consecutive partition counts. */
static constexpr unsigned graph_splits = 4;

static void attention(const float *q, const __half *k, const __half *v,
                      float *out, const int64_t *pos, const int64_t *slots,
                      unsigned rows, unsigned cap, unsigned heads, unsigned kv,
                      unsigned hd, unsigned window, unsigned kmin, unsigned kmax,
                      bool ring, bool bidi, float scale, AttnPartial *scratch,
                      const muse_tree::Path *paths = nullptr, cudaStream_t stream = nullptr)
{
    /* Extra ring slots retain prior prompt rows, not extra attention keys.
     * Keep the same split and reduction boundaries as an unpadded ring. */
    unsigned extent = ring && !bidi && window ? min(cap, window + OC_MUSE_MAX_CHUNK - 1) : cap;
    const unsigned length = min(kmax + 1, extent);
    if (length <= 32 || heads / kv > 16) {
        k_attn_warp<<<dim3((heads + 7) / 8, rows), 256, 0, stream>>>(
            q, k, v, out, pos, slots, rows, cap, heads, kv, hd,
            window, kmin, kmax, ring, bidi, scale);
        return;
    }
    /* K/V are contiguous in absolute position: rejected slots are always
     * overwritten before reuse. Only keys within the live window are read. */
    unsigned span = attn_span(length);
    unsigned parts = (length + span - 1) / span;
    /* Bound the scratch arena independently of context x prefill width. */
    unsigned batch = max(1u, 32768u / parts);
    /* For captured graphs kmax is the end of the bucket, not the end of
     * this pass. Share only partitions before its earliest possible row. */
    unsigned slack = paths && rows == OC_MUSE_DRAFT_ROWS ? graph_splits * span - 1 : 0;
    unsigned full = !ring && !bidi && kmax + 1 > rows + slack
                  ? (kmax + 1 - rows - slack) / span : 0;
    if (full && batch >= 4) batch -= batch % 4;
    for (unsigned i = 0; i < rows; i += batch) {
        unsigned n = min(batch, rows - i);
        size_t offset = (size_t)i * heads * hd;
        /* With only 16 queries on the GPU, pipeline entire KV tiles
         * instead of serializing a second launch for a short prefix. */
        bool pipeline = n == OC_MUSE_DRAFT_ROWS;
        unsigned shared = n % 4 == 0 && !(pipeline && parts <= 16) ? full : 0;
        if (shared) {
            muse_attention::partials<4><<<dim3(n / 4, kv, shared), 128, 0, stream>>>(
                q + offset, k, v, pos + i, cap, heads, kv, window,
                false, false, scale, span, scratch, nullptr, pos, parts, 0);
        }
        dim3 grid(n, kv, parts - shared);
        const auto *path = paths ? paths + i : nullptr;
        /* Spend more warps per split only on narrow causal batches. */
        if (pipeline && !bidi && heads == 16 * kv && parts - shared <= (span == 128 ? 12 : 8)) {
            if (span == 128)
                muse_attention::scan<8><<<grid, 256, 0, stream>>>(
                    q + offset, k, v, pos + i, cap, heads, kv, window, scale,
                    scratch, path, parts, shared);
            else
                muse_attention::scan<32><<<grid, 256, 0, stream>>>(
                    q + offset, k, v, pos + i, cap, heads, kv, window, scale,
                    scratch, path, parts, shared);
        } else if (pipeline)
            muse_attention::partials<1, true><<<grid, 32, 0, stream>>>(
                q + offset, k, v, pos + i, cap, heads, kv, window,
                ring, bidi, scale, span, scratch, path, pos, parts, shared);
        else
            muse_attention::partials<1><<<grid, 32, 0, stream>>>(
                q + offset, k, v, pos + i, cap, heads, kv, window,
                ring, bidi, scale, span, scratch, path, pos, parts, shared);
        muse_attention::merge<<<heads * n, 256, 0, stream>>>(scratch, parts, out + offset);
    }
}

static __global__ void k_tap_store(float4 *ring, unsigned cap, unsigned stride,
                                    const float4 *src, const int64_t *pos)
{
    unsigned row = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < stride) ring[((*pos + row) % cap) * stride + i] = src[row * stride + i];
}

__global__ void k_logit_finish(float *logits, size_t n, float scale, float cap)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = logits[i] * scale;
    if (cap > 0.0f) v = tanhf(v / cap) * cap;
    logits[i] = v;
}

/* Pack the dense draft once, so each warp reads one contiguous 512-byte
 * tile rather than gathering pairs from sixteen distant matrix rows. */
__global__ void k_pack_draft(const unsigned *pairs, unsigned K, uint4 *tiles)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned nt = i / (2 * K), kt = (i / 32) % (K / 16), lane = i & 31;
    const unsigned *w = pairs + (nt * 16 + lane / 4) * (K / 2) + kt * 8 + (lane & 3);
    tiles[i] = make_uint4(w[0], w[4 * K], w[4], w[4 * K + 4]);
}

struct DraftWeights {
    const uint4 *tiles;
    unsigned K;

    __device__ __forceinline__ uint4 operator()(unsigned kt, unsigned nt,
                                                 unsigned lane) const
    {
        return tiles[(nt * (K / 16) + kt) * 32 + lane];
    }
};

/* Grouped dynamic causal conv (DFlash2):
 * out[i,c] = sum_{t=0..ksz-1} (base[phase][t,c] + dyn[i,phase,t,g(c)]) *
 *            x[i-t,c], zero-padded before i=0. dyn is [rows, 2, ksz, groups];
 * base is [2, ksz, C]. */
__global__ void k_dynconv(const float *x, const float *dyn, const __half *base,
                          float *out, size_t rows, size_t C, size_t groups,
                          size_t gsize, size_t ksz, int phase)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = rows * C;
    if (idx >= total) return;
    const size_t i = idx / C, c = idx % C;
    const size_t g = c / gsize;
    const __half *bp = base + (size_t)phase * ksz * C;
    const size_t dyn_row = (size_t)i * 2 * ksz * groups +
                           (size_t)phase * ksz * groups;
    float acc = 0.0f;
    for (size_t t = 0; t < ksz; t++) {
        if (i < t) continue;
        float k = __half2float(__ldg(&bp[t * C + c])) +
                  __ldg(&dyn[dyn_row + t * groups + g]);
        acc += k * x[(i - t) * C + c];
    }
    out[idx] = acc;
}

/* ─── model structs ────────────────────────────────────────────────────── */

typedef struct MuseLayerDev {
    OcCudaExl3Mat q, k, v, gate, o, ffn_gate, ffn_up, ffn_down;
    float *attn_norm, *post_attn_norm, *ffn_norm, *post_ffn_norm;
    __half *k_cache, *v_cache;
    size_t kv_cap;
    bool ring;
} MuseLayerDev;

/* EXL3 drafts leave the small convolution and selector projections dense. */
struct DraftLinear {
    __half *dense;
    OcCudaExl3Mat xl;

    void release() {
        cudaFree(dense);
        oc_cuda_exl3_free(&xl);
    }
};

typedef struct MuseDraftLayer {
    DraftLinear q, k, v, o, mlp_gate, mlp_up, mlp_down, aconv_proj, mconv_proj;
    __half *aconv_base, *mconv_base;
    float *input_norm, *post_norm, *q_norm, *k_norm;
    __half *k_cache, *v_cache;
    int64_t *slot_pos;
    size_t kv_cap;
} MuseDraftLayer;

struct MuseGraph {
    cudaGraphExec_t exec;
    unsigned bucket;
};

/* Reuse short-context graphs across requests. Long contexts share a
 * single replaceable entry rather than growing memory with the context. */
struct MuseGraphCache {
    MuseGraph entries[5];

    MuseGraph &at(unsigned kmax) { return entries[min(kmax / 512, 4u)]; }

    void release() {
        for (auto &entry : entries) {
            if (entry.exec) cudaGraphExecDestroy(entry.exec);
            entry = {};
        }
    }
};

typedef struct OcMuseDraft {
    uint32_t H, inter, n_head, n_kv, hd, n_layer, vocab, rank, top_k, block;
    uint32_t window, n_taps, mask_token, ksz, gsize, groups;
    uint32_t target_ids[OC_MUSE_MAX_TAPS];
    float eps, rope_theta, out_mult, softcap;
    DraftLinear fc, hidden_proj;
    float *hidden_norm, *norm;
    __half *pred_cb, *succ_cb;
    MuseDraftLayer layers[OC_MUSE_DRAFT_MAX_LAYERS];
    /* scratch */
    float *d_ctx;            /* [max_ctx, H] fused target context for a chunk */
    float *d_hidden, *d_normed, *d_conv_dyn, *d_conv_out, *d_proj;
    float *d_q, *d_k, *d_v, *d_attn, *d_gu, *d_up;
    float *d_logits;         /* [block, vocab_pad] (target lm_head output) */
    float *d_proj_h;         /* [block, rank] */
    int64_t *d_pos;
    float *d_taps_in;        /* [rows, n_taps*H] staging for fc */
    float *h_unary_dev;      /* [block, 16] top-k values */
    int32_t *h_cand_dev;     /* [block, 16] top-k ids */
    muse_tree::Lattice *d_lattice;
    MuseGraphCache graph;
    MuseGraph context[OC_MUSE_DRAFT_ROWS];
    size_t kv_cap, ctx_batch;
} OcMuseDraft;

/* Each thread owns a column for the whole copy. Parent rows always precede
 * child rows, so gathering left-to-right cannot overwrite an unread value. */
struct CacheRows {
    uint4 *data;
    unsigned stride, cap;
};

static __global__ void k_commit_path(const CacheRows *caches, unsigned base,
                                      muse_tree::Path path, unsigned count)
{
    const CacheRows cache = caches[blockIdx.x];
    for (unsigned col = threadIdx.x; col < cache.stride; col += blockDim.x) {
        for (unsigned i = 1; i < count; ++i) {
            if (path.row[i] == i) continue;
            unsigned src = (base + path.row[i]) % cache.cap, dst = (base + i) % cache.cap;
            cache.data[dst * cache.stride + col] = cache.data[src * cache.stride + col];
        }
    }
}

namespace muse_parallel { struct Peer; }
static OcError peer_open(OcMuseGpu *g, const OcLlamaModel *model);
static void peer_close(OcMuseGpu *g);

struct OcMuseGpu {
    OcLlamaConfig cfg;
    uint32_t vocab, vocab_pad, n_layer, n_head, n_kv, hd, n_ff, D;
    float eps, post_eps, attn_scale, rope_theta, logit_scale, softcap;
    uint32_t window, n_ctx;
    bool rope_swa_only;

    __half *d_emb;
    OcCudaExl3Mat lm_head;
    float *d_final_norm;
    MuseLayerDev layers[OC_MUSE_MAX_LAYERS];
    unsigned first_layer;
    unsigned global_cap;
    __half *global_kv;

    float *d_x, *d_normed, *d_q, *d_k, *d_v, *d_attn, *d_gate;
    float *d_ffn_gate, *d_ffn_up, *d_proj;
    float *d_logits;
    float *d_xl_scratch;
    AttnPartial *d_partial;
    int32_t *d_argmax;
    int64_t *d_pos;

    /* Store the FC result, not all five inputs, for EXL3 drafts. */
    uint32_t n_taps;
    uint32_t tap_ids[OC_MUSE_MAX_TAPS];
    unsigned tap_cap, tap_width;
    float *d_tap_ring;
    float *d_taps_row;       /* [rows, n_taps, D] current-chunk capture */

    OcMuseDraft *draft;
    CacheRows *d_caches;
    MuseGraphCache verify_graph;
    muse_parallel::Peer *peer;
    OcMuseGpuOptions opt;
    /* A single exact token prefix. Global K/V is linear; ring rows before
     * retained_from may have been overwritten by a rejected draft branch. */
    uint32_t *prefix;
    size_t prefix_len, retained_from, cached_tokens;
    unsigned history;
};

static uint32_t MUSE_TAPS_DEFAULT[5] = { 1, 13, 25, 37, 49 };

/* ─── small helpers ────────────────────────────────────────────────────── */

static OcError up_f32(const float *src, size_t n, float **dst)
{
    float *p = NULL;
    CUCHK(cudaMalloc(&p, n * sizeof(float)));
    CUCHK(cudaMemcpy(p, src, n * sizeof(float), cudaMemcpyHostToDevice));
    *dst = p;
    return OC_OK;
}

static OcError upload_weights(const void *src, size_t n, bool bf16, bool fp32, __half **dst)
{
    /* Reserve the final word for a validation flag. FP32 sources alone need
     * a staging buffer, reused a tile at a time. The caller owns *dst. */
    const size_t bytes = n * sizeof(__half);
    const size_t aligned = (bytes + 3) & ~(size_t)3;
    CUCHK(cudaMalloc(dst, aligned + sizeof(int)));
    int *invalid = (int *)((char *)*dst + aligned);
    CUCHK(cudaMemset(invalid, 0, sizeof(int)));
    const size_t chunk = fp32 && n > (1u << 20) ? (1u << 20) : n;
    float *tmp = NULL;
    if (fp32) CUCHK(cudaMalloc(&tmp, chunk * sizeof(float)));
    else CUCHK(cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice));
    cudaError_t ce = cudaSuccess;
    for (size_t i = 0; i < n; i += chunk) {
        size_t count = n - i < chunk ? n - i : chunk;
        if (fp32) {
            ce = cudaMemcpy(tmp, (const float *)src + i, count * sizeof(float),
                            cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) break;
        }
        k_convert_weights<<<(count + 255) / 256, 256>>>(*dst + i, tmp, bf16, count, invalid);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) break;
    }
    if (tmp) cudaFree(tmp);
    if (ce != cudaSuccess) return OC_ERR_BACKEND;
    int bad = 0;
    CUCHK(cudaMemcpy(&bad, invalid, sizeof(int), cudaMemcpyDeviceToHost));
    return bad ? OC_ERR_FORMAT : OC_OK;
}

static OcError up_exl3(const OcExl3Matrix *m, OcCudaExl3Mat *out)
{
    if (!m) return OC_ERR_MODEL;
    return oc_cuda_exl3_upload(m, out);
}

/* Matrices remain in their stored precision until uploaded; the small
 * per-channel norm vectors are held in FP32. */
static OcError load_tensor(const OcSafetensorsFile *f, const char *name,
                           int rank, size_t d0, size_t d1, size_t d2,
                           __half **matrix, float **vector, bool pack = false)
{
    const OcSafetensorsTensor *t = NULL;
    if (oc_safetensors_get_tensor(f, name, &t) != OC_OK) {
        oc_log(OC_LOG_ERROR, "muse: missing tensor %s", name);
        return OC_ERR_TENSOR;
    }
    const void *data = NULL;
    if (oc_safetensors_get_tensor_data(f, t, &data) != OC_OK) return OC_ERR_IO;
    size_t width = !strcmp(t->dtype, "F32") ? 4 :
                   (!strcmp(t->dtype, "F16") || !strcmp(t->dtype, "BF16")) ? 2 : 0;
    if (!width || t->n_dims != (size_t)rank) {
        oc_log(OC_LOG_ERROR, "muse: %s bad dtype %s dims %zu (want rank %d)",
               name, t->dtype, (size_t)t->n_dims, rank);
        return OC_ERR_FORMAT;
    }
    size_t n = 1;
    const size_t want[3] = { d0, d1, d2 };
    for (int d = 0; d < rank; d++) {
        if (t->shape[d] != want[d]) {
            oc_log(OC_LOG_ERROR, "muse: %s shape[%d]=%zu want %zu", name, d,
                   (size_t)t->shape[d], want[d]);
            return OC_ERR_FORMAT;
        }
        n *= want[d];
    }
    if (t->data_length != n * width) return OC_ERR_FORMAT;
    if (matrix) {
        OcError err = upload_weights(data, n, !strcmp(t->dtype, "BF16"), width == 4, matrix);
        if (err != OC_OK || !pack) return err;
        if (rank != 2 || d0 % 16 || d1 % 128) return OC_ERR_MODEL;
        uint4 *tiles = NULL;
        CUCHK(cudaMalloc(&tiles, n * sizeof(__half)));
        k_pack_draft<<<n / (8 * 256), 256>>>((const unsigned *)*matrix, d1, tiles);
        cudaError_t ce = cudaGetLastError();
        cudaError_t released = cudaFree(*matrix);
        *matrix = (__half *)tiles;
        return ce == cudaSuccess && released == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
    }
    float *v = (float *)malloc(n * sizeof(float));
    if (!v) return OC_ERR_OOM;
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) {
        if (width == 4) memcpy(&v[i], p + i * 4, 4);
        else {
            uint16_t h;
            memcpy(&h, p + i * 2, 2);
            if (!strcmp(t->dtype, "F16")) {
                v[i] = __half2float(__ushort_as_half(h));
            } else {
                uint32_t bits = (uint32_t)h << 16;
                memcpy(&v[i], &bits, 4);
            }
        }
        if (!isfinite(v[i])) { free(v); return OC_ERR_FORMAT; }
    }
    *vector = v;
    return OC_OK;
}

static OcError load_vec_f32(const OcSafetensorsFile *f, const char *name,
                            size_t n, float **dst)
{
    float *v = NULL;
    OcError e = load_tensor(f, name, 1, n, 1, 1, NULL, &v);
    if (e == OC_OK) e = up_f32(v, n, dst);
    free(v);
    return e;
}

static OcError load_linear(const OcSafetensorsFile *f, const char *key,
                           size_t N, size_t K, DraftLinear *w)
{
    char name[256];
    const OcSafetensorsTensor *t = NULL;
    snprintf(name, sizeof(name), "%s.trellis", key);
    if (oc_safetensors_get_tensor(f, name, &t) != OC_OK) {
        snprintf(name, sizeof(name), "%s.weight", key);
        return load_tensor(f, name, 2, N, K, 1, &w->dense, NULL, true);
    }
    if (K % 128 || N % 128 || t->n_dims != 3 || t->shape[0] != K / 16 ||
        t->shape[1] != N / 16 || t->shape[2] % 8 || t->shape[2] > 128 ||
        strcmp(t->dtype, "I16")) return OC_ERR_FORMAT;
    const void *data = NULL;
    if (oc_safetensors_get_tensor_data(f, t, &data) != OC_OK) return OC_ERR_IO;
    OcExl3Matrix m = {};
    m.input_dim = K;
    m.output_dim = N;
    m.packed = (const uint8_t *)data;
    m.packed_size = t->data_length;
    m.bits_twice = (unsigned)t->shape[2] / 8;
    snprintf(name, sizeof(name), "%s.mul1", key);
    if (oc_safetensors_get_tensor(f, name, &t) != OC_OK) return OC_ERR_QUANT;
    m.codebook = 2;
    float *su = NULL, *sv = NULL;
    snprintf(name, sizeof(name), "%s.suh", key);
    OcError e = load_tensor(f, name, 1, K, 1, 1, NULL, &su);
    snprintf(name, sizeof(name), "%s.svh", key);
    if (e == OC_OK) e = load_tensor(f, name, 1, N, 1, 1, NULL, &sv);
    m.suh = su;
    m.svh = sv;
    if (e == OC_OK) e = oc_cuda_exl3_upload(&m, &w->xl);
    free(su);
    free(sv);
    return e;
}

/* ─── target init ──────────────────────────────────────────────────────── */

static OcError load_target(OcMuseGpu *g, const OcLlamaModel *m,
                           const OcMuseGpuOptions *opt, unsigned front_layers = 0)
{
    const OcLlamaConfig *c = &m->cfg;
    g->cfg = *c;
    g->vocab = c->vocab_size;
    g->vocab_pad = ((g->vocab + 127u) / 128u) * 128u;
    g->n_layer = front_layers ? front_layers : c->n_layer;
    g->n_head = c->n_head;
    g->n_kv = c->n_head_kv;
    g->hd = c->head_dim;
    g->n_ff = c->n_ff;
    g->D = c->n_embd;
    g->eps = c->rms_norm_eps;
    g->post_eps = c->post_norm_eps > 0.0f ? c->post_norm_eps : 1e-8f;
    g->attn_scale = c->attn_scale > 0.0f ? c->attn_scale
                   : 1.0f / sqrtf((float)c->head_dim);
    g->rope_theta = c->rope_theta;
    g->logit_scale = c->logit_scale > 0.0f ? c->logit_scale : 1.0f;
    g->softcap = c->logit_softcap;
    g->window = c->sliding_window;
    g->rope_swa_only = c->rope_swa_only;
    g->n_ctx = (opt && opt->n_ctx) ? opt->n_ctx : c->n_ctx;
    if (g->n_ctx > c->n_ctx) g->n_ctx = c->n_ctx;
    if (g->n_ctx == 0) g->n_ctx = 4096;
    if (c->n_layer > OC_MUSE_MAX_LAYERS || g->first_layer >= g->n_layer ||
        g->hd != 128 || !g->n_kv ||
        !g->n_head || g->n_head % g->n_kv || !g->D || !g->vocab ||
        g->n_head > OC_MUSE_MAX_K / g->hd ||
        g->D > OC_MUSE_MAX_K || g->n_ff > OC_MUSE_MAX_K ||
        g->n_head % 32 != 0 || g->D % 128 != 0 || g->n_ff % 128 != 0 ||
        m->output.exl3 == NULL)
        return OC_ERR_MODEL;

    const OcWeightView *emb = &m->tok_embeddings;
    if (!emb->data || emb->rows != g->vocab || emb->cols != g->D)
        return OC_ERR_TENSOR;
    if (emb->qtype != OC_QUANT_F16 && emb->qtype != OC_QUANT_BF16 &&
        emb->qtype != OC_QUANT_F32) return OC_ERR_QUANT;
    OcError e;
    g->history = min(g->history, g->n_ctx);
    if (!front_layers) {
        size_t en = (size_t)g->vocab * g->D;
        e = upload_weights(emb->data, en, emb->qtype == OC_QUANT_BF16,
                           emb->qtype == OC_QUANT_F32, &g->d_emb);
        if (e != OC_OK) return e;
        e = up_f32(m->final_norm, g->D, &g->d_final_norm);
        if (e == OC_OK) e = up_exl3(m->output.exl3, &g->lm_head);
        if (e != OC_OK) return e;
        if (g->history) {
            g->prefix = (uint32_t *)malloc(g->n_ctx * sizeof(uint32_t));
            if (!g->prefix) return OC_ERR_OOM;
        }
    }

    for (uint32_t l = g->first_layer; l < g->n_layer; l++) {
        const OcLlamaLayer *L = &m->layers[l];
        MuseLayerDev *d = &g->layers[l];
        e = up_exl3(L->attn_q.exl3, &d->q);
        if (e == OC_OK) e = up_exl3(L->attn_k.exl3, &d->k);
        if (e == OC_OK) e = up_exl3(L->attn_v.exl3, &d->v);
        if (e == OC_OK) e = up_exl3(L->attn_gate.exl3, &d->gate);
        if (e == OC_OK) e = up_exl3(L->attn_output.exl3, &d->o);
        if (e == OC_OK) e = up_exl3(L->ffn_gate.exl3, &d->ffn_gate);
        if (e == OC_OK) e = up_exl3(L->ffn_up.exl3, &d->ffn_up);
        if (e == OC_OK) e = up_exl3(L->ffn_down.exl3, &d->ffn_down);
        if (e != OC_OK) return e;
        if ((e = up_f32(L->attn_norm, g->D, &d->attn_norm)) != OC_OK) return e;
        if ((e = up_f32(L->post_attention_norm, g->D, &d->post_attn_norm)) != OC_OK) return e;
        if ((e = up_f32(L->ffn_norm, g->D, &d->ffn_norm)) != OC_OK) return e;
        if ((e = up_f32(L->post_ffw_norm, g->D, &d->post_ffn_norm)) != OC_OK) return e;
        d->ring = L->sliding_window > 0;
        /* A verify block writes all K/V before its first query runs. The
         * rejected suffix must not evict any of that query's history. */
        if (!d->ring) continue;
        d->kv_cap = min(g->n_ctx, g->window + OC_MUSE_MAX_CHUNK - 1 + g->history);
        size_t elems = d->kv_cap * g->n_kv * g->hd;
        CUCHK(cudaMalloc(&d->k_cache, 2 * elems * sizeof(__half)));
        d->v_cache = d->k_cache + elems;
    }

    const size_t mc = OC_MUSE_MAX_CHUNK;
    const size_t qn = mc * g->n_head * g->hd;
    const size_t kvn = mc * g->n_kv * g->hd;
    const size_t ffn_n = mc * g->n_ff;
    CUCHK(cudaMalloc(&g->d_x, mc * g->D * sizeof(float)));
    CUCHK(cudaMalloc(&g->d_normed, mc * g->D * sizeof(float)));
    CUCHK(cudaMalloc(&g->d_q, qn * sizeof(float)));
    CUCHK(cudaMalloc(&g->d_k, kvn * sizeof(float)));
    CUCHK(cudaMalloc(&g->d_v, kvn * sizeof(float)));
    CUCHK(cudaMalloc(&g->d_attn, qn * sizeof(float)));
    CUCHK(cudaMalloc(&g->d_gate, qn * sizeof(float)));
    CUCHK(cudaMalloc(&g->d_ffn_gate, ffn_n * sizeof(float)));
    CUCHK(cudaMalloc(&g->d_ffn_up, ffn_n * sizeof(float)));
    CUCHK(cudaMalloc(&g->d_proj, mc * g->D * sizeof(float)));
    if (!front_layers) CUCHK(cudaMalloc(&g->d_logits, mc * (size_t)g->vocab_pad * sizeof(float)));
    CUCHK(cudaMalloc(&g->d_xl_scratch, mc * OC_MUSE_MAX_K * sizeof(__half)));
    size_t parts = mc * attn_splits(g->n_ctx);
    if (parts > 32768) parts = 32768;
    CUCHK(cudaMalloc(&g->d_partial, parts * g->n_head * sizeof(AttnPartial)));
    CUCHK(cudaMalloc(&g->d_argmax, (front_layers ? g->n_ctx : mc) * sizeof(int32_t)));
    CUCHK(cudaMalloc(&g->d_pos, mc * sizeof(int64_t)));
    if (!opt || !opt->draft_dir || !*opt->draft_dir) return OC_OK;
    g->opt = *opt;

    g->n_taps = 5;
    for (uint32_t i = 0; i < 5; i++) g->tap_ids[i] = MUSE_TAPS_DEFAULT[i];
    CUCHK(cudaMalloc(&g->d_taps_row,
                     mc * g->n_taps * g->D * sizeof(float)));
    if (!front_layers)
        CUCHK(cudaMalloc(&g->d_caches, sizeof(CacheRows) * (2*g->n_layer + 1)));
    return OC_OK;
}

static void draft_free(OcMuseDraft *d);
static OcError draft_load(OcMuseGpu *g, const char *dir);

void oc_muse_gpu_free(OcMuseGpu *g)
{
    if (!g) return;
    g->verify_graph.release();
    if (g->draft) { draft_free(g->draft); free(g->draft); }
    peer_close(g);
    cudaFree(g->d_emb);
    oc_cuda_exl3_free(&g->lm_head);
    cudaFree(g->d_final_norm);
    cudaFree(g->global_kv);
    for (uint32_t l = g->first_layer; l < g->n_layer && l < OC_MUSE_MAX_LAYERS; l++) {
        MuseLayerDev *d = &g->layers[l];
        oc_cuda_exl3_free(&d->q); oc_cuda_exl3_free(&d->k);
        oc_cuda_exl3_free(&d->v); oc_cuda_exl3_free(&d->gate);
        oc_cuda_exl3_free(&d->o); oc_cuda_exl3_free(&d->ffn_gate);
        oc_cuda_exl3_free(&d->ffn_up); oc_cuda_exl3_free(&d->ffn_down);
        cudaFree(d->attn_norm); cudaFree(d->post_attn_norm);
        cudaFree(d->ffn_norm); cudaFree(d->post_ffn_norm);
        if (d->ring) cudaFree(d->k_cache);
    }
    cudaFree(g->d_x); cudaFree(g->d_normed); cudaFree(g->d_q);
    cudaFree(g->d_k); cudaFree(g->d_v); cudaFree(g->d_attn);
    cudaFree(g->d_gate); cudaFree(g->d_ffn_gate); cudaFree(g->d_ffn_up);
    cudaFree(g->d_proj); cudaFree(g->d_logits); cudaFree(g->d_pos);
    cudaFree(g->d_xl_scratch); cudaFree(g->d_argmax);
    cudaFree(g->d_partial);
    cudaFree(g->d_caches);
    cudaFree(g->d_tap_ring); cudaFree(g->d_taps_row);
    free(g->prefix);
    free(g);
}

OcError oc_muse_gpu_init(OcMuseGpu **out, const OcLlamaModel *model,
                         const OcMuseGpuOptions *opt)
{
    if (!out || !model) return OC_ERR_INVALID_ARG;
    *out = NULL;
    OcMuseGpu *g = (OcMuseGpu *)calloc(1, sizeof(*g));
    if (!g) return OC_ERR_OOM;
    const char *tp = getenv("OC_MUSE_TP");
    bool dual = tp && strcmp(tp, "2") == 0 && opt && opt->draft_dir && *opt->draft_dir;
    /* Exposing cached lengths or timing across unrelated users is unsafe.
     * Reuse is opt-in for a single trust domain, never implicit in TP. */
    const char *reuse = getenv("OC_MUSE_PREFIX_CACHE");
    if (dual && reuse && !strcmp(reuse, "1")) g->history = 16384;
    if (dual) g->first_layer = model->cfg.n_layer / 2;
    OcError e = load_target(g, model, opt);
    if (e != OC_OK) { oc_muse_gpu_free(g); return e; }
    if (opt && opt->draft_dir && opt->draft_dir[0]) {
        e = draft_load(g, opt->draft_dir);
        if (e != OC_OK) {
            oc_log(OC_LOG_ERROR, "muse-gpu: draft load failed (%s)", oc_error_msg(e));
            oc_muse_gpu_free(g);
            return e;
        }
    }
    if (dual) {
        e = peer_open(g, model);
        if (e != OC_OK) { oc_muse_gpu_free(g); return e; }
        oc_log(OC_LOG_INFO, "muse-gpu: pipelined prefill, %u extra prefix rows, two-device verification", g->history);
    }
    oc_log(OC_LOG_INFO,
           "muse-gpu: %u layers, vocab %u (pad %u), ctx %u, window %u, "
           "on-demand global KV%s",
           g->n_layer, g->vocab, g->vocab_pad, g->n_ctx, g->window,
           g->draft ? ", DFlash2 enabled" : "");
    *out = g;
    return OC_OK;
}

/* ─── target GEMM helpers ──────────────────────────────────────────────── */

/* Outside graph capture the entire prefill workspace belongs to lane 0.
 * Four concurrent projections each use up to 16 rows (32 half rows for
 * split-precision dense weights), well inside a quarter of that arena. */
static __half *projection_scratch(OcMuseGpu *g, unsigned lane)
{
    constexpr unsigned stride = OC_MUSE_MAX_CHUNK / 4;
    static_assert(stride >= 2 * OC_MUSE_DRAFT_ROWS);
    return reinterpret_cast<__half *>(g->d_xl_scratch) + lane * stride * OC_MUSE_MAX_K;
}

static OcError muse_gemm_exl3(OcMuseGpu *g, const OcCudaExl3Mat *w,
                              const float *in, size_t in_stride,
                              float *out, size_t out_stride, size_t M,
                              cudaStream_t stream = nullptr, unsigned lane = 0)
{
    if (M == 0 || M > OC_MUSE_MAX_CHUNK) return OC_ERR_INVALID_ARG;
    return oc_cuda_exl3_gemm_a16(w, in, in_stride, out, out_stride,
                                 (unsigned)M, projection_scratch(g, lane), stream);
}

static OcError draft_gemm(OcMuseGpu *g, const float *in, size_t in_stride,
                          const DraftLinear &w, float *out, size_t out_stride,
                          size_t M, size_t N, size_t K,
                          cudaStream_t stream = nullptr, unsigned lane = 0)
{
    if (w.xl.trellis)
        return muse_gemm_exl3(g, &w.xl, in, in_stride, out, out_stride, M, stream, lane);
    if (K % 128 || K > OC_MUSE_MAX_K || N % 16 || M > OC_MUSE_DRAFT_ROWS)
        return OC_ERR_MODEL;
    DraftWeights tiles = {reinterpret_cast<const uint4 *>(w.dense), (unsigned)K};
    unsigned groups = M <= 8 ? 1 : 2;
    uint4 *scratch = reinterpret_cast<uint4 *>(projection_scratch(g, lane));
    muse_mma::prepare<<<K / 128 * groups, 256, 0, stream>>>(in, in_stride, scratch, M, groups);
    muse_mma::run(tiles, out, out_stride, M, N, K, scratch, stream);
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

/* ─── target forward ────────────────────────────────────────────────────── */

/* Record independent projections as parallel branches of a single graph.
 * Capture events express dependencies; none are needed during replay. */
struct ProjectionStreams {
    cudaStream_t streams[4] = {};
    cudaEvent_t events[4] = {};

    OcError init() {
        for (unsigned i = 0; i < 4; ++i) {
            CUCHK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
            CUCHK(cudaEventCreateWithFlags(&events[i], cudaEventDisableTiming));
        }
        return OC_OK;
    }

    ~ProjectionStreams() {
        for (unsigned i = 0; i < 4; ++i) {
            if (events[i]) cudaEventDestroy(events[i]);
            if (streams[i]) cudaStreamDestroy(streams[i]);
        }
    }

    OcError fork(unsigned n) {
        CUCHK(cudaEventRecord(events[0], streams[0]));
        for (unsigned i = 1; i < n; ++i)
            CUCHK(cudaStreamWaitEvent(streams[i], events[0], 0));
        return OC_OK;
    }

    OcError join(unsigned n) {
        for (unsigned i = 1; i < n; ++i) {
            CUCHK(cudaEventRecord(events[i], streams[i]));
            CUCHK(cudaStreamWaitEvent(streams[0], events[i], 0));
        }
        return OC_OK;
    }
};

#include "muse_parallel.cuh"

static OcError peer_open(OcMuseGpu *g, const OcLlamaModel *model)
{
    g->peer = new (std::nothrow) muse_parallel::Peer;
    if (!g->peer) return OC_ERR_OOM;
    OcError e = g->peer->init(g, model);
    CUCHK(cudaSetDevice(0));
    return e;
}

static void peer_close(OcMuseGpu *g)
{
    delete g->peer;
}

/* One allocation per stage, laid out as K0,V0,K1,V1,... . The prefix is
 * contiguous in each plane, so a grow copies all live planes in one call. */
static OcError resize_global(OcMuseGpu *g, unsigned cap, unsigned keep)
{
    unsigned count = 0;
    for (unsigned i = g->first_layer; i < g->n_layer; ++i)
        count += !g->layers[i].ring;
    if (!count) return OC_OK;
    size_t stride = (size_t)g->n_kv * g->hd;
    size_t bytes = stride * sizeof(__half);
    __half *data = nullptr;
    CUCHK(cudaMalloc(&data, 2 * count * bytes * cap));
    if (keep) {
        size_t old = g->global_cap * bytes;
        cudaError_t e = cudaMemcpy2D(data, cap * bytes, g->global_kv, old,
                                     keep * bytes, 2 * count, cudaMemcpyDeviceToDevice);
        if (e != cudaSuccess) { cudaFree(data); return OC_ERR_BACKEND; }
    }
    cudaFree(g->global_kv);
    g->global_kv = data;
    for (unsigned i = g->first_layer; i < g->n_layer; ++i) {
        MuseLayerDev &l = g->layers[i];
        if (l.ring) continue;
        l.kv_cap = cap;
        l.k_cache = data;
        l.v_cache = data + stride * cap;
        data += 2 * stride * cap;
    }
    return OC_OK;
}

/* Reserve actual history, not the caller's potentially enormous generation
 * limit. Release excess storage on a much shorter cold request. Graphs hold
 * raw addresses, as does the table used to compact accepted tree paths. */
static OcError reserve_kv(OcMuseGpu *g, size_t required, size_t keep)
{
    constexpr unsigned block = 8192;
    unsigned cap = min((size_t)g->n_ctx, (required + block - 1) / block * block);
    if (cap <= g->global_cap && (keep || cap * 4ull >= g->global_cap)) return OC_OK;
    if (required > g->global_cap)
        cap = max(cap, min(g->n_ctx, g->global_cap * 2));
    g->verify_graph.release();
    OcMuseGpu *front = g->peer ? g->peer->front : nullptr;
    if (front) {
        CUCHK(cudaSetDevice(1));
        OcError e = resize_global(front, cap, keep);
        CUCHK(cudaSetDevice(0));
        if (e != OC_OK) return e;
        front->global_cap = cap;
    }
    OcError e = resize_global(g, cap, keep);
    /* A failed resize invalidates the prefix and the old pointer table. */
    g->global_cap = 0;
    if (e != OC_OK) return e;
    if (g->draft) {
        CacheRows caches[OC_MUSE_MAX_LAYERS * 2 + 1];
        unsigned stride = g->n_kv * g->hd / 8;
        for (unsigned i = 0; i < g->n_layer; ++i) {
            const auto &l = (i < g->first_layer ? front : g)->layers[i];
            caches[2*i] = {(uint4 *)l.k_cache, stride, (unsigned)l.kv_cap};
            caches[2*i+1] = {(uint4 *)l.v_cache, stride, (unsigned)l.kv_cap};
        }
        caches[2*g->n_layer] = {(uint4 *)g->d_tap_ring, g->tap_width / 4, g->tap_cap};
        CUCHK(cudaMemcpy(g->d_caches, caches, sizeof(CacheRows) * (2*g->n_layer + 1),
                         cudaMemcpyHostToDevice));
    }
    g->global_cap = cap;
    return OC_OK;
}

/* Draft taps are consumed only through this row-wise projection. Store its
 * exact FP32 output instead of five FP32 hidden states. A dense assistant
 * can project at most 16 rows and keeps the original unprojected ring. */
static OcError store_context(OcMuseGpu *g, unsigned rows, cudaStream_t stream, unsigned lane)
{
    OcMuseDraft *d = g->draft;
    const float *src = g->d_taps_row;
    if (d->fc.xl.trellis) {
        OcError e = muse_gemm_exl3(g, &d->fc.xl, src, d->n_taps * d->H,
                                   d->d_ctx, d->H, rows, stream, lane);
        if (e != OC_OK) return e;
        src = d->d_ctx;
    }
    unsigned stride = g->tap_width / 4;
    k_tap_store<<<dim3((stride + 255) / 256, rows), 256, 0, stream>>>(
        (float4 *)g->d_tap_ring, g->tap_cap, stride, (const float4 *)src, g->d_pos);
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

/* Empty causal splits have zero mass. Round up to amortize graph
 * construction without changing the 128/512-key reduction boundary. */
template<class Record>
static OcError replay(MuseGraph &cached, unsigned kmax, Record record)
{
    const unsigned bucket = kmax | (graph_splits * attn_span(kmax + 1) - 1);
    if (!cached.exec || bucket != cached.bucket) {
        if (cached.exec) {
            CUCHK(cudaGraphExecDestroy(cached.exec));
            cached.exec = nullptr;
        }
        ProjectionStreams group;
        OcError e = group.init();
        if (e != OC_OK) return e;
        cudaStream_t stream = group.streams[0];
        CUCHK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        e = record(bucket, &group);
        if (e != OC_OK) cudaSetDevice(0);
        cudaGraph_t graph = nullptr;
        cudaError_t end = cudaStreamEndCapture(stream, &graph);
        if (end != cudaSuccess || e != OC_OK) {
            if (graph) cudaGraphDestroy(graph);
            return e != OC_OK ? e : OC_ERR_BACKEND;
        }
        cudaError_t rc = cudaGraphInstantiate(&cached.exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        CUCHK(rc);
        cached.bucket = bucket;
    }
    CUCHK(cudaGraphLaunch(cached.exec, nullptr));
    return OC_OK;
}

static OcError target_layers(OcMuseGpu *g, size_t rows, bool capture, size_t logit_rows,
                              unsigned kmax, const muse_tree::Path *paths, ProjectionStreams *group);

/* The only stage boundary: forward the residual and taps, never the KV. */
static void handoff(OcMuseGpu *g, unsigned rows, cudaStream_t stream)
{
    OcMuseGpu *front = g->peer->front;
    muse_parallel::push(front->d_x, g->d_x, (size_t)rows * g->D * sizeof(float), stream);
    unsigned width = g->D / 4, stride = width * g->n_taps;
    for (unsigned i = 0; i < front->n_taps; ++i) {
        if (front->tap_ids[i] >= front->n_layer) continue;
        muse_parallel::scatter<<<dim3((width + 255) / 256, rows), 256, 0, stream>>>(
            (const float4 *)front->d_taps_row + i * width,
            (float4 *)g->d_taps_row + i * width, width, stride, stride);
    }
}

static OcError verify_layers(OcMuseGpu *g, unsigned rows, bool capture, unsigned logits,
                              unsigned kmax, const muse_tree::Path *paths, ProjectionStreams *group)
{
    if (g->peer) {
        auto &peer = *g->peer;
        OcMuseGpu *front = peer.front;
        auto *other = group ? &front->peer->verify : nullptr;
        cudaStream_t main = group ? group->streams[0] : nullptr;
        cudaStream_t first = other ? other->streams[0] : nullptr;
        size_t bytes = paths ? sizeof(muse_tree::Layout) : ((rows + 1) / 2) * sizeof(uint4);
        muse_parallel::push(g->d_pos, front->d_pos, bytes, main);
        muse_parallel::push(g->d_x, front->d_x, (size_t)rows * g->D * sizeof(float), main);
        CUCHK(cudaEventRecord(peer.sent, main));
        CUCHK(cudaSetDevice(1));
        CUCHK(cudaStreamWaitEvent(first, peer.sent, 0));
        auto *layout = reinterpret_cast<muse_tree::Layout *>(front->d_pos);
        OcError e = target_layers(front, rows, capture, 0, kmax, paths ? layout->path : nullptr, other);
        if (e != OC_OK) { cudaSetDevice(0); return e; }
        handoff(g, rows, first);
        CUCHK(cudaEventRecord(peer.done, first));
        CUCHK(cudaSetDevice(0));
        CUCHK(cudaStreamWaitEvent(main, peer.done, 0));
    }
    return target_layers(g, rows, capture, logits, kmax, paths, group);
}

static OcError muse_forward_chunk(OcMuseGpu *g, const uint32_t *tokens,
                                  int64_t pos0, size_t rows,
                                  bool capture, size_t logit_rows,
                                  const muse_tree::Layout *layout)
{
    if (rows == 0 || rows > OC_MUSE_MAX_CHUNK) return OC_ERR_INVALID_ARG;
    const size_t D = g->D;
    const unsigned threads = 256;

    static_assert(sizeof(muse_tree::Layout) <= OC_MUSE_MAX_CHUNK * sizeof(int64_t));
    const muse_tree::Path *paths = nullptr;
    if (layout) {
        CUCHK(cudaMemcpy(g->d_pos, layout, sizeof(*layout), cudaMemcpyHostToDevice));
        paths = reinterpret_cast<muse_tree::Layout *>(g->d_pos)->path;
    } else {
        int64_t pos_h[OC_MUSE_MAX_CHUNK];
        for (size_t r = 0; r < rows; ++r) pos_h[r] = pos0 + (int64_t)r;
        CUCHK(cudaMemcpy(g->d_pos, pos_h, rows * sizeof(int64_t), cudaMemcpyHostToDevice));
    }
    for (size_t r = 0; r < rows; r++)
        if (tokens[r] >= g->vocab) return OC_ERR_INVALID_ARG;
    /* Reuse the output IDs until the final projection overwrites them. */
    CUCHK(cudaMemcpy(g->d_argmax, tokens, rows * sizeof(uint32_t), cudaMemcpyHostToDevice));
    k_embed_gather<<<dim3(6, rows), 256>>>(g->d_emb, g->d_argmax, g->d_x, D);
    k_rmsnorm_plain<<<rows, threads>>>(g->d_x, g->d_x, g->eps, D);

    const unsigned kmax = (unsigned)(pos0 + rows - 1);  // physical extent, not depth
    if (!paths || rows != OC_MUSE_DRAFT_ROWS)
        return verify_layers(g, rows, capture, logit_rows, kmax, paths, nullptr);

    return replay(g->verify_graph.at(kmax), kmax, [&](unsigned bucket, ProjectionStreams *group) {
        return verify_layers(g, rows, true, rows, bucket, paths, group);
    });
}

static OcError target_layers(OcMuseGpu *g, size_t rows, bool capture, size_t logit_rows,
                              unsigned kmax, const muse_tree::Path *paths, ProjectionStreams *group)
{
    cudaStream_t stream = group ? group->streams[0] : nullptr;
    const size_t D = g->D, n_head = g->n_head, n_kv = g->n_kv, hd = g->hd;
    const size_t qn = n_head * hd, kvn = n_kv * hd, n_ff = g->n_ff;
    const unsigned threads = 256;
    auto project = [&](unsigned i, const OcCudaExl3Mat *w, float *out, size_t width) {
        return muse_gemm_exl3(g, w, g->d_normed, D, out, width, rows,
                              group ? group->streams[i] : nullptr, group ? i : 0);
    };
    auto residual = [&](const float *post, const float *next) {
        if (next && D == 6656) {
            k_residual_norm<6656><<<rows, threads, 0, stream>>>(
                g->d_proj, post, g->d_x, next, g->d_normed, g->post_eps, g->eps);
        } else {
            k_rmsnorm_w<true><<<rows, threads, 0, stream>>>(g->d_proj, post, g->d_x, g->post_eps, D);
            if (next) k_rmsnorm_w<<<rows, threads, 0, stream>>>(g->d_x, next, g->d_normed, g->eps, D);
        }
    };
    k_rmsnorm_w<<<rows, threads, 0, stream>>>(g->d_x, g->layers[g->first_layer].attn_norm, g->d_normed, g->eps, D);
    for (uint32_t l = g->first_layer; l < g->n_layer; l++) {
        MuseLayerDev *ld = &g->layers[l];
        if (group && group->fork(4) != OC_OK) return OC_ERR_BACKEND;
        OcError e = project(0, &ld->q, g->d_q, qn);
        if (e != OC_OK) return e;
        e = project(1, &ld->k, g->d_k, kvn);
        if (e != OC_OK) return e;
        e = project(2, &ld->v, g->d_v, kvn);
        if (e != OC_OK) return e;
        const bool remote_gate = group && g->peer;
        e = remote_gate ? g->peer->start_gate(g, l, group->streams[3])
                        : project(3, &ld->gate, g->d_gate, qn);
        if (e != OC_OK) return e;
        if (group && group->join(remote_gate ? 3 : 4) != OC_OK) return OC_ERR_BACKEND;

        const bool rope = !g->rope_swa_only || ld->ring;
        k_qk_norm_rope<<<(unsigned)(rows * (n_head + n_kv)), 128, 0, stream>>>(
            g->d_q, g->d_k, rows, (uint32_t)n_head, (uint32_t)n_kv,
            (uint32_t)hd, g->d_pos, g->rope_theta, g->eps, rope);

        k_kv_write<<<dim3((unsigned)((kvn + 255) / 256), (unsigned)rows), 256, 0, stream>>>(
            ld->k_cache, ld->v_cache, nullptr, g->d_k, g->d_v, g->d_pos,
            ld->kv_cap, rows, (uint32_t)n_kv, (uint32_t)hd, ld->ring);

        attention(
            g->d_q, ld->k_cache, ld->v_cache, g->d_attn, g->d_pos,
            nullptr, rows, ld->kv_cap, (uint32_t)n_head, (uint32_t)n_kv,
            (uint32_t)hd, ld->ring ? g->window : 0, 0, kmax, ld->ring, false,
            g->attn_scale, g->d_partial, paths, stream);

        if (remote_gate) {
            CUCHK(cudaStreamWaitEvent(stream, g->peer->done, 0));
            e = exl3_fragments::project_attention(ld->o, g->d_attn, g->d_gate, g->d_proj,
                                                  projection_scratch(g, 0), stream);
        } else {
            k_sigmoid_gate_mul<<<(unsigned)((rows * qn + 255) / 256), 256, 0, stream>>>(
                g->d_attn, g->d_gate, rows * qn);
            e = muse_gemm_exl3(g, &ld->o, g->d_attn, qn, g->d_proj, D, rows, stream);
        }
        if (e != OC_OK) return e;
        residual(ld->post_attn_norm, ld->ffn_norm);
        if (group && g->peer) {
            e = g->peer->ffn(g, {ld->ffn_gate, ld->ffn_up, ld->ffn_down},
                             g->peer->weights[l], g->d_normed, g->d_proj, group);
            if (e != OC_OK) return e;
        } else {
            if (group && group->fork(2) != OC_OK) return OC_ERR_BACKEND;
            e = project(0, &ld->ffn_gate, g->d_ffn_gate, n_ff);
            if (e != OC_OK) return e;
            e = project(1, &ld->ffn_up, g->d_ffn_up, n_ff);
            if (e != OC_OK) return e;
            if (group && group->join(2) != OC_OK) return OC_ERR_BACKEND;
            k_silu_mul<<<(unsigned)((rows * n_ff + 255) / 256), 256, 0, stream>>>(
                g->d_ffn_gate, g->d_ffn_up, rows * n_ff);
            e = muse_gemm_exl3(g, &ld->ffn_down, g->d_ffn_gate, n_ff,
                               g->d_proj, D, rows, stream);
            if (e != OC_OK) return e;
        }
        residual(ld->post_ffn_norm, l + 1 < g->n_layer ? g->layers[l + 1].attn_norm : nullptr);

        if (capture) {
            for (uint32_t ti = 0; ti < g->n_taps; ti++) {
                if (g->tap_ids[ti] != l) continue;
                CUCHK(cudaMemcpy2DAsync(g->d_taps_row + ti * D,
                                        g->n_taps * D * sizeof(float), g->d_x,
                                        D * sizeof(float), D * sizeof(float),
                                        rows, cudaMemcpyDeviceToDevice, stream));
            }
        }
    }

    /* Only the final stage owns a draft. The captured features do not
     * depend on logits: project them alongside the split verification head.
     * Prefill needs the full scratch arena and stays on the main stream. */
    const bool overlap = capture && g->draft && group && g->peer && logit_rows;
    if (capture && g->draft) {
        if (overlap && group->fork(4) != OC_OK) return OC_ERR_BACKEND;
        OcError e = store_context(g, rows, overlap ? group->streams[3] : stream, overlap ? 3 : 0);
        if (e != OC_OK) return e;
    }

    if (logit_rows) {
        const float *x = g->d_x + (rows - logit_rows) * D;
        rows = logit_rows;
        k_rmsnorm_w<<<rows, threads, 0, stream>>>(x, g->d_final_norm, g->d_normed, g->eps, D);
        if (group && g->peer) {
            OcError e = g->peer->select<1>(g, g->d_normed, rows, g->logit_scale, g->softcap,
                                           nullptr, g->d_argmax, group);
            if (e != OC_OK) return e;
            return overlap ? group->join(4) : OC_OK;
        }
        OcError e = muse_gemm_exl3(g, &g->lm_head, g->d_normed, D,
                                   g->d_logits, g->vocab_pad, rows, stream);
        if (e != OC_OK) return e;
        k_logit_finish<<<(unsigned)((rows * g->vocab_pad + 255) / 256), 256, 0, stream>>>(
            g->d_logits, rows * g->vocab_pad, g->logit_scale, g->softcap);
        muse_vocab::select<1>(g->d_logits, g->vocab, g->vocab_pad, rows,
                              g->d_xl_scratch, nullptr, g->d_argmax, stream);
    }
    return OC_OK;
}

/* ─── DFlash2 draft ────────────────────────────────────────────────────── */

constexpr int XL_TOPK = muse_tree::width;
static_assert(32 * XL_TOPK * sizeof(muse_vocab::Entry) <= OC_MUSE_MAX_K * sizeof(__half));

/* Score all predecessor/current pairs in parallel. For the first position
 * only the anchor is a valid predecessor. Each warp reduces one edge using
 * the same dot-product order as the original single-path selector. */
static __global__ void k_selector_scores(const float *unary, const int32_t *cand,
                                          const float *proj_h, const __half *pred_cb,
                                          const __half *succ_cb, uint32_t anchor,
                                          uint32_t rank, muse_tree::Lattice *lattice)
{
    const unsigned p = blockIdx.y, prev = blockIdx.x;
    if (!p && prev) return;
    const unsigned c = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned pred = p ? cand[(p - 1) * XL_TOPK + prev] : anchor;
    const unsigned tok = cand[p * XL_TOPK + c];
    const __half *a = pred_cb + (size_t)pred * rank;
    const __half *b = succ_cb + (size_t)tok * rank;
    const float *h = proj_h + (size_t)p * rank;
    float s = 0;
    for (unsigned i = lane; i < rank; i += 32)
        s += __half2float(a[i]) * h[i] * __half2float(b[i]);
    s = mwarp_sum(s);
    if (!lane) {
        if (!prev) lattice->token[p][c] = tok;
        lattice->score[p][prev][c] = s + unary[p * XL_TOPK + c];
    }
}

/* Project committed taps only. During graph replay the ring offsets change
 * every round, so gather into a stable address from the device positions. */
static __global__ void k_gather_taps(const float4 *ring, float4 *out, const int64_t *pos,
                                     unsigned cap, unsigned stride)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned r = blockIdx.y;
    if (i < stride) out[r * stride + i] = ring[(pos[r] % cap) * stride + i];
}

static OcError draft_context(OcMuseGpu *g, const float *src, size_t rows, ProjectionStreams *group)
{
    OcMuseDraft *d = g->draft;
    const size_t H = d->H, taps_h = d->n_taps * H;
    cudaStream_t stream = group ? group->streams[0] : nullptr;
    if (!src) {
        unsigned stride = g->tap_width / 4;
        float *dst = d->fc.xl.trellis ? d->d_ctx : d->d_taps_in;
        k_gather_taps<<<dim3((stride + 255) / 256, rows), 256, 0, stream>>>(
            (const float4 *)g->d_tap_ring, (float4 *)dst, d->d_pos, g->tap_cap, stride);
        src = dst;
    }
    OcError e;
    if (!d->fc.xl.trellis) {
        e = draft_gemm(g, src, taps_h, d->fc, d->d_ctx, H, rows, H, taps_h, stream);
        if (e != OC_OK) return e;
        src = d->d_ctx;
    }
    k_rmsnorm_w<<<rows, 256, 0, stream>>>(src, d->hidden_norm, d->d_ctx, d->eps, H);
    /* per-layer ctx K/V into the rings */
    const size_t kvn = d->n_kv * d->hd;
    for (uint32_t l = 0; l < d->n_layer; l++) {
        MuseDraftLayer *L = &d->layers[l];
        if (group && group->fork(2) != OC_OK) return OC_ERR_BACKEND;
        e = draft_gemm(g, d->d_ctx, H, L->k, d->d_k, kvn, rows, kvn, H, stream);
        if (e != OC_OK) return e;
        e = draft_gemm(g, d->d_ctx, H, L->v, d->d_v, kvn, rows, kvn, H,
                       group ? group->streams[1] : nullptr, group ? 1 : 0);
        if (e != OC_OK) return e;
        k_qk_norm_rope_w<<<(unsigned)(rows * d->n_kv), 128, 0, stream>>>(
            d->d_k, d->d_k, rows, 0, d->n_kv, d->n_kv, d->hd,
            L->k_norm, L->k_norm, d->d_pos, d->d_pos, d->rope_theta, d->eps,
            true);
        if (group && group->join(2) != OC_OK) return OC_ERR_BACKEND;
        k_kv_write<<<dim3((unsigned)((kvn + 255) / 256), (unsigned)rows), 256, 0, stream>>>(
            L->k_cache, L->v_cache, L->slot_pos, d->d_k, d->d_v, d->d_pos,
            d->kv_cap, rows, d->n_kv, d->hd, true);
    }
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

static OcError draft_build_ctx_batch(OcMuseGpu *g, int64_t p0, size_t rows)
{
    OcMuseDraft *d = g->draft;
    if (!d || !rows) return OC_OK;
    if (rows > d->ctx_batch) return OC_ERR_INVALID_ARG;
    double tb0 = muse_now();
    int64_t pos_h[OC_MUSE_MAX_CHUNK];
    for (size_t r = 0; r < rows; ++r) pos_h[r] = p0 + r;
    CUCHK(cudaMemcpy(d->d_pos, pos_h, rows * sizeof(int64_t), cudaMemcpyHostToDevice));
    OcError e;
    if (rows <= OC_MUSE_DRAFT_ROWS) {
        e = replay(d->context[rows - 1], 0, [&](unsigned, ProjectionStreams *group) {
            return draft_context(g, nullptr, rows, group);
        });
    } else {
        size_t slot = (size_t)p0 % g->tap_cap;
        const float *src = rows <= g->tap_cap - slot
            ? g->d_tap_ring + slot * g->tap_width : nullptr;
        e = draft_context(g, src, rows, nullptr);
    }
    if (muse_trace()) {
        cudaDeviceSynchronize();
        oc_log(OC_LOG_INFO, "trace: draft ctx rows=%zu %.2f ms", rows,
               (muse_now() - tb0) * 1e3);
    }
    return e;
}

static OcError draft_layers(OcMuseGpu *g, size_t block, unsigned kmax, ProjectionStreams *group)
{
    OcMuseDraft *d = g->draft;
    cudaStream_t stream = group ? group->streams[0] : nullptr;
    const size_t H = d->H, hd = d->hd;
    const size_t n_head = d->n_head, n_kv = d->n_kv, kvn = n_kv * hd;
    const size_t inter = d->inter;
    const size_t groups = d->groups, gsize = d->gsize, ksz = d->ksz;
    auto project = [&](unsigned i, const DraftLinear &w, float *out, size_t width) {
        return draft_gemm(g, d->d_conv_out, H, w, out, width, block, width, H,
                          group ? group->streams[i] : nullptr, group ? i : 0);
    };

    for (uint32_t l = 0; l < d->n_layer; l++) {
        MuseDraftLayer *L = &d->layers[l];
        /* input norm */
        k_rmsnorm_w<<<block, 256, 0, stream>>>(d->d_hidden, L->input_norm, d->d_normed, d->eps, H);
        /* conv prepare: dynamic kernels + tap-0 conv */
        OcError e = draft_gemm(g, d->d_normed, H, L->aconv_proj,
                                  d->d_conv_dyn, 2 * ksz * groups, block,
                                  2 * ksz * groups, H, stream);
        if (e != OC_OK) return e;
        size_t total_h = block * H;
        k_dynconv<<<(unsigned)((total_h + 255) / 256), 256, 0, stream>>>(
            d->d_normed, d->d_conv_dyn, L->aconv_base,
            d->d_conv_out, block, H, groups, gsize, ksz, 0);
        /* q/k/v of conv'd hidden */
        if (group && group->fork(3) != OC_OK) return OC_ERR_BACKEND;
        e = project(0, L->q, d->d_q, n_head * hd);
        if (e != OC_OK) return e;
        e = project(1, L->k, d->d_k, kvn);
        if (e != OC_OK) return e;
        e = project(2, L->v, d->d_v, kvn);
        if (e != OC_OK) return e;
        if (group && group->join(3) != OC_OK) return OC_ERR_BACKEND;
        /* q_norm + RoPE on q; k_norm + RoPE on k_noise */
        k_qk_norm_rope_w<<<(unsigned)(block * (n_head + n_kv)), 128, 0, stream>>>(
            d->d_q, d->d_k, block, block, n_head, n_kv, hd,
            L->q_norm, L->k_norm, d->d_pos, d->d_pos, d->rope_theta, d->eps, true);
        /* write noise K/V into the ring */
        k_kv_write<<<dim3((unsigned)((kvn + 255) / 256), (unsigned)block), 256, 0, stream>>>(
            L->k_cache, L->v_cache, L->slot_pos, d->d_k, d->d_v, d->d_pos,
            d->kv_cap, block, d->n_kv, d->hd, true);
        /* attention over ring: kp range [start - window + 1, start + block - 1] */
        unsigned kmin = kmax + 1 > d->window + block - 1
                      ? kmax + 1 - (d->window + block - 1) : 0;
        attention(
            d->d_q, L->k_cache, L->v_cache, d->d_attn, d->d_pos, L->slot_pos,
            block, L->kv_cap, (uint32_t)n_head, (uint32_t)n_kv, (uint32_t)hd,
            d->window, kmin, kmax, true, true, rsqrtf((float)hd), g->d_partial, nullptr, stream);
        /* o_proj */
        e = draft_gemm(g, d->d_attn, n_head * hd, L->o, d->d_proj, H, block,
                          H, n_head * hd, stream);
        if (e != OC_OK) return e;
        /* conv finish (tap 1) + residual */
        k_dynconv<<<(unsigned)((total_h + 255) / 256), 256, 0, stream>>>(
            d->d_proj, d->d_conv_dyn, L->aconv_base,
            d->d_conv_out, block, H, groups, gsize, ksz, 1);
        k_muse_residual_add<<<(unsigned)((total_h + 255) / 256), 256, 0, stream>>>(
            d->d_hidden, d->d_conv_out, total_h);
        /* MLP */
        k_rmsnorm_w<<<block, 256, 0, stream>>>(d->d_hidden, L->post_norm, d->d_normed, d->eps, H);
        e = draft_gemm(g, d->d_normed, H, L->mconv_proj, d->d_conv_dyn,
                          2 * ksz * groups, block, 2 * ksz * groups, H, stream);
        if (e != OC_OK) return e;
        k_dynconv<<<(unsigned)((total_h + 255) / 256), 256, 0, stream>>>(
            d->d_normed, d->d_conv_dyn, L->mconv_base,
            d->d_conv_out, block, H, groups, gsize, ksz, 0);
        if (group && g->peer && g->peer->draft[l].down.trellis) {
            e = g->peer->ffn(g, {L->mlp_gate.xl, L->mlp_up.xl, L->mlp_down.xl},
                             g->peer->draft[l], d->d_conv_out, d->d_proj, group);
        } else {
            if (group && group->fork(2) != OC_OK) return OC_ERR_BACKEND;
            e = project(0, L->mlp_gate, d->d_up, inter);
            if (e != OC_OK) return e;
            e = project(1, L->mlp_up, d->d_gu, inter);
            if (e != OC_OK) return e;
            if (group && group->join(2) != OC_OK) return OC_ERR_BACKEND;
            k_silu_mul<<<(unsigned)((block * inter + 255) / 256), 256, 0, stream>>>(
                d->d_up, d->d_gu, block * inter);
            e = draft_gemm(g, d->d_up, inter, L->mlp_down, d->d_proj, H, block,
                           H, inter, stream);
        }
        if (e != OC_OK) return e;
        k_dynconv<<<(unsigned)((total_h + 255) / 256), 256, 0, stream>>>(
            d->d_proj, d->d_conv_dyn, L->mconv_base,
            d->d_conv_out, block, H, groups, gsize, ksz, 1);
        k_muse_residual_add<<<(unsigned)((total_h + 255) / 256), 256, 0, stream>>>(
            d->d_hidden, d->d_conv_out, total_h);
    }
    /* final norm on block rows */
    k_rmsnorm_w<<<block, 256, 0, stream>>>(d->d_hidden, d->norm, d->d_hidden, d->eps, H);
    /* draft logits via target lm_head on rows 1..block-1 */
    const size_t n_draft = block - 1;
    if (group && g->peer) {
        OcError e = g->peer->select<XL_TOPK>(g, d->d_hidden + H, n_draft,
            d->out_mult, d->softcap, d->h_unary_dev, d->h_cand_dev, group);
        if (e != OC_OK) return e;
    } else {
        OcError e = muse_gemm_exl3(g, &g->lm_head, d->d_hidden + H, H,
                                   d->d_logits, g->vocab_pad, n_draft, stream);
        if (e != OC_OK) return e;
        if (d->out_mult != 1.0f || d->softcap > 0)
            k_logit_finish<<<(unsigned)((n_draft * g->vocab_pad + 255) / 256), 256, 0, stream>>>(
                d->d_logits, n_draft * g->vocab_pad, d->out_mult, d->softcap);
        muse_vocab::select<XL_TOPK>(d->d_logits, g->vocab, g->vocab_pad, n_draft,
                                    g->d_xl_scratch, d->h_unary_dev, d->h_cand_dev, stream);
    }
    /* hidden projection for the selector */
    return draft_gemm(g, d->d_hidden + H, H, d->hidden_proj, d->d_proj_h, d->rank,
                      n_draft, d->rank, H, stream);
}

static OcError draft_propose(OcMuseGpu *g, uint32_t anchor, int64_t start_pos,
                             muse_tree::Lattice *lattice, size_t block)
{
    OcMuseDraft *d = g->draft;
    double tp0 = muse_now();
    int64_t pos_h[OC_MUSE_DRAFT_ROWS];
    for (size_t i = 0; i < block; i++) pos_h[i] = start_pos + (int64_t)i;
    CUCHK(cudaMemcpy(d->d_pos, pos_h, block * sizeof(int64_t), cudaMemcpyHostToDevice));
    k_embed_gather<<<dim3(6, block), 256>>>(g->d_emb, nullptr, d->d_hidden, d->H,
                                           anchor, d->mask_token);
    unsigned kmax = (unsigned)pos_h[block - 1];
    OcError e;
    if (block == OC_MUSE_DRAFT_ROWS && start_pos >= 32 &&
        d->kv_cap > 32 && d->n_head / d->n_kv <= 16) {
        /* The draft ring stops growing, so its graph can be reused even
         * as the target global attention expands into the next bucket. */
        kmax = min(kmax, (unsigned)d->kv_cap - 1);
        e = replay(d->graph.at(kmax), kmax,
                   [&](unsigned bucket, ProjectionStreams *group) {
                       return draft_layers(g, block, bucket, group);
                   });
    } else {
        e = draft_layers(g, block, kmax, nullptr);
    }
    if (e != OC_OK) return e;
    k_selector_scores<<<dim3(XL_TOPK, block - 1), XL_TOPK * 32>>>(
        d->h_unary_dev, d->h_cand_dev, d->d_proj_h, d->pred_cb, d->succ_cb,
        anchor, d->rank, d->d_lattice);
    CUCHK(cudaMemcpy(lattice, d->d_lattice, sizeof(*lattice), cudaMemcpyDeviceToHost));
    if (muse_trace())
        oc_log(OC_LOG_INFO, "trace: draft propose %.2f ms", (muse_now() - tp0) * 1e3);
    return OC_OK;
}

static void draft_free(OcMuseDraft *d)
{
    if (!d) return;
    d->graph.release();
    for (auto &graph : d->context)
        if (graph.exec) cudaGraphExecDestroy(graph.exec);
    d->fc.release(); d->hidden_proj.release();
    cudaFree(d->hidden_norm); cudaFree(d->norm);
    cudaFree(d->pred_cb); cudaFree(d->succ_cb);
    for (uint32_t l = 0; l < d->n_layer && l < OC_MUSE_DRAFT_MAX_LAYERS; l++) {
        MuseDraftLayer *L = &d->layers[l];
        L->q.release(); L->k.release(); L->v.release(); L->o.release();
        L->mlp_gate.release(); L->mlp_up.release(); L->mlp_down.release();
        cudaFree(L->aconv_base); L->aconv_proj.release();
        cudaFree(L->mconv_base); L->mconv_proj.release();
        cudaFree(L->input_norm); cudaFree(L->post_norm);
        cudaFree(L->q_norm); cudaFree(L->k_norm);
        cudaFree(L->k_cache); cudaFree(L->v_cache); cudaFree(L->slot_pos);
    }
    cudaFree(d->d_ctx); cudaFree(d->d_hidden); cudaFree(d->d_normed);
    cudaFree(d->d_conv_dyn); cudaFree(d->d_conv_out); cudaFree(d->d_proj);
    cudaFree(d->d_q); cudaFree(d->d_k); cudaFree(d->d_v);
    cudaFree(d->d_attn); cudaFree(d->d_gu); cudaFree(d->d_up);
    cudaFree(d->d_logits); cudaFree(d->d_proj_h);
    cudaFree(d->d_pos); cudaFree(d->d_taps_in);
    cudaFree(d->h_unary_dev); cudaFree(d->h_cand_dev);
    cudaFree(d->d_lattice);
}

/* Parse num_target_layer_ids from the draft config json. */
static bool draft_read_cfg(const char *dir, OcMuseDraft *d)
{
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", dir);
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END)) { fclose(f); return false; }
    long sz = ftell(f);
    if (sz <= 0 || sz > (1 << 20)) { fclose(f); return false; }
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return false; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return false; }
    fclose(f);
    buf[sz] = 0;
    bool ok = true;
    #define GETU(name, field, def) do { \
        const char *p = strstr(buf, "\"" name "\""); \
        if (p) { const char *c = strchr(p, ':'); \
            if (!c || sscanf(c + 1, " %u", &(field)) != 1) ok = false; } \
        else field = (def); } while (0)
    GETU("hidden_size", d->H, 0);
    GETU("intermediate_size", d->inter, 0);
    GETU("num_hidden_layers", d->n_layer, 0);
    GETU("num_attention_heads", d->n_head, 0);
    GETU("num_key_value_heads", d->n_kv, 0);
    GETU("head_dim", d->hd, 0);
    GETU("vocab_size", d->vocab, 0);
    GETU("sliding_window", d->window, 2048);
    GETU("mask_token_id", d->mask_token, 0);
    GETU("conv_kernel_size", d->ksz, 2);
    GETU("conv_group_size", d->gsize, 16);
    GETU("selector_rank", d->rank, 256);
    GETU("selector_top_k", d->top_k, 16);
    GETU("block_size", d->block, 16);
    #undef GETU
    const char *t = strstr(buf, "\"target_layer_ids\"");
    d->n_taps = 0;
    if (t) {
        const char *ob = strchr(t, '[');
        if (ob) {
            const char *p = ob + 1;
            while (*p && *p != ']' && d->n_taps < 8) {
                while (*p == ' ' || *p == ',' || *p == '\n') p++;
                if (*p < '0' || *p > '9') break;
                d->target_ids[d->n_taps++] = (uint32_t)strtoul(p, (char **)&p, 10);
            }
        }
    }
    const char *eps = strstr(buf, "\"rms_norm_eps\"");
    d->eps = 1e-5f;
    if (eps) { const char *c = strchr(eps, ':'); if (c) d->eps = strtof(c + 1, NULL); }
    d->rope_theta = 500000.0f;
    const char *rt = strstr(buf, "\"rope_theta\"");
    if (rt) { const char *c = strchr(rt, ':'); if (c) d->rope_theta = strtof(c + 1, NULL); }
    d->out_mult = 1.0f;
    const char *om = strstr(buf, "\"output_multiplier\"");
    if (om) { const char *c = strchr(om, ':'); if (c) d->out_mult = strtof(c + 1, NULL); }
    /* The selector adds its pairwise correction to raw shared-head logits
     * unless the draft itself specifies a cap. The target cap is separate. */
    d->softcap = 0.0f;
    const char *sc = strstr(buf, "\"final_logit_softcapping\"");
    if (sc) { const char *c = strchr(sc, ':'); if (c) d->softcap = strtof(c + 1, NULL); }
    free(buf);
    return ok && d->H && d->inter && d->n_layer && d->n_head && d->n_kv &&
           d->hd && d->vocab && d->block && d->rank && d->n_taps;
}

static OcError draft_load(OcMuseGpu *g, const char *dir)
{
    if (!dir || !dir[0]) return OC_ERR_INVALID_ARG;
    char stpath[4096];
    snprintf(stpath, sizeof(stpath), "%s/model.safetensors", dir);
    OcSafetensorsFile f;
    OcError e = oc_safetensors_open(stpath, &f);
    if (e != OC_OK) {
        oc_log(OC_LOG_ERROR, "draft: cannot open %s (%s)", stpath, oc_error_msg(e));
        return e;
    }
    OcMuseDraft *d = (OcMuseDraft *)calloc(1, sizeof(*d));
    if (!d) { oc_safetensors_close(&f); return OC_ERR_OOM; }
    if (!draft_read_cfg(dir, d)) {
        oc_log(OC_LOG_ERROR, "draft: bad config in %s", dir);
        oc_safetensors_close(&f);
        free(d);
        return OC_ERR_FORMAT;
    }
    if (d->n_layer > OC_MUSE_DRAFT_MAX_LAYERS || d->n_taps > OC_MUSE_MAX_TAPS ||
        d->block < 2 || d->block > OC_MUSE_DRAFT_ROWS || d->top_k != XL_TOPK ||
        d->vocab != g->vocab || d->H != g->D || d->hd != 128 ||
        !d->n_head || !d->n_kv || d->n_head % d->n_kv || !d->n_taps ||
        !d->gsize || d->H % d->gsize || !d->window || d->window > g->window ||
        !d->ksz || d->ksz > d->block || d->H > OC_MUSE_MAX_K / d->n_taps ||
        d->inter > OC_MUSE_MAX_K || d->n_head > g->n_head ||
        g->opt.draft_block < 0 || g->opt.draft_block == 1 ||
        (uint32_t)g->opt.draft_block > d->block ||
        d->mask_token >= d->vocab || d->n_taps != g->n_taps ||
        memcmp(d->target_ids, g->tap_ids, d->n_taps * sizeof(uint32_t)) != 0) {
        oc_log(OC_LOG_ERROR, "draft: unsupported geometry (layers=%u block=%u k=%u)",
               d->n_layer, d->block, d->top_k);
        oc_safetensors_close(&f);
        free(d);
        return OC_ERR_FORMAT;
    }
    if (g->opt.draft_block) d->block = (uint32_t)g->opt.draft_block;
    d->groups = d->H / d->gsize;
    const size_t H = d->H, inter = d->inter, hd = d->hd;
    const size_t qn = (size_t)d->n_head * hd, kvn = (size_t)d->n_kv * hd;
    const size_t taps_h = (size_t)d->n_taps * H;

    g->draft = d;
    e = load_linear(&f, "fc", H, taps_h, &d->fc);
    if (e == OC_OK) e = load_linear(&f, "candidate_selector.hidden_projection",
                                    d->rank, H, &d->hidden_proj);
    if (e == OC_OK) e = load_vec_f32(&f, "hidden_norm.weight", H, &d->hidden_norm);
    if (e == OC_OK) e = load_vec_f32(&f, "norm.weight", H, &d->norm);
    const char *codebooks[] = { "candidate_selector.predecessor_codebook",
                                "candidate_selector.successor_codebook" };
    for (unsigned i = 0; i < 2 && e == OC_OK; ++i) {
        const OcSafetensorsTensor *t = NULL;
        char key[96];
        snprintf(key, sizeof(key), "%s%s", codebooks[i],
                 oc_safetensors_get_tensor(&f, codebooks[i], &t) == OC_OK ? "" : ".weight");
        e = load_tensor(&f, key, 2, d->vocab, d->rank, 1, i ? &d->succ_cb : &d->pred_cb, NULL);
    }

    for (uint32_t l = 0; e == OC_OK && l < d->n_layer; l++) {
        MuseDraftLayer *L = &d->layers[l];
        char nm[256];
        #define LD(key, n, k, dst) do { \
            snprintf(nm, sizeof(nm), "layers.%u.%s", l, key); \
            if (e == OC_OK) e = load_linear(&f, nm, n, k, &L->dst); } while (0)
        LD("self_attn.q_proj", qn, H, q);
        LD("self_attn.k_proj", kvn, H, k);
        LD("self_attn.v_proj", kvn, H, v);
        LD("self_attn.o_proj", H, qn, o);
        LD("mlp.gate_proj", inter, H, mlp_gate);
        LD("mlp.up_proj", inter, H, mlp_up);
        LD("mlp.down_proj", H, inter, mlp_down);
        LD("attention_conv.kernel_projection", 2 * d->ksz * d->groups, H, aconv_proj);
        LD("mlp_conv.kernel_projection", 2 * d->ksz * d->groups, H, mconv_proj);
        #undef LD
        snprintf(nm, sizeof(nm), "layers.%u.attention_conv.base_kernel", l);
        if (e == OC_OK) e = load_tensor(&f, nm, 3, 2, d->ksz, H, &L->aconv_base, NULL);
        snprintf(nm, sizeof(nm), "layers.%u.mlp_conv.base_kernel", l);
        if (e == OC_OK) e = load_tensor(&f, nm, 3, 2, d->ksz, H, &L->mconv_base, NULL);
        if (e != OC_OK) break;
        snprintf(nm, sizeof(nm), "layers.%u.input_layernorm.weight", l);
        e = load_vec_f32(&f, nm, H, &L->input_norm);
        if (e == OC_OK) {
            snprintf(nm, sizeof(nm), "layers.%u.post_attention_layernorm.weight", l);
            e = load_vec_f32(&f, nm, H, &L->post_norm);
        }
        if (e == OC_OK) {
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.q_norm.weight", l);
            e = load_vec_f32(&f, nm, hd, &L->q_norm);
        }
        if (e == OC_OK) {
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.k_norm.weight", l);
            e = load_vec_f32(&f, nm, hd, &L->k_norm);
        }
    }
    oc_safetensors_close(&f);
    if (e != OC_OK) {
        oc_log(OC_LOG_ERROR, "draft: tensor load failed (%s)", oc_error_msg(e));
        return e;
    }
    for (uint32_t l = 0; l < d->n_layer; l++) {
        MuseDraftLayer *L = &d->layers[l];
        L->kv_cap = d->window + d->block;
        const size_t bytes = L->kv_cap * kvn * sizeof(__half);
        CUCHK(cudaMalloc(&L->k_cache, bytes));
        CUCHK(cudaMalloc(&L->v_cache, bytes));
        CUCHK(cudaMalloc(&L->slot_pos, L->kv_cap * sizeof(int64_t)));
        CUCHK(cudaMemset(L->k_cache, 0, bytes));
        CUCHK(cudaMemset(L->v_cache, 0, bytes));
        CUCHK(cudaMemset(L->slot_pos, 0xff, L->kv_cap * sizeof(int64_t)));
    }

    const size_t block = d->block;
    d->ctx_batch = d->fc.xl.trellis ? OC_MUSE_MAX_CHUNK : OC_MUSE_DRAFT_ROWS;
    for (uint32_t l = 0; l < d->n_layer; ++l)
        if (!d->layers[l].k.xl.trellis || !d->layers[l].v.xl.trellis)
            d->ctx_batch = OC_MUSE_DRAFT_ROWS;
    g->tap_cap = min(g->n_ctx, g->window + OC_MUSE_MAX_CHUNK + g->history);
    g->tap_width = d->fc.xl.trellis ? H : taps_h;
    CUCHK(cudaMalloc(&g->d_tap_ring, (size_t)g->tap_cap * g->tap_width * sizeof(float)));
    if (!d->fc.xl.trellis)
        CUCHK(cudaMalloc(&d->d_taps_in, d->ctx_batch * taps_h * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_ctx, OC_MUSE_MAX_CHUNK * H * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_hidden, block * H * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_normed, block * H * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_conv_dyn, block * 2 * d->ksz * d->groups * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_conv_out, block * H * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_proj, block * (inter > H ? inter : H) * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_q, block * qn * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_k, d->ctx_batch * kvn * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_v, d->ctx_batch * kvn * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_attn, block * qn * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_gu, block * inter * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_up, block * inter * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_logits, (block > 1 ? block - 1 : 1) * g->vocab_pad * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_proj_h, block * d->rank * sizeof(float)));
    CUCHK(cudaMalloc(&d->d_pos, d->ctx_batch * sizeof(int64_t)));
    CUCHK(cudaMalloc(&d->h_unary_dev, block * XL_TOPK * sizeof(float)));
    CUCHK(cudaMalloc(&d->h_cand_dev, block * XL_TOPK * sizeof(int32_t)));
    CUCHK(cudaMalloc(&d->d_lattice, sizeof(muse_tree::Lattice)));
    CUCHK(cudaMemset(d->d_lattice, 0, sizeof(muse_tree::Lattice)));
    d->kv_cap = d->window + d->block;
    oc_log(OC_LOG_INFO,
           "muse-gpu: DFlash2 draft loaded (%u layers, block %u, rank %u, "
           "taps %u, window %u)",
           d->n_layer, d->block, d->rank, d->n_taps, d->window);
    return OC_OK;
}

/* ─── speculative generation ───────────────────────────────────────────── */

/* Prefill requests zero or one logit row; verification needs every row. */
static OcError target_forward_step(OcMuseGpu *g, const uint32_t *tokens,
                                   int64_t pos0, size_t rows, size_t logit_rows,
                                   const muse_tree::Layout *layout = nullptr)
{
    const bool capture = g->draft != NULL;
    double t0 = muse_now();
    if (pos0 + rows > g->global_cap) {
        OcError e = reserve_kv(g, pos0 + rows, pos0);
        if (e != OC_OK) return e;
    }
    OcError e = muse_forward_chunk(g, tokens, pos0, rows, capture, logit_rows, layout);
    if (e != OC_OK) { cudaSetDevice(0); return e; }
    if (muse_trace()) {
        cudaDeviceSynchronize();
        oc_log(OC_LOG_INFO, "trace: target rows=%zu pos=%lld %.2f ms",
               rows, (long long)pos0, (muse_now() - t0) * 1e3);
    }
    return OC_OK;
}

struct MuseStats {
    double prefill, decode;
    size_t produced, rounds, accepted, proposed, span_rounds, span_accepted;
};

#include "muse_prefill.cuh"

/* File edits often reproduce many consecutive tokens of this request's
 * input. A suffix match is only a proposal: even the longest continuation
 * is verified by the same causal target as a DFlash2 block. No state is
 * reused across requests. Cache a confirmed offset to disambiguate repeats. */
struct PromptSpans {
    static constexpr unsigned order = 10;
    const uint32_t *tokens;
    size_t len, next = 0, start = 0, streak = 0;
    bool resync = false;
    uint32_t recent[order] = {};
    uint32_t *index = nullptr;
    unsigned mask = 0;

    unsigned bucket(const uint32_t *p) const {
        unsigned h = 0;
        for (unsigned i = 0; i < order; i++) h = (h ^ p[i]) * 16777619u;
        return h & mask;
    }

    PromptSpans(const uint32_t *p, size_t n) : tokens(p), len(n) {
        if (n < 64) return;
        unsigned slots = 128;
        while (slots < n * 2 && slots < (1u << 20)) slots *= 2;
        mask = slots - 1;
        index = (uint32_t *)calloc(slots, sizeof(uint32_t));
        if (index)
            for (size_t i = order; i + 16 <= n; ++i)
                index[bucket(p + i - order)] = (uint32_t)i;
    }

    ~PromptSpans() { free(index); }

    void append(uint32_t id) {
        memmove(recent, recent + 1, (order - 1) * sizeof(uint32_t));
        recent[order - 1] = id;
    }

    size_t propose(uint32_t *block, size_t budget) {
        if (!index || budget < 2) return 0;
        start = next;
        if (!start || start >= len ||
            (!resync && memcmp(tokens + start - order, recent, sizeof(recent)))) {
            start = index[bucket(recent)];
            if (!start || memcmp(tokens + start - order, recent, sizeof(recent))) return 0;
        }
        /* A matching suffix often ends at an edited identifier or value.
         * Prove continuity on the cheap verification graph before widening. */
        if (start != next) streak = 0;
        size_t n = streak < 2 * OC_MUSE_DRAFT_ROWS ? OC_MUSE_DRAFT_ROWS :
                   streak < 6 * OC_MUSE_DRAFT_ROWS ? 64 : OC_MUSE_MAX_CHUNK;
        if (n > budget) n = budget;
        if (n > len - start + 1) n = len - start + 1;
        memcpy(block + 1, tokens + start, (n - 1) * sizeof(*tokens));
        return n;
    }

    void commit(size_t count, size_t n) {
        /* On a single-token replacement, try one small probe after the
         * correction instead of rebuilding the draft's entire KV window. */
        resync = count < n && streak + count > order;
        streak = count == n ? streak + count : 0;
        next = (resync || count == n) ? start + count : 0;
    }
};

/* Streaming deltas from the tokenizer are length-delimited, whereas the
 * public text callback expects C strings. Hold incomplete UTF-8 until the
 * next token. A cancelled callback must stop the verifier immediately. */
struct MuseDecoder {
    OcStreamingDetokenizer sd = {};
    OcMuseTextFn cb;
    void *user;
    char *piece = nullptr;
    size_t cap = 0;

    MuseDecoder(const OcTokenizer *tok, OcMuseTextFn fn, void *ctx) : cb(fn), user(ctx) {
        if (cb) oc_streaming_detok_init(&sd, tok);
    }
    ~MuseDecoder() {
        if (cb) oc_streaming_detok_free(&sd);
        free(piece);
    }
    OcError emit(uint32_t id, bool *more) {
        const char *delta;
        size_t n;
        OcError e = oc_streaming_detok_push(&sd, id, &delta, &n);
        if (e != OC_OK || !n) return e;
        if (n >= cap) {
            size_t want = n + 64;
            char *p = (char *)realloc(piece, want);
            if (!p) return OC_ERR_OOM;
            cap = want;
            piece = p;
        }
        memcpy(piece, delta, n);
        piece[n] = 0;
        *more = cb(piece, user);
        return OC_OK;
    }
};

static OcError muse_generate(OcMuseGpu *g, const OcTokenizer *tok,
                             const uint32_t *prompt, size_t n_prompt, size_t limit,
                             const uint32_t *stops, size_t n_stop, uint32_t *ids,
                             OcMuseTextFn cb, void *user, MuseStats *stats)
{
    if (!g || !prompt || !n_prompt || n_prompt >= g->n_ctx ||
        (n_stop && !stops) || (cb && !tok)) return OC_ERR_INVALID_ARG;
    g->cached_tokens = 0;
    if (limit > g->n_ctx - n_prompt) limit = g->n_ctx - n_prompt;
    if (!limit) return OC_OK;

    double start = muse_now();
    /* Invalidate before dispatch: a failed generation may have overwritten
     * any row in the previously retained interval. Benchmarks stay cold. */
    size_t shared = tok ? prompt_match(g, prompt, n_prompt) : 0;
    g->prefix_len = 0;
    if (!shared) g->retained_from = 0;
    OcError prefill = prompt_forward(g, prompt, n_prompt, shared);
    if (prefill != OC_OK) return prefill;
    size_t pos = n_prompt, written = n_prompt;
    uint32_t pending[OC_MUSE_MAX_CHUNK];
    CUCHK(cudaMemcpy(pending, g->d_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    const double first = muse_now();
    stats->prefill = first - start;
    size_t count = 1;
    OcMuseDraft *d = g->draft;
    size_t cursor = d && pos >= d->window ? pos - d->window + 1 : 0;
    PromptSpans spans(prompt, d ? n_prompt : 0);
    MuseDecoder decoder(tok, cb, user);
    bool more = true, from_span = false;

    for (;;) {
        for (size_t i = 0; i < count; ++i) {
            uint32_t id = pending[i];
            if (tok && tok->has_eos && id == tok->eos_id) goto done;
            for (size_t j = 0; j < n_stop; ++j)
                if (id == stops[j]) goto done;
            if (tok) {
                for (size_t j = 0; j < tok->n_eog; ++j)
                    if (id == tok->eog_ids[j]) goto done;
            }
            if (ids) ids[stats->produced] = id;
            /* The bonus/correction is last. A matching stop and all later
             * speculative rows must not count as accepted output tokens. */
            if (i + 1 < count) {
                ++stats->accepted;
                if (from_span) ++stats->span_accepted;
            }
            ++stats->produced;
            if (spans.index) spans.append(id);
            if (cb) {
                OcError e = decoder.emit(id, &more);
                if (e != OC_OK) return e;
                if (!more) goto done;
            }
            if (stats->produced == limit) goto done;
        }

        /* The last emitted token is the only one not yet in the target KV.
         * A block of n inputs yields at most n more outputs including bonus. */
        uint32_t block[OC_MUSE_MAX_CHUNK];
        block[0] = pending[count - 1];
        const size_t remaining = limit - stats->produced;
        /* Reuse the full verifier graph at a short output limit. Stop at
         * limit above; never speculate past the cache or a split change. */
        size_t budget = remaining;
        if (d && g->peer && stats->rounds && remaining < d->block &&
            pos + d->block <= g->n_ctx && (pos >= 2048 || pos + d->block <= 2048))
            budget = d->block;
        const size_t span = stats->produced >= spans.order ? spans.propose(block, budget) : 0;
        size_t n = span ? span : (d ? d->block : 1);
        if (n > budget) n = budget;
        /* Warp fallback and a pass straddling the split change both
         * require contiguous history rather than speculative addressing. */
        const bool can_branch = pos >= 32 && g->n_head / g->n_kv <= 16 &&
                                (pos >= 2048 || pos + n <= 2048);
        muse_tree::Tree tree;
        const muse_tree::Layout *layout = nullptr;
        if (!span && n > 1) {
            /* A long run of copies may have advanced past the draft ring. */
            if (pos >= d->window && cursor <= pos - d->window)
                cursor = pos - d->window + 1;
            while (cursor < pos) {
                size_t rows = pos - cursor;
                if (rows > d->ctx_batch) rows = d->ctx_batch;
                OcError e = draft_build_ctx_batch(g, cursor, rows);
                if (e != OC_OK) return e;
                cursor += rows;
            }
            muse_tree::Lattice lattice;
            OcError e = draft_propose(g, block[0], pos, &lattice, n);
            if (e != OC_OK) return e;
            if (can_branch) {
                tree.build(lattice, pos, (unsigned)n, block);
                n = tree.size;
                layout = &tree.layout;
            } else {
                unsigned prev = 0;
                for (unsigned i = 1; i < n; ++i) {
                    const float *scores = lattice.score[i-1][prev];
                    prev = 0;
                    for (unsigned j = 1; j < XL_TOPK; ++j)
                        if (scores[j] > scores[prev]) prev = j;
                    block[i] = lattice.token[i-1][prev];
                }
            }
        } else if (span == OC_MUSE_DRAFT_ROWS && can_branch) {
            /* A copy is a single path, so it can replay the same graph
             * without running the draft or compacting the result. */
            for (unsigned r = 0; r < n; ++r) {
                tree.layout.pos[r] = pos + r;
                for (unsigned i = 0; i <= r; ++i) tree.layout.path[r].row[i] = i;
            }
            layout = &tree.layout;
        }
        OcError e = target_forward_step(g, block, pos, n, n, layout);
        if (e != OC_OK) return e;
        written = pos + n > written ? pos + n : written;
        CUCHK(cudaMemcpy(pending, g->d_argmax, n * sizeof(uint32_t),
                         cudaMemcpyDeviceToHost));
        if (layout && !span) {
            muse_tree::Path path;
            count = tree.follow(block, pending, &path);
            if (path.row[count-1] != count-1) {
                k_commit_path<<<2*g->n_layer+1, 256>>>(g->d_caches, pos, path, count);
                CUCHK(cudaGetLastError());
            }
        } else {
            count = 1;
            while (count < n && pending[count - 1] == block[count]) ++count;
        }
        pos += count;
        ++stats->rounds;
        from_span = span != 0;
        if (from_span) {
            ++stats->span_rounds;
            spans.commit(count, n);
        }
        stats->proposed += n - 1;
        if (muse_trace())
            oc_log(OC_LOG_INFO, "trace: verify block=%zu accepted=%zu", n, count - 1);
    }
done:
    if (cb && more && decoder.sd.pending_len) cb("\xef\xbf\xbd", user);
    stats->decode = stats->rounds ? muse_now() - first : 0;
    if (tok && g->prefix) {
        memcpy(g->prefix + shared, prompt + shared, (n_prompt - shared) * sizeof(uint32_t));
        g->prefix_len = n_prompt;
        g->cached_tokens = shared;
        size_t cap = g->window + OC_MUSE_MAX_CHUNK - 1 + g->history;
        if (written > cap && written - cap > g->retained_from)
            g->retained_from = written - cap;
    }
    return OC_OK;
}

static double muse_tps(const MuseStats &s)
{
    return s.decode > 0 && s.produced > 1 ? (s.produced - 1) / s.decode : 0;
}

size_t oc_muse_gpu_cached_tokens(const OcMuseGpu *g)
{
    return g->cached_tokens;
}

OcError oc_muse_gpu_generate(OcMuseGpu *g, const OcTokenizer *tok,
                             const uint32_t *prompt, size_t n_prompt,
                             size_t max_tokens,
                             const uint32_t *stop_ids, size_t n_stop,
                             uint32_t *out_ids, size_t *out_len,
                             OcMuseTextFn text_cb, void *text_user)
{
    if (!out_len) return OC_ERR_INVALID_ARG;
    MuseStats stats = {};
    OcError e = muse_generate(g, tok, prompt, n_prompt, max_tokens, stop_ids,
                              n_stop, out_ids, text_cb, text_user, &stats);
    *out_len = stats.produced;
    if (e == OC_OK)
        oc_log(OC_LOG_INFO, "muse-gpu: prompt=%zu output=%zu cached=%zu prefill=%.4fs "
               "decode=%.4fs rounds=%zu accepted=%zu/%zu span_rounds=%zu "
               "span_accepted=%zu %.2f tok/s",
               n_prompt, stats.produced, g->cached_tokens, stats.prefill, stats.decode, stats.rounds,
               stats.accepted, stats.proposed, stats.span_rounds, stats.span_accepted,
               muse_tps(stats));
    return e;
}

OcError oc_muse_gpu_bench(OcMuseGpu *g, size_t n_prompt, size_t n_gen,
                          double *prefill_s, double *decode_s,
                          double *tps, double *accept_len)
{
    if (!g || !prefill_s || !decode_s || !tps || !n_prompt ||
        n_prompt >= g->n_ctx || n_gen > g->n_ctx - n_prompt - 1)
        return OC_ERR_INVALID_ARG;
    uint32_t *prompt = (uint32_t *)malloc(n_prompt * sizeof(uint32_t));
    if (!prompt) return OC_ERR_OOM;
    for (size_t i = 0; i < n_prompt; i++)
        prompt[i] = (uint32_t)((i * 7919u + 13u) % g->vocab);
    MuseStats stats = {};
    OcError e = muse_generate(g, NULL, prompt, n_prompt, n_gen + 1,
                              NULL, 0, NULL, NULL, NULL, &stats);
    free(prompt);
    if (e != OC_OK) return e;
    *prefill_s = stats.prefill;
    *decode_s = stats.decode;
    *tps = muse_tps(stats);
    if (accept_len) *accept_len = stats.rounds ?
        (double)(stats.produced - 1) / stats.rounds : 0.0;
    return OC_OK;
}
