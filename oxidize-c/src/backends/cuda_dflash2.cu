/*
 * cuda_dflash2.cu - device DFlash2 backbone and candidate tree.
 *
 * The draft checkpoint is a 5-layer Qwen3-style backbone (BF16) with no
 * embedding table and no lm_head: token identity arrives as raw target
 * embeddings, and draft logits come from the target's head. The target also
 * supplies fused context features (hidden states at a few decoder layers),
 * which this file projects into the draft K/V cache once per committed row.
 *
 * All work runs on the caller's stream. Narrow projections use the
 * target's integer MMA kernels; wide context uses BF16 cuBLAS with
 * FP32 accumulation. Draft precision affects which paths get proposed,
 * never which target token can be returned.
 */
#include "cuda_dflash2.h"
#include "cuda_verify.h"

#include "oxidize/dflash2.h"
#include "oxidize/log.h"
#include "oxidize/safetensors.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ─── Error handling ────────────────────────────────────────────────────── */

#define D2_CHECK(call)                                                       \
    do {                                                                     \
        cudaError_t _e = (call);                                             \
        if (_e != cudaSuccess) {                                             \
            oc_log_error("cuda_dflash2: %s failed: %s", #call,              \
                         cudaGetErrorString(_e));                             \
            return OC_ERR_BACKEND;                                          \
        }                                                                    \
    } while (0)

#define D2_BLAS(call)                                                       \
    do {                                                                    \
        cublasStatus_t _st = (call);                                        \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                 \
            oc_log_error("cuda_dflash2: %s failed (%d)", #call, (int)_st);  \
            return OC_ERR_BACKEND;                                         \
        }                                                                   \
    } while (0)

/* One 1024-logit partition per thread in the merge. */
#define D2_TOPK_THREADS 256
#define D2_VOCAB_TILE (4 * D2_TOPK_THREADS)
#define D2_NORM_THREADS 256
#define D2_CONV_THREADS 256
#define D2_APPEND_CHUNK 512

/* ─── Small device helpers ─────────────────────────────────────────────── */

__device__ __forceinline__ float d2_block_sum(float v, float *red)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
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

__device__ __forceinline__ float d2_silu(float x)
{
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d2_bf16f(__nv_bfloat16 v)
{
    return __bfloat162float(v);
}

/* ─── Elementwise kernels ──────────────────────────────────────────────── */

__global__ void k_d2_f32_to_bf16(const float *__restrict__ src,
                                 __nv_bfloat16 *__restrict__ dst, size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void k_d2_add(float *__restrict__ a, const float *__restrict__ b,
                         size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

__global__ void k_d2_silu_mul(float *__restrict__ gate,
                              const float *__restrict__ up, size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gate[i] = d2_silu(gate[i]) * up[i];
}

/* ─── RMSNorm ──────────────────────────────────────────────────────────── */

/* One block per row: out[r] = x[r] / rms(x[r]) * w. Aliasing out == x is
 * safe: the row is reduced before anything is written. */
__global__ void k_d2_rmsnorm_rows(const float *x,
                                  const float *__restrict__ w,
                                  float *out, uint32_t n,
                                  float eps)
{
    __shared__ float red[32];
    const float *xr = x + (size_t)blockIdx.x * n;
    float *orow = out + (size_t)blockIdx.x * n;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = d2_block_sum(ss, red);
    const float r = rsqrtf(ss / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
        orow[i] = xr[i] * r * w[i];
}

/* One block per head vector: in-place per-head RMSNorm with weight w[hd]. */
__global__ void k_d2_rmsnorm_heads(float *__restrict__ x,
                                   const float *__restrict__ w, uint32_t hd,
                                   float eps)
{
    __shared__ float red[32];
    float *xh = x + (size_t)blockIdx.x * hd;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x) ss += xh[i] * xh[i];
    ss = d2_block_sum(ss, red);
    const float r = rsqrtf(ss / (float)hd + eps);
    for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x)
        xh[i] = xh[i] * r * w[i];
}

/* Split-half RoPE over [rows, nheads, hd]: element d rotates with d + hd/2
 * at angle pos * freq[d], matching the CPU reference's freq table. */
__global__ void k_d2_rope(float *__restrict__ x,
                          const float *__restrict__ freq, uint32_t nheads,
                          uint32_t hd, int64_t pos0)
{
    const uint32_t row = blockIdx.x / nheads;
    const uint32_t h = blockIdx.x % nheads;
    const uint32_t half = hd / 2;
    const uint32_t d = threadIdx.x;
    if (d >= half) return;
    float *xh = x + ((size_t)row * nheads + h) * hd;
    const int64_t pos = pos0 + (int64_t)row;
    const float ang = (float)pos * freq[d];
    const float c = cosf(ang), s = sinf(ang);
    const float a = xh[d], b = xh[d + half];
    xh[d] = a * c - b * s;
    xh[d + half] = a * s + b * c;
}

/* Grouped dynamic causal conv (kernel taps in [0, ksz), block-local):
 *   out[i, c] = sum_t (base[t, c] + dyn[i, t, g(c)]) * x[i - t, c]
 * with x[i - t] treated as zero for i < t. dyn is one side of the kernel
 * projection: [len, dyn_stride] with side values at t*groups + g. */
__global__ void k_d2_grouped_conv(const float *__restrict__ x,
                                  const float *__restrict__ dyn,
                                  size_t dyn_stride,
                                  const float *__restrict__ base,
                                  uint32_t len, uint32_t hidden,
                                  uint32_t ksz, uint32_t gs, uint32_t groups,
                                  float *__restrict__ out)
{
    const uint32_t i = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len || c >= hidden) return;
    const uint32_t g = c / gs;
    float acc = 0.0f;
    for (uint32_t t = 0; t < ksz && t <= i; t++)
        acc += (base[t * hidden + c] + dyn[(size_t)i * dyn_stride + t * groups + g])
             * x[(size_t)(i - t) * hidden + c];
    out[(size_t)i * hidden + c] = acc;
}

/* ─── KV ring ──────────────────────────────────────────────────────────── */

/* Group the ring by KV head for strided batched attention. The n noise
 * rows follow the live slots, never overwrite committed keys, and are
 * always visible (including future masks). RoPE was applied before packing. */
__global__ void k_d2_ring_write(__nv_bfloat16 *rk, __nv_bfloat16 *rv,
                                const float *k, const float *v, unsigned hd,
                                unsigned stride, unsigned modulus, unsigned first)
{
    const unsigned slot = (first + blockIdx.y) % modulus;
    const unsigned src = (blockIdx.y * gridDim.x + blockIdx.x) * hd + threadIdx.x;
    const size_t dst = ((size_t)blockIdx.x * stride + slot) * hd + threadIdx.x;
    rk[dst] = __float2bfloat16_rn(k[src]);
    rv[dst] = __float2bfloat16_rn(v[src]);
}

/* Turn [time,kv,group,dim] into [kv,time,group,dim] and back. */
template<bool Pack, class T>
__global__ void k_d2_heads(const float *src, T *dst, unsigned group)
{
    const unsigned h = blockIdx.x, t = blockIdx.y;
    const unsigned normal = (t * gridDim.x + h) * blockDim.x + threadIdx.x;
    const unsigned grouped = ((h / group * gridDim.y + t) * group + h % group)
                           * blockDim.x + threadIdx.x;
    if constexpr (Pack) dst[grouped] = __float2bfloat16_rn(src[normal]);
    else dst[normal] = src[grouped];
}

__global__ void k_d2_softmax(float *scores, __nv_bfloat16 *prob, unsigned n,
                             unsigned group, unsigned saved, unsigned next,
                             unsigned window)
{
    const unsigned tid = threadIdx.x, row = (blockIdx.x / group) % n;
    const unsigned len = saved + n;
    const size_t base = (size_t)blockIdx.x * len;
    __shared__ float maxima[8], sums[8];
    float peak = -INFINITY;
    for (unsigned i = tid; i < len; i += blockDim.x) {
        /* Age 1 is the newest committed row. The sliding-window lower
         * bound advances with each query, even though noise is noncausal. */
        const unsigned age = (i < next ? next : next + window) - i;
        if (i < saved && age >= window - row) scores[base + i] = -INFINITY;
        peak = fmaxf(peak, scores[base + i]);
    }
    #pragma unroll
    for (unsigned d = 16; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
    if (!(tid % 32)) maxima[tid / 32] = peak;
    __syncthreads();
    peak = maxima[tid % 8];
    #pragma unroll
    for (unsigned d = 4; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
    float sum = 0;
    for (unsigned i = tid; i < len; i += blockDim.x) {
        const float p = expf(scores[base + i] - peak);
        scores[base + i] = p;
        sum += p;
    }
    const float inv = 1.f / d2_block_sum(sum, sums);
    for (unsigned i = tid; i < len; i += blockDim.x)
        prob[base + i] = __float2bfloat16_rn(scores[base + i] * inv);
}

/* ─── Selector ────────────────────────────────────────────────────────── */

/* Extract sorted local lists in parallel, then merge only their heads.
 * Ties choose the lower token id in both stages. All 256 threads see the
 * same winner so only its owner must advance. */
struct D2Best { float score; uint32_t token; };

__device__ __forceinline__ D2Best better(D2Best a, D2Best b)
{
    return b.score > a.score || (b.score == a.score && b.token < a.token) ? b : a;
}

__device__ __forceinline__ D2Best d2_winner(D2Best v)
{
    __shared__ D2Best shared[8];
    const unsigned lane = threadIdx.x & 31;
    #pragma unroll
    for (unsigned d = 16; d; d >>= 1)
        v = better(v, {__shfl_down_sync(~0u, v.score, d),
                       __shfl_down_sync(~0u, v.token, d)});
    if (!lane) shared[threadIdx.x / 32] = v;
    __syncthreads();
    v = shared[lane % 8];
    #pragma unroll
    for (unsigned d = 4; d; d >>= 1)
        v = better(v, {__shfl_xor_sync(~0u, v.score, d),
                       __shfl_xor_sync(~0u, v.token, d)});
    __syncthreads();
    return v;
}

__global__ void k_d2_candidates(const float *logits, unsigned vocab, unsigned k,
                                 float *values, unsigned *ids)
{
    const unsigned start = blockIdx.x * D2_VOCAB_TILE + threadIdx.x;
    const float *src = logits + blockIdx.y * vocab;
    D2Best a[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; i++) {
        const unsigned t = start + blockDim.x * i;
        a[i] = t < vocab ? D2Best{src[t], t} : D2Best{-INFINITY, ~0u};
    }
    const unsigned dest = (blockIdx.y * gridDim.x + blockIdx.x) * k;
    for (unsigned r = 0; r < k; r++) {
        const D2Best win = d2_winner(better(better(a[0], a[1]), better(a[2], a[3])));
        if (threadIdx.x == r) {
            values[dest + r] = win.score;
            ids[dest + r] = win.token;
        }
        #pragma unroll
        for (unsigned i = 0; i < 4; i++)
            if (a[i].token == win.token) a[i] = {-INFINITY, ~0u};
    }
}

__global__ void k_d2_merge(const float *values, const unsigned *ids,
                            unsigned blocks, unsigned k, unsigned *cand, float *unary)
{
    const unsigned start = (blockIdx.x * blocks + threadIdx.x) * k;
    unsigned i = 0;
    D2Best top = threadIdx.x < blocks ? D2Best{values[start], ids[start]}
                                      : D2Best{-INFINITY, ~0u};
    for (unsigned r = 0; r < k; r++) {
        const D2Best win = d2_winner(top);
        if (threadIdx.x == r) {
            cand[blockIdx.x * k + r] = win.token;
            unary[blockIdx.x * k + r] = win.score;
        }
        if (top.token == win.token && ++i < k) top = {values[start + i], ids[start + i]};
    }
}

/* Expand the most probable outstanding edge, not necessarily a child of
 * the last proposal. A parent's log probability upper-bounds every
 * descendant, so this best-first traversal always includes all ancestors.
 * One CTA keeps two pending edges per thread (16 parents x up to 32
 * successors). Different branches at one depth share the same hidden row,
 * but use their own predecessor codebook vector. */
__global__ void k_d2_tree(const float *proj, const __nv_bfloat16 *pred_cb,
                          const __nv_bfloat16 *succ_cb, const uint32_t *cand,
                          const float *unary, uint32_t anchor, unsigned n,
                          unsigned k, unsigned rank, uint32_t *ids, OcDraftTree *tree)
{
    const unsigned tid = threadIdx.x, row = tid / 16, col = tid % 16;
    const unsigned edge = tid / 8, lane = tid % 8;
    __shared__ float logp[32];
    D2Best lo = {-INFINITY, row * 32 + col}, hi = {-INFINITY, row * 32 + col + 16};
    float prefix = 0;
    if (!tid) {
        ids[0] = anchor;
        tree->depth[0] = tree->path[0][0] = 0;
    }
    __syncthreads();
    for (unsigned i = 0; i + 1 < n; i++) {
        const unsigned depth = tree->depth[i];
        float x = 0;
        if (edge < k) {
            const unsigned next = cand[depth * k + edge];
            for (unsigned r = lane; r < rank; r += 8)
                x += (d2_bf16f(pred_cb[ids[i] * rank + r]) * proj[depth * rank + r])
                   * d2_bf16f(succ_cb[next * rank + r]);
        }
        #pragma unroll
        for (unsigned d = 4; d; d >>= 1) x += __shfl_down_sync(~0u, x, d, 8);
        if (!lane) logp[edge] = edge < k ? x + unary[depth * k + edge] : -INFINITY;
        __syncthreads();
        if (tid < 32) {
            float m = logp[tid];
            #pragma unroll
            for (unsigned d = 16; d; d >>= 1)
                m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
            const float centered = logp[tid] - m;
            float sum = expf(centered);
            #pragma unroll
            for (unsigned d = 16; d; d >>= 1) sum += __shfl_xor_sync(~0u, sum, d);
            logp[tid] = prefix + centered - logf(sum);
        }
        __syncthreads();
        if (row == i) {
            lo.score = logp[col];
            hi.score = logp[col + 16];
        }
        D2Best win = d2_winner(better(lo, hi));
        if (lo.token == win.token) lo.score = -INFINITY;
        if (hi.token == win.token) hi.score = -INFINITY;
        prefix = win.score;
        const unsigned parent = win.token / 32, level = tree->depth[parent];
        if (tid <= level) tree->path[i + 1][tid] = tree->path[parent][tid];
        if (!tid) {
            tree->depth[i + 1] = level + 1;
            tree->path[i + 1][level + 1] = i + 1;
            ids[i + 1] = cand[level * k + win.token % 32];
        }
        __syncthreads();
    }
}

/* ─── Host structs ────────────────────────────────────────────────────── */

struct D2Projection {
    OcCudaWeight narrow;
    __nv_bfloat16 *wide;
};

typedef struct D2Layer {
    float *input_norm;             /* [H]    */
    float *post_norm;              /* [H]    */
    float *q_norm;                 /* [hd]   */
    float *k_norm;                 /* [hd]   */
    OcCudaWeight q_proj;           /* [nh*hd, H] */
    D2Projection k_proj, v_proj;   /* [nkv*hd, H] */
    OcCudaWeight o_proj;           /* [H, nh*hd] */
    D2Projection a_conv_proj;      /* [2*ksz*groups, H] */
    float *a_conv_base;             /* [2*ksz*H]  */
    OcCudaWeight gate, up, down;   /* [inter,H], [inter,H], [H,inter] */
    D2Projection m_conv_proj;      /* [2*ksz*groups, H] */
    float *m_conv_base;            /* [2*ksz*H]  */
    /* Sliding-window KV ring. */
    __nv_bfloat16 *ring_k;         /* [nkv, cap+B, hd] */
    __nv_bfloat16 *ring_v;         /* [nkv, cap+B, hd] */
    size_t total;                  /* monotonic write count */
} D2Layer;

struct OcCudaDraft {
    OcDFlash2Config cfg;
    cudaStream_t stream;
    cublasHandle_t blas;

    size_t H, inter, nh, nkv, hd, ksz, gs, groups, rank, top_k, vocab;
    size_t ntaps, block, cap;

    /* Top-level weights. */
    D2Projection fc;               /* [H, ntaps*H] */
    float *hidden_norm;            /* [H] */
    float *final_norm;             /* [H] */
    __nv_bfloat16 *pred_cb;        /* [vocab, rank] */
    __nv_bfloat16 *succ_cb;        /* [vocab, rank] */
    __nv_bfloat16 *sel_proj;       /* [rank, H] */
    float *rope_freq;              /* [hd/2] */
    D2Layer *layers;
    size_t n_layers;
    size_t weight_bytes;

    /* Per-step workspace (sized for OC_DFLASH2_MAX_BLOCK rows). */
    float *w_hidden;               /* [B, H] */
    float *w_normed;               /* [B, H] */
    float *w_conv_dyn;             /* [B, 2*ksz*groups] */
    float *w_conv_out;             /* [B, H] */
    float *w_q;                    /* [B, nh*hd] */
    float *w_attn;                 /* [B, nh*hd] */
    float *w_proj;                 /* [B, H] */
    float *w_kn;                   /* [B, nkv*hd] */
    float *w_vn;                   /* [B, nkv*hd] */
    float *w_gu;                   /* [B, inter] */
    float *w_up;                   /* [B, inter] */
    float *w_mlp;                  /* [B, H] */
    __nv_bfloat16 *w_xbf;          /* projection inputs or attention probabilities */
    size_t w_xbf_cap;
    float *w_last;                 /* [B, H] final-normed rows */
    float *w_proj_h;               /* [B, rank] */
    uint32_t *w_cand;              /* [B, top_k] */
    float *w_unary;                /* [B, top_k] */
    float *w_tkv;                  /* [B, threads, top_k] */
    uint32_t *w_tki;               /* [B, threads, top_k] */
    /* Context fusion workspace for oc_draft_append (chunk rows). */
    float *a_fused;                /* [chunk,H] on append, [nh*B,cap+B] scores on draft */
    float *a_k, *a_v;               /* [chunk, nkv*hd] */

    size_t last_rows;              /* rows of the latest forward */
    bool last_valid;               /* a committed position exists */
    int64_t last_pos;
};

/* ─── Workspace helpers ──────────────────────────────────────────────── */

static OcError d2_malloc(void **p, size_t bytes)
{
    *p = NULL;
    if (bytes == 0) return OC_OK;
    if (cudaMalloc(p, bytes) != cudaSuccess) {
        oc_log_error("cuda_dflash2: cudaMalloc(%zu bytes) failed: %s", bytes,
                     cudaGetErrorString(cudaGetLastError()));
        return OC_ERR_OOM;
    }
    return OC_OK;
}

static void d2_free(void *p)
{
    if (p) cudaFree(p);
}

/* Convert n F32 elements to the shared BF16 scratch and return it. The
 * buffer is consumed by the very next GEMM, so a single scratch is enough. */
static __nv_bfloat16 *d2_to_bf16(OcCudaDraft *d, const float *src, size_t n)
{
    if (n > d->w_xbf_cap) return NULL;
    const uint32_t block = 256;
    const uint32_t grid = (uint32_t)((n + block - 1) / block);
    k_d2_f32_to_bf16<<<grid, block, 0, d->stream>>>(src, d->w_xbf, n);
    /* A failed launch is sticky; report it now instead of letting the next
     * GEMM consume stale scratch. */
    return cudaGetLastError() == cudaSuccess ? d->w_xbf : NULL;
}

/* out[n_rows, rows] = W[rows, cols] @ x[n_rows, cols] in BF16 with F32
 * accumulation. `x` must already be BF16 (d2_to_bf16). */
static OcError d2_gemm(OcCudaDraft *d, const __nv_bfloat16 *w, size_t rows,
                       size_t cols, const __nv_bfloat16 *x, size_t n_rows,
                       float *out)
{
    if (n_rows == 0) return OC_OK;
    const float alpha = 1.0f, beta = 0.0f;
    D2_BLAS(cublasGemmEx(d->blas, CUBLAS_OP_T, CUBLAS_OP_N,
                         (int)rows, (int)n_rows, (int)cols,
                         &alpha, w, CUDA_R_16BF, (int)cols,
                         x, CUDA_R_16BF, (int)cols,
                         &beta, out, CUDA_R_32F, (int)rows,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return OC_OK;
}

/* ─── Weight loading ────────────────────────────────────────────────── */

static const OcSafetensorsTensor *d2_find(const OcSafetensorsFile *f,
                                         const char *name)
{
    const OcSafetensorsTensor *t = NULL;
    if (oc_safetensors_get_tensor(f, name, &t) != OC_OK) return NULL;
    return t;
}

static bool d2_tensor_elems(const OcSafetensorsTensor *t, size_t expect)
{
    size_t elems = 1;
    for (uint32_t i = 0; i < t->n_dims; i++) {
        if (t->shape[i] == 0 || elems > SIZE_MAX / (size_t)t->shape[i])
            return false;
        elems *= (size_t)t->shape[i];
    }
    return elems == expect;
}

/* Load a [rows, cols] BF16 (or F32) tensor into a device BF16 buffer. */
static OcError d2_load_mat(OcCudaDraft *d, const OcSafetensorsFile *f,
                           const char *name, __nv_bfloat16 **dst, size_t rows,
                           size_t cols)
{
    const OcSafetensorsTensor *t = d2_find(f, name);
    if (!t) {
        oc_log_error("cuda_dflash2: missing tensor %s", name);
        return OC_ERR_FORMAT;
    }
    size_t elems = rows * cols;
    if (t->n_dims != 2 || t->shape[0] != rows || t->shape[1] != cols ||
        !d2_tensor_elems(t, elems)) {
        oc_log_error("cuda_dflash2: shape mismatch for %s", name);
        return OC_ERR_FORMAT;
    }
    const void *raw = NULL;
    if (oc_safetensors_get_tensor_data(f, t, &raw) != OC_OK) return OC_ERR_FORMAT;
    OcError e = d2_malloc((void **)dst, elems * sizeof(__nv_bfloat16));
    if (e != OC_OK) return e;
    d->weight_bytes += elems * sizeof(__nv_bfloat16);
    if (strcmp(t->dtype, "BF16") == 0) {
        if (t->data_length != (uint64_t)elems * 2u) return OC_ERR_FORMAT;
        D2_CHECK(cudaMemcpyAsync(*dst, raw, elems * 2, cudaMemcpyHostToDevice,
                                 d->stream));
        return OC_OK;
    }
    if (strcmp(t->dtype, "F32") == 0) {
        if (t->data_length != (uint64_t)elems * 4u) return OC_ERR_FORMAT;
        float *tmp = NULL;
        e = d2_malloc((void **)&tmp, elems * sizeof(float));
        if (e != OC_OK) return e;
        if (cudaMemcpyAsync(tmp, raw, elems * 4, cudaMemcpyHostToDevice,
                            d->stream) != cudaSuccess) {
            d2_free(tmp);
            return OC_ERR_BACKEND;
        }
        /* Directly into the destination: the shared conversion scratch is
         * far smaller than the largest weight (fc). */
        const uint32_t block = 256;
        const uint32_t grid = (uint32_t)((elems + block - 1) / block);
        k_d2_f32_to_bf16<<<grid, block, 0, d->stream>>>(tmp, *dst, elems);
        if (cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(d->stream) != cudaSuccess) {
            d2_free(tmp);
            return OC_ERR_BACKEND;
        }
        d2_free(tmp);
        return OC_OK;
    }
    oc_log_error("cuda_dflash2: %s has unsupported dtype %s", name, t->dtype);
    return OC_ERR_FORMAT;
}

/* Load a vector into F32 device memory (BF16 or F32 source). */
static OcError d2_load_vec(OcCudaDraft *d, const OcSafetensorsFile *f,
                           const char *name, float **dst, size_t n)
{
    const OcSafetensorsTensor *t = d2_find(f, name);
    if (!t) {
        oc_log_error("cuda_dflash2: missing tensor %s", name);
        return OC_ERR_FORMAT;
    }
    if (!d2_tensor_elems(t, n)) {
        oc_log_error("cuda_dflash2: shape mismatch for %s", name);
        return OC_ERR_FORMAT;
    }
    const void *raw = NULL;
    if (oc_safetensors_get_tensor_data(f, t, &raw) != OC_OK) return OC_ERR_FORMAT;
    float *host = (float *)malloc(n * sizeof(float));
    if (!host) return OC_ERR_OOM;
    if (strcmp(t->dtype, "BF16") == 0) {
        if (t->data_length != (uint64_t)n * 2u) { free(host); return OC_ERR_FORMAT; }
        const uint16_t *src = (const uint16_t *)raw;
        for (size_t i = 0; i < n; i++) {
            const uint32_t bits = (uint32_t)src[i] << 16;
            memcpy(&host[i], &bits, 4);
        }
    } else if (strcmp(t->dtype, "F32") == 0) {
        if (t->data_length != (uint64_t)n * 4u) { free(host); return OC_ERR_FORMAT; }
        memcpy(host, raw, n * 4);
    } else {
        free(host);
        return OC_ERR_FORMAT;
    }
    OcError e = d2_malloc((void **)dst, n * sizeof(float));
    if (e == OC_OK) {
        e = (cudaMemcpyAsync(*dst, host, n * sizeof(float),
                             cudaMemcpyHostToDevice, d->stream) == cudaSuccess)
            ? OC_OK : OC_ERR_BACKEND;
        /* `host` is freed below, so the copy must have consumed it. */
        if (cudaStreamSynchronize(d->stream) != cudaSuccess && e == OC_OK)
            e = OC_ERR_BACKEND;
    }
    free(host);
    d->weight_bytes += n * sizeof(float);
    return e;
}

/* Stage one matrix at a time. Only context fusion and K/V need both
 * representations: hundreds of context rows vs. one short proposal. */
static OcError d2_load_narrow(OcCudaDraft *d, const OcSafetensorsFile *f,
                              const char *name, OcCudaWeight *w, size_t rows,
                              size_t cols, __nv_bfloat16 **wide = nullptr)
{
    __nv_bfloat16 *tmp = nullptr;
    OcError e = d2_load_mat(d, f, name, &tmp, rows, cols);
    if (e == OC_OK) {
        if (!oc_verify_quantize_draft(w, tmp, rows, cols, d->stream)) e = OC_ERR_BACKEND;
        d->weight_bytes += rows * w->row_bytes;
        if (wide) {
            *wide = tmp;
            return e;
        }
        d->weight_bytes -= rows * cols * sizeof(*tmp);
    }
    d2_free(tmp);
    return e;
}

static OcError d2_load_conv(OcCudaDraft *d, const OcSafetensorsFile *f, const char *name,
                            D2Projection *proj, size_t rows, size_t cols)
{
    /* Group counts need not fill an MMA tile. */
    if (rows % 16) return d2_load_mat(d, f, name, &proj->wide, rows, cols);
    return d2_load_narrow(d, f, name, &proj->narrow, rows, cols);
}

static void d2_free_projection(D2Projection &p)
{
    d2_free(p.narrow.data);
    d2_free(p.wide);
}

static OcError d2_load_weights(OcCudaDraft *d, const char *path)
{
    OcSafetensorsFile f;
    OcError e = oc_safetensors_open(path, &f);
    if (e != OC_OK) {
        oc_log_error("cuda_dflash2: cannot open %s", path);
        return e;
    }
    const size_t H = d->H, inter = d->inter, nh = d->nh, nkv = d->nkv;
    const size_t hd = d->hd, ksz = d->ksz, groups = d->groups;
    const size_t rank = d->rank, vocab = d->vocab;
    const size_t qrows = nh * hd, kvrows = nkv * hd;

    e = d2_load_narrow(d, &f, "fc.weight", &d->fc.narrow, H, d->ntaps * H, &d->fc.wide);
    if (e == OC_OK) e = d2_load_vec(d, &f, "hidden_norm.weight", &d->hidden_norm, H);
    if (e == OC_OK) e = d2_load_vec(d, &f, "norm.weight", &d->final_norm, H);
    if (e == OC_OK)
        e = d2_load_mat(d, &f, "candidate_selector.predecessor_codebook",
                        &d->pred_cb, vocab, rank);
    if (e == OC_OK)
        e = d2_load_mat(d, &f, "candidate_selector.successor_codebook",
                        &d->succ_cb, vocab, rank);
    if (e == OC_OK)
        e = d2_load_mat(d, &f, "candidate_selector.hidden_projection.weight",
                        &d->sel_proj, rank, H);

    for (size_t li = 0; e == OC_OK && li < d->n_layers; li++) {
        D2Layer *L = &d->layers[li];
        char name[160];
        snprintf(name, sizeof(name), "layers.%zu.input_layernorm.weight", li);
        e = d2_load_vec(d, &f, name, &L->input_norm, H);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.post_attention_layernorm.weight", li);
        e = d2_load_vec(d, &f, name, &L->post_norm, H);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.self_attn.q_proj.weight", li);
        e = d2_load_narrow(d, &f, name, &L->q_proj, qrows, H);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.self_attn.k_proj.weight", li);
        e = d2_load_narrow(d, &f, name, &L->k_proj.narrow, kvrows, H, &L->k_proj.wide);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.self_attn.v_proj.weight", li);
        e = d2_load_narrow(d, &f, name, &L->v_proj.narrow, kvrows, H, &L->v_proj.wide);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.self_attn.o_proj.weight", li);
        e = d2_load_narrow(d, &f, name, &L->o_proj, H, qrows);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.self_attn.q_norm.weight", li);
        e = d2_load_vec(d, &f, name, &L->q_norm, hd);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.self_attn.k_norm.weight", li);
        e = d2_load_vec(d, &f, name, &L->k_norm, hd);
        if (e != OC_OK) break;

        snprintf(name, sizeof(name), "layers.%zu.attention_conv.base_kernel", li);
        e = d2_load_vec(d, &f, name, &L->a_conv_base, 2 * ksz * H);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name),
                 "layers.%zu.attention_conv.kernel_projection.weight", li);
        e = d2_load_conv(d, &f, name, &L->a_conv_proj, 2 * ksz * groups, H);
        if (e != OC_OK) break;

        snprintf(name, sizeof(name), "layers.%zu.mlp.gate_proj.weight", li);
        e = d2_load_narrow(d, &f, name, &L->gate, inter, H);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.mlp.up_proj.weight", li);
        e = d2_load_narrow(d, &f, name, &L->up, inter, H);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.mlp.down_proj.weight", li);
        e = d2_load_narrow(d, &f, name, &L->down, H, inter);
        if (e != OC_OK) break;

        snprintf(name, sizeof(name), "layers.%zu.mlp_conv.base_kernel", li);
        e = d2_load_vec(d, &f, name, &L->m_conv_base, 2 * ksz * H);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name),
                 "layers.%zu.mlp_conv.kernel_projection.weight", li);
        e = d2_load_conv(d, &f, name, &L->m_conv_proj, 2 * ksz * groups, H);
    }

    /* Every copy above is asynchronous from mmap'd host memory; the mapping
     * is released only after the stream has consumed it. */
    if (cudaStreamSynchronize(d->stream) != cudaSuccess && e == OC_OK)
        e = OC_ERR_BACKEND;
    oc_safetensors_close(&f);
    return e;
}

/* ─── Config validation and allocation ───────────────────────────────── */

static OcError d2_validate_config(OcCudaDraft *d)
{
    const OcDFlash2Config *c = &d->cfg;
    const size_t H = c->hidden_size;
    if (H == 0 || c->intermediate_size == 0 || c->num_hidden_layers == 0 ||
        c->num_hidden_layers > OC_DFLASH2_MAX_LAYERS ||
        c->num_attention_heads == 0 || c->num_key_value_heads == 0 ||
        c->num_attention_heads % c->num_key_value_heads != 0 ||
        H % 256 || c->intermediate_size % 256 ||
        (c->num_attention_heads * c->head_dim) % 256 ||
        c->head_dim == 0 || c->head_dim > 256 || c->head_dim % 32 ||
        c->n_target_layer_ids == 0 ||
        c->n_target_layer_ids > OC_DFLASH2_MAX_TARGET_LAYERS ||
        c->conv_kernel_size == 0 || c->conv_group_size == 0 ||
        H % c->conv_group_size != 0 ||
        c->block_size == 0 || c->block_size > OC_DFLASH2_MAX_BLOCK ||
        c->selector_top_k == 0 || c->selector_top_k > OC_DFLASH2_MAX_TOP_K ||
        c->vocab_size < c->selector_top_k || c->vocab_size > D2_TOPK_THREADS * D2_VOCAB_TILE ||
        c->sliding_window < c->block_size || c->sliding_window > INT32_MAX ||
        c->selector_rank == 0 || c->selector_rank > OC_DFLASH2_RANK ||
        !(c->rms_norm_eps > 0.0f) || !(c->rope_theta > 0.0f)) {
        oc_log_error("cuda_dflash2: invalid draft config");
        return OC_ERR_FORMAT;
    }
    d->H = H;
    d->inter = c->intermediate_size;
    d->nh = c->num_attention_heads;
    d->nkv = c->num_key_value_heads;
    d->hd = c->head_dim;
    d->ksz = c->conv_kernel_size;
    d->gs = c->conv_group_size;
    d->groups = H / c->conv_group_size;
    d->rank = c->selector_rank;
    d->top_k = c->selector_top_k;
    d->vocab = c->vocab_size;
    d->ntaps = c->n_target_layer_ids;
    d->block = c->block_size;
    d->cap = c->sliding_window;
    d->n_layers = c->num_hidden_layers;

    /* cuBLAS takes int dimensions. */
    const size_t max_dim = (size_t)0x7fffffff;
    if (H > max_dim || d->inter > max_dim || d->ntaps * H > max_dim ||
        d->nh * d->hd > max_dim || d->nkv * d->hd > max_dim ||
        d->groups * 2 * d->ksz > max_dim || d->cap + d->block > max_dim ||
        d->rank > max_dim || d->vocab > max_dim) {
        oc_log_error("cuda_dflash2: draft dimensions exceed int range");
        return OC_ERR_FORMAT;
    }
    return OC_OK;
}

static OcError d2_alloc(OcCudaDraft *d)
{
    const size_t B = d->block;
    const size_t H = d->H, vec = d->nkv * d->hd, qd = d->nh * d->hd;
    const size_t inter = d->inter, k = d->top_k;

    /* BF16 cuBLAS GEMM needs Ampere or newer. */
    int dev = 0;
    cudaDeviceProp prop;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, dev) != cudaSuccess ||
        prop.major < 8 || !oc_verify_supported()) {
        oc_log_error("cuda_dflash2: need an Ampere or newer GPU and CUDA build");
        return OC_ERR_BACKEND;
    }
    D2_BLAS(cublasCreate(&d->blas));
    D2_BLAS(cublasSetStream(d->blas, d->stream));

    d->layers = (D2Layer *)calloc(d->n_layers, sizeof(D2Layer));
    if (!d->layers) return OC_ERR_OOM;
    const size_t ring_elems = (d->cap + B) * vec;
    for (size_t li = 0; li < d->n_layers; li++) {
        D2Layer *L = &d->layers[li];
        OcError e = d2_malloc((void **)&L->ring_k, ring_elems * sizeof(*L->ring_k));
        if (e == OC_OK) e = d2_malloc((void **)&L->ring_v, ring_elems * sizeof(*L->ring_v));
        if (e != OC_OK) return e;
    }

    float *freq = (float *)malloc((d->hd / 2) * sizeof(float));
    if (!freq) return OC_ERR_OOM;
    for (size_t i = 0; i < d->hd / 2; i++)
        freq[i] = powf(d->cfg.rope_theta, -((float)i / (float)(d->hd / 2)));
    float *rf = NULL;
    OcError e = d2_malloc((void **)&rf, (d->hd / 2) * sizeof(float));
    if (e == OC_OK &&
        cudaMemcpyAsync(rf, freq, (d->hd / 2) * sizeof(float),
                        cudaMemcpyHostToDevice, d->stream) != cudaSuccess) {
        d2_free(rf);
        e = OC_ERR_BACKEND;
    }
    free(freq);
    if (e != OC_OK) return e;
    d->rope_freq = rf;

    /* Narrow integer projections reuse this arena, including tail padding. */
    const size_t xrows = (B + 15u) & ~size_t(15);
    size_t xbf_cap = xrows * max(max(inter, H), qd);
    if (D2_APPEND_CHUNK * d->ntaps * H > xbf_cap)
        xbf_cap = D2_APPEND_CHUNK * d->ntaps * H;
    const size_t scores = B * d->nh * (d->cap + B);
    xbf_cap = max(xbf_cap, scores);
    d->w_xbf_cap = xbf_cap;

#define D2_ALLOC(field, count, type)                                          \
    do {                                                                     \
        e = d2_malloc((void **)&(d->field), (count) * sizeof(type));          \
        if (e != OC_OK) return e;                                             \
    } while (0)

    D2_ALLOC(w_hidden, B * H, float);
    D2_ALLOC(w_normed, B * H, float);
    D2_ALLOC(w_conv_dyn, B * 2 * d->ksz * d->groups, float);
    D2_ALLOC(w_conv_out, B * H, float);
    D2_ALLOC(w_q, B * qd, float);
    D2_ALLOC(w_attn, B * qd, float);
    D2_ALLOC(w_proj, B * H, float);
    D2_ALLOC(w_kn, B * vec, float);
    D2_ALLOC(w_vn, B * vec, float);
    D2_ALLOC(w_gu, B * inter, float);
    D2_ALLOC(w_up, B * inter, float);
    D2_ALLOC(w_mlp, B * H, float);
    D2_ALLOC(w_xbf, xbf_cap, __nv_bfloat16);
    D2_ALLOC(w_last, B * H, float);
    D2_ALLOC(w_proj_h, B * d->rank, float);
    D2_ALLOC(w_cand, B * k, uint32_t);
    D2_ALLOC(w_unary, B * k, float);
    D2_ALLOC(w_tkv, B * D2_TOPK_THREADS * k, float);
    D2_ALLOC(w_tki, B * D2_TOPK_THREADS * k, uint32_t);
    D2_ALLOC(a_fused, max(D2_APPEND_CHUNK * H, scores), float);
    D2_ALLOC(a_k, D2_APPEND_CHUNK * vec, float);
    D2_ALLOC(a_v, D2_APPEND_CHUNK * vec, float);
#undef D2_ALLOC
    return OC_OK;
}

/* ─── Public API ─────────────────────────────────────────────────────── */

OcError oc_draft_create(OcCudaDraft **out, const char *weights,
                        const char *config, cudaStream_t stream)
{
    if (!out || !weights || !config) return OC_ERR_INVALID_ARG;
    *out = NULL;
    OcCudaDraft *d = (OcCudaDraft *)calloc(1, sizeof(*d));
    if (!d) return OC_ERR_OOM;
    d->stream = stream;

    OcError e = oc_dflash2_config_load(&d->cfg, config);
    if (e == OC_OK) e = d2_validate_config(d);
    if (e == OC_OK) e = d2_alloc(d);
    if (e == OC_OK) e = d2_load_weights(d, weights);
    if (e != OC_OK) {
        oc_draft_destroy(d);
        return e;
    }
    oc_log_info("cuda: DFlash2 Q4/BF16 draft ready (hidden=%zu layers=%zu taps=%zu "
                "block=%zu window=%zu weights=%.2f GiB)",
                d->H, d->n_layers, d->ntaps, d->block, d->cfg.sliding_window,
                (double)d->weight_bytes / (1024.0 * 1024.0 * 1024.0));
    *out = d;
    return OC_OK;
}

void oc_draft_destroy(OcCudaDraft *d)
{
    if (!d) return;
    d2_free_projection(d->fc); d2_free(d->hidden_norm); d2_free(d->final_norm);
    d2_free(d->pred_cb); d2_free(d->succ_cb); d2_free(d->sel_proj);
    d2_free(d->rope_freq);
    for (size_t li = 0; d->layers && li < d->n_layers; li++) {
        D2Layer *L = &d->layers[li];
        d2_free(L->input_norm); d2_free(L->post_norm);
        d2_free(L->q_norm); d2_free(L->k_norm);
        d2_free(L->q_proj.data);
        d2_free_projection(L->k_proj); d2_free_projection(L->v_proj);
        d2_free(L->o_proj.data);
        d2_free_projection(L->a_conv_proj); d2_free(L->a_conv_base);
        d2_free(L->gate.data); d2_free(L->up.data); d2_free(L->down.data);
        d2_free_projection(L->m_conv_proj); d2_free(L->m_conv_base);
        d2_free(L->ring_k); d2_free(L->ring_v);
    }
    free(d->layers);
    d2_free(d->w_hidden); d2_free(d->w_normed); d2_free(d->w_conv_dyn);
    d2_free(d->w_conv_out); d2_free(d->w_q); d2_free(d->w_attn);
    d2_free(d->w_proj); d2_free(d->w_kn); d2_free(d->w_vn);
    d2_free(d->w_gu); d2_free(d->w_up); d2_free(d->w_mlp);
    d2_free(d->w_xbf); d2_free(d->w_last); d2_free(d->w_proj_h);
    d2_free(d->w_cand); d2_free(d->w_unary); d2_free(d->w_tkv);
    d2_free(d->w_tki); d2_free(d->a_fused); d2_free(d->a_k);
    d2_free(d->a_v);
    if (d->blas) cublasDestroy(d->blas);
    free(d);
}

const OcDFlash2Config *oc_draft_config(const OcCudaDraft *draft)
{
    return draft ? &draft->cfg : NULL;
}

/* ─── Context append ───────────────────────────────────────────────── */

static OcError d2_project(OcCudaDraft *d, const D2Projection &p, const float *src,
                          size_t rows, size_t cols, size_t n, float *out)
{
    if (p.narrow.data && (n <= OC_DRAFT_SLOTS || !p.wide)) {
        if (!oc_verify_inputs(src, d->w_xbf, n, cols, d->stream) ||
            !oc_verify_project(&p.narrow, d->w_xbf, out, n, d->stream))
            return OC_ERR_BACKEND;
        return OC_OK;
    }
    __nv_bfloat16 *xb = d2_to_bf16(d, src, n * cols);
    if (!xb) return OC_ERR_INVALID_ARG;
    return d2_gemm(d, p.wide, rows, cols, xb, n, out);
}

/* Fuse `n` concatenated target rows into per-row context features:
 *   fused = hidden_norm( fc @ concat ), per row.
 * `src` is [n, ntaps*H] F32 on device. */
static OcError d2_fuse_context(OcCudaDraft *d, const float *src, size_t n)
{
    const size_t H = d->H;
    OcError e = d2_project(d, d->fc, src, H, d->ntaps * H, n, d->a_fused);
    if (e != OC_OK) return e;
    k_d2_rmsnorm_rows<<<(uint32_t)n, D2_NORM_THREADS,
                        D2_NORM_THREADS * sizeof(float), d->stream>>>(
        d->a_fused, d->hidden_norm, d->a_fused, (uint32_t)H, d->cfg.rms_norm_eps);
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

OcError oc_draft_append(OcCudaDraft *d, const float *d_concat,
                        uint32_t first_pos, uint32_t n)
{
    if (!d || !d_concat || n == 0 || n > d->cap) return OC_ERR_INVALID_ARG;
    if ((uint64_t)first_pos + n > (uint64_t)INT32_MAX) return OC_ERR_INVALID_ARG;

    /* A fresh sequence: explicit (first_pos 0), implicit (the rows do not
     * continue the last committed position, e.g. a new shorter prompt on a
     * reused handle), or a whole-window re-seed (a new prefill hands over the
     * last window rows, possibly at the same position an old session ended).
     * The rings restart empty, so the first append may start anywhere. */
    if (first_pos == 0 || n >= d->cfg.sliding_window ||
        (d->last_valid && first_pos != (uint32_t)(d->last_pos + 1))) {
        for (size_t li = 0; li < d->n_layers; li++) d->layers[li].total = 0;
        d->last_valid = false;
    }

    const size_t H = d->H, vec = d->nkv * d->hd, hd = d->hd;
    for (uint32_t base = 0; base < n; base += D2_APPEND_CHUNK) {
        const size_t cn = (n - base) < D2_APPEND_CHUNK ? (n - base) : D2_APPEND_CHUNK;
        const uint32_t p0 = first_pos + base;
        OcError e = d2_fuse_context(d, d_concat + (size_t)base * d->ntaps * H, cn);
        if (e != OC_OK) return e;
        const bool narrow = cn <= OC_DRAFT_SLOTS;
        if (narrow) {
            if (!oc_verify_inputs(d->a_fused, d->w_xbf, cn, H, d->stream))
                return OC_ERR_BACKEND;
        } else if (!d2_to_bf16(d, d->a_fused, cn * H)) {
            return OC_ERR_INVALID_ARG;
        }
        for (size_t li = 0; li < d->n_layers; li++) {
            D2Layer *L = &d->layers[li];
            if (narrow) {
                if (!oc_verify_kv(&L->k_proj.narrow, &L->v_proj.narrow, d->w_xbf,
                                  d->a_k, d->a_v, cn, d->stream))
                    return OC_ERR_BACKEND;
            } else {
                e = d2_gemm(d, L->k_proj.wide, vec, H, d->w_xbf, cn, d->a_k);
                if (e == OC_OK) e = d2_gemm(d, L->v_proj.wide, vec, H, d->w_xbf, cn, d->a_v);
                if (e != OC_OK) return e;
            }
            k_d2_rmsnorm_heads<<<(uint32_t)(cn * d->nkv), (uint32_t)hd, 0,
                                 d->stream>>>(d->a_k, L->k_norm, (uint32_t)hd,
                                              d->cfg.rms_norm_eps);
            k_d2_rope<<<(uint32_t)(cn * d->nkv), (uint32_t)(hd / 2), 0,
                        d->stream>>>(d->a_k, d->rope_freq, (uint32_t)d->nkv,
                                     (uint32_t)hd, (int64_t)p0);
            k_d2_ring_write<<<dim3(d->nkv, cn), hd, 0, d->stream>>>(
                L->ring_k, L->ring_v, d->a_k, d->a_v, hd,
                d->cap + d->block, d->cap, L->total % d->cap);
            L->total += cn;
        }
    }
    d->last_pos = (int64_t)first_pos + (int64_t)n - 1;
    d->last_valid = true;
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

/* ─── Draft forward ───────────────────────────────────────────────── */

/* One GEMM per KV head, with all sibling query heads and mask positions
 * as columns. The bounded assistant window keeps the score tile small. */
static OcError d2_attention(OcCudaDraft *d, const D2Layer *L, uint32_t n)
{
    const unsigned group = d->nh / d->nkv, rows = n * group, hd = d->hd;
    const unsigned saved = min(L->total, d->cap), len = saved + n;
    const unsigned stride = d->cap + d->block;
    const size_t kv = (size_t)stride * hd, q = (size_t)rows * hd, scores = (size_t)rows * len;
    const float scale = 1.f / sqrtf((float)hd), one = 1.f, zero = 0.f;
    k_d2_ring_write<<<dim3(d->nkv, n), hd, 0, d->stream>>>(
        L->ring_k, L->ring_v, d->w_kn, d->w_vn, hd, stride, stride, saved);
    k_d2_heads<true><<<dim3(d->nh, n), hd, 0, d->stream>>>(d->w_q, d->w_xbf, group);
    D2_BLAS(cublasGemmStridedBatchedEx(d->blas, CUBLAS_OP_T, CUBLAS_OP_N,
        len, rows, hd, &scale, L->ring_k, CUDA_R_16BF, hd, kv,
        d->w_xbf, CUDA_R_16BF, hd, q, &zero, d->a_fused, CUDA_R_32F, len, scores,
        d->nkv, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    k_d2_softmax<<<n * d->nh, 256, 0, d->stream>>>(
        d->a_fused, d->w_xbf, n, group, saved, L->total % d->cap, d->cap);
    D2_BLAS(cublasGemmStridedBatchedEx(d->blas, CUBLAS_OP_N, CUBLAS_OP_N,
        hd, rows, len, &one, L->ring_v, CUDA_R_16BF, hd, kv,
        d->w_xbf, CUDA_R_16BF, len, scores, &zero, d->w_q, CUDA_R_32F, hd, q,
        d->nkv, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    k_d2_heads<false><<<dim3(d->nh, n), hd, 0, d->stream>>>(d->w_q, d->w_attn, group);
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

OcError oc_draft_forward(OcCudaDraft *d, const float *d_noise, uint32_t pos,
                         uint32_t n, float *d_hidden)
{
    if (!d || !d_noise || !d_hidden || n == 0 || n > d->block || n > d->cap)
        return OC_ERR_INVALID_ARG;
    if (d->last_valid && (int64_t)pos != d->last_pos + 1) return OC_ERR_INVALID_ARG;

    const size_t H = d->H, inter = d->inter, nh = d->nh, nkv = d->nkv;
    const size_t hd = d->hd, ksz = d->ksz, gs = d->gs, groups = d->groups;
    const size_t qd = nh * hd, vec = nkv * hd;
    const float eps = d->cfg.rms_norm_eps;
    cudaStream_t s = d->stream;
    d->last_rows = 0;

    D2_CHECK(cudaMemcpyAsync(d->w_hidden, d_noise, n * H * sizeof(float),
                             cudaMemcpyDeviceToDevice, s));

    for (size_t li = 0; li < d->n_layers; li++) {
        D2Layer *L = &d->layers[li];

        /* ── Attention block ─────────────────────────────────────── */
        k_d2_rmsnorm_rows<<<n, D2_NORM_THREADS, D2_NORM_THREADS * sizeof(float), s>>>(
            d->w_hidden, L->input_norm, d->w_normed, (uint32_t)H, eps);
        OcError e = d2_project(d, L->a_conv_proj, d->w_normed, 2 * ksz * groups,
                               H, n, d->w_conv_dyn);
        if (e != OC_OK) return e;
        k_d2_grouped_conv<<<dim3((uint32_t)((H + D2_CONV_THREADS - 1) / D2_CONV_THREADS),
                                (uint32_t)n), D2_CONV_THREADS, 0, s>>>(
            d->w_normed, d->w_conv_dyn, 2 * ksz * groups, L->a_conv_base,
            n, (uint32_t)H, (uint32_t)ksz, (uint32_t)gs, (uint32_t)groups,
            d->w_conv_out);

        /* Pack the convolved input once for all three projections. */
        if (!oc_verify_inputs(d->w_conv_out, d->w_xbf, n, H, s) ||
            !oc_verify_project(&L->q_proj, d->w_xbf, d->w_q, n, s) ||
            !oc_verify_kv(&L->k_proj.narrow, &L->v_proj.narrow, d->w_xbf,
                          d->w_kn, d->w_vn, n, s))
            return OC_ERR_BACKEND;

        k_d2_rmsnorm_heads<<<(uint32_t)(n * nh), (uint32_t)hd, 0, s>>>(
            d->w_q, L->q_norm, (uint32_t)hd, eps);
        k_d2_rmsnorm_heads<<<(uint32_t)(n * nkv), (uint32_t)hd, 0, s>>>(
            d->w_kn, L->k_norm, (uint32_t)hd, eps);
        k_d2_rope<<<(uint32_t)(n * nh), (uint32_t)(hd / 2), 0, s>>>(
            d->w_q, d->rope_freq, (uint32_t)nh, (uint32_t)hd, (int64_t)pos);
        k_d2_rope<<<(uint32_t)(n * nkv), (uint32_t)(hd / 2), 0, s>>>(
            d->w_kn, d->rope_freq, (uint32_t)nkv, (uint32_t)hd, (int64_t)pos);

        e = d2_attention(d, L, n);
        if (e != OC_OK) return e;

        if (!oc_verify_inputs(d->w_attn, d->w_xbf, n, qd, s) ||
            !oc_verify_project(&L->o_proj, d->w_xbf, d->w_proj, n, s))
            return OC_ERR_BACKEND;
        k_d2_grouped_conv<<<dim3((uint32_t)((H + D2_CONV_THREADS - 1) / D2_CONV_THREADS),
                                (uint32_t)n), D2_CONV_THREADS, 0, s>>>(
            d->w_proj, d->w_conv_dyn + ksz * groups, 2 * ksz * groups,
            L->a_conv_base + ksz * H, n, (uint32_t)H, (uint32_t)ksz,
            (uint32_t)gs, (uint32_t)groups, d->w_conv_out);
        k_d2_add<<<(uint32_t)((n * H + 255) / 256), 256, 0, s>>>(
            d->w_hidden, d->w_conv_out, n * H);

        /* ── MLP block ──────────────────────────────────────────── */
        k_d2_rmsnorm_rows<<<n, D2_NORM_THREADS, D2_NORM_THREADS * sizeof(float), s>>>(
            d->w_hidden, L->post_norm, d->w_normed, (uint32_t)H, eps);
        e = d2_project(d, L->m_conv_proj, d->w_normed, 2 * ksz * groups,
                       H, n, d->w_conv_dyn);
        if (e != OC_OK) return e;
        k_d2_grouped_conv<<<dim3((uint32_t)((H + D2_CONV_THREADS - 1) / D2_CONV_THREADS),
                                (uint32_t)n), D2_CONV_THREADS, 0, s>>>(
            d->w_normed, d->w_conv_dyn, 2 * ksz * groups, L->m_conv_base,
            n, (uint32_t)H, (uint32_t)ksz, (uint32_t)gs, (uint32_t)groups,
            d->w_conv_out);

        if (!oc_verify_inputs(d->w_conv_out, d->w_xbf, n, H, s) ||
            !oc_verify_project(&L->gate, d->w_xbf, d->w_gu, n, s) ||
            !oc_verify_project(&L->up, d->w_xbf, d->w_up, n, s))
            return OC_ERR_BACKEND;
        k_d2_silu_mul<<<(uint32_t)((n * inter + 255) / 256), 256, 0, s>>>(
            d->w_gu, d->w_up, n * inter);

        if (!oc_verify_inputs(d->w_gu, d->w_xbf, n, inter, s) ||
            !oc_verify_project(&L->down, d->w_xbf, d->w_mlp, n, s))
            return OC_ERR_BACKEND;
        k_d2_grouped_conv<<<dim3((uint32_t)((H + D2_CONV_THREADS - 1) / D2_CONV_THREADS),
                                (uint32_t)n), D2_CONV_THREADS, 0, s>>>(
            d->w_mlp, d->w_conv_dyn + ksz * groups, 2 * ksz * groups,
            L->m_conv_base + ksz * H, n, (uint32_t)H, (uint32_t)ksz,
            (uint32_t)gs, (uint32_t)groups, d->w_conv_out);
        k_d2_add<<<(uint32_t)((n * H + 255) / 256), 256, 0, s>>>(
            d->w_hidden, d->w_conv_out, n * H);
    }

    k_d2_rmsnorm_rows<<<n, D2_NORM_THREADS, D2_NORM_THREADS * sizeof(float), s>>>(
        d->w_hidden, d->final_norm, d->w_last, (uint32_t)H, eps);
    D2_CHECK(cudaMemcpyAsync(d_hidden, d->w_last, n * H * sizeof(float),
                             cudaMemcpyDeviceToDevice, s));
    if (cudaGetLastError() != cudaSuccess) return OC_ERR_BACKEND;
    d->last_rows = n;
    return OC_OK;
}

/* ─── Selector ────────────────────────────────────────────────────── */

OcError oc_draft_select(OcCudaDraft *d, const float *d_logits, uint32_t anchor,
                        uint32_t n, uint32_t *d_ids, OcDraftTree *tree)
{
    if (!d || !d_logits || !d_ids || !tree || n < 2 || n > d->block || n > OC_DRAFT_SLOTS)
        return OC_ERR_INVALID_ARG;
    if (anchor >= d->vocab || d->last_rows < n) return OC_ERR_INVALID_ARG;
    const size_t rows = n - 1, H = d->H, rank = d->rank, k = d->top_k;

    __nv_bfloat16 *xb = d2_to_bf16(d, d->w_last + H, rows * H);
    if (!xb) return OC_ERR_INVALID_ARG;
    OcError e = d2_gemm(d, d->sel_proj, rank, H, xb, rows, d->w_proj_h);
    if (e != OC_OK) return e;
    const unsigned partitions = (d->vocab + D2_VOCAB_TILE - 1) / D2_VOCAB_TILE;
    k_d2_candidates<<<dim3(partitions, rows), D2_TOPK_THREADS, 0, d->stream>>>(
        d_logits + d->vocab, d->vocab, k, d->w_tkv, d->w_tki);
    k_d2_merge<<<rows, D2_TOPK_THREADS, 0, d->stream>>>(
        d->w_tkv, d->w_tki, partitions, k, d->w_cand, d->w_unary);
    k_d2_tree<<<1, 256, 0, d->stream>>>(
        d->w_proj_h, d->pred_cb, d->succ_cb, d->w_cand, d->w_unary,
        anchor, n, (uint32_t)k, (uint32_t)rank, d_ids, tree);
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}
