/*
 * cuda_dflash2.cu - device DFlash2 backbone and candidate tree.
 *
 * The draft checkpoint is a 5-layer Qwen3-style backbone (BF16) with no
 * embedding table and no lm_head: token identity arrives as raw target
 * embeddings, and draft logits come from the target's head. The target also
 * supplies fused context features (hidden states at a few decoder layers),
 * which this file projects into the draft K/V cache once per committed row.
 *
 * Everything is device-resident and runs on the caller's stream:
 *   - weights stay BF16 (half the bytes of F32, exact for the checkpoint);
 *   - activations are F32, converted to BF16 only at each cuBLAS GEMM, which
 *     accumulates in F32;
 *   - the KV cache is a per-layer sliding-window ring in F32, so appending
 *     one committed row costs one projection of that row, and the window
 *     slides without recomputing anything.
 *
 * Semantics match src/model/dflash2.c exactly (see the header comment in
 * cuda_dflash2.h for the tap/noise/head conventions); the CPU file remains
 * the reference for parity checks.
 */
#include "cuda_dflash2.h"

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
#define D2_ATTN_WARPS 4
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

/* Write n rows at absolute positions pos0.. into a ring of `cap` slots whose
 * next write index is `total`. When the save pointers are non-NULL the
 * overwritten slots are copied out first so the write can be rolled back. */
__global__ void k_d2_ring_write(float *__restrict__ rk, float *__restrict__ rv,
                                int64_t *__restrict__ rpos,
                                const float *__restrict__ k,
                                const float *__restrict__ v, int64_t pos0,
                                size_t cap, size_t vec, size_t total,
                                float *__restrict__ save_k,
                                float *__restrict__ save_v,
                                int64_t *__restrict__ save_pos)
{
    const uint32_t i = blockIdx.y;
    const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t slot = (total + i) % cap;
    if (e < vec) {
        const size_t di = slot * vec + e, si = (size_t)i * vec + e;
        if (save_k) { save_k[si] = rk[di]; save_v[si] = rv[di]; }
        rk[di] = k[si];
        rv[di] = v[si];
    }
    if (e == 0) {
        if (save_pos) save_pos[i] = rpos[slot];
        rpos[slot] = pos0 + (int64_t)i;
    }
}

/* Undo a k_d2_ring_write: restore the n slots starting at write `total`. */
__global__ void k_d2_ring_restore(float *__restrict__ rk,
                                  float *__restrict__ rv,
                                  int64_t *__restrict__ rpos,
                                  const float *__restrict__ save_k,
                                  const float *__restrict__ save_v,
                                  const int64_t *__restrict__ save_pos,
                                  size_t cap, size_t vec, size_t total)
{
    const uint32_t i = blockIdx.y;
    const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t slot = (total + i) % cap;
    if (e < vec) {
        const size_t di = slot * vec + e, si = (size_t)i * vec + e;
        rk[di] = save_k[si];
        rv[di] = save_v[si];
    }
    if (e == 0) rpos[slot] = save_pos[i];
}

/* ─── Attention ────────────────────────────────────────────────────────── */

/* One warp per (query row, head). Queries at absolute positions
 * [pos0, pos0+n); keys live in the ring with their absolute positions and
 * are attended bidirectionally when |qpos - kpos| < window, in chronological
 * order (the online softmax is order-sensitive at the ulp level, so the
 * iteration order matches the CPU reference).
 *
 * J = head_dim / 32: each lane owns J dims strided by 32, so loads coalesce.
 */
template <int J>
__global__ void k_d2_attn(const float *__restrict__ q,
                          const float *__restrict__ rk,
                          const float *__restrict__ rv,
                          const int64_t *__restrict__ rpos, size_t total,
                          size_t cap, uint32_t pos0, uint32_t n,
                          uint32_t nh, uint32_t nkv, uint32_t hd,
                          uint32_t window, float scale,
                          float *__restrict__ out)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t idx = blockIdx.x * (blockDim.x >> 5) + warp;
    if (idx >= n * nh) return;
    const uint32_t row = idx / nh, h = idx % nh;
    const uint32_t hg = h / (nh / nkv);
    const float *qh = q + ((size_t)row * nh + h) * hd;
    float qreg[J];
    #pragma unroll
    for (int j = 0; j < J; j++) qreg[j] = qh[lane + 32u * j];

    const int64_t qpos = (int64_t)pos0 + (int64_t)row;
    const size_t vec = (size_t)nkv * hd;
    const size_t len = total < cap ? total : cap;
    const size_t w0 = total - len;

    float acc[J];
    #pragma unroll
    for (int j = 0; j < J; j++) acc[j] = 0.0f;
    float m = -INFINITY, den = 0.0f;

    for (size_t s = 0; s < len; s++) {
        const size_t slot = (w0 + s) % cap;
        const int64_t dq = qpos - rpos[slot];
        if (dq >= (int64_t)window || -dq >= (int64_t)window) continue;
        const float *kh = rk + slot * vec + (size_t)hg * hd;
        const float *vh = rv + slot * vec + (size_t)hg * hd;
        float p = 0.0f;
        #pragma unroll
        for (int j = 0; j < J; j++) p += qreg[j] * kh[lane + 32u * j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            p += __shfl_down_sync(0xffffffffu, p, off);
        const float sc = __shfl_sync(0xffffffffu, p, 0) * scale;
        const float m2 = fmaxf(m, sc);
        const float r = expf(m - m2);
        const float wt = expf(sc - m2);
        den = den * r + wt;
        #pragma unroll
        for (int j = 0; j < J; j++) acc[j] = acc[j] * r + wt * vh[lane + 32u * j];
        m = m2;
    }

    float *oh = out + ((size_t)row * nh + h) * hd;
    const float inv = den > 0.0f ? 1.0f / den : 0.0f;
    #pragma unroll
    for (int j = 0; j < J; j++) oh[lane + 32u * j] = acc[j] * inv;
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

typedef struct D2Layer {
    float *input_norm;             /* [H]    */
    float *post_norm;              /* [H]    */
    float *q_norm;                 /* [hd]   */
    float *k_norm;                 /* [hd]   */
    __nv_bfloat16 *q_proj;          /* [nh*hd, H] */
    __nv_bfloat16 *k_proj;          /* [nkv*hd, H] */
    __nv_bfloat16 *v_proj;          /* [nkv*hd, H] */
    __nv_bfloat16 *o_proj;          /* [H, nh*hd] */
    __nv_bfloat16 *a_conv_proj;     /* [2*ksz*groups, H] */
    float *a_conv_base;             /* [2*ksz*H]  */
    __nv_bfloat16 *gate;            /* [inter, H] */
    __nv_bfloat16 *up;              /* [inter, H] */
    __nv_bfloat16 *down;            /* [H, inter] */
    __nv_bfloat16 *m_conv_proj;     /* [2*ksz*groups, H] */
    float *m_conv_base;            /* [2*ksz*H]  */
    /* Sliding-window KV ring. */
    float *ring_k;                 /* [cap, nkv*hd] */
    float *ring_v;                 /* [cap, nkv*hd] */
    int64_t *ring_pos;             /* [cap] */
    size_t total;                  /* monotonic write count */
} D2Layer;

struct OcCudaDraft {
    OcDFlash2Config cfg;
    cudaStream_t stream;
    cublasHandle_t blas;

    size_t H, inter, nh, nkv, hd, ksz, gs, groups, rank, top_k, vocab;
    size_t ntaps, block, cap;

    /* Top-level weights. */
    __nv_bfloat16 *fc;             /* [H, ntaps*H] */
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
    __nv_bfloat16 *w_xbf;          /* max(B*inter, B*H, chunk*ntaps*H) */
    size_t w_xbf_cap;
    float *w_last;                 /* [B, H] final-normed rows */
    float *w_proj_h;               /* [B, rank] */
    uint32_t *w_cand;              /* [B, top_k] */
    float *w_unary;                /* [B, top_k] */
    float *w_tkv;                  /* [B, threads, top_k] */
    uint32_t *w_tki;               /* [B, threads, top_k] */
    /* Ring undo for the speculative rows (one layer at a time). */
    float *undo_k, *undo_v;
    int64_t *undo_pos;
    /* Context fusion workspace for oc_draft_append (chunk rows). */
    float *a_fused;                /* [chunk, H] */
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

    e = d2_load_mat(d, &f, "fc.weight", &d->fc, H, d->ntaps * H);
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
        e = d2_load_mat(d, &f, name, &L->q_proj, qrows, H);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.self_attn.k_proj.weight", li);
        e = d2_load_mat(d, &f, name, &L->k_proj, kvrows, H);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.self_attn.v_proj.weight", li);
        e = d2_load_mat(d, &f, name, &L->v_proj, kvrows, H);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.self_attn.o_proj.weight", li);
        e = d2_load_mat(d, &f, name, &L->o_proj, H, qrows);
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
        e = d2_load_mat(d, &f, name, &L->a_conv_proj, 2 * ksz * groups, H);
        if (e != OC_OK) break;

        snprintf(name, sizeof(name), "layers.%zu.mlp.gate_proj.weight", li);
        e = d2_load_mat(d, &f, name, &L->gate, inter, H);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.mlp.up_proj.weight", li);
        e = d2_load_mat(d, &f, name, &L->up, inter, H);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name), "layers.%zu.mlp.down_proj.weight", li);
        e = d2_load_mat(d, &f, name, &L->down, H, inter);
        if (e != OC_OK) break;

        snprintf(name, sizeof(name), "layers.%zu.mlp_conv.base_kernel", li);
        e = d2_load_vec(d, &f, name, &L->m_conv_base, 2 * ksz * H);
        if (e != OC_OK) break;
        snprintf(name, sizeof(name),
                 "layers.%zu.mlp_conv.kernel_projection.weight", li);
        e = d2_load_mat(d, &f, name, &L->m_conv_proj, 2 * ksz * groups, H);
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
        c->head_dim == 0 || c->head_dim > 256 || c->head_dim % 32 ||
        !((c->head_dim / 32) == 1 || (c->head_dim / 32) == 2 ||
          (c->head_dim / 32) == 4 || (c->head_dim / 32) == 8) ||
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
    d->cap = c->sliding_window + c->block_size;
    d->n_layers = c->num_hidden_layers;

    /* cuBLAS takes int dimensions. */
    const size_t max_dim = (size_t)0x7fffffff;
    if (H > max_dim || d->inter > max_dim || d->ntaps * H > max_dim ||
        d->nh * d->hd > max_dim || d->nkv * d->hd > max_dim ||
        d->groups * 2 * d->ksz > max_dim || d->cap > max_dim ||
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
        prop.major < 8) {
        oc_log_error("cuda_dflash2: BF16 GEMM needs an Ampere or newer GPU");
        return OC_ERR_BACKEND;
    }
    D2_BLAS(cublasCreate(&d->blas));
    D2_BLAS(cublasSetStream(d->blas, d->stream));

    d->layers = (D2Layer *)calloc(d->n_layers, sizeof(D2Layer));
    if (!d->layers) return OC_ERR_OOM;
    const size_t ring_elems = d->cap * vec;
    for (size_t li = 0; li < d->n_layers; li++) {
        D2Layer *L = &d->layers[li];
        OcError e = d2_malloc((void **)&L->ring_k, ring_elems * sizeof(float));
        if (e == OC_OK) e = d2_malloc((void **)&L->ring_v, ring_elems * sizeof(float));
        if (e == OC_OK) e = d2_malloc((void **)&L->ring_pos, d->cap * sizeof(int64_t));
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

    size_t xbf_cap = B * inter;
    if (B * H > xbf_cap) xbf_cap = B * H;
    if (D2_APPEND_CHUNK * d->ntaps * H > xbf_cap)
        xbf_cap = D2_APPEND_CHUNK * d->ntaps * H;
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
    D2_ALLOC(undo_k, B * vec, float);
    D2_ALLOC(undo_v, B * vec, float);
    D2_ALLOC(undo_pos, B, int64_t);
    D2_ALLOC(a_fused, D2_APPEND_CHUNK * H, float);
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
    oc_log_info("cuda: DFlash2 draft ready (hidden=%zu layers=%zu taps=%zu "
                "block=%zu window=%zu weights=%.2f GiB)",
                d->H, d->n_layers, d->ntaps, d->block, d->cfg.sliding_window,
                (double)d->weight_bytes / (1024.0 * 1024.0 * 1024.0));
    *out = d;
    return OC_OK;
}

void oc_draft_destroy(OcCudaDraft *d)
{
    if (!d) return;
    d2_free(d->fc); d2_free(d->hidden_norm); d2_free(d->final_norm);
    d2_free(d->pred_cb); d2_free(d->succ_cb); d2_free(d->sel_proj);
    d2_free(d->rope_freq);
    for (size_t li = 0; d->layers && li < d->n_layers; li++) {
        D2Layer *L = &d->layers[li];
        d2_free(L->input_norm); d2_free(L->post_norm);
        d2_free(L->q_norm); d2_free(L->k_norm);
        d2_free(L->q_proj); d2_free(L->k_proj); d2_free(L->v_proj);
        d2_free(L->o_proj);
        d2_free(L->a_conv_proj); d2_free(L->a_conv_base);
        d2_free(L->gate); d2_free(L->up); d2_free(L->down);
        d2_free(L->m_conv_proj); d2_free(L->m_conv_base);
        d2_free(L->ring_k); d2_free(L->ring_v); d2_free(L->ring_pos);
    }
    free(d->layers);
    d2_free(d->w_hidden); d2_free(d->w_normed); d2_free(d->w_conv_dyn);
    d2_free(d->w_conv_out); d2_free(d->w_q); d2_free(d->w_attn);
    d2_free(d->w_proj); d2_free(d->w_kn); d2_free(d->w_vn);
    d2_free(d->w_gu); d2_free(d->w_up); d2_free(d->w_mlp);
    d2_free(d->w_xbf); d2_free(d->w_last); d2_free(d->w_proj_h);
    d2_free(d->w_cand); d2_free(d->w_unary); d2_free(d->w_tkv);
    d2_free(d->w_tki); d2_free(d->undo_k); d2_free(d->undo_v);
    d2_free(d->undo_pos); d2_free(d->a_fused); d2_free(d->a_k);
    d2_free(d->a_v);
    if (d->blas) cublasDestroy(d->blas);
    free(d);
}

const OcDFlash2Config *oc_draft_config(const OcCudaDraft *draft)
{
    return draft ? &draft->cfg : NULL;
}

/* ─── Context append ───────────────────────────────────────────────── */

/* Fuse `n` concatenated target rows into per-row context features:
 *   fused = hidden_norm( fc @ concat ), per row.
 * `src` is [n, ntaps*H] F32 on device. */
static OcError d2_fuse_context(OcCudaDraft *d, const float *src, size_t n)
{
    const size_t H = d->H;
    __nv_bfloat16 *xb = d2_to_bf16(d, src, n * d->ntaps * H);
    if (!xb) return OC_ERR_INVALID_ARG;
    OcError e = d2_gemm(d, d->fc, H, d->ntaps * H, xb, n, d->a_fused);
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
        __nv_bfloat16 *fb = d2_to_bf16(d, d->a_fused, cn * H);
        if (!fb) return OC_ERR_INVALID_ARG;
        for (size_t li = 0; li < d->n_layers; li++) {
            D2Layer *L = &d->layers[li];
            e = d2_gemm(d, L->k_proj, vec, H, fb, cn, d->a_k);
            if (e == OC_OK) e = d2_gemm(d, L->v_proj, vec, H, fb, cn, d->a_v);
            if (e != OC_OK) return e;
            k_d2_rmsnorm_heads<<<(uint32_t)(cn * d->nkv), (uint32_t)hd, 0,
                                 d->stream>>>(d->a_k, L->k_norm, (uint32_t)hd,
                                              d->cfg.rms_norm_eps);
            k_d2_rope<<<(uint32_t)(cn * d->nkv), (uint32_t)(hd / 2), 0,
                        d->stream>>>(d->a_k, d->rope_freq, (uint32_t)d->nkv,
                                     (uint32_t)hd, (int64_t)p0);
            const uint32_t gx = (uint32_t)((vec + 255) / 256);
            k_d2_ring_write<<<dim3(gx, (uint32_t)cn), 256, 0, d->stream>>>(
                L->ring_k, L->ring_v, L->ring_pos, d->a_k, d->a_v, (int64_t)p0,
                d->cap, vec, L->total, NULL, NULL, NULL);
            L->total += cn;
        }
    }
    d->last_pos = (int64_t)first_pos + (int64_t)n - 1;
    d->last_valid = true;
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

/* ─── Draft forward ───────────────────────────────────────────────── */

/* Launch attention for the current head_dim over layer L's ring. */
static bool d2_launch_attn(OcCudaDraft *d, D2Layer *L, uint32_t n, uint32_t pos0)
{
    const size_t warps_total = (size_t)n * d->nh;
    const uint32_t warps_per_block = D2_ATTN_WARPS;
    const uint32_t grid = (uint32_t)((warps_total + warps_per_block - 1) /
                                    warps_per_block);
    const float scale = 1.0f / sqrtf((float)d->hd);
    const uint32_t window = (uint32_t)d->cfg.sliding_window;
    const uint32_t nh = (uint32_t)d->nh, nkv = (uint32_t)d->nkv;
    const uint32_t hd = (uint32_t)d->hd;
    switch (d->hd / 32) {
    case 1:
        k_d2_attn<1><<<grid, 32 * warps_per_block, 0, d->stream>>>(
            d->w_q, L->ring_k, L->ring_v, L->ring_pos, L->total, d->cap,
            pos0, n, nh, nkv, hd, window, scale, d->w_attn);
        break;
    case 2:
        k_d2_attn<2><<<grid, 32 * warps_per_block, 0, d->stream>>>(
            d->w_q, L->ring_k, L->ring_v, L->ring_pos, L->total, d->cap,
            pos0, n, nh, nkv, hd, window, scale, d->w_attn);
        break;
    case 4:
        k_d2_attn<4><<<grid, 32 * warps_per_block, 0, d->stream>>>(
            d->w_q, L->ring_k, L->ring_v, L->ring_pos, L->total, d->cap,
            pos0, n, nh, nkv, hd, window, scale, d->w_attn);
        break;
    case 8:
        k_d2_attn<8><<<grid, 32 * warps_per_block, 0, d->stream>>>(
            d->w_q, L->ring_k, L->ring_v, L->ring_pos, L->total, d->cap,
            pos0, n, nh, nkv, hd, window, scale, d->w_attn);
        break;
    default:
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

OcError oc_draft_forward(OcCudaDraft *d, const float *d_noise, uint32_t pos,
                         uint32_t n, float *d_hidden)
{
    if (!d || !d_noise || !d_hidden || n == 0 || n > d->block || n > d->cap)
        return OC_ERR_INVALID_ARG;
    if (d->last_valid && (int64_t)pos <= d->last_pos) return OC_ERR_INVALID_ARG;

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
        __nv_bfloat16 *xb = d2_to_bf16(d, d->w_normed, n * H);
        if (!xb) return OC_ERR_INVALID_ARG;
        OcError e = d2_gemm(d, L->a_conv_proj, 2 * ksz * groups, H, xb, n,
                            d->w_conv_dyn);
        if (e != OC_OK) return e;
        k_d2_grouped_conv<<<dim3((uint32_t)((H + D2_CONV_THREADS - 1) / D2_CONV_THREADS),
                                (uint32_t)n), D2_CONV_THREADS, 0, s>>>(
            d->w_normed, d->w_conv_dyn, 2 * ksz * groups, L->a_conv_base,
            n, (uint32_t)H, (uint32_t)ksz, (uint32_t)gs, (uint32_t)groups,
            d->w_conv_out);

        /* Q/K/V from the convolved hidden; one BF16 conversion feeds all
         * three GEMMs. */
        xb = d2_to_bf16(d, d->w_conv_out, n * H);
        if (!xb) return OC_ERR_INVALID_ARG;
        e = d2_gemm(d, L->q_proj, qd, H, xb, n, d->w_q);
        if (e == OC_OK) e = d2_gemm(d, L->k_proj, vec, H, xb, n, d->w_kn);
        if (e == OC_OK) e = d2_gemm(d, L->v_proj, vec, H, xb, n, d->w_vn);
        if (e != OC_OK) return e;

        k_d2_rmsnorm_heads<<<(uint32_t)(n * nh), (uint32_t)hd, 0, s>>>(
            d->w_q, L->q_norm, (uint32_t)hd, eps);
        k_d2_rmsnorm_heads<<<(uint32_t)(n * nkv), (uint32_t)hd, 0, s>>>(
            d->w_kn, L->k_norm, (uint32_t)hd, eps);
        k_d2_rope<<<(uint32_t)(n * nh), (uint32_t)(hd / 2), 0, s>>>(
            d->w_q, d->rope_freq, (uint32_t)nh, (uint32_t)hd, (int64_t)pos);
        k_d2_rope<<<(uint32_t)(n * nkv), (uint32_t)(hd / 2), 0, s>>>(
            d->w_kn, d->rope_freq, (uint32_t)nkv, (uint32_t)hd, (int64_t)pos);

        /* Add the speculative rows to the ring, attend, then roll back:
         * only committed rows survive in the cache. */
        const uint32_t gx = (uint32_t)((vec + 255) / 256);
        const size_t total_before = L->total;
        k_d2_ring_write<<<dim3(gx, n), 256, 0, s>>>(
            L->ring_k, L->ring_v, L->ring_pos, d->w_kn, d->w_vn, (int64_t)pos,
            d->cap, vec, total_before, d->undo_k, d->undo_v, d->undo_pos);
        L->total += n;
        if (!d2_launch_attn(d, L, n, pos)) return OC_ERR_BACKEND;
        L->total = total_before;
        k_d2_ring_restore<<<dim3(gx, n), 256, 0, s>>>(
            L->ring_k, L->ring_v, L->ring_pos, d->undo_k, d->undo_v,
            d->undo_pos, d->cap, vec, total_before);

        xb = d2_to_bf16(d, d->w_attn, n * qd);
        if (!xb) return OC_ERR_INVALID_ARG;
        e = d2_gemm(d, L->o_proj, H, qd, xb, n, d->w_proj);
        if (e != OC_OK) return e;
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
        xb = d2_to_bf16(d, d->w_normed, n * H);
        if (!xb) return OC_ERR_INVALID_ARG;
        e = d2_gemm(d, L->m_conv_proj, 2 * ksz * groups, H, xb, n,
                    d->w_conv_dyn);
        if (e != OC_OK) return e;
        k_d2_grouped_conv<<<dim3((uint32_t)((H + D2_CONV_THREADS - 1) / D2_CONV_THREADS),
                                (uint32_t)n), D2_CONV_THREADS, 0, s>>>(
            d->w_normed, d->w_conv_dyn, 2 * ksz * groups, L->m_conv_base,
            n, (uint32_t)H, (uint32_t)ksz, (uint32_t)gs, (uint32_t)groups,
            d->w_conv_out);

        xb = d2_to_bf16(d, d->w_conv_out, n * H);
        if (!xb) return OC_ERR_INVALID_ARG;
        e = d2_gemm(d, L->gate, inter, H, xb, n, d->w_gu);
        if (e == OC_OK) e = d2_gemm(d, L->up, inter, H, xb, n, d->w_up);
        if (e != OC_OK) return e;
        k_d2_silu_mul<<<(uint32_t)((n * inter + 255) / 256), 256, 0, s>>>(
            d->w_gu, d->w_up, n * inter);

        xb = d2_to_bf16(d, d->w_gu, n * inter);
        if (!xb) return OC_ERR_INVALID_ARG;
        e = d2_gemm(d, L->down, H, inter, xb, n, d->w_mlp);
        if (e != OC_OK) return e;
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
