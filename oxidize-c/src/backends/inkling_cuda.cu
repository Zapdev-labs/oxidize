/*
 * inkling_cuda.cu — Inkling-2 forward on an NVIDIA GPU (OC_CUDA builds).
 *
 * Mirrors oc_inkling_forward in inkling.c step for step. Weights (F32, BF16,
 * Q8_0 and NVFP4, as stored in the GGUF) stay resident on the GPU, as do the
 * activations, the KV caches and the short-convolution histories; one call
 * runs without a host sync until its logits come back. The token embedding
 * is looked up on the CPU.
 *
 * Kernels read the quantized weights directly with f32 activations, so the
 * results match the CPU path up to float rounding (the CPU quantizes NVFP4
 * activations to int8).
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* __CUDA_ARCH__ of the image the driver actually picked for this file: the
 * SASS for this card, or the PTX it JIT-compiled (whose tensor-core bodies are
 * compiled out below sm_70/sm_80). ptxVersion cannot tell the two apart. */
static __global__ void k_arch_probe(int *out)
{
#ifdef __CUDA_ARCH__
    *out = __CUDA_ARCH__;
#endif
}

extern "C" {
#include "../model/inkling_gpu.h"
#include "oxidize/log.h"
}

#define GT_F32   0u
#define GT_Q8_0  8u
#define GT_BF16  30u
#define GT_NVFP4 40u
#define N_POOL   16
#define HMAX     INK_GPU_HIST_MAX   /* calls of up to HMAX tokens keep every conv input */
#define HD       128  /* head_dim the attention kernels are written for */
#define ATT_CHUNK 128 /* keys per attention split */
#define LIN_WARPS 8   /* rows per linear block */

#define CK(x)                                                                                     \
    do {                                                                                          \
        cudaError_t ce_ = (x);                                                                    \
        if (ce_ != cudaSuccess) {                                                                 \
            oc_log(OC_LOG_ERROR, "inkling-cuda: %s failed: %s (%s:%d)", #x, cudaGetErrorString(ce_), \
                   __FILE__, __LINE__);                                                           \
            return OC_ERR_BACKEND;                                                                \
        }                                                                                         \
    } while (0)

/* CK for void enqueue paths: log, the next synchronize reports the failure */
#define CK_V(x)                                                                                   \
    do {                                                                                          \
        cudaError_t ce_ = (x);                                                                    \
        if (ce_ != cudaSuccess)                                                                   \
            oc_log(OC_LOG_ERROR, "inkling-cuda: %s failed: %s (%s:%d)", #x, cudaGetErrorString(ce_), \
                   __FILE__, __LINE__);                                                           \
    } while (0)

/* ─── weights ───────────────────────────────────────────────────────────── */

struct DMat {
    const uint8_t *a;
    const float   *scale;   /* per matrix, NVFP4 only; NULL = 1 */
    uint32_t       gtype, rows, cols, n_mat;
    size_t         row_bytes, mat_bytes;
};

struct DLayer {
    DMat wq, wk, wv, wo, wgate, wr, sink, kcp, vcp, router, gate_up, down;
    DMat cdown[OC_INK_N_CTRL], cgain[OC_INK_N_CTRL], cforget[OC_INK_N_CTRL];
    const float *attn_norm, *q_inp_norm, *k_inp_norm, *v_inp_norm, *q_clip, *rel_clip, *rel_bias_t, *conv_t[4];
    const float *attn_res_query, *ffn_res_query, *ffn_norm, *router_bias, *msg_query;
};

struct DModel {
    DLayer  L[OC_INK_MAX_LAYERS];
    DMat    output;
    const float *tok_norm, *output_norm, *output_res_query;
    void  **allocs;
    size_t  n_allocs, cap_allocs, bytes;
    bool    fail;
};

static void *dalloc(DModel *g, size_t bytes)
{
    if (g->fail || bytes == 0) return NULL;
    if (g->n_allocs == g->cap_allocs) {
        size_t nc = g->cap_allocs ? 2 * g->cap_allocs : 1024;
        void **na = (void **)realloc(g->allocs, nc * sizeof *na);
        if (!na) { g->fail = true; return NULL; }
        g->allocs = na;
        g->cap_allocs = nc;
    }
    void *p = NULL;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        oc_log(OC_LOG_ERROR, "inkling-cuda: cudaMalloc of %zu MB failed after %.2f GB", bytes >> 20,
               (double)g->bytes / 1e9);
        g->fail = true;
        return NULL;
    }
    g->allocs[g->n_allocs++] = p;
    g->bytes += bytes;
    return p;
}

static const void *up_raw(DModel *g, const void *x, size_t bytes)
{
    if (!x || g->fail) return NULL;
    void *d = dalloc(g, bytes);
    if (d && cudaMemcpy(d, x, bytes, cudaMemcpyHostToDevice) != cudaSuccess) g->fail = true;
    return d;
}

static const float *up_f32(DModel *g, const float *x, size_t n)
{
    return (const float *)up_raw(g, x, n * sizeof(float));
}

static void up_mat(DModel *g, const OcInkMat *W, DMat *o)
{
    memset(o, 0, sizeof *o);
    if (!W->data) return;
    o->gtype = W->gtype;
    o->rows = (uint32_t)W->rows;
    o->cols = (uint32_t)W->cols;
    o->n_mat = (uint32_t)W->n_mat;
    o->row_bytes = W->row_bytes;
    o->mat_bytes = W->mat_bytes;
    o->a = (const uint8_t *)up_raw(g, W->data, W->mat_bytes * W->n_mat);
    if (W->gtype == GT_NVFP4 && W->scale) o->scale = up_f32(g, W->scale, W->n_mat);
}

static void dmodel_free(DModel *g)
{
    if (!g) return;
    for (size_t i = 0; i < g->n_allocs; i++) cudaFree(g->allocs[i]);
    free(g->allocs);
    free(g);
}

static bool mat_ok(const OcInkMat *W)
{
    if (!W->data) return true;
    switch (W->gtype) {
    case GT_F32: return true;
    case GT_BF16: return W->cols % 2 == 0;
    case GT_Q8_0: return W->cols % 32 == 0;
    case GT_NVFP4: return W->cols % 64 == 0;
    default: return false;
    }
}

static bool supported(const OcInklingModel *m)
{
    if (m->head_dim != HD || m->n_head % m->n_head_kv || m->n_head / m->n_head_kv > 16 || m->n_rel > 32 ||
        m->n_expert > 256 || m->n_expert_used > 16 || m->n_conv != 4 || m->n_embd % 4 || m->n_ff_exp % 4)
        return false;
    for (uint32_t il = 0; il < m->n_layer; il++) {
        const OcInkLayer *ly = &m->layers[il];
        const OcInkMat *mats[] = { &ly->wq, &ly->wk, &ly->wv, &ly->wo, &ly->wgate, &ly->wr, &ly->sink,
                                   &ly->k_conv_proj, &ly->v_conv_proj, &ly->router, &ly->gate_up, &ly->down };
        for (size_t i = 0; i < sizeof mats / sizeof mats[0]; i++)
            if (!mat_ok(mats[i])) return false;
        for (int c = 0; c < OC_INK_N_CTRL; c++)
            if (!mat_ok(&ly->ctrl_down[c]) || !mat_ok(&ly->ctrl_gain[c]) || !mat_ok(&ly->ctrl_forget[c])) return false;
    }
    return mat_ok(&m->output);
}

extern "C" bool ink_gpu_compiled(void) { return true; }

extern "C" OcError ink_gpu_model_load(OcInklingModel *m)
{
    if (m->gpu) return OC_OK;
    if (!supported(m)) {
        oc_log(OC_LOG_ERROR, "inkling-cuda: model layout not supported by the CUDA path");
        return OC_ERR_MODEL;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        oc_log(OC_LOG_ERROR, "inkling-cuda: no CUDA device");
        return OC_ERR_BACKEND;
    }
    DModel *g = (DModel *)calloc(1, sizeof *g);
    if (!g) return OC_ERR_OOM;
    const size_t E = m->n_embd, HDm = m->head_dim, NH = m->n_head, NR = m->n_rel, KV = (size_t)m->n_head_kv * HDm;
    for (uint32_t il = 0; il < m->n_layer && !g->fail; il++) {
        const OcInkLayer *ly = &m->layers[il];
        DLayer *L = &g->L[il];
        up_mat(g, &ly->gate_up, &L->gate_up);
        up_mat(g, &ly->down, &L->down);
        up_mat(g, &ly->wq, &L->wq);
        up_mat(g, &ly->wk, &L->wk);
        up_mat(g, &ly->wv, &L->wv);
        up_mat(g, &ly->wo, &L->wo);
        up_mat(g, &ly->wgate, &L->wgate);
        up_mat(g, &ly->wr, &L->wr);
        up_mat(g, &ly->sink, &L->sink);
        up_mat(g, &ly->k_conv_proj, &L->kcp);
        up_mat(g, &ly->v_conv_proj, &L->vcp);
        up_mat(g, &ly->router, &L->router);
        for (int c = 0; c < OC_INK_N_CTRL; c++) {
            up_mat(g, &ly->ctrl_down[c], &L->cdown[c]);
            up_mat(g, &ly->ctrl_gain[c], &L->cgain[c]);
            up_mat(g, &ly->ctrl_forget[c], &L->cforget[c]);
        }
        L->attn_norm = up_f32(g, ly->attn_norm, E);
        L->q_inp_norm = up_f32(g, ly->q_inp_norm, E);
        L->k_inp_norm = up_f32(g, ly->k_inp_norm, E);
        L->v_inp_norm = up_f32(g, ly->v_inp_norm, E);
        L->q_clip = up_f32(g, ly->q_clip, NH * HDm);
        L->rel_clip = up_f32(g, ly->rel_clip, NH * NR);
        L->rel_bias_t = up_f32(g, ly->rel_bias_t, NR * m->rel_extent);
        for (int c = 0; c < 4; c++) L->conv_t[c] = up_f32(g, ly->conv_t[c], 4 * (c < 2 ? KV : E));
        L->attn_res_query = up_f32(g, ly->attn_res_query, (size_t)ly->n_attn_res_query * E);
        L->ffn_res_query = up_f32(g, ly->ffn_res_query, E);
        L->ffn_norm = up_f32(g, ly->ffn_norm, E);
        L->router_bias = up_f32(g, ly->router_bias, m->n_expert);
        L->msg_query = up_f32(g, ly->msg_query, (size_t)OC_INK_N_CTRL * E);
    }
    up_mat(g, &m->output, &g->output);
    g->tok_norm = up_f32(g, m->tok_norm, E);
    g->output_norm = up_f32(g, m->output_norm, E);
    g->output_res_query = up_f32(g, m->output_res_query, E);
    if (g->fail) {
        dmodel_free(g);
        return OC_ERR_OOM;
    }
    cudaDeviceProp prop;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
    oc_log(OC_LOG_INFO, "inkling-cuda: %s, %.2f GB of weights in %zu buffers", prop.name, (double)g->bytes / 1e9,
           g->n_allocs);
    m->gpu = g;
    return OC_OK;
}

extern "C" void ink_gpu_model_free(OcInklingModel *m)
{
    dmodel_free((DModel *)m->gpu);
    m->gpu = NULL;
}

/* ─── device helpers ────────────────────────────────────────────────────── */

__device__ __forceinline__ float warp_sum(float v)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v)
{
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

/* Sum over the block (blockDim.x a multiple of 32, <= 1024); every thread
 * gets the result. sh needs 32 floats. */
__device__ float block_sum(float v, float *sh)
{
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    v = lane < nw ? sh[lane] : 0.0f;
    return warp_sum(v);
}

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float ue4m3(uint32_t b)
{
    b &= 0x7Fu;
    if (b == 0 || b == 0x7Fu) return 0.0f;
    const int e = (b >> 3) & 15, mt = b & 7;
    return e == 0 ? ldexpf((float)mt, -9) : ldexpf(1.0f + (float)mt * 0.125f, e - 7);
}

__device__ __forceinline__ float e2m1(uint32_t nib, const float *lut) { return lut[nib & 15u]; }

/* Partial dots of one weight row with NT activation rows, accumulated per
 * lane (the caller reduces across the warp). x rows at x + t * xs. */
template <int NT>
__device__ __forceinline__ void row_dot(const uint8_t *row, uint32_t gtype, uint32_t cols, const float *x, uint32_t xs,
                                        int nt, float *acc, const float *lut)
{
    const int lane = threadIdx.x & 31;
    if (gtype == GT_Q8_0) {
        const int sub = lane & 7;
#pragma unroll 4
        for (uint32_t b = lane >> 3; b < cols / 32; b += 4) {
            const uint8_t *blk = row + (size_t)b * 34;
            const float d = __half2float(*(const __half *)blk);
            const uint16_t *qp = (const uint16_t *)(blk + 2 + sub * 4);
            const uint16_t lo = qp[0], hi = qp[1];
            const float q0 = (float)(int8_t)(lo & 0xFF), q1 = (float)(int8_t)(lo >> 8);
            const float q2 = (float)(int8_t)(hi & 0xFF), q3 = (float)(int8_t)(hi >> 8);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t < nt) {
                    const float4 xv = *(const float4 *)(x + (size_t)t * xs + b * 32 + sub * 4);
                    acc[t] += d * (q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w);
                }
            }
        }
    } else if (gtype == GT_NVFP4) {
        const int sub = lane & 7, s = sub >> 1;
#pragma unroll 4
        for (uint32_t b = lane >> 3; b < cols / 64; b += 4) {
            const uint8_t *blk = row + (size_t)b * 36;
            /* e2m1 nibbles placed as fp16 bits are value * 2^-14 and the
             * ue4m3 scale as fp16 bits is value * 2^-8, all exact, so
             * sc * 2^22 undoes both: the same products and sums as the
             * float table. */
            const uint32_t sb = blk[s] & 0x7Fu;
            const float sc = sb == 0x7Fu ? 0.0f : __half2float(__ushort_as_half((unsigned short)(sb << 7))) * 4194304.0f;
            const uint32_t w = *(const uint32_t *)(blk + 4 + sub * 4);
            const uint32_t xo = b * 64 + s * 16 + (sub & 1) * 4;
            float wl[4], wh[4];
            {
                const uint32_t v01 = __byte_perm(w, 0, 0x4140), v23 = __byte_perm(w, 0, 0x4342);
                const uint32_t h01 = v01 >> 4, h23 = v23 >> 4;
#define E2H(v) ((((v) & 0x00070007u) << 9) | (((v) & 0x00080008u) << 12))
                const uint32_t a0 = E2H(v01), a1 = E2H(v23), c0 = E2H(h01), c1 = E2H(h23);
#undef E2H
                float2 f;
                f = __half22float2(*(const __half2 *)&a0); wl[0] = f.x; wl[1] = f.y;
                f = __half22float2(*(const __half2 *)&a1); wl[2] = f.x; wl[3] = f.y;
                f = __half22float2(*(const __half2 *)&c0); wh[0] = f.x; wh[1] = f.y;
                f = __half22float2(*(const __half2 *)&c1); wh[2] = f.x; wh[3] = f.y;
            }
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t < nt) {
                    const float *xr = x + (size_t)t * xs + xo;
                    const float4 a = *(const float4 *)xr, c = *(const float4 *)(xr + 8);
                    acc[t] += sc * (wl[0] * a.x + wl[1] * a.y + wl[2] * a.z + wl[3] * a.w + wh[0] * c.x + wh[1] * c.y +
                                    wh[2] * c.z + wh[3] * c.w);
                }
            }
        }
    } else if (gtype == GT_BF16) {
        for (uint32_t c = lane * 2; c < cols; c += 64) {
            const uint32_t p = *(const uint32_t *)(row + (size_t)c * 2);
            const float w0 = __uint_as_float(p << 16), w1 = __uint_as_float(p & 0xFFFF0000u);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t < nt) {
                    const float *xr = x + (size_t)t * xs + c;
                    acc[t] += w0 * xr[0] + w1 * xr[1];
                }
            }
        }
    } else {
        const float *wr = (const float *)row;
        for (uint32_t c = lane; c < cols; c += 32) {
            const float w0 = wr[c];
#pragma unroll
            for (int t = 0; t < NT; t++)
                if (t < nt) acc[t] += w0 * x[(size_t)t * xs + c];
        }
    }
}

__device__ __forceinline__ void load_lut(float *lut)
{
    if (threadIdx.x < 16) {
        const float v[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
        lut[threadIdx.x] = threadIdx.x < 8 ? v[threadIdx.x] : -v[threadIdx.x - 8];
    }
    __syncthreads();
}

/* y[t][r] = W[mat] x[t] (optionally softcapped), one warp per row, NT
 * tokens per block row. */
template <int NT>
__global__ void k_linear(DMat W, uint32_t mat, const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys, float cap)
{
    __shared__ float lut[16];
    load_lut(lut);
    const uint32_t r = blockIdx.x * LIN_WARPS + (threadIdx.x >> 5);
    const uint32_t t0 = blockIdx.y * NT;
    if (r >= W.rows) return;
    const int nt = (int)min((uint32_t)NT, n - t0);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0.0f;
    const uint8_t *row = W.a + (size_t)mat * W.mat_bytes + (size_t)r * W.row_bytes;
    row_dot<NT>(row, W.gtype, W.cols, x + (size_t)t0 * xs, xs, nt, acc, lut);
    const float gs = W.scale ? W.scale[mat] : 1.0f;
#pragma unroll
    for (int t = 0; t < NT; t++) {
        float v = warp_sum(acc[t]);
        if (t < nt && (threadIdx.x & 31) == 0) {
            v *= gs;
            if (cap > 0.0f) v = cap * tanhf(v / cap);
            y[(size_t)(t0 + t) * ys + r] = v;
        }
    }
}
/* One-token y[r] = W[mat] x for matrices with few rows: a block per row,
 * its warps splitting the columns, reduced in a fixed order. */
__global__ void k_linear_split(DMat W, uint32_t mat, const float *x, float *y, float cap)
{
    __shared__ float lut[16];
    __shared__ float part[LIN_WARPS];
    load_lut(lut);
    const uint32_t r = blockIdx.x, w = threadIdx.x >> 5;
    uint32_t unit, ub;
    switch (W.gtype) {
    case GT_Q8_0: unit = 32; ub = 34; break;
    case GT_NVFP4: unit = 64; ub = 36; break;
    case GT_BF16: unit = 64; ub = 128; break;
    default: unit = 32; ub = 128; break;
    }
    const uint32_t nb = W.cols / unit, per = (nb + LIN_WARPS - 1) / LIN_WARPS;
    const uint32_t b0 = min(nb, w * per), b1 = min(nb, b0 + per);
    float acc[1] = { 0.0f };
    if (b0 < b1)
        row_dot<1>(W.a + (size_t)mat * W.mat_bytes + (size_t)r * W.row_bytes + (size_t)b0 * ub, W.gtype,
                   (b1 - b0) * unit, x + (size_t)b0 * unit, 0, 1, acc, lut);
    const float v = warp_sum(acc[0]);
    if ((threadIdx.x & 31) == 0) part[w] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < LIN_WARPS; i++) t += part[i];
        t *= W.scale ? W.scale[mat] : 1.0f;
        if (cap > 0.0f) t = cap * tanhf(t / cap);
        y[r] = t;
    }
}

/* One-token y_j = W_j x_j for up to MJ matrices in one launch. Job j owns
 * blocks from blk0[j]; each block does LIN_WARPS rows of one job with the
 * same sums as k_linear<1>. */
#define MJ 8
struct LinJobs {
    DMat         W[MJ];
    const float *x[MJ];
    float       *y[MJ];
    uint32_t     blk0[MJ + 1];
    uint32_t     n;
};

__global__ void k_linear_multi(LinJobs J)
{
    __shared__ float lut[16];
    load_lut(lut);
    uint32_t j = 0;
    while (j + 1 < J.n && blockIdx.x >= J.blk0[j + 1]) j++;
    const DMat &W = J.W[j];
    const uint32_t r = (blockIdx.x - J.blk0[j]) * LIN_WARPS + (threadIdx.x >> 5);
    if (r >= W.rows) return;
    float acc[1] = { 0.0f };
    row_dot<1>(W.a + (size_t)r * W.row_bytes, W.gtype, W.cols, J.x[j], 0, 1, acc, lut);
    const float v = warp_sum(acc[0]);
    if ((threadIdx.x & 31) == 0) J.y[j][r] = v * (W.scale ? W.scale[0] : 1.0f);
}

/* One-token loop controller update, row e of gain and forget:
 * x[e] <- x[e] - tanh(f) x[e] + tanh(g) m[e]. Same sums as k_linear. */
__global__ void k_ctrl_gf(DMat G, DMat F, const float *gl, float *x, const float *m)
{
    __shared__ float lut[16];
    load_lut(lut);
    const uint32_t e = blockIdx.x * LIN_WARPS + (threadIdx.x >> 5);
    if (e >= G.rows) return;
    float g[1] = { 0.0f }, f[1] = { 0.0f };
    row_dot<1>(G.a + (size_t)e * G.row_bytes, G.gtype, G.cols, gl, 0, 1, g, lut);
    row_dot<1>(F.a + (size_t)e * F.row_bytes, F.gtype, F.cols, gl, 0, 1, f, lut);
    const float gv = warp_sum(g[0]) * (G.scale ? G.scale[0] : 1.0f);
    const float fv = warp_sum(f[0]) * (F.scale ? F.scale[0] : 1.0f);
    if ((threadIdx.x & 31) == 0) x[e] = x[e] - tanhf(fv) * x[e] + tanhf(gv) * m[e];
}

/* MoE gate_up for pair p = t * K + k: rows r and ff + r of expert sel[p],
 * through situ, into act[p][r]. */
__global__ void k_moe_gate_up(DMat W, const int32_t *sel, uint32_t K, const float *x, uint32_t xs, uint32_t ff,
                              float *act, float beta, float lbeta)
{
    __shared__ float lut[16];
    load_lut(lut);
    const uint32_t r = blockIdx.x * LIN_WARPS + (threadIdx.x >> 5);
    const uint32_t p = blockIdx.y;
    if (r >= ff) return;
    const int32_t ex = sel[p];
    const uint8_t *base = W.a + (size_t)ex * W.mat_bytes;
    const float *xr = x + (size_t)(p / K) * xs;
    float g[1] = { 0.0f }, u[1] = { 0.0f };
    row_dot<1>(base + (size_t)r * W.row_bytes, W.gtype, W.cols, xr, xs, 1, g, lut);
    row_dot<1>(base + (size_t)(ff + r) * W.row_bytes, W.gtype, W.cols, xr, xs, 1, u, lut);
    const float gs = W.scale ? W.scale[ex] : 1.0f;
    const float gv = warp_sum(g[0]) * gs, uv = warp_sum(u[0]) * gs;
    if ((threadIdx.x & 31) == 0) {
        const float ga = beta * tanhf(gv / beta) * sigm(gv);
        act[(size_t)p * ff + r] = ga * (lbeta > 0.0f ? lbeta * tanhf(uv / lbeta) : uv);
    }
}

/* Small-batch MoE (2..MG_TOK tokens, the short speculative verify): the pairs
 * are grouped by expert so each expert row is read once for all of its
 * tokens, not once per token. grp = [order][start][count][expert][n]: order
 * lists pairs expert-major (ties by pair index), groups are runs of it. */
#define MG_TOK 4
#define MG_PAIRS (MG_TOK * 16)   /* n_expert_used <= 16 */
__global__ void k_moe_group(const int32_t *sel, uint32_t P, int32_t *grp)
{
    __shared__ int32_t ord[MG_PAIRS], st[MG_PAIRS];
    const uint32_t p = threadIdx.x;
    int32_t *order = grp, *start = grp + MG_PAIRS, *count = grp + 2 * MG_PAIRS, *expert = grp + 3 * MG_PAIRS;
    if (p < P) {
        const int32_t e = sel[p];
        uint32_t rank = 0;
        for (uint32_t q = 0; q < P; q++) rank += sel[q] < e || (sel[q] == e && q < p);
        ord[rank] = (int32_t)p;
    }
    __syncthreads();
    if (p < P) st[p] = p == 0 || sel[ord[p - 1]] != sel[ord[p]];
    __syncthreads();
    if (p < P) {
        order[p] = ord[p];
        if (st[p]) {
            uint32_t g = 0, end = p + 1;
            for (uint32_t q = 0; q < p; q++) g += st[q];
            while (end < P && !st[end]) end++;
            start[g] = (int32_t)p;
            count[g] = (int32_t)(end - p);
            expert[g] = sel[ord[p]];
        }
    }
    if (p == 0) {
        uint32_t n = 0;
        for (uint32_t q = 0; q < P; q++) n += st[q];
        grp[4 * MG_PAIRS] = (int32_t)n;
    }
}

/* xg[i] = x[token of pair order[i]], so a group's inputs are contiguous. */
__global__ void k_moe_gather(const float *x, uint32_t xs, const int32_t *grp, uint32_t K, uint32_t E, float *xg)
{
    const float *src = x + (size_t)(grp[blockIdx.x] / (int32_t)K) * xs;
    for (uint32_t c = threadIdx.x; c < E; c += blockDim.x) xg[(size_t)blockIdx.x * E + c] = src[c];
}

template <int NT>
__global__ void k_moe_gate_up_g(DMat W, const int32_t *grp, const float *xg, uint32_t E, uint32_t ff, float *act,
                                float beta, float lbeta)
{
    if (blockIdx.y >= (uint32_t)grp[4 * MG_PAIRS]) return;
    __shared__ float lut[16];
    load_lut(lut);
    const uint32_t r = blockIdx.x * LIN_WARPS + (threadIdx.x >> 5);
    if (r >= ff) return;
    const int32_t off = grp[MG_PAIRS + blockIdx.y], ex = grp[3 * MG_PAIRS + blockIdx.y];
    const int nt = min(grp[2 * MG_PAIRS + blockIdx.y], NT);
    const uint8_t *base = W.a + (size_t)ex * W.mat_bytes;
    float g[NT], u[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) g[t] = u[t] = 0.0f;
    row_dot<NT>(base + (size_t)r * W.row_bytes, W.gtype, W.cols, xg + (size_t)off * E, E, nt, g, lut);
    row_dot<NT>(base + (size_t)(ff + r) * W.row_bytes, W.gtype, W.cols, xg + (size_t)off * E, E, nt, u, lut);
    const float gs = W.scale ? W.scale[ex] : 1.0f;
#pragma unroll
    for (int t = 0; t < NT; t++) {
        const float gv = warp_sum(g[t]) * gs, uv = warp_sum(u[t]) * gs;
        if (t < nt && (threadIdx.x & 31) == 0) {
            const float ga = beta * tanhf(gv / beta) * sigm(gv);
            act[(size_t)(off + t) * ff + r] = ga * (lbeta > 0.0f ? lbeta * tanhf(uv / lbeta) : uv);
        }
    }
}

/* act is in group order; dn is written back at the original pair index. */
template <int NT>
__global__ void k_moe_down_g(DMat W, const int32_t *grp, const float *act, uint32_t ff, float *dn)
{
    if (blockIdx.y >= (uint32_t)grp[4 * MG_PAIRS]) return;
    __shared__ float lut[16];
    load_lut(lut);
    const uint32_t r = blockIdx.x * LIN_WARPS + (threadIdx.x >> 5);
    if (r >= W.rows) return;
    const int32_t off = grp[MG_PAIRS + blockIdx.y], ex = grp[3 * MG_PAIRS + blockIdx.y];
    const int nt = min(grp[2 * MG_PAIRS + blockIdx.y], NT);
    float a[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) a[t] = 0.0f;
    row_dot<NT>(W.a + (size_t)ex * W.mat_bytes + (size_t)r * W.row_bytes, W.gtype, W.cols, act + (size_t)off * ff, ff,
                nt, a, lut);
    const float gs = W.scale ? W.scale[ex] : 1.0f;
#pragma unroll
    for (int t = 0; t < NT; t++) {
        const float v = warp_sum(a[t]);
        if (t < nt && (threadIdx.x & 31) == 0) dn[(size_t)grp[off + t] * W.rows + r] = v * gs;
    }
}

/* MoE down for pair p: dn[p][r] = down[sel[p]] row r . act[p]. */
__global__ void k_moe_down(DMat W, const int32_t *sel, const float *act, uint32_t ff, float *dn)
{
    __shared__ float lut[16];
    load_lut(lut);
    const uint32_t r = blockIdx.x * LIN_WARPS + (threadIdx.x >> 5);
    const uint32_t p = blockIdx.y;
    if (r >= W.rows) return;
    const int32_t ex = sel[p];
    float a[1] = { 0.0f };
    row_dot<1>(W.a + (size_t)ex * W.mat_bytes + (size_t)r * W.row_bytes, W.gtype, W.cols, act + (size_t)p * ff, ff, 1,
               a, lut);
    const float v = warp_sum(a[0]);
    if ((threadIdx.x & 31) == 0) dn[(size_t)p * W.rows + r] = v * (W.scale ? W.scale[ex] : 1.0f);
}

/* Routing of token blockIdx.x: sigmoid probs, top-K by probs + bias, the
 * selected probs renormalized and scaled. Ties go to the lower index. */
__global__ void k_topk(const float *logits, const float *bias, uint32_t NE, uint32_t K, float rscale, int32_t *sel,
                       float *wsel)
{
    __shared__ float sv[256];
    __shared__ int si[256];
    __shared__ float probs[256];
    const uint32_t t = blockIdx.x, i = threadIdx.x;
    float score = -INFINITY;
    bool ok = i < NE;   /* in range and not picked yet */
    probs[i] = 0.0f;
    if (ok) {
        probs[i] = sigm(logits[(size_t)t * NE + i]);
        score = probs[i] + (bias ? bias[i] : 0.0f);
        if (!(score > -INFINITY)) score = -INFINITY;   /* NaN: eligible, ranked last */
    }
    float sum = 0.0f;
    for (uint32_t k = 0; k < K; k++) {
        /* ineligible slots carry index INT_MAX so a tie at -inf never
         * re-picks an expert or picks one past NE */
        sv[i] = ok ? score : -INFINITY;
        si[i] = ok ? (int)i : 0x7fffffff;
        __syncthreads();
        for (uint32_t s = 128; s > 0; s >>= 1) {
            if (i < s) {
                const float a = sv[i], b = sv[i + s];
                if (b > a || (b == a && si[i + s] < si[i])) { sv[i] = b; si[i] = si[i + s]; }
            }
            __syncthreads();
        }
        const int best = si[0];
        __syncthreads();
        if (i == (uint32_t)best) ok = false;
        sum += probs[best];
        if (i == 0) {
            sel[t * K + k] = best;
            wsel[t * K + k] = probs[best];
        }
    }
    if (i == 0) {
        if (sum < 1e-20f) sum = 1e-20f;
        for (uint32_t k = 0; k < K; k++) wsel[t * K + k] = wsel[t * K + k] / sum * rscale;
    }
}

/* k_topk for NE <= 256 with one warp per token: lane l holds experts
 * l, l + 32, ... Same selection, ties and sums as k_topk. */
__global__ void k_topk_w(const float *logits, const float *bias, uint32_t NE, uint32_t K, float rscale, int32_t *sel,
                         float *wsel)
{
    const uint32_t t = blockIdx.x, lane = threadIdx.x;
    float pr[8], sc[8];
    bool ok[8];   /* in range and not picked yet */
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const uint32_t i = lane + 32u * j;
        ok[j] = i < NE;
        pr[j] = ok[j] ? sigm(logits[(size_t)t * NE + i]) : 0.0f;
        sc[j] = ok[j] ? pr[j] + (bias ? bias[i] : 0.0f) : -INFINITY;
        if (!(sc[j] > -INFINITY)) sc[j] = -INFINITY;   /* NaN: eligible, ranked last */
    }
    float sum = 0.0f, got[32];
    for (uint32_t k = 0; k < K; k++) {
        /* every pick is an in-range expert, even when the scores are all
         * -inf or NaN: those tie at -inf and go to the lowest index */
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (ok[j] && (sc[j] > bv || bi == 0x7fffffff)) { bv = sc[j]; bi = (int)(lane + 32u * j); }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        const uint32_t own = (uint32_t)bi & 31u;
        float p = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (lane == own && (uint32_t)bi == lane + 32u * j) { p = pr[j]; ok[j] = false; }
        p = __shfl_sync(0xffffffffu, p, own);
        sum += p;
        if (k < 32) got[k] = p;
        if (lane == 0) sel[t * K + k] = bi < (int)NE ? bi : 0;
    }
    if (lane == 0) {
        if (sum < 1e-20f) sum = 1e-20f;
        for (uint32_t k = 0; k < K && k < 32; k++) wsel[t * K + k] = got[k] / sum * rscale;
    }
}

/* out[t][c] = sum_k wsel[t][k] * dn[t * K + k][c], in slot order. */
__global__ void k_combine(const float *dn, const float *wsel, uint32_t K, uint32_t E, uint32_t n, float *out)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * E) return;
    const size_t t = i / E, c = i % E;
    float acc = 0.0f;
    for (uint32_t k = 0; k < K; k++) acc += wsel[t * K + k] * dn[(t * K + k) * E + c];
    out[i] = acc;
}

/* Row RMS norm (weight w or none) of x [n][len] into y (may alias x). */
__global__ void __launch_bounds__(1024) k_rmsnorm(const float *x, uint32_t xs, const float *w, float eps, float *y, uint32_t ys, uint32_t len)
{
    __shared__ float sh[32];
    const float *xr = x + (size_t)blockIdx.x * xs;
    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < len; c += blockDim.x) ss += xr[c] * xr[c];
    const float rs = rsqrtf(block_sum(ss, sh) / (float)len + eps);
    float *yr = y + (size_t)blockIdx.x * ys;
    for (uint32_t c = threadIdx.x; c < len; c += blockDim.x) yr[c] = xr[c] * rs * (w ? w[c] : 1.0f);
}

/* 1/rms of each row of x [n][len]. */
__global__ void __launch_bounds__(1024) k_rstd(const float *x, uint32_t len, float eps, float *rs)
{
    __shared__ float sh[32];
    const float *xr = x + (size_t)blockIdx.x * len;
    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < len; c += blockDim.x) ss += xr[c] * xr[c];
    const float v = rsqrtf(block_sum(ss, sh) / (float)len + eps);
    if (threadIdx.x == 0) rs[blockIdx.x] = v;
}

__global__ void k_add(float *y, const float *a, const float *b, size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

/* Depth attention sources: n_blk pooled blocks plus cur. */
struct MixSrc {
    const float *blk[N_POOL];
    const float *rs[N_POOL];
    uint32_t     n_blk;
};

/* out[(qi * n + t)][E] = softmax_k(q_qi . rms(src_k[t]) / sqrt E) mix of the
 * rms-normed sources. Block (qi, t): the queries of one token run side by
 * side, so the second one reads the token's sources from L2. */
__global__ void __launch_bounds__(1024) k_mix(MixSrc S, const float *cur, uint32_t n, uint32_t E, const float *query, float *out)
{
    __shared__ float part[32][N_POOL + 2];
    __shared__ float wk[N_POOL + 1];
    const uint32_t t = blockIdx.y, qi = blockIdx.x, nb = S.n_blk, NS = nb + 1;
    const float *q = query + (size_t)qi * E, *cr = cur + (size_t)t * E;
    float acc[N_POOL + 2];
#pragma unroll
    for (int k = 0; k < N_POOL + 2; k++) acc[k] = 0.0f;
    for (uint32_t c = threadIdx.x; c < E; c += blockDim.x) {
        const float qv = q[c], cv = cr[c];
#pragma unroll
        for (int k = 0; k < N_POOL; k++)
            if ((uint32_t)k < nb) acc[k] += qv * S.blk[k][(size_t)t * E + c];
        acc[N_POOL] += qv * cv;
        acc[N_POOL + 1] += cv * cv;
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int k = 0; k < N_POOL + 2; k++) {
        const float v = warp_sum(acc[k]);
        if (lane == 0) part[w][k] = v;
    }
    __syncthreads();
    if (w == 0) {
        /* lane k owns source k (lane nb is cur) */
        float tot = 0.0f;
        if (lane < N_POOL + 2)
            for (int i = 0; i < nw; i++) tot += part[i][lane];
        const float tcur = __shfl_sync(0xffffffffu, tot, N_POOL), tss = __shfl_sync(0xffffffffu, tot, N_POOL + 1);
        const float inv = rsqrtf((float)E);
        const float rcur = rsqrtf(tss / (float)E + 1e-6f);
        const bool on = (uint32_t)lane < NS;
        const float rs = !on ? 0.0f : (uint32_t)lane < nb ? S.rs[lane][t] : rcur;
        const float sc = on ? ((uint32_t)lane < nb ? tot : tcur) * rs * inv : -INFINITY;
        const float mx = warp_max(sc);
        const float ex = on ? expf(sc - mx) : 0.0f;
        float sum = 0.0f; /* serial, in source order, like the reference */
        for (uint32_t k = 0; k < NS; k++) sum += __shfl_sync(0xffffffffu, ex, k);
        if (on) wk[lane] = ex / sum * rs;
    }
    __syncthreads();
    float *o = out + ((size_t)qi * n + t) * E;
    for (uint32_t c = threadIdx.x; c < E; c += blockDim.x) {
        float v = 0.0f;
        for (uint32_t k = 0; k < nb; k++) v += wk[k] * S.blk[k][(size_t)t * E + c];
        o[c] = v + wk[nb] * cr[c];
    }
}

/* cat[t] = [rms(cur[t]), rms(msg[t])] for the loop controllers. */
__global__ void __launch_bounds__(1024) k_ctrl_cat(const float *cur, const float *msg, uint32_t E, float *cat)
{
    __shared__ float sh[32];
    const uint32_t t = blockIdx.x;
    const float *a = cur + (size_t)t * E, *b = msg + (size_t)t * E;
    float sa = 0.0f, sb = 0.0f;
    for (uint32_t c = threadIdx.x; c < E; c += blockDim.x) { sa += a[c] * a[c]; sb += b[c] * b[c]; }
    const float ra = rsqrtf(block_sum(sa, sh) / (float)E + 1e-6f);
    const float rb = rsqrtf(block_sum(sb, sh) / (float)E + 1e-6f);
    float *o = cat + (size_t)t * 2 * E;
    for (uint32_t c = threadIdx.x; c < E; c += blockDim.x) { o[c] = a[c] * ra; o[E + c] = b[c] * rb; }
}

/* x <- x - tanh(f) x + tanh(g) m */
__global__ void k_ctrl_mix(float *x, const float *gn, const float *fg, const float *m, size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] - tanhf(fg[i]) * x[i] + tanhf(gn[i]) * m[i];
}

/* Causal short convolution with residual of x [n][C] (inputs of this call)
 * after the visit history rows 0..2, into y; the history keeps the inputs
 * (all of them for n <= HMAX, else the last three) at rows 3... */
__global__ void k_conv(float *hist, uint32_t NC, uint32_t off, const float *x, float *y, const float *wT,
                       const float *dyn, uint32_t hs, float scale, uint32_t n, uint32_t C)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * C) return;
    const uint32_t t = (uint32_t)(i / C), c = (uint32_t)(i % C);
    float h[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const uint32_t idx = t + (uint32_t)k;
        h[k] = idx < 3 ? hist[(size_t)idx * NC + off + c] : x[(size_t)(idx - 3) * C + c];
    }
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; k++) acc += wT[(size_t)k * C + c] * h[k];
    if (dyn) {
        const float *tp = dyn + ((size_t)t * (C / hs) + c / hs) * 4;
#pragma unroll
        for (int l = 0; l < 4; l++) acc += tp[l] * h[3 - l];
    }
    y[i] = (h[3] + acc) * scale;
    if (n <= HMAX) hist[(size_t)(3 + t) * NC + off + c] = h[3];
    else if (t + 3 >= n) hist[(size_t)(3 + t + 3 - n) * NC + off + c] = h[3];
}

/* Conv history rows keep..keep+2 -> 0..2 for every visit (column-wise, so
 * overlapping rows are safe). */
__global__ void k_commit(float *hist, uint32_t n_visits, uint32_t NC, uint32_t vstride, uint32_t keep)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n_visits * NC) return;
    float *h = hist + (i / NC) * vstride + i % NC;
    const float a = h[(size_t)keep * NC], b = h[(size_t)(keep + 1) * NC], c = h[(size_t)(keep + 2) * NC];
    h[0] = a;
    h[NC] = b;
    h[2 * (size_t)NC] = c;
}

/* KV cache rows are F32, or F16 for long contexts. */
/* Q8: int8 rows of HD with one float scale per (slot, KV head), the scales
 * after the cap * KVr bytes of the cache. K rows are norm-clipped and V
 * rows RMS-normalized, so a row's absmax scale loses little. idx is the
 * element index (slot * KVr + g * HD + d). */
__device__ __forceinline__ float4 kv_ld4(const int8_t *b, size_t idx, uint32_t cap, size_t KVr)
{
    const char4 c = *(const char4 *)(b + idx);
    const float sc = ((const float *)(b + (size_t)cap * KVr))[idx / HD];
    return make_float4(c.x * sc, c.y * sc, c.z * sc, c.w * sc);
}
__device__ __forceinline__ float4 kv_ld4(const float *p) { return *(const float4 *)p; }
__device__ __forceinline__ float4 kv_ld4(const __half *p)
{
    const uint2 u = *(const uint2 *)p;
    const float2 a = __half22float2(*(const __half2 *)&u.x), b = __half22float2(*(const __half2 *)&u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void kv_st(float *p, float v) { *p = v; }
__device__ __forceinline__ void kv_st(__half *p, float v) { *p = __float2half_rn(v); }
template <typename KT>
__device__ __forceinline__ float4 kv_ld4(const KT *b, size_t idx, uint32_t, size_t) { return kv_ld4(b + idx); }

__device__ float block_max(float v, float *sh)
{
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    v = lane < nw ? sh[lane] : 0.0f;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

/* Store element idx of a head row; every thread of the (HD-thread) block calls. */
template <typename KT>
__device__ __forceinline__ void kv_row_st(KT *b, size_t idx, uint32_t, size_t, float v, float *) { kv_st(b + idx, v); }
__device__ __forceinline__ void kv_row_st(int8_t *b, size_t idx, uint32_t cap, size_t KVr, float v, float *sh)
{
    const float amax = block_max(fabsf(v), sh);
    const float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
    b[idx] = (int8_t)__float2int_rn(fminf(fmaxf(v / sc, -127.0f), 127.0f));
    if ((idx % HD) == 0) ((float *)(b + (size_t)cap * KVr))[idx / HD] = sc;
}

/* Q and R clip with log scaling (blocks y < NH), K clip and V norm plus the
 * cache write (blocks y >= NH). blockDim = HD. */
template <typename KT>
__global__ void k_qk_post(float *q, float *r, const float *kx, const float *vx, const float *qclip, const float *rclip,
                          KT *Kc, KT *Vc, uint32_t pos0, const uint32_t *dpos, uint32_t NH, uint32_t NKV,
                          uint32_t NR, int swa,
                          uint32_t cap, uint32_t log_floor, float qk_clip, float rel_clip, float log_alpha, float eps)
{
    __shared__ float sh[32];
    if (dpos) pos0 = *dpos;
    const uint32_t t = blockIdx.x, y = blockIdx.y, i = threadIdx.x, p = pos0 + t;
    const size_t QD = (size_t)NH * HD, KVr = (size_t)NKV * HD;
    if (y < NH) {
        float tau = 1.0f;
        if (!swa) {
            const float xx = ((float)p + 1.0f) / (float)log_floor;
            tau = 1.0f + log_alpha * logf(xx > 1.0f ? xx : 1.0f);
        }
        float *qr = q + t * QD + (size_t)y * HD;
        const float v = qr[i] * qclip[(size_t)y * HD + i];
        float f = qk_clip / (sqrtf(block_sum(v * v, sh)) + 1e-6f);
        qr[i] = v * fminf(f, 1.0f) * tau;
        float *rr = r + ((size_t)t * NH + y) * NR;
        const float rv = i < NR ? rr[i] * rclip[(size_t)y * NR + i] : 0.0f;
        f = rel_clip / (sqrtf(block_sum(rv * rv, sh)) + 1e-6f);
        if (i < NR) rr[i] = rv * fminf(f, 1.0f) * tau;
        return;
    }
    const uint32_t g = y - NH;
    const uint32_t slot = swa ? p % cap : p;
    const float kv = kx[t * KVr + (size_t)g * HD + i];
    const float f = qk_clip / (sqrtf(block_sum(kv * kv, sh)) + 1e-6f);
    kv_row_st(Kc, (size_t)slot * KVr + (size_t)g * HD + i, cap, KVr, kv * fminf(f, 1.0f), sh);
    const float vv = vx[t * KVr + (size_t)g * HD + i];
    const float rs = rsqrtf(block_sum(vv * vv, sh) / (float)HD + eps);
    kv_row_st(Vc, (size_t)slot * KVr + (size_t)g * HD + i, cap, KVr, vv * rs, sh);
}

/* Attention partials: block (t, h, split) runs keys [lo + split * chunk,
 * ...) of token t with an online softmax per warp and writes (m, l, acc[HD])
 * to part. 4 warps, each lane owns 4 dims. */
template <typename KT>
__global__ void k_attn(const float *q, const float *r, const KT *Kc, const KT *Vc, const float *rel_bias_t,
                       float *part, uint32_t pos0, const uint32_t *dpos, uint32_t NH, uint32_t NKV, uint32_t NR,
                       uint32_t EXT, int swa,
                       uint32_t cap, uint32_t n_swa, uint32_t chunk, uint32_t nsplit)
{
    __shared__ float sm[4], sl[4], sacc[4][HD];
    const uint32_t t = blockIdx.x, h = blockIdx.y, sp = blockIdx.z;
    const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (dpos) pos0 = *dpos;
    const uint32_t p = pos0 + t, g = h / (NH / NKV);
    const uint32_t lo = swa && p + 1 > n_swa ? p + 1 - n_swa : 0;
    const uint32_t nk = p - lo + 1;
    if (chunk == 0) chunk = (nk + nsplit - 1) / nsplit;
    const uint32_t j0 = sp * chunk, j1 = min(nk, j0 + chunk);
    const size_t QD = (size_t)NH * HD, KVr = (size_t)NKV * HD;
    const float4 qv = *(const float4 *)(q + t * QD + (size_t)h * HD + lane * 4);
    const float rl = lane < NR ? r[((size_t)t * NH + h) * NR + lane] : 0.0f;
    const float ks = rsqrtf((float)HD);
    float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t jk = j0 + w; jk < j1; jk += 4) {
        const uint32_t pk = lo + jk, d = p - pk;
        const size_t row = (size_t)(swa ? pk % cap : pk) * KVr + (size_t)g * HD + lane * 4;
        const float4 kv = kv_ld4(Kc, row, cap, KVr);
        float s = (qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w) * ks;
        if (d < EXT && lane < NR) s += rl * rel_bias_t[(size_t)lane * EXT + d];
        s = warp_sum(s);
        const float mn = fmaxf(m, s), corr = expf(m - mn), e = expf(s - mn);
        const float4 vv = kv_ld4(Vc, row, cap, KVr);
        l = l * corr + e;
        a0 = a0 * corr + e * vv.x;
        a1 = a1 * corr + e * vv.y;
        a2 = a2 * corr + e * vv.z;
        a3 = a3 * corr + e * vv.w;
        m = mn;
    }
    if (lane == 0) { sm[w] = m; sl[w] = l; }
    sacc[w][lane * 4] = a0;
    sacc[w][lane * 4 + 1] = a1;
    sacc[w][lane * 4 + 2] = a2;
    sacc[w][lane * 4 + 3] = a3;
    __syncthreads();
    float M = -INFINITY;
    for (int k = 0; k < 4; k++) M = fmaxf(M, sm[k]);
    float *pp = part + (((size_t)t * NH + h) * nsplit + sp) * (HD + 2);
    const uint32_t i = threadIdx.x;
    float o = 0.0f, L = 0.0f;
    for (int k = 0; k < 4; k++) {
        const float sc = sm[k] == -INFINITY ? 0.0f : expf(sm[k] - M);
        o += sacc[k][i] * sc;
        L += sl[k] * sc;
    }
    pp[2 + i] = o;
    if (i == 0) { pp[0] = M; pp[1] = L; }
}

/* k_attn for all HPG heads of KV group g (block (t, g, split)): each K/V
 * row is read once for the group, not once per head. Same per-head math
 * and order as k_attn. */
template <typename KT, int HPG>
__global__ void k_attn_g(const float *q, const float *r, const KT *Kc, const KT *Vc, const float *rel_bias_t,
                         float *part, uint32_t pos0, const uint32_t *dpos, uint32_t NH, uint32_t NKV, uint32_t NR,
                         uint32_t EXT, int swa, uint32_t cap, uint32_t n_swa, uint32_t chunk, uint32_t nsplit)
{
    __shared__ float sm[4][HPG], sl[4][HPG], sacc[4][HPG][HD];
    const uint32_t t = blockIdx.x, g = blockIdx.y, sp = blockIdx.z;
    const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (dpos) pos0 = *dpos;
    const uint32_t p = pos0 + t;
    const uint32_t lo = swa && p + 1 > n_swa ? p + 1 - n_swa : 0;
    const uint32_t nk = p - lo + 1;
    if (chunk == 0) chunk = (nk + nsplit - 1) / nsplit;
    const uint32_t j0 = sp * chunk, j1 = min(nk, j0 + chunk);
    const size_t QD = (size_t)NH * HD, KVr = (size_t)NKV * HD;
    const float ks = rsqrtf((float)HD);
    float4 qv[HPG];
    float rl[HPG], m[HPG], l[HPG], a0[HPG], a1[HPG], a2[HPG], a3[HPG];
#pragma unroll
    for (int k = 0; k < HPG; k++) {
        const uint32_t h = g * HPG + k;
        qv[k] = *(const float4 *)(q + t * QD + (size_t)h * HD + lane * 4);
        rl[k] = lane < NR ? r[((size_t)t * NH + h) * NR + lane] : 0.0f;
        m[k] = -INFINITY;
        l[k] = a0[k] = a1[k] = a2[k] = a3[k] = 0.0f;
    }
    for (uint32_t jk = j0 + w; jk < j1; jk += 4) {
        const uint32_t pk = lo + jk, d = p - pk;
        const size_t row = (size_t)(swa ? pk % cap : pk) * KVr + (size_t)g * HD + lane * 4;
        const float4 kv = kv_ld4(Kc, row, cap, KVr);
        const float4 vv = kv_ld4(Vc, row, cap, KVr);
        const bool rb = d < EXT && lane < NR;
        const float bt = rb ? rel_bias_t[(size_t)lane * EXT + d] : 0.0f;
#pragma unroll
        for (int k = 0; k < HPG; k++) {
            float s = (qv[k].x * kv.x + qv[k].y * kv.y + qv[k].z * kv.z + qv[k].w * kv.w) * ks;
            if (rb) s += rl[k] * bt;
            s = warp_sum(s);
            const float mn = fmaxf(m[k], s), corr = expf(m[k] - mn), e = expf(s - mn);
            l[k] = l[k] * corr + e;
            a0[k] = a0[k] * corr + e * vv.x;
            a1[k] = a1[k] * corr + e * vv.y;
            a2[k] = a2[k] * corr + e * vv.z;
            a3[k] = a3[k] * corr + e * vv.w;
            m[k] = mn;
        }
    }
#pragma unroll
    for (int k = 0; k < HPG; k++) {
        if (lane == 0) { sm[w][k] = m[k]; sl[w][k] = l[k]; }
        sacc[w][k][lane * 4] = a0[k];
        sacc[w][k][lane * 4 + 1] = a1[k];
        sacc[w][k][lane * 4 + 2] = a2[k];
        sacc[w][k][lane * 4 + 3] = a3[k];
    }
    __syncthreads();
    const uint32_t i = threadIdx.x;
#pragma unroll
    for (int k = 0; k < HPG; k++) {
        float M = -INFINITY;
        for (int j = 0; j < 4; j++) M = fmaxf(M, sm[j][k]);
        float o = 0.0f, L = 0.0f;
        for (int j = 0; j < 4; j++) {
            const float sc = sm[j][k] == -INFINITY ? 0.0f : expf(sm[j][k] - M);
            o += sacc[j][k][i] * sc;
            L += sl[j][k] * sc;
        }
        float *pp = part + (((size_t)t * NH + g * HPG + k) * nsplit + sp) * (HD + 2);
        pp[2 + i] = o;
        if (i == 0) { pp[0] = M; pp[1] = L; }
    }
}

template <typename KT>
static bool attn_g_launch(dim3 grid, cudaStream_t st, uint32_t hpg, const float *q, const float *r, const KT *Kc,
                          const KT *Vc, const float *rb, float *part, uint32_t pos0, const uint32_t *dp, uint32_t NH,
                          uint32_t NKV, uint32_t NR, uint32_t EXT, int swa, uint32_t cap, uint32_t n_swa,
                          uint32_t chunk, uint32_t nsplit)
{
#define AG(H) k_attn_g<KT, H><<<grid, 128, 0, st>>>(q, r, Kc, Vc, rb, part, pos0, dp, NH, NKV, NR, EXT, swa, cap, \
                                                    n_swa, chunk, nsplit)
    switch (hpg) {
    case 2: AG(2); return true;
    case 3: AG(3); return true;
    case 4: AG(4); return true;
    default: return false;
    }
#undef AG
}

/* Combine the splits of (t, h) with the sink logit and the sigmoid gate. */
__global__ void k_attn_comb(const float *part, const float *sink, const float *gate, float *out, uint32_t NH,
                            uint32_t nsplit, uint32_t nsp_used)
{
    const uint32_t t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const float *pp = part + ((size_t)t * NH + h) * nsplit * (HD + 2);
    const float sk = sink[(size_t)t * NH + h];
    float M = sk;
    for (uint32_t s = 0; s < nsp_used; s++) M = fmaxf(M, pp[s * (HD + 2)]);
    float L = expf(sk - M), o = 0.0f;
    for (uint32_t s = 0; s < nsp_used; s++) {
        const float m = pp[s * (HD + 2)];
        if (m == -INFINITY) continue;
        const float sc = expf(m - M);
        L += pp[s * (HD + 2) + 1] * sc;
        o += pp[s * (HD + 2) + 2 + i] * sc;
    }
    const size_t idx = (size_t)t * NH * HD + (size_t)h * HD + i;
    out[idx] = o / L * sigm(gate[idx]);
}

/* ─── tensor-core GEMM for batches (prefill, MoE grouped by expert) ─────── */

/* A tile is up to GM consecutive slots of one matrix: slots index perm (or
 * are the token rows themselves when perm is NULL). */
struct Tile {
    int32_t mat, start, count;
};

#define GM  64        /* token slots per tile */
#define GN  64        /* weight rows per tile */
#define GK  64        /* k per step (one NVFP4 block, two Q8_0 blocks) */
#define SKW (GK + 8)  /* half stride of the staged tiles */
#define SKC (GN + 4)  /* float stride of the staged output */
#define GEMM_MIN 8    /* smallest batch worth a GEMM */

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
#include <mma.h>
#endif

/* Dequantize weight rows r0.. (GN of them) at k0..k0+GK into Ws [GN][SKW]
 * as half. 128 threads, two per row. */
__device__ __forceinline__ void stage_w(const DMat &W, uint32_t mat, uint32_t r0, uint32_t k0, __half *Ws,
                                        const float *lut)
{
    const int rr = threadIdx.x >> 1, part = threadIdx.x & 1;
    __half *dst = Ws + rr * SKW + part * 32;
    const uint32_t r = r0 + rr;
    if (r >= W.rows) {
#pragma unroll
        for (int i = 0; i < 32; i++) dst[i] = __float2half(0.0f);
        return;
    }
    const uint8_t *row = W.a + (size_t)mat * W.mat_bytes + (size_t)r * W.row_bytes;
    if (W.gtype == GT_Q8_0) {
        const uint8_t *blk = row + (size_t)(k0 / 32 + part) * 34;
        const float d = __half2float(*(const __half *)blk);
        const uint16_t *qp = (const uint16_t *)(blk + 2);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const uint16_t v = qp[i];
            dst[2 * i] = __float2half(d * (float)(int8_t)(v & 0xFF));
            dst[2 * i + 1] = __float2half(d * (float)(int8_t)(v >> 8));
        }
    } else if (W.gtype == GT_NVFP4) {
        const uint8_t *blk = row + (size_t)(k0 / 64) * 36;
#pragma unroll
        for (int ss = 0; ss < 2; ss++) {
            const int sb = part * 2 + ss;
            const float sc = ue4m3(blk[sb]);
            const uint32_t *wp = (const uint32_t *)(blk + 4 + sb * 8);  /* 4-byte aligned only */
            const uint2 w = make_uint2(wp[0], wp[1]);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const uint32_t b = ((j < 4 ? w.x : w.y) >> (8 * (j & 3))) & 0xFF;
                dst[ss * 16 + j] = __float2half(lut[b & 15] * sc);
                dst[ss * 16 + j + 8] = __float2half(lut[b >> 4] * sc);
            }
        }
    } else if (W.gtype == GT_BF16) {
        const uint16_t *wb = (const uint16_t *)row;
#pragma unroll 8
        for (int i = 0; i < 32; i++) {
            const uint32_t c = k0 + part * 32 + i;
            dst[i] = __float2half(c < W.cols ? __uint_as_float((uint32_t)wb[c] << 16) : 0.0f);
        }
    } else {
        const float *wf = (const float *)row;
#pragma unroll 8
        for (int i = 0; i < 32; i++) {
            const uint32_t c = k0 + part * 32 + i;
            dst[i] = __float2half(c < W.cols ? wf[c] : 0.0f);
        }
    }
}

/* y[orow] = W[mat] x[xrow] for every slot of every tile. Block (row tile,
 * tile); 4 warps each own a 32 x 32 piece of the 64 x 64 output. Slot j of
 * a tile reads x row perm[j] / xdiv and writes y row perm[j] (j itself
 * without perm). */
__global__ void __launch_bounds__(128) k_gemm(DMat W, const Tile *tiles, const int32_t *n_tiles, uint32_t dense_n,
                                              const int32_t *perm, uint32_t xdiv, const float *x, uint32_t xs,
                                              float *y, uint32_t ys, float cap)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ __align__(32) unsigned char smem[(GM + GN) * SKW * 2 > GM * SKC * 4 ? (GM + GN) * SKW * 2 : GM * SKC * 4];
    __shared__ float lut[16];
    __shared__ int32_t xrow[GM], orow[GM];
    Tile tl;
    if (tiles) {
        if ((int32_t)blockIdx.y >= *n_tiles) return;
        tl = tiles[blockIdx.y];
    } else {
        tl.mat = 0;
        tl.start = (int32_t)(blockIdx.y * GM);
        tl.count = (int32_t)min((uint32_t)GM, dense_n - blockIdx.y * GM);
    }
    load_lut(lut);
    if (threadIdx.x < GM) {
        const int j = threadIdx.x;
        int32_t p = -1;
        if (j < tl.count) p = perm ? perm[tl.start + j] : tl.start + j;
        xrow[j] = p < 0 ? -1 : p / (int32_t)xdiv;
        orow[j] = p;
    }
    __syncthreads();
    __half *Xs = (__half *)smem, *Ws = Xs + GM * SKW;
    const uint32_t r0 = blockIdx.x * GN;
    const int warp = threadIdx.x >> 5, wm = warp >> 1, wn = warp & 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);
    for (uint32_t k0 = 0; k0 < W.cols; k0 += GK) {
        {
            const int tt = threadIdx.x >> 1, part = threadIdx.x & 1;
            __half2 *dst = (__half2 *)(Xs + tt * SKW + part * 32);
            const int32_t xr = xrow[tt];
            if (xr < 0) {
#pragma unroll
                for (int i = 0; i < 16; i++) dst[i] = __float2half2_rn(0.0f);
            } else {
                const float4 *src = (const float4 *)(x + (size_t)xr * xs + k0 + part * 32);
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const float4 v = src[i];
                    dst[2 * i] = __floats2half2_rn(v.x, v.y);
                    dst[2 * i + 1] = __floats2half2_rn(v.z, v.w);
                }
            }
        }
        stage_w(W, (uint32_t)tl.mat, r0, k0, Ws, lut);
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(a[i], Xs + (wm * 32 + i * 16) * SKW + kk, SKW);
#pragma unroll
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], Ws + (wn * 32 + j * 16) * SKW + kk, SKW);
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    float *Cs = (float *)smem;
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++)
            wmma::store_matrix_sync(Cs + (wm * 32 + i * 16) * SKC + wn * 32 + j * 16, acc[i][j], SKC,
                                    wmma::mem_row_major);
    __syncthreads();
    const float gs = W.scale ? W.scale[tl.mat] : 1.0f;
    for (int idx = threadIdx.x; idx < GM * GN; idx += 128) {
        const int tt = idx / GN, rr = idx % GN;
        const uint32_t r = r0 + rr;
        if (tt >= tl.count || r >= W.rows) continue;
        float v = Cs[tt * SKC + rr] * gs;
        if (cap > 0.0f) v = cap * tanhf(v / cap);
        y[(size_t)orow[tt] * ys + r] = v;
    }
#else
    (void)W; (void)tiles; (void)n_tiles; (void)dense_n; (void)perm; (void)xdiv; (void)x; (void)xs; (void)y;
    (void)ys; (void)cap;
#endif
}

/* Pipelined variant for Q8_0 and NVFP4 weights: the next k step's raw
 * weights and activations are loaded into registers while the tensor cores
 * work on the current one. TM tokens per tile (64 or 128). */
template <uint32_t GT, int TM>
__global__ void __launch_bounds__(128, 3) k_gemm_q(DMat W, const Tile *tiles, const int32_t *n_tiles, uint32_t dense_n,
                                                   const int32_t *perm, uint32_t xdiv, const float *x, uint32_t xs,
                                                   float *y, uint32_t ys, float cap)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int TPT = TM / 64;          /* token rows staged per thread */
    constexpr int FM = TM / 32;           /* 16-row fragments per warp along tokens */
    constexpr int SM_IN = (TM + GN) * SKW * 2, SM_OUT = TM * SKC * 4;
    __shared__ __align__(32) unsigned char smem[SM_IN > SM_OUT ? SM_IN : SM_OUT];
    __shared__ float lut[16];
    __shared__ int32_t xrow[TM], orow[TM];
    Tile tl;
    if (tiles) {
        if ((int32_t)blockIdx.y >= *n_tiles) return;
        tl = tiles[blockIdx.y];
    } else {
        tl.mat = 0;
        tl.start = (int32_t)(blockIdx.y * TM);
        tl.count = (int32_t)min((uint32_t)TM, dense_n - blockIdx.y * TM);
    }
    load_lut(lut);
    for (int j = threadIdx.x; j < TM; j += 128) {
        int32_t p = -1;
        if (j < tl.count) p = perm ? perm[tl.start + j] : tl.start + j;
        xrow[j] = p < 0 ? -1 : p / (int32_t)xdiv;
        orow[j] = p;
    }
    __syncthreads();
    __half *Xs = (__half *)smem, *Ws = Xs + TM * SKW;
    const uint32_t r0 = blockIdx.x * GN;
    const int warp = threadIdx.x >> 5, wm = warp >> 1, wn = warp & 1;
    const int half_ = threadIdx.x >> 1, part = threadIdx.x & 1;
    const uint32_t wr = r0 + half_;
    const bool wvalid = wr < W.rows;
    const uint8_t *wrow = W.a + (size_t)tl.mat * W.mat_bytes + (size_t)(wvalid ? wr : 0) * W.row_bytes;
    const float *xp[TPT];
#pragma unroll
    for (int u = 0; u < TPT; u++) {
        const int32_t xr = xrow[half_ + u * 64];
        xp[u] = xr < 0 ? NULL : x + (size_t)xr * xs + part * 32;
    }

    float4 xv[TPT][8];
    uint32_t wv[9];
    auto load = [&](uint32_t k0) {
#pragma unroll
        for (int u = 0; u < TPT; u++)
#pragma unroll
            for (int i = 0; i < 8; i++)
                xv[u][i] = xp[u] ? ((const float4 *)(xp[u] + k0))[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (GT == GT_Q8_0) {
            /* blocks 2j (4-aligned) and 2j+1 (2 mod 4): read 9 aligned words */
            const uint32_t *p = (const uint32_t *)(wrow + (size_t)(k0 / 64) * 68 + part * 32);
#pragma unroll
            for (int i = 0; i < 9; i++) wv[i] = p[i];
        } else {
            const uint32_t *p = (const uint32_t *)(wrow + (size_t)(k0 / 64) * 36);
            wv[0] = p[0];
#pragma unroll
            for (int i = 0; i < 4; i++) wv[1 + i] = p[1 + part * 4 + i];
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int u = 0; u < TPT; u++) {
            __half2 *dst = (__half2 *)(Xs + (half_ + u * 64) * SKW + part * 32);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                dst[2 * i] = __floats2half2_rn(xv[u][i].x, xv[u][i].y);
                dst[2 * i + 1] = __floats2half2_rn(xv[u][i].z, xv[u][i].w);
            }
        }
        __half2 *dw = (__half2 *)(Ws + half_ * SKW + part * 32);
        if (!wvalid) {
#pragma unroll
            for (int i = 0; i < 16; i++) dw[i] = __float2half2_rn(0.0f);
            return;
        }
        if (GT == GT_Q8_0) {
            float d;
            uint32_t q[8];
            if (part == 0) {
                d = __half2float(__ushort_as_half((unsigned short)(wv[0] & 0xFFFF)));
#pragma unroll
                for (int i = 0; i < 8; i++) q[i] = __byte_perm(wv[i], wv[i + 1], 0x5432);
            } else {
                d = __half2float(__ushort_as_half((unsigned short)(wv[0] >> 16)));
#pragma unroll
                for (int i = 0; i < 8; i++) q[i] = wv[1 + i];
            }
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int v = (int)q[i];
                dw[2 * i] = __floats2half2_rn(d * (float)(int8_t)(v), d * (float)(int8_t)(v >> 8));
                dw[2 * i + 1] = __floats2half2_rn(d * (float)(int8_t)(v >> 16), d * (float)(int8_t)(v >> 24));
            }
        } else {
#pragma unroll
            for (int ss = 0; ss < 2; ss++) {
                const float sc = ue4m3((wv[0] >> (8 * (part * 2 + ss))) & 0xFF);
                __half *dh = (__half *)dw + ss * 16;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const uint32_t b = (wv[1 + ss * 2 + (j >> 2)] >> (8 * (j & 3))) & 0xFF;
                    dh[j] = __float2half(lut[b & 15] * sc);
                    dh[j + 8] = __float2half(lut[b >> 4] * sc);
                }
            }
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][2];
#pragma unroll
    for (int i = 0; i < FM; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);
    load(0);
    for (uint32_t k0 = 0; k0 < W.cols; k0 += GK) {
        store();
        __syncthreads();
        if (k0 + GK < W.cols) load(k0 + GK);
#pragma unroll
        for (int kk = 0; kk < GK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[FM];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
            for (int i = 0; i < FM; i++)
                wmma::load_matrix_sync(a[i], Xs + (wm * (TM / 2) + i * 16) * SKW + kk, SKW);
#pragma unroll
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], Ws + (wn * 32 + j * 16) * SKW + kk, SKW);
#pragma unroll
            for (int i = 0; i < FM; i++)
#pragma unroll
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    float *Cs = (float *)smem;
#pragma unroll
    for (int i = 0; i < FM; i++)
#pragma unroll
        for (int j = 0; j < 2; j++)
            wmma::store_matrix_sync(Cs + (wm * (TM / 2) + i * 16) * SKC + wn * 32 + j * 16, acc[i][j], SKC,
                                    wmma::mem_row_major);
    __syncthreads();
    const float gs = W.scale ? W.scale[tl.mat] : 1.0f;
    for (int idx = threadIdx.x; idx < TM * GN; idx += 128) {
        const int tt = idx / GN, rr = idx % GN;
        const uint32_t r = r0 + rr;
        if (tt >= tl.count || r >= W.rows) continue;
        float v = Cs[tt * SKC + rr] * gs;
        if (cap > 0.0f) v = cap * tanhf(v / cap);
        y[(size_t)orow[tt] * ys + r] = v;
    }
#else
    (void)W; (void)tiles; (void)n_tiles; (void)dense_n; (void)perm; (void)xdiv; (void)x; (void)xs; (void)y;
    (void)ys; (void)cap;
#endif
}

/* Group the pairs by expert: perm lists the pairs of expert 0, then 1, ...;
 * tiles cut each expert's run into GM slots. One block of 1024 threads. */
__global__ void k_route_sort(const int32_t *sel, uint32_t P, uint32_t NE, int32_t *perm, Tile *tiles,
                             int32_t *n_tiles)
{
    __shared__ int32_t cnt[256], off[256], cur[256];
    for (uint32_t e = threadIdx.x; e < NE; e += blockDim.x) { cnt[e] = 0; cur[e] = 0; }
    __syncthreads();
    for (uint32_t p = threadIdx.x; p < P; p += blockDim.x) atomicAdd(&cnt[sel[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t o = 0, nt = 0;
        for (uint32_t e = 0; e < NE; e++) {
            off[e] = o;
            for (int32_t s0 = 0; s0 < cnt[e]; s0 += GM) {
                Tile t;
                t.mat = (int32_t)e;
                t.start = o + s0;
                t.count = min(GM, cnt[e] - s0);
                tiles[nt++] = t;
            }
            o += cnt[e];
        }
        *n_tiles = nt;
    }
    __syncthreads();
    for (uint32_t p = threadIdx.x; p < P; p += blockDim.x) {
        const int32_t e = sel[p];
        perm[off[e] + atomicAdd(&cur[e], 1)] = (int32_t)p;
    }
}

/* acth[p][r] = half(situ(gu[p][r], gu[p][ff + r])), the input of k_mm */
__global__ void k_situ_h(const float *gu, uint32_t ff, size_t n, float beta, float lbeta, __half *acth)
{
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= n) return;
    const size_t p = i / ff, r = i % ff;  /* ff even: both lanes in one row */
    const float2 gv = *(const float2 *)(gu + p * 2 * ff + r), uv = *(const float2 *)(gu + p * 2 * ff + ff + r);
    const float g0 = beta * tanhf(gv.x / beta) * sigm(gv.x), g1 = beta * tanhf(gv.y / beta) * sigm(gv.y);
    const float u0 = lbeta > 0.0f ? lbeta * tanhf(uv.x / lbeta) : uv.x;
    const float u1 = lbeta > 0.0f ? lbeta * tanhf(uv.y / lbeta) : uv.y;
    *(__half2 *)(acth + i) = __floats2half2_rn(g0 * u0, g1 * u1);
}

/* act[p][r] = situ(gu[p][r], gu[p][ff + r]) */
__global__ void k_situ(const float *gu, uint32_t ff, size_t n, float beta, float lbeta, float *act)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t p = i / ff, r = i % ff;
    const float gv = gu[p * 2 * ff + r], uv = gu[p * 2 * ff + ff + r];
    const float ga = beta * tanhf(gv / beta) * sigm(gv);
    act[i] = ga * (lbeta > 0.0f ? lbeta * tanhf(uv / lbeta) : uv);
}

/* ─── tensor-core attention for batches ─────────────────────────────────── */

#define AQ 16  /* query tokens per block */
#define AK 64  /* keys per staged chunk */

__device__ __forceinline__ uint32_t pack_h2(float a, float b)
{
    __half2 h = __floats2half2_rn(a, b);
    return *(uint32_t *)&h;
}

__device__ __forceinline__ void mma16816(float *c, const uint32_t *a, uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void ldsm4(uint32_t *r, const void *p)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void ldsm4t(uint32_t *r, const void *p)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#else
    (void)r; (void)p;
#endif
}

#define ATQ 384 /* threads per k_attn_tc block: HPG heads x (ATQ / 32 / HPG) query tiles */
#define ATC_SPLIT 4 /* most key splits per k_attn_tc block */

/* Flash attention over the cache for QT * AQ tokens of one KV group (QT =
 * blockDim / 32 / HPG): warp w is query tile w / HPG of head
 * g * HPG + w % HPG; rows gid and gid + 8 of each mma tile are tokens
 * t0 + gid and t0 + gid + 8. Every staged key chunk serves all QT tiles; the
 * relative-bias rows for the chunk's distances are staged beside it. Same
 * math as k_attn + k_attn_comb (relative bias, sliding window, sink,
 * sigmoid gate). */
template <typename KT>
__global__ void __launch_bounds__(ATQ) k_attn_tc(const float *q, const float *r, const KT *Kc, const KT *Vc,
                                                 const float *rel_bias_t, const float *sink, const float *gate,
                                                 float *out, uint32_t n, uint32_t pos0, uint32_t NH, uint32_t NKV,
                                                 uint32_t NR, uint32_t EXT, int swa, uint32_t cap, uint32_t n_swa,
                                                 uint32_t nsplit, float *part)
{
    __shared__ __align__(16) __half Ks[AK][HD + 8];
    __shared__ __align__(16) __half Vs[AK][HD + 8];
    __shared__ __align__(16) float4 tab[128][4];
    const uint32_t HPG = NH / NKV, QT = blockDim.x / 32 / HPG, g = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const uint32_t tb = blockIdx.x * AQ * QT, t0 = tb + (warp / HPG) * AQ;
    const uint32_t h = g * HPG + warp % HPG;
    const uint32_t tA = t0 + gid, tB = tA + 8;
    const bool vA = tA < n, vB = tB < n;
    const uint32_t pA = pos0 + tA, pB = pos0 + tB;
    const size_t QD = (size_t)NH * HD, KVr = (size_t)NKV * HD;
    const float ks = rsqrtf((float)HD);

    uint32_t qa[HD / 16][4];
    {
        const float *qA = q + (size_t)tA * QD + (size_t)h * HD, *qB = q + (size_t)tB * QD + (size_t)h * HD;
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            const int c = kk * 16 + tig * 2;
            qa[kk][0] = vA ? pack_h2(qA[c] * ks, qA[c + 1] * ks) : 0u;
            qa[kk][1] = vB ? pack_h2(qB[c] * ks, qB[c + 1] * ks) : 0u;
            qa[kk][2] = vA ? pack_h2(qA[c + 8] * ks, qA[c + 9] * ks) : 0u;
            qa[kk][3] = vB ? pack_h2(qB[c + 8] * ks, qB[c + 9] * ks) : 0u;
        }
    }
    float rA[16], rB[16];
#pragma unroll
    for (int l = 0; l < 16; l++) {
        rA[l] = vA && (uint32_t)l < NR ? r[((size_t)tA * NH + h) * NR + l] : 0.0f;
        rB[l] = vB && (uint32_t)l < NR ? r[((size_t)tB * NH + h) * NR + l] : 0.0f;
    }
    float o[HD / 8][4];
#pragma unroll
    for (int i = 0; i < HD / 8; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;

    const uint32_t t_last = min(tb + AQ * QT, n) - 1, p_hi = pos0 + t_last, p_lo = pos0 + tb;
    const uint32_t lo = swa && p_lo + 1 > n_swa ? p_lo + 1 - n_swa : 0;
    /* split z of nsplit takes whole AK chunks [k0, k1) of the block's keys,
     * so no chunk straddles two splits */
    const uint32_t per = (((p_hi - lo + 1) + nsplit - 1) / nsplit + AK - 1) / AK * AK;
    const uint32_t k0 = lo + blockIdx.z * per;
    const uint32_t k1 = min(k0 + per, p_hi + 1);
    for (uint32_t kb = k0; kb < k1; kb += AK) {
        /* distances in this chunk: p_lo - (kb + AK - 1) .. p_hi - kb, at most
         * AQ * QT + AK - 1 <= 128 of them; tab[i] holds distance dbase + i */
        const int32_t dbase = (int32_t)p_lo - (int32_t)(kb + AK - 1);
        /* every distance in the chunk is past the bias table: the bias is 0
         * for all of it, so neither stage nor add it (block-uniform) */
        const bool far = dbase >= (int32_t)EXT;
        __syncthreads();
        if (!far)
        for (uint32_t i = threadIdx.x; i < 128 * 16; i += blockDim.x) {
            const int32_t d = dbase + (int32_t)(i >> 4);
            const uint32_t l = i & 15;
            ((float *)tab)[i] = d >= 0 && (uint32_t)d < EXT && l < NR ? rel_bias_t[(size_t)l * EXT + d] : 0.0f;
        }
        for (uint32_t i = threadIdx.x; i < AK * HD / 4; i += blockDim.x) {
            const uint32_t kr = i / (HD / 4), d4 = (i % (HD / 4)) * 4, pk = kb + kr;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (pk <= p_hi) kv = kv_ld4(Kc, (size_t)(swa ? pk % cap : pk) * KVr + (size_t)g * HD + d4, cap, KVr);
            *(__half2 *)&Ks[kr][d4] = __floats2half2_rn(kv.x, kv.y);
            *(__half2 *)&Ks[kr][d4 + 2] = __floats2half2_rn(kv.z, kv.w);
        }
        for (uint32_t i = threadIdx.x; i < AK * HD / 4; i += blockDim.x) {
            const uint32_t kr = i / (HD / 4), d4 = (i % (HD / 4)) * 4, pk = kb + kr;
            float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (pk <= p_hi) vv = kv_ld4(Vc, (size_t)(swa ? pk % cap : pk) * KVr + (size_t)g * HD + d4, cap, KVr);
            *(__half2 *)&Vs[kr][d4] = __floats2half2_rn(vv.x, vv.y);
            *(__half2 *)&Vs[kr][d4 + 2] = __floats2half2_rn(vv.z, vv.w);
        }
        __syncthreads();

        float sc[AK / 8][4];
#pragma unroll
        for (int j = 0; j < AK / 8; j += 2) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
            sc[j + 1][0] = sc[j + 1][1] = sc[j + 1][2] = sc[j + 1][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < HD / 16; kk++) {
                uint32_t b[4];
                ldsm4(b, &Ks[j * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                mma16816(sc[j], qa[kk], b[0], b[1]);
                mma16816(sc[j + 1], qa[kk], b[2], b[3]);
            }
        }
        float mxA = mA, mxB = mB;
        if (far) {
            /* keys all before p_lo - EXT: causal and in any window that
             * reaches them, so only the query rows' validity masks */
#pragma unroll
            for (int j = 0; j < AK / 8; j++) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const uint32_t pk = kb + j * 8 + tig * 2 + e;
                    const bool kA = vA && pk <= pA && (!swa || pA - pk < n_swa);
                    const bool kB = vB && pk <= pB && (!swa || pB - pk < n_swa);
                    sc[j][e] = kA ? sc[j][e] : -INFINITY;
                    sc[j][2 + e] = kB ? sc[j][2 + e] : -INFINITY;
                    mxA = fmaxf(mxA, sc[j][e]);
                    mxB = fmaxf(mxB, sc[j][2 + e]);
                }
            }
        } else
#pragma unroll
        for (int j = 0; j < AK / 8; j++) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const uint32_t pk = kb + j * 8 + tig * 2 + e;
                float s = -INFINITY;
                if (vA && pk <= pA && (!swa || pA - pk < n_swa)) {
                    const float4 *bt = tab[(int32_t)(pA - pk) - dbase];
                    s = sc[j][e];
#pragma unroll
                    for (int l4 = 0; l4 < 4; l4++) {
                        const float4 b = bt[l4];
                        s += rA[4 * l4] * b.x + rA[4 * l4 + 1] * b.y + rA[4 * l4 + 2] * b.z + rA[4 * l4 + 3] * b.w;
                    }
                }
                sc[j][e] = s;
                mxA = fmaxf(mxA, s);
                s = -INFINITY;
                if (vB && pk <= pB && (!swa || pB - pk < n_swa)) {
                    const float4 *bt = tab[(int32_t)(pB - pk) - dbase];
                    s = sc[j][2 + e];
#pragma unroll
                    for (int l4 = 0; l4 < 4; l4++) {
                        const float4 b = bt[l4];
                        s += rB[4 * l4] * b.x + rB[4 * l4 + 1] * b.y + rB[4 * l4 + 2] * b.z + rB[4 * l4 + 3] * b.w;
                    }
                }
                sc[j][2 + e] = s;
                mxB = fmaxf(mxB, s);
            }
        }
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
        const float cA = mxA == -INFINITY ? 1.0f : expf(mA - mxA), cB = mxB == -INFINITY ? 1.0f : expf(mB - mxB);
        float sA = 0.0f, sB = 0.0f;
#pragma unroll
        for (int j = 0; j < AK / 8; j++) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                sc[j][e] = sc[j][e] == -INFINITY ? 0.0f : expf(sc[j][e] - mxA);
                sc[j][2 + e] = sc[j][2 + e] == -INFINITY ? 0.0f : expf(sc[j][2 + e] - mxB);
                sA += sc[j][e];
                sB += sc[j][2 + e];
            }
        }
        sA += __shfl_xor_sync(0xffffffffu, sA, 1);
        sA += __shfl_xor_sync(0xffffffffu, sA, 2);
        sB += __shfl_xor_sync(0xffffffffu, sB, 1);
        sB += __shfl_xor_sync(0xffffffffu, sB, 2);
        lA = lA * cA + sA;
        lB = lB * cB + sB;
        mA = mxA;
        mB = mxB;
#pragma unroll
        for (int i = 0; i < HD / 8; i++) {
            o[i][0] *= cA;
            o[i][1] *= cA;
            o[i][2] *= cB;
            o[i][3] *= cB;
        }
#pragma unroll
        for (int kk = 0; kk < AK / 16; kk++) {
            const uint32_t a[4] = { pack_h2(sc[2 * kk][0], sc[2 * kk][1]), pack_h2(sc[2 * kk][2], sc[2 * kk][3]),
                                    pack_h2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]),
                                    pack_h2(sc[2 * kk + 1][2], sc[2 * kk + 1][3]) };
#pragma unroll
            for (int nt = 0; nt < HD / 8; nt += 2) {
                uint32_t b[4];
                ldsm4t(b, &Vs[kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][nt * 8 + (lane >> 4) * 8]);
                mma16816(o[nt], a, b[0], b[1]);
                mma16816(o[nt + 1], a, b[2], b[3]);
            }
        }
    }
    if (nsplit > 1) {
        /* unnormalized partials in k_attn_comb's layout: m, l, o[HD] */
        float *PA = part + (((size_t)tA * NH + h) * nsplit + blockIdx.z) * (HD + 2);
        float *PB = part + (((size_t)tB * NH + h) * nsplit + blockIdx.z) * (HD + 2);
        if (tig == 0) {
            if (vA) { PA[0] = mA; PA[1] = lA; }
            if (vB) { PB[0] = mB; PB[1] = lB; }
        }
#pragma unroll
        for (int nt = 0; nt < HD / 8; nt++) {
            const uint32_t d = nt * 8 + tig * 2;
            if (vA) *(float2 *)&PA[2 + d] = make_float2(o[nt][0], o[nt][1]);
            if (vB) *(float2 *)&PB[2 + d] = make_float2(o[nt][2], o[nt][3]);
        }
        return;
    }
    const float skA = vA ? sink[(size_t)tA * NH + h] : 0.0f, skB = vB ? sink[(size_t)tB * NH + h] : 0.0f;
    const float MA = fmaxf(mA, skA), MB = fmaxf(mB, skB);
    const float eA = mA == -INFINITY ? 0.0f : expf(mA - MA), eB = mB == -INFINITY ? 0.0f : expf(mB - MB);
    const float fA = eA / (lA * eA + expf(skA - MA)), fB = eB / (lB * eB + expf(skB - MB));
#pragma unroll
    for (int nt = 0; nt < HD / 8; nt++) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const uint32_t d = nt * 8 + tig * 2 + e;
            if (vA) {
                const size_t idx = (size_t)tA * QD + (size_t)h * HD + d;
                out[idx] = o[nt][e] * fA * sigm(gate[idx]);
            }
            if (vB) {
                const size_t idx = (size_t)tB * QD + (size_t)h * HD + d;
                out[idx] = o[nt][2 + e] * fB * sigm(gate[idx]);
            }
        }
    }
}

/* ─── mma.sync GEMM for batches (sm_80+) ───────────────────────────────── */

#define MN 128  /* weight rows per block */


/* xh[t][c] = half(x[t * xs + c]) for t < n, c < cols (cols % 4 == 0). */
__global__ void k_tohalf(const float *x, uint32_t xs, uint32_t n, uint32_t cols, __half *xh)
{
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= (size_t)n * cols) return;
    const size_t t = i / cols, c = i % cols;
    const float4 v = *(const float4 *)(x + t * xs + c);
    __half2 *d = (__half2 *)(xh + i);
    d[0] = __floats2half2_rn(v.x, v.y);
    d[1] = __floats2half2_rn(v.z, v.w);
}

/* y[orow] = W[mat] xh[xrow] like k_gemm, for Q8_0 / NVFP4 weights and half
 * activations (row stride xsh, a multiple of 8). Block = MN weight rows x TM
 * token slots, 8 warps as 2 (tokens) x 4 (32 rows each). The next k step is
 * fetched into registers while the tensor cores run the current one; the
 * epilogue writes straight from the accumulators. */
template <uint32_t GT, int TM>
__global__ void __launch_bounds__(256, 2) k_mm(DMat W, const Tile *tiles, const int32_t *n_tiles, uint32_t dense_n,
                                               const int32_t *perm, uint32_t xdiv, const __half *xh, uint32_t xsh,
                                               float *y, uint32_t ys, float cap)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MI = TM / 32;       /* m16 tiles per warp */
    constexpr int XU = TM * 8 / 256;  /* 16-byte activation pieces per thread per k step */
    __shared__ __align__(16) __half Xs[TM][SKW];
    __shared__ __align__(16) __half Ws[MN][SKW];
    __shared__ int32_t xrow[TM], orow[TM];
    Tile tl;
    if (tiles) {
        if ((int32_t)blockIdx.y >= *n_tiles) return;
        tl = tiles[blockIdx.y];
    } else {
        tl.mat = 0;
        tl.start = (int32_t)(blockIdx.y * TM);
        tl.count = (int32_t)min((uint32_t)TM, dense_n - blockIdx.y * TM);
    }
    for (int j = threadIdx.x; j < TM; j += 256) {
        int32_t p = -1;
        if (j < tl.count) p = perm ? perm[tl.start + j] : tl.start + j;
        xrow[j] = p < 0 ? -1 : p / (int32_t)xdiv;
        orow[j] = p;
    }
    __syncthreads();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp >> 2, wn = warp & 3;
    const uint32_t r0 = blockIdx.x * MN;
    const int wrr = tid >> 1, part = tid & 1;
    const bool wvalid = r0 + wrr < W.rows;
    const uint8_t *wrow = W.a + (size_t)tl.mat * W.mat_bytes + (size_t)(wvalid ? r0 + wrr : 0) * W.row_bytes;
    const __half *xp[XU];
#pragma unroll
    for (int u = 0; u < XU; u++) {
        const int idx = tid + u * 256, xr = xrow[idx >> 3];
        xp[u] = xr < 0 ? NULL : xh + (size_t)xr * xsh + (idx & 7) * 8;
    }

    uint4 xv[XU];
    uint32_t wv[9];
    auto load = [&](uint32_t k0) {
#pragma unroll
        for (int u = 0; u < XU; u++) xv[u] = xp[u] ? *(const uint4 *)(xp[u] + k0) : make_uint4(0u, 0u, 0u, 0u);
        if (GT == GT_Q8_0) {
            const uint32_t *p = (const uint32_t *)(wrow + (size_t)(k0 / 64) * 68 + part * 32);
#pragma unroll
            for (int i = 0; i < 9; i++) wv[i] = p[i];
        } else if (GT == GT_NVFP4) {
            const uint32_t *p = (const uint32_t *)(wrow + (size_t)(k0 / 64) * 36);
            wv[0] = p[0];
#pragma unroll
            for (int i = 0; i < 4; i++) wv[1 + i] = p[1 + part * 4 + i];
        }
    };
    auto store = [&](uint32_t k0) {
#pragma unroll
        for (int u = 0; u < XU; u++) {
            const int idx = tid + u * 256;
            *(uint4 *)&Xs[idx >> 3][(idx & 7) * 8] = xv[u];
        }
        /* 32 halves of row wrr built in registers, then four 16-byte stores
         * (conflict-free at the 144-byte row stride) */
        uint32_t hw[16];
        if (!wvalid) {
#pragma unroll
            for (int i = 0; i < 16; i++) hw[i] = 0u;
        } else if (GT == GT_F32) {
            const float4 *wf = (const float4 *)(wrow + (size_t)(k0 + part * 32) * 4);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const float4 v = wf[i];
                const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
                hw[2 * i] = *(const uint32_t *)&a;
                hw[2 * i + 1] = *(const uint32_t *)&b;
            }
        } else if (GT == GT_Q8_0) {
            uint32_t q[8];
            const uint32_t db = part == 0 ? wv[0] & 0xFFFFu : wv[0] >> 16;
            if (part == 0) {
#pragma unroll
                for (int i = 0; i < 8; i++) q[i] = __byte_perm(wv[i], wv[i + 1], 0x5432);
            } else {
#pragma unroll
                for (int i = 0; i < 8; i++) q[i] = wv[1 + i];
            }
            /* int8 b -> fp16 exactly: bits 0x64xx with xx = b ^ 0x80 are
             * 1024 + b + 128. d * b is then one fp16 rounding of the exact
             * product, the same as rounding the f32 product. */
            const uint32_t dd = db | (db << 16);
            const __half2 d2 = *(const __half2 *)&dd, off = __float2half2_rn(1152.0f);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const uint32_t x = q[i] ^ 0x80808080u;
                const uint32_t lo = __byte_perm(x, 0x64646464u, 0x4140u), hi = __byte_perm(x, 0x64646464u, 0x4342u);
                const __half2 a = __hmul2(__hsub2(*(const __half2 *)&lo, off), d2);
                const __half2 b = __hmul2(__hsub2(*(const __half2 *)&hi, off), d2);
                hw[2 * i] = *(const uint32_t *)&a;
                hw[2 * i + 1] = *(const uint32_t *)&b;
            }
        } else {
            /* e2m1 nibble (bits s e e m) -> fp16 bits s<<15 | eem<<9 is the value times
             * 2^-14 (e = 0, m = 1 lands on the 2^-15 subnormal = 0.5 * 2^-14);
             * both multiplies are exact in fp16, so this equals the LUT path */
            const __half2 c14 = __float2half2_rn(16384.0f);
#pragma unroll
            for (int ss = 0; ss < 2; ss++) {
                const __half2 sc = __float2half2_rn(ue4m3((wv[0] >> (8 * (part * 2 + ss))) & 0xFF));
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    /* bytes b0, b1 of this pair spread to the two half lanes */
                    const uint32_t sp = __byte_perm(wv[1 + ss * 2 + (j >> 1)], 0u, (j & 1) ? 0x4342u : 0x4140u);
                    const uint32_t lo = sp & 0x000F000Fu, hi = (sp >> 4) & 0x000F000Fu;
                    const uint32_t hl = ((lo & 0x00070007u) << 9) | ((lo & 0x00080008u) << 12);
                    const uint32_t hh = ((hi & 0x00070007u) << 9) | ((hi & 0x00080008u) << 12);
                    const __half2 vl = __hmul2(__hmul2(*(const __half2 *)&hl, c14), sc);
                    const __half2 vh = __hmul2(__hmul2(*(const __half2 *)&hh, c14), sc);
                    /* element 2j, 2j+1 = low nibbles; 8+2j, 8+2j+1 = high */
                    hw[ss * 8 + j] = *(const uint32_t *)&vl;
                    hw[ss * 8 + 4 + j] = *(const uint32_t *)&vh;
                }
            }
        }
        uint4 *dw = (uint4 *)&Ws[wrr][part * 32];
#pragma unroll
        for (int i = 0; i < 4; i++) dw[i] = make_uint4(hw[4 * i], hw[4 * i + 1], hw[4 * i + 2], hw[4 * i + 3]);
    };

    float acc[MI][4][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    /* 16-token m-tiles of this warp that hold any of the tile's tokens: an
     * expert tile is often far from full, and the rows past tl.count are
     * never written, so their MMAs are skipped (warp-uniform) */
    const int t_w = tl.count - wm * (int)(TM / 2);
    const int nv = t_w <= 0 ? 0 : t_w >= (int)(TM / 2) ? MI : (t_w + 15) / 16;
    load(0);
    for (uint32_t k0 = 0; k0 < W.cols; k0 += GK) {
        store(k0);
        __syncthreads();
        if (k0 + GK < W.cols) load(k0 + GK);
        if (nv > 0) {
#pragma unroll
            for (int kk = 0; kk < GK; kk += 16) {
                uint32_t a[MI][4], b[2][4];
#pragma unroll
                for (int i = 0; i < MI; i++)
                    if (i < nv) ldsm4(a[i], &Xs[wm * (TM / 2) + i * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
#pragma unroll
                for (int jj = 0; jj < 2; jj++)
                    ldsm4(b[jj], &Ws[wn * 32 + jj * 16 + (lane & 7) + ((lane >> 4) << 3)][kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int i = 0; i < MI; i++)
                    if (i < nv)
#pragma unroll
                        for (int j = 0; j < 4; j++)
                            mma16816(acc[i][j], a[i], b[j >> 1][(j & 1) * 2], b[j >> 1][(j & 1) * 2 + 1]);
            }
        }
        __syncthreads();
    }
    const float gs = W.scale ? W.scale[tl.mat] : 1.0f;
    const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int tt = wm * (TM / 2) + i * 16 + gid + hh * 8;
            if (tt >= tl.count) continue;
            float *yr = y + (size_t)orow[tt] * ys;
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const uint32_t r = r0 + wn * 32 + j * 8 + tig * 2 + e;
                    if (r >= W.rows) continue;
                    float v = acc[i][j][hh * 2 + e] * gs;
                    if (cap > 0.0f) v = cap * tanhf(v / cap);
                    yr[r] = v;
                }
        }
#else
    (void)W; (void)tiles; (void)n_tiles; (void)dense_n; (void)perm; (void)xdiv; (void)xh; (void)xsh; (void)y;
    (void)ys; (void)cap;
#endif
}

/* ─── session ───────────────────────────────────────────────────────────── */

struct InkGpu {
    const OcInklingModel *m;
    DModel  *g;
    cudaStream_t st;
    uint32_t n_ctx, B, NC, vstride, n_taps, max_split;
    uint32_t part_rows; /* token rows x splits the attention partials hold */
    uint32_t dec_swa_chunk, dec_max_split; /* one-token graph attention splits */
    uint32_t attn_qt;   /* query tiles per k_attn_tc block (OC_INK_CUDA_ATTN_QT) */
    uint32_t last_n;
    bool     last_big;
    bool     tc;        /* tensor cores (sm_70+): GEMM for batches */
    bool     tca;       /* sm_80+: mma.sync attention for batches */
    bool     no_q_gemm; /* OC_INK_CUDA_NO_QGEMM=1: generic GEMM only */
    bool     no_mma;    /* OC_INK_CUDA_NO_MMA=1: skip k_mm */
    bool     no_split;  /* OC_INK_CUDA_NO_SPLIT=1: one-token kernels as for prefill */
    bool     no_group;  /* OC_INK_CUDA_NO_GROUP=1: no expert-grouped small-batch MoE, per-head attention */
    /* xh holds half(xh_src) while xh_keep: callers set xh_keep around runs
     * of GEMMs whose shared input is not written in between */
    bool         xh_keep;
    const float *xh_src;
    uint32_t     xh_xs, xh_rows, xh_cols;
    uint32_t n_sm;
    __half  *xh;        /* half activations for k_mm */
    size_t   xh_cap;
    bool     graphing;  /* capturing the one-token graph: positions come from dpos */
    bool     no_graph;
    cudaGraphExec_t gexec;
    /* one-token loop controllers q/k/v run as parallel branches */
    cudaStream_t fst[2];
    cudaEvent_t  fev[3];
    bool         no_fork;   /* OC_INK_CUDA_NO_FORK=1: one stream */
    uint32_t *dpos, *h_pos;
    void    *kc[OC_INK_MAX_VISITS], *vc[OC_INK_MAX_VISITS];   /* element type kvt[vi] */
    uint8_t  kvt[OC_INK_MAX_VISITS];                         /* KV_F32 / KV_F16 / KV_Q8 */
    int      kv_mode;   /* 0 f32, 1 f16, 2 q8 full-attention + f16 sliding-window */
    size_t   kv_es;     /* bytes per sliding-window cache element */
    uint32_t cap[OC_INK_MAX_VISITS];
    float   *hist;
    float   *saved[OC_INK_SAVE_SLOTS];
    uint8_t *saved_swa[OC_INK_SAVE_SLOTS];
    bool     saved_host; /* saved_swa in pinned host memory (int8 caches: long context, GPU memory short) */
    float   *cur, *inp_sa, *in3, *mixed, *q, *kx, *vx, *kxc, *vxc, *r, *gt, *sink, *kdyn, *vdyn, *o, *a, *ac;
    float   *xm, *msg, *cat, *gl, *gn, *fg, *prelude, *bank_out, *router, *wsel, *act, *dn, *comb, *part, *logits;
    int32_t *sel, *perm, *n_tiles;
    int32_t *grp;       /* small-batch MoE groups: [P] order, [P] start, [P] count, [P] expert, n */
    Tile    *tiles;
    float   *gu;
    float   *pool[N_POOL], *pool_rs[N_POOL];
    float   *h_x, *h_logits, *h_taps;   /* pinned */
    void    *arena;
};

/* k_mm takes W (sm_80+, Q8_0 / NVFP4 / F32, not disabled) */
static bool mm_ok(const InkGpu *s, const DMat &W, int tm)
{
    return (W.gtype == GT_Q8_0 || W.gtype == GT_NVFP4 || W.gtype == GT_F32) && tm > 0 && s->tca && !s->no_mma;
}

/* k_mm over the half activations already in s->xh (row stride W.cols) */
static void mm_launch(InkGpu *s, const DMat &W, unsigned grid_y, const Tile *tiles, const int32_t *n_tiles,
                      uint32_t dense_n, const int32_t *perm, uint32_t xdiv, float *y, uint32_t ys, float cap)
{
    cudaStream_t st = s->st;
    /* 128-token tiles only while they still fill every SM twice */
    const int mt = !tiles && (size_t)((W.rows + MN - 1) / MN) * ((dense_n + 127) / 128) >= 2u * s->n_sm ? 128 : 64;
    const dim3 grid((W.rows + MN - 1) / MN, tiles ? grid_y : (dense_n + mt - 1) / mt);
    if (W.gtype == GT_F32 && mt == 128)
        k_mm<GT_F32, 128><<<grid, 256, 0, st>>>(W, tiles, n_tiles, dense_n, perm, xdiv, s->xh, W.cols, y, ys, cap);
    else if (W.gtype == GT_F32)
        k_mm<GT_F32, 64><<<grid, 256, 0, st>>>(W, tiles, n_tiles, dense_n, perm, xdiv, s->xh, W.cols, y, ys, cap);
    else if (W.gtype == GT_Q8_0 && mt == 128)
        k_mm<GT_Q8_0, 128><<<grid, 256, 0, st>>>(W, tiles, n_tiles, dense_n, perm, xdiv, s->xh, W.cols, y, ys, cap);
    else if (W.gtype == GT_Q8_0)
        k_mm<GT_Q8_0, 64><<<grid, 256, 0, st>>>(W, tiles, n_tiles, dense_n, perm, xdiv, s->xh, W.cols, y, ys, cap);
    else if (mt == 128)
        k_mm<GT_NVFP4, 128><<<grid, 256, 0, st>>>(W, tiles, n_tiles, dense_n, perm, xdiv, s->xh, W.cols, y, ys, cap);
    else
        k_mm<GT_NVFP4, 64><<<grid, 256, 0, st>>>(W, tiles, n_tiles, dense_n, perm, xdiv, s->xh, W.cols, y, ys, cap);
}

/* Launch the GEMM for W. sm_80+ with Q8_0/NVFP4: convert the xrows rows of
 * activations to half once, then k_mm. Else the pipelined wmma kernels
 * (16-byte aligned activations) or the generic one. With tiles, grid_y =
 * the tile bound (64-slot tiles); dense, the grid follows dense_n and tm. */
static void gemm_launch(InkGpu *s, const DMat &W, unsigned grid_y, int tm, const Tile *tiles,
                        const int32_t *n_tiles, uint32_t dense_n, const int32_t *perm, uint32_t xdiv, const float *x,
                        uint32_t xs, uint32_t xrows, float *y, uint32_t ys, float cap)
{
    cudaStream_t st = s->st;
    const bool qt = W.gtype == GT_Q8_0 || W.gtype == GT_NVFP4;
    if (mm_ok(s, W, tm) && ((uintptr_t)x & 15) == 0 && xs % 4 == 0 && (size_t)xrows * W.cols <= s->xh_cap) {
        if (!(s->xh_keep && s->xh_src == x && s->xh_xs == xs && s->xh_rows == xrows && s->xh_cols == W.cols)) {
            k_tohalf<<<(unsigned)(((size_t)xrows * W.cols / 4 + 255) / 256), 256, 0, st>>>(x, xs, xrows, W.cols, s->xh);
            s->xh_src = x; s->xh_xs = xs; s->xh_rows = xrows; s->xh_cols = W.cols;
        }
        mm_launch(s, W, grid_y, tiles, n_tiles, dense_n, perm, xdiv, y, ys, cap);
        return;
    }
    const bool q = qt && ((uintptr_t)x & 15) == 0 && tm > 0;
    if (tiles || !q) tm = 64;
    if (!tiles) grid_y = (dense_n + tm - 1) / tm;
    const dim3 grid((W.rows + GN - 1) / GN, grid_y);
    if (!q)
        k_gemm<<<grid, 128, 0, st>>>(W, tiles, n_tiles, dense_n, perm, xdiv, x, xs, y, ys, cap);
    else if (W.gtype == GT_Q8_0 && tm == 128)
        k_gemm_q<GT_Q8_0, 128><<<grid, 128, 0, st>>>(W, tiles, n_tiles, dense_n, perm, xdiv, x, xs, y, ys, cap);
    else if (W.gtype == GT_Q8_0)
        k_gemm_q<GT_Q8_0, 64><<<grid, 128, 0, st>>>(W, tiles, n_tiles, dense_n, perm, xdiv, x, xs, y, ys, cap);
    else if (tm == 128)
        k_gemm_q<GT_NVFP4, 128><<<grid, 128, 0, st>>>(W, tiles, n_tiles, dense_n, perm, xdiv, x, xs, y, ys, cap);
    else
        k_gemm_q<GT_NVFP4, 64><<<grid, 128, 0, st>>>(W, tiles, n_tiles, dense_n, perm, xdiv, x, xs, y, ys, cap);
}


extern "C" void ink_gpu_free(InkGpu *s)
{
    if (!s) return;
    if (s->st) cudaStreamSynchronize(s->st);
    if (s->gexec) cudaGraphExecDestroy(s->gexec);
    for (int i = 0; i < OC_INK_MAX_VISITS; i++) cudaFree(s->kc[i]);
    for (int i = 0; i < OC_INK_SAVE_SLOTS; i++) {
        cudaFree(s->saved[i]);
        if (s->saved_host) cudaFreeHost(s->saved_swa[i]);
        else cudaFree(s->saved_swa[i]);
    }
    cudaFree(s->hist);
    cudaFree(s->arena);
    cudaFreeHost(s->h_x);
    for (int i = 0; i < 2; i++) if (s->fst[i]) cudaStreamDestroy(s->fst[i]);
    for (int i = 0; i < 3; i++) if (s->fev[i]) cudaEventDestroy(s->fev[i]);
    if (s->st) cudaStreamDestroy(s->st);
    free(s);
}

template <typename P> static void carve(P **dst, uint8_t *base, size_t off) { *dst = (P *)(base + off); }

/* left free after a session for the drafter and the runtime (the save
 * slots' sliding-window copies live on the GPU); int8-cache sessions keep
 * those copies in host memory, so they leave less */
#define SESSION_RESERVE ((size_t)640 << 20)
#define SESSION_RESERVE_Q8 ((size_t)320 << 20)

enum { KV_F32, KV_F16, KV_Q8 };
static const char *const kv_mode_name[3] = { "f32", "f16", "q8+f16" };

static OcError gpu_new_b(const OcInklingModel *m, uint32_t n_ctx, uint32_t n_taps, uint32_t batch, int kv_mode,
                         size_t reserve, bool last, InkGpu **out)
{
    *out = NULL;
    InkGpu *s = (InkGpu *)calloc(1, sizeof *s);
    if (!s) return OC_ERR_OOM;
    s->m = m;
    s->g = (DModel *)m->gpu;
    s->n_ctx = n_ctx;
    s->B = batch;
    s->kv_mode = kv_mode;
    s->saved_host = kv_mode == 2;
    s->kv_es = kv_mode ? sizeof(__half) : sizeof(float);
    s->n_taps = n_taps;
    uint32_t n_pool = 0;
    for (uint32_t vi = 0; vi < m->n_visits; vi++) if (m->visit_layer[vi] % m->res_block == 0) n_pool++;
    if (n_pool > N_POOL) { free(s); return OC_ERR_MODEL; }
    const size_t B = s->B, E = m->n_embd, KV = (size_t)m->n_head_kv * HD, QD = (size_t)m->n_head * HD;
    const size_t NE = m->n_expert, K = m->n_expert_used, FF = m->n_ff_exp, P = B * K, F = sizeof(float);
    const size_t R = m->gate_rank ? m->gate_rank : 1, NH = m->n_head;
    s->NC = (uint32_t)(2 * KV + 2 * E);
    s->vstride = (uint32_t)((3 + HMAX) * s->NC);
    /* attention splits: n * nsplit <= B + 256 keeps the partials bounded */
    s->max_split = 256;
    OcError e = OC_OK;
#define TRY(x) do { if (e == OC_OK && (x) != cudaSuccess) e = OC_ERR_OOM; } while (0)
    TRY(cudaStreamCreateWithFlags(&s->st, cudaStreamDefault));
    for (int i = 0; i < 2; i++) TRY(cudaStreamCreateWithFlags(&s->fst[i], cudaStreamNonBlocking));
    for (int i = 0; i < 3; i++) TRY(cudaEventCreateWithFlags(&s->fev[i], cudaEventDisableTiming));
    {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        /* the tensor-core bodies exist only in code built for sm_70+/sm_80+:
         * a PTX-only build JIT-run on a newer card has empty stubs there, so
         * gate on the arch this file's kernels were compiled for as well */
        int built = 0, *d_arch = NULL;
        if (cudaMalloc((void **)&d_arch, sizeof(int)) == cudaSuccess) {
            k_arch_probe<<<1, 1, 0, s->st>>>(d_arch);
            if (cudaMemcpyAsync(&built, d_arch, sizeof(int), cudaMemcpyDeviceToHost, s->st) != cudaSuccess ||
                cudaStreamSynchronize(s->st) != cudaSuccess)
                built = 0;
            cudaFree(d_arch);
        }
        (void)cudaGetLastError();
        built /= 10;   /* __CUDA_ARCH__ 890 -> 89 */
        const char *ng = getenv("OC_INK_CUDA_NO_GEMM");
        s->tc = major >= 7 && built >= 70 && !(ng && *ng == '1');
        const char *na = getenv("OC_INK_CUDA_NO_TC_ATTN");
        s->tca = major >= 8 && built >= 80 && !(na && *na == '1');
        int nsm = 0;
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        s->n_sm = nsm > 0 ? (uint32_t)nsm : 1;
        const char *nq = getenv("OC_INK_CUDA_NO_QGEMM");
        s->no_q_gemm = nq && *nq == '1';
        const char *nm = getenv("OC_INK_CUDA_NO_MMA");
        s->no_mma = nm && *nm == '1';
        const char *ns = getenv("OC_INK_CUDA_NO_SPLIT");
        s->no_split = ns && *ns == '1';
        const char *ng2 = getenv("OC_INK_CUDA_NO_GROUP");
        s->no_group = ng2 && *ng2 == '1';
        const char *aq = getenv("OC_INK_CUDA_ATTN_QT");
        s->attn_qt = aq && atoi(aq) >= 1 && atoi(aq) <= 4 ? (uint32_t)atoi(aq) : 4;
    }
    size_t kv_bytes = 0;
    for (uint32_t vi = 0; vi < m->n_visits && e == OC_OK; vi++) {
        const OcInkLayer *ly = &m->layers[m->visit_layer[vi]];
        uint32_t cap = ly->swa ? m->n_swa + (uint32_t)B : n_ctx;
        if (cap > n_ctx) cap = n_ctx;
        s->cap[vi] = cap;
        s->kvt[vi] = kv_mode == 0 ? KV_F32 : kv_mode == 2 && !ly->swa ? KV_Q8 : KV_F16;
        const size_t half = s->kvt[vi] == KV_Q8 ? (size_t)cap * KV + (size_t)cap * m->n_head_kv * F
                                                : (size_t)cap * KV * (s->kvt[vi] == KV_F32 ? F : sizeof(__half));
        kv_bytes += 2 * half;
        TRY(cudaMalloc(&s->kc[vi], 2 * half));
        if (e == OC_OK) s->vc[vi] = (uint8_t *)s->kc[vi] + half;
    }
    TRY(cudaMalloc((void **)&s->hist, (size_t)m->n_visits * s->vstride * F));
    TRY(cudaMemset(s->hist, 0, (size_t)m->n_visits * s->vstride * F));

    size_t off = 0;
    for (int pass = 0; pass < 2 && e == OC_OK; pass++) {
        off = 0;
        uint8_t *base = (uint8_t *)s->arena;
#define T(dst, bytes) do { carve(&(dst), base, off); off += ((bytes) + 255) & ~(size_t)255; } while (0)
        T(s->cur, B * E * F); T(s->inp_sa, B * E * F); T(s->in3, 3 * B * E * F); T(s->mixed, 3 * B * E * F);
        T(s->q, B * QD * F); T(s->kx, B * KV * F); T(s->vx, B * KV * F); T(s->kxc, B * KV * F); T(s->vxc, B * KV * F);
        T(s->r, B * NH * m->n_rel * F); T(s->gt, B * QD * F); T(s->sink, B * NH * F);
        T(s->kdyn, B * m->n_head_kv * 4 * F); T(s->vdyn, B * m->n_head_kv * 4 * F);
        T(s->o, B * QD * F); T(s->a, B * E * F); T(s->ac, B * E * F); T(s->xm, B * E * F);
        T(s->msg, OC_INK_N_CTRL * B * E * F); T(s->cat, 3 * B * 2 * E * F); T(s->gl, 3 * B * R * F);
        T(s->gn, 3 * B * E * F); T(s->fg, 3 * B * E * F);
        T(s->prelude, B * E * F); T(s->bank_out, B * E * F);
        T(s->router, B * NE * F); T(s->dpos, 4); T(s->sel, P * 4); T(s->perm, P * 4); T(s->grp, (4 * MG_PAIRS + 1) * 4); T(s->n_tiles, 4); T(s->tiles, (P / GM + NE + 1) * sizeof(Tile));
        T(s->gu, P * 2 * FF * F); T(s->wsel, P * F); T(s->act, P * FF * F); T(s->dn, P * E * F);
        T(s->comb, B * E * F);
        s->xh_cap = P * FF > B * 4 * E ? P * FF : B * 4 * E;
        if (s->xh_cap < B * QD) s->xh_cap = B * QD;
        T(s->xh, s->xh_cap * 2);
        s->part_rows = (uint32_t)(ATC_SPLIT * B + 256);
        T(s->part, (size_t)s->part_rows * NH * (HD + 2) * F);
        T(s->logits, (size_t)INK_GPU_MAX_LOGITS * m->n_vocab * F);
        for (uint32_t i = 0; i < n_pool; i++) { T(s->pool[i], B * E * F); T(s->pool_rs[i], B * F); }
#undef T
        if (pass == 0) TRY(cudaMalloc(&s->arena, off));
    }
    const size_t hx = B * E * F, hl = (size_t)INK_GPU_MAX_LOGITS * m->n_vocab * F;
    const size_t ht = B * (n_taps ? n_taps : 1) * E * F;
    TRY(cudaMallocHost((void **)&s->h_x, hx + hl + ht + 256));
#undef TRY
    {
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        const size_t keep = kv_mode == 2 ? SESSION_RESERVE_Q8 : SESSION_RESERVE;
        if (e == OC_OK && fr < (last ? 0 : keep) + reserve) e = OC_ERR_OOM;
        if (e == OC_OK || last)
            oc_log(e == OC_OK ? OC_LOG_INFO : OC_LOG_ERROR,
                   "inkling-cuda: session n_ctx %u, batch %u: KV %s %.2f GB, scratch %.2f GB, %.2f GB free", n_ctx,
                   s->B, kv_mode_name[kv_mode], kv_bytes / 1e9, off / 1e9, fr / 1e9);
    }
    if (e != OC_OK) {
        (void)cudaGetLastError();
        if (last) oc_log(OC_LOG_ERROR, "inkling-cuda: cannot allocate the session (n_ctx %u)", n_ctx);
        ink_gpu_free(s);
        return e;
    }
    s->h_logits = s->h_x + B * E;
    s->h_taps = s->h_logits + (size_t)INK_GPU_MAX_LOGITS * m->n_vocab;
    s->h_pos = (uint32_t *)(s->h_taps + B * (n_taps ? n_taps : 1) * E);
    {
        const char *ng = getenv("OC_INK_CUDA_NO_GRAPH");
        s->no_graph = ng && *ng == '1';
        const char *nf = getenv("OC_INK_CUDA_NO_FORK");
        s->no_fork = nf && *nf == '1';
        const char *sc = getenv("OC_INK_CUDA_DEC_SWA_CHUNK"), *ms = getenv("OC_INK_CUDA_DEC_MAX_SPLIT");
        s->dec_swa_chunk = sc && atoi(sc) > 0 ? (uint32_t)atoi(sc) : 64;
        s->dec_max_split = ms && atoi(ms) > 0 ? (uint32_t)atoi(ms) : 64;
        if (s->dec_max_split > s->part_rows) s->dec_max_split = s->part_rows;
    }
    *out = s;
    return OC_OK;
}

/* The prefill batch sizes the scratch and every sliding-window cache, so a
 * long context that does not fit at 4096 tokens per call halves it down to
 * 256 before giving up. OC_INK_GPU_BATCH caps the first try. */
extern "C" OcError ink_gpu_new(const OcInklingModel *m, uint32_t n_ctx, uint32_t n_taps, size_t reserve, InkGpu **out)
{
    *out = NULL;
    if (!m->gpu) return OC_ERR_INVALID_ARG;
    uint32_t b0 = INK_GPU_MAX_BATCH;
    const char *mb = getenv("OC_INK_GPU_BATCH");
    if (mb && atoi(mb) > 0 && (uint32_t)atoi(mb) < b0) b0 = (uint32_t)atoi(mb);
    /* OC_INK_CUDA_KV=f32|f16|q8 forces a cache type; by default F32 while it
     * fits with batches of 1024+ tokens (short contexts stay bit-identical),
     * then F16 down to 512-token batches, then int8 full-attention caches */
    const char *kv = getenv("OC_INK_CUDA_KV");
    int m0 = 0, m1 = 2;
    if (kv && !strcmp(kv, "f32")) m0 = m1 = 0;
    if (kv && !strcmp(kv, "f16")) m0 = m1 = 1;
    if (kv && !strcmp(kv, "q8")) m0 = m1 = 2;
    for (int mode = m0; mode <= m1; mode++) {
        const uint32_t floor = mode == m1 ? 256 : mode == 0 ? 1024 : 512;
        for (uint32_t b = b0;; b /= 2) {
            const bool last = b / 2 < floor;
            const OcError e = gpu_new_b(m, n_ctx, n_taps, b, mode, reserve, last && mode == m1, out);
            if (e != OC_ERR_OOM) return e;
            if (last) break;
        }
    }
    return OC_ERR_OOM;
}

extern "C" uint32_t ink_gpu_batch(const InkGpu *s) { return s->B; }

/* ─── launch helpers ────────────────────────────────────────────────────── */

static unsigned cdiv(size_t a, size_t b) { return (unsigned)((a + b - 1) / b); }

static void d_linear(InkGpu *s, const DMat *W, uint32_t mat, const float *x, uint32_t xs, uint32_t n, float *y,
                     uint32_t ys, float cap = 0.0f)
{
    if (!W->a) return;
    const dim3 blk(32 * LIN_WARPS);
    if (s->tc && n >= GEMM_MIN && W->cols % GK == 0 && xs % 4 == 0) {
        gemm_launch(s, *W, 0, s->no_q_gemm ? -1 : (n >= 512 ? 128 : 64), NULL, NULL, n, NULL, 1, x, xs, n, y, ys, cap);
        return;
    }
    const uint32_t unit = W->gtype == GT_Q8_0 ? 32 : W->gtype == GT_F32 ? 32 : 64;
    if (n == 1 && W->rows <= 512 && W->cols % unit == 0 && W->cols >= 8 * unit && !s->no_split) {
        k_linear_split<<<W->rows, blk, 0, s->st>>>(*W, mat, x, y, cap);
    } else if (n == 1) {
        k_linear<1><<<dim3(cdiv(W->rows, LIN_WARPS), 1), blk, 0, s->st>>>(*W, mat, x, xs, n, y, ys, cap);
    } else if (n <= 4) {
        k_linear<4><<<dim3(cdiv(W->rows, LIN_WARPS), 1), blk, 0, s->st>>>(*W, mat, x, xs, n, y, ys, cap);
    } else {
        k_linear<8><<<dim3(cdiv(W->rows, LIN_WARPS), cdiv(n, 8)), blk, 0, s->st>>>(*W, mat, x, xs, n, y, ys, cap);
    }
}

static void lj_add(LinJobs *J, const DMat *W, const float *x, float *y)
{
    if (!W->a) return;
    J->W[J->n] = *W;
    J->x[J->n] = x;
    J->y[J->n] = y;
    J->blk0[J->n + 1] = J->blk0[J->n] + cdiv(W->rows, LIN_WARPS);
    J->n++;
}

/* Between xh_begin and xh_end, GEMMs that read the same unchanged input
 * convert it to half once. */
static void xh_begin(InkGpu *s) { s->xh_keep = true; s->xh_src = NULL; }
static void xh_end(InkGpu *s) { s->xh_keep = false; s->xh_src = NULL; }

static void d_norm(InkGpu *s, const float *x, uint32_t xs, const float *w, float eps, float *y, uint32_t ys,
                   uint32_t len, uint32_t n)
{
    k_rmsnorm<<<n, n < 16 ? 1024 : 256, 0, s->st>>>(x, xs, w, eps, y, ys, len);
}

static void d_copy(InkGpu *s, float *dst, const float *src, size_t nf)
{
    cudaMemcpyAsync(dst, src, nf * sizeof(float), cudaMemcpyDeviceToDevice, s->st);
}

typedef struct {
    float   *blk[N_POOL], *rs[N_POOL];
    uint32_t n_blk;
    int      pool_next;
} GBlocks;

static void d_mix(InkGpu *s, float *const *blk, float *const *rs, uint32_t n_blk, const float *cur, uint32_t n,
                  const float *query, uint32_t nq, float *out)
{
    MixSrc S;
    memset(&S, 0, sizeof S);
    for (uint32_t k = 0; k < n_blk; k++) { S.blk[k] = blk[k]; S.rs[k] = rs[k]; }
    S.n_blk = n_blk;
    k_mix<<<dim3(nq, n), n * nq <= 8 ? 1024 : 256, 0, s->st>>>(S, cur, n, s->m->n_embd, query, out);
}

static void push_block(InkGpu *s, GBlocks *bl, const float *x, uint32_t n)
{
    const uint32_t E = s->m->n_embd;
    const int i = bl->pool_next++;
    d_copy(s, s->pool[i], x, (size_t)n * E);
    k_rstd<<<n, n < 16 ? 1024 : 256, 0, s->st>>>(x, E, 1e-6f, s->pool_rs[i]);
    bl->blk[bl->n_blk] = s->pool[i];
    bl->rs[bl->n_blk++] = s->pool_rs[i];
}

/* cur[k] <- (1 - tanh forget) cur[k] + tanh gain msg[k] for controllers ctrl[k]. */
static void d_ctrl(InkGpu *s, const DLayer *L, const int *ctrl, int nc, float *const *cur, const float *const *msg,
                   uint32_t n, int slot0 = 0)
{
    const uint32_t E = s->m->n_embd, R = s->m->gate_rank;
    const size_t BE = (size_t)s->B * E;
    for (int k = slot0; k < slot0 + nc; k++) {
        float *cat = s->cat + (size_t)k * s->B * 2 * E, *gl = s->gl + (size_t)k * s->B * R;
        k_ctrl_cat<<<n, n < 16 ? 1024 : 256, 0, s->st>>>(cur[k], msg[k], E, cat);
        d_linear(s, &L->cdown[ctrl[k]], 0, cat, 2 * E, n, gl, R);
        if (n == 1 && !s->no_split && L->cgain[ctrl[k]].a && L->cforget[ctrl[k]].a) {
            k_ctrl_gf<<<cdiv(E, LIN_WARPS), 32 * LIN_WARPS, 0, s->st>>>(L->cgain[ctrl[k]], L->cforget[ctrl[k]], gl,
                                                                       cur[k], msg[k]);
            continue;
        }
        d_linear(s, &L->cgain[ctrl[k]], 0, gl, R, n, s->gn + k * BE, E);
        d_linear(s, &L->cforget[ctrl[k]], 0, gl, R, n, s->fg + k * BE, E);
        k_ctrl_mix<<<cdiv((size_t)n * E, 256), 256, 0, s->st>>>(cur[k], s->gn + k * BE, s->fg + k * BE, msg[k],
                                                                (size_t)n * E);
    }
}

static float *hist_v(InkGpu *s, uint32_t vi) { return s->hist + (size_t)vi * s->vstride; }

static void d_conv(InkGpu *s, uint32_t vi, uint32_t off, uint32_t C, const float *x, float *y, uint32_t n,
                   const float *wT, const float *dyn, uint32_t n_heads)
{
    const float scale = 1.0f / sqrtf((float)((dyn ? 2 : 1) * 4 + 1));
    k_conv<<<cdiv((size_t)n * C, 256), 256, 0, s->st>>>(hist_v(s, vi), s->NC, off, x, y, wT, dyn,
                                                        dyn ? C / n_heads : C, scale, n, C);
}

static void d_moe(InkGpu *s, const DLayer *L, const float *x, uint32_t n, float *out)
{
    const OcInklingModel *m = s->m;
    const uint32_t E = m->n_embd, NE = m->n_expert, K = m->n_expert_used, FF = m->n_ff_exp;
    xh_begin(s);
    d_linear(s, &L->router, 0, x, E, n, s->router, NE);
    if (NE <= 256 && K <= 32)
        k_topk_w<<<n, 32, 0, s->st>>>(s->router, L->router_bias, NE, K, m->route_scale, s->sel, s->wsel);
    else
        k_topk<<<n, 256, 0, s->st>>>(s->router, L->router_bias, NE, K, m->route_scale, s->sel, s->wsel);
    /* past 4 tokens the tensor-core grouped GEMM below is faster (L4) */
    const bool group = n >= 2 && n <= MG_TOK && K <= 16 && !s->no_group;
    if (group) {
        /* xg borrows dn: gate_up has read it before down writes dn */
        const uint32_t P = n * K;
        k_moe_group<<<1, MG_PAIRS, 0, s->st>>>(s->sel, P, s->grp);
        k_moe_gather<<<P, 256, 0, s->st>>>(x, E, s->grp, K, E, s->dn);
        xh_end(s);
        float *xg = s->dn;
        k_moe_gate_up_g<MG_TOK><<<dim3(cdiv(FF, LIN_WARPS), P), 32 * LIN_WARPS, 0, s->st>>>(
            L->gate_up, s->grp, xg, E, FF, s->act, m->situ_beta, m->situ_lbeta);
        k_moe_down_g<MG_TOK><<<dim3(cdiv(E, LIN_WARPS), P), 32 * LIN_WARPS, 0, s->st>>>(L->down, s->grp, s->act, FF,
                                                                                         s->dn);
        k_combine<<<cdiv((size_t)n * E, 256), 256, 0, s->st>>>(s->dn, s->wsel, K, E, n, out);
        return;
    }
    if (s->tc && n >= GEMM_MIN / 2 && E % GK == 0 && FF % GK == 0) {
        const uint32_t P = n * K, max_tiles = P / GM + NE + 1;
        k_route_sort<<<1, 1024, 0, s->st>>>(s->sel, P, NE, s->perm, s->tiles, s->n_tiles);
        gemm_launch(s, L->gate_up, max_tiles, s->no_q_gemm ? -1 : 64, s->tiles, s->n_tiles, 0, s->perm, K, x, E, n,
                    s->gu, 2 * FF, 0.0f);
        xh_end(s);
        if (!s->no_q_gemm && mm_ok(s, L->down, 64) && (size_t)P * FF <= s->xh_cap && FF % 2 == 0) {
            k_situ_h<<<cdiv((size_t)P * FF / 2, 256), 256, 0, s->st>>>(s->gu, FF, (size_t)P * FF, m->situ_beta,
                                                                      m->situ_lbeta, s->xh);
            s->xh_src = NULL;
            mm_launch(s, L->down, max_tiles, s->tiles, s->n_tiles, 0, s->perm, 1, s->dn, E, 0.0f);
            k_combine<<<cdiv((size_t)n * E, 256), 256, 0, s->st>>>(s->dn, s->wsel, K, E, n, out);
            return;
        }
        k_situ<<<cdiv((size_t)P * FF, 256), 256, 0, s->st>>>(s->gu, FF, (size_t)P * FF, m->situ_beta, m->situ_lbeta,
                                                             s->act);
        gemm_launch(s, L->down, max_tiles, s->no_q_gemm ? -1 : 64, s->tiles, s->n_tiles, 0, s->perm, 1, s->act, FF, P,
                    s->dn, E, 0.0f);
        k_combine<<<cdiv((size_t)n * E, 256), 256, 0, s->st>>>(s->dn, s->wsel, K, E, n, out);
        return;
    }
    xh_end(s);
    /* grid.y caps at 65535 pairs per launch; chunks hold whole tokens */
    const uint32_t chunk = 65535u / K * K;
    for (uint32_t p0 = 0; p0 < n * K; p0 += chunk) {
        const uint32_t np = n * K - p0 < chunk ? n * K - p0 : chunk;
        k_moe_gate_up<<<dim3(cdiv(FF, LIN_WARPS), np), 32 * LIN_WARPS, 0, s->st>>>(
            L->gate_up, s->sel + p0, K, x + (size_t)(p0 / K) * E, E, FF, s->act + (size_t)p0 * FF, m->situ_beta,
            m->situ_lbeta);
        k_moe_down<<<dim3(cdiv(E, LIN_WARPS), np), 32 * LIN_WARPS, 0, s->st>>>(L->down, s->sel + p0,
                                                                               s->act + (size_t)p0 * FF, FF,
                                                                               s->dn + (size_t)p0 * E);
    }
    k_combine<<<cdiv((size_t)n * E, 256), 256, 0, s->st>>>(s->dn, s->wsel, K, E, n, out);
}

/* Run the statement with KT the element type of visit vi's cache. */
#define KV_DISPATCH(vi, ...)                                                        \
    do {                                                                            \
        switch (s->kvt[vi]) {                                                       \
        case KV_F16: { typedef __half KT; __VA_ARGS__; } break;                     \
        case KV_Q8:  { typedef int8_t KT; __VA_ARGS__; } break;                     \
        default:     { typedef float KT; __VA_ARGS__; } break;                      \
        }                                                                           \
    } while (0)

static void d_attn(InkGpu *s, const DLayer *L, uint32_t vi, bool swa, uint32_t n, uint32_t pos0)
{
    const OcInklingModel *m = s->m;
    const uint32_t NH = m->n_head;
    if (s->tca && n >= AQ && NH / m->n_head_kv <= 4 && m->n_rel <= 16) {
        const uint32_t hpg = NH / m->n_head_kv, qt0 = 12 / hpg < 4 ? 12 / hpg : 4;
        const uint32_t qt = s->attn_qt < qt0 ? s->attn_qt : qt0;
        const uint32_t gx = cdiv(n, AQ * qt), blocks = gx * m->n_head_kv;
        /* one block per SM fits (registers), so a short grid leaves a ragged
         * last wave and the causal tail idle: split the keys of each block
         * until there are ~4 waves, keeping 4+ chunks per split */
        const uint32_t p = pos0 + n - 1;
        const uint32_t nk = p - (swa && p + 1 > m->n_swa ? p + 1 - m->n_swa : 0) + 1;
        uint32_t ns = blocks < 4 * s->n_sm ? cdiv(4 * s->n_sm, blocks) : 1;
        if (ns > nk / (4 * AK)) ns = nk / (4 * AK);
        if (ns > ATC_SPLIT) ns = ATC_SPLIT;
        const char *fs = getenv("OC_INK_CUDA_ATTN_SPLIT");
        if (fs && atoi(fs) >= 1) ns = (uint32_t)atoi(fs) < ATC_SPLIT ? (uint32_t)atoi(fs) : ATC_SPLIT;
        if ((size_t)n * ns > s->part_rows) ns = s->part_rows / n;
        if (ns < 1) ns = 1;
        const dim3 grid(gx, m->n_head_kv, ns);
        KV_DISPATCH(vi, k_attn_tc<KT><<<grid, 32 * hpg * qt, 0, s->st>>>(
                            s->q, s->r, (const KT *)s->kc[vi], (const KT *)s->vc[vi], L->rel_bias_t, s->sink, s->gt,
                            s->o, n, pos0, NH, m->n_head_kv, m->n_rel, m->rel_extent, swa, s->cap[vi], m->n_swa, ns,
                            s->part));
        if (ns > 1) k_attn_comb<<<dim3(n, NH), HD, 0, s->st>>>(s->part, s->sink, s->gt, s->o, NH, ns, ns);
        return;
    }
    /* the longest key range of the call is the last token's */
    const uint32_t p = pos0 + n - 1;
    const uint32_t lo = swa && p + 1 > m->n_swa ? p + 1 - m->n_swa : 0;
    const uint32_t nk = p - lo + 1;
    uint32_t nsplit = cdiv(nk, ATT_CHUNK), limit = (s->B + 256) / n;
    if (limit < 1) limit = 1;
    if (nsplit > limit) nsplit = limit;
    if (nsplit < 1) nsplit = 1;
    uint32_t chunk = cdiv(nk, nsplit);
    if (s->graphing) {
        /* one token, any position: a fixed split count, chunk derived on the device */
        const uint32_t span = swa ? m->n_swa : s->cap[vi];
        /* one warp walks its keys serially: short windows take more splits so
         * the grid fills the GPU (OC_INK_CUDA_DEC_SWA_CHUNK=128 is the old order) */
        nsplit = cdiv(span, swa ? s->dec_swa_chunk : ATT_CHUNK);
        if (nsplit > s->dec_max_split) nsplit = s->dec_max_split;
        if (nsplit < 1) nsplit = 1;
        chunk = 0;
    }
    const uint32_t *dp = s->graphing ? s->dpos : NULL;
    const uint32_t hpg = NH / m->n_head_kv;
    const dim3 gg(n, m->n_head_kv, nsplit);
    bool grouped = false;
    if (!s->no_group && NH % m->n_head_kv == 0)
        KV_DISPATCH(vi, grouped = attn_g_launch<KT>(gg, s->st, hpg, s->q, s->r, (const KT *)s->kc[vi],
                                                    (const KT *)s->vc[vi], L->rel_bias_t, s->part, pos0, dp, NH,
                                                    m->n_head_kv, m->n_rel, m->rel_extent, swa, s->cap[vi], m->n_swa,
                                                    chunk, nsplit));
    if (!grouped)
        KV_DISPATCH(vi, k_attn<KT><<<dim3(n, NH, nsplit), 128, 0, s->st>>>(
                            s->q, s->r, (const KT *)s->kc[vi], (const KT *)s->vc[vi], L->rel_bias_t, s->part, pos0,
                            dp, NH, m->n_head_kv, m->n_rel, m->rel_extent, swa, s->cap[vi], m->n_swa, chunk, nsplit));
    k_attn_comb<<<dim3(n, NH), HD, 0, s->st>>>(s->part, s->sink, s->gt, s->o, NH, nsplit, nsplit);
}

static void visit(InkGpu *s, uint32_t vi, uint32_t il, uint32_t n, uint32_t pos0, GBlocks *bl, const float *msgs)
{
    const OcInklingModel *m = s->m;
    const OcInkLayer *ly = &m->layers[il];
    const DLayer *L = &s->g->L[il];
    const uint32_t E = m->n_embd, KV = m->n_head_kv * HD, QD = m->n_head * HD, NH = m->n_head, NKV = m->n_head_kv;
    const size_t nE = (size_t)n * E, BE = (size_t)s->B * E;
    const bool shared = ly->swa && !msgs;

    d_copy(s, s->inp_sa, s->cur, nE);

    float *in[3] = { s->in3, s->in3 + BE, s->in3 + 2 * BE };
    const int n_in = shared ? 1 : 3;
    /* source of input k before its controller and norm */
    const float *src[3];
    if (L->attn_res_query) {
        d_mix(s, bl->blk, bl->rs, bl->n_blk, s->cur, n, L->attn_res_query, ly->n_attn_res_query, s->mixed);
        for (int k = 0; k < n_in; k++) src[k] = s->mixed + (size_t)(ly->swa ? 0 : k) * nE;
    } else {
        for (int k = 0; k < n_in; k++) src[k] = s->cur;
    }
    const float *nw[3] = { L->q_inp_norm, L->k_inp_norm, L->v_inp_norm };
    if (ly->swa) nw[0] = nw[1] = nw[2] = L->attn_norm;
    if (msgs) {
        /* the controllers update in[k] in place */
        static const int ctrl_qkv[3] = { 0, 1, 2 };
        const float *mg[3] = { msgs, msgs + nE, msgs + 2 * nE };
        const bool fork = n == 1 && !s->no_fork && !s->no_split;
        if (fork) CK_V(cudaEventRecord(s->fev[0], s->st));
        cudaStream_t main_st = s->st;
        for (int k = 0; k < n_in; k++) {
            if (fork && k > 0) {
                s->st = s->fst[k - 1];
                CK_V(cudaStreamWaitEvent(s->st, s->fev[0], 0));
            }
            d_copy(s, in[k], src[k], nE);
            d_ctrl(s, L, ctrl_qkv, 1, in, mg, n, k);
            d_norm(s, in[k], E, nw[k], m->eps, in[k], E, E, n);
            if (fork && k > 0) {
                CK_V(cudaEventRecord(s->fev[k], s->st));
                s->st = main_st;
            }
        }
        if (fork)
            for (int k = 1; k < n_in; k++) CK_V(cudaStreamWaitEvent(s->st, s->fev[k], 0));
    } else {
        for (int k = 0; k < n_in; k++) d_norm(s, src[k], E, nw[k], m->eps, in[k], E, E, n);
    }
    const float *kin = shared ? in[0] : in[1], *vin = shared ? in[0] : in[2];
    if (n == 1 && !s->no_split) {
        LinJobs J;
        memset(&J, 0, sizeof J);
        lj_add(&J, &L->wq, in[0], s->q);
        lj_add(&J, &L->wr, in[0], s->r);
        lj_add(&J, &L->wgate, in[0], s->gt);
        lj_add(&J, &L->sink, in[0], s->sink);
        lj_add(&J, &L->wk, kin, s->kx);
        lj_add(&J, &L->wv, vin, s->vx);
        if (!ly->swa) {
            lj_add(&J, &L->kcp, kin, s->kdyn);
            lj_add(&J, &L->vcp, vin, s->vdyn);
        }
        k_linear_multi<<<J.blk0[J.n], 32 * LIN_WARPS, 0, s->st>>>(J);
    } else {
        /* grouped by input so each input is converted to half once */
        xh_begin(s);
        d_linear(s, &L->wq, 0, in[0], E, n, s->q, QD);
        d_linear(s, &L->wr, 0, in[0], E, n, s->r, NH * m->n_rel);
        d_linear(s, &L->wgate, 0, in[0], E, n, s->gt, QD);
        d_linear(s, &L->sink, 0, in[0], E, n, s->sink, NH);
        d_linear(s, &L->wk, 0, kin, E, n, s->kx, KV);
        if (!ly->swa) d_linear(s, &L->kcp, 0, kin, E, n, s->kdyn, NKV * 4);
        d_linear(s, &L->wv, 0, vin, E, n, s->vx, KV);
        if (!ly->swa) d_linear(s, &L->vcp, 0, vin, E, n, s->vdyn, NKV * 4);
        xh_end(s);
    }
    const float *kdyn = NULL, *vdyn = NULL;
    if (!ly->swa) {
        kdyn = s->kdyn;
        vdyn = s->vdyn;
    }
    d_conv(s, vi, 0, KV, s->kx, s->kxc, n, L->conv_t[0], kdyn, NKV);
    d_conv(s, vi, KV, KV, s->vx, s->vxc, n, L->conv_t[1], vdyn, NKV);
    KV_DISPATCH(vi, k_qk_post<KT><<<dim3(n, NH + NKV), HD, 0, s->st>>>(
                        s->q, s->r, s->kxc, s->vxc, L->q_clip, L->rel_clip, (KT *)s->kc[vi], (KT *)s->vc[vi], pos0,
                        s->graphing ? s->dpos : NULL, NH, NKV, m->n_rel, ly->swa, s->cap[vi], m->log_floor,
                        m->qk_clip, m->rel_clip, m->log_alpha, m->eps));
    d_attn(s, L, vi, ly->swa, n, pos0);

    d_linear(s, &L->wo, 0, s->o, QD, n, s->a, E);
    d_conv(s, vi, 2 * KV, E, s->a, s->ac, n, L->conv_t[2], NULL, 0);

    if (il % m->res_block == 0) {
        push_block(s, bl, s->inp_sa, n);
        d_copy(s, s->cur, s->ac, nE);
    } else {
        k_add<<<cdiv(nE, 256), 256, 0, s->st>>>(s->cur, s->inp_sa, s->ac, nE);
    }

    d_mix(s, bl->blk, bl->rs, bl->n_blk, s->cur, n, L->ffn_res_query, 1, s->xm);
    if (msgs) {
        static const int ctrl_ffn = 3;
        float *x[1] = { s->xm };
        const float *mg[1] = { msgs + 3 * nE };
        d_ctrl(s, L, &ctrl_ffn, 1, x, mg, n);
    }
    d_norm(s, s->xm, E, L->ffn_norm, m->eps, s->xm, E, E, n);
    d_moe(s, L, s->xm, n, s->comb);
    d_conv(s, vi, 2 * KV + E, E, s->comb, s->ac, n, L->conv_t[3], NULL, 0);
    k_add<<<cdiv(nE, 256), 256, 0, s->st>>>(s->cur, s->cur, s->ac, nE);
}

static void save_tap(InkGpu *s, const int32_t *tap_visits, uint32_t n_taps, int32_t visit, const float *x, uint32_t n)
{
    const size_t E = s->m->n_embd;
    for (uint32_t k = 0; k < n_taps; k++) {
        if (tap_visits[k] != visit) continue;
        cudaMemcpy2DAsync(s->h_taps + k * E, n_taps * E * sizeof(float), x, E * sizeof(float), E * sizeof(float), n,
                          cudaMemcpyDeviceToHost, s->st);
    }
}

static OcError commit(InkGpu *s, uint32_t keep)
{
    if (keep == 0) return OC_OK;
    if (s->last_big) {
        if (keep != s->last_n) return OC_ERR_INVALID_ARG;
        keep = 3;
    }
    const uint32_t nv = s->m->n_visits;
    k_commit<<<cdiv((size_t)nv * s->NC, 256), 256, 0, s->st>>>(s->hist, nv, s->NC, s->vstride, keep);
    s->last_big = false;
    s->last_n = 0;
    return OC_OK;
}

static void enqueue(InkGpu *s, uint32_t n, uint32_t pos0, const int32_t *tap_visits, uint32_t n_taps);

extern "C" OcError ink_gpu_forward(InkGpu *s, const uint32_t *tokens, size_t n_, uint32_t pos0, uint32_t keep,
                                   float *logits, bool all_logits, const int32_t *tap_visits, uint32_t n_taps,
                                   float *taps)
{
    const OcInklingModel *m = s->m;
    const uint32_t n = (uint32_t)n_, E = m->n_embd;
    if (n == 0 || n > s->B || pos0 + n > s->n_ctx) return OC_ERR_INVALID_ARG;
    if (pos0 == 0) {
        /* a fresh sequence (new session or oc_inkling_session_reset): no
         * conv history from whatever ran before */
        CK(cudaMemset2DAsync(s->hist, (size_t)s->vstride * sizeof(float), 0, 3 * (size_t)s->NC * sizeof(float),
                             s->m->n_visits, s->st));
        s->last_big = false;
        s->last_n = 0;
    } else {
        const OcError e = commit(s, keep);
        if (e != OC_OK) return e;
    }

    for (uint32_t t = 0; t < n; t++) oc_inkling_embd_row(m, tokens[t], s->h_x + (size_t)t * E);
    const size_t V = m->n_vocab;
    if (n == 1 && logits && n_taps == 0 && !s->no_graph) {
        *s->h_pos = pos0;
        if (!s->gexec) {
            cudaGraph_t graph;
            CK(cudaStreamBeginCapture(s->st, cudaStreamCaptureModeThreadLocal));
            s->graphing = true;
            CK(cudaMemcpyAsync(s->dpos, s->h_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, s->st));
            enqueue(s, 1, pos0, NULL, 0);
            d_linear(s, &s->g->output, 0, s->xm, E, 1, s->logits, (uint32_t)V, m->softcap);
            cudaMemcpyAsync(s->h_logits, s->logits, V * sizeof(float), cudaMemcpyDeviceToHost, s->st);
            s->graphing = false;
            CK(cudaStreamEndCapture(s->st, &graph));
            const cudaError_t ie = cudaGraphInstantiate(&s->gexec, graph, 0);
            cudaGraphDestroy(graph);
            CK(ie);
        }
        CK(cudaGraphLaunch(s->gexec, s->st));
        CK(cudaStreamSynchronize(s->st));
        memcpy(logits, s->h_logits, V * sizeof(float));
        s->last_n = 1;
        s->last_big = false;
        return OC_OK;
    }
    enqueue(s, n, pos0, tap_visits, n_taps);
    if (logits) {
        const uint32_t t0 = all_logits ? 0 : n - 1, nl = all_logits ? n : 1;
        for (uint32_t c0 = 0; c0 < nl; c0 += INK_GPU_MAX_LOGITS) {
            const uint32_t c = nl - c0 < INK_GPU_MAX_LOGITS ? nl - c0 : INK_GPU_MAX_LOGITS;
            d_linear(s, &s->g->output, 0, s->xm + (size_t)(t0 + c0) * E, E, c, s->logits, (uint32_t)V, m->softcap);
            CK(cudaMemcpyAsync(s->h_logits, s->logits, (size_t)c * V * sizeof(float), cudaMemcpyDeviceToHost, s->st));
            CK(cudaStreamSynchronize(s->st));
            memcpy(logits + (size_t)c0 * V, s->h_logits, (size_t)c * V * sizeof(float));
        }
    }
    CK(cudaStreamSynchronize(s->st));
    CK(cudaGetLastError());
    if (n_taps && taps) memcpy(taps, s->h_taps, (size_t)n * n_taps * E * sizeof(float));
    s->last_n = n;
    s->last_big = n > HMAX;
    return OC_OK;
}

/* Everything from the embedding upload to the final norm (into xm). */
static void enqueue(InkGpu *s, uint32_t n, uint32_t pos0, const int32_t *tap_visits, uint32_t n_taps)
{
    const OcInklingModel *m = s->m;
    const uint32_t E = m->n_embd;
    cudaMemcpyAsync(s->cur, s->h_x, (size_t)n * E * sizeof(float), cudaMemcpyHostToDevice, s->st);
    d_norm(s, s->cur, E, s->g->tok_norm, m->eps, s->cur, E, E, n);

    GBlocks bl;
    memset(&bl, 0, sizeof bl);
    uint32_t vi = 0;
    for (uint32_t il = 0; il < m->core_start; il++, vi++) {
        save_tap(s, tap_visits, n_taps, (int32_t)vi, s->cur, n);
        visit(s, vi, il, n, pos0, &bl, NULL);
    }
    d_copy(s, s->prelude, s->cur, (size_t)n * E);
    const uint32_t prelude_n = bl.n_blk;
    float *bank[N_POOL], *bank_rs[N_POOL];
    uint32_t n_bank = 0;
    for (uint32_t p = 0; p < m->n_passes; p++) {
        if (p > 0) {
            n_bank = 0;
            for (uint32_t k = prelude_n + 1; k < bl.n_blk; k++) {
                bank[n_bank] = bl.blk[k];
                bank_rs[n_bank++] = bl.rs[k];
            }
            d_copy(s, s->bank_out, s->cur, (size_t)n * E);
            d_copy(s, s->cur, s->prelude, (size_t)n * E);
            bl.n_blk = prelude_n;
        }
        for (uint32_t il = m->core_start; il < m->core_end; il++, vi++) {
            save_tap(s, tap_visits, n_taps, (int32_t)vi, s->cur, n);
            if (p == 0) {
                visit(s, vi, il, n, pos0, &bl, NULL);
                continue;
            }
            d_mix(s, bank, bank_rs, n_bank, s->bank_out, n, s->g->L[il].msg_query, OC_INK_N_CTRL, s->msg);
            visit(s, vi, il, n, pos0, &bl, s->msg);
        }
    }
    for (uint32_t il = m->core_end; il < m->n_layer; il++, vi++) {
        save_tap(s, tap_visits, n_taps, (int32_t)vi, s->cur, n);
        visit(s, vi, il, n, pos0, &bl, NULL);
    }

    d_mix(s, bl.blk, bl.rs, bl.n_blk, s->cur, n, s->g->output_res_query, 1, s->xm);
    d_norm(s, s->xm, E, s->g->output_norm, m->eps, s->xm, E, E, n);
    save_tap(s, tap_visits, n_taps, (int32_t)m->n_visits, s->xm, n);
}

/* ─── save / restore ────────────────────────────────────────────────────── */

static size_t swa_visits(const OcInklingModel *m)
{
    size_t c = 0;
    for (uint32_t vi = 0; vi < m->n_visits; vi++) c += m->layers[m->visit_layer[vi]].swa;
    return c;
}

/* Copy the sliding-window rows before pos between the caches and buf
 * ([swa visits][K, V][n_swa][KV]). */
static OcError swa_window(InkGpu *s, uint8_t *buf, uint32_t pos, bool save)
{
    const OcInklingModel *m = s->m;
    const size_t F = s->kv_es, KV = (size_t)m->n_head_kv * HD * F, W = m->n_swa;
    /* KV and offsets below are in bytes; the copy sizes multiply by 1 */
    const uint32_t n = pos < m->n_swa ? pos : m->n_swa;
    for (uint32_t vi = 0; vi < m->n_visits; vi++) {
        if (!m->layers[m->visit_layer[vi]].swa) continue;
        uint8_t *bk = buf, *bv = buf + W * KV;
        buf += 2 * W * KV;
        for (uint32_t r = 0; r < n;) {
            const uint32_t slot = (pos - n + r) % s->cap[vi];
            uint32_t run = s->cap[vi] - slot;
            if (run > n - r) run = n - r;
            uint8_t *ck = (uint8_t *)s->kc[vi] + (size_t)slot * KV, *cv = (uint8_t *)s->vc[vi] + (size_t)slot * KV;
            if (save) {
                CK(cudaMemcpyAsync(bk + r * KV, ck, run * KV, cudaMemcpyDefault, s->st));
                CK(cudaMemcpyAsync(bv + r * KV, cv, run * KV, cudaMemcpyDefault, s->st));
            } else {
                CK(cudaMemcpyAsync(ck, bk + r * KV, run * KV, cudaMemcpyDefault, s->st));
                CK(cudaMemcpyAsync(cv, bv + r * KV, run * KV, cudaMemcpyDefault, s->st));
            }
            r += run;
        }
    }
    return OC_OK;
}

extern "C" OcError ink_gpu_save(InkGpu *s, uint32_t keep, uint32_t slot, uint32_t pos)
{
    if (slot >= OC_INK_SAVE_SLOTS) return OC_ERR_INVALID_ARG;
    const OcInklingModel *m = s->m;
    const size_t row3 = 3 * (size_t)s->NC, F = sizeof(float);
    const size_t nsw = swa_visits(m), KV = (size_t)m->n_head_kv * HD;
    /* allocate first: a failure must leave the pending commit unapplied */
    if (!s->saved[slot]) CK(cudaMalloc((void **)&s->saved[slot], m->n_visits * row3 * F));
    if (nsw && !s->saved_swa[slot]) {
        const size_t sb = nsw * 2 * m->n_swa * KV * s->kv_es;
        if (s->saved_host) CK(cudaMallocHost((void **)&s->saved_swa[slot], sb));
        else CK(cudaMalloc((void **)&s->saved_swa[slot], sb));
    }
    OcError e = commit(s, keep);
    if (e != OC_OK) return e;
    CK(cudaMemcpy2DAsync(s->saved[slot], row3 * F, s->hist, (size_t)s->vstride * F, row3 * F, m->n_visits,
                         cudaMemcpyDeviceToDevice, s->st));
    if (nsw && (e = swa_window(s, s->saved_swa[slot], pos, true)) != OC_OK) return e;
    CK(cudaStreamSynchronize(s->st));
    return OC_OK;
}

extern "C" OcError ink_gpu_restore(InkGpu *s, uint32_t slot, uint32_t pos)
{
    if (slot >= OC_INK_SAVE_SLOTS || !s->saved[slot]) return OC_ERR_INVALID_ARG;
    const OcInklingModel *m = s->m;
    const size_t row3 = 3 * (size_t)s->NC, F = sizeof(float);
    CK(cudaMemcpy2DAsync(s->hist, (size_t)s->vstride * F, s->saved[slot], row3 * F, row3 * F, m->n_visits,
                         cudaMemcpyDeviceToDevice, s->st));
    OcError e;
    if (s->saved_swa[slot] && (e = swa_window(s, s->saved_swa[slot], pos, false)) != OC_OK) return e;
    s->last_big = false;
    s->last_n = 0;
    CK(cudaStreamSynchronize(s->st));
    return OC_OK;
}

/* ─── DSpark drafter ────────────────────────────────────────────────────── */

#define DS_NB 8     /* largest drafter block */
#define DS_IC 512   /* tokens per context injection call */

/* y[t] = rms_norm(sum_k mix[k] taps[t][k], w), taps [n][nt][E]. */
__global__ void __launch_bounds__(1024) k_ds_mixnorm(const float *taps, uint32_t nt, uint32_t E, float4 mix,
                                                    const float *w, float eps, float *y)
{
    __shared__ float sh[32];
    const float mx[4] = { mix.x, mix.y, mix.z, mix.w };
    const float *tp = taps + (size_t)blockIdx.x * nt * E;
    float *yr = y + (size_t)blockIdx.x * E;
    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < E; c += blockDim.x) {
        float v = 0.0f;
        for (uint32_t k = 0; k < nt; k++) v += mx[k] * tp[(size_t)k * E + c];
        yr[c] = v;
        ss += v * v;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float)E + eps);
    for (uint32_t c = threadIdx.x; c < E; c += blockDim.x) yr[c] = yr[c] * rs * w[c];
}

/* Head (blockIdx.y) of row tmin + blockIdx.x: optional rms norm with w, then
 * neox rotary at position pos0 + t when rope, into row (pos0 + t) % ocap of y
 * (row t when ocap == 0). 64 threads, head_dim 128. */
__global__ void k_ds_rope(const float *x, uint32_t xs, const float *w, float eps, bool rope, float base, float *y,
                          uint32_t ys, uint32_t pos0, uint32_t ocap, uint32_t tmin)
{
    __shared__ float sh[32];
    const uint32_t t = blockIdx.x + tmin, h = blockIdx.y, i = threadIdx.x;
    const float *xr = x + (size_t)t * xs + h * HD;
    float a = xr[i], b = xr[i + HD / 2];
    if (w) {
        const float rs = rsqrtf(block_sum(a * a + b * b, sh) / (float)HD + eps);
        a *= rs * w[i];
        b *= rs * w[i + HD / 2];
    }
    if (rope) {
        const float th = (float)(pos0 + t) * powf(base, -2.0f * (float)i / (float)HD);
        float sn, cs;
        sincosf(th, &sn, &cs);
        const float a2 = a * cs - b * sn;
        b = a * sn + b * cs;
        a = a2;
    }
    const uint32_t row = ocap ? (pos0 + t) % ocap : t;
    float *yr = y + (size_t)row * ys + h * HD;
    yr[i] = a;
    yr[i + HD / 2] = b;
}

/* Block query t (blockIdx.x), head h (blockIdx.y) over the nctx context keys
 * at positions lo... (ring rows p % cap) and all nb block keys, non-causal.
 * Four warps split the keys with an online softmax each, merged at the end. */
__global__ void __launch_bounds__(128) k_ds_attn(const float *q, const float *kc, const float *vc, const float *kb,
                                                 const float *vb, float *o, uint32_t nctx, uint32_t lo, uint32_t cap,
                                                 uint32_t nb, uint32_t NH, uint32_t NKV, float ks)
{
    __shared__ float sm[4], sl[4], sacc[4][HD];
    const uint32_t t = blockIdx.x, h = blockIdx.y, g = h / (NH / NKV), KV = NKV * HD;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const float4 qv = ((const float4 *)(q + (size_t)t * NH * HD + h * HD))[lane];
    float m = -INFINITY, l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t k = w; k < nctx + nb; k += 4) {
        const float *kr, *vr;
        if (k < nctx) {
            const size_t row = (size_t)((lo + k) % cap) * KV + g * HD;
            kr = kc + row;
            vr = vc + row;
        } else {
            kr = kb + (size_t)(k - nctx) * KV + g * HD;
            vr = vb + (size_t)(k - nctx) * KV + g * HD;
        }
        const float4 kv = ((const float4 *)kr)[lane];
        const float sc = warp_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w) * ks;
        const float mn = fmaxf(m, sc), c = expf(m - mn), p = expf(sc - mn);
        const float4 vv = ((const float4 *)vr)[lane];
        l = l * c + p;
        acc.x = acc.x * c + p * vv.x;
        acc.y = acc.y * c + p * vv.y;
        acc.z = acc.z * c + p * vv.z;
        acc.w = acc.w * c + p * vv.w;
        m = mn;
    }
    if (lane == 0) { sm[w] = m; sl[w] = l; }
    sacc[w][lane * 4 + 0] = acc.x;
    sacc[w][lane * 4 + 1] = acc.y;
    sacc[w][lane * 4 + 2] = acc.z;
    sacc[w][lane * 4 + 3] = acc.w;
    __syncthreads();
    const float M = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float den = 0.0f, num = 0.0f;
    for (int i = 0; i < 4; i++) {
        const float f = sm[i] == -INFINITY ? 0.0f : expf(sm[i] - M);
        den += sl[i] * f;
        num += sacc[i][threadIdx.x] * f;
    }
    o[(size_t)t * NH * HD + h * HD + threadIdx.x] = num / den;
}

__global__ void k_ds_swiglu(float *g, const float *u, size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = g[i] * sigm(g[i]) * u[i];
}

/* joint = [state, w1[prev], xn[i], frnn], prev the anchor for slot 1, else
 * the previous slot's pick. */
__global__ void k_ds_joint(const float *st, const uint16_t *w1, const float *xn, const float *frnn, const uint32_t *tok,
                           uint32_t anchor, uint32_t i, uint32_t R, uint32_t E, float *joint)
{
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 2 * R + 2 * E) return;
    float v;
    if (j < R) v = st[j];
    else if (j < 2 * R) {
        const uint32_t prev = i == 1 ? anchor : tok[i - 2];
        v = __uint_as_float((uint32_t)w1[(size_t)prev * R + (j - R)] << 16);
    } else if (j < 2 * R + E) v = xn[(size_t)i * E + (j - 2 * R)];
    else v = frnn[j - 2 * R - E];
    joint[j] = v;
}

/* The RNN cell: state <- cand + gate (state - cand), markov = tanh(chunk 2). */
__global__ void k_ds_gate(const float *jo, const float *b, float *st, float *mk, uint32_t R)
{
    const uint32_t r = threadIdx.x;
    if (r >= R) return;
    const float gate = sigm(jo[r] + b[r]), cand = tanhf(jo[R + r] + b[R + r]);
    st[r] = cand + gate * (st[r] - cand);
    mk[r] = tanhf(jo[2 * R + r] + b[2 * R + r]);
}

/* Per 1024-chunk of base + bias + w2_b: the max (lowest index on ties), and
 * the sum of exp(c - c_max) over the softcapped values c. */
__global__ void __launch_bounds__(1024) k_ds_pick1(const float *base, const float *bias, const float *w2b, uint32_t V,
                                                   float cap, float4 *part)
{
    __shared__ float sv[1024];
    __shared__ uint32_t si[1024];
    __shared__ float sh[32];
    const uint32_t v = blockIdx.x * 1024 + threadIdx.x;
    const float x = v < V ? base[v] + bias[v] + w2b[v] : -INFINITY;
    sv[threadIdx.x] = x;
    si[threadIdx.x] = v;
    __syncthreads();
    for (uint32_t s = 512; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float a = sv[threadIdx.x], b = sv[threadIdx.x + s];
            if (b > a || (b == a && si[threadIdx.x + s] < si[threadIdx.x])) {
                sv[threadIdx.x] = b;
                si[threadIdx.x] = si[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    const float bv = sv[0];
    const float cm = cap > 0.0f ? cap * tanhf(bv / cap) : bv;
    const float c = cap > 0.0f && x > -INFINITY ? cap * tanhf(x / cap) : x;   /* -inf: outside the draft vocab */
    const float z = block_sum(v < V ? expf(c - cm) : 0.0f, sh);
    if (threadIdx.x == 0) part[blockIdx.x] = make_float4(bv, __uint_as_float(si[0]), cm, z);
}

/* Combine the chunks: the pick of slot i and 1 / sum_v exp(c_v - c_top). */
__global__ void k_ds_pick2(const float4 *part, uint32_t np, uint32_t i, uint32_t *tok, float *ptop)
{
    if (threadIdx.x != 0) return;
    float bv = -INFINITY, M = -INFINITY;
    uint32_t bi = 0;
    for (uint32_t k = 0; k < np; k++) {
        const float4 p = part[k];
        if (p.x > bv) { bv = p.x; bi = __float_as_uint(p.y); }
        M = fmaxf(M, p.z);
    }
    float z = 0.0f;
    for (uint32_t k = 0; k < np; k++) z += part[k].w * expf(part[k].z - M);
    tok[i - 1] = bi;
    ptop[i - 1] = 1.0f / z;
}

struct GDLayer {
    DMat wq, wk, wv, wo, wkc, wvc, gate, up, down;
    const float *attn_norm, *q_norm, *k_norm, *k_ctx_norm, *ctx_norm, *ffn_norm;
    float4 mix;
    bool swa;
};

struct InkGpuDraft {
    InkGpu *s;
    const OcInklingDraft *d;
    DModel *w;
    GDLayer L[4];
    DMat rnnw, w2m;
    const float *output_norm, *rnn_b, *w2_b;
    const uint16_t *w1;
    uint32_t n_ctx, cap[4];
    float *kc[4], *vc[4];
    float *taps, *h, *xn, *q, *kb, *vb, *o, *a, *gt, *up, *base, *st, *joint, *jo, *mk, *bias, *frnn, *ptop;
    float4 *part;
    uint32_t *tok;
    void *arena;
    float *h_in, *h_ptop;       /* pinned: h [DS_NB][E], frnn [E], tok, ptop */
    uint32_t *h_tok;
};

extern "C" void ink_gpu_draft_free(InkGpuDraft *gd)
{
    if (!gd) return;
    cudaStreamSynchronize(gd->s->st);
    for (int l = 0; l < 4; l++) cudaFree(gd->kc[l]);
    cudaFree(gd->arena);
    cudaFreeHost(gd->h_in);
    dmodel_free(gd->w);
    free(gd);
}

extern "C" size_t ink_gpu_draft_bytes(const OcInklingDraft *d, uint32_t n_ctx)
{
    const size_t E = d->n_embd, R = d->rank, V = d->n_vocab, F = sizeof(float);
    const size_t KV = (size_t)d->n_head_kv * HD, QD = (size_t)d->n_head * HD, FF = d->n_ff, NJ = 2 * R + 2 * E;
    size_t b = 0;
    for (uint32_t l = 0; l < d->n_layer; l++) {
        const OcInkDraftLayer *ly = &d->layers[l];
        const OcInkMat *w[9] = { &ly->wq, &ly->wk, &ly->wv, &ly->wo, &ly->wk_ctx, &ly->wv_ctx, &ly->ffn_gate, &ly->ffn_up, &ly->ffn_down };
        for (int k = 0; k < 9; k++) b += w[k]->mat_bytes * w[k]->n_mat;
        b += (4 * E + 3 * HD) * F;
        uint32_t cap = ly->swa ? d->n_swa + 64 : n_ctx;
        if (cap > n_ctx) cap = n_ctx;
        b += 2 * (size_t)cap * KV * F;
    }
    b += E * F + 3 * R * NJ * F + V * (R / 64 * 36) + 3 * R * F + V * F + V * R * sizeof(uint16_t);
    b += (DS_IC * d->n_targets * E + DS_NB * E + DS_IC * E + 2 * DS_NB * QD + 2 * DS_IC * KV + DS_NB * E +
          2 * DS_NB * FF + (DS_NB - 1) * V + R + NJ + 3 * R + R + V + E) * F;
    return b + b / 50 + (64u << 20);   /* allocation padding */
}

extern "C" OcError ink_gpu_draft_new(InkGpu *s, const OcInklingDraft *d, uint32_t n_ctx, InkGpuDraft **out)
{
    *out = NULL;
    if (d->head_dim != HD || d->n_targets != s->n_taps || d->n_targets > 4 || d->block_size > DS_NB ||
        d->n_layer > 4 || d->n_embd != s->m->n_embd || !d->n_head_kv || d->n_head % d->n_head_kv || d->rank > 1024 || d->rank % 64 ||
        d->n_vocab != s->m->n_vocab || n_ctx > s->n_ctx)
        return OC_ERR_MODEL;
    InkGpuDraft *gd = (InkGpuDraft *)calloc(1, sizeof *gd);
    if (!gd) return OC_ERR_OOM;
    gd->s = s;
    gd->d = d;
    gd->n_ctx = n_ctx;
    gd->w = (DModel *)calloc(1, sizeof *gd->w);
    if (!gd->w) { free(gd); return OC_ERR_OOM; }
    DModel *g = gd->w;
    const size_t E = d->n_embd, R = d->rank, V = d->n_vocab, F = sizeof(float);
    const size_t KV = (size_t)d->n_head_kv * HD, QD = (size_t)d->n_head * HD, FF = d->n_ff, NJ = 2 * R + 2 * E;
    for (uint32_t l = 0; l < d->n_layer; l++) {
        const OcInkDraftLayer *ly = &d->layers[l];
        GDLayer *L = &gd->L[l];
        const OcInkMat *src[9] = { &ly->wq, &ly->wk, &ly->wv, &ly->wo, &ly->wk_ctx, &ly->wv_ctx, &ly->ffn_gate, &ly->ffn_up, &ly->ffn_down };
        DMat *dst[9] = { &L->wq, &L->wk, &L->wv, &L->wo, &L->wkc, &L->wvc, &L->gate, &L->up, &L->down };
        for (int k = 0; k < 9; k++) {
            if (!mat_ok(src[k])) g->fail = true;
            up_mat(g, src[k], dst[k]);
        }
        L->attn_norm = up_f32(g, ly->attn_norm, E);
        L->q_norm = up_f32(g, ly->q_norm, HD);
        L->k_norm = up_f32(g, ly->k_norm, HD);
        L->k_ctx_norm = up_f32(g, ly->k_ctx_norm, HD);
        L->ctx_norm = up_f32(g, ly->ctx_norm, E);
        L->ffn_norm = up_f32(g, ly->ffn_norm, E);
        float mx[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t k = 0; k < d->n_targets; k++) mx[k] = ly->ctx_mix[k];
        L->mix = make_float4(mx[0], mx[1], mx[2], mx[3]);
        L->swa = ly->swa;
    }
    gd->output_norm = up_f32(g, d->output_norm, E);
    const OcInkMat rp = { GT_F32, (const uint8_t *)d->rnn_proj, 3 * R, NJ, 1, NJ * F, 3 * R * NJ * F, NULL };
    const OcInkMat wm = { GT_NVFP4, d->w2, V, R, 1, R / 64 * 36, V * (R / 64 * 36), &d->w2_scale };
    up_mat(g, &rp, &gd->rnnw);
    up_mat(g, &wm, &gd->w2m);
    gd->rnn_b = up_f32(g, d->rnn_proj_b, 3 * R);
    gd->w2_b = up_f32(g, d->w2_b, V);
    gd->w1 = (const uint16_t *)up_raw(g, d->markov_w1, V * R * sizeof(uint16_t));
    OcError e = g->fail ? OC_ERR_OOM : OC_OK;
#define TRY(x) do { if (e == OC_OK && (x) != cudaSuccess) e = OC_ERR_OOM; } while (0)
    for (uint32_t l = 0; l < d->n_layer && e == OC_OK; l++) {
        uint32_t cap = d->layers[l].swa ? d->n_swa + 64 : n_ctx;
        if (cap > n_ctx) cap = n_ctx;
        gd->cap[l] = cap;
        TRY(cudaMalloc((void **)&gd->kc[l], 2 * (size_t)cap * KV * F));
        if (e == OC_OK) gd->vc[l] = gd->kc[l] + (size_t)cap * KV;
    }
    const size_t NT = d->n_targets, IC = DS_IC, NB = DS_NB;
    size_t off = 0;
    for (int pass = 0; pass < 2 && e == OC_OK; pass++) {
        off = 0;
        uint8_t *b = (uint8_t *)gd->arena;
#define T(dst, bytes) do { carve(&(dst), b, off); off += ((bytes) + 255) & ~(size_t)255; } while (0)
        T(gd->taps, IC * NT * E * F); T(gd->h, NB * E * F); T(gd->xn, IC * E * F); T(gd->q, NB * QD * F);
        T(gd->kb, IC * KV * F); T(gd->vb, IC * KV * F); T(gd->o, NB * QD * F); T(gd->a, NB * E * F);
        T(gd->gt, NB * FF * F); T(gd->up, NB * FF * F); T(gd->base, (NB - 1) * V * F); T(gd->st, R * F);
        T(gd->joint, NJ * F); T(gd->jo, 3 * R * F); T(gd->mk, R * F); T(gd->bias, V * F); T(gd->frnn, E * F);
        T(gd->part, (V + 1023) / 1024 * sizeof(float4)); T(gd->tok, NB * 4); T(gd->ptop, NB * F);
#undef T
        if (pass == 0) TRY(cudaMalloc(&gd->arena, off));
    }
    TRY(cudaMallocHost((void **)&gd->h_in, (NB + 1) * E * F + 2 * NB * 4));
#undef TRY
    if (e != OC_OK) {
        oc_log(OC_LOG_ERROR, "inkling-cuda: cannot place the drafter on the GPU");
        ink_gpu_draft_free(gd);
        (void)cudaGetLastError();   /* the failed cudaMalloc must not fail the next target forward */
        return e;
    }
    gd->h_tok = (uint32_t *)(gd->h_in + (NB + 1) * E);
    gd->h_ptop = (float *)(gd->h_tok + NB);
    oc_log(OC_LOG_INFO, "inkling-cuda: drafter on the GPU, %.2f GB of weights", (double)g->bytes / 1e9);
    *out = gd;
    return OC_OK;
}

extern "C" OcError ink_gpu_draft_inject(InkGpuDraft *gd, uint32_t n, uint32_t pos0)
{
    InkGpu *s = gd->s;
    const OcInklingDraft *d = gd->d;
    if (n == 0) return OC_OK;
    if (n > s->B || pos0 > gd->n_ctx || n > gd->n_ctx - pos0) return OC_ERR_INVALID_ARG;
    const uint32_t E = d->n_embd, KV = d->n_head_kv * HD, NT = d->n_targets;
    for (uint32_t t0 = 0; t0 < n; t0 += DS_IC) {
        const uint32_t c = n - t0 < DS_IC ? n - t0 : DS_IC, p0 = pos0 + t0;
        CK(cudaMemcpyAsync(gd->taps, s->h_taps + (size_t)t0 * NT * E, (size_t)c * NT * E * sizeof(float),
                           cudaMemcpyHostToDevice, s->st));
        for (uint32_t l = 0; l < d->n_layer; l++) {
            const GDLayer *L = &gd->L[l];
            k_ds_mixnorm<<<c, 1024, 0, s->st>>>(gd->taps, NT, E, L->mix, L->ctx_norm, d->eps, gd->xn);
            d_linear(s, &L->wkc, 0, gd->xn, E, c, gd->kb, KV);
            d_linear(s, &L->wvc, 0, gd->xn, E, c, gd->vb, KV);
            const uint32_t cap = gd->cap[l], tmin = c > cap ? c - cap : 0;
            const dim3 grid(c - tmin, d->n_head_kv);
            k_ds_rope<<<grid, HD / 2, 0, s->st>>>(gd->kb, KV, L->k_ctx_norm, d->eps, true, d->rope_base, gd->kc[l], KV,
                                                 p0, cap, tmin);
            k_ds_rope<<<grid, HD / 2, 0, s->st>>>(gd->vb, KV, NULL, 0.0f, false, 0.0f, gd->vc[l], KV, p0, cap, tmin);
        }
    }
    CK(cudaGetLastError());
    return OC_OK;
}

extern "C" OcError ink_gpu_draft_forward(InkGpuDraft *gd, const float *h, uint32_t nb, uint32_t pos0, uint32_t anchor,
                                         const float *frnn, uint32_t *tok, float *ptop)
{
    InkGpu *s = gd->s;
    const OcInklingDraft *d = gd->d;
    const uint32_t E = d->n_embd, NH = d->n_head, NKV = d->n_head_kv, QD = NH * HD, KV = NKV * HD, FF = d->n_ff;
    const uint32_t V = d->n_vocab, R = d->rank, NJ = 2 * R + 2 * E;
    if (nb < 2 || nb > DS_NB || pos0 > gd->n_ctx || nb > gd->n_ctx - pos0) return OC_ERR_INVALID_ARG;
    cudaStream_t st = s->st;
    memcpy(gd->h_in, h, (size_t)nb * E * sizeof(float));
    memcpy(gd->h_in + (size_t)DS_NB * E, frnn, (size_t)E * sizeof(float));
    CK(cudaMemcpyAsync(gd->h, gd->h_in, (size_t)nb * E * sizeof(float), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(gd->frnn, gd->h_in + (size_t)DS_NB * E, (size_t)E * sizeof(float), cudaMemcpyHostToDevice, st));
    const size_t nE = (size_t)nb * E, nF = (size_t)nb * FF;
    for (uint32_t l = 0; l < d->n_layer; l++) {
        const GDLayer *L = &gd->L[l];
        d_norm(s, gd->h, E, L->attn_norm, d->eps, gd->xn, E, E, nb);
        d_linear(s, &L->wq, 0, gd->xn, E, nb, gd->q, QD);
        d_linear(s, &L->wk, 0, gd->xn, E, nb, gd->kb, KV);
        d_linear(s, &L->wv, 0, gd->xn, E, nb, gd->vb, KV);
        k_ds_rope<<<dim3(nb, NH), HD / 2, 0, st>>>(gd->q, QD, L->q_norm, d->eps, true, d->rope_base, gd->q, QD, pos0, 0, 0);
        k_ds_rope<<<dim3(nb, NKV), HD / 2, 0, st>>>(gd->kb, KV, L->k_norm, d->eps, true, d->rope_base, gd->kb, KV, pos0, 0, 0);
        const uint32_t lo = L->swa && pos0 > d->n_swa ? pos0 - d->n_swa : 0;
        k_ds_attn<<<dim3(nb, NH), 128, 0, st>>>(gd->q, gd->kc[l], gd->vc[l], gd->kb, gd->vb, gd->o, pos0 - lo, lo,
                                                gd->cap[l], nb, NH, NKV, 1.0f / sqrtf((float)HD));
        d_linear(s, &L->wo, 0, gd->o, QD, nb, gd->a, E);
        k_add<<<cdiv(nE, 256), 256, 0, st>>>(gd->h, gd->h, gd->a, nE);
        d_norm(s, gd->h, E, L->ffn_norm, d->eps, gd->xn, E, E, nb);
        d_linear(s, &L->gate, 0, gd->xn, E, nb, gd->gt, FF);
        d_linear(s, &L->up, 0, gd->xn, E, nb, gd->up, FF);
        k_ds_swiglu<<<cdiv(nF, 256), 256, 0, st>>>(gd->gt, gd->up, nF);
        d_linear(s, &L->down, 0, gd->gt, FF, nb, gd->a, E);
        k_add<<<cdiv(nE, 256), 256, 0, st>>>(gd->h, gd->h, gd->a, nE);
    }
    d_norm(s, gd->h, E, gd->output_norm, d->eps, gd->xn, E, E, nb);
    /* base logits of slots 1..nb-1 from the target lm head, uncapped */
    d_linear(s, &s->g->output, 0, gd->xn + E, E, nb - 1, gd->base, V);
    CK(cudaMemsetAsync(gd->st, 0, (size_t)R * sizeof(float), st));

    /* Markov walk: per slot the RNN over [state, w1[prev], xn_i, f_rnn], the
     * bias table on its Markov vector, and the greedy pick of base + bias,
     * which is prev of the next slot */
    const uint32_t np = cdiv(V, 1024);
    for (uint32_t i = 1; i < nb; i++) {
        k_ds_joint<<<cdiv(NJ, 256), 256, 0, st>>>(gd->st, gd->w1, gd->xn, gd->frnn, gd->tok, anchor, i, R, E, gd->joint);
        d_linear(s, &gd->rnnw, 0, gd->joint, NJ, 1, gd->jo, 3 * R);
        k_ds_gate<<<1, R, 0, st>>>(gd->jo, gd->rnn_b, gd->st, gd->mk, R);
        d_linear(s, &gd->w2m, 0, gd->mk, R, 1, gd->bias, V);
        k_ds_pick1<<<np, 1024, 0, st>>>(gd->base + (size_t)(i - 1) * V, gd->bias, gd->w2_b, V, s->m->softcap, gd->part);
        k_ds_pick2<<<1, 32, 0, st>>>(gd->part, np, i, gd->tok, gd->ptop);
    }
    CK(cudaMemcpyAsync(gd->h_tok, gd->tok, (size_t)(nb - 1) * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(gd->h_ptop, gd->ptop, (size_t)(nb - 1) * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaGetLastError());
    memcpy(tok, gd->h_tok, (size_t)(nb - 1) * sizeof(uint32_t));
    memcpy(ptop, gd->h_ptop, (size_t)(nb - 1) * sizeof(float));
    return OC_OK;
}
