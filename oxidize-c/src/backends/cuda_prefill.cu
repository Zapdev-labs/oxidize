/* Wide Gemm for a single prompt, not a batch of independent requests.
 * Keep the target in its original K-quants and expand one matrix at a time.
 * Balance input channels for signed int8 tensor cores on Glimmer; keep
 * half inputs and FP32 accumulation for K/V and non-integer paths. */
#include "cuda_prefill.h"
#include "cuda_verify.h"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <stdlib.h>

namespace {
/* Smaller tiles give less reliable channel statistics. Keep the half
 * path there, independently of the minimum size for a wide GEMM. */
constexpr unsigned Int8Min = 1024, RowThreads = 512, MaxCols = OC_VERIFY_INT8_MAX_COLS;

__global__ void cast_half(const float2 *x, __half2 *out, size_t pairs)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pairs) out[i] = __float22half2_rn(x[i]);
}

/* X / s and W * s leave X W^T unchanged before rounding. A square-root
 * split keeps rare large activation channels from setting the scale of
 * every other feature. Compute once per input, shared by sibling projections.
 * The small K/V matrices still consume the unscaled half tile. */
struct Gated {
    const int *gate, *up;
    const float *dg, *du, *dx;
};

enum class Input { Plain, Normalized, SwiGLU, Attention };

template<Input Kind>
__global__ void balance(const float *x, __half *out, float *s, unsigned n, unsigned k,
                         Gated gate = {})
{
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned col = blockIdx.x * 32 + lane;
    __shared__ float peaks[16][32];
    float peak = 1e-8f;
    for (unsigned t = warp; t < n; t += 16) {
        const unsigned i = t * k + col;
        if constexpr (Kind == Input::Normalized) {
            peak = fmaxf(peak, fabsf(__half2float(out[i])));
        } else {
            float value;
            if constexpr (Kind == Input::Plain) {
                value = x[i];
            } else {
                const float dx = gate.dx[t];
                const float g = dx * gate.dg[col] * gate.gate[i];
                if constexpr (Kind == Input::SwiGLU) {
                    const float u = dx * gate.du[col] * gate.up[i];
                    value = g * (1.f / (1.f + expf(-g))) * u;
                } else {
                    const float e = expf(-fabsf(g));
                    value = x[i] * (g >= 0.f ? 1.f / (1.f + e) : e / (1.f + e));
                }
            }
            const __half v = __float2half_rn(value);
            out[i] = v;
            peak = fmaxf(peak, fabsf(__half2float(v)));
        }
    }
    peaks[warp][lane] = peak;
    __syncthreads();
    if (!warp) {
        #pragma unroll
        for (unsigned i = 1; i < 16; i++) peak = fmaxf(peak, peaks[i][lane]);
        s[col] = sqrtf(peak);
    }
}

__device__ __forceinline__ float warp_peak(float x)
{
    #pragma unroll
    for (unsigned d = 16; d; d >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, d));
    return x;
}

/* One CTA owns a row; retain the balanced pairs in registers while reducing
 * the row maximum. All K-quant row lengths are multiples of 256. */
template<unsigned Pairs, bool Weight>
__global__ void pack_rows(const __half2 *in, const float2 *s, char2 *out,
                          float *scales, unsigned stride)
{
    const unsigned tid = threadIdx.x, base = blockIdx.x * stride;
    float2 val[Pairs];
    float peak = 0;
    #pragma unroll
    for (unsigned i = 0; i < Pairs; i++) {
        const unsigned j = tid + i * RowThreads;
        if (j >= stride) break;
        const float2 a = s[j], b = __half22float2(in[base + j]);
        const float x = Weight ? b.x * a.x : b.x / a.x;
        const float y = Weight ? b.y * a.y : b.y / a.y;
        val[i] = make_float2(x, y);
        peak = fmaxf(peak, fmaxf(fabsf(x), fabsf(y)));
    }
    __shared__ float peaks[RowThreads / 32];
    peak = warp_peak(peak);
    if (!(tid % 32)) peaks[tid / 32] = peak;
    __syncthreads();
    peak = warp_peak(peaks[tid % (RowThreads / 32)]);
    if (!tid) scales[blockIdx.x] = peak * (1.f / 127.f);
    const float inv = peak > 0 ? 127.f / peak : 0.f;
    #pragma unroll
    for (unsigned i = 0; i < Pairs; i++) {
        const unsigned j = tid + i * RowThreads;
        if (j >= stride) break;
        out[base + j] = make_char2(__float2int_rn(val[i].x * inv),
                                   __float2int_rn(val[i].y * inv));
    }
}

template<bool Weight>
void pack(const __half *src, const float *s, int8_t *dst, float *scales,
          unsigned rows, unsigned k, cudaStream_t stream)
{
    const __half2 *in = (const __half2 *)src;
    const float2 *factor = (const float2 *)s;
    if (k <= 8192)
        pack_rows<8, Weight><<<rows, RowThreads, 0, stream>>>(
            in, factor, (char2 *)dst, scales, k / 2);
    else
        pack_rows<MaxCols / (2 * RowThreads), Weight><<<rows, RowThreads, 0, stream>>>(
            in, factor, (char2 *)dst, scales, k / 2);
}

/* GEMM already occupies the output buffer. Each lane replaces exactly
 * the four int32 sums it reads with their FP32 values. */
__global__ void rescale(float4 *out, const float4 *dw, const float *dx, unsigned stride)
{
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= stride) return;
    const unsigned i = blockIdx.y * stride + col;
    const int4 z = ((const int4 *)out)[i];
    const float4 w = dw[col];
    const float x = dx[blockIdx.y];
    out[i] = make_float4(x * w.x * z.x, x * w.y * z.y, x * w.z * z.z, x * w.w * z.w);
}
} // namespace

struct OcCudaPrefill {
    cublasHandle_t blas;
    cudaStream_t stream;
    size_t capacity;
    __half *w;
    int8_t *qw, *qx;
    float *dw, *du, *dx, *smooth;
};

void oc_prefill_destroy(OcCudaPrefill *p)
{
    if (!p) return;
    if (p->blas) cublasDestroy(p->blas);
    cudaFree(p->w);
    free(p);
}

OcCudaPrefill *oc_prefill_create(size_t weights, unsigned width, unsigned tokens, cudaStream_t s)
{
    OcCudaPrefill *p = (OcCudaPrefill *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->stream = s;
    p->capacity = weights;
    const bool integer = tokens >= Int8Min && width <= MaxCols;
    const size_t activations = (size_t)tokens * width;
    size_t bytes = weights * sizeof(__half);
    const unsigned scale_count = (tokens + 3u) & ~3u;
    if (integer) bytes += weights + activations + (3 * width + scale_count) * sizeof(float);
    if (cublasCreate(&p->blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(p->blas, s) != CUBLAS_STATUS_SUCCESS ||
        cudaMalloc(&p->w, bytes) != cudaSuccess) {
        oc_prefill_destroy(p);
        return NULL;
    }
    if (integer) {
        p->smooth = (float *)(p->w + weights);
        p->dw = p->smooth + width;
        p->du = p->dw + width;
        p->dx = p->du + width;
        p->qw = (int8_t *)(p->dx + scale_count);
        p->qx = p->qw + weights;
    }
    return p;
}

bool oc_prefill_int8(const OcCudaPrefill *p, unsigned n)
{
    return p && p->qx && n >= Int8Min;
}

bool oc_prefill_cast(OcCudaPrefill *p, const float *x, void *half_x,
                     unsigned n, unsigned k)
{
    if (oc_prefill_int8(p, n)) {
        if (x)
            balance<Input::Plain><<<k / 32, 512, 0, p->stream>>>(
                x, (__half *)half_x, p->smooth, n, k);
        else
            balance<Input::Normalized><<<k / 32, 512, 0, p->stream>>>(
                nullptr, (__half *)half_x, p->smooth, n, k);
        pack<false>((__half *)half_x, p->smooth, p->qx, p->dx, n, k, p->stream);
    } else if (x) {
        const size_t count = (size_t)n * k;
        cast_half<<<(count + 511) / 512, 256, 0, p->stream>>>(
            (const float2 *)x, (__half2 *)half_x, count / 2);
    }
    return cudaGetLastError() == cudaSuccess;
}

/* Row-major X W^T is column-major W^T X; no explicit transposes. */
static bool project_int8(OcCudaPrefill *p, const OcCudaWeight *w, float *dw,
                         float *out, unsigned n)
{
    const unsigned m = w->rows, k = w->cols;
    if ((size_t)m * k > p->capacity) return false;
    if (w->tiled) {
        if (!oc_verify_pack_int8(w, p->smooth, p->qw, dw, p->stream)) return false;
    } else {
        if (!oc_prefill_expand(w, p->w, p->stream)) return false;
        pack<true>(p->w, p->smooth, p->qw, dw, m, k, p->stream);
    }
    const int alpha = 1, beta = 0;
    return cublasGemmEx(p->blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha,
                        p->qw, CUDA_R_8I, k, p->qx, CUDA_R_8I, k, &beta, out,
                        CUDA_R_32I, m, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT)
        == CUBLAS_STATUS_SUCCESS;
}

bool oc_prefill_swiglu(OcCudaPrefill *p, const OcCudaWeight *gate, const OcCudaWeight *up,
                       float *g, float *u, void *half_x, unsigned n)
{
    if (!project_int8(p, gate, p->dw, g, n) || !project_int8(p, up, p->du, u, n))
        return false;
    const unsigned k = gate->rows;
    const Gated ffn = {(const int *)g, (const int *)u, p->dw, p->du, p->dx};
    balance<Input::SwiGLU><<<k / 32, 512, 0, p->stream>>>(
        nullptr, (__half *)half_x, p->smooth, n, k, ffn);
    pack<false>((__half *)half_x, p->smooth, p->qx, p->dx, n, k, p->stream);
    return cudaGetLastError() == cudaSuccess;
}

bool oc_prefill_gate(OcCudaPrefill *p, const OcCudaWeight *gate, const float *attn,
                     float *g, void *half_x, unsigned n)
{
    if (!project_int8(p, gate, p->dw, g, n)) return false;
    const unsigned k = gate->rows;
    const Gated input = {(const int *)g, nullptr, p->dw, nullptr, p->dx};
    balance<Input::Attention><<<k / 32, 512, 0, p->stream>>>(
        attn, (__half *)half_x, p->smooth, n, k, input);
    pack<false>((__half *)half_x, p->smooth, p->qx, p->dx, n, k, p->stream);
    return cudaGetLastError() == cudaSuccess;
}

bool oc_prefill_gemm(OcCudaPrefill *p, const OcCudaWeight *w,
                     const void *half_x, float *out, unsigned n, OcPrefillScales *defer)
{
    const unsigned m = w->rows, k = w->cols;
    if (defer) *defer = {};
    if (oc_prefill_int8(p, n) && m > OC_PREFILL_HALF_ROWS) {
        if (!project_int8(p, w, p->dw, out, n)) return false;
        if (defer) {
            *defer = {p->dx, p->dw};
            return true;
        }
        rescale<<<dim3((m + 1023) / 1024, n), 256, 0, p->stream>>>(
            (float4 *)out, (float4 *)p->dw, p->dx, m / 4);
        return cudaGetLastError() == cudaSuccess;
    }
    if ((size_t)m * k > p->capacity || !oc_prefill_expand(w, p->w, p->stream)) return false;
    const float alpha = 1, beta = 0;
    return cublasGemmEx(p->blas, CUBLAS_OP_T, CUBLAS_OP_N,
                        m, n, k, &alpha, p->w, CUDA_R_16F, k, half_x, CUDA_R_16F, k,
                        &beta, out, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
}
