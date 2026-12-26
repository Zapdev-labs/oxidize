#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

/* A = [16 output features, 16 input features], B = eight token vectors
 * transposed. Lane l holds pairs at 2*(l%4) and 2*(l%4)+8, row l/4.
 * Split activations into half + residual: rounding the input to half once
 * changes target logits enough to affect greedy verification. */
namespace muse_mma {

__device__ __forceinline__ unsigned pack(float2 v)
{
    __half2_raw h = __float22half2_rn(v);
    return (unsigned)h.x | ((unsigned)h.y << 16);
}

__device__ __forceinline__ __half2 unpack(unsigned v)
{
    return __halves2half2(__ushort_as_half((unsigned short)v),
                          __ushort_as_half((unsigned short)(v >> 16)));
}

__device__ __forceinline__ float2 load_pair(const float *v)
{
    return *reinterpret_cast<const float2 *>(v);
}

__device__ __forceinline__ uint4 activation(float2 a, float2 b)
{
    unsigned x = pack(a), y = pack(b);
    float2 ah = __half22float2(unpack(x));
    float2 bh = __half22float2(unpack(y));
    return make_uint4(x, y, pack(make_float2(a.x - ah.x, a.y - ah.y)),
                         pack(make_float2(b.x - bh.x, b.y - bh.y)));
}

__device__ __forceinline__ void mma(float4 &d, uint4 a, unsigned x, unsigned y)
{
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x), "r"(y));
#else
    /* Same fragments on pre-Ampere builds without m16n8k16. */
    unsigned lane = threadIdx.x & 31;
    #pragma unroll
    for (unsigned k = 0; k < 8; ++k) {
        unsigned ai = (lane & ~3u) + (k & 3);
        unsigned bi = (lane & 3) * 8 + (k & 3);
        float2 u = __half22float2(unpack(__shfl_sync(~0u, k < 4 ? a.x : a.z, ai)));
        float2 v = __half22float2(unpack(__shfl_sync(~0u, k < 4 ? a.y : a.w, ai)));
        float2 s = __half22float2(unpack(__shfl_sync(~0u, k < 4 ? x : y, bi)));
        float2 t = __half22float2(unpack(__shfl_sync(~0u, k < 4 ? x : y, bi + 4)));
        d.x += u.x*s.x + u.y*s.y; d.y += u.x*t.x + u.y*t.y;
        d.z += v.x*s.x + v.y*s.y; d.w += v.x*t.x + v.y*t.y;
    }
#endif
}

/* Eight warps split K. Each tile is decoded once, regardless of token count.
 * K and N are multiples of 128. Only the final stores skip padding rows. */
template<int Groups, class Weights>
__global__ void project(Weights w, const uint4 *input, float *out,
                        unsigned rows, unsigned K, size_t stride)
{
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float4 acc[Groups] = {};
    #pragma unroll 2
    for (unsigned kt = warp; kt < K / 16; kt += 8) {
        uint4 a = w(kt, blockIdx.x, lane);
        #pragma unroll
        for (int g = 0; g < Groups; ++g) {
            uint4 b = input[(kt * Groups + g) * 32 + lane];
            mma(acc[g], a, b.x, b.y);
            mma(acc[g], a, b.z, b.w);
        }
    }
    __shared__ float4 sums[Groups][8][32];
    #pragma unroll
    for (int g = 0; g < Groups; ++g) sums[g][warp][lane] = acc[g];
    __syncthreads();
    if (warp >= Groups) return;
    float4 s = sums[warp][0][lane];
    #pragma unroll
    for (int j = 1; j < 8; ++j) {
        float4 t = sums[warp][j][lane];
        s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w;
    }
    unsigned m = warp * 8 + (lane & 3) * 2;
    if (m >= rows) return;
    float *dst = out + m * stride + blockIdx.x * 16 + lane / 4;
    dst[0] = s.x; dst[8] = s.z;
    if (m + 1 < rows) { dst[stride] = s.y; dst[stride + 8] = s.w; }
}

/* Coalesce activation reads across the warp in project(). */
static __global__ void prepare(const float *in, size_t stride, uint4 *dst,
                               unsigned rows, unsigned groups)
{
    unsigned idx = blockIdx.x * 256 + threadIdx.x;
    unsigned m = (idx >> 2) % (groups * 8);
    unsigned k = (idx / (groups * 32)) * 16 + (idx & 3) * 2;
    uint4 b = {};
    if (m < rows) {
        const float *v = in + m * stride + k;
        b = activation(load_pair(v), load_pair(v + 8));
    }
    dst[idx] = b;
}

template<class Weights>
inline void run(Weights w, float *out, size_t out_stride, unsigned rows,
                unsigned N, unsigned K, const uint4 *scratch, cudaStream_t stream)
{
    if (rows <= 8)
        project<1><<<N / 16, 256, 0, stream>>>(w, scratch, out, rows, K, out_stride);
    else
        project<2><<<N / 16, 256, 0, stream>>>(w, scratch, out, rows, K, out_stride);
}
} // namespace muse_mma
