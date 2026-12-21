/* Small-batch target verification for consecutive positions of ONE stream.
 * Matrix A is 16 output rows x 32 input columns. Matrix B is 8 tokens x
 * 32 input columns. q4 and q6 retain the original K-quant scales and codes;
 * the activation is the normal per-32 int8 + exact sum from cuda_mmq.cu.
 * No inter-block atomics: split K between warps of one thread block, then
 * reduce in a fixed order, including for a partly filled final tile. */
#include "cuda_verify.h"
#include "oxidize/quant.h"
#include <cuda_fp16.h>

namespace {
struct Q4Tile { uint2 q[32]; float2 scale[16]; };
struct Q6Tile { uint4 q[32]; float2 scale[16]; };
struct Inputs { uint2 q[32]; float2 scale[8]; };

/* Each lane holds two packed int8 quartets for columns 4*j and 4*j+16.
 * Q4_K uses one m16n8k32; Q6_K has a different multiplier for each half
 * so it uses two m16n8k16 operations. */
__device__ __forceinline__ int4 dot32(uint2 a, uint2 b, uint2 x)
{
    int4 d = {};
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
        : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w)
        : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(x.x), "r"(x.y));
#endif
    return d;
}

__device__ __forceinline__ int4 dot16(unsigned a, unsigned b, unsigned x)
{
    int4 d = {};
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {0,0,0,0};"
        : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w)
        : "r"(a), "r"(b), "r"(x));
#endif
    return d;
}

__device__ __forceinline__ uint2 nibbles(unsigned q)
{
    return make_uint2(q & 0x0f0f0f0fu, (q >> 4) & 0x0f0f0f0fu);
}

__device__ __forceinline__ void accumulate(const Q4Tile &a, const Inputs &x,
                                            unsigned lane, float4 &acc)
{
    const uint2 v = a.q[lane];
    const float2 r = a.scale[lane >> 2], s = a.scale[(lane >> 2) + 8];
    const float2 u = x.scale[2*(lane & 3)], w = x.scale[2*(lane & 3)+1];
    const int4 dot = dot32(nibbles(v.x), nibbles(v.y), x.q[lane]);
    acc.x += r.x * (u.x * dot.x) - r.y * u.y;
    acc.y += r.x * (w.x * dot.y) - r.y * w.y;
    acc.z += s.x * (u.x * dot.z) - s.y * u.y;
    acc.w += s.x * (w.x * dot.w) - s.y * w.y;
}

__device__ __forceinline__ void accumulate(const Q6Tile &a, const Inputs &x,
                                            unsigned lane, float4 &acc)
{
    const uint4 v = a.q[lane];
    const float2 r = a.scale[lane >> 2], s = a.scale[(lane >> 2) + 8];
    const float u = x.scale[2*(lane & 3)].x, w = x.scale[2*(lane & 3)+1].x;
    const uint2 y = x.q[lane];
    const int4 lo = dot16(v.x, v.y, y.x);
    const int4 hi = dot16(v.z, v.w, y.y);
    acc.x += u * (r.x * lo.x + r.y * hi.x);
    acc.y += w * (r.x * lo.y + r.y * hi.y);
    acc.z += u * (s.x * lo.z + s.y * hi.z);
    acc.w += w * (s.x * lo.w + s.y * hi.w);
}

template<class Tile, int W, int N>
__global__ void project(const Tile *__restrict__ a, const Inputs *__restrict__ b,
                        float *out, unsigned n, unsigned groups, unsigned stride)
{
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned row = blockIdx.x * 16 + (lane >> 2);
    const unsigned base = blockIdx.y * N;
    float4 acc[N] = {};
    #pragma unroll 4
    for (unsigned g = warp; g < groups; g += W) {
        const Tile &tile = a[blockIdx.x * groups + g];
        #pragma unroll
        for (unsigned t = 0; t < N; t++)
            accumulate(tile, b[(base+t)*groups + g], lane, acc[t]);
    }
    __shared__ float4 parts[W][N][32];
    #pragma unroll
    for (unsigned t = 0; t < N; t++) parts[warp][t][lane] = acc[t];
    __syncthreads();
    if (warp >= N) return;
    float4 v = parts[0][warp][lane];
    #pragma unroll
    for (unsigned w = 1; w < W; w++) {
        const float4 p = parts[w][warp][lane];
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
    }
    const unsigned t = (base + warp)*8 + (lane & 3)*2;
    if (t < n) { out[t*stride + row] = v.x; out[t*stride + row + 8] = v.z; }
    if (t+1 < n) { out[(t+1)*stride + row] = v.y; out[(t+1)*stride + row + 8] = v.w; }
}

__global__ void pack_inputs(const uint32_t *q, const float2 *scale, Inputs *out,
                            unsigned groups, unsigned n)
{
    const unsigned g = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g >= groups) return;
    const unsigned lane = threadIdx.x & 31, i = lane >> 2;
    const unsigned index = min(blockIdx.y*8 + i, n-1) * groups + g;
    Inputs &dst = out[blockIdx.y * groups + g];
    q += index*8 + (lane & 3);
    dst.q[lane] = make_uint2(q[0], q[4]);
    if (!(lane & 3)) dst.scale[i] = scale[index];
}

__device__ __forceinline__ float fp16(const uint8_t *p)
{
    return __half2float(*(const __half *)p);
}

__device__ __forceinline__ uint32_t pack4(const uint8_t *p, unsigned g, unsigned j)
{
    const uint32_t *q = (const uint32_t *)(p + 16 + 32*(g >> 1)) + j;
    const unsigned sh = 4*(g & 1);
    return ((q[0] >> sh) & 0x0f0f0f0fu) | (((q[4] >> sh) & 0x0f0f0f0fu) << 4);
}

__device__ __forceinline__ float2 scale4(const uint8_t *p, unsigned g)
{
    const uint8_t *s = p + 4;
    const unsigned a = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
    const unsigned z = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
    return make_float2(fp16(p) * a, fp16(p+2) * z);
}

__device__ __forceinline__ uint32_t pack6(const uint8_t *p, unsigned g, unsigned j)
{
    const uint32_t l = ((const uint32_t *)p)[(g >> 2)*16 + (g & 1)*8 + j];
    const uint32_t h = ((const uint32_t *)(p+128))[(g >> 2)*8 + j];
    const uint32_t q = ((l >> ((g & 2)*2)) & 0x0f0f0f0fu)
                     | (((h >> ((g & 3)*2)) & 0x03030303u) << 4);
    /* Subtract 32 independently in each byte, without a borrow. */
    return ((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

__device__ __forceinline__ float2 scale6(const uint8_t *p, unsigned g)
{
    const int8_t *s = (const int8_t *)(p + 192 + g*2);
    const float d = fp16(p + 208);
    return make_float2(d*s[0], d*s[1]);
}

/* Warp per tile. The device block stride for Q6_K includes alignment pad. */
__global__ void pack_weights(const uint8_t *src, size_t stride, void *out,
                             unsigned groups, unsigned count, bool q6)
{
    const unsigned tile = blockIdx.x*8 + (threadIdx.x >> 5);
    if (tile >= count) return;
    const unsigned lane = threadIdx.x & 31, i = lane >> 2, j = lane & 3;
    const unsigned g = tile % groups;
    const uint8_t *a = src + (tile/groups*16 + i)*stride + (g >> 3)*(q6 ? 224 : 144);
    const uint8_t *b = a + 8*stride;
    const unsigned k = g & 7;
    if (q6) {
        Q6Tile &dst = ((Q6Tile *)out)[tile];
        dst.q[lane] = make_uint4(pack6(a,k,j), pack6(b,k,j), pack6(a,k,j+4), pack6(b,k,j+4));
        if (j == 0) { dst.scale[i] = scale6(a,k); dst.scale[i+8] = scale6(b,k); }
    } else {
        Q4Tile &dst = ((Q4Tile *)out)[tile];
        dst.q[lane] = make_uint2(pack4(a,k,j), pack4(b,k,j));
        if (j == 0) { dst.scale[i] = scale4(a,k); dst.scale[i+8] = scale4(b,k); }
    }
}

template<class Tile>
__global__ void expand_weights(const Tile *tiles, __half *out, unsigned groups,
                               unsigned count)
{
    const unsigned tile = blockIdx.x*8 + (threadIdx.x >> 5);
    if (tile >= count) return;
    const unsigned lane = threadIdx.x & 31, i = lane >> 2, j = lane & 3;
    const Tile &src = tiles[tile];
    const unsigned row = (tile/groups)*16 + i;
    #pragma unroll
    for (unsigned r = 0; r < 2; r++) {
        const float2 s = src.scale[i+8*r];
        #pragma unroll
        for (unsigned h = 0; h < 2; h++) {
            unsigned q;
            float d, z;
            if constexpr (sizeof(Tile) == sizeof(Q4Tile)) {
                const uint2 v = src.q[lane];
                q = ((r ? v.y : v.x) >> (4*h)) & 0x0f0f0f0fu;
                d = s.x; z = s.y;
            } else {
                const uint4 v = src.q[lane];
                q = h ? (r ? v.w : v.z) : (r ? v.y : v.x);
                d = h ? s.y : s.x; z = 0;
            }
            __half2 *dst = (__half2 *)(out + ((row+8*r)*groups + tile%groups)*32 + h*16 + 4*j);
            dst[0] = __floats2half2_rn(d*(int8_t)q - z, d*(int8_t)(q >> 8) - z);
            dst[1] = __floats2half2_rn(d*(int8_t)(q >> 16) - z, d*(int8_t)(q >> 24) - z);
        }
    }
}

template<class Tile, int W>
void launch(const OcCudaWeight *w, const Inputs *b, float *out, uint32_t n, cudaStream_t s)
{
    const Tile *a = (const Tile *)w->data;
    const dim3 grid(w->rows/16, (n+15)/16);
    if (n <= 8) project<Tile,W,1><<<grid,32*W,0,s>>>(a,b,out,n,w->cols/32,w->rows);
    else project<Tile,W,2><<<grid,32*W,0,s>>>(a,b,out,n,w->cols/32,w->rows);
}
} // namespace

bool oc_verify_supported(void)
{
    /* Check the selected image, not just the device: a pre-Ampere PTX
     * fallback JITed on a newer GPU has no integer MMA instructions. */
    cudaFuncAttributes attr;
    return cudaFuncGetAttributes(&attr, project<Q4Tile,8,1>) == cudaSuccess &&
           attr.ptxVersion >= 80;
}

size_t oc_verify_workspace(uint32_t tokens, uint32_t cols)
{
    return (size_t)((tokens + 15)/16) * 2 * (cols/32) * sizeof(Inputs);
}

bool oc_verify_repack(OcCudaWeight *w, cudaStream_t s)
{
    const bool q6 = w->qtype == OC_QUANT_Q6_K;
    if ((!q6 && w->qtype != OC_QUANT_Q4_K_S && w->qtype != OC_QUANT_Q4_K_M) ||
        !w->packed || w->tiled || w->rows % 16 || w->cols % 256) return false;
    const unsigned groups = w->cols/32, count = w->rows/16 * groups;
    const size_t bytes = (size_t)count * (q6 ? sizeof(Q6Tile) : sizeof(Q4Tile));
    void *dst;
    if (cudaMalloc(&dst, bytes) != cudaSuccess) return false;
    pack_weights<<<(count+7)/8, 256, 0, s>>>((const uint8_t *)w->data, w->row_bytes,
                                             dst, groups, count, q6);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) {
        cudaFree(dst);
        return false;
    }
    cudaFree(w->data);
    w->data = dst;
    w->row_bytes = bytes / w->rows;
    w->tiled = true;
    return true;
}

bool oc_verify_expand(const OcCudaWeight *w, void *out, cudaStream_t s)
{
    const unsigned groups = w->cols/32, count = w->rows/16 * groups;
    if (w->qtype == OC_QUANT_Q6_K)
        expand_weights<<<(count+7)/8,256,0,s>>>((const Q6Tile *)w->data, (__half *)out, groups, count);
    else
        expand_weights<<<(count+7)/8,256,0,s>>>((const Q4Tile *)w->data, (__half *)out, groups, count);
    return cudaGetLastError() == cudaSuccess;
}

bool oc_verify_inputs(const int8_t *q, const float *scale_sum, void *out,
                      uint32_t tokens, uint32_t cols, cudaStream_t s)
{
    const unsigned groups = cols/32;
    const unsigned tiles = tokens <= 8 ? 1 : 2*((tokens+15)/16);
    pack_inputs<<<dim3((groups+7)/8,tiles),256,0,s>>>(
        (const uint32_t *)q, (const float2 *)scale_sum, (Inputs *)out, groups, tokens);
    return cudaGetLastError() == cudaSuccess;
}

bool oc_verify_project(const OcCudaWeight *w, const void *x, float *out,
                       uint32_t tokens, cudaStream_t s)
{
    const Inputs *b = (const Inputs *)x;
    if (w->qtype == OC_QUANT_Q6_K)
        launch<Q6Tile,8>(w,b,out,tokens,s);
    else if (w->rows < 5000)
        launch<Q4Tile,16>(w,b,out,tokens,s);
    else
        launch<Q4Tile,8>(w,b,out,tokens,s);
    return cudaGetLastError() == cudaSuccess;
}
