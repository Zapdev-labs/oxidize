/* Small-batch target verification for consecutive positions of ONE stream.
 * Matrix A is 16 output rows x 32 input columns. Matrix B is 8 tokens x
 * 32 input columns. q4 and q6 retain the original K-quant scales and codes;
 * the activation is the normal per-32 int8 + exact sum from cuda_mmq.cu.
 * No inter-block atomics: split K between warps of one thread block, then
 * reduce in a fixed order, including for a partly filled final tile. */
#include "cuda_verify.h"
#include "oxidize/quant.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace {
/* Keep the superblock multipliers once per 256 columns. Storing FP32
 * factors for every 32 columns would add 5.8 GB per BRISK verification.
 * Within each group place a warp's 32 words consecutively. */
struct Q4Tile { uint2 q[8][32]; __half2 d[16]; uchar2 scale[8][16]; };
struct Q6Tile { uint2 lo[8][32]; unsigned hi[8][32]; __half d[16]; char2 scale[8][16]; };
static_assert(sizeof(Q4Tile) == 16*148 && sizeof(Q6Tile) == 16*210);
struct Inputs { uint2 q[32]; float2 scale[8]; };

template<class Codes> struct Fragment { Codes q; float2 r, s; };

__device__ __forceinline__ float2 factors(const Q4Tile &a, unsigned i, unsigned g)
{
    const float2 d = __half22float2(a.d[i]);
    const uchar2 sc = a.scale[g][i];
    return make_float2(d.x * sc.x, d.y * sc.y);
}

__device__ __forceinline__ float2 factors(const Q6Tile &a, unsigned i, unsigned g)
{
    const float d = __half2float(a.d[i]);
    const char2 sc = a.scale[g][i];
    return make_float2(d * sc.x, d * sc.y);
}

__device__ __forceinline__ unsigned signed6(unsigned lo, unsigned hi)
{
    const unsigned u = (lo & 0x0f0f0f0fu) | ((hi & 0x03030303u) << 4);
    /* Subtract 32 independently in each byte, without a borrow. */
    return ((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

__device__ __forceinline__ Fragment<uint2> fragment(const Q4Tile &a, unsigned g,
                                                     unsigned lane)
{
    const unsigned i = lane >> 2;
    return {a.q[g][lane], factors(a, i, g), factors(a, i+8, g)};
}

__device__ __forceinline__ Fragment<uint4> fragment(const Q6Tile &a, unsigned g,
                                                     unsigned lane)
{
    const unsigned i = lane >> 2;
    const uint2 v = a.lo[g][lane];
    const unsigned h = a.hi[g][lane];
    const uint4 q = make_uint4(signed6(v.x, h), signed6(v.y, h >> 2),
                               signed6(v.x >> 4, h >> 4), signed6(v.y >> 4, h >> 6));
    return {q, factors(a, i, g), factors(a, i+8, g)};
}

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

__device__ __forceinline__ void accumulate(Fragment<uint2> a, const Inputs &x,
                                            unsigned lane, float4 &acc)
{
    const uint2 v = a.q;
    const float2 r = a.r, s = a.s;
    const float2 u = x.scale[2*(lane & 3)], w = x.scale[2*(lane & 3)+1];
    const int4 dot = dot32(nibbles(v.x), nibbles(v.y), x.q[lane]);
    acc.x += r.x * (u.x * dot.x) - r.y * u.y;
    acc.y += r.x * (w.x * dot.y) - r.y * w.y;
    acc.z += s.x * (u.x * dot.z) - s.y * u.y;
    acc.w += s.x * (w.x * dot.w) - s.y * w.y;
}

__device__ __forceinline__ void accumulate(Fragment<uint4> a, const Inputs &x,
                                            unsigned lane, float4 &acc)
{
    const uint4 v = a.q;
    const float2 r = a.r, s = a.s;
    const float u = x.scale[2*(lane & 3)].x, w = x.scale[2*(lane & 3)+1].x;
    const uint2 y = x.q[lane];
    const int4 lo = dot16(v.x, v.y, y.x);
    const int4 hi = dot16(v.z, v.w, y.y);
    acc.x += u * (r.x * lo.x + r.y * hi.x);
    acc.y += w * (r.x * lo.y + r.y * hi.y);
    acc.z += u * (s.x * lo.z + s.y * hi.z);
    acc.w += w * (s.x * lo.w + s.y * hi.w);
}

/* M adjacent output tiles share each activation fragment; N token tiles
 * share a weight fragment. Keep W and the reduction order independent of
 * both dimensions. Reuse one shared plane to bound the CTA footprint. */
template<class Tile, int W, int N, int M = 1, int Unroll = 4>
__device__ __forceinline__ void project_rows(const Tile *__restrict__ a,
    const Inputs *__restrict__ b, float *out, unsigned n, unsigned groups,
    unsigned stride, float4 parts[][N][32])
{
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned row = blockIdx.y * M * 16 + (lane >> 2);
    const unsigned base = blockIdx.x * N;
    const Tile *weights = a + blockIdx.y * M * (groups / 8);
    const Inputs *x = b + base * groups;
    float4 acc[M][N] = {};
    #pragma unroll Unroll
    for (unsigned g = warp; g < groups; g += W) {
        #pragma unroll
        for (unsigned m = 0; m < M; m++) {
            const auto tile = fragment(weights[(m * groups + g) / 8], g & 7, lane);
            #pragma unroll
            for (unsigned t = 0; t < N; t++)
                accumulate(tile, x[t * groups + g], lane, acc[m][t]);
        }
    }
    #pragma unroll
    for (unsigned m = 0; m < M; m++) {
        if (m) __syncthreads();
        #pragma unroll
        for (unsigned t = 0; t < N; t++) parts[warp][t][lane] = acc[m][t];
        __syncthreads();
        if (warp >= N) continue;
        float4 v = parts[0][warp][lane];
        #pragma unroll
        for (unsigned w = 1; w < W; w++) {
            const float4 p = parts[w][warp][lane];
            v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
        }
        const unsigned t = (base + warp)*8 + (lane & 3)*2;
        const unsigned r = row + m * 16;
        if (t < n) { out[t*stride + r] = v.x; out[t*stride + r + 8] = v.z; }
        if (t+1 < n) { out[(t+1)*stride + r] = v.y; out[(t+1)*stride + r + 8] = v.w; }
    }
}

template<class Tile, int W, int N, int M = 1, int Unroll = 4>
__global__ __launch_bounds__(32 * W)
void project(const Tile *__restrict__ a, const Inputs *__restrict__ b,
             float *out, unsigned n, unsigned groups, unsigned stride)
{
    __shared__ float4 parts[W][N][32];
    project_rows<Tile,W,N,M,Unroll>(a, b, out, n, groups, stride, parts);
}

/* Each 256-row GQA projection alone has only 16 CTAs. Schedule both in
 * one grid, retaining separate output strides and the same K reduction. */
template<class V>
__global__ void project_kv(const Q4Tile *k, const V *v, const Inputs *x,
                           float *keys, float *values, unsigned n, unsigned groups)
{
    __shared__ float4 parts[16][2][32];
    if (!blockIdx.z)
        project_rows<Q4Tile,16,2>(k, x, keys, n, groups, 256, parts);
    else
        project_rows<V,16,2>(v, x, values, n, groups, 256, parts);
}

/* One warp per token and 32 columns. Match k_mmq_quant_x's reduction order
 * and rounding, but write the B fragment directly: no transposition pass,
 * half copy or integer sums. Q4_K's affine bias uses the original FP32 sum. */
__global__ void pack_inputs(const float *x, Inputs *out, unsigned groups, unsigned n)
{
    const unsigned g = blockIdx.x, i = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned t = blockIdx.y * 8 + i;
    Inputs &dst = out[blockIdx.y * groups + g];
    const float v = t < n ? x[(t * groups + g) * 32 + lane] : 0.f;
    float peak = fabsf(v), sum = v;
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        peak = fmaxf(peak, __shfl_down_sync(~0u, peak, d));
        sum += __shfl_down_sync(~0u, sum, d);
    }
    peak = __shfl_sync(~0u, peak, 0);
    const float scale = peak > 0 ? peak * (1.f / 127.f) : 1.f;
    if (lane == 0) dst.scale[i] = make_float2(scale, sum);
    unsigned q = (unsigned)max(-127, min(127, __float2int_rn(v / scale))) & 255;
    q |= __shfl_down_sync(~0u, q, 1) << 8;
    q |= __shfl_down_sync(~0u, q, 2) << 16;
    const unsigned hi = __shfl_down_sync(~0u, q, 16);
    if (lane < 16 && !(lane & 3))
        dst.q[4*i + lane/4] = make_uint2(q, hi);
}

__device__ __forceinline__ uint32_t pack4(const uint8_t *p, unsigned g, unsigned j)
{
    const uint32_t *q = (const uint32_t *)(p + 16 + 32*(g >> 1)) + j;
    const unsigned sh = 4*(g & 1);
    return ((q[0] >> sh) & 0x0f0f0f0fu) | (((q[4] >> sh) & 0x0f0f0f0fu) << 4);
}

__device__ __forceinline__ uchar2 scale4(const uint8_t *p, unsigned g)
{
    const uint8_t *s = p + 4;
    const unsigned a = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
    const unsigned z = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
    return make_uchar2(a, z);
}

__device__ __forceinline__ uint32_t pack6(const uint8_t *p, unsigned g, unsigned j)
{
    const uint32_t l = ((const uint32_t *)p)[(g >> 2)*16 + (g & 1)*8 + j];
    const uint32_t h = ((const uint32_t *)(p+128))[(g >> 2)*8 + j];
    return ((l >> ((g & 2)*2)) & 0x0f0f0f0fu)
         | (((h >> ((g & 3)*2)) & 0x03030303u) << 4);
}

__device__ __forceinline__ void store6(Q6Tile &dst, unsigned k, unsigned lane,
                                        unsigned x, unsigned y, unsigned u, unsigned v)
{
    const unsigned lo = 0x0f0f0f0fu, hi = 0x30303030u;
    dst.lo[k][lane] = make_uint2((x & lo) | ((u & lo) << 4),
                                 (y & lo) | ((v & lo) << 4));
    dst.hi[k][lane] = ((x & hi) >> 4) | ((y & hi) >> 2) | (u & hi) | ((v & hi) << 2);
}

__device__ __forceinline__ float quad_sum(float x)
{
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    return x + __shfl_xor_sync(0xffffffffu, x, 1);
}

__device__ __forceinline__ float quad_max(float x)
{
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
    return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
}

/* Assistant only. A warp packs two 256-column rows in native MMA order.
 * Four lanes fit x ≈ scale*code - bias over each group of 32. Alternate
 * rounding and weighted least squares twice to preserve larger weights.
 * This is a private device layout, not a serialized GGUF block: use all
 * eight bits available in each of the scale and bias fields. */
__global__ void quantize_draft(const __nv_bfloat16 *src, Q4Tile *out, unsigned cols)
{
    const unsigned i = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned g = lane / 4, j = lane % 4, blocks = cols / 256;
    Q4Tile &tile = out[blockIdx.x];
    unsigned codes[2] = {};
    #pragma unroll
    for (unsigned r = 0; r < 2; r++) {
        const unsigned row = i + r*8, y = blockIdx.x / blocks * 16 + row;
        const auto *p = src + (size_t)y*cols + blockIdx.x % blocks * 256 + g*32 + j*4;
        float x[8], peak = 0, bias = 0;
        #pragma unroll
        for (unsigned t = 0; t < 8; t++) {
            x[t] = __bfloat162float(p[t%4 + t/4*16]);
            peak = fmaxf(peak, x[t]);
            bias = fmaxf(bias, -x[t]);
        }
        peak = quad_max(peak);
        bias = quad_max(bias);
        float scale = (peak + bias) / 15.f;
        for (int it = 0; it < 2; it++) {
            float sw = 0, sq = 0, sqq = 0, sx = 0, sqx = 0;
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                const float q = scale > 0 ?
                    float(max(0, min(15, __float2int_rn((x[t] + bias) / scale)))) : 0;
                const float rel = x[t] / (peak + bias + 1.e-10f);
                const float w = 1 + 4 * rel * rel;
                sw += w;
                sq += q*w;
                sqq += q*q*w;
                sx += w*x[t];
                sqx += w*q*x[t];
            }
            sw = quad_sum(sw); sq = quad_sum(sq); sqq = quad_sum(sqq);
            sx = quad_sum(sx); sqx = quad_sum(sqx);
            const float det = sqq*sw - sq*sq;
            if (det > 0) {
                scale = fmaxf(0, (sqx*sw - sx*sq) / det);
                bias = fmaxf(0, (sq*sqx - sqq*sx) / det);
            }
        }
        float ms = scale, mb = bias;
        #pragma unroll
        for (int d = 16; d >= 4; d >>= 1) {
            ms = fmaxf(ms, __shfl_xor_sync(0xffffffffu, ms, d));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, d));
        }
        const __half2 base = __floats2half2_rn(ms/255.f, mb/255.f);
        const float2 f = __half22float2(base);
        if (!lane) tile.d[row] = base;
        const int s = f.x > 0 ? min(255, max(1, __float2int_rn(scale/f.x))) : 0;
        const int z = f.y > 0 ? min(255, max(0, __float2int_rn(bias/f.y))) : 0;
        if (!j) tile.scale[g][row] = make_uchar2(s, z);
        const float inv = s ? 1.f / (s*f.x) : 0.f;
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            const int q = max(0, min(15, __float2int_rn((x[t] + z*f.y)*inv)));
            codes[r] |= unsigned(q) << (8*(t%4) + 4*(t/4));
        }
    }
    tile.q[g][4*i+j] = make_uint2(codes[0], codes[1]);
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
        Q6Tile &dst = ((Q6Tile *)out)[tile / 8];
        const unsigned x = pack6(a,k,j), y = pack6(b,k,j);
        const unsigned u = pack6(a,k,j+4), v = pack6(b,k,j+4);
        store6(dst, k, lane, x, y, u, v);
        if (j == 0) {
            dst.scale[k][i] = *(const char2 *)(a + 192 + k*2);
            dst.scale[k][i+8] = *(const char2 *)(b + 192 + k*2);
            if (!k) {
                dst.d[i] = *(const __half *)(a+208);
                dst.d[i+8] = *(const __half *)(b+208);
            }
        }
    } else {
        Q4Tile &dst = ((Q4Tile *)out)[tile / 8];
        dst.q[k][lane] = make_uint2(pack4(a,k,j), pack4(b,k,j));
        if (j == 0) {
            dst.scale[k][i] = scale4(a,k);
            dst.scale[k][i+8] = scale4(b,k);
            if (!k) {
                dst.d[i] = *(const __half2 *)a;
                dst.d[i+8] = *(const __half2 *)b;
            }
        }
    }
}

/* Preserve the half rounding of wide prefill for both FP16 and INT8. */
template<class Codes>
__device__ __forceinline__ void dequant4(Fragment<Codes> src, unsigned r, unsigned h,
                                          __half2 &lo, __half2 &hi)
{
    const float2 s = r ? src.s : src.r;
    unsigned q;
    float d, z;
    if constexpr (sizeof(Codes) == sizeof(uint2)) {
        q = ((r ? src.q.y : src.q.x) >> (4*h)) & 0x0f0f0f0fu;
        d = s.x; z = s.y;
    } else {
        q = h ? (r ? src.q.w : src.q.z) : (r ? src.q.y : src.q.x);
        d = h ? s.y : s.x; z = 0;
    }
    lo = __floats2half2_rn(d*(int8_t)q - z, d*(int8_t)(q >> 8) - z);
    hi = __floats2half2_rn(d*(int8_t)(q >> 16) - z, d*(int8_t)(q >> 24) - z);
}

template<class Tile>
__global__ void expand_weights(const Tile *tiles, __half *out, unsigned groups,
                               unsigned count)
{
    const unsigned tile = blockIdx.x*8 + (threadIdx.x >> 5);
    if (tile >= count) return;
    const unsigned lane = threadIdx.x & 31, i = lane >> 2, j = lane & 3;
    const auto src = fragment(tiles[tile / 8], tile & 7, lane);
    const unsigned row = (tile/groups)*16 + i;
    #pragma unroll
    for (unsigned r = 0; r < 2; r++) {
        #pragma unroll
        for (unsigned h = 0; h < 2; h++) {
            __half2 *dst = (__half2 *)(out + ((row+8*r)*groups + tile%groups)*32 + h*16 + 4*j);
            dequant4(src, r, h, dst[0], dst[1]);
        }
    }
}

__device__ __forceinline__ float warp_max(float v)
{
    #pragma unroll
    for (unsigned d = 16; d; d >>= 1)
        v = fmaxf(v, __shfl_xor_sync(~0u, v, d));
    return v;
}

/* Each CTA owns the two rows interleaved in a packed MMA fragment.
 * Four neighboring lanes read a 32-column group from both rows. Retain
 * the balanced weights in registers until both row maxima are known:
 * no intermediate matrix write and reread between expand and quantize. */
constexpr unsigned PackThreads = 512;
constexpr unsigned PackCols = PackThreads * 8;
template<class Tile, unsigned Iter>
__global__ void pack_int8(const Tile *__restrict__ tiles, const float4 *__restrict__ smooth,
                          char4 *__restrict__ out, float *__restrict__ scales, unsigned k)
{
    const unsigned block = blockIdx.x / 8, i = blockIdx.x % 8;
    const unsigned row = block * 16 + i, tid = threadIdx.x, j = tid % 4;
    const unsigned groups = k / 32;
    float4 values[Iter][2][2];
    float maxima[2] = {};
    #pragma unroll
    for (unsigned a = 0; a < Iter; a++) {
        const unsigned g = (tid + a * PackThreads) / 4;
        if (g >= groups) break;
        const auto f = fragment(tiles[block * (groups / 8) + g / 8], g % 8, 4 * i + j);
        #pragma unroll
        for (unsigned h = 0; h < 2; h++) {
            const float4 s = smooth[g * 8 + h * 4 + j];
            #pragma unroll
            for (unsigned r = 0; r < 2; r++) {
                __half2 lo, hi;
                dequant4(f, r, h, lo, hi);
                const float2 l = __half22float2(lo), u = __half22float2(hi);
                const float4 v = make_float4(l.x * s.x, l.y * s.y, u.x * s.z, u.y * s.w);
                values[a][h][r] = v;
                const float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                                         fmaxf(fabsf(v.z), fabsf(v.w)));
                maxima[r] = fmaxf(maxima[r], peak);
            }
        }
    }
    __shared__ float partial[2][PackThreads / 32];
    #pragma unroll
    for (unsigned r = 0; r < 2; r++) {
        const float peak = warp_max(maxima[r]);
        if (!(tid % 32)) partial[r][tid / 32] = peak;
    }
    __syncthreads();
    #pragma unroll
    for (unsigned r = 0; r < 2; r++) {
        const float peak = warp_max(partial[r][tid % (PackThreads / 32)]);
        if (!tid) scales[row + 8 * r] = peak * (1.f / 127.f);
        const float inv = peak > 0 ? 127.f / peak : 0.f;
        #pragma unroll
        for (unsigned a = 0; a < Iter; a++) {
            const unsigned g = (tid + a * PackThreads) / 4;
            if (g >= groups) break;
            #pragma unroll
            for (unsigned h = 0; h < 2; h++) {
                const float4 v = values[a][h][r];
                out[(row + 8 * r) * (k / 4) + g * 8 + h * 4 + j] =
                    make_char4(__float2int_rn(v.x * inv), __float2int_rn(v.y * inv),
                               __float2int_rn(v.z * inv), __float2int_rn(v.w * inv));
            }
        }
    }
}

template<class Tile>
void launch_pack(const OcCudaWeight *w, const float4 *s, char4 *out, float *dw, cudaStream_t stream)
{
    constexpr unsigned wide = OC_VERIFY_INT8_MAX_COLS / PackCols;
    const Tile *tiles = (const Tile *)w->data;
    if (w->cols <= 2 * PackCols)
        pack_int8<Tile,2><<<w->rows / 2, PackThreads, 0, stream>>>(tiles, s, out, dw, w->cols);
    else
        pack_int8<Tile,wide><<<w->rows / 2, PackThreads, 0, stream>>>(tiles, s, out, dw, w->cols);
}

constexpr unsigned ReuseMin = 49;

template<class Tile, int W>
void launch(const OcCudaWeight *w, const Inputs *b, float *out, uint32_t n, cudaStream_t s)
{
    const Tile *a = (const Tile *)w->data;
    const dim3 grid((n+15)/16, w->rows/16);
    if (n <= 8) {
        project<Tile,W,1><<<grid,32*W,0,s>>>(a,b,out,n,w->cols/32,w->rows);
    } else if (n >= ReuseMin && w->rows >= 1024 && !(w->rows % 64)) {
        constexpr unsigned M = sizeof(Tile) == sizeof(Q4Tile) ? 4 : 2;
        const dim3 wide((n+31)/32, w->rows/(16*M));
        project<Tile,W,4,M,1><<<wide,32*W,0,s>>>(a,b,out,n,w->cols/32,w->rows);
    } else if (w->rows >= 16384 && !(w->rows % 32) && w->cols <= 8192) {
        const dim3 pair(grid.x, grid.y / 2);
        project<Tile,W,2,2,2><<<pair,32*W,0,s>>>(a,b,out,n,w->cols/32,w->rows);
    } else {
        project<Tile,W,2><<<grid,32*W,0,s>>>(a,b,out,n,w->cols/32,w->rows);
    }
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

static_assert(sizeof(Inputs) <= 8 * 32 * sizeof(__half), "activation arena too small");

bool oc_verify_repack(OcCudaWeight *w, cudaStream_t s)
{
    const bool q6 = w->qtype == OC_QUANT_Q6_K;
    if ((!q6 && w->qtype != OC_QUANT_Q4_K_S && w->qtype != OC_QUANT_Q4_K_M) ||
        !w->packed || w->tiled || w->rows % 16 || w->cols % 256) return false;
    const unsigned groups = w->cols/32, count = w->rows/16 * groups;
    const size_t bytes = (size_t)count / 8 * (q6 ? sizeof(Q6Tile) : sizeof(Q4Tile));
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

bool oc_verify_quantize_draft(OcCudaWeight *out, const void *bf16,
                              uint32_t rows, uint32_t cols, cudaStream_t s)
{
    if (!rows || !cols || rows % 16 || cols % 256) return false;
    const size_t count = (size_t)(rows / 16) * (cols / 256);
    Q4Tile *dst;
    if (cudaMalloc(&dst, count * sizeof(Q4Tile)) != cudaSuccess) return false;
    quantize_draft<<<count, 256, 0, s>>>((const __nv_bfloat16 *)bf16, dst, cols);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) {
        cudaFree(dst);
        return false;
    }
    *out = {dst, count * sizeof(Q4Tile) / rows, OC_QUANT_Q4_K_M, rows, cols, true, true};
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

bool oc_verify_pack_int8(const OcCudaWeight *w, const float *smooth, int8_t *out,
                         float *scales, cudaStream_t stream)
{
    if (w->cols > OC_VERIFY_INT8_MAX_COLS) return false;
    if (w->qtype == OC_QUANT_Q6_K)
        launch_pack<Q6Tile>(w, (const float4 *)smooth, (char4 *)out, scales, stream);
    else
        launch_pack<Q4Tile>(w, (const float4 *)smooth, (char4 *)out, scales, stream);
    return cudaGetLastError() == cudaSuccess;
}

bool oc_verify_inputs(const float *x, void *out, uint32_t tokens,
                      uint32_t cols, cudaStream_t s)
{
    const unsigned groups = cols/32;
    const unsigned tiles = tokens <= 8 ? 1 : tokens < ReuseMin
        ? 2*((tokens+15)/16) : 4*((tokens+31)/32);
    pack_inputs<<<dim3(groups,tiles),256,0,s>>>(x, (Inputs *)out, groups, tokens);
    return cudaGetLastError() == cudaSuccess;
}

bool oc_verify_kv(const OcCudaWeight *k, const OcCudaWeight *v, const void *x,
                  float *keys, float *values, uint32_t tokens, cudaStream_t s)
{
    if (tokens <= 8 || k->rows != 256 || v->rows != 256 || k->qtype == OC_QUANT_Q6_K)
        return oc_verify_project(k, x, keys, tokens, s) &&
               oc_verify_project(v, x, values, tokens, s);
    const dim3 grid((tokens + 15) / 16, 16, 2);
    const Q4Tile *a = (const Q4Tile *)k->data;
    const Inputs *b = (const Inputs *)x;
    if (v->qtype == OC_QUANT_Q6_K)
        project_kv<<<grid,512,0,s>>>(a, (const Q6Tile *)v->data, b,
                                     keys, values, tokens, k->cols/32);
    else
        project_kv<<<grid,512,0,s>>>(a, (const Q4Tile *)v->data, b,
                                     keys, values, tokens, k->cols/32);
    return cudaGetLastError() == cudaSuccess;
}

bool oc_verify_project(const OcCudaWeight *w, const void *x, float *out,
                       uint32_t tokens, cudaStream_t s)
{
    const Inputs *b = (const Inputs *)x;
    if (w->qtype == OC_QUANT_Q6_K) {
        /* The floating-point reduction tree must not change when a draft
         * is truncated or a single token is decoded without speculation. */
        if (w->rows < 1024) launch<Q6Tile,16>(w,b,out,tokens,s);
        else launch<Q6Tile,4>(w,b,out,tokens,s);
    } else if (w->rows < 1024 || w->rows >= 16384 || w->cols >= 16384) {
        launch<Q4Tile,16>(w,b,out,tokens,s);
    } else {
        launch<Q4Tile,8>(w,b,out,tokens,s);
    }
    return cudaGetLastError() == cudaSuccess;
}
