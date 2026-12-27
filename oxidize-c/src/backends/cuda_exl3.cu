/*
 * cuda_exl3.cu — custom CUDA kernels for EXL3 (mul1 codebook) trellis weights.
 *
 * Weight layout (from exllamav3 / the CPU reference in compute/exl3.c):
 *   trellis[kt][nt][16*b bytes] tiles, kt in [0, K/16), nt in [0, N/16),
 *   b = bits_twice (4 bpw -> b=8). Each 16x16 tile is a 256-weight QTIP
 *   trellis packed into a 128*b-bit ring. Codebook 2 ("mul1") is evaluated
 *   directly with a byte dot product and a fused binary16 multiply-add.
 *
 * Each warp decodes one 16x16 trellis tile straight into the register
 * layout consumed by tensor cores. Eight warps split the input features.
 */
#include "exl3_fragments.cuh"
#include "muse_mma.cuh"
#include <cuda/atomic>
#include <stdlib.h>
#include <string.h>

namespace {
/* The unsigned byte dot product is 0..1020. Binary16 bits 0x6400 + sum
 * represent 1024 + sum exactly. The fused half multiply-add performs the
 * same single rounding as the CPU codebook, without a per-device LUT. */
__device__ __forceinline__ unsigned mul1_pair(unsigned a, unsigned b)
{
    unsigned x = __dp4a(a * 0x83dcd12du, 0x01010101u, 0x6400u);
    unsigned y = __dp4a(b * 0x83dcd12du, 0x01010101u, 0x6400u);
    /* Keep the bits in one register. Unpacking the two halves here made
     * nvcc 13 split and recombine every pair before the HFMA2 on Hopper. */
    unsigned h;
    asm("fma.rn.f16x2 %0, %1, %2, %3;"
        : "=r"(h) : "r"(__byte_perm(x, y, 0x5410)), "r"(0x1eee1eeeu), "r"(0xc931c931u));
    return h;
}

/* In a verifier pass each lane needs four successive words, previously
 * scattered across K. Transpose once at upload. This permutation neither
 * expands the 4-bit data nor changes the order of the split-K sums. */
template<unsigned Bits>
static __global__ void pack_strips(const unsigned *src, uint4 *dst, unsigned strips)
{
    unsigned nt = blockIdx.x, strip = blockIdx.y, lane = threadIdx.x;
    constexpr unsigned words = 4 * Bits;
    const unsigned *p = src + ((strip * 32 + lane / 32) * gridDim.x + nt) * words;
    auto load = [&](unsigned k) {
        const unsigned *q = p + k * gridDim.x * words;
        if (Bits == 8) return q[lane % 32];
        /* Expand a draft lane's 28 bits to one word at upload. Its last
         * four bits are unused; the preceding lane supplies the history. */
        unsigned start = (lane % 32) * words, i = start / 32;
        return __funnelshift_l(q[(i + 1) % words], q[i], start & 31);
    };
    dst[(nt * strips + strip) * 256 + lane] =
        make_uint4(load(0), load(8), load(16), load(24));
}

/* The 5/6-bit draft projections have 40/48 bits per lane. Keep the
 * low words together for a single vector load, then the remaining
 * 8/16 bits per slice in the same strip. No padding or requantization. */
template<unsigned Bits>
static __global__ void pack_wide(const unsigned *src, unsigned *dst, unsigned strips)
{
    constexpr unsigned words = 8 * Bits, extra = words - 32;
    unsigned i = threadIdx.x, bit = (i % 32) * words;
    unsigned strip = blockIdx.x * strips + blockIdx.y;
    const unsigned *p = src + ((blockIdx.y * 32 + i / 32) * gridDim.x + blockIdx.x) * words;
    unsigned *block = dst + strip * 32 * words;
    uint4 low;
    unsigned high[4];
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned *w = p + j * 8 * gridDim.x * words;
        unsigned k = (bit + extra) / 32;
        reinterpret_cast<unsigned *>(&low)[j] =
            __funnelshift_l(w[(k + 1) % words], w[k], (bit + extra) & 31);
        high[j] = __funnelshift_l(w[bit / 32 + 1], w[bit / 32], bit & 31) >> (32 - extra);
    }
    reinterpret_cast<uint4 *>(block)[i] = low;
    unsigned *tail = block + 4 * 256;
    if (Bits == 5)
        tail[i] = high[0] | high[1] << 8 | high[2] << 16 | high[3] << 24;
    else
        reinterpret_cast<uint2 *>(tail)[i] = make_uint2(
            high[0] | high[1] << 16, high[2] | high[3] << 16);
}

static __device__ __forceinline__ uint4 decode_wide(unsigned word, uint2 high,
                                                     unsigned j, unsigned lane, unsigned bits)
{
    unsigned ext = bits == 5 ? (high.x >> (8 * j)) & 255
                             : ((j < 2 ? high.x : high.y) >> (16 * (j & 1))) & 65535;
    unsigned prev = __shfl_sync(~0u, word, (lane + 31) & 31);
    unsigned prefix = (prev << (8 * bits - 32)) | ext;
    unsigned idx[8];
    #pragma unroll
    for (unsigned t = 0; t < 8; ++t) {
        unsigned shift = (7 - t) * bits;
        idx[t] = (shift >= 32 ? prefix >> (shift - 32)
                              : __funnelshift_r(word, prefix, shift)) & 65535;
    }
    return make_uint4(mul1_pair(idx[0], idx[1]), mul1_pair(idx[4], idx[5]),
                      mul1_pair(idx[2], idx[3]), mul1_pair(idx[6], idx[7]));
}

static __device__ __forceinline__ uint2 strip_tail(const unsigned *block, unsigned i,
                                                   unsigned bits)
{
    const unsigned *tail = block + 4 * 256;
    return bits == 5 ? make_uint2(tail[i], 0) : reinterpret_cast<const uint2 *>(tail)[i];
}

/* Each lane reads the preceding 16 bits and its eight weights (4*b
 * bits), spanning at most three 32-bit words, wrapping within this tile. */
template<bool FourBit>
struct Trellis {
    static constexpr bool four_bit = FourBit;
    const unsigned *packed;
    unsigned ntiles, bits, strips = 0;

    __device__ static __forceinline__ uint4 decode(unsigned b, unsigned lane)
    {
        unsigned a = __shfl_sync(~0u, b, (lane + 31) & 31);
        if (!FourBit) {
            unsigned idx[8];
            #pragma unroll
            for (unsigned t = 0; t < 8; t++)
                idx[t] = __funnelshift_l(b, a >> 4, ((t + 1) * 7) / 2) & 65535u;
            return make_uint4(mul1_pair(idx[0], idx[1]), mul1_pair(idx[4], idx[5]),
                              mul1_pair(idx[2], idx[3]), mul1_pair(idx[6], idx[7]));
        }
        /* Windows 0, 2 and 4 share one byte-aligned view across the lane
         * boundary, just as 3, 5 and 7 already do in b. */
        unsigned z = __funnelshift_r(b, a, 12);
        return make_uint4(mul1_pair(z >> 16, __funnelshift_r(b, a, 24) & 65535u),
                          mul1_pair(z & 65535u, __byte_perm(b, 0, 0x4421)),
                          mul1_pair(__byte_perm(z, 0, 0x4421), b >> 16),
                          mul1_pair((b >> 4) & 65535u, b & 65535u));
    }

    __device__ __forceinline__ uint4 operator()(unsigned kt, unsigned nt, unsigned lane) const
    {
        if (!FourBit && strips && bits > 8) {
            const unsigned *block = packed + (nt * strips + kt / 32) * 128 * bits;
            unsigned i = kt % 8 * 32 + lane, j = kt / 8 % 4;
            return decode_wide(block[4 * i + j], strip_tail(block, i, bits / 2),
                               j, lane, bits / 2);
        }
        if (FourBit || strips) {
            unsigned word = strips
                ? (((nt * strips + kt / 32) * 8 + kt % 8) * 32 + lane) * 4 + kt / 8 % 4
                : (kt * ntiles + nt) * 32 + lane;
            return decode(packed[word], lane);
        }
        const unsigned words = bits * 4;
        const unsigned *p = packed + (kt * ntiles + nt) * words;
        const unsigned end = lane * words;
        const unsigned start = end + (end < 16 ? words * 32 : 0) - 16;
        const unsigned i = start >> 5, shift = start & 31;
        const unsigned j = i + 1 == words ? 0 : i + 1;
        const unsigned k = j + 1 == words ? 0 : j + 1;
        unsigned a = p[i], b = p[j], c = p[k];
        unsigned u = __funnelshift_l(b, a, shift);
        unsigned v = __funnelshift_l(c, b, shift);
        unsigned w = c << shift;
        unsigned idx[8];
        #pragma unroll
        for (unsigned t = 0; t < 8; ++t) {
            unsigned s = ((t + 1) * bits) >> 1;
            unsigned value = s < 32 ? __funnelshift_l(v, u, s)
                                    : __funnelshift_l(w, v, s);
            idx[t] = (s == 64 ? w : value) >> 16;
        }
        return make_uint4(mul1_pair(idx[0], idx[1]), mul1_pair(idx[4], idx[5]),
                          mul1_pair(idx[2], idx[3]), mul1_pair(idx[6], idx[7]));
    }
};
} // namespace

/* One warp owns 128 features. Lane bits hold feature bits 1,2,4,5,6;
 * bits 0 and 3 stay in registers, already paired for the MMA B operand. */
static __device__ __forceinline__ void butterfly(float &a, float &b)
{
    float t = a;
    a = t + b;
    b = t - b;
}

static __device__ __forceinline__ void transform(float (&v)[4], unsigned lane,
                                                  const __half *input_scale = nullptr)
{
    #pragma unroll
    for (unsigned j = 0; j < 4; j += 2) {
        if (input_scale) {
            /* Keep the same contracted first butterfly as the standalone
             * A16 input transform, even when its producer is inlined. */
            float even = v[j], s = __half2float(input_scale[j * 4]);
            float odd = __fmul_rn(v[j + 1], __half2float(input_scale[j * 4 + 1]));
            v[j] = __fmaf_rn(even, s, odd);
            v[j + 1] = __fmaf_rn(even, s, -odd);
        } else {
            butterfly(v[j], v[j + 1]);
        }
    }
    #pragma unroll
    for (unsigned s = 1; s < 32; s <<= 1) {
        if (s == 4) {
            butterfly(v[0], v[2]);
            butterfly(v[1], v[3]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float other = __shfl_xor_sync(~0u, v[j], s);
            v[j] = (lane & s) ? other - v[j] : v[j] + other;
        }
    }
    #pragma unroll
    for (float &x : v) x *= 0.08838834764831844055f;
}

static __device__ __forceinline__ uint2 compact(const float (&v)[4])
{
    return make_uint2(muse_mma::pack(make_float2(v[0], v[1])),
                      muse_mma::pack(make_float2(v[2], v[3])));
}

/* In a 16-row tile, pair rows r and r+8 for one 128-bit load per
 * lane. A tile still occupies 64 uint2s in each 16-feature slice. */
static __device__ __forceinline__ unsigned paired_index(unsigned row, unsigned lane)
{
    return (row / 16) * 64 + (row & 7) * 8 + (lane & 3) * 2 + ((row >> 3) & 1);
}

template<bool Input, bool Compact = false, bool Paired = false>
__global__ void hadamard(const float *in, size_t stride, const __half *scale,
                         unsigned rows, void *fragments, float *out)
{
    unsigned lane = threadIdx.x, row = blockIdx.y;
    unsigned tile = blockIdx.x * 8 + lane / 4;
    unsigned k = tile * 16 + 2 * (lane & 3);
    unsigned idx = tile * gridDim.y * 4 + (Paired ? paired_index(row, lane) : row * 4 + (lane & 3));
    if (row >= rows) {
        if (Compact) static_cast<uint2 *>(fragments)[idx] = make_uint2(0, 0);
        else if (Input) static_cast<uint4 *>(fragments)[idx] = make_uint4(0, 0, 0, 0);
        return;
    }
    float v[4];
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        unsigned col = k + (j & 1) + (j / 2) * 8;
        v[j] = in[row * stride + col];
        if (Input && !Compact) v[j] *= __half2float(scale[col]);
    }
    transform(v, lane, Compact ? scale + k : nullptr);
    if (Compact) static_cast<uint2 *>(fragments)[idx] = compact(v);
    else if (Input)
        static_cast<uint4 *>(fragments)[idx] =
            muse_mma::activation(make_float2(v[0], v[1]), make_float2(v[2], v[3]));
    else {
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            unsigned col = k + (j & 1) + (j / 2) * 8;
            out[row * stride + col] = v[j] * __half2float(scale[col]);
        }
    }
}

/* Fetch a normalized row just once, including when it lives on the peer.
 * Consecutive float4 reads fill PCIe packets; the warp then redistributes
 * features into MMA order. Gate and up have independent input scales. */
static __global__ void prepare_pair(const float *in, const __half *gate, const __half *up,
                                    unsigned width, uint2 *fragments)
{
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned row = blockIdx.y * 4 + warp, base = blockIdx.x * 128;
    __shared__ float4 tile[4][32];
    tile[warp][lane] = reinterpret_cast<const float4 *>(in + row * width + base)[lane];
    __syncwarp();
    unsigned col = lane / 4 * 16 + (lane & 3) * 2;
    const float *x = reinterpret_cast<const float *>(tile[warp]) + col;
    float a[4] = {x[0], x[1], x[8], x[9]};
    float b[4] = {a[0], a[1], a[2], a[3]};
    transform(a, lane, gate + base + col);
    transform(b, lane, up + base + col);
    unsigned i = (blockIdx.x * 8 + lane / 4) * 64 + paired_index(row, lane);
    fragments[i] = compact(a);
    fragments[4 * width + i] = compact(b);
}

struct Expansion {
    const unsigned *up;
    float *gate_out, *up_out;
    const __half *gate_scale, *up_scale, *down_scale;
    uint4 *local, *peer;
    unsigned *arrivals;
};

/* The two inverse transforms, SwiGLU and down transform all operate on
 * the same 128 features. Stage their 16 rows for contiguous peer stores. */
static __device__ void finish_expansion(Expansion e, unsigned group, unsigned width, uint4 *tile)
{
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned k = group * 128 + (lane / 4) * 16 + 2 * (lane & 3);
    #pragma unroll 1
    for (unsigned row = warp; row < 16; row += 8) {
        float a[4], b[4];
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            unsigned i = row * width + k + (j & 1) + (j / 2) * 8;
            a[j] = __ldcg(e.gate_out + i);
            b[j] = __ldcg(e.up_out + i);
        }
        transform(a, lane);
        transform(b, lane);
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            unsigned col = k + (j & 1) + (j / 2) * 8;
            float g = __fmul_rn(a[j], __half2float(e.gate_scale[col]));
            float u = __fmul_rn(b[j], __half2float(e.up_scale[col]));
            a[j] = __fmul_rn(g / (1.0f + expf(-g)), u);
        }
        transform(a, lane, e.down_scale + k);
        reinterpret_cast<uint2 *>(tile)[lane / 4 * 64 + paired_index(row, lane)] = compact(a);
    }
    __syncthreads();
    unsigned i = group * 256 + threadIdx.x;
    e.local[i] = e.peer[i] = tile[threadIdx.x];
}

static __global__ void expand_fragments(Expansion e, unsigned width)
{
    __shared__ uint4 tile[256];
    finish_expansion(e, blockIdx.x, width, tile);
}

/* One CTA handles up to 64 positions x 64 features. Reuse each trellis
 * decode across all token groups, and each activation across adjacent
 * output tiles. Reduce in batches of eight fragments to bound shared memory.
 * Never change the K partition or its summation order with the tile width. */
template<unsigned Groups, unsigned Tiles, bool FourBit, bool Strip = false, bool Pair = false,
         unsigned Wide = 0, unsigned FixedK = 0>
static __global__ void __launch_bounds__(256, Pair || Wide ? 3 : Strip ? 4 : 1)
project_a16(Trellis<FourBit> w, const uint2 *__restrict__ in,
            float *out, unsigned rows, unsigned K, size_t stride, Expansion pair = {})
{
    static_assert(!Pair || (Strip && Groups == 2 && Tiles == 1));
    if (FixedK) K = FixedK;
    if (Pair && (blockIdx.x & 1)) {
        w.packed = pair.up;
        in += 4 * K;
        out = pair.up_out;
    }
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned nt = Pair ? blockIdx.x / 2 : blockIdx.x * Tiles, g0 = blockIdx.y * Groups;
    float4 acc[Groups][Tiles] = {};
    /* For an aligned verification tile, expose four complete 128-column
     * slices to the scheduler without a remainder loop or a runtime pitch.
     * Each warp still accumulates kt = warp, warp + 8, ... in that order. */
    constexpr unsigned steps = Strip ? 4 : 1;
    unsigned pitch = Strip ? Groups : gridDim.y * Groups;
    /* Auren's expansion and contraction use 13 and 39 strips. Grouping
     * by 13 gives ptxas independent loads without an odd tail. */
    #pragma unroll (FixedK ? 13 : FourBit && Groups <= 2 && Tiles == 1 && !Pair ? (Strip ? 2 : 4) : 1)
    for (unsigned strip = 0; strip < K / (128 * steps); ++strip) {
        uint4 words;
        uint2 high;
        if (Strip) {
            static_assert(!Strip || Tiles == 1);
            const unsigned *block = w.packed + (nt * (K / 512) + strip) * 256 * (Wide ? Wide : 4);
            /* The strips stream once; keep the reusable activations in L1. */
            const uint4 *src = reinterpret_cast<const uint4 *>(block) + threadIdx.x;
            words = FixedK ? __ldcs(src) : __ldcg(src);
            if (Wide) high = strip_tail(block, threadIdx.x, Wide);
        }
        #pragma unroll
        for (unsigned s = 0; s < steps; ++s) {
            unsigned kt = (strip * steps + s) * 8 + warp;
            uint4 a[Tiles];
            if (Strip) {
                unsigned word = s == 0 ? words.x : s == 1 ? words.y : s == 2 ? words.z : words.w;
                a[0] = Wide ? decode_wide(word, high, s, lane, Wide) : w.decode(word, lane);
            } else {
                #pragma unroll
                for (unsigned t = 0; t < Tiles; ++t) a[t] = w(kt, nt + t, lane);
            }
            unsigned base = kt * pitch + (Strip ? 0 : g0);
            if (Groups == 2) {
                unsigned i = Strip ? (strip * steps + s) * 256 + threadIdx.x : base * 16 + lane;
                uint4 b = reinterpret_cast<const uint4 *>(in)[i];
                #pragma unroll
                for (unsigned t = 0; t < Tiles; ++t) {
                    muse_mma::mma(acc[0][t], a[t], b.x, b.y);
                    muse_mma::mma(acc[1][t], a[t], b.z, b.w);
                }
            } else {
                #pragma unroll
                for (unsigned g = 0; g < Groups; ++g) {
                    uint2 b = in[(base + g) * 32 + lane];
                    #pragma unroll
                    for (unsigned t = 0; t < Tiles; ++t)
                        muse_mma::mma(acc[g][t], a[t], b.x, b.y);
                }
            }
        }
    }

    constexpr unsigned count = Groups * Tiles;
    __shared__ float4 sums[count < 8 ? count : 8][8][32];
    #pragma unroll
    for (unsigned j = 0; j < count; j += 8) {
        if (j) __syncthreads();
        #pragma unroll
        for (unsigned i = 0; i < 8 && j + i < count; ++i)
            sums[i][warp][lane] = acc[(j+i)/Tiles][(j+i)%Tiles];
        __syncthreads();
        if (j + warp >= count) continue;
        float4 s = sums[warp][0][lane];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            float4 b = sums[warp][i][lane];
            s.x += b.x; s.y += b.y; s.z += b.z; s.w += b.w;
        }
        unsigned m = (g0 + (j + warp) / Tiles) * 8 + (lane & 3) * 2;
        if (m >= rows) continue;
        float *dst = out + m * stride + (nt + (j + warp) % Tiles) * 16 + lane / 4;
        dst[0] = s.x; dst[8] = s.z;
        if (m + 1 < rows) { dst[stride] = s.y; dst[stride + 8] = s.w; }
    }
    if (Pair) {
        /* Eight gate and eight up CTAs produce one transform block. The
         * last arrival acquires all 16 writes and sends the completed tile
         * while other CTAs keep projecting. No spinning or counter reset:
         * every launch advances each counter by 16, even across wrap. */
        __syncthreads();
        __shared__ int last;
        unsigned group = nt / 8;
        if (!threadIdx.x) {
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> count(pair.arrivals[group]);
            last = (count.fetch_add(1, cuda::memory_order_acq_rel) & 15) == 15;
        }
        __syncthreads();
        if (last) finish_expansion(pair, group, stride, reinterpret_cast<uint4 *>(sums));
    }
}

template<unsigned Groups, unsigned Tiles, bool Finish = true>
static void project_ready(const OcCudaExl3Mat *w, float *y, size_t ys, unsigned rows,
                          const void *scratch, cudaStream_t stream)
{
    unsigned K = w->input_dim, N = w->output_dim;
    constexpr unsigned tile = Groups * 8;
    unsigned batches = (rows + tile - 1) / tile;
    dim3 grid(N / (16 * Tiles), batches);
    const unsigned *packed = (const unsigned *)w->trellis;
    if (w->strips && batches == 1 && Groups <= 2 && Tiles == 1) {
        if (w->bits_twice == 8) {
            auto weight = Trellis<true>{packed, N / 16, 8, w->strips};
            auto *input = (const uint2 *)scratch;
            if (Groups == 2 && K == 6656)
                project_a16<2, 1, true, true, false, 0, 6656><<<grid, 256, 0, stream>>>(
                    weight, input, y, rows, K, ys);
            else if (Groups == 2 && K == 19968)
                project_a16<2, 1, true, true, false, 0, 19968><<<grid, 256, 0, stream>>>(
                    weight, input, y, rows, K, ys);
            else
                project_a16<Groups, 1, true, true><<<grid, 256, 0, stream>>>(
                    weight, input, y, rows, K, ys);
        } else if (w->bits_twice == 7)
            project_a16<Groups, 1, false, true><<<grid, 256, 0, stream>>>(
                Trellis<false>{packed, N / 16, 7, w->strips}, (const uint2 *)scratch, y, rows, K, ys);
        else if (w->bits_twice == 10)
            project_a16<Groups, 1, false, true, false, 5><<<grid, 256, 0, stream>>>(
                Trellis<false>{packed, N / 16, 10, w->strips}, (const uint2 *)scratch, y, rows, K, ys);
        else
            project_a16<Groups, 1, false, true, false, 6><<<grid, 256, 0, stream>>>(
                Trellis<false>{packed, N / 16, 12, w->strips}, (const uint2 *)scratch, y, rows, K, ys);
    } else if (w->bits_twice == 8)
        project_a16<Groups, Tiles><<<grid, 256, 0, stream>>>(Trellis<true>{packed, N / 16, 8, w->strips},
                                                 (const uint2 *)scratch, y, rows, K, ys);
    else
        project_a16<Groups, Tiles><<<grid, 256, 0, stream>>>(Trellis<false>{packed, N / 16, w->bits_twice, w->strips},
                                                 (const uint2 *)scratch, y, rows, K, ys);
    if (Finish)
        hadamard<false><<<dim3(N / 128, rows), 32, 0, stream>>>(
            y, ys, (const __half *)w->svh_h, rows, nullptr, y);
}

template<unsigned Groups, unsigned Tiles, bool Finish = true>
static void project_half(const OcCudaExl3Mat *w, const float *x, size_t xs,
                         float *y, size_t ys, unsigned rows, void *scratch,
                         cudaStream_t stream)
{
    constexpr unsigned tile = Groups * 8;
    unsigned padded = (rows + tile - 1) / tile * tile;
    hadamard<true, true, Groups == 2><<<dim3(w->input_dim / 128, padded), 32, 0, stream>>>(
        x, xs, (const __half *)w->suh_h, rows, scratch, nullptr);
    project_ready<Groups, Tiles, Finish>(w, y, ys, rows, scratch, stream);
}

OcError exl3_fragments::expand(const OcCudaExl3Mat &gate, const OcCudaExl3Mat &up,
                               const __half *down_scale, const float *x, float *a, float *b,
                               __half *scratch, __half *local, __half *peer, unsigned *arrivals,
                               cudaStream_t stream)
{
    unsigned width = gate.output_dim, k = gate.input_dim;
    Expansion pair = {(const unsigned *)up.trellis, a, b, (const __half *)gate.svh_h,
                      (const __half *)up.svh_h, down_scale, (uint4 *)local, (uint4 *)peer, arrivals};
    uint2 *inputs = reinterpret_cast<uint2 *>(scratch);
    prepare_pair<<<dim3(k / 128, 4), 128, 0, stream>>>(
        x, (const __half *)gate.suh_h, (const __half *)up.suh_h, k, inputs);
    if (gate.strips && up.strips && gate.bits_twice <= 8 && gate.bits_twice == up.bits_twice) {
        auto launch = [&](auto weights) {
            project_a16<2, 1, decltype(weights)::four_bit, true, true>
                <<<width / 8, 256, 0, stream>>>(weights, inputs, a, 16, k, width, pair);
        };
        const unsigned *packed = (const unsigned *)gate.trellis;
        if (gate.bits_twice == 8) launch(Trellis<true>{packed, width / 16, 8, gate.strips});
        else launch(Trellis<false>{packed, width / 16, 7, gate.strips});
    } else {
        project_ready<2, 1, false>(&gate, a, width, 16, inputs, stream);
        project_ready<2, 1, false>(&up, b, width, 16, inputs + 4 * k, stream);
        expand_fragments<<<width / 128, 256, 0, stream>>>(pair, width);
    }
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

/* The two sides of the attention gate use the same transform. Send
 * four rows together for contiguous peer writes; for the local O input,
 * apply the sigmoid before the transform instead of materializing it. */
template<bool Send>
static __global__ void attention_input(const float *in, const float *gate, const __half *scale,
                                       unsigned width, uint2 *out)
{
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned row = Send ? blockIdx.y * 2 + warp / 2 + (warp & 1) * 8 : blockIdx.y;
    unsigned tile = blockIdx.x * 8 + lane / 4, k = tile * 16 + 2 * (lane & 3);
    float v[4];
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        unsigned i = row * width + k + (j & 1) + (j / 2) * 8;
        v[j] = in[i];
        if (!Send) v[j] = __fmul_rn(v[j], 1.0f / (1.0f + expf(-gate[i])));
    }
    transform(v, lane, scale + k);
    if (Send) {
        __shared__ uint2 words[8][4][4];
        unsigned i = paired_index(row, lane) % 16;
        words[lane / 4][i / 4][i % 4] = compact(v);
        __syncthreads();
        unsigned slice = threadIdx.x / 16, word = threadIdx.x % 16;
        out[(blockIdx.x * 8 + slice) * 64 + blockIdx.y * 16 + word] =
            words[slice][word / 4][word % 4];
    } else {
        out[tile * 64 + paired_index(row, lane)] = compact(v);
    }
}

OcError exl3_fragments::prepare(const float *input, const __half *scale, unsigned width,
                                __half *fragments, cudaStream_t stream)
{
    attention_input<true><<<dim3(width / 128, 4), 128, 0, stream>>>(
        input, nullptr, scale, width, (uint2 *)fragments);
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

OcError exl3_fragments::project_attention(const OcCudaExl3Mat &w, const float *input,
                                          const float *gate, float *out, __half *scratch,
                                          cudaStream_t stream)
{
    attention_input<false><<<dim3(w.input_dim / 128, 16), 32, 0, stream>>>(
        input, gate, (const __half *)w.suh_h, w.input_dim, (uint2 *)scratch);
    project_ready<2, 1>(&w, out, w.output_dim, 16, scratch, stream);
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

/* Inverse transform directly into the owning GPU's output columns.
 * Contiguous float4 stores avoid a separate peer scatter per FFN. */
static __global__ void return_columns(const float *src, const __half *scale, unsigned width,
                                      float *dst, unsigned stride)
{
    unsigned lane = threadIdx.x, col = lane / 4 * 16 + 2 * (lane & 3);
    unsigned base = blockIdx.y * width + blockIdx.x * 128;
    __shared__ float4 row[32];
    float v[4];
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j)
        v[j] = src[base + col + (j & 1) + (j / 2) * 8];
    transform(v, lane);
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        unsigned k = col + (j & 1) + (j / 2) * 8;
        reinterpret_cast<float *>(row)[k] = v[j] * __half2float(scale[blockIdx.x * 128 + k]);
    }
    __syncwarp();
    reinterpret_cast<float4 *>(dst + blockIdx.y * stride + blockIdx.x * 128)[lane] = row[lane];
}

OcError exl3_fragments::project_peer(const OcCudaExl3Mat &w, const __half *fragments, float *tmp,
                                     float *peer, unsigned stride, cudaStream_t stream)
{
    project_ready<2, 1, false>(&w, tmp, w.output_dim, 16, fragments, stream);
    return_columns<<<dim3(w.output_dim / 128, 16), 32, 0, stream>>>(
        tmp, (const __half *)w.svh_h, w.output_dim, peer, stride);
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

OcError exl3_fragments::project(const OcCudaExl3Mat &w, const __half *fragments,
                                float *out, unsigned stride, cudaStream_t stream)
{
    project_ready<2, 1>(&w, out, stride, 16, fragments, stream);
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

OcError oc_cuda_exl3_gemm_a16(const OcCudaExl3Mat *w, const float *in,
                               size_t xs, float *out, size_t ys,
                               unsigned rows, void *scratch, void *stream_v)
{
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (!w || !w->trellis || !w->suh_h || !w->svh_h || !in || !out ||
        !rows || rows > 256 || !scratch || xs < w->input_dim || ys < w->output_dim ||
        !w->input_dim || !w->output_dim || w->input_dim % 128 || w->output_dim % 128)
        return OC_ERR_INVALID_ARG;
    unsigned b = w->bits_twice;
    if (w->codebook != 2 || b < 2 || b > 16 || ((b & 1u) && b > 7)) return OC_ERR_QUANT;
    /* A caller may supply a uint2-aligned slice of a larger arena. */
    if (rows <= 8 || (reinterpret_cast<uintptr_t>(scratch) & 8))
        project_half<1,1>(w, in, xs, out, ys, rows, scratch, stream);
    else if (rows <= 16 || w->output_dim <= 512)
        project_half<2,1>(w, in, xs, out, ys, rows, scratch, stream);
    else if (rows <= 32) project_half<4,1>(w, in, xs, out, ys, rows, scratch, stream);
    else project_half<8,4>(w, in, xs, out, ys, rows, scratch, stream);
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

/* ─── public API ───────────────────────────────────────────────────────── */

OcError oc_cuda_exl3_gemm_multi(const OcCudaExl3Mat *w,
                                const float *d_in, size_t in_stride,
                                float *d_out, size_t out_stride,
                                size_t M, void *stream_v,
                                float *d_in_scratch)
{
    if (!w || !d_in || !d_out || M == 0 || !d_in_scratch)
        return OC_ERR_INVALID_ARG;
    if (!w->trellis || !w->suh_h || !w->svh_h) return OC_ERR_INVALID_ARG;
    if (w->codebook != 2) return OC_ERR_QUANT;
    cudaStream_t stream = (cudaStream_t)stream_v;
    const size_t K = w->input_dim, N = w->output_dim;
    if (!K || !N || K % 128 || N % 128 || in_stride < K || out_stride < N)
        return OC_ERR_INVALID_ARG;
    const unsigned b = w->bits_twice;
    if (b < 2 || b > 16 || ((b & 1u) && b > 7)) return OC_ERR_QUANT;
    const unsigned *packed = (const unsigned *)w->trellis;
    uint4 *fragments = reinterpret_cast<uint4 *>(d_in_scratch);
    for (size_t m0 = 0; m0 < M; m0 += 16) {
        size_t m = (M - m0) < 16 ? (M - m0) : 16;
        dim3 g_in((unsigned)(K / 128), m <= 8 ? 8 : 16);
        hadamard<true><<<g_in, 32, 0, stream>>>(
            d_in + m0 * in_stride, in_stride, (const __half *)w->suh_h,
            m, fragments, nullptr);
        float *out = d_out + m0 * out_stride;
        if (b == 8)
            muse_mma::run(Trellis<true>{packed, (unsigned)(N / 16), b, w->strips},
                          out, out_stride, m, N, K, fragments, stream);
        else
            muse_mma::run(Trellis<false>{packed, (unsigned)(N / 16), b, w->strips},
                          out, out_stride, m, N, K, fragments, stream);
        dim3 g_out((unsigned)(N / 128), (unsigned)m);
        hadamard<false><<<g_out, 32, 0, stream>>>(
            out, out_stride, (const __half *)w->svh_h, m, nullptr, out);
    }
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}

OcError oc_cuda_exl3_upload(const OcExl3Matrix *m, OcCudaExl3Mat *out)
{
    if (!m || !out) return OC_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    if (oc_exl3_validate(m) != OC_OK) return OC_ERR_FORMAT;
    if (m->codebook != 2 || m->in_block_perm || m->out_block_perm ||
        m->packed_kt_stride || m->packed_nt_base || m->bias)
        return OC_ERR_QUANT;
    const size_t bytes = m->packed_size;
    void *tr = NULL, *su = NULL, *sv = NULL;
    if (cudaMalloc(&tr, bytes) != cudaSuccess) return OC_ERR_BACKEND;
    if (cudaMemcpy(tr, m->packed, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(tr); return OC_ERR_BACKEND;
    }
    size_t nin = m->input_dim, nout = m->output_dim;
    unsigned b = m->bits_twice;
    if ((b == 7 || b == 8 || b == 10 || b == 12) && nin % 512 == 0) {
        uint4 *packed = nullptr;
        size_t size = b == 7 ? nin * nout / 2 : bytes;
        if (cudaMalloc(&packed, size) != cudaSuccess) { cudaFree(tr); return OC_ERR_OOM; }
        unsigned strips = nin / 512;
        dim3 grid(nout / 16, strips);
        if (b == 8) pack_strips<8><<<grid, 256>>>((const unsigned *)tr, packed, strips);
        else if (b == 7) pack_strips<7><<<grid, 256>>>((const unsigned *)tr, packed, strips);
        else if (b == 10) pack_wide<5><<<grid, 256>>>((const unsigned *)tr, (unsigned *)packed, strips);
        else pack_wide<6><<<grid, 256>>>((const unsigned *)tr, (unsigned *)packed, strips);
        cudaError_t rc = cudaGetLastError();
        cudaError_t done = cudaFree(tr);
        if (rc != cudaSuccess || done != cudaSuccess) { cudaFree(packed); return OC_ERR_BACKEND; }
        tr = packed;
        out->strips = strips;
    }
    __half *h_su = (__half *)malloc(nin * sizeof(__half));
    __half *h_sv = (__half *)malloc(nout * sizeof(__half));
    if (!h_su || !h_sv) { free(h_su); free(h_sv); cudaFree(tr); return OC_ERR_OOM; }
    for (size_t i = 0; i < nin; i++) h_su[i] = __float2half(m->suh[i]);
    for (size_t i = 0; i < nout; i++) h_sv[i] = __float2half(m->svh[i]);
    bool ok = cudaMalloc(&su, nin * sizeof(__half)) == cudaSuccess &&
              cudaMalloc(&sv, nout * sizeof(__half)) == cudaSuccess &&
              cudaMemcpy(su, h_su, nin * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(sv, h_sv, nout * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess;
    free(h_su); free(h_sv);
    if (!ok) { cudaFree(tr); if (su) cudaFree(su); if (sv) cudaFree(sv); return OC_ERR_BACKEND; }
    out->trellis = tr; out->suh_h = su; out->svh_h = sv;
    out->input_dim = nin; out->output_dim = nout;
    out->bits_twice = m->bits_twice; out->codebook = m->codebook;
    return OC_OK;
}

void oc_cuda_exl3_free(OcCudaExl3Mat *m)
{
    if (!m) return;
    if (m->trellis) cudaFree((void *)m->trellis);
    if (m->suh_h) cudaFree((void *)m->suh_h);
    if (m->svh_h) cudaFree((void *)m->svh_h);
    memset(m, 0, sizeof(*m));
}
