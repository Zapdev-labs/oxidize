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
#include "oxidize/cuda_exl3.h"
#include "muse_mma.cuh"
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
    __half2_raw h = __hfma2(muse_mma::unpack(__byte_perm(x, y, 0x5410)),
                            muse_mma::unpack(0x1eee1eeeu),
                            muse_mma::unpack(0xc931c931u));
    return (unsigned)h.x | ((unsigned)h.y << 16);
}

/* Each lane reads the preceding 16 bits and its eight weights (4*b
 * bits), spanning at most three 32-bit words, wrapping within this tile. */
template<bool FourBit>
struct Trellis {
    const unsigned *packed;
    unsigned ntiles, bits;

    __device__ __forceinline__ uint4 operator()(unsigned kt, unsigned nt, unsigned lane) const
    {
        if (FourBit) {
            /* Four bits per weight: exactly one word per lane. Only the
             * preceding word can contribute bits across the boundary. */
            unsigned b = packed[(kt * ntiles + nt) * 32 + lane];
            unsigned a = __shfl_sync(~0u, b, (lane + 31) & 31);
            unsigned i0 = __funnelshift_l(b, a, 4) & 65535u;
            unsigned i1 = __funnelshift_l(b, a, 8) & 65535u;
            unsigned i2 = __funnelshift_l(b, a, 12) & 65535u;
            return make_uint4(mul1_pair(i0, i1),
                              mul1_pair((b >> 12) & 65535u, __byte_perm(b, 0, 0x4421)),
                              mul1_pair(i2, b >> 16),
                              mul1_pair((b >> 4) & 65535u, b & 65535u));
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

template<bool Input, bool Compact = false>
__global__ void hadamard(const float *in, size_t stride, const __half *scale,
                         unsigned rows, void *fragments, float *out)
{
    unsigned lane = threadIdx.x, row = blockIdx.y;
    unsigned tile = blockIdx.x * 8 + lane / 4;
    unsigned k = tile * 16 + 2 * (lane & 3);
    unsigned idx = (tile * gridDim.y + row) * 4 + (lane & 3);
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
        if (Input) v[j] *= __half2float(scale[col]);
    }
    butterfly(v[0], v[1]);
    butterfly(v[2], v[3]);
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
    for (unsigned j = 0; j < 4; ++j) {
        v[j] *= 0.08838834764831844055f;
        if (!Input) {
            unsigned col = k + (j & 1) + (j / 2) * 8;
            out[row * stride + col] = v[j] * __half2float(scale[col]);
        }
    }
    if (Compact)
        static_cast<uint2 *>(fragments)[idx] = make_uint2(
            muse_mma::pack(make_float2(v[0], v[1])), muse_mma::pack(make_float2(v[2], v[3])));
    else if (Input)
        static_cast<uint4 *>(fragments)[idx] =
            muse_mma::activation(make_float2(v[0], v[1]), make_float2(v[2], v[3]));
}

/* One CTA handles up to 64 positions x 64 features. Reuse each trellis
 * decode across all token groups, and each activation across adjacent
 * output tiles. Reduce in batches of eight fragments to bound shared memory.
 * Never change the K partition or its summation order with the tile width. */
template<unsigned Groups, unsigned Tiles, bool FourBit, bool Strip = false>
static __global__ void __launch_bounds__(256, Strip ? 5 : 1)
project_a16(Trellis<FourBit> w, const uint2 *__restrict__ in,
            float *out, unsigned rows, unsigned K, size_t stride)
{
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned nt = blockIdx.x * Tiles, g0 = blockIdx.y * Groups;
    float4 acc[Groups][Tiles] = {};
    /* For an aligned verification tile, expose four complete 128-column
     * slices to the scheduler without a remainder loop or a runtime pitch.
     * Each warp still accumulates kt = warp, warp + 8, ... in that order. */
    constexpr unsigned steps = Strip ? 4 : 1;
    unsigned pitch = Strip ? Groups : gridDim.y * Groups;
    #pragma unroll (!Strip && FourBit && Groups <= 2 && Tiles == 1 ? 4 : 1)
    for (unsigned strip = 0; strip < K / (128 * steps); ++strip) {
        #pragma unroll
        for (unsigned s = 0; s < steps; ++s) {
            unsigned kt = (strip * steps + s) * 8 + warp;
            uint4 a[Tiles];
            #pragma unroll
            for (unsigned t = 0; t < Tiles; ++t) a[t] = w(kt, nt + t, lane);
            #pragma unroll
            for (unsigned g = 0; g < Groups; ++g) {
                uint2 b = in[(kt * pitch + (Strip ? 0 : g0) + g) * 32 + lane];
                #pragma unroll
                for (unsigned t = 0; t < Tiles; ++t)
                    muse_mma::mma(acc[g][t], a[t], b.x, b.y);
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
}

template<unsigned Groups, unsigned Tiles>
static void project_half(const OcCudaExl3Mat *w, const float *x, size_t xs,
                         float *y, size_t ys, unsigned rows, void *scratch,
                         cudaStream_t stream)
{
    unsigned K = w->input_dim, N = w->output_dim;
    constexpr unsigned tile = Groups * 8;
    unsigned batches = (rows + tile - 1) / tile;
    hadamard<true, true><<<dim3(K / 128, batches * tile), 32, 0, stream>>>(
        x, xs, (const __half *)w->suh_h, rows, scratch, nullptr);
    dim3 grid(N / (16 * Tiles), batches);
    const unsigned *packed = (const unsigned *)w->trellis;
    if (Groups == 2 && Tiles == 1 && w->bits_twice == 8 && K % 512 == 0 && batches == 1)
        project_a16<2, 1, true, true><<<grid, 256, 0, stream>>>(
            Trellis<true>{packed, N / 16, 8}, (const uint2 *)scratch, y, rows, K, ys);
    else if (w->bits_twice == 8)
        project_a16<Groups, Tiles><<<grid, 256, 0, stream>>>(Trellis<true>{packed, N / 16, 8},
                                                 (const uint2 *)scratch, y, rows, K, ys);
    else
        project_a16<Groups, Tiles><<<grid, 256, 0, stream>>>(Trellis<false>{packed, N / 16, w->bits_twice},
                                                 (const uint2 *)scratch, y, rows, K, ys);
    hadamard<false><<<dim3(N / 128, rows), 32, 0, stream>>>(
        y, ys, (const __half *)w->svh_h, rows, nullptr, y);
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
    if (rows <= 8) project_half<1,1>(w, in, xs, out, ys, rows, scratch, stream);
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
            muse_mma::run(Trellis<true>{packed, (unsigned)(N / 16), b},
                          out, out_stride, m, N, K, fragments, stream);
        else
            muse_mma::run(Trellis<false>{packed, (unsigned)(N / 16), b},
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
