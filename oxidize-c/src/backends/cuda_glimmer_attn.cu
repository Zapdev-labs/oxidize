/* Muse Glimmer SM80 attention. A warp treats the 16 query heads sharing
 * one KV head as the M dimension of a tensor-core GEMM. Four adjacent
 * tokens reuse each staged KV tile during prefill. Verification also
 * shares fully committed history, never the branch-specific suffix.
 *
 * FP32 online softmax and partial reduction, FP16 operands for QK and PV.
 * No score matrix or KV replication. The caller checks geometry and SM. */
#include "cuda_glimmer_attn.h"
#include "cuda_dflash2.h"
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

namespace
{
constexpr unsigned D = 128, KV = 2, H = 32, G = 16, T = 32, MaxSplit = 128;
constexpr float kLogScale = 0.1275174308245987f; // log2(e) / sqrt(128)
struct alignas(16) Partial {
    float v[D];
    float m, l;
};
__device__ __forceinline__ unsigned halves(float a, float b)
{
    const __half2_raw r = __floats2half2_rn(a, b);
    return r.x | (unsigned(r.y) << 16);
}
// XOR the 16-byte sector with the row to avoid ldmatrix bank conflicts.
__device__ __forceinline__ unsigned sm(unsigned row, unsigned d)
{
    return row * D + ((d >> 3) ^ (row & 7)) * 8;
}
// K: [N,K], V: [K,N]. Return two adjacent 8-column B fragments.
template <bool Transpose>
__device__ __forceinline__ uint4 load16(const __half *p, unsigned row, unsigned dim, unsigned lane)
{
    uint4 v = {};
#if __CUDA_ARCH__ >= 800
    const unsigned x = row + (lane & 7) + (Transpose ? (lane & 8) : ((lane & 16) >> 1));
    const unsigned y = dim + (Transpose ? ((lane & 16) >> 1) : (lane & 8));
    const unsigned a = __cvta_generic_to_shared(p + sm(x, y));
    if constexpr (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(a));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(a));
#endif
    return v;
}
__device__ __forceinline__ void mul(float4 &c, uint4 a, unsigned x, unsigned y)
{
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x), "r"(y));
#endif
}
__device__ __forceinline__ float max4(float f)
{
    f = fmaxf(f, __shfl_xor_sync(~0u, f, 1));
    return fmaxf(f, __shfl_xor_sync(~0u, f, 2));
}
__device__ __forceinline__ float sum4(float f)
{
    f += __shfl_xor_sync(~0u, f, 1);
    return f + __shfl_xor_sync(~0u, f, 2);
}
__device__ __forceinline__ unsigned lower(unsigned end, unsigned window)
{
    return window && end > window ? end - window : 0;
}

__host__ __device__ inline unsigned split_size(unsigned span)
{
    return max(256u, ((span + T * MaxSplit - 1) / (T * MaxSplit)) * T);
}

template <unsigned W, bool Branch = false, bool Overlap = false>
__global__ void block_attn(const float2 *__restrict__ q, const __half *__restrict__ k,
                           const __half *__restrict__ v, float *out, Partial *partials, unsigned n,
                           unsigned pos, const unsigned *d_pos, unsigned win,
                           unsigned mask, const OcDraftTree *tree,
                           unsigned splits, unsigned split0 = 0)
{
    constexpr unsigned Buffers = Overlap ? 2 : 1;
    __shared__ __align__(16) __half keys[Buffers][T * D], vals[Buffers][T * D];
    const unsigned kv = blockIdx.z, b = blockIdx.y * W, warp = threadIdx.x / 32,
                   lane = threadIdx.x & 31;
    const unsigned h = kv * G + lane / 4, j = 2 * (lane & 3), t = min(n - 1, b + warp);
    const unsigned p = Branch ? pos + tree->depth[t] : (d_pos ? d_pos[t] : pos + t);
    const unsigned end = p + 1, start = lower(end, win);
    // Cover the union of the warps' key ranges, then mask per token.
    const unsigned last = min(b + W, n) - 1;
    const unsigned firstkey = W == 1 ? start : lower(pos + b + 1, win);
    const unsigned endkey = W == 1 ? end : pos + last + 1;
    // Graph replay always launches MaxSplit CTAs. Use the same boundaries
    // in verification so a token's rounding is independent of draft length.
    const unsigned split = split0 + blockIdx.x;
    const unsigned span = endkey - firstkey;
    const unsigned sz = splits == 1 ? span : split_size(span);
    const unsigned begin = firstkey + split * sz, finish = min(endkey, begin + sz);
    const unsigned mid = (t * splits + split) * H + h;
    if (begin >= finish) {
        if (b + warp < n && j == 0) {
            partials[mid].m = partials[mid + 8].m = -FLT_MAX;
            partials[mid].l = partials[mid + 8].l = 0;
        }
        return;
    }
    // Each lane owns heads h and h+8. In every 8-column score or output
    // fragment those heads use the pairs (x,y) and (z,w), respectively.
    uint4 qr[8];
    float4 acc[16] = {};
    const float2 *row = q + ((t * H + h) * D + j) / 2;
#pragma unroll
    for (unsigned a = 0; a < 8; a++) {
        const float2 x = row[a * 8], y = row[a * 8 + 8 * 64], u = row[a * 8 + 4],
                     v1 = row[a * 8 + 8 * 64 + 4];
        qr[a] =
            make_uint4(halves(x.x, x.y), halves(y.x, y.y), halves(u.x, u.y), halves(v1.x, v1.y));
    }
    float ma = -FLT_MAX, mb = -FLT_MAX, la = 0, lb = 0;
    auto stage = [&](unsigned base, unsigned slot) {
#pragma unroll
        for (unsigned m = threadIdx.x; m < T * D / 8; m += W * 32) {
#if __CUDA_ARCH__ >= 800
            const unsigned r = m / 16, d = (m & 15) * 8;
            unsigned key = base + r;
            if (Branch && key >= pos && key < finish)
                key = pos + tree->path[t][key - pos];
            const unsigned offset = ((key & mask) * KV + kv) * D + d;
            const unsigned dest = sm(r, d);
            unsigned dk = __cvta_generic_to_shared(&keys[slot][dest]),
                     dv = __cvta_generic_to_shared(&vals[slot][dest]);
            unsigned count = base + r < finish ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dk), "l"(k + offset),
                         "r"(count));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dv), "l"(v + offset),
                         "r"(count));
#endif
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    };
    // Prefill overlaps the next KV fetch with this tile's QK, softmax and
    // PV. At the barrier all warps have finished reading the previous slot,
    // so it may be overwritten. Short split-KV tasks use just one slot.
    unsigned slot = 0;
    if constexpr (Overlap) stage(begin, 0);
    for (unsigned base = begin; base < finish; base += T) {
        if constexpr (!Overlap) stage(base, 0);
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
        if constexpr (Overlap) {
            if (base + T < finish) stage(base + T, slot ^ 1);
        }
        float4 scores[T / 8] = {};
#pragma unroll
        for (unsigned a = 0; a < 8; a++) {
#pragma unroll
            for (unsigned m = 0; m < T / 16; m++) {
                uint4 key = load16<false>(keys[slot], 16 * m, 16 * a, lane);
                mul(scores[2 * m], qr[a], key.x, key.y);
                mul(scores[2 * m + 1], qr[a], key.z, key.w);
            }
        }
        // Rescale the old numerator and denominator to the new row maxima.
        float na = ma, nb = mb;
#pragma unroll
        for (unsigned m = 0; m < T / 8; m++) {
            float4 &s = scores[m];
            unsigned col = base + 8 * m + j;
            if (col < start || col >= end) {
                s.x = s.z = -INFINITY;
            }
            if (col + 1 < start || col + 1 >= end) {
                s.y = s.w = -INFINITY;
            }
            na = fmaxf(na, fmaxf(s.x, s.y));
            nb = fmaxf(nb, fmaxf(s.z, s.w));
        }
        na = max4(na);
        nb = max4(nb);
        float alpha = exp2f((ma - na) * kLogScale), beta = exp2f((mb - nb) * kLogScale);
        la *= alpha;
        lb *= beta;
        ma = na;
        mb = nb;
#pragma unroll
        for (unsigned a = 0; a < 16; a++) {
            float4 &o = acc[a];
            o.x *= alpha;
            o.y *= alpha;
            o.z *= beta;
            o.w *= beta;
        }
#pragma unroll
        for (unsigned m = 0; m < T / 16; m++) {
#pragma unroll
            for (unsigned r = 0; r < 2; r++) {
                float4 &s = scores[2 * m + r];
                s.x = exp2f((s.x - ma) * kLogScale);
                s.y = exp2f((s.y - ma) * kLogScale);
                s.z = exp2f((s.z - mb) * kLogScale);
                s.w = exp2f((s.w - mb) * kLogScale);
                la += s.x + s.y;
                lb += s.z + s.w;
            }
            const float4 a = scores[2 * m], b1 = scores[2 * m + 1];
            const uint4 prob = make_uint4(halves(a.x, a.y), halves(a.z, a.w), halves(b1.x, b1.y),
                                          halves(b1.z, b1.w));
#pragma unroll
            for (unsigned d = 0; d < 8; d++) {
                const uint4 val = load16<true>(vals[slot], 16 * m, 16 * d, lane);
                mul(acc[d * 2], prob, val.x, val.y);
                mul(acc[d * 2 + 1], prob, val.z, val.w);
            }
        }
        if constexpr (Overlap) slot ^= 1;
        else __syncthreads();
    }
    if (b + warp >= n)
        return;
    la = sum4(la);
    lb = sum4(lb);
    float *oa, *ob;
    float sa, sb;
    if (splits > 1) {
        oa = partials[mid].v;
        ob = partials[mid + 8].v;
        sa = sb = 1;
        if (!j) {
            partials[mid].m = ma;
            partials[mid + 8].m = mb;
            partials[mid].l = la;
            partials[mid + 8].l = lb;
        }
    } else {
        oa = out + (t * H + h) * D;
        ob = oa + 8 * D;
        sa = 1.f / la;
        sb = 1.f / lb;
    }
#pragma unroll
    for (unsigned a = 0; a < 16; a++) {
        *(float2 *)(oa + j + 8 * a) = make_float2(acc[a].x * sa, acc[a].y * sa);
        *(float2 *)(ob + j + 8 * a) = make_float2(acc[a].z * sb, acc[a].w * sb);
    }
}

// One CTA per query head. Empty splits publish only m and l; skip their
// vector entirely, since the shared scratch may contain another layer.
__global__ void merge(const Partial *partials, float *out, unsigned splits)
{
    const unsigned h = blockIdx.x % H, t = blockIdx.x / H, d = threadIdx.x;
    const Partial *src = partials + t * splits * H + h;
    __shared__ float mult[MaxSplit], red[MaxSplit];
    const float m = d < splits ? src[d * H].m : -FLT_MAX;
    red[d] = m;
    __syncthreads();
#pragma unroll
    for (int s = 64; s; s >>= 1) {
        if (d < s)
            red[d] = fmaxf(red[d], red[d + s]);
        __syncthreads();
    }
    const float f = m > -FLT_MAX ? exp2f((m - red[0]) * kLogScale) : 0;
    mult[d] = f;
    __syncthreads();
    red[d] = d < splits ? f * src[d * H].l : 0;
    __syncthreads();
#pragma unroll
    for (int s = 64; s; s >>= 1) {
        if (d < s)
            red[d] += red[d + s];
        __syncthreads();
    }
    float sum = 0;
#pragma unroll 4
    for (unsigned j = 0; j < splits; j++)
        if (mult[j])
            sum += src[j * H].v[d] * mult[j];
    out[blockIdx.x * D + d] = sum * (1.f / red[0]);
}
} // namespace

size_t oc_glimmer_attn_scratch(uint32_t n_ctx)
{
    return min(n_ctx, 16u) * H * MaxSplit * sizeof(Partial);
}

void oc_glimmer_attn(const float *q, const void *k, const void *v, float *out, unsigned n,
                     unsigned pos, const unsigned *dpos, unsigned window,
                     unsigned mask, const OcDraftTree *tree, void *ptr, cudaStream_t s)
{
    if (!n)
        return;
    // Captured graphs can't consult the live position on the host. Excess
    // splits are empty and skip the K/V loads, including on the first token.
    unsigned splits = 1;
    if (ptr && n <= 16) {
        const unsigned span = window ? min(window, pos + n) : pos + n;
        splits = dpos ? MaxSplit : min(MaxSplit, (span + 255) / 256);
    }
    Partial *partials = static_cast<Partial *>(ptr);
    const float2 *qr = reinterpret_cast<const float2 *>(q);
    const __half *kr = static_cast<const __half *>(k);
    const __half *vr = static_cast<const __half *>(v);
    if (tree) {
        /* Only global layers have the same starting key across branches.
         * At a change in split size, the per-depth reductions also start
         * at different keys. Preserve the target-only partition exactly. */
        const unsigned sz = split_size(pos + n);
        unsigned prefix = 0;
        if (!window && splits > 1 && n >= 5 && sz == split_size(pos + 1))
            prefix = pos / sz;
        if (prefix) {
            if (pos >= 32768 && n >= 8)
                block_attn<8><<<dim3(prefix, (n + 7) / 8, KV), 256, 0, s>>>(
                    qr, kr, vr, out, partials, n, pos, nullptr, 0, mask, nullptr, splits);
            else
                block_attn<4><<<dim3(prefix, (n + 3) / 4, KV), 128, 0, s>>>(
                    qr, kr, vr, out, partials, n, pos, nullptr, 0, mask, nullptr, splits);
        }
        block_attn<1, true><<<dim3(splits - prefix, n, KV), 32, 0, s>>>(
            qr, kr, vr, out, partials, n, pos, nullptr, window, mask, tree, splits, prefix);
    } else if (n <= 16) {
        block_attn<1><<<dim3(splits, n, KV), 32, 0, s>>>(
            qr, kr, vr, out, partials, n, pos, dpos, window, mask, nullptr, splits);
    } else {
        block_attn<4, false, true><<<dim3(splits, (n + 3) / 4, KV), 128, 0, s>>>(
            qr, kr, vr, out, partials, n, pos, dpos, window, mask, nullptr, splits);
    }
    if (splits > 1)
        merge<<<n * H, D, 0, s>>>(partials, out, splits);
}
