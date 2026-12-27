#pragma once

#include "muse_mma.cuh"
#include "muse_tree.cuh"

/* One warp processes a group of query heads that share a KV head. Split
 * long contexts into independent ranges; a second kernel merges their
 * online softmax states. No score matrix or expanded K/V is materialized. */
struct AttnPartial {
    float2 value[64];
    float peak, mass;
};

static unsigned attn_span(unsigned n)
{
    /* Larger partitions keep the softmax workspace in cache even on wide
     * verification passes. Keep the split independent of the query width. */
    return n <= 2048 ? 128 : 512;
}

static unsigned attn_splits(unsigned capacity)
{
    unsigned n = (capacity + attn_span(capacity) - 1) / attn_span(capacity);
    return capacity > 2048 && n < 16 ? 16 : n;
}

namespace muse_attention {

__device__ __forceinline__ float row_max(float v)
{
    v = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
    return fmaxf(v, __shfl_xor_sync(~0u, v, 2));
}

__device__ __forceinline__ float row_sum(float v)
{
    v += __shfl_xor_sync(~0u, v, 1);
    return v + __shfl_xor_sync(~0u, v, 2);
}

__device__ __forceinline__ uint2 transpose_v(const __half *v, unsigned col)
{
    unsigned lane = threadIdx.x & 31;
#if __CUDA_ARCH__ >= 750
    uint2 b;
    unsigned addr = __cvta_generic_to_shared(v + (lane & 15) * 136 + col);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b.x), "=r"(b.y) : "r"(addr));
    return b;
#else
    v += (lane & 3) * 2 * 136 + lane / 4 + col;
    return make_uint2((unsigned)__half_as_ushort(v[0]) | ((unsigned)__half_as_ushort(v[136]) << 16),
                      (unsigned)__half_as_ushort(v[8*136]) | ((unsigned)__half_as_ushort(v[9*136]) << 16));
#endif
}

/* Each MMA produces two heads x two positions per lane. Mask the last
 * tile before computing the row maximum, including the causal diagonal. */
__device__ __forceinline__ float update(float &peak, float &mass, float &x,
                                       float &y, float &z, float &w,
                                       int remaining, float scale)
{
    x = remaining > 0 ? x * scale : -INFINITY;
    y = remaining > 1 ? y * scale : -INFINITY;
    z = remaining > 8 ? z * scale : -INFINITY;
    w = remaining > 9 ? w * scale : -INFINITY;
    float next = fmaxf(peak, row_max(fmaxf(fmaxf(x, y), fmaxf(z, w))));
    float keep = __expf(peak - next);
    x = __expf(x - next); y = __expf(y - next);
    z = __expf(z - next); w = __expf(w - next);
    mass = mass * keep + row_sum((x + y) + (z + w));
    peak = next;
    return keep;
}

/* RoPE and masking use logical depth. The cache holds speculative rows in
 * expansion order. Only the final tile(s) can contain non-linear slots. */
__device__ __forceinline__ unsigned tree_slot(unsigned kp, unsigned prefix,
                                              const muse_tree::Path *path,
                                              unsigned slot, unsigned cap)
{
    if (path && kp >= prefix) {
        slot += path->row[kp - prefix] - (kp - prefix);
    }
    return slot >= cap ? slot - cap : slot;
}

/* Each of four query warps contributes two 16-byte segments per lane.
 * Keys and values use the same padded pitch as the transposed V loads. */
__device__ __forceinline__ void stage_prefix(__half *dst, const __half *src, unsigned kv)
{
    #pragma unroll
    for (unsigned t = 0; t < 2; ++t) {
        unsigned r = t * 8 + threadIdx.x / 16, c = (threadIdx.x & 15) * 8;
        const __half *in = src + r * kv * 128 + c;
        __half *out = dst + r * 136 + c;
#if __CUDA_ARCH__ >= 800
        unsigned addr = __cvta_generic_to_shared(out);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(addr), "l"(in) : "memory");
#else
        *reinterpret_cast<uint4 *>(out) = *reinterpret_cast<const uint4 *>(in);
#endif
    }
}

/* Global prefix partitions contain no speculative rows or masked keys.
 * Four query warps can share both K and V. The causal tail and sliding
 * window use a single warp with independent positions and ancestry. */
template<unsigned Rows, bool Async = false>
static __global__ void partials(const float *q, const __half *keys, const __half *values,
                                const int64_t *pos, unsigned cap, unsigned heads,
                                unsigned kv, unsigned window,
                                bool ring, bool bidi, float scale, unsigned span,
                                AttnPartial *scratch, const muse_tree::Path *paths,
                                const int64_t *first_pos, unsigned parts, unsigned offset)
{
    static_assert(Rows == 1 || Rows == 4);
    const unsigned lane = threadIdx.x % 32, row = blockIdx.x * Rows + threadIdx.x / 32;
    const unsigned part = blockIdx.z + offset;
    const unsigned per_kv = heads / kv, kvh = blockIdx.y;
    const unsigned base = row * heads + kvh * per_kv;
    const unsigned p = (unsigned)pos[row];
    const unsigned prefix = paths ? (unsigned)*first_pos : 0;
    const unsigned first = window && p >= window ? p + 1 - window : 0;
    /* The bidirectional draft always fits in one batch. Its last position
     * changes on every replay, independently of the captured grid size. */
    const unsigned last = bidi ? min((unsigned)pos[gridDim.x - 1], p + window - 1) : p;
    const unsigned start = (Rows == 1 ? first : 0) + part * span;
    const unsigned end = Rows == 1 ? min(start + span, last + 1) : start + span;
    const unsigned h = lane / 4, pair = 2 * (lane & 3);
    const unsigned head0 = base + h % per_kv, head1 = base + (h + 8) % per_kv;
    uint4 hi[8], lo[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const unsigned i = t * 16 + pair;
        const float *qa = q + head0 * 128 + i, *qb = q + head1 * 128 + i;
        uint4 a = muse_mma::activation(muse_mma::load_pair(qa), muse_mma::load_pair(qa + 8));
        uint4 b = muse_mma::activation(muse_mma::load_pair(qb), muse_mma::load_pair(qb + 8));
        hi[t] = make_uint4(a.x, b.x, a.y, b.y);
        lo[t] = make_uint4(a.z, b.z, a.w, b.w);
    }
    float4 acc[16] = {};
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0, l1 = 0;
    __shared__ __align__(16) __half tiles[Rows == 1 && !Async ? 1 : 4][16 * 136];
    auto prefetch = [&](unsigned kp, unsigned stage) {
        if (Rows == 1) {
            const muse_tree::Path *path = paths && kp + 16 > prefix ? paths + row : nullptr;
            unsigned base_slot = ring ? kp % cap : kp;
            #pragma unroll
            for (unsigned t = 0; t < 8; ++t) {
                unsigned r = 2 * t + lane / 16, c = (lane & 15) * 8;
                bool use = kp + r < end;
                unsigned slot = use ? tree_slot(kp + r, prefix, path, base_slot + r, cap) : 0;
                unsigned src = (slot * kv + kvh) * 128 + c;
                __half *v = tiles[stage] + r * 136 + c;
                __half *k = tiles[stage + 1] + r * 136 + c;
#if __CUDA_ARCH__ >= 800
                unsigned bytes = use ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                    :: "r"((unsigned)__cvta_generic_to_shared(v)), "l"(values + src), "r"(bytes) : "memory");
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                    :: "r"((unsigned)__cvta_generic_to_shared(k)), "l"(keys + src), "r"(bytes) : "memory");
#else
                *reinterpret_cast<uint4 *>(v) = use ? *reinterpret_cast<const uint4 *>(values + src) : uint4{};
                *reinterpret_cast<uint4 *>(k) = use ? *reinterpret_cast<const uint4 *>(keys + src) : uint4{};
#endif
            }
        } else {
            unsigned src = (kp * kv + kvh) * 128;
            stage_prefix(tiles[stage], values + src, kv);
            stage_prefix(tiles[stage + 1], keys + src, kv);
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    };
    unsigned stage = 0;
    if ((Rows > 1 || Async) && start < end) prefetch(start, stage);
    unsigned slot = ring ? start % cap : start;
    for (unsigned kp = start; kp < end; kp += 16) {
        unsigned left = Rows == 1 ? end - kp : 16;
        const muse_tree::Path *path = paths && kp + 16 > prefix ? paths + row : nullptr;
        __half *vt = tiles[stage];
        const unsigned *k0, *k1;
        if (Rows > 1 || Async) {
            /* The barrier also retires all readers of the alternate tile
             * before we overwrite it. Never prefetch past this partition. */
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
            __syncthreads();
            const __half *kt = tiles[stage + 1];
            stage ^= 2;
            if (kp + 16 < end) prefetch(kp + 16, stage);
            k0 = (const unsigned *)(kt + h * 136);
            k1 = (const unsigned *)(kt + (h + 8) * 136);
        } else {
            #pragma unroll
            for (unsigned t = 0; t < 8; ++t) {
                unsigned r = t * 2 + lane / 16, c = (lane & 15) * 8;
                uint4 val = {};
                if (r < left) {
                    unsigned s = tree_slot(kp + r, prefix, path, slot + r, cap);
                    val = *reinterpret_cast<const uint4 *>(values + (s * kv + kvh) * 128 + c);
                }
                *reinterpret_cast<uint4 *>(vt + r * 136 + c) = val;
            }
            unsigned s0 = h < left ? tree_slot(kp + h, prefix, path, slot + h, cap) : 0;
            unsigned s1 = h + 8 < left ? tree_slot(kp + h + 8, prefix, path, slot + h + 8, cap) : 0;
            k0 = (const unsigned *)(keys + (s0 * kv + kvh) * 128);
            k1 = (const unsigned *)(keys + (s1 * kv + kvh) * 128);
        }
        float4 a = {}, b = {};
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            unsigned j = t * 8 + (lane & 3);
            unsigned x = k0[j], y = k0[j + 4], z = k1[j], w = k1[j + 4];
            muse_mma::mma(a, hi[t], x, y); muse_mma::mma(b, hi[t], z, w);
            muse_mma::mma(a, lo[t], x, y); muse_mma::mma(b, lo[t], z, w);
        }
        int remaining = Rows == 1 ? (int)left - (int)pair : 16;
        float keep0 = update(m0, l0, a.x, a.y, b.x, b.y, remaining, scale);
        float keep1 = update(m1, l1, a.z, a.w, b.z, b.w, remaining, scale);
        uint4 u = muse_mma::activation(make_float2(a.x, a.y), make_float2(b.x, b.y));
        uint4 v = muse_mma::activation(make_float2(a.z, a.w), make_float2(b.z, b.w));
        uint4 phi = make_uint4(u.x, v.x, u.y, v.y), plo = make_uint4(u.z, v.z, u.w, v.w);
        if (Rows == 1) __syncwarp();
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            uint2 f = transpose_v(vt, j * 8);
            acc[j].x *= keep0; acc[j].y *= keep0;
            acc[j].z *= keep1; acc[j].w *= keep1;
            muse_mma::mma(acc[j], phi, f.x, f.y);
            muse_mma::mma(acc[j], plo, f.x, f.y);
        }
        if (Rows == 1) __syncwarp();
        slot += 16;
        if (ring && slot >= cap) slot -= cap;
    }
    #pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
        if (h + r * 8 >= per_kv) continue;
        AttnPartial &s = scratch[(base + h + r * 8) * parts + part];
        if (!pair) { s.peak = r ? m1 : m0; s.mass = r ? l1 : l0; }
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float4 a = acc[j];
            s.value[j * 4 + pair / 2] = r ? make_float2(a.z, a.w) : make_float2(a.x, a.y);
        }
    }
}

/* A 16-row verifier has too few independent splits to hide the latency of
 * 32 sequential softmax updates in one warp. Score the tiles in parallel,
 * scan just their maxima, then accumulate masses and values in the original
 * tile order. Each warp owns two eight-column stripes of the value product.
 * This changes neither the split boundaries nor the floating point sums. */
template<unsigned Tiles>
static __global__ void scan(const float *q, const __half *keys, const __half *values,
                            const int64_t *pos, unsigned cap, unsigned heads, unsigned kv,
                            unsigned window, float scale, AttnPartial *scratch,
                            const muse_tree::Path *paths, unsigned parts, unsigned offset)
{
    static_assert(Tiles == 8 || Tiles == 32);
    constexpr unsigned span = Tiles * 16, warps = 8, count = Tiles / warps;
    const unsigned row = blockIdx.x, base = row * heads + blockIdx.y * 16;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned h = lane / 4, pair = 2 * (lane & 3), part = blockIdx.z + offset;
    unsigned p = (unsigned)pos[row], first = window && p >= window ? p + 1 - window : 0;
    unsigned start = first + part * span, end = min(start + span, p + 1);
    AttnPartial *dst = scratch + base * parts + part;
    if (start >= end) {
        if (tid < 16) dst[tid * parts].mass = 0;
        return;
    }
    unsigned prefix = paths ? (unsigned)*pos : 0;
    const auto *path = paths && end > prefix ? paths + row : nullptr;
    unsigned slot = window ? start % cap : start;
    auto address = [&](unsigned i) {
        /* Padded keys have zero probability. Use a live value even there. */
        if (start + i >= end) i = 0;
        return (tree_slot(start + i, prefix, path, slot + i, cap) * kv + blockIdx.y) * 128;
    };

    __shared__ unsigned slots[span];
    __shared__ float peak[16][Tiles + 1], keep[Tiles][16], mass[Tiles][16];
    __shared__ uint4 hi[Tiles][32], lo[Tiles][32];
    for (unsigned i = tid; i < span; i += warps * 32) slots[i] = address(i);
    unsigned k0[count], k1[count];
    float4 a[count] = {}, b[count] = {};
    #pragma unroll
    for (unsigned i = 0; i < count; ++i) {
        unsigned r = (warp + i * warps) * 16 + h;
        k0[i] = address(r);
        k1[i] = address(r + 8);
    }
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const float *x = q + (base + h) * 128 + j * 16 + pair, *y = x + 8 * 128;
        uint4 u = muse_mma::activation(muse_mma::load_pair(x), muse_mma::load_pair(x + 8));
        uint4 v = muse_mma::activation(muse_mma::load_pair(y), muse_mma::load_pair(y + 8));
        uint4 qh = make_uint4(u.x, v.x, u.y, v.y), ql = make_uint4(u.z, v.z, u.w, v.w);
        #pragma unroll
        for (unsigned i = 0; i < count; ++i) {
            const unsigned *r = (const unsigned *)(keys + k0[i] + j * 16 + pair);
            const unsigned *s = (const unsigned *)(keys + k1[i] + j * 16 + pair);
            muse_mma::mma(a[i], qh, r[0], r[4]); muse_mma::mma(b[i], qh, s[0], s[4]);
            muse_mma::mma(a[i], ql, r[0], r[4]); muse_mma::mma(b[i], ql, s[0], s[4]);
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < count; ++i) {
        unsigned t = warp + i * warps;
        int left = (int)(end - start) - (int)(t * 16 + pair);
        auto scores = [&](float &x, float &y, float &z, float &w, unsigned head) {
            x = left > 0 ? x * scale : -INFINITY;
            y = left > 1 ? y * scale : -INFINITY;
            z = left > 8 ? z * scale : -INFINITY;
            w = left > 9 ? w * scale : -INFINITY;
            float m = row_max(fmaxf(fmaxf(x, y), fmaxf(z, w)));
            if (!pair) peak[head][t] = m;
        };
        scores(a[i].x, a[i].y, b[i].x, b[i].y, h);
        scores(a[i].z, a[i].w, b[i].z, b[i].w, h + 8);
    }
    __syncthreads();
    for (unsigned i = tid; i < Tiles * 16; i += warps * 32) {
        unsigned head = i / Tiles, t = i % Tiles;
        float m = peak[head][t];
        #pragma unroll
        for (unsigned d = 1; d < Tiles; d <<= 1) {
            float before = __shfl_up_sync(~0u, m, d, Tiles);
            if (t >= d) m = fmaxf(m, before);
        }
        float before = __shfl_up_sync(~0u, m, 1, Tiles);
        peak[head][t] = m;
        keep[t][head] = t ? __expf(before - m) : 0;
        if (t == Tiles - 1) dst[head * parts].peak = m;
    }
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < count; ++i) {
        unsigned t = warp + i * warps;
        auto prob = [&](float x, float y, float z, float w, unsigned head) {
            float m = peak[head][t];
            x = __expf(x - m); y = __expf(y - m);
            z = __expf(z - m); w = __expf(w - m);
            float l = row_sum((x + y) + (z + w));
            if (!pair) mass[t][head] = l;
            return muse_mma::activation(make_float2(x, y), make_float2(z, w));
        };
        uint4 u = prob(a[i].x, a[i].y, b[i].x, b[i].y, h);
        uint4 v = prob(a[i].z, a[i].w, b[i].z, b[i].w, h + 8);
        hi[t][lane] = make_uint4(u.x, v.x, u.y, v.y);
        lo[t][lane] = make_uint4(u.z, v.z, u.w, v.w);
    }
    __syncthreads();
    if (tid < 16) {
        float l = 0;
        #pragma unroll
        for (unsigned t = 0; t < Tiles; ++t) l = l * keep[t][tid] + mass[t][tid];
        dst[tid * parts].mass = l;
    }
    float4 acc[2] = {};
    #pragma unroll 8
    for (unsigned t = 0; t < (end - start + 15) / 16; ++t) {
        unsigned r = t * 16 + pair;
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            unsigned col = (warp + i * warps) * 8 + h;
            auto value = [&](unsigned j) {
                return (unsigned)__half_as_ushort(values[slots[r + j] + col]);
            };
            unsigned x = value(0) | value(1) << 16, y = value(8) | value(9) << 16;
            float4 &z = acc[i];
            z.x *= keep[t][h]; z.y *= keep[t][h];
            z.z *= keep[t][h + 8]; z.w *= keep[t][h + 8];
            muse_mma::mma(z, hi[t][lane], x, y);
            muse_mma::mma(z, lo[t][lane], x, y);
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        unsigned j = (warp + i * warps) * 4 + pair / 2;
        dst[h * parts].value[j] = make_float2(acc[i].x, acc[i].y);
        dst[(h + 8) * parts].value[j] = make_float2(acc[i].z, acc[i].w);
    }
}

/* One block per output head. Ignore empty splits at the causal tail. */
static __global__ void merge(const AttnPartial *scratch, unsigned parts, float *out)
{
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const AttnPartial *src = scratch + blockIdx.x * parts;
    __shared__ float peaks[8], masses[8];
    __shared__ float4 sums[8][32];
    float m = -INFINITY, l = 0;
    float4 a = {};
    for (unsigned i = warp; i < parts; i += 8) {
        const AttnPartial &s = src[i];
        if (!s.mass) continue;
        float next = fmaxf(m, s.peak), u = __expf(m - next), v = __expf(s.peak - next);
        float2 b = s.value[lane * 2], c = s.value[lane * 2 + 1];
        a.x = u*a.x + v*b.x; a.y = u*a.y + v*b.y;
        a.z = u*a.z + v*c.x; a.w = u*a.w + v*c.y;
        l = l*u + s.mass*v;
        m = next;
    }
    sums[warp][lane] = a;
    if (!lane) { peaks[warp] = m; masses[warp] = l; }
    __syncthreads();
    if (warp) return;
    #pragma unroll
    for (unsigned j = 1; j < 8; ++j) m = fmaxf(m, peaks[j]);
    a = {}; l = 0;
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        float w = __expf(peaks[j] - m);
        float4 b = sums[j][lane];
        a.x += w*b.x; a.y += w*b.y; a.z += w*b.z; a.w += w*b.w;
        l += masses[j]*w;
    }
    float inv = 1.0f / l;
    reinterpret_cast<float4 *>(out)[blockIdx.x * 32 + lane] =
        make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
}
} // namespace muse_attention
