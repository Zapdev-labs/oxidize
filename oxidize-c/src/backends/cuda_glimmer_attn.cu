/*
 * cuda_glimmer_attn.cu — fused causal attention for Muse Glimmer.
 *
 * Geometry (fixed by the caller; see cuda_glimmer_attn.h):
 *   32 query heads, 2 KV heads, head_dim 128, GQA group 16,
 *   K/V f16 [absolute sequence, 2, 128], Q/out f32 [tokens, 32, 128],
 *   scale 1/sqrt(128), optional sliding window, optional device positions.
 *
 * Three kernels, one entry point:
 *
 *   k_glimmer_ref        portable path (every arch): one block per
 *                        (head, token), 128 threads = 128 dims. Used before
 *                        Ampere, and as the on-device A/B reference.
 *   k_glimmer_decode_mma Ampere+ decode: one warp per (token, KV head, KV
 *                        split). A warp's 16 mma rows are the 16 query heads
 *                        of one KV group, so K and V are each read once per
 *                        key for the whole group and the m16n8k16 mma is
 *                        fully used. Long contexts are split across blocks
 *                        and merged by k_glimmer_merge.
 *   k_glimmer_prefill_mma Ampere+ prefill: one block per (16 tokens, 4 query
 *                        heads of one KV group). K/V stream through shared
 *                        memory in 64-position tiles; the online-softmax row
 *                        state lives in registers, so no [tokens, keys]
 *                        score matrix is ever materialized.
 *
 * Both mma paths use m16n8k16 (QK^T and PV) and skip whole K/V tiles outside
 * the causal/SWA range, so a sliding layer at 32k context touches 2048 keys
 * per token, not 32k.
 *
 * The decode partials are {m, l, acc[16][128]} per (token, KV head, split) and
 * live in the caller's scratch buffer (see oc_glimmer_attn_scratch).
 *
 * Build: make cuda   (nvcc, all CUDA_ARCHS)
 */
#include "cuda_glimmer_attn.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define GL_MMA_OK 1
#else
#define GL_MMA_OK 0
#endif

namespace {

/* ─── Geometry ──────────────────────────────────────────────────────────── */
constexpr uint32_t kHeads = 32;           /* query heads                  */
constexpr uint32_t kKv = 2;               /* KV heads                     */
constexpr uint32_t kGroup = kHeads / kKv; /* query heads per KV head = 16 */
constexpr uint32_t kDim = 128;            /* head_dim                     */
constexpr uint32_t kQRow = kHeads * kDim; /* f32 elements per token       */
constexpr uint32_t kKvRow = kKv * kDim;   /* f16 elements per position    */
constexpr float kScale = 0.08838834764831845f; /* 1/sqrt(128)             */

/* Shared-memory K/V rows are padded from 128 to 136 halves: a 128-half row
 * is 64 words, so keys land on the same banks; 136 halves = 68 words makes
 * consecutive keys rotate by 4 banks. */
constexpr uint32_t kPad = 136;
constexpr uint32_t kPad32 = kPad / 2;

/* Decode. */
constexpr uint32_t kDecTile = 32;        /* keys per mma pass             */
constexpr uint32_t kDecNS = kDecTile / 8;/* 8-key mma groups per pass     */
constexpr uint32_t kDecTokens = 16;      /* n handled by the decode path  */
constexpr uint32_t kDecSplits = 32;      /* max KV splits per (t, kv)     */
constexpr uint32_t kDecSplitsMin = 4096; /* keys below this: no split     */
constexpr uint32_t kDecAccFloats = kGroup * kDim;   /* 2048             */
constexpr uint32_t kDecMlFloats = 2 * kGroup;       /* m[16] + l[16]    */
constexpr uint32_t kDecRecFloats = kDecAccFloats + kDecMlFloats; /* 2080  */

/* Prefill. */
constexpr uint32_t kPreRows = 16;        /* tokens per block             */
constexpr uint32_t kPreHeads = 4;        /* query heads per block        */
constexpr uint32_t kPreWarps = kPreHeads;
constexpr uint32_t kPreThreads = 32 * kPreWarps;
constexpr uint32_t kPreTile = 64;        /* keys per K/V tile            */
constexpr uint32_t kPreNS = kPreTile / 8;
constexpr uint32_t kPreGroups = kHeads / kPreHeads; /* grid.y = 8        */
constexpr uint32_t kPreSmem =
    2u * kPreTile * kPad * sizeof(__half);

/* Softmax row state for the two mma rows a lane owns (row lane/4, +8). */
struct GlRow {
    float m0, l0, m1, l1;
    float a0, a1;   /* exp(m_old - m_new), for rescaling the O accumulator */
};

__device__ __forceinline__ uint32_t gl_ceil_div(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
}

/* Position of token t: d_pos overrides pos0 when present (device read, so a
 * captured CUDA graph sees the live position). */
__device__ __forceinline__ uint32_t gl_pos(uint32_t t, uint32_t pos0,
                                          const uint32_t *d_pos)
{
    return d_pos ? d_pos[t] : pos0 + t;
}

/* First key a token at `pos` may attend. */
__device__ __forceinline__ uint32_t gl_lo(uint32_t pos, uint32_t window)
{
    if (window == 0u || pos < window) return 0u;
    return pos + 1u - window;
}

__device__ __forceinline__ uint32_t gl_pack(float lo, float hi)
{
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t *>(&h);
}

__device__ __forceinline__ float gl_warp_sum(float v)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

/* m16n8k16 f16*f16 -> f32. Only Ampere+ executes it; the lower-arch slices
 * compile it to a no-op because the host never dispatches them here. */
__device__ __forceinline__ void gl_mma(float *c, const uint32_t *a,
                                      uint32_t b0, uint32_t b1)
{
#if GL_MMA_OK
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

/*
 * Online-softmax update of one 16x(8*NS) score fragment.
 *
 * A lane holds two mma rows (lane/4 and lane/4+8) and, per 8-key group, two
 * columns per row. The four lanes of a row group exchange partial maxima and
 * sums with xor shuffles; every lane then holds the same row state.
 *
 * Masked entries arrive as -INFINITY and leave as probability 0: m starts at
 * -1e30, so -inf - m is still -inf and __expf(-inf) == 0.
 */
template <int NS>
__device__ __forceinline__ void gl_row_update(float c[NS][4], GlRow &rs)
{
    float mx0 = -1e30f, mx1 = -1e30f;
    #pragma unroll
    for (int ns = 0; ns < NS; ns++) {
        mx0 = fmaxf(mx0, fmaxf(c[ns][0], c[ns][1]));
        mx1 = fmaxf(mx1, fmaxf(c[ns][2], c[ns][3]));
    }
    #pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
    }
    const float nm0 = fmaxf(rs.m0, mx0);
    const float nm1 = fmaxf(rs.m1, mx1);
    rs.a0 = __expf(rs.m0 - nm0);
    rs.a1 = __expf(rs.m1 - nm1);
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (int ns = 0; ns < NS; ns++) {
        c[ns][0] = __expf(c[ns][0] - nm0);
        c[ns][1] = __expf(c[ns][1] - nm0);
        c[ns][2] = __expf(c[ns][2] - nm1);
        c[ns][3] = __expf(c[ns][3] - nm1);
        s0 += c[ns][0] + c[ns][1];
        s1 += c[ns][2] + c[ns][3];
    }
    #pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, off);
        s1 += __shfl_xor_sync(0xffffffffu, s1, off);
    }
    rs.m0 = nm0; rs.l0 = rs.l0 * rs.a0 + s0;
    rs.m1 = nm1; rs.l1 = rs.l1 * rs.a1 + s1;
}

/* Rescale a 16x8 O accumulator fragment by the two row factors. */
__device__ __forceinline__ void gl_rescale_o(float o[16][4], const GlRow &rs)
{
    #pragma unroll
    for (int nd = 0; nd < 16; nd++) {
        o[nd][0] *= rs.a0;
        o[nd][1] *= rs.a0;
        o[nd][2] *= rs.a1;
        o[nd][3] *= rs.a1;
    }
}

/* ─── Portable reference path (all architectures) ──────────────────────── */
/*
 * Grid (kHeads, n), 128 threads. Thread d owns output dim d, so the score dot
 * is a block reduction and the V accumulation needs no communication. This is
 * the path for pre-Ampere devices and the A/B reference on Ampere.
 */
__global__ void __launch_bounds__(kDim)
k_glimmer_ref(const float *q, const __half *k, const __half *v, float *out,
              uint32_t n, uint32_t pos0, const uint32_t *d_pos,
              uint32_t window)
{
    __shared__ float red[4];
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= kHeads || t >= n) return;

    const uint32_t d = threadIdx.x;
    const uint32_t lane = d & 31u;
    const uint32_t warp = d >> 5;
    const uint32_t kvh = h / kGroup;
    const uint32_t pos = gl_pos(t, pos0, d_pos);
    const uint32_t lo = gl_lo(pos, window);
    const float qv = q[(size_t)t * kQRow + h * kDim + d];

    float acc = 0.0f, m = -1e30f, l = 0.0f;
    for (uint32_t p = lo; p <= pos; p++) {
        const size_t off = (size_t)p * kKvRow + kvh * kDim + d;
        float s = qv * __half2float(k[off]);
        s = gl_warp_sum(s);
        if (lane == 0u) red[warp] = s;
        __syncthreads();
        const float tot = (red[0] + red[1] + red[2] + red[3]) * kScale;
        __syncthreads();
        const float nm = fmaxf(m, tot);
        const float a = __expf(m - nm);
        const float b = __expf(tot - nm);
        acc = acc * a + b * __half2float(v[off]);
        l = l * a + b;
        m = nm;
    }
    out[(size_t)t * kQRow + h * kDim + d] = l > 0.0f ? acc / l : 0.0f;
}

/* ─── Decode (Ampere+, one warp per (token, KV head, split)) ────────────── */
/*
 * The warp's 16 mma rows are the 16 query heads of KV group `kvh`, so each K/V
 * element is read once for the whole group. K/V come straight from the cache
 * (the 16-byte per-key reuse is served by L1), no shared staging and no
 * synchronization. Tile keys are clamped to the last valid key and masked when
 * the tile runs past the range end.
 */
__global__ void __launch_bounds__(32)
k_glimmer_decode_mma(const float *q, const __half *k, const __half *v,
                     float *out, float *partial, uint32_t n, uint32_t pos0,
                     const uint32_t *d_pos, uint32_t window, uint32_t splits)
{
    const uint32_t per_token = kKv * splits;
    const uint32_t t = blockIdx.x / per_token;
    if (t >= n) return;
    const uint32_t rem = blockIdx.x - t * per_token;
    const uint32_t kvh = rem / splits;
    const uint32_t split = rem - kvh * splits;

    const uint32_t pos = gl_pos(t, pos0, d_pos);
    const uint32_t lo = gl_lo(pos, window);
    /* With device positions the host cannot know the context length, so it
     * always asks for splits; the device keeps a short sequence unsplit. */
    const uint32_t seff = (pos + 1u >= kDecSplitsMin) ? splits : 1u;
    if (split >= seff) return;
    uint32_t kb = lo, ke = pos + 1u;
    if (seff > 1u) {
        const uint32_t per = gl_ceil_div(pos + 1u - lo, seff);
        kb = lo + split * per;
        ke = min(kb + per, pos + 1u);
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t b = lane & 3u;
    const uint32_t g0 = lane >> 2;
    const uint32_t g1 = g0 + 8u;

    const float *qt = q + (size_t)t * kQRow + (size_t)kvh * kGroup * kDim;
    uint32_t qr[8][4];
    #pragma unroll
    for (uint32_t ks = 0; ks < 8u; ks++) {
        const uint32_t c = ks * 16u + 2u * b;
        const float2 a0 = *reinterpret_cast<const float2 *>(qt + (size_t)g0 * kDim + c);
        const float2 a1 = *reinterpret_cast<const float2 *>(qt + (size_t)g1 * kDim + c);
        const float2 a2 = *reinterpret_cast<const float2 *>(qt + (size_t)g0 * kDim + c + 8u);
        const float2 a3 = *reinterpret_cast<const float2 *>(qt + (size_t)g1 * kDim + c + 8u);
        qr[ks][0] = gl_pack(a0.x, a0.y);
        qr[ks][1] = gl_pack(a1.x, a1.y);
        qr[ks][2] = gl_pack(a2.x, a2.y);
        qr[ks][3] = gl_pack(a3.x, a3.y);
    }

    float o[16][4];
    #pragma unroll
    for (uint32_t nd = 0; nd < 16u; nd++)
        o[nd][0] = o[nd][1] = o[nd][2] = o[nd][3] = 0.0f;
    GlRow rs = { -1e30f, 0.0f, -1e30f, 0.0f, 1.0f, 1.0f };

    const __half *kbase = k + (size_t)kvh * kDim;
    const __half *vbase = v + (size_t)kvh * kDim;

    for (uint32_t p0 = kb; p0 < ke; p0 += kDecTile) {
        const uint32_t pn = min(kDecTile, ke - p0);
        const uint32_t ng = gl_ceil_div(pn, 8u);

        float c[kDecNS][4];
        #pragma unroll
        for (uint32_t ns = 0; ns < kDecNS; ns++) {
            if (ns >= ng) {
                c[ns][0] = c[ns][1] = c[ns][2] = c[ns][3] = -INFINITY;
                continue;
            }
            const uint32_t key = min(p0 + ns * 8u + g0, ke - 1u);
            const __half *kr = kbase + (size_t)key * kKvRow;
            c[ns][0] = c[ns][1] = c[ns][2] = c[ns][3] = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0; ks < 8u; ks++) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(
                    kr + ks * 16u + 2u * b);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(
                    kr + ks * 16u + 2u * b + 8u);
                gl_mma(c[ns], qr[ks], b0, b1);
            }
            const uint32_t kk = p0 + ns * 8u + 2u * b;
            if (kk + 1u >= ke) {
                if (kk < ke) { c[ns][1] = -INFINITY; c[ns][3] = -INFINITY; }
                else        { c[ns][0] = c[ns][1] = c[ns][2] = c[ns][3] = -INFINITY; }
            }
        }

        gl_row_update<kDecNS>(c, rs);
        gl_rescale_o(o, rs);

        #pragma unroll
        for (uint32_t ch = 0; ch < kDecTile / 16u; ch++) {
            const uint32_t pa[4] = {
                gl_pack(c[2u * ch][0], c[2u * ch][1]),
                gl_pack(c[2u * ch][2], c[2u * ch][3]),
                gl_pack(c[2u * ch + 1u][0], c[2u * ch + 1u][1]),
                gl_pack(c[2u * ch + 1u][2], c[2u * ch + 1u][3]),
            };
            const uint32_t k0 = min(p0 + ch * 16u + 2u * b, ke - 1u);
            const uint32_t k1 = min(k0 + 1u, ke - 1u);
            const uint32_t k8 = min(p0 + ch * 16u + 2u * b + 8u, ke - 1u);
            const uint32_t k9 = min(k8 + 1u, ke - 1u);
            #pragma unroll
            for (uint32_t nd = 0; nd < 16u; nd++) {
                const uint32_t dim = nd * 8u + g0;
                const uint32_t bb0 = gl_pack(
                    __half2float(vbase[(size_t)k0 * kKvRow + dim]),
                    __half2float(vbase[(size_t)k1 * kKvRow + dim]));
                const uint32_t bb1 = gl_pack(
                    __half2float(vbase[(size_t)k8 * kKvRow + dim]),
                    __half2float(vbase[(size_t)k9 * kKvRow + dim]));
                gl_mma(o[nd], pa, bb0, bb1);
            }
        }
    }

    if (seff <= 1u) {
        const float inv0 = rs.l0 > 0.0f ? 1.0f / rs.l0 : 0.0f;
        const float inv1 = rs.l1 > 0.0f ? 1.0f / rs.l1 : 0.0f;
        float *o0 = out + (size_t)t * kQRow + (size_t)(kvh * kGroup + g0) * kDim;
        float *o1 = out + (size_t)t * kQRow + (size_t)(kvh * kGroup + g1) * kDim;
        #pragma unroll
        for (uint32_t nd = 0; nd < 16u; nd++) {
            o0[nd * 8u + 2u * b]      = o[nd][0] * inv0;
            o0[nd * 8u + 2u * b + 1u] = o[nd][1] * inv0;
            o1[nd * 8u + 2u * b]      = o[nd][2] * inv1;
            o1[nd * 8u + 2u * b + 1u] = o[nd][3] * inv1;
        }
    } else {
        float *rec = partial + ((size_t)t * kKv + kvh) * splits * kDecRecFloats
                   + (size_t)split * kDecRecFloats;
        rec[kDecAccFloats + g0] = rs.m0;
        rec[kDecAccFloats + kGroup + g0] = rs.l0;
        rec[kDecAccFloats + g1] = rs.m1;
        rec[kDecAccFloats + kGroup + g1] = rs.l1;
        #pragma unroll
        for (uint32_t nd = 0; nd < 16u; nd++) {
            rec[(size_t)g0 * kDim + nd * 8u + 2u * b]      = o[nd][0];
            rec[(size_t)g0 * kDim + nd * 8u + 2u * b + 1u] = o[nd][1];
            rec[(size_t)g1 * kDim + nd * 8u + 2u * b]      = o[nd][2];
            rec[(size_t)g1 * kDim + nd * 8u + 2u * b + 1u] = o[nd][3];
        }
    }
}

/* Merge the decode split partials of one (token, KV head) in split order.
 * Grid (n, kKv), 128 threads = 4 warps, each warp merges 4 of the 16 heads. */
__global__ void __launch_bounds__(128)
k_glimmer_merge(const float *partial, float *out, uint32_t splits,
                uint32_t pos0, const uint32_t *d_pos)
{
    const uint32_t t = blockIdx.x;
    const uint32_t kvh = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;

    const uint32_t pos = gl_pos(t, pos0, d_pos);
    const uint32_t seff = (pos + 1u >= kDecSplitsMin) ? splits : 1u;
    if (seff <= 1u) return;   /* the single split already wrote `out` */

    const float *base = partial + ((size_t)t * kKv + kvh) * splits
                        * kDecRecFloats;
    #pragma unroll
    for (uint32_t gi = 0; gi < kGroup / 4u; gi++) {
        const uint32_t g = warp * (kGroup / 4u) + gi;
        float mg = -1e30f;
        for (uint32_t s = 0; s < seff; s++)
            mg = fmaxf(mg, base[(size_t)s * kDecRecFloats + kDecAccFloats + g]);

        float l = 0.0f;
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t s = 0; s < seff; s++) {
            const float *rec = base + (size_t)s * kDecRecFloats;
            const float w = __expf(rec[kDecAccFloats + g] - mg);
            l += rec[kDecAccFloats + kGroup + g] * w;
            #pragma unroll
            for (uint32_t i = 0; i < 4u; i++)
                acc[i] += rec[(size_t)g * kDim + lane + 32u * i] * w;
        }
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        float *orow = out + (size_t)t * kQRow + (size_t)(kvh * kGroup + g) * kDim;
        #pragma unroll
        for (uint32_t i = 0; i < 4u; i++)
            orow[lane + 32u * i] = acc[i] * inv;
    }
}

/* ─── Prefill (Ampere+, 16 tokens x 4 heads per block) ──────────────────── */
/*
 * Warp w owns query head (blockIdx.y*4 + w) for the block's 16 tokens, so the
 * four warps of a block share one KV group's K/V tile in shared memory. The
 * mma rows are tokens; masking is per row because each row has its own
 * position (and, on a sliding layer, its own lower bound).
 */
__global__ void __launch_bounds__(kPreThreads)
k_glimmer_prefill_mma(const float *q, const __half *k, const __half *v,
                      float *out, uint32_t n, uint32_t pos0,
                      const uint32_t *d_pos, uint32_t window)
{
    extern __shared__ __align__(16) char smem_raw[];
    __half *ks = reinterpret_cast<__half *>(smem_raw);
    __half *vs = ks + kPreTile * kPad;
    uint32_t *ksu = reinterpret_cast<uint32_t *>(ks);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t b = lane & 3u;
    const uint32_t g0 = lane >> 2;
    const uint32_t g1 = g0 + 8u;

    const uint32_t h = blockIdx.y * kPreHeads + warp;
    const uint32_t kvh = h / kGroup;
    const uint32_t row0 = blockIdx.x * kPreRows;
    const uint32_t r0 = row0 + g0;
    const uint32_t r1 = row0 + g1;
    const bool v0 = r0 < n;
    const bool v1 = r1 < n;
    if (!v0) return;
    const uint32_t p0 = gl_pos(r0, pos0, d_pos);
    const uint32_t p1 = v1 ? gl_pos(r1, pos0, d_pos) : 0u;
    const uint32_t l0 = gl_lo(p0, window);
    const uint32_t l1 = v1 ? gl_lo(p1, window) : 0u;
    const uint32_t hi = v1 ? p1 : p0;
    const uint32_t lo = l0;

    /* Q fragments: rows are tokens, kept in registers for the whole loop. */
    const uint32_t qr0 = min(r0, n - 1u);
    const uint32_t qr1 = min(r1, n - 1u);
    uint32_t qf[8][4];
    #pragma unroll
    for (uint32_t step = 0; step < 8u; step++) {
        const uint32_t c = step * 16u + 2u * b;
        const float2 a0 = *reinterpret_cast<const float2 *>(
            q + (size_t)qr0 * kQRow + (size_t)h * kDim + c);
        const float2 a1 = *reinterpret_cast<const float2 *>(
            q + (size_t)qr1 * kQRow + (size_t)h * kDim + c);
        const float2 a2 = *reinterpret_cast<const float2 *>(
            q + (size_t)qr0 * kQRow + (size_t)h * kDim + c + 8u);
        const float2 a3 = *reinterpret_cast<const float2 *>(
            q + (size_t)qr1 * kQRow + (size_t)h * kDim + c + 8u);
        qf[step][0] = gl_pack(a0.x, a0.y);
        qf[step][1] = gl_pack(a1.x, a1.y);
        qf[step][2] = gl_pack(a2.x, a2.y);
        qf[step][3] = gl_pack(a3.x, a3.y);
    }

    float o[16][4];
    #pragma unroll
    for (uint32_t nd = 0; nd < 16u; nd++)
        o[nd][0] = o[nd][1] = o[nd][2] = o[nd][3] = 0.0f;
    GlRow rs = { -1e30f, 0.0f, -1e30f, 0.0f, 1.0f, 1.0f };

    const __half *kbase = k + (size_t)kvh * kDim;
    const __half *vbase = v + (size_t)kvh * kDim;

    for (uint32_t kb = lo; kb <= hi; kb += kPreTile) {
        const uint32_t pn = min(kPreTile, hi + 1u - kb);
        /* Stage the tile; rows past the range repeat the last valid key so
         * the fragment reads never leave the cache (they are masked). */
        for (uint32_t i = tid; i < kPreTile * (kDim / 2u); i += kPreThreads) {
            const uint32_t r = i / (kDim / 2u);
            const uint32_t d2 = i % (kDim / 2u);
            const uint32_t src = kb + min(r, pn - 1u);
            const size_t off = (size_t)src * kKvRow + 2u * d2;
            ksu[r * kPad32 + d2] = *reinterpret_cast<const uint32_t *>(
                kbase + off);
            *reinterpret_cast<uint32_t *>(vs + r * kPad + 2u * d2) =
                *reinterpret_cast<const uint32_t *>(vbase + off);
        }
        __syncthreads();

        float c[kPreNS][4];
        #pragma unroll
        for (uint32_t ns = 0; ns < kPreNS; ns++) {
            const uint32_t key = ns * 8u + g0;
            c[ns][0] = c[ns][1] = c[ns][2] = c[ns][3] = 0.0f;
            #pragma unroll
            for (uint32_t step = 0; step < 8u; step++) {
                const uint32_t b0 = ksu[key * kPad32 + step * 8u + b];
                const uint32_t b1 = ksu[key * kPad32 + step * 8u + 4u + b];
                gl_mma(c[ns], qf[step], b0, b1);
            }
            const uint32_t kk = kb + ns * 8u + 2u * b;
            c[ns][0] = (v0 && kk >= l0 && kk <= p0) ? c[ns][0] : -INFINITY;
            c[ns][1] = (v0 && kk + 1u >= l0 && kk + 1u <= p0) ? c[ns][1] : -INFINITY;
            c[ns][2] = (v1 && kk >= l1 && kk <= p1) ? c[ns][2] : -INFINITY;
            c[ns][3] = (v1 && kk + 1u >= l1 && kk + 1u <= p1) ? c[ns][3] : -INFINITY;
        }

        gl_row_update<kPreNS>(c, rs);
        gl_rescale_o(o, rs);

        #pragma unroll
        for (uint32_t ch = 0; ch < kPreTile / 16u; ch++) {
            const uint32_t pa[4] = {
                gl_pack(c[2u * ch][0], c[2u * ch][1]),
                gl_pack(c[2u * ch][2], c[2u * ch][3]),
                gl_pack(c[2u * ch + 1u][0], c[2u * ch + 1u][1]),
                gl_pack(c[2u * ch + 1u][2], c[2u * ch + 1u][3]),
            };
            #pragma unroll
            for (uint32_t nd = 0; nd < 16u; nd++) {
                const uint32_t dim = nd * 8u + g0;
                const uint32_t k0 = ch * 16u + 2u * b;
                const uint32_t bb0 = gl_pack(
                    __half2float(vs[(size_t)k0 * kPad + dim]),
                    __half2float(vs[(size_t)(k0 + 1u) * kPad + dim]));
                const uint32_t bb1 = gl_pack(
                    __half2float(vs[(size_t)(k0 + 8u) * kPad + dim]),
                    __half2float(vs[(size_t)(k0 + 9u) * kPad + dim]));
                gl_mma(o[nd], pa, bb0, bb1);
            }
        }
        __syncthreads();
    }

    const float inv0 = rs.l0 > 0.0f ? 1.0f / rs.l0 : 0.0f;
    const float inv1 = rs.l1 > 0.0f ? 1.0f / rs.l1 : 0.0f;
    float *o0 = out + (size_t)r0 * kQRow + (size_t)h * kDim;
    float *o1 = out + (size_t)r1 * kQRow + (size_t)h * kDim;
    #pragma unroll
    for (uint32_t nd = 0; nd < 16u; nd++) {
        o0[nd * 8u + 2u * b]      = o[nd][0] * inv0;
        o0[nd * 8u + 2u * b + 1u] = o[nd][1] * inv0;
        if (v1) {
            o1[nd * 8u + 2u * b]      = o[nd][2] * inv1;
            o1[nd * 8u + 2u * b + 1u] = o[nd][3] * inv1;
        }
    }
}

/* True when this device can execute m16n8k16 mma (Ampere+). Cached like the
 * MMQ tensor-core gate in cuda_mmq.cu. */
bool gl_mma_capable()
{
    static int capable = -1;
    if (capable < 0) {
        int dev = -1, maj = 0;
        capable = (cudaGetDevice(&dev) == cudaSuccess &&
                   cudaDeviceGetAttribute(&maj,
                       cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                   maj >= 8) ? 1 : 0;
    }
    return capable != 0;
}

/* OC_GLIMMER_ATTN_REF=1 forces the portable path, for A/B on an Ampere card. */
bool gl_force_ref()
{
    static int force = -1;
    if (force < 0) {
        const char *e = getenv("OC_GLIMMER_ATTN_REF");
        force = (e != nullptr && *e != '\0' && *e != '0') ? 1 : 0;
    }
    return force != 0;
}

} // namespace

/* ─── Host interface ──────────────────────────────────────────────────── */

size_t oc_glimmer_attn_scratch(uint32_t n_ctx)
{
    (void)n_ctx;   /* decode partials depend on the token cap, not context */
    return (size_t)kDecTokens * kKv * kDecSplits * kDecRecFloats
           * sizeof(float);
}

void oc_glimmer_attn(const float *q, const void *k, const void *v, float *out,
                     uint32_t n, uint32_t pos0, const uint32_t *d_pos,
                     uint32_t window, void *scratch, cudaStream_t stream)
{
    if (n == 0u) return;
    const __half *kh = reinterpret_cast<const __half *>(k);
    const __half *vh = reinterpret_cast<const __half *>(v);

    if (!gl_mma_capable() || gl_force_ref()) {
        k_glimmer_ref<<<dim3(kHeads, n), kDim, 0, stream>>>(
            q, kh, vh, out, n, pos0, d_pos, window);
        return;
    }

    if (n <= kDecTokens) {
        /* Splitting needs scratch; with d_pos the length is only known on the
         * device, so the kernel decides per token and short ranges stay
         * unsplit (the merge kernel makes the same decision). */
        uint32_t splits = 1u;
        if (scratch != nullptr &&
            (d_pos != nullptr || pos0 + n >= kDecSplitsMin))
            splits = kDecSplits;
        const uint32_t warps = n * kKv * splits;
        k_glimmer_decode_mma<<<warps, 32, 0, stream>>>(
            q, kh, vh, out, (float *)scratch, n, pos0, d_pos, window, splits);
        if (splits > 1u)
            k_glimmer_merge<<<dim3(n, kKv), 128, 0, stream>>>(
                (const float *)scratch, out, splits, pos0, d_pos);
        return;
    }

    const dim3 grid(gl_ceil_div(n, kPreRows), kPreGroups);
    k_glimmer_prefill_mma<<<grid, kPreThreads, kPreSmem, stream>>>(
        q, kh, vh, out, n, pos0, d_pos, window);
}
