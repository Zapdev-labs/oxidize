/* DFlash2 proposes deterministic paths. Draw from the TARGET at each
 * visited node and follow an edge only if it matches that draw. No draft
 * probabilities or rejected guesses enter the output distribution. */
#include "cuda_target_sample.h"
#include "cuda_dflash2.h"
#include <cub/block/block_scan.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <algorithm>
#include <stdlib.h>

namespace {
constexpr unsigned Threads = 256, Items = 4, Chunk = Threads * Items;
using Scan = cub::BlockScan<double, Threads>;

__global__ void init_indices(unsigned *indices, unsigned *offsets, unsigned vocab,
                             unsigned rows)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * vocab) indices[i] = i % vocab;
    if (i <= rows) offsets[i] = i * vocab;
}

/* The sorted CDF is local to each chunk. A second scan over at most 256
 * chunk masses gives the global distribution without a serial vocab loop. */
__global__ void cdf_chunks(const float *sorted, unsigned vocab, unsigned keep,
                           float temperature, double *cdf, double *mass)
{
    const unsigned b = blockIdx.y * vocab;
    const unsigned start = blockIdx.x * Chunk + threadIdx.x * Items;
    const float peak = sorted[b];
    double v[Items];
    #pragma unroll
    for (unsigned i = 0; i < Items; i++)
        v[i] = start + i < keep ? expf((sorted[b + start + i] - peak) / temperature) : 0;
    __shared__ Scan::TempStorage storage;
    Scan(storage).InclusiveSum(v, v);
    #pragma unroll
    for (unsigned i = 0; i < Items; i++)
        if (start + i < keep) cdf[b + start + i] = v[i];
    if (threadIdx.x == Threads - 1)
        mass[blockIdx.y * gridDim.x + blockIdx.x] = v[Items - 1];
}

__device__ unsigned lower_bound_mass(const double *cdf, unsigned n, double goal)
{
    unsigned lo = 0, hi = n - 1;
    while (lo < hi) {
        const unsigned mid = (lo + hi) / 2;
        if (cdf[mid] < goal) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ unsigned locate(const double *cdf, const double *ends, unsigned chunks,
                           unsigned keep, double goal, double &boundary)
{
    const unsigned tile = lower_bound_mass(ends, chunks, goal);
    const double base = tile ? ends[tile - 1] : 0;
    const unsigned start = tile * Chunk;
    const unsigned i = start + lower_bound_mass(cdf + start, min(Chunk, keep - start), goal - base);
    boundary = base + cdf[i];
    return i;
}

/* Counter-based SplitMix64: one uniform variate per output position, not
 * per physical slot. Branch count, rejection and tail width consume no RNG. */
__device__ double uniform(uint64_t seed, uint64_t index)
{
    uint64_t x = seed + (index + 1) * 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (double(x >> 32) + 0.5) * 0x1p-32;
}

__global__ void draw(const double *cdf, const double *mass, const unsigned *ranked,
                     unsigned vocab, unsigned keep, unsigned chunks, float p,
                     const OcDraftTree *tree, unsigned step, uint64_t seed, unsigned *tokens)
{
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    double v = tid < chunks ? mass[row * chunks + tid] : 0;
    __shared__ Scan::TempStorage storage;
    __shared__ double ends[Threads];
    Scan(storage).InclusiveSum(v, v);
    ends[tid] = v;
    __syncthreads();
    if (tid) return;
    cdf += row * vocab;
    double total = ends[chunks - 1];
    /* Include the token crossing p, then renormalize the retained mass. */
    if (p < 1.f) locate(cdf, ends, chunks, keep, total * p, total);
    const unsigned pos = step + (tree ? tree->depth[row] : 0);
    const unsigned idx = locate(cdf, ends, chunks, keep, total * uniform(seed, pos), total);
    tokens[row] = ranked[row * vocab + idx];
}
} // namespace

struct OcTargetSampler {
    cudaStream_t stream;
    unsigned vocab, rows;
    float *sorted;
    unsigned *indices, *ranked, *offsets;
    size_t bytes;
    void *scratch;
};

static cudaError_t rank_logits(OcTargetSampler *s, const float *logits, unsigned rows, size_t &bytes)
{
    return cub::DeviceSegmentedRadixSort::SortPairsDescending(s->scratch, bytes,
        logits, s->sorted, (const unsigned *)s->indices, s->ranked, rows * s->vocab,
        rows, s->offsets, s->offsets + 1, 0, 32, s->stream);
}

void oc_target_sampler_free(OcTargetSampler *s)
{
    if (!s) return;
    cudaFree(s->scratch);
    cudaFree(s->sorted);
    free(s);
}

OcError oc_target_sampler_create(OcTargetSampler **out, unsigned vocab, unsigned rows,
                                 cudaStream_t stream)
{
    if (!vocab || vocab > Threads * Chunk || !rows || rows > OC_DRAFT_SLOTS)
        return OC_ERR_INVALID_ARG;
    OcTargetSampler *s = (OcTargetSampler *)calloc(1, sizeof(*s));
    if (!s) return OC_ERR_OOM;
    s->vocab = vocab;
    s->rows = rows;
    s->stream = stream;
    const unsigned count = rows * vocab;
    if (cudaMalloc(&s->sorted, (3 * count + rows + 1) * sizeof(float)) != cudaSuccess) {
        free(s);
        return OC_ERR_OOM;
    }
    s->indices = (unsigned *)(s->sorted + count);
    s->ranked = s->indices + count;
    s->offsets = s->ranked + count;
    /* Radix sort and CDF scans use the same storage in stream order. */
    if (rank_logits(s, nullptr, rows, s->bytes) != cudaSuccess) {
        oc_target_sampler_free(s);
        return OC_ERR_BACKEND;
    }
    s->bytes = std::max(s->bytes, (count + rows * Threads) * sizeof(double));
    if (cudaMalloc(&s->scratch, s->bytes) != cudaSuccess) {
        oc_target_sampler_free(s);
        return OC_ERR_OOM;
    }
    init_indices<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
        s->indices, s->offsets, vocab, rows);
    if (cudaGetLastError() != cudaSuccess) {
        oc_target_sampler_free(s);
        return OC_ERR_BACKEND;
    }
    *out = s;
    return OC_OK;
}

OcError oc_target_sample(OcTargetSampler *s, const float *logits, unsigned rows,
                         const OcDraftTree *tree, unsigned step, float temperature,
                         unsigned top_k, float top_p, uint64_t seed, uint32_t *tokens)
{
    if (!rows || rows > s->rows) return OC_ERR_INVALID_ARG;
    const unsigned keep = top_k ? std::min(top_k, s->vocab) : s->vocab;
    const unsigned chunks = (keep + Chunk - 1) / Chunk;
    size_t bytes = s->bytes;
    if (rank_logits(s, logits, rows, bytes) != cudaSuccess) return OC_ERR_BACKEND;
    double *cdf = (double *)s->scratch, *mass = cdf + rows * s->vocab;
    cdf_chunks<<<dim3(chunks, rows), Threads, 0, s->stream>>>(
        s->sorted, s->vocab, keep, temperature, cdf, mass);
    draw<<<rows, Threads, 0, s->stream>>>(cdf, mass, s->ranked, s->vocab, keep,
        chunks, top_p, tree, step, seed, tokens);
    return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
}
