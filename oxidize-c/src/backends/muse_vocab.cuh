#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace muse_vocab {

struct Entry {
    float score;
    int token;
};

/* The lowest lane wins ties. Load the lanes in the bit-reversed order of
 * the original shfl-down reduction so the first tied token is unchanged. */
static __device__ __forceinline__ int winner(float score)
{
    float peak = score;
    #pragma unroll
    for (int off = 16; off; off >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, off));
    return __ffs(__ballot_sync(~0u, score == peak)) - 1;
}

/* A split head contributes 16 of the 32 lists from each GPU. Each shard
 * starts on a stripe boundary, preserving lane order for equal scores. */
template<int K>
static __global__ void partition(const float *logits, unsigned n, unsigned pad,
                                 Entry *lists, unsigned first = 0)
{
    const float *row = logits + (size_t)blockIdx.y * pad;
    Entry *list = lists + (blockIdx.y * 32 + blockIdx.x) * K;
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned base = blockIdx.x * 256 + warp * 32 + (__brev(lane) >> 27);
    unsigned step = gridDim.x * 256;
    /* The 202K head needs 25 values per lane. Keep an unsorted stripe in
     * registers; only the winning entry is removed on each iteration. */
    constexpr unsigned cap = 32;
    bool cached = K > 1 && n <= cap * step;
    float stripe[cap];
    if (cached) {
        #pragma unroll
        for (unsigned j = 0; j < cap; ++j)
            stripe[j] = base + j * step < n ? row[base + j * step] : -INFINITY;
    }
    __shared__ Entry heads[8][K];
    Entry best = {-INFINITY, 0};
    bool advance = true;
    for (int k = 0; k < K; ++k) {
        unsigned index = 0;
        if (cached) {
            float peak = -INFINITY;
            #pragma unroll
            for (unsigned j = 0; j < cap; ++j) {
                if (stripe[j] > peak) index = j;
                peak = fmaxf(peak, stripe[j]);
            }
            best = {peak, (int)(base + index * step)};
        } else if (advance) {
            /* Argmax needs one read. For larger vocabularies rescan only
             * the lane whose previous winner has already been consumed. */
            Entry next = {-INFINITY, 0};
            for (unsigned i = base; i < n; i += step) {
                float v = row[i];
                if ((!k || v < best.score || (v == best.score && i > (unsigned)best.token)) &&
                    v > next.score)
                    next = {v, (int)i};
            }
            best = next;
        }
        advance = lane == winner(best.score);
        if (advance) heads[warp][k] = {best.score, (int)first + best.token};
        if (cached) {
            #pragma unroll
            for (unsigned j = 0; j < cap; ++j)
                if (advance && index == j) stripe[j] = -INFINITY;
        }
    }
    __syncthreads();
    if (warp) return;
    unsigned cursor = 0;
    for (int k = 0; k < K; ++k) {
        Entry top = lane < 8 ? heads[lane][cursor] : Entry{-INFINITY, 0};
        if (lane == winner(top.score)) {
            list[k] = top;
            ++cursor;
        }
    }
}

/* Ties used to prefer the first warp, then the bit-reversed lane order
 * of the shfl-down reduction, then the earlier token in that lane. */
static __device__ __forceinline__ bool earlier(int a, int b)
{
    unsigned x = (a & 224) | (__brev((unsigned)a) >> 27);
    unsigned y = (b & 224) | (__brev((unsigned)b) >> 27);
    return x == y ? a < b : x < y;
}

template<int K>
static __global__ void merge(const Entry *lists, float *values, int32_t *ids)
{
    unsigned lane = threadIdx.x;
    const Entry *list = lists + (blockIdx.x * 32 + lane) * K;
    unsigned cursor = 0;
    for (int k = 0; k < K; ++k) {
        Entry head = list[cursor], best = head;
        #pragma unroll
        for (int off = 16; off; off >>= 1) {
            float score = __shfl_down_sync(~0u, best.score, off);
            int token = __shfl_down_sync(~0u, best.token, off);
            if (score > best.score || (score == best.score && earlier(token, best.token)))
                best = {score, token};
        }
        if (!lane) {
            ids[blockIdx.x * K + k] = best.token;
            if (values) values[blockIdx.x * K + k] = best.score;
        }
        int winner = __shfl_sync(~0u, best.token, 0);
        cursor += winner == head.token;
    }
}

/* The completed lm_head projection lends its scratch for rows * 32 * K entries. */
template<int K>
static void select(const float *logits, unsigned n, unsigned pad, unsigned rows,
                   void *scratch, float *values, int32_t *ids, cudaStream_t stream)
{
    Entry *lists = static_cast<Entry *>(scratch);
    partition<K><<<dim3(32, rows), 256, 0, stream>>>(logits, n, pad, lists);
    merge<K><<<rows, 32, 0, stream>>>(lists, values, ids);
}

} // namespace muse_vocab
