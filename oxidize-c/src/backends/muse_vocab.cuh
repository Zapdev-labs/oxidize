#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace muse_vocab {

struct Entry {
    float score;
    int token;
};

/* A split head contributes 16 of the 32 lists from each GPU. Each shard
 * starts on a stripe boundary, preserving lane order for equal scores. */
template<int K>
static __global__ void partition(const float *logits, unsigned n, unsigned pad,
                                 Entry *lists, unsigned first = 0)
{
    const float *row = logits + (size_t)blockIdx.y * pad;
    Entry *list = lists + (blockIdx.y * 32 + blockIdx.x) * K;
    Entry local[K];
    #pragma unroll
    for (int j = 0; j < K; ++j) local[j] = {-INFINITY, 0};
    for (unsigned i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        float v = row[i];
        if (v > local[K - 1].score) {
            int j = K - 1;
            while (j && v > local[j - 1].score) {
                local[j] = local[j - 1];
                --j;
            }
            local[j] = {v, (int)(first + i)};
        }
    }

    __shared__ Entry heads[8];
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int k = 0; k < K; ++k) {
        Entry best = local[0];
        #pragma unroll
        for (int off = 16; off; off >>= 1) {
            float score = __shfl_down_sync(~0u, best.score, off);
            int token = __shfl_down_sync(~0u, best.token, off);
            if (score > best.score) best = {score, token};
        }
        if (!lane) heads[warp] = best;
        __syncthreads();
        if (!threadIdx.x) {
            for (unsigned w = 1; w < 8; ++w)
                if (heads[w].score > best.score) best = heads[w];
            list[k] = heads[0] = best;
        }
        if (k + 1 == K) break;
        __syncthreads();
        if (local[0].token == heads[0].token) {
            #pragma unroll
            for (int j = 0; j < K - 1; ++j) local[j] = local[j + 1];
            local[K - 1] = {-INFINITY, 0};
        }
        __syncthreads();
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
