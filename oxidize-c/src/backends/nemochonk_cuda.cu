#include "oxidize/nemochonk_cuda.h"
#include <cuda_runtime.h>

namespace {
constexpr int dk = OC_NEMOCHONK_GDP_DK;
constexpr int dv = OC_NEMOCHONK_GDP_DV;
constexpr int steps = OC_NEMOCHONK_GDP_STEPS;
constexpr int cols = 8;  // Adjacent lanes access adjacent keys within a row.
constexpr int rows = 8;  // Two warps, four independent rows per warp.

__device__ float row_sum(float x)
{
    for (int stride = cols / 2; stride > 0; stride /= 2)
        x += __shfl_xor_sync(0xffffffffu, x, stride, cols);
    return x;
}

__global__ void gdp_step(float *__restrict__ state, const float *__restrict__ q,
                         const float *__restrict__ keys, const float *__restrict__ values,
                         const float *__restrict__ beta, const float *__restrict__ decay,
                         float query_scale, float *__restrict__ output)
{
    const int head = blockIdx.x;
    const int i = blockIdx.y * rows + threadIdx.y;
    const int lane = threadIdx.x;
    float *row = state + (head * dv + i) * dk;
    const float *head_q = q + head * dk;
    const float *head_k = keys + head * steps * dk;
    const float *head_v = values + head * steps * dv;
    const float *head_beta = beta + head * steps;
    const float d = decay[head];

    // Keep each row in registers across the ordered updates.
    float r[dk / cols];
    float key[dk / cols];
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < dk / cols; ++j) {
        const int c = j * cols + lane;
        r[j] = row[c] * d;
        key[j] = head_k[c];
        dot += r[j] * key[j];
    }

    #pragma unroll
    for (int s = 0; s < steps; ++s) {
        const float delta = head_beta[s] * (head_v[s * dv + i] - row_sum(dot));
        const float *next = (s + 1 == steps) ? head_q : head_k + (s + 1) * dk;
        dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < dk / cols; ++j) {
            const int c = j * cols + lane;
            r[j] += delta * key[j];
            key[j] = next[c];
            dot += r[j] * key[j];
            if (s + 1 == steps)
                row[c] = r[j];
        }
    }
    const float result = row_sum(dot);
    if (lane == 0)
        output[head * dv + i] = query_scale * result;
}
}

cudaError_t oc_cuda_nemochonk_gdp_step(float *state, const float *q,
                                      const float *keys, const float *values,
                                      const float *beta, const float *decay,
                                      float query_scale, float *output,
                                      cudaStream_t stream)
{
    if (!state || !q || !keys || !values || !beta || !decay || !output)
        return cudaErrorInvalidValue;
    gdp_step<<<dim3(OC_NEMOCHONK_GDP_HEADS, dv / rows), dim3(cols, rows), 0, stream>>>(
        state, q, keys, values, beta, decay, query_scale, output);
    return cudaGetLastError();
}
