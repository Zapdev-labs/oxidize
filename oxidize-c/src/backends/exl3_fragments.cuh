#pragma once

#include "oxidize/cuda_exl3.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

/* A 16-position A16 projection may exchange its transformed input between
 * GPUs. Every 128-feature block occupies 16 * 128 consecutive halves. */
namespace exl3_fragments {
OcError expand(const OcCudaExl3Mat &gate, const OcCudaExl3Mat &up,
               const __half *down_scale, const float *x, float *a, float *b,
               __half *scratch, __half *fragments, cudaStream_t stream);
OcError prepare(const float *input, const __half *scale, unsigned width,
                __half *fragments, cudaStream_t stream);
OcError project(const OcCudaExl3Mat &w, const __half *fragments,
                float *out, unsigned stride, cudaStream_t stream);
}
