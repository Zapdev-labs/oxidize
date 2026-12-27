#pragma once

#include "oxidize/cuda_exl3.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

/* A 16-position A16 projection may exchange its transformed input between
 * GPUs. Every 128-feature block occupies 16 * 128 consecutive halves. */
namespace exl3_fragments {
/* Scratch holds 2 * 16 * gate.input_dim halves. Both destinations receive
 * the same down input. Initialize one arrival counter per 128 columns to
 * zero once; consecutive expansions on the same stream reuse the counters. */
OcError expand(const OcCudaExl3Mat &gate, const OcCudaExl3Mat &up,
               const __half *down_scale, const float *x, float *a, float *b,
               __half *scratch, __half *local, __half *peer, unsigned *arrivals,
               cudaStream_t stream);
OcError prepare(const float *input, const __half *scale, unsigned width,
                __half *fragments, cudaStream_t stream);
OcError project_peer(const OcCudaExl3Mat &w, const __half *fragments, float *tmp,
                     float *peer, unsigned stride, cudaStream_t stream);
OcError project_attention(const OcCudaExl3Mat &w, const float *input, const float *gate,
                          float *out, __half *scratch, cudaStream_t stream);
OcError project(const OcCudaExl3Mat &w, const __half *fragments,
                float *out, unsigned stride, cudaStream_t stream);
}
