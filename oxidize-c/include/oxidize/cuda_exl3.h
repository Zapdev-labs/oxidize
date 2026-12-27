#ifndef OXIDIZE_CUDA_EXL3_H
#define OXIDIZE_CUDA_EXL3_H
#include <stddef.h>
#include <stdint.h>
#include "oxidize/error.h"
#include "oxidize/exl3.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Device-resident EXL3 (mul1 codebook) matrix: trellis tiles and f16
 * suh/svh scales. */
typedef struct OcCudaExl3Mat {
    const void *trellis;
    const void *suh_h;
    const void *svh_h;
    size_t input_dim;
    size_t output_dim;
    unsigned bits_twice;
    unsigned codebook;
    unsigned strips; /* Aligned mul1 uploads: four interleaved K slices per strip. */
} OcCudaExl3Mat;

/* out[M, N] = W @ in[M, K] with EXL3 trellis weights and the suh/svh
 * Hadamard transforms. M is processed in chunks of 16; d_in_scratch must
 * hold 16*K floats aligned to 16 bytes. Input/output strides count floats. */
OcError oc_cuda_exl3_gemm_multi(const OcCudaExl3Mat *w,
                                const float *d_in, size_t in_stride,
                                float *d_out, size_t out_stride,
                                size_t M, void *stream,
                                float *d_in_scratch);
/* Native A16: round transformed activations to half, accumulate in float.
 * Same reduction order from one token to a wide verify or prefill tile.
 * Scratch: input_dim * round_up(M, 64) halfs, 1 <= M <= 256. */
OcError oc_cuda_exl3_gemm_a16(const OcCudaExl3Mat *w,
                               const float *in, size_t in_stride,
                               float *out, size_t out_stride,
                               unsigned rows, void *scratch, void *stream);
OcError oc_cuda_exl3_upload(const OcExl3Matrix *m, OcCudaExl3Mat *out);
void oc_cuda_exl3_free(OcCudaExl3Mat *m);
#ifdef __cplusplus
}
#endif
#endif
