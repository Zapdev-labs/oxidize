/* make cuda-test-muse CUDA_ARCHS=89
 * Check trellis wraparound, partial MMA tiles and multiple 16-row chunks
 * against the CPU decoder, with unaligned strides and output canaries. */
#include "oxidize/cuda_exl3.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
    std::exit(1); \
} } while (0)

/* Reject any width-dependent rounding: a speculative target row must
 * produce exactly the same output as a single-row call. */
static void check_a16(const OcCudaExl3Mat &gpu, const float *dx, float *dy,
                        float *scratch, unsigned xs, unsigned ys,
                        const std::vector<float> &reference)
{
    std::vector<float> solo(reference.size()), batch(reference.size());
    for (unsigned m = 0; m < 256; ++m)
        CHECK(oc_cuda_exl3_gemm_a16(&gpu, dx + m * xs, xs, dy + m * ys, ys, 1, scratch) == OC_OK);
    CHECK(cudaMemcpy(solo.data(), dy, solo.size()*sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (unsigned n : {2, 8, 9, 16, 17, 32, 33, 64, 65, 128, 251, 256}) {
        CHECK(cudaMemset(dy, 0xff, batch.size()*sizeof(float)) == cudaSuccess);
        CHECK(oc_cuda_exl3_gemm_a16(&gpu, dx, xs, dy, ys, n, scratch) == OC_OK);
        CHECK(cudaMemcpy(batch.data(), dy, batch.size()*sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        double err = 0, norm = 0;
        for (size_t i = 0; i < batch.size(); ++i) {
            if (i % ys >= gpu.output_dim || i / ys >= n) {
                CHECK(std::isnan(batch[i]));
                continue;
            }
            CHECK(solo[i] == batch[i]);
            double diff = batch[i] - reference[i];
            err += diff * diff;
            norm += reference[i] * reference[i];
        }
        CHECK(std::sqrt(err / norm) < 0.0004);
    }
}

int main()
{
    constexpr unsigned K = 384, N = 640, M = 256, xs = K + 3, ys = N + 5;
    std::mt19937 rng(73);
    std::vector<float> x(xs * M), y(ys * M), reference(ys * M), su(K), sv(N);
    for (auto &v : x) v = (int(rng() % 2049) - 1024) / 512.f;
    for (auto &v : su) v = rng() % 2 ? -0.875f : 0.5f;
    for (auto &v : sv) v = rng() % 2 ? -0.0625f : 0.125f;
    float *dx, *dy, *scratch;
    CHECK(cudaMalloc(&dx, x.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&dy, y.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&scratch, 128 * K * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    for (unsigned b : {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}) {
        std::vector<uint8_t> trellis(K * N * b / 16);
        for (auto &v : trellis) v = static_cast<uint8_t>(rng());
        OcExl3Matrix cpu = {};
        cpu.input_dim = K;
        cpu.output_dim = N;
        cpu.bits_twice = b;
        cpu.codebook = 2;
        cpu.packed = trellis.data();
        cpu.packed_size = trellis.size();
        cpu.suh = su.data();
        cpu.svh = sv.data();
        OcCudaExl3Mat gpu = {};
        CHECK(oc_cuda_exl3_upload(&cpu, &gpu) == OC_OK);
        CHECK(oc_exl3_matmul(&cpu, x.data(), xs, reference.data(), ys, M) == OC_OK);
        check_a16(gpu, dx, dy, scratch, xs, ys, reference);
        for (unsigned rows : {1, 3, 8, 9, 15, 16, 17, 32, 33}) {
            CHECK(cudaMemset(dy, 0xff, y.size() * sizeof(float)) == cudaSuccess);
            CHECK(oc_cuda_exl3_gemm_multi(&gpu, dx, xs, dy, ys, rows, nullptr, scratch) == OC_OK);
            CHECK(cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            double err = 0, norm = 0;
            for (size_t i = 0; i < y.size(); ++i) {
                if (i % ys >= N || i / ys >= rows) {
                    CHECK(std::isnan(y[i]));
                    continue;
                }
                double diff = y[i] - reference[i];
                err += diff * diff;
                norm += reference[i] * reference[i];
            }
            double rms = std::sqrt(err / norm);
            if (!(rms < 1e-5)) {
                std::fprintf(stderr, "bits_twice=%u rows=%u relative RMS=%g\n", b, rows, rms);
                return 1;
            }
        }
        oc_cuda_exl3_free(&gpu);
    }
    CHECK(cudaFree(dx) == cudaSuccess);
    CHECK(cudaFree(dy) == cudaSuccess);
    CHECK(cudaFree(scratch) == cudaSuccess);
    std::puts("EXL3 CUDA parity: PASS");
    return 0;
}
