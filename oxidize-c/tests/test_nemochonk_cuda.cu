#include "oxidize/nemochonk_cuda.h"
extern "C" {
#include "oxidize/nemochonk.h"
}

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr int heads = OC_NEMOCHONK_GDP_HEADS;
constexpr int dk = OC_NEMOCHONK_GDP_DK;
constexpr int dv = OC_NEMOCHONK_GDP_DV;
constexpr int steps = OC_NEMOCHONK_GDP_STEPS;

void check(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

struct Buffer {
    float *ptr = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&ptr, count * sizeof(float)), "cudaMalloc"); }
    ~Buffer() { check(cudaFree(ptr), "cudaFree"); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;

    void upload(const std::vector<float> &src)
    {
        check(cudaMemcpy(ptr, src.data(), src.size() * sizeof(float),
                         cudaMemcpyHostToDevice), "upload");
    }

    void download(std::vector<float> &dst) const
    {
        check(cudaMemcpy(dst.data(), ptr, dst.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "download");
    }
};

void compare(const char *scenario, int token, const char *tensor,
             const std::vector<float> &cpu, const std::vector<float> &gpu)
{
    for (size_t i = 0; i < cpu.size(); ++i) {
        const float tolerance = 2.0e-6f + 2.0e-5f * std::fabs(cpu[i]);
        if (!(std::fabs(cpu[i] - gpu[i]) <= tolerance)) {
            std::fprintf(stderr, "%s token %d %s[%zu]: CPU %.9g, CUDA %.9g\n",
                         scenario, token, tensor, i, cpu[i], gpu[i]);
            std::exit(EXIT_FAILURE);
        }
    }
}

float sample(int index, int salt)
{
    // Deterministic non-symmetric patterns over heads, rows, keys and steps.
    const unsigned x = (static_cast<unsigned>(index) + 1237u * salt) * 2654435761u;
    return (static_cast<int>(x >> 24) - 128) / 128.0f;
}

void normalize(float *x)
{
    float norm2 = 0.0f;
    for (int j = 0; j < dk; ++j)
        norm2 += x[j] * x[j];
    const float inv_norm = 1.0f / std::sqrt(norm2);
    for (int j = 0; j < dk; ++j)
        x[j] *= inv_norm;
}

void run_case(const char *name, int tokens, bool dense, bool layout)
{
    std::vector<float> state(heads * dv * dk), actual_state(state.size());
    std::vector<float> q(heads * dk), keys(heads * steps * dk);
    std::vector<float> values(heads * steps * dv), beta(heads * steps), decay(heads);
    std::vector<float> out(heads * dv), actual_out(out.size());
    Buffer d_state(state.size()), d_q(q.size()), d_keys(keys.size()), d_values(values.size());
    Buffer d_beta(beta.size()), d_decay(decay.size()), d_out(out.size());

    if (layout) {
        for (int h = 0; h < heads; ++h)
            for (int s = 0; s < steps; ++s) {
                const int row = (7 * h + 11 * s) % dv;
                const int col = (13 * h + 17 * s) % dk;
                const int hs = h * steps + s;
                state[(h * dv + row) * dk + col] = -0.5f;
                q[h * dk + col] = 1.0f;
                keys[hs * dk + col] = 1.0f;
                values[hs * dv + row] = 0.125f * (1 + h + s);
                beta[hs] = 0.2f * (s + 1);
            }
        for (int h = 0; h < heads; ++h)
            normalize(q.data() + h * dk);
    }
    d_state.upload(state);

    for (int t = 0; t < tokens; ++t) {
        if (dense) {
            for (int i = 0; i < heads * dk; ++i)
                q[i] = sample(i, 1 + t);
            for (int i = 0; i < heads * steps * dk; ++i)
                keys[i] = sample(i, 7 + t);
            for (int i = 0; i < heads * steps * dv; ++i)
                values[i] = sample(i, 13 + t);
            for (int h = 0; h < heads; ++h)
                normalize(q.data() + h * dk);
            for (int hs = 0; hs < heads * steps; ++hs) {
                normalize(keys.data() + hs * dk);
                beta[hs] = 0.4f + 0.35f * sample(hs, 19 + t);
            }
        }

        const float scale = (t % 2 == 0 ? 0.125f : -0.25f);
        for (int h = 0; h < heads; ++h) {
            decay[h] = 0.25f + 0.125f * ((h + t) % 6);
            if (oc_nemochonk_gdp_step(state.data() + h * dv * dk, q.data() + h * dk,
                                      keys.data() + h * steps * dk, values.data() + h * steps * dv,
                                      beta.data() + h * steps, decay[h], scale,
                                      dk, dv, steps, out.data() + h * dv) != OC_OK)
                std::exit(EXIT_FAILURE);
        }

        d_q.upload(q);
        d_keys.upload(keys);
        d_values.upload(values);
        d_beta.upload(beta);
        d_decay.upload(decay);
        check(cudaMemset(d_out.ptr, 0xff, out.size() * sizeof(float)), "poison output");
        check(oc_cuda_nemochonk_gdp_step(d_state.ptr, d_q.ptr, d_keys.ptr, d_values.ptr,
                                         d_beta.ptr, d_decay.ptr, scale, d_out.ptr, nullptr),
              "launch GDP");
        check(cudaDeviceSynchronize(), "run GDP");
        d_state.download(actual_state);
        d_out.download(actual_out);
        compare(name, t, "state", state, actual_state);
        compare(name, t, "output", out, actual_out);
    }
    std::fprintf(stderr, "NemoChonk CUDA GDP: %s OK\n", name);
}
}

int main()
{
    run_case("all-zero", 1, false, false);
    run_case("per-head/step layout and nonzero initial state", 1, false, true);
    run_case("dense ordered updates and recurrent state", 3, true, false);
    return EXIT_SUCCESS;
}
