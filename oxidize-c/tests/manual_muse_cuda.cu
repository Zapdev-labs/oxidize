/* make cuda-test-muse CUDA_ARCHS=89
 * Check trellis wraparound, partial MMA tiles and multiple 16-row chunks
 * against the CPU decoder, with unaligned strides and output canaries. */
#include "oxidize/cuda_exl3.h"
#include "oxidize/cuda_muse.h"
#include "../src/backends/exl3_fragments.cuh"
#include "../src/backends/muse_attention.cuh"
#include "../src/backends/muse_vocab.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <random>
#include <string>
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
        CHECK(oc_cuda_exl3_gemm_a16(&gpu, dx + m * xs, xs, dy + m * ys, ys, 1, scratch, nullptr) == OC_OK);
    CHECK(cudaMemcpy(solo.data(), dy, solo.size()*sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    /* Existing arenas may start at an 8-byte offset from a vector boundary. */
    CHECK(oc_cuda_exl3_gemm_a16(&gpu, dx, xs, dy, ys, 16, scratch + 2, nullptr) == OC_OK);
    CHECK(cudaMemcpy(batch.data(), dy, 16 * ys * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (unsigned row = 0; row < 16; ++row)
        for (unsigned col = 0; col < gpu.output_dim; ++col)
            CHECK(batch[row * ys + col] == solo[row * ys + col]);
    for (unsigned n : {2, 8, 9, 16, 17, 24, 25, 32, 33, 64, 65, 128, 251, 256}) {
        CHECK(cudaMemset(dy, 0xff, batch.size()*sizeof(float)) == cudaSuccess);
        CHECK(oc_cuda_exl3_gemm_a16(&gpu, dx, xs, dy, ys, n, scratch, nullptr) == OC_OK);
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

/* A target miss on the first-ranked child can still take its sibling and
 * continue. The rejected sibling must not contribute either keys or values. */
template<unsigned Tiles>
static void check_tree(bool ring)
{
    muse_tree::Lattice draft = {};
    for (auto &step : draft.score)
        for (auto &parent : step)
            for (auto &score : parent) score = -100;
    draft.score[0][0][0] = 3;
    draft.score[0][0][1] = 2;
    draft.score[1][1][3] = 0;
    draft.token[0][0] = 42;
    draft.token[0][1] = 43;
    draft.token[1][3] = 55;
    constexpr unsigned span = Tiles * 16, base = 4 * span - 2, rows = 4, heads = 16, dim = 128;
    uint32_t tokens[rows] = {11}, next[rows] = {43, 999, 55, 77};
    muse_tree::Tree tree;
    tree.build(draft, base, rows, tokens);
    CHECK(tree.size == rows && tokens[1] == 42 && tokens[2] == 43 && tokens[3] == 55);
    muse_tree::Path path;
    CHECK(tree.follow(tokens, next, &path) == 3);
    CHECK(next[0] == 43 && next[1] == 55 && next[2] == 77);
    CHECK(path.row[0] == 0 && path.row[1] == 2 && path.row[2] == 3);
    next[0] = 37;
    CHECK(tree.follow(tokens, next, &path) == 1 && next[0] == 37);

    const unsigned cap = ring ? 4 * span : 4 * span + 8, window = ring ? span + 11 : 0;
    constexpr unsigned parts = 5, stride = heads * dim;
    const float scale = 1.f / std::sqrt(float(dim));
    std::mt19937 rng(17);
    std::vector<float> q(rows * stride), got(q.size()), ref(stride);
    std::vector<__half> k(cap * dim), v(cap * dim);
    for (auto &x : q) x = (int(rng() % 101) - 50) / 40.f;
    for (auto &x : k) x = __float2half((int(rng() % 51) - 25) / 20.f);
    for (auto &x : v) x = __float2half((int(rng() % 51) - 25) / 20.f);

    float *dq, *out;
    __half *dk, *dv;
    AttnPartial *scratch;
    muse_tree::Layout *layout;
    CHECK(cudaMalloc(&layout, sizeof(*layout)) == cudaSuccess);
    CHECK(cudaMalloc(&dq, q.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&out, got.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&dk, k.size() * sizeof(__half)) == cudaSuccess);
    CHECK(cudaMalloc(&dv, v.size() * sizeof(__half)) == cudaSuccess);
    CHECK(cudaMalloc(&scratch, parts * heads * rows * sizeof(*scratch)) == cudaSuccess);
    CHECK(cudaMemcpy(layout, &tree.layout, sizeof(*layout), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(dq, q.data(), q.size()*sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    auto upload = [&](const std::vector<__half> &keys, const std::vector<__half> &values) {
        CHECK(cudaMemcpy(dk, keys.data(), keys.size()*sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(dv, values.data(), values.size()*sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess);
    };
    upload(k, v);
    unsigned shared = ring ? 0 : 3;
    if (shared)
        muse_attention::partials<4><<<dim3(1, 1, shared), 128>>>(
            dq, dk, dv, layout->pos, cap, heads, 1, 0, false, false,
            scale, span, scratch, nullptr, layout->pos, parts, 0);
    muse_attention::partials<1><<<dim3(rows, 1, parts-shared), 32>>>(
        dq, dk, dv, layout->pos, cap, heads, 1, window, ring, false,
        scale, span, scratch, layout->path, layout->pos, parts, shared);
    muse_attention::merge<<<rows*heads, 256>>>(scratch, parts, out);
    CHECK(cudaMemcpy(got.data(), out, got.size()*sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    muse_attention::partials<1, true><<<dim3(rows, 1, parts), 32>>>(
        dq, dk, dv, layout->pos, cap, heads, 1, window, ring, false,
        scale, span, scratch, layout->path, layout->pos, parts, 0);
    muse_attention::merge<<<rows*heads, 256>>>(scratch, parts, out);
    std::vector<float> pipelined(got.size());
    CHECK(cudaMemcpy(pipelined.data(), out, got.size()*sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(pipelined == got);
    /* The selected path wraps a physical slot; all extra splits are empty.
     * Poison scratch so stale mass cannot make an empty split look valid. */
    CHECK(cudaMemset(scratch, 0xff, parts * heads * rows * sizeof(*scratch)) == cudaSuccess);
    muse_attention::scan<Tiles><<<dim3(rows, 1, parts), 256>>>(
        dq, dk, dv, layout->pos, cap, heads, 1, window, scale,
        scratch, layout->path, parts, 0);
    muse_attention::merge<<<rows*heads, 256>>>(scratch, parts, out);
    CHECK(cudaMemcpy(pipelined.data(), out, got.size()*sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(pipelined == got);
    for (unsigned row = 0; row < rows; ++row) {
        auto keys = k, values = v;
        unsigned depth = tree.layout.pos[row] - base;
        for (unsigned i = 1; i <= depth; ++i) {
            unsigned src = (base + tree.layout.path[row].row[i]) % cap;
            unsigned dst = (base + i) % cap;
            memcpy(&keys[dst*dim], &k[src*dim], dim*sizeof(__half));
            memcpy(&values[dst*dim], &v[src*dim], dim*sizeof(__half));
        }
        upload(keys, values);
        muse_attention::partials<1><<<dim3(1, 1, parts), 32>>>(
            dq + row*stride, dk, dv, layout->pos + row, cap, heads, 1, window,
            ring, false, scale, span, scratch, nullptr, layout->pos, parts, 0);
        muse_attention::merge<<<heads, 256>>>(scratch, parts, out);
        CHECK(cudaMemcpy(ref.data(), out, stride*sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (unsigned i = 0; i < stride; ++i) CHECK(ref[i] == got[row*stride+i]);
    }
    CHECK(cudaFree(layout) == cudaSuccess);
    CHECK(cudaFree(dq) == cudaSuccess);
    CHECK(cudaFree(dk) == cudaSuccess);
    CHECK(cudaFree(dv) == cudaSuccess);
    CHECK(cudaFree(out) == cudaSuccess);
    CHECK(cudaFree(scratch) == cudaSuccess);
}

/* Equal maxima cross partitions, lanes, warps and a second 8192-token
 * stripe. The second row's best tokens all come from one partition. */
static void check_vocab(unsigned n)
{
    constexpr unsigned k = 16;
    unsigned pad = (n + 127) / 128 * 128;
    std::vector<float> x(2 * pad, -10.f);
    const int tied[] = {256, 8192, 16, 8208, 8, 4, 2, 1, 32, 64};
    for (int i : tied) x[i] = 40.f;
    for (unsigned j = 0; j < k; ++j) {
        x[500 + j] = 30.f - j;
        x[pad + 200 + j] = 20.f + j;
    }
    x[n] = x[pad + n] = 100.f;
    float *logits, *values;
    int32_t *ids;
    muse_vocab::Entry *scratch;
    CHECK(cudaMalloc(&logits, x.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&values, 2 * k * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&ids, 2 * k * sizeof(int32_t)) == cudaSuccess);
    CHECK(cudaMalloc(&scratch, 2 * 32 * k * sizeof(*scratch)) == cudaSuccess);
    CHECK(cudaMemcpy(logits, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    int32_t got[2 * k];
    float scores[2 * k];
    muse_vocab::select<1>(logits, n, pad, 2, scratch, nullptr, ids, nullptr);
    CHECK(cudaMemcpy(got, ids, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(got[0] == tied[0] && got[1] == 215);
    muse_vocab::select<k>(logits, n, pad, 2, scratch, values, ids, nullptr);
    CHECK(cudaMemcpy(got, ids, sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(scores, values, sizeof(scores), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (unsigned j = 0; j < k; ++j) {
        CHECK(got[j] == (j < 10 ? tied[j] : 490 + (int)j));
        CHECK(got[k + j] == 215 - (int)j);
        CHECK(scores[j] == x[got[j]] && scores[k + j] == x[pad + got[k + j]]);
    }
    /* Preserve the reference tie order when equal maxima span both shards. */
    constexpr unsigned split = 4096;
    muse_vocab::partition<k><<<dim3(16, 2), 256>>>(logits, split, pad, scratch);
    muse_vocab::partition<k><<<dim3(16, 2), 256>>>(
        logits + split, n - split, pad, scratch + 16 * k, split);
    muse_vocab::merge<k><<<2, 32>>>(scratch, values, ids);
    int32_t merged[2 * k];
    CHECK(cudaMemcpy(merged, ids, sizeof(merged), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (unsigned j = 0; j < 2 * k; ++j) CHECK(merged[j] == got[j]);
    CHECK(cudaFree(scratch) == cudaSuccess);
    CHECK(cudaFree(ids) == cudaSuccess);
    CHECK(cudaFree(values) == cudaSuccess);
    CHECK(cudaFree(logits) == cudaSuccess);
}

static __global__ void swiglu(float *gate, const float *up)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = gate[i];
    gate[i] = (x / (1.f + expf(-x))) * up[i];
}

/* Fuse only if the exchanged fragments match the separate projections.
 * Use distinct halves of one packed matrix, including an offset scale. */
static void check_expand(OcCudaExl3Mat w, const float *x, float *y, float *scratch)
{
    unsigned width = w.output_dim / 2, rows = 16, n = rows * width;
    w.output_dim = width;
    OcCudaExl3Mat up = w;
    up.trellis = (const char *)w.trellis + width * w.input_dim * std::max(8u, w.bits_twice) / 16;
    up.svh_h = (const __half *)w.svh_h + width;
    const __half *scale = (const __half *)w.suh_h + width;
    /* A shared input need not have the same scales for both matrices. */
    std::vector<__half> scales(w.input_dim);
    for (unsigned i = 0; i < w.input_dim; ++i) scales[i] = __float2half(i % 3 ? 0.375f : -0.75f);
    __half *up_scale = nullptr, *fragments = nullptr;
    unsigned *arrivals = nullptr;
    CHECK(cudaMalloc(&up_scale, scales.size() * sizeof(__half)) == cudaSuccess);
    CHECK(cudaMemcpy(up_scale, scales.data(), scales.size() * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess);
    up.suh_h = up_scale;
    CHECK(cudaMalloc(&fragments, 2 * n * sizeof(__half)) == cudaSuccess);
    CHECK(cudaMalloc(&arrivals, width / 128 * sizeof(unsigned)) == cudaSuccess);
    std::vector<unsigned> wrap(width / 128, ~15u);
    CHECK(cudaMemcpy(arrivals, wrap.data(), wrap.size() * sizeof(unsigned), cudaMemcpyHostToDevice) == cudaSuccess);
    std::vector<uint16_t> ref(n), got(n);
    CHECK(oc_cuda_exl3_gemm_a16(&w, x, w.input_dim, y, width, rows, scratch, nullptr) == OC_OK);
    CHECK(oc_cuda_exl3_gemm_a16(&up, x, w.input_dim, y + n, width, rows, scratch, nullptr) == OC_OK);
    swiglu<<<n / 256, 256>>>(y, y + n);
    CHECK(exl3_fragments::prepare(y, scale, width, fragments, nullptr) == OC_OK);
    CHECK(cudaMemcpy(ref.data(), fragments, n * sizeof(__half), cudaMemcpyDeviceToHost) == cudaSuccess);
    /* Cross unsigned wrap and reuse the same counters. Check both outputs. */
    for (unsigned repeat = 0; repeat < 2; ++repeat) {
        CHECK(cudaMemset(fragments, 0xff, 2 * n * sizeof(__half)) == cudaSuccess);
        CHECK(cudaMemset(y, 0xff, 2 * n * sizeof(float)) == cudaSuccess);
        CHECK(exl3_fragments::expand(w, up, scale, x, y, y + n, (__half *)scratch,
                                     fragments, fragments + n, arrivals, nullptr) == OC_OK);
        for (auto *dst : {fragments, fragments + n}) {
            CHECK(cudaMemcpy(got.data(), dst, n * sizeof(__half), cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(got == ref);
        }
    }
    CHECK(cudaFree(arrivals) == cudaSuccess);
    CHECK(cudaFree(up_scale) == cudaSuccess);
    CHECK(cudaFree(fragments) == cudaSuccess);
}

/* A helper writes a column slice, not a compact output. Check both
 * neighboring shards and every row against the unsplit A16 projection. */
static void check_peer_result(const OcCudaExl3Mat &w, const float *x, float *y, float *scratch)
{
    unsigned k = w.input_dim, n = w.output_dim, stride = n + 8;
    auto *fragments = reinterpret_cast<__half *>(scratch);
    std::vector<float> ref(16 * n), got(16 * stride);
    CHECK(oc_cuda_exl3_gemm_a16(&w, x, k, y, n, 16, scratch, nullptr) == OC_OK);
    CHECK(cudaMemcpy(ref.data(), y, ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemset(y, 0xff, got.size() * sizeof(float)) == cudaSuccess);
    CHECK(exl3_fragments::prepare(x, (const __half *)w.suh_h, k, fragments, nullptr) == OC_OK);
    CHECK(exl3_fragments::project_peer(w, fragments, y + got.size(), y + 4, stride, nullptr) == OC_OK);
    CHECK(cudaMemcpy(got.data(), y, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (unsigned r = 0; r < 16; ++r) {
        for (unsigned j = 0; j < stride; ++j) {
            float v = got[r * stride + j];
            if (j < 4 || j >= n + 4) CHECK(std::isnan(v));
            else CHECK(v == ref[r * n + j - 4]);
        }
    }
}

static int check_matrices(unsigned K, unsigned N, std::initializer_list<unsigned> bits)
{
    const unsigned M = 256, xs = K + 3, ys = N + 5;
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
    for (unsigned b : bits) {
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
        if (gpu.strips) check_peer_result(gpu, dx, dy, scratch);
        if (gpu.strips && K >= N && N % 256 == 0) check_expand(gpu, dx, dy, scratch);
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
    return 0;
}

/* Optional integration test: OC_MUSE_TP=1 or 2, OC_MUSE_PREFIX_CACHE=1
 * OC_MUSE_TEST_MODEL=/path/to/checkpoint make cuda-test-muse. The checkpoint
 * must include its matching draft/ directory. Compare actual generated IDs,
 * not just prefix lengths, with forced cold starts. */
static void check_prefix(const char *path)
{
    OcLlamaModel model = {};
    OcTokenizer tok = {};
    CHECK(oc_llama_load(path, &model) == OC_OK);
    CHECK(oc_tokenizer_load_from_gguf(&model.gguf.unified, &tok) == OC_OK);
    OcMuseGpu *gpu = nullptr;
    std::string draft = std::string(path) + "/draft";
    OcMuseGpuOptions opt = {};
    opt.n_ctx = 65536;
    opt.draft_dir = draft.c_str();
    CHECK(oc_muse_gpu_init(&gpu, &model, &opt) == OC_OK);
    using Ids = std::vector<uint32_t>;
    auto run = [&](const Ids &prompt, size_t cached) {
        Ids out(35);
        size_t n = 0;
        CHECK(oc_muse_gpu_generate(gpu, &tok, prompt.data(), prompt.size(), out.size(),
                                    nullptr, 0, out.data(), &n, nullptr, nullptr) == OC_OK);
        CHECK(oc_muse_gpu_cached_tokens(gpu) == cached);
        CHECK(n > 0);
        out.resize(n);
        return out;
    };
    Ids prompt(2047);
    for (unsigned i = 0; i < prompt.size(); ++i) prompt[i] = 13 + i * 317 % 24000;
    auto cold = run(prompt, 0);
    CHECK(run(prompt, 2046) == cold);
    /* A non-aligned extension crosses the attention split threshold. */
    prompt.resize(2181, 103);
    auto extended = run(prompt, 2047);
    run(Ids(16, 70), 0);
    CHECK(run(prompt, 0) == extended);
    prompt[1007]++;
    auto edited = run(prompt, 1007);
    run(Ids(16, 70), 0);
    CHECK(run(prompt, 0) == edited);
    /* A warm extension relocates global K/V on both ranks. Compare a
     * replay and a cold recomputation, including speculative commits. */
    prompt.resize(8193, 103);
    auto grown = run(prompt, 2181);
    CHECK(run(prompt, 8192) == grown);
    run(Ids(16, 70), 0);
    CHECK(run(prompt, 0) == grown);
    /* The original prefix still matches by ID, but the ring no longer
     * holds its first rows. Shortening to it must restart at position 0. */
    prompt.resize(19041, 83);
    run(prompt, 8193);
    prompt.resize(2181);
    CHECK(run(prompt, 0) == edited);
    oc_muse_gpu_free(gpu);
    oc_tokenizer_free(&tok);
    oc_llama_free(&model);
    std::puts("Muse prefix replay: PASS");
}

int main()
{
    for (bool ring : {false, true}) {
        check_tree<8>(ring);
        check_tree<32>(ring);
    }
    check_vocab(8515);
    check_vocab(202047);
    check_vocab(262145);  // one stripe beyond the register cache
    CHECK(check_matrices(384, 640, {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}) == 0);
    /* Two full K strips; the narrow N path also batches multiple 16-row tiles. */
    CHECK(check_matrices(1024, 256, {7, 8, 10, 12}) == 0);
    CHECK(check_matrices(1024, 512, {7, 8, 10, 12}) == 0);
    CHECK(check_matrices(512, 640, {10, 12}) == 0);
    CHECK(check_matrices(6656, 128, {8}) == 0);
    CHECK(check_matrices(19968, 128, {8}) == 0);
    std::puts("EXL3 CUDA parity: PASS");
    if (const char *model = std::getenv("OC_MUSE_TEST_MODEL")) check_prefix(model);
    return 0;
}
