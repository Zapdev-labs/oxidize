#pragma once

#include "exl3_fragments.cuh"

/* Both GPUs work on the same speculative tree. Split aligned output columns,
 * never the floating point reduction. Rank 0 owns the full decode cache.
 * Rank 1 also keeps the first stage's weights and prompt KV for prefill. */
namespace muse_parallel {
constexpr unsigned rows = OC_MUSE_DRAFT_ROWS;
static_assert(rows == 16);

static __global__ void transfer(const uint4 *src, uint4 *dst, unsigned units)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < units) dst[i] = src[i];
}

static void push(const void *src, void *dst, size_t bytes, cudaStream_t stream)
{
    unsigned units = bytes / sizeof(uint4);
    transfer<<<(units + 255) / 256, 256, 0, stream>>>(
        (const uint4 *)src, (uint4 *)dst, units);
}

/* Write selected columns directly to the primary rank over peer memory. */
static __global__ void scatter(const float4 *src, float4 *dst, unsigned width,
                               unsigned stride, unsigned src_stride)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) dst[blockIdx.y * stride + i] = src[blockIdx.y * src_stride + i];
}

struct Weights {
    OcCudaExl3Mat gate, up, down;
};

struct Buffers {
    float *gate, *up;
    __half *scratch, *fragments;
};

static OcError copy_slice(OcCudaExl3Mat &to, const OcCudaExl3Mat &w, size_t first)
{
    if (!w.strips || first >= w.output_dim || first % 128) return OC_ERR_MODEL;
    size_t k = w.input_dim, n = w.output_dim - first;
    auto copy = [](const void *src, const void **dst, size_t bytes) -> OcError {
        void *p = nullptr;
        CUCHK(cudaMalloc(&p, bytes));
        *dst = p;
        CUCHK(cudaMemcpyPeer(p, 1, src, 0, bytes));
        return OC_OK;
    };
    to.input_dim = k;
    to.output_dim = n;
    to.bits_twice = w.bits_twice;
    to.codebook = w.codebook;
    to.strips = w.strips;
    OcError e = copy((const char *)w.trellis + first * k / 2, &to.trellis, n * k / 2);
    if (e == OC_OK) e = copy(w.suh_h, &to.suh_h, k * sizeof(__half));
    if (e == OC_OK) e = copy((const __half *)w.svh_h + first, &to.svh_h, n * sizeof(__half));
    return e;
}

static OcError expand(Weights w, Buffers b, unsigned width, unsigned first,
                      const float *x, unsigned d, cudaStream_t stream)
{
    w.gate.output_dim = w.up.output_dim = width;
    OcError e = oc_cuda_exl3_gemm_a16(&w.gate, x, d, b.gate, width, rows, b.scratch, stream);
    if (e != OC_OK) return e;
    e = oc_cuda_exl3_gemm_a16(&w.up, x, d, b.up, width, rows, b.scratch, stream);
    if (e != OC_OK) return e;
    k_silu_mul<<<rows * width / 256, 256, 0, stream>>>(b.gate, b.up, rows * width);
    return exl3_fragments::prepare(b.gate, (const __half *)w.down.suh_h + first,
                                    width, b.fragments + rows * first, stream);
}

/* Capture both devices as one dependency graph. Events are only issued at
 * capture time. The host does not dispatch operations between layers. */
struct Peer {
    Weights weights[OC_MUSE_MAX_LAYERS] = {};
    Weights draft[OC_MUSE_DRAFT_MAX_LAYERS] = {};
    OcCudaExl3Mat attention_gate[OC_MUSE_MAX_LAYERS] = {};
    Buffers right = {};
    OcCudaExl3Mat head = {};
    float *input = nullptr, *output = nullptr, *logits = nullptr;
    unsigned vocab_cut = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t sent = nullptr, left_ready = nullptr, right_ready = nullptr, done = nullptr;
    unsigned mid = 0, out = 0;
    bool enabled[2] = {};

    OcMuseGpu *front = nullptr;

    /* Verification needs only the right output columns. Borrow them from
     * the full first-stage matrices rather than allocating duplicate shards. */
    Weights layer(unsigned i) const {
        if (i >= front->n_layer) return weights[i];
        const auto &l = front->layers[i];
        auto view = [](OcCudaExl3Mat w, unsigned first) {
            w.trellis = (const char *)w.trellis + first * w.input_dim / 2;
            w.svh_h = (const __half *)w.svh_h + first;
            w.output_dim -= first;
            return w;
        };
        return {view(l.ffn_gate, mid), view(l.ffn_up, mid), view(l.ffn_down, out)};
    }

    OcError init(OcMuseGpu *g, const OcLlamaModel *model) {
        int current = 0;
        CUCHK(cudaGetDevice(&current));
        if (current != 0) return OC_ERR_BACKEND;
        for (int i = 0; i < 2; ++i) {
            int direct = 0;
            CUCHK(cudaDeviceCanAccessPeer(&direct, i, 1 - i));
            if (!direct) return OC_ERR_BACKEND;
            CUCHK(cudaSetDevice(i));
            cudaError_t err = cudaDeviceEnablePeerAccess(1 - i, 0);
            if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else { CUCHK(err); enabled[i] = true; }
        }
        /* Two extra 128-column blocks on the first GPU hide the send;
         * the return path similarly favors a shorter remote down shard. */
        mid = (g->n_ff / 2 + 256) & ~127u;
        out = (g->D * 9 / 16) & ~127u;
        if (mid >= g->n_ff || !out) return OC_ERR_MODEL;
        auto split = [&](Weights &w, const OcCudaExl3Mat &gate,
                         const OcCudaExl3Mat &up, const OcCudaExl3Mat &down) {
            OcError e = copy_slice(w.gate, gate, mid);
            if (e == OC_OK) e = copy_slice(w.up, up, mid);
            if (e == OC_OK) e = copy_slice(w.down, down, out);
            return e;
        };
        if (g->n_layer < 2) return OC_ERR_MODEL;
        front = (OcMuseGpu *)calloc(1, sizeof(*front));
        if (!front) return OC_ERR_OOM;
        front->history = g->history;
        OcError loaded = load_target(front, model, &g->opt, g->n_layer / 2);
        if (loaded != OC_OK) return loaded;
        for (unsigned i = 0; i < g->n_layer; ++i) {
            const MuseLayerDev &l = g->layers[i];
            if (i < front->n_layer) {
                if (!l.ffn_gate.strips || !l.ffn_up.strips || !l.ffn_down.strips) return OC_ERR_MODEL;
                continue;
            }
            OcError e = split(weights[i], l.ffn_gate, l.ffn_up, l.ffn_down);
            if (e == OC_OK) e = copy_slice(attention_gate[i], l.gate, 0);
            if (e != OC_OK) return e;
        }
        if (g->draft->inter == g->n_ff && g->draft->H == g->D) {
            for (unsigned i = 0; i < g->draft->n_layer; ++i) {
                const auto &l = g->draft->layers[i];
                if (!l.mlp_gate.xl.strips || !l.mlp_up.xl.strips || !l.mlp_down.xl.strips) continue;
                OcError e = split(draft[i], l.mlp_gate.xl, l.mlp_up.xl, l.mlp_down.xl);
                if (e != OC_OK) return e;
            }
        }
        vocab_cut = (g->vocab_pad / 2 + 2048) & ~255u;
        if (vocab_cut >= g->vocab) return OC_ERR_MODEL;
        OcError e = copy_slice(head, g->lm_head, vocab_cut);
        if (e != OC_OK) return e;
        CUCHK(cudaMalloc(&logits, rows * head.output_dim * sizeof(float)));
        size_t width = g->n_ff - mid;
        CUCHK(cudaMalloc(&right.gate, rows * max(width, (size_t)g->n_head * g->hd) * sizeof(float)));
        CUCHK(cudaMalloc(&right.up, rows * width * sizeof(float)));
        CUCHK(cudaMalloc(&right.scratch, rows * g->D * sizeof(__half)));
        CUCHK(cudaMalloc(&right.fragments, rows * g->n_ff * sizeof(__half)));
        CUCHK(cudaMalloc(&input, rows * g->D * sizeof(float)));
        CUCHK(cudaMalloc(&output, rows * (g->D - out) * sizeof(float)));
        CUCHK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUCHK(cudaEventCreateWithFlags(&right_ready, cudaEventDisableTiming));
        CUCHK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        CUCHK(cudaSetDevice(0));
        CUCHK(cudaEventCreateWithFlags(&sent, cudaEventDisableTiming));
        CUCHK(cudaEventCreateWithFlags(&left_ready, cudaEventDisableTiming));
        return OC_OK;
    }

    ~Peer() {
        if (cudaSetDevice(1) == cudaSuccess) {
            if (stream) cudaStreamDestroy(stream);
            if (right_ready) cudaEventDestroy(right_ready);
            if (done) cudaEventDestroy(done);
            auto release = [](Weights &w) {
                oc_cuda_exl3_free(&w.gate);
                oc_cuda_exl3_free(&w.up);
                oc_cuda_exl3_free(&w.down);
            };
            oc_muse_gpu_free(front);
            for (auto &w : weights) release(w);
            for (auto &w : draft) release(w);
            for (auto &gate : attention_gate) oc_cuda_exl3_free(&gate);
            oc_cuda_exl3_free(&head);
            cudaFree(logits);
            cudaFree(input); cudaFree(output);
            cudaFree(right.gate); cudaFree(right.up);
            cudaFree(right.scratch); cudaFree(right.fragments);
            if (enabled[1]) cudaDeviceDisablePeerAccess(0);
        }
        cudaSetDevice(0);
        if (sent) cudaEventDestroy(sent);
        if (left_ready) cudaEventDestroy(left_ready);
        if (enabled[0]) cudaDeviceDisablePeerAccess(1);
    }

    /* The target and the draft use the same quantized output head. Only
     * the top-K lists cross PCIe, never the full matrix of scores. */
    template<int K>
    OcError select(OcMuseGpu *g, const float *x, unsigned n, float scale, float cap,
                   float *values, int32_t *ids, ProjectionStreams *group) {
        auto *lists = (muse_vocab::Entry *)projection_scratch(g, 2);
        cudaStream_t main = group->streams[0];
        if (group->fork(2) != OC_OK) return OC_ERR_BACKEND;
        push(x, input, n * g->D * sizeof(float), group->streams[1]);
        CUCHK(cudaEventRecord(sent, group->streams[1]));
        auto partial = [&](OcCudaExl3Mat w, const float *hidden, float *result,
                           __half *tmp, unsigned first, cudaStream_t s) {
            unsigned pad = w.output_dim;
            OcError e = oc_cuda_exl3_gemm_a16(&w, hidden, g->D, result, pad, n, tmp, s);
            if (e != OC_OK) return e;
            if (cap > 0 || scale != 1.0f)
                k_logit_finish<<<(n * pad + 255) / 256, 256, 0, s>>>(result, n * pad, scale, cap);
            muse_vocab::partition<K><<<dim3(16, n), 256, 0, s>>>(
                result, first ? g->vocab - first : pad, pad, lists + (first ? 16 * K : 0), first);
            return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
        };
        OcCudaExl3Mat local = g->lm_head;
        local.output_dim = vocab_cut;
        OcError e = partial(local, x, g->d_logits, projection_scratch(g, 0), 0, main);
        if (e != OC_OK) return e;
        CUCHK(cudaSetDevice(1));
        CUCHK(cudaStreamWaitEvent(stream, sent, 0));
        e = partial(head, input, logits, right.scratch, vocab_cut, stream);
        if (e != OC_OK) return e;
        CUCHK(cudaEventRecord(done, stream));
        CUCHK(cudaSetDevice(0));
        CUCHK(cudaStreamWaitEvent(main, done, 0));
        muse_vocab::merge<K><<<n, 32, 0, main>>>(lists, values, ids);
        return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
    }

    /* The gate is not needed until after attention. Send only the exact
     * A16 fragments and overlap its projection with Q, K, V and softmax. */
    OcError start_gate(OcMuseGpu *g, unsigned layer, cudaStream_t send) {
        auto &w = layer < front->n_layer ? front->layers[layer].gate : attention_gate[layer];
        __half *fragments = projection_scratch(g, 3);
        OcError e = exl3_fragments::prepare(g->d_normed,
            (const __half *)g->layers[layer].gate.suh_h, g->D, fragments, send);
        if (e != OC_OK) return e;
        push(fragments, right.scratch, rows * g->D * sizeof(__half), send);
        CUCHK(cudaEventRecord(sent, send));
        CUCHK(cudaSetDevice(1));
        CUCHK(cudaStreamWaitEvent(stream, sent, 0));
        e = exl3_fragments::project(w, right.scratch, right.gate, w.output_dim, stream);
        if (e != OC_OK) return e;
        push(right.gate, g->d_gate, rows * w.output_dim * sizeof(float), stream);
        CUCHK(cudaEventRecord(done, stream));
        CUCHK(cudaSetDevice(0));
        return OC_OK;
    }

    OcError ffn(OcMuseGpu *g, Weights local, const Weights &peer,
                const float *x, float *y, ProjectionStreams *group) {
        unsigned d = g->D, f = g->n_ff;
        cudaStream_t main = group->streams[0];
        Buffers left = {g->d_ffn_gate, g->d_ffn_up, projection_scratch(g, 0),
                        projection_scratch(g, 2)};
        if (group->fork(2) != OC_OK) return OC_ERR_BACKEND;
        push(x, input, rows * d * sizeof(float), group->streams[1]);
        CUCHK(cudaEventRecord(sent, group->streams[1]));
        OcError e = expand(local, left, mid, 0, x, d, main);
        if (e != OC_OK) return e;
        push(left.fragments, right.fragments, rows * mid * sizeof(__half), main);
        CUCHK(cudaEventRecord(left_ready, main));

        CUCHK(cudaSetDevice(1));
        CUCHK(cudaStreamWaitEvent(stream, sent, 0));
        e = expand(peer, right, f - mid, mid, input, d, stream);
        if (e != OC_OK) return e;
        push(right.fragments + rows * mid, left.fragments + rows * mid,
             rows * (f - mid) * sizeof(__half), stream);
        CUCHK(cudaEventRecord(right_ready, stream));
        CUCHK(cudaStreamWaitEvent(stream, left_ready, 0));
        e = exl3_fragments::project(peer.down, right.fragments, output, d - out, stream);
        if (e != OC_OK) return e;
        scatter<<<dim3((d - out + 1023) / 1024, rows), 256, 0, stream>>>(
            (const float4 *)output, (float4 *)(y + out), (d - out) / 4, d / 4, (d - out) / 4);
        CUCHK(cudaEventRecord(done, stream));

        CUCHK(cudaSetDevice(0));
        CUCHK(cudaStreamWaitEvent(main, right_ready, 0));
        local.down.output_dim = out;
        e = exl3_fragments::project(local.down, left.fragments, y, d, main);
        if (e != OC_OK) return e;
        CUCHK(cudaStreamWaitEvent(main, done, 0));
        return OC_OK;
    }
};
} // namespace muse_parallel
