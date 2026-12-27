#pragma once

#include "exl3_fragments.cuh"

/* Each GPU owns one contiguous stage for both prefill and verification.
 * At decode the other GPU helps with aligned output columns, never a
 * floating point reduction. Only the helper's weight shards are duplicated. */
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
    unsigned *arrivals;
};

static size_t column_bytes(const OcCudaExl3Mat &w)
{
    /* Only the 3.5-bit lanes are padded to four bits during upload. */
    return w.input_dim * (w.bits_twice == 7 ? 8 : w.bits_twice) / 16;
}

static OcError copy_slice(OcCudaExl3Mat &to, const OcCudaExl3Mat &w, size_t first, int owner)
{
    if (!w.strips || first >= w.output_dim || first % 128) return OC_ERR_MODEL;
    size_t k = w.input_dim, n = w.output_dim - first;
    auto copy = [owner](const void *src, const void **dst, size_t bytes) -> OcError {
        void *p = nullptr;
        CUCHK(cudaMalloc(&p, bytes));
        *dst = p;
        CUCHK(cudaMemcpyPeer(p, 1 - owner, src, owner, bytes));
        return OC_OK;
    };
    to.input_dim = k;
    to.output_dim = n;
    to.bits_twice = w.bits_twice;
    to.codebook = w.codebook;
    to.strips = w.strips;
    size_t bytes = column_bytes(w);
    OcError e = copy((const char *)w.trellis + first * bytes, &to.trellis, n * bytes);
    if (e == OC_OK) e = copy(w.suh_h, &to.suh_h, k * sizeof(__half));
    if (e == OC_OK) e = copy((const __half *)w.svh_h + first, &to.svh_h, n * sizeof(__half));
    return e;
}

static OcError expand(Weights w, Buffers b, __half *peer, unsigned width, unsigned first,
                      const float *x, cudaStream_t stream)
{
    w.gate.output_dim = w.up.output_dim = width;
    return exl3_fragments::expand(w.gate, w.up, (const __half *)w.down.suh_h + first,
                                  x, b.gate, b.up, b.scratch, b.fragments + rows * first,
                                  peer + rows * first, b.arrivals, stream);
}

/* Capture both devices as one dependency graph. Events are only issued at
 * capture time. The host does not dispatch operations between layers. */
struct Peer {
    Weights weights[OC_MUSE_MAX_LAYERS] = {};
    Weights draft[OC_MUSE_DRAFT_MAX_LAYERS] = {};
    OcCudaExl3Mat attention_gate[OC_MUSE_MAX_LAYERS] = {};
    Buffers right = {};
    unsigned *left_arrivals = nullptr;
    OcCudaExl3Mat head = {};
    float *input = nullptr, *logits = nullptr;
    unsigned verify_cut = 0, draft_cut = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t sent = nullptr, left_ready = nullptr, right_ready = nullptr, done = nullptr;
    unsigned mid = 0, out = 0;
    bool enabled[2] = {};

    const int owner;
    const int helper;
    OcMuseGpu *front = nullptr;
    ProjectionStreams verify;

    explicit Peer(int rank = 0) : owner(rank), helper(1 - rank) {}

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
        if (!g->first_layer) return OC_ERR_MODEL;
        front = (OcMuseGpu *)calloc(1, sizeof(*front));
        if (!front) return OC_ERR_OOM;
        front->history = g->history;
        OcError e = load_target(front, model, &g->opt, g->first_layer);
        if (e != OC_OK) return e;
        front->peer = new (std::nothrow) Peer(1);
        if (!front->peer) return OC_ERR_OOM;
        e = front->peer->init_shards(front);
        if (e != OC_OK) return e;
        CUCHK(cudaSetDevice(0));
        return init_shards(g);
    }

    OcError init_shards(OcMuseGpu *g) {
        CUCHK(cudaSetDevice(helper));
        /* The helper reads its input and returns its output across PCIe.
         * Bias both cuts toward the owner, on whole transform blocks. */
        mid = (g->n_ff * 17 / 30) & ~127u;
        out = (g->D * 7 / 12) & ~127u;
        if (mid >= g->n_ff || !out) return OC_ERR_MODEL;
        auto split = [&](Weights &w, const OcCudaExl3Mat &gate,
                         const OcCudaExl3Mat &up, const OcCudaExl3Mat &down) {
            OcError e = copy_slice(w.gate, gate, mid, owner);
            if (e == OC_OK) e = copy_slice(w.up, up, mid, owner);
            if (e == OC_OK) e = copy_slice(w.down, down, out, owner);
            return e;
        };
        for (unsigned i = g->first_layer; i < g->n_layer; ++i) {
            const MuseLayerDev &l = g->layers[i];
            OcError e = split(weights[i], l.ffn_gate, l.ffn_up, l.ffn_down);
            if (e == OC_OK) e = copy_slice(attention_gate[i], l.gate, 0, owner);
            if (e != OC_OK) return e;
        }
        if (g->draft && g->draft->inter == g->n_ff && g->draft->H == g->D) {
            for (unsigned i = 0; i < g->draft->n_layer; ++i) {
                const auto &l = g->draft->layers[i];
                if (!l.mlp_gate.xl.strips || !l.mlp_up.xl.strips || !l.mlp_down.xl.strips) continue;
                OcError e = split(draft[i], l.mlp_gate.xl, l.mlp_up.xl, l.mlp_down.xl);
                if (e != OC_OK) return e;
            }
        }
        if (g->lm_head.trellis) {
            /* During verification the owner also projects the draft taps.
             * Give the helper three fifths of the head. Draft selection
             * uses a balanced suffix of that same allocation. */
            draft_cut = (g->vocab_pad / 2 + 2048) & ~255u;
            verify_cut = g->draft && g->draft->fc.xl.trellis
                       ? (g->vocab_pad * 2 / 5) & ~255u : draft_cut;
            if (!verify_cut || draft_cut >= g->vocab) return OC_ERR_MODEL;
            OcError e = copy_slice(head, g->lm_head, verify_cut, owner);
            if (e != OC_OK) return e;
            CUCHK(cudaMalloc(&logits, rows * head.output_dim * sizeof(float)));
        }
        size_t width = g->n_ff - mid;
        /* Gate, attention gate and down projection run on the same stream. */
        size_t scratch_width = max(max(width, (size_t)g->n_head * g->hd), (size_t)g->D - out);
        CUCHK(cudaMalloc(&right.gate, rows * scratch_width * sizeof(float)));
        CUCHK(cudaMalloc(&right.up, rows * width * sizeof(float)));
        CUCHK(cudaMalloc(&right.scratch, 2 * rows * g->D * sizeof(__half)));
        CUCHK(cudaMalloc(&right.fragments, rows * g->n_ff * sizeof(__half)));
        size_t counters = width / 128 * sizeof(unsigned);
        CUCHK(cudaMalloc(&right.arrivals, counters));
        CUCHK(cudaMemset(right.arrivals, 0, counters));
        CUCHK(cudaMalloc(&input, rows * g->D * sizeof(float)));
        CUCHK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUCHK(cudaEventCreateWithFlags(&right_ready, cudaEventDisableTiming));
        CUCHK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        CUCHK(cudaSetDevice(owner));
        counters = mid / 128 * sizeof(unsigned);
        CUCHK(cudaMalloc(&left_arrivals, counters));
        CUCHK(cudaMemset(left_arrivals, 0, counters));
        CUCHK(cudaEventCreateWithFlags(&sent, cudaEventDisableTiming));
        CUCHK(cudaEventCreateWithFlags(&left_ready, cudaEventDisableTiming));
        return owner == 1 ? verify.init() : OC_OK;
    }

    ~Peer() {
        if (cudaSetDevice(helper) == cudaSuccess) {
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
            cudaFree(input);
            cudaFree(right.gate); cudaFree(right.up);
            cudaFree(right.scratch); cudaFree(right.fragments);
            cudaFree(right.arrivals);
            if (enabled[helper]) cudaDeviceDisablePeerAccess(owner);
        }
        cudaSetDevice(owner);
        cudaFree(left_arrivals);
        if (sent) cudaEventDestroy(sent);
        if (left_ready) cudaEventDestroy(left_ready);
        if (enabled[owner]) cudaDeviceDisablePeerAccess(helper);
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
        const unsigned cut = K == 1 ? verify_cut : draft_cut;
        OcCudaExl3Mat local = g->lm_head, remote = head;
        local.output_dim = cut;
        const unsigned skip = cut - verify_cut;
        remote.trellis = (const char *)head.trellis + skip * column_bytes(head);
        remote.svh_h = (const __half *)head.svh_h + skip;
        remote.output_dim -= skip;
        OcError e = partial(local, x, g->d_logits, projection_scratch(g, 0), 0, main);
        if (e != OC_OK) return e;
        CUCHK(cudaSetDevice(helper));
        CUCHK(cudaStreamWaitEvent(stream, sent, 0));
        e = partial(remote, input, logits, right.scratch, cut, stream);
        if (e != OC_OK) return e;
        CUCHK(cudaEventRecord(done, stream));
        CUCHK(cudaSetDevice(owner));
        CUCHK(cudaStreamWaitEvent(main, done, 0));
        muse_vocab::merge<K><<<n, 32, 0, main>>>(lists, values, ids);
        return cudaGetLastError() == cudaSuccess ? OC_OK : OC_ERR_BACKEND;
    }

    /* The gate is not needed until after attention. Send only the exact
     * A16 fragments and overlap its projection with Q, K, V and softmax. */
    OcError start_gate(OcMuseGpu *g, unsigned layer, cudaStream_t send) {
        auto &w = attention_gate[layer];
        OcError e = exl3_fragments::prepare(g->d_normed,
            (const __half *)g->layers[layer].gate.suh_h, g->D, right.scratch, send);
        if (e != OC_OK) return e;
        CUCHK(cudaEventRecord(sent, send));
        CUCHK(cudaSetDevice(helper));
        CUCHK(cudaStreamWaitEvent(stream, sent, 0));
        e = exl3_fragments::project_peer(w, right.scratch, right.gate, g->d_gate, w.output_dim, stream);
        if (e != OC_OK) return e;
        CUCHK(cudaEventRecord(done, stream));
        CUCHK(cudaSetDevice(owner));
        return OC_OK;
    }

    OcError ffn(OcMuseGpu *g, Weights local, const Weights &peer,
                const float *x, float *y, ProjectionStreams *group) {
        unsigned d = g->D, f = g->n_ff;
        cudaStream_t main = group->streams[0];
        Buffers left = {g->d_ffn_gate, g->d_ffn_up, projection_scratch(g, 0),
                        projection_scratch(g, 2), left_arrivals};
        /* Both transforms read x directly. The helper finishes reading
         * before the down projection can overwrite the caller's workspace. */
        CUCHK(cudaEventRecord(sent, main));
        OcError e = expand(local, left, right.fragments, mid, 0, x, main);
        if (e != OC_OK) return e;
        CUCHK(cudaEventRecord(left_ready, main));

        CUCHK(cudaSetDevice(helper));
        CUCHK(cudaStreamWaitEvent(stream, sent, 0));
        e = expand(peer, right, left.fragments, f - mid, mid, x, stream);
        if (e != OC_OK) return e;
        CUCHK(cudaEventRecord(right_ready, stream));
        CUCHK(cudaStreamWaitEvent(stream, left_ready, 0));
        e = exl3_fragments::project_peer(peer.down, right.fragments, right.gate, y + out, d, stream);
        if (e != OC_OK) return e;
        CUCHK(cudaEventRecord(done, stream));

        CUCHK(cudaSetDevice(owner));
        CUCHK(cudaStreamWaitEvent(main, right_ready, 0));
        local.down.output_dim = out;
        e = exl3_fragments::project(local.down, left.fragments, y, d, main);
        if (e != OC_OK) return e;
        CUCHK(cudaStreamWaitEvent(main, done, 0));
        return OC_OK;
    }
};
} // namespace muse_parallel
