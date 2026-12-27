#pragma once

/* The caller owns the engine lock. The only reusable state is a contiguous
 * interval of the last prompt. Generated IDs are never matched. Recompute
 * at least the final row to produce fresh logits, even on an exact hit. */
static size_t prompt_match(const OcMuseGpu *g, const uint32_t *ids, size_t n)
{
    if (!g->prefix_len || n <= 32 || g->prefix_len <= 32) return 0;
    size_t shared = 0, end = n - 1 < g->prefix_len ? n - 1 : g->prefix_len;
    while (shared < end && ids[shared] == g->prefix[shared]) ++shared;
    /* Both the target and the assistant read at most window - 1 past rows.
     * Old local rows can't be reconstructed from still-live global keys. */
    size_t first = shared >= g->window ? shared + 1 - g->window : 0;
    return shared >= 32 && first >= g->retained_from ? shared : 0;
}

static __global__ void k_prompt_positions(int64_t *pos, unsigned base, unsigned rows)
{
    if (threadIdx.x < rows) pos[threadIdx.x] = base + threadIdx.x;
}

/* A cached prefix can leave the next chunk unaligned. Never mix the two
 * attention reduction orders across the 2,048-position boundary. */
static unsigned prompt_chunk(size_t pos, size_t n)
{
    size_t end = min(n, pos + OC_MUSE_MAX_CHUNK);
    if (pos < 2048 && end > 2048) end = 2048;
    return (unsigned)(end - pos);
}

/* The embedding lookup is the only remote read. Both stages retain their
 * own prompt KV for verification. GPU 1 may start the next block as
 * soon as this block is sent; it waits only before reusing that slot. */
static OcError prompt_pipeline(OcMuseGpu *g, const uint32_t *ids, size_t n, size_t start)
{
    auto &peer = *g->peer;
    auto *front = peer.front;
    for (size_t i = start; i < n; ++i) if (ids[i] >= g->vocab) return OC_ERR_INVALID_ARG;
    CUCHK(cudaSetDevice(1));
    CUCHK(cudaMemcpy(front->d_argmax + start, ids + start, (n - start) * sizeof(uint32_t),
                     cudaMemcpyHostToDevice));
    for (size_t pos = start; pos < n;) {
        unsigned rows = prompt_chunk(pos, n);
        unsigned last = pos + rows - 1;
        if (pos != start) CUCHK(cudaSetDevice(1));
        k_prompt_positions<<<1, OC_MUSE_MAX_CHUNK>>>(front->d_pos, pos, rows);
        k_embed_gather<<<dim3(6, rows), 256>>>(g->d_emb, front->d_argmax + pos, front->d_x, g->D);
        k_rmsnorm_plain<<<rows, 256>>>(front->d_x, front->d_x, front->eps, front->D);
        OcError e = target_layers(front, rows, true, 0, last, nullptr, nullptr);
        if (e != OC_OK) return e;
        if (pos != start) CUCHK(cudaStreamWaitEvent(nullptr, peer.sent, 0));
        handoff(g, rows, nullptr);
        CUCHK(cudaEventRecord(peer.done));
        CUCHK(cudaSetDevice(0));
        CUCHK(cudaStreamWaitEvent(nullptr, peer.done, 0));
        k_prompt_positions<<<1, OC_MUSE_MAX_CHUNK>>>(g->d_pos, pos, rows);
        e = target_layers(g, rows, true, pos + rows == n, last, nullptr, nullptr);
        if (e != OC_OK) return e;
        CUCHK(cudaEventRecord(peer.sent));
        pos += rows;
    }
    return OC_OK;
}

static OcError prompt_forward(OcMuseGpu *g, const uint32_t *ids, size_t n, size_t pos)
{
    OcError reserved = reserve_kv(g, n + OC_MUSE_DRAFT_ROWS, pos);
    if (reserved != OC_OK) return reserved;
    if (g->peer) {
        OcError e = prompt_pipeline(g, ids, n, pos);
        if (e != OC_OK) cudaSetDevice(0);
        return e;
    }
    while (pos < n) {
        unsigned rows = prompt_chunk(pos, n);
        OcError e = target_forward_step(g, ids + pos, pos, rows, pos + rows == n);
        if (e != OC_OK) return e;
        pos += rows;
    }
    return OC_OK;
}
