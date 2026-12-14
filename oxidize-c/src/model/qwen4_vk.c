/*
 * qwen4_vk.c - Vulkan offload of the qwen4exp output head (prototype).
 *
 * Stage 1 of the qwen4exp GPU path: upload the lm_head once into a Vulkan
 * buffer (it stays resident, which also pins it on a memory-starved box) and
 * run its GEMV on the iGPU each token. Everything else stays on the CPU.
 */
#include "oxidize/qwen4_vk.h"
#include "oxidize/llama.h"
#include "oxidize/log.h"

#include <stdlib.h>
#include <string.h>

#ifdef OC_VULKAN

#include "oxidize/vk.h"

/* Must match kquant_mv.comp's push block exactly. */
typedef struct {
    uint64_t w, a, y;
    uint32_t rows, n_super, row_bytes, pad;
} Q4VkPush;

struct OcQ4Gpu {
    OcVk *vk;
    OcVkBuf w, a, y;
    OcVkPipe *pipe;
    uint32_t rows, cols, n_super, row_bytes;
};

static const uint32_t SPV_KQUANT_MV[] =
#include "../backends/vk_shaders/kquant_mv.spv.h"
    ;

OcError oc_q4_vk_attach(OcLlamaSession *s)
{
    if (s == NULL || s->model == NULL) return OC_ERR_INVALID_ARG;
    if (s->q4gpu != NULL) return OC_OK;
    OcLlamaModel *m = s->model;
    if (m->output.data == NULL || m->output.qtype != OC_QUANT_Q6_K) {
        oc_log(OC_LOG_INFO,
               "qwen4-vk: output head is not Q6_K; keeping the CPU path");
        return OC_ERR_BACKEND;
    }
    /* The shader stages at most 2048 activation values, one 32-value slice
     * per lane, and assumes whole 256-value superblocks. */
    if (m->output.rows == 0 || m->output.rows > 65535u * 4u ||
        m->output.cols == 0 || m->output.cols > 2048 ||
        m->output.cols % 256u != 0 ||
        m->output.row_bytes != (size_t)(m->output.cols / 256u) * 210u) {
        oc_log(OC_LOG_INFO,
               "qwen4-vk: unsupported output head shape (%zu x %zu, row %zu)",
               m->output.rows, m->output.cols, m->output.row_bytes);
        return OC_ERR_BACKEND;
    }

    OcQ4Gpu *g = calloc(1, sizeof *g);
    if (g == NULL) return OC_ERR_OOM;
    g->rows = (uint32_t)m->output.rows;
    g->cols = (uint32_t)m->output.cols;
    g->n_super = (uint32_t)(m->output.cols / 256u);
    /* Repack each 210-byte Q6_K block into a 16-byte-aligned 224-byte slot:
     * ql[128] | qh[64] | scales[16] | d[2] | pad[14]. The natural layout is
     * only 2-byte aligned, which the shader's buffer references cannot use
     * reliably, and the aligned slot lets the loads widen later. */
    g->row_bytes = g->n_super * 224u;

    OcError e = oc_vk_init(&g->vk);
    if (e != OC_OK) goto fail;
    if (oc_vk_info(g->vk)->subgroup_size < 8u) {
        oc_log(OC_LOG_INFO, "qwen4-vk: subgroup size %u is too small",
               oc_vk_info(g->vk)->subgroup_size);
        e = OC_ERR_BACKEND;
        goto fail;
    }

    const size_t wbytes = (size_t)g->rows * g->row_bytes;
    e = oc_vk_buf_new(g->vk, wbytes, OC_VK_MEM_DEVICE, &g->w);
    if (e == OC_OK && g->w.map == NULL) {
        /* discrete GPU: device-local memory is not CPU mappable */
        oc_vk_buf_free(g->vk, &g->w);
        e = oc_vk_buf_new(g->vk, wbytes, OC_VK_MEM_STREAM, &g->w);
    }
    if (e == OC_OK && g->w.map != NULL) {
        uint8_t *dst = g->w.map;
        const uint8_t *src = m->output.data;
        const size_t src_row = m->output.row_bytes;
        for (uint32_t r = 0; r < g->rows; r++) {
            for (uint32_t b = 0; b < g->n_super; b++) {
                memcpy(dst + ((size_t)r * g->n_super + b) * 224u,
                       src + (size_t)r * src_row + (size_t)b * 210u, 210u);
                memset(dst + ((size_t)r * g->n_super + b) * 224u + 210u, 0, 14u);
            }
        }
    }
    else if (e == OC_OK)
        e = OC_ERR_BACKEND;
    if (e == OC_OK)
        e = oc_vk_buf_new(g->vk, (size_t)g->cols * sizeof(float),
                          OC_VK_MEM_HOST, &g->a);
    if (e == OC_OK)
        e = oc_vk_buf_new(g->vk, ((size_t)g->rows + 128u) * sizeof(float),
                          OC_VK_MEM_HOST, &g->y);
    if (e == OC_OK && (!g->a.map || !g->y.map)) e = OC_ERR_BACKEND;
    if (e == OC_OK)
        e = oc_vk_pipe_new(g->vk, SPV_KQUANT_MV, sizeof SPV_KQUANT_MV,
                           sizeof(Q4VkPush), NULL, 0, &g->pipe);
    if (e != OC_OK) goto fail;

    s->q4gpu = g;
    oc_log(OC_LOG_INFO,
           "qwen4-vk: output head on the GPU (%u x %u, %.0f MB, addr %llu)",
           g->rows, g->cols, (double)wbytes / 1e6,
           (unsigned long long)g->w.addr);
    return OC_OK;

fail:
    oc_q4_vk_free(g);
    return e;
}

OcError oc_q4_vk_lm_head(OcQ4Gpu *g, const float *x, float *y)
{
    if (g == NULL || x == NULL || y == NULL) return OC_ERR_INVALID_ARG;
    if (g->a.map == NULL || g->y.map == NULL) return OC_ERR_BACKEND;
    memcpy(g->a.map, x, (size_t)g->cols * sizeof(float));
    const Q4VkPush push = {
        .w = g->w.addr, .a = g->a.addr, .y = g->y.addr,
        .rows = g->rows, .n_super = g->n_super,
        .row_bytes = g->row_bytes, .pad = 0,
    };
    OcError e = oc_vk_begin(g->vk);
    if (e != OC_OK) return e;
    oc_vk_dispatch(g->vk, g->pipe, &push, (g->rows + 3u) / 4u, 1u, 1u);
    e = oc_vk_submit(g->vk);
    if (e == OC_OK) memcpy(y, g->y.map, (size_t)g->rows * sizeof(float));
    return e;
}

void oc_q4_vk_free(OcQ4Gpu *g)
{
    if (g == NULL) return;
    if (g->vk != NULL) {
        if (g->pipe != NULL) oc_vk_pipe_free(g->vk, g->pipe);
        oc_vk_buf_free(g->vk, &g->w);
        oc_vk_buf_free(g->vk, &g->a);
        oc_vk_buf_free(g->vk, &g->y);
        oc_vk_free(g->vk);
    }
    free(g);
}

#else /* !OC_VULKAN */

OcError oc_q4_vk_attach(OcLlamaSession *s)
{
    (void)s;
    return OC_ERR_BACKEND;
}

OcError oc_q4_vk_lm_head(OcQ4Gpu *g, const float *x, float *y)
{
    (void)g; (void)x; (void)y;
    return OC_ERR_BACKEND;
}

void oc_q4_vk_free(OcQ4Gpu *g) { (void)g; }

#endif
