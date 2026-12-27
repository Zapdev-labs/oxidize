/* Non-CUDA stubs for the Muse Glimmer GPU engine (make cuda provides the
 * real implementations in cuda_muse.cu / cuda_exl3.cu). */
#include "oxidize/cuda_muse.h"
#include "oxidize/error.h"

OcError oc_muse_gpu_init(OcMuseGpu **out, const OcLlamaModel *model,
                         const OcMuseGpuOptions *opt)
{
    (void)model; (void)opt;
    if (out) *out = NULL;
    return OC_ERR_BACKEND;
}
void oc_muse_gpu_free(OcMuseGpu *g) { (void)g; }
size_t oc_muse_gpu_cached_tokens(const OcMuseGpu *g) { (void)g; return 0; }
OcError oc_muse_gpu_generate(OcMuseGpu *g, const OcTokenizer *tok,
                             const uint32_t *prompt, size_t n_prompt,
                             size_t max_tokens,
                             const uint32_t *stop_ids, size_t n_stop,
                             uint32_t *out_ids, size_t *out_len,
                             OcMuseTextFn text_cb, void *text_user)
{
    (void)g; (void)tok; (void)prompt; (void)n_prompt; (void)max_tokens;
    (void)stop_ids; (void)n_stop; (void)out_ids; (void)out_len;
    (void)text_cb; (void)text_user;
    return OC_ERR_BACKEND;
}
OcError oc_muse_gpu_bench(OcMuseGpu *g, size_t n_prompt, size_t n_gen,
                          double *prefill_s, double *decode_s,
                          double *tps, double *accept_len)
{
    (void)g; (void)n_prompt; (void)n_gen; (void)prefill_s; (void)decode_s;
    (void)tps; (void)accept_len;
    return OC_ERR_BACKEND;
}
