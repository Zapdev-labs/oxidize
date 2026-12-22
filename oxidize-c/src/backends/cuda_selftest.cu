/*
 * cuda_selftest.cu — device checks for attention, recurrent and quantized kernels.
 *
 * Invoked by `oxidize-c --cuda-selftest`. No GGUF required; compares GPU
 * results against the CPU reference (activation.c / qwen35_delta.c / quant).
 */
#include "oxidize/activation.h"
#include "oxidize/cuda.h"
#include "oxidize/cuda_kernels.h"
#include "oxidize/cuda_mmq.h"
#include "cuda_glimmer_attn.h"
#include "cuda_dflash2.h"
#include "cuda_target_sample.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "cuda_prefill.h"
#include "cuda_verify.h"
#include "oxidize/quant.h"
#include "oxidize/qwen35_delta.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ST_TOL 2e-4f

static bool st_close(const float *a, const float *b, size_t n, float tol)
{
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        float s = fabsf(a[i]) + fabsf(b[i]) + 1.0f;
        if (!isfinite(d) || d > tol * s) return false;
    }
    return true;
}

static OcError st_fail(const char *msg)
{
    fprintf(stderr, "cuda-selftest: FAIL %s\n", msg);
    return OC_ERR_BACKEND;
}

/* Check native MMA row/column order and reconstruction across both halves
 * of a tile. Include zero, constant, one-sided and mixed-sign groups. */
static bool st_draft_quantization()
{
    constexpr unsigned rows = 32, cols = 512, count = rows * cols;
    __nv_bfloat16 src[count], *input = nullptr;
    __half got[count], *decoded = nullptr;
    OcCudaWeight w = {};
    for (unsigned i = 0; i < count; i++) {
        const int v = int((i * 37 + i / cols * 11) % 127) - 63;
        const float x = i < cols ? 0.f : i < 2 * cols ? -0.5f :
                        (i / 32) % 3 == 0 ? fabsf(float(v)) / 128.f : float(v) / 64.f;
        src[i] = __float2bfloat16(x);
    }
    bool ok = cudaMalloc(&input, sizeof(src)) == cudaSuccess &&
              cudaMalloc(&decoded, sizeof(got)) == cudaSuccess &&
              cudaMemcpy(input, src, sizeof(src), cudaMemcpyHostToDevice) == cudaSuccess &&
              oc_verify_quantize_draft(&w, input, rows, cols, nullptr) &&
              oc_verify_expand(&w, decoded, nullptr) &&
              cudaMemcpy(got, decoded, sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess;
    for (unsigned i = 0; ok && i < count; i++) {
        const float error = __half2float(got[i]) - __bfloat162float(src[i]);
        ok = isfinite(error) && fabsf(error) <= (i < 2 * cols ? .001f : .10f);
    }
    cudaFree(input); cudaFree(decoded); cudaFree(w.data);
    return ok;
}

/* Check head-to-KV grouping, causal/window boundaries and the split
 * reduction. Include a device position just like captured decode. */
static bool st_glimmer_attention()
{
    constexpr unsigned capacity = 545, width = 32 * 128, stride = 2 * 128;
    const size_t qbytes = 17 * width * sizeof(float);
    const size_t cache = capacity * stride * sizeof(__half);
    float *q = (float *)malloc(qbytes), *got = (float *)malloc(qbytes);
    __half *k = (__half *)malloc(cache), *v = (__half *)malloc(cache);
    float *dq = NULL, *out = NULL;
    __half *dk = NULL, *dv = NULL;
    unsigned *pos = NULL;
    OcDraftTree tree = {}, *dt = NULL;
    /* Root, two siblings, then one descendant on each branch. */
    const unsigned parents[] = {0, 0, 0, 1, 2};
    for (unsigned i = 1; i < 5; i++) {
        tree.depth[i] = tree.depth[parents[i]] + 1;
        memcpy(tree.path[i], tree.path[parents[i]], tree.depth[i]);
        tree.path[i][tree.depth[i]] = i;
    }
    void *scratch = NULL;
    bool ok = q && got && k && v &&
        cudaMalloc(&dq, qbytes) == cudaSuccess && cudaMalloc(&out, qbytes) == cudaSuccess &&
        cudaMalloc(&dk, cache) == cudaSuccess && cudaMalloc(&dv, cache) == cudaSuccess &&
        cudaMalloc(&pos, sizeof(*pos)) == cudaSuccess &&
        cudaMalloc(&dt, sizeof(tree)) == cudaSuccess &&
        cudaMemcpy(dt, &tree, sizeof(tree), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMalloc(&scratch, oc_glimmer_attn_scratch(capacity)) == cudaSuccess;
    if (ok) {
        for (unsigned i = 0; i < 17 * width; i++) q[i] = (int(i % 79) - 39) / 32.f;
        for (unsigned i = 0; i < capacity * stride; i++) {
            k[i] = __float2half((int(i % 83) - 41) / 32.f);
            v[i] = __float2half((int(i % 101) - 50) / 64.f);
        }
        ok = cudaMemcpy(dq, q, qbytes, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dk, k, cache, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dv, v, cache, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    const struct { unsigned n, start, window; } cases[] = {
        {17, 0, 0}, {7, 279, 33}, {16, capacity - 16, 0}, {1, capacity - 1, 0},
        {5, 255, 0}, {5, 275, 3}, {5, 510, 16}, {5, 512, 0}, {17, 504, 73}, {1, 529, 81},
    };
    for (const auto &c : cases) {
        if (!ok) break;
        const bool graph = c.n == 1;
        if (graph && cudaMemcpy(pos, &c.start, sizeof(c.start),
                                cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false;
            break;
        }
        const bool branch = c.n == 5;
        const unsigned mask = c.window ? 511u : UINT32_MAX;
        oc_glimmer_attn(dq, dk, dv, out, c.n, graph ? 0 : c.start,
                         graph ? pos : NULL, c.window, mask, branch ? dt : NULL, scratch, NULL);
        ok = cudaMemcpy(got, out, c.n * width * sizeof(float),
                        cudaMemcpyDeviceToHost) == cudaSuccess;
        for (unsigned t = 0; ok && t < c.n; t++) {
            const unsigned end = c.start + (branch ? tree.depth[t] : t) + 1;
            const unsigned first = c.window && end > c.window ? end - c.window : 0;
            for (unsigned h = 0; ok && h < 32; h++) {
                const unsigned base = t * width + h * 128;
                float expected[128] = {}, denom = 0;
                for (unsigned p = first; p < end; p++) {
                    const unsigned key = branch && p >= c.start ?
                        c.start + tree.path[t][p - c.start] : p;
                    const unsigned idx = (key & mask) * stride + (h / 16) * 128;
                    float dot = 0;
                    for (unsigned d = 0; d < 128; d++)
                        dot += q[base + d] * __half2float(k[idx + d]);
                    const float a = expf(dot / sqrtf(128.f));
                    denom += a;
                    for (unsigned d = 0; d < 128; d++)
                        expected[d] += a * __half2float(v[idx + d]);
                }
                for (float &y : expected) y /= denom;
                ok = st_close(expected, got + base, 128, 1e-3f);
            }
        }
    }
    cudaFree(dq); cudaFree(out); cudaFree(dk); cudaFree(dv);
    cudaFree(pos); cudaFree(scratch); cudaFree(dt);
    free(q); free(got); free(k); free(v);
    return ok;
}

/* Include a zero row, an outlier channel and a non-tile-aligned prompt.
 * Compare the actual quantized GEMM to dequantized CPU dot products. */
static bool st_wide_int8(const OcCudaWeight &w, const uint8_t *packed, size_t row_bytes)
{
    const unsigned n = 1027, m = w.rows, k = w.cols;
    const size_t elements = (size_t)n * k;
    float *x = (float *)malloc(elements * sizeof(float));
    float *ref = (float *)malloc(k * sizeof(float)), *got = (float *)malloc(m * sizeof(float));
    float *dx = NULL, *out = NULL;
    __half *hx = NULL;
    OcCudaPrefill *p = oc_prefill_create((size_t)m * k, max(m, k), n, NULL);
    bool ok = p && ref && got && x && cudaMalloc(&dx, elements * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&hx, elements * sizeof(__half)) == cudaSuccess &&
              cudaMalloc(&out, n * m * sizeof(float)) == cudaSuccess;
    if (ok) {
        for (unsigned t = 0; t < n; t++)
            for (unsigned j = 0; j < k; j++)
                x[t * k + j] = t ? (int((t * 19 + j * 7) % 41) - 20) *
                                  (j == 17 ? 0.25f : 0.0078125f) : 0.f;
        ok = cudaMemcpy(dx, x, elements * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             oc_prefill_cast(p, dx, hx, n, k) && oc_prefill_gemm(p, &w, hx, out, n);
    }
    const unsigned sample[] = {0, 73, 1023, n - 1};
    for (unsigned t : sample) {
        if (!ok) break;
        ok = cudaMemcpy(got, out + t * m, m * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
        double error = 0, norm = 0;
        for (unsigned r = 0; ok && r < m; r++) {
            ok = oc_quant_dequant_row_scalar((OcGgufQuantizationType)w.qtype,
                    packed + r * row_bytes, row_bytes, ref, k) == OC_OK;
            if (!ok) break;
            double sum = 0;
            for (unsigned j = 0; j < k; j++) sum += ref[j] * x[t * k + j];
            error += (sum - got[r]) * (sum - got[r]);
            norm += sum * sum;
        }
        ok = ok && error <= norm * 0.0025;
    }
    oc_prefill_destroy(p);
    cudaFree(dx); cudaFree(out); cudaFree(hx);
    free(x); free(ref); free(got);
    return ok;
}

/* Temperature 1/2 gives masses 4:3:2:1 in descending token order.
 * Seed 0 draws 0.88331 at depth 0 and 0.43153 at depth 1. The siblings
 * must agree regardless of physical slot. The flat last row exercises
 * stable ties and renormalization across a partial final CDF chunk. */
static bool st_target_sample()
{
    constexpr unsigned V = 2051, rows = 4;
    float logits[rows * V] = {}, *d_logits = nullptr;
    for (unsigned row = 0; row < 3; row++) {
        for (unsigned i = 0; i < V; i++)
            logits[row * V + i] = i < V - 4 ? -120.f : 0.5f * logf(float(i - (V - 5)));
    }
    unsigned *tokens = nullptr, got[rows];
    OcDraftTree tree = {}, *d_tree = nullptr;
    tree.depth[1] = tree.depth[2] = 1;
    OcTargetSampler *sampler = nullptr;
    bool ok = cudaMalloc(&d_logits, sizeof(logits)) == cudaSuccess &&
        cudaMalloc(&tokens, sizeof(got)) == cudaSuccess &&
        cudaMalloc(&d_tree, sizeof(tree)) == cudaSuccess &&
        cudaMemcpy(d_tree, &tree, sizeof(tree), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_logits, logits, sizeof(logits), cudaMemcpyHostToDevice) == cudaSuccess &&
        oc_target_sampler_create(&sampler, V, rows, nullptr) == OC_OK;
    const struct {
        unsigned k;
        float p;
        unsigned expected[rows];
    } cases[] = {
        {0, 1.f, {V - 3, V - 2, V - 2, 1811}},
        {0, .65f, {V - 2, V - 1, V - 1, 1178}},
        {2, 1.f, {V - 2, V - 1, V - 1, 1}},
        {2, .5f, {V - 1, V - 1, V - 1, 0}},
    };
    for (const auto &test : cases) {
        ok = ok && oc_target_sample(sampler, d_logits, rows, d_tree, 0, .5f,
                                     test.k, test.p, 0, tokens) == OC_OK &&
            cudaMemcpy(got, tokens, sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess &&
            memcmp(got, test.expected, sizeof(got)) == 0;
    }
    /* One token left: no tree, but stream position must not reset. */
    ok = ok && oc_target_sample(sampler, d_logits, 1, nullptr, 2, .5f, 0, 1.f, 0, tokens) == OC_OK &&
        cudaMemcpy(got, tokens, sizeof(*got), cudaMemcpyDeviceToHost) == cudaSuccess &&
        got[0] == V - 1;
    oc_target_sampler_free(sampler);
    cudaFree(d_logits);
    cudaFree(tokens);
    cudaFree(d_tree);
    return ok;
}

OcError oc_cuda_selftest(void)
{
    if (!oc_cuda_available()) return OC_ERR_BACKEND;
    if (oc_verify_supported()) {
        if (!st_draft_quantization()) return st_fail("four-bit draft weights");
        fprintf(stderr, "cuda-selftest: BF16 to four-bit assistant tiles OK\n");
        if (!oc_draft_lookup_selftest()) return st_fail("continuation verification");
        fprintf(stderr, "cuda-selftest: history lookup, correction and final bonus token OK\n");
        if (!st_target_sample()) return st_fail("target sampling");
        fprintf(stderr, "cuda-selftest: target top-k + nucleus, partial CDF and tree RNG OK\n");
        if (!st_glimmer_attention()) return st_fail("Glimmer attention");
        fprintf(stderr, "cuda-selftest: Glimmer GQA causal, window and split KV OK\n");
    }

    /* ── unpack Q/gate ──────────────────────────────────────────────── */
    {
        const uint32_t n_heads = 24, head_dim = 256;
        const size_t n = (size_t)n_heads * head_dim;
        float *h_pack = (float *)malloc(2u * n * sizeof(float));
        float *h_q = (float *)malloc(n * sizeof(float));
        float *h_g = (float *)malloc(n * sizeof(float));
        float *want_q = (float *)malloc(n * sizeof(float));
        float *want_g = (float *)malloc(n * sizeof(float));
        if (!h_pack || !h_q || !h_g || !want_q || !want_g) return OC_ERR_OOM;
        for (size_t i = 0; i < 2u * n; i++)
            h_pack[i] = 0.01f * (float)((int)(i % 97) - 48);
        for (uint32_t h = 0; h < n_heads; h++) {
            const float *src = h_pack + (size_t)h * 2u * head_dim;
            memcpy(want_q + (size_t)h * head_dim, src, head_dim * sizeof(float));
            memcpy(want_g + (size_t)h * head_dim, src + head_dim,
                   head_dim * sizeof(float));
        }
        float *d_pack = NULL, *d_q = NULL, *d_g = NULL;
        cudaMalloc(&d_pack, 2u * n * sizeof(float));
        cudaMalloc(&d_q, n * sizeof(float));
        cudaMalloc(&d_g, n * sizeof(float));
        cudaMemcpy(d_pack, h_pack, 2u * n * sizeof(float), cudaMemcpyHostToDevice);
        if (!oc_cuda_qwen35_unpack_qgate(d_pack, d_q, d_g, n_heads, head_dim,
                                         NULL)) {
            free(h_pack); free(h_q); free(h_g); free(want_q); free(want_g);
            cudaFree(d_pack); cudaFree(d_q); cudaFree(d_g);
            return st_fail("unpack_qgate launch");
        }
        cudaMemcpy(h_q, d_q, n * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_g, d_g, n * sizeof(float), cudaMemcpyDeviceToHost);
        bool ok = st_close(h_q, want_q, n, 0.0f) && st_close(h_g, want_g, n, 0.0f);
        free(h_pack); free(h_q); free(h_g); free(want_q); free(want_g);
        cudaFree(d_pack); cudaFree(d_q); cudaFree(d_g);
        if (!ok) return st_fail("unpack_qgate");
        fprintf(stderr, "cuda-selftest: unpack_qgate 24x256 OK\n");
    }

    /* ── QK-norm + partial RoPE (Qwen3.8-27B: head 256, rope 64) ───── */
    {
        const uint32_t n_heads = 4, head_dim = 256, rope_dim = 64;
        const size_t n = (size_t)n_heads * head_dim;
        float *h = (float *)malloc(n * sizeof(float));
        float *w = (float *)malloc(head_dim * sizeof(float));
        float *want = (float *)malloc(n * sizeof(float));
        if (!h || !w || !want) return OC_ERR_OOM;
        for (size_t i = 0; i < n; i++)
            h[i] = 0.07f * (float)((int)(i % 61) - 30);
        for (uint32_t i = 0; i < head_dim; i++)
            w[i] = 0.85f + 0.001f * (float)i;
        memcpy(want, h, n * sizeof(float));
        for (uint32_t hd = 0; hd < n_heads; hd++) {
            float *row = want + (size_t)hd * head_dim;
            oc_rms_norm_f32(row, w, row, head_dim, 1e-6f);
            oc_apply_rope_f32(row, row, head_dim, rope_dim, 11, 1e7f);
        }
        float *d_x = NULL, *d_w = NULL;
        cudaMalloc(&d_x, n * sizeof(float));
        cudaMalloc(&d_w, head_dim * sizeof(float));
        cudaMemcpy(d_x, h, n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w, head_dim * sizeof(float), cudaMemcpyHostToDevice);
        if (!oc_cuda_qk_norm_rope(d_x, d_w, n_heads, head_dim, rope_dim, 11,
                                  1e7f, 1e-6f, 0.0f, 0u, NULL)) {
            free(h); free(w); free(want);
            cudaFree(d_x); cudaFree(d_w);
            return st_fail("qk_norm_rope launch");
        }
        cudaMemcpy(h, d_x, n * sizeof(float), cudaMemcpyDeviceToHost);
        bool ok = st_close(h, want, n, ST_TOL);
        free(h); free(w); free(want);
        cudaFree(d_x); cudaFree(d_w);
        if (!ok) return st_fail("qk_norm_rope");
        fprintf(stderr, "cuda-selftest: qk_norm_rope hd=256 rope=64 OK\n");
    }

    /* ── Gated DeltaNet vs CPU ──────────────────────────────────────── */
    {
        enum { NK = 2, NV = 2, DK = 8, DV = 8, KW = 4 };
        const size_t key_dim = (size_t)NK * DK;
        const size_t conv_dim = 2u * key_dim + (size_t)NV * DV;
        const size_t conv_state_len = conv_dim * (KW - 1u);
        const size_t rec_len = (size_t)NV * DV * DK;
        float *conv_state = (float *)calloc(conv_state_len, sizeof(float));
        float *recurrent = (float *)calloc(rec_len, sizeof(float));
        float *conv_w = (float *)malloc(conv_dim * KW * sizeof(float));
        float *qkv = (float *)malloc(conv_dim * sizeof(float));
        float *conv_out = (float *)malloc(conv_dim * sizeof(float));
        float ssm_a[NV], dt_bias[NV], norm_w[DV];
        float gate[NV * DV], beta[NV], alpha[NV];
        float cpu_out[NV * DV], gpu_out[NV * DV];
        if (!conv_state || !recurrent || !conv_w || !qkv || !conv_out)
            return OC_ERR_OOM;
        for (size_t i = 0; i < conv_dim * KW; i++)
            conv_w[i] = 0.04f * (float)((int)i % 9 - 4);
        for (int i = 0; i < NV; i++) {
            ssm_a[i] = -0.15f - 0.02f * (float)i;
            dt_bias[i] = 0.08f;
            beta[i] = 0.3f + 0.1f * (float)i;
            alpha[i] = -0.25f;
        }
        for (int i = 0; i < DV; i++) norm_w[i] = 0.9f + 0.01f * (float)i;
        for (size_t i = 0; i < conv_dim; i++)
            qkv[i] = 0.06f * (float)((int)i - 9);
        for (int i = 0; i < NV * DV; i++) gate[i] = 0.12f * (float)(i - 3);

        OcQwen35DeltaGeometry geometry = {NK, NV, DK, DV, KW};
        OcQwen35DeltaState state;
        if (oc_qwen35_delta_state_init(&state, &geometry, conv_state,
                                       conv_state_len, recurrent, rec_len)
            != OC_OK) {
            return st_fail("cpu delta init");
        }
        OcQwen35DeltaParams params = {
            conv_w, conv_dim * KW, ssm_a, NV, dt_bias, NV, norm_w, DV, 1e-6f,
            /*sigmoid_gate=*/false,
        };
        OcQwen35DeltaInput input = { qkv, conv_dim, gate, NV * DV, beta, NV,
                                     alpha, NV };
        if (oc_qwen35_delta_step(&state, &params, &input, conv_out, conv_dim,
                                 cpu_out, NV * DV) != OC_OK)
            return st_fail("cpu delta step");

        float *d_cs = NULL, *d_rec = NULL, *d_qkv = NULL, *d_gate = NULL;
        float *d_beta = NULL, *d_alpha = NULL, *d_cw = NULL, *d_a = NULL;
        float *d_dt = NULL, *d_nw = NULL, *d_co = NULL, *d_out = NULL;
        cudaMalloc(&d_cs, conv_state_len * sizeof(float));
        cudaMalloc(&d_rec, rec_len * sizeof(float));
        cudaMalloc(&d_qkv, conv_dim * sizeof(float));
        cudaMalloc(&d_gate, (size_t)NV * DV * sizeof(float));
        cudaMalloc(&d_beta, NV * sizeof(float));
        cudaMalloc(&d_alpha, NV * sizeof(float));
        cudaMalloc(&d_cw, conv_dim * KW * sizeof(float));
        cudaMalloc(&d_a, NV * sizeof(float));
        cudaMalloc(&d_dt, NV * sizeof(float));
        cudaMalloc(&d_nw, DV * sizeof(float));
        cudaMalloc(&d_co, conv_dim * sizeof(float));
        cudaMalloc(&d_out, (size_t)NV * DV * sizeof(float));
        cudaMemset(d_cs, 0, conv_state_len * sizeof(float));
        cudaMemset(d_rec, 0, rec_len * sizeof(float));
        cudaMemcpy(d_qkv, qkv, conv_dim * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gate, gate, (size_t)NV * DV * sizeof(float),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_beta, beta, NV * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_alpha, alpha, NV * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_cw, conv_w, conv_dim * KW * sizeof(float),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, ssm_a, NV * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_dt, dt_bias, NV * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_nw, norm_w, DV * sizeof(float), cudaMemcpyHostToDevice);
        if (!oc_cuda_qwen35_delta_step(d_cs, d_rec, d_qkv, d_gate, d_beta,
                                       d_alpha, d_cw, d_a, d_dt, d_nw, d_co,
                                       d_out, NK, NV, DK, DV, KW, 1e-6f,
                                       NULL)) {
            return st_fail("delta launch");
        }
        cudaMemcpy(gpu_out, d_out, (size_t)NV * DV * sizeof(float),
                   cudaMemcpyDeviceToHost);
        cudaFree(d_cs); cudaFree(d_rec); cudaFree(d_qkv); cudaFree(d_gate);
        cudaFree(d_beta); cudaFree(d_alpha); cudaFree(d_cw); cudaFree(d_a);
        cudaFree(d_dt); cudaFree(d_nw); cudaFree(d_co); cudaFree(d_out);
        free(conv_state); free(recurrent); free(conv_w); free(qkv); free(conv_out);
        if (!st_close(gpu_out, cpu_out, NV * DV, 5e-4f))
            return st_fail("delta_step vs CPU");
        fprintf(stderr, "cuda-selftest: gated delta vs CPU OK\n");
    }

    /* ── Q4_0 packed GEMV (A10G path for Qwen3.8-27B Q4_0) ─────────── */
    {
        const size_t rows = 32, cols = 256;
        float *src = (float *)malloc(rows * cols * sizeof(float));
        float *x = (float *)malloc(cols * sizeof(float));
        float *want = (float *)malloc(rows * sizeof(float));
        float *got = (float *)malloc(rows * sizeof(float));
        if (!src || !x || !want || !got) return OC_ERR_OOM;
        for (size_t i = 0; i < rows * cols; i++)
            src[i] = 0.02f * (float)((int)(i % 19) - 9);
        for (size_t i = 0; i < cols; i++)
            x[i] = 0.03f * (float)((int)(i % 11) - 5);

        const size_t row_bytes = oc_quantized_size(OC_QUANT_Q4_0, cols);
        uint8_t *packed = (uint8_t *)malloc(rows * row_bytes);
        float *deq = (float *)malloc(cols * sizeof(float));
        if (!packed || !deq) return OC_ERR_OOM;
        for (size_t r = 0; r < rows; r++) {
            if (oc_quant_pack_row(OC_QUANT_Q4_0, src + r * cols, cols,
                                  packed + r * row_bytes, row_bytes) != OC_OK)
                return st_fail("q4_0 pack");
            if (oc_quant_dequant_row_scalar(OC_QUANT_Q4_0,
                                            packed + r * row_bytes, row_bytes,
                                            deq, cols) != OC_OK)
                return st_fail("q4_0 dequant");
            float acc = 0.0f;
            for (size_t c = 0; c < cols; c++) acc += deq[c] * x[c];
            want[r] = acc;
        }
        uint8_t *d_w = NULL;
        float *d_x = NULL, *d_out = NULL;
        cudaMalloc(&d_w, rows * row_bytes);
        cudaMalloc(&d_x, cols * sizeof(float));
        cudaMalloc(&d_out, rows * sizeof(float));
        cudaMemcpy(d_w, packed, rows * row_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, x, cols * sizeof(float), cudaMemcpyHostToDevice);
        if (!oc_cuda_mmq_matvec(OC_QUANT_Q4_0, d_w, d_x, d_out, rows, cols,
                                NULL)) {
            return st_fail("q4_0 matvec launch");
        }
        cudaMemcpy(got, d_out, rows * sizeof(float), cudaMemcpyDeviceToHost);
        bool ok = st_close(got, want, rows, 5e-4f);
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_out);
        free(src); free(x); free(want); free(got); free(packed); free(deq);
        if (!ok) return st_fail("q4_0 matvec vs dequant");
        fprintf(stderr, "cuda-selftest: Q4_0 GEMV OK\n");
    }

    /* ── Q4_K packed GEMV (A10G path for Qwen3.5-27B Q4_K_M) ───────── */
    {
        const size_t rows = 32, cols = 256;
        float *src = (float *)malloc(rows * cols * sizeof(float));
        float *x = (float *)malloc(cols * sizeof(float));
        float *want = (float *)malloc(rows * sizeof(float));
        float *got = (float *)malloc(rows * sizeof(float));
        if (!src || !x || !want || !got) return OC_ERR_OOM;
        for (size_t i = 0; i < rows * cols; i++)
            src[i] = 0.02f * (float)((int)(i % 19) - 9);
        for (size_t i = 0; i < cols; i++)
            x[i] = 0.03f * (float)((int)(i % 11) - 5);

        const size_t row_bytes = oc_quantized_size(OC_QUANT_Q4_K_M, cols);
        uint8_t *packed = (uint8_t *)malloc(rows * row_bytes);
        float *deq = (float *)malloc(cols * sizeof(float));
        if (!packed || !deq) return OC_ERR_OOM;
        for (size_t r = 0; r < rows; r++) {
            if (oc_quant_pack_row(OC_QUANT_Q4_K_M, src + r * cols, cols,
                                  packed + r * row_bytes, row_bytes) != OC_OK)
                return st_fail("q4_k pack");
            if (oc_quant_dequant_row_scalar(OC_QUANT_Q4_K_M,
                                            packed + r * row_bytes, row_bytes,
                                            deq, cols) != OC_OK)
                return st_fail("q4_k dequant");
            float acc = 0.0f;
            for (size_t c = 0; c < cols; c++) acc += deq[c] * x[c];
            want[r] = acc;
        }
        uint8_t *d_w = NULL;
        float *d_x = NULL, *d_out = NULL;
        cudaMalloc(&d_w, rows * row_bytes);
        cudaMalloc(&d_x, cols * sizeof(float));
        cudaMalloc(&d_out, rows * sizeof(float));
        cudaMemcpy(d_w, packed, rows * row_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, x, cols * sizeof(float), cudaMemcpyHostToDevice);
        if (!oc_cuda_mmq_matvec(OC_QUANT_Q4_K_M, d_w, d_x, d_out, rows, cols,
                                NULL)) {
            return st_fail("q4_k matvec launch");
        }
        cudaMemcpy(got, d_out, rows * sizeof(float), cudaMemcpyDeviceToHost);
        bool ok = st_close(got, want, rows, 5e-4f);
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_out);
        free(src); free(x); free(want); free(got); free(packed); free(deq);
        if (!ok) return st_fail("q4_k matvec vs dequant");
        fprintf(stderr, "cuda-selftest: Q4_K GEMV OK\n");
    }

    /* ── Q4_K + Q6_K int8-mma batched GEMM (prefill path) ──────────── */
    {
        const size_t rows = 1024, cols = 512, n_tok = 128, ng = cols / 32;
        float *x = (float *)malloc(n_tok * cols * sizeof(float));
        float *want = (float *)malloc(n_tok * rows * sizeof(float));
        float *got = (float *)malloc(n_tok * rows * sizeof(float));
        float *deq = (float *)malloc(cols * sizeof(float));
        /* CPU replica of k_mmq_quant_x: per-32 int8 + scale + fp32 sum. */
        float *xq_s = (float *)malloc(n_tok * cols * sizeof(float));
        if (!x || !want || !got || !deq || !xq_s) return OC_ERR_OOM;
        for (size_t i = 0; i < n_tok * cols; i++)
            x[i] = 0.03f * (float)((int)(i % 23) - 11);
        for (size_t t = 0; t < n_tok; t++)
            for (size_t g = 0; g < ng; g++) {
                float amax = 0.0f;
                for (size_t j = 0; j < 32; j++)
                    if (fabsf(x[t*cols+g*32+j]) > amax)
                        amax = fabsf(x[t*cols+g*32+j]);
                const float s = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                for (size_t j = 0; j < 32; j++) {
                    float q = x[t*cols+g*32+j] / s;
                    int qi = (int)lrintf(q);
                    if (qi > 127) qi = 127; if (qi < -127) qi = -127;
                    xq_s[t*cols+g*32+j] = s * (float)qi;
                }
            }
        const OcGgufQuantizationType types[2] = { OC_QUANT_Q4_K_M,
                                                  OC_QUANT_Q6_K };
        for (uint32_t ty = 0; ty < 2; ty++) {
            const OcGgufQuantizationType qt = types[ty];
            const size_t row_bytes = oc_quantized_size(qt, cols);
            const size_t dev_rb = oc_cuda_mmq_row_bytes(qt, cols);
            uint8_t *packed = (uint8_t *)malloc(rows * row_bytes);
            uint8_t *dev_packed = (uint8_t *)malloc(rows * dev_rb);
            float *src = (float *)malloc(rows * cols * sizeof(float));
            if (!packed || !dev_packed || !src) return OC_ERR_OOM;
            for (size_t i = 0; i < rows * cols; i++)
                src[i] = 0.02f * (float)((int)(i % 19) - 9);
            for (size_t r = 0; r < rows; r++) {
                if (oc_quant_pack_row(qt, src + r * cols, cols,
                                      packed + r * row_bytes,
                                      row_bytes) != OC_OK)
                    return st_fail("gemm pack");
                memset(dev_packed + r * dev_rb, 0, dev_rb);
                size_t sb, db, nb;
                if (!oc_cuda_mmq_block_layout(qt, cols, &sb, &db, &nb))
                    return st_fail("gemm layout");
                for (size_t b = 0; b < nb; b++)
                    memcpy(dev_packed + r * dev_rb + b * db,
                           packed + r * row_bytes + b * sb, sb);
            }
            /* CPU reference: dequant(w) . int8-requantized x, per row+tok */
            for (size_t r = 0; r < rows; r++) {
                if (oc_quant_dequant_row_scalar(qt, packed + r * row_bytes,
                                                row_bytes, deq,
                                                cols) != OC_OK)
                    return st_fail("gemm dequant");
                for (size_t t = 0; t < n_tok; t++) {
                    double acc = 0.0;
                    for (size_t c = 0; c < cols; c++)
                        acc += (double)deq[c] * (double)xq_s[t*cols+c];
                    want[t * rows + r] = (float)acc;
                }
            }
            uint8_t *d_w = NULL;
            float *d_x = NULL, *d_out = NULL;
            int8_t *d_xq = NULL;
            float *d_xsc = NULL;
            int32_t *d_xqs = NULL;
            void *d_xh = NULL;
            cudaMalloc(&d_w, rows * dev_rb);
            cudaMalloc(&d_x, n_tok * cols * sizeof(float));
            cudaMalloc(&d_out, n_tok * rows * sizeof(float));
            cudaMalloc(&d_xq, n_tok * cols);
            cudaMalloc(&d_xsc, n_tok * ng * 2 * sizeof(float));
            cudaMalloc(&d_xqs, n_tok * ng * 2 * sizeof(int32_t));
            cudaMalloc(&d_xh, n_tok * cols * 2);
            cudaMemcpy(d_w, dev_packed, rows * dev_rb, cudaMemcpyHostToDevice);
            cudaMemcpy(d_x, x, n_tok * cols * sizeof(float),
                       cudaMemcpyHostToDevice);
            bool ok = oc_cuda_mmq_quantize_x(d_x, d_xq, d_xsc, d_xqs, d_xh,
                                             (uint32_t)n_tok, cols, cols,
                                             NULL)
                   && oc_cuda_mmq_matvec_xq(qt, d_w, d_xq, d_xsc, d_xqs, d_xh,
                                            d_out, (uint32_t)n_tok, rows,
                                            rows, cols, NULL)
                   && cudaDeviceSynchronize() == cudaSuccess;
            if (ok)
                cudaMemcpy(got, d_out, n_tok * rows * sizeof(float),
                           cudaMemcpyDeviceToHost);
            ok = ok && st_close(got, want, n_tok * rows, 3e-3f);
            /* Wide tiles use the original activation rather than xq. Use
             * the existing reference's requantized floats as input to
             * isolate packed-weight expansion, orientation and strides. */
            OcCudaPrefill *p = oc_prefill_create(rows * cols, max(rows, cols), 0, NULL);
            OcCudaWeight w = {d_w, dev_rb, (uint32_t)qt, rows, cols, true, false};
            ok = ok && p &&
                cudaMemcpy(d_x, xq_s, n_tok * cols * sizeof(float),
                           cudaMemcpyHostToDevice) == cudaSuccess &&
                oc_prefill_cast(p, d_x, d_xh, n_tok, cols) &&
                oc_prefill_gemm(p, &w, d_xh, d_out, n_tok - 1) &&
                cudaMemcpy(got, d_out, (n_tok - 1) * rows * sizeof(float),
                           cudaMemcpyDeviceToHost) == cudaSuccess &&
                st_close(got, want, (n_tok - 1) * rows, 1e-3f);
            if (ok && oc_verify_supported()) {
                /* Compare both integer MMA fragment sizes, a partial final
                 * tile and the wide re-expansion of the very same weights. */
                ok = oc_verify_repack(&w, NULL);
                d_w = (uint8_t *)w.data;
                ok = ok && cudaMemcpy(d_x, x, n_tok * cols * sizeof(float),
                                       cudaMemcpyHostToDevice) == cudaSuccess;
                const uint32_t sizes[] = {1, 7, 8, 15, 16, 17, 48, 49, 64, 65, 127};
                for (uint32_t len : sizes) {
                    if (!ok) break;
                    ok = oc_verify_inputs(d_x, d_xh, len, cols, NULL) &&
                         oc_verify_project(&w, d_xh, d_out, len, NULL) &&
                         cudaMemcpy(got, d_out, len * rows * sizeof(float),
                                    cudaMemcpyDeviceToHost) == cudaSuccess &&
                         st_close(got, want, len * rows, 3e-3f);
                }
                ok = ok && cudaMemcpy(d_x, xq_s, n_tok * cols * sizeof(float),
                                       cudaMemcpyHostToDevice) == cudaSuccess &&
                     oc_prefill_cast(p, d_x, d_xh, n_tok, cols) &&
                     oc_prefill_gemm(p, &w, d_xh, d_out, n_tok) &&
                     cudaMemcpy(got, d_out, n_tok * rows * sizeof(float),
                                cudaMemcpyDeviceToHost) == cudaSuccess &&
                     st_close(got, want, n_tok * rows, 1e-3f);
                if (ok) ok = st_wide_int8(w, packed, row_bytes);
                if (ok)
                    fprintf(stderr, "cuda-selftest: %s integer MMA verify + FP16/INT8 prefill OK\n",
                            ty == 0 ? "Q4_K" : "Q6_K");
            }
            oc_prefill_destroy(p);
            cudaFree(d_w); cudaFree(d_x); cudaFree(d_out);
            cudaFree(d_xq); cudaFree(d_xsc); cudaFree(d_xqs); cudaFree(d_xh);
            free(packed); free(dev_packed); free(src);
            if (!ok)
                return st_fail(ty == 0 ? "gemm_xq q4_k" : "gemm_xq q6_k");
            fprintf(stderr, "cuda-selftest: %s MMA GEMM 128x1024x512 OK\n",
                    ty == 0 ? "Q4_K" : "Q6_K");
        }
        free(x); free(want); free(got); free(deq); free(xq_s);
    }

    fprintf(stderr, "cuda-selftest: all checks passed\n");
    return OC_OK;
}
