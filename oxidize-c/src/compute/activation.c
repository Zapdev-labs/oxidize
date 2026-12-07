/*
 * activation.c — RMSNorm, RoPE, SwiGLU scalar reference implementations.
 *
 * Port of oxidize-core/src/compute/tensor/kernels/activation.rs. Bit-exact
 * with the Rust scalar reference (VAL-FWD-001..004).
 */
#include "oxidize/activation.h"
#include "oxidize/attn_kernels.h"

#include <math.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

void oc_rms_norm_f32(const float *x, const float *weight, float *out,
                    size_t n, float eps)
{
    float ss = oc_attn_dot_f32(x, x, n);
    float inv_rms = 1.0f / sqrtf(ss / (float)n + eps);
    oc_attn_rms_apply_f32(x, weight, inv_rms, out, n);
}

#if defined(__x86_64__) || defined(__i386__)
#include "oxidize/simd.h"
/* e^x via 2^n * poly(r), r = x - n*ln2, |r| <= ln2/2. Degree-5 minimax,
 * ~1e-7 relative — the silu tests tolerate 1e-5 and the activations are
 * re-quantized to Q8_0 by the next matmul anyway. */
__attribute__((target("avx2,fma")))
static __m256 exp256_ps(__m256 x)
{
    const __m256 ln2hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2lo = _mm256_set1_ps(-0.00021219444005469057f);
    const __m256 invln2 = _mm256_set1_ps(1.4426950408889634f);
    x = _mm256_min_ps(x, _mm256_set1_ps(88.0f));
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.0f));
    const __m256 nf = _mm256_round_ps(_mm256_mul_ps(x, invln2),
                                      _MM_FROUND_TO_NEAREST_INT
                                      | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(nf, ln2hi, x);
    r = _mm256_fnmadd_ps(nf, ln2lo, r);
    /* minimax for e^r on [-ln2/2, ln2/2] */
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r);
    p = _mm256_add_ps(p, _mm256_set1_ps(1.0f));
    const __m256i n2 = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(nf),
                         _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(n2));
}

__attribute__((target("avx2,fma")))
static void swiglu_avx2(float *gate, const float *up, size_t n)
{
    const __m256 one = _mm256_set1_ps(1.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 u = _mm256_loadu_ps(up + i);
        const __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one,
                                            exp256_ps(_mm256_sub_ps(
                                                _mm256_setzero_ps(), g))));
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(_mm256_mul_ps(g, sig), u));
    }
    for (; i < n; i++) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + expf(-g));
        gate[i] = g * sig * up[i];
    }
}

void oc_swiglu_inplace_f32(float *gate, const float *up, size_t n)
{
    const OcSimdCaps *sc = oc_simd_caps();
    if (sc->has_fma &&
        (sc->level == OC_SIMD_AVX2 || sc->level == OC_SIMD_AVX512)) {
        swiglu_avx2(gate, up, n);
        return;
    }
    for (size_t i = 0; i < n; i++) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + expf(-g));
        gate[i] = g * sig * up[i];
    }
}
#else
void oc_swiglu_inplace_f32(float *gate, const float *up, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + expf(-g));
        gate[i] = g * sig * up[i];
    }
}
#endif

float oc_gelu_exact_f32(float x)
{
    return 0.5f * x * (1.0f + erff(x / 1.41421356f));
}

float oc_gelu_approx_f32(float x)
{
    const float c = 0.7978845608f; /* sqrt(2/pi) */
    float inner = c * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

void oc_geglu_inplace_f32(float *gate, const float *up, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        gate[i] = oc_gelu_exact_f32(gate[i]) * up[i];
    }
}

void oc_apply_rope_f32(const float *in, float *out, size_t head_dim,
                      size_t rope_len, int64_t position, float theta)
{
    if (rope_len > head_dim) rope_len = head_dim;
    /* Position 0 fast path: no rotation. */
    if (position == 0) {
        if (in != out) {
            for (size_t i = 0; i < head_dim; i++) out[i] = in[i];
        }
        return;
    }
    /* Copy unrotated tail (partial RoPE) first in case in/out alias. */
    for (size_t i = rope_len; i < head_dim; i++) {
        out[i] = in[i];
    }
    if (rope_len == 0) return;
    size_t half = rope_len / 2;
    /* freq starts at 1.0 (= theta^0) and is multiplied by theta^(-2/rope_len)
     * each step. Pair i uses freq = theta^(-2*i/rope_len).
     * The decay spans the rotary sub-block, not the whole head: under partial
     * RoPE (qwen35 rotates 64 of 256 dims) normalizing by head_dim would leave
     * the highest pair at theta^(-62/256) instead of theta^(-62/64). Same
     * convention as oc_apply_rope_yarn_scaled_f32 below and llama.cpp's n_rot. */
    float freq_mul = powf(theta, -2.0f / (float)rope_len);
    float freq = 1.0f;
    /* If in/out alias, we must read both halves before writing. Use a local
     * copy of the low half to avoid clobbering reads of the high half. */
    for (size_t i = 0; i < half; i++) {
        float x0 = in[i];
        float x1 = in[half + i];
        float angle = (float)position * freq;
        float c = cosf(angle);
        float s = sinf(angle);
        out[i]        = x0 * c - x1 * s;
        out[half + i] = x0 * s + x1 * c;
        freq *= freq_mul;
    }
}

/* Interleaved ("NORM") RoPE: rotates the pair (2i, 2i+1) rather than
 * (i, i + rope_len/2).
 *
 * These are the two conventions in the wild and they are NOT interchangeable
 * — each assigns a different frequency to a given dimension, so using the
 * wrong one produces text that is locally plausible and globally wrong.
 * oc_apply_rope_f32 above implements the split-half (GPT-NeoX) form, which is
 * what Qwen-family GGUFs want; llama.cpp calls this one LLAMA_ROPE_TYPE_NORM
 * and uses it for the Llama and Muse Glimmer families, whose converters
 * pre-permute Q/K so that the interleaved form is the correct one.
 *
 * Dimensions at or above `rope_len` are copied through (partial RoPE), and
 * `in` may alias `out`. */
void oc_apply_rope_norm_f32(const float *in, float *out, size_t head_dim,
                            size_t rope_len, int64_t position, float theta)
{
    if (rope_len > head_dim) rope_len = head_dim;
    if (position == 0) {
        if (in != out) {
            for (size_t i = 0; i < head_dim; i++) out[i] = in[i];
        }
        return;
    }
    for (size_t i = rope_len; i < head_dim; i++) out[i] = in[i];
    if (rope_len == 0) return;

    /* Pair p = i/2 uses freq = theta^(-2p/rope_len), the same frequency
     * ladder as the split-half form — only the pairing differs. */
    const float freq_mul = powf(theta, -2.0f / (float)rope_len);
    float freq = 1.0f;
    for (size_t i = 0; i + 1 < rope_len; i += 2) {
        const float x0 = in[i];
        const float x1 = in[i + 1];
        const float angle = (float)position * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        out[i]     = x0 * c - x1 * s;
        out[i + 1] = x0 * s + x1 * c;
        freq *= freq_mul;
    }
}

/* ─── Softmax ──────────────────────────────────────────────────────────── */

void oc_softmax_f32(const float *input, float *output, size_t n)
{
    if (n == 0 || !input || !output) return;

    float max_val = input[0];
    for (size_t i = 1; i < n; i++) {
        if (input[i] > max_val) max_val = input[i];
    }

    double sum_exp = 0.0;
    for (size_t i = 0; i < n; i++) {
        float e = expf(input[i] - max_val);
        output[i] = e;
        sum_exp += (double)e;
    }

    float inv_sum = (float)(1.0 / sum_exp);
    for (size_t i = 0; i < n; i++)
        output[i] *= inv_sum;
}

/* ─── LayerNorm ────────────────────────────────────────────────────────── */

void oc_layer_norm_f32(const float *input, const float *weight, const float *bias,
                        float *output, size_t n, float eps)
{
    if (n == 0 || !input || !weight || !bias || !output) return;

    float mean = 0.0f;
    for (size_t i = 0; i < n; i++) mean += input[i];
    mean /= (float)n;

    float variance = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float centered = input[i] - mean;
        variance += centered * centered;
    }
    variance /= (float)n;

    float inv_std = 1.0f / sqrtf(variance + eps);
    for (size_t i = 0; i < n; i++)
        output[i] = (input[i] - mean) * inv_std * weight[i] + bias[i];
}

/* ─── SwiGLU (non-inplace) ────────────────────────────────────────────── */

void oc_swiglu_f32(const float *gate, const float *up, float *output, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        float g = gate[i];
        float sigmoid = 1.0f / (1.0f + expf(-g));
        output[i] = g * sigmoid * up[i];
    }
}

/* ─── Scaled Dot-Product Attention ────────────────────────────────────── */

void oc_scaled_dot_product_attention_f32(const float *query,
                                          const float *key,
                                          const float *value,
                                          size_t seq_len, size_t dim,
                                          float *output)
{
    if (!query || !key || !value || !output || dim == 0) return;

    for (size_t i = 0; i < dim; i++) output[i] = 0.0f;
    if (seq_len == 0) return;

    float scale = 1.0f / sqrtf((float)dim);

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float *acc = output;

    for (size_t t = 0; t < seq_len; t++) {
        const float *k_row = &key[t * dim];
        const float *v_row = &value[t * dim];

        float score = 0.0f;
        for (size_t i = 0; i < dim; i++)
            score += query[i] * k_row[i];
        score *= scale;

        float old_max = running_max;
        if (score > running_max) {
            running_max = score;
            float rescale = expf(old_max - running_max);
            running_sum = running_sum * rescale + 1.0f;
            for (size_t i = 0; i < dim; i++)
                acc[i] = acc[i] * rescale + v_row[i];
        } else {
            float e = expf(score - running_max);
            running_sum += e;
            for (size_t i = 0; i < dim; i++)
                acc[i] += v_row[i] * e;
        }
    }

    float inv_sum = 1.0f / running_sum;
    for (size_t i = 0; i < dim; i++)
        acc[i] *= inv_sum;
}

/* ─── Qwen-style RMSNorm ───────────────────────────────────────────────── */

void oc_rms_norm_f32_qwen(const float *x, const float *weight, float *out,
                           size_t n, float eps, bool weight_plus_one)
{
    if (!x || !weight || !out || n == 0) return;

    float ss = 0.0f;
    for (size_t i = 0; i < n; i++)
        ss += x[i] * x[i];

    float inv_rms = 1.0f / sqrtf(ss / (float)n + eps);
    for (size_t i = 0; i < n; i++) {
        float w = weight_plus_one ? (1.0f + weight[i]) : weight[i];
        out[i] = x[i] * inv_rms * w;
    }
}
void oc_apply_rope_yarn_f32(const float *in, float *out, size_t head_dim,
                             size_t rope_len, int64_t position, float theta,
                             float yarn_factor, uint32_t yarn_orig_ctx)
{
    /* Default amplitude: 1 + 0.1*ln(factor), the standard YaRN mscale. */
    oc_apply_rope_yarn_scaled_f32(in, out, head_dim, rope_len, position, theta,
                                  yarn_factor, yarn_orig_ctx, -1.0f);
}

/* norm_pairs: rotate (2i, 2i+1) like oc_apply_rope_norm_f32 instead of
 * (i, i + half). Frequencies, ramp and amplitude are the same either way. */
static void rope_yarn(const float *in, float *out, size_t head_dim, size_t rope_len, int64_t position,
                      float theta, float yarn_factor, uint32_t yarn_orig_ctx, float attn_factor,
                      bool norm_pairs)
{
    bool yarn = yarn_factor > 1.0f && yarn_orig_ctx > 0;
    if (!yarn) {
        if (norm_pairs)
            oc_apply_rope_norm_f32(in, out, head_dim, rope_len, position, theta);
        else
            oc_apply_rope_f32(in, out, head_dim, rope_len, position, theta);
        return;
    }
    if (rope_len > head_dim) rope_len = head_dim;
    float mscale = (attn_factor >= 0.0f) ? attn_factor
                                         : (1.0f + 0.1f * logf(yarn_factor));
    if (position == 0) {
        if (in != out)
            for (size_t i = 0; i < head_dim; i++) out[i] = in[i];
        for (size_t i = 0; i < rope_len; i++) out[i] *= mscale;
        return;
    }
    /* Copy unrotated tail. */
    for (size_t i = rope_len; i < head_dim; i++) out[i] = in[i];

    size_t half = rope_len / 2;
    float freq_mul = powf(theta, -2.0f / (float)rope_len);
    float freq = 1.0f;

    /* YaRN parameters (matching Rust apply_rope_f32_yarn). */
    float freq_scale = 1.0f / yarn_factor;
    /* attn_factor < 0 means "use the standard YaRN mscale". deepseek_yarn
     * passes an explicit value instead, because its mscale/mscale_all_dim
     * pair decides how much of the correction rides on cos/sin versus the
     * softmax scale -- and for LongCat (both terms 1) the RoPE share is
     * exactly 1.0, so baking 1.4787 in here would double-count against the
     * mscale_all_dim^2 already folded into the attention scale. */
    /* Compute correction range.
     * corr_dim(n_dims, orig_ctx, n_rot, base) =
     *   n_dims * ln(orig_ctx / (n_rot * 2*PI)) / (2 * ln(base)) */
    float base_log = 2.0f * logf(theta);
    float ratio_fast = (float)yarn_orig_ctx / (32.0f * 2.0f * 3.14159265f);
    float ratio_slow = (float)yarn_orig_ctx / (1.0f * 2.0f * 3.14159265f);
    float corr_lo = floorf((float)rope_len * logf(ratio_fast) / base_log);
    float corr_hi = ceilf((float)rope_len * logf(ratio_slow) / base_log);
    if (corr_lo < 0.0f) corr_lo = 0.0f;
    if (corr_hi > (float)rope_len - 1.0f) corr_hi = (float)rope_len - 1.0f;
    float denom = corr_hi - corr_lo;

    float pos_f = (float)position;

    for (size_t i = 0; i < half; i++) {
        const size_t i0 = norm_pairs ? 2 * i : i, i1 = norm_pairs ? 2 * i + 1 : half + i;
        float x0 = in[i0];
        float x1 = in[i1];
        float theta_extrap = pos_f * freq;
        float theta_interp = theta_extrap * freq_scale;
        float ramp = 1.0f - ((float)i - corr_lo) /
                     (denom > 0.001f ? denom : 0.001f);
        if (ramp < 0.0f) ramp = 0.0f;
        if (ramp > 1.0f) ramp = 1.0f;
        float angle = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
        float c = cosf(angle) * mscale;
        float s = sinf(angle) * mscale;
        out[i0] = x0 * c - x1 * s;
        out[i1] = x0 * s + x1 * c;
        freq *= freq_mul;
    }
}

void oc_apply_rope_yarn_scaled_f32(const float *in, float *out, size_t head_dim,
                                    size_t rope_len, int64_t position,
                                    float theta, float yarn_factor,
                                    uint32_t yarn_orig_ctx, float attn_factor)
{
    rope_yarn(in, out, head_dim, rope_len, position, theta, yarn_factor, yarn_orig_ctx, attn_factor, false);
}

void oc_apply_rope_yarn_norm_f32(const float *in, float *out, size_t head_dim,
                                  size_t rope_len, int64_t position, float theta,
                                  float yarn_factor, uint32_t yarn_orig_ctx)
{
    rope_yarn(in, out, head_dim, rope_len, position, theta, yarn_factor, yarn_orig_ctx, -1.0f, true);
}
