/*
 * test_sampling.c — sampler tests.
 *
 * Asserts:
 *   - greedy = argmax (VAL-SAMP-001)
 *   - temperature=0 falls back to greedy (VAL-SAMP-002)
 *   - repeat-penalty reduces the probability of recent tokens (VAL-SAMP-003)
 *   - top-k restricts sampling to the K highest logits (VAL-SAMP-004)
 *   - top-p restricts to the nucleus (VAL-SAMP-005)
 *   - deterministic given seed (VAL-SAMP-006)
 *
 * Stochastic assertions are statistical: with a fixed seed the result is
 * reproducible; we verify the sampled token is within the allowed candidate
 * set rather than asserting an exact token (which would be brittle to RNG
 * ordering changes).
 */
#include <criterion/criterion.h>

#include "oxidize/sampling.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

Test(sampling, greedy_returns_argmax)
{
    float logits[] = {0.1f, 3.0f, -1.0f, 2.0f};
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    uint32_t t = oc_sample(logits, 4, &cfg, NULL, 0);
    cr_assert_eq(t, 1u, "argmax of [0.1,3,-1,2] is index 1");
}

Test(sampling, temperature_zero_is_greedy)
{
    float logits[] = {1.0f, 5.0f, 2.0f};
    OcSamplerConfig cfg = { OC_SAMPLER_TEMPERATURE, 0.0f, 0u, 1.0f, 1.0f, 0ull, 10.0f, 5.0f, 0.1f, 0.0f };
    uint32_t t = oc_sample(logits, 3, &cfg, NULL, 0);
    cr_assert_eq(t, 1u, "T=0 must fall back to greedy/argmax");
}

Test(sampling, null_config_is_greedy)
{
    float logits[] = {-5.0f, 10.0f, 0.0f};
    cr_assert_eq(oc_sample(logits, 3, NULL, NULL, 0), 1u);
}

Test(sampling, empty_vocabulary_returns_sentinel)
{
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cr_assert_eq(oc_sample(NULL, 0, &cfg, NULL, 0), UINT32_MAX);
    float mu = cfg.mu;
    uint64_t rng = 1;
    cr_assert_eq(oc_mirostat_v2_sample(NULL, 0, &cfg, &mu, &rng), UINT32_MAX);
}

Test(sampling, argmax_handles_ties_deterministically)
{
    /* Two equal maxima — argmax must pick the FIRST (lowest index). */
    float logits[] = {5.0f, 5.0f, 5.0f};
    cr_assert_eq(oc_argmax(logits, 3), 0u);
}

Test(sampling, repeat_penalty_lowers_recent_token_prob)
{
    /* Token 1 has the highest logit, but it's the recent token. With a
     * penalty > 1, token 1's logit is divided, so under greedy sampling the
     * argmax may flip to token 2. Use a strong penalty. */
    float logits[] = {0.0f, 4.0f, 3.9f};
    uint32_t recent[] = {1};
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    /* No penalty: argmax = 1. */
    cr_assert_eq(oc_sample(logits, 3, &cfg, NULL, 0), 1u);
    /* With penalty 10: logit[1] = 0.4 < logit[2] = 3.9 → argmax flips to 2. */
    cfg.repeat_penalty = 10.0f;
    uint32_t t = oc_sample(logits, 3, &cfg, recent, 1);
    cr_assert_eq(t, 2u, "penalty must lower token 1 below token 2");
}

Test(sampling, repeat_penalty_noop_when_one)
{
    float logits[] = {1.0f, 2.0f, 3.0f};
    float copy[3];
    memcpy(copy, logits, sizeof(logits));
    oc_apply_repeat_penalty(logits, 3, NULL, 0, 1.0f);
    cr_assert_arr_eq(logits, copy, sizeof(logits), "penalty=1 is identity");
}

Test(sampling, greedy_subunit_penalty_can_promote_recent_token)
{
    const float logits[][2] = {{4.0f, 3.0f}, {-2.0f, -3.0f}};
    const uint32_t recent[] = {1};
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.repeat_penalty = 0.5f;
    for (size_t i = 0; i < 2; i++)
        cr_assert_eq(oc_sample(logits[i], 2, &cfg, recent, 1), 1u);
}

Test(sampling, greedy_matches_copied_penalties_with_large_recent_list)
{
    float logits[1024], penalized[1024];
    uint32_t recent[16384];
    for (size_t i = 0; i < 1024; i++)
        logits[i] = (float)((int)(i % 101) - 50) / 10.0f;
    for (size_t i = 0; i < 16384; i++)
        recent[i] = (uint32_t)(i % 1027); /* Includes invalid token IDs. */
    const float penalties[] = {0.5f, 0.0f, 1.0f, 1.1f, 2.0f};
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    for (size_t p = 0; p < sizeof(penalties) / sizeof(penalties[0]); p++) {
        cfg.repeat_penalty = penalties[p];
        memcpy(penalized, logits, sizeof(logits));
        oc_apply_repeat_penalty(penalized, 1024, recent, 16384, penalties[p]);
        cr_assert_eq(oc_sample(logits, 1024, &cfg, recent, 16384),
                     oc_argmax(penalized, 1024));
    }
}

Test(sampling, top_k_restricts_to_k_candidates)
{
    /* logits: token 0 = 100 (dominant), others tiny. top_k=2 keeps {0,1}.
     * With seed fixed, the sample must be in {0,1}. */
    float logits[] = {100.0f, 1.0f, 0.5f, 0.1f, 0.0f};
    OcSamplerConfig cfg = { OC_SAMPLER_TOP_K, 1.0f, 2u, 1.0f, 1.0f, 42ull, 10.0f, 5.0f, 0.1f, 0.0f };
    /* Run many seeds; every result must be 0 or 1 (the top-2). */
    for (uint64_t s = 1; s < 50; s++) {
        cfg.seed = s;
        uint32_t t = oc_sample(logits, 5, &cfg, NULL, 0);
        cr_assert(t == 0u || t == 1u, "top_k=2 sampled token %u (seed %llu)",
                  t, (unsigned long long)s);
    }
}

Test(sampling, top_k_one_is_argmax)
{
    float logits[] = {0.0f, 9.0f, 1.0f};
    OcSamplerConfig cfg = { OC_SAMPLER_TOP_K, 1.0f, 1u, 1.0f, 1.0f, 7ull, 10.0f, 5.0f, 0.1f, 0.0f };
    cr_assert_eq(oc_sample(logits, 3, &cfg, NULL, 0), 1u);
}

Test(sampling, top_p_nucleus_dominant_token)
{
    /* One token with overwhelming probability → nucleus is just {0}. */
    float logits[] = {100.0f, 0.0f, 0.0f, 0.0f};
    OcSamplerConfig cfg = { OC_SAMPLER_TOP_P, 1.0f, 0u, 0.9f, 1.0f, 3ull, 10.0f, 5.0f, 0.1f, 0.0f };
    for (uint64_t s = 1; s < 20; s++) {
        cfg.seed = s;
        cr_assert_eq(oc_sample(logits, 4, &cfg, NULL, 0), 0u,
                     "nucleus must be {0} for dominant token");
    }
}

Test(sampling, deterministic_given_seed)
{
    float logits[] = {1.0f, 2.0f, 3.0f, 2.5f, 1.5f};
    OcSamplerConfig cfg = { OC_SAMPLER_TEMPERATURE, 0.8f, 0u, 1.0f, 1.0f, 12345ull, 10.0f, 5.0f, 0.1f, 0.0f };
    uint32_t a = oc_sample(logits, 5, &cfg, NULL, 0);
    uint32_t b = oc_sample(logits, 5, &cfg, NULL, 0);
    cr_assert_eq(a, b, "same seed must yield same token");
}

Test(sampling, temperature_scales_logits_before_softmax)
{
    /* Very low temperature → near-greedy (argmax wins). */
    float logits[] = {1.0f, 2.0f, 1.5f};
    OcSamplerConfig cfg = { OC_SAMPLER_TEMPERATURE, 0.01f, 0u, 1.0f, 1.0f, 99ull, 10.0f, 5.0f, 0.1f, 0.0f };
    uint32_t t = oc_sample(logits, 3, &cfg, NULL, 0);
    cr_assert_eq(t, 1u, "low T must concentrate on argmax");
}

Test(sampling, out_of_range_recent_token_ignored)
{
    /* recent token id >= vocab_size must not crash. */
    float logits[] = {0.0f, 1.0f, 2.0f};
    uint32_t recent[] = {999};
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.repeat_penalty = 5.0f;
    cr_assert_eq(oc_sample(logits, 3, &cfg, recent, 1), 2u);
}

Test(sampling, mirostat_v2_returns_in_range_token)
{
    /* With any seed, the sampled token must be a valid vocab index. */
    float logits[] = {1.0f, 2.0f, 3.0f, 2.5f, 1.5f};
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.type = OC_SAMPLER_MIROSTAT_V2;
    cfg.tau = 5.0f;
    cfg.eta = 0.1f;
    cfg.mu = 10.0f;
    for (uint64_t s = 1; s < 25; s++) {
        cfg.seed = s;
        uint32_t t = oc_sample(logits, 5, &cfg, NULL, 0);
        cr_assert(t < 5u, "mirostat sampled out-of-range token %u", t);
    }
}

Test(sampling, mirostat_v2_updates_mu)
{
    /* The dedicated oc_mirostat_v2_sample must mutate *mu on each call. */
    float logits[] = {0.5f, 1.0f, 2.0f, 1.5f, 0.25f, 0.1f};
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.type = OC_SAMPLER_MIROSTAT_V2;
    cfg.tau = 3.0f;
    cfg.eta = 0.1f;
    cfg.mu = 2.0f;

    float mu = cfg.mu;
    uint64_t rng = 42ull;
    float mu_prev = mu;
    uint32_t t = oc_mirostat_v2_sample(logits, 6, &cfg, &mu, &rng);
    cr_assert(t < 6u, "mirostat v2 sampled out-of-range token %u", t);
    cr_assert(mu >= 0.0f, "mu must be non-negative after update (got %f)", mu);
    cr_assert(mu <= 2.0f * cfg.tau + 1e-5f,
              "mu must be <= 2*tau (got %f, tau=%f)", mu, cfg.tau);
    cr_assert_neq(mu, mu_prev, "Mirostat must update mu");
    cr_assert_neq(rng, 42ull, "Mirostat must advance the RNG state");
}

Test(sampling, oc_sample_persists_mirostat_mu)
{
    float logits[] = { 3.0f, 2.0f, 1.0f, 0.0f };
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.type = OC_SAMPLER_MIROSTAT_V2;
    cfg.tau = 2.0f;
    cfg.eta = 0.2f;
    cfg.mu = 1.5f;
    float before = cfg.mu;
    cr_assert_lt(oc_sample(logits, 4, &cfg, NULL, 0), 4);
    cr_assert_neq(cfg.mu, before);
}

Test(sampling, typical_zero_uses_unfiltered_distribution)
{
    float logits[] = { 0.0f, 1.0f, 2.0f, 3.0f };
    OcSamplerConfig typical = OC_SAMPLER_DEFAULT;
    typical.type = OC_SAMPLER_TYPICAL_P;
    typical.typical_p = 0.0f;
    typical.seed = 123;
    OcSamplerConfig temperature = typical;
    temperature.type = OC_SAMPLER_TEMPERATURE;
    cr_assert_eq(oc_sample(logits, 4, &typical, NULL, 0),
                 oc_sample(logits, 4, &temperature, NULL, 0));
}

Test(sampling, mirostat_v2_clamps_mu_to_zero)
{
    /* If tau is very small (near-zero target surprise) and the sampled token
     * has high surprise, mu should be driven down to 0 and clamped. Use a
     * peaked distribution so the sampled token has low probability → high
     * surprise. */
    float logits[] = {10.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.type = OC_SAMPLER_MIROSTAT_V2;
    cfg.tau = 0.001f;               /* tiny target → mu pushed down        */
    cfg.eta = 1.0f;                 /* aggressive learning rate           */
    cfg.mu = 0.001f;                /* start near floor                    */

    float mu = cfg.mu;
    uint64_t rng = 7ull;
    /* Run a few steps; mu must always stay in [0, 2*tau]. */
    for (int i = 0; i < 20; i++) {
        uint32_t t = oc_mirostat_v2_sample(logits, 5, &cfg, &mu, &rng);
        cr_assert(t < 5u, "mirostat v2 sampled out-of-range token %u", t);
        cr_assert(mu >= 0.0f, "mu below 0 (step %d, mu=%f)", i, mu);
        cr_assert(mu <= 2.0f * cfg.tau + 1e-5f,
                  "mu above 2*tau (step %d, mu=%f, tau=%f)", i, mu, cfg.tau);
    }
}

Test(sampling, mirostat_v2_deterministic_given_rng)
{
    /* Same logits + same rng state → same token + same updated mu. */
    float logits[] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.type = OC_SAMPLER_MIROSTAT_V2;
    cfg.tau = 5.0f;
    cfg.eta = 0.1f;
    cfg.mu = 10.0f;

    float mu1 = cfg.mu, mu2 = cfg.mu;
    uint64_t r1 = 123ull, r2 = 123ull;
    uint32_t a = oc_mirostat_v2_sample(logits, 5, &cfg, &mu1, &r1);
    uint32_t b = oc_mirostat_v2_sample(logits, 5, &cfg, &mu2, &r2);
    cr_assert_eq(a, b, "same rng state must yield same token");
    cr_assert_eq(mu1, mu2, "same rng state must yield same mu update");
}

Test(sampling, mirostat_v2_learning_rate_override)
{
    /* When learning_rate > 0, it must take precedence over eta. We verify by
     * setting eta=0 (no update via eta) and learning_rate=1.0 (full update);
     * mu must still change, proving the override was applied. */
    float logits[] = {1.0f, 2.0f, 3.0f, 2.0f, 1.0f};
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.type = OC_SAMPLER_MIROSTAT_V2;
    cfg.tau = 5.0f;
    cfg.eta = 0.0f;                 /* via eta: no update                  */
    cfg.learning_rate = 1.0f;       /* override: full update               */
    cfg.mu = 5.0f;

    float mu = cfg.mu;
    uint64_t rng = 99ull;
    uint32_t t = oc_mirostat_v2_sample(logits, 5, &cfg, &mu, &rng);
    cr_assert(t < 5u, "mirostat v2 sampled out-of-range token %u", t);
    /* Surprise of a roughly-uniform 5-token vocab is ~log2(5) ≈ 2.32 < tau=5,
     * so mu should increase (or be clamped). With eta=0 and override=1.0, the
     * fact that mu != starting value proves the override took effect. */
    cr_assert(mu != cfg.mu, "learning_rate override did not update mu (mu=%f)",
              mu);
}

Test(sampling, mirostat_v2_degenerate_logits_falls_back_to_argmax)
{
    /* All-equal logits → uniform distribution; sampler must still return a
     * valid index and not corrupt mu (it stays finite & in range). */
    float logits[] = {0.0f, 0.0f, 0.0f, 0.0f};
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.type = OC_SAMPLER_MIROSTAT_V2;
    cfg.tau = 5.0f;
    cfg.eta = 0.1f;
    cfg.mu = 10.0f;

    float mu = cfg.mu;
    uint64_t rng = 5ull;
    uint32_t t = oc_mirostat_v2_sample(logits, 4, &cfg, &mu, &rng);
    cr_assert(t < 4u, "mirostat v2 degenerate-logits token out of range");
    cr_assert(mu >= 0.0f && mu <= 2.0f * cfg.tau + 1e-5f,
              "mu out of range after degenerate-logits step (mu=%f)", mu);
}

/* Seeds spread across the xorshift state so the first uniform draw covers
 * [0, 1); small consecutive seeds all draw values near zero. */
static uint64_t spread_seed(uint64_t s)
{
    return (s + 1) * 0x9E3779B97F4A7C15ULL;
}

Test(sampling, typical_p_keeps_tokens_by_their_own_mass)
{
    /* p ~ {0.644, 0.087, 0.032, 0.237}, entropy ~ 1.37 bits. Ordered by
     * |surprise - entropy| the tokens are 3, 0, 1, 2, and the mass of 3 then
     * 0 (0.237 + 0.644) first reaches typical_p = 0.6, so only {0, 3}
     * may be sampled. */
    float logits[] = {3.0f, 1.0f, 0.0f, 2.0f};
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.type = OC_SAMPLER_TYPICAL_P;
    cfg.typical_p = 0.6f;
    bool seen[4] = {false};
    for (uint64_t s = 0; s < 256; s++) {
        cfg.seed = spread_seed(s);
        uint32_t t = oc_sample(logits, 4, &cfg, NULL, 0);
        cr_assert(t == 0u || t == 3u, "typical_p sampled token %u", t);
        seen[t] = true;
    }
    cr_assert(seen[0] && seen[3], "both typical tokens must be sampled");
}

Test(sampling, tail_free_keeps_tokens_before_curvature_cutoff)
{
    /* Sorted p ~ {0.634, 0.233, 0.086, 0.032, 0.012, 0.004} for tokens
     * 1, 3, 4, 2, 0, 5. Normalized |second differences| are ~{0.644,
     * 0.237, 0.087, 0.032}; their running sum reaches z = 0.75 at the
     * second term, so the first three sorted tokens {1, 3, 4} are kept. */
    float logits[] = {0.0f, 4.0f, 1.0f, 3.0f, 2.0f, -1.0f};
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.type = OC_SAMPLER_TAIL_FREE;
    cfg.tail_free_z = 0.75f;
    bool seen[6] = {false};
    for (uint64_t s = 0; s < 256; s++) {
        cfg.seed = spread_seed(s);
        uint32_t t = oc_sample(logits, 6, &cfg, NULL, 0);
        cr_assert(t == 1u || t == 3u || t == 4u,
                  "tail-free sampled token %u", t);
        seen[t] = true;
    }
    cr_assert(seen[1] && seen[3] && seen[4],
              "every kept tail-free token must be sampled");
}

#define LARGE_VOCAB (1u << 17)

static float *large_vocab_logits(void)
{
    float *logits = malloc(LARGE_VOCAB * sizeof(float));
    cr_assert_not_null(logits);
    for (size_t i = 0; i < LARGE_VOCAB; i++)
        logits[i] = 4.0f * sinf((float)i);
    return logits;
}

/* A quadratic sort over a 128k vocabulary takes minutes; n log n takes
 * milliseconds. */
Test(sampling, typical_p_large_vocab_is_not_quadratic, .timeout = 10)
{
    float *logits = large_vocab_logits();
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.type = OC_SAMPLER_TYPICAL_P;
    cfg.typical_p = 0.9f;
    cfg.seed = 7;
    cr_assert_lt(oc_sample(logits, LARGE_VOCAB, &cfg, NULL, 0), LARGE_VOCAB);
    free(logits);
}

Test(sampling, tail_free_large_vocab_is_not_quadratic, .timeout = 10)
{
    float *logits = large_vocab_logits();
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.type = OC_SAMPLER_TAIL_FREE;
    cfg.tail_free_z = 0.9f;
    cfg.seed = 7;
    cr_assert_lt(oc_sample(logits, LARGE_VOCAB, &cfg, NULL, 0), LARGE_VOCAB);
    free(logits);
}

/* top_k at or past the vocabulary keeps every token; ranking them must not
 * cost a quadratic selection sort. */
Test(sampling, top_k_full_vocab_is_not_quadratic, .timeout = 10)
{
    float *logits = large_vocab_logits();
    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.type = OC_SAMPLER_TOP_K;
    cfg.seed = 7;
    const uint32_t ks[] = { 0u, LARGE_VOCAB, LARGE_VOCAB + 1u, LARGE_VOCAB - 1u };
    for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); i++) {
        cfg.top_k = ks[i];
        cr_assert_lt(oc_sample(logits, LARGE_VOCAB, &cfg, NULL, 0), LARGE_VOCAB);
    }
    free(logits);
}

/* Only eight tokens carry probability (the rest underflow to exactly zero),
 * so every top_k that keeps those eight must sample the same token per seed
 * as top_k = 8. */
Test(sampling, top_k_wide_matches_top_k_over_live_tokens)
{
    enum { N = 4096, LIVE = 8 };
    float *logits = malloc(N * sizeof(float));
    cr_assert_not_null(logits);
    for (size_t i = 0; i < N; i++)
        logits[i] = -200.0f - (float)i * 1e-3f;
    for (size_t j = 0; j < LIVE; j++)
        logits[(j * 509u + 17u) % N] = (float)j * 0.37f;

    OcSamplerConfig cfg = OC_SAMPLER_DEFAULT;
    cfg.type = OC_SAMPLER_TOP_K;
    const uint32_t ks[] = { 0u, 100u, N - 1u, N, N + 7u };
    for (uint64_t seed = 1; seed <= 200; seed++) {
        cfg.seed = seed;
        cfg.top_k = LIVE;
        uint32_t want = oc_sample(logits, N, &cfg, NULL, 0);
        for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); i++) {
            cfg.top_k = ks[i];
            uint32_t got = oc_sample(logits, N, &cfg, NULL, 0);
            cr_assert_eq(got, want, "seed %llu top_k %u: got %u, want %u",
                         (unsigned long long)seed, ks[i], got, want);
        }
    }
    free(logits);
}
