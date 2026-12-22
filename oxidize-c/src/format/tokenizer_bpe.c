/* tokenizer_bpe.c — byte-level BPE tokenizer (tiktoken-style) for
 * Qwen / GPT-2 / LFM2.
 *
 * Faithful port of oxidize-core/src/format/tokenizer.rs::BpeTokenizer.
 *
 * Encode path (matches Rust `BpeTokenizer::encode` / `encode_segment`):
 *   1. If `special_pieces` is non-empty and policy allows special tokens,
 *      scan the input for the longest control/user-defined piece (e.g.
 *      `<|im_start|>`) and emit it as a single id; byte-level BPE runs on
 *      the text between matches.
 *   2. For each segment: map each input byte through the GPT-2
 *      `bytes_to_unicode` table to a placeholder character (space → 'Ġ'),
 *      look up the resulting 1-char string in the vocab hash, and push the
 *      matching id (or the unknown-token id when the byte's char is not in
 *      the vocab — happens for unmapped code points in non-byte-fallback
 *      mode). When `use_byte_fallback == false` the input is iterated by
 *      Unicode codepoint (not byte) and each codepoint's string is looked
 *      up directly.
 *   3. Run the BPE merge loop: repeatedly find the adjacent (left, right)
 *      id pair present in the sequence with the lowest merge rank, replace
 *      every non-overlapping occurrence of that pair with its merged id,
 *      and repeat until no merge applies. This is the standard byte-level
 *      BPE algorithm without regex pre-tokenization — matching the Rust
 *      reference exactly (VAL-TOK-001 / VAL-TOK-011 require bit-exact
 *      parity with Rust `LoadedTokenizer::Bpe`).
 *
 * Decode path (matches Rust `BpeTokenizer::decode`):
 *   - Concatenate the token string for each id, then reverse the GPT-2
 *     `bytes_to_unicode` mapping to recover the original bytes.
 *
 * ChatML rendering (matches Rust `process_chat_template` fast path):
 *   `<|im_start|>{role}\n{content}<|im_end|>\n` per message, plus an
 *   optional trailing `<|im_start|>assistant\n`.
 *
 * Pre-tokenized path (`tokenizer.ggml.pre` selects a splitter, currently
 * "k2-horizon"): mirrors llama.cpp `llm_tokenizer_bpe_session::tokenize`
 * exactly — special pieces are partitioned out longest-first, each raw
 * fragment is split into words by the pre-tokenizer (src/format/pretokenize.c),
 * and BPE merges run per word with a (rank, position) priority queue plus a
 * per-call word cache, so long prompts cost ~O(n log w) instead of O(n^2).
 *
 * The Qwen pre-tokenization regex
 *   `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|...`
 * is NOT applied here because the Rust reference does not apply it either.
 * Running BPE merges over the full byte sequence produces identical ids
 * because the Qwen merge table (trained with regex pre-tokenization)
 * contains no merges that cross natural pre-token boundaries. Skipping
 * the regex avoids a PCRE2 link dependency and any risk of a regex bug
 * breaking bit-exact parity with Rust. (See skill deviation note in the
 * handoff.)
 */

#define _POSIX_C_SOURCE 200809L  /* strdup, strndup */

#include "oxidize/tokenizer.h"

#include "oxidize/arena.h"
#include "oxidize/error.h"

#include "tokenizer_common.h"
#include "oxidize/gguf.h"
#include "oxidize/hashtable.h"
#include "oxidize/log.h"
#include "oxidize/pretokenize.h"
#include "oxidize/unicode.h"
#include "oxidize/vector.h"

#include "utf8_utils.h"

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ─── GPT-2 bytes_to_unicode mapping ──────────────────────────────────── */

/* Printable byte ranges (match Rust `gpt2_byte_is_printable`). A byte is
 * "printable" (maps to itself as a codepoint) iff it falls in one of:
 *   33..=126  (ASCII printable excluding space)
 *   161..=172 (Latin-1 supplement symbols)
 *   174..=255 (Latin-1 supplement symbols / letters)
 * The 68 non-printable bytes (0..=32, 127..=160, 173) map to codepoints
 * 256..=323 in ascending byte order. */
static bool gpt2_byte_is_printable(uint32_t b)
{
    return (b >= 33 && b <= 126)
        || (b >= 161 && b <= 172)
        || (b >= 174 && b <= 255);
}

/* Precomputed: byte b → codepoint. Codepoints 0..255 are printable bytes
 * (direct identity) or 256..323 (the 68 non-printable bytes). */
static uint32_t byte_to_gpt2_codepoint(uint8_t b)
{
    if (gpt2_byte_is_printable(b)) {
        return (uint32_t)b;
    }
    /* Find the index of b among the non-printable bytes in ascending order. */
    uint32_t index = 0;
    for (uint32_t x = 0; x <= 255; ++x) {
        if (gpt2_byte_is_printable(x)) {
            continue;
        }
        if (x == b) {
            return 256u + index;
        }
        ++index;
    }
    return 0xFFFDu;  /* unreachable for b in 0..=255 */
}

/* Precomputed byte → GPT-2 UTF-8 string. `byte_to_gpt2_str[b]` is a
 * NUL-terminated UTF-8 string (up to 4 bytes + NUL). Initialized on first
 * use, guarded by a C11 atomic state so concurrent construction is safe:
 *   0 = uninitialized, 1 = one thread is initializing, 2 = done. */
static char byte_to_gpt2_str[256][5];
static atomic_int byte_to_gpt2_str_state;  /* zero-initialized */

static void init_byte_to_gpt2_str(void)
{
    int expected = 0;
    if (atomic_load_explicit(&byte_to_gpt2_str_state, memory_order_acquire) == 2) {
        return;
    }
    if (atomic_compare_exchange_strong_explicit(&byte_to_gpt2_str_state,
                                                &expected, 1,
                                                memory_order_acquire,
                                                memory_order_acquire)) {
        for (uint32_t b = 0; b < 256; ++b) {
            uint32_t cp = byte_to_gpt2_codepoint((uint8_t)b);
            char buf[5] = {0};
            size_t n = oc_utf8_encode_cp(cp, buf);
            memcpy(byte_to_gpt2_str[b], buf, n);
            byte_to_gpt2_str[b][n] = '\0';
        }
        atomic_store_explicit(&byte_to_gpt2_str_state, 2, memory_order_release);
        return;
    }
    /* Another thread is initializing — spin until it publishes. The table
     * build is a few microseconds, so a plain spin is fine. */
    while (atomic_load_explicit(&byte_to_gpt2_str_state, memory_order_acquire) != 2) {
        /* spin */
    }
}

/* Reverse map: GPT-2 codepoint → original byte. Returns true and writes
 * `*out_byte` if `cp` is in the GPT-2 byte mapping (printable ranges or
 * 256..=323). Returns false otherwise (caller should emit the char's UTF-8
 * bytes verbatim — mirrors Rust's `None` branch in `gpt2_char_to_byte`). */
static bool gpt2_codepoint_to_byte(uint32_t cp, uint8_t *out_byte)
{
    if ((cp >= 33 && cp <= 126)
        || (cp >= 161 && cp <= 172)
        || (cp >= 174 && cp <= 255)) {
        *out_byte = (uint8_t)cp;
        return true;
    }
    if (cp >= 256 && cp <= 323) {
        /* Walk the non-printable bytes in ascending order to find the one
         * at index `cp - 256`. */
        uint32_t index = cp - 256;
        uint32_t seen = 0;
        for (uint32_t x = 0; x <= 255; ++x) {
            if (gpt2_byte_is_printable(x)) {
                continue;
            }
            if (seen == index) {
                *out_byte = (uint8_t)x;
                return true;
            }
            ++seen;
        }
    }
    return false;
}

/* ─── BPE tokenizer state ──────────────────────────────────────────────── */

/* A CONTROL / USER_DEFINED special token piece (e.g. `<|im_start|>`). */
struct OcBpeSpecialPiece {
    char    *piece;   /* arena-owned, NUL-terminated */
    uint32_t id;
    size_t   len;     /* byte length of piece (for O(n) matching) */
    bool     control; /* CONTROL (3) piece; USER_DEFINED (4) otherwise */
};

struct OcBpeTokenizer {
    /* vocab: GPT-2-encoded token string → id. Keys are arena-owned
     * NUL-terminated strings (the GPT-2 mapping never produces embedded
     * NULs — codepoints 256..323 encode as multi-byte UTF-8). */
    OcHashtable *vocab;          /* string → (void*)(uintptr_t) id */
    /* id → token string (dense array indexed by id). Arena-owned. */
    char    **id_to_token;
    size_t    vocab_size;
    /* merge ranks: pair_key → rank (lowest rank wins, matching Rust). */
    OcU64Map *merge_ranks;
    /* merged ids: pair_key → merged_token_id. */
    OcU64Map *merged_ids;
    /* Special-token ids from `tokenizer.ggml.*_token_id` metadata. */
    uint32_t  unknown_id;  bool has_unknown;
    uint32_t  bos_id;      bool has_bos;
    uint32_t  eos_id;      bool has_eos;
    uint32_t  pad_id;      bool has_pad;
    uint32_t  separator_id; bool has_separator;
    uint32_t  cls_id;      bool has_cls;
    uint32_t  mask_id;     bool has_mask;
    /* `tokenizer.ggml.eot_token_id`: the end-of-turn id (Muse-Glimmer's
     * <|eot|>). EOG, unlike <|eom|> which only ends a message. */
    uint32_t  eot_id;      bool has_eot;
    /* Whether to map input bytes through the GPT-2 byte_to_unicode table
     * (true for Qwen/GPT2 GGUF-loaded tokenizers; false for the toy
     * `oc_bpe_train` constructor). */
    bool      use_byte_fallback;
    /* CONTROL (3) / USER_DEFINED (4) token pieces, sorted by descending
     * length so overlapping markers match greedily (mirrors Rust). */
    struct OcBpeSpecialPiece *special_pieces;
    size_t    n_special_pieces;
    /* Pre-tokenizer from `tokenizer.ggml.pre`. OC_PRETOK_NONE keeps the
     * legacy whole-segment merge path (Qwen) bit-for-bit unchanged. */
    OcPretokType pretok;
    bool ignore_merges;
    /* Pre-tokenized path only: vocab id of each byte's GPT-2 character. */
    uint32_t  byte_ids[256];
    bool      byte_id_ok[256];
};

/* ─── Train (toy constructor, mirrors Rust BpeTokenizer::train) ────────── */

/* Count adjacent (left, right) id pairs across all sequences and return the
 * most frequent pair. Mirrors Rust `count_adjacent_pairs` + the max_by_key
 * selection in `train`. Writes `*out_found = false` when no pair exists.
 * Returns OC_ERR_OOM on allocation failure (distinct from "no pair" so the
 * caller can abort training instead of silently truncating the merge table). */
static OcError find_most_frequent_pair(const OcVector *sequences,
                                       uint32_t *out_left,
                                       uint32_t *out_right,
                                       bool *out_found)
{
    *out_found = false;
    /* Use a temporary u64→u32 map for pair counts. */
    OcU64Map *counts = oc_u64map_new(64);
    if (!counts) return OC_ERR_OOM;

    uint32_t best_count = 0;
    uint64_t best_key = 0;
    bool any = false;

    for (size_t s = 0; s < oc_vector_len(sequences); ++s) {
        const OcVector *seq = (const OcVector *)oc_vector_get(sequences, s);
        /* `seq` is an OcVector of u32 ids. */
        size_t n = oc_vector_len(seq);
        if (n < 2) continue;
        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t l = *(const uint32_t *)oc_vector_get(seq, i);
            uint32_t r = *(const uint32_t *)oc_vector_get(seq, i + 1);
            uint64_t key = oc_pair_key(l, r);
            uint32_t cnt = 0;
            oc_u64map_get(counts, key, &cnt);
            cnt += 1;
            OcError e = oc_u64map_put(counts, key, cnt);
            if (e != OC_OK) {
                oc_u64map_free(counts);
                return e;
            }
            if (cnt > best_count || (!any && cnt > 0)) {
                best_count = cnt;
                best_key = key;
                any = true;
            }
        }
    }
    oc_u64map_free(counts);
    if (!any) return OC_OK;
    *out_left = (uint32_t)(best_key >> 32);
    *out_right = (uint32_t)(best_key & 0xFFFFFFFFu);
    *out_found = true;
    return OC_OK;
}

/* Apply a single merge to a sequence: replace every non-overlapping
 * occurrence of (left, right) with merged_id. Mirrors Rust `apply_merge`. */
static OcError apply_merge_to_vec(OcVector *seq, uint32_t left,
                                  uint32_t right, uint32_t merged_id)
{
    size_t n = oc_vector_len(seq);
    OcVector out;
    OcError e = oc_vector_init(&out, sizeof(uint32_t));
    if (e != OC_OK) return e;
    e = oc_vector_reserve(&out, n);
    if (e != OC_OK) { oc_vector_free(&out); return e; }

    size_t i = 0;
    while (i < n) {
        if (i + 1 < n) {
            uint32_t l = *(const uint32_t *)oc_vector_get(seq, i);
            uint32_t r = *(const uint32_t *)oc_vector_get(seq, i + 1);
            if (l == left && r == right) {
                e = oc_vector_push(&out, &merged_id);
                if (e != OC_OK) { oc_vector_free(&out); return e; }
                i += 2;
                continue;
            }
        }
        uint32_t v = *(const uint32_t *)oc_vector_get(seq, i);
        e = oc_vector_push(&out, &v);
        if (e != OC_OK) { oc_vector_free(&out); return e; }
        i += 1;
    }
    /* Replace seq contents with out. */
    oc_vector_free(seq);
    *seq = out;
    return OC_OK;
}

OcError oc_bpe_train(const char *const *corpus, size_t n_corpus,
                     size_t merge_limit, OcArena *arena,
                     OcBpeTokenizer **out)
{
    if (!corpus || !arena || !out) return OC_ERR_INVALID_ARG;
    *out = NULL;
    init_byte_to_gpt2_str();

    OcBpeTokenizer *bpe = (OcBpeTokenizer *)oc_arena_alloc(arena, sizeof(*bpe), sizeof(void*));
    if (!bpe) return OC_ERR_OOM;
    memset(bpe, 0, sizeof(*bpe));
    bpe->vocab = oc_hashtable_new(256);
    bpe->merge_ranks = oc_u64map_new(64);
    bpe->merged_ids = oc_u64map_new(64);
    bpe->use_byte_fallback = false;
    if (!bpe->vocab || !bpe->merge_ranks || !bpe->merged_ids) {
        oc_bpe_free(bpe);
        return OC_ERR_OOM;
    }

    /* Build initial vocab from characters in the corpus. Rust iterates
     * `sample.chars()` — Unicode codepoints. We iterate UTF-8 codepoints. */
    OcVector id_to_token;
    OcError e = oc_vector_init(&id_to_token, sizeof(char *));
    if (e != OC_OK) { oc_bpe_free(bpe); return e; }

    /* Helper: look up or insert a char-string token, returning its id.
     * Sets `e` on allocation failure (caller must check `e` afterwards) so
     * the hashtable and id_to_token never go out of sync. */
    #define INTERN_CHAR(str, len) do {                              \
        void *vp;                                                   \
        if (oc_hashtable_get(bpe->vocab, (str), &vp)) {            \
            *(uint32_t *)&(id) = (uint32_t)(uintptr_t)vp;           \
        } else {                                                    \
            (id) = (uint32_t)oc_vector_len(&id_to_token);          \
            char *dup = oc_arena_dup_n(arena, (str), (len));      \
            if (!dup) { e = OC_ERR_OOM; break; }                    \
            e = oc_vector_push(&id_to_token, &dup);                \
            if (e != OC_OK) break;                                  \
            if (oc_hashtable_put(bpe->vocab, dup,                   \
                                 (void *)(uintptr_t)(id), NULL) != OC_OK) { \
                e = OC_ERR_OOM; break;                              \
            }                                                       \
        }                                                           \
    } while (0)

    /* Build per-sample id sequences. */
    OcVector sequences;
    e = oc_vector_init(&sequences, sizeof(OcVector));
    if (e != OC_OK) {
        oc_vector_free(&id_to_token);
        oc_bpe_free(bpe);
        return e;
    }

    for (size_t s = 0; s < n_corpus; ++s) {
        const char *sample = corpus[s];
        OcVector seq;
        e = oc_vector_init(&seq, sizeof(uint32_t));
        if (e != OC_OK) goto fail;
        const char *p = sample;
        const char *sample_end = sample + strlen(sample);
        while (*p) {
            uint32_t cp;
            size_t adv = oc_utf8_decode_cp(p, (size_t)(sample_end - p), &cp);
            if (adv == 0) adv = 1;
            char buf[5];
            size_t n = oc_utf8_encode_cp(cp, buf);
            buf[n] = '\0';
            uint32_t id;
            INTERN_CHAR(buf, n);
            if (e != OC_OK) { oc_vector_free(&seq); goto fail; }
            e = oc_vector_push(&seq, &id);
            if (e != OC_OK) { oc_vector_free(&seq); goto fail; }
            p += adv;
        }
        e = oc_vector_push(&sequences, &seq);
        if (e != OC_OK) { oc_vector_free(&seq); goto fail; }
    }

    /* Run up to `merge_limit` merge rounds. */
    for (size_t rank = 0; rank < merge_limit; ++rank) {
        uint32_t left, right;
        bool found = false;
        e = find_most_frequent_pair(&sequences, &left, &right, &found);
        if (e != OC_OK) goto fail;
        if (!found) break;
        /* Build the merged token string: id_to_token[left] + id_to_token[right]. */
        const char *ls = bpe->id_to_token ? bpe->id_to_token[left] : NULL;
        const char *rs = bpe->id_to_token ? bpe->id_to_token[right] : NULL;
        /* Fallback to the id_to_token vector if the array isn't set yet. */
        if (!ls) ls = *(char *const *)oc_vector_get(&id_to_token, left);
        if (!rs) rs = *(char *const *)oc_vector_get(&id_to_token, right);
        size_t ll = strlen(ls);
        size_t lr = strlen(rs);
        char *merged = oc_arena_alloc(arena, ll + lr + 1, 1);
        if (!merged) { e = OC_ERR_OOM; goto fail; }
        memcpy(merged, ls, ll);
        memcpy(merged + ll, rs, lr);
        merged[ll + lr] = '\0';

        /* If the merged token is already in the vocab, skip (mirrors Rust). */
        void *existing;
        if (oc_hashtable_get(bpe->vocab, merged, &existing)) {
            /* Still apply the merge to the sequences so counts are correct
             * for subsequent rounds. Rust `continue`s here but has already
             * applied the merge in the previous iteration's loop. Actually
             * Rust does NOT apply the merge when the merged token already
             * exists — it just skips to the next rank. Match that. */
            /* Wait — re-reading Rust: when `vocab.contains_key(&merged)`,
             * it `continue`s WITHOUT applying the merge. So the pair stays
             * unmerged in the sequences. Match that exactly. */
            continue;
        }

        uint32_t merged_id = (uint32_t)oc_vector_len(&id_to_token);
        e = oc_vector_push(&id_to_token, &merged);
        if (e != OC_OK) goto fail;
        if (oc_hashtable_put(bpe->vocab, merged, (void *)(uintptr_t)merged_id, NULL) != OC_OK) {
            e = OC_ERR_OOM;
            goto fail;
        }
        e = oc_u64map_put(bpe->merge_ranks, oc_pair_key(left, right), (uint32_t)rank);
        if (e != OC_OK) goto fail;
        e = oc_u64map_put(bpe->merged_ids, oc_pair_key(left, right), merged_id);
        if (e != OC_OK) goto fail;

        for (size_t s = 0; s < oc_vector_len(&sequences); ++s) {
            OcVector *seq = (OcVector *)oc_vector_get_mut(&sequences, s);
            e = apply_merge_to_vec(seq, left, right, merged_id);
            if (e != OC_OK) goto fail;
        }
    }

    /* Materialize id_to_token as a dense array. */
    bpe->vocab_size = oc_vector_len(&id_to_token);
    bpe->id_to_token = oc_arena_alloc(arena, bpe->vocab_size * sizeof(char *), sizeof(void *));
    if (!bpe->id_to_token) {
        e = OC_ERR_OOM;
        goto fail;
    }
    for (size_t i = 0; i < bpe->vocab_size; ++i) {
        bpe->id_to_token[i] = *(char *const *)oc_vector_get(&id_to_token, i);
    }
    oc_vector_free(&id_to_token);

    /* Free per-sample sequences. */
    for (size_t s = 0; s < oc_vector_len(&sequences); ++s) {
        OcVector *seq = (OcVector *)oc_vector_get_mut(&sequences, s);
        oc_vector_free(seq);
    }
    oc_vector_free(&sequences);

    *out = bpe;
    return OC_OK;

fail:
    oc_vector_free(&id_to_token);
    for (size_t s = 0; s < oc_vector_len(&sequences); ++s) {
        OcVector *seq = (OcVector *)oc_vector_get_mut(&sequences, s);
        oc_vector_free(seq);
    }
    oc_vector_free(&sequences);
    oc_bpe_free(bpe);
    return e;
}

OcError oc_bpe_with_unknown_token(OcBpeTokenizer *bpe, OcArena *arena,
                                  const char *token)
{
    if (!bpe || !arena || !token) return OC_ERR_INVALID_ARG;
    void *vp;
    uint32_t id;
    if (oc_hashtable_get(bpe->vocab, token, &vp)) {
        id = (uint32_t)(uintptr_t)vp;
    } else {
        id = (uint32_t)bpe->vocab_size;
        char *dup = oc_arena_dup(arena, token);
        if (!dup) return OC_ERR_OOM;
        oc_hashtable_put(bpe->vocab, dup, (void *)(uintptr_t)id, NULL);
        /* Grow id_to_token array. We can't realloc arena memory, so allocate
         * a new one and copy. */
        char **new_arr = oc_arena_alloc(arena, (id + 1) * sizeof(char *), sizeof(void *));
        if (!new_arr) return OC_ERR_OOM;
        for (size_t i = 0; i < bpe->vocab_size; ++i) {
            new_arr[i] = bpe->id_to_token[i];
        }
        new_arr[id] = dup;
        bpe->id_to_token = new_arr;
        bpe->vocab_size = id + 1;
    }
    bpe->has_unknown = true;
    bpe->unknown_id = id;
    return OC_OK;
}

/* ─── Encode ──────────────────────────────────────────────────────────── */

/* Find the best merge for a sequence: the (left, right) pair present in the
 * sequence with the lowest rank. Mirrors Rust `best_merge_for_sequence`.
 * Writes the pair and its merged id to the out params. Returns true if a
 * merge was found. */
static bool find_best_merge(const OcBpeTokenizer *bpe,
                            const uint32_t *seq, size_t n,
                            uint32_t *out_left, uint32_t *out_right,
                            uint32_t *out_merged_id)
{
    uint32_t best_rank = UINT32_MAX;
    bool found = false;
    uint64_t best_key = 0;
    /* We must find the pair present in the sequence with the lowest rank.
     * Rust scans the merges map and filters by `present_pairs`. We do the
     * same: for each adjacent pair in the sequence, look up its rank. */
    for (size_t i = 0; i + 1 < n; ++i) {
        uint64_t key = oc_pair_key(seq[i], seq[i + 1]);
        uint32_t rank;
        if (oc_u64map_get(bpe->merge_ranks, key, &rank)) {
            if (rank < best_rank) {
                best_rank = rank;
                best_key = key;
                found = true;
            }
        }
    }
    if (!found) return false;
    uint32_t merged_id;
    if (!oc_u64map_get(bpe->merged_ids, best_key, &merged_id)) {
        return false;
    }
    *out_left = (uint32_t)(best_key >> 32);
    *out_right = (uint32_t)(best_key & 0xFFFFFFFFu);
    *out_merged_id = merged_id;
    return true;
}

/* Apply a merge in-place: replace every non-overlapping (left, right) with
 * merged_id. Mirrors Rust `apply_merge`. Writes into `out` (caller-allocated,
 * at least `n` entries). Returns the new length. */
static size_t apply_merge(const uint32_t *seq, size_t n,
                          uint32_t left, uint32_t right, uint32_t merged_id,
                          uint32_t *out)
{
    size_t j = 0;
    size_t i = 0;
    while (i < n) {
        if (i + 1 < n && seq[i] == left && seq[i + 1] == right) {
            out[j++] = merged_id;
            i += 2;
        } else {
            out[j++] = seq[i];
            i += 1;
        }
    }
    return j;
}

/* Encode a single segment (no special pieces) via byte-level BPE.
 * Mirrors Rust `BpeTokenizer::encode_segment`. */
static OcError bpe_encode_segment(const OcBpeTokenizer *bpe, const char *text,
                                  uint32_t **out_ids, size_t *out_count)
{
    /* Step 1: build the initial id sequence. */
    size_t text_len = strlen(text);

    /* Upper bound on the id sequence length: one id per byte (byte-fallback)
     * or one id per codepoint (char mode). Use text_len as the bound. */
    size_t cap = text_len + 1;
    uint32_t *seq = (uint32_t *)malloc(cap * sizeof(uint32_t));
    if (!seq && cap > 0) return OC_ERR_OOM;
    size_t n = 0;

    if (bpe->use_byte_fallback) {
        const uint8_t *bytes = (const uint8_t *)text;
        for (size_t i = 0; i < text_len; ++i) {
            const char *key = byte_to_gpt2_str[bytes[i]];
            void *vp;
            uint32_t id;
            if (oc_hashtable_get(bpe->vocab, key, &vp)) {
                id = (uint32_t)(uintptr_t)vp;
            } else if (bpe->has_unknown) {
                id = bpe->unknown_id;
            } else {
                /* No unknown token: skip this byte (Rust's filter_map drops it). */
                continue;
            }
            seq[n++] = id;
        }
    } else {
        const char *p = text;
        const char *text_end = text + text_len;
        while (*p) {
            uint32_t cp;
            size_t adv = oc_utf8_decode_cp(p, (size_t)(text_end - p), &cp);
            if (adv == 0) adv = 1;
            char buf[5];
            size_t bn = oc_utf8_encode_cp(cp, buf);
            buf[bn] = '\0';
            void *vp;
            uint32_t id;
            if (oc_hashtable_get(bpe->vocab, buf, &vp)) {
                id = (uint32_t)(uintptr_t)vp;
            } else if (bpe->has_unknown) {
                id = bpe->unknown_id;
            } else {
                p += adv;
                continue;
            }
            seq[n++] = id;
            p += adv;
        }
    }

    /* Step 2: BPE merge loop. */
    while (n >= 2) {
        uint32_t left, right, merged_id;
        if (!find_best_merge(bpe, seq, n, &left, &right, &merged_id)) {
            break;
        }
        uint32_t *next = (uint32_t *)malloc(n * sizeof(uint32_t));
        if (!next) { free(seq); return OC_ERR_OOM; }
        n = apply_merge(seq, n, left, right, merged_id, next);
        free(seq);
        seq = next;
    }

    *out_ids = seq;
    *out_count = n;
    return OC_OK;
}

/* ─── Pre-tokenized encode path (llama.cpp parity) ───────────────────── */

/* Growable u32 buffer for the output ids. */
typedef struct {
    uint32_t *v;
    size_t    n;
    size_t    cap;
} OcIdBuf;

static OcError idbuf_reserve(OcIdBuf *b, size_t extra)
{
    if (b->n + extra <= b->cap) return OC_OK;
    size_t cap = b->cap ? b->cap : 64;
    while (cap < b->n + extra) cap *= 2;
    uint32_t *v = (uint32_t *)realloc(b->v, cap * sizeof(uint32_t));
    if (!v) return OC_ERR_OOM;
    b->v = v;
    b->cap = cap;
    return OC_OK;
}

static OcError idbuf_push(OcIdBuf *b, uint32_t id)
{
    OcError e = idbuf_reserve(b, 1);
    if (e != OC_OK) return e;
    b->v[b->n++] = id;
    return OC_OK;
}

/* A candidate merge of symbols `left` and `right` (adjacent when pushed),
 * remembered with the ids they had so stale entries can be discarded. */
typedef struct {
    uint32_t rank;
    int32_t  left;
    int32_t  right;
    uint32_t lid;
    uint32_t rid;
} OcBigram;

/* Per-call scratch for merging one word (grown to the longest word). */
typedef struct {
    uint32_t *id;      /* symbol token id (UINT32_MAX once merged away) */
    int32_t  *prev;
    int32_t  *next;
    OcBigram *heap;
    size_t    heap_n;
    size_t    cap;     /* symbols; heap holds 3 * cap entries */
} OcMergeScratch;

static OcError scratch_reserve(OcMergeScratch *m, size_t n)
{
    if (n <= m->cap) return OC_OK;
    size_t cap = m->cap ? m->cap : 64;
    while (cap < n) cap *= 2;
    uint32_t *id = (uint32_t *)realloc(m->id, cap * sizeof(uint32_t));
    if (!id) return OC_ERR_OOM;
    m->id = id;
    int32_t *prev = (int32_t *)realloc(m->prev, cap * sizeof(int32_t));
    if (!prev) return OC_ERR_OOM;
    m->prev = prev;
    int32_t *next = (int32_t *)realloc(m->next, cap * sizeof(int32_t));
    if (!next) return OC_ERR_OOM;
    m->next = next;
    OcBigram *heap = (OcBigram *)realloc(m->heap, 3 * cap * sizeof(OcBigram));
    if (!heap) return OC_ERR_OOM;
    m->heap = heap;
    m->cap = cap;
    return OC_OK;
}

static void scratch_free(OcMergeScratch *m)
{
    free(m->id);
    free(m->prev);
    free(m->next);
    free(m->heap);
}

/* llama.cpp llm_bigram_bpe::comparator: lowest rank first, then leftmost. */
static inline bool bigram_before(const OcBigram *a, const OcBigram *b)
{
    return a->rank < b->rank || (a->rank == b->rank && a->left < b->left);
}

static void heap_push(OcMergeScratch *m, OcBigram b)
{
    size_t i = m->heap_n++;
    while (i > 0) {
        size_t parent = (i - 1) / 2;
        if (!bigram_before(&b, &m->heap[parent])) break;
        m->heap[i] = m->heap[parent];
        i = parent;
    }
    m->heap[i] = b;
}

static OcBigram heap_pop(OcMergeScratch *m)
{
    OcBigram top = m->heap[0];
    OcBigram last = m->heap[--m->heap_n];
    size_t i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= m->heap_n) break;
        if (c + 1 < m->heap_n && bigram_before(&m->heap[c + 1], &m->heap[c])) c++;
        if (!bigram_before(&m->heap[c], &last)) break;
        m->heap[i] = m->heap[c];
        i = c;
    }
    if (m->heap_n > 0) m->heap[i] = last;
    return top;
}

static void try_bigram(const OcBpeTokenizer *bpe, OcMergeScratch *m,
                       int32_t left, int32_t right)
{
    if (left < 0 || right < 0) return;
    uint32_t rank;
    if (!oc_u64map_get(bpe->merge_ranks, oc_pair_key(m->id[left], m->id[right]), &rank))
        return;
    OcBigram b = { rank, left, right, m->id[left], m->id[right] };
    heap_push(m, b);
}

/* Merge symbols m->id[0..n) (one pre-token) and append the result to `out`.
 * Same order of merges as llama.cpp's priority-queue BPE session. */
static OcError merge_word(const OcBpeTokenizer *bpe, OcMergeScratch *m,
                          size_t n, OcIdBuf *out)
{
    if (n == 0) return OC_OK;
    for (size_t i = 0; i < n; ++i) {
        m->prev[i] = (int32_t)i - 1;
        m->next[i] = (i + 1 < n) ? (int32_t)(i + 1) : -1;
    }
    m->heap_n = 0;
    for (size_t i = 1; i < n; ++i) try_bigram(bpe, m, (int32_t)i - 1, (int32_t)i);

    while (m->heap_n > 0) {
        OcBigram b = heap_pop(m);
        /* Symbols only ever grow, so unchanged ids + adjacency means the
         * bigram is still current (llama compares the concatenated text). */
        if (m->id[b.left] != b.lid || m->id[b.right] != b.rid
            || m->next[b.left] != b.right) {
            continue;
        }
        uint32_t merged;
        if (!oc_u64map_get(bpe->merged_ids, oc_pair_key(b.lid, b.rid), &merged)) continue;
        m->id[b.left] = merged;
        m->id[b.right] = UINT32_MAX;
        m->next[b.left] = m->next[b.right];
        if (m->next[b.right] >= 0) m->prev[m->next[b.right]] = b.left;
        try_bigram(bpe, m, m->prev[b.left], b.left);
        try_bigram(bpe, m, b.left, m->next[b.left]);
    }

    OcError e = idbuf_reserve(out, n);
    if (e != OC_OK) return e;
    for (int32_t i = 0; i >= 0; i = m->next[i]) out->v[out->n++] = m->id[i];
    return OC_OK;
}

/* Per-fragment word cache entry: a word (code point slice) → the ids it
 * produced, stored as a range of the output buffer. */
typedef struct {
    uint64_t hash;
    size_t   byte_off;
    size_t   out_off;
    uint32_t byte_len;  /* 0 = empty slot */
    uint32_t out_len;
} OcWordCacheEntry;

static uint64_t hash_bytes(const char *c, size_t n)
{
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint8_t)c[i];
        h *= 1099511628211ull;
    }
    return h | 1u;  /* never 0 */
}

/* Words longer than this are merged directly, not cached (keeps the cache
 * cheap for pathological inputs such as huge whitespace runs). */
#define OC_WORD_CACHE_MAX_CPTS 256u

/* Encode one raw (special-free) fragment: decode → pre-tokenize → per-word
 * byte-level BPE. */
static OcError encode_fragment(const OcBpeTokenizer *bpe, const char *text,
                               size_t len, OcMergeScratch *m, OcIdBuf *out)
{
    if (len == 0) return OC_OK;
    OcError e = OC_OK;
    uint32_t *cpts = (uint32_t *)malloc(len * sizeof(uint32_t));
    size_t *lens = (size_t *)malloc(len * sizeof(size_t));
    size_t *boff = (size_t *)malloc((len + 1) * sizeof(size_t));
    OcWordCacheEntry *cache = NULL;
    char *whole_word = NULL;
    size_t whole_cap = 0;
    if (!cpts || !lens || !boff) { e = OC_ERR_OOM; goto done; }

    size_t n = oc_unicode_cpts_from_utf8_offs(text, len, cpts, boff);
    size_t n_words = oc_pretok_split(bpe->pretok, cpts, n, lens);
    if (n_words > SIZE_MAX / 2) { e = OC_ERR_INVALID_ARG; goto done; }

    size_t cache_cap = 16;
    while (cache_cap < n_words * 2) cache_cap <<= 1;
    cache = (OcWordCacheEntry *)calloc(cache_cap, sizeof(*cache));
    if (!cache) { e = OC_ERR_OOM; goto done; }

    size_t off = 0;
    for (size_t w = 0; w < n_words; off += lens[w], ++w) {
        const size_t wlen = lens[w];
        const size_t b0 = boff[off];
        const size_t b1 = boff[off + wlen];
        const char *bytes = text + b0;
        const size_t nbytes = b1 - b0;

        OcWordCacheEntry *slot = NULL;
        if (wlen <= OC_WORD_CACHE_MAX_CPTS && nbytes <= UINT32_MAX) {
            uint64_t h = hash_bytes(bytes, nbytes);
            size_t i = (size_t)h & (cache_cap - 1);
            while (cache[i].byte_len != 0) {
                if (cache[i].hash == h && cache[i].byte_len == nbytes
                    && memcmp(text + cache[i].byte_off, bytes, nbytes) == 0) {
                    break;
                }
                i = (i + 1) & (cache_cap - 1);
            }
            slot = &cache[i];
            if (slot->byte_len != 0) {
                e = idbuf_reserve(out, slot->out_len);
                if (e != OC_OK) goto done;
                memcpy(out->v + out->n, out->v + slot->out_off,
                       slot->out_len * sizeof(uint32_t));
                out->n += slot->out_len;
                continue;
            }
            slot->hash = h;
        }

        size_t start = out->n;
        if (bpe->ignore_merges) {
            if (nbytes > (SIZE_MAX - 1) / 4) { e = OC_ERR_INVALID_ARG; goto done; }
            size_t want = nbytes * 4 + 1;
            if (want > whole_cap) {
                char *grown = realloc(whole_word, want);
                if (!grown) { e = OC_ERR_OOM; goto done; }
                whole_word = grown; whole_cap = want;
            }
            size_t length = 0;
            for (size_t j = 0; j < nbytes; j++) {
                const char *encoded = byte_to_gpt2_str[(uint8_t)bytes[j]];
                size_t size = strlen(encoded);
                memcpy(whole_word + length, encoded, size); length += size;
            }
            whole_word[length] = 0;
            void *id;
            if (oc_hashtable_get(bpe->vocab, whole_word, &id)) {
                e = idbuf_push(out, (uint32_t)(uintptr_t)id);
                goto word_done;
            }
        }
        /* Byte-encode the word from its raw span. Re-encoding code points
         * turns an invalid UTF-8 byte into U+FFFD (three tokens); llama.cpp
         * maps each original byte through byte_to_token. */
        e = scratch_reserve(m, nbytes > 0 ? nbytes : 1);
        if (e != OC_OK) goto done;
        size_t n_sym = 0;
        for (size_t j = 0; j < nbytes; ++j) {
            uint8_t b = (uint8_t)bytes[j];
            if (bpe->byte_id_ok[b]) m->id[n_sym++] = bpe->byte_ids[b];
            else if (bpe->has_unknown) m->id[n_sym++] = bpe->unknown_id;
        }
        e = merge_word(bpe, m, n_sym, out);
word_done:
        if (e != OC_OK) goto done;
        if (slot) {
            slot->byte_off = b0;
            slot->byte_len = (uint32_t)nbytes;
            slot->out_off = start;
            slot->out_len = (uint32_t)(out->n - start);
        }
    }

done:
    free(cpts);
    free(lens);
    free(boff);
    free(cache);
    free(whole_word);
    return e;
}

/* Text fragment (tok < 0) or an already-resolved special token. */
typedef struct {
    size_t  off;
    size_t  len;
    int64_t tok;
} OcFragment;

static const char *find_bytes(const char *hay, size_t hay_len,
                              const char *needle, size_t n_len)
{
    if (n_len == 0 || n_len > hay_len) return NULL;
    const char *end = hay + hay_len - n_len + 1;
    const char *p = hay;
    while (p < end) {
        p = (const char *)memchr(p, needle[0], (size_t)(end - p));
        if (!p) return NULL;
        if (memcmp(p, needle, n_len) == 0) return p;
        p++;
    }
    return NULL;
}

/* llama.cpp tokenizer_st_partition: for each special piece (longest
 * first), carve every occurrence out of the remaining raw fragments.
 * CONTROL pieces are skipped when `parse_special` is false; USER_DEFINED
 * pieces are always matched (as in llama.cpp / HF tokenizers). */
static OcError partition_specials(const OcBpeTokenizer *bpe, const char *text,
                                  size_t len, bool parse_special,
                                  OcFragment **out_frags, size_t *out_n)
{
    size_t cap = 16, n = 1;
    OcFragment *frags = (OcFragment *)malloc(cap * sizeof(*frags));
    if (!frags) return OC_ERR_OOM;
    frags[0] = (OcFragment){ 0, len, -1 };

    for (size_t s = 0; s < bpe->n_special_pieces; ++s) {
        const struct OcBpeSpecialPiece *sp = &bpe->special_pieces[s];
        if (!parse_special && sp->control) continue;
        /* Quick reject: piece absent from every raw fragment. */
        bool any = false;
        for (size_t i = 0; i < n && !any; ++i) {
            if (frags[i].tok < 0
                && find_bytes(text + frags[i].off, frags[i].len, sp->piece, sp->len))
                any = true;
        }
        if (!any) continue;

        size_t ncap = cap, nn = 0;
        OcFragment *next = (OcFragment *)malloc(ncap * sizeof(*next));
        if (!next) { free(frags); return OC_ERR_OOM; }
#define PUSH_FRAG(F) do {                                                   \
            if (nn == ncap) {                                               \
                ncap *= 2;                                                  \
                OcFragment *g = (OcFragment *)realloc(next, ncap * sizeof(*g)); \
                if (!g) { free(next); free(frags); return OC_ERR_OOM; }     \
                next = g;                                                   \
            }                                                               \
            next[nn++] = (F);                                               \
        } while (0)
        for (size_t i = 0; i < n; ++i) {
            OcFragment f = frags[i];
            if (f.tok >= 0) { PUSH_FRAG(f); continue; }
            size_t pos = f.off, end = f.off + f.len;
            const char *hit;
            while ((hit = find_bytes(text + pos, end - pos, sp->piece, sp->len))) {
                size_t at = (size_t)(hit - text);
                if (at > pos) PUSH_FRAG(((OcFragment){ pos, at - pos, -1 }));
                PUSH_FRAG(((OcFragment){ at, sp->len, (int64_t)sp->id }));
                pos = at + sp->len;
            }
            if (pos < end) PUSH_FRAG(((OcFragment){ pos, end - pos, -1 }));
        }
#undef PUSH_FRAG
        free(frags);
        frags = next;
        n = nn;
        cap = ncap;
    }
    *out_frags = frags;
    *out_n = n;
    return OC_OK;
}

static OcError bpe_encode_pretok(const OcBpeTokenizer *bpe, const char *text,
                                 bool parse_special,
                                 uint32_t **out_ids, size_t *out_count)
{
    size_t len = strlen(text);
    OcIdBuf out = { NULL, 0, 0 };
    OcMergeScratch m;
    memset(&m, 0, sizeof(m));
    OcFragment *frags = NULL;
    size_t n_frags = 0;

    OcError e = partition_specials(bpe, text, len, parse_special, &frags, &n_frags);
    for (size_t i = 0; e == OC_OK && i < n_frags; ++i) {
        if (frags[i].tok >= 0) e = idbuf_push(&out, (uint32_t)frags[i].tok);
        else e = encode_fragment(bpe, text + frags[i].off, frags[i].len, &m, &out);
    }
    free(frags);
    scratch_free(&m);
    if (e == OC_OK && !out.v) {
        out.v = (uint32_t *)malloc(sizeof(uint32_t));
        if (!out.v) e = OC_ERR_OOM;
    }
    if (e != OC_OK) {
        free(out.v);
        return e;
    }
    *out_ids = out.v;
    *out_count = out.n;
    return OC_OK;
}

/* Encode with special-piece pre-split. Mirrors Rust `BpeTokenizer::encode`. */
OcError oc_bpe_encode(const OcBpeTokenizer *bpe, const char *text,
                      uint32_t **out_ids, size_t *out_count)
{
    if (!bpe || !text || !out_ids || !out_count) return OC_ERR_INVALID_ARG;
    *out_ids = NULL;
    *out_count = 0;

    if (bpe->pretok != OC_PRETOK_NONE || bpe->ignore_merges) {
        return bpe_encode_pretok(bpe, text, true, out_ids, out_count);
    }

    if (bpe->n_special_pieces == 0) {
        return bpe_encode_segment(bpe, text, out_ids, out_count);
    }

    /* Scan for the earliest-matching special piece (by byte position).
     * Rust finds the minimum `pos` across all pieces; we do the same. */
    OcVector result;
    OcError e = oc_vector_init(&result, sizeof(uint32_t));
    if (e != OC_OK) return e;

    const char *rest = text;
    while (*rest) {
        size_t best_pos = SIZE_MAX;
        size_t best_len = 0;
        uint32_t best_id = 0;
        for (size_t i = 0; i < bpe->n_special_pieces; ++i) {
            const char *piece = bpe->special_pieces[i].piece;
            size_t plen = bpe->special_pieces[i].len;
            /* Find the first occurrence of `piece` in `rest`. */
            const char *found = strstr(rest, piece);
            if (found) {
                size_t pos = (size_t)(found - rest);
                if (pos < best_pos) {
                    best_pos = pos;
                    best_len = plen;
                    best_id = bpe->special_pieces[i].id;
                }
            }
        }
        if (best_pos == SIZE_MAX) {
            /* No more special pieces — encode the rest as a segment. */
            uint32_t *seg_ids;
            size_t seg_count;
            e = bpe_encode_segment(bpe, rest, &seg_ids, &seg_count);
            if (e != OC_OK) { oc_vector_free(&result); return e; }
            if (seg_count > 0) {
                e = oc_vector_push_n(&result, seg_ids, seg_count);
            }
            free(seg_ids);
            if (e != OC_OK) { oc_vector_free(&result); return e; }
            break;
        }
        /* Encode the text before the special piece. */
        if (best_pos > 0) {
            /* Temporarily NUL-terminate at best_pos. We copy to avoid
             * modifying the caller's string. */
            char *prefix = (char *)malloc(best_pos + 1);
            if (!prefix) { oc_vector_free(&result); return OC_ERR_OOM; }
            memcpy(prefix, rest, best_pos);
            prefix[best_pos] = '\0';
            uint32_t *seg_ids;
            size_t seg_count;
            e = bpe_encode_segment(bpe, prefix, &seg_ids, &seg_count);
            free(prefix);
            if (e != OC_OK) { oc_vector_free(&result); return e; }
            if (seg_count > 0) {
                e = oc_vector_push_n(&result, seg_ids, seg_count);
            }
            free(seg_ids);
            if (e != OC_OK) { oc_vector_free(&result); return e; }
        }
        /* Emit the special piece id. */
        e = oc_vector_push(&result, &best_id);
        if (e != OC_OK) { oc_vector_free(&result); return e; }
        rest += best_pos + best_len;
    }

    /* Materialize the result as a malloc'd array. */
    size_t count = oc_vector_len(&result);
    uint32_t *ids = (uint32_t *)malloc((count ? count : 1) * sizeof(uint32_t));
    if (!ids) { oc_vector_free(&result); return OC_ERR_OOM; }
    for (size_t i = 0; i < count; ++i) {
        ids[i] = *(const uint32_t *)oc_vector_get(&result, i);
    }
    oc_vector_free(&result);
    *out_ids = ids;
    *out_count = count;
    return OC_OK;
}

/* ─── Decode ──────────────────────────────────────────────────────────── */

OcError oc_bpe_decode_raw(const OcBpeTokenizer *bpe, const uint32_t *ids,
                          size_t count, uint8_t **out_bytes, size_t *out_len)
{
    if (!bpe || !ids || !out_bytes || !out_len) return OC_ERR_INVALID_ARG;
    *out_bytes = NULL;
    *out_len = 0;

    /* First pass: compute the total byte length of the concatenated token
     * strings. */
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t id = ids[i];
        if (id >= bpe->vocab_size || !bpe->id_to_token[id]) {
            return OC_ERR_TOKENIZER;
        }
        total += strlen(bpe->id_to_token[id]);
    }

    /* Allocate the concatenated string. */
    char *concat = (char *)malloc(total + 1);
    if (!concat) return OC_ERR_OOM;
    size_t off = 0;
    for (size_t i = 0; i < count; ++i) {
        const char *tok = bpe->id_to_token[ids[i]];
        size_t len = strlen(tok);
        memcpy(concat + off, tok, len);
        off += len;
    }
    concat[off] = '\0';

    if (!bpe->use_byte_fallback) {
        *out_bytes = (uint8_t *)concat;
        *out_len = off;
        return OC_OK;
    }

    /* Reverse the GPT-2 byte mapping. */
    /* Upper bound: each UTF-8 char (1-4 bytes) maps to 1 byte, so the output
     * is at most `off` bytes. */
    uint8_t *bytes = (uint8_t *)malloc(off + 1);
    if (!bytes) { free(concat); return OC_ERR_OOM; }
    size_t byte_len = 0;
    const char *p = concat;
    const char *end = concat + off;
    while (p < end) {
        uint32_t cp;
        size_t adv = oc_utf8_decode_cp(p, (size_t)(end - p), &cp);
        if (adv == 0) { p += 1; continue; }
        uint8_t b;
        if (gpt2_codepoint_to_byte(cp, &b)) {
            bytes[byte_len++] = b;
        } else {
            /* Not in the byte mapping — emit the UTF-8 bytes verbatim
             * (mirrors Rust's `None` branch). */
            for (size_t k = 0; k < adv; ++k) {
                bytes[byte_len++] = (uint8_t)p[k];
            }
        }
        p += adv;
    }
    free(concat);

    *out_bytes = bytes;
    *out_len = byte_len;
    return OC_OK;
}

OcError oc_bpe_decode(const OcBpeTokenizer *bpe, const uint32_t *ids,
                      size_t count, char **out_text)
{
    if (!out_text) return OC_ERR_INVALID_ARG;
    *out_text = NULL;
    uint8_t *bytes = NULL;
    size_t byte_len = 0;
    OcError e = oc_bpe_decode_raw(bpe, ids, count, &bytes, &byte_len);
    if (e != OC_OK) return e;

    /* The bytes may not be valid UTF-8 (e.g. mid-multibyte sequences split
     * across tokens, or placeholder tokens mapping to lone invalid bytes).
     * Apply lossy conversion like Rust's `String::from_utf8_lossy`: each
     * maximal invalid subsequence becomes one U+FFFD. */
    uint8_t *lossy = (uint8_t *)malloc(byte_len * 3 + 1);
    if (!lossy) { free(bytes); return OC_ERR_OOM; }
    size_t lossy_len = oc_utf8_lossy(bytes, byte_len, lossy);
    lossy[lossy_len] = '\0';
    free(bytes);

    *out_text = (char *)lossy;
    return OC_OK;
}

/* ─── Chat template rendering (ChatML + K2-Horizon) ──────────────────── */

typedef struct {
    char  *p;
    size_t n;
    size_t cap;
    bool   oom;
} OcStrBuf;

static void sb_append_n(OcStrBuf *b, const char *s, size_t n)
{
    if (b->oom || n == 0) return;
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < b->n + n + 1) cap *= 2;
        char *p = (char *)realloc(b->p, cap);
        if (!p) { b->oom = true; return; }
        b->p = p;
        b->cap = cap;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = '\0';
}

static void sb_append(OcStrBuf *b, const char *s)
{
    sb_append_n(b, s, strlen(s));
}

/* Last occurrence of `needle` in s[0..len), or NULL. */
static const char *find_last(const char *s, size_t len, const char *needle)
{
    size_t nl = strlen(needle);
    if (nl == 0 || nl > len) return NULL;
    for (size_t i = len - nl + 1; i-- > 0;) {
        if (memcmp(s + i, needle, nl) == 0) return s + i;
    }
    return NULL;
}

/* K2 assistant turn. Mirrors the GGUF Jinja template: when the content
 * embeds a closed think block (`...</ifm|think>answer`), the thinking text
 * is split out (`split(close)[0].rstrip('\n').split(open)[-1].lstrip('\n')`)
 * and the answer is the text after the last close tag, left-stripped of
 * newlines. The think block is always emitted (empty when no thinking). */
static void render_k2_assistant(OcStrBuf *b, const char *content)
{
    static const char *const tags[] = { "ifm|think", "ifm|think_fast",
                                        "ifm|think_faster" };
    const char *tag = tags[0];
    const char *think = "";
    size_t think_len = 0;
    const char *answer = content;
    size_t clen = strlen(content);
    for (size_t t = 0; t < 3; ++t) {
        char close[32], open[32];
        snprintf(close, sizeof(close), "</%s>", tags[t]);
        snprintf(open, sizeof(open), "<%s>", tags[t]);
        const char *first_close = strstr(content, close);
        if (!first_close) continue;
        tag = tags[t];
        /* thinking = before first close, rstrip '\n', after last open,
         * lstrip '\n'. */
        size_t before = (size_t)(first_close - content);
        while (before > 0 && content[before - 1] == '\n') before--;
        const char *o = find_last(content, before, open);
        think = o ? o + strlen(open) : content;
        think_len = before - (size_t)(think - content);
        while (think_len > 0 && *think == '\n') { think++; think_len--; }
        answer = find_last(content, clen, close) + strlen(close);
        break;
    }
    while (*answer == '\n') answer++;

    sb_append(b, "<|ifm|im_start|>assistant\n<");
    sb_append(b, tag);
    sb_append(b, ">\n");
    if (think_len > 0) {
        sb_append_n(b, think, think_len);
        sb_append(b, "\n");
    }
    sb_append(b, "</");
    sb_append(b, tag);
    sb_append(b, ">\n");
    sb_append(b, answer);
    sb_append(b, "<|ifm|im_end|>");
}

/* ─── Glimmer (Muse-Glimmer / Llama-4 style) text chat template ──────── */

static bool glimmer_is(const char *s, const char *lit)
{
    return s && strcmp(s, lit) == 0;
}

/* esc(): break "<|" (every special token looks like "<|...|>") and the bare
 * media placeholders (the multimodal processor rewrites them positionally). */
static void glimmer_append_escaped(OcStrBuf *b, const char *value)
{
    if (!value) return;
    const char *p = value;
    while (*p) {
        if (p[0] == '<' && p[1] == '|') {
            sb_append(b, "< |");
            p += 2;
        } else if (strncmp(p, "<image>", 7) == 0) {
            sb_append(b, "< image>");
            p += 7;
        } else if (strncmp(p, "<video>", 7) == 0) {
            sb_append(b, "< video>");
            p += 7;
        } else {
            sb_append_n(b, p, 1);
            p++;
        }
    }
}

/* Case-insensitive search for `needle` (lowercase) in `hay`. */
static bool glimmer_contains_ci(const char *hay, const char *needle)
{
    if (!hay) return false;
    size_t nl = strlen(needle);
    for (const char *p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nl && p[i]
               && (p[i] >= 'A' && p[i] <= 'Z' ? p[i] - 'A' + 'a' : p[i]) == needle[i])
            i++;
        if (i == nl) return true;
    }
    return false;
}

/* The template rewrites "Reasoning effort" (any of four spellings) to
 * "Reasoning strength" inside the instructions and adds its own
 * "Reasoning strength: 512." line only when none is present after that. */
static void glimmer_append_instructions(OcStrBuf *b, const char *instructions)
{
    static const char *const from[] = { "Reasoning effort", "Reasoning Effort",
                                       "reasoning effort", "REASONING EFFORT" };
    static const char *const to[]   = { "Reasoning strength", "Reasoning Strength",
                                       "reasoning strength", "REASONING STRENGTH" };
    const char *p = instructions;
    while (*p) {
        size_t k = 0;
        for (; k < 4; ++k) {
            size_t n = strlen(from[k]);
            if (strncmp(p, from[k], n) == 0) {
                sb_append(b, to[k]);
                p += n;
                break;
            }
        }
        if (k == 4) { sb_append_n(b, p, 1); p++; }
    }
}

/* Official reasoning_effort → "Reasoning strength: N." map. "xhigh" is the
 * template default; NULL means "use the default". Returns false for an
 * unsupported name. */
static bool glimmer_reasoning_strength(const char *effort, unsigned *out)
{
    static const struct { const char *name; unsigned strength; } k_map[] = {
        { "low", 8 }, { "medium", 32 }, { "high", 256 }, { "xhigh", 512 },
    };
    if (!effort) { *out = 512; return true; }
    for (size_t i = 0; i < sizeof(k_map) / sizeof(k_map[0]); ++i) {
        if (strcmp(effort, k_map[i].name) == 0) {
            *out = k_map[i].strength;
            return true;
        }
    }
    return false;
}

/* The system header the official template emits first. A leading
 * system/developer message is appended as another paragraph. An explicit
 * "reasoning strength/effort:" in the instructions wins over `effort`.
 * The template also inserts "Current date: <today>." when strftime_now is
 * available (the HF processor always provides it); a C renderer has no
 * portable date source, so no current date is emitted. */
static void render_glimmer_system(OcStrBuf *b, const char *instructions,
                                 const char *effort)
{
    unsigned strength = 512;
    (void)glimmer_reasoning_strength(effort, &strength);  /* validated by caller */
    sb_append(b, "<|start|>system<|message|>"
                 "You are an open source large language model trained by Meta Superintelligence Labs"
                 "\n\nKnowledge cutoff: 2026-02-28.");
    if (instructions) {
        sb_append(b, "\n\n");
        glimmer_append_instructions(b, instructions);
    }
    if (!glimmer_contains_ci(instructions, "reasoning strength:")
        && !glimmer_contains_ci(instructions, "reasoning effort")) {
        char line[48];
        int n = snprintf(line, sizeof(line), "\n\nReasoning strength: %u.", strength);
        if (n > 0) sb_append_n(b, line, (size_t)n);
    }
    sb_append(b, "\n\nUse the appropriate recipient for each message:"
                 "\n\n- \"self\": private reasoning and tool planning."
                 "\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls."
                 "\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses."
                 "\n\n# Valid recipients: \"self\", \"commentary\", \"user\"."
                 "<|eot|>");
}

/* One Glimmer message. OcChatMessage carries only role + content, so an
 * assistant message is always addressed to the user (the recipient that
 * ends the turn, <|eot|>); private reasoning and tool turns are not
 * expressible. */
static void render_glimmer_message(OcStrBuf *b, const OcChatMessage *m)
{
    const char *role = m->role;
    const char *content = m->content;

    if (glimmer_is(role, "system") || glimmer_is(role, "developer")) {
        sb_append(b, "<|start|>");
        sb_append(b, role);
        sb_append(b, "<|message|>");
        glimmer_append_escaped(b, content);
        sb_append(b, "<|eot|>");
    } else if (glimmer_is(role, "user")) {
        sb_append(b, "<|start|>user<|message|>");
        glimmer_append_escaped(b, content);
        sb_append(b, "<|eot|>");
    } else if (glimmer_is(role, "tool")) {
        /* No tool name is carried by OcChatMessage; render the template's
         * tool_output wrapper with an empty name. */
        sb_append(b, "<|start|>tool <|message|><tool_output name=\"\">\n");
        glimmer_append_escaped(b, content);
        sb_append(b, "\n</tool_output><|eot|>");
    } else if (glimmer_is(role, "assistant")) {
        sb_append(b, "<|start|>assistant to=user<|message|>");
        glimmer_append_escaped(b, content);
        sb_append(b, "<|eot|>");
    }
    /* Other roles are dropped, as by the Jinja template. */
}

OcError oc_tokenizer_apply_glimmer_template(const OcChatMessage *messages,
                                           size_t n_messages,
                                           bool add_generation_prompt,
                                           const char *effort,
                                           char **out_text)
{
    if (!out_text || (n_messages > 0 && !messages)) return OC_ERR_INVALID_ARG;
    *out_text = NULL;
    unsigned strength;
    if (!glimmer_reasoning_strength(effort, &strength)) return OC_ERR_INVALID_ARG;
    for (size_t i = 0; i < n_messages; ++i) {
        if (!messages[i].role || !messages[i].content) return OC_ERR_INVALID_ARG;
    }

    OcStrBuf b = { NULL, 0, 0, false };
    sb_append_n(&b, "", 0);
    size_t first = 0;
    const char *instructions = NULL;
    if (n_messages > 0 && (glimmer_is(messages[0].role, "system")
                          || glimmer_is(messages[0].role, "developer"))) {
        instructions = messages[0].content;
        first = 1;
    }
    render_glimmer_system(&b, instructions, effort);
    for (size_t i = first; i < n_messages; ++i)
        render_glimmer_message(&b, &messages[i]);
    if (add_generation_prompt) sb_append(&b, "<|start|>assistant");

    if (!b.p && !b.oom) {
        b.p = (char *)calloc(1, 1);
        if (!b.p) b.oom = true;
    }
    if (b.oom) {
        free(b.p);
        return OC_ERR_OOM;
    }
    *out_text = b.p;
    return OC_OK;
}

OcError oc_tokenizer_apply_chat_template(const OcChatMessage *messages,
                                         size_t n_messages,
                                         OcTemplateKind kind,
                                         bool add_generation_prompt,
                                         char **out_text)
{
    if (!out_text || (n_messages > 0 && !messages)) return OC_ERR_INVALID_ARG;
    if (kind != OC_TEMPLATE_CHATML && kind != OC_TEMPLATE_K2
        && kind != OC_TEMPLATE_K2_NO_THINK
        && kind != OC_TEMPLATE_GLIMMER) {
        return OC_ERR_INVALID_ARG;
    }
    *out_text = NULL;
    for (size_t i = 0; i < n_messages; ++i) {
        if (!messages[i].role || !messages[i].content) return OC_ERR_INVALID_ARG;
    }

    if (kind == OC_TEMPLATE_GLIMMER) {
        return oc_tokenizer_apply_glimmer_template(messages, n_messages,
                                                   add_generation_prompt, NULL,
                                                   out_text);
    }
    OcStrBuf b = { NULL, 0, 0, false };
    sb_append_n(&b, "", 0);
    if (kind == OC_TEMPLATE_CHATML) {
        for (size_t i = 0; i < n_messages; ++i) {
            sb_append(&b, "<|im_start|>");
            sb_append(&b, messages[i].role);
            sb_append(&b, "\n");
            sb_append(&b, messages[i].content);
            sb_append(&b, "<|im_end|>\n");
        }
        if (add_generation_prompt) sb_append(&b, "<|im_start|>assistant\n");
    } else {
        for (size_t i = 0; i < n_messages; ++i) {
            const char *role = messages[i].role;
            if (strcmp(role, "assistant") == 0) {
                render_k2_assistant(&b, messages[i].content);
            } else if (strcmp(role, "system") == 0 || strcmp(role, "user") == 0
                       || strcmp(role, "tool") == 0) {
                sb_append(&b, "<|ifm|im_start|>");
                sb_append(&b, role);
                sb_append(&b, "\n");
                sb_append(&b, messages[i].content);
                sb_append(&b, "<|ifm|im_end|>");
            }
            /* Other roles are dropped, as by the Jinja template. */
        }
        if (add_generation_prompt) {
            sb_append(&b, kind == OC_TEMPLATE_K2_NO_THINK
                          ? "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\n"
                          : "<|ifm|im_start|>assistant\n<ifm|think>\n");
        }
    }
    if (!b.p && !b.oom) {
        b.p = (char *)calloc(1, 1);
        if (!b.p) b.oom = true;
    }
    if (b.oom) {
        free(b.p);
        return OC_ERR_OOM;
    }
    *out_text = b.p;
    return OC_OK;
}

OcTemplateKind oc_tokenizer_detect_template(const OcGgufFile *gguf)
{
    const char *tmpl = NULL;
    size_t len = 0;
    if (gguf && oc_gguf_metadata_get_str(gguf, "tokenizer.chat_template", &tmpl, &len)
        && tmpl && find_bytes(tmpl, len, "<|ifm|im_start|>", 16)) {
        return OC_TEMPLATE_K2;
    }
    /* Muse-Glimmer / Llama-4 style: <|start|>role[ to=recipient]<|message|>.
     * The architecture alone is enough when the GGUF has no template. */
    const char *arch = NULL;
    size_t arch_len = 0;
    bool is_muse = gguf && oc_gguf_metadata_get_str(gguf, "general.architecture",
                                                    &arch, &arch_len)
        && arch && (strcmp(arch, "muse-glimmer") == 0
                    || strcmp(arch, "muse_glimmer") == 0);
    if (is_muse
        || (tmpl && find_bytes(tmpl, len, "<|start|>", 9)
            && find_bytes(tmpl, len, "<|message|>", 11))) {
        return OC_TEMPLATE_GLIMMER;
    }
    return OC_TEMPLATE_CHATML;
}

/* ─── Load from GGUF metadata ─────────────────────────────────────────── */

/* Load a BPE tokenizer from GGUF metadata. Mirrors Rust `load_bpe`. */
OcError oc_bpe_load_from_gguf(const OcGgufFile *gguf, OcArena *arena,
                              OcBpeTokenizer **out)
{
    if (!gguf || !arena || !out) return OC_ERR_INVALID_ARG;
    *out = NULL;
    init_byte_to_gpt2_str();

    /* Read tokenizer.ggml.tokens (required) and tokenizer.ggml.merges (optional). */
    OcVector tokens;
    OcError e = oc_tokenizer_string_array(gguf, "tokenizer.ggml.tokens", arena, &tokens);
    if (e != OC_OK) return e;

    OcVector merges;
    const OcGgufMetadataValue *merges_val = oc_gguf_metadata_get(gguf, "tokenizer.ggml.merges");
    if (merges_val && merges_val->type == OC_GGUF_MT_ARRAY) {
        e = oc_tokenizer_string_array(gguf, "tokenizer.ggml.merges", arena, &merges);
        if (e != OC_OK) { oc_vector_free(&tokens); return e; }
    } else {
        e = oc_vector_init(&merges, sizeof(char *));
        if (e != OC_OK) { oc_vector_free(&tokens); return e; }
    }

    size_t vocab_size = oc_vector_len(&tokens);
    OcBpeTokenizer *bpe = (OcBpeTokenizer *)oc_arena_alloc(arena, sizeof(*bpe), sizeof(void*));
    if (!bpe) { oc_vector_free(&tokens); oc_vector_free(&merges); return OC_ERR_OOM; }
    memset(bpe, 0, sizeof(*bpe));
    bpe->vocab = oc_hashtable_new(vocab_size * 2 > 0 ? vocab_size * 2 : 256);
    bpe->merge_ranks = oc_u64map_new(oc_vector_len(&merges) > 0 ? oc_vector_len(&merges) * 2 : 64);
    bpe->merged_ids = oc_u64map_new(oc_vector_len(&merges) > 0 ? oc_vector_len(&merges) * 2 : 64);
    bpe->use_byte_fallback = true;
    bpe->vocab_size = vocab_size;
    bpe->id_to_token = oc_arena_alloc(arena, vocab_size * sizeof(char *), sizeof(void *));
    if (!bpe->vocab || !bpe->merge_ranks || !bpe->merged_ids || !bpe->id_to_token) {
        oc_vector_free(&tokens); oc_vector_free(&merges);
        oc_bpe_free(bpe);
        return OC_ERR_OOM;
    }

    /* Build vocab + id_to_token. */
    for (size_t id = 0; id < vocab_size; ++id) {
        char *tok = *(char *const *)oc_vector_get(&tokens, id);
        bpe->id_to_token[id] = tok;
        oc_hashtable_put(bpe->vocab, tok, (void *)(uintptr_t)id, NULL);
    }

    /* Pre-tokenizer selection (absent / unknown → legacy path). */
    oc_gguf_metadata_get_bool(gguf, "tokenizer.hf.ignore_merges", &bpe->ignore_merges);
    const char *pre = NULL;
    size_t pre_len = 0;
    if (oc_gguf_metadata_get_str(gguf, "tokenizer.ggml.pre", &pre, &pre_len)) {
        bpe->pretok = oc_pretok_type_from_name(pre);
    }
    if (bpe->pretok != OC_PRETOK_NONE || bpe->ignore_merges) {
        for (uint32_t b = 0; b < 256; ++b) {
            void *vp;
            bpe->byte_id_ok[b] = oc_hashtable_get(bpe->vocab, byte_to_gpt2_str[b], &vp);
            bpe->byte_ids[b] = bpe->byte_id_ok[b] ? (uint32_t)(uintptr_t)vp : 0;
        }
    }
    size_t n_unresolved_merges = 0;

    /* Build merge ranks + merged ids. */
    for (size_t rank = 0; rank < oc_vector_len(&merges); ++rank) {
        const char *merge = *(char *const *)oc_vector_get(&merges, rank);
        /* Split on the first space. */
        const char *sp = strchr(merge, ' ');
        if (!sp) {
            /* Invalid merge entry — mirrors Rust's `InvalidMergeEntry`
             * error in `load_bpe`. */
            oc_log_error("tokenizer_bpe: invalid merge entry \"%s\" (no space)",
                         merge);
            oc_vector_free(&tokens); oc_vector_free(&merges);
            oc_bpe_free(bpe);
            return OC_ERR_TOKENIZER;
        }
        size_t left_len = (size_t)(sp - merge);
        const char *right = sp + 1;
        /* Look up left and right in vocab. We need NUL-terminated keys, so
         * we dup the left part. */
        char *left = oc_arena_dup_n(arena, merge, left_len);
        if (!left) {
            oc_vector_free(&tokens); oc_vector_free(&merges);
            oc_bpe_free(bpe);
            return OC_ERR_OOM;
        }
        void *lvp, *rvp, *mvp;
        if (!oc_hashtable_get(bpe->vocab, left, &lvp)
            || !oc_hashtable_get(bpe->vocab, right, &rvp)) {
            n_unresolved_merges++;
            continue;
        }
        /* Build merged token string: left + right. */
        size_t right_len = strlen(right);
        char *merged = oc_arena_alloc(arena, left_len + right_len + 1, 1);
        if (!merged) {
            oc_vector_free(&tokens); oc_vector_free(&merges);
            oc_bpe_free(bpe);
            return OC_ERR_OOM;
        }
        memcpy(merged, left, left_len);
        memcpy(merged + left_len, right, right_len);
        merged[left_len + right_len] = '\0';
        if (!oc_hashtable_get(bpe->vocab, merged, &mvp)) {
            n_unresolved_merges++;
            continue;
        }
        uint32_t left_id = (uint32_t)(uintptr_t)lvp;
        uint32_t right_id = (uint32_t)(uintptr_t)rvp;
        uint32_t merged_id = (uint32_t)(uintptr_t)mvp;
        uint32_t prev_rank;
        if (bpe->pretok != OC_PRETOK_NONE
            && oc_u64map_get(bpe->merge_ranks, oc_pair_key(left_id, right_id), &prev_rank)) {
            /* llama.cpp keeps the first rank of a duplicated merge. */
            continue;
        }
        oc_u64map_put(bpe->merge_ranks, oc_pair_key(left_id, right_id), (uint32_t)rank);
        oc_u64map_put(bpe->merged_ids, oc_pair_key(left_id, right_id), merged_id);
    }

    if (n_unresolved_merges > 0 && bpe->pretok != OC_PRETOK_NONE) {
        /* llama.cpp would still apply these (as non-vocab intermediate
         * strings); the id-based merge table cannot represent them. */
        oc_log(OC_LOG_WARN, "tokenizer_bpe: %zu merge(s) reference strings "
               "outside the vocab and were skipped", n_unresolved_merges);
    }

    /* Collect CONTROL (3) / USER_DEFINED (4) special pieces. */
    const OcGgufMetadataValue *tt = oc_gguf_metadata_get(gguf, "tokenizer.ggml.token_type");
    if (tt && tt->type == OC_GGUF_MT_ARRAY) {
        /* First pass: count special pieces. */
        size_t n_special = 0;
        for (size_t i = 0; i < tt->v.arr.len; ++i) {
            const OcGgufMetadataValue *elem = &tt->v.arr.values[i];
            int32_t t = 0;
            if (elem->type == OC_GGUF_MT_INT32) t = elem->v.i32;
            else if (elem->type == OC_GGUF_MT_UINT32) t = (int32_t)elem->v.u32;
            else continue;
            if ((t == 3 || t == 4) && i < vocab_size) {
                const char *piece = bpe->id_to_token[i];
                if (piece && piece[0] != '\0') {
                    n_special++;
                }
            }
        }
        if (n_special > 0) {
            bpe->special_pieces = oc_arena_alloc(arena,
                                                 n_special * sizeof(*bpe->special_pieces),
                                                 sizeof(void *));
            if (!bpe->special_pieces) {
                oc_vector_free(&tokens); oc_vector_free(&merges);
                oc_bpe_free(bpe);
                return OC_ERR_OOM;
            }
            size_t idx = 0;
            for (size_t i = 0; i < tt->v.arr.len; ++i) {
                const OcGgufMetadataValue *elem = &tt->v.arr.values[i];
                int32_t t = 0;
                if (elem->type == OC_GGUF_MT_INT32) t = elem->v.i32;
                else if (elem->type == OC_GGUF_MT_UINT32) t = (int32_t)elem->v.u32;
                else continue;
                if ((t == 3 || t == 4) && i < vocab_size) {
                    const char *piece = bpe->id_to_token[i];
                    if (piece && piece[0] != '\0') {
                        bpe->special_pieces[idx].piece = (char *)piece;
                        bpe->special_pieces[idx].id = (uint32_t)i;
                        bpe->special_pieces[idx].len = strlen(piece);
                        bpe->special_pieces[idx].control = (t == 3);
                        idx++;
                    }
                }
            }
            bpe->n_special_pieces = idx;
            /* Sort by descending length (mirrors Rust). Use simple insertion
             * sort — the special-piece count is small (< 100 typically). */
            for (size_t i = 1; i < bpe->n_special_pieces; ++i) {
                struct OcBpeSpecialPiece tmp = bpe->special_pieces[i];
                size_t j = i;
                while (j > 0 && bpe->special_pieces[j - 1].len < tmp.len) {
                    bpe->special_pieces[j] = bpe->special_pieces[j - 1];
                    j--;
                }
                bpe->special_pieces[j] = tmp;
            }
        }
    }

    /* Read special-token ids from metadata. */
    uint32_t v;
    if (oc_gguf_metadata_get_u32(gguf, "tokenizer.ggml.unknown_token_id", &v)) {
        bpe->has_unknown = true; bpe->unknown_id = v;
    }
    if (oc_gguf_metadata_get_u32(gguf, "tokenizer.ggml.bos_token_id", &v)) {
        bpe->has_bos = true; bpe->bos_id = v;
    }
    if (oc_gguf_metadata_get_u32(gguf, "tokenizer.ggml.eos_token_id", &v)) {
        bpe->has_eos = true; bpe->eos_id = v;
    }
    if (oc_gguf_metadata_get_u32(gguf, "tokenizer.ggml.padding_token_id", &v)
        || oc_gguf_metadata_get_u32(gguf, "tokenizer.ggml.pad_token_id", &v)) {
        bpe->has_pad = true; bpe->pad_id = v;
    }
    if (oc_gguf_metadata_get_u32(gguf, "tokenizer.ggml.separator_token_id", &v)
        || oc_gguf_metadata_get_u32(gguf, "tokenizer.ggml.sep_token_id", &v)) {
        bpe->has_separator = true; bpe->separator_id = v;
    }
    if (oc_gguf_metadata_get_u32(gguf, "tokenizer.ggml.cls_token_id", &v)) {
        bpe->has_cls = true; bpe->cls_id = v;
    }
    if (oc_gguf_metadata_get_u32(gguf, "tokenizer.ggml.eot_token_id", &v)) {
        bpe->has_eot = true; bpe->eot_id = v;
    }
    if (oc_gguf_metadata_get_u32(gguf, "tokenizer.ggml.mask_token_id", &v)) {
        bpe->has_mask = true; bpe->mask_id = v;
    }

    oc_vector_free(&tokens);
    oc_vector_free(&merges);
    *out = bpe;
    return OC_OK;
}

void oc_bpe_fill_special_tokens(const OcBpeTokenizer *bpe, OcTokenizer *out)
{
    if (!bpe || !out) return;
    out->has_unknown = bpe->has_unknown;     out->unknown_id = bpe->unknown_id;
    out->has_bos = bpe->has_bos;            out->bos_id = bpe->bos_id;
    out->has_eos = bpe->has_eos;            out->eos_id = bpe->eos_id;
    out->has_pad = bpe->has_pad;             out->pad_id = bpe->pad_id;
    out->has_separator = bpe->has_separator; out->separator_id = bpe->separator_id;
    out->has_cls = bpe->has_cls;             out->cls_id = bpe->cls_id;
    out->has_mask = bpe->has_mask;           out->mask_id = bpe->mask_id;

    /* Extra end-of-generation tokens for K2 only. `<|ifm|im_end|>` closes
     * every K2 turn; `<|eot_id|>` is on llama.cpp's EOG list for this vocab.
     * Other BPE models can contain the same spellings and must not stop. */
    static const char *const k_eog_names[] = { "<|ifm|im_end|>", "<|eot_id|>" };
    out->n_eog = 0;
    if (bpe->pretok == OC_PRETOK_K2_HORIZON) {
        for (size_t i = 0; i < sizeof(k_eog_names) / sizeof(k_eog_names[0]); ++i) {
            uint32_t id;
            if (oc_bpe_token_to_id(bpe, k_eog_names[i], &id)
                && !(out->has_eos && out->eos_id == id)
                && out->n_eog < OC_TOK_MAX_EOG) {
                out->eog_ids[out->n_eog++] = id;
            }
        }
    }
    /* Muse-Glimmer (Llama-4 style): <|eot|> ends the turn and is EOG;
     * <|eom|> only ends a message inside a turn, so generation must
     * continue. The GGUF's eot_token_id is authoritative; the spelling is
     * the fallback. eos is already in the list via is_eog(). */
    if (bpe->has_eot) {
        bool dup = (out->has_eos && out->eos_id == bpe->eot_id);
        for (size_t i = 0; !dup && i < out->n_eog; ++i)
            dup = out->eog_ids[i] == bpe->eot_id;
        if (!dup && out->n_eog < OC_TOK_MAX_EOG)
            out->eog_ids[out->n_eog++] = bpe->eot_id;
    }
}

bool oc_bpe_token_to_id(const OcBpeTokenizer *bpe, const char *text,
                        uint32_t *out_id)
{
    if (!bpe || !bpe->vocab || !text || !out_id) return false;
    void *vp;
    if (!oc_hashtable_get(bpe->vocab, text, &vp)) return false;
    *out_id = (uint32_t)(uintptr_t)vp;
    return true;
}

/* ─── OcTokenizer wrapper dispatch ────────────────────────────────────── */

OcError oc_tokenizer_encode(const OcTokenizer *t, const char *text,
                            OcSpecialTokenPolicy policy,
                            uint32_t **out_ids, size_t *out_count)
{
    if (!t || !text || !out_ids || !out_count) return OC_ERR_INVALID_ARG;
    *out_ids = NULL;
    *out_count = 0;

    /* Determine whether BOS should be prepended after the kind-specific
     * encode runs. OC_TOK_ADD_BOS mirrors Rust `EncodeOptions { add_bos:
     * true }` — the BOS id is prepended only when the tokenizer has one. */
    bool prepend_bos = (policy == OC_TOK_ADD_BOS) && t->has_bos;

    /* For BPE, OC_TOK_DISALLOW_SPECIAL suppresses special-piece matching.
     * The other kinds (SP/WP/Tiktoken) have no special-piece pre-split, but
     * their vocab lookups can still resolve marker text (e.g. `</s>`) to a
     * special-token id; those are filtered from the output below so the
     * injection-prevention promise (VAL-TOK-004) holds for every kind. */
    OcError e;
    if (t->kind == OC_TOK_KIND_BPE && t->bpe) {
        const OcBpeTokenizer *bpe = t->bpe;
        if (bpe->pretok != OC_PRETOK_NONE || bpe->ignore_merges) {
            e = bpe_encode_pretok(bpe, text, policy != OC_TOK_DISALLOW_SPECIAL,
                                  out_ids, out_count);
        } else if (policy == OC_TOK_DISALLOW_SPECIAL) {
            OcBpeTokenizer tmp = *bpe;
            tmp.n_special_pieces = 0;
            e = oc_bpe_encode(&tmp, text, out_ids, out_count);
        } else {
            e = oc_bpe_encode(bpe, text, out_ids, out_count);
        }
    } else if (t->kind == OC_TOK_KIND_SENTENCEPIECE && t->sp) {
        e = oc_sp_encode(t->sp, text, out_ids, out_count);
    } else if (t->kind == OC_TOK_KIND_WORDPIECE && t->wp) {
        e = oc_wp_encode(t->wp, text, out_ids, out_count);
    } else if (t->kind == OC_TOK_KIND_TIKTOKEN && t->tiktoken) {
        e = oc_tiktoken_encode(t->tiktoken, text, out_ids, out_count);
    } else {
        return OC_ERR_TOKENIZER;
    }
    if (e != OC_OK) return e;

    /* Enforce OC_TOK_DISALLOW_SPECIAL for the non-BPE kinds: drop any
     * special-token id that surfaced from ordinary vocab lookups.
     * ponytail: dropped rather than re-segmented as ordinary pieces; add
     * per-kind byte-fallback segmentation if fidelity matters. */
    if (policy == OC_TOK_DISALLOW_SPECIAL && t->kind != OC_TOK_KIND_BPE
        && *out_ids) {
        uint32_t *ids = *out_ids;
        size_t kept = 0;
        for (size_t i = 0; i < *out_count; ++i) {
            if (!oc_tokenizer_is_special(t, ids[i])) {
                ids[kept++] = ids[i];
            }
        }
        *out_count = kept;
    }

    /* Prepend BOS if requested and the tokenizer has one (VAL-TOK-007). */
    if (prepend_bos && out_ids) {
        size_t n = *out_count;
        uint32_t *with_bos = (uint32_t *)malloc((n + 1) * sizeof(uint32_t));
        if (!with_bos) {
            free(*out_ids);
            *out_ids = NULL;
            *out_count = 0;
            return OC_ERR_OOM;
        }
        with_bos[0] = t->bos_id;
        if (n > 0) {
            memcpy(with_bos + 1, *out_ids, n * sizeof(uint32_t));
        }
        free(*out_ids);
        *out_ids = with_bos;
        *out_count = n + 1;
    }
    return OC_OK;
}

OcError oc_tokenizer_decode(const OcTokenizer *t, const uint32_t *ids,
                            size_t count, char **out_text)
{
    if (!t || !out_text) return OC_ERR_INVALID_ARG;
    *out_text = NULL;
    if (count == 0 || !ids) {
        char *empty = (char *)malloc(1);
        if (!empty) return OC_ERR_OOM;
        empty[0] = '\0';
        *out_text = empty;
        return OC_OK;
    }
    if (t->kind == OC_TOK_KIND_BPE && t->bpe) {
        return oc_bpe_decode(t->bpe, ids, count, out_text);
    }
    if (t->kind == OC_TOK_KIND_SENTENCEPIECE && t->sp) {
        return oc_sp_decode(t->sp, ids, count, out_text);
    }
    if (t->kind == OC_TOK_KIND_WORDPIECE && t->wp) {
        return oc_wp_decode(t->wp, ids, count, out_text);
    }
    if (t->kind == OC_TOK_KIND_TIKTOKEN && t->tiktoken) {
        return oc_tiktoken_decode(t->tiktoken, ids, count, out_text);
    }
    return OC_ERR_TOKENIZER;
}

bool oc_tokenizer_is_special(const OcTokenizer *t, uint32_t id)
{
    if (!t) return false;
    return (t->has_unknown && t->unknown_id == id)
        || (t->has_bos && t->bos_id == id)
        || (t->has_eos && t->eos_id == id)
        || (t->has_pad && t->pad_id == id)
        || (t->has_separator && t->separator_id == id)
        || (t->has_cls && t->cls_id == id)
        || (t->has_mask && t->mask_id == id);
}

bool oc_tokenizer_is_eog(const OcTokenizer *t, uint32_t id)
{
    if (!t) return false;
    if (t->has_eos && t->eos_id == id) return true;
    for (size_t i = 0; i < t->n_eog && i < OC_TOK_MAX_EOG; ++i) {
        if (t->eog_ids[i] == id) return true;
    }
    return false;
}

bool oc_tokenizer_add_bos_default(const OcTokenizer *t)
{
    if (!t) return false;
    if (t->has_add_bos_token) {
        return t->add_bos_token;
    }
    /* Rust default: only SentencePiece adds BOS. BPE does not. */
    return t->kind == OC_TOK_KIND_SENTENCEPIECE;
}

/* ─── Free ────────────────────────────────────────────────────────────── */

void oc_bpe_free(OcBpeTokenizer *bpe)
{
    if (!bpe) return;
    /* Free the malloc'd u64 maps. All other allocations (strings,
     * id_to_token array, special_pieces) are arena-owned. */
    oc_u64map_free(bpe->merge_ranks);
    oc_u64map_free(bpe->merged_ids);
    oc_hashtable_free(bpe->vocab);
    /* Clear the pointers so a double-free is safe. */
    bpe->merge_ranks = NULL;
    bpe->merged_ids = NULL;
    bpe->vocab = NULL;
}

void oc_tokenizer_free(OcTokenizer *t)
{
    if (!t) return;
    /* Free the per-kind malloc'd internals. The arena owns all other
     * allocations (token strings, id_to_token arrays, scores, etc.). */
    if (t->bpe) {
        oc_bpe_free(t->bpe);
    }
    if (t->sp) {
        oc_sp_free(t->sp);
    }
    if (t->wp) {
        oc_wp_free(t->wp);
    }
    if (t->tiktoken) {
        oc_tiktoken_free(t->tiktoken);
    }
    if (t->arena) {
        oc_arena_free(t->arena);
    }
    memset(t, 0, sizeof(*t));
}
