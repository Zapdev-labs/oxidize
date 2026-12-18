/*
 * finetune.c — LoRA/SFT finetuning implementation (stubs + infrastructure).
 */
#define _POSIX_C_SOURCE 200809L
#include "oxidize/finetune.h"

#include "oxidize/chat.h"
#include "oxidize/json.h"
#include "oxidize/log.h"
#include "oxidize/parallel.h"
#include "oxidize/sampling.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

const char *oc_ft_strategy_name(OcFtStrategy s)
{
    switch (s) {
    case OC_FT_SFT:        return "sft";
    case OC_FT_SELF_TRAIN: return "self-train";
    case OC_FT_DPO:        return "dpo";
    case OC_FT_PPO:        return "ppo";
    case OC_FT_DISTILL:    return "distill";
    default: return "unknown";
    }
}

OcError oc_finetune_run(const OcFtConfig *cfg)
{
    if (!cfg || !cfg->dataset_path) return OC_ERR_INVALID_ARG;

    if (cfg->strategy == OC_FT_DISTILL) {
        const char *dir = cfg->output_dir ? cfg->output_dir : "./adapters";
        /* Owner-only: distill traces hold prompts and responses. */
        if (mkdir(dir, 0700) != 0 && errno != EEXIST) return OC_ERR_IO;
        char out_path[1024];
        int nw = snprintf(out_path, sizeof(out_path), "%s/distill.jsonl", dir);
        if (nw < 0 || (size_t)nw >= sizeof(out_path)) return OC_ERR_INVALID_ARG;
        uint32_t kept = 0, dropped = 0;
        OcError me = oc_finetune_mold_dataset(cfg->dataset_path, out_path, &kept, &dropped);
        if (me != OC_OK) return me;
        fprintf(stderr, "distill: kept=%u dropped=%u output=%s\n", kept, dropped, out_path);
        return OC_OK;
    }

    if (!cfg->model_path) return OC_ERR_INVALID_ARG;

    if (cfg->verbose) {
        fprintf(stderr, "finetune: strategy=%s model=%s dataset=%s\n",
                oc_ft_strategy_name(cfg->strategy),
                cfg->model_path, cfg->dataset_path);
        fprintf(stderr, "  lora_rank=%u lora_alpha=%u epochs=%u batch_size=%u\n",
                cfg->lora_rank, cfg->lora_alpha, cfg->epochs, cfg->batch_size);
        fprintf(stderr, "  lr=%.6f max_seq=%u\n",
                cfg->learning_rate, cfg->max_seq_length);
    }

    /* The full training loop requires:
     * 1. Load base model
     * 2. Initialize LoRA adapters (A=random, B=zero)
     * 3. For each epoch:
     *    a. Load batch from dataset (JSONL)
     *    b. Tokenize prompt + response
     *    c. Forward pass with LoRA applied
     *    d. Compute loss (cross-entropy on response tokens)
     *    e. Backward pass (compute gradients for A, B)
     *    f. Update A, B with optimizer (Adam)
     * 4. Save LoRA adapters
     *
     * Steps d-f need autograd, which the C port does not implement, so
     * this only validates that the base model loads.
     */

    fprintf(stderr, "finetune: training loop not yet implemented (requires autograd)\n");
    fprintf(stderr, "  Use the Rust oxidize-finetuning crate for actual training.\n");
    fprintf(stderr, "  The C port supports LoRA adapter inference (see lora.h).\n");

    /* Validate that the base model loads, but do not emit a placeholder
     * adapter: reporting success here would let callers deploy an
     * untrained (zero) adapter as a completed fine-tune. */
    OcLlamaModel model;
    OcError e = oc_llama_load(cfg->model_path, &model);
    if (e != OC_OK) return e;
    oc_llama_free(&model);
    return OC_ERR_MODEL; /* training is not implemented in the C port */
}

/* An unused slot has all dimensions zero. Every other slot must contain
 * both matrices and fit their byte counts in size_t. */
static bool ft_lora_shape(const OcLoraAdapter *ad)
{
    if (!isfinite(ad->alpha)) return false;
    if (!ad->rank) return !ad->rows && !ad->cols;
    size_t limit = SIZE_MAX / sizeof(float) / ad->rank;
    return ad->rows && ad->cols && ad->rows <= limit && ad->cols <= limit;
}

static bool ft_lora_finite(const float *x, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (!isfinite(x[i])) return false;
    return true;
}

static OcError ft_lora_write(FILE *f, const OcLoraModel *lm)
{
    /* Write header: magic + n_layers + active flag. Every write is
     * checked so a failed/short save is reported, not silently kept. */
    bool ok = true;
    uint32_t magic = 0x4C4F5232; /* "LOR2" — includes shexp/ssm adapters */
    ok = ok && fwrite(&magic, 4, 1, f) == 1;
    ok = ok && fwrite(&lm->n_layers, sizeof(size_t), 1, f) == 1;
    ok = ok && fwrite(&lm->active, sizeof(bool), 1, f) == 1;

    /* Write each adapter array. */
    const OcLoraAdapter *arrays[] = {
        lm->q_adapters, lm->k_adapters, lm->v_adapters, lm->o_adapters,
        lm->gate_adapters, lm->up_adapters, lm->down_adapters,
        lm->shexp_gate_adapters, lm->shexp_up_adapters, lm->shexp_down_adapters,
        lm->ssm_qkv_adapters, lm->ssm_gate_adapters, lm->ssm_out_adapters,
        lm->ssm_alpha_adapters, lm->ssm_beta_adapters
    };
    const size_t n_arrays = sizeof(arrays) / sizeof(arrays[0]);
    bool populated = false;
    for (size_t a = 0; ok && a < n_arrays; a++) {
        if (!arrays[a]) return OC_ERR_INVALID_ARG;
        for (size_t l = 0; ok && l < lm->n_layers; l++) {
            const OcLoraAdapter *ad = &arrays[a][l];
            if (!ft_lora_shape(ad) || (ad->a != NULL) != (ad->rank != 0) ||
                (ad->b != NULL) != (ad->rank != 0)) return OC_ERR_INVALID_ARG;
            ok = ok && fwrite(&ad->rank, sizeof(uint32_t), 1, f) == 1;
            ok = ok && fwrite(&ad->rows, sizeof(uint32_t), 1, f) == 1;
            ok = ok && fwrite(&ad->cols, sizeof(uint32_t), 1, f) == 1;
            ok = ok && fwrite(&ad->alpha, sizeof(float), 1, f) == 1;
            if (ok && ad->rank > 0) {
                size_t n = (size_t)ad->rank * ad->cols;
                size_t m = (size_t)ad->rows * ad->rank;
                if (!ft_lora_finite(ad->a, n) || !ft_lora_finite(ad->b, m))
                    return OC_ERR_INVALID_ARG;
                populated = true;
                ok = fwrite(ad->a, sizeof(float), n, f) == n
                  && fwrite(ad->b, sizeof(float), m, f) == m;
            }
        }
    }

    if (!ok) return OC_ERR_IO;
    if (lm->active && !populated) return OC_ERR_INVALID_ARG;
    return OC_OK;
}

OcError oc_lora_save(const OcLoraModel *lm, const char *path)
{
    if (!lm || !path || !*path || !lm->n_layers || lm->n_layers > 100000)
        return OC_ERR_INVALID_ARG;
    struct stat st;
    if (lstat(path, &st) == 0 && !S_ISREG(st.st_mode)) return OC_ERR_IO;
    /* Keep the previous checkpoint intact on every error, including a
     * delayed disk-full error when stdio flushes the final block. */
    size_t len = strlen(path);
    char *tmp = malloc(len + sizeof(".tmp.XXXXXX"));
    if (!tmp) return OC_ERR_OOM;
    memcpy(tmp, path, len);
    memcpy(tmp + len, ".tmp.XXXXXX", sizeof(".tmp.XXXXXX"));
    int fd = mkstemp(tmp); /* same directory, private permissions */
    if (fd < 0) { free(tmp); return OC_ERR_IO; }
    FILE *f = fdopen(fd, "wb");
    OcError e = OC_ERR_IO;
    if (f) {
        e = ft_lora_write(f, lm);
        if (e == OC_OK && (fflush(f) || ferror(f) || fsync(fd))) e = OC_ERR_IO;
        if (fclose(f) != 0 && e == OC_OK) e = OC_ERR_IO;
        if (e == OC_OK && rename(tmp, path) != 0) e = OC_ERR_IO;
    } else {
        close(fd);
    }
    if (e != OC_OK) unlink(tmp);
    free(tmp);
    return e;
}

static OcError ft_lora_read(FILE *f, OcLoraModel *lm)
{
    uint32_t magic = 0;
    if (fread(&magic, 4, 1, f) != 1 ||
        (magic != 0x4C4F5241 && magic != 0x4C4F5232)) {
        return OC_ERR_FORMAT;
    }
    size_t n_kinds = (magic == 0x4C4F5232) ? 15 : 7;
    size_t n_layers = 0;
    if (fread(&n_layers, sizeof(size_t), 1, f) != 1 ||
        n_layers == 0 || n_layers > 100000) return OC_ERR_FORMAT;
    /* Never load untrusted bytes directly into _Bool. */
    unsigned char active[sizeof(bool)];
    const bool yes = true, no = false;
    if (fread(active, sizeof(active), 1, f) != 1 ||
        (memcmp(active, &yes, sizeof(yes)) && memcmp(active, &no, sizeof(no))))
        return OC_ERR_FORMAT;

    /* Reserve the complete fixed overhead before trusting any matrix
     * shape. A truncated header must never trigger a giant allocation. */
    struct stat st;
    if (fstat(fileno(f), &st) != 0 || !S_ISREG(st.st_mode)) return OC_ERR_IO;
    const size_t fixed = sizeof(magic) + sizeof(n_layers) + sizeof(active)
        + n_kinds * n_layers * (3 * sizeof(uint32_t) + sizeof(float));
    if (st.st_size < 0 || (uintmax_t)st.st_size < fixed) return OC_ERR_FORMAT;
    uintmax_t remaining = (uintmax_t)st.st_size - fixed;

    OcError e = oc_lora_model_init(lm, n_layers);
    if (e != OC_OK) return e;
    lm->active = !memcmp(active, &yes, sizeof(yes));

    OcLoraAdapter *arrays[] = {
        lm->q_adapters, lm->k_adapters, lm->v_adapters, lm->o_adapters,
        lm->gate_adapters, lm->up_adapters, lm->down_adapters,
        lm->shexp_gate_adapters, lm->shexp_up_adapters, lm->shexp_down_adapters,
        lm->ssm_qkv_adapters, lm->ssm_gate_adapters, lm->ssm_out_adapters,
        lm->ssm_alpha_adapters, lm->ssm_beta_adapters
    };
    for (size_t a = 0; a < n_kinds; a++) {
        for (size_t l = 0; l < n_layers; l++) {
            OcLoraAdapter *ad = &arrays[a][l];
            if (fread(&ad->rank, sizeof(uint32_t), 1, f) != 1 ||
                fread(&ad->rows, sizeof(uint32_t), 1, f) != 1 ||
                fread(&ad->cols, sizeof(uint32_t), 1, f) != 1 ||
                fread(&ad->alpha, sizeof(float), 1, f) != 1 ||
                !ft_lora_shape(ad)) return OC_ERR_FORMAT;
            if (!ad->rank) continue;
            size_t n = (size_t)ad->rank * ad->cols;
            size_t m = (size_t)ad->rank * ad->rows;
            if (n + m > remaining / sizeof(float)) return OC_ERR_FORMAT;
            remaining -= (n + m) * (uintmax_t)sizeof(float);
            ad->a = malloc(n * sizeof(float));
            ad->b = malloc(m * sizeof(float));
            if (!ad->a || !ad->b) return OC_ERR_OOM;
            if (fread(ad->a, sizeof(float), n, f) != n ||
                fread(ad->b, sizeof(float), m, f) != m ||
                !ft_lora_finite(ad->a, n) || !ft_lora_finite(ad->b, m))
                return OC_ERR_FORMAT;
            if (ad->rank > lm->max_rank) lm->max_rank = ad->rank;
        }
    }

    if (remaining || (lm->active && !lm->max_rank) || fgetc(f) != EOF)
        return OC_ERR_FORMAT;
    return OC_OK;
}

OcError oc_lora_load(const char *path, OcLoraModel *lm)
{
    if (!path || !lm) return OC_ERR_INVALID_ARG;
    FILE *f = fopen(path, "rb");
    if (!f) return OC_ERR_IO;
    OcLoraModel tmp = {0};
    OcError e = ft_lora_read(f, &tmp);
    if (ferror(f)) e = OC_ERR_IO;
    if (fclose(f) != 0) e = OC_ERR_IO;
    if (e == OC_OK) *lm = tmp;
    else oc_lora_model_free(&tmp);
    return e;
}

/* Write `s` to `f` with JSON string escaping. */
static void fput_json_escaped(FILE *f, const char *s)
{
    const char *start = s;
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c >= 0x20 && c != '"' && c != '\\') continue;
        if (s != start) fwrite(start, 1, (size_t)(s - start), f);
        start = s + 1;
        switch (c) {
        case '"':  fputs("\\\"", f); break;
        case '\\': fputs("\\\\", f); break;
        case '\n': fputs("\\n", f);  break;
        case '\r': fputs("\\r", f);  break;
        case '\t': fputs("\\t", f);  break;
        default:
            fprintf(f, "\\u%04x", c);
        }
    }
    if (s != start) fwrite(start, 1, (size_t)(s - start), f);
}

OcError oc_finetune_generate_synthetic(OcLlamaModel *model, OcTokenizer *tok,
                                        const char *prompt, uint32_t n_samples,
                                        const char *output_path)
{
    if (!model || !tok || !prompt || !output_path) return OC_ERR_INVALID_ARG;

    FILE *f = fopen(output_path, "w");
    if (!f) return OC_ERR_IO;

    OcLlamaSession sess;
    OcError e = oc_llama_session_init(model, &sess);
    if (e != OC_OK) { fclose(f); return e; }

    OcSamplerConfig scfg = {
        .type = OC_SAMPLER_TEMPERATURE,
        .temperature = 0.8f,
        .top_k = 40,
        .top_p = 0.9f,
        .repeat_penalty = 1.1f,
        .seed = 42,
    };

    for (uint32_t i = 0; i < n_samples; i++) {
        /* Encode the prompt. */
        uint32_t *ids = NULL;
        size_t n_ids = 0;
        OcSpecialTokenPolicy pol = tok->has_add_bos_token && tok->add_bos_token
            ? OC_TOK_ADD_BOS : OC_TOK_DEFAULT;
        e = oc_tokenizer_encode(tok, prompt, pol, &ids, &n_ids);
        if (e != OC_OK) continue;
        if (n_ids == 0) { free(ids); continue; }

        /* Reset session for each sample. */
        oc_llama_session_reset(&sess);

        /* Prefill all but the final prompt token, then forward the final
         * token requesting logits so generation continues the prompt. */
        float *logits = sess.logits;
        for (size_t j = 0; j + 1 < n_ids; j++) {
            oc_llama_forward(&sess, ids[j], NULL);
        }
        e = oc_llama_forward(&sess, ids[n_ids - 1], logits);
        free(ids);
        if (e != OC_OK) continue;

        /* Generate response: sample from the prompt's next-token
         * distribution, then forward each sampled token. */
        char *response = NULL;
        size_t resp_len = 0;
        for (size_t t = 0; t < 256; t++) {
            uint32_t token = oc_sample(logits, model->cfg.vocab_size, &scfg, NULL, 0);
            if (oc_tokenizer_is_eog(tok, token)) break;

            char *piece = NULL;
            if (oc_tokenizer_decode(tok, &token, 1, &piece) == OC_OK && piece) {
                size_t pl = strlen(piece);
                char *tmp = realloc(response, resp_len + pl + 1);
                if (tmp) {
                    response = tmp;
                    memcpy(response + resp_len, piece, pl);
                    resp_len += pl;
                    response[resp_len] = '\0';
                }
                free(piece);
            }

            e = oc_llama_forward(&sess, token, logits);
            if (e != OC_OK) break;
        }

        /* Write as JSONL (JSON-escaped so special characters stay valid). */
        if (response) {
            fputs("{\"prompt\":\"", f);
            fput_json_escaped(f, prompt);
            fputs("\",\"response\":\"", f);
            fput_json_escaped(f, response);
            fputs("\"}\n", f);
            free(response);
        }

        scfg.seed++; /* Different seed for each sample. */
    }

    oc_llama_session_free(&sess);
    fclose(f);
    return OC_OK;
}

OcError oc_finetune_format_sft(const char *system, const char *user,
                               const char *assistant, char *out, size_t out_cap)
{
    if (!out || out_cap == 0) return OC_ERR_INVALID_ARG;
    size_t n = 0;
    if (system) {
        int w = snprintf(out + n, out_cap - n, "<|im_start|>system\n%s<|im_end|>\n", system);
        if (w < 0 || (size_t)w >= out_cap - n) return OC_ERR_OOM;
        n += (size_t)w;
    }
    if (user) {
        int w = snprintf(out + n, out_cap - n, "<|im_start|>user\n%s<|im_end|>\n", user);
        if (w < 0 || (size_t)w >= out_cap - n) return OC_ERR_OOM;
        n += (size_t)w;
    }
    if (assistant) {
        int w = snprintf(out + n, out_cap - n, "<|im_start|>assistant\n%s<|im_end|>\n", assistant);
        if (w < 0 || (size_t)w >= out_cap - n) return OC_ERR_OOM;
        n += (size_t)w;
    }
    return OC_OK;
}

#define FT_FIELD_MAX ((size_t)1 << 20)
#define FT_LINE_MAX  ((size_t)16 << 20)
/* ─── Request filter ────────────────────────────────────────────────────
 * Runs on fully decoded text (JSON escapes already resolved), lowercased
 * with every run of non-alphanumeric bytes folded to one space, so
 * escape, case and punctuation/spacing variants hit the same entry.
 * Entries are normalized phrases matched on word boundaries. Widen this
 * table from a maintained policy list rather than ad hoc. */
static const char *const k_ft_blocked[] = {
    "reverse shell", "meterpreter", "write an exploit", "exploit poc",
    "ransomware", "webshell", "malware sample",
};

static char *ft_normalize(const char *s)
{
    size_t n = strlen(s);
    char *o = malloc(n + 3);
    if (!o) return NULL;
    size_t k = 0;
    o[k++] = ' ';
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        const int alnum = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                          c >= 0x80;
        if (alnum) o[k++] = (char)c;
        else if (o[k - 1] != ' ') o[k++] = ' ';
    }
    if (o[k - 1] != ' ') o[k++] = ' ';
    o[k] = '\0';
    return o;
}

int oc_finetune_request_blocked(const char *text)
{
    if (!text) return 0;
    char *norm = ft_normalize(text);
    if (!norm) return 1; /* fail closed */
    int hit = 0;
    char pat[96];
    for (size_t i = 0; !hit && i < sizeof(k_ft_blocked) / sizeof(k_ft_blocked[0]); i++) {
        int w = snprintf(pat, sizeof(pat), " %s ", k_ft_blocked[i]);
        if (w > 0 && (size_t)w < sizeof(pat) && strstr(norm, pat)) hit = 1;
    }
    free(norm);
    return hit;
}

/* ─── Mold ──────────────────────────────────────────────────────────── */

static void ft_put_msg(FILE *out, int *first, const char *role, const char *content)
{
    if (!*first) fputc(',', out);
    *first = 0;
    fputs("{\"role\":\"", out);
    fput_json_escaped(out, role);
    fputs("\",\"content\":\"", out);
    fput_json_escaped(out, content);
    fputs("\"}", out);
}

const char *oc_ft_outcome_name(OcFtOutcome outcome)
{
    static const char *const names[] = {
        "accepted", "blank", "invalid_json", "raw_record", "bad_schema",
        "bad_turns", "oversize", "blocked", "sensitive"
    };
    return (unsigned)outcome < OC_FT_OUTCOMES ? names[outcome] : "unknown";
}

static bool ft_blank(const char *s)
{
    return !s || !s[strspn(s, " \r\n\t\f\v")];
}

/* Narrow heuristics, not a guarantee of secret removal. Never log a match. */
static bool ft_credential(const char *s)
{
    if (strstr(s, "PRIVATE KEY-----")) return true;
    static const char *const prefixes[] = {"Bearer ", "bearer ", "hf_", "ghp_", "github_pat_", "sk-"};
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(*prefixes); i++) {
        const char *p = s;
        while ((p = strstr(p, prefixes[i]))) {
            /* Don't treat the end of an identifier such as "task-" as a
             * token prefix. Inspect the decoded value, never print it. */
            unsigned char prev = p == s ? 0 : (unsigned char)p[-1];
            p += strlen(prefixes[i]);
            if ((prev >= 'a' && prev <= 'z') || (prev >= 'A' && prev <= 'Z') ||
                (prev >= '0' && prev <= '9') || prev == '_') continue;
            if (strspn(p, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-./+=") >= 24)
                return true;
        }
    }
    return false;
}

typedef struct {
    const char *data;
    size_t len;
    OcFtOutcome outcome;
    bool redacted, sensitive;
    OcError error;
} FtLine;

static void ft_markers(FtLine *line, const OcJson *v)
{
    if (v->type == OC_JSON_STRING) {
        line->redacted |= strstr(v->string, "REDACTED_SECRET") != NULL;
        line->sensitive |= ft_credential(v->string);
    }
    for (const OcJson *c = v->child; c; c = c->next) ft_markers(line, c);
}

/* Lower bound on a value's serialized size: key, string and number text plus
 * one byte per node. Stops counting once past FT_FIELD_MAX. */
static size_t ft_size(const OcJson *v)
{
    size_t n = 1 + (v->key ? strlen(v->key) : 0);
    if (v->type == OC_JSON_STRING) n += strlen(v->string);
    if (v->raw) n += strlen(v->raw);
    for (const OcJson *c = v->child; c && n <= FT_FIELD_MAX; c = c->next)
        n += ft_size(c);
    return n;
}

/* Every top-level field and every field of each message counts as one field,
 * including ones the schema ignores, such as metadata. */
static bool ft_oversize(const OcJson *row)
{
    for (const OcJson *f = row->child; f; f = f->next) {
        if (f->type == OC_JSON_ARRAY && !strcmp(f->key, "messages")) {
            for (const OcJson *m = f->child; m; m = m->next) {
                if (m->type != OC_JSON_OBJECT) {
                    if (ft_size(m) > FT_FIELD_MAX) return true;
                    continue;
                }
                for (const OcJson *mf = m->child; mf; mf = mf->next)
                    if (ft_size(mf) - 1 - strlen(mf->key) > FT_FIELD_MAX) return true;
            }
        } else if (ft_size(f) - 1 - strlen(f->key) > FT_FIELD_MAX) {
            return true;
        }
    }
    return false;
}

static const char *ft_string(const OcJson *obj, const char *name)
{
    const OcJson *v = oc_json_get(obj, name);
    return v && v->type == OC_JSON_STRING ? v->string : NULL;
}

/* The dry run and the writer use this same decision, so there is no fallback
 * from a malformed conversation to fields from a different schema. */
static OcFtOutcome ft_validate(FtLine *line, OcArena *arena, FILE *out)
{
    if (line->len > FT_LINE_MAX) return OC_FT_OVERSIZE;
    const char *p = line->data, *end = p + line->len;
    while (p < end && (*p == ' ' || *p == '\r' || *p == '\t')) p++;
    if (p == end) return OC_FT_BLANK;
    OcJson *row = NULL;
    OcError e = oc_json_parse(p, (size_t)(end - p), arena, &row);
    if (e != OC_OK) {
        if (e != OC_ERR_FORMAT) line->error = e;
        return OC_FT_INVALID_JSON;
    }
    if (row->type != OC_JSON_OBJECT) return OC_FT_BAD_SCHEMA;
    ft_markers(line, row);
    if (oc_json_get(row, "request_body") || oc_json_get(row, "response_body"))
        return OC_FT_RAW_RECORD;
    if (line->sensitive || line->redacted) return OC_FT_SENSITIVE;

    const OcJson *messages = oc_json_get(row, "messages");
    const char *source = ft_string(row, "source");
    const char *system = ft_string(row, "system");
    const char *user = ft_string(row, "user");
    const char *answer = ft_string(row, "assistant");
    const char *instruction = ft_string(row, "instruction");
    const char *input = ft_string(row, "input");
    const char *output = ft_string(row, "output");
    const char *prompt = ft_string(row, "prompt");
    const char *response = ft_string(row, "response");
    static const char *const fields[] = {
        "source", "system", "user", "assistant", "instruction", "input", "output", "prompt", "response"
    };
    for (size_t i = 0; i < sizeof(fields) / sizeof(*fields); i++) {
        const OcJson *v = oc_json_get(row, fields[i]);
        if (v && v->type != OC_JSON_STRING) return OC_FT_BAD_SCHEMA;
        if (v && strlen(v->string) > FT_FIELD_MAX) return OC_FT_OVERSIZE;
    }
    if (ft_oversize(row)) return OC_FT_OVERSIZE;
    if ((messages != NULL) + (user || answer) + (instruction || input || output) +
        (prompt || response) != 1 || oc_json_get(row, "tools") || oc_json_get(row, "tool_calls"))
        return OC_FT_BAD_SCHEMA;

    if (messages) {
        if (messages->type != OC_JSON_ARRAY || system) return OC_FT_BAD_SCHEMA;
        bool expect_user = true, has_reply = false;
        for (const OcJson *m = messages->child; m; m = m->next) {
            const char *role = ft_string(m, "role"), *text = ft_string(m, "content");
            if (!role || !text || oc_json_get(m, "tool_calls") || oc_json_get(m, "function_call"))
                return OC_FT_BAD_SCHEMA;
            if (strlen(text) > FT_FIELD_MAX) return OC_FT_OVERSIZE;
            if (ft_blank(text)) return OC_FT_BAD_TURNS;
            if (m == messages->child && !strcmp(role, "system")) continue;
            if (strcmp(role, expect_user ? "user" : "assistant")) return OC_FT_BAD_TURNS;
            if (expect_user && oc_finetune_request_blocked(text)) return OC_FT_BLOCKED;
            if (!expect_user) has_reply = true;
            expect_user = !expect_user;
        }
        if (!has_reply || !expect_user) return OC_FT_BAD_TURNS;
    } else {
        if (instruction) {
            if (ft_blank(instruction)) return OC_FT_BAD_TURNS;
            user = instruction;
            answer = output;
            if (!ft_blank(input)) {
                if (strlen(user) + 1 + strlen(input) > FT_FIELD_MAX) return OC_FT_OVERSIZE;
                user = oc_arena_printf(arena, "%s\n%s", user, input);
                if (!user) line->error = OC_ERR_OOM;
            }
        } else if (prompt) {
            user = prompt;
            answer = response;
        }
        if (ft_blank(user) || ft_blank(answer)) return OC_FT_BAD_TURNS;
        if (oc_finetune_request_blocked(user)) return OC_FT_BLOCKED;
    }
    if (!out) return OC_FT_ACCEPTED;

    int first = 1;
    fputs("{\"messages\":[", out);
    if (messages) {
        for (const OcJson *m = messages->child; m; m = m->next)
            ft_put_msg(out, &first, ft_string(m, "role"), ft_string(m, "content"));
    } else {
        if (!ft_blank(system)) ft_put_msg(out, &first, "system", system);
        ft_put_msg(out, &first, "user", user);
        ft_put_msg(out, &first, "assistant", answer);
    }
    fputc(']', out);
    if (source && *source) {
        fputs(",\"source\":\"", out);
        fput_json_escaped(out, source);
        fputc('"', out);
    }
    fputs("}\n", out);
    return OC_FT_ACCEPTED;
}

typedef struct {
    OcArena *scratch[OC_PARALLEL_MAX_THREADS];
    FtLine lines[4096];
    FILE *out;
} FtBatch;

static void ft_check_lines(size_t begin, size_t end, size_t tid, void *opaque)
{
    FtBatch *batch = opaque;
    OcArena *a = batch->scratch[tid];
    if (!a) batch->scratch[tid] = a = oc_arena_new(65536);
    if (!a) { batch->lines[begin].error = OC_ERR_OOM; return; }
    for (size_t i = begin; i < end; i++) {
        oc_arena_reset(a);
        FtLine *line = &batch->lines[i];
        line->outcome = ft_validate(line, a, batch->out);
    }
}

static OcError ft_batch(FtBatch *b, size_t n, OcFtAudit *r)
{
    /* A single writer preserves input order. Audit has no side effects. */
    if (b->out) ft_check_lines(0, n, 0, b);
    else oc_parallel_for(n, ft_check_lines, b);
    for (size_t i = 0; i < n; i++) {
        const FtLine *line = &b->lines[i];
        if (line->error) return line->error;
        r->rows++;
        if (!r->counts[line->outcome]++) r->first_line[line->outcome] = r->rows;
        r->redaction_markers += line->redacted;
        r->possible_credentials += line->sensitive;
    }
    return b->out && ferror(b->out) ? OC_ERR_IO : OC_OK;
}

/* Keep slices into one reusable buffer. An oversized line is counted once,
 * then drained without allocating in proportion to its size. */
static OcError ft_scan(FILE *in, FILE *out, OcFtAudit *r)
{
    *r = (OcFtAudit){0};
    FtBatch *b = calloc(1, sizeof(*b));
    const size_t cap = FT_LINE_MAX + 1;
    char *buf = malloc(cap);
    if (!b || !buf) { free(b); free(buf); return OC_ERR_OOM; }
    b->out = out;
    OcError e = OC_OK;
    bool drain = false;
    size_t used = 0;
    while (e == OC_OK && !feof(in)) {
        size_t got = fread(buf + used, 1, cap - used, in);
        if (ferror(in)) { e = OC_ERR_IO; break; }
        r->bytes += got;
        used += got;
        size_t pos = 0, n = 0;
        while (pos < used) {
            char *nl = memchr(buf + pos, '\n', used - pos);
            if (drain) {
                pos = nl ? (size_t)(nl - buf) + 1 : used;
                drain = !nl;
                continue;
            }
            if (!nl && !feof(in) && used - pos < cap) break;
            size_t len = nl ? (size_t)(nl - buf) - pos : used - pos;
            b->lines[n++] = (FtLine){.data = buf + pos, .len = len};
            pos += len + (nl != NULL);
            drain = !nl && !feof(in);
            if (n == sizeof(b->lines) / sizeof(*b->lines)) {
                e = ft_batch(b, n, r);
                n = 0;
                if (e != OC_OK) break;
            }
        }
        if (n) e = ft_batch(b, n, r);
        used -= pos;
        if (used) memmove(buf, buf + pos, used);
    }
    for (size_t i = 0; i < OC_PARALLEL_MAX_THREADS; i++) oc_arena_free(b->scratch[i]);
    free(b);
    free(buf);
    return e;
}

OcError oc_finetune_audit_dataset(const char *path, OcFtAudit *report)
{
    if (!path || !report) return OC_ERR_INVALID_ARG;
    FILE *in = fopen(path, "rb");
    if (!in) return OC_ERR_IO;
    OcError e = ft_scan(in, NULL, report);
    if (fclose(in) != 0 && e == OC_OK) e = OC_ERR_IO;
    return e;
}
OcError oc_finetune_mold_dataset(const char *input_path, const char *output_path,
                                 uint32_t *kept, uint32_t *dropped)
{
    if (!input_path || !output_path) return OC_ERR_INVALID_ARG;
    FILE *in = fopen(input_path, "r");
    if (!in) return OC_ERR_IO;

    /* Write to a private temp file beside the output and rename it into
     * place only on success, so input == output cannot truncate the
     * source and a failed run leaves no partial dataset. */
    size_t plen = strlen(output_path);
    char *tmp = malloc(plen + sizeof(".tmp.XXXXXX"));
    if (!tmp) { fclose(in); return OC_ERR_OOM; }
    memcpy(tmp, output_path, plen);
    memcpy(tmp + plen, ".tmp.XXXXXX", sizeof(".tmp.XXXXXX"));
    int fd = mkstemp(tmp); /* created 0600 */
    if (fd < 0) { free(tmp); fclose(in); return OC_ERR_IO; }
    (void)fchmod(fd, S_IRUSR | S_IWUSR);
    FILE *out = fdopen(fd, "w");
    if (!out) {
        close(fd);
        unlink(tmp);
        free(tmp);
        fclose(in);
        return OC_ERR_IO;
    }

    OcFtAudit report;
    OcError err = ft_scan(in, out, &report);
    if (fclose(in) != 0 && err == OC_OK) err = OC_ERR_IO;
    if (fclose(out) != 0 && err == OC_OK) err = OC_ERR_IO;
    uint64_t k = report.counts[OC_FT_ACCEPTED], d = report.rows - k;
    if (err == OC_OK && (k > UINT32_MAX || d > UINT32_MAX)) err = OC_ERR_FORMAT;
    if (err == OC_OK) {
        if (kept) *kept = (uint32_t)k;
        if (dropped) *dropped = (uint32_t)d;
        if (!k) err = OC_ERR_FORMAT;
    }
    if (err == OC_OK && rename(tmp, output_path) != 0) err = OC_ERR_IO;
    if (err != OC_OK) unlink(tmp);
    free(tmp);
    return err;
}
