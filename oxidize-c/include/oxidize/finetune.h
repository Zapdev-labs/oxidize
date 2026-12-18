/*
 * finetune.h — LoRA/SFT finetuning utility stubs.
 *
 * Provides the API surface for fine-tuning models with LoRA adapters.
 * The training loop needs gradient computation, which the C port does not
 * implement. For every strategy except OC_FT_DISTILL, oc_finetune_run
 * returns OC_ERR_INVALID_ARG without a dataset or model path, the loader's
 * error if the base model fails to load, and OC_ERR_MODEL after a
 * successful load. Saving/loading LoRA adapters, synthetic data
 * generation, and dataset molding work.
 *
 * Port of oxidize-finetuning/ Rust crate.
 */
#ifndef OXIDIZE_FINETUNE_H
#define OXIDIZE_FINETUNE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "oxidize/error.h"
#include "oxidize/llama.h"
#include "oxidize/lora.h"
#include "oxidize/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    OC_FT_SFT       = 0,  /* supervised fine-tuning                  */
    OC_FT_SELF_TRAIN = 1, /* self-training with synthetic data         */
    OC_FT_DPO       = 2,  /* direct preference optimization (stub)    */
    OC_FT_PPO       = 3,  /* proximal policy optimization (stub)      */
    OC_FT_DISTILL   = 4,  /* mold teacher traces into student JSONL   */
} OcFtStrategy;

typedef struct OcFtConfig {
    OcFtStrategy strategy;
    const char *model_path;       /* base model GGUF path              */
    const char *dataset_path;     /* JSONL training data                */
    const char *output_dir;       /* output directory for adapters       */
    const char *resume_from;      /* checkpoint to resume from           */
    uint32_t    lora_rank;        /* LoRA rank (default 8)               */
    uint32_t    lora_alpha;       /* LoRA alpha (default 16)             */
    uint32_t    epochs;           /* number of training epochs            */
    uint32_t    batch_size;       /* batch size                            */
    float       learning_rate;   /* learning rate                         */
    float       warmup_ratio;     /* warmup fraction of total steps        */
    float       weight_decay;    /* weight decay                          */
    uint32_t    max_seq_length;   /* maximum sequence length               */
    bool        verbose;
} OcFtConfig;

OcError oc_finetune_run(const OcFtConfig *cfg);

/* Atomically replace a regular file with a private checkpoint. */
OcError oc_lora_save(const OcLoraModel *lm, const char *path);

/* Pass an empty destination. Only successful loads publish a model. */
OcError oc_lora_load(const char *path, OcLoraModel *lm);

/* Generate synthetic training data from the model (for self-training). */
OcError oc_finetune_generate_synthetic(OcLlamaModel *model, OcTokenizer *tok,
                                        const char *prompt, uint32_t n_samples,
                                        const char *output_path);

/* Format a conversation as SFT input (prompt + response pairs). */
OcError oc_finetune_format_sft(const char *system, const char *user,
                               const char *assistant, char *out, size_t out_cap);

/* Each physical JSONL line gets exactly one outcome. Counts and line numbers
 * never contain sample text. Markers are only counted for lines that parse
 * as JSON objects, so they can overlap with ACCEPTED, RAW_RECORD,
 * BAD_SCHEMA, BAD_TURNS, OVERSIZE (per-field), BLOCKED or SENSITIVE, but
 * never with BLANK, INVALID_JSON, a non-object row or an oversize line. */
typedef enum {
    OC_FT_ACCEPTED, OC_FT_BLANK, OC_FT_INVALID_JSON, OC_FT_RAW_RECORD,
    OC_FT_BAD_SCHEMA, OC_FT_BAD_TURNS, OC_FT_OVERSIZE, OC_FT_BLOCKED,
    OC_FT_SENSITIVE, OC_FT_OUTCOMES
} OcFtOutcome;

typedef struct {
    uint64_t bytes, rows, counts[OC_FT_OUTCOMES], first_line[OC_FT_OUTCOMES];
    uint64_t redaction_markers, possible_credentials;
} OcFtAudit;

const char *oc_ft_outcome_name(OcFtOutcome outcome);

/* Scan without creating any files or loading model weights. OC_OK means the
 * scan finished. Check counts[OC_FT_ACCEPTED] against rows before use.
 * Uses the configured oc_parallel worker pool. */
OcError oc_finetune_audit_dataset(const char *path, OcFtAudit *report);

/* Rewrite validated messages, flat user/assistant, prompt/response or
 * Alpaca rows into messages JSONL. Same validation rules as audit. Each
 * top-level field and each field of a message, including unknown ones such
 * as metadata, is limited to 1 MiB, each physical line to 16 MiB. Writes a private
 * temp file and atomically replaces output_path only on nonempty success.
 * Returns OC_ERR_FORMAT if nothing survived, OC_ERR_IO on read/write errors.
 * kept/dropped may be NULL; counts are also returned on an empty result. */
OcError oc_finetune_mold_dataset(const char *input_path, const char *output_path,
                                 uint32_t *kept, uint32_t *dropped);

/* Nonzero when decoded `text` matches the mold step's blocked-request
 * table (case, punctuation and whitespace are normalized first). */
int oc_finetune_request_blocked(const char *text);

const char *oc_ft_strategy_name(OcFtStrategy s);

#ifdef __cplusplus
}
#endif

#endif /* OXIDIZE_FINETUNE_H */
