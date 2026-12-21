#!/usr/bin/env python3
"""Write the mixed NemoChonk Hugging Face model card after the CUDA smoke test."""

import json
from pathlib import Path
import sys


def main():
    directory = Path(sys.argv[1])
    report = json.loads((directory / "benchmark-a40.json").read_text(encoding="utf-8"))
    provenance = json.loads((directory / "oxidize_derisked_provenance.json").read_text(encoding="utf-8"))
    if (len(provenance["replaced_matrices"]) != 68 or report["cached_tokens"] != 0
            or "paris" not in report["smoke_completion"].lower()):
        raise ValueError("expected a validated mixed Derisked export")
    native = provenance["native_revision"]
    stock = provenance["stock_exl3_revision"]
    card = f"""---
base_model: Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked
base_model_relation: quantized
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
pipeline_tag: text-generation
tags:
- exl3
- nemochonk
- mixture-of-experts
---

# NemoChonk Nano 95B A7B Preview Derisked — mixed EXL3

This release preserves all 68 edited matrices from the
[Blackfrost Research Derisked checkpoint](https://huggingface.co/Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked/tree/{native})
at their source effective weight precision. For unchanged matrices it reuses
[turboderp's stock 3.12-bpw EXL3 encoding](https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3/tree/{stock}).
The edited projections are kept as BF16 or native-grid MXFP8 on disk and loaded
through ExLlamaV3's FP16 path. This is **not** a fresh 3.12-bpw calibration of
the Derisked checkpoint, and the final file size includes the higher-precision
overrides. The stock EXL3 MTP and vision tensors remain present.

## Run

Use [ExLlamaV3 v1.7.5](https://github.com/turboderp-org/exllamav3/releases/tag/v1.7.5)
or a compatible newer build with NemoChonk support. The v1.7.5 smoke test used
`tokenizers==0.23.3`; the unmodified v1.7.5 code did not load with 1.0.0.
Download the whole repo,
including the index, tokenizer, configuration, and all SafeTensors shards, and
point ExLlamaV3 at that directory.

## Validation

Text generation passed a short known-answer smoke test on **{report['gpu']}**.
In a single-stream test, ExLlamaV3 processed **{report['prompt_tokens']:,}** cold
prompt tokens (zero cache hits) and generated **{report['generated_tokens']}**
tokens with {report['cache_bits']}-bit KV and MTP disabled. This cold-shape run
may include initial CUDA kernel compilation. Effective prefill including time to
the first output token was
**{report['cold_prompt_tokens_per_second_including_first_token']:.1f} tok/s**;
decode after the first token was
**{report['decode_tokens_per_second_after_first']:.1f} tok/s**.

This is one smoke benchmark, not a performance guarantee or quality evaluation.
Full-context retrieval, vision inference, MTP acceptance and throughput against
vLLM, SGLang, or Oxidize C were not verified. Higher-precision GDP output
projections may disable the fused EXL3 kernel in some blocks.

## Attribution

Mistral released the base model under the Mistral 5 Ecosystem Open-Weight License.
Blackfrost Research released the Derisked checkpoint, and turboderp produced the
stock EXL3 encoding. See [LICENSE.md](LICENSE.md) for the original notice and
terms and [oxidize_derisked_provenance.json](oxidize_derisked_provenance.json) for
the exact revisions and edited tensor names.
"""
    (directory / "README.md").write_text(card, encoding="utf-8")


if __name__ == "__main__":
    main()
