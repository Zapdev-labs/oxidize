#!/usr/bin/env python3
"""Single-stream CUDA smoke and cold-context timing for ExLlamaV3 v1.7.5."""

import argparse
import json
import re
from pathlib import Path

from exllamav3 import Cache, CacheLayer_quant, Config, Generator, Job, Model, Tokenizer
import torch


def run(generator, ids, tokens, progress=False):
    job = Job(input_ids=ids, max_new_tokens=tokens)
    generator.enqueue(job)
    next_progress = 65536
    while generator.num_remaining_jobs():
        for result in generator.iterate():
            if result["stage"] == "streaming" and result["eos"]:
                return result
            if progress and result["stage"] == "prefill":
                done = result["curr_progress"]
                if done >= next_progress:
                    print(f"Prefilled {done:,}/{result['max_progress']:,} tokens", flush=True)
                    next_progress = ((done // 65536) + 1) * 65536
    raise RuntimeError("generation ended without a final result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--prompt-tokens", type=int, default=8192)
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--mtp-tokens", type=int, choices=(0, 1, 2, 3), default=0)
    parser.add_argument("--warm-jit", action="store_true",
                        help="exercise the benchmark shapes on a different, uncached prompt first")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--corpus", type=Path,
                        help="optional input corpus; required for tests beyond 8192 tokens")
    parser.add_argument("--needle", action="store_true",
                        help="insert and verify an exact retrieval phrase at half context")
    args = parser.parse_args()
    if args.prompt_tokens > 8192 and not args.corpus:
        parser.error("provide a real corpus for prompts beyond 8192 tokens")
    if args.prompt_tokens < 32 or args.decode_tokens < 2:
        parser.error("need at least 32 prompt tokens and two decode tokens")
    config = Config.from_directory(str(args.model_dir))
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    cache_tokens = ((args.prompt_tokens + args.decode_tokens + 511) // 256) * 256
    draft = Model.from_config(config, component="mtp") if args.mtp_tokens else None
    cache_args = dict(max_num_tokens=cache_tokens, layer_type=CacheLayer_quant,
                      k_bits=4, v_bits=4, max_batch_size=1, max_history=args.mtp_tokens)
    cache = Cache(model, **cache_args)
    draft_cache = Cache(draft, **cache_args) if draft else None
    print("Loading model on CUDA", flush=True)
    model.load(progressbar=True, device="cuda:0")
    if draft:
        draft.load(progressbar=True, device="cuda:0")
    generator = Generator(model=model, cache=cache, tokenizer=tokenizer, max_batch_size=1,
                          draft_model=draft, draft_cache=draft_cache,
                          num_draft_tokens=args.mtp_tokens or None)
    smoke = run(generator, tokenizer.encode("The capital city of France is", add_bos=True), 16)
    text = smoke["full_completion"]
    if not re.search(r"\bParis\b", text, flags=re.IGNORECASE):
        raise RuntimeError(f"known-answer smoke test failed: {text!r}")
    if args.corpus:
        corpus = args.corpus.read_text(encoding="utf-8")
    else:
        corpus = "".join(f"Entry {j}: The station recorded temperature, wind and cloud cover. "
                         "A second observer compared these readings with the previous day.\n"
                         for j in range(args.prompt_tokens // 12 + 1))
    ids = tokenizer.encode(corpus, add_bos=True)[:, :args.prompt_tokens]
    if ids.shape[-1] != args.prompt_tokens:
        raise RuntimeError("tokenized corpus is shorter than the requested prompt")
    phrase = "FROSTGLASS-72853"
    if args.needle:
        sentence = tokenizer.encode(f"\nThe observatory's archive phrase is {phrase}.\n")
        qna = tokenizer.encode(
            "\nQuestion: What was the observatory's archive phrase? "
            "Give the phrase exactly, with all letters and digits.\nAnswer:"
        )
        middle = args.prompt_tokens // 2
        end = args.prompt_tokens - sentence.shape[-1] - qna.shape[-1]
        if end <= middle or args.warm_jit:
            parser.error("the retrieval test needs room for a midpoint needle and doesn't allow --warm-jit")
        ids = torch.cat((ids[:, :middle], sentence, ids[:, middle:end], qna), dim=1)
    if args.warm_jit:
        prefix = tokenizer.encode(
            "These notes concern an entirely separate astronomy log with no connection to "
            "the evaluation prompt.\n" * 80, add_bos=True
        )
        warm_ids = torch.cat((prefix, ids), dim=1)[:, :args.prompt_tokens]
        print("Warming CUDA at the benchmark shape with a distinct prefix", flush=True)
        run(generator, warm_ids, args.decode_tokens)
    print(f"Measuring {args.prompt_tokens} uncached input tokens", flush=True)
    result = run(generator, ids, args.decode_tokens, progress=True)
    generated = result["new_tokens"]
    cached = result["cached_tokens"]
    if cached or result["prompt_tokens"] != args.prompt_tokens or generated != args.decode_tokens:
        raise RuntimeError(f"invalid benchmark counters: {cached=}, {generated=}, "
                           f"prompt={result['prompt_tokens']}")
    stats = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "engine": "ExLlamaV3 v1.7.5",
        "smoke_completion": text,
        "prompt_tokens": args.prompt_tokens,
        "cached_tokens": cached,
        "generated_tokens": generated,
        "cache_bits": 4,
        "mtp": bool(draft),
        "mtp_tokens": args.mtp_tokens,
        "warm_jit": args.warm_jit,
        "ttft_s": result["time_prefill"],
        "cold_prompt_tokens_per_second_including_first_token": args.prompt_tokens / result["time_prefill"],
        "decode_tokens_per_second_after_first": (generated - 1) / result["time_generate"],
    }
    if draft:
        stats["accepted_draft_tokens"] = result.get("accepted_draft_tokens")
        stats["rejected_draft_tokens"] = result.get("rejected_draft_tokens")
    if args.needle:
        stats["retrieval_phrase_found"] = phrase in result["full_completion"]
    report = json.dumps(stats, indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
