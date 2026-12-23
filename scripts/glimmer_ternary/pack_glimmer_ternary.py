"""Pack a Muse Glimmer 1.5 30B-family BF16/Q8_0 GGUF into glimmer-ternary-v2.

Target: the 6.9 GB ternary layout of LoyalAI/Loyal-Puli-30B (rotated-basis
ternary MLP/attention projections, 4/8-bit KV, 4-bit head, 3-bit embedding).

Usage:
    python pack_glimmer_ternary.py \
        --gguf Auren-Flash-Q8_0.gguf \
        --meta-dir <Auren-Flash HF folder: config.json/tokenizer/chat_template> \
        --out /path/to/Auren-Flash-Ternary [--iters 4] [--protect-v puli|all|none]

The output directory loads with Puli's codec.py / chat.py / puli_mlx.py and
with this directory's eval_ppl.py.  Only text weights are packed; the vision
tower is not included (same as Puli).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import format as G  # noqa: E402
from gguf_io import Gguf  # noqa: E402

LAYERS = 52
EMBD = 6656
VOCAB = 202048
HEAD_DIM = 128
N_HEADS = 32
N_KV = 2
FF = 19968
PROTECTED_V_PULI = [20, 21, 22, 24, 25, 28, 29, 30, 31, 32, 44, 45, 46, 47, 48, 49, 50, 51]

# (Puli-relative name, GGUF suffix, kind)
MATRICES = [
    ("self_attn.q_proj", "attn_q", "ternary"),
    ("self_attn.o_proj", "attn_output", "ternary"),
    ("self_attn.gate_proj", "attn_gate", "ternary"),
    ("mlp.gate_proj", "ffn_gate", "ternary"),
    ("mlp.up_proj", "ffn_up", "ternary"),
    ("mlp.down_proj", "ffn_down", "ternary"),
    ("self_attn.k_proj", "attn_k", "aff4"),
    ("self_attn.v_proj", "attn_v", "vproj"),
]
# (Puli-relative norm name, GGUF suffix); GGUF stores 1+w, pack stores w (centered)
NORMS = [
    ("input_layernorm", "attn_norm"),
    ("post_attention_layernorm", "post_attention_norm"),
    ("pre_feedforward_layernorm", "ffn_norm"),
    ("post_feedforward_layernorm", "post_ffw_norm"),
]
NORM_KEYS = ("input_layernorm", "post_attention_layernorm",
             "pre_feedforward_layernorm", "post_feedforward_layernorm")

GGUF_TO_NORM = {"attn_norm": "input_layernorm",
                "post_attention_norm": "post_attention_layernorm",
                "ffn_norm": "pre_feedforward_layernorm",
                "post_ffw_norm": "post_feedforward_layernorm"}


def torch_tensor(g: Gguf, name: str) -> torch.Tensor:
    arr = g.tensor(name)
    return torch.from_numpy(arr)  # float32, shape [out, in]


def save_st(path: Path, tensors: dict):
    for k, v in tensors.items():
        tensors[k] = v.contiguous()
    save_file(tensors, str(path), metadata={"format": "pt"})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True, type=Path)
    ap.add_argument("--meta-dir", required=True, type=Path,
                    help="Auren-Flash HF dir holding config/tokenizer/chat_template")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--protect-v", choices=["puli", "all", "none"], default="puli")
    ap.add_argument("--norms-file", type=Path, default=None,
                    help="torch .pt from fetch_norms.py (exact BF16 centered norms)")
    ap.add_argument("--act-stats", type=Path, default=None,
                    help="torch .pt from collect_act_stats.py (AWQ-style d scaling)")
    ap.add_argument("--awq-clip", type=float, default=4.0,
                    help="clamp on AWQ d magnitude relative to median")
    ap.add_argument("--layers", type=int, default=LAYERS)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    if args.protect_v == "puli":
        protect = set(PROTECTED_V_PULI)
    elif args.protect_v == "all":
        protect = set(range(args.layers))
    else:
        protect = set()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    scales: dict[str, torch.Tensor] = {}
    exact_norms = torch.load(args.norms_file) if args.norms_file else None
    act_stats = torch.load(args.act_stats) if args.act_stats else None

    def make_d_for(kfull: str, W: torch.Tensor):
        d = G.make_d(W.shape[1], kfull)
        if act_stats is not None and kfull in act_stats:
            act = act_stats[kfull].float().clamp(min=1e-6)
            col = W.float().square().sum(0).sqrt().clamp(min=1e-8)
            mag = (col / act).sqrt()
            mag = mag / mag.median()
            mag = mag.clamp(1.0 / args.awq_clip, args.awq_clip)
            d = d * mag
        return d
    t_start = time.time()
    with Gguf(args.gguf) as g:
        print(f"gguf tensors: {len(g.tensors)}", flush=True)

        # ── embedding (3-bit affine) ─────────────────────────────────
        W = torch_tensor(g, "token_embd.weight")
        assert tuple(W.shape) == (VOCAB, EMBD), W.shape
        name = "model.language_model.embed_tokens.weight"
        d = G.make_d(EMBD, name)
        enc = G.encode_affine(W, d, bits=3)
        save_st(out / "embedding.st", {
            name + ".q": enc["q"], name + ".s": enc["s"], name + ".d": d.to(torch.float16),
        })
        print(f"embedding {tuple(enc['q'].shape)} {enc['q'].nbytes / 1e6:.1f}MB", flush=True)

        # ── head (4-bit affine) + final norm ─────────────────────────
        Wh = torch_tensor(g, "output.weight")
        assert tuple(Wh.shape) == (VOCAB, EMBD), Wh.shape
        hname = "lm_head.weight"
        dh = G.make_d(EMBD, hname)
        enh = G.encode_affine(Wh, dh, bits=4)
        if exact_norms is not None:
            fin = exact_norms["model.language_model.norm.weight"].to(torch.bfloat16)
        else:
            fin = torch_tensor(g, "output_norm.weight").to(torch.bfloat16)
        save_st(out / "head.st", {
            "model.language_model.norm.weight": fin,
            hname + ".q": enh["q"], hname + ".s": enh["s"], hname + ".d": dh.to(torch.float16),
        })
        print(f"head {tuple(enh['q'].shape)} {enh['q'].nbytes / 1e6:.1f}MB", flush=True)

        # ── layers ───────────────────────────────────────────────────
        tern_values = 0
        for i in range(args.layers):
            t0 = time.time()
            layer_t = {}
            pfx = f"blk.{i}."
            for nname, gguf_suf in NORMS:
                key = f"{i}.{nname}.weight"
                if exact_norms is not None:
                    wn = exact_norms[key].to(torch.bfloat16)
                else:
                    # GGUF stores (1 + centered_param); pack stores centered_param.
                    wn = (torch_tensor(g, pfx + gguf_suf + ".weight") - 1.0).to(torch.bfloat16)
                scales[key] = wn
            for base, gguf_suf, kind in MATRICES:
                kfull = f"{i}.{base}.weight"
                wname = pfx + gguf_suf + ".weight"
                W = torch_tensor(g, wname)
                # llama.cpp stores q/k rows in interleaved-RoPE order; pack in HF order.
                if gguf_suf == "attn_q":
                    W = G.unpermute_rope_rows(W, N_HEADS)
                elif gguf_suf == "attn_k":
                    W = G.unpermute_rope_rows(W, N_KV)
                d = make_d_for(kfull, W)
                if kind == "ternary":
                    enc = G.encode_ternary(W, d, kfull, iters=args.iters)
                    enc["d"] = d.to(torch.float16)
                    tern_values += W.numel()
                    layer_t[base + ".weight.q"] = enc["q"]
                    layer_t[base + ".weight.g"] = enc["g"]
                    layer_t[base + ".weight.r"] = enc["r"]
                    scales[kfull + ".s"] = enc["s"]
                    scales[kfull + ".d"] = enc["d"]
                elif kind == "aff4":
                    enc = G.encode_affine(W, d, bits=4)
                    layer_t[base + ".weight.q"] = enc["q"]
                    scales[kfull + ".s"] = enc["s"]
                    scales[kfull + ".d"] = d.to(torch.float16)
                else:  # v_proj: 8-bit when protected, else 4-bit
                    if i in protect:
                        enc = G.encode_int8(W, d)
                    else:
                        enc = G.encode_affine(W, d, bits=4)
                    layer_t[base + ".weight.q"] = enc["q"]
                    scales[kfull + ".s"] = enc["s"]
                    scales[kfull + ".d"] = d.to(torch.float16)
                # free per-matrix temporaries early
                del W
            save_st(out / f"layer-{i:02d}.st", layer_t)
            print(f"layer {i:2d} {time.time() - t0:5.1f}s  elapsed {time.time() - t_start:6.0f}s", flush=True)

    save_st(out / "scales.st", scales)
    print(f"scales.st {sum(v.nbytes for v in scales.values()) / 1e6:.1f}MB", flush=True)

    # ── metadata files ───────────────────────────────────────────────
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
               "generation_config.json"):
        src = args.meta_dir / fn
        if src.exists():
            shutil.copy(src, out / fn)
    cfg = json.loads((args.meta_dir / "config.json").read_text())
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    files = ["embedding.st", "head.st", "scales.st"] + [f"layer-{i:02d}.st" for i in range(args.layers)]
    weights_bytes = sum((out / f).stat().st_size for f in files)
    pack = {
        "format": "glimmer-ternary-v2",
        "base": "Zapdev-Labs/Auren-Flash",
        "stage": "step208",
        "modality": "text",
        "layers": args.layers,
        "weights_bytes": weights_bytes,
        "ternary_values": tern_values,
        "protected": [[i, "self_attn.v_proj.weight"] for i in sorted(protect)],
        "quantization": {
            "method": "post-training ternary, rotated basis (sign + 512 Hadamard)"
                      + (" with AWQ-style activation-scaled d" if act_stats is not None else ""),
            "ternary_block": G.TERN_BLOCK,
            "gain_group": G.GAIN_GROUP,
            "scale": "2**((s-128)/24) * r[row]",
            "block_solver_iters": args.iters,
            "kv": "k 4-bit; v 8-bit on protected layers else 4-bit",
            "head": "4-bit affine group-64",
            "embedding": "3-bit affine group-64",
        },
    }
    (out / "pack.json").write_text(json.dumps(pack, indent=1))
    # SHA256SUMS over payload files (excluding itself / ASSETS)
    chk = out / "SHA256SUMS"
    lines = []
    for f in files + ["config.json", "tokenizer.json", "tokenizer_config.json",
                      "chat_template.jinja", "generation_config.json", "pack.json"]:
        p = out / f
        if p.exists():
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
            lines.append(f"{h.hexdigest()}  {f}")
    chk.write_text("\n".join(lines) + "\n")
    total = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    print(f"DONE weights={weights_bytes / 1e9:.3f}GB dir={total / 1e9:.3f}GB "
          f"time={time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
