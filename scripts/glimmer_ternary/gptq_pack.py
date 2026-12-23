"""GPTQ error-diffused ternary packing for Muse Glimmer 1.5 30B (Auren-Flash).

Same output format as pack_glimmer_ternary.py (glimmer-ternary-v2), but the
ternary projections are quantized with output-error-aware error diffusion:
calibration activations give a per-matrix input Hessian H = X^T X; columns are
ternarized sequentially with block scales fixed per 128 blocks and the
remaining weight columns are adjusted by `err * Hinv[j, :] / Hinv[j, j]`.

Requires a CUDA device (Cholesky/GEMM on GPU) and ~120 GB host RAM for the
calibration inputs.

Usage:
  python gptq_pack.py --gguf Q8_0.gguf --meta-dir meta --norms-file norms.pt \
      --act-stats act_stats.pt --ref-tokens ref128.npy --n-windows 48 \
      --out /workspace/out_gptq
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
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ppl as E  # noqa: E402
import format as G  # noqa: E402
from gguf_io import Gguf  # noqa: E402
from pack_glimmer_ternary import (  # noqa: E402
    MATRICES, N_HEADS, N_KV, NORMS, PROTECTED_V_PULI, LAYERS)

GROUP_OF = {
    "self_attn.q_proj": "h", "self_attn.o_proj": "y", "self_attn.gate_proj": "h",
    "mlp.gate_proj": "h2", "mlp.up_proj": "h2", "mlp.down_proj": "act",
}
GROUP_DIM = {"h": 6656, "y": 4096, "h2": 6656, "act": 19968}


def save_st(path: Path, tensors: dict):
    cpu = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    save_file(cpu, str(path), metadata={"format": "pt"})


def row_scales(Wp: torch.Tensor, chunk_rows: int = 2048) -> torch.Tensor:
    """Per-row reference scale r (f16) from the original rotated weights."""
    m = Wp.shape[0]
    out = torch.empty((m, 1), dtype=torch.float16, device=Wp.device)
    for a in range(0, m, chunk_rows):
        b = min(a + chunk_rows, m)
        out[a:b] = (Wp[a:b].abs().amax(-1, keepdim=True) / 2.0).clamp(min=1e-8).to(torch.float16)
    return out


def gptq_ternary(Wp: torch.Tensor, r_full: torch.Tensor, Hinv: torch.Tensor,
                 zvar: torch.Tensor | None = None):
    """Sequential column-wise ternary quantization with GPTQ error diffusion.

    Block scales are re-solved per 128-block on the current (error-adjusted)
    weights (weighted by input-channel variance zvar when given), then rounded
    to the format's u8 log-scale grid; trits are chosen column by column with
    Hinv error propagation.
    """
    m, k = Wp.shape
    nb = k // G.TERN_BLOCK
    dev = Wp.device
    gain = float(G.GAIN_LUT[G.GAIN_IDX])
    r = r_full.float().reshape(-1)
    Wadj = Wp.float().clone()
    t_full = torch.empty((m, k), dtype=torch.int8, device=dev)
    s_full = torch.empty((m, nb), dtype=torch.uint8, device=dev)
    hdiag = Hinv.diagonal()
    for b in range(nb):
        b0 = b * G.TERN_BLOCK
        b1 = b0 + G.TERN_BLOCK
        wb = Wadj[:, b0:b1]
        if zvar is not None:
            aj = zvar[b0:b1].clamp(min=1e-12)
            c = ((wb.square() * aj).sum(-1) / aj.sum()).sqrt().clamp(min=1e-8) * 1.1
            for _ in range(3):
                tt = torch.where(wb.abs() >= 0.5 * c.unsqueeze(-1), torch.sign(wb), torch.zeros_like(wb))
                num = (wb * tt * aj).sum(-1)
                den = (tt.square() * aj).sum(-1)
                c = torch.where(den > 0, num / den.clamp(min=1e-30), c).clamp(min=1e-8)
        else:
            c = wb.square().mean(-1).sqrt().clamp(min=1e-8) * 1.1
            for _ in range(3):
                tt = torch.where(wb.abs() >= 0.5 * c.unsqueeze(-1), torch.sign(wb), torch.zeros_like(wb))
                den = tt.square().sum(-1)
                c = torch.where(den > 0, (wb * tt).sum(-1) / den.clamp(min=1.0), c).clamp(min=1e-8)
        sc = c / gain
        ex = (128.0 + 24.0 * torch.log2((sc / r).clamp(min=2.0 ** -5.2))).round().clamp(0, 255)
        s_full[:, b] = ex.to(torch.uint8)
        cf = r * torch.pow(2.0, (ex - 128.0) / 24.0) * gain
        scaled_err = torch.empty((m, G.TERN_BLOCK), dtype=torch.float32, device=dev)
        for j in range(G.TERN_BLOCK):
            jj = b0 + j
            col = Wadj[:, jj]
            tt = torch.where(col.abs() >= 0.5 * cf, torch.sign(col), torch.zeros_like(col))
            t_full[:, jj] = tt.to(torch.int8)
            err = col - tt * cf
            hjj = hdiag[jj]
            scaled_err[:, j] = err / hjj
            if j + 1 < G.TERN_BLOCK:
                upd = Hinv[jj, jj + 1:b1] / hjj
                Wadj[:, jj + 1:b1] -= err[:, None] * upd[None, :]
        if b1 < k:
            Wadj[:, b1:] -= scaled_err @ Hinv[b0:b1, b1:]
    q = G.pack_trits(t_full)
    del t_full, Wadj
    g_byte = sum(G.GAIN_IDX << (2 * i) for i in range(4))
    g = torch.full((m, nb * 2), g_byte, dtype=torch.uint8, device=dev)
    return {"q": q.cpu(), "s": s_full.cpu(), "g": g.cpu(), "r": r_full.cpu()}


def packed_hessian(X_cpu: torch.Tensor, d: torch.Tensor, device, chunk: int = 4096):
    """Hessian of the packed-basis input Z = rot(x * d): H = Z^T Z (unnormalised)."""
    k = X_cpu.shape[1]
    Hm = torch.zeros((k, k), dtype=torch.float32, device=device)
    for s in range(0, X_cpu.shape[0], chunk):
        xc = X_cpu[s:s + chunk].to(device=device, dtype=torch.float32) * d
        zc = G.rot(xc)
        Hm.addmm_(zc.T, zc)
    return Hm


@torch.no_grad()
def apply_norm_cpu(x_cpu: torch.Tensor, mult_gpu, eps: float, device, chunk: int = 8192):
    out = torch.empty_like(x_cpu)
    for s in range(0, x_cpu.shape[0], chunk):
        e = min(s + chunk, x_cpu.shape[0])
        xb = x_cpu[s:e].to(device=device, dtype=torch.float16)
        out[s:e] = E.centered_rms(xb, mult_gpu, eps).cpu()
    return out


@torch.no_grad()
def attn_y_cpu(h_cpu: torch.Tensor, Wd_map: dict, is_rope: bool, device, bsz: int = 8):
    """Attention output (before o_proj) using quantized q/k/v/attn-gate matrices."""
    n, hdim = h_cpu.shape
    out = torch.empty((n, E.N_HEADS * E.HEAD_DIM), dtype=torch.float16)
    for s in range(0, n, bsz * 512):
        e = min(s + bsz * 512, n)
        b = (e - s) // 512
        h = h_cpu[s:e].to(device=device, dtype=torch.float16).reshape(b, 512, hdim)
        cos, sin = E.rope_tables(512, device, h.dtype, E.ROPE_THETA, E.HEAD_DIM)
        q = F.linear(h, Wd_map["self_attn.q_proj"]).reshape(b, 512, E.N_HEADS, E.HEAD_DIM).float()
        k = F.linear(h, Wd_map["self_attn.k_proj"]).reshape(b, 512, E.N_KV, E.HEAD_DIM).float()
        v = F.linear(h, Wd_map["self_attn.v_proj"]).reshape(b, 512, E.N_KV, E.HEAD_DIM)
        gate = F.linear(h, Wd_map["self_attn.gate_proj"])
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + E.RMS_EPS) * E.QK_SCALE
        k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + E.RMS_EPS)
        q = q.to(h.dtype).transpose(1, 2)
        k = k.to(h.dtype).transpose(1, 2)
        v = v.transpose(1, 2)
        if is_rope:
            q = E.apply_rope(q, cos, sin)
            k = E.apply_rope(k, cos, sin)
        kk = k[:, :, None].expand(b, E.N_KV, E.REPEAT, 512, E.HEAD_DIM).reshape(b, E.N_HEADS, 512, E.HEAD_DIM)
        vv = v[:, :, None].expand(b, E.N_KV, E.REPEAT, 512, E.HEAD_DIM).reshape(b, E.N_HEADS, 512, E.HEAD_DIM)
        y = F.scaled_dot_product_attention(q, kk, vv, is_causal=True, scale=E.HEAD_DIM ** -0.5)
        y = y.transpose(1, 2).reshape(b, 512, E.N_HEADS * E.HEAD_DIM)
        y = (y.float() * torch.sigmoid(gate.float())).to(h.dtype)
        out[s:e] = y.reshape(-1, E.N_HEADS * E.HEAD_DIM).cpu()
    return out


@torch.no_grad()
def residual_norm_cpu(base_cpu: torch.Tensor, inp_cpu: torch.Tensor, Wmat, mult_gpu,
                      eps: float, device, bsz: int = 8):
    """base + centered_rms(inp @ Wmat.T, mult, eps), chunked, CPU fp16."""
    n, hdim = base_cpu.shape
    out = torch.empty_like(base_cpu)
    for s in range(0, n, bsz * 512):
        e = min(s + bsz * 512, n)
        b = (e - s) // 512
        base = base_cpu[s:e].to(device=device, dtype=torch.float16).reshape(b, 512, hdim)
        inp = inp_cpu[s:e].to(device=device, dtype=torch.float16).reshape(b, 512, -1)
        y = F.linear(inp, Wmat)
        out[s:e] = (base + E.centered_rms(y, mult_gpu, eps)).reshape(-1, hdim).cpu()
    return out


@torch.no_grad()
def mlp_act_cpu(h2_cpu: torch.Tensor, Wgate, Wup, device, bsz: int = 8):
    n, hdim = h2_cpu.shape
    out = torch.empty((n, E.FF), dtype=torch.float16)
    for s in range(0, n, bsz * 512):
        e = min(s + bsz * 512, n)
        b = (e - s) // 512
        h = h2_cpu[s:e].to(device=device, dtype=torch.float16).reshape(b, 512, hdim)
        g = F.linear(h, Wgate)
        u = F.linear(h, Wup)
        act = (F.silu(g.float()).to(h.dtype) * u)
        out[s:e] = act.reshape(-1, E.FF).cpu()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True, type=Path)
    ap.add_argument("--meta-dir", required=True, type=Path)
    ap.add_argument("--norms-file", required=True, type=Path)
    ap.add_argument("--act-stats", type=Path, default=None)
    ap.add_argument("--ref-tokens", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-windows", type=int, default=48)
    ap.add_argument("--damp", type=float, default=0.02)
    ap.add_argument("--awq-clip", type=float, default=4.0)
    ap.add_argument("--protect-v", choices=["puli", "all", "none"], default="puli")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device(args.device)
    t_start = time.time()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    exact_norms = torch.load(args.norms_file)
    act_stats = torch.load(args.act_stats) if args.act_stats else None
    protect = set(PROTECTED_V_PULI) if args.protect_v == "puli" else (
        set(range(LAYERS)) if args.protect_v == "all" else set())

    g = Gguf(args.gguf)
    scales: dict[str, torch.Tensor] = {}
    tern_values = 0

    def make_d_for(kfull: str, W: torch.Tensor):
        d = G.make_d(W.shape[1], kfull).to(W.device)
        if act_stats is not None and kfull in act_stats:
            act = act_stats[kfull].float().to(W.device).clamp(min=1e-6)
            col = W.float().square().sum(0).sqrt().clamp(min=1e-8)
            mag = (col / act).sqrt()
            mag = mag / mag.median()
            mag = mag.clamp(1.0 / args.awq_clip, args.awq_clip)
            d = d * mag
        return d

    # embedding + head (same affine path as pack_glimmer_ternary)
    W = g.tensor_torch("token_embd.weight", dev, torch.float32)
    name = "model.language_model.embed_tokens.weight"
    d = G.make_d(W.shape[1], name)
    enc = G.encode_affine(W, d, bits=3)
    save_st(out / "embedding.st", {name + ".q": enc["q"], name + ".s": enc["s"],
                                   name + ".d": d.to(torch.float16)})
    del W
    Wh = g.tensor_torch("output.weight", dev, torch.float32)
    hname = "lm_head.weight"
    dh = G.make_d(Wh.shape[1], hname)
    enh = G.encode_affine(Wh, dh, bits=4)
    fin = exact_norms["model.language_model.norm.weight"].to(torch.bfloat16)
    save_st(out / "head.st", {"model.language_model.norm.weight": fin,
                              hname + ".q": enh["q"], hname + ".s": enh["s"],
                              hname + ".d": dh.to(torch.float16)})
    del Wh
    print(f"embed+head done {time.time() - t_start:.0f}s", flush=True)

    tokens = torch.from_numpy(np.load(args.ref_tokens)).long()
    nwins = args.n_windows
    tok_w = tokens[:nwins].reshape(-1)
    src = E.GgufSource(args.gguf, dev)
    with torch.no_grad():
        x = src.embed(tok_w.reshape(nwins, 512).to(dev)).reshape(-1, E.HIDDEN).to(torch.float16).cpu()
    print(f"start sequential GPTQ, tokens={tok_w.numel()}", flush=True)
    for i in range(LAYERS):
        t0 = time.time()
        layer_t = {}
        pfx = f"blk.{i}."
        for nname, _gguf_suf in NORMS:
            scales[f"{i}.{nname}.weight"] = exact_norms[f"{i}.{nname}.weight"].to(torch.bfloat16)
        is_rope = E.layer_is_rope(i)
        Wd_map = {}

        def nmult(nname):
            return 1.0 + exact_norms[f"{i}.{nname}.weight"].to(dev, torch.float32)

        def quantize_matrix(base, gguf_suf, kind, Xg):
            kfull = f"{i}.{base}.weight"
            W = g.tensor_torch(pfx + gguf_suf + ".weight", dev, torch.float32)
            if gguf_suf == "attn_q":
                W = G.unpermute_rope_rows(W, N_HEADS)
            elif gguf_suf == "attn_k":
                W = G.unpermute_rope_rows(W, N_KV)
            d = make_d_for(kfull, W)
            if kind == "ternary":
                Hm = packed_hessian(Xg, d, dev)
                Hm /= float(Xg.shape[0])
                Hm = 0.5 * (Hm + Hm.T)
                zvar = Hm.diagonal().clone()
                Hm.diagonal().add_(args.damp * zvar.mean().clamp(min=1e-8))
                L = torch.linalg.cholesky(Hm)
                del Hm
                Hinv = torch.cholesky_inverse(L)
                del L
                m, k = W.shape
                Wp = torch.empty_like(W)
                for a0 in range(0, m, 2048):
                    b0 = min(a0 + 2048, m)
                    Wp[a0:b0] = G.rot(W[a0:b0] / d)
                del W
                r_full = row_scales(Wp)
                enc = gptq_ternary(Wp, r_full, Hinv, zvar=zvar)
                del Wp, Hinv, zvar
                nonlocal_tern[0] += m * k
                layer_t[base + ".weight.q"] = enc["q"]
                layer_t[base + ".weight.g"] = enc["g"]
                layer_t[base + ".weight.r"] = enc["r"]
                scales[kfull + ".s"] = enc["s"]
                scales[kfull + ".d"] = d.to(torch.float16).cpu()
                Wd = G.decode_ternary({"q": enc["q"].to(dev), "s": enc["s"].to(dev),
                                       "g": enc["g"].to(dev), "r": enc["r"].to(dev)},
                                      kfull, d, out_dtype=torch.float16)
            elif kind == "aff4":
                enc = G.encode_affine(W, d, bits=4)
                layer_t[base + ".weight.q"] = enc["q"].cpu()
                scales[kfull + ".s"] = enc["s"].cpu()
                scales[kfull + ".d"] = d.to(torch.float16).cpu()
                Wd = G.decode_affine({"q": enc["q"].to(dev), "s": enc["s"].to(dev)}, d, 4,
                                     out_dtype=torch.float16)
                del W
            else:
                if i in protect:
                    enc = G.encode_int8(W, d)
                    Wd = G.decode_int8({"q": enc["q"].to(dev), "s": enc["s"].to(dev)}, d,
                                       out_dtype=torch.float16)
                else:
                    enc = G.encode_affine(W, d, bits=4)
                    Wd = G.decode_affine({"q": enc["q"].to(dev), "s": enc["s"].to(dev)}, d, 4,
                                         out_dtype=torch.float16)
                layer_t[base + ".weight.q"] = enc["q"].cpu()
                scales[kfull + ".s"] = enc["s"].cpu()
                scales[kfull + ".d"] = d.to(torch.float16).cpu()
                del W
            Wd_map[base] = Wd

        nonlocal_tern = [tern_values]
        # 1. input norm -> h; quantize q, k, v, attn gate
        h_all = apply_norm_cpu(x, nmult("input_layernorm"), E.RMS_EPS, dev)
        quantize_matrix("self_attn.q_proj", "attn_q", "ternary", h_all)
        quantize_matrix("self_attn.k_proj", "attn_k", "aff4", h_all)
        quantize_matrix("self_attn.v_proj", "attn_v", "vproj", h_all)
        quantize_matrix("self_attn.gate_proj", "attn_gate", "ternary", h_all)
        # 2. attention output with quantized projections -> o
        y_all = attn_y_cpu(h_all, Wd_map, is_rope, dev)
        del h_all
        quantize_matrix("self_attn.o_proj", "attn_output", "ternary", y_all)
        x2 = residual_norm_cpu(x, y_all, Wd_map["self_attn.o_proj"],
                               nmult("post_attention_layernorm"), E.POST_EPS, dev)
        del y_all
        # 3. pre-FFN norm -> gate/up
        h2 = apply_norm_cpu(x2, nmult("pre_feedforward_layernorm"), E.RMS_EPS, dev)
        quantize_matrix("mlp.gate_proj", "ffn_gate", "ternary", h2)
        quantize_matrix("mlp.up_proj", "ffn_up", "ternary", h2)
        # 4. MLP activation with quantized gate/up -> down
        act = mlp_act_cpu(h2, Wd_map["mlp.gate_proj"], Wd_map["mlp.up_proj"], dev)
        del h2
        quantize_matrix("mlp.down_proj", "ffn_down", "ternary", act)
        # 5. layer output with quantized down
        x = residual_norm_cpu(x2, act, Wd_map["mlp.down_proj"],
                              nmult("post_feedforward_layernorm"), E.POST_EPS, dev)
        del x2, act, Wd_map
        tern_values = nonlocal_tern[0]
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        save_st(out / f"layer-{i:02d}.st", layer_t)
        print(f"layer {i:2d} {time.time() - t0:5.1f}s elapsed {time.time() - t_start:6.0f}s", flush=True)

    src.close()
    g.close()
    save_st(out / "scales.st", scales)
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        src = args.meta_dir / fn
        if src.exists():
            shutil.copy(src, out / fn)
    cfg = json.loads((args.meta_dir / "config.json").read_text())
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    files = ["embedding.st", "head.st", "scales.st"] + [f"layer-{i:02d}.st" for i in range(LAYERS)]
    weights_bytes = sum((out / f).stat().st_size for f in files)
    pack = {
        "format": "glimmer-ternary-v2",
        "base": "Zapdev-Labs/Auren-Flash",
        "stage": "step208",
        "modality": "text",
        "layers": LAYERS,
        "weights_bytes": weights_bytes,
        "ternary_values": tern_values,
        "protected": [[i, "self_attn.v_proj.weight"] for i in sorted(protect)],
        "quantization": {
            "method": "GPTQ error-diffused post-training ternary, rotated basis (sign + 512 Hadamard)"
                      + (" with AWQ activation-scaled d" if act_stats is not None else ""),
            "calibration": {"dataset": "WikiText-2 raw test", "windows": args.n_windows,
                            "tokens": args.n_windows * 512, "damp": args.damp},
            "kv": "k 4-bit; v 8-bit on protected layers else 4-bit",
            "head": "4-bit affine group-64",
            "embedding": "3-bit affine group-64",
        },
    }
    (out / "pack.json").write_text(json.dumps(pack, indent=1))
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
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    total = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    print(f"DONE weights={weights_bytes / 1e9:.3f}GB dir={total / 1e9:.3f}GB "
          f"time={time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
