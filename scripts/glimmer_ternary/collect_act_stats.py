"""Collect per-input-channel activation RMS for AWQ-style packing.

Runs the reference model (GGUF source) over WikiText-2 windows and records
rms(x) for every linear input of every layer.  Saved dict:
  "N.<puli matrix base>.weight" -> float32 [K] activation RMS

Usage:
  python collect_act_stats.py --gguf Q8_0.gguf --ref-tokens ref128.npy \
      --out act_stats.pt --n-windows 96
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ppl as E  # noqa: E402

# Puli matrix bases per layer that consume a linear input
INPUT_KEYS = {
    "self_attn.q_proj": None, "self_attn.k_proj": None, "self_attn.v_proj": None,
    "self_attn.gate_proj": None, "self_attn.o_proj": "o", "mlp.gate_proj": None,
    "mlp.up_proj": None, "mlp.down_proj": "down",
}


class Acc:
    def __init__(self):
        self.ss = {}  # key -> float32 [K]
        self.cnt = 0

    def add_many(self, keys, x):
        v = x.detach().float().reshape(-1, x.shape[-1]).cpu()
        sq = v.square().sum(0)
        for key in keys:
            if key in self.ss:
                self.ss[key] += sq
            else:
                self.ss[key] = sq.clone()

    def finish(self):
        return {k: (v / max(self.cnt, 1)).sqrt() for k, v in self.ss.items()}


def collect(source, tokens, n_windows, device, bsz=8):
    acc = Acc()
    wins = tokens[:n_windows]
    for s in range(0, n_windows, bsz):
        batch = wins[s:s + bsz].to(device)
        b, t = batch.shape
        x = source.embed(batch)
        cos, sin = E.rope_tables(t, device, x.dtype, E.ROPE_THETA, E.HEAD_DIM)
        acc.cnt += b * t
        for li in range(E.N_LAYERS):
            W = source.layer(li)
            h = E.centered_rms(x, W.attn_norm, E.RMS_EPS)
            kq = f"{li}.self_attn.q_proj.weight"
            acc.add_many([f"{li}.{base}.weight" for base in
                          ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj")], h)
            q = F.linear(h, W.q).reshape(b, t, E.N_HEADS, E.HEAD_DIM)
            k = F.linear(h, W.k).reshape(b, t, E.N_KV, E.HEAD_DIM)
            v = F.linear(h, W.v).reshape(b, t, E.N_KV, E.HEAD_DIM)
            gate = F.linear(h, W.agate)
            q = q.float()
            k = k.float()
            q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + E.RMS_EPS) * E.QK_SCALE
            k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + E.RMS_EPS)
            q = q.to(x.dtype).transpose(1, 2)
            k = k.to(x.dtype).transpose(1, 2)
            v = v.transpose(1, 2)
            if E.layer_is_rope(li):
                q = E.apply_rope(q, cos, sin)
                k = E.apply_rope(k, cos, sin)
            kk = k[:, :, None].expand(b, E.N_KV, E.REPEAT, t, E.HEAD_DIM).reshape(b, E.N_HEADS, t, E.HEAD_DIM)
            vv = v[:, :, None].expand(b, E.N_KV, E.REPEAT, t, E.HEAD_DIM).reshape(b, E.N_HEADS, t, E.HEAD_DIM)
            y = F.scaled_dot_product_attention(q, kk, vv, is_causal=True, scale=E.HEAD_DIM ** -0.5)
            y = y.transpose(1, 2).reshape(b, t, E.N_HEADS * E.HEAD_DIM)
            y = (y.float() * torch.sigmoid(gate.float())).to(x.dtype)
            acc.add_many([f"{li}.self_attn.o_proj.weight"], y)
            o = F.linear(y, W.o)
            x = x + E.centered_rms(o, W.post_attn_norm, E.POST_EPS)
            h2 = E.centered_rms(x, W.pre_ffn_norm, E.RMS_EPS)
            acc.add_many([f"{li}.mlp.gate_proj.weight", f"{li}.mlp.up_proj.weight"], h2)
            act = (F.silu(F.linear(h2, W.gate).float()).to(x.dtype) * F.linear(h2, W.up))
            acc.add_many([f"{li}.mlp.down_proj.weight"], act)
            mlp = F.linear(act, W.down)
            x = x + E.centered_rms(mlp, W.post_ffn_norm, E.POST_EPS)
            del W
    return acc.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--ref-tokens", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-windows", type=int, default=96)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.set_num_threads(8)
    dev = torch.device(args.device)
    toks = torch.from_numpy(__import__("numpy").load(args.ref_tokens)).long()
    src = E.GgufSource(args.gguf, dev)
    stats = collect(src, toks, args.n_windows, dev)
    torch.save(stats, args.out)
    print("saved", args.out, len(stats), "keys", flush=True)


if __name__ == "__main__":
    main()
