"""Perplexity + top-token agreement eval for Auren-Flash (Muse Glimmer 1.5 text).

Scores the first N complete 512-token windows of WikiText-2 raw test,
positions 257..511 of each window (the protocol used in the Auren-Flash-GGUF
model card), against a reference token id stream.

Sources:
  --pack DIR   glimmer-ternary-v2 directory (embedding.st/layer-XX.st/...)
  --gguf FILE  GGUF (Q8_0/F32/F16/BF16) with llama.cpp Muse Glimmer names

Examples:
  # validate the forward + protocol against the card number (Q8_0 ~ 6.1644)
  python eval_ppl.py --gguf Auren-Flash-Q8_0.gguf --tokenizer DIR --ref-tokens ref.npy
  # score a packed ternary model; also reports top-token agreement vs ref logits
  python eval_ppl.py --pack ./Auren-Flash-Ternary --tokenizer DIR --ref-tokens ref.npy
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import format as G  # noqa: E402

HIDDEN = 6656
N_LAYERS = 52
N_HEADS = 32
N_KV = 2
HEAD_DIM = 128
FF = 19968
VOCAB = 202048
REPEAT = N_HEADS // N_KV
RMS_EPS = 1e-5
POST_EPS = 1e-8
ROPE_THETA = 500000.0
QK_SCALE = 3.87
SOFTCAP = 20.0
OUT_MULT = 0.19611613513818404
WINDOW = 2048

LAYER_TYPES = ["sliding_attention"] * 4
LAYER_ROPE = [1, 1, 1, 0]


def layer_is_rope(i: int) -> bool:
    return (i % 4) != 3


# ─── reference forward (matches transformers MuseGlimmerTextModel) ───────


def rms(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def centered_rms(x: torch.Tensor, mult: torch.Tensor, eps: float) -> torch.Tensor:
    """mult is the full multiplier (1 + centered parameter)."""
    return rms(x, mult.float(), eps)


def rope_tables(seq: int, device, dtype, base: float = ROPE_THETA, dim: int = HEAD_DIM):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    pos = torch.arange(seq, device=device, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cos, sin):
    # x: [B, H, T, D]; cos/sin: [T, D]
    cos = cos[None, None].to(x.dtype)
    sin = sin[None, None].to(x.dtype)
    return (x * cos) + (rotate_half(x) * sin)


class Weights:
    """Per-layer materialized weights for one forward batch (dtype/device)."""

    def __init__(self, attn_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm,
                 q, k, v, o, agate, gate, up, down):
        self.attn_norm = attn_norm
        self.post_attn_norm = post_attn_norm
        self.pre_ffn_norm = pre_ffn_norm
        self.post_ffn_norm = post_ffn_norm
        self.q, self.k, self.v, self.o, self.agate = q, k, v, o, agate
        self.gate, self.up, self.down = gate, up, down


class BaseSource:
    """Interface: embed(ids), layer(i) -> Weights, head(), final_norm()."""

    def close(self):
        pass


class PackSource(BaseSource):
    def __init__(self, pack_dir: Path, device, dtype=torch.float16):
        from safetensors.torch import load_file

        self.dir = Path(pack_dir)
        self.device = device
        self.dtype = dtype
        self.scales = load_file(str(self.dir / "scales.st"))
        emb = load_file(str(self.dir / "embedding.st"))
        name = "model.language_model.embed_tokens.weight"
        self.emb_q = emb[name + ".q"].to(device)
        self.emb_s = emb[name + ".s"].float().to(device)
        self.emb_d = emb[name + ".d"].float().to(device)
        hd = load_file(str(self.dir / "head.st"))
        self.fnorm = hd["model.language_model.norm.weight"].float().to(device)
        hname = "lm_head.weight"
        self._head_raw = (hd[hname + ".q"].to(self.device), hd[hname + ".s"].to(self.device),
                          hd[hname + ".d"].float().to(self.device))
        self._head_decoded = None
        self._scales_saved = self.scales

    def embed(self, ids):
        # decode only the needed rows
        flat = ids.reshape(-1)
        q = self.emb_q[flat].reshape(flat.numel(), -1, 3).to(torch.int32)
        y = q[..., 0] | (q[..., 1] << 8) | (q[..., 2] << 16)
        codes = torch.stack([(y >> (3 * i)) & 7 for i in range(8)], -1).reshape(flat.numel(), HIDDEN)
        w = (codes.float() - 3.5).reshape(flat.numel(), -1, 64) * self.emb_s[flat].unsqueeze(-1)
        w = w.reshape(flat.numel(), HIDDEN)
        # rot then * d
        w = G.rot(w.reshape(-1, HIDDEN))
        w = w * self.emb_d
        w = rms(w, None, RMS_EPS)
        return w.reshape(*ids.shape, HIDDEN).to(self.dtype)

    def layer(self, i):
        from safetensors.torch import load_file

        d = load_file(str(self.dir / f"layer-{i:02d}.st"))
        d.update({k.split(".", 1)[1]: v for k, v in self._scales_saved.items()
                  if k.startswith(f"{i}.")})

        def mat(base):
            w = base + ".weight"
            dd = d[w + ".d"].float().to(self.device)
            if w + ".g" in d:
                t = {"q": d[w + ".q"].to(self.device), "s": d[w + ".s"].float().to(self.device),
                     "g": d[w + ".g"].to(self.device), "r": d[w + ".r"].float().to(self.device)}
                return G.decode_ternary(t, w, dd, out_dtype=self.dtype)
            if d[w + ".q"].dtype == torch.int8:
                return G.decode_int8({"q": d[w + ".q"].to(self.device),
                                      "s": d[w + ".s"].float().to(self.device)}, dd,
                                     out_dtype=self.dtype)
            return G.decode_affine({"q": d[w + ".q"].to(self.device),
                                    "s": d[w + ".s"].float().to(self.device)}, dd, 4,
                                   out_dtype=self.dtype)

        def norm(nm):
            # pack stores centered parameter; caller wants multiplier
            return 1.0 + d[nm + ".weight"].float().to(self.device)

        return Weights(norm("input_layernorm"), norm("post_attention_layernorm"),
                       norm("pre_feedforward_layernorm"), norm("post_feedforward_layernorm"),
                       mat("self_attn.q_proj"), mat("self_attn.k_proj"), mat("self_attn.v_proj"),
                       mat("self_attn.o_proj"), mat("self_attn.gate_proj"),
                       mat("mlp.gate_proj"), mat("mlp.up_proj"), mat("mlp.down_proj"))

    def final_norm(self):
        return self.fnorm

    def head(self):
        if self._head_decoded is None:
            q, s_, d_ = self._head_raw
            self._head_decoded = G.decode_affine({"q": q, "s": s_}, d_, 4, out_dtype=self.dtype)
        return self._head_decoded


class GgufSource(BaseSource):
    def __init__(self, path: Path, device, dtype=torch.float16):
        from gguf_io import Gguf

        self.g = Gguf(path)
        self.device = device
        self.dtype = dtype
        # embedding decoded once to fp16 on device (2.7 GB)
        self.emb_w = self.g.tensor_torch("token_embd.weight", device, dtype)
        self.head_w = None
        self.fnorm = self.g.tensor_torch("output_norm.weight", device, torch.float32)

    def embed(self, ids):
        return rms(self.emb_w[ids], None, RMS_EPS)

    def layer(self, i):
        g, dev, dt = self.g, self.device, self.dtype
        p = f"blk.{i}."
        def w(name):
            t = g.tensor_torch(p + name, dev, dt)
            if name == "attn_q.weight":
                t = G.unpermute_rope_rows(t, N_HEADS)
            elif name == "attn_k.weight":
                t = G.unpermute_rope_rows(t, N_KV)
            return t
        def nrm(name):
            return g.tensor_torch(p + name, dev, torch.float32)
        return Weights(nrm("attn_norm.weight"), nrm("post_attention_norm.weight"),
                       nrm("ffn_norm.weight"), nrm("post_ffw_norm.weight"),
                       w("attn_q.weight"), w("attn_k.weight"), w("attn_v.weight"),
                       w("attn_output.weight"), w("attn_gate.weight"),
                       w("ffn_gate.weight"), w("ffn_up.weight"), w("ffn_down.weight"))

    def final_norm(self):
        return self.fnorm

    def head(self):
        if self.head_w is None:
            self.head_w = self.g.tensor_torch("output.weight", self.device, self.dtype)
        return self.head_w


def forward_batch(source: BaseSource, ids: torch.Tensor, collect: bool = True):
    """ids: [B, T] int64. Returns logits [B, T, V] float32 (if collect)."""
    b, t = ids.shape
    dev = ids.device
    x = source.embed(ids)
    cos, sin = rope_tables(t, dev, x.dtype, ROPE_THETA, HEAD_DIM)
    for li in range(N_LAYERS):
        W = source.layer(li)
        h = centered_rms(x, W.attn_norm, RMS_EPS)
        q = F.linear(h, W.q).reshape(b, t, N_HEADS, HEAD_DIM)
        k = F.linear(h, W.k).reshape(b, t, N_KV, HEAD_DIM)
        v = F.linear(h, W.v).reshape(b, t, N_KV, HEAD_DIM)
        gate = F.linear(h, W.agate)
        q = q.float()
        k = k.float()
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + RMS_EPS) * QK_SCALE
        k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + RMS_EPS)
        q = q.to(x.dtype).transpose(1, 2)  # [B,H,T,D]
        k = k.to(x.dtype).transpose(1, 2)
        v = v.transpose(1, 2)
        if layer_is_rope(li):
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        k = k[:, :, None].expand(b, N_KV, REPEAT, t, HEAD_DIM).reshape(b, N_HEADS, t, HEAD_DIM)
        v = v[:, :, None].expand(b, N_KV, REPEAT, t, HEAD_DIM).reshape(b, N_HEADS, t, HEAD_DIM)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=HEAD_DIM ** -0.5)
        y = y.transpose(1, 2).reshape(b, t, N_HEADS * HEAD_DIM)
        y = (y.float() * torch.sigmoid(gate.float())).to(x.dtype)
        out = F.linear(y, W.o)
        x = x + centered_rms(out, W.post_attn_norm, POST_EPS)
        h = centered_rms(x, W.pre_ffn_norm, RMS_EPS)
        mlp = F.linear(F.silu(F.linear(h, W.gate).float()).to(x.dtype) * F.linear(h, W.up), W.down)
        x = x + centered_rms(mlp, W.post_ffn_norm, POST_EPS)
        del W
        if dev.type == "cuda":
            torch.cuda.empty_cache() if False else None
    x = rms(x, source.final_norm(), RMS_EPS)
    if not collect:
        return None
    bsz = 4  # chunk windows to bound logits memory
    outs = []
    head = source.head()
    for s in range(0, b, bsz):
        logits = F.linear(x[s:s + bsz], head).float()
        logits = logits * OUT_MULT / SOFTCAP
        logits = torch.tanh(logits) * SOFTCAP
        outs.append(logits)
    return torch.cat(outs, 0)


def score_windows(source, tokens: torch.Tensor, n_windows: int, score_from: int = 256):
    """tokens: [n_windows, 512] int64. Score tokens[:, score_from+1:] given prefix."""
    wins = tokens[:n_windows]
    n = wins.shape[0]
    total_nll = 0.0
    total_cnt = 0
    ref_tops = []
    bsz = 8
    for s in range(0, n, bsz):
        batch = wins[s:s + bsz].to(source.device)
        logits = forward_batch(source, batch)  # [b, 512, V]
        lg = logits[:, score_from:-1, :]  # predict tokens score_from+1 .. 511
        tgt = batch[:, score_from + 1:]
        total_nll += F.cross_entropy(lg.reshape(-1, VOCAB), tgt.reshape(-1), reduction="sum").item()
        total_cnt += tgt.numel()
        ref_tops.append(lg.argmax(-1).cpu())
        del logits, lg
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return total_nll / total_cnt, total_cnt, torch.cat(ref_tops)


def selftest():
    """Compare this file's forward against transformers on a tiny random model."""
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel
    from transformers import DynamicCache

    torch.manual_seed(0)
    cfg = MuseGlimmerTextConfig(
        vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=1, head_dim=16,
        sliding_window=64, max_position_embeddings=64,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 500000.0, 500000.0, 0.0],
        rms_norm_eps=1e-5, post_norm_eps=1e-8, qk_scale_factor=3.87,
        output_multiplier=OUT_MULT, final_logit_softcapping=SOFTCAP, tie_word_embeddings=False,
        rope_parameters={"rope_theta": ROPE_THETA, "rope_type": "default"},
        bos_token_id=None, eos_token_id=None,
    )
    m = MuseGlimmerTextModel(cfg).eval()
    # global constants for tiny test
    global HIDDEN, N_LAYERS, N_HEADS, N_KV, HEAD_DIM, FF, VOCAB, REPEAT
    old = (HIDDEN, N_LAYERS, N_HEADS, N_KV, HEAD_DIM, FF, VOCAB, REPEAT)
    HIDDEN, N_LAYERS, N_HEADS, N_KV, HEAD_DIM, FF, VOCAB = (
        cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads,
        cfg.num_key_value_heads, cfg.head_dim, cfg.intermediate_size, cfg.vocab_size)
    REPEAT = N_HEADS // N_KV

    class TinySource(BaseSource):
        def __init__(self, m):
            self.m = m
        def embed(self, ids):
            return self.m.embed_tokens(ids)
        def layer(self, i):
            L = self.m.layers[i]
            a = L.self_attn
            return Weights(
                1.0 + L.input_layernorm.weight.detach(), 1.0 + L.post_attention_layernorm.weight.detach(),
                1.0 + L.pre_feedforward_layernorm.weight.detach(), 1.0 + L.post_feedforward_layernorm.weight.detach(),
                a.q_proj.weight.detach(), a.k_proj.weight.detach(), a.v_proj.weight.detach(),
                a.o_proj.weight.detach(), a.gate_proj.weight.detach(),
                L.mlp.gate_proj.weight.detach(), L.mlp.up_proj.weight.detach(), L.mlp.down_proj.weight.detach())
        def final_norm(self):
            return self.m.norm.weight.detach()
        def head(self):
            # tiny test reuses embed matrix as lm_head
            return self.m.embed_tokens.weight.detach()

    src = TinySource(m)
    ids = torch.randint(0, 97, (2, 32))
    with torch.no_grad():
        out = forward_batch(src, ids)
        hs = m(ids).last_hidden_state
        logits_ref = hs @ src.head().T
        logits_ref = torch.tanh(logits_ref * OUT_MULT / SOFTCAP) * SOFTCAP
        err = (out.float() - logits_ref.float()).abs().max().item()
        print("tiny forward max abs err vs transformers:", err)
        assert err < 2e-2, err
    HIDDEN, N_LAYERS, N_HEADS, N_KV, HEAD_DIM, FF, VOCAB, REPEAT = old


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path)
    ap.add_argument("--gguf", type=Path)
    ap.add_argument("--tokenizer", type=Path, help="dir with tokenizer.json (for --text)")
    ap.add_argument("--text", type=Path, help="raw text file to tokenize")
    ap.add_argument("--ref-tokens", type=Path, help="npy [n_windows,512] int32 token ids")
    ap.add_argument("--n-windows", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-logits", type=Path, help="save predicted top tokens [n,255] int32")
    ap.add_argument("--compare-tops", type=Path, help="reference tops npy for agreement")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.ref_tokens is None:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
        text = args.text.read_text()
        ids = tok.encode(text, add_special_tokens=False).ids
        # take first n_windows complete 512-token windows
        n = args.n_windows
        arr = np.array(ids[: n * 512], dtype=np.int32).reshape(n, 512)
        args.ref_tokens = args.ref_tokens or Path("/tmp/ref_tokens.npy")
        np.save(args.ref_tokens, arr)
    toks = torch.from_numpy(np.load(args.ref_tokens)).long()
    dev = torch.device(args.device)
    if args.pack:
        src = PackSource(args.pack, dev)
    else:
        src = GgufSource(args.gguf, dev)
    t0 = time.time()
    nll, cnt, tops = score_windows(src, toks, args.n_windows)
    ppl = math.exp(nll)
    print(f"ppl {ppl:.4f} nll {nll:.5f} tokens {cnt} time {time.time() - t0:.1f}s")
    if args.save_logits:
        np.save(args.save_logits, tops.numpy().astype(np.int32))
    if args.compare_tops:
        ref = torch.from_numpy(np.load(args.compare_tops)).long()
        agree = (tops == ref).float().mean().item()
        print(f"top-token agreement vs ref: {agree * 100:.2f}%")
    src.close()


if __name__ == "__main__":
    main()
