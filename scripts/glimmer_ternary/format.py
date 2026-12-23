"""glimmer-ternary-v2 codec: ternary + rotated-basis packing for Muse Glimmer.

Layout facts (verified against LoyalAI/Loyal-Puli-30B layer-00.st/scales.st):

* Every quantized matrix is stored in a rotated basis.  With d an F16 vector of
  length K (input features), `w_eff = rot(w_packed) * d`, where `rot` is the
  normalized 512-point Walsh-Hadamard transform over the last axis in 512-wide
  chunks.  Inference therefore rotates its input: `z = rot(x * d)`.
* Ternary matrices (q, o, attn gate, mlp gate/up/down) use 128-weight blocks:
    q  U8 flat, base-3 packed trits (5 per byte, +1 offset), whole-matrix order
    s  U8 [M, K/128], sc = 2**((s-128)/24) * r[row]
    g  U8 [M, K/64],  8 x 2-bit gain indices per 128 block, LUT [.62,.86,1.12,1.48]
    r  F16 [M, 1],    per-row reference scale
* 4-bit matrices (k_proj, non-protected v_proj, lm_head) and 3-bit embeddings use
  64-weight affine groups: code - (2**(bits-1) - 0.5), times F16 scale.
  8-bit v_proj ("protected") uses signed int8 * F16 scale per 64 weights.
* Per-layer tensors live in layer-XX.st; scales (.s) and sign/scale vectors (.d)
  for every matrix live in scales.st under "N.<name>"; norms live in scales.st
  as BF16 parameters ("N.input_layernorm.weight", ...).  embedding.st holds
  embed_tokens.{q,s,d}; head.st holds lm_head.{q,s,d} and the final norm.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch

HAD_SIZE = 512
TERN_BLOCK = 128
GAIN_GROUP = 16
AFFINE_GROUP = 64
GAIN_LUT = torch.tensor([0.62, 0.86, 1.12, 1.48], dtype=torch.float32)
GAIN_IDX = 2  # constant 1.12 gain; absorbed into the block scale
TRITS_PER_BYTE = 5
TERNARY_SUFFIXES = ("q", "s", "g", "r")


# ─── Hadamard transform ──────────────────────────────────────────────────


def hadamard_matrix(n: int = HAD_SIZE) -> torch.Tensor:
    a = torch.ones(1, 1, dtype=torch.float32)
    for _ in range(int(math.log2(n))):
        a = torch.cat([torch.cat([a, a], 1), torch.cat([a, -a], 1)], 0)
    return a / math.sqrt(n)


def fwht512(x: torch.Tensor) -> torch.Tensor:
    """Normalized Sylvester Hadamard transform over the last axis (size 512)."""
    shape = x.shape
    assert shape[-1] == HAD_SIZE, shape
    y = x.reshape(-1, HAD_SIZE).float()
    h = 1
    while h < HAD_SIZE:
        y = y.view(-1, HAD_SIZE // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, HAD_SIZE)
        h *= 2
    return (y * (HAD_SIZE ** -0.5)).reshape(shape)


def rot(x: torch.Tensor) -> torch.Tensor:
    """Same as codec.py rot(): per-512-chunk multiply by the Hadamard matrix."""
    orig = x.reshape(-1, x.shape[-1] // HAD_SIZE, HAD_SIZE)
    return fwht512(orig).reshape(x.shape)


def make_d(k: int, name: str) -> torch.Tensor:
    """Deterministic +/-1 random sign vector per input feature."""
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 2, (k,), generator=g).float() * 2 - 1)


# ─── llama.cpp Q/K row permutation ───────────────────────────────────────
#
# llama.cpp's Muse Glimmer converter stores attn_q / attn_k rows in its
# interleaved RoPE order: within each 128-dim head, gguf row i holds hf row
# (i // 2) + 64 * (i % 2).  All other matrices are stored in HF order.


def unpermute_rope_rows(w: torch.Tensor, heads: int) -> torch.Tensor:
    """GGUF q/k [heads*128, in] -> HF/transformers [heads*128, in]."""
    out, k = w.shape
    assert out == heads * 128, (out, heads * 128)
    return w.reshape(heads, 64, 2, k).transpose(1, 2).reshape(out, k)


def permute_rope_rows(w: torch.Tensor, heads: int) -> torch.Tensor:
    """HF/transformers q/k -> llama.cpp GGUF row order."""
    out, k = w.shape
    assert out == heads * 128, (out, heads * 128)
    return w.reshape(heads, 2, 64, k).transpose(1, 2).reshape(out, k)


# ─── base-3 trit packing (codec.py packT/unpackT) ────────────────────────


def pack_trits(t: torch.Tensor) -> torch.Tensor:
    """t: int values in {-1,0,1}; returns flat uint8 base-3, 5 trits per byte."""
    flat = t.flatten()
    n = flat.numel()
    out = torch.empty((n + TRITS_PER_BYTE - 1) // TRITS_PER_BYTE, dtype=torch.uint8, device=flat.device)
    step = TRITS_PER_BYTE * (1 << 23)
    for a in range(0, n, step):
        b = min(a + step, n)
        seg = flat[a:b].to(torch.int16) + 1
        pad = (-seg.numel()) % TRITS_PER_BYTE
        if pad:
            seg = torch.cat([seg, torch.zeros(pad, dtype=torch.int16, device=seg.device)])
        y = seg.view(-1, TRITS_PER_BYTE)
        packed = (y[:, 0] + 3 * y[:, 1] + 9 * y[:, 2] + 27 * y[:, 3] + 81 * y[:, 4]).to(torch.uint8)
        oa = a // TRITS_PER_BYTE
        out[oa:oa + packed.numel()] = packed
    return out


def unpack_trits(code: torch.Tensor, numel: int) -> torch.Tensor:
    """Inverse of pack_trits; returns float32 {-1,0,+1} of length numel."""
    v = torch.stack([(code // m) % 3 for m in (1, 3, 9, 27, 81)], 1).flatten()[:numel]
    return v.float() - 1.0


# ─── ternary block encode / decode ───────────────────────────────────────


def quantize_ternary_blocks(wp: torch.Tensor, r_row: torch.Tensor, iters: int = 4):
    """Optimal-ish ternary per 128-weight block on rotated weights wp [M, K].

    Returns (s_u8 [M, nb], t_int8 [M, K]).
    """
    m, k = wp.shape
    nb = k // TERN_BLOCK
    w = wp.reshape(m, nb, TERN_BLOCK).float()
    r = r_row.reshape(m, 1).expand(m, nb)
    c = w.square().mean(-1).sqrt().clamp(min=1e-8) * 1.1  # effective scale incl. gain
    for _ in range(iters):
        t = torch.where(w.abs() >= 0.5 * c.unsqueeze(-1), torch.sign(w), torch.zeros_like(w))
        den = t.square().sum(-1)
        c = torch.where(den > 0, (w * t).sum(-1) / den.clamp(min=1.0), c)
        c = c.clamp(min=1e-8)
    sc = c / float(GAIN_LUT[GAIN_IDX])  # gain folded into block scale
    ex = (128.0 + 24.0 * torch.log2((sc / r).clamp(min=2.0 ** -5.2))).round().clamp(0, 255)
    s = ex.to(torch.uint8)
    c_final = r * torch.pow(2.0, (s.float() - 128.0) / 24.0) * float(GAIN_LUT[GAIN_IDX])
    t = torch.where(w.abs() >= 0.5 * c_final.unsqueeze(-1), torch.sign(w), torch.zeros_like(w))
    return s, t.to(torch.int8).reshape(m, k)


def encode_ternary(W: torch.Tensor, d: torch.Tensor, name: str, iters: int = 4,
                   chunk_rows: int = 2048):
    """Encode W [M, K] float32 into glimmer-ternary-v2 tensors (row-chunked)."""
    m, k = W.shape
    if d.numel() != k:
        raise ValueError(f"d has {d.numel()} entries, expected {k}")
    nb = k // TERN_BLOCK
    dev = W.device
    d = d.to(dev)
    t_full = torch.empty((m, k), dtype=torch.int8, device=dev)
    s_full = torch.empty((m, nb), dtype=torch.uint8, device=dev)
    r_full = torch.empty((m, 1), dtype=torch.float16, device=dev)
    for a in range(0, m, chunk_rows):
        b = min(a + chunk_rows, m)
        wp = rot(W[a:b].float() / d.float())
        r = (wp.abs().amax(-1, keepdim=True) / 2.0).clamp(min=1e-8).to(torch.float16)
        r_full[a:b] = r
        s, t = quantize_ternary_blocks(wp, r.float(), iters=iters)
        s_full[a:b] = s
        t_full[a:b] = t
        del wp
    q = pack_trits(t_full)
    del t_full
    g_byte = sum(GAIN_IDX << (2 * i) for i in range(4))
    g = torch.full((m, nb * 2), g_byte, dtype=torch.uint8, device=dev)
    return {"q": q, "s": s_full, "g": g, "r": r_full}


def decode_ternary(t: dict, name: str, d: torch.Tensor, chunk_rows: int = 640,
                   out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Decode ternary tensors back to [M, K] (matches codec.py unpack).

    chunk_rows must be a multiple of 5 so base-3 byte boundaries line up with
    row chunks; keeps peak memory small for 133M-parameter matrices.
    """
    s = t["s"].float()
    m = s.shape[0]
    nb = s.shape[1]
    k = nb * TERN_BLOCK
    r_all = t["r"].float()
    out = torch.empty((m, k), dtype=out_dtype or torch.float32, device=d.device)
    g = t["g"].long()
    assert chunk_rows % 5 == 0
    for a in range(0, m, chunk_rows):
        b = min(a + chunk_rows, m)
        q = t["q"][(a * k) // 5:(b * k + 4) // 5]
        trits = unpack_trits(q, (b - a) * k).reshape(b - a, nb, 8, GAIN_GROUP)
        gg = g[a:b]
        gi = torch.stack([(gg >> (2 * i)) & 3 for i in range(4)], -1).flatten(1).long()
        gains = GAIN_LUT.to(gi.device)[gi]
        block = (trits * gains.view(b - a, nb, 8, 1)).reshape(b - a, nb, TERN_BLOCK)
        sc = torch.pow(2.0, (s[a:b] - 128.0) / 24.0) * r_all[a:b]
        w = (block * sc.unsqueeze(-1)).reshape(b - a, k)
        w = rot(w) * d.float()
        out[a:b] = w.to(out.dtype)
    return out


# ─── affine / int8 encode / decode (3-bit, 4-bit, 8-bit) ─────────────────


def encode_affine(W: torch.Tensor, d: torch.Tensor, bits: int, chunk_rows: int = 4096):
    """Ternary-free matrix: uint codes (2**(bits-1)-0.5 centered), F16 group-64 scale."""
    if bits not in (3, 4):
        raise ValueError(bits)
    m, k = W.shape
    ng = k // AFFINE_GROUP
    half = float(2 ** (bits - 1) - 0.5)
    dev = W.device
    d = d.to(dev)
    s_full = torch.empty((m, ng), dtype=torch.float16, device=dev)
    q_full = torch.empty((m, k * 3 // 8 if bits == 3 else k // 2), dtype=torch.uint8, device=dev)
    for a in range(0, m, chunk_rows):
        b = min(a + chunk_rows, m)
        wp = rot(W[a:b].float() / d.float())
        w = wp.reshape(b - a, ng, AFFINE_GROUP)
        s = (w.abs().amax(-1) / half).clamp(min=1e-8).to(torch.float16)
        s_full[a:b] = s
        codes = (w / s.float().unsqueeze(-1) + half).round().clamp(0, 2**bits - 1).to(torch.uint8)
        codes = codes.reshape(b - a, k)
        if bits == 3:
            aa = codes.view(b - a, -1, 8).to(torch.int32)
            y = sum(aa[:, :, i] << (3 * i) for i in range(8))
            qb = torch.stack([y & 255, (y >> 8) & 255, (y >> 16) & 255], -1).to(torch.uint8)
            q_full[a:b] = qb.reshape(b - a, k * 3 // 8)
        else:
            q_full[a:b] = codes[:, ::2] | (codes[:, 1::2] << 4)
        del wp, w
    return {"q": q_full, "s": s_full}


def decode_affine(t: dict, d: torch.Tensor, bits: int, chunk_rows: int = 2048,
                  out_dtype: torch.dtype | None = None) -> torch.Tensor:
    q = t["q"]
    m = q.shape[0]
    ng = t["s"].shape[1]
    k = ng * AFFINE_GROUP
    center = 3.5 if bits == 3 else 7.5
    out = torch.empty((m, k), dtype=out_dtype or torch.float32, device=d.device)
    for a in range(0, m, chunk_rows):
        b = min(a + chunk_rows, m)
        qq = q[a:b]
        if bits == 3:
            aa = qq.view(b - a, -1, 3).to(torch.int32)
            y = aa[:, :, 0] | (aa[:, :, 1] << 8) | (aa[:, :, 2] << 16)
            codes = torch.stack([(y >> (3 * i)) & 7 for i in range(8)], -1).reshape(b - a, k)
        else:
            codes = torch.stack((qq & 15, qq >> 4), -1).reshape(b - a, k)
        w = (codes.float() - center).reshape(b - a, ng, AFFINE_GROUP) * t["s"][a:b].float().unsqueeze(-1)
        out[a:b] = (rot(w.reshape(b - a, k)) * d.float()).to(out.dtype)
    return out


def encode_int8(W: torch.Tensor, d: torch.Tensor, chunk_rows: int = 4096):
    m, k = W.shape
    ng = k // AFFINE_GROUP
    dev = W.device
    d = d.to(dev)
    s_full = torch.empty((m, ng), dtype=torch.float16, device=dev)
    q_full = torch.empty((m, k), dtype=torch.int8, device=dev)
    for a in range(0, m, chunk_rows):
        b = min(a + chunk_rows, m)
        wp = rot(W[a:b].float() / d.float())
        w = wp.reshape(b - a, ng, AFFINE_GROUP)
        s = (w.abs().amax(-1) / 127.0).clamp(min=1e-8).to(torch.float16)
        s_full[a:b] = s
        q_full[a:b] = (w / s.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).reshape(b - a, k)
    return {"q": q_full, "s": s_full}


def decode_int8(t: dict, d: torch.Tensor, chunk_rows: int = 2048,
                out_dtype: torch.dtype | None = None) -> torch.Tensor:
    q = t["q"]
    m = q.shape[0]
    ng = t["s"].shape[1]
    k = ng * AFFINE_GROUP
    out = torch.empty((m, k), dtype=out_dtype or torch.float32, device=d.device)
    for a in range(0, m, chunk_rows):
        b = min(a + chunk_rows, m)
        w = q[a:b].float().reshape(b - a, ng, AFFINE_GROUP) * t["s"][a:b].float().unsqueeze(-1)
        out[a:b] = (rot(w.reshape(b - a, k)) * d.float()).to(out.dtype)
    return out


# ─── pack directory reader ───────────────────────────────────────────────


def load_layer(pack_dir: Path, layer: int, scales: dict | None = None):
    """Return the merged tensor dict for one layer (layer-XX.st + scales.st)."""
    from safetensors.torch import load_file

    pack_dir = Path(pack_dir)
    if scales is None:
        scales = load_file(str(pack_dir / "scales.st"))
    d = load_file(str(pack_dir / f"layer-{layer:02d}.st"))
    d.update({k.split(".", 1)[1]: v for k, v in scales.items() if k.startswith(f"{layer}.")})
    return d


def matrix_names(d: dict) -> list[str]:
    return sorted({k.split(".weight")[0] for k in d if k.endswith(".weight") or ".weight.q" in k or k.endswith(".weight.d")})


def dequant_matrix(d: dict, base: str) -> torch.Tensor:
    """Decode `<base>.weight` from a merged layer dict to float32 [M, K]."""
    w = base + ".weight"
    if w in d and not (w + ".q" in d):
        return d[w].float()
    if w + ".g" in d:
        return decode_ternary({s: d[w + "." + s] for s in TERNARY_SUFFIXES}, w, d[w + ".d"])
    q = d[w + ".q"]
    if q.dtype == torch.int8:
        return decode_int8({"q": q, "s": d[w + ".s"]}, d[w + ".d"])
    bits = 3 if "embed_tokens" in w else 4
    return decode_affine({"q": q, "s": d[w + ".s"]}, d[w + ".d"], bits)
