"""Convert a glimmer-ternary-v2 pack directory into a single GGUF file.

Custom ggml types (CPU-runnable with the llama.cpp patch in this directory):

  id 43  GTQ_T   128 weights / 28 bytes: 26 B base-3 trits (5 per byte, 128
                 trits per block) + F16 block scale  -> 1.75 bpw
  id 44  GTQ_A4   64 weights / 34 bytes: 32 B packed 4-bit codes (code-7.5)
                 + F16 scale                          -> 4.25 bpw
  id 45  GTQ_A3   64 weights / 26 bytes: 24 B packed 3-bit codes (code-3.5)
                 + F16 scale                          -> 3.25 bpw
  id 46  GTQ_I8   64 weights / 66 bytes: 64 B int8 + F16 scale -> 8.25 bpw

All matrices are stored in the rotated basis: the loader must rotate the
input, z = rot(x * d), with a 512-point normalized Hadamard transform and the
per-matrix F32 vector d stored as `<name>_d.weight`.  q/k rows are permuted
back to llama.cpp's interleaved-RoPE order.  Per-layer centered norms are
written as 1 + param (F32), matching the GGUF convention; q/k norms carry
3.87 and 1.0.  `gtq_hadamard.weight` holds the F32 512x512 Hadamard matrix.

Usage:
  python pack_to_gguf.py --pack Auren-Flash-Ternary \
      --source-gguf Auren-Flash-Q8_0.gguf --out Auren-Flash-Ternary.gguf
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import format as G  # noqa: E402
from gguf_io import Gguf  # noqa: E402
from pack_glimmer_ternary import (  # noqa: E402
    LAYERS, N_HEADS, N_KV, PROTECTED_V_PULI)

GTQ_T = 43
GTQ_A4 = 44
GTQ_A3 = 45
GTQ_I8 = 46
TYPE_BLK = {GTQ_T: (128, 28), GTQ_A4: (64, 34), GTQ_A3: (64, 26), GTQ_I8: (64, 66)}
TYPE_F32 = 0
QK_SCALE = 3.87
GAIN = float(G.GAIN_LUT[G.GAIN_IDX])

MATRIX_GGUF = {
    "self_attn.q_proj": ("attn_q", GTQ_T, "ternary"),
    "self_attn.k_proj": ("attn_k", GTQ_A4, "aff4"),
    "self_attn.v_proj": ("attn_v", None, "vproj"),
    "self_attn.o_proj": ("attn_output", GTQ_T, "ternary"),
    "self_attn.gate_proj": ("attn_gate", GTQ_T, "ternary"),
    "mlp.gate_proj": ("ffn_gate", GTQ_T, "ternary"),
    "mlp.up_proj": ("ffn_up", GTQ_T, "ternary"),
    "mlp.down_proj": ("ffn_down", GTQ_T, "ternary"),
}
NORM_GGUF = {
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "post_attention_norm",
    "pre_feedforward_layernorm": "ffn_norm",
    "post_feedforward_layernorm": "post_ffw_norm",
}


def make_trit_table():
    t = torch.zeros((256, 5), dtype=torch.uint8)
    for v in range(256):
        x = v
        for j in range(5):
            t[v, j] = x % 3
            x //= 3
    return t


TRIT_TABLE = make_trit_table()
POW2 = torch.tensor([2.0 ** ((i - 128) / 24.0) for i in range(256)], dtype=torch.float32)


def f16_to_bytes(s: torch.Tensor) -> torch.Tensor:
    u = s.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.stack([(u & 255), (u >> 8)], dim=-1).to(torch.uint8)


def rope_row_idx(rows: int, heads: int) -> torch.Tensor:
    """GGUF row order: gguf row h*128+i holds hf row h*128+(i//2)+64*(i%2)."""
    idx = []
    for h in range(heads):
        for i in range(128):
            idx.append(h * 128 + (i // 2) + 64 * (i % 2))
    assert len(idx) == rows
    return torch.tensor(idx, dtype=torch.long)


def ternary_block_bytes(q: torch.Tensor, s: torch.Tensor, r: torch.Tensor,
                        perm_heads: int = 0) -> np.ndarray:
    m = r.shape[0]
    nb = s.shape[1]
    k = nb * 128
    assert q.numel() == (m * k + 4) // 5, (q.numel(), m, k)
    out = torch.empty((m, nb, 28), dtype=torch.uint8)
    chunk = 1280  # multiple of 5 rows keeps the base-3 stream byte aligned
    for a in range(0, m, chunk):
        b = min(a + chunk, m)
        rows = b - a
        qb = q[(a * k) // 5:(b * k + 4) // 5].to(torch.long)
        dig = TRIT_TABLE[qb].reshape(-1)[:rows * k].reshape(rows, nb, 128)
        pad = torch.zeros((rows, nb, 130), dtype=torch.uint8)
        pad[..., :128] = dig
        g5 = pad.view(rows, nb, 26, 5).to(torch.int32)
        tb = (g5[..., 0] + 3 * g5[..., 1] + 9 * g5[..., 2] + 27 * g5[..., 3] + 81 * g5[..., 4]).to(torch.uint8)
        sc = (r[a:b].float().reshape(-1, 1) * POW2[s[a:b].long()] * GAIN).to(torch.float16)
        out[a:b, :, :26] = tb
        out[a:b, :, 26:28] = f16_to_bytes(sc)
    if perm_heads:
        idx = rope_row_idx(m, perm_heads)
        out = out[idx].contiguous()
    return out.reshape(-1).numpy().tobytes()


def aff_block_bytes(q: torch.Tensor, s: torch.Tensor, bits: int, perm_heads: int = 0) -> np.ndarray:
    m = q.shape[0]
    nb = s.shape[1]
    nb_codes = 32 if bits == 4 else 24
    codes = q.reshape(m, nb, nb_codes)
    sc = f16_to_bytes(s)
    blocks = torch.cat([codes, sc], dim=2).contiguous()
    if perm_heads:
        idx = rope_row_idx(m, perm_heads)
        blocks = blocks[idx].contiguous()
    return blocks.reshape(-1).numpy().tobytes()


def int8_block_bytes(q: torch.Tensor, s: torch.Tensor) -> np.ndarray:
    m = q.shape[0]
    nb = s.shape[1]
    codes = q.reshape(m, nb, 64).view(torch.uint8)
    sc = f16_to_bytes(s)
    blocks = torch.cat([codes, sc], dim=2).contiguous()
    return blocks.reshape(-1).numpy().tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", required=True, type=Path)
    ap.add_argument("--source-gguf", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--protect-v", choices=["puli", "all", "none"], default="puli")
    args = ap.parse_args()
    t0 = time.time()
    pack = args.pack
    protect = set(PROTECTED_V_PULI) if args.protect_v == "puli" else (
        set(range(LAYERS)) if args.protect_v == "all" else set())

    src = Gguf(args.source_gguf)
    print(f"source gguf: {len(src.tensors)} tensors, kv {src.kv_start}:{src.kv_end}", flush=True)

    # ── tensor table ─────────────────────────────────────────────────────
    # (name, dims_ne0_first, ggml_type, numel_or_blocknum)
    specs = []

    def add(name, dims, gtype):
        numel = 1
        for d in dims:
            numel *= d
        if gtype in TYPE_BLK:
            blk, tsz = TYPE_BLK[gtype]
            assert numel % blk == 0, (name, numel)
            nbytes = numel // blk * tsz
        else:
            nbytes = numel * 4
        specs.append({"name": name, "dims": tuple(int(d) for d in dims), "type": gtype,
                      "bytes": nbytes})

    add("token_embd.weight", (6656, 202048), GTQ_A3)
    add("token_embd_d.weight", (6656,), TYPE_F32)
    add("output_norm.weight", (6656,), TYPE_F32)
    add("output.weight", (6656, 202048), GTQ_A4)
    add("output_d.weight", (6656,), TYPE_F32)
    add("gtq_hadamard.weight", (512, 512), TYPE_F32)
    for i in range(LAYERS):
        for nm in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            add(f"blk.{i}.{nm}.weight", (6656,), TYPE_F32)
        add(f"blk.{i}.attn_q_norm.weight", (128,), TYPE_F32)
        add(f"blk.{i}.attn_k_norm.weight", (128,), TYPE_F32)
        for base, (gn, gtype, kind) in MATRIX_GGUF.items():
            if kind == "ternary":
                if base == "self_attn.q_proj":
                    out_dim, in_dim = 4096, 6656
                elif base == "self_attn.o_proj":
                    out_dim, in_dim = 6656, 4096
                elif base == "self_attn.gate_proj":
                    out_dim, in_dim = 4096, 6656
                elif base == "mlp.gate_proj":
                    out_dim, in_dim = 19968, 6656
                elif base == "mlp.up_proj":
                    out_dim, in_dim = 19968, 6656
                elif base == "mlp.down_proj":
                    out_dim, in_dim = 6656, 19968
                add(f"blk.{i}.{gn}.weight", (in_dim, out_dim), gtype)
                add(f"blk.{i}.{gn}_d.weight", (in_dim,), TYPE_F32)
            elif kind == "aff4":
                add(f"blk.{i}.{gn}.weight", (6656, 256), gtype)
                add(f"blk.{i}.{gn}_d.weight", (6656,), TYPE_F32)
            else:
                t = GTQ_I8 if i in protect else GTQ_A4
                add(f"blk.{i}.{gn}.weight", (6656, 256), t)
                add(f"blk.{i}.{gn}_d.weight", (6656,), TYPE_F32)

    # offsets relative to data section start, 32-byte aligned
    align = src.alignment
    off = 0
    for sp in specs:
        off = (off + align - 1) // align * align
        sp["off"] = off
        off += sp["bytes"]
    total_data = off
    # compute file layout
    pos = 24 + (src.kv_end - src.kv_start)
    for sp in specs:
        pos += 8 + len(sp["name"].encode()) + 4 + 8 * len(sp["dims"]) + 4 + 8
    data_start = (pos + align - 1) // align * align
    print(f"gguf: {len(specs)} tensors, data {total_data / 1e9:.3f} GB, total ~{(data_start + total_data) / 1e9:.3f} GB", flush=True)

    scales = load_file(str(pack / "scales.st"))
    emb = load_file(str(pack / "embedding.st"))
    head = load_file(str(pack / "head.st"))
    had = G.hadamard_matrix(512).to(torch.float32)

    def gen(sp):
        nm = sp["name"]
        if nm == "gtq_hadamard.weight":
            return had.contiguous().numpy().tobytes()
        if nm == "output_norm.weight":
            return head["model.language_model.norm.weight"].float().contiguous().numpy().tobytes()
        if nm == "token_embd.weight":
            k = "model.language_model.embed_tokens.weight"
            return aff_block_bytes(emb[k + ".q"], emb[k + ".s"], bits=3)
        if nm == "token_embd_d.weight":
            return emb["model.language_model.embed_tokens.weight.d"].float().contiguous().numpy().tobytes()
        if nm == "output.weight":
            k = "lm_head.weight"
            return aff_block_bytes(head[k + ".q"], head[k + ".s"], bits=4)
        if nm == "output_d.weight":
            return head["lm_head.weight.d"].float().contiguous().numpy().tobytes()
        # layer tensors
        if nm.startswith("blk."):
            rest = nm.split(".", 2)
            li = int(rest[1])
            tail = rest[2]  # e.g. attn_q.weight or attn_q_d.weight
            if tail.endswith("_norm.weight"):
                if tail == "attn_q_norm.weight":
                    return np.full((128,), np.float32(QK_SCALE), dtype=np.float32).tobytes()
                if tail == "attn_k_norm.weight":
                    return np.ones((128,), dtype=np.float32).tobytes()
                # centered norm -> 1 + param
                for pk, gn in NORM_GGUF.items():
                    if tail == gn + ".weight":
                        v = scales[f"{li}.{pk}.weight"].float() + 1.0
                        return v.to(torch.float32).contiguous().numpy().tobytes()
            if tail.endswith("_d.weight"):
                gn = tail[:-len("_d.weight")]
                for base, (gname, gtype, kind) in MATRIX_GGUF.items():
                    if gname == gn:
                        d = scales[f"{li}.{base}.weight.d"].float()
                        return d.to(torch.float32).contiguous().numpy().tobytes()
            for base, (gn, gtype, kind) in MATRIX_GGUF.items():
                if tail == gn + ".weight":
                    d = layer_data(li)
                    w = base + ".weight"
                    if kind == "ternary":
                        return ternary_block_bytes(d[w + ".q"], d[w + ".s"], d[w + ".r"],
                                                   perm_heads=N_HEADS if base == "self_attn.q_proj"
                                                   else (N_KV if base == "self_attn.k_proj" else 0))
                    if kind == "aff4":
                        return aff_block_bytes(d[w + ".q"], d[w + ".s"], bits=4,
                                               perm_heads=N_KV if base == "self_attn.k_proj" else 0)
                    # vproj
                    if li in protect:
                        return int8_block_bytes(d[w + ".q"], d[w + ".s"])
                    return aff_block_bytes(d[w + ".q"], d[w + ".s"], bits=4)
        raise KeyError(nm)

    # layer data cache
    cache = {}

    def layer_data(li):
        if li not in cache:
            if len(cache) > 2:
                cache.clear()
            d = load_file(str(pack / f"layer-{li:02d}.st"))
            d.update({k.split(".", 1)[1]: v for k, v in scales.items() if k.startswith(f"{li}.")})
            cache[li] = d
        return cache[li]


    with open(args.out, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<I", src.version))
        f.write(struct.pack("<Q", len(specs)))
        f.write(struct.pack("<Q", src.n_kv))
        # raw KV section copied from the source gguf
        mm = src._mm
        f.write(bytes(mm[src.kv_start:src.kv_end]))
        for sp in specs:
            nb = sp["name"].encode()
            f.write(struct.pack("<Q", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", len(sp["dims"])))
            f.write(struct.pack(f"<{len(sp['dims'])}Q", *sp["dims"]))
            f.write(struct.pack("<I", sp["type"]))
            f.write(struct.pack("<Q", sp["off"]))
        pad = data_start - f.tell()
        assert pad >= 0
        f.write(b"\x00" * pad)
        assert f.tell() == data_start
        written = 0
        for idx, sp in enumerate(specs):
            assert sp["off"] >= written
            if sp["off"] > written:
                f.write(b"\x00" * (sp["off"] - written))
                written = sp["off"]
            buf = gen(sp)
            assert len(buf) == sp["bytes"], (sp["name"], len(buf), sp["bytes"])
            f.write(buf)
            written += len(buf)
            if idx % 100 == 0:
                print(f"  {idx}/{len(specs)} {sp['name']} {time.time() - t0:.0f}s", flush=True)
    print(f"DONE {args.out} size={args.out.stat().st_size / 1e9:.3f}GB time={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
