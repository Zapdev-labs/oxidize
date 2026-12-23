"""Verify a GTQ GGUF against the glimmer-ternary-v2 pack it was built from."""
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import format as G
from gguf_io import Gguf

pack = Path(sys.argv[1])
gguf_path = Path(sys.argv[2])
g = Gguf(gguf_path)
scales = load_file(str(pack / "scales.st"))
emb = load_file(str(pack / "embedding.st"))
head = load_file(str(pack / "head.st"))

GTQ_T, GTQ_A4, GTQ_A3, GTQ_I8 = 43, 44, 45, 46


def row_bytes(t):
    dims = t["dims"]
    return t["bytes"] // dims[1] if len(dims) > 1 else t["bytes"]


def decode_gtq(name):
    t = g.tensors[name]
    dims = t["dims"]
    K = dims[0]
    M = int(np.prod(dims[1:])) if len(dims) > 1 else 1
    buf = np.frombuffer(g._mm, dtype=np.uint8, count=t["bytes"], offset=t["abs"])
    tp = t["type"]
    if tp == GTQ_T:
        blk = buf.reshape(M, K // 128, 28)
        q = blk[:, :, :26]
        sc = blk[:, :, 26:28].copy().view("<f2").astype(np.float32).reshape(M, K // 128)
        out = torch.empty((M, K), dtype=torch.float32)
        # decode trits per 128 block (simple python loop on small tensors only)
        tb = torch.from_numpy(q.copy())
        pow3 = torch.tensor([1, 3, 9, 27, 81])
        dig = torch.stack([(tb[..., :25] // m) % 3 for m in (1, 3, 9, 27, 81)], -1)
        dig = dig.reshape(M, K // 128, 125)
        d3 = torch.stack([(tb[..., 25] // m) % 3 for m in (1, 3, 9)], -1)
        digs = torch.cat([dig, d3], dim=-1).float() - 1.0
        out = (digs * torch.from_numpy(sc)[:, :, None]).reshape(M, K)
        return out
    if tp == GTQ_A4:
        blk = buf.reshape(M, K // 64, 34)
        q = torch.from_numpy(blk[:, :, :32].copy())
        sc = torch.from_numpy(blk[:, :, 32:34].copy().view("<f2").astype(np.float32).reshape(M, K // 64))
        c = torch.stack([(q & 15), (q >> 4)], -1).reshape(M, K // 64, 64).float()
        return ((c - 7.5) * sc.unsqueeze(-1)).reshape(M, K)
    if tp == GTQ_A3:
        blk = buf.reshape(M, K // 64, 26)
        q = blk[:, :, :24].copy()
        sc = torch.from_numpy(blk[:, :, 24:26].copy().view("<f2").astype(np.float32).reshape(M, K // 64))
        a = torch.from_numpy(q).reshape(M, K // 64, 8, 3).to(torch.int32)
        y = a[..., 0] | (a[..., 1] << 8) | (a[..., 2] << 16)
        c = torch.stack([(y >> (3 * i)) & 7 for i in range(8)], -1).reshape(M, K // 64, 64).float()
        return ((c - 3.5) * sc.unsqueeze(-1)).reshape(M, K)
    if tp == GTQ_I8:
        blk = buf.reshape(M, K // 64, 66)
        q = torch.from_numpy(blk[:, :, :64].copy().view(np.int8)).float()
        sc = torch.from_numpy(blk[:, :, 64:66].copy().view("<f2").astype(np.float32).reshape(M, K // 64))
        return (q * sc.unsqueeze(-1)).reshape(M, K)
    raise ValueError(tp)


def check_layer(li):
    d = G.load_layer(pack, li, scales)
    errs = {}
    for base, gn, kind in [
            ("self_attn.q_proj", "attn_q", "ternary"),
            ("self_attn.k_proj", "attn_k", "aff4"),
            ("self_attn.v_proj", "attn_v", "vproj"),
            ("self_attn.o_proj", "attn_output", "ternary"),
            ("self_attn.gate_proj", "attn_gate", "ternary"),
            ("mlp.gate_proj", "ffn_gate", "ternary"),
            ("mlp.up_proj", "ffn_up", "ternary"),
            ("mlp.down_proj", "ffn_down", "ternary")]:
        w = base + ".weight"
        wp = decode_gtq(f"blk.{li}.{gn}.weight")
        # side tensor d
        dg = torch.from_numpy(g.tensor(f"blk.{li}.{gn}_d.weight")) if False else None
        t = g.tensors[f"blk.{li}.{gn}_d.weight"]
        dvec = torch.from_numpy(np.frombuffer(g._mm, dtype="<f4", count=t["numel"], offset=t["abs"]).copy())
        dp = d[w + ".d"].float()
        assert (dvec - dp).abs().max().item() == 0.0, f"d mismatch {li} {base}"
        # unpacked weight: rot(Wp) * d
        w_eff = G.rot(wp) * dvec
        ref = G.dequant_matrix(d, base)
        if base == "self_attn.q_proj":
            # gguf rows are permuted; unpermute rows of w_eff before compare
            raise_if = True
            w_eff = G.unpermute_rope_rows(w_eff, 32)
        elif base == "self_attn.k_proj":
            w_eff = G.unpermute_rope_rows(w_eff, 2)
        rel = ((w_eff - ref).norm() / ref.norm()).item()
        errs[base] = rel
        assert rel < 2e-3, (li, base, rel)
    # norms
    for pk, gn in [("input_layernorm", "attn_norm"), ("post_attention_layernorm", "post_attention_norm"),
                   ("pre_feedforward_layernorm", "ffn_norm"), ("post_feedforward_layernorm", "post_ffw_norm")]:
        t = g.tensors[f"blk.{li}.{gn}.weight"]
        v = torch.from_numpy(np.frombuffer(g._mm, dtype="<f4", count=t["numel"], offset=t["abs"]).copy())
        ref = scales[f"{li}.{pk}.weight"].float() + 1.0
        assert (v - ref).abs().max().item() == 0.0, (li, gn)
    return errs


print("checking layers 0, 20, 51 ...")
for li in (0, 20, 51):
    e = check_layer(li)
    print(" layer", li, "rel_err", {k: round(v, 6) for k, v in e.items()})

# embedding rows (sample)
t = g.tensors["token_embd.weight"]
K = t["dims"][0]
V = t["dims"][1]
buf = np.frombuffer(g._mm, dtype=np.uint8, count=t["bytes"], offset=t["abs"])
row_bytes = K // 64 * 26
ids = [198, 319, 14138, 132193, 7, 200000]
rows = []
for i in ids:
    rb = torch.from_numpy(buf[i * row_bytes:(i + 1) * row_bytes].copy()).reshape(K // 64, 26)
    q = rb[:, :24].reshape(K // 64, 8, 3).to(torch.int32)
    y = q[..., 0] | (q[..., 1] << 8) | (q[..., 2] << 16)
    c = torch.stack([(y >> (3 * j)) & 7 for j in range(8)], -1).reshape(K // 64, 64).float()
    sc = rb[:, 24:26].contiguous().view(torch.float16).float().reshape(-1)
    rows.append(((c - 3.5) * sc.unsqueeze(-1)).reshape(K))
Wp = torch.stack(rows)
dt = g.tensors["token_embd_d.weight"]
dvec = torch.from_numpy(np.frombuffer(g._mm, dtype="<f4", count=dt["numel"], offset=dt["abs"]).copy())
W_eff = G.rot(Wp) * dvec
ref_ids = torch.tensor(ids)
q = emb["model.language_model.embed_tokens.weight.q"][ref_ids].reshape(len(ids), -1, 3).to(torch.int32)
yb = q[..., 0] | (q[..., 1] << 8) | (q[..., 2] << 16)
codes = torch.stack([(yb >> (3 * j)) & 7 for j in range(8)], -1).reshape(len(ids), K)
ref = G.rot(((codes.float() - 3.5).reshape(len(ids), -1, 64) *
             emb["model.language_model.embed_tokens.weight.s"][ref_ids].float().unsqueeze(-1)).reshape(len(ids), K)) \
      * emb["model.language_model.embed_tokens.weight.d"].float()
rel = ((W_eff - ref).norm() / ref.norm()).item()
print("embed rows rel_err", rel)
assert rel < 2e-3

# output head sample rows
t = g.tensors["output.weight"]
K = t["dims"][0]
V = t["dims"][1]
buf = np.frombuffer(g._mm, dtype=np.uint8, count=t["bytes"], offset=t["abs"])
row_bytes = K // 64 * 34
rows = []
for i in ids:
    rb = torch.from_numpy(buf[i * row_bytes:(i + 1) * row_bytes].copy()).reshape(K // 64, 34)
    q = rb[:, :32]
    c = torch.stack([(q & 15), (q >> 4)], -1).reshape(K // 64, 64).float()
    sc = rb[:, 32:34].contiguous().view(torch.float16).float().reshape(-1)
    rows.append(((c - 7.5) * sc.unsqueeze(-1)).reshape(K))
Wp = torch.stack(rows)
dt = g.tensors["output_d.weight"]
dvec = torch.from_numpy(np.frombuffer(g._mm, dtype="<f4", count=dt["numel"], offset=dt["abs"]).copy())
W_eff = G.rot(Wp) * dvec
hq = head["lm_head.weight.q"][ref_ids].reshape(len(ids), -1, 32)
c = torch.stack([(hq & 15), (hq >> 4)], -1).reshape(len(ids), K).float()
ref = G.rot(((c - 7.5).reshape(len(ids), -1, 64) *
             head["lm_head.weight.s"][ref_ids].float().unsqueeze(-1)).reshape(len(ids), K)) \
      * head["lm_head.weight.d"].float()
rel = ((W_eff - ref).norm() / ref.norm()).item()
print("head rows rel_err", rel)
assert rel < 2e-3

# final norm + hadamard
t = g.tensors["output_norm.weight"]
v = torch.from_numpy(np.frombuffer(g._mm, dtype="<f4", count=t["numel"], offset=t["abs"]).copy())
assert torch.equal(v, head["model.language_model.norm.weight"].float())
t = g.tensors["gtq_hadamard.weight"]
H = torch.from_numpy(np.frombuffer(g._mm, dtype="<f4", count=512 * 512, offset=t["abs"]).reshape(512, 512).copy())
assert (H - G.hadamard_matrix(512)).abs().max().item() == 0.0
print("norms + hadamard exact; tensor count", len(g.tensors))
print("VERIFY OK")
