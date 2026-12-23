"""Unit tests for the glimmer-ternary-v2 codec (CPU, synthetic data)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import format as G


def test_fwht_matches_hadamard_matrix():
    torch.manual_seed(0)
    x = torch.randn(4, 1024)
    H = G.hadamard_matrix(512)
    ref = (x.reshape(-1, 512) @ H).reshape_as(x)
    out = G.rot(x)
    assert (out - ref).abs().max() < 1e-5


def test_trit_packing_roundtrip_and_limits():
    torch.manual_seed(1)
    t = torch.randint(-1, 2, (12345,), dtype=torch.int8)
    q = G.pack_trits(t)
    assert q.numel() == (12345 + 4) // 5
    assert int(q.max()) < 243  # 5 base-3 digits
    back = G.unpack_trits(q, 12345)
    assert torch.equal(back.to(torch.int8), t)


def test_rope_row_permutation():
    torch.manual_seed(2)
    w = torch.arange(2 * 128 * 3, dtype=torch.float32).reshape(2 * 128, 3)
    p = G.permute_rope_rows(w, 2)
    # gguf row i holds hf row (i // 2) + 64 * (i % 2) within each head
    for h in range(2):
        for i in range(128):
            hf_row = h * 128 + (i // 2) + 64 * (i % 2)
            assert torch.equal(p[h * 128 + i], w[hf_row])
    assert torch.equal(G.unpermute_rope_rows(p, 2), w)


def test_ternary_encode_roundtrip():
    torch.manual_seed(3)
    m, k = 123, 1024
    W = torch.randn(m, k) * 0.01
    d = G.make_d(k, "t")
    enc = G.encode_ternary(W, d, "t", iters=3, chunk_rows=64)
    assert enc["q"].numel() == (m * k + 4) // 5
    assert tuple(enc["s"].shape) == (m, k // 128)
    assert tuple(enc["g"].shape) == (m, k // 64)
    assert tuple(enc["r"].shape) == (m, 1)
    assert enc["g"].unique().numel() == 1  # constant gain byte
    dec = G.decode_ternary(enc, "t", d, chunk_rows=640)
    rel = ((dec - W).norm() / W.norm()).item()
    assert rel < 0.46, rel
    # chunked decode (rows not a multiple of 5) must match full decode
    dec_full = G.decode_ternary(enc, "t", d, chunk_rows=1235)
    assert (dec - dec_full).abs().max() < 1e-6


def test_affine_and_int8_roundtrip():
    torch.manual_seed(4)
    m, k = 77, 512
    W = torch.randn(m, k) * 0.01
    d = G.make_d(k, "a")
    for bits, bound in ((3, 0.25), (4, 0.12)):
        enc = G.encode_affine(W, d, bits, chunk_rows=32)
        assert enc["q"].numel() == m * (k * bits // 8)
        dec = G.decode_affine(enc, d, bits, chunk_rows=16)
        rel = ((dec - W).norm() / W.norm()).item()
        assert rel < bound, (bits, rel)
    enc = G.encode_int8(W, d, chunk_rows=32)
    dec = G.decode_int8(enc, d, chunk_rows=16)
    assert ((dec - W).norm() / W.norm()).item() < 0.01


def test_d_is_deterministic_and_unit():
    a = G.make_d(6656, "0.mlp.gate_proj.weight")
    b = G.make_d(6656, "0.mlp.gate_proj.weight")
    assert torch.equal(a, b)
    assert torch.all(a.abs() == 1)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
