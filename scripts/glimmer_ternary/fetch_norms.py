"""Fetch exact BF16 norm parameters for Auren-Flash from HF safetensors.

GGUF stores centered norms as (1 + param) in F32, which loses low bits of the
small centered value when subtracting 1.  This pulls the 4 per-layer centered
norms plus the final RMSNorm weight directly from the HF shards via HTTP range
requests and saves them to a .pt dict keyed by Puli-relative names:

  "N.input_layernorm.weight" etc. (centered params)
  "model.language_model.norm.weight" (final RMSNorm weight)
"""
import io
import json
import os
import struct
import sys
import urllib.request
from pathlib import Path

import torch

repo = "Zapdev-Labs/Auren-Flash"
revision = "main"
base_url = f"https://huggingface.co/{repo}/resolve/{revision}/"
token = os.environ.get("HF_TOKEN") or Path("/home/dih/.cache/huggingface/token").read_text().strip()
headers = {"Authorization": f"Bearer {token}"}


def get_range(url, start, end):
    import subprocess
    return subprocess.run(["curl", "-sL", "-H", f"Authorization: Bearer {token}",
                           "-r", f"{start}-{end}", url],
                          capture_output=True, check=True, timeout=180).stdout


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/dih/auren/norms.pt")
    index = json.loads(get_range(base_url + "model.safetensors.index.json", 0, 10_000_000))
    wm = index["weight_map"]
    layers = 52
    want = {}
    for i in range(layers):
        for nm in ("input_layernorm", "post_attention_layernorm",
                   "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            want[f"model.language_model.layers.{i}.{nm}.weight"] = f"{i}.{nm}.weight"
    want["model.language_model.norm.weight"] = "model.language_model.norm.weight"

    hdr_cache = {}
    result = {}
    for full, short in want.items():
        shard = wm[full]
        url = base_url + shard
        if shard not in hdr_cache:
            # safetensors header: 8-byte little-endian length, then JSON
            first = get_range(url, 0, 7)
            n = struct.unpack("<Q", first)[0]
            blob = get_range(url, 0, 8 + n - 1)
            hdr_cache[shard] = (json.loads(blob[8:].decode()), 8 + n)
        hdr, base = hdr_cache[shard]
        e = hdr[full]
        assert e["dtype"] == "BF16", (full, e["dtype"])
        s, en = e["data_offsets"]
        raw = get_range(url, base + s, base + en - 1)
        assert len(raw) == en - s == 6656 * 2
        u16 = torch.frombuffer(bytearray(raw), dtype=torch.uint16).to(torch.int32) << 16
        result[short] = u16.view(torch.float32).to(torch.bfloat16)
        if len(result) % 32 == 0:
            print("fetched", len(result), flush=True)
    torch.save(result, out)
    print("saved", out, len(result))


if __name__ == "__main__":
    main()
