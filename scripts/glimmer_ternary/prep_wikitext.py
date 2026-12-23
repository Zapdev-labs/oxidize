"""Prepare WikiText-2 raw test token windows for eval_ppl.py.

Downloads the test parquet via the HF datasets-server URL, tokenizes the raw
text with the model's tokenizer (no special tokens), and writes
[n_windows, 512] int32 arrays (one with BOS prepended, one without).
"""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
tok_path = sys.argv[2] if len(sys.argv) > 2 else "/home/dih/auren/meta/tokenizer.json"
n_windows = 32
ctx = 512
info = subprocess.check_output(
    ["hf", "datasets", "parquet", "Salesforce/wikitext", "--subset", "wikitext-2-raw-v1",
     "--split", "test", "--format", "json"]).decode()
url = json.loads(info)[0]["url"]
print("fetch", url)
raw = urllib.request.urlopen(url).read()
tbl = pq.read_table(__import__("io").BytesIO(raw), columns=["text"])
text = "\n".join(tbl["text"].to_pylist())
print("chars", len(text))
tok = Tokenizer.from_file(tok_path)
ids = tok.encode(text, add_special_tokens=False).ids
print("tokens", len(ids), "first", ids[:8])
arr = np.array(ids[: n_windows * ctx], dtype=np.int32).reshape(n_windows, ctx)
out.mkdir(parents=True, exist_ok=True)
np.save(out / "wiki_test_nobos.npy", arr)
bos = 200000
arr_b = np.array(([bos] + ids)[: n_windows * ctx], dtype=np.int32).reshape(n_windows, ctx)
np.save(out / "wiki_test_bos.npy", arr_b)
print("saved", arr.shape)
