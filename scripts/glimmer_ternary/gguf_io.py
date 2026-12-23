"""Minimal GGUF reader for the glimmer-ternary packer/eval (numpy + mmap).

Only what the packer needs: tensor table, metadata scalars, and decoding of
F32 / F16 / BF16 / Q8_0 / Q4_0 / Q4_K / Q6_K tensors.  Q8_0 is the normal
source for Auren-Flash; the other types exist so the same reader can score
already-quantized llama.cpp files.
"""
from __future__ import annotations

import mmap
import struct
from pathlib import Path

import numpy as np

GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q2_K = 10
GGML_Q8_0 = 8
GGML_BF16 = 30

_TYPE_SIZE = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    8: (32, 34),    # Q8_0
    10: (256, 84),  # Q2_K
    43: (128, 28),  # GTQ_T
    44: (64, 34),   # GTQ_A4
    45: (64, 26),   # GTQ_A3
    46: (64, 66),   # GTQ_I8
    30: (1, 2),     # BF16
}

_SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
               10: "<Q", 11: "<q", 12: "<d"}


class Gguf:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._f = open(self.path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.meta: dict = {}
        self.tensors: dict[str, dict] = {}
        self._parse()

    def close(self):
        self._mm.close()
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    # ── parsing ────────────────────────────────────────────────────────
    def _u32(self, off):
        return struct.unpack_from("<I", self._mm, off)[0]

    def _u64(self, off):
        return struct.unpack_from("<Q", self._mm, off)[0]

    def _string(self, off):
        n = self._u64(off)
        off += 8
        return self._mm[off:off + n].decode("utf-8", "replace"), off + n

    def _parse(self):
        mm = self._mm
        if mm[:4] != b"GGUF":
            raise ValueError("not a GGUF file")
        version = self._u32(4)
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}")
        n_tensors = self._u64(8)
        n_kv = self._u64(16)
        off = 24
        for _ in range(n_kv):
            key, off = self._string(off)
            vtype = self._u32(off)
            off += 4
            val, off = self._value(vtype, off)
            self.meta[key] = val
        self.version = version
        self.n_kv = n_kv
        self.kv_start = 24
        self.kv_end = off
        alignment = self.meta.get("general.alignment", 32)
        for _ in range(n_tensors):
            name, off = self._string(off)
            n_dims = self._u32(off)
            off += 4
            dims = struct.unpack_from(f"<{n_dims}Q", mm, off)
            off += 8 * n_dims
            gtype = self._u32(off)
            off += 4
            rel = self._u64(off)
            off += 8
            self.tensors[name] = {"dims": tuple(dims), "type": gtype, "rel": rel}
        self.tinfo_end = off
        self.alignment = alignment
        data_start = (off + alignment - 1) // alignment * alignment
        self.data_start = data_start
        for t in self.tensors.values():
            t["abs"] = data_start + t["rel"]
            bsize, tsize = _TYPE_SIZE[t["type"]]
            numel = int(np.prod(t["dims"]))
            t["bytes"] = (numel + bsize - 1) // bsize * tsize
            t["numel"] = numel

    def _value(self, vtype, off):
        if vtype in _SCALAR_FMT:
            fmt = _SCALAR_FMT[vtype]
            v = struct.unpack_from(fmt, self._mm, off)[0]
            return v, off + struct.calcsize(fmt)
        if vtype == 8:  # string
            return self._string(off)
        if vtype == 9:  # array
            etype = self._u32(off)
            count = self._u64(off + 4)
            off += 12
            if etype == 8:
                out = []
                for _ in range(count):
                    s, off = self._string(off)
                    out.append(s)
                return out, off
            fmt = _SCALAR_FMT[etype]
            sz = struct.calcsize(fmt)
            vals = struct.unpack_from(f"<{count}{fmt[1]}", self._mm, off)
            return list(vals), off + sz * count
        raise ValueError(f"unknown GGUF value type {vtype}")

    # ── tensor access ──────────────────────────────────────────────────
    @staticmethod
    def _decode_q2k_torch(buf, device):
        import torch
        nblk = buf.numel() // 84
        blk = buf.view(nblk, 84)
        d = blk[:, 80:82].contiguous().view(torch.float16).reshape(-1).float()
        dmin = blk[:, 82:84].contiguous().view(torch.float16).reshape(-1).float()
        scales = blk[:, :16].to(torch.int32)
        qs = blk[:, 16:80].to(torch.int32)
        out = torch.empty((nblk, 256), dtype=torch.float32, device=device)
        for outer in range(2):
            qso = qs[:, outer * 32:(outer + 1) * 32]
            for inner in range(4):
                is_ = outer * 8 + inner * 2
                sc1 = scales[:, is_]
                sc2 = scales[:, is_ + 1]
                dl1 = d * (sc1 & 15).float()
                ml1 = dmin * (sc1 >> 4).float()
                dl2 = d * (sc2 & 15).float()
                ml2 = dmin * (sc2 >> 4).float()
                shift = 2 * inner
                base = outer * 128 + inner * 32
                out[:, base:base + 16] = dl1[:, None] * ((qso[:, :16] >> shift) & 3).float() - ml1[:, None]
                out[:, base + 16:base + 32] = dl2[:, None] * ((qso[:, 16:32] >> shift) & 3).float() - ml2[:, None]
        return out.reshape(-1)

    def raw(self, name):
        t = self.tensors[name]
        return np.frombuffer(self._mm, dtype=np.uint8, count=t["bytes"], offset=t["abs"])

    def tensor_torch(self, name, device, dtype):
        """Decode a tensor on `device` with torch (fast for Q8_0 on CUDA)."""
        import torch
        t = self.tensors[name]
        dims = t["dims"]
        shape = tuple(reversed(dims))
        gtype = t["type"]
        buf = torch.from_numpy(self.raw(name)).to(device)
        if gtype == GGML_F32:
            w = buf.view(torch.float32)
        elif gtype == GGML_F16 and dtype == torch.float32:
            w = buf.view(torch.float16).float()
        elif gtype == GGML_F16:
            w = buf.view(torch.float16)
        elif gtype == GGML_BF16:
            w = buf.view(torch.int16).to(torch.int32).bitwise_left_shift(16).view(torch.float32)
        elif gtype == GGML_Q8_0:
            blk = buf.view(-1, 34)
            scale = blk[:, :2].contiguous().view(torch.float16).float()
            q = blk[:, 2:].contiguous().view(torch.int8).float()
            w = (q * scale).reshape(-1)
        elif gtype == GGML_Q2_K:
            w = self._decode_q2k_torch(buf, device)
        else:
            raise ValueError(f"unsupported ggml type {gtype} for {name}")
        return w.to(dtype).reshape(shape).contiguous()

    def tensor(self, name):
        """Decode a tensor to float32 numpy, shape [rows, cols] (GGUF dims reversed)."""
        t = self.tensors[name]
        dims = t["dims"]
        shape = tuple(reversed(dims))
        gtype = t["type"]
        buf = np.frombuffer(self._mm, dtype=np.uint8, count=t["bytes"], offset=t["abs"])
        if gtype == GGML_F32:
            w = buf.view("<f4")
        elif gtype == GGML_F16:
            w = buf.view("<f2").astype(np.float32)
        elif gtype == GGML_BF16:
            w = (buf.view("<u2").astype(np.uint32) << 16).view(np.float32)
        elif gtype == GGML_Q8_0:
            blk = buf.reshape(-1, 34)
            scale = blk[:, :2].copy().view("<f2").astype(np.float32)
            q = blk[:, 2:].view(np.int8).astype(np.float32)
            w = (q * scale).reshape(-1)
        else:
            raise ValueError(f"unsupported ggml type {gtype} for {name}")
        return np.ascontiguousarray(w.reshape(shape))
