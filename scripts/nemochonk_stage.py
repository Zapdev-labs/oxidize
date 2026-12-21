#!/usr/bin/env python3
"""Stream a native NemoChonk checkpoint into ExLlamaV3's conversion input.

This is CPU staging, not EXL3 quantization. Supply the four native shards, their
index and params.json, plus metadata from the matching stock EXL3 release.
No model weights, Python modules or EXL3 settings are copied from that release.
Start with --plan to validate names and estimate the destination size.
"""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile


ARCH = "NemoChonkForConditionalGeneration"
INDEX = "consolidated.safetensors.index.json"
TOKENIZER_ASSETS = (
    "tokenizer.json", "tokenizer_config.json", "generation_config.json",
    "chat_template.jinja", "preprocessor_config.json",
)
MAX_HEADER = 100_000_000
COPY_CHUNK = 4 * 1024 * 1024
DTYPE_SIZE = {
    "BF16": 2, "F16": 2, "F32": 4, "I16": 2, "I32": 4,
    "I64": 8, "I8": 1, "U8": 1, "F8_E4M3": 1,
}


@dataclass(frozen=True)
class Tensor:
    shard: str
    offset: int
    size: int
    dtype: str
    shape: tuple


@dataclass(frozen=True)
class Output:
    name: str
    source: Tensor
    dtype: str
    shape: tuple
    size: int
    scale: Tensor | None = None
    scale_name: str | None = None
    scale_shape: tuple = ()


def no_duplicates(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=no_duplicates)


def tensor_size(shape, dtype):
    size = DTYPE_SIZE[dtype]
    if not isinstance(shape, (tuple, list)) or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError(f"invalid shape: {shape}")
    for n in shape:
        size *= n
    return size


def read_shard(path):
    with path.open("rb") as fin:
        prefix = fin.read(8)
        if len(prefix) != 8 or not 0 < (header_size := struct.unpack("<Q", prefix)[0]) <= MAX_HEADER:
            raise ValueError(f"invalid SafeTensors header size: {path}")
        raw = fin.read(header_size)
        if len(raw) != header_size:
            raise ValueError(f"truncated header: {path}")
    base = 8 + header_size
    records = json.loads(raw, object_pairs_hook=no_duplicates)
    records.pop("__metadata__", None)
    tensors = {}
    for key, record in records.items():
        dtype = record["dtype"]
        if dtype not in DTYPE_SIZE:
            raise ValueError(f"{key}: unsupported source dtype {dtype}")
        shape = record["shape"]
        start, end = record["data_offsets"]
        nbytes = tensor_size(shape, dtype)
        if type(start) is not int or type(end) is not int or start < 0 or end - start != nbytes:
            raise ValueError(f"{key}: invalid tensor offsets")
        tensors[key] = Tensor(path.name, base + start, nbytes, dtype, tuple(shape))
    expected = base
    for tensor in sorted(tensors.values(), key=lambda t: t.offset):
        if tensor.offset != expected:
            raise ValueError(f"overlapping tensors or gap in {path.name}")
        expected += tensor.size
    if expected != path.stat().st_size:
        raise ValueError(f"payload size mismatch in {path.name}")
    return tensors


def read_checkpoint(root, index_name=INDEX):
    index = load_json(root / index_name)["weight_map"]
    if not index:
        raise ValueError("empty source index")
    tensors = {}
    for shard in sorted(set(index.values())):
        if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"invalid shard filename: {shard!r}")
        for name, tensor in read_shard(root / shard).items():
            if index.get(name) != shard or name in tensors:
                raise ValueError(f"{name}: shard header disagrees with index")
            tensors[name] = tensor
    if missing := index.keys() - tensors.keys():
        raise ValueError(f"{len(missing)} indexed tensors missing, e.g. {min(missing)}")
    return tensors


def staged_config(source, reference):
    native = load_json(source / "params.json")
    config = load_json(reference / "config.json")
    text = config["text_config"]
    pattern = native["hybrid_layer_pattern"]
    if config["architectures"] != [ARCH] or len(pattern) != native["n_layers"]:
        raise ValueError("unexpected model architecture or native layer count")
    existing = [
        (text["hybrid_layer_pattern"], pattern),
        (text["num_hidden_layers"], sum(letter in "M*" for letter in pattern)),
        (text["hidden_size"], native["dim"]),
        (text["head_dim"], native["head_dim"]),
        (text["intermediate_size"], native["hidden_dim"]),
        (text["num_attention_heads"], native["n_heads"]),
        (text["num_key_value_heads"], native["n_kv_heads"]),
        (text["rms_norm_eps"], native["norm_eps"]),
        (text["vocab_size"], native["vocab_size"]),
        (text["tie_word_embeddings"], native["tied_embeddings"]),
        (text["max_position_embeddings"], native["max_position_embeddings"]),
        (text["moe_num_experts"], native["moe"]["num_experts"]),
        (text["moe_num_experts_per_tok"], native["moe"]["num_experts_per_tok"]),
        (text["moe_expert_hidden_dim"], native["moe"]["expert_hidden_dim"]),
        (text["moe_expert_latent_dim"], native["moe"]["expert_latent_dim"]),
        (text["moe_num_shared_experts"], native["moe"]["num_shared_experts"]),
        (text["moe_routed_scale"], native["moe"]["routed_scale"]),
        (text["moe_shortcut_pos1"], native["moe"]["shortcut_moe_pos1"]),
        (text["moe_expert_latent_rms_norm"], native["moe"]["expert_latent_rms_norm"]),
        (text["mtp_num_hidden_layers"], native["mtp"]["n_layers"]),
        (text["mtp_depth"], native["mtp"]["depth"]),
        (text["mtp_is_moe"], native["mtp"]["is_moe"]),
        (text["mtp_shortcut_moe"], native["mtp"]["shortcut_moe"]),
        (text["ffn_type"], native["ffn_type"]),
        (text["dsa_topk"], native["dsa"]["topk"]),
        (text["wide_residual_num_streams"], native["residual"]["wide_residual"]["num_residuals"]),
    ]
    for key in ("n_qk_heads", "n_v_heads", "qk_head_dim", "v_head_dim", "conv_kernel_size", "num_householder"):
        existing.append((text["gdp_" + key], native["gdp"][key]))
    for key in ("hidden_size", "image_size", "num_hidden_layers", "num_attention_heads", "patch_size"):
        existing.append((config["vision_config"][key], native["vision_encoder"][key]))
    if not all(a == b for a, b in existing):
        raise ValueError("reference metadata does not match the native model dimensions")
    config.pop("quantization_config", None)
    config.pop("auto_map", None)  # ExLlamaV3 implements the architecture itself.
    for filename in TOKENIZER_ASSETS:
        if not (reference / filename).is_file():
            raise ValueError(f"missing reference asset: {filename}")
    def sha(path):
        with path.open("rb") as fin:
            return hashlib.file_digest(fin, "sha256").digest()
    if sha(source / "tekken.json") != sha(reference / "tekken.json"):
        raise ValueError("reference tokenizer doesn't match native Tekken")
    return pattern, config


def plan_outputs(tensors, pattern, map_tensor):
    outputs = {}
    used = set()
    consumed_scales = set()
    for name, source in tensors.items():
        if name.endswith(".qscale_weight"):
            continue
        dest = map_tensor(name, pattern)
        if not dest or not isinstance(dest, str):
            raise ValueError(f"{name}: no destination tensor name")
        scale = None
        scale_name = None
        scale_shape = ()
        dtype, size = source.dtype, source.size
        if name.endswith(".weight"):
            native_scale_name = name.removesuffix(".weight") + ".qscale_weight"
            if native_scale_name in tensors:
                native_scale = tensors[native_scale_name]
                if source.dtype == "BF16" and native_scale.dtype == "F32":
                    if len(source.shape) != 2 or source.shape[1] % 32:
                        raise ValueError(f"{name}: invalid weight shape for MXFP8")
                    scale_shape = (source.shape[0], source.shape[1] // 32)
                    if tensor_size(scale_shape, "F32") != native_scale.size:
                        raise ValueError(f"{name}: incompatible weight and scale shapes")
                    scale, dtype, size = native_scale, "F8_E4M3", source.size // 2
                    scale_name = dest.removesuffix(".weight") + ".weight_scale"
                    consumed_scales.add(native_scale_name)
        entry = Output(dest, source, dtype, source.shape, size, scale, scale_name, scale_shape)
        if dest in used or (scale is not None and (not scale_name or scale_name in used or scale_name == dest)):
            raise ValueError(f"{name}: duplicate or missing destination in {dest}")
        used.add(dest)
        if scale is not None:
            used.add(scale_name)
        outputs.setdefault(source.shard, []).append(entry)

    # MXFP4 expert metadata is already named .weight_scale and took the
    # ordinary byte-copy path. Every .qscale_weight is native MXFP8.
    for name in tensors:
        if name.endswith(".qscale_weight") and name not in consumed_scales:
            raise ValueError(f"{name}: scale not paired with a supported weight")
    return outputs


def output_header(entries):
    offset = 0
    index = {"__metadata__": {"format": "pt"}}
    for entry in entries:
        index[entry.name] = dict(dtype=entry.dtype, shape=entry.shape,
                                 data_offsets=[offset, offset + entry.size])
        offset += entry.size
        if entry.scale is not None:
            size = tensor_size(entry.scale_shape, "U8")
            index[entry.scale_name] = dict(dtype="U8", shape=entry.scale_shape,
                                           data_offsets=[offset, offset + size])
            offset += size
    raw = json.dumps(index, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw, index, offset


def read_exact(fin, offset, size):
    fin.seek(offset)
    payload = fin.read(size)
    if len(payload) != size:
        raise ValueError("source tensor truncated during staging")
    return payload


def write_shard(path, entries, streams, pack):
    header, index, payload_size = output_header(entries)
    with path.open("xb") as fout:
        fout.write(header)
        for entry in entries:
            tensor = entry.source
            fin = streams[tensor.shard]
            if entry.scale is None:
                for pos in range(0, tensor.size, COPY_CHUNK):
                    fout.write(read_exact(fin, tensor.offset + pos, min(COPY_CHUNK, tensor.size - pos)))
                continue
            scale = entry.scale
            scalef = streams[scale.shard]
            weight_bytes = read_exact(fin, tensor.offset, tensor.size)
            scale_bytes = read_exact(scalef, scale.offset, scale.size)
            values, scales, dims = pack(weight_bytes, scale_bytes, tensor.shape, scale.shape)
            if (tuple(dims) != entry.scale_shape or len(scales) != tensor_size(dims, "U8")
                    or len(values) != entry.size):
                raise ValueError(f"{entry.name}: packed output disagrees with staging plan")
            fout.write(values)
            fout.write(scales)
    index.pop("__metadata__")
    return index.keys(), payload_size


def stage(source, reference, dest, config, outputs, pack):
    if dest.exists():
        raise FileExistsError(f"refusing to overwrite {dest}")
    total_bytes = sum(len(h) + n for h, _, n in map(output_header, outputs.values()))
    metadata_bytes = sum((reference / k).stat().st_size for k in TOKENIZER_ASSETS)
    metadata_bytes += sum((source / k).stat().st_size for k in ("tekken.json", "LICENSE.md"))
    if shutil.disk_usage(dest.parent).free < total_bytes + metadata_bytes + 64 * 1024**2:
        raise ValueError("insufficient space for staged shards and metadata")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".nemochonk-") as scratch, ExitStack() as stack:
        tmp = Path(scratch) / "model"
        tmp.mkdir()
        shards = {t.shard for entries in outputs.values() for entry in entries
                  for t in (entry.source, entry.scale) if t is not None}
        streams = {shard: stack.enter_context((source / shard).open("rb")) for shard in shards}
        weight_map = {}
        total = 0
        for i, entries in enumerate(outputs.values(), 1):
            shard = f"model-{i:05d}-of-{len(outputs):05d}.safetensors"
            keys, payload_size = write_shard(tmp / shard, entries, streams, pack)
            weight_map.update(dict.fromkeys(keys, shard))
            total += payload_size
            print(f"Staged {shard} ({payload_size:,} bytes)", flush=True)
        (tmp / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        index = {"metadata": {"total_size": total}, "weight_map": weight_map}
        (tmp / "model.safetensors.index.json").write_text(json.dumps(index) + "\n", encoding="utf-8")
        for name in TOKENIZER_ASSETS:
            shutil.copyfile(reference / name, tmp / name)
        for name in ("tekken.json", "LICENSE.md"):
            shutil.copyfile(source / name, tmp / name)
        if dest.exists():
            raise FileExistsError(f"refusing to overwrite {dest}")
        tmp.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("reference_metadata", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--plan", action="store_true", help="validate without writing weights")
    args = parser.parse_args()
    if not args.plan and args.output is None:
        parser.error("output is required unless using --plan")
    try:
        from nemochonk_tensor_map import plan_tensor

        pattern, config = staged_config(args.source, args.reference_metadata)
        inputs = read_checkpoint(args.source)
        outputs = plan_outputs(inputs, pattern,
                               lambda name, pattern: plan_tensor(name, pattern, split_experts=True).key)
        sizes = [output_header(entries) for entries in outputs.values()]
        print(f"{len(inputs):,} source tensors, "
              f"{sum(len(index) - 1 for _, index, _ in sizes):,} planned output tensors, "
              f"{sum(len(h) + n for h, _, n in sizes):,} shard bytes", flush=True)
        if not args.plan:
            from nemochonk_mxfp8 import pack_mxfp8

            stage(args.source, args.reference_metadata, args.output, config, outputs, pack_mxfp8)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Staging failed: {error}\n")


if __name__ == "__main__":
    main()
