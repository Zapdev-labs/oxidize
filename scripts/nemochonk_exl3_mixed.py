#!/usr/bin/env python3
"""Build an experimental mixed EXL3 variant without recalibrating every expert.

Start with the pinned stock 3.12-bpw artifact, remove its packed representations
for every published edited matrix, and insert the staged Derisked weights at
their native effective precision. This reuses stock calibration for unchanged
matrices; it is not the result of a fresh whole-model Derisked calibration.
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil

from nemochonk_stage import Output, load_json, read_checkpoint, stage, write_shard
from nemochonk_tensor_map import NANO_PATTERN, NATIVE_REVISION, plan_tensor


HF_INDEX = "model.safetensors.index.json"
STOCK_REVISION = "055d6a47dde637ea07d7debb9c35d49fe718ce53"
EDIT_COUNTS = {
    "dsa_wo_mxfp8": 6, "gdp_wo_bf16": 20,
    "routed_up_bf16": 21, "shared_w2_mxfp8": 21,
}
EXL3_MEMBERS = {"trellis", "mul1", "suh", "svh"}


def source_keys(receipt):
    verified = receipt["verification"]
    if (verified["status"], verified["total_keys"], verified["edited_weights_verified"],
            verified["qscales_pow2_verified"]) != ("PASS", 60861, 68, 27):
        raise ValueError("unexpected DWM verification receipt")
    actual = dict.fromkeys(EDIT_COUNTS, 0)
    targets = {}
    for edit in receipt["per_tensor"]:
        source = edit["key"]
        family = edit["family"]
        actual[family] += 1
        if source in targets:
            raise ValueError(f"duplicate receipt key: {source}")
        targets[source] = family.endswith("mxfp8")
    if actual != EDIT_COUNTS:
        raise ValueError(f"unexpected edit family counts: {actual}")
    return targets


def replacements(targets, staged, stock):
    drop = set()
    additions = {}
    group_members = {}
    for name in stock:
        prefix, _, member = name.rpartition(".")
        group_members.setdefault(prefix, set()).add(member)

    for native, has_scale in targets.items():
        key = plan_tensor(native, NANO_PATTERN).key
        prefix = key.removesuffix(".weight")
        members = group_members.get(prefix, set())
        if members != EXL3_MEMBERS:
            raise ValueError(f"{prefix}: unexpected stock EXL3 members: {sorted(members)}")
        drop.update(f"{prefix}.{member}" for member in members)
        weight = staged[key]
        expected = "F8_E4M3" if has_scale else "BF16"
        if weight.dtype != expected or len(weight.shape) != 2:
            raise ValueError(f"{key}: expected a staged {expected} matrix")
        rows, cols = weight.shape
        if rows % 32 or cols % 32:
            raise ValueError(f"{key}: weight dimensions do not match EXL3 tile alignment")
        if stock[f"{prefix}.suh"].shape != (cols,) or stock[f"{prefix}.svh"].shape != (rows,):
            raise ValueError(f"{key}: Derisked and stock matrix dimensions differ")
        output_shard = stock[f"{prefix}.trellis"].shard
        new_entries = additions.setdefault(output_shard, {})
        new_entries[key] = weight
        if has_scale:
            scale_key = f"{prefix}.weight_scale"
            scale = staged[scale_key]
            if scale.dtype != "U8" or scale.shape != (rows, cols // 32):
                raise ValueError(f"{scale_key}: invalid 1x32 E8M0 grid")
            new_entries[scale_key] = scale
    return drop, additions


def never_pack(*_):
    raise AssertionError("mixed assembly only copies already staged bytes")


def export_patch(staged_dir, receipt_path, patch_dir):
    """Extract only the edited weights for transfer to the quantization host."""
    sources = read_checkpoint(staged_dir, HF_INDEX)
    selected = {}
    for native, has_scale in source_keys(load_json(receipt_path)).items():
        key = plan_tensor(native, NANO_PATTERN).key
        selected[key] = sources[key]
        if has_scale:
            scale = key.removesuffix(".weight") + ".weight_scale"
            selected[scale] = sources[scale]
    patch_dir.mkdir()
    shard = "derisked-edits.safetensors"
    entries = [Output(key, t, t.dtype, t.shape, t.size) for key, t in selected.items()]
    with ExitStack() as stack:
        streams = {shard: stack.enter_context((staged_dir / shard).open("rb"))
                   for shard in {t.shard for t in selected.values()}}
        keys, size = write_shard(patch_dir / shard, entries, streams, never_pack)
    (patch_dir / HF_INDEX).write_text(json.dumps(
        {"metadata": {"total_size": size}, "weight_map": dict.fromkeys(keys, shard)}
    ) + "\n", encoding="utf-8")
    for name in ("config.json", "tekken.json", "LICENSE.md"):
        shutil.copyfile(staged_dir / name, patch_dir / name)


def build(native, receipt_path, staged_dir, stock_dir, output_dir):
    sources = load_json(staged_dir / "config.json")
    stock_config = load_json(stock_dir / "config.json")
    qconfig = stock_config["quantization_config"]
    if qconfig["quant_method"] != "exl3" or qconfig["bits"] != 3.12:
        raise ValueError("requires the pinned stock 3.12-bpw EXL3 artifact")
    stock_config.pop("quantization_config")
    stock_config.pop("auto_map", None)
    if stock_config != sources:
        raise ValueError("stock EXL3 configuration and staged Derisked architecture do not match")

    staged = read_checkpoint(staged_dir, HF_INDEX)
    stock = read_checkpoint(stock_dir, HF_INDEX)
    drop, additions = replacements(source_keys(load_json(receipt_path)), staged, stock)

    # Prefix the stream table rather than moving or sharing either input's files.
    # stage() requires all source paths to resolve beneath one input directory.
    import tempfile
    from dataclasses import replace

    def output(name, t, origin):
        tensor = replace(t, shard=f"{origin}-{t.shard}")
        return Output(name, tensor, tensor.dtype, tensor.shape, tensor.size)

    outputs = {}
    for name, t in stock.items():
        if name not in drop:
            outputs.setdefault(t.shard, []).append(output(name, t, "stock"))
    for shard, tensors in additions.items():
        outputs.setdefault(shard, []).extend(output(name, t, "edited") for name, t in tensors.items())
    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=".nemochonk-inputs-") as directory:
        stream_root = Path(directory)
        for label, root, weight_map in (("stock", stock_dir, stock), ("edited", staged_dir, staged)):
            for shard in {t.shard for t in weight_map.values()}:
                (stream_root / f"{label}-{shard}").symlink_to((root / shard).resolve())
        for name in ("tekken.json", "LICENSE.md"):
            shutil.copyfile(native / name, stream_root / name)
        sources["quantization_config"] = qconfig
        stage(stream_root, stock_dir, output_dir, sources, outputs, never_pack)
    provenance = {
        "native_revision": NATIVE_REVISION,
        "stock_exl3_revision": STOCK_REVISION,
        "method": "stock EXL3 calibration for unchanged matrices; native precision for DWM edited matrices",
        "replaced_matrices": sorted(source_keys(load_json(receipt_path))),
        "fresh_derisked_calibration": False,
    }
    (output_dir / "oxidize_derisked_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    patch = commands.add_parser("export-edits", help="extract the edited matrices for transfer")
    assemble = commands.add_parser("assemble", help="assemble the experimental mixed weights")
    for cmd, names in ((patch, ("staged", "receipt", "output")),
                       (assemble, ("native", "receipt", "staged", "stock", "output"))):
        for key in names:
            cmd.add_argument(key, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "export-edits":
            export_patch(args.staged, args.receipt, args.output)
        else:
            build(args.native, args.receipt, args.staged, args.stock, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Mixed EXL3 export failed: {error}\n")


if __name__ == "__main__":
    main()
