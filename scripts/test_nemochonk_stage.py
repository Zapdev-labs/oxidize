import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from nemochonk_stage import INDEX, plan_outputs, read_checkpoint, read_shard, write_shard


def fixture(path, records):
    index = {}
    payload = bytearray()
    for name, (dtype, shape, values) in records.items():
        index[name] = dict(dtype=dtype, shape=shape,
                           data_offsets=[len(payload), len(payload) + len(values)])
        payload.extend(values)
    header = json.dumps(index).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


class StagingTests(unittest.TestCase):
    def test_mixed_dtypes_and_cross_shard_scales(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            first, second = root / "one.safetensors", root / "two.safetensors"
            dense = b"\x80\x3f" * 32
            packed = b"\x12" * 16
            fixture(first, {
                "linear.weight": ("BF16", [1, 32], dense),
                "expert.weight": ("U8", [1, 16], packed),
            })
            f32_scale = struct.pack("<f", 1.0)
            fixture(second, {
                "expert.weight_scale": ("U8", [1, 1], b"\x7f"),
                "linear.qscale_weight": ("F32", [1, 1], f32_scale),
            })
            weight_map = {k: p.name for p in (first, second) for k in read_shard(p)}
            (root / INDEX).write_text(json.dumps({"weight_map": weight_map}))
            src = read_checkpoint(root)
            plan = plan_outputs(src, "M", lambda name, _: "model." + name.replace("qscale_weight", "weight_scale"))
            self.assertEqual(list(plan), [first.name, second.name])
            from nemochonk_mxfp8 import pack_mxfp8

            output = root / "out.safetensors"
            with first.open("rb") as a, second.open("rb") as b:
                streams = {first.name: a, second.name: b}
                write_shard(output, plan[first.name], streams, pack_mxfp8)
                scales_out = root / "scales.safetensors"
                write_shard(scales_out, plan[second.name], streams, pack_mxfp8)
            meta = read_shard(output) | read_shard(scales_out)
            for key, (dtype, expected) in {
                "model.linear.weight": ("F8_E4M3", b"\x38" * 32),
                "model.linear.weight_scale": ("U8", b"\x7f"),
                "model.expert.weight": ("U8", packed),
                "model.expert.weight_scale": ("U8", b"\x7f"),
            }.items():
                t = meta[key]
                payload = (root / t.shard).read_bytes()
                self.assertEqual((t.dtype, payload[t.offset:t.offset + t.size]), (dtype, expected))

    def test_rejects_unsafe_or_inconsistent_index(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            index = root / INDEX
            index.write_text('{"weight_map": {"w": "../outside.safetensors"}}')
            with self.assertRaisesRegex(ValueError, "shard filename"):
                read_checkpoint(root)
            shard = root / "weights.safetensors"
            fixture(shard, {"extra": ("F32", [1], b"\0" * 4)})
            index.write_text('{"weight_map": {"w": "weights.safetensors"}}')
            with self.assertRaisesRegex(ValueError, "disagrees with index"):
                read_checkpoint(root)

    def test_rejects_collision_and_orphan(self):
        with TemporaryDirectory() as root:
            p = Path(root) / "one.safetensors"
            fixture(p, {"a": ("BF16", [1], b"\0\0"), "b": ("BF16", [1], b"\0\0")})
            with self.assertRaisesRegex(ValueError, "duplicate"):
                plan_outputs(read_shard(p), "M", lambda *_: "same")
            fixture(p, {"x.qscale_weight": ("F32", [1], b"\0" * 4)})
            with self.assertRaisesRegex(ValueError, "not paired"):
                plan_outputs(read_shard(p), "M", lambda name, _: name)

    def test_rejects_truncated_weights(self):
        with TemporaryDirectory() as root:
            p = Path(root) / "one.safetensors"
            fixture(p, {"w": ("F32", [1], b"\0" * 4)})
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "payload size"):
                read_shard(p)


if __name__ == "__main__":
    unittest.main()
