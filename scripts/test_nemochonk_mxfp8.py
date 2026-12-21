import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nemochonk_mxfp8 import pack_mxfp8


def bf16(values):
    return b"".join(struct.pack("<f", value)[2:] for value in values)


class PackMxfp8Tests(unittest.TestCase):
    def test_known_e4m3fn_bytes(self):
        weights = bf16([
            0.0, -0.0, 2**-10, -(2**-10), 2**-9, -(2**-9), 3 / 1024, 5 / 1024,
            15 / 1024, 2**-6, 1, -1, 1.0546875, 1.0625, 1.0703125, 1.1875,
            -1.0625, -1.1875, 2, -2, 256, 400, 432, 448, 464, 512, -512, -448,
            2**-100, -(2**-100), 2**100, -(2**100),
        ])
        expected = bytes.fromhex(
            "00 80 00 80 01 81 02 02 08 08 38 b8 38 38 39 3a "
            "b8 ba 40 c0 78 7c 7e 7e 7e 7e fe fe 00 80 7e fe"
        )

        self.assertEqual(
            pack_mxfp8(weights, struct.pack("<f", 1), (1, 32), (1, 1)),
            (expected, b"\x7f", (1, 1)),
        )

    def test_scales_are_per_row_and_per_32_columns_in_source_order(self):
        weights = memoryview(bf16([1] * 128))
        scales = bytearray(struct.pack("<4f", 0.5, 1, 2, 4))
        expected = b"\x40" * 32 + b"\x38" * 32 + b"\x30" * 32 + b"\x28" * 32

        self.assertEqual(
            pack_mxfp8(weights, scales, [2, 64], [2, 2]),
            (expected, b"\x7e\x7f\x80\x81", (2, 2)),
        )

    def test_extreme_scale_exponents_and_bf16_subnormals(self):
        # Positive/negative minimum subnormal BF16, positive/negative maximum BF16.
        weights = struct.pack("<4H", 0x0001, 0x8001, 0x7F7F, 0xFF7F) * 16
        scales = struct.pack("<2I", 0x00800000, 0x7F000000)
        expected = b"\x04\x84\x7e\xfe" * 8 + b"\x00\x80\x40\xc0" * 8

        self.assertEqual(
            pack_mxfp8(weights, scales, (1, 64), (1, 2)),
            (expected, b"\x01\xfe", (1, 2)),
        )

    def test_rejects_invalid_shapes(self):
        for shape, scale_shape in [
            ((32,), (1, 1)),
            ((1, 32, 1), (1, 1)),
            ((True, 32), (1, 1)),
            (b"\x01\x20", (1, 1)),
            ((1, 32.0), (1, 1)),
            ((0, 32), (1, 1)),
            ((1, 32), (1, -1)),
            ((1, 32), ()),
            ((1, 16), (1, 1)),
            ((2, 32), (1, 1)),
            ((1, 64), (1, 1)),
        ]:
            with self.subTest(shape=shape, scale_shape=scale_shape):
                with self.assertRaises(ValueError):
                    pack_mxfp8(b"\0" * 64, struct.pack("<f", 1), shape, scale_shape)

    def test_rejects_invalid_buffers(self):
        weights, scales = b"\0" * 64, struct.pack("<f", 1)
        for weight_input, scale_input in [
            (weights[:-1], scales),
            (weights + b"\0", scales),
            (weights, b"\x7f"),
            (weights, scales + b"\0"),
            (memoryview(bytes(128))[::2], scales),
            (64, scales),
        ]:
            with self.subTest(weight=weight_input, scale=scale_input):
                with self.assertRaises(ValueError):
                    pack_mxfp8(weight_input, scale_input, (1, 32), (1, 1))

    def test_rejects_invalid_scale_values(self):
        for bits in [0, 0x80000000, 0xBF800000, 0x3FC00000, 0x00400000, 0x7F800000, 0x7FC00000]:
            with self.subTest(bits=hex(bits)):
                with self.assertRaisesRegex(ValueError, "positive normal F32 powers of two"):
                    pack_mxfp8(b"\0" * 64, struct.pack("<I", bits), (1, 32), (1, 1))

    def test_rejects_nonfinite_bf16_weights(self):
        for bits in [0x7F80, 0xFF80, 0x7FC0, 0x7F81]:
            with self.subTest(bits=hex(bits)):
                with self.assertRaisesRegex(ValueError, "finite BF16"):
                    pack_mxfp8(
                        b"\0" * 62 + struct.pack("<H", bits), struct.pack("<f", 1), (1, 32), (1, 1)
                    )


if __name__ == "__main__":
    unittest.main()
