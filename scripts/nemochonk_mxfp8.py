"""Pack NemoChonk Nano Derisked's BF16 + F32 tensors as native MXFP8."""

from collections.abc import Sequence
from functools import cache
from math import ldexp
from operator import index
from struct import pack, unpack

import numpy as np

_BLOCK_SIZE = 32
_BLOCKS_PER_CHUNK = (1 << 20) // _BLOCK_SIZE


def _matrix_shape(shape: Sequence[int], name: str) -> tuple[int, int]:
    error = f"{name} must have two positive integer dimensions"
    if (
        not isinstance(shape, Sequence)
        or isinstance(shape, (str, bytes, bytearray, memoryview))
        or len(shape) != 2
    ):
        raise ValueError(error)
    rows, columns = shape
    if isinstance(rows, (bool, np.bool_)) or isinstance(columns, (bool, np.bool_)):
        raise ValueError(error)
    try:
        rows, columns = index(rows), index(columns)
    except TypeError as exc:
        raise ValueError(error) from exc
    if rows <= 0 or columns <= 0:
        raise ValueError(error)
    return rows, columns


def _checked_buffer(payload: object, size: int, name: str) -> memoryview:
    try:
        buffer = memoryview(payload).cast("B")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a contiguous bytes-like buffer") from exc
    if buffer.nbytes != size:
        raise ValueError(f"{name} must have {size} bytes, got {buffer.nbytes}")
    return buffer


@cache
def _fp8_lookup() -> np.ndarray:
    """Map the high 16 FP32 bits to clamped, nearest-even E4M3FN bytes."""
    # Positive encodings 0x00..0x7e are monotonic; 0x7f is NaN.
    values = [ldexp(code, -9) for code in range(8)]
    values.extend(ldexp(8 + (code & 7), (code >> 3) - 10) for code in range(8, 127))
    thresholds = []
    for lower, (left, right) in enumerate(zip(values, values[1:])):
        # Each midpoint is exactly representable in BF16. Round up at a tie
        # only if the upper encoding has an even low bit.
        midpoint_bits = unpack("<I", pack("<f", (left + right) / 2))[0] >> 16
        thresholds.append(midpoint_bits + int(lower % 2 == 0))
    positive = np.searchsorted(thresholds, np.arange(0x8000), side="right").astype(np.uint8)
    return np.concatenate((positive, positive | 0x80))


def pack_mxfp8(
    weight_bytes: object,
    scale_bytes: object,
    shape: Sequence[int],
    scale_shape: Sequence[int],
) -> tuple[bytes, bytes, tuple[int, int]]:
    """Return row-major E4M3FN weights, E8M0 scale bytes, and their grid shape.

    Expects contiguous, little-endian BF16 weights and F32 qscale_weight
    values. The Derisked source has one scale per group of 32 columns within
    each row. Invalid shapes, buffers, weights, and scales raise ValueError.

    Matches the native loader at mistral/Mistral5-NemoChonk-Preview commit
    16916ca8d880553d3fa46e40715654c1b6d2f2c3 (nvidia/model.py:133–181).
    """
    rows, columns = _matrix_shape(shape, "weight shape")
    scale_rows, scale_columns = _matrix_shape(scale_shape, "scale shape")
    if rows != scale_rows or columns != _BLOCK_SIZE * scale_columns:
        raise ValueError("MXFP8 scale grid must cover 1x32 weight blocks")

    weight_buffer = _checked_buffer(weight_bytes, rows * columns * 2, "BF16 weights")
    scale_buffer = _checked_buffer(scale_bytes, scale_rows * scale_columns * 4, "F32 scales")
    scale_bits = np.frombuffer(scale_buffer, dtype="<u4")
    exponents = (scale_bits >> 23) & 0xFF
    if np.any((scale_bits & 0x807FFFFF) != 0) or np.any((exponents == 0) | (exponents == 255)):
        raise ValueError("MXFP8 scales must be positive normal F32 powers of two")

    weights = np.frombuffer(weight_buffer, dtype="<u2").reshape(-1, _BLOCK_SIZE)
    scales = scale_bits.view("<f4")
    lookup = _fp8_lookup()
    output = np.empty(weights.shape, dtype=np.uint8)
    for start in range(0, scales.size, _BLOCKS_PER_CHUNK):
        end = start + _BLOCKS_PER_CHUNK
        bits = weights[start:end]
        if np.any((bits & 0x7F80) == 0x7F80):
            raise ValueError("MXFP8 weights must be finite BF16")
        weight_f32 = (bits.astype(np.uint32) << 16).view(np.float32)
        with np.errstate(over="ignore", under="ignore"):
            weight_f32 /= scales[start:end, None]
        # Scaling by a power of two preserves the BF16 significand wherever
        # FP8 has nonzero finite values. FP32 overflow and underflow already
        # lie in the saturation and zero regions of the table, respectively.
        output[start:end] = lookup[weight_f32.view(np.uint32) >> 16]

    return output.tobytes(), exponents.astype(np.uint8).tobytes(), (scale_rows, scale_columns)
