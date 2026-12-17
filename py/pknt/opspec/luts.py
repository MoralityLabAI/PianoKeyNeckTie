"""Deterministic 16-bit LogUp LUT bundle generator and loader (`lut_bundle_v0_1.bin`).

Binary layout (524,304 bytes total, little-endian):
  - Header (16 bytes): magic b"PKNTLUT1" (8B) | version u32 (=1) | num_tables u32 (=4)
  - Table 0 (131,072 B): range_u16              (65536 x i16)
  - Table 1 (131,072 B): silu_q4_12             (65536 x i16, indexed by u16 bitcast of i16 Q4.12)
  - Table 2 (131,072 B): rmsnorm_inv_sqrt_q4_12 (65536 x i16, indexed by unsigned Q4.12 mean_sq)
  - Table 3 (131,072 B): softmax_exp_q4_12      (65536 x i16, indexed by unsigned Q4.12 delta >= 0)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pknt.opspec.hashing import blake3_hex

LUT_MAGIC = b"PKNTLUT1"
LUT_VERSION = 1
LUT_NUM_TABLES = 4
LUT_ENTRIES = 65536
LUT_HEADER_FMT = "<8sII"
LUT_HEADER_SIZE = struct.calcsize(LUT_HEADER_FMT)
LUT_TOTAL_BYTES = LUT_HEADER_SIZE + LUT_NUM_TABLES * LUT_ENTRIES * 2


@dataclass(frozen=True)
class LutBundle:
    range_u16: np.ndarray
    silu_q4_12: np.ndarray
    rmsnorm_inv_sqrt_q4_12: np.ndarray
    softmax_exp_q4_12: np.ndarray
    digest: str


def build_lut_bundle_bytes() -> tuple[bytes, LutBundle]:
    """Deterministically builds the 4 x 65536 i16 LogUp tables in canonical float64 -> int16."""
    u16_idx = np.arange(LUT_ENTRIES, dtype=np.uint16)

    range_u16 = u16_idx.view(np.int16).copy()

    signed_x = u16_idx.view(np.int16).astype(np.float64) / 4096.0
    silu_f = signed_x / (1.0 + np.exp(-signed_x))
    silu_q4_12 = np.clip(np.rint(silu_f * 4096.0), -32768, 32767).astype("<i2")

    msq_f = u16_idx.astype(np.float64) / 4096.0
    inv_rms_f = 1.0 / np.sqrt(msq_f + 1e-5)
    rmsnorm_inv_sqrt_q4_12 = np.clip(np.rint(inv_rms_f * 4096.0), 0, 32767).astype("<i2")

    delta_f = u16_idx.astype(np.float64) / 4096.0
    exp_f = np.exp(-delta_f)
    softmax_exp_q4_12 = np.clip(np.rint(exp_f * 4096.0), 0, 4096).astype("<i2")

    header = struct.pack(LUT_HEADER_FMT, LUT_MAGIC, LUT_VERSION, LUT_NUM_TABLES)
    payload = (
        header
        + range_u16.astype("<i2").tobytes()
        + silu_q4_12.tobytes()
        + rmsnorm_inv_sqrt_q4_12.tobytes()
        + softmax_exp_q4_12.tobytes()
    )
    assert len(payload) == LUT_TOTAL_BYTES
    digest = blake3_hex(payload)
    bundle = LutBundle(
        range_u16=range_u16.astype(np.int16),
        silu_q4_12=silu_q4_12.astype(np.int16),
        rmsnorm_inv_sqrt_q4_12=rmsnorm_inv_sqrt_q4_12.astype(np.int16),
        softmax_exp_q4_12=softmax_exp_q4_12.astype(np.int16),
        digest=digest,
    )
    return payload, bundle


def load_lut_bundle(path: Path) -> LutBundle:
    raw = path.read_bytes()
    if len(raw) != LUT_TOTAL_BYTES:
        raise ValueError(f"Invalid LUT bundle length {len(raw)} != {LUT_TOTAL_BYTES}")
    magic, version, num_tables = struct.unpack(LUT_HEADER_FMT, raw[:LUT_HEADER_SIZE])
    if magic != LUT_MAGIC or version != LUT_VERSION or num_tables != LUT_NUM_TABLES:
        raise ValueError(f"Invalid LUT header: magic={magic!r}, version={version}, tables={num_tables}")
    arr = np.frombuffer(raw, dtype="<i2", offset=LUT_HEADER_SIZE).reshape(LUT_NUM_TABLES, LUT_ENTRIES)
    return LutBundle(
        range_u16=arr[0].copy(),
        silu_q4_12=arr[1].copy(),
        rmsnorm_inv_sqrt_q4_12=arr[2].copy(),
        softmax_exp_q4_12=arr[3].copy(),
        digest=blake3_hex(raw),
    )
