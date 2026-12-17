"""BW0-V4 `QuantGate` and unified `LowRank-IR` compiler for Goodfire VPD and Tinker KL0 LoRA.

Compiles float checkpoints (JAX `param-decomp` or PyTorch/safetensors) into fixed-point
`LowRank-IR` (`Q1.7` int8 dense weights, `Q4.12` int16 VPD/LoRA factors, exact `int32`
residual `Delta`, `Q4.16` int32 Platonic bridge) while failing closed on:
  - mixed-dtype checkpoints (e.g., mixed float16 / bfloat16 / float32),
  - non-finite weights (NaN / Inf),
  - forbidden `--attention-impl auto`,
  - missing `_rowshuf0` / `doc_ids` staging metadata,
  - accumulator headroom violations (`|v| > 2^50`),
  - VPD exact faithfulness violations (`U^T V + Delta != (W_down << s_v)`),
  - float-vs-fixed quantization drift above contract threshold.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from pknt.opspec.hashing import blake3_hex
from pknt.opspec.luts import build_lut_bundle_bytes
from pknt.opspec.m0_block import MAX_ABS_ACCUMULATOR, rescale_euclid_i64


class QuantGateError(ValueError):
    """Fail-closed error emitted by BW0-V4 QuantGate."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"FAIL-CLOSED [{code}]: {message}")
        self.code = code


@dataclass(frozen=True)
class LowRankFactorBlock:
    """Unified LowRank-IR factor container shared by VPD (U, V, Delta) and Tinker LoRA (A, B)."""

    kind: Literal["vpd", "tinker_lora"]
    name: str
    u_q4_12: np.ndarray  # int16 (rank, d_out)
    v_q4_12: np.ndarray  # int16 (rank, d_in)
    delta_i32: np.ndarray | None  # int32 (d_out, d_in) for VPD; None for pure LoRA
    s_v: int = 12


@dataclass(frozen=True)
class QuantGateReport:
    status: Literal["QUANT_GATE_PASS"]
    source_dtype: str
    max_weight_rel_frob_drift_fp: int
    delta_frobenius_ratio_fp: int
    vpd_exact_faithfulness_max_err: int
    weights_bin_blake3: str
    blocks_compiled: list[str]


def _check_uniform_float_dtype(tensors: dict[str, np.ndarray]) -> str:
    """Rejects mixed-dtype float checkpoints and non-finite entries (BW0-V4)."""
    float_dtypes: set[str] = set()
    for name, arr in tensors.items():
        if not isinstance(arr, np.ndarray):
            raise QuantGateError("INVALID_TENSOR", f"tensor {name} is not an ndarray")
        if np.issubdtype(arr.dtype, np.floating):
            float_dtypes.add(str(arr.dtype))
            if not np.all(np.isfinite(arr)):
                raise QuantGateError("NON_FINITE_WEIGHTS", f"tensor {name} contains NaN or Inf")
    if not float_dtypes:
        raise QuantGateError("NO_FLOAT_TENSORS", "checkpoint contains no floating-point weights")
    if len(float_dtypes) > 1:
        raise QuantGateError(
            "MIXED_DTYPE_CHECKPOINT",
            f"mixed floating-point dtypes rejected fail-closed: {sorted(float_dtypes)}",
        )
    return next(iter(float_dtypes))


def quantize_dense_q1_7(arr: np.ndarray) -> np.ndarray:
    """Quantizes a float dense weight matrix to exact Q1.7 (`int8`, scale = 128)."""
    scaled = np.rint(arr.astype(np.float64) * 128.0)
    return np.clip(scaled, -128, 127).astype("<i1")


def quantize_factor_q4_12(arr: np.ndarray) -> np.ndarray:
    """Quantizes a float VPD or Tinker LoRA factor matrix to Q4.12 (`int16`, scale = 4096)."""
    scaled = np.rint(arr.astype(np.float64) * 4096.0)
    return np.clip(scaled, -32768, 32767).astype("<i2")


def quantize_bridge_q4_16(arr: np.ndarray) -> np.ndarray:
    """Quantizes a float Platonic bridge matrix to Q4.16 (`int32`, scale = 65536)."""
    scaled = np.rint(arr.astype(np.float64) * 65536.0)
    if np.max(np.abs(scaled)) > (1 << 19) - 1:
        raise QuantGateError("BRIDGE_RANGE_OVERFLOW", "Q4.16 bridge exceeds 20-bit signed range")
    return scaled.astype("<i4")


def compile_tinker_lora_block(
    name: str,
    lora_a_float: np.ndarray,
    lora_b_float: np.ndarray,
    scale_alpha: float = 1.0,
) -> LowRankFactorBlock:
    """Compiles a Tinker KL0 LoRA adapter `(A, B)` into the unified `LowRank-IR` container.

    Conventions:
      - `lora_a_float`: `(rank, d_in)` -> quantized to `v_q4_12`
      - `lora_b_float`: `(d_out, rank)` -> transposed to `(rank, d_out)` and quantized to `u_q4_12`
    """
    _check_uniform_float_dtype({"lora_a": lora_a_float, "lora_b": lora_b_float})
    rank = int(lora_a_float.shape[0])
    if lora_b_float.shape[1] != rank:
        raise QuantGateError(
            "LORA_SHAPE_MISMATCH",
            f"LoRA A shape {lora_a_float.shape} incompatible with B shape {lora_b_float.shape}",
        )
    s_root = math.sqrt(max(scale_alpha, 0.0) / max(1, rank))
    v_q = quantize_factor_q4_12(lora_a_float.astype(np.float64) * s_root)
    u_q = quantize_factor_q4_12(lora_b_float.T.astype(np.float64) * s_root)
    return LowRankFactorBlock(
        kind="tinker_lora",
        name=name,
        u_q4_12=u_q,
        v_q4_12=v_q,
        delta_i32=None,
        s_v=12,
    )


def run_quant_gate_and_export(
    float_checkpoint: dict[str, np.ndarray],
    vpd_active_mask: np.ndarray,
    pgd_bank: np.ndarray,
    tokens: np.ndarray,
    doc_ids: np.ndarray,
    dataset_ref: str,
    eos_token_id: int,
    out_dir: Path,
    attention_impl: str = "xla",
    max_weight_drift_fp: int = 500,
    max_delta_frobenius_ratio_fp: int = 1500,
    s_v: int = 12,
    lora_adapters: dict[str, tuple[np.ndarray, np.ndarray, float]] | None = None,
) -> QuantGateReport:
    """Enforces BW0-V4 QuantGate on a float checkpoint and exports a pinned LowRank-IR fixture.

    The exported directory is directly consumable by `pknt-cli prove`, `pknt-cli witness-dump`,
    and `python -m pknt.bw0.harness verify` with exact `diff_max == 0`.
    """
    if attention_impl not in ("flash", "xla"):
        raise QuantGateError(
            "FORBIDDEN_AUTO_ATTENTION",
            f"--attention-impl must be 'flash' or 'xla' (never 'auto'), got {attention_impl!r}",
        )
    if not dataset_ref.endswith("_rowshuf0"):
        raise QuantGateError(
            "INVALID_ROWSHUF_CONTRACT",
            f"dataset_ref must end with '_rowshuf0', got {dataset_ref!r}",
        )
    if doc_ids.shape != tokens.shape:
        raise QuantGateError(
            "INVALID_ROWSHUF_CONTRACT",
            f"doc_ids shape {doc_ids.shape} != tokens shape {tokens.shape}",
        )

    source_dtype = _check_uniform_float_dtype(float_checkpoint)

    required = [
        "W_embed", "W_q", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down",
        "vpd_U", "vpd_V", "bridge_P_k", "bridge_R", "bridge_mu_A",
    ]
    missing = [k for k in required if k not in float_checkpoint]
    if missing:
        raise QuantGateError("MISSING_TENSORS", f"checkpoint missing required tensors: {missing}")

    dense_names = ["W_embed", "W_q", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down"]
    q_dense: dict[str, np.ndarray] = {}
    max_drift_fp = 0
    for name in dense_names:
        f_arr = float_checkpoint[name].astype(np.float64)
        q_arr = quantize_dense_q1_7(f_arr)
        q_dense[name] = q_arr
        deq = q_arr.astype(np.float64) / 128.0
        num = float(np.linalg.norm(f_arr - deq))
        den = max(float(np.linalg.norm(f_arr)), 1e-9)
        drift_fp = math.ceil(10_000.0 * (num / den))
        max_drift_fp = max(max_drift_fp, drift_fp)

    if max_drift_fp > max_weight_drift_fp:
        raise QuantGateError(
            "QUANT_DRIFT_EXCEEDED",
            f"float-to-Q1.7 relative Frobenius drift {max_drift_fp} fp > cap {max_weight_drift_fp} fp",
        )

    # Quantize VPD factors (U, V) and compute exact integer Delta = (W_down << s_v) - U^T V.
    # Notice W_down is in Q1.7 (scale 2^7) and U*V is in Q8.24 (scale 2^(7+s_v) = 2^19), so
    # float U, V satisfy U_f^T V_f ~ W_down_f -> scale each factor by sqrt(2^(7 + s_v)) = 2^9.5
    # OR if caller already scaled factors in Q4.12 / raw units, scale by 2^((7+s_v)/2).
    # We detect canonical float units: W_down_f ~ U_f^T V_f -> (W_down_i8 << s_v) ~ 2^(7+s_v) W_down_f.
    uv_scale = math.sqrt(float(1 << (7 + s_v)))
    u_q = np.clip(
        np.rint(float_checkpoint["vpd_U"].astype(np.float64) * uv_scale), -32768, 32767
    ).astype("<i2")
    v_q = np.clip(
        np.rint(float_checkpoint["vpd_V"].astype(np.float64) * uv_scale), -32768, 32767
    ).astype("<i2")

    approx = np.matmul(u_q.astype(np.int64).T, v_q.astype(np.int64), dtype=np.int64)
    w_down_scaled = q_dense["W_down"].astype(np.int64) << s_v
    delta_i64 = w_down_scaled - approx
    if int(np.max(np.abs(delta_i64))) > MAX_ABS_ACCUMULATOR or int(np.max(np.abs(delta_i64))) >= (1 << 31):
        raise QuantGateError("HEADROOM_VIOLATION", "vpd_Delta exceeds int32 / 2^50 headroom")
    delta_i32 = delta_i64.astype("<i4")

    # Verify BW0-V1 exact integer faithfulness
    max_err = int(np.max(np.abs((approx + delta_i32.astype(np.int64)) - w_down_scaled)))
    if max_err != 0:
        raise QuantGateError("VPD_FAITHFULNESS_VIOLATION", f"exact faithfulness error={max_err}")

    delta_frob_sq = int(np.sum(delta_i64 * delta_i64))
    wdown_sq = max(1, int(np.sum(w_down_scaled * w_down_scaled)))
    delta_frob_fp = min(10_000, math.ceil(10_000.0 * math.sqrt(delta_frob_sq / wdown_sq)))
    if delta_frob_fp > max_delta_frobenius_ratio_fp:
        raise QuantGateError(
            "DELTA_FROBENIUS_CAP_EXCEEDED",
            f"Delta Frobenius ratio {delta_frob_fp} fp > cap {max_delta_frobenius_ratio_fp} fp",
        )

    # Quantize Platonic bridge to Q4.16 and compute exact fused M_A = rescale(R @ P_k, 16)
    p_k_q = quantize_bridge_q4_16(float_checkpoint["bridge_P_k"])
    r_q = quantize_bridge_q4_16(float_checkpoint["bridge_R"])
    mu_a_q = np.clip(np.rint(float_checkpoint["bridge_mu_A"].astype(np.float64) * 4096.0), -32768, 32767).astype("<i4")
    m_a_i64, _ = rescale_euclid_i64(
        np.matmul(r_q.astype(np.int64), p_k_q.astype(np.int64), dtype=np.int64), 16
    )
    m_a_q = m_a_i64.astype("<i4")

    # Compile any optional Tinker KL0 LoRA adapters into unified LowRank-IR blocks
    compiled_blocks = ["vpd:W_down"]
    extra_lora_tensors: list[tuple[str, str, np.ndarray]] = []
    if lora_adapters:
        for lora_name, (la, lb, alpha) in sorted(lora_adapters.items()):
            blk = compile_tinker_lora_block(lora_name, la, lb, scale_alpha=alpha)
            compiled_blocks.append(f"tinker_lora:{lora_name}")
            extra_lora_tensors.append((f"lora_{lora_name}_U", "i16", blk.u_q4_12))
            extra_lora_tensors.append((f"lora_{lora_name}_V", "i16", blk.v_q4_12))

    # Pack and write pinned LowRank-IR fixture directory
    out_dir.mkdir(parents=True, exist_ok=True)
    lut_bytes, lut_bundle = build_lut_bundle_bytes()
    (out_dir / "lut_bundle_v0_1.bin").write_bytes(lut_bytes)

    def _pack(items: list[tuple[str, str, np.ndarray]]) -> tuple[bytes, list[dict]]:
        buf = bytearray()
        entries: list[dict] = []
        for nm, dt, arr in items:
            raw = np.ascontiguousarray(arr).tobytes()
            off = len(buf)
            buf.extend(raw)
            entries.append(
                {
                    "name": nm,
                    "dtype": dt,
                    "shape": [int(s) for s in arr.shape],
                    "byte_offset": off,
                    "byte_len": len(raw),
                    "blake3": blake3_hex(raw),
                }
            )
        return bytes(buf), entries

    weight_items: list[tuple[str, str, np.ndarray]] = [
        ("W_embed", "i8", q_dense["W_embed"]),
        ("W_q", "i8", q_dense["W_q"]),
        ("W_k", "i8", q_dense["W_k"]),
        ("W_v", "i8", q_dense["W_v"]),
        ("W_o", "i8", q_dense["W_o"]),
        ("W_gate", "i8", q_dense["W_gate"]),
        ("W_up", "i8", q_dense["W_up"]),
        ("W_down", "i8", q_dense["W_down"]),
        ("vpd_U", "i16", u_q),
        ("vpd_V", "i16", v_q),
        ("vpd_Delta", "i32", delta_i32),
        ("vpd_active_mask", "u8", np.ascontiguousarray(vpd_active_mask, dtype="<u1")),
        ("pgd_bank", "u8", np.ascontiguousarray(pgd_bank, dtype="<u1")),
        ("bridge_P_k", "i32", p_k_q),
        ("bridge_R", "i32", r_q),
        ("bridge_mu_A", "i32", mu_a_q),
        ("bridge_M_A", "i32", m_a_q),
    ] + extra_lora_tensors

    weights_bytes, weight_entries = _pack(weight_items)
    (out_dir / "m0_weights_lowrank_ir.bin").write_bytes(weights_bytes)

    tok_bytes, tok_entries = _pack(
        [
            ("tokens", "i32", np.ascontiguousarray(tokens, dtype="<i4")),
            ("doc_ids", "i32", np.ascontiguousarray(doc_ids, dtype="<i4")),
        ]
    )
    (out_dir / "m0_tokens_rowshuf0.bin").write_bytes(tok_bytes)

    num_rows, seq_len = int(tokens.shape[0]), int(tokens.shape[1])
    vocab_size, d = int(q_dense["W_embed"].shape[0]), int(q_dense["W_embed"].shape[1])
    d_ff = int(q_dense["W_gate"].shape[0])
    vpd_k = int(u_q.shape[0])
    bridge_k = int(p_k_q.shape[0])

    rs_obj = {
        "dataset_ref": dataset_ref,
        "seed": 0,
        "num_rows": num_rows,
        "row_width": seq_len,
        "has_doc_ids": True,
        "eos_token_id": eos_token_id,
        "bos_policy": "none",
        "tokens_bin_blake3": blake3_hex(tok_bytes),
    }
    rs_text = json.dumps(rs_obj, indent=2)
    (out_dir / "row_shuffle.json").write_text(rs_text, encoding="utf-8", newline="\n")

    meta = {
        "schema_version": "pknt_m0_fixture/0.1",
        "seed": 0,
        "d": d,
        "d_ff": d_ff,
        "n_heads": 4,
        "d_head": d // 4,
        "window_size": 8,
        "vocab_size": vocab_size,
        "vpd_k": vpd_k,
        "active_b": int(np.sum(vpd_active_mask)),
        "bridge_k": bridge_k,
        "num_rows": num_rows,
        "seq_len": seq_len,
        "pgd_bank_size": int(pgd_bank.shape[0]),
        "delta_scale_shift_s_v": s_v,
        "hook_layer": 0,
        "eos_token_id": eos_token_id,
        "delta_frobenius_ratio_fp": delta_frob_fp,
        "lut_bundle_filename": "lut_bundle_v0_1.bin",
        "lut_bundle_blake3": lut_bundle.digest,
        "weights_bin_filename": "m0_weights_lowrank_ir.bin",
        "weights_bin_blake3": blake3_hex(weights_bytes),
        "tokens_bin_filename": "m0_tokens_rowshuf0.bin",
        "tokens_bin_blake3": blake3_hex(tok_bytes),
        "row_shuffle_json_blake3": blake3_hex(rs_text.encode("utf-8")),
        "weight_tensors": weight_entries,
        "token_tensors": tok_entries,
    }
    (out_dir / "m0_fixture.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8", newline="\n"
    )

    return QuantGateReport(
        status="QUANT_GATE_PASS",
        source_dtype=source_dtype,
        max_weight_rel_frob_drift_fp=max_drift_fp,
        delta_frobenius_ratio_fp=delta_frob_fp,
        vpd_exact_faithfulness_max_err=max_err,
        weights_bin_blake3=blake3_hex(weights_bytes),
        blocks_compiled=compiled_blocks,
    )
