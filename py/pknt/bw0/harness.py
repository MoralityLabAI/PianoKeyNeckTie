"""Bitwise-0 (BW0) three-lane differential conformance harness for PianoKeyNeckTie."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    try:
        import tomli as tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

from pknt.opspec.hashing import blake3_hex, new_blake3
from pknt.opspec.m0_block import GOLDILOCKS_P, MAX_ABS_ACCUMULATOR, rescale_euclid_i64

Hex32 = Annotated[str, Field(pattern=r"^0x[0-9a-f]{64}$")]
LaneId = Literal["gpu-bi-fp", "vpd-oracle-int", "zk-witness"]
RunMode = Literal[
    "PREFILL_ONLY",
    "DECODE_KV_STEP",
    "PREFILL_PLUS_ABLATED_SUFFIX",
    "FULL_ABLATED_REFERENCE",
]
FaultClass = Literal[
    "HALF_ULP_TIE_MISMATCH",
    "GOLDILOCKS_MODULAR_WRAP",
    "HEADROOM_VIOLATION",
    "TOKEN_OR_DOC_MASK_SHIFT",
    "GENERAL_NUMERIC_DIVERGENCE",
]


class ShapeProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_size: Annotated[int, Field(ge=1)]
    seq_len: Annotated[int, Field(ge=1)]
    hook_layer: Annotated[int, Field(ge=0)]
    recurrence_steps: Annotated[int, Field(ge=1)]
    mode: RunMode


class CheckpointRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tap_id: str = Field(min_length=1)
    layer_idx: Annotated[int, Field(ge=0)]
    recurrence_step: Annotated[int, Field(ge=0)]
    dtype: Literal["int64_le"] = "int64_le"
    shape: list[Annotated[int, Field(ge=1)]] = Field(min_length=1)
    max_abs_val: Annotated[int, Field(ge=0)]
    blake3: Hex32
    blob_offset: Annotated[int, Field(ge=0)]
    blob_len: Annotated[int, Field(ge=8)]


class Bw0TraceMeta(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["bw0_trace/0.1"] = "bw0_trace/0.1"
    lane_id: LaneId
    fixture_digest: Hex32
    opspec_lut_digest: Hex32
    shape_profile: ShapeProfile
    checkpoints: list[CheckpointRecord] = Field(min_length=1)
    transcript_digest: Hex32
    trace_checkpoint_root: Hex32


@dataclass(frozen=True)
class DivergenceReport:
    lane_lhs: LaneId
    lane_rhs: LaneId
    tap_id: str
    layer_idx: int
    recurrence_step: int
    max_abs_diff: int
    first_coord: tuple[int, ...]
    lhs_val: int
    rhs_val: int
    fault_class: FaultClass


@dataclass(frozen=True)
class BisectReport:
    """TraceFixer-style divergence localization & desired-state intervention report."""

    status: Literal["CONVERGED_BW0", "DIVERGENCE_LOCALIZED"]
    lane_lhs: LaneId
    lane_rhs: LaneId
    taps_checked: int
    first_divergent_tap_idx: int | None
    divergence: DivergenceReport | None
    remediation_hint: str
    patch_coord_delta: int | None


_FAULT_REMEDIATION: dict[FaultClass, str] = {
    "HALF_ULP_TIE_MISMATCH": (
        "Check round_half_up_euclid ((acc + (1 << (s-1))) >> s) vs round-to-nearest-even "
        "or truncated division on negative half-ULP ties; enforce div_euclid in softmax."
    ),
    "GOLDILOCKS_MODULAR_WRAP": (
        "Accumulator exceeded canonical centered Goldilocks lift; check signed lift "
        "lift_signed_goldilocks and verify MAX_ABS_ACCUMULATOR <= 2^50."
    ),
    "HEADROOM_VIOLATION": (
        "Accumulator exceeded 2^50 headroom ceiling (BW0-A1); insert explicit Euclidean "
        "rescale or reduce intermediate scale shift before modular lift."
    ),
    "TOKEN_OR_DOC_MASK_SHIFT": (
        "Sequence axis shifted by +/-1; verify strict sliding-window condition "
        "(s <= t && (t - s) < window_size && doc_ids[s] == doc_ids[t]) and _rowshuf0 alignment."
    ),
    "GENERAL_NUMERIC_DIVERGENCE": (
        "Inspect reduction tree order (enable batch_invariant_ops), verify explicit "
        "--attention-impl flash|xla (never auto), and check LUT/weight BLAKE3 pins."
    ),
}


def bw0_bisect(
    lhs_dir: Path,
    rhs_dir: Path,
    expected_fixture_digest: str,
    expected_lut_digest: str,
) -> BisectReport:
    """TraceFixer-style bisection across mandatory tap points localizing first divergence."""
    lhs_meta, _ = load_trace(lhs_dir)
    rhs_meta, _ = load_trace(rhs_dir)
    div = diff_traces(lhs_dir, rhs_dir, expected_fixture_digest, expected_lut_digest)
    if div is None:
        return BisectReport(
            status="CONVERGED_BW0",
            lane_lhs=lhs_meta.lane_id,
            lane_rhs=rhs_meta.lane_id,
            taps_checked=len(lhs_meta.checkpoints),
            first_divergent_tap_idx=None,
            divergence=None,
            remediation_hint="All mandatory taps match bitwise (diff_max == 0).",
            patch_coord_delta=0,
        )
    tap_idx = next(
        (
            i
            for i, ck in enumerate(lhs_meta.checkpoints)
            if ck.tap_id == div.tap_id
            and ck.layer_idx == div.layer_idx
            and ck.recurrence_step == div.recurrence_step
        ),
        0,
    )
    return BisectReport(
        status="DIVERGENCE_LOCALIZED",
        lane_lhs=div.lane_lhs,
        lane_rhs=div.lane_rhs,
        taps_checked=tap_idx + 1,
        first_divergent_tap_idx=tap_idx,
        divergence=div,
        remediation_hint=_FAULT_REMEDIATION[div.fault_class],
        patch_coord_delta=div.lhs_val - div.rhs_val,
    )


def _load_toml(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if tomllib is not None:
        return tomllib.loads(text)
    out: dict = {}
    cur = out
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = out
            for part in line[1:-1].strip().split("."):
                cur = cur.setdefault(part, {})
        elif "=" in line:
            k, v = [s.strip() for s in line.split("=", 1)]
            if v == "true":
                val = True
            elif v == "false":
                val = False
            else:
                try:
                    val = ast.literal_eval(v)
                except Exception:
                    val = v
            cur[k] = val
    return out


def seal_fixture(fixture_dir: Path, opspec_path: Path) -> tuple[str, str]:
    """Computes canonical BLAKE3 digests for the fixture directory + OpSpec + LUT bundle."""
    if not fixture_dir.is_dir():
        raise FileNotFoundError(f"Missing fixture directory: {fixture_dir}")
    opspec = _load_toml(opspec_path)
    lut_name = opspec["logup_tables"]["lut_bundle_filename"]
    lut_path = fixture_dir / lut_name
    if not lut_path.is_file():
        raise FileNotFoundError(f"Missing LUT bundle required by OpSpec: {lut_path}")

    lut_digest = blake3_hex(lut_path.read_bytes())

    hasher = new_blake3()
    hasher.update(b"pknt-fixture-v0.1\0")
    hasher.update(opspec_path.read_bytes())
    files = sorted(
        (p for p in fixture_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(fixture_dir).as_posix(),
    )
    if not files:
        raise ValueError(f"Fixture directory is empty: {fixture_dir}")
    for path in files:
        rel = path.relative_to(fixture_dir).as_posix().encode("utf-8")
        hasher.update(rel + b"\0")
        hasher.update(path.read_bytes())
    fixture_digest = "0x" + hasher.hexdigest()
    return fixture_digest, lut_digest


def load_trace(trace_dir: Path) -> tuple[Bw0TraceMeta, Path]:
    meta_path = trace_dir / "trace.meta.json"
    blob_path = trace_dir / "trace.bin"
    if not meta_path.is_file() or not blob_path.is_file():
        raise FileNotFoundError(f"Incomplete bw0 trace bundle in {trace_dir}")
    meta = Bw0TraceMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
    return meta, blob_path


def _read_checkpoint_array(blob_path: Path, ckpt: CheckpointRecord) -> np.ndarray:
    expected_elems = 1
    for dim in ckpt.shape:
        expected_elems *= dim
    expected_bytes = expected_elems * 8
    if ckpt.blob_len != expected_bytes:
        raise ValueError(
            f"Checkpoint {ckpt.tap_id} blob_len {ckpt.blob_len} != shape bytes {expected_bytes}"
        )
    with blob_path.open("rb") as fh:
        fh.seek(ckpt.blob_offset)
        raw = fh.read(ckpt.blob_len)
    if len(raw) != ckpt.blob_len:
        raise EOFError(f"Truncated trace.bin for checkpoint {ckpt.tap_id}")
    digest = blake3_hex(raw)
    if digest != ckpt.blake3:
        raise ValueError(
            f"Corrupted trace.bin for {ckpt.tap_id}: header {ckpt.blake3} != payload {digest}"
        )
    return np.frombuffer(raw, dtype="<i8").reshape(ckpt.shape)


def _classify_fault(
    lhs: np.ndarray, rhs: np.ndarray
) -> tuple[int, tuple[int, ...], int, int, FaultClass]:
    diff = np.abs(lhs.astype(object) - rhs.astype(object))
    flat_idx = int(np.argmax(diff))
    coord = tuple(int(c) for c in np.unravel_index(flat_idx, lhs.shape))
    max_diff = int(diff[coord])
    lhs_val = int(lhs[coord])
    rhs_val = int(rhs[coord])

    if max(abs(lhs_val), abs(rhs_val)) > MAX_ABS_ACCUMULATOR:
        return max_diff, coord, lhs_val, rhs_val, "HEADROOM_VIOLATION"
    if max_diff == 1:
        return max_diff, coord, lhs_val, rhs_val, "HALF_ULP_TIE_MISMATCH"
    if max_diff == GOLDILOCKS_P or abs(max_diff - GOLDILOCKS_P) <= 2:
        return max_diff, coord, lhs_val, rhs_val, "GOLDILOCKS_MODULAR_WRAP"
    if lhs.ndim >= 2 and lhs.shape[1] > 1:
        if np.array_equal(lhs[:, :-1, ...], rhs[:, 1:, ...]) or np.array_equal(
            lhs[:, 1:, ...], rhs[:, :-1, ...]
        ):
            return max_diff, coord, lhs_val, rhs_val, "TOKEN_OR_DOC_MASK_SHIFT"
    return max_diff, coord, lhs_val, rhs_val, "GENERAL_NUMERIC_DIVERGENCE"


def diff_traces(
    lhs_dir: Path,
    rhs_dir: Path,
    expected_fixture_digest: str,
    expected_lut_digest: str,
) -> DivergenceReport | None:
    """Fast-path BLAKE3 sweep with on-demand int64 bisection on first divergence."""
    lhs_meta, lhs_blob = load_trace(lhs_dir)
    rhs_meta, rhs_blob = load_trace(rhs_dir)

    for meta in (lhs_meta, rhs_meta):
        if meta.fixture_digest != expected_fixture_digest:
            raise ValueError(
                f"Lane {meta.lane_id} fixture_digest mismatch: "
                f"{meta.fixture_digest} != {expected_fixture_digest}"
            )
        if meta.opspec_lut_digest != expected_lut_digest:
            raise ValueError(
                f"Lane {meta.lane_id} LUT digest mismatch: "
                f"{meta.opspec_lut_digest} != {expected_lut_digest}"
            )

    if lhs_meta.shape_profile != rhs_meta.shape_profile:
        raise ValueError(f"Shape profile mismatch: {lhs_meta.shape_profile} != {rhs_meta.shape_profile}")
    if len(lhs_meta.checkpoints) != len(rhs_meta.checkpoints):
        raise ValueError(
            f"Checkpoint count mismatch: {len(lhs_meta.checkpoints)} != {len(rhs_meta.checkpoints)}"
        )

    for c_l, c_r in zip(lhs_meta.checkpoints, rhs_meta.checkpoints):
        if (
            c_l.tap_id != c_r.tap_id
            or c_l.layer_idx != c_r.layer_idx
            or c_l.recurrence_step != c_r.recurrence_step
            or c_l.shape != c_r.shape
        ):
            raise ValueError(f"Checkpoint alignment mismatch: {c_l} vs {c_r}")

        if c_l.max_abs_val > MAX_ABS_ACCUMULATOR or c_r.max_abs_val > MAX_ABS_ACCUMULATOR:
            arr_l = _read_checkpoint_array(lhs_blob, c_l)
            arr_r = _read_checkpoint_array(rhs_blob, c_r)
            max_diff, coord, v_l, v_r, _ = _classify_fault(arr_l, arr_r)
            return DivergenceReport(
                lane_lhs=lhs_meta.lane_id,
                lane_rhs=rhs_meta.lane_id,
                tap_id=c_l.tap_id,
                layer_idx=c_l.layer_idx,
                recurrence_step=c_l.recurrence_step,
                max_abs_diff=max_diff,
                first_coord=coord,
                lhs_val=v_l,
                rhs_val=v_r,
                fault_class="HEADROOM_VIOLATION",
            )

        if c_l.blake3 != c_r.blake3:
            arr_l = _read_checkpoint_array(lhs_blob, c_l)
            arr_r = _read_checkpoint_array(rhs_blob, c_r)
            max_diff, coord, v_l, v_r, fault = _classify_fault(arr_l, arr_r)
            return DivergenceReport(
                lane_lhs=lhs_meta.lane_id,
                lane_rhs=rhs_meta.lane_id,
                tap_id=c_l.tap_id,
                layer_idx=c_l.layer_idx,
                recurrence_step=c_l.recurrence_step,
                max_abs_diff=max_diff,
                first_coord=coord,
                lhs_val=v_l,
                rhs_val=v_r,
                fault_class=fault,
            )

    if lhs_meta.transcript_digest != rhs_meta.transcript_digest:
        raise ValueError(
            f"Transcript digest mismatch: {lhs_meta.transcript_digest} != {rhs_meta.transcript_digest}"
        )
    if lhs_meta.trace_checkpoint_root != rhs_meta.trace_checkpoint_root:
        raise ValueError(
            f"Trace checkpoint root mismatch: "
            f"{lhs_meta.trace_checkpoint_root} != {rhs_meta.trace_checkpoint_root}"
        )
    return None


def _build_lane_cmd(
    lane: LaneId,
    fixture_dir: Path,
    opspec_path: Path,
    out_dir: Path,
    batch_size: int,
    mode: RunMode,
    rust_bin: Path | None,
) -> list[str]:
    if lane == "gpu-bi-fp":
        return [
            sys.executable, "-m", "pknt.opspec.gpu_lane",
            "--fixture-dir", str(fixture_dir),
            "--opspec", str(opspec_path),
            "--out-dir", str(out_dir),
            "--batch-size", str(batch_size),
            "--mode", mode,
            "--batch-invariant",
        ]
    if lane == "vpd-oracle-int":
        return [
            sys.executable, "-m", "pknt.compiler.vpd_int_lane",
            "--fixture-dir", str(fixture_dir),
            "--opspec", str(opspec_path),
            "--out-dir", str(out_dir),
            "--batch-size", str(batch_size),
            "--mode", mode,
            "--attention-impl", "xla",
        ]
    if lane == "zk-witness":
        if rust_bin is None:
            raise ValueError("rust_bin is required for zk-witness lane")
        return [
            str(rust_bin), "witness-dump",
            "--fixture-dir", str(fixture_dir),
            "--opspec", str(opspec_path),
            "--out-dir", str(out_dir),
            "--batch-size", str(batch_size),
            "--mode", mode,
        ]
    raise ValueError(f"Unknown lane: {lane}")


def _assert_row0_batch_invariance(ref_b1_dir: Path, batched_dir: Path) -> None:
    ref_meta, ref_blob = load_trace(ref_b1_dir)
    bat_meta, bat_blob = load_trace(batched_dir)
    for c_ref, c_bat in zip(ref_meta.checkpoints, bat_meta.checkpoints):
        arr_ref = _read_checkpoint_array(ref_blob, c_ref)[0]
        arr_bat = _read_checkpoint_array(bat_blob, c_bat)[0]
        if not np.array_equal(arr_ref, arr_bat):
            max_diff, coord, v_l, v_r, fault = _classify_fault(arr_ref, arr_bat)
            raise SystemExit(
                f"BW0-B1 BATCH INVARIANCE FAILURE [B=1 vs B={bat_meta.shape_profile.batch_size}] "
                f"at {c_ref.tap_id}: fault={fault}, max_diff={max_diff}, "
                f"coord={coord}, b1={v_l}, batched={v_r}"
            )


def run_three_lane_gate(
    fixture_dir: Path,
    opspec_path: Path,
    rust_bin: Path | None,
    batch_sizes: list[int],
    mode: RunMode = "PREFILL_PLUS_ABLATED_SUFFIX",
    skip_rust: bool = False,
) -> dict:
    """Executes isolated subprocess fan-out and asserts BW0 parity across all active lanes."""
    fixture_digest, lut_digest = seal_fixture(fixture_dir, opspec_path)
    lanes: tuple[LaneId, ...] = (
        ("gpu-bi-fp", "vpd-oracle-int")
        if skip_rust
        else ("gpu-bi-fp", "vpd-oracle-int", "zk-witness")
    )

    with tempfile.TemporaryDirectory(prefix="pknt_bw0_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        row0_reference_dir: Path | None = None

        for batch_size in batch_sizes:
            lane_dirs: dict[LaneId, Path] = {}
            for lane in lanes:
                out_dir = tmp_root / f"b{batch_size}_{lane}"
                out_dir.mkdir(parents=True, exist_ok=True)
                cmd = _build_lane_cmd(
                    lane=lane,
                    fixture_dir=fixture_dir,
                    opspec_path=opspec_path,
                    out_dir=out_dir,
                    batch_size=batch_size,
                    mode=mode,
                    rust_bin=rust_bin,
                )
                subprocess.run(cmd, check=True)
                lane_dirs[lane] = out_dir

            pairs = [("gpu-bi-fp", "vpd-oracle-int")]
            if not skip_rust:
                pairs.append(("gpu-bi-fp", "zk-witness"))

            for lhs_lane, rhs_lane in pairs:
                report = diff_traces(
                    lane_dirs[lhs_lane],
                    lane_dirs[rhs_lane],
                    expected_fixture_digest=fixture_digest,
                    expected_lut_digest=lut_digest,
                )
                if report is not None:
                    raise SystemExit(
                        f"BW0 FAILURE [batch={batch_size}] {report.lane_lhs} vs {report.lane_rhs} "
                        f"at {report.tap_id} (layer={report.layer_idx}, rec={report.recurrence_step}): "
                        f"fault={report.fault_class}, max_diff={report.max_abs_diff}, "
                        f"coord={report.first_coord}, lhs={report.lhs_val}, rhs={report.rhs_val}"
                    )

            if batch_size == 1:
                row0_reference_dir = lane_dirs["gpu-bi-fp"]
            elif row0_reference_dir is not None:
                _assert_row0_batch_invariance(row0_reference_dir, lane_dirs["gpu-bi-fp"])

    return {
        "status": "BW0_PASS",
        "lanes": list(lanes),
        "fixture_digest": fixture_digest,
        "opspec_lut_digest": lut_digest,
        "batch_sizes": batch_sizes,
        "mode": mode,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pknt.bw0.harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="Run full three-lane BW0 gate")
    p_verify.add_argument("--fixture-dir", type=Path, required=True)
    p_verify.add_argument("--opspec", type=Path, required=True)
    p_verify.add_argument("--rust-bin", type=Path, default=None)
    p_verify.add_argument("--mode", default="PREFILL_PLUS_ABLATED_SUFFIX")
    p_verify.add_argument("--skip-rust", action="store_true")

    p_diff = sub.add_parser("diff", help="Diff two pre-emitted trace directories")
    p_diff.add_argument("--lhs", type=Path, required=True)
    p_diff.add_argument("--rhs", type=Path, required=True)
    p_diff.add_argument("--fixture-dir", type=Path, required=True)
    p_diff.add_argument("--opspec", type=Path, required=True)

    p_bisect = sub.add_parser(
        "bisect", help="TraceFixer-style bisection pinpointing first divergent tap and remediation"
    )
    p_bisect.add_argument("--lhs", type=Path, required=True)
    p_bisect.add_argument("--rhs", type=Path, required=True)
    p_bisect.add_argument("--fixture-dir", type=Path, required=True)
    p_bisect.add_argument("--opspec", type=Path, required=True)

    p_seal = sub.add_parser("seal", help="Print canonical fixture and LUT BLAKE3 digests")
    p_seal.add_argument("--fixture-dir", type=Path, required=True)
    p_seal.add_argument("--opspec", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "verify":
        opspec = _load_toml(args.opspec)
        batch_sizes = [int(b) for b in opspec["determinism"]["test_batch_sizes"]]
        if not args.skip_rust and args.rust_bin is None:
            raise SystemExit("Provide --rust-bin or pass --skip-rust for Python-only smoke runs")
        result = run_three_lane_gate(
            fixture_dir=args.fixture_dir,
            opspec_path=args.opspec,
            rust_bin=args.rust_bin,
            batch_sizes=batch_sizes,
            mode=args.mode,
            skip_rust=args.skip_rust,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "diff":
        fixture_digest, lut_digest = seal_fixture(args.fixture_dir, args.opspec)
        report = diff_traces(args.lhs, args.rhs, fixture_digest, lut_digest)
        if report is not None:
            raise SystemExit(f"BW0 DIFF FAILED: {report}")
        print(json.dumps({"status": "BW0_DIFF_ZERO", "fixture_digest": fixture_digest}, indent=2))
    elif args.command == "bisect":
        fixture_digest, lut_digest = seal_fixture(args.fixture_dir, args.opspec)
        bisect = bw0_bisect(args.lhs, args.rhs, fixture_digest, lut_digest)
        payload = {
            "status": bisect.status,
            "lane_lhs": bisect.lane_lhs,
            "lane_rhs": bisect.lane_rhs,
            "taps_checked": bisect.taps_checked,
            "first_divergent_tap_idx": bisect.first_divergent_tap_idx,
            "remediation_hint": bisect.remediation_hint,
            "patch_coord_delta": bisect.patch_coord_delta,
            "divergence": (
                None
                if bisect.divergence is None
                else {
                    "tap_id": bisect.divergence.tap_id,
                    "layer_idx": bisect.divergence.layer_idx,
                    "recurrence_step": bisect.divergence.recurrence_step,
                    "max_abs_diff": bisect.divergence.max_abs_diff,
                    "first_coord": list(bisect.divergence.first_coord),
                    "lhs_val": bisect.divergence.lhs_val,
                    "rhs_val": bisect.divergence.rhs_val,
                    "fault_class": bisect.divergence.fault_class,
                }
            ),
        }
        print(json.dumps(payload, indent=2))
        if bisect.status != "CONVERGED_BW0":
            raise SystemExit(1)
    elif args.command == "seal":
        fixture_digest, lut_digest = seal_fixture(args.fixture_dir, args.opspec)
        print(json.dumps({"fixture_digest": fixture_digest, "opspec_lut_digest": lut_digest}, indent=2))


__all__ = [
    "BisectReport",
    "Bw0TraceMeta",
    "CheckpointRecord",
    "DivergenceReport",
    "ShapeProfile",
    "bw0_bisect",
    "diff_traces",
    "load_trace",
    "rescale_euclid_i64",
    "run_three_lane_gate",
    "seal_fixture",
]

if __name__ == "__main__":
    main()
