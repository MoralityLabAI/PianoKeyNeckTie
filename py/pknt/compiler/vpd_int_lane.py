"""Lane B (`vpd-oracle-int`): Fail-closed fixed-point VPD parameter-decomposition oracle lane."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pknt.bw0.harness import seal_fixture
from pknt.opspec.m0_block import emit_bw0_trace, load_m0_fixture, run_m0_forward_exact


def assert_vpd_exact_faithfulness(fixture) -> None:
    """Enforces BW0-V1: sum_c U[c,a] * V[c,b] + Delta[a,b] == (W_down[a,b] << s_v) exactly."""
    w = fixture.weights
    s_v = int(fixture.meta["delta_scale_shift_s_v"])
    U = w["vpd_U"].astype(np.int64)
    V = w["vpd_V"].astype(np.int64)
    Delta = w["vpd_Delta"].astype(np.int64)
    W_down_scaled = w["W_down"].astype(np.int64) << s_v
    reconstructed = np.matmul(U.T, V, dtype=np.int64) + Delta
    if not np.array_equal(reconstructed, W_down_scaled):
        max_err = int(np.max(np.abs(reconstructed - W_down_scaled)))
        raise ValueError(f"BW0-V1 VPD exact faithfulness violated: max_abs_err={max_err}")


def assert_row_shuffle_contract(fixture_dir: Path, fixture) -> None:
    """Mirrors Goodfire param-decomp fail-closed _rowshuf0 staging rules."""
    rs_path = fixture_dir / "row_shuffle.json"
    if not rs_path.is_file():
        raise FileNotFoundError(f"Missing row_shuffle.json in {fixture_dir}")
    rs = json.loads(rs_path.read_text(encoding="utf-8"))
    if not str(rs.get("dataset_ref", "")).endswith("_rowshuf0"):
        raise ValueError(f"dataset_ref must end with _rowshuf0, got: {rs.get('dataset_ref')}")
    if not rs.get("has_doc_ids", False):
        raise ValueError("M0 VPD fixture must carry explicit doc_ids for BW0-B3")
    if int(rs["row_width"]) != int(fixture.meta["seq_len"]):
        raise ValueError("row_shuffle.json row_width mismatch")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pknt.compiler.vpd_int_lane")
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--opspec", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--mode", default="PREFILL_PLUS_ABLATED_SUFFIX")
    parser.add_argument("--attention-impl", required=True)
    args = parser.parse_args(argv)

    if args.attention_impl not in ("flash", "xla"):
        raise SystemExit(
            f"FAIL-CLOSED: --attention-impl must be 'flash' or 'xla' (never 'auto'), got {args.attention_impl!r}"
        )

    fixture_digest, lut_digest = seal_fixture(args.fixture_dir, args.opspec)
    fixture = load_m0_fixture(args.fixture_dir)
    assert_row_shuffle_contract(args.fixture_dir, fixture)
    assert_vpd_exact_faithfulness(fixture)

    checkpoints, transcript_digest, trace_root, _ = run_m0_forward_exact(
        fixture=fixture,
        fixture_digest=fixture_digest,
        batch_size=args.batch_size,
        mode=args.mode,
        use_torch_linear=False,
    )

    emit_bw0_trace(
        out_dir=args.out_dir,
        lane_id="vpd-oracle-int",
        fixture_digest=fixture_digest,
        opspec_lut_digest=lut_digest,
        batch_size=args.batch_size,
        seq_len=int(fixture.meta["seq_len"]),
        hook_layer=int(fixture.meta["hook_layer"]),
        mode=args.mode,
        checkpoints=checkpoints,
        transcript_digest=transcript_digest,
        trace_checkpoint_root=trace_root,
    )


if __name__ == "__main__":
    main()
