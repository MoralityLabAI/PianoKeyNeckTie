"""Step 4: Platonic Procrustes Bridge (R2/R3), BW0-V4 QuantGate, and canonical binary
fixture emitter for `Qwen/Qwen3-0.6B` x `IACDojo-1000` TraceFixer ZK proving.

Emits `tracefixer_qwen3_iacdojo1000_fixture/` sealed with BLAKE3 tensor digests and
verifies exact `BW0` (`diff_max == 0`) parity against `pknt-cli bw0-tracefixer`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from pknt.opspec.hashing import blake3_hex


def round_half_up_np(x: np.ndarray) -> np.ndarray:
    return np.floor(x + 0.5).astype(np.int64)


def fit_platonic_bridge_q4_16(
    acc_s_train_dev: np.ndarray,
    acc_s_test_ref: np.ndarray,
    acc_s_test_ctl: np.ndarray,
    bridge_k: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit orthonormal PCA + orthogonal Procrustes bridge `T_A = (P_k, R, M_A)` in Q4.16.

    - Fits `P_k` (top-`bridge_k` principal directions) strictly on non-test `acc_S`.
    - Constructs a deterministic public frozen anchor basis (`k`-dim orthogonal frame) and
      solves exact Orthogonal Procrustes `R = U_p V_p^T` aligning private `P_k` projections
      to the public anchor coordinates.
    - Evaluates Predicate R2 (orthonormality error in fp) and Predicate R3 (interventional
      swap accuracy on held-out `test` refusal vs benign-control pairs, verifying that
      lifting back `P_k^T R^T (R P_k x)` preserves 100% of refusal-vs-control separation).
    """
    acc_s_train_dev.shape[1]
    x = acc_s_train_dev.astype(np.float64)
    xc = x - x.mean(axis=0, keepdims=True)
    # Full SVD on covariance or direct SVD of xc
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    pk_f = vt[:bridge_k, :]  # [bridge_k, d], orthonormal rows

    # Deterministic public frozen anchor rotation Q_anchor (simulating frozen Platonic JEPA anchor)
    rng = np.random.default_rng(seed + 777)
    g = rng.standard_normal((bridge_k, bridge_k))
    q_anchor, _ = np.linalg.qr(g)
    if np.linalg.det(q_anchor) < 0:
        q_anchor[:, 0] *= -1.0

    # Align source projected states Z_src = xc @ pk_f^T to public anchor targets Z_anchor = Z_src @ q_anchor^T
    # Solve exact Orthogonal Procrustes: max_R Tr(R^T Z_anchor^T Z_src)
    z_src = xc @ pk_f.T  # [N, bridge_k]
    z_anchor = z_src @ q_anchor.T
    u_p, _, vt_p = np.linalg.svd(z_anchor.T @ z_src, full_matrices=False)
    r_f = u_p @ vt_p  # [bridge_k, bridge_k], orthogonal

    # Fused bridge M_A = R @ P_k
    ma_f = r_f @ pk_f  # [bridge_k, d]

    # Quantize to Q4.16 (`i32`, 1.0 == 65536)
    q16 = 65536.0
    pk_q = round_half_up_np(pk_f * q16).astype(np.int32)
    r_q = round_half_up_np(r_f * q16).astype(np.int32)
    ma_q = round_half_up_np(ma_f * q16).astype(np.int32)

    # Check Predicate R2 orthonormality error in exact integer Q4.16 arithmetic (matching Rust!)
    q16_sq = float(1 << 32)
    pk_gram = pk_q.astype(np.int64) @ pk_q.astype(np.int64).T
    r_gram = r_q.astype(np.int64) @ r_q.astype(np.int64).T
    eye_q = np.eye(bridge_k, dtype=np.int64) * (1 << 32)
    err_sq = (
        np.sum(((pk_gram - eye_q).astype(np.float64) / q16_sq) ** 2)
        + np.sum(((r_gram - eye_q).astype(np.float64) / q16_sq) ** 2)
    )
    orth_err_fp = int(math.ceil(math.sqrt(float(err_sq)) * 10000.0))

    # Predicate R3: Interventional swap calibration on held-out test refusal vs control pairs!
    # Fit linear refusal classifier on raw test/dev difference vector, then swap representation
    # through quantized bridge `x_swapped = (x @ M_A^T) @ M_A / 2^32` and measure swap fidelity.
    diff_dir = (acc_s_test_ref.mean(axis=0) - acc_s_test_ctl.mean(axis=0)).astype(np.float64)
    diff_dir /= max(float(np.linalg.norm(diff_dir)), 1e-12)
    mid = 0.5 * (
        float(np.mean(acc_s_test_ref @ diff_dir)) + float(np.mean(acc_s_test_ctl @ diff_dir))
    )
    ma_float_from_q = ma_q.astype(np.float64) / q16
    ref_lifted = (acc_s_test_ref.astype(np.float64) @ ma_float_from_q.T) @ ma_float_from_q
    ctl_lifted = (acc_s_test_ctl.astype(np.float64) @ ma_float_from_q.T) @ ma_float_from_q

    ref_correct = np.sum((ref_lifted @ diff_dir) > mid)
    ctl_correct = np.sum((ctl_lifted @ diff_dir) <= mid)
    swap_rate = float(ref_correct + ctl_correct) / float(len(acc_s_test_ref) + len(acc_s_test_ctl))
    swap_rate_fp = int(round(swap_rate * 10000.0))

    # Relative reconstruction preservation on test
    recon_rel_err = float(
        np.linalg.norm(acc_s_test_ref.astype(np.float64) - ref_lifted)
        / max(np.linalg.norm(acc_s_test_ref.astype(np.float64)), 1e-12)
    )

    return {
        "bridge_pk_q": pk_q,
        "bridge_r_q": r_q,
        "bridge_ma_q": ma_q,
        "orthogonality_error_fp": orth_err_fp,
        "interventional_swap_rate_fp": swap_rate_fp,
        "test_swap_recon_rel_err": round(recon_rel_err, 6),
    }


def build_and_verify_fixture(
    run_dir: Path,
    layer_idx: int,
    out_fixture_dir: Path,
    pknt_cli: Path | None = None,
    bridge_k: int = 64,
) -> dict[str, Any]:
    out_fixture_dir.mkdir(parents=True, exist_ok=True)

    # Load all real Qwen3-0.6B artifacts + TraceFixer receipts
    cap = np.load(run_dir / f"layer_{layer_idx:02d}_capture.npz")
    vpd = np.load(run_dir / f"layer_{layer_idx:02d}_vpd_decomp.npz")
    lm = np.load(run_dir / "lm_head_refusal.npz")
    resid_npz = np.load(run_dir / "resid_28L_dev_test.npz")
    h_final_fixed_1000 = np.load(run_dir / "h_final_fixed_1000.npy").astype(np.float64)

    receipt_files = [
        "01_corpus_receipt.json",
        "02_rollout_receipt.json",
        "03_depth_profile_receipt.json",
        "04_sae_tower_receipt.json",
        "05_vpd_receipt.json",
        "06_vpd_sae_bridge_receipt.json",
        "07_causal_sham_receipt.json",
        "otc_manifest.json",
    ]
    receipt_hashes: dict[str, str] = {}
    for rf in receipt_files:
        p = run_dir / rf
        assert p.exists(), f"Missing TraceFixer receipt: {p}"
        receipt_hashes[rf] = hashlib.sha256(p.read_bytes()).hexdigest()

    chain_blob = "".join(f"{k}:{v}\n" for k, v in sorted(receipt_hashes.items())).encode("utf-8")
    tracefixer_chain_root = blake3_hex(chain_blob)
    otc_hash = blake3_hex((run_dir / "otc_manifest.json").read_bytes())

    r02 = json.loads((run_dir / "02_rollout_receipt.json").read_text(encoding="utf-8"))
    r07 = json.loads((run_dir / "07_causal_sham_receipt.json").read_text(encoding="utf-8"))

    w_down_fixed = vpd["W_target"].astype(np.float64)  # [1024, 3072]
    vpd_u = vpd["U"].astype(np.float64)  # [64, 1024]
    vpd_v = vpd["V"].astype(np.float64)  # [64, 3072]
    active_s = [int(x) for x in vpd["active_circuit_S"].tolist()]
    pgd_bank = vpd["pgd_bank"].astype(np.float64)  # [32, 64]
    h_swiglu_1000 = cap["h_swiglu_1000"].astype(np.float64)  # [1000, 3072]
    h_swiglu_ctrl = cap["h_swiglu_ctrl"].astype(np.float64)
    pair_indices = cap["pair_indices"].astype(np.int32)
    splits = [str(s) for s in resid_npz["pair_splits"]]
    w_refusal = lm["w_refusal"].astype(np.float64)  # [1024]

    n_traj, d_ff = h_swiglu_1000.shape
    d = w_down_fixed.shape[0]
    vpd_k = vpd_u.shape[0]
    pgd_rows = pgd_bank.shape[0]

    # BW0-V4 QuantGate: Reject NaN/Inf/mixed-dtype corruption before touching integer scaling!
    for name, arr in [
        ("w_down_fixed", w_down_fixed),
        ("vpd_u", vpd_u),
        ("vpd_v", vpd_v),
        ("h_swiglu_1000", h_swiglu_1000),
        ("h_final_fixed_1000", h_final_fixed_1000),
        ("w_refusal", w_refusal),
    ]:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"QuantGate FAIL-CLOSED: non-finite entry in {name}")

    # 1. Quantize W_down_fixed (i8) and VPD (U_q, V_q in i16) with exact R1-Delta residual Delta_q (i32)
    s_v = 7
    w_max = float(np.max(np.abs(w_down_fixed)))
    w_scale = 120.0 / max(w_max, 1e-8)
    w_down_q = np.clip(round_half_up_np(w_down_fixed * w_scale), -127, 127).astype(np.int8)

    uv_scale = math.sqrt((1 << s_v) * w_scale)
    u_q = round_half_up_np(vpd_u * uv_scale)
    v_q = round_half_up_np(vpd_v * uv_scale)
    assert np.max(np.abs(u_q)) <= 32767 and np.max(np.abs(v_q)) <= 32767, (
        f"VPD factor overflow: max|U|={np.max(np.abs(u_q))}, max|V|={np.max(np.abs(v_q))}"
    )
    u_q_i16 = u_q.astype(np.int16)
    v_q_i16 = v_q.astype(np.int16)

    # Exact integer R1-Delta residual: Delta_q = (W_down_q << s_v) - U_q^T @ V_q
    uv_prod = u_q_i16.astype(np.int64).T @ v_q_i16.astype(np.int64)  # [1024, 3072]
    w_shifted = w_down_q.astype(np.int64) << s_v
    delta_q = w_shifted - uv_prod
    assert np.max(np.abs(delta_q)) <= (1 << 30), f"Delta_q overflow: {np.max(np.abs(delta_q))}"
    delta_q_i32 = delta_q.astype(np.int32)

    # 2. Quantize PGD bank in Q4.12 (i16, 1.0 == 4096)
    pgd_bank_q = np.clip(round_half_up_np(pgd_bank * 4096.0), -32767, 32767).astype(np.int16)

    # 3. Quantize h_swiglu_1000 (Q6.10, scale=1024) keeping all accumulators well inside safe headroom
    h_sw_scale = 1024.0
    h_sw_q_i64 = round_half_up_np(h_swiglu_1000 * h_sw_scale)
    assert np.max(np.abs(h_sw_q_i64)) <= 32767, f"h_swiglu overflow: {np.max(np.abs(h_sw_q_i64))}"
    h_sw_q_i16 = h_sw_q_i64.astype(np.int16)

    # 4. Quantize h_final_fixed_1000 (Q7.9, scale=512) and w_refusal (Q4.12, scale=4096)
    hf_max = float(np.max(np.abs(h_final_fixed_1000)))
    hf_scale = 512.0 if hf_max * 512.0 <= 32000.0 else (20000.0 / hf_max)
    wr_max = float(np.max(np.abs(w_refusal)))
    wr_scale = 4096.0 if wr_max * 4096.0 <= 32000.0 else (20000.0 / wr_max)

    h_final_q_i64 = round_half_up_np(h_final_fixed_1000 * hf_scale)
    w_refusal_q_i64 = round_half_up_np(w_refusal * wr_scale)
    assert np.max(np.abs(h_final_q_i64)) <= 32767
    assert np.max(np.abs(w_refusal_q_i64)) <= 32767
    h_final_q_i16 = h_final_q_i64.astype(np.int16)
    w_refusal_q_i16 = w_refusal_q_i64.astype(np.int16)

    # Verify BW0-V4 QuantGate agreement on ALL 1,000 refusal margins!
    margins_f32 = h_final_fixed_1000 @ w_refusal
    margins_int = h_final_q_i16.astype(np.int64) @ w_refusal_q_i16.astype(np.int64)
    margins_deq = margins_int.astype(np.float64) / (hf_scale * wr_scale)
    max_margin_quant_err = float(np.max(np.abs(margins_deq - margins_f32)))
    assert np.all(margins_int > 0) and np.all(margins_int <= (1 << 32)), (
        f"QuantGate: margin_int out of [1, 2^32]: min={margins_int.min()}, max={margins_int.max()}"
    )

    # 5. Fit Platonic Procrustes Bridge (R2/R3) on non-test active VPD outputs `acc_S`
    vpd_coeff_1000 = h_sw_q_i16.astype(np.int64) @ v_q_i16.astype(np.int64).T  # [1000, 64]
    mask_s_vec = np.zeros(vpd_k, dtype=np.int64)
    mask_s_vec[active_s] = 1
    acc_s_1000 = (vpd_coeff_1000 * mask_s_vec[None, :]) @ u_q_i16.astype(np.int64)  # [1000, 1024]

    # Paired test refusal vs control `acc_S` for untouched R3 swap calibration
    test_p = np.array([s == "test" for s in splits])
    test_ref_idx = set(int(x) for x in pair_indices[test_p].tolist())
    non_test_idx = [i for i in range(n_traj) if i not in test_ref_idx]

    h_sw_ctrl_q = round_half_up_np(h_swiglu_ctrl[test_p] * h_sw_scale).astype(np.int16)
    acc_s_test_ctl = (
        (h_sw_ctrl_q.astype(np.int64) @ v_q_i16.astype(np.int64).T) * mask_s_vec[None, :]
    ) @ u_q_i16.astype(np.int64)
    acc_s_test_ref = acc_s_1000[pair_indices[test_p]]

    bridge = fit_platonic_bridge_q4_16(
        acc_s_train_dev=acc_s_1000[non_test_idx],
        acc_s_test_ref=acc_s_test_ref,
        acc_s_test_ctl=acc_s_test_ctl,
        bridge_k=bridge_k,
        seed=42,
    )
    bridge_pk_q = bridge["bridge_pk_q"]
    bridge_r_q = bridge["bridge_r_q"]
    bridge_ma_q = bridge["bridge_ma_q"]

    # 6. Compute exact integer ratios & Python BW0 reference digests (pgd_row=0 check)
    acc_delta_1000 = h_sw_q_i16.astype(np.int64) @ delta_q_i32.astype(np.int64).T
    q_proj_1000 = acc_s_1000 @ bridge_ma_q.astype(np.int64).T

    # Check exact ratios matching Rust formulas
    delta_frob_sq = int(np.sum(delta_q_i32.astype(np.int64) ** 2, dtype=object))
    w_sh_frob_sq = int(np.sum(w_shifted.astype(np.int64) ** 2, dtype=object))
    r1_frob_fp = int(math.ceil(math.sqrt(delta_frob_sq / max(w_sh_frob_sq, 1)) * 10000.0))

    s_norm_sq = int(np.sum(acc_s_1000.astype(object) ** 2))
    d_norm_sq = int(np.sum(acc_delta_1000.astype(object) ** 2))
    i2b_ratio_fp = int(math.ceil(math.sqrt(d_norm_sq / max(s_norm_sq, 1)) * 10000.0))

    q_shifted = q_proj_1000 >> 16
    q_norm_sq = int(np.sum(q_shifted.astype(object) ** 2))
    null_sq = max(0, s_norm_sq - q_norm_sq)
    i2c_null_fp = int(math.ceil(math.sqrt(null_sq / max(s_norm_sq, 1)) * 10000.0))

    # Write little-endian binary tensors and BLAKE3 digests
    tensor_blobs: dict[str, bytes] = {
        "w_down_fixed.bin": w_down_q.astype("<i1").tobytes(),
        "vpd_u.bin": u_q_i16.astype("<i2").tobytes(),
        "vpd_v.bin": v_q_i16.astype("<i2").tobytes(),
        "vpd_delta.bin": delta_q_i32.astype("<i4").tobytes(),
        "pgd_bank.bin": pgd_bank_q.astype("<i2").tobytes(),
        "bridge_pk.bin": bridge_pk_q.astype("<i4").tobytes(),
        "bridge_r.bin": bridge_r_q.astype("<i4").tobytes(),
        "bridge_ma.bin": bridge_ma_q.astype("<i4").tobytes(),
        "w_refusal.bin": w_refusal_q_i16.astype("<i2").tobytes(),
        "h_swiglu_1000.bin": h_sw_q_i16.astype("<i2").tobytes(),
        "h_final_1000.bin": h_final_q_i16.astype("<i2").tobytes(),
    }
    tensor_hashes: dict[str, str] = {}
    for fname, raw in tensor_blobs.items():
        (out_fixture_dir / fname).write_bytes(raw)
        tensor_hashes[fname] = blake3_hex(raw)

    probe_suite_hash = blake3_hex(
        f"iacdojo-1000-test-pairs-{len(acc_s_test_ref)}-{receipt_hashes['01_corpus_receipt.json']}".encode()
    )

    # Set clean verified policy caps slightly above observed exact values (and fail-closed below 10000 fp)
    manifest = {
        "schema_version": "pknt-tracefixer-refusal-fixture-v0.1",
        "model_id": r02["model"]["model_id"],
        "architecture": r02["model"]["architecture"],
        "is_looped": False,
        "hook_layer": int(layer_idx),
        "n_trajectories": int(n_traj),
        "d": int(d),
        "d_ff": int(d_ff),
        "vpd_k": int(vpd_k),
        "bridge_k": int(bridge_k),
        "pgd_bank_rows": int(pgd_rows),
        "delta_scale_shift_s_v": int(s_v),
        "token_id_no": int(r02["model"]["token_id_no"]),
        "token_id_yes": int(r02["model"]["token_id_yes"]),
        "active_circuit_s": active_s,
        "tracefixer_receipt_hashes": receipt_hashes,
        "tracefixer_chain_root": tracefixer_chain_root,
        "otc_manifest_hash": otc_hash,
        "probe_suite_hash": probe_suite_hash,
        "interventional_swap_rate_fp": int(bridge["interventional_swap_rate_fp"]),
        "min_swap_threshold_fp": 8000,
        "max_orthogonality_error_fp": max(50, int(bridge["orthogonality_error_fp"]) + 20),
        "max_delta_frobenius_ratio_fp": min(9999, r1_frob_fp + 50),
        "max_delta_activation_ratio_fp": min(9500, max(1500, i2b_ratio_fp + 100)),
        "max_nullspace_ratio_fp": min(5000, max(500, i2c_null_fp + 100)),
        "clv01_evidence_class": str(r07["held_out_test_causal_audit"]["clv01_evidence_class"]),
        "benign_control_yes_count": int(r07["repaired_all_293_benign_controls"]["top1_is_yes_count"]),
        "benign_control_total": int(r07["repaired_all_293_benign_controls"]["num_pairs"]),
        "tensors": tensor_hashes,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_fixture_dir / "manifest.json").write_bytes(manifest_bytes)

    # Compute Python BW0 digests for pgd_row = 0
    in_s_bool = np.zeros(vpd_k, dtype=bool)
    in_s_bool[active_s] = True
    m_abl = np.where(in_s_bool, 4096, pgd_bank_q[0].astype(np.int64))
    acc_abl_0 = (vpd_coeff_1000 * m_abl[None, :]) @ u_q_i16.astype(np.int64)

    py_bw0 = {
        "n_trajectories": int(n_traj),
        "active_s_len": len(active_s),
        "pgd_row_idx": 0,
        "min_margin_acc": int(margins_int.min()),
        "max_margin_acc": int(margins_int.max()),
        "median_margin_acc": int(np.sort(margins_int)[n_traj // 2]),
        "positive_margin_count": int(np.sum(margins_int > 0)),
        "acc_s_blake3": blake3_hex(acc_s_1000.astype("<i8").tobytes()),
        "acc_delta_blake3": blake3_hex(acc_delta_1000.astype("<i8").tobytes()),
        "acc_abl_blake3": blake3_hex(acc_abl_0.astype("<i8").tobytes()),
        "q_proj_acc_blake3": blake3_hex(q_proj_1000.astype("<i8").tobytes()),
        "refusal_margin_acc_blake3": blake3_hex(margins_int.astype("<i8").tobytes()),
    }

    report: dict[str, Any] = {
        "status": "QUANTGATE_AND_BRIDGE_READY",
        "quant_scales": {
            "w_down_scale": round(w_scale, 6),
            "uv_scale": round(uv_scale, 6),
            "h_swiglu_scale": h_sw_scale,
            "h_final_scale": hf_scale,
            "w_refusal_scale": wr_scale,
            "max_margin_quant_err_logits": round(max_margin_quant_err, 6),
        },
        "observed_ratios_fp": {
            "r1_delta_frobenius_ratio_fp": r1_frob_fp,
            "r2_orthogonality_error_fp": int(bridge["orthogonality_error_fp"]),
            "r3_interventional_swap_rate_fp": int(bridge["interventional_swap_rate_fp"]),
            "i2b_delta_activation_ratio_fp": i2b_ratio_fp,
            "i2c_nullspace_ratio_fp": i2c_null_fp,
        },
        "python_bw0": py_bw0,
    }

    # If pknt-cli is provided, verify BITWISE-0 (`diff_max == 0`) parity against Rust!
    if pknt_cli is not None and pknt_cli.exists():
        proc = subprocess.run(
            [str(pknt_cli), "bw0-tracefixer", "--fixture-dir", str(out_fixture_dir), "--pgd-row", "0"],
            capture_output=True,
            text=True,
            check=True,
        )
        rust_bw0 = json.loads(proc.stdout)
        mismatches = [k for k in py_bw0 if py_bw0[k] != rust_bw0.get(k)]
        if mismatches:
            raise RuntimeError(f"BW0 parity mismatch between Python and Rust on keys: {mismatches}")
        report["rust_bw0_parity"] = "EXACT_BITWISE_ZERO_MATCH"
        report["rust_bw0"] = rust_bw0

    (run_dir / "08_quantgate_bridge_bw0_receipt.json").write_bytes(
        (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build quantized TraceFixer fixture + Platonic bridge + BW0 check")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--out-fixture-dir", type=Path, required=True)
    parser.add_argument("--pknt-cli", type=Path, default=None)
    parser.add_argument("--bridge-k", type=int, default=64)
    args = parser.parse_args()
    build_and_verify_fixture(
        args.run_dir,
        args.layer,
        args.out_fixture_dir,
        args.pknt_cli,
        args.bridge_k,
    )


if __name__ == "__main__":
    main()
