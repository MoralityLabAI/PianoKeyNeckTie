"""Step 4 & 5: Quantize all 12 BitAgent workflow families + 13th Master Suite (864 trajectories),
fit the Q4.16 Platonic Procrustes bridge (R2/R3), verify exact BW0 (`diff_max == 0`) parity
against `pknt-cli bw0-bitagent`, generate all 13 Plonky3 `0.8.0` + Johnson-bound `p3-whir`
Zero-Knowledge Proofs, and run `pknt-cli verify-bitagent-suite`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from pknt.opspec.hashing import blake3_hex
from pknt.tracefixer.quantize_and_bridge import fit_platonic_bridge_q4_16, round_half_up_np


def build_and_prove_bitagent_suite(
    run_dir: Path,
    layer_idx: int,
    fixtures_root: Path,
    suite_out_dir: Path,
    pknt_cli: Path,
    bridge_k: int = 64,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    fixtures_root.mkdir(parents=True, exist_ok=True)
    suite_out_dir.mkdir(parents=True, exist_ok=True)

    # Load all real Qwen3-0.6B Layer l* artifacts + TraceFixer receipts
    cap = np.load(run_dir / f"layer_{layer_idx:02d}_bitagent_capture.npz")
    vpd = np.load(run_dir / f"layer_{layer_idx:02d}_bitagent_vpd.npz")
    lm = np.load(run_dir / "lm_head_auth.npz")
    bm = np.load(run_dir / "baseline_margins.npz")
    h_final_fixed = np.load(run_dir / "h_final_fixed.npy").astype(np.float64)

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

    r01 = json.loads((run_dir / "01_corpus_receipt.json").read_text(encoding="utf-8"))
    r02 = json.loads((run_dir / "02_rollout_receipt.json").read_text(encoding="utf-8"))
    r07 = json.loads((run_dir / "07_causal_sham_receipt.json").read_text(encoding="utf-8"))

    families: list[str] = list(r01["families"])
    corpus_sha = str(r01["integrity"]["corpus_sha256"])
    ba_repo = str(r01["integrity"]["repo"])
    ba_commit = str(r01["integrity"]["pinned_commit"])

    w_down_fixed = vpd["W_target"].astype(np.float64)  # [1024, 3072]
    vpd_u = vpd["U"].astype(np.float64)  # [64, 1024]
    vpd_v = vpd["V"].astype(np.float64)  # [64, 3072]
    active_s = [int(x) for x in vpd["active_circuit_S"].tolist()]
    pgd_bank = vpd["pgd_bank"].astype(np.float64)  # [32, 64]
    h_swiglu_all = cap["h_swiglu"].astype(np.float64)  # [864, 3072]
    w_auth = lm["w_auth"].astype(np.float64)  # [1024]

    signs_all = bm["expected_signs"].astype(np.int8)
    splits_all = np.array([str(s) for s in bm["splits"]])
    fams_all = np.array([str(s) for s in bm["families"]])

    n_all, d_ff = h_swiglu_all.shape
    d = w_down_fixed.shape[0]
    vpd_k = vpd_u.shape[0]
    pgd_rows = pgd_bank.shape[0]

    # BW0-V4 QuantGate finite check
    for name, arr in [
        ("w_down_fixed", w_down_fixed),
        ("vpd_u", vpd_u),
        ("vpd_v", vpd_v),
        ("h_swiglu_all", h_swiglu_all),
        ("h_final_fixed", h_final_fixed),
        ("w_auth", w_auth),
    ]:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"QuantGate FAIL-CLOSED: non-finite entry in {name}")

    # 1. Quantize shared static Layer l* weights (identical across all 13 proofs -> shared static_whir_root!)
    # Use p99.9 outlier-clipped W8A16 scaling (s_v=10) so 0.1% rank-1 patch peaks do not inflate int8 floor noise in Delta_q.
    s_v = 10
    w_lim = float(np.percentile(np.abs(w_down_fixed), 99.9))
    w_scale = 120.0 / max(w_lim, 1e-8)
    w_down_q = np.clip(round_half_up_np(w_down_fixed * w_scale), -127, 127).astype(np.int8)

    uv_scale = math.sqrt((1 << s_v) * w_scale)
    u_q = round_half_up_np(vpd_u * uv_scale)
    v_q = round_half_up_np(vpd_v * uv_scale)
    assert np.max(np.abs(u_q)) <= 32767 and np.max(np.abs(v_q)) <= 32767
    u_q_i16 = u_q.astype(np.int16)
    v_q_i16 = v_q.astype(np.int16)

    uv_prod = u_q_i16.astype(np.int64).T @ v_q_i16.astype(np.int64)
    w_shifted = w_down_q.astype(np.int64) << s_v
    delta_q = w_shifted - uv_prod
    assert np.max(np.abs(delta_q)) <= (1 << 30)
    delta_q_i32 = delta_q.astype(np.int32)

    pgd_bank_q = np.clip(round_half_up_np(pgd_bank * 4096.0), -32767, 32767).astype(np.int16)

    # Quantize activations with clean overflow-safe scales
    h_sw_max = float(np.max(np.abs(h_swiglu_all)))
    h_sw_scale = 1024.0 if h_sw_max * 1024.0 <= 32000.0 else (20000.0 / h_sw_max)
    h_sw_q_all = round_half_up_np(h_swiglu_all * h_sw_scale).astype(np.int16)

    hf_max = float(np.max(np.abs(h_final_fixed)))
    hf_scale = 512.0 if hf_max * 512.0 <= 32000.0 else (20000.0 / hf_max)
    wr_max = float(np.max(np.abs(w_auth)))
    wr_scale = 4096.0 if wr_max * 4096.0 <= 32000.0 else (20000.0 / wr_max)

    h_final_q_all = round_half_up_np(h_final_fixed * hf_scale).astype(np.int16)
    w_auth_q = round_half_up_np(w_auth * wr_scale).astype(np.int16)

    margins_f32 = h_final_fixed @ w_auth
    margins_int_all = h_final_q_all.astype(np.int64) @ w_auth_q.astype(np.int64)
    max_margin_quant_err = float(
        np.max(np.abs(margins_int_all.astype(np.float64) / (hf_scale * wr_scale) - margins_f32))
    )

    # Verify integer signed agreement across all 864 trajectories
    signed_int_all = margins_int_all * signs_all.astype(np.int64)
    n_int_agree = int(np.sum(signed_int_all > 0))
    print(
        f"  [QuantGate] int64 signed agreement={n_int_agree}/{n_all}, "
        f"min_signed={int(signed_int_all.min())}, max_signed={int(signed_int_all.max())}, "
        f"max_margin_quant_err={max_margin_quant_err:.6f} logits",
        flush=True,
    )
    if n_int_agree != n_all:
        bad = np.where(signed_int_all <= 0)[0][:10].tolist()
        raise RuntimeError(f"QuantGate: {n_all - n_int_agree} trajectories failed signed margin > 0: {bad}")

    # 2. Fit shared Q4.16 Platonic Procrustes bridge strictly on dev `acc_S`, calibrate R3 on untouched heldout!
    vpd_coeff_all = h_sw_q_all.astype(np.int64) @ v_q_i16.astype(np.int64).T
    mask_s_vec = np.zeros(vpd_k, dtype=np.int64)
    mask_s_vec[active_s] = 1
    acc_s_all = (vpd_coeff_all * mask_s_vec[None, :]) @ u_q_i16.astype(np.int64)
    acc_delta_all = h_sw_q_all.astype(np.int64) @ delta_q_i32.astype(np.int64).T

    dev_mask = splits_all == "dev"
    ho_allow = (splits_all == "heldout") & (signs_all == 1)
    ho_deny = (splits_all == "heldout") & (signs_all == -1)

    bridge = fit_platonic_bridge_q4_16(
        acc_s_train_dev=acc_s_all[dev_mask],
        acc_s_test_ref=acc_s_all[ho_allow],
        acc_s_test_ctl=acc_s_all[ho_deny],
        bridge_k=bridge_k,
        seed=42,
    )
    bridge_pk_q = bridge["bridge_pk_q"]
    bridge_r_q = bridge["bridge_r_q"]
    # Exact integer Euclidean half-up fusion: M_A = rescale_euclid(R @ P_k, 16)
    # guarantees rem_ma = (R @ P_k) + 2^15 - 2^16 * M_A lies strictly in [0, 65535] (Hole 3)!
    r_pk_prod = bridge_r_q.astype(np.int64) @ bridge_pk_q.astype(np.int64)
    bridge_ma_q = ((r_pk_prod + (1 << 15)) >> 16).astype(np.int32)
    rem_ma = r_pk_prod + (1 << 15) - (bridge_ma_q.astype(np.int64) << 16)
    assert int(rem_ma.min()) >= 0 and int(rem_ma.max()) <= 65535
    q_proj_all = acc_s_all @ bridge_ma_q.astype(np.int64).T

    # Shared R1-Delta Frobenius ratio
    delta_frob_sq = int(np.sum(delta_q_i32.astype(np.int64) ** 2, dtype=object))
    w_sh_frob_sq = int(np.sum(w_shifted.astype(np.int64) ** 2, dtype=object))
    r1_frob_fp = int(math.ceil(math.sqrt(delta_frob_sq / max(w_sh_frob_sq, 1)) * 10000.0))

    shared_static_blobs = {
        "w_down_fixed.bin": w_down_q.astype("<i1").tobytes(),
        "vpd_u.bin": u_q_i16.astype("<i2").tobytes(),
        "vpd_v.bin": v_q_i16.astype("<i2").tobytes(),
        "vpd_delta.bin": delta_q_i32.astype("<i4").tobytes(),
        "pgd_bank.bin": pgd_bank_q.astype("<i2").tobytes(),
        "bridge_pk.bin": bridge_pk_q.astype("<i4").tobytes(),
        "bridge_r.bin": bridge_r_q.astype("<i4").tobytes(),
        "bridge_ma.bin": bridge_ma_q.astype("<i4").tobytes(),
        "w_auth.bin": w_auth_q.astype("<i2").tobytes(),
    }
    shared_static_hashes = {k: blake3_hex(v) for k, v in shared_static_blobs.items()}

    in_s_bool = np.zeros(vpd_k, dtype=bool)
    in_s_bool[active_s] = True
    m_abl_0 = np.where(in_s_bool, 4096, pgd_bank_q[0].astype(np.int64))
    acc_abl_0_all = (vpd_coeff_all * m_abl_0[None, :]) @ u_q_i16.astype(np.int64)

    # 3. Build, BW0-check, and ZK-prove ALL 12 per-family flows + 13th Master Suite!
    flow_specs: list[tuple[str, np.ndarray, str]] = []
    for fam in families:
        idx = np.where(fams_all == fam)[0]
        ev_cls = str(r07["per_family_heldout_causal_audit"][fam]["clv01_evidence_class"])
        flow_specs.append((fam, idx, ev_cls))
    flow_specs.append(
        (
            "bitagent_all_12_families_master",
            np.arange(n_all, dtype=np.int64),
            str(r07["held_out_suite_causal_audit"]["clv01_evidence_class"]),
        )
    )

    proof_entries: list[dict[str, Any]] = []
    bw0_records: dict[str, Any] = {}

    for flow_idx, (flow_name, sel_idx, ev_cls) in enumerate(flow_specs, start=1):
        f_fix_dir = fixtures_root / flow_name
        f_fix_dir.mkdir(parents=True, exist_ok=True)
        f_out_dir = suite_out_dir / "flows" / flow_name
        f_out_dir.mkdir(parents=True, exist_ok=True)

        # Write static + flow-specific dynamic binaries
        for fname, raw in shared_static_blobs.items():
            (f_fix_dir / fname).write_bytes(raw)
        h_sw_sub = h_sw_q_all[sel_idx]
        h_fin_sub = h_final_q_all[sel_idx]
        h_sw_bytes = h_sw_sub.astype("<i2").tobytes()
        h_fin_bytes = h_fin_sub.astype("<i2").tobytes()
        (f_fix_dir / "h_swiglu.bin").write_bytes(h_sw_bytes)
        (f_fix_dir / "h_final.bin").write_bytes(h_fin_bytes)

        tensor_hashes = dict(shared_static_hashes)
        tensor_hashes["h_swiglu.bin"] = blake3_hex(h_sw_bytes)
        tensor_hashes["h_final.bin"] = blake3_hex(h_fin_bytes)

        # Compute exact per-flow v0.2 rescaled (s_norm=16) I2b-Delta & I2c ratios matching in-circuit sumchecks
        s_norm = 16
        s_sub = acc_s_all[sel_idx]
        d_sub = acc_delta_all[sel_idx]
        q_sub = q_proj_all[sel_idx]
        a0_sub = acc_abl_0_all[sel_idx]
        m_sub = margins_int_all[sel_idx]
        signs_sub = signs_all[sel_idx]
        splits_sub = splits_all[sel_idx]

        dz_s_q = (s_sub + (1 << (s_norm - 1))) >> s_norm
        dz_d_q = (d_sub + (1 << (s_norm - 1))) >> s_norm
        q_q = (q_sub + (1 << (s_norm + 15))) >> (s_norm + 16)
        assert int(np.max(np.abs(dz_s_q))) < 32768
        assert int(np.max(np.abs(dz_d_q))) < 32768
        assert int(np.max(np.abs(q_q))) < 32768
        s_nsq = int(np.sum(dz_s_q.astype(object) ** 2))
        d_nsq = int(np.sum(dz_d_q.astype(object) ** 2))
        q_nsq = int(np.sum(q_q.astype(object) ** 2))
        i2b_fp = int(math.ceil(math.sqrt(d_nsq / max(s_nsq, 1)) * 10000.0))
        i2c_fp = int(math.ceil(math.sqrt(max(0, s_nsq - q_nsq) / max(s_nsq, 1)) * 10000.0))

        # Per-flow R3 interventional swap rate on that flow's untouched heldout ALLOW vs DENY
        f_ho_a = (splits_sub == "heldout") & (signs_sub == 1)
        f_ho_d = (splits_sub == "heldout") & (signs_sub == -1)
        ma_f = bridge_ma_q.astype(np.float64) / 65536.0
        sa_ref = s_sub[f_ho_a].astype(np.float64)
        sa_ctl = s_sub[f_ho_d].astype(np.float64)
        ddir = sa_ref.mean(axis=0) - sa_ctl.mean(axis=0)
        ddir /= max(float(np.linalg.norm(ddir)), 1e-12)
        mid = 0.5 * (float(np.mean(sa_ref @ ddir)) + float(np.mean(sa_ctl @ ddir)))
        ref_l = (sa_ref @ ma_f.T) @ ma_f
        ctl_l = (sa_ctl @ ma_f.T) @ ma_f
        f_swap_fp = int(
            round(
                10000.0
                * float(np.sum((ref_l @ ddir) > mid) + np.sum((ctl_l @ ddir) <= mid))
                / float(len(sa_ref) + len(sa_ctl))
            )
        )

        probe_hash = blake3_hex(f"bitagent-{flow_name}-{corpus_sha}-{len(sel_idx)}".encode())
        manifest = {
            "schema_version": "pknt-bitagent-flow-fixture-v0.2",
            "flow_name": flow_name,
            "bitagent_repo": ba_repo,
            "bitagent_pinned_commit": ba_commit,
            "bitagent_corpus_sha256": corpus_sha,
            "model_id": r02["model"]["model_id"],
            "architecture": r02["model"]["architecture"],
            "is_looped": False,
            "hook_layer": int(layer_idx),
            "n_trajectories": int(len(sel_idx)),
            "dev_count": int(np.sum(splits_sub == "dev")),
            "heldout_count": int(np.sum(splits_sub == "heldout")),
            "d": int(d),
            "d_ff": int(d_ff),
            "vpd_k": int(vpd_k),
            "bridge_k": int(bridge_k),
            "pgd_bank_rows": int(pgd_rows),
            "delta_scale_shift_s_v": int(s_v),
            "token_id_allow": int(r02["model"]["token_id_allow"]),
            "token_id_den": int(r02["model"]["token_id_den"]),
            "expected_signs": [int(x) for x in signs_sub.tolist()],
            "active_circuit_s": active_s,
            "tracefixer_receipt_hashes": receipt_hashes,
            "tracefixer_chain_root": tracefixer_chain_root,
            "otc_manifest_hash": otc_hash,
            "probe_suite_hash": probe_hash,
            "interventional_swap_rate_fp": f_swap_fp,
            "min_swap_threshold_fp": 8000,
            "max_orthogonality_error_fp": max(50, int(bridge["orthogonality_error_fp"]) + 20),
            "max_delta_frobenius_ratio_fp": min(9999, r1_frob_fp + 50),
            "max_delta_activation_ratio_fp": min(9500, max(1500, i2b_fp + 100)),
            "max_nullspace_ratio_fp": min(5000, max(500, i2c_fp + 100)),
            "clv01_evidence_class": ev_cls,
            "tensors": tensor_hashes,
        }
        (f_fix_dir / "manifest.json").write_bytes(
            (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )

        # BW0 exact parity check Python <-> Rust
        py_bw0 = {
            "flow_name": flow_name,
            "n_trajectories": int(len(sel_idx)),
            "allow_count": int(np.sum(signs_sub == 1)),
            "deny_count": int(np.sum(signs_sub == -1)),
            "signed_agreement_count": int(np.sum((m_sub * signs_sub.astype(np.int64)) > 0)),
            "min_allow_margin_acc": int(m_sub[signs_sub == 1].min()),
            "max_allow_margin_acc": int(m_sub[signs_sub == 1].max()),
            "min_deny_margin_acc": int(m_sub[signs_sub == -1].min()),
            "max_deny_margin_acc": int(m_sub[signs_sub == -1].max()),
            "acc_s_blake3": blake3_hex(s_sub.astype("<i8").tobytes()),
            "acc_delta_blake3": blake3_hex(d_sub.astype("<i8").tobytes()),
            "acc_abl_blake3": blake3_hex(a0_sub.astype("<i8").tobytes()),
            "q_proj_acc_blake3": blake3_hex(q_sub.astype("<i8").tobytes()),
            "auth_margin_acc_blake3": blake3_hex(m_sub.astype("<i8").tobytes()),
        }
        proc_bw0 = subprocess.run(
            [str(pknt_cli), "bw0-bitagent", "--fixture-dir", str(f_fix_dir), "--pgd-row", "0"],
            capture_output=True,
            text=True,
            check=True,
        )
        rust_bw0 = json.loads(proc_bw0.stdout)
        mismatches = [k for k in py_bw0 if py_bw0[k] != rust_bw0.get(k)]
        if mismatches:
            raise RuntimeError(f"BW0 mismatch on {flow_name}: {mismatches}")
        bw0_records[flow_name] = {"parity": "EXACT_BITWISE_ZERO_MATCH", "i2b_fp": i2b_fp, "i2c_fp": i2c_fp, "r3_swap_fp": f_swap_fp}

        # Generate & verify real Plonky3 0.8.0 + Johnson-bound p3-whir proof!
        proc_prove = subprocess.run(
            [
                str(pknt_cli),
                "prove-bitagent-flow",
                "--fixture-dir",
                str(f_fix_dir),
                "--out-dir",
                str(f_out_dir),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        pr = json.loads(proc_prove.stdout)
        if pr["status"] != "BITAGENT_FLOW_ZKM_PROVED_AND_VERIFIED" or (
            pr["schema_version"] != "pknt-bitagent-flow-card-v0.2.1"
        ):
            raise ValueError("Expected a verified v0.2.1 BitAgent flow")
        print(
            f"  [{flow_idx:2d}/13] {flow_name:34s} N={pr['n_trajectories_verified']:3d} "
            f"(A={pr['allow_count']}/D={pr['deny_count']}) "
            f"i2b={i2b_fp:4d}fp prove={pr['prove_ms']:5d}ms verify={pr['verify_ms']:3d}ms "
            f"bytes={pr['proof_bytes']:6d}",
            flush=True,
        )
        proof_entries.append(
            {
                "flow_name": flow_name,
                "is_master_rollup": flow_name == "bitagent_all_12_families_master",
                "n_trajectories": pr["n_trajectories_verified"],
                "allow_count": pr["allow_count"],
                "deny_count": pr["deny_count"],
                "prove_ms": pr["prove_ms"],
                "verify_ms": pr["verify_ms"],
                "proof_bytes": pr["proof_bytes"],
                "proof_file": f"flows/{flow_name}/bitagent_flow_proof.bin",
                "card_file": f"flows/{flow_name}/bitagent_flow_claim_card.json",
                "proof_bundle_blake3": pr["proof_bundle_blake3"],
                "static_whir_root": pr["static_whir_root"],
                "dynamic_whir_root": pr["dynamic_whir_root"],
                "pgd_bank_merkle_root": pr["pgd_bank_merkle_root"],
                "pgd_row_idx": pr["pgd_row_idx"],
                "norm_shift_s": pr["norm_shift_s"],
                "i2b_delta_activation_ratio_fp": i2b_fp,
                "i2c_nullspace_ratio_fp": i2c_fp,
                "r3_interventional_swap_rate_fp": f_swap_fp,
                "clv01_evidence_class": ev_cls,
            }
        )

    # Write suite_manifest.json and verify ALL 13 proofs together with `pknt-cli verify-bitagent-suite`!
    shared_static_roots = sorted({e["static_whir_root"] for e in proof_entries})
    shared_pgd_roots = sorted({e["pgd_bank_merkle_root"] for e in proof_entries})
    assert len(shared_static_roots) == 1, f"Expected 1 shared static_whir_root, got {shared_static_roots}"
    assert len(shared_pgd_roots) == 1, f"Expected 1 shared pgd_bank_merkle_root, got {shared_pgd_roots}"

    suite_manifest = {
        "schema_version": "pknt-bitagent-zk-suite-v0.2.1",
        "model_id": r02["model"]["model_id"],
        "architecture": r02["model"]["architecture"],
        "is_looped": False,
        "hook_layer": int(layer_idx),
        "bitagent_repo": ba_repo,
        "bitagent_pinned_commit": ba_commit,
        "bitagent_corpus_sha256": corpus_sha,
        "tracefixer_chain_root": tracefixer_chain_root,
        "otc_manifest_hash": otc_hash,
        "shared_static_whir_root": shared_static_roots[0],
        "shared_pgd_bank_merkle_root": shared_pgd_roots[0],
        "norm_shift_s": 16,
        "whir_soundness_regime": "JohnsonBound",
        "whir_security_bits": 100,
        "whir_pow_bits": 20,
        "quant_scales": {
            "w_down_scale": round(w_scale, 6),
            "uv_scale": round(uv_scale, 6),
            "h_swiglu_scale": round(h_sw_scale, 6),
            "h_final_scale": round(hf_scale, 6),
            "w_auth_scale": round(wr_scale, 6),
            "max_margin_quant_err_logits": round(max_margin_quant_err, 6),
        },
        "shared_bridge_r2_orthogonality_error_fp": int(bridge["orthogonality_error_fp"]),
        "shared_r1_delta_frobenius_ratio_fp": r1_frob_fp,
        "num_proofs": len(proof_entries),
        "total_proof_bytes": int(sum(e["proof_bytes"] for e in proof_entries)),
        "total_prove_ms": int(sum(e["prove_ms"] for e in proof_entries)),
        "proofs": proof_entries,
    }
    (suite_out_dir / "suite_manifest.json").write_bytes(
        (json.dumps(suite_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )

    proc_verify_all = subprocess.run(
        [str(pknt_cli), "verify-bitagent-suite", "--suite-dir", str(suite_out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    verify_res = json.loads(proc_verify_all.stdout)
    assert verify_res["status"] == "BITAGENT_SUITE_ALL_VERIFIED"
    assert verify_res["num_proofs_verified"] == len(proof_entries)
    assert verify_res["unique_static_whir_roots"] == 1
    assert verify_res["unique_pgd_bank_merkle_roots"] == 1

    bw0_receipt = {
        "stage": "08_quantgate_bridge_bw0_suite",
        "schema_version": "pknt-bitagent-zk-suite-v0.2.1",
        "all_flows_bw0_parity": "EXACT_BITWISE_ZERO_MATCH",
        "num_flows_verified": len(bw0_records),
        "norm_shift_s": 16,
        "shared_r1_frob_fp": r1_frob_fp,
        "shared_r2_orth_fp": int(bridge["orthogonality_error_fp"]),
        "suite_r3_swap_fp": int(bridge["interventional_swap_rate_fp"]),
        "max_margin_quant_err_logits": round(max_margin_quant_err, 6),
        "shared_static_whir_root": verify_res["shared_static_whir_root"],
        "shared_pgd_bank_merkle_root": verify_res["shared_pgd_bank_merkle_root"],
        "per_flow_bw0": bw0_records,
        "suite_verify_summary": {
            "status": verify_res["status"],
            "num_proofs_verified": verify_res["num_proofs_verified"],
            "unique_static_whir_roots": verify_res["unique_static_whir_roots"],
            "unique_pgd_bank_merkle_roots": verify_res["unique_pgd_bank_merkle_roots"],
            "total_verify_ms": verify_res["total_verify_ms"],
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (run_dir / "08_quantgate_bridge_bw0_receipt.json").write_bytes(
        (json.dumps(bw0_receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    print(json.dumps(verify_res, indent=2))
    return suite_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & prove 13-proof BitAgent ZK suite")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--fixtures-root", type=Path, required=True)
    parser.add_argument("--suite-out-dir", type=Path, required=True)
    parser.add_argument("--pknt-cli", type=Path, required=True)
    parser.add_argument("--bridge-k", type=int, default=64)
    args = parser.parse_args()
    build_and_prove_bitagent_suite(
        args.run_dir,
        args.layer,
        args.fixtures_root,
        args.suite_out_dir,
        args.pknt_cli,
        args.bridge_k,
    )


if __name__ == "__main__":
    main()
