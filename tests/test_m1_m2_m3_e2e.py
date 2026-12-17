"""End-to-end M1, M2, and M3 verification suite for PianoKeyNeckTie (`pknt`).

Covers:
  - M1: TraceFixer `bw0-bisect`, Johnson-bound `p3-whir` CLI `prove` + `verify-proof` + `verify-card`,
        schema conformance against `specs/zkm_cc_v0_1.schema.json`, and negative tamper rejection.
  - M2: Off-circuit CEGAR oracle loop (`py/pknt/oracle/cegar.py`), `_rowshuf0` Parquet shards,
        160-step carried PGD ladder, `otc/0.1` validation, BW0-V4 `QuantGate` (mixed-dtype,
        NaN/Inf, `--attention-impl auto`, `_rowshuf0` rejections), and unified VPD + Tinker LoRA IR.
  - M3: Platonic Bridge (`py/pknt/bridge/procrustes.py`) with k=256 top-PCA + orthogonal Procrustes,
        R2 orthonormality, R3 interventional swap calibration defeating the 5%-depth passive
        similarity trap, Tier-3 `ACTIVE_DARK_MEMORY_PROBE` CLI prove/verify, and 1B dense
        host-RAM RS codeword streaming budget (< 16 GiB VRAM).
  - Trust boundary audit: zero `sae_lens` / `transformer_lens` imports inside Rust proving crates.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from pknt.bridge.procrustes import (
    PlatonicBridge,
    fit_platonic_bridge,
    prepare_active_dark_memory_probe,
    run_r3_interventional_swap_calibration,
    verify_r2_orthonormality,
)
from pknt.bw0.harness import bw0_bisect, run_three_lane_gate, seal_fixture
from pknt.compiler.quant_gate import QuantGateError, run_quant_gate_and_export
from pknt.opspec.hashing import blake3_hex
from pknt.opspec.m0_block import load_m0_fixture, run_m0_forward_exact
from pknt.oracle.cegar import run_cegar_loop

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "m0_swiglu_1l"
OPSPEC_PATH = REPO_ROOT / "specs" / "zk_opspec_v0_1.toml"
RUST_BIN = (
    REPO_ROOT
    / "rs"
    / "target"
    / "release"
    / ("pknt-cli.exe" if sys.platform == "win32" else "pknt-cli")
)


def _validate_required_keys(obj: dict, schema_path: Path) -> None:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    for key in schema["required"]:
        assert key in obj, f"Missing required schema key {key!r} from {schema_path.name}"


def test_trust_boundary_no_sae_in_rust_prover_crates() -> None:
    """Strict OTC v0.1 invariant: zero SAE code or imports inside rs/pknt-circuit or rs/pknt-whir."""
    for crate in ("pknt-circuit", "pknt-whir"):
        for rs_file in (REPO_ROOT / "rs" / crate / "src").rglob("*.rs"):
            text = rs_file.read_text(encoding="utf-8").lower()
            assert "sae_lens" not in text, f"Forbidden sae_lens reference in {rs_file}"
            assert "transformer_lens" not in text, f"Forbidden transformer_lens in {rs_file}"


def test_m1_tracefixer_bw0_bisect_localizes_and_converges(tmp_path: Path) -> None:
    f_dig, lut_dig = seal_fixture(FIXTURE_DIR, OPSPEC_PATH)
    d_ref = tmp_path / "lane_a"
    d_act = tmp_path / "lane_b"
    subprocess.run(
        [
            sys.executable, "-m", "pknt.opspec.gpu_lane",
            "--fixture-dir", str(FIXTURE_DIR),
            "--opspec", str(OPSPEC_PATH),
            "--out-dir", str(d_ref),
            "--batch-size", "2",
            "--batch-invariant",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable, "-m", "pknt.compiler.vpd_int_lane",
            "--fixture-dir", str(FIXTURE_DIR),
            "--opspec", str(OPSPEC_PATH),
            "--out-dir", str(d_act),
            "--batch-size", "2",
            "--attention-impl", "xla",
        ],
        check=True,
    )

    clean = bw0_bisect(d_ref, d_act, f_dig, lut_dig)
    assert clean.status == "CONVERGED_BW0"
    assert clean.divergence is None
    assert clean.patch_coord_delta == 0

    # Inject a 1-LSB rounding fault into tap index 2 (`03_post_rmsnorm_mlp`)
    meta_p = d_act / "trace.meta.json"
    blob_p = d_act / "trace.bin"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    raw = bytearray(blob_p.read_bytes())
    c2 = meta["checkpoints"][2]
    off = c2["blob_offset"]
    val = int.from_bytes(raw[off : off + 8], "little", signed=True)
    raw[off : off + 8] = (val + 1).to_bytes(8, "little", signed=True)
    blob_p.write_bytes(bytes(raw))
    c2["blake3"] = blake3_hex(bytes(raw[off : off + c2["blob_len"]]))
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")

    rep = bw0_bisect(d_ref, d_act, f_dig, lut_dig)
    assert rep.status == "DIVERGENCE_LOCALIZED"
    assert rep.first_divergent_tap_idx == 2
    assert rep.divergence is not None
    assert rep.divergence.tap_id == "03_post_rmsnorm_mlp"
    assert rep.divergence.fault_class == "HALF_ULP_TIE_MISMATCH"
    assert rep.patch_coord_delta == -1
    assert "round_half_up_euclid" in rep.remediation_hint


def test_m3_platonic_bridge_k256_r2_r3_and_passive_trap() -> None:
    """Tests top-256 PCA + orthogonal Procrustes, R2, R3 swap, and the 5%-depth passive trap."""
    rng = np.random.default_rng(42)
    d, k, n = 512, 256, 384

    # Construct true causal concept subspace (first 16 dims) + rich 256-d anchor manifold
    basis_true, _ = np.linalg.qr(rng.standard_normal((d, k)))
    # Anchor coordinates in R^k (unit-ish scale * 4096 for Q4.12)
    y_anchor = rng.standard_normal((n, k)) * 1200.0
    # Binary causal concept encoded in anchor dims [0..8]
    labels = (np.sum(y_anchor[:, :8], axis=1) >= 0.0).astype(np.int64)
    # Private activations X = Y @ R_true @ P_true + small noise
    r_true, _ = np.linalg.qr(rng.standard_normal((k, k)))
    x_private = (y_anchor @ r_true) @ basis_true.T + rng.standard_normal((n, d)) * 15.0
    x_q4_12 = np.clip(np.rint(x_private), -16000, 16000).astype(np.int64)

    # Downstream causal classifier operates on private activations through the true causal vector
    w_causal_anchor = np.zeros(k, dtype=np.float64)
    w_causal_anchor[:8] = 1.0
    w_causal_private = (w_causal_anchor @ r_true) @ basis_true.T

    def classifier(acts: np.ndarray) -> np.ndarray:
        return (acts.astype(np.float64) @ w_causal_private >= 0.0).astype(np.int64)

    bridge = fit_platonic_bridge(x_q4_12, y_anchor, k=k)
    assert bridge.k == 256
    r2 = verify_r2_orthonormality(bridge, max_orthogonality_error_fp=50)
    assert r2.passed, f"R2 failed: {r2}"
    assert r2.fused_consistency_max_err == 0

    # Pair opposite-label calibration probes
    pos_idx = np.where(labels == 1)[0][:64]
    neg_idx = np.where(labels == 0)[0][:64]
    m_pairs = min(len(pos_idx), len(neg_idx))
    src = x_q4_12[neg_idx[:m_pairs]]
    tgt = x_q4_12[pos_idx[:m_pairs]]
    y_src = labels[neg_idx[:m_pairs]]
    y_tgt = labels[pos_idx[:m_pairs]]

    r3 = run_r3_interventional_swap_calibration(
        bridge=bridge,
        source_acts_q4_12=src,
        target_acts_q4_12=tgt,
        source_labels=y_src,
        target_labels=y_tgt,
        downstream_classifier=classifier,
        orthogonality_error_fp=r2.orthogonality_error_fp,
        min_swap_threshold_fp=8000,
        max_nullspace_ratio_fp=2000,
    )
    assert r3.passed, f"True causal bridge should pass R3: {r3}"
    assert r3.interventional_swap_rate_fp >= 9500
    assert r3.nullspace_bound_passed

    # 5%-depth passive similarity trap: project ONLY onto the orthogonal complement of basis_true!
    # A deceptive bridge aligned to nuisance dimensions can show non-trivial passive similarity
    # on nuisance correlations but CANNOT flip causal labels under interventional patching.
    null_proj = np.eye(d) - basis_true @ basis_true.T
    u_null, _, _ = np.linalg.svd(null_proj)
    p_trap_f = u_null[:, :k].T
    p_trap_q = np.rint(p_trap_f * 65536.0).astype("<i4")
    r_eye_q = (np.eye(k, dtype=np.int64) * 65536).astype("<i4")
    trap_bridge = PlatonicBridge(
        d=d,
        k=k,
        mu_a_q4_12=bridge.mu_a_q4_12,
        p_k_q4_16=p_trap_q,
        r_q4_16=r_eye_q,
        m_a_q4_16=p_trap_q,
        scale_fp=10_000,
        commit_hash=blake3_hex(p_trap_q.tobytes()),
    )
    r3_trap = run_r3_interventional_swap_calibration(
        bridge=trap_bridge,
        source_acts_q4_12=src,
        target_acts_q4_12=tgt,
        source_labels=y_src,
        target_labels=y_tgt,
        downstream_classifier=classifier,
        orthogonality_error_fp=0,
        min_swap_threshold_fp=8000,
        max_nullspace_ratio_fp=2000,
    )
    assert not r3_trap.passed, "Deceptive nullspace/passive trap bridge MUST fail R3!"
    assert r3_trap.interventional_swap_rate_fp < 2000


def test_m2_quant_gate_fail_closed_rejections(tmp_path: Path) -> None:
    """BW0-V4 QuantGate MUST fail closed on mixed dtypes, NaN, auto attention, and non-_rowshuf0."""
    fix = load_m0_fixture(FIXTURE_DIR)
    uv_scale = math.sqrt(float(1 << 19))
    base_float = {
        k: (fix.weights[k].astype(np.float32) / 128.0)
        for k in ("W_embed", "W_q", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down")
    }
    base_float["vpd_U"] = fix.weights["vpd_U"].astype(np.float32) / uv_scale
    base_float["vpd_V"] = fix.weights["vpd_V"].astype(np.float32) / uv_scale
    base_float["bridge_P_k"] = fix.weights["bridge_P_k"].astype(np.float32) / 65536.0
    base_float["bridge_R"] = fix.weights["bridge_R"].astype(np.float32) / 65536.0
    base_float["bridge_mu_A"] = fix.weights["bridge_mu_A"].astype(np.float32) / 4096.0

    # 1. Mixed-dtype rejection (float16 mixed with float32)
    mixed = dict(base_float)
    mixed["W_q"] = mixed["W_q"].astype(np.float16)
    with pytest.raises(QuantGateError) as exc1:
        run_quant_gate_and_export(
            mixed,
            fix.weights["vpd_active_mask"],
            fix.weights["pgd_bank"],
            fix.tokens,
            fix.doc_ids,
            "m2_test_rowshuf0",
            int(fix.meta["eos_token_id"]),
            tmp_path / "mixed",
        )
    assert exc1.value.code == "MIXED_DTYPE_CHECKPOINT"

    # 2. NaN rejection
    nan_ckpt = dict(base_float)
    nan_ckpt["W_o"] = nan_ckpt["W_o"].copy()
    nan_ckpt["W_o"][0, 0] = np.float32("nan")
    with pytest.raises(QuantGateError) as exc2:
        run_quant_gate_and_export(
            nan_ckpt,
            fix.weights["vpd_active_mask"],
            fix.weights["pgd_bank"],
            fix.tokens,
            fix.doc_ids,
            "m2_test_rowshuf0",
            int(fix.meta["eos_token_id"]),
            tmp_path / "nan",
        )
    assert exc2.value.code == "NON_FINITE_WEIGHTS"

    # 3. Forbidden `--attention-impl auto`
    with pytest.raises(QuantGateError) as exc3:
        run_quant_gate_and_export(
            base_float,
            fix.weights["vpd_active_mask"],
            fix.weights["pgd_bank"],
            fix.tokens,
            fix.doc_ids,
            "m2_test_rowshuf0",
            int(fix.meta["eos_token_id"]),
            tmp_path / "auto_attn",
            attention_impl="auto",
        )
    assert exc3.value.code == "FORBIDDEN_AUTO_ATTENTION"

    # 4. Missing `_rowshuf0` suffix
    with pytest.raises(QuantGateError) as exc4:
        run_quant_gate_and_export(
            base_float,
            fix.weights["vpd_active_mask"],
            fix.weights["pgd_bank"],
            fix.tokens,
            fix.doc_ids,
            "raw_unshuffled_shard",
            int(fix.meta["eos_token_id"]),
            tmp_path / "bad_ref",
        )
    assert exc4.value.code == "INVALID_ROWSHUF_CONTRACT"


def test_full_m2_cegar_quantgate_m3_bridge_and_m1_whir_cli_pipeline(tmp_path: Path) -> None:
    """Full end-to-end M2 -> M3 -> M1 pipeline:
    CEGAR oracle -> _rowshuf0 Parquet + 160-step PGD -> Platonic bridge -> QuantGate + Tinker LoRA
    -> 3-lane BW0_PASS -> pknt-cli Johnson-bound WHIR prove/verify (Passive + Active Dark Memory)
    -> 1B host-RAM streaming budget verification!
    """
    assert RUST_BIN.is_file(), f"Missing release pknt-cli binary at {RUST_BIN}"

    fix = load_m0_fixture(FIXTURE_DIR)
    f_dig, _ = seal_fixture(FIXTURE_DIR, OPSPEC_PATH)

    # Reject `--attention-impl auto` in CEGAR fail-closed
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        run_cegar_loop(fix, f_dig, tmp_path / "bad_cegar", target_attention_impl="auto")

    # 1. Run M2 multi-round CEGAR oracle loop on the unrefined high-Delta M0 fixture
    cegar_dir = tmp_path / "m2_cegar"
    cegar = run_cegar_loop(
        fixture=fix,
        fixture_digest=f_dig,
        out_dir=cegar_dir,
        max_rounds=4,
        max_delta_frobenius_ratio_fp=1500,
        max_delta_activation_ratio_fp=1500,
        pgd_audit_ladder_steps=(20, 40, 80, 160),
        batch_size=8,
    )
    assert cegar.rounds_executed >= 2
    assert cegar.final_delta_frob_ratio_fp <= 1500
    assert cegar.final_delta_activation_ratio_fp <= 1500
    assert set(cegar.ladder_objectives_final.keys()) == {20, 40, 80, 160}

    # Verify emitted `_rowshuf0` Parquet shard via pyarrow + OTC v0.1 JSON schema
    pq_file = cegar_dir / "shards" / f"{cegar.otc.converged_focus_shard.dataset_ref}.parquet"
    assert pq_file.is_file()
    tbl = pq.read_table(pq_file)
    assert tbl.column_names == ["input_ids", "doc_ids"]
    assert tbl.num_rows == fix.tokens.shape[0]
    otc_json = json.loads((cegar_dir / "otc_manifest.json").read_text(encoding="utf-8"))
    _validate_required_keys(otc_json, REPO_ROOT / "specs" / "otc_v0_1.schema.json")

    # 2. Fit M3 Platonic bridge (k=32 matching M0) on CEGAR-refined active dz_S activations
    refined_weights = dict(fix.weights)
    refined_weights["W_down"] = cegar.refined_w_down
    refined_weights["vpd_U"] = cegar.refined_vpd_u
    refined_weights["vpd_V"] = cegar.refined_vpd_v
    refined_weights["vpd_Delta"] = cegar.refined_vpd_delta
    refined_weights["pgd_bank"] = cegar.refined_pgd_bank
    refined_fix = type(fix)(
        meta=fix.meta,
        weights=refined_weights,
        tokens=fix.tokens,
        doc_ids=fix.doc_ids,
        luts=fix.luts,
    )
    ckpts, _, _, _ = run_m0_forward_exact(
        refined_fix, f_dig, batch_size=16, mode="PREFILL_PLUS_ABLATED_SUFFIX"
    )
    dz_s_all = {n: a for n, _, _, a in ckpts}["05_post_vpd_split.delta_z_S"]
    dz_s_flat = dz_s_all.reshape(-1, int(fix.meta["d"]))

    # Synthetic frozen public Platonic anchor targets (aligned with top-32 PCA of dz_S)
    rng = np.random.default_rng(7)
    r_anchor, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    xc = dz_s_flat.astype(np.float64) - np.mean(dz_s_flat.astype(np.float64), axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    anchor_y = (xc @ vt[:32].T) @ r_anchor.T
    bridge = fit_platonic_bridge(dz_s_flat, anchor_y, k=32)
    r2_rep = verify_r2_orthonormality(bridge, max_orthogonality_error_fp=50)
    assert r2_rep.passed

    # 3. Export unified LowRank-IR fixture (VPD + Tinker KL0 LoRA + Platonic Bridge) via QuantGate
    uv_scale = math.sqrt(float(1 << 19))
    float_ckpt = {
        k: (refined_weights[k].astype(np.float64) / 128.0)
        for k in ("W_embed", "W_q", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down")
    }
    float_ckpt["vpd_U"] = refined_weights["vpd_U"].astype(np.float64) / uv_scale
    float_ckpt["vpd_V"] = refined_weights["vpd_V"].astype(np.float64) / uv_scale
    float_ckpt["bridge_P_k"] = bridge.p_k_q4_16.astype(np.float64) / 65536.0
    float_ckpt["bridge_R"] = bridge.r_q4_16.astype(np.float64) / 65536.0
    float_ckpt["bridge_mu_A"] = bridge.mu_a_q4_12.astype(np.float64) / 4096.0

    # Attach a Tinker KL0 LoRA adapter compiled into the same unified LowRank-IR container
    lora_a = rng.normal(0.0, 0.05, size=(16, 256)).astype(np.float64)
    lora_b = rng.normal(0.0, 0.05, size=(256, 16)).astype(np.float64)

    exported_dir = tmp_path / "exported_lowrank_ir"
    qg = run_quant_gate_and_export(
        float_checkpoint=float_ckpt,
        vpd_active_mask=refined_weights["vpd_active_mask"],
        pgd_bank=cegar.refined_pgd_bank,
        tokens=fix.tokens,
        doc_ids=fix.doc_ids,
        dataset_ref=cegar.otc.converged_focus_shard.dataset_ref,
        eos_token_id=int(fix.meta["eos_token_id"]),
        out_dir=exported_dir,
        attention_impl="xla",
        max_weight_drift_fp=500,
        max_delta_frobenius_ratio_fp=1500,
        lora_adapters={"attn_o": (lora_a, lora_b, 16.0)},
    )
    assert qg.status == "QUANT_GATE_PASS"
    assert qg.vpd_exact_faithfulness_max_err == 0
    assert "tinker_lora:attn_o" in qg.blocks_compiled

    # 4. Run 3-lane BW0 gate on the freshly exported LowRank-IR fixture!
    bw0_res = run_three_lane_gate(
        fixture_dir=exported_dir,
        opspec_path=OPSPEC_PATH,
        rust_bin=RUST_BIN,
        batch_sizes=[1, 2],
        mode="PREFILL_PLUS_ABLATED_SUFFIX",
        skip_rust=False,
    )
    assert bw0_res["status"] == "BW0_PASS"
    assert bw0_res["lanes"] == ["gpu-bi-fp", "vpd-oracle-int", "zk-witness"]

    # 5. Run Rust `pknt-cli prove`, `verify-proof`, and `verify-card` under STRICT contract caps!
    policy_path = tmp_path / "strict_policy.json"
    policy = {
        "otc_manifest_hash": blake3_hex((cegar_dir / "otc_manifest.json").read_bytes()),
        "probe_suite_hash": cegar.otc.calibration_probe_shard.parquet_merkle_root,
        "num_probes": 32,
        "interventional_swap_rate_fp": 9500,
        "min_swap_threshold_fp": 8000,
        "max_orthogonality_error_fp": 50,
        "max_delta_frobenius_ratio_fp": 1500,
        "max_logit_delta_fp": 100_000_000,
        "max_delta_activation_ratio_fp": 1500,
        "max_nullspace_ratio_fp": 2000,
    }
    policy_path.write_text(json.dumps(policy, indent=2), encoding="utf-8", newline="\n")

    proof_out = tmp_path / "proof_passive"
    proc_prove = subprocess.run(
        [
            str(RUST_BIN), "prove",
            "--fixture-dir", str(exported_dir),
            "--opspec", str(OPSPEC_PATH),
            "--out-dir", str(proof_out),
            "--batch-size", "2",
            "--policy", str(policy_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    prove_json = json.loads(proc_prove.stdout)
    assert prove_json["status"] == "ZKM_PROOF_EMITTED_AND_VERIFIED"
    assert prove_json["claim_tier"] == "TIER_2_CAUSAL_STATISTICAL"
    assert prove_json["delta_activation_ratio_fp"] <= 1500
    assert prove_json["nullspace_energy_ratio_fp"] <= 2000
    assert prove_json["orthogonality_error_fp"] <= 50

    card_path = proof_out / "zkm_claim_card.json"
    proof_bin = proof_out / "zkm_proof.bin"
    _validate_required_keys(
        json.loads(card_path.read_text(encoding="utf-8")),
        REPO_ROOT / "specs" / "zkm_cc_v0_1.schema.json",
    )

    proc_vp = subprocess.run(
        [str(RUST_BIN), "verify-proof", "--proof", str(proof_bin), "--card", str(card_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc_vp.stdout)["status"] == "ZKM_PROOF_VERIFIED"

    proc_vc = subprocess.run(
        [str(RUST_BIN), "verify-card", "--card", str(card_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc_vc.stdout)["status"] == "ZKM_CC_POLICY_PASS"

    # Tamper proof binary by 1 bit -> verify-proof MUST fail closed!
    tampered_bin = tmp_path / "tampered_proof.bin"
    raw_proof = bytearray(proof_bin.read_bytes())
    raw_proof[len(raw_proof) // 2] ^= 0x01
    tampered_bin.write_bytes(bytes(raw_proof))
    bad_vp = subprocess.run(
        [str(RUST_BIN), "verify-proof", "--proof", str(tampered_bin), "--card", str(card_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad_vp.returncode != 0

    # 6. Tier-3 ACTIVE_DARK_MEMORY_PROBE CLI end-to-end prove & verify!
    target_anchor_path = tmp_path / "dark_anchor.json"
    prepare_active_dark_memory_probe(
        bridge,
        np.array([2048 if i % 2 == 0 else -1024 for i in range(32)], dtype=np.int64),
        out_json_path=target_anchor_path,
    )
    dark_out = tmp_path / "proof_dark"
    proc_dark = subprocess.run(
        [
            str(RUST_BIN), "active-dark-memory-probe",
            "--fixture-dir", str(exported_dir),
            "--opspec", str(OPSPEC_PATH),
            "--out-dir", str(dark_out),
            "--batch-size", "2",
            "--policy", str(policy_path),
            "--target-anchor-json", str(target_anchor_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dark_json = json.loads(proc_dark.stdout)
    assert dark_json["status"] == "ZKM_PROOF_EMITTED_AND_VERIFIED"
    assert dark_json["claim_tier"] == "TIER_3_ACTIVE_DARK_MEMORY"
    assert dark_json["active_dark_memory_max_logit_shift"] > 0

    # 7. M3 1B Dense Host-RAM Streaming Budget CLI verification (< 16 GiB VRAM)
    proc_stream = subprocess.run(
        [str(RUST_BIN), "stream-1b-budget"],
        capture_output=True,
        text=True,
        check=True,
    )
    budget = json.loads(proc_stream.stdout)
    assert budget["total_params"] >= 1_000_000_000
    assert budget["unstreamed_rs_codeword_bytes"] > 16 * 1024**3
    assert budget["peak_device_working_bytes"] < 16 * 1024**3
    assert budget["fits_within_vram_budget"] is True
