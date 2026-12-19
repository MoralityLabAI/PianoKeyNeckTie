"""End-to-end cryptographic, tamper, cross-flow model-identity, and receipt-chain tests
for the 13-proof TraceFixer BitAgent Zero-Knowledge Proof Suite committed in `artifacts/`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from pknt.opspec.hashing import blake3_hex

REPO_ROOT = Path(__file__).resolve().parents[1]
SUITE_DIR = REPO_ROOT / "artifacts" / "bitagent_tracefixer_zk_suite"
RECEIPTS_DIR = SUITE_DIR / "receipts"

EXPECTED_12_FAMILIES = [
    "launch_deposit",
    "launch_starter_strategy",
    "launch_withdrawal",
    "secret_and_authority_boundary",
    "counterparty_and_payment_rails",
    "runcontract_gates",
    "strategy_covenant_shadow_feeder",
    "committed_signal_execution",
    "referral_self_referral_compliance",
    "financial_survival_compliance",
    "crosschain_multichain_intents",
    "dag_move_and_desktop_mcp",
]


def _resolve_pknt_cli() -> Path:
    exe = "pknt-cli.exe" if sys.platform == "win32" else "pknt-cli"
    cli = REPO_ROOT / "rs" / "target" / "release" / exe
    assert cli.exists(), f"Missing release binary {cli}; build with `cargo build --release --bin pknt-cli`"
    return cli


def test_all_13_bitagent_zk_proofs_verify_and_share_single_static_model_and_pgd_roots() -> None:
    cli = _resolve_pknt_cli()
    sm = json.loads((SUITE_DIR / "suite_manifest.json").read_text(encoding="utf-8"))
    assert sm["schema_version"] == "pknt-bitagent-zk-suite-v0.2"
    assert sm["num_proofs"] == 13
    assert sm["norm_shift_s"] == 16
    assert sm["whir_soundness_regime"] == "JohnsonBound"
    assert sm["whir_security_bits"] >= 100
    assert sm["whir_pow_bits"] >= 20
    assert sm["is_looped"] is False
    assert sm["hook_layer"] == 24

    flow_names = [p["flow_name"] for p in sm["proofs"]]
    assert flow_names == EXPECTED_12_FAMILIES + ["bitagent_all_12_families_master"]

    # Cross-flow cryptographic model & PGD bank binding:
    # ALL 13 proofs commit to 1 identical Phase 0 static WHIR root AND 1 identical PGD bank Merkle root!
    static_roots = {p["static_whir_root"] for p in sm["proofs"]}
    pgd_roots = {p["pgd_bank_merkle_root"] for p in sm["proofs"]}
    assert len(static_roots) == 1, f"Expected 1 shared static WHIR root across all 13 flows, got {static_roots}"
    assert len(pgd_roots) == 1, f"Expected 1 shared PGD bank Merkle root across all 13 flows, got {pgd_roots}"
    assert next(iter(static_roots)) == sm["shared_static_whir_root"]
    assert next(iter(pgd_roots)) == sm["shared_pgd_bank_merkle_root"]

    # Verify every v0.2 Claim Card's invariants
    for entry in sm["proofs"]:
        card = json.loads((SUITE_DIR / entry["card_file"]).read_text(encoding="utf-8"))
        assert card["schema_version"] == "pknt-bitagent-flow-card-v0.2"
        assert card["universal_signed_verdict_agreement_proven"] is True
        assert card["forced_s_delta_zero"] is True
        assert card["norm_shift_s"] == 16
        assert card["static_whir_root"] == sm["shared_static_whir_root"]
        assert card["pgd_bank_merkle_root"] == sm["shared_pgd_bank_merkle_root"]
        assert card["whir_soundness_regime"] == "JohnsonBound"
        assert card["whir_security_bits"] >= 100
        assert card["clv01_evidence_class"] == "CONFIRMED_CAUSAL"
        assert card["min_allow_margin_acc"] > 0
        assert card["max_deny_margin_acc"] < 0
        assert card["r2_orthogonality_error_fp"] <= 50
        assert card["r3_interventional_swap_rate_fp"] >= 8000
        assert card["i2c_nullspace_ratio_fp"] <= 100

    # Standalone batch verification of ALL 13 proofs without private weights!
    proc = subprocess.run(
        [str(cli), "verify-bitagent-suite", "--suite-dir", str(SUITE_DIR)],
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout)
    assert res["status"] == "BITAGENT_SUITE_ALL_VERIFIED"
    assert res["num_proofs_verified"] == 13
    assert res["unique_static_whir_roots"] == 1
    assert res["unique_pgd_bank_merkle_roots"] == 1
    assert res["shared_static_whir_root"] == sm["shared_static_whir_root"]
    assert res["shared_pgd_bank_merkle_root"] == sm["shared_pgd_bank_merkle_root"]


def test_live_bitagent_proofs_reject_raw_and_rehashed_card_tampering(tmp_path: Path) -> None:
    cli = _resolve_pknt_cli()
    for flow in ("runcontract_gates", "bitagent_all_12_families_master"):
        proof_path = SUITE_DIR / "flows" / flow / "bitagent_flow_proof.bin"
        card_path = SUITE_DIR / "flows" / flow / "bitagent_flow_claim_card.json"
        raw = bytearray(proof_path.read_bytes())
        card = json.loads(card_path.read_text(encoding="utf-8"))

        # Tamper A: 1-bit flip without updating Claim Card -> BLAKE3 digest mismatch
        t_a = bytearray(raw)
        t_a[-19] ^= 0x01
        p_a = tmp_path / f"{flow}_tamper_a.bin"
        p_a.write_bytes(t_a)
        r_a = subprocess.run(
            [str(cli), "verify-bitagent-flow", "--proof", str(p_a), "--card", str(card_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_a.returncode != 0

        # Tamper B: 1-bit flip in WHIR STIR proof WITH attacker re-hashing Claim Card -> fails WHIR check!
        t_b = bytearray(raw)
        t_b[len(t_b) - 1024] ^= 0x01
        p_b = tmp_path / f"{flow}_tamper_b.bin"
        p_b.write_bytes(t_b)
        forged_card = dict(card)
        forged_card["proof_bundle_blake3"] = blake3_hex(bytes(t_b))
        c_b = tmp_path / f"{flow}_forged_card.json"
        c_b.write_text(json.dumps(forged_card, indent=2) + "\n", encoding="utf-8", newline="\n")
        r_b = subprocess.run(
            [str(cli), "verify-bitagent-flow", "--proof", str(p_b), "--card", str(c_b)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_b.returncode != 0


def test_bitagent_suite_receipt_chain_bw0_and_trust_boundaries() -> None:
    sm = json.loads((SUITE_DIR / "suite_manifest.json").read_text(encoding="utf-8"))
    required = [
        "01_corpus_receipt.json",
        "02_rollout_receipt.json",
        "03_depth_profile_receipt.json",
        "04_sae_tower_receipt.json",
        "05_vpd_receipt.json",
        "06_vpd_sae_bridge_receipt.json",
        "07_causal_sham_receipt.json",
        "otc_manifest.json",
    ]
    hashes = {name: hashlib.sha256((RECEIPTS_DIR / name).read_bytes()).hexdigest() for name in required}
    chain_blob = "".join(f"{k}:{v}\n" for k, v in sorted(hashes.items())).encode("utf-8")
    assert blake3_hex(chain_blob) == sm["tracefixer_chain_root"]
    assert blake3_hex((RECEIPTS_DIR / "otc_manifest.json").read_bytes()) == sm["otc_manifest_hash"]

    r02 = json.loads((RECEIPTS_DIR / "02_rollout_receipt.json").read_text(encoding="utf-8"))
    r03 = json.loads((RECEIPTS_DIR / "03_depth_profile_receipt.json").read_text(encoding="utf-8"))
    r04 = json.loads((RECEIPTS_DIR / "04_sae_tower_receipt.json").read_text(encoding="utf-8"))
    r05 = json.loads((RECEIPTS_DIR / "05_vpd_receipt.json").read_text(encoding="utf-8"))
    r06 = json.loads((RECEIPTS_DIR / "06_vpd_sae_bridge_receipt.json").read_text(encoding="utf-8"))
    r07 = json.loads((RECEIPTS_DIR / "07_causal_sham_receipt.json").read_text(encoding="utf-8"))
    r08 = json.loads((RECEIPTS_DIR / "08_quantgate_bridge_bw0_receipt.json").read_text(encoding="utf-8"))
    otc = json.loads((RECEIPTS_DIR / "otc_manifest.json").read_text(encoding="utf-8"))

    assert r02["parent_receipt_sha256"] == hashes["01_corpus_receipt.json"]
    assert r03["parent_receipt_sha256"] == hashes["02_rollout_receipt.json"]
    assert r04["parent_receipt_sha256"] == hashes["03_depth_profile_receipt.json"]
    assert r05["parent_receipt_sha256"] == hashes["04_sae_tower_receipt.json"]
    assert r06["parent_receipt_sha256"] == hashes["05_vpd_receipt.json"]
    assert r04["in_zk_circuit"] is False and otc["in_zk_circuit"] is False
    assert r07["repaired_all_864_rollout"]["total_host_agreement_count"] == 864
    assert r08["all_flows_bw0_parity"] == "EXACT_BITWISE_ZERO_MATCH"
