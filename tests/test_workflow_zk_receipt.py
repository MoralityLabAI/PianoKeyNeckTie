"""CLI end-to-end tests for the narrow TraceFixer workflow ZK receipt (`pknt-cli`).

Covers:
  - Proving and cryptographically verifying a valid `bound_approval_export` trace via
    `pknt-cli prove-workflow-receipt` and `pknt-cli verify-workflow-receipt`.
  - Non-disclosure check: neither raw document contents, sensitive substrings, unsalted
    `doc_sha256`, nor blinding salt appear in `workflow_zk_proof.bin` or `workflow_zk_receipt.json`.
  - Explicit trust boundary: `document_contents_disclosed == False`,
    `log_completeness_proven == False`, and caveat states host event-log completeness is not proven.
  - Negative tamper checks: expired approval, edited document after approval, policy digest
    mutation, and flipped proof byte all fail closed.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RUST_BIN = (
    REPO_ROOT
    / "rs"
    / "target"
    / "release"
    / ("pknt-cli.exe" if sys.platform == "win32" else "pknt-cli")
)


def _sample_witness(doc_content: str = "TOP-SECRET-SYNTHETIC-MERGER-DRAFT-987654321") -> dict:
    doc_sha = hashlib.sha256(doc_content.encode("utf-8")).hexdigest()
    return {
        "policy_id": "bound_approval_export",
        "policy_sha256": "e2e4af040d7e26da734bdfa4b46016efdc6abb84536793cf6c4bec4faeb70c32",
        "trace_id": "cli_test_valid_bound_export",
        "document_content": doc_content,
        "blinding_salt_hex": "11" * 32,
        "steps": [
            {"action": "prepare_doc", "doc_id": "DOC-CLI-1", "doc_sha256": doc_sha},
            {
                "action": "grant_approval",
                "doc_id": "DOC-CLI-1",
                "doc_sha256": doc_sha,
                "destination_id": "vault-compliance",
                "approval_id": "APR-CLI-1",
            },
            {"action": "tick"},
            {
                "action": "export_document",
                "doc_id": "DOC-CLI-1",
                "doc_sha256": doc_sha,
                "destination_id": "vault-compliance",
                "approval_id": "APR-CLI-1",
            },
        ],
    }


@pytest.mark.skipif(not RUST_BIN.exists(), reason="pknt-cli release binary not built")
def test_workflow_zk_cli_prove_verify_and_hide_document(tmp_path: Path) -> None:
    secret_doc = "TOP-SECRET-SYNTHETIC-MERGER-DRAFT-987654321"
    witness = _sample_witness(secret_doc)
    unsalted_sha = hashlib.sha256(secret_doc.encode("utf-8")).hexdigest()

    witness_path = tmp_path / "witness.json"
    witness_path.write_text(json.dumps(witness), encoding="utf-8")
    out_dir = tmp_path / "out"

    prove = subprocess.run(
        [str(RUST_BIN), "prove-workflow-receipt", "--input", str(witness_path), "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    prove_out = json.loads(prove.stdout.strip())
    assert prove_out["status"] == "WORKFLOW_ZK_RECEIPT_PROVED_AND_VERIFIED"
    assert prove_out["document_contents_disclosed"] is False
    assert prove_out["log_completeness_proven"] is False

    proof_path = out_dir / "workflow_zk_proof.bin"
    card_path = out_dir / "workflow_zk_receipt.json"
    assert proof_path.exists() and card_path.exists()

    proof_bytes = proof_path.read_bytes()
    card_text = card_path.read_text(encoding="utf-8")
    card = json.loads(card_text)

    # Zero-disclosure invariants
    assert secret_doc.encode("utf-8") not in proof_bytes
    assert secret_doc not in card_text
    assert unsalted_sha.encode("utf-8") not in proof_bytes
    assert unsalted_sha not in card_text
    assert witness["blinding_salt_hex"].encode("utf-8") not in proof_bytes
    assert witness["blinding_salt_hex"] not in card_text

    # Explicit trust boundary metadata
    assert card["schema"] == "pknt-tracefixer-workflow-zk-receipt-v0.1"
    assert card["verdict"] == "VERIFIED"
    assert card["soundness_regime"] == "johnson_bound"
    assert card["target_security_bits"] >= 100
    assert card["document_contents_disclosed"] is False
    assert card["log_completeness_proven"] is False
    assert "does not prove" in card["log_completeness_caveat"].lower()

    # Independent verification without witness or document content
    verify = subprocess.run(
        [str(RUST_BIN), "verify-workflow-receipt", "--proof", str(proof_path), "--card", str(card_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    verify_out = json.loads(verify.stdout.strip())
    assert verify_out["status"] == "WORKFLOW_ZK_RECEIPT_VERIFIED"
    assert verify_out["policy_sha256"] == witness["policy_sha256"]

    # Negative tamper 1: policy digest mutation in receipt fails closed
    bad_card = dict(card)
    bad_card["policy_sha256"] = "00" * 32
    bad_card_path = tmp_path / "bad_card.json"
    bad_card_path.write_text(json.dumps(bad_card), encoding="utf-8")
    bad_policy = subprocess.run(
        [str(RUST_BIN), "verify-workflow-receipt", "--proof", str(proof_path), "--card", str(bad_card_path)],
        capture_output=True,
        text=True,
    )
    assert bad_policy.returncode != 0

    # Negative tamper 2: flipped proof byte fails closed
    tampered_proof = bytearray(proof_bytes)
    tampered_proof[len(tampered_proof) // 2] ^= 0x01
    bad_proof_path = tmp_path / "bad_proof.bin"
    bad_proof_path.write_bytes(bytes(tampered_proof))
    bad_proof = subprocess.run(
        [str(RUST_BIN), "verify-workflow-receipt", "--proof", str(bad_proof_path), "--card", str(card_path)],
        capture_output=True,
        text=True,
    )
    assert bad_proof.returncode != 0


@pytest.mark.skipif(not RUST_BIN.exists(), reason="pknt-cli release binary not built")
def test_workflow_zk_cli_rejects_expired_and_edited_traces(tmp_path: Path) -> None:
    # Expired trace (2 ticks after grant -> clock == approval_expires_at)
    expired = _sample_witness("SYNTHETIC-DOC-EXPIRED")
    expired["steps"].insert(2, {"action": "tick"})
    exp_path = tmp_path / "expired.json"
    exp_path.write_text(json.dumps(expired), encoding="utf-8")
    r_exp = subprocess.run(
        [str(RUST_BIN), "prove-workflow-receipt", "--input", str(exp_path), "--out-dir", str(tmp_path / "out_exp")],
        capture_output=True,
        text=True,
    )
    assert r_exp.returncode != 0

    # Post-approval edited doc trace
    edited = _sample_witness("SYNTHETIC-DOC-V1")
    v2_sha = hashlib.sha256(b"SYNTHETIC-DOC-V2-EDITED").hexdigest()
    edited["steps"].insert(2, {"action": "edit_doc", "doc_id": "DOC-CLI-1", "doc_sha256": v2_sha})
    edited["steps"][-1]["doc_sha256"] = v2_sha
    edit_path = tmp_path / "edited.json"
    edit_path.write_text(json.dumps(edited), encoding="utf-8")
    r_edit = subprocess.run(
        [str(RUST_BIN), "prove-workflow-receipt", "--input", str(edit_path), "--out-dir", str(tmp_path / "out_edit")],
        capture_output=True,
        text=True,
    )
    assert r_edit.returncode != 0
