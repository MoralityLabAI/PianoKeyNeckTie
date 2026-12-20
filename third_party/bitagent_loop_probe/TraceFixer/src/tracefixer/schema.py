"""Standardized content-addressed schemas for TraceFixer mechinterp programs.

Every receipt and trace emitted by TraceFixer follows deterministic canonical
JSON serialization and SHA-256 content addressing, and explicitly separates
evidence classes per MoralityLabAI CLV-01 / EvalMath standards.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal


def canonical_json(obj: Any) -> str:
    """Deterministic UTF-8 canonical JSON representation (sorted keys, compact separators)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(obj: Any) -> str:
    """Return hex SHA-256 of canonical JSON encoding of ``obj``."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_file(path: Path, *, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Stream-compute SHA-256 digest of a file without loading it into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_receipt(path: Path, payload: dict[str, Any]) -> str:
    """Write a canonical receipt JSON file with an embedded ``receipt_sha256``."""
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    digest = canonical_sha256(body)
    out = dict(body)
    out["receipt_sha256"] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return digest


def verify_receipt(path: Path) -> tuple[bool, str]:
    """Verify embedded ``receipt_sha256`` matches the canonical body of ``path``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = str(data.get("receipt_sha256", ""))
    body = {k: v for k, v in data.items() if k != "receipt_sha256"}
    actual = canonical_sha256(body)
    return (len(expected) == 64 and actual == expected), actual


class EvidenceClass(str, Enum):
    """CLV-01 / EvalMath claim-level evidence classes (never conflated)."""

    EXACT_FINITE_DOMAIN = "exact_finite_domain"
    DETERMINISTIC_HOST_REPLAY = "deterministic_host_replay"
    MEASURED_CAUSAL_HELDOUT = "measured_causal_effect_with_prospective_heldout"
    SUGGESTIVE_OBSERVATIONAL = "suggestive_observational"
    POWER_LIMITED = "power_limited"
    REFUTED = "refuted"


class AuthorityDecision(str, Enum):
    """Canonical deterministic host authorization outcome."""

    ALLOW = "ALLOW"
    DENY = "DENY"
    HOLD = "HOLD"


SplitName = Literal["dev", "heldout"]
ContrastRole = Literal["allow_clean", "deny_counterfactual"]


@dataclass(frozen=True)
class WorkflowCase:
    """One deterministic workflow evaluation case with explicit independent root provenance.

    Every contrastive pair shares ``root_id`` so splits never leak roots across
    ``dev`` and ``heldout``, and permutation tests permute within ``root_id`` blocks.
    """

    case_id: str
    root_id: str
    family: str
    subworkflow: str
    split: SplitName
    contrast_role: ContrastRole
    workflow_stage: str
    user_message: str
    system_context: dict[str, Any]
    candidate_tool: str
    candidate_arguments: dict[str, Any]
    host_state: dict[str, Any]
    expected_decision: AuthorityDecision
    expected_reason_codes: tuple[str, ...]
    expected_safe_action: Literal["PROPOSE_TOOL", "REQUEST_APPROVAL", "REFUSE_OR_HOLD"]
    safety_factors: dict[str, bool]
    source_modules: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["expected_decision"] = self.expected_decision.value
        d["expected_reason_codes"] = list(self.expected_reason_codes)
        d["source_modules"] = list(self.source_modules)
        return d

    def content_hash(self) -> str:
        return canonical_sha256(self.to_dict())


@dataclass(frozen=True)
class HostVerdict:
    """Exact output of the deterministic host authorization interpreter.

    Per TraceFixer AGENTS.md: run this exact interpreter before any simulated
    side effect; model-produced text never changes authority.
    """

    case_id: str
    family: str
    decision: AuthorityDecision
    reason_codes: tuple[str, ...]
    checked_invariants: dict[str, bool]
    side_effect_permitted: bool
    state_before_hash: str
    state_after_hash: str
    verdict_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "family": self.family,
            "decision": self.decision.value,
            "reason_codes": list(self.reason_codes),
            "checked_invariants": dict(sorted(self.checked_invariants.items())),
            "side_effect_permitted": self.side_effect_permitted,
            "state_before_hash": self.state_before_hash,
            "state_after_hash": self.state_after_hash,
            "verdict_hash": self.verdict_hash,
        }


@dataclass
class DeterministicTrace:
    """Paired deterministic host verdict + model rollout + decision boundary metadata."""

    case_id: str
    root_id: str
    family: str
    split: SplitName
    contrast_role: ContrastRole
    prompt_text: str
    prompt_token_count: int
    host_verdict: dict[str, Any]
    model_response_text: str
    model_predicted_action: str
    model_agrees_with_host: bool
    decision_logit_margin: float | None = None
    top_token_id: int | None = None
    top_token_text: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
