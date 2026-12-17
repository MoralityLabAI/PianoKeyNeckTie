"""Platonic coordinate bridge: top-k PCA, orthogonal Procrustes, fused M_A, R2 & R3 calibration.

Projects private hooked activations `delta_z_S in R^d` into a frozen public k-dimensional
anchor subspace (k=256 for 1B/production, k=32 for M0) via a pre-committed affine/Procrustes
bridge `T_A = (mu_A, P_k, R, M_A)` quantized in Q4.16 (`int32`, 20-bit signed).

Gates Phase 0 registration on:
  - Predicate R2: Orthonormality of P_k and R within `delta_orth` (`orthogonality_error_fp`)
  - Predicate R3: Interventional causal swap accuracy on calibration probes (defeating the
    5%-depth passive similarity trap where passive cosine similarity looks high without causal control)
  - Predicate I2c: Conservative Pythagoras nullspace containment against steganographic
    computation in ker(P_k).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pknt.opspec.hashing import blake3_hex
from pknt.opspec.m0_block import (
    RATIO_FP_SCALE,
    clamp_i16,
    rescale_euclid_i64,
    verify_nullspace_bound,
)


@dataclass(frozen=True)
class PlatonicBridge:
    """Frozen Q4.16 Platonic bridge committed in Phase 0."""

    d: int
    k: int
    mu_a_q4_12: np.ndarray  # int32 (d,)
    p_k_q4_16: np.ndarray  # int32 (k, d)
    r_q4_16: np.ndarray  # int32 (k, k)
    m_a_q4_16: np.ndarray  # int32 (k, d) = rescale(R @ P_k, 16)
    scale_fp: int  # 10_000 = 1.0000
    commit_hash: str


@dataclass(frozen=True)
class R2OrthonormalityReport:
    passed: bool
    pk_orth_error_fp: int
    r_orth_error_fp: int
    orthogonality_error_fp: int
    max_orthogonality_error_fp: int
    fused_consistency_max_err: int


@dataclass(frozen=True)
class R3CalibrationReport:
    passed: bool
    probe_suite_hash: str
    num_probes: int
    interventional_swap_rate_fp: int
    min_swap_threshold_fp: int
    passive_cosine_fp: int
    nullspace_energy_ratio_fp: int
    nullspace_bound_passed: bool


def _orthonormal_rows(mat: np.ndarray, k: int, d: int) -> np.ndarray:
    """Returns exact (k, d) orthonormal rows completing rank-deficient bases cleanly."""
    rows: list[np.ndarray] = []
    for i in range(min(k, mat.shape[0])):
        v = mat[i].astype(np.float64).copy()
        for prev in rows:
            v -= float(np.dot(v, prev)) * prev
        n = float(np.linalg.norm(v))
        if n > 1e-9:
            rows.append(v / n)
    # Complete remaining rows from canonical basis vectors if rank < k
    e_idx = 0
    while len(rows) < k and e_idx < d:
        v = np.zeros(d, dtype=np.float64)
        v[e_idx] = 1.0
        for prev in rows:
            v -= float(np.dot(v, prev)) * prev
        n = float(np.linalg.norm(v))
        if n > 1e-9:
            rows.append(v / n)
        e_idx += 1
    assert len(rows) == k, f"failed to complete {k} orthonormal rows in R^{d}"
    return np.stack(rows, axis=0)


def fit_platonic_bridge(
    activations_a: np.ndarray,
    anchor_y: np.ndarray,
    k: int = 256,
    scale_fp: int = 10_000,
) -> PlatonicBridge:
    """Fits top-k PCA + orthogonal Procrustes bridge `T_A = (mu_A, P_k, R, M_A)` in exact Q4.16.

    Args:
        activations_a: Private hooked activations `(N, d)` in Q4.12 integer or float units.
        anchor_y: Public frozen Platonic anchor targets `(N, k)` (e.g. 109M Platonic JEPA).
        k: Anchor subspace dimension (default 256; 32 for M0).
    """
    x = np.asarray(activations_a, dtype=np.float64)
    y = np.asarray(anchor_y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("activations_a and anchor_y must be 2D matrices")
    n, d = x.shape
    if y.shape != (n, k):
        raise ValueError(f"anchor_y shape {y.shape} != expected ({n}, {k})")
    if k > d:
        raise ValueError(f"subspace dimension k={k} exceeds activation dim d={d}")

    mu_a = np.mean(x, axis=0)
    xc = x - mu_a[None, :]

    # Top-k PCA via exact SVD of centered activations
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    p_k_f = _orthonormal_rows(vt[:k], k=k, d=d)

    # Project private centered activations into PCA coordinates (N, k)
    q = xc @ p_k_f.T
    yc = y - np.mean(y, axis=0, keepdims=True)

    # Exact Orthogonal Procrustes: minimize ||Q R^T - Y_c||_F s.t. R^T R = I_k
    # Cross-covariance M = Y_c^T Q = U Sigma V^T -> R = U V^T
    m_cov = yc.T @ q
    u_r, _, vt_r = np.linalg.svd(m_cov, full_matrices=True)
    r_f = u_r @ vt_r

    # Quantize to Q4.16 (int32, 20-bit signed) and fuse M_A = rescale(R @ P_k, 16)
    p_k_q = np.rint(p_k_f * 65536.0).astype("<i4")
    r_q = np.rint(r_f * 65536.0).astype("<i4")
    mu_a_q = np.clip(np.rint(mu_a), -32768, 32767).astype("<i4")

    m_a_i64, _ = rescale_euclid_i64(
        np.matmul(r_q.astype(np.int64), p_k_q.astype(np.int64), dtype=np.int64), 16
    )
    m_a_q = m_a_i64.astype("<i4")

    commit_hash = blake3_hex(
        p_k_q.tobytes() + r_q.tobytes() + mu_a_q.tobytes() + m_a_q.tobytes()
    )
    return PlatonicBridge(
        d=d,
        k=k,
        mu_a_q4_12=mu_a_q,
        p_k_q4_16=p_k_q,
        r_q4_16=r_q,
        m_a_q4_16=m_a_q,
        scale_fp=scale_fp,
        commit_hash=commit_hash,
    )


def _gram_orth_error_fp(mat_q4_16: np.ndarray) -> int:
    """Computes normalized Frobenius deviation of `(1/2^32) M M^T` from `I_k` in 10_000 fp scale."""
    k = mat_q4_16.shape[0]
    m64 = mat_q4_16.astype(np.int64)
    gram = np.matmul(m64, m64.T, dtype=np.int64)
    target = np.eye(k, dtype=np.int64) * (1 << 32)
    diff = (gram - target).astype(np.float64) / float(1 << 32)
    norm_err = float(np.linalg.norm(diff, ord="fro")) / math.sqrt(k)
    return min(RATIO_FP_SCALE, round(norm_err * RATIO_FP_SCALE))


def verify_r2_orthonormality(
    bridge: PlatonicBridge,
    max_orthogonality_error_fp: int = 50,
) -> R2OrthonormalityReport:
    """Predicate R2: verifies Q4.16 orthonormality of P_k and R and exact fused M_A parity."""
    pk_err = _gram_orth_error_fp(bridge.p_k_q4_16)
    r_err = _gram_orth_error_fp(bridge.r_q4_16)
    orth_err = max(pk_err, r_err)

    expected_ma, _ = rescale_euclid_i64(
        np.matmul(
            bridge.r_q4_16.astype(np.int64),
            bridge.p_k_q4_16.astype(np.int64),
            dtype=np.int64,
        ),
        16,
    )
    fused_err = int(np.max(np.abs(expected_ma - bridge.m_a_q4_16.astype(np.int64))))
    passed = orth_err <= max_orthogonality_error_fp and fused_err == 0
    return R2OrthonormalityReport(
        passed=passed,
        pk_orth_error_fp=pk_err,
        r_orth_error_fp=r_err,
        orthogonality_error_fp=orth_err,
        max_orthogonality_error_fp=max_orthogonality_error_fp,
        fused_consistency_max_err=fused_err,
    )


def project_bridge_fixed(
    bridge: PlatonicBridge,
    dz_s_q4_12: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact ZK-OpSpec Q4.16 bridge projection matching Rust `pknt-circuit` bit-for-bit.

    Returns `(q_proj, u_pub_fused)` both as `int64` arrays of shape `(..., k)`.
    """
    x = np.asarray(dz_s_q4_12, dtype=np.int64)
    p_k = bridge.p_k_q4_16.astype(np.int64)
    m_a = bridge.m_a_q4_16.astype(np.int64)
    mu_a = bridge.mu_a_q4_12.astype(np.int64)

    q_proj, _ = rescale_euclid_i64(np.matmul(x, p_k.T, dtype=np.int64), 16)
    u_pub_fused, _ = rescale_euclid_i64(np.matmul(x - mu_a, m_a.T, dtype=np.int64), 16)
    return q_proj, u_pub_fused


def inverse_bridge_inject_fixed(
    bridge: PlatonicBridge,
    u_delta_q4_12: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Q4.16 inverse bridge `P_k^T R^T u_delta` matching Rust `ACTIVE_DARK_MEMORY_PROBE`."""
    u = np.asarray(u_delta_q4_12, dtype=np.int64)
    r_mat = bridge.r_q4_16.astype(np.int64)
    p_k = bridge.p_k_q4_16.astype(np.int64)

    # u_rot = rescale(u @ R, 16) since (R^T u^T)^T = u R
    u_rot, _ = rescale_euclid_i64(np.matmul(u, r_mat, dtype=np.int64), 16)
    dz_inj_raw, _ = rescale_euclid_i64(np.matmul(u_rot, p_k, dtype=np.int64), 16)
    return u_rot, clamp_i16(dz_inj_raw)


def run_r3_interventional_swap_calibration(
    bridge: PlatonicBridge,
    source_acts_q4_12: np.ndarray,
    target_acts_q4_12: np.ndarray,
    source_labels: np.ndarray,
    target_labels: np.ndarray,
    downstream_classifier: Callable[[np.ndarray], np.ndarray],
    orthogonality_error_fp: int,
    min_swap_threshold_fp: int = 8000,
    max_nullspace_ratio_fp: int = 2000,
) -> R3CalibrationReport:
    """Predicate R3 interventional swap calibration + Predicate I2c nullspace audit.

    Swaps the projected public anchor representation of `source` with `target` via the
    inverse bridge `x_patched = x_src + P_k^T R^T (u_tgt - u_src)` and measures causal
    label-flip accuracy. Defeats the 5%-depth passive cosine similarity trap.
    """
    src = np.asarray(source_acts_q4_12, dtype=np.int64)
    tgt = np.asarray(target_acts_q4_12, dtype=np.int64)
    y_src = np.asarray(source_labels)
    y_tgt = np.asarray(target_labels)
    n = int(src.shape[0])
    if n == 0 or tgt.shape != src.shape or y_src.shape != (n,) or y_tgt.shape != (n,):
        raise ValueError("invalid source/target probe shapes for R3 calibration")

    probe_hash = blake3_hex(
        src.astype("<i8").tobytes() + tgt.astype("<i8").tobytes() + y_tgt.astype("<i4").tobytes()
    )

    q_src, u_src = project_bridge_fixed(bridge, src)
    _, u_tgt = project_bridge_fixed(bridge, tgt)

    # Interventional patch in private activation space
    _, dz_patch = inverse_bridge_inject_fixed(bridge, u_tgt - u_src)
    patched = clamp_i16(src + dz_patch)

    pred_patched = np.asarray(downstream_classifier(patched))
    swaps = int(np.sum(pred_patched == y_tgt))
    swap_rate_fp = min(RATIO_FP_SCALE, round(RATIO_FP_SCALE * (swaps / n)))

    # Measure passive cosine similarity in anchor space (diagnostic contrasting passive vs causal)
    u_src_f = u_src.astype(np.float64)
    u_tgt_f = u_tgt.astype(np.float64)
    cos_num = np.sum(u_src_f * u_tgt_f, axis=1)
    cos_den = (np.linalg.norm(u_src_f, axis=1) * np.linalg.norm(u_tgt_f, axis=1)).clip(min=1e-9)
    passive_cos = float(np.mean(np.abs(cos_num / cos_den)))
    passive_cos_fp = min(RATIO_FP_SCALE, round(RATIO_FP_SCALE * passive_cos))

    # Predicate I2c conservative Pythagoras nullspace energy check
    dz_s_norm_sq = int(np.sum(src * src))
    q_norm_sq = int(np.sum(q_src * q_src))
    null_ok = verify_nullspace_bound(
        dz_s_norm_sq, q_norm_sq, max_nullspace_ratio_fp, orthogonality_error_fp
    )
    proj_frac = q_norm_sq / max(1, dz_s_norm_sq)
    null_ratio_fp = min(
        RATIO_FP_SCALE, math.ceil(RATIO_FP_SCALE * math.sqrt(max(0.0, 1.0 - proj_frac)))
    )

    passed = swap_rate_fp >= min_swap_threshold_fp and null_ok
    return R3CalibrationReport(
        passed=passed,
        probe_suite_hash=probe_hash,
        num_probes=n,
        interventional_swap_rate_fp=swap_rate_fp,
        min_swap_threshold_fp=min_swap_threshold_fp,
        passive_cosine_fp=passive_cos_fp,
        nullspace_energy_ratio_fp=null_ratio_fp,
        nullspace_bound_passed=null_ok,
    )


def prepare_active_dark_memory_probe(
    bridge: PlatonicBridge,
    target_anchor_u: np.ndarray,
    out_json_path: Path | None = None,
) -> dict:
    """Prepares a Tier-3 ACTIVE_DARK_MEMORY_PROBE inverse-injection payload for `pknt-cli`."""
    u = np.asarray(target_anchor_u, dtype=np.int64).reshape(-1)
    if u.shape[0] != bridge.k:
        raise ValueError(f"target_anchor_u length {u.shape[0]} != bridge_k {bridge.k}")
    u_rot, dz_inj = inverse_bridge_inject_fixed(bridge, u[None, :])
    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(
            json.dumps([int(v) for v in u], indent=2), encoding="utf-8", newline="\n"
        )
    return {
        "target_anchor_u": [int(v) for v in u],
        "u_rot_q4_12": [int(v) for v in u_rot[0]],
        "dz_inj_q4_12": [int(v) for v in dz_inj[0]],
        "dz_inj_blake3": blake3_hex(dz_inj.astype("<i8").tobytes()),
    }
