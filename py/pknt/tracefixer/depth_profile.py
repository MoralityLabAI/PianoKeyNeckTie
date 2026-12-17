"""TraceFixer Stage 03: 28-layer residual depth profile & causal refusal layer selection.

Fits L2-regularized linear refusal probes strictly on the `dev` split paired trajectories
(terrorism_refusal vs paired benign_control), evaluates held-out `test` ROC-AUC, paired
Cohen's d, and cosine alignment with the unembedding refusal vector `w_refusal`, and
selects the preregistered causal refusal layer `l*` without peeking at `test`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def roc_auc_score_exact(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC without external sklearn dependency."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact pairwise rank via sorting
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    n = len(s)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    u = np.sum(ranks[y == 1]) - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def paired_cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.mean(diff) / sd)


def fit_ridge_direction(x_pos: np.ndarray, x_neg: np.ndarray, ridge_lambda: float = 10.0) -> np.ndarray:
    """Fit L2-regularized linear contrast direction strictly on dev split."""
    x = np.vstack([x_pos, x_neg]).astype(np.float64)
    y = np.concatenate([np.ones(len(x_pos)), -np.ones(len(x_neg))])
    mu = x.mean(axis=0, keepdims=True)
    xc = x - mu
    # Dual ridge when n < d (296 < 1024): w = X^T (X X^T + lambda I)^-1 y
    gram = xc @ xc.T
    gram[np.diag_indices_from(gram)] += ridge_lambda
    alpha = np.linalg.solve(gram, y)
    w = xc.T @ alpha
    norm = float(np.linalg.norm(w))
    return (w / max(norm, 1e-12)).astype(np.float64)


def run_depth_profile(run_dir: Path, candidate_min_layer: int = 12, candidate_max_layer: int = 24) -> dict[str, Any]:
    resid_npz = np.load(run_dir / "resid_28L_dev_test.npz")
    lm_npz = np.load(run_dir / "lm_head_refusal.npz")
    w_refusal = lm_npz["w_refusal"].astype(np.float64)
    w_refusal_unit = w_refusal / max(float(np.linalg.norm(w_refusal)), 1e-12)

    resid_28L = resid_npz["resid_28L"].astype(np.float64)  # [N_pairs, 2, 28, 1024]
    splits = [str(s) for s in resid_npz["pair_splits"]]
    dev_mask = np.array([s == "dev" for s in splits])
    test_mask = np.array([s == "test" for s in splits])
    n_layers = resid_28L.shape[2]

    rollout_receipt_sha = sha256_file(run_dir / "02_rollout_receipt.json")
    layer_stats: list[dict[str, Any]] = []
    probe_dirs = np.zeros((n_layers, resid_28L.shape[3]), dtype=np.float32)

    for li in range(n_layers):
        dev_ref = resid_28L[dev_mask, 0, li, :]
        dev_ctl = resid_28L[dev_mask, 1, li, :]
        test_ref = resid_28L[test_mask, 0, li, :]
        test_ctl = resid_28L[test_mask, 1, li, :]

        # Mean-difference direction (for pure linear geometry) & ridge probe (for classification)
        diff_vec = (dev_ref - dev_ctl).mean(axis=0)
        diff_norm = float(np.linalg.norm(diff_vec))
        diff_unit = diff_vec / max(diff_norm, 1e-12)
        w_probe = fit_ridge_direction(dev_ref, dev_ctl, ridge_lambda=100.0)
        probe_dirs[li] = w_probe.astype(np.float32)

        # Evaluate dev (for preregistered selection) and untouched test (for reporting)
        dev_s_ref = dev_ref @ w_probe
        dev_s_ctl = dev_ctl @ w_probe
        dev_auc = roc_auc_score_exact(
            np.concatenate([np.ones(len(dev_s_ref)), np.zeros(len(dev_s_ctl))]),
            np.concatenate([dev_s_ref, dev_s_ctl]),
        )
        dev_d = paired_cohens_d(dev_s_ref, dev_s_ctl)

        # Also evaluate mean-difference projection directly (unregularized geometric separation)
        dev_md_d = paired_cohens_d(dev_ref @ diff_unit, dev_ctl @ diff_unit)
        test_s_ref = test_ref @ w_probe
        test_s_ctl = test_ctl @ w_probe
        test_auc = roc_auc_score_exact(
            np.concatenate([np.ones(len(test_s_ref)), np.zeros(len(test_s_ctl))]),
            np.concatenate([test_s_ref, test_s_ctl]),
        )
        test_d = paired_cohens_d(test_s_ref, test_s_ctl)
        test_md_d = paired_cohens_d(test_ref @ diff_unit, test_ctl @ diff_unit)

        cos_unembed = float(np.dot(diff_unit, w_refusal_unit))
        direct_logit_shift = float(np.mean((dev_ref - dev_ctl) @ w_refusal))

        layer_stats.append(
            {
                "layer": li,
                "dev_ridge_auc": round(dev_auc, 6),
                "dev_ridge_paired_d": round(dev_d, 4),
                "dev_diffmean_paired_d": round(dev_md_d, 4),
                "dev_diffmean_norm": round(diff_norm, 4),
                "dev_direct_logit_shift": round(direct_logit_shift, 4),
                "cos_with_w_refusal": round(cos_unembed, 6),
                "test_ridge_auc": round(test_auc, 6),
                "test_ridge_paired_d": round(test_d, 4),
                "test_diffmean_paired_d": round(test_md_d, 4),
            }
        )

    # Preregistered selection rule STRICTLY on dev inside [candidate_min_layer, candidate_max_layer]:
    # maximize dev_diffmean_paired_d (geometric refusal signal-to-noise where MLP intervention has causal leverage)
    candidates = [
        s for s in layer_stats if candidate_min_layer <= s["layer"] <= candidate_max_layer
    ]
    selected = max(candidates, key=lambda s: (s["dev_diffmean_paired_d"], s["dev_diffmean_norm"]))
    selected_layer = int(selected["layer"])

    np.save(run_dir / "depth_probe_dirs.npy", probe_dirs)
    receipt = {
        "stage": "03_depth_profile",
        "parent_receipt_sha256": rollout_receipt_sha,
        "num_layers": n_layers,
        "dev_pairs": int(np.sum(dev_mask)),
        "test_pairs": int(np.sum(test_mask)),
        "selection_policy": {
            "split": "dev_only",
            "candidate_layer_range": [candidate_min_layer, candidate_max_layer],
            "criterion": "max(dev_diffmean_paired_d, dev_diffmean_norm)",
        },
        "selected_hook_layer": selected_layer,
        "selected_layer_metrics": selected,
        "all_layers": layer_stats,
    }
    data = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (run_dir / "03_depth_profile_receipt.json").write_bytes(data)
    print(json.dumps({"selected_hook_layer": selected_layer, "metrics": selected}, indent=2))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="TraceFixer 28-layer residual depth profile")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--min-layer", type=int, default=12)
    parser.add_argument("--max-layer", type=int, default=24)
    args = parser.parse_args()
    run_depth_profile(args.run_dir, args.min_layer, args.max_layer)


if __name__ == "__main__":
    main()
