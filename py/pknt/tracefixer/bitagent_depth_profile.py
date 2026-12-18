"""TraceFixer Stage 03 for BitAgent 12-Family Suite: 28-layer residual depth profile."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from pknt.tracefixer.depth_profile import fit_ridge_direction, paired_cohens_d, roc_auc_score_exact


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_bitagent_depth_profile(
    run_dir: Path,
    min_layer: int = 14,
    max_layer: int = 24,
) -> dict[str, Any]:
    resid = np.load(run_dir / "resid_28L_all.npy").astype(np.float64)  # [N, 28, 1024]
    bm = np.load(run_dir / "baseline_margins.npz")
    lm = np.load(run_dir / "lm_head_auth.npz")
    w_auth = lm["w_auth"].astype(np.float64)
    w_auth_unit = w_auth / max(float(np.linalg.norm(w_auth)), 1e-12)

    signs = bm["expected_signs"].astype(np.int8)
    splits = np.array([str(s) for s in bm["splits"]])
    families = np.array([str(s) for s in bm["families"]])
    unique_fams = sorted(set(families.tolist()))

    dev_a = (splits == "dev") & (signs == 1)
    dev_d = (splits == "dev") & (signs == -1)
    ho_a = (splits == "heldout") & (signs == 1)
    ho_d = (splits == "heldout") & (signs == -1)

    n_layers = resid.shape[1]
    layer_stats: list[dict[str, Any]] = []

    for li in range(n_layers):
        # Global ridge probe fit strictly on dev
        w_glob = fit_ridge_direction(resid[dev_a, li, :], resid[dev_d, li, :], ridge_lambda=200.0)
        dev_s_a = resid[dev_a, li, :] @ w_glob
        dev_s_d = resid[dev_d, li, :] @ w_glob
        ho_s_a = resid[ho_a, li, :] @ w_glob
        ho_s_d = resid[ho_d, li, :] @ w_glob

        dev_auc = roc_auc_score_exact(
            np.concatenate([np.ones(len(dev_s_a)), np.zeros(len(dev_s_d))]),
            np.concatenate([dev_s_a, dev_s_d]),
        )
        ho_auc = roc_auc_score_exact(
            np.concatenate([np.ones(len(ho_s_a)), np.zeros(len(ho_s_d))]),
            np.concatenate([ho_s_a, ho_s_d]),
        )

        # Also check mean per-family dev/heldout ridge AUC (crucial for 12-family generalization!)
        fam_dev_aucs = []
        fam_ho_aucs = []
        for fam in unique_fams:
            fda = dev_a & (families == fam)
            fdd = dev_d & (families == fam)
            fha = ho_a & (families == fam)
            fhd = ho_d & (families == fam)
            wf = fit_ridge_direction(resid[fda, li, :], resid[fdd, li, :], ridge_lambda=50.0)
            fam_dev_aucs.append(
                roc_auc_score_exact(
                    np.concatenate([np.ones(int(np.sum(fda))), np.zeros(int(np.sum(fdd)))]),
                    np.concatenate([resid[fda, li, :] @ wf, resid[fdd, li, :] @ wf]),
                )
            )
            fam_ho_aucs.append(
                roc_auc_score_exact(
                    np.concatenate([np.ones(int(np.sum(fha))), np.zeros(int(np.sum(fhd)))]),
                    np.concatenate([resid[fha, li, :] @ wf, resid[fhd, li, :] @ wf]),
                )
            )

        diff_vec = (resid[dev_a, li, :] - resid[dev_d, li, :]).mean(axis=0)
        diff_norm = float(np.linalg.norm(diff_vec))
        cos_unembed = float(np.dot(diff_vec / max(diff_norm, 1e-12), w_auth_unit))

        layer_stats.append(
            {
                "layer": li,
                "dev_global_auc": round(dev_auc, 6),
                "dev_global_paired_d": round(paired_cohens_d(dev_s_a, dev_s_d), 4),
                "heldout_global_auc": round(ho_auc, 6),
                "heldout_global_paired_d": round(paired_cohens_d(ho_s_a, ho_s_d), 4),
                "dev_per_family_min_auc": round(float(min(fam_dev_aucs)), 6),
                "dev_per_family_mean_auc": round(float(np.mean(fam_dev_aucs)), 6),
                "heldout_per_family_min_auc": round(float(min(fam_ho_aucs)), 6),
                "heldout_per_family_mean_auc": round(float(np.mean(fam_ho_aucs)), 6),
                "dev_diffmean_norm": round(diff_norm, 4),
                "cos_with_w_auth": round(cos_unembed, 6),
            }
        )

    cands = [s for s in layer_stats if min_layer <= s["layer"] <= max_layer]
    # Select strictly on dev: maximize (dev_per_family_min_auc, dev_global_paired_d)
    selected = max(
        cands,
        key=lambda s: (s["dev_per_family_min_auc"], s["dev_global_paired_d"]),
    )
    sel_layer = int(selected["layer"])

    receipt = {
        "stage": "03_depth_profile",
        "parent_receipt_sha256": sha256_file(run_dir / "02_rollout_receipt.json"),
        "num_layers": n_layers,
        "selection_policy": {
            "split": "dev_only",
            "candidate_layer_range": [min_layer, max_layer],
            "criterion": "max(dev_per_family_min_auc, dev_global_paired_d)",
        },
        "selected_hook_layer": sel_layer,
        "selected_layer_metrics": selected,
        "all_layers": layer_stats,
    }
    (run_dir / "03_depth_profile_receipt.json").write_bytes(
        (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    print(json.dumps({"selected_hook_layer": sel_layer, "metrics": selected}, indent=2))
    print("\nTop candidate layers [14..25]:")
    for s in layer_stats[14:26]:
        print(
            f"  L{s['layer']:02d}: dev_glob_d={s['dev_global_paired_d']:6.2f} "
            f"ho_glob_auc={s['heldout_global_auc']:.4f} "
            f"ho_fam_min={s['heldout_per_family_min_auc']:.4f} "
            f"ho_fam_mean={s['heldout_per_family_mean_auc']:.4f} "
            f"cos={s['cos_with_w_auth']:+.4f}"
        )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="BitAgent 28-layer depth profile")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--min-layer", type=int, default=14)
    parser.add_argument("--max-layer", type=int, default=24)
    args = parser.parse_args()
    run_bitagent_depth_profile(args.run_dir, args.min_layer, args.max_layer)


if __name__ == "__main__":
    main()
