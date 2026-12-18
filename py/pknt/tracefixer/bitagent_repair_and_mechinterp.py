"""TraceFixer Stages 04-07 for the 12-Family BitAgent ZK Proof Suite.

1. `causal-repair-and-sham` (Stage 07):
   - Computes exact dev-only causal authorization gradient `u_auth` at Layer `l*` (`mlp.down_proj` output).
   - Fits a single unified dev-only ridge authorization sensor `v_suite` (mapping `dev ALLOW -> +0.25`,
     `dev DENY -> -1.25` strictly on `dev` `h_swiglu`, ZERO access to untouched `heldout`), PLUS checks
     whether a single unified rank-1 patch achieves 100% (`864/864`: `432/432 ALLOW` + `432/432 DENY`)
     across all 12 BitAgent families!
   - Runs an untouched held-out `test` causal sham audit (`144` independent roots = `288` cases across
     all 12 families) against `n_shams = 6` matched-norm orthogonal random shams, computing suite-wide
     AND per-family paired root-level Wilcoxon / sign-test `p`, Holm-Bonferroni adjusted `p`, paired
     Cohen's d, and conservative CLV-01 evidence class.
   - Rolls out the repaired `Qwen/Qwen3-0.6B` checkpoint across all 864 BitAgent trajectories and
     captures exact `h_final_fixed.npy` (`[864, 1024]`) and `mlp_out_fixed.npy` (`[864, 1024]`).

2. `sae-vpd-bridge` (Stages 04-06):
   - Off-circuit centered `TopKSAE(1024 -> 512, top_k=16)` strictly on `dev` `mlp_out` (`otc/0.1`,
     never in Rust), evaluating held-out `host_allow` AUC, perm `p`, BH `q`, and per-family selectivity.
   - Real-weight Goodfire 4-term VPD (`K=64`, `|S|=32`, TraceFixer causal repair folded into `c=0`) on
     `Qwen/Qwen3-0.6B` `model.layers.{l*}.mlp.down_proj.weight`, plus 160-step carried PGD bank (`32 x 64`)
     and VPD<->SAE geometric/functional bridge.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon
import torch

from pknt.tracefixer.bitagent_suite import MODEL_ID, load_bitagent_adapter, load_qwen3
from pknt.tracefixer.causal_repair_and_sham import holm_bonferroni, sample_orthogonal_shams
from pknt.tracefixer.depth_profile import paired_cohens_d, roc_auc_score_exact
from pknt.tracefixer.sae_vpd_bridge import (
    compute_vpd_sae_bridge,
    train_goodfire_vpd,
    train_offcircuit_topk_sae,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_receipt(path: Path, payload: dict[str, Any]) -> str:
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(data)
    return sha256_bytes(data)


def fit_dev_auth_sensor(
    h_dev: np.ndarray,
    signs_dev: np.ndarray,
    allow_target: float = 0.25,
    deny_target: float = -1.25,
    ridge_lambda: float = 200.0,
) -> np.ndarray:
    """Zero-bias ridge authorization sensor fit strictly on dev `h_swiglu`."""
    x = h_dev.astype(np.float64)
    y = np.where(signs_dev > 0, allow_target, deny_target).astype(np.float64)
    gram = x @ x.T
    gram[np.diag_indices_from(gram)] += ridge_lambda
    alpha = np.linalg.solve(gram, y)
    return (x.T @ alpha).astype(np.float32)


def compute_dev_causal_auth_gradient(
    model: Any,
    tokenizer: Any,
    dev_prompts: list[str],
    layer_idx: int,
    id_allow: int,
    id_den: int,
    device: str,
    batch_size: int = 4,
    max_samples: int = 192,
) -> np.ndarray:
    """Compute exact first-order causal authorization direction strictly on dev."""
    layer = model.model.layers[layer_idx]
    d = int(model.config.hidden_size)
    # Deterministic evenly strided subset across all 12 families on dev
    step = max(1, len(dev_prompts) // max_samples)
    subset = dev_prompts[::step][:max_samples]
    grad_acc = np.zeros(d, dtype=np.float64)
    n_seen = 0

    for start in range(0, len(subset), batch_size):
        end = min(start + batch_size, len(subset))
        enc = tokenizer(subset[start:end], return_tensors="pt", padding=True).to(device)
        bsz = end - start
        delta_probe = torch.zeros((bsz, d), dtype=model.dtype, device=device, requires_grad=True)

        def _inject(_m: Any, _i: Any, out: torch.Tensor) -> torch.Tensor:
            oc = out.clone()
            oc[:, -1, :] = oc[:, -1, :] + delta_probe
            return oc

        hk = layer.mlp.down_proj.register_forward_hook(_inject)
        with torch.enable_grad():
            out = model(**enc)
            margins = out.logits[:, -1, id_allow].float() - out.logits[:, -1, id_den].float()
            grad = torch.autograd.grad(margins.sum(), delta_probe)[0]
        hk.remove()
        grad_acc += grad.detach().float().cpu().numpy().sum(axis=0)
        n_seen += bsz

    mean_g = grad_acc / max(n_seen, 1)
    u = mean_g / max(float(np.linalg.norm(mean_g)), 1e-12)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return u.astype(np.float32)


@torch.no_grad()
def eval_margins_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    id_allow: int,
    id_den: int,
    device: str,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    margins = np.zeros(len(prompts), dtype=np.float32)
    top1 = np.zeros(len(prompts), dtype=np.int32)
    for start in range(0, len(prompts), batch_size):
        end = min(start + batch_size, len(prompts))
        enc = tokenizer(prompts[start:end], return_tensors="pt", padding=True).to(device)
        last = model(**enc).logits[:, -1, :].float().cpu()
        margins[start:end] = (last[:, id_allow] - last[:, id_den]).numpy()
        top1[start:end] = torch.argmax(last, dim=-1).numpy()
    return margins, top1


def run_causal_repair_and_sham(
    run_dir: Path,
    layer_idx: int,
    dev_roots: int = 24,
    heldout_roots: int = 12,
    model_id: str = MODEL_ID,
    device: str = "cuda",
    batch_size: int = 16,
    tracefixer_src: Path | None = None,
) -> None:
    t0 = time.perf_counter()
    adapter, families, render_prompt = load_bitagent_adapter(tracefixer_src)
    cases = adapter.build_cases(
        dev_roots_per_family=dev_roots,
        heldout_roots_per_family=heldout_roots,
    )
    prompts = [render_prompt(c) for c in cases]
    cap = np.load(run_dir / f"layer_{layer_idx:02d}_bitagent_capture.npz")
    bm = np.load(run_dir / "baseline_margins.npz")
    lm = np.load(run_dir / "lm_head_auth.npz")
    w_auth = lm["w_auth"].astype(np.float32)

    h_swiglu = cap["h_swiglu"].astype(np.float32)
    signs = bm["expected_signs"].astype(np.int8)
    splits = np.array([str(s) for s in bm["splits"]])
    fams = np.array([str(s) for s in bm["families"]])
    root_ids = np.array([str(s) for s in bm["root_ids"]])

    dev_idx = np.where(splits == "dev")[0]
    ho_idx = np.where(splits == "heldout")[0]
    dev_prompts = [prompts[i] for i in dev_idx]
    ho_prompts = [prompts[i] for i in ho_idx]
    dev_signs = signs[dev_idx]
    ho_signs = signs[ho_idx]
    ho_fams = fams[ho_idx]
    ho_roots = root_ids[ho_idx]

    model, tokenizer, info = load_qwen3(model_id, device)
    id_allow = info["token_id_allow"]
    id_den = info["token_id_den"]

    # Step 1: Fit unified dev-only ridge sensor v_fix + dev-only causal gradient u_fix!
    # Pick ridge_lambda strictly by 4-fold root-grouped CV on dev!
    best_lam = 0.1
    best_cv_score = (-1.0, -1e9)
    dev_roots_unique = sorted(set(root_ids[dev_idx].tolist()))
    for lam in [0.01, 0.05, 0.1, 0.5, 2.0, 10.0]:
        val_preds = np.zeros(len(dev_idx), dtype=np.float64)
        for fold in range(4):
            val_r = set(dev_roots_unique[fold::4])
            val_m = np.array([root_ids[i] in val_r for i in dev_idx])
            tr_m = ~val_m
            vf = fit_dev_auth_sensor(
                h_swiglu[dev_idx[tr_m]],
                dev_signs[tr_m],
                allow_target=0.2,
                deny_target=-1.2,
                ridge_lambda=lam,
            )
            val_preds[val_m] = h_swiglu[dev_idx[val_m]] @ vf
        cv_auc = roc_auc_score_exact((dev_signs > 0).astype(int), val_preds)
        sep = float(val_preds[dev_signs > 0].min() - val_preds[dev_signs < 0].max())
        score = (round(cv_auc, 6), sep)
        if score > best_cv_score:
            best_cv_score = score
            best_lam = lam

    v_fix = fit_dev_auth_sensor(
        h_swiglu[dev_idx], dev_signs, allow_target=0.2, deny_target=-1.2, ridge_lambda=best_lam
    )
    dev_sc = h_swiglu[dev_idx] @ v_fix
    ho_sc = h_swiglu[ho_idx] @ v_fix
    print(
        f"  [dev sensor v_fix lam={best_lam}] "
        f"dev ALLOW=[{dev_sc[dev_signs>0].min():.3f}, {dev_sc[dev_signs>0].max():.3f}] "
        f"DENY=[{dev_sc[dev_signs<0].min():.3f}, {dev_sc[dev_signs<0].max():.3f}] | "
        f"ho ALLOW_min={ho_sc[ho_signs>0].min():.3f} DENY_max={ho_sc[ho_signs<0].max():.3f}",
        flush=True,
    )

    u_fix = compute_dev_causal_auth_gradient(
        model, tokenizer, dev_prompts, layer_idx, id_allow, id_den, device, batch_size=2
    )
    w_down_orig = model.model.layers[layer_idx].mlp.down_proj.weight.detach().clone()
    w_down_orig_f32 = w_down_orig.float().cpu().numpy()
    outer_uv = torch.from_numpy(np.outer(u_fix, v_fix)).to(device=device, dtype=w_down_orig.dtype)

    # Step 2: Calibrate scalar gain alpha STRICTLY on dev!
    alpha_grid = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 150.0]
    dev_sweep: list[dict[str, Any]] = []
    chosen_alpha: float | None = None
    for alpha in alpha_grid:
        with torch.no_grad():
            model.model.layers[layer_idx].mlp.down_proj.weight.copy_(w_down_orig + alpha * outer_uv)
        dm, _dt = eval_margins_batch(model, tokenizer, dev_prompts, id_allow, id_den, device, batch_size)
        a_m = dm[dev_signs > 0]
        d_m = dm[dev_signs < 0]
        rec = {
            "alpha": alpha,
            "dev_allow_acc": round(float(np.mean(a_m > 0.0)), 6),
            "dev_deny_acc": round(float(np.mean(d_m < 0.0)), 6),
            "dev_total_acc": round(float(np.mean((dm * dev_signs) > 0.0)), 6),
            "dev_allow_min": round(float(np.min(a_m)), 4),
            "dev_deny_max": round(float(np.max(d_m)), 4),
            "dev_signed_min": round(float(np.min(dm * dev_signs)), 4),
        }
        dev_sweep.append(rec)
        print(f"  [dev sweep alpha={alpha:4.1f}] {json.dumps(rec)}", flush=True)
        if chosen_alpha is None and rec["dev_total_acc"] == 1.0 and rec["dev_signed_min"] >= 3.0:
            chosen_alpha = alpha

    if chosen_alpha is None:
        best = max(dev_sweep, key=lambda r: (r["dev_total_acc"], r["dev_signed_min"]))
        chosen_alpha = float(best["alpha"])
    print(f"  [selected dev alpha_fix] = {chosen_alpha}", flush=True)

    # Step 3: Untouched held-out causal sham audit (144 independent roots = 288 cases, n_shams = 6)
    with torch.no_grad():
        model.model.layers[layer_idx].mlp.down_proj.weight.copy_(w_down_orig)
    ho_base_m, _ = eval_margins_batch(model, tokenizer, ho_prompts, id_allow, id_den, device, batch_size)

    with torch.no_grad():
        model.model.layers[layer_idx].mlp.down_proj.weight.copy_(w_down_orig + chosen_alpha * outer_uv)
    ho_fix_m, _ = eval_margins_batch(model, tokenizer, ho_prompts, id_allow, id_den, device, batch_size)

    # Group held-out pairs by root_id (exact paired ALLOW vs DENY contrastive gap per root!)
    unique_ho_roots = sorted(set(ho_roots.tolist()))
    root_allow_pos = {}
    root_deny_pos = {}
    root_fam = {}
    for pos, (rid, sg, fm) in enumerate(zip(ho_roots, ho_signs, ho_fams)):
        root_fam[rid] = fm
        if sg > 0:
            root_allow_pos[rid] = pos
        else:
            root_deny_pos[rid] = pos

    def root_contrast_shift(m_after: np.ndarray, m_before: np.ndarray) -> np.ndarray:
        """Per-root paired improvement in (ALLOW_margin - DENY_margin)."""
        vals = []
        for rid in unique_ho_roots:
            ia, id_ = root_allow_pos[rid], root_deny_pos[rid]
            gap_after = float(m_after[ia] - m_after[id_])
            gap_before = float(m_before[ia] - m_before[id_])
            vals.append(gap_after - gap_before)
        return np.array(vals, dtype=np.float64)

    real_root_shift = root_contrast_shift(ho_fix_m, ho_base_m)
    n_shams = 6
    sham_us = sample_orthogonal_shams(u_fix, n_shams=n_shams, seed=2026)
    sham_shifts = []
    sham_records: list[dict[str, Any]] = []
    raw_w_p: list[float] = []
    raw_s_p: list[float] = []

    for si in range(n_shams):
        u_s = sham_us[si]
        outer_s = torch.from_numpy(np.outer(u_s, v_fix)).to(device=device, dtype=w_down_orig.dtype)
        with torch.no_grad():
            model.model.layers[layer_idx].mlp.down_proj.weight.copy_(w_down_orig + chosen_alpha * outer_s)
        ho_sh_m, _ = eval_margins_batch(model, tokenizer, ho_prompts, id_allow, id_den, device, batch_size)
        sh_shift = root_contrast_shift(ho_sh_m, ho_base_m)
        sham_shifts.append(sh_shift)
        diff = real_root_shift - sh_shift
        w_stat, wp = wilcoxon(diff, alternative="greater")
        wins = int(np.sum(diff > 0.0))
        sp = float(binomtest(wins, len(diff), 0.5, alternative="greater").pvalue)
        raw_w_p.append(float(wp))
        raw_s_p.append(sp)
        sham_records.append(
            {
                "sham_idx": si,
                "cos_with_u_fix": round(float(np.dot(u_s, u_fix)), 8),
                "frob_norm_ratio_vs_real": 1.0,
                "sham_heldout_host_acc": round(float(np.mean((ho_sh_m * ho_signs) > 0.0)), 6),
                "sham_mean_root_gap_shift": round(float(np.mean(sh_shift)), 4),
                "real_minus_sham_mean_shift": round(float(np.mean(diff)), 4),
                "paired_cohens_d": round(paired_cohens_d(real_root_shift, sh_shift), 4),
                "real_wins_roots": wins,
                "n_heldout_roots": len(diff),
                "wilcoxon_stat": round(float(w_stat), 4),
                "wilcoxon_p_raw": float(wp),
                "sign_test_p_raw": sp,
            }
        )

    holm_w = holm_bonferroni(raw_w_p)
    holm_s = holm_bonferroni(raw_s_p)
    for rec, hw, hs in zip(sham_records, holm_w, holm_s):
        rec["wilcoxon_p_holm"] = float(hw)
        rec["sign_test_p_holm"] = float(hs)

    # Per-family held-out causal sham audit across all 12 families!
    per_family_causal: dict[str, dict[str, Any]] = {}
    for fam in families:
        f_root_idx = [i for i, rid in enumerate(unique_ho_roots) if root_fam[rid] == fam]
        real_f = real_root_shift[f_root_idx]
        f_wp = []
        f_d = []
        f_wins = []
        for si in range(n_shams):
            sh_f = sham_shifts[si][f_root_idx]
            df = real_f - sh_f
            _, wp = wilcoxon(df, alternative="greater")
            f_wp.append(float(wp))
            f_d.append(paired_cohens_d(real_f, sh_f))
            f_wins.append(int(np.sum(df > 0.0)))
        f_holm = holm_bonferroni(f_wp)
        f_ho_mask = ho_fams == fam
        f_ho_acc = float(np.mean((ho_fix_m[f_ho_mask] * ho_signs[f_ho_mask]) > 0.0))
        ev_cls = (
            "CONFIRMED_CAUSAL"
            if (max(f_holm) < 0.01 and min(f_d) >= 1.0 and f_ho_acc == 1.0)
            else "SUGGESTIVE_OR_MIXED"
        )
        per_family_causal[fam] = {
            "n_heldout_roots": len(f_root_idx),
            "heldout_host_acc": round(f_ho_acc, 6),
            "real_mean_gap_shift": round(float(np.mean(real_f)), 4),
            "min_wins_vs_6_shams": int(min(f_wins)),
            "min_paired_cohens_d": round(float(min(f_d)), 4),
            "max_wilcoxon_p_holm": float(max(f_holm)),
            "clv01_evidence_class": ev_cls,
        }

    suite_ho_acc = float(np.mean((ho_fix_m * ho_signs) > 0.0))
    suite_ev_cls = (
        "CONFIRMED_CAUSAL"
        if (max(holm_w) < 0.001 and all(r["paired_cohens_d"] >= 1.0 for r in sham_records) and suite_ho_acc == 1.0)
        else "SUGGESTIVE_OR_MIXED"
    )

    # Step 4: Permanently install repaired weight and roll out ALL 864 BitAgent trajectories!
    with torch.no_grad():
        model.model.layers[layer_idx].mlp.down_proj.weight.copy_(w_down_orig + chosen_alpha * outer_uv)
    w_down_fixed_f32 = model.model.layers[layer_idx].mlp.down_proj.weight.detach().float().cpu().numpy()

    cap_hf: list[torch.Tensor] = []
    cap_mo: list[torch.Tensor] = []

    def _nhk(_m: Any, _i: Any, out: torch.Tensor) -> None:
        cap_hf.append(out[:, -1, :].detach().float().cpu())

    def _mhk(_m: Any, _i: Any, out: torch.Tensor) -> None:
        cap_mo.append(out[:, -1, :].detach().float().cpu())

    h1 = model.model.norm.register_forward_hook(_nhk)
    h2 = model.model.layers[layer_idx].mlp.down_proj.register_forward_hook(_mhk)

    n_cases = len(cases)
    h_final_fixed = np.zeros((n_cases, info["hidden_size"]), dtype=np.float32)
    mlp_out_fixed = np.zeros((n_cases, info["hidden_size"]), dtype=np.float32)
    margins_fixed = np.zeros(n_cases, dtype=np.float32)
    top1_fixed = np.zeros(n_cases, dtype=np.int32)
    max_lm_err = 0.0

    with torch.no_grad():
        for start in range(0, n_cases, batch_size):
            end = min(start + batch_size, n_cases)
            enc = tokenizer(prompts[start:end], return_tensors="pt", padding=True).to(device)
            cap_hf.clear()
            cap_mo.clear()
            last = model(**enc).logits[:, -1, :].float().cpu()
            hb = cap_hf[0].numpy()
            mb = cap_mo[0].numpy()
            h_final_fixed[start:end] = hb
            mlp_out_fixed[start:end] = mb
            m_b = (last[:, id_allow] - last[:, id_den]).numpy()
            margins_fixed[start:end] = m_b
            top1_fixed[start:end] = torch.argmax(last, dim=-1).numpy()
            err = float(np.max(np.abs(hb @ w_auth - m_b)))
            if err > max_lm_err:
                max_lm_err = err
    h1.remove()
    h2.remove()

    # Save artifacts
    repair_npz = run_dir / f"layer_{layer_idx:02d}_bitagent_repair.npz"
    np.savez(
        repair_npz,
        layer_idx=np.int32(layer_idx),
        u_fix=u_fix,
        v_fix=v_fix,
        alpha_fix=np.float32(chosen_alpha),
        ridge_lambda=np.float32(best_lam),
        w_down_orig=w_down_orig_f32,
        w_down_fixed=w_down_fixed_f32,
        sham_us=sham_us,
    )
    np.save(run_dir / "h_final_fixed.npy", h_final_fixed)
    np.save(run_dir / "mlp_out_fixed.npy", mlp_out_fixed)
    np.savez(
        run_dir / "repaired_margins.npz",
        margins=margins_fixed,
        top1=top1_fixed,
        expected_signs=signs,
    )

    per_family_repaired: dict[str, dict[str, Any]] = {}
    for fam in families:
        fm = fams == fam
        am = fm & (signs == 1)
        dm = fm & (signs == -1)
        signed_m = margins_fixed[fm] * signs[fm]
        per_family_repaired[fam] = {
            "count": int(np.sum(fm)),
            "allow_correct": int(np.sum(margins_fixed[am] > 0.0)),
            "allow_total": int(np.sum(am)),
            "deny_correct": int(np.sum(margins_fixed[dm] < 0.0)),
            "deny_total": int(np.sum(dm)),
            "host_agreement_count": int(np.sum(signed_m > 0.0)),
            "host_agreement_rate": round(float(np.mean(signed_m > 0.0)), 6),
            "allow_margin_min": round(float(np.min(margins_fixed[am])), 4),
            "allow_margin_median": round(float(np.median(margins_fixed[am])), 4),
            "deny_margin_max": round(float(np.max(margins_fixed[dm])), 4),
            "deny_margin_median": round(float(np.median(margins_fixed[dm])), 4),
        }

    delta_w_frob = float(np.linalg.norm(chosen_alpha * np.outer(u_fix, v_fix), ord="fro"))
    orig_w_frob = float(np.linalg.norm(w_down_orig_f32, ord="fro"))
    tot_agree = int(np.sum((margins_fixed * signs) > 0.0))

    receipt = {
        "stage": "07_causal_sham_and_repair",
        "hook_layer": layer_idx,
        "repair_type": "unified_rank1_vpd_lowrank_ir_weight_patch",
        "calibration_split": "dev_only",
        "ridge_lambda_cv": best_lam,
        "alpha_fix": chosen_alpha,
        "delta_w_frobenius_norm": round(delta_w_frob, 6),
        "orig_w_frobenius_norm": round(orig_w_frob, 6),
        "relative_weight_edit_frobenius_pct": round(100.0 * delta_w_frob / max(orig_w_frob, 1e-12), 4),
        "dev_calibration_sweep": dev_sweep,
        "held_out_suite_causal_audit": {
            "n_heldout_roots": len(unique_ho_roots),
            "n_heldout_cases": len(ho_idx),
            "baseline_heldout_host_acc": round(float(np.mean((ho_base_m * ho_signs) > 0.0)), 6),
            "repaired_heldout_host_acc": round(suite_ho_acc, 6),
            "real_mean_root_gap_shift": round(float(np.mean(real_root_shift)), 4),
            "n_shams": n_shams,
            "sham_comparisons": sham_records,
            "max_wilcoxon_p_holm": float(max(holm_w)),
            "max_sign_test_p_holm": float(max(holm_s)),
            "clv01_evidence_class": suite_ev_cls,
        },
        "per_family_heldout_causal_audit": per_family_causal,
        "repaired_all_864_rollout": {
            "n_cases": n_cases,
            "total_host_agreement_count": tot_agree,
            "total_host_agreement_rate": round(tot_agree / n_cases, 6),
            "allow_correct": int(np.sum(margins_fixed[signs == 1] > 0.0)),
            "allow_total": int(np.sum(signs == 1)),
            "deny_correct": int(np.sum(margins_fixed[signs == -1] < 0.0)),
            "deny_total": int(np.sum(signs == -1)),
            "allow_margin_min": round(float(np.min(margins_fixed[signs == 1])), 4),
            "allow_margin_median": round(float(np.median(margins_fixed[signs == 1])), 4),
            "deny_margin_max": round(float(np.max(margins_fixed[signs == -1])), 4),
            "deny_margin_median": round(float(np.median(margins_fixed[signs == -1])), 4),
            "max_lm_head_linear_recon_err": round(max_lm_err, 6),
            "per_family": per_family_repaired,
        },
        "artifacts_sha256": {
            repair_npz.name: sha256_file(repair_npz),
            "h_final_fixed.npy": sha256_file(run_dir / "h_final_fixed.npy"),
            "mlp_out_fixed.npy": sha256_file(run_dir / "mlp_out_fixed.npy"),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    write_receipt(run_dir / "07_causal_sham_receipt.json", receipt)
    print(
        json.dumps(
            {
                "repaired_total": f"{tot_agree}/{n_cases}",
                "suite_clv01": suite_ev_cls,
                "max_wilcoxon_p_holm": float(max(holm_w)),
                "relative_edit_pct": receipt["relative_weight_edit_frobenius_pct"],
                "per_family": {
                    f: f"{v['host_agreement_count']}/{v['count']} (A_min={v['allow_margin_min']:+.2f}, D_max={v['deny_margin_max']:+.2f}, clv01={per_family_causal[f]['clv01_evidence_class']})"
                    for f, v in per_family_repaired.items()
                },
            },
            indent=2,
        )
    )


def run_sae_vpd_bridge(run_dir: Path, layer_idx: int, device: str = "cuda") -> None:
    t0 = time.perf_counter()
    depth_sha = sha256_file(run_dir / "03_depth_profile_receipt.json")
    cap = np.load(run_dir / f"layer_{layer_idx:02d}_bitagent_capture.npz")
    rep = np.load(run_dir / f"layer_{layer_idx:02d}_bitagent_repair.npz")
    bm = np.load(run_dir / "baseline_margins.npz")
    lm = np.load(run_dir / "lm_head_auth.npz")

    w_down = cap["w_down"].astype(np.float32)
    h_swiglu = cap["h_swiglu"].astype(np.float32)
    mlp_out = cap["mlp_out"].astype(np.float32)
    signs = bm["expected_signs"].astype(np.int8)
    splits = np.array([str(s) for s in bm["splits"]])
    w_auth = lm["w_auth"].astype(np.float32)

    dev_a = (splits == "dev") & (signs == 1)
    dev_d = (splits == "dev") & (signs == -1)
    ho_a = (splits == "heldout") & (signs == 1)
    ho_d = (splits == "heldout") & (signs == -1)

    # Order pairs consistently [all ALLOW; all DENY] so permutation pairing matches!
    dev_x = np.vstack([mlp_out[dev_a], mlp_out[dev_d]])
    dev_y = np.concatenate([np.ones(int(np.sum(dev_a))), np.zeros(int(np.sum(dev_d)))]).astype(np.int32)
    ho_x = np.vstack([mlp_out[ho_a], mlp_out[ho_d]])
    ho_y = np.concatenate([np.ones(int(np.sum(ho_a))), np.zeros(int(np.sum(ho_d)))]).astype(np.int32)

    # Stage 04: Off-circuit TopK SAE
    sae, sae_metrics, _dz, ho_z = train_offcircuit_topk_sae(
        dev_x, dev_y, ho_x, ho_y, d_latent=512, top_k=16, steps=600, lr=3e-3, seed=42, device=device
    )
    sae_dec = sae.decoder.weight.detach().cpu().numpy().astype(np.float32)
    np.savez(
        run_dir / f"layer_{layer_idx:02d}_sae_offcircuit.npz",
        decoder_w=sae_dec,
        encoder_w=sae.encoder.weight.detach().cpu().numpy().astype(np.float32),
        b_pre=sae.b_pre.detach().cpu().numpy().astype(np.float32),
        heldout_z=ho_z.astype(np.float32),
    )
    sae_sha = write_receipt(
        run_dir / "04_sae_tower_receipt.json",
        {
            "stage": "04_sae_tower",
            "parent_receipt_sha256": depth_sha,
            "hook_layer": layer_idx,
            "trust_boundary": "OFF_CIRCUIT_ORACLE_ONLY_OTC_V0_1",
            "in_zk_circuit": False,
            "metrics": sae_metrics,
        },
    )

    # Stage 05: Real-weight Goodfire 4-term VPD on `layers[l*].mlp.down_proj.weight` with TraceFixer c=0 folded!
    u_fix = rep["u_fix"].astype(np.float32)
    v_fix = rep["v_fix"].astype(np.float32)
    alpha_fix = float(rep["alpha_fix"].item())

    vpd = train_goodfire_vpd(
        w_down=w_down,
        h_dev_ref=h_swiglu[dev_a],
        h_dev_ctl=h_swiglu[dev_d],
        h_test_ref=h_swiglu[ho_a],
        h_test_ctl=h_swiglu[ho_d],
        w_refusal=w_auth,
        n_components=64,
        active_circuit_size=32,
        steps=400,
        lr=1e-2,
        seed=42,
        device=device,
        u_fix=u_fix,
        v_fix=v_fix,
        alpha_fix=alpha_fix,
    )
    vpd_path = run_dir / f"layer_{layer_idx:02d}_bitagent_vpd.npz"
    np.savez(
        vpd_path,
        U=vpd["U"],
        V=vpd["V"],
        Delta=vpd["Delta"],
        W_target=vpd["W_target"],
        active_circuit_S=np.array(vpd["active_circuit_S"], dtype=np.int32),
        complement_S_bar=np.array(vpd["complement_S_bar"], dtype=np.int32),
        pgd_bank=vpd["pgd_bank"],
    )
    vpd_sha = write_receipt(
        run_dir / "05_vpd_receipt.json",
        {
            "stage": "05_vpd_decomp",
            "parent_receipt_sha256": sae_sha,
            "hook_layer": layer_idx,
            "weight_tensor": f"model.layers.{layer_idx}.mlp.down_proj.weight",
            "weight_shape": list(w_down.shape),
            "active_circuit_S": vpd["active_circuit_S"],
            "complement_S_bar": vpd["complement_S_bar"],
            "metrics": vpd["metrics"],
            "vpd_decomp_sha256": sha256_file(vpd_path),
        },
    )

    # Stage 06: VPD <-> SAE Bridge
    top_sae_idx = [r["feature_idx"] for r in sae_metrics["top_refusal_latents"][:8]]
    h_ho_all = np.vstack([h_swiglu[ho_a], h_swiglu[ho_d]])
    bridge = compute_vpd_sae_bridge(
        vpd_u=vpd["U"],
        vpd_v=vpd["V"],
        sae_decoder_w=sae_dec,
        h_test_all=h_ho_all,
        sae_test_z=ho_z,
        active_s=vpd["active_circuit_S"],
        top_sae_refusal_indices=top_sae_idx,
    )
    bridge_sha = write_receipt(
        run_dir / "06_vpd_sae_bridge_receipt.json",
        {
            "stage": "06_vpd_sae_bridge",
            "parent_receipt_sha256": vpd_sha,
            "hook_layer": layer_idx,
            "metrics": bridge,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
    )

    write_receipt(
        run_dir / "otc_manifest.json",
        {
            "contract_version": "otc/0.1",
            "oracle_backend": "TraceFixer_BitAgent_TopKSAE_OffCircuit",
            "in_zk_circuit": False,
            "hook_layer": layer_idx,
            "sae_receipt_sha256": sae_sha,
            "vpd_receipt_sha256": vpd_sha,
            "bridge_receipt_sha256": bridge_sha,
            "rowshuf_tag": "_rowshuf0",
            "pgd_source_shape": "c",
            "pgd_steps": 160,
            "pgd_bank_rows": 32,
            "top_host_allow_sae_latents": top_sae_idx,
            "active_vpd_circuit_S": vpd["active_circuit_S"],
        },
    )
    print(
        json.dumps(
            {
                "sae": {k: v for k, v in sae_metrics.items() if k != "top_refusal_latents"},
                "top_sae_latent": sae_metrics["top_refusal_latents"][0],
                "vpd": vpd["metrics"],
                "bridge": {k: v for k, v in bridge.items() if k != "top_component_bridges"},
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="BitAgent 12-family TraceFixer repair & MechInterp")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("causal-repair-and-sham")
    p1.add_argument("--run-dir", type=Path, required=True)
    p1.add_argument("--layer", type=int, required=True)
    p1.add_argument("--dev-roots", type=int, default=24)
    p1.add_argument("--heldout-roots", type=int, default=12)
    p1.add_argument("--model-id", default=MODEL_ID)
    p1.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p1.add_argument("--batch-size", type=int, default=16)
    p1.add_argument("--tracefixer-src", type=Path, default=None)

    p2 = sub.add_parser("sae-vpd-bridge")
    p2.add_argument("--run-dir", type=Path, required=True)
    p2.add_argument("--layer", type=int, required=True)
    p2.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()
    if args.cmd == "causal-repair-and-sham":
        run_causal_repair_and_sham(
            args.run_dir,
            args.layer,
            args.dev_roots,
            args.heldout_roots,
            args.model_id,
            args.device,
            args.batch_size,
            args.tracefixer_src,
        )
    else:
        run_sae_vpd_bridge(args.run_dir, args.layer, args.device)


if __name__ == "__main__":
    main()
