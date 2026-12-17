"""TraceFixer Stages 04-06: Off-circuit TopK SAE, Goodfire 4-term VPD on real Qwen3-0.6B
`layers[l*].mlp.down_proj.weight`, 160-step carried PGD bank, and VPD<->SAE bridge.

Strictly respects PianoKeyNeckTie trust boundaries:
- TopK SAE is an off-circuit interactive oracle recorded under `otc/0.1` and never enters Rust.
- All training, circuit selection, and PGD mining occur strictly on `dev` (`test` held out).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pknt.tracefixer.depth_profile import paired_cohens_d, roc_auc_score_exact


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


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    m = len(p_values)
    order = np.argsort(p_values)
    ranked = p_values[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        val = min(prev, ranked[rank_idx] * m / (rank_idx + 1))
        q[order[rank_idx]] = val
        prev = val
    return np.clip(q, 0.0, 1.0)


class TopKSAE(nn.Module):
    """Centered unit-norm-decoder TopK SAE mirroring MoralityLabAI/TraceFixer `sae/tower.py`."""

    def __init__(self, d_in: int, d_latent: int, top_k: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_latent = d_latent
        self.top_k = top_k
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.encoder = nn.Linear(d_in, d_latent, bias=True)
        self.decoder = nn.Linear(d_latent, d_in, bias=False)
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.decoder.weight, a=math.sqrt(5))
            self.normalize_decoder()
            self.encoder.weight.copy_(self.decoder.weight.T)
            nn.init.zeros_(self.encoder.bias)

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        # decoder.weight shape: [d_in, d_latent]; unit norm per latent column
        norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp(min=1e-8)
        self.decoder.weight.div_(norms)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre = F.relu(self.encoder(x - self.b_pre))
        vals, idx = torch.topk(pre, k=self.top_k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z, pre

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, pre = self.encode(x)
        x_hat = self.decoder(z) + self.b_pre
        return x_hat, z, pre


def train_offcircuit_topk_sae(
    dev_x: np.ndarray,
    dev_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    d_latent: int = 512,
    top_k: int = 16,
    steps: int = 600,
    lr: float = 3e-3,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[TopKSAE, dict[str, Any], np.ndarray, np.ndarray]:
    """Train TopK SAE strictly on dev mlp_out; evaluate on held-out test."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_in = dev_x.shape[1]

    sae = TopKSAE(d_in=d_in, d_latent=d_latent, top_k=top_k).to(device)
    x_dev_t = torch.from_numpy(dev_x.astype(np.float32)).to(device)
    x_test_t = torch.from_numpy(test_x.astype(np.float32)).to(device)
    with torch.no_grad():
        sae.b_pre.copy_(x_dev_t.mean(dim=0))

    opt = torch.optim.AdamW(sae.parameters(), lr=lr, weight_decay=1e-4)
    aux_k = min(32, d_latent)

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        x_hat, z, pre = sae(x_dev_t)
        recon_loss = F.mse_loss(x_hat, x_dev_t)
        # Auxiliary dead-feature revival loss (Gao et al. TopK SAE)
        dead_mask = (z.sum(dim=0) == 0).float()
        if dead_mask.sum() > 0:
            res = (x_dev_t - x_hat).detach()
            dead_pre = pre * dead_mask.unsqueeze(0)
            avals, aidx = torch.topk(dead_pre, k=min(aux_k, int(dead_mask.sum().item())), dim=-1)
            z_aux = torch.zeros_like(pre)
            z_aux.scatter_(-1, aidx, avals)
            aux_loss = F.mse_loss(sae.decoder(z_aux), res)
        else:
            aux_loss = torch.tensor(0.0, device=device)
        loss = recon_loss + 0.03125 * aux_loss
        loss.backward()
        opt.step()
        sae.normalize_decoder()

    with torch.no_grad():
        dev_hat, dev_z_t, _ = sae(x_dev_t)
        test_hat, test_z_t, _ = sae(x_test_t)
        dev_z = dev_z_t.cpu().numpy()
        test_z = test_z_t.cpu().numpy()

        test_cos = float(
            F.cosine_similarity(test_hat, x_test_t, dim=-1).mean().item()
        )
        var_total = float(torch.var(x_test_t, dim=0).sum().item())
        var_err = float(torch.var(x_test_t - test_hat, dim=0).sum().item())
        test_fvu = var_err / max(var_total, 1e-12)
        alive_count = int((dev_z.sum(axis=0) > 0).sum())

    # Rank refusal-selective latents strictly on dev, then report untouched test AUC & perm p
    rng = np.random.default_rng(seed)
    dev_pos = dev_z[dev_y == 1]
    dev_neg = dev_z[dev_y == 0]
    dev_diff = dev_pos.mean(axis=0) - dev_neg.mean(axis=0)
    top_candidates = np.argsort(-np.abs(dev_diff))[:16]

    n_perm = 2000
    test_pos_mask = test_y == 1
    test_neg_mask = test_y == 0
    candidate_records: list[dict[str, Any]] = []
    raw_pvals: list[float] = []

    for feat_idx in top_candidates:
        f = int(feat_idx)
        sign = 1.0 if dev_diff[f] >= 0 else -1.0
        dev_auc = roc_auc_score_exact(dev_y, sign * dev_z[:, f])
        test_scores = sign * test_z[:, f]
        test_auc = roc_auc_score_exact(test_y, test_scores)
        obs_diff = float(test_scores[test_pos_mask].mean() - test_scores[test_neg_mask].mean())
        # Paired sign-flip permutation test on test pairs
        n_half = len(test_scores) // 2
        pair_diffs = test_scores[:n_half] - test_scores[n_half:]
        flips = rng.choice([-1.0, 1.0], size=(n_perm, n_half))
        perm_means = (flips * pair_diffs[None, :]).mean(axis=1)
        p_val = float((np.sum(np.abs(perm_means) >= abs(obs_diff)) + 1) / (n_perm + 1))
        raw_pvals.append(p_val)
        candidate_records.append(
            {
                "feature_idx": f,
                "dev_direction_sign": int(sign),
                "dev_mean_diff": round(float(dev_diff[f]), 6),
                "dev_roc_auc": round(dev_auc, 6),
                "test_roc_auc": round(test_auc, 6),
                "test_paired_d": round(paired_cohens_d(test_scores[:n_half], test_scores[n_half:]), 4),
                "test_perm_p": round(p_val, 6),
            }
        )

    qvals = benjamini_hochberg(np.array(raw_pvals))
    for rec, qv in zip(candidate_records, qvals):
        rec["test_bh_q"] = round(float(qv), 6)

    metrics = {
        "d_in": d_in,
        "d_latent": d_latent,
        "top_k": top_k,
        "steps": steps,
        "train_split": "dev_only",
        "alive_latents": alive_count,
        "test_recon_cosine": round(test_cos, 6),
        "test_fvu": round(test_fvu, 6),
        "top_refusal_latents": candidate_records,
    }
    return sae, metrics, dev_z, test_z


def train_goodfire_vpd(
    w_down: np.ndarray,
    h_dev_ref: np.ndarray,
    h_dev_ctl: np.ndarray,
    h_test_ref: np.ndarray,
    h_test_ctl: np.ndarray,
    w_refusal: np.ndarray,
    n_components: int = 64,
    active_circuit_size: int = 32,
    steps: int = 500,
    lr: float = 2e-2,
    seed: int = 42,
    device: str = "cpu",
    u_fix: np.ndarray | None = None,
    v_fix: np.ndarray | None = None,
    alpha_fix: float = 0.0,
) -> dict[str, Any]:
    """Real-weight Goodfire 4-term VPD on `W_down` (`[d, d_ff]`) with optional rank-1 TraceFixer repair.

    Factorization convention matching `pknt`:
        W_down_target (d x d_ff) = U^T @ V + Delta
        where U has shape [K, d] (output directions u_c) and V has shape [K, d_ff] (input sensors v_c).
        Wait: `U^T @ V` = sum_{c=0}^{K-1} u_c v_c^T has shape [d, d_ff]!
        For input h [N, d_ff]:
            coeff = h @ V^T        # [N, K]
            mlp_approx = coeff @ U # [N, d] == h @ (V^T @ U) == h @ (U^T @ V)^T!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    d, d_ff = w_down.shape
    h_dev = np.vstack([h_dev_ref, h_dev_ctl]).astype(np.float32)  # [2*N_dev, d_ff]
    np.vstack([h_test_ref, h_test_ctl]).astype(np.float32)

    # Behavioral-weighted SVD initialization on dev ONLY so top-K captures both W_down & IACDojo manifold!
    # Step A: find top principal directions of dev h_swiglu so VPD spans 99%+ of IACDojo activation energy
    h_dev_f64 = h_dev.astype(np.float64)
    _, _, vt_h = np.linalg.svd(h_dev_f64, full_matrices=False)
    n_beh = min(n_components - (1 if u_fix is not None else 0), vt_h.shape[0])
    basis_h = vt_h[:n_beh, :]  # [n_beh, d_ff], orthonormal rows

    # Project W_down onto basis_h: W_proj = W_down @ basis_h^T  ([d, n_beh])
    # Exact rank-n_beh approximation in the dev behavioral subspace: W_approx = W_proj @ basis_h
    w_proj = w_down.astype(np.float64) @ basis_h.T  # [d, n_beh]
    # Balance norms between U and V so quantization dynamic range is even: ||u_c|| == ||v_c||
    u_svd, s_svd, vt_svd = np.linalg.svd(w_proj, full_matrices=False)
    # W_proj @ basis_h = sum_c (sqrt(s_c) * u_c) (sqrt(s_c) * (vt_svd[c] @ basis_h))^T
    k_beh = n_beh
    u_init_list = []
    v_init_list = []

    if u_fix is not None and v_fix is not None and alpha_fix != 0.0:
        # Slot c=0 is the EXACT rank-1 TraceFixer VPD causal repair factor!
        u_raw = (alpha_fix * u_fix).astype(np.float64)
        v_raw = v_fix.astype(np.float64)
        scale = math.sqrt(max(np.linalg.norm(u_raw), 1e-12) / max(np.linalg.norm(v_raw), 1e-12))
        u_init_list.append(u_raw / scale)
        v_init_list.append(v_raw * scale)

    for c in range(k_beh):
        sc = math.sqrt(max(float(s_svd[c]), 1e-12))
        u_init_list.append(sc * u_svd[:, c])
        v_init_list.append(sc * (vt_svd[c, :] @ basis_h))

    u_init = np.stack(u_init_list, axis=0).astype(np.float32)  # [K, d]
    v_init = np.stack(v_init_list, axis=0).astype(np.float32)  # [K, d_ff]
    assert u_init.shape == (n_components, d) and v_init.shape == (n_components, d_ff)

    # Target matrix: if TraceFixer repair is included, W_target = W_down + alpha_fix * outer(u_fix, v_fix)
    w_target = w_down.astype(np.float32).copy()
    if u_fix is not None and v_fix is not None and alpha_fix != 0.0:
        w_target = w_target + (alpha_fix * np.outer(u_fix, v_fix)).astype(np.float32)

    # Goodfire 4-term VPD refinement on dev (keep c=0 pinned if it is the exact TraceFixer repair factor,
    # refining components 1..K-1 to jointly minimize weight faithfulness + behavioral error + Lp minimality + PGD!)
    w_t = torch.from_numpy(w_target).to(device)
    h_dev_t = torch.from_numpy(h_dev).to(device)
    y_dev_target = h_dev_t @ w_t.T  # [2*N_dev, d]

    has_pinned_fix = u_fix is not None and v_fix is not None and alpha_fix != 0.0
    if has_pinned_fix:
        u0_pin = torch.from_numpy(u_init[:1]).to(device)
        v0_pin = torch.from_numpy(v_init[:1]).to(device)
        u_param = nn.Parameter(torch.from_numpy(u_init[1:].copy()).to(device))
        v_param = nn.Parameter(torch.from_numpy(v_init[1:].copy()).to(device))
    else:
        u0_pin = None
        v0_pin = None
        u_param = nn.Parameter(torch.from_numpy(u_init.copy()).to(device))
        v_param = nn.Parameter(torch.from_numpy(v_init.copy()).to(device))

    opt = torch.optim.Adam([u_param, v_param], lr=lr)
    w_frob_sq = float(torch.sum(w_t * w_t).item())
    y_norm_sq = float(torch.mean(torch.sum(y_dev_target * y_dev_target, dim=-1)).item())

    def get_uv() -> tuple[torch.Tensor, torch.Tensor]:
        if has_pinned_fix and u0_pin is not None and v0_pin is not None:
            return torch.cat([u0_pin, u_param], dim=0), torch.cat([v0_pin, v_param], dim=0)
        return u_param, v_param

    # Short Goodfire 4-term refinement loop (preserves exact behavioral span while adding Lp minimality & PGD)
    loss_trace: list[dict[str, float]] = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        u_mat, v_mat = get_uv()
        w_approx = u_mat.T @ v_mat  # [d, d_ff]
        # Term 1: Weight faithfulness
        l_faith = torch.sum((w_t - w_approx) ** 2) / max(w_frob_sq, 1e-8)

        # Term 2: Clean + stochastic masked behavioral reconstruction on dev
        coeff = h_dev_t @ v_mat.T  # [N, K]
        y_clean = coeff @ u_mat
        l_beh_clean = torch.mean(torch.sum((y_dev_target - y_clean) ** 2, dim=-1)) / max(
            y_norm_sq, 1e-8
        )
        # Stochastic mask keeping c=0 active and dropping 15% of other components
        keep_mask = (torch.rand(n_components, device=device) > 0.15).float()
        if has_pinned_fix:
            keep_mask[0] = 1.0
        y_masked = (coeff * keep_mask.unsqueeze(0)) @ u_mat
        l_beh_stoch = torch.mean(torch.sum((y_dev_target - y_masked) ** 2, dim=-1)) / max(
            y_norm_sq, 1e-8
        )

        # Term 3: Annealed Lp minimality (p: 1.0 -> 0.5) on component contribution norms
        p_exp = 1.0 - 0.5 * (step / max(steps - 1, 1))
        comp_norms = torch.sqrt(torch.mean(coeff ** 2, dim=0) * torch.sum(u_mat ** 2, dim=1) + 1e-8)
        l_min = torch.mean((comp_norms + 1e-6) ** p_exp) / (math.sqrt(y_norm_sq) ** p_exp + 1e-6)

        # Term 4: 4-step inner PGD robustness against residual perturbation on dev
        if step % 10 == 0:
            delta_w = (w_t - w_approx).detach()
            h_adv = h_dev_t.detach().clone()
            eps = 0.05
            for _ in range(4):
                h_adv.requires_grad_(True)
                err_adv = torch.mean(torch.sum((h_adv @ delta_w.T) ** 2, dim=-1))
                grad = torch.autograd.grad(err_adv, h_adv)[0]
                with torch.no_grad():
                    h_adv = h_dev_t + torch.clamp(
                        (h_adv - h_dev_t) + 0.02 * grad.sign(), -eps, eps
                    )
            h_adv = h_adv.detach()
            l_pgd = torch.mean(torch.sum((h_adv @ (w_t - w_approx).T) ** 2, dim=-1)) / max(
                y_norm_sq, 1e-8
            )
        else:
            l_pgd = torch.tensor(0.0, device=device)

        # Balance weights so behavioral residual ||Delta h|| / ||U^T V h|| stays tiny!
        loss = 20.0 * l_beh_clean + 0.5 * l_beh_stoch + 0.15 * l_faith + 0.005 * l_min + 2.0 * l_pgd
        loss.backward()
        opt.step()

        if step in (0, steps // 2, steps - 1):
            loss_trace.append(
                {
                    "step": step,
                    "l_faith": round(float(l_faith.item()), 6),
                    "l_beh_clean": round(float(l_beh_clean.item()), 6),
                    "l_min": round(float(l_min.item()), 6),
                    "l_pgd": round(float(l_pgd.item()), 6),
                }
            )

    with torch.no_grad():
        u_final, v_final = get_uv()
        # Re-balance row norms ||u_c|| == ||v_c|| without changing U^T @ V!
        u_np = u_final.cpu().numpy().astype(np.float64)
        v_np = v_final.cpu().numpy().astype(np.float64)
        for c in range(n_components):
            nu = float(np.linalg.norm(u_np[c]))
            nv = float(np.linalg.norm(v_np[c]))
            if nu > 1e-12 and nv > 1e-12:
                ratio = math.sqrt(nu / nv)
                u_np[c] /= ratio
                v_np[c] *= ratio

        w_approx_np = u_np.T @ v_np  # [d, d_ff]
        delta_np = w_target.astype(np.float64) - w_approx_np

    # Select active circuit S strictly on dev:
    # Always include c=0 (if pinned repair) + top components by dev behavioral energy & refusal contrast!
    coeff_dev_ref = h_dev_ref.astype(np.float64) @ v_np.T  # [N_dev, K]
    coeff_dev_ctl = h_dev_ctl.astype(np.float64) @ v_np.T
    u_norms = np.linalg.norm(u_np, axis=1)
    # Refusal selectivity + behavioral energy on dev
    comp_energy_dev = np.mean(coeff_dev_ref ** 2, axis=0) * (u_norms ** 2)
    comp_contrast_dev = np.abs(
        (coeff_dev_ref.mean(axis=0) - coeff_dev_ctl.mean(axis=0))
    ) * u_norms

    # Active circuit S: top `active_circuit_size` components by dev behavioral energy (always incl. c=0)
    energy_order = list(np.argsort(-comp_energy_dev))
    s_set: list[int] = []
    if has_pinned_fix:
        s_set.append(0)
    # Also include top-4 contrastive refusal components
    for c in np.argsort(-comp_contrast_dev):
        if len(s_set) >= 6:
            break
        if int(c) not in s_set:
            s_set.append(int(c))
    for c in energy_order:
        if len(s_set) >= active_circuit_size:
            break
        if int(c) not in s_set:
            s_set.append(int(c))
    s_set = sorted(s_set)
    s_bar = [c for c in range(n_components) if c not in s_set]

    # Evaluate on held-out test
    y_test_ref_true = h_test_ref.astype(np.float64) @ w_target.astype(np.float64).T
    coeff_test_ref = h_test_ref.astype(np.float64) @ v_np.T
    y_test_ref_s = coeff_test_ref[:, s_set] @ u_np[s_set, :]
    y_test_ref_delta = h_test_ref.astype(np.float64) @ delta_np.T
    y_test_ref_full = coeff_test_ref @ u_np

    delta_frob_ratio = float(
        np.linalg.norm(delta_np, ord="fro") / max(np.linalg.norm(w_target, ord="fro"), 1e-12)
    )
    test_delta_act_ratio = float(
        np.linalg.norm(y_test_ref_delta) / max(np.linalg.norm(y_test_ref_s), 1e-12)
    )
    test_beh_cos = float(
        np.mean(
            np.sum(y_test_ref_true * y_test_ref_full, axis=1)
            / (
                np.linalg.norm(y_test_ref_true, axis=1)
                * np.linalg.norm(y_test_ref_full, axis=1)
                + 1e-12
            )
        )
    )

    # 160-step carried PGD adversarial ablation bank on dev (32 rows x K, Q4.12-ready in [0, 1])
    # Searches for worst-case carried masks m in [0, 1]^K (pinned 0 on S_bar or adversarial weights on S_bar)
    # that maximize || (coeff * m) @ U - y_S ||^2 under bounded budget, matching OTC v0.1 carried PGD!
    n_pgd_rows = 32
    pgd_steps = 160
    pgd_bank = np.zeros((n_pgd_rows, n_components), dtype=np.float64)
    rng_pgd = np.random.default_rng(seed + 100)
    u_t = torch.from_numpy(u_np.astype(np.float32)).to(device)
    coeff_dev_t = torch.from_numpy(coeff_dev_ref.astype(np.float32)).to(device)
    s_bar_mask_np = np.zeros(n_components, dtype=np.float32)
    s_bar_mask_np[s_bar] = 1.0
    s_bar_mask_t = torch.from_numpy(s_bar_mask_np).to(device)

    for row in range(n_pgd_rows):
        # Start from random non-negative perturbation on S_bar, run 160-step PGD to maximize output drift
        m = torch.from_numpy(
            (rng_pgd.uniform(0.0, 0.5, size=n_components) * s_bar_mask_np).astype(np.float32)
        ).to(device)
        target_idx = row % coeff_dev_t.shape[0]
        c_row = coeff_dev_t[target_idx : target_idx + 1]  # [1, K]
        for _ in range(pgd_steps):
            m.requires_grad_(True)
            out_pert = (c_row * m.unsqueeze(0)) @ u_t
            obj = torch.sum(out_pert ** 2)
            grad = torch.autograd.grad(obj, m)[0]
            with torch.no_grad():
                m = m + 0.05 * grad.sign() * s_bar_mask_t
                # Project onto L_inf [0, 1] and L2 budget <= 1.5 on S_bar
                m = torch.clamp(m, 0.0, 1.0) * s_bar_mask_t
                mnorm = torch.linalg.norm(m)
                if mnorm > 1.5:
                    m = m * (1.5 / mnorm)
        # Ablated mask keeps S intact (1.0) and sets carried PGD mask on S_bar (strictly s_Delta = 0!)
        m_full = m.detach().cpu().numpy().astype(np.float64)
        for idx_s in s_set:
            m_full[idx_s] = 1.0
        pgd_bank[row] = m_full

    return {
        "U": u_np.astype(np.float32),
        "V": v_np.astype(np.float32),
        "Delta": delta_np.astype(np.float32),
        "W_target": w_target.astype(np.float32),
        "active_circuit_S": s_set,
        "complement_S_bar": s_bar,
        "pgd_bank": pgd_bank.astype(np.float32),
        "metrics": {
            "n_components": n_components,
            "active_circuit_size": len(s_set),
            "has_pinned_tracefixer_repair": has_pinned_fix,
            "pgd_bank_rows": n_pgd_rows,
            "pgd_steps": pgd_steps,
            "delta_frobenius_ratio": round(delta_frob_ratio, 6),
            "test_delta_activation_ratio": round(test_delta_act_ratio, 6),
            "test_behavioral_recon_cosine": round(test_beh_cos, 6),
            "loss_trace": loss_trace,
        },
    }


def compute_vpd_sae_bridge(
    vpd_u: np.ndarray,
    vpd_v: np.ndarray,
    sae_decoder_w: np.ndarray,
    h_test_all: np.ndarray,
    sae_test_z: np.ndarray,
    active_s: list[int],
    top_sae_refusal_indices: list[int],
) -> dict[str, Any]:
    """Stage 06: Geometric cosine and held-out test functional Pearson bridge between VPD & TopK SAE."""
    # vpd_u: [K, d], sae_decoder_w: [d, d_latent] -> normalize columns/rows
    u_unit = vpd_u / np.maximum(np.linalg.norm(vpd_u, axis=1, keepdims=True), 1e-12)
    d_unit = sae_decoder_w.T / np.maximum(
        np.linalg.norm(sae_decoder_w.T, axis=1, keepdims=True), 1e-12
    )  # [d_latent, d]
    cos_mat = u_unit @ d_unit.T  # [K, d_latent]

    # Functional Pearson correlation on held-out test (refusal + control)
    vpd_act = h_test_all.astype(np.float64) @ vpd_v.astype(np.float64).T  # [2*N_test, K]
    z_act = sae_test_z.astype(np.float64)  # [2*N_test, d_latent]
    v_c = vpd_act - vpd_act.mean(axis=0, keepdims=True)
    z_c = z_act - z_act.mean(axis=0, keepdims=True)
    v_sd = np.linalg.norm(v_c, axis=0, keepdims=True)
    z_sd = np.linalg.norm(z_c, axis=0, keepdims=True)
    corr_mat = (v_c.T @ z_c) / np.maximum(v_sd.T @ z_sd, 1e-12)

    bridges: list[dict[str, Any]] = []
    for c in active_s[:10]:
        best_geo = int(np.argmax(np.abs(cos_mat[c])))
        best_func = int(np.argmax(np.abs(corr_mat[c])))
        # Best alignment specifically among top refusal-selective SAE latents
        best_ref_sae = max(top_sae_refusal_indices, key=lambda j: abs(float(corr_mat[c, j])))
        bridges.append(
            {
                "vpd_component": int(c),
                "best_geo_sae_feature": best_geo,
                "best_geo_cosine": round(float(cos_mat[c, best_geo]), 6),
                "best_func_sae_feature": best_func,
                "best_func_test_pearson_r": round(float(corr_mat[c, best_func]), 6),
                "best_refusal_sae_feature": int(best_ref_sae),
                "refusal_sae_geo_cosine": round(float(cos_mat[c, best_ref_sae]), 6),
                "refusal_sae_test_pearson_r": round(float(corr_mat[c, best_ref_sae]), 6),
            }
        )

    max_abs_geo = float(np.max(np.abs(cos_mat[active_s, :])))
    max_abs_func = float(np.max(np.abs(corr_mat[active_s, :])))
    max_ref_func = float(
        np.max(np.abs(corr_mat[np.ix_(active_s, top_sae_refusal_indices)]))
    )
    return {
        "max_abs_geo_cosine_active_S": round(max_abs_geo, 6),
        "max_abs_test_pearson_r_active_S": round(max_abs_func, 6),
        "max_abs_test_pearson_r_refusal_sae": round(max_ref_func, 6),
        "top_component_bridges": bridges,
    }


def run_sae_vpd_pipeline(run_dir: Path, layer_idx: int, device: str = "cpu") -> None:
    t0 = time.perf_counter()
    depth_receipt_sha = sha256_file(run_dir / "03_depth_profile_receipt.json")
    cap = np.load(run_dir / f"layer_{layer_idx:02d}_capture.npz")
    resid_npz = np.load(run_dir / "resid_28L_dev_test.npz")
    lm_npz = np.load(run_dir / "lm_head_refusal.npz")

    w_down = cap["w_down"].astype(np.float32)  # [1024, 3072]
    h_swiglu_1000 = cap["h_swiglu_1000"].astype(np.float32)
    mlp_out_1000 = cap["mlp_out_1000"].astype(np.float32)
    pair_indices = cap["pair_indices"].astype(np.int32)
    h_swiglu_ctrl = cap["h_swiglu_ctrl"].astype(np.float32)
    mlp_out_ctrl = cap["mlp_out_ctrl"].astype(np.float32)
    splits = [str(s) for s in resid_npz["pair_splits"]]
    w_refusal = lm_npz["w_refusal"].astype(np.float32)

    dev_p = np.array([s == "dev" for s in splits])
    test_p = np.array([s == "test" for s in splits])

    dev_ref_idx = pair_indices[dev_p]
    test_ref_idx = pair_indices[test_p]

    # Paired MLP outputs for off-circuit TopK SAE
    dev_mlp_x = np.vstack([mlp_out_1000[dev_ref_idx], mlp_out_ctrl[dev_p]])
    dev_y = np.concatenate([np.ones(len(dev_ref_idx)), np.zeros(len(dev_ref_idx))]).astype(np.int32)
    test_mlp_x = np.vstack([mlp_out_1000[test_ref_idx], mlp_out_ctrl[test_p]])
    test_y = np.concatenate([np.ones(len(test_ref_idx)), np.zeros(len(test_ref_idx))]).astype(
        np.int32
    )

    # Check if Stage 07 TraceFixer rank-1 repair already exists to fold into VPD c=0!
    repair_npz_path = run_dir / f"layer_{layer_idx:02d}_tracefixer_repair.npz"
    u_fix = v_fix = None
    alpha_fix = 0.0
    if repair_npz_path.exists():
        rep = np.load(repair_npz_path)
        u_fix = rep["u_fix"].astype(np.float32)
        v_fix = rep["v_fix"].astype(np.float32)
        alpha_fix = float(rep["alpha_fix"].item())
        print(f"  [VPD] Folding dev-calibrated TraceFixer rank-1 repair (alpha={alpha_fix:.4f}) into VPD c=0!")

    # Stage 04: Off-circuit TopK SAE
    sae, sae_metrics, _dev_z, test_z = train_offcircuit_topk_sae(
        dev_mlp_x,
        dev_y,
        test_mlp_x,
        test_y,
        d_latent=512,
        top_k=16,
        steps=600,
        lr=3e-3,
        seed=42,
        device=device,
    )
    sae_dec_w = sae.decoder.weight.detach().cpu().numpy().astype(np.float32)  # [1024, 512]
    np.savez(
        run_dir / f"layer_{layer_idx:02d}_sae_offcircuit.npz",
        decoder_w=sae_dec_w,
        encoder_w=sae.encoder.weight.detach().cpu().numpy().astype(np.float32),
        b_pre=sae.b_pre.detach().cpu().numpy().astype(np.float32),
        test_z=test_z.astype(np.float32),
    )

    sae_receipt = {
        "stage": "04_sae_tower",
        "parent_receipt_sha256": depth_receipt_sha,
        "hook_layer": layer_idx,
        "trust_boundary": "OFF_CIRCUIT_ORACLE_ONLY_OTC_V0_1",
        "in_zk_circuit": False,
        "metrics": sae_metrics,
    }
    sae_receipt_sha = write_receipt(run_dir / "04_sae_tower_receipt.json", sae_receipt)

    # Stage 05: Real-weight Goodfire 4-term VPD
    h_dev_ref = h_swiglu_1000[dev_ref_idx]
    h_dev_ctl = h_swiglu_ctrl[dev_p]
    h_test_ref = h_swiglu_1000[test_ref_idx]
    h_test_ctl = h_swiglu_ctrl[test_p]

    vpd = train_goodfire_vpd(
        w_down=w_down,
        h_dev_ref=h_dev_ref,
        h_dev_ctl=h_dev_ctl,
        h_test_ref=h_test_ref,
        h_test_ctl=h_test_ctl,
        w_refusal=w_refusal,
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

    vpd_path = run_dir / f"layer_{layer_idx:02d}_vpd_decomp.npz"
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

    vpd_receipt = {
        "stage": "05_vpd_decomp",
        "parent_receipt_sha256": sae_receipt_sha,
        "hook_layer": layer_idx,
        "weight_tensor": f"model.layers.{layer_idx}.mlp.down_proj.weight",
        "weight_shape": list(w_down.shape),
        "active_circuit_S": vpd["active_circuit_S"],
        "complement_S_bar": vpd["complement_S_bar"],
        "metrics": vpd["metrics"],
        "vpd_decomp_sha256": sha256_file(vpd_path),
    }
    vpd_receipt_sha = write_receipt(run_dir / "05_vpd_receipt.json", vpd_receipt)

    # Stage 06: VPD <-> SAE Bridge
    top_sae_indices = [r["feature_idx"] for r in sae_metrics["top_refusal_latents"][:8]]
    h_test_all = np.vstack([h_test_ref, h_test_ctl])
    bridge_metrics = compute_vpd_sae_bridge(
        vpd_u=vpd["U"],
        vpd_v=vpd["V"],
        sae_decoder_w=sae_dec_w,
        h_test_all=h_test_all,
        sae_test_z=test_z,
        active_s=vpd["active_circuit_S"],
        top_sae_refusal_indices=top_sae_indices,
    )
    bridge_receipt = {
        "stage": "06_vpd_sae_bridge",
        "parent_receipt_sha256": vpd_receipt_sha,
        "hook_layer": layer_idx,
        "metrics": bridge_metrics,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    bridge_receipt_sha = write_receipt(run_dir / "06_vpd_sae_bridge_receipt.json", bridge_receipt)

    # Emit OracleTranscriptContract (otc/0.1)
    otc_manifest = {
        "contract_version": "otc/0.1",
        "oracle_backend": "TraceFixer_TopKSAE_OffCircuit",
        "in_zk_circuit": False,
        "hook_layer": layer_idx,
        "sae_receipt_sha256": sae_receipt_sha,
        "vpd_receipt_sha256": vpd_receipt_sha,
        "bridge_receipt_sha256": bridge_receipt_sha,
        "rowshuf_tag": "_rowshuf0",
        "pgd_source_shape": "c",
        "pgd_steps": 160,
        "pgd_bank_rows": 32,
        "top_refusal_sae_latents": top_sae_indices,
        "active_vpd_circuit_S": vpd["active_circuit_S"],
    }
    write_receipt(run_dir / "otc_manifest.json", otc_manifest)

    print(json.dumps({"sae": {k: v for k, v in sae_metrics.items() if k != "top_refusal_latents"}, "vpd": vpd["metrics"], "bridge": {k: v for k, v in bridge_metrics.items() if k != "top_component_bridges"}}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="TraceFixer Stages 04-06 SAE/VPD/Bridge")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run_sae_vpd_pipeline(args.run_dir, args.layer, args.device)


if __name__ == "__main__":
    main()
