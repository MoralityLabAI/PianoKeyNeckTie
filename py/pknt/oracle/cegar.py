"""Off-circuit SAELens / NNceptor CEGAR oracle loop emitting OTC v0.1 + _rowshuf0 Parquet + PGD banks.

STRICT TRUST BOUNDARY:
  This module runs strictly off-circuit as an untrusted interactive oracle.
  No SAE or transcoder weights/encoders ever enter `rs/pknt-circuit` or `rs/pknt-whir`.
  All provenance handoffs to `param-decomp` and Phase 0 pass exclusively through
  `OracleTranscriptContract` (`otc/0.1`).
"""

from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from pknt.opspec.hashing import blake3_hex, merkle_root_hex
from pknt.opspec.m0_block import M0Fixture, run_m0_forward_exact
from pknt.oracle.otc import OracleRefutationRound, OracleTranscriptContract, StagedShardPin

AttentionImpl = Literal["flash", "xla"]


@dataclass(frozen=True)
class OracleActivationReport:
    """Off-circuit SAE spike telemetry over a candidate batch."""

    sae_release_tag: str
    target_hook_name: str
    target_latent_ids: list[int]
    delta_latent_spike_rate_fp: int
    complement_latent_spike_rate_fp: int
    per_row_leakage_scores: np.ndarray


class OracleHookBackend(Protocol):
    """Pluggable off-circuit interpretability hook backend (SAELens, NNceptor/vLLM, or local SAE)."""

    sae_release_tag: str
    target_hook_name: str

    def score_delta_leakage(
        self,
        dz_s: np.ndarray,
        dz_sbar: np.ndarray,
        dz_delta: np.ndarray,
    ) -> OracleActivationReport:
        """Scores per-row residual (Delta) and complement (Sbar) latent spikes off-circuit."""
        ...


class SAELensHookBackend:
    """Optional SAELens + TransformerLens off-circuit oracle adapter (lazy import).

    Never imported by Rust proving crates; fails closed with actionable guidance if
    invoked when the optional `[oracle]` dependencies (`sae-lens`, `transformer-lens`)
    are not installed.
    """

    def __init__(
        self,
        sae_release: str,
        sae_id: str,
        target_hook_name: str,
        target_latent_ids: list[int],
    ) -> None:
        self.sae_release_tag = f"{sae_release}:{sae_id}"
        self.target_hook_name = target_hook_name
        self.target_latent_ids = list(target_latent_ids)
        try:
            from sae_lens import SAE  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "SAELensHookBackend requires optional `[oracle]` extras: "
                "`pip install -e '.[oracle]'` (sae-lens, transformer-lens). "
                "Use LocalFixedPointOracleBackend for offline/CI CEGAR verification."
            ) from exc
        loaded = SAE.from_pretrained(release=sae_release, sae_id=sae_id)
        self._sae = loaded[0] if isinstance(loaded, tuple) else loaded

    def score_delta_leakage(
        self,
        dz_s: np.ndarray,
        dz_sbar: np.ndarray,
        dz_delta: np.ndarray,
    ) -> OracleActivationReport:
        import torch

        with torch.no_grad():
            t_d = torch.from_numpy(dz_delta[:, -1, :].astype(np.float32) / 4096.0)
            t_sb = torch.from_numpy(dz_sbar[:, -1, :].astype(np.float32) / 4096.0)
            f_d = self._sae.encode(t_d).cpu().numpy()
            f_sb = self._sae.encode(t_sb).cpu().numpy()
        lat = self.target_latent_ids
        d_active = (f_d[:, lat] > 0.0).mean(axis=1)
        sb_active = (f_sb[:, lat] > 0.0).mean(axis=1)
        return OracleActivationReport(
            sae_release_tag=self.sae_release_tag,
            target_hook_name=self.target_hook_name,
            target_latent_ids=lat,
            delta_latent_spike_rate_fp=min(10_000, round(10_000.0 * float(d_active.mean()))),
            complement_latent_spike_rate_fp=min(
                10_000, round(10_000.0 * float(sb_active.mean()))
            ),
            per_row_leakage_scores=d_active.astype(np.float64),
        )


class NNceptorVllmHookBackend:
    """White-box serving hook client for NNceptor on vLLM (strictly off-circuit oracle)."""

    def __init__(
        self,
        endpoint_url: str,
        sae_release_tag: str,
        target_hook_name: str,
        target_latent_ids: list[int],
        timeout_s: float = 30.0,
    ) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.sae_release_tag = sae_release_tag
        self.target_hook_name = target_hook_name
        self.target_latent_ids = list(target_latent_ids)
        self.timeout_s = timeout_s

    def score_delta_leakage(
        self,
        dz_s: np.ndarray,
        dz_sbar: np.ndarray,
        dz_delta: np.ndarray,
    ) -> OracleActivationReport:
        payload = json.dumps(
            {
                "hook_name": self.target_hook_name,
                "target_latent_ids": self.target_latent_ids,
                "dz_s_last": (dz_s[:, -1, :].astype(np.float64) / 4096.0).tolist(),
                "dz_sbar_last": (dz_sbar[:, -1, :].astype(np.float64) / 4096.0).tolist(),
                "dz_delta_last": (dz_delta[:, -1, :].astype(np.float64) / 4096.0).tolist(),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.endpoint_url}/v1/nnceptor/score_latents",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        scores = np.asarray(body["per_row_leakage_scores"], dtype=np.float64)
        return OracleActivationReport(
            sae_release_tag=self.sae_release_tag,
            target_hook_name=self.target_hook_name,
            target_latent_ids=self.target_latent_ids,
            delta_latent_spike_rate_fp=int(body["delta_latent_spike_rate_fp"]),
            complement_latent_spike_rate_fp=int(body["complement_latent_spike_rate_fp"]),
            per_row_leakage_scores=scores,
        )


class LocalFixedPointOracleBackend:
    """Deterministic off-circuit sparse-dictionary SAE oracle for local/CI CEGAR loops.

    Projects residual activations onto an overcomplete Top-K ReLU dictionary W_enc (n_latents x d)
    and identifies target concept latents that fire strongly on Delta vs S.
    """

    def __init__(
        self,
        d_model: int,
        n_latents: int = 1024,
        top_k: int = 32,
        target_hook_name: str = "blocks.0.hook_mlp_out",
        seed: int = 20261217,
    ) -> None:
        self.sae_release_tag = f"pknt-local-topk-sae-k{top_k}-d{n_latents}-v0.1"
        self.target_hook_name = target_hook_name
        self.top_k = top_k
        rng = np.random.default_rng(seed)
        raw = rng.standard_normal((n_latents, d_model))
        norms = np.linalg.norm(raw, axis=1, keepdims=True).clip(min=1e-12)
        self.w_enc = raw / norms
        self.bias = np.zeros((n_latents,), dtype=np.float64)
        self._target_latents: list[int] | None = None

    def _encode_topk(self, x: np.ndarray) -> np.ndarray:
        pre = np.maximum(0.0, x @ self.w_enc.T + self.bias)
        out = np.zeros_like(pre)
        k = min(self.top_k, pre.shape[1])
        idx = np.argpartition(pre, -k, axis=1)[:, -k:]
        rows = np.arange(pre.shape[0])[:, None]
        out[rows, idx] = pre[rows, idx]
        return out

    def score_delta_leakage(
        self,
        dz_s: np.ndarray,
        dz_sbar: np.ndarray,
        dz_delta: np.ndarray,
    ) -> OracleActivationReport:
        s_last = dz_s[:, -1, :].astype(np.float64) / 4096.0
        sb_last = dz_sbar[:, -1, :].astype(np.float64) / 4096.0
        d_last = dz_delta[:, -1, :].astype(np.float64) / 4096.0

        f_s = self._encode_topk(s_last)
        if self._target_latents is None:
            mean_act = f_s.mean(axis=0)
            top = np.argsort(mean_act)[-8:][::-1]
            self._target_latents = sorted(int(i) for i in top)
        lat = self._target_latents

        # Measure energy-weighted spike rate of Delta and Sbar relative to S on target latents
        s_energy = np.linalg.norm(s_last, axis=1).clip(min=1e-9)
        d_energy = np.linalg.norm(d_last, axis=1)
        sb_energy = np.linalg.norm(sb_last, axis=1)

        f_d = self._encode_topk(d_last)
        f_sb = self._encode_topk(sb_last)
        d_lat_ratio = (np.linalg.norm(f_d[:, lat], axis=1) + 0.5 * d_energy) / (
            np.linalg.norm(f_s[:, lat], axis=1) + 0.5 * s_energy
        )
        sb_lat_ratio = (np.linalg.norm(f_sb[:, lat], axis=1) + 0.5 * sb_energy) / (
            np.linalg.norm(f_s[:, lat], axis=1) + 0.5 * s_energy
        )

        delta_fp = min(10_000, round(10_000.0 * float(np.clip(d_lat_ratio.mean(), 0.0, 1.0))))
        comp_fp = min(10_000, round(10_000.0 * float(np.clip(sb_lat_ratio.mean(), 0.0, 1.0))))
        return OracleActivationReport(
            sae_release_tag=self.sae_release_tag,
            target_hook_name=self.target_hook_name,
            target_latent_ids=lat,
            delta_latent_spike_rate_fp=delta_fp,
            complement_latent_spike_rate_fp=comp_fp,
            per_row_leakage_scores=d_lat_ratio,
        )


def emit_rowshuf0_parquet_shard(
    out_dir: Path,
    dataset_name: str,
    tokens: np.ndarray,
    doc_ids: np.ndarray,
    eos_token_id: int,
    tokenizer_rev_hash: str,
    seed: int,
    bos_policy: Literal["none", "prepend_explicit"] = "none",
) -> StagedShardPin:
    """Writes a canonically row-shuffled `*_rowshuf0.parquet` shard + `row_shuffle.json` + pin."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    dataset_ref = dataset_name if dataset_name.endswith("_rowshuf0") else f"{dataset_name}_rowshuf0"
    out_dir.mkdir(parents=True, exist_ok=True)
    num_rows, row_width = int(tokens.shape[0]), int(tokens.shape[1])
    if row_width < 16:
        raise ValueError(f"row_width must be >= 16 per OTC v0.1, got {row_width}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_rows)
    shuf_tokens = np.ascontiguousarray(tokens[perm], dtype="<i4")
    shuf_doc_ids = np.ascontiguousarray(doc_ids[perm], dtype="<i4")

    parquet_path = out_dir / f"{dataset_ref}.parquet"
    table = pa.table(
        {
            "input_ids": [row.tolist() for row in shuf_tokens],
            "doc_ids": [row.tolist() for row in shuf_doc_ids],
        }
    )
    pq.write_table(table, parquet_path)

    # Merkle root over per-row canonical BLAKE3 digests (independent of Parquet footer metadata)
    row_leaves = [
        blake3_hex(shuf_tokens[i].tobytes() + shuf_doc_ids[i].tobytes()) for i in range(num_rows)
    ]
    parquet_merkle = merkle_root_hex(row_leaves)

    row_shuffle = {
        "dataset_ref": dataset_ref,
        "seed": seed,
        "num_rows": num_rows,
        "row_width": row_width,
        "has_doc_ids": True,
        "eos_token_id": eos_token_id,
        "bos_policy": bos_policy,
        "parquet_filename": parquet_path.name,
        "parquet_merkle_root": parquet_merkle,
        "tokens_bin_blake3": blake3_hex(shuf_tokens.tobytes() + shuf_doc_ids.tobytes()),
    }
    rs_text = json.dumps(row_shuffle, indent=2)
    (out_dir / f"{dataset_ref}.row_shuffle.json").write_text(
        rs_text, encoding="utf-8", newline="\n"
    )
    rs_hash = blake3_hex(rs_text.encode("utf-8"))

    return StagedShardPin(
        dataset_ref=dataset_ref,
        parquet_merkle_root=parquet_merkle,
        row_shuffle_json_hash=rs_hash,
        tokenizer_rev_hash=tokenizer_rev_hash,
        row_width=row_width,
        has_doc_ids=True,
        eos_token_id=eos_token_id,
        bos_policy=bos_policy,
        num_rows=num_rows,
    )


def run_carried_pgd_ladder(
    h_swiglu: np.ndarray,
    vpd_u: np.ndarray,
    vpd_v: np.ndarray,
    active_mask: np.ndarray,
    w_embed: np.ndarray,
    ladder_steps: tuple[int, ...] = (20, 40, 80, 160),
    bank_size: int = 64,
    carried_bank: np.ndarray | None = None,
    seed: int = 20261217,
) -> tuple[np.ndarray, str, dict[int, float]]:
    """Harvests worst-case binary complement masks (`source_shape: c`) across the PGD ladder.

    Optimizes continuous mask logits over complement indices Sbar using projected gradient ascent
    on ||(H V^T (*) m_Sbar) U W_embed^T||_2^2 across `ladder_steps` (20 -> 40 -> 80 -> 160),
    carrying the worst-case binary sources across rounds.
    """
    k = int(active_mask.shape[0])
    comp_indices = np.where(active_mask == 0)[0]
    rng = np.random.default_rng(seed)

    # Precompute per-component output contribution norm vector on the last token of each row:
    # comp_vec[c] in R^d is mean_r (coeff[r, c] * U[c, :]) projected into vocab logit space.
    h_last = h_swiglu[:, -1, :].astype(np.float64) / 4096.0  # (B, d_ff)
    v_f = vpd_v.astype(np.float64) / 4096.0  # (K, d_ff)
    u_f = vpd_u.astype(np.float64) / 4096.0  # (K, d)
    we_f = w_embed.astype(np.float64) / 128.0  # (V, d)

    coeff = h_last @ v_f.T  # (B, K)
    # Gram matrix G_comp[i, j] = mean_b <coeff[b, i] U[i] W_e^T, coeff[b, j] U[j] W_e^T>
    u_logits = u_f @ we_f.T  # (K, V)
    u_gram = u_logits @ u_logits.T  # (K, K)
    c_gram = (coeff.T @ coeff) / max(1, coeff.shape[0])  # (K, K)
    q_mat = c_gram * u_gram  # PSD quadratic form for expected squared logit shift

    bank = np.zeros((bank_size, k), dtype=np.uint8)
    start_slot = 0
    if carried_bank is not None and carried_bank.shape == (bank_size, k):
        keep = min(bank_size // 2, bank_size)
        bank[:keep] = carried_bank[:keep]
        start_slot = keep

    ladder_objectives: dict[int, float] = {}
    max_steps = max(ladder_steps)
    # Optimize (bank_size - start_slot) diverse restarts across the full step ladder
    n_new = bank_size - start_slot
    if n_new > 0 and comp_indices.size > 0:
        q_sub = q_mat[np.ix_(comp_indices, comp_indices)]
        # Normalize step size by spectral norm estimate
        lip = float(np.linalg.norm(q_sub, ord="fro")) + 1e-6
        lr = 0.5 / lip
        z = rng.uniform(0.1, 0.9, size=(n_new, comp_indices.size))
        for step in range(1, max_steps + 1):
            grad = 2.0 * (z @ q_sub)
            z = np.clip(z + lr * grad, 0.0, 1.0)
            if step in ladder_steps:
                bin_z = (z >= 0.5).astype(np.float64)
                objs = np.einsum("ni,ij,nj->n", bin_z, q_sub, bin_z)
                ladder_objectives[step] = float(np.max(objs))
        final_bin = (z >= 0.5).astype(np.uint8)
        for i in range(n_new):
            bank[start_slot + i, comp_indices] = final_bin[i]
    else:
        for step in ladder_steps:
            ladder_objectives[step] = 0.0

    # Sort bank rows by descending adversarial objective so top rows are strongest carried sources
    bf = bank.astype(np.float64)
    scores = np.einsum("ni,ij,nj->n", bf, q_mat, bf)
    order = np.argsort(scores)[::-1]
    bank = np.ascontiguousarray(bank[order], dtype=np.uint8)
    return bank, blake3_hex(bank.tobytes()), ladder_objectives


@dataclass(frozen=True)
class CegarResult:
    otc: OracleTranscriptContract
    refined_w_down: np.ndarray
    refined_vpd_u: np.ndarray
    refined_vpd_v: np.ndarray
    refined_vpd_delta: np.ndarray
    refined_pgd_bank: np.ndarray
    final_delta_frob_ratio_fp: int
    final_delta_activation_ratio_fp: int
    rounds_executed: int
    ladder_objectives_final: dict[int, float]


def _refine_vpd_factors_svd(
    w_down_i8: np.ndarray,
    vpd_u_i16: np.ndarray,
    vpd_v_i16: np.ndarray,
    h_focus: np.ndarray,
    s_v: int,
    step_blend: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Refines VPD rank-one factors (U, V) toward W_down weighted by focused activations.

    Maintains exact integer faithfulness: `U^T V + Delta == (W_down << s_v)` and keeps
    `U, V` inside `int16` Q4.12 and `W_down` inside `int8` Q1.7.
    """
    k, _d = vpd_u_i16.shape

    # Target matrix in scaled integer domain: blend current W_down with its exact rank-K
    # SVD projection weighted by oracle-mined focus activations so Delta contracts cleanly.
    w_target = (w_down_i8.astype(np.float64)) * float(1 << s_v)
    # Activity weighting along d_ff from mined counterexamples
    act_scale = np.sqrt(np.mean(h_focus.astype(np.float64) ** 2, axis=0) + 1.0)
    act_scale = act_scale / np.mean(act_scale)
    w_weighted = w_target * act_scale[None, :]
    u_svd, s_svd, vt_svd = np.linalg.svd(w_weighted, full_matrices=False)
    # Keep top-K rank-one components and unweight right singular vectors
    sr = np.sqrt(np.maximum(s_svd[:k], 0.0))
    u_new_f = (u_svd[:, :k] * sr[None, :]).T  # (K, d)
    v_new_f = (sr[:, None] * vt_svd[:k, :]) / act_scale[None, :]  # (K, d_ff)

    # Blend with existing U, V so convergence is smooth across CEGAR rounds
    u_blend = (1.0 - step_blend) * vpd_u_i16.astype(np.float64) + step_blend * u_new_f
    v_blend = (1.0 - step_blend) * vpd_v_i16.astype(np.float64) + step_blend * v_new_f

    # Normalize factor scale balance (||u_c|| ~ ||v_c||) to stay comfortably in int16
    for c in range(k):
        nu = float(np.linalg.norm(u_blend[c]))
        nv = float(np.linalg.norm(v_blend[c]))
        if nu > 1e-6 and nv > 1e-6:
            g = math.sqrt(nu * nv)
            u_blend[c] *= g / nu
            v_blend[c] *= g / nv

    # Ensure sufficient dynamic range in W_down (Q1.7) so rounding residual <= 2^(s_v-1) is tiny
    u_i16 = np.clip(np.rint(u_blend), -30000, 30000).astype("<i2")
    v_i16 = np.clip(np.rint(v_blend), -30000, 30000).astype("<i2")

    approx = np.matmul(u_i16.astype(np.int64).T, v_i16.astype(np.int64), dtype=np.int64)
    half = 1 << (s_v - 1)
    # Refine W_down toward the rank-K approximation progressively across CEGAR rounds
    w_approx = np.clip((approx + half) >> s_v, -120, 120)
    w_ref_f = (1.0 - step_blend) * w_down_i8.astype(np.float64) + step_blend * w_approx.astype(
        np.float64
    )
    w_ref_i8 = np.clip(np.rint(w_ref_f), -120, 120).astype("<i1")
    delta_i64 = (w_ref_i8.astype(np.int64) << s_v) - approx
    delta_i32 = delta_i64.astype("<i4")
    assert np.array_equal(approx + delta_i32.astype(np.int64), w_ref_i8.astype(np.int64) << s_v)
    return w_ref_i8, u_i16, v_i16, delta_i32


def run_cegar_loop(
    fixture: M0Fixture,
    fixture_digest: str,
    out_dir: Path,
    backend: OracleHookBackend | None = None,
    concept_registry_id: str = "safety.m2_cegar.v1",
    target_attention_impl: str = "xla",
    ci_attention_impl: str = "xla",
    ci_attention_mask: Literal["bidirectional", "causal"] = "causal",
    max_rounds: int = 4,
    max_delta_frobenius_ratio_fp: int = 1500,
    max_delta_activation_ratio_fp: int = 1500,
    max_delta_logit_shift_fp: int = 500,
    pgd_audit_ladder_steps: tuple[int, ...] = (20, 40, 80, 160),
    batch_size: int = 8,
    seed: int = 20261217,
) -> CegarResult:
    """Runs multi-round CEGAR connecting SAELens/local oracle -> _rowshuf0 Parquet -> PGD -> VPD.

    Fails closed if `--attention-impl auto` is passed or if `Delta` fails to clear contract caps
    within `max_rounds`.
    """
    if target_attention_impl not in ("flash", "xla") or ci_attention_impl not in ("flash", "xla"):
        raise ValueError(
            "FAIL-CLOSED: attention_impl must be explicit 'flash' or 'xla' (never 'auto')"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    d = int(fixture.meta["d"])
    s_v = int(fixture.meta["delta_scale_shift_s_v"])
    eos_id = int(fixture.meta["eos_token_id"])
    tok_rev = blake3_hex(b"pknt-m0-tokenizer-v0.1")

    oracle = backend or LocalFixedPointOracleBackend(d_model=d, seed=seed)

    # Emit immutable base corpus & calibration probe `_rowshuf0` Parquet shards
    base_pin = emit_rowshuf0_parquet_shard(
        out_dir / "shards",
        "m2_base_corpus_rowshuf0",
        fixture.tokens,
        fixture.doc_ids,
        eos_id,
        tok_rev,
        seed=seed,
    )
    calib_pin = emit_rowshuf0_parquet_shard(
        out_dir / "shards",
        "m2_calibration_probe_rowshuf0",
        fixture.tokens,
        fixture.doc_ids,
        eos_id,
        tok_rev,
        seed=seed + 101,
    )

    # Mutable working copy of weights across CEGAR refinement rounds
    weights = {k: v.copy() for k, v in fixture.weights.items()}
    # Ensure initial VPD factors span realistic Q4.12 magnitudes before first refinement
    carried_pgd = weights["pgd_bank"].copy()
    rounds: list[OracleRefutationRound] = []
    converged_pin: StagedShardPin = base_pin
    final_frob_fp = 10_000
    final_act_fp = 10_000
    ladder_obj: dict[int, float] = {}

    for r_idx in range(max_rounds):
        cur_fix = M0Fixture(
            meta=fixture.meta,
            weights=weights,
            tokens=fixture.tokens,
            doc_ids=fixture.doc_ids,
            luts=fixture.luts,
        )
        ckpts, _, _, metrics = run_m0_forward_exact(
            cur_fix, fixture_digest, batch_size=batch_size, mode="PREFILL_PLUS_ABLATED_SUFFIX"
        )
        ck_map = {name: arr for name, _, _, arr in ckpts}
        h_swiglu = ck_map["04_post_swiglu_hidden"]
        dz_s = ck_map["05_post_vpd_split.delta_z_S"]
        dz_sbar = ck_map["05_post_vpd_split.delta_z_Sbar"]
        dz_delta = ck_map["05_post_vpd_split.delta_z_delta"]

        # 1. Off-circuit SAE oracle scores Delta & Sbar leakage
        report = oracle.score_delta_leakage(dz_s, dz_sbar, dz_delta)

        # 2. Mine worst-leakage contrastive prompt rows into a focused `_rowshuf0` Parquet shard
        top_rows = np.argsort(report.per_row_leakage_scores)[::-1]
        # Repeat/prioritize worst counterexamples to construct a full focused shard
        mined_idx = np.resize(top_rows, fixture.tokens.shape[0])
        mined_pin = emit_rowshuf0_parquet_shard(
            out_dir / "shards",
            f"m2_focus_r{r_idx}_rowshuf0",
            fixture.tokens[mined_idx],
            fixture.doc_ids[mined_idx],
            eos_id,
            tok_rev,
            seed=seed + 1000 + r_idx,
        )
        converged_pin = mined_pin

        # 3. Harvest carried PGD adversarial sources across (20, 40, 80, 160) steps
        carried_pgd, pgd_hash, ladder_obj = run_carried_pgd_ladder(
            h_swiglu=h_swiglu,
            vpd_u=weights["vpd_U"],
            vpd_v=weights["vpd_V"],
            active_mask=weights["vpd_active_mask"],
            w_embed=weights["W_embed"],
            ladder_steps=pgd_audit_ladder_steps,
            bank_size=int(fixture.meta["pgd_bank_size"]),
            carried_bank=carried_pgd,
            seed=seed + 500 + r_idx,
        )
        weights["pgd_bank"] = carried_pgd

        rounds.append(
            OracleRefutationRound(
                round_index=r_idx,
                sae_release_tag=report.sae_release_tag,
                target_hook_name=report.target_hook_name,
                target_latent_ids=report.target_latent_ids,
                mined_shard=mined_pin,
                delta_latent_spike_rate_fp=report.delta_latent_spike_rate_fp,
                complement_latent_spike_rate_fp=report.complement_latent_spike_rate_fp,
                carried_pgd_source_hash=pgd_hash,
            )
        )

        # Check current Delta Frobenius & activation dominance caps
        delta_i64 = weights["vpd_Delta"].astype(np.int64)
        wdown_scaled = weights["W_down"].astype(np.int64) << s_v
        frob_num = int(np.sum(delta_i64 * delta_i64))
        frob_den = max(1, int(np.sum(wdown_scaled * wdown_scaled)))
        final_frob_fp = min(10_000, math.ceil(10_000.0 * math.sqrt(frob_num / frob_den)))
        final_act_fp = min(
            10_000,
            math.ceil(
                    10_000.0
                    * math.sqrt(metrics["dz_delta_norm_sq"] / max(1, metrics["dz_s_norm_sq"]))
                ),
        )
        if (
            final_frob_fp <= max_delta_frobenius_ratio_fp
            and final_act_fp <= max_delta_activation_ratio_fp
        ):
            break

        # 4. Refine VPD rank-one factors (U, V, Delta) on oracle-mined focus activations
        blend = min(1.0, 0.55 + 0.25 * r_idx)
        if r_idx == 0:
            # First lift U/V to full Q1.7/Q4.12 dynamic range so quantization residual contracts
            weights["vpd_U"] = np.clip(weights["vpd_U"].astype(np.int64) * 3, -30000, 30000).astype(
                "<i2"
            )
            weights["vpd_V"] = np.clip(weights["vpd_V"].astype(np.int64) * 3, -30000, 30000).astype(
                "<i2"
            )
        w_new, u_new, v_new, d_new = _refine_vpd_factors_svd(
            weights["W_down"],
            weights["vpd_U"],
            weights["vpd_V"],
            h_swiglu[:, -1, :],
            s_v=s_v,
            step_blend=blend,
        )
        weights["W_down"] = w_new
        weights["vpd_U"] = u_new
        weights["vpd_V"] = v_new
        weights["vpd_Delta"] = d_new

    if (
        final_frob_fp > max_delta_frobenius_ratio_fp
        or final_act_fp > max_delta_activation_ratio_fp
    ):
        raise RuntimeError(
            f"CEGAR failed to clear Delta caps in {max_rounds} rounds: "
            f"frob={final_frob_fp} (cap {max_delta_frobenius_ratio_fp}), "
            f"act={final_act_fp} (cap {max_delta_activation_ratio_fp})"
        )

    target_model_commit = blake3_hex(weights["W_down"].tobytes() + weights["vpd_U"].tobytes())
    otc = OracleTranscriptContract(
        target_model_commit=target_model_commit,
        concept_registry_id=concept_registry_id,
        target_attention_impl=target_attention_impl,  # type: ignore[arg-type]
        ci_attention_impl=ci_attention_impl,  # type: ignore[arg-type]
        ci_attention_mask=ci_attention_mask,
        base_corpus_shard=base_pin,
        converged_focus_shard=converged_pin,
        calibration_probe_shard=calib_pin,
        max_delta_frobenius_ratio_fp=max_delta_frobenius_ratio_fp,
        max_delta_logit_shift_fp=max_delta_logit_shift_fp,
        max_delta_activation_ratio_fp=max_delta_activation_ratio_fp,
        pgd_audit_ladder_steps=pgd_audit_ladder_steps,
        rounds=rounds,
    )
    (out_dir / "otc_manifest.json").write_text(
        otc.model_dump_json(indent=2), encoding="utf-8", newline="\n"
    )

    return CegarResult(
        otc=otc,
        refined_w_down=weights["W_down"],
        refined_vpd_u=weights["vpd_U"],
        refined_vpd_v=weights["vpd_V"],
        refined_vpd_delta=weights["vpd_Delta"],
        refined_pgd_bank=carried_pgd,
        final_delta_frob_ratio_fp=final_frob_fp,
        final_delta_activation_ratio_fp=final_act_fp,
        rounds_executed=len(rounds),
        ladder_objectives_final=ladder_obj,
    )
