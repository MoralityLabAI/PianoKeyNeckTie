"""Exact ZK-OpSpec M0 single-layer SwiGLU + VPD + Delta + Platonic Bridge execution engine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from pknt.opspec.hashing import blake3_hex, merkle_root_hex, new_blake3
from pknt.opspec.luts import LutBundle, load_lut_bundle

GOLDILOCKS_P: int = (1 << 64) - (1 << 32) + 1
MAX_ABS_ACCUMULATOR: int = 1 << 50
RATIO_FP_SCALE: int = 10_000

RunMode = Literal[
    "PREFILL_ONLY",
    "DECODE_KV_STEP",
    "PREFILL_PLUS_ABLATED_SUFFIX",
    "FULL_ABLATED_REFERENCE",
]

DTYPE_MAP = {
    "i8": np.dtype("<i1"),
    "u8": np.dtype("<u1"),
    "i16": np.dtype("<i2"),
    "i32": np.dtype("<i4"),
    "i64": np.dtype("<i8"),
}


def check_headroom(arr: np.ndarray, label: str = "") -> None:
    if arr.size > 0:
        max_abs = int(np.max(np.abs(arr)))
        if max_abs > MAX_ABS_ACCUMULATOR:
            raise OverflowError(
                f"Accumulator headroom violated at {label}: {max_abs} > {MAX_ABS_ACCUMULATOR}"
            )


def rescale_euclid_i64(y_acc: np.ndarray, shift_s: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact ZK-OpSpec Euclidean half-up truncation matching Rust `rescale_euclid_checked`.

    Satisfies: y_acc + 2^(s-1) == (y_out << s) + r, with 0 <= r < 2^s.
    """
    if shift_s <= 0 or shift_s >= 32:
        raise ValueError(f"shift_s out of range (1..31): {shift_s}")
    arr = np.asarray(y_acc, dtype=np.int64)
    check_headroom(arr, f"rescale_s{shift_s}")
    half = np.int64(1 << (shift_s - 1))
    biased = arr + half
    y_out = np.right_shift(biased, np.int64(shift_s))
    rem = biased - np.left_shift(y_out, np.int64(shift_s))
    return y_out, rem


def clamp_i16(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, -32768, 32767).astype(np.int64)


def verify_nullspace_bound(
    dz_s_norm_sq: int,
    projected_q_norm_sq: int,
    max_nullspace_ratio_fp: int,
    orthogonality_error_fp: int,
) -> bool:
    if max_nullspace_ratio_fp > RATIO_FP_SCALE or orthogonality_error_fp >= RATIO_FP_SCALE:
        return False
    lhs_coeff = RATIO_FP_SCALE * RATIO_FP_SCALE - max_nullspace_ratio_fp * max_nullspace_ratio_fp
    rhs_coeff = (RATIO_FP_SCALE - orthogonality_error_fp) * RATIO_FP_SCALE
    return lhs_coeff * dz_s_norm_sq <= rhs_coeff * projected_q_norm_sq


def verify_delta_activation_cap(
    dz_delta_norm_sq: int,
    dz_s_norm_sq: int,
    max_delta_activation_ratio_fp: int,
) -> bool:
    if max_delta_activation_ratio_fp > RATIO_FP_SCALE:
        return False
    lhs = (RATIO_FP_SCALE * RATIO_FP_SCALE) * dz_delta_norm_sq
    rhs = (max_delta_activation_ratio_fp * max_delta_activation_ratio_fp) * dz_s_norm_sq
    return lhs <= rhs


@dataclass(frozen=True)
class M0Fixture:
    meta: dict
    weights: dict[str, np.ndarray]
    tokens: np.ndarray
    doc_ids: np.ndarray
    luts: LutBundle


def load_m0_fixture(fixture_dir: Path) -> M0Fixture:
    meta = json.loads((fixture_dir / "m0_fixture.json").read_text(encoding="utf-8"))
    luts = load_lut_bundle(fixture_dir / meta["lut_bundle_filename"])
    if luts.digest != meta["lut_bundle_blake3"]:
        raise ValueError(f"LUT digest mismatch: {luts.digest} != {meta['lut_bundle_blake3']}")

    w_raw = (fixture_dir / meta["weights_bin_filename"]).read_bytes()
    weights: dict[str, np.ndarray] = {}
    for entry in meta["weight_tensors"]:
        chunk = w_raw[entry["byte_offset"] : entry["byte_offset"] + entry["byte_len"]]
        digest = blake3_hex(chunk)
        if digest != entry["blake3"]:
            raise ValueError(f"Weight tensor {entry['name']} corrupted: {digest} != {entry['blake3']}")
        arr = np.frombuffer(chunk, dtype=DTYPE_MAP[entry["dtype"]]).reshape(entry["shape"]).copy()
        weights[entry["name"]] = arr

    t_raw = (fixture_dir / meta["tokens_bin_filename"]).read_bytes()
    tok_map: dict[str, np.ndarray] = {}
    for entry in meta["token_tensors"]:
        chunk = t_raw[entry["byte_offset"] : entry["byte_offset"] + entry["byte_len"]]
        digest = blake3_hex(chunk)
        if digest != entry["blake3"]:
            raise ValueError(f"Token tensor {entry['name']} corrupted: {digest} != {entry['blake3']}")
        tok_map[entry["name"]] = (
            np.frombuffer(chunk, dtype=DTYPE_MAP[entry["dtype"]]).reshape(entry["shape"]).copy()
        )

    return M0Fixture(
        meta=meta,
        weights=weights,
        tokens=tok_map["tokens"],
        doc_ids=tok_map["doc_ids"],
        luts=luts,
    )


def rmsnorm_q4_12(x: np.ndarray, inv_sqrt_lut: np.ndarray) -> np.ndarray:
    """Exact Q4.12 RMSNorm over last dim d=256 (shift 8 + 12 = 20)."""
    x64 = x.astype(np.int64)
    d = x64.shape[-1]
    assert d == 256, "M0 RMSNorm pins d=256 (log2(d)=8)"
    sum_sq = np.sum(x64 * x64, axis=-1, keepdims=True, dtype=np.int64)
    mean_sq, _ = rescale_euclid_i64(sum_sq, 20)
    idx = np.clip(mean_sq, 0, 65535).astype(np.uint16)
    inv_rms = inv_sqrt_lut[idx].astype(np.int64)
    scaled, _ = rescale_euclid_i64(x64 * inv_rms, 12)
    return clamp_i16(scaled)


def attention_step_q4_12(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    doc_ids: np.ndarray,
    softmax_lut: np.ndarray,
    n_heads: int,
    d_head: int,
    window_size: int,
) -> np.ndarray:
    """Causal + strict sliding-window (t - s < window_size) + doc_id attention."""
    B, T, d = q.shape
    assert d == n_heads * d_head and d_head == 64
    qh = q.reshape(B, T, n_heads, d_head).astype(np.int64)
    kh = k.reshape(B, T, n_heads, d_head).astype(np.int64)
    vh = v.reshape(B, T, n_heads, d_head).astype(np.int64)
    ctx = np.zeros((B, T, n_heads, d_head), dtype=np.int64)

    for b in range(B):
        for t in range(T):
            doc_t = int(doc_ids[b, t])
            s_start = max(0, t - window_size + 1)
            valid_s = [s for s in range(s_start, t + 1) if int(doc_ids[b, s]) == doc_t]
            for h in range(n_heads):
                scores = []
                q_vec = qh[b, t, h]
                for s in valid_s:
                    dot = int(np.dot(q_vec, kh[b, s, h]))
                    sc = int((dot + (1 << 14)) >> 15)
                    scores.append(sc)
                max_sc = max(scores)
                weights_raw = []
                denom = 0
                for sc in scores:
                    delta = max_sc - sc
                    idx = delta if delta < 65535 else 65535
                    w_val = int(softmax_lut[idx])
                    weights_raw.append(w_val)
                    denom += w_val
                assert denom > 0
                half_d = denom >> 1
                num = np.zeros(d_head, dtype=np.int64)
                for w_val, s in zip(weights_raw, valid_s):
                    num += w_val * vh[b, s, h]
                check_headroom(num, "attn_ctx_num")
                out_vec = (num + half_d) // denom
                ctx[b, t, h] = np.clip(out_vec, -32768, 32767)

    return ctx.reshape(B, T, d)


def derive_pgd_row_index(
    fixture_digest: str,
    tokens_slice: np.ndarray,
    active_mask: np.ndarray,
    pgd_bank_size: int,
) -> tuple[str, int]:
    """Deterministic Fiat-Shamir challenge seed selecting carried PGD row index."""
    h = new_blake3(b"pknt-pgd-challenge-v0.1\0")
    h.update(fixture_digest.encode("utf-8"))
    h.update(tokens_slice.astype("<i4").tobytes())
    h.update(active_mask.astype("<u1").tobytes())
    raw = h.digest()
    seed_hex = "0x" + raw.hex()
    row_idx = int.from_bytes(raw[:8], "little") % pgd_bank_size
    return seed_hex, row_idx


def run_m0_forward_exact(
    fixture: M0Fixture,
    fixture_digest: str,
    batch_size: int,
    mode: RunMode,
    use_torch_linear: bool = False,
) -> tuple[list[tuple[str, int, int, np.ndarray]], str, str, dict]:
    """Runs the M0 block and returns (checkpoints, transcript_digest, trace_root, metrics)."""
    cfg = fixture.meta
    n_heads = int(cfg["n_heads"])
    d_head = int(cfg["d_head"])
    window_size = int(cfg["window_size"])
    s_v = int(cfg["delta_scale_shift_s_v"])
    hook_layer = int(cfg["hook_layer"])

    tokens = fixture.tokens[:batch_size]
    doc_ids = fixture.doc_ids[:batch_size]
    w = fixture.weights
    luts = fixture.luts

    def matmul_i64(a: np.ndarray, b_t: np.ndarray) -> np.ndarray:
        if use_torch_linear:
            import torch
            ta = torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64))
            tb = torch.from_numpy(np.ascontiguousarray(b_t, dtype=np.int64))
            return torch.matmul(ta, tb).numpy()
        return np.matmul(a.astype(np.int64), b_t.astype(np.int64), dtype=np.int64)

    def proj_q4_12(x: np.ndarray, weight_i8: np.ndarray, shift_s: int = 7) -> np.ndarray:
        acc = matmul_i64(x.astype(np.int64), weight_i8.astype(np.int64).T)
        out, _ = rescale_euclid_i64(acc, shift_s)
        return clamp_i16(out)

    x = (w["W_embed"][tokens].astype(np.int64)) << 5
    x_norm_attn = rmsnorm_q4_12(x, luts.rmsnorm_inv_sqrt_q4_12)

    q = proj_q4_12(x_norm_attn, w["W_q"], 7)
    k = proj_q4_12(x_norm_attn, w["W_k"], 7)
    v = proj_q4_12(x_norm_attn, w["W_v"], 7)

    if mode == "DECODE_KV_STEP":
        T = tokens.shape[1]
        assert T >= 2
        ctx_prefix = attention_step_q4_12(
            q[:, : T - 1, :], k[:, : T - 1, :], v[:, : T - 1, :],
            doc_ids[:, : T - 1], luts.softmax_exp_q4_12, n_heads, d_head, window_size,
        )
        ctx_last = attention_step_q4_12(
            q, k, v, doc_ids, luts.softmax_exp_q4_12, n_heads, d_head, window_size,
        )[:, T - 1 : T, :]
        ctx = np.concatenate([ctx_prefix, ctx_last], axis=1)
    else:
        ctx = attention_step_q4_12(
            q, k, v, doc_ids, luts.softmax_exp_q4_12, n_heads, d_head, window_size,
        )

    attn_out = proj_q4_12(ctx, w["W_o"], 7)
    h_mid = clamp_i16(x + attn_out)
    x_norm_mlp = rmsnorm_q4_12(h_mid, luts.rmsnorm_inv_sqrt_q4_12)

    gate = proj_q4_12(x_norm_mlp, w["W_gate"], 7)
    up = proj_q4_12(x_norm_mlp, w["W_up"], 7)
    silu_idx = gate.astype(np.int16).view(np.uint16)
    silu_gate = luts.silu_q4_12[silu_idx].astype(np.int64)
    h_swiglu_raw, _ = rescale_euclid_i64(silu_gate * up, 12)
    h_swiglu = clamp_i16(h_swiglu_raw)

    U = w["vpd_U"].astype(np.int64)
    V = w["vpd_V"].astype(np.int64)
    Delta = w["vpd_Delta"].astype(np.int64)
    active_mask = w["vpd_active_mask"].astype(np.int64)
    comp_mask = 1 - active_mask

    coeff = matmul_i64(h_swiglu, V.T)
    check_headroom(coeff, "vpd_coeff")
    acc_S = matmul_i64(coeff * active_mask, U)
    acc_Sbar = matmul_i64(coeff * comp_mask, U)
    acc_delta = matmul_i64(h_swiglu, Delta.T)

    shift_vpd = 7 + s_v
    dz_S, _ = rescale_euclid_i64(acc_S, shift_vpd)
    dz_Sbar, _ = rescale_euclid_i64(acc_Sbar, shift_vpd)
    dz_delta, _ = rescale_euclid_i64(acc_delta, shift_vpd)

    mlp_out_base = proj_q4_12(h_swiglu, w["W_down"], 7)
    z_base = clamp_i16(h_mid + mlp_out_base)
    logits_base = matmul_i64(z_base, w["W_embed"].astype(np.int64).T)
    check_headroom(logits_base, "logits_base")

    # Per-row Fiat-Shamir PGD challenge ensures strict BW0-B1 batch-size invariance
    pgd_bank_size = int(cfg["pgd_bank_size"])
    row_seeds: list[str] = []
    row_indices: list[int] = []
    m_eff_rows = np.zeros((batch_size, active_mask.shape[0]), dtype=np.int64)
    for b in range(batch_size):
        s_hex, r_idx = derive_pgd_row_index(
            fixture_digest, tokens[b], w["vpd_active_mask"], pgd_bank_size
        )
        row_seeds.append(s_hex)
        row_indices.append(r_idx)
        pgd_vec = w["pgd_bank"][r_idx].astype(np.int64)
        m_eff_rows[b] = active_mask + pgd_vec * comp_mask
    seed_hex = row_seeds[0]
    pgd_row_idx = row_indices[0]
    acc_abl = matmul_i64(coeff * m_eff_rows[:, None, :], U)
    mlp_out_abl_raw, _ = rescale_euclid_i64(acc_abl, shift_vpd)
    mlp_out_abl = clamp_i16(mlp_out_abl_raw)
    z_abl = clamp_i16(h_mid + mlp_out_abl)
    logits_abl = matmul_i64(z_abl, w["W_embed"].astype(np.int64).T)
    check_headroom(logits_abl, "logits_abl")

    dz_s_last = dz_S[:, -1, :]
    P_k = w["bridge_P_k"].astype(np.int64)
    R = w["bridge_R"].astype(np.int64)
    mu_A = w["bridge_mu_A"].astype(np.int64)
    M_A = w["bridge_M_A"].astype(np.int64)

    q_proj, _ = rescale_euclid_i64(matmul_i64(dz_s_last, P_k.T), 16)
    u_pub_fused, _ = rescale_euclid_i64(matmul_i64(dz_s_last - mu_A, M_A.T), 16)
    q_centered, _ = rescale_euclid_i64(matmul_i64(dz_s_last - mu_A, P_k.T), 16)
    u_pub_seq, _ = rescale_euclid_i64(matmul_i64(q_centered, R.T), 16)

    checkpoints: list[tuple[str, int, int, np.ndarray]] = [
        ("01_post_rmsnorm_attn", hook_layer, 0, x_norm_attn),
        ("02_post_attn_out", hook_layer, 0, attn_out),
        ("03_post_rmsnorm_mlp", hook_layer, 0, x_norm_mlp),
        ("04_post_swiglu_hidden", hook_layer, 0, h_swiglu),
        ("05_post_vpd_split.delta_z_S", hook_layer, 0, dz_S),
        ("05_post_vpd_split.delta_z_Sbar", hook_layer, 0, dz_Sbar),
        ("05_post_vpd_split.delta_z_delta", hook_layer, 0, dz_delta),
        ("06_post_mlp_residual", hook_layer, 0, z_base),
        ("07_final_logits", hook_layer, 0, logits_base),
    ]
    if mode in ("PREFILL_PLUS_ABLATED_SUFFIX", "FULL_ABLATED_REFERENCE"):
        checkpoints.extend(
            [
                ("06_post_mlp_residual.ablated", hook_layer, 0, z_abl),
                ("07_final_logits.ablated", hook_layer, 0, logits_abl),
                ("08_platonic_bridge.q_proj", hook_layer, 0, q_proj),
                ("08_platonic_bridge.u_pub_fused", hook_layer, 0, u_pub_fused),
            ]
        )

    th = new_blake3(b"pknt-transcript-v0.1\0")
    th.update(fixture_digest.encode("utf-8"))
    th.update(luts.digest.encode("utf-8"))
    th.update(f"{batch_size}:{tokens.shape[1]}:{mode}".encode("utf-8"))
    leaf_digests: list[str] = []
    for tap_id, layer_idx, rec_step, arr in checkpoints:
        raw_bytes = np.ascontiguousarray(arr, dtype="<i8").tobytes()
        d_hex = blake3_hex(raw_bytes)
        leaf_digests.append(d_hex)
        th.update(f"{tap_id}:{layer_idx}:{rec_step}:{d_hex}".encode("utf-8"))
    transcript_digest = "0x" + th.hexdigest()
    trace_root = merkle_root_hex(leaf_digests)

    dz_s_norm_sq = int(np.sum(dz_s_last * dz_s_last))
    q_norm_sq = int(np.sum(q_proj * q_proj))
    dz_delta_last = dz_delta[:, -1, :]
    dz_delta_norm_sq = int(np.sum(dz_delta_last * dz_delta_last))

    metrics = {
        "ablation_challenge_seed": seed_hex,
        "pgd_row_idx": pgd_row_idx,
        "forced_delta_source_zero": True,
        "max_ablation_logit_diff": int(np.max(np.abs(logits_base - logits_abl))),
        "dz_s_norm_sq": dz_s_norm_sq,
        "q_norm_sq": q_norm_sq,
        "dz_delta_norm_sq": dz_delta_norm_sq,
        "u_pub_seq_max_diff": int(np.max(np.abs(u_pub_fused - u_pub_seq))),
    }
    return checkpoints, transcript_digest, trace_root, metrics


def emit_bw0_trace(
    out_dir: Path,
    lane_id: str,
    fixture_digest: str,
    opspec_lut_digest: str,
    batch_size: int,
    seq_len: int,
    hook_layer: int,
    mode: RunMode,
    checkpoints: list[tuple[str, int, int, np.ndarray]],
    transcript_digest: str,
    trace_checkpoint_root: str,
) -> Path:
    """Writes canonical `trace.bin` (packed int64_le) + `trace.meta.json` (`bw0_trace/0.1`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    blob_path = out_dir / "trace.bin"
    records: list[dict] = []
    offset = 0
    with blob_path.open("wb") as fh:
        for tap_id, layer_idx, rec_step, arr in checkpoints:
            a64 = np.ascontiguousarray(arr, dtype="<i8")
            max_abs = int(np.max(np.abs(a64))) if a64.size > 0 else 0
            if max_abs > MAX_ABS_ACCUMULATOR:
                raise OverflowError(f"Headroom violated emitting {tap_id}: {max_abs}")
            raw = a64.tobytes()
            fh.write(raw)
            records.append(
                {
                    "tap_id": tap_id,
                    "layer_idx": layer_idx,
                    "recurrence_step": rec_step,
                    "dtype": "int64_le",
                    "shape": [int(s) for s in a64.shape],
                    "max_abs_val": max_abs,
                    "blake3": blake3_hex(raw),
                    "blob_offset": offset,
                    "blob_len": len(raw),
                }
            )
            offset += len(raw)

    meta = {
        "schema_version": "bw0_trace/0.1",
        "lane_id": lane_id,
        "fixture_digest": fixture_digest,
        "opspec_lut_digest": opspec_lut_digest,
        "shape_profile": {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "hook_layer": hook_layer,
            "recurrence_steps": 1,
            "mode": mode,
        },
        "checkpoints": records,
        "transcript_digest": transcript_digest,
        "trace_checkpoint_root": trace_checkpoint_root,
    }
    meta_path = out_dir / "trace.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path
