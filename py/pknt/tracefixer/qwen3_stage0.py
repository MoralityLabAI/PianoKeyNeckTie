"""Stage 0 feasibility runner for a local checkpoint inside a vramorama allocation.

The runner consumes private caches authenticated by the published receipts.
It prints aggregate measurements only. The v0.2 master PGD row is a feasibility
control, not the Fiat-Shamir row for a future v0.3 circuit.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from pknt.tracefixer.factored_patch import factor_patch, measure
from pknt.tracefixer.qwen3_suffix_fp import Layer, Linear, Prefix, Q, kv_budget, q12, suffix

SUITE = Path(__file__).resolve().parents[3] / "artifacts" / "bitagent_tracefixer_zk_suite"
MASTER = "bitagent_all_12_families_master"


def cached_inputs(run, suite=SUITE):
    def receipt(name):
        return json.loads((suite / "receipts" / (name + "_receipt.json")).read_text())

    repair = receipt("07_causal_sham")["artifacts_sha256"]
    expected = {
        name: repair[name] for name in ("h_final_fixed.npy", "layer_24_bitagent_repair.npz")
    }
    expected["lm_head_auth.npz"] = receipt("02_rollout")["artifacts_sha256"]["lm_head_auth.npz"]
    expected["layer_24_bitagent_vpd.npz"] = receipt("05_vpd")["vpd_decomp_sha256"]
    expected["bitagent_12families_rowshuf0.parquet"] = receipt("01_corpus")[
        "rowshuf0_parquet_sha256"
    ]
    missing = [f for f in expected if not (run / f).is_file()]
    if missing:
        raise FileNotFoundError(f"missing private inputs: {missing}")
    for f, digest in expected.items():
        sha = hashlib.sha256()
        with (run / f).open("rb") as src:
            for block in iter(lambda: src.read(1 << 20), b""):
                sha.update(block)
        if sha.hexdigest() != digest:
            raise ValueError(f"wrong {f} digest")
    return expected


def _numpy(t):
    return t.detach().float().cpu().numpy()


def quantized_layers(core, events):
    def norm(m):
        return q12(_numpy(m.weight), events, "gamma")

    def linear(m):
        if m.bias is not None:
            raise ValueError("expected bias-free projection")
        return Linear.quantize(_numpy(m.weight))

    layers = []
    for block in core.layers[-3:]:
        a, mlp = block.self_attn, block.mlp
        layers.append(
            Layer(
                norm(block.input_layernorm),
                norm(block.post_attention_layernorm),
                norm(a.q_norm),
                norm(a.k_norm),
                linear(a.q_proj),
                linear(a.k_proj),
                linear(a.v_proj),
                linear(a.o_proj),
                linear(mlp.gate_proj),
                linear(mlp.up_proj),
                linear(mlp.down_proj),
            )
        )
    return layers, norm(core.norm)


def capture(core, ids, events):
    """One unpadded prompt. Consume the post-RoPE K and raw V from the native cache."""
    import torch

    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
        raise ValueError("one unpadded sequence required")
    cut = len(core.layers) - 4
    if cut < 0:
        raise ValueError("need four layers")
    taps = {}

    def save_input(name):
        def hook(module, args):
            taps[name] = _numpy(args[0][0, -1]).copy()

        return hook

    def rope(module, args, output):
        taps["rope"] = tuple(q12(_numpy(x[0, -1]), events, "rope_table") for x in output)

    layer = core.layers[cut]
    hooks = [
        layer.post_attention_layernorm.register_forward_pre_hook(save_input("mid")),
        layer.mlp.down_proj.register_forward_pre_hook(save_input("h")),
        core.rotary_emb.register_forward_hook(rope),
    ]
    try:
        with torch.inference_mode():
            output = core(input_ids=ids, use_cache=True, return_dict=True)
        position = ids.shape[1] - 1
        prefixes = []
        for i in range(cut + 1, cut + 4):
            k, v = output.past_key_values[i]
            if k.shape[-2] != position + 1 or v.shape != k.shape:
                raise ValueError("not full attention")
            prefixes.append(
                Prefix(
                    q12(_numpy(k[0, :, :-1]), events, "prefix_k"),
                    q12(_numpy(v[0, :, :-1]), events, "prefix_v"),
                    position,
                    *taps["rope"],
                )
            )
        return taps["mid"], taps["h"], prefixes, _numpy(output.last_hidden_state[0, -1])
    finally:
        for hook in hooks:
            hook.remove()


def decision_paths(patch, h, active, pgd):
    peak = np.abs(h).max()
    hs = 1024.0 if peak * 1024 <= 32000 else 20000.0 / peak
    hq = np.floor(h * hs + 0.5).astype(np.int16)
    base, selected, residual, abl = patch.paths(hq, active, pgd)
    scale = hs * patch.scale * (1 << patch.s_v)
    return base / scale, abl / (scale * Q), measure(patch, selected, residual)


def run(run_dir, checkpoint, max_error):
    cached_inputs(run_dir)
    import pyarrow.parquet as pq
    import torch
    from transformers import Qwen3ForCausalLM

    if not torch.cuda.is_available() or not checkpoint.is_dir():
        raise RuntimeError("requires a local Qwen3 checkpoint on a scheduled CUDA worker")
    if not np.isfinite(max_error) or max_error <= 0:
        raise ValueError("declare the positive margin-error tolerance before measuring")
    parquet = pq.read_table(run_dir / "bitagent_12families_rowshuf0.parquet").sort_by("row_idx")
    tokens = parquet["token_ids"].to_pylist()
    signs = np.asarray(parquet["expected_sign"])
    if parquet["row_idx"].to_pylist() != list(range(864)) or Counter(signs) != {1: 432, -1: 432}:
        raise ValueError("incomplete corpus")
    with (
        np.load(run_dir / "layer_24_bitagent_repair.npz") as rep,
        np.load(run_dir / "layer_24_bitagent_vpd.npz") as vpd,
    ):
        if rep["alpha_fix"].item() != 80.0:
            raise ValueError("unexpected rank-one coefficient")
        original, fixed = rep["w_down_orig"], rep["w_down_fixed"]
        patch = factor_patch(original, vpd["U"], vpd["V"], rep["u_fix"], rep["v_fix"])
        active = vpd["active_circuit_S"]
        row = json.loads((SUITE / "flows" / MASTER / "bitagent_flow_claim_card.json").read_text())[
            "pgd_row_idx"
        ]
        pgd = np.clip(
            np.floor(vpd["pgd_bank"][row].astype(np.float64) * Q + 0.5), -32767, 32767
        ).astype(np.int16)
    with np.load(run_dir / "lm_head_auth.npz") as lm:
        w = lm["w_auth"].astype(np.float64)
    reference = np.load(run_dir / "h_final_fixed.npy").astype(np.float64) @ w
    if reference.shape != (864,) or not np.isfinite(reference).all():
        raise ValueError("reference shape or values")
    model = (
        Qwen3ForCausalLM.from_pretrained(
            checkpoint,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            use_safetensors=True,
        )
        .eval()
        .to("cuda")
    )
    cfg = model.config
    if (
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
    ) != (28, 1024, 3072, 16, 8, 128) or cfg.use_sliding_window:
        raise ValueError("wrong Qwen3 shape or attention mode")
    core = model.model
    if any(
        tuple(m.weight.shape) != (128,)
        for b in core.layers[-3:]
        for m in (b.self_attn.q_norm, b.self_attn.k_norm)
    ):
        raise ValueError("expected per-head Q/K RMSNorm")
    target = core.layers[24].mlp.down_proj.weight
    if not np.array_equal(_numpy(target), original):
        raise ValueError("checkpoint differs from unmodified layer 24")
    # Only the native capture receives the repaired float weights. Both
    # integer paths use the untouched base and the separate int16 term.
    with torch.no_grad():
        target.copy_(torch.from_numpy(fixed))
    events = Counter()
    layers, gamma = quantized_layers(core, events)
    readout = q12(w, events, "readout")
    mids, hs, contexts, native = [], [], [], []
    for token_ids in tokens:
        mid, h, prefixes, last = capture(core, torch.tensor([token_ids], device="cuda"), events)
        mids.append(mid)
        hs.append(h)
        native.append(float(last @ w))
        # Retain only 16-bit prefix entries, excluding the current decision token.
        contexts.append(
            [
                Prefix(p.k.astype(np.int16), p.v.astype(np.int16), p.position, p.cos, p.sin)
                for p in prefixes
            ]
        )
    base, abl, metrics = decision_paths(patch, np.asarray(hs, dtype=np.float64), active, pgd)
    predictions = []
    for outputs in (base, abl):
        pred = []
        for mid, mlp, prefixes in zip(mids, outputs, contexts, strict=True):
            z = q12(mid + mlp, events, "z24")
            _, margin = suffix(z, layers, prefixes, gamma, readout, cfg.rms_norm_eps, events)
            pred.append(margin / (Q * Q))
        predictions.append(np.asarray(pred))
    a, b = predictions
    longest = max(map(len, tokens))
    pad = 1 << (longest - 2).bit_length()
    metrics.update(
        n=864,
        base_agreement=int((signs * a > 0).sum()),
        ablated_agreement=int((signs * b > 0).sum()),
        max_margin_quant_err=float(np.abs(a - reference).max()),
        max_abs_causal_delta=float(np.abs(a - b).max()),
        capture_float_max_err=float(np.abs(native - reference).max()),
        pgd_row_v02=row,
        max_seq_len=longest,
        t_pad=pad,
        kv_72=kv_budget(72, pad),
        kv_864=kv_budget(864, pad),
        captured_kv_bytes=sum(p.k.nbytes + p.v.nbytes for ps in contexts for p in ps),
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
        saturations=dict(events),
        error_limit=max_error,
        proof_generated=False,
    )
    metrics["numeric_gate"] = bool(
        metrics["r1_fp"] < 1928
        and metrics["i2b_fp"] <= 600
        and metrics["base_agreement"] == metrics["ablated_agreement"] == 864
        and metrics["max_margin_quant_err"] <= max_error
        and metrics["capture_float_max_err"] <= max_error
    )
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--max-margin-error", type=float, required=True)
    args = p.parse_args()
    metrics = run(args.run_dir, args.checkpoint, args.max_margin_error)
    print(json.dumps(metrics, allow_nan=False, indent=2))
    raise SystemExit(0 if metrics["numeric_gate"] else 1)
