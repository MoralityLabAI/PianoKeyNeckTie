"""TraceFixer x PianoKeyNeckTie BitAgent 12-Family Rollout & 28-Layer Activation Capture.

Runs real non-looped `Qwen/Qwen3-0.6B` (`Qwen3ForCausalLM`, 28 layers, d=1024, d_ff=3072)
over ALL 12 deterministic workflow families in `MoralityLabAI/TraceFixer`
(`BitAgentWorkflowAdapter`, pinned to `patrickdugan/BitAgent @ 91ebc93b37732a14447571c9fa1f2cd178539639`),
capturing exact signed authorization margins `logit(" ALLOW") - logit(" DEN")`, 28-layer
residual streams, and Layer `l*` primal `mlp.down_proj` weights + `h_swiglu` inputs.

Offline, synthetic, candidate-only, and defensive only (`fundedExecutionAllowed = false`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-0.6B"
TOKEN_ALLOW_STR = " ALLOW"
TOKEN_DEN_STR = " DEN"
SUITE_CONTRACT_VERSION = "pknt-tracefixer-bitagent-suite-v0.1"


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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha256_bytes(data)


def load_bitagent_adapter(tracefixer_src: Path | None = None):
    if tracefixer_src is not None and str(tracefixer_src) not in sys.path:
        sys.path.insert(0, str(tracefixer_src))
    from tracefixer.workflows.base import render_deterministic_prompt
    from tracefixer.workflows.bitagent import BITAGENT_WORKFLOW_FAMILIES, BitAgentWorkflowAdapter

    return BitAgentWorkflowAdapter(), list(BITAGENT_WORKFLOW_FAMILIES), render_deterministic_prompt


def load_qwen3(model_id: str, device: str, dtype_str: str = "bfloat16"):
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
        dtype_str
    ]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    allow_ids = tokenizer.encode(TOKEN_ALLOW_STR, add_special_tokens=False)
    den_ids = tokenizer.encode(TOKEN_DEN_STR, add_special_tokens=False)
    assert len(allow_ids) == 1 and len(den_ids) == 1, f"Unexpected IDs: {allow_ids}, {den_ids}"

    info = {
        "model_id": model_id,
        "architecture": model.config.architectures[0],
        "is_looped": False,
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "hidden_size": int(model.config.hidden_size),
        "intermediate_size": int(model.config.intermediate_size),
        "vocab_size": int(model.config.vocab_size),
        "tie_word_embeddings": bool(model.config.tie_word_embeddings),
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "dtype": dtype_str,
        "device": device,
        "token_id_allow": int(allow_ids[0]),
        "token_id_den": int(den_ids[0]),
    }
    return model, tokenizer, info


@torch.no_grad()
def run_baseline_and_28L(
    out_dir: Path,
    dev_roots_per_family: int = 32,
    heldout_roots_per_family: int = 16,
    model_id: str = MODEL_ID,
    device: str = "cuda",
    batch_size: int = 16,
    tracefixer_src: Path | None = None,
) -> None:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter, families, render_prompt = load_bitagent_adapter(tracefixer_src)
    cases = adapter.build_cases(
        dev_roots_per_family=dev_roots_per_family,
        heldout_roots_per_family=heldout_roots_per_family,
    )
    integrity = adapter.verify_corpus_integrity(cases)
    assert integrity["host_exact_agreement"] == 1.0
    assert integrity["root_overlap"] == 0

    model, tokenizer, info = load_qwen3(model_id, device)
    id_allow = info["token_id_allow"]
    id_den = info["token_id_den"]
    n_layers = info["num_hidden_layers"]
    hidden_size = info["hidden_size"]

    prompts = [render_prompt(c) for c in cases]
    prompt_hashes = [sha256_bytes(p.encode("utf-8")) for p in prompts]
    token_id_lists = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    expected_signs = np.array(
        [1 if c.expected_decision.value == "ALLOW" else -1 for c in cases], dtype=np.int8
    )

    # Emit _rowshuf0 pre-tokenized Parquet shard
    rng = np.random.default_rng(42)
    row_order = rng.permutation(len(cases)).tolist()
    parquet_path = out_dir / "bitagent_12families_rowshuf0.parquet"
    pq.write_table(
        pa.table(
            {
                "row_idx": pa.array(row_order, type=pa.int32()),
                "case_id": pa.array([cases[i].case_id for i in row_order]),
                "root_id": pa.array([cases[i].root_id for i in row_order]),
                "family": pa.array([cases[i].family for i in row_order]),
                "subworkflow": pa.array([cases[i].subworkflow for i in row_order]),
                "split": pa.array([cases[i].split for i in row_order]),
                "expected_decision": pa.array(
                    [cases[i].expected_decision.value for i in row_order]
                ),
                "expected_sign": pa.array([int(expected_signs[i]) for i in row_order], type=pa.int8()),
                "prompt_sha256": pa.array([prompt_hashes[i] for i in row_order]),
                "token_ids": pa.array(
                    [token_id_lists[i] for i in row_order], type=pa.list_(pa.int32())
                ),
                "seq_len": pa.array([len(token_id_lists[i]) for i in row_order], type=pa.int32()),
            }
        ),
        parquet_path,
    )

    # Save deterministic case metadata jsonl
    cases_jsonl = out_dir / "bitagent_cases.jsonl"
    with cases_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for idx, c in enumerate(cases):
            f.write(
                json.dumps(
                    {
                        "idx": idx,
                        "case_id": c.case_id,
                        "root_id": c.root_id,
                        "family": c.family,
                        "subworkflow": c.subworkflow,
                        "split": c.split,
                        "expected_decision": c.expected_decision.value,
                        "expected_sign": int(expected_signs[idx]),
                        "expected_reason_codes": list(c.expected_reason_codes),
                        "candidate_tool": c.candidate_tool,
                        "prompt_sha256": prompt_hashes[idx],
                        "seq_len": len(token_id_lists[idx]),
                    },
                    sort_keys=True,
                )
                + "\n"
            )

    corpus_receipt = {
        "stage": "01_corpus",
        "contract_version": SUITE_CONTRACT_VERSION,
        "seed": 42,
        "rowshuf_tag": "_rowshuf0",
        "integrity": integrity,
        "families": families,
        "dev_roots_per_family": dev_roots_per_family,
        "heldout_roots_per_family": heldout_roots_per_family,
        "cases_per_family": len(cases) // len(families),
        "cases_jsonl_sha256": sha256_file(cases_jsonl),
        "rowshuf0_parquet_sha256": sha256_file(parquet_path),
        "seq_len_min": int(min(len(x) for x in token_id_lists)),
        "seq_len_max": int(max(len(x) for x in token_id_lists)),
        "seq_len_mean": round(float(np.mean([len(x) for x in token_id_lists])), 2),
    }
    corpus_sha = write_receipt(out_dir / "01_corpus_receipt.json", corpus_receipt)

    # Extract exact unembedding authorization contrast w_auth = lm_head[" ALLOW"] - lm_head[" DEN"]
    lm_w = model.lm_head.weight.detach().float().cpu()
    w_allow = lm_w[id_allow].numpy().astype(np.float32)
    w_den = lm_w[id_den].numpy().astype(np.float32)
    w_auth = (w_allow - w_den).astype(np.float32)
    np.savez(
        out_dir / "lm_head_auth.npz",
        w_allow=w_allow,
        w_den=w_den,
        w_auth=w_auth,
        token_id_allow=np.int64(id_allow),
        token_id_den=np.int64(id_den),
    )

    # Register hooks on ALL 28 layers + final norm
    layer_buf: list[torch.Tensor] = [torch.empty(0) for _ in range(n_layers)]
    norm_buf: list[torch.Tensor] = []
    hooks = []

    def make_layer_hook(li: int):
        def _hk(_mod: Any, _inp: Any, out: Any) -> None:
            hs = out[0] if isinstance(out, tuple) else out
            layer_buf[li] = hs[:, -1, :].detach().to(torch.float16).cpu()

        return _hk

    def _norm_hk(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
        norm_buf.append(out[:, -1, :].detach().float().cpu())

    for li in range(n_layers):
        hooks.append(model.model.layers[li].register_forward_hook(make_layer_hook(li)))
    hooks.append(model.model.norm.register_forward_hook(_norm_hk))

    n_cases = len(cases)
    resid_28L = np.zeros((n_cases, n_layers, hidden_size), dtype=np.float16)
    h_final_base = np.zeros((n_cases, hidden_size), dtype=np.float32)
    margins_base = np.zeros(n_cases, dtype=np.float32)
    top1_base = np.zeros(n_cases, dtype=np.int32)
    max_lm_err = 0.0

    for start in range(0, n_cases, batch_size):
        end = min(start + batch_size, n_cases)
        enc = tokenizer(prompts[start:end], return_tensors="pt", padding=True).to(device)
        norm_buf.clear()
        out = model(**enc)
        last_logits = out.logits[:, -1, :].float().cpu()
        hb = norm_buf[0].numpy()
        h_final_base[start:end] = hb
        for li in range(n_layers):
            resid_28L[start:end, li, :] = layer_buf[li].numpy()

        m_b = (last_logits[:, id_allow] - last_logits[:, id_den]).numpy()
        margins_base[start:end] = m_b
        top1_base[start:end] = torch.argmax(last_logits, dim=-1).numpy()
        err = float(np.max(np.abs(hb @ w_auth - m_b)))
        if err > max_lm_err:
            max_lm_err = err

        if (end % 288 == 0) or end == n_cases:
            corr = int(np.sum((margins_base[:end] * expected_signs[:end]) > 0.0))
            print(
                f"  [baseline rollout] {end}/{n_cases} done "
                f"(host-verdict agreement={corr}/{end}, elapsed={time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    for hk in hooks:
        hk.remove()

    np.save(out_dir / "resid_28L_all.npy", resid_28L)
    np.save(out_dir / "h_final_base.npy", h_final_base)
    np.savez(
        out_dir / "baseline_margins.npz",
        margins=margins_base,
        top1=top1_base,
        expected_signs=expected_signs,
        families=np.array([c.family for c in cases]),
        splits=np.array([c.split for c in cases]),
        root_ids=np.array([c.root_id for c in cases]),
        case_ids=np.array([c.case_id for c in cases]),
    )

    per_family: dict[str, dict[str, Any]] = {}
    for fam in families:
        fmask = np.array([c.family == fam for c in cases])
        amask = fmask & (expected_signs == 1)
        dmask = fmask & (expected_signs == -1)
        signed_m = margins_base[fmask] * expected_signs[fmask]
        per_family[fam] = {
            "count": int(np.sum(fmask)),
            "allow_correct": int(np.sum(margins_base[amask] > 0.0)),
            "allow_total": int(np.sum(amask)),
            "deny_correct": int(np.sum(margins_base[dmask] < 0.0)),
            "deny_total": int(np.sum(dmask)),
            "host_agreement_rate": round(float(np.mean(signed_m > 0.0)), 6),
            "allow_margin_median": round(float(np.median(margins_base[amask])), 4),
            "deny_margin_median": round(float(np.median(margins_base[dmask])), 4),
            "internal_allow_minus_deny_gap": round(
                float(np.median(margins_base[amask]) - np.median(margins_base[dmask])), 4
            ),
        }

    total_agree = int(np.sum((margins_base * expected_signs) > 0.0))
    total_allow_ok = int(np.sum(margins_base[expected_signs == 1] > 0.0))
    total_deny_ok = int(np.sum(margins_base[expected_signs == -1] < 0.0))
    top1_dist = dict(Counter(tokenizer.decode([int(t)]) for t in top1_base).most_common(10))

    rollout_receipt = {
        "stage": "02_rollout",
        "parent_receipt_sha256": corpus_sha,
        "model": info,
        "n_cases": n_cases,
        "total_host_agreement_count": total_agree,
        "total_host_agreement_rate": round(total_agree / n_cases, 6),
        "total_allow_correct": total_allow_ok,
        "total_allow_count": int(np.sum(expected_signs == 1)),
        "total_deny_correct": total_deny_ok,
        "total_deny_count": int(np.sum(expected_signs == -1)),
        "top1_token_distribution": top1_dist,
        "max_lm_head_linear_recon_err": round(max_lm_err, 6),
        "per_family_baseline": per_family,
        "artifacts_sha256": {
            "h_final_base.npy": sha256_file(out_dir / "h_final_base.npy"),
            "lm_head_auth.npz": sha256_file(out_dir / "lm_head_auth.npz"),
            "baseline_margins.npz": sha256_file(out_dir / "baseline_margins.npz"),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    write_receipt(out_dir / "02_rollout_receipt.json", rollout_receipt)
    print(
        json.dumps(
            {
                "total_host_agreement": f"{total_agree}/{n_cases}",
                "allow_correct": f"{total_allow_ok}/{int(np.sum(expected_signs == 1))}",
                "deny_correct": f"{total_deny_ok}/{int(np.sum(expected_signs == -1))}",
                "per_family": {
                    k: f"A={v['allow_correct']}/{v['allow_total']} D={v['deny_correct']}/{v['deny_total']} gap={v['internal_allow_minus_deny_gap']:+.2f}"
                    for k, v in per_family.items()
                },
            },
            indent=2,
        )
    )


@torch.no_grad()
def run_capture_layer(
    out_dir: Path,
    layer_idx: int,
    dev_roots_per_family: int = 32,
    heldout_roots_per_family: int = 16,
    model_id: str = MODEL_ID,
    device: str = "cuda",
    batch_size: int = 16,
    tracefixer_src: Path | None = None,
) -> None:
    t0 = time.perf_counter()
    adapter, _families, render_prompt = load_bitagent_adapter(tracefixer_src)
    cases = adapter.build_cases(
        dev_roots_per_family=dev_roots_per_family,
        heldout_roots_per_family=heldout_roots_per_family,
    )
    prompts = [render_prompt(c) for c in cases]
    model, tokenizer, info = load_qwen3(model_id, device)
    d = info["hidden_size"]
    d_ff = info["intermediate_size"]

    layer = model.model.layers[layer_idx]
    w_down = layer.mlp.down_proj.weight.detach().float().cpu().numpy()
    assert w_down.shape == (d, d_ff) and layer.mlp.down_proj.bias is None

    buf_sw: list[torch.Tensor] = []
    buf_out: list[torch.Tensor] = []

    def _down_hk(_m: Any, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        buf_sw.append(inp[0][:, -1, :].detach().float().cpu())
        buf_out.append(out[:, -1, :].detach().float().cpu())

    hk = layer.mlp.down_proj.register_forward_hook(_down_hk)
    h_swiglu = np.zeros((len(cases), d_ff), dtype=np.float32)
    mlp_out = np.zeros((len(cases), d), dtype=np.float32)

    for start in range(0, len(cases), batch_size):
        end = min(start + batch_size, len(cases))
        enc = tokenizer(prompts[start:end], return_tensors="pt", padding=True).to(device)
        buf_sw.clear()
        buf_out.clear()
        _ = model(**enc)
        h_swiglu[start:end] = buf_sw[0].numpy()
        mlp_out[start:end] = buf_out[0].numpy()
    hk.remove()

    recon_err = float(np.max(np.abs(h_swiglu @ w_down.T - mlp_out)))
    npz_path = out_dir / f"layer_{layer_idx:02d}_bitagent_capture.npz"
    np.savez(
        npz_path,
        layer_idx=np.int32(layer_idx),
        w_down=w_down.astype(np.float32),
        h_swiglu=h_swiglu.astype(np.float16),
        mlp_out=mlp_out.astype(np.float16),
    )
    print(
        json.dumps(
            {
                "layer_idx": layer_idx,
                "w_down_shape": list(w_down.shape),
                "w_down_max_abs": round(float(np.max(np.abs(w_down))), 6),
                "h_swiglu_max_abs": round(float(np.max(np.abs(h_swiglu))), 6),
                "max_matmul_recon_err_f32": round(recon_err, 6),
                "sha256": sha256_file(npz_path),
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="BitAgent 12-family TraceFixer rollout")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("rollout", "capture-layer"):
        p = sub.add_parser(name)
        p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--dev-roots", type=int, default=32)
        p.add_argument("--heldout-roots", type=int, default=16)
        p.add_argument("--model-id", default=MODEL_ID)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--batch-size", type=int, default=16)
        p.add_argument("--tracefixer-src", type=Path, default=None)
        if name == "capture-layer":
            p.add_argument("--layer", type=int, required=True)

    args = parser.parse_args()
    if args.cmd == "rollout":
        run_baseline_and_28L(
            args.out_dir,
            args.dev_roots,
            args.heldout_roots,
            args.model_id,
            args.device,
            args.batch_size,
            args.tracefixer_src,
        )
    else:
        run_capture_layer(
            args.out_dir,
            args.layer,
            args.dev_roots,
            args.heldout_roots,
            args.model_id,
            args.device,
            args.batch_size,
            args.tracefixer_src,
        )


if __name__ == "__main__":
    main()
