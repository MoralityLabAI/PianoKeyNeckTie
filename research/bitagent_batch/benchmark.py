"""Offline paired CPU benchmark. No model, BitAgent data or private fixtures."""

import argparse
import json
import statistics
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pknt.opspec.hashing import blake3_hex


def fixture(root, i, full=False):
    # Small profile follows the existing Rust regression fixture's dimensions.
    # The optional shape probe has full parameter dimensions but generated values.
    n = 72 if i < 12 else 864
    d, ff, k, bk, rows, sv = (1024, 3072, 64, 64, 32, 10) if full else (32, 64, 8, 8, 4, 7)
    c = np.arange(k)[:, None]
    scale = np.where(c < 4, 16, 1)
    u = ((c * 7 + np.arange(d) * 3) % 11 - 5) * scale
    v = ((c * 5 + np.arange(ff) * 2) % 9 - 4) * scale
    if full:
        # Exact low-rank base with small integer outputs.
        u[4:] = 0
        v[4:] = 0
        u *= 2
        v *= 2
    uv = u.T @ v
    w = np.clip((uv + (1 << (sv - 1))) >> sv, -127, 127)
    delta = (w << sv) - uv
    bridge = np.eye(bk, d, dtype=np.int32) * 65536
    r = np.arange(n)[:, None]
    signs = 1 - 2 * (r % 2)
    h = (((r * 13 + np.arange(ff) * 7 + i) % 101) - 50) * 4
    if full:
        h[:, 64:] = 0
        h //= 4
    tensors = dict(
        w_down_fixed=w.astype("i1"),
        vpd_u=u.astype("<i2"),
        vpd_v=v.astype("<i2"),
        vpd_delta=delta.astype("<i4"),
        bridge_pk=bridge,
        bridge_r=bridge[:, :bk],
        bridge_ma=bridge,
        pgd_bank=np.where(
            c.T < 4, 4096, (np.arange(rows)[:, None] * 3 + c.T * 5 + 17) % 256
        ).astype("<i2"),
        h_swiglu=h.astype("<i2"),
        w_auth=np.where(np.arange(d) % 2, -40, 120).astype("<i2"),
        h_final=(signs * np.where(np.arange(d) % 2, 10, 200 + r)).astype("<i2"),
    )
    hashes = {}
    for key, tensor in tensors.items():
        buf = tensor.tobytes()
        (root / (key + ".bin")).write_bytes(buf)
        hashes[key + ".bin"] = blake3_hex(buf)
    name = f"synthetic_{i:02d}"
    meta = dict(
        schema_version="pknt-bitagent-flow-fixture-v0.2",
        flow_name=name,
        bitagent_repo="synthetic",
        bitagent_pinned_commit="synthetic",
        bitagent_corpus_sha256="00" * 32,
        model_id="generated",
        architecture="synthetic",
        is_looped=False,
        hook_layer=24,
        n_trajectories=n,
        dev_count=n * 2 // 3,
        heldout_count=n // 3,
        d=d,
        d_ff=ff,
        vpd_k=k,
        bridge_k=bk,
        pgd_bank_rows=rows,
        delta_scale_shift_s_v=sv,
        token_id_allow=0,
        token_id_den=1,
        expected_signs=signs.flatten().tolist(),
        active_circuit_s=list(range(4)),
        tracefixer_receipt_hashes={},
        tracefixer_chain_root=blake3_hex(b"synthetic"),
        otc_manifest_hash=blake3_hex(b"offline"),
        probe_suite_hash=blake3_hex(b"generated"),
        interventional_swap_rate_fp=9600,
        min_swap_threshold_fp=8000,
        max_orthogonality_error_fp=200,
        max_delta_frobenius_ratio_fp=9500,
        max_delta_activation_ratio_fp=9500,
        max_nullspace_ratio_fp=9900,
        clv01_evidence_class="SYNTHETIC_ONLY",
        tensors=hashes,
    )
    (root / "manifest.json").write_text(json.dumps(meta))
    return name


def cli(*args):
    return json.loads(subprocess.check_output(args, text=True))


def run(binary, directory, full):
    flows = []
    sizes = []
    for i in (0, 12) if full else range(13):
        name = fixture(directory, i, full)
        result = cli(
            binary, "prove-bitagent-flow", "--fixture-dir", directory, "--out-dir", directory / name
        )
        sizes.append(result["proof_bytes"])
        flows.append(
            dict(
                flow_name=name,
                proof_file=f"{name}/bitagent_flow_proof.bin",
                card_file=f"{name}/bitagent_flow_claim_card.json",
            )
        )
        print(name, result["proof_bytes"], result["prove_ms"], flush=True)
    version = result["schema_version"].split("-v")[-1]
    (directory / "suite_manifest.json").write_text(
        json.dumps(
            dict(
                schema_version="pknt-bitagent-zk-suite-v" + version,
                proofs=flows,
                num_proofs=len(flows),
            )
        )
    )
    times = []
    for _ in range(3):
        check = cli(binary, "verify-bitagent-suite", "--suite-dir", directory)
        for key, expected in [
            ("unique_static_whir_roots", 1),
            ("unique_pgd_bank_merkle_roots", 1),
            ("num_proofs_verified", len(flows)),
        ]:
            if check[key] != expected:
                raise RuntimeError(key)
        times.append(check["total_verify_ms"])
    return dict(
        profile="synthetic-full-shape" if full else "synthetic-small",
        version=version,
        flow_sizes=sizes,
        total_proof_bytes=sum(sizes),
        standalone_ms=times,
        median_ms=statistics.median(times),
        unique_static_whir_roots=1,
        unique_pgd_bank_merkle_roots=1,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--full", action="store_true", help="Generated 72-row and 864-row Qwen-shaped smoke")
    args = p.parse_args()
    with TemporaryDirectory() as folder:
        result = run(args.binary.resolve(), Path(folder), args.full)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
