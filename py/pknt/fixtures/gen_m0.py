"""Deterministic M0 single-layer dense SwiGLU + VPD + Platonic Bridge fixture generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pknt.opspec.hashing import blake3_hex
from pknt.opspec.luts import build_lut_bundle_bytes
from pknt.opspec.m0_block import rescale_euclid_i64

M0_SEED = 20261217


def _pack_tensors(tensors: list[tuple[str, str, np.ndarray]]) -> tuple[bytes, list[dict]]:
    buf = bytearray()
    entries: list[dict] = []
    for name, dtype_tag, arr in tensors:
        raw = np.ascontiguousarray(arr).tobytes()
        offset = len(buf)
        buf.extend(raw)
        entries.append(
            {
                "name": name,
                "dtype": dtype_tag,
                "shape": [int(s) for s in arr.shape],
                "byte_offset": offset,
                "byte_len": len(raw),
                "blake3": blake3_hex(raw),
            }
        )
    return bytes(buf), entries


def generate_m0_fixture(out_dir: Path, seed: int = M0_SEED, write_parquet: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    d = 256
    d_ff = 512
    n_heads = 4
    d_head = 64
    window_size = 8
    vocab_size = 512
    vpd_k = 64
    active_b = 16
    bridge_k = 32
    num_rows = 32
    seq_len = 16
    pgd_bank_size = 64
    s_v = 12
    eos_token_id = vocab_size - 1

    lut_bytes, lut_bundle = build_lut_bundle_bytes()
    lut_filename = "lut_bundle_v0_1.bin"
    (out_dir / lut_filename).write_bytes(lut_bytes)

    def rand_i8(shape: tuple[int, ...], low: int = -24, high: int = 25) -> np.ndarray:
        return rng.integers(low, high, size=shape, dtype=np.int8)

    W_embed = rand_i8((vocab_size, d), -32, 33)
    W_q = rand_i8((d, d), -18, 19)
    W_k = rand_i8((d, d), -18, 19)
    W_v = rand_i8((d, d), -18, 19)
    W_o = rand_i8((d, d), -18, 19)
    W_gate = rand_i8((d_ff, d), -18, 19)
    W_up = rand_i8((d_ff, d), -18, 19)

    U_base = rng.integers(-64, 65, size=(vpd_k, d), dtype=np.int16)
    V_base = rng.integers(-64, 65, size=(vpd_k, d_ff), dtype=np.int16)
    approx_scaled = np.matmul(U_base.astype(np.int64).T, V_base.astype(np.int64), dtype=np.int64)
    W_down_i64 = np.clip((approx_scaled + (1 << (s_v - 1))) >> s_v, -60, 60)
    noise = rng.integers(-2, 3, size=(d, d_ff), dtype=np.int64)
    W_down = np.clip(W_down_i64 + noise, -64, 64).astype(np.int8)

    Delta_i64 = (W_down.astype(np.int64) << s_v) - approx_scaled
    assert int(np.max(np.abs(Delta_i64))) < (1 << 30)
    Delta = Delta_i64.astype("<i4")
    assert np.array_equal(
        np.matmul(U_base.astype(np.int64).T, V_base.astype(np.int64), dtype=np.int64) + Delta.astype(np.int64),
        W_down.astype(np.int64) << s_v,
    )

    vpd_active_mask = np.zeros(vpd_k, dtype=np.uint8)
    vpd_active_mask[:active_b] = 1
    pgd_bank = rng.integers(0, 2, size=(pgd_bank_size, vpd_k), dtype=np.uint8)

    raw_p = rng.standard_normal((bridge_k, d))
    q_p, _ = np.linalg.qr(raw_p.T)
    P_k_f = q_p.T
    raw_r = rng.standard_normal((bridge_k, bridge_k))
    q_r, _ = np.linalg.qr(raw_r)
    R_f = q_r

    P_k = np.rint(P_k_f * 65536.0).astype("<i4")
    R = np.rint(R_f * 65536.0).astype("<i4")
    mu_A = rng.integers(-128, 129, size=(d,), dtype="<i4")
    M_A_i64, _ = rescale_euclid_i64(
        np.matmul(R.astype(np.int64), P_k.astype(np.int64), dtype=np.int64), 16
    )
    M_A = M_A_i64.astype("<i4")

    tokens = rng.integers(0, vocab_size - 1, size=(num_rows, seq_len), dtype="<i4")
    doc_ids = np.zeros((num_rows, seq_len), dtype="<i4")
    for r_idx in range(num_rows):
        split_pos = 5 + (r_idx % 7)
        tokens[r_idx, split_pos] = eos_token_id
        doc_ids[r_idx, split_pos + 1 :] = 1
        if r_idx == 0:
            tokens[r_idx, 12] = eos_token_id
            doc_ids[r_idx, 13:] = 2

    weights_bytes, weight_entries = _pack_tensors(
        [
            ("W_embed", "i8", W_embed.astype("<i1")),
            ("W_q", "i8", W_q.astype("<i1")),
            ("W_k", "i8", W_k.astype("<i1")),
            ("W_v", "i8", W_v.astype("<i1")),
            ("W_o", "i8", W_o.astype("<i1")),
            ("W_gate", "i8", W_gate.astype("<i1")),
            ("W_up", "i8", W_up.astype("<i1")),
            ("W_down", "i8", W_down.astype("<i1")),
            ("vpd_U", "i16", U_base.astype("<i2")),
            ("vpd_V", "i16", V_base.astype("<i2")),
            ("vpd_Delta", "i32", Delta),
            ("vpd_active_mask", "u8", vpd_active_mask),
            ("pgd_bank", "u8", pgd_bank),
            ("bridge_P_k", "i32", P_k),
            ("bridge_R", "i32", R),
            ("bridge_mu_A", "i32", mu_A),
            ("bridge_M_A", "i32", M_A),
        ]
    )
    weights_filename = "m0_weights_lowrank_ir.bin"
    (out_dir / weights_filename).write_bytes(weights_bytes)

    tokens_bytes, token_entries = _pack_tensors(
        [
            ("tokens", "i32", tokens),
            ("doc_ids", "i32", doc_ids),
        ]
    )
    tokens_filename = "m0_tokens_rowshuf0.bin"
    (out_dir / tokens_filename).write_bytes(tokens_bytes)

    if write_parquet:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        table = pa.table(
            {
                "input_ids": [row.tolist() for row in tokens],
                "doc_ids": [row.tolist() for row in doc_ids],
            }
        )
        pq.write_table(table, out_dir / "m0_tokens_rowshuf0.parquet")

    row_shuffle = {
        "dataset_ref": "m0_swiglu_1l_rowshuf0",
        "seed": seed,
        "num_rows": num_rows,
        "row_width": seq_len,
        "has_doc_ids": True,
        "eos_token_id": eos_token_id,
        "bos_policy": "none",
        "tokens_bin_blake3": blake3_hex(tokens_bytes),
    }
    row_shuffle_text = json.dumps(row_shuffle, indent=2)
    (out_dir / "row_shuffle.json").write_text(row_shuffle_text, encoding="utf-8", newline="\n")

    delta_frob_sq = int(np.sum(Delta_i64 * Delta_i64))
    wdown_scaled_sq = int(np.sum((W_down.astype(np.int64) << s_v) ** 2))
    delta_frob_ratio_fp = int(np.rint(10000.0 * np.sqrt(delta_frob_sq / wdown_scaled_sq)))

    meta = {
        "schema_version": "pknt_m0_fixture/0.1",
        "seed": seed,
        "d": d,
        "d_ff": d_ff,
        "n_heads": n_heads,
        "d_head": d_head,
        "window_size": window_size,
        "vocab_size": vocab_size,
        "vpd_k": vpd_k,
        "active_b": active_b,
        "bridge_k": bridge_k,
        "num_rows": num_rows,
        "seq_len": seq_len,
        "pgd_bank_size": pgd_bank_size,
        "delta_scale_shift_s_v": s_v,
        "hook_layer": 0,
        "eos_token_id": eos_token_id,
        "delta_frobenius_ratio_fp": delta_frob_ratio_fp,
        "lut_bundle_filename": lut_filename,
        "lut_bundle_blake3": lut_bundle.digest,
        "weights_bin_filename": weights_filename,
        "weights_bin_blake3": blake3_hex(weights_bytes),
        "tokens_bin_filename": tokens_filename,
        "tokens_bin_blake3": blake3_hex(tokens_bytes),
        "row_shuffle_json_blake3": blake3_hex(row_shuffle_text.encode("utf-8")),
        "weight_tensors": weight_entries,
        "token_tensors": token_entries,
    }
    (out_dir / "m0_fixture.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8", newline="\n"
    )
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pknt.fixtures.gen_m0")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=M0_SEED)
    parser.add_argument("--parquet", action="store_true", help="Also emit _rowshuf0.parquet via pyarrow")
    args = parser.parse_args(argv)
    meta = generate_m0_fixture(args.out_dir, seed=args.seed, write_parquet=args.parquet)
    print(
        json.dumps(
            {
                "status": "M0_FIXTURE_GENERATED",
                "out_dir": str(args.out_dir),
                "lut_bundle_blake3": meta["lut_bundle_blake3"],
                "weights_bin_blake3": meta["weights_bin_blake3"],
                "delta_frobenius_ratio_fp": meta["delta_frobenius_ratio_fp"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
