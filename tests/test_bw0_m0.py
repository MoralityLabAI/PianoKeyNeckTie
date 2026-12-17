"""End-to-end M0 BW0 conformance test suite for PianoKeyNeckTie."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from pknt.bw0.harness import diff_traces, run_three_lane_gate, seal_fixture
from pknt.fixtures.gen_m0 import generate_m0_fixture
from pknt.opspec.hashing import blake3_hex
from pknt.opspec.m0_block import (
    load_m0_fixture,
    rescale_euclid_i64,
    run_m0_forward_exact,
    verify_delta_activation_cap,
    verify_nullspace_bound,
)
from pknt.oracle.otc import OracleRefutationRound, OracleTranscriptContract, StagedShardPin

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "m0_swiglu_1l"
OPSPEC_PATH = REPO_ROOT / "specs" / "zk_opspec_v0_1.toml"
RUST_BIN = (
    REPO_ROOT
    / "rs"
    / "target"
    / "release"
    / ("pknt-cli.exe" if sys.platform == "win32" else "pknt-cli")
)


@pytest.fixture(scope="session")
def m0_fixture_dir() -> Path:
    if not (FIXTURE_DIR / "m0_fixture.json").is_file():
        generate_m0_fixture(FIXTURE_DIR)
    return FIXTURE_DIR


def test_blake3_official_vectors() -> None:
    assert blake3_hex(b"") == "0xaf1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    assert blake3_hex(b"abc") == "0x6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
    assert (
        blake3_hex(bytes(i % 251 for i in range(1025)))
        == "0xd00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"
    )


def test_bw0_a2_euclid_truncation_half_ulp_ties() -> None:
    vals = np.array([-3, -2, -1, 0, 1, 2, 5, -32768, 32767], dtype=np.int64)
    q, r = rescale_euclid_i64(vals, shift_s=2)
    assert np.array_equal(q, np.array([-1, 0, 0, 0, 0, 1, 1, -8192, 8192], dtype=np.int64))
    assert np.all((r >= 0) & (r < 4))
    assert np.array_equal((q << 2) + r, vals + 2)


def test_otc_fail_closed_validation() -> None:
    hex0 = "0x" + "a" * 64
    pin = StagedShardPin(
        dataset_ref="m0_swiglu_1l_rowshuf0",
        parquet_merkle_root=hex0,
        row_shuffle_json_hash=hex0,
        tokenizer_rev_hash=hex0,
        row_width=16,
        has_doc_ids=True,
        eos_token_id=511,
        bos_policy="none",
        num_rows=32,
    )
    otc = OracleTranscriptContract(
        target_model_commit=hex0,
        concept_registry_id="safety.m0_smoke.v1",
        target_attention_impl="xla",
        ci_attention_impl="xla",
        ci_attention_mask="causal",
        base_corpus_shard=pin,
        converged_focus_shard=pin,
        calibration_probe_shard=pin,
        max_delta_frobenius_ratio_fp=1500,
        max_delta_logit_shift_fp=500,
        max_delta_activation_ratio_fp=1500,
        rounds=[
            OracleRefutationRound(
                round_index=0,
                sae_release_tag="saelens-m0-demo",
                target_hook_name="blocks.0.hook_mlp_out",
                target_latent_ids=[7, 42],
                mined_shard=pin,
                delta_latent_spike_rate_fp=120,
                complement_latent_spike_rate_fp=80,
                carried_pgd_source_hash=hex0,
            )
        ],
    )
    assert otc.schema_version == "otc/0.1"
    with pytest.raises(Exception):
        StagedShardPin(**{**pin.model_dump(), "dataset_ref": "raw_text_dataset"})


def test_m0_fixture_regeneration_is_bitwise_identical(m0_fixture_dir: Path, tmp_path: Path) -> None:
    generate_m0_fixture(tmp_path)
    d_pinned, lut_pinned = seal_fixture(m0_fixture_dir, OPSPEC_PATH)
    d_regen, lut_regen = seal_fixture(tmp_path, OPSPEC_PATH)
    assert d_pinned == d_regen
    assert lut_pinned == lut_regen


def test_bw0_b2_prefill_vs_decode_kv_parity(m0_fixture_dir: Path) -> None:
    fixture = load_m0_fixture(m0_fixture_dir)
    f_dig, _ = seal_fixture(m0_fixture_dir, OPSPEC_PATH)
    ck_pre, _, _, _ = run_m0_forward_exact(fixture, f_dig, batch_size=4, mode="PREFILL_ONLY")
    ck_dec, _, _, _ = run_m0_forward_exact(fixture, f_dig, batch_size=4, mode="DECODE_KV_STEP")
    for (n1, _, _, a1), (n2, _, _, a2) in zip(ck_pre, ck_dec):
        assert n1 == n2
        assert np.array_equal(a1, a2), f"Prefill vs KV-decode divergence at {n1}"


def test_bw0_v3_prefix_sharing_and_bounds(m0_fixture_dir: Path) -> None:
    fixture = load_m0_fixture(m0_fixture_dir)
    f_dig, _ = seal_fixture(m0_fixture_dir, OPSPEC_PATH)
    ck_suf, _, _, metrics = run_m0_forward_exact(
        fixture, f_dig, batch_size=4, mode="PREFILL_PLUS_ABLATED_SUFFIX"
    )
    ck_ref, _, _, _ = run_m0_forward_exact(
        fixture, f_dig, batch_size=4, mode="FULL_ABLATED_REFERENCE"
    )
    for (n1, _, _, a1), (n2, _, _, a2) in zip(ck_suf, ck_ref):
        assert n1 == n2
        assert np.array_equal(a1, a2), f"Prefix-sharing divergence at {n1}"
    assert metrics["forced_delta_source_zero"] is True
    assert verify_nullspace_bound(1_000_000, 980_000, 1500, 12)
    assert not verify_nullspace_bound(1_000_000, 900_000, 1500, 12)
    assert verify_delta_activation_cap(10_000, 1_000_000, 1000)


def test_bw0_vpd_lane_rejects_auto_attention(m0_fixture_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        proc = subprocess.run(
            [
                sys.executable, "-m", "pknt.compiler.vpd_int_lane",
                "--fixture-dir", str(m0_fixture_dir),
                "--opspec", str(OPSPEC_PATH),
                "--out-dir", td,
                "--batch-size", "1",
                "--attention-impl", "auto",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0
        assert "FAIL-CLOSED" in proc.stderr or "FAIL-CLOSED" in proc.stdout


def test_bw0_lanes_gate_end_to_end(m0_fixture_dir: Path) -> None:
    has_rust = RUST_BIN.is_file()
    res = run_three_lane_gate(
        fixture_dir=m0_fixture_dir,
        opspec_path=OPSPEC_PATH,
        rust_bin=RUST_BIN if has_rust else None,
        batch_sizes=[1, 2, 7, 16, 32],
        mode="PREFILL_PLUS_ABLATED_SUFFIX",
        skip_rust=not has_rust,
    )
    assert res["status"] == "BW0_PASS"


def test_bw0_w3_negative_lsb_tamper_rejected(m0_fixture_dir: Path, tmp_path: Path) -> None:
    f_dig, lut_dig = seal_fixture(m0_fixture_dir, OPSPEC_PATH)
    d1 = tmp_path / "lane_a"
    d2 = tmp_path / "lane_b_tampered"
    for lane_mod, out_dir, extra in [
        ("pknt.opspec.gpu_lane", d1, ["--batch-invariant"]),
        ("pknt.compiler.vpd_int_lane", d2, ["--attention-impl", "xla"]),
    ]:
        subprocess.run(
            [
                sys.executable, "-m", lane_mod,
                "--fixture-dir", str(m0_fixture_dir),
                "--opspec", str(OPSPEC_PATH),
                "--out-dir", str(out_dir),
                "--batch-size", "2",
                *extra,
            ],
            check=True,
        )
    meta_p = d2 / "trace.meta.json"
    blob_p = d2 / "trace.bin"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    raw = bytearray(blob_p.read_bytes())
    raw[0] ^= 0x01
    blob_p.write_bytes(bytes(raw))
    c0 = meta["checkpoints"][0]
    c0["blake3"] = blake3_hex(bytes(raw[c0["blob_offset"] : c0["blob_offset"] + c0["blob_len"]]))
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    report = diff_traces(d1, d2, f_dig, lut_dig)
    assert report is not None
    assert report.max_abs_diff == 1
    assert report.fault_class == "HALF_ULP_TIE_MISMATCH"
