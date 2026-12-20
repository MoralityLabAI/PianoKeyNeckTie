# PianoKeyNeckTie (`pknt`)

Standardized Zero-Knowledge Mechanistic Interpretability (`ZKM-CC v0.1`) tying deterministic fixed-point GPU execution, Goodfire parameter decomposition (VPD), Tinker KL0 low-rank adaptation, and Platonic coordinate bridges into a single Plonky3 `0.8.0` / Johnson-bound `p3-whir` proving stack.

## Research previews

- [Run the two-pass Nanbeige 4.3 BitAgent probe](research/bitagent_loop_probe/README.md#run-from-a-git-checkout) with `python run_local.py` for the local GPU or `python run_local.py --fixture` for the CPU wiring test.
- [A silent first write can reverse a later decision](research/loop_bpd/README.md) reproduces Inkling 2 Mini's proposal with BPD and verifies a public three-visit proof.
- [BitAgent compression and Qwen feasibility](reports/BITAGENT_TRACEFIXER_ZK_PROOF_SUITE_REPORT.md) separates measured verification times on the published v0.2 suite from generated v0.2.1 fixtures and the pending v0.3 GPU gate.

## Architecture

`PianoKeyNeckTie` splits exploratory interpretability from finite-field proving at two strict boundaries:

1. **Interactive Oracle Boundary (`OTC v0.1`):** SAELens (and optional NNceptor/vLLM capture hooks) runs strictly off-circuit as an untrusted CEGAR oracle to focus concept evals, mine contrastive `_rowshuf0` Parquet shards, and harvest worst-case 160-step carried PGD adversarial sources. Zero SAE code enters `rs/pknt-circuit` or `rs/pknt-whir`.
2. **Unified Low-Rank Prover Seam (`LowRank-IR` + `ZK-OpSpec`):** Goodfire `param-decomp` rank-one factors $(U, V)$, explicit residual matrices $\Delta^l$, Tinker KL0 LoRA adapters $(A, B)$, and frozen Platonic Procrustes bridges $(P_k, R, \mu_A, M_A)$ compile through fail-closed `BW0-V4` `QuantGate` into one fixed-point container checked for bitwise-zero (`BW0`) parity before proving.

| Seam | Contract | Producer | Consumer | Non-Negotiable Invariant |
| :--- | :--- | :--- | :--- | :--- |
| **Determinism** | `specs/zk_opspec_v0_1.toml` | `py/pknt/opspec` | Batch-invariant GPU + `rs/pknt-circuit` | `diff_max == 0` across GPU, VPD int oracle, and Rust witness generator (`BW0` + `bw0-bisect`). |
| **Oracle Handoff** | `specs/otc_v0_1.schema.json` | `py/pknt/oracle` (`cegar.py`) | `param-decomp` + Phase 0 | Immutable `_rowshuf0` Parquet shard Merkle roots and 160-step carried PGD bank; zero SAE code in ZK. |
| **Unified Weights** | `LowRank-IR` (`quant_gate.py`) | `py/pknt/compiler` | `rs/pknt-whir` + `rs/pknt-circuit` | Single factored format for VPD $(U, V)$, Tinker LoRA $(A, B)$, and audited $\Delta^l$; rejects mixed-dtype checkpoints. |
| **Semantic Bridge** | `py/pknt/bridge/procrustes.py` | Phase 0 PCA + Procrustes | `rs/pknt-circuit` + `rs/pknt-cli` | R2 orthonormality, R3 interventional swap calibration (defeating 5%-depth passive trap), I2c conservative Pythagoras, and Tier-3 `ACTIVE_DARK_MEMORY_PROBE`. |
| **Attestation** | `specs/zkm_cc_v0_1.schema.json` | `rs/pknt-cli` (`p3-whir`) | External / on-chain verifier | Split static/dynamic Johnson-bound `p3-whir` ($\ge 100$-bit, $\rho_0 = 1/4$, $k_{\text{fold}} = 4$, 16-bit PoW), forced $s_\Delta = 0$, Haböck LogUp, and host-RAM streaming for 1B dense proving under 16 GiB VRAM. |

## Repository Layout

```text
PianoKeyNeckTie/
├── AGY_HANDOFF.md                # Implementation brief & engineering invariants
├── pyproject.toml                # Python package manifest (`pknt`)
├── reports/
│   └── M0_M3_VERIFICATION_REPORT.md # Measured M0-M3 verification & telemetry report
├── specs/
│   ├── zk_opspec_v0_1.toml       # Goldilocks W8A16 scales, rounding, LogUp table pins
│   ├── otc_v0_1.schema.json      # Oracle Transcript Contract JSON schema
│   └── zkm_cc_v0_1.schema.json   # Claim Card Phase 0 + Phase 1 receipt schema
├── py/pknt/
│   ├── opspec/                   # Hashing (BLAKE3), LUT builder, M0 fixed-point block, Lane A
│   ├── oracle/                   # Torch-free Pydantic v2 OTC v0.1 + off-circuit CEGAR oracle loop
│   ├── compiler/                 # Lane B VPD int oracle + BW0-V4 QuantGate & LowRank-IR compiler
│   ├── bridge/                   # Top-k PCA + orthogonal Procrustes + R2/R3 swap + dark-memory prep
│   ├── fixtures/                 # Deterministic M0 single-layer SwiGLU + LUT generator
│   └── bw0/                      # Bitwise-0 three-lane differential harness & TraceFixer `bw0-bisect`
├── rs/
│   ├── Cargo.toml                # Rust workspace wired to Plonky3 0.8.0 (`p3-goldilocks`, `p3-whir`, `p3-blake3`, ...)
│   ├── pknt-ir/                  # Goldilocks lift, Euclidean rescale, LUT loader, BW0 dumper, Claim Card gates
│   ├── pknt-whir/                # Johnson-bound `p3-whir` PCS, BLAKE3 Merkle MMCS, host-RAM 1B codeword streamer
│   ├── pknt-circuit/             # Plonky3 Goldilocks M0 witness, `FactoredMatMul` sumcheck, Haböck LogUp, Phase 0/1 ZKM & narrow TraceFixer workflow ZK prover/verifier
│   └── pknt-cli/                 # `witness-dump`, `diff-traces`, `verify-card`, `prove`, `verify-proof`, `prove-workflow-receipt`, `verify-workflow-receipt`, `active-dark-memory-probe`, `stream-1b-budget`
└── tests/
    ├── fixtures/m0_swiglu_1l/    # Pre-generated pinned M0 weights, LUT bundle & _rowshuf0 tokens
    ├── test_bw0_m0.py            # M0 conformance test suite (9 tests)
    ├── test_m1_m2_m3_e2e.py      # End-to-end M1 + M2 + M3 integration & trust-boundary suite (5 tests)
    └── test_workflow_zk_receipt.py # Narrow TraceFixer workflow ZK receipt CLI & non-disclosure suite (2 tests)
```

## Quickstart (M0–M3 End-to-End Verification)

```bash
# 1. Install Python package (editable)
pip install -e ".[dev]"

# 2. Build & test Rust workspace (Plonky3 0.8.0 + Johnson-bound p3-whir + 5-case BW0-W3 tamper matrix + 1B streaming)
cd rs && cargo test --release && cargo build --release && cd ..

# 3. Run full three-lane BW0 differential conformance gate across B in [1, 2, 7, 16, 32]
python -m pknt.bw0.harness verify \
  --fixture-dir tests/fixtures/m0_swiglu_1l \
  --opspec specs/zk_opspec_v0_1.toml \
  --rust-bin rs/target/release/pknt-cli

# 4. Run TraceFixer-style divergence bisection between two trace dirs
python -m pknt.bw0.harness bisect \
  --lhs <ref_trace_dir> --rhs <actual_trace_dir> \
  --fixture-dir tests/fixtures/m0_swiglu_1l --opspec specs/zk_opspec_v0_1.toml

# 5. Generate & cryptographically verify a Phase 0 + Phase 1 ZKM-CC v0.1 proof (Passive or Tier-3 Active Dark Memory)
./rs/target/release/pknt-cli prove \
  --fixture-dir <calibrated_lowrank_ir_dir> \
  --opspec specs/zk_opspec_v0_1.toml \
  --out-dir out_proof --batch-size 2 --policy policy.json
./rs/target/release/pknt-cli verify-proof --proof out_proof/zkm_proof.bin --card out_proof/zkm_claim_card.json

# 6. Inspect canonical 1B dense host-RAM RS codeword streaming budget (<= 16 GiB VRAM)
./rs/target/release/pknt-cli stream-1b-budget

# 7. Prove & verify a narrow TraceFixer workflow ZK receipt without disclosing document contents
./rs/target/release/pknt-cli prove-workflow-receipt --input witness.json --out-dir out_wf_zk
./rs/target/release/pknt-cli verify-workflow-receipt \
  --proof out_wf_zk/workflow_zk_proof.bin \
  --card out_wf_zk/workflow_zk_receipt.json

# 8. Run complete Python test suite (M0 + M1–M3 + narrow TraceFixer workflow ZK receipt)
pytest -v
```

## Narrow TraceFixer Workflow ZK Receipt (`rs/pknt-circuit/src/workflow_zk.rs`)

For external workflow enforcement (TraceFixer's `bound_approval_export` BitAgent policy), `pknt-cli` also exposes `prove-workflow-receipt` and `verify-workflow-receipt` over the same Plonky3 `0.8.0` + Johnson-bound `p3-whir` ($\ge 100$-bit, $\rho_0 = 1/4$, $k_{\text{fold}} = 4$, 16-bit PoW, BLAKE3 Merkle) + Haböck LogUp stack:

- **What it proves:** A committed private bounded workflow trace (`N = 16` padded rows) satisfies initial state, exact transition semantics, active approval bound to the exact staged document and destination, `clock < approval_expires_at` (checked via packed Haböck LogUp u16 range proof ruling out Goldilocks wraparound), and `exported == 1` under the pinned `policy_sha256` — **without disclosing document contents or unsalted `doc_sha256`** (`document_contents_disclosed: false`).
- **What it explicitly does NOT prove:** Every emitted `WorkflowZkReceipt` sets `log_completeness_proven: false` and states that the proof does **not** establish that the host tool runner logged every external event or prevented unlogged side effects.

## Milestones (All Completed & Verified)

- **M0 (`BW0` Single-Block Parity — Verified):** 1-layer dense SwiGLU block (`d=256, d_ff=512, K=64, k=32, window_size=8`) achieving exact `diff_max == 0` across Lane A (`gpu-bi-fp`), Lane B (`vpd-oracle-int`), and Lane C (`zk-witness`), plus `bw0-bisect` divergence localization and `m=1` tensor-Freivalds R1-$\Delta$ over $\mathbb{F}_{p^2}$.
- **M1 (`FactoredMatMul` + Haböck LogUp + Johnson-Bound `p3-whir` Prover — Verified):** Wired Plonky3 `0.8.0` (`p3-goldilocks`, `p3-field`, `p3-challenger`, `p3-blake3`, `p3-merkle-tree`, `p3-sumcheck`, `p3-whir`) with split static/dynamic commitments ($\ge 100$-bit `SecurityAssumption::JohnsonBound`, $\rho_0 = 1/4$, $k_{\text{fold}} = 4$, 16-bit PoW grinding), unified `FactoredMatMul` sumcheck (VPD + Tinker KL0 LoRA), Haböck LogUp proofs for all three 65,536-entry nonlinear LUTs, R1-$\Delta$ / R2 / I2-$\Delta$ ($s_\Delta = 0$) / I2c proving, and cryptographic rejection across all 5 `BW0-W3` tamper cases.
- **M2 (SAELens / NNceptor CEGAR Loop & `BW0-V4` `QuantGate` — Verified):** Implemented off-circuit `py/pknt/oracle/cegar.py` emitting `_rowshuf0` Parquet shards (`pyarrow`) + 160-step carried PGD source banks + `otc/0.1` manifests driving $\Delta^l$ leakage under contract caps (`731 fp` Frobenius / `771 fp` activation), plus fail-closed `py/pknt/compiler/quant_gate.py` rejecting mixed-dtype checkpoints, NaN/Inf, `--attention-impl auto`, and non-`_rowshuf0` datasets.
- **M3 (Platonic Bridge R2/R3, Tier-3 `ACTIVE_DARK_MEMORY_PROBE`, & 1B Streaming — Verified):** Implemented `py/pknt/bridge/procrustes.py` (top-$k=256$ PCA + orthogonal Procrustes + fused $M_A$ + R2 orthonormality + R3 interventional swap calibration defeating the 5%-depth passive similarity trap), `ACTIVE_DARK_MEMORY_PROBE` (`TIER_3_ACTIVE_DARK_MEMORY`) proving/verification in `pknt-cli`, and `HostRamCodewordStreamer` in `rs/pknt-whir/src/streaming.rs` reducing a 1.07B-parameter static RS codeword from `32.0 GiB` unstreamed to `2.50 GiB` peak device working memory (6.4× under the `16 GiB` VRAM ceiling).
