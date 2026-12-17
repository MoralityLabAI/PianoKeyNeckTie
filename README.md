# PianoKeyNeckTie (`pknt`)

Standardized Zero-Knowledge Mechanistic Interpretability (`ZKM-CC v0.1`) tying deterministic fixed-point GPU execution, Goodfire parameter decomposition (VPD), Tinker KL0 low-rank adaptation, and Platonic coordinate bridges into a single Plonky3 / `whir-p3` proving stack.

## Architecture

`PianoKeyNeckTie` splits exploratory interpretability from finite-field proving at two strict boundaries:

1. **Interactive Oracle Boundary (`OTC v0.1`):** SAELens runs strictly off-circuit as an untrusted CEGAR oracle to focus concept evals, mine contrastive `_rowshuf0` Parquet shards, and harvest worst-case PGD adversarial sources. No SAE runtime code enters the ZK circuit.
2. **Unified Low-Rank Prover Seam (`LowRank-IR` + `ZK-OpSpec`):** Goodfire `param-decomp` rank-one factors $(u_i, v_i)$, explicit residual matrices $\Delta^l$, Tinker KL0 LoRA adapters $(A, B)$, and frozen Platonic Procrustes bridges $(P_k, R, M_A)$ compile into one fixed-point container checked for bitwise-zero (`BW0`) parity before proving.

| Seam | Contract | Producer | Consumer | Non-Negotiable Invariant |
| :--- | :--- | :--- | :--- | :--- |
| **Determinism** | `specs/zk_opspec_v0_1.toml` | `py/pknt/opspec` | Batch-invariant GPU + `rs/pknt-circuit` | `diff_max == 0` across GPU, VPD int oracle, and Rust witness generator (`BW0`). |
| **Oracle Handoff** | `specs/otc_v0_1.schema.json` | `py/pknt/oracle` (SAELens) | `param-decomp` + Phase 0 | Immutable `_rowshuf0` shard Merkle roots and carried PGD source bank; zero SAE code in ZK. |
| **Unified Weights** | `LowRank-IR` | `py/pknt/compiler` | `rs/pknt-whir` | Single factored format for VPD $(u_i, v_i)$, Tinker LoRA $(A, B)$, and audited $\Delta^l$. |
| **Attestation** | `specs/zkm_cc_v0_1.schema.json` | `rs/pknt-cli` | External / on-chain verifier | Phase 0 freezes $T_A$ and R3 swap rate before Phase 1 audits execute with forced $s_\Delta = 0$. |

## Repository Layout

```text
PianoKeyNeckTie/
├── AGY_HANDOFF.md                # Direct implementation brief & invariants for coding agents
├── pyproject.toml                # Python package manifest (`pknt`)
├── specs/
│   ├── zk_opspec_v0_1.toml       # Goldilocks W8A16 scales, rounding, LogUp table pins
│   ├── otc_v0_1.schema.json      # Oracle Transcript Contract JSON schema
│   └── zkm_cc_v0_1.schema.json   # Claim Card Phase 0 + Phase 1 receipt schema
├── py/pknt/
│   ├── opspec/                   # Hashing (BLAKE3), LUT builder, M0 fixed-point block, Lane A
│   ├── oracle/                   # Torch-free Pydantic v2 OTC v0.1 contract schema
│   ├── compiler/                 # Lane B (param-decomp VPD int oracle, fail-closed checks)
│   ├── fixtures/                 # Deterministic M0 single-layer SwiGLU + LUT generator
│   └── bw0/                      # Bitwise-0 three-lane differential conformance harness
├── rs/
│   ├── Cargo.toml                # Rust workspace (pknt-ir, pknt-circuit, pknt-whir, pknt-cli)
│   ├── pknt-ir/                  # Goldilocks lift, Euclidean rescale, LUT loader, BW0 dumper
│   ├── pknt-circuit/             # Goldilocks F_p / F_{p^2} M0 witness + R1-Delta tensor-Freivalds
│   ├── pknt-whir/                # Deterministic TraceChallenger + Johnson-bound WHIR config
│   └── pknt-cli/                 # `witness-dump`, `diff-traces`, `verify-card`
└── tests/
    ├── fixtures/m0_swiglu_1l/    # Pre-generated pinned M0 weights, LUT bundle & _rowshuf0 tokens
    └── test_bw0_m0.py            # End-to-end M0 conformance test suite
```

## Quickstart (M0 End-to-End BW0 Gate)

```bash
# 1. Install Python package (editable)
pip install -e ".[dev]"

# 2. Build Rust workspace (Lane C: Goldilocks witness + R1-Delta tensor-Freivalds)
cd rs && cargo test && cargo build --release && cd ..

# 3. Generate (or verify) the deterministic M0 fixture
python -m pknt.fixtures.gen_m0 --out-dir tests/fixtures/m0_swiglu_1l

# 4. Run full three-lane BW0 differential conformance gate across B in [1, 2, 7, 16, 32]
python -m pknt.bw0.harness verify \
  --fixture-dir tests/fixtures/m0_swiglu_1l \
  --opspec specs/zk_opspec_v0_1.toml \
  --rust-bin rs/target/release/pknt-cli

# 5. Run unit + BW0 test suite (including prefill-vs-KV-decode, sliding window, and negative tamper)
pytest -v tests/test_bw0_m0.py
```

## Milestones

- **M0 (`BW0` Single-Block Parity — Bootstrapped Here):** 1-layer dense SwiGLU block (`d=256, d_ff=512, K=64, k=32, window_size=8`) achieving `diff_max == 0` across Lane A (`gpu-bi-fp`), Lane B (`vpd-oracle-int`), and Lane C (`zk-witness`), plus `m=1` tensor-Freivalds R1-$\Delta$ over $\mathbb{F}_{p^2}$.
- **M1 (FactoredMatMul + `whir-p3` Prover):** Wire Plonky3 sumcheck gadgets (`FactoredMatMul`, R1-$\Delta$, I2-$\Delta$ suffix prover, LogUp multiplicity verification) to Johnson-bound `whir-p3` commitments.
- **M2 (SAELens CEGAR Loop):** Wire `py/pknt/oracle` to mine contrastive `_rowshuf0` Parquet shards and 160-step carried PGD banks, driving $\Delta^l$ activation leakage under contract cap.
- **M3 (Platonic Bridge + 1B Streaming):** Add R2 orthogonality sumcheck, R3 interventional swap calibration (`k=256`), and host-RAM streaming for the static weight Reed-Solomon codeword on 16 GB VRAM workstations.
