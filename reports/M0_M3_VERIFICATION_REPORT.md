# PianoKeyNeckTie (`pknt`) M0–M3 End-to-End Verification Report

## Summary

All four milestones (**M0, M1, M2, M3**) of `PianoKeyNeckTie` (`ZKM-CC v0.1`) are implemented, cryptographically verified, and passing with zero regressions to the M0 Bitwise-0 (`BW0`) parity gate.

| Milestone | Scope | Verification Result |
| :--- | :--- | :--- |
| **M0 (`BW0` Baseline)** | 3-lane fixed-point parity (`gpu-bi-fp`, `vpd-oracle-int`, `zk-witness`), prefill-vs-KV-decode (`BW0-B2`), multi-doc sliding window (`BW0-B3`), prefix sharing (`BW0-V3`), TraceFixer `bw0-bisect` | `BW0_PASS` (`diff_max == 0`) across `B ∈ [1, 2, 7, 16, 32]`; `9/9` M0 pytest tests pass |
| **M1 (Plonky3 `0.8.0` + `p3-whir`)** | Goldilocks $\mathbb{F}_p / \mathbb{F}_{p^2}$ ($X^2 - 7$), BLAKE3 MMCS, Johnson-bound `p3-whir` ($\ge 100$-bit, $\rho_0 = 1/4$, $k_{\text{fold}} = 4$, 16-bit PoW), unified `FactoredMatMul` (VPD + Tinker KL0 LoRA), Haböck LogUp (SiLU, RMSNorm, Softmax), Phase 0 R1-$\Delta$ & R2, Phase 1 I2-$\Delta$ ($s_\Delta = 0$) & I2c, 5-case `BW0-W3` tamper matrix | `12/12` Rust release tests pass (`pknt-circuit` 5, `pknt-ir` 3, `pknt-whir` 4); all 5 `BW0-W3` tamper cases rejected cryptographically |
| **M2 (CEGAR Oracle & `QuantGate`)** | Off-circuit `py/pknt/oracle/cegar.py` (`otc/0.1`, `_rowshuf0` Parquet via `pyarrow`, 20→40→80→160 carried PGD ladder, SAELens/NNceptor/local hook backends) + `py/pknt/compiler/quant_gate.py` (`BW0-V4` mixed-dtype / NaN / `auto` / `_rowshuf0` fail-closed gate + VPD/LoRA LowRank-IR compiler) | 4-round CEGAR drove unrefined M0 $\Delta$ activation ratio from `10,909 fp` → `771 fp` (`7.71% <= 15%`), Frobenius ratio to `731 fp`, `QuantGate` drift `0 fp`, exact VPD faithfulness `err == 0` |
| **M3 (Platonic Bridge & 1B Streaming)** | `py/pknt/bridge/procrustes.py` ($k = 256$ PCA + orthogonal Procrustes + fused $M_A$ + R2 + R3 interventional swap calibration defeating 5%-depth passive trap), Tier-3 `ACTIVE_DARK_MEMORY_PROBE` in `pknt-cli`, `HostRamCodewordStreamer` in `rs/pknt-whir/src/streaming.rs` | `k=256` R2 `orth_err <= 50 fp`, R3 causal swap `>= 9500 fp` while nullspace/passive trap rejected (`< 2000 fp`); Tier-3 probe proved & verified (`max_logit_shift = 588,049`); 1.07B dense RS codeword streamed at `2.50 GiB` peak working memory (`<= 16 GiB` VRAM) |

## Measured Cryptographic & Performance Telemetry

Captured on `pknt-cli` (`release` profile, Plonky3 `0.8.0` with `p3-whir/parallel`, `SecurityAssumption::JohnsonBound`, `security_level = 100`, `initial_rate_inv = 4`, `folding_factor = 4`, `pow_bits = 16`, BLAKE3 Merkle commitments):

| Metric | Passive Audit (`TIER_2_CAUSAL_STATISTICAL`) | Active Dark Memory (`TIER_3_ACTIVE_DARK_MEMORY`) |
| :--- | ---: | ---: |
| Proving time (`prove_ms`) | 12,442 ms | 12,934 ms |
| Verification time (`verify_ms`) | 517 ms | 386 ms |
| Serialized proof bundle (`zkm_proof.bin`) | 574,225 B (~561 KiB) | 574,498 B (~561 KiB) |
| `delta_activation_ratio_fp` (cap `1500`) | 722 fp (7.22%) | 722 fp (7.22%) |
| `nullspace_energy_ratio_fp` (cap `2000`) | 0 fp (0.00%) | 0 fp (0.00%) |
| `orthogonality_error_fp` (cap `50`) | 0 fp (0.00%) | 0 fp (0.00%) |
| `active_dark_memory_max_logit_shift` | N/A | 588,049 |

### M0 Canonical Digests (`BW0_PASS`)

- `fixture_digest`: `0x66b9692bc48b2b39d90eb2154b0dc4e967ddbf2ce6f717257a1e3dee76e004f8`
- `opspec_lut_digest`: `0x101cbc657b449ffdfa186e409e08e88d1d116457f4afd44d195fb1496a64fb7a`
- `lanes`: `["gpu-bi-fp", "vpd-oracle-int", "zk-witness"]` across `batch_sizes = [1, 2, 7, 16, 32]`, `mode = "PREFILL_PLUS_ABLATED_SUFFIX"`

### M3 1B Dense Transformer Host-RAM Streaming Budget (`pknt-cli stream-1b-budget`)

| Field | Value |
| :--- | ---: |
| `model_name` | `dense-1b-swiglu-32l` |
| `total_params` | 1,073,741,824 (32 slabs × 2^25) |
| `initial_rate_inv` ($\rho_0^{-1}$) | 4 |
| `unstreamed_rs_codeword_bytes` | 34,359,738,368 B (32.00 GiB — exceeds 16 GiB VRAM) |
| `per_slab_rs_codeword_bytes` | 1,073,741,824 B (1.00 GiB) |
| `per_slab_merkle_tree_bytes` | 536,870,912 B (0.50 GiB) |
| `dynamic_phase1_headroom_bytes` | 1,073,741,824 B (1.00 GiB) |
| `peak_device_working_bytes` | 2,684,354,560 B (**2.50 GiB**) |
| `device_vram_limit_bytes` | 17,179,869,184 B (16.00 GiB) |
| `fits_within_vram_budget` | **`true`** (6.4× headroom) |

## Negative Security & Trust-Boundary Verification

- **Trust boundary:** Static audit verifies zero `sae_lens` or `transformer_lens` references inside `rs/pknt-circuit` or `rs/pknt-whir`.
- **`BW0-W3` 5-case cryptographic tamper matrix (all rejected fail-closed):**
  1. Witness activation / dynamic WHIR opening LSB flip
  2. Dictionary substitution (`W_down` tamper and R1-$\Delta$ evaluation tamper)
  3. Haböck LogUp LUT tamper (corrupted SiLU lookup claim / query)
  4. Ablation bypass (`forced_delta_source_zero = false` and spliced PGD row index)
  5. Claim Card / WHIR tamper (`capacity_bound` downgrade, R3 swap rate below threshold, raw WHIR STIR proof byte flip)
- **`BW0-V4` `QuantGate` fail-closed rejections:** Mixed float dtypes (`float16` + `float32`), `NaN`/`Inf`, `--attention-impl auto`, and non-`_rowshuf0` dataset references all rejected with typed `QuantGateError` codes.
- **Unrefined high-$\Delta$ fail-closed rejection:** Attempting to prove the unrefined random M0 fixture (`r_delta = 1.0909 > 1.0`) is rejected on `phase1.i2b_delta_cap` until CEGAR refinement brings $\Delta$ below cap.
