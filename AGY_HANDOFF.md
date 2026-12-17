# AGY Handoff Brief — MoralityLabAI/PianoKeyNeckTie

This archive bootstraps **M0** of `PianoKeyNeckTie` (`pknt`), a standardized ZK-MechInterp proving stack built around four frozen seams:

1. **`specs/zk_opspec_v0_1.toml` (Goldilocks W8A16 Determinism):**
   - Base field: Goldilocks $p = 2^{64} - 2^{32} + 1$, challenge extension $\mathbb{F}_{p^2} = \mathbb{F}_p[X]/(X^2 - 7)$ ($\approx 128$-bit security).
   - Strict accumulator headroom: $|v| \le 2^{50}$ everywhere before modular lift (`BW0-A1`).
   - Exact rounding rule: `round_half_up_euclid` (`(y_acc + (1 << (s-1))) >> s` with LogUp remainder $r \in [0, 2^s - 1]$).
   - Softmax normalization: exact Euclidean division `(ctx_num + (denom >> 1)) // denom` (`div_euclid` in Rust) for positive `denom`.
   - Attention mask: strict `s <= t && (t - s) < window_size && doc_ids[s] == doc_ids[t]` (prevents the KL0 FlashAttention `window_size` off-by-one bug).

2. **`py/pknt/oracle/otc.py` & `specs/otc_v0_1.schema.json` (SAELens Interactive Oracle Contract):**
   - SAELens acts strictly as an untrusted off-circuit CEGAR oracle that mines focused `_rowshuf0` Parquet shards and carried PGD adversarial sources (`source_shape: c`).
   - **NEVER** import `sae_lens` or arithmetize SAE encoders/decoders inside `rs/pknt-circuit` or `rs/pknt-whir`.

3. **VPD Parameter Faithfulness & $\Delta$-Leakage Closure (Predicates R1-$\Delta$ and I2-$\Delta$):**
   - Exact identity: $\sum_{c=0}^{K-1} U_{c,a} V_{c,b} + \Delta_{a,b} = 2^{12} W_{\text{down}}[a,b]$.
   - Phase 0 R1-$\Delta$ checks this with $m = 1$ tensor-point multilinear Freivalds over Goldilocks $\mathbb{F}_{p^2}$ (`rs/pknt-circuit/src/lib.rs`).
   - Phase 1 I2-$\Delta$ MUST deterministically clamp $s_\Delta = 0$ in the ablated suffix pass and verify both `verify_delta_activation_cap` and `verify_nullspace_bound` (conservative Pythagoras).

4. **Non-Negotiable Engineering Guardrails:**
   - Never add test-only branches or flags to production forward paths (`BW0` runs unmodified production paths).
   - Reject `--attention-impl auto` everywhere (require explicit `flash` or `xla`).
   - Do not narrow LM-head dot products before logit comparison or `argmax` (`BW0-B4`).
   - Every PR must keep `python -m pknt.bw0.harness verify` at exact `diff_max == 0` across Lanes A, B-int, and C.

## Immediate Next Tasks for AGY

1. **Verify M0 Green on Target Machine:**
   - Run `pip install -e ".[dev]"`, `cd rs && cargo test && cargo build --release`, and `python -m pknt.fixtures.gen_m0 --out-dir tests/fixtures/m0_swiglu_1l`.
   - Run `python -m pknt.bw0.harness verify --fixture-dir tests/fixtures/m0_swiglu_1l --opspec specs/zk_opspec_v0_1.toml --rust-bin rs/target/release/pknt-cli`.
   - Confirm `BW0_PASS` across batch sizes `[1, 2, 7, 16, 32]`, prefill-vs-KV-decode parity (`BW0-B2`), and prefix-sharing parity (`BW0-V3`).
2. **M1 — Plonky3 + `whir-p3` Prover Integration:**
   - Add `p3-goldilocks`, `p3-field`, `p3-challenger`, and `whir-p3` dependencies to `rs/pknt-circuit` and `rs/pknt-whir`.
   - Replace the M0 BLAKE3 Merkle placeholder for `trace_checkpoint_root` with the split static/dynamic Johnson-bound `whir-p3` commitment ($\rho_0 = 1/4, k_{\text{fold}} = 4$, 16-bit PoW grinding).
   - Implement the unified `FactoredMatMul` sumcheck gadget serving both VPD factors $(U, V)$ and Tinker LoRA adapters $(A, B)$, plus LogUp multiplicity proofs against `lut_bundle_v0_1.bin`.
   - Wire the 5-case negative tamper matrix (`BW0-W3`) to assert full cryptographic `whir-p3` verifier rejection.
3. **M2 — SAELens CEGAR Miner & `param-decomp` Export:**
   - Implement `py/pknt/oracle/cegar.py` to query SAELens on target hooks, emit `_rowshuf0` Parquet shards + `row_shuffle.json`, and validate via `OracleTranscriptContract`.
   - Implement `BW0-V4` (`QuantGate`) comparing native JAX `param-decomp` checkpoints against quantized `LowRank-IR` exports, rejecting mixed-dtype checkpoints.
4. **M3 — Platonic Bridge R2/R3 & 1B Codeword Streaming:**
   - Implement `py/pknt/bridge/procrustes.py` (top-$k=256$ PCA + orthogonal Procrustes + interventional swap calibration R3).
   - Add host-RAM layer streaming for the static weight Reed-Solomon codeword in `rs/pknt-whir` so 1B dense proving stays under 16 GB VRAM.
