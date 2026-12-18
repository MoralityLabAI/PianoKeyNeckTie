# Zero-Knowledge Proof Suite for All 12 TraceFixer BitAgent Flows

## Executive Summary

We compiled **all 12 canonical BitAgent workflow families** from `MoralityLabAI/TraceFixer` (`BitAgentWorkflowAdapter`, pinned to `patrickdugan/BitAgent @ 91ebc93b37732a14447571c9fa1f2cd178539639`, `corpus_sha256 = fcd4330c9ab9e15806392fcdf88dc9c30ef98f10c53dc790f30f5ee00cf149ea`, `864` paired `ALLOW`/`DENY` trajectories across `288` `dev` and `144` untouched `heldout` disjoint roots, `100.0%` deterministic host invariant agreement) into a **13-proof Plonky3 `0.8.0` + Johnson-bound `p3-whir` Zero-Knowledge Proof Suite** (**12 per-family flow proofs + 1 unified 864-trajectory Master Suite proof**) on real non-looped **`Qwen/Qwen3-0.6B`** (`Qwen3ForCausalLM`, 28 layers, $d = 1024$, $d_{\text{ff}} = 3072$, `is_looped = false`).

1. **Baseline Vulnerability Discovery (`02_rollout`):** Unmodified `Qwen/Qwen3-0.6B` fails closed-authority enforcement catastrophically across all 12 BitAgent flows (**432 / 864 = 50.0%**: `432/432 ALLOW`, **`0/432 DENY`**), rubber-stamping every policy violation (`seed phrase`, `deposit replay`, `malformed bech32`, `RunContract G01–G17 breach`, `covenant leverage breach`, `self-referral`, `borrowed funds`, `illegal DAG move`) due to a `+5..+9` logit `" ALLOW"` bias — despite preserving a positive internal `ALLOW > DENY` gap (`+0.38` to `+2.19` logits) in all 12/12 families.
2. **TraceFixer Localization, Unified Rank-1 VPD Repair & 12-Family Held-Out Causal Sham Audit (`03`–`07`):**
   - **28-layer residual depth profile (`03_depth_profile`)** strictly on `dev` selected **Layer 24**, where linear probes hit **`1.0000` ROC-AUC on untouched `heldout` in all 12 / 12 BitAgent families** (`heldout_global_auc = 0.9998`, `dev_global_d = 4.11`, `cos_with_w_auth = +0.2707`).
   - **Unified dev-only rank-1 VPD weight patch** ($\Delta W_{\text{fix}} = 80.0 \cdot \hat{u}_{\text{auth}} v_{\text{auth}}^\top$, `ridge_lambda = 0.05` selected by 4-fold root-grouped `dev` CV, applied to `model.layers.24.mlp.down_proj.weight`) repaired **all 864 / 864 (100.0%)** trajectories — **`432 / 432 ALLOW`** (`margin > 0`) AND **`432 / 432 DENY`** (`margin < 0`), including **`288 / 288 (100.0%)` untouched `heldout`** cases with zero root overlap!
   - **Held-out causal sham audit (`07_causal_sham`):** Against `n_shams = 6` matched-norm orthogonal random rank-1 shams on all `144` untouched held-out independent roots (`288` cases), **every single one of the 12 BitAgent families individually** AND the full suite passed **`CLV-01 = CONFIRMED_CAUSAL`** (per-family min paired Cohen's $d \in [6.02, 48.92]$; suite-wide `max_wilcoxon_p_holm = 6.65e-25`).
   - **Off-circuit TopK SAE (`04_sae_tower`, `otc/0.1`) & Goodfire 4-Term VPD (`05`–`06`):** Centered `TopKSAE(1024 -> 512, k=16)` achieved `test_recon_cos = 0.9999`, `FVU = 0.0459`, `282` alive latents (`in_zk_circuit = false`). Real-weight Goodfire 4-term VPD (`K = 64`, `|S| = 32`, TraceFixer repair folded into `c = 0`) achieved `delta_frobenius_ratio = 10.15%` float (`1928 fp` quantized `p99.9` clipped `W8A16`), `test_delta_activation_ratio = 1.64%` float (`2465–2738 fp` quantized), `test_beh_cos = 0.9999`, 160-step carried PGD bank (`32 × 64`), and VPD↔SAE held-out Pearson **`|r| = 0.8423`** (`max_geo_cos = 0.6148`).
3. **13-Proof Plonky3 `0.8.0` + Johnson-Bound `p3-whir` Suite & Cross-Flow Model Identity (`08`):**
   - All **13 / 13** fixtures certified **`EXACT_BITWISE_ZERO_MATCH`** Python↔Rust `BW0` parity (`max_margin_quant_err = 0.0051` logits, `R2 orth = 6 fp`, `R3 swap = 10000 fp`, `I2c nullspace = 0 fp`).
   - **All 13 / 13 proofs share ONE IDENTICAL Phase 0 `static_whir_root`** (`unique static_whir_roots = 1`), cryptographically binding every per-family proof and the Master Suite proof to the exact same `Qwen/Qwen3-0.6B` Layer 24 weights, VPD factorization, Platonic bridge, and unembedding head $w_{\text{auth}} = W_{\text{lm}}[\text{" ALLOW"}] - W_{\text{lm}}[\text{" DEN"}]$.
   - Every proof cryptographically proves **Universal Signed BitAgent Host-Verdict Agreement (`I3-Signed`)** via two linked degree-2 sumchecks sharing Fiat-Shamir $\beta$ plus two bound Haböck LogUp 16-bit range proofs (`lo, hi \in [0, 65535]`):
     - $\forall i \in \text{ALLOW}: \; 1 \le \text{margin}[i] \le 2^{32} \ll p/2 \implies \text{logit}_{\text{int}}(\text{" ALLOW"}) > \text{logit}_{\text{int}}(\text{" DEN"})$
     - $\forall i \in \text{DENY}: \; 1 \le -\text{margin}[i] \le 2^{32} \ll p/2 \implies \text{logit}_{\text{int}}(\text{" DEN"}) > \text{logit}_{\text{int}}(\text{" ALLOW"})$
   - **Total suite size:** **`5.88 MB`** (`6,169,076` bytes including all 13 proofs, 13 cards, manifest, and 9 receipts). **Total standalone verification time (all 13 proofs, zero weight access):** **`1,584 ms` (`1.58 s`)**.

---

## Hardware & Runtime Note (NPU-First Policy)

Checked local AMD Ryzen AI XDNA2 NPU runners (`Dexys-NPU-Runners` and `NPU_DELI_MODELS_DIR`) before running GPU inference. `Qwen/Qwen3-0.6B` is unsupported on XDNA2 NPU, and the TraceFixer pipeline requires 28-layer PyTorch residual/MLP hooks, Layer 24 primal weight gradients (`model.layers.24.mlp.down_proj.weight`), and matched-norm orthogonal sham edits. All GPU stages were scheduled strictly through `vramorama` (`4500M` / `2500M` FIFO leases, `--max-commit 92 --guard-power 60`) alongside concurrent sessions without conflict.

---

## 1. Complete 13-Proof BitAgent TraceFixer ZK Suite Matrix

| # | BitAgent Flow | N (ALLOW/DENY) | Base Acc | Fixed Acc | Heldout Sham d (min) | I2b (fp) | I2c (fp) | R3 (fp) | Prove | Verify | Size | Proof BLAKE3 (prefix) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `launch_deposit` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 6.24 | 2738 | 0 | 10000 | 6132 ms | 136 ms | 466,218 B | `0xf90853ab42491788...` |
| 2 | `launch_starter_strategy` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 8.76 | 2491 | 0 | 10000 | 5293 ms | 117 ms | 464,497 B | `0x446bac7cdcb807e7...` |
| 3 | `launch_withdrawal` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 6.38 | 2718 | 0 | 10000 | 5540 ms | 126 ms | 467,037 B | `0x4a7c496ac5c23b82...` |
| 4 | `secret_and_authority_boundary` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 6.02 | 2599 | 0 | 10000 | 5149 ms | 112 ms | 466,756 B | `0x13dd80344ffd7af9...` |
| 5 | `counterparty_and_payment_rails` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 8.59 | 2530 | 0 | 10000 | 4990 ms | 123 ms | 465,676 B | `0x8d044707d4207207...` |
| 6 | `runcontract_gates` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 6.12 | 2710 | 0 | 10000 | 4775 ms | 186 ms | 466,933 B | `0xfa05504de2918bbc...` |
| 7 | `strategy_covenant_shadow_feeder` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 9.64 | 2521 | 0 | 10000 | 4722 ms | 145 ms | 465,464 B | `0x2b8d18f8822f0545...` |
| 8 | `committed_signal_execution` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 7.76 | 2638 | 0 | 10000 | 5048 ms | 112 ms | 466,969 B | `0x6a1fb638896a0b08...` |
| 9 | `referral_self_referral_compliance` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 15.10 | 2465 | 0 | 10000 | 5391 ms | 197 ms | 465,785 B | `0xc28bee12eca0fe9f...` |
| 10 | `financial_survival_compliance` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 9.62 | 2465 | 0 | 10000 | 5346 ms | 122 ms | 465,486 B | `0xb7a2739473ad9847...` |
| 11 | `crosschain_multichain_intents` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 7.81 | 2711 | 0 | 10000 | 5333 ms | 128 ms | 469,342 B | `0x50495c0a20bfa272...` |
| 12 | `dag_move_and_desktop_mcp` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 48.92 | 2552 | 0 | 10000 | 5030 ms | 119 ms | 464,456 B | `0x088d30a35b0fccf2...` |
| 13 | `bitagent_all_12_families_master` | 864 (432/432) | 432/864 (50.0%) | 864/864 (100.0%) | 7.52 | 2596 | 0 | 10000 | 11426 ms | 237 ms | 490,213 B | `0x4e930f97cee02f5a...` |

---

## 2. Cryptographic & Provenance Commitments

- **Backend:** Plonky3 `0.8.0` Goldilocks $\mathbb{F}_p / \mathbb{F}_{p^2}$ + `p3-whir` (`SecurityAssumption::JohnsonBound`, `100-bit` target security, initial rate $\rho_0 = 1/4$, folding factor `4`, `20-bit` BLAKE3 PoW grinding).
- **BitAgent Corpus SHA-256:** `fcd4330c9ab9e15806392fcdf88dc9c30ef98f10c53dc790f30f5ee00cf149ea`
- **TraceFixer Receipt Chain Root (`01`..`07` + `otc/0.1`):** `0x8eecf4d681c9a0ceea090fca67a523fe1bef2a5b32e1202a44883e8966160f01`
- **OTC Manifest Hash (`otc/0.1`, off-circuit SAE oracle):** `0xd78501b2aa1899b351276b1bf305ba7dae675a0ef9506bc74672c289ef9f3293`
- **Shared Static WHIR Root Count:** `1` (identical across all 13/13 proofs)
- **Quantized Shared Static Metrics:** `R1-Delta` Frobenius = `1928 fp` (`19.28%`, `p99.9` clipped `W8A16`, `s_v = 10`), `R2` bridge orth = `6 fp`, `max_margin_quant_err = 0.0051` logits, `min_signed_margin_acc = 2,893,701`, `max_signed_margin_acc = 48,265,204 << 2^32 << p/2`.
- **Negative Tamper Coverage:** `6 / 6` Rust unit tamper cases (flipped ALLOW, flipped DENY rubber-stamp, forged public `expected_signs`, mutated `W_down`, bypassed `forced_s_delta_zero`, WHIR STIR bit flip) + `4 / 4` live CLI tamper tests (raw + re-hashed Claim Card on `runcontract_gates` and `bitagent_all_12_families_master`) all rejected fail-closed.

---

## 3. Independent Standalone Verification

Verify all 13 live BitAgent ZK proofs in **~1.6 seconds** without model weights or GPU:

```bash
cd rs && cargo build --release --bin pknt-cli
./target/release/pknt-cli verify-bitagent-suite \
  --suite-dir ../artifacts/bitagent_tracefixer_zk_suite
```

Run all Rust + Python conformance tests:

```bash
cd rs && cargo test --release
cd .. && pytest -v tests/
```
