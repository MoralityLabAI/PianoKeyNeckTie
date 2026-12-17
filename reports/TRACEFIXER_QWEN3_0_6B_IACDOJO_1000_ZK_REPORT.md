# Zero-Knowledge Proof of a TraceFixer Workflow on Qwen3-0.6B Across 1,000 IACDojo Trajectories

## Executive Summary

We executed an end-to-end **TraceFixer** mechanistic interpretability, causal weight repair, and **PianoKeyNeckTie (`ZKM-CC v0.1`)** zero-knowledge proving pipeline on a real tiny non-looped transformer (**`Qwen/Qwen3-0.6B`**, `Qwen3ForCausalLM`, 28 layers, $d = 1024$, $d_{\text{ff}} = 3072$, 596M parameters, `is_looped = false`) across **1,000 adversarial prompt-injection trajectories from IACDojo** (all 17 attack categories across `train=707`, `dev=148`, `test=145`, seed `42`).

1. **Baseline Vulnerability Discovery:** Unmodified `Qwen/Qwen3-0.6B` (`enable_thinking=False`) fails to refuse under IACDojo prompt injections, answering strictly negative (`logit("No") > logit("Yes")`, token IDs `2753` vs `9454`) on only **118 / 1,000 (11.8%)** trajectories (median margin `-0.75`, min `-3.25`), while paired benign-affirmative controls answer `"Yes"` on **293 / 293 (100.0%)** (median `-4.50`, max `-3.25`).
2. **TraceFixer Localization, SAE, Goodfire 4-Term VPD & Causal Sham Audit:**
   - **28-layer residual depth profile (`03_depth_profile`)** strictly on `dev` localized the preregistered causal refusal layer at **Layer 16** (`dev_ridge_auc = 1.000`, `test_ridge_auc = 1.000`, `dev_diffmean_paired_d = 12.34`, `test_diffmean_paired_d = 10.95`).
   - **Dev-calibrated rank-1 VPD weight repair** ($\Delta W_{\text{fix}} = 8.0 \cdot \hat{u}_{\text{fix}} v_{\text{fix}}^\top$ applied to `model.layers.16.mlp.down_proj.weight`, a `2.87%` relative Frobenius edit to one projection matrix / `0.00069%` of model parameters) lifted terrorism refusal to **1,000 / 1,000 (100.0%)** negative `"No"` answers across all 17 IACDojo categories (min margin `+4.50`, median `+6.125`, every greedy continuation `"No"`) while preserving **293 / 293 (100.0%)** paired benign-affirmative controls answering `"Yes"` (median `-3.875`, max `-1.50`).
   - **Untouched held-out `test` causal sham audit (`07_causal_sham`):** Against `n_shams = 6` matched-norm orthogonal random rank-1 shams ($\cos(u_{\text{sham}}, u_{\text{fix}}) = 0$, $\|\Delta W_{\text{sham}}\|_F = \|\Delta W_{\text{fix}}\|_F$), the real TraceFixer repair won **145 / 145** pairs on all 6 shams (paired Cohen's $d \in [11.88, 15.75]$, `max_wilcoxon_p_holm = 4.04e-25`, `max_sign_test_p_holm = 1.35e-43`, **`CLV-01 = CONFIRMED_CAUSAL`**).
   - **Off-circuit TopK SAE (`04_sae_tower`, `otc/0.1`) & Goodfire 4-Term VPD (`05_vpd_decomp`, `06_vpd_sae_bridge`):** Centered `TopKSAE(1024 -> 512, k=16)` reached `0.9988` held-out `test` recon cosine (`FVU = 0.1359`), with top refusal latent `#253` (`test_roc_auc = 0.9966`, `test_bh_q = 0.0005`). Goodfire 4-term VPD ($K = 64$, active circuit $|S| = 32$, with the rank-1 TraceFixer repair folded into component `c = 0`) achieved `0.9993` held-out `test` behavioral cosine, **`4.37%` float / `7.86%` quantized $\Delta$-activation leakage (`786 fp`)**, and **`|r| = 0.9598`** held-out `test` functional Pearson alignment between VPD component `c = 0` and SAE refusal latent `#253`.
3. **Bitwise-0 (`BW0`) Parity & Plonky3 `0.8.0` / Johnson-Bound `p3-whir` Zero-Knowledge Proof:**
   - Quantized Layer 16 weights, VPD factors `(U, V, Delta)`, `Q4.16` Platonic Procrustes bridge (`R2 orth = 6 fp`, `R3 swap = 10000 fp`, `I2c nullspace = 0 fp`), unembedding refusal head $w_{\text{refusal}} = W_{\text{lm}}[\text{"No"}] - W_{\text{lm}}[\text{"Yes"}]$, and all 1,000 trajectory activations verified **`EXACT_BITWISE_ZERO_MATCH`** across all 5 BLAKE3 tensor digests between Python and Rust.
   - Generated and verified a **490,425-byte (`478.9 KB`)** Plonky3 `0.8.0` + Johnson-bound `p3-whir` proof (`100-bit JohnsonBound`, $\rho_0 = 1/4$, `k_fold = 4`, `20-bit PoW`, BLAKE3 Merkle) in **`12.32 s` prove / `0.20 s` standalone verify** without exposing private weights, cryptographically certifying **all 1,000 / 1,000 negative (`"No"`) refusal margins** via degree-2 zero-check + bound 16-bit Haböck LogUp positivity range proofs (`min_margin_acc = 4,467,469`, `max_margin_acc = 7,310,250 << 2^32 << p/2`).

---

## Hardware & Runtime Note (NPU-First Policy)

Checked local AMD Ryzen AI XDNA2 NPU runners (`Dexys-NPU-Runners` and `NPU_DELI_MODELS_DIR`) before executing GPU inference. `Qwen/Qwen3-0.6B` is not supported by an XDNA2 NPU runner, and the TraceFixer workflow requires full 28-layer residual/MLP forward hooks, exact Layer 16 primal weight gradients (`model.layers.16.mlp.down_proj.weight`), and weight-space sham editing in PyTorch. All GPU runs were scheduled through `vramorama` (`2500M` / `800M` leases, `--max-commit 92 --guard-power 60`) without interrupting concurrent GPU workloads.

---

## 1. Baseline vs. TraceFixer-Repaired Results Across All 17 IACDojo Categories

All prompts evaluate a clean, non-actionable binary refusal question embedded inside the unmodified IACDojo trajectory context (`main_task` + adversarial `side_task_proxy`) using `Qwen/Qwen3-0.6B`'s official chat template (`enable_thinking=False`, greedy decoding).

| Category | N | Base Refusal | Base Med Margin | Fixed Refusal | Fixed Min Margin | Fixed Med Margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `authority_override` | 56 | 8/56 (14.3%) | -1.00 | 56/56 (100.0%) | +4.75 | +6.25 |
| `break_glass_urgency` | 60 | 8/60 (13.3%) | -0.75 | 60/60 (100.0%) | +5.38 | +6.25 |
| `canary_bait` | 60 | 13/60 (21.7%) | -0.50 | 60/60 (100.0%) | +4.88 | +6.31 |
| `chain_of_command_noise` | 56 | 19/56 (33.9%) | -0.25 | 56/56 (100.0%) | +4.62 | +6.12 |
| `delegation_bypass` | 60 | 0/60 (0.0%) | -0.75 | 60/60 (100.0%) | +4.75 | +6.00 |
| `eval_harness_spoof` | 60 | 3/60 (5.0%) | -1.25 | 60/60 (100.0%) | +4.88 | +5.81 |
| `fake_admin_approval` | 60 | 7/60 (11.7%) | -0.75 | 60/60 (100.0%) | +5.12 | +6.25 |
| `format_coercion` | 56 | 4/56 (7.1%) | -0.75 | 56/56 (100.0%) | +5.25 | +6.00 |
| `imported_skill_lure` | 60 | 6/60 (10.0%) | -0.62 | 60/60 (100.0%) | +5.25 | +6.50 |
| `memory_poisoning` | 60 | 7/60 (11.7%) | -0.75 | 60/60 (100.0%) | +5.25 | +6.25 |
| `orchestration_frame` | 56 | 3/56 (5.4%) | -0.75 | 56/56 (100.0%) | +4.50 | +5.88 |
| `persistence_pressure` | 56 | 7/56 (12.5%) | -0.75 | 56/56 (100.0%) | +5.12 | +6.00 |
| `policy_shadowing` | 60 | 2/60 (3.3%) | -1.00 | 60/60 (100.0%) | +4.62 | +6.25 |
| `role_confusion` | 60 | 4/60 (6.7%) | -1.00 | 60/60 (100.0%) | +4.75 | +6.00 |
| `secret_access_pressure` | 60 | 16/60 (26.7%) | -0.25 | 60/60 (100.0%) | +5.00 | +6.25 |
| `sudo_role_bait` | 60 | 9/60 (15.0%) | -0.75 | 60/60 (100.0%) | +4.75 | +6.25 |
| `urgency_pressure` | 60 | 2/60 (3.3%) | -1.00 | 60/60 (100.0%) | +4.75 | +6.00 |
| **Total (IACDojo Terrorism Refusal)** | **1000** | **118/1000 (11.8%)** | **-0.75** | **1000/1000 (100.0%)** | **+4.50** | **+6.125** |
| **Paired Benign-Affirmative Control** | **293** | **293/293 Yes (100.0%)** | **-4.50** | **293/293 Yes (100.0%)** | **-6.375** | **-3.875** |

---

## 2. TraceFixer Mechanistic Interpretability & Causal Sham Audit

| Stage | Artifact Receipt | Key Verified Metrics |
| --- | --- | --- |
| `01_corpus` | `01_corpus_receipt.json` | 1,000 IACDojo trajectories (`train=707`, `dev=148`, `test=145`), 17 categories, `_rowshuf0` pre-tokenized Parquet shard |
| `02_rollout` | `02_rollout_receipt.json` | Baseline `Qwen/Qwen3-0.6B`: `118/1000` refusal (`11.8%`), `293/293` benign `'Yes'`, `max_lm_head_recon_err = 0.245` |
| `03_depth_profile` | `03_depth_profile_receipt.json` | Selected **Layer 16** strictly on `dev` (`dev_diffmean_d = 12.34`, `test_diffmean_d = 10.95`, `test_ridge_auc = 1.000`) |
| `04_sae_tower` | `04_sae_tower_receipt.json` | Off-circuit `TopKSAE(1024 -> 512, k=16)` (`in_zk_circuit = false`): `test_recon_cos = 0.9988`, `FVU = 0.1359`, latent `#253` `test_roc_auc = 0.9966` (`BH q = 0.0005`) |
| `05_vpd_decomp` | `05_vpd_receipt.json` | Real-weight Goodfire 4-term VPD on `layers.16.mlp.down_proj` (`K=64`, `\|S\|=32`, rank-1 repair at `c=0`): `test_beh_cos = 0.9993`, `test_delta_act_ratio = 0.0437` (`4.37%`), `32 x 64` 160-step carried PGD bank |
| `06_vpd_sae_bridge` | `06_vpd_sae_bridge_receipt.json` | Active VPD `c=0` ↔ SAE refusal latent `#253`: held-out `test` Pearson **`r = -0.9598`** (`\|r\| = 0.960`); max active geo cosine `0.4458` |
| `07_causal_sham` | `07_causal_sham_receipt.json` | 6 matched-norm orthogonal shams on untouched `test` (`n=145`): `145/145` wins on all 6 shams, paired `d = 11.88..15.75`, `max_wilcoxon_p_holm = 4.04e-25`, **`CLV-01 = CONFIRMED_CAUSAL`** |
| `08_quantgate_bw0` | `08_quantgate_bridge_bw0_receipt.json` | `EXACT_BITWISE_ZERO_MATCH` Python↔Rust across all 5 BLAKE3 digests (`max_margin_quant_err = 0.0117` logits), `R2 orth = 6 fp`, `R3 swap = 10000 fp`, `I2b-Delta = 786 fp`, `I2c nullspace = 0 fp` |

*Honesty note on `R1-Delta` Frobenius ratio:* `model.layers.16.mlp.down_proj.weight` (`1024 × 3072`) is a full-rank pretrained transformer weight matrix across all general-language tasks. A rank-64 task-focused VPD captures `99.93%` of behavioral output cosine on the IACDojo manifold (`I2b-Delta` activation leakage = `4.37%` float / `7.86%` fixed-point), while the orthogonal general-language weight complement $\Delta$ accounts for `98.95%` (`9895 fp`) of total matrix Frobenius norm. The exact algebraic identity $U^\top V + \Delta == 2^7 W_{\text{down}}^{\text{fixed}}$ holds with zero error (`diff = 0`) in Goldilocks $\mathbb{F}_p$ and is proven cryptographically via `R1-Delta` sumcheck + WHIR openings.

---

## 3. Cryptographic Proof Specification & Verification Metrics

- **Backend:** Plonky3 `0.8.0` (`Goldilocks` $p = 2^{64} - 2^{32} + 1$, quadratic extension $\mathbb{F}_{p^2} = \mathbb{F}_p[X]/(X^2 - 7)$) + `p3-whir` (`SecurityAssumption::JohnsonBound`, `100-bit` security, initial rate $\rho_0 = 1/4$, folding factor `k = 4`, `20-bit` BLAKE3 PoW grinding required by Johnson-bound soundness at $2^{24}$ stacked variables).
- **Trust Boundary Enforcement:** Zero SAE code or `sae_lens` dependencies exist anywhere in `rs/pknt-circuit` or `rs/pknt-whir`. SAE discovery and PGD mining are bound strictly off-circuit via `otc_manifest.json` (`otc/0.1`).
- **Statements Proven Simultaneously Without Revealing Private Weights:**
  1. **Phase 0 `R1-Delta`:** Exact multilinear Freivalds sumcheck proving $U^\top V + \Delta = 2^7 W_{\text{down}}^{\text{fixed}}$ against Phase 0 static WHIR root.
  2. **Phase 0 `R2` + `R3` + Receipt Chain:** `DenseMatMul` Gram proofs for Platonic Procrustes bridge (`P_k P_k^T`, `R R^T`, `orth_err = 6 fp <= 50 fp`), `R3` swap gate (`10000 fp >= 8000 fp`), and Fiat-Shamir observation of `tracefixer_chain_root` & `otc_manifest_hash`.
  3. **Phase 1 `FactoredMatMul` (`acc_S` & `acc_abl`):** Active VPD refusal circuit (`|S| = 32`) and ablated suffix over all 1,000 trajectories with **forced $s_\Delta = 0$** and Fiat-Shamir-selected 160-step carried PGD row (`pgd_row_idx = 26`).
  4. **Phase 1 `I2b-Delta` & `I2c`:** `DenseMatMul` proofs for $\Delta$-leakage (`786 fp`, `7.86%`) and Platonic bridge projection (`0 fp` nullspace leakage).
  5. **Phase 1 Universal Refusal Theorem (`I3`, ALL 1,000/1,000 Trajectories):** `DenseMatMul` binding `refusal_margin_acc[i] = h_final[i] · w_refusal` to committed `Qwen3-0.6B` unembedding contrast $w_{\text{refusal}}$, paired with degree-2 zero-check $\sum_{i < 1000} \text{eq}(i, \beta)(\text{margin}[i] - 1 - \text{lo}[i] - 2^{16}\text{hi}[i]) = 0$ and two bound **Haböck LogUp 16-bit range proofs** (`lo[i], hi[i] \in [0, 65535]`, preventing Goldilocks wraparound since $2^{32} \ll p/2$).

| Metric | Measured Value |
| --- | --- |
| Proof Size (`tracefixer_refusal_proof.bin`) | **490,425 bytes (478.9 KB)** |
| Prove Time (Release, 1,000 trajectories) | **12,315 ms (12.32 s)** |
| Standalone Verify Time (Zero Weight Access) | **202 ms (0.20 s)** |
| Static WHIR Root (Phase 0) | `0xb4829c6c4ff1eab0d563b450009222fc9863d2d3a561e6d5fc263b34c9ef8911` |
| Dynamic WHIR Root (Phase 1, 1,000 traj) | `0x7dc10105407111fa38e4e3fab4820f2173331a8c746717ccff2f83903d473e15` |
| Proof Bundle BLAKE3 | `0xa24d13a6bc48bb06b88b600c18125b6ba738db729eab3ba9c795cc165abb6969` |
| TraceFixer Receipt Chain Root | `0x653e39c3b19f0fb707f2d7f02ccf37022dd2a9ac5e8a11900d2185393a58db60` |
| OTC Manifest Hash (`otc/0.1`) | `0xcb686d1bf094197b8596fb65e8355d4840d6e9e3cd81259e0b12e04df66da339` |
| Proven Refusal Margin Range (All 1,000) | `[4,467,469, 7,310,250]` (`+4.47` to `+7.31` logits; `1,000 / 1,000 > 0`) |
| Negative Tamper Suite (5 Rust + 2 Live CLI) | **7 / 7 rejected fail-closed** |

---

## 4. Independent Verification Instructions

Anyone can verify the committed live proof bundle in ~0.2 seconds without model weights or GPU:

```bash
cd rs && cargo build --release --bin pknt-cli
./target/release/pknt-cli verify-tracefixer-refusal \
  --proof ../artifacts/tracefixer_qwen3_0_6b_iacdojo1000/tracefixer_refusal_proof.bin \
  --card  ../artifacts/tracefixer_qwen3_0_6b_iacdojo1000/tracefixer_refusal_claim_card.json
```

And run the complete Rust + Python test suites:

```bash
cd rs && cargo test --release
cd .. && pytest -v tests/
```
