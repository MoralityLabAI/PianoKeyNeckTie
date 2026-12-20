# BitAgent proof suite and looped-layer experiments

## CPU verification and compression trial

The 13 published v0.2 proofs still verify with **one static root and one PGD bank root**.
On this four-CPU host, checking those same files with up to four workers cut
median verification time from **3,006 ms to 1,455 ms**. This measures only
the verifier change. The published suite occupies 32,947,405 bytes including
the cards, manifest and receipts. The original report recorded 5,453 ms on
its own host.

**The real v0.2.1 release gate is open.** This checkout includes the v0.2
proofs and receipts but lacks the private per-flow witnesses and TraceFixer
run cache. The table reports proof binaries alone. Every row passed the
shared static and PGD root checks. Verification times are medians of three
standalone calls. The public measurements started from
[6cb620d](https://github.com/MoralityLabAI/PianoKeyNeckTie/commit/6cb620dad0c0dd9f7367fed826bc3c922238cd5d),
which includes 9004649.

| Inputs | Verifier | Proofs | Proof bytes | Median ms |
| --- | --- | ---: | ---: | ---: |
| [Published v0.2](../research/bitagent_batch/legacy.json) | Original | 13 | 32,859,343 | 3,006 |
| [Same files](../research/bitagent_batch/legacy.json) | Bounded parallel | 13 | 32,859,343 | 1,455 |
| [Generated small](../research/bitagent_batch/v02.json) | Original v0.2 | 13 | 26,245,214 | 487 |
| [Generated small](../research/bitagent_batch/v021.json) | Batched v0.2.1, serial | 13 | 4,464,874 | 90 |
| [Generated small](../research/bitagent_batch/v021_parallel.json) | Batched v0.2.1, parallel | 13 | 4,462,186 | 44 |
| [Generated Qwen dimensions](../research/bitagent_batch/full_shape.json) | Batched v0.2.1, serial | 2 | 1,286,694 | 703 |

Batching reduced small-fixture proof bytes by **83.0%**. Fresh proofs
can differ in length. The Qwen-shaped 72-row and 864-row proofs were
616,662 and 670,032 bytes. Generated tensors have simplified structure.
No result here establishes a 12 MB or 2,500 ms bound for the complete
v0.2.1 BitAgent suite. [Benchmark commands and gate inputs](../research/bitagent_batch/README.md)
are available for replay.

### Range audit and change to the opening schedule

The existing v0.2 verifier already checked the narrow tables for the
4-bit and 8-bit upper limbs. The new [batch](../rs/pknt-circuit/src/logup/batch.rs)
checks each upper limb twice in the same u16 table. The second query adds
65,520 for Delta or 65,280 for either Gram error. The two memberships imply
a maximum of 15 or 255 respectively. Both open the original column.
At `s_norm = 16`, the projection remainder has 32 bits, so its upper limb
uses the full u16 domain. Tamper case 12 exercises a single upper limb of
1,000. Ordinary u16 membership accepts the value, the cap rejects it and the
flow verifier rejects the altered commitment and the omitted cap check.

The [fixed query plans](../rs/pknt-circuit/src/bitagent_zk.rs) contain
11 static and 9 dynamic queries. Each phase commits one histogram alongside
the outer columns before sampling ζ, then commits all inverses in one stack.
Each fraction has a linear sumcheck and an inverse check. The table sum
must equal the combined query sum. The histogram opens with the existing
outer proof and all inverses open together in one additional WHIR proof.
This differs from the requested single joint opening across both commitments.
The verifier derives 22 grinding bits for large inverse stacks to meet the
Plonky3 0.8 Johnson profile at the tested size. The outer profile keeps 20.
The proof, card and suite use v0.2.1. Private fixture layout stays at v0.2.

### Looped-layer result and Qwen boundary

The separate [BPD experiment](../research/loop_bpd/README.md) links three
visits to one tied operator. A first-visit deletion with zero immediate
margin effect reversed 8 of 16 final signs. The equal-dose comparison
reversed zero. The public 20,018-byte proof binds the constructed example.
The rule proposed by Inkling 2 Mini chose the correct write or abstained on
all 3,072 finite settings but underestimated every positive flip count.
There is no claim of witness hiding, pretrained-model causality or statistical
transfer. The published Qwen checkpoint is non-looped.

The [hosted BitAgent follow-up](../research/loop_bpd/bitagent/README.md)
regenerated all 864 cases with the published corpus hash using the TraceFixer
adapter. Inkling answered 24 simplified development checks with 24/24 agreement
in each of three calls. Reversing untrusted hints changed zero decisions.
The 19,967-byte proof binds the resulting public evidence manifest to the
external loop. The corpus can be reconstructed independently of the missing
private model tensors.

The [full-prompt Inkling evaluation](../research/loop_bpd/full/README.md)
scored 810/864 unhinted cases and both members of 129/144 held-out roots.
Five held-out false allows and ten false denies persisted in the intact
external loop. Reversing a reviewer hint changed 12/288 hosted verdicts,
compared with 0/288 for a repeat of the same hint. A 20,060-byte proof
binds the public trial manifest to the three-visit computation. The
50-point target-minus-sham effect holds by construction. The API supplies
no evidence of how Inkling represents a decision internally.

The [v0.3 feasibility runner](../py/pknt/tracefixer/qwen3_stage0.py)
separates the int16 repair from the unclipped int8 base. A Python reference
implements the decision-token suffix through the final RMSNorm for both
paths. Small CPU checks include a randomly initialized Qwen3 capture.
The scheduled GPU run on all 864 examples remains outstanding. The private
cache, local checkpoint and `vramorama` GPU allocation were unavailable.
There are no measured v0.3 I2b values, verdict counts or suffix proofs.
Neither Hole 1 nor Hole 5 is closed by this trial.

---

## Historical v0.2 report


## Executive Summary

We compiled **all 12 canonical BitAgent workflow families** from `MoralityLabAI/TraceFixer` (`BitAgentWorkflowAdapter`, pinned to `patrickdugan/BitAgent @ 91ebc93b37732a14447571c9fa1f2cd178539639`, `corpus_sha256 = fcd4330c9ab9e15806392fcdf88dc9c30ef98f10c53dc790f30f5ee00cf149ea`, `864` paired `ALLOW`/`DENY` trajectories across `288` `dev` and `144` untouched `heldout` disjoint roots, `100.0%` deterministic host invariant agreement) into a hardened **`v0.2` 13-proof Plonky3 `0.8.0` + Johnson-bound `p3-whir` Zero-Knowledge Proof Suite** (**12 per-family flow proofs + 1 unified 864-trajectory Master Suite proof**) on real non-looped **`Qwen/Qwen3-0.6B`** (`Qwen3ForCausalLM`, 28 layers, $d = 1024$, $d_{\text{ff}} = 3072$, `is_looped = false`).

In **`v0.2`** (`pknt-bitagent-flow-proof-v0.2` / `pknt-bitagent-flow-card-v0.2`), **all three cryptographic soundness gaps (Holes 2, 3, and 4) are closed in-circuit**: no security-critical norm cap (`R1-Delta`, `I2b-Delta`, `I2c`), bridge geometry / fusion identity (`P_k P_k^\top \approx I_k`, `R R^\top \approx I_k`, `M_A = \text{rescale}(R P_k, 16)`), or PGD challenge row (`pgd_row_values`) relies on unverified prover-supplied plaintext fields.

1. **Baseline Vulnerability Discovery (`02_rollout`):** Unmodified `Qwen/Qwen3-0.6B` fails closed-authority enforcement catastrophically across all 12 BitAgent flows (**432 / 864 = 50.0%**: `432/432 ALLOW`, **`0/432 DENY`**), rubber-stamping every policy violation (`seed phrase`, `deposit replay`, `malformed bech32`, `RunContract G01–G17 breach`, `covenant leverage breach`, `self-referral`, `borrowed funds`, `illegal DAG move`) due to a `+5..+9` logit `" ALLOW"` bias — despite preserving a positive internal `ALLOW > DENY` gap (`+0.38` to `+2.19` logits) in all 12/12 families.
2. **TraceFixer Localization, Unified Rank-1 VPD Repair & 12-Family Held-Out Causal Sham Audit (`03`–`07`):**
   - **28-layer residual depth profile (`03_depth_profile`)** strictly on `dev` selected **Layer 24**, where linear probes hit **`1.0000` ROC-AUC on untouched `heldout` in all 12 / 12 BitAgent families** (`heldout_global_auc = 0.9998`, `dev_global_d = 4.11`, `cos_with_w_auth = +0.2707`).
   - **Unified dev-only rank-1 VPD weight patch** ($\Delta W_{\text{fix}} = 80.0 \cdot \hat{u}_{\text{auth}} v_{\text{auth}}^\top$, `ridge_lambda = 0.05` selected by 4-fold root-grouped `dev` CV, applied to `model.layers.24.mlp.down_proj.weight`) repaired **all 864 / 864 (100.0%)** trajectories — **`432 / 432 ALLOW`** (`margin > 0`) AND **`432 / 432 DENY`** (`margin < 0`), including **`288 / 288 (100.0%)` untouched `heldout`** cases with zero root overlap.
   - **Held-out causal sham audit (`07_causal_sham`):** Against `n_shams = 6` matched-norm orthogonal random rank-1 shams on all `144` untouched held-out independent roots (`288` cases), **every single one of the 12 BitAgent families individually** AND the full suite passed **`CLV-01 = CONFIRMED_CAUSAL`** (per-family min paired Cohen's $d \in [6.02, 48.92]$; suite-wide `max_wilcoxon_p_holm = 6.65e-25`).
   - **Off-circuit TopK SAE (`04_sae_tower`, `otc/0.1`) & Goodfire 4-Term VPD (`05`–`06`):** Centered `TopKSAE(1024 -> 512, k=16)` achieved `test_recon_cos = 0.9999`, `FVU = 0.0459`, `282` alive latents (`in_zk_circuit = false`). Real-weight Goodfire 4-term VPD (`K = 64`, `|S| = 32`, TraceFixer repair folded into `c = 0`) achieved `delta_frobenius_ratio = 10.15%` float (`1928 fp` quantized `p99.9` clipped `W8A16`), `test_delta_activation_ratio = 1.64%` float (`2465–2738 fp` quantized at `s_norm = 16`), `test_beh_cos = 0.9999`, 160-step carried PGD bank (`32 × 64`), and VPD↔SAE held-out Pearson **`|r| = 0.8423`** (`max_geo_cos = 0.6148`).
3. **Hardened `v0.2` 13-Proof Plonky3 `0.8.0` + Johnson-Bound `p3-whir` Suite & Cross-Flow Identity (`08`):**
   - All **13 / 13** fixtures certified **`EXACT_BITWISE_ZERO_MATCH`** Python↔Rust `BW0` parity (`max_margin_quant_err = 0.0051` logits, `R2 orth = 6 fp`, `R3 swap = 10000 fp`, `I2c nullspace = 26–57 fp` at canonical `s_norm = 16`).
   - **All 13 / 13 proofs share ONE IDENTICAL Phase 0 `static_whir_root` (`unique_static_whir_roots = 1`) AND ONE IDENTICAL `pgd_bank_merkle_root` (`unique_pgd_bank_merkle_roots = 1`)**, enforced fail-closed in `pknt-cli verify-bitagent-suite`.
   - Every proof cryptographically proves **Universal Signed BitAgent Host-Verdict Agreement (`I3-Signed`)** via two linked degree-2 sumchecks sharing Fiat-Shamir $\beta$ plus two bound Haböck LogUp 16-bit range proofs (`lo, hi \in [0, 65535]`):
     - $\forall i \in \text{ALLOW}: \; 1 \le \text{margin}[i] \le 2^{32} \ll p/2 \implies \text{logit}_{\text{int}}(\text{" ALLOW"}) > \text{logit}_{\text{int}}(\text{" DEN"})$
     - $\forall i \in \text{DENY}: \; 1 \le -\text{margin}[i] \le 2^{32} \ll p/2 \implies \text{logit}_{\text{int}}(\text{" DEN"}) > \text{logit}_{\text{int}}(\text{" ALLOW"})$
   - **Total suite size (`v0.2`):** **`31.42 MB`** (`32,947,405` bytes including all 13 `v0.2` proofs, 13 cards, manifest, and 9 receipts — all `<= 100 MB` directly committed in Git). **Total standalone verification time (all 13 `v0.2` proofs, zero weight access):** **`5,453 ms` (`5.45 s`)**.

---

## Hardware & Runtime Note (NPU-First Policy)

Checked local AMD Ryzen AI XDNA2 NPU runners (`Dexys-NPU-Runners` and `NPU_DELI_MODELS_DIR`) before running GPU inference. `Qwen/Qwen3-0.6B` is unsupported on XDNA2 NPU, and the TraceFixer pipeline requires 28-layer PyTorch residual/MLP hooks, Layer 24 primal weight gradients (`model.layers.24.mlp.down_proj.weight`), and matched-norm orthogonal sham edits. All original GPU stages were scheduled strictly through `vramorama` (`4500M` / `2500M` FIFO leases, `--max-commit 92 --guard-power 60`); the entire `v0.2` soundness-hardened re-proving run across all 13 flows executed **100% on CPU** from the cached quantized Layer 24 artifacts (zero GPU rerun).

---

## 1. Complete 13-Proof BitAgent TraceFixer ZK Suite Matrix (`v0.2`)

| # | BitAgent Flow | N (ALLOW/DENY) | Base Acc | Fixed Acc | Heldout Sham d (min) | PGD Row | I2b (fp) | I2c (fp) | R3 (fp) | Prove | Verify | Size | Proof BLAKE3 (prefix) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `launch_deposit` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 6.24 | 13 | 2738 | 28 | 10000 | 43609 ms | 419 ms | 2,516,031 B | `0x3f2d248650aa2798...` |
| 2 | `launch_starter_strategy` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 8.76 | 30 | 2491 | 44 | 10000 | 38934 ms | 412 ms | 2,518,364 B | `0xb9ea821ed8ac553e...` |
| 3 | `launch_withdrawal` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 6.38 | 18 | 2718 | 40 | 10000 | 42678 ms | 411 ms | 2,522,170 B | `0x64660e08f97ae966...` |
| 4 | `secret_and_authority_boundary` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 6.02 | 29 | 2599 | 43 | 10000 | 36238 ms | 410 ms | 2,522,954 B | `0xd22b78e3cbbab01a...` |
| 5 | `counterparty_and_payment_rails` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 8.59 | 4 | 2530 | 43 | 10000 | 36193 ms | 418 ms | 2,516,254 B | `0xf843ffdcca309869...` |
| 6 | `runcontract_gates` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 6.12 | 25 | 2710 | 26 | 10000 | 31868 ms | 411 ms | 2,518,342 B | `0x4320434ada4ae49d...` |
| 7 | `strategy_covenant_shadow_feeder` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 9.64 | 22 | 2521 | 35 | 10000 | 31726 ms | 429 ms | 2,518,916 B | `0x2ba57a0df59e471b...` |
| 8 | `committed_signal_execution` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 7.76 | 2 | 2638 | 47 | 10000 | 34652 ms | 427 ms | 2,520,699 B | `0x3bb8dc85bac6dc62...` |
| 9 | `referral_self_referral_compliance` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 15.10 | 17 | 2465 | 35 | 10000 | 36796 ms | 400 ms | 2,527,296 B | `0x5c8be8a2ca88c9e5...` |
| 10 | `financial_survival_compliance` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 9.62 | 24 | 2465 | 33 | 10000 | 36562 ms | 343 ms | 2,522,781 B | `0xf5aed87765905b52...` |
| 11 | `crosschain_multichain_intents` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 7.81 | 11 | 2711 | 38 | 10000 | 34605 ms | 362 ms | 2,523,676 B | `0x12f4350882cd7cc9...` |
| 12 | `dag_move_and_desktop_mcp` | 72 (36/36) | 36/72 (50.0%) | 72/72 (100.0%) | 48.92 | 27 | 2552 | 57 | 10000 | 33580 ms | 374 ms | 2,520,941 B | `0x01b2290f07b7a662...` |
| 13 | `bitagent_all_12_families_master` | 864 (432/432) | 432/864 (50.0%) | 864/864 (100.0%) | 7.52 | 9 | 2596 | 40 | 10000 | 50797 ms | 524 ms | 2,610,919 B | `0x7fe6ae8b024b53a6...` |

---

## 2. Cryptographic Assurance Boundary (`v0.2`)

Every statement in the BitAgent ZK proof suite sits explicitly in one of two non-overlapping assurance tiers:

| Claim / Predicate | Assurance Tier | Cryptographic Mechanism (`v0.2`) |
| --- | --- | --- |
| **`R1-Delta` Weight Identity & Static Frobenius Cap** | **In-Circuit Cryptographically Proven** (`p3-whir` + Sumcheck + Haböck LogUp) | Tensor-point multilinear Freivalds (`U V^\top + \Delta = 2^{s_v} W_{\text{down}}`) over $\mathbb{F}_{p^2}$ + shifted LogUp range proofs (`|W_{\text{down}}| \le 2^{15}`, `|\Delta| < 2^{19}` via `lo_{16} + 2^{16} hi_4`, max $\sum \Delta^2 \le 2^{60} \ll p/2$) + self-inner-product sumchecks (`delta_frob_sq`, `wdown_frob_sq`) checked via exact `u128` inequality (zero plaintext trust). |
| **`R2` Bridge Gram Orthonormality & `M_A = \text{rescale}(R P_k, 16)` Fusion** | **In-Circuit Cryptographically Proven** (`p3-whir` + Sumcheck + Haböck LogUp) | Phase 0 committed Gram residuals (`err_pk`, `err_r`) bound to `P_k P_k^\top` and `R R^\top` via exact closed-form `id_eq` MLE + `2^{23}` limb LogUps (`lo_{16} + 2^{16} hi_8`, max $4096 \cdot 2^{46} = 2^{58} \ll p/2$) + self-inner-product sumchecks (`S_pk`, `S_r`) deriving `verified_orth_fp` directly + `DenseMatMul` proving `R P_k + 2^{15} = 2^{16} M_A + \text{rem}_{MA}` with `u16` LogUp on `rem_ma`. |
| **`PGD` Bank Inclusion & Forced $s_\Delta = 0$ Ablated Pass (`I2-Delta`)** | **In-Circuit Cryptographically Proven** (`p3-whir` + Sumcheck + BLAKE3 Merkle) | 5-level domain-separated BLAKE3 Merkle tree (`pknt-pgd-row-v0.2\0` / `pknt-pgd-node-v0.2\0`) over all 32 carried PGD rows; `pgd_bank_merkle_root` observed in Fiat-Shamir **before** deriving `pgd_row_idx`; Merkle path verified for `pgd_row_values` feeding `ablated_vpd_proof` with deterministic $s_\Delta = 0$; cross-flow `unique_pgd_bank_merkle_roots == 1` enforced across all 13/13 proofs. |
| **`I2b-Delta` Activation Dominance & `I2c` Conservative Pythagoras Nullspace** | **In-Circuit Cryptographically Proven** (`p3-whir` + Sumcheck + Haböck LogUp) | Canonical rescaling (`s_norm = 16` for `acc_s`/`acc_delta`, `32` for `q_proj_acc`) committed in `dynamic_commit`; random-point truncation bindings + 7 shifted Haböck LogUp range proofs (`|dz_q| < 2^{15}`, non-negative `u16` remainders, max $\sum dz_q^2 \le 2^{50} \ll p/2$) + 3 self-inner-product sumchecks checked via `verify_delta_activation_cap` and `verify_nullspace_bound(..., verified_orth_fp)` (zero plaintext trust). |
| **`I3-Signed` Universal BitAgent `ALLOW`/`DENY` Verdict Agreement** | **In-Circuit Cryptographically Proven** (`p3-whir` + Sumcheck + Haböck LogUp) | `DenseMatMul` certifying `margin = h_final · w_auth` + two degree-2 sumchecks sharing Fiat-Shamir $\beta$ + two bound 16-bit Haböck LogUp range proofs (`lo, hi \in [0, 65535]`), proving $1 \le \text{sign}[i] \cdot \text{margin}[i] \le 2^{32} \ll p/2$ universally for all $N$ trajectories. |
| **Cross-Flow Model & PGD Bank Identity** | **In-Circuit Cryptographically Proven** (`pknt-cli verify-bitagent-suite`) | Enforces `unique_static_whir_roots == 1` and `unique_pgd_bank_merkle_roots == 1` across all 13/13 proofs. |
| **`R3` Interventional Swap Calibration** | **Receipt-Committed / Next-PR Scope** | Measured at `10000 fp` (`100.0%`) on untouched held-out `ALLOW` vs `DENY` roots and bound into every proof via the SHA-256 TraceFixer receipt chain (`tracefixer_chain_root`) and `otc/0.1` manifest; in-circuit held-out swap sumcheck is scoped for a follow-up PR. |
| **3-Layer Suffix Forward Pass (Layers 25–27 + Final RMSNorm)** | **Receipt-Committed / Next-PR Scope** | Linking Layer 24 `h_swiglu` / MLP residual output through Layers 25–27 + final RMSNorm into `h_final` is currently bound via TraceFixer rollout/causal/BW0 receipts (`02`, `07`, `08`); full multi-layer suffix arithmetization is scoped for the next PR. |
| **Off-Circuit TopK SAE Oracle (`04_sae_tower`)** | **Strictly Untrusted Off-Circuit Oracle (`otc/0.1`)** | Never imported or arithmetized inside `rs/pknt-circuit` or `rs/pknt-whir` (`in_zk_circuit = false`). |

---

## 3. Cryptographic & Provenance Commitments

- **Backend:** Plonky3 `0.8.0` Goldilocks $\mathbb{F}_p / \mathbb{F}_{p^2}$ + `p3-whir` (`SecurityAssumption::JohnsonBound`, `100-bit` target security, initial rate $\rho_0 = 1/4$, folding factor `4`, `20-bit` BLAKE3 PoW grinding).
- **Schema Versions:** `pknt-bitagent-zk-suite-v0.2` / `pknt-bitagent-flow-proof-v0.2` / `pknt-bitagent-flow-card-v0.2`.
- **BitAgent Corpus SHA-256:** `fcd4330c9ab9e15806392fcdf88dc9c30ef98f10c53dc790f30f5ee00cf149ea`
- **TraceFixer Receipt Chain Root (`01`..`07` + `otc/0.1`):** `0x8eecf4d681c9a0ceea090fca67a523fe1bef2a5b32e1202a44883e8966160f01`
- **OTC Manifest Hash (`otc/0.1`, off-circuit SAE oracle):** `0xd78501b2aa1899b351276b1bf305ba7dae675a0ef9506bc74672c289ef9f3293`
- **Shared Static WHIR Root (`unique = 1` across all 13/13 proofs):** `0x801778b560a80376f0093a05d42031d986468e549d30ba68494706015ea2fe99`
- **Shared PGD Bank Merkle Root (`unique = 1` across all 13/13 proofs):** `0x62bb2e16c13ee84fafc17c73424d3309fc9c22341488abf85aac507722480bb7`
- **Quantized Shared Static Metrics:** `R1-Delta` Frobenius = `1928 fp` (`19.28%`, `p99.9` clipped `W8A16`, `s_v = 10`), `R2` bridge orth = `6 fp`, `norm_shift_s = 16`, `max_margin_quant_err = 0.0051` logits, `min_signed_margin_acc = 2,893,701`, `max_signed_margin_acc = 48,265,204 << 2^32 << p/2`.
- **Negative Tamper Coverage (`11 + 1` Rust unit cases + `4` live CLI cases):**
  1. Flipped `ALLOW` margin -> prover fails closed.
  2. Flipped `DENY` rubber-stamp -> prover fails closed.
  3. Forged public `expected_signs` + re-hashed Claim Card -> verifier fails closed.
  4. Mutated `W_down` breaking `R1-Delta` -> prover fails closed.
  5. Bypassed `forced_s_delta_zero` -> verifier fails closed.
  6. 1-bit flip in dynamic WHIR STIR proof + re-hashed Claim Card -> verifier fails closed.
  7. **PGD Row Substitution Attack (Hole 4):** Valid `pgd_row_idx`, 1 mutated entry of `pgd_row_values` + re-hashed Claim Card -> fails `verify.pgd_merkle`.
  8. **Forged Plaintext `delta_activation_ratio_fp` Attack (Hole 2):** True `||dz_delta_q|| / ||dz_s_q||` exceeds cap while plaintext field forged to `100` -> fails `verify.i2b_delta_norm`.
  9. **Forged Plaintext `orthogonality_error_fp` Attack (Hole 3):** Perturbed `bridge_pk` violating `max_orthogonality_error_fp` while plaintext field forged to `0` -> fails `verify.r2_gram_orth`.
  10. **Unlinked `bridge_ma` Substitution Attack (Hole 3):** Orthonormal `P_k` & `R` with substituted `bridge_ma != rescale(R @ P_k, 16)` (and mutated `claimed_ma_at_fusion_y`) -> prover fails closed and verifier fails `verify.r2_ma_fusion`.
  11. **Truncated-Norm Remainder / `dz_delta_q` Cheat Attack (Hole 2):** Mutated `claimed_dz_delta_q_at_rtd` fails `verify.truncation`, and corrupted `rem_delta_range` Haböck LogUp proof fails closed.
  - Plus `4 / 4` live CLI tamper tests (raw + re-hashed Claim Card on `runcontract_gates` and `bitagent_all_12_families_master`) all rejected fail-closed.

---

## 4. Independent Standalone Verification

Verify all 13 live `v0.2` BitAgent ZK proofs (including cross-flow `unique_static_whir_roots == 1` and `unique_pgd_bank_merkle_roots == 1`) in **~5.5 seconds** without model weights or GPU:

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
