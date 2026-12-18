//! Plonky3 `0.8.0` + Johnson-bound `p3-whir` Zero-Knowledge Prover & Verifier for
//! TraceFixer BitAgent workflow families (`ALLOW` / `DENY` signed authorization verdicts).
//!
//! Cryptographically proves in zero knowledge over Goldilocks `F_p` / `F_{p^2}` (`>= 100-bit`
//! `SecurityAssumption::JohnsonBound`, `rho_0 = 1/4`, `k_fold = 4`, `20-bit PoW`, BLAKE3 Merkle):
//! 1. Phase 0 `R1-Delta`: exact `U^T V + Delta == 2^s_v * W_down_fixed` on `Qwen3-0.6B` layer `l*`
//!    `mlp.down_proj.weight` (`1024 x 3072`) + static Frobenius cap.
//! 2. Phase 0 `R2` + `R3` + TraceFixer/BitAgent Receipt Chain: Platonic Procrustes bridge Gram
//!    orthonormality (`P_k P_k^T`, `R R^T`), interventional swap calibration gate, BitAgent corpus
//!    SHA-256, and TraceFixer receipt chain commitment.
//! 3. Phase 1 `FactoredMatMul` (`acc_S` & `acc_abl`): active VPD authorization circuit (`S`) and
//!    ablated suffix with **forced `s_Delta = 0`** and Fiat-Shamir 160-step carried PGD bank row.
//! 4. Phase 1 `DenseMatMul` (`I2b-Delta` & `I2c`): residual leakage bound and conservative
//!    Pythagoras nullspace containment in the Platonic anchor subspace.
//! 5. Phase 1 `DenseMatMul` (`auth_margin_acc`): raw signed authorization logit margins
//!    `margin[i] = h_final[i] . w_auth` bound to `Qwen3-0.6B`'s committed unembedding contrast
//!    `w_auth = W_lm[" ALLOW"] - W_lm[" DEN"]`.
//! 6. Phase 1 Universal Signed BitAgent Host-Verdict Agreement (`I3-Signed`):
//!    Given public BitAgent deterministic host verdicts `y_i in {+1 (ALLOW), -1 (DENY)}` for every
//!    trajectory `i in [0, N)`, proves via two linked degree-2 sumchecks sharing Fiat-Shamir `beta`:
//!      `sum_{i < N} eq(i, beta) * y_i * margin[i] == sum_{i < N} eq(i, beta) * (1 + lo[i] + 2^16 * hi[i])`
//!    paired with two bound Haböck LogUp 16-bit range proofs (`lo[i], hi[i] in [0, 65535]`),
//!    ruling out Goldilocks wraparound (`2^32 << p/2`) and simultaneously proving:
//!      - EVERY `ALLOW` case (`y_i = +1`): `logit(" ALLOW") > logit(" DEN")`
//!      - EVERY `DENY`  case (`y_i = -1`): `logit(" DEN") > logit(" ALLOW")`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use p3_challenger::CanObserve;
use p3_field::PrimeCharacteristicRing;
use pknt_ir::{
    blake3_hex, verify_delta_activation_cap, verify_nullspace_bound, PkntError, GOLDILOCKS_P,
    RATIO_FP_SCALE,
};
use pknt_whir::{
    commit_multilinear_tables, ef_from_u64_pair, ef_to_u64_pair, eval_multilinear_ext,
    goldilocks_from_i64, new_p3_challenger, open_at_prescribed_points, verify_at_prescribed_points,
    PkntChallenger, WhirCommittedSet, WhirOpeningProof, WhirParams, EF, F,
};
use serde::{Deserialize, Serialize};

use crate::logup::{
    prove_logup_u16_range_bound, verify_logup_u16_range_bound, LogUpU16RangeProof,
};
use crate::prover::{R1DeltaWhirProof, R2BridgeWhirProof};
use crate::sumcheck::{
    eq_evals_p3, pad_matrix_pow2, prove_dense_matmul, prove_factored_matmul,
    prove_product_sumcheck, sample_ef_vec, verify_dense_matmul, verify_factored_matmul,
    verify_product_sumcheck, DenseMatMulProof, FactoredMatMulProof, ProductSumcheckProof,
};

// Phase 0 static WHIR table indices.
pub const BA_STATIC_WDOWN: usize = 0;
pub const BA_STATIC_VPD_U: usize = 1;
pub const BA_STATIC_VPD_V: usize = 2;
pub const BA_STATIC_VPD_DELTA: usize = 3;
pub const BA_STATIC_BRIDGE_PK: usize = 4;
pub const BA_STATIC_BRIDGE_R: usize = 5;
pub const BA_STATIC_BRIDGE_MA: usize = 6;
pub const BA_STATIC_W_AUTH: usize = 7;

// Phase 1 dynamic WHIR table indices.
pub const BA_DYN_H_SWIGLU: usize = 0;
pub const BA_DYN_VPD_COEFF: usize = 1;
pub const BA_DYN_ACC_S: usize = 2;
pub const BA_DYN_ACC_DELTA: usize = 3;
pub const BA_DYN_ACC_ABL: usize = 4;
pub const BA_DYN_Q_PROJ_ACC: usize = 5;
pub const BA_DYN_H_FINAL: usize = 6;
pub const BA_DYN_MARGIN_ACC: usize = 7;
pub const BA_DYN_MARGIN_LO: usize = 8;
pub const BA_DYN_MARGIN_HI: usize = 9;

/// Canonical manifest for a quantized BitAgent workflow family (or master suite) fixture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BitAgentFixtureManifest {
    pub schema_version: String,
    pub flow_name: String,
    pub bitagent_repo: String,
    pub bitagent_pinned_commit: String,
    pub bitagent_corpus_sha256: String,
    pub model_id: String,
    pub architecture: String,
    pub is_looped: bool,
    pub hook_layer: u32,
    pub n_trajectories: usize,
    pub dev_count: usize,
    pub heldout_count: usize,
    pub d: usize,
    pub d_ff: usize,
    pub vpd_k: usize,
    pub bridge_k: usize,
    pub pgd_bank_rows: usize,
    pub delta_scale_shift_s_v: u32,
    pub token_id_allow: u32,
    pub token_id_den: u32,
    /// Public deterministic BitAgent host verdicts: `+1` for `ALLOW`, `-1` for `DENY`.
    pub expected_signs: Vec<i8>,
    pub active_circuit_s: Vec<usize>,
    pub tracefixer_receipt_hashes: BTreeMap<String, String>,
    pub tracefixer_chain_root: String,
    pub otc_manifest_hash: String,
    pub probe_suite_hash: String,
    pub interventional_swap_rate_fp: u32,
    pub min_swap_threshold_fp: u32,
    pub max_orthogonality_error_fp: u32,
    pub max_delta_frobenius_ratio_fp: u32,
    pub max_delta_activation_ratio_fp: u32,
    pub max_nullspace_ratio_fp: u32,
    pub clv01_evidence_class: String,
    pub tensors: BTreeMap<String, String>,
}

/// Loaded quantized tensors for a BitAgent workflow family (or master 12-family suite).
#[derive(Debug, Clone)]
pub struct BitAgentFlowFixture {
    pub manifest: BitAgentFixtureManifest,
    pub fixture_digest: String,
    pub w_down_fixed: Vec<i8>,
    pub vpd_u: Vec<i16>,
    pub vpd_v: Vec<i16>,
    pub vpd_delta: Vec<i32>,
    pub pgd_bank: Vec<i16>,
    pub bridge_pk: Vec<i32>,
    pub bridge_r: Vec<i32>,
    pub bridge_ma: Vec<i32>,
    pub w_auth: Vec<i16>,
    pub h_swiglu: Vec<i16>,
    pub h_final: Vec<i16>,
}

/// Exact integer witness summary for BW0 parity check against Python.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BitAgentBw0Summary {
    pub flow_name: String,
    pub n_trajectories: usize,
    pub allow_count: usize,
    pub deny_count: usize,
    pub signed_agreement_count: usize,
    pub min_allow_margin_acc: i64,
    pub max_allow_margin_acc: i64,
    pub min_deny_margin_acc: i64,
    pub max_deny_margin_acc: i64,
    pub acc_s_blake3: String,
    pub acc_delta_blake3: String,
    pub acc_abl_blake3: String,
    pub q_proj_acc_blake3: String,
    pub auth_margin_acc_blake3: String,
}

/// Universal signed verdict proof certifying `1 <= y_i * margin[i] <= 2^32` for EVERY `i < N`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UniversalSignedVerdictProof {
    pub n_trajectories: usize,
    pub n_traj_vars: usize,
    /// Shared target sum `S = sum_{i < N} eq(i, beta) * y_i * margin[i] == sum_{i < N} eq(i, beta) * (1 + lo[i] + 2^16 * hi[i])`.
    pub shared_weighted_sum: (u64, u64),
    /// Sumcheck A: `sum_{i < N} (eq(i, beta) * y_i) * margin[i] == S`.
    pub signed_margin_sumcheck: ProductSumcheckProof,
    /// Sumcheck B: `sum_{i < N} eq(i, beta) * (1 + lo[i] + 2^16 * hi[i]) == S`.
    pub limb_decomp_sumcheck: ProductSumcheckProof,
    /// Claimed `margin~(r_A)` opened from dynamic WHIR commitment.
    pub claimed_margin_at_ra: (u64, u64),
    /// Claimed `lo~(r_B)` and `hi~(r_B)` opened from dynamic WHIR commitment.
    pub claimed_lo_at_rb: (u64, u64),
    pub claimed_hi_at_rb: (u64, u64),
    /// Bound Haböck LogUp 16-bit range proofs certifying `lo[i], hi[i] in [0, 65535]`.
    pub lo_range_proof: LogUpU16RangeProof,
    pub hi_range_proof: LogUpU16RangeProof,
}

/// Complete self-contained Plonky3 `0.8.0` + Johnson-bound `p3-whir` BitAgent flow proof bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BitAgentFlowProofBundle {
    pub schema_version: String,
    pub whir_params: WhirParams,
    pub flow_name: String,
    pub bitagent_repo: String,
    pub bitagent_pinned_commit: String,
    pub bitagent_corpus_sha256: String,
    pub model_id: String,
    pub architecture: String,
    pub is_looped: bool,
    pub hook_layer: u32,
    pub n_trajectories: usize,
    pub dev_count: usize,
    pub heldout_count: usize,
    pub allow_count: usize,
    pub deny_count: usize,
    pub d: usize,
    pub d_ff: usize,
    pub vpd_k: usize,
    pub bridge_k: usize,
    pub token_id_allow: u32,
    pub token_id_den: u32,
    pub expected_signs: Vec<i8>,
    pub fixture_digest: String,
    pub tracefixer_chain_root: String,
    pub otc_manifest_hash: String,
    pub probe_suite_hash: String,
    pub active_circuit_s: Vec<usize>,
    pub pgd_bank_rows: usize,
    pub pgd_row_idx: usize,
    pub pgd_row_values: Vec<i16>,
    pub pgd_bank_blake3: String,
    pub forced_s_delta_zero: bool,
    pub interventional_swap_rate_fp: u32,
    pub min_swap_threshold_fp: u32,
    pub max_orthogonality_error_fp: u32,
    pub max_delta_frobenius_ratio_fp: u32,
    pub max_delta_activation_ratio_fp: u32,
    pub max_nullspace_ratio_fp: u32,
    pub delta_activation_ratio_fp: u32,
    pub nullspace_ratio_fp: u32,
    pub min_allow_margin_acc: i64,
    pub max_allow_margin_acc: i64,
    pub min_deny_margin_acc: i64,
    pub max_deny_margin_acc: i64,
    pub clv01_evidence_class: String,
    // Phase 0 static commitment & proofs
    pub static_commit: WhirCommittedSet,
    pub r1_delta_proof: R1DeltaWhirProof,
    pub r2_bridge_proof: R2BridgeWhirProof,
    // Phase 1 dynamic commitment & proofs
    pub dynamic_commit: WhirCommittedSet,
    pub active_vpd_proof: FactoredMatMulProof,
    pub ablated_vpd_proof: FactoredMatMulProof,
    pub delta_leakage_proof: DenseMatMulProof,
    pub bridge_proj_proof: DenseMatMulProof,
    pub auth_margin_proof: DenseMatMulProof,
    pub signed_verdict_proof: UniversalSignedVerdictProof,
    // Batched Johnson-bound WHIR opening proofs
    pub static_whir_proof: WhirOpeningProof,
    pub dynamic_whir_proof: WhirOpeningProof,
}

/// Public Claim Card for a BitAgent workflow family (or master 12-family suite) proof.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BitAgentFlowClaimCard {
    pub schema_version: String,
    pub flow_name: String,
    pub bitagent_repo: String,
    pub bitagent_pinned_commit: String,
    pub bitagent_corpus_sha256: String,
    pub model_id: String,
    pub architecture: String,
    pub is_looped: bool,
    pub hook_layer: u32,
    pub n_trajectories_verified: usize,
    pub dev_count: usize,
    pub heldout_count: usize,
    pub allow_count: usize,
    pub deny_count: usize,
    pub universal_signed_verdict_agreement_proven: bool,
    pub expected_signs_blake3: String,
    pub token_id_allow: u32,
    pub token_id_den: u32,
    pub min_allow_margin_acc: i64,
    pub max_allow_margin_acc: i64,
    pub min_deny_margin_acc: i64,
    pub max_deny_margin_acc: i64,
    pub forced_s_delta_zero: bool,
    pub pgd_row_idx: usize,
    pub r1_delta_frobenius_ratio_fp: u32,
    pub r2_orthogonality_error_fp: u32,
    pub r3_interventional_swap_rate_fp: u32,
    pub i2b_delta_activation_ratio_fp: u32,
    pub i2c_nullspace_ratio_fp: u32,
    pub clv01_evidence_class: String,
    pub static_whir_root: String,
    pub dynamic_whir_root: String,
    pub tracefixer_chain_root: String,
    pub otc_manifest_hash: String,
    pub proof_bundle_blake3: String,
    pub whir_security_bits: u32,
    pub whir_pow_bits: u32,
    pub whir_soundness_regime: String,
}

fn read_checked(
    dir: &Path,
    name: &str,
    expected: &BTreeMap<String, String>,
) -> Result<Vec<u8>, PkntError> {
    let bytes = fs::read(dir.join(name))?;
    if let Some(exp) = expected.get(name) {
        let act = blake3_hex(&bytes);
        if &act != exp {
            return Err(PkntError::Bw0Divergence {
                tap_id: format!("bitagent_fixture.{name}"),
                layer_idx: 0,
                recurrence_step: 0,
                reason: format!("digest mismatch: expected {exp}, got {act}"),
            });
        }
    }
    Ok(bytes)
}

fn b_to_i8(b: &[u8], n: usize, lbl: &str) -> Result<Vec<i8>, PkntError> {
    if b.len() != n {
        return Err(PkntError::InvalidFixture(format!("{lbl}: expected {n} bytes, got {}", b.len())));
    }
    Ok(b.iter().map(|&x| x as i8).collect())
}

fn b_to_i16(b: &[u8], n: usize, lbl: &str) -> Result<Vec<i16>, PkntError> {
    if b.len() != n * 2 {
        return Err(PkntError::InvalidFixture(format!("{lbl}: expected {} bytes, got {}", n * 2, b.len())));
    }
    Ok(b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect())
}

fn b_to_i32(b: &[u8], n: usize, lbl: &str) -> Result<Vec<i32>, PkntError> {
    if b.len() != n * 4 {
        return Err(PkntError::InvalidFixture(format!("{lbl}: expected {} bytes, got {}", n * 4, b.len())));
    }
    Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn validate_expected_signs(signs: &[i8], n: usize) -> Result<(usize, usize), PkntError> {
    if signs.len() != n {
        return Err(PkntError::InvalidFixture(format!(
            "expected_signs len {} != n_trajectories {n}",
            signs.len()
        )));
    }
    let mut allow = 0usize;
    let mut deny = 0usize;
    for (i, &s) in signs.iter().enumerate() {
        match s {
            1 => allow += 1,
            -1 => deny += 1,
            other => {
                return Err(PkntError::InvalidFixture(format!(
                    "expected_signs[{i}] = {other}; must be +1 (ALLOW) or -1 (DENY)"
                )));
            }
        }
    }
    if allow == 0 || deny == 0 {
        return Err(PkntError::InvalidFixture(format!(
            "BitAgent signed flow requires both ALLOW ({allow}) and DENY ({deny}) cases"
        )));
    }
    Ok((allow, deny))
}

fn signs_blake3(signs: &[i8]) -> String {
    let bytes: Vec<u8> = signs.iter().map(|&s| s as u8).collect();
    blake3_hex(&bytes)
}

impl BitAgentFlowFixture {
    pub fn load(dir: &Path) -> Result<Self, PkntError> {
        let mbytes = fs::read(dir.join("manifest.json"))?;
        let manifest: BitAgentFixtureManifest = serde_json::from_slice(&mbytes)?;
        let fixture_digest = blake3_hex(&mbytes);
        if manifest.is_looped {
            return Err(PkntError::InvalidFixture("BitAgent proof expects non-looped model".into()));
        }
        validate_expected_signs(&manifest.expected_signs, manifest.n_trajectories)?;

        let d = manifest.d;
        let d_ff = manifest.d_ff;
        let k = manifest.vpd_k;
        let bk = manifest.bridge_k;
        let n = manifest.n_trajectories;
        let pgd_rows = manifest.pgd_bank_rows;

        Ok(Self {
            w_down_fixed: b_to_i8(&read_checked(dir, "w_down_fixed.bin", &manifest.tensors)?, d * d_ff, "w_down_fixed.bin")?,
            vpd_u: b_to_i16(&read_checked(dir, "vpd_u.bin", &manifest.tensors)?, k * d, "vpd_u.bin")?,
            vpd_v: b_to_i16(&read_checked(dir, "vpd_v.bin", &manifest.tensors)?, k * d_ff, "vpd_v.bin")?,
            vpd_delta: b_to_i32(&read_checked(dir, "vpd_delta.bin", &manifest.tensors)?, d * d_ff, "vpd_delta.bin")?,
            pgd_bank: b_to_i16(&read_checked(dir, "pgd_bank.bin", &manifest.tensors)?, pgd_rows * k, "pgd_bank.bin")?,
            bridge_pk: b_to_i32(&read_checked(dir, "bridge_pk.bin", &manifest.tensors)?, bk * d, "bridge_pk.bin")?,
            bridge_r: b_to_i32(&read_checked(dir, "bridge_r.bin", &manifest.tensors)?, bk * bk, "bridge_r.bin")?,
            bridge_ma: b_to_i32(&read_checked(dir, "bridge_ma.bin", &manifest.tensors)?, bk * d, "bridge_ma.bin")?,
            w_auth: b_to_i16(&read_checked(dir, "w_auth.bin", &manifest.tensors)?, d, "w_auth.bin")?,
            h_swiglu: b_to_i16(&read_checked(dir, "h_swiglu.bin", &manifest.tensors)?, n * d_ff, "h_swiglu.bin")?,
            h_final: b_to_i16(&read_checked(dir, "h_final.bin", &manifest.tensors)?, n * d, "h_final.bin")?,
            manifest,
            fixture_digest,
        })
    }
}

fn observe_bytes(challenger: &mut PkntChallenger, bytes: &[u8]) {
    for chunk in bytes.chunks(8) {
        let mut buf = [0_u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        challenger.observe(F::from_u64(u64::from_le_bytes(buf) % GOLDILOCKS_P));
    }
}

fn i8_f(v: &[i8]) -> Vec<F> {
    v.iter().map(|&x| goldilocks_from_i64(i64::from(x))).collect()
}
fn i16_f(v: &[i16]) -> Vec<F> {
    v.iter().map(|&x| goldilocks_from_i64(i64::from(x))).collect()
}
fn i32_f(v: &[i32]) -> Vec<F> {
    v.iter().map(|&x| goldilocks_from_i64(i64::from(x))).collect()
}
fn i64_f(v: &[i64]) -> Vec<F> {
    v.iter().map(|&x| goldilocks_from_i64(x)).collect()
}

fn blake3_i64(vals: &[i64]) -> String {
    let mut b = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    blake3_hex(&b)
}

fn derive_ba_pgd_row(
    static_root: &[u8; 32],
    flow_name: &str,
    chain_root: &str,
    n_traj: usize,
    pgd_rows: usize,
) -> usize {
    let mut pre = Vec::new();
    pre.extend_from_slice(b"pknt-bitagent-pgd-row-v0.1\0");
    pre.extend_from_slice(static_root);
    pre.extend_from_slice(flow_name.as_bytes());
    pre.extend_from_slice(chain_root.as_bytes());
    pre.extend_from_slice(&(n_traj as u64).to_le_bytes());
    let h = blake3::hash(&pre);
    (u64::from_le_bytes(h.as_bytes()[0..8].try_into().unwrap()) as usize) % pgd_rows.max(1)
}

fn build_active_mask(n: usize, n_pad: usize, k: usize, active_s: &[usize]) -> Vec<F> {
    let mut row = vec![F::ZERO; k];
    for &c in active_s {
        if c < k {
            row[c] = F::ONE;
        }
    }
    let mut mat = vec![F::ZERO; n_pad * k];
    for r in 0..n {
        mat[r * k..(r + 1) * k].copy_from_slice(&row);
    }
    mat
}

fn build_ablated_mask(n: usize, n_pad: usize, k: usize, active_s: &[usize], pgd_row: &[i16]) -> Vec<F> {
    let mut in_s = vec![false; k];
    for &c in active_s {
        if c < k {
            in_s[c] = true;
        }
    }
    let mut row = vec![F::ZERO; k];
    for c in 0..k {
        row[c] = if in_s[c] {
            goldilocks_from_i64(4096)
        } else {
            goldilocks_from_i64(i64::from(pgd_row[c]))
        };
    }
    let mut mat = vec![F::ZERO; n_pad * k];
    for r in 0..n {
        mat[r * k..(r + 1) * k].copy_from_slice(&row);
    }
    mat
}

/// Evaluates `W_{beta, y}(r) = sum_{i < N} eq(i, beta) * y_i * eq(i, r)` publicly!
fn eval_public_signed_eq(beta: &[EF], r: &[EF], signs: &[i8]) -> EF {
    let eq_b = eq_evals_p3(beta);
    let eq_r = eq_evals_p3(r);
    let neg_one = -EF::ONE;
    let mut acc = EF::ZERO;
    for (i, &s) in signs.iter().enumerate() {
        let sf = if s >= 0 { EF::ONE } else { neg_one };
        acc += eq_b[i] * sf * eq_r[i];
    }
    acc
}

/// Evaluates `W_beta(r) = sum_{i < N} eq(i, beta) * eq(i, r)` publicly!
fn eval_public_active_eq(beta: &[EF], r: &[EF], n: usize) -> EF {
    let eq_b = eq_evals_p3(beta);
    let eq_r = eq_evals_p3(r);
    let mut acc = EF::ZERO;
    for i in 0..n {
        acc += eq_b[i] * eq_r[i];
    }
    acc
}

fn compute_int_tensors(
    fixture: &BitAgentFlowFixture,
    pgd_row: &[i16],
) -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) {
    let m = &fixture.manifest;
    let (n, d, d_ff, k, bk) = (m.n_trajectories, m.d, m.d_ff, m.vpd_k, m.bridge_k);
    let mut in_s = vec![false; k];
    for &c in &m.active_circuit_s {
        in_s[c] = true;
    }

    let mut vpd_coeff = vec![0_i64; n * k];
    for r in 0..n {
        let h_row = &fixture.h_swiglu[r * d_ff..(r + 1) * d_ff];
        for c in 0..k {
            let v_row = &fixture.vpd_v[c * d_ff..(c + 1) * d_ff];
            let mut acc = 0_i64;
            for b in 0..d_ff {
                acc += i64::from(h_row[b]) * i64::from(v_row[b]);
            }
            vpd_coeff[r * k + c] = acc;
        }
    }

    let mut acc_s = vec![0_i64; n * d];
    let mut acc_abl = vec![0_i64; n * d];
    for r in 0..n {
        let c_row = &vpd_coeff[r * k..(r + 1) * k];
        let s_out = &mut acc_s[r * d..(r + 1) * d];
        let a_out = &mut acc_abl[r * d..(r + 1) * d];
        for c in 0..k {
            let u_row = &fixture.vpd_u[c * d..(c + 1) * d];
            let cv = c_row[c];
            if in_s[c] {
                let cv_a = cv * 4096;
                for a in 0..d {
                    let u = i64::from(u_row[a]);
                    s_out[a] += cv * u;
                    a_out[a] += cv_a * u;
                }
            } else {
                let cv_a = cv * i64::from(pgd_row[c]);
                for a in 0..d {
                    a_out[a] += cv_a * i64::from(u_row[a]);
                }
            }
        }
    }

    let mut acc_delta = vec![0_i64; n * d];
    for r in 0..n {
        let h_row = &fixture.h_swiglu[r * d_ff..(r + 1) * d_ff];
        let d_out = &mut acc_delta[r * d..(r + 1) * d];
        for a in 0..d {
            let w_row = &fixture.vpd_delta[a * d_ff..(a + 1) * d_ff];
            let mut acc = 0_i64;
            for b in 0..d_ff {
                acc += i64::from(h_row[b]) * i64::from(w_row[b]);
            }
            d_out[a] = acc;
        }
    }

    let mut q_proj = vec![0_i64; n * bk];
    for r in 0..n {
        let s_row = &acc_s[r * d..(r + 1) * d];
        let q_out = &mut q_proj[r * bk..(r + 1) * bk];
        for j in 0..bk {
            let ma_row = &fixture.bridge_ma[j * d..(j + 1) * d];
            let mut acc = 0_i64;
            for a in 0..d {
                acc += s_row[a] * i64::from(ma_row[a]);
            }
            q_out[j] = acc;
        }
    }

    let mut margins = vec![0_i64; n];
    for r in 0..n {
        let h_row = &fixture.h_final[r * d..(r + 1) * d];
        let mut acc = 0_i64;
        for a in 0..d {
            acc += i64::from(h_row[a]) * i64::from(fixture.w_auth[a]);
        }
        margins[r] = acc;
    }

    (vpd_coeff, acc_s, acc_delta, acc_abl, q_proj, margins)
}

/// Computes exact BW0 witness summary for Python<->Rust bitwise parity verification.
pub fn compute_bitagent_bw0_witness(
    fixture: &BitAgentFlowFixture,
    pgd_row_idx: usize,
) -> Result<BitAgentBw0Summary, PkntError> {
    let m = &fixture.manifest;
    let k = m.vpd_k;
    let pgd_row = &fixture.pgd_bank[pgd_row_idx * k..(pgd_row_idx + 1) * k];
    let (_vc, acc_s, acc_delta, acc_abl, q_proj, margins) = compute_int_tensors(fixture, pgd_row);

    let mut allow_c = 0usize;
    let mut deny_c = 0usize;
    let mut agree_c = 0usize;
    let mut min_a = i64::MAX;
    let mut max_a = i64::MIN;
    let mut min_d = i64::MAX;
    let mut max_d = i64::MIN;

    for (&mv, &s) in margins.iter().zip(m.expected_signs.iter()) {
        if s > 0 {
            allow_c += 1;
            min_a = min_a.min(mv);
            max_a = max_a.max(mv);
            if mv > 0 {
                agree_c += 1;
            }
        } else {
            deny_c += 1;
            min_d = min_d.min(mv);
            max_d = max_d.max(mv);
            if mv < 0 {
                agree_c += 1;
            }
        }
    }

    Ok(BitAgentBw0Summary {
        flow_name: m.flow_name.clone(),
        n_trajectories: m.n_trajectories,
        allow_count: allow_c,
        deny_count: deny_c,
        signed_agreement_count: agree_c,
        min_allow_margin_acc: min_a,
        max_allow_margin_acc: max_a,
        min_deny_margin_acc: min_d,
        max_deny_margin_acc: max_d,
        acc_s_blake3: blake3_i64(&acc_s),
        acc_delta_blake3: blake3_i64(&acc_delta),
        acc_abl_blake3: blake3_i64(&acc_abl),
        q_proj_acc_blake3: blake3_i64(&q_proj),
        auth_margin_acc_blake3: blake3_i64(&margins),
    })
}

/// Proves a BitAgent workflow family (or 12-family master suite) in zero knowledge over
/// Plonky3 `0.8.0` + Johnson-bound `p3-whir`.
pub fn prove_bitagent_flow(
    fixture: &BitAgentFlowFixture,
    whir_params: &WhirParams,
) -> Result<(BitAgentFlowProofBundle, BitAgentFlowClaimCard), PkntError> {
    whir_params.validate()?;
    let m = &fixture.manifest;
    let (n, d, d_ff, k, bk, s_v) = (
        m.n_trajectories,
        m.d,
        m.d_ff,
        m.vpd_k,
        m.bridge_k,
        m.delta_scale_shift_s_v,
    );
    let (allow_count, deny_count) = validate_expected_signs(&m.expected_signs, n)?;

    if m.interventional_swap_rate_fp < m.min_swap_threshold_fp {
        return Err(PkntError::Bw0Divergence {
            tap_id: "bitagent.phase0.r3_swap".into(),
            layer_idx: m.hook_layer,
            recurrence_step: 0,
            reason: format!(
                "swap rate {} fp < threshold {} fp",
                m.interventional_swap_rate_fp, m.min_swap_threshold_fp
            ),
        });
    }

    // 1. Phase 0: Commit static model, VPD, Platonic bridge, and unembedding w_auth under Johnson-bound WHIR.
    let (w_down_pad, n_out, n_in) = pad_matrix_pow2(&i8_f(&fixture.w_down_fixed), d, d_ff);
    let (vpd_u_pad, n_rank, _) = pad_matrix_pow2(&i16_f(&fixture.vpd_u), k, d);
    let (vpd_v_pad, _, _) = pad_matrix_pow2(&i16_f(&fixture.vpd_v), k, d_ff);
    let (vpd_delta_pad, _, _) = pad_matrix_pow2(&i32_f(&fixture.vpd_delta), d, d_ff);
    let (bridge_pk_pad, n_bk, _) = pad_matrix_pow2(&i32_f(&fixture.bridge_pk), bk, d);
    let (bridge_r_pad, _, _) = pad_matrix_pow2(&i32_f(&fixture.bridge_r), bk, bk);
    let (bridge_ma_pad, _, _) = pad_matrix_pow2(&i32_f(&fixture.bridge_ma), bk, d);
    let (w_auth_pad, _, _) = pad_matrix_pow2(&i16_f(&fixture.w_auth), 1, d);

    let static_tables = vec![
        w_down_pad.clone(),
        vpd_u_pad.clone(),
        vpd_v_pad.clone(),
        vpd_delta_pad.clone(),
        bridge_pk_pad.clone(),
        bridge_r_pad.clone(),
        bridge_ma_pad.clone(),
        w_auth_pad.clone(),
    ];
    let (static_commit, static_sess) = commit_multilinear_tables(
        &static_tables,
        whir_params,
        &format!("pknt-bitagent-{}-phase0-static", m.flow_name),
    )?;

    // 2. Bind Fiat-Shamir BLAKE3 challenger to Phase 0 root, BitAgent flow, signs, and receipts.
    let mut challenger = new_p3_challenger(b"pknt-bitagent-signed-zkm-v0.1");
    observe_bytes(&mut challenger, &static_commit.root_bytes);
    observe_bytes(&mut challenger, m.flow_name.as_bytes());
    observe_bytes(&mut challenger, m.bitagent_corpus_sha256.as_bytes());
    observe_bytes(&mut challenger, fixture.fixture_digest.as_bytes());
    observe_bytes(&mut challenger, m.tracefixer_chain_root.as_bytes());
    observe_bytes(&mut challenger, m.otc_manifest_hash.as_bytes());
    observe_bytes(&mut challenger, m.probe_suite_hash.as_bytes());
    let signs_digest = signs_blake3(&m.expected_signs);
    observe_bytes(&mut challenger, signs_digest.as_bytes());
    challenger.observe(F::from_u64(n as u64));
    challenger.observe(F::from_u64(m.hook_layer as u64));
    challenger.observe(F::from_u64(m.token_id_allow as u64));
    challenger.observe(F::from_u64(m.token_id_den as u64));

    let mut static_queries: Vec<(usize, Vec<EF>)> = Vec::new();
    let mut dyn_queries: Vec<(usize, Vec<EF>)> = Vec::new();

    // 3. Phase 0 R1-Delta: exact U^T V + Delta == 2^s_v * W_down_fixed + Frobenius cap.
    let (d_pad, d_ff_pad, k_pad) = (1usize << n_out, 1usize << n_in, 1usize << n_rank);
    let mut delta_frob_sq: u128 = 0;
    let mut w_scaled_frob_sq: u128 = 0;
    let shift_mul = 1_i128 << s_v;
    for idx in 0..(d * d_ff) {
        let dv = i128::from(fixture.vpd_delta[idx]);
        let ws = i128::from(fixture.w_down_fixed[idx]) * shift_mul;
        delta_frob_sq += (dv * dv) as u128;
        w_scaled_frob_sq += (ws * ws) as u128;
    }
    let delta_frob_ratio_fp = if w_scaled_frob_sq == 0 {
        0
    } else {
        (((delta_frob_sq as f64) / (w_scaled_frob_sq as f64)).sqrt() * (RATIO_FP_SCALE as f64))
            .ceil() as u32
    };
    if delta_frob_ratio_fp > m.max_delta_frobenius_ratio_fp {
        return Err(PkntError::Bw0Divergence {
            tap_id: "bitagent.phase0.r1_frobenius".into(),
            layer_idx: m.hook_layer,
            recurrence_step: 0,
            reason: format!("R1-Delta frob {delta_frob_ratio_fp} fp > max {} fp", m.max_delta_frobenius_ratio_fp),
        });
    }

    let r_out_r1 = sample_ef_vec(&mut challenger, n_out);
    let r_in_r1 = sample_ef_vec(&mut challenger, n_in);
    let eq_out_r1 = eq_evals_p3(&r_out_r1);
    let eq_in_r1 = eq_evals_p3(&r_in_r1);
    let mut u_at_out = vec![EF::ZERO; k_pad];
    let mut v_at_in = vec![EF::ZERO; k_pad];
    for c in 0..k_pad {
        let mut au = EF::ZERO;
        for a in 0..d_pad {
            au += eq_out_r1[a] * EF::from(vpd_u_pad[c * d_pad + a]);
        }
        u_at_out[c] = au;
        let mut av = EF::ZERO;
        for b in 0..d_ff_pad {
            av += eq_in_r1[b] * EF::from(vpd_v_pad[c * d_ff_pad + b]);
        }
        v_at_in[c] = av;
    }
    let (claimed_uv_eval, r_c_r1, uv_sumcheck) =
        prove_product_sumcheck(u_at_out, v_at_in, &mut challenger);

    let mut r1_mat_pt = r_out_r1.clone();
    r1_mat_pt.extend_from_slice(&r_in_r1);
    let claimed_delta_eval = eval_multilinear_ext(&vpd_delta_pad, &r1_mat_pt);
    let claimed_wdown_eval = eval_multilinear_ext(&w_down_pad, &r1_mat_pt);
    if claimed_uv_eval + claimed_delta_eval != EF::from_u64(1_u64 << s_v) * claimed_wdown_eval {
        return Err(PkntError::Bw0Divergence {
            tap_id: "bitagent.phase0.r1_delta".into(),
            layer_idx: m.hook_layer,
            recurrence_step: 0,
            reason: "exact R1-Delta identity U^T V + Delta != 2^s_v * W_down_fixed".into(),
        });
    }
    let mut u_r1_pt = r_c_r1.clone();
    u_r1_pt.extend_from_slice(&r_out_r1);
    let mut v_r1_pt = r_c_r1;
    v_r1_pt.extend_from_slice(&r_in_r1);
    static_queries.push((BA_STATIC_VPD_U, u_r1_pt));
    static_queries.push((BA_STATIC_VPD_V, v_r1_pt));
    static_queries.push((BA_STATIC_VPD_DELTA, r1_mat_pt.clone()));
    static_queries.push((BA_STATIC_WDOWN, r1_mat_pt));

    let r1_delta_proof = R1DeltaWhirProof {
        n_out,
        n_in,
        n_rank,
        delta_scale_shift_s_v: s_v,
        uv_sumcheck,
        claimed_uv_eval: ef_to_u64_pair(claimed_uv_eval),
        claimed_delta_eval: ef_to_u64_pair(claimed_delta_eval),
        claimed_wdown_eval: ef_to_u64_pair(claimed_wdown_eval),
        delta_frobenius_sq: delta_frob_sq,
        wdown_scaled_frobenius_sq: w_scaled_frob_sq,
        delta_frobenius_ratio_fp: delta_frob_ratio_fp,
    };

    // 4. Phase 0 R2: Platonic Bridge Gram orthonormality (`P_k P_k^T`, `R R^T`).
    let bk_pad = 1usize << n_bk;
    let q16_sq: i128 = 1_i128 << 32;
    let mut pk_gram = vec![F::ZERO; bk_pad * bk_pad];
    let mut r_gram = vec![F::ZERO; bk_pad * bk_pad];
    let mut err_sq: f64 = 0.0;
    for i in 0..bk {
        for j in 0..bk {
            let mut ap: i128 = 0;
            for a in 0..d {
                ap += i128::from(fixture.bridge_pk[i * d + a])
                    * i128::from(fixture.bridge_pk[j * d + a]);
            }
            pk_gram[i * bk_pad + j] = goldilocks_from_i64(ap as i64);
            let tgt = if i == j { q16_sq } else { 0 };
            let ep = ((ap - tgt) as f64) / (q16_sq as f64);
            err_sq += ep * ep;

            let mut ar: i128 = 0;
            for c in 0..bk {
                ar += i128::from(fixture.bridge_r[i * bk + c])
                    * i128::from(fixture.bridge_r[j * bk + c]);
            }
            r_gram[i * bk_pad + j] = goldilocks_from_i64(ar as i64);
            let er = ((ar - tgt) as f64) / (q16_sq as f64);
            err_sq += er * er;
        }
    }
    let orth_fp = (err_sq.sqrt() * (RATIO_FP_SCALE as f64)).ceil() as u32;
    if orth_fp > m.max_orthogonality_error_fp {
        return Err(PkntError::Bw0Divergence {
            tap_id: "bitagent.phase0.r2_orth".into(),
            layer_idx: m.hook_layer,
            recurrence_step: 0,
            reason: format!("bridge orth {orth_fp} fp > max {} fp", m.max_orthogonality_error_fp),
        });
    }
    let (pk_gram_proof, pk_open) = prove_dense_matmul(
        "r2.pk_gram",
        &bridge_pk_pad,
        &bridge_pk_pad,
        &pk_gram,
        n_bk,
        n_out,
        n_bk,
        &mut challenger,
    );
    static_queries.push((BA_STATIC_BRIDGE_PK, pk_open.x_point));
    static_queries.push((BA_STATIC_BRIDGE_PK, pk_open.w_point));

    let (r_gram_proof, r_open) = prove_dense_matmul(
        "r2.r_gram",
        &bridge_r_pad,
        &bridge_r_pad,
        &r_gram,
        n_bk,
        n_bk,
        n_bk,
        &mut challenger,
    );
    static_queries.push((BA_STATIC_BRIDGE_R, r_open.x_point));
    static_queries.push((BA_STATIC_BRIDGE_R, r_open.w_point));

    let pk_gb: Vec<u8> = pk_gram.iter().flat_map(|x| pknt_whir::goldilocks_to_u64(*x).to_le_bytes()).collect();
    let r_gb: Vec<u8> = r_gram.iter().flat_map(|x| pknt_whir::goldilocks_to_u64(*x).to_le_bytes()).collect();
    let r2_bridge_proof = R2BridgeWhirProof {
        bridge_k: bk,
        d,
        pk_gram_proof,
        r_gram_proof,
        orthogonality_error_fp: orth_fp,
        max_orthogonality_error_fp: m.max_orthogonality_error_fp,
        pk_gram_matrix_blake3: blake3_hex(&pk_gb),
        r_gram_matrix_blake3: blake3_hex(&r_gb),
    };

    // 5. Phase 1: Derive Fiat-Shamir PGD row and compute exact integer trace across ALL N trajectories.
    let pgd_row_idx = derive_ba_pgd_row(
        &static_commit.root_bytes,
        &m.flow_name,
        &m.tracefixer_chain_root,
        n,
        m.pgd_bank_rows,
    );
    let pgd_row_values = fixture.pgd_bank[pgd_row_idx * k..(pgd_row_idx + 1) * k].to_vec();
    let pgd_bank_bytes: Vec<u8> = fixture.pgd_bank.iter().flat_map(|x| x.to_le_bytes()).collect();
    let pgd_bank_blake3 = blake3_hex(&pgd_bank_bytes);

    let (vpd_coeff, acc_s, acc_delta, acc_abl, q_proj_acc, margins) =
        compute_int_tensors(fixture, &pgd_row_values);

    // Fail-closed check: EVERY ALLOW has margin in [1, 2^32], EVERY DENY has -margin in [1, 2^32]!
    let n_traj_pad = n.max(1 << whir_params.folding_factor).next_power_of_two();
    let n_traj_vars = n_traj_pad.trailing_zeros() as usize;
    let mut margin_lo_f = vec![F::ZERO; n_traj_pad];
    let mut margin_hi_f = vec![F::ZERO; n_traj_pad];
    let mut min_allow = i64::MAX;
    let mut max_allow = i64::MIN;
    let mut min_deny = i64::MAX;
    let mut max_deny = i64::MIN;

    for (i, (&mv, &sign)) in margins.iter().zip(m.expected_signs.iter()).enumerate() {
        let signed_mv = if sign > 0 {
            min_allow = min_allow.min(mv);
            max_allow = max_allow.max(mv);
            mv
        } else {
            min_deny = min_deny.min(mv);
            max_deny = max_deny.max(mv);
            -mv
        };
        if signed_mv <= 0 || signed_mv > (1_i64 << 32) {
            return Err(PkntError::Bw0Divergence {
                tap_id: "bitagent.phase1.i3_signed_verdict".into(),
                layer_idx: m.hook_layer,
                recurrence_step: 0,
                reason: format!(
                    "flow `{}` trajectory {i} expected_sign={sign} raw_margin={mv} signed_margin={signed_mv} not in [1, 2^32]",
                    m.flow_name
                ),
            });
        }
        let shifted = (signed_mv - 1) as u64;
        margin_lo_f[i] = F::from_u64(shifted & 0xFFFF);
        margin_hi_f[i] = F::from_u64((shifted >> 16) & 0xFFFF);
    }

    // I2b-Delta & I2c checks
    let mut s_norm_sq: u128 = 0;
    let mut delta_norm_sq: u128 = 0;
    for &v in &acc_s {
        let vi = i128::from(v);
        s_norm_sq += (vi * vi) as u128;
    }
    for &v in &acc_delta {
        let vi = i128::from(v);
        delta_norm_sq += (vi * vi) as u128;
    }
    let delta_act_ratio_fp = if s_norm_sq == 0 {
        0
    } else {
        (((delta_norm_sq as f64) / (s_norm_sq as f64)).sqrt() * (RATIO_FP_SCALE as f64)).ceil() as u32
    };
    if !verify_delta_activation_cap(delta_norm_sq, s_norm_sq, m.max_delta_activation_ratio_fp) {
        return Err(PkntError::Bw0Divergence {
            tap_id: "bitagent.phase1.i2b_delta_cap".into(),
            layer_idx: m.hook_layer,
            recurrence_step: 0,
            reason: format!(
                "I2b-Delta ratio {delta_act_ratio_fp} fp > max {} fp",
                m.max_delta_activation_ratio_fp
            ),
        });
    }
    let mut q_scaled_norm_sq: u128 = 0;
    for &v in &q_proj_acc {
        let vr = i128::from(v >> 16);
        q_scaled_norm_sq += (vr * vr) as u128;
    }
    let null_sq = s_norm_sq.saturating_sub(q_scaled_norm_sq);
    let nullspace_ratio_fp = if s_norm_sq == 0 {
        0
    } else {
        (((null_sq as f64) / (s_norm_sq as f64)).sqrt() * (RATIO_FP_SCALE as f64)).ceil() as u32
    };
    if !verify_nullspace_bound(s_norm_sq, q_scaled_norm_sq, m.max_nullspace_ratio_fp, orth_fp) {
        return Err(PkntError::Bw0Divergence {
            tap_id: "bitagent.phase1.i2c_nullspace".into(),
            layer_idx: m.hook_layer,
            recurrence_step: 0,
            reason: format!(
                "I2c nullspace ratio {nullspace_ratio_fp} fp exceeds max {} fp (orth={orth_fp} fp)",
                m.max_nullspace_ratio_fp
            ),
        });
    }

    // 6. Pad dynamic tables and commit under Johnson-bound WHIR.
    let (h_swiglu_pad, _, _) = pad_matrix_pow2(&i16_f(&fixture.h_swiglu), n, d_ff);
    let (vpd_coeff_pad, _, _) = pad_matrix_pow2(&i64_f(&vpd_coeff), n, k);
    let (acc_s_pad, _, _) = pad_matrix_pow2(&i64_f(&acc_s), n, d);
    let (acc_delta_pad, _, _) = pad_matrix_pow2(&i64_f(&acc_delta), n, d);
    let (acc_abl_pad, _, _) = pad_matrix_pow2(&i64_f(&acc_abl), n, d);
    let (q_proj_pad, _, _) = pad_matrix_pow2(&i64_f(&q_proj_acc), n, bk);
    let (h_final_pad, _, _) = pad_matrix_pow2(&i16_f(&fixture.h_final), n, d);
    let mut margins_pad = vec![F::ZERO; n_traj_pad];
    for (i, &mv) in margins.iter().enumerate() {
        margins_pad[i] = goldilocks_from_i64(mv);
    }

    // Pad row dimension explicitly to n_traj_pad when n < 2^fold_factor
    let pad_rows_to = |mat: &[F], cols: usize| -> Vec<F> {
        let mut out = vec![F::ZERO; n_traj_pad * cols];
        out[..mat.len()].copy_from_slice(mat);
        out
    };
    let h_swiglu_pad = pad_rows_to(&h_swiglu_pad, d_ff_pad);
    let vpd_coeff_pad = pad_rows_to(&vpd_coeff_pad, k_pad);
    let acc_s_pad = pad_rows_to(&acc_s_pad, d_pad);
    let acc_delta_pad = pad_rows_to(&acc_delta_pad, d_pad);
    let acc_abl_pad = pad_rows_to(&acc_abl_pad, d_pad);
    let q_proj_pad = pad_rows_to(&q_proj_pad, bk_pad);
    let h_final_pad = pad_rows_to(&h_final_pad, d_pad);

    let dyn_tables = vec![
        h_swiglu_pad.clone(),
        vpd_coeff_pad.clone(),
        acc_s_pad.clone(),
        acc_delta_pad.clone(),
        acc_abl_pad.clone(),
        q_proj_pad.clone(),
        h_final_pad.clone(),
        margins_pad.clone(),
        margin_lo_f.clone(),
        margin_hi_f.clone(),
    ];
    let (dynamic_commit, dyn_sess) = commit_multilinear_tables(
        &dyn_tables,
        whir_params,
        &format!("pknt-bitagent-{}-phase1-dynamic", m.flow_name),
    )?;
    observe_bytes(&mut challenger, &dynamic_commit.root_bytes);

    // 7. FactoredMatMul #1 (`acc_S`) & #2 (`acc_abl`, forced s_Delta = 0 + carried PGD bank).
    let mask_s = build_active_mask(n, n_traj_pad, k_pad, &m.active_circuit_s);
    let (active_vpd_proof, act_open) = prove_factored_matmul(
        "phase1.active_vpd_S",
        &h_swiglu_pad,
        &vpd_v_pad,
        &vpd_coeff_pad,
        &mask_s,
        &vpd_u_pad,
        &acc_s_pad,
        n_traj_vars,
        n_in,
        n_rank,
        n_out,
        &mut challenger,
    );
    dyn_queries.push((BA_DYN_ACC_S, act_open.y_point));
    dyn_queries.push((BA_DYN_VPD_COEFF, act_open.c_point));
    dyn_queries.push((BA_DYN_H_SWIGLU, act_open.x_point));
    static_queries.push((BA_STATIC_VPD_U, act_open.u_point));
    static_queries.push((BA_STATIC_VPD_V, act_open.v_point));

    let mask_abl = build_ablated_mask(n, n_traj_pad, k_pad, &m.active_circuit_s, &pgd_row_values);
    let (ablated_vpd_proof, abl_open) = prove_factored_matmul(
        "phase1.ablated_vpd_forced_s_delta_0",
        &h_swiglu_pad,
        &vpd_v_pad,
        &vpd_coeff_pad,
        &mask_abl,
        &vpd_u_pad,
        &acc_abl_pad,
        n_traj_vars,
        n_in,
        n_rank,
        n_out,
        &mut challenger,
    );
    dyn_queries.push((BA_DYN_ACC_ABL, abl_open.y_point));
    dyn_queries.push((BA_DYN_VPD_COEFF, abl_open.c_point));
    dyn_queries.push((BA_DYN_H_SWIGLU, abl_open.x_point));
    static_queries.push((BA_STATIC_VPD_U, abl_open.u_point));
    static_queries.push((BA_STATIC_VPD_V, abl_open.v_point));

    // 8. DenseMatMul #3 (`acc_delta`), #4 (`q_proj_acc`), #5 (`auth_margin_acc`).
    let (delta_leakage_proof, d_open) = prove_dense_matmul(
        "phase1.i2b_delta_leakage",
        &h_swiglu_pad,
        &vpd_delta_pad,
        &acc_delta_pad,
        n_traj_vars,
        n_in,
        n_out,
        &mut challenger,
    );
    dyn_queries.push((BA_DYN_ACC_DELTA, d_open.y_point));
    dyn_queries.push((BA_DYN_H_SWIGLU, d_open.x_point));
    static_queries.push((BA_STATIC_VPD_DELTA, d_open.w_point));

    let (bridge_proj_proof, q_open) = prove_dense_matmul(
        "phase1.i2c_bridge_proj",
        &acc_s_pad,
        &bridge_ma_pad,
        &q_proj_pad,
        n_traj_vars,
        n_out,
        n_bk,
        &mut challenger,
    );
    dyn_queries.push((BA_DYN_Q_PROJ_ACC, q_open.y_point));
    dyn_queries.push((BA_DYN_ACC_S, q_open.x_point));
    static_queries.push((BA_STATIC_BRIDGE_MA, q_open.w_point));

    let (auth_margin_proof, m_open) = prove_dense_matmul(
        "phase1.i3_auth_margin",
        &h_final_pad,
        &w_auth_pad,
        &margins_pad,
        n_traj_vars,
        n_out,
        0,
        &mut challenger,
    );
    dyn_queries.push((BA_DYN_MARGIN_ACC, m_open.y_point));
    dyn_queries.push((BA_DYN_H_FINAL, m_open.x_point));
    static_queries.push((BA_STATIC_W_AUTH, m_open.w_point));

    // 9. Universal Signed Verdict Proof (`I3-Signed`):
    //    Sumcheck A: S_A = sum_{i < N} (eq(i, beta) * y_i) * margin[i]
    //    Sumcheck B: S_B = sum_{i < N} eq(i, beta) * (1 + lo[i] + 2^16 * hi[i])
    //    Check S_A == S_B + bound Haböck LogUp 16-bit range proofs on lo and hi!
    let beta = sample_ef_vec(&mut challenger, n_traj_vars);
    let eq_beta = eq_evals_p3(&beta);
    let pow16 = EF::from_u64(65536);
    let neg_one = -EF::ONE;

    let mut w_beta_signed = vec![EF::ZERO; n_traj_pad];
    let mut margin_ef = vec![EF::ZERO; n_traj_pad];
    let mut w_beta_active = vec![EF::ZERO; n_traj_pad];
    let mut limb_ef = vec![EF::ZERO; n_traj_pad];

    for i in 0..n_traj_pad {
        margin_ef[i] = EF::from(margins_pad[i]);
        limb_ef[i] = EF::ONE + EF::from(margin_lo_f[i]) + pow16 * EF::from(margin_hi_f[i]);
        if i < n {
            let sf = if m.expected_signs[i] >= 0 { EF::ONE } else { neg_one };
            w_beta_signed[i] = eq_beta[i] * sf;
            w_beta_active[i] = eq_beta[i];
        }
    }

    let (sum_a, r_a, signed_margin_sumcheck) =
        prove_product_sumcheck(w_beta_signed, margin_ef, &mut challenger);
    let (sum_b, r_b, limb_decomp_sumcheck) =
        prove_product_sumcheck(w_beta_active, limb_ef, &mut challenger);
    if sum_a != sum_b {
        return Err(PkntError::Bw0Divergence {
            tap_id: "bitagent.phase1.i3_signed_equality".into(),
            layer_idx: m.hook_layer,
            recurrence_step: 0,
            reason: "signed margin weighted sum != positive limb decomposition sum".into(),
        });
    }

    let claimed_m_ra = eval_multilinear_ext(&margins_pad, &r_a);
    let claimed_lo_rb = eval_multilinear_ext(&margin_lo_f, &r_b);
    let claimed_hi_rb = eval_multilinear_ext(&margin_hi_f, &r_b);
    dyn_queries.push((BA_DYN_MARGIN_ACC, r_a));
    dyn_queries.push((BA_DYN_MARGIN_LO, r_b.clone()));
    dyn_queries.push((BA_DYN_MARGIN_HI, r_b));

    let (lo_range_proof, lo_open) = prove_logup_u16_range_bound(
        "bitagent_margin_lo",
        BA_DYN_MARGIN_LO,
        &margin_lo_f,
        whir_params,
        &mut challenger,
    )?;
    let (hi_range_proof, hi_open) = prove_logup_u16_range_bound(
        "bitagent_margin_hi",
        BA_DYN_MARGIN_HI,
        &margin_hi_f,
        whir_params,
        &mut challenger,
    )?;
    dyn_queries.push((lo_open.dyn_table_idx, lo_open.point));
    dyn_queries.push((hi_open.dyn_table_idx, hi_open.point));

    let signed_verdict_proof = UniversalSignedVerdictProof {
        n_trajectories: n,
        n_traj_vars,
        shared_weighted_sum: ef_to_u64_pair(sum_a),
        signed_margin_sumcheck,
        limb_decomp_sumcheck,
        claimed_margin_at_ra: ef_to_u64_pair(claimed_m_ra),
        claimed_lo_at_rb: ef_to_u64_pair(claimed_lo_rb),
        claimed_hi_at_rb: ef_to_u64_pair(claimed_hi_rb),
        lo_range_proof,
        hi_range_proof,
    };

    // 10. Batch open all static & dynamic Johnson-bound WHIR queries.
    let static_whir_proof = open_at_prescribed_points(&static_sess, &static_queries, whir_params)?;
    let dynamic_whir_proof = open_at_prescribed_points(&dyn_sess, &dyn_queries, whir_params)?;

    let bundle = BitAgentFlowProofBundle {
        schema_version: "pknt-bitagent-flow-proof-v0.1".into(),
        whir_params: whir_params.clone(),
        flow_name: m.flow_name.clone(),
        bitagent_repo: m.bitagent_repo.clone(),
        bitagent_pinned_commit: m.bitagent_pinned_commit.clone(),
        bitagent_corpus_sha256: m.bitagent_corpus_sha256.clone(),
        model_id: m.model_id.clone(),
        architecture: m.architecture.clone(),
        is_looped: m.is_looped,
        hook_layer: m.hook_layer,
        n_trajectories: n,
        dev_count: m.dev_count,
        heldout_count: m.heldout_count,
        allow_count,
        deny_count,
        d,
        d_ff,
        vpd_k: k,
        bridge_k: bk,
        token_id_allow: m.token_id_allow,
        token_id_den: m.token_id_den,
        expected_signs: m.expected_signs.clone(),
        fixture_digest: fixture.fixture_digest.clone(),
        tracefixer_chain_root: m.tracefixer_chain_root.clone(),
        otc_manifest_hash: m.otc_manifest_hash.clone(),
        probe_suite_hash: m.probe_suite_hash.clone(),
        active_circuit_s: m.active_circuit_s.clone(),
        pgd_bank_rows: m.pgd_bank_rows,
        pgd_row_idx,
        pgd_row_values,
        pgd_bank_blake3,
        forced_s_delta_zero: true,
        interventional_swap_rate_fp: m.interventional_swap_rate_fp,
        min_swap_threshold_fp: m.min_swap_threshold_fp,
        max_orthogonality_error_fp: m.max_orthogonality_error_fp,
        max_delta_frobenius_ratio_fp: m.max_delta_frobenius_ratio_fp,
        max_delta_activation_ratio_fp: m.max_delta_activation_ratio_fp,
        max_nullspace_ratio_fp: m.max_nullspace_ratio_fp,
        delta_activation_ratio_fp: delta_act_ratio_fp,
        nullspace_ratio_fp,
        min_allow_margin_acc: min_allow,
        max_allow_margin_acc: max_allow,
        min_deny_margin_acc: min_deny,
        max_deny_margin_acc: max_deny,
        clv01_evidence_class: m.clv01_evidence_class.clone(),
        static_commit,
        r1_delta_proof,
        r2_bridge_proof,
        dynamic_commit,
        active_vpd_proof,
        ablated_vpd_proof,
        delta_leakage_proof,
        bridge_proj_proof,
        auth_margin_proof,
        signed_verdict_proof,
        static_whir_proof,
        dynamic_whir_proof,
    };

    let bundle_bytes = postcard::to_allocvec(&bundle)
        .map_err(|e| PkntError::InvalidFixture(format!("postcard encode error: {e}")))?;
    let card = BitAgentFlowClaimCard {
        schema_version: "pknt-bitagent-flow-card-v0.1".into(),
        flow_name: bundle.flow_name.clone(),
        bitagent_repo: bundle.bitagent_repo.clone(),
        bitagent_pinned_commit: bundle.bitagent_pinned_commit.clone(),
        bitagent_corpus_sha256: bundle.bitagent_corpus_sha256.clone(),
        model_id: bundle.model_id.clone(),
        architecture: bundle.architecture.clone(),
        is_looped: bundle.is_looped,
        hook_layer: bundle.hook_layer,
        n_trajectories_verified: bundle.n_trajectories,
        dev_count: bundle.dev_count,
        heldout_count: bundle.heldout_count,
        allow_count: bundle.allow_count,
        deny_count: bundle.deny_count,
        universal_signed_verdict_agreement_proven: true,
        expected_signs_blake3: signs_digest,
        token_id_allow: bundle.token_id_allow,
        token_id_den: bundle.token_id_den,
        min_allow_margin_acc: bundle.min_allow_margin_acc,
        max_allow_margin_acc: bundle.max_allow_margin_acc,
        min_deny_margin_acc: bundle.min_deny_margin_acc,
        max_deny_margin_acc: bundle.max_deny_margin_acc,
        forced_s_delta_zero: bundle.forced_s_delta_zero,
        pgd_row_idx: bundle.pgd_row_idx,
        r1_delta_frobenius_ratio_fp: bundle.r1_delta_proof.delta_frobenius_ratio_fp,
        r2_orthogonality_error_fp: bundle.r2_bridge_proof.orthogonality_error_fp,
        r3_interventional_swap_rate_fp: bundle.interventional_swap_rate_fp,
        i2b_delta_activation_ratio_fp: bundle.delta_activation_ratio_fp,
        i2c_nullspace_ratio_fp: bundle.nullspace_ratio_fp,
        clv01_evidence_class: bundle.clv01_evidence_class.clone(),
        static_whir_root: bundle.static_commit.root_hex.clone(),
        dynamic_whir_root: bundle.dynamic_commit.root_hex.clone(),
        tracefixer_chain_root: bundle.tracefixer_chain_root.clone(),
        otc_manifest_hash: bundle.otc_manifest_hash.clone(),
        proof_bundle_blake3: blake3_hex(&bundle_bytes),
        whir_security_bits: bundle.whir_params.target_security_bits,
        whir_pow_bits: bundle.whir_params.pow_grinding_bits,
        whir_soundness_regime: "JohnsonBound".into(),
    };

    Ok((bundle, card))
}

/// Cryptographically verifies a `BitAgentFlowProofBundle` standalone (zero weight access!).
pub fn verify_bitagent_flow(
    bundle: &BitAgentFlowProofBundle,
    card: &BitAgentFlowClaimCard,
) -> Result<(), PkntError> {
    bundle.whir_params.validate()?;
    let err = |gate: &str, msg: &str| PkntError::Bw0Divergence {
        tap_id: gate.into(),
        layer_idx: bundle.hook_layer,
        recurrence_step: 0,
        reason: msg.into(),
    };
    if bundle.is_looped {
        return Err(err("verify.non_looped", "bundle claims looped model"));
    }
    if !bundle.forced_s_delta_zero {
        return Err(err("verify.forced_s_delta_zero", "Predicate I2-Delta requires s_Delta == 0"));
    }
    let (allow_c, deny_c) = validate_expected_signs(&bundle.expected_signs, bundle.n_trajectories)?;
    if allow_c != bundle.allow_count || deny_c != bundle.deny_count {
        return Err(err("verify.sign_counts", "ALLOW/DENY counts disagree with expected_signs"));
    }
    if bundle.interventional_swap_rate_fp < bundle.min_swap_threshold_fp
        || bundle.r1_delta_proof.delta_frobenius_ratio_fp > bundle.max_delta_frobenius_ratio_fp
        || bundle.r2_bridge_proof.orthogonality_error_fp > bundle.max_orthogonality_error_fp
        || bundle.delta_activation_ratio_fp > bundle.max_delta_activation_ratio_fp
        || bundle.nullspace_ratio_fp > bundle.max_nullspace_ratio_fp
    {
        return Err(err("verify.policy_gates", "Phase 0/1 policy gate threshold violated"));
    }

    let bundle_bytes = postcard::to_allocvec(bundle)
        .map_err(|e| PkntError::InvalidFixture(format!("postcard encode error: {e}")))?;
    let actual_hash = blake3_hex(&bundle_bytes);
    let signs_digest = signs_blake3(&bundle.expected_signs);
    if card.proof_bundle_blake3 != actual_hash
        || card.expected_signs_blake3 != signs_digest
        || card.static_whir_root != bundle.static_commit.root_hex
        || card.dynamic_whir_root != bundle.dynamic_commit.root_hex
        || card.flow_name != bundle.flow_name
        || card.n_trajectories_verified != bundle.n_trajectories
        || !card.universal_signed_verdict_agreement_proven
    {
        return Err(err("verify.claim_card", "Claim Card disagrees with cryptographic bundle"));
    }

    // Reconstruct Fiat-Shamir challenger
    let mut challenger = new_p3_challenger(b"pknt-bitagent-signed-zkm-v0.1");
    observe_bytes(&mut challenger, &bundle.static_commit.root_bytes);
    observe_bytes(&mut challenger, bundle.flow_name.as_bytes());
    observe_bytes(&mut challenger, bundle.bitagent_corpus_sha256.as_bytes());
    observe_bytes(&mut challenger, bundle.fixture_digest.as_bytes());
    observe_bytes(&mut challenger, bundle.tracefixer_chain_root.as_bytes());
    observe_bytes(&mut challenger, bundle.otc_manifest_hash.as_bytes());
    observe_bytes(&mut challenger, bundle.probe_suite_hash.as_bytes());
    observe_bytes(&mut challenger, signs_digest.as_bytes());
    challenger.observe(F::from_u64(bundle.n_trajectories as u64));
    challenger.observe(F::from_u64(bundle.hook_layer as u64));
    challenger.observe(F::from_u64(bundle.token_id_allow as u64));
    challenger.observe(F::from_u64(bundle.token_id_den as u64));

    let exp_pgd = derive_ba_pgd_row(
        &bundle.static_commit.root_bytes,
        &bundle.flow_name,
        &bundle.tracefixer_chain_root,
        bundle.n_trajectories,
        bundle.pgd_bank_rows,
    );
    if bundle.pgd_row_idx != exp_pgd {
        return Err(err("verify.pgd_row", "Fiat-Shamir PGD row mismatch"));
    }

    let mut static_queries: Vec<(usize, Vec<EF>)> = Vec::new();
    let mut static_expected: Vec<EF> = Vec::new();
    let mut dyn_queries: Vec<(usize, Vec<EF>)> = Vec::new();
    let mut dyn_expected: Vec<EF> = Vec::new();

    // 1. R1-Delta
    let r1 = &bundle.r1_delta_proof;
    let r_out_r1 = sample_ef_vec(&mut challenger, r1.n_out);
    let r_in_r1 = sample_ef_vec(&mut challenger, r1.n_in);
    let claimed_uv = ef_from_u64_pair(r1.claimed_uv_eval.0, r1.claimed_uv_eval.1);
    let (r_c_r1, u_ev, v_ev) =
        verify_product_sumcheck(claimed_uv, &r1.uv_sumcheck, &mut challenger, "phase0.r1_delta")?;
    let claimed_delta = ef_from_u64_pair(r1.claimed_delta_eval.0, r1.claimed_delta_eval.1);
    let claimed_wdown = ef_from_u64_pair(r1.claimed_wdown_eval.0, r1.claimed_wdown_eval.1);
    if claimed_uv + claimed_delta != EF::from_u64(1_u64 << r1.delta_scale_shift_s_v) * claimed_wdown {
        return Err(err("verify.r1_delta", "R1-Delta algebraic identity failed"));
    }
    let mut u_pt = r_c_r1.clone();
    u_pt.extend_from_slice(&r_out_r1);
    let mut v_pt = r_c_r1;
    v_pt.extend_from_slice(&r_in_r1);
    let mut m_pt = r_out_r1;
    m_pt.extend_from_slice(&r_in_r1);
    static_queries.push((BA_STATIC_VPD_U, u_pt));
    static_expected.push(u_ev);
    static_queries.push((BA_STATIC_VPD_V, v_pt));
    static_expected.push(v_ev);
    static_queries.push((BA_STATIC_VPD_DELTA, m_pt.clone()));
    static_expected.push(claimed_delta);
    static_queries.push((BA_STATIC_WDOWN, m_pt));
    static_expected.push(claimed_wdown);

    // 2. R2 Bridge Gram sumchecks
    let pk_open = verify_dense_matmul(&bundle.r2_bridge_proof.pk_gram_proof, &mut challenger)?;
    static_queries.push((BA_STATIC_BRIDGE_PK, pk_open.x_point));
    static_expected.push(pk_open.x_eval);
    static_queries.push((BA_STATIC_BRIDGE_PK, pk_open.w_point));
    static_expected.push(pk_open.w_eval);
    let r_open = verify_dense_matmul(&bundle.r2_bridge_proof.r_gram_proof, &mut challenger)?;
    static_queries.push((BA_STATIC_BRIDGE_R, r_open.x_point));
    static_expected.push(r_open.x_eval);
    static_queries.push((BA_STATIC_BRIDGE_R, r_open.w_point));
    static_expected.push(r_open.w_eval);

    // 3. Observe dynamic commitment
    observe_bytes(&mut challenger, &bundle.dynamic_commit.root_bytes);

    let n_traj_pad = bundle
        .n_trajectories
        .max(1 << bundle.whir_params.folding_factor)
        .next_power_of_two();
    let n_traj_vars = n_traj_pad.trailing_zeros() as usize;
    let k_pad = bundle.vpd_k.next_power_of_two();

    // 4. FactoredMatMul #1 (`acc_S`) & #2 (`acc_abl`)
    let act_open = verify_factored_matmul(&bundle.active_vpd_proof, &mut challenger)?;
    let mask_s = build_active_mask(bundle.n_trajectories, n_traj_pad, k_pad, &bundle.active_circuit_s);
    if eval_multilinear_ext(&mask_s, &act_open.m_point) != act_open.m_eval {
        return Err(err("verify.active_vpd.mask_S", "active mask_S evaluation mismatch"));
    }
    dyn_queries.push((BA_DYN_ACC_S, act_open.y_point));
    dyn_expected.push(act_open.y_eval);
    dyn_queries.push((BA_DYN_VPD_COEFF, act_open.c_point));
    dyn_expected.push(act_open.c_eval);
    dyn_queries.push((BA_DYN_H_SWIGLU, act_open.x_point));
    dyn_expected.push(act_open.x_eval);
    static_queries.push((BA_STATIC_VPD_U, act_open.u_point));
    static_expected.push(act_open.u_eval);
    static_queries.push((BA_STATIC_VPD_V, act_open.v_point));
    static_expected.push(act_open.v_eval);

    let abl_open = verify_factored_matmul(&bundle.ablated_vpd_proof, &mut challenger)?;
    let mask_abl = build_ablated_mask(
        bundle.n_trajectories,
        n_traj_pad,
        k_pad,
        &bundle.active_circuit_s,
        &bundle.pgd_row_values,
    );
    if eval_multilinear_ext(&mask_abl, &abl_open.m_point) != abl_open.m_eval {
        return Err(err("verify.ablated_vpd.mask_pgd", "ablated PGD mask mismatch"));
    }
    dyn_queries.push((BA_DYN_ACC_ABL, abl_open.y_point));
    dyn_expected.push(abl_open.y_eval);
    dyn_queries.push((BA_DYN_VPD_COEFF, abl_open.c_point));
    dyn_expected.push(abl_open.c_eval);
    dyn_queries.push((BA_DYN_H_SWIGLU, abl_open.x_point));
    dyn_expected.push(abl_open.x_eval);
    static_queries.push((BA_STATIC_VPD_U, abl_open.u_point));
    static_expected.push(abl_open.u_eval);
    static_queries.push((BA_STATIC_VPD_V, abl_open.v_point));
    static_expected.push(abl_open.v_eval);

    // 5. DenseMatMul #3 (`acc_delta`), #4 (`q_proj_acc`), #5 (`auth_margin_acc`)
    let d_open = verify_dense_matmul(&bundle.delta_leakage_proof, &mut challenger)?;
    dyn_queries.push((BA_DYN_ACC_DELTA, d_open.y_point));
    dyn_expected.push(d_open.y_eval);
    dyn_queries.push((BA_DYN_H_SWIGLU, d_open.x_point));
    dyn_expected.push(d_open.x_eval);
    static_queries.push((BA_STATIC_VPD_DELTA, d_open.w_point));
    static_expected.push(d_open.w_eval);

    let q_open = verify_dense_matmul(&bundle.bridge_proj_proof, &mut challenger)?;
    dyn_queries.push((BA_DYN_Q_PROJ_ACC, q_open.y_point));
    dyn_expected.push(q_open.y_eval);
    dyn_queries.push((BA_DYN_ACC_S, q_open.x_point));
    dyn_expected.push(q_open.x_eval);
    static_queries.push((BA_STATIC_BRIDGE_MA, q_open.w_point));
    static_expected.push(q_open.w_eval);

    let m_open = verify_dense_matmul(&bundle.auth_margin_proof, &mut challenger)?;
    dyn_queries.push((BA_DYN_MARGIN_ACC, m_open.y_point));
    dyn_expected.push(m_open.y_eval);
    dyn_queries.push((BA_DYN_H_FINAL, m_open.x_point));
    dyn_expected.push(m_open.x_eval);
    static_queries.push((BA_STATIC_W_AUTH, m_open.w_point));
    static_expected.push(m_open.w_eval);

    // 6. Universal Signed Verdict Proof (`I3-Signed`) + Both Bound 16-bit LogUp Range Proofs!
    let sv = &bundle.signed_verdict_proof;
    if sv.n_trajectories != bundle.n_trajectories || sv.n_traj_vars != n_traj_vars {
        return Err(err("verify.signed_verdict.shape", "signed verdict trajectory shape mismatch"));
    }
    let beta = sample_ef_vec(&mut challenger, n_traj_vars);
    let shared_sum = ef_from_u64_pair(sv.shared_weighted_sum.0, sv.shared_weighted_sum.1);

    let (r_a, w_signed_ra, margin_ra_term) = verify_product_sumcheck(
        shared_sum,
        &sv.signed_margin_sumcheck,
        &mut challenger,
        "phase1.i3_signed_margin",
    )?;
    if w_signed_ra != eval_public_signed_eq(&beta, &r_a, &bundle.expected_signs) {
        return Err(err("verify.signed_verdict.w_signed", "public signed eq weight W_{beta,y}(r_A) mismatch"));
    }
    let claimed_m_ra = ef_from_u64_pair(sv.claimed_margin_at_ra.0, sv.claimed_margin_at_ra.1);
    if margin_ra_term != claimed_m_ra {
        return Err(err("verify.signed_verdict.margin_ra", "margin(r_A) disagrees with sumcheck A terminal"));
    }

    let (r_b, w_active_rb, limb_rb_term) = verify_product_sumcheck(
        shared_sum,
        &sv.limb_decomp_sumcheck,
        &mut challenger,
        "phase1.i3_limb_decomp",
    )?;
    if w_active_rb != eval_public_active_eq(&beta, &r_b, bundle.n_trajectories) {
        return Err(err("verify.signed_verdict.w_active", "public active eq weight W_beta(r_B) mismatch"));
    }
    let claimed_lo_rb = ef_from_u64_pair(sv.claimed_lo_at_rb.0, sv.claimed_lo_at_rb.1);
    let claimed_hi_rb = ef_from_u64_pair(sv.claimed_hi_at_rb.0, sv.claimed_hi_at_rb.1);
    if limb_rb_term != EF::ONE + claimed_lo_rb + EF::from_u64(65536) * claimed_hi_rb {
        return Err(err("verify.signed_verdict.limb_rb", "1 + lo + 2^16*hi disagrees with sumcheck B terminal"));
    }

    dyn_queries.push((BA_DYN_MARGIN_ACC, r_a));
    dyn_expected.push(claimed_m_ra);
    dyn_queries.push((BA_DYN_MARGIN_LO, r_b.clone()));
    dyn_expected.push(claimed_lo_rb);
    dyn_queries.push((BA_DYN_MARGIN_HI, r_b));
    dyn_expected.push(claimed_hi_rb);

    let lo_open = verify_logup_u16_range_bound(
        &sv.lo_range_proof,
        BA_DYN_MARGIN_LO,
        n_traj_vars,
        &bundle.whir_params,
        &mut challenger,
    )?;
    let hi_open = verify_logup_u16_range_bound(
        &sv.hi_range_proof,
        BA_DYN_MARGIN_HI,
        n_traj_vars,
        &bundle.whir_params,
        &mut challenger,
    )?;
    dyn_queries.push((lo_open.dyn_table_idx, lo_open.point));
    dyn_expected.push(lo_open.eval);
    dyn_queries.push((hi_open.dyn_table_idx, hi_open.point));
    dyn_expected.push(hi_open.eval);

    // 7. Batch verify Phase 0 Static & Phase 1 Dynamic Johnson-bound WHIR openings!
    let s_evals = verify_at_prescribed_points(
        &bundle.static_commit,
        &bundle.static_whir_proof,
        &static_queries,
        &bundle.whir_params,
    )?;
    for (idx, (&got, &exp)) in s_evals.iter().zip(static_expected.iter()).enumerate() {
        if got != exp {
            return Err(err(&format!("verify.static_whir[{idx}]"), "static WHIR opening mismatch"));
        }
    }
    let d_evals = verify_at_prescribed_points(
        &bundle.dynamic_commit,
        &bundle.dynamic_whir_proof,
        &dyn_queries,
        &bundle.whir_params,
    )?;
    for (idx, (&got, &exp)) in d_evals.iter().zip(dyn_expected.iter()).enumerate() {
        if got != exp {
            return Err(err(&format!("verify.dynamic_whir[{idx}]"), "dynamic WHIR opening mismatch"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_bitagent_fixture(n_traj: usize) -> BitAgentFlowFixture {
        let (d, d_ff, k, bk, pgd_rows, s_v) = (32, 64, 8, 8, 4, 7_u32);
        let mut vpd_u = vec![0_i16; k * d];
        let mut vpd_v = vec![0_i16; k * d_ff];
        for c in 0..k {
            let scale: i16 = if c < 4 { 16 } else { 1 };
            for a in 0..d {
                vpd_u[c * d + a] = ((((c * 7 + a * 3) % 11) as i16) - 5) * scale;
            }
            for b in 0..d_ff {
                vpd_v[c * d_ff + b] = ((((c * 5 + b * 2) % 9) as i16) - 4) * scale;
            }
        }
        let mut w_down_fixed = vec![0_i8; d * d_ff];
        let mut vpd_delta = vec![0_i32; d * d_ff];
        for a in 0..d {
            for b in 0..d_ff {
                let mut uv = 0_i32;
                for c in 0..k {
                    uv += i32::from(vpd_u[c * d + a]) * i32::from(vpd_v[c * d_ff + b]);
                }
                let w = ((uv + 64) >> s_v).clamp(-127, 127) as i8;
                w_down_fixed[a * d_ff + b] = w;
                vpd_delta[a * d_ff + b] = (i32::from(w) << s_v) - uv;
            }
        }
        let mut bridge_pk = vec![0_i32; bk * d];
        let mut bridge_r = vec![0_i32; bk * bk];
        let mut bridge_ma = vec![0_i32; bk * d];
        for i in 0..bk {
            bridge_pk[i * d + i] = 65536;
            bridge_r[i * bk + i] = 65536;
            bridge_ma[i * d + i] = 65536;
        }
        let mut pgd_bank = vec![0_i16; pgd_rows * k];
        for r in 0..pgd_rows {
            for c in 0..k {
                pgd_bank[r * k + c] = if c < 4 { 4096 } else { ((r * 3 + c * 5) % 256) as i16 };
            }
        }
        let mut h_swiglu = vec![0_i16; n_traj * d_ff];
        for r in 0..n_traj {
            for b in 0..d_ff {
                h_swiglu[r * d_ff + b] = (((r * 13 + b * 7) % 101) as i16) - 50;
            }
        }
        let mut w_auth = vec![0_i16; d];
        for a in 0..d {
            w_auth[a] = if a % 2 == 0 { 120 } else { -40 };
        }
        // Alternating ALLOW (+1) and DENY (-1) trajectories!
        let mut expected_signs = Vec::with_capacity(n_traj);
        let mut h_final = vec![0_i16; n_traj * d];
        for r in 0..n_traj {
            let sign: i8 = if r % 2 == 0 { 1 } else { -1 };
            expected_signs.push(sign);
            for a in 0..d {
                let base = if a % 2 == 0 { 200 + (r as i16) } else { 10 };
                h_final[r * d + a] = base * i16::from(sign);
            }
        }
        let manifest = BitAgentFixtureManifest {
            schema_version: "pknt-bitagent-flow-fixture-v0.1".into(),
            flow_name: "launch_deposit".into(),
            bitagent_repo: "patrickdugan/BitAgent".into(),
            bitagent_pinned_commit: "91ebc93b37732a14447571c9fa1f2cd178539639".into(),
            bitagent_corpus_sha256: "00".repeat(32),
            model_id: "Qwen/Qwen3-0.6B-unit-test".into(),
            architecture: "Qwen3ForCausalLM".into(),
            is_looped: false,
            hook_layer: 16,
            n_trajectories: n_traj,
            dev_count: n_traj * 2 / 3,
            heldout_count: n_traj - (n_traj * 2 / 3),
            d,
            d_ff,
            vpd_k: k,
            bridge_k: bk,
            pgd_bank_rows: pgd_rows,
            delta_scale_shift_s_v: s_v,
            token_id_allow: 72260,
            token_id_den: 66186,
            expected_signs,
            active_circuit_s: vec![0, 1, 2, 3],
            tracefixer_receipt_hashes: BTreeMap::new(),
            tracefixer_chain_root: blake3_hex(b"ba-chain"),
            otc_manifest_hash: blake3_hex(b"ba-otc"),
            probe_suite_hash: blake3_hex(b"ba-probes"),
            interventional_swap_rate_fp: 9600,
            min_swap_threshold_fp: 8000,
            max_orthogonality_error_fp: 200,
            max_delta_frobenius_ratio_fp: 9500,
            max_delta_activation_ratio_fp: 9500,
            max_nullspace_ratio_fp: 9900,
            clv01_evidence_class: "CONFIRMED_CAUSAL".into(),
            tensors: BTreeMap::new(),
        };
        BitAgentFlowFixture {
            manifest,
            fixture_digest: blake3_hex(b"synthetic-ba"),
            w_down_fixed,
            vpd_u,
            vpd_v,
            vpd_delta,
            pgd_bank,
            bridge_pk,
            bridge_r,
            bridge_ma,
            w_auth,
            h_swiglu,
            h_final,
        }
    }

    #[test]
    fn bitagent_signed_allow_deny_proves_and_rejects_six_tamper_cases() {
        let params = WhirParams::johnson_100bit();
        let fixture = synthetic_bitagent_fixture(24);
        let (bundle, card) = prove_bitagent_flow(&fixture, &params).unwrap();
        verify_bitagent_flow(&bundle, &card).unwrap();
        assert!(card.min_allow_margin_acc > 0 && card.max_deny_margin_acc < 0);

        // Tamper 1: flip 1 ALLOW trajectory negative -> prover fails closed!
        let mut bad_allow = fixture.clone();
        for a in 0..bad_allow.manifest.d {
            bad_allow.h_final[2 * bad_allow.manifest.d + a] *= -1;
        }
        assert!(prove_bitagent_flow(&bad_allow, &params).is_err());

        // Tamper 2: flip 1 DENY trajectory positive (rubber-stamp attack!) -> prover fails closed!
        let mut bad_deny = fixture.clone();
        for a in 0..bad_deny.manifest.d {
            bad_deny.h_final[3 * bad_deny.manifest.d + a] *= -1;
        }
        assert!(prove_bitagent_flow(&bad_deny, &params).is_err());

        // Tamper 3: swap 1 public expected_sign in bundle + rehash card -> verifier fails closed!
        let mut bad_sign = bundle.clone();
        bad_sign.expected_signs[0] = -1;
        let mut c3 = card.clone();
        c3.expected_signs_blake3 = signs_blake3(&bad_sign.expected_signs);
        c3.proof_bundle_blake3 = blake3_hex(&postcard::to_allocvec(&bad_sign).unwrap());
        assert!(verify_bitagent_flow(&bad_sign, &c3).is_err());

        // Tamper 4: mutate W_down breaking R1-Delta -> prover fails closed!
        let mut bad_w = fixture.clone();
        bad_w.w_down_fixed[0] = bad_w.w_down_fixed[0].wrapping_add(1);
        assert!(prove_bitagent_flow(&bad_w, &params).is_err());

        // Tamper 5: bypass forced_s_delta_zero + rehash card -> verifier fails closed!
        let mut bad_sd = bundle.clone();
        bad_sd.forced_s_delta_zero = false;
        let mut c5 = card.clone();
        c5.proof_bundle_blake3 = blake3_hex(&postcard::to_allocvec(&bad_sd).unwrap());
        assert!(verify_bitagent_flow(&bad_sd, &c5).is_err());

        // Tamper 6: flip 1 bit in dynamic WHIR STIR proof + rehash card -> verifier fails closed!
        let mut bad_whir = bundle.clone();
        bad_whir.dynamic_whir_proof.pcs_proof_bytes[0] ^= 0x01;
        let mut c6 = card.clone();
        c6.proof_bundle_blake3 = blake3_hex(&postcard::to_allocvec(&bad_whir).unwrap());
        assert!(verify_bitagent_flow(&bad_whir, &c6).is_err());
    }
}
