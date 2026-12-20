//! Hardened `v0.2.1` Plonky3 `0.8.0` + Johnson-bound `p3-whir` Zero-Knowledge Prover & Verifier
//! for TraceFixer BitAgent workflow families (`ALLOW` / `DENY` signed authorization verdicts).
//!
//! Closes cryptographic soundness gaps (Holes 2, 3, and 4) so NO security-critical norm,
//! bridge-geometry, or PGD-challenge check relies on unverified prover-supplied plaintext fields:
//! - **Hole 4 (PGD Merkle Membership):** Commits all `pgd_bank_rows` rows in a domain-separated
//!   BLAKE3 binary Merkle tree (`pgd_bank_merkle_root`), observes the root into Fiat-Shamir
//!   BEFORE deriving `pgd_row_idx`, and verifies the Merkle inclusion path for `pgd_row_values`.
//! - **Hole 3 (R2 Gram Binding & `M_A` Fusion):** Commits `err_pk = P_k P_k^T - 2^32 I_k`,
//!   `err_r = R R^T - 2^32 I_k`, and `rem_ma = (R @ P_k) + 2^15 - 2^16 M_A`; binds `pk_open.y_eval`
//!   and `r_open.y_eval` against closed-form `I_k` MLE (`eq_point_eval`), range-checks `|err| <= 2^23`
//!   via bound Haböck LogUp (`u16` + `u8` limbs), proves wraparound-free `S_pk + S_r` via self-inner-
//!   product sumchecks with exact `u128` verification, and proves `M_A == rescale(R @ P_k, 16)`
//!   via `DenseMatMul` (swapped coordinates against `BA_STATIC_BRIDGE_PK`) + `u16` LogUp on `rem_ma`.
//! - **Hole 2 (Wraparound-Free Verified Norms):**
//!   - Phase 0 `R1-Delta` Frobenius: range-checks `W_down + 2^15 in [0, 65535]` and `vpd_delta + 2^19`
//!     via `u16` + `u4` bound LogUp (`|vpd_delta| <= 2^19 => sum <= 2^60 << p/2`), certifies exact
//!     `delta_frob_sq` and `wdown_frob_sq` via self-inner-product sumchecks, and checks exact `u128` cap.
//!   - Phase 1 `I2b-Delta` & `I2c`: commits Euclidean-rescaled `dz_s_q`, `dz_delta_q`, `q_proj_q`
//!     at `s_norm = 16` + exact non-negative remainders, binds them to `acc_s`, `acc_delta`,
//!     `q_proj_acc` at random Fiat-Shamir points, range-checks `|dz| <= 32768` and all remainder
//!     limbs via bound Haböck LogUp, certifies `s_q_norm_sq`, `delta_q_norm_sq`, `q_q_norm_sq`
//!     via self-inner-product sumchecks (`<= 2^50 << p/2`), and verifies `I2b-Delta` and `I2c`
//!     using the verified sumcheck norms and verified `orth_fp` from Hole 3.
//! - **Phase 1 `I3-Signed`:** Linked degree-2 sumchecks sharing Fiat-Shamir `beta` + bound `u16`
//!   LogUp positivity range proofs certifying `logit(" ALLOW") > logit(" DEN")` on every ALLOW
//!   case and `logit(" DEN") > logit(" ALLOW")` on every DENY case.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use p3_challenger::CanObserve;
use p3_field::{BasedVectorSpace, PrimeCharacteristicRing, PrimeField64};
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
    prove_logup_u16_batch, verify_logup_u16_batch, U16Query, LogUpU16BatchProof,
    u16_multiplicities, verify_logup_range_bound_shifted,
    verify_logup_u16_range_bound, LogUpShiftedRangeProof, LogUpU16RangeProof,
};
use crate::prover::{R1DeltaWhirProof, R2BridgeWhirProof};
use crate::sumcheck::{
    eq_evals_p3, eq_point_eval, pad_matrix_pow2, prove_dense_matmul, prove_factored_matmul,
    prove_product_sumcheck, sample_ef_vec, verify_dense_matmul, verify_factored_matmul,
    verify_product_sumcheck, DenseMatMulProof, FactoredMatMulProof, ProductSumcheckProof,
};

// Phase 0 static WHIR table indices (12 tables, <= 2^24 stacked variables on Qwen3-0.6B).
pub const BA_STATIC_WDOWN: usize = 0;
pub const BA_STATIC_VPD_U: usize = 1;
pub const BA_STATIC_VPD_V: usize = 2;
pub const BA_STATIC_VPD_DELTA: usize = 3;
pub const BA_STATIC_BRIDGE_PK: usize = 4;
pub const BA_STATIC_BRIDGE_R: usize = 5;
pub const BA_STATIC_BRIDGE_MA: usize = 6;
pub const BA_STATIC_W_AUTH: usize = 7;
pub const BA_STATIC_PK_GRAM_ERR: usize = 8;
pub const BA_STATIC_R_GRAM_ERR: usize = 9;
pub const BA_STATIC_BRIDGE_MA_REM: usize = 10;

// Auxiliary Phase 0 `delta_limb_commit` indices (`vpd_delta + 2^19 = lo_16 + 2^16 * hi_4`).
pub const BA_DLIMB_LO: usize = 0;
pub const BA_DLIMB_HI: usize = 1;

// Auxiliary Phase 0 `gram_limb_commit` indices (`err + 2^23 = lo_16 + 2^16 * hi_8`).
pub const BA_GLIMB_PK_LO: usize = 0;
pub const BA_GLIMB_PK_HI: usize = 1;
pub const BA_GLIMB_R_LO: usize = 2;
pub const BA_GLIMB_R_HI: usize = 3;

// Phase 1 dynamic WHIR table indices (18 tables, <= 2^24 stacked variables on 864-traj master).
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
pub const BA_DYN_DZ_S_Q: usize = 10;
pub const BA_DYN_REM_S: usize = 11;
pub const BA_DYN_DZ_DELTA_Q: usize = 12;
pub const BA_DYN_REM_DELTA: usize = 13;
pub const BA_DYN_Q_PROJ_Q: usize = 14;
pub const BA_DYN_REM_Q_LO: usize = 15;
pub const BA_DYN_REM_Q_HI: usize = 16;

const STATIC_MULT: usize = 11;
const DYNAMIC_MULT: usize = 17;

// Openings 0..2 belong to the static tree, 2..5 to the delta limb tree
// and 5..11 to the Gram limb tree. The histogram lives in the static tree.
fn static_spec(out: usize, input: usize, bk: usize) -> [U16Query; 11] {
    let q = U16Query::new;
    let mat = out + input;
    let gram = 2 * bk;
    [
        q(BA_STATIC_WDOWN, mat, 32768),
        q(BA_STATIC_BRIDGE_MA_REM, out + bk, 0),
        q(BA_DLIMB_LO, mat, 0),
        q(BA_DLIMB_HI, mat, 0),
        q(BA_DLIMB_HI, mat, u16::MAX - 15),
        q(BA_GLIMB_PK_LO, gram, 0),
        q(BA_GLIMB_PK_HI, gram, 0),
        q(BA_GLIMB_PK_HI, gram, u16::MAX - 255),
        q(BA_GLIMB_R_LO, gram, 0),
        q(BA_GLIMB_R_HI, gram, 0),
        q(BA_GLIMB_R_HI, gram, u16::MAX - 255),
    ]
}

// s_norm=16, hence the high limb of the 32-bit projection remainder is a full u16.
fn dynamic_spec(rows: usize, out: usize, bk: usize) -> [U16Query; 9] {
    let q = U16Query::new;
    [
        q(BA_DYN_DZ_S_Q, rows + out, 32768),
        q(BA_DYN_REM_S, rows + out, 0),
        q(BA_DYN_DZ_DELTA_Q, rows + out, 32768),
        q(BA_DYN_REM_DELTA, rows + out, 0),
        q(BA_DYN_Q_PROJ_Q, rows + bk, 32768),
        q(BA_DYN_REM_Q_LO, rows + bk, 0),
        q(BA_DYN_REM_Q_HI, rows + bk, 0),
        q(BA_DYN_MARGIN_LO, rows, 0),
        q(BA_DYN_MARGIN_HI, rows, 0),
    ]
}

/// Canonical fixed-point rescaling shift for Phase 1 wraparound-free norm verification.
pub const BITAGENT_NORM_SHIFT_S: u32 = 16;
/// Signed shift proving `|vpd_delta| <= 2^19` (`2^22 * 2^38 = 2^60 << p/2`).
pub const DELTA_RANGE_SHIFT: i64 = 1_i64 << 19;
/// Signed shift proving `|err_pk|, |err_r| <= 2^23` (`4096 * 2^46 = 2^58 << p/2`).
pub const GRAM_ERR_RANGE_SHIFT: i64 = 1_i64 << 23;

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

/// Hole 2 (Phase 0): Wraparound-free cryptographic proof of `||Delta||_F^2 <= rho^2 * ||2^s_v W_down||_F^2`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct R1DeltaNormProof<S = LogUpU16BatchProof> {
    /// WHIR commitment to `[delta_lo, delta_hi]` where `vpd_delta + 2^19 == delta_lo + 2^16 * delta_hi`.
    pub delta_limb_commit: WhirCommittedSet,
    /// All static lookups, including bridge limbs. v0.2 stored three separate proofs here.
    pub static_ranges: S,
    /// Claimed evaluations at random Fiat-Shamir point `r_dlimb` checking `delta + 2^19 == lo + 2^16 * hi`.
    pub claimed_delta_at_rlimb: (u64, u64),
    pub claimed_delta_lo_at_rlimb: (u64, u64),
    pub claimed_delta_hi_at_rlimb: (u64, u64),
    /// Self-inner-product sumcheck certifying `delta_frob_sq = sum(vpd_delta^2)`.
    pub delta_norm_sumcheck: ProductSumcheckProof,
    pub claimed_delta_frob_sq: (u64, u64),
    /// Self-inner-product sumcheck certifying `wdown_frob_sq = sum(W_down^2)`.
    pub wdown_norm_sumcheck: ProductSumcheckProof,
    pub claimed_wdown_frob_sq: (u64, u64),
    /// Batched WHIR opening proof on `delta_limb_commit`.
    pub delta_limb_whir_proof: WhirOpeningProof,
}

/// Hole 3 (Phase 0): Cryptographic binding of `R2` Gram residuals to `2^32 I_k`, wraparound-free
/// orthogonality norm sumchecks, and `M_A == rescale(R @ P_k, 16)` fusion proof.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeBindAndGramProof<B = ()> {
    /// Claimed `err_pk~(pk_open.y_point)` and `err_r~(r_open.y_point)` opened from `static_commit`.
    pub claimed_err_pk_at_gram_y: (u64, u64),
    pub claimed_err_r_at_gram_y: (u64, u64),
    /// WHIR commitment to `[pk_lo, pk_hi, r_lo, r_hi]` (`err + 2^23 == lo_16 + 2^16 * hi_8`).
    pub gram_limb_commit: WhirCommittedSet,
    pub legacy_gram_ranges: [B; 4],
    /// Schwartz-Zippel limb-binding evaluations for `err_pk` and `err_r`.
    pub claimed_err_pk_at_rlimb: (u64, u64),
    pub claimed_pk_lo_at_rlimb: (u64, u64),
    pub claimed_pk_hi_at_rlimb: (u64, u64),
    pub claimed_err_r_at_rlimb: (u64, u64),
    pub claimed_r_lo_at_rlimb: (u64, u64),
    pub claimed_r_hi_at_rlimb: (u64, u64),
    /// Self-inner-product sumchecks certifying `S_pk = sum(err_pk^2)` and `S_r = sum(err_r^2)`.
    pub pk_err_norm_sumcheck: ProductSumcheckProof,
    pub claimed_pk_err_sq: (u64, u64),
    pub r_err_norm_sumcheck: ProductSumcheckProof,
    pub claimed_r_err_sq: (u64, u64),
    /// Batched WHIR opening proof on `gram_limb_commit`.
    pub gram_limb_whir_proof: WhirOpeningProof,
    /// `DenseMatMul` proving `Y = R @ P_k` (`P_k` opened via swapped coordinates on `BA_STATIC_BRIDGE_PK`).
    pub ma_fusion_matmul: DenseMatMulProof,
    /// Claimed `M_A~(y_point)` and `rem_ma~(y_point)` opened from `static_commit`.
    pub claimed_ma_at_fusion_y: (u64, u64),
    pub claimed_rem_ma_at_fusion_y: (u64, u64),
    pub legacy_rem_ma_range: B,
}

/// Hole 2 (Phase 1): Wraparound-free truncated-norm verification for `I2b-Delta` and `I2c`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Phase1NormProof<D = LogUpU16BatchProof> {
    pub s_norm: u32,
    /// Schwartz-Zippel truncation bindings at fresh Fiat-Shamir points `r_ts`, `r_td`, `r_tq`.
    pub claimed_acc_s_at_rts: (u64, u64),
    pub claimed_dz_s_q_at_rts: (u64, u64),
    pub claimed_rem_s_at_rts: (u64, u64),
    pub claimed_acc_delta_at_rtd: (u64, u64),
    pub claimed_dz_delta_q_at_rtd: (u64, u64),
    pub claimed_rem_delta_at_rtd: (u64, u64),
    pub claimed_q_proj_acc_at_rtq: (u64, u64),
    pub claimed_q_proj_q_at_rtq: (u64, u64),
    pub claimed_rem_q_lo_at_rtq: (u64, u64),
    pub claimed_rem_q_hi_at_rtq: (u64, u64),
    /// All dynamic lookups, including the signed-margin limbs.
    pub dynamic_ranges: D,
    /// Self-inner-product sumchecks certifying `sum(dz_s_q^2)`, `sum(dz_delta_q^2)`, `sum(q_proj_q^2)`.
    pub dz_s_norm_sumcheck: ProductSumcheckProof,
    pub claimed_s_q_norm_sq: (u64, u64),
    pub dz_delta_norm_sumcheck: ProductSumcheckProof,
    pub claimed_delta_q_norm_sq: (u64, u64),
    pub q_proj_norm_sumcheck: ProductSumcheckProof,
    pub claimed_q_q_norm_sq: (u64, u64),
}

/// Universal signed verdict proof certifying `1 <= y_i * margin[i] <= 2^32` for EVERY `i < N`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UniversalSignedVerdictProof<M = ()> {
    pub n_trajectories: usize,
    pub n_traj_vars: usize,
    pub shared_weighted_sum: (u64, u64),
    pub signed_margin_sumcheck: ProductSumcheckProof,
    pub limb_decomp_sumcheck: ProductSumcheckProof,
    pub claimed_margin_at_ra: (u64, u64),
    pub claimed_lo_at_rb: (u64, u64),
    pub claimed_hi_at_rb: (u64, u64),
    pub legacy_margin_ranges: [M; 2],
}

/// Complete self-contained `v0.2.1` Plonky3 `0.8.0` + Johnson-bound `p3-whir` BitAgent proof bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BitAgentFlowProofBundle<S = LogUpU16BatchProof, D = LogUpU16BatchProof, B = (), M = ()> {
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
    /// Hole 4: Domain-separated binary BLAKE3 Merkle root over all PGD bank rows & inclusion proof.
    pub pgd_bank_merkle_root: String,
    pub pgd_merkle_path: Vec<[u8; 32]>,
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
    pub r1_delta_norm_proof: R1DeltaNormProof<S>,
    pub r2_bridge_proof: R2BridgeWhirProof,
    pub bridge_bind_proof: BridgeBindAndGramProof<B>,
    // Phase 1 dynamic commitment & proofs
    pub dynamic_commit: WhirCommittedSet,
    pub active_vpd_proof: FactoredMatMulProof,
    pub ablated_vpd_proof: FactoredMatMulProof,
    pub delta_leakage_proof: DenseMatMulProof,
    pub bridge_proj_proof: DenseMatMulProof,
    pub auth_margin_proof: DenseMatMulProof,
    pub phase1_norm_proof: Phase1NormProof<D>,
    pub signed_verdict_proof: UniversalSignedVerdictProof<M>,
    // Batched Johnson-bound WHIR opening proofs
    pub static_whir_proof: WhirOpeningProof,
    pub dynamic_whir_proof: WhirOpeningProof,
}

/// Public Claim Card (`v0.2.1`) for a BitAgent workflow family (or master 12-family suite) proof.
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
    pub pgd_bank_merkle_root: String,
    pub norm_shift_s: u32,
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

// ---------- Hole 4: Canonical Domain-Separated BLAKE3 Binary Merkle Tree over PGD Bank ----------

pub fn hash_pgd_leaf(row_idx: usize, row: &[i16]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"pknt-pgd-row-v0.2\0");
    h.update(&(row_idx as u32).to_le_bytes());
    for &v in row {
        h.update(&v.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

pub fn hash_pgd_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"pknt-pgd-node-v0.2\0");
    h.update(left);
    h.update(right);
    *h.finalize().as_bytes()
}

pub fn build_pgd_merkle_tree(
    pgd_bank: &[i16],
    pgd_rows: usize,
    vpd_k: usize,
) -> Result<([u8; 32], Vec<Vec<[u8; 32]>>), PkntError> {
    if !pgd_rows.is_power_of_two() || pgd_rows == 0 || pgd_bank.len() != pgd_rows * vpd_k {
        return Err(PkntError::InvalidFixture(format!(
            "PGD bank requires pow2 rows > 0 and len == rows * k (rows={pgd_rows}, k={vpd_k}, len={})",
            pgd_bank.len()
        )));
    }
    let mut level: Vec<[u8; 32]> = (0..pgd_rows)
        .map(|r| hash_pgd_leaf(r, &pgd_bank[r * vpd_k..(r + 1) * vpd_k]))
        .collect();
    let mut levels = vec![level.clone()];
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len() / 2);
        for pair in level.chunks_exact(2) {
            next.push(hash_pgd_node(&pair[0], &pair[1]));
        }
        levels.push(next.clone());
        level = next;
    }
    Ok((level[0], levels))
}

pub fn pgd_merkle_proof_for_row(levels: &[Vec<[u8; 32]>], row_idx: usize) -> Vec<[u8; 32]> {
    let mut idx = row_idx;
    let mut path = Vec::with_capacity(levels.len().saturating_sub(1));
    for lvl in &levels[..levels.len().saturating_sub(1)] {
        path.push(lvl[idx ^ 1]);
        idx >>= 1;
    }
    path
}

pub fn verify_pgd_merkle_inclusion(
    expected_root: &[u8; 32],
    pgd_rows: usize,
    row_idx: usize,
    row_values: &[i16],
    path: &[[u8; 32]],
) -> Result<(), PkntError> {
    if !pgd_rows.is_power_of_two() || row_idx >= pgd_rows {
        return Err(PkntError::Bw0Divergence {
            tap_id: "verify.pgd_merkle".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!("invalid pgd_row_idx={row_idx} for pgd_rows={pgd_rows}"),
        });
    }
    let expected_depth = pgd_rows.trailing_zeros() as usize;
    if path.len() != expected_depth {
        return Err(PkntError::Bw0Divergence {
            tap_id: "verify.pgd_merkle".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!("PGD Merkle path len {} != expected depth {expected_depth}", path.len()),
        });
    }
    let mut cur = hash_pgd_leaf(row_idx, row_values);
    let mut idx = row_idx;
    for sib in path {
        cur = if (idx & 1) == 0 {
            hash_pgd_node(&cur, sib)
        } else {
            hash_pgd_node(sib, &cur)
        };
        idx >>= 1;
    }
    if &cur != expected_root {
        return Err(PkntError::Bw0Divergence {
            tap_id: "verify.pgd_merkle".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "PGD row values do not match committed pgd_bank_merkle_root".into(),
        });
    }
    Ok(())
}

fn hex_to_bytes32(hex_str: &str, label: &str) -> Result<[u8; 32], PkntError> {
    let stripped = hex_str.strip_prefix("0x").unwrap_or(hex_str);
    if stripped.len() != 64 {
        return Err(PkntError::Bw0Divergence {
            tap_id: label.into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!("expected 64-char hex digest, got len {}", stripped.len()),
        });
    }
    let mut out = [0_u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&stripped[2 * i..2 * i + 2], 16).map_err(|_| {
            PkntError::Bw0Divergence {
                tap_id: label.into(),
                layer_idx: 0,
                recurrence_step: 0,
                reason: "invalid hex character in digest".into(),
            }
        })?;
    }
    Ok(out)
}

fn bytes32_to_hex(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(66);
    s.push_str("0x");
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Lifts a sumcheck-verified non-negative integer `EF` claim (`c1 == 0`, `c0 < p/2`) to `u64`.
fn lift_verified_nonneg_u64(val: EF, label: &str) -> Result<u64, PkntError> {
    let coeffs: &[F] = val.as_basis_coefficients_slice();
    let c0 = coeffs[0].as_canonical_u64();
    let c1 = coeffs[1].as_canonical_u64();
    if c1 != 0 || c0 >= GOLDILOCKS_P / 2 {
        return Err(PkntError::Bw0Divergence {
            tap_id: label.into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!("sumcheck norm ({c0}, {c1}) failed base-field non-wraparound check"),
        });
    }
    Ok(c0)
}

/// Exact integer `ceil(sqrt(num_sq / den_sq) * RATIO_FP_SCALE)` without floating point!
/// Guarantees `(res as u128)^2 * den_sq >= RATIO_FP_SCALE^2 * num_sq` and minimal such `u32`.
fn ceil_ratio_fp_u128(num_sq: u128, den_sq: u128) -> u32 {
    if num_sq == 0 || den_sq == 0 {
        return 0;
    }
    let target = (RATIO_FP_SCALE * RATIO_FP_SCALE).saturating_mul(num_sq);
    // Binary search in [0, 1_000_000] (well beyond RATIO_FP_SCALE = 10_000)
    let mut lo: u128 = 0;
    let mut hi: u128 = 1_000_000;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if mid.saturating_mul(mid).saturating_mul(den_sq) >= target {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo as u32
}

// ---------- Fixture IO & Witness Helpers ----------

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
    let (mut allow, mut deny) = (0usize, 0usize);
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

        let (d, d_ff, k, bk, n, pgd_rows) = (
            manifest.d,
            manifest.d_ff,
            manifest.vpd_k,
            manifest.bridge_k,
            manifest.n_trajectories,
            manifest.pgd_bank_rows,
        );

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
    pgd_merkle_root: &[u8; 32],
    flow_name: &str,
    chain_root: &str,
    n_traj: usize,
    pgd_rows: usize,
) -> usize {
    let mut pre = Vec::new();
    pre.extend_from_slice(b"pknt-bitagent-pgd-row-v0.2\0");
    pre.extend_from_slice(static_root);
    pre.extend_from_slice(pgd_merkle_root);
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

    let (mut allow_c, mut deny_c, mut agree_c) = (0usize, 0usize, 0usize);
    let (mut min_a, mut max_a, mut min_d, mut max_d) = (i64::MAX, i64::MIN, i64::MAX, i64::MIN);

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

/// Proves a BitAgent workflow family (or 12-family master suite) in zero knowledge (`v0.2.1`)
/// closing Holes 2, 3, and 4 over Plonky3 `0.8.0` + Johnson-bound `p3-whir`.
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
    let s_norm = BITAGENT_NORM_SHIFT_S;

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

    // 1. Hole 4: Build canonical binary BLAKE3 Merkle tree over all PGD bank rows FIRST!
    let (pgd_merkle_root_bytes, pgd_merkle_levels) =
        build_pgd_merkle_tree(&fixture.pgd_bank, m.pgd_bank_rows, k)?;
    let pgd_bank_merkle_root = bytes32_to_hex(&pgd_merkle_root_bytes);

    // 2. Phase 0: Prepare static matrices + Hole 3 Gram error residuals & `M_A` fusion remainders.
    let (w_down_pad, n_out, n_in) = pad_matrix_pow2(&i8_f(&fixture.w_down_fixed), d, d_ff);
    let (vpd_u_pad, n_rank, _) = pad_matrix_pow2(&i16_f(&fixture.vpd_u), k, d);
    let (vpd_v_pad, _, _) = pad_matrix_pow2(&i16_f(&fixture.vpd_v), k, d_ff);
    let (vpd_delta_pad, _, _) = pad_matrix_pow2(&i32_f(&fixture.vpd_delta), d, d_ff);
    let (bridge_pk_pad, n_bk, _) = pad_matrix_pow2(&i32_f(&fixture.bridge_pk), bk, d);
    let (bridge_r_pad, _, _) = pad_matrix_pow2(&i32_f(&fixture.bridge_r), bk, bk);
    let (bridge_ma_pad, _, _) = pad_matrix_pow2(&i32_f(&fixture.bridge_ma), bk, d);
    let (w_auth_pad, _, _) = pad_matrix_pow2(&i16_f(&fixture.w_auth), 1, d);

    let (d_pad, d_ff_pad, k_pad, bk_pad) =
        (1usize << n_out, 1usize << n_in, 1usize << n_rank, 1usize << n_bk);
    if bk != bk_pad || d != d_pad {
        return Err(PkntError::InvalidFixture(
            "BitAgent v0.2.1 requires power-of-two `d` and `bridge_k`".into(),
        ));
    }

    // Compute exact Gram residuals `err_pk = P_k P_k^T - 2^32 I` and `err_r = R R^T - 2^32 I` + limbs!
    let q16_sq: i128 = 1_i128 << 32;
    let mut pk_gram = vec![F::ZERO; bk_pad * bk_pad];
    let mut r_gram = vec![F::ZERO; bk_pad * bk_pad];
    let mut err_pk_pad = vec![F::ZERO; bk_pad * bk_pad];
    let mut err_r_pad = vec![F::ZERO; bk_pad * bk_pad];
    let mut pk_err_lo = vec![F::ZERO; bk_pad * bk_pad];
    let mut pk_err_hi = vec![F::ZERO; bk_pad * bk_pad];
    let mut r_err_lo = vec![F::ZERO; bk_pad * bk_pad];
    let mut r_err_hi = vec![F::ZERO; bk_pad * bk_pad];
    let mut pk_err_sq_i128: u128 = 0;
    let mut r_err_sq_i128: u128 = 0;

    for i in 0..bk {
        for j in 0..bk {
            let idx = i * bk_pad + j;
            let tgt = if i == j { q16_sq } else { 0 };
            let mut ap: i128 = 0;
            for a in 0..d {
                ap += i128::from(fixture.bridge_pk[i * d + a])
                    * i128::from(fixture.bridge_pk[j * d + a]);
            }
            let ep = ap - tgt;
            if ep.abs() >= i128::from(GRAM_ERR_RANGE_SHIFT) {
                return Err(PkntError::Bw0Divergence {
                    tap_id: "bitagent.phase0.r2_gram_err_range".into(),
                    layer_idx: m.hook_layer,
                    recurrence_step: 0,
                    reason: format!("err_pk[{i},{j}]={ep} exceeds +-2^23 bound"),
                });
            }
            pk_gram[idx] = goldilocks_from_i64(ap as i64);
            err_pk_pad[idx] = goldilocks_from_i64(ep as i64);
            let ep_sh = (ep as i64 + GRAM_ERR_RANGE_SHIFT) as u64;
            pk_err_lo[idx] = F::from_u64(ep_sh & 0xFFFF);
            pk_err_hi[idx] = F::from_u64((ep_sh >> 16) & 0xFF);
            pk_err_sq_i128 += (ep * ep) as u128;

            let mut ar: i128 = 0;
            for c in 0..bk {
                ar += i128::from(fixture.bridge_r[i * bk + c])
                    * i128::from(fixture.bridge_r[j * bk + c]);
            }
            let er = ar - tgt;
            if er.abs() >= i128::from(GRAM_ERR_RANGE_SHIFT) {
                return Err(PkntError::Bw0Divergence {
                    tap_id: "bitagent.phase0.r2_gram_err_range".into(),
                    layer_idx: m.hook_layer,
                    recurrence_step: 0,
                    reason: format!("err_r[{i},{j}]={er} exceeds +-2^23 bound"),
                });
            }
            r_gram[idx] = goldilocks_from_i64(ar as i64);
            err_r_pad[idx] = goldilocks_from_i64(er as i64);
            let er_sh = (er as i64 + GRAM_ERR_RANGE_SHIFT) as u64;
            r_err_lo[idx] = F::from_u64(er_sh & 0xFFFF);
            r_err_hi[idx] = F::from_u64((er_sh >> 16) & 0xFF);
            r_err_sq_i128 += (er * er) as u128;
        }
    }

    let orth_err_sq = pk_err_sq_i128 + r_err_sq_i128;
    let orth_fp = ceil_ratio_fp_u128(orth_err_sq, 1_u128 << 64);
    if (RATIO_FP_SCALE * RATIO_FP_SCALE).saturating_mul(orth_err_sq)
        > u128::from(m.max_orthogonality_error_fp)
            .pow(2)
            .saturating_mul(1_u128 << 64)
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: "bitagent.phase0.r2_orth".into(),
            layer_idx: m.hook_layer,
            recurrence_step: 0,
            reason: format!("verified bridge orth {orth_fp} fp > max {} fp", m.max_orthogonality_error_fp),
        });
    }

    // Hole 3: Compute `R @ P_k` and exact Euclidean half-up truncation remainder `rem_ma in [0, 65535]`.
    let mut rp_pad = vec![F::ZERO; bk_pad * d_pad];
    let mut rem_ma_pad = vec![F::ZERO; bk_pad * d_pad];
    for i in 0..bk {
        for a in 0..d {
            let mut acc: i128 = 0;
            for j in 0..bk {
                acc += i128::from(fixture.bridge_r[i * bk + j])
                    * i128::from(fixture.bridge_pk[j * d + a]);
            }
            let ma_val = i128::from(fixture.bridge_ma[i * d + a]);
            let rem = acc + 32768 - (ma_val << 16);
            if !(0..=65535).contains(&rem) {
                return Err(PkntError::Bw0Divergence {
                    tap_id: "bitagent.phase0.r2_ma_fusion".into(),
                    layer_idx: m.hook_layer,
                    recurrence_step: 0,
                    reason: format!(
                        "M_A[{i},{a}]={ma_val} != rescale_euclid(R @ P_k, 16) (rem={rem} outside [0, 65535])"
                    ),
                });
            }
            rp_pad[i * d_pad + a] = goldilocks_from_i64(acc as i64);
            rem_ma_pad[i * d_pad + a] = F::from_u64(rem as u64);
        }
    }

    // Hole 2 (Phase 0): Build `vpd_delta + 2^19 = delta_lo_16 + 2^16 * delta_hi_4` over all `d_pad * d_ff_pad`!
    let mut delta_lo_pad = vec![F::ZERO; d_pad * d_ff_pad];
    let mut delta_hi_pad = vec![F::ZERO; d_pad * d_ff_pad];
    let mut delta_frob_sq: u128 = 0;
    let mut wdown_frob_sq: u128 = 0;
    for a in 0..d_pad {
        for b in 0..d_ff_pad {
            let idx = a * d_ff_pad + b;
            let dv: i64 = if a < d && b < d_ff {
                i64::from(fixture.vpd_delta[a * d_ff + b])
            } else {
                0
            };
            if dv.abs() >= DELTA_RANGE_SHIFT {
                return Err(PkntError::Bw0Divergence {
                    tap_id: "bitagent.phase0.r1_delta_range".into(),
                    layer_idx: m.hook_layer,
                    recurrence_step: 0,
                    reason: format!("vpd_delta[{a},{b}]={dv} exceeds +-2^19 wraparound-safe bound"),
                });
            }
            let shifted = (dv + DELTA_RANGE_SHIFT) as u64;
            delta_lo_pad[idx] = F::from_u64(shifted & 0xFFFF);
            delta_hi_pad[idx] = F::from_u64(shifted >> 16);
            if a < d && b < d_ff {
                delta_frob_sq += (i128::from(dv) * i128::from(dv)) as u128;
                let wv = i128::from(fixture.w_down_fixed[a * d_ff + b]);
                wdown_frob_sq += (wv * wv) as u128;
            }
        }
    }
    let w_scaled_frob_sq = wdown_frob_sq << (2 * s_v);
    let delta_frob_ratio_fp = ceil_ratio_fp_u128(delta_frob_sq, w_scaled_frob_sq);
    if (RATIO_FP_SCALE * RATIO_FP_SCALE).saturating_mul(delta_frob_sq)
        > u128::from(m.max_delta_frobenius_ratio_fp)
            .pow(2)
            .saturating_mul(w_scaled_frob_sq)
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: "bitagent.phase0.r1_frobenius".into(),
            layer_idx: m.hook_layer,
            recurrence_step: 0,
            reason: format!(
                "verified R1-Delta frob {delta_frob_ratio_fp} fp > max {} fp",
                m.max_delta_frobenius_ratio_fp
            ),
        });
    }

    // 3. Commit Phase 0 static tables + auxiliary range limb commitments under Johnson-bound WHIR!
    //    CRITICAL: Use shared domain separator independent of `flow_name` so ALL 13 flows share 1 static_whir_root!
    let static_plan = static_spec(n_out, n_in, n_bk);
    let static_sources: [&[F]; 11] = [
        &w_down_pad, &rem_ma_pad, &delta_lo_pad, &delta_hi_pad, &delta_hi_pad,
        &pk_err_lo, &pk_err_hi, &pk_err_hi, &r_err_lo, &r_err_hi, &r_err_hi,
    ];
    let static_tables = vec![
        w_down_pad.clone(),
        vpd_u_pad.clone(),
        vpd_v_pad.clone(),
        vpd_delta_pad.clone(),
        bridge_pk_pad.clone(),
        bridge_r_pad.clone(),
        bridge_ma_pad.clone(),
        w_auth_pad.clone(),
        err_pk_pad.clone(),
        err_r_pad.clone(),
        rem_ma_pad.clone(),
        u16_multiplicities(&static_plan, &static_sources)?,
    ];
    let (static_commit, static_sess) = commit_multilinear_tables(
        &static_tables,
        whir_params,
        "pknt-bitagent-shared-phase0-static-v0.2.1",
    )?;
    let (delta_limb_commit, dlimb_sess) = commit_multilinear_tables(
        &[delta_lo_pad.clone(), delta_hi_pad.clone()],
        whir_params,
        "pknt-bitagent-shared-phase0-dlimb-v0.2.1",
    )?;
    let (gram_limb_commit, glimb_sess) = commit_multilinear_tables(
        &[pk_err_lo.clone(), pk_err_hi.clone(), r_err_lo.clone(), r_err_hi.clone()],
        whir_params,
        "pknt-bitagent-shared-phase0-glimb-v0.2.1",
    )?;

    // 4. Initialize Fiat-Shamir BLAKE3 challenger observing ALL Phase 0 roots + `pgd_bank_merkle_root`
    //    BEFORE sampling any challenge or deriving `pgd_row_idx`!
    let mut challenger = new_p3_challenger(b"pknt-bitagent-signed-zkm-v0.2.1");
    observe_bytes(&mut challenger, &static_commit.root_bytes);
    observe_bytes(&mut challenger, &delta_limb_commit.root_bytes);
    observe_bytes(&mut challenger, &gram_limb_commit.root_bytes);
    observe_bytes(&mut challenger, &pgd_merkle_root_bytes);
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
    challenger.observe(F::from_u64(u64::from(s_norm)));

    let mut static_queries: Vec<(usize, Vec<EF>)> = Vec::new();
    let mut dlimb_queries: Vec<(usize, Vec<EF>)> = Vec::new();
    let mut glimb_queries: Vec<(usize, Vec<EF>)> = Vec::new();
    let mut dyn_queries: Vec<(usize, Vec<EF>)> = Vec::new();

    // 5. Phase 0 R1-Delta tensor-Freivalds + Hole 2 Static Frobenius Norm Proof!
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

    // Hole 2 (Phase 0): range proofs + limb-binding point + self-inner-product sumchecks!
    let (static_ranges, opens) = prove_logup_u16_batch(
        &static_plan, &static_sources, STATIC_MULT, &static_tables[STATIC_MULT],
        whir_params, &mut challenger,
    )?;
    drop(static_tables);
    for (i, op) in opens.into_iter().enumerate() {
        let queries = match i {
            2..=4 => &mut dlimb_queries,
            5..=10 => &mut glimb_queries,
            _ => &mut static_queries,
        };
        queries.push((op.dyn_table_idx, op.point));
    }

    let r_dlimb = sample_ef_vec(&mut challenger, n_out + n_in);
    let claimed_delta_at_rlimb = eval_multilinear_ext(&vpd_delta_pad, &r_dlimb);
    let claimed_delta_lo_at_rlimb = eval_multilinear_ext(&delta_lo_pad, &r_dlimb);
    let claimed_delta_hi_at_rlimb = eval_multilinear_ext(&delta_hi_pad, &r_dlimb);
    static_queries.push((BA_STATIC_VPD_DELTA, r_dlimb.clone()));
    dlimb_queries.push((BA_DLIMB_LO, r_dlimb.clone()));
    dlimb_queries.push((BA_DLIMB_HI, r_dlimb));

    let delta_ef: Vec<EF> = vpd_delta_pad.iter().map(|&v| EF::from(v)).collect();
    let (claimed_delta_frob_ef, r_dsq, delta_norm_sumcheck) =
        prove_product_sumcheck(delta_ef.clone(), delta_ef, &mut challenger);
    static_queries.push((BA_STATIC_VPD_DELTA, r_dsq));

    let wdown_ef: Vec<EF> = w_down_pad.iter().map(|&v| EF::from(v)).collect();
    let (claimed_wdown_frob_ef, r_wsq, wdown_norm_sumcheck) =
        prove_product_sumcheck(wdown_ef.clone(), wdown_ef, &mut challenger);
    static_queries.push((BA_STATIC_WDOWN, r_wsq));

    let delta_limb_whir_proof = open_at_prescribed_points(&dlimb_sess, &dlimb_queries, whir_params)?;
    let r1_delta_norm_proof = R1DeltaNormProof {
        delta_limb_commit,
        static_ranges,
        claimed_delta_at_rlimb: ef_to_u64_pair(claimed_delta_at_rlimb),
        claimed_delta_lo_at_rlimb: ef_to_u64_pair(claimed_delta_lo_at_rlimb),
        claimed_delta_hi_at_rlimb: ef_to_u64_pair(claimed_delta_hi_at_rlimb),
        delta_norm_sumcheck,
        claimed_delta_frob_sq: ef_to_u64_pair(claimed_delta_frob_ef),
        wdown_norm_sumcheck,
        claimed_wdown_frob_sq: ef_to_u64_pair(claimed_wdown_frob_ef),
        delta_limb_whir_proof,
    };

    // 6. Phase 0 R2 + Hole 3: Gram sumchecks bound to `2^32 I_k`, wraparound-free norm sumchecks, and `M_A` fusion!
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
    let claimed_err_pk_at_gram_y = eval_multilinear_ext(&err_pk_pad, &pk_open.y_point);
    static_queries.push((BA_STATIC_PK_GRAM_ERR, pk_open.y_point));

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
    let claimed_err_r_at_gram_y = eval_multilinear_ext(&err_r_pad, &r_open.y_point);
    static_queries.push((BA_STATIC_R_GRAM_ERR, r_open.y_point));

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

    let r_glimb_pk = sample_ef_vec(&mut challenger, 2 * n_bk);
    let claimed_err_pk_at_rlimb = eval_multilinear_ext(&err_pk_pad, &r_glimb_pk);
    let claimed_pk_lo_at_rlimb = eval_multilinear_ext(&pk_err_lo, &r_glimb_pk);
    let claimed_pk_hi_at_rlimb = eval_multilinear_ext(&pk_err_hi, &r_glimb_pk);
    static_queries.push((BA_STATIC_PK_GRAM_ERR, r_glimb_pk.clone()));
    glimb_queries.push((BA_GLIMB_PK_LO, r_glimb_pk.clone()));
    glimb_queries.push((BA_GLIMB_PK_HI, r_glimb_pk));

    let r_glimb_r = sample_ef_vec(&mut challenger, 2 * n_bk);
    let claimed_err_r_at_rlimb = eval_multilinear_ext(&err_r_pad, &r_glimb_r);
    let claimed_r_lo_at_rlimb = eval_multilinear_ext(&r_err_lo, &r_glimb_r);
    let claimed_r_hi_at_rlimb = eval_multilinear_ext(&r_err_hi, &r_glimb_r);
    static_queries.push((BA_STATIC_R_GRAM_ERR, r_glimb_r.clone()));
    glimb_queries.push((BA_GLIMB_R_LO, r_glimb_r.clone()));
    glimb_queries.push((BA_GLIMB_R_HI, r_glimb_r));

    let err_pk_ef: Vec<EF> = err_pk_pad.iter().map(|&v| EF::from(v)).collect();
    let (claimed_pk_err_sq_ef, r_pk_sq, pk_err_norm_sumcheck) =
        prove_product_sumcheck(err_pk_ef.clone(), err_pk_ef, &mut challenger);
    static_queries.push((BA_STATIC_PK_GRAM_ERR, r_pk_sq));

    let err_r_ef: Vec<EF> = err_r_pad.iter().map(|&v| EF::from(v)).collect();
    let (claimed_r_err_sq_ef, r_r_sq, r_err_norm_sumcheck) =
        prove_product_sumcheck(err_r_ef.clone(), err_r_ef, &mut challenger);
    static_queries.push((BA_STATIC_R_GRAM_ERR, r_r_sq));

    let gram_limb_whir_proof = open_at_prescribed_points(&glimb_sess, &glimb_queries, whir_params)?;

    // Hole 3: `M_A == rescale(R @ P_k, 16)` via `DenseMatMul` (passing `P_k^T` so `w_point = r_out || r_b`
    // opens directly on `BA_STATIC_BRIDGE_PK` at swapped point `r_b || r_out`!) + `u16` LogUp on `rem_ma`.
    let mut bridge_pk_t = vec![F::ZERO; d_pad * bk_pad];
    for j in 0..bk_pad {
        for a in 0..d_pad {
            bridge_pk_t[a * bk_pad + j] = bridge_pk_pad[j * d_pad + a];
        }
    }
    let (ma_fusion_matmul, ma_open) = prove_dense_matmul(
        "r2.ma_fusion",
        &bridge_r_pad,
        &bridge_pk_t,
        &rp_pad,
        n_bk,
        n_bk,
        n_out,
        &mut challenger,
    );
    static_queries.push((BA_STATIC_BRIDGE_R, ma_open.x_point));
    let mut pk_swapped_pt = ma_open.w_point[n_out..].to_vec();
    pk_swapped_pt.extend_from_slice(&ma_open.w_point[..n_out]);
    static_queries.push((BA_STATIC_BRIDGE_PK, pk_swapped_pt));

    let claimed_ma_at_fusion_y = eval_multilinear_ext(&bridge_ma_pad, &ma_open.y_point);
    let claimed_rem_ma_at_fusion_y = eval_multilinear_ext(&rem_ma_pad, &ma_open.y_point);
    static_queries.push((BA_STATIC_BRIDGE_MA, ma_open.y_point.clone()));
    static_queries.push((BA_STATIC_BRIDGE_MA_REM, ma_open.y_point));

    let bridge_bind_proof = BridgeBindAndGramProof {
        claimed_err_pk_at_gram_y: ef_to_u64_pair(claimed_err_pk_at_gram_y),
        claimed_err_r_at_gram_y: ef_to_u64_pair(claimed_err_r_at_gram_y),
        gram_limb_commit,
        legacy_gram_ranges: [(); 4],
        claimed_err_pk_at_rlimb: ef_to_u64_pair(claimed_err_pk_at_rlimb),
        claimed_pk_lo_at_rlimb: ef_to_u64_pair(claimed_pk_lo_at_rlimb),
        claimed_pk_hi_at_rlimb: ef_to_u64_pair(claimed_pk_hi_at_rlimb),
        claimed_err_r_at_rlimb: ef_to_u64_pair(claimed_err_r_at_rlimb),
        claimed_r_lo_at_rlimb: ef_to_u64_pair(claimed_r_lo_at_rlimb),
        claimed_r_hi_at_rlimb: ef_to_u64_pair(claimed_r_hi_at_rlimb),
        pk_err_norm_sumcheck,
        claimed_pk_err_sq: ef_to_u64_pair(claimed_pk_err_sq_ef),
        r_err_norm_sumcheck,
        claimed_r_err_sq: ef_to_u64_pair(claimed_r_err_sq_ef),
        gram_limb_whir_proof,
        ma_fusion_matmul,
        claimed_ma_at_fusion_y: ef_to_u64_pair(claimed_ma_at_fusion_y),
        claimed_rem_ma_at_fusion_y: ef_to_u64_pair(claimed_rem_ma_at_fusion_y),
        legacy_rem_ma_range: (),
    };

    // 7. Phase 1: Derive Fiat-Shamir PGD row (bound to `pgd_merkle_root_bytes`!) & compute trace.
    let pgd_row_idx = derive_ba_pgd_row(
        &static_commit.root_bytes,
        &pgd_merkle_root_bytes,
        &m.flow_name,
        &m.tracefixer_chain_root,
        n,
        m.pgd_bank_rows,
    );
    let pgd_row_values = fixture.pgd_bank[pgd_row_idx * k..(pgd_row_idx + 1) * k].to_vec();
    let pgd_merkle_path = pgd_merkle_proof_for_row(&pgd_merkle_levels, pgd_row_idx);
    let pgd_bank_bytes: Vec<u8> = fixture.pgd_bank.iter().flat_map(|x| x.to_le_bytes()).collect();
    let pgd_bank_blake3 = blake3_hex(&pgd_bank_bytes);

    let (vpd_coeff, acc_s, acc_delta, acc_abl, q_proj_acc, margins) =
        compute_int_tensors(fixture, &pgd_row_values);

    // Fail-closed signed verdict check across ALL N trajectories
    let n_traj_pad = n.max(1 << whir_params.folding_factor).next_power_of_two();
    let n_traj_vars = n_traj_pad.trailing_zeros() as usize;
    let mut margin_lo_f = vec![F::ZERO; n_traj_pad];
    let mut margin_hi_f = vec![F::ZERO; n_traj_pad];
    let (mut min_allow, mut max_allow, mut min_deny, mut max_deny) =
        (i64::MAX, i64::MIN, i64::MAX, i64::MIN);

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

    // Hole 2 (Phase 1): Build exact Euclidean-rescaled tables `dz_s_q`, `dz_delta_q`, `q_proj_q` + remainders!
    let half_s: i64 = 1_i64 << (s_norm - 1);
    let half_q: i64 = 1_i64 << (s_norm + 15);
    let mut dz_s_q_pad = vec![F::ZERO; n_traj_pad * d_pad];
    let mut rem_s_pad = vec![F::from_u64(half_s as u64); n_traj_pad * d_pad];
    let mut dz_delta_q_pad = vec![F::ZERO; n_traj_pad * d_pad];
    let mut rem_delta_pad = vec![F::from_u64(half_s as u64); n_traj_pad * d_pad];
    let mut q_proj_q_pad = vec![F::ZERO; n_traj_pad * bk_pad];
    let mut rem_q_lo_pad = vec![F::ZERO; n_traj_pad * bk_pad];
    let mut rem_q_hi_pad = vec![F::from_u64((half_q as u64) >> 16); n_traj_pad * bk_pad];

    let (mut s_q_norm_sq, mut delta_q_norm_sq, mut q_q_norm_sq) = (0_u128, 0_u128, 0_u128);
    for r in 0..n {
        for a in 0..d {
            let src = r * d + a;
            let dst = r * d_pad + a;

            let v_s = acc_s[src];
            let qs = (v_s + half_s) >> s_norm;
            let rs = (v_s + half_s) - (qs << s_norm);
            if qs.abs() >= 32768 || !(0..=65535).contains(&rs) {
                return Err(PkntError::Bw0Divergence {
                    tap_id: "bitagent.phase1.trunc_s".into(),
                    layer_idx: m.hook_layer,
                    recurrence_step: 0,
                    reason: format!("dz_s_q={qs} or rem_s={rs} out of range"),
                });
            }
            dz_s_q_pad[dst] = goldilocks_from_i64(qs);
            rem_s_pad[dst] = F::from_u64(rs as u64);
            s_q_norm_sq += (i128::from(qs) * i128::from(qs)) as u128;

            let v_d = acc_delta[src];
            let qd = (v_d + half_s) >> s_norm;
            let rd = (v_d + half_s) - (qd << s_norm);
            if qd.abs() >= 32768 || !(0..=65535).contains(&rd) {
                return Err(PkntError::Bw0Divergence {
                    tap_id: "bitagent.phase1.trunc_delta".into(),
                    layer_idx: m.hook_layer,
                    recurrence_step: 0,
                    reason: format!("dz_delta_q={qd} or rem_delta={rd} out of range"),
                });
            }
            dz_delta_q_pad[dst] = goldilocks_from_i64(qd);
            rem_delta_pad[dst] = F::from_u64(rd as u64);
            delta_q_norm_sq += (i128::from(qd) * i128::from(qd)) as u128;
        }
        for j in 0..bk {
            let src = r * bk + j;
            let dst = r * bk_pad + j;
            let v_q = q_proj_acc[src];
            let qq = (v_q + half_q) >> (s_norm + 16);
            let rq = (v_q + half_q) - (qq << (s_norm + 16));
            if qq.abs() >= 32768 || rq < 0 || rq >= (1_i64 << 32) {
                return Err(PkntError::Bw0Divergence {
                    tap_id: "bitagent.phase1.trunc_q".into(),
                    layer_idx: m.hook_layer,
                    recurrence_step: 0,
                    reason: format!("q_proj_q={qq} or rem_q={rq} out of range"),
                });
            }
            dz_q_check(qq)?;
            q_proj_q_pad[dst] = goldilocks_from_i64(qq);
            rem_q_lo_pad[dst] = F::from_u64((rq as u64) & 0xFFFF);
            rem_q_hi_pad[dst] = F::from_u64((rq as u64) >> 16);
            q_q_norm_sq += (i128::from(qq) * i128::from(qq)) as u128;
        }
    }

    let delta_act_ratio_fp = ceil_ratio_fp_u128(delta_q_norm_sq, s_q_norm_sq);
    if !verify_delta_activation_cap(delta_q_norm_sq, s_q_norm_sq, m.max_delta_activation_ratio_fp) {
        return Err(PkntError::Bw0Divergence {
            tap_id: "bitagent.phase1.i2b_delta_cap".into(),
            layer_idx: m.hook_layer,
            recurrence_step: 0,
            reason: format!(
                "verified I2b-Delta ratio {delta_act_ratio_fp} fp > max {} fp",
                m.max_delta_activation_ratio_fp
            ),
        });
    }
    let nullspace_ratio_fp =
        ceil_ratio_fp_u128(s_q_norm_sq.saturating_sub(q_q_norm_sq), s_q_norm_sq);
    if !verify_nullspace_bound(s_q_norm_sq, q_q_norm_sq, m.max_nullspace_ratio_fp, orth_fp) {
        return Err(PkntError::Bw0Divergence {
            tap_id: "bitagent.phase1.i2c_nullspace".into(),
            layer_idx: m.hook_layer,
            recurrence_step: 0,
            reason: format!(
                "verified I2c nullspace ratio {nullspace_ratio_fp} fp exceeds max {} fp (orth={orth_fp} fp)",
                m.max_nullspace_ratio_fp
            ),
        });
    }

    // 8. Pad all 17 dynamic tables and commit under Johnson-bound WHIR.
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

    let dynamic_plan = dynamic_spec(n_traj_vars, n_out, n_bk);
    let dynamic_sources: [&[F]; 9] = [
        &dz_s_q_pad, &rem_s_pad, &dz_delta_q_pad, &rem_delta_pad, &q_proj_q_pad,
        &rem_q_lo_pad, &rem_q_hi_pad, &margin_lo_f, &margin_hi_f,
    ];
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
        dz_s_q_pad.clone(),
        rem_s_pad.clone(),
        dz_delta_q_pad.clone(),
        rem_delta_pad.clone(),
        q_proj_q_pad.clone(),
        rem_q_lo_pad.clone(),
        rem_q_hi_pad.clone(),
        u16_multiplicities(&dynamic_plan, &dynamic_sources)?,
    ];
    let (dynamic_commit, dyn_sess) = commit_multilinear_tables(
        &dyn_tables,
        whir_params,
        &format!("pknt-bitagent-{}-phase1-dynamic-v0.2.1", m.flow_name),
    )?;
    observe_bytes(&mut challenger, &dynamic_commit.root_bytes);

    // 9. FactoredMatMul #1 (`acc_S`) & #2 (`acc_abl`, forced s_Delta=0 + Merkle-verified PGD mask).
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

    // 10. DenseMatMul #3 (`acc_delta`), #4 (`q_proj_acc`), #5 (`auth_margin_acc`).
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

    // 11. Hole 2 (Phase 1): Truncation bindings + the dynamic range batch + 3 norm sumchecks!
    let r_ts = sample_ef_vec(&mut challenger, n_traj_vars + n_out);
    let claimed_acc_s_at_rts = eval_multilinear_ext(&acc_s_pad, &r_ts);
    let claimed_dz_s_q_at_rts = eval_multilinear_ext(&dz_s_q_pad, &r_ts);
    let claimed_rem_s_at_rts = eval_multilinear_ext(&rem_s_pad, &r_ts);
    dyn_queries.push((BA_DYN_ACC_S, r_ts.clone()));
    dyn_queries.push((BA_DYN_DZ_S_Q, r_ts.clone()));
    dyn_queries.push((BA_DYN_REM_S, r_ts));

    let r_td = sample_ef_vec(&mut challenger, n_traj_vars + n_out);
    let claimed_acc_delta_at_rtd = eval_multilinear_ext(&acc_delta_pad, &r_td);
    let claimed_dz_delta_q_at_rtd = eval_multilinear_ext(&dz_delta_q_pad, &r_td);
    let claimed_rem_delta_at_rtd = eval_multilinear_ext(&rem_delta_pad, &r_td);
    dyn_queries.push((BA_DYN_ACC_DELTA, r_td.clone()));
    dyn_queries.push((BA_DYN_DZ_DELTA_Q, r_td.clone()));
    dyn_queries.push((BA_DYN_REM_DELTA, r_td));

    let r_tq = sample_ef_vec(&mut challenger, n_traj_vars + n_bk);
    let claimed_q_proj_acc_at_rtq = eval_multilinear_ext(&q_proj_pad, &r_tq);
    let claimed_q_proj_q_at_rtq = eval_multilinear_ext(&q_proj_q_pad, &r_tq);
    let claimed_rem_q_lo_at_rtq = eval_multilinear_ext(&rem_q_lo_pad, &r_tq);
    let claimed_rem_q_hi_at_rtq = eval_multilinear_ext(&rem_q_hi_pad, &r_tq);
    dyn_queries.push((BA_DYN_Q_PROJ_ACC, r_tq.clone()));
    dyn_queries.push((BA_DYN_Q_PROJ_Q, r_tq.clone()));
    dyn_queries.push((BA_DYN_REM_Q_LO, r_tq.clone()));
    dyn_queries.push((BA_DYN_REM_Q_HI, r_tq));

    let (dynamic_ranges, opens) = prove_logup_u16_batch(
        &dynamic_plan, &dynamic_sources, DYNAMIC_MULT, &dyn_tables[DYNAMIC_MULT],
        whir_params, &mut challenger,
    )?;
    drop(dyn_tables);
    for op in opens {
        dyn_queries.push((op.dyn_table_idx, op.point));
    }

    let dz_s_ef: Vec<EF> = dz_s_q_pad.iter().map(|&v| EF::from(v)).collect();
    let (claimed_s_q_ef, r_sq_s, dz_s_norm_sumcheck) =
        prove_product_sumcheck(dz_s_ef.clone(), dz_s_ef, &mut challenger);
    dyn_queries.push((BA_DYN_DZ_S_Q, r_sq_s));

    let dz_d_ef: Vec<EF> = dz_delta_q_pad.iter().map(|&v| EF::from(v)).collect();
    let (claimed_d_q_ef, r_sq_d, dz_delta_norm_sumcheck) =
        prove_product_sumcheck(dz_d_ef.clone(), dz_d_ef, &mut challenger);
    dyn_queries.push((BA_DYN_DZ_DELTA_Q, r_sq_d));

    let qq_ef: Vec<EF> = q_proj_q_pad.iter().map(|&v| EF::from(v)).collect();
    let (claimed_q_q_ef, r_sq_q, q_proj_norm_sumcheck) =
        prove_product_sumcheck(qq_ef.clone(), qq_ef, &mut challenger);
    dyn_queries.push((BA_DYN_Q_PROJ_Q, r_sq_q));

    let phase1_norm_proof = Phase1NormProof {
        s_norm,
        claimed_acc_s_at_rts: ef_to_u64_pair(claimed_acc_s_at_rts),
        claimed_dz_s_q_at_rts: ef_to_u64_pair(claimed_dz_s_q_at_rts),
        claimed_rem_s_at_rts: ef_to_u64_pair(claimed_rem_s_at_rts),
        claimed_acc_delta_at_rtd: ef_to_u64_pair(claimed_acc_delta_at_rtd),
        claimed_dz_delta_q_at_rtd: ef_to_u64_pair(claimed_dz_delta_q_at_rtd),
        claimed_rem_delta_at_rtd: ef_to_u64_pair(claimed_rem_delta_at_rtd),
        claimed_q_proj_acc_at_rtq: ef_to_u64_pair(claimed_q_proj_acc_at_rtq),
        claimed_q_proj_q_at_rtq: ef_to_u64_pair(claimed_q_proj_q_at_rtq),
        claimed_rem_q_lo_at_rtq: ef_to_u64_pair(claimed_rem_q_lo_at_rtq),
        claimed_rem_q_hi_at_rtq: ef_to_u64_pair(claimed_rem_q_hi_at_rtq),
        dynamic_ranges,
        dz_s_norm_sumcheck,
        claimed_s_q_norm_sq: ef_to_u64_pair(claimed_s_q_ef),
        dz_delta_norm_sumcheck,
        claimed_delta_q_norm_sq: ef_to_u64_pair(claimed_d_q_ef),
        q_proj_norm_sumcheck,
        claimed_q_q_norm_sq: ef_to_u64_pair(claimed_q_q_ef),
    };

    // 12. Universal Signed Verdict Proof (`I3-Signed`) (margin limbs already range-checked in v0.2.1).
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

    let signed_verdict_proof = UniversalSignedVerdictProof {
        n_trajectories: n,
        n_traj_vars,
        shared_weighted_sum: ef_to_u64_pair(sum_a),
        signed_margin_sumcheck,
        limb_decomp_sumcheck,
        claimed_margin_at_ra: ef_to_u64_pair(claimed_m_ra),
        claimed_lo_at_rb: ef_to_u64_pair(claimed_lo_rb),
        claimed_hi_at_rb: ef_to_u64_pair(claimed_hi_rb),
        legacy_margin_ranges: [(); 2],
    };

    // 13. Batch open ALL static & dynamic Johnson-bound WHIR queries!
    let static_whir_proof = open_at_prescribed_points(&static_sess, &static_queries, whir_params)?;
    let dynamic_whir_proof = open_at_prescribed_points(&dyn_sess, &dyn_queries, whir_params)?;

    let bundle = BitAgentFlowProofBundle {
        schema_version: "pknt-bitagent-flow-proof-v0.2.1".into(),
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
        pgd_bank_merkle_root: pgd_bank_merkle_root.clone(),
        pgd_merkle_path,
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
        r1_delta_norm_proof,
        r2_bridge_proof,
        bridge_bind_proof,
        dynamic_commit,
        active_vpd_proof,
        ablated_vpd_proof,
        delta_leakage_proof,
        bridge_proj_proof,
        auth_margin_proof,
        phase1_norm_proof,
        signed_verdict_proof,
        static_whir_proof,
        dynamic_whir_proof,
    };

    let bundle_bytes = postcard::to_allocvec(&bundle)
        .map_err(|e| PkntError::InvalidFixture(format!("postcard encode error: {e}")))?;
    let card = BitAgentFlowClaimCard {
        schema_version: "pknt-bitagent-flow-card-v0.2.1".into(),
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
        pgd_bank_merkle_root,
        norm_shift_s: s_norm,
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

#[inline]
fn dz_q_check(val: i64) -> Result<(), PkntError> {
    if val.abs() >= 32768 {
        return Err(PkntError::InvalidFixture("rescaled value exceeds i16 bound".into()));
    }
    Ok(())
}

// Postcard encodes fixed arrays without a length and () as zero bytes.
// Preserve the original v0.2 wire layout without copying the common verifier.
type V02 = BitAgentFlowProofBundle<
    [LogUpShiftedRangeProof; 3], [LogUpShiftedRangeProof; 7],
    LogUpShiftedRangeProof, LogUpU16RangeProof,
>;

// Shape is part of the statement. Padding an outer opening to a larger
// polynomial is inappropriate here: queries must cover the entire column.
fn validate_batch_layout(b: &BitAgentFlowProofBundle) -> Result<(), PkntError> {
    let dims = [b.d, b.d_ff, b.vpd_k, b.bridge_k, b.n_trajectories];
    if dims.iter().any(|&d| d == 0 || d > (1 << 24))
        || !b.d.is_power_of_two() || !b.bridge_k.is_power_of_two()
        || b.whir_params.folding_factor != 4
    {
        return Err(PkntError::InvalidFixture("invalid batch dimensions".into()));
    }
    let [d, input, rank, bk, n] = dims.map(|d| d.next_power_of_two().ilog2() as usize);
    let n = n.max(4);
    // Worst-case sum of squares must be strictly below Goldilocks p/2.
    if d + input + 38 >= 63 || 2 * bk + 46 >= 63 || n + d.max(bk) + 30 >= 63 {
        return Err(PkntError::InvalidFixture("norm exceeds integer headroom".into()));
    }
    fn check(c: &WhirCommittedSet, domain: &str, vars: &[usize]) -> Result<(), PkntError> {
        let lens: Vec<_> = vars.iter().map(|v| 1usize << v).collect();
        let padded: Vec<_> = vars.iter().map(|&v| v.max(4)).collect();
        let size: usize = padded.iter().map(|v| 1usize << v).sum();
        if c.domain_sep != domain || c.logical_lens != lens || c.table_vars != padded
            || c.stacked_num_vars != size.next_power_of_two().ilog2() as usize {
            return Err(PkntError::InvalidFixture(format!("incorrect layout for {domain}")));
        }
        Ok(())
    }
    check(&b.static_commit, "pknt-bitagent-shared-phase0-static-v0.2.1", &[
        d+input, rank+d, rank+input, d+input, bk+d, 2*bk, bk+d, d, 2*bk, 2*bk, bk+d, 16,
    ])?;
    check(&b.r1_delta_norm_proof.delta_limb_commit,
        "pknt-bitagent-shared-phase0-dlimb-v0.2.1", &[d+input; 2])?;
    check(&b.bridge_bind_proof.gram_limb_commit,
        "pknt-bitagent-shared-phase0-glimb-v0.2.1", &[2*bk; 4])?;
    check(&b.dynamic_commit, &format!("pknt-bitagent-{}-phase1-dynamic-v0.2.1", b.flow_name), &[
        n+input, n+rank, n+d, n+d, n+d, n+bk, n+d, n, n, n,
        n+d, n+d, n+d, n+d, n+bk, n+bk, n+bk, 16,
    ])
}

enum Ranges<'a> {
    Legacy(&'a V02),
    Batched(&'a BitAgentFlowProofBundle),
}

pub fn verify_bitagent_bytes(bytes: &[u8], card: &BitAgentFlowClaimCard) -> Result<(), PkntError> {
    fn decode<'a, T: Deserialize<'a>>(bytes: &'a [u8]) -> Result<T, PkntError> {
        let (bundle, rest) = postcard::take_from_bytes(bytes)
            .map_err(|e| PkntError::InvalidFixture(format!("invalid BitAgent encoding: {e}")))?;
        if !rest.is_empty() {
            return Err(PkntError::InvalidFixture("unexpected bytes after BitAgent proof".into()));
        }
        Ok(bundle)
    }
    match card.schema_version.as_str() {
        "pknt-bitagent-flow-card-v0.2" => {
            let old: V02 = decode(bytes)?;
            verify_inner(&old, card, Ranges::Legacy(&old))
        }
        "pknt-bitagent-flow-card-v0.2.1" => verify_bitagent_flow(&decode(bytes)?, card),
        _ => Err(PkntError::InvalidFixture("unsupported BitAgent card version".into())),
    }
}

/// Cryptographically verifies a `v0.2.1` `BitAgentFlowProofBundle` standalone (zero weight access!).
/// Every norm, Gram residual, `M_A` fusion, and PGD row check is verified cryptographically —
/// NEVER trusting prover-supplied plaintext `u32` ratios!
pub fn verify_bitagent_flow(
    bundle: &BitAgentFlowProofBundle,
    card: &BitAgentFlowClaimCard,
) -> Result<(), PkntError> {
    verify_inner(bundle, card, Ranges::Batched(bundle))
}

fn verify_inner<S: Serialize, D: Serialize, B: Serialize, M: Serialize>(
    bundle: &BitAgentFlowProofBundle<S, D, B, M>,
    card: &BitAgentFlowClaimCard,
    ranges: Ranges<'_>,
) -> Result<(), PkntError> {
    bundle.whir_params.validate()?;
    let err = |gate: &str, msg: &str| PkntError::Bw0Divergence {
        tap_id: gate.into(),
        layer_idx: bundle.hook_layer,
        recurrence_step: 0,
        reason: msg.into(),
    };
    let version = if matches!(ranges, Ranges::Legacy(_)) { "0.2" } else { "0.2.1" };
    if bundle.schema_version != format!("pknt-bitagent-flow-proof-v{version}")
        || card.schema_version != format!("pknt-bitagent-flow-card-v{version}") {
        return Err(err("verify.schema", "proof/card version mismatch"));
    }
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
    if bundle.interventional_swap_rate_fp < bundle.min_swap_threshold_fp {
        return Err(err("verify.r3_swap", "R3 interventional swap rate below threshold"));
    }
    let s_norm = bundle.phase1_norm_proof.s_norm;
    if s_norm != BITAGENT_NORM_SHIFT_S {
        return Err(err("verify.norm_shift", "unsupported norm_shift_s (expected 16)"));
    }

    let bundle_bytes = postcard::to_allocvec(bundle)
        .map_err(|e| PkntError::InvalidFixture(format!("postcard encode error: {e}")))?;
    let actual_hash = blake3_hex(&bundle_bytes);
    let signs_digest = signs_blake3(&bundle.expected_signs);
    if card.proof_bundle_blake3 != actual_hash
        || card.expected_signs_blake3 != signs_digest
        || card.static_whir_root != bundle.static_commit.root_hex
        || card.dynamic_whir_root != bundle.dynamic_commit.root_hex
        || card.pgd_bank_merkle_root != bundle.pgd_bank_merkle_root
        || card.norm_shift_s != s_norm
        || card.flow_name != bundle.flow_name
        || card.n_trajectories_verified != bundle.n_trajectories
        || !card.universal_signed_verdict_agreement_proven
    {
        return Err(err("verify.claim_card", "Claim Card disagrees with cryptographic bundle"));
    }

    if let Ranges::Batched(b) = ranges {
        validate_batch_layout(b)?;
    }

    // Hole 4: Parse committed PGD Merkle root & verify Fiat-Shamir row index + Merkle inclusion!
    if !bundle.d.is_power_of_two() || !bundle.bridge_k.is_power_of_two() || bundle.vpd_k == 0 {
        return Err(err("verify.dims", "invalid model/bridge/VPD dimensions"));
    }
    if bundle.pgd_row_values.len() != bundle.vpd_k {
        return Err(err("verify.pgd_merkle", "pgd_row_values length != vpd_k"));
    }
    let pgd_merkle_root_bytes = hex_to_bytes32(&bundle.pgd_bank_merkle_root, "verify.pgd_merkle")?;
    let exp_pgd = derive_ba_pgd_row(
        &bundle.static_commit.root_bytes,
        &pgd_merkle_root_bytes,
        &bundle.flow_name,
        &bundle.tracefixer_chain_root,
        bundle.n_trajectories,
        bundle.pgd_bank_rows,
    );
    if bundle.pgd_row_idx != exp_pgd {
        return Err(err("verify.pgd_row", "Fiat-Shamir PGD row mismatch"));
    }
    verify_pgd_merkle_inclusion(
        &pgd_merkle_root_bytes,
        bundle.pgd_bank_rows,
        bundle.pgd_row_idx,
        &bundle.pgd_row_values,
        &bundle.pgd_merkle_path,
    )?;

    // Reconstruct Fiat-Shamir challenger (EXACT same observation order as prover!)
    let mut challenger = new_p3_challenger(format!("pknt-bitagent-signed-zkm-v{version}").as_bytes());
    observe_bytes(&mut challenger, &bundle.static_commit.root_bytes);
    observe_bytes(&mut challenger, &bundle.r1_delta_norm_proof.delta_limb_commit.root_bytes);
    observe_bytes(&mut challenger, &bundle.bridge_bind_proof.gram_limb_commit.root_bytes);
    observe_bytes(&mut challenger, &pgd_merkle_root_bytes);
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
    challenger.observe(F::from_u64(u64::from(s_norm)));

    let mut static_queries: Vec<(usize, Vec<EF>)> = Vec::new();
    let mut static_expected: Vec<EF> = Vec::new();
    let mut dlimb_queries: Vec<(usize, Vec<EF>)> = Vec::new();
    let mut dlimb_expected: Vec<EF> = Vec::new();
    let mut glimb_queries: Vec<(usize, Vec<EF>)> = Vec::new();
    let mut glimb_expected: Vec<EF> = Vec::new();
    let mut dyn_queries: Vec<(usize, Vec<EF>)> = Vec::new();
    let mut dyn_expected: Vec<EF> = Vec::new();

    // 1. Verify Phase 0 R1-Delta identity + Hole 2 Static Frobenius Norm Proof!
    let r1 = &bundle.r1_delta_proof;
    let n_out_exp = bundle.d.trailing_zeros() as usize;
    let n_in_exp = bundle.d_ff.next_power_of_two().trailing_zeros() as usize;
    if r1.n_out != n_out_exp || r1.n_in != n_in_exp || r1.delta_scale_shift_s_v > 24 {
        return Err(err("verify.r1_delta", "invalid R1-Delta matrix dimensions or scale shift"));
    }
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

    let r1n = &bundle.r1_delta_norm_proof;
    let mat_vars = r1.n_out + r1.n_in;
    match ranges {
        Ranges::Batched(b) => {
            let plan = static_spec(n_out_exp, n_in_exp, bundle.bridge_k.ilog2() as usize);
            let opens = verify_logup_u16_batch(&b.r1_delta_norm_proof.static_ranges,
                &plan, STATIC_MULT, &bundle.whir_params, &mut challenger)?;
            for (i, op) in opens.into_iter().enumerate() {
                let (queries, expected) = match i {
                    2..=4 => (&mut dlimb_queries, &mut dlimb_expected),
                    5..=10 => (&mut glimb_queries, &mut glimb_expected),
                    _ => (&mut static_queries, &mut static_expected),
                };
                queries.push((op.dyn_table_idx, op.point));
                expected.push(op.eval);
            }
        }
        Ranges::Legacy(b) => {
            let [w, lo, hi] = &b.r1_delta_norm_proof.static_ranges;
            let op = verify_logup_range_bound_shifted(w, BA_STATIC_WDOWN, mat_vars,
                32768, 16, &bundle.whir_params, &mut challenger)?;
            static_queries.push((op.dyn_table_idx, op.point));
            static_expected.push(op.eval);
            for (proof, idx, bits) in [(lo, BA_DLIMB_LO, 16), (hi, BA_DLIMB_HI, 4)] {
                let op = verify_logup_range_bound_shifted(proof, idx, mat_vars,
                    0, bits, &bundle.whir_params, &mut challenger)?;
                dlimb_queries.push((op.dyn_table_idx, op.point));
                dlimb_expected.push(op.eval);
            }
        }
    }

    let r_dlimb = sample_ef_vec(&mut challenger, mat_vars);
    let d_rl = ef_from_u64_pair(r1n.claimed_delta_at_rlimb.0, r1n.claimed_delta_at_rlimb.1);
    let dlo_rl = ef_from_u64_pair(r1n.claimed_delta_lo_at_rlimb.0, r1n.claimed_delta_lo_at_rlimb.1);
    let dhi_rl = ef_from_u64_pair(r1n.claimed_delta_hi_at_rlimb.0, r1n.claimed_delta_hi_at_rlimb.1);
    if d_rl + EF::from_u64(DELTA_RANGE_SHIFT as u64) != dlo_rl + EF::from_u64(65536) * dhi_rl {
        return Err(err("verify.r1_delta_limb", "vpd_delta + 2^19 != delta_lo + 2^16 * delta_hi"));
    }
    static_queries.push((BA_STATIC_VPD_DELTA, r_dlimb.clone()));
    static_expected.push(d_rl);
    dlimb_queries.push((BA_DLIMB_LO, r_dlimb.clone()));
    dlimb_expected.push(dlo_rl);
    dlimb_queries.push((BA_DLIMB_HI, r_dlimb));
    dlimb_expected.push(dhi_rl);

    let claimed_dfrob_ef = ef_from_u64_pair(r1n.claimed_delta_frob_sq.0, r1n.claimed_delta_frob_sq.1);
    let (r_dsq, df1, df2) = verify_product_sumcheck(
        claimed_dfrob_ef,
        &r1n.delta_norm_sumcheck,
        &mut challenger,
        "phase0.r1_delta_norm",
    )?;
    if df1 != df2 {
        return Err(err("verify.r1_delta_norm", "delta self-inner-product final_f != final_g"));
    }
    static_queries.push((BA_STATIC_VPD_DELTA, r_dsq));
    static_expected.push(df1);

    let claimed_wfrob_ef = ef_from_u64_pair(r1n.claimed_wdown_frob_sq.0, r1n.claimed_wdown_frob_sq.1);
    let (r_wsq, wf1, wf2) = verify_product_sumcheck(
        claimed_wfrob_ef,
        &r1n.wdown_norm_sumcheck,
        &mut challenger,
        "phase0.r1_wdown_norm",
    )?;
    if wf1 != wf2 {
        return Err(err("verify.r1_wdown_norm", "wdown self-inner-product final_f != final_g"));
    }
    static_queries.push((BA_STATIC_WDOWN, r_wsq));
    static_expected.push(wf1);

    // Verify `delta_limb_commit` openings AND exact u128 R1-Delta Frobenius policy check!
    let dl_evals = verify_at_prescribed_points(
        &r1n.delta_limb_commit,
        &r1n.delta_limb_whir_proof,
        &dlimb_queries,
        &bundle.whir_params,
    )?;
    for (idx, (&got, &exp)) in dl_evals.iter().zip(dlimb_expected.iter()).enumerate() {
        if got != exp {
            return Err(err(&format!("verify.dlimb_whir[{idx}]"), "delta_limb WHIR opening mismatch"));
        }
    }
    let verified_delta_frob_sq = u128::from(lift_verified_nonneg_u64(claimed_dfrob_ef, "verify.r1_delta_norm")?);
    let verified_wdown_frob_sq = u128::from(lift_verified_nonneg_u64(claimed_wfrob_ef, "verify.r1_wdown_norm")?);
    let verified_w_scaled_sq = verified_wdown_frob_sq << (2 * r1.delta_scale_shift_s_v);
    if (RATIO_FP_SCALE * RATIO_FP_SCALE).saturating_mul(verified_delta_frob_sq)
        > u128::from(bundle.max_delta_frobenius_ratio_fp)
            .pow(2)
            .saturating_mul(verified_w_scaled_sq)
    {
        return Err(err(
            "verify.r1_delta_norm",
            "sumcheck-verified R1-Delta Frobenius ratio exceeds max_delta_frobenius_ratio_fp",
        ));
    }

    // 2. Verify Phase 0 R2 + Hole 3 (`BridgeBindAndGramProof`: `I_k` binding, verified `orth_fp`, `M_A` fusion)!
    let bb = &bundle.bridge_bind_proof;
    let n_bk = bundle.bridge_k.trailing_zeros() as usize;
    let n_out = bundle.d.trailing_zeros() as usize;
    let q16_sq_ef = EF::from_u64(1_u64 << 32);

    let pk_open = verify_dense_matmul(&bundle.r2_bridge_proof.pk_gram_proof, &mut challenger)?;
    if pk_open.y_point.len() != 2 * n_bk {
        return Err(err("verify.r2_gram_pk_id", "pk_gram y_point length != 2 * n_bk"));
    }
    static_queries.push((BA_STATIC_BRIDGE_PK, pk_open.x_point));
    static_expected.push(pk_open.x_eval);
    static_queries.push((BA_STATIC_BRIDGE_PK, pk_open.w_point));
    static_expected.push(pk_open.w_eval);
    let claimed_epk_y = ef_from_u64_pair(bb.claimed_err_pk_at_gram_y.0, bb.claimed_err_pk_at_gram_y.1);
    let id_eq_pk = eq_point_eval(&pk_open.y_point[..n_bk], &pk_open.y_point[n_bk..]);
    if pk_open.y_eval != claimed_epk_y + q16_sq_ef * id_eq_pk {
        return Err(err("verify.r2_gram_pk_id", "P_k P_k^T != err_pk + 2^32 * I_k"));
    }
    static_queries.push((BA_STATIC_PK_GRAM_ERR, pk_open.y_point));
    static_expected.push(claimed_epk_y);

    let r_open = verify_dense_matmul(&bundle.r2_bridge_proof.r_gram_proof, &mut challenger)?;
    if r_open.y_point.len() != 2 * n_bk {
        return Err(err("verify.r2_gram_r_id", "r_gram y_point length != 2 * n_bk"));
    }
    static_queries.push((BA_STATIC_BRIDGE_R, r_open.x_point));
    static_expected.push(r_open.x_eval);
    static_queries.push((BA_STATIC_BRIDGE_R, r_open.w_point));
    static_expected.push(r_open.w_eval);
    let claimed_er_y = ef_from_u64_pair(bb.claimed_err_r_at_gram_y.0, bb.claimed_err_r_at_gram_y.1);
    let id_eq_r = eq_point_eval(&r_open.y_point[..n_bk], &r_open.y_point[n_bk..]);
    if r_open.y_eval != claimed_er_y + q16_sq_ef * id_eq_r {
        return Err(err("verify.r2_gram_r_id", "R R^T != err_r + 2^32 * I_k"));
    }
    static_queries.push((BA_STATIC_R_GRAM_ERR, r_open.y_point));
    static_expected.push(claimed_er_y);

    // Range-check `err_pk` and `err_r` limbs + bind at random points
    let gram_vars = 2 * n_bk;
    if let Ranges::Legacy(b) = ranges {
        for (idx, proof) in b.bridge_bind_proof.legacy_gram_ranges.iter().enumerate() {
            let bits = if idx % 2 == 0 { 16 } else { 8 };
            let op = verify_logup_range_bound_shifted(proof, idx, gram_vars,
                0, bits, &bundle.whir_params, &mut challenger)?;
            glimb_queries.push((op.dyn_table_idx, op.point));
            glimb_expected.push(op.eval);
        }
    }

    let r_glimb_pk = sample_ef_vec(&mut challenger, gram_vars);
    let epk_rl = ef_from_u64_pair(bb.claimed_err_pk_at_rlimb.0, bb.claimed_err_pk_at_rlimb.1);
    let pklo_rl = ef_from_u64_pair(bb.claimed_pk_lo_at_rlimb.0, bb.claimed_pk_lo_at_rlimb.1);
    let pkhi_rl = ef_from_u64_pair(bb.claimed_pk_hi_at_rlimb.0, bb.claimed_pk_hi_at_rlimb.1);
    if epk_rl + EF::from_u64(GRAM_ERR_RANGE_SHIFT as u64) != pklo_rl + EF::from_u64(65536) * pkhi_rl {
        return Err(err("verify.r2_gram_pk_limb", "err_pk + 2^23 != pk_lo + 2^16 * pk_hi"));
    }
    static_queries.push((BA_STATIC_PK_GRAM_ERR, r_glimb_pk.clone()));
    static_expected.push(epk_rl);
    glimb_queries.push((BA_GLIMB_PK_LO, r_glimb_pk.clone()));
    glimb_expected.push(pklo_rl);
    glimb_queries.push((BA_GLIMB_PK_HI, r_glimb_pk));
    glimb_expected.push(pkhi_rl);

    let r_glimb_r = sample_ef_vec(&mut challenger, gram_vars);
    let er_rl = ef_from_u64_pair(bb.claimed_err_r_at_rlimb.0, bb.claimed_err_r_at_rlimb.1);
    let rlo_rl = ef_from_u64_pair(bb.claimed_r_lo_at_rlimb.0, bb.claimed_r_lo_at_rlimb.1);
    let rhi_rl = ef_from_u64_pair(bb.claimed_r_hi_at_rlimb.0, bb.claimed_r_hi_at_rlimb.1);
    if er_rl + EF::from_u64(GRAM_ERR_RANGE_SHIFT as u64) != rlo_rl + EF::from_u64(65536) * rhi_rl {
        return Err(err("verify.r2_gram_r_limb", "err_r + 2^23 != r_lo + 2^16 * r_hi"));
    }
    static_queries.push((BA_STATIC_R_GRAM_ERR, r_glimb_r.clone()));
    static_expected.push(er_rl);
    glimb_queries.push((BA_GLIMB_R_LO, r_glimb_r.clone()));
    glimb_expected.push(rlo_rl);
    glimb_queries.push((BA_GLIMB_R_HI, r_glimb_r));
    glimb_expected.push(rhi_rl);

    // Self-inner-product sumchecks for `S_pk` and `S_r` + exact u128 orthogonality check!
    let s_pk_ef = ef_from_u64_pair(bb.claimed_pk_err_sq.0, bb.claimed_pk_err_sq.1);
    let (r_pk_sq, p1, p2) = verify_product_sumcheck(s_pk_ef, &bb.pk_err_norm_sumcheck, &mut challenger, "phase0.r2_pk_err_norm")?;
    if p1 != p2 {
        return Err(err("verify.r2_gram_orth", "err_pk self-inner-product final_f != final_g"));
    }
    static_queries.push((BA_STATIC_PK_GRAM_ERR, r_pk_sq));
    static_expected.push(p1);

    let s_r_ef = ef_from_u64_pair(bb.claimed_r_err_sq.0, bb.claimed_r_err_sq.1);
    let (r_r_sq, q1, q2) = verify_product_sumcheck(s_r_ef, &bb.r_err_norm_sumcheck, &mut challenger, "phase0.r2_r_err_norm")?;
    if q1 != q2 {
        return Err(err("verify.r2_gram_orth", "err_r self-inner-product final_f != final_g"));
    }
    static_queries.push((BA_STATIC_R_GRAM_ERR, r_r_sq));
    static_expected.push(q1);

    let gl_evals = verify_at_prescribed_points(
        &bb.gram_limb_commit,
        &bb.gram_limb_whir_proof,
        &glimb_queries,
        &bundle.whir_params,
    )?;
    for (idx, (&got, &exp)) in gl_evals.iter().zip(glimb_expected.iter()).enumerate() {
        if got != exp {
            return Err(err(&format!("verify.glimb_whir[{idx}]"), "gram_limb WHIR opening mismatch"));
        }
    }
    let verified_s_pk = u128::from(lift_verified_nonneg_u64(s_pk_ef, "verify.r2_gram_orth")?);
    let verified_s_r = u128::from(lift_verified_nonneg_u64(s_r_ef, "verify.r2_gram_orth")?);
    let verified_orth_err_sq = verified_s_pk + verified_s_r;
    if (RATIO_FP_SCALE * RATIO_FP_SCALE).saturating_mul(verified_orth_err_sq)
        > u128::from(bundle.max_orthogonality_error_fp)
            .pow(2)
            .saturating_mul(1_u128 << 64)
    {
        return Err(err(
            "verify.r2_gram_orth",
            "sumcheck-verified bridge Gram error exceeds max_orthogonality_error_fp",
        ));
    }
    // Derive verified_orth_fp strictly from verified sumchecks (never trusting plaintext u32!)
    let verified_orth_fp = ceil_ratio_fp_u128(verified_orth_err_sq, 1_u128 << 64);

    // Verify `M_A == rescale(R @ P_k, 16)`
    let ma_open = verify_dense_matmul(&bb.ma_fusion_matmul, &mut challenger)?;
    if ma_open.w_point.len() != n_out + n_bk || ma_open.y_point.len() != n_bk + n_out {
        return Err(err("verify.r2_ma_fusion", "ma_fusion_matmul point length mismatch"));
    }
    static_queries.push((BA_STATIC_BRIDGE_R, ma_open.x_point));
    static_expected.push(ma_open.x_eval);
    let mut pk_swapped_pt = ma_open.w_point[n_out..].to_vec();
    pk_swapped_pt.extend_from_slice(&ma_open.w_point[..n_out]);
    static_queries.push((BA_STATIC_BRIDGE_PK, pk_swapped_pt));
    static_expected.push(ma_open.w_eval);

    let ma_fy = ef_from_u64_pair(bb.claimed_ma_at_fusion_y.0, bb.claimed_ma_at_fusion_y.1);
    let rem_ma_fy = ef_from_u64_pair(bb.claimed_rem_ma_at_fusion_y.0, bb.claimed_rem_ma_at_fusion_y.1);
    if ma_open.y_eval + EF::from_u64(32768) != EF::from_u64(65536) * ma_fy + rem_ma_fy {
        return Err(err("verify.r2_ma_fusion", "R @ P_k + 2^15 != 2^16 * M_A + rem_ma"));
    }
    static_queries.push((BA_STATIC_BRIDGE_MA, ma_open.y_point.clone()));
    static_expected.push(ma_fy);
    static_queries.push((BA_STATIC_BRIDGE_MA_REM, ma_open.y_point));
    static_expected.push(rem_ma_fy);

    if let Ranges::Legacy(b) = ranges {
        let op = verify_logup_range_bound_shifted(&b.bridge_bind_proof.legacy_rem_ma_range,
            BA_STATIC_BRIDGE_MA_REM, n_bk + n_out, 0, 16, &bundle.whir_params, &mut challenger)?;
        static_queries.push((op.dyn_table_idx, op.point));
        static_expected.push(op.eval);
    }

    // 3. Observe dynamic commitment root
    observe_bytes(&mut challenger, &bundle.dynamic_commit.root_bytes);

    let n_traj_pad = bundle
        .n_trajectories
        .max(1 << bundle.whir_params.folding_factor)
        .next_power_of_two();
    let n_traj_vars = n_traj_pad.trailing_zeros() as usize;
    let k_pad = bundle.vpd_k.next_power_of_two();

    // 4. FactoredMatMul #1 (`acc_S`) & #2 (`acc_abl` using Merkle-verified `pgd_row_values`)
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

    // 6. Hole 2 (Phase 1): Verify truncation bindings, the dynamic range batch, and 3 norm sumchecks!
    let p1n = &bundle.phase1_norm_proof;
    let half_s_ef = EF::from_u64(1_u64 << (s_norm - 1));
    let scale_s_ef = EF::from_u64(1_u64 << s_norm);
    let half_q_ef = EF::from_u64(1_u64 << (s_norm + 15));
    let scale_q_ef = EF::from_u64(1_u64 << (s_norm + 16));
    let pow16 = EF::from_u64(65536);

    let r_ts = sample_ef_vec(&mut challenger, n_traj_vars + n_out);
    let acc_s_rts = ef_from_u64_pair(p1n.claimed_acc_s_at_rts.0, p1n.claimed_acc_s_at_rts.1);
    let dz_s_rts = ef_from_u64_pair(p1n.claimed_dz_s_q_at_rts.0, p1n.claimed_dz_s_q_at_rts.1);
    let rem_s_rts = ef_from_u64_pair(p1n.claimed_rem_s_at_rts.0, p1n.claimed_rem_s_at_rts.1);
    if acc_s_rts + half_s_ef != scale_s_ef * dz_s_rts + rem_s_rts {
        return Err(err("verify.truncation", "acc_s truncation identity failed"));
    }
    dyn_queries.push((BA_DYN_ACC_S, r_ts.clone()));
    dyn_expected.push(acc_s_rts);
    dyn_queries.push((BA_DYN_DZ_S_Q, r_ts.clone()));
    dyn_expected.push(dz_s_rts);
    dyn_queries.push((BA_DYN_REM_S, r_ts));
    dyn_expected.push(rem_s_rts);

    let r_td = sample_ef_vec(&mut challenger, n_traj_vars + n_out);
    let acc_d_rtd = ef_from_u64_pair(p1n.claimed_acc_delta_at_rtd.0, p1n.claimed_acc_delta_at_rtd.1);
    let dz_d_rtd = ef_from_u64_pair(p1n.claimed_dz_delta_q_at_rtd.0, p1n.claimed_dz_delta_q_at_rtd.1);
    let rem_d_rtd = ef_from_u64_pair(p1n.claimed_rem_delta_at_rtd.0, p1n.claimed_rem_delta_at_rtd.1);
    if acc_d_rtd + half_s_ef != scale_s_ef * dz_d_rtd + rem_d_rtd {
        return Err(err("verify.truncation", "acc_delta truncation identity failed"));
    }
    dyn_queries.push((BA_DYN_ACC_DELTA, r_td.clone()));
    dyn_expected.push(acc_d_rtd);
    dyn_queries.push((BA_DYN_DZ_DELTA_Q, r_td.clone()));
    dyn_expected.push(dz_d_rtd);
    dyn_queries.push((BA_DYN_REM_DELTA, r_td));
    dyn_expected.push(rem_d_rtd);

    let r_tq = sample_ef_vec(&mut challenger, n_traj_vars + n_bk);
    let q_acc_rtq = ef_from_u64_pair(p1n.claimed_q_proj_acc_at_rtq.0, p1n.claimed_q_proj_acc_at_rtq.1);
    let q_q_rtq = ef_from_u64_pair(p1n.claimed_q_proj_q_at_rtq.0, p1n.claimed_q_proj_q_at_rtq.1);
    let rq_lo_rtq = ef_from_u64_pair(p1n.claimed_rem_q_lo_at_rtq.0, p1n.claimed_rem_q_lo_at_rtq.1);
    let rq_hi_rtq = ef_from_u64_pair(p1n.claimed_rem_q_hi_at_rtq.0, p1n.claimed_rem_q_hi_at_rtq.1);
    if q_acc_rtq + half_q_ef != scale_q_ef * q_q_rtq + rq_lo_rtq + pow16 * rq_hi_rtq {
        return Err(err("verify.truncation", "q_proj_acc truncation identity failed"));
    }
    dyn_queries.push((BA_DYN_Q_PROJ_ACC, r_tq.clone()));
    dyn_expected.push(q_acc_rtq);
    dyn_queries.push((BA_DYN_Q_PROJ_Q, r_tq.clone()));
    dyn_expected.push(q_q_rtq);
    dyn_queries.push((BA_DYN_REM_Q_LO, r_tq.clone()));
    dyn_expected.push(rq_lo_rtq);
    dyn_queries.push((BA_DYN_REM_Q_HI, r_tq));
    dyn_expected.push(rq_hi_rtq);

    let plan = dynamic_spec(n_traj_vars, n_out, n_bk);
    let opens = match ranges {
        Ranges::Batched(b) => verify_logup_u16_batch(&b.phase1_norm_proof.dynamic_ranges,
            &plan, DYNAMIC_MULT, &bundle.whir_params, &mut challenger)?,
        Ranges::Legacy(b) => b.phase1_norm_proof.dynamic_ranges.iter().zip(plan)
            .map(|(proof, q)| verify_logup_range_bound_shifted(proof, q.table, q.vars,
                q.shift.into(), 16, &bundle.whir_params, &mut challenger))
            .collect::<Result<Vec<_>,_>>()?,
    };
    for op in opens {
        dyn_queries.push((op.dyn_table_idx, op.point));
        dyn_expected.push(op.eval);
    }

    let s_q_ef = ef_from_u64_pair(p1n.claimed_s_q_norm_sq.0, p1n.claimed_s_q_norm_sq.1);
    let (r_sq_s, sf1, sf2) = verify_product_sumcheck(s_q_ef, &p1n.dz_s_norm_sumcheck, &mut challenger, "phase1.dz_s_norm")?;
    if sf1 != sf2 {
        return Err(err("verify.i2b_delta_norm", "dz_s_q self-inner-product final_f != final_g"));
    }
    dyn_queries.push((BA_DYN_DZ_S_Q, r_sq_s));
    dyn_expected.push(sf1);

    let d_q_ef = ef_from_u64_pair(p1n.claimed_delta_q_norm_sq.0, p1n.claimed_delta_q_norm_sq.1);
    let (r_sq_d, df1, df2) = verify_product_sumcheck(d_q_ef, &p1n.dz_delta_norm_sumcheck, &mut challenger, "phase1.dz_delta_norm")?;
    if df1 != df2 {
        return Err(err("verify.i2b_delta_norm", "dz_delta_q self-inner-product final_f != final_g"));
    }
    dyn_queries.push((BA_DYN_DZ_DELTA_Q, r_sq_d));
    dyn_expected.push(df1);

    let q_q_ef = ef_from_u64_pair(p1n.claimed_q_q_norm_sq.0, p1n.claimed_q_q_norm_sq.1);
    let (r_sq_q, qf1, qf2) = verify_product_sumcheck(q_q_ef, &p1n.q_proj_norm_sumcheck, &mut challenger, "phase1.q_proj_norm")?;
    if qf1 != qf2 {
        return Err(err("verify.i2c_nullspace_norm", "q_proj_q self-inner-product final_f != final_g"));
    }
    dyn_queries.push((BA_DYN_Q_PROJ_Q, r_sq_q));
    dyn_expected.push(qf1);

    // Enforce I2b-Delta & I2c strictly from sumcheck-verified norms + verified_orth_fp!
    let verified_s_q_sq = u128::from(lift_verified_nonneg_u64(s_q_ef, "verify.i2b_delta_norm")?);
    let verified_d_q_sq = u128::from(lift_verified_nonneg_u64(d_q_ef, "verify.i2b_delta_norm")?);
    let verified_q_q_sq = u128::from(lift_verified_nonneg_u64(q_q_ef, "verify.i2c_nullspace_norm")?);
    if !verify_delta_activation_cap(verified_d_q_sq, verified_s_q_sq, bundle.max_delta_activation_ratio_fp) {
        return Err(err(
            "verify.i2b_delta_norm",
            "sumcheck-verified I2b-Delta activation ratio exceeds max_delta_activation_ratio_fp",
        ));
    }
    if !verify_nullspace_bound(
        verified_s_q_sq,
        verified_q_q_sq,
        bundle.max_nullspace_ratio_fp,
        verified_orth_fp,
    ) {
        return Err(err(
            "verify.i2c_nullspace_norm",
            "sumcheck-verified I2c conservative Pythagoras nullspace check failed",
        ));
    }

    // 7. Universal Signed Verdict Proof (`I3-Signed`) (margin limbs already range-checked in v0.2.1).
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
        return Err(err("verify.signed_verdict.w_signed", "public signed eq weight mismatch"));
    }
    let claimed_m_ra = ef_from_u64_pair(sv.claimed_margin_at_ra.0, sv.claimed_margin_at_ra.1);
    if margin_ra_term != claimed_m_ra {
        return Err(err("verify.signed_verdict.margin_ra", "margin(r_A) disagrees with sumcheck A"));
    }

    let (r_b, w_active_rb, limb_rb_term) = verify_product_sumcheck(
        shared_sum,
        &sv.limb_decomp_sumcheck,
        &mut challenger,
        "phase1.i3_limb_decomp",
    )?;
    if w_active_rb != eval_public_active_eq(&beta, &r_b, bundle.n_trajectories) {
        return Err(err("verify.signed_verdict.w_active", "public active eq weight mismatch"));
    }
    let claimed_lo_rb = ef_from_u64_pair(sv.claimed_lo_at_rb.0, sv.claimed_lo_at_rb.1);
    let claimed_hi_rb = ef_from_u64_pair(sv.claimed_hi_at_rb.0, sv.claimed_hi_at_rb.1);
    if limb_rb_term != EF::ONE + claimed_lo_rb + pow16 * claimed_hi_rb {
        return Err(err("verify.signed_verdict.limb_rb", "1 + lo + 2^16*hi disagrees with sumcheck B"));
    }
    dyn_queries.push((BA_DYN_MARGIN_ACC, r_a));
    dyn_expected.push(claimed_m_ra);
    dyn_queries.push((BA_DYN_MARGIN_LO, r_b.clone()));
    dyn_expected.push(claimed_lo_rb);
    dyn_queries.push((BA_DYN_MARGIN_HI, r_b));
    dyn_expected.push(claimed_hi_rb);

    if let Ranges::Legacy(b) = ranges {
        for (proof, idx) in b.signed_verdict_proof.legacy_margin_ranges.iter()
            .zip([BA_DYN_MARGIN_LO, BA_DYN_MARGIN_HI]) {
            let op = verify_logup_u16_range_bound(proof, idx, n_traj_vars, &bundle.whir_params, &mut challenger)?;
            dyn_queries.push((op.dyn_table_idx, op.point));
            dyn_expected.push(op.eval);
        }
    }

    // 8. Batch verify Phase 0 Static & Phase 1 Dynamic Johnson-bound WHIR openings!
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
                pgd_bank[r * k + c] = if c < 4 { 4096 } else { ((r * 3 + c * 5 + 17) % 256) as i16 };
            }
        }
        let mut h_swiglu = vec![0_i16; n_traj * d_ff];
        for r in 0..n_traj {
            for b in 0..d_ff {
                h_swiglu[r * d_ff + b] = ((((r * 13 + b * 7) % 101) as i16) - 50) * 4;
            }
        }
        let mut w_auth = vec![0_i16; d];
        for a in 0..d {
            w_auth[a] = if a % 2 == 0 { 120 } else { -40 };
        }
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
            schema_version: "pknt-bitagent-flow-fixture-v0.2".into(),
            flow_name: "launch_deposit".into(),
            bitagent_repo: "patrickdugan/BitAgent".into(),
            bitagent_pinned_commit: "91ebc93b37732a14447571c9fa1f2cd178539639".into(),
            bitagent_corpus_sha256: "00".repeat(32),
            model_id: "Qwen/Qwen3-0.6B-unit-test".into(),
            architecture: "Qwen3ForCausalLM".into(),
            is_looped: false,
            hook_layer: 24,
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
            fixture_digest: blake3_hex(b"synthetic-ba-v02"),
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

    fn rehash_card(bundle: &BitAgentFlowProofBundle, card: &BitAgentFlowClaimCard) -> BitAgentFlowClaimCard {
        let mut c = card.clone();
        c.proof_bundle_blake3 = blake3_hex(&postcard::to_allocvec(bundle).unwrap());
        c
    }

    #[test]
    fn bitagent_signed_allow_deny_proves_and_rejects_twelve_tamper_cases() {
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

        // Tamper 2: flip 1 DENY trajectory positive (rubber-stamp attack) -> prover fails closed!
        let mut bad_deny = fixture.clone();
        for a in 0..bad_deny.manifest.d {
            bad_deny.h_final[3 * bad_deny.manifest.d + a] *= -1;
        }
        assert!(prove_bitagent_flow(&bad_deny, &params).is_err());

        // Tamper 3: swap 1 public expected_sign in bundle + rehash card -> verifier fails closed!
        let mut bad_sign = bundle.clone();
        bad_sign.expected_signs[0] = -1;
        let mut c3 = rehash_card(&bad_sign, &card);
        c3.expected_signs_blake3 = signs_blake3(&bad_sign.expected_signs);
        assert!(verify_bitagent_flow(&bad_sign, &c3).is_err());

        // Tamper 4: mutate W_down breaking R1-Delta -> prover fails closed!
        let mut bad_w = fixture.clone();
        bad_w.w_down_fixed[0] = bad_w.w_down_fixed[0].wrapping_add(1);
        assert!(prove_bitagent_flow(&bad_w, &params).is_err());

        // Tamper 5: bypass forced_s_delta_zero + rehash card -> verifier fails closed!
        let mut bad_sd = bundle.clone();
        bad_sd.forced_s_delta_zero = false;
        assert!(verify_bitagent_flow(&bad_sd, &rehash_card(&bad_sd, &card)).is_err());

        // Tamper 6: flip 1 bit in dynamic WHIR STIR proof + rehash card -> verifier fails closed!
        let mut bad_whir = bundle.clone();
        bad_whir.dynamic_whir_proof.pcs_proof_bytes[0] ^= 0x01;
        assert!(verify_bitagent_flow(&bad_whir, &rehash_card(&bad_whir, &card)).is_err());

        // Tamper 7 (Hole 4): PGD row substitution attack (valid pgd_row_idx, mutate 1 pgd_row_values entry) -> fails verify.pgd_merkle!
        let mut bad_pgd = bundle.clone();
        bad_pgd.pgd_row_values[5] = 0;
        let err7 = verify_bitagent_flow(&bad_pgd, &rehash_card(&bad_pgd, &card)).unwrap_err();
        assert!(format!("{err7}").contains("verify.pgd_merkle"), "unexpected err7: {err7}");

        // Tamper 8 (Hole 2): Forged plaintext delta_activation_ratio_fp attack!
        // Perturb W_down & vpd_delta together (+dw / +(dw << s_v)) preserving exact R1-Delta identity
        // so true ||dz_delta_q|| / ||dz_s_q|| is large (> 500 fp), prove honestly with generous cap,
        // then tighten cap below true ratio while forging plaintext delta_activation_ratio_fp = 100!
        let mut high_delta_fix = fixture.clone();
        for a in 0..high_delta_fix.manifest.d {
            for b in 0..high_delta_fix.manifest.d_ff {
                let idx = a * high_delta_fix.manifest.d_ff + b;
                let cur_w = i16::from(high_delta_fix.w_down_fixed[idx]);
                let dw: i16 = if (a + b) % 2 == 0 { 12 } else { -12 };
                if (-127..=127).contains(&(cur_w + dw)) {
                    high_delta_fix.w_down_fixed[idx] = (cur_w + dw) as i8;
                    high_delta_fix.vpd_delta[idx] += i32::from(dw) << high_delta_fix.manifest.delta_scale_shift_s_v;
                }
            }
        }
        high_delta_fix.manifest.max_delta_frobenius_ratio_fp = 9999;
        high_delta_fix.manifest.max_delta_activation_ratio_fp = 9999;
        let (mut b8, c8_base) = prove_bitagent_flow(&high_delta_fix, &params).unwrap();
        assert!(
            b8.delta_activation_ratio_fp > 300,
            "test expects non-trivial delta ratio, got {}",
            b8.delta_activation_ratio_fp
        );
        b8.max_delta_activation_ratio_fp = b8.delta_activation_ratio_fp - 100;
        b8.delta_activation_ratio_fp = 100; // Forged plaintext well below cap!
        let mut c8 = rehash_card(&b8, &c8_base);
        c8.i2b_delta_activation_ratio_fp = 100;
        let err8 = verify_bitagent_flow(&b8, &c8).unwrap_err();
        assert!(format!("{err8}").contains("verify.i2b_delta_norm"), "unexpected err8: {err8}");

        // Tamper 9 (Hole 3): Forged plaintext orthogonality_error_fp attack!
        // Perturb all 8 diagonal entries of bridge_pk by +50 so each err_pk[i,i] = 6,556,100 < 2^23
        // and true Frobenius orth error is ~44 fp, prove with cap=200, then tighten cap=10 & forge plaintext orth=0!
        let mut bad_orth_fix = fixture.clone();
        for i in 0..bad_orth_fix.manifest.bridge_k {
            bad_orth_fix.bridge_pk[i * bad_orth_fix.manifest.d + i] = 65536 + 50;
            bad_orth_fix.bridge_ma[i * bad_orth_fix.manifest.d + i] = 65536 + 50;
        }
        bad_orth_fix.manifest.max_orthogonality_error_fp = 200;
        let (mut b9, c9_base) = prove_bitagent_flow(&bad_orth_fix, &params).unwrap();
        assert!(
            b9.r2_bridge_proof.orthogonality_error_fp >= 30,
            "expected non-trivial orth error, got {}",
            b9.r2_bridge_proof.orthogonality_error_fp
        );
        b9.max_orthogonality_error_fp = 10;
        b9.r2_bridge_proof.orthogonality_error_fp = 0; // Forged plaintext!
        let mut c9 = rehash_card(&b9, &c9_base);
        c9.r2_orthogonality_error_fp = 0;
        let err9 = verify_bitagent_flow(&b9, &c9).unwrap_err();
        assert!(format!("{err9}").contains("verify.r2_gram_orth"), "unexpected err9: {err9}");

        // Tamper 10 (Hole 3): Unlinked bridge_ma substitution attack (orthonormal P_k & R, wrong M_A)!
        let mut bad_ma_fix = fixture.clone();
        bad_ma_fix.bridge_ma[0] = 65536 + 1000; // Does not equal rescale(R @ P_k, 16)
        assert!(prove_bitagent_flow(&bad_ma_fix, &params).is_err());
        // Also corrupt claimed_ma_at_fusion_y directly in a valid bundle -> verifier fails verify.r2_ma_fusion!
        let mut b10 = bundle.clone();
        b10.bridge_bind_proof.claimed_ma_at_fusion_y.0 =
            b10.bridge_bind_proof.claimed_ma_at_fusion_y.0.wrapping_add(1);
        let err10 = verify_bitagent_flow(&b10, &rehash_card(&b10, &card)).unwrap_err();
        assert!(format!("{err10}").contains("verify.r2_ma_fusion"), "unexpected err10: {err10}");

        // Tamper 11 (Hole 2): Truncated-norm remainder / dz_delta_q cheat attack + LogUp range tamper!
        let mut b11 = bundle.clone();
        b11.phase1_norm_proof.claimed_dz_delta_q_at_rtd.0 =
            b11.phase1_norm_proof.claimed_dz_delta_q_at_rtd.0.wrapping_add(1);
        let err11 = verify_bitagent_flow(&b11, &rehash_card(&b11, &card)).unwrap_err();
        assert!(format!("{err11}").contains("verify.truncation"), "unexpected err11: {err11}");

        // Tamper 11b: Corrupt rem_delta Haböck LogUp range proof -> verifier fails closed!
        let mut b11b = bundle.clone();
        b11b.phase1_norm_proof.dynamic_ranges.fractions[3].sum.0 =
            b11b.phase1_norm_proof.dynamic_ranges.fractions[3].sum.0.wrapping_add(1);
        assert!(verify_bitagent_flow(&b11b, &rehash_card(&b11b, &card)).is_err());

        // Case 12. Exactly one upper limb changed to 1000. Plain u16 admits
        // this column, the offset query rejects it, and a substituted
        // commitment fails standalone verification even with a new card hash.
        let mut hi = Vec::new();
        let mut lo = Vec::new();
        for &value in &fixture.vpd_delta {
            let shifted = i64::from(value) + DELTA_RANGE_SHIFT;
            hi.push(goldilocks_from_i64(shifted >> 16));
            lo.push(goldilocks_from_i64(shifted & 65535));
        }
        let mut bad = bundle.clone();
        let domain = &bad.r1_delta_norm_proof.delta_limb_commit.domain_sep;
        hi[0] = F::from_u64(1000);
        let spec = static_spec(5, 6, 3);
        assert!(u16_multiplicities(&spec[3..4], &[&hi]).is_ok());
        assert!(u16_multiplicities(&spec[3..5], &[&hi, &hi]).is_err());
        bad.r1_delta_norm_proof.delta_limb_commit =
            commit_multilinear_tables(&[lo, hi], &params, domain).unwrap().0;
        assert!(verify_bitagent_flow(&bad, &rehash_card(&bad, &card)).is_err());
        let mut missing_cap = bundle.clone();
        missing_cap.r1_delta_norm_proof.static_ranges.fractions.remove(4);
        assert!(verify_bitagent_flow(&missing_cap, &rehash_card(&missing_cap, &card)).is_err());
        let mut wrong_shape = bundle.clone();
        wrong_shape.static_commit.table_vars[STATIC_MULT] -= 1;
        assert!(verify_bitagent_flow(&wrong_shape, &rehash_card(&wrong_shape, &card)).is_err());
        let mut encoded = postcard::to_allocvec(&bundle).unwrap();
        verify_bitagent_bytes(&encoded, &card).unwrap();
        encoded.push(0);
        assert!(verify_bitagent_bytes(&encoded, &card).is_err());
    }
}
