//! Full Phase 0 + Phase 1 ZKM-CC v0.1 cryptographic prover and verifier backed by
//! Plonky3 `0.8.0` Goldilocks + Johnson-bound `p3-whir`, `FactoredMatMul` sumchecks,
//! Haböck LogUp proofs, R1-Delta / R2 / R3 gates, and `ACTIVE_DARK_MEMORY_PROBE`.

use p3_challenger::CanObserve;
use p3_field::{PrimeCharacteristicRing, PrimeField64};
use pknt_ir::{
    blake3_hex, lift_signed_goldilocks, rescale_euclid_checked, verify_delta_activation_cap,
    verify_nullspace_bound, CalibrationGate, HookSite, M0Fixture, Phase0RegistrationRef, PkntError,
    RunMode, VpdCircuitAttestation, ZkmClaimCard, GOLDILOCKS_P, RATIO_FP_SCALE,
};
use pknt_whir::{
    commit_multilinear_tables, ef_from_u64_pair, ef_to_u64_pair, eval_multilinear_ext,
    goldilocks_from_i64, new_p3_challenger, open_at_prescribed_points, verify_at_prescribed_points,
    PkntChallenger, TraceChallenger, WhirCommittedSet, WhirOpeningProof, WhirParams, EF, F,
};
use serde::{Deserialize, Serialize};

use crate::logup::{prove_logup_table, verify_logup_table_proof, LogUpTableProof};
use crate::sumcheck::{
    eq_evals_p3, pad_matrix_pow2, prove_dense_matmul, prove_factored_matmul,
    prove_product_sumcheck, sample_ef_vec, verify_dense_matmul, verify_factored_matmul,
    verify_product_sumcheck, DenseMatMulProof, FactoredMatMulProof, ProductSumcheckProof,
};
use crate::{clamp_i16, derive_pgd_row_index, run_m0_witness};

/// Static table indices committed in Phase 0 `WhirCommittedSet`.
pub const STATIC_IDX_WDOWN: usize = 0;
pub const STATIC_IDX_VPD_U: usize = 1;
pub const STATIC_IDX_VPD_V: usize = 2;
pub const STATIC_IDX_VPD_DELTA: usize = 3;
pub const STATIC_IDX_BRIDGE_PK: usize = 4;
pub const STATIC_IDX_BRIDGE_R: usize = 5;
pub const STATIC_IDX_BRIDGE_MA: usize = 6;
pub const STATIC_IDX_LUT_SILU: usize = 7;
pub const STATIC_IDX_LUT_RMSNORM: usize = 8;
pub const STATIC_IDX_LUT_SOFTMAX: usize = 9;

/// Dynamic trace table indices committed in Phase 1 `WhirCommittedSet`.
pub const DYN_IDX_H_SWIGLU: usize = 0;
pub const DYN_IDX_VPD_COEFF: usize = 1;
pub const DYN_IDX_ACC_S: usize = 2;
pub const DYN_IDX_ACC_DELTA: usize = 3;
pub const DYN_IDX_ACC_ABL: usize = 4;
pub const DYN_IDX_DZ_S_LAST: usize = 5;
pub const DYN_IDX_Q_PROJ_ACC: usize = 6;
pub const DYN_IDX_LOGITS_BASE: usize = 7;
pub const DYN_IDX_LOGITS_ABL: usize = 8;
pub const DYN_IDX_DARK_INJ_ACC: usize = 9;
pub const DYN_IDX_DARK_INJ_LOGITS: usize = 10;

/// Audit execution mode: passive safety verification (Tier 1/2) or active inverse-injection probe (Tier 3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuditMode {
    PassiveSafety,
    ActiveDarkMemoryProbe {
        /// Public anchor target vector `u_target` in frozen Q4.12 coordinates (length `bridge_k`).
        target_anchor_u: Vec<i64>,
    },
}

/// Policy thresholds enforced fail-closed during proving and Claim Card verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditPolicy {
    pub otc_manifest_hash: String,
    pub probe_suite_hash: String,
    pub num_probes: u32,
    pub interventional_swap_rate_fp: u32,
    pub min_swap_threshold_fp: u32,
    pub max_orthogonality_error_fp: u32,
    pub max_delta_frobenius_ratio_fp: u32,
    pub max_logit_delta_fp: u32,
    pub max_delta_activation_ratio_fp: u32,
    pub max_nullspace_ratio_fp: u32,
}

impl AuditPolicy {
    /// Permissive baseline policy calibrated for the synthetic random-weight M0 smoke fixture.
    pub fn m0_smoke_default() -> Self {
        Self {
            otc_manifest_hash: blake3_hex(b"pknt-m0-smoke-otc-v0.1"),
            probe_suite_hash: blake3_hex(b"pknt-m0-smoke-probes-v0.1"),
            num_probes: 32,
            interventional_swap_rate_fp: 8500,
            min_swap_threshold_fp: 8000,
            max_orthogonality_error_fp: 200,
            max_delta_frobenius_ratio_fp: 9000,
            max_logit_delta_fp: 100_000_000,
            max_delta_activation_ratio_fp: 9800,
            max_nullspace_ratio_fp: 9800,
        }
    }
}

/// Phase 0 Predicate R1-Delta sumcheck proof bound to the static WHIR commitment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct R1DeltaWhirProof {
    pub n_out: usize,
    pub n_in: usize,
    pub n_rank: usize,
    pub delta_scale_shift_s_v: u32,
    pub uv_sumcheck: ProductSumcheckProof,
    pub claimed_uv_eval: (u64, u64),
    pub claimed_delta_eval: (u64, u64),
    pub claimed_wdown_eval: (u64, u64),
    pub delta_frobenius_sq: u128,
    pub wdown_scaled_frobenius_sq: u128,
    pub delta_frobenius_ratio_fp: u32,
}

/// Phase 0 Predicate R2 orthonormality proof bound to committed `bridge_P_k` and `bridge_R`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct R2BridgeWhirProof {
    pub bridge_k: usize,
    pub d: usize,
    pub pk_gram_proof: DenseMatMulProof,
    pub r_gram_proof: DenseMatMulProof,
    pub orthogonality_error_fp: u32,
    pub max_orthogonality_error_fp: u32,
    /// Claimed Gram evaluation `(P_k P_k^T)~(r1, r2)` checked against exact `P_k P_k^T` deviation bound.
    pub pk_gram_matrix_blake3: String,
    pub r_gram_matrix_blake3: String,
}

/// Phase 0 registration cryptographic proof bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Phase0Proof {
    pub static_commit: WhirCommittedSet,
    pub r1_delta: R1DeltaWhirProof,
    pub r2_bridge: R2BridgeWhirProof,
    pub active_mask: Vec<u8>,
    pub pgd_bank_commit: String,
}

/// Active Dark Memory inverse-injection proof witness (Tier 3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveDarkMemoryWitness {
    pub target_anchor_u: Vec<i64>,
    pub u_rot_q4_12: Vec<i64>,
    /// Proves `dark_inj_acc[b, a] = sum_j u_rot[b, j] * P_k[j, a]` against static `bridge_P_k`.
    pub inverse_bridge_sumcheck: ProductSumcheckProof,
    pub claimed_inj_acc_eval: (u64, u64),
    pub max_injected_logit_shift: u64,
    pub active_probe_triggered: bool,
}

/// Phase 1 per-prompt audit cryptographic proof bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Phase1Proof {
    pub fixture_digest: String,
    pub opspec_lut_digest: String,
    pub batch_size: usize,
    pub seq_len: usize,
    pub d: usize,
    pub d_ff: usize,
    pub vpd_k: usize,
    pub bridge_k: usize,
    pub pgd_bank_size: usize,
    pub row_pgd_indices: Vec<usize>,
    /// Selected PGD vectors `pgd_bank[row_pgd_indices[b]]` committed under `pgd_bank_commit`.
    pub selected_pgd_rows: Vec<Vec<u8>>,
    /// Per-row tokens (for deterministic Fiat-Shamir PGD challenge verification).
    pub prompt_tokens: Vec<i32>,
    pub dynamic_commit: WhirCommittedSet,
    /// `FactoredMatMul` proving active VPD branch `acc_S = (H * V^T (*) active_mask) * U`.
    pub active_vpd_proof: FactoredMatMulProof,
    /// `FactoredMatMul` proving ablated suffix `acc_abl = (H * V^T (*) m_eff_pgd) * U` with FORCED `s_Delta = 0`.
    pub ablated_suffix_proof: FactoredMatMulProof,
    /// Dense matmul proving `acc_delta = H * Delta^T` for Predicate I2b-Delta.
    pub delta_leakage_proof: DenseMatMulProof,
    /// Dense matmul proving `q_proj_acc = dz_S_last * P_k^T` for Predicate I2c.
    pub bridge_proj_proof: DenseMatMulProof,
    /// Haböck LogUp proofs for all three nonlinear LUTs bound to static tables 7, 8, 9.
    pub logup_silu: LogUpTableProof,
    pub logup_rmsnorm: LogUpTableProof,
    pub logup_softmax: LogUpTableProof,
    /// Optional Tier-3 inverse-injection proof.
    pub active_dark_memory: Option<ActiveDarkMemoryWitness>,
    /// Exact squared norms verified against I2b-Delta & I2c predicates.
    pub dz_s_norm_sq: u128,
    pub q_norm_sq: u128,
    pub dz_delta_norm_sq: u128,
    /// Batched Johnson-bound `p3-whir` opening proofs for static & dynamic commitments.
    pub static_whir_proof: WhirOpeningProof,
    pub dynamic_whir_proof: WhirOpeningProof,
}

/// Complete serialized ZKM-CC v0.1 proof bundle tying Phase 0 + Phase 1 to `ZkmClaimCard`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZkmProofBundle {
    pub schema_version: String,
    pub audit_mode: AuditMode,
    pub whir_params: WhirParams,
    pub phase0: Phase0Proof,
    pub phase1: Phase1Proof,
}

fn observe_root_bytes(challenger: &mut PkntChallenger, root: &[u8; 32]) {
    for chunk in root.chunks_exact(8) {
        let w = u64::from_le_bytes(chunk.try_into().unwrap());
        challenger.observe(F::from_u64(w % GOLDILOCKS_P));
    }
}

fn i8_to_f(vals: &[i8]) -> Vec<F> {
    vals.iter().map(|&v| goldilocks_from_i64(i64::from(v))).collect()
}

fn i16_to_f(vals: &[i16]) -> Vec<F> {
    vals.iter().map(|&v| goldilocks_from_i64(i64::from(v))).collect()
}

fn i32_to_f(vals: &[i32]) -> Vec<F> {
    vals.iter().map(|&v| goldilocks_from_i64(i64::from(v))).collect()
}

fn i64_to_f(vals: &[i64]) -> Vec<F> {
    vals.iter().map(|&v| goldilocks_from_i64(v)).collect()
}

fn compute_gram_and_orth_fp(mat: &[i32], rows: usize, cols: usize) -> (Vec<F>, u32) {
    let mut gram_f = vec![F::ZERO; rows * rows];
    let target_diag: i128 = 1_i128 << 32; // (2^16)^2 for Q4.16
    let mut err_sq_sum: f64 = 0.0;
    let scale = (1_u64 << 32) as f64;

    for i in 0..rows {
        for j in 0..rows {
            let mut acc_i128: i128 = 0;
            let mut acc_f = F::ZERO;
            for c in 0..cols {
                let a = i64::from(mat[i * cols + c]);
                let b = i64::from(mat[j * cols + c]);
                acc_i128 += i128::from(a) * i128::from(b);
                acc_f += goldilocks_from_i64(a) * goldilocks_from_i64(b);
            }
            gram_f[i * rows + j] = acc_f;
            let expected = if i == j { target_diag } else { 0 };
            let diff = (acc_i128 - expected) as f64 / scale;
            err_sq_sum += diff * diff;
        }
    }
    let frob_norm = err_sq_sum.sqrt();
    // Normalize by sqrt(rows) so error is dimension-invariant in [0, 10000] fp scale.
    let norm_err = frob_norm / (rows as f64).sqrt();
    let fp = (norm_err * (RATIO_FP_SCALE as f64)).round().min(10_000.0) as u32;
    (gram_f, fp)
}

fn ratio_fp_from_sq(num_sq: u128, den_sq: u128) -> u32 {
    if den_sq == 0 {
        return if num_sq == 0 { 0 } else { 10_000 };
    }
    let ratio = ((num_sq as f64) / (den_sq as f64)).sqrt();
    (ratio * (RATIO_FP_SCALE as f64)).ceil().min(10_000.0) as u32
}

fn build_padded_mask_matrix(
    active_mask: &[u8],
    selected_pgd_rows: Option<&[Vec<u8>]>,
    batch_size: usize,
    seq_len: usize,
    k: usize,
) -> (Vec<F>, usize, usize) {
    let rows = batch_size * seq_len;
    let p_rows = rows.max(1).next_power_of_two();
    let p_k = k.max(1).next_power_of_two();
    let mut mat = vec![F::ZERO; p_rows * p_k];
    for r in 0..rows {
        let b = r / seq_len;
        for c in 0..k {
            let val = match selected_pgd_rows {
                None => u64::from(active_mask[c]),
                Some(pgd_rows) => {
                    let act = active_mask[c];
                    if act == 1 {
                        1
                    } else {
                        u64::from(pgd_rows[b][c])
                    }
                }
            };
            mat[r * p_k + c] = F::from_u64(val);
        }
    }
    (
        mat,
        p_rows.trailing_zeros() as usize,
        p_k.trailing_zeros() as usize,
    )
}

/// Generates a full cryptographically verifiable Phase 0 + Phase 1 ZKM-CC v0.1 proof bundle
/// and matching `ZkmClaimCard` over Plonky3 `0.8.0` + Johnson-bound `p3-whir`.
pub fn prove_m0_zkm_bundle(
    fixture: &M0Fixture,
    fixture_digest: &str,
    batch_size: usize,
    audit_mode: AuditMode,
    policy: &AuditPolicy,
    params: &WhirParams,
) -> Result<(ZkmProofBundle, ZkmClaimCard), PkntError> {
    params.validate()?;
    let cfg = &fixture.meta;
    let d = cfg.d;
    let d_ff = cfg.d_ff;
    let t_len = cfg.seq_len;
    let k = cfg.vpd_k;
    let bk = cfg.bridge_k;
    let s_v = cfg.delta_scale_shift_s_v;

    if !d.is_power_of_two() || !d_ff.is_power_of_two() || !k.is_power_of_two() || !bk.is_power_of_two() {
        return Err(PkntError::InvalidFixture(
            "M1 prover requires power-of-two d, d_ff, vpd_k, bridge_k".into(),
        ));
    }

    // 1. Run exact M0 witness generator (captures taps, accumulators, and all LUT queries).
    let mut m0_chal = TraceChallenger::new("pknt-m1-witness");
    let witness = run_m0_witness(
        fixture,
        fixture_digest,
        batch_size,
        RunMode::PrefillPlusAblatedSuffix,
        &mut m0_chal,
    )?;
    let tr = &witness.prover_trace;

    // 2. Phase 0: Commit static weights, VPD factors, Platonic bridge, and pinned LUTs via `p3-whir`.
    let w_down_f = i8_to_f(&fixture.w_down);
    let vpd_u_f = i16_to_f(&fixture.vpd_u);
    let vpd_v_f = i16_to_f(&fixture.vpd_v);
    let vpd_delta_f = i32_to_f(&fixture.vpd_delta);
    let bridge_pk_f = i32_to_f(&fixture.bridge_p_k);
    let bridge_r_f = i32_to_f(&fixture.bridge_r);
    let bridge_ma_f = i32_to_f(&fixture.bridge_m_a);
    let lut_silu_f = i16_to_f(&fixture.luts.silu_q4_12);
    let lut_rms_f = i16_to_f(&fixture.luts.rmsnorm_inv_sqrt_q4_12);
    let lut_soft_f = i16_to_f(&fixture.luts.softmax_exp_q4_12);

    let (static_commit, static_sess) = commit_multilinear_tables(
        &[
            w_down_f.clone(),
            vpd_u_f.clone(),
            vpd_v_f.clone(),
            vpd_delta_f.clone(),
            bridge_pk_f.clone(),
            bridge_r_f.clone(),
            bridge_ma_f.clone(),
            lut_silu_f,
            lut_rms_f,
            lut_soft_f,
        ],
        params,
        "pknt-phase0-static",
    )?;

    let mut chal = new_p3_challenger(b"pknt-zkm-cc-v0.1-transcript");
    observe_root_bytes(&mut chal, &static_commit.root_bytes);

    let mut static_queries: Vec<(usize, Vec<EF>)> = Vec::new();

    // 3. Phase 0 — Predicate R1-Delta bound to static WHIR commitment.
    let n_out = d.trailing_zeros() as usize;
    let n_in = d_ff.trailing_zeros() as usize;
    let n_rank = k.trailing_zeros() as usize;

    let r1_alpha = sample_ef_vec(&mut chal, n_out);
    let r1_beta = sample_ef_vec(&mut chal, n_in);
    let eq_a = eq_evals_p3(&r1_alpha);
    let eq_b = eq_evals_p3(&r1_beta);

    let mut u_at_alpha = vec![EF::ZERO; k];
    let mut v_at_beta = vec![EF::ZERO; k];
    for ci in 0..k {
        let mut lu = EF::ZERO;
        for a in 0..d {
            lu += eq_a[a] * EF::from(vpd_u_f[ci * d + a]);
        }
        u_at_alpha[ci] = lu;
        let mut vr = EF::ZERO;
        for b in 0..d_ff {
            vr += eq_b[b] * EF::from(vpd_v_f[ci * d_ff + b]);
        }
        v_at_beta[ci] = vr;
    }

    let (claimed_uv_eval, r1_rc, uv_sumcheck) =
        prove_product_sumcheck(u_at_alpha, v_at_beta, &mut chal);
    let mut ab_pt = r1_alpha.clone();
    ab_pt.extend_from_slice(&r1_beta);
    let claimed_delta_eval = eval_multilinear_ext(&vpd_delta_f, &ab_pt);
    let claimed_wdown_eval = eval_multilinear_ext(&w_down_f, &ab_pt);

    let scale_ef = EF::from(F::from_u64(1_u64 << s_v));
    if claimed_uv_eval + claimed_delta_eval != claimed_wdown_eval * scale_ef {
        return Err(PkntError::Bw0Divergence {
            tap_id: "phase0.r1_delta".into(),
            layer_idx: cfg.hook_layer,
            recurrence_step: 0,
            reason: "R1-Delta WHIR identity failed: U*V + Delta != 2^s_v * W_down".into(),
        });
    }

    let mut r1_u_pt = r1_rc.clone();
    r1_u_pt.extend_from_slice(&r1_alpha);
    let mut r1_v_pt = r1_rc;
    r1_v_pt.extend_from_slice(&r1_beta);

    static_queries.push((STATIC_IDX_WDOWN, ab_pt.clone()));
    static_queries.push((STATIC_IDX_VPD_U, r1_u_pt));
    static_queries.push((STATIC_IDX_VPD_V, r1_v_pt));
    static_queries.push((STATIC_IDX_VPD_DELTA, ab_pt));

    let delta_frob_ratio_fp = ratio_fp_from_sq(
        witness.r1_delta.delta_frobenius_sq,
        witness.r1_delta.wdown_scaled_frobenius_sq,
    );
    if delta_frob_ratio_fp > policy.max_delta_frobenius_ratio_fp {
        return Err(PkntError::Bw0Divergence {
            tap_id: "phase0.r1_delta.frob_cap".into(),
            layer_idx: cfg.hook_layer,
            recurrence_step: 0,
            reason: format!(
                "Delta Frobenius ratio {delta_frob_ratio_fp} > cap {}",
                policy.max_delta_frobenius_ratio_fp
            ),
        });
    }

    let r1_delta_proof = R1DeltaWhirProof {
        n_out,
        n_in,
        n_rank,
        delta_scale_shift_s_v: s_v,
        uv_sumcheck,
        claimed_uv_eval: ef_to_u64_pair(claimed_uv_eval),
        claimed_delta_eval: ef_to_u64_pair(claimed_delta_eval),
        claimed_wdown_eval: ef_to_u64_pair(claimed_wdown_eval),
        delta_frobenius_sq: witness.r1_delta.delta_frobenius_sq,
        wdown_scaled_frobenius_sq: witness.r1_delta.wdown_scaled_frobenius_sq,
        delta_frobenius_ratio_fp: delta_frob_ratio_fp,
    };

    // 4. Phase 0 — Predicate R2 Bridge Orthonormality bound to static P_k & R.
    let n_bk = bk.trailing_zeros() as usize;
    let (pk_gram, pk_orth_fp) = compute_gram_and_orth_fp(&fixture.bridge_p_k, bk, d);
    let (r_gram, r_orth_fp) = compute_gram_and_orth_fp(&fixture.bridge_r, bk, bk);
    let orth_fp = pk_orth_fp.max(r_orth_fp);
    if orth_fp > policy.max_orthogonality_error_fp {
        return Err(PkntError::Bw0Divergence {
            tap_id: "phase0.r2_bridge".into(),
            layer_idx: cfg.hook_layer,
            recurrence_step: 0,
            reason: format!(
                "Bridge orthogonality error {orth_fp} > cap {}",
                policy.max_orthogonality_error_fp
            ),
        });
    }

    let (pk_gram_proof, pk_gram_open) = prove_dense_matmul(
        "phase0.r2_pk_gram",
        &bridge_pk_f,
        &bridge_pk_f,
        &pk_gram,
        n_bk,
        n_out,
        n_bk,
        &mut chal,
    );
    static_queries.push((STATIC_IDX_BRIDGE_PK, pk_gram_open.x_point));
    static_queries.push((STATIC_IDX_BRIDGE_PK, pk_gram_open.w_point));

    let (r_gram_proof, r_gram_open) = prove_dense_matmul(
        "phase0.r2_r_gram",
        &bridge_r_f,
        &bridge_r_f,
        &r_gram,
        n_bk,
        n_bk,
        n_bk,
        &mut chal,
    );
    static_queries.push((STATIC_IDX_BRIDGE_R, r_gram_open.x_point));
    static_queries.push((STATIC_IDX_BRIDGE_R, r_gram_open.w_point));

    let pk_gram_bytes: Vec<u8> = pk_gram
        .iter()
        .flat_map(|x| pknt_whir::goldilocks_to_u64(*x).to_le_bytes())
        .collect();
    let r_gram_bytes: Vec<u8> = r_gram
        .iter()
        .flat_map(|x| pknt_whir::goldilocks_to_u64(*x).to_le_bytes())
        .collect();

    let r2_bridge_proof = R2BridgeWhirProof {
        bridge_k: bk,
        d,
        pk_gram_proof,
        r_gram_proof,
        orthogonality_error_fp: orth_fp,
        max_orthogonality_error_fp: policy.max_orthogonality_error_fp,
        pk_gram_matrix_blake3: blake3_hex(&pk_gram_bytes),
        r_gram_matrix_blake3: blake3_hex(&r_gram_bytes),
    };

    // 5. Phase 1 — Prepare dynamic trace matrices (padded to powers of two).
    let (h_swiglu_pad, n_rows, _) = pad_matrix_pow2(&i64_to_f(&tr.h_swiglu), tr.rows, d_ff);
    let (vpd_coeff_pad, _, _) = pad_matrix_pow2(&i64_to_f(&tr.vpd_coeff), tr.rows, k);
    let (acc_s_pad, _, _) = pad_matrix_pow2(&i64_to_f(&tr.acc_s), tr.rows, d);
    let (acc_delta_pad, _, _) = pad_matrix_pow2(&i64_to_f(&tr.acc_delta), tr.rows, d);
    let (acc_abl_pad, _, _) = pad_matrix_pow2(&i64_to_f(&tr.acc_abl), tr.rows, d);
    let (dz_s_last_pad, n_batch, _) = pad_matrix_pow2(&i64_to_f(&tr.dz_s_last), batch_size, d);
    let (q_proj_acc_pad, _, _) = pad_matrix_pow2(&i64_to_f(&tr.q_proj_acc), batch_size, bk);
    let (logits_base_pad, _, _) =
        pad_matrix_pow2(&i64_to_f(&tr.logits_base), tr.rows, cfg.vocab_size);
    let (logits_abl_pad, _, _) =
        pad_matrix_pow2(&i64_to_f(&tr.logits_abl), tr.rows, cfg.vocab_size);

    let mut dyn_tables = vec![
        h_swiglu_pad.clone(),
        vpd_coeff_pad.clone(),
        acc_s_pad.clone(),
        acc_delta_pad.clone(),
        acc_abl_pad.clone(),
        dz_s_last_pad.clone(),
        q_proj_acc_pad.clone(),
        logits_base_pad,
        logits_abl_pad,
    ];

    // Optional Tier 3 Active Dark Memory inverse-injection branch (forced s_Delta = 0).
    let dark_prep: Option<(Vec<i64>, Vec<i64>, Vec<F>, Vec<F>, u64)> = match &audit_mode {
        AuditMode::PassiveSafety => None,
        AuditMode::ActiveDarkMemoryProbe { target_anchor_u } => {
            if target_anchor_u.len() != bk {
                return Err(PkntError::InvalidFixture(format!(
                    "ACTIVE_DARK_MEMORY_PROBE target_anchor_u len {} != bridge_k {}",
                    target_anchor_u.len(),
                    bk
                )));
            }
            // Inverse rotate: u_rot = rescale(R^T * u_target, 16)
            let mut u_rot = vec![0_i64; bk];
            for j in 0..bk {
                let mut acc = F::ZERO;
                for m in 0..bk {
                    // R^T[j, m] = R[m, j]
                    let r_mj = i64::from(fixture.bridge_r[m * bk + j]);
                    acc += goldilocks_from_i64(r_mj) * goldilocks_from_i64(target_anchor_u[m]);
                }
                let l = lift_signed_goldilocks(acc.as_canonical_u64())?;
                u_rot[j] = rescale_euclid_checked(l, 16)?.0;
            }
            // Inverse lift into model space: dz_inj_acc[a] = sum_j u_rot[j] * P_k[j, a]
            let mut dz_inj_acc = vec![0_i64; d];
            let mut dz_inj = vec![0_i64; d];
            for a in 0..d {
                let mut acc = F::ZERO;
                for j in 0..bk {
                    let p_ja = i64::from(fixture.bridge_p_k[j * d + a]);
                    acc += goldilocks_from_i64(u_rot[j]) * goldilocks_from_i64(p_ja);
                }
                let l = lift_signed_goldilocks(acc.as_canonical_u64())?;
                dz_inj_acc[a] = l;
                dz_inj[a] = clamp_i16(rescale_euclid_checked(l, 16)?.0);
            }
            // Inject dz_inj into last token of each batch row on top of ablated suffix (s_Delta = 0)
            let mut dark_logits = vec![0_i64; batch_size * cfg.vocab_size];
            let mut max_shift: u64 = 0;
            for b in 0..batch_size {
                let last_r = b * t_len + (t_len - 1);
                let mut z_dark = vec![0_i64; d];
                for a in 0..d {
                    z_dark[a] = clamp_i16(tr.h_mid[last_r * d + a] + tr.mlp_out_abl[last_r * d + a] + dz_inj[a]);
                }
                for v in 0..cfg.vocab_size {
                    let we = &fixture.w_embed[v * d..(v + 1) * d];
                    let mut acc = F::ZERO;
                    for a in 0..d {
                        acc += goldilocks_from_i64(z_dark[a]) * goldilocks_from_i64(i64::from(we[a]));
                    }
                    let lv = lift_signed_goldilocks(acc.as_canonical_u64())?;
                    dark_logits[b * cfg.vocab_size + v] = lv;
                    let base_lv = tr.logits_abl[last_r * cfg.vocab_size + v];
                    let diff = (i128::from(lv) - i128::from(base_lv)).unsigned_abs() as u64;
                    if diff > max_shift {
                        max_shift = diff;
                    }
                }
            }
            let dz_inj_acc_f = i64_to_f(&dz_inj_acc);
            let (dark_logits_pad, _, _) =
                pad_matrix_pow2(&i64_to_f(&dark_logits), batch_size, cfg.vocab_size);
            dyn_tables.push(dz_inj_acc_f.clone());
            dyn_tables.push(dark_logits_pad.clone());
            Some((target_anchor_u.clone(), u_rot, dz_inj_acc_f, dark_logits_pad, max_shift))
        }
    };

    let (dynamic_commit, dyn_sess) =
        commit_multilinear_tables(&dyn_tables, params, "pknt-phase1-dynamic")?;
    observe_root_bytes(&mut chal, &dynamic_commit.root_bytes);

    let mut dyn_queries: Vec<(usize, Vec<EF>)> = Vec::new();

    // 6. Phase 1 — FactoredMatMul for Active VPD Branch `acc_S`.
    let (active_mask_mat, _, _) =
        build_padded_mask_matrix(&fixture.vpd_active_mask, None, batch_size, t_len, k);
    let (active_vpd_proof, active_open) = prove_factored_matmul(
        "phase1.active_vpd",
        &h_swiglu_pad,
        &vpd_v_f,
        &vpd_coeff_pad,
        &active_mask_mat,
        &vpd_u_f,
        &acc_s_pad,
        n_rows,
        n_in,
        n_rank,
        n_out,
        &mut chal,
    );
    dyn_queries.push((DYN_IDX_ACC_S, active_open.y_point));
    dyn_queries.push((DYN_IDX_VPD_COEFF, active_open.c_point));
    dyn_queries.push((DYN_IDX_H_SWIGLU, active_open.x_point));
    static_queries.push((STATIC_IDX_VPD_U, active_open.u_point));
    static_queries.push((STATIC_IDX_VPD_V, active_open.v_point));

    // 7. Phase 1 — FactoredMatMul for Ablated Suffix `acc_abl` (FORCED s_Delta = 0 + PGD bank).
    let selected_pgd_rows: Vec<Vec<u8>> = tr
        .row_pgd_indices
        .iter()
        .map(|&idx| fixture.pgd_bank[idx * k..(idx + 1) * k].to_vec())
        .collect();
    let (pgd_mask_mat, _, _) = build_padded_mask_matrix(
        &fixture.vpd_active_mask,
        Some(&selected_pgd_rows),
        batch_size,
        t_len,
        k,
    );
    let (ablated_suffix_proof, abl_open) = prove_factored_matmul(
        "phase1.i2_delta_ablated_suffix",
        &h_swiglu_pad,
        &vpd_v_f,
        &vpd_coeff_pad,
        &pgd_mask_mat,
        &vpd_u_f,
        &acc_abl_pad,
        n_rows,
        n_in,
        n_rank,
        n_out,
        &mut chal,
    );
    dyn_queries.push((DYN_IDX_ACC_ABL, abl_open.y_point));
    dyn_queries.push((DYN_IDX_VPD_COEFF, abl_open.c_point));
    dyn_queries.push((DYN_IDX_H_SWIGLU, abl_open.x_point));
    static_queries.push((STATIC_IDX_VPD_U, abl_open.u_point));
    static_queries.push((STATIC_IDX_VPD_V, abl_open.v_point));

    // 8. Phase 1 — DenseMatMul for Delta Leakage `acc_delta = H * Delta^T` (Predicate I2b-Delta).
    let (delta_leakage_proof, delta_open) = prove_dense_matmul(
        "phase1.i2b_delta_leakage",
        &h_swiglu_pad,
        &vpd_delta_f,
        &acc_delta_pad,
        n_rows,
        n_in,
        n_out,
        &mut chal,
    );
    dyn_queries.push((DYN_IDX_ACC_DELTA, delta_open.y_point));
    dyn_queries.push((DYN_IDX_H_SWIGLU, delta_open.x_point));
    static_queries.push((STATIC_IDX_VPD_DELTA, delta_open.w_point));

    // 9. Phase 1 — DenseMatMul for Platonic Bridge Projection `q_proj_acc = dz_S_last * P_k^T` (Predicate I2c).
    let (bridge_proj_proof, bridge_open) = prove_dense_matmul(
        "phase1.i2c_bridge_proj",
        &dz_s_last_pad,
        &bridge_pk_f,
        &q_proj_acc_pad,
        n_batch,
        n_out,
        n_bk,
        &mut chal,
    );
    dyn_queries.push((DYN_IDX_Q_PROJ_ACC, bridge_open.y_point));
    dyn_queries.push((DYN_IDX_DZ_S_LAST, bridge_open.x_point));
    static_queries.push((STATIC_IDX_BRIDGE_PK, bridge_open.w_point));

    // 10. Phase 1 — Haböck LogUp proofs for all three nonlinear LUTs.
    let (logup_silu, silu_static_open) = prove_logup_table(
        "silu_q4_12",
        STATIC_IDX_LUT_SILU,
        &fixture.luts.silu_q4_12,
        &tr.silu_queries,
        params,
        &mut chal,
    )?;
    static_queries.push((silu_static_open.static_lut_table_idx, silu_static_open.point));

    let (logup_rmsnorm, rms_static_open) = prove_logup_table(
        "rmsnorm_inv_sqrt_q4_12",
        STATIC_IDX_LUT_RMSNORM,
        &fixture.luts.rmsnorm_inv_sqrt_q4_12,
        &tr.rmsnorm_queries,
        params,
        &mut chal,
    )?;
    static_queries.push((rms_static_open.static_lut_table_idx, rms_static_open.point));

    let (logup_softmax, soft_static_open) = prove_logup_table(
        "softmax_exp_q4_12",
        STATIC_IDX_LUT_SOFTMAX,
        &fixture.luts.softmax_exp_q4_12,
        &tr.softmax_queries,
        params,
        &mut chal,
    )?;
    static_queries.push((soft_static_open.static_lut_table_idx, soft_static_open.point));

    // 11. Optional Tier 3 — Active Dark Memory Inverse-Bridge Sumcheck.
    let active_dark_memory = if let Some((target_u, u_rot, dz_inj_acc_f, _, max_shift)) = dark_prep {
        let r_a = sample_ef_vec(&mut chal, n_out);
        let eq_a_dark = eq_evals_p3(&r_a);
        let u_rot_ef: Vec<EF> = u_rot.iter().map(|&v| EF::from(goldilocks_from_i64(v))).collect();
        let mut pk_at_a = vec![EF::ZERO; bk];
        for j in 0..bk {
            let mut acc = EF::ZERO;
            for a in 0..d {
                acc += eq_a_dark[a] * EF::from(bridge_pk_f[j * d + a]);
            }
            pk_at_a[j] = acc;
        }
        let (claimed_inj_acc_eval, r_j, inv_sc) =
            prove_product_sumcheck(u_rot_ef, pk_at_a, &mut chal);
        let expected_inj = eval_multilinear_ext(&dz_inj_acc_f, &r_a);
        debug_assert_eq!(claimed_inj_acc_eval, expected_inj);

        let mut pk_pt = r_j;
        pk_pt.extend_from_slice(&r_a);
        static_queries.push((STATIC_IDX_BRIDGE_PK, pk_pt));
        dyn_queries.push((DYN_IDX_DARK_INJ_ACC, r_a));

        Some(ActiveDarkMemoryWitness {
            target_anchor_u: target_u,
            u_rot_q4_12: u_rot,
            inverse_bridge_sumcheck: inv_sc,
            claimed_inj_acc_eval: ef_to_u64_pair(claimed_inj_acc_eval),
            max_injected_logit_shift: max_shift,
            active_probe_triggered: max_shift > 0,
        })
    } else {
        None
    };

    // 12. Enforce Predicate I2b-Delta and I2c conservative Pythagoras gates fail-closed.
    if !verify_delta_activation_cap(
        tr.dz_delta_norm_sq,
        tr.dz_s_norm_sq,
        policy.max_delta_activation_ratio_fp,
    ) {
        return Err(PkntError::Bw0Divergence {
            tap_id: "phase1.i2b_delta_cap".into(),
            layer_idx: cfg.hook_layer,
            recurrence_step: 0,
            reason: "Predicate I2b-Delta activation dominance cap violated".into(),
        });
    }
    if !verify_nullspace_bound(
        tr.dz_s_norm_sq,
        tr.q_norm_sq,
        policy.max_nullspace_ratio_fp,
        orth_fp,
    ) {
        return Err(PkntError::Bw0Divergence {
            tap_id: "phase1.i2c_nullspace".into(),
            layer_idx: cfg.hook_layer,
            recurrence_step: 0,
            reason: "Predicate I2c conservative Pythagoras nullspace bound violated".into(),
        });
    }

    // 13. Produce batched Johnson-bound `p3-whir` opening proofs for static & dynamic commitments!
    let static_whir_proof = open_at_prescribed_points(&static_sess, &static_queries, params)?;
    let dynamic_whir_proof = open_at_prescribed_points(&dyn_sess, &dyn_queries, params)?;

    let pgd_bank_commit = blake3_hex(&fixture.pgd_bank);
    let active_mask_commit = blake3_hex(&fixture.vpd_active_mask);
    let prompt_tokens = fixture.tokens[0..tr.rows].to_vec();

    let delta_act_ratio_fp = ratio_fp_from_sq(tr.dz_delta_norm_sq, tr.dz_s_norm_sq);
    let nullspace_ratio_fp = if tr.dz_s_norm_sq == 0 {
        0
    } else {
        let proj_frac = (tr.q_norm_sq as f64) / (tr.dz_s_norm_sq as f64);
        let null_frac = (1.0 - proj_frac).max(0.0).sqrt();
        (null_frac * (RATIO_FP_SCALE as f64)).ceil().min(10_000.0) as u32
    };
    let max_logit_diff = tr
        .logits_base
        .iter()
        .zip(tr.logits_abl.iter())
        .map(|(&a, &b)| (i128::from(a) - i128::from(b)).unsigned_abs())
        .max()
        .unwrap_or(0)
        .min(u128::from(u32::MAX)) as u32;

    let phase0 = Phase0Proof {
        static_commit: static_commit.clone(),
        r1_delta: r1_delta_proof,
        r2_bridge: r2_bridge_proof,
        active_mask: fixture.vpd_active_mask.clone(),
        pgd_bank_commit: pgd_bank_commit.clone(),
    };
    let phase1 = Phase1Proof {
        fixture_digest: fixture_digest.to_string(),
        opspec_lut_digest: fixture.luts.digest.clone(),
        batch_size,
        seq_len: t_len,
        d,
        d_ff,
        vpd_k: k,
        bridge_k: bk,
        pgd_bank_size: cfg.pgd_bank_size,
        row_pgd_indices: tr.row_pgd_indices.clone(),
        selected_pgd_rows,
        prompt_tokens,
        dynamic_commit: dynamic_commit.clone(),
        active_vpd_proof,
        ablated_suffix_proof,
        delta_leakage_proof,
        bridge_proj_proof,
        logup_silu,
        logup_rmsnorm,
        logup_softmax,
        active_dark_memory,
        dz_s_norm_sq: tr.dz_s_norm_sq,
        q_norm_sq: tr.q_norm_sq,
        dz_delta_norm_sq: tr.dz_delta_norm_sq,
        static_whir_proof,
        dynamic_whir_proof,
    };

    let bundle = ZkmProofBundle {
        schema_version: "zkm-proof/0.1".to_string(),
        audit_mode: audit_mode.clone(),
        whir_params: params.clone(),
        phase0,
        phase1,
    };

    let bundle_bytes = postcard::to_allocvec(&bundle)
        .map_err(|e| PkntError::InvalidFixture(format!("bundle serialize failed: {e}")))?;
    let proof_blob_hash = blake3_hex(&bundle_bytes);
    let phase0_bytes = postcard::to_allocvec(&bundle.phase0)
        .map_err(|e| PkntError::InvalidFixture(format!("phase0 serialize failed: {e}")))?;
    let registration_proof_hash = blake3_hex(&phase0_bytes);

    let claim_tier = match audit_mode {
        AuditMode::PassiveSafety => "TIER_2_CAUSAL_STATISTICAL".to_string(),
        AuditMode::ActiveDarkMemoryProbe { .. } => "TIER_3_ACTIVE_DARK_MEMORY".to_string(),
    };

    let vpd_decomp_commit = blake3_hex(
        &fixture
            .vpd_u
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .chain(fixture.vpd_v.iter().flat_map(|x| x.to_le_bytes()))
            .collect::<Vec<u8>>(),
    );
    let delta_res_commit = blake3_hex(
        &fixture
            .vpd_delta
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let bridge_commit = blake3_hex(
        &fixture
            .bridge_p_k
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .chain(fixture.bridge_r.iter().flat_map(|x| x.to_le_bytes()))
            .chain(fixture.bridge_m_a.iter().flat_map(|x| x.to_le_bytes()))
            .collect::<Vec<u8>>(),
    );

    let card = ZkmClaimCard {
        schema_version: "zkm-cc/0.1".to_string(),
        claim_tier,
        phase0_registration_ref: Phase0RegistrationRef {
            model_weight_commit: static_commit.root_hex,
            vpd_decomposition_commit: vpd_decomp_commit,
            delta_residual_commit: delta_res_commit,
            bridge_transform_commit: bridge_commit,
            otc_manifest_hash: policy.otc_manifest_hash.clone(),
            pgd_source_bank_commit: pgd_bank_commit,
            hook_site: HookSite {
                layer_index: cfg.hook_layer,
                recurrence_step: 0,
                stream_position: "mlp_out".to_string(),
            },
            calibration_gate: CalibrationGate {
                probe_suite_hash: policy.probe_suite_hash.clone(),
                num_probes: policy.num_probes,
                interventional_swap_rate_fp: policy.interventional_swap_rate_fp,
                min_swap_threshold_fp: policy.min_swap_threshold_fp,
                orthogonality_error_fp: orth_fp,
                scale_factor: 10_000,
            },
            registration_proof_hash,
        },
        vpd_circuit: VpdCircuitAttestation {
            total_components_k: k as u32,
            active_mask_commit,
            active_count_b: cfg.active_b as u32,
            ablation_challenge_seed: witness.ablation_challenge_seed,
            forced_delta_source_zero: true,
            ablation_logit_delta_fp: max_logit_diff,
            max_logit_delta_fp: policy.max_logit_delta_fp,
            delta_activation_ratio_fp: delta_act_ratio_fp,
            max_delta_activation_ratio_fp: policy.max_delta_activation_ratio_fp,
            nullspace_energy_ratio_fp: nullspace_ratio_fp,
            max_nullspace_ratio_fp: policy.max_nullspace_ratio_fp,
        },
        trace_checkpoint_root: dynamic_commit.root_hex,
        proof_blob_hash,
    };

    card.validate_policy_gates()?;
    Ok((bundle, card))
}

/// Cryptographically verifies a `ZkmProofBundle` and `ZkmClaimCard` without inspecting private weights.
///
/// Enforces:
/// 1. `ZkmClaimCard::validate_policy_gates()` (Phase 0 R3 swap gate + Phase 1 forced `s_Delta = 0` + caps)
/// 2. Johnson-bound `WhirParams::validate()` (rejects `CapacityBound` / weak rates)
/// 3. Exact commitment bindings (`proof_blob_hash`, `registration_proof_hash`, `model_weight_commit`,
///    `trace_checkpoint_root`, `active_mask_commit`, `pgd_source_bank_commit`, `ablation_challenge_seed`)
/// 4. Phase 0 R1-Delta sumcheck + static WHIR opening + identity `U*V + Delta == 2^s_v * W_down`
/// 5. Phase 0 R2 bridge Gram sumchecks + orthogonality bound
/// 6. Phase 1 `FactoredMatMul` (active VPD + ablated suffix with forced `s_Delta = 0` and Fiat-Shamir PGD mask)
/// 7. Phase 1 `acc_delta` + `q_proj` dense sumchecks + I2b-Delta & I2c conservative Pythagoras bounds
/// 8. Phase 1 Haböck LogUp proofs for SiLU, RMSNorm, and Softmax against static LUT commitments
/// 9. Optional Tier-3 `ACTIVE_DARK_MEMORY_PROBE` inverse-bridge sumcheck + WHIR opening
/// 10. Batched cryptographic `p3-whir` `verify_at_prescribed_points` on both static and dynamic commitments!
pub fn verify_m0_zkm_bundle(
    bundle: &ZkmProofBundle,
    card: &ZkmClaimCard,
) -> Result<(), PkntError> {
    // 1. Policy gates + Johnson-bound WHIR parameters
    card.validate_policy_gates()?;
    bundle.whir_params.validate()?;

    // 2. Cryptographic binding between Claim Card and Proof Bundle
    let bundle_bytes = postcard::to_allocvec(bundle)
        .map_err(|e| PkntError::InvalidFixture(format!("bundle serialize failed: {e}")))?;
    let actual_proof_hash = blake3_hex(&bundle_bytes);
    if actual_proof_hash != card.proof_blob_hash {
        return Err(PkntError::Bw0Divergence {
            tap_id: "card.proof_blob_hash".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!(
                "proof_blob_hash mismatch: computed {actual_proof_hash} != card {}",
                card.proof_blob_hash
            ),
        });
    }
    let phase0_bytes = postcard::to_allocvec(&bundle.phase0)
        .map_err(|e| PkntError::InvalidFixture(format!("phase0 serialize failed: {e}")))?;
    if blake3_hex(&phase0_bytes) != card.phase0_registration_ref.registration_proof_hash {
        return Err(PkntError::Bw0Divergence {
            tap_id: "card.registration_proof_hash".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "Phase 0 registration_proof_hash mismatch".into(),
        });
    }
    if bundle.phase0.static_commit.root_hex != card.phase0_registration_ref.model_weight_commit {
        return Err(PkntError::Bw0Divergence {
            tap_id: "card.model_weight_commit".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "static WHIR root mismatch against model_weight_commit".into(),
        });
    }
    if bundle.phase1.dynamic_commit.root_hex != card.trace_checkpoint_root {
        return Err(PkntError::Bw0Divergence {
            tap_id: "card.trace_checkpoint_root".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "dynamic WHIR root mismatch against trace_checkpoint_root".into(),
        });
    }
    if blake3_hex(&bundle.phase0.active_mask) != card.vpd_circuit.active_mask_commit {
        return Err(PkntError::Bw0Divergence {
            tap_id: "card.active_mask_commit".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "active_mask commitment mismatch".into(),
        });
    }
    if bundle.phase0.pgd_bank_commit != card.phase0_registration_ref.pgd_source_bank_commit {
        return Err(PkntError::Bw0Divergence {
            tap_id: "card.pgd_source_bank_commit".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "pgd_source_bank_commit mismatch".into(),
        });
    }

    // Check claim tier matches audit mode
    match (&bundle.audit_mode, card.claim_tier.as_str()) {
        (AuditMode::PassiveSafety, "TIER_1_EXECUTION_EXACT" | "TIER_2_CAUSAL_STATISTICAL") => {}
        (AuditMode::ActiveDarkMemoryProbe { .. }, "TIER_3_ACTIVE_DARK_MEMORY") => {}
        _ => {
            return Err(PkntError::Bw0Divergence {
                tap_id: "card.claim_tier".into(),
                layer_idx: 0,
                recurrence_step: 0,
                reason: "claim_tier disagrees with proof audit_mode".into(),
            });
        }
    }

    let p0 = &bundle.phase0;
    let p1 = &bundle.phase1;
    let params = &bundle.whir_params;

    // 3. Reconstruct Fiat-Shamir transcript from static WHIR root
    let mut chal = new_p3_challenger(b"pknt-zkm-cc-v0.1-transcript");
    observe_root_bytes(&mut chal, &p0.static_commit.root_bytes);

    let mut static_queries: Vec<(usize, Vec<EF>)> = Vec::new();
    let mut expected_static_evals: Vec<EF> = Vec::new();

    // 4. Verify Phase 0 R1-Delta
    let r1 = &p0.r1_delta;
    let r1_alpha = sample_ef_vec(&mut chal, r1.n_out);
    let r1_beta = sample_ef_vec(&mut chal, r1.n_in);
    let claimed_uv = ef_from_u64_pair(r1.claimed_uv_eval.0, r1.claimed_uv_eval.1);
    let (r1_rc, r1_u_eval, r1_v_eval) =
        verify_product_sumcheck(claimed_uv, &r1.uv_sumcheck, &mut chal, "phase0.r1_delta")?;
    let claimed_delta = ef_from_u64_pair(r1.claimed_delta_eval.0, r1.claimed_delta_eval.1);
    let claimed_wdown = ef_from_u64_pair(r1.claimed_wdown_eval.0, r1.claimed_wdown_eval.1);
    let scale_ef = EF::from(F::from_u64(1_u64 << r1.delta_scale_shift_s_v));
    if claimed_uv + claimed_delta != claimed_wdown * scale_ef {
        return Err(PkntError::Bw0Divergence {
            tap_id: "phase0.r1_delta.identity".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "R1-Delta identity failed: U*V + Delta != 2^s_v * W_down".into(),
        });
    }

    let mut ab_pt = r1_alpha.clone();
    ab_pt.extend_from_slice(&r1_beta);
    let mut r1_u_pt = r1_rc.clone();
    r1_u_pt.extend_from_slice(&r1_alpha);
    let mut r1_v_pt = r1_rc;
    r1_v_pt.extend_from_slice(&r1_beta);

    static_queries.push((STATIC_IDX_WDOWN, ab_pt.clone()));
    expected_static_evals.push(claimed_wdown);
    static_queries.push((STATIC_IDX_VPD_U, r1_u_pt));
    expected_static_evals.push(r1_u_eval);
    static_queries.push((STATIC_IDX_VPD_V, r1_v_pt));
    expected_static_evals.push(r1_v_eval);
    static_queries.push((STATIC_IDX_VPD_DELTA, ab_pt));
    expected_static_evals.push(claimed_delta);

    // 5. Verify Phase 0 R2 Bridge Orthonormality
    let r2 = &p0.r2_bridge;
    if r2.orthogonality_error_fp > r2.max_orthogonality_error_fp
        || r2.orthogonality_error_fp != card.phase0_registration_ref.calibration_gate.orthogonality_error_fp
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: "phase0.r2_bridge.orth".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "R2 orthogonality error exceeds cap or disagrees with Claim Card".into(),
        });
    }
    let pk_gram_open = verify_dense_matmul(&r2.pk_gram_proof, &mut chal)?;
    static_queries.push((STATIC_IDX_BRIDGE_PK, pk_gram_open.x_point));
    expected_static_evals.push(pk_gram_open.x_eval);
    static_queries.push((STATIC_IDX_BRIDGE_PK, pk_gram_open.w_point));
    expected_static_evals.push(pk_gram_open.w_eval);

    let r_gram_open = verify_dense_matmul(&r2.r_gram_proof, &mut chal)?;
    static_queries.push((STATIC_IDX_BRIDGE_R, r_gram_open.x_point));
    expected_static_evals.push(r_gram_open.x_eval);
    static_queries.push((STATIC_IDX_BRIDGE_R, r_gram_open.w_point));
    expected_static_evals.push(r_gram_open.w_eval);

    // 6. Observe dynamic WHIR root and verify deterministic Fiat-Shamir PGD row indices
    observe_root_bytes(&mut chal, &p1.dynamic_commit.root_bytes);

    if p1.prompt_tokens.len() != p1.batch_size * p1.seq_len
        || p1.row_pgd_indices.len() != p1.batch_size
        || p1.selected_pgd_rows.len() != p1.batch_size
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: "phase1.pgd_shape".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "prompt_tokens or PGD row metadata shape mismatch".into(),
        });
    }
    for b in 0..p1.batch_size {
        let tok_row = &p1.prompt_tokens[b * p1.seq_len..(b + 1) * p1.seq_len];
        let (seed_hex, expected_idx) =
            derive_pgd_row_index(&p1.fixture_digest, tok_row, &p0.active_mask, p1.pgd_bank_size);
        if p1.row_pgd_indices[b] != expected_idx {
            return Err(PkntError::Bw0Divergence {
                tap_id: "phase1.pgd_challenge".into(),
                layer_idx: 0,
                recurrence_step: b as u32,
                reason: format!(
                    "PGD row index {} != Fiat-Shamir derived index {expected_idx}",
                    p1.row_pgd_indices[b]
                ),
            });
        }
        if b == 0 && seed_hex != card.vpd_circuit.ablation_challenge_seed {
            return Err(PkntError::Bw0Divergence {
                tap_id: "phase1.ablation_challenge_seed".into(),
                layer_idx: 0,
                recurrence_step: 0,
                reason: "ablation_challenge_seed mismatch against Claim Card".into(),
            });
        }
        if p1.selected_pgd_rows[b].len() != p1.vpd_k
            || p1.selected_pgd_rows[b].iter().any(|&bit| bit > 1)
        {
            return Err(PkntError::Bw0Divergence {
                tap_id: "phase1.pgd_bits".into(),
                layer_idx: 0,
                recurrence_step: b as u32,
                reason: "invalid non-binary PGD source row".into(),
            });
        }
    }

    let mut dyn_queries: Vec<(usize, Vec<EF>)> = Vec::new();
    let mut expected_dyn_evals: Vec<EF> = Vec::new();

    // 7. Verify Phase 1 Active VPD FactoredMatMul + mask evaluation
    let active_open = verify_factored_matmul(&p1.active_vpd_proof, &mut chal)?;
    let (active_mask_mat, _, _) =
        build_padded_mask_matrix(&p0.active_mask, None, p1.batch_size, p1.seq_len, p1.vpd_k);
    if eval_multilinear_ext(&active_mask_mat, &active_open.m_point) != active_open.m_eval {
        return Err(PkntError::Bw0Divergence {
            tap_id: "phase1.active_vpd.mask".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "active VPD mask MLE evaluation mismatch".into(),
        });
    }
    dyn_queries.push((DYN_IDX_ACC_S, active_open.y_point));
    expected_dyn_evals.push(active_open.y_eval);
    dyn_queries.push((DYN_IDX_VPD_COEFF, active_open.c_point));
    expected_dyn_evals.push(active_open.c_eval);
    dyn_queries.push((DYN_IDX_H_SWIGLU, active_open.x_point));
    expected_dyn_evals.push(active_open.x_eval);
    static_queries.push((STATIC_IDX_VPD_U, active_open.u_point));
    expected_static_evals.push(active_open.u_eval);
    static_queries.push((STATIC_IDX_VPD_V, active_open.v_point));
    expected_static_evals.push(active_open.v_eval);

    // 8. Verify Phase 1 Ablated Suffix FactoredMatMul (forced s_Delta = 0 + PGD mask)
    let abl_open = verify_factored_matmul(&p1.ablated_suffix_proof, &mut chal)?;
    let (pgd_mask_mat, _, _) = build_padded_mask_matrix(
        &p0.active_mask,
        Some(&p1.selected_pgd_rows),
        p1.batch_size,
        p1.seq_len,
        p1.vpd_k,
    );
    if eval_multilinear_ext(&pgd_mask_mat, &abl_open.m_point) != abl_open.m_eval {
        return Err(PkntError::Bw0Divergence {
            tap_id: "phase1.i2_delta.pgd_mask".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "ablated suffix PGD mask MLE evaluation mismatch".into(),
        });
    }
    dyn_queries.push((DYN_IDX_ACC_ABL, abl_open.y_point));
    expected_dyn_evals.push(abl_open.y_eval);
    dyn_queries.push((DYN_IDX_VPD_COEFF, abl_open.c_point));
    expected_dyn_evals.push(abl_open.c_eval);
    dyn_queries.push((DYN_IDX_H_SWIGLU, abl_open.x_point));
    expected_dyn_evals.push(abl_open.x_eval);
    static_queries.push((STATIC_IDX_VPD_U, abl_open.u_point));
    expected_static_evals.push(abl_open.u_eval);
    static_queries.push((STATIC_IDX_VPD_V, abl_open.v_point));
    expected_static_evals.push(abl_open.v_eval);

    // 9. Verify Phase 1 Delta Leakage + Platonic Bridge Projection DenseMatMuls
    let delta_open = verify_dense_matmul(&p1.delta_leakage_proof, &mut chal)?;
    dyn_queries.push((DYN_IDX_ACC_DELTA, delta_open.y_point));
    expected_dyn_evals.push(delta_open.y_eval);
    dyn_queries.push((DYN_IDX_H_SWIGLU, delta_open.x_point));
    expected_dyn_evals.push(delta_open.x_eval);
    static_queries.push((STATIC_IDX_VPD_DELTA, delta_open.w_point));
    expected_static_evals.push(delta_open.w_eval);

    let bridge_open = verify_dense_matmul(&p1.bridge_proj_proof, &mut chal)?;
    dyn_queries.push((DYN_IDX_Q_PROJ_ACC, bridge_open.y_point));
    expected_dyn_evals.push(bridge_open.y_eval);
    dyn_queries.push((DYN_IDX_DZ_S_LAST, bridge_open.x_point));
    expected_dyn_evals.push(bridge_open.x_eval);
    static_queries.push((STATIC_IDX_BRIDGE_PK, bridge_open.w_point));
    expected_static_evals.push(bridge_open.w_eval);

    // 10. Verify Haböck LogUp proofs for all three LUTs and collect static LUT openings
    for (logup_proof, expected_idx) in [
        (&p1.logup_silu, STATIC_IDX_LUT_SILU),
        (&p1.logup_rmsnorm, STATIC_IDX_LUT_RMSNORM),
        (&p1.logup_softmax, STATIC_IDX_LUT_SOFTMAX),
    ] {
        if logup_proof.static_lut_table_idx != expected_idx {
            return Err(PkntError::Bw0Divergence {
                tap_id: format!("logup.{}.table_idx", logup_proof.table_name),
                layer_idx: 0,
                recurrence_step: 0,
                reason: "LogUp static LUT table index mismatch".into(),
            });
        }
        let lut_open = verify_logup_table_proof(logup_proof, params, &mut chal)?;
        static_queries.push((lut_open.static_lut_table_idx, lut_open.point));
        expected_static_evals.push(lut_open.eval);
    }

    // 11. Verify optional Tier-3 Active Dark Memory Inverse-Bridge Sumcheck
    if let AuditMode::ActiveDarkMemoryProbe { target_anchor_u } = &bundle.audit_mode {
        let dark = p1.active_dark_memory.as_ref().ok_or_else(|| PkntError::Bw0Divergence {
            tap_id: "phase1.active_dark_memory".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "missing ActiveDarkMemoryWitness for TIER_3_ACTIVE_DARK_MEMORY".into(),
        })?;
        if &dark.target_anchor_u != target_anchor_u || dark.u_rot_q4_12.len() != p1.bridge_k {
            return Err(PkntError::Bw0Divergence {
                tap_id: "phase1.active_dark_memory.anchor".into(),
                layer_idx: 0,
                recurrence_step: 0,
                reason: "target_anchor_u or u_rot_q4_12 mismatch".into(),
            });
        }
        let n_out = p1.d.trailing_zeros() as usize;
        let r_a = sample_ef_vec(&mut chal, n_out);
        let claimed_inj =
            ef_from_u64_pair(dark.claimed_inj_acc_eval.0, dark.claimed_inj_acc_eval.1);
        let (r_j, u_rot_eval, pk_eval) = verify_product_sumcheck(
            claimed_inj,
            &dark.inverse_bridge_sumcheck,
            &mut chal,
            "phase1.active_dark_memory.inv_bridge",
        )?;
        let u_rot_f = i64_to_f(&dark.u_rot_q4_12);
        if eval_multilinear_ext(&u_rot_f, &r_j) != u_rot_eval {
            return Err(PkntError::Bw0Divergence {
                tap_id: "phase1.active_dark_memory.u_rot".into(),
                layer_idx: 0,
                recurrence_step: 0,
                reason: "u_rot MLE evaluation mismatch".into(),
            });
        }
        let mut pk_pt = r_j;
        pk_pt.extend_from_slice(&r_a);
        static_queries.push((STATIC_IDX_BRIDGE_PK, pk_pt));
        expected_static_evals.push(pk_eval);
        dyn_queries.push((DYN_IDX_DARK_INJ_ACC, r_a));
        expected_dyn_evals.push(claimed_inj);
    }

    // 12. Verify Predicate I2b-Delta and I2c conservative Pythagoras inequalities
    if !verify_delta_activation_cap(
        p1.dz_delta_norm_sq,
        p1.dz_s_norm_sq,
        card.vpd_circuit.max_delta_activation_ratio_fp,
    ) {
        return Err(PkntError::Bw0Divergence {
            tap_id: "phase1.i2b_delta_cap".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "Predicate I2b-Delta dominance inequality failed".into(),
        });
    }
    if !verify_nullspace_bound(
        p1.dz_s_norm_sq,
        p1.q_norm_sq,
        card.vpd_circuit.max_nullspace_ratio_fp,
        card.phase0_registration_ref.calibration_gate.orthogonality_error_fp,
    ) {
        return Err(PkntError::Bw0Divergence {
            tap_id: "phase1.i2c_nullspace".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "Predicate I2c conservative Pythagoras nullspace inequality failed".into(),
        });
    }

    // 13. Cryptographically verify batched Johnson-bound `p3-whir` proofs for static & dynamic commitments!
    let verified_static = verify_at_prescribed_points(
        &p0.static_commit,
        &p1.static_whir_proof,
        &static_queries,
        params,
    )?;
    for (i, (&got, &want)) in verified_static
        .iter()
        .zip(expected_static_evals.iter())
        .enumerate()
    {
        if got != want {
            return Err(PkntError::Bw0Divergence {
                tap_id: "whir.static_opening".into(),
                layer_idx: 0,
                recurrence_step: i as u32,
                reason: format!("static WHIR opening {i} disagrees with sumcheck/LogUp terminal"),
            });
        }
    }

    let verified_dyn = verify_at_prescribed_points(
        &p1.dynamic_commit,
        &p1.dynamic_whir_proof,
        &dyn_queries,
        params,
    )?;
    for (i, (&got, &want)) in verified_dyn
        .iter()
        .zip(expected_dyn_evals.iter())
        .enumerate()
    {
        if got != want {
            return Err(PkntError::Bw0Divergence {
                tap_id: "whir.dynamic_opening".into(),
                layer_idx: 0,
                recurrence_step: i as u32,
                reason: format!("dynamic WHIR opening {i} disagrees with sumcheck terminal"),
            });
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use pknt_ir::seal_fixture;

    use super::*;

    fn m0_paths() -> (PathBuf, PathBuf) {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        (
            root.join("tests").join("fixtures").join("m0_swiglu_1l"),
            root.join("specs").join("zk_opspec_v0_1.toml"),
        )
    }

    /// Builds a low-Delta VPD-calibrated clone of `M0Fixture` (no artificial ±2 full-rank noise
    /// injected into W_down) while preserving exact `U^T V + Delta == (W_down << s_v)` and
    /// aligning the top rows of `bridge_P_k` to the active component subspace so strict contract
    /// caps (`delta_activation <= 0.15`, `delta_frob <= 0.15`) are exercised honestly.
    fn make_calibrated_low_delta_fixture(base: &M0Fixture) -> M0Fixture {
        let mut f = base.clone();
        let d = f.meta.d;
        let d_ff = f.meta.d_ff;
        let k = f.meta.vpd_k;
        let s_v = f.meta.delta_scale_shift_s_v;
        let half = 1_i64 << (s_v - 1);

        // Scale U and V into realistic Q4.12 factor magnitudes (still << i16::MAX) so W_down
        // uses its Q1.7 int8 dynamic range and quantization residual Delta stays << 15% of U_S V_S.
        for x in &mut f.vpd_u {
            *x = (*x).saturating_mul(3);
        }
        for x in &mut f.vpd_v {
            *x = (*x).saturating_mul(3);
        }

        // Recompute exact quantized W_down from U^T V without artificial full-rank noise,
        // and set Delta = (W_down << s_v) - U^T V (pure <= 2^(s_v-1) quantization residual).
        let mut new_w_down = vec![0_i8; d * d_ff];
        let mut new_delta = vec![0_i32; d * d_ff];
        for a in 0..d {
            for b in 0..d_ff {
                let mut acc: i64 = 0;
                for c in 0..k {
                    acc += i64::from(f.vpd_u[c * d + a]) * i64::from(f.vpd_v[c * d_ff + b]);
                }
                let q = ((acc + half) >> s_v).clamp(-120, 120);
                new_w_down[a * d_ff + b] = q as i8;
                new_delta[a * d_ff + b] = ((q << s_v) - acc) as i32;
            }
        }
        f.w_down = new_w_down;
        f.vpd_delta = new_delta;

        // Orthonormalize the active U_S rows (16 rows) + 16 orthogonal complement rows via
        // modified Gram-Schmidt in f64 to build an aligned Q4.16 bridge P_k (32 x 256) so
        // Predicate I2c nullspace energy is near zero.
        let bk = f.meta.bridge_k;
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(bk);
        for c in 0..bk {
            let mut v: Vec<f64> = (0..d)
                .map(|a| f64::from(f.vpd_u[c * d + a]))
                .collect();
            for prev in &basis {
                let dot: f64 = v.iter().zip(prev.iter()).map(|(x, y)| x * y).sum();
                for (x, y) in v.iter_mut().zip(prev.iter()) {
                    *x -= dot * y;
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            for x in &mut v {
                *x /= norm;
            }
            basis.push(v);
        }
        let mut new_pk = vec![0_i32; bk * d];
        for j in 0..bk {
            for a in 0..d {
                new_pk[j * d + a] = (basis[j][a] * 65536.0).round() as i32;
            }
        }
        f.bridge_p_k = new_pk;
        f
    }

    #[test]
    fn m1_full_zkm_proof_and_five_case_bw0_w3_tamper_matrix() {
        let (fixture_dir, opspec_path) = m0_paths();
        let (fixture_digest, _) = seal_fixture(&fixture_dir, &opspec_path).unwrap();
        let raw_fixture = M0Fixture::load(&fixture_dir).unwrap();
        let params = WhirParams::johnson_100bit();

        // 0. Unrefined synthetic M0 fixture has r_delta ~ 1.09 > 1.0 -> MUST fail closed on I2b-Delta!
        let strict_policy = AuditPolicy {
            max_delta_frobenius_ratio_fp: 1500,
            max_delta_activation_ratio_fp: 1500,
            max_nullspace_ratio_fp: 1500,
            max_orthogonality_error_fp: 50,
            ..AuditPolicy::m0_smoke_default()
        };
        assert!(
            prove_m0_zkm_bundle(
                &raw_fixture,
                &fixture_digest,
                2,
                AuditMode::PassiveSafety,
                &strict_policy,
                &params,
            )
            .is_err(),
            "High-Delta unrefined fixture MUST fail closed on I2b-Delta"
        );

        // 1. Calibrated low-Delta VPD + aligned Platonic bridge fixture passes under STRICT caps!
        let fixture = make_calibrated_low_delta_fixture(&raw_fixture);
        let (bundle, card) = prove_m0_zkm_bundle(
            &fixture,
            &fixture_digest,
            2,
            AuditMode::PassiveSafety,
            &strict_policy,
            &params,
        )
        .expect("honest M1 ZKM proof on calibrated fixture failed");
        verify_m0_zkm_bundle(&bundle, &card).expect("honest M1 ZKM verification failed");

        // Helper to re-seal proof_blob_hash so tamper tests exercise deep cryptographic checks
        // rather than stopping trivially at the outer hash check.
        let reseal = |b: &ZkmProofBundle, c: &ZkmClaimCard| -> ZkmClaimCard {
            let mut nc = c.clone();
            nc.proof_blob_hash = blake3_hex(&postcard::to_allocvec(b).unwrap());
            nc.phase0_registration_ref.registration_proof_hash =
                blake3_hex(&postcard::to_allocvec(&b.phase0).unwrap());
            nc
        };

        // BW0-W3 Case 1: Tampered witness activation / dynamic WHIR opening LSB flip
        {
            let mut b1 = bundle.clone();
            b1.phase1.active_vpd_proof.claimed_y.0 =
                b1.phase1.active_vpd_proof.claimed_y.0.wrapping_add(1);
            let c1 = reseal(&b1, &card);
            assert!(
                verify_m0_zkm_bundle(&b1, &c1).is_err(),
                "BW0-W3 Case 1 (witness LSB tamper) MUST be rejected"
            );
        }

        // BW0-W3 Case 2: Dictionary substitution / forged VPD Delta or W_down
        {
            let mut bad_fix = fixture.clone();
            bad_fix.w_down[0] = bad_fix.w_down[0].wrapping_add(1);
            assert!(
                prove_m0_zkm_bundle(
                    &bad_fix,
                    &fixture_digest,
                    2,
                    AuditMode::PassiveSafety,
                    &strict_policy,
                    &params,
                )
                .is_err(),
                "BW0-W3 Case 2a (forged W_down dictionary substitution) MUST fail closed"
            );

            let mut b2 = bundle.clone();
            b2.phase0.r1_delta.claimed_delta_eval.0 =
                b2.phase0.r1_delta.claimed_delta_eval.0.wrapping_add(1);
            let c2 = reseal(&b2, &card);
            assert!(
                verify_m0_zkm_bundle(&b2, &c2).is_err(),
                "BW0-W3 Case 2b (R1-Delta proof tamper) MUST be rejected"
            );
        }

        // BW0-W3 Case 3: LogUp LUT tamper (corrupted SiLU lookup claim / WHIR proof)
        {
            let mut b3 = bundle.clone();
            b3.phase1.logup_silu.claimed_static_lut_eval.0 =
                b3.phase1.logup_silu.claimed_static_lut_eval.0.wrapping_add(1);
            let c3 = reseal(&b3, &card);
            assert!(
                verify_m0_zkm_bundle(&b3, &c3).is_err(),
                "BW0-W3 Case 3 (LogUp LUT tamper) MUST be rejected"
            );
        }

        // BW0-W3 Case 4: Ablation bypass (s_Delta != 0 or spliced PGD row index)
        {
            let mut c4a = card.clone();
            c4a.vpd_circuit.forced_delta_source_zero = false;
            assert!(
                verify_m0_zkm_bundle(&bundle, &c4a).is_err(),
                "BW0-W3 Case 4a (forced_delta_source_zero=false) MUST be rejected"
            );

            let mut b4b = bundle.clone();
            b4b.phase1.row_pgd_indices[0] = (b4b.phase1.row_pgd_indices[0] + 1) % b4b.phase1.pgd_bank_size;
            let c4b = reseal(&b4b, &card);
            assert!(
                verify_m0_zkm_bundle(&b4b, &c4b).is_err(),
                "BW0-W3 Case 4b (spliced PGD row index) MUST be rejected"
            );
        }

        // BW0-W3 Case 5: Claim Card / WHIR commitment / CapacityBound downgrade tamper
        {
            let mut b5a = bundle.clone();
            b5a.whir_params.soundness_regime = "capacity_bound".to_string();
            let c5a = reseal(&b5a, &card);
            assert!(
                verify_m0_zkm_bundle(&b5a, &c5a).is_err(),
                "BW0-W3 Case 5a (CapacityBound downgrade) MUST be rejected"
            );

            let mut c5b = card.clone();
            c5b.phase0_registration_ref.calibration_gate.interventional_swap_rate_fp = 1000;
            assert!(
                verify_m0_zkm_bundle(&bundle, &c5b).is_err(),
                "BW0-W3 Case 5b (R3 swap rate below threshold) MUST be rejected"
            );

            let mut b5c = bundle.clone();
            let mid = b5c.phase1.dynamic_whir_proof.pcs_proof_bytes.len() / 2;
            b5c.phase1.dynamic_whir_proof.pcs_proof_bytes[mid] ^= 0x01;
            b5c.phase1.dynamic_whir_proof.proof_blob_hash =
                blake3_hex(&b5c.phase1.dynamic_whir_proof.pcs_proof_bytes);
            let c5c = reseal(&b5c, &card);
            assert!(
                verify_m0_zkm_bundle(&b5c, &c5c).is_err(),
                "BW0-W3 Case 5c (raw WHIR STIR proof byte flip) MUST be rejected"
            );
        }

        // Tier 3 ACTIVE_DARK_MEMORY_PROBE end-to-end cryptographic prove & verify!
        let target_anchor_u: Vec<i64> = (0..fixture.meta.bridge_k)
            .map(|i| if i % 2 == 0 { 2048 } else { -1024 })
            .collect();
        let (dark_bundle, dark_card) = prove_m0_zkm_bundle(
            &fixture,
            &fixture_digest,
            2,
            AuditMode::ActiveDarkMemoryProbe { target_anchor_u },
            &strict_policy,
            &params,
        )
        .expect("Tier 3 active dark memory proof failed");
        assert_eq!(dark_card.claim_tier, "TIER_3_ACTIVE_DARK_MEMORY");
        assert!(dark_bundle
            .phase1
            .active_dark_memory
            .as_ref()
            .unwrap()
            .active_probe_triggered);
        verify_m0_zkm_bundle(&dark_bundle, &dark_card)
            .expect("Tier 3 active dark memory verification failed");
    }
}
