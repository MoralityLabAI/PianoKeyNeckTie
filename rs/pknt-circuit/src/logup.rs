//! Haböck LogUp multiplicity lookup proof gadget over Goldilocks `F_{p^2}` + `p3-whir`.
//!
//! Proves that every runtime nonlinear LUT query `(key_i, val_i)` made during M0 execution
//! (`silu_q4_12`, `rmsnorm_inv_sqrt_q4_12`, `softmax_exp_q4_12`) belongs to the pinned
//! 65,536-entry table `T` committed in the Phase 0 static WHIR commitment.

use p3_challenger::CanObserve;
use p3_field::{BasedVectorSpace, Field, PrimeCharacteristicRing};
use pknt_ir::{PkntError, LUT_ENTRIES};
use pknt_whir::{
    commit_multilinear_tables, ef_to_u64_pair, goldilocks_from_i64, open_at_prescribed_points,
    pad_poly_to_min_vars, try_ef_from_u64_pair, verify_at_prescribed_points, PkntChallenger,
    WhirCommittedSet, WhirOpeningProof, WhirParams, EF, F,
};
use serde::{Deserialize, Serialize};

use crate::sumcheck::{
    eq_evals_p3, eq_point_eval, prove_linear_sumcheck, prove_triple_sumcheck, sample_ef,
    sample_ef_vec, verify_linear_sumcheck_arity, verify_triple_sumcheck_arity,
    LinearSumcheckProof, TripleSumcheckProof,
};

/// Evaluates the multilinear extension of the identity index `j in [0, 2^n)` at `point` (MSB-first).
///
/// Since `j = sum_{b=0}^{n-1} 2^(n-1-b) * bit_b(j)` is already multilinear, its MLE at `r` is exact:
/// `idx~(r) = sum_{b=0}^{n-1} 2^(n-1-b) * r[b]`.
pub fn eval_identity_index_mle(point: &[EF]) -> EF {
    let n = point.len();
    let mut acc = EF::ZERO;
    for (b, &r_b) in point.iter().enumerate() {
        let weight = EF::from_u64(1_u64 << (n - 1 - b));
        acc += weight * r_b;
    }
    acc
}

/// Complete Haböck LogUp cryptographic proof for a single 16-bit LUT table (`N = 65536`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogUpTableProof {
    pub table_name: String,
    /// Table index inside the Phase 0 static WHIR commitment holding `T[0..65536]`.
    pub static_lut_table_idx: usize,
    pub num_queries: usize,
    pub query_vars: usize,
    /// WHIR commitment to `[keys, vals, active_mask, multiplicities]`.
    pub input_commit: WhirCommittedSet,
    /// WHIR commitment to `[hq_c0, hq_c1, ht_c0, ht_c1]`.
    pub inverse_commit: WhirCommittedSet,
    /// Shared LogUp grand sum `sum_i h_q[i] == sum_j h_t[j]`.
    pub grand_sum: (u64, u64),
    /// Linear sumchecks proving `sum_i h_q[i] = grand_sum` and `sum_j h_t[j] = grand_sum`.
    pub query_sum_proof: LinearSumcheckProof,
    pub table_sum_proof: LinearSumcheckProof,
    /// Degree-3 zero-check: `sum_i eq(i, beta_q) * h_q[i] * (zeta - k_i - alpha*v_i) = active~(beta_q)`.
    pub query_inv_zero_proof: TripleSumcheckProof,
    /// Degree-3 zero-check: `sum_j eq(j, beta_t) * h_t[j] * (zeta - j - alpha*T[j]) = m~(beta_t)`.
    pub table_inv_zero_proof: TripleSumcheckProof,
    /// Claimed RHS evaluations opened from `input_commit`.
    pub claimed_active_at_beta_q: (u64, u64),
    pub claimed_m_at_beta_t: (u64, u64),
    /// Claimed `T~(r_t_zero)` that the outer verifier MUST check against the static LUT WHIR commitment!
    pub claimed_static_lut_eval: (u64, u64),
    /// WHIR opening proof on `input_commit` (keys, vals, active_mask, multiplicities).
    pub input_whir_proof: WhirOpeningProof,
    /// WHIR opening proof on `inverse_commit` (hq_c0, hq_c1, ht_c0, ht_c1).
    pub inverse_whir_proof: WhirOpeningProof,
}

/// Static LUT opening claim emitted by `verify_logup_table_proof` for batch check against Phase 0 static WHIR root.
#[derive(Debug, Clone)]
pub struct LogUpStaticLutOpening {
    pub static_lut_table_idx: usize,
    pub point: Vec<EF>,
    pub eval: EF,
}

fn observe_root(challenger: &mut PkntChallenger, root: &[u8; 32]) {
    for chunk in root.chunks_exact(8) {
        let w = u64::from_le_bytes(chunk.try_into().unwrap());
        challenger.observe(F::from_u64(w % pknt_ir::GOLDILOCKS_P));
    }
}

fn split_ef_vec(vals: &[EF]) -> (Vec<F>, Vec<F>) {
    let mut c0 = Vec::with_capacity(vals.len());
    let mut c1 = Vec::with_capacity(vals.len());
    for &e in vals {
        let coeffs: &[F] = e.as_basis_coefficients_slice();
        c0.push(coeffs[0]);
        c1.push(coeffs[1]);
    }
    (c0, c1)
}

fn combine_ef(c0: EF, c1: EF) -> EF {
    let x = EF::from_basis_coefficients_slice(&[F::ZERO, F::ONE]).expect("degree-2 basis");
    c0 + c1 * x
}

/// Proves that every `(key, val)` in `queries` matches `table[key]` in `lut_bundle_v0_1.bin`.
pub fn prove_logup_table(
    table_name: &str,
    static_lut_table_idx: usize,
    table_i16: &[i16],
    queries: &[(u16, i16)],
    params: &WhirParams,
    challenger: &mut PkntChallenger,
) -> Result<(LogUpTableProof, LogUpStaticLutOpening), PkntError> {
    assert_eq!(table_i16.len(), LUT_ENTRIES);
    let min_vars = params.folding_factor as usize;
    let table_vars = LUT_ENTRIES.trailing_zeros() as usize; // 16

    // 1. Build multiplicities and padded query columns.
    let mut mult_counts = vec![0_u64; LUT_ENTRIES];
    let mut raw_keys = Vec::with_capacity(queries.len().max(1));
    let mut raw_vals = Vec::with_capacity(queries.len().max(1));
    let mut raw_active = Vec::with_capacity(queries.len().max(1));

    for &(k, v) in queries {
        if table_i16[k as usize] != v {
            return Err(PkntError::Bw0Divergence {
                tap_id: format!("logup.{table_name}"),
                layer_idx: 0,
                recurrence_step: 0,
                reason: format!(
                    "LogUp witness query ({k}, {v}) disagrees with pinned LUT value {}",
                    table_i16[k as usize]
                ),
            });
        }
        mult_counts[k as usize] += 1;
        raw_keys.push(F::from_u64(u64::from(k)));
        raw_vals.push(goldilocks_from_i64(i64::from(v)));
        raw_active.push(F::ONE);
    }

    let (keys_pad, query_vars) = pad_poly_to_min_vars(&raw_keys, min_vars);
    let (vals_pad, _) = pad_poly_to_min_vars(&raw_vals, min_vars);
    let (active_pad, _) = pad_poly_to_min_vars(&raw_active, min_vars);
    let mult_f: Vec<F> = mult_counts.iter().map(|&m| F::from_u64(m)).collect();
    let table_f: Vec<F> = table_i16
        .iter()
        .map(|&v| goldilocks_from_i64(i64::from(v)))
        .collect();

    // 2. Commit query columns + multiplicities via Johnson-bound `p3-whir`.
    let (input_commit, input_sess) = commit_multilinear_tables(
        &[keys_pad.clone(), vals_pad.clone(), active_pad.clone(), mult_f.clone()],
        params,
        &format!("pknt-logup-in-{table_name}"),
    )?;
    observe_root(challenger, &input_commit.root_bytes);

    // 3. Sample Fiat-Shamir (alpha, zeta) AFTER committing queries & multiplicities.
    let alpha = sample_ef(challenger);
    let zeta = sample_ef(challenger);

    // 4. Compute rational-sum inverse columns h_q and h_t over EF.
    let q_len = keys_pad.len();
    let mut denom_q = Vec::with_capacity(q_len);
    let mut h_q = Vec::with_capacity(q_len);
    for i in 0..q_len {
        let d = zeta - (EF::from(keys_pad[i]) + alpha * EF::from(vals_pad[i]));
        denom_q.push(d);
        if active_pad[i] == F::ZERO {
            h_q.push(EF::ZERO);
        } else {
            h_q.push(d.inverse());
        }
    }

    let mut denom_t = Vec::with_capacity(LUT_ENTRIES);
    let mut h_t = Vec::with_capacity(LUT_ENTRIES);
    for j in 0..LUT_ENTRIES {
        let d = zeta - (EF::from_u64(j as u64) + alpha * EF::from(table_f[j]));
        denom_t.push(d);
        if mult_counts[j] == 0 {
            h_t.push(EF::ZERO);
        } else {
            h_t.push(EF::from(mult_f[j]) * d.inverse());
        }
    }

    let (hq_c0, hq_c1) = split_ef_vec(&h_q);
    let (ht_c0, ht_c1) = split_ef_vec(&h_t);

    let (inverse_commit, inv_sess) = commit_multilinear_tables(
        &[hq_c0, hq_c1, ht_c0, ht_c1],
        params,
        &format!("pknt-logup-inv-{table_name}"),
    )?;
    observe_root(challenger, &inverse_commit.root_bytes);

    // 5. Prove grand sum balance: sum_i h_q[i] == sum_j h_t[j].
    let (sum_q, r_q_sum, query_sum_proof) = prove_linear_sumcheck(h_q.clone(), challenger);
    let (sum_t, r_t_sum, table_sum_proof) = prove_linear_sumcheck(h_t.clone(), challenger);
    if sum_q != sum_t {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup.{table_name}.grand_sum"),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "LogUp rational grand sum mismatch between queries and table multiplicities"
                .into(),
        });
    }

    // 6. Query inverse zero-check at random point beta_q:
    //    sum_i eq(i, beta_q) * h_q[i] * denom_q[i] == active~(beta_q)
    let beta_q = sample_ef_vec(challenger, query_vars);
    let eq_bq = eq_evals_p3(&beta_q);
    let (claimed_active_bq, r_q_zero, query_inv_zero_proof) =
        prove_triple_sumcheck(eq_bq, h_q, denom_q, challenger);

    // 7. Table inverse zero-check at random point beta_t:
    //    sum_j eq(j, beta_t) * h_t[j] * denom_t[j] == m~(beta_t)
    let beta_t = sample_ef_vec(challenger, table_vars);
    let eq_bt = eq_evals_p3(&beta_t);
    let (claimed_m_bt, r_t_zero, table_inv_zero_proof) =
        prove_triple_sumcheck(eq_bt, h_t, denom_t, challenger);

    let static_lut_eval = pknt_whir::eval_multilinear_ext(&table_f, &r_t_zero);

    // 8. Open input_commit and inverse_commit via `p3-whir` at all required points.
    let input_queries = vec![
        (0, r_q_zero.clone()), // keys(r_q_zero)
        (1, r_q_zero.clone()), // vals(r_q_zero)
        (2, beta_q),           // active(beta_q)
        (3, beta_t),           // m(beta_t)
    ];
    let input_whir_proof = open_at_prescribed_points(&input_sess, &input_queries, params)?;

    let inv_queries = vec![
        (0, r_q_sum.clone()),  // hq_c0(r_q_sum)
        (1, r_q_sum),          // hq_c1(r_q_sum)
        (2, r_t_sum.clone()),  // ht_c0(r_t_sum)
        (3, r_t_sum),          // ht_c1(r_t_sum)
        (0, r_q_zero.clone()), // hq_c0(r_q_zero)
        (1, r_q_zero),         // hq_c1(r_q_zero)
        (2, r_t_zero.clone()), // ht_c0(r_t_zero)
        (3, r_t_zero.clone()), // ht_c1(r_t_zero)
    ];
    let inverse_whir_proof = open_at_prescribed_points(&inv_sess, &inv_queries, params)?;

    let proof = LogUpTableProof {
        table_name: table_name.to_string(),
        static_lut_table_idx,
        num_queries: queries.len(),
        query_vars,
        input_commit,
        inverse_commit,
        grand_sum: ef_to_u64_pair(sum_q),
        query_sum_proof,
        table_sum_proof,
        query_inv_zero_proof,
        table_inv_zero_proof,
        claimed_active_at_beta_q: ef_to_u64_pair(claimed_active_bq),
        claimed_m_at_beta_t: ef_to_u64_pair(claimed_m_bt),
        claimed_static_lut_eval: ef_to_u64_pair(static_lut_eval),
        input_whir_proof,
        inverse_whir_proof,
    };
    let static_opening = LogUpStaticLutOpening {
        static_lut_table_idx,
        point: r_t_zero,
        eval: static_lut_eval,
    };
    Ok((proof, static_opening))
}

/// Cryptographically verifies a `LogUpTableProof` (all sumchecks + both local WHIR openings)
/// and returns the `LogUpStaticLutOpening` that MUST be verified against the Phase 0 static LUT WHIR root.
pub fn verify_logup_table_proof(
    proof: &LogUpTableProof,
    params: &WhirParams,
    challenger: &mut PkntChallenger,
) -> Result<LogUpStaticLutOpening, PkntError> {
    params.validate()?;
    let min_vars = params.folding_factor as usize;
    if proof.query_vars < min_vars || proof.query_vars > 28 {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup.{}.shape", proof.table_name),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!("invalid LogUp query_vars {}", proof.query_vars),
        });
    }
    let table_vars = LUT_ENTRIES.trailing_zeros() as usize;
    observe_root(challenger, &proof.input_commit.root_bytes);
    let alpha = sample_ef(challenger);
    let zeta = sample_ef(challenger);
    observe_root(challenger, &proof.inverse_commit.root_bytes);

    let grand_sum = try_ef_from_u64_pair(proof.grand_sum.0, proof.grand_sum.1)?;
    let (r_q_sum, hq_at_q_sum) = verify_linear_sumcheck_arity(
        grand_sum,
        &proof.query_sum_proof,
        proof.query_vars,
        challenger,
        &format!("logup.{}.q_sum", proof.table_name),
    )?;
    let (r_t_sum, ht_at_t_sum) = verify_linear_sumcheck_arity(
        grand_sum,
        &proof.table_sum_proof,
        table_vars,
        challenger,
        &format!("logup.{}.t_sum", proof.table_name),
    )?;

    let beta_q = sample_ef_vec(challenger, proof.query_vars);
    let active_bq =
        try_ef_from_u64_pair(proof.claimed_active_at_beta_q.0, proof.claimed_active_at_beta_q.1)?;
    let (r_q_zero, eq_q_val, hq_at_q_zero, denom_q_at_q_zero) = verify_triple_sumcheck_arity(
        active_bq,
        &proof.query_inv_zero_proof,
        proof.query_vars,
        challenger,
        &format!("logup.{}.q_zero", proof.table_name),
    )?;
    if eq_point_eval(&r_q_zero, &beta_q) != eq_q_val {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup.{}.q_zero.eq", proof.table_name),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "query zero-check eq(r_q, beta_q) mismatch".into(),
        });
    }

    let beta_t = sample_ef_vec(challenger, table_vars);
    let m_bt = try_ef_from_u64_pair(proof.claimed_m_at_beta_t.0, proof.claimed_m_at_beta_t.1)?;
    let (r_t_zero, eq_t_val, ht_at_t_zero, denom_t_at_t_zero) = verify_triple_sumcheck_arity(
        m_bt,
        &proof.table_inv_zero_proof,
        table_vars,
        challenger,
        &format!("logup.{}.t_zero", proof.table_name),
    )?;
    if eq_point_eval(&r_t_zero, &beta_t) != eq_t_val {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup.{}.t_zero.eq", proof.table_name),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "table zero-check eq(r_t, beta_t) mismatch".into(),
        });
    }

    // Verify input WHIR commitment openings.
    let input_queries = vec![
        (0, r_q_zero.clone()),
        (1, r_q_zero.clone()),
        (2, beta_q),
        (3, beta_t),
    ];
    let in_evals =
        verify_at_prescribed_points(&proof.input_commit, &proof.input_whir_proof, &input_queries, params)?;
    let key_eval = in_evals[0];
    let val_eval = in_evals[1];
    let verified_active_bq = in_evals[2];
    let verified_m_bt = in_evals[3];

    if verified_active_bq != active_bq || verified_m_bt != m_bt {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup.{}.rhs", proof.table_name),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "LogUp zero-check RHS does not match WHIR-committed active_mask / multiplicities"
                .into(),
        });
    }

    let expected_denom_q = zeta - (key_eval + alpha * val_eval);
    if expected_denom_q != denom_q_at_q_zero {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup.{}.denom_q", proof.table_name),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "LogUp query denominator does not match WHIR-committed (key, val)".into(),
        });
    }

    let claimed_lut =
        try_ef_from_u64_pair(proof.claimed_static_lut_eval.0, proof.claimed_static_lut_eval.1)?;
    let idx_eval = eval_identity_index_mle(&r_t_zero);
    let expected_denom_t = zeta - (idx_eval + alpha * claimed_lut);
    if expected_denom_t != denom_t_at_t_zero {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup.{}.denom_t", proof.table_name),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "LogUp table denominator does not match (idx, static LUT)".into(),
        });
    }

    // Verify inverse WHIR commitment openings.
    let inv_queries = vec![
        (0, r_q_sum.clone()),
        (1, r_q_sum),
        (2, r_t_sum.clone()),
        (3, r_t_sum),
        (0, r_q_zero.clone()),
        (1, r_q_zero),
        (2, r_t_zero.clone()),
        (3, r_t_zero.clone()),
    ];
    let inv_evals =
        verify_at_prescribed_points(&proof.inverse_commit, &proof.inverse_whir_proof, &inv_queries, params)?;

    if combine_ef(inv_evals[0], inv_evals[1]) != hq_at_q_sum
        || combine_ef(inv_evals[2], inv_evals[3]) != ht_at_t_sum
        || combine_ef(inv_evals[4], inv_evals[5]) != hq_at_q_zero
        || combine_ef(inv_evals[6], inv_evals[7]) != ht_at_t_zero
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup.{}.inv_open", proof.table_name),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "LogUp inverse polynomial openings disagree with sumcheck terminals".into(),
        });
    }

    Ok(LogUpStaticLutOpening {
        static_lut_table_idx: proof.static_lut_table_idx,
        point: r_t_zero,
        eval: claimed_lut,
    })
}

/// Cryptographic opening claim emitted by `verify_logup_u16_range_bound` that MUST be checked
/// against the outer dynamic WHIR commitment at `dyn_table_idx`.
#[derive(Debug, Clone)]
pub struct LogUpDynColOpening {
    pub dyn_table_idx: usize,
    pub point: Vec<EF>,
    pub eval: EF,
}

/// Haböck LogUp 16-bit unsigned range proof (`q[i] in [0, 65535]`) bound directly to an
/// already-committed dynamic WHIR column `dyn_table_idx` (zero unbound copies!).
///
/// Table side uses the exact closed-form identity MLE `id~(r) = sum_b 2^(15-b) * r[b]`,
/// so the verifier checks membership in `{0, 1, ..., 65535}` without trusting any table blob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogUpU16RangeProof {
    pub label: String,
    pub dyn_table_idx: usize,
    pub query_vars: usize,
    /// WHIR commitment to the 65,536-entry multiplicity table `m[0..65536]`.
    pub mult_commit: WhirCommittedSet,
    /// WHIR commitment to `[hq_c0, hq_c1, ht_c0, ht_c1]`.
    pub inverse_commit: WhirCommittedSet,
    pub grand_sum: (u64, u64),
    pub query_sum_proof: LinearSumcheckProof,
    pub table_sum_proof: LinearSumcheckProof,
    /// Degree-3 zero-check: `sum_i eq(i, beta_q) * h_q[i] * (zeta - q[i]) == 1`.
    pub query_inv_zero_proof: TripleSumcheckProof,
    /// Degree-3 zero-check: `sum_j eq(j, beta_t) * h_t[j] * (zeta - j) == m~(beta_t)`.
    pub table_inv_zero_proof: TripleSumcheckProof,
    pub claimed_m_at_beta_t: (u64, u64),
    /// Claimed `q~(r_q_zero)` that the outer verifier MUST check against the dynamic WHIR root!
    pub claimed_dyn_col_eval: (u64, u64),
    pub mult_whir_proof: WhirOpeningProof,
    pub inverse_whir_proof: WhirOpeningProof,
}

/// Proves that EVERY entry of a power-of-two Goldilocks vector `col_values` (already committed
/// at `dyn_table_idx` in the outer dynamic WHIR commitment) lies in `{0, 1, ..., 65535}`.
pub fn prove_logup_u16_range_bound(
    label: &str,
    dyn_table_idx: usize,
    col_values: &[F],
    params: &WhirParams,
    challenger: &mut PkntChallenger,
) -> Result<(LogUpU16RangeProof, LogUpDynColOpening), PkntError> {
    let q_len = col_values.len();
    if !q_len.is_power_of_two() || q_len < (1usize << params.folding_factor) {
        return Err(PkntError::InvalidFixture(format!(
            "logup u16 range column `{label}` len {q_len} must be pow2 >= 2^fold"
        )));
    }
    let query_vars = q_len.trailing_zeros() as usize;
    let table_vars = LUT_ENTRIES.trailing_zeros() as usize; // 16

    // 1. Validate every entry is in [0, 65535] and count multiplicities.
    let mut mult_counts = vec![0_u64; LUT_ENTRIES];
    for (idx, &v) in col_values.iter().enumerate() {
        let raw = pknt_whir::goldilocks_to_u64(v);
        if raw >= LUT_ENTRIES as u64 {
            return Err(PkntError::Bw0Divergence {
                tap_id: format!("logup_u16.{label}"),
                layer_idx: 0,
                recurrence_step: 0,
                reason: format!("entry {idx} value {raw} outside u16 range [0, 65535]"),
            });
        }
        mult_counts[raw as usize] += 1;
    }
    let mult_f: Vec<F> = mult_counts.iter().map(|&m| F::from_u64(m)).collect();

    // 2. Commit multiplicities under Johnson-bound WHIR and observe root.
    let (mult_commit, mult_sess) =
        commit_multilinear_tables(&[mult_f.clone()], params, &format!("pknt-u16-mult-{label}"))?;
    observe_root(challenger, &mult_commit.root_bytes);

    // 3. Sample Fiat-Shamir pole `zeta` AFTER committing both `col_values` (in outer dyn commit) and `mult`.
    let zeta = sample_ef(challenger);

    // 4. Build rational inverse columns `h_q[i] = 1/(zeta - q[i])`, `h_t[j] = m[j]/(zeta - j)`.
    let mut denom_q = Vec::with_capacity(q_len);
    let mut h_q = Vec::with_capacity(q_len);
    for &v in col_values {
        let d = zeta - EF::from(v);
        denom_q.push(d);
        h_q.push(d.inverse());
    }

    let mut denom_t = Vec::with_capacity(LUT_ENTRIES);
    let mut h_t = Vec::with_capacity(LUT_ENTRIES);
    for j in 0..LUT_ENTRIES {
        let d = zeta - EF::from_u64(j as u64);
        denom_t.push(d);
        if mult_counts[j] == 0 {
            h_t.push(EF::ZERO);
        } else {
            h_t.push(EF::from(mult_f[j]) * d.inverse());
        }
    }

    let (hq_c0, hq_c1) = split_ef_vec(&h_q);
    let (ht_c0, ht_c1) = split_ef_vec(&h_t);
    let (inverse_commit, inv_sess) = commit_multilinear_tables(
        &[hq_c0, hq_c1, ht_c0, ht_c1],
        params,
        &format!("pknt-u16-inv-{label}"),
    )?;
    observe_root(challenger, &inverse_commit.root_bytes);

    // 5. Prove grand sum balance `sum_i h_q[i] == sum_j h_t[j]`.
    let (sum_q, r_q_sum, query_sum_proof) = prove_linear_sumcheck(h_q.clone(), challenger);
    let (sum_t, r_t_sum, table_sum_proof) = prove_linear_sumcheck(h_t.clone(), challenger);
    if sum_q != sum_t {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_u16.{label}.grand_sum"),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "u16 range LogUp rational grand sum mismatch".into(),
        });
    }

    // 6. Query inverse zero-check: `sum_i eq(i, beta_q) * h_q[i] * (zeta - q[i]) == 1`.
    let beta_q = sample_ef_vec(challenger, query_vars);
    let eq_bq = eq_evals_p3(&beta_q);
    let (claimed_one, r_q_zero, query_inv_zero_proof) =
        prove_triple_sumcheck(eq_bq, h_q, denom_q, challenger);
    if claimed_one != EF::ONE {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_u16.{label}.q_zero"),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "u16 range query zero-check failed to sum to 1".into(),
        });
    }

    // 7. Table inverse zero-check: `sum_j eq(j, beta_t) * h_t[j] * (zeta - j) == m~(beta_t)`.
    let beta_t = sample_ef_vec(challenger, table_vars);
    let eq_bt = eq_evals_p3(&beta_t);
    let (claimed_m_bt, r_t_zero, table_inv_zero_proof) =
        prove_triple_sumcheck(eq_bt, h_t, denom_t, challenger);

    let dyn_col_eval = pknt_whir::eval_multilinear_ext(col_values, &r_q_zero);

    // 8. Open mult_commit and inverse_commit via `p3-whir`.
    let mult_whir_proof = open_at_prescribed_points(&mult_sess, &[(0, beta_t)], params)?;
    let inv_queries = vec![
        (0, r_q_sum.clone()),
        (1, r_q_sum),
        (2, r_t_sum.clone()),
        (3, r_t_sum),
        (0, r_q_zero.clone()),
        (1, r_q_zero.clone()),
        (2, r_t_zero.clone()),
        (3, r_t_zero),
    ];
    let inverse_whir_proof = open_at_prescribed_points(&inv_sess, &inv_queries, params)?;

    let proof = LogUpU16RangeProof {
        label: label.to_string(),
        dyn_table_idx,
        query_vars,
        mult_commit,
        inverse_commit,
        grand_sum: ef_to_u64_pair(sum_q),
        query_sum_proof,
        table_sum_proof,
        query_inv_zero_proof,
        table_inv_zero_proof,
        claimed_m_at_beta_t: ef_to_u64_pair(claimed_m_bt),
        claimed_dyn_col_eval: ef_to_u64_pair(dyn_col_eval),
        mult_whir_proof,
        inverse_whir_proof,
    };
    let dyn_opening = LogUpDynColOpening {
        dyn_table_idx,
        point: r_q_zero,
        eval: dyn_col_eval,
    };
    Ok((proof, dyn_opening))
}

/// Cryptographically verifies a `LogUpU16RangeProof` and returns the `LogUpDynColOpening`
/// that the outer verifier MUST verify against the dynamic WHIR root!
pub fn verify_logup_u16_range_bound(
    proof: &LogUpU16RangeProof,
    expected_dyn_table_idx: usize,
    expected_query_vars: usize,
    params: &WhirParams,
    challenger: &mut PkntChallenger,
) -> Result<LogUpDynColOpening, PkntError> {
    params.validate()?;
    let min_vars = params.folding_factor as usize;
    if proof.dyn_table_idx != expected_dyn_table_idx
        || proof.query_vars != expected_query_vars
        || expected_query_vars < min_vars
        || expected_query_vars > 28
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_u16.{}.shape", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "u16 range proof table index or query_vars mismatch".into(),
        });
    }
    let table_vars = LUT_ENTRIES.trailing_zeros() as usize;
    observe_root(challenger, &proof.mult_commit.root_bytes);
    let zeta = sample_ef(challenger);
    observe_root(challenger, &proof.inverse_commit.root_bytes);

    let grand_sum = try_ef_from_u64_pair(proof.grand_sum.0, proof.grand_sum.1)?;
    let (r_q_sum, hq_at_q_sum) = verify_linear_sumcheck_arity(
        grand_sum,
        &proof.query_sum_proof,
        expected_query_vars,
        challenger,
        &format!("logup_u16.{}.q_sum", proof.label),
    )?;
    let (r_t_sum, ht_at_t_sum) = verify_linear_sumcheck_arity(
        grand_sum,
        &proof.table_sum_proof,
        table_vars,
        challenger,
        &format!("logup_u16.{}.t_sum", proof.label),
    )?;

    let beta_q = sample_ef_vec(challenger, proof.query_vars);
    let (r_q_zero, eq_q_val, hq_at_q_zero, denom_q_at_q_zero) = verify_triple_sumcheck_arity(
        EF::ONE,
        &proof.query_inv_zero_proof,
        expected_query_vars,
        challenger,
        &format!("logup_u16.{}.q_zero", proof.label),
    )?;
    if eq_point_eval(&r_q_zero, &beta_q) != eq_q_val {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_u16.{}.q_zero.eq", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "u16 query zero-check eq mismatch".into(),
        });
    }

    let beta_t = sample_ef_vec(challenger, table_vars);
    let m_bt = try_ef_from_u64_pair(proof.claimed_m_at_beta_t.0, proof.claimed_m_at_beta_t.1)?;
    let (r_t_zero, eq_t_val, ht_at_t_zero, denom_t_at_t_zero) = verify_triple_sumcheck_arity(
        m_bt,
        &proof.table_inv_zero_proof,
        table_vars,
        challenger,
        &format!("logup_u16.{}.t_zero", proof.label),
    )?;
    if eq_point_eval(&r_t_zero, &beta_t) != eq_t_val {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_u16.{}.t_zero.eq", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "u16 table zero-check eq mismatch".into(),
        });
    }

    // Check table denominator `zeta - id~(r_t_zero)` directly using closed-form identity MLE!
    let expected_denom_t = zeta - eval_identity_index_mle(&r_t_zero);
    if denom_t_at_t_zero != expected_denom_t {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_u16.{}.t_denom", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "u16 table denominator does not match zeta - id~(r_t_zero)".into(),
        });
    }

    // Check query denominator `zeta - claimed_dyn_col_eval` (dyn_col_eval will be opened from outer dynamic WHIR).
    let claimed_q = try_ef_from_u64_pair(proof.claimed_dyn_col_eval.0, proof.claimed_dyn_col_eval.1)?;
    if denom_q_at_q_zero != zeta - claimed_q {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_u16.{}.q_denom", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "u16 query denominator does not match zeta - q~(r_q_zero)".into(),
        });
    }

    // Verify multiplicity WHIR opening at beta_t
    let mult_evals =
        verify_at_prescribed_points(&proof.mult_commit, &proof.mult_whir_proof, &[(0, beta_t)], params)?;
    if mult_evals[0] != m_bt {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_u16.{}.mult_open", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "u16 multiplicity opening disagrees with table zero-check target".into(),
        });
    }

    // Verify inverse polynomial WHIR openings
    let inv_queries = vec![
        (0, r_q_sum.clone()),
        (1, r_q_sum),
        (2, r_t_sum.clone()),
        (3, r_t_sum),
        (0, r_q_zero.clone()),
        (1, r_q_zero.clone()),
        (2, r_t_zero.clone()),
        (3, r_t_zero),
    ];
    let inv_evals =
        verify_at_prescribed_points(&proof.inverse_commit, &proof.inverse_whir_proof, &inv_queries, params)?;
    if combine_ef(inv_evals[0], inv_evals[1]) != hq_at_q_sum
        || combine_ef(inv_evals[2], inv_evals[3]) != ht_at_t_sum
        || combine_ef(inv_evals[4], inv_evals[5]) != hq_at_q_zero
        || combine_ef(inv_evals[6], inv_evals[7]) != ht_at_t_zero
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_u16.{}.inv_open", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "u16 LogUp inverse polynomial openings disagree with sumcheck terminals".into(),
        });
    }

    Ok(LogUpDynColOpening {
        dyn_table_idx: proof.dyn_table_idx,
        point: r_q_zero,
        eval: claimed_q,
    })
}

/// Haböck LogUp shifted `k`-bit unsigned range proof (`(q[i] + shift_offset) in [0, 2^table_bits)`)
/// bound directly to an already-committed WHIR column `col_table_idx` (zero duplicate tables!).
///
/// Supports `table_bits in [folding_factor, 16]` (e.g. `u4` [0..15], `u8` [0..255], `u16` [0..65535])
/// and optional `shift_offset` (e.g. `32768` to range-check a signed `[-32768, 32767]` table directly).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogUpShiftedRangeProof {
    pub label: String,
    pub col_table_idx: usize,
    pub query_vars: usize,
    pub table_bits: usize,
    pub shift_offset: u64,
    /// WHIR commitment to the `2^table_bits`-entry multiplicity table `m[0..2^table_bits]`.
    pub mult_commit: WhirCommittedSet,
    /// WHIR commitment to `[hq_c0, hq_c1, ht_c0, ht_c1]`.
    pub inverse_commit: WhirCommittedSet,
    pub grand_sum: (u64, u64),
    pub query_sum_proof: LinearSumcheckProof,
    pub table_sum_proof: LinearSumcheckProof,
    /// Degree-3 zero-check: `sum_i eq(i, beta_q) * h_q[i] * (zeta - (q[i] + shift_offset)) == 1`.
    pub query_inv_zero_proof: TripleSumcheckProof,
    /// Degree-3 zero-check: `sum_j eq(j, beta_t) * h_t[j] * (zeta - j) == m~(beta_t)`.
    pub table_inv_zero_proof: TripleSumcheckProof,
    pub claimed_m_at_beta_t: (u64, u64),
    /// Claimed `q~(r_q_zero)` (UNSHIFTED!) that the outer verifier MUST check against its WHIR root!
    pub claimed_col_eval: (u64, u64),
    pub mult_whir_proof: WhirOpeningProof,
    pub inverse_whir_proof: WhirOpeningProof,
}

/// Proves that EVERY entry of a power-of-two Goldilocks vector `col_values` (already committed
/// at `col_table_idx` in an outer WHIR commitment) satisfies `(col[i] + shift_offset) in [0, 2^table_bits)`.
pub fn prove_logup_range_bound_shifted(
    label: &str,
    col_table_idx: usize,
    col_values: &[F],
    shift_offset: u64,
    table_bits: usize,
    params: &WhirParams,
    challenger: &mut PkntChallenger,
) -> Result<(LogUpShiftedRangeProof, LogUpDynColOpening), PkntError> {
    let min_bits = params.folding_factor as usize;
    if table_bits < min_bits || table_bits > 16 {
        return Err(PkntError::InvalidFixture(format!(
            "logup shifted range `{label}` table_bits={table_bits} must be in [{min_bits}, 16]"
        )));
    }
    let table_len = 1usize << table_bits;
    let q_len = col_values.len();
    if !q_len.is_power_of_two() || q_len < (1usize << min_bits) {
        return Err(PkntError::InvalidFixture(format!(
            "logup shifted range `{label}` len {q_len} must be pow2 >= 2^fold"
        )));
    }
    let query_vars = q_len.trailing_zeros() as usize;
    let shift_f = F::from_u64(shift_offset);

    // 1. Validate every shifted entry is in [0, table_len) and count multiplicities.
    let mut mult_counts = vec![0_u64; table_len];
    let mut shifted_vals = Vec::with_capacity(q_len);
    for (idx, &v) in col_values.iter().enumerate() {
        let sv = v + shift_f;
        let raw = pknt_whir::goldilocks_to_u64(sv);
        if raw >= table_len as u64 {
            return Err(PkntError::Bw0Divergence {
                tap_id: format!("logup_range.{label}"),
                layer_idx: 0,
                recurrence_step: 0,
                reason: format!(
                    "entry {idx} shifted value {raw} outside [0, {}) (shift={shift_offset})",
                    table_len
                ),
            });
        }
        mult_counts[raw as usize] += 1;
        shifted_vals.push(sv);
    }
    let mult_f: Vec<F> = mult_counts.iter().map(|&m| F::from_u64(m)).collect();

    // 2. Commit multiplicities under Johnson-bound WHIR and observe root.
    let (mult_commit, mult_sess) =
        commit_multilinear_tables(&[mult_f.clone()], params, &format!("pknt-rng-mult-{label}"))?;
    observe_root(challenger, &mult_commit.root_bytes);

    // 3. Sample Fiat-Shamir pole `zeta` AFTER committing both `col_values` and `mult`.
    let zeta = sample_ef(challenger);

    // 4. Build rational inverse columns `h_q[i] = 1/(zeta - (q[i] + shift))`, `h_t[j] = m[j]/(zeta - j)`.
    let mut denom_q = Vec::with_capacity(q_len);
    let mut h_q = Vec::with_capacity(q_len);
    for &sv in &shifted_vals {
        let d = zeta - EF::from(sv);
        denom_q.push(d);
        h_q.push(d.inverse());
    }

    let mut denom_t = Vec::with_capacity(table_len);
    let mut h_t = Vec::with_capacity(table_len);
    for j in 0..table_len {
        let d = zeta - EF::from_u64(j as u64);
        denom_t.push(d);
        if mult_counts[j] == 0 {
            h_t.push(EF::ZERO);
        } else {
            h_t.push(EF::from(mult_f[j]) * d.inverse());
        }
    }

    let (hq_c0, hq_c1) = split_ef_vec(&h_q);
    let (ht_c0, ht_c1) = split_ef_vec(&h_t);
    let (inverse_commit, inv_sess) = commit_multilinear_tables(
        &[hq_c0, hq_c1, ht_c0, ht_c1],
        params,
        &format!("pknt-rng-inv-{label}"),
    )?;
    observe_root(challenger, &inverse_commit.root_bytes);

    // 5. Prove grand sum balance `sum_i h_q[i] == sum_j h_t[j]`.
    let (sum_q, r_q_sum, query_sum_proof) = prove_linear_sumcheck(h_q.clone(), challenger);
    let (sum_t, r_t_sum, table_sum_proof) = prove_linear_sumcheck(h_t.clone(), challenger);
    if sum_q != sum_t {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_range.{label}.grand_sum"),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "shifted range LogUp rational grand sum mismatch".into(),
        });
    }

    // 6. Query inverse zero-check: `sum_i eq(i, beta_q) * h_q[i] * (zeta - (q[i] + shift)) == 1`.
    let beta_q = sample_ef_vec(challenger, query_vars);
    let eq_bq = eq_evals_p3(&beta_q);
    let (claimed_one, r_q_zero, query_inv_zero_proof) =
        prove_triple_sumcheck(eq_bq, h_q, denom_q, challenger);
    if claimed_one != EF::ONE {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_range.{label}.q_zero"),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "shifted range query zero-check failed to sum to 1".into(),
        });
    }

    // 7. Table inverse zero-check: `sum_j eq(j, beta_t) * h_t[j] * (zeta - j) == m~(beta_t)`.
    let beta_t = sample_ef_vec(challenger, table_bits);
    let eq_bt = eq_evals_p3(&beta_t);
    let (claimed_m_bt, r_t_zero, table_inv_zero_proof) =
        prove_triple_sumcheck(eq_bt, h_t, denom_t, challenger);

    // Evaluate UNSHIFTED column at `r_q_zero` so outer verifier opens `col_table_idx` directly!
    let col_eval = pknt_whir::eval_multilinear_ext(col_values, &r_q_zero);

    // 8. Open mult_commit and inverse_commit via `p3-whir`.
    let mult_whir_proof = open_at_prescribed_points(&mult_sess, &[(0, beta_t)], params)?;
    let inv_queries = vec![
        (0, r_q_sum.clone()),
        (1, r_q_sum),
        (2, r_t_sum.clone()),
        (3, r_t_sum),
        (0, r_q_zero.clone()),
        (1, r_q_zero.clone()),
        (2, r_t_zero.clone()),
        (3, r_t_zero),
    ];
    let inverse_whir_proof = open_at_prescribed_points(&inv_sess, &inv_queries, params)?;

    let proof = LogUpShiftedRangeProof {
        label: label.to_string(),
        col_table_idx,
        query_vars,
        table_bits,
        shift_offset,
        mult_commit,
        inverse_commit,
        grand_sum: ef_to_u64_pair(sum_q),
        query_sum_proof,
        table_sum_proof,
        query_inv_zero_proof,
        table_inv_zero_proof,
        claimed_m_at_beta_t: ef_to_u64_pair(claimed_m_bt),
        claimed_col_eval: ef_to_u64_pair(col_eval),
        mult_whir_proof,
        inverse_whir_proof,
    };
    let col_opening = LogUpDynColOpening {
        dyn_table_idx: col_table_idx,
        point: r_q_zero,
        eval: col_eval,
    };
    Ok((proof, col_opening))
}

/// Cryptographically verifies a `LogUpShiftedRangeProof` and returns the unshifted column
/// opening claim that MUST be verified against the outer WHIR root at `expected_col_table_idx`.
pub fn verify_logup_range_bound_shifted(
    proof: &LogUpShiftedRangeProof,
    expected_col_table_idx: usize,
    expected_query_vars: usize,
    expected_shift_offset: u64,
    expected_table_bits: usize,
    params: &WhirParams,
    challenger: &mut PkntChallenger,
) -> Result<LogUpDynColOpening, PkntError> {
    params.validate()?;
    let min_bits = params.folding_factor as usize;
    if proof.col_table_idx != expected_col_table_idx
        || proof.query_vars != expected_query_vars
        || proof.shift_offset != expected_shift_offset
        || proof.table_bits != expected_table_bits
        || expected_query_vars < min_bits
        || expected_query_vars > 28
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_range.{}.shape", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "shifted range proof table_idx / query_vars / shift / table_bits mismatch".into(),
        });
    }
    if expected_table_bits < min_bits || expected_table_bits > 16 {
        return Err(PkntError::InvalidFixture("invalid shifted range table_bits".into()));
    }

    observe_root(challenger, &proof.mult_commit.root_bytes);
    let zeta = sample_ef(challenger);
    observe_root(challenger, &proof.inverse_commit.root_bytes);

    let grand_sum = try_ef_from_u64_pair(proof.grand_sum.0, proof.grand_sum.1)?;
    let (r_q_sum, hq_at_q_sum) = verify_linear_sumcheck_arity(
        grand_sum,
        &proof.query_sum_proof,
        expected_query_vars,
        challenger,
        &format!("logup_range.{}.q_sum", proof.label),
    )?;
    let (r_t_sum, ht_at_t_sum) = verify_linear_sumcheck_arity(
        grand_sum,
        &proof.table_sum_proof,
        expected_table_bits,
        challenger,
        &format!("logup_range.{}.t_sum", proof.label),
    )?;

    let beta_q = sample_ef_vec(challenger, proof.query_vars);
    let (r_q_zero, eq_q_val, hq_at_q_zero, denom_q_at_q_zero) = verify_triple_sumcheck_arity(
        EF::ONE,
        &proof.query_inv_zero_proof,
        expected_query_vars,
        challenger,
        &format!("logup_range.{}.q_zero", proof.label),
    )?;
    if eq_point_eval(&r_q_zero, &beta_q) != eq_q_val {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_range.{}.q_zero.eq", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "shifted range query zero-check eq mismatch".into(),
        });
    }

    let beta_t = sample_ef_vec(challenger, expected_table_bits);
    let m_bt = try_ef_from_u64_pair(proof.claimed_m_at_beta_t.0, proof.claimed_m_at_beta_t.1)?;
    let (r_t_zero, eq_t_val, ht_at_t_zero, denom_t_at_t_zero) = verify_triple_sumcheck_arity(
        m_bt,
        &proof.table_inv_zero_proof,
        expected_table_bits,
        challenger,
        &format!("logup_range.{}.t_zero", proof.label),
    )?;
    if eq_point_eval(&r_t_zero, &beta_t) != eq_t_val {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_range.{}.t_zero.eq", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "shifted range table zero-check eq mismatch".into(),
        });
    }

    // Check table denominator `zeta - id~(r_t_zero)` directly via closed-form identity MLE!
    let expected_denom_t = zeta - eval_identity_index_mle(&r_t_zero);
    if denom_t_at_t_zero != expected_denom_t {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_range.{}.t_denom", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "shifted range table denominator != zeta - id~(r_t_zero)".into(),
        });
    }

    // Check query denominator `zeta - (claimed_q + shift_offset)`!
    let claimed_q = try_ef_from_u64_pair(proof.claimed_col_eval.0, proof.claimed_col_eval.1)?;
    let expected_denom_q = zeta - (claimed_q + EF::from_u64(expected_shift_offset));
    if denom_q_at_q_zero != expected_denom_q {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_range.{}.q_denom", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "shifted range query denominator != zeta - (q~(r_q_zero) + shift_offset)".into(),
        });
    }

    // Verify multiplicity WHIR opening at beta_t
    let mult_evals =
        verify_at_prescribed_points(&proof.mult_commit, &proof.mult_whir_proof, &[(0, beta_t)], params)?;
    if mult_evals[0] != m_bt {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_range.{}.mult_open", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "shifted range multiplicity opening disagrees with table zero-check target".into(),
        });
    }

    // Verify inverse polynomial WHIR openings
    let inv_queries = vec![
        (0, r_q_sum.clone()),
        (1, r_q_sum),
        (2, r_t_sum.clone()),
        (3, r_t_sum),
        (0, r_q_zero.clone()),
        (1, r_q_zero.clone()),
        (2, r_t_zero.clone()),
        (3, r_t_zero),
    ];
    let inv_evals =
        verify_at_prescribed_points(&proof.inverse_commit, &proof.inverse_whir_proof, &inv_queries, params)?;
    if combine_ef(inv_evals[0], inv_evals[1]) != hq_at_q_sum
        || combine_ef(inv_evals[2], inv_evals[3]) != ht_at_t_sum
        || combine_ef(inv_evals[4], inv_evals[5]) != hq_at_q_zero
        || combine_ef(inv_evals[6], inv_evals[7]) != ht_at_t_zero
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: format!("logup_range.{}.inv_open", proof.label),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "shifted range inverse openings disagree with sumcheck terminals".into(),
        });
    }

    Ok(LogUpDynColOpening {
        dyn_table_idx: proof.col_table_idx,
        point: r_q_zero,
        eval: claimed_q,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pknt_whir::new_p3_challenger;

    #[test]
    fn logup_proves_valid_lut_queries_and_rejects_forged_entry() {
        let params = WhirParams::johnson_100bit();
        let table: Vec<i16> = (0..LUT_ENTRIES)
            .map(|i| (((i * 13) % 8192) as i32 - 4096) as i16)
            .collect();
        let table_f: Vec<F> = table
            .iter()
            .map(|&v| goldilocks_from_i64(i64::from(v)))
            .collect();
        let (static_commit, static_sess) =
            commit_multilinear_tables(&[table_f], &params, "test-lut-static").unwrap();

        let queries: Vec<(u16, i16)> = (0..256)
            .map(|i| {
                let k = ((i * 257 + 19) % LUT_ENTRIES) as u16;
                (k, table[k as usize])
            })
            .collect();

        let mut p_chal = new_p3_challenger(b"logup-test");
        let (proof, static_open) =
            prove_logup_table("silu_q4_12", 0, &table, &queries, &params, &mut p_chal).unwrap();
        let static_whir_proof = open_at_prescribed_points(
            &static_sess,
            &[(0, static_open.point.clone())],
            &params,
        )
        .unwrap();

        // Honest verification passes
        let mut v_chal = new_p3_challenger(b"logup-test");
        let v_static_open = verify_logup_table_proof(&proof, &params, &mut v_chal).unwrap();
        let verified_lut = verify_at_prescribed_points(
            &static_commit,
            &static_whir_proof,
            &[(0, v_static_open.point)],
            &params,
        )
        .unwrap();
        assert_eq!(verified_lut[0], v_static_open.eval);

        // Tamper 1: prover tries to prove a forged query value -> rejected at witness/prover time
        let mut forged = queries.clone();
        forged[0].1 = forged[0].1.wrapping_add(1);
        let mut bad_p = new_p3_challenger(b"logup-test");
        assert!(prove_logup_table("silu_q4_12", 0, &table, &forged, &params, &mut bad_p).is_err());

        // Tamper 2: mutate grand sum in proof -> verifier rejects
        let mut bad_proof = proof.clone();
        bad_proof.grand_sum.0 = bad_proof.grand_sum.0.wrapping_add(1);
        let mut bad_v = new_p3_challenger(b"logup-test");
        assert!(verify_logup_table_proof(&bad_proof, &params, &mut bad_v).is_err());

        // Tamper 3: truncated sumcheck arity (num_vars = 0 bypass attack) -> verifier rejects
        let mut zero_arity = proof.clone();
        zero_arity.query_sum_proof = LinearSumcheckProof {
            num_vars: 0,
            rounds: vec![],
            final_eval: zero_arity.grand_sum,
        };
        let mut bad_v3 = new_p3_challenger(b"logup-test");
        assert!(verify_logup_table_proof(&zero_arity, &params, &mut bad_v3).is_err());
    }

    #[test]
    fn logup_u16_range_rejects_zero_arity_sumcheck_bypass() {
        let params = WhirParams::johnson_100bit();
        let valid_col: Vec<F> = (0..16_u64).map(F::from_u64).collect();
        let mut p_ch = new_p3_challenger(b"logup-u16-arity-test");
        let (proof, _) = prove_logup_u16_range_bound("rng", 0, &valid_col, &params, &mut p_ch).unwrap();

        let mut v_ch = new_p3_challenger(b"logup-u16-arity-test");
        assert!(verify_logup_u16_range_bound(&proof, 0, 4, &params, &mut v_ch).is_ok());

        // Truncate query_sum_proof to num_vars = 0 -> MUST fail closed
        let mut bad = proof.clone();
        bad.query_sum_proof = LinearSumcheckProof {
            num_vars: 0,
            rounds: vec![],
            final_eval: bad.grand_sum,
        };
        let mut bad_ch = new_p3_challenger(b"logup-u16-arity-test");
        assert!(verify_logup_u16_range_bound(&bad, 0, 4, &params, &mut bad_ch).is_err());
    }
}
