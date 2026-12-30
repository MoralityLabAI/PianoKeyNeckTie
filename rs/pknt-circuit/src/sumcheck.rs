//! Multilinear sumcheck gadgets over Goldilocks `F_{p^2}` (`p3-goldilocks` + `p3-challenger`),
//! including the unified `FactoredMatMul` gadget serving both VPD rank-one factors `(U, V)`
//! and Tinker KL0 LoRA adapters `(A, B)`.

use p3_challenger::{CanObserve, CanSample};
use p3_field::{BasedVectorSpace, Field, PrimeCharacteristicRing};
use pknt_ir::PkntError;
use pknt_whir::{ef_from_u64_pair, ef_to_u64_pair, try_ef_from_u64_pair, PkntChallenger, EF, F};
use serde::{Deserialize, Serialize};

const MAX_SUMCHECK_VARS: usize = 30;

/// Evaluates `eq(x, r)` for all `x in {0, 1}^n` in MSB-first hypercube order.
pub fn eq_evals_p3(point: &[EF]) -> Vec<EF> {
    let mut evals = vec![EF::ONE];
    for &r_i in point {
        let one_minus_r = EF::ONE - r_i;
        let mut next = Vec::with_capacity(evals.len() * 2);
        for &e in &evals {
            next.push(e * one_minus_r);
            next.push(e * r_i);
        }
        evals = next;
    }
    evals
}

/// Evaluates scalar `eq(a, b) = prod_i (a_i * b_i + (1 - a_i) * (1 - b_i))`.
pub fn eq_point_eval(a: &[EF], b: &[EF]) -> EF {
    assert_eq!(a.len(), b.len());
    let mut acc = EF::ONE;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        acc *= ai * bi + (EF::ONE - ai) * (EF::ONE - bi);
    }
    acc
}

/// Observes a single `EF` element into the Plonky3 `PkntChallenger`.
#[inline]
pub fn observe_ef(challenger: &mut PkntChallenger, val: EF) {
    let coeffs: &[F] = val.as_basis_coefficients_slice();
    challenger.observe(coeffs[0]);
    challenger.observe(coeffs[1]);
}

/// Samples a single `EF` challenge from the Plonky3 `PkntChallenger`.
#[inline]
pub fn sample_ef(challenger: &mut PkntChallenger) -> EF {
    let c0: F = challenger.sample();
    let c1: F = challenger.sample();
    EF::from_basis_coefficients_slice(&[c0, c1]).expect("degree-2 basis slice")
}

/// Samples `n` `EF` challenges from `PkntChallenger`.
pub fn sample_ef_vec(challenger: &mut PkntChallenger, n: usize) -> Vec<EF> {
    (0..n).map(|_| sample_ef(challenger)).collect()
}

/// Lagrange interpolation of a degree-1 polynomial given `(g(0), g(1))` at `x`.
#[inline]
pub fn eval_deg1_at(g0: EF, g1: EF, x: EF) -> EF {
    g0 + (g1 - g0) * x
}

/// Lagrange interpolation of a degree-2 polynomial given `(g(0), g(1), g(2))` at `x`.
#[inline]
pub fn eval_deg2_at(g0: EF, g1: EF, g2: EF, x: EF) -> EF {
    let one = EF::ONE;
    let two = EF::from_u64(2);
    let inv2 = two.inverse();
    let l0 = (x - one) * (x - two) * inv2;
    let l1 = -x * (x - two);
    let l2 = x * (x - one) * inv2;
    g0 * l0 + g1 * l1 + g2 * l2
}

/// Lagrange interpolation of a degree-3 polynomial given `(g(0), g(1), g(2), g(3))` at `x`.
#[inline]
pub fn eval_deg3_at(g0: EF, g1: EF, g2: EF, g3: EF, x: EF) -> EF {
    let one = EF::ONE;
    let two = EF::from_u64(2);
    let three = EF::from_u64(3);
    let inv2 = two.inverse();
    let inv6 = EF::from_u64(6).inverse();

    let l0 = -(x - one) * (x - two) * (x - three) * inv6;
    let l1 = x * (x - two) * (x - three) * inv2;
    let l2 = -x * (x - one) * (x - three) * inv2;
    let l3 = x * (x - one) * (x - two) * inv6;
    g0 * l0 + g1 * l1 + g2 * l2 + g3 * l3
}

/// Serializable degree-1 linear sumcheck proof for `sum_{x in {0,1}^n} f(x) = claim`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinearSumcheckProof {
    pub num_vars: usize,
    /// Per-round `(g(0), g(1))` evaluations.
    pub rounds: Vec<[(u64, u64); 2]>,
    /// Final evaluation `f(r)`.
    pub final_eval: (u64, u64),
}

/// Proves `sum_x f(x) = claimed_sum` over `2^num_vars` evaluations (MSB-first folding).
pub fn prove_linear_sumcheck(
    mut f: Vec<EF>,
    challenger: &mut PkntChallenger,
) -> (EF, Vec<EF>, LinearSumcheckProof) {
    assert!(f.len().is_power_of_two(), "linear sumcheck requires power-of-two len");
    let num_vars = f.len().trailing_zeros() as usize;
    let claimed_sum: EF = f.iter().copied().sum();
    observe_ef(challenger, claimed_sum);

    let mut rounds = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    for _ in 0..num_vars {
        let half = f.len() / 2;
        let mut g0 = EF::ZERO;
        let mut g1 = EF::ZERO;
        for i in 0..half {
            g0 += f[i];
            g1 += f[i + half];
        }
        observe_ef(challenger, g0);
        observe_ef(challenger, g1);
        rounds.push([ef_to_u64_pair(g0), ef_to_u64_pair(g1)]);

        let r = sample_ef(challenger);
        challenges.push(r);
        let one_minus_r = EF::ONE - r;
        let mut next = Vec::with_capacity(half);
        for i in 0..half {
            next.push(f[i] * one_minus_r + f[i + half] * r);
        }
        f = next;
    }

    let proof = LinearSumcheckProof {
        num_vars,
        rounds,
        final_eval: ef_to_u64_pair(f[0]),
    };
    (claimed_sum, challenges, proof)
}

/// Verifies a `LinearSumcheckProof`, returning `(challenges, final_eval)`.
pub fn verify_linear_sumcheck(
    claimed_sum: EF,
    proof: &LinearSumcheckProof,
    challenger: &mut PkntChallenger,
    label: &str,
) -> Result<(Vec<EF>, EF), PkntError> {
    if proof.num_vars > MAX_SUMCHECK_VARS || proof.rounds.len() != proof.num_vars {
        return Err(PkntError::Bw0Divergence {
            tap_id: label.into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "linear sumcheck round count mismatch or exceeds bound".into(),
        });
    }
    observe_ef(challenger, claimed_sum);
    let mut running = claimed_sum;
    let mut challenges = Vec::with_capacity(proof.num_vars);

    for (round_idx, &[p0, p1]) in proof.rounds.iter().enumerate() {
        let g0 = try_ef_from_u64_pair(p0.0, p0.1)?;
        let g1 = try_ef_from_u64_pair(p1.0, p1.1)?;
        if g0 + g1 != running {
            return Err(PkntError::Bw0Divergence {
                tap_id: label.into(),
                layer_idx: 0,
                recurrence_step: round_idx as u32,
                reason: format!("linear sumcheck round {round_idx} sum check failed"),
            });
        }
        observe_ef(challenger, g0);
        observe_ef(challenger, g1);
        let r = sample_ef(challenger);
        challenges.push(r);
        running = eval_deg1_at(g0, g1, r);
    }

    let final_eval = try_ef_from_u64_pair(proof.final_eval.0, proof.final_eval.1)?;
    if final_eval != running {
        return Err(PkntError::Bw0Divergence {
            tap_id: label.into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "linear sumcheck terminal evaluation mismatch".into(),
        });
    }
    Ok((challenges, final_eval))
}

/// Verifies a `LinearSumcheckProof` and enforces exact variable arity `expected_vars`.
pub fn verify_linear_sumcheck_arity(
    claimed_sum: EF,
    proof: &LinearSumcheckProof,
    expected_vars: usize,
    challenger: &mut PkntChallenger,
    label: &str,
) -> Result<(Vec<EF>, EF), PkntError> {
    if proof.num_vars != expected_vars {
        return Err(PkntError::Bw0Divergence {
            tap_id: label.into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!(
                "linear sumcheck arity {} != expected {}",
                proof.num_vars, expected_vars
            ),
        });
    }
    verify_linear_sumcheck(claimed_sum, proof, challenger, label)
}

/// Serializable degree-2 product sumcheck proof for `sum_x f(x) * g(x) = claim`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductSumcheckProof {
    pub num_vars: usize,
    /// Per-round `(g(0), g(1), g(2))` evaluations.
    pub rounds: Vec<[(u64, u64); 3]>,
    pub final_f: (u64, u64),
    pub final_g: (u64, u64),
}

/// Proves `sum_{x in {0,1}^n} f(x) * g(x) = claimed_sum`.
pub fn prove_product_sumcheck(
    mut f: Vec<EF>,
    mut g: Vec<EF>,
    challenger: &mut PkntChallenger,
) -> (EF, Vec<EF>, ProductSumcheckProof) {
    assert_eq!(f.len(), g.len());
    assert!(f.len().is_power_of_two());
    let num_vars = f.len().trailing_zeros() as usize;
    let claimed_sum: EF = f.iter().zip(g.iter()).map(|(&a, &b)| a * b).sum();
    observe_ef(challenger, claimed_sum);

    let mut rounds = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    for _ in 0..num_vars {
        let half = f.len() / 2;
        let mut s0 = EF::ZERO;
        let mut s1 = EF::ZERO;
        let mut s2 = EF::ZERO;
        for i in 0..half {
            let f0 = f[i];
            let f1 = f[i + half];
            let g0 = g[i];
            let g1 = g[i + half];
            let f2 = f1 + f1 - f0;
            let g2 = g1 + g1 - g0;
            s0 += f0 * g0;
            s1 += f1 * g1;
            s2 += f2 * g2;
        }
        observe_ef(challenger, s0);
        observe_ef(challenger, s1);
        observe_ef(challenger, s2);
        rounds.push([ef_to_u64_pair(s0), ef_to_u64_pair(s1), ef_to_u64_pair(s2)]);

        let r = sample_ef(challenger);
        challenges.push(r);
        let one_minus_r = EF::ONE - r;
        let mut next_f = Vec::with_capacity(half);
        let mut next_g = Vec::with_capacity(half);
        for i in 0..half {
            next_f.push(f[i] * one_minus_r + f[i + half] * r);
            next_g.push(g[i] * one_minus_r + g[i + half] * r);
        }
        f = next_f;
        g = next_g;
    }

    let proof = ProductSumcheckProof {
        num_vars,
        rounds,
        final_f: ef_to_u64_pair(f[0]),
        final_g: ef_to_u64_pair(g[0]),
    };
    (claimed_sum, challenges, proof)
}

/// Verifies a `ProductSumcheckProof`, returning `(challenges, final_f, final_g)`.
pub fn verify_product_sumcheck(
    claimed_sum: EF,
    proof: &ProductSumcheckProof,
    challenger: &mut PkntChallenger,
    label: &str,
) -> Result<(Vec<EF>, EF, EF), PkntError> {
    if proof.num_vars > MAX_SUMCHECK_VARS || proof.rounds.len() != proof.num_vars {
        return Err(PkntError::Bw0Divergence {
            tap_id: label.into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "product sumcheck round count mismatch or exceeds bound".into(),
        });
    }
    observe_ef(challenger, claimed_sum);
    let mut running = claimed_sum;
    let mut challenges = Vec::with_capacity(proof.num_vars);

    for (round_idx, &[p0, p1, p2]) in proof.rounds.iter().enumerate() {
        let s0 = try_ef_from_u64_pair(p0.0, p0.1)?;
        let s1 = try_ef_from_u64_pair(p1.0, p1.1)?;
        let s2 = try_ef_from_u64_pair(p2.0, p2.1)?;
        if s0 + s1 != running {
            return Err(PkntError::Bw0Divergence {
                tap_id: label.into(),
                layer_idx: 0,
                recurrence_step: round_idx as u32,
                reason: format!("product sumcheck round {round_idx} sum check failed"),
            });
        }
        observe_ef(challenger, s0);
        observe_ef(challenger, s1);
        observe_ef(challenger, s2);
        let r = sample_ef(challenger);
        challenges.push(r);
        running = eval_deg2_at(s0, s1, s2, r);
    }

    let final_f = try_ef_from_u64_pair(proof.final_f.0, proof.final_f.1)?;
    let final_g = try_ef_from_u64_pair(proof.final_g.0, proof.final_g.1)?;
    if final_f * final_g != running {
        return Err(PkntError::Bw0Divergence {
            tap_id: label.into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "product sumcheck terminal identity f(r)*g(r) != claim".into(),
        });
    }
    Ok((challenges, final_f, final_g))
}

/// Verifies a `ProductSumcheckProof` and enforces exact variable arity `expected_vars`.
pub fn verify_product_sumcheck_arity(
    claimed_sum: EF,
    proof: &ProductSumcheckProof,
    expected_vars: usize,
    challenger: &mut PkntChallenger,
    label: &str,
) -> Result<(Vec<EF>, EF, EF), PkntError> {
    if proof.num_vars != expected_vars {
        return Err(PkntError::Bw0Divergence {
            tap_id: label.into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!(
                "product sumcheck arity {} != expected {}",
                proof.num_vars, expected_vars
            ),
        });
    }
    verify_product_sumcheck(claimed_sum, proof, challenger, label)
}

/// Serializable degree-3 triple-product sumcheck proof for `sum_x a(x) * b(x) * c(x) = claim`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TripleSumcheckProof {
    pub num_vars: usize,
    /// Per-round `(g(0), g(1), g(2), g(3))` evaluations.
    pub rounds: Vec<[(u64, u64); 4]>,
    pub final_a: (u64, u64),
    pub final_b: (u64, u64),
    pub final_c: (u64, u64),
}

/// Proves `sum_{x in {0,1}^n} a(x) * b(x) * c(x) = claimed_sum`.
pub fn prove_triple_sumcheck(
    mut a: Vec<EF>,
    mut b: Vec<EF>,
    mut c: Vec<EF>,
    challenger: &mut PkntChallenger,
) -> (EF, Vec<EF>, TripleSumcheckProof) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    assert!(a.len().is_power_of_two());
    let num_vars = a.len().trailing_zeros() as usize;
    let claimed_sum: EF = a
        .iter()
        .zip(b.iter())
        .zip(c.iter())
        .map(|((&x, &y), &z)| x * y * z)
        .sum();
    observe_ef(challenger, claimed_sum);

    let mut rounds = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    for _ in 0..num_vars {
        let half = a.len() / 2;
        let mut s0 = EF::ZERO;
        let mut s1 = EF::ZERO;
        let mut s2 = EF::ZERO;
        let mut s3 = EF::ZERO;
        for i in 0..half {
            let a0 = a[i];
            let a1 = a[i + half];
            let da = a1 - a0;
            let a2 = a1 + da;
            let a3 = a2 + da;

            let b0 = b[i];
            let b1 = b[i + half];
            let db = b1 - b0;
            let b2 = b1 + db;
            let b3 = b2 + db;

            let c0 = c[i];
            let c1 = c[i + half];
            let dc = c1 - c0;
            let c2 = c1 + dc;
            let c3 = c2 + dc;

            s0 += a0 * b0 * c0;
            s1 += a1 * b1 * c1;
            s2 += a2 * b2 * c2;
            s3 += a3 * b3 * c3;
        }
        observe_ef(challenger, s0);
        observe_ef(challenger, s1);
        observe_ef(challenger, s2);
        observe_ef(challenger, s3);
        rounds.push([
            ef_to_u64_pair(s0),
            ef_to_u64_pair(s1),
            ef_to_u64_pair(s2),
            ef_to_u64_pair(s3),
        ]);

        let r = sample_ef(challenger);
        challenges.push(r);
        let one_minus_r = EF::ONE - r;
        let mut next_a = Vec::with_capacity(half);
        let mut next_b = Vec::with_capacity(half);
        let mut next_c = Vec::with_capacity(half);
        for i in 0..half {
            next_a.push(a[i] * one_minus_r + a[i + half] * r);
            next_b.push(b[i] * one_minus_r + b[i + half] * r);
            next_c.push(c[i] * one_minus_r + c[i + half] * r);
        }
        a = next_a;
        b = next_b;
        c = next_c;
    }

    let proof = TripleSumcheckProof {
        num_vars,
        rounds,
        final_a: ef_to_u64_pair(a[0]),
        final_b: ef_to_u64_pair(b[0]),
        final_c: ef_to_u64_pair(c[0]),
    };
    (claimed_sum, challenges, proof)
}

/// Verifies a `TripleSumcheckProof`, returning `(challenges, final_a, final_b, final_c)`.
pub fn verify_triple_sumcheck(
    claimed_sum: EF,
    proof: &TripleSumcheckProof,
    challenger: &mut PkntChallenger,
    label: &str,
) -> Result<(Vec<EF>, EF, EF, EF), PkntError> {
    if proof.num_vars > MAX_SUMCHECK_VARS || proof.rounds.len() != proof.num_vars {
        return Err(PkntError::Bw0Divergence {
            tap_id: label.into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "triple sumcheck round count mismatch or exceeds bound".into(),
        });
    }
    observe_ef(challenger, claimed_sum);
    let mut running = claimed_sum;
    let mut challenges = Vec::with_capacity(proof.num_vars);

    for (round_idx, &[p0, p1, p2, p3]) in proof.rounds.iter().enumerate() {
        let s0 = try_ef_from_u64_pair(p0.0, p0.1)?;
        let s1 = try_ef_from_u64_pair(p1.0, p1.1)?;
        let s2 = try_ef_from_u64_pair(p2.0, p2.1)?;
        let s3 = try_ef_from_u64_pair(p3.0, p3.1)?;
        if s0 + s1 != running {
            return Err(PkntError::Bw0Divergence {
                tap_id: label.into(),
                layer_idx: 0,
                recurrence_step: round_idx as u32,
                reason: format!("triple sumcheck round {round_idx} sum check failed"),
            });
        }
        observe_ef(challenger, s0);
        observe_ef(challenger, s1);
        observe_ef(challenger, s2);
        observe_ef(challenger, s3);
        let r = sample_ef(challenger);
        challenges.push(r);
        running = eval_deg3_at(s0, s1, s2, s3, r);
    }

    let final_a = try_ef_from_u64_pair(proof.final_a.0, proof.final_a.1)?;
    let final_b = try_ef_from_u64_pair(proof.final_b.0, proof.final_b.1)?;
    let final_c = try_ef_from_u64_pair(proof.final_c.0, proof.final_c.1)?;
    if final_a * final_b * final_c != running {
        return Err(PkntError::Bw0Divergence {
            tap_id: label.into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "triple sumcheck terminal identity a(r)*b(r)*c(r) != claim".into(),
        });
    }
    Ok((challenges, final_a, final_b, final_c))
}

/// Verifies a `TripleSumcheckProof` and enforces exact variable arity `expected_vars`.
pub fn verify_triple_sumcheck_arity(
    claimed_sum: EF,
    proof: &TripleSumcheckProof,
    expected_vars: usize,
    challenger: &mut PkntChallenger,
    label: &str,
) -> Result<(Vec<EF>, EF, EF, EF), PkntError> {
    if proof.num_vars != expected_vars {
        return Err(PkntError::Bw0Divergence {
            tap_id: label.into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!(
                "triple sumcheck arity {} != expected {}",
                proof.num_vars, expected_vars
            ),
        });
    }
    verify_triple_sumcheck(claimed_sum, proof, challenger, label)
}

/// Unified `FactoredMatMul` sumcheck proof for:
/// `C[r, c] = sum_b X[r, b] * V[c, b]` and `Y[r, a] = sum_c M[r, c] * C[r, c] * U[c, a]`.
///
/// Serves both Goodfire VPD rank-one factors `(U, V)` (active `S`, complement `Sbar`, or
/// ablated suffix with per-row PGD mask and forced `s_Delta = 0`) and Tinker KL0 LoRA `(A, B)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactoredMatMulProof {
    pub label: String,
    pub n_rows: usize,
    pub n_in: usize,
    pub n_rank: usize,
    pub n_out: usize,
    /// Outer contraction sumcheck over `(r, c)`:
    /// `Y~(r_row, r_out) = sum_{r, c} (eq(r, r_row) * U~(c, r_out)) * M[r, c] * C[r, c]`.
    pub outer_sumcheck: TripleSumcheckProof,
    /// Inner contraction sumcheck over `b`:
    /// `C~(r', c') = sum_b X~(r', b) * V~(c', b)`.
    pub inner_sumcheck: ProductSumcheckProof,
    /// Claimed `Y~(r_row, r_out)` to be checked against dynamic WHIR commitment.
    pub claimed_y: (u64, u64),
    /// Claimed `U~(c', r_out)` to be checked against static WHIR commitment.
    pub claimed_u: (u64, u64),
}

/// Evaluation claims emitted by `verify_factored_matmul` that MUST be verified against WHIR roots.
#[derive(Debug, Clone)]
pub struct FactoredMatMulOpenings {
    /// Dynamic point `(r_row || r_out)` for `Y`.
    pub y_point: Vec<EF>,
    pub y_eval: EF,
    /// Dynamic point `(r' || c')` for `C`.
    pub c_point: Vec<EF>,
    pub c_eval: EF,
    /// Dynamic point `(r' || r_b)` for `X`.
    pub x_point: Vec<EF>,
    pub x_eval: EF,
    /// Static point `(c' || r_out)` for `U`.
    pub u_point: Vec<EF>,
    pub u_eval: EF,
    /// Static point `(c' || r_b)` for `V`.
    pub v_point: Vec<EF>,
    pub v_eval: EF,
    /// Challenge point `(r' || c')` where mask `M~` must match `m_eval`.
    pub m_point: Vec<EF>,
    pub m_eval: EF,
}

/// Pads a row-major `rows x cols` matrix to `2^n_rows x 2^n_cols` (zero-padded).
pub fn pad_matrix_pow2(mat: &[F], rows: usize, cols: usize) -> (Vec<F>, usize, usize) {
    assert_eq!(mat.len(), rows * cols);
    let p_rows = rows.max(1).next_power_of_two();
    let p_cols = cols.max(1).next_power_of_two();
    let mut out = vec![F::ZERO; p_rows * p_cols];
    for r in 0..rows {
        out[r * p_cols..r * p_cols + cols].copy_from_slice(&mat[r * cols..(r + 1) * cols]);
    }
    (
        out,
        p_rows.trailing_zeros() as usize,
        p_cols.trailing_zeros() as usize,
    )
}

/// Proves a unified `FactoredMatMul` instance over power-of-two padded matrices.
///
/// Layout conventions (all row-major, MSB-first hypercube):
/// - `x`: `2^n_rows x 2^n_in`
/// - `v`: `2^n_rank x 2^n_in`
/// - `c`: `2^n_rows x 2^n_rank` (`C = X * V^T`)
/// - `m`: `2^n_rows x 2^n_rank` (component mask `M_eff`, all-1s for Tinker LoRA)
/// - `u`: `2^n_rank x 2^n_out`
/// - `y`: `2^n_rows x 2^n_out` (`Y = (M (*) C) * U`)
#[allow(clippy::too_many_arguments)]
pub fn prove_factored_matmul(
    label: &str,
    x: &[F],
    v: &[F],
    c: &[F],
    m: &[F],
    u: &[F],
    y: &[F],
    n_rows: usize,
    n_in: usize,
    n_rank: usize,
    n_out: usize,
    challenger: &mut PkntChallenger,
) -> (FactoredMatMulProof, FactoredMatMulOpenings) {
    let rows = 1usize << n_rows;
    let d_in = 1usize << n_in;
    let rank = 1usize << n_rank;
    let d_out = 1usize << n_out;
    assert_eq!(x.len(), rows * d_in);
    assert_eq!(v.len(), rank * d_in);
    assert_eq!(c.len(), rows * rank);
    assert_eq!(m.len(), rows * rank);
    assert_eq!(u.len(), rank * d_out);
    assert_eq!(y.len(), rows * d_out);

    // Sample random evaluation point (r_row, r_out) after commitments have been observed.
    let r_row = sample_ef_vec(challenger, n_rows);
    let r_out = sample_ef_vec(challenger, n_out);

    let eq_r = eq_evals_p3(&r_row);
    let eq_out = eq_evals_p3(&r_out);

    // Precompute U~(c, r_out) for all c in 0..rank.
    let mut u_at_out = vec![EF::ZERO; rank];
    for ci in 0..rank {
        let mut acc = EF::ZERO;
        let row_off = ci * d_out;
        for a in 0..d_out {
            acc += eq_out[a] * EF::from(u[row_off + a]);
        }
        u_at_out[ci] = acc;
    }

    // Build the 3 multilinear tables over (r, c) of size rows * rank:
    //   a[r, c] = eq(r, r_row) * U~(c, r_out)
    //   b[r, c] = M[r, c]
    //   c_tab[r, c] = C[r, c]
    let mut a_tab = Vec::with_capacity(rows * rank);
    let mut b_tab = Vec::with_capacity(rows * rank);
    let mut c_tab = Vec::with_capacity(rows * rank);
    for ri in 0..rows {
        let er = eq_r[ri];
        for ci in 0..rank {
            let idx = ri * rank + ci;
            a_tab.push(er * u_at_out[ci]);
            b_tab.push(EF::from(m[idx]));
            c_tab.push(EF::from(c[idx]));
        }
    }

    let (claimed_y, rc_challenges, outer_sumcheck) =
        prove_triple_sumcheck(a_tab, b_tab, c_tab, challenger);

    let r_prime = rc_challenges[..n_rows].to_vec();
    let c_prime = rc_challenges[n_rows..].to_vec();

    // Evaluate U~(c', r_out) cleanly for the outer check.
    let eq_c_prime = eq_evals_p3(&c_prime);
    let mut u_eval = EF::ZERO;
    for ci in 0..rank {
        u_eval += eq_c_prime[ci] * u_at_out[ci];
    }

    // Inner contraction sumcheck over b in 0..d_in:
    //   C~(r', c') = sum_b X~(r', b) * V~(c', b).
    let eq_r_prime = eq_evals_p3(&r_prime);
    let mut x_at_r = vec![EF::ZERO; d_in];
    for ri in 0..rows {
        let w = eq_r_prime[ri];
        let off = ri * d_in;
        for bi in 0..d_in {
            x_at_r[bi] += w * EF::from(x[off + bi]);
        }
    }
    let mut v_at_c = vec![EF::ZERO; d_in];
    for ci in 0..rank {
        let w = eq_c_prime[ci];
        let off = ci * d_in;
        for bi in 0..d_in {
            v_at_c[bi] += w * EF::from(v[off + bi]);
        }
    }

    let (c_inner_sum, r_b, inner_sumcheck) = prove_product_sumcheck(x_at_r, v_at_c, challenger);
    let c_outer_eval = ef_from_u64_pair(outer_sumcheck.final_c.0, outer_sumcheck.final_c.1);
    debug_assert_eq!(c_inner_sum, c_outer_eval);

    let mut y_point = r_row;
    y_point.extend_from_slice(&r_out);
    let mut c_point = r_prime.clone();
    c_point.extend_from_slice(&c_prime);
    let mut x_point = r_prime;
    x_point.extend_from_slice(&r_b);
    let mut u_point = c_prime.clone();
    u_point.extend_from_slice(&r_out);
    let mut v_point = c_prime;
    v_point.extend_from_slice(&r_b);

    let m_eval = ef_from_u64_pair(outer_sumcheck.final_b.0, outer_sumcheck.final_b.1);
    let x_eval = ef_from_u64_pair(inner_sumcheck.final_f.0, inner_sumcheck.final_f.1);
    let v_eval = ef_from_u64_pair(inner_sumcheck.final_g.0, inner_sumcheck.final_g.1);

    let proof = FactoredMatMulProof {
        label: label.to_string(),
        n_rows,
        n_in,
        n_rank,
        n_out,
        outer_sumcheck,
        inner_sumcheck,
        claimed_y: ef_to_u64_pair(claimed_y),
        claimed_u: ef_to_u64_pair(u_eval),
    };
    let openings = FactoredMatMulOpenings {
        y_point,
        y_eval: claimed_y,
        c_point: c_point.clone(),
        c_eval: c_outer_eval,
        x_point,
        x_eval,
        u_point,
        u_eval,
        v_point,
        v_eval,
        m_point: c_point,
        m_eval,
    };
    (proof, openings)
}

/// Verifies all algebraic sumcheck rounds of a `FactoredMatMulProof` and returns the
/// `FactoredMatMulOpenings` that the caller MUST check against committed WHIR roots & mask `M`.
pub fn verify_factored_matmul(
    proof: &FactoredMatMulProof,
    challenger: &mut PkntChallenger,
) -> Result<FactoredMatMulOpenings, PkntError> {
    let outer_vars = proof
        .n_rows
        .checked_add(proof.n_rank)
        .ok_or_else(|| PkntError::Bw0Divergence {
            tap_id: proof.label.clone(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "FactoredMatMul dimension overflow".into(),
        })?;
    if proof.n_rows > MAX_SUMCHECK_VARS
        || proof.n_in > MAX_SUMCHECK_VARS
        || proof.n_rank > MAX_SUMCHECK_VARS
        || proof.n_out > MAX_SUMCHECK_VARS
        || outer_vars > MAX_SUMCHECK_VARS
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: proof.label.clone(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "FactoredMatMul dimensions exceed bound".into(),
        });
    }
    let r_row = sample_ef_vec(challenger, proof.n_rows);
    let r_out = sample_ef_vec(challenger, proof.n_out);

    let claimed_y = try_ef_from_u64_pair(proof.claimed_y.0, proof.claimed_y.1)?;
    let (rc_challenges, final_a, final_m, final_c) = verify_triple_sumcheck_arity(
        claimed_y,
        &proof.outer_sumcheck,
        outer_vars,
        challenger,
        &format!("{}.outer", proof.label),
    )?;

    let r_prime = rc_challenges[..proof.n_rows].to_vec();
    let c_prime = rc_challenges[proof.n_rows..].to_vec();
    let eq_r_val = eq_point_eval(&r_prime, &r_row);
    let claimed_u = try_ef_from_u64_pair(proof.claimed_u.0, proof.claimed_u.1)?;
    if eq_r_val * claimed_u != final_a {
        return Err(PkntError::Bw0Divergence {
            tap_id: proof.label.clone(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "FactoredMatMul outer factor eq(r', r_row) * U~(c', r_out) != final_a".into(),
        });
    }

    let (r_b, final_x, final_v) = verify_product_sumcheck_arity(
        final_c,
        &proof.inner_sumcheck,
        proof.n_in,
        challenger,
        &format!("{}.inner", proof.label),
    )?;

    let mut y_point = r_row;
    y_point.extend_from_slice(&r_out);
    let mut c_point = r_prime.clone();
    c_point.extend_from_slice(&c_prime);
    let mut x_point = r_prime;
    x_point.extend_from_slice(&r_b);
    let mut u_point = c_prime.clone();
    u_point.extend_from_slice(&r_out);
    let mut v_point = c_prime;
    v_point.extend_from_slice(&r_b);

    Ok(FactoredMatMulOpenings {
        y_point,
        y_eval: claimed_y,
        c_point: c_point.clone(),
        c_eval: final_c,
        x_point,
        x_eval: final_x,
        u_point,
        u_eval: claimed_u,
        v_point,
        v_eval: final_v,
        m_point: c_point,
        m_eval: final_m,
    })
}

/// Verifies a `FactoredMatMulProof` while enforcing exact expected matrix dimensions.
pub fn verify_factored_matmul_dims(
    proof: &FactoredMatMulProof,
    expected_n_rows: usize,
    expected_n_in: usize,
    expected_n_rank: usize,
    expected_n_out: usize,
    challenger: &mut PkntChallenger,
) -> Result<FactoredMatMulOpenings, PkntError> {
    if proof.n_rows != expected_n_rows
        || proof.n_in != expected_n_in
        || proof.n_rank != expected_n_rank
        || proof.n_out != expected_n_out
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: proof.label.clone(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!(
                "FactoredMatMul dims ({},{},{},{}) != expected ({},{},{},{})",
                proof.n_rows,
                proof.n_in,
                proof.n_rank,
                proof.n_out,
                expected_n_rows,
                expected_n_in,
                expected_n_rank,
                expected_n_out
            ),
        });
    }
    verify_factored_matmul(proof, challenger)
}

/// Dense matrix-multiply sumcheck proof for `Y[r, a] = sum_b X[r, b] * W[a, b]`.
/// Used for `acc_delta = H * Delta^T`, Platonic bridge `Q = dz_S * P_k^T`, and R2 `P_k * P_k^T`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DenseMatMulProof {
    pub label: String,
    pub n_rows: usize,
    pub n_in: usize,
    pub n_out: usize,
    pub sumcheck: ProductSumcheckProof,
    pub claimed_y: (u64, u64),
}

/// Openings required to close a `DenseMatMulProof` against WHIR commitments.
#[derive(Debug, Clone)]
pub struct DenseMatMulOpenings {
    pub y_point: Vec<EF>,
    pub y_eval: EF,
    pub x_point: Vec<EF>,
    pub x_eval: EF,
    pub w_point: Vec<EF>,
    pub w_eval: EF,
}

/// Proves `Y[r, a] = sum_b X[r, b] * W[a, b]` (row-major `W` of shape `2^n_out x 2^n_in`).
#[allow(clippy::too_many_arguments)]
pub fn prove_dense_matmul(
    label: &str,
    x: &[F],
    w: &[F],
    y: &[F],
    n_rows: usize,
    n_in: usize,
    n_out: usize,
    challenger: &mut PkntChallenger,
) -> (DenseMatMulProof, DenseMatMulOpenings) {
    let rows = 1usize << n_rows;
    let d_in = 1usize << n_in;
    let d_out = 1usize << n_out;
    assert_eq!(x.len(), rows * d_in);
    assert_eq!(w.len(), d_out * d_in);
    assert_eq!(y.len(), rows * d_out);

    let r_row = sample_ef_vec(challenger, n_rows);
    let r_out = sample_ef_vec(challenger, n_out);
    let eq_r = eq_evals_p3(&r_row);
    let eq_o = eq_evals_p3(&r_out);

    let mut x_at_r = vec![EF::ZERO; d_in];
    for ri in 0..rows {
        let wr = eq_r[ri];
        let off = ri * d_in;
        for bi in 0..d_in {
            x_at_r[bi] += wr * EF::from(x[off + bi]);
        }
    }
    let mut w_at_o = vec![EF::ZERO; d_in];
    for ai in 0..d_out {
        let wo = eq_o[ai];
        let off = ai * d_in;
        for bi in 0..d_in {
            w_at_o[bi] += wo * EF::from(w[off + bi]);
        }
    }

    let (claimed_y, r_b, sumcheck) = prove_product_sumcheck(x_at_r, w_at_o, challenger);

    let mut y_point = r_row.clone();
    y_point.extend_from_slice(&r_out);
    let mut x_point = r_row;
    x_point.extend_from_slice(&r_b);
    let mut w_point = r_out;
    w_point.extend_from_slice(&r_b);

    let x_eval = ef_from_u64_pair(sumcheck.final_f.0, sumcheck.final_f.1);
    let w_eval = ef_from_u64_pair(sumcheck.final_g.0, sumcheck.final_g.1);

    let proof = DenseMatMulProof {
        label: label.to_string(),
        n_rows,
        n_in,
        n_out,
        sumcheck,
        claimed_y: ef_to_u64_pair(claimed_y),
    };
    let openings = DenseMatMulOpenings {
        y_point,
        y_eval: claimed_y,
        x_point,
        x_eval,
        w_point,
        w_eval,
    };
    (proof, openings)
}

/// Verifies all algebraic rounds of a `DenseMatMulProof` and returns WHIR openings to check.
pub fn verify_dense_matmul(
    proof: &DenseMatMulProof,
    challenger: &mut PkntChallenger,
) -> Result<DenseMatMulOpenings, PkntError> {
    if proof.n_rows > MAX_SUMCHECK_VARS
        || proof.n_in > MAX_SUMCHECK_VARS
        || proof.n_out > MAX_SUMCHECK_VARS
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: proof.label.clone(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "DenseMatMul dimensions exceed bound".into(),
        });
    }
    let r_row = sample_ef_vec(challenger, proof.n_rows);
    let r_out = sample_ef_vec(challenger, proof.n_out);
    let claimed_y = try_ef_from_u64_pair(proof.claimed_y.0, proof.claimed_y.1)?;

    let (r_b, x_eval, w_eval) = verify_product_sumcheck_arity(
        claimed_y,
        &proof.sumcheck,
        proof.n_in,
        challenger,
        &proof.label,
    )?;

    let mut y_point = r_row.clone();
    y_point.extend_from_slice(&r_out);
    let mut x_point = r_row;
    x_point.extend_from_slice(&r_b);
    let mut w_point = r_out;
    w_point.extend_from_slice(&r_b);

    Ok(DenseMatMulOpenings {
        y_point,
        y_eval: claimed_y,
        x_point,
        x_eval,
        w_point,
        w_eval,
    })
}

/// Verifies a `DenseMatMulProof` while enforcing exact expected matrix dimensions.
pub fn verify_dense_matmul_dims(
    proof: &DenseMatMulProof,
    expected_n_rows: usize,
    expected_n_in: usize,
    expected_n_out: usize,
    challenger: &mut PkntChallenger,
) -> Result<DenseMatMulOpenings, PkntError> {
    if proof.n_rows != expected_n_rows
        || proof.n_in != expected_n_in
        || proof.n_out != expected_n_out
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: proof.label.clone(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!(
                "DenseMatMul dims ({},{},{}) != expected ({},{},{})",
                proof.n_rows,
                proof.n_in,
                proof.n_out,
                expected_n_rows,
                expected_n_in,
                expected_n_out
            ),
        });
    }
    verify_dense_matmul(proof, challenger)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pknt_whir::{
        commit_multilinear_tables, eval_multilinear_ext, goldilocks_from_i64, new_p3_challenger,
        open_at_prescribed_points, verify_at_prescribed_points, WhirParams,
    };

    #[test]
    fn factored_matmul_serves_both_vpd_and_tinker_lora_with_whir() {
        let params = WhirParams::johnson_100bit();
        let (rows, d_in, rank, d_out) = (4, 16, 4, 8);
        let x: Vec<F> = (0..rows * d_in)
            .map(|i| goldilocks_from_i64(((i as i64 * 13) % 41) - 20))
            .collect();
        let v: Vec<F> = (0..rank * d_in)
            .map(|i| goldilocks_from_i64(((i as i64 * 7) % 29) - 14))
            .collect();
        let u: Vec<F> = (0..rank * d_out)
            .map(|i| goldilocks_from_i64(((i as i64 * 11) % 31) - 15))
            .collect();

        // Case 1: VPD with sparse per-row mask; Case 2: Tinker KL0 LoRA with all-ones mask.
        for (label, mask) in [
            (
                "vpd_masked",
                (0..rows * rank)
                    .map(|i| F::from_u64(((i + i / rank) % 2) as u64))
                    .collect::<Vec<_>>(),
            ),
            ("tinker_lora", vec![F::ONE; rows * rank]),
        ] {
            let mut c = vec![F::ZERO; rows * rank];
            for r in 0..rows {
                for ci in 0..rank {
                    let mut acc = F::ZERO;
                    for b in 0..d_in {
                        acc += x[r * d_in + b] * v[ci * d_in + b];
                    }
                    c[r * rank + ci] = acc;
                }
            }
            let mut y = vec![F::ZERO; rows * d_out];
            for r in 0..rows {
                for a in 0..d_out {
                    let mut acc = F::ZERO;
                    for ci in 0..rank {
                        acc += mask[r * rank + ci] * c[r * rank + ci] * u[ci * d_out + a];
                    }
                    y[r * d_out + a] = acc;
                }
            }

            let (static_commit, static_sess) =
                commit_multilinear_tables(&[u.clone(), v.clone()], &params, "test-static")
                    .unwrap();
            let (dyn_commit, dyn_sess) =
                commit_multilinear_tables(&[x.clone(), c.clone(), y.clone()], &params, "test-dyn")
                    .unwrap();

            let mut p_chal = new_p3_challenger(label.as_bytes());
            let (proof, p_open) = prove_factored_matmul(
                label, &x, &v, &c, &mask, &u, &y, 2, 4, 2, 3, &mut p_chal,
            );

            let static_proof = open_at_prescribed_points(
                &static_sess,
                &[(0, p_open.u_point.clone()), (1, p_open.v_point.clone())],
                &params,
            )
            .unwrap();
            let dyn_proof = open_at_prescribed_points(
                &dyn_sess,
                &[
                    (0, p_open.x_point.clone()),
                    (1, p_open.c_point.clone()),
                    (2, p_open.y_point.clone()),
                ],
                &params,
            )
            .unwrap();

            // Verifier replays sumcheck + WHIR openings + mask check
            let mut v_chal = new_p3_challenger(label.as_bytes());
            let v_open = verify_factored_matmul(&proof, &mut v_chal).unwrap();
            assert_eq!(eval_multilinear_ext(&mask, &v_open.m_point), v_open.m_eval);

            let s_evals = verify_at_prescribed_points(
                &static_commit,
                &static_proof,
                &[(0, v_open.u_point.clone()), (1, v_open.v_point.clone())],
                &params,
            )
            .unwrap();
            assert_eq!(s_evals, vec![v_open.u_eval, v_open.v_eval]);

            let d_evals = verify_at_prescribed_points(
                &dyn_commit,
                &dyn_proof,
                &[
                    (0, v_open.x_point.clone()),
                    (1, v_open.c_point.clone()),
                    (2, v_open.y_point.clone()),
                ],
                &params,
            )
            .unwrap();
            assert_eq!(d_evals, vec![v_open.x_eval, v_open.c_eval, v_open.y_eval]);

            // Negative tamper: corrupt claimed_y by 1 -> verifier rejects
            let mut tampered = proof.clone();
            tampered.claimed_y.0 = tampered.claimed_y.0.wrapping_add(1);
            let mut bad_chal = new_p3_challenger(label.as_bytes());
            assert!(verify_factored_matmul(&tampered, &mut bad_chal).is_err());
        }
    }
}
