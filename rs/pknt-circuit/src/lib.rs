//! Goldilocks `F_p` / `F_{p^2}` arithmetic (backed by Plonky3 `p3-goldilocks`),
//! M0 witness generator, R1-Delta tensor-Freivalds, `FactoredMatMul` sumcheck,
//! Haböck LogUp, and full Phase 0 + Phase 1 Johnson-bound `p3-whir` ZKM-CC v0.1 prover/verifier.

pub mod bitagent_zk;
pub mod logup;
pub mod loop_bpd;
pub mod prover;
pub mod sumcheck;
pub mod tracefixer_zk;
pub mod workflow_zk;

use p3_field::{BasedVectorSpace, PrimeCharacteristicRing, PrimeField64};
use pknt_ir::{
    lift_signed_goldilocks, rescale_euclid_checked, verify_delta_activation_cap,
    verify_nullspace_bound, M0Fixture, PkntError, RunMode, GOLDILOCKS_P,
};
use pknt_whir::{ef_from_u64_pair, ef_to_u64_pair, goldilocks_from_i64, TraceChallenger, EF, F};

pub use bitagent_zk::{
    build_pgd_merkle_tree, compute_bitagent_bw0_witness, pgd_merkle_proof_for_row,
    prove_bitagent_flow, verify_bitagent_flow, verify_pgd_merkle_inclusion, BitAgentBw0Summary,
    BitAgentFixtureManifest, BitAgentFlowClaimCard, BitAgentFlowFixture, BitAgentFlowProofBundle,
    BridgeBindAndGramProof, Phase1NormProof, R1DeltaNormProof, UniversalSignedVerdictProof,
    BITAGENT_NORM_SHIFT_S,
};

pub use logup::{
    eval_identity_index_mle, prove_logup_range_bound_shifted, prove_logup_table,
    prove_logup_u16_range_bound, verify_logup_range_bound_shifted, verify_logup_table_proof,
    verify_logup_u16_range_bound, LogUpDynColOpening, LogUpShiftedRangeProof,
    LogUpStaticLutOpening, LogUpTableProof, LogUpU16RangeProof,
};
pub use prover::{
    prove_m0_zkm_bundle, verify_m0_zkm_bundle, ActiveDarkMemoryWitness, AuditMode, AuditPolicy,
    Phase0Proof, Phase1Proof, R1DeltaWhirProof, R2BridgeWhirProof, ZkmProofBundle,
};
pub use tracefixer_zk::{
    compute_tracefixer_bw0_witness, prove_tracefixer_refusal, verify_tracefixer_refusal,
    TraceFixerBw0Summary, TraceFixerFixtureManifest, TraceFixerRefusalClaimCard,
    TraceFixerRefusalFixture, TraceFixerRefusalProofBundle, UniversalPositivityProof,
};
pub use workflow_zk::{
    prove_workflow_receipt, verify_workflow_receipt, WorkflowZkProofBundle, WorkflowZkReceipt,
    WorkflowZkStepInput, WorkflowZkWitnessInput, WORKFLOW_LOG_COMPLETENESS_CAVEAT,
    WORKFLOW_ZK_SCHEMA,
};
pub use sumcheck::{
    eq_evals_p3, eq_point_eval, pad_matrix_pow2, prove_dense_matmul, prove_factored_matmul,
    prove_linear_sumcheck, prove_product_sumcheck, prove_triple_sumcheck, verify_dense_matmul,
    verify_factored_matmul, verify_linear_sumcheck, verify_product_sumcheck, verify_triple_sumcheck,
    DenseMatMulOpenings, DenseMatMulProof, FactoredMatMulOpenings, FactoredMatMulProof,
    LinearSumcheckProof, ProductSumcheckProof, TripleSumcheckProof,
};

/// Quadratic non-residue W = 7 in Goldilocks F_p: F_{p^2} = F_p[X] / (X^2 - 7).
pub const EXT2_NON_RESIDUE: u64 = 7;

/// Compatibility wrapper over `p3_goldilocks::Goldilocks` preserving M0 witness API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GoldilocksF(pub u64);

impl GoldilocksF {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    #[inline]
    pub fn from_p3(v: F) -> Self {
        Self(v.as_canonical_u64())
    }

    #[inline]
    pub fn to_p3(self) -> F {
        F::from_u64(self.0)
    }

    #[inline]
    pub fn from_u64(v: u64) -> Self {
        Self::from_p3(F::from_u64(v % GOLDILOCKS_P))
    }

    #[inline]
    pub fn from_i64(v: i64) -> Self {
        Self::from_p3(goldilocks_from_i64(v))
    }

    #[inline]
    pub fn as_u64(self) -> u64 {
        self.0
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self::from_p3(self.to_p3() + rhs.to_p3())
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self::from_p3(self.to_p3() - rhs.to_p3())
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self::from_p3(self.to_p3() * rhs.to_p3())
    }
}

/// Compatibility wrapper over Plonky3 `BinomialExtensionField<Goldilocks, 2>` (`X^2 - 7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GoldilocksExt2 {
    pub c0: GoldilocksF,
    pub c1: GoldilocksF,
}

impl GoldilocksExt2 {
    pub const ZERO: Self = Self {
        c0: GoldilocksF::ZERO,
        c1: GoldilocksF::ZERO,
    };
    pub const ONE: Self = Self {
        c0: GoldilocksF::ONE,
        c1: GoldilocksF::ZERO,
    };

    #[inline]
    pub fn to_p3(self) -> EF {
        ef_from_u64_pair(self.c0.0, self.c1.0)
    }

    #[inline]
    pub fn from_p3(v: EF) -> Self {
        let (c0, c1) = ef_to_u64_pair(v);
        Self {
            c0: GoldilocksF(c0),
            c1: GoldilocksF(c1),
        }
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self::from_p3(self.to_p3() + rhs.to_p3())
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self::from_p3(self.to_p3() - rhs.to_p3())
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self::from_p3(self.to_p3() * rhs.to_p3())
    }

    #[inline]
    pub fn mul_base(self, s: GoldilocksF) -> Self {
        let p3 = self.to_p3();
        let coeffs: &[F] = p3.as_basis_coefficients_slice();
        let sf = s.to_p3();
        Self::from_p3(
            EF::from_basis_coefficients_slice(&[coeffs[0] * sf, coeffs[1] * sf])
                .expect("degree-2 basis"),
        )
    }
}

pub fn eq_evals_ext2(point: &[GoldilocksExt2]) -> Vec<GoldilocksExt2> {
    let p3_pts: Vec<EF> = point.iter().map(|p| p.to_p3()).collect();
    eq_evals_p3(&p3_pts)
        .into_iter()
        .map(GoldilocksExt2::from_p3)
        .collect()
}

#[derive(Debug, Clone)]
pub struct R1DeltaCheckResult {
    pub passed: bool,
    pub lhs_eval: GoldilocksExt2,
    pub rhs_eval: GoldilocksExt2,
    pub delta_frobenius_sq: u128,
    pub wdown_scaled_frobenius_sq: u128,
}

/// Predicate R1-Delta: `m = 1` tensor-point multilinear Freivalds over Goldilocks `F_{p^2}`.
pub fn verify_r1_delta_tensor_freivalds(
    fixture: &M0Fixture,
    challenger: &mut TraceChallenger,
) -> Result<R1DeltaCheckResult, PkntError> {
    let d = fixture.meta.d;
    let d_ff = fixture.meta.d_ff;
    let k = fixture.meta.vpd_k;
    let s_v = fixture.meta.delta_scale_shift_s_v;

    if !d.is_power_of_two() || !d_ff.is_power_of_two() {
        return Err(PkntError::InvalidFixture(
            "R1-Delta tensor-Freivalds requires power-of-two d and d_ff".into(),
        ));
    }
    let n_out = d.trailing_zeros() as usize;
    let n_in = d_ff.trailing_zeros() as usize;

    let mut alpha = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let (c0, c1) = challenger.sample_goldilocks_ext2(&format!("r1.alpha[{i}]"));
        alpha.push(ef_from_u64_pair(c0, c1));
    }
    let mut beta = Vec::with_capacity(n_in);
    for i in 0..n_in {
        let (c0, c1) = challenger.sample_goldilocks_ext2(&format!("r1.beta[{i}]"));
        beta.push(ef_from_u64_pair(c0, c1));
    }

    let l_vec = eq_evals_p3(&alpha);
    let r_vec = eq_evals_p3(&beta);

    let mut factored_eval = EF::ZERO;
    for c in 0..k {
        let mut lu = EF::ZERO;
        let u_row = &fixture.vpd_u[c * d..(c + 1) * d];
        for a in 0..d {
            lu += l_vec[a] * EF::from(goldilocks_from_i64(i64::from(u_row[a])));
        }
        let mut vr = EF::ZERO;
        let v_row = &fixture.vpd_v[c * d_ff..(c + 1) * d_ff];
        for b in 0..d_ff {
            vr += r_vec[b] * EF::from(goldilocks_from_i64(i64::from(v_row[b])));
        }
        factored_eval += lu * vr;
    }

    let mut delta_eval = EF::ZERO;
    let mut wdown_eval = EF::ZERO;
    let mut delta_frob_sq: u128 = 0;
    let mut wdown_scaled_frob_sq: u128 = 0;
    let scale_f = EF::from(F::from_u64(1_u64 << s_v));

    for a in 0..d {
        let mut row_delta = EF::ZERO;
        let mut row_w = EF::ZERO;
        let base = a * d_ff;
        for b in 0..d_ff {
            let d_val = i64::from(fixture.vpd_delta[base + b]);
            let w_val = i64::from(fixture.w_down[base + b]);
            delta_frob_sq += (d_val as i128 * d_val as i128) as u128;
            let ws = (w_val as i128) << s_v;
            wdown_scaled_frob_sq += (ws * ws) as u128;

            row_delta += r_vec[b] * EF::from(goldilocks_from_i64(d_val));
            row_w += r_vec[b] * EF::from(goldilocks_from_i64(w_val));
        }
        delta_eval += l_vec[a] * row_delta;
        wdown_eval += l_vec[a] * row_w;
    }

    let lhs_eval = factored_eval + delta_eval;
    let rhs_eval = wdown_eval * scale_f;
    Ok(R1DeltaCheckResult {
        passed: lhs_eval == rhs_eval,
        lhs_eval: GoldilocksExt2::from_p3(lhs_eval),
        rhs_eval: GoldilocksExt2::from_p3(rhs_eval),
        delta_frobenius_sq: delta_frob_sq,
        wdown_scaled_frobenius_sq: wdown_scaled_frob_sq,
    })
}

#[derive(Debug, Clone)]
pub struct WitnessTap {
    pub tap_id: String,
    pub layer_idx: u32,
    pub recurrence_step: u32,
    pub shape: Vec<usize>,
    pub field_elems: Vec<u64>,
}

/// Captured runtime tensors and LUT query traces feeding M1 sumcheck + LogUp proving.
#[derive(Debug, Clone)]
pub struct M0ProverTrace {
    pub batch_size: usize,
    pub rows: usize,
    pub h_mid: Vec<i64>,
    pub h_swiglu: Vec<i64>,
    pub vpd_coeff: Vec<i64>,
    pub acc_s: Vec<i64>,
    pub acc_sbar: Vec<i64>,
    pub acc_delta: Vec<i64>,
    pub acc_abl: Vec<i64>,
    pub mlp_out_abl: Vec<i64>,
    pub dz_s_last: Vec<i64>,
    pub q_proj_acc: Vec<i64>,
    pub logits_base: Vec<i64>,
    pub logits_abl: Vec<i64>,
    pub row_pgd_indices: Vec<usize>,
    pub dz_s_norm_sq: u128,
    pub q_norm_sq: u128,
    pub dz_delta_norm_sq: u128,
    pub silu_queries: Vec<(u16, i16)>,
    pub rmsnorm_queries: Vec<(u16, i16)>,
    pub softmax_queries: Vec<(u16, i16)>,
}

#[derive(Debug, Clone)]
pub struct M0WitnessOutput {
    pub taps: Vec<WitnessTap>,
    pub r1_delta: R1DeltaCheckResult,
    pub pgd_row_idx: usize,
    pub ablation_challenge_seed: String,
    pub logup_silu_queries: u64,
    pub logup_rmsnorm_queries: u64,
    pub logup_softmax_queries: u64,
    pub nullspace_ok: bool,
    pub delta_cap_ok: bool,
    pub prover_trace: M0ProverTrace,
}

#[inline]
pub(crate) fn clamp_i16(v: i64) -> i64 {
    v.clamp(-32_768, 32_767)
}

fn field_dot_i64(a: &[i64], b: &[i64]) -> Result<i64, PkntError> {
    let mut acc = F::ZERO;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += goldilocks_from_i64(x) * goldilocks_from_i64(y);
    }
    lift_signed_goldilocks(acc.as_canonical_u64())
}

fn linear_proj_i8_q4_12(
    x: &[i64],
    rows: usize,
    in_dim: usize,
    w_i8: &[i8],
    out_dim: usize,
    shift_s: u32,
) -> Result<Vec<i64>, PkntError> {
    let mut out = vec![0_i64; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for o in 0..out_dim {
            let wo = &w_i8[o * in_dim..(o + 1) * in_dim];
            let mut acc = F::ZERO;
            for i in 0..in_dim {
                acc += goldilocks_from_i64(xr[i]) * goldilocks_from_i64(i64::from(wo[i]));
            }
            let lifted = lift_signed_goldilocks(acc.as_canonical_u64())?;
            let (q, _rem) = rescale_euclid_checked(lifted, shift_s)?;
            out[r * out_dim + o] = clamp_i16(q);
        }
    }
    Ok(out)
}

fn rmsnorm_q4_12(
    x: &[i64],
    rows: usize,
    d: usize,
    inv_sqrt_lut: &[i16],
    queries: &mut Vec<(u16, i16)>,
) -> Result<Vec<i64>, PkntError> {
    let mut out = vec![0_i64; rows * d];
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let sum_sq = field_dot_i64(xr, xr)?;
        let (mean_sq, _) = rescale_euclid_checked(sum_sq, 20)?;
        let idx = mean_sq.clamp(0, 65_535) as usize;
        let inv_rms_i16 = inv_sqrt_lut[idx];
        queries.push((idx as u16, inv_rms_i16));
        let inv_rms = i64::from(inv_rms_i16);
        for i in 0..d {
            let prod = lift_signed_goldilocks(
                (goldilocks_from_i64(xr[i]) * goldilocks_from_i64(inv_rms)).as_canonical_u64(),
            )?;
            let (scaled, _) = rescale_euclid_checked(prod, 12)?;
            out[r * d + i] = clamp_i16(scaled);
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn attention_q4_12(
    q: &[i64],
    k: &[i64],
    v: &[i64],
    doc_ids: &[i32],
    batch_size: usize,
    seq_len: usize,
    n_heads: usize,
    d_head: usize,
    window_size: usize,
    softmax_lut: &[i16],
    queries: &mut Vec<(u16, i16)>,
) -> Result<Vec<i64>, PkntError> {
    let d = n_heads * d_head;
    let mut ctx = vec![0_i64; batch_size * seq_len * d];

    for b in 0..batch_size {
        for t in 0..seq_len {
            let doc_t = doc_ids[b * seq_len + t];
            let s_start = t.saturating_sub(window_size - 1);
            let valid_s: Vec<usize> = (s_start..=t)
                .filter(|&s| doc_ids[b * seq_len + s] == doc_t)
                .collect();

            for h in 0..n_heads {
                let q_off = (b * seq_len + t) * d + h * d_head;
                let q_vec = &q[q_off..q_off + d_head];

                let mut scores = Vec::with_capacity(valid_s.len());
                for &s in &valid_s {
                    let k_off = (b * seq_len + s) * d + h * d_head;
                    let dot = field_dot_i64(q_vec, &k[k_off..k_off + d_head])?;
                    let (sc, _) = rescale_euclid_checked(dot, 15)?;
                    scores.push(sc);
                }
                let max_sc = *scores.iter().max().unwrap();
                let mut weights_raw = Vec::with_capacity(valid_s.len());
                let mut denom: i64 = 0;
                for &sc in &scores {
                    let delta = (max_sc - sc).min(65_535) as usize;
                    let w_i16 = softmax_lut[delta];
                    queries.push((delta as u16, w_i16));
                    let w_val = i64::from(w_i16);
                    weights_raw.push(w_val);
                    denom += w_val;
                }
                let half_d = denom >> 1;
                let ctx_off = (b * seq_len + t) * d + h * d_head;
                for j in 0..d_head {
                    let mut num_f = F::ZERO;
                    for (&w_val, &s) in weights_raw.iter().zip(valid_s.iter()) {
                        let v_val = v[(b * seq_len + s) * d + h * d_head + j];
                        num_f += goldilocks_from_i64(w_val) * goldilocks_from_i64(v_val);
                    }
                    let num = lift_signed_goldilocks(num_f.as_canonical_u64())?;
                    let out_val = (num + half_d).div_euclid(denom);
                    ctx[ctx_off + j] = clamp_i16(out_val);
                }
            }
        }
    }
    Ok(ctx)
}

pub fn derive_pgd_row_index(
    fixture_digest: &str,
    tokens_slice: &[i32],
    active_mask: &[u8],
    pgd_bank_size: usize,
) -> (String, usize) {
    let mut h = blake3::Hasher::new();
    h.update(b"pknt-pgd-challenge-v0.1\0");
    h.update(fixture_digest.as_bytes());
    for &tok in tokens_slice {
        h.update(&tok.to_le_bytes());
    }
    h.update(active_mask);
    let out = h.finalize();
    let bytes = out.as_bytes();
    let seed_hex = format!("0x{}", out.to_hex());
    let idx = (u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize) % pgd_bank_size;
    (seed_hex, idx)
}

fn to_goldilocks_vec(vals: &[i64]) -> Vec<u64> {
    vals.iter()
        .map(|&v| goldilocks_from_i64(v).as_canonical_u64())
        .collect()
}

pub fn run_m0_witness(
    fixture: &M0Fixture,
    fixture_digest: &str,
    batch_size: usize,
    mode: RunMode,
    challenger: &mut TraceChallenger,
) -> Result<M0WitnessOutput, PkntError> {
    let cfg = &fixture.meta;
    let d = cfg.d;
    let d_ff = cfg.d_ff;
    let t_len = cfg.seq_len;
    let v_size = cfg.vocab_size;
    let k = cfg.vpd_k;
    let bk = cfg.bridge_k;
    let s_v = cfg.delta_scale_shift_s_v;
    let hook_layer = cfg.hook_layer;
    let rows = batch_size * t_len;

    challenger.observe_bytes("fixture_digest", fixture_digest.as_bytes());
    challenger.observe_bytes("lut_digest", fixture.luts.digest.as_bytes());
    let r1_delta = verify_r1_delta_tensor_freivalds(fixture, challenger)?;
    if !r1_delta.passed {
        return Err(PkntError::Bw0Divergence {
            tap_id: "phase0.r1_delta_freivalds".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            reason: "R1-Delta tensor-Freivalds identity failed over Goldilocks F_{p^2}".into(),
        });
    }

    let tokens = &fixture.tokens[0..rows];
    let doc_ids = &fixture.doc_ids[0..rows];

    let mut x = vec![0_i64; rows * d];
    for r in 0..rows {
        let tok = tokens[r] as usize;
        let emb_off = tok * d;
        for i in 0..d {
            x[r * d + i] = i64::from(fixture.w_embed[emb_off + i]) << 5;
        }
    }

    let mut rmsnorm_queries: Vec<(u16, i16)> = Vec::with_capacity(rows * 2);
    let mut softmax_queries: Vec<(u16, i16)> = Vec::with_capacity(rows * cfg.n_heads * cfg.window_size);
    let mut silu_queries: Vec<(u16, i16)> = Vec::with_capacity(rows * d_ff);

    let x_norm_attn = rmsnorm_q4_12(
        &x,
        rows,
        d,
        &fixture.luts.rmsnorm_inv_sqrt_q4_12,
        &mut rmsnorm_queries,
    )?;

    let q = linear_proj_i8_q4_12(&x_norm_attn, rows, d, &fixture.w_q, d, 7)?;
    let k_proj = linear_proj_i8_q4_12(&x_norm_attn, rows, d, &fixture.w_k, d, 7)?;
    let v_proj = linear_proj_i8_q4_12(&x_norm_attn, rows, d, &fixture.w_v, d, 7)?;
    let ctx = attention_q4_12(
        &q,
        &k_proj,
        &v_proj,
        doc_ids,
        batch_size,
        t_len,
        cfg.n_heads,
        cfg.d_head,
        cfg.window_size,
        &fixture.luts.softmax_exp_q4_12,
        &mut softmax_queries,
    )?;

    let attn_out = linear_proj_i8_q4_12(&ctx, rows, d, &fixture.w_o, d, 7)?;
    let h_mid: Vec<i64> = x
        .iter()
        .zip(attn_out.iter())
        .map(|(&a, &b)| clamp_i16(a + b))
        .collect();

    let x_norm_mlp = rmsnorm_q4_12(
        &h_mid,
        rows,
        d,
        &fixture.luts.rmsnorm_inv_sqrt_q4_12,
        &mut rmsnorm_queries,
    )?;

    let gate = linear_proj_i8_q4_12(&x_norm_mlp, rows, d, &fixture.w_gate, d_ff, 7)?;
    let up = linear_proj_i8_q4_12(&x_norm_mlp, rows, d, &fixture.w_up, d_ff, 7)?;
    let mut h_swiglu = vec![0_i64; rows * d_ff];
    for idx in 0..rows * d_ff {
        let lut_idx = (gate[idx] as i16) as u16;
        let sg_i16 = fixture.luts.silu_q4_12[lut_idx as usize];
        silu_queries.push((lut_idx, sg_i16));
        let sg = i64::from(sg_i16);
        let prod = lift_signed_goldilocks(
            (goldilocks_from_i64(sg) * goldilocks_from_i64(up[idx])).as_canonical_u64(),
        )?;
        let (q_val, _) = rescale_euclid_checked(prod, 12)?;
        h_swiglu[idx] = clamp_i16(q_val);
    }

    let mut coeff = vec![0_i64; rows * k];
    for r in 0..rows {
        let hr = &h_swiglu[r * d_ff..(r + 1) * d_ff];
        for c in 0..k {
            let vc = &fixture.vpd_v[c * d_ff..(c + 1) * d_ff];
            let mut acc = F::ZERO;
            for b in 0..d_ff {
                acc += goldilocks_from_i64(hr[b]) * goldilocks_from_i64(i64::from(vc[b]));
            }
            coeff[r * k + c] = lift_signed_goldilocks(acc.as_canonical_u64())?;
        }
    }

    // Per-row Fiat-Shamir PGD challenge ensures strict BW0-B1 batch-size invariance
    let mut row_pgd_indices = Vec::with_capacity(batch_size);
    let mut row0_seed_hex = String::new();
    for b in 0..batch_size {
        let tok_row = &tokens[b * t_len..(b + 1) * t_len];
        let (s_hex, r_idx) = derive_pgd_row_index(
            fixture_digest,
            tok_row,
            &fixture.vpd_active_mask,
            cfg.pgd_bank_size,
        );
        if b == 0 {
            row0_seed_hex = s_hex;
        }
        row_pgd_indices.push(r_idx);
    }
    let seed_hex = row0_seed_hex;
    let pgd_row_idx = row_pgd_indices[0];

    let shift_vpd = 7 + s_v;
    let mut acc_s_vec = vec![0_i64; rows * d];
    let mut acc_sbar_vec = vec![0_i64; rows * d];
    let mut acc_delta_vec = vec![0_i64; rows * d];
    let mut acc_abl_vec = vec![0_i64; rows * d];
    let mut dz_s = vec![0_i64; rows * d];
    let mut dz_sbar = vec![0_i64; rows * d];
    let mut dz_delta = vec![0_i64; rows * d];
    let mut mlp_out_abl = vec![0_i64; rows * d];

    for r in 0..rows {
        let b_idx = r / t_len;
        let p_idx = row_pgd_indices[b_idx];
        let pgd_vec = &fixture.pgd_bank[p_idx * k..(p_idx + 1) * k];
        let cr = &coeff[r * k..(r + 1) * k];
        let hr = &h_swiglu[r * d_ff..(r + 1) * d_ff];
        for a in 0..d {
            let mut acc_s = F::ZERO;
            let mut acc_sbar = F::ZERO;
            let mut acc_abl = F::ZERO;
            for c in 0..k {
                let u_ca = goldilocks_from_i64(i64::from(fixture.vpd_u[c * d + a]));
                let term = goldilocks_from_i64(cr[c]) * u_ca;
                let active = fixture.vpd_active_mask[c];
                if active == 1 {
                    acc_s += term;
                    acc_abl += term;
                } else {
                    acc_sbar += term;
                    if pgd_vec[c] == 1 {
                        acc_abl += term;
                    }
                }
            }
            let mut acc_d = F::ZERO;
            let d_row = &fixture.vpd_delta[a * d_ff..(a + 1) * d_ff];
            for b in 0..d_ff {
                acc_d += goldilocks_from_i64(hr[b]) * goldilocks_from_i64(i64::from(d_row[b]));
            }
            let ls = lift_signed_goldilocks(acc_s.as_canonical_u64())?;
            let lsb = lift_signed_goldilocks(acc_sbar.as_canonical_u64())?;
            let ld = lift_signed_goldilocks(acc_d.as_canonical_u64())?;
            let la = lift_signed_goldilocks(acc_abl.as_canonical_u64())?;
            acc_s_vec[r * d + a] = ls;
            acc_sbar_vec[r * d + a] = lsb;
            acc_delta_vec[r * d + a] = ld;
            acc_abl_vec[r * d + a] = la;
            dz_s[r * d + a] = rescale_euclid_checked(ls, shift_vpd)?.0;
            dz_sbar[r * d + a] = rescale_euclid_checked(lsb, shift_vpd)?.0;
            dz_delta[r * d + a] = rescale_euclid_checked(ld, shift_vpd)?.0;
            mlp_out_abl[r * d + a] = clamp_i16(rescale_euclid_checked(la, shift_vpd)?.0);
        }
    }

    let mlp_out_base = linear_proj_i8_q4_12(&h_swiglu, rows, d_ff, &fixture.w_down, d, 7)?;
    let z_base: Vec<i64> = h_mid
        .iter()
        .zip(mlp_out_base.iter())
        .map(|(&a, &b)| clamp_i16(a + b))
        .collect();
    let z_abl: Vec<i64> = h_mid
        .iter()
        .zip(mlp_out_abl.iter())
        .map(|(&a, &b)| clamp_i16(a + b))
        .collect();

    let mut logits_base = vec![0_i64; rows * v_size];
    let mut logits_abl = vec![0_i64; rows * v_size];
    for r in 0..rows {
        let zb = &z_base[r * d..(r + 1) * d];
        let za = &z_abl[r * d..(r + 1) * d];
        for v in 0..v_size {
            let we = &fixture.w_embed[v * d..(v + 1) * d];
            let mut ab = F::ZERO;
            let mut aa = F::ZERO;
            for i in 0..d {
                let wf = goldilocks_from_i64(i64::from(we[i]));
                ab += goldilocks_from_i64(zb[i]) * wf;
                aa += goldilocks_from_i64(za[i]) * wf;
            }
            logits_base[r * v_size + v] = lift_signed_goldilocks(ab.as_canonical_u64())?;
            logits_abl[r * v_size + v] = lift_signed_goldilocks(aa.as_canonical_u64())?;
        }
    }

    let mut dz_s_last = vec![0_i64; batch_size * d];
    let mut q_proj_acc = vec![0_i64; batch_size * bk];
    let mut q_proj = vec![0_i64; batch_size * bk];
    let mut u_pub_fused = vec![0_i64; batch_size * bk];
    let mut dz_s_norm_sq: u128 = 0;
    let mut q_norm_sq: u128 = 0;
    let mut dz_delta_norm_sq: u128 = 0;

    for b in 0..batch_size {
        let last_off = (b * t_len + (t_len - 1)) * d;
        let dz_s_row = &dz_s[last_off..last_off + d];
        let dz_d_row = &dz_delta[last_off..last_off + d];
        dz_s_last[b * d..(b + 1) * d].copy_from_slice(dz_s_row);
        for i in 0..d {
            dz_s_norm_sq += (dz_s_row[i] as i128 * dz_s_row[i] as i128) as u128;
            dz_delta_norm_sq += (dz_d_row[i] as i128 * dz_d_row[i] as i128) as u128;
        }
        for j in 0..bk {
            let p_row = &fixture.bridge_p_k[j * d..(j + 1) * d];
            let m_row = &fixture.bridge_m_a[j * d..(j + 1) * d];
            let mut acc_q = F::ZERO;
            let mut acc_u = F::ZERO;
            for i in 0..d {
                let s_val = goldilocks_from_i64(dz_s_row[i]);
                let centered = goldilocks_from_i64(dz_s_row[i] - i64::from(fixture.bridge_mu_a[i]));
                acc_q += s_val * goldilocks_from_i64(i64::from(p_row[i]));
                acc_u += centered * goldilocks_from_i64(i64::from(m_row[i]));
            }
            let lq = lift_signed_goldilocks(acc_q.as_canonical_u64())?;
            let lu = lift_signed_goldilocks(acc_u.as_canonical_u64())?;
            q_proj_acc[b * bk + j] = lq;
            let qv = rescale_euclid_checked(lq, 16)?.0;
            let uv = rescale_euclid_checked(lu, 16)?.0;
            q_proj[b * bk + j] = qv;
            u_pub_fused[b * bk + j] = uv;
            q_norm_sq += (qv as i128 * qv as i128) as u128;
        }
    }

    let mut taps = vec![
        WitnessTap {
            tap_id: "01_post_rmsnorm_attn".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            shape: vec![batch_size, t_len, d],
            field_elems: to_goldilocks_vec(&x_norm_attn),
        },
        WitnessTap {
            tap_id: "02_post_attn_out".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            shape: vec![batch_size, t_len, d],
            field_elems: to_goldilocks_vec(&attn_out),
        },
        WitnessTap {
            tap_id: "03_post_rmsnorm_mlp".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            shape: vec![batch_size, t_len, d],
            field_elems: to_goldilocks_vec(&x_norm_mlp),
        },
        WitnessTap {
            tap_id: "04_post_swiglu_hidden".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            shape: vec![batch_size, t_len, d_ff],
            field_elems: to_goldilocks_vec(&h_swiglu),
        },
        WitnessTap {
            tap_id: "05_post_vpd_split.delta_z_S".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            shape: vec![batch_size, t_len, d],
            field_elems: to_goldilocks_vec(&dz_s),
        },
        WitnessTap {
            tap_id: "05_post_vpd_split.delta_z_Sbar".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            shape: vec![batch_size, t_len, d],
            field_elems: to_goldilocks_vec(&dz_sbar),
        },
        WitnessTap {
            tap_id: "05_post_vpd_split.delta_z_delta".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            shape: vec![batch_size, t_len, d],
            field_elems: to_goldilocks_vec(&dz_delta),
        },
        WitnessTap {
            tap_id: "06_post_mlp_residual".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            shape: vec![batch_size, t_len, d],
            field_elems: to_goldilocks_vec(&z_base),
        },
        WitnessTap {
            tap_id: "07_final_logits".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            shape: vec![batch_size, t_len, v_size],
            field_elems: to_goldilocks_vec(&logits_base),
        },
    ];

    if matches!(mode, RunMode::PrefillPlusAblatedSuffix | RunMode::FullAblatedReference) {
        taps.push(WitnessTap {
            tap_id: "06_post_mlp_residual.ablated".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            shape: vec![batch_size, t_len, d],
            field_elems: to_goldilocks_vec(&z_abl),
        });
        taps.push(WitnessTap {
            tap_id: "07_final_logits.ablated".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            shape: vec![batch_size, t_len, v_size],
            field_elems: to_goldilocks_vec(&logits_abl),
        });
        taps.push(WitnessTap {
            tap_id: "08_platonic_bridge.q_proj".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            shape: vec![batch_size, bk],
            field_elems: to_goldilocks_vec(&q_proj),
        });
        taps.push(WitnessTap {
            tap_id: "08_platonic_bridge.u_pub_fused".into(),
            layer_idx: hook_layer,
            recurrence_step: 0,
            shape: vec![batch_size, bk],
            field_elems: to_goldilocks_vec(&u_pub_fused),
        });
    }

    let logup_silu_queries = silu_queries.len() as u64;
    let logup_rmsnorm_queries = rmsnorm_queries.len() as u64;
    let logup_softmax_queries = softmax_queries.len() as u64;

    Ok(M0WitnessOutput {
        taps,
        r1_delta,
        pgd_row_idx,
        ablation_challenge_seed: seed_hex,
        logup_silu_queries,
        logup_rmsnorm_queries,
        logup_softmax_queries,
        nullspace_ok: verify_nullspace_bound(dz_s_norm_sq, q_norm_sq, 9500, 12),
        delta_cap_ok: verify_delta_activation_cap(dz_delta_norm_sq, dz_s_norm_sq, 5000),
        prover_trace: M0ProverTrace {
            batch_size,
            rows,
            h_mid,
            h_swiglu,
            vpd_coeff: coeff,
            acc_s: acc_s_vec,
            acc_sbar: acc_sbar_vec,
            acc_delta: acc_delta_vec,
            acc_abl: acc_abl_vec,
            mlp_out_abl,
            dz_s_last,
            q_proj_acc,
            logits_base,
            logits_abl,
            row_pgd_indices,
            dz_s_norm_sq,
            q_norm_sq,
            dz_delta_norm_sq,
            silu_queries,
            rmsnorm_queries,
            softmax_queries,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn goldilocks_ext2_ring_laws_hold() {
        let a = GoldilocksExt2 {
            c0: GoldilocksF::from_i64(-13),
            c1: GoldilocksF::from_i64(27),
        };
        let b = GoldilocksExt2 {
            c0: GoldilocksF::from_i64(9),
            c1: GoldilocksF::from_i64(-4),
        };
        assert_eq!(a.mul(b), b.mul(a));
        assert_eq!(a.add(b).sub(b), a);
    }

    #[test]
    fn eq_evals_sum_to_one() {
        let pts = vec![
            GoldilocksExt2 { c0: GoldilocksF(11), c1: GoldilocksF(29) },
            GoldilocksExt2 { c0: GoldilocksF(73), c1: GoldilocksF(5) },
            GoldilocksExt2 { c0: GoldilocksF(101), c1: GoldilocksF(3) },
        ];
        let evals = eq_evals_ext2(&pts);
        assert_eq!(evals.len(), 8);
        let sum = evals.into_iter().fold(GoldilocksExt2::ZERO, |acc, x| acc.add(x));
        assert_eq!(sum, GoldilocksExt2::ONE);
    }
}
