//! Real Plonky3 `0.8.0` Goldilocks + BLAKE3 + Johnson-bound `p3-whir` multilinear PCS wrapper.
//!
//! Enforces:
//! - Base field: Goldilocks `F_p` (`p = 2^64 - 2^32 + 1`)
//! - Extension field: `F_{p^2} = F_p[X] / (X^2 - 7)` (`BinomialExtensionField<Goldilocks, 2>`)
//! - Commitment hash: SIMD-batched BLAKE3 (`p3_blake3::Blake3`)
//! - Soundness regime: strictly `SecurityAssumption::JohnsonBound` (>= 100 bits, `rho_0 <= 1/4`)
//! - Proof-of-work grinding: >= 16 bits via `SerializingChallenger64`

use p3_blake3::Blake3;
use p3_challenger::{HashChallenger, SerializingChallenger64};
use p3_commit::MultilinearPcs;
use p3_dft::Radix2DFTSmallBatch;
use p3_field::extension::BinomialExtensionField;
use p3_field::{BasedVectorSpace, PrimeCharacteristicRing, PrimeField64};
use p3_goldilocks::Goldilocks;
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::{MerkleCap, MerkleTreeMmcs};
use p3_multilinear_util::point::Point;
use p3_sumcheck::layout::{Layout as _, SuffixProver, Table, observe_commitment};
use p3_sumcheck::{OpeningBatch, OpeningProtocol, PrescribedPointPcs, TableShape, TableSpec};
use p3_symmetric::{CompressionFunctionFromHasher, SerializingHasher};
use p3_whir::parameters::{
    FoldingFactor, ProtocolParameters, SecurityAssumption, WhirConfig,
};
use p3_whir::pcs::proof::PcsProof;
use p3_whir::pcs::prover::WhirProver;
use p3_whir::WhirProverData;
use pknt_ir::{blake3_hex, PkntError, GOLDILOCKS_P};
use serde::{Deserialize, Serialize};

use crate::WhirParams;

/// Base Goldilocks field `F_p`, `p = 2^64 - 2^32 + 1`.
pub type F = Goldilocks;
/// Quadratic challenge extension `F_{p^2} = F_p[X] / (X^2 - 7)`.
pub type EF = BinomialExtensionField<F, 2>;
/// Underlying byte hash (SIMD BLAKE3).
pub type ByteHash = Blake3;
/// Field-serializing BLAKE3 leaf hasher.
pub type LeafHash = SerializingHasher<ByteHash>;
/// 2-to-1 BLAKE3 Merkle compression function.
pub type Compress = CompressionFunctionFromHasher<ByteHash, 2, 32>;
/// BLAKE3 Merkle-tree MMCS over Goldilocks rows.
pub type PkntMmcs = MerkleTreeMmcs<F, u8, LeafHash, Compress, 2, 32>;
/// Fiat-Shamir challenger over Goldilocks backed by BLAKE3 hash stream.
pub type PkntChallenger = SerializingChallenger64<F, HashChallenger<u8, ByteHash, 32>>;
/// Two-adic radix-2 DFT for Goldilocks Reed-Solomon encoding.
pub type PkntDft = Radix2DFTSmallBatch<F>;
/// Multilinear layout strategy used with `p3-whir`.
pub type PkntLayout = SuffixProver<F, EF>;
/// Concrete Plonky3 Johnson-bound WHIR multilinear PCS.
pub type PkntWhirPcs = WhirProver<EF, F, PkntDft, PkntMmcs, PkntChallenger, PkntLayout>;
/// Concrete Plonky3 WHIR PCS proof type.
pub type PkntPcsProof = PcsProof<F, EF, PkntMmcs>;
/// Concrete Merkle cap commitment (height 0 -> single 32-byte root).
pub type PkntCommitment = MerkleCap<F, [u8; 32]>;

/// Converts a signed `i64` into canonical Goldilocks `F`.
#[inline]
pub fn goldilocks_from_i64(v: i64) -> F {
    if v >= 0 {
        F::from_u64((v as u64) % GOLDILOCKS_P)
    } else {
        let mag = (-(v as i128)) as u64 % GOLDILOCKS_P;
        if mag == 0 {
            F::ZERO
        } else {
            F::from_u64(GOLDILOCKS_P - mag)
        }
    }
}

/// Converts a canonical Goldilocks element to its `u64` representative in `[0, p)`.
#[inline]
pub fn goldilocks_to_u64(x: F) -> u64 {
    x.as_canonical_u64()
}

/// Builds an `EF` element `c0 + c1 * X` from canonical `u64` coordinates.
#[inline]
pub fn ef_from_u64_pair(c0: u64, c1: u64) -> EF {
    EF::from_basis_coefficients_slice(&[F::from_u64(c0), F::from_u64(c1)])
        .expect("degree-2 basis slice")
}

/// Checked canonical parser for an `EF` element `c0 + c1 * X`, rejecting `>= GOLDILOCKS_P`.
#[inline]
pub fn try_ef_from_u64_pair(c0: u64, c1: u64) -> Result<EF, PkntError> {
    if c0 >= GOLDILOCKS_P {
        return Err(PkntError::NonCanonicalFieldElement(c0));
    }
    if c1 >= GOLDILOCKS_P {
        return Err(PkntError::NonCanonicalFieldElement(c1));
    }
    Ok(ef_from_u64_pair(c0, c1))
}

/// Extracts canonical `(c0, c1)` coordinates from an `EF` element.
#[inline]
pub fn ef_to_u64_pair(e: EF) -> (u64, u64) {
    let coeffs: &[F] = e.as_basis_coefficients_slice();
    (
        coeffs[0].as_canonical_u64(),
        coeffs[1].as_canonical_u64(),
    )
}

/// Evaluates a multilinear polynomial `evals` (length `2^n`, MSB-first hypercube order) at `point`.
pub fn eval_multilinear_ext(evals: &[F], point: &[EF]) -> EF {
    let n = point.len();
    assert_eq!(evals.len(), 1usize << n, "multilinear table length must be 2^n");
    let mut layer: Vec<EF> = evals.iter().map(|&v| EF::from(v)).collect();
    for &r in point {
        let half = layer.len() / 2;
        let one_minus_r = EF::ONE - r;
        let mut next = Vec::with_capacity(half);
        for i in 0..half {
            next.push(layer[i] * one_minus_r + layer[i + half] * r);
        }
        layer = next;
    }
    layer[0]
}

/// Builds a fresh domain-separated BLAKE3 `SerializingChallenger64`.
pub fn new_p3_challenger(domain_sep: &[u8]) -> PkntChallenger {
    let mut seed = Vec::with_capacity(24 + domain_sep.len());
    seed.extend_from_slice(b"pknt-p3-whir-v0.1\0");
    seed.extend_from_slice(domain_sep);
    SerializingChallenger64::from_hasher(seed, Blake3)
}

fn new_mmcs() -> PkntMmcs {
    PkntMmcs::new(
        LeafHash::new(Blake3),
        Compress::new(Blake3),
        0, // cap_height = 0 -> single 32-byte BLAKE3 Merkle root
    )
}

/// Computes valid intermediate round log-inverse rates for a WHIR folding schedule.
fn build_round_log_inv_rates(
    num_variables: usize,
    starting_log_inv_rate: usize,
    folding_factor: &FoldingFactor,
) -> Result<Vec<usize>, PkntError> {
    let (num_rounds, _) = folding_factor
        .compute_number_of_rounds(num_variables)
        .map_err(|e| PkntError::InvalidFixture(format!("WHIR folding schedule error: {e}")))?;
    let mut rates = Vec::with_capacity(num_rounds);
    let mut rate = starting_log_inv_rate;
    for round in 0..num_rounds {
        rate += folding_factor.at_round(round).saturating_sub(1);
        rates.push(rate);
    }
    Ok(rates)
}

/// Instantiates a Johnson-bound `p3-whir` PCS over Goldilocks `F_p` / `F_{p^2}` and BLAKE3.
pub fn build_johnson_whir_pcs(
    num_variables: usize,
    params: &WhirParams,
) -> Result<PkntWhirPcs, PkntError> {
    params.validate()?;
    let starting_log_inv_rate = params.initial_rate_inv.trailing_zeros() as usize;
    let fold_k = params.folding_factor as usize;
    let folding_factor = FoldingFactor::Constant(fold_k);
    let round_log_inv_rates =
        build_round_log_inv_rates(num_variables, starting_log_inv_rate, &folding_factor)?;

    let protocol_params = ProtocolParameters {
        starting_log_inv_rate,
        round_log_inv_rates,
        folding_factor,
        soundness_type: SecurityAssumption::JohnsonBound,
        security_level: params.target_security_bits as usize,
        pow_bits: params.pow_grinding_bits as usize,
    };

    let config = WhirConfig::<EF, F, PkntChallenger>::new(num_variables, protocol_params)
        .map_err(|e| PkntError::InvalidFixture(format!("WHIR config rejected: {e}")))?;

    let dft = Radix2DFTSmallBatch::<F>::new(1usize << config.max_fft_size());
    let mmcs = new_mmcs();
    Ok(WhirProver::new(config, dft, mmcs))
}

/// Serialized public commitment metadata for a set of multilinear tables committed under `p3-whir`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhirCommittedSet {
    /// Domain separator binding this commitment to its logical role (static weights vs dynamic trace).
    pub domain_sep: String,
    /// Number of variables per committed table (each table has `2^table_vars[i]` evaluations).
    pub table_vars: Vec<usize>,
    /// Original logical length before power-of-two / min-fold padding.
    pub logical_lens: Vec<usize>,
    /// Total stacked variables committed to WHIR.
    pub stacked_num_vars: usize,
    /// Raw 32-byte BLAKE3 Merkle root from `MerkleTreeMmcs`.
    pub root_bytes: [u8; 32],
    /// Canonical `0x...` hex representation of `root_bytes`.
    pub root_hex: String,
}

impl WhirCommittedSet {
    /// Reconstructs the Plonky3 `MerkleCap` commitment from the stored 32-byte root.
    pub fn to_merkle_cap(&self) -> Result<PkntCommitment, PkntError> {
        let expected_hex = format!("0x{}", hex_encode(&self.root_bytes));
        if self.root_hex != expected_hex {
            return Err(PkntError::Bw0Divergence {
                tap_id: "whir.commitment".into(),
                layer_idx: 0,
                recurrence_step: 0,
                reason: format!(
                    "commitment root_hex {} != root_bytes {}",
                    self.root_hex, expected_hex
                ),
            });
        }
        Ok(MerkleCap::new(vec![self.root_bytes]))
    }
}

/// Active prover session holding WHIR prover data ready for one or more prescribed-point openings.
pub struct WhirProverSession {
    pub commitment_meta: WhirCommittedSet,
    pub pcs: PkntWhirPcs,
    pub prover_data: WhirProverData<F, EF, PkntMmcs, PkntLayout>,
    pub post_commit_challenger: PkntChallenger,
}

/// Serializable cryptographic WHIR opening proof at prescribed multilinear points.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhirOpeningProof {
    /// Table index for each prescribed opening query.
    pub query_table_indices: Vec<usize>,
    /// Claimed evaluations `(c0, c1)` in `F_{p^2}` for each query (verified cryptographically).
    pub claimed_evals: Vec<(u64, u64)>,
    /// Postcard-encoded Plonky3 `PcsProof` (STIR queries, Merkle paths, folding sumchecks, PoW).
    pub pcs_proof_bytes: Vec<u8>,
    /// BLAKE3 digest of `pcs_proof_bytes` (`0x...`).
    pub proof_blob_hash: String,
    /// Reported Johnson-bound algebraic security bits from `PrescribedPointPcs::prescribed_security`.
    pub prescribed_security_bits_x100: u32,
}

/// Pads a slice of Goldilocks field elements with zeros to `max(next_pow2(len), 1 << min_vars)`.
pub fn pad_poly_to_min_vars(values: &[F], min_vars: usize) -> (Vec<F>, usize) {
    let min_len = 1usize << min_vars;
    let target_len = values.len().max(1).next_power_of_two().max(min_len);
    let mut padded = Vec::with_capacity(target_len);
    padded.extend_from_slice(values);
    padded.resize(target_len, F::ZERO);
    let num_vars = target_len.trailing_zeros() as usize;
    (padded, num_vars)
}

/// Builds an `OpeningProtocol` opening column 0 of each queried table at its prescribed point.
fn build_opening_protocol(
    table_vars: &[usize],
    query_table_indices: &[usize],
    min_fold_vars: usize,
) -> Result<(OpeningProtocol, Vec<usize>), PkntError> {
    let mut batches_per_table: Vec<Vec<OpeningBatch<usize>>> = vec![Vec::new(); table_vars.len()];
    let mut query_order_map: Vec<Vec<usize>> = vec![Vec::new(); table_vars.len()];

    for (q_idx, &t_idx) in query_table_indices.iter().enumerate() {
        if t_idx >= table_vars.len() {
            return Err(PkntError::InvalidFixture(format!(
                "query table index {t_idx} out of range (num_tables={})",
                table_vars.len()
            )));
        }
        batches_per_table[t_idx].push(OpeningBatch::new(vec![0], Vec::new()));
        query_order_map[t_idx].push(q_idx);
    }

    let specs: Vec<TableSpec> = table_vars
        .iter()
        .enumerate()
        .map(|(t_idx, &nv)| TableSpec::new(TableShape::new(nv, 1), batches_per_table[t_idx].clone()))
        .collect();

    let protocol = OpeningProtocol::new(specs).pad_to_min_num_variables(min_fold_vars);

    // `protocol.iter_openings()` yields queries grouped by table_idx in ascending order.
    let flat_query_order: Vec<usize> = query_order_map.into_iter().flatten().collect();
    Ok((protocol, flat_query_order))
}

/// Commits a list of multilinear polynomials using Johnson-bound `p3-whir` + BLAKE3 Merkle trees.
pub fn commit_multilinear_tables(
    tables_raw: &[Vec<F>],
    params: &WhirParams,
    domain_sep: &str,
) -> Result<(WhirCommittedSet, WhirProverSession), PkntError> {
    params.validate()?;
    if tables_raw.is_empty() {
        return Err(PkntError::InvalidFixture(
            "cannot commit empty table list".into(),
        ));
    }
    let min_vars = params.folding_factor as usize;
    let mut tables = Vec::with_capacity(tables_raw.len());
    let mut table_vars = Vec::with_capacity(tables_raw.len());
    let mut logical_lens = Vec::with_capacity(tables_raw.len());

    for raw in tables_raw {
        logical_lens.push(raw.len());
        let (padded, nv) = pad_poly_to_min_vars(raw, min_vars);
        let width = padded.len();
        table_vars.push(nv);
        tables.push(Table::new(RowMajorMatrix::new(padded, width)));
    }

    let witness = PkntLayout::new_witness(tables, min_vars);
    let stacked_num_vars = witness.num_variables();
    let pcs = build_johnson_whir_pcs(stacked_num_vars, params)?;

    let mut challenger = new_p3_challenger(domain_sep.as_bytes());
    let (commitment, prover_data) =
        <PkntWhirPcs as MultilinearPcs<EF, PkntChallenger>>::commit(&pcs, witness, &mut challenger)
            .map_err(|e| PkntError::InvalidFixture(format!("WHIR commit failed: {e}")))?;

    let root_bytes = commitment.roots()[0];
    let root_hex = format!("0x{}", hex_encode(&root_bytes));
    let commitment_meta = WhirCommittedSet {
        domain_sep: domain_sep.to_string(),
        table_vars,
        logical_lens,
        stacked_num_vars,
        root_bytes,
        root_hex,
    };

    let session = WhirProverSession {
        commitment_meta: commitment_meta.clone(),
        pcs,
        prover_data,
        post_commit_challenger: challenger,
    };
    Ok((commitment_meta, session))
}

/// Opens a previously committed `WhirProverSession` at caller-prescribed multilinear points.
///
/// Each query is `(table_idx, point_coords)` where `point_coords.len() == table_vars[table_idx]`
/// (or shorter if padded — caller coordinates are MSB-padded with `EF::ZERO` to `table_vars[table_idx]`).
pub fn open_at_prescribed_points(
    session: &WhirProverSession,
    queries: &[(usize, Vec<EF>)],
    params: &WhirParams,
) -> Result<WhirOpeningProof, PkntError> {
    params.validate()?;
    let min_fold_vars = params.folding_factor as usize;
    let query_table_indices: Vec<usize> = queries.iter().map(|(t, _)| *t).collect();
    let (protocol, flat_order) = build_opening_protocol(
        &session.commitment_meta.table_vars,
        &query_table_indices,
        min_fold_vars,
    )?;

    let mut ordered_points: Vec<Point<EF>> = Vec::with_capacity(flat_order.len());
    for &orig_idx in &flat_order {
        let (t_idx, ref coords) = queries[orig_idx];
        let target_nv = session.commitment_meta.table_vars[t_idx];
        ordered_points.push(pad_point_to_vars(coords, target_nv, min_fold_vars)?);
    }

    let security_bits_x100 = session
        .pcs
        .prescribed_security(&protocol)
        .map(|s| (s.error().bits() * 100.0).round().max(0.0) as u32)
        .unwrap_or(0);

    let mut challenger = session.post_commit_challenger.clone();
    let pcs_proof = session
        .pcs
        .open_at(
            session.prover_data.clone(),
            &protocol,
            &ordered_points,
            &mut challenger,
        )
        .map_err(|e| PkntError::InvalidFixture(format!("WHIR open_at failed: {e}")))?;

    // Map evaluations back into caller's query order.
    let mut claimed_evals = vec![(0_u64, 0_u64); queries.len()];
    for (ordered_pos, &orig_idx) in flat_order.iter().enumerate() {
        let eval_ef = pcs_proof.evals[ordered_pos].current()[0];
        claimed_evals[orig_idx] = ef_to_u64_pair(eval_ef);
    }

    let pcs_proof_bytes = postcard::to_allocvec(&pcs_proof)
        .map_err(|e| PkntError::InvalidFixture(format!("postcard encode WHIR proof failed: {e}")))?;
    let proof_blob_hash = blake3_hex(&pcs_proof_bytes);

    Ok(WhirOpeningProof {
        query_table_indices,
        claimed_evals,
        pcs_proof_bytes,
        proof_blob_hash,
        prescribed_security_bits_x100: security_bits_x100,
    })
}

/// Cryptographically verifies a `WhirOpeningProof` against a `WhirCommittedSet` at prescribed points.
///
/// Rejects fail-closed on:
/// - non-Johnson-bound parameters,
/// - commitment root mismatch or proof hash mismatch,
/// - corrupted STIR queries, Merkle paths, OOD evaluations, folding sumchecks, or PoW witness,
/// - mismatched claimed evaluations vs verified WHIR evaluations.
pub fn verify_at_prescribed_points(
    commitment_meta: &WhirCommittedSet,
    proof: &WhirOpeningProof,
    queries: &[(usize, Vec<EF>)],
    params: &WhirParams,
) -> Result<Vec<EF>, PkntError> {
    params.validate()?;
    let cap = commitment_meta.to_merkle_cap()?;

    let actual_blob_hash = blake3_hex(&proof.pcs_proof_bytes);
    if actual_blob_hash != proof.proof_blob_hash {
        return Err(PkntError::Bw0Divergence {
            tap_id: "whir.proof_blob_hash".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!(
                "WHIR proof blob hash mismatch: computed {actual_blob_hash} != claimed {}",
                proof.proof_blob_hash
            ),
        });
    }

    if queries.len() != proof.query_table_indices.len()
        || queries.len() != proof.claimed_evals.len()
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: "whir.query_count".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "query count mismatch against opening proof".into(),
        });
    }
    for (i, &(t_idx, _)) in queries.iter().enumerate() {
        if t_idx != proof.query_table_indices[i] {
            return Err(PkntError::Bw0Divergence {
                tap_id: "whir.query_table".into(),
                layer_idx: 0,
                recurrence_step: 0,
                reason: format!("query {i} table mismatch"),
            });
        }
    }

    let pcs_proof: PkntPcsProof = postcard::from_bytes(&proof.pcs_proof_bytes).map_err(|e| {
        PkntError::Bw0Divergence {
            tap_id: "whir.decode".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!("corrupted WHIR proof encoding: {e}"),
        }
    })?;

    let min_fold_vars = params.folding_factor as usize;
    const MAX_WHIR_VARS: usize = 28;
    if commitment_meta.table_vars.is_empty()
        || commitment_meta.table_vars.len() != commitment_meta.logical_lens.len()
        || commitment_meta
            .table_vars
            .iter()
            .any(|&nv| nv < min_fold_vars || nv > MAX_WHIR_VARS)
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: "whir.table_vars".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "invalid WHIR committed table_vars metadata".into(),
        });
    }
    let (protocol, flat_order) = build_opening_protocol(
        &commitment_meta.table_vars,
        &proof.query_table_indices,
        min_fold_vars,
    )?;
    let total_cells = protocol.checked_num_cells().ok_or_else(|| PkntError::Bw0Divergence {
        tap_id: "whir.stacked_num_vars".into(),
        layer_idx: 0,
        recurrence_step: 0,
        reason: "WHIR stacked cell count overflow".into(),
    })?;
    let expected_stacked_vars = (total_cells
        .max(1)
        .checked_next_power_of_two()
        .ok_or_else(|| PkntError::Bw0Divergence {
            tap_id: "whir.stacked_num_vars".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "WHIR stacked cell count next_power_of_two overflow".into(),
        })?
        .trailing_zeros() as usize)
        .max(min_fold_vars);
    if commitment_meta.stacked_num_vars != expected_stacked_vars
        || commitment_meta.stacked_num_vars > MAX_WHIR_VARS
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: "whir.stacked_num_vars".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!(
                "WHIR stacked_num_vars {} does not match expected {} or exceeds bound",
                commitment_meta.stacked_num_vars,
                expected_stacked_vars
            ),
        });
    }

    let mut ordered_points: Vec<Point<EF>> = Vec::with_capacity(flat_order.len());
    for &orig_idx in &flat_order {
        let (t_idx, ref coords) = queries[orig_idx];
        let target_nv = commitment_meta.table_vars[t_idx];
        ordered_points.push(pad_point_to_vars(coords, target_nv, min_fold_vars)?);
    }

    let pcs = build_johnson_whir_pcs(commitment_meta.stacked_num_vars, params)?;
    let mut challenger = new_p3_challenger(commitment_meta.domain_sep.as_bytes());
    observe_commitment::<F, _, _>(&mut challenger, cap.clone());

    let verified_ordered = pcs
        .verify_at(&cap, &pcs_proof, &protocol, &ordered_points, &mut challenger)
        .map_err(|e| PkntError::Bw0Divergence {
            tap_id: "whir.verify_at".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!("Johnson-bound WHIR cryptographic verification failed: {e}"),
        })?;

    if verified_ordered.len() != flat_order.len() {
        return Err(PkntError::Bw0Divergence {
            tap_id: "whir.eval_count".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "WHIR verified evaluation count disagrees with query count".into(),
        });
    }
    let mut out_evals = vec![EF::ZERO; queries.len()];
    for (ordered_pos, &orig_idx) in flat_order.iter().enumerate() {
        let cur = verified_ordered[ordered_pos].current();
        if cur.is_empty() {
            return Err(PkntError::Bw0Divergence {
                tap_id: "whir.eval_empty".into(),
                layer_idx: 0,
                recurrence_step: 0,
                reason: "empty WHIR verified evaluation entry".into(),
            });
        }
        let verified_ef = cur[0];
        let (c0, c1) = proof.claimed_evals[orig_idx];
        let claimed_ef = try_ef_from_u64_pair(c0, c1)?;
        if verified_ef != claimed_ef {
            return Err(PkntError::Bw0Divergence {
                tap_id: "whir.eval_mismatch".into(),
                layer_idx: 0,
                recurrence_step: 0,
                reason: format!(
                    "query {orig_idx} claimed eval does not match WHIR-verified evaluation"
                ),
            });
        }
        out_evals[orig_idx] = verified_ef;
    }
    Ok(out_evals)
}

fn pad_point_to_vars(
    coords: &[EF],
    target_nv: usize,
    min_fold_vars: usize,
) -> Result<Point<EF>, PkntError> {
    if coords.len() > target_nv {
        return Err(PkntError::InvalidFixture(format!(
            "query point len {} exceeds committed table vars {}",
            coords.len(),
            target_nv
        )));
    }
    if coords.len() < target_nv && target_nv > min_fold_vars {
        return Err(PkntError::Bw0Divergence {
            tap_id: "whir.point_arity".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: format!(
                "query point len {} < committed table vars {} (zero-padding forbidden above min_fold_vars={})",
                coords.len(),
                target_nv,
                min_fold_vars
            ),
        });
    }
    let mut full = Vec::with_capacity(target_nv);
    // Zero-padding a polynomial at indices >= 2^k puts non-zero entries in the leading 0-prefix,
    // so MSB coordinates beyond `coords.len()` are fixed to 0 (permitted only at `min_fold_vars`).
    for _ in 0..(target_nv - coords.len()) {
        full.push(EF::ZERO);
    }
    full.extend_from_slice(coords);
    Ok(Point::new(full))
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn johnson_bound_whir_commit_open_verify_and_reject_tamper() {
        let params = WhirParams::johnson_100bit();
        // Two tables: 256 elems (8 vars) and 64 elems (6 vars)
        let poly0: Vec<F> = (0..256_i64)
            .map(|i| goldilocks_from_i64((i * 17 - 93) % 1000))
            .collect();
        let poly1: Vec<F> = (0..64_i64)
            .map(|i| goldilocks_from_i64((i * 31 - 40) % 500))
            .collect();

        let (commit_meta, session) =
            commit_multilinear_tables(&[poly0.clone(), poly1.clone()], &params, "test-m1-whir")
                .expect("commit failed");

        let pt0: Vec<EF> = (0..8)
            .map(|i| ef_from_u64_pair(100 + i * 7, 200 + i * 13))
            .collect();
        let pt1: Vec<EF> = (0..6)
            .map(|i| ef_from_u64_pair(55 + i * 11, 77 + i * 19))
            .collect();

        let expected0 = eval_multilinear_ext(&poly0, &pt0);
        let expected1 = eval_multilinear_ext(&poly1, &pt1);

        let queries = vec![(0, pt0.clone()), (1, pt1.clone())];
        let proof = open_at_prescribed_points(&session, &queries, &params).expect("open failed");
        assert_eq!(ef_from_u64_pair(proof.claimed_evals[0].0, proof.claimed_evals[0].1), expected0);
        assert_eq!(ef_from_u64_pair(proof.claimed_evals[1].0, proof.claimed_evals[1].1), expected1);

        // Honest verification passes
        let verified = verify_at_prescribed_points(&commit_meta, &proof, &queries, &params)
            .expect("honest WHIR verification failed");
        assert_eq!(verified, vec![expected0, expected1]);

        // Tamper 1: mutate claimed evaluation
        let mut bad_eval = proof.clone();
        bad_eval.claimed_evals[0].0 = bad_eval.claimed_evals[0].0.wrapping_add(1);
        assert!(verify_at_prescribed_points(&commit_meta, &bad_eval, &queries, &params).is_err());

        // Tamper 2: flip 1 bit inside serialized WHIR proof bytes (updating hash to bypass hash check)
        let mut bad_bytes = proof.clone();
        let mid = bad_bytes.pcs_proof_bytes.len() / 2;
        bad_bytes.pcs_proof_bytes[mid] ^= 0x01;
        bad_bytes.proof_blob_hash = blake3_hex(&bad_bytes.pcs_proof_bytes);
        assert!(verify_at_prescribed_points(&commit_meta, &bad_bytes, &queries, &params).is_err());

        // Tamper 3: mutate commitment root
        let mut bad_root = commit_meta.clone();
        bad_root.root_bytes[0] ^= 0x80;
        bad_root.root_hex = format!("0x{}", hex_encode(&bad_root.root_bytes));
        assert!(verify_at_prescribed_points(&bad_root, &proof, &queries, &params).is_err());

        // Tamper 4: shift verifier query point
        let mut bad_queries = queries.clone();
        bad_queries[0].1[0] += EF::ONE;
        assert!(verify_at_prescribed_points(&commit_meta, &proof, &bad_queries, &params).is_err());

        // Tamper 5: non-canonical Goldilocks coordinate (>= GOLDILOCKS_P) rejected
        assert!(try_ef_from_u64_pair(GOLDILOCKS_P, 0).is_err());
        assert!(try_ef_from_u64_pair(0, GOLDILOCKS_P).is_err());

        // Tamper 6: short query point on table larger than min_fold_vars rejected (no silent zero-pad)
        let short_queries = vec![(0, vec![]), (1, pt1)];
        assert!(verify_at_prescribed_points(&commit_meta, &proof, &short_queries, &params).is_err());
    }
}
