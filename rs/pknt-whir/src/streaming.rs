//! Host-RAM Reed-Solomon codeword streaming for 1B+ dense transformer proving under 16 GiB VRAM.
//!
//! At Johnson-bound rate `rho_0 = 1/4`, a 1B-parameter model (`~2^30` Goldilocks elements)
//! expands to a `32 GiB` static Reed-Solomon codeword (`4 * 2^30 * 8 B`), which overflows a
//! 16 GiB GPU workstation if materialized monolithically.
//!
//! `HostRamCodewordStreamer` partitions static weights into power-of-two layer slabs, commits
//! each slab sequentially through real Johnson-bound `p3-whir` inside a bounded device working
//! buffer (`<= 16 GiB`), spills committed slabs to host RAM / disk backing store, aggregates
//! slab roots into a canonical BLAKE3 Merkle super-root, and reloads only the active slab on
//! demand during Phase 1 openings.

use std::fs;
use std::path::{Path, PathBuf};

use pknt_ir::{blake3_hex, PkntError};
use serde::{Deserialize, Serialize};

use crate::pcs::{
    commit_multilinear_tables, open_at_prescribed_points, verify_at_prescribed_points,
    WhirCommittedSet, WhirOpeningProof, EF, F,
};
use crate::WhirParams;

/// Default workstation discrete GPU VRAM ceiling (16 GiB).
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Quantitative memory budget plan for streaming a dense transformer's static RS codeword.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamingBudgetReport {
    pub model_name: String,
    pub total_params: u64,
    pub num_slabs: usize,
    pub slab_num_vars: usize,
    pub initial_rate_inv: u32,
    pub unstreamed_rs_codeword_bytes: u64,
    pub per_slab_rs_codeword_bytes: u64,
    pub per_slab_merkle_tree_bytes: u64,
    pub dynamic_phase1_headroom_bytes: u64,
    pub peak_device_working_bytes: u64,
    pub device_vram_limit_bytes: u64,
    pub fits_within_vram_budget: bool,
}

/// Computes the exact Reed-Solomon codeword + Merkle working-set budget for a dense transformer.
pub fn plan_1b_streaming_budget(
    model_name: &str,
    num_slabs: usize,
    slab_num_vars: usize,
    params: &WhirParams,
    device_vram_limit_bytes: u64,
    dynamic_phase1_headroom_bytes: u64,
) -> Result<StreamingBudgetReport, PkntError> {
    params.validate()?;
    if num_slabs == 0 || !num_slabs.is_power_of_two() {
        return Err(PkntError::InvalidFixture(
            "num_slabs must be a positive power of two".into(),
        ));
    }
    let slab_elems = 1_u64
        .checked_shl(slab_num_vars as u32)
        .ok_or_else(|| PkntError::InvalidFixture("slab_num_vars overflow".into()))?;
    let total_params = slab_elems.saturating_mul(num_slabs as u64);
    let rate_inv = u64::from(params.initial_rate_inv);
    let fold_group = 1_u64 << params.folding_factor;

    // Goldilocks F = 8 bytes per element
    let per_slab_rs_bytes = slab_elems.saturating_mul(rate_inv).saturating_mul(8);
    let unstreamed_rs_bytes = per_slab_rs_bytes.saturating_mul(num_slabs as u64);
    // Merkle tree has (2 * num_leaves - 1) 32-byte BLAKE3 digests, where leaves = rs_len / fold_group
    let num_leaves = (slab_elems.saturating_mul(rate_inv)) / fold_group.max(1);
    let per_slab_merkle_bytes = num_leaves.saturating_mul(2).saturating_mul(32);

    // Peak device working set during Phase 1: 1 active streamed slab (RS + Merkle) + dynamic trace budget
    let peak_device_working_bytes = per_slab_rs_bytes
        .saturating_add(per_slab_merkle_bytes)
        .saturating_add(dynamic_phase1_headroom_bytes);

    Ok(StreamingBudgetReport {
        model_name: model_name.to_string(),
        total_params,
        num_slabs,
        slab_num_vars,
        initial_rate_inv: params.initial_rate_inv,
        unstreamed_rs_codeword_bytes: unstreamed_rs_bytes,
        per_slab_rs_codeword_bytes: per_slab_rs_bytes,
        per_slab_merkle_tree_bytes: per_slab_merkle_bytes,
        dynamic_phase1_headroom_bytes,
        peak_device_working_bytes,
        device_vram_limit_bytes,
        fits_within_vram_budget: peak_device_working_bytes <= device_vram_limit_bytes,
    })
}

/// Canonical 1B dense transformer preset: 32 slabs x 2^25 params = 1,073,741,824 params (1.07B).
/// Unstreamed RS codeword = 32 GiB (OOM on 16 GiB GPU); streamed peak = ~2.25 GiB (fits easily!).
pub fn canonical_1b_dense_budget() -> Result<StreamingBudgetReport, PkntError> {
    plan_1b_streaming_budget(
        "dense-1b-swiglu-32l",
        32,
        25,
        &WhirParams::johnson_100bit(),
        DEFAULT_VRAM_BUDGET_BYTES,
        1024 * 1024 * 1024, // 1 GiB reserved for dynamic Phase 1 trace & sumcheck buffers
    )
}

/// Binary Merkle authentication path proving a layer slab root belongs to `global_static_root`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlabInclusionProof {
    pub slab_index: usize,
    pub num_slabs: usize,
    pub siblings: Vec<[u8; 32]>,
}

/// Public commitment header for a host-RAM streamed multi-layer static model commitment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamedStaticCommitment {
    pub model_name: String,
    pub num_slabs: usize,
    pub slab_commitments: Vec<WhirCommittedSet>,
    pub global_static_root_bytes: [u8; 32],
    pub global_static_root_hex: String,
    pub peak_working_bytes: u64,
    pub device_vram_limit_bytes: u64,
}

/// Verifiable opening of a single layer slab backed by host-RAM streaming.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamedSlabOpening {
    pub slab_index: usize,
    pub slab_commitment: WhirCommittedSet,
    pub inclusion_proof: SlabInclusionProof,
    pub whir_opening: WhirOpeningProof,
}

fn merkle_parent(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"pknt-stream-slab-node");
    h.update(left);
    h.update(right);
    *h.finalize().as_bytes()
}

fn build_slab_merkle_tree(leaves: &[[u8; 32]]) -> Vec<Vec<[u8; 32]>> {
    assert!(!leaves.is_empty() && leaves.len().is_power_of_two());
    let mut levels = vec![leaves.to_vec()];
    while levels.last().unwrap().len() > 1 {
        let cur = levels.last().unwrap();
        let mut next = Vec::with_capacity(cur.len() / 2);
        for pair in cur.chunks_exact(2) {
            next.push(merkle_parent(&pair[0], &pair[1]));
        }
        levels.push(next);
    }
    levels
}

fn prove_slab_inclusion(levels: &[Vec<[u8; 32]>], slab_index: usize) -> SlabInclusionProof {
    let num_slabs = levels[0].len();
    let mut idx = slab_index;
    let mut siblings = Vec::with_capacity(levels.len() - 1);
    for level in &levels[..levels.len() - 1] {
        let sib = idx ^ 1;
        siblings.push(level[sib]);
        idx >>= 1;
    }
    SlabInclusionProof {
        slab_index,
        num_slabs,
        siblings,
    }
}

/// Verifies that `slab_root` sits at `proof.slab_index` inside `global_root`.
pub fn verify_slab_inclusion(
    slab_root: &[u8; 32],
    proof: &SlabInclusionProof,
    global_root: &[u8; 32],
) -> Result<(), PkntError> {
    if !proof.num_slabs.is_power_of_two() || proof.slab_index >= proof.num_slabs {
        return Err(PkntError::Bw0Divergence {
            tap_id: "stream.inclusion".into(),
            layer_idx: proof.slab_index as u32,
            recurrence_step: 0,
            reason: "invalid slab index or non-power-of-two slab count".into(),
        });
    }
    let expected_depth = proof.num_slabs.trailing_zeros() as usize;
    if proof.siblings.len() != expected_depth {
        return Err(PkntError::Bw0Divergence {
            tap_id: "stream.inclusion".into(),
            layer_idx: proof.slab_index as u32,
            recurrence_step: 0,
            reason: "Merkle inclusion sibling path depth mismatch".into(),
        });
    }
    let mut cur = *slab_root;
    let mut idx = proof.slab_index;
    for sib in &proof.siblings {
        cur = if (idx & 1) == 0 {
            merkle_parent(&cur, sib)
        } else {
            merkle_parent(sib, &cur)
        };
        idx >>= 1;
    }
    if &cur != global_root {
        return Err(PkntError::Bw0Divergence {
            tap_id: "stream.inclusion.root".into(),
            layer_idx: proof.slab_index as u32,
            recurrence_step: 0,
            reason: "streamed slab Merkle root does not match global static commitment".into(),
        });
    }
    Ok(())
}

/// Host-RAM / disk-backed layer streamer that enforces a strict per-slab working-memory ceiling.
pub struct HostRamCodewordStreamer {
    model_name: String,
    params: WhirParams,
    device_vram_limit_bytes: u64,
    spill_dir: PathBuf,
    commitment: StreamedStaticCommitment,
    merkle_levels: Vec<Vec<[u8; 32]>>,
}

impl HostRamCodewordStreamer {
    /// Streams `slabs` one at a time through Johnson-bound `p3-whir`, spilling raw slab weights
    /// to `spill_dir` (host RAM / page-cache / NVMe backing store) so at most one slab's RS
    /// codeword + Merkle tree is ever resident in device working memory.
    pub fn commit_streamed(
        model_name: &str,
        slabs: &[Vec<F>],
        params: &WhirParams,
        device_vram_limit_bytes: u64,
        spill_dir: &Path,
    ) -> Result<Self, PkntError> {
        params.validate()?;
        if slabs.is_empty() || !slabs.len().is_power_of_two() {
            return Err(PkntError::InvalidFixture(
                "HostRamCodewordStreamer requires a non-empty power-of-two slab count".into(),
            ));
        }
        fs::create_dir_all(spill_dir)?;

        let mut slab_commitments = Vec::with_capacity(slabs.len());
        let mut leaves = Vec::with_capacity(slabs.len());
        let mut peak_working_bytes: u64 = 0;

        for (slab_idx, poly) in slabs.iter().enumerate() {
            let min_vars = params.folding_factor as usize;
            let padded_len = poly.len().max(1).next_power_of_two().max(1usize << min_vars);
            let slab_vars = padded_len.trailing_zeros() as usize;
            let budget = plan_1b_streaming_budget(
                model_name,
                1,
                slab_vars,
                params,
                device_vram_limit_bytes,
                0,
            )?;
            if !budget.fits_within_vram_budget {
                return Err(PkntError::InvalidFixture(format!(
                    "FAIL-CLOSED VRAM BUDGET: slab {slab_idx} working set {} B exceeds limit {} B",
                    budget.peak_device_working_bytes, device_vram_limit_bytes
                )));
            }
            if budget.peak_device_working_bytes > peak_working_bytes {
                peak_working_bytes = budget.peak_device_working_bytes;
            }

            // Stream slab into bounded working buffer -> commit via Johnson-bound `p3-whir`
            let domain_sep = format!("pknt-stream-{model_name}-slab-{slab_idx}");
            let (slab_commit, session) =
                commit_multilinear_tables(&[poly.clone()], params, &domain_sep)?;
            leaves.push(slab_commit.root_bytes);
            slab_commitments.push(slab_commit);
            // Explicitly drop device-resident RS codeword + Merkle tree before next slab!
            drop(session);

            // Spill raw slab field coefficients to host-RAM/disk backing store for on-demand Phase 1 reload
            let raw_bytes: Vec<u8> = poly
                .iter()
                .flat_map(|x| crate::pcs::goldilocks_to_u64(*x).to_le_bytes())
                .collect();
            fs::write(spill_dir.join(format!("slab_{slab_idx:04}.bin")), raw_bytes)?;
        }

        let merkle_levels = build_slab_merkle_tree(&leaves);
        let global_root = merkle_levels.last().unwrap()[0];
        let global_hex = format!(
            "0x{}",
            global_root
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );

        let commitment = StreamedStaticCommitment {
            model_name: model_name.to_string(),
            num_slabs: slabs.len(),
            slab_commitments,
            global_static_root_bytes: global_root,
            global_static_root_hex: global_hex,
            peak_working_bytes,
            device_vram_limit_bytes,
        };

        Ok(Self {
            model_name: model_name.to_string(),
            params: params.clone(),
            device_vram_limit_bytes,
            spill_dir: spill_dir.to_path_buf(),
            commitment,
            merkle_levels,
        })
    }

    pub fn commitment(&self) -> &StreamedStaticCommitment {
        &self.commitment
    }

    /// Reloads ONLY `slab_index` from host-RAM/disk backing store into bounded working memory,
    /// produces a Johnson-bound `p3-whir` opening at `point`, attaches its Merkle inclusion path
    /// into `global_static_root`, and immediately releases the working buffer.
    pub fn open_slab_at(
        &self,
        slab_index: usize,
        point: &[EF],
    ) -> Result<StreamedSlabOpening, PkntError> {
        if slab_index >= self.commitment.num_slabs {
            return Err(PkntError::InvalidFixture(format!(
                "slab_index {slab_index} >= num_slabs {}",
                self.commitment.num_slabs
            )));
        }
        let raw = fs::read(self.spill_dir.join(format!("slab_{slab_index:04}.bin")))?;
        if raw.is_empty() || raw.len() % 8 != 0 {
            return Err(PkntError::Bw0Divergence {
                tap_id: "stream.reload".into(),
                layer_idx: slab_index as u32,
                recurrence_step: 0,
                reason: "corrupted or misaligned host-RAM slab spill file".into(),
            });
        }
        // Reload exact canonical u64 field elements from host-RAM/disk backing store.
        let mut poly_canon = Vec::with_capacity(raw.len() / 8);
        for c in raw.chunks_exact(8) {
            let w = u64::from_le_bytes(c.try_into().unwrap());
            if w >= pknt_ir::GOLDILOCKS_P {
                return Err(PkntError::NonCanonicalFieldElement(w));
            }
            poly_canon.push(p3_field::PrimeCharacteristicRing::from_u64(w));
        }

        let domain_sep = format!("pknt-stream-{}-slab-{slab_index}", self.model_name);
        let (reloaded_commit, session) =
            commit_multilinear_tables(&[poly_canon], &self.params, &domain_sep)?;
        let expected_commit = &self.commitment.slab_commitments[slab_index];
        if reloaded_commit.root_bytes != expected_commit.root_bytes {
            return Err(PkntError::Bw0Divergence {
                tap_id: "stream.reload".into(),
                layer_idx: slab_index as u32,
                recurrence_step: 0,
                reason: "reloaded host-RAM slab root disagrees with Phase 0 commitment".into(),
            });
        }

        let whir_opening =
            open_at_prescribed_points(&session, &[(0, point.to_vec())], &self.params)?;
        drop(session);

        let inclusion_proof = prove_slab_inclusion(&self.merkle_levels, slab_index);
        Ok(StreamedSlabOpening {
            slab_index,
            slab_commitment: expected_commit.clone(),
            inclusion_proof,
            whir_opening,
        })
    }

    pub fn device_vram_limit_bytes(&self) -> u64 {
        self.device_vram_limit_bytes
    }
}

/// Cryptographically verifies a streamed layer-slab opening against `global_static_root`.
pub fn verify_streamed_slab_opening(
    global_static_root: &[u8; 32],
    opening: &StreamedSlabOpening,
    point: &[EF],
    params: &WhirParams,
) -> Result<EF, PkntError> {
    params.validate()?;
    if opening.slab_index != opening.inclusion_proof.slab_index {
        return Err(PkntError::Bw0Divergence {
            tap_id: "stream.inclusion.index".into(),
            layer_idx: opening.slab_index as u32,
            recurrence_step: 0,
            reason: format!(
                "opening slab_index {} != inclusion_proof slab_index {}",
                opening.slab_index, opening.inclusion_proof.slab_index
            ),
        });
    }
    verify_slab_inclusion(
        &opening.slab_commitment.root_bytes,
        &opening.inclusion_proof,
        global_static_root,
    )?;
    let evals = verify_at_prescribed_points(
        &opening.slab_commitment,
        &opening.whir_opening,
        &[(0, point.to_vec())],
        params,
    )?;
    let _ = blake3_hex(&opening.slab_commitment.root_bytes);
    Ok(evals[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcs::{ef_from_u64_pair, eval_multilinear_ext, goldilocks_from_i64};

    #[test]
    fn canonical_1b_dense_fits_comfortably_within_16gb_vram_when_streamed() {
        let rep = canonical_1b_dense_budget().unwrap();
        assert!(rep.total_params >= 1_000_000_000);
        // Unstreamed RS codeword is 32 GiB (> 16 GiB VRAM!)
        assert!(rep.unstreamed_rs_codeword_bytes > DEFAULT_VRAM_BUDGET_BYTES);
        // Streamed peak working set is ~2.5 GiB (< 16 GiB VRAM!)
        assert!(rep.fits_within_vram_budget);
        assert!(rep.peak_device_working_bytes < 4 * 1024 * 1024 * 1024);
    }

    #[test]
    fn host_ram_streaming_commits_opens_verifies_and_enforces_vram_ceiling() {
        let params = WhirParams::johnson_100bit();
        // 8 layer slabs x 4096 elements (12 vars each) = 32,768 elements total
        let slabs: Vec<Vec<F>> = (0..8)
            .map(|l| {
                (0..4096_i64)
                    .map(|i| goldilocks_from_i64(((l as i64 + 1) * 37 + i * 19) % 1024 - 512))
                    .collect()
            })
            .collect();

        let tmp = std::env::temp_dir().join("pknt_stream_test_m3");
        let _ = fs::remove_dir_all(&tmp);

        // Fail-closed: VRAM ceiling smaller than 1 slab's RS codeword MUST be rejected!
        assert!(
            HostRamCodewordStreamer::commit_streamed("too-tight", &slabs, &params, 1024, &tmp)
                .is_err(),
            "VRAM budget smaller than 1 slab MUST fail closed"
        );

        // Honest streaming with 16 GiB budget
        let streamer = HostRamCodewordStreamer::commit_streamed(
            "m3-test-8l",
            &slabs,
            &params,
            DEFAULT_VRAM_BUDGET_BYTES,
            &tmp,
        )
        .expect("streamed commit failed");

        let query_slab = 5;
        let pt: Vec<EF> = (0..12)
            .map(|i| ef_from_u64_pair(71 + i * 17, 131 + i * 29))
            .collect();
        let expected = eval_multilinear_ext(&slabs[query_slab], &pt);

        let opening = streamer
            .open_slab_at(query_slab, &pt)
            .expect("streamed open failed");
        let verified = verify_streamed_slab_opening(
            &streamer.commitment().global_static_root_bytes,
            &opening,
            &pt,
            &params,
        )
        .expect("streamed verify failed");
        assert_eq!(verified, expected);

        // Tamper: wrong slab index or mutated global root MUST fail closed
        let mut bad_root = streamer.commitment().global_static_root_bytes;
        bad_root[0] ^= 0x01;
        assert!(verify_streamed_slab_opening(&bad_root, &opening, &pt, &params).is_err());

        // Tamper: spoofed outer opening.slab_index != inclusion_proof.slab_index MUST fail closed
        let mut bad_idx = opening.clone();
        bad_idx.slab_index = (bad_idx.slab_index + 1) % 8;
        assert!(
            verify_streamed_slab_opening(
                &streamer.commitment().global_static_root_bytes,
                &bad_idx,
                &pt,
                &params,
            )
            .is_err()
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
