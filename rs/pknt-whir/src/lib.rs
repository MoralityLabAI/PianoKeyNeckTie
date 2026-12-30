//! Deterministic Fiat-Shamir `TraceChallenger`, Johnson-bound `p3-whir` PCS,
//! and host-RAM streaming commitments for PianoKeyNeckTie.

pub mod pcs;
pub mod streaming;

use std::fs;
use std::path::Path;

use pknt_ir::{PkntError, GOLDILOCKS_P};
use serde::{Deserialize, Serialize};

pub use pcs::{
    build_johnson_whir_pcs, commit_multilinear_tables, ef_from_u64_pair, ef_to_u64_pair,
    eval_multilinear_ext, goldilocks_from_i64, goldilocks_to_u64, new_p3_challenger,
    open_at_prescribed_points, pad_poly_to_min_vars, try_ef_from_u64_pair,
    verify_at_prescribed_points, PkntChallenger, PkntCommitment, PkntPcsProof, PkntWhirPcs,
    WhirCommittedSet, WhirOpeningProof, WhirProverSession, EF, F,
};
pub use streaming::{
    canonical_1b_dense_budget, plan_1b_streaming_budget, verify_slab_inclusion,
    verify_streamed_slab_opening, HostRamCodewordStreamer, SlabInclusionProof,
    StreamedSlabOpening, StreamedStaticCommitment, StreamingBudgetReport,
    DEFAULT_VRAM_BUDGET_BYTES,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhirParams {
    pub soundness_regime: String,
    pub target_security_bits: u32,
    pub initial_rate_inv: u32,
    pub folding_factor: u32,
    pub pow_grinding_bits: u32,
    pub merkle_hash: String,
    pub split_static_dynamic: bool,
    pub stream_static_codeword: bool,
}

impl WhirParams {
    pub fn johnson_100bit() -> Self {
        Self {
            soundness_regime: "johnson_bound".to_string(),
            target_security_bits: 100,
            initial_rate_inv: 4,
            folding_factor: 4,
            pow_grinding_bits: 16,
            merkle_hash: "blake3".to_string(),
            split_static_dynamic: true,
            stream_static_codeword: true,
        }
    }

    /// 100-bit Johnson-bound WHIR profile with 20-bit PoW grinding for large (`>= 2^22`-element)
    /// real-model multilinear tables where Johnson-bound proximity-gap requires `pow_bits >= 20`.
    pub fn johnson_100bit_large() -> Self {
        Self {
            soundness_regime: "johnson_bound".to_string(),
            target_security_bits: 100,
            initial_rate_inv: 4,
            folding_factor: 4,
            pow_grinding_bits: 20,
            merkle_hash: "blake3".to_string(),
            split_static_dynamic: true,
            stream_static_codeword: true,
        }
    }

    pub fn validate(&self) -> Result<(), PkntError> {
        if self.soundness_regime != "johnson_bound" {
            return Err(PkntError::InvalidFixture(
                "production WHIR must target johnson_bound (capacity bound is unsound)".into(),
            ));
        }
        if self.merkle_hash != "blake3" {
            return Err(PkntError::InvalidFixture(
                "production WHIR must use blake3 Merkle hash".into(),
            ));
        }
        if self.target_security_bits < 100
            || self.target_security_bits > 256
            || self.initial_rate_inv < 4
            || self.initial_rate_inv > 256
            || !self.initial_rate_inv.is_power_of_two()
            || self.folding_factor < 2
            || self.folding_factor > 8
            || self.pow_grinding_bits < 16
            || self.pow_grinding_bits > 64
        {
            return Err(PkntError::InvalidFixture(
                "invalid WHIR security bits, folding factor, PoW grinding, or Reed-Solomon rate"
                    .into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptEvent {
    pub kind: String,
    pub label: String,
    pub value_hex: String,
}

#[derive(Debug, Clone)]
pub struct TraceChallenger {
    state: [u8; 32],
    counter: u64,
    events: Vec<TranscriptEvent>,
}

impl TraceChallenger {
    pub fn new(domain_sep: &str) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"pknt-challenger-v0.1\0");
        h.update(domain_sep.as_bytes());
        let state = *h.finalize().as_bytes();
        Self {
            state,
            counter: 0,
            events: Vec::new(),
        }
    }

    pub fn observe_bytes(&mut self, label: &str, data: &[u8]) {
        let mut h = blake3::Hasher::new();
        h.update(&self.state);
        h.update(b"absorb\0");
        h.update(label.as_bytes());
        h.update(b"\0");
        h.update(data);
        self.state = *h.finalize().as_bytes();
        self.events.push(TranscriptEvent {
            kind: "absorb".to_string(),
            label: label.to_string(),
            value_hex: format!("0x{}", blake3::hash(data).to_hex()),
        });
    }

    pub fn observe_u64(&mut self, label: &str, val: u64) {
        self.observe_bytes(label, &val.to_le_bytes());
    }

    pub fn sample_goldilocks(&mut self, label: &str) -> u64 {
        loop {
            let mut h = blake3::Hasher::new();
            h.update(&self.state);
            h.update(b"squeeze\0");
            h.update(label.as_bytes());
            h.update(&self.counter.to_le_bytes());
            self.counter += 1;
            let out = *h.finalize().as_bytes();
            self.state = out;
            let cand = u64::from_le_bytes(out[0..8].try_into().unwrap());
            if cand < GOLDILOCKS_P {
                self.events.push(TranscriptEvent {
                    kind: "squeeze_fp".to_string(),
                    label: label.to_string(),
                    value_hex: format!("0x{cand:016x}"),
                });
                return cand;
            }
        }
    }

    pub fn sample_goldilocks_ext2(&mut self, label: &str) -> (u64, u64) {
        let c0 = self.sample_goldilocks(&format!("{label}.c0"));
        let c1 = self.sample_goldilocks(&format!("{label}.c1"));
        (c0, c1)
    }

    pub fn write_transcript_json(&self, path: &Path) -> Result<(), PkntError> {
        let json = serde_json::to_string_pretty(&self.events)?;
        fs::write(path, json)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn challenger_replay_is_deterministic() {
        let mut c1 = TraceChallenger::new("r1-delta");
        let mut c2 = TraceChallenger::new("r1-delta");
        c1.observe_bytes("W", b"matrix-commit");
        c2.observe_bytes("W", b"matrix-commit");
        assert_eq!(c1.sample_goldilocks_ext2("alpha"), c2.sample_goldilocks_ext2("alpha"));
        assert!(WhirParams::johnson_100bit().validate().is_ok());
    }
}
