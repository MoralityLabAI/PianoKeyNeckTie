//! Canonical IR, LUT/fixture loaders, BW0 trace dumper, and fail-closed verification primitives
//! for PianoKeyNeckTie (`pknt`).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Goldilocks prime modulus: p = 2^64 - 2^32 + 1.
pub const GOLDILOCKS_P: u64 = 0xFFFF_FFFF_0000_0001;
/// Largest non-negative canonical signed representative: (p - 1) / 2.
pub const GOLDILOCKS_HALF_P: u64 = (GOLDILOCKS_P - 1) / 2;
/// Strict signed accumulator headroom ceiling (2^50) preventing silent wraparound mod p.
pub const MAX_ABS_ACCUMULATOR: i64 = 1_i64 << 50;
/// Fixed-point denominator for all `*_fp` contract ratios (10_000 = 1.0000).
pub const RATIO_FP_SCALE: u128 = 10_000;

pub const LUT_MAGIC: &[u8; 8] = b"PKNTLUT1";
pub const LUT_VERSION: u32 = 1;
pub const LUT_NUM_TABLES: usize = 4;
pub const LUT_ENTRIES: usize = 65_536;
pub const LUT_HEADER_SIZE: usize = 16;
pub const LUT_TOTAL_BYTES: usize = LUT_HEADER_SIZE + LUT_NUM_TABLES * LUT_ENTRIES * 2;

#[derive(Debug, Error)]
pub enum PkntError {
    #[error("field element {0:#x} is not canonical (< GOLDILOCKS_P)")]
    NonCanonicalFieldElement(u64),
    #[error("signed value {val} exceeds MAX_ABS_ACCUMULATOR ({MAX_ABS_ACCUMULATOR})")]
    AccumulatorHeadroomExceeded { val: i64 },
    #[error("unsupported truncation shift {0} (must be in 1..=31)")]
    InvalidShift(u32),
    #[error("shape product {expected} does not match element slice len {actual}")]
    ShapeMismatch { expected: usize, actual: usize },
    #[error("invalid LUT bundle: {0}")]
    InvalidLut(String),
    #[error("invalid M0 fixture: {0}")]
    InvalidFixture(String),
    #[error("BW0 trace divergence at {tap_id} (layer={layer_idx}, rec={recurrence_step}): {reason}")]
    Bw0Divergence {
        tap_id: String,
        layer_idx: u32,
        recurrence_step: u32,
        reason: String,
    },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Canonical signed lift from a Goldilocks field element into i64 with headroom enforcement.
/// Matches `BW0-A1` in `specs/zk_opspec_v0_1.toml`.
pub fn lift_signed_goldilocks(elem: u64) -> Result<i64, PkntError> {
    if elem >= GOLDILOCKS_P {
        return Err(PkntError::NonCanonicalFieldElement(elem));
    }
    let lifted_i128: i128 = if elem <= GOLDILOCKS_HALF_P {
        i128::from(elem)
    } else {
        i128::from(elem) - i128::from(GOLDILOCKS_P)
    };
    if lifted_i128.unsigned_abs() > MAX_ABS_ACCUMULATOR as u128 {
        return Err(PkntError::AccumulatorHeadroomExceeded {
            val: lifted_i128.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64,
        });
    }
    Ok(lifted_i128 as i64)
}

/// Exact ZK-OpSpec Euclidean half-up truncation (`round_half_up_euclid`).
/// Guarantees: `y_acc + 2^(s-1) == (y_out << s) + rem` with `0 <= rem < 2^s`.
pub fn rescale_euclid_checked(y_acc: i64, shift_s: u32) -> Result<(i64, u64), PkntError> {
    if shift_s == 0 || shift_s >= 32 {
        return Err(PkntError::InvalidShift(shift_s));
    }
    if y_acc.unsigned_abs() > MAX_ABS_ACCUMULATOR as u64 {
        return Err(PkntError::AccumulatorHeadroomExceeded { val: y_acc });
    }
    let half = 1_i64 << (shift_s - 1);
    let biased = y_acc + half;
    let y_out = biased >> shift_s;
    let rem = (biased - (y_out << shift_s)) as u64;
    debug_assert!(rem < (1_u64 << shift_s));
    Ok((y_out, rem))
}

/// Conservative Pythagoras nullspace check for Predicate I2c:
/// `(1 - eta_null^2) * ||dz_S||_2^2 <= (1 - delta_orth) * ||P_k dz_S||_2^2`.
pub fn verify_nullspace_bound(
    dz_s_norm_sq: u128,
    projected_q_norm_sq: u128,
    max_nullspace_ratio_fp: u32,
    orthogonality_error_fp: u32,
) -> bool {
    let eta = u128::from(max_nullspace_ratio_fp);
    let delta = u128::from(orthogonality_error_fp);
    if eta > RATIO_FP_SCALE || delta >= RATIO_FP_SCALE {
        return false;
    }
    let lhs_coeff = RATIO_FP_SCALE * RATIO_FP_SCALE - eta * eta;
    let rhs_coeff = (RATIO_FP_SCALE - delta) * RATIO_FP_SCALE;
    match (
        lhs_coeff.checked_mul(dz_s_norm_sq),
        rhs_coeff.checked_mul(projected_q_norm_sq),
    ) {
        (Some(lhs), Some(rhs)) => lhs <= rhs,
        _ => false,
    }
}

/// Predicate I2b-Delta per-prompt residual dominance check:
/// `RATIO_FP_SCALE^2 * ||dz_delta||_2^2 <= max_delta_activation_ratio_fp^2 * ||dz_S||_2^2`.
pub fn verify_delta_activation_cap(
    dz_delta_norm_sq: u128,
    dz_s_norm_sq: u128,
    max_delta_activation_ratio_fp: u32,
) -> bool {
    let kappa = u128::from(max_delta_activation_ratio_fp);
    if kappa > RATIO_FP_SCALE {
        return false;
    }
    match (
        (RATIO_FP_SCALE * RATIO_FP_SCALE).checked_mul(dz_delta_norm_sq),
        (kappa * kappa).checked_mul(dz_s_norm_sq),
    ) {
        (Some(lhs), Some(rhs)) => lhs <= rhs,
        _ => false,
    }
}

/// Formats a 32-byte BLAKE3 hash with `0x` lowercase hex prefix.
pub fn blake3_hex(data: &[u8]) -> String {
    format!("0x{}", blake3::hash(data).to_hex())
}

/// Canonical BLAKE3 binary Merkle root over 32-byte `0x...` hex leaf digests.
pub fn merkle_root_hex(leaf_hexes: &[String]) -> Result<String, PkntError> {
    if leaf_hexes.is_empty() {
        return Ok(blake3_hex(b"pknt-empty-merkle"));
    }
    let mut nodes: Vec<[u8; 32]> = Vec::with_capacity(leaf_hexes.len());
    for h in leaf_hexes {
        nodes.push(parse_hex32(h)?);
    }
    while nodes.len() > 1 {
        let mut next = Vec::with_capacity((nodes.len() + 1) / 2);
        let mut i = 0;
        while i < nodes.len() {
            let left = nodes[i];
            let right = if i + 1 < nodes.len() { nodes[i + 1] } else { nodes[i] };
            let mut hasher = blake3::Hasher::new();
            hasher.update(b"pknt-merkle-node");
            hasher.update(&left);
            hasher.update(&right);
            next.push(*hasher.finalize().as_bytes());
            i += 2;
        }
        nodes = next;
    }
    let mut out = String::with_capacity(66);
    out.push_str("0x");
    for b in nodes[0] {
        out.push_str(&format!("{b:02x}"));
    }
    Ok(out)
}

fn parse_hex32(s: &str) -> Result<[u8; 32], PkntError> {
    let stripped = s.strip_prefix("0x").unwrap_or(s);
    if stripped.len() != 64 {
        return Err(PkntError::InvalidFixture(format!(
            "expected 64 hex chars, got {}",
            stripped.len()
        )));
    }
    let mut out = [0_u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&stripped[2 * i..2 * i + 2], 16)
            .map_err(|e| PkntError::InvalidFixture(format!("bad hex byte: {e}")))?;
    }
    Ok(out)
}

/// Computes canonical fixture & LUT digests matching `py/pknt/bw0/harness.py::seal_fixture`.
pub fn seal_fixture(fixture_dir: &Path, opspec_path: &Path) -> Result<(String, String), PkntError> {
    let lut_path = fixture_dir.join("lut_bundle_v0_1.bin");
    if !lut_path.is_file() {
        return Err(PkntError::InvalidFixture(format!(
            "missing lut_bundle_v0_1.bin in {}",
            fixture_dir.display()
        )));
    }
    let lut_digest = blake3_hex(&fs::read(&lut_path)?);

    let mut files: Vec<(String, PathBuf)> = Vec::new();
    collect_files_recursive(fixture_dir, fixture_dir, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"pknt-fixture-v0.1\0");
    hasher.update(&fs::read(opspec_path)?);
    for (rel, path) in files {
        hasher.update(rel.as_bytes());
        hasher.update(b"\0");
        hasher.update(&fs::read(path)?);
    }
    let fixture_digest = format!("0x{}", hasher.finalize().to_hex());
    Ok((fixture_digest, lut_digest))
}

fn collect_files_recursive(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), PkntError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_files_recursive(root, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| PkntError::InvalidFixture(e.to_string()))?;
            let rel_posix = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((rel_posix, path));
        }
    }
    Ok(())
}

// ============================================================================
// LUT Bundle & M0 Fixture Loader
// ============================================================================

#[derive(Debug, Clone)]
pub struct LutBundle {
    pub range_u16: Vec<i16>,
    pub silu_q4_12: Vec<i16>,
    pub rmsnorm_inv_sqrt_q4_12: Vec<i16>,
    pub softmax_exp_q4_12: Vec<i16>,
    pub digest: String,
}

impl LutBundle {
    pub fn load(path: &Path) -> Result<Self, PkntError> {
        let raw = fs::read(path)?;
        if raw.len() != LUT_TOTAL_BYTES {
            return Err(PkntError::InvalidLut(format!(
                "length {} != expected {}",
                raw.len(),
                LUT_TOTAL_BYTES
            )));
        }
        if &raw[0..8] != LUT_MAGIC {
            return Err(PkntError::InvalidLut("bad magic bytes".into()));
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        let num_tables = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        if version != LUT_VERSION || num_tables as usize != LUT_NUM_TABLES {
            return Err(PkntError::InvalidLut(format!(
                "unexpected header version={version}, tables={num_tables}"
            )));
        }
        let digest = blake3_hex(&raw);
        let mut tables: Vec<Vec<i16>> = Vec::with_capacity(LUT_NUM_TABLES);
        let mut pos = LUT_HEADER_SIZE;
        for _ in 0..LUT_NUM_TABLES {
            let mut t = Vec::with_capacity(LUT_ENTRIES);
            for _ in 0..LUT_ENTRIES {
                t.push(i16::from_le_bytes([raw[pos], raw[pos + 1]]));
                pos += 2;
            }
            tables.push(t);
        }
        Ok(Self {
            range_u16: tables.remove(0),
            silu_q4_12: tables.remove(0),
            rmsnorm_inv_sqrt_q4_12: tables.remove(0),
            softmax_exp_q4_12: tables.remove(0),
            digest,
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub byte_offset: usize,
    pub byte_len: usize,
    pub blake3: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct M0FixtureMeta {
    pub schema_version: String,
    pub d: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub d_head: usize,
    pub window_size: usize,
    pub vocab_size: usize,
    pub vpd_k: usize,
    pub active_b: usize,
    pub bridge_k: usize,
    pub num_rows: usize,
    pub seq_len: usize,
    pub pgd_bank_size: usize,
    pub delta_scale_shift_s_v: u32,
    pub hook_layer: u32,
    pub eos_token_id: i32,
    pub delta_frobenius_ratio_fp: u32,
    pub lut_bundle_filename: String,
    pub lut_bundle_blake3: String,
    pub weights_bin_filename: String,
    pub tokens_bin_filename: String,
    pub weight_tensors: Vec<TensorEntry>,
    pub token_tensors: Vec<TensorEntry>,
}

#[derive(Debug, Clone)]
pub struct M0Fixture {
    pub meta: M0FixtureMeta,
    pub luts: LutBundle,
    pub w_embed: Vec<i8>,
    pub w_q: Vec<i8>,
    pub w_k: Vec<i8>,
    pub w_v: Vec<i8>,
    pub w_o: Vec<i8>,
    pub w_gate: Vec<i8>,
    pub w_up: Vec<i8>,
    pub w_down: Vec<i8>,
    pub vpd_u: Vec<i16>,
    pub vpd_v: Vec<i16>,
    pub vpd_delta: Vec<i32>,
    pub vpd_active_mask: Vec<u8>,
    pub pgd_bank: Vec<u8>,
    pub bridge_p_k: Vec<i32>,
    pub bridge_r: Vec<i32>,
    pub bridge_mu_a: Vec<i32>,
    pub bridge_m_a: Vec<i32>,
    pub tokens: Vec<i32>,
    pub doc_ids: Vec<i32>,
}

fn safe_fixture_child(fixture_dir: &Path, filename: &str) -> Result<PathBuf, PkntError> {
    if filename.is_empty()
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains('\0')
        || filename == "."
        || filename == ".."
    {
        return Err(PkntError::InvalidFixture(format!(
            "unsafe fixture filename (path traversal rejected): {filename}"
        )));
    }
    let p = Path::new(filename);
    if p.is_absolute() || p.components().count() != 1 {
        return Err(PkntError::InvalidFixture(format!(
            "unsafe fixture filename (must be a single basename): {filename}"
        )));
    }
    Ok(fixture_dir.join(p))
}

impl M0Fixture {
    pub fn load(fixture_dir: &Path) -> Result<Self, PkntError> {
        let meta: M0FixtureMeta =
            serde_json::from_str(&fs::read_to_string(fixture_dir.join("m0_fixture.json"))?)?;
        let luts = LutBundle::load(&safe_fixture_child(fixture_dir, &meta.lut_bundle_filename)?)?;
        if luts.digest != meta.lut_bundle_blake3 {
            return Err(PkntError::InvalidLut(format!(
                "digest {} != {}",
                luts.digest, meta.lut_bundle_blake3
            )));
        }

        let w_raw = fs::read(safe_fixture_child(fixture_dir, &meta.weights_bin_filename)?)?;
        let w_map = slice_verified_tensors(&w_raw, &meta.weight_tensors)?;
        let t_raw = fs::read(safe_fixture_child(fixture_dir, &meta.tokens_bin_filename)?)?;
        let t_map = slice_verified_tensors(&t_raw, &meta.token_tensors)?;

        Ok(Self {
            meta,
            luts,
            w_embed: decode_i8(get_slice(&w_map, "W_embed")?),
            w_q: decode_i8(get_slice(&w_map, "W_q")?),
            w_k: decode_i8(get_slice(&w_map, "W_k")?),
            w_v: decode_i8(get_slice(&w_map, "W_v")?),
            w_o: decode_i8(get_slice(&w_map, "W_o")?),
            w_gate: decode_i8(get_slice(&w_map, "W_gate")?),
            w_up: decode_i8(get_slice(&w_map, "W_up")?),
            w_down: decode_i8(get_slice(&w_map, "W_down")?),
            vpd_u: decode_i16(get_slice(&w_map, "vpd_U")?),
            vpd_v: decode_i16(get_slice(&w_map, "vpd_V")?),
            vpd_delta: decode_i32(get_slice(&w_map, "vpd_Delta")?),
            vpd_active_mask: get_slice(&w_map, "vpd_active_mask")?.to_vec(),
            pgd_bank: get_slice(&w_map, "pgd_bank")?.to_vec(),
            bridge_p_k: decode_i32(get_slice(&w_map, "bridge_P_k")?),
            bridge_r: decode_i32(get_slice(&w_map, "bridge_R")?),
            bridge_mu_a: decode_i32(get_slice(&w_map, "bridge_mu_A")?),
            bridge_m_a: decode_i32(get_slice(&w_map, "bridge_M_A")?),
            tokens: decode_i32(get_slice(&t_map, "tokens")?),
            doc_ids: decode_i32(get_slice(&t_map, "doc_ids")?),
        })
    }
}

fn slice_verified_tensors<'a>(
    raw: &'a [u8],
    entries: &[TensorEntry],
) -> Result<HashMap<String, &'a [u8]>, PkntError> {
    let mut map = HashMap::with_capacity(entries.len());
    for e in entries {
        let end = e
            .byte_offset
            .checked_add(e.byte_len)
            .ok_or_else(|| PkntError::InvalidFixture("byte range overflow".into()))?;
        if end > raw.len() {
            return Err(PkntError::InvalidFixture(format!(
                "tensor {} out of bounds",
                e.name
            )));
        }
        let slice = &raw[e.byte_offset..end];
        let dig = blake3_hex(slice);
        if dig != e.blake3 {
            return Err(PkntError::InvalidFixture(format!(
                "tensor {} blake3 mismatch: {} != {}",
                e.name, dig, e.blake3
            )));
        }
        map.insert(e.name.clone(), slice);
    }
    Ok(map)
}

fn get_slice<'a>(map: &HashMap<String, &'a [u8]>, name: &str) -> Result<&'a [u8], PkntError> {
    map.get(name)
        .copied()
        .ok_or_else(|| PkntError::InvalidFixture(format!("missing tensor {name}")))
}

fn decode_i8(bytes: &[u8]) -> Vec<i8> {
    bytes.iter().map(|&b| b as i8).collect()
}

fn decode_i16(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn decode_i32(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// ============================================================================
// Wire Schemas: BW0 Trace (bw0_trace/0.1) & Claim Card (zkm-cc/0.1)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LaneId {
    #[serde(rename = "gpu-bi-fp")]
    GpuBiFp,
    #[serde(rename = "vpd-oracle-int")]
    VpdOracleInt,
    #[serde(rename = "zk-witness")]
    ZkWitness,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RunMode {
    #[serde(rename = "PREFILL_ONLY")]
    PrefillOnly,
    #[serde(rename = "DECODE_KV_STEP")]
    DecodeKvStep,
    #[serde(rename = "PREFILL_PLUS_ABLATED_SUFFIX")]
    PrefillPlusAblatedSuffix,
    #[serde(rename = "FULL_ABLATED_REFERENCE")]
    FullAblatedReference,
}

impl RunMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            RunMode::PrefillOnly => "PREFILL_ONLY",
            RunMode::DecodeKvStep => "DECODE_KV_STEP",
            RunMode::PrefillPlusAblatedSuffix => "PREFILL_PLUS_ABLATED_SUFFIX",
            RunMode::FullAblatedReference => "FULL_ABLATED_REFERENCE",
        }
    }

    pub fn parse(s: &str) -> Result<Self, PkntError> {
        match s {
            "PREFILL_ONLY" => Ok(RunMode::PrefillOnly),
            "DECODE_KV_STEP" => Ok(RunMode::DecodeKvStep),
            "PREFILL_PLUS_ABLATED_SUFFIX" => Ok(RunMode::PrefillPlusAblatedSuffix),
            "FULL_ABLATED_REFERENCE" => Ok(RunMode::FullAblatedReference),
            other => Err(PkntError::InvalidFixture(format!("unknown RunMode: {other}"))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShapeProfile {
    pub batch_size: usize,
    pub seq_len: usize,
    pub hook_layer: u32,
    pub recurrence_steps: u32,
    pub mode: RunMode,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointRecord {
    pub tap_id: String,
    pub layer_idx: u32,
    pub recurrence_step: u32,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub max_abs_val: u64,
    pub blake3: String,
    pub blob_offset: u64,
    pub blob_len: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bw0TraceMeta {
    pub schema_version: String,
    pub lane_id: LaneId,
    pub fixture_digest: String,
    pub opspec_lut_digest: String,
    pub shape_profile: ShapeProfile,
    pub checkpoints: Vec<CheckpointRecord>,
    pub transcript_digest: String,
    pub trace_checkpoint_root: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HookSite {
    pub layer_index: u32,
    pub recurrence_step: u32,
    pub stream_position: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationGate {
    pub probe_suite_hash: String,
    pub num_probes: u32,
    pub interventional_swap_rate_fp: u32,
    pub min_swap_threshold_fp: u32,
    pub orthogonality_error_fp: u32,
    pub scale_factor: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Phase0RegistrationRef {
    pub model_weight_commit: String,
    pub vpd_decomposition_commit: String,
    pub delta_residual_commit: String,
    pub bridge_transform_commit: String,
    pub otc_manifest_hash: String,
    pub pgd_source_bank_commit: String,
    pub hook_site: HookSite,
    pub calibration_gate: CalibrationGate,
    pub registration_proof_hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VpdCircuitAttestation {
    pub total_components_k: u32,
    pub active_mask_commit: String,
    pub active_count_b: u32,
    pub ablation_challenge_seed: String,
    pub forced_delta_source_zero: bool,
    pub ablation_logit_delta_fp: u32,
    pub max_logit_delta_fp: u32,
    pub delta_activation_ratio_fp: u32,
    pub max_delta_activation_ratio_fp: u32,
    pub nullspace_energy_ratio_fp: u32,
    pub max_nullspace_ratio_fp: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZkmClaimCard {
    pub schema_version: String,
    pub claim_tier: String,
    pub phase0_registration_ref: Phase0RegistrationRef,
    pub vpd_circuit: VpdCircuitAttestation,
    pub trace_checkpoint_root: String,
    pub proof_blob_hash: String,
}

impl ZkmClaimCard {
    /// Fail-closed structural verification of contract invariants prior to cryptographic WHIR verify.
    pub fn validate_policy_gates(&self) -> Result<(), PkntError> {
        let cal = &self.phase0_registration_ref.calibration_gate;
        if cal.interventional_swap_rate_fp < cal.min_swap_threshold_fp {
            return Err(PkntError::Bw0Divergence {
                tap_id: "phase0.calibration_gate".into(),
                layer_idx: self.phase0_registration_ref.hook_site.layer_index,
                recurrence_step: self.phase0_registration_ref.hook_site.recurrence_step,
                reason: "interventional swap rate below Phase 0 minimum threshold".into(),
            });
        }
        let vpd = &self.vpd_circuit;
        if !vpd.forced_delta_source_zero {
            return Err(PkntError::Bw0Divergence {
                tap_id: "phase1.i2_delta".into(),
                layer_idx: self.phase0_registration_ref.hook_site.layer_index,
                recurrence_step: self.phase0_registration_ref.hook_site.recurrence_step,
                reason: "Predicate I2a-Delta violated: s_Delta was not clamped to 0".into(),
            });
        }
        if vpd.ablation_logit_delta_fp > vpd.max_logit_delta_fp
            || vpd.delta_activation_ratio_fp > vpd.max_delta_activation_ratio_fp
            || vpd.nullspace_energy_ratio_fp > vpd.max_nullspace_ratio_fp
        {
            return Err(PkntError::Bw0Divergence {
                tap_id: "phase1.bounds".into(),
                layer_idx: self.phase0_registration_ref.hook_site.layer_index,
                recurrence_step: self.phase0_registration_ref.hook_site.recurrence_step,
                reason: "Phase 1 ablation, Delta dominance, or nullspace ratio exceeded contract cap"
                    .into(),
            });
        }
        Ok(())
    }
}

// ============================================================================
// Streaming BW0 Trace Dumper & Cross-Lane Verifier
// ============================================================================

/// Streams canonical `int64_le` checkpoints to `trace.bin` and seals `trace.meta.json`.
pub struct Bw0TraceDumper {
    out_dir: PathBuf,
    writer: BufWriter<File>,
    offset: u64,
    lane_id: LaneId,
    fixture_digest: String,
    opspec_lut_digest: String,
    shape_profile: ShapeProfile,
    checkpoints: Vec<CheckpointRecord>,
}

impl Bw0TraceDumper {
    pub fn create(
        out_dir: impl AsRef<Path>,
        lane_id: LaneId,
        fixture_digest: String,
        opspec_lut_digest: String,
        shape_profile: ShapeProfile,
    ) -> Result<Self, PkntError> {
        let out_dir = out_dir.as_ref().to_path_buf();
        fs::create_dir_all(&out_dir)?;
        let blob_file = File::create(out_dir.join("trace.bin"))?;
        Ok(Self {
            out_dir,
            writer: BufWriter::new(blob_file),
            offset: 0,
            lane_id,
            fixture_digest,
            opspec_lut_digest,
            shape_profile,
            checkpoints: Vec::new(),
        })
    }

    pub fn push_goldilocks_tap(
        &mut self,
        tap_id: impl Into<String>,
        layer_idx: u32,
        recurrence_step: u32,
        shape: Vec<usize>,
        field_elems: &[u64],
    ) -> Result<(), PkntError> {
        let mut lifted = Vec::with_capacity(field_elems.len());
        for &elem in field_elems {
            lifted.push(lift_signed_goldilocks(elem)?);
        }
        self.push_i64_tap(tap_id, layer_idx, recurrence_step, shape, &lifted)
    }

    pub fn push_i64_tap(
        &mut self,
        tap_id: impl Into<String>,
        layer_idx: u32,
        recurrence_step: u32,
        shape: Vec<usize>,
        values: &[i64],
    ) -> Result<(), PkntError> {
        let expected: usize = shape
            .iter()
            .try_fold(1_usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| PkntError::InvalidFixture("checkpoint shape product overflow".into()))?;
        if expected != values.len() {
            return Err(PkntError::ShapeMismatch {
                expected,
                actual: values.len(),
            });
        }

        let mut hasher = blake3::Hasher::new();
        let mut max_abs: u64 = 0;
        let start_offset = self.offset;

        for &val in values {
            let abs_u64 = val.unsigned_abs();
            if abs_u64 > MAX_ABS_ACCUMULATOR as u64 {
                return Err(PkntError::AccumulatorHeadroomExceeded { val });
            }
            if abs_u64 > max_abs {
                max_abs = abs_u64;
            }
            let bytes = val.to_le_bytes();
            hasher.update(&bytes);
            self.writer.write_all(&bytes)?;
        }

        let blob_len = (values.len() * 8) as u64;
        self.offset += blob_len;
        let digest = format!("0x{}", hasher.finalize().to_hex());

        self.checkpoints.push(CheckpointRecord {
            tap_id: tap_id.into(),
            layer_idx,
            recurrence_step,
            dtype: "int64_le".to_string(),
            shape,
            max_abs_val: max_abs,
            blake3: digest,
            blob_offset: start_offset,
            blob_len,
        });
        Ok(())
    }

    pub fn finish_canonical(mut self) -> Result<Bw0TraceMeta, PkntError> {
        self.writer.flush()?;
        let mut th = blake3::Hasher::new();
        th.update(b"pknt-transcript-v0.1\0");
        th.update(self.fixture_digest.as_bytes());
        th.update(self.opspec_lut_digest.as_bytes());
        let header_tag = format!(
            "{}:{}:{}",
            self.shape_profile.batch_size,
            self.shape_profile.seq_len,
            self.shape_profile.mode.as_str()
        );
        th.update(header_tag.as_bytes());

        let mut leaf_digests = Vec::with_capacity(self.checkpoints.len());
        for ckpt in &self.checkpoints {
            leaf_digests.push(ckpt.blake3.clone());
            let entry = format!(
                "{}:{}:{}:{}",
                ckpt.tap_id, ckpt.layer_idx, ckpt.recurrence_step, ckpt.blake3
            );
            th.update(entry.as_bytes());
        }
        let transcript_digest = format!("0x{}", th.finalize().to_hex());
        let trace_checkpoint_root = merkle_root_hex(&leaf_digests)?;

        let meta = Bw0TraceMeta {
            schema_version: "bw0_trace/0.1".to_string(),
            lane_id: self.lane_id,
            fixture_digest: self.fixture_digest,
            opspec_lut_digest: self.opspec_lut_digest,
            shape_profile: self.shape_profile,
            checkpoints: self.checkpoints,
            transcript_digest,
            trace_checkpoint_root,
        };
        let json = serde_json::to_string_pretty(&meta)?;
        fs::write(self.out_dir.join("trace.meta.json"), json)?;
        Ok(meta)
    }
}

/// Rust-side verifier comparing two emitted `bw0_trace/0.1` directories for exact zero discrepancy.
pub fn verify_bw0_trace_pair(lhs_dir: &Path, rhs_dir: &Path) -> Result<(), PkntError> {
    let lhs_meta: Bw0TraceMeta =
        serde_json::from_str(&fs::read_to_string(lhs_dir.join("trace.meta.json"))?)?;
    let rhs_meta: Bw0TraceMeta =
        serde_json::from_str(&fs::read_to_string(rhs_dir.join("trace.meta.json"))?)?;

    if lhs_meta.fixture_digest != rhs_meta.fixture_digest
        || lhs_meta.opspec_lut_digest != rhs_meta.opspec_lut_digest
        || lhs_meta.shape_profile != rhs_meta.shape_profile
        || lhs_meta.checkpoints.len() != rhs_meta.checkpoints.len()
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: "header".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "fixture digest, LUT digest, shape profile, or checkpoint count mismatch".into(),
        });
    }

    let mut lhs_file = File::open(lhs_dir.join("trace.bin"))?;
    let mut rhs_file = File::open(rhs_dir.join("trace.bin"))?;
    let lhs_len = lhs_file.metadata()?.len();
    let rhs_len = rhs_file.metadata()?.len();

    for (c_l, c_r) in lhs_meta.checkpoints.iter().zip(rhs_meta.checkpoints.iter()) {
        if c_l.tap_id != c_r.tap_id
            || c_l.layer_idx != c_r.layer_idx
            || c_l.recurrence_step != c_r.recurrence_step
            || c_l.shape != c_r.shape
        {
            return Err(PkntError::Bw0Divergence {
                tap_id: c_l.tap_id.clone(),
                layer_idx: c_l.layer_idx,
                recurrence_step: c_l.recurrence_step,
                reason: "checkpoint metadata misalignment".into(),
            });
        }
        if c_l.max_abs_val > MAX_ABS_ACCUMULATOR as u64
            || c_r.max_abs_val > MAX_ABS_ACCUMULATOR as u64
        {
            return Err(PkntError::Bw0Divergence {
                tap_id: c_l.tap_id.clone(),
                layer_idx: c_l.layer_idx,
                recurrence_step: c_l.recurrence_step,
                reason: "accumulator headroom violation".into(),
            });
        }
        if c_l.blake3 != c_r.blake3 {
            let lhs_end = c_l.blob_offset.checked_add(c_l.blob_len);
            let rhs_end = c_r.blob_offset.checked_add(c_r.blob_len);
            if c_l.blob_len != c_r.blob_len
                || c_l.blob_len % 8 != 0
                || lhs_end.map_or(true, |e| e > lhs_len)
                || rhs_end.map_or(true, |e| e > rhs_len)
            {
                return Err(PkntError::Bw0Divergence {
                    tap_id: c_l.tap_id.clone(),
                    layer_idx: c_l.layer_idx,
                    recurrence_step: c_l.recurrence_step,
                    reason: "checkpoint blob range out of bounds or misaligned".into(),
                });
            }
            let mut buf_l = vec![0_u8; c_l.blob_len as usize];
            let mut buf_r = vec![0_u8; c_r.blob_len as usize];
            lhs_file.seek(SeekFrom::Start(c_l.blob_offset))?;
            lhs_file.read_exact(&mut buf_l)?;
            rhs_file.seek(SeekFrom::Start(c_r.blob_offset))?;
            rhs_file.read_exact(&mut buf_r)?;

            let mut max_diff: u128 = 0;
            let mut first_idx: usize = 0;
            for (idx, (wl, wr)) in buf_l.chunks_exact(8).zip(buf_r.chunks_exact(8)).enumerate() {
                let vl = i64::from_le_bytes(wl.try_into().unwrap());
                let vr = i64::from_le_bytes(wr.try_into().unwrap());
                let d = (i128::from(vl) - i128::from(vr)).unsigned_abs();
                if d > max_diff {
                    max_diff = d;
                    first_idx = idx;
                }
            }
            return Err(PkntError::Bw0Divergence {
                tap_id: c_l.tap_id.clone(),
                layer_idx: c_l.layer_idx,
                recurrence_step: c_l.recurrence_step,
                reason: format!("BLAKE3 mismatch (max_abs_diff={max_diff} at flat_idx={first_idx})"),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_lift_roundtrips_negative_and_positive() {
        assert_eq!(lift_signed_goldilocks(0).unwrap(), 0);
        assert_eq!(lift_signed_goldilocks(42).unwrap(), 42);
        assert_eq!(lift_signed_goldilocks(GOLDILOCKS_P - 1).unwrap(), -1);
        assert_eq!(
            lift_signed_goldilocks(GOLDILOCKS_P - (1_u64 << 50)).unwrap(),
            -(1_i64 << 50)
        );
        assert!(lift_signed_goldilocks(GOLDILOCKS_P - (1_u64 << 50) - 1).is_err());
    }

    #[test]
    fn euclid_rescale_handles_negative_half_ulp_ties() {
        assert_eq!(rescale_euclid_checked(-2, 2).unwrap(), (0, 0));
        assert_eq!(rescale_euclid_checked(-3, 2).unwrap(), (-1, 3));
        assert_eq!(rescale_euclid_checked(5, 2).unwrap(), (1, 3));
    }

    #[test]
    fn conservative_pythagoras_and_delta_cap_enforce_bounds() {
        assert!(verify_nullspace_bound(1_000_000, 980_000, 1500, 12));
        assert!(!verify_nullspace_bound(1_000_000, 900_000, 1500, 12));
        assert!(verify_delta_activation_cap(10_000, 1_000_000, 1000));
        assert!(!verify_delta_activation_cap(10_001, 1_000_000, 1000));
        // Fail-closed on u128 overflow (previously saturated both sides to u128::MAX and returned true)
        assert!(!verify_delta_activation_cap(u128::MAX, u128::MAX / 100, 1000));
        assert!(!verify_nullspace_bound(u128::MAX, u128::MAX / 10, 1500, 12));
        // Reject path traversal in fixture filenames
        assert!(safe_fixture_child(Path::new("/tmp"), "../secret.bin").is_err());
        assert!(safe_fixture_child(Path::new("/tmp"), "sub/weights.bin").is_err());
    }
}
