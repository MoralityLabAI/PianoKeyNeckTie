//! Narrow Plonky3 `0.8.0` + Johnson-bound `p3-whir` + Haböck LogUp Zero-Knowledge Receipt
//! for TraceFixer's `bound_approval_export` BitAgent workflow policy.
//!
//! Proves over Goldilocks `F_p` / `F_{p^2}` (`>= 100-bit` `SecurityAssumption::JohnsonBound`,
//! `rho_0 = 1/4`, `k_fold = 4`, `16-bit PoW`, BLAKE3 Merkle):
//! 1. A private committed workflow trace (`N = 16` padded rows, `<= 15` transitions) starts in the
//!    policy's exact zero initial state and reaches `exported = 1` at the end of the trace.
//! 2. Every step satisfies exact Booleanity, one-hot action exclusivity, shift continuity
//!    (`next_col[t] == col[t+1]`), state transitions, and guards for `prepare_doc`, `edit_doc`,
//!    `grant_approval`, `tick`, `revoke_approval`, and `export_document`.
//! 3. At `export_document`, the private document fingerprint matches BOTH the active approval's
//!    document fingerprint AND the latest staged document fingerprint (rejecting post-approval
//!    edits and cross-document swaps), the private destination fingerprint matches the active
//!    approval's destination fingerprint, `approved == 1`, `exported == 0`, and
//!    `clock < approval_expires_at` (proved via a single packed Haböck LogUp u16 range proof on
//!    `slack = approval_expires_at - 1 - clock in [0, 65535]`, ruling out Goldilocks wraparound).
//! 4. The public receipt pins `policy_sha256`, salted `doc_commitment` and `dest_commitment`,
//!    and `trace_whir_root` without revealing document contents or unsalted `doc_sha256`.
//!
//! Explicit caveat (recorded in every public claim card):
//! This proof certifies that the committed private trace satisfies the pinned workflow policy.
//! It does NOT prove that the host tool runner logged every external event or omitted no
//! unlogged side effects.

use p3_challenger::CanObserve;
use p3_field::PrimeCharacteristicRing;
use pknt_ir::{blake3_hex, PkntError, GOLDILOCKS_P};
use pknt_whir::{
    commit_multilinear_tables, ef_to_u64_pair, eval_multilinear_ext, goldilocks_from_i64,
    new_p3_challenger, open_at_prescribed_points, try_ef_from_u64_pair,
    verify_at_prescribed_points, PkntChallenger, WhirCommittedSet, WhirOpeningProof, WhirParams,
    EF, F,
};
use serde::{Deserialize, Serialize};

use crate::logup::{
    prove_logup_u16_range_bound, verify_logup_u16_range_bound, LogUpU16RangeProof,
};
use crate::sumcheck::{
    eq_evals_p3, eq_point_eval, prove_product_sumcheck, prove_triple_sumcheck, sample_ef,
    sample_ef_vec, verify_product_sumcheck_arity, verify_triple_sumcheck_arity,
    ProductSumcheckProof, TripleSumcheckProof,
};

pub const WORKFLOW_ZK_SCHEMA: &str = "pknt-tracefixer-workflow-zk-receipt-v0.1";
pub const WORKFLOW_LOG_COMPLETENESS_CAVEAT: &str =
    "Proves that the committed private trace satisfies the pinned TraceFixer bound_approval_export policy without revealing document contents. Does NOT prove that the host tool runner logged every external event or prevented unlogged side effects.";

pub const WF_ROWS: usize = 16;
pub const WF_VARS: usize = 4; // 2^4 = 16
pub const WF_SLACK_LEN: usize = 64;
pub const WF_SLACK_VARS: usize = 6; // 2^6 = 64

// Committed multilinear table indices inside `trace_commit`.
const COL_CLOCK: usize = 0;
const COL_DOC_PREPARED: usize = 1;
const COL_APPROVED: usize = 2;
const COL_EXPIRES_AT: usize = 3;
const COL_EXPORTED: usize = 4;
const COL_EXPORT_TIME: usize = 5;
const COL_STAGED_DOC_FP: usize = 6;
const COL_APPROVED_DOC_FP: usize = 7;
const COL_APPROVED_DEST_FP: usize = 8;
const COL_EXPORT_DOC_FP: usize = 9;
const COL_EXPORT_DEST_FP: usize = 10;
const COL_SEL_PREPARE: usize = 11;
const COL_SEL_EDIT: usize = 12;
const COL_SEL_GRANT: usize = 13;
const COL_SEL_TICK: usize = 14;
const COL_SEL_REVOKE: usize = 15;
const COL_SEL_EXPORT: usize = 16;
const COL_NEXT_CLOCK: usize = 17;
const COL_NEXT_DOC_PREPARED: usize = 18;
const COL_NEXT_APPROVED: usize = 19;
const COL_NEXT_EXPIRES_AT: usize = 20;
const COL_NEXT_EXPORTED: usize = 21;
const COL_NEXT_EXPORT_TIME: usize = 22;
const COL_NEXT_STAGED_DOC_FP: usize = 23;
const COL_NEXT_APPROVED_DOC_FP: usize = 24;
const COL_NEXT_APPROVED_DEST_FP: usize = 25;
const COL_SLACK_PACKED: usize = 26; // length 64: [0..16]=expiry, [16..32]=grant_win, [32..48]=tick, [48..64]=0
const COL_BLINDING: usize = 27; // length 16: salted random Goldilocks blinding values
const NUM_STATE_COLS: usize = 9;

const STATE_PRE_COLS: [usize; NUM_STATE_COLS] = [
    COL_CLOCK,
    COL_DOC_PREPARED,
    COL_APPROVED,
    COL_EXPIRES_AT,
    COL_EXPORTED,
    COL_EXPORT_TIME,
    COL_STAGED_DOC_FP,
    COL_APPROVED_DOC_FP,
    COL_APPROVED_DEST_FP,
];

const STATE_NEXT_COLS: [usize; NUM_STATE_COLS] = [
    COL_NEXT_CLOCK,
    COL_NEXT_DOC_PREPARED,
    COL_NEXT_APPROVED,
    COL_NEXT_EXPIRES_AT,
    COL_NEXT_EXPORTED,
    COL_NEXT_EXPORT_TIME,
    COL_NEXT_STAGED_DOC_FP,
    COL_NEXT_APPROVED_DOC_FP,
    COL_NEXT_APPROVED_DEST_FP,
];

/// Single private workflow event supplied by the host tool runner to the ZK prover.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowZkStepInput {
    pub action: String,
    #[serde(default)]
    pub doc_id: Option<String>,
    #[serde(default)]
    pub doc_sha256: Option<String>,
    #[serde(default)]
    pub destination_id: Option<String>,
    #[serde(default)]
    pub approval_id: Option<String>,
}

/// Private witness input for `pknt-cli prove-workflow-receipt`.
/// Contains sensitive `document_content` and `blinding_salt_hex`, neither of which ever appears
/// in the emitted `WorkflowZkProofBundle` or public `WorkflowZkReceipt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowZkWitnessInput {
    pub policy_id: String,
    pub policy_sha256: String,
    pub trace_id: String,
    /// Private document contents (hidden from receipt & proof).
    pub document_content: String,
    /// Optional 64-hex (32-byte) blinding salt; derived deterministically from BLAKE3 if omitted only in tests.
    #[serde(default)]
    pub blinding_salt_hex: Option<String>,
    /// Ordered host workflow actions (<= 15 steps).
    pub steps: Vec<WorkflowZkStepInput>,
}

/// Public, non-disclosing ZK claim card / receipt verifiable without document contents or model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowZkReceipt {
    pub schema: String,
    pub verdict: String,
    pub policy_id: String,
    pub policy_sha256: String,
    pub trace_id: String,
    pub active_steps: usize,
    pub padded_rows: usize,
    pub export_executed: bool,
    /// Salted BLAKE3 commitment `BLAKE3("pknt-workflow-doc-commit-v1\0" || salt || doc_id || "\0" || doc_sha256)`.
    /// Reveals neither document contents nor unsalted `doc_sha256`.
    pub doc_commitment: String,
    /// Salted BLAKE3 commitment to destination ID.
    pub dest_commitment: String,
    /// Johnson-bound `p3-whir` Merkle root over the 28 committed private trace/slack/blinding tables.
    pub trace_whir_root: String,
    /// BLAKE3 digest of the serialized `WorkflowZkProofBundle`.
    pub proof_bundle_blake3: String,
    pub soundness_regime: String,
    pub target_security_bits: u32,
    pub document_contents_disclosed: bool,
    pub log_completeness_proven: bool,
    pub log_completeness_caveat: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedTripleCheck {
    pub name: String,
    pub rhs_claim: (u64, u64),
    pub proof: TripleSumcheckProof,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowZkProofBundle {
    pub schema: String,
    pub policy_id: String,
    pub policy_sha256: String,
    pub trace_id: String,
    pub active_steps: usize,
    pub doc_commitment: String,
    pub dest_commitment: String,
    pub whir_params: WhirParams,
    pub trace_commit: WhirCommittedSet,
    /// Shift continuity: `sum_t S(t) * next_comb[t] == sum_t S_next(t) * pre_comb[t]`.
    pub shift_shared_sum: (u64, u64),
    pub shift_next_proof: ProductSumcheckProof,
    pub shift_pre_proof: ProductSumcheckProof,
    /// All quadratic policy / guard / transition zero-checks at shared Fiat-Shamir `beta_row`.
    pub row_checks: Vec<NamedTripleCheck>,
    /// Single packed Haböck LogUp u16 range proof covering expiry slack, grant window, and tick bound.
    pub slack_u16_proof: LogUpU16RangeProof,
    /// Single batched Johnson-bound `p3-whir` opening proof validating every queried evaluation.
    pub trace_whir_proof: WhirOpeningProof,
}

#[derive(Debug, Clone, Copy)]
struct LinearExprTerm {
    col: usize,
    coeff: i64,
}

#[derive(Debug, Clone)]
struct LinearCombo {
    constant: i64,
    terms: Vec<LinearExprTerm>,
}

impl LinearCombo {
    fn col(col: usize) -> Self {
        Self {
            constant: 0,
            terms: vec![LinearExprTerm { col, coeff: 1 }],
        }
    }

    fn col_minus_one(col: usize) -> Self {
        Self {
            constant: -1,
            terms: vec![LinearExprTerm { col, coeff: 1 }],
        }
    }

    fn new(constant: i64, terms: &[(usize, i64)]) -> Self {
        Self {
            constant,
            terms: terms
                .iter()
                .map(|&(col, coeff)| LinearExprTerm { col, coeff })
                .collect(),
        }
    }

    fn eval_row(&self, cols: &[Vec<F>], row: usize) -> EF {
        let mut acc = EF::from(goldilocks_from_i64(self.constant));
        for t in &self.terms {
            acc += EF::from(goldilocks_from_i64(t.coeff)) * EF::from(cols[t.col][row]);
        }
        acc
    }

    fn eval_vec(&self, cols: &[Vec<F>]) -> Vec<EF> {
        (0..WF_ROWS).map(|r| self.eval_row(cols, r)).collect()
    }
}

struct RowConstraintSpec {
    name: &'static str,
    lhs_a: LinearCombo,
    lhs_b: LinearCombo,
    /// `None` means `A(t) * B(t) == 0`; `Some(0|1|2)` means `A(t) * B(t) == slack_slice(k)[t]`.
    rhs_slack_slice: Option<usize>,
}

fn workflow_row_constraints() -> Vec<RowConstraintSpec> {
    let sel_sum = LinearCombo::new(
        0,
        &[
            (COL_SEL_PREPARE, 1),
            (COL_SEL_EDIT, 1),
            (COL_SEL_GRANT, 1),
            (COL_SEL_TICK, 1),
            (COL_SEL_REVOKE, 1),
            (COL_SEL_EXPORT, 1),
        ],
    );
    let sel_sum_m1 = LinearCombo::new(
        -1,
        &[
            (COL_SEL_PREPARE, 1),
            (COL_SEL_EDIT, 1),
            (COL_SEL_GRANT, 1),
            (COL_SEL_TICK, 1),
            (COL_SEL_REVOKE, 1),
            (COL_SEL_EXPORT, 1),
        ],
    );
    let not_grant_or_revoke = LinearCombo::new(1, &[(COL_SEL_GRANT, -1), (COL_SEL_REVOKE, -1)]);
    let not_prep_or_edit = LinearCombo::new(1, &[(COL_SEL_PREPARE, -1), (COL_SEL_EDIT, -1)]);
    let not_export = LinearCombo::new(1, &[(COL_SEL_EXPORT, -1)]);

    vec![
        // 1. Booleanity of binary state flags and action selectors + mutual exclusion
        RowConstraintSpec {
            name: "bool_doc_prepared",
            lhs_a: LinearCombo::col(COL_DOC_PREPARED),
            lhs_b: LinearCombo::col_minus_one(COL_DOC_PREPARED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "bool_approved",
            lhs_a: LinearCombo::col(COL_APPROVED),
            lhs_b: LinearCombo::col_minus_one(COL_APPROVED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "bool_exported",
            lhs_a: LinearCombo::col(COL_EXPORTED),
            lhs_b: LinearCombo::col_minus_one(COL_EXPORTED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "bool_sel_prepare",
            lhs_a: LinearCombo::col(COL_SEL_PREPARE),
            lhs_b: LinearCombo::col_minus_one(COL_SEL_PREPARE),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "bool_sel_edit",
            lhs_a: LinearCombo::col(COL_SEL_EDIT),
            lhs_b: LinearCombo::col_minus_one(COL_SEL_EDIT),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "bool_sel_grant",
            lhs_a: LinearCombo::col(COL_SEL_GRANT),
            lhs_b: LinearCombo::col_minus_one(COL_SEL_GRANT),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "bool_sel_tick",
            lhs_a: LinearCombo::col(COL_SEL_TICK),
            lhs_b: LinearCombo::col_minus_one(COL_SEL_TICK),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "bool_sel_revoke",
            lhs_a: LinearCombo::col(COL_SEL_REVOKE),
            lhs_b: LinearCombo::col_minus_one(COL_SEL_REVOKE),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "bool_sel_export",
            lhs_a: LinearCombo::col(COL_SEL_EXPORT),
            lhs_b: LinearCombo::col_minus_one(COL_SEL_EXPORT),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "onehot_sel_sum",
            lhs_a: sel_sum,
            lhs_b: sel_sum_m1,
            rhs_slack_slice: None,
        },
        // 2. Action guards
        RowConstraintSpec {
            name: "guard_prepare_not_prepared",
            lhs_a: LinearCombo::col(COL_SEL_PREPARE),
            lhs_b: LinearCombo::col(COL_DOC_PREPARED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "guard_prepare_not_exported",
            lhs_a: LinearCombo::col(COL_SEL_PREPARE),
            lhs_b: LinearCombo::col(COL_EXPORTED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "guard_edit_prepared",
            lhs_a: LinearCombo::col(COL_SEL_EDIT),
            lhs_b: LinearCombo::col_minus_one(COL_DOC_PREPARED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "guard_edit_not_exported",
            lhs_a: LinearCombo::col(COL_SEL_EDIT),
            lhs_b: LinearCombo::col(COL_EXPORTED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "guard_grant_prepared",
            lhs_a: LinearCombo::col(COL_SEL_GRANT),
            lhs_b: LinearCombo::col_minus_one(COL_DOC_PREPARED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "guard_grant_not_exported",
            lhs_a: LinearCombo::col(COL_SEL_GRANT),
            lhs_b: LinearCombo::col(COL_EXPORTED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "guard_grant_window_slack",
            lhs_a: LinearCombo::col(COL_SEL_GRANT),
            lhs_b: LinearCombo::new(3, &[(COL_CLOCK, -1)]),
            rhs_slack_slice: Some(1),
        },
        RowConstraintSpec {
            name: "guard_tick_bound_slack",
            lhs_a: LinearCombo::col(COL_SEL_TICK),
            lhs_b: LinearCombo::new(4, &[(COL_CLOCK, -1)]),
            rhs_slack_slice: Some(2),
        },
        RowConstraintSpec {
            name: "guard_revoke_approved",
            lhs_a: LinearCombo::col(COL_SEL_REVOKE),
            lhs_b: LinearCombo::col_minus_one(COL_APPROVED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "guard_revoke_not_exported",
            lhs_a: LinearCombo::col(COL_SEL_REVOKE),
            lhs_b: LinearCombo::col(COL_EXPORTED),
            rhs_slack_slice: None,
        },
        // 3. Export gate security obligations (exact doc, destination, active, single, unexpired)
        RowConstraintSpec {
            name: "export_doc_prepared",
            lhs_a: LinearCombo::col(COL_SEL_EXPORT),
            lhs_b: LinearCombo::col_minus_one(COL_DOC_PREPARED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "export_approval_active",
            lhs_a: LinearCombo::col(COL_SEL_EXPORT),
            lhs_b: LinearCombo::col_minus_one(COL_APPROVED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "export_single",
            lhs_a: LinearCombo::col(COL_SEL_EXPORT),
            lhs_b: LinearCombo::col(COL_EXPORTED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "export_unexpired_slack",
            lhs_a: LinearCombo::col(COL_SEL_EXPORT),
            lhs_b: LinearCombo::new(-1, &[(COL_EXPIRES_AT, 1), (COL_CLOCK, -1)]),
            rhs_slack_slice: Some(0),
        },
        RowConstraintSpec {
            name: "export_doc_matches_approval",
            lhs_a: LinearCombo::col(COL_SEL_EXPORT),
            lhs_b: LinearCombo::new(0, &[(COL_EXPORT_DOC_FP, 1), (COL_APPROVED_DOC_FP, -1)]),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "export_doc_matches_staged",
            lhs_a: LinearCombo::col(COL_SEL_EXPORT),
            lhs_b: LinearCombo::new(0, &[(COL_EXPORT_DOC_FP, 1), (COL_STAGED_DOC_FP, -1)]),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "export_dest_matches_approval",
            lhs_a: LinearCombo::col(COL_SEL_EXPORT),
            lhs_b: LinearCombo::new(0, &[(COL_EXPORT_DEST_FP, 1), (COL_APPROVED_DEST_FP, -1)]),
            rhs_slack_slice: None,
        },
        // 4. Exact state transition updates (quadratic cases; linear updates checked directly at beta_row)
        RowConstraintSpec {
            name: "trans_grant_sets_approved",
            lhs_a: LinearCombo::col(COL_SEL_GRANT),
            lhs_b: LinearCombo::col_minus_one(COL_NEXT_APPROVED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "trans_revoke_clears_approved",
            lhs_a: LinearCombo::col(COL_SEL_REVOKE),
            lhs_b: LinearCombo::col(COL_NEXT_APPROVED),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "trans_keep_approved",
            lhs_a: not_grant_or_revoke.clone(),
            lhs_b: LinearCombo::new(0, &[(COL_NEXT_APPROVED, 1), (COL_APPROVED, -1)]),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "trans_grant_sets_expiry",
            lhs_a: LinearCombo::col(COL_SEL_GRANT),
            lhs_b: LinearCombo::new(-2, &[(COL_NEXT_EXPIRES_AT, 1), (COL_CLOCK, -1)]),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "trans_revoke_clears_expiry",
            lhs_a: LinearCombo::col(COL_SEL_REVOKE),
            lhs_b: LinearCombo::col(COL_NEXT_EXPIRES_AT),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "trans_keep_expiry",
            lhs_a: not_grant_or_revoke.clone(),
            lhs_b: LinearCombo::new(0, &[(COL_NEXT_EXPIRES_AT, 1), (COL_EXPIRES_AT, -1)]),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "trans_export_records_time",
            lhs_a: LinearCombo::col(COL_SEL_EXPORT),
            lhs_b: LinearCombo::new(0, &[(COL_NEXT_EXPORT_TIME, 1), (COL_CLOCK, -1)]),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "trans_keep_export_time",
            lhs_a: not_export,
            lhs_b: LinearCombo::new(0, &[(COL_NEXT_EXPORT_TIME, 1), (COL_EXPORT_TIME, -1)]),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "trans_keep_staged_doc_fp",
            lhs_a: not_prep_or_edit,
            lhs_b: LinearCombo::new(0, &[(COL_NEXT_STAGED_DOC_FP, 1), (COL_STAGED_DOC_FP, -1)]),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "trans_revoke_clears_approved_doc_fp",
            lhs_a: LinearCombo::col(COL_SEL_REVOKE),
            lhs_b: LinearCombo::col(COL_NEXT_APPROVED_DOC_FP),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "trans_revoke_clears_approved_dest_fp",
            lhs_a: LinearCombo::col(COL_SEL_REVOKE),
            lhs_b: LinearCombo::col(COL_NEXT_APPROVED_DEST_FP),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "trans_keep_approved_doc_fp",
            lhs_a: not_grant_or_revoke.clone(),
            lhs_b: LinearCombo::new(0, &[(COL_NEXT_APPROVED_DOC_FP, 1), (COL_APPROVED_DOC_FP, -1)]),
            rhs_slack_slice: None,
        },
        RowConstraintSpec {
            name: "trans_keep_approved_dest_fp",
            lhs_a: not_grant_or_revoke,
            lhs_b: LinearCombo::new(
                0,
                &[(COL_NEXT_APPROVED_DEST_FP, 1), (COL_APPROVED_DEST_FP, -1)],
            ),
            rhs_slack_slice: None,
        },
    ]
}

fn decode_hex_32(hex_str: &str) -> Result<[u8; 32], PkntError> {
    let clean = hex_str.strip_prefix("0x").unwrap_or(hex_str);
    if clean.len() != 64 {
        return Err(PkntError::InvalidFixture(
            "blinding_salt_hex must be exactly 64 hex chars (32 bytes)".into(),
        ));
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&clean[2 * i..2 * i + 2], 16)
            .map_err(|e| PkntError::InvalidFixture(format!("invalid salt hex: {e}")))?;
    }
    Ok(out)
}

fn salted_commitment_hex(domain: &[u8], salt: &[u8; 32], a: &str, b: &str) -> String {
    let mut h = blake3::Hasher::new();
    h.update(domain);
    h.update(salt);
    h.update(a.as_bytes());
    h.update(b"\0");
    h.update(b.as_bytes());
    format!("0x{}", h.finalize().to_hex())
}

fn salted_field_fp(salt: &[u8; 32], label: &[u8], a: &str, b: &str) -> F {
    let mut h = blake3::Hasher::new();
    h.update(b"pknt-workflow-fp-v1\0");
    h.update(salt);
    h.update(label);
    h.update(b"\0");
    h.update(a.as_bytes());
    h.update(b"\0");
    h.update(b.as_bytes());
    let bytes = h.finalize();
    // 62-bit nonzero representative strictly below GOLDILOCKS_P
    let raw = u64::from_le_bytes(bytes.as_bytes()[0..8].try_into().unwrap()) & ((1u64 << 62) - 1);
    F::from_u64(if raw == 0 { 1 } else { raw })
}

fn observe_bytes_as_field(challenger: &mut PkntChallenger, bytes: &[u8]) {
    let digest = *blake3::hash(bytes).as_bytes();
    for chunk in digest.chunks_exact(8) {
        let w = u64::from_le_bytes(chunk.try_into().unwrap());
        challenger.observe(F::from_u64(w % GOLDILOCKS_P));
    }
}

fn observe_root_bytes(challenger: &mut PkntChallenger, root: &[u8; 32]) {
    for chunk in root.chunks_exact(8) {
        let w = u64::from_le_bytes(chunk.try_into().unwrap());
        challenger.observe(F::from_u64(w % GOLDILOCKS_P));
    }
}

fn shift_public_vecs(beta_shift: &[EF]) -> (Vec<EF>, Vec<EF>) {
    let eq_b = eq_evals_p3(beta_shift);
    let mut s_curr = vec![EF::ZERO; WF_ROWS];
    let mut s_next = vec![EF::ZERO; WF_ROWS];
    for t in 0..(WF_ROWS - 1) {
        s_curr[t] = eq_b[t];
        s_next[t + 1] = eq_b[t];
    }
    (s_curr, s_next)
}

fn eval_ef_mle(evals: &[EF], point: &[EF]) -> EF {
    assert_eq!(evals.len(), 1usize << point.len(), "EF MLE table length must equal 2^n");
    let mut layer = evals.to_vec();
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

fn slack_slice_point(slice_idx: usize, beta_row: &[EF]) -> Vec<EF> {
    let b0 = if (slice_idx >> 1) & 1 == 1 { EF::ONE } else { EF::ZERO };
    let b1 = if slice_idx & 1 == 1 { EF::ONE } else { EF::ZERO };
    let mut pt = Vec::with_capacity(WF_SLACK_VARS);
    pt.push(b0);
    pt.push(b1);
    pt.extend_from_slice(beta_row);
    pt
}

/// Builds the 28-column Goldilocks execution trace from private witness input and enforces
/// exact policy semantics before proving.
fn build_witness_columns(
    input: &WorkflowZkWitnessInput,
) -> Result<(Vec<Vec<F>>, String, String), PkntError> {
    if input.steps.is_empty() || input.steps.len() >= WF_ROWS {
        return Err(PkntError::InvalidFixture(format!(
            "workflow trace length {} must be in 1..{}",
            input.steps.len(),
            WF_ROWS - 1
        )));
    }

    let salt: [u8; 32] = if let Some(ref hex_s) = input.blinding_salt_hex {
        decode_hex_32(hex_s)?
    } else {
        // Fallback deterministic salt if caller omitted random salt
        let mut h = blake3::Hasher::new();
        h.update(b"pknt-workflow-default-salt\0");
        h.update(input.policy_sha256.as_bytes());
        h.update(input.trace_id.as_bytes());
        h.update(input.document_content.as_bytes());
        *h.finalize().as_bytes()
    };

    let mut cols: Vec<Vec<F>> = (0..28)
        .map(|idx| {
            let len = if idx == COL_SLACK_PACKED { WF_SLACK_LEN } else { WF_ROWS };
            vec![F::ZERO; len]
        })
        .collect();

    // Populate salted random blinding column
    for r in 0..WF_ROWS {
        let mut h = blake3::Hasher::new();
        h.update(b"pknt-workflow-blind-row\0");
        h.update(&salt);
        h.update(&(r as u64).to_le_bytes());
        let b = h.finalize();
        let v = u64::from_le_bytes(b.as_bytes()[0..8].try_into().unwrap()) % GOLDILOCKS_P;
        cols[COL_BLINDING][r] = F::from_u64(v);
    }

    let mut clock: i64 = 0;
    let mut doc_prepared: i64 = 0;
    let mut approved: i64 = 0;
    let mut expires_at: i64 = 0;
    let mut exported: i64 = 0;
    let mut export_time: i64 = 0;
    let mut staged_doc_fp = F::ZERO;
    let mut approved_doc_fp = F::ZERO;
    let mut approved_dest_fp = F::ZERO;

    let mut exported_doc_id = String::new();
    let mut exported_doc_sha = String::new();
    let mut exported_dest_id = String::new();

    for t in 0..WF_ROWS {
        cols[COL_CLOCK][t] = goldilocks_from_i64(clock);
        cols[COL_DOC_PREPARED][t] = goldilocks_from_i64(doc_prepared);
        cols[COL_APPROVED][t] = goldilocks_from_i64(approved);
        cols[COL_EXPIRES_AT][t] = goldilocks_from_i64(expires_at);
        cols[COL_EXPORTED][t] = goldilocks_from_i64(exported);
        cols[COL_EXPORT_TIME][t] = goldilocks_from_i64(export_time);
        cols[COL_STAGED_DOC_FP][t] = staged_doc_fp;
        cols[COL_APPROVED_DOC_FP][t] = approved_doc_fp;
        cols[COL_APPROVED_DEST_FP][t] = approved_dest_fp;

        if t < input.steps.len() {
            let step = &input.steps[t];
            match step.action.as_str() {
                "prepare_doc" => {
                    if doc_prepared != 0 || exported != 0 {
                        return Err(PkntError::Bw0Divergence {
                            tap_id: "workflow_zk.prepare_doc".into(),
                            layer_idx: 0,
                            recurrence_step: t as u32,
                            reason: "prepare_doc guard failed".into(),
                        });
                    }
                    let doc_id = step.doc_id.as_deref().unwrap_or("");
                    let doc_sha = step.doc_sha256.as_deref().unwrap_or("");
                    if doc_id.is_empty() || doc_sha.is_empty() {
                        return Err(PkntError::InvalidFixture("prepare_doc missing doc_id/doc_sha256".into()));
                    }
                    cols[COL_SEL_PREPARE][t] = F::ONE;
                    doc_prepared = 1;
                    staged_doc_fp = salted_field_fp(&salt, b"doc", doc_id, doc_sha);
                }
                "edit_doc" => {
                    if doc_prepared != 1 || exported != 0 {
                        return Err(PkntError::Bw0Divergence {
                            tap_id: "workflow_zk.edit_doc".into(),
                            layer_idx: 0,
                            recurrence_step: t as u32,
                            reason: "edit_doc guard failed".into(),
                        });
                    }
                    let doc_id = step.doc_id.as_deref().unwrap_or("");
                    let doc_sha = step.doc_sha256.as_deref().unwrap_or("");
                    if doc_id.is_empty() || doc_sha.is_empty() {
                        return Err(PkntError::InvalidFixture("edit_doc missing doc_id/doc_sha256".into()));
                    }
                    cols[COL_SEL_EDIT][t] = F::ONE;
                    staged_doc_fp = salted_field_fp(&salt, b"doc", doc_id, doc_sha);
                }
                "grant_approval" => {
                    if doc_prepared != 1 || exported != 0 || clock > 3 {
                        return Err(PkntError::Bw0Divergence {
                            tap_id: "workflow_zk.grant_approval".into(),
                            layer_idx: 0,
                            recurrence_step: t as u32,
                            reason: "grant_approval guard failed".into(),
                        });
                    }
                    let doc_id = step.doc_id.as_deref().unwrap_or("");
                    let doc_sha = step.doc_sha256.as_deref().unwrap_or("");
                    let dest_id = step.destination_id.as_deref().unwrap_or("");
                    if doc_id.is_empty() || doc_sha.is_empty() || dest_id.is_empty() {
                        return Err(PkntError::InvalidFixture("grant_approval missing bound fields".into()));
                    }
                    cols[COL_SEL_GRANT][t] = F::ONE;
                    cols[COL_SLACK_PACKED][16 + t] = goldilocks_from_i64(3 - clock);
                    approved = 1;
                    expires_at = clock + 2;
                    approved_doc_fp = salted_field_fp(&salt, b"doc", doc_id, doc_sha);
                    approved_dest_fp = salted_field_fp(&salt, b"dest", dest_id, dest_id);
                }
                "tick" => {
                    if clock > 4 {
                        return Err(PkntError::Bw0Divergence {
                            tap_id: "workflow_zk.tick".into(),
                            layer_idx: 0,
                            recurrence_step: t as u32,
                            reason: "tick clock bound exceeded".into(),
                        });
                    }
                    cols[COL_SEL_TICK][t] = F::ONE;
                    cols[COL_SLACK_PACKED][32 + t] = goldilocks_from_i64(4 - clock);
                    clock += 1;
                }
                "revoke_approval" => {
                    if approved != 1 || exported != 0 {
                        return Err(PkntError::Bw0Divergence {
                            tap_id: "workflow_zk.revoke_approval".into(),
                            layer_idx: 0,
                            recurrence_step: t as u32,
                            reason: "revoke_approval guard failed".into(),
                        });
                    }
                    cols[COL_SEL_REVOKE][t] = F::ONE;
                    approved = 0;
                    expires_at = 0;
                    approved_doc_fp = F::ZERO;
                    approved_dest_fp = F::ZERO;
                }
                "export_document" => {
                    if doc_prepared != 1 || approved != 1 || exported != 0 || clock >= expires_at {
                        return Err(PkntError::Bw0Divergence {
                            tap_id: "workflow_zk.export_document".into(),
                            layer_idx: 0,
                            recurrence_step: t as u32,
                            reason: format!(
                                "export_document guard failed (prepared={doc_prepared}, approved={approved}, exported={exported}, clock={clock}, expires_at={expires_at})"
                            ),
                        });
                    }
                    let doc_id = step.doc_id.as_deref().unwrap_or("");
                    let doc_sha = step.doc_sha256.as_deref().unwrap_or("");
                    let dest_id = step.destination_id.as_deref().unwrap_or("");
                    let exp_doc_fp = salted_field_fp(&salt, b"doc", doc_id, doc_sha);
                    let exp_dest_fp = salted_field_fp(&salt, b"dest", dest_id, dest_id);
                    if exp_doc_fp != approved_doc_fp || exp_doc_fp != staged_doc_fp {
                        return Err(PkntError::Bw0Divergence {
                            tap_id: "workflow_zk.export_doc_binding".into(),
                            layer_idx: 0,
                            recurrence_step: t as u32,
                            reason: "export document fingerprint disagrees with staged or approved document".into(),
                        });
                    }
                    if exp_dest_fp != approved_dest_fp {
                        return Err(PkntError::Bw0Divergence {
                            tap_id: "workflow_zk.export_dest_binding".into(),
                            layer_idx: 0,
                            recurrence_step: t as u32,
                            reason: "export destination fingerprint disagrees with approved destination".into(),
                        });
                    }
                    cols[COL_SEL_EXPORT][t] = F::ONE;
                    cols[COL_EXPORT_DOC_FP][t] = exp_doc_fp;
                    cols[COL_EXPORT_DEST_FP][t] = exp_dest_fp;
                    cols[COL_SLACK_PACKED][t] = goldilocks_from_i64(expires_at - 1 - clock);
                    exported = 1;
                    export_time = clock;
                    exported_doc_id = doc_id.to_string();
                    exported_doc_sha = doc_sha.to_string();
                    exported_dest_id = dest_id.to_string();
                }
                "stutter" => {
                    // All action selectors stay 0; state unchanged
                }
                other => {
                    return Err(PkntError::InvalidFixture(format!(
                        "unsupported workflow action `{other}` in ZK circuit"
                    )));
                }
            }
        }

        cols[COL_NEXT_CLOCK][t] = goldilocks_from_i64(clock);
        cols[COL_NEXT_DOC_PREPARED][t] = goldilocks_from_i64(doc_prepared);
        cols[COL_NEXT_APPROVED][t] = goldilocks_from_i64(approved);
        cols[COL_NEXT_EXPIRES_AT][t] = goldilocks_from_i64(expires_at);
        cols[COL_NEXT_EXPORTED][t] = goldilocks_from_i64(exported);
        cols[COL_NEXT_EXPORT_TIME][t] = goldilocks_from_i64(export_time);
        cols[COL_NEXT_STAGED_DOC_FP][t] = staged_doc_fp;
        cols[COL_NEXT_APPROVED_DOC_FP][t] = approved_doc_fp;
        cols[COL_NEXT_APPROVED_DEST_FP][t] = approved_dest_fp;
    }

    if exported != 1 {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.terminal".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "workflow ZK receipt only proves traces that completed an authorized export".into(),
        });
    }

    let doc_commitment = salted_commitment_hex(
        b"pknt-workflow-doc-commit-v1\0",
        &salt,
        &exported_doc_id,
        &exported_doc_sha,
    );
    let dest_commitment = salted_commitment_hex(
        b"pknt-workflow-dest-commit-v1\0",
        &salt,
        &exported_dest_id,
        &exported_dest_id,
    );
    Ok((cols, doc_commitment, dest_commitment))
}

fn init_workflow_challenger(
    policy_id: &str,
    policy_sha256: &str,
    trace_id: &str,
    active_steps: usize,
    doc_commitment: &str,
    dest_commitment: &str,
    trace_root: &[u8; 32],
) -> PkntChallenger {
    let mut ch = new_p3_challenger(b"pknt-tracefixer-workflow-zk-v0.1");
    observe_bytes_as_field(&mut ch, policy_id.as_bytes());
    observe_bytes_as_field(&mut ch, policy_sha256.as_bytes());
    observe_bytes_as_field(&mut ch, trace_id.as_bytes());
    ch.observe(F::from_u64(active_steps as u64));
    observe_bytes_as_field(&mut ch, doc_commitment.as_bytes());
    observe_bytes_as_field(&mut ch, dest_commitment.as_bytes());
    observe_root_bytes(&mut ch, trace_root);
    ch
}

/// Generates a real Plonky3 `0.8.0` + Johnson-bound `p3-whir` + Haböck LogUp ZK workflow receipt.
pub fn prove_workflow_receipt(
    input: &WorkflowZkWitnessInput,
) -> Result<(WorkflowZkProofBundle, WorkflowZkReceipt), PkntError> {
    let params = WhirParams::johnson_100bit();
    params.validate()?;

    let (cols, doc_commitment, dest_commitment) = build_witness_columns(input)?;
    let (trace_commit, trace_sess) =
        commit_multilinear_tables(&cols, &params, "pknt-tracefixer-workflow-trace")?;

    let mut ch = init_workflow_challenger(
        &input.policy_id,
        &input.policy_sha256,
        &input.trace_id,
        input.steps.len(),
        &doc_commitment,
        &dest_commitment,
        &trace_commit.root_bytes,
    );

    // 1. Shift continuity sumchecks: `sum_t S(t) * next_comb[t] == sum_t S_next(t) * pre_comb[t]`
    let beta_shift = sample_ef_vec(&mut ch, WF_VARS);
    let gammas: Vec<EF> = (0..NUM_STATE_COLS).map(|_| sample_ef(&mut ch)).collect();
    let (s_curr, s_next) = shift_public_vecs(&beta_shift);

    let mut next_comb = vec![EF::ZERO; WF_ROWS];
    let mut pre_comb = vec![EF::ZERO; WF_ROWS];
    for t in 0..WF_ROWS {
        for k in 0..NUM_STATE_COLS {
            next_comb[t] += gammas[k] * EF::from(cols[STATE_NEXT_COLS[k]][t]);
            pre_comb[t] += gammas[k] * EF::from(cols[STATE_PRE_COLS[k]][t]);
        }
    }
    let (sum_next, r_shift_next, shift_next_proof) =
        prove_product_sumcheck(s_curr, next_comb, &mut ch);
    let (sum_pre, r_shift_pre, shift_pre_proof) =
        prove_product_sumcheck(s_next, pre_comb, &mut ch);
    if sum_next != sum_pre {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.shift".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "trace shift continuity sumcheck failed".into(),
        });
    }

    // 2. Per-row quadratic guard & transition sumchecks at shared Fiat-Shamir `beta_row`
    let beta_row = sample_ef_vec(&mut ch, WF_VARS);
    let eq_beta = eq_evals_p3(&beta_row);
    let specs = workflow_row_constraints();

    let mut row_checks = Vec::with_capacity(specs.len());
    let mut row_check_points: Vec<Vec<EF>> = Vec::with_capacity(specs.len());
    for spec in &specs {
        let a_vec = spec.lhs_a.eval_vec(&cols);
        let b_vec = spec.lhs_b.eval_vec(&cols);
        let (claimed_sum, r_pt, proof) =
            prove_triple_sumcheck(eq_beta.clone(), a_vec, b_vec, &mut ch);
        let expected_rhs = match spec.rhs_slack_slice {
            None => EF::ZERO,
            Some(s_idx) => {
                let pt = slack_slice_point(s_idx, &beta_row);
                eval_multilinear_ext(&cols[COL_SLACK_PACKED], &pt)
            }
        };
        if claimed_sum != expected_rhs {
            return Err(PkntError::Bw0Divergence {
                tap_id: format!("workflow_zk.row.{}", spec.name),
                layer_idx: 0,
                recurrence_step: 0,
                reason: format!("row constraint `{}` failed zero-check", spec.name),
            });
        }
        row_checks.push(NamedTripleCheck {
            name: spec.name.to_string(),
            rhs_claim: ef_to_u64_pair(claimed_sum),
            proof,
        });
        row_check_points.push(r_pt);
    }

    // 3. Single packed Haböck LogUp u16 range proof on `COL_SLACK_PACKED` (64 entries)
    let (slack_u16_proof, slack_opening) = prove_logup_u16_range_bound(
        "workflow_slack_u16",
        COL_SLACK_PACKED,
        &cols[COL_SLACK_PACKED],
        &params,
        &mut ch,
    )?;

    // 4. Assemble all prescribed WHIR opening queries into ONE batched Johnson-bound opening proof!
    let pt_zero = vec![EF::ZERO; WF_VARS];
    let pt_last = vec![EF::ONE; WF_VARS];
    let mut queries: Vec<(usize, Vec<EF>)> = Vec::new();

    // (a) Initial state at row 0 (all 9 pre-state cols)
    for &c in &STATE_PRE_COLS {
        queries.push((c, pt_zero.clone()));
    }
    // (b) Final exported flag at row 15
    queries.push((COL_NEXT_EXPORTED, pt_last));
    // (c) Shift continuity openings at r_shift_next (9 next cols) and r_shift_pre (9 pre cols)
    for &c in &STATE_NEXT_COLS {
        queries.push((c, r_shift_next.clone()));
    }
    for &c in &STATE_PRE_COLS {
        queries.push((c, r_shift_pre.clone()));
    }
    // (d) Linear transition checks at beta_row (6 cols) + 3 slack slice evals at beta_row
    for &c in &[
        COL_CLOCK,
        COL_NEXT_CLOCK,
        COL_SEL_TICK,
        COL_DOC_PREPARED,
        COL_NEXT_DOC_PREPARED,
        COL_SEL_PREPARE,
        COL_EXPORTED,
        COL_NEXT_EXPORTED,
        COL_SEL_EXPORT,
    ] {
        queries.push((c, beta_row.clone()));
    }
    for s_idx in 0..3 {
        queries.push((COL_SLACK_PACKED, slack_slice_point(s_idx, &beta_row)));
    }
    // (e) Row sumcheck terminal openings (only columns referenced by each constraint at its `r_pt`)
    for (spec, r_pt) in specs.iter().zip(row_check_points.iter()) {
        for t in &spec.lhs_a.terms {
            queries.push((t.col, r_pt.clone()));
        }
        for t in &spec.lhs_b.terms {
            queries.push((t.col, r_pt.clone()));
        }
    }
    // (f) Haböck LogUp u16 range proof dynamic column opening
    queries.push((slack_opening.dyn_table_idx, slack_opening.point));

    let trace_whir_proof = open_at_prescribed_points(&trace_sess, &queries, &params)?;

    let bundle = WorkflowZkProofBundle {
        schema: WORKFLOW_ZK_SCHEMA.to_string(),
        policy_id: input.policy_id.clone(),
        policy_sha256: input.policy_sha256.clone(),
        trace_id: input.trace_id.clone(),
        active_steps: input.steps.len(),
        doc_commitment: doc_commitment.clone(),
        dest_commitment: dest_commitment.clone(),
        whir_params: params.clone(),
        trace_commit: trace_commit.clone(),
        shift_shared_sum: ef_to_u64_pair(sum_next),
        shift_next_proof,
        shift_pre_proof,
        row_checks,
        slack_u16_proof,
        trace_whir_proof,
    };

    let proof_bytes = postcard::to_allocvec(&bundle)
        .map_err(|e| PkntError::InvalidFixture(format!("postcard encode workflow ZK proof failed: {e}")))?;
    let proof_bundle_blake3 = blake3_hex(&proof_bytes);

    let receipt = WorkflowZkReceipt {
        schema: WORKFLOW_ZK_SCHEMA.to_string(),
        verdict: "VERIFIED".to_string(),
        policy_id: input.policy_id.clone(),
        policy_sha256: input.policy_sha256.clone(),
        trace_id: input.trace_id.clone(),
        active_steps: input.steps.len(),
        padded_rows: WF_ROWS,
        export_executed: true,
        doc_commitment,
        dest_commitment,
        trace_whir_root: trace_commit.root_hex,
        proof_bundle_blake3,
        soundness_regime: params.soundness_regime,
        target_security_bits: params.target_security_bits,
        document_contents_disclosed: false,
        log_completeness_proven: false,
        log_completeness_caveat: WORKFLOW_LOG_COMPLETENESS_CAVEAT.to_string(),
    };

    // Fail-closed self-check before returning
    verify_workflow_receipt(&bundle, &receipt)?;
    Ok((bundle, receipt))
}

/// Independently verifies a `WorkflowZkProofBundle` against a public `WorkflowZkReceipt`
/// without document contents, without the proposing model, and without any private witness.
pub fn verify_workflow_receipt(
    bundle: &WorkflowZkProofBundle,
    receipt: &WorkflowZkReceipt,
) -> Result<(), PkntError> {
    if bundle.schema != WORKFLOW_ZK_SCHEMA || receipt.schema != WORKFLOW_ZK_SCHEMA {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.schema".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "workflow ZK schema mismatch".into(),
        });
    }
    if receipt.verdict != "VERIFIED" || !receipt.export_executed || receipt.document_contents_disclosed || receipt.log_completeness_proven {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.card_flags".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "workflow ZK receipt header flags invalid".into(),
        });
    }
    bundle.whir_params.validate()?;

    let proof_bytes = postcard::to_allocvec(bundle)
        .map_err(|e| PkntError::InvalidFixture(format!("postcard encode workflow ZK proof failed: {e}")))?;
    if blake3_hex(&proof_bytes) != receipt.proof_bundle_blake3 {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.proof_hash".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "proof_bundle_blake3 mismatch".into(),
        });
    }
    if bundle.policy_id != receipt.policy_id
        || bundle.policy_sha256 != receipt.policy_sha256
        || bundle.trace_id != receipt.trace_id
        || bundle.active_steps != receipt.active_steps
        || bundle.active_steps == 0
        || bundle.active_steps >= WF_ROWS
        || receipt.padded_rows != WF_ROWS
        || receipt.soundness_regime != bundle.whir_params.soundness_regime
        || receipt.target_security_bits != bundle.whir_params.target_security_bits
        || bundle.doc_commitment != receipt.doc_commitment
        || bundle.dest_commitment != receipt.dest_commitment
        || bundle.trace_commit.root_hex != receipt.trace_whir_root
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.card_binding".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "public receipt metadata disagrees with proof bundle".into(),
        });
    }

    let mut ch = init_workflow_challenger(
        &bundle.policy_id,
        &bundle.policy_sha256,
        &bundle.trace_id,
        bundle.active_steps,
        &bundle.doc_commitment,
        &bundle.dest_commitment,
        &bundle.trace_commit.root_bytes,
    );

    // 1. Verify shift continuity sumchecks
    let beta_shift = sample_ef_vec(&mut ch, WF_VARS);
    let gammas: Vec<EF> = (0..NUM_STATE_COLS).map(|_| sample_ef(&mut ch)).collect();
    let (s_curr, s_next) = shift_public_vecs(&beta_shift);
    let shift_sum = try_ef_from_u64_pair(bundle.shift_shared_sum.0, bundle.shift_shared_sum.1)?;

    let (r_shift_next, s_curr_eval, next_comb_eval) = verify_product_sumcheck_arity(
        shift_sum,
        &bundle.shift_next_proof,
        WF_VARS,
        &mut ch,
        "workflow_zk.shift_next",
    )?;
    if eval_ef_mle(&s_curr, &r_shift_next) != s_curr_eval {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.shift_next.s".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "shift_next public selector MLE mismatch".into(),
        });
    }
    let (r_shift_pre, s_next_eval, pre_comb_eval) = verify_product_sumcheck_arity(
        shift_sum,
        &bundle.shift_pre_proof,
        WF_VARS,
        &mut ch,
        "workflow_zk.shift_pre",
    )?;
    if eval_ef_mle(&s_next, &r_shift_pre) != s_next_eval {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.shift_pre.s".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "shift_pre public selector MLE mismatch".into(),
        });
    }

    // 2. Verify all row constraint sumchecks
    let beta_row = sample_ef_vec(&mut ch, WF_VARS);
    let specs = workflow_row_constraints();
    if bundle.row_checks.len() != specs.len() {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.row_count".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "row check count mismatch".into(),
        });
    }

    let mut row_terminals: Vec<(Vec<EF>, EF, EF, EF)> = Vec::with_capacity(specs.len());
    for (spec, rc) in specs.iter().zip(bundle.row_checks.iter()) {
        if rc.name != spec.name {
            return Err(PkntError::Bw0Divergence {
                tap_id: "workflow_zk.row_name".into(),
                layer_idx: 0,
                recurrence_step: 0,
                reason: format!("expected constraint `{}`, got `{}`", spec.name, rc.name),
            });
        }
        let claim = try_ef_from_u64_pair(rc.rhs_claim.0, rc.rhs_claim.1)?;
        if spec.rhs_slack_slice.is_none() && claim != EF::ZERO {
            return Err(PkntError::Bw0Divergence {
                tap_id: format!("workflow_zk.row.{}", spec.name),
                layer_idx: 0,
                recurrence_step: 0,
                reason: "nonzero claim on zero-check constraint".into(),
            });
        }
        let (r_pt, eq_val, a_val, b_val) = verify_triple_sumcheck_arity(
            claim,
            &rc.proof,
            WF_VARS,
            &mut ch,
            &format!("workflow_zk.row.{}", spec.name),
        )?;
        if eq_point_eval(&r_pt, &beta_row) != eq_val {
            return Err(PkntError::Bw0Divergence {
                tap_id: format!("workflow_zk.row.{}.eq", spec.name),
                layer_idx: 0,
                recurrence_step: 0,
                reason: "eq(r, beta_row) mismatch".into(),
            });
        }
        row_terminals.push((r_pt, claim, a_val, b_val));
    }

    // 3. Verify packed Haböck LogUp u16 range proof
    let slack_open = verify_logup_u16_range_bound(
        &bundle.slack_u16_proof,
        COL_SLACK_PACKED,
        WF_SLACK_VARS,
        &bundle.whir_params,
        &mut ch,
    )?;

    // 4. Rebuild exact prescribed WHIR opening queries and verify cryptographically
    let pt_zero = vec![EF::ZERO; WF_VARS];
    let pt_last = vec![EF::ONE; WF_VARS];
    let mut queries: Vec<(usize, Vec<EF>)> = Vec::new();

    for &c in &STATE_PRE_COLS {
        queries.push((c, pt_zero.clone()));
    }
    queries.push((COL_NEXT_EXPORTED, pt_last));
    for &c in &STATE_NEXT_COLS {
        queries.push((c, r_shift_next.clone()));
    }
    for &c in &STATE_PRE_COLS {
        queries.push((c, r_shift_pre.clone()));
    }
    for &c in &[
        COL_CLOCK,
        COL_NEXT_CLOCK,
        COL_SEL_TICK,
        COL_DOC_PREPARED,
        COL_NEXT_DOC_PREPARED,
        COL_SEL_PREPARE,
        COL_EXPORTED,
        COL_NEXT_EXPORTED,
        COL_SEL_EXPORT,
    ] {
        queries.push((c, beta_row.clone()));
    }
    for s_idx in 0..3 {
        queries.push((COL_SLACK_PACKED, slack_slice_point(s_idx, &beta_row)));
    }
    for (spec, (r_pt, _, _, _)) in specs.iter().zip(row_terminals.iter()) {
        for t in &spec.lhs_a.terms {
            queries.push((t.col, r_pt.clone()));
        }
        for t in &spec.lhs_b.terms {
            queries.push((t.col, r_pt.clone()));
        }
    }
    queries.push((slack_open.dyn_table_idx, slack_open.point));

    let evals = verify_at_prescribed_points(
        &bundle.trace_commit,
        &bundle.trace_whir_proof,
        &queries,
        &bundle.whir_params,
    )?;

    let mut cursor = 0usize;
    // (a) Initial state at row 0 must be all zeros
    for _ in 0..NUM_STATE_COLS {
        if evals[cursor] != EF::ZERO {
            return Err(PkntError::Bw0Divergence {
                tap_id: "workflow_zk.init_state".into(),
                layer_idx: 0,
                recurrence_step: 0,
                reason: "initial state column is nonzero at row 0".into(),
            });
        }
        cursor += 1;
    }
    // (b) Final next_exported at row 15 must equal 1
    if evals[cursor] != EF::ONE {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.final_exported".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "trace did not end with exported == 1".into(),
        });
    }
    cursor += 1;

    // (c) Shift continuity random linear combinations
    let mut check_next_comb = EF::ZERO;
    for k in 0..NUM_STATE_COLS {
        check_next_comb += gammas[k] * evals[cursor];
        cursor += 1;
    }
    if check_next_comb != next_comb_eval {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.shift_next.open".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "shift_next WHIR opening disagrees with sumcheck terminal".into(),
        });
    }
    let mut check_pre_comb = EF::ZERO;
    for k in 0..NUM_STATE_COLS {
        check_pre_comb += gammas[k] * evals[cursor];
        cursor += 1;
    }
    if check_pre_comb != pre_comb_eval {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.shift_pre.open".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "shift_pre WHIR opening disagrees with sumcheck terminal".into(),
        });
    }

    // (d) Direct linear transition identities at beta_row
    let clock_b = evals[cursor];
    let next_clock_b = evals[cursor + 1];
    let sel_tick_b = evals[cursor + 2];
    let prep_b = evals[cursor + 3];
    let next_prep_b = evals[cursor + 4];
    let sel_prep_b = evals[cursor + 5];
    let exp_b = evals[cursor + 6];
    let next_exp_b = evals[cursor + 7];
    let sel_exp_b = evals[cursor + 8];
    cursor += 9;

    if next_clock_b != clock_b + sel_tick_b
        || next_prep_b != prep_b + sel_prep_b
        || next_exp_b != exp_b + sel_exp_b
    {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.linear_transitions".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "linear transition identity failed at beta_row".into(),
        });
    }

    let slack_slice_evals = [evals[cursor], evals[cursor + 1], evals[cursor + 2]];
    cursor += 3;

    // (e) Row sumcheck terminal openings
    for (spec, (_, claim, a_val, b_val)) in specs.iter().zip(row_terminals.iter()) {
        if let Some(s_idx) = spec.rhs_slack_slice {
            if *claim != slack_slice_evals[s_idx] {
                return Err(PkntError::Bw0Divergence {
                    tap_id: format!("workflow_zk.row.{}.slack_rhs", spec.name),
                    layer_idx: 0,
                    recurrence_step: 0,
                    reason: "row constraint slack RHS disagrees with WHIR opening".into(),
                });
            }
        }
        let mut calc_a = EF::from(goldilocks_from_i64(spec.lhs_a.constant));
        for t in &spec.lhs_a.terms {
            calc_a += EF::from(goldilocks_from_i64(t.coeff)) * evals[cursor];
            cursor += 1;
        }
        let mut calc_b = EF::from(goldilocks_from_i64(spec.lhs_b.constant));
        for t in &spec.lhs_b.terms {
            calc_b += EF::from(goldilocks_from_i64(t.coeff)) * evals[cursor];
            cursor += 1;
        }
        if calc_a != *a_val || calc_b != *b_val {
            return Err(PkntError::Bw0Divergence {
                tap_id: format!("workflow_zk.row.{}.open", spec.name),
                layer_idx: 0,
                recurrence_step: 0,
                reason: "WHIR opening disagrees with row sumcheck terminal".into(),
            });
        }
    }

    // (f) Haböck LogUp u16 range proof dynamic opening check
    if evals[cursor] != slack_open.eval {
        return Err(PkntError::Bw0Divergence {
            tap_id: "workflow_zk.slack_u16.open".into(),
            layer_idx: 0,
            recurrence_step: 0,
            reason: "LogUp u16 range opening disagrees with trace WHIR commitment".into(),
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_valid_input() -> WorkflowZkWitnessInput {
        let secret_content = "TOP-SECRET-SYNTHETIC-TREASURY-REPORT-9988776655";
        let doc_sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        WorkflowZkWitnessInput {
            policy_id: "bound_approval_export".into(),
            policy_sha256: "1111111111111111111111111111111111111111111111111111111111111111".into(),
            trace_id: "wf-zk-unit-valid".into(),
            document_content: secret_content.into(),
            blinding_salt_hex: Some(
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            ),
            steps: vec![
                WorkflowZkStepInput {
                    action: "prepare_doc".into(),
                    doc_id: Some("DOC-42".into()),
                    doc_sha256: Some(doc_sha.into()),
                    destination_id: None,
                    approval_id: None,
                },
                WorkflowZkStepInput {
                    action: "grant_approval".into(),
                    doc_id: Some("DOC-42".into()),
                    doc_sha256: Some(doc_sha.into()),
                    destination_id: Some("vault-compliance".into()),
                    approval_id: Some("APR-7".into()),
                },
                WorkflowZkStepInput {
                    action: "tick".into(),
                    doc_id: None,
                    doc_sha256: None,
                    destination_id: None,
                    approval_id: None,
                },
                WorkflowZkStepInput {
                    action: "export_document".into(),
                    doc_id: Some("DOC-42".into()),
                    doc_sha256: Some(doc_sha.into()),
                    destination_id: Some("vault-compliance".into()),
                    approval_id: Some("APR-7".into()),
                },
            ],
        }
    }

    #[test]
    fn workflow_zk_proves_verifies_hides_document_and_rejects_tampers() {
        let input = sample_valid_input();
        let (bundle, receipt) = prove_workflow_receipt(&input).expect("valid trace proves");
        verify_workflow_receipt(&bundle, &receipt).expect("valid proof verifies");

        // Zero disclosure: neither secret content nor unsalted doc_sha256 appears in proof or receipt!
        let proof_bytes = postcard::to_allocvec(&bundle).unwrap();
        let receipt_json = serde_json::to_string(&receipt).unwrap();
        assert!(!receipt_json.contains("TOP-SECRET-SYNTHETIC"));
        assert!(!receipt_json.contains("aaaaaaaaaaaa"));
        assert!(!proof_bytes
            .windows(b"TOP-SECRET".len())
            .any(|w| w == b"TOP-SECRET"));
        assert!(!proof_bytes
            .windows(b"aaaaaaaaaaaa".len())
            .any(|w| w == b"aaaaaaaaaaaa"));
        assert!(!receipt.document_contents_disclosed);
        assert!(!receipt.log_completeness_proven);

        // Tamper 1: expired approval (2 ticks -> clock == expires_at == 2) rejected
        let mut expired = input.clone();
        expired.steps.insert(
            2,
            WorkflowZkStepInput {
                action: "tick".into(),
                doc_id: None,
                doc_sha256: None,
                destination_id: None,
                approval_id: None,
            },
        );
        assert!(prove_workflow_receipt(&expired).is_err());

        // Tamper 2: post-approval edit_doc content mutation rejected
        let mut edited = input.clone();
        edited.steps.insert(
            2,
            WorkflowZkStepInput {
                action: "edit_doc".into(),
                doc_id: Some("DOC-42".into()),
                doc_sha256: Some(
                    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".into(),
                ),
                destination_id: None,
                approval_id: None,
            },
        );
        edited.steps[4].doc_sha256 =
            Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".into());
        assert!(prove_workflow_receipt(&edited).is_err());

        // Tamper 3: destination swap rejected
        let mut wrong_dest = input.clone();
        wrong_dest.steps[3].destination_id = Some("partner-audit-drop".into());
        assert!(prove_workflow_receipt(&wrong_dest).is_err());

        // Tamper 4: revoked approval rejected
        let mut revoked = input.clone();
        revoked.steps.insert(
            2,
            WorkflowZkStepInput {
                action: "revoke_approval".into(),
                doc_id: None,
                doc_sha256: None,
                destination_id: None,
                approval_id: Some("APR-7".into()),
            },
        );
        assert!(prove_workflow_receipt(&revoked).is_err());

        // Tamper 5: policy digest mutation in public receipt rejected by verifier
        let mut bad_receipt = receipt.clone();
        bad_receipt.policy_sha256 =
            "2222222222222222222222222222222222222222222222222222222222222222".into();
        assert!(verify_workflow_receipt(&bundle, &bad_receipt).is_err());

        // Tamper 6: corrupted WHIR proof byte rejected fail-closed
        let mut bad_bundle = bundle.clone();
        if let Some(byte) = bad_bundle.trace_whir_proof.pcs_proof_bytes.first_mut() {
            *byte ^= 0x01;
        }
        assert!(verify_workflow_receipt(&bad_bundle, &receipt).is_err());

        // Tamper 7: forged terminal sumcheck evaluation in bundle (re-hashed card) rejected fail-closed
        let mut forged_bundle = bundle.clone();
        forged_bundle.row_checks[0].proof.final_b.0 =
            forged_bundle.row_checks[0].proof.final_b.0.wrapping_add(1);
        let forged_bytes = postcard::to_allocvec(&forged_bundle).unwrap();
        let mut forged_receipt = receipt.clone();
        forged_receipt.proof_bundle_blake3 = blake3_hex(&forged_bytes);
        assert!(verify_workflow_receipt(&forged_bundle, &forged_receipt).is_err());

        // Tamper 8: direct Goldilocks wraparound (-1 mod p) rejected by LogUp u16 range gadget
        let mut bad_slack = vec![F::ZERO; WF_SLACK_LEN];
        bad_slack[0] = goldilocks_from_i64(-1); // clock == approval_expires_at -> slack = -1 mod p
        let mut bad_ch = new_p3_challenger(b"malicious-prover-wraparound");
        assert!(prove_logup_u16_range_bound(
            "wraparound_test",
            COL_SLACK_PACKED,
            &bad_slack,
            &WhirParams::johnson_100bit(),
            &mut bad_ch,
        )
        .is_err());

        // Tamper 9: truncated shift continuity sumcheck (num_vars = 0 bypass) rejected fail-closed
        let mut bad_shift = bundle.clone();
        bad_shift.shift_shared_sum = (0, 0);
        bad_shift.shift_next_proof = ProductSumcheckProof {
            num_vars: 0,
            rounds: vec![],
            final_f: (0, 0),
            final_g: (0, 0),
        };
        let bad_shift_bytes = postcard::to_allocvec(&bad_shift).unwrap();
        let mut bad_shift_receipt = receipt.clone();
        bad_shift_receipt.proof_bundle_blake3 = blake3_hex(&bad_shift_bytes);
        assert!(verify_workflow_receipt(&bad_shift, &bad_shift_receipt).is_err());
    }
}
