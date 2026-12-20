//! Public, finite BPD experiment. A single WHIR tree binds all three visits.
//! The input, factorization, masks, and all readouts are public. This uses
//! PKNT's ordinary PCS and makes no hiding claim about the synthetic states.
use crate::sumcheck::{
    prove_dense_matmul, prove_factored_matmul, verify_dense_matmul, verify_factored_matmul,
    DenseMatMulProof, FactoredMatMulProof,
};
use p3_challenger::CanObserve;
use p3_field::PrimeCharacteristicRing;
use pknt_ir::PkntError;
use pknt_whir::{
    commit_multilinear_tables, eval_multilinear_ext as eval, goldilocks_from_i64 as lift,
    new_p3_challenger, open_at_prescribed_points, verify_at_prescribed_points, PkntChallenger,
    WhirCommittedSet, WhirOpeningProof, WhirParams, F,
};
use serde::{Deserialize, Serialize};

const SCHEMA: &str = "pknt-loop-bpd-public-v1";
const VISITS: usize = 3;
const ROWS: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Statement {
    pub schema: String,
    pub target: usize,
    pub sham: usize,
    pub w: [i8; 4],
    /// Each visit lists clean, target, sham, and persistent target in that order.
    /// Each arm enumerates {-1,+1}^4 lexicographically.
    pub margins: [Vec<i8>; VISITS],
    /// Supplied separately by the verifier, never taken from the proof.
    #[serde(skip)]
    context: Option<[u8; 32]>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Proof {
    states: WhirCommittedSet,
    steps: Vec<(FactoredMatMulProof, DenseMatMulProof)>,
    openings: WhirOpeningProof,
}

fn invalid(msg: &str) -> PkntError {
    PkntError::InvalidFixture(format!("loop BPD: {msg}"))
}

fn vector(x: &[i8]) -> Vec<F> {
    x.iter().map(|&v| lift(i64::from(v))).collect()
}

impl Statement {
    /// Bind exact external evidence bytes to this public computation.
    /// This gives no authenticity or semantic guarantees about those bytes.
    pub fn bind_context(&mut self, bytes: &[u8]) {
        self.context = Some(*blake3::hash(bytes).as_bytes());
    }

    /// For a first-visit write of x[c], the scalar readout contribution
    /// at visit t is x[c] times (w^T A^(t-1) u_c). For the public left
    /// rotation, u_c = A e_c and A^t e_c = e_((c-t) mod 4).
    pub fn first_write_coefficients(&self) -> [[i8; 2]; VISITS] {
        std::array::from_fn(|t| [self.target, self.sham].map(|c| self.w[(c % 4 + 3 - t) % 4]))
    }

    fn validate(&self) -> Result<(), PkntError> {
        if self.schema != SCHEMA
            || self.target >= 4
            || self.sham >= 4
            || self.target == self.sham
            || self.w.iter().any(|v| v.unsigned_abs() > 3)
            || self
                .margins
                .iter()
                .any(|m| m.len() != ROWS || m.iter().any(|v| v.unsigned_abs() > 12))
        {
            return Err(invalid("statement shape or domain"));
        }
        let first = &self.margins[0];
        let last = &self.margins[2];
        if first[..16] != first[16..32]
            || first[..16] != first[32..48]
            || last[..16].contains(&0)
            || last[15] <= 0
            || last[31] >= 0
            || last[47] <= 0
        {
            return Err(invalid("delayed contrast"));
        }
        // Cross-check the two single deletions on every signed input.
        // The persistent arm contains repeat interventions and needs the
        // full masked transition proof below.
        for (m, coeff) in self.margins.iter().zip(self.first_write_coefficients()) {
            for (arm, c) in [self.target, self.sham].into_iter().enumerate() {
                for row in 0..16 {
                    let x = if (row >> (3 - c)) & 1 == 1 { 1 } else { -1 };
                    if m[row] - m[16 * (arm + 1) + row] != x * coeff[arm] {
                        return Err(invalid("first-write contribution"));
                    }
                }
            }
        }
        Ok(())
    }

    fn transcript(&self, states: &WhirCommittedSet) -> Result<PkntChallenger, PkntError> {
        let mut ch = new_p3_challenger(SCHEMA.as_bytes());
        if let Some(context) = self.context {
            ch = new_p3_challenger(b"pknt-loop-bpd-public-with-context-v1");
            for byte in context {
                ch.observe(F::from_u8(byte));
            }
        }
        let digest = blake3::hash(&postcard::to_allocvec(self).map_err(|_| invalid("statement"))?);
        for &byte in digest.as_bytes().iter().chain(states.root_bytes.iter()) {
            ch.observe(F::from_u8(byte));
        }
        Ok(ch)
    }

    fn mask(&self, visit: usize) -> Vec<F> {
        (0..ROWS * 4)
            .map(|i| {
                let c = i % 4;
                let drop = match i / 64 {
                    1 => visit == 0 && c == self.target,
                    2 => visit == 0 && c == self.sham,
                    3 => c == self.target,
                    _ => false,
                };
                if drop {
                    F::ZERO
                } else {
                    F::ONE
                }
            })
            .collect()
    }
}

fn public_tables() -> (Vec<F>, Vec<F>, Vec<F>) {
    let x = (0..ROWS * 4)
        .map(|i| {
            lift(if ((i / 4) >> (3 - i % 4)) & 1 == 1 {
                1
            } else {
                -1
            })
        })
        .collect();
    let v = (0..16).map(|i| F::from_bool(i / 4 == i % 4)).collect();
    let u = (0..16)
        .map(|i| F::from_bool(i / 4 == (i % 4 + 1) % 4))
        .collect();
    (x, v, u)
}

pub fn prove(statement: &Statement, trace: &[Vec<[i8; 4]>]) -> Result<Proof, PkntError> {
    statement.validate()?;
    if trace.len() != VISITS || trace.iter().any(|s| s.len() != ROWS) {
        return Err(invalid("trace shape"));
    }
    let params = WhirParams::johnson_100bit();
    let (input, v, u) = public_tables();
    let tables: Vec<_> = trace
        .iter()
        .map(|rows| vector(rows.as_flattened()))
        .collect();
    // Validate captured BPD outputs before invoking sumcheck (which assumes valid inputs).
    for (t, y) in tables.iter().enumerate() {
        let x = if t == 0 { &input } else { &tables[t - 1] };
        let mask = statement.mask(t);
        let w = vector(&statement.w);
        for r in 0..ROWS {
            let mut margin = F::ZERO;
            for j in 0..4 {
                let src = 4 * r + (j + 1) % 4;
                if y[4 * r + j] != x[src] * mask[src] {
                    return Err(invalid("transition"));
                }
                margin += y[4 * r + j] * w[j];
            }
            if margin != lift(statement.margins[t][r].into()) {
                return Err(invalid("margin"));
            }
        }
    }
    let (states, session) = commit_multilinear_tables(&tables, &params, SCHEMA)?;
    let mut ch = statement.transcript(&states)?;
    let mut steps = Vec::new();
    let mut queries = Vec::new();
    for (t, y) in tables.iter().enumerate() {
        let x = if t == 0 { &input } else { &tables[t - 1] };
        // V is the identity, so the coefficient table is exactly x.
        let (step, a) = prove_factored_matmul(
            "visit",
            x,
            &v,
            x,
            &statement.mask(t),
            &u,
            y,
            6,
            2,
            2,
            2,
            &mut ch,
        );
        let (read, b) = prove_dense_matmul(
            "margin",
            y,
            &vector(&statement.w),
            &vector(&statement.margins[t]),
            6,
            2,
            0,
            &mut ch,
        );
        if t > 0 {
            queries.push((t - 1, a.x_point));
        }
        queries.push((t, a.y_point));
        queries.push((t, b.x_point));
        steps.push((step, read));
    }
    let openings = open_at_prescribed_points(&session, &queries, &params)?;
    let proof = Proof {
        states,
        steps,
        openings,
    };
    verify(statement, &proof)?;
    Ok(proof)
}

pub fn verify(statement: &Statement, proof: &Proof) -> Result<(), PkntError> {
    statement.validate()?;
    let states = &proof.states;
    if states.domain_sep != SCHEMA
        || states.table_vars != [8; 3]
        || states.logical_lens != [256; 3]
        || states.stacked_num_vars != 10
        || proof.steps.len() != VISITS
    {
        return Err(invalid("layout"));
    }
    let (input, v, u) = public_tables();
    let mut ch = statement.transcript(states)?;
    let mut queries = Vec::new();
    let mut expected = Vec::new();
    for (t, (step, read)) in proof.steps.iter().enumerate() {
        if (step.n_rows, step.n_in, step.n_rank, step.n_out) != (6, 2, 2, 2)
            || (read.n_rows, read.n_in, read.n_out) != (6, 2, 0)
            || step.label != "visit"
            || read.label != "margin"
        {
            return Err(invalid("step dimensions"));
        }
        let a = verify_factored_matmul(step, &mut ch)?;
        let b = verify_dense_matmul(read, &mut ch)?;
        if eval(&v, &a.v_point) != a.v_eval
            || eval(&u, &a.u_point) != a.u_eval
            || eval(&statement.mask(t), &a.m_point) != a.m_eval
            || eval(&vector(&statement.w), &b.w_point) != b.w_eval
            || eval(&vector(&statement.margins[t]), &b.y_point) != b.y_eval
        {
            return Err(invalid("shared factors, mask or readout"));
        }
        if t == 0 {
            if eval(&input, &a.x_point) != a.x_eval {
                return Err(invalid("initial state"));
            }
        } else {
            // This is the SAME committed column opened as the preceding visit's y.
            queries.push((t - 1, a.x_point));
            expected.push(a.x_eval);
        }
        queries.push((t, a.y_point));
        expected.push(a.y_eval);
        queries.push((t, b.x_point));
        expected.push(b.x_eval);
    }
    if verify_at_prescribed_points(
        states,
        &proof.openings,
        &queries,
        &WhirParams::johnson_100bit(),
    )? != expected
    {
        return Err(invalid("state linkage"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn delayed_write_matches_bpd_and_binds_visits() {
        let public: Statement =
            serde_json::from_str(include_str!("../../../research/loop_bpd/statement.json"))
                .unwrap();
        let mut trace: Vec<Vec<[i8; 4]>> =
            serde_json::from_str(include_str!("../../../research/loop_bpd/trace.json")).unwrap();
        let proof = prove(&public, &trace).unwrap();
        assert_eq!(
            public.first_write_coefficients(),
            [[0, 0], [-1, 0], [3, -1]]
        );
        let mut bound = public.clone();
        bound.bind_context(b"public evidence");
        assert!(verify(&bound, &proof).is_err());
        let contextual = prove(&bound, &trace).unwrap();
        assert!(verify(&public, &contextual).is_err());
        bound.bind_context(b"other evidence");
        assert!(verify(&bound, &contextual).is_err());
        let mut bad_edit = public.clone();
        bad_edit.margins[2][16] += 1;
        assert!(bad_edit.validate().is_err());
        let mut wrong = public.clone();
        wrong.margins[1][0] += 1;
        assert!(verify(&wrong, &proof).is_err());
        wrong = public.clone();
        wrong.target = 2;
        assert!(verify(&wrong, &proof).is_err());
        let mut reordered = proof.clone();
        reordered.steps.swap(1, 2);
        assert!(verify(&public, &reordered).is_err());
        trace[1][17][2] += 1;
        assert!(prove(&public, &trace).is_err());
    }
}
