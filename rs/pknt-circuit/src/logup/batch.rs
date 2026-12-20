//! Mixed arity, shared-table Haböck LogUp. Multiplicities are one extra
//! column of the caller's phase commitment, observed *before* zeta. Its
//! evaluation is opened alongside the input columns. Only the inverses
//! require an additional WHIR tree. Both openings are mandatory.
use super::*;
use pknt_whir::{eval_multilinear_ext, goldilocks_to_u64};

#[derive(Clone, Copy, Debug)]
pub struct U16Query {
    pub table: usize,
    pub vars: usize,
    pub shift: u16,
}

impl U16Query {
    pub fn new(table: usize, vars: usize, shift: u16) -> Self {
        Self { table, vars, shift }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fraction {
    pub sum: (u64, u64),
    pub linear: LinearSumcheckProof,
    pub inverse: TripleSumcheckProof,
    /// Unshifted outer evaluation, or m(beta) for the table.
    pub outer_eval: (u64, u64),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogUpU16BatchProof {
    pub batch_inv_commit: WhirCommittedSet,
    /// Ordered queries followed by the single table fraction.
    pub fractions: Vec<Fraction>,
    pub opening: WhirOpeningProof,
}

fn err(reason: &str) -> PkntError {
    PkntError::InvalidFixture(format!("u16 batch: {reason}"))
}

fn shifted(q: U16Query, x: F) -> Result<usize, PkntError> {
    let t = goldilocks_to_u64(x + F::from_u16(q.shift));
    if t >= LUT_ENTRIES as u64 {
        return Err(err(&format!(
            "table {} shift {} outside u16",
            q.table, q.shift
        )));
    }
    Ok(t as usize)
}

/// Call this before the outer commitment. Repeated references with different
/// offsets count separately, without duplicating any witness column.
pub fn u16_multiplicities(spec: &[U16Query], columns: &[&[F]]) -> Result<Vec<F>, PkntError> {
    if spec.is_empty() || spec.len() != columns.len() {
        return Err(err("column count"));
    }
    let mut m = vec![F::ZERO; LUT_ENTRIES];
    for (&q, &xs) in spec.iter().zip(columns) {
        if q.vars >= usize::BITS as usize || xs.len() != 1usize << q.vars {
            return Err(err("column length"));
        }
        for &x in xs {
            m[shifted(q, x)?] += F::ONE;
        }
    }
    Ok(m)
}

fn start(
    spec: &[U16Query],
    mult_idx: usize,
    params: &WhirParams,
    ch: &mut PkntChallenger,
) -> Result<EF, PkntError> {
    params.validate()?;
    if spec.is_empty() {
        return Err(err("empty"));
    }
    ch.observe(F::from_u64(0x75313601));
    ch.observe(F::from_usize(mult_idx));
    ch.observe(F::from_usize(spec.len()));
    for &q in spec {
        if !(params.folding_factor as usize..=30).contains(&q.vars) {
            return Err(err("arity"));
        }
        ch.observe(F::from_usize(q.table));
        ch.observe(F::from_usize(q.vars));
        ch.observe(F::from_u16(q.shift));
    }
    Ok(sample_ef(ch))
}

// The Qwen-shaped static stack rounds up to 2^26. p3-whir 0.8
// requires 22 grinding bits for that size under the 100-bit Johnson profile.
// Derive this from the verifier's plan, never a prover-supplied budget.
fn inverse_params(spec: &[U16Query], params: &WhirParams) -> WhirParams {
    let mut inv = params.clone();
    let elems = 2 * (LUT_ENTRIES + spec.iter().map(|q| 1usize << q.vars).sum::<usize>());
    if elems > (1 << 24) {
        inv.pow_grinding_bits = inv.pow_grinding_bits.max(22);
    }
    inv
}

fn add_queries(points: &mut Vec<(usize, Vec<EF>)>, i: usize, point: &[EF]) {
    points.push((2 * i, point.to_vec()));
    points.push((2 * i + 1, point.to_vec()));
}

fn join(tables: &[Vec<F>], i: usize) -> Vec<EF> {
    tables[2 * i]
        .iter()
        .zip(&tables[2 * i + 1])
        .map(|(&a, &b)| combine_ef(a.into(), b.into()))
        .collect()
}

fn observe_batch(ch: &mut PkntChallenger, commit: &WhirCommittedSet) {
    for byte in commit.root_bytes {
        ch.observe(F::from_u8(byte));
    }
}

// The caller observes the outer commitment including m before calling this function.
// Returned openings are in spec order, followed by the outer m opening.
pub fn prove_logup_u16_batch(
    spec: &[U16Query],
    columns: &[&[F]],
    mult_idx: usize,
    m: &[F],
    params: &WhirParams,
    ch: &mut PkntChallenger,
) -> Result<(LogUpU16BatchProof, Vec<LogUpDynColOpening>), PkntError> {
    if u16_multiplicities(spec, columns)? != m {
        return Err(err("histogram mismatch"));
    }
    let zeta = start(spec, mult_idx, params, ch)?;
    let params = &inverse_params(spec, params);
    // Invert at most 65536 distinct field elements even for multi-million-row witnesses.
    let inv = (0..LUT_ENTRIES)
        .map(|j| {
            (zeta - EF::from_usize(j))
                .try_inverse()
                .ok_or_else(|| err("pole"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut tables = Vec::new();
    for (&q, &xs) in spec.iter().zip(columns) {
        let h = xs
            .iter()
            .map(|&x| Ok(inv[shifted(q, x)?]))
            .collect::<Result<Vec<_>, PkntError>>()?;
        let (a, b) = split_ef_vec(&h);
        tables.extend([a, b]);
    }
    let ht: Vec<_> = inv.iter().zip(m).map(|(&v, &n)| v * EF::from(n)).collect();
    let (a, b) = split_ef_vec(&ht);
    tables.extend([a, b]);
    let (batch_inv_commit, session) =
        commit_multilinear_tables(&tables, params, "pknt-u16-batch-inv-v1")?;
    observe_batch(ch, &batch_inv_commit);

    let mut fractions = Vec::new();
    let mut points = Vec::new();
    let mut outer = Vec::new();
    let mut balance = EF::ZERO;
    for i in 0..=spec.len() {
        let h = join(&tables, i);
        let (s, r, linear) = prove_linear_sumcheck(h.clone(), ch);
        add_queries(&mut points, i, &r);
        let beta = sample_ef_vec(ch, linear.num_vars);
        let denom = if i < spec.len() {
            balance += s;
            let pole = zeta - EF::from_u16(spec[i].shift);
            columns[i].iter().map(|&v| pole - EF::from(v)).collect()
        } else {
            balance -= s;
            (0..LUT_ENTRIES).map(|j| zeta - EF::from_usize(j)).collect()
        };
        let (rhs, rz, inverse) = prove_triple_sumcheck(eq_evals_p3(&beta), h, denom, ch);
        add_queries(&mut points, i, &rz);
        let (dyn_table_idx, point, eval) = if i < spec.len() {
            if rhs != EF::ONE {
                return Err(err("inverse relation"));
            }
            let v = eval_multilinear_ext(columns[i], &rz);
            (spec[i].table, rz, v)
        } else {
            (mult_idx, beta, rhs)
        };
        outer.push(LogUpDynColOpening {
            dyn_table_idx,
            point,
            eval,
        });
        fractions.push(Fraction {
            sum: ef_to_u64_pair(s),
            linear,
            inverse,
            outer_eval: ef_to_u64_pair(eval),
        });
    }
    if balance != EF::ZERO {
        return Err(err("fraction sum"));
    }
    drop(tables);
    let opening = open_at_prescribed_points(&session, &points, params)?;
    Ok((
        LogUpU16BatchProof {
            batch_inv_commit,
            fractions,
            opening,
        },
        outer,
    ))
}

/// The caller MUST check every returned evaluation against its original outer
/// commitment, including the last (multiplicity) opening.
pub fn verify_logup_u16_batch(
    proof: &LogUpU16BatchProof,
    spec: &[U16Query],
    mult_idx: usize,
    params: &WhirParams,
    ch: &mut PkntChallenger,
) -> Result<Vec<LogUpDynColOpening>, PkntError> {
    let zeta = start(spec, mult_idx, params, ch)?;
    let params = &inverse_params(spec, params);
    let commit = &proof.batch_inv_commit;
    let vars: Vec<_> = spec
        .iter()
        .map(|q| q.vars)
        .chain([16])
        .flat_map(|n| [n, n])
        .collect();
    let lens: Vec<_> = vars.iter().map(|n| 1usize << n).collect();
    if proof.fractions.len() != spec.len() + 1
        || commit.domain_sep != "pknt-u16-batch-inv-v1"
        || commit.table_vars != vars
        || commit.logical_lens != lens
        || commit.stacked_num_vars
            != lens.iter().sum::<usize>().next_power_of_two().ilog2() as usize
    {
        return Err(err("inverse layout"));
    }
    observe_batch(ch, commit);
    let mut balance = EF::ZERO;
    let mut points = Vec::new();
    let mut expected = Vec::new();
    let mut outer = Vec::new();
    for (i, f) in proof.fractions.iter().enumerate() {
        let n = vars[2 * i];
        if f.linear.num_vars != n || f.inverse.num_vars != n {
            return Err(err("sumcheck arity"));
        }
        let s = ef_from_u64_pair(f.sum.0, f.sum.1);
        let eval = ef_from_u64_pair(f.outer_eval.0, f.outer_eval.1);
        let (r, h) = verify_linear_sumcheck(s, &f.linear, ch, "batch.sum")?;
        add_queries(&mut points, i, &r);
        expected.push(h);
        let beta = sample_ef_vec(ch, n);
        let table = i == spec.len();
        let rhs = if table { eval } else { EF::ONE };
        let (rz, eq, hz, d) = verify_triple_sumcheck(rhs, &f.inverse, ch, "batch.inverse")?;
        if eq != eq_point_eval(&beta, &rz) {
            return Err(err("equality polynomial"));
        }
        add_queries(&mut points, i, &rz);
        expected.push(hz);
        let (dyn_table_idx, point) = if table {
            balance -= s;
            if d != zeta - eval_identity_index_mle(&rz) {
                return Err(err("table denominator"));
            }
            (mult_idx, beta)
        } else {
            balance += s;
            if d != zeta - EF::from_u16(spec[i].shift) - eval {
                return Err(err("query denominator"));
            }
            (spec[i].table, rz)
        };
        outer.push(LogUpDynColOpening {
            dyn_table_idx,
            point,
            eval,
        });
    }
    if balance != EF::ZERO {
        return Err(err("fraction sum"));
    }
    let opened = verify_at_prescribed_points(commit, &proof.opening, &points, params)?;
    for (pair, want) in opened.chunks_exact(2).zip(expected) {
        if combine_ef(pair[0], pair[1]) != want {
            return Err(err("inverse opening"));
        }
    }
    Ok(outer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pknt_whir::new_p3_challenger;

    #[test]
    fn caps_and_signed_endpoints() {
        for cap in [15u16, 255] {
            let plan = [U16Query::new(0, 4, 0), U16Query::new(0, 4, u16::MAX - cap)];
            for x in [-1, 0, cap as i64, cap as i64 + 1, 1000, 65535] {
                let col = [goldilocks_from_i64(x); 16];
                assert_eq!(
                    u16_multiplicities(&plan, &[&col, &col]).is_ok(),
                    (0..=cap as i64).contains(&x)
                );
            }
        }
        for x in [-32769, -32768, 32767, 32768] {
            let col = [goldilocks_from_i64(x); 16];
            assert_eq!(
                u16_multiplicities(&[U16Query::new(0, 4, 32768)], &[&col]).is_ok(),
                (-32768..=32767).contains(&x)
            );
        }
    }

    #[test]
    fn mixed_arities_and_verifier_owned_offsets() {
        let params = WhirParams::johnson_100bit();
        let signed: Vec<_> = (-16..16).map(goldilocks_from_i64).collect();
        let high: Vec<_> = (0..16).map(goldilocks_from_i64).collect();
        let plan = [
            U16Query::new(0, 5, 32768),
            U16Query::new(1, 4, 0),
            U16Query::new(1, 4, 65520),
        ];
        let cols: [&[F]; 3] = [&signed, &high, &high];
        let m = u16_multiplicities(&plan, &cols).unwrap();
        assert_eq!(m.iter().copied().sum::<F>(), F::from_u64(64));
        let (commit, session) =
            commit_multilinear_tables(&[signed.clone(), high.clone(), m.clone()], &params, "outer")
                .unwrap();
        let transcript = || {
            let mut ch = new_p3_challenger(b"mixed-batch");
            observe_root(&mut ch, &commit.root_bytes);
            ch
        };
        let (proof, opens) =
            prove_logup_u16_batch(&plan, &cols, 2, &m, &params, &mut transcript()).unwrap();
        let points = |ops: &[LogUpDynColOpening]| {
            ops.iter()
                .map(|op| (op.dyn_table_idx, op.point.clone()))
                .collect::<Vec<_>>()
        };
        let outer = open_at_prescribed_points(&session, &points(&opens), &params).unwrap();
        let ops = verify_logup_u16_batch(&proof, &plan, 2, &params, &mut transcript()).unwrap();
        let got = verify_at_prescribed_points(&commit, &outer, &points(&ops), &params).unwrap();
        assert_eq!(got, ops.iter().map(|op| op.eval).collect::<Vec<_>>());
        let mut wrong = plan;
        wrong[2].shift = 0;
        assert!(verify_logup_u16_batch(&proof, &wrong, 2, &params, &mut transcript()).is_err());
        let mut malformed = proof.clone();
        malformed.fractions[1].inverse.num_vars = 3;
        assert!(verify_logup_u16_batch(&malformed, &plan, 2, &params, &mut transcript()).is_err());
        let mut wrong_m = proof;
        wrong_m.fractions.last_mut().unwrap().outer_eval.0 ^= 1;
        assert!(verify_logup_u16_batch(&wrong_m, &plan, 2, &params, &mut transcript()).is_err());
    }
}
