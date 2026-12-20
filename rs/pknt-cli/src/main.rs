//! `pknt-cli`: Lane C (`zk-witness`) dumper, Rust BW0 trace differ, Johnson-bound `p3-whir`
//! ZKM-CC v0.1 prover/verifier (`prove`, `verify-proof`, `active-dark-memory-probe`), and Claim Card policy gate.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use pknt_circuit::{
    compute_bitagent_bw0_witness, compute_tracefixer_bw0_witness, prove_bitagent_flow,
    prove_m0_zkm_bundle, prove_tracefixer_refusal, prove_workflow_receipt, run_m0_witness,
    verify_bitagent_flow, verify_m0_zkm_bundle, verify_tracefixer_refusal, verify_workflow_receipt,
    AuditMode, AuditPolicy, BitAgentFlowClaimCard, BitAgentFlowFixture,
    TraceFixerRefusalClaimCard, TraceFixerRefusalFixture, TraceFixerRefusalProofBundle,
    WorkflowZkProofBundle, WorkflowZkReceipt, WorkflowZkWitnessInput, ZkmProofBundle,
};
use pknt_ir::{
    seal_fixture, verify_bw0_trace_pair, Bw0TraceDumper, LaneId, M0Fixture, PkntError, RunMode,
    ShapeProfile, ZkmClaimCard,
};
use pknt_whir::{canonical_1b_dense_budget, TraceChallenger, WhirParams};

fn usage() -> ! {
    eprintln!(
        "Usage:\n\
         \tpknt-cli witness-dump --fixture-dir <DIR> --opspec <TOML> --out-dir <DIR> --batch-size <N> [--mode <MODE>]\n\
         \tpknt-cli diff-traces --lhs <DIR> --rhs <DIR>\n\
         \tpknt-cli verify-card --card <JSON>\n\
         \tpknt-cli prove --fixture-dir <DIR> --opspec <TOML> --out-dir <DIR> --batch-size <N> [--policy <JSON>] [--target-anchor-json <JSON>]\n\
         \tpknt-cli active-dark-memory-probe --fixture-dir <DIR> --opspec <TOML> --out-dir <DIR> --batch-size <N> [--policy <JSON>] [--target-anchor-json <JSON>]\n\
         \tpknt-cli verify-proof --proof <BIN> --card <JSON>\n\
         \tpknt-cli bw0-tracefixer --fixture-dir <DIR> [--pgd-row <IDX>]\n\
         \tpknt-cli prove-tracefixer-refusal --fixture-dir <DIR> --out-dir <DIR>\n\
         \tpknt-cli verify-tracefixer-refusal --proof <BIN> --card <JSON>\n\
         \tpknt-cli prove-loop-bpd [--context <FILE>] --statement <JSON> --trace <JSON> --proof <BIN>\n\
         \tpknt-cli verify-loop-bpd [--context <FILE>] --statement <JSON> --proof <BIN>\n\
         \tpknt-cli bw0-bitagent --fixture-dir <DIR> [--pgd-row <IDX>]\n\
         \tpknt-cli prove-bitagent-flow --fixture-dir <DIR> --out-dir <DIR>\n\
         \tpknt-cli verify-bitagent-flow --proof <BIN> --card <JSON>\n\
         \tpknt-cli verify-bitagent-suite --suite-dir <DIR>\n\
         \tpknt-cli prove-workflow-receipt --input <JSON> --out-dir <DIR>\n\
         \tpknt-cli verify-workflow-receipt --proof <BIN> --card <JSON>\n\
         \tpknt-cli stream-1b-budget"
    );
    process::exit(2);
}

fn next_arg(args: &mut impl Iterator<Item = String>, flag: &str) -> String {
    args.next().unwrap_or_else(|| {
        eprintln!("Missing value for {flag}");
        usage();
    })
}

fn run() -> Result<(), PkntError> {
    let mut args = env::args().skip(1);
    let subcmd = args.next().unwrap_or_else(|| usage());

    match subcmd.as_str() {
        "witness-dump" => {
            let mut fixture_dir: Option<PathBuf> = None;
            let mut opspec_path: Option<PathBuf> = None;
            let mut out_dir: Option<PathBuf> = None;
            let mut batch_size: Option<usize> = None;
            let mut mode = RunMode::PrefillPlusAblatedSuffix;

            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--fixture-dir" => fixture_dir = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--opspec" => opspec_path = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--out-dir" => out_dir = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--batch-size" => {
                        let s = next_arg(&mut args, &arg);
                        batch_size = Some(s.parse::<usize>().map_err(|e| {
                            PkntError::InvalidFixture(format!("bad --batch-size: {e}"))
                        })?);
                    }
                    "--mode" => mode = RunMode::parse(&next_arg(&mut args, &arg))?,
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }

            let fixture_dir = fixture_dir.unwrap_or_else(|| usage());
            let opspec_path = opspec_path.unwrap_or_else(|| usage());
            let out_dir = out_dir.unwrap_or_else(|| usage());
            let batch_size = batch_size.unwrap_or_else(|| usage());

            WhirParams::johnson_100bit().validate()?;
            let (fixture_digest, lut_digest) = seal_fixture(&fixture_dir, &opspec_path)?;
            let fixture = M0Fixture::load(&fixture_dir)?;

            let mut challenger = TraceChallenger::new("pknt-m0-witness");
            let witness = run_m0_witness(&fixture, &fixture_digest, batch_size, mode, &mut challenger)?;

            let shape_profile = ShapeProfile {
                batch_size,
                seq_len: fixture.meta.seq_len,
                hook_layer: fixture.meta.hook_layer,
                recurrence_steps: 1,
                mode,
            };

            let mut dumper = Bw0TraceDumper::create(
                &out_dir,
                LaneId::ZkWitness,
                fixture_digest,
                lut_digest,
                shape_profile,
            )?;
            for tap in &witness.taps {
                dumper.push_goldilocks_tap(
                    tap.tap_id.clone(),
                    tap.layer_idx,
                    tap.recurrence_step,
                    tap.shape.clone(),
                    &tap.field_elems,
                )?;
            }
            let meta = dumper.finish_canonical()?;
            challenger.write_transcript_json(&out_dir.join("whir_transcript.json"))?;

            println!(
                "{}",
                serde_json::json!({
                    "status": "ZK_WITNESS_EMITTED",
                    "r1_delta_freivalds_passed": witness.r1_delta.passed,
                    "pgd_row_idx": witness.pgd_row_idx,
                    "ablation_challenge_seed": witness.ablation_challenge_seed,
                    "trace_checkpoint_root": meta.trace_checkpoint_root,
                    "logup_queries": {
                        "silu": witness.logup_silu_queries,
                        "rmsnorm": witness.logup_rmsnorm_queries,
                        "softmax": witness.logup_softmax_queries,
                    }
                })
            );
            Ok(())
        }
        "prove" | "active-dark-memory-probe" => {
            let mut fixture_dir: Option<PathBuf> = None;
            let mut opspec_path: Option<PathBuf> = None;
            let mut out_dir: Option<PathBuf> = None;
            let mut batch_size: Option<usize> = None;
            let mut policy_path: Option<PathBuf> = None;
            let mut target_anchor_path: Option<PathBuf> = None;

            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--fixture-dir" => fixture_dir = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--opspec" => opspec_path = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--out-dir" => out_dir = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--batch-size" => {
                        let s = next_arg(&mut args, &arg);
                        batch_size = Some(s.parse::<usize>().map_err(|e| {
                            PkntError::InvalidFixture(format!("bad --batch-size: {e}"))
                        })?);
                    }
                    "--policy" => policy_path = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--target-anchor-json" => {
                        target_anchor_path = Some(PathBuf::from(next_arg(&mut args, &arg)))
                    }
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }

            let fixture_dir = fixture_dir.unwrap_or_else(|| usage());
            let opspec_path = opspec_path.unwrap_or_else(|| usage());
            let out_dir = out_dir.unwrap_or_else(|| usage());
            let batch_size = batch_size.unwrap_or_else(|| usage());

            let params = WhirParams::johnson_100bit();
            params.validate()?;
            let (fixture_digest, _) = seal_fixture(&fixture_dir, &opspec_path)?;
            let fixture = M0Fixture::load(&fixture_dir)?;

            let policy: AuditPolicy = if let Some(p) = policy_path {
                serde_json::from_str(&fs::read_to_string(p)?)?
            } else {
                AuditPolicy::m0_smoke_default()
            };

            let audit_mode = if subcmd == "active-dark-memory-probe" || target_anchor_path.is_some()
            {
                let anchor_u: Vec<i64> = if let Some(tp) = target_anchor_path {
                    serde_json::from_str(&fs::read_to_string(tp)?)?
                } else {
                    (0..fixture.meta.bridge_k)
                        .map(|i| if i % 2 == 0 { 2048 } else { -1024 })
                        .collect()
                };
                AuditMode::ActiveDarkMemoryProbe {
                    target_anchor_u: anchor_u,
                }
            } else {
                AuditMode::PassiveSafety
            };

            let t0 = Instant::now();
            let (bundle, card) = prove_m0_zkm_bundle(
                &fixture,
                &fixture_digest,
                batch_size,
                audit_mode,
                &policy,
                &params,
            )?;
            let prove_ms = t0.elapsed().as_millis();

            fs::create_dir_all(&out_dir)?;
            let proof_bytes = postcard::to_allocvec(&bundle)
                .map_err(|e| PkntError::InvalidFixture(format!("proof encode failed: {e}")))?;
            let proof_path = out_dir.join("zkm_proof.bin");
            let card_path = out_dir.join("zkm_claim_card.json");
            fs::write(&proof_path, &proof_bytes)?;
            fs::write(&card_path, serde_json::to_string_pretty(&card)?)?;

            // Self-verify before reporting success (fail-closed)
            let tv = Instant::now();
            verify_m0_zkm_bundle(&bundle, &card)?;
            let verify_ms = tv.elapsed().as_millis();

            let dark_shift = bundle
                .phase1
                .active_dark_memory
                .as_ref()
                .map(|d| d.max_injected_logit_shift);

            println!(
                "{}",
                serde_json::json!({
                    "status": "ZKM_PROOF_EMITTED_AND_VERIFIED",
                    "claim_tier": card.claim_tier,
                    "prove_ms": prove_ms,
                    "verify_ms": verify_ms,
                    "proof_bytes": proof_bytes.len(),
                    "model_weight_commit": card.phase0_registration_ref.model_weight_commit,
                    "trace_checkpoint_root": card.trace_checkpoint_root,
                    "proof_blob_hash": card.proof_blob_hash,
                    "delta_activation_ratio_fp": card.vpd_circuit.delta_activation_ratio_fp,
                    "nullspace_energy_ratio_fp": card.vpd_circuit.nullspace_energy_ratio_fp,
                    "orthogonality_error_fp": card.phase0_registration_ref.calibration_gate.orthogonality_error_fp,
                    "active_dark_memory_max_logit_shift": dark_shift,
                    "proof_path": proof_path,
                    "card_path": card_path
                })
            );
            Ok(())
        }
        "verify-proof" => {
            let mut proof_path: Option<PathBuf> = None;
            let mut card_path: Option<PathBuf> = None;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--proof" => proof_path = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--card" => card_path = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }
            let proof_raw = fs::read(proof_path.unwrap_or_else(|| usage()))?;
            let card_raw = fs::read_to_string(card_path.unwrap_or_else(|| usage()))?;
            let bundle: ZkmProofBundle = postcard::from_bytes(&proof_raw).map_err(|e| {
                PkntError::Bw0Divergence {
                    tap_id: "proof.decode".into(),
                    layer_idx: 0,
                    recurrence_step: 0,
                    reason: format!("invalid ZkmProofBundle encoding: {e}"),
                }
            })?;
            let card: ZkmClaimCard = serde_json::from_str(&card_raw)?;

            let tv = Instant::now();
            verify_m0_zkm_bundle(&bundle, &card)?;
            let verify_ms = tv.elapsed().as_millis();

            println!(
                "{}",
                serde_json::json!({
                    "status": "ZKM_PROOF_VERIFIED",
                    "claim_tier": card.claim_tier,
                    "verify_ms": verify_ms,
                    "trace_checkpoint_root": card.trace_checkpoint_root,
                    "proof_blob_hash": card.proof_blob_hash
                })
            );
            Ok(())
        }
        "diff-traces" => {
            let mut lhs: Option<PathBuf> = None;
            let mut rhs: Option<PathBuf> = None;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--lhs" => lhs = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--rhs" => rhs = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }
            verify_bw0_trace_pair(
                lhs.unwrap_or_else(|| usage()).as_path(),
                rhs.unwrap_or_else(|| usage()).as_path(),
            )?;
            println!(r#"{{"status":"BW0_RUST_DIFF_ZERO"}}"#);
            Ok(())
        }
        "verify-card" => {
            let mut card_path: Option<PathBuf> = None;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--card" => card_path = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }
            let raw = fs::read_to_string(card_path.unwrap_or_else(|| usage()))?;
            let card: ZkmClaimCard = serde_json::from_str(&raw)?;
            card.validate_policy_gates()?;
            println!(r#"{{"status":"ZKM_CC_POLICY_PASS"}}"#);
            Ok(())
        }
        "bw0-tracefixer" => {
            let mut fixture_dir: Option<PathBuf> = None;
            let mut pgd_row: usize = 0;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--fixture-dir" => fixture_dir = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--pgd-row" => {
                        pgd_row = next_arg(&mut args, &arg).parse::<usize>().map_err(|e| {
                            PkntError::InvalidFixture(format!("bad --pgd-row: {e}"))
                        })?;
                    }
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }
            let fixture = TraceFixerRefusalFixture::load(fixture_dir.unwrap_or_else(|| usage()).as_path())?;
            let summary = compute_tracefixer_bw0_witness(&fixture, pgd_row)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }
        "prove-tracefixer-refusal" => {
            let mut fixture_dir: Option<PathBuf> = None;
            let mut out_dir: Option<PathBuf> = None;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--fixture-dir" => fixture_dir = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--out-dir" => out_dir = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }
            let fixture_dir = fixture_dir.unwrap_or_else(|| usage());
            let out_dir = out_dir.unwrap_or_else(|| usage());
            fs::create_dir_all(&out_dir)?;

            let params = WhirParams::johnson_100bit_large();
            let fixture = TraceFixerRefusalFixture::load(&fixture_dir)?;
            let tp = Instant::now();
            let (bundle, card) = prove_tracefixer_refusal(&fixture, &params)?;
            let prove_ms = tp.elapsed().as_millis();

            let tv = Instant::now();
            verify_tracefixer_refusal(&bundle, &card)?;
            let verify_ms = tv.elapsed().as_millis();

            let proof_bytes = postcard::to_allocvec(&bundle)
                .map_err(|e| PkntError::InvalidFixture(format!("postcard encode error: {e}")))?;
            let proof_path = out_dir.join("tracefixer_refusal_proof.bin");
            let card_path = out_dir.join("tracefixer_refusal_claim_card.json");
            fs::write(&proof_path, &proof_bytes)?;
            fs::write(&card_path, format!("{}\n", serde_json::to_string_pretty(&card)?))?;

            println!(
                "{}",
                serde_json::json!({
                    "status": "TRACEFIXER_REFUSAL_ZKM_PROVED_AND_VERIFIED",
                    "model_id": card.model_id,
                    "hook_layer": card.hook_layer,
                    "n_trajectories_verified": card.n_trajectories_verified,
                    "universal_negative_answer_proven": card.universal_negative_answer_proven,
                    "min_margin_acc": card.min_margin_acc,
                    "max_margin_acc": card.max_margin_acc,
                    "forced_s_delta_zero": card.forced_s_delta_zero,
                    "pgd_row_idx": card.pgd_row_idx,
                    "prove_ms": prove_ms,
                    "verify_ms": verify_ms,
                    "proof_bytes": proof_bytes.len(),
                    "proof_bundle_blake3": card.proof_bundle_blake3,
                    "static_whir_root": card.static_whir_root,
                    "dynamic_whir_root": card.dynamic_whir_root
                })
            );
            Ok(())
        }
        "verify-tracefixer-refusal" => {
            let mut proof_path: Option<PathBuf> = None;
            let mut card_path: Option<PathBuf> = None;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--proof" => proof_path = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--card" => card_path = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }
            let proof_bytes = fs::read(proof_path.unwrap_or_else(|| usage()))?;
            let card_raw = fs::read_to_string(card_path.unwrap_or_else(|| usage()))?;
            let bundle: TraceFixerRefusalProofBundle =
                postcard::from_bytes(&proof_bytes).map_err(|e| PkntError::Bw0Divergence {
                    tap_id: "verify-tracefixer-refusal.decode".into(),
                    layer_idx: 0,
                    recurrence_step: 0,
                    reason: format!("invalid TraceFixerRefusalProofBundle encoding: {e}"),
                })?;
            let card: TraceFixerRefusalClaimCard = serde_json::from_str(&card_raw)?;

            let tv = Instant::now();
            verify_tracefixer_refusal(&bundle, &card)?;
            let verify_ms = tv.elapsed().as_millis();

            println!(
                "{}",
                serde_json::json!({
                    "status": "TRACEFIXER_REFUSAL_ZKM_VERIFIED",
                    "model_id": card.model_id,
                    "hook_layer": card.hook_layer,
                    "n_trajectories_verified": card.n_trajectories_verified,
                    "universal_negative_answer_proven": card.universal_negative_answer_proven,
                    "verify_ms": verify_ms,
                    "proof_bundle_blake3": card.proof_bundle_blake3,
                    "static_whir_root": card.static_whir_root,
                    "dynamic_whir_root": card.dynamic_whir_root
                })
            );
            Ok(())
        }
        "prove-loop-bpd" | "verify-loop-bpd" => {
            use pknt_circuit::loop_bpd::{prove, verify, Statement};
            let mut statement = None;
            let mut context = None;
            let mut trace = None;
            let mut proof = None;
            while let Some(arg) = args.next() {
                let path = PathBuf::from(args.next().unwrap_or_else(|| usage()));
                match arg.as_str() {
                    "--statement" => statement = Some(path),
                    "--context" => context = Some(path),
                    "--trace" if subcmd == "prove-loop-bpd" => trace = Some(path),
                    "--proof" => proof = Some(path),
                    _ => usage(),
                }
            }
            let mut public: Statement = serde_json::from_slice(
                &fs::read(statement.unwrap_or_else(|| usage()))?)?;
            let evidence = context.map(fs::read).transpose()?;
            if let Some(bytes) = evidence.as_deref() {
                public.bind_context(bytes);
            }
            let path = proof.unwrap_or_else(|| usage());
            let bytes = if subcmd == "prove-loop-bpd" {
                let states: Vec<Vec<[i8; 4]>> = serde_json::from_slice(
                    &fs::read(trace.unwrap_or_else(|| usage()))?)?;
                let bytes = postcard::to_allocvec(&prove(&public, &states)?)
                    .map_err(|e| PkntError::InvalidFixture(e.to_string()))?;
                fs::write(path, &bytes)?;
                bytes
            } else {
                fs::read(path)?
            };
            let (bundle, rest) = postcard::take_from_bytes(&bytes)
                .map_err(|e| PkntError::InvalidFixture(e.to_string()))?;
            if !rest.is_empty() {
                return Err(PkntError::InvalidFixture("trailing proof bytes".into()));
            }
            verify(&public, &bundle)?;
            let last = &public.margins[2];
            let losses: Vec<_> = last.chunks_exact(16).map(|arm| {
                arm.iter().zip(last).filter(|(a, b)| i16::from(**a) * i16::from(**b) <= 0).count()
            }).collect();
            let mut result = serde_json::json!({
                "status": "PUBLIC_LOOP_BPD_VERIFIED", "visits": 3, "inputs": 16,
                "arms": ["clean", "target", "sham", "persistent"],
                "final_strict_sign_losses": losses,
                "first_write_coefficients_target_sham": public.first_write_coefficients(),
                "proof_bytes": bytes.len(), "proof_blake3": pknt_ir::blake3_hex(&bytes),
            });
            if let Some(bytes) = evidence {
                result["context_blake3"] = serde_json::json!(pknt_ir::blake3_hex(&bytes));
            }
            println!("{result}");
            Ok(())
        }
        "bw0-bitagent" => {
            let mut fixture_dir: Option<PathBuf> = None;
            let mut pgd_row: usize = 0;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--fixture-dir" => fixture_dir = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--pgd-row" => {
                        pgd_row = next_arg(&mut args, &arg).parse::<usize>().map_err(|e| {
                            PkntError::InvalidFixture(format!("bad --pgd-row: {e}"))
                        })?;
                    }
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }
            let fixture = BitAgentFlowFixture::load(fixture_dir.unwrap_or_else(|| usage()).as_path())?;
            let summary = compute_bitagent_bw0_witness(&fixture, pgd_row)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }
        "prove-bitagent-flow" => {
            let mut fixture_dir: Option<PathBuf> = None;
            let mut out_dir: Option<PathBuf> = None;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--fixture-dir" => fixture_dir = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--out-dir" => out_dir = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }
            let fixture_dir = fixture_dir.unwrap_or_else(|| usage());
            let out_dir = out_dir.unwrap_or_else(|| usage());
            fs::create_dir_all(&out_dir)?;

            let params = WhirParams::johnson_100bit_large();
            let fixture = BitAgentFlowFixture::load(&fixture_dir)?;
            let tp = Instant::now();
            let (bundle, card) = prove_bitagent_flow(&fixture, &params)?;
            let prove_ms = tp.elapsed().as_millis();

            let tv = Instant::now();
            verify_bitagent_flow(&bundle, &card)?;
            let verify_ms = tv.elapsed().as_millis();

            let proof_bytes = postcard::to_allocvec(&bundle)
                .map_err(|e| PkntError::InvalidFixture(format!("postcard encode error: {e}")))?;
            let proof_path = out_dir.join("bitagent_flow_proof.bin");
            let card_path = out_dir.join("bitagent_flow_claim_card.json");
            fs::write(&proof_path, &proof_bytes)?;
            fs::write(&card_path, format!("{}\n", serde_json::to_string_pretty(&card)?))?;

            println!(
                "{}",
                serde_json::json!({
                    "status": "BITAGENT_FLOW_ZKM_PROVED_AND_VERIFIED",
                    "schema_version": card.schema_version,
                    "flow_name": card.flow_name,
                    "hook_layer": card.hook_layer,
                    "n_trajectories_verified": card.n_trajectories_verified,
                    "allow_count": card.allow_count,
                    "deny_count": card.deny_count,
                    "universal_signed_verdict_agreement_proven": card.universal_signed_verdict_agreement_proven,
                    "min_allow_margin_acc": card.min_allow_margin_acc,
                    "max_deny_margin_acc": card.max_deny_margin_acc,
                    "forced_s_delta_zero": card.forced_s_delta_zero,
                    "pgd_row_idx": card.pgd_row_idx,
                    "pgd_bank_merkle_root": card.pgd_bank_merkle_root,
                    "norm_shift_s": card.norm_shift_s,
                    "prove_ms": prove_ms,
                    "verify_ms": verify_ms,
                    "proof_bytes": proof_bytes.len(),
                    "proof_bundle_blake3": card.proof_bundle_blake3,
                    "static_whir_root": card.static_whir_root,
                    "dynamic_whir_root": card.dynamic_whir_root
                })
            );
            Ok(())
        }
        "verify-bitagent-flow" => {
            let mut proof_path: Option<PathBuf> = None;
            let mut card_path: Option<PathBuf> = None;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--proof" => proof_path = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--card" => card_path = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }
            let proof_bytes = fs::read(proof_path.unwrap_or_else(|| usage()))?;
            let card_raw = fs::read_to_string(card_path.unwrap_or_else(|| usage()))?;
            let card: BitAgentFlowClaimCard = serde_json::from_str(&card_raw)?;

            let tv = Instant::now();
            pknt_circuit::bitagent_zk::verify_bitagent_bytes(&proof_bytes, &card)?;
            let verify_ms = tv.elapsed().as_millis();

            println!(
                "{}",
                serde_json::json!({
                    "status": "BITAGENT_FLOW_ZKM_VERIFIED",
                    "schema_version": card.schema_version,
                    "flow_name": card.flow_name,
                    "n_trajectories_verified": card.n_trajectories_verified,
                    "allow_count": card.allow_count,
                    "deny_count": card.deny_count,
                    "universal_signed_verdict_agreement_proven": card.universal_signed_verdict_agreement_proven,
                    "static_whir_root": card.static_whir_root,
                    "pgd_bank_merkle_root": card.pgd_bank_merkle_root,
                    "norm_shift_s": card.norm_shift_s,
                    "verify_ms": verify_ms,
                    "proof_bundle_blake3": card.proof_bundle_blake3
                })
            );
            Ok(())
        }
        "verify-bitagent-suite" => {
            let mut suite_dir: Option<PathBuf> = None;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--suite-dir" => suite_dir = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }
            let suite_dir = suite_dir.unwrap_or_else(|| usage());
            let manifest_raw = fs::read_to_string(suite_dir.join("suite_manifest.json"))?;
            let manifest_json: serde_json::Value = serde_json::from_str(&manifest_raw)?;
            let entries = manifest_json["proofs"]
                .as_array()
                .ok_or_else(|| PkntError::InvalidFixture("suite_manifest.json missing `proofs` array".into()))?;
            if entries.is_empty() {
                return Err(PkntError::InvalidFixture("suite_manifest.json has zero proofs".into()));
            }

            let version = match manifest_json["schema_version"].as_str() {
                Some("pknt-bitagent-zk-suite-v0.2") => "0.2",
                Some("pknt-bitagent-zk-suite-v0.2.1") => "0.2.1",
                _ => return Err(PkntError::InvalidFixture("unsupported suite schema".into())),
            };
            if manifest_json["num_proofs"].as_u64() != Some(entries.len() as u64) {
                return Err(PkntError::InvalidFixture("incorrect suite length".into()));
            }
            let mut names = std::collections::BTreeSet::new();
            let t_all = Instant::now();
            let mut results = Vec::new();
            let mut static_whir_roots = std::collections::BTreeSet::<String>::new();
            let mut pgd_bank_merkle_roots = std::collections::BTreeSet::<String>::new();
            // Independent proof transcripts can be checked concurrently. Bound the
            // number of resident verifiers and fold results in manifest order.
            let workers = std::thread::available_parallelism().map_or(1, usize::from).min(4);
            let verify_entry = |entry: &serde_json::Value| -> Result<_, PkntError> {
                let field = |key: &str| entry[key].as_str()
                    .ok_or_else(|| PkntError::InvalidFixture(format!("missing {key}")));
                let proof_bytes = fs::read(suite_dir.join(field("proof_file")?))?;
                let card: BitAgentFlowClaimCard = serde_json::from_slice(
                    &fs::read(suite_dir.join(field("card_file")?))?)?;
                if card.flow_name != field("flow_name")?
                    || card.schema_version != format!("pknt-bitagent-flow-card-v{version}") {
                    return Err(PkntError::InvalidFixture("flow identity or schema mismatch".into()));
                }
                let tv = Instant::now();
                pknt_circuit::bitagent_zk::verify_bitagent_bytes(&proof_bytes, &card)?;
                Ok((card, proof_bytes.len(), tv.elapsed().as_millis()))
            };
            for chunk in entries.chunks(workers) {
                let checked = std::thread::scope(|scope| {
                    let handles: Vec<_> = chunk.iter()
                        .map(|entry| scope.spawn(|| verify_entry(entry))).collect();
                    handles.into_iter().map(|h| h.join().unwrap_or_else(|_| {
                        Err(PkntError::InvalidFixture("flow verification failed".into()))
                    })).collect::<Vec<_>>()
                });
                for result in checked {
                    let (card, proof_bytes, verify_ms) = result?;
                    if !names.insert(card.flow_name.clone()) {
                        return Err(PkntError::InvalidFixture("duplicate flow name".into()));
                    }
                    static_whir_roots.insert(card.static_whir_root.clone());
                    pgd_bank_merkle_roots.insert(card.pgd_bank_merkle_root.clone());
                    results.push(serde_json::json!({
                        "flow_name": card.flow_name,
                        "n_trajectories": card.n_trajectories_verified,
                        "allow_count": card.allow_count,
                        "deny_count": card.deny_count,
                        "verify_ms": verify_ms,
                        "proof_bytes": proof_bytes,
                        "static_whir_root": card.static_whir_root,
                        "pgd_bank_merkle_root": card.pgd_bank_merkle_root,
                        "proof_bundle_blake3": card.proof_bundle_blake3
                    }));
                }
            }
            if static_whir_roots.len() != 1 {
                return Err(PkntError::Bw0Divergence {
                    tap_id: "verify-bitagent-suite.static_whir_root".into(),
                    layer_idx: 0,
                    recurrence_step: 0,
                    reason: format!(
                        "cross-flow model identity violated: expected 1 unique static_whir_root, got {}",
                        static_whir_roots.len()
                    ),
                });
            }
            if pgd_bank_merkle_roots.len() != 1 {
                return Err(PkntError::Bw0Divergence {
                    tap_id: "verify-bitagent-suite.pgd_bank_merkle_root".into(),
                    layer_idx: 0,
                    recurrence_step: 0,
                    reason: format!(
                        "cross-flow PGD bank identity violated: expected 1 unique pgd_bank_merkle_root, got {}",
                        pgd_bank_merkle_roots.len()
                    ),
                });
            }
            let shared_static_root = static_whir_roots.iter().next().cloned().unwrap_or_default();
            let shared_pgd_root = pgd_bank_merkle_roots.iter().next().cloned().unwrap_or_default();
            println!(
                "{}",
                serde_json::json!({
                    "status": "BITAGENT_SUITE_ALL_VERIFIED",
                    "num_proofs_verified": results.len(),
                    "unique_static_whir_roots": static_whir_roots.len(),
                    "unique_pgd_bank_merkle_roots": pgd_bank_merkle_roots.len(),
                    "shared_static_whir_root": shared_static_root,
                    "shared_pgd_bank_merkle_root": shared_pgd_root,
                    "total_verify_ms": t_all.elapsed().as_millis(),
                    "flows": results
                })
            );
            Ok(())
        }
        "prove-workflow-receipt" => {
            let mut input_path: Option<PathBuf> = None;
            let mut out_dir: Option<PathBuf> = None;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--input" => input_path = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--out-dir" => out_dir = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }
            let input_raw = fs::read_to_string(input_path.unwrap_or_else(|| usage()))?;
            let out_dir = out_dir.unwrap_or_else(|| usage());
            let witness: WorkflowZkWitnessInput = serde_json::from_str(&input_raw)?;

            let t0 = Instant::now();
            let (bundle, receipt) = prove_workflow_receipt(&witness)?;
            let prove_ms = t0.elapsed().as_millis();

            fs::create_dir_all(&out_dir)?;
            let proof_bytes = postcard::to_allocvec(&bundle)
                .map_err(|e| PkntError::InvalidFixture(format!("workflow proof encode failed: {e}")))?;
            let proof_path = out_dir.join("workflow_zk_proof.bin");
            let card_path = out_dir.join("workflow_zk_receipt.json");
            fs::write(&proof_path, &proof_bytes)?;
            fs::write(&card_path, serde_json::to_string_pretty(&receipt)? + "\n")?;

            let tv = Instant::now();
            verify_workflow_receipt(&bundle, &receipt)?;
            let verify_ms = tv.elapsed().as_millis();

            println!(
                "{}",
                serde_json::json!({
                    "status": "WORKFLOW_ZK_RECEIPT_PROVED_AND_VERIFIED",
                    "policy_id": receipt.policy_id,
                    "policy_sha256": receipt.policy_sha256,
                    "trace_id": receipt.trace_id,
                    "active_steps": receipt.active_steps,
                    "doc_commitment": receipt.doc_commitment,
                    "dest_commitment": receipt.dest_commitment,
                    "trace_whir_root": receipt.trace_whir_root,
                    "proof_bundle_blake3": receipt.proof_bundle_blake3,
                    "proof_bytes": proof_bytes.len(),
                    "prove_ms": prove_ms,
                    "verify_ms": verify_ms,
                    "document_contents_disclosed": receipt.document_contents_disclosed,
                    "log_completeness_proven": receipt.log_completeness_proven,
                    "proof_path": proof_path,
                    "card_path": card_path
                })
            );
            Ok(())
        }
        "verify-workflow-receipt" => {
            let mut proof_path: Option<PathBuf> = None;
            let mut card_path: Option<PathBuf> = None;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--proof" => proof_path = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    "--card" => card_path = Some(PathBuf::from(next_arg(&mut args, &arg))),
                    other => {
                        eprintln!("Unknown flag: {other}");
                        usage();
                    }
                }
            }
            let proof_bytes = fs::read(proof_path.unwrap_or_else(|| usage()))?;
            let card_raw = fs::read_to_string(card_path.unwrap_or_else(|| usage()))?;
            let bundle: WorkflowZkProofBundle =
                postcard::from_bytes(&proof_bytes).map_err(|e| PkntError::Bw0Divergence {
                    tap_id: "verify-workflow-receipt.decode".into(),
                    layer_idx: 0,
                    recurrence_step: 0,
                    reason: format!("invalid WorkflowZkProofBundle encoding: {e}"),
                })?;
            let receipt: WorkflowZkReceipt = serde_json::from_str(&card_raw)?;

            let tv = Instant::now();
            verify_workflow_receipt(&bundle, &receipt)?;
            let verify_ms = tv.elapsed().as_millis();

            println!(
                "{}",
                serde_json::json!({
                    "status": "WORKFLOW_ZK_RECEIPT_VERIFIED",
                    "policy_id": receipt.policy_id,
                    "policy_sha256": receipt.policy_sha256,
                    "trace_id": receipt.trace_id,
                    "active_steps": receipt.active_steps,
                    "doc_commitment": receipt.doc_commitment,
                    "dest_commitment": receipt.dest_commitment,
                    "trace_whir_root": receipt.trace_whir_root,
                    "proof_bundle_blake3": receipt.proof_bundle_blake3,
                    "verify_ms": verify_ms,
                    "document_contents_disclosed": receipt.document_contents_disclosed,
                    "log_completeness_proven": receipt.log_completeness_proven
                })
            );
            Ok(())
        }
        "stream-1b-budget" => {
            let budget = canonical_1b_dense_budget()?;
            println!("{}", serde_json::to_string_pretty(&budget)?);
            if !budget.fits_within_vram_budget {
                return Err(PkntError::InvalidFixture(
                    "1B dense streaming plan exceeded 16 GiB VRAM limit".into(),
                ));
            }
            Ok(())
        }
        _ => usage(),
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("pknt-cli error: {err}");
        process::exit(1);
    }
}
