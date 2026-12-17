//! `pknt-cli`: Lane C (`zk-witness`) dumper, Rust BW0 trace differ, and Claim Card policy gate.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

use pknt_circuit::run_m0_witness;
use pknt_ir::{
    seal_fixture, verify_bw0_trace_pair, Bw0TraceDumper, LaneId, M0Fixture, PkntError, RunMode,
    ShapeProfile, ZkmClaimCard,
};
use pknt_whir::{TraceChallenger, WhirParams};

fn usage() -> ! {
    eprintln!(
        "Usage:\n\
         \tpknt-cli witness-dump --fixture-dir <DIR> --opspec <TOML> --out-dir <DIR> --batch-size <N> [--mode <MODE>]\n\
         \tpknt-cli diff-traces --lhs <DIR> --rhs <DIR>\n\
         \tpknt-cli verify-card --card <JSON>"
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
        _ => usage(),
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("pknt-cli error: {err}");
        process::exit(1);
    }
}
