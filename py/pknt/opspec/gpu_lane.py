"""Lane A (`gpu-bi-fp`): Batch-invariant fixed-point PyTorch execution lane for BW0."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

from pknt.bw0.harness import seal_fixture
from pknt.opspec.m0_block import emit_bw0_trace, load_m0_fixture, run_m0_forward_exact


def _batch_invariant_context(enabled: bool, require_cuda_bi: bool):
    if not enabled:
        return nullcontext()
    try:
        from batch_invariant_ops import set_batch_invariant_mode  # type: ignore[import-not-found]
        return set_batch_invariant_mode(True)
    except ImportError:
        if require_cuda_bi:
            raise RuntimeError(
                "--require-batch-invariant-ops set, but `batch_invariant_ops` is not installed"
            )
        return nullcontext()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pknt.opspec.gpu_lane")
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--opspec", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--mode", default="PREFILL_PLUS_ABLATED_SUFFIX")
    parser.add_argument("--batch-invariant", action="store_true")
    parser.add_argument("--require-batch-invariant-ops", action="store_true")
    args = parser.parse_args(argv)

    fixture_digest, lut_digest = seal_fixture(args.fixture_dir, args.opspec)
    fixture = load_m0_fixture(args.fixture_dir)

    try:
        import torch  # noqa: F401
        use_torch = True
    except ImportError:
        use_torch = False

    with _batch_invariant_context(args.batch_invariant, args.require_batch_invariant_ops):
        checkpoints, transcript_digest, trace_root, _ = run_m0_forward_exact(
            fixture=fixture,
            fixture_digest=fixture_digest,
            batch_size=args.batch_size,
            mode=args.mode,
            use_torch_linear=use_torch,
        )

    emit_bw0_trace(
        out_dir=args.out_dir,
        lane_id="gpu-bi-fp",
        fixture_digest=fixture_digest,
        opspec_lut_digest=lut_digest,
        batch_size=args.batch_size,
        seq_len=int(fixture.meta["seq_len"]),
        hook_layer=int(fixture.meta["hook_layer"]),
        mode=args.mode,
        checkpoints=checkpoints,
        transcript_digest=transcript_digest,
        trace_checkpoint_root=trace_root,
    )


if __name__ == "__main__":
    main()
