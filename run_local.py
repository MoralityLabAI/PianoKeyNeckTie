"""Run the two-pass BitAgent development probe offline from this checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROBE = ROOT / "research/bitagent_loop_probe"
DEPS = ROOT / "third_party/bitagent_loop_probe"


def verify_files():
    for line in (DEPS / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        path = DEPS / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Dependency check failed for {name}. Check the pinned source files.")
    receipt = json.loads((PROBE / "fixture.json").read_bytes())
    for name, expected in receipt["source_sha256"].items():
        if hashlib.sha256((PROBE / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{name} differs from the tested probe.")


def locate(explicit):
    if explicit or os.environ.get("NANBEIGE_LOCAL"):
        path = Path(explicit or os.environ["NANBEIGE_LOCAL"]).expanduser().resolve()
    else:
        default = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
        home = Path(os.environ.get("HF_HOME", default)).expanduser()
        hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub")).expanduser()
        pins = json.loads((PROBE / "nanbeige43.json").read_bytes())
        model_dir = "models--" + pins["repo_id"].replace("/", "--")
        path = hub / model_dir / "snapshots" / pins["revision"]
    if not (path / "config.json").is_file():
        raise SystemExit(
            "Checkpoint unavailable. Use --snapshot with the local pinned Nanbeige4.3-3B directory."
        )
    return path.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--snapshot", type=Path, help="local Nanbeige4.3-3B base snapshot")
    mode.add_argument("--fixture", action="store_true", help="use random test weights on CPU")
    parser.add_argument("--out", type=Path, help="new receipt filename")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else ROOT / ("cpu.json" if args.fixture else "gpu.json")
    if out.exists():
        raise SystemExit(f"{out.name} already exists. Use --out to keep both receipts.")
    verify_files()
    flags = ["--fixture"] if args.fixture else ["--snapshot", str(locate(args.snapshot))]
    env = os.environ.copy()
    env.pop("TINKER_API_KEY", None)
    env["PYTHONPATH"] = os.pathsep.join(map(str, (DEPS / "TraceFixer/src", DEPS / "BPD")))
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run([sys.executable, str(PROBE / "quorum.py")], cwd=ROOT, env=env, check=True)
    subprocess.run(
        [
            sys.executable,
            str(PROBE / "probe.py"),
            *flags,
            "--wrapper",
            str(DEPS / "BPD/nanbeige_deep_mod.py"),
            "--out",
            str(out),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
