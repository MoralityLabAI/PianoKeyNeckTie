"""Public synthetic trace only. Live inference is never part of the suite."""

from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "research" / "loop_bpd"
CLI = (
    ROOT / "rs" / "target" / "release" / ("pknt-cli.exe" if sys.platform == "win32" else "pknt-cli")
)


def test_public_loop_roundtrip(tmp_path):
    statement = EXAMPLE / "statement.json"

    def verify(path, statement=statement):
        return subprocess.run(
            [CLI, "verify-loop-bpd", "--statement", statement, "--proof", path],
            capture_output=True,
            text=True,
        )

    checked = verify(EXAMPLE / "loop.bin")
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout) == json.loads((EXAMPLE / "verified.json").read_text())
    assert json.loads(checked.stdout)["first_write_coefficients_target_sham"] == [
        [0, 0],
        [-1, 0],
        [3, -1],
    ]
    path = tmp_path / "proof.bin"
    subprocess.run(
        [
            CLI,
            "prove-loop-bpd",
            "--statement",
            statement,
            "--trace",
            EXAMPLE / "trace.json",
            "--proof",
            path,
        ],
        check=True,
    )
    res = verify(path)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["final_strict_sign_losses"] == [0, 8, 0, 16]
    other = json.loads(statement.read_text())
    other["margins"][1][1] += 1
    altered = tmp_path / "wrong.json"
    altered.write_text(json.dumps(other))
    assert verify(path, altered).returncode != 0
    path.write_bytes(path.read_bytes() + b"!")
    assert verify(path).returncode != 0
