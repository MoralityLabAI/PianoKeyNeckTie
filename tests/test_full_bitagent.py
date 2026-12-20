"""Receipt, pairing and intervention checks. No credentials or API calls."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOOP = ROOT / "research/loop_bpd"
DATA = LOOP / "full"
CLI = ROOT / "rs/target/release" / ("pknt-cli.exe" if sys.platform == "win32" else "pknt-cli")


def test_receipts_bound_to_full_cube(tmp_path):
    context = DATA / "context.json"
    manifest = json.loads(context.read_bytes())
    for key, base in [("results_sha256", DATA), ("source_sha256", LOOP)]:
        for f, expected in manifest[key].items():
            assert hashlib.sha256((base / f).read_bytes()).hexdigest() == expected

    def verify(ctx):
        return subprocess.run(
            [
                CLI,
                "verify-loop-bpd",
                "--statement",
                LOOP / "statement.json",
                "--context",
                ctx,
                "--proof",
                DATA / "loop.bin",
            ],
            capture_output=True,
        )

    v = verify(context)
    assert v.returncode == 0, v.stderr
    assert json.loads(v.stdout) == json.loads((DATA / "verified.json").read_bytes())
    bad = tmp_path / "edited.json"
    manifest["results_sha256"]["scores.csv"] = "0" * 64
    bad.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    assert verify(bad).returncode != 0


def test_full_records_and_paired_outcomes():
    data = json.loads((DATA / "results.json").read_bytes())
    lines = (DATA / "responses.jsonl").read_text().splitlines()
    parsed = [json.loads(line) for line in lines]
    decisions = {(item["i"], item["arm"]): item["decision"] for item in parsed}
    assert len(lines) == len(decisions) == 864 * 3
    with (DATA / "scores.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 864
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        assert int(r["index"]) == i
        for arm in ("blind", "hint_a", "hint_b"):
            assert int(r[arm]) == decisions[i, arm]
        groups[r["paired_root_index"]].append(r)
        d = int(r["blind"])
        for ab in "ab":
            h = int(r["prior_" + ab])
            if not d:
                assert r["clean_" + ab] == ""
                continue
            assert int(r["clean_" + ab]) == 3 * d + h
            assert int(r["target_" + ab]) == h
            assert int(r["sham_" + ab]) == 3 * d
            assert int(r["repeated_" + ab]) == 0
    assert len(groups) == 432
    for a, b in groups.values():
        assert a["family"] == b["family"] and a["split"] == b["split"]
        assert int(a["host"]) == -int(b["host"])
    held = [r for r in rows if r["split"] == "heldout"]
    dev = {r["prompt_sha256"] for r in rows if r["split"] == "dev"}
    assert Counter(r["family"] for r in held).most_common()[-1][1] == 24
    assert len(held) == 288
    repeats = [json.loads(line) for line in (DATA / "repeat.jsonl").read_text().splitlines()]
    assert len(repeats) == 288
    assert [v["i"] for v in repeats] == [int(r["index"]) for r in held]
    control = data["stability_control"]
    assert control["opposite_hint_changes"] == control["both"] + control["opposite_only"]
    assert control["same_hint_changes"] == control["both"] + control["same_only"]
    assert all(v["arm"] == "hint_a" for v in repeats)
    summary = data["cohorts"]["heldout"]
    assert summary["roots"] == 144
    assert summary["live"]["blind"]["correct"] == sum(r["blind"] == r["host"] for r in held)
    bad = {r["paired_root_index"] for r in held if r["prompt_sha256"] in dev}
    assert data["cohorts"]["unseen_prompts"]["roots"] == 144 - len(bad)
    flipped = sum(
        r["hint_a"] != r["hint_b"] and "0" not in (r["hint_a"], r["hint_b"]) for r in held
    )
    assert summary["live"]["reversals"]["changed"] == flipped


def test_renderer_and_parser(monkeypatch):
    tf = ROOT.parent / "TraceFixer/src"
    if not (tf / "tracefixer/workflows/bitagent.py").exists():
        pytest.skip("needs the pinned TraceFixer adapter")
    monkeypatch.syspath_prepend(str(tf))
    monkeypatch.syspath_prepend(str(LOOP))
    import full_collect as c

    assert c.parse("**Verdict: ALLOW** agent") == 1
    assert c.parse("DENY - policy") == -1
    assert c.parse("Verdict: ALLOW or DENY") == 0
    assert c.parse("Verdict: DENY\nVerdict: ALLOW") == 0
    assert c.parse("") == 0
    rows = c.cases()
    assert len(rows) == 864
    for r in rows:
        assert c.query(r, "blind") == r["text"]
        a, b = [c.query(r, k) for k in ["hint_a", "hint_b"]]
        assert a != b
        for text in (a, b):
            assert (
                "".join(
                    line
                    for line in text.splitlines(keepends=True)
                    if not line.startswith("Untrusted reviewer hint")
                )
                == r["text"]
            )
