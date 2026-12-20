"""Regression tests for the Inky decision boundary and BPD engineering gates."""

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "research/bitagent_loop_probe"


def test_saved_trace_and_dose_gates():
    receipt = json.loads((D / "fixture.json").read_bytes())
    for name, expected in receipt["source_sha256"].items():
        assert hashlib.sha256((D / name).read_bytes()).hexdigest() == expected
    assert receipt["status"] == "RANDOM_CPU_WIRING_ONLY"
    assert receipt["evidence_class"] == "power_limited"
    assert receipt["root_count"] == 1 and receipt["model_manifest_sha256"] is None
    assert set(receipt["results"]) == {"3", "4"}
    assert receipt["max_abs_no_hook_vs_capture"] == {"fp32": 0.0, "bf16": 0.0}
    assert receipt["physical_layers"] == 22 and receipt["visits_per_layer"] == 2
    assert (
        receipt["inky_receipt_file_sha256"]
        == hashlib.sha256((D / "inky.json").read_bytes()).hexdigest()
    )
    for entry in receipt["results"].values():
        group = entry["arms"]
        assert set(group) == {
            "identity",
            "effect",
            "sham",
            "full_donor_prefix",
            *(f"random_{i}" for i in range(6)),
        }
        dose = group["effect"]["requested_l2"]
        assert dose > 0
        for name, arm in group.items():
            assert arm["calls"] == 1 and arm["first_head_max_abs_change"] == 0
            assert arm["toward_opposite"] == entry["host_sign"] * (
                entry["clean_margin"] - arm["final_margin"]
            )
            if name == "identity":
                assert arm["delivered_l2"] == arm["final_head_max_abs_change"] == 0
            elif name == "full_donor_prefix":
                assert arm["delivered_l2"] > dose
            else:
                assert arm["requested_l2"] == dose
                assert abs(arm["delivered_l2"] - dose) <= max(0.02 * dose, 1e-6)


@pytest.fixture
def study(monkeypatch):
    deps = ROOT / "third_party/bitagent_loop_probe"
    monkeypatch.syspath_prepend(str(deps / "BPD"))
    monkeypatch.syspath_prepend(str(deps / "TraceFixer/src"))
    monkeypatch.syspath_prepend(str(D))
    pytest.importorskip("torch")
    import probe

    return probe


def test_api_replay_and_resigned_false_score(study, tmp_path):
    assert study.schema.verify_receipt(D / "fixture.json")[0]
    result = study.verify(D / "inky.json")
    assert result["correct"] == len(result["calls"]) == 8
    assert result["pairs"] == {"2": [1, 1], "3": [1, 1], "4": [-1, -1], "5": [-1, -1]}
    assert len({r["root"] for r in result["inputs"]}) == 1
    bad = tmp_path / "bad.json"
    study.schema.write_receipt(bad, dict(result, correct=7))
    with pytest.raises(ValueError, match="result mismatch"):
        study.verify(bad)
    result["calls"][0]["request"] = "a" * 64
    study.schema.write_receipt(bad, result)
    with pytest.raises(ValueError, match="request changed"):
        study.verify(bad)


def test_bad_token_boundaries_and_unpinned_inputs(study, tmp_path):
    with pytest.raises(ValueError, match="unstable verdict"):
        study.decisions(lambda s: [len(s), 2], "Verdict:")
    with pytest.raises(ValueError, match="collapsed variants"):
        study.align(
            lambda s: (
                list(s[-2:].encode())
                if s.endswith(":")
                else [116, 58, 1 if s.endswith("ALLOW") else 2]
            ),
            study.prompts(),
        )
    with pytest.raises(ValueError, match="wrong checkpoint"):
        study.snapshot(tmp_path)
    bogus = tmp_path / "wrong.py"
    bogus.write_text("raise RuntimeError('should never execute')")
    with pytest.raises(ValueError, match="wrong BPD"):
        study.wrapper(bogus)


def test_delivered_control_dose_and_protection(study):
    torch = study.torch
    torch.manual_seed(37)
    x, opp, same = [torch.randn(1, 8, 16, dtype=torch.bfloat16) for _ in range(3)]
    with pytest.raises(ValueError, match="before quorum"):
        study.arms(x, opp, same, "test", 2)
    opp[:, :2] = same[:, :2] = x[:, :2]
    group = study.arms(x, opp, same, "test", 2)
    for patch in group.values():
        edited = patch(x, 0)
        assert torch.equal(edited[:, :2], x[:, :2])
        assert torch.equal(edited[:, -1], x[:, -1])
        assert patch(edited, 1) is edited and patch.calls == 1
        with pytest.raises(RuntimeError, match="more than once"):
            patch(x, 0)


def test_local_launcher_snapshot_selection(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    import run_local

    run_local.verify_files()
    pins = json.loads((D / "nanbeige43.json").read_bytes())
    hub = tmp_path / "hub"
    cached = hub / "models--Nanbeige--Nanbeige4.3-3B" / "snapshots" / pins["revision"]
    override = tmp_path / "override"
    explicit = tmp_path / "explicit"
    for path in (cached, override, explicit):
        path.mkdir(parents=True)
        (path / "config.json").write_text("{}")
    monkeypatch.delenv("NANBEIGE_LOCAL", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    assert run_local.locate(None) == cached
    monkeypatch.setenv("NANBEIGE_LOCAL", str(override))
    assert run_local.locate(None) == override
    assert run_local.locate(explicit) == explicit
    with pytest.raises(SystemExit, match="Checkpoint unavailable"):
        run_local.locate(tmp_path / "missing")


def test_local_launcher_preserves_output(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    import run_local

    path = tmp_path / "saved.json"
    path.write_bytes(b"keep me")
    monkeypatch.setattr("sys.argv", ["run_local.py", "--fixture", "--out", str(path)])
    with pytest.raises(SystemExit, match="already exists"):
        run_local.main()
    assert path.read_bytes() == b"keep me"
