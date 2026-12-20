"""Run a tied BPD layer and export the public integer statement for PKNT."""

import hashlib
import itertools
import json
import platform
import random
from pathlib import Path

import torch
from mechinterp.bpd import AblationConfig, PassMaskSchedule, TiedComponentLinear
from mechinterp.bpd import components

from propose import PROMPT, digest

ROOT = Path(__file__).resolve().parent
INPUTS = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=4)))
ARMS = ("clean", "edited", "control", "persistent")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@torch.no_grad()
def rollout(dest, signs, candidate):
    t, s = candidate["target"], candidate["sham"]
    require(0 <= t < 4 and 0 <= s < 4 and t != s, "distinct component IDs required")
    w = torch.tensor(candidate["w"], dtype=torch.float32)
    require(w.shape == (4,) and w.abs().max() <= 3, "readout")
    layer = torch.nn.Linear(4, 4, bias=False)
    layer.weight.zero_()
    layer.weight[dest, range(4)] = torch.tensor(signs, dtype=torch.float32)
    module = TiedComponentLinear(
        layer,
        4,
        max_passes=3,
        init_svd=False,
        ablation=AblationConfig(mode="zero", sphere_rescale=False),
    )
    module.V.copy_(torch.eye(4))
    module.U.copy_(layer.weight.T)
    require(torch.equal(module.reconstructed_weight(), layer.weight), "factor closure")
    # [arm * input, visit, position, component]
    gates = torch.ones(64, 3, 1, 4)
    gates[16:32, 0, :, t] = 0
    gates[32:48, 0, :, s] = 0
    gates[48:, :, :, t] = 0
    module.mode = "component"
    module.schedule = PassMaskSchedule(gates, delta_mask=torch.zeros(64, 3, 1))
    x = INPUTS.repeat(4, 1).unsqueeze(1)
    reference = x.long()
    taps, margins = [], []
    for visit in range(3):
        x = module(x)
        # Independent scatter, without a matrix product or BPD call.
        expected = torch.zeros_like(reference)
        for c, j in enumerate(dest):
            expected[:, 0, j] = signs[c] * reference[:, 0, c]
        if visit == 0:
            expected[16:32, 0, dest[t]] = 0
            expected[32:48, 0, dest[s]] = 0
        expected[48:, 0, dest[t]] = 0
        require(torch.equal(x, expected.float()), "state mismatch")
        reference = expected
        y = (x @ w).view(4, 16)
        require(torch.equal(y, (expected @ w.long()).view(4, 16).float()), "margin mismatch")
        if visit == 0:
            for a in (1, 2):
                delta = x[16 * a : 16 * (a + 1)] - x[:16]
                require((delta.square().sum(-1) == 1).all(), "dose mismatch")
                require((x[16 * a : 16 * (a + 1)].square().sum(-1) == 3).all(), "radius mismatch")
                require(torch.equal(y[0], y[a]), "immediate visibility")
        taps.append(expected[:, 0].tolist())
        margins.append(y.long().flatten().tolist())
    require(module.calls == 3, "missing visit")
    return taps, margins


def pilot(selected):
    rows = []
    for seed in range(43000, 43064):
        rng = random.Random(seed)
        dest = rng.sample(range(4), 4)
        signs = rng.choices([-1, 1], k=4)
        visible = sorted(set(range(4)) - {dest[selected[k]] for k in ("target", "sham")})
        w = [0] * 4
        for j, v in zip(visible, rng.sample([1, 3], 2), strict=True):
            w[j] = v * rng.choice([-1, 1])
        _, m = rollout(dest, signs, dict(selected, w=w))
        clean, edited, control, _ = torch.tensor(m[-1]).view(4, 16)
        losses = [int((clean * arm <= 0).sum()) for arm in (edited, control)]
        rows.append(
            {
                "unit_id": str(seed),
                "paired_effect": f"{losses[0] - losses[1]}/16",
                "sham_effects": [f"{losses[1]}/16"],
            }
        )
    return dict(
        schema_version=1,
        experiment_id="pknt-rotation-index-transfer",
        independent_unit="generated signed permutation and reader seed",
        alpha="0.05",
        scientific_min_effect="0.25",
        target_effect="0.5",
        measurement_resolution="1/16",
        sham_quantile="0.95",
        sham_confidence="0.95",
        planned_comparisons=1,
        confirm_units_planned=64,
        pilot_from_development_only=True,
        heldout_sealed=False,
        units_independent=True,
        pilot=rows,
    )


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    receipt = json.loads((ROOT / "proposal.json").read_text())
    require(receipt["prompt_sha256"] == digest(PROMPT.encode()), "wrong prompt")
    proposal = receipt["candidate"]
    save("pilot.json", pilot(proposal))
    taps, margins = rollout([3, 0, 1, 2], [1] * 4, proposal)
    actual = {arm: [m[16 * i + 15] for m in margins] for i, arm in enumerate(ARMS)}
    for arm in ARMS[:3]:
        require(actual[arm] == proposal[arm], "Inkling prediction mismatch")
    require(
        actual["edited"][-1] < 0 < min(actual["control"][-1], actual["clean"][-1]),
        "no delayed separation",
    )
    final = torch.tensor(margins[-1]).view(4, 16)
    summary = {
        "schema": "pknt-loop-bpd-public-v1",
        "target": proposal["target"],
        "sham": proposal["sham"],
        "w": proposal["w"],
        "margins": margins,
    }
    save("statement.json", summary)
    save("trace.json", taps)
    result = {
        "all_ones": actual,
        "arms": ARMS,
        "state_diff_max": 0,
        "margin_diff_max": 0,
        "final_losses": [int((row * final[0] <= 0).sum()) for row in final],
        "state_scalars": 768,
        "margin_scalars": 192,
        "n_trained_models": 0,
        "cpu_torch": torch.__version__,
        "python": platform.python_version(),
        "bpd_components_sha256": hashlib.sha256(Path(components.__file__).read_bytes()).hexdigest(),
        "sha256": {
            n: digest((ROOT / n).read_bytes())
            for n in (
                "statement.json",
                "trace.json",
                "pilot.json",
                "proposal.json",
                "PROTOCOL.md",
                "replay.py",
            )
        },
    }
    save("replay.json", result)
    print(json.dumps(result))
