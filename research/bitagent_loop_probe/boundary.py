"""Instrument BPD's unmodified two-loop wrapper, measuring what reaches the next pass."""

from dataclasses import dataclass
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from mechinterp.bpd.experiments.collatz_3050 import interventions as bpd
from quorum import require
from tracefixer.schema import sha256_file

BPD_SHA = "4eb6faacdf922c5e4458799b9cfbaa5f0a0339fd083cc15a23c61161c77f612f"


def norm(t):
    return torch.linalg.vector_norm(t.float()).item()


def difference(a, b):
    return (a.float() - b.float()).abs().max().item()


def head(model, state):
    device = model.base_model.lm_head.weight.device
    return model.base_model.lm_head(state[:, -1:, :].to(device)).float().cpu().flatten()


@dataclass
class Trace:
    first: torch.Tensor
    early_logits: torch.Tensor
    logits: torch.Tensor


def forward(model, ids, patch=None):
    """Each physical layer is visited twice. Check every visit and both norm boundaries."""
    layers = model.base_model.model.layers
    require(len(layers) == model.n_phys == 22 and model.num_loops == 2, "wrong schedule")
    require(len({id(layer) for layer in layers}) == 22, "aliased physical layers")
    require(not model.training and not model.skip_loop_final_norm, "wrong norm or train mode")
    require(
        not model.adapters
        and model.bridge is None
        and model.loop1_attn_gate is None
        and model.loop1_mlp_gate is None,
        "modified model",
    )
    visits, boundaries, hooks = [], [], []

    def pre(index):
        def visit(module, args):
            pos = len(visits)
            require(
                module is layers[index].input_layernorm
                and index == pos % 22
                and len(boundaries) == pos // 22
                and pos < 44,
                "unexpected layer order",
            )
            if pos == 22:
                require(torch.equal(args[0].cpu(), boundaries[0]), "replacement was not delivered")
            visits.append(index)

        return visit

    def capture(module, args, value):
        n = len(boundaries)
        require(n < 2 and len(visits) == 22 * (n + 1), "unexpected norm boundary")
        out = value if patch is None else patch(value, n)
        require(torch.equal(out[:, -1, :], value[:, -1, :]), "changed query")
        boundaries.append(out.detach().cpu().clone())
        return out

    def run():
        logits = model(ids, kv_cache=None, last_token_only=True)
        require(logits.shape == (1, 1, model.config.vocab_size), "incomplete vocabulary head")
        require(torch.isfinite(logits).all().item(), "nonfinite logits")
        return logits.float().cpu().flatten()

    plain = run() if patch is None else None
    try:
        for i, layer in enumerate(layers):
            hooks.append(layer.input_layernorm.register_forward_pre_hook(pre(i)))
        hooks.append(model.base_model.model.norm.register_forward_hook(capture))
        final = run()
    finally:
        for hook in hooks:
            hook.remove()
    require(visits == list(range(22)) * 2 and len(boundaries) == 2, "incomplete forward")
    require(torch.equal(head(model, boundaries[1]), final), "last-token readout mismatch")
    if plain is not None:
        require(torch.equal(plain, final), "no-hook parity failed")
    else:
        require(patch.calls == 1 and patch.measured_dose is not None, "lost edit")
    early = head(model, boundaries[0])
    require(torch.isfinite(early).all().item(), "nonfinite first head")
    return Trace(boundaries[0], early, final)


def arms(clean, opposite, same, case_id, digit):
    require(sha256_file(Path(bpd.__file__)) == BPD_SHA, "BPD intervention source drift")
    require(0 <= digit < clean.shape[1] - 1, "invalid changed token")
    for donor in (opposite, same):
        require(torch.equal(clean[:, :digit], donor[:, :digit]), "state changed before quorum")
    group = bpd.prepare_arms(clean, opposite, same, case_id=case_id, tolerance=0.02)
    # Replace the unprojected random arm with six seeded controls off both donor directions.
    group.pop("random")
    source = clean[:, :-1, :]
    dose = group["effect"].requested_dose
    basis = []

    def orthogonal(v):
        v = v.float().flatten()
        for q in basis:
            v = v - q * torch.dot(v, q)
        require(norm(v) > 1e-7, "degenerate direction")
        basis.append(v / norm(v))
        return basis[-1].view_as(source)

    for donor in (opposite, same):
        orthogonal(donor[:, :-1, :].float() - source.float())
    for i in range(6):
        name = f"random_{i}"
        gen = torch.Generator().manual_seed(bpd.case_seed(f"{case_id}/{name}"))
        noise = torch.randn(source.shape, generator=gen)
        noise[:, :digit, :] = 0
        direction = orthogonal(noise)
        candidate, actual, ok = bpd._matched_prefix(source, direction, dose, 0.02)
        group[name] = bpd.PrefixPatch(
            name, clean, candidate, dose, actual, ok, abs(actual - dose) / dose
        )
    for name, arm in group.items():
        require(
            torch.equal(source[:, :digit], arm.replacement_prefix[:, :digit]),
            f"{name} touches an earlier token",
        )
        require(arm.admission and math.isfinite(arm.physical_dose), f"{name} dose rejected")
        if name not in ("identity", "full_donor_prefix"):
            require(
                arm.physical_dose > 0 and abs(arm.physical_dose - dose) <= max(0.02 * dose, 1e-6),
                f"unequal dose for {name}",
            )
    return group


def margin(logits, decision_ids):
    return float(logits[decision_ids[0]] - logits[decision_ids[1]])


def compare(model, ids, clean, group, label, decision_ids):
    base = margin(clean.logits, decision_ids)
    source = clean.first[:, :-1, :].float()
    direction = group["effect"].replacement_prefix.float() - source
    outcomes = {}
    for name, patch in group.items():
        result = forward(model, ids, patch)
        require(torch.equal(clean.first[:, -1, :], result.first[:, -1, :]), "query drift")
        require(torch.equal(clean.early_logits, result.early_logits), "first head changed")
        edited = result.first[:, :-1, :].float()
        delta = edited - source
        require(norm(delta) == patch.measured_dose, "measured dose mismatch")
        if name == "identity":
            require(torch.equal(clean.logits, result.logits), "identity changed second head")
        score = margin(result.logits, decision_ids)
        outcomes[name] = {
            "delivered_l2": norm(delta),
            "requested_l2": patch.requested_dose,
            "prefix_radius": norm(edited),
            "target_cosine": F.cosine_similarity(direction.flatten(), delta.flatten(), dim=0)
            .clamp(-1, 1)
            .item()
            if norm(delta)
            else None,
            "calls": patch.calls,
            "first_head_max_abs_change": difference(clean.early_logits, result.early_logits),
            "final_head_max_abs_change": difference(clean.logits, result.logits),
            "final_margin": score,
            "toward_opposite": label * (base - score),
            "recovery": label * base < 0 < label * score,
            "corruption": label * base > 0 > label * score,
            "tie": score == 0,
        }
    envelope = max(
        abs(v["toward_opposite"])
        for k, v in outcomes.items()
        if k.startswith("random_") or k == "sham"
    )
    return {
        "host_sign": label,
        "clean_margin": base,
        "clean_prefix_radius": norm(source),
        "sham_envelope": envelope,
        "descriptive_floor": max(0.25, envelope),
        "arms": outcomes,
    }
