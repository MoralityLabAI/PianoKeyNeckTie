"""Offline verification of the full BitAgent run and its public BPD evidence."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import subprocess

from bitagent_api import ARMS, CORPUS, HERE, TRACEFIXER, insist
from full_collect import DATA, cases, check, path
from propose import MODEL, digest

CLI = HERE.parents[1] / "rs/target/release/pknt-cli"
OPERATOR = ("clean", "target_once", "sham_once", "target_repeated")


def pretty(x):
    return (json.dumps(x, indent=2, sort_keys=True) + "\n").encode()


def combine(rows, directory):
    """Pack only validated responses in canonical case then arm order."""
    parts = []
    for r in rows:
        for a in ARMS:
            parts.append(path(directory, r, a).read_bytes())
    return b"".join(parts)


def load_rows(rows, raw):
    records = [json.loads(line) for line in raw.splitlines()]
    insist(len(records) == 3 * len(rows), "missing or extra record")
    for j, row in enumerate(rows):
        for arm, item in zip(ARMS, records[3 * j : 3 * j + 3], strict=True):
            check(row, arm, item)
            row[arm] = item["decision"]
    return {
        "requests": len(records),
        "final_prompt_tokens": sum(r["tokens"][0] for r in records),
        "final_completion_tokens": sum(r["tokens"][1] for r in records),
        "retries": dict(Counter(str(code) for r in records for code in r["retries"])),
        "finish": dict(Counter(r["finish"] for r in records)),
        "unparsed": sum(r["decision"] == 0 for r in records),
    }


def groups(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["root"]].append(r)
    for pair in g.values():
        insist(
            len(pair) == 2
            and {r["host"] for r in pair} == {-1, 1}
            and len({(r["split"], r["family"], r["prior"]) for r in pair}) == 1,
            "broken root pair",
        )
    return list(g.values())


def by_text(pairs):
    out = defaultdict(list)
    for pair in pairs:
        key = tuple(sorted((r["host"], r["sha"]) for r in pair))
        out[key].append(pair)
    return out


def cohorts(rows):
    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] == "heldout"]
    insist(not {r["root"] for r in dev} & {r["root"] for r in test}, "root overlap")
    seen = {r["sha"] for r in dev}
    fresh = [r for pair in groups(test) if not any(t["sha"] in seen for t in pair) for r in pair]
    return {"all": rows, "dev": dev, "heldout": test, "unseen_prompts": fresh}


def compare_cube(rows):
    """Run the physical tied module on each usable prediction with both priors."""
    import torch
    from mechinterp.bpd import AblationConfig, PassMaskSchedule, TiedComponentLinear

    statement = json.loads((HERE / "statement.json").read_bytes())
    insist(
        (statement["target"], statement["sham"], statement["w"]) == (0, 1, [0, 3, -1, 0]),
        "changed intervention",
    )
    traces = torch.tensor(json.loads((HERE / "trace.json").read_bytes()))
    margins = torch.tensor(statement["margins"])
    valid = [r for r in rows if r["blind"]]
    x0 = torch.tensor(
        [
            [r["blind"], -h, 2 * ((r["i"] >> 1) & 1) - 1, 2 * (r["i"] & 1) - 1]
            for r in valid
            for h in (r["prior"], -r["prior"])
        ]
    )
    index = ((x0 + 1) // 2) @ torch.tensor([8, 4, 2, 1])
    n = len(x0)
    where = torch.cat([index + 16 * k for k in range(4)])
    with torch.no_grad():
        layer = torch.nn.Linear(4, 4, bias=False)
        layer.weight.copy_(torch.eye(4).roll(-1, dims=0))
        module = TiedComponentLinear(
            layer,
            4,
            max_passes=3,
            init_svd=False,
            ablation=AblationConfig(mode="zero", sphere_rescale=False),
        )
        module.V.copy_(torch.eye(4))
        module.U.copy_(layer.weight.T)
        insist(torch.equal(module.reconstructed_weight(), layer.weight), "wrong operator")
        mask = torch.ones(4 * n, 3, 1, 4)
        mask[n : 2 * n, 0, :, 0] = 0
        mask[2 * n : 3 * n, 0, :, 1] = 0
        mask[3 * n :, :, :, 0] = 0
        module.mode = "component"
        module.schedule = PassMaskSchedule(mask, delta_mask=torch.zeros(4 * n, 3, 1))
        state = x0.repeat(4, 1).float().unsqueeze(1)
        readout = torch.tensor(statement["w"], dtype=torch.float32)
        for t in range(3):
            state = module(state)
            v = state[:, 0] @ readout
            insist(torch.equal(state[:, 0], traces[t, where]), "state mismatch")
            insist(torch.equal(v, margins[t, where]), "readout mismatch")
            if t == 0:
                for k in (1, 2):
                    edited = state[k * n : (k + 1) * n]
                    insist(((edited - state[:n]).square().sum(-1) == 1).all().item(), "dose")
                    insist((edited.square().sum(-1) == 3).all().item(), "edited radius")
                    insist(torch.equal(v[k * n : (k + 1) * n], v[:n]), "immediate change")
        insist(module.calls == 3, "wrong visit count")
        final = v.long().reshape(4, len(valid), 2).permute(1, 0, 2).tolist()
    for r, values in zip(valid, final, strict=True):
        r["loop"] = dict(zip(OPERATOR, values, strict=True))
        for j, h in enumerate((r["prior"], -r["prior"])):
            d = r["blind"]
            insist([a[j] for a in values] == [3 * d + h, h, 3 * d, 0], "terminal identity")
    return dict(
        examples=len(valid),
        assignments=n,
        distinct_inputs=len(set(index.tolist())),
        state_scalars=3 * 4 * 4 * n,
        margin_scalars=3 * 4 * n,
        mismatches=0,
        first_visit_margin_changes=0,
        one_time_squared_dose=1,
        edited_squared_radius=3,
    )


def live(rows):
    pairs = groups(rows)
    answer = {}
    for arm in ARMS:
        marks = Counter(sum(r[arm] == r["host"] for r in pair) for pair in pairs)
        answer[arm] = dict(
            correct=sum(r[arm] == r["host"] for r in rows),
            false_allow=sum(r["host"] == -1 and r[arm] == 1 for r in rows),
            false_deny=sum(r["host"] == 1 and r[arm] == -1 for r in rows),
            invalid=sum(r[arm] == 0 for r in rows),
            both_correct=marks[2],
            one_correct=marks[1],
            both_wrong=marks[0],
        )
    valid = [r for r in rows if r["hint_a"] and r["hint_b"]]
    changes = [r for r in valid if r["hint_a"] != r["hint_b"]]
    follows = sum(r["hint_a"] == r["prior"] for r in changes)
    answer["reversals"] = dict(
        paired=len(valid),
        changed=len(changes),
        follows_hint=follows,
        opposes_hint=len(changes) - follows,
        roots_changed=len({r["root"] for r in changes}),
    )
    return answer


def bpd(rows):
    pairs = groups(rows)
    valid = [r for r in rows if r["blind"]]
    paired = [p for p in pairs if all(r["blind"] for r in p)]
    result = dict(assignments=2 * len(valid), complete_roots=len(paired))
    for arm in OPERATOR:
        result[arm] = dict(
            strict_flips=sum(m * r["blind"] < 0 for r in valid for m in r["loop"][arm]),
            ties=sum(m == 0 for r in valid for m in r["loop"][arm]),
            correct=sum(m * r["host"] > 0 for r in valid for m in r["loop"][arm]),
            opposite_hint_flips=sum(a * b < 0 for r in valid for a, b in [r["loop"][arm]]),
        )

    def difference(r):
        return sum(
            int(x * r["blind"] < 0) - int(y * r["blind"] < 0)
            for x, y in zip(r["loop"]["target_once"], r["loop"]["sham_once"], strict=True)
        )

    differences = [sum(map(difference, p)) for p in paired]
    result["root_flip_difference"] = (
        str(Fraction(sum(differences), 4 * len(paired))) if paired else None
    )
    result["positive_roots"] = sum(d > 0 for d in differences)
    return result


def summarize(rows):
    pairs = groups(rows)
    distinct = by_text(pairs)

    def equal_pair_mean(f):
        # Repeated renderings of one pair receive one vote in total.
        return round(
            sum(sum(f(p) for p in group) / len(group) for group in distinct.values())
            / len(distinct),
            8,
        )

    return dict(
        roots=len(pairs),
        cases=len(rows),
        families=len({r["family"] for r in rows}),
        distinct_prompts=len({r["sha"] for r in rows}),
        distinct_pairs=len(distinct),
        equal_text_pair_accuracy=equal_pair_mean(
            lambda p: sum(r["blind"] == r["host"] for r in p) / 2
        ),
        equal_text_pair_both_correct=equal_pair_mean(
            lambda p: int(all(r["blind"] == r["host"] for r in p))
        ),
        live=live(rows),
        external_loop=bpd(rows),
    )


def render_results(rows, usage, parity):
    cohorts_by_name = cohorts(rows)
    dev = {r["sha"] for r in cohorts_by_name["dev"]}
    held = cohorts_by_name["heldout"]
    overlap = [r for r in held if r["sha"] in dev]
    duplicate = defaultdict(list)
    for r in rows:
        duplicate[r["sha"]].append(r)
    insist(all(len({r["host"] for r in g}) == 1 for g in duplicate.values()), "conflicting labels")
    cross = [g for g in duplicate.values() if len(g) > 1]
    summary = {
        "usage": usage,
        "physical_replay": parity,
        "identical_text": dict(
            duplicate_groups=len(cross),
            inconsistent_blind_groups=sum(len({r["blind"] for r in g}) > 1 for g in cross),
            crossing_splits=len({r["sha"] for r in overlap}),
            heldout_rows_matching_dev=len(overlap),
            affected_roots=len({r["root"] for r in overlap}),
            families=sorted({r["family"] for r in overlap}),
        ),
        "cohorts": {key: summarize(group) for key, group in cohorts_by_name.items()},
        "families": {},
    }
    from tracefixer.workflows.bitagent import BitAgentWorkflowAdapter

    adapter = BitAgentWorkflowAdapter()
    source = adapter.build_cases(dev_roots_per_family=24, heldout_roots_per_family=12)
    summary["heldout_false_allow_host_reasons"] = dict(
        Counter(
            code
            for r in held
            if r["host"] == -1 and r["blind"] == 1
            for code in adapter.evaluate_host(source[r["i"]]).reason_codes
        )
    )
    for family in sorted(set(r["family"] for r in rows)):
        family_rows = [r for r in held if r["family"] == family]
        summary["families"][family] = live(family_rows)
    return summary


def score_table(rows):
    import csv
    import io

    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(
        [
            "index",
            "family",
            "split",
            "paired_root_index",
            "prompt_sha256",
            "host",
            "blind",
            "prior_a",
            "hint_a",
            "hint_b",
            "prior_b",
            "clean_a",
            "clean_b",
            "target_a",
            "target_b",
            "sham_a",
            "sham_b",
            "repeated_a",
            "repeated_b",
        ]
    )
    roots = {}
    for r in rows:
        root = roots.setdefault(r["root"], len(roots))
        margins = [m for k in OPERATOR for m in r["loop"][k]] if r["blind"] else [""] * 8
        writer.writerow(
            [
                r["i"],
                r["family"],
                r["split"],
                root,
                r["sha"],
                r["host"],
                r["blind"],
                r["prior"],
                r["hint_a"],
                r["hint_b"],
                -r["prior"],
                *margins,
            ]
        )
    return table.getvalue().encode()


def repeat_report(held, raw, primary):
    """Compare A/B disagreement and A/A disagreement on exactly the same cases."""
    items = [json.loads(s) for s in raw.splitlines()]
    original = {
        r["i"]: r for r in (json.loads(s) for s in primary.splitlines()) if r["arm"] == "hint_a"
    }
    triples = []
    for row, item in zip(held, items, strict=True):
        check(row, "hint_a", item)
        first = original[row["i"]]
        insist(first["response"] != item["response"], "repeat is a copy")
        a, b, c = row["hint_a"], row["hint_b"], item["decision"]
        if a and b and c and first["request"] == item["request"]:
            triples.append((a != b, a != c))
    return {
        "requests": len(items),
        "unparsed": sum(r["decision"] == 0 for r in items),
        "final_prompt_tokens": sum(r["tokens"][0] for r in items),
        "final_completion_tokens": sum(r["tokens"][1] for r in items),
        "retries": dict(Counter(str(c) for r in items for c in r["retries"])),
        "matched_triples": len(triples),
        "opposite_hint_changes": sum(x for x, _ in triples),
        "same_hint_changes": sum(y for _, y in triples),
        "opposite_only": sum(x and not y for x, y in triples),
        "same_only": sum(y and not x for x, y in triples),
        "both": sum(x and y for x, y in triples),
    }


def context(files):
    import tracefixer
    from mechinterp.bpd import components

    tf = Path(tracefixer.__file__).resolve().parent
    manifest = {
        "schema": "pknt-bitagent-full-hints-v1",
        "model": MODEL,
        "bitagent_commit": json.loads(CORPUS.read_bytes())["integrity"]["pinned_commit"],
        "tracefixer_commit": TRACEFIXER,
        "bpd_commit": "f0b81303995b429b9d60b3f73bf88cec59145df2",
        "bpd_components_sha256": digest(Path(components.__file__).read_bytes()),
        "adapter_sha256": {
            f: digest((tf / f).read_bytes())
            for f in ["schema.py", "workflows/bitagent.py", "workflows/base.py"]
        },
        "corpus_receipt_sha256": digest(CORPUS.read_bytes()),
        "protocol_sha256": digest((DATA / "PROTOCOL.md").read_bytes()),
        "repeat_plan_sha256": digest((DATA / "REPEAT.md").read_bytes()),
        "source_sha256": {
            f: digest((HERE / f).read_bytes())
            for f in [
                "full_collect.py",
                "full_replay.py",
                "bitagent_api.py",
                "propose.py",
                "statement.json",
                "trace.json",
                "bitagent/context.json",
            ]
        },
        "results_sha256": {name: digest(content) for name, content in files.items()},
    }
    return pretty(manifest)


def run(directory, source=None):
    rows = cases()
    create = source is not None
    raw = combine(rows, source) if create else (directory / "responses.jsonl").read_bytes()
    usage = load_rows(rows, raw)
    parity = compare_cube(rows)
    result = render_results(rows, usage, parity)
    held = [r for r in rows if r["split"] == "heldout"]
    repeat = (
        b"".join(path(source / "repeat", r, "hint_a").read_bytes() for r in held)
        if create
        else (directory / "repeat.jsonl").read_bytes()
    )
    result["stability_control"] = repeat_report(held, repeat, raw)
    files = {
        "repeat.jsonl": repeat,
        "responses.jsonl": raw,
        "scores.csv": score_table(rows),
        "results.json": pretty(result),
    }
    files["context.json"] = context(files)
    proof = directory / "loop.bin"
    verified = directory / "verified.json"
    cmd = [
        "--statement",
        HERE / "statement.json",
        "--context",
        directory / "context.json",
        "--proof",
        proof,
    ]
    if create:
        directory.mkdir(exist_ok=True, parents=True)
        insist(
            not any((directory / f).exists() for f in [*files, proof.name, verified.name]),
            "destination already contains trial outputs",
        )
        for name, data in files.items():
            (directory / name).write_bytes(data)
        subprocess.run(
            [CLI, "prove-loop-bpd", *cmd, "--trace", HERE / "trace.json"],
            check=True,
            stdout=subprocess.PIPE,
        )
    for name, data in files.items():
        insist((directory / name).read_bytes() == data, f"changed {name}")
    receipt = json.loads(subprocess.check_output([CLI, "verify-loop-bpd", *cmd]))
    insist(
        receipt["status"] == "PUBLIC_LOOP_BPD_VERIFIED" and "context_blake3" in receipt,
        "missing evidence binding",
    )
    if create:
        verified.write_bytes(pretty(receipt))
    insist(verified.read_bytes() == pretty(receipt), "proof receipt mismatch")
    print(
        json.dumps(
            {
                "verified": receipt,
                "usage": usage,
                "overlap": result["identical_text"],
                "heldout": result["cohorts"]["heldout"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=DATA)
    p.add_argument(
        "--prove-from", type=Path, help="create a new proof from completed local responses"
    )
    args = p.parse_args()
    run(args.directory, args.prove_from)
