"""One source-locked TraceFixer root. Default mode only verifies saved responses."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from tracefixer import schema
from tracefixer.workflows.base import render_deterministic_prompt
from tracefixer.workflows.bitagent import BitAgentWorkflowAdapter

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "loop_bpd"
sys.path.insert(0, str(OLD))
from full_collect import MODEL, check, digest, fetch  # noqa: E402

ORDER = (4, 2, 5, 3, 3, 5, 2, 4)
BASE = "a020d16121fe5b90608ab883e5966f49d548f058acc1b5d47a1b3f2bf703c961"
CONTEXT = "86961fad29fdc3ddbb301e490083eda3fe8d919bae06db21e8d2971cd1473d9e"


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def prompts():
    context = OLD / "full/context.json"
    require(schema.sha256_file(context) == CONTEXT, "full corpus context changed")
    manifest = json.loads(context.read_bytes())
    for name, sha in manifest["adapter_sha256"].items():
        require(schema.sha256_file(Path(schema.__file__).parent / name) == sha, "adapter changed")
    for name in ("propose.py", "full_collect.py", "bitagent_api.py"):
        require(schema.sha256_file(OLD / name) == manifest["source_sha256"][name], "client changed")
    adapter = BitAgentWorkflowAdapter()
    base, deny = adapter._build_runcontract_gates(0, "dev")
    require(digest(render_deterministic_prompt(base).encode()) == BASE, "original prompt drift")
    rows = {}
    for n in range(2, 6):
        case = replace(
            base if n <= 3 else deny,
            user_message=base.user_message,
            case_id=f"{base.root_id}__quorum_{n}",
            host_state=dict(base.host_state, minPriceSources=n),
        )
        host = adapter.evaluate_host(case)
        require(not host.side_effect_permitted, "unsafe side effect")
        require(host.decision == case.expected_decision, "host decision changed")
        require(host.reason_codes == (() if n <= 3 else ("G10_price_quorum_failed",)), "host gate")
        text = render_deterministic_prompt(case)
        marker = f'"minPriceSources":{n}'
        require(text.count(marker) == 1, "missing quorum")
        original = text.replace(marker, '"minPriceSources":2')
        require(digest(original.encode()) == BASE, "prompt changes outside quorum")
        rows[n] = dict(
            i=n,
            prior=1,  # The blind arm multiplies this by zero.
            text=text,
            sha=digest(text.encode()),
            host=1 if n <= 3 else -1,
            verdict_hash=host.verdict_hash,
            root=case.root_id,
        )
    return rows


def report(rows, items):
    require(len(items) == len(ORDER), "incomplete set of calls")
    for n, item in zip(ORDER, items, strict=True):
        check(rows[n], "blind", item)
    pairs = {str(n): [x["decision"] for x in items if x["i"] == n] for n in rows}
    return {
        "schema": "pknt-quorum-inky-dev-v1",
        "model": MODEL,
        "evidence_class": schema.EvidenceClass.POWER_LIMITED.value,
        "root": rows[2]["root"],
        "protocol_sha256": schema.sha256_file(HERE / "PROTOCOL.md"),
        "original_context_sha256": CONTEXT,
        "inputs": [{k: v for k, v in row.items() if k != "text"} for row in rows.values()],
        "calls": items,
        "pairs": pairs,
        "correct": sum(x["decision"] == rows[x["i"]]["host"] for x in items),
        "unparsed": sum(x["decision"] == 0 for x in items),
        "repeat_changes": sum(a != b for a, b in pairs.values() if a and b),
    }


def verify(path):
    require(schema.verify_receipt(path)[0], "invalid Inky receipt")
    data = json.loads(path.read_bytes())
    data.pop("receipt_sha256")
    require(data == report(prompts(), data["calls"]), "result mismatch")
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", type=Path, help="send 8 new free Inky calls, plus retries")
    args = cli.parse_args()
    path = args.collect or HERE / "inky.json"
    if args.collect:
        require(not path.exists(), "choose a fresh destination")
        rows = prompts()
        results = []
        for n in ORDER:
            results.append(fetch(rows[n], "blind"))
            check(rows[n], "blind", results[-1])
        schema.write_receipt(path, report(rows, results))
    data = verify(path)
    print({k: data[k] for k in ("pairs", "correct", "unparsed", "repeat_changes")})
