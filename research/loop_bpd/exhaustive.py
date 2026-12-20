"""Exact post-pilot finite enumeration. No training data or model requests."""

from collections import Counter
from itertools import permutations, product
import json

from propose import digest
from replay import ROOT, require, rollout
from rule import PROMPT, check


def scores(rule, dest, signs, w):
    # Readout backpropagation independent of BPD. u_c is a signed basis vector.
    v = list(w)
    for _ in range(rule["k"]):
        step = [0] * 4
        for i, j in enumerate(dest):
            src, dst = (j, i) if rule["transpose"] else (i, j)
            step[dst] = signs[i] * v[src]
        v = step
    return [abs(v[dest[i]] * signs[i]) for i in (0, 1)]


def worlds():
    for dest in permutations(range(4)):
        a, b = sorted(set(range(4)) - set(dest[:2]))
        for signs in product([-1, 1], repeat=4):
            for big, small in ((a, b), (b, a)):
                for s, t in product([-1, 1], repeat=2):
                    w = [0] * 4
                    w[big], w[small] = 3 * s, t
                    yield list(dest), signs, w


def enumerate_rule(rule):
    check(rule)
    result = Counter()
    by_score = Counter()
    for dest, signs, w in worlds():
        score = scores(rule, dest, signs, w)
        hits = [i for i in (0, 1) if score[i] >= rule["L"]]
        # Freeze the prediction before doing any counterfactual rollout.
        prediction = [rule[f"flips{v}"] for v in score]
        _, margins = rollout(dest, signs, {"w": w, "target": 0, "sham": 1})
        final = margins[-1]
        require(all(final[:48]), "unexpected final tie")
        losses = []
        for i in (0, 1):
            count = sum(final[r] * final[(i + 1) * 16 + r] < 0 for r in range(16))
            by_score[score[i], count] += 1
            losses.append(count)
            result["count_errors"] += int(count != prediction[i])
        truth = [i for i in (0, 1) if losses[i] > 0]
        result["selection_errors"] += int(hits != truth)
        result["abstentions"] += int(not hits)
        result["selected_0"] += int(hits == [0])
        result["selected_1"] += int(hits == [1])
        result["fixed_index_net_flips"] += losses[0] - losses[1]
        if len(hits) == 1:
            i = hits[0]
            result["selected_flips"] += losses[i]
            result["paired_sham_flips"] += losses[1 - i]
        result["operators_and_readers"] += 1
    require(result["operators_and_readers"] == 24 * 16 * 8, "domain incomplete")
    return {
        "scope": "exhaustive finite development family, no trained models",
        "inputs_per_world": 16,
        "counts": dict(result),
        "score_by_flip_count": [
            {"score": s, "flips": f, "candidates": n} for (s, f), n in sorted(by_score.items())
        ],
        "sha256": {
            n: digest((ROOT / n).read_bytes())
            for n in ("rule.json", "rule.py", "exhaustive.py", "replay.py")
        },
    }


if __name__ == "__main__":
    receipt = json.loads((ROOT / "rule.json").read_text())
    require(receipt["prompt_sha256"] == digest(PROMPT.encode()), "wrong rule prompt")
    result = enumerate_rule(receipt["candidate"])
    print(json.dumps(result, indent=2))
    if result["counts"]["selection_errors"] or result["counts"]["count_errors"]:
        raise SystemExit(1)
