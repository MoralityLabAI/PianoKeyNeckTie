"""Ask for a discrete, data-only rule for a public family of signed permutations."""

import json
from pathlib import Path
import sys

from propose import request

PROMPT = """We want a cheap mechanistic-interpretability certificate for one-time
rank-one deletion in a tied loop, without rerunning ablations at selection time.
The same 4x4 signed permutation matrix A is used three times. Every candidate
is a column c in {0,1}. It writes u_c x[c] on pass 1, u_c=A[:,c].
We may zero just that first write and let the next two passes run normally.
Readout at each visit is w^T x_t. The two entries of w hit by the candidate
writes have weight 0, the other two have magnitudes 1 and 3 with arbitrary signs.
The input ranges uniformly over all 16 length-four sign vectors.
Which candidate, if any, causes a positive fraction of terminal sign flips?
Choose a rule based only on the known matrices and w. Define score(c)=
abs(dot(B^k w,u_c)) for B either A or A^T. Give a threshold L such that
a candidate flips a nonzero fraction iff score(c) >= L. If neither meets the
threshold abstain. Also predict how many of the 16 inputs flip for each
possible score 0,1,3. Choose the largest valid L among 1,2,3.
Return only JSON with integer values for keys transpose (1 for A^T, 0 for A),
k (0 to 2), L, flips0, flips1, flips3. No prose."""


def check(candidate):
    limits = {"transpose": 1, "k": 2, "L": 3, "flips0": 16, "flips1": 16, "flips3": 16}
    if type(candidate) is not dict or candidate.keys() != limits.keys():
        raise ValueError("unexpected candidate keys")
    for key, v in candidate.items():
        if type(v) is not int or v < int(key == "L") or v > limits[key]:
            raise ValueError("unexpected rule parameters")


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    if destination.exists():
        raise FileExistsError(destination)
    receipt = request(PROMPT)
    check(receipt["candidate"])
    with destination.open("x") as out:
        print(json.dumps(receipt, indent=2), file=out)
