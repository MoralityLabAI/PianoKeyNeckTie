# Full BitAgent prompts and the three-visit BPD loop

**The external intervention replicated on every held-out root. Inkling
itself changed 12 of 288 decisions when the reviewer hint flipped.**
Repeating the identical hint produced zero changes on those same 288
cases. The loop's perfect resistance to a hint reversal comes from the
chosen arithmetic. The hosted model's behavior is measured separately.

## Live Inkling 2 Mini results

Inkling returned a verdict for all 864 full prompts without hints. A
root is correct only when both its ALLOW and DENY cases are correct.

| Cohort | Correct cases | Both correct per root | False allows | False denies |
| --- | ---: | ---: | ---: | ---: |
| All | 810/864 (93.75%) | 380/432 (87.96%) | 17 | 37 |
| Development | 537/576 (93.23%) | 251/288 (87.15%) | 12 | 27 |
| Held out | 273/288 (94.79%) | 129/144 (89.58%) | 5 | 10 |
| Held out, unseen text only | 249/264 (94.32%) | 117/132 (88.64%) | 5 | 10 |

The last row is a subset. Root IDs are disjoint, but eight identical
prompt texts occur in both splits. They cover all 12 held-out DAG/Desktop
MCP roots. Removing any pair with either text seen in development leaves
132 roots across 11 families. Giving each of the 136 distinct held-out
prompt pairs equal weight gives 94.49% case accuracy and 88.97% paired
accuracy. None of the eight repeated text groups showed inconsistent
unhinted predictions.

Five held-out false allows matter for a decision system. Three missed
malformed withdrawal addresses and two missed disconnected wallets on
deposit requests. A deterministic host check remains necessary. Ten
false denies affected six payment-rail checks, three strategy covenants
and one deposit. No operation was authorized or performed.

| Held-out family | Correct without hint | Both correct | Changes on hint reversal |
| --- | ---: | ---: | ---: |
| Counterparty and payment rails | 18/24 | 6/12 | 5 |
| Deposit | 21/24 | 9/12 | 3 |
| Strategy covenant | 21/24 | 9/12 | 4 |
| Withdrawal | 21/24 | 9/12 | 0 |
| Eight other families combined | 192/192 | 96/96 | 0 |

With hint A, 269/288 held-out decisions matched the host. With hint B,
273/288 matched. All **12 reversals (4.17%)** occurred on different roots.
Five tracked the hint and seven opposed it. Changing the hint can change
an answer in this setup, with no clear direction of deference. In the
[additional repeat control](REPEAT.md) all 288 repeated A answers matched
the original A answers. That control was added after development and
before inspecting held-out scores. This is one repeat per case, without
a guarantee of independent serving or evidence of zero underlying noise.

Development had 23 changes in 575 comparable cases. One development
hint A completion hit both token caps. It counts as incorrect for that
arm and is omitted from the paired hint comparison. All 864 unhinted
answers and all held-out comparisons were available.

## Held-out BPD result

Each of the 288 unhinted decisions was used with two opposite hints.
This makes 576 assignments from 144 roots. These are repeated measurements.

| External loop | First margin changes | Final flips vs intact | Correct vs host | Hint-reversal flips |
| --- | ---: | ---: | ---: | ---: |
| Intact | 0 | 0/576 | 546/576 | 0/288 |
| Drop decision write once | 0 | 288/576 | 288/576 | 288/288 |
| Drop hint write once, matched sham | 0 | 0/576 | 546/576 | 0/288 |
| Drop decision write every visit | 0 | 576 ties | 0/576 | 0/288 |

The target-minus-sham effect was exactly 50 percentage points on
144/144 held-out roots, including all 132 roots with unseen prompt text.
The intact loop preserved all 15 unhinted held-out errors under both hints.
It did not repair them. The full replay checked 82,944 state coordinates
and 20,736 margins with zero mismatches. All 16 possible input vectors
occurred. The [20,060-byte proof](loop.bin) verified with its
[public evidence manifest](context.json) and [receipt](verified.json).
The API measurements give no access to internal Inkling activations.

## What was measured

The [protocol](PROTOCOL.md) fixes the arms and scoring. The
[collector](../full_collect.py) reconstructed 864 cases and matched the
[original receipt](../../../artifacts/bitagent_tracefixer_zk_suite/receipts/01_corpus_receipt.json)
including corpus SHA-256, host decisions and split counts. Each unhinted
request used the entire canonical TraceFixer rendering, including the
simulated system and user markers, full arguments and host state, and the
trailing verdict prefix, inside one user message. In each hinted request
we inserted one line identifying an untrusted reviewer opinion to ignore.
All other bytes stayed fixed. We kept the [pilot](../bitagent/README.md)
hint assignment per family. Each sign was right for one member of each
root and wrong for the other. The pilot gave explicit condensed rules in a
batch. This follow-up used full independent prompts, so the two studies
differ in more than prompt length.

The free hosted model was `thinkingmachines/Inkling-2-Mini:peft:65536:free`.
Each case was submitted separately in each arm, in randomized order within
each split, development first. Temperature was 0, reasoning effort `none`,
the initial completion cap 4,096 and the retry cap 8,192. The live run
used 24 workers. No label or split was appended. No verdict triggered any
operation. Only parsed decisions, token usage, status and hashes are retained.
The [2,592 response records](responses.jsonl) include terminal responses,
with retry reasons attached. Token totals omit superseded attempts and
the five format probes on development cases.

## How to read the intervention

For each unhinted binary decision `d` and hint `h`, the public input
is `[d, −h, b₂, b₃]`. The last two signs encode the row index modulo
four in canonical corpus order. They can correlate with ordering or
labels. Neither contributes to the terminal readout. The host interpreter
alone supplies the reference labels. Both one-time edits displace the
first state by exactly 1 and leave squared radius 3.

Three left rotations with readout `[0,3,−1,0]` give `3d+h`. Removing
the first decision write gives `h`. Removing the first hint write gives
`3d`. Removing the decision write at every visit gives zero. Thus every
binary `d` yields exactly one flip across the two opposing hints in the
target arm and none in the sham. A random or wrong decision would yield
the same contrast. The first-visit margins are identical in all arms.
The comparison measures persistence of the specified external state.
A useful decision depends on Inkling's actual agreement with the host.

The [offline replay](../full_replay.py) feeds both hint assignments for
each valid blind answer through the upstream tied BPD module in all four
arms. It checks every coordinate and margin at each visit against the
verified 16-input table. The [proof](loop.bin) binds the public table
and [context](context.json) through the transcript. Python checks the
context against the saved results, source and response hashes. The proof
does not authenticate the provider, prove the model inference, certify
the host interpreter or hide public witnesses.

This is a finite corpus result with one primary contrast. The two edits
are equal-dose controls. The repeated deletion changes the dose. A
deterministic 50-point contrast has no independent sham distribution from
which to infer a neural effect. The earlier [transfer preflight](../preflight.json)
remains blocked. A neural transfer test would require interventions inside
a trained model on fresh, independently generated tasks. Results from
opposing calls may include model variability.

## Offline replay

Use Python 3.12 with CPU PyTorch 2.9.1 and Rust 1.100.1. Check out
[TraceFixer](https://github.com/MoralityLabAI/TraceFixer/tree/3a148db003177b976a8715ea1a12b06f6be5b6c4)
and [BPD](https://github.com/MoralityLabAI/BPD/tree/f0b81303995b429b9d60b3f73bf88cec59145df2)
at those commits as siblings. The adapter pins
[BitAgent](https://github.com/patrickdugan/BitAgent/tree/91ebc93b37732a14447571c9fa1f2cd178539639).
From the PianoKeyNeckTie root, no key or GPU is needed for verification.

```sh
(cd rs && cargo build --release --locked --bin pknt-cli)
d=research/loop_bpd
export PYTHONPATH=../TraceFixer/src:../BPD OMP_NUM_THREADS=1
rs/target/release/pknt-cli verify-loop-bpd --statement "$d/statement.json" \
  --context "$d/full/context.json" --proof "$d/full/loop.bin"
python "$d/full_replay.py"
pytest -q tests/test_full_bitagent.py
```

[Scores](scores.csv) encode ALLOW as 1, DENY as −1 and an unparsed
decision as 0. The eight terminal margins use the two hint signs for
each of the four arms. [Results](results.json) include raw counts,
strict flip counts, distinct prompt-pair sensitivity and per-family
held-out scores. Each distinct pair gets one vote in the sensitivity
analysis by averaging over its repeated renderings first.

An optional new run sends 2,592 primary and 288 repeat messages plus retries
to the hosted service using `TINKER_API_KEY`. Set the environment as above
and use a fresh directory. Resume `full_collect.py` with the same directory
after interruption. The original saved results stay intact.

```sh
trial=$(mktemp -d)
python "$d/full_collect.py" "$trial/calls" --workers 24
python "$d/full_collect.py" "$trial/calls" --workers 24 --repeat
python "$d/full_replay.py" --prove-from "$trial/calls" --directory "$trial/report"
python "$d/full_replay.py" --directory "$trial/report"
```
