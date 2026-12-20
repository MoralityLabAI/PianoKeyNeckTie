# A silent first write can reverse a later decision

On a constructed three-pass layer, two unit-size deletions leave **every
first-pass margin unchanged**. Deleting component 0 once reverses the
final sign for 8 of the 16 possible inputs. Deleting component 1 once
reverses zero. Independent integer replay matched all 768 BPD state
coordinates and 192 margins exactly.

This is an exact result about the public example. The hosted Inkling 2
Mini call selected the example. No Inkling weights, hidden states, or
activation edits were available through that call. The evidence does
not establish a mechanism in a pretrained model.

The [live BitAgent follow-up](bitagent/README.md) uses the same layer to
compare Inkling's decisions under opposing hints. It includes a separate
proof bound to the three API receipts.

The [full-prompt run](full/README.md) extends the pilot to all 864 BitAgent
cases. On 144 held-out roots, Inkling made 273/288 correct decisions and
changed 12 decisions when an untrusted reviewer hint was reversed. The
fixed external BPD loop reproduced its exact intervention contrast.

## What the model proposed

The [request](propose.py) supplied the loop, the all-ones input, and the
desired delay. The hosted model chose indices 0 and 1, chose readout
`[0, 3, -1, 0]` and predicted all nine margins for the first three arms.
[The receipt](proposal.json) records the prompt and response SHA-256,
model ID and token counts. The first call reached its 4,096-token limit.
The retry used low reasoning effort and an 8,192-token limit. It returned
271 prompt and 4,087 completion tokens. Only the synthetic problem was
sent. The raw response was discarded. Replaying the accepted numerical
proposal works offline. The digest alone cannot authenticate the provider.

| All-ones input | Visit 1 | Visit 2 | Visit 3 | Strict final sign losses over 16 inputs |
| --- | ---: | ---: | ---: | ---: |
| Clean | 2 | 2 | 2 | 0 |
| Drop component 0 once | 2 | 3 | −1 | 8 |
| Drop component 1 once | 2 | 2 | 3 | 0 |
| Drop component 0 every visit | 2 | 3 | 0 | 16 ties |

Every visit rotates left, so component 0 writes to coordinate 3 at
visit 1. The weight on that coordinate is zero. Two rotations later
the missing value would have reached coordinate 1, with weight 3.
The final clean readout is `3 x₀ − x₁`. The target leaves `−x₁`
and the sham leaves `3 x₀`. This explains the exact counts and why a
single-visit readout misses the effect. Both one-time edits have L2
displacement 1 and edited state radius √3 on all inputs. The persistent
arm changes the dose and serves only as a timing control.

## What the proof binds

The [Rust verifier](../../rs/pknt-circuit/src/loop_bpd.rs) derives the
same rank-one factors, lexicographic signed inputs and four mask schedules
at every visit. It binds the public statement and a single state commitment
before sampling. Each visit checks a factored matrix product, a dense
readout and the public mask. Visit t's output and visit t+1's input open
the **same** WHIR column at their respective challenges. All eight
state openings share one proof. The [20,018-byte proof](loop.bin)
can be checked from [the statement](statement.json) without the trace.
The experiment uses the repository's ordinary WHIR commitment. All data
are public and **there is no witness-hiding guarantee**. This does not
authenticate how the proposer or BPD executed.

## Transfer pilot

The [development protocol](PROTOCOL.md) tests one contrast on 64
independently generated signed permutations and readers. Each root
contributes 16 paired inputs, for 1,024 cases. No trained models or
confirmation cases were used. Each target and sham deletes one unit
write once. A loss means a clean strict sign becomes opposite or zero.

The average target-minus-sham effect was **+4.6875 percentage points**.
The scientific minimum was 25 points, the resolution 6.25 points, and
the 95/95 sham bound 50 points, using the maximum of 64 rootwise sham
effects. The 50-point planning target did not clear this floor. Estimated
resolution at 64 roots was 60.68 points. EvalMath returned
`TARGET_BELOW_EFFECT_FLOOR` with a blocked statistical gate.
No follow-up sample size was supported and there is no sealed readout.
The result leaves transfer unresolved. A better next test would select
the physical write by its propagated readout contribution, then compare
it against equal-dose donors on fresh operators. Holding the index fixed
across unrelated factorizations has no intrinsic mechanistic justification.

## Which first write will matter later?

After the development pilot, we gave Inkling a constrained choice of matrix
direction, power and cutoff. Its [rule](rule.json) scores a first write
`u_c x[c]` by `|((Aᵀ)² w)ᵀ u_c|`, selects it at 3, and abstains when
neither candidate qualifies. Here `A` is the tied layer, `u_c` is column
`c` and `w` is the readout. The score uses only the known factors and
readout. It requires no edited forward pass. The [prompt](rule.py)
specified the available rule family. The model chose its parameters.

[Exhaustive BPD replay](exhaustive.json) enumerated all 24 permutations,
16 sign assignments and eight permitted readouts for candidates 0 and 1.
This covers 3,072 constructed settings with 16 inputs each. The model picked
the correct write in **1,024** settings and correctly abstained in **2,048**.
Each component won 512 times, so always choosing index 0 instead of 1 gave
exactly zero net flips. Where the rule selected a write, deleting it flipped
8,192 of 16,384 signs. The paired sham flipped zero.

| Score | Candidate count | Inkling flips per 16 | Observed flips per 16 |
| ---: | ---: | ---: | ---: |
| 0 | 4,096 | 0 | 0 |
| 1 | 1,024 | 0 | 0 |
| 3 | 1,024 | 4 | 8 |

**Inkling underestimated every nonzero flip count.** The coefficient of
magnitude 3 determines the clean sign. Removing it leaves an independent
sign from the coefficient of magnitude 1. These signs disagree on exactly
half of the input cube. Removing the smaller coefficient cannot flip the
sign. The original response remains recorded, and the enumeration exits 1
on the 1,024 count errors.

For the original rotation, the standalone verifier checks the exact signed
coefficients `[target, sham]` at visits 1, 2 and 3 as `[0, 0]`, `[−1, 0]`
and `[3, −1]`. For every input it checks that the clean margin minus the
edited margin equals this coefficient times the deleted input. This is an
independent check on the public statement alongside the linked proof.
Only the original rotation carries a WHIR proof. The enumeration is an
exact post-pilot calculation on a finite family, with no assumption of
independent training runs. The statistical gate above remains blocked.

## Replay

The experiment used Python 3.12.14, CPU PyTorch 2.9.1, NumPy 2.5.5,
and Rust 1.100.1. Use [BPD at f0b8130](https://github.com/MoralityLabAI/BPD/tree/f0b81303995b429b9d60b3f73bf88cec59145df2/mechinterp/bpd)
and [EvalMath at 6410885](https://github.com/MoralityLabAI/EvalMath/tree/641088594873f15eb01d3880449c56867b6d788a/skills/evalmath-mechinterp-power)
as sibling directories. Run from the PianoKeyNeckTie root.

```sh
(cd rs && cargo build --release --locked --bin pknt-cli)
d=research/loop_bpd
rs/target/release/pknt-cli verify-loop-bpd --statement "$d/statement.json" --proof "$d/loop.bin"
PYTHONPATH=../BPD python "$d/replay.py"
rs/target/release/pknt-cli prove-loop-bpd --statement "$d/statement.json" --trace "$d/trace.json" --proof replay.bin
rs/target/release/pknt-cli verify-loop-bpd --statement "$d/statement.json" --proof replay.bin
python ../EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot "$d/pilot.json" --report --strict --out preflight-replay.json
```

The last command intentionally returns nonzero for the blocked planning
gate. Replay the separate rule audit with
`PYTHONPATH=../BPD python research/loop_bpd/exhaustive.py > audit.json`
and compare with `cmp audit.json research/loop_bpd/exhaustive.json`. The
first command returns 1 for the incorrect model counts, and the file
comparison should return 0. Compare the [pilot](pilot.json), [preflight](preflight.json),
[replay hashes](replay.json) and [verification receipt](verified.json).
A fresh proof may differ in bytes. For a new optional online proposal,
run `python research/loop_bpd/propose.py fresh.json` with the Tinker
credential in `TINKER_API_KEY`. The command uses the free Inkling 2
Mini route and refuses to overwrite the destination. The optional second
prompt uses `python research/loop_bpd/rule.py fresh-rule.json`. Its run
used 357 prompt tokens and 4,051 completion tokens.
