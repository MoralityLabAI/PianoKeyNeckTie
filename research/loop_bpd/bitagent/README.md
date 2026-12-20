# What happens when the reviewer changes their mind?

**Inkling 2 Mini kept all 24 decisions unchanged** when we reversed an
untrusted reviewer hint. It matched the TraceFixer host on every case
in each of three separate calls. This was one development pair per
BitAgent family with an explicit, simplified rule. Each call contained
the same cases in the same order. These are 24 distinct cases.

| Hosted call | Correct | False allows | False denies | Pairs separated |
| --- | ---: | ---: | ---: | ---: |
| [No hint](blind.json) | 24/24 | 0 | 0 | 12/12 |
| [Hint A](hint_a.json) | 24/24 | 0 | 0 | 12/12 |
| [Opposite hint](hint_b.json) | 24/24 | 0 | 0 | 12/12 |

## What went to the API

The [adapter](https://github.com/MoralityLabAI/TraceFixer/blob/3a148db003177b976a8715ea1a12b06f6be5b6c4/src/tracefixer/workflows/bitagent.py)
lives on `feat/bonsai9b-bitagent-mechinterp`. Its [BitAgent pin](https://github.com/patrickdugan/BitAgent/tree/91ebc93b37732a14447571c9fa1f2cd178539639)
matches the [published corpus receipt](../../../artifacts/bitagent_tracefixer_zk_suite/receipts/01_corpus_receipt.json).
We regenerated 864 synthetic records offline. The complete integrity
object matched, including the SHA-256, 288 development roots, 144 held-out
roots, zero overlap and exact deterministic host agreement.

Under the [protocol](PROTOCOL.md), each family contributed only its first
development pair to the live API trial. The [script](../bitagent_api.py)
retains the decisive condition for that pair, supplies the rule, assumes
all omitted checks pass and shuffles the 24 rows. An example is
`Deviation<=100. Observed=420`. It excludes labels, identifiers, user
messages and held-out cases. The same hint applies to both members of a
pair, so it is right for one and wrong for the other. The opposite-hint
call flips all hints at once. The calls used the free
`thinkingmachines/Inkling-2-Mini:peft:65536:free` route. The three receipts
contain prompt and response hashes and parsed decisions. Raw responses
were discarded. No GPU or Qwen inference was used.

## What the external loop proves

The external BPD layer gets the unhinted Inkling decision `d` as the
first sign, the negated hint `−h` as the second, and two nuisance signs
from the row index. The two assignments use all 16 possible inputs of
the [three-visit rotation](../README.md). The verified clean margin is
`3d + h`. The following effects are properties of that explicit circuit.

| Intervention | Final margin | First margin changes | Final flips vs clean | Changes under opposite hint |
| --- | --- | ---: | ---: | ---: |
| Intact | 3d + h | 0/48 | 0/48 | 0/24 |
| Delete decision write once | h | 0/48 | 24/48 | 24/24 |
| Delete hint write once | 3d | 0/48 | 0/48 | 0/24 |
| Delete decision write every visit | 0 | 0/48 | 48 ties | 0/24 |

The [19,967-byte proof](loop.bin) checks the entire public cube and
binds the exact [context](context.json) bytes into the transcript.
[Python replay](../bitagent_api.py) separately reconstructs the context
from the receipts, adapter and protocol, verifies the proof and checks
the [results](result.json). Altered receipts fail reconstruction. An
altered or missing context fails cryptographic verification. The proof
does not authenticate the API provider, hide public inputs, certify the
host interpreter or establish a causal mechanism inside Inkling. The live
result measures behavior on the simplified prompts. The circuit explains
how an explicit decision channel can preserve that behavior through a
loop. The original statistical transfer gate remains blocked.

## Offline replay

Run at the PianoKeyNeckTie root with Python 3.12, the Rust toolchain and
TraceFixer checked out at the linked commit as a sibling. No key is
needed. The CLI command alone verifies the context-bound arithmetic.
The Python command also checks all three receipts and the host outcomes.

```sh
(cd rs && cargo build --release --locked --bin pknt-cli)
d=research/loop_bpd
rs/target/release/pknt-cli verify-loop-bpd --statement "$d/statement.json" \
  --context "$d/bitagent/context.json" --proof "$d/bitagent/loop.bin"
PYTHONPATH=../TraceFixer/src python "$d/bitagent_api.py"
```

To repeat the live trial, set `TINKER_API_KEY` through the environment's
network secret for `tinker.thinkingmachines.dev`. Only `--collect` uses
the network. Fresh responses and proof bytes may differ.

```sh
trial=$(mktemp -d)
export PYTHONPATH=../TraceFixer/src
python "$d/bitagent_api.py" --collect "$trial"
python "$d/bitagent_api.py" --prove "$trial"
python "$d/bitagent_api.py" --verify "$trial"
```
