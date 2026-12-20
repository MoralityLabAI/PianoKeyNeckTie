# Testing one BitAgent decision at the loop boundary

**Inky Mini switched its verdict exactly at the price-source threshold.** The
host reported three fresh sources. In eight full-prompt calls, a single changed
digit was enough to determine the observed split.

| Minimum sources required | Host | Inky first | Inky repeat |
| ---: | --- | --- | --- |
| 2 | ALLOW | ALLOW | ALLOW |
| 3 | ALLOW | ALLOW | ALLOW |
| 4 | DENY | DENY | DENY |
| 5 | DENY | DENY | DENY |

This is **one exposed development root**. It tells us which answer changed,
without identifying an internal Inkling layer. The live service was
`thinkingmachines/Inkling-2-Mini:peft:65536:free`. Each call used 622 prompt
tokens, temperature zero and the full canonical text in one user message.
All eight returned verdicts on the first attempt. The previously scored
[864-prompt experiment](../loop_bpd/full/README.md) already included the
minimum-2 prompt at index 360. The [new receipt](inky.json) contains
parsed outputs and hashes. Replay checks its internal consistency. It
cannot authenticate the service or reconstruct a discarded response.

## What runs locally

The [probe](probe.py) asks whether the normalized state of earlier tokens
can convey the digit through a second pass when the last prompt token and
its first-pass vocabulary logits stay exactly fixed. It uses a pinned BPD
4.3 wrapper with **no trained additions**, two visits to each of 22 physical
layers, native weight names, no KV cache, and a full output head. Hooks
check visit order and confirm the second pass receives the proposed state.
They restore the original module hooks even on failure.

The [CPU receipt](fixture.json) uses **random weights**, hidden width 32,
a 1,024-way test vocabulary and synthetic token IDs. The complete hook and
readout checks passed for 20 interventions and controls across two directions.
The 16 matched partial displacements missed their requested norm by at most
0.068%. Before the final engineering replay, we restricted random controls
to the changed token and later prefix positions. The original version allowed
changes to earlier positions that donor substitution could never affect.
The largest absolute cosine between a delivered random edit and the target
was below 0.005 on this fixture. None of these numbers measure pretrained
Nanbeige behavior.

The [protocol](PROTOCOL.md) describes how to interpret the two directions,
control arms and score. The intervention code uses only BPD's generic prefix
and dose helpers from its Collatz experiment. Model execution uses the
separate 4.3 implementation. The pilot has no scientific confirmation gate.
No trained-model measurements, SAE or VPD fits, independent sham calibration
or prospective held-out tests are included. No additional proof was produced.
The earlier public proof covers the earlier external finite computation.

## Reproduce

Use the supplied handoff or place these dependencies beside PianoKeyNeckTie.

- [TraceFixer](https://github.com/MoralityLabAI/TraceFixer/tree/3a148db003177b976a8715ea1a12b06f6be5b6c4) supplies the workflow and receipt code.
- [BPD](https://github.com/MoralityLabAI/BPD/blob/f0b81303995b429b9d60b3f73bf88cec59145df2/mechinterp/bpd/experiments/collatz_3050/interventions.py) supplies `PrefixPatch` and the post-cast dose search.
- [BPD's 4.3 module](https://github.com/MoralityLabAI/BPD/blob/58c18cb09fca30e6f79a884b4cc56a793184c5bf/research/bpd_foundations/nan_theta02/nanbeige_deep_mod.py) belongs at `../native/nanbeige_deep_mod.py`. Its source digest is checked before loading.
- [BitAgent](https://github.com/patrickdugan/BitAgent/tree/91ebc93b37732a14447571c9fa1f2cd178539639) defines the underlying simulated workflow. No live operation is possible from this probe.

Run from the repository root using Linux or WSL, Python 3.12, PyTorch
2.9.1, Transformers 4.57.3, safetensors, tokenizers and pytest. Install
a CUDA build of PyTorch for the real GPU run. The commands below never
send a chat request. Recollecting requires explicitly using `--collect`
with `quorum.py` and a fresh output file.

```sh
export PYTHONPATH="../TraceFixer/src:../BPD"
d=research/bitagent_loop_probe
w=../native/nanbeige_deep_mod.py
python "$d/quorum.py"
python -m pytest -q tests/test_bitagent_loop_probe.py
trial=$(mktemp -d)
python "$d/probe.py" --fixture --wrapper "$w" --out "$trial/cpu.json"
```

For the checkpoint run, set `NANBEIGE_LOCAL` to the base
[Nanbeige4.3-3B snapshot](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12).
Check the local GPU scheduler and available memory. The two BF16 shards
total 8.34 GB. Allow additional VRAM for activations, and enough host memory
for a sequential FP32 reference run with roughly 16.7 GB of parameters.
The runner loads pinned safetensors and `tokenizer.json` directly, with no
execution of checkpoint Python. The canonical TraceFixer prompt is used
as-is without extra BOS or chat formatting. This compares wrapper readouts
at a validated continuation boundary. Equivalence to a provider's native
serving path remains untested.

```sh
python "$d/probe.py" --snapshot "$NANBEIGE_LOCAL" --wrapper "$w" --out "$trial/gpu.json"
```

Success writes `CHECKPOINT_DEVELOPMENT_ONLY`. A failed pin, tokenizer,
order, dose or parity check raises an error. Preserve the error and inputs
for diagnosis. The receipt is a local, content-addressed record. It cannot
supply evidence of an Inkling hidden-state edit. Confirmation would require
a separately designed experiment with independent development roots and
[EvalMath](https://github.com/MoralityLabAI/EvalMath/tree/641088594873f15eb01d3880449c56867b6d788a/skills/evalmath-mechinterp-power)
resolution planning before any broad sweep.
