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

## Run from a Git checkout

The [launcher](../../run_local.py) works directly in a clone of
`research/bitagent-loop-probe`. It verifies the [pinned BPD and TraceFixer
sources](../../third_party/bitagent_loop_probe/README.md) included here and
replays the saved Inky receipt offline. No handoff ZIP, sibling repositories
or hosted API key are required.

Use Python 3.12 with a CUDA build of PyTorch that supports BF16 on your
GPU. The CPU fixture ran with PyTorch 2.9.1. With PyTorch installed,
run these commands from the repository root.

```sh
python -m pip install "transformers==4.57.3" safetensors tokenizers
python run_local.py --fixture
```

The optional fixture writes `cpu.json`. For the trained run, the launcher
looks for the pinned [Nanbeige4.3-3B base snapshot](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12)
in the local Hugging Face cache. Set `NANBEIGE_LOCAL` or pass
`--snapshot /path/to/snapshot` to select another directory. It checks
the [12 pinned files](nanbeige43.json) before loading any weights.

Check the local GPU scheduler and available memory. The two BF16 shards
total 8.34 GB. Allow additional VRAM for activations, and enough host memory
for a sequential FP32 reference run with roughly 16.7 GB of parameters.
The runner loads pinned safetensors and `tokenizer.json` directly, with no
execution of checkpoint Python. The canonical TraceFixer prompt is used
as-is without extra BOS or chat formatting. This compares wrapper readouts
at a validated continuation boundary. Equivalence to a provider's native
serving path remains untested.

```sh
python run_local.py
```

Success writes `gpu.json` with status `CHECKPOINT_DEVELOPMENT_ONLY`. Both modes
refuse to overwrite receipts. Use `--out` to specify a fresh filename.
A failed pin, tokenizer, order, dose or parity check raises an error.
Preserve the error and inputs for diagnosis. The receipt is a local, content-addressed record. It cannot
supply evidence of an Inkling hidden-state edit. Confirmation would require
a separately designed experiment with independent development roots and
[EvalMath](https://github.com/MoralityLabAI/EvalMath/tree/641088594873f15eb01d3880449c56867b6d788a/skills/evalmath-mechinterp-power)
resolution planning before any broad sweep.
