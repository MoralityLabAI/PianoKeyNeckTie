# Offline dependencies for the BitAgent loop probe

The [launcher](../../run_local.py) checks [SHA256SUMS](SHA256SUMS) before
loading these files. They are verbatim excerpts from two MIT-licensed
repositories. Their import paths apply only to the probe subprocesses.

| Local source | Upstream revision | Purpose |
| --- | --- | --- |
| `BPD/mechinterp/` | [BPD f0b8130](https://github.com/MoralityLabAI/BPD/tree/f0b81303995b429b9d60b3f73bf88cec59145df2/mechinterp/bpd/experiments/collatz_3050) | Prefix edits and post-cast dose matching |
| `BPD/nanbeige_deep_mod.py` | [BPD 58c18cb](https://github.com/MoralityLabAI/BPD/blob/58c18cb09fca30e6f79a884b4cc56a793184c5bf/research/bpd_foundations/nan_theta02/nanbeige_deep_mod.py) | Nanbeige 4.3 model loader and recurrent wrapper |
| `TraceFixer/src/tracefixer/` | [TraceFixer 3a148db](https://github.com/MoralityLabAI/TraceFixer/tree/3a148db003177b976a8715ea1a12b06f6be5b6c4/src/tracefixer) | Deterministic [BitAgent](https://github.com/patrickdugan/BitAgent/tree/91ebc93b37732a14447571c9fa1f2cd178539639) host, rendering and receipts |

See the [BPD license](BPD/LICENSE) and [TraceFixer license](TraceFixer/LICENSE).
The subsets cover the [two-pass probe](../../research/bitagent_loop_probe/README.md).
The earlier 864-prompt BPD proof replay needs the full dependencies in its
[own instructions](../../research/loop_bpd/full/README.md#offline-replay).
