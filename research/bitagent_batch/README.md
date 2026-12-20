# BitAgent CPU trial and Qwen3 feasibility gate

See the [report](../../reports/BITAGENT_TRACEFIXER_ZK_PROOF_SUITE_REPORT.md)
for measured comparisons. The published artifacts remain the v0.2 suite.

## Reproduce on CPU

Start at the repository root. Use a clean Python environment with
`python -m pip install -e '.[dev,stage0]'` for all tests including the tiny
random Qwen3 model. The benchmark script itself only needs the core Python
package. Measurements used four CPUs, 16 GiB host memory, Rust 1.100.1,
Python 3.12.14 and NumPy 2.5.5. Reruns depend on machine load and hardware.

```sh
export RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
(cd rs && cargo build --release --locked --bin pknt-cli && cargo test --release --locked)
bin="$PWD/rs/target/release/pknt-cli"
suite=artifacts/bitagent_tracefixer_zk_suite
for run in 1 2 3
do
  "$bin" verify-bitagent-suite --suite-dir "$suite"
done
pytest -v tests/
ruff check --select F py/ tests/ research/
python -m pknt.bw0.harness verify --fixture-dir tests/fixtures/m0_swiglu_1l \
  --opspec specs/zk_opspec_v0_1.toml --rust-bin "$bin"
trial=$(mktemp -d)
python research/bitagent_batch/benchmark.py "$bin" "$trial/small.json"
python research/bitagent_batch/benchmark.py "$bin" "$trial/shape.json" --full
```

For the original baseline, use a second CLI built from `6cb620d`
with the same Cargo flags and environment. Supply that binary to the
three published-suite verifications and the small benchmark. The serial
v0.2.1 receipt records the intermediate build before parallel verification.
Compare the CLI's `total_verify_ms` and sum of `flows[].proof_bytes`.
The test harness reuses the same static tensors and checks one static
root and one PGD bank root. It generates each dynamic tensor independently.
The small profile uses 12 × 72 and 1 × 864 rows with widths 32 and 64
and rank 8. The optional larger profile uses one 72-row and one 864-row
case at widths 1,024 and 3,072 with rank 64. Neither profile establishes
corpus partitioning, real model quality or real suite size.

## Re-prove from a private TraceFixer cache

Use a private writable copy of the original run directory as `RUN_DIR`.
The driver writes an updated stage 08 receipt there. It requires the
layer 24 capture and VPD NPZ files, `lm_head_auth.npz`,
`baseline_margins.npz`, `h_final_fixed.npy`, the stage 01–07 receipts and
`otc_manifest.json`. Keep the generated tensor directory private. Use
a new destination so the original publication stays intact.

```sh
trial=$(mktemp -d)
python -m pknt.tracefixer.bitagent_quantize_and_prove \
  --run-dir "$RUN_DIR" --layer 24 --fixtures-root "$trial/private" \
  --suite-out-dir "$trial/suite" --pknt-cli "$bin"
mkdir "$trial/suite/receipts"
cp "$RUN_DIR"/0[1-8]_*_receipt.json "$RUN_DIR"/otc_manifest.json "$trial/suite/receipts/"
"$bin" verify-bitagent-suite --suite-dir "$trial/suite"
find "$trial/suite" -type f -printf '%s\n' | awk '{sum+=$1} END {print sum}'
```

Check all 13 expected flow names, signed counts, Python/Rust BW0 parity,
one shared static root and one shared PGD bank root. Count all files under
the suite, including receipts. The release targets are at most 12 MB total
and 2,500 ms standalone. No cached-flow replacement was generated here.

## v0.3 Stage 0

Run the following only inside a `vramorama` CUDA allocation with the
local Qwen3-0.6B safetensors checkpoint. Declare the allowed absolute
logit error before measuring. The runner checks the SHA-256 of the corpus
Parquet, VPD, rank-one repair, readout and repaired final hidden states
against the published receipts. It checks the checkpoint's unmodified
layer 24 down projection against the cached original. It does not establish
the provenance of the rest of the checkpoint. Use the pinned local model.

```sh
python -m pknt.tracefixer.qwen3_stage0 --run-dir "$RUN_DIR" \
  --checkpoint "$QWEN_LOCAL" --max-margin-error "$PREDECLARED_LOGIT_TOLERANCE"
```

The [patch](../../py/pknt/tracefixer/factored_patch.py) uses `s_v = 10`,
excludes slot zero from the base identity and keeps it active in both paths.
The [suffix](../../py/pknt/tracefixer/qwen3_suffix_fp.py) uses Q4.12,
per-row power-of-two int8 projection scales, model-specific RMS epsilon,
per-head Q/K RMSNorm, captured rotary vectors, full prefix plus current
GQA, integer softmax normalization, SiLU and final RMSNorm. The floating
layer 24 residual and dequantized MLP result are added before quantizing
the suffix input. The pre-existing master PGD row is a feasibility control.
A future v0.3 transcript must derive its own challenge. Inspect saturation
counts and the float capture discrepancy. The numeric gate requires R1
below 1,928 basis points, I2b at most 600 basis points, both paths correct
on all 864 rows and both maximum margin errors within the declared limit.

The [corpus receipt](../../artifacts/bitagent_tracefixer_zk_suite/receipts/01_corpus_receipt.json)
reports a maximum length of 634. Padding the prefix to 1,024 gives
`N × 3 × 2 × 1,024 × 1,024` elements. These are planning numbers.

| Rows | Elements | Packed int16 bytes | Single padded rate-1/4 Goldilocks codeword |
| ---: | ---: | ---: | ---: |
| 72 | 452,984,832 | 905,969,664 | 16 GiB |
| 864 | 5,435,817,984 | 10,871,635,968 | 256 GiB |

Even one family exhausts the 16 GiB host budget for that codeword before
working space. A viable design needs measured streaming or chunking and
a verified disjoint 12-family partition of the exact corpus with common
static identity. These estimates do not show that full attention fits.
Stage 0 still needs the real GPU measurements before any Rust suffix work.
