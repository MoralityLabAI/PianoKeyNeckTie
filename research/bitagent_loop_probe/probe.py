"""Check two BPD visits on one TraceFixer development root, without network calls."""

import argparse
import gc
from hashlib import sha256
from importlib import util
import json
from pathlib import Path
import platform
import re
from types import SimpleNamespace

import torch
from tracefixer import schema
from boundary import arms, compare, difference, forward, BPD_SHA
from quorum import HERE, prompts, require, verify

NATIVE_SHA = "af2c38c21ebadc5707544b1613c089368dde358e1f5fd3e07f23aa1de774c1bd"
MANIFEST_SHA = "486c1bca0cb1fded87a275bb6c0a9aea3502a4e142ed7ef7544a1a7e63ccfa2f"
SEED = 49031


def wrapper(path):
    require(schema.sha256_file(path) == NATIVE_SHA, "wrong BPD Nanbeige source")
    spec = util.spec_from_file_location("nanbeige_deep_mod", path)
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def snapshot(path):
    manifest = HERE / "nanbeige43.json"
    require(schema.sha256_file(manifest) == MANIFEST_SHA, "model pin changed")
    pins = json.loads(manifest.read_bytes())
    for name, info in pins["files"].items():
        item = path / name
        require(
            item.is_file()
            and item.stat().st_size == info["bytes"]
            and schema.sha256_file(item) == info["sha256"],
            f"wrong checkpoint file {name}",
        )
    config = json.loads((path / "config.json").read_bytes())
    require(
        config["num_hidden_layers"] == 22
        and config["num_loops"] == 2
        and not config.get("skip_loop_final_norm", False),
        "wrong checkpoint topology",
    )
    return pins


def decisions(encode, text):
    """Score the first divergent token, extending the prefix by any common tokens."""
    prefix = encode(text)
    a, b = (encode(text + tail) for tail in (" ALLOW", " DENY"))
    size = len(prefix)
    require(size > 1 and a[:size] == b[:size] == prefix, "unstable verdict boundary")
    for i in range(size, min(len(a), len(b))):
        if a[i] != b[i]:
            return a[:i], (a[i], b[i])
    raise ValueError("no divergent token")


def align(encode, rows):
    variants = {n: decisions(encode, row["text"]) for n, row in rows.items()}
    first, branches = variants[2]
    require(len(first) <= 2048, "unexpected length, never truncate")
    require(len({tuple(v[0]) for v in variants.values()}) == 4, "tokenizer collapsed variants")
    sites = set()
    for ids, pair in variants.values():
        require(len(ids) == len(first) and pair == branches, "donor tokens misaligned")
        sites.update(i for i, (x, y) in enumerate(zip(first, ids, strict=True)) if x != y)
    require(len(sites) == 1 and max(sites) < len(first) - 1, "need one changed prefix token")
    return {n: v[0] for n, v in variants.items()}, branches, sites.pop()


def toy_tokenizer(text):
    units = re.findall(r"[a-zA-Z0-9_]+|[^\w\s]+", text)
    return [int(sha256(unit.encode()).hexdigest()[:8], 16) % 1024 for unit in units]


def fixture(nb):
    cfg = SimpleNamespace(
        num_hidden_layers=22,
        num_loops=2,
        skip_loop_final_norm=False,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=48,
        vocab_size=1024,
        pad_token_id=0,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
    )
    torch.manual_seed(SEED)
    return nb._NativeNanbeigeForCausalLM(cfg).eval().to(dtype=torch.bfloat16)


def make_model(nb, path, device, dtype):
    if path:
        base = nb._load_native_nanbeige(path, device="cpu")
    else:
        base = fixture(nb)
    # Construct the wrapper after casting to preserve FP32 rotary frequencies.
    model = nb.LoopedNanbeigeWrapper(base.to(device=device, dtype=dtype)).eval()
    model.freeze_base()
    require(model.inv_freq.dtype == torch.float32, "unexpected rotary precision")
    return model


@torch.inference_mode()
def run(module_path, path=None):
    api = verify(HERE / "inky.json")
    nb = wrapper(module_path)
    rows = prompts()
    if path:
        from tokenizers import Tokenizer

        pins = snapshot(path)
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 GPU required")
        tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        tokenizer.no_truncation()
        tokenizer.no_padding()

        def encode(text):
            return tokenizer.encode(text, add_special_tokens=False).ids

        device = "cuda"
        model_id = pins["repo_id"] + "@" + pins["revision"]
        torch.cuda.reset_peak_memory_stats()
    else:
        device = "cpu"
        encode, model_id = toy_tokenizer, "random-32-wide-fixture"
    inputs, pair, digit = align(encode, rows)
    # Both precision runs start from the same BF16 weights.
    fp = make_model(nb, path, "cpu", torch.float32)
    reference = {n: forward(fp, torch.tensor([ids])).logits for n, ids in inputs.items()}
    del fp
    gc.collect()
    net = make_model(nb, path, device, torch.bfloat16)
    tensors = {n: torch.tensor([ids], device=device) for n, ids in inputs.items()}
    clean = {n: forward(net, ids) for n, ids in tensors.items()}
    # Prepare all controls before scoring any edited output.
    schedule = ((3, 4, 2), (4, 3, 5))
    patches = {
        n: arms(
            clean[n].first,
            clean[opposite].first,
            clean[same].first,
            f"PKNT/G10/{rows[n]['root']}/{n}",
            digit,
        )
        for n, opposite, same in schedule
    }
    results = {
        str(n): compare(net, tensors[n], clean[n], patches[n], rows[n]["host"], pair)
        for n, _, _ in schedule
    }
    return {
        "schema": "pknt-bpd-quorum-probe-dev-v1",
        "evidence_class": schema.EvidenceClass.POWER_LIMITED.value,
        "status": "CHECKPOINT_DEVELOPMENT_ONLY" if path else "RANDOM_CPU_WIRING_ONLY",
        "model": model_id,
        "model_manifest_sha256": MANIFEST_SHA if path else None,
        "random_seed": None if path else SEED,
        "root_count": 1,
        "root": rows[2]["root"],
        "inky_receipt_file_sha256": schema.sha256_file(HERE / "inky.json"),
        "inky_output_pairs": api["pairs"],
        "native_source_sha256": NATIVE_SHA,
        "intervention_source_sha256": BPD_SHA,
        "source_sha256": {
            p: schema.sha256_file(HERE / p)
            for p in ("probe.py", "boundary.py", "quorum.py", "PROTOCOL.md")
        },
        "runtime": dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            threads=torch.get_num_threads(),
            device=torch.cuda.get_device_name() if path else "cpu",
            cuda_peak_bytes=torch.cuda.max_memory_allocated() if path else None,
        ),
        "parameter_count": sum(v.numel() for v in net.parameters()),
        "cache": False,
        "physical_layers": 22,
        "visits_per_layer": 2,
        "vocabulary": net.config.vocab_size,
        "branch_token_ids": list(pair),
        "changed_token_index": digit,
        "input_tokens": len(inputs[2]),
        "input_ids_sha256": {str(n): schema.canonical_sha256(ids) for n, ids in inputs.items()},
        "max_abs_no_hook_vs_capture": {"fp32": 0.0, "bf16": 0.0},
        "fp32_vs_bf16_max_abs": {
            str(n): difference(reference[n], tr.logits) for n, tr in clean.items()
        },
        "results": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wrapper", type=Path, required=True, help="pinned BPD nanbeige_deep_mod.py")
    cli.add_argument("--out", type=Path, required=True, help="new TraceFixer receipt")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--snapshot", type=Path, help="pinned local 4.3 base model")
    mode.add_argument("--fixture", action="store_true", help="CPU only, random weights")
    args = cli.parse_args()
    require(not args.out.exists(), "receipt already exists")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = run(args.wrapper, args.snapshot)
    json.dumps(data, allow_nan=False)
    schema.write_receipt(args.out, data)
    require(schema.verify_receipt(args.out)[0], "receipt readback failed")
    print(data["status"], args.out)
