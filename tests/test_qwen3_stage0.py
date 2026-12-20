"""Numerical controls for the stage-0 reference. No checkpoint access."""

from collections import Counter
import numpy as np
import pytest

from pknt.tracefixer.factored_patch import factor_patch, ratio_fp
from pknt.tracefixer.qwen3_stage0 import capture, cached_inputs, decision_paths, quantized_layers
from pknt.tracefixer.qwen3_suffix_fp import (
    Q,
    Layer,
    Linear,
    Prefix,
    _tables,
    attention,
    kv_budget,
    q12,
    rotate,
    suffix,
)


def test_factored_patch_separate_from_base_and_pgd():
    w = np.eye(2) * 0.125
    u = np.array([[1.0, 0.0], [0.25, 0.0], [0.0, 0.25]])
    v = np.array([[0.0, 1.0], [0.5, 0.0], [0.0, 0.5]])
    patch = factor_patch(w, u, v, u[0], v[0], alpha=1.0)
    assert np.array_equal(patch.w8, 127 * np.eye(2))
    uq, vq = patch.u_q.astype(np.int64), patch.v_q.astype(np.int64)
    np.testing.assert_array_equal(uq[1:].T @ vq[1:] + patch.delta, patch.shifted)
    h = np.array([[100, -77], [-40, 1]], dtype=np.int16)
    pgd = np.array([-42, 99, 2048], dtype=np.int16)
    base, s, delta, abl = patch.paths(h, [0, 1], pgd)
    coeff = h @ vq.T
    np.testing.assert_array_equal(base, h @ patch.shifted.T + coeff[:, 0:1] @ uq[:1])
    np.testing.assert_array_equal(base, coeff @ uq + delta)
    np.testing.assert_array_equal(abl, Q * s + 2048 * coeff[:, 2:] @ uq[2:])
    a, b, metrics = decision_paths(patch, h.astype(float) / 1024, [0, 1], pgd)
    assert a.shape == b.shape == h.shape and metrics["i2b_fp"] >= 0
    assert ratio_fp(np.array([1]), np.array([3])) == 3334
    with pytest.raises(ValueError):
        patch.paths(h, [1], pgd)
    with pytest.raises(ValueError):
        factor_patch(w, u, v, u[0], v[0], alpha=80.0)


def test_gqa_prefix_current_token_and_negative_tie():
    events = Counter()
    q = np.zeros((4, 2), dtype=np.int64)
    k = np.zeros((2, 2), dtype=np.int64)
    v = np.array([[0, 4], [8, -2]])
    past = np.array([[[-3, 0]], [[2, -5]]])
    prefix = Prefix(np.zeros_like(past), past, 1, np.array([Q, Q]), np.zeros(2, dtype=int))
    exp = _tables(1e-6)[2]
    y = attention(q, k, v, prefix, exp, events)
    np.testing.assert_array_equal(y, [-1, 2, -1, 2, 5, -3, 5, -3])
    np.testing.assert_array_equal(rotate(v, prefix.sin, prefix.cos, events), [[-4, 0], [2, 8]])
    with pytest.raises(ValueError):
        attention(q, k, v, Prefix(prefix.k, prefix.v, 2, prefix.cos, prefix.sin), exp, events)
    assert kv_budget(72, 1024)["elements"] == 452984832
    assert kv_budget(864, 1024)["min_codeword_bytes"] == 256 * (1 << 30)


def test_zero_suffix_has_exact_signed_margin_and_complete_taps(tmp_path):
    g = np.full(4, Q)
    z = Linear.quantize(np.zeros((4, 4)))
    layer = Layer(g, g, g, g, z, z, z, z, z, z, z)
    empty = np.zeros((1, 0, 4), dtype=np.int16)
    prefix = Prefix(empty, empty, 0, g, np.zeros_like(g))
    x = np.array([Q, -Q, Q, -Q])
    taps, m = suffix(x, [layer] * 3, [prefix] * 3, g, x, 1e-6)
    assert m == 4 * Q**2
    assert list(taps) == [
        "l25_attn",
        "l25_mlp",
        "l26_attn",
        "l26_mlp",
        "l27_attn",
        "l27_mlp",
        "final_norm",
    ]
    for y in taps.values():
        np.testing.assert_array_equal(x, y)
    with pytest.raises(FileNotFoundError, match="missing private inputs"):
        cached_inputs(tmp_path)


def test_native_qwen3_hook_on_random_tiny_cpu_model():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(52)
    cfg = transformers.Qwen3Config(
        vocab_size=32,
        num_hidden_layers=4,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        rms_norm_eps=1e-6,
        attn_implementation="eager",
        max_position_embeddings=64,
    )
    core = transformers.Qwen3Model(cfg).eval()
    events = Counter()
    ids = torch.tensor([[1, 2, 7, 3, 9]])
    mid, h, ps, last = capture(core, ids, events)
    assert len(ps) == 3 and all(p.k.shape == (2, 4, 4) and p.position == 4 for p in ps)
    with torch.no_grad():
        native = core(input_ids=ids, output_hidden_states=True, use_cache=False)
    start = mid + core.layers[0].mlp.down_proj.weight.detach().numpy() @ h
    np.testing.assert_allclose(start, native.hidden_states[1][0, -1].numpy(), atol=1e-7)
    np.testing.assert_allclose(last, native.last_hidden_state[0, -1].numpy(), atol=1e-7)
    blocks, gamma = quantized_layers(core, events)
    w = np.arange(16, dtype=np.int64)
    taps, margin = suffix(q12(start, events, "z"), blocks, ps, gamma, w, cfg.rms_norm_eps, events)
    assert margin == int(taps["final_norm"] @ w)
    assert all(x.shape == (16,) for x in taps.values())
