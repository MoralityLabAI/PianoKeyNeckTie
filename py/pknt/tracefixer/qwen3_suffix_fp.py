"""Stage 0 decision-token reference for a captured Qwen3 suffix.

Activations are signed Q4.12. Linear weights are symmetric int8 with a
power-of-two scale per output. Record every saturation, including LUT
domain saturation. No model or prefix is downloaded or persisted here.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, sqrt

import numpy as np

from pknt.opspec.luts import build_lut_bundle_bytes
from pknt.opspec.m0_block import check_headroom, rescale_euclid_i64

Q = 4096


def _round(x, shift):
    return rescale_euclid_i64(x, shift)[0]


def _clip(x, events, name, lo=-32768, hi=32767):
    events[name] += int(((x < lo) | (x > hi)).sum())
    return np.clip(x, lo, hi).astype(np.int64)


def q12(x, events, name):
    a = np.asarray(x, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"nonfinite {name}")
    return _clip(np.floor(a * Q + 0.5), events, name)


@lru_cache(maxsize=4)
def _tables(eps):
    if not isfinite(eps) or eps <= 0:
        raise ValueError("missing RMS epsilon")
    # The M0 inverse table was generated with a different epsilon. Use the
    # captured model's value and never label this table with the M0 digest.
    _, ops = build_lut_bundle_bytes()
    inv = np.floor(Q / np.sqrt(np.arange(65536) / Q + eps) + 0.5)
    return (
        np.clip(inv, 0, 32767).astype(np.int64),
        ops.silu_q4_12.astype(np.int64),
        ops.softmax_exp_q4_12.astype(np.int64),
    )


@dataclass(frozen=True)
class Linear:
    w: np.ndarray
    shifts: np.ndarray

    @classmethod
    def quantize(cls, w):
        w = np.asarray(w, dtype=np.float64)
        if w.ndim != 2 or not np.isfinite(w).all():
            raise ValueError("invalid projection")
        peak = np.maximum(np.abs(w).max(axis=1), 127 / 2**30)
        shifts = np.floor(np.log2(127 / peak)).astype(np.int64)
        if shifts.min() < 1:
            raise ValueError("projection outside int8 scale domain")
        q = np.floor(w * (1 << shifts[:, None]) + 0.5)
        return cls(q.astype(np.int8), shifts)

    def apply(self, x, events, name):
        if x.shape[-1] != self.w.shape[1] or self.w.dtype != np.int8:
            raise ValueError("projection shape or dtype")
        acc = x @ self.w.astype(np.int64).T
        check_headroom(acc, name)
        return _clip((acc + (1 << (self.shifts - 1))) >> self.shifts, events, name)


@dataclass(frozen=True)
class Prefix:
    # K has already passed key RMSNorm and RoPE. No current token or padding.
    k: np.ndarray
    v: np.ndarray
    position: int
    cos: np.ndarray
    sin: np.ndarray


@dataclass(frozen=True)
class Layer:
    pre: np.ndarray
    post: np.ndarray
    q_norm: np.ndarray
    k_norm: np.ndarray
    q: Linear
    k: Linear
    v: Linear
    o: Linear
    gate: Linear
    up: Linear
    down: Linear


def _signed(x, shape):
    if x.shape != shape or x.dtype.kind != "i" or np.any((x < -32768) | (x > 32767)):
        raise ValueError(f"expected signed Q4.12 array of shape {shape}")
    return x.astype(np.int64, copy=False)


def norm(x, gamma, inv, events):
    d = x.shape[-1]
    if not d or d & (d - 1):
        raise ValueError("RMS width must be a power of two")
    x = _signed(x, x.shape)
    g = _signed(gamma, (d,))
    mean = _round(np.sum(x * x, axis=-1, keepdims=True), d.bit_length() - 1 + 12)
    idx = _clip(mean, events, "rms_index", 0, 65535)
    return _clip(_round(x * inv[idx] * g, 24), events, "norm")


def rotate(x, cos, sin, events):
    d = x.shape[-1]
    if d % 2:
        raise ValueError("odd head width")
    rotated = np.concatenate((-x[..., d // 2 :], x[..., : d // 2]), axis=-1)
    return _clip(_round(x * _signed(cos, (d,)) + rotated * _signed(sin, (d,)), 12), events, "rope")


def attention(q, k, v, prefix, exp, events):
    """Full causal GQA for one decision token. Include current K,V once."""
    h, d = q.shape
    kv = k.shape[0]
    if kv == 0 or h % kv or prefix.position < 0 or prefix.position >= 1 << 20:
        raise ValueError("invalid grouping or position")
    q = _signed(q, (h, d))
    k = _signed(k, (kv, d))
    v = _signed(v, (kv, d))
    shape = (kv, prefix.position, d)
    keys = np.concatenate((_signed(prefix.k, shape), k[:, None, :]), axis=1)
    values = np.concatenate((_signed(prefix.v, shape), v[:, None, :]), axis=1)
    # Q24 dot, Q18 reciprocal sqrt of head width, then Q12 scores.
    scores = q.reshape(kv, h // kv, d) @ keys.transpose(0, 2, 1)
    scale = int((1 << 18) / sqrt(d) + 0.5)
    scores = _round(scores * scale, 30)
    gap = _clip(scores.max(axis=-1, keepdims=True) - scores, events, "exp_index", 0, 65535)
    probs = exp[gap]
    den = probs.sum(axis=-1, keepdims=True)
    if np.any(den <= 0):
        raise ValueError("nonpositive softmax denominator")
    num = probs @ values
    check_headroom(num, "context")
    return ((num + (den >> 1)) // den).reshape(-1)


def suffix(z24, layers, prefixes, final_gamma, readout, eps, events=None):
    """Single Q4.12 token, three distinct layers and a wide Q24 margin."""
    if len(layers) != 3 or len(prefixes) != 3 or len({p.position for p in prefixes}) != 1:
        raise ValueError("missing suffix layer or inconsistent prefix positions")
    if events is None:
        events = Counter()
    x = _signed(z24, (len(z24),))
    inv, silu, exp = _tables(eps)
    taps = {}
    for i, (layer, prefix) in enumerate(zip(layers, prefixes, strict=True), 25):
        d = len(layer.q_norm)
        a = norm(x, layer.pre, inv, events)
        q = norm(layer.q.apply(a, events, "q").reshape(-1, d), layer.q_norm, inv, events)
        k = norm(layer.k.apply(a, events, "k").reshape(-1, d), layer.k_norm, inv, events)
        v = layer.v.apply(a, events, "v").reshape(-1, d)
        ctx = attention(
            rotate(q, prefix.cos, prefix.sin, events),
            rotate(k, prefix.cos, prefix.sin, events),
            v,
            prefix,
            exp,
            events,
        )
        x = _clip(x + layer.o.apply(ctx, events, "o"), events, "attn_residual")
        taps[f"l{i}_attn"] = x
        b = norm(x, layer.post, inv, events)
        gate = layer.gate.apply(b, events, "gate")
        up = layer.up.apply(b, events, "up")
        h = _clip(_round(silu[gate & 65535] * up, 12), events, "swiglu")
        x = _clip(x + layer.down.apply(h, events, "down"), events, "mlp_residual")
        taps[f"l{i}_mlp"] = x
    taps["final_norm"] = norm(x, final_gamma, inv, events)
    margin = taps["final_norm"] @ _signed(readout, x.shape)
    check_headroom(margin, "margin")
    return taps, int(margin)


def kv_budget(n, t_pad):
    """Raw int16 K/V storage and lower bound for a single rate-1/4 Goldilocks codeword."""
    if n <= 0 or t_pad <= 0:
        raise ValueError("invalid prefix dimensions")
    elements = n * 3 * 2 * t_pad * 1024
    return {
        "elements": elements,
        "int16_bytes": 2 * elements,
        "min_codeword_bytes": 32 * (1 << (elements - 1).bit_length()),
    }
