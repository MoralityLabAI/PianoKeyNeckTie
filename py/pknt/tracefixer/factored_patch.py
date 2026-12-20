"""Stage 0 integer feasibility checks. No proof or empirical claim is emitted."""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt, sqrt
import numpy as np

from pknt.opspec.m0_block import check_headroom
from pknt.tracefixer.quantize_and_bridge import round_half_up_np


def _quant(x, limit):
    if not np.isfinite(x).all() or np.max(np.abs(x)) > limit + 1:
        raise ValueError("nonfinite or oversized quantizer input")
    q = round_half_up_np(x)
    if q.min() < -limit or q.max() > limit:
        raise OverflowError("quantization would require clipping")
    return q


def _product(a, b):
    # Bound the dot product before numpy can wrap its signed int64 accumulator.
    def peak(x):
        return max(abs(int(x.min())), abs(int(x.max())))

    if peak(a) * peak(b) * a.shape[-1] >= 2**63:
        raise OverflowError("dot product exceeds int64 envelope")
    out = a.astype(np.int64, copy=False) @ b.astype(np.int64, copy=False)
    check_headroom(out, "factored matmul")
    return out


def ratio_fp(numer, denom):
    """Ceiling of the Frobenius norm ratio in basis points, with integer sums."""

    def sq(x):
        return int(np.sum(x.astype(object) ** 2))

    a, b = sq(numer), sq(denom)
    if b == 0:
        raise ValueError("undefined norm ratio")
    n = a * 10000**2
    floor = isqrt(n // b)
    return floor + int(floor * floor * b < n)


@dataclass(frozen=True)
class FactoredPatch:
    w8: np.ndarray
    u_q: np.ndarray
    v_q: np.ndarray
    delta: np.ndarray
    s_v: int
    scale: float

    @property
    def shifted(self):
        return self.w8.astype(np.int64) << self.s_v

    def paths(self, h, active, pgd_q12):
        """Return patched, selected, residual and delta-free PGD accumulators.

        Only the fourth result carries an extra 12 fractional bits.
        """
        active = np.asarray(active)
        k = len(self.u_q)
        if (
            active.ndim != 1
            or active.dtype.kind not in "iu"
            or 0 not in active
            or active.min() < 0
            or active.max() >= k
            or np.unique(active).size != len(active)
        ):
            raise ValueError("active set must include the repair exactly once")
        if h.ndim != 2 or h.dtype != np.int16 or pgd_q12.shape != (k,) or pgd_q12.dtype != np.int16:
            raise ValueError("expected int16 h and a carried Q12 PGD row")
        coeff = _product(h, self.v_q.T)
        repair = _product(coeff[:, :1], self.u_q[:1])
        base = _product(h, self.shifted.T) + repair
        check_headroom(base, "patched base")
        selected = _product(coeff[:, active], self.u_q[active])
        residual = _product(h, self.delta.T)
        mask = pgd_q12.astype(np.int64)
        mask[active] = 4096
        if int(np.abs(coeff).max()) * int(np.abs(mask).max()) > 2**50:
            raise OverflowError("PGD coefficient headroom")
        ablated_q12 = _product(coeff * mask, self.u_q)
        return base, selected, residual, ablated_q12


def factor_patch(w_orig, u, v, u_fix, v_fix, alpha=80.0, s_v=10):
    """U and V contain the pinned component zero from the TraceFixer cache."""
    w, u, v, u_fix, v_fix = [np.asarray(x, dtype=np.float64) for x in (w_orig, u, v, u_fix, v_fix)]
    if (
        s_v not in (10, 12)
        or w.ndim != 2
        or u.ndim != 2
        or v.ndim != 2
        or len(u) < 2
        or len(u) != len(v)
        or w.shape != (u.shape[1], v.shape[1])
        or u_fix.shape != u.shape[1:]
        or v_fix.shape != v.shape[1:]
        or not all(np.isfinite(a).all() for a in (w, u, v, u_fix, v_fix))
        or not np.isfinite(alpha)
        or not np.any(w)
    ):
        raise ValueError("invalid base, factors or shift")
    if not np.allclose(np.outer(u[0], v[0]), alpha * np.outer(u_fix, v_fix), atol=1e-7, rtol=1e-5):
        raise ValueError("slot zero does not match the dev repair")
    scale = 127.0 / float(np.max(np.abs(w)))
    w8 = _quant(w * scale, 127).astype(np.int8)
    fscale = sqrt(scale * (1 << s_v))
    uq = _quant(u * fscale, 32767).astype(np.int16)
    vq = _quant(v * fscale, 32767).astype(np.int16)
    # No c=0 in the base identity. It enters both model paths explicitly.
    approx = _product(uq[1:].T, vq[1:])
    delta = (w8.astype(np.int64) << s_v) - approx
    if np.abs(delta).max() >= 1 << 19:
        raise OverflowError("R1-Delta exceeds the layer-24 limb range")
    return FactoredPatch(w8, uq, vq, delta.astype(np.int32), s_v, scale)


def measure(patch, selected, residual):
    def norm16(x):
        y = (x + 32768) >> 16
        if np.abs(y).max() >= 32768:
            raise OverflowError("norm rescale outside signed range")
        return y

    return {
        "r1_fp": ratio_fp(patch.delta, patch.shifted),
        "i2b_fp": ratio_fp(norm16(residual), norm16(selected)),
    }
