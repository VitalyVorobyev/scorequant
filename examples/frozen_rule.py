"""Independent evaluation of fixed axis-and-sign rules on bounded score laws."""

from __future__ import annotations

from math import log, sqrt

import numpy as np
from numpy.typing import NDArray

import scorequant as sq
from examples._env import example_scale

type Matrix = NDArray[np.float64]
type Labels = NDArray[np.int64]


def _law(case: str) -> tuple[Matrix, Matrix, Labels]:
    # Each signed axis has two equiprobable radii. Exponential tilting
    # of this zero-mean law realizes the atoms as true scores at zero.
    p = 0.02 if case == "rare" else 0.5
    scale = 0.02 if case == "weak" else 1.0
    axes = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, scale], [0.0, -scale]])
    scores = np.repeat(axes, 2, axis=0) * np.tile([1.0, 0.5], 4)[:, None]
    weights = np.repeat([1 - p, p], 4) / 4
    labels = np.repeat([0, 1, 2, 2 if case == "rank loss" else 3], 2)
    return scores, weights, labels


def _moments(scores: Matrix, labels: Labels, k: int) -> tuple[Matrix, Matrix]:
    sums = np.zeros((k, scores.shape[1]))
    np.add.at(sums, labels, scores)
    counts = np.bincount(labels, minlength=k)
    means = sums / np.maximum(counts[:, None], 1)
    return scores.T @ scores / len(scores), sums.T @ means / len(scores)


def _radii(n: int, d: int, k: int, bound: float, delta: float) -> tuple[float, float]:
    """Two-sided operator radii from the frozen-rule theorem."""
    t = bound**2 * sqrt(2 * (d * log(9) + log(4 / delta)) / n)
    return t, 4 * t + bound**2 * min(k / n, 1.0)


def _interval(full: Matrix, retained: Matrix, radii: tuple[float, float]) -> tuple[float, float]:
    f, r = radii
    v = np.linalg.eigvalsh(full)
    if v[0] <= f:
        return 0.0, 1.0
    b = np.linalg.eigvalsh(retained)
    if b[0] + r <= 0:
        return 0.0, 0.0
    low = 0.0 if b[0] <= r else float(np.exp(np.mean(np.log(b - r) - np.log(v + f))))
    high = float(np.exp(np.mean(np.log(b + r) - np.log(v - f))))
    return low, min(1.0, high)


def _loss_radii(
    n: int, d: int, k: int, bound: float, diameter: float, delta: float
) -> tuple[float, float, float]:
    """Full radius, scatter fluctuation and one-sided missing scatter bias."""
    factor = (1 + sqrt(log(2 / delta))) / sqrt(n)
    if d == 1:
        factor = sqrt(log(4 / delta) / (2 * n))
    return bound**2 * factor, diameter**2 * factor, diameter**2 * min(k / n, 1.0) / 4


def _loss_interval(
    full: Matrix, loss: Matrix, radii: tuple[float, float, float], diameter: float
) -> tuple[float, float]:
    """Bracket generalized loss eigenvalues by the frozen scatter theorem."""
    f, g, bias = radii
    v, q = np.linalg.eigh(full)
    w = q.T @ loss @ q
    eye = np.eye(len(v))

    def endpoint(shift: float, numerator: Matrix) -> float:
        scale = 1 / np.sqrt(v + shift)
        fractions = np.linalg.eigvalsh(numerator * scale[:, None] * scale[None, :])
        remaining = np.clip(1 - fractions, 0, 1)
        if remaining.min() == 0:
            return 0.0
        return float(np.exp(np.log(remaining).mean()))

    lower = 0.0
    if v[0] > f:
        # Both dominate population scatter on the same event.
        lower = max(endpoint(-f, w + (g + bias) * eye), endpoint(-f, diameter**2 / 4 * eye))
    return lower, endpoint(f, w - g * eye)


def _axis_interval(full: Matrix, loss: Matrix, counts: Labels, merged: bool) -> tuple[float, float]:
    """Condition on axis counts, exploiting disjoint labels and known support."""
    ends = np.ones(2)
    for j, m in enumerate(counts):
        if not m:
            ends[0] = 0
            continue
        single = merged and j == 1
        f, g, bias = _loss_radii(int(m), 1, 1 if single else 2, 1.0, 2.0 if single else 0.5, 0.025)
        # Within each occupied axis, squared radius lies in [1/4,1].
        v = full[j, j] * counts.sum() / m
        w = loss[j, j] * counts.sum() / m
        cap = 1.0 if single else 1 / 16
        ends[0] *= max(0.0, 1 - min(cap, w + g + bias) / max(0.25, v - 0.75 * f))
        ends[1] *= 1 - max(0.0, w - g) / min(1.0, v + 0.75 * f)
    return sqrt(ends[0]), sqrt(ends[1])


def _study(case: str, n: int, repeats: int, rng: np.random.Generator) -> None:
    scores, prob, labels = _law(case)
    k = int(labels.max()) + 1
    truth = 0.0 if case == "rank loss" else 0.9
    radii = _radii(n, 2, k, 1.0, 0.05)
    execution = sq.ExecutionConfig(backend="numpy", precision="float64", device="cpu")
    merged = case == "rank loss"
    # The generator fixes both physical units and support before evaluation.
    units = np.array([1.0, 0.02 if case == "weak" else 1.0])
    diameter = 2.0 if merged else 0.5
    scatter = _loss_radii(n, 2, k, 1.0, diameter, 0.05)
    scale = np.outer(units, units)
    available = plugin_hits = 0
    intervals = []
    for _ in range(repeats):
        ids = rng.choice(len(scores), n, p=prob)
        x, z = scores[ids], labels[ids]
        full, retained = _moments(x, z, k)
        v, w = full / scale, (full - retained) / scale
        counts = np.count_nonzero(x, axis=0)
        intervals.append(
            (
                _interval(full, retained, radii),
                _loss_interval(v, w, scatter, diameter),
                _axis_interval(v, w, counts, merged),
            )
        )
        ci = sq.retention_uncertainty(x, z, n_bins=k, execution=execution).confidence_interval
        if ci is not None:
            available += 1
            plugin_hits += ci[0] <= truth <= ci[1]
    print(f"{case:10} {n:5} plug-in {plugin_hits}/{available} available={available}/{repeats}")
    for name, pairs in zip(
        ("original", "scatter", "axis"), np.asarray(intervals).transpose(1, 0, 2), strict=True
    ):
        low, high = pairs.T
        hits = np.count_nonzero((low <= truth) & (truth <= high))
        wide = np.count_nonzero((low == 0) & (high == 1))
        print(
            f"  {name:9} hits={hits}/{repeats} width={np.mean(high - low):.4f} full={wide}",
            flush=True,
        )


if __name__ == "__main__":
    rng = np.random.default_rng(20261218)
    for case in ("balanced", "rare", "weak", "rank loss"):
        for n in example_scale((128, 4096), (128, 512)):
            _study(case, n, example_scale(2000, 5), rng)
