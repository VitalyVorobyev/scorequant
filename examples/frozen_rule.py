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


def _study(case: str, n: int, repeats: int, rng: np.random.Generator) -> None:
    scores, prob, labels = _law(case)
    k = int(labels.max()) + 1
    truth = 0.0 if case == "rank loss" else 0.9
    radii = _radii(n, 2, k, 1.0, 0.05)
    execution = sq.ExecutionConfig(backend="numpy", precision="float64", device="cpu")
    hits = wide = available = plugin_hits = 0
    width = 0.0
    for _ in range(repeats):
        ids = rng.choice(len(scores), n, p=prob)
        x, z = scores[ids], labels[ids]
        lo, hi = _interval(*_moments(x, z, k), radii)
        hits += lo <= truth <= hi
        width += hi - lo
        wide += (lo, hi) == (0.0, 1.0)
        ci = sq.retention_uncertainty(x, z, n_bins=k, execution=execution).confidence_interval
        if ci is not None:
            available += 1
            plugin_hits += ci[0] <= truth <= ci[1]
    print(
        f"{case:10} {n:5} {hits}/{repeats} {width / repeats:.4f} {wide}/{repeats} "
        f"{plugin_hits}/{available} available={available}/{repeats}",
        flush=True,
    )


if __name__ == "__main__":
    rng = np.random.default_rng(20261218)
    print("case n hits/trials mean-width full-range/trials plug-in-hits/available availability")
    for case in ("balanced", "rare", "weak", "rank loss"):
        for n in example_scale((128, 4096), (128, 512)):
            _study(case, n, example_scale(2000, 5), rng)
