"""Audit fixed labels with conditionally unbiased latent scores on a fixed table."""

from math import log, sqrt

import numpy as np
from numpy.typing import NDArray

from examples._env import example_scale

type Vector = NDArray[np.float64]


def _budget(x: Vector, first: Vector, second: Vector | None, delta: float) -> float:
    """Upper bound on relative scalar score error for unit-bounded proxies."""
    cap = (1 + np.abs(x)) ** 2
    product = (first - x) * ((first if second is None else second) - x)
    span = cap if second is None else 2 * cap
    penalty = sqrt(log(1 / delta) * float(span @ span) / 2)
    return sqrt(max(0.0, float(product.sum()) + penalty) / float(x @ x))


def _study(n: int, repeats: int) -> None:
    # Under equal class priors the joint log-odds score scaled by two is
    # +/-1. The posterior mean gives the marginal score on each atom.
    rng = np.random.default_rng(20261221)
    truth = np.tile([-0.8, -0.4, 0.4, 0.8], n // 4)
    x = np.tile([-0.7, -0.5, 0.5, 0.7], n // 4)
    # Frozen sign labels and equal atom weights.
    angle = np.arccos(np.mean(abs(x)) / np.sqrt(np.mean(x**2)))
    target = np.mean(abs(truth)) ** 2 / np.mean(truth**2)
    actual = np.linalg.norm(truth - x) / np.linalg.norm(x)
    results = []
    for _ in range(repeats):
        a, b = np.where(rng.random((2, n)) < (1 + truth) / 2, 1.0, -1.0)
        radii = np.array([_budget(x, a, other, 0.05) for other in (None, b)])
        shift = np.arcsin(np.minimum(1, radii))
        lo = np.where(angle + shift >= np.pi / 2, 0.0, np.cos(angle + shift) ** 2)
        hi = np.cos(np.maximum(0, angle - shift)) ** 2
        results.append(
            (radii >= actual, (lo <= target) & (target <= hi), hi - lo, (lo == 0) & (hi == 1))
        )
    for name, result in zip(("single", "paired"), np.array(results).T, strict=True):
        hits, covered, width, full = result
        print(
            f"{n} {name} radius={int(hits.sum())}/{repeats} "
            f"retention={int(covered.sum())}/{repeats} "
            f"width={width.mean():.4f} full={int(full.sum())}"
        )


if __name__ == "__main__":
    for size in example_scale((128, 4096, 65536), (128, 512)):
        _study(size, example_scale(1000, 5))
