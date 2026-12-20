"""Audit fixed labels with noisy latent scores on a fixed table."""

from math import log, sqrt

import numpy as np
from numpy.typing import NDArray

from examples._env import example_scale

type Vector = NDArray[np.float64]


def _budget(
    x: Vector,
    first: Vector,
    second: Vector | None,
    delta: float,
    *,
    bias_rms: float = 0.0,
    pooled: bool = False,
) -> float:
    """Upper bound on relative scalar score error for unit-bounded proxies."""
    if not np.isfinite(bias_rms) or bias_rms < 0:
        raise ValueError("A finite nonnegative RMS bias bound is required")
    cap = (1 + np.abs(x)) ** 2
    product = (first - x) * ((first if second is None else second) - x)
    span = cap if second is None else 2 * cap
    if pooled:
        if second is None:
            raise ValueError("Pooling needs two draws")
        product = ((first - x) ** 2 + (second - x) ** 2) / 2
        # Each independent square contributes half its range.
        span = cap / sqrt(2)
    penalty = sqrt(log(1 / delta) * float(span @ span) / 2)
    numerator = sqrt(max(0.0, float(product.sum()) + penalty))
    return (numerator + sqrt(len(x)) * bias_rms) / sqrt(float(x @ x))


def _study(n: int, repeats: int, *, biased: bool = False) -> None:
    # Under equal class priors the joint log-odds score scaled by two is
    # +/-1. The posterior mean gives the marginal score on each atom.
    rng = np.random.default_rng(20261221)
    truth = np.tile([-0.8, -0.4, 0.4, 0.8], n // 4)
    x = np.tile([-0.7, -0.5, 0.5, 0.7], n // 4)
    if biased:
        # The sampler agrees with x, despite a true contrast within each cell.
        truth = np.tile([-1.0, 0.0, 0.0, 1.0], n // 4)
    mean = x if biased else truth
    names = ("naive", "bias-aware") if biased else ("single", "paired", "pooled", "row-average")
    # Frozen sign labels and equal atom weights.
    angle = np.arccos(np.mean(abs(x)) / np.sqrt(np.mean(x**2)))
    target = np.mean(abs(truth)) ** 2 / np.mean(truth**2)
    actual = np.linalg.norm(truth - x) / np.linalg.norm(x)
    results = []
    for _ in range(repeats):
        a, b = np.where(rng.random((2, n)) < (1 + mean) / 2, 1.0, -1.0)
        paired = _budget(x, a, b, 0.05)
        if biased:
            radii = np.array([paired, _budget(x, a, b, 0.05, bias_rms=sqrt(0.17))])
        else:
            radii = np.array(
                [
                    _budget(x, a, None, 0.05),
                    paired,
                    _budget(x, a, b, 0.05, pooled=True),
                    _budget(x, (a + b) / 2, None, 0.05),
                ]
            )
        shift = np.arcsin(np.minimum(1, radii))
        lo = np.where(angle + shift >= np.pi / 2, 0.0, np.cos(angle + shift) ** 2)
        hi = np.cos(np.maximum(0, angle - shift)) ** 2
        results.append(
            (radii >= actual, (lo <= target) & (target <= hi), hi - lo, (lo == 0) & (hi == 1))
        )
    for name, result in zip(names, np.array(results).T, strict=True):
        hits, covered, width, full = result
        print(
            f"{n} {name} radius={int(hits.sum())}/{repeats} "
            f"retention={int(covered.sum())}/{repeats} "
            f"width={width.mean():.4f} full={int(full.sum())}"
        )


def _photon_tags(signal: Vector, per_channel: int, rng: np.random.Generator) -> tuple[Vector, int]:
    """Collect independent latent tags by channel without using posterior scores."""
    k = len(signal)
    rows = []
    total = np.zeros(k, dtype=int)
    while np.min(total) < per_channel:
        # Draw joint (source, time channel) outcomes. Stop on channel counts alone.
        joint = rng.choice(2 * k, size=8192, p=np.r_[signal, np.full(k, 1 / k)] / 2)
        rows.append(joint)
        total += np.bincount(joint % k, minlength=k)
    data = np.concatenate(rows)
    order = np.argsort(data % k, kind="stable")
    starts = np.cumsum(total) - total
    selected = data[order[starts[:, None] + np.arange(per_channel)]]
    return np.where(selected >= k, 1.0, -1.0), len(data)


def _photon_study(repeats: int) -> None:
    """Audit the background contrast on a balanced table of timing channels."""
    from examples.fluorescence import law

    signal, _ = law(np.array([2.0, 0.0]))
    rng = np.random.default_rng(20261223)
    train, cost = _photon_tags(signal, 64, rng)
    x = np.repeat(train.mean(axis=1), 16)
    labels = (x >= 0).astype(int)
    # Reveal the exact marginal score only for checking the frozen table.
    p, dp = law(np.array([2.0, 0.5]))
    y = np.repeat(dp[:, 1] / (2 * p), 16)

    def retention(s: Vector) -> float:
        sums = np.bincount(labels, s)
        return float(np.sum(sums**2 / np.bincount(labels)) / (s @ s))

    theta = np.arccos(sqrt(retention(x)))
    target = retention(y)
    actual = np.linalg.norm(x - y) / np.linalg.norm(x)
    results = []
    for _ in range(repeats):
        tags, draws = _photon_tags(signal, 32, rng)
        a, b = tags.reshape(-1, 2).T
        radius = _budget(x, a, b, 0.05)
        shift = np.arcsin(min(1.0, radius))
        lo = 0.0 if theta + shift >= np.pi / 2 else np.cos(theta + shift) ** 2
        hi = np.cos(max(0.0, theta - shift)) ** 2
        results.append((draws, radius >= actual, lo <= target <= hi, hi - lo))
    attempts, hits, covered, width = np.array(results).T
    print(
        f"timing train={cost} draws={attempts.mean():.1f} estimate={retention(x):.4f} "
        f"target={target:.4f} radius={int(hits.sum())}/{repeats} "
        f"retention={int(covered.sum())}/{repeats} width={width.mean():.4f}"
    )


if __name__ == "__main__":
    for size in example_scale((128, 4096, 65536), (128, 512)):
        _study(size, example_scale(1000, 5))
    _study(example_scale(65536, 512), example_scale(1000, 5), biased=True)
    _photon_study(example_scale(500, 5))
