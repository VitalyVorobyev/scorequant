"""Choose a frozen anchor blend under a prespecified set of radius mixtures."""

from math import sqrt

import numpy as np

from examples._env import example_scale
from examples.adaptive_anchors import _limits, _means, _select
from examples.frozen_rule import Labels, Matrix
from examples.rare_retention import _design

_PILOT = (0.50, 0.575, 0.65, 0.725, 0.80)
_STRESS = (0.35, 0.95)
_METHODS = ("mid", "grid", "maximin", "gain")


def _mixtures(x: Matrix, mass: Matrix | Labels, rates: tuple[float, ...]) -> Matrix:
    """Preserve the conditional law in each radius stratum, including zero counts."""
    short = np.max(np.abs(x), axis=1) < 0.75
    blocks = np.array([mass * short, mass * ~short])
    totals = blocks.sum(axis=1)
    if np.min(totals) <= 0:
        raise ValueError("Both radius strata are needed for reweighting")
    q = np.array(rates)
    return np.column_stack((q, 1 - q)) @ (blocks / totals[:, None])


def _choices(x: Matrix, z: Labels, mid: Matrix, train: Labels, n: int) -> tuple[Matrix, Labels]:
    """Freeze the candidates and four indices before drawing any evaluation counts."""
    anchors, _, grid, _ = _select(x, z, mid, train, n)
    # A missing stratum gives no empirical conditional law. The midpoint
    # still has a certified residual bound on the entire support.
    short = np.max(np.abs(x), axis=1) < 0.75
    if not train[short].any() or not train[~short].any():
        return anchors, np.array([0, grid, 0, 0])
    pilot = np.array([_limits(x, z, anchors, p, n) for p in _mixtures(x, train, _PILOT)])
    worst = np.min(pilot, axis=0)
    # Protect the midpoint comparison directly as a separate objective.
    gain = np.min(pilot - pilot[:, :1], axis=0)
    return anchors, np.array([0, grid, np.argmax(worst), np.argmax(gain)])


def _study(source: str, n: int, repeats: int, seed: int) -> None:
    x, p, z, mid, _, _ = _design(source)
    rates = _PILOT + _STRESS
    laws = _mixtures(x, p, rates)
    streams = np.random.SeedSequence(seed).spawn(1 + len(rates))
    train = np.random.default_rng(streams[0])
    fresh = [np.random.default_rng(s) for s in streams[1:]]
    limits = np.empty((len(rates), repeats, len(_METHODS)))
    selected = np.zeros(len(_METHODS), dtype=int)
    for i in range(repeats):
        a, ids = _choices(x, z, mid, train.multinomial(1024, p), n)
        selected += ids != 0
        # The target law affects only evaluation. Reuse this pilot for every rate.
        for j, (q, rng) in enumerate(zip(laws, fresh, strict=True)):
            limits[j, i] = _limits(x, z, a[ids], rng.multinomial(n, q), n)
    print(f"{source} n={n} trials={repeats} nonmid={selected}")
    for j, (rate, q) in enumerate(zip(rates, laws, strict=True)):
        means = _means(x, z, q, mid)[z]
        truth = sqrt(
            np.linalg.det(means.T @ (q[:, None] * means)) / np.linalg.det(x.T @ (q[:, None] * x))
        )
        for method, lower in zip(_METHODS, limits[j].T, strict=True):
            diff = limits[j, :, 0] - lower
            print(
                f"{rate:.3f} {method:7} width={1 - lower.mean():.5f} full={sum(lower == 0)} "
                f"hits={sum(lower <= truth)} excess={diff.mean():+.5f} "
                f"se={diff.std(ddof=1) / sqrt(repeats):.5f}"
            )
    inside = limits[: len(_PILOT)]
    excess = (inside[:, :, :1] - inside).mean(axis=1)
    print("worst excess", np.round(excess.max(axis=0), 5))


if __name__ == "__main__":
    for j, source in enumerate(("mixed", "shifted")):
        for n in example_scale((4096, 16384), (128, 512)):
            _study(source, n, example_scale(2000, 5), 20261224 + j)
