"""Choose anchors on training rows and compare fixed rules on fresh draws."""

from math import log, sqrt

import numpy as np

from examples._env import example_scale
from examples.frozen_rule import Labels, Matrix
from examples.rare_retention import _bracket, _corners, _design

# Ordered from midpoint to training mean so an uninformative pilot defaults to midpoint.
_GRID = np.linspace(0, 1, 5)


def _means(x: Matrix, z: Labels, counts: Labels | Matrix, fallback: Matrix) -> Matrix:
    sums = np.zeros_like(fallback)
    np.add.at(sums, z, counts[:, None] * x)
    mass = np.bincount(z, counts, minlength=len(sums))
    return np.divide(sums, mass[:, None], out=fallback.copy(), where=mass[:, None] > 0)


def _limits(x: Matrix, z: Labels, anchors: Matrix, counts: Labels | Matrix, n: int) -> Matrix:
    """Plug in the observed moments at planned n. Only fresh n-row limits have coverage."""
    t = log(12 / 0.05) / n
    scale = float(np.hypot(*x.T).max())
    x, anchors = x / scale, anchors / scale
    full = _bracket(x, 1.0, t, False, counts)
    out = []
    for a in anchors:
        residual = x - a[z]
        # All possible atoms count for support, even if their observed count is zero.
        cap = float(np.linalg.norm(residual, axis=1).max())
        out.append(_corners(*full, *_bracket(residual, cap, t, True, counts)))
    return np.array(out)


def _select(
    x: Matrix, z: Labels, mid: Matrix, train: Labels, n: int
) -> tuple[Matrix, int, int, bool]:
    """Freeze both choices without access to the evaluation counts or probabilities."""
    learned = _means(x, z, train, mid)
    anchors = mid + _GRID[:, None, None] * (learned - mid)
    pilot = _limits(x, z, anchors, train, n)
    binary = len(_GRID) - 1 if pilot[-1] > pilot[0] else 0
    return anchors, binary, int(np.argmax(pilot)), not pilot.any()


def _study(source: str, target: str, n: int, repeats: int, seed: int) -> None:
    x, p, z, mid, _, _ = _design(source)
    other, q, labels, _, _, _ = _design(target)
    np.testing.assert_array_equal(x, other)
    np.testing.assert_array_equal(z, labels)
    centers = _means(x, z, q, mid)[z]
    truth = sqrt(
        np.linalg.det(centers.T @ (q[:, None] * centers)) / np.linalg.det(x.T @ (q[:, None] * x))
    )
    pilot, fresh = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    limits = np.empty((repeats, 4))
    choices = np.empty((repeats, 2), dtype=np.int64)
    ties = 0
    for i in range(repeats):
        candidates, binary, grid, empty = _select(x, z, mid, pilot.multinomial(1024, p), n)
        ties += empty
        choices[i] = binary, grid
        limits[i] = _limits(x, z, candidates[[0, -1, binary, grid]], fresh.multinomial(n, q), n)
    print(
        f"{source}->{target} n={n} truth={truth:.4f} "
        f"mean selected={np.count_nonzero(choices[:, 0])} all_zero={ties} "
        f"grid={np.bincount(choices[:, 1], minlength=len(_GRID))}"
    )
    for name, lower in zip(("mid", "mean", "binary", "grid"), limits.T, strict=True):
        diff = limits[:, :2] - lower[:, None]
        se = diff.std(axis=0, ddof=1) / sqrt(repeats)
        print(
            f"  {name:6} width={1 - lower.mean():.4f} full={sum(lower == 0)} "
            f"hits={sum(lower <= truth)}/{repeats}"
            f" paired_se={se[0]:.5f},{se[1]:.5f}"
        )


if __name__ == "__main__":
    for j, (source, target) in enumerate(
        (
            ("balanced", "balanced"),
            ("rare", "rare"),
            ("mixed", "mixed"),
            ("shifted", "shifted"),
            ("mixed", "shifted"),
            ("shifted", "mixed"),
        )
    ):
        for n in example_scale((4096, 16384), (128, 512)):
            _study(source, target, n, example_scale(2000, 5), 20261222 + j)
