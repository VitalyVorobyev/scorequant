"""One-sided retention limits for a frozen two-coordinate rule."""

from __future__ import annotations

from math import log, sqrt

import numpy as np

from examples._env import example_scale
from examples.frozen_rule import Labels, Matrix, _law, _loss_interval, _loss_radii, _moments


def _bracket(
    rows: Matrix, radius: float, t: float, upper: bool, counts: Labels | Matrix | None = None
) -> tuple[Matrix, Matrix]:
    """One side of the second-moment sandwich in the fixed-anchor proposition."""
    x, y = rows.T
    xy = x * y
    if counts is None:
        means = np.array([x @ x, y @ y, np.maximum(xy, 0).sum(), np.maximum(-xy, 0).sum()]) / len(x)
    else:
        means = (
            np.array([x * x, y * y, np.maximum(xy, 0), np.maximum(-xy, 0)]) @ counts / counts.sum()
        )
    caps = radius**2 * np.array([1.0, 1.0, 0.5, 0.5])
    h = t * caps
    low = np.maximum(0, means - np.sqrt(2 * means * h))
    high = np.minimum(caps, means + h + np.sqrt(h**2 + 2 * means * h))
    a, b = low[2] - high[3], high[2] - low[3]
    return (high if upper else low)[:2], np.array([a, b])


def _corners(v: Matrix, u: Matrix, c: Matrix, w: Matrix) -> float:
    """Minimize the determinant ratio over both off-diagonal intervals."""
    kept = v - c
    if np.min(kept) <= 0:
        return 0.0
    full_det = v[0] * v[1] - u**2
    kept_det = kept[0] * kept[1] - (u[:, None] - w) ** 2
    if not (np.isfinite(full_det).all() and np.isfinite(kept_det).all()):
        return 0.0
    if np.min(full_det) <= 0 or np.min(kept_det) <= 0:
        return 0.0
    return sqrt(min(1.0, float(np.min(kept_det / full_det[:, None]))))


def _lower(scores: Matrix, residuals: Matrix, radius: float, error: float, delta: float) -> float:
    """Use only externally guaranteed norm bounds and preassigned residuals."""
    t = log(12 / delta) / len(scores)
    # The ratio is scale-free. Normalize before forming fourth powers.
    scale = max(radius, error)
    if not 0 < scale < np.inf:
        return 0.0
    full = _bracket(scores / scale, radius / scale, t, False)
    loss = _bracket(residuals / scale, error / scale, t, True)
    return _corners(*full, *loss)


def _design(case: str) -> tuple[Matrix, Matrix, Labels, Matrix, float, float]:
    """Fix units, anchors and support before drawing the evaluation rows."""
    mixed = case in ("mixed", "shifted")
    scores, p, labels = _law("rare" if mixed else case)
    if case == "shifted":
        # The short radius now occurs four times as often as the long one.
        # Keep the original midpoints and all support guarantees.
        p *= np.tile([0.4, 1.6], 4)
    if case == "weak":
        scores[:, 1] /= 0.02
    anchors = 0.75 * np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    if case == "rank loss":
        anchors[2] = 0
        return scores, p, labels, anchors[:3], 1.0, 1.0
    jitter = 0.05 if mixed else 0.0
    if jitter:
        # Both coordinates vary within every bin. The labels stay fixed.
        offset = jitter * (scores[:, ::-1] != 0)
        scores = np.vstack((scores + offset, scores - offset))
        p, labels = np.tile(p / 2, 2), np.tile(labels, 2)
    return scores, p, labels, anchors, sqrt(1 + jitter**2), sqrt(1 / 16 + jitter**2)


def _study(case: str, n: int, repeats: int, rng: np.random.Generator) -> None:
    scores, p, labels, anchors, radius, error = _design(case)
    v = scores.T @ (p[:, None] * scores)
    sums = np.zeros_like(anchors)
    np.add.at(sums, labels, p[:, None] * scores)
    b = sums.T @ (sums / np.bincount(labels, p)[:, None])
    truth = sqrt(np.linalg.det(b) / np.linalg.det(v))
    scatter = _loss_radii(n, 2, len(anchors), radius, 2 * error, 0.05)
    results = []
    for _ in range(repeats):
        ids = rng.choice(len(scores), n, p=p)
        x, z = scores[ids], labels[ids]
        full, retained = _moments(x, z, len(anchors))
        lo, hi = _loss_interval(full, full - retained, scatter, 2 * error)
        lower = _lower(x, x - anchors[z], radius, error, 0.05)
        results.append((hi - lo, 1 - lower, lower == 0, lower <= truth))
    widths, anchored, empty, hits = np.asarray(results).T
    print(
        f"{case:10} {n:5} truth={truth:.4f} scatter={widths.mean():.4f} "
        f"anchor={anchored.mean():.4f} full={int(empty.sum())} hits={int(hits.sum())}/{repeats}"
    )


def _anchor_control(n: int, repeats: int) -> None:
    """Compare anchor choices at the same shifted law on paired rows."""
    scores, p, labels, midpoints, radius, _ = _design("shifted")
    train, evaluate = (np.random.default_rng(s) for s in (7667, 7668))
    # Symmetry and the 4:1 radius mixture give a conditional mean radius of 0.6.
    exact = 0.8 * midpoints
    truth = sqrt(
        np.linalg.det(exact[labels].T @ (p[:, None] * exact[labels]))
        / np.linalg.det(scores.T @ (p[:, None] * scores))
    )
    limits = np.empty((repeats, 3))
    for i in range(repeats):
        ids = train.choice(len(p), 1024, p=p)
        learned = midpoints.copy()
        for cell in range(len(learned)):
            rows = ids[labels[ids] == cell]
            if len(rows):
                learned[cell] = scores[rows].mean(axis=0)
        ids = evaluate.choice(len(p), n, p=p)
        for j, anchors in enumerate((midpoints, learned, exact)):
            residual = scores - anchors[labels]
            # Maximize over the known support, including every unobserved atom.
            error = float(np.linalg.norm(residual, axis=1).max())
            limits[i, j] = _lower(scores[ids], residual[ids], radius, error, 0.05)
    for name, lower in zip(("midpoint", "trained", "exact"), limits.T, strict=True):
        print(
            f"{name:10} {n:5} width={1 - lower.mean():.4f} full={sum(lower == 0)} "
            f"hits={sum(lower <= truth)}/{repeats}"
        )


if __name__ == "__main__":
    rng = np.random.default_rng(20261220)
    for case in ("balanced", "rare", "weak", "rank loss", "mixed", "shifted"):
        for n in example_scale((128, 4096), (128, 512)):
            _study(case, n, example_scale(2000, 5), rng)
    for size in example_scale((4096, 16384), (128, 512)):
        _anchor_control(size, example_scale(2000, 5))
