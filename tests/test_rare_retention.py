"""Numerical checks of the two-coordinate fixed-anchor confidence bound."""

import numpy as np
import pytest

from examples.rare_retention import _corners, _design, _lower


def test_rectangle_bound_and_degeneracy() -> None:
    v, c = np.array([0.6, 0.1]), np.array([0.1, 0.02])
    u, w = np.array([-0.07, 0.12]), np.array([-0.02, 0.03])
    bound = _corners(v, u, c, w)
    ratios = []
    for s in np.linspace(*u, 21):
        full = np.array([[v[0], s], [s, v[1]]])
        for t in np.linspace(*w, 21):
            loss = np.array([[c[0], t], [t, c[1]]])
            ratios.append(np.linalg.det(full - loss) / np.linalg.det(full))
    assert bound**2 == pytest.approx(min(ratios))
    assert _corners(v, u, c, np.array([-0.2, 0.1])) == 0
    assert _corners(v, u, v, w) == 0


@pytest.mark.parametrize("case", ["balanced", "rare", "mixed", "weak", "rank loss", "shifted"])
def test_fixed_support_and_lower_limit(case: str) -> None:
    x, p, z, anchors, radius, error = _design(case)
    residual = x - anchors[z]
    assert np.linalg.norm(x, axis=1).max() <= radius
    assert np.linalg.norm(residual, axis=1).max() <= error
    np.testing.assert_allclose(p @ x, 0, atol=1e-16)
    if case == "mixed":
        assert all(np.linalg.matrix_rank(residual[z == i]) == 2 for i in range(4))
    centers = anchors * (0.8 if case == "shifted" else 1.0)
    for i, a in enumerate(centers):
        np.testing.assert_allclose(np.average(x[z == i], axis=0, weights=p[z == i]), a, atol=1e-16)
    full = x.T @ (p[:, None] * x)
    kept = centers[z].T @ (p[:, None] * centers[z])
    truth = np.sqrt(np.linalg.det(kept) / np.linalg.det(full))
    rng = np.random.default_rng(4332)
    limits = []
    for _ in range(64):
        ids = rng.choice(len(p), 4096, p=p)
        args = x[ids], residual[ids]
        value = _lower(*args, radius, error, 0.05)
        limits.append(value)
        assert _lower(*args, radius, error, 0.01) <= value
        assert _lower(-args[0][:, ::-1], -args[1][:, ::-1], radius, error, 0.05) == pytest.approx(
            value
        )
    assert max(limits) <= truth
    if case == "shifted":
        assert truth == pytest.approx(0.7874, abs=5e-5)
        assert 0 < np.count_nonzero(limits) < len(limits)
    elif case != "rank loss":
        assert np.mean(limits) > (0.5 if case == "mixed" else 0.75)


def test_common_observations_cannot_resolve_rare_loss() -> None:
    common = np.array([[1.0, 0.0], [-1.0, 0.0]])
    signs = common[:, ::-1]
    p = np.array([0.49, 0.49, 0.01, 0.01])
    for radius, expected in ((1.0, 1.0), (0.25, 0.0)):
        x = np.vstack((common, radius * signs))
        centers = np.vstack((common, expected * signs))
        assert np.linalg.norm(x - 0.75 * centers, axis=1).max() == 0.25
        v = x.T @ (p[:, None] * x)
        b = centers.T @ (p[:, None] * centers)
        assert np.linalg.det(b) / np.linalg.det(v) == pytest.approx(expected)
    sample = np.tile(common, (2048, 1))
    assert _lower(sample, 0.25 * sample, 1.0, 0.25, 0.05) == 0


def test_paired_anchor_control(capsys: pytest.CaptureFixture[str]) -> None:
    from examples.rare_retention import _anchor_control

    _anchor_control(16384, 32)
    rows = capsys.readouterr().out.splitlines()
    assert [row.split()[0] for row in rows] == ["midpoint", "trained", "exact"]
    assert all(row.endswith("full=0 hits=32/32") for row in rows)
    widths = [float(row.split("width=")[1].split()[0]) for row in rows]
    assert 0.3 < widths[2] < widths[0] < 0.42


def test_scale_before_determinants() -> None:
    x, _, z, a, radius, r = _design("balanced")
    rows = np.tile(x, (1024, 1))
    errors = np.tile(x - a[z], (1024, 1))
    expected = _lower(rows, errors, radius, r, 0.05)
    assert 0.88 < expected < 0.9
    for scale in (3e77, 1e-105, 1e180):
        assert _lower(
            rows * scale, errors * scale, radius * scale, r * scale, 0.05
        ) == pytest.approx(expected)
    assert _corners(np.array([1.0, 1.0]), np.array([np.nan, 0.0]), np.zeros(2), np.zeros(2)) == 0


def test_anchor_selection_uses_planned_size_and_entire_support() -> None:
    from examples.adaptive_anchors import _limits, _select

    x, p, z, mid, radius, _ = _design("shifted")
    train = np.rint(10000 * p).astype(int)
    a, short, _, _ = _select(x, z, mid, train, 4096)
    b, long, grid, _ = _select(x, z, mid, train, 16384)
    np.testing.assert_array_equal(a, b)
    assert short == 0 and long == 4 and 0 < grid < 4
    # A missing long-radius atom must still constrain the residual cap.
    counts = train.copy()
    counts[0] = 0
    a, *_ = _select(x, z, mid, counts, 4096)
    distances = np.linalg.norm(x - a[-1, z], axis=1)
    assert distances[0] > distances[1:].max()
    values = _limits(x, z, a, counts, int(counts.sum()))
    assert values[-1] > 0
    rows = np.repeat(x, counts, axis=0)
    for anchor, value in zip(a, values, strict=True):
        residual = x - anchor[z]
        cap = float(np.linalg.norm(residual, axis=1).max())
        assert value == pytest.approx(
            _lower(rows, np.repeat(residual, counts, axis=0), radius, cap, 0.05)
        )
    # With no second direction the proxy ties. Empty cells keep the midpoint.
    train[z >= 2] = 0
    candidates, binary, grid, empty = _select(x, z, mid, train, 128)
    assert empty and binary == grid == 0
    np.testing.assert_array_equal(candidates[-1, 2:], mid[2:])
