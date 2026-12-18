"""Independent checks for the frozen-rule finite-sample theorem."""

from itertools import product

import numpy as np
import pytest

from examples.frozen_rule import _interval, _law, _moments, _radii


@pytest.mark.parametrize("case", ["balanced", "rare", "weak", "rank loss"])
def test_population(case: str) -> None:
    x, p, z = _law(case)
    np.testing.assert_allclose(p @ x, 0, atol=1e-16)
    assert np.linalg.norm(x, axis=1).max() <= 1
    v = x.T @ (p[:, None] * x)
    b = np.zeros_like(v)
    for cell in np.unique(z):
        m = p[z == cell] @ x[z == cell]
        b += np.outer(m, m) / p[z == cell].sum()
    expected = np.diag([0.98, 0.02] if case == "rare" else [0.5, 0.0002 if case == "weak" else 0.5])
    np.testing.assert_allclose(v, expected * 5 / 8)
    if case == "rank loss":
        expected[1, 1] = 0
    np.testing.assert_allclose(b, expected * 9 / 16)
    truth = 0 if case == "rank loss" else 0.9
    assert _interval(v, b, (0.0, 0.0)) == pytest.approx((truth, truth))


def test_exact_bias_including_empty_cells() -> None:
    x, p, z = _law("rare")
    mean = np.zeros((2, 2))
    for sample in product(range(8), repeat=3):
        ids = list(sample)
        _, b = _moments(x[ids], z[ids], 5)
        mean += p[ids].prod() * b
    masses = np.array([0.49, 0.01])
    expected = 2 * masses * 9 / 16 + 2 * (1 - (1 - masses) ** 3) / 48
    np.testing.assert_allclose(mean, np.diag(expected))


def test_radii_and_spectral_extremes() -> None:
    f, r = _radii(40000, 2, 4, 1.0, 0.05)
    assert 4 * 81 * np.exp(-40000 * f * f / 2) == pytest.approx(0.05)
    assert r == pytest.approx(4 * f + 4 / 40000)
    v = np.diag([0.35, 0.45])
    b = np.diag([0.15, 0.22])
    lo, hi = _interval(v, b, (f, r))
    for sign in (-1, 1):
        vv = v - sign * f * np.eye(2)
        bb = b + sign * r * np.eye(2)
        assert np.sqrt(np.linalg.det(bb) / np.linalg.det(vv)) == pytest.approx(
            lo if sign < 0 else hi
        )
    assert _interval(v, b, (0.35, r)) == (0, 1)
    assert _interval(v, np.diag([0.0, 0.22]), (f, r))[0] == 0
