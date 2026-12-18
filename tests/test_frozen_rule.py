"""Independent checks for the frozen-rule finite-sample theorem."""

from itertools import product

import numpy as np
import pytest

from examples.frozen_rule import (
    _axis_interval,
    _interval,
    _law,
    _loss_interval,
    _loss_radii,
    _moments,
    _radii,
)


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


def test_scatter_replacement_bound() -> None:
    # Include moves out of singletons and into empty cells.
    x, _, z = _law("balanced")
    for ids in product(range(8), repeat=2):
        scatters = []
        for i in range(8):
            rows = [*ids, i]
            v, b = _moments(x[rows], z[rows], 4)
            scatters.append(v - b)
        for a, b in product(scatters, repeat=2):
            assert np.linalg.norm(a - b, "fro") <= np.sqrt(2) * 0.5**2 / 3


def test_loss_pencil_and_one_sided_bias() -> None:
    v = np.array([[0.6, 0.1], [0.1, 0.4]])
    w = np.array([[0.2, -0.01], [-0.01, 0.1]])
    f, g, bias = _loss_radii(100000, 2, 4, 1.0, 1.0, 0.05)
    assert f == pytest.approx((1 + np.sqrt(np.log(40))) / np.sqrt(100000))
    assert bias == pytest.approx(1 / 100000)
    lo, hi = _loss_interval(v, w, (f, g, bias), 1.0)
    for sign, endpoint in ((-1, lo), (1, hi)):
        full = v + sign * f * np.eye(2)
        loss = w + (-sign * g + (bias if sign < 0 else 0)) * np.eye(2)
        assert endpoint == pytest.approx(np.sqrt(np.linalg.det(full - loss) / np.linalg.det(full)))
    # An unidentified direction prevents a positive lower bound but another
    # direction can still constrain the upper endpoint.
    assert _loss_interval(
        np.diag([0.0, 0.5]), np.diag([0.0, 0.25]), (0.1, 0.01, 0.01), 1.0
    ) == pytest.approx((0, np.sqrt(0.6)))


def test_certified_units_and_axis_counts() -> None:
    x, _, z = _law("weak")
    full, b = _moments(x, z, 4)
    assert _interval(full, b, _radii(4096, 2, 4, 1.0, 0.05)) == (0, 1)
    units = np.outer([1.0, 0.02], [1.0, 0.02])
    v, w = full / units, (full - b) / units
    low, high = _loss_interval(v, w, _loss_radii(4096, 2, 4, 1.0, 0.5, 0.05), 0.5)
    assert low < 0.9 < high and high - low < 0.11
    a, bound = _axis_interval(v, w, np.array([2048, 2048]), False)
    assert low < a < 0.9 < bound < high
    assert (
        _axis_interval(np.diag([0.625, 0.0]), np.diag([0.0625, 0.0]), np.array([128, 0]), False)[0]
        == 0
    )
    assert _axis_interval(v, np.diag([0.03125, 0.3125]), np.array([2048, 2048]), True)[0] == 0
