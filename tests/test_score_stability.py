"""Finite-sample checks of the angular and profiled bounds in the paper."""

from dataclasses import astuple

import numpy as np
import pytest

from examples.score_stability import _compare, _factors


def test_endpoint_and_singular_cases() -> None:
    u = np.array([[1.0], [1.0], [-1.0], [-1.0]])
    v = u[[0, 2, 1, 3]]
    z = np.array([0, 0, 1, 1])
    w = np.ones(4)
    for t in (0.5, 1e-8):
        r = _compare(t * u, t * (16 * u + 12 * v) / 25, w, z, 3)
        np.testing.assert_allclose(
            [r.baseline, r.observed, r.lower, r.upper, r.radius], [1, 0.64, 0.64, 1, 0.6]
        )
    r = _compare(v, u, w, z, 2)
    assert (r.lower, r.upper, r.baseline, r.profile_interval(0)) == (0, 1, 0, (0, 1))
    with pytest.raises(ValueError, match="singular"):
        _compare(u, u * 0, w, z, 2)


def test_weighted_invariants() -> None:
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(64, 3))
    y = x + 0.03 * rng.normal(size=x.shape)
    w = rng.uniform(size=len(x))
    z = np.arange(len(x)) % 6
    expected = astuple(_compare(x, y, w, z, 6))
    change = rng.normal(size=(3, 3))
    order = rng.permutation(len(x))
    for result in (
        _compare(x @ change, y @ change, w, z, 6),
        _compare(x[order], y[order], 15 * w[order], 5 - z[order], 8),
        _compare(np.vstack([x, x]), np.vstack([y, y]), np.r_[w * 0.2, w * 0.8], np.tile(z, 2), 6),
        _compare(np.vstack([x, y]), np.vstack([y, x]), np.r_[w, 0 * w], np.r_[z, z + 6], 12),
    ):
        np.testing.assert_allclose(astuple(result), expected, atol=1e-12)


def test_matrix_and_profile_bounds() -> None:
    rng = np.random.default_rng(91)
    z = np.arange(100) % 8
    w = rng.uniform(size=len(z))
    for scale in (0.001, 0.05, 0.2):
        x = rng.normal(size=(8, 3))[z] + rng.normal(size=(100, 3))
        y = x + scale * rng.normal(size=x.shape)
        a, b = _factors(x, w, z, 8)
        c, d = _factors(y, w, z, 8)
        eps = np.linalg.norm(c - a)
        assert np.linalg.norm(d - b) <= eps
        for f, g in ((a, c), (b, d)):
            assert np.linalg.norm(g.T @ g - f.T @ f, 2) <= 2 * np.linalg.norm(f, 2) * eps + eps**2

        def profile(f: np.ndarray) -> float:
            gram = f.T @ f
            return float(gram[0, 0] - gram[0, 1:] @ np.linalg.solve(gram[1:, 1:], gram[1:, 0]))

        r = _compare(x, y, w, z, 8)
        lo, hi = r.profile_interval(profile(b) / profile(a))
        assert 0 < lo <= profile(d) / profile(c) <= hi <= 1
        np.testing.assert_allclose(
            r.observed, (np.linalg.det(d.T @ d) / np.linalg.det(c.T @ c)) ** (1 / 3)
        )


def test_classifier_stability_uses_same_frozen_assignments(monkeypatch: pytest.MonkeyPatch) -> None:
    from examples.score_stability import _paired

    # The paired check independently reconstructs both retentions from each score
    # table and the original labels. Exercise that interface after any ladder change.
    monkeypatch.setenv("SCOREQUANT_EXAMPLE_FAST", "1")
    _paired()


def test_conditional_proxy_budget() -> None:
    from examples.proxy_retention import _budget

    x = np.tile([-0.7, -0.5, 0.5, 0.7], 1024)
    y = np.tile([-0.8, -0.4, 0.4, 0.8], 1024)
    # Exact expectation over both signs separately for every row.
    expected = sum(
        (1 + a * y) * (1 + b * y) * (a - x) * (b - x) / 4 for a in (-1, 1) for b in (-1, 1)
    )
    np.testing.assert_allclose(expected, (y - x) ** 2)
    truth = np.linalg.norm(y - x) / np.linalg.norm(x)
    rng = np.random.default_rng(814)
    for _ in range(32):
        a, b = np.where(rng.random((2, len(x))) < (1 + y) / 2, 1.0, -1.0)
        bound = _budget(x, a, b, 0.05)
        assert truth <= bound < 1 <= _budget(x, a, None, 0.05)
        assert _budget(x, b, a, 0.05) == bound
        assert _budget(x, a, b, 0.01) >= bound


def test_equal_cost_and_shared_bias() -> None:
    from examples.proxy_retention import _budget

    x = np.tile([1.0, 1.0, -1.0, -1.0], 1024)
    y = np.tile([1.0, -1.0, 1.0, -1.0], 1024)
    # Both measurements equal x deterministically. Conditional independence
    # holds, but ignoring their common bias misses the true relative error.
    naive = _budget(x, x, x, 0.05)
    actual = np.linalg.norm(x - y) / np.linalg.norm(x)
    protected = _budget(x, x, x, 0.05, bias_rms=float(np.sqrt(2)))
    assert naive < 1 < actual < protected
    assert protected - naive == pytest.approx(actual)
    assert _budget(x, x, x, 0.05, pooled=True) == pytest.approx(_budget(x, x, None, 0.05) / 2**0.25)
    with pytest.raises(ValueError):
        _budget(x, x, x, 0.05, bias_rms=-0.1)


def test_conditional_synthetic_photon_pairs() -> None:
    from examples.fluorescence import law
    from examples.proxy_retention import _photon_tags

    signal, _ = law(np.array([2.0, 0.0]))
    tags, draws = _photon_tags(signal, 1024, np.random.default_rng(42))
    assert tags.shape == (256, 1024) and draws >= tags.size
    p, dp = law(np.array([2.0, 0.5]))
    expected = dp[:, 1] / (2 * p)
    np.testing.assert_allclose(tags.mean(axis=1), expected, atol=0.13)
    # Pair covariance should vanish after conditioning on arrival channel.
    residual = tags - expected[:, None]
    assert abs(np.mean(residual[:, ::2] * residual[:, 1::2])) < 0.01
