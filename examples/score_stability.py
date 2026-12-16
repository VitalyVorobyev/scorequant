"""Audit fixed-label retention on paired scores and two distribution stress tests."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import scorequant as sq
from examples import door3_classifier as ratios
from examples._env import example_scale
from examples.hep_classifier import experiment as hep


def _factors(x: np.ndarray, w: np.ndarray, z: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return weighted rows and occupied cell means scaled by square root mass."""
    mass = np.bincount(z, weights=w, minlength=k)
    moments = np.zeros((k, x.shape[1]))
    np.add.at(moments, z, w[:, None] * x)
    occupied = mass > 0
    return np.sqrt(w[:, None]) * x, moments[occupied] / np.sqrt(mass[occupied, None])


def _whitener(a: np.ndarray) -> np.ndarray | None:
    _, s, v = np.linalg.svd(a, full_matrices=False)
    if len(s) < a.shape[1] or s[-1] <= np.finfo(float).eps * max(a.shape) * s[0]:
        return None
    return v.T / s


def _angles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    transform = _whitener(a)
    if transform is None:
        raise ValueError("Full information is singular")
    cosines = np.linalg.svd(b @ transform, compute_uv=False)
    return np.arccos(np.clip(np.pad(cosines, (0, a.shape[1] - len(cosines))), 0, 1))


def _efficiency(theta: np.ndarray) -> float:
    return (
        float(np.prod(np.cos(theta) ** 2) ** (1 / len(theta))) if np.all(theta < np.pi / 2) else 0.0
    )


@dataclass(frozen=True)
class _Comparison:
    baseline: float
    observed: float
    lower: float
    upper: float
    radius: float
    cell_radius: float

    def profile_interval(self, retention: float) -> tuple[float, float]:
        """Transport the relative matrix bounds through both Schur complements."""
        if max(self.radius, self.cell_radius) >= 1:
            return 0.0, 1.0
        return (
            retention * ((1 - self.cell_radius) / (1 + self.radius)) ** 2,
            min(1.0, retention * ((1 + self.cell_radius) / (1 - self.radius)) ** 2),
        )

    @property
    def error(self) -> float:
        return abs(self.observed - self.baseline)


def _compare(x: np.ndarray, y: np.ndarray, w: np.ndarray, z: np.ndarray, k: int) -> _Comparison:
    """Apply the angular bound to y using x as the reference table."""
    a, b = _factors(x, w, z, k)
    c, d = _factors(y, w, z, k)
    transform = _whitener(a)
    if transform is None:
        raise ValueError("Full information is singular")
    radius = float(np.linalg.norm((c - a) @ transform, 2))
    cell = _whitener(b)
    cell_radius = np.inf if cell is None else float(np.linalg.norm((d - b) @ cell, 2))
    delta = np.arcsin(min(radius, 1.0))
    theta = _angles(a, b)
    lower = _efficiency(np.minimum(theta + delta, np.pi / 2))
    upper = _efficiency(np.maximum(theta - delta, 0))
    observed = _efficiency(_angles(c, d))
    if not lower - 1e-10 <= observed <= upper + 1e-10:
        raise AssertionError("Angular bound violated")
    return _Comparison(_efficiency(theta), observed, lower, upper, radius, cell_radius)


def _paired() -> None:
    groups: dict[int, list[_Comparison]] = {n: [] for n in ratios.N_PER_CLASS_VALUES}
    for i in range(example_scale(30, 2)):
        for row in ratios._run_rungs(
            n_per_class_values=ratios.N_PER_CLASS_VALUES,
            n_train=ratios.N_TRAIN,
            n_test=ratios.N_TEST,
            n_bins=ratios.N_BINS,
            n_closure=example_scale(ratios.N_CLOSURE, 500),
            replicate=i,
        ):
            result = _compare(
                row.scores,
                row.oracle_test_scores,
                np.ones(len(row.labels)),
                row.labels,
                ratios.N_BINS,
            )
            np.testing.assert_allclose(
                [result.baseline, result.observed],
                [row.step.surrogate_retention, row.step.true_retention],
                atol=1e-9,
            )
            groups[row.step.n_per_class].append(result)
    for n, rows in groups.items():
        print(
            f"Classifier n={n}, runs={len(rows)}, medians (error, width, full radius, cell radius)",
            np.median(
                [[r.error, r.upper - r.lower, r.radius, r.cell_radius] for r in rows], axis=0
            ),
            "uninformative",
            sum(r.lower == 0 and r.upper == 1 for r in rows),
        )


def _patients() -> None:
    with np.load(Path(__file__).parent / "data/flowcyt_walkthrough.npz") as table:
        fit = sq.fit_quantizer(
            sq.ScoreSample(table["partition_scores"].astype(float), table["partition_weights"]),
            n_bins=8,
            criterion=sq.DOptimality(),
            config=sq.SoftVoronoiConfig(
                seed=2026, initializer_restarts=4, max_iter=example_scale(160, 20)
            ),
        )
        x = table["held_out_scores"].astype(float)
        patients = table["held_out_patients"]
    z = np.asarray(fit.predict_scores(x))

    def moments(mask: np.ndarray) -> np.ndarray:
        m = np.zeros((8, x.shape[1]))
        np.add.at(m, z[mask], x[mask])
        return m / mask.sum()

    pooled = moments(np.ones(len(x), dtype=bool))
    for patient in np.unique(patients):
        mask = patients == patient
        a, b = _factors(x[mask], np.ones(mask.sum()), z[mask], 8)
        print(
            f"FlowCyt {patient}: moment distance to pool="
            f"{np.linalg.norm(moments(mask) - pooled):.6g}, "
            f"retention={_efficiency(_angles(a, b)):.6g}"
        )


def _shifts() -> None:
    data = hep.load_fixture()
    folds = hep.event_folds(data.is_signal, n_folds=example_scale(5, 3), seed=hep.FOLD_SEED)
    rounds = example_scale(300, 60)
    sig = hep.fit_signal_background_oof(
        data, fold_ids=folds, max_iter=rounds, seed=hep.FOLD_SEED + 100
    )
    tes = hep.fit_tes_oof(
        data, delta=hep.HEADLINE_DELTA, fold_ids=folds, max_iter=rounds, seed=hep.FOLD_SEED + 500
    )
    tables = hep.shifted_tables(data, sig, tes)
    halves = hep.event_split(data.is_signal)
    for i in range(2):
        train = tables.at(1.0).subset(halves != i)
        test = tables.at(1.0).subset(halves == i)
        rule, _ = hep.fit_ds_rule(
            train, n_bins=hep.HEADLINE_BINS, soft_steps=example_scale(400, 80)
        )
        z = rule.assign(test)

        def profile(table: hep.EventTable, labels: np.ndarray) -> float:
            return hep.score_labeling(
                table.scores, labels, table.weights, n_bins=hep.HEADLINE_BINS
            ).profiled_retention

        nominal = profile(test, z)
        for point in tables.points:
            if point == 1.0:
                continue
            shifted = tables.at(point).subset(halves == i)
            np.testing.assert_array_equal(test.weights, shifted.weights)
            r = _compare(test.scores, shifted.scores, test.weights, z, rule.n_bins)
            new = rule.assign(shifted)
            fixed = profile(shifted, z)
            lo, hi = r.profile_interval(nominal)
            if not lo - 1e-10 <= fixed <= hi + 1e-10:
                raise AssertionError("Profile bound violated")
            print(
                f"Higgs half={i}, TES={point}, fixed={r}, "
                f"changed mass={np.average(new != z, weights=test.weights):.6g}, "
                f"profile nominal={nominal:.6g}, fixed={fixed:.6g} in [{lo:.6g},{hi:.6g}], "
                f"reassigned={profile(shifted, new):.6g}"
            )


if __name__ == "__main__":
    _paired()
    _patients()
    _shifts()
