"""Audit ordinary D compilation on the four walkthrough score tables."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

import scorequant as sq
from examples import door3_classifier as ratios
from examples import michelson_phase as phase
from examples._env import example_scale
from examples.hep_classifier import cross_fitted_table, load_fixture
from examples.hep_classifier.experiment import HEADLINE_BINS, SOLVER_SEED, event_split

ROOT = Path(__file__).parent


def _tables() -> Iterator[tuple[str, np.ndarray, np.ndarray, int, int]]:
    study = json.loads((ROOT / "outputs/michelson-phase.json").read_text())
    sample = phase.build_train_sample(
        phase.build_provider(), n_nodes=example_scale(study["n_nodes"], 400)
    )
    yield "Michelson", sample.scores, sample.weights, study["headline_bins"], phase.SEED

    data = json.loads((ROOT / "outputs/door3-classifier.json").read_text())
    model = ratios.train_classifier(
        ratios.CLASSIFIER_SEED_BASE + len(data["ladder"]) - 1, data["ladder"][-1]["n_per_class"]
    )
    x = ratios.draw_reference_mixture(ratios.TRAIN_SEED, example_scale(data["n_train"], 120))
    scores = ratios.classifier_provider(model, description="compilation audit").score(
        x, execution=phase.EXECUTION
    )
    yield "Classifier", np.asarray(scores), np.ones(len(x)), data["n_bins"], ratios.SOLVER_SEED

    with np.load(ROOT / "data/flowcyt_walkthrough.npz") as table:
        rows = slice(example_scale(None, 800))
        yield (
            "FlowCyt",
            table["partition_scores"][rows].astype(float),
            table["partition_weights"][rows],
            8,
            2026,
        )

    events = load_fixture()
    hep = cross_fitted_table(events)
    halves = event_split(events.is_signal)
    for i in range(example_scale(2, 1)):
        half = hep.subset(halves == i)
        yield f"HEP {i}", half.scores, half.weights, HEADLINE_BINS, SOLVER_SEED


def _moments(x: np.ndarray, w: np.ndarray, z: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mass = np.bincount(z, weights=w, minlength=k)
    moments = np.stack([np.bincount(z, weights=w * v, minlength=k) for v in x.T], axis=1)
    means = np.divide(moments, mass[:, None], out=np.zeros_like(moments), where=mass[:, None] > 0)
    return means, moments.T @ means


def _costs(
    x: np.ndarray, w: np.ndarray, z: np.ndarray, new: np.ndarray, means: np.ndarray, g: np.ndarray
) -> tuple[float, float, float]:
    rows = np.flatnonzero((z != new) & (w > 0))

    def cost(labels: np.ndarray) -> float:
        residual = x[rows] - means[labels[rows]]
        return float(w[rows] @ np.sum((residual @ g) * residual, axis=1))

    return float(w[rows].sum()), cost(z), cost(new)


def _audit(
    x: np.ndarray, weights: np.ndarray, z: np.ndarray, new: np.ndarray, k: int
) -> dict[str, float]:
    # Reconstruct the frozen geometry independently of the optimizer's rank-two updates.
    w = weights.astype(float) / weights.sum(dtype=float)
    means, info = _moments(x, w, z, k)
    _, after = _moments(x, w, new, k)
    g = np.linalg.inv(info)
    delta, a, b = _costs(x, w, z, new, means, g)
    sign, logdet = np.linalg.slogdet(after)
    loss = float(np.linalg.slogdet(info)[1] - logdet) if sign > 0 else np.inf
    # The generic comparison ignores any reduction in residual cost.
    generic = float(-np.log1p(-b)) if b < 1 else np.inf
    bound = generic - float(np.log1p(a))
    return dict(delta=delta, a=a, b=b, loss=loss, bound=bound, generic=generic)


def main() -> None:
    """Compare default and deliberately loose stopping on the same initializations."""
    for name, x, w, k, seed in _tables():
        for tol in (None, 1e-4):
            part = sq.optimize_partition(
                x,
                weights=w,
                n_bins=k,
                criterion=sq.DOptimality(),
                config=sq.DExchangeConfig(seed=seed, gain_tolerance=tol),
                execution=phase.EXECUTION,
            )
            new = part.compile_quantizer().predict_scores(x)
            points = np.asarray(part.transform.apply(x), dtype=float)
            stats = _audit(points, w, part.labels, new, k)
            means, info = _moments(points, w, part.labels, k)
            g = np.linalg.inv(info)
            times = []
            for _ in range(21):
                start = perf_counter()
                _costs(points, w, part.labels, new, means, g)
                times.append(perf_counter() - start)
            print(name, len(x), tol, stats, f"scan {median(times) * 1e6:.1f} us", flush=True)


if __name__ == "__main__":
    main()
