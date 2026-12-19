"""The walkthrough's categories as a standard pyhf HistFactory fit.

The study (`experiment.py`) records each rule's signal and background yield
templates at the seven energy-scale points. This script builds the model a
physicist would write from them, for five matched six-bin rules:

* signal with a free normalisation ``mu``, the parameter of interest;
* background with a free normalisation ``nu``;
* the tau energy scale as a ``histosys`` on both samples, its ±1σ templates
  taken at the grid points one headline delta either side of nominal.

It fits the Asimov dataset at ``mu = 1`` with the energy scale fixed and
floating, and writes ``examples/outputs/hep-pyhf.json``. Run with::

    uv run python -m examples.hep_classifier.pyhf_fit

Agreement with the study. With the energy scale fixed both are the same
binned Poisson likelihood, so they agree to the precision of the Hessian.
With it floating, pyhf learns the energy-scale response from the ±1σ
templates alone: its default histosys interpolation has slope
``(hi - lo) / 2`` at nominal, a central difference, whereas the study fits a
line through all seven points to steady the response of categories that
hold a few hundred events. So pyhf matches the study's central-difference
number, and differs from the published least-squares number by the Monte
Carlo noise in the two shifted templates. pyhf's unit Gaussian constraint on
the histosys parameter, a scale width of one delta, is much looser than the
counts and tightens the result by about a part in a thousand.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import numpy as np
import pyhf

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
STUDY_PATH = OUTPUTS / "hep-classifier.json"
OUTPUT_PATH = OUTPUTS / "hep-pyhf.json"

#: Matched rules. The two soft fits share the same optimizer settings.
RULES = ("ds_rule", "soft_d_rule", "d_rule", "whitened_kmeans", "classifier_logit_equal_width")
SETTINGS = ("pyhf_sigma_mu_tes_fixed", "pyhf_sigma_mu")
#: Energy-scale points used as the histosys ±1σ templates.
TES_DOWN, TES_NOMINAL, TES_UP = 0.95, 1.00, 1.05
#: Finite-difference step of the Hessian, in each parameter's own units. Large
#: enough that rounding in the ~1e6-event log likelihood stays far below the
#: curvature, small enough that the Poisson quartic terms do not show.
HESSIAN_STEP = 1e-2


def build_model(signal: np.ndarray, background: np.ndarray, points: list[float]) -> pyhf.pdf.Model:
    """Build the HistFactory model from yield templates ``[tes point, category]``."""

    def at(templates: np.ndarray, point: float) -> list[float]:
        return templates[int(np.argmin(np.abs(np.asarray(points) - point)))].tolist()

    def sample(name: str, norm: str, templates: np.ndarray) -> dict[str, object]:
        histosys = {"hi_data": at(templates, TES_UP), "lo_data": at(templates, TES_DOWN)}
        return {
            "name": name,
            "data": at(templates, TES_NOMINAL),
            "modifiers": [
                {"name": norm, "type": "normfactor", "data": None},
                {"name": "tes", "type": "histosys", "data": histosys},
            ],
        }

    spec = {
        "channels": [
            {
                "name": "categories",
                "samples": [sample("signal", "mu", signal), sample("background", "nu", background)],
            }
        ]
    }
    return pyhf.Model(spec, poi_name="mu")


def _hessian(
    function: Callable[[np.ndarray], float], point: np.ndarray, free: list[int]
) -> np.ndarray:
    """Central-difference Hessian of a scalar function in the free coordinates."""
    size = len(free)
    hessian = np.zeros((size, size))
    for a, i in enumerate(free):
        for b, j in enumerate(free[: a + 1]):
            total = 0.0
            for si, sj, sign in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
                shifted = point.copy()
                shifted[i] += si * HESSIAN_STEP
                shifted[j] += sj * HESSIAN_STEP
                total += sign * function(shifted)
            hessian[a, b] = hessian[b, a] = total / (4.0 * HESSIAN_STEP**2)
    return hessian


def sigma_mu(model: pyhf.pdf.Model, *, tes_floating: bool) -> float:
    """Fit the Asimov dataset at ``mu = 1`` and return the uncertainty on ``mu``.

    pyhf's scipy optimizer returns no uncertainties (``return_uncertainties``
    is honoured only by minuit), so they come from the same place minuit's
    HESSE takes them: the inverse Hessian of pyhf's own ``-2 log L`` at the
    best fit.
    """
    nominal = model.config.suggested_init()  # mu = 1, nu = 1, tes = 0
    asimov = model.expected_data(nominal)
    fixed = model.config.suggested_fixed()
    tes_index = model.config.par_slice("tes").start
    fixed[tes_index] = not tes_floating
    best = np.asarray(pyhf.infer.mle.fit(asimov, model, fixed_params=fixed), dtype=float)

    def twice_nll(pars: np.ndarray) -> float:
        return float(np.squeeze(pyhf.infer.mle.twice_nll(pars, asimov, model)))

    free = [index for index, is_fixed in enumerate(fixed) if not is_fixed]
    curvature = _hessian(twice_nll, best, free)
    # A saddle or a flat direction cannot give a regular local uncertainty.
    np.linalg.cholesky(curvature)
    covariance = 2.0 * np.linalg.inv(curvature)
    mu = free.index(model.config.poi_index)
    return float(np.sqrt(covariance[mu, mu]))


def _fit_rules(downstream: dict[str, object]) -> dict[str, dict[str, object]]:
    rules: dict[str, dict[str, object]] = {}
    for key in RULES:
        row = downstream["rules"][key]
        model = build_model(
            np.asarray(row["signal_templates"]),
            np.asarray(row["background_templates"]),
            downstream["tes_points"],
        )
        values: dict[str, float | None] = {}
        failures: dict[str, str] = {}
        for field in SETTINGS:
            try:
                value = sigma_mu(model, tes_floating=field == "pyhf_sigma_mu")
                if not np.isfinite(value) or value <= 0:
                    raise FloatingPointError("invalid uncertainty")
                values[field] = value
            except (
                pyhf.exceptions.FailedMinimization,
                np.linalg.LinAlgError,
                FloatingPointError,
            ) as exc:
                values[field] = None
                failures[field] = str(exc)
        rules[key] = {
            **values,
            "failures": failures,
            "n_bins": row["n_bins"],
            "occupied_bins": row["occupied_bins"],
            "label": row["label"],
            "study_sigma_mu_mc_inflated": row["sigma_mu_mc_inflated"],
            "study_sigma_mu_tes_fixed": row["sigma_mu_tes_fixed"],
            "study_sigma_mu": row["sigma_mu"],
            "study_sigma_mu_central_difference": row["sigma_mu_central_difference"],
        }
    return rules


def _paired_differences(rows: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    """Compare uncertainties within a direction, keeping failed pairs visible."""
    pairs = []
    for left, right in combinations(RULES, 2):
        pair: dict[str, object] = {"left": left, "right": right}
        for field in SETTINGS:
            a, b = rows[left][field], rows[right][field]
            pair[field] = None if a is None or b is None else a - b
        pairs.append(pair)
    return pairs


def run_demo(study_path: Path = STUDY_PATH) -> dict[str, object]:
    """Fit every rule in `RULES` and return the pyhf and study uncertainties side by side."""
    pyhf.set_backend("numpy", "scipy")
    study = json.loads(study_path.read_text(encoding="utf-8"))
    downstream = study["downstream"]["all_events"]
    held_out = {
        name: _fit_rules(split)
        for name, split in zip(("a_to_b", "b_to_a"), study["downstream"]["held_out"], strict=True)
    }
    return {
        "pyhf_version": pyhf.__version__,
        "backend": "numpy",
        "optimizer": "scipy",
        "tes_histosys_points": [TES_DOWN, TES_UP],
        "rules": _fit_rules(downstream),
        "held_out": held_out,
        "held_out_left_minus_right": {
            name: _paired_differences(rows) for name, rows in held_out.items()
        },
    }


def main() -> None:
    """Run the fits, print the table and write the JSON."""
    result = run_demo()
    OUTPUT_PATH.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{'rule':34} {'tes fixed':>20} {'tes floating':>20}")
    print(f"{'':34} {'pyhf':>9} {'study':>10} {'pyhf':>9} {'study':>10}")
    for row in result["rules"].values():  # type: ignore[union-attr]
        if row["failures"]:
            print(row["label"], row["failures"])
            continue
        print(
            f"{row['label']:34} {row['pyhf_sigma_mu_tes_fixed']:9.3f} "
            f"{row['study_sigma_mu_tes_fixed']:10.3f} "
            f"{row['pyhf_sigma_mu']:9.3f} {row['study_sigma_mu']:10.3f}"
        )


if __name__ == "__main__":
    main()
