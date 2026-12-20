"""Estimate fluorescence lifetimes from four photon counters per pixel.

Run uv run python -m examples.fluorescence for CSV on stdout. One exponential
signal and uniform background share a 12 ns acquisition window. All comparisons
use the same 4,000 detected photons per pixel. The 256-channel histogram keeps
all recorded timing information. Each compressed likelihood gets four counts
and a fixed channel map. D-optimality targets both fitted parameters jointly.

Bias and RMSE use pixels where every method converged. Failed and boundary
fits count all attempted pixels. Deltas subtract each comparator from ScoreQuant.
Intervals are pointwise 95% paired bootstrap percentiles across pixels.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy.optimize as opt
from numpy.typing import NDArray

import scorequant as sq
from examples._env import example_scale, is_fast_mode

Float = NDArray[np.float64]
Int = NDArray[np.int64]
T = np.arange(256) * 12 / 256
REF = np.array([2.0, 0.15])
CPU = sq.ExecutionConfig(backend="numpy")


def law(x: Float) -> tuple[Float, Float]:
    """Integrated exponential masses share a common factor for equal time steps."""
    tau, b = x
    f = np.exp(-T / tau)
    f /= f.sum()
    return (1 - b) * f + b / 256, np.column_stack(((1 - b) * f * (T - T @ f) / tau**2, 1 / 256 - f))


def freeze() -> dict[str, Int]:
    """Fit once, verify the archive and freeze all four channel maps."""
    p, dp = law(REF)
    scores = dp / p[:, None]
    sample = sq.ScoreSample(
        scores,
        weights=p,
        schema=sq.ScoreSchema(("tau_ns", "background")),
        provenance=sq.ScoreProvenance(kind="exact", reference_point=(2.0, 0.15)),
    )
    fit = sq.fit_quantizer(
        sample,
        n_bins=4,
        criterion=sq.DOptimality(),
        config=sq.DExchangeConfig(
            seed=112, initializer_restarts=8, solver_restarts=1, max_iter=512
        ),
        execution=CPU,
    )
    labels = fit.quantizer.predict_scores(scores, execution=CPU)
    np.testing.assert_array_equal(labels, fit.labels)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "rule.sqz"
        fit.quantizer.save(path)
        restored = sq.Quantizer.load(path).predict_scores(scores, execution=CPU)
    np.testing.assert_array_equal(labels, restored)
    idx = np.arange(256)
    cuts = [np.argmin(abs(p.cumsum() - q)) + 1 for q in (0.25, 0.5, 0.75)]
    rules = dict(scorequant=restored, width=idx // 64, count=np.digitize(idx, cuts), full=idx)
    for name, ids in rules.items():
        np.testing.assert_equal(ids.shape, (256,))
        np.testing.assert_array_equal(np.unique(ids), np.arange(256 if name == "full" else 4))
        ids.flags.writeable = False
    return rules


def estimate(counts: Int | Float, ids: Int) -> tuple[float, bool]:
    """Fit lifetime and background jointly, flagging either parameter at a bound."""
    freq = counts / counts.sum()

    def loss(x: Float) -> tuple[float, Float]:
        p, dp = law(x)
        if len(freq) < 256:
            p = np.bincount(ids, p)
            dp = np.column_stack([np.bincount(ids, col) for col in dp.T])
        return -float(freq @ np.log(p)), -(freq / p) @ dp

    bounds = np.array([[0.2, 8], [0, 0.95]])
    fits = [
        opt.minimize(
            loss,
            start,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(maxiter=120, gtol=1e-10, ftol=1e-14),
        )
        for start in (REF, np.array([1.0, 0.5]))
    ]
    good = [f for f in fits if f.success and np.isfinite(f.fun) and np.isfinite(f.x).all()]
    if not good:
        return np.nan, False
    x = min(good, key=lambda f: f.fun).x
    return float(x[0]), bool(np.any(abs(bounds - x[:, None]) < 1e-7))


def metrics(err: Float) -> Float:
    """Reduce the pixel axis to bias and RMSE for each method."""
    return np.stack((err.mean(axis=-2), np.sqrt(np.mean(err**2, axis=-2))), axis=-1)


EVIDENCE = Path(__file__).with_name("outputs") / "fluorescence.csv"


def study() -> str:
    """Return one CSV row per condition and method."""
    n = example_scale(400, 6)
    resamples = example_scale(2000, 40)
    rules = freeze()
    rng = np.random.default_rng(77501)
    boot = np.random.default_rng(702)
    rows = [
        "tau_ns,b,method,n_common,failed,boundary,bias_ns,rmse_ns,"
        "delta_bias,lo_bias,hi_bias,delta_rmse,lo_rmse,hi_rmse"
    ]
    for tau in (1.0, 2.0, 3.0):
        for b in (0.05, 0.15, 0.35):
            raw = rng.multinomial(4000, law(np.array([tau, b]))[0], size=n)
            estimates = np.empty((n, len(rules)))
            boundary = np.zeros(len(rules), dtype=int)
            for i, pixel in enumerate(raw):
                for j, ids in enumerate(rules.values()):
                    counts = np.bincount(ids, pixel).astype(int)
                    estimates[i, j], hit = estimate(counts, ids)
                    boundary[j] += hit
            ok = np.isfinite(estimates)
            err = estimates[ok.all(axis=1)] - tau
            observed = metrics(err)
            sampled = metrics(err[boot.integers(len(err), size=(resamples, len(err)))])
            # Column zero is ScoreQuant. Resampling whole rows preserves pairing.
            ci = np.percentile(sampled[:, :1] - sampled, [2.5, 97.5], axis=0)
            for j, name in enumerate(rules):
                effects = np.column_stack((observed[0] - observed[j], ci[:, j].T))
                values = np.r_[observed[j], effects.ravel()]
                rows.append(
                    f"{tau},{b},{name},{len(err)},{sum(~ok[:, j])},{boundary[j]},"
                    + ",".join(f"{v:.8f}" for v in values)
                )
    return "\n".join(rows) + "\n"


def main() -> None:
    """Run the paired study and optionally save its summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="CSV destination (default stdout)")
    output = parser.parse_args().output
    if output is None:
        print(study(), end="")
    elif is_fast_mode() and output.resolve() == EVIDENCE.resolve():
        parser.error("Choose a temporary output for fast mode.")
    else:
        output.write_text(study(), encoding="utf-8")


if __name__ == "__main__":
    main()
