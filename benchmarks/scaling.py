"""Measure first and repeated CPU k-means fits in one fresh process per shape."""

from __future__ import annotations

import json
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np


def measure(backend: str, rows: int, dims: int, bins: int) -> None:
    import scorequant as sq

    scores = sq.ScoreSample(np.random.default_rng(2026).normal(size=(rows, dims)))
    execution = sq.ExecutionConfig(backend=backend, precision="float64", device="cpu")
    times = []
    quality = []
    for _ in range(4):
        start = perf_counter()
        fit = sq.fit_quantizer(
            scores,
            n_bins=bins,
            execution=execution,
            criterion=sq.NormalizedTrace(),
            config=sq.KMeansConfig(seed=7, solver_restarts=1, max_iter=10),
        )
        quality.append(float(fit.train_report.arithmetic_mean_retention))
        times.append(perf_counter() - start)
    np.testing.assert_allclose(quality, quality[0], rtol=1e-10, atol=0)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            dict(
                backend=backend,
                rows=rows,
                dims=dims,
                bins=bins,
                cold_seconds=times[0],
                warm_median_seconds=float(np.median(times[1:])),
                peak_mib=rss / (2**20 if sys.platform == "darwin" else 1024),
                retention=quality[0],
            )
        )
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for shape in ((100_000, 4, 8), (20_000, 32, 16), (20_000, 8, 128)):
            for name in ("numpy", "jax"):
                subprocess.run([sys.executable, __file__, name, *map(str, shape)], check=True)
    else:
        measure(sys.argv[1], *map(int, sys.argv[2:]))
