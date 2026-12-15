#!/bin/sh
# Exercise the packaged code outside the checkout with only wheel dependencies.
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
version=$(uv version --short)
uv build --out-dir "$work/dist"
uv venv "$work/venv"
cd "$work"
uv pip install --python venv/bin/python dist/*.whl
JAX_ENABLE_X64=1 uv run --python venv/bin/python python -I - "$version" <<'PY'
import sys
import numpy as np
import scorequant as sq

assert sq.__version__ == sys.argv[1]
scores = np.random.default_rng(7).normal(size=(120, 2))
for backend in ("numpy", "jax"):
    execution = sq.ExecutionConfig(backend=backend)
    fit = sq.fit_quantizer(sq.ScoreSample(scores), n_bins=4, criterion=sq.NormalizedTrace(),
                           config=sq.KMeansConfig(seed=5), execution=execution)
    predicted = fit.quantizer.predict_scores(scores, execution=execution)
    if backend == "jax":
        np.save("jax-labels.npy", predicted, allow_pickle=False)
    loaded = sq.Quantizer.load(fit.quantizer.save(backend + ".sqz"))
    for target in ("numpy", "jax"):
        np.testing.assert_array_equal(predicted, loaded.predict_scores(
            scores, execution=sq.ExecutionConfig(backend=target)))
print("Wheel smoke passed", sq.__version__, sq.__file__)
PY
# Probe portability separately. This intentionally omits declared dependencies.
uv venv minimal
uv pip install --python minimal/bin/python --no-deps "numpy>=2" dist/*.whl
uv run --python minimal/bin/python python -I - <<'PYTHON'
import importlib.util
import numpy as np
import scorequant as sq

assert importlib.util.find_spec("jax") is None
scores = np.random.default_rng(7).normal(size=(120, 2))
execution = sq.ExecutionConfig(backend="numpy")
rule = sq.Quantizer.load("jax.sqz")
np.testing.assert_array_equal(rule.predict_scores(scores, execution=execution),
                              np.load("jax-labels.npy", allow_pickle=False))
print("NumPy-only deployment probe passed")
PYTHON
