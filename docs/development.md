# Development

How to run every part of the repository. The contract is [`AGENTS.md`](../AGENTS.md); the design
is [`system-design.md`](system-design.md). This page is not published.

## Toolchain

| Tool | Version | Used for |
| --- | --- | --- |
| `uv` | any recent | every Python environment, command, build and lock |
| Node | >=20; CI builds `website/.node-version` (24.19.0) | the portal only |
| pnpm | `packageManager` in `website/package.json`, via `corepack pnpm` | the portal only |

Corepack is not bundled with Node 25+; install it once with `npm install -g corepack@latest`.
Always run `corepack pnpm` from inside `website/`. A `[WARN] Unsupported engine` line is a
warning, not a failure.

## The library

```bash
uv sync --all-extras --all-groups --locked
JAX_ENABLE_X64=1 MPLBACKEND=Agg uv run pytest -n auto -m "not docs_execution"   # library tier
JAX_ENABLE_X64=1 MPLBACKEND=Agg uv run pytest -n auto -m docs_execution         # prose tier
JAX_ENABLE_X64=0 MPLBACKEND=Agg uv run pytest tests/test_float32.py             # float32 leg
```

The prose tier executes the README, documentation and portal code fences. A bare `uv run pytest`
runs everything. Use `-n auto` for full runs only; `tests/conftest.py` pins each xdist worker to
one compute thread so JAX workers do not fight over cores. X64 is an application choice: the
package never changes global JAX configuration.

Ruff enforces annotations and bans `typing.Any`; `ty check src` type-checks the package.

## Reference documentation (MkDocs)

```bash
uv run mkdocs serve            # http://127.0.0.1:8000
uv run mkdocs build --strict   # what CI runs
```

The API reference is collected from docstrings by mkdocstrings; `docs/api.md` is the hand-written
guide and the inventory of the stable API. `development.md` and `system-design.md` are excluded
from the published site, and `tests/test_readme.py` checks the exclusion list.

## The portal (Docusaurus)

```bash
cd website
corepack pnpm install --frozen-lockfile
corepack pnpm start          # http://localhost:3000/scorequant/
corepack pnpm prepare:runtime  # refresh the installed browser wheel before e2e
corepack pnpm validate       # generate + typecheck + lint + unit tests + build
corepack pnpm exec playwright install --only-shell chromium  # once per browser revision
corepack pnpm test:e2e       # Playwright against the production build
```

`start` and `validate` run `generate` first, which calls Python generators through `uv run` from
the repository root (`website/scripts/*.py`); they need the synced environment above.
`corepack pnpm build` also downloads the pinned Pyodide release and builds the ScoreQuant wheel
for the browser runtime, so it needs network access.

Generated and committed — never hand-edit:
- `website/src/generated/*.json`, written by the generators from `examples/` outputs and `src/`.

The browser-side Python is `website/static/runtime/python/scorequant_browser_lab.py`;
`tests/test_browser_lab.py` runs it under CPython against committed fixtures.

The stylesheets in `website/src/css/` are listed in cascade order in `docusaurus.config.ts`.

If Playwright cannot start its web server (some sandboxes kill it), start
`corepack pnpm exec docusaurus serve --host 127.0.0.1 --port 4173 --no-open` yourself; the suite
reuses a running server.

### Both sites together

```bash
uv run mkdocs build --strict
cd website && corepack pnpm assemble:site
```

This writes `.pages-preview/` (portal at the root, MkDocs at `/docs/`) and checks that every
portal link into the reference resolves. It does not deploy: `site.yml` deploys on a push to
`main`.

## Examples

Every example honours `SCOREQUANT_EXAMPLE_FAST`: any non-empty value shrinks sizes and budgets.
Use `examples/_env.py`'s `is_fast_mode()` and `example_scale(full, fast)` in example code.

### Check ordinary D compilation

Run `OMP_NUM_THREADS=2 uv run python -m examples.compilation` from the root with
`SCOREQUANT_EXAMPLE_FAST` unset. This reads the committed studies and prints the
changed weight, residual costs, signed log-determinant loss, upper bounds and scan
time for each fit. A negative loss means a gain. Fast mode uses smaller inputs.
The [paper guide](../research/paper/README.md) explains the comparison.

### Check learned-score retention

Run `JAX_ENABLE_X64=1 OMP_NUM_THREADS=2 uv run python -m examples.score_stability`
with `SCOREQUANT_EXAMPLE_FAST` unset for the paired classifier simulations,
FlowCyt patient comparison and shifted Higgs tables. The command prints results
without changing the walkthrough data. Fast mode reduces replicates and fit budgets.
Run `JAX_ENABLE_X64=1 uv run pytest tests/test_score_stability.py` for the matrix and invariance checks.

### Check independent evaluation

Run `OMP_NUM_THREADS=2 uv run python -m examples.frozen_rule` with fast mode
unset for the coverage table in the [paper guide](../research/paper/README.md).
Compare original, scatter and axis widths on the same draws. The last two
use support bounds from the generator. Fast mode reduces the trial count
and the larger sample size.
Run `uv run pytest tests/test_frozen_rule.py` for the moment and interval checks.

Run `OMP_NUM_THREADS=2 uv run python -m examples.rare_retention` for the
two-coordinate fixed-anchor limit. Run `OMP_NUM_THREADS=2 uv run python -m examples.adaptive_anchors`
for binary and interpolated choices on independent training and evaluation counts.
Use the full known support to set both norm bounds, including unseen atoms.
Run `OMP_NUM_THREADS=2 uv run python -m examples.robust_anchors` without fast mode
to compare worst pilot limits and worst gains over the midpoint. The last two
rates are stress cases excluded from selection. The summary takes the largest
paired mean excess width over the five pilot rates.
Run `uv run python -m examples.proxy_retention`
for the conditional score experiment on fixed rows. Compare the printed widths
and coverage counts with the [paper guide](../research/paper/README.md).
Run `JAX_ENABLE_X64=1 uv run pytest tests/test_rare_retention.py tests/test_score_stability.py`
for the determinant, support and conditional moment checks.

### Four photon counters

Run `OMP_NUM_THREADS=2 uv run python -m examples.fluorescence` with fast mode unset.
The CSV compares a frozen joint D rule, equal-width gates, reference quartiles and
all timing channels on the same simulated pixels. Fit failures count all attempts.
Bias and root mean square error use the common successful pixels. Each paired difference
subtracts the comparator from ScoreQuant, so a negative RMSE difference favors ScoreQuant.
Compare the output with `examples/outputs/fluorescence.csv`. The fitted likelihood and
simulation assume one exponential decay with a uniform background in a fixed time window.
They omit timing drift, detector blur and pileup.

Run `uv run python -m examples.fluorescence_drift` for a separate population
calculation at 2 ns with 15% background. Freeze the same counters. In turn,
make each channel 2% longer, tilt the uniform background linearly from half
to one and a half times its nominal mass, or delay one quarter of hits by
two channels with overflow in the last channel. These are illustrative
perturbations. No measured instrument response is assumed.

The profiled fraction uses the correct perturbed model with background
fraction as nuisance. The shift comes from fitting the nominal model to
the population histogram. It excludes pixel noise. All four methods shift
by about −0.0392 ns under clock drift. With tilted background the fitted
counters retain 0.848 of the profiled information yet the nominal fit shifts
by −0.1184 ns. Under delay they retain 0.837 and shift by +0.0363 ns.

### Reproduce the studies

Run from the root with the locked environment. The full commands overwrite tracked evidence.
Keep fast runs in temporary output directories. A quick test of the FlowCyt fixture is
independent of the large sample.

```bash
uv run python -m examples.cell_population --fixture examples/data/flowcyt_fixture.npz --quick
```

The full dataset is gitignored. It is licensed CC BY-NC-SA 4.0, separately from ScoreQuant's
MIT license, and anything derived from it inherits attribution and share-alike.

For the published settings use a fresh shell and run the following. The thread limit keeps
the classifier fits from oversubscribing the host. The HEP likelihood reads the templates
from the preceding command.

~~~bash
unset SCOREQUANT_EXAMPLE_FAST
export JAX_ENABLE_X64=1 MPLBACKEND=Agg OMP_NUM_THREADS=2
uv run python -m examples.michelson_phase
uv run python -m examples.profiled_geometry
uv run python -m examples.door3_classifier
uv run python -m examples.fluorescence --output examples/outputs/fluorescence.csv
uv run python -m examples.hep_classifier
uv run python -m examples.hep_classifier.pyhf_fit
uv run python -m examples.cell_population --fixture flowcyt-results/flowcyt_sample_20000.npz \
  --full --operating-bins 8 --uncertainty-bins 30 --output-dir examples/outputs
uv run python -m examples.cell_population.transport
uv run python -m examples.benchmark_baselines
(cd website && corepack pnpm generate)
uv run pytest tests/test_evidence_suite.py tests/test_cell_population.py tests/test_walkthrough_facts.py
~~~

For FlowCyt, use the bounded archive and its sibling JSON manifest. To obtain them when
absent, run `uv run python -m examples.cell_population --download-sample flowcyt-results/flowcyt_sample_20000.npz --max-per-patient 20000 --sample-blocks 16`.
Generate the CSV corpus if needed with `uv run python -m examples.cell_population --download-full-csv-dir flowcyt-results/data_original`.
The transport audit also requires the original thirty `Case_<id>.csv` files in
`flowcyt-results/data_original/`. Compare hashes with the source manifest before replacing
published evidence. The audit compares class proportions and raw channel means by patient.
It does not train a model on the corpus. Preserve attribution and licensing on derived data.

The five-bin negative control uses seed 2028, the first regular training start in the ten-seed audit. Keep all refusals in the evidence. The headline rule uses seed 2026. Its coverage is in `scientific_closure.eight_bin_coverage`. The secondary thirty-bin simulation remains in `uncertainty`.

Review scientific changes before accepting generated diffs. Compare the Michelson finite-grid
gap across resolutions, the paired classifier quantiles, both HEP holdout directions and
FlowCyt convergence by patient. Ignore elapsed times and process memory in numerical comparisons.
Run `uv run python website/scripts/generate_showcase.py --force` only when intentionally rebuilding
the separate fixture-scale table. Keep `research/paper/michelson-d-geometry.png` synchronized
with the generated geometry figure.

## Lean proofs

```bash
cd research/formal && lake exe cache get && lake build --wfail
```

Needed only when `research/formal` changes; CI runs it with `leanchecker` and an axiom audit.
See `research/formal/README.md`.

For paper changes run `uv run python research/paper/check_numbers.py` and
`JAX_ENABLE_X64=1 uv run pytest tests/test_counterexamples.py`. Build the manuscript with
`(cd research/paper && tectonic --outdir "$(mktemp -d)" main.tex)` or use latexmk as in CI.

## Benchmarks

```bash
JAX_ENABLE_X64=1 uv run python benchmarks/bench.py --check benchmarks/baselines.json \
  --time-tolerance 10 --quality-rtol 1e-6
```

Run single-process, as the baselines were measured. Quality is the regression signal, not time.
Regenerate after an intentional change with `--regenerate benchmarks/baselines.json --repeats 1`.

For memory and startup costs run `JAX_ENABLE_X64=1 uv run python benchmarks/scaling.py`
on an idle machine. Each shape and backend starts in a new process. The first call includes
compilation and initialization, then three calls give a warm median. Peak RSS includes the
interpreter, libraries and allocator. Compare runs on the same host, dtype and dependency
versions. Investigate sustained slowdowns with the profiler before updating baselines.

## Releasing

Review `tests/fixtures/api_1x.txt` alongside the API inventory before approval.
It records the approved call signatures, members and required top-level diagnostic keys.
Review any differences against supported calls. Do not refresh it merely to pass a failing test.

A pull request runs only the Linux 3.13 test leg. Verify the same candidate commit on
Linux 3.12 and 3.13 and macOS 3.13 via full CI, and check Site separately. Rehearse
Release on a branch ref only. A version tag can publish, and a push to main deploys the site.

When the owner pushes a `v*` tag, `release.yml` re-runs
the gate, checks the tag against the packaged version, runs `twine check` and publishes through
PyPI Trusted Publishing (project `scorequant`, workflow `release.yml`, environment `pypi`).

Rehearse with `sh tests/smoke_wheel.sh`. This builds into a fresh directory, installs
the wheel with its declared dependencies and runs isolated Python outside the checkout.
It checks the version and cross-backend predictions after saving and loading each rule.
A second isolated probe loads the JAX-trained archive with only NumPy installed. This tests runtime portability outside the normal dependency contract. The build ignores old files under `dist/`.

After owner API approval, update `pyproject.toml`, `CITATION.cff`, the changelog and
`website/static/runtime/manifest.json` together. Refresh the lock with uv and the browser
wheel with `corepack pnpm prepare:runtime`. Check the package classifier and version links.
Require the supported CI matrix, scientific checks and local gate before tagging.
JOSS and arXiv review proceed independently. Only the owner authorizes publication.

## Handoff gate

```bash
uv run ruff check . && uv run ruff format --check .
uv run ty check src
JAX_ENABLE_X64=1 MPLBACKEND=Agg uv run pytest -n auto
JAX_ENABLE_X64=0 MPLBACKEND=Agg uv run pytest tests/test_float32.py
uv build
uv run mkdocs build --strict
```

Run the relevant checks above after each change. Before handoff, update the active rows in
`ROADMAP.md` with verified outcomes, blockers and the next action. Report the exact checks
run and any skipped gate. Do not create a separate session log.

Add `corepack pnpm validate` and `test:e2e` in `website/` when the portal changed, and the Lean
build when `research/formal` changed.
