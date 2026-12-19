# API guide

ScoreQuant has a small top level and five public submodules. The top level is what a first fit
needs. Each submodule answers a question you will know you have; none is needed to fit anything.

**Top level.** The two tasks, `optimize_partition` and `fit_quantizer`; the sources `ScoreSample`,
`ObservationSample` and `IntegrationSource` (with its `GaussLegendreConfig`), plus `ScoreSchema` and
`ScoreProvenance` to say what the score columns are; the providers `ScoreProvider`, `ScoreFunction`
and `LinearComponentScore`; the criteria `DOptimality`, `ProfiledDOptimality` and
`NormalizedTrace`; the solver configurations and `ExecutionConfig`; `Quantizer`, the rule you
deploy, save and load; the reports `information_report`, `efficient_score_bound` and
`retention_uncertainty`; and the errors.

**Submodules.**

- `scorequant.ratios`: density-ratio providers (`DensityRatioScore`, `CentralLogRatioScore`), their
  parameterizations, `RatioProvenance`, the prior correction and the closure diagnostic.
- `scorequant.information`: the information algebra behind the reports.
- `scorequant.certify`: the exchange-stability and global-optimality certificates.
- `scorequant.results`: every result and report type, for annotations and `isinstance` checks.
- `scorequant.plotting`: optional Matplotlib figures, outside the stable API.

`import scorequant as sq` also makes the first four available as `sq.ratios`, `sq.information`,
`sq.certify` and `sq.results`; `scorequant.plotting` is imported on its own. Every supported object
has one public route: it is exported either by the top level or by one submodule, never both.

The sections below follow that order. The generated [reference](symbols/index.md) covers every
public object.

## Stability contract for 1.x

The tables inventory the supported surface and its public members, the top level first and then
each submodule, whose names are written relative to `scorequant`.
**Stable** preserves names, call semantics, configuration fields and member meaning across 1.x.
**Diagnostic** preserves existing report fields and their meaning; minor releases may add fields.
**Unstable** promises nothing: names, signatures and output may change in any release.
Removal or renaming of a stable or diagnostic name requires a warning for at least one minor
release before removal. Such removals require a major version change.
The tested Python versions are 3.12 and 3.13. Installation permits later versions.
Keep the score schema, preprocessing and reference point alongside a saved rule. Within 1.x,
readers will accept format-1 archives. Unsupported versions raise `ContractError`.
Catch `ContractError` to correct inputs and `RefusalError` to inspect a failed mathematical
condition via its `counterexample` attribute. Both inherit from `ScoreQuantError`.
All `to_dict()` payloads are additive diagnostic state, including those on stable inputs and
`Quantizer`; they are not persistence formats. Consumers must tolerate additional keys.
`Quantizer.save` / `load` use the separate format-1 compatibility promise.
Function arguments, field shapes and numerical semantics remain specified by their reference
docstrings and the contracts below. Result prediction/evaluation and compilation methods remain
stable operations even though their returned reports are diagnostic. No report implies a
global or population guarantee beyond its stated criterion, sample and tolerance.

### Top level

| Public name | Stability | Fields | Methods and properties |
| --- | --- | --- | --- |
| `ContractError` | Stable | — | — |
| `DExchangeConfig` | Stable | `method`, `rank_rtol`, `seed`, `initializer_restarts`, `max_iter`, `batch_moves`, `solver_restarts`, `init`, `gain_tolerance`, `first_improvement`, `collapse_duplicates` | `to_dict` |
| `DOptimality` | Stable | `name` | `to_dict` |
| `ExecutionConfig` | Stable | `backend`, `precision`, `device` | `to_dict` |
| `GaussLegendreConfig` | Stable | `order`, `max_points` | — |
| `IntegrationSource` | Stable | `bounds`, `density`, `quadrature` | `materialize` |
| `KMeansConfig` | Stable | `method`, `whiten`, `rank_rtol`, `seed`, `solver_restarts`, `max_iter`, `tolerance`, `record_every` | `to_dict` |
| `LinearComponentScore` | Stable | `components`, `coefficients`, `component_names`, `variables`, `provenance` | `schema`, `evaluate_components`, `score` |
| `MahalanobisLloydConfig` | Stable | `method`, `rank_rtol`, `seed`, `initializer_restarts`, `max_iter`, `guard`, `gain_tolerance`, `collapse_duplicates` | `to_dict` |
| `NormalizedTrace` | Stable | `name` | `to_dict` |
| `ObservationSample` | Stable | `observations`, `weights` | — |
| `ProfiledDOptimality` | Stable | `interest`, `name` | `named`, `interest_indices`, `resolve`, `to_dict` |
| `Quantizer` | Stable | `transform`, `centers`, `metric`, `schema`, `provenance`, `criterion`, `execution` | `n_bins`, `rank`, `input_dim`, `information_kind`, `predict_scores`, `evaluate_scores`, `to_dict`, `save`, `load` |
| `RefusalError` | Stable | `counterexample` | — |
| `ScalarDPConfig` | Stable | `method`, `whiten`, `rank_rtol`, `max_rows` | `to_dict` |
| `ScoreFunction` | Stable | `function`, `provenance`, `schema` | `score` |
| `ScoreProvenance` | Stable | `kind`, `description`, `reference_point`, `metadata`, `ratio` | `exact_fisher`, `to_dict` |
| `ScoreProvider` | Stable | — | `provenance`, `score` |
| `ScoreQuantError` | Stable | — | — |
| `ScoreSample` | Stable | `scores`, `weights`, `provenance`, `schema` | — |
| `ScoreSchema` | Stable | `parameters` | `dimension`, `index`, `select`, `to_dict` |
| `SoftVoronoiConfig` | Stable | `method`, `whiten`, `rank_rtol`, `seed`, `initializer_restarts`, `kmeans_max_iter`, `kmeans_tolerance`, `max_iter`, `learning_rate`, `gradient_clip`, `temperature_end_ratio`, `record_every` | `to_dict` |
| `efficient_score_bound` | Stable | — | — |
| `fit_quantizer` | Stable | — | — |
| `information_report` | Stable | — | — |
| `optimize_partition` | Stable | — | — |
| `retention_uncertainty` | Stable | — | — |

### `scorequant.ratios`

| Public name | Stability | Fields | Methods and properties |
| --- | --- | --- | --- |
| `ratios.CentralLogRatioScore` | Stable | `predict`, `deltas`, `class_priors`, `description`, `metadata`, `schema` | `provenance`, `score` |
| `ratios.DensityRatioScore` | Stable | `ratio`, `parameterization`, `provenance`, `schema` | `from_classifier`, `score` |
| `ratios.IntensityParameterization` | Stable | `coefficients` | `n_components`, `scores` |
| `ratios.MixtureParameterization` | Stable | `reference_fractions`, `reference_component` | `n_components`, `scores` |
| `ratios.RatioClosureReport` | Diagnostic | `normalizers`, `max_residual` | `to_dict` |
| `ratios.RatioProvenance` | Stable | `estimator`, `parameterization`, `coefficients`, `reference_fractions`, `reference_component`, `training_priors`, `calibration`, `deltas`, `gauges` | `to_dict` |
| `ratios.ratio_closure_report` | Stable | — | — |
| `ratios.ratios_from_posteriors` | Stable | — | — |

### `scorequant.information`

| Public name | Stability | Fields | Methods and properties |
| --- | --- | --- | --- |
| `information.binned_fisher_information` | Stable | — | — |
| `information.efficient_scores` | Stable | — | — |
| `information.fisher_information` | Stable | — | — |
| `information.fractional_fisher_information` | Stable | — | — |
| `information.profiled_information_report` | Stable | — | — |

### `scorequant.certify`

| Public name | Stability | Fields | Methods and properties |
| --- | --- | --- | --- |
| `certify.CertificationConfig` | Stable | `method`, `max_nodes`, `max_rows`, `gain_tolerance` | `to_dict` |
| `certify.certify_partition` | Stable | — | — |
| `certify.exchange_stability_report` | Stable | — | — |

### `scorequant.results`

| Public name | Stability | Fields | Methods and properties |
| --- | --- | --- | --- |
| `results.EfficientScoreBound` | Diagnostic | `upper_bound`, `labels`, `efficient_scores`, `n_bins`, `interest` | `gap_to`, `to_dict` |
| `results.FisherTransform` | Stable | `matrix`, `eigenvectors`, `eigenvalues`, `retained_eigenvalues`, `rank_rtol`, `threshold`, `whiten` | `input_dim`, `rank`, `dropped_directions`, `apply`, `to_dict` |
| `results.GeometryReport` | Diagnostic | `maximum_voronoi_violation`, `guaranteed_violation_gain`, `maximum_violation_gain`, `maximum_separation_residual`, `violating_moves`, `evaluated_moves`, `voronoi_consistent`, `separation_certified`, `gain_tolerance` | `to_dict` |
| `results.InformationReport` | Diagnostic | `fisher_unbinned`, `fisher_binned`, `retained_matrix`, `retained_eigenvalues`, `arithmetic_mean_retention`, `geometric_mean_retention`, `logdet_retention`, `bin_weights`, `bin_counts`, `bin_effective_sample_sizes`, `effective_rank`, `rank_threshold`, `psd_residual_min_eigenvalue` | `to_dict` |
| `results.OptimizationTrace` | Diagnostic | `steps`, `centers`, `objective`, `bin_weights`, `train_hard_retention`, `objective_label`, `validation_hard_retention`, `soft_retention`, `temperatures`, `gradient_norms` | `to_dict` |
| `results.PartitionCertificate` | Diagnostic | `status`, `objective`, `labels`, `upper_bound`, `gap`, `nodes_explored`, `incumbent_was_optimal` | `to_dict` |
| `results.PartitionResult` | Diagnostic | `labels`, `training_scores`, `cell_weights`, `cell_score_sums`, `cell_score_means`, `information_full`, `information_partitioned`, `objective`, `transform`, `transformed_centers`, `metric`, `criterion`, `config`, `execution`, `train_report`, `provenance`, `accepted_moves`, `scans`, `exchange_stable`, `best_remaining_gain`, `objective_history`, `positive_weight_mask`, `lloyd_iterations`, `accepted_lloyd_steps`, `geometry`, `profiled_report`, `profiled_geometry`, `schema` | `n_bins`, `rank`, `information_kind`, `report`, `compile_quantizer`, `to_dict` |
| `results.ProfiledGeometryReport` | Diagnostic | `metric`, `maximum_positive_violation`, `maximum_theoretical_bound`, `maximum_bound_residual`, `violating_moves`, `evaluated_moves`, `bound_certified` | `to_dict` |
| `results.ProfiledInformationReport` | Diagnostic | `interest`, `nuisance`, `schur_unbinned`, `schur_binned`, `nuisance_unbinned`, `nuisance_binned`, `objective`, `logdet_retention`, `geometric_mean_retention`, `interest_rank`, `nuisance_rank`, `schema` | `interest_names`, `nuisance_names`, `describe`, `to_dict` |
| `results.QuantizerResult` | Diagnostic | `quantizer`, `criterion`, `config`, `execution`, `trace`, `labels`, `train_report`, `validation_report`, `provenance`, `hardening_gap`, `source_kind`, `train_profiled_report`, `validation_profiled_report` | `centers`, `metric`, `transform`, `schema`, `n_bins`, `rank`, `information_kind`, `predict_scores`, `evaluate_scores`, `report`, `to_dict` |
| `results.RetentionUncertainty` | Diagnostic | `estimate`, `standard_error`, `confidence_interval`, `confidence_level`, `n_observations`, `status` | `to_dict` |
| `results.StabilityReport` | Diagnostic | `stable`, `best_gain`, `best_move`, `objective`, `n_bins`, `criterion`, `gain_tolerance` | `to_dict` |

### `scorequant.plotting`

| Public name | Stability | Fields | Methods and properties |
| --- | --- | --- | --- |
| `plotting.plot_information` | Unstable | — | — |
| `plotting.plot_optimization` | Unstable | — | — |
| `plotting.plot_partition` | Unstable | — | — |
| `plotting.plot_summary` | Unstable | — | — |

`ScoreProvider` requires `provenance` and `score(observations)`; optional schema discovery
is unchanged. Python standard exception members are inherited normally. `__version__` is
package metadata, outside the callable surface above. Non-underscored helper names in implementation
modules do not become supported APIs merely by being importable: the tables are the supported
entry-point inventory. Only the five submodules above are public; every other module, `_` modules
and `solvers/` included, is private.

### Diagnostic serialization keys

Dataclass serializers use the fields listed above unless overridden below. Nested objects follow
their own diagnostic serializer; arrays become JSON-ready lists. Additional keys may appear in a
minor release, so consumers should select the keys they need rather than require exact equality.

| Serializer | Keys differing from the field inventory |
| --- | --- |
| `FisherTransform.to_dict()` | Adds `rank`, `dropped_directions`. |
| `ScoreProvenance.to_dict()` | Adds derived `exact_fisher`. |
| `PartitionResult.to_dict()` | Omits `training_scores`, `positive_weight_mask`; adds `information_kind`. |
| `QuantizerResult.to_dict()` | Omits the `quantizer` object; adds `centers`, `metric`, `transform`, `schema`, `information_kind`. |
| `Quantizer.to_dict()` | Adds `format_version`, `input_dim`, `n_bins`, `rank`; this diagnostic includes `execution`, while the saved artifact is backend-free. |

## Which task, which criterion, which solver

<!-- generated: solver-matrix (do not edit by hand; run `pnpm generate:data`) -->
| Configuration | `optimize_partition` | `fit_quantizer` | Contract |
| --- | --- | --- | --- |
| `DExchangeConfig` | `DOptimality`, `ProfiledDOptimality` | `DOptimality` | Exact gain formula. Check exchange_stable at the configured tolerance and scan limit |
| `MahalanobisLloydConfig` | `DOptimality`, `ProfiledDOptimality` | `DOptimality` | A batch is adopted only if the exactly rebuilt objective improves; optional exact-exchange guard |
| `KMeansConfig` | — | `NormalizedTrace` | Weighted $k$-means in whitened score space |
| `SoftVoronoiConfig` | — | `DOptimality`, `ProfiledDOptimality` | Differentiable soft optimization then hardening, with the hardening gap reported |
| `ScalarDPConfig` | — | `DOptimality` | The exact global interval solution for rank-one score space |
<!-- /generated: solver-matrix -->

A pair that is absent from this table is refused before any optimization starts. Read a result in
this order: the information kind it reports (exact model or supplied-score surrogate), the sample
it was evaluated on, the retained rank, the hard D-efficiency, the worst-direction diagnostics,
then the convergence or certificate status.

---

# Core

## Top-level tasks

### `optimize_partition`

<!-- snippet: skip -->
```python
optimize_partition(
    scores,                       # ScoreSample, or a raw score array
    *,
    weights=None,
    n_bins,
    criterion=None,
    config=None,
    provenance=None,
    initial_labels=None,
    execution=None,
) -> PartitionResult
```

This is fixed-sample assignment. `scores` is either a `ScoreSample` — the same weighted score law
`fit_quantizer` takes, carrying its own weights, schema and provenance — or a raw score array with
`weights` and `provenance` supplied separately. Passing a sample together with either keyword is
rejected rather than silently resolved. An observation source is deliberately not accepted:
converting observations to scores stays an explicit `provider.score(X)`, so the fixed-sample
boundary remains visible. It accepts `DOptimality` or `ProfiledDOptimality` with either
`DExchangeConfig` (exact positive-gain relocation) or `MahalanobisLloydConfig` (guarded
nearest-centroid batches). A batch is adopted only when the exactly rebuilt objective strictly
improves, because the frozen-metric batch step is not monotone on its own; with the default
`guard="exchange"` the exchange engine then checks the result. Inspect
`exchange_stable` and `best_remaining_gain` before relying on stability. A scan limit can
stop exchange while an improving move remains.

`initial_labels` starts the solver from a supplied `[N]` labeling instead of its own seeding, which
is how `efficient_score_bound(...).labels` is used as an initializer. Zero-weight rows carry no
measure and their labels are ignored, identical score rows are merged before the solver runs and
must therefore already agree on their bin, and every requested cell must remain nonempty
afterwards. Supplied labels replace the seeding of the first exchange restart only, so `init` and
`initializer_restarts` still govern any further restart and one call can compare both starts; the guarded
Mahalanobis-Lloyd solver starts from them directly.

### `fit_quantizer`

<!-- snippet: skip -->
```python
fit_quantizer(
    source,
    *,
    provider=None,
    validation=None,
    n_bins,
    criterion=None,
    config=None,
    diagnostics="endpoints",
    execution=None,
) -> QuantizerResult
```

Use the [criterion and solver table](#which-task-which-criterion-which-solver) to choose a pair.
For a reusable rule that targets selected parameters with nuisance parameters present,
pair `ProfiledDOptimality` with `SoftVoronoiConfig`. To preserve joint information about
all parameters, use `DOptimality`. With exchange or guarded Mahalanobis-Lloyd, the library
first optimizes ordinary D labels and then compiles the verified rule.

A `ScoreSample` already contains scores, so supplying a provider raises an error.
Observation and integration sources require a provider. The validation sample must
match the training score dimension. When both samples declare a `ScoreSchema`, their
parameter names must also match in order. Validation serves only as a diagnostic.

`diagnostics` controls how many recorded center snapshots are re-scored into
`trace.train_hard_retention` and `trace.validation_hard_retention`: `"final"` scores only the
terminal snapshot, `"endpoints"` (the default) scores the first and terminal snapshots, and
`"full"` scores every snapshot, matching the historical behavior. Unscored snapshots hold `nan` so
the returned history stays aligned with `trace.steps`; `centers`, `labels`, and both reports are
unaffected.

`ScalarDPConfig` pairs with `DOptimality` only and requires the effective score space to be rank
one after `rank_rtol` projection; a higher rank is rejected by name. On that rank the D-optimal
partition has ordered interval cells, so the weighted interval dynamic program returns the global
optimum rather than a local one, and `max_rows` bounds its exact quadratic work.

## Naming the score coordinates

A score matrix is a table of partial derivatives, one column per model parameter. The order is
meaningful but invisible, which is bearable in a two-parameter toy and dangerous in a real problem
with dozens of components. `ScoreSchema` declares the names:

<!-- snippet: skip -->
```python
schema = sq.ScoreSchema(("T cells", "B cells", "monocytes", "mast cells", "HSPCs"))

sample = sq.ScoreSample(scores, weights, schema=schema)

criterion = sq.ProfiledDOptimality(interest=("HSPCs",))
```

Names are resolved to score columns exactly once, at the public task boundary, so every solver,
report and certificate downstream still works in indices. `ProfiledDOptimality` accepts either
form and refuses a mixture of the two; declaring names against a sample that carries no schema
fails by name rather than guessing. Reports then print `interest: HSPCs` instead of `(4,)`.

A schema answers only *what each coordinate means*. Where the numbers came from and at which
reference point stays with `ScoreProvenance`, and the two are validated against each other rather
than each carrying a reference point that can drift.

Providers may supply the schema for the observation-space routes. `LinearComponentScore` derives
it from the component names it already declares; `ScoreFunction` and the ratio providers
`ratios.DensityRatioScore` and `ratios.CentralLogRatioScore` accept `schema=` explicitly. It then reaches `PartitionResult.schema` and
`QuantizerResult.schema`.

## The score-provider contract

`ScoreProvider` is a runtime-checkable protocol, not a closed union. Any object with a
`provenance` and a `score` method is a provider:

<!-- snippet: skip -->
```python
class MyExternalScore:
    provenance = sq.ScoreProvenance(kind="estimated_ratio")

    def score(self, observations):
        return my_package.evaluate(observations)
```

`score` takes observations alone; the execution backend is ambient context established by the
public task, so an external implementation needs no knowledge of `ExecutionConfig`. A provider may
also expose `schema`, which is used when present and is not part of the required contract. The
built-in providers are convenience implementations of this protocol.

## Sources, providers, and density ratios

Sources carry the measure (`ScoreSample`, `ObservationSample`, `IntegrationSource`); providers
carry the observation-to-score map. Importance ratios for a sample drawn from a proposal
distribution belong in the source weights, never in a provider. There is one provider per kind of
model:

- **Scores you can write down**: `ScoreFunction(function)`, an exact or estimated callable
  `[N, D] -> [N, P]`.
- **A linear-intensity model**: `LinearComponentScore(components, coefficients)`, named component
  callables and their reference coefficients, scored as \(\phi_k / \sum_j \theta_j \phi_j\).
- **Model density ratios**: `ratios.DensityRatioScore(ratio, parameterization)`, in the submodule
  below.

### Density ratios: `scorequant.ratios`

`DensityRatioScore(ratio, parameterization, *, provenance=None)` pairs a model density-ratio
callback `[N, D] -> [N, K]` with a declared ratio-to-score map: `MixtureParameterization` for a
normalized mixture with one simplex-dependent component (`K - 1` score columns) or
`IntensityParameterization` for an extended linear-intensity model (all `K` columns).
`DensityRatioScore.from_classifier(predict, class_priors, parameterization, ...)` builds the ratio
callback from calibrated posteriors as `ratios_from_posteriors(predict(X), class_priors)` and
always records estimated provenance. `CentralLogRatioScore(predict, deltas, class_priors)` turns
paired minus/plus probabilities from classifiers trained at \(\theta_0\pm\delta\) into central
finite-difference scores.

For ratio arrays already in hand, a parameterization's `scores(ratios)` method is the same map the
provider applies, and `ratios_from_posteriors(posteriors, class_priors)` is the prior correction.
Already evaluated linear components are density ratios in the Lebesgue gauge, so
`IntensityParameterization(coefficients).scores(components)` gives the scores
`LinearComponentScore` would. `ratio_closure_report(ratios, weights)` checks that each ratio column
integrates to one under the declared measure and returns the per-component normalizers with their
largest absolute residual.

<!-- snippet: skip -->
```python
from scorequant.ratios import DensityRatioScore, MixtureParameterization

provider = DensityRatioScore.from_classifier(
    classifier.predict_proba, class_priors, MixtureParameterization(reference_fractions)
)
fit = sq.fit_quantizer(sq.ObservationSample(X), provider=provider, n_bins=8)
```

`ScoreProvenance(kind, ...)` accepts `"unknown"`, `"exact"`, `"autodiff"`, `"estimated_ratio"`,
and `"custom_estimated"`; `exact_fisher` is derived from `kind` and cannot be set independently.
Ratio-derived scores carry a structured `ScoreProvenance.ratio` record (`ratios.RatioProvenance`) naming
the estimator, parameterization, reference fractions or coefficients, reference component,
training priors, calibration method, finite-difference offsets, and the gauge of each ratio column:
the measure it is a density ratio against. Scores cancel only a factor common to every column of
an event, so a record whose declared gauges differ raises `ContractError` when it is built;
`DensityRatioScore.from_classifier` declares `"training_mixture"` for every column. The
[user guide](guide.md#a-classifier-signal-next-to-a-background) shows the one-gauge recipe for a
classifier signal next to a background.

## The deployable rule

A fit produces two different things and they now have two different types. `QuantizerResult` is
the record of the fit — labels, reports, trace, solver diagnostics. `result.quantizer` is the rule
itself:

<!-- snippet: skip -->
```python
fit = sq.fit_quantizer(sample, n_bins=8)

fit.train_report  # what the fit measured
fit.trace  # how it got there

rule = fit.quantizer  # what you deploy
rule.predict_scores(future_scores)
rule.save("flowcyt-8bins.sqz")
```

`Quantizer` carries the transform, centers, optional metric, score schema, provenance and
criterion — and nothing about the training sample. `PartitionResult.compile_quantizer()` returns
one too, under exactly the same theorem-backed conditions as before: compilation is bookkeeping on
an exchange-stable D partition, not a second fit, so it hands back a rule rather than something
that impersonates a new training result.

`QuantizerResult.predict_scores` remains the one prediction verb and delegates to the rule;
`centers`, `metric`, `transform` and `schema` read through to it.

### The artifact format

`Quantizer.save` writes a zip archive holding one `manifest.json` and one `.npy` member per array.

- **Versioned.** The manifest declares a `format_version`, and a reader refuses a version it does
  not know by name rather than interpreting a field it has never seen.
- **Not a pickle.** Arrays are written with `allow_pickle=False`, so loading an artifact executes
  no code from the file.
- **Backend-free.** A rule fitted on the JAX backend loads and predicts in a process where JAX is
  not importable, which is the other half of the NumPy backend: fit offline, deploy where the
  fitting stack is not installed.

<!-- snippet: skip -->
```python
rule = sq.Quantizer.load("flowcyt-8bins.sqz")
bins = rule.predict_scores(scores, execution=sq.ExecutionConfig(backend="numpy"))
```

This is a durable format, unlike `to_dict()` on the result types, which stays JSON-ready
diagnostic state.

## Execution

Every public entry point takes `execution=`, an `ExecutionConfig`, and the default is JAX. The
configuration selects the numerical runtime only; it never changes what is being optimized, and
the package never touches global JAX configuration on your behalf (enabling 64-bit arithmetic is
an explicit choice you make in the application, typically through `JAX_ENABLE_X64=1`).

<!-- snippet: skip -->
```python
sq.ExecutionConfig(backend="jax", precision="preserve", device="default")
```

- **`backend`** is `"jax"` (default) or `"numpy"`. The NumPy backend is the portable CPU runtime:
  it runs the same shared mathematics through the same solvers, which is what lets a rule fitted
  here predict where JAX is not installed, including in the browser Lab. It is not a second solver
  tree, so the two backends agree to floating-point tolerance on the same inputs and seeds, and
  the conformance suite holds them to that.
- **`precision`** is `"preserve"` (default: float32 and float64 inputs keep their dtype, integer
  and lower-precision inputs are promoted to float32), `"float32"`, or `"float64"`. JAX keeps
  float64 only with 64-bit mode enabled in the application: without it, `"preserve"` computes in
  float32 and warns once, and `"float64"` is refused. Default tolerances follow the working dtype:
  each is its float64 value or a few epsilon of the working dtype, whichever is larger.
  `gain_tolerance` is \(10^{-10}\) in float64 and about \(1.2\times10^{-6}\) in float32, the rank
  threshold \(10^{-10}\) and about \(1.2\times10^{-5}\), so float32 stability and geometry
  certificates sit just above its rounding noise. A tolerance you set is used unchanged,
  and results record the value they were computed at.
- **`device`** is `"default"`, `"cpu"`, `"gpu"`, or `"tpu"`. NumPy accepts only the default CPU
  device; JAX resolves the first available device of the requested family.

Results remember the execution they were fitted under: `PartitionResult.execution` and
`QuantizerResult.execution` record it, `to_dict()` serializes it, and every follow-up computation
on the result, `predict_scores` included, reuses it unless you pass an override.

<!-- snippet: skip -->
```python
fit = sq.fit_quantizer(sample, n_bins=8, execution=sq.ExecutionConfig(backend="jax"))
fit.predict_scores(scores)  # runs on the recorded JAX execution
fit.predict_scores(scores, execution=sq.ExecutionConfig(backend="numpy"))  # override per call
```

A saved `Quantizer` is backend-free: the artifact stores arrays, not an execution. A loaded rule
defaults to JAX when it is importable and to NumPy otherwise, whatever device it was fitted on, and
`predict_scores(..., execution=...)` still overrides per call. Public
arrays are always `numpy.ndarray` whichever backend produced them.

## Errors

Every exception the library raises deliberately is a `scorequant.ScoreQuantError`. A
`ContractError` (also a `ValueError`) means change the call: the arguments alone are enough to
see the problem. A `RefusalError` means the library declined a valid request because a
theorem-backed condition fails on your data, not on the call, and `error.counterexample` names
the registry entry that forces the refusal.

<!-- snippet: skip -->
```python
try:
    fit.compile_quantizer()
except sq.RefusalError as error:
    print(error, error.counterexample)
except sq.ContractError as error:
    raise  # the call itself needs to change
```

`compile_quantizer()` and a degenerate profiled `fit_quantizer` raise `RefusalError`, which is
not a `ValueError`.

### Budgets

| Parameter | Class | Default | Meaning |
|---|---|---|---|
| `max_iter` | `KMeansConfig` | 100 | Lloyd iterations per restart |
| `kmeans_max_iter` | `SoftVoronoiConfig` | 100 | Lloyd iterations per initialization restart |
| `max_iter` | `SoftVoronoiConfig` | 1000 | Adam updates; the annealing schedule runs all of them |
| `max_iter` | `DExchangeConfig` | `None` (run to stability) | complete candidate scans |
| `max_iter` | `MahalanobisLloydConfig` | 100 | guarded batch iterations |
| `max_nodes` | `CertificationConfig` | 2 000 000 | branch-and-bound nodes before `budget_exhausted` |

These govern how long a solver may run. Every iteration cap is `max_iter`, prefixed with the
inner solver it belongs to when a configuration has two (`kmeans_max_iter`). Thresholds follow
the same rule: `tolerance` is a relative objective-change tolerance (`kmeans_tolerance` for the
soft solver's initializer), `gain_tolerance` an absolute log-determinant gain, and `rank_rtol` the
relative eigenvalue threshold of the informative subspace. A separate set of parameters governs how big a problem it
may accept: `solver_restarts` (8 on `KMeansConfig`, 1 on `DExchangeConfig`) and
`initializer_restarts` (8 on the soft, exchange, and Lloyd configs) control how many restarts a
solver tries, while `ScalarDPConfig.max_rows` (20 000) and `CertificationConfig.max_rows` (64,
ceiling 512) cap how many rows a solver will accept before refusing outright.

---

# Advanced

## The efficient-score upper bound

<!-- snippet: skip -->
```python
efficient_score_bound(
    scores,
    *,
    interest,
    weights=None,
    n_bins,
    config=None,
) -> EfficientScoreBound
```

Efficient-score domination bounds the profiled information of every `n_bins`-cell rule of the full
score space by the between-cell information of the full-data efficient score under that rule. For
one parameter of interest the maximizing rule has ordered interval cells and is found exactly, so
`upper_bound` is a certificate rather than an estimate, reported in the same log-determinant
convention as `PartitionResult.objective` under `ProfiledDOptimality`. `gap_to(partition_result)`
returns the remaining slack and is nonnegative up to floating-point error; `labels` doubles as the
`initial_labels` initializer for profiled exchange. More than one interest column raises
`NotImplementedError`, because a multivariate efficient score would need a multivariate solver and
the result would no longer be certified.

## Held-out retention uncertainty

<!-- snippet: skip -->
```python
retention_uncertainty(
    scores,
    assignments,
    *,
    n_bins=None,
    confidence_level=0.95,
    rank_rtol=None,
) -> RetentionUncertainty
```

A retention number is a point estimate. `retention_uncertainty` attaches a standard error and a
two-sided Wald interval to the geometric-mean retention of a *frozen* rule evaluated on rows it never
saw: independent, equally weighted draws from the reference law at which the model's true scores are
evaluated, whose `scores` are those true scores and whose `assignments` come from `predict_scores`.
The estimate is the same uncentred plug-in that `information_report` reports on a full-rank sample;
the standard error is the influence-function estimate of the audited central limit theorem for that
plug-in. The interval covers the sampling variability of the evaluation draw under that theorem's
conditions — positive cell probabilities, finite fourth moments, positive definite full and
between-cell moments, positive asymptotic variance — and none of them can be read off an array: a
positive empirical rank does not certify a population eigenvalue floor. The theorem is asymptotic. An
infinite fourth moment puts a law outside it, and heavy tails, including laws that satisfy every
condition, can cause material undercoverage at moderate sample sizes. The reading of the number as
Fisher retention needs the evaluation law to be the model's reference law, where the true score has mean
zero; on rows from another law the same arithmetic estimates an uncentred determinant ratio, not that
retention. The endpoints are never clipped, so an interval can extend below zero or above one.

Read `status` before the numbers. `ok` gives all three. `insufficient_cells` means the rule declares
at most \(d\) cells, empty ones included: the rank ceiling makes the population retention zero at the
reference law whatever the sample rank, the plug-in is the upward-biased endpoint estimator, and
nothing is reported. `singular_full_information` means the sample lost one of the supplied score
directions, so the retention of all of them is undefined; nothing is reported rather than a silently
projected surrogate, which is what `information_report` would show. `singular_retained_information`
means the between-cell moment is numerically rank deficient on this sample: the diagnostic reports
zero by its numerical-rank convention and withholds the interval. The exact plug-in can still be
positive below the threshold; this sample-side refusal does not identify the population rank.
Population singularity is a separate boundary of the Wald theorem
(`RETENTION-PLUGIN-SINGULAR-ENDPOINT-RATE`). `degenerate_variance` means the
influence values cancelled to rounding noise, so the standard error is zero and the interval is
withheld. The test is \(\mathrm{rms}(B) \le \tau\,\mathrm{rms}(M)\), with \(B_i\) the bracket of the
influence value, \(M_i\) the sum of the magnitudes of its three terms, and \(\tau\) the dtype's rank
threshold, \(10^{-10}\) in float64 and about \(1.2\times10^{-5}\) in float32. `rank_rtol` moves only
the full-moment rank guard; the between-cell test and this threshold stay at the dtype default.
This numerical guard can suppress small positive influence variance; it is not a finding that the
population variance is zero.

Scores from a classifier or any other estimator are not true scores. Their reported retention
carries a separate proxy bias that this error bar never measures; the score-error budget bounds that
bias only under truth-dependent error and conditioning assumptions, and AUC or calibration alone does
not certify it. Weighted samples, rules refitted on the evaluation rows and profiled \(D_s\)
retention are outside this diagnostic.

## Certificates: `scorequant.certify`

<!-- snippet: skip -->
```python
exchange_stability_report(
    scores,
    labels,
    *,
    weights=None,
    criterion=None,
    rank_rtol=None,
    gain_tolerance=None,
) -> StabilityReport

certify_partition(
    scores,
    *,
    weights=None,
    n_bins,
    incumbent=None,
    criterion=None,
    rank_rtol=None,
    config=None,
) -> PartitionCertificate
```

`exchange_stability_report` runs exactly one complete exact scan of a supplied labeling and
nothing else, so labels from any source — a `guard="reject"` batch result, an external tool, a
hand edit — can be checked before they are trusted. It reports the exact objective, the best
remaining gain, and the improving `(row, destination)` move when one exists. The cell count comes
from the labels, and every declared cell must hold positive weight. Stability is always a verdict
at a tolerance: match `gain_tolerance` to the configuration that produced the labels, and read it
back from `StabilityReport.gain_tolerance`. The default is the solvers' dtype-aware default. Pass
`gain_tolerance=0.0` to ask the strict question instead.

`certify_partition` decides global optimality by branch and bound with the singleton-completion
upper bound: unassigned atoms are left as singleton cells, so refinement monotonicity of the log
determinant bounds every completion of a partial assignment. It starts from an incumbent — normally
`PartitionResult.labels`, otherwise one default exchange — and returns `status="optimal"` only when
the tree was exhausted; a spent node budget returns `status="budget_exhausted"` with the best
outstanding bound and the remaining `gap`. The search is exponential, so `CertificationConfig`
guards both the node count and the number of distinct score atoms, refusing an oversized instance
by name. Certification currently supports `DOptimality` only. The profiled Schur complement is also
Loewner-monotone on a fixed block decomposition, but profiled certification needs its own
singular-block policy and validated objective bounds; it is not implemented. Neither entry point ever runs implicitly during fitting.

## Result semantics

`PartitionResult` has labels, cell statistics, information matrices, `rank`, `accepted_moves`,
`scans`, `lloyd_iterations`, `accepted_lloyd_steps`, `exchange_stable`, and `best_remaining_gain`,
but no prediction method. One scan is one complete evaluation of every admissible relocation; with
the default `batch_moves` a single scan may relocate many rows, so `accepted_moves` normally
exceeds `scans`. The two Lloyd counters stay zero unless the guarded batch solver ran, and
`objective_history` records every accepted step of every phase in order. Its `compile_quantizer()`
raises `RefusalError` on an unstable or geometrically degenerate result.

Geometry diagnostics are criterion-specific and never shared. A `DOptimality` result carries
`geometry`, a `GeometryReport` measuring the largest Mahalanobis-Voronoi violation of the terminal
metric, the guaranteed log-determinant gain such a violation would leave on the table, the largest
exact gain it actually leaves, and the cell-separation residual against the leverage bound; a
`ProfiledDOptimality` result carries `profiled_geometry` instead and leaves `geometry` as `None`.
The two describe different objects — a strict Voronoi rule that exchange stability forces, and an
efficient semimetric whose Voronoi rule a stable profiled partition may violate — so one shared
name would claim an implication that does not hold.

`GeometryReport` is a certificate at a tolerance, recorded as `gain_tolerance` and taken from the
configuration that produced the labels. `voronoi_consistent` means `maximum_violation_gain <=
gain_tolerance`: no Voronoi violation is worth more than the threshold the solver stopped at. It is
not a claim at tolerance zero, and on a large sample it must not be — the Theorem-3 guaranteed gain
falls like \(1/N^2\), so past roughly a million rows a few rows legitimately sit a hair past a cell
boundary inside the float64 default \(10^{-10}\). `compile_quantizer()` reads that certificate
rather than demanding bit-exact label reproduction, so on such a partition `predict_scores` on the
training scores differs from `PartitionResult.labels` on those boundary rows and nowhere else; the
partition's labels stay authoritative for the fixed sample. Assignment itself is unchanged —
`argmin` decides, resolving a tie toward the lowest cell index. The bound concerns admissible
individual relocations priced against the original partition, not simultaneous reassignment or
global or population loss. Positive tolerance can admit coincident centers and singleton ties;
result construction separately refuses inadmissible positive-weight prediction disagreements.
Zero-weight rows remain predictable without a label-reproduction guarantee. The report uses
numerical exact-formula gains in the retained coordinates, not interval arithmetic.

`QuantizerResult.predict_scores(scores)` is the only prediction method. `evaluate_scores` assigns
new scores with the frozen rule and computes supplied-score information. The stored transform,
centers, and optional common metric define its score-space geometry; `rank`, train/validation
reports, hardening gap, solver contract, source kind, and score provenance remain inspectable.
`OptimizationTrace.objective_label` names the units of the recorded objective, because solvers do
not share one convention: `"whitened_sse"` is a minimized weighted within-cell squared error in
Fisher-whitened coordinates, while `"logdet_retained"` and `"profiled_logdet"` are maximized log
determinants. Two traces are comparable only under the same label.
Both result types expose `information_kind`: it is `exact_fisher` only for exact/autodiff
provenance and `supplied_score_surrogate` otherwise.

## Shape and measure contracts

- Scores: finite `[N, P]`, `N > 0`, `P > 0`.
- Observations: finite `[N, D]`.
- Weights: finite nonnegative `[N]` with at least one positive value.
- Classifier central probabilities: positive `[N, P, 2]`, normalized on the final axis.
- Multiclass posteriors: nonnegative `[N, K]`, row-normalized, with positive normalized priors.
- Model density ratios: finite nonnegative `[N, K]`, defined up to a common event-wise factor.
- Integration bounds: finite `[D, 2]` with strictly ordered endpoints and an explicit density.

Numerical null directions are projected out. Scores are never centered. `to_dict()` returns
JSON-ready diagnostic state but is not a durable artifact format.
