# ScoreQuant toward 1.0

This is the only backlog. Keep each row current at handoff. Record shipped changes in
[the changelog](CHANGELOG.md) and commands in [development](docs/development.md).
Release requires technical readiness and explicit owner approval of the API.
JOSS and mathematical publication proceed independently.

## What remains before publication

The owner approved the 43 stable entries in [the API inventory](docs/api.md), additive
diagnostic records and format-1 archive support. The local package and browser wheel are
1.0.0. Publication requires separate owner authorization.

| Decision | Required evidence | Status |
| --- | --- | --- |
| Can users compare methods fairly? | Freeze every reusable rule on training rows. Compare on matched held-out events, including losses and failed fits. | Complete. Higgs, classifier and FlowCyt comparisons are in the [benchmark](website/benchmark/index.mdx). |
| Can the public API support a new application? | A fresh agent uses only the wheel and public docs, then reproduces a new measurement in a clean environment. | Complete. The [four-counter study](examples/fluorescence.py) reproduces the [paired results](examples/outputs/fluorescence.csv). Human adoption remains untested. |
| Is the public contract ready? | Review application findings, signatures, defaults, required keys and old archives. | Approved. The [compatibility fixture](tests/fixtures/api_1x.txt) supplements the documentation inventory and historical archive tests. |
| Is the candidate ready to tag? | Pass the [local gate](docs/development.md#handoff-gate) and wheel rehearsal, then verify the exact candidate commit in full CI, Site and a branch-only Release rehearsal. | Local gate, wheel smoke, benchmark and portal checks passed. Remote verification and publication authorization remain open. |

**Next action.** Review the local changes and choose a candidate commit for remote
verification. Run full CI on Linux with Python 3.12 and 3.13 and macOS with 3.13. Check
the formal audit, paper and JOSS builds, site assembly and distributions on that same
revision. A pull request alone exercises only one platform. A push to main deploys
the site. A version tag can publish to PyPI.

**Publication.** Set the actual release date in the citation and changelog when known.
Repeat the affected checks on the final revision. Do not tag or publish without authorization.

## What the evidence supports

- **Higgs.** With floating calibration, all four rules using the three scores beat
  equal-width log-odds cuts in both held-out directions. With a matched soft optimizer,
  ordinary D and profiled D each win once. Keep the two-template likelihood comparison
  separate from the seven-point slope study.
- **Classifier ratios.** The median paired retention difference between D and k-means
  is zero at all three training sizes. Both use a single estimated score. Increasing
  classifier training data improves retention more than changing the binning rule here.
- **FlowCyt.** At eight bins, score clustering keeps slightly more estimated information,
  yet the fitted rule has lower patient error. Keep the five-bin control and thirty-bin
  uncertainty exercise separate.
- **Fluorescence.** The four counters improve lifetime RMSE over equal-width gates in
  all nine simulated settings. Equal-count gates win at 1 ns with 35% background.
  Full timing data win throughout. These conclusions assume a calibrated detector
  and a single decay component.
- **Michelson.** The positive gap persists at three resolutions. The bound applies
  to each finite grid.

## Engineering follow-up

Retain the installed JAX default and explicit NumPy runtime. A separate lightweight
installation needs a tested default-install story. The isolated NumPy probe verifies
portable prediction, without promising bitwise equality across backends or devices.

Keep the existing performance baselines. All twelve quality checks matched. Under
concurrent load, prediction exceeded the timing limit. The benchmark passed without
changing thresholds on a quieter host. For 20,000 rows, three fresh processes took
3.50–3.67 seconds for the first k-means fit and 0.23–0.27 seconds for the median
of three subsequent fits. Compare like-for-like runs on a pinned machine before
drawing conclusions about performance.

## Research program

**Next research action.** Seek a variance-sensitive bound for rare cells (R5).
Then prioritize estimating learned-score error without oracle access (R4).
The R2 through R5 proofs await independent review. The practical question is when
a finite optimum can be deployed as a simple score-space rule and what information
that restriction costs. Each project should end in a precise theorem or a reproducible
counterexample. A negative result that rules out a proposed guarantee is useful.

### R1. What geometry survives nuisance profiling?

**Established in the draft.** For a fixed finite set of distinct positive-weight scores,
ordinary nonsingular D has exact exchange-to-Voronoi geometry. The Lean proof covers
this exact result. The following profiled results have rational checks and written
arguments only. They are pending independent mathematical review.

- With fixed centroids, strict realization by one positive-definite metric is equivalent
  to feasibility of finitely many linear inequalities on a symmetric matrix bounded
  below by the identity. The eight-atom example fails in the efficient metric yet works
  in another metric with minimum squared-distance advantage 47/4.
- In the six-atom example, the unique optimum has profiled information 256. A point
  inside the triangle of one cell belongs to another. The best convex-cell value is
  5547/22. Thresholds on the first coordinate attain it. The loss is 85/22 in
  information units. A randomized assignment attains 4944/19, a lower bound on
  the randomized optimum. No claim of novelty or minimal sample size is made.

**Verification.** The paper enumerates 90 partitions. An independent integer
cross-product test checks 540 ordered assignments. The score-plane diagram shows
the triangle and the threshold solution. Next, seek a short human proof or a Lean
certificate. Do not infer a generic profiled compiler from a feasible instance.

**Literature to compare.** Separate the trace result for
[convex sufficient-statistic quantizers](https://research.hacettepe.edu.tr/en/publications/on-the-optimality-of-sufficient-statistics-based-quantizers-4/)
from the Schur complement here. Check the partition and impurity results cited in the
paper. Distinguish the fixed-centroid question from
[large-margin metric learning](https://jmlr.csail.mit.edu/beta/papers/v10/weinberger09a.html).
Record hypotheses and prior art in the manuscript before claiming a contribution.

### R2. Does the obstruction disappear as atoms become small?

**Established in the draft.** For one interest coordinate, one nuisance and
three cells, regular randomized local maxima assign mass only to nearest
projected centers. The projection depends on the retained information.
With negligible tie mass this gives a deterministic rule almost surely.
For atomless score laws, purification preserves the moments even with ties.

- The six-atom split at 4/19 admits two improving transfers. Also moving 1/19
  of atom one gives 124609/475. The global randomized value remains open.
- At most six fractional atoms suffice to preserve masses and moments.
  With bounded scores, cell masses and nuisance information bounded away
  from zero, the rounding error is linear in maximum atom mass. The upper
  bound on stationary loss is quadratic. A supported rounding can lose
  2/3 in the limit when nuisance information vanishes.
- The rational checker and regression tests cover all fourteen transfers,
  finite differences, permutation invariance, support reduction and both
  conditioning regimes. The proofs are outside the Lean development.

**Open.** Determine attainment on the regular domain and the global
six-atom supremum. Distinguish loss for one rounding from the gap between
optima. Keep randomized channels outside the hard-label library.

### R3. What is a numerical compilation certificate worth?

**Established in the draft.** Sum the weighted squared distances of changed rows to
their old and destination centres in the original inverse information metric.
For costs a and b with b below one, the determinant ratio is at least (1+a)(1−b).
Exact nearest assignment gives the sharp lower bound 1−b² and quadratic loss
in changed mass for bounded metric radius. The four-corner family can lose rank
even as the largest individual gain tends to zero.

**Verification.** Rational examples cover sharpness, weak information and empty cells.
Both backends reproduce a strict loss. Default ordinary D fits on the four study
inputs reproduced their labels. At relaxed tolerance the bound predicted a gain
on Michelson. The public compiler and its refusal behaviour remain unchanged.

**Open.** Seek independent review before exposing diagnostics. For Lean, isolate
the determinant inequality for two positive semidefinite updates first. The
existing rank-two relocation proof covers only a single move. Roundoff enclosures
and population guarantees remain separate questions.

### R4. How trustworthy is retention from a learned score?

**Established in the draft.** For fixed labels and weights, the worst relative
directional score error bounds changes in retention angles. The ordinary D
interval allows singular retained information. A separate relative bound for
profiled retention requires well-conditioned full and retained matrices.
A scalar example attains the angular endpoint. Exact ratio closure and
vanishing mean-square error coexist with a retention gap of 0.36.

**Verification.** All 90 paired oracle comparisons satisfied the bound.
Five intervals spanned the entire range. The ten FlowCyt patients illustrate
changes of measure. The twelve Higgs shifts separate fixed labels from
reassignment. See the [paper guide](research/paper/README.md) for reproduction.

**Open.** Obtain a score error budget without an oracle. A bound for changing
labels or a refitted rule needs additional assumptions.

### R5. When does a training result generalize?

**Established in the draft.** Independent IID evaluation of a frozen rule
with bounded scores gives simultaneous finite-sample matrix bounds and a
D-retention interval. The bias identity accounts for empty and rare cells.

**Verification.** A second proof bounds within-cell scatter after a fixed
change of units. On 16,000 paired trials all three finite intervals covered.
For weak scores at 4096 rows, mean width fell from 1 to 0.1047. For rare
scores it remained 0.9614. Conditioning on disjoint axes improves the latter
to 0.0603 under extra support assumptions. See the [paper guide](research/paper/README.md).

**Open.** Control rare directions without assuming disjoint axes. Check
all support assumptions independently of evaluation. Model selection and
approximation error remain separate questions.

## Release history and owner decisions

0.3.0 established the beta release. 0.4.0 consolidated the two task APIs, five public
submodules, dtype-aware thresholds, rank checks and chunked kernels. The portal, four
walkthroughs, benchmark page, citation metadata, pyhf comparison and both manuscript
drafts are in place. Git and the changelog retain the detailed history.

Before arXiv, arrange independent mathematical review. For JOSS, supply ORCID,
affiliation, acknowledgements and accurate AI-use wording. Zenodo, outreach and a
conda-forge recipe after 1.0 remain separate owner decisions. Signed weights, new
backends and generic profiled compilation are outside this release.

## Historical size targets

Lines of code per area (Python, TypeScript, CSS, Markdown, Lean), excluding committed data
(JSON evidence, fixtures, generated portal data) and lockfiles. Re-measure before release:
`git ls-files <area> | grep -E '\.(py|ts|tsx|mjs|css|mdx|md|lean|yml)$' | xargs wc -l | tail -1`.

| Area | After M0 | 18 Oct 2026, after M2–M4 | Budget | Holds |
| --- | ---: | ---: | ---: | --- |
| `src/` | 9.6k | 9.8k | 9.5k | the library |
| `tests/` | 9.8k | 10.4k | 8k | library behaviour, counterexample tests, walkthrough evidence, one prose tier |
| `examples/` | 11.5k | 11.7k | 8k | the four walkthrough studies, the Lloyd counterexample, the Ideas toys |
| `docs/` | 1.6k | 1.7k | 2k | user guide, API guide, symbol reference, glossary, development, system design |
| `website/` | 12.6k | 10.8k | 10k | landing, get-started, walkthroughs, Ideas, research page |
| `research/` | 2.9k | 3.3k | 5k | Lean proofs, the arXiv paper, the JOSS paper |
| `benchmarks/` | 1.1k | 1.1k | 1.1k | timing and quality harness, profiler |

Before M0 the repository tracked 935 files and about 160k lines; after it, 322 files and 86k lines
including data. Use these as review prompts. Preserve scientific checks and regression coverage.
