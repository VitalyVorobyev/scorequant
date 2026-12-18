# ScoreQuant toward 1.0

This is the only backlog. Keep each row current at handoff. Record shipped changes in
[the changelog](CHANGELOG.md) and commands in [development](docs/development.md).
Release requires technical readiness and explicit owner approval of the API.
JOSS and mathematical publication proceed independently.

## Product work in priority order

| Package | Depends on | Acceptance and status |
| --- | --- | --- |
| 1. Numerical foundations | — | Implemented. Empty bins divide safely. K-means reports the returned state at convergence and at a cap. Both adapters have regression tests. |
| 2. Installation and API | 1 | Locally checked. The public inventory covers fields and methods, the clean wheel round-trips both ways across backends. Owner review remains open. |
| 3. Guarantees | 1 | Updated exact versus numerical compilation, capped exchange and rank explanations. Keep exact witnesses, the finite D proof and numerical boundary tests green. |
| 4. Michelson | 3 | Reproduced the six-bin result at three resolutions. The bound is finite-grid and the log gap stays positive. |
| 5. Classifier ratios | 3 | Reproduced thirty paired datasets and an exactly normalized, uninformative ratio. Check quantiles against individual runs. |
| 6. FlowCyt | 3 | Verified the eight-bin composition and paired patient errors. The walkthrough uses mixed bins to explain how mast cells can be estimated. Keep the five-bin control and thirty-bin uncertainty study separate from the operating point. |
| 7. HEP | 3 | Verified opposite-half pyhf comparisons, four extra splits, two energy-scale slopes and finite-template variance sensitivity. The walkthrough compares each half's score retention with its own bound. |
| 8. Performance | 1 | Chunked Lloyd assignments and measured six shape/backend combinations. Investigate sustained timing changes with repeated isolated runs before moving baselines. |
| 9. Onboarding | 2–8 | Verified fit, independent evaluation, prediction and archive reload. Both site builds, checked links and desktop/mobile browser suites pass locally. |
| 10. Release candidate | 1–9 | Local gate and wheel smoke passed. Pending supported CI matrix, owner API sign-off, classifier and citation/version updates and explicit publication authorization. |

**Next product action.** Review the stable inventory in `docs/api.md` with the owner.
Keep JAX as the installed default and NumPy as an explicit runtime. The wheel pulls JAX,
jaxlib and Optax even for NumPy users. The isolated NumPy-only probe loaded a JAX-trained rule and reproduced
its labels, but removing those dependencies from the normal wheel would break the
default install. Reconsider a separate packaging route only with a tested default-install
story. Do not promise bitwise equality across backends, dtypes or devices.

**Portal onboarding.** The home page follows photons from detector positions
to counters. Get started converts Gaussian hits to scores and counts an independent
exposure at the reference centre. Both site builds, reference links and desktop
and mobile browser checks passed locally.

**Portal guides.** Ideas now starts with detector questions. The benchmark
pairs each Higgs evaluation with its own bound and uses readable comparison
tables on phones. Research distinguishes the exact finite theorem from
numerical compilation and independent evaluation.

**Next portal action.** Check the path from the retention essay to the API
guide when users encounter missing uncertainty estimates. Keep finite-sample
research separate from the public plug-in interval.

**Performance follow-up.** Quality matched all twelve benchmark baselines. On this host
the 20,000-row k-means case took about 3.3 times the stored time, within the loose CI
limit. Separate compilation and repeated fits on a pinned machine before attributing
this to a code change. Keep the existing baselines until then.

## Research program

**Next research action.** Seek a variance-sensitive bound for rare cells.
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
