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
| 6. FlowCyt | 3 | Reproduced paired patient errors, eight- and thirty-bin uncertainty, seed refusals and bounded versus full sampling checks. Keep the five-bin control separate from the operating point. |
| 7. HEP | 3 | Reproduced opposite-half pyhf fits, four extra splits in both directions, two energy-scale slopes and the finite-template variance sensitivity. |
| 8. Performance | 1 | Chunked Lloyd assignments and measured six shape/backend combinations. Investigate sustained timing changes with repeated isolated runs before moving baselines. |
| 9. Onboarding | 2–8 | Verified fit, independent evaluation, prediction and archive reload. Both site builds, checked links and desktop/mobile browser suites pass locally. |
| 10. Release candidate | 1–9 | Local gate and wheel smoke passed. Pending supported CI matrix, owner API sign-off, classifier and citation/version updates and explicit publication authorization. |

**Next product action.** Review the stable inventory in `docs/api.md` with the owner.
Keep JAX as the installed default and NumPy as an explicit runtime. The wheel pulls JAX,
jaxlib and Optax even for NumPy users. The isolated NumPy-only probe loaded a JAX-trained rule and reproduced
its labels, but removing those dependencies from the normal wheel would break the
default install. Reconsider a separate packaging route only with a tested default-install
story. Do not promise bitwise equality across backends, dtypes or devices.

**Performance follow-up.** Quality matched all twelve benchmark baselines. On this host
the 20,000-row k-means case took about 3.3 times the stored time, within the loose CI
limit. Separate compilation and repeated fits on a pinned machine before attributing
this to a code change. Keep the existing baselines until then.

## Research program

**Next research action.** Derive the first variation in R2 and tackle
the gap between indivisible and divisible observations. The practical question is when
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

Start with one interest coordinate, one nuisance, three cells and bounded scores.
Keep the reference score law fixed. Compare deterministic assignments of distinct
atoms, randomized kernels on those atoms and deterministic partitions of nonatomic laws.
Do not simulate randomization by passing duplicate rows to the library, which merges them.

1. Derived in the draft. Moving a fraction t of the fifth atom from cell two to cell
   one gives a rational objective maximized at t = 4/19 along this path. Its endpoints
   recover the deterministic and convex optima. Holding all other atoms fixed limits
   what this calculation can say about the global randomized optimum.
2. At a regular randomized optimum derive the first variation for transferring mass
   between cells. Test the conjecture that positive assignments minimize squared distance
   in the efficient semimetric, with splitting possible only on ties. Treat coincident
   projected centers, zero masses and singular nuisance blocks separately.
3. For nonatomic laws with negligible boundary mass, determine when the first variation
   yields a deterministic nearest-cell rule. Regularity and existence need separate proofs.
   Compare with [nuisance-hardened compression](https://arxiv.org/abs/1903.01473) and
   [inference-aware histograms](https://arxiv.org/abs/2003.07186).
4. With minimum cell mass and spectral gaps bounded away from zero, try rounding a
   randomized solution and bounding its loss in terms of the largest atom. Test which
   constants become necessary as the nuisance block approaches singularity.

Success is a proved separation or convergence bound with explicit assumptions. Report
examples where a hypothesis fails. Smooth-cluster simulations are illustrations only.

### R3. What is a numerical compilation certificate worth?

Use the exact D relocation identity. Separate per-move tolerance from total disagreement
mass and the change in hard log determinant. Seek an a posteriori bound from measured
mass, score radius and the smallest retained eigenvalue. Check singleton ties, light rows
and simultaneous relabelings against the existing counterexamples. A useful bound should
narrow as disagreement mass vanishes under fixed conditioning. Keep refusal behavior until
a theorem and backend tests support a change.

### R4. How trustworthy is retention from a learned score?

For a frozen rule first compare true and estimated cell moments in the same measure.
Bound changes in full and retained matrices using a weighted mean-square score error.
State spectral assumptions before converting to relative D-efficiency or profiled loss.
Then separate score estimation, changes in the observation law and refitting the rule.
Use the paired ratio simulations as an oracle, FlowCyt patient variation and HEP shifted
templates as stress tests. Require an interpretable bound or a counterexample showing why
the proposed diagnostic is insufficient. Closure alone cannot certify shape.

### R5. When does a training result generalize?

Start with independent evaluation of a fixed rule, bounded scores and a finite number
of cells. Separate estimation error from optimizer selection and approximation error.
Only then seek uniform control over a specified family of learned partitions. Compare
with [score geometry for quantized samples](https://web.stanford.edu/~aozgur/FisherAllerton.pdf).
Test coverage under rare cells and near-singularity. A population claim requires a proof
and an explicit sampling model. Keep research code outside the stable package.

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
