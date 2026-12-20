# Exchange-stable D-optimal partitions of score vectors

The main result explains when an optimized table of labels gives a rule for a new
observation. Merge identical positive-weight scores. If binned information is
nonsingular, all cells are occupied and no admissible single move improves its
determinant, each score lies strictly closest to its own cell mean in the inverse
binned information metric. The finite theorem has a [Lean proof](../formal/README.md).
The numerical implementation checks the geometry at a positive tolerance.

## How much can the compiled rule lose?

A numerical solver checks one possible move at a time. The rule makes all its
predictions at once. Even when each move would improve the objective by less than
the stopping tolerance, changing the labels together can destroy a direction of
information.

There is a check that uses only the rows whose labels change. Measure each row's
squared distance to its old centre and to its destination centre in the original
inverse information metric. Call the weighted sums of those distances $a$ and $b$,
respectively. Keep the centres fixed for both sums. If $b<1$, the determinant after
recomputing the means is at least $(1+a)(1-b)$ times its original value.

For exact nearest-centre assignment, $a\ge b$. The ratio is then at least $1-b^2$.
The four-corner example attains equality. At $b=1$ the determinant can vanish.
A larger value leaves the check inconclusive. The result concerns the same weighted
sample in a fixed score subspace. The proof is in the draft and awaits independent
review. The floating-point calculation does not enclose roundoff errors.

### An application check

The ordinary D fits on the Michelson grid, the final classifier training sample,
the smaller FlowCyt walkthrough table and each half of the Higgs simulation all
reproduced the positive-weight labels at the default double-precision tolerance.
This checks compilation of an ordinary D partition. The profiled rule and the
direct soft fit in the walkthroughs follow different procedures.

At a deliberately loose tolerance of $10^{-4}$, only Michelson changed labels in
this run. The changed rows carried 0.927% of the weight. Their costs were
$a=0.007659$ and $b=0.007236$. Dropping the old cost would allow a loss of
0.007262 nats. Using both costs predicts a gain of at least 0.000367 nats.
Recomputing the information gave a gain of 0.000454 nats.

The script reports the median time of 21 scans with labels, means and inverse
already available. For $N$ rows, $m$ changes and $d$ coordinates, the scan costs
$O(N+md^2)$ including label comparison. It needs no new nearest-centre search.
Compare timings only on the same host.

## What changes when a nuisance parameter is estimated?

Suppose only the first parameter matters. A good partition must distinguish changes
in that parameter from changes in the second one. For binned information
with entries A, B and C in the upper triangle, the information left after fitting
the second parameter is A − B²/C. A large response to the first parameter helps,
but similar responses to both parameters can make a change ambiguous.

![The unconstrained partition and its best convex alternative](profiled-geometry.png)

Each dot is an equally likely score vector. The numbers identify observations.
The shape and color identify the assigned bin. On the left, point 5 belongs to
the orange bin inside a triangle of blue points. Any convex blue cell must
contain point 5. On the right, two cuts on the first coordinate give the best
possible result with convex cells.

| Allowed assignment | Profiled information | What has been proved in the draft |
| --- | ---: | --- |
| Three convex cells | 5547/22 ≈ 252.14 | Exact maximum, achieved by the two cuts |
| Any deterministic assignment to three occupied cells | 256 | Unique maximum up to bin names |
| Keep the other labels fixed and send point 5 to blue with probability 4/19 | 4944/19 ≈ 260.21 | Maximum along this particular split |
| Also send point 1 to orange with probability 1/19 | 124609/475 ≈ 262.33 | Improvement using two splits |
| Any regular randomized assignment | 125856/431 ≈ 292.01 | Exact maximum, splitting point 1 alone |

This comparison holds for a single finite law. The convexity loss is 85/22,
about 1.5% of the deterministic optimum. The fact that it is positive rules out
a universal convex-cell compiler for finite profiled optima. It gives no typical
loss estimate. Randomization here is a theoretical comparison. ScoreQuant returns
hard labels.

The eight-point example in the same section answers a narrower question. It fails in
the natural efficient metric, yet a different positive-definite metric realizes it.
That distinction is why the six-point triangle matters.

## When can an observation be split?

At the best split of point 5, two of the fourteen possible transfers still
improve information to first order. The best randomized rule starts
from labels `112311` and sends point 1 to cell 2 with probability 355/731.

To bound every rule, freeze its projected cell means. A linear program
with one extra equality puts an upper bound on the original information
at a vertex with at most one split row. A vertex can have empty cells or
singular nuisance information, so the proof treats these cases separately.
The [rational check](check_numbers.py) bounds 1266 paths by quadratic
inequalities and checks all 50 singular two-cell splits. This reduction
preserves an upper bound. Preserving all moments requires a different
argument.

The support count follows from the [extreme points of moment sets](https://arxiv.org/pdf/1204.0249#page=8).
For a fixed nuisance slope the cellwise square is an instance of the
[quadratic transform](https://arxiv.org/pdf/1802.10192#page=4). The
[output score projection](https://arxiv.org/pdf/1903.01473#page=4)
provides the coefficients. Freezing them and imposing one linear
orthogonality equation keeps the lower bound valid at every slope.
The exact certificate concerns the stated six scores. We make no priority
claim for the general reduction.

A separate example on a three-by-two grid has supremum 2/3 but no
regular maximizing kernel. Achieving the supremum would lose the entire
nuisance direction.

At a regular local maximum, a score can only split between cells tied for
nearest projected center. The projection uses the information retained by
the kernel itself. With distinct projected centers and no probability on
the boundaries, the assignment is deterministic almost everywhere.
For an atomless score law, purification preserves all cell masses and
moments even when there are ties.

For three cells in two dimensions, preserving these quantities requires
at most six split atoms. Rounding them costs at most a constant times the
largest atom mass in absolute information error. For stationary assignments
the upper bound on loss is quadratic. Both statements require bounded scores,
positive cell masses and a nuisance block bounded away from zero.
The conditioning example in the paper shows a particular rounding whose
loss approaches 2/3 when nuisance information vanishes.

## Can a learned score overstate retention?

Yes. Two perfectly normalized pairs of component ratios can report 100% and
64% retention for the same labels. Shrinking both scores makes their absolute
error arbitrarily small while leaving that gap intact.

The draft bounds the error relative to the estimated score in the worst
parameter direction. If this ratio is below one, its arcsine bounds the
rotation of each score direction relative to the space of cell averages.
This gives an interval for ordinary D retention. The profiled interval also
needs control of the relative error in cell means. Both comparisons hold
labels and weights fixed. Applying them requires a bound on the score error.

For each of 30 paired simulations, we predicted four bins from the classifier
and used the analytic mixture score to measure retention on those same rows.
The interval uses the measured score error, so it checks the inequality
without estimating uncertainty from data.

| Training events per class | Median absolute retention error | Median interval width | Intervals spanning [0, 1] |
| ---: | ---: | ---: | ---: |
| 15 | 0.1226 | 0.8092 | 5 |
| 60 | 0.0204 | 0.2421 | 0 |
| 300 | 0.0024 | 0.0764 | 0 |

All 90 comparisons fell within the intervals. Even at the largest training
size the typical width considerably exceeds the observed discrepancy.

Two stress tests illustrate changes beyond the theorem. Neither has oracle
scores. On the smaller FlowCyt walkthrough fixture, the frozen eight-bin rule
gave surrogate retention from 0.955 to 0.992 across ten held-out patients.
Each patient supplies a different empirical measure. The audit also measures
the Frobenius distance between each patient's cell moments and the pooled
moments, with uniform probability weights within each sample.

For Higgs, each six-bin profiled rule was fitted on the opposite half.
Across six energy-scale shifts per half, five of the twelve profile intervals
covered all of [0, 1]. At scale 1.10 on evaluation half 1, profiled retention
went from 0.860 to 0.388 with frozen labels. Applying the same rule to the
shifted scores moved 35% of the weight and gave 0.818. Only the comparison
with frozen labels falls under the bound.

## Reproduce the results

From the repository root, recompute the rational examples, check the independent
integer enumeration, and rebuild the illustration and manuscript.

```bash
uv run python research/paper/check_numbers.py
JAX_ENABLE_X64=1 uv run pytest tests/test_counterexamples.py
OMP_NUM_THREADS=2 uv run python -m examples.compilation
JAX_ENABLE_X64=1 OMP_NUM_THREADS=2 uv run python -m examples.score_stability
MPLBACKEND=Agg uv run python -m examples.profiled_geometry
(cd research/paper && tectonic --outdir "$(mktemp -d)" main.tex)
```

The manuscript is also buildable with `latexmk -pdf main.tex` in this directory.
The interferometer figure is a copy of `examples/outputs/michelson-d-geometry.png`.
The profiled results have exact arithmetic checks. They are outside the Lean
development and await independent review.

## What can an independent sample certify?

Freeze the score map and the rule before collecting independent evaluation
rows. The draft bounds both information matrices if the score norm has a
known upper bound. Reusing the evaluation rows to estimate cell means
biases retained information upward. Each occupied cell contributes its
conditional covariance divided by the sample size in conditional expectation.
The proof allows empty cells and awaits independent review.

Run `OMP_NUM_THREADS=2 uv run python -m examples.frozen_rule` with fast mode
unset. Each observation chooses an axis, a fair sign and a radius equally
likely to be one or one half. These are scores at zero in the exponential
family obtained by tilting the atom probabilities by the score vector.
The rule records axis and sign. Squaring the mean radius and dividing by
the mean squared radius gives retention 0.9 along each axis.

The rare case assigns the second axis probability 0.02 instead of half.
The weak case scales that coordinate by 0.02. Both preserve retention.
Merging the signs on the second axis loses rank and gives zero D-retention.

The original interval bounds the full and retained moments separately.
The scatter interval instead bounds the loss within cells. In the weak
case it first undoes the known change of units. The generator guarantees
a unit norm bound and cell diameters at most one half after rescaling,
except when signs merge and the diameter reaches two. Estimating these
bounds from the evaluation rows would invalidate the proof.

The axis interval also uses the known support. Each label identifies its
axis, so the axis probability cancels from each retained fraction. An
unobserved axis contributes the full interval for that fraction. This
shortcut does not apply to a general detector or learned classifier.

Each entry gives mean width and the number of full-range intervals in
2,000 paired trials at nominal 95% confidence. All three finite intervals
covered every time (per-row 95% Wilson interval for coverage, 99.81% to
100%). Each guarantee applies to a procedure chosen before evaluation.
The final column counts plug-in hits among available intervals.

| Law | Rows | Original | Scatter | Axis | Plug-in hits / available |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | 128 | 1 / 2000 | 0.9913 / 1893 | 0.1194 / 0 | 1898 / 2000 |
| Balanced | 4096 | 0.9535 / 2 | 0.1047 / 0 | 0.0221 / 0 | 1906 / 2000 |
| Rare | 128 | 1 / 2000 | 1 / 2000 | 0.2278 / 0 | 742 / 1854 |
| Rare | 4096 | 1 / 2000 | 0.9614 / 0 | 0.0603 / 0 | 1863 / 2000 |
| Weak | 128 | 1 / 2000 | 0.9872 / 1856 | 0.1192 / 0 | 1904 / 2000 |
| Weak | 4096 | 1 / 2000 | 0.1047 / 0 | 0.0221 / 0 | 1905 / 2000 |
| Rank loss | 128 | 1 / 2000 | 1 / 2000 | 0.9931 / 8 | 1821 / 1944 |
| Rank loss | 4096 | 1 / 2000 | 0.7985 / 0 | 0.4858 / 0 | 1885 / 1981 |

At the larger size, rescaling restores the weak case to the precision
of the balanced case. A rare axis still leaves the scatter interval
nearly uninformative. The tighter axis result depends on the extra
structure. Neither improvement guarantees a shorter interval on every draw.

The plug-in covered only 40.0% of available rare-cell trials at the
smaller size (95% Wilson interval 37.8% to 42.3%). Population rank loss
violates its assumptions even if a particular sample passes the rank check.

### What if the rare direction crosses cell boundaries?

Run `OMP_NUM_THREADS=2 uv run python -m examples.rare_retention`. The two-dimensional
bound in the manuscript returns a lower limit. Its interval ends at one. Fix an
anchor in each bin and an upper bound on the distance to it **before evaluation**.
Here the anchors are the signed axis points at radius three quarters, with zero
for a merged bin. They coincide with the population cell means except under the shifted law.
Off-centre anchors can widen the interval even with unlimited data.

The mixed law adds an independent fair sign times 0.05 in the transverse coordinate
of each rare-law atom. Each cell now varies in both coordinates. Its residual norm
is bounded by the square root of 0.065 and its full norm by the square root of 1.0025.
Population retention is 0.8229. The shifted law keeps this support and the same
anchors, but chooses the short radius with probability 0.8. The conditional
means move to radius 0.6 and population retention falls to 0.7874.
These are synthetic checks with known support.
Neither limit uses axis cancellation.

Mean widths for 2,000 paired trials per setting at nominal 95% confidence
use seed 20261220. Each method uses its own error budget. The scatter method
uses twice the anchor radius as a diameter bound.

| Law | Scatter, 128 | Anchor, 128 | Scatter, 4096 | Anchor, 4096 |
| --- | ---: | ---: | ---: | ---: |
| Balanced | 0.9894 | 0.3756 | 0.1047 | 0.1186 |
| Rare | 1 | 1 | 0.9614 | 0.1953 |
| Weak | 0.9877 | 0.3763 | 0.1047 | 0.1186 |
| Rank loss | 1 | 1 | 0.7987 | 1 |
| Mixed | 1 | 1 | 0.9617 | 0.3874 |
| Shifted | 1 | 1 | 0.9682 | 0.8558 |

The anchor limit covered in all 24,000 simulated trials. It was vacuous throughout
the rank-loss study and at 128 rows for rare, mixed and shifted scores. Even at
4096 rows, 937 of 2,000 shifted trials gave the full interval. Both the moment
matrix and the anchor errors changed, so this comparison cannot isolate the
cost of using imperfect anchors. The unseen-event
example in the manuscript gives a lower bound on the probability of a vacuous
result across two laws. It does not explain every failure of this particular method.

### What changes when only the anchors change?

On the shifted law, compare three choices on identical evaluation draws.
Use the support midpoint, the cell mean from 1024 independent training
rows (falling back to the midpoint for missing cells), or the true
conditional mean. For each choice compute the worst residual over the
entire known support. The same script uses seeds 7667 and 7668 for
training and evaluation. Entries give mean width and full-range counts.
Each procedure covered all 2,000 trials at each size.

| Rows | Midpoint | Trained | Exact mean |
| --- | ---: | ---: | ---: |
| 4096 | 0.8549 / 934 | 0.9254 / 1391 | 0.8699 / 1012 |
| 16384 | 0.3814 / 0 | 0.3578 / 0 | 0.3401 / 0 |

The exact mean minimizes expected squared residual, but its maximum
residual exceeds that of the midpoint. The comparison reverses with
sample size. Choosing the shortest interval on the evaluation data
would invalidate the individual coverage argument.

### Can training choose the anchor?

Run `OMP_NUM_THREADS=2 uv run python -m examples.adaptive_anchors`.
The binary rule chooses between the midpoint of each cell's support and the
mean of its training rows. The grid also tries one quarter, one half and
three quarters of the way from midpoint to mean. Each candidate uses one
common interpolation weight across cells. An empty cell keeps its midpoint.

Each trial uses 1024 training rows to estimate the moments in the lower
limit formula. The tail factor uses the planned evaluation size. Both norm
bounds come from the full known support, including unobserved atoms. Choose
the largest pilot value, taking the smallest weight on ties. Freeze that
choice before drawing fresh evaluation counts. This preserves conditional
coverage even when the probabilities change. The pilot itself has no such
guarantee.

Each entry gives mean width and the number of full-range intervals in
2,000 paired trials at nominal 95% confidence. Each procedure covered the
population target in all 24,000 trials. The four methods share evaluation
counts. Results apply to each method separately. The script prints paired
standard errors of width differences and selection counts. It draws
multinomial counts from separate training and evaluation streams.

| Training → evaluation | Rows | Midpoint | Training mean | Binary | Grid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced → balanced | 4096 | 0.1186 / 0 | 0.1198 / 0 | 0.1186 / 0 | 0.1187 / 0 |
| Balanced → balanced | 16384 | 0.1088 / 0 | 0.1096 / 0 | 0.1093 / 0 | 0.1091 / 0 |
| Rare → rare | 4096 | 0.1961 / 0 | 0.2365 / 0 | 0.1987 / 0 | 0.2005 / 0 |
| Rare → rare | 16384 | 0.1314 / 0 | 0.1464 / 0 | 0.1419 / 0 | 0.1380 / 0 |
| Mixed → mixed | 4096 | 0.3839 / 0 | 0.4410 / 4 | 0.3839 / 0 | 0.3847 / 0 |
| Mixed → mixed | 16384 | 0.2404 / 0 | 0.2580 / 0 | 0.2447 / 0 | 0.2445 / 0 |
| Shifted → shifted | 4096 | 0.8532 / 953 | 0.9274 / 1396 | 0.8605 / 989 | 0.8540 / 967 |
| Shifted → shifted | 16384 | 0.3806 / 0 | 0.3571 / 0 | 0.3572 / 0 | 0.3489 / 0 |
| Mixed → shifted | 4096 | 0.8568 / 938 | 0.9298 / 1424 | 0.8569 / 939 | 0.8587 / 950 |
| Mixed → shifted | 16384 | 0.3809 / 0 | 0.4130 / 0 | 0.3884 / 0 | 0.3879 / 0 |
| Shifted → mixed | 4096 | 0.3846 / 0 | 0.5576 / 31 | 0.4083 / 5 | 0.4061 / 1 |
| Shifted → mixed | 16384 | 0.2402 / 0 | 0.3067 / 0 | 0.3060 / 0 | 0.2804 / 0 |

On the shifted law at 4096 rows, all five pilot values were zero in 994 trials.
At 16384 rows the grid chose the three-quarter blend in 1897 trials. It improved
on the midpoint by 0.0317 on average (paired standard error 0.00023).
Transferring from shifted training to mixed evaluation reversed the comparison.
The grid widened the interval by 0.0402 (paired standard error 0.00030).
Keep the midpoint as a baseline whenever the deployment law is uncertain.

### Can one anchor choice protect several mixtures?

Run `OMP_NUM_THREADS=2 uv run python -m examples.robust_anchors`. The two
training laws put probability 0.50 (mixed) or 0.80 (shifted) on the short
radius. Keep the same five blends as above. Reweight the training counts
to short-radius probabilities 0.50, 0.575, 0.65, 0.725 and 0.80, preserving
the empirical proportions within each radius. These five scenarios form
a discrete set. No claim is made about the worst case between them.

Let L(a,q) be the pilot lower limit for blend a and probability q.
The **maximin** choice maximizes the smallest L(a,q). The **gain** choice
maximizes the smallest difference L(a,q) − L(midpoint,q). Since the
midpoint is a candidate, the selected gain is nonnegative on every pilot
scenario. This inequality need not hold on fresh data. Both choices fall
back to the midpoint if a radius is absent. Ties favor the smallest blend.

Freeze each choice using 1024 training observations. In each trial reuse
it across seven independent evaluation samples, including two stress cases
outside the pilot set. Methods share the same sample within each scenario.
For each training law and planned size, use 2,000 pilots. The script prints
pointwise widths, full-range counts, hits and paired standard errors.
All four nominal 95% methods covered in all 56,000 evaluations per method.
These draws share pilots. Coverage is for one procedure at one law.

**Worst excess width over the midpoint.** For each law, average the paired
width differences first. Then take the largest of the five averages.
Positive values mean the method lost to the midpoint somewhere in the set.

| Training | Rows | Original grid | Maximin | Gain |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 4096 | 0.00256 | 0.00625 | 0.00050 |
| Mixed | 16384 | 0.00716 | 0.00727 | 0.00234 |
| Shifted | 4096 | 0.01987 | 0.01980 | 0.00012 |
| Shifted | 16384 | 0.04074 | 0.03803 | 0.00312 |

**Largest mean width in the set.** All methods reached their largest
mean width at 0.80. Entries show that width and the number of full-range
intervals there out of 2,000.

| Training | Rows | Midpoint | Original grid | Maximin | Gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 4096 | 0.85297 / 919 | 0.85513 / 928 | 0.85694 / 942 | 0.85346 / 921 |
| Mixed | 16384 | 0.38023 / 0 | 0.38739 / 0 | 0.38120 / 0 | 0.38096 / 0 |
| Shifted | 4096 | 0.84576 / 890 | 0.84654 / 894 | 0.84639 / 894 | 0.84576 / 890 |
| Shifted | 16384 | 0.38053 / 0 | 0.34878 / 0 | 0.34882 / 0 | 0.37554 / 0 |

With shifted training and 16384 evaluation rows, maximin reduced mean width
at 0.80 by 0.03171 (paired standard error 0.00024). At 0.50 it increased
width by 0.03803 (0.00027). The gain rule limited that increase to 0.00312
(0.00019), choosing the midpoint on 1594 of 2,000 pilots.

**Outside the pilot set.** With the same shifted training and 16384 rows,
maximin widened the interval at 0.35 from 0.20270 to 0.25957 and narrowed it
at 0.95 from 0.54318 to 0.43036. With 4096 rows at 0.95, every method
gave the full range in at least 1999 trials. These results favor keeping
the midpoint when the cost of a loss relative to it matters. The maximin
choice targets absolute width in the hardest scenario instead.

The midpoint has a special role at 0.50. It equals the conditional
mean in every cell. The manuscript shows that any different fixed
anchor table has a strictly worse limiting width at that law. For a
finite menu and a common training distribution, a selector with vanishing
excess there must choose the midpoint with probability tending to one.
It cannot keep a nonvanishing improvement elsewhere. This conclusion
concerns this confidence procedure as evaluation size grows.

### Can noisy measurements replace exact scores?

Run `uv run python -m examples.proxy_retention`. Each of four atoms occurs equally
often. A binary latent class has values ±1 with conditional means −0.8, −0.4,
0.4 and 0.8. Tilting the joint distribution by the class value realizes these
means as marginal scores. The estimated scores are −0.7, −0.5, 0.5 and 0.7.
Freeze the two sign bins. True retention on this table is 0.9.

The simulation uses known means to generate latent classes and check
coverage. The error calculation sees only estimated scores and class
measurements. Compare three ways to use **the same two draws per row**.
The product multiplies their residuals. Pooled squares averages the two
squared residuals. The row average first averages the measurements and
then squares the residual.

| Rows | Product width | Pooled squares width | Row average width |
| --- | ---: | ---: | ---: |
| 128 | 1 | 1 | 1 |
| 4096 | 0.4538 | 1 | 0.9987 |
| 65536 | 0.2102 | 1 | 0.9598 |

Each nominal 95% procedure covered both the true radius and retention in
all 1,000 trials per size. The single-draw control always gave the full range.
The two draws must be independent conditional on the frozen table and have
the correct conditional mean. Ordinary classifier retraining cannot establish
either property.

For a shared-bias stress test, the true scores become −1, 0, 0 and 1 while
the sampler's conditional means equal the estimates. At 65536 rows the
uncorrected interval missed true retention 0.5 in all 1,000 trials.
Adding a known root mean square bias allowance of √0.17 to the absolute
root mean square error bound restored coverage in all trials, but mean
width rose from 0.1707 to 0.9614. This allowance comes from the constructed
law and would need independent justification in an application.

### Where could the paired measurements come from?

The same script simulates arrival channels and retains the latent tag
of each photon, +1 for background and −1 for signal. At background fraction
(1 + θ)/2 with θ = 0 and lifetime fixed at 2 ns, the tag is the joint
score. Its conditional mean given the recorded channel is the marginal
score. Collecting independent simulated photons by channel gives conditional
draws without evaluating that mean. Stop on channel counts alone.

Train on 64 tags per channel. Freeze two bins by the sign of the estimated
score. Audit a fixed table with 16 equally weighted rows per channel and
two new tags per row. This table weights channels uniformly, so its retention
differs in meaning from the physical detector's information fraction.
The analytic model checks the answer. Estimated retention was 0.8374 and
true retention was 0.8329. All 500 trials covered with mean width 0.6556.
Obtaining 8192 audit tags took 26067 simulated photons on average, including
discarded surplus. The tags are simulation data unavailable in an ordinary
timing histogram.
