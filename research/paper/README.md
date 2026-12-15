# Exchange-stable D-optimal partitions of score vectors

The main result explains when an optimized table of labels gives a rule for a new
observation. Merge identical positive-weight scores. If binned information is
nonsingular, all cells are occupied and no admissible single move improves its
determinant, each score lies strictly closest to its own cell mean in the inverse
binned information metric. The finite theorem has a [Lean proof](../formal/README.md).
The numerical implementation checks the geometry at a positive tolerance.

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
| Also send point 1 to orange with probability 1/19 | 124609/475 ≈ 262.33 | Lower bound on the randomized supremum |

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
improve information to first order. Moving some of point 1 gives the last
row above. The global randomized value is open.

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

## Reproduce the results

From the repository root, recompute the rational examples, check the independent
integer enumeration, and rebuild the illustration and manuscript.

```bash
uv run python research/paper/check_numbers.py
JAX_ENABLE_X64=1 uv run pytest tests/test_counterexamples.py
MPLBACKEND=Agg uv run python -m examples.profiled_geometry
(cd research/paper && tectonic --outdir "$(mktemp -d)" main.tex)
```

The manuscript is also buildable with `latexmk -pdf main.tex` in this directory.
The interferometer figure is a copy of `examples/outputs/michelson-d-geometry.png`.
The profiled results have exact arithmetic checks. They are outside the Lean
development and await independent review.
