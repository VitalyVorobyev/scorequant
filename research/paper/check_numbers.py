"""Recompute, in exact rational arithmetic, every number the paper quotes from a fixture.

Standard library only. Run from the repository root::

    uv run python research/paper/check_numbers.py
"""

from __future__ import annotations

import json
import math
from fractions import Fraction as F
from itertools import product
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "counterexamples"

Vector = list[F]
Matrix = list[list[F]]


def load(name: str) -> tuple[Matrix, Vector, dict[str, object]]:
    """Return the exact scores, weights and raw record of one fixture."""
    data = json.loads((FIXTURES / f"{name}.json").read_text())
    key = "scores_centered_exact" if "scores_centered_exact" in data else "scores"
    scores = [[F(str(x)) for x in row] for row in data[key]]
    return scores, [F(x) for x in data["weights"]], data


def cells(scores: Matrix, weights: Vector, labels: list[int], k: int) -> tuple[Matrix, Matrix]:
    """Return the cell centroids and the binned information ``sum_c W_c mu_c mu_c^T``."""
    d = len(scores[0])
    mass = [
        sum((w for w, z in zip(weights, labels, strict=True) if z == c), F(0)) for c in range(k)
    ]
    mean = [
        [
            sum(
                (w * s[j] for s, w, z in zip(scores, weights, labels, strict=True) if z == c),
                F(0),
            )
            / mass[c]
            for j in range(d)
        ]
        for c in range(k)
    ]
    info = [
        [sum(mass[c] * mean[c][i] * mean[c][j] for c in range(k)) for j in range(d)]
        for i in range(d)
    ]
    return mean, info


def det(a: Matrix) -> F:
    """Return the determinant of a 1x1 or 2x2 matrix."""
    return a[0][0] if len(a) == 1 else a[0][0] * a[1][1] - a[0][1] * a[1][0]


def inverse(a: Matrix) -> Matrix:
    """Return the inverse of a 1x1 or 2x2 matrix."""
    if len(a) == 1:
        return [[1 / a[0][0]]]
    return [[a[1][1] / det(a), -a[0][1] / det(a)], [-a[1][0] / det(a), a[0][0] / det(a)]]


def dist(h: Matrix, s: Vector, mu: Vector) -> F:
    """Return the quadratic distance ``(s - mu)^T h (s - mu)``."""
    u = [x - y for x, y in zip(s, mu, strict=True)]
    return sum((u[i] * h[i][j] * u[j] for i in range(len(u)) for j in range(len(u))), F(0))


def nearest(h: Matrix, s: Vector, means: Matrix) -> int:
    """Return the index of the nearest centroid in the metric ``h``."""
    return min(range(len(means)), key=lambda c: dist(h, s, means[c]))


def lloyd() -> dict[str, object]:
    """Section 5.1: one I^{-1}-Lloyd step from the fixture's labels."""
    scores, weights, fx = load("CE-D-LLOYD-001")
    z = list(fx["labels_before"])
    mu, info = cells(scores, weights, z, 3)
    h = inverse(info)
    z1 = [nearest(h, s, mu) for s in scores]
    mu1, info1 = cells(scores, weights, z1, 3)
    distortion = [
        sum(w * dist(h, s, m[c]) for s, w, c in zip(scores, weights, lab, strict=True))
        for lab, m in ((z, mu), (z1, mu1))
    ]
    return {
        "labels_after": z1,
        "det_before": det(info),
        "det_after": det(info1),
        "logdet_before": math.log(det(info)),
        "logdet_after": math.log(det(info1)),
        "changed": sum(a != b for a, b in zip(z, z1, strict=True)),
        "distortion": distortion,
        "tangent": distortion[0] - distortion[1],
    }


def voronoi_converse() -> dict[str, object]:
    """Section 5.2: a strict Voronoi labelling that is not exchange stable."""
    scores, weights, fx = load("CE-D-VORONOI-CONVERSE-001")
    z = list(fx["labels_before"])
    mu, info = cells(scores, weights, z, 2)
    _, info1 = cells(scores, weights, list(fx["labels_after_or_optimum"]), 2)
    h = inverse(info)
    # The paper states the merged form: the two rows at -3/4 become one atom of weight 1/2.
    atoms, atom_weights = [[F(-3, 4)], [F(1, 4)], [F(5, 4)]], [F(1, 2), F(1, 4), F(1, 4)]
    merged_mu, merged = cells(atoms, atom_weights, [0, 0, 1], 2)
    _, merged_moved = cells(atoms, atom_weights, [0, 1, 1], 2)
    merged_h = inverse(merged)
    return {
        "centroids": [m[0] for m in mu],
        "strict_voronoi": all(
            dist(h, s, mu[c]) < dist(h, s, mu[1 - c]) for s, c in zip(scores, z, strict=True)
        ),
        "info_before": info[0][0],
        "info_after": info1[0][0],
        "merged_centroids": [m[0] for m in merged_mu],
        "merged_strict_voronoi": all(
            dist(merged_h, s, merged_mu[c]) < dist(merged_h, s, merged_mu[1 - c])
            for s, c in zip(atoms, [0, 0, 1], strict=True)
        ),
        "merged_info_before": merged[0][0],
        "merged_info_after": merged_moved[0][0],
    }


def profiled_optimum() -> dict[str, object]:
    """Section 7: the global profiled optimum against its own efficient semimetric."""
    scores, weights, _ = load("CE-DS-GLOBAL-GEOMETRY-001")

    def profiled(labels: list[int]) -> F | None:
        info = cells(scores, weights, labels, 3)[1]
        return None if info[1][1] == 0 else info[0][0] - info[0][1] ** 2 / info[1][1]

    partitions = [
        list(z)
        for z in product(range(3), repeat=8)
        if z[0] == 0 and set(z) == {0, 1, 2} and all(z[i] <= max(z[:i]) + 1 for i in range(1, 8))
    ]
    values = [(profiled(z), z) for z in partitions]
    ranked = sorted(((v, z) for v, z in values if v is not None), reverse=True)
    best, z = ranked[0]
    mu, info = cells(scores, weights, z, 3)
    h = inverse(info)
    g = [[h[0][0], h[0][1]], [h[1][0], h[1][1] - 1 / info[1][1]]]
    margins = {
        i: dist(g, s, mu[z[i]]) - min(dist(g, s, m) for m in mu) for i, s in enumerate(scores)
    }
    alternative = [[F(5), F(1)], [F(1), F(1)]]
    advantages = [
        dist(alternative, s, m) - dist(alternative, s, mu[z[i]])
        for i, s in enumerate(scores)
        for j, m in enumerate(mu)
        if j != z[i]
    ]
    return {
        "alternative_advantages": advantages,
        "partitions": len(partitions),
        "regular": len(ranked),
        "labels": z,
        "best": best,
        "runner_up": ranked[1][0],
        "info": info,
        "projection": -info[0][1] / info[1][1],
        "violations": {i: m for i, m in margins.items() if m > 0},
    }


def convex_obstruction() -> dict[str, object]:
    """Enumerate all three-cell partitions and certify the convexity gap."""
    scores, weights, _ = load("CE-DS-CONVEX-CELLS-001")
    ranked = []
    count = 0
    for z in product(range(3), repeat=len(scores)):
        if z[0] or set(z) != {0, 1, 2} or z.index(1) > z.index(2):
            continue
        count += 1
        _, m = cells(scores, weights, list(z), 3)
        if m[1][1] > 0:
            ranked.append((m[0][0] - m[0][1] ** 2 / m[1][1], list(z)))
    ranked.sort(reverse=True)
    best, second = ranked[:2]
    mixed = channel(*split_example())[1]
    a, b, c = (scores[i] for i in (0, 1, 5))
    return {
        "count": count,
        "regular": len(ranked),
        "best": best,
        "runner_up": second,
        "information": cells(scores, weights, best[1], 3)[1],
        "gap": best[0] - second[0],
        "randomized": mixed[0][0] - mixed[0][1] ** 2 / mixed[1][1],
        "interior": [(3 * x + y + 2 * z) / 6 for x, y, z in zip(a, b, c, strict=True)],
        "area_twice": (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]),
        "threshold_labels": [2 if x < -20 else 1 if x > 20 else 0 for x, _ in scores],
    }


def channel(scores: Matrix, weights: Vector, q: Matrix) -> tuple[Matrix, Matrix]:
    """Evaluate a three-output kernel directly from its joint masses."""
    mass = [sum(w * row[c] for w, row in zip(weights, q, strict=True)) for c in range(3)]
    if min(mass) <= 0:
        raise ValueError("empty cell")
    means = [
        [
            sum(w * row[c] * s[j] for w, row, s in zip(weights, q, scores, strict=True)) / m
            for j in range(2)
        ]
        for c, m in enumerate(mass)
    ]
    info = [
        [sum(m * u[j] * u[k] for m, u in zip(mass, means, strict=True)) for k in range(2)]
        for j in range(2)
    ]
    return means, info


def profile(info: Matrix) -> F:
    """Return scalar profiled information where the nuisance is identifiable."""
    if info[1][1] <= 0:
        raise ValueError("singular nuisance")
    return det(info) / info[1][1]


def variations(scores: Matrix, weights: Vector, q: Matrix) -> dict[tuple[int, int, int], F]:
    """Compute every feasible one-sided derivative per unit of transferred mass."""
    means, info = channel(scores, weights, q)
    profile(info)
    beta = info[0][1] / info[1][1]
    result = {}
    for i, ((x, y), row) in enumerate(zip(scores, q, strict=True)):
        d = [(x - u - beta * (y - v)) ** 2 for u, v in means]
        for a, b in product(range(3), repeat=2):
            if a != b and row[a]:
                result[i, a, b] = d[a] - d[b]
    return result


def split_example() -> tuple[Matrix, Vector, Matrix]:
    """Split only atom five at the optimum along the one-dimensional path."""
    scores, weights, data = load("CE-DS-CONVEX-CELLS-001")
    q = [[F(int(c == z)) for c in range(3)] for z in data["labels"]]
    q[4] = [F(4, 19), F(15, 19), F(0)]
    return scores, weights, q


def split_audit() -> dict[str, object]:
    """Find improving directions and verify a strictly better channel."""
    scores, weights, q = split_example()
    gains = variations(scores, weights, q)
    q[0] = [F(18, 19), F(1, 19), F(0)]
    return {
        "directions": len(gains),
        "positive": {k: v for k, v in gains.items() if v > 0},
        "improved": profile(channel(scores, weights, q)[1]),
    }


def regular_limit(t: F) -> Matrix:
    """Information on the nonattainment path of the three-by-two grid."""
    points = [[F(x), F(y)] for x, y in product((-1, 0, 1), (-1, 1))]
    q = [[F(x == c) for c in (-1, 0, 1)] for x, _ in points]
    for i, outer in ((1, 0), (5, 2)):
        q[i][outer], q[i][1] = 1 - t, t
    return channel(points, [F(1, 6)] * 6, q)[1]


def _slack(t: F, n: Vector, sx: Vector, sy: Vector, x: F, y: F, target: F) -> F:
    cross = (sx[0] - t * x) * sy[2] - sx[2] * (sy[0] - t * y)
    den = (
        (sy[0] - t * y) ** 2 * (n[1] + t) * n[2]
        + (sy[1] + t * y) ** 2 * (n[0] - t) * n[2]
        + sy[2] ** 2 * (n[0] - t) * (n[1] + t)
    )
    return target * den - cross**2


def vertex_certificate() -> dict[str, object]:
    """Bound the entire one-split family by a quadratic on every edge."""
    scores, weights, _ = load("CE-DS-CONVEX-CELLS-001")
    assert weights == [F(1, 6)] * 6 and all(sum(col) == 0 for col in zip(*scores, strict=True))
    target = F(125856, 431)
    regular = singular = 0
    largest = F(0)
    for i, (x, y) in enumerate(scores):
        rest = scores[:i] + scores[i + 1 :]
        for labels in product(range(3), repeat=5):
            n = [F(labels.count(c)) for c in range(3)]
            sx = [
                sum((s[0] for s, j in zip(rest, labels, strict=True) if j == c), F(0))
                for c in range(3)
            ]
            sy = [
                sum((s[1] for s, j in zip(rest, labels, strict=True) if j == c), F(0))
                for c in range(3)
            ]
            n[0] += 1
            sx[0] += x
            sy[0] += y
            if not n[2]:
                # At C=0 the minimum projected information is A. Otherwise
                # at most two occupied cells with zero total moment give zero.
                t = sy[0] / y
                if 0 < t < 1:
                    singular += 1
                    largest = max(largest, (sx[0] - t * x) ** 2 / ((n[0] - t) * (n[1] + t)))
                continue
            assert sy[2] != 0
            regular += 1

            left, mid, right = (_slack(t, n, sx, sy, x, y, target) for t in (F(0), F(1, 2), F(1)))
            assert min(left, right) >= 0
            quadratic = 2 * (left + right - 2 * mid)
            linear = right - left - quadratic
            if quadratic > 0 and -2 * quadratic < linear < 0:
                assert 4 * quadratic * left >= linear**2
    assert largest < target
    t = F(355, 731)
    q = [[F(j == c) for j in range(3)] for c in (0, 0, 1, 2, 0, 0)]
    q[0] = [1 - t, t, F(0)]
    assert profile(channel(scores, weights, q)[1]) == target
    return {
        "regular_edges": regular,
        "singular_splits": singular,
        "max_singular": largest,
        "fraction": t,
        "optimum": target,
    }


def _dependence(columns: Matrix) -> Vector | None:
    """Find the first dependence among six-dimensional transfer columns."""
    rows = [list(row) for row in zip(*columns, strict=True)]
    pivots = []
    for j in range(len(columns)):
        r = len(pivots)
        pivot = next((i for i in range(r, 6) if rows[i][j]), None)
        if pivot is None:
            v = [F(0)] * len(columns)
            v[j] = F(1)
            for i, k in enumerate(pivots):
                v[k] = -rows[i][j]
            return v
        rows[pivot], rows[r] = rows[r], rows[pivot]
        rows[r] = [a / rows[r][j] for a in rows[r]]
        for i in range(6):
            if i != r:
                rows[i] = [a - rows[i][j] * b for a, b in zip(rows[i], rows[r], strict=True)]
        pivots.append(j)
    return None


def compress_support(scores: Matrix, weights: Vector, q: Matrix) -> Matrix:
    """Preserve moments exactly while eliminating dependent within-row transfers."""
    out = [row.copy() for row in q]
    active: list[tuple[int, int, int]] = []
    for i, row in enumerate(out):
        support = [c for c, p in enumerate(row) if p]
        active.extend((i, support[0], c) for c in support[1:])
        while active:
            columns = [
                [(int(c == b) - int(c == a)) * x for c in range(2) for x in (F(1), *scores[k])]
                for k, a, b in active
            ]
            null = _dependence(columns)
            if null is None:
                break
            # Work in joint mass units. A row can contribute two transfers.
            change: dict[tuple[int, int], F] = {}
            for (k, a, b), v in zip(active, null, strict=True):
                change[k, a] = change.get((k, a), F(0)) - v
                change[k, b] = change.get((k, b), F(0)) + v
            step = min(-weights[k] * out[k][c] / v for (k, c), v in change.items() if v < 0)
            for (k, c), v in change.items():
                out[k][c] += step * v / weights[k]
            # Rebuild the basis if the original source has disappeared.
            indices = sorted({k for k, _, _ in active})
            active.clear()
            for k in indices:
                support = [c for c, p in enumerate(out[k]) if p]
                active.extend((k, support[0], c) for c in support[1:])
    return out


def rounding_family(n: int, h: F) -> tuple[Matrix, Vector, Matrix]:
    """Realize the conditioning example with largest mass 1/(3n)."""
    r = F(1, 6 * n)
    scores = [[F(-1), F(1)]]
    weights = [2 * r]
    q = [[F(1, 2), F(1, 2), F(0)]]
    for c, (x, y) in enumerate([(-2, 3 * h), (0, -6 * h), (2, 3 * h)]):
        take = r if c < 2 else F(0)
        mass = F(1, 3) - take
        for j in range(n):
            offset = F(2 * j + 1 - n, 10 * n)
            scores.append([(F(x, 3) + take) / mass + offset, (y / 3 - take) / mass])
            weights.append(mass / n)
            q.append([F(int(k == c)) for k in range(3)])
    return scores, weights, q


def rounding_loss(n: int, h: F) -> F:
    """Round the boundary atom to the middle cell and measure the profile loss."""
    scores, weights, q = rounding_family(n, h)
    before = profile(channel(scores, weights, q)[1])
    q[0] = [F(0), F(1), F(0)]
    return before - profile(channel(scores, weights, q)[1])


def square(t: F, h: F = F(0), n: int = 1) -> tuple[Matrix, Vector, list[int]]:
    """Construct the four-cell sharpness example, optionally splitting each moving atom."""
    assert 0 < t <= F(1, 8) and h >= 0 and n >= 1
    scores: Matrix = []
    weights: Vector = []
    labels: list[int] = []

    def add(x: F, y: F, w: F, c: int) -> None:
        if w:
            scores.append([x, y])
            weights.append(w)
            labels.append(c)

    for sign, target, source in ((F(1), 0, 2), (F(-1), 1, 3)):
        add(sign, sign, F(1, 4), target)
        add(-sign, sign, F(1, 4) - 2 * t, source)
        for j in range(n):
            y = 2 + h + F(2 * j + 1 - n, 4 * n)
            add(sign * h, sign * y, t / n, source)
            add(-sign * y, -sign * h, t / n, source)
    return scores, weights, labels


def compilation(scores: Matrix, weights: Vector, z: list[int]) -> tuple[F, F, F, F]:
    """Return moved weight fraction, old and new residual costs, and determinant ratio."""
    means, info = cells(scores, weights, z, max(z) + 1)
    g = inverse(info)
    new = [nearest(g, x, means) for x in scores]
    # Empty cells contribute zero. Reindex only occupied cells for the exact checker.
    ids = {c: j for j, c in enumerate(sorted(set(new)))}
    _, after = cells(scores, weights, [ids[c] for c in new], len(ids))
    mass = a = b = F(0)
    for x, w, i, j in zip(scores, weights, z, new, strict=True):
        if i != j:
            mass += w
            a += w * dist(g, x, means[i])
            b += w * dist(g, x, means[j])
    ratio = det(after) / det(info)
    assert a >= b
    if b < 1:
        assert ratio >= (1 + a) * (1 - b)
    return mass / sum(weights), a, b, ratio


def compilation_checks() -> dict[str, tuple[F, F, F, F]]:
    """Check the Lloyd and compilation fixtures plus the sharp and singular endpoints."""
    results = {}
    for name in ("LLOYD", "COMPILE-BATCH-TOLERANCE", "COMPILE-SINGLETON-TIE"):
        scores, weights, record = load(f"CE-D-{name}-001")
        results[name] = compilation(scores, weights, list(record["labels_before"]))
    for t in (F(1, 64), F(1, 16), F(1, 8)):
        row = compilation(*square(t))
        assert row == (4 * t, 8 * t, 8 * t, 1 - 64 * t**2)
        results[str(t)] = row
    return results


def angular_endpoint(t: F) -> tuple[F, F, F]:
    """Check normalized ratios, score error and equality at the lower endpoint."""
    weights = [F(1, 4)] * 4
    labels = [0, 0, 1, 1]
    x = [t, t, -t, -t]
    y = [(16 * a + 12 * b) / 25 for a, b in zip(x, [t, -t, t, -t], strict=True)]

    def energy(values: Vector) -> F:
        return sum((a * a for a in values), F(0)) / 4

    def efficiency(values: Vector) -> F:
        for sign in (-1, 1):
            ratios = [1 + sign * a / 2 for a in values]
            assert min(ratios) > 0 and sum(ratios) == 4
        return cells([[a] for a in values], weights, labels, 2)[1][0][0] / energy(values)

    error = energy([a - b for a, b in zip(x, y, strict=True)])
    assert efficiency(x) == 1 and efficiency(y) == 1 - error / energy(x)
    return error, efficiency(x), efficiency(y)


def retention() -> list[F]:
    """Section 8: same labels and ranking, different reported retention."""
    reported = []
    for proxy in ([-2, -1, 1, 2], [F(-11, 10), F(-9, 10), F(9, 10), F(11, 10)], [-2, -1, 1, 100]):
        s = [[F(x)] for x in proxy]
        full = sum(x[0] ** 2 for x in s) / 4
        reported.append(cells(s, [F(1, 4)] * 4, [0, 0, 1, 1], 2)[1][0][0] / full)
    return reported


if __name__ == "__main__":
    for name, result in (
        ("Lloyd", lloyd()),
        ("compilation", compilation_checks()),
        ("Voronoi converse", voronoi_converse()),
        ("D_s", profiled_optimum()),
        ("convex cells", convex_obstruction()),
        ("split audit", split_audit()),
        ("one-split certificate", vertex_certificate()),
        (
            "rounding losses (fixed, shrinking nuisance)",
            [(n, rounding_loss(n, F(1, 8)), rounding_loss(n, F(1, 6 * n))) for n in (16, 64, 256)],
        ),
        ("angular endpoint", angular_endpoint(F(1, 2))),
        ("retention", retention()),
    ):
        print(f"{name}: {result}")
