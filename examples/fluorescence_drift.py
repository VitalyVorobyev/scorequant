"""Frozen fluorescence counters under separate timing and background perturbations."""

from __future__ import annotations

import numpy as np

from examples.fluorescence import REF, Float, Int, T, estimate, freeze, law

CASES = ("reference", "clock", "background", "delay")


def _response(x: Float, case: str) -> tuple[Float, Float]:
    """Return true timing masses and derivatives in physical parameter units."""
    tau, b = x
    # A longer time per channel makes the decay look faster to a nominal clock.
    scale = 1.02 if case == "clock" else 1.0
    p, dp = law(np.array([tau / scale, b]))
    dp[:, 0] /= scale
    if case == "background":
        tilt = np.linspace(-0.5, 0.5, len(T)) / len(T)
        p += b * tilt
        dp[:, 1] += tilt
    elif case == "delay":
        # A quarter of recorded hits arrive two channels late. The last
        # channel collects overflow, preserving the total photon count.
        for arr in (p, dp):
            delayed = np.zeros_like(arr)
            delayed[2:] = arr[:-2]
            delayed[-1] += arr[-2:].sum(axis=0)
            arr[:] = 0.75 * arr + 0.25 * delayed
    elif case not in ("reference", "clock"):
        raise ValueError(case)
    return p, dp


def _profile(p: Float, dp: Float, ids: Int) -> float:
    mass = np.bincount(ids, p)
    slopes = np.stack([np.bincount(ids, col) for col in dp.T])
    fisher = (slopes / mass) @ slopes.T
    return float(fisher[0, 0] - fisher[0, 1] ** 2 / fisher[1, 1])


def _study() -> str:
    rules = freeze()
    lines = ["case,method,profiled_fraction,nominal_fit_shift_ns,boundary"]
    for case in CASES:
        p, dp = _response(REF, case)
        full = _profile(p, dp, rules["full"])
        for method, ids in rules.items():
            fraction = _profile(p, dp, ids) / full
            fitted, boundary = estimate(np.bincount(ids, p), ids)
            lines.append(f"{case},{method},{fraction:.6f},{fitted - REF[0]:.6f},{int(boundary)}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(_study())
