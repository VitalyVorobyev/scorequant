"""Check the channel model, frozen rule and paired fluorescence evidence."""

import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from examples import fluorescence as fl


def test_exact_channel_scores() -> None:
    p, dp = fl.law(fl.REF)
    np.testing.assert_allclose(p.sum(), 1)
    for i, step in enumerate(np.eye(2) * 1e-6):
        numeric = (np.log(fl.law(fl.REF + step)[0]) - np.log(fl.law(fl.REF - step)[0])) / 2e-6
        np.testing.assert_allclose(dp[:, i] / p, numeric, atol=2e-9, rtol=0)


def test_frozen_gates_recover_off_reference_lifetime() -> None:
    rules = fl.freeze()
    cuts = {"scorequant": [27, 66, 165], "width": [64, 128, 192], "count": [14, 35, 75]}
    p, _ = fl.law(np.array([2.5, 0.25]))
    for method, labels in rules.items():
        assert not labels.flags.writeable
        if method in cuts:
            np.testing.assert_array_equal(np.flatnonzero(np.diff(labels)) + 1, cuts[method])
        else:
            np.testing.assert_array_equal(labels, np.arange(256))
        # Near noiseless counts isolate the likelihood from pixel sampling error.
        counts = np.rint(1e9 * np.bincount(labels, p)).astype(int)
        tau, boundary = fl.estimate(counts, labels)
        assert not boundary and tau == pytest.approx(2.5, abs=1e-5)


def test_fast_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SCOREQUANT_EXAMPLE_FAST", "1")
    monkeypatch.setattr(sys, "argv", ["fluorescence"])
    fl.main()
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert len(rows) == 36
    assert all(0 < int(row["n_common"]) <= 6 for row in rows)
    monkeypatch.setattr(fl, "EVIDENCE", tmp_path / "fluorescence.csv")
    monkeypatch.setattr(sys, "argv", ["fluorescence", "--output", str(fl.EVIDENCE)])
    with pytest.raises(SystemExit, match="2"):
        fl.main()


def test_paired_evidence() -> None:
    with fl.EVIDENCE.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    methods = ("scorequant", "width", "count", "full")
    assert len(rows) == 36
    assert [sum(int(r["failed"]) for r in rows if r["method"] == m) for m in methods] == [
        0,
        3,
        1,
        1,
    ]
    for tau, b in product((1, 2, 3), (0.05, 0.15, 0.35)):
        group = {r["method"]: r for r in rows if float(r["tau_ns"]) == tau and float(r["b"]) == b}
        assert set(group) == set(methods)
        sq = group["scorequant"]
        failures = [int(r["failed"]) for r in group.values()]
        assert 400 - sum(failures) <= int(sq["n_common"]) <= 400 - max(failures)
        for row in group.values():
            assert row["n_common"] == sq["n_common"]
            assert 0 <= int(row["boundary"]) <= 400 - int(row["failed"])
            assert abs(float(row["bias_ns"])) <= float(row["rmse_ns"])
            for metric in ("bias", "rmse"):
                delta = float(row[f"delta_{metric}"])
                expected = float(sq[f"{metric}_ns"]) - float(row[f"{metric}_ns"])
                assert delta == pytest.approx(expected, abs=2e-8)
                assert float(row[f"lo_{metric}"]) <= delta <= float(row[f"hi_{metric}"])
        assert float(group["full"]["lo_rmse"]) > 0
        if (tau, b) == (2, 0.15):
            assert float(sq["rmse_ns"]) == pytest.approx(0.06713409)
            assert float(group["width"]["hi_rmse"]) < 0
            assert float(group["count"]["hi_rmse"]) < 0
        if (tau, b) == (1, 0.35):
            assert float(group["count"]["lo_rmse"]) > 0


def test_response_derivatives_and_population_shifts() -> None:
    from examples.fluorescence_drift import CASES, _response, _study

    for case in CASES:
        p, dp = _response(fl.REF, case)
        assert np.min(p) > 0
        np.testing.assert_allclose(p.sum(), 1)
        for i, step in enumerate(np.eye(2) * 1e-6):
            numeric = (_response(fl.REF + step, case)[0] - _response(fl.REF - step, case)[0]) / 2e-6
            np.testing.assert_allclose(dp[:, i], numeric, atol=1e-10)
    rows = list(csv.DictReader(_study().splitlines()))
    assert len(rows) == 16
    for row in rows:
        assert row["boundary"] == "0"
        assert 0 < float(row["profiled_fraction"]) <= 1
        shift = float(row["nominal_fit_shift_ns"])
        assert np.isfinite(shift)
        if row["case"] == "clock":
            assert shift == pytest.approx(2 / 1.02 - 2, abs=2e-6)
        elif row["case"] == "reference":
            assert abs(shift) < 2e-6
        elif row["method"] == "scorequant":
            expected = -0.118386 if row["case"] == "background" else 0.036297
            assert shift == pytest.approx(expected, abs=2e-6)
            assert float(row["profiled_fraction"]) > 0.83
