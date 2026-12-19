"""Every supported name and member must have an explicit compatibility classification."""

import dataclasses
import importlib
import inspect
from pathlib import Path

import numpy as np

import scorequant as sq

#: Public submodules. Their ``__all__`` names are inventoried as ``module.Name``.
SUBMODULES = ("ratios", "information", "certify", "results", "plotting")


def _supported_names() -> dict[str, object]:
    names: dict[str, object] = {name: getattr(sq, name) for name in sq.__all__}
    for module_name in SUBMODULES:
        module = importlib.import_module(f"scorequant.{module_name}")
        names.update({f"{module_name}.{name}": getattr(module, name) for name in module.__all__})
    return names


def _inventory() -> dict[str, str]:
    guide = (Path(__file__).parents[1] / "docs/api.md").read_text()
    return {
        line.split("|")[1].strip().strip("`"): line
        for line in guide.splitlines()
        if line.startswith("| `")
        and any(f"| {level} |" in line for level in ("Stable", "Diagnostic", "Unstable"))
    }


def test_public_stability_inventory_is_complete() -> None:
    rows = _inventory()
    supported = _supported_names()
    assert set(rows) == set(supported)
    for name, obj in supported.items():
        assert inspect.getdoc(obj), name
        members = []
        if dataclasses.is_dataclass(obj):
            members.extend(field.name for field in dataclasses.fields(obj))
        if inspect.isclass(obj):
            members.extend(
                key
                for key, value in vars(obj).items()
                if not key.startswith("_")
                and (callable(value) or isinstance(value, (property, classmethod, staticmethod)))
            )
        for member in members:
            assert f"`{member}`" in rows[name], (name, member)


def test_every_supported_object_has_exactly_one_route() -> None:
    # No aliases: an object reachable from the top level is not exported again
    # by a submodule, and no two submodules export the same object.
    routes: dict[int, list[str]] = {}
    for name, obj in _supported_names().items():
        routes.setdefault(id(obj), []).append(name)
    assert [names for names in routes.values() if len(names) > 1] == []


def _call_signature(obj: object) -> str:
    # Exclude annotations so spelling changes in type hints don't break compatibility.
    signature = inspect.signature(obj)
    return str(
        signature.replace(
            parameters=[
                p.replace(annotation=inspect.Parameter.empty) for p in signature.parameters.values()
            ],
            return_annotation=inspect.Signature.empty,
        )
    )


def _contract() -> set[str]:
    inventory = _inventory()
    contract = set()
    for name, obj in _supported_names().items():
        level = inventory[name].split("|")[2].strip()
        if level == "Unstable":
            continue
        # Diagnostic reports are constructed by the library. Their fields can grow.
        call = ""
        if level == "Stable" and obj not in (
            sq.ScoreProvider,
            sq.ScoreQuantError,
            sq.ContractError,
        ):
            call = _call_signature(obj)
        contract.add(f"{level} {name}{call}")
        if not inspect.isclass(obj):
            continue
        if dataclasses.is_dataclass(obj):
            contract.update(f"{name}.{f.name}" for f in dataclasses.fields(obj))
        for key, value in vars(obj).items():
            if key.startswith("_"):
                continue
            if isinstance(value, property):
                contract.add(f"{name}.{key} property")
            elif inspect.isfunction(value) or isinstance(value, (classmethod, staticmethod)):
                contract.add(f"{name}.{key}{_call_signature(getattr(obj, key))}")
    return contract


def _payloads() -> set[str]:
    # Use actual serialized keys. Result fields and diagnostic payloads differ.
    scores = np.random.default_rng(42).normal(size=(9, 2))
    cpu = sq.ExecutionConfig(backend="numpy")
    sample = sq.ScoreSample(scores, schema=sq.ScoreSchema(("x", "y")))
    fit = sq.fit_quantizer(
        sample,
        n_bins=3,
        criterion=sq.NormalizedTrace(),
        config=sq.KMeansConfig(seed=5),
        execution=cpu,
    )
    part = sq.optimize_partition(sample, n_bins=3, execution=cpu)
    prof = sq.optimize_partition(
        sample, n_bins=3, criterion=sq.ProfiledDOptimality((0,)), execution=cpu
    )
    objects = [
        fit,
        fit.quantizer,
        fit.trace,
        fit.transform,
        fit.train_report,
        fit.provenance,
        fit.schema,
        part,
        part.geometry,
        prof.profiled_report,
        prof.profiled_geometry,
        sq.retention_uncertainty(scores, fit.labels, n_bins=3, execution=cpu),
        sq.efficient_score_bound(scores, interest=(0,), n_bins=3, execution=cpu),
        sq.certify.exchange_stability_report(scores, part.labels, execution=cpu),
        sq.certify.certify_partition(scores, n_bins=3, execution=cpu),
        sq.ratios.ratio_closure_report(np.ones((9, 2)), np.ones(9), execution=cpu),
        sq.ratios.RatioProvenance(),
        cpu,
        fit.config,
        part.config,
        sq.SoftVoronoiConfig(),
        sq.MahalanobisLloydConfig(),
        sq.ScalarDPConfig(),
        sq.certify.CertificationConfig(),
        fit.criterion,
        part.criterion,
        prof.criterion,
    ]
    return {f"{type(obj).__name__}.to_dict {key}" for obj in objects for key in obj.to_dict()}


def test_compatibility_with_candidate_api() -> None:
    baseline = Path(__file__).parent / "fixtures" / "api_1x.txt"
    required = set(baseline.read_text().splitlines())
    missing = required - (_contract() | _payloads())
    assert not missing, sorted(missing)
    assert sq.RefusalError("message", "witness").counterexample == "witness"
