"""Compare the bounded FlowCyt sample with the original patient CSVs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .data import CLASS_NAMES, REFERENCE_PATIENTS, TEST_PATIENTS, load_csv_directory, load_fixture


def audit(sample: Path, corpus: Path) -> dict[str, object]:
    """Measure sampling discrepancies without fitting or selecting any rule."""
    data = load_fixture(sample)
    manifest = json.loads(sample.with_suffix(".json").read_text())
    digest = hashlib.sha256(sample.read_bytes()).hexdigest()
    if digest != manifest["sample_sha256"]:
        raise ValueError("sample and manifest do not match")
    rows = []
    for patient in sorted(REFERENCE_PATIENTS + TEST_PATIENTS):
        full = load_csv_directory(corpus, (patient,))
        subset = data.patients_in((patient,))
        fractions = np.bincount(full.labels, minlength=len(CLASS_NAMES)) / len(full.labels)
        observed = np.bincount(subset.labels, minlength=len(CLASS_NAMES)) / len(subset.labels)
        delta = subset.features.mean(axis=0) - full.features.mean(axis=0)
        scale = full.features.std(axis=0)
        if np.any((scale == 0) & (delta != 0)):
            raise ValueError("sample differs in a constant channel")
        rows.append(
            {
                "patient": patient,
                "rows": len(full.labels),
                "sample_rows": len(subset.labels),
                "max_fraction_error": float(np.max(np.abs(fractions - observed))),
                "max_mean_error_in_sd": float(
                    np.max(np.abs(delta / np.where(scale > 0, scale, 1)))
                ),
            }
        )
    return {
        "sample_sha256": digest,
        "source": {k: manifest[k] for k in ("source_repository", "source_license", "license_url")},
        "patients": rows,
    }


if __name__ == "__main__":
    root = Path("flowcyt-results")
    result = audit(root / "flowcyt_sample_20000.npz", root / "data_original")
    Path("examples/outputs/flowcyt-transport.json").write_text(json.dumps(result, indent=2) + "\n")
