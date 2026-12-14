# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare stock diagnostic packages against the native CLI on campaign fixtures."""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.published_references.diagnostics_s17b import (
    HDBSCAN_NUMPY,
    HDBSCAN_SKLEARN,
    REFERENCES,
    energy_permutations,
    evaluate,
    reference_domain_reason,
)
from benchmarks.cross_binding.published_references.variance_optimum import (
    VCA_OPTIMIZER,
    balanced_reml_evidence,
)
from benchmarks.cross_binding.qualification_validation import (
    budget,
    warning_justification,
)

ROOT = Path(__file__).resolve().parents[2]
ATOL = 1e-12
RTOL = 1e-10
HDBSCAN = "diagnostics.hdbscan"
VARIANCE = "diagnostics.variance_components"
REGRESSION_METRICS = "diagnostics.regression_metrics"
REGRESSION_SCORES = "diagnostics.regression_scores"
Y_OUTLIER = "filters.y_outlier"


def cases():
    from benchmarks.cross_binding.sdk_diagnostic_profiles import profiles
    from benchmarks.cross_binding.sdk_diagnostic_supplements import (
        profiles as supplements,
    )

    for (method, label), item in profiles().items():
        if method in REFERENCES:
            params = item.parameters
            if method == "utilities.sweep":
                params = {
                    **params,
                    "center_x": True,
                    "center_y": True,
                    "scale_x": True,
                    "scale_y": False,
                }
            yield method, label, item.inputs, params, item
    # OTclust compares observed partitions. Keep the archived noise and
    # empty-slot fixtures as analytic witnesses and add complete partitions.
    method = "diagnostics.cluster_jaccard_matrix"
    for label, a, b in (
        ("complete-2-by-3", [0, 0, 1, 1, 0, 1], [0, 1, 1, 2, 1, 2]),
        ("complete-3-by-2", [0, 0, 1, 1, 2, 2], [1, 0, 1, 1, 0, 0]),
        ("complete-3-by-3", [2, 1, 2, 0, 1, 0], [1, 0, 1, 0, 2, 2]),
    ):
        params = {
            "labels_a": a,
            "labels_b": b,
            "clusters_a": len(set(a)),
            "clusters_b": len(set(b)),
        }
        yield (
            method,
            label,
            {"X": np.arange(len(a), dtype=float)[:, None]},
            params,
            None,
        )
    for (method, label), item in supplements().items():
        if method == HDBSCAN:
            yield method, label, item.inputs, item.parameters, item
    for label, prediction in (
        ("constant-perfect", [1, 1, 1]),
        ("constant-inexact", [0, 1, 2]),
    ):
        yield (
            REGRESSION_SCORES,
            label,
            {"X": np.ones((3, 1)), "target": np.asarray(prediction, dtype=float)},
            {"constant_target": "undefined"},
            None,
        )

    from benchmarks.cross_binding.run_filter_qualification import filter_cases

    for label, x, y, params in filter_cases(Y_OUTLIER):
        # The filter campaign archives its calibration operands in float32.
        inputs = {"X": x.astype(np.float32), "target": y.astype(np.float32)}
        yield Y_OUTLIER, label, inputs, params, None
        if params["method"] == "percentile":
            yield (
                Y_OUTLIER,
                f"symmetric-{label}",
                inputs,
                {**params, "upper_percentile": 90},
                None,
            )


def native_library_config(library: Path) -> tuple[str, str]:
    from n4m import version
    from n4m._ffi import lib

    if Path(lib._name).resolve() != library:
        raise ValueError(f"Set N4M_LIB_PATH to {library} before launching the CLI")
    revision = ctypes.cast(lib.n4m_get_git_revision(), ctypes.c_char_p).value
    return revision.decode(), version()


def native(method: str, inputs: dict, params: dict, profile, library: Path) -> dict:
    from benchmarks.cross_binding.sdk_diagnostic_profiles import unpack
    from benchmarks.cross_binding.spectral_estimator_probe import (
        find_probe,
        probe_transform,
    )

    if method == "diagnostics.energy_distance":
        from n4m.roles import EnergyDistance

        result = EnergyDistance(
            preset="energy", n_permutations=params["permutations"], seed=params["seed"]
        ).run(inputs["X"], groups=params["codes"])
        result["mean_distance"] = result.pop("mean_distances")
        return result
    if method == "utilities.q_residuals":
        from n4m.roles import QResiduals

        result = QResiduals(preset="specproc", **params).run(inputs["X"])
        return {"q_residuals": result["q"].ravel(), "limit": result["ucl"]}
    if method == HDBSCAN:
        from n4m.roles import method_class

        # Runtime-specific equal-key permutation, derived from X before
        # condensation. No labels, probabilities or fitted tree are shared.
        from hdbscan._hdbscan_linkage import mst_linkage_core
        from hdbscan._hdbscan_reachability import mutual_reachability
        from sklearn.metrics import pairwise_distances

        k = params["min_samples"] - 1
        weights = mst_linkage_core(mutual_reachability(pairwise_distances(inputs["X"]), k))[:, 2]
        options = {
            **params,
            "min_samples": k,
            "preset": "hdbscan_generic",
            "selection_method": "leaf" if params["selection_method"] else "eom",
            "allow_single_cluster": bool(params["allow_single_cluster"]),
        }
        result = method_class(method)(**options).run(inputs["X"], draws=[np.argsort(weights)])
        return {
            name: result[name].ravel()
            for name in ("labels", "membership", "outlier_scores", "persistence")
        }
    if method in {"diagnostics.cluster_jaccard_matrix", "utilities.sweep"}:
        from n4m.roles import method_class

        x = inputs["X"]
        options = dict(params)
        if method == "diagnostics.cluster_jaccard_matrix":
            result = method_class(method)(
                n_clusters_a=params["clusters_a"], n_clusters_b=params["clusters_b"]
            ).run(x, labels=params["labels_a"], groups=params["labels_b"])
            return {"jaccard_scores": result["jaccard"]}
        folds = options.pop("fold_ids")
        result = method_class(method)(**options).run(
            x, inputs["target"], fold_ids=folds
        )
        return {"ridge_heldout_rmse": result["candidate_scores"][:, 3]}
    if method == REGRESSION_METRICS:
        from n4m.roles import method_class

        return method_class(method)(conventions="extended").run(
            np.asarray(inputs["target"]).reshape(-1, 1), inputs["X"]
        )
    if method == REGRESSION_SCORES and params.get("constant_target") == "undefined":
        from n4m.roles import method_class

        result = method_class(method)(**params).run(
            np.asarray(inputs["target"]).reshape(-1, 1), inputs["X"]
        )
        return {
            "rmse": result["rmse"],
            "mae": result["mae"],
            "r_squared": np.ldexp(result["r2_significand"], int(result["r2_exponent"])),
        }

    revision, version = native_library_config(library)
    x = inputs["X"]
    raw, _elapsed = probe_transform(
        find_probe(library),
        library,
        revision,
        version,
        method,
        params,
        x,
        x,
        inputs.get("target"),
        None,
        False,
        evaluation_target=inputs.get("target") if method == Y_OUTLIER else None,
        target_domain=inputs.get("target_domain"),
    )
    if method == Y_OUTLIER:
        return {"keep_mask": raw.ravel()}
    if method == REGRESSION_SCORES:
        return {
            "rmse": raw[0, 0],
            "mae": raw[0, 1],
            "r_squared": np.ldexp(raw[0, 2], int(raw[0, 3])),
        }
    return unpack(profile, raw)


def align_clusters(actual: dict, expected: dict) -> None:
    """Align arbitrary cluster IDs by member identity and keep noise fixed."""
    labels = actual["labels"]
    mapping = {}
    for label in np.unique(labels[labels >= 0]):
        peers = np.unique(expected["labels"][labels == label])
        if peers.size != 1 or peers[0] < 0 or peers[0] in mapping:
            return
        mapping[peers[0]] = label
    if len(mapping) != len(expected["persistence"]):
        return
    original = expected["labels"]
    aligned = original.copy()
    for source, dest in mapping.items():
        aligned[original == source] = dest
    expected["labels"] = aligned
    expected["persistence"] = expected["persistence"][sorted(mapping, key=mapping.get)]


def compare(actual, expected) -> dict:
    actual, expected = (
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
    )
    if actual.shape != expected.shape:
        return {
            "pass": False,
            "actual_shape": actual.shape,
            "expected_shape": expected.shape,
        }
    finite = np.isfinite(actual) & np.isfinite(expected)
    diff = np.abs(actual[finite] - expected[finite])
    nonzero = expected[finite] != 0
    return {
        "pass": bool(
            np.isclose(actual, expected, atol=ATOL, rtol=RTOL, equal_nan=True).all()
        ),
        "max_abs": float(diff.max(initial=0)),
        "max_rel": float(
            (diff[nonzero] / np.abs(expected[finite][nonzero])).max(initial=0)
        ),
    }


def measure(
    method, label, inputs, params, profile, library, rscript, *, reference_options=None
) -> dict:
    row = {"method": method, "fixture": label}
    if method == Y_OUTLIER and label.startswith("percentile-"):
        return {
            **row,
            "status": "outside-domain",
            "reason": "Asymmetric quantile tails",
        }
    if reason := reference_domain_reason(method, params):
        return {**row, "status": "outside-domain", "reason": reason}
    expected = evaluate(
        method,
        inputs,
        {**params, **(reference_options or {})},
        rscript=rscript,
        include_weighted_energy=method == "diagnostics.energy_distance",
    )
    actual = native(method, inputs, params, profile, library)
    if method == HDBSCAN:
        align_clusters(actual, expected)
        row["parameters"] = params
        row["reference_environment"] = {
            "algorithm": "generic",
            "metric": "euclidean",
            "min_samples": params["min_samples"] - 1,
            "numpy": HDBSCAN_NUMPY,
            "scikit-learn": HDBSCAN_SKLEARN,
        }
    derived = {}
    if method == "diagnostics.energy_distance":
        from n4m.metrics.diagnostics import energy_distance

        sizes = np.bincount(params["codes"])
        scale = np.add.outer(sizes, sizes) / np.multiply.outer(sizes, sizes)
        derived["unweighted_pairwise_energy"] = compare(
            actual["energy"], expected.pop("weighted_distances") * scale
        )
        actual["permutation_statistics"] = [
            energy_distance(
                inputs["X"], labels, params["n_groups"], permutations=0
            ).statistic
            for labels in energy_permutations(params)
        ]
    fields = {key: compare(actual[key], value) for key, value in expected.items()}
    result = {
        **row,
        "status": "pass" if all(f["pass"] for f in fields.values()) else "fail",
        "fields": fields,
        **({"derived_fields": derived} if derived else {}),
    }
    if method == VARIANCE and not (reference_options or {}).get("anova_secondary"):
        evidence = balanced_reml_evidence(
            inputs["X"], params["groups"], actual, expected
        )
        result.update(optimizer=VCA_OPTIMIZER, convergence=evidence)
        failures = [key for key, check in fields.items() if not check["pass"]]
        for key in failures:
            validation = budget(actual[key], expected[key])
            warnings = [
                warning_justification(
                    method, label, key, validation, "r-vca-remlvca", convergence=band
                )
                for band in evidence
            ]
            if warnings and all(warnings):
                fields[key]["warning"] = warnings[0]["id"]
        if failures and all("warning" in fields[key] for key in failures):
            result["status"] = "warning"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library", type=Path, default=ROOT / "build/dev-release/cpp/src/libn4m.so"
    )
    parser.add_argument("--rscript")
    parser.add_argument("--method", choices=REFERENCES, action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    library = args.library.resolve()
    revision, version = native_library_config(library)
    rows = []
    for case in cases():
        method, label = case[:2]
        if args.method and method not in args.method:
            continue
        try:
            row = measure(*case, library, args.rscript)
        except (ValueError, KeyError, RuntimeError) as exc:
            row = {
                "method": method,
                "fixture": label,
                "status": "error",
                "reason": str(exc),
            }
        rows.append(row)
        print(json.dumps(row), flush=True)
    args.out.write_text(
        json.dumps(
            {
                "build": {"revision": revision, "version": version},
                "packages": {
                    method: ref.__dict__ for method, ref in REFERENCES.items()
                },
                "atol": ATOL,
                "rtol": RTOL,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    return int(any(row["status"] in {"fail", "error"} for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
