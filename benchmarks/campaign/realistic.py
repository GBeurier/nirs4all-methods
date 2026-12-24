"""Fresh inputs for stock adapters, drawn from a common latent-reflectance design."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from campaign import write
from lanes import ERRORS, compat_models, problem, s17a
from measure import HOST, document, fixture

from benchmarks.cross_binding import fixture_domain
from benchmarks.cross_binding.model_references.partial_outputs import reflectance


def spectrum(seed, n, p, noise=0.1):
    """Preserve the adapter width by taking equally spaced channels after simulation."""
    width = max(120, p)
    x, y, _ = reflectance(n, width, seed)
    if fixture_domain.classify(x) != fixture_domain.NIRS:
        raise ValueError(f"{seed}: source failed NIR checks")
    return x[:, np.linspace(0, width - 1, p, dtype=int)], y


def selectors(args):
    import n4m

    from benchmarks.cross_binding import qualify_selector_published as lane
    from benchmarks.cross_binding import selector_published_campaign as projector

    rows, gaps = [], []
    seen = set()
    plan = lane.planned_cases(True, set()) + lane.planned_cases(False, set())
    for item in plan:
        if not (item.uses_draws or item.deterministic):
            continue
        key = (item.method, item.reference)
        if key in seen:
            continue
        seen.add(key)
        try:
            x, y = spectrum(item.data_seed, *item.shape)
            with (
                patch.object(lane, "band_data", spectrum),
                patch.object(lane, "TIME_REPEATS", 0),
            ):
                cell = lane.run_case(item)
            if cell["status"] in ("error", "skipped"):
                raise ValueError(cell.get("error", cell.get("reason")))
            artifact = {
                "time_repeats": 0,
                "cells": [cell],
                "source_revision": args.revision,
                "native_version": n4m.version(),
                "host": HOST,
                "tolerance": {"atol": 1e-12, "rtol": 1e-10},
            }
            groups = projector.scopes(artifact)
            (group,) = groups.items()
            row = projector.case(*group, artifact)
            row.update(
                scenario="reflectance-" + row["scenario"],
                fixture_sha256=fixture(x, y),
                fixture_domain=fixture_domain.classify(derived=True),
                selector_cell=cell,
            )
            rows.append(row)
        except ERRORS as error:
            gaps.append(problem(item.method, item.id, error))
    return document(rows, gaps)


def diagnostic_profiles(args):
    """Reuse the diagnostic shapes and group plans with reflectance-derived operands."""
    import lanes

    from benchmarks.cross_binding import qualify_published_diagnostics as diag

    originals = list(diag.cases())
    proofs = {}

    def cases():
        seen = set()
        for method, label, material, options, profile in originals:
            if method in seen or (
                method == "utilities.sweep" and len(options["ridge_lambdas"]) < 2
            ):
                continue
            if method == "diagnostics.model_selection":
                continue
            if method == diag.Y_OUTLIER and label.startswith("percentile-"):
                continue
            seen.add(method)
            n, p = material["X"].shape
            target = material.get("target_domain", [])
            rows = max(40, n + len(target))
            full, y, _ = reflectance(rows, 120, 21)
            if fixture_domain.classify(full) != fixture_domain.NIRS:
                raise ValueError("unqualified reflectance source")
            channels = np.linspace(0, 119, p, dtype=int)
            x = full[:n, channels]
            inputs = dict(material, X=x)
            params = dict(options)
            if len(target):
                inputs["target_domain"] = full[n : n + len(target), channels]
            if "target" in inputs:
                inputs["target"] = y[:n]
            if method == "diagnostics.cluster_jaccard_matrix":
                params = dict(
                    clusters_a=2,
                    clusters_b=3,
                    labels_a=np.argsort(np.argsort(y[:n])).tolist(),
                    labels_b=np.argsort(np.argsort(x[:, 0])).tolist(),
                )
                params["labels_a"] = [v % 2 for v in params["labels_a"]]
                params["labels_b"] = [v % 3 for v in params["labels_b"]]
            proofs[method] = dict(
                fixture_sha256=fixture(full), channels=channels.tolist()
            )
            yield method, "reflectance-" + label, inputs, params, profile
            if method == diag.HDBSCAN:
                yield (
                    method,
                    "full-spectrum-" + label,
                    dict(material, X=full[:n]),
                    params,
                    profile,
                )

    with patch.object(diag, "cases", cases):
        result = lanes.s17b(args)
    for row in result["cases"]:
        row.update(
            derived_from=(
                dict(proofs[row["method"]], channels=list(range(120)))
                if "full-spectrum-" in row["scenario"]
                else proofs[row["method"]]
            ),
            fixture_domain=fixture_domain.classify(derived=True),
        )
    return result


def finite_assignment(x, maximize):
    """Use a finite cost matrix for the JSON route, keeping forbidden edges in CLI."""
    from current_references import Comparison
    from n4m.roles import method_class
    from scipy.optimize import linear_sum_assignment

    method = "diagnostics.linear_sum_assignment"
    params = dict(maximize=maximize)

    def native():
        result = method_class(method)(**params).run(x)
        return {k: result[k] for k in ("row_ind", "col_ind")}

    def stock():
        rows, cols = linear_sum_assignment(x, **params)
        return dict(row_ind=rows, col_ind=cols)

    return Comparison(
        method,
        "python-scipy-optimize-linear-sum-assignment",
        "finite-max" if maximize else "finite-min",
        (x,),
        params,
        native,
        stock,
        "scipy",
        "scipy.optimize.linear_sum_assignment",
    )


def finite_quantiles(x):
    from n4m.roles import FiniteColumnQuantiles

    from benchmarks.cross_binding.model_references.partial_outputs import (
        Case,
        python_versions,
    )

    params = dict(probabilities=[0.0, 0.05, 0.25, 0.5, 0.9, 1.0])

    def stock():
        return dict(
            outputs=dict(
                quantiles=np.nanquantile(
                    x, params["probabilities"], axis=0, method="linear"
                ),
                finite_counts=np.count_nonzero(np.isfinite(x), axis=0),
            ),
            versions=python_versions("numpy"),
        )

    return Case(
        "utilities.finite_column_quantiles",
        "python-numpy-nanquantile",
        "primary",
        "numpy.nanquantile(method='linear')",
        "complete-reflectance-40x120-seed21",
        stock,
        lambda: FiniteColumnQuantiles(**params).run(x),
        dict(quantiles="quantiles", finite_counts="finite_counts"),
        params,
    )


def current_profiles(args):
    import current_references as current

    sources = {}

    def sampled(n, p):
        full, _, _ = reflectance(max(40, n), 120, 42)
        if fixture_domain.classify(full) != fixture_domain.NIRS:
            raise ValueError("unqualified source")
        columns = np.linspace(0, 119, p, dtype=int)
        x = full[:n, columns]
        sources[fixture(x)] = dict(
            fixture_sha256=fixture(full), channels=columns.tolist()
        )
        for count in (5, 6):
            if n <= count:
                continue
            sources[fixture(x[:-count])] = sources[fixture(x)]
            sources[fixture(x[:-count] - x[:-count].mean(axis=0))] = sources[fixture(x)]
        return x

    proofs = {}

    def comparisons():
        from itertools import chain

        costs = [
            finite_assignment(sampled(n, p), mode)
            for n, p, mode in ((8, 5, False), (6, 9, True))
        ]
        for spec in chain(costs, current.stock_cases(sampled=sampled)):
            a = spec.inputs[0]
            if fixture(a) not in sources:
                continue
            scenario = "reflectance-" + spec.scenario
            proofs[spec.method, "current-" + scenario] = sources[fixture(a)]
            yield replace(spec, scenario=scenario)

    result = current.measure(args, comparisons())
    for row in result["cases"]:
        row.update(
            derived_from=proofs[row["method"], row["scenario"]],
            fixture_domain=fixture_domain.classify(derived=True),
        )
    return result


def supplemental_profiles(args):
    import lanes

    if args.label == "vsn-mba":
        from benchmarks.cross_binding import vsn_reference as source

        args.extra = []
        spec = source.Case("reflectance", 24, 120, 2, 19, 23, 21)

        def matrices(case):
            x, _, q = reflectance(case.train_rows, case.width, case.seed)
            return x, q[:3]

        with (
            patch.object(source, "CASES", [spec]),
            patch.object(source.Case, "matrices", matrices),
        ):
            return lanes.vsn(args)
    if args.label in {"s16-r", "s16-auswahl"}:
        args.reflectance = True
        result = (lanes.s16_r if args.label == "s16-r" else lanes.s16_auswahl)(args)
        result["cases"] = [
            r for r in result["cases"] if r["scenario"].startswith("reflectance-")
        ]
        for row in result["cases"]:
            row["fixture_domain"] = fixture_domain.classify(derived=True)
        return result
    if args.label == "s17b":
        return diagnostic_profiles(args)
    if args.label == "current-stock":
        return current_profiles(args)
    from benchmarks.cross_binding import s17a_published as profiles
    from benchmarks.cross_binding.model_references import (
        partial_outputs,
        pls,
        spectral_augmentation,
    )

    if args.label.startswith("s17a"):

        def spectra():
            for seed in (21, 42):
                x, _, _ = reflectance(24, 120, seed)
                yield f"reflectance-{seed}", x, np.random.default_rng(seed)

        # The paired transfer SDK requires a standard for every training ID.
        # Probe the calibration cohort here and retain the independent held-out CLI cases.
        original = profiles.transfer_cases
        origins = {}

        def standards(data):
            width = data.shape[0] // 2
            full, _, _ = reflectance(40, 120, 21)
            cols = np.linspace(0, 119, width, dtype=int)
            x = full[:32, cols]
            for case in original(data):
                if case.method not in (
                    "preprocessing.transfer.direct_standardization",
                    "preprocessing.transfer.piecewise_direct_standardization",
                ):
                    continue
                target = x * np.linspace(0.8, 1.1, width) + 0.05 * np.roll(x, 1, axis=1)
                yield replace(
                    case,
                    x=x,
                    evaluation=x,
                    target_domain=target,
                    variant="reflectance-calibration-" + case.variant,
                )

        def all_profiles():
            yield from profiles.spectral_profiles()
            for item in profiles.model_profiles():
                if not item.fixture.startswith("reflectance-calibration-"):
                    break
                origins[fixture(item.fit, item.query, item.inputs["X_target"])] = dict(
                    fixture_sha256=fixture(reflectance(40, 120, 21)[0]),
                    channels=np.linspace(0, 119, item.fit.shape[1], dtype=int).tolist(),
                )
                yield item

        with (
            patch.object(profiles, "transfer_cases", standards),
            patch.object(profiles, "spectra", spectra),
            patch.object(profiles, "cases", all_profiles),
        ):
            result = s17a(args)
        for row in result["cases"]:
            if row["fixture_sha256"] in origins:
                row.update(
                    derived_from=origins[row["fixture_sha256"]],
                    fixture_domain=fixture_domain.classify(derived=True),
                )
        return result
    if args.label == "partial-outputs":

        def cases():
            yield finite_quantiles(reflectance(40, 120, 21)[0])
            # The sampled designs include post-OLS requests without an
            # identified direction. Also test both latent components on
            # complete spectra at the PLS limit and on the PCR side.
            designs = []
            for n, seed in ((40, 21), (32, 42)):
                x, y, _ = reflectance(n, 120, seed)
                if fixture_domain.classify(x) != fixture_domain.NIRS:
                    raise ValueError("unqualified reflectance source")
                designs.append((f"full-reflectance-{n}x120-seed{seed}", x, y))
            yield from partial_outputs.continuum_cases(
                fixtures=designs, counts=(2,), alphas=(0.5, 0.75)
            )
            for source in (
                partial_outputs.approximate_press_cases,
                partial_outputs.continuum_cases,
            ):
                for cell in source():
                    if cell.scenario.startswith("reflectance"):
                        yield replace(cell, scenario="bands-from-nirs-" + cell.scenario)

        def selected(n, p, seed=21):
            x, y, q = reflectance(n, max(120, p), seed)
            if fixture_domain.classify(x) != fixture_domain.NIRS:
                raise ValueError("unqualified reflectance source")
            keep = np.linspace(0, x.shape[1] - 1, p, dtype=int)
            return x[:, keep], y, q[:, keep]

        with (
            patch.object(partial_outputs, "reflectance", selected),
            patch.object(partial_outputs, "cases", cases),
        ):
            result = compat_models(args)
        for row in result["cases"]:
            row["fixture_domain"] = fixture_domain.classify(derived=True)
        return result
    import importlib

    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import cross_val_predict

    from benchmarks.cross_binding.model_references import common, metrics, run
    from benchmarks.cross_binding.run_standalone_originals import matrix_of

    parents = {}

    def channels(seed, n, p, k=3, noise=0.05):
        full, y, scores = common.spectra(seed, n, max(120, p), k=k, noise=0.005)
        if fixture_domain.classify(full) != fixture_domain.NIRS:
            return common.spectra(seed, n, p, k, noise)
        keep = np.linspace(0, full.shape[1] - 1, p, dtype=int)
        x = full[:, keep]
        parents[fixture(full)] = (x, keep)
        return x, y, scores

    def cases(only):
        from benchmarks.cross_binding.model_references import missing_nipals

        def observed(responses, stress):
            x, y, q = reflectance(40, 120, 21)
            return x, y[:, None], q

        with patch.object(missing_nipals, "inputs", observed):
            cell = missing_nipals.nipals_case(1, 1, False)
            yield replace(cell, scenario="complete-reflectance-40x120-seed21")

        with (
            patch.object(pls, "SCENARIOS", [("reflectance-40x120", 40, 120, 3, 1, 2)]),
            patch.object(
                pls,
                "data",
                lambda seed, n, p, k, m: (lambda x, y, q: (x, y[:, None], q))(
                    *reflectance(n, p, seed)
                ),
            ),
        ):
            yield from pls.cases()
        # Classes of the response and of its cross-validated prediction.
        x, y, _ = reflectance(40, 120, 21)
        predicted = cross_val_predict(PLSRegression(3), x, y, cv=5)
        limits = np.quantile(y, (1 / 3, 2 / 3))
        yield metrics.classification_case(
            "labels",
            "bands-from-nirs-three-classes",
            np.digitize(np.ravel(predicted), limits),
            np.digitize(np.ravel(y), limits),
            metrics.LABEL_OUTPUTS,
            "scikit-learn",
        )
        with patch.object(
            spectral_augmentation, "spectra", lambda seed, n: spectrum(seed, 20, n)[0]
        ):
            for cell in spectral_augmentation.cases():
                if cell.method.endswith("channel_dropout"):
                    continue
                yield replace(cell, scenario="bands-from-nirs-" + cell.scenario)
        for family in (
            "heads",
            "diagnostics",
            "multiblock",
            "sparse_local",
            "stock_latent",
        ):
            module = importlib.import_module(
                "benchmarks.cross_binding.model_references." + family
            )
            seen = set()
            with patch.object(module, "spectra", channels):
                for cell in module.cases():
                    key = (cell.method, cell.reference_id)
                    if key not in seen:
                        seen.add(key)
                        yield replace(cell, scenario="sampled-bands-" + cell.scenario)

    with patch.object(run, "all_cases", cases):
        result = compat_models(args)
    retained = []
    for row in result["cases"]:
        scenario = row["scenario"]
        if "bands-from-nirs-" in scenario:
            row["fixture_domain"] = fixture_domain.classify(derived=True)
        elif "sampled-bands-" in scenario:
            matches = []
            for job in row.get("host_replay", []):
                if "X" not in job["request"]["inputs"]:
                    continue
                x = matrix_of(job["request"]["inputs"]["X"])
                for sha, (matrix, keep) in parents.items():
                    if np.array_equal(matrix[: len(x)], x):
                        matches.append((sha, keep.tolist()))
            if not matches:
                continue
            row["derived_from"] = dict(
                fixture_sha256=matches[0][0], channels=matches[0][1]
            )
            row["fixture_domain"] = fixture_domain.classify(derived=True)
        elif "reflectance-40x120" not in scenario:
            continue
        retained.append(row)
    result["cases"] = retained
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    result = (
        selectors(args) if args.label == "selectors" else supplemental_profiles(args)
    )
    write(args.out, result)


if __name__ == "__main__":
    main()
