"""Common observables for SDKs that expose predictions or support, without fit traces."""

from __future__ import annotations

import time

import numpy as np
from measure import elapsed, fields, fixture

from benchmarks.cross_binding import fixture_domain
from benchmarks.cross_binding.run_standalone_originals import mat


def profiles(label):
    """Yield the exact input, public operation and corresponding stock observable."""
    if label == "projected-onpls":
        from benchmarks.cross_binding.model_references.stock_latent import (
            ONPLS_REVISION,
            onpls_calibration,
            onpls_cases,
            upstream_onpls,
        )

        cls = upstream_onpls()[0].OnPLS
        from realistic import spectrum

        def inputs():
            for spec in onpls_cases():
                yield spec.scenario, *spec.native.__defaults__
            x, _ = spectrum(21, 80, 120)
            yield (
                "centered-reflectance-80x120",
                x - x.mean(axis=0),
                [40] * 3,
                dict(n_joint=1, n_unique_per_block=[0] * 3),
            )

        for scenario, x, sizes, params in inputs():

            def scores(x=x, params=params, sizes=sizes):
                calibration, scale = onpls_calibration(x)
                blocks = np.split(calibration, np.cumsum(sizes)[:-1], axis=1)
                k = params["n_joint"]
                model = cls(
                    pred_comp=k * (1 - np.eye(len(sizes), dtype=np.int32)),
                    orth_comp=np.asarray(params["n_unique_per_block"], dtype=np.int32),
                    eps=1e-14,
                    max_iter=1000,
                    verbose=0,
                )
                model.fit(blocks)
                return {"joint_scores": np.column_stack(model.T) / scale}, {
                    "OnPLS": f"0.0.1+{ONPLS_REVISION}"
                }

            yield (
                "models.multiblock.on_pls",
                scenario + "-joint-scores",
                dict(
                    roles=["transform"],
                    params=params,
                    inputs=dict(X=mat(x), blocks=sizes),
                ),
                scores,
                "transform",
            )
    if label == "projected-nipals":
        from benchmarks.cross_binding.model_references.missing_nipals import (
            METHOD,
            mixomics,
        )
        from benchmarks.cross_binding.model_references.pls import data

        # The frozen catalog transport accepts finite numbers. Exercise the
        # observed-only limit without imputing a single missing measurement.
        for seed in (711, 712):
            x, y, q = data(seed, 40, 12, 4, 1)
            for k in (1, 2):

                def observed(x=x, y=y, q=q, k=k):
                    stock = mixomics(x, y, q, k)
                    return {"predictions": stock["outputs"]["predictions"]}, stock[
                        "versions"
                    ]

                yield (
                    METHOD,
                    f"complete-observations-{seed}-k{k}",
                    dict(
                        roles=["predict"],
                        params={"n_components": k},
                        inputs=dict(X=mat(x), Y=mat(y)),
                        eval=dict(X=mat(q)),
                    ),
                    observed,
                    "predict",
                )
    if label == "projected-partial":
        from benchmarks.cross_binding.model_references.partial_outputs import (
            continuum_cases,
            wvc_cases,
        )

        for spec in wvc_cases():
            x, y, *_ = spec.reference.__defaults__

            def support(spec=spec):
                stock = spec.reference()
                scores = np.ravel(stock["outputs"]["final_scores"])
                order = np.argsort(-scores, kind="stable")
                return {
                    "selected_support": np.isin(
                        np.arange(len(order)), order[: spec.parameters["top_k"]]
                    )
                }, stock["versions"]

            yield (
                spec.method,
                spec.scenario + "-support",
                dict(
                    roles=["selector"],
                    params=spec.parameters,
                    inputs=dict(X=mat(x), Y=mat(y.reshape(len(x), 1))),
                ),
                support,
                "selected_support",
            )
        for spec in continuum_cases():
            if spec.parameters["n_components"] != 1:
                continue
            x, y, *_ = spec.reference.__defaults__

            def direction(spec=spec):
                stock = spec.reference()
                return {"directions": stock["outputs"]["directions"]}, stock["versions"]

            # With one latent component the regression slope is collinear
            # with the first direction. Its norm and sign are arbitrary.
            probe = np.vstack((np.zeros(x.shape[1]), np.eye(x.shape[1])))
            yield (
                spec.method,
                spec.scenario + "-unit-direction",
                dict(
                    roles=["predict"],
                    params=spec.parameters,
                    inputs=dict(X=mat(x), Y=mat(y.reshape(len(x), 1))),
                    eval=dict(X=mat(probe)),
                ),
                direction,
                "unit_direction",
            )


def project(args, rows, label, emit):
    from lanes import ERRORS
    from sdk_runner import matrix

    for method, scenario, request, fn, source in profiles(label):
        row = next(c for c in rows.values() if c["method"] == method)
        ref = next(
            r for r in row["runs"]["cli"] if r.get("reference_role") == "primary"
        )
        try:
            operands = [matrix(request["inputs"]["X"])]
            if "Y" in request["inputs"]:
                operands.append(matrix(request["inputs"]["Y"]))
            if "eval" in request:
                operands.append(matrix(request["eval"]["X"]))
            start = time.perf_counter_ns()
            (values, versions), ms = elapsed(fn)
            output = fields(values)
            wall = time.perf_counter_ns() - start
            if ref.get("version") and ref["version"] not in versions.values():
                raise ValueError("stock release changed")
            request["method_id"] = method
            (f,) = output
            job = dict(
                request=request,
                fields=[
                    dict(
                        name=f["name"],
                        source=source,
                        shape=f["shape"],
                        dtype=f["dtype"],
                    )
                ],
            )
            emit(
                args,
                dict(
                    row,
                    scenario=scenario,
                    fixture_sha256=fixture(*operands),
                    fixture_domain=fixture_domain.classify(operands[0]),
                ),
                dict(ref, output=output, elapsed_ms=ms, versions=versions),
                [job],
                wall,
            )
        except ERRORS as error:
            args.gap(method, ref["reference_id"], scenario, str(error))


def diagnostic_profiles(args, rows, emit, jobs):
    """Explain a reflectance tree and integrate a full factorial of spectral losses."""
    import importlib.metadata
    import json
    import os
    import subprocess
    from pathlib import Path

    import shap
    from campaign import write
    from measure import case, document, native_run
    from realistic import spectrum
    from sdk_runner import ids
    from sklearn.tree import DecisionTreeRegressor

    from benchmarks.cross_binding import diagnostics_live_evidence as fixtures
    from benchmarks.cross_binding import run_diagnostic_qualification as diagnostic

    extra = []
    x, y = spectrum(21, 80, 6)
    x = x.astype(np.float32).astype(float)
    tree = DecisionTreeRegressor(max_depth=5, random_state=0).fit(x[:60], y[:60])
    nodes = tree.tree_
    tree_arrays = dict(
        X=x[60:],
        offsets=np.array([0, nodes.node_count]),
        feature=nodes.feature,
        threshold=nodes.threshold,
        left=nodes.children_left,
        right=nodes.children_right,
        value=nodes.value[:, 0, 0],
        cover=nodes.weighted_n_node_samples,
    )

    def explain():
        stock = shap.TreeExplainer(tree, feature_perturbation="tree_path_dependent")
        return {
            "attributions": stock.shap_values(x[60:]),
            "expected": np.full(20, np.ravel(stock.expected_value)[0]),
            "predictions": tree.predict(x[60:]),
        }

    _, _, design, params, _ = next(fixtures.fanova_control_cases())
    # Twelve validation losses for two choices of wavelength per outer
    # factor and three choices for the middle one. The complete factorial
    # keeps the stock integration control independent of the forest stream.
    losses = np.array(
        [
            np.mean((y - x[:, i] - x[:, 2 + j] + x[:, 4 + k]) ** 2)
            for i, j, k in design["validation_X"].astype(int)
        ]
    )
    # Center validation losses before measuring fractions of their variance.
    losses -= losses.mean()
    design["Y"] = np.tile(losses, 128)
    design["validation_Y"] = losses

    def encoded(a):
        return diagnostic.tensor(np.asarray(a))

    for method, entry, arrays, options in [
        (
            "diagnostics.explain.tree_shap",
            "tree_shap",
            tree_arrays,
            dict(base=0.0, scale=1.0, n_trees=1),
        ),
        ("model_selection.fanova", "fanova", design, params),
    ]:
        source = next(r for r in rows.values() if r["method"] == method)
        ref = next(
            r for r in source["runs"]["cli"] if r.get("reference_role") == "primary"
        )
        start = time.perf_counter_ns()
        if entry == "tree_shap":
            values, ms = elapsed(explain)
            versions = {
                k: importlib.metadata.version(k) for k in ("shap", "scikit-learn")
            }
            data = dict(
                fit={},
                evaluate=dict(sample_ids=ids(20, "q"), x=encoded(arrays["X"])),
                auxiliary={k: encoded(v) for k, v in arrays.items() if k != "X"},
            )
        else:
            result = json.loads(
                subprocess.check_output(
                    [
                        os.environ["CAMPAIGN_FANOVA_PYTHON"],
                        Path(__file__).with_name("fanova_stock.py"),
                    ],
                    input=json.dumps(
                        dict(
                            inputs={k: encoded(v) for k, v in arrays.items()},
                            parameters=options,
                        )
                    ),
                    text=True,
                )
            )
            values, ms, versions = (
                result["fields"],
                result["elapsed_ms"],
                result["versions"],
            )
            data = dict(
                fit=dict(
                    sample_ids=ids(len(arrays["X"]), "s"),
                    x=encoded(arrays["X"]),
                    y=encoded(arrays["Y"]),
                ),
                evaluate=dict(
                    sample_ids=ids(12, "q"),
                    x=encoded(arrays["validation_X"]),
                    y=encoded(losses),
                ),
                auxiliary={k: encoded(arrays[k]) for k in ("types", "domain")},
            )
        stock = fields(values)
        wall = time.perf_counter_ns() - start
        actual, cli_ms = elapsed(diagnostic.binding, entry, arrays, options)
        reference = dict(ref, output=stock, elapsed_ms=ms, versions=versions)
        measured = native_run(
            fields({k: actual[k] for k in values}),
            cli_ms,
            profile="analysis-all",
            baseline="analysis-all",
        )
        row = case(
            method,
            entry + "-reflectance-bands",
            fixture(x, y, *arrays.values()),
            source["revision"],
            [measured, reference],
            parameters=options,
        )
        row["fixture_domain"] = fixture_domain.classify(derived=True)
        extra.append(row)
        plan = jobs(
            method,
            data,
            dict(parameters=options),
            dict(fields={f["name"]: f for f in stock}),
        )
        emit(args, row, reference, plan, wall)
    root = args.out.parent / "supplement"
    root.mkdir(exist_ok=True)
    write(root / "projected-diagnostics.json", document(extra))
