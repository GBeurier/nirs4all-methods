"""Re-run stock callbacks and export independent SDK requests with binary64 operands."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.run_standalone_originals import mat
from campaign import ARCHIVE, read
from lanes import ERRORS, archived_scopes, reference_by_id
from measure import fixture


def host(spec):
    return {
        "R": "r",
        "GNU Octave": "octave",
        "Octave": "octave",
        "Python": "python",
        "Python · scikit-learn": "python",
        "MATLAB": "octave",
    }.get(spec["language"])


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def write_pair(args, row, reference, jobs, wall_ns):
    method = row["method"]
    identity = reference.get("reference_id")
    spec = reference_by_id(method, identity)
    if not spec or not host(spec) or identity == "matlab-wden":
        return
    sdk = host(spec)
    key = [method, identity, row["scenario"], row["fixture_sha256"]]
    record = {
        "method": method,
        "reference_id": identity,
        "sdk": sdk,
        "key": digest(key),
        "fixture_sha256": key[-1],
        "scenario": key[2],
        "language": spec["language"],
        "version": reference.get("version"),
        "implementation": reference["implementation"],
        "operator_ns": int(reference["elapsed_ms"] * 1e6),
        "pipeline_ns": wall_ns,
        "reference_role": reference["reference_role"],
        "output": reference["output"],
    }
    if not jobs:
        args.gap(method, identity, key[2], "No matched ABI projection for this output")
        return
    tasks = []
    record["fixture_domain"] = row.get("fixture_domain", "other")
    record["steps"] = []
    for field in ("conditioning_inputs",):
        if field in row["runs"]["cli"][0]:
            record[field] = row["runs"]["cli"][0][field]
    for index, job in enumerate(jobs):
        request = job["request"]
        if request["method_id"] != method:
            raise ValueError("cross-method capture")
        task = {
            "key": record["key"] + "-" + str(index),
            "method": method,
            "sdk": sdk,
            "request": request,
        }
        for field in ("train_ids", "query_ids", "domain"):
            if field in job:
                task[field] = job[field]
        from sdk_runner import ids

        matrix = request["inputs"]["X"]
        task.setdefault("train_ids", ids(matrix["rows"], "s"))
        if "eval" in request:
            query = request["eval"]["X"]
            task.setdefault(
                "query_ids",
                task["train_ids"] if query == matrix else ids(query["rows"], "q"),
            )
        line = json.dumps(task, allow_nan=False) + "\n"
        tasks.append(line)
        record["steps"].append(
            {
                "key": task["key"],
                "fields": job["fields"],
                "concatenate": job.get("concatenate", False),
                "operand_sha256": hashlib.sha256(line.encode()).hexdigest(),
            }
        )
    if isinstance(record["output"], dict) and "fields" in record["output"]:
        record["output"] = [
            dict(f, name=k) for k, f in record["output"]["fields"].items()
        ]
    reference_line = json.dumps(record, allow_nan=False)
    args.tasks.writelines(tasks)
    print(reference_line, file=args.references)


def archived_spectra(args, rows):
    from benchmarks.cross_binding.run_augmentation_qualification import (
        direct_augmentation,
    )
    from benchmarks.cross_binding.run_reference_transform_fixtures import (
        direct_transform,
        matrix,
        operands,
    )
    from lanes import numpy_archived_transform
    from n4m import roles

    entries = {m["method_id"]: m for m in roles.manifest()["methods"]}
    for root, scope, key in archived_scopes(ARCHIVE, "spectra"):
        if key not in rows:
            continue
        row = rows[key]
        method, scenario, _ = key
        runs = row["runs"]["cli"]
        for ref in runs:
            rid = ref.get("reference_id")
            spec = reference_by_id(method, rid)
            if not spec or host(spec) != "python":
                continue
            try:
                start = time.perf_counter_ns()
                data, recipes = operands(scope, root)
                recipe = recipes[ref["id"].removeprefix("cli-")]
                params = runs[0]["fit_parameters"]
                augmentation = method.startswith("augmentation.")
                if augmentation:
                    if method == "augmentation.splines.spline_smoothing":
                        from benchmarks.cross_binding.augmentation_spline_reference import (
                            spline_smoothing,
                        )
                        from benchmarks.cross_binding.run_augmentation_qualification import (
                            augmentation_output,
                        )
                        from measure import elapsed

                        output, ms = elapsed(spline_smoothing, matrix(data["fit"]))
                        output = augmentation_output(data, output)
                    else:
                        output, ms = direct_augmentation(scenario, data, recipe)
                elif (
                    method
                    in {
                        "preprocessing.derivatives.first_derivative",
                        "preprocessing.resampling.range_discretizer",
                    }
                    and spec.get("version") == "1.26.4"
                ):
                    output, ms, _ = numpy_archived_transform(data, recipe, spec)
                else:
                    output, ms = direct_transform(data, recipe)
                wall = time.perf_counter_ns() - start
                for field in ("values", "sample_ids"):
                    if output[field] != ref["output"][field]:
                        raise ValueError(
                            "live reference differs from phase one: " + field
                        )
                source = data["fit"]
                query = data["evaluate"]
                inputs = {"X": mat(matrix(source))}
                entry = entries[method]
                if entry["inputs"]["axis"] != "none":
                    inputs["axis"] = source["axis"]
                if entry["inputs"]["y"] == "required":
                    inputs["Y"] = mat(
                        np.asarray(source["y"]).reshape(len(source["x"]), -1)
                    )
                role = "augmenter" if augmentation else "transform"
                request = {
                    "method_id": method,
                    "params": params,
                    "inputs": inputs,
                    "roles": [role],
                }
                job = {
                    "request": request,
                    "train_ids": source["sample_ids"],
                    "fields": [
                        {
                            "source": "augment" if augmentation else role,
                            "name": "values",
                            "shape": list(np.shape(output["values"])),
                            "dtype": "float64",
                        }
                    ],
                }
                if not augmentation:
                    request["eval"] = {"X": mat(matrix(query))}
                    job["query_ids"] = query["sample_ids"]
                write_pair(
                    args, row, dict(ref, elapsed_ms=ms, output=output), [job], wall
                )
            except ERRORS as error:
                args.gap(method, rid, scenario, str(error))


def key(row):
    return row["method"], row["scenario"], row["fixture_sha256"]


def remeasure(args, rows, label):
    """Run the same pinned callback as phase one and bind it to a new SDK job."""
    from contextlib import ExitStack
    from unittest.mock import patch

    import current_references as current
    import ecosystem_stock as ecosystem
    import lanes
    from capture_sdk import jobs, observe, serial
    from measure import case, elapsed

    args.revision = next(iter(rows.values()))["revision"]
    args.label = label.removeprefix("reflectance-")
    args.samples = 5
    args.extra = ["--secondary"] if args.label == "vsn-mba" else []
    clocks = {}
    generators = {}
    materials = {}
    plans = {}

    def timed(fn, *a, **kw):
        start = time.perf_counter_ns()
        value, ms = elapsed(fn, *a, **kw)
        clocks[ms] = time.perf_counter_ns() - start
        if args.label == "current-mixed":
            if getattr(fn, "__name__", None) == "live_mixed_effects_reference":
                materials[ms] = a
        if (
            args.label in {"s17b", "current-diagnostics"}
            and getattr(fn, "__name__", None) == "evaluate"
        ):
            materials[ms] = a[1]
        if (getattr(fn, "__module__", None) or "").endswith(
            "recorded_r_selector"
        ) and len(a) == 7:
            generators[ms] = a[0], a[1], a[4], a[5]
        return value, ms

    def track(*a, **kw):
        row = case(*a, **kw)
        relevant = calls
        if row["method"] == "preprocessing.scatter.vsn" and "draws" in row:
            relevant = [req for req in calls if "eval" in req]
            if row["scenario"].endswith("calibration"):
                relevant = relevant[:1]
        plans[key(row)] = serial(jobs(row, relevant))
        if (
            args.label in {"s17b", "current-diagnostics"}
            and not row.get("host_replay")
            and row["runs"]["cli"][1]["elapsed_ms"] in materials
        ):
            from capture_sdk import diagnostics

            plans[key(row)] = serial(
                diagnostics(row, materials[row["runs"]["cli"][1]["elapsed_ms"]])
            )
        if args.label == "current-mixed":
            x, y, g, reml = materials[row["runs"]["cli"][1]["elapsed_ms"]]
            from sdk_runner import ids

            train = ids(len(x), "s")
            numerical = dict(
                method_id=row["method"],
                response=dict(
                    sample_ids=train, y=np.asarray(y).ravel().tolist(), cols=1
                ),
                group_columns=[dict(sample_ids=train, values=v.tolist()) for v in g.T],
                **row["parameters"],
            )
            req = dict(
                method_id=row["method"],
                inputs=dict(X=mat(x)),
                numerical=numerical,
                params={},
            )
            fields = [
                dict(name=k, source=k, shape=f["shape"], dtype=f["dtype"])
                for k, f in row["runs"]["cli"][1]["output"]["fields"].items()
            ]
            plans[key(row)] = [dict(request=req, fields=fields)]
        if not row["scenario"].endswith("calibration") or "draws" not in row:
            calls.clear()
        return row

    with ExitStack() as stack:
        calls = stack.enter_context(observe())
        for module in (lanes, current, ecosystem):
            stack.enter_context(patch.object(module, "case", track))
            stack.enter_context(patch.object(module, "elapsed", timed))
        if label.startswith("reflectance-"):
            from realistic import supplemental_profiles

            fresh = supplemental_profiles(args)
        elif label in ("s16-r", "s16-auswahl"):
            fresh = {"s16-r": lanes.s16_r, "s16-auswahl": lanes.s16_auswahl}[label](
                args
            )
        else:
            fresh = lanes.special(args)
    for row in fresh["cases"]:
        if key(row) not in rows:
            continue
        for ref in row["runs"]["cli"]:
            rid = ref.get("reference_id")
            if not reference_by_id(row["method"], rid):
                continue
            try:
                if not any(
                    prev.get("reference_id") == rid
                    and prev.get("version") == ref.get("version")
                    for prev in rows[key(row)]["runs"]["cli"]
                ):
                    raise ValueError(
                        "Reference identity or version changed during replay"
                    )
                wall = clocks.get(ref["elapsed_ms"])
                recorded = row.get("host_replay") or plans.get(key(row))
                for job in recorded or ():
                    if args.label == "current-keras":
                        from benchmarks.cross_binding.stochastic_augmentation_references import (
                            keras_mixup,
                        )

                        alpha = row["parameters"]["alpha"]
                        fold_records(
                            job["request"],
                            19,
                            lambda x, y, seed: dict(
                                records=keras_mixup(
                                    x, y.reshape(len(x), -1), alpha, seed
                                )[1]
                            ),
                        )
                    if args.label.startswith("s16"):
                        selector_draws(
                            job["request"],
                            row["scenario"],
                            generators.get(ref["elapsed_ms"], row.get("parameters")),
                        )
                write_pair(args, row, ref, recorded, wall)
            except ERRORS as error:
                args.gap(row["method"], rid, row["scenario"], str(error))


def exact_explainer(args, rows):
    """Explain the frozen catalog's public ridge model with SHAP and the SDK."""
    import importlib.metadata

    import shap
    from measure import fields
    from n4m.roles import method_class
    from sdk_runner import ids

    method = "diagnostics.explain.model_agnostic"
    rid = "python-shap-exactexplainer-on-the-empirical-background"
    ref = next(
        r
        for row in rows.values()
        if row["method"] == method
        for r in row["runs"]["cli"]
        if r.get("reference_id") == rid
    )
    if ref["version"] != importlib.metadata.version("shap"):
        raise ValueError("unmatched SHAP package")
    # These are BACKGROUND and TARGET from the frozen Python catalog runner.
    background = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    target = np.array([0.0, 1.0, 2.0, 6.0])
    for seed in (21, 42):
        x = np.random.default_rng(seed).normal(size=(12, 2))
        start = time.perf_counter_ns()
        ridge = method_class("models.regularized.ridge")().fit(background, target)

        def predict(z):
            return ridge.predict(z).ravel()

        explainer = shap.ExactExplainer(
            predict, shap.maskers.Independent(background, max_samples=len(background))
        )
        called = time.perf_counter_ns()
        result = explainer(x)
        ms = (time.perf_counter_ns() - called) / 1e6
        output = fields(
            dict(
                attributions=result.values,
                expected=result.base_values,
                predictions=predict(x),
            )
        )
        wall = time.perf_counter_ns() - start
        row = dict(
            method=method,
            scenario=f"exact-shap-catalog-ridge-{seed}",
            fixture_sha256=fixture(x, background, target),
            runs={"cli": [{}]},
        )
        num = dict(
            method_id=method,
            background=dict(
                sample_ids=ids(len(background), "b"),
                x=background.ravel().tolist(),
                cols=2,
            ),
            method="exact",
            baseline="background",
            n_permutations=0,
            n_coalitions=0,
            max_batch_rows=7,
            seed=93,
        )
        req = dict(method_id=method, params={}, inputs=dict(X=mat(x)), numerical=num)
        reports = [
            dict(name=f["name"], source=f["name"], shape=f["shape"], dtype=f["dtype"])
            for f in output
        ]
        write_pair(
            args,
            row,
            dict(ref, elapsed_ms=ms, output=output),
            [dict(request=req, fields=reports)],
            wall,
        )


def predictions(args, rows):
    """Replay only the external arms of the archived fit/evaluate routes."""
    from tempfile import TemporaryDirectory

    from benchmarks.cross_binding import run_anchored_prediction_fixtures as anch
    from lanes import config, r_prediction, read_record

    for root, scope, k in archived_scopes(ARCHIVE, "prediction"):
        if k not in rows:
            continue
        row = rows[k]
        routes = {r["route"]: r for r in scope["routes"]}
        names = [
            name
            for name in (
                "methods",
                "reference",
                "pls SDK archive",
                "mixOmics SDK archive",
            )
            if name in routes
        ]
        for ref in row["runs"]["cli"]:
            rid = ref.get("reference_id")
            spec = reference_by_id(k[0], rid)
            if not spec:
                continue
            try:
                start = time.perf_counter_ns()
                arm = names[int(ref["id"].split("-")[-1])]
                route = routes[arm]
                if route["dataset"]["sha256"] != routes["methods"]["dataset"]["sha256"]:
                    raise ValueError("different source bytes")
                data = read_record(root, route["dataset"])
                fit, query = data["fit"], data["evaluate"]
                x, y, q = (
                    np.asarray(a, dtype=np.float32).astype(float)
                    for a in (fit["x"], fit["y"], query["x"])
                )
                arrays = dict(x_train=x, y_train=y.reshape(len(x), -1), x_eval=q)
                inputs = dict(X=mat(x), Y=mat(arrays["y_train"]))
                binding = read_record(root, routes["methods"]["recipe"])
                params = dict(binding["pipeline"][-1]["params"])
                for key in ("blocks", "feature_groups"):
                    if key in params:
                        inputs[key] = params.pop(key)
                if binding.get("target_domain"):
                    arrays["x_target"] = np.asarray(
                        data["target_domain"]["x"], dtype=float
                    )
                    inputs["X_target"] = mat(arrays["x_target"])
                if binding.get("fit_influence"):
                    from collections import Counter

                    physical = fit["physical_sample_ids"]
                    counts = Counter(physical)
                    inputs["sample_weight"] = [1 / counts[v] for v in physical]
                    arrays["sample_weight"] = np.asarray(inputs["sample_weight"])
                with TemporaryDirectory() as work:
                    if host(spec) == "r":
                        _, record = r_prediction(
                            root,
                            scope,
                            None if arm == "reference" else route,
                            Path(work) / "stock",
                        )
                        measured = record["arms"]["reference"]
                        values, ms = measured["values"], measured["elapsed_ms"]
                    else:
                        learner = read_record(root, route["recipe"])["pipeline"][-1]
                        values, ms = anch.direct_python(
                            learner,
                            arrays,
                            Path(work),
                            config(["dev-release"], row["revision"])["dev-release"],
                            aom=k[0].startswith("aom_pop."),
                        )
                wall = time.perf_counter_ns() - start
                output = anch._output(values, query["sample_ids"])
                req = dict(
                    method_id=k[0],
                    roles=["predict"],
                    params=params,
                    inputs=inputs,
                    eval={"X": mat(q)},
                )
                job = dict(
                    request=req,
                    train_ids=fit["sample_ids"],
                    query_ids=query["sample_ids"],
                    fields=[
                        dict(
                            source="predict",
                            name="values",
                            shape=list(np.shape(output["values"])),
                            dtype="float64",
                        )
                    ],
                )
                write_pair(
                    args, row, dict(ref, elapsed_ms=ms, output=output), [job], wall
                )
            except ERRORS as error:
                args.gap(k[0], rid, k[1], str(error))


def diagnostic_jobs(method, data, node, output):
    """Project archived diagnostics onto the typed catalog entry points."""

    def array(a):
        return np.asarray(a["values"]).reshape(a["shape"])

    def source(d):
        return dict(
            sample_ids=d["sample_ids"], x=d["x"]["values"], cols=d["x"]["shape"][1]
        )

    def response(d):
        return dict(sample_ids=d["sample_ids"], y=d["y"]["values"], cols=1)

    fit = data["fit"]
    params = node["parameters"]
    aux = data["auxiliary"]
    aliases = {}
    fields = output["fields"]
    if method == "diagnostics.linear_sum_assignment":
        aliases = dict(assignment_rows="row_ind", assignment_columns="col_ind")
        req = dict(method_id=method, params=params, inputs=dict(X=mat(array(fit["x"]))))
    else:
        num = dict(method_id=method)
        if method == "diagnostics.explain.tree_shap":
            fit = data["evaluate"]
            forest = {k: v["values"] for k, v in aux.items()}
            forest.update(
                tree_offsets=forest.pop("offsets"),
                default_left=[0] * len(forest["feature"]),
                n_outputs=1,
                strictly_less=False,
                base_offset=[params["base"]],
                tree_scale=params["scale"],
            )
            num.update(ensemble=forest)
        elif method == "model_selection.fanova":
            probe = data["evaluate"]
            num.update(
                validation_scores=response(fit),
                bounds=array(aux["domain"]).tolist(),
                feature_types=aux["types"]["values"],
                num_trees=16,
                max_depth=8,
                min_samples_leaf=1,
                max_features=0,
                seed=params["seed"],
                max_order=2,
                max_marginal_evaluations=1000000,
                evaluation=dict(source=source(probe), response=response(probe)),
            )
        elif method == "model_selection.mixed_effects":
            groups = [
                dict(sample_ids=fit["sample_ids"], values=col.tolist())
                for col in array(aux["group_matrix"]).T
            ]
            num.update(
                response=response(fit),
                group_columns=groups,
                reml=bool(params["reml"]),
                tolerance=1e-10,
                max_evaluations=3000,
            )
        else:
            return []
        req = dict(
            method_id=method,
            params={},
            inputs=dict(X=mat(array(fit["x"]))),
            numerical=num,
        )
    return [
        dict(
            request=req,
            train_ids=fit["sample_ids"],
            fields=[
                dict(
                    name=k, source=aliases.get(k, k), shape=f["shape"], dtype=f["dtype"]
                )
                for k, f in fields.items()
            ],
        )
    ]


def typed(args, rows, label):
    from benchmarks.cross_binding import run_anchored_domain_fixtures as domain
    from benchmarks.cross_binding import run_anchored_partition_fixtures as anch
    from lanes import typed_case
    from measure import fields

    operation = label.removeprefix("archived-")
    for root, scope, k in archived_scopes(ARCHIVE, operation):
        if k not in rows:
            continue
        row = rows[k]
        qualified = [
            r
            for r in row["runs"]["cli"]
            if reference_by_id(k[0], r.get("reference_id"))
        ]
        if not qualified:
            continue
        for ref in qualified:
            method, scenario, _ = k
            rid = ref["reference_id"]
            try:
                begin = time.perf_counter_ns()
                data, recipes = anch.operands(scope, root)
                train = data["fit"]
                node = recipes["methods"]["pipeline"][0]
                jobs = row.get("host_replay")
                if operation == "domain":
                    stock = recipes["reference"]["pipeline"][0]
                    output, ms, _ = domain.measure_stock_sopls(
                        "cli", scenario, data, stock
                    )
                else:
                    runs, _, _ = typed_case(root, scope, {}, "dev-release", [])
                    fresh = next(r for r in runs if r.get("reference_id") == rid)
                    output, ms = fresh["output"], fresh["elapsed_ms"]
                wall = time.perf_counter_ns() - begin
                if operation == "diagnostics":
                    if not jobs:
                        jobs = diagnostic_jobs(method, data, node, output)
                    output = [dict(name=k, **v) for k, v in output["fields"].items()]
                else:
                    x = np.asarray(
                        train["x"], dtype=float if operation == "domain" else np.float32
                    ).astype(float)
                    req = dict(
                        method_id=method, params=node["params"], inputs={"X": mat(x)}
                    )
                    job = {"request": req, "train_ids": train["sample_ids"]}
                    if operation == "folds":
                        req["roles"] = ["splitter"]
                        result = []
                        for fold in output:
                            if fold["sample_ids"] != train["sample_ids"]:
                                raise ValueError("split identity order")
                            result.append(np.asarray(fold["values"]) < 0)
                        output = fields({"folds": result})
                        job["fields"] = [
                            dict(
                                name="folds",
                                source="folds",
                                shape=list(np.shape(result)),
                                dtype="bool",
                            )
                        ]
                    elif operation == "selection":
                        req["roles"] = ["selector"]
                        selected = output["selected_columns"]
                        output = fields(
                            {"selected_indices": np.asarray(selected, dtype=int)}
                        )
                        job["fields"] = [
                            dict(
                                name="selected_indices",
                                source="selected_indices",
                                shape=[len(selected)],
                                dtype="int64",
                            )
                        ]
                    else:
                        req["roles"] = ["predict"]
                        req["inputs"]["Y"] = mat(
                            np.asarray(train["y"]).reshape(len(x), -1)
                        )
                        req["inputs"]["blocks"] = node["blocks"]
                        query = data[output["input_partition"]]
                        req["eval"] = {"X": mat(np.asarray(query["x"]))}
                        job["query_ids"] = query["sample_ids"]
                        job["fields"] = [
                            dict(
                                source="predict",
                                name="values",
                                shape=list(np.shape(output["values"])),
                                dtype="float64",
                            )
                        ]
                    jobs = [job]
                write_pair(
                    args, row, dict(ref, elapsed_ms=ms, output=output), jobs, wall
                )
            except (*ERRORS, StopIteration) as error:
                args.gap(method, rid, scenario, str(error) or "No live reference arm")


def published(args, rows, label):
    from unittest.mock import patch

    import n4m
    from benchmarks.cross_binding import qualify_selector_published as lane
    from benchmarks.cross_binding import selector_published_campaign as projector
    from capture_sdk import jobs, observe, serial
    from realistic import spectrum

    realistic = label.startswith("reflectance")
    plan = (
        lane.planned_cases(True, set()) + lane.planned_cases(False, set())
        if realistic
        else lane.planned_cases(label == "selectors-deterministic", set())
    )
    seen = set()
    for item in plan:
        if not (item.uses_draws or item.deterministic):
            continue
        if (realistic or item.deterministic) and (item.method, item.reference) in seen:
            continue
        seen.add((item.method, item.reference))
        try:
            from dataclasses import replace

            walls = []

            def run_package(*args, run=item.runner):
                start = time.perf_counter_ns()
                result = run(*args)
                walls.append(time.perf_counter_ns() - start)
                return result

            with (
                patch.object(lane, "TIME_REPEATS", 1),
                patch.object(
                    lane, "band_data", spectrum if realistic else lane.band_data
                ),
                observe() as calls,
            ):
                cell = lane.run_case(replace(item, runner=run_package))
            artifact = {
                "time_repeats": 1,
                "cells": [cell],
                "source_revision": next(iter(rows.values()))["revision"],
                "native_version": n4m.version(),
                "host": "linux",
                "tolerance": {"atol": 1e-12, "rtol": 1e-10},
            }
            (group,) = projector.scopes(artifact).items()
            row = projector.case(*group, artifact)
            if realistic:
                row.update(
                    scenario="reflectance-" + row["scenario"],
                    fixture_sha256=fixture(*spectrum(item.data_seed, *item.shape)),
                    fixture_domain="nirs",
                )
            if key(row) not in rows:
                raise ValueError("selector identity absent from CLI")
            reference_model.assign_reference_roles(item.method, row["runs"]["cli"])
            for ref in row["runs"]["cli"]:
                if not ref.get("reference_id"):
                    continue
                recorded = serial(jobs(row, calls))
                for job in recorded:
                    req = job["request"]
                    if "draws" in req["inputs"]:
                        fold_records(
                            req,
                            item.data_seed,
                            lambda x, y, seed: item.runner(
                                x, y, item.reference_params, seed
                            ),
                        )
                write_pair(args, row, ref, recorded, walls[0])
        except ERRORS as error:
            args.gap(item.method, item.reference, item.id, str(error))


def fold_records(req, seed, callback):
    """Call the stock generator again inside each actual catalog fit partition."""
    from benchmarks.cross_binding.run_standalone_originals import matrix_of

    x = matrix_of(req["inputs"]["X"])
    y = matrix_of(req["inputs"]["Y"]) if "Y" in req["inputs"] else None
    if y is not None and y.shape[1] == 1:
        y = y.ravel()
    traces = []
    for k in (0, 1):
        fit = list(range(1 - k, len(x), 2))
        ref = callback(x[fit], None if y is None else y[fit], seed)
        traces.append(
            dict(
                fold=k,
                fit=fit,
                records=[np.asarray(r).tolist() for r in ref["records"]],
            )
        )
    req["fold_draws"] = traces


def selector_draws(req, scenario, source):
    from tempfile import TemporaryDirectory

    from benchmarks.cross_binding.selector_references.package_profiles import (
        draws_from_run,
        run_auswahl,
        run_carsalgo,
    )
    from benchmarks.cross_binding.selector_references.recorded_r_selector import run

    if "draws" not in req["inputs"]:
        return
    scenario = scenario.removeprefix("reflectance-")
    if scenario.startswith("s16a-"):
        script, package, options, seed = source

        def generate(x, y, seed):
            with TemporaryDirectory() as work:
                return dict(
                    records=run(script, package, x, y, options, seed, Path(work))[
                        "draws"
                    ]
                )

        fold_records(req, seed, generate)
    elif scenario.startswith("s16b-"):
        name = scenario.split("-")[1]

        def generate(x, y, seed):
            result = (
                run_carsalgo(x, y, source)
                if name == "carsalgo"
                else run_auswahl(name, x, y, source)
            )
            return dict(records=draws_from_run(result))

        fold_records(req, None, generate)


def draws(args, rows):
    from benchmarks.cross_binding import qualify_draws_published as lane
    from capture_sdk import jobs, observe, serial
    from measure import fields

    by_id = {s: row for row in rows.values() for s in row.get("source_cells", [])}
    for item in lane.all_cases():
        try:
            row = by_id[item.id]
            ref = next(
                r
                for r in row["runs"]["cli"]
                if r.get("reference_id") == item.reference_id
            )
            start = time.perf_counter_ns()
            x, stock = item.recorded()
            wall = time.perf_counter_ns() - start
            with observe() as calls:
                item.native(x, stock["records"])
            output = fields(
                {
                    k: np.asarray(v, dtype=float).reshape(-1)
                    for k, v in stock["result"].items()
                }
            )
            recorded = serial(jobs(row, calls))
            for job in recorded:
                req = job["request"]
                if item.method.startswith("models.ensembles"):
                    from benchmarks.cross_binding.run_standalone_originals import (
                        matrix_of,
                    )

                    query = matrix_of(req["eval"]["X"])
                    fold_records(
                        req,
                        item.data_seed,
                        lambda a, b, c: lane.run_bagging_sklearn(
                            a, b, query, item.params, c
                        ),
                    )
                elif item.method.endswith("gaussian_noise"):
                    fold_records(
                        req,
                        item.data_seed,
                        lambda a, b, c: lane.run_gaussian_noise(a, item.params, c),
                    )
            ms = stock.get("elapsed_ms")
            write_pair(
                args,
                row,
                dict(
                    ref, elapsed_ms=np.median(ms) if ms else wall / 1e6, output=output
                ),
                recorded,
                wall,
            )
        except (*ERRORS, StopIteration) as error:
            args.gap(item.method, item.reference_id, item.id, str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    label = args.raw.stem
    rows = {key(c): c for c in read(args.raw)["cases"]}
    with (
        (args.out / (label + ".tasks")).open("w") as tasks,
        (args.out / (label + ".references")).open("w") as refs,
        (args.out / (label + ".errors")).open("w") as errors,
    ):
        args.tasks = tasks
        args.references = refs

        def gap(m, r, s, reason):
            print(
                json.dumps(dict(method=m, reference_id=r, scenario=s, reason=reason)),
                file=errors,
            )

        args.gap = gap
        if label == "archived-spectra":
            archived_spectra(args, rows)
        else:
            if label == "archived-prediction":
                predictions(args, rows)
            elif label.startswith("archived-"):
                typed(args, rows, label)
            elif label == "draws-published":
                draws(args, rows)
            elif "selectors" in label:
                published(args, rows, label)
            elif rows:
                remeasure(args, rows, label)
                if label == "current-diagnostics":
                    exact_explainer(args, rows)


if __name__ == "__main__":
    main()
