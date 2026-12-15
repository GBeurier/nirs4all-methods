"""Re-run stock callbacks and export independent SDK requests with binary64 operands."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from campaign import ARCHIVE, read
from lanes import ERRORS, archived_scopes, reference_by_id
from measure import fixture

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.run_standalone_originals import mat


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
        "versions": reference.get("versions", {}),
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
        for field in (
            "train_ids",
            "query_ids",
            "domain",
            "cell",
            "probe_row",
            "mask_row",
        ):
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
    from lanes import normalize_spectral_recipe, numpy_archived_transform
    from n4m import roles

    from benchmarks.cross_binding.run_augmentation_qualification import (
        direct_augmentation,
    )
    from benchmarks.cross_binding.run_reference_transform_fixtures import (
        direct_transform,
        matrix,
        operands,
    )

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
                normalize_spectral_recipe(method, recipes)
                recipe = recipes[ref["id"].removeprefix("cli-")]
                params = runs[0]["fit_parameters"]
                augmentation = method.startswith("augmentation.")
                if augmentation:
                    if method == "augmentation.splines.spline_smoothing":
                        from measure import elapsed

                        from benchmarks.cross_binding.augmentation_spline_reference import (
                            spline_smoothing,
                        )
                        from benchmarks.cross_binding.run_augmentation_qualification import (
                            augmentation_output,
                        )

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
                    if "final_weights" in ref["output"]:
                        from benchmarks.cross_binding.published_references.baselines import (
                            pybaselines_transform,
                        )

                        values, weights = pybaselines_transform(
                            ref["implementation"].rsplit(".", 1)[-1],
                            matrix(data["evaluate"]),
                            recipe["pipeline"][0]["params"],
                            final_weights=True,
                        )
                        if not np.array_equal(values, output["values"]):
                            raise ValueError(
                                "Reference conditioning replay changed the output"
                            )
                        output["final_weights"] = weights.tolist()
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
    args.label = label.removeprefix("reflectance-").removeprefix("extra-")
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
        if getattr(getattr(fn, "func", None), "__name__", None) in (
            "relative_gain_array",
            "beads_baseline_with_condition",
        ):
            materials[ms] = fn.args[0]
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
        if label == "extra-compat-models-imgaug":
            scalar_jobs = jobs(row, relevant)
            matrix = scalar_jobs[0]["request"]["inputs"]["X"]
            row.update(
                scenario=row["scenario"] + "-reflectance",
                fixture_sha256=fixture(
                    np.asarray(matrix["data"]).reshape(matrix["rows"], matrix["cols"])
                ),
                fixture_identity_kind="sampled reflectance, float32 promoted to binary64",
            )
        if row["method"] == "preprocessing.scatter.vsn" and "draws" in row:
            relevant = [req for req in calls if "eval" in req]
            if row["scenario"].endswith("calibration"):
                relevant = relevant[:1]
        if args.label == "current-swpa-classification":
            from measure import fields

            ref = row["runs"]["cli"][1]
            p = next(x for x in ref["output"] if x["name"] == "p_values")
            ref["output"] = fields({"selected_support": np.ravel(p["values"]) < 0.05})
            schema = [
                {k: f[k] for k in ("name", "shape", "dtype")} for f in ref["output"]
            ]
            plans[key(row)] = serial(jobs(row, relevant, output_schema=schema))
        else:
            plans[key(row)] = serial(jobs(row, relevant))
        if row["scenario"] == "vsn-nirapi-affine-secondary":
            req = next(
                r for r in calls if r.get("eval", {}).get("X") == r["inputs"].get("X")
            )
            field = next(
                f for f in row["runs"]["cli"][1]["output"] if f["name"] == "calibration"
            )
            plans[key(row)] = serial(
                [
                    dict(
                        request=req,
                        fields=[
                            dict(
                                source="transform",
                                name="calibration",
                                shape=field["shape"],
                                dtype=field["dtype"],
                            )
                        ],
                    )
                ]
            )
        if (
            args.label in {"s17b", "current-diagnostics"}
            and not row.get("host_replay")
            and row["runs"]["cli"][1]["elapsed_ms"] in materials
        ):
            from capture_sdk import diagnostics

            plans[key(row)] = serial(
                diagnostics(row, materials[row["runs"]["cli"][1]["elapsed_ms"]])
            )
        if (
            row["method"] in {"model_selection.relative_gain", current.BEADS}
            and (key_ms := row["runs"]["cli"][1]["elapsed_ms"]) in materials
        ):
            x = materials[key_ms]
            beads = row["method"] == current.BEADS
            req = dict(
                method_id=row["method"],
                inputs=dict(X=mat(x)),
                params=row["parameters"],
                roles=["transform" if beads else "procedure"],
            )
            f = row["runs"]["cli"][0]["output"][0]
            plans[key(row)] = [
                dict(
                    request=req,
                    fields=[
                        dict(
                            source="baseline" if beads else "paired_gains",
                            name=f["name"],
                            shape=f["shape"],
                            dtype=f["dtype"],
                        )
                    ],
                )
            ]
        if row["method"] == "filters.x_outlier" and "thresholds" in row:
            masks = [c for c in calls if c["method_id"] == row["method"]]
            if len(masks) != 4:
                raise ValueError("Missing outlier bracket calls")
            plans[key(row)] = serial(
                [
                    dict(
                        request=req,
                        mask_row=0 if i < 2 else -1,
                        concatenate=True,
                        fields=[
                            dict(
                                name="membership",
                                source="mask",
                                shape=[1],
                                dtype="bool",
                            )
                        ],
                    )
                    for i, req in enumerate(masks)
                ]
            )
        if args.label == "current-mixed":
            x, y, g, _ = materials[row["runs"]["cli"][1]["elapsed_ms"]]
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
        if args.label == "vsn-mba":
            from functools import wraps

            from n4m.roles import VariableSortingNormalization

            from benchmarks.cross_binding import vsn_reference

            comparison = vsn_reference.nirapi_comparison
            fit = VariableSortingNormalization.fit

            def timed_comparison(*a, **kw):
                # Stop the outer reference clock before the attached ABI replay.
                started = time.perf_counter_ns()

                @wraps(fit)
                def stop(*args, **kwargs):
                    nonlocal duration
                    duration = time.perf_counter_ns() - started
                    return fit(*args, **kwargs)

                duration = None
                with patch.object(VariableSortingNormalization, "fit", stop):
                    result = comparison(*a, **kw)
                if duration is None:
                    raise ValueError("Missing VSN arm boundary")
                clocks[result["elapsed_ms"]["reference"]] = duration
                return result

            stack.enter_context(
                patch.object(vsn_reference, "nirapi_comparison", timed_comparison)
            )
        for module in (lanes, current, ecosystem):
            stack.enter_context(patch.object(module, "case", track))
            stack.enter_context(patch.object(module, "elapsed", timed))
        if label.startswith("extra-"):
            from campaign import write
            from supplement import generate

            fresh = generate(args)
            if label == "extra-compat-models":
                for sample in fresh["cases"]:
                    # These adapters identify a generated fixture by the
                    # case ID. Bind the substituted input bytes as well.
                    previous = key(sample)
                    requests = plans.get(previous, [])
                    sample["fixture_sha256"] = digest(
                        [sample["fixture_sha256"], sample["derived_from"], requests]
                    )
                    sample["scenario"] += "-reflectance"
                    sample["fixture_identity_kind"] = (
                        "source spectra, adapter and captured SDK inputs"
                    )
                    plans[key(sample)] = requests
            directory = args.out.parent / "supplement"
            directory.mkdir(exist_ok=True)
            write(directory / (label + ".json"), fresh)
            rows = {key(c): c for c in fresh["cases"]}
        elif label.startswith("reflectance-"):
            from realistic import supplemental_profiles

            fresh = supplemental_profiles(args)
        elif label in ("s16-r", "s16-auswahl"):
            fresh = {"s16-r": lanes.s16_r, "s16-auswahl": lanes.s16_auswahl}[label](
                args
            )
        else:
            begin = time.perf_counter_ns()
            fresh = lanes.special(args)
            if args.label == "current-swpa-classification" and fresh["cases"]:
                clocks[fresh["cases"][0]["runs"]["cli"][1]["elapsed_ms"]] = (
                    time.perf_counter_ns() - begin
                )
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
                if (
                    recorded
                    and len(recorded) > 1
                    and any(j["request"].get("roles") == ["predict"] for j in recorded)
                ):
                    # The frozen public regressor returns held-out predictions,
                    # not a transform of the held-out latent scores.
                    recorded = [
                        j
                        for j in recorded
                        if j["request"].get("roles") != ["transform"]
                    ]
                for job in recorded or ():
                    if (
                        label == "extra-s17b"
                        and row["scenario"] == "s17b-distinct-distances-reflectance"
                    ):
                        # Only this tie-free profile needs no optional draw
                        # operand on an X-only chart. Preserve the CLI record.
                        request = job["request"]
                        if request["params"]["min_samples"] != 1:
                            raise ValueError("Expected one other neighbour")
                        inputs = dict(request["inputs"])
                        del inputs["draws"]
                        job["request"] = dict(request, inputs=inputs)
                    if args.label.startswith("vsn-"):
                        vsn_draws(row, job, args.label.split("-")[-1])
                    if (
                        row["method"] == "filters.x_outlier"
                        and "draws" in job["request"]["inputs"]
                    ):
                        import os

                        from benchmarks.cross_binding import mcd_profiles as mcd

                        def support(x, y, seed, params=row["parameters"]):
                            if params.get("preset") == "robustbase_0_99":
                                result = mcd.robustbase_reference(
                                    x,
                                    params["mcd_alpha"],
                                    True,
                                    os.environ["N4M_RSCRIPT"],
                                )
                            else:
                                result = mcd.sklearn_reference(
                                    x, params.get("mcd_support_fraction")
                                )
                            return dict(
                                records=[np.asarray(result["raw_support"]).tolist()]
                            )

                        fold_records(job["request"], None, support)
                    if (
                        row["method"] == "augmentation.noise.multiplicative_noise"
                        and "draws" in job["request"]["inputs"]
                    ):
                        from benchmarks.cross_binding.stochastic_augmentation_references import (
                            uchida_scaling,
                        )

                        fold_records(
                            job["request"],
                            73,
                            lambda x, y, seed, sigma=row["parameters"]["sigma_gain"]: (
                                dict(records=uchida_scaling(x, sigma, seed)[1])
                            ),
                        )
                    if row["method"] == "selection.st":
                        from benchmarks.cross_binding.qualify_selector_published import (
                            run_plsvarsel,
                        )

                        fold_records(
                            job["request"],
                            7,
                            lambda x, y, seed, params=row["parameters"]: run_plsvarsel(
                                "st", x, y, params, seed
                            ),
                        )
                    if args.label == "current-swpa-classification":
                        fold_records(
                            job["request"],
                            271,
                            lambda x, y, seed: lanes.swpa_classification(args, (x, y)),
                        )
                    if args.label == "current-keras":
                        from benchmarks.cross_binding.stochastic_augmentation_references import (
                            keras_mixup,
                        )

                        alpha = row["parameters"]["alpha"]
                        fold_records(
                            job["request"],
                            19,
                            lambda x, y, seed, alpha=alpha: dict(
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
        from realistic import spectrum

        x, _ = spectrum(seed, 12, 2)
        start = time.perf_counter_ns()
        ridge = method_class("models.regularized.ridge")().fit(background, target)

        def predict(z, ridge=ridge):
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
            scenario=f"exact-shap-catalog-ridge-reflectance-{seed}",
            fixture_domain="nirs",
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

    from lanes import config, r_prediction, read_record

    from benchmarks.cross_binding import run_anchored_prediction_fixtures as anch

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
    from lanes import typed_case
    from measure import fields

    from benchmarks.cross_binding import run_anchored_domain_fixtures as domain
    from benchmarks.cross_binding import run_anchored_partition_fixtures as anch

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
                        if node.get("adapter") == "y":
                            req["inputs"]["Y"] = mat(np.asarray(train["y"]).reshape(len(x), -1))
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
    from capture_sdk import jobs, observe, serial
    from realistic import spectrum

    from benchmarks.cross_binding import qualify_selector_published as lane
    from benchmarks.cross_binding import selector_published_campaign as projector

    realistic = label.startswith("reflectance")
    plan = (
        lane.planned_cases(True, set()) + lane.planned_cases(False, set())
        if realistic
        else lane.planned_cases(label == "selectors-deterministic", set())
    )
    if label == "projected-spa":
        plan = lane.planned_cases(True, {"selection.spa"})
    if label == "projected-stability":
        plan = list(lane.mcuve_cases())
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

            def run_package(*args, run=item.runner, walls=walls):
                start = time.perf_counter_ns()
                result = run(*args)
                # Record the same invocation for an in-process selector.
                # Otherwise the projector times a second invocation while
                # the pipeline clock still describes the warm-up.
                if not result.get("elapsed_ms"):
                    result = dict(
                        result, elapsed_ms=[(time.perf_counter_ns() - start) / 1e6]
                    )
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
            cells = [cell]
            wall_by_id = {cell["id"]: walls[0]}
            if item.method == "selection.spa" and item.deterministic:
                # The two same-acronym controls compare their supports on
                # the same rows against deterministic successive projections.
                for control in plan:
                    if (
                        control.method == item.method
                        and control.params == item.params
                        and control.shape == item.shape
                        and control.data_seed == item.data_seed
                        and not control.deterministic
                    ):
                        offset = len(walls)
                        with (
                            patch.object(lane, "TIME_REPEATS", 1),
                            patch.object(
                                lane,
                                "band_data",
                                spectrum if realistic else lane.band_data,
                            ),
                        ):
                            cells.append(
                                lane.run_case(
                                    replace(
                                        control,
                                        runner=lambda *a, run=control.runner: (
                                            run_package(*a, run=run)
                                        ),
                                    )
                                )
                            )
                        wall_by_id[control.id] = walls[offset]
            artifact = {
                "time_repeats": 1,
                "cells": cells,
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
                schema = None
                if item.method == "selection.stability":
                    from measure import fields

                    # libPLS SortedVariable ranks signed RI. Its RI output
                    # also determines the paper's top-k by absolute RI.
                    # The CLI separately compares the full signed ordering.
                    ri = next(
                        f for f in ref["output"] if f["name"] == "reliability_index"
                    )
                    order = np.argsort(-np.abs(np.ravel(ri["values"])), kind="stable")
                    if len(order) != item.shape[1]:
                        raise ValueError("Invalid reliability index width")
                    score = fields(
                        {
                            "selected_support": np.isin(
                                np.arange(len(order)), order[: item.params["top_k"]]
                            )
                        }
                    )
                    ref = dict(ref, output=score)
                    schema = [
                        {k: f[k] for k in ("name", "shape", "dtype")} for f in score
                    ]
                recorded = serial(jobs(row, calls, output_schema=schema))
                for job in recorded:
                    req = job["request"]
                    if "draws" in req["inputs"]:
                        fold_records(
                            req,
                            item.data_seed,
                            lambda x, y, seed, item=item: item.runner(
                                x, y, item.reference_params, seed
                            ),
                        )
                index = next(
                    i
                    for i, c in enumerate(cells)
                    if projector.declared_reference(item.method, c)[0]["id"]
                    == ref["reference_id"]
                )
                write_pair(args, row, ref, recorded, wall_by_id[cells[index]["id"]])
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


def vsn_draws(row, job, distribution):
    """Regenerate the author draws on the exact CV fit subsets."""
    from dataclasses import replace
    from unittest.mock import patch

    from sdk_runner import matrix

    from benchmarks.cross_binding import vsn_reference as source

    req = job["request"]
    spec = next(
        (
            c
            for c in source.CASES
            if row["scenario"].startswith("vsn-" + distribution + "-" + c.name + "-")
        ),
        None,
    )
    nirapi = row["scenario"] == "vsn-nirapi-affine-secondary"
    if nirapi:
        spec = source.CASES[1]
    if spec is None and "-reflectance-" in row["scenario"]:
        spec = source.Case("reflectance", 24, 120, 2, 19, 23, 21)
    if not spec:
        raise ValueError("unmatched VSN source")
    x = matrix(req["inputs"]["X"])
    probe = matrix(req["eval"]["X"])
    split = np.array_equal(x, probe)

    def generate(population):
        with patch.object(
            source.Case, "matrices", lambda c: (population, population[:3])
        ):
            local = replace(spec, train_rows=len(population))
            if nirapi:
                return source.nirapi_comparison(local, include_operands=True)["draws"]
            return source.octave_reference(local, distribution).records

    if split:
        fold_records(req, None, lambda part, y, seed: dict(records=generate(part)))
    else:
        n = len(x)
        req["fold_draws"] = [
            dict(fold=0, fit=list(range(n, n + len(probe))), records=generate(probe)),
            dict(fold=1, fit=list(range(n)), records=req["inputs"]["draws"]),
        ]
        # Core refits the full population after fold evaluation.
        req["inputs"]["draws"] = generate(np.vstack([x, probe]))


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


def spectral_draws(args, rows):
    """Reuse the recorded-draw profiles with channel samples from reflectance."""
    from unittest.mock import patch

    from benchmarks.cross_binding import fixture_domain
    from benchmarks.cross_binding import qualify_draws_published as lane
    from benchmarks.cross_binding.model_references.partial_outputs import reflectance

    design = lane.design_data

    def sampled(seed, n, p):
        x, y, _ = reflectance(max(40, n), 120, seed)
        if fixture_domain.classify(x) != fixture_domain.NIRS:
            raise ValueError(f"{seed}: source failed NIR checks")
        return x[:n, np.linspace(0, 119, p, dtype=int)], y[:n]

    def groups(seed, n, p):
        _, labels, strata = design(seed, n, p)
        return sampled(seed, n, p)[0], labels, strata

    with (
        patch.object(lane, "band_data", sampled),
        patch.object(lane, "design_data", groups),
    ):
        draws(args, rows, derived=True)


def draws(args, rows, derived=False):
    from capture_sdk import jobs, observe, serial
    from measure import fields

    from benchmarks.cross_binding import qualify_draws_published as lane

    extra = []
    seen = set()
    by_id = {s: row for row in rows.values() for s in row.get("source_cells", [])}
    for item in lane.all_cases():
        try:
            if derived:
                if item.method in seen or not (
                    item.method.startswith("models.ensembles")
                    or item.method == "diagnostics.permanova"
                ):
                    continue
                seen.add(item.method)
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
                from measure import elapsed

                native, native_ms = elapsed(item.native, x, stock["records"])
            output = fields(
                {
                    k: np.asarray(v, dtype=float).reshape(-1)
                    for k, v in stock["result"].items()
                }
            )
            if derived:
                from measure import case, native_run

                from benchmarks.cross_binding import fixture_domain

                observed = fields(
                    {
                        k: np.asarray(v, dtype=float).reshape(-1)
                        for k, v in native.items()
                    }
                )
                ms = stock.get("elapsed_ms")
                ref = dict(
                    ref, elapsed_ms=np.median(ms) if ms else wall / 1e6, output=output
                )
                row = case(
                    item.method,
                    "reflectance-" + row["scenario"],
                    fixture(x, *stock["records"]),
                    row["revision"],
                    [native_run(observed, native_ms), ref],
                    parameters=item.params,
                    source_cells=[item.id],
                    fixture_domain=fixture_domain.classify(derived=True),
                )
                extra.append(row)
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
                        lambda a, b, c, query=query, item=item: (
                            lane.run_bagging_sklearn(a, b, query, item.params, c)
                        ),
                    )
                elif item.method.endswith("gaussian_noise"):
                    fold_records(
                        req,
                        item.data_seed,
                        lambda a, b, c, item=item: lane.run_gaussian_noise(
                            a, item.params, c
                        ),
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

    if derived:
        from campaign import write
        from measure import document

        directory = args.out.parent / "supplement"
        directory.mkdir(exist_ok=True)
        write(directory / "projected-draws.json", document(extra))


def dedicated_fit(args, rows):
    """Match diagnostics and estimator probes with a dedicated SDK observation."""
    from inspect import getclosurevars, signature

    from measure import elapsed, fields

    from benchmarks.cross_binding.model_references.run import all_cases

    methods = {
        "diagnostics.explain.linear_shap",
        "model_selection.mixed_effects",
        "models.regularized.robust_pls",
        "models.sparse.sparse_pls_da",
    }
    for spec in all_cases(methods):
        m = spec.method
        scenario = f"compat-{spec.reference_id}-{spec.scenario}"
        try:
            row = next(
                c
                for c in rows.values()
                if c["method"] == m and c["scenario"] == scenario
            )
            ref = next(
                r
                for r in row["runs"]["cli"]
                if r.get("reference_id") == spec.reference_id
            )
            before = time.perf_counter_ns()
            stock, ms = elapsed(spec.reference)
            if ref.get("version") and ref["version"] not in stock["versions"].values():
                raise ValueError("stock release changed")
            output = fields(stock["outputs"])
            wall = time.perf_counter_ns() - before
            argspec = getclosurevars(spec.native).nonlocals
            argspec.update(
                {k: v.default for k, v in signature(spec.native).parameters.items()}
            )
            x = argspec["X"]
            req = dict(method_id=m, params=spec.parameters, inputs={"X": mat(x)})
            if m.endswith(".mixed_effects"):
                from sdk_runner import ids

                train = ids(len(x), "s")
                opts = argspec["options"]
                req["numerical"] = dict(
                    method_id=m,
                    response=dict(
                        sample_ids=train, y=argspec["y"].ravel().tolist(), cols=1
                    ),
                    group_columns=[
                        dict(
                            sample_ids=train, values=argspec["groups"].ravel().tolist()
                        )
                    ],
                    reml=bool(opts["reml"]),
                    tolerance=opts["tolerance"],
                    max_evaluations=opts["max_evaluations"],
                )
                mapping = {k: k for k in spec.compare_keys}
            elif m.endswith(".linear_shap"):
                req["numerical"] = dict(
                    method_id=m,
                    model=dict(
                        kind="affine",
                        coefficients=argspec["coef"].ravel().tolist(),
                        intercept=np.atleast_1d(argspec["intercept"]).tolist(),
                        reference=argspec["background"].mean(axis=0).tolist(),
                    ),
                )
                mapping = {k: k for k in ("attributions", "expected", "predictions")}
            elif m.endswith(".robust_pls"):
                # Identify the slopes of the public, linear refit using unit
                # contrasts. No coefficient from the direct binding is read.
                req.update(
                    roles=["predict"],
                    eval={
                        "X": mat(np.vstack((np.zeros(x.shape[1]), np.eye(x.shape[1]))))
                    },
                )
                req["inputs"]["Y"] = mat(argspec["y"].reshape(len(x), 1))
                mapping = {"coefficients": "unit_contrasts"}
            else:
                req.update(roles=["classifier"], eval={"X": mat(argspec["Xt"])})
                req["inputs"]["labels"] = argspec["labels"].astype(int).tolist()
                mapping = {"classes": "predict_labels"}
            reports = [
                dict(
                    name=f["name"],
                    source=mapping[f["name"]],
                    shape=f["shape"],
                    dtype=f["dtype"],
                )
                for f in output
                if f["name"] in mapping
            ]
            write_pair(
                args,
                row,
                dict(ref, elapsed_ms=ms, output=output),
                [dict(request=req, fields=reports)],
                wall,
            )
        except (*ERRORS, StopIteration) as error:
            args.gap(
                m,
                spec.reference_id,
                scenario,
                str(error) or "No corresponding CLI scenario",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--supplement", action="store_true")
    parser.add_argument("--dedicated-fit", action="store_true")
    parser.add_argument(
        "--projection",
        choices=[
            "projected-diagnostics",
            "projected-stability",
            "projected-spa",
            "projected-draws",
            "projected-onpls",
            "projected-nipals",
            "projected-partial",
        ],
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    label = "dedicated-fit" if args.dedicated_fit else args.projection or args.raw.stem
    if args.supplement:
        label = "extra-" + label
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
        if label == "composed":
            from composed import replay

            replay(args, rows)
        elif label == "projected-draws":
            spectral_draws(args, rows)
        elif label == "projected-diagnostics":
            from sdk_projections import diagnostic_profiles

            diagnostic_profiles(args, rows, write_pair, diagnostic_jobs)
        elif label in {"projected-stability", "projected-spa"}:
            published(args, rows, label)
        elif args.projection:
            from sdk_projections import project

            project(args, rows, label, write_pair)
        elif label == "dedicated-fit":
            dedicated_fit(args, rows)
        elif label == "archived-spectra":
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
