"""CLI lane adapters. Archived manifests supply inputs and recipes."""

import json
import multiprocessing
import os
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from campaign import (
    CONDA,
    LOCK,
    NODE,
    ROOT,
    library,
    module,
    read,
    runner,
    runtime,
    sha,
    write,
)
from measure import (
    case,
    document,
    edge,
    elapsed,
    field_edges,
    fields,
    fixture,
    native_run,
    observation,
)

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.model_references.common import SkipCell, sign_align
from benchmarks.cross_binding.qualification_fixture_inventory import read_record

ERRORS = (
    ArithmeticError,
    AssertionError,
    AttributeError,
    ImportError,
    KeyError,
    OSError,
    RuntimeError,
    SkipCell,
    subprocess.SubprocessError,
    TypeError,
    ValueError,
)
OPTIONAL = {
    "model_selection.mixed_effects": "analysis-mixed",
    "model_selection.fanova": "analysis-fanova",
}
FIXTURE_ROOTS = {
    "domain": (
        "anchored-fixtures-new-domain-paired-sdk-v2",
        "anchored-fixtures-new-domain-axis-only-sdk-v2",
        "anchored-fixtures-new-domain-encoding-only-sdk-v2",
        "anchored-fixtures-multiblock",
    ),
    "mixture": ("anchored-fixtures-new-mixup",),
    "stack": ("complete-fixtures",),
}


def fixture_roots(archive, operation):
    if operation in FIXTURE_ROOTS:
        return [archive / name for name in FIXTURE_ROOTS[operation]]
    roots = [archive / "complete-fixtures", archive / "anchored-supplemental-fixtures"]
    roots.extend(sorted(archive.glob("additional-*-fixtures*")))
    if operation == "spectra":
        roots.extend(sorted(archive.glob("supplemental-*-fixtures")))
    if operation == "diagnostics":
        roots.extend(
            archive / name
            for name in (
                "anchored-diagnostic-canonical-fixtures",
                "anchored-fixtures-survival",
                "anchored-shap-exact-fixtures-v4",
            )
        )
    return roots


def archived_scopes(archive, operation):
    seen = set()
    for root in fixture_roots(archive, operation):
        for scope in read(root / "manifest.json")["scenarios"]:
            wanted = {"spectra", "multiblock"} if operation == "domain" else {operation}
            if scope.get("operation") not in wanted:
                continue
            if (
                scope["method"] == "preprocessing.scatter.vsn"
                and operation == "spectra"
            ):
                reference_route = next(
                    route for route in scope["routes"] if route["route"] == "reference"
                )
                reference_recipe = read_record(root, reference_route["recipe"])
                if (
                    reference_recipe["pipeline"][0]["operator"]
                    == "numpy.corrcoef+numpy.average (VSN)"
                ):
                    scope = {
                        **scope,
                        "method": "preprocessing.scatter.correlation_weighted_snv",
                    }
            key = (
                scope["method"],
                scope["scenario"],
                scope["routes"][0]["dataset"]["sha256"],
            )
            if key not in seen:
                seen.add(key)
                yield root, scope, key


def config(profiles, revision):
    from benchmarks.cross_binding.qualify_spectral_variants import identify_build
    from benchmarks.cross_binding.run_anchored_spectral_fixtures import PROFILES

    return {
        profile: identify_build(
            ROOT / "build",
            PROFILES.get(profile, "native_c_abi"),
            profile,
            revision,
            device=os.getenv("CUDA_VISIBLE_DEVICES"),
        )
        for profile in profiles
    }


def problem(method, scenario, error, **details):
    detail = getattr(error, "stderr", None)
    if isinstance(detail, bytes):
        detail = detail.decode(errors="replace")
    return {
        "method": method,
        "scenario": scenario,
        "reason": f"{type(error).__name__}: {error}",
        **({"stderr": detail.strip()} if detail else {}),
        **details,
    }


def tag_reference(method, run):
    found = reference_model.classify_reference(method, run)
    if found:
        run["role"] = "reference"
        run["reference_role"], run["reference_id"] = found
    return run


def python_reference_version(callable_name):
    packages = {
        "astropy": "astropy",
        "numpy": "numpy",
        "pybaselines": "pybaselines",
        "scipy": "scipy",
        "sklearn": "scikit-learn",
        "statsmodels": "statsmodels",
    }
    namespace = callable_name.split(".", 1)[0]
    return version(packages[namespace]) if namespace in packages else None


def declared_run(method, identifier, label, language, observed, ms, versions):
    declared = reference_model.declaration(method)
    specs = [
        declared["primary"],
        *declared.get("additional_primaries", ()),
        *declared["secondaries"],
    ]
    matches = [
        spec
        for spec in specs
        if spec
        and label in (spec["implementation"], *spec.get("match", ()))
        and (language is None or spec["language"].casefold() == language.casefold())
    ]
    reference_version = None
    if len(matches) == 1:
        selected = matches[0]
        language = selected["language"]
        if selected.get("version") in versions.values():
            reference_version = selected["version"]
    if language is None:
        language = "R" if "::" in label else "Python"
    if reference_version is None and len(versions) == 1:
        reference_version = next(iter(versions.values()))
    return tag_reference(
        method,
        observation(
            identifier,
            "reference",
            label,
            language,
            observed,
            ms,
            version=reference_version,
            versions=versions,
        ),
    )


def selected_presets(method, builds):
    requirement = OPTIONAL.get(
        method, OPTIONAL.get(method.replace("diagnostics.", "model_selection."))
    )
    if requirement:
        return requirement, [requirement, "analysis-all"]
    return "dev-release", list(builds)


def build_runner(build, executable=None):
    return {
        "executable": str(
            executable or build["probe"].with_name("n4m_standalone_role_runner")
        ),
        "library": str(build["library_path"]),
        "revision": build["metadata"]["library_revision"],
        "version": build["metadata"]["library_version"],
        "threads": build["metadata"]["effective_threads"],
    }


def numpy_archived_transform(inputs, recipe, primary):
    from benchmarks.cross_binding.run_reference_transform_fixtures import matrix
    from benchmarks.cross_binding.run_transform_qualification import spectra
    from benchmarks.cross_binding.spectral_replay_evidence import (
        POSITIONAL_OUTPUT_UNITS,
        positional_output,
    )

    operator, observer = recipe["pipeline"]
    query = inputs["evaluate"]
    request = {
        "x": matrix(query).tolist(),
        "call": operator["operator"],
        "params": operator["params"],
    }
    response = json.loads(
        subprocess.check_output(
            [
                os.environ["CAMPAIGN_NUMPY126_PYTHON"],
                Path(__file__).with_name("numpy_stock.py"),
            ],
            input=json.dumps(request),
            text=True,
        )
    )
    if response["version"] != primary["version"]:
        raise ValueError(
            f"Expected NumPy {primary['version']}, got {response['version']}"
        )
    values = np.asarray(response["values"], dtype=np.float64)
    kind = observer.get("params", {}).get("output", True)
    if kind in POSITIONAL_OUTPUT_UNITS:
        out = positional_output(kind, query["sample_ids"], values)
    else:
        out = spectra(
            query["sample_ids"],
            query["axis"],
            values,
            "Declared fixture and transform output axis",
        )
        out["axis_unit"] = query["axis_unit"]
    return out, response["elapsed_ms"], response["version"]


def normalize_spectral_recipe(method, recipes):
    """Resolve the pre-split VSN name on both CLI and SDK replays."""
    if method == "preprocessing.scatter.correlation_weighted_snv":
        methods_step = recipes["methods"]["pipeline"][0]
        reference_step = recipes["reference"]["pipeline"][0]
        if (
            methods_step["operator"] == "n4m.roles.VariableSortingNormalization"
            and reference_step["operator"] == "numpy.corrcoef+numpy.average (VSN)"
        ):
            methods_step["operator"] = "n4m.roles.CorrelationWeightedSNV"
            reference_step["operator"] = (
                "numpy.corrcoef+numpy.average (correlation-weighted SNV)"
            )


def spectral_case(root, scope, builds, baseline, selected):
    from benchmarks.cross_binding import run_anchored_spectral_fixtures as anch
    from benchmarks.cross_binding.augmentation_spline_reference import spline_smoothing
    from benchmarks.cross_binding.published_references.baselines import (
        pybaselines_transform,
    )
    from benchmarks.cross_binding.run_augmentation_qualification import (
        augmentation_output,
        direct_augmentation,
    )
    from benchmarks.cross_binding.run_reference_transform_fixtures import (
        direct_transform,
        operands,
    )

    method, scenario = scope["method"], scope["scenario"]
    data, recipes = operands(scope, root)
    normalize_spectral_recipe(method, recipes)
    augmentation = (
        recipes["methods"]["pipeline"][-1]["operator"] == anch.AUGMENTED_CALIBRATION
    )
    primary = reference_model.declaration(method)["primary"]
    reference_recipe = recipes.get("reference")
    reference_step = (
        reference_recipe["pipeline"][int(augmentation)] if reference_recipe else {}
    )
    reference_label = reference_step.get("operator", "")
    native_params = recipes["methods"]["pipeline"][int(augmentation)]["params"]
    if reference_label == "pybaselines.Baseline.airpls":
        native_params.update(
            edge_fraction=0.0,
            edge_weight=0.0,
            difference_order=reference_step["params"]["diff_order"],
        )
    elif reference_label == "pybaselines.Baseline.imodpoly":
        native_params.update(
            mask_initial_peaks=reference_step["params"]["mask_initial_peaks"],
            deviation_points="all",
        )
    elif reference_label == "pybaselines.Baseline.modpoly":
        native_params.update(
            reference_spectrum=(
                "original"
                if reference_step["params"].get("use_original")
                else "previous"
            ),
            stop_rule="baseline_change",
        )
    native_fn = anch.native_augmentation if augmentation else anch.native_transform
    output, ms = native_fn(
        scope, data, recipes["methods"], builds[baseline], direct_only=True
    )
    anchor = native_run(output, ms, baseline, baseline, fit_parameters=native_params)
    if reference_model.declaration(method).get("conditioning"):
        anchor["conditioning_inputs"] = {
            "params": recipes["methods"]["pipeline"][0]["params"],
            "input_max_abs": float(np.max(np.abs(anch.matrix(data["evaluate"])))),
        }
    runs, gaps = [anchor], []
    for arm, recipe in recipes.items():
        try:
            direct_fn = direct_augmentation if augmentation else direct_transform
            argv = (scenario, data, recipe) if augmentation else (data, recipe)
            label = recipe["pipeline"][int(augmentation)]["operator"]
            role = (
                "binding"
                if arm == "methods" or label.startswith(("n4m.", "pls4all.", "Methods"))
                else "reference"
            )
            package_version = None
            if (
                role == "reference"
                and method
                in {
                    "preprocessing.derivatives.first_derivative",
                    "preprocessing.resampling.range_discretizer",
                }
                and label == primary["implementation"]
            ):
                out, ms, package_version = numpy_archived_transform(
                    data, recipe, primary
                )
            elif (
                role == "reference"
                and method == "augmentation.splines.spline_smoothing"
            ):
                package_version = version("scipy")
                if package_version != primary["version"]:
                    raise ValueError(
                        f"Spline reference requires SciPy {primary['version']}"
                    )
                label = primary["implementation"]
                x = anch.matrix(data["fit"])
                values, ms = elapsed(spline_smoothing, x)
                out = augmentation_output(data, values)
            else:
                out, ms = direct_fn(*argv)
                if role == "reference" and recipe["language"].casefold() == "python":
                    package_version = python_reference_version(label)
                if role == "reference" and label.startswith("pybaselines.Baseline."):
                    name = label.rsplit(".", 1)[-1]
                    if name in anch.WHITTAKER_METHODS:
                        values, weights = pybaselines_transform(
                            name,
                            anch.matrix(data["evaluate"]),
                            recipe["pipeline"][0]["params"],
                            final_weights=True,
                        )
                        if not np.array_equal(values, out["values"]):
                            raise ValueError(
                                "The conditioning replay changed the reference values"
                            )
                        out["final_weights"] = weights.tolist()
            runs.append(
                tag_reference(
                    method,
                    observation(
                        f"cli-{arm}",
                        role,
                        label,
                        recipe["language"],
                        out,
                        ms,
                        **({"version": package_version} if package_version else {}),
                        **(
                            {
                                "build": baseline,
                                "binding_route": "python",
                                "native_library_sha256": sha(library(baseline)),
                            }
                            if role == "binding"
                            else {}
                        ),
                    ),
                )
            )
        except ERRORS as error:
            gaps.append(problem(method, scenario, error, arm=arm))
    for profile in selected:
        if profile == baseline:
            continue
        try:
            out, ms = native_fn(
                scope, data, recipes["methods"], builds[profile], direct_only=True
            )
            runs.append(
                native_run(out, ms, profile, baseline, fit_parameters=native_params)
            )
        except ERRORS as error:
            gaps.append(problem(method, scenario, error, profile=profile))
    return runs, gaps


def r_prediction(root, scope, route, work):
    from benchmarks.cross_binding import run_reference_r_fixtures as r

    work.mkdir(parents=True, exist_ok=True)
    job = r.plan(root, scope, work, route)
    if job is None:
        raise ValueError("No matching R regression adapter for the archived recipe")
    request, response = work / "request.json", work / "result.json"
    write(request, [{k: v for k, v in job.items() if k != "fixture"}])
    subprocess.run(
        [os.environ["N4M_RSCRIPT"], "--vanilla", r.DRIVER, "cli", request, response],
        check=True,
    )
    record = read(response)[job["id"]]
    if record.get("error"):
        raise ValueError(record["error"])
    if (record["fixture_sha256"], record["fit_ids"], record["query_ids"]) != (
        job["fixture_sha256"],
        job["fit_ids"],
        job["query_ids"],
    ):
        raise ValueError("R regression did not return the planned identities")
    return job, record


def prediction_case(root, scope, builds, baseline, selected):
    from benchmarks.cross_binding import run_anchored_prediction_fixtures as anch
    from benchmarks.cross_binding.cpp_pipeline_prediction import (
        CppAffineStackCompression,
    )

    method, scenario = scope["method"], scope["scenario"]
    routes = {route["route"]: route for route in scope["routes"]}
    if not scope["shared_primary_fixture"]:
        raise ValueError("The archived fit and reference inputs differ")
    data = read_record(root, routes["methods"]["dataset"])
    binding = read_record(root, routes["methods"]["recipe"])
    fit, query = data["fit"], data["evaluate"]
    x, y, x_eval = (
        np.asarray(value, dtype=np.float32).astype(np.float64)
        for value in (fit["x"], fit["y"], query["x"])
    )
    ids = query["sample_ids"]
    arrays = {"x_train": x, "y_train": y.reshape(len(x), -1), "x_eval": x_eval}
    if binding.get("target_domain"):
        arrays["x_target"] = np.asarray(data["target_domain"]["x"], dtype=np.float64)
    if binding.get("fit_influence"):
        from collections import Counter

        physical = fit["physical_sample_ids"]
        counts = Counter(physical)
        arrays["sample_weight"] = np.asarray([1.0 / counts[key] for key in physical])
    runs, gaps = [], []
    owner_facades = {
        "aom_pop.aom_chain_screen_refit",
        "aom_pop.aom_staged_chain_campaign",
        "aom_pop.linear_ridge_stack",
    }
    for profile in selected:
        build = builds[profile]
        try:
            if method in owner_facades:
                loaded_library = str(build["library_path"])
                launch = {
                    **build,
                    "env": {
                        **build["env"],
                        "N4M_LIB_PATH": loaded_library,
                        "N4M_LIBRARY_PATH": loaded_library,
                    },
                }
                with TemporaryDirectory(prefix="aom-native-") as directory:
                    observed, ms = anch.direct_python(
                        binding["pipeline"][-1],
                        arrays,
                        Path(directory),
                        launch,
                        aom=True,
                    )
                runs.append(
                    native_run(
                        anch._output(observed, ids),
                        ms,
                        profile,
                        baseline,
                        transport="Methods owner procedure over the C ABI",
                    )
                )
                continue
            params = dict(binding["pipeline"][-1]["params"])
            fit_options = {
                option: np.asarray(params.pop(key))
                for key, option in (
                    ("blocks", "block_sizes"),
                    ("feature_groups", "feature_groups"),
                )
                if key in params
            }
            factory = lambda _: CppAffineStackCompression(params, build_runner(build))
            observed, ms = anch.native_values(
                method,
                arrays,
                build,
                params,
                build["metadata"]["effective_threads"],
                fit_options,
                factory,
            )
            runs.append(native_run(anch._output(observed, ids), ms, profile, baseline))
        except ERRORS as error:
            gaps.append(problem(method, scenario, error, profile=profile))
    with TemporaryDirectory(prefix="prediction-") as directory:
        work = Path(directory)
        # These two archived R recipes describe external package calls. The
        # other SDK archive recipes describe host replay of the native model.
        direct_arms = (
            "methods",
            "reference",
            "pls SDK archive",
            "mixOmics SDK archive",
        )
        for index, arm in enumerate(name for name in direct_arms if name in routes):
            route = routes[arm]
            if route["dataset"]["sha256"] != routes["methods"]["dataset"]["sha256"]:
                gaps.append(
                    {
                        "method": method,
                        "scenario": scenario,
                        "arm": arm,
                        "reason": "The alternate reference uses different fixture bytes",
                    }
                )
                continue
            try:
                recipe = read_record(root, route["recipe"])
                learner = recipe["pipeline"][-1]
                operator = learner.get("operator", learner.get("call"))
                role = (
                    "binding"
                    if arm == "methods" or operator.startswith(("n4m.", "pls4all."))
                    else "reference"
                )
                if recipe["language"].lower() == "r" or operator.startswith(
                    ("r_reference.", "kernlab_pls_reference.")
                ):
                    job, record = r_prediction(
                        root,
                        scope,
                        None if arm == "reference" else route,
                        work / f"r-{index}",
                    )
                    measured = record["arms"]["reference"]
                    operator = job["reference_options"]["symbol"]
                    versions = {
                        job["reference_options"]["package"]: record["runtime"][
                            "reference_version"
                        ],
                    }
                    values, ms = measured["values"], measured["elapsed_ms"]
                    run = declared_run(
                        method,
                        f"cli-arm-{index}",
                        operator,
                        "R",
                        anch._output(values, ids),
                        ms,
                        versions,
                    )
                elif recipe["language"].lower() == "python":
                    values, ms = anch.direct_python(
                        learner,
                        arrays,
                        work,
                        builds[baseline],
                        aom=method.startswith("aom_pop.")
                        or method == "models.neural.multibranch_regressor",
                    )
                    run = observation(
                        f"cli-arm-{index}",
                        role,
                        operator,
                        "Python",
                        anch._output(values, ids),
                        ms,
                    )
                    if role == "binding":
                        run.update(
                            build=baseline,
                            binding_route="python",
                            native_library_sha256=sha(library(baseline)),
                        )
                    else:
                        run["version"] = python_reference_version(operator)
                    tag_reference(method, run)
                else:
                    raise ValueError(
                        f"{recipe['language']}: no direct regression adapter for {operator}"
                    )
                runs.append(run)
            except ERRORS as error:
                gaps.append(problem(method, scenario, error, arm=arm))
    return runs, gaps


def live_archived_diagnostic(method, data, node):
    from current_references import cox_stock, r_version

    from benchmarks.cross_binding import run_diagnostic_qualification as diagnostic
    from parity.generate_mixed_effects_reference import (
        convergence,
        live_mixed_effects_reference,
    )

    entry = node["entry"]
    arrays = {
        name: diagnostic.decode_tensor(value)
        for name, value in data["auxiliary"].items()
    }
    for role, (x_name, y_name) in diagnostic.primary_roles(
        entry, node["label"]
    ).items():
        arrays[x_name] = diagnostic.decode_tensor(data[role]["x"])
        if y_name is not None:
            arrays[y_name] = diagnostic.decode_tensor(data[role]["y"])
    params = diagnostic.archive_parameters(node["parameters"], decode=True)
    metadata = {"name": "diagnostic", "kind": "diagnostic_fields", "operation": entry}
    if entry == "mixed":
        x, y, groups = arrays["X"], arrays["Y"].ravel(), arrays["group_matrix"]
        result, ms = elapsed(live_mixed_effects_reference, x, y, groups, params["reml"])
        versions = result.pop("versions")
        metadata["convergence"] = convergence(x, y, groups, params["reml"], result)
        identity = "r-lme4-lmer"
    else:
        risk, ms = elapsed(
            cox_stock,
            arrays["X"],
            arrays["Y"],
            arrays["evaluate_X"],
            params["n_components"],
        )
        result = {"linear_risk": risk.ravel()}
        versions = {"survival": r_version("survival"), "pls": r_version("pls")}
        identity = "r-survival-coxph-breslow-pls-oscorespls-fit"
        metadata["field_sample_ids"] = {"linear_risk": data["evaluate"]["sample_ids"]}
    metadata["fields"] = {
        name: diagnostic.tensor(value) for name, value in result.items()
    }
    return metadata, ms, reference_by_id(method, identity), versions


def archived_identical_lof(method, scenario, data, builds, baseline, selected):
    from sklearn.neighbors import LocalOutlierFactor

    from benchmarks.cross_binding.run_diagnostic_qualification import (
        decode_tensor,
        tensor,
    )
    from benchmarks.cross_binding.spectral_estimator_probe import probe_transform

    x = decode_tensor(data["fit"]["x"])
    stock, stock_ms = elapsed(LocalOutlierFactor(n_neighbors=len(x) - 1).fit, x)
    metadata = {"name": "diagnostic", "kind": "diagnostic_fields", "operation": method}
    reference = declared_run(
        method,
        "reference",
        "sklearn.neighbors.LocalOutlierFactor",
        None,
        {**metadata, "fields": {"lof": tensor(-stock.negative_outlier_factor_)}},
        stock_ms,
        {"scikit-learn": version("scikit-learn")},
    )
    runs, gaps = [reference], []
    for profile in selected:
        build = builds[profile]
        try:
            values, ms = probe_transform(
                build["probe"],
                build["library_path"],
                build["metadata"]["library_revision"],
                build["metadata"]["library_version"],
                method,
                {},
                x,
                x,
                None,
                None,
                False,
                env=build["env"],
                threads=build["metadata"]["effective_threads"],
            )
            values = np.asarray(values).ravel()
            if len(values) != 2 * len(x) + 1:
                raise ValueError(
                    f"Unexpected LOF output layout with {len(values)} values"
                )
            runs.append(
                native_run(
                    {**metadata, "fields": {"lof": tensor(values[len(x) : -1])}},
                    ms,
                    profile,
                    baseline,
                    row_status=values[: len(x)].astype(int).tolist(),
                    effective_neighbors=int(values[-1]),
                )
            )
        except ERRORS as error:
            gaps.append(problem(method, scenario, error, profile=profile))
    return runs, gaps


def native_archived_transfer_metrics(data, recipe, build, scenario, schema):
    from benchmarks.cross_binding import run_diagnostic_qualification as diagnostic
    from benchmarks.cross_binding.run_standalone_originals import mat, run_role_request

    [node] = recipe["pipeline"]
    roles = diagnostic.primary_roles(node["entry"], node["label"])
    source_role = next(role for role, (name, _) in roles.items() if name == "X")
    x = diagnostic.decode_tensor(data[source_role]["x"])
    target = diagnostic.decode_tensor(data["auxiliary"]["target_domain"])
    runner = {**build_runner(build), "env": build["env"]}
    result, duration = elapsed(
        run_role_request,
        runner,
        {
            "id": scenario,
            "op": "procedure",
            "method_id": "utilities.transfer_metrics",
            "params": diagnostic.archive_parameters(node["parameters"], decode=True),
            "inputs": {"X": mat(x), "X_target": mat(target)},
        },
    )
    values = result["result"]
    observed = {}
    for name in schema["fields"]:
        field = values[name]
        if field["kind"] != "scalar":
            raise ValueError(f"Transfer metric {name} has result type {field['kind']}")
        observed[name] = diagnostic.tensor(float(field["value"]))
    return {**schema, "fields": observed}, duration


def typed_case(root, scope, builds, baseline, selected):
    from capture_host_inputs import measured, plan

    from benchmarks.cross_binding import r_typed_reference
    from benchmarks.cross_binding import run_anchored_partition_fixtures as anch
    from benchmarks.cross_binding.pipeline_qualification import diagnostic_fields

    method, scenario, operation = scope["method"], scope["scenario"], scope["operation"]
    data, recipes = anch.operands(scope, root)
    if method == "diagnostics.local_density" and "identical-unavailable" in scenario:
        runs, gaps = archived_identical_lof(
            method, scenario, data, builds, baseline, selected
        )
        return runs, gaps, None
    if method == "utilities.transfer_metrics" and "reverse-features" in scenario:
        # The archive pairs each row with its column-reversed copy. The current
        # interface makes the old implicit pairing explicit.
        for recipe in recipes.values():
            recipe["pipeline"][0]["parameters"].setdefault("paired", True)
    direct = anch.DIRECT[operation]
    runs, gaps = [], []
    outputs = {}
    captures = []
    for arm, recipe in recipes.items():
        node = recipe["pipeline"][-1 if operation == "classification" else 0]
        label = (
            node["implementation"] if operation == "diagnostics" else node["operator"]
        )
        language = "R" if "::" in label else recipe["language"]
        try:
            package_version = None
            reference_identity = None
            reference_options = None
            if arm == "reference" and method in {
                "model_selection.mixed_effects",
                "models.heads.pls_cox",
            }:
                observed, ms, declared, versions = live_archived_diagnostic(
                    method, data, node
                )
                label, language = declared["implementation"], declared["language"]
                package_version = declared.get("version")
                if package_version and package_version not in versions.values():
                    raise ValueError(
                        f"{method}: unexpected stock package versions {versions}"
                    )
                reference_options = {"package_versions": versions}
            elif arm == "reference" and method == "model_selection.fanova":
                observed, ms, reference_identity = fanova_reference(data, node)
                package_version = observed["reference_versions"]["fanova"]
            elif arm == "reference" and operation != "diagnostics":
                with TemporaryDirectory(prefix="r-typed-") as directory:
                    directory = Path(directory)
                    job = r_typed_reference.plan(scenario, data, recipe, directory)
                    if job:
                        if (
                            method == "splitters.split_splitter"
                            and job["options"]["package"] == "twinning"
                        ):
                            rows = len(job["fit_ids"])
                            count = int(np.ceil(node["params"]["test_size"] * rows))
                            ratio = (rows + count - 1) // count
                            if (rows + ratio - 1) // ratio == count:
                                job["options"]["ratio"] = ratio
                            else:
                                label = "twinning::twin (integer ratio control)"
                            reference_options = {
                                "native_test_count": count,
                                **job["options"],
                            }
                        request = directory / "request.json"
                        response = directory / "response.json"
                        write(request, [job])
                        subprocess.run(
                            [
                                os.environ["N4M_RSCRIPT"],
                                "--vanilla",
                                r_typed_reference.DRIVER,
                                "cli",
                                request,
                                response,
                            ],
                            check=True,
                        )
                        [record] = read(response)
                        if record.get("error"):
                            raise ValueError(record["error"])
                        identity_key = (
                            "fit_ids" if operation == "folds" else "query_ids"
                        )
                        if record["sample_ids"] != job[identity_key]:
                            raise ValueError(
                                "The R reference changed sample identities"
                            )
                        observed = r_typed_output(operation, data, recipe, record)
                        ms = record["elapsed_ms"]
                        packages = record["runtime"]["packages"]
                        package_version = packages.get(job["options"].get("package"))
                    else:
                        observed, ms = elapsed(direct, data, recipe)
            elif operation == "diagnostics" and arm == "methods":
                observed, ms, captures = measured(method, lambda: direct(data, recipe))
            else:
                observed, ms = elapsed(direct, data, recipe)
            outputs[arm] = observed
            role = "binding" if arm == "methods" else "reference"
            if role == "reference" and isinstance(observed, dict):
                versions = observed.get("reference_versions", {})
                package_version = versions.get("lme4", package_version)
                if label == "SHAP ExactExplainer on the empirical background":
                    package_version = version("shap")
            runs.append(
                tag_reference(
                    method,
                    observation(
                        f"cli-{arm}",
                        role,
                        label,
                        language,
                        observed,
                        ms,
                        version=package_version,
                        **(
                            {"reference_options": reference_options}
                            if reference_options
                            else {}
                        ),
                        **(
                            {"reference_identity": reference_identity}
                            if reference_identity
                            else {}
                        ),
                    ),
                )
            )
        except ERRORS as error:
            gaps.append(problem(method, scenario, error, arm=arm))
    for profile in selected:
        try:
            build = builds[profile]
            probe = build["probe"] if operation in {"retention", "selection"} else None
            config = build_runner(build, probe)
            recipe = recipes["methods"]
            if operation == "diagnostics":
                schema = outputs.get("methods") or outputs.get("reference")
                if schema is None:
                    raise ValueError(
                        "Neither operand supplies the required diagnostic field schema"
                    )
                if method == "utilities.transfer_metrics":
                    observed, ms = native_archived_transfer_metrics(
                        data, recipe, build, scenario, schema
                    )
                    runs.append(native_run(observed, ms, profile, baseline))
                    continue
                recipe = anch.native_diagnostic_configuration(
                    recipe, build, config, schema
                )
            if (
                operation in {"folds", "classification"}
                or config.get("route") == "role_runner"
            ):
                config.update(operator_trials=1, operator_measurements=[])
            env = build["env"]
            keys = (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "CUDA_VISIBLE_DEVICES",
            )
            with patch.dict(os.environ, {key: env[key] for key in keys if key in env}):
                with anch.native_clock() as clocks:
                    observed, ms = elapsed(direct, data, recipe, native_runner=config)
            clock = anch.in_process(clocks, config.get("operator_measurements", []))
            runs.append(
                native_run(observed, ms if clock is None else clock, profile, baseline)
            )
        except ERRORS as error:
            gaps.append(problem(method, scenario, error, profile=profile))
    host_replay = None
    if captures and "methods" in outputs:
        observed = diagnostic_fields(outputs["methods"])
        host_replay = plan(captures, observed, observed)
    return runs, gaps, host_replay


def r_typed_output(operation, data, recipe, record):
    values, sample_ids = record["values"], record["sample_ids"]
    if operation == "folds":
        return [
            {
                "name": "fold-0",
                "input_partition": "fit",
                "sample_ids": sample_ids,
                "values": values,
            }
        ]
    if operation == "selection":
        return {"name": "selected-spectra", "sample_ids": sample_ids, **values}
    from benchmarks.cross_binding.run_reference_typed_fixtures import class_output

    field = recipe["pipeline"][-1]["observation"]
    probabilities = np.asarray(values)
    return class_output(data, field, probabilities, np.argmax(probabilities, axis=1))


def fanova_reference(data, node):
    from benchmarks.cross_binding import run_diagnostic_qualification as diagnostic
    from benchmarks.cross_binding import stock_fanova

    if node["implementation"] != stock_fanova.LABEL:
        raise ValueError("The fixture does not name the stock fANOVA callable")
    inputs = dict(data["auxiliary"])
    for role, (x_name, y_name) in diagnostic.primary_roles(
        "fanova", node["label"]
    ).items():
        inputs[x_name] = data[role]["x"]
        if y_name:
            inputs[y_name] = data[role]["y"]
    result = json.loads(
        subprocess.check_output(
            [
                os.environ["CAMPAIGN_FANOVA_PYTHON"],
                Path(__file__).with_name("fanova_stock.py"),
            ],
            input=json.dumps(
                {
                    "inputs": inputs,
                    "parameters": diagnostic.archive_parameters(
                        node["parameters"], decode=True
                    ),
                }
            ),
            text=True,
        )
    )
    output = {
        "name": "diagnostic",
        "kind": "diagnostic_fields",
        "operation": "fanova",
        "fields": {
            name: diagnostic.tensor(
                np.asarray(
                    values,
                    dtype=(
                        np.int64 if name in diagnostic.INTEGER_FIELDS else np.float64
                    ),
                )
            )
            for name, values in result["fields"].items()
        },
        "controls": result["controls"],
        "reference_versions": result["versions"],
    }
    return output, result["elapsed_ms"], result["reference_identity"]


def typed_edges(method, operation, runs):
    from benchmarks.cross_binding import pipeline_qualification as q

    anchor = next((run for run in runs if run["role"] == "native"), None)
    if anchor is None:
        return []
    result = []
    for arm in runs:
        if arm is anchor:
            continue
        external = arm["role"] == "reference"
        left, right = (anchor, arm) if external else (arm, anchor)
        a, b = left["output"], right["output"]
        try:
            match operation:
                case "folds" | "retention" | "selection":
                    comparator = {
                        "folds": q.compare_fold_outputs,
                        "retention": q.compare_retention,
                        "selection": q.compare_selection,
                    }[operation]
                    compared = comparator(a, b)
                    for name in ("membership_differences", "order_differences"):
                        if name in compared:
                            metric = (
                                "Selected column differences"
                                if operation == "selection"
                                else name.replace("_", " ")
                            )
                            status = "pass" if compared[name] == 0 else "fail"
                            if (
                                operation == "folds"
                                and external
                                and name == "order_differences"
                            ):
                                status = "measured"
                            result.append(
                                {
                                    "mode": "cli",
                                    "left": left["id"],
                                    "right": right["id"],
                                    "metric": metric,
                                    "delta": compared[name],
                                    "atol": 0,
                                    "status": status,
                                    "timing_paired": False,
                                }
                            )
                    if operation == "selection" and compared["passed"]:
                        result.append(
                            edge(method, left, right, "Selected values absolute error")
                        )
                case "diagnostics":
                    if method == "models.heads.pls_cox":
                        if a.get("field_sample_ids") != b.get("field_sample_ids"):
                            raise ValueError(
                                "The survival risk outputs address different sample IDs"
                            )
                        result.extend(field_edges(method, left, right))
                        continue
                    if not external and method == "diagnostics.explain.model_agnostic":
                        result.extend(field_edges(method, left, right))
                        continue
                    for field in q.compare_diagnostic_outputs(a, b):
                        if (
                            method == "diagnostics.regression_metrics"
                            and field["field"] in {"rpd", "rpiq"}
                            and zero_rmse(a)
                            and zero_rmse(b)
                        ):
                            name = field["field"]
                            result.append(
                                nonfinite_edge(
                                    left,
                                    right,
                                    name,
                                    a["fields"][name]["values"],
                                    b["fields"][name]["values"],
                                )
                            )
                            continue
                        result.append(
                            {
                                "mode": "cli",
                                "left": left["id"],
                                "right": right["id"],
                                "metric": f"{field['field']} · {field['metric']}",
                                "atol": field.get("atol"),
                                "delta": field.get(
                                    "measured_difference",
                                    field.get("max_absolute_error"),
                                ),
                                "status": "pass"
                                if field["status"] == "pass"
                                else "fail",
                                "timing_paired": False,
                            }
                        )
                case "classification":
                    compared = q.classification_check(
                        {"outputs": a}, {"outputs": b}, 1e-10, left["id"], right["id"]
                    )
                    for field in compared["fields"]:
                        metric = (
                            "Different class labels"
                            if "different_labels" in field
                            else f"{field['field']} absolute error"
                        )
                        result.append(
                            {
                                "mode": "cli",
                                "left": left["id"],
                                "right": right["id"],
                                "metric": metric,
                                "atol": field.get("atol", 0),
                                "delta": field.get(
                                    "different_labels",
                                    field.get("maximum_absolute_difference"),
                                ),
                                "status": "pass" if field["passed"] else "fail",
                                "timing_paired": False,
                            }
                        )
        except (ValueError, KeyError, TypeError) as error:
            result.append(
                {
                    "mode": "cli",
                    "left": left["id"],
                    "right": right["id"],
                    "metric": "Output contract",
                    "atol": 0,
                    "delta": None,
                    "status": "fail",
                    "validation": {"rule": "output-contract", "reason": str(error)},
                    "timing_paired": False,
                }
            )
    return result


def zero_rmse(output):
    return output["fields"]["rmse"]["values"] == [0.0]


def nonfinite_edge(left, right, name, actual, expected):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if a.shape != b.shape or not a.size:
        raise ValueError(f"{name}: incompatible shapes for an undefined output")
    same = (
        (np.isnan(a) & np.isnan(b))
        | (np.isposinf(a) & np.isposinf(b))
        | (np.isneginf(a) & np.isneginf(b))
    )
    invalid = np.count_nonzero(~same)
    return {
        "mode": "cli",
        "left": left["id"],
        "right": right["id"],
        "metric": f"Nonfinite output mismatches · {name}",
        "delta": int(invalid),
        "atol": 0,
        "status": "fail" if invalid else "pass",
        "timing_paired": False,
    }


def specialized_archive(args, builds):
    rows, gaps = {}, []
    for profile, build in builds.items():
        with TemporaryDirectory(prefix="domain-") as path:
            destination = Path(path) / "rows.json"
            fixture_args = [
                arg
                for root in fixture_roots(args.archive, args.operation)
                for arg in ("--fixtures", root)
            ]
            process = subprocess.run(
                module(
                    "run_anchored_domain_fixtures",
                    *fixture_args,
                    "--build",
                    ROOT / "build",
                    "--revision",
                    args.revision,
                    "--out",
                    destination,
                    "--profile",
                    profile,
                    "--mode",
                    "cli",
                    *(
                        ["--device", os.environ["CUDA_VISIBLE_DEVICES"]]
                        if profile == "cuda-on"
                        else []
                    ),
                ),
                env={
                    **build["env"],
                    **{
                        key: val
                        for key, val in runtime(profile).items()
                        if key.startswith("N4M_LIB")
                    },
                },
                check=False,
            )
            if process.returncode:
                gaps.append(
                    {
                        "profile": profile,
                        "reason": f"Domain runner exit {process.returncode}",
                    }
                )
                continue
            for row in read(destination):
                key = row["method"], row["scenario"], row["fixture_sha256"]
                item = rows.setdefault(key, ([], []))
                for run in row["runs"]:
                    tag_reference(row["method"], run)
                    item[0].append(run)
                item[1].extend(row["gaps"])
    return document(
        [case(*key, args.revision, *data) for key, data in rows.items()], gaps
    )


def stack_case(root, scope, builds, baseline, selected):
    from sklearn.model_selection import KFold

    from benchmarks.cross_binding.run_stack_sdk_qualification import METHODS, measure
    from benchmarks.cross_binding.standalone_prediction_evidence import _ridge_stack

    method, scenario = scope["method"], scope["scenario"]
    if method != "aom_pop.linear_ridge_stack":
        raise ValueError(
            "This composed stack has no standalone portable C++ role runner"
        )
    routes = {route["route"]: route for route in scope["routes"]}
    data = read_record(root, routes["methods"]["dataset"])
    recipe = read_record(root, routes["methods"]["recipe"])
    step = recipe["pipeline"][-1]
    train, query = data["fit"], data["evaluate"]
    x, test = (
        np.asarray(block["x"], dtype=np.float32).astype(np.float64)
        for block in (train, query)
    )
    y = np.asarray(train["y"], dtype=np.float64).ravel()
    out, gaps = [], []

    def direct(worker):
        oof = np.empty((len(x), 1))
        for tr, va in KFold(**recipe["pipeline"][0]["params"]).split(x):
            oof[va] = np.asarray(
                _ridge_stack(step["params"], x[tr], y[tr], x[va], worker)
            ).reshape(-1, 1)
        prediction = np.asarray(
            _ridge_stack(step["params"], x, y, test, worker)
        ).reshape(-1, 1)
        return [
            {
                "name": name,
                "values": values.tolist(),
                "sample_ids": ids,
                "dtype": "float64",
                "response_ids": data["response_names"],
            }
            for name, values, ids in (
                ("oof_prediction", oof, train["sample_ids"]),
                ("heldout_prediction", prediction, query["sample_ids"]),
            )
        ]

    for profile in selected:
        try:
            values, ms = elapsed(direct, build_runner(builds[profile]))
            out.append(native_run(values, ms, profile, baseline))
        except ERRORS as error:
            gaps.append(problem(method, scenario, error, profile=profile))
    binding = deepcopy(recipe)
    binding["pipeline"][-1]["qualification_route"] = "standalone"
    report = measure(data, binding, METHODS[method])
    out.append(
        observation(
            "cli-python-stack",
            "binding",
            step["operator"],
            "Python",
            report["outputs"],
            report["measurement"]["elapsed_ms"],
        )
    )
    return out, gaps


def archive(args):
    from benchmarks.cross_binding.run_anchored_spectral_fixtures import PROFILES

    builds, build_gaps = {}, []
    for profile in args.profile:
        try:
            builds.update(config([profile], args.revision))
        except ERRORS as error:
            build_gaps.append(problem(None, args.operation, error, profile=profile))
    args.profile = list(builds)
    if "dev-release" not in builds:
        return document(gaps=build_gaps)
    if args.operation in {"domain", "mixture"}:
        result = specialized_archive(
            args, {p: b for p, b in builds.items() if p in PROFILES}
        )
        result["gaps"].extend(build_gaps)
        return result
    rows, gaps = [], list(build_gaps)
    scopes = archived_scopes(args.archive, args.operation)
    if getattr(args, "timing_cases", None):
        scopes = (item for item in scopes if item[2][:2] in args.timing_cases)
    if args.operation == "prediction":
        # Each worker owns its native calls, package processes, and temporary
        # operands. The manifest order is retained in the assembled receipt.
        with ProcessPoolExecutor(
            max_workers=int(os.environ["CAMPAIGN_JOBS"]),
            mp_context=multiprocessing.get_context("spawn"),
        ) as workers:
            results = workers.map(
                collect_archived_case,
                ((item, args.revision, args.operation, builds) for item in scopes),
            )
            for row, gap in results:
                (gaps if gap else rows).append(gap or row)
    else:
        for item in scopes:
            row, gap = collect_archived_case(
                (item, args.revision, args.operation, builds)
            )
            (gaps if gap else rows).append(gap or row)
    return document(rows, gaps)


def archived_request_refusal(root, scope, operation, builds, baseline, selected):
    """Measure the exact archived recipe at the current native parameter boundary."""
    from n4m._types import Status

    from benchmarks.cross_binding.method_operations import role_method
    from benchmarks.cross_binding.run_archived_selection_hosts import native_manifest
    from benchmarks.cross_binding.run_standalone_originals import mat, run_role_request

    method, scenario = scope["method"], scope["scenario"]
    if operation != "selection" and method != "models.regularized.continuum_regression":
        return None
    route = next(item for item in scope["routes"] if item["route"] == "methods")
    recipe = read_record(root, route["recipe"])
    node = recipe["pipeline"][-1 if operation == "prediction" else 0]
    role = role_method(method, node) if operation == "selection" else method
    manifest = native_manifest(builds[baseline]["library_path"])
    if role not in manifest:
        return None
    definitions = {
        parameter["name"]: parameter for parameter in manifest[role]["params"]
    }
    parameters = node["params"]
    unknown = sorted(parameters.keys() - definitions.keys())
    inactive = []
    for name in sorted(parameters.keys() & definitions.keys()):
        condition = definitions[name].get("active_when")
        if condition:
            owner = condition["parameter"]
            if (
                parameters.get(owner, definitions[owner]["default"])
                not in condition["values"]
            ):
                inactive.append(name)
    if not (unknown or inactive):
        return None
    # Unmatched native parameters are refused by the current public ABI. Keep
    # the exact request and refusal distinct from successful method execution.
    data = read_record(root, route["dataset"])["fit"]
    request = {
        "id": scenario,
        "op": "fit",
        "method_id": role,
        "params": node["params"],
        "inputs": {"X": mat(np.asarray(data["x"])), "Y": mat(np.asarray(data["y"]))},
        "roles": ["predict"] if operation == "prediction" else ["selection"],
    }
    runs = []
    for profile in selected:
        runner = build_runner(builds[profile])
        runner["env"] = builds[profile]["env"]
        result, ms = elapsed(
            run_role_request,
            runner,
            request,
            expected_refusal=Status.ERR_INVALID_ARGUMENT,
        )
        runs.append(
            native_run(
                fields({"abi_status": result["status"]}),
                ms,
                profile,
                baseline,
                outcome="expected-refusal",
                transport="Portable native C++ role runner",
            )
        )
    return runs, {
        "outcome": "expected-refusal",
        "abi_status": Status.ERR_INVALID_ARGUMENT,
        "confirmed_profiles": selected,
        "unknown_parameters": unknown,
        "inactive_parameters": inactive,
        "recipe_sha256": route["recipe"]["sha256"],
        "original_parameters": node["params"],
        "reason": "The archived recipe supplies parameters outside the current profile contract.",
    }


def collect_archived_case(request):
    (root, scope, key), revision, operation, builds = request
    method, scenario, _ = key
    baseline, selected = selected_presets(method, builds)
    selected = [profile for profile in selected if profile in builds]
    try:
        rejection = archived_request_refusal(
            root, scope, operation, builds, baseline, selected
        )
        if rejection:
            runs, contract = rejection
            row = case(*key, revision, runs, archived_parameter_contract=contract)
            row["comparisons"] = []
            return row, None
        host_replay = None
        if operation == "spectra":
            runs, refused = spectral_case(root, scope, builds, baseline, selected)
        elif operation == "prediction":
            runs, refused = prediction_case(root, scope, builds, baseline, selected)
        elif operation == "stack":
            runs, refused = stack_case(root, scope, builds, baseline, selected)
        else:
            runs, refused, host_replay = typed_case(
                root, scope, builds, baseline, selected
            )
        dataset = next(
            route["dataset"] for route in scope["routes"] if route["route"] == "methods"
        )
        fit = read_record(root, dataset).get("fit", {})
        operand = fit.get("x") if isinstance(fit, dict) else None
        if isinstance(operand, dict):
            operand = np.asarray(operand["values"]).reshape(operand["shape"])
        row = case(
            *key,
            revision,
            runs,
            refused,
            fit=operand,
            comparisons=(
                None
                if operation in {"spectra", "prediction", "stack"}
                else typed_edges(method, operation, runs)
            ),
        )
        if host_replay:
            row["host_replay"] = host_replay
        return row, None
    except ERRORS as error:
        return None, problem(method, scenario, error, inputs=str(root))


def reference_by_id(method, identifier):
    model = reference_model.declaration(method)
    return next(
        (
            spec
            for spec in (
                model["primary"],
                *model.get("additional_primaries", ()),
                *model["secondaries"],
            )
            if spec and spec["id"] == identifier
        ),
        None,
    )


def captured_fit(events):
    from benchmarks.cross_binding.run_standalone_originals import matrix_of

    for event in events:
        if (inputs := event.get("inputs")) and inputs.get("X"):
            return matrix_of(inputs["X"])
    return None


def compat_models(args):
    from capture_host_inputs import measured, plan

    from benchmarks.cross_binding.model_references import kneen_pascal
    from benchmarks.cross_binding.model_references.run import all_cases

    rows, gaps, controls = [], [], []
    split_methods = {
        "compat-models-imgaug": "augmentation.random.random_x_op",
        "compat-models-dipls": "models.transfer.di_pls",
        "compat-models-onpls": "models.multiblock.on_pls",
    }
    only = {split_methods[args.label]} if args.label in split_methods else set()
    from benchmarks.cross_binding.model_references import partial_outputs

    partial_lane = args.label == "partial-outputs"
    for spec in partial_outputs.cases() if partial_lane else all_cases(only):
        if not only and spec.method in split_methods.values():
            continue
        declared = reference_by_id(spec.method, spec.reference_id)
        if declared is None:
            controls.append(
                {
                    "case": spec.id,
                    "implementation": spec.implementation,
                    "reason": "The adapter has no current reference declaration",
                }
            )
            continue
        method, scenario = spec.method, f"compat-{spec.reference_id}-{spec.scenario}"
        if (
            getattr(args, "timing_cases", None)
            and (method, scenario) not in args.timing_cases
        ):
            continue
        try:
            expected, ref_ms = elapsed(spec.reference)
            observed, native_ms, captures = measured(method, spec.native)
            domain_note = expected.get("domain_note") or spec.domain_note
            versions = expected.get("versions", {})
            expected = expected.get("outputs", expected)
            ref, actual = {}, {}
            for ref_key, actual_key in spec.compare_keys.items():
                values = np.asarray(expected[ref_key])
                candidate = np.asarray(observed[actual_key])
                if (
                    candidate.shape != values.shape
                    and candidate.size == values.size
                    and any(
                        len(shape) == 1 for shape in (candidate.shape, values.shape)
                    )
                ):
                    candidate = candidate.reshape(values.shape)
                ref[ref_key] = values
                actual[ref_key] = (
                    sign_align(values, candidate)
                    if ref_key in spec.aligned
                    else candidate
                )
            # The Case binds the package callback to its declared reference ID.
            # Its descriptive label and exact parameter mapping are kept in the receipt.
            label, language = declared["implementation"], declared["language"]
            if (
                spec.reference_id.startswith("pascal-")
                and versions.get("fpc") != "3.2.2"
            ):
                raise ValueError(f"Expected Free Pascal 3.2.2, got {versions}")
            ref_run = declared_run(
                method, "reference", label, language, fields(ref), ref_ms, versions
            )
            if spec.reference_id.startswith("pascal-"):
                ref_run.update(version="1996")
                tag_reference(method, ref_run)
            if ref_run["reference_id"] != spec.reference_id:
                raise ValueError(
                    f"{spec.implementation}: recorded reference version {versions} differs from its declaration"
                )
            digest = hashlib_record(
                {"adapter_case": spec.id, "parameters": spec.parameters}
            )
            fit = captured_fit(captures)
            identity_kind = "versioned adapter case and parameter record"
            if partial_lane:
                from inspect import signature

                arrays = [
                    p.default
                    for p in signature(spec.native).parameters.values()
                    if isinstance(p.default, np.ndarray)
                ]
                if arrays:
                    fit = arrays[0]
                    digest = fixture(*arrays)
                    identity_kind = "ordered adapter arrays"
            row = case(
                method,
                scenario,
                digest,
                args.revision,
                [
                    native_run(
                        fields(actual),
                        native_ms,
                        transport="Python ctypes over the C ABI",
                    ),
                    ref_run,
                ],
                fit=fit,
                parameters=spec.parameters,
                fixture_identity_kind=identity_kind,
                reference_callable_observed=spec.implementation,
                reference_parameter_mapping=spec.mapping,
            )
            if (
                partial_lane
                and spec.scenario.startswith("reflectance")
                and method
                in {"diagnostics.correlation_test", "utilities.finite_column_quantiles"}
            ):
                from benchmarks.cross_binding import fixture_domain

                full = partial_outputs.reflectance(40, 120)[0]
                if fixture_domain.classify(full) == fixture_domain.NIRS:
                    row.update(
                        fixture_domain=fixture_domain.classify(derived=True),
                        derived_from={"fixture_sha256": fixture(full)},
                    )
            if host_plan := plan(
                captures,
                {key: observed[value] for key, value in spec.compare_keys.items()},
                actual,
            ):
                row["host_replay"] = host_plan
            if (
                spec.reference_id
                == "python-sklearn-adjusted-rand-trivial-default-control"
            ):
                row["comparisons"] = [
                    nonfinite_edge(
                        ref_run, row["runs"]["cli"][0], "ari", ref["ari"], actual["ari"]
                    )
                ]
            if spec.role == "probe":
                for comparison in row["comparisons"]:
                    comparison.update(status="measured", reason=spec.domain_note)
            if domain_note:
                for comparison in row["comparisons"]:
                    comparison["reason"] = domain_note
            if (
                method == "preprocessing.scatter.snv"
                and spec.parameters.get("zero_spread") == "nan"
                and spec.scenario.endswith("-constant")
            ):
                anchor = row["runs"]["cli"][0]
                left, right = (
                    (anchor, ref_run)
                    if ref_run["reference_role"] == reference_model.PRIMARY
                    else (ref_run, anchor)
                )
                row["comparisons"] = [
                    nonfinite_edge(
                        left, right, "spectra", actual["spectra"], ref["spectra"]
                    )
                ]
            rows.append(row)
        except ERRORS as error:
            gaps.append(
                problem(method, scenario, error, reference_id=spec.reference_id)
            )
    if not only and not partial_lane:
        method = "preprocessing.baselines.rolling_ball"
        scenario = "printed-pascal-1024-channel-counts"
        reference_id = "pascal-kneen-annegarn-fitback"
        try:
            x = kneen_pascal.spectrum()
            measured, stock_ms = elapsed(
                kneen_pascal.run_pascal, x, corrected=False, clamp_width=False
            )
            spec = next(kneen_pascal.cases())
            _, native_ms = elapsed(spec.native)
            label = next(
                entry["implementation"]
                for entry in reference_model.declaration(method)["secondaries"]
                if entry["id"] == reference_id
            )
            compiler = shlex.split(os.environ.get("N4M_FPC", "fpc"))
            compiler_version = subprocess.check_output(
                [*compiler, "-iV"], text=True
            ).strip()
            if compiler_version != "3.2.2":
                raise ValueError(f"Expected Free Pascal 3.2.2, got {compiler_version}")
            stock = declared_run(
                method,
                "printed-pascal",
                label,
                "Pascal",
                fields({"exit_status": measured.returncode}),
                stock_ms,
                {"fpc": compiler_version},
            )
            stock.update(version="1996")
            tag_reference(method, stock)
            rows.append(
                case(
                    method,
                    scenario,
                    fixture(x),
                    args.revision,
                    [native_run(fields({"exit_status": 0}), native_ms), stock],
                    stock_stderr=measured.stderr,
                )
            )
        except ERRORS as error:
            gaps.append(problem(method, scenario, error, reference_id=reference_id))
    return document(rows, gaps, controls=controls)


def hashlib_record(record):
    import hashlib

    return hashlib.sha256(
        json.dumps(record, sort_keys=True, default=str).encode()
    ).hexdigest()


def s17a(args):
    from reference_routes import s17a_lane

    from benchmarks.cross_binding import s17a_published as source

    rows, gaps = [], []
    for spec in source.cases():
        if s17a_lane(spec) != args.label:
            continue
        method, scenario = (
            spec.method,
            f"s17a-{spec.fixture}-{hashlib_record(spec.implementation)[:10]}",
        )
        try:
            if (
                getattr(args, "timing_cases", None)
                and (method, scenario) not in args.timing_cases
            ):
                continue
            (expected, versions), ref_ms = elapsed(spec.reference)
            observed, native_ms = elapsed(source.native, spec, runner("dev-release"))
            operand = fixture(
                spec.fit,
                spec.query,
                *(
                    value
                    for value in spec.inputs.values()
                    if isinstance(value, np.ndarray)
                ),
            )
            rows.append(
                case(
                    method,
                    scenario,
                    operand,
                    args.revision,
                    [
                        native_run(fields({"values": observed}), native_ms),
                        declared_run(
                            method,
                            "reference",
                            spec.implementation,
                            None,
                            fields({"values": expected}),
                            ref_ms,
                            versions,
                        ),
                    ],
                    fit=spec.fit,
                    parameters=spec.params,
                    native_request=source.native_request(spec),
                )
            )
        except ERRORS as error:
            gaps.append(
                problem(method, scenario, error, implementation=spec.implementation)
            )
    return document(rows, gaps)


def s17b(args):
    from capture_host_inputs import measured, plan

    from benchmarks.cross_binding import qualify_published_diagnostics as source

    rows, gaps = [], []
    released = library("dev-release").resolve()
    for method, label, material, params, profile in source.cases():
        variance = method == "diagnostics.variance_components"
        scenario = label if variance else f"s17b-{label}"
        if method == source.Y_OUTLIER and label.startswith("percentile-"):
            gaps.append(
                {
                    "method": method,
                    "scenario": scenario,
                    "status": "outside-domain",
                    "reason": "The declared reference only covers symmetric percentile tails",
                }
            )
            continue
        spec = source.REFERENCES[method]
        try:
            ref, ref_ms = elapsed(
                source.evaluate,
                method,
                material,
                params,
                rscript=os.environ["N4M_RSCRIPT"],
                include_weighted_energy=method == "diagnostics.energy_distance",
            )
            native, native_ms, captures = measured(
                method,
                lambda: source.native(method, material, params, profile, released),
            )
            if method == source.HDBSCAN:
                source.align_clusters(native, ref)
            if method == "diagnostics.energy_distance":
                from n4m.metrics.diagnostics import energy_distance

                sizes = np.bincount(params["codes"])
                ref["energy"] = (
                    ref.pop("weighted_distances")
                    * np.add.outer(sizes, sizes)
                    / np.multiply.outer(sizes, sizes)
                )
                native["permutation_statistics"] = [
                    energy_distance(
                        material["X"], labels, params["n_groups"], permutations=0
                    ).statistic
                    for labels in source.energy_permutations(params)
                ]
            selected = {key: native[key] for key in ref}
            native_output, reference_output = fields(selected), fields(ref)
            if variance:
                convergence = source.balanced_reml_evidence(
                    material["X"], params["groups"], native, ref
                )
                native_output, reference_output = (
                    {
                        "fields": {data["name"]: data for data in output},
                        "convergence": [band[role] for band in convergence],
                    }
                    for role, output in (
                        ("native", native_output),
                        ("reference", reference_output),
                    )
                )
            actual = native_run(
                native_output, native_ms, transport="C ABI qualification adapter"
            )
            expected = declared_run(
                method,
                "reference",
                spec.implementation,
                spec.language,
                reference_output,
                ref_ms,
                {spec.package: spec.version},
            )
            row = case(
                method,
                scenario,
                fixture(*material.values()),
                args.revision,
                [actual, expected],
                parameters=params,
            )
            if method in {source.REGRESSION_METRICS, source.REGRESSION_SCORES}:
                fields_with_no_score = {
                    name
                    for name, value in ref.items()
                    if np.asarray(value).size
                    and not np.isfinite(np.asarray(value, dtype=float)).any()
                }
                row["comparisons"] = [
                    edge
                    for edge in row["comparisons"]
                    if edge["metric"] not in fields_with_no_score
                ]
                row["comparisons"].extend(
                    nonfinite_edge(actual, expected, name, selected[name], ref[name])
                    for name in sorted(fields_with_no_score)
                )
            if host_plan := plan(captures, native, selected):
                row["host_replay"] = host_plan
            rows.append(row)
        except ERRORS as error:
            gaps.append(
                problem(method, scenario, error, implementation=spec.implementation)
            )
    return document(rows, gaps)


def vsn(args):
    from n4m.roles import VariableSortingNormalization

    from benchmarks.cross_binding import vsn_reference as source

    distribution = "fruitnir" if args.label.endswith("fruitnir") else "mba"
    method = "preprocessing.scatter.vsn"
    declaration = reference_model.declaration(method)["primary"]
    rows, gaps, controls = [], [], []
    for spec in source.CASES:
        scenario = f"vsn-{distribution}-{spec.name}"
        try:
            train, query = spec.matrices()
            expected, reference_ms = elapsed(
                source.octave_reference, spec, distribution
            )

            def fit():
                fitted = VariableSortingNormalization(**spec.native_params()).fit(
                    train, draws=expected.records
                )
                return fitted, fitted.transform(train), fitted.transform(query)

            (model, calibration, heldout), native_ms = elapsed(fit)
            state = model.fit_result_
            for name, block, actual, wanted in (
                ("calibration", train, calibration, expected.calibration),
                ("held_out", query, heldout, expected.held_out),
            ):
                nat = native_run(
                    {
                        "values": actual.tolist(),
                        "dtype": "float64",
                        "effective_weights": np.asarray(
                            state["effective_weights"]
                        ).tolist(),
                    },
                    native_ms,
                    transport="Python ctypes with recorded draws",
                )
                nat["conditioning_inputs"] = {
                    "n_parameters": int(state["n_parameters"]),
                    "input_max_abs": float(np.max(np.abs(block))),
                }
                ref = declared_run(
                    method,
                    "reference",
                    declaration["implementation"],
                    declaration["language"],
                    {"values": wanted.tolist(), "dtype": "float64"},
                    reference_ms,
                    {
                        "declared_callable": declaration["version"],
                        "archive_revision": source.ARCHIVES[distribution][1],
                        "vsn_source_sha256": source.SOURCE_HASH,
                    },
                )
                row = case(
                    method,
                    f"{scenario}-{name}",
                    fixture(train, block),
                    args.revision,
                    [nat, ref],
                    fit=train,
                    draws=expected.records,
                )
                rows.append(row)
            controls.append(
                {
                    "scenario": scenario,
                    "raw_weights": source.errors(
                        state["raw_weights"], expected.raw_weights
                    ),
                    "effective_weights": source.errors(
                        state["effective_weights"], expected.effective_weights
                    ),
                    "tolerance": source.errors(
                        np.array([state["tolerance"]]), np.array([expected.tolerance])
                    ),
                    "resolved_parameters": [
                        int(state["n_parameters"]),
                        expected.parameters,
                    ],
                }
            )
        except ERRORS as error:
            gaps.append(problem(method, scenario, error))
    if "--secondary" in args.extra:
        try:
            spec = source.CASES[1]
            run = source.nirapi_comparison(spec, include_operands=True)
            operands = run.pop("operands")
            clocks = run.pop("elapsed_ms")
            draws = run.pop("draws")
            train, query = spec.matrices()
            rows.append(
                case(
                    method,
                    "vsn-nirapi-affine-secondary",
                    fixture(train, query),
                    args.revision,
                    [
                        native_run(fields(operands["native"]), clocks["native"]),
                        declared_run(
                            method,
                            "reference",
                            "nirapi.preprocessing.VSN",
                            "Python",
                            fields(operands["reference"]),
                            clocks["reference"],
                            {"nirapi": run["version"]},
                        ),
                    ],
                    draw_records=draws,
                )
            )
            controls.append({"nirapi": run})
        except ERRORS as error:
            gaps.append(problem(method, "nirapi-affine-secondary", error))
    return document(rows, gaps, controls=controls)


def special(args):
    if args.label == "composed":
        from composed import measure as composed_measure

        return composed_measure(args)
    from current_references import (
        diagnostics,
        measure,
        metric_cases,
        model_cases,
        optional_matlab,
        original_cases,
        recorded_stock,
        stock_cases,
        trejo_cases,
        xoutlier_secondary,
    )

    if args.label in {"current-keras", "current-mixed", "current-diagnostics"}:
        return diagnostics(args)
    if args.label == "original-anchors":
        return original_cases(args)
    if args.label == "current-matlab":
        return optional_matlab(args)
    if args.label == "current-swpa-classification":
        return swpa_classification(args)

    current = {
        "current-stock": stock_cases,
        "current-registry-models": model_cases,
        "current-kernel-trejo": trejo_cases,
        "current-r-metrics": metric_cases,
    }
    if args.label in current:
        receipt = measure(args, current[args.label]())
        if args.label == "current-stock":
            from ecosystem_stock import ecosystem_cases, ecosystem_splitters

            for supplemental in (
                recorded_stock,
                xoutlier_secondary,
                ecosystem_cases,
                ecosystem_splitters,
            ):
                measured = supplemental(args)
                for key in ("cases", "gaps"):
                    receipt[key].extend(measured[key])
        return receipt
    return {
        "partial-outputs": compat_models,
        "compat-models": compat_models,
        "compat-models-imgaug": compat_models,
        "compat-models-dipls": compat_models,
        "compat-models-onpls": compat_models,
        "s17a": s17a,
        "s17a-numpy126": s17a,
        "s17a-mdatools016": s17a,
        "s17b": s17b,
        "vsn-mba": vsn,
        "vsn-fruitnir": vsn,
    }[args.label](args)


def swpa_classification(args, operands=None):
    """Measure the libPLS classification secondary on its declared domain."""
    method = "selection.swpa_pls"
    scenario = "libpls-classification"
    stock = ROOT / "bindings/octave/libPLS_1.95"
    shims = ROOT / "benchmarks/cross_binding/selector_references/octave"
    wrapper = Path(__file__).with_name("run_swpa_classification.m")
    rng = np.random.default_rng(5155)
    x = rng.normal(size=(64, 6))
    y = (2 * x[:, 1] - x[:, 4] > 0).astype(int) + 1
    if operands is not None:
        x, y = operands
    try:
        with TemporaryDirectory(prefix="swpa-classification-") as work:
            inputs = Path(work) / "inputs.json"
            outputs = Path(work) / "outputs.json"
            write(inputs, {"X": x.tolist(), "y": y.tolist(), "seed": 271})

            def quoted(path):
                return "'" + str(path).replace("'", "''") + "'"

            subprocess.run(
                [
                    os.environ.get("N4M_OCTAVE", str(CONDA / "bin/octave-cli")),
                    "--quiet",
                    "--no-window-system",
                    "--eval",
                    f"run_swpa_classification({', '.join(map(quoted, (inputs, outputs, stock, shims)))})",
                    "--path",
                    str(wrapper.parent),
                ],
                check=True,
                timeout=120,
                cwd=work,
            )
            result = read(outputs)
        if operands is not None:
            return dict(
                records=[
                    (np.asarray(r["value"], dtype=int) - 1).tolist()
                    for r in result["draws"]
                ]
            )
        p_values = np.asarray(result["output"]["p_values"])
        baseline = np.asarray(result["output"]["classification_errors"])
        permuted = np.asarray(result["output"]["permuted_classification_errors"])
        ranks = result["output"]["ordered_ranking"]
        if (
            p_values.shape != (x.shape[1],)
            or baseline.shape != (24,)
            or permuted.shape != (24, x.shape[1])
            or not np.all((0 <= baseline) & (baseline <= 1))
            or not np.all((0 <= permuted) & (permuted <= 1))
            or not np.all((0 <= p_values) & (p_values <= 2))
            or sorted(ranks) != list(range(x.shape[1]))
            or not result["draws"]
        ):
            raise ValueError("Invalid libPLS classification output or draw trace")
        observed = declared_run(
            method,
            "reference-libpls-plslda",
            "libPLS::spa.m",
            "GNU Octave",
            fields(result["output"]),
            result["elapsed_ms"],
            {"libPLS": "1.95", "GNU Octave": result["octave"]},
        )
        from n4m import roles

        draws = []
        expected_sizes = (len(x), x.shape[1], *([len(x) // 4] * x.shape[1]))
        if len(result["draws"]) != 24 * len(expected_sizes):
            raise ValueError(
                "The libPLS outer draw count differs from the declared schedule"
            )
        for index, record in enumerate(result["draws"]):
            values = np.asarray(record["value"], dtype=np.int64) - 1
            if record["kind"] != "randperm" or not np.array_equal(
                np.sort(values), np.arange(expected_sizes[index % len(expected_sizes)])
            ):
                raise ValueError("Unexpected libPLS draw kind or permutation")
            draws.append(values)
        params = dict(n_runs=24, n_components=2, window_size=x.shape[1], ratio=0.75)

        def regression():
            model = roles.method_class(method)(**params).fit(x, y, draws=draws)
            result = model.fit_result_
            p = np.asarray(result["p_values"], dtype=np.float64).ravel()
            return fields(
                {"p_values": p, "ordered_ranking": np.argsort(p, kind="stable")}
            )

        actual, native_ms = elapsed(regression)
        native = native_run(
            actual,
            native_ms,
            transport="Python ctypes over the C ABI with recorded draws",
        )
        observed["timing_scope"] = "Stock spa.m with recorded random draws"
        return document(
            [
                case(
                    method,
                    scenario,
                    fixture(x, y),
                    args.revision,
                    [native, observed],
                    parameters=params,
                    draw_records=result["draws"],
                    control="PLS-LDA classification error on a two-class fixture",
                )
            ]
        )
    except ERRORS as error:
        return document(gaps=[problem(method, scenario, error)])


def checks(args):
    common = ROOT / "benchmarks/cross_binding/tests"
    python = ROOT / "bindings/python/tests"
    tests = {
        "s16-r": [
            common / f"test_{name}_reference.py"
            for name in ("enpls_fs", "swpa_pls", "mc_uve_plsvarsel", "ga_plsvarsel")
        ],
        "s16-auswahl": [
            common / "test_selector_package_profiles.py",
            python / "test_generic_selector.py",
        ],
        "compat-witnesses": [
            common / f"test_{name}.py"
            for name in (
                "kneen_pascal",
                "mdatools_compatibility",
                "mdatools_intervals",
                "mixomics_compatibility",
                "optimizer_compatibility",
                "snv_compatibility",
                "published_references_alignment",
                "published_references_baselines",
                "published_references_conversion",
                "published_references_orthogonalization",
                "published_references_scatter",
                "published_references_splitters",
                "published_references_transfer",
            )
        ],
        "original-witnesses": [
            python / f"test_{name}.py"
            for name in (
                "catalog_analytic_profiles",
                "s17a_analytic_witnesses",
                "s17b_analytic_witnesses",
                "catalog_cluster_statistics",
                "catalog_aom_profiles",
                "s20b_analytic_witnesses",
                "reference_selection_witnesses",
            )
        ],
    }[args.label]
    xml = args.out.with_suffix(".junit")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rsxX", "--junitxml", xml, *tests],
        check=False,
    )
    from xml.etree import ElementTree

    cases = []
    if xml.is_file():
        for report in ElementTree.parse(xml).iter("testcase"):
            status = next(
                (
                    name
                    for name in ("error", "failure", "skipped")
                    if report.find(name) is not None
                ),
                "pass",
            )
            detail = report.find(status)
            cases.append(
                {
                    "test": report.attrib["classname"] + "::" + report.attrib["name"],
                    "status": status,
                    "reason": detail.get("message") if detail is not None else None,
                }
            )
    gaps = [item for item in cases if item["status"] != "pass"]
    if result.returncode or not cases:
        gaps.append({"reason": f"Pytest exit {result.returncode}", "required": True})
    if args.label in {"s16-r", "s16-auswahl"}:
        report = {"s16-r": s16_r, "s16-auswahl": s16_auswahl}[args.label](args)
        report["gaps"].extend(gaps)
        report.update(subprocess_exit=result.returncode, witnesses=cases)
        return report
    return document(gaps=gaps, subprocess_exit=result.returncode, witnesses=cases)


def run_checked(argv, **kwargs):
    print("$ " + shlex.join(list(map(str, argv))), flush=True)
    subprocess.run(argv, check=True, **kwargs)


def stage_bindings(profile, work, wasm_preset):
    preset = ROOT / "build" / profile
    lib = library(profile).resolve()
    env = {
        **runtime(profile),
        "LD_LIBRARY_PATH": f"{lib.parent}:{CONDA / 'lib'}",
        "N4M_INCLUDE_DIR": str(ROOT / "cpp/include"),
        "N4M_LIB_DIR": str(lib.parent),
        "N4M_RUNTIME_RPATH": str(lib.parent),
        "N4M_GENERATED_DIR": str(preset / "generated"),
        "N4M_GENERATED_INCLUDE_DIR": str(preset / "generated"),
    }
    settings = {}
    packages = ROOT / "bindings"
    r_source = work / "r-source"
    shutil.copytree(
        packages / "r/n4m",
        r_source,
        ignore=shutil.ignore_patterns("*.o", "*.so", "vendor"),
    )
    r_lib = work / "r-lib"
    r_lib.mkdir()
    run_checked(
        [
            "flock",
            LOCK,
            CONDA / "bin/R",
            "CMD",
            "INSTALL",
            "--preclean",
            "--no-multiarch",
            "--no-staged-install",
            "-l",
            r_lib,
            r_source,
        ],
        env={**env, "N4M_R_LINK_PREBUILT": "1"},
    )
    settings["r_library"] = f"{r_lib}:{os.environ['R_LIBS']}"
    octave = work / "octave"
    shutil.copytree(
        packages / "matlab", octave, ignore=shutil.ignore_patterns("*.mex", "*.oct")
    )
    octave_cc = str(CONDA / "bin/x86_64-conda-linux-gnu-cc")
    octave_cxx = str(CONDA / "bin/x86_64-conda-linux-gnu-c++")
    run_checked(
        [
            "flock",
            LOCK,
            os.environ["N4M_OCTAVE"],
            "--quiet",
            "--no-init-file",
            "--eval",
            "addpath(pwd); build_mex",
        ],
        cwd=octave,
        env={**env, "CC": octave_cc, "CXX": octave_cxx, "CXXLD": octave_cxx},
    )
    settings["octave_package"] = octave
    for crate, binary in (
        ("direct_spectral_rust", "n4m-rust-direct-spectral"),
        ("splitter_hosts_rust", "n4m-rust-splitter-hosts"),
    ):
        for mode in ("linked", "dynamic"):
            rust = work / f"{crate}-{mode}"
            target = Path(os.environ["TMPDIR"]) / "campaign-cargo" / mode
            shutil.copytree(
                ROOT / "benchmarks/cross_binding/qualification_drivers" / crate,
                rust,
                ignore=shutil.ignore_patterns("target"),
            )
            run_checked(
                [
                    "flock",
                    LOCK,
                    "cargo",
                    "build",
                    "--release",
                    "--offline",
                    "--no-default-features",
                    "--features",
                    f"methods-{mode}",
                    "--config",
                    f'patch.crates-io.n4m.path="{packages / "rust/n4m"}"',
                ],
                cwd=rust,
                env={**env, "CARGO_TARGET_DIR": str(target)},
            )
            kind = "rust" if crate == "direct_spectral_rust" else "fold_rust"
            settings[f"{kind}_{mode}"] = target / "release" / binary
    settings["wasm_package"] = ROOT / "build/emscripten/bindings/js"
    if wasm_preset:
        javascript = work / "npm"
        shutil.copytree(
            packages / "js",
            javascript,
            ignore=shutil.ignore_patterns("node_modules", "dist"),
        )
        if (packages / "js/node_modules/typescript/bin/tsc").is_file():
            shutil.copytree(
                packages / "js/node_modules", javascript / "node_modules", symlinks=True
            )
        else:
            run_checked(
                ["flock", LOCK, "npm", "ci", "--offline", "--ignore-scripts"],
                cwd=javascript,
            )
        run_checked(["flock", LOCK, "npm", "run", "build"], cwd=javascript)
        for name in ("n4m.js", "n4m.wasm"):
            shutil.copyfile(
                ROOT / "build" / wasm_preset / "bindings/js" / name,
                javascript / "dist" / name,
            )
        settings.update(
            wasm_package=javascript / "dist",
            expect_wasm_sha256=sha(javascript / "dist/n4m.wasm"),
        )
    return settings


def bindings(args):
    from n4m import roles

    from benchmarks.cross_binding import campaign_typed_hosts as typed
    from benchmarks.cross_binding import run_matched_direct_spectral_hosts as hosts
    from benchmarks.cross_binding.run_reference_transform_fixtures import matrix

    profile = args.profile
    wasm_preset = {
        "dev-release": "emscripten",
        "analysis-all": "emscripten-analysis",
    }.get(profile)
    patches, gaps, proofs = [], [], []
    entries = {item["method_id"]: item for item in roles.manifest()["methods"]}
    with TemporaryDirectory(prefix=f"bindings-{profile}-") as path:
        work = Path(path)
        settings = stage_bindings(profile, work, wasm_preset)
        settings.update(
            library=library(profile).resolve(),
            revision=args.revision,
            node=NODE,
            octave_home=CONDA,
            timeout=300,
        )
        families = ["r", "octave", "rust-linked", "rust-dynamic"]
        if wasm_preset:
            families.append("js-wasm")
        requests, coordinates, keys, typed_cases = [], {}, {}, {}
        for operation in ("spectra", "prediction"):
            source = args.receipt_root / "raw" / f"archived-{operation}.json"
            if not source.is_file():
                gaps.append(
                    {
                        "reason": f"Missing same-input native receipt {source}",
                        "required": True,
                    }
                )
                continue
            observed = {
                (row["method"], row["scenario"], row["fixture_sha256"]): row
                for row in read(source)["cases"]
            }
            for root, scope, key in archived_scopes(args.archive, operation):
                method, scenario, digest = key
                row = observed.get(key)
                if method not in entries or row is None:
                    continue
                anchors = [
                    arm
                    for arm in row["runs"]["cli"]
                    if arm.get("build") == profile
                    and arm["role"] in {"native", "variant"}
                ]
                if not anchors:
                    continue
                [anchor] = anchors
                try:
                    route = next(
                        route
                        for route in scope["routes"]
                        if route["route"] == "methods"
                    )
                    data = read_record(root, route["dataset"])
                    recipe = read_record(root, route["recipe"])
                    fit, query = data["fit"], data["evaluate"]
                    node = recipe["pipeline"][0 if operation == "spectra" else -1]
                    identifier = hashlib_record(key)[:24]
                    if method in typed.TYPED_METHODS:
                        parameters = dict(anchor.get("fit_parameters", node["params"]))
                        arrays, parameters, options = typed.operands(
                            method, data, parameters
                        )
                        cell = {
                            "method": method,
                            "scenario": {"id": identifier, "parameters": parameters},
                        }
                        request, inputs = hosts.write_array_request(
                            work / "inputs", cell, entries[method], arrays
                        )
                        request.update(options)
                        requests.append(request)
                        keys[identifier] = key
                        coordinates[identifier] = anchor["output"]
                        typed_cases[identifier] = {
                            "evaluate": {k: v for k, v in query.items() if k != "x"},
                            "input_proof": inputs["record"],
                        }
                        continue
                    role = "transformer" if operation == "spectra" else "regressor"
                    if role not in entries[method]["roles"] or not node[
                        "operator"
                    ].startswith("n4m.roles."):
                        raise ValueError(
                            "The archived route requires a dedicated binding driver"
                        )
                    if operation == "prediction" and (
                        recipe.get("fit_influence") or recipe.get("target_domain")
                    ):
                        raise ValueError(
                            "The regression route requires named auxiliary fit inputs"
                        )
                    if operation == "spectra" and (
                        method in hosts.AXIS_RESULTS or len(recipe["pipeline"]) != 2
                    ):
                        raise ValueError(
                            "The generic host output omits required typed coordinates"
                        )
                    arrays = {"X": matrix(fit), "X_eval": matrix(query)}
                    if operation == "prediction":
                        arrays = {
                            name: value.astype(np.float32).astype(np.float64)
                            for name, value in arrays.items()
                        }
                    if fit.get("y") is not None and (
                        operation == "prediction"
                        or entries[method]["inputs"].get("y") == "required"
                    ):
                        arrays["y"] = np.asarray(fit["y"], dtype=np.float32).astype(
                            np.float64
                        )
                    parameters = dict(anchor.get("fit_parameters", node["params"]))
                    named_inputs = {
                        name: parameters.pop(name)
                        for name in ("blocks", "feature_groups")
                        if operation == "prediction" and name in parameters
                    }
                    cell = {
                        "method": method,
                        "scenario": {
                            "id": identifier,
                            "parameters": parameters,
                        },
                    }
                    request, _ = hosts.write_array_request(
                        work / "inputs", cell, entries[method], arrays
                    )
                    if named_inputs:
                        request["fit_inputs"] = named_inputs
                    request["operation"] = (
                        "predict" if operation == "prediction" else "transform"
                    )
                    requests.append(request)
                    keys[identifier] = key
                    coordinates[identifier] = anchor["output"]
                except ERRORS as error:
                    gaps.append(problem(method, scenario, error, profile=profile))
        for start in range(0, len(requests), 32):
            batch = requests[start : start + 32]
            results = hosts.run_hosts(
                settings,
                work / "hosts",
                batch,
                [*families, "python"],
                hosts.terminal_step(entries),
            )
            for family, result in results.items():
                metadata = result["runtime"]
                proofs.append(
                    {
                        "family": family,
                        "runtime": metadata,
                        "process": result["process"],
                    }
                )
                returned = {row["id"]: row for row in result["cases"]}
                for request in batch:
                    identifier = request["id"]
                    method, scenario, digest = keys[identifier]
                    item = returned.get(identifier)
                    output_path = hosts.output_path(request, family)
                    identity = coordinates[identifier]
                    if typed_case := typed_cases.get(identifier):
                        try:
                            value = typed.output(
                                method, item, output_path, typed_case, identity
                            )
                        except ERRORS as error:
                            value = str(error)
                    else:
                        value = hosts.host_output(item, output_path)
                    if isinstance(value, str):
                        gaps.append(
                            {
                                "method": method,
                                "scenario": scenario,
                                "profile": profile,
                                "family": family,
                                "reason": value,
                                **({"required": True} if typed_case else {}),
                            }
                        )
                        continue
                    if typed_case:
                        output = value
                    else:
                        output = {"values": value.tolist(), "dtype": value.dtype.name}
                        for field in ("name", "sample_ids"):
                            if field in identity:
                                output[field] = identity[field]
                    actual_build = wasm_preset if family == "js-wasm" else profile
                    operand = observation(
                        f"cli-{family}-{actual_build}",
                        "binding",
                        family,
                        {
                            "r": "R",
                            "octave": "GNU Octave",
                            "js-wasm": "JavaScript",
                            "python": "Python",
                        }.get(family, "Rust"),
                        output,
                        float(item.get("elapsed_ms", 0)),
                        build=actual_build,
                        binding_route=family,
                        **(
                            {"input_proof": typed_case["input_proof"]}
                            if typed_case
                            else {}
                        ),
                        **(
                            {"native_library_sha256": sha(library(profile))}
                            if family != "js-wasm"
                            else {"wasm_sha256": metadata["wasm_sha256"]}
                        ),
                    )
                    patches.append(
                        {
                            "method": method,
                            "scenario": scenario,
                            "fixture_sha256": digest,
                            "run": operand,
                        }
                    )
        from published_selector_hosts import measure as measure_published_selectors

        selector_patches, selector_gaps, selector_proofs = measure_published_selectors(
            args, work, settings, entries, families, wasm_preset
        )
        patches.extend(selector_patches)
        gaps.extend(selector_gaps)
        proofs.extend(selector_proofs)
        from campaign_profile_hosts import measure as measure_profiles

        profile_patches, profile_gaps, profile_proofs = measure_profiles(
            args, work, settings, entries, families, wasm_preset
        )
        patches.extend(profile_patches)
        gaps.extend(profile_gaps)
        proofs.extend(profile_proofs)
        from captured_profile_hosts import measure as measure_captured

        captured_patches, captured_gaps, captured_proofs = measure_captured(
            args, work, settings, entries, families, wasm_preset
        )
        patches.extend(captured_patches)
        gaps.extend(captured_gaps)
        proofs.extend(captured_proofs)
        staged, refused = dedicated_bindings(
            args, work, settings, families, wasm_preset
        )
        patches.extend(staged)
        gaps.extend(refused)
    return document(gaps=gaps, patches=patches, host_processes=proofs)


def backend(args):
    work = args.out.parent.parent / "backend" / args.profile
    work.mkdir(parents=True, exist_ok=True)
    if args.profile == "cuda-on":
        toolkit = Path(os.getenv("CAMPAIGN_CUDA_HOME", "/usr/local/cuda-12.8"))
        witness = work / "sdk_backend_cuda_audit.so"
        source = ROOT / "benchmarks/cross_binding/sdk_backend_audit.c"
        run_checked(
            [
                "flock",
                LOCK,
                "cc",
                "-shared",
                "-fPIC",
                "-DN4M_TRACE_CUDA",
                "-I",
                toolkit / "include",
                source,
                "-o",
                witness,
                "-ldl",
            ]
        )
        python = os.getenv("CAMPAIGN_BACKEND_PYTHON", sys.executable)
        command = [
            python,
            "-m",
            "benchmarks.cross_binding.qualify_compute_variants",
            "--portable",
            ROOT / "build/dev-release/bench/cpp/n4m_qualify_predict",
            "--cuda",
            ROOT / "build/cuda-on/bench/cpp/n4m_qualify_predict",
            "--cuda-witness",
            witness,
            "--cuda-device",
            os.getenv("CUDA_VISIBLE_DEVICES", "0"),
            "--build-revision",
            args.revision,
            "--samples",
            os.environ["CAMPAIGN_SAMPLES"],
            "--out",
            work,
        ]
    else:
        command = module(
            "qualify_thread_scaling",
            "--native",
            ROOT / "build" / args.profile / "bench/cpp/n4m_qualify_predict",
            "--revision",
            args.revision,
            "--out",
            work,
            "--samples",
            int(os.environ["CAMPAIGN_SAMPLES"]),
            "--expect-blas",
            int(args.profile == "blas-omp"),
        )
    result = subprocess.run(command, check=False)
    return document(
        gaps=(
            [
                {
                    "profile": args.profile,
                    "reason": f"Backend witness exit {result.returncode}",
                    "required": True,
                }
            ]
            if result.returncode
            else []
        ),
        subprocess_exit=result.returncode,
        artifacts=[str(path) for path in work.iterdir()],
    )


def selector_row(
    args, method, scenario, x, y, params, draws, outputs, versions, label, reference_ms
):
    from n4m.roles import method_class

    model, ms = elapsed(
        lambda: method_class(method)(**params).fit(
            x, y, **({"draws": draws} if draws else {})
        )
    )
    choices = {"selected_indices": model.selected_indices_, **model.fit_result_}
    expected = {}
    actual = {}
    for key, values in outputs.items():
        expected[key] = np.asarray(values).ravel()
        actual[key] = np.asarray(choices[key]).ravel()
    return case(
        method,
        scenario,
        fixture(x, y),
        args.revision,
        [
            native_run(
                fields(actual), ms, transport="Python ctypes with recorded draws"
            ),
            declared_run(
                method,
                "reference",
                label,
                None,
                fields(expected),
                reference_ms,
                versions,
            ),
        ],
        fit=x,
        parameters=params,
        draw_records=[np.asarray(record).tolist() for record in draws],
    )


def s16_auswahl(args):
    from benchmarks.cross_binding.selector_references.package_profiles import (
        draws_from_run,
        run_auswahl,
        run_carsalgo,
    )
    from benchmarks.cross_binding.tests.test_selector_package_profiles import (
        METHODS,
        design,
        parameters,
    )

    labels = {
        "spa": "auswahl 0.9.0 SPA",
        "vip_spa": "auswahl 0.9.0 VIP_SPA",
        "cars": "auswahl 0.9.0 CARS",
        "random_frog": "auswahl 0.9.0 RandomFrog",
        "irf": "auswahl 0.9.0 IntervalRandomFrog",
        "vissa": "auswahl 0.9.0 VISSA",
        "carsalgo": "carsAlgo::fit",
    }
    rows, gaps = [], []
    for name in METHODS:
        method = f"selection.{name}" if name != "carsalgo" else "selection.cars"
        realistic = getattr(args, "reflectance", False)
        for index in range(1 if realistic else 4):
            scenario = ("reflectance-" if realistic else "") + f"s16b-{name}-{index}"
            try:
                x, y = design(index)
                if realistic:
                    from realistic import spectrum

                    x, y = spectrum(5351 + index, *x.shape)
                    y = y[:, None]
                params = parameters(name, index)
                if name == "carsalgo":
                    ref, ms = elapsed(run_carsalgo, x, y, params)
                else:
                    ref, ms = elapsed(run_auswahl, name, x, y, params)
                output = {
                    key: value
                    for key, value in ref.outputs.items()
                    if not key.startswith("draw_")
                }
                rows.append(
                    selector_row(
                        args,
                        method,
                        scenario,
                        x,
                        y,
                        params,
                        draws_from_run(ref),
                        output,
                        ref.versions,
                        labels[name],
                        ms,
                    )
                )
            except ERRORS as error:
                gaps.append(problem(method, scenario, error))
    return document(rows, gaps)


def s16_r(args):
    from benchmarks.cross_binding.selector_references.recorded_r_selector import run

    def stock_version(package):
        return subprocess.check_output(
            [
                os.environ["N4M_RSCRIPT"],
                "--vanilla",
                "-e",
                f'cat(as.character(utils::packageVersion("{package}")))',
            ],
            text=True,
        ).strip()

    plans = []
    for sampling, limit, folds, rows, seed in (
        ("mc", 3, 5, 44, 271),
        ("boot", 5, 4, 33, 952),
        ("mc", 0, 7, 42, 531),
    ):
        options = {"method": sampling, "cvfolds": folds, "reptimes": 10, "ratio": 0.75}
        if limit:
            options["maxcomp"] = limit
        params = dict(
            top_k=4,
            max_components=limit,
            cv_folds=folds,
            ratio=0.75,
            n_runs=10,
            resampling=sampling,
            seed=22,
        )
        plans.append(
            (
                "enpls_fs",
                "enpls_fs",
                "enpls",
                "enpls::enpls.fs",
                rows,
                seed,
                options,
                params,
            )
        )
    for seed, n_runs, n_components, window, alpha in (
        (271, 30, 3, 5, 0.05),
        (793, 95, 1, 6, 0.05),
        (31, 3, 2, 3, 0.05),
    ):
        options = dict(
            ncomp=n_components,
            N=n_runs,
            Qv=window,
            ratio=0.75,
            **{"SPA.threshold": alpha},
        )
        params = dict(
            n_components=n_components,
            n_runs=n_runs,
            window_size=window,
            ratio=0.75,
            alpha=alpha,
            preset="plsvarsel",
        )
        plans.append(
            (
                "swpa_pls",
                "swpa_pls",
                "plsVarSel",
                "plsVarSel::spa_pls",
                44,
                seed,
                options,
                params,
            )
        )
    for n_runs, ratio, n_components, threshold, seed in (
        (10, 0.75, 3, None, 271),
        (17, 0.65, 2, 0.0, 51),
        (6, 0.85, 4, 25.0, 23),
    ):
        options = dict(ncomp=n_components, N=n_runs, ratio=ratio)
        if threshold is not None:
            options["MCUVE.threshold"] = threshold
        params = dict(
            preset="plsvarsel",
            n_components=n_components,
            n_runs=n_runs,
            ratio=ratio,
            min_features=-1,
            stability_threshold=-1.0 if threshold is None else threshold,
        )
        plans.append(
            (
                "uve",
                "mc_uve_plsvarsel",
                "plsVarSel",
                "plsVarSel::mcuve_pls",
                44,
                seed,
                options,
                params,
            )
        )
    for seed, pop, generations, ratio in (
        (271, 8, 4, 2),
        (955, 14, 5, 4),
        (70, 10, 4, 7),
        (1, 9, 4, 5),
    ):
        options = {"GA.threshold": ratio, "iters": generations, "popSize": pop}
        params = dict(
            preset="plsvarsel",
            binary_population_size=pop,
            generations=generations,
            zero_to_one_ratio=ratio,
        )
        plans.append(
            (
                "ga",
                "ga_plsvarsel",
                "plsVarSel",
                "plsVarSel 0.10.0 ga_pls (genalg 0.2.1)",
                44,
                seed,
                options,
                params,
            )
        )
    rows, gaps = [], []
    simulated = set()
    for name, script, package, label, count, seed, options, params in plans:
        method, scenario = f"selection.{name}", f"s16a-{name}-{seed}"
        rng = np.random.default_rng(5155)
        x = rng.normal(size=(count, 8))
        if name == "enpls_fs":
            x *= np.arange(1, 9)
        y = 2 * x[:, 1] - x[:, 4] + 0.7 * x[:, 0] + 0.45 * rng.normal(size=len(x))
        if getattr(args, "reflectance", False):
            if name in simulated:
                continue
            simulated.add(name)
            from realistic import spectrum

            x, y = spectrum(seed, count, 8)
            scenario = "reflectance-" + scenario
        try:
            with TemporaryDirectory(prefix="s16-r-") as work:
                reference, ms = elapsed(
                    run, script, package, x, y, options, seed, Path(work)
                )
            versions = {package: stock_version(package)}
            match name:
                case "enpls_fs":
                    output = {
                        "selected_indices": reference["order"][:4],
                        "variable_order": reference["order"],
                        "n_components_by_run": reference["components"],
                        "coefficients_by_run": reference["coefficients"],
                        "variable_importance": reference["importance"],
                    }
                case "swpa_pls":
                    output = {
                        key: reference[src]
                        for key, src in {
                            "selected_indices": "selected",
                            "window_membership": "membership",
                            "n_components_by_run": "components",
                            "p_values": "p_values",
                            "baseline_errors": "baseline",
                            "permuted_errors": "permuted",
                        }.items()
                    }
                case "uve":
                    rel = np.asarray(reference["reliability"])
                    output = {
                        "selected_indices": reference["selected"],
                        "real_stability_scores": rel[:8],
                        "noise_stability_scores": rel[8:],
                        "noise_threshold": reference["threshold"],
                    }
                case "ga":
                    versions["genalg"] = stock_version("genalg")
                    if versions != {"plsVarSel": "0.10.0", "genalg": "0.2.1"}:
                        raise ValueError(f"Unqualified GA stock versions: {versions}")
                    output = {
                        "selected_indices": reference["returned_support"],
                        "population_by_generation": reference["population"],
                        "fitness_by_generation": reference["fitness"],
                    }
            rows.append(
                selector_row(
                    args,
                    method,
                    scenario,
                    x,
                    y,
                    params,
                    reference["draws"],
                    output,
                    versions,
                    label,
                    ms,
                )
            )
        except ERRORS as error:
            gaps.append(problem(method, scenario, error))
    from n4m.roles import method_class

    from benchmarks.cross_binding.qualify_selector_published import band_data

    scopes = (
        (
            "selection.cars",
            "r-enpls-cars",
            "enpls_fs",
            "enpls",
            {"n_components": 1, "n_runs": 30, "n_folds": 3, "seed": 42},
        ),
        (
            "selection.stability",
            "r-plsvarsel-stability",
            "mc_uve_plsvarsel",
            "plsVarSel",
            {"n_components": 1, "n_runs": 30, "ratio": 0.75, "top_k": 4, "seed": 42},
        ),
        (
            "selection.emcuve",
            "r-plsvarsel-mcuve-stage",
            "mc_uve_plsvarsel",
            "plsVarSel",
            {"n_components": 1, "n_runs": 30, "n_ensembles": 3, "noise_seed": 42},
        ),
    )
    for seed in (5351, 6842):
        x, y = band_data(seed, 36, 16)
        for method, identity, script, package, native_options in scopes:
            scenario = f"stock-selection-domain-{seed}"
            reference_options = (
                {
                    "maxcomp": 1,
                    "cvfolds": 3,
                    "reptimes": 30,
                    "method": "mc",
                    "ratio": 0.75,
                }
                if package == "enpls"
                else {"ncomp": 1, "N": 30, "ratio": 0.75}
            )
            try:
                with TemporaryDirectory(prefix="s16-r-secondary-") as work:
                    result, ref_ms = elapsed(
                        run, script, package, x, y, reference_options, 42, Path(work)
                    )
                stock_selected = (
                    result["order"][:4] if package == "enpls" else result["selected"]
                )
                native, native_ms = elapsed(
                    method_class(method)(**native_options).fit, x, y
                )
                candidates = np.arange(x.shape[1])
                run_native = native_run(
                    fields(
                        {
                            "selected_support": np.isin(
                                candidates, native.selected_indices_
                            )
                        }
                    ),
                    native_ms,
                )
                declared = reference_by_id(method, identity)
                run_stock = declared_run(
                    method,
                    "reference",
                    declared["implementation"],
                    "R",
                    fields({"selected_support": np.isin(candidates, stock_selected)}),
                    ref_ms,
                    {package: stock_version(package)},
                )
                rows.append(
                    case(
                        method,
                        scenario,
                        fixture(x, y),
                        args.revision,
                        [run_native, run_stock],
                        parameters={
                            "native": native_options,
                            "stock": reference_options,
                            "stock_seed": 42,
                        },
                    )
                )
            except ERRORS as error:
                gaps.append(problem(method, scenario, error, reference_id=identity))
    return document(rows, gaps)


def dedicated_bindings(args, work, settings, families, wasm_preset):
    """Run the CLI modes of the existing dedicated binding programs."""

    archive = args.archive
    fixtures, extra = (
        archive / "complete-fixtures",
        archive / "anchored-supplemental-fixtures",
    )
    profile = args.profile
    common = [
        "--revision",
        args.revision,
        "--build",
        profile,
        "--node",
        NODE,
        "--octave-home",
        CONDA,
        "--octave-package",
        settings["octave_package"],
        "--r-library",
        settings["r_library"],
    ]
    families = ["python", *families]
    routes = [value for family in families for value in ("--family", family)]
    linked, dynamic = settings["rust_linked"], settings["rust_dynamic"]
    binary_args = [
        "--library",
        settings["library"],
        "--wasm-package",
        settings["wasm_package"],
    ]
    standard = [
        *common,
        *routes,
        *binary_args,
        "--rust-linked",
        linked,
        "--rust-dynamic",
        dynamic,
    ]
    plans = {
        "folds": (
            "run_anchored_fold_bindings",
            [
                *common,
                *routes,
                *binary_args,
                "--rust-linked",
                settings["fold_rust_linked"],
                "--rust-dynamic",
                settings["fold_rust_dynamic"],
                "--fixtures",
                fixtures,
            ],
        ),
        "retention-selection": (
            "run_anchored_selection_sdk",
            [
                *common,
                "--native-library",
                settings["library"],
                "--methods-sdk",
                settings["wasm_package"] / "index.js",
                "--cli-rust-linked",
                linked,
                "--cli-rust-dynamic",
                dynamic,
                *(value for family in families for value in ("--cli-family", family)),
                "--fixtures",
                fixtures,
                "--fixtures",
                extra,
            ],
        ),
        "classification": (
            "run_anchored_classification_bindings",
            [*standard, "--fixtures", fixtures],
        ),
        "augmentation": (
            "run_anchored_augmentation_bindings",
            [
                *standard,
                "--fixtures",
                fixtures,
                "--fixtures",
                extra,
            ],
        ),
        "mixture": (
            "run_anchored_augmentation_bindings",
            [
                *standard,
                "--fixtures",
                archive / "anchored-fixtures-new-mixup",
                "--mixture",
            ],
        ),
    }
    patches, gaps = [], []
    for cohort, (script, options) in plans.items():
        out = work / cohort
        command = module(script, "--out", out, *options)
        print("$ " + shlex.join(command), flush=True)
        result = subprocess.run(command, check=False)
        receipt = out / "summary.json"
        if result.returncode or not receipt.is_file():
            gaps.append(
                {
                    "cohort": cohort,
                    "profile": profile,
                    "required": True,
                    "reason": f"Dedicated {script} exit {result.returncode} or missing receipt",
                }
            )
            continue
        observations = read(receipt)["observations"]
        if not observations:
            gaps.append(
                {
                    "cohort": cohort,
                    "profile": profile,
                    "required": True,
                    "reason": "Dedicated host runner returned zero observations",
                }
            )
        for row in observations:
            key = {name: row[name] for name in ("method", "scenario", "fixture_sha256")}
            if row["status"] != "ok" or row.get("mode", "cli") != "cli":
                gaps.append(
                    {
                        **key,
                        "profile": profile,
                        "family": row["binding_route"],
                        "reason": row.get("reason", row["status"]),
                    }
                )
                continue
            family = row["binding_route"].replace("_", "-")
            build = wasm_preset if family == "js-wasm" else profile
            run = observation(
                f"cli-{family}-{build}",
                "variant" if family == "js-wasm" else "binding",
                family,
                {
                    "r": "R",
                    "octave": "GNU Octave",
                    "js-wasm": "JavaScript",
                    "python": "Python",
                }.get(family, "Rust"),
                row["output"],
                row["elapsed_ms"],
                build=build,
                binding_route=family,
                timing_scope=row.get(
                    "timing_scope", "Direct binding call and output capture"
                ),
                **(
                    {"wasm_sha256": settings["expect_wasm_sha256"]}
                    if family == "js-wasm"
                    else {"native_library_sha256": sha(library(profile))}
                ),
            )
            patches.append({**key, "cohort": cohort, "run": run})
    return patches, gaps
