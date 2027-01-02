# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Time archived augmentation recipes through the same public Python SDK."""

import argparse
import gzip
import json
import platform
import subprocess
from contextlib import ExitStack, contextmanager
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from n4m import roles
from n4m._ffi import library_path
from n4m.roles import _base as native
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding import run_augmentation_qualification as augmentation
from benchmarks.cross_binding import run_mixup_qualification as mix
from benchmarks.cross_binding.augmentation_spline_reference import spline_smoothing
from benchmarks.cross_binding.augmentation_timing import frozen_fixtures
from benchmarks.cross_binding.paired_operator_timing import (
    AUGMENTATION_SDK_SCHEMA,
    WARMUPS,
    paired_trials,
)
from benchmarks.cross_binding.remeasure_cli_pairs import digest
from benchmarks.cross_binding.run_anchored_domain_fixtures import measure_mixture
from benchmarks.cross_binding.run_augmentation_qualification import (
    PROFILES,
    SPLINE_SMOOTHING,
    AugmentationReference,
    SharedReference,
    sdk_augmentation,
)
from benchmarks.cross_binding.run_reference_typed_fixtures import operands

METHOD_BOUNDARY = (
    "One seeded augmentation on prepared calibration inputs within nirs4all.run"
)
PIPELINE_BOUNDARY = "Public nirs4all.run of the augmentation JSON recipe, including SDK orchestration and capture"


@contextmanager
def operator_clock(arm, method, fit):
    """Observe the selected call, with operand checks outside its clock."""
    expected_x = np.asarray(fit["x"], dtype=fit["x_dtype"]).astype(np.float64)
    mixture = method.startswith("augmentation.mixup.")
    expected_y = (
        np.asarray(fit["y"], dtype=np.float64).reshape(-1, 1) if mixture else None
    )
    axis = (
        np.asarray(fit["axis"])
        if roles.method_class(method).input_requirements()["axis"] != "none"
        else None
    )
    observations = []
    checked = []

    def check_inputs(x, y=None, wavelengths=None):
        if not np.array_equal(expected_x, x) or (
            mixture and not np.array_equal(expected_y, y)
        ):
            raise ValueError(
                f"{method}: the SDK passed different effective calibration rows or targets"
            )
        if (
            arm == "binding"
            and axis is not None
            and not np.array_equal(axis, wavelengths)
        ):
            raise ValueError(f"{method}: the SDK passed a different spectral axis")
        checked.append(True)

    def timed(function, *args, **kwargs):
        started = perf_counter_ns()
        result = function(*args, **kwargs)
        observations.append((perf_counter_ns() - started) / 1e6)
        return result

    with ExitStack() as stack:
        if arm == "binding":
            prepare, run = native._fit_inputs, native.lib.n4m_procedure_run

            def fit_inputs(keep, X, y=None, **options):
                check_inputs(X, y, options.get("axis"))
                return prepare(keep, X, y, **options)

            stack.enter_context(patch.object(native, "_fit_inputs", fit_inputs))
            stack.enter_context(
                patch.object(
                    native.lib, "n4m_procedure_run", lambda *args: timed(run, *args)
                )
            )
        elif mixture:
            original = mix.independent_mix

            def independent(x, y, parameters):
                check_inputs(x, y)
                return timed(original, x, y, parameters)

            stack.enter_context(patch.object(mix, "independent_mix", independent))
        else:
            kind = AugmentationReference if method in PROFILES else SharedReference
            transform, compute = kind.transform, kind.compute

            def checked_transform(self, x):
                check_inputs(x)
                return transform(self, x)

            stack.enter_context(patch.object(kind, "transform", checked_transform))
            stack.enter_context(
                patch.object(kind, "compute", lambda *args: timed(compute, *args))
            )
        yield observations
    if len(checked) != 1 or len(observations) != 1:
        raise ValueError(f"{method}/{arm}: expected one checked, clocked augmentation")


def run_pair(method, scenario, inputs, recipes, pair, runs, samples):
    mixture = method.startswith("augmentation.mixup.")
    calls = {
        "binding": "n4m_procedure_run",
        "reference": recipes["reference"]["pipeline"][1]["operator"],
    }
    runtime = {}

    def trial(arm):
        recipe = recipes["methods" if arm == "binding" else "reference"]
        if mixture:
            output, wall, result = measure_mixture(
                "sdk", scenario, inputs, recipe, arm, None
            )
        else:
            output, result, wall = sdk_augmentation(scenario, inputs, recipe)
        run = runs[pair[arm]]
        if digest(output) != run["output_sha256"]:
            raise ValueError(f"{arm}: the SDK replay differs from the archived output")
        execution = result["sdk_execution"]
        recipe_digest = execution["recipe_sha256"]
        if recipe_digest != run["recipe_sha256"] or recipe_digest != sha256(execution["recipe"].encode()).hexdigest():
            raise ValueError(f"{arm}: the SDK replay differs from the archived recipe")
        identity = {
            "output_sha256": run["output_sha256"],
            "recipe_sha256": recipe_digest,
        }
        if runtime.setdefault(arm, identity) != identity:
            raise ValueError(
                f"{arm}: the SDK executed a different recipe between trials"
            )
        return None, wall

    def method_trial(arm):
        with operator_clock(arm, method, inputs["fit"]) as observations:
            _, wall = trial(arm)
        return wall, observations[0]

    with ExitStack() as stack:
        stack.enter_context(threadpool_limits(limits=1))
        if method == SPLINE_SMOOTHING:
            # Use the same FITPACK callable with the installed SDK's SciPy. Every
            # trial must reproduce the archived output to admit this runtime.
            stack.enter_context(
                patch.object(
                    augmentation, "spline_reference_in_process", spline_smoothing
                )
            )
        method_runs = paired_trials(
            {arm: lambda arm=arm: method_trial(arm) for arm in calls}, samples
        )
        pipeline_runs = paired_trials(
            {arm: lambda arm=arm: trial(arm) for arm in calls}, samples
        )

    def clocks(trials, scope):
        raw = {
            arm: {
                "warmup_ms": [ms for _, ms in rows[:WARMUPS]],
                "samples_ms": [ms for _, ms in rows[WARMUPS:]],
            }
            for arm, rows in trials.items()
        }
        return {
            "scope": scope,
            "samples": samples,
            "clock_samples": raw,
            **{
                f"{arm}_ms": median(values["samples_ms"]) for arm, values in raw.items()
            },
        }

    return {
        "method": method,
        "fixture": scenario,
        "binding": pair["binding"],
        "reference": pair["reference"],
        "executed": runtime,
        "calls": calls,
        "operator": clocks(method_runs, METHOD_BOUNDARY),
        "pipeline": clocks(pipeline_runs, PIPELINE_BOUNDARY),
        "shared_ms": float(
            np.mean(
                [
                    wall - elapsed
                    for rows in method_runs.values()
                    for wall, elapsed in rows[WARMUPS:]
                ]
            )
        ),
    }


def main():
    import nirs4all

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "sdk-timings", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--method", action="append", default=[])
    args = parser.parse_args()
    campaign = args.campaign.read_bytes()
    source = args.sdk_timings.read_bytes()
    archive = json.loads(gzip.decompress(source))
    campaign_sha256 = sha256(campaign).hexdigest()
    if archive["campaign_sha256"] != campaign_sha256:
        raise ValueError("The archived SDK pairs name another campaign")
    scopes = {
        (item["method"], item["scenario"], item["fixture_sha256"]): item
        for item in json.loads(gzip.decompress(campaign))["scopes"]
        if item["method"].startswith("augmentation.")
        and (not args.method or item["method"] in args.method)
    }
    sdk = {"nirs4all": nirs4all.__version__}
    sdk_root = Path(nirs4all.__file__).resolve().parents[1]
    if (sdk_root / ".git").exists():
        git = ["git", "-C", str(sdk_root)]
        if subprocess.check_output(
            [*git, "status", "--porcelain", "--", "nirs4all"], text=True
        ).strip():
            raise ValueError("The timed SDK source contains uncommitted changes")
        sdk["sdk_source_revision"] = subprocess.check_output(
            [*git, "rev-parse", "HEAD"], text=True
        ).strip()
    pairs = {
        (item["method"], item["fixture"], item["fixture_sha256"]): item["pairs"]
        for item in archive["cases"]
        if (item["method"], item["fixture"], item["fixture_sha256"]) in scopes
    }
    cases, excluded = [], []
    for key, fixture in frozen_fixtures(scopes):
        method, scenario, fixture_sha256 = key
        [pair] = pairs[key]
        identity = {
            "method": method,
            "fixture": scenario,
            "fixture_sha256": fixture_sha256,
            "binding": pair["binding"],
            "reference": pair["reference"],
        }
        runs = {run["id"]: run for run in scopes[key]["runs"] if run["mode"] == "sdk"}
        inputs, recipes = operands(fixture[1], fixture[0])
        try:
            result = run_pair(
                method, scenario, inputs, recipes, pair, runs, args.samples
            )
        except RuntimeError as error:
            if not method.startswith(
                "augmentation.mixup."
            ) or "joint X/y mixing and multiple-parent" not in str(error):
                raise
            excluded.append(
                {
                    **identity,
                    "reason": "This public SDK refuses the archived supervised sample-augmentation recipe.",
                }
            )
            continue
        cases.append({**identity, **result})
    if len(cases) + len(excluded) != len(pairs):
        raise ValueError(
            "The SDK timing run did not account for every archived augmentation pair"
        )
    with Path(library_path()).resolve().open("rb") as stream:
        binary = file_digest(stream, "sha256").hexdigest()
    receipt = {
        "schema": AUGMENTATION_SDK_SCHEMA,
        "campaign_sha256": campaign_sha256,
        "sdk_timings_sha256": sha256(source).hexdigest(),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": version("scipy"),
            "library_sha256": binary,
            **sdk,
        },
        "cases": cases,
        "excluded": excluded,
    }
    args.out.write_bytes(
        gzip.compress((json.dumps(receipt, sort_keys=True) + "\n").encode(), mtime=0)
    )
    print(f"{len(cases)} paired SDK fixtures, {len(excluded)} excluded")


if __name__ == "__main__":
    main()
