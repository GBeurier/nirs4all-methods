# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Clock the operator calls of the paired R SDK regression timings.

The archived R SDK pairs run each arm through ``nirs4all_r_pipeline_from_recipe``,
``nirs4all_fit`` and ``nirs4all_predict`` over every declared calibration fold and the
full refit. This tool runs the same jobs, recipes and controller callbacks in the
driver's ``sdk-operator-timing`` mode. One R process warms both arms with one pair
and then measures alternating pairs. Each operator interval covers one ``fit`` or
``predict`` callback of the arm's controller. The pipeline window is the same
fold-and-refit loop that the archived receipt timed, so the two scopes stay separate.

Every trial must return the warm-up output. That output must reproduce the
archived output digest of its run, with the recorded sample identities, folds and
recipe bytes. The receipt follows ``sdk-timing-decomposition.v1`` so that its
cases can be merged with the Python decomposition.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from statistics import median

from benchmarks.cross_binding.profile_sdk_pair_timing import SCHEMA

DRIVER = Path(__file__).with_name("qualification_drivers") / "r_regression_reference.R"
BINDING, REFERENCE = "sdk-methods-dev-release", "sdk-reference-dev-release"
ARMS = {"methods": ("binding", BINDING), "reference": ("reference", REFERENCE)}
TIMING_SCOPE = (
    "Instrumented replay of the same public nirs4all R recipes in one R process; "
    "operator calls are the fit and predict callbacks of the tested controller"
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(output) -> str:
    return sha256(json.dumps(output, sort_keys=True).encode())


def eligible(jobs, scopes, timings, methods):
    for job in jobs:
        if methods and job["method"] not in methods:
            continue
        key = (job["method"], job["scenario"], job["fixture_sha256"])
        runs = scopes.get(key, {})
        pairs = [
            pair
            for pair in timings.get(key, ())
            if pair["binding"] == BINDING and pair["reference"] == REFERENCE
        ]
        if (
            set(job["recipes"]) == set(ARMS)
            and {BINDING, REFERENCE} <= runs.keys()
            and pairs
        ):
            yield job, runs, pairs[0]


def run_driver(jobs, library: Path, repetitions: int, rscript: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="r-operator-timing-") as folder:
        request, response = Path(folder, "jobs.json"), Path(folder, "out.json")
        request.write_text(json.dumps(jobs))
        environment = {
            **os.environ,
            "LD_PRELOAD": str(library),
            "N4M_ANCHORED_LIBRARY_SHA256": sha256(library.read_bytes()),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        subprocess.run(
            [
                rscript,
                "--vanilla",
                str(DRIVER),
                "sdk-operator-timing",
                str(request),
                str(response),
                str(repetitions),
            ],
            check=True,
            env=environment,
        )
        return json.loads(response.read_text())


def validate(job, row, runs):
    """Check identities, folds, recipes and archived outputs of one R record."""
    if "error" in row:
        raise ValueError(row["error"])
    for key in ("fixture_sha256", "fit_ids", "query_ids"):
        if row[key] != job[key]:
            raise ValueError(f"The R record changed {key}")
    expected_folds = [
        [job["fit_ids"][index - 1] for index in fold["validation"]]
        for fold in job["folds"]
    ]
    for arm, (_, identifier) in ARMS.items():
        observed = row["arms"][arm]
        if [fold["sample_ids"] for fold in observed["folds"]] != expected_folds:
            raise ValueError(f"{arm}: the R SDK ran other calibration folds")
        recipe = Path(job["recipes"][arm]).read_bytes()
        if observed["recipe_sha256"] != sha256(recipe):
            raise ValueError(f"{arm}: the R SDK read other recipe bytes")
        if observed["recipe_sha256"] != runs[identifier]["recipe_sha256"]:
            raise ValueError(f"{arm}: the recipe differs from the archived SDK recipe")
        output = {
            "values": observed["values"],
            "sample_ids": job["query_ids"],
            "folds": observed["folds"],
        }
        if digest(output) != runs[identifier]["output_sha256"]:
            raise ValueError(f"{arm}: the output differs from the archived SDK output")
        calls = len(job["folds"]) + 1
        for trial in observed["trials"]:
            if len(trial["fit_ns"]) != calls or len(trial["predict_ns"]) != calls:
                raise ValueError(
                    f"{arm}: expected {calls} fit and predict calls per trial"
                )


def case(job, row, runs, pair, repetitions):
    arms = {}
    for arm, (name, identifier) in ARMS.items():
        observed = row["arms"][arm]
        trials = observed["trials"]
        if len(trials) != repetitions:
            raise ValueError(f"{arm}: expected {repetitions} measured trials")
        operator = [(sum(t["fit_ns"]) + sum(t["predict_ns"])) / 1e6 for t in trials]
        window = [t["elapsed_ms"] for t in trials]
        arms[name] = {
            "receipt_window_ms": median(window),
            "operator_ms": median(operator),
            "sdk_orchestration_ms": median(
                w - o for w, o in zip(window, operator, strict=True)
            ),
            "operator_calls": {
                call: {
                    "calls": len(trials[0][f"{call}_ns"]),
                    "input_shapes": observed[f"{call}_shapes"],
                    "median_ms": median(sum(t[f"{call}_ns"]) / 1e6 for t in trials),
                }
                for call in ("fit", "predict")
            },
            "operator": runs[identifier]["implementation"],
            "output_sha256": runs[identifier]["output_sha256"],
            "recipe_sha256": observed["recipe_sha256"],
        }
    return {
        "method": job["method"],
        "fixture": job["scenario"],
        "fixture_sha256": job["fixture_sha256"],
        "binding": BINDING,
        "reference": REFERENCE,
        "samples": repetitions,
        "archived_receipt_ms": {
            name: pair.get(f"{name}_ms", runs[identifier]["elapsed_ms"])
            for name, identifier in (("binding", BINDING), ("reference", REFERENCE))
        },
        "arms": arms,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "sdk-timings", "request", "library", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args(argv)
    if args.repetitions < 2:
        parser.error("Measure at least two pairs after the warm-up pair")
    raw = args.campaign.read_bytes()
    bundle = json.loads(gzip.decompress(args.sdk_timings.read_bytes()))
    if bundle["campaign_sha256"] != sha256(raw):
        raise ValueError("The SDK timing receipt names another campaign")
    scopes = {
        (scope["method"], scope["scenario"], scope["fixture_sha256"]): {
            run["id"]: run for run in scope["runs"]
        }
        for scope in json.loads(gzip.decompress(raw))["scopes"]
    }
    timings = {
        (item["method"], item["fixture"], item["fixture_sha256"]): item["pairs"]
        for item in bundle["cases"]
    }
    selected = list(
        eligible(
            json.loads(args.request.read_text()), scopes, timings, set(args.method)
        )
    )
    library = args.library.resolve()
    rows = run_driver(
        [job for job, _, _ in selected], library, args.repetitions, args.rscript
    )
    cases, refused, versions = [], [], set()
    for job, runs, pair in selected:
        row = rows[job["id"]]
        try:
            validate(job, row, runs)
            cases.append(case(job, row, runs, pair, args.repetitions))
            versions.add(
                tuple(
                    row["runtime"][k]
                    for k in ("r_sdk_version", "r_sdk_path", "methods_revision")
                )
            )
        except (KeyError, ValueError) as error:
            refused.append(
                {
                    "method": job["method"],
                    "fixture": job["scenario"],
                    "reason": str(error),
                }
            )
            print(f"{job['method']}/{job['scenario']}: {error}", flush=True)
    if len(versions) > 1:
        raise ValueError(
            "The jobs ran different nirs4all R packages or native revisions"
        )
    version, package, revision = next(iter(versions), (None, None, None))
    if package is not None:
        # The request lives in the campaign root; record the package relative to it.
        root = args.request.resolve().parents[1]
        package = f"$campaign_root/{Path(package).resolve().relative_to(root)}"
    receipt = {
        "schema": SCHEMA,
        "campaign_sha256": bundle["campaign_sha256"],
        "sdk_timings_sha256": sha256(args.sdk_timings.read_bytes()),
        "native_library_sha256": sha256(library.read_bytes()),
        "native_library_revision": revision,
        "sdk": "R",
        "nirs4all_version": version,
        "nirs4all_package": package,
        "host": {"machine": platform.machine(), "processor": platform.processor()},
        "timing_scope": TIMING_SCOPE,
        "cases": cases,
        "refused": refused,
    }
    text = json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix == ".gz":
        args.out.write_bytes(gzip.compress(text.encode(), mtime=0))
    else:
        args.out.write_text(text)
    print(f"{len(cases)} cases, {len(refused)} refused", flush=True)


if __name__ == "__main__":
    main()
