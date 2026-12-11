# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run R prediction fixtures with a portable C++ comparator in each mode."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualify_predict import reference_parity
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_anchored_spectral_fixtures import PROFILES
from benchmarks.cross_binding.run_prediction_qualification import REFERENCE_LABELS
from benchmarks.cross_binding.run_reference_r_fixtures import DRIVER, plan

IN_PROCESS_TIMING = "Declared calibration folds, full refit and prediction"
CPP_SUBPROCESS_TIMING = (
    f"{IN_PROCESS_TIMING}, including C++ subprocess startup and JSON transfer"
)


def run_profile(rscript, jobs, out, build, role_runner):
    out.mkdir()
    runner = {
        "executable": str(role_runner),
        "revision": build["metadata"]["library_revision"],
        "library": str(build["library_path"]),
    }
    request = []
    for index, job in enumerate(jobs):
        path = out / f"{index:04}-cpp.json"
        write_json(
            path,
            {
                "pipeline": [
                    {
                        "model": {
                            "class": "r.qualification.cpp",
                            "params": job["method_options"],
                        }
                    }
                ]
            },
        )
        request.append(
            {
                **{k: v for k, v in job.items() if k != "fixture"},
                "cpp": runner,
                "recipes": {**job["recipes"], "cpp": str(path)},
            }
        )
    path = out / "jobs.json"
    write_json(path, request)
    library = build["library_path"]
    env = {
        **build["env"],
        "LD_PRELOAD": str(library),
        "N4M_LIB_PATH": str(library),
        "N4M_LIBRARY_PATH": str(library),
        "N4M_ANCHORED_LIBRARY_SHA256": build["metadata"]["library_sha256"],
    }
    records = {}
    for mode in ("cli", "sdk"):
        response = out / f"{mode}.json"
        with (out / f"{mode}.log").open("w") as log:
            subprocess.run(
                [rscript, "--vanilla", str(DRIVER), mode, str(path), str(response)],
                env=env,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        records[mode] = json.loads(response.read_bytes())
    return request, records


def collect_job(job, profiles, index):
    runs = {"cli": [], "sdk": []}
    gaps = []
    for profile, (request, records) in profiles.items():
        for mode, observations in records.items():
            row = observations[job["id"]]
            if "error" in row:
                gaps.append({"profile": f"{profile} {mode}", "reason": row["error"]})
                continue
            if (
                row["fixture_sha256"] != job["fixture_sha256"]
                or row["fit_ids"] != job["fit_ids"]
                or row["query_ids"] != job["query_ids"]
            ):
                raise ValueError(
                    f"{job['scenario']}: R used different fixture bytes or row identities"
                )
            for arm, observation in row["arms"].items():
                if arm == "reference" and profile != "dev-release":
                    continue
                role = {
                    "reference": "reference",
                    "methods": "binding",
                    "cpp": "native" if profile == "dev-release" else "variant",
                }[arm]
                language = "C++" if arm == "cpp" else "R"
                callable = row["runtime"]["reference_callable"]
                reference = (
                    "base R colMeans + pls::simpls.fit after mean imputation"
                    if callable == "r_reference.MeanFilledSIMPLS"
                    else REFERENCE_LABELS.get(callable, callable)
                )
                operator = (
                    "n4m C++"
                    if arm == "cpp"
                    else (reference if role == "reference" else "n4m · R")
                )
                run = {
                    "id": f"{mode}-{arm}-{profile}",
                    "mode": mode,
                    "role": role,
                    "language": language,
                    "implementation": operator,
                    "output": {
                        "values": observation["values"],
                        "sample_ids": job["query_ids"],
                        "folds": observation["folds"],
                    },
                    "elapsed_ms": observation["elapsed_ms"],
                    "timing_scope": CPP_SUBPROCESS_TIMING if arm == "cpp" else IN_PROCESS_TIMING,
                }
                if arm != "reference":
                    run["build"] = profile
                else:
                    run["version"] = row["runtime"]["reference_version"]
                if arm == "methods":
                    run["binding_route"] = "r"
                if mode == "sdk":
                    path = Path(request[index]["recipes"][arm])
                    if (
                        observation["recipe_sha256"]
                        != hashlib.sha256(path.read_bytes()).hexdigest()
                    ):
                        raise ValueError(
                            f"{job['scenario']}: R used another pipeline file"
                        )
                    run["sdk_execution"] = {
                        "entry_point": "nirs4all_r_pipeline_from_recipe / nirs4all_fit / nirs4all_predict",
                        "recipe_format": "json",
                        "recipe_sha256": observation["recipe_sha256"],
                    }
                runs[mode].append(run)
    edges = []
    for mode, observations in runs.items():
        anchor = next((run for run in observations if run["role"] == "native"), None)
        if anchor is None:
            continue
        for other in observations:
            if other is anchor:
                continue
            external = other["role"] == "reference"
            left, right = (anchor, other) if external else (other, anchor)
            tolerance = job["tolerance"] if external else 1e-10
            checks = [
                reference_parity(
                    np.asarray(left["output"]["values"]),
                    np.asarray(right["output"]["values"]),
                    tolerance,
                )
            ]
            for first, second in zip(
                left["output"]["folds"], right["output"]["folds"], strict=True
            ):
                if first["sample_ids"] != second["sample_ids"]:
                    raise ValueError(
                        f"{job['scenario']}: R returned different validation sample IDs"
                    )
                checks.append(
                    reference_parity(
                        np.asarray(first["values"]),
                        np.asarray(second["values"]),
                        tolerance,
                    )
                )
            status = "pass" if all(check.ok for check in checks) else "fail"
            for metric, delta in (
                ("Relative RMSE", checks[0].rmse_rel),
                ("Maximum fold relative RMSE", max(c.rmse_rel for c in checks[1:])),
            ):
                edges.append(
                    {
                        "mode": mode,
                        "left": left["id"],
                        "right": right["id"],
                        "status": status,
                        "delta": delta,
                        "metric": metric,
                        "atol": tolerance,
                        # The probe validates C++ outputs. Its wall clock includes
                        # process startup and JSON I/O absent from the in-process arms.
                        "timing_paired": False,
                    }
                )
    return {"runs": runs, "comparisons": edges, "gaps": gaps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "out", "build"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument(
        "--role-runner-root",
        type=Path,
        help="Use the standalone runner in each profile subdirectory",
    )
    parser.add_argument("--device")
    parser.add_argument("--profile", choices=PROFILES, action="append")
    parser.add_argument("--method", action="append")
    args = parser.parse_args()
    profiles = tuple(dict.fromkeys(("dev-release", *(args.profile or ()))))
    builds = {
        name: identify_build(
            args.build, PROFILES[name], name, args.revision, device=args.device
        )
        for name in profiles
    }
    scopes = json.loads((args.fixtures / "manifest.json").read_bytes())["scenarios"]
    recipes = args.out / "recipes"
    recipes.mkdir(parents=True)
    jobs = [
        job
        for scope in scopes
        if scope["operation"] in (None, "prediction")
        and (not args.method or scope["method"] in args.method)
        and (job := plan(args.fixtures, scope, recipes))
    ]
    evidence = {
        name: run_profile(
            args.rscript,
            jobs,
            args.out / name,
            build,
            (
                args.role_runner_root / name
                if args.role_runner_root
                else build["probe"].parent
            )
            / "n4m_standalone_role_runner",
        )
        for name, build in builds.items()
    }
    host = execution_host()
    results = []
    for index, job in enumerate(jobs):
        row = collect_job(job, evidence, index)
        write_json(
            args.out / f"{index:04}.json",
            {
                **{k: job[k] for k in ("method", "scenario", "fixture_sha256")},
                "revision": args.revision,
                "host": host,
                **row,
            },
        )
        results.append(row)
    counts = dict(
        Counter(edge["status"] for row in results for edge in row["comparisons"])
    )
    write_json(
        args.out / "summary.json",
        {
            "scopes": len(results),
            "profiles": profiles,
            "comparisons": counts,
            "uncovered_scopes": sum(not row["comparisons"] for row in results),
        },
    )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
