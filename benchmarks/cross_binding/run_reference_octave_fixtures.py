# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure the authored Octave references with matching CLI and SDK fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from n4m import roles as methods_roles
from sklearn.model_selection import KFold

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.qualify_predict import reference_parity
from benchmarks.cross_binding.run_reference_transform_fixtures import direct_transform
from benchmarks.cross_binding.run_transform_qualification import sdk_transform
from benchmarks.cross_binding.validation_limits import BEADS_TOOLBOX_SHA256, SDK_LIMITS

METHODS = {"models.specialized.ecr", "preprocessing.baselines.beads"}
DRIVER = Path(__file__).with_name("qualification_drivers")
EDGES = (
    ("cli-methods", "cli-reference"),
    ("sdk-methods", "sdk-reference"),
    ("cli-methods", "sdk-methods"),
    ("cli-reference", "sdk-reference"),
)


def make_job(
    fixtures: Path,
    scope: dict,
    directory: Path,
    *,
    native_spectra: bool = False,
    stock_selector: bool = False,
) -> dict:
    roles = {route["route"]: route for route in scope["routes"]}
    if stock_selector:
        roles["reference"] = roles["libPLS SDK archive"]
        if (
            roles["methods"]["dataset"]["sha256"]
            != roles["reference"]["dataset"]["sha256"]
        ):
            raise ValueError(
                f"{scope['scenario']}: the libPLS selector declares different fixture bytes"
            )
    native, reference = (
        read_record(fixtures, roles[k]["recipe"]) for k in ("methods", "reference")
    )
    dataset = read_record(fixtures, roles["methods"]["dataset"])
    fit, query = (dataset[role] for role in ("fit", "evaluate"))
    prediction = scope["operation"] not in {"selection", "spectra"}
    parameters = {
        arm: recipe["pipeline"][int(prediction)]["params"]
        for arm, recipe in (("methods", native), ("reference", reference))
    }
    axis = np.empty(0, dtype="<f8")
    if native_spectra:
        parameters = {
            "methods": {
                key: value
                for key, value in parameters["methods"].items()
                if value is not None
            }
        }
        owner = methods_roles.method_class(scope["method"])(**parameters["methods"])
        if owner.input_requirements().get("axis") in {"required", "optional"}:
            axis = np.asarray(fit.get("axis", []), dtype="<f8")
    recipes = {}
    for arm, params in parameters.items():
        if not prediction and not native_spectra and arm == "methods":
            continue
        path = directory / f"{scope['method']}-{scope['scenario']}-{arm}.json"
        write_json(
            path,
            {
                "pipeline": [
                    {"operator": f"octave.qualification.{arm}", "params": params}
                ]
            },
        )
        recipes[arm] = str(path)
    x = np.asarray(fit["x"], dtype=fit.get("x_dtype", "float32")).astype("<f8")
    q = np.asarray(query["x"], dtype=query.get("x_dtype", "float32")).astype("<f8")
    y = np.asarray(fit.get("y", []), dtype=np.float32).astype("<f8")
    if y.ndim == 1:
        y = y[:, None]
    folds = []
    if prediction:
        assert native["pipeline"][0] == reference["pipeline"][0]
        folds = [
            {"train": (cal + 1).tolist(), "validation": (valid + 1).tolist()}
            for cal, valid in KFold(**native["pipeline"][0]["params"]).split(x)
        ]
    raw = x.tobytes() + y.tobytes() + q.tobytes() + axis.tobytes()
    input_hash = hashlib.sha256(raw).hexdigest()
    input_path = directory / f"{input_hash}.f64le"
    if not input_path.exists():
        input_path.write_bytes(raw)
    return {
        "method": scope["method"],
        "scenario": scope["scenario"],
        "operation": "native-spectra"
        if native_spectra
        else (
            "selection" if stock_selector else "prediction" if prediction else "spectra"
        ),
        "recipes": recipes,
        "parameters": parameters,
        "input_path": str(input_path),
        "x_shape": x.shape,
        "y_shape": y.shape,
        "query_shape": q.shape,
        "axis_size": len(axis),
        "fixture_sha256": roles["methods"]["dataset"]["sha256"],
        "fixture_dtype": query.get("x_dtype", "float32"),
        "input_sha256": input_hash,
        "folds": folds,
        "query_ids": query["sample_ids"],
        "tolerance": scope["tolerance"],
    }


def compare_native_spectra(job: dict, cli: dict, sdk: dict, expected: dict) -> dict:
    row = {key: job[key] for key in ("method", "scenario", "fixture_sha256")}
    if "error" in cli or "error" in sdk:
        return {
            **row,
            "status": "error",
            "reason": {"cli": cli.get("error"), "sdk": sdk.get("error")},
        }
    if (
        cli["matrix_sha256"] != sdk["matrix_sha256"]
        or cli["matrix_sha256"] != job["input_sha256"]
    ):
        raise ValueError(f"{job['scenario']}: Octave received different arrays")
    cli, sdk = (record["methods"] for record in (cli, sdk))
    recipe = Path(job["recipes"]["methods"])
    if sdk["recipe_sha256"] != hashlib.sha256(recipe.read_bytes()).hexdigest():
        raise ValueError(f"{job['scenario']}: Octave SDK executed a different recipe")
    raw = {
        "cli-octave": cli["values"],
        "sdk-octave": sdk["values"],
        "sdk-python": expected["values"],
    }
    values = {
        key: np.asarray(value, dtype=expected["dtype"]).astype(np.float64)
        for key, value in raw.items()
    }
    comparisons = []
    for left, right in (
        ("cli-octave", "sdk-octave"),
        ("cli-octave", "sdk-python"),
        ("sdk-octave", "sdk-python"),
    ):
        actual, baseline = values[left], values[right]
        if actual.shape != baseline.shape:
            return {
                **row,
                "status": "error",
                "reason": "Octave reported a different output shape",
            }
        difference = float(np.max(np.abs(actual - baseline), initial=0))
        tolerance = 0 if right == "sdk-octave" else job["tolerance"] or 0
        comparisons.append(
            {
                "left": left,
                "right": right,
                "max_abs_error": difference,
                "atol": tolerance,
                "status": "pass" if difference <= tolerance else "fail",
            }
        )
    return {
        **row,
        "status": "pass"
        if all(edge["status"] == "pass" for edge in comparisons)
        else "fail",
        "comparisons": comparisons,
        "elapsed_ms": {
            "cli-octave": cli["elapsed_ms"],
            "sdk-octave": sdk["elapsed_ms"],
        },
        "recipe_sha256": sdk["recipe_sha256"],
    }


def compare_selector(job: dict, cli: dict, sdk: dict, expected: dict) -> dict:
    row = {key: job[key] for key in ("method", "scenario", "fixture_sha256")}
    row["variant"] = "libPLS Octave"
    if "error" in cli or "error" in sdk:
        return {
            **row,
            "status": "error",
            "reason": {"cli": cli.get("error"), "sdk": sdk.get("error")},
        }
    if (
        cli["matrix_sha256"] != sdk["matrix_sha256"]
        or cli["matrix_sha256"] != job["input_sha256"]
    ):
        raise ValueError(f"{job['scenario']}: Octave received different arrays")
    cli, sdk = (record["reference"] for record in (cli, sdk))
    recipe = Path(job["recipes"]["reference"])
    if sdk["recipe_sha256"] != hashlib.sha256(recipe.read_bytes()).hexdigest():
        raise ValueError(
            f"{job['scenario']}: the Octave SDK executed a different recipe"
        )
    runs = {
        "cli-libpls": cli,
        "sdk-libpls": sdk,
        **{
            f"{mode}-canonical": expected[f"{mode}-reference"]["output"]
            for mode in ("cli", "sdk")
        },
    }
    edges = []
    for left, right in (
        ("cli-libpls", "sdk-libpls"),
        ("cli-libpls", "cli-canonical"),
        ("sdk-libpls", "sdk-canonical"),
    ):
        a, b = (runs[key] for key in (left, right))
        delta = len(
            set(np.atleast_1d(a["selected_columns"]))
            ^ set(np.atleast_1d(b["selected_columns"]))
        )
        passed = delta == 0 and np.array_equal(a["values"], b["values"])
        status = ("pass" if passed else "fail") if right == "sdk-libpls" else "measured"
        edges.append(
            {
                "left": left,
                "right": right,
                "membership_differences": delta,
                "status": status,
            }
        )
    return {
        **row,
        "status": "fail" if edges[0]["status"] == "fail" else "measured",
        "comparisons": edges,
        "elapsed_ms": {
            "cli-libpls": cli["elapsed_ms"],
            "sdk-libpls": sdk["elapsed_ms"],
            **{
                f"{mode}-canonical": expected[f"{mode}-reference"]["elapsed_ms"]
                for mode in ("cli", "sdk")
            },
        },
    }


def compare(job: dict, cli: dict, sdk: dict, native_spectra: dict | None) -> dict:
    row = {
        key: job[key] for key in ("method", "scenario", "fixture_sha256", "operation")
    }
    if "error" in cli or "error" in sdk:
        return {
            **row,
            "status": "error",
            "reason": {
                mode: record.get("error")
                for mode, record in (("cli", cli), ("sdk", sdk))
            },
        }
    if (
        cli["matrix_sha256"] != sdk["matrix_sha256"]
        or cli["matrix_sha256"] != job["input_sha256"]
    ):
        raise ValueError(f"{job['scenario']}: Octave received different arrays")
    runs = {
        f"{mode}-{arm}": source[arm]
        for mode, source in (("cli", cli), ("sdk", sdk))
        for arm in job["recipes"]
    }
    if native_spectra is not None:
        runs.update(native_spectra)
    for arm, recipe in job["recipes"].items():
        if (
            sdk[arm]["recipe_sha256"]
            != hashlib.sha256(Path(recipe).read_bytes()).hexdigest()
        ):
            raise ValueError(
                f"{job['scenario']}: Octave SDK executed a different recipe"
            )
    spectral = job["operation"] == "spectra"
    comparisons = []
    for left, right in EDGES:
        a, b = [runs[key] for key in (left, right)]
        actual, expected = (
            np.asarray(r["values"], dtype=job["fixture_dtype"] if spectral else "<f8")
            for r in (a, b)
        )
        if actual.shape != expected.shape:
            raise ValueError(f"{job['scenario']}: different Octave output shapes")
        folds = []
        if spectral:
            delta = float(np.max(np.abs(actual.astype("<f8") - expected.astype("<f8"))))
            ok = delta <= job["tolerance"]
        else:
            check = reference_parity(actual, expected, job["tolerance"])
            delta, ok = check.rmse_rel, check.ok
            for split, fa, fb in zip(job["folds"], a["folds"], b["folds"], strict=True):
                if (
                    fa["indices"] != split["validation"]
                    or fb["indices"] != split["validation"]
                ):
                    raise ValueError(
                        f"{job['scenario']}: different Octave holdout positions"
                    )
                check = reference_parity(
                    np.asarray(fa["values"]), np.asarray(fb["values"]), job["tolerance"]
                )
                folds.append(check.rmse_rel)
                ok = ok and check.ok
        comparisons.append(
            {
                "left": left,
                "right": right,
                "metric": "max_abs_error" if spectral else "relative_rmse",
                "delta": delta,
                "fold_deltas": folds,
                "tolerance": job["tolerance"],
                "status": "pass" if ok else "fail",
            }
        )
    failed = [edge for edge in comparisons if edge["status"] == "fail"]
    limit = SDK_LIMITS.get((job["method"], job["scenario"]))
    warning = bool(
        limit
        and failed
        and job["fixture_sha256"] == limit[0]
        and job["parameters"]["methods"] == limit[3]
        and job["parameters"]["reference"] == limit[4]
        and cli["octave"] == limit[2][0]["octave"]
        and all(
            edge["right"].endswith("-reference")
            and edge["left"].endswith("-methods")
            and job["tolerance"] == limit[5]
            and edge["delta"] <= limit[6]
            for edge in failed
        )
    )
    return {
        **row,
        "status": "warning" if warning else ("fail" if failed else "pass"),
        "comparisons": comparisons,
        "elapsed_ms": {key: r["elapsed_ms"] for key, r in runs.items()},
        "sdk_recipes": {
            arm: runs[f"sdk-{arm}"]["recipe_sha256"] for arm in ("methods", "reference")
        },
        "methods_host": "Python" if spectral else "Octave",
        "reference_host": "Octave",
        "octave": cli["octave"],
    }


def spectra_worker(fixtures: Path, scopes: list[dict], *, sdk: bool) -> dict:
    results = {}
    for scope in scopes:
        if scope["operation"] != "spectra":
            continue
        arm = next(r for r in scope["routes"] if r["route"] == "methods")
        inputs, recipe = (read_record(fixtures, arm[k]) for k in ("dataset", "recipe"))
        if sdk:
            values, observation, elapsed = sdk_transform(
                scope["scenario"], inputs, recipe
            )
            receipt = observation["sdk_execution"]
            if receipt["recipe_format"] != "json":
                raise ValueError("The Methods Python SDK path must use a JSON recipe")
        else:
            values, elapsed = direct_transform(inputs, recipe)
            receipt = {}
        results[scope["scenario"]] = values | {
            "elapsed_ms": elapsed,
            "recipe_sha256": receipt.get("recipe_sha256"),
            "sdk_execution": receipt,
        }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "fixtures",
        "out",
        "octave-sdk",
        "methods-octave",
        "libpls",
        "beads-toolbox",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--octave", default="octave-cli")
    parser.add_argument("--method", action="append", choices=sorted(METHODS))
    parser.add_argument(
        "--binding-library",
        type=Path,
        help="Verify the actual Methods library loaded by Octave",
    )
    parser.add_argument(
        "--native-spectra",
        type=Path,
        help="Use these fresh Python SDK spectra for the role binding comparison",
    )
    parser.add_argument(
        "--stock-selectors",
        type=Path,
        help="The fresh primary selection run to compare with libPLS",
    )
    parser.add_argument(
        "--direct-spectra-worker", action="store_true", help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    manifest = json.loads((args.fixtures / "manifest.json").read_bytes())
    scopes = [
        scope
        for scope in manifest["scenarios"]
        if scope["method"] in METHODS
        and scope["shared_primary_fixture"]
        and (not args.method or scope["method"] in args.method)
    ]
    if args.direct_spectra_worker:
        write_json(args.out, spectra_worker(args.fixtures, scopes, sdk=False))
        return 0
    args.out.mkdir(parents=True)
    (args.out / "recipes").mkdir()
    expected = {}
    if args.native_spectra:
        fresh = json.loads((args.native_spectra / "index.json").read_bytes())
        scopes = [
            scope
            for scope in manifest["scenarios"]
            if scope["method"] in fresh
            and any(
                case["id"] == scope["scenario"]
                for case in fresh[scope["method"]]["cases"]
            )
        ]
        for scope in scopes:
            key = scope["method"], scope["scenario"]
            case = next(row for row in fresh[key[0]]["cases"] if row["id"] == key[1])
            with ZipFile(args.native_spectra / case["native"]) as package:
                dataset = package.read("dataset.json")
                if (
                    hashlib.sha256(dataset).hexdigest()
                    != scope["routes"][0]["dataset"]["sha256"]
                ):
                    raise ValueError(
                        f"{key}: the fresh Python data differs from the declared fixture"
                    )
                [expected[key]] = json.loads(package.read("result.json"))["outputs"]
    if args.stock_selectors:
        scopes = [
            scope
            for scope in manifest["scenarios"]
            if scope["operation"] == "selection"
            and any(route["route"] == "libPLS SDK archive" for route in scope["routes"])
        ]
    jobs = [
        make_job(
            args.fixtures,
            scope,
            args.out / "recipes",
            native_spectra=bool(args.native_spectra),
            stock_selector=bool(args.stock_selectors),
        )
        for scope in scopes
    ]
    request = args.out / "request.json"
    write_json(request, jobs)
    if (
        hashlib.sha256(args.beads_toolbox.read_bytes()).hexdigest()
        != BEADS_TOOLBOX_SHA256
    ):
        raise ValueError("Unexpected author BEADS archive SHA-256")
    with ZipFile(args.beads_toolbox) as archive:
        (args.out / "beads.m").write_bytes(archive.read("BEADS_toolbox/beads.m"))
    paths = [DRIVER, args.methods_octave, args.libpls, args.out]
    library_env = {}
    if args.binding_library:
        library = args.binding_library.resolve(strict=True)
        library_env = {
            "LD_PRELOAD": str(library),
            "N4M_ANCHORED_LIBRARY_SHA256": hashlib.sha256(
                library.read_bytes()
            ).hexdigest(),
        }
    records = {}
    for mode in ("cli", "sdk"):
        response = args.out / f"{mode}.json"
        search = [*paths, args.octave_sdk] if mode == "sdk" else paths
        env = {
            **os.environ,
            **library_env,
            "OCTAVE_PATH": os.pathsep.join(map(str, search)),
        }
        with (args.out / f"{mode}.log").open("w") as log:
            subprocess.run(
                [
                    args.octave,
                    "--quiet",
                    "--norc",
                    "--no-history",
                    "--eval",
                    'octave_reference(getenv("N4M_MODE"), getenv("N4M_REQUEST"), getenv("N4M_RESPONSE"))',
                ],
                env={
                    **env,
                    "N4M_MODE": mode,
                    "N4M_REQUEST": str(request),
                    "N4M_RESPONSE": str(response),
                },
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        records[mode] = json.loads(response.read_bytes())
    if args.stock_selectors:
        rows = []
        for job, cli, sdk in zip(jobs, records["cli"], records["sdk"], strict=True):
            filename = (
                f"{job['fixture_sha256'][:12]}-{job['method']}-{job['scenario']}.json"
            )
            expected = json.loads((args.stock_selectors / filename).read_bytes())
            rows.append(compare_selector(job, cli, sdk, expected))
        counts = dict(Counter(row["status"] for row in rows))
        write_json(args.out / "summary.json", {"counts": counts, "observations": rows})
        print(json.dumps(counts))
        return int(set(counts) != {"measured"})
    if args.native_spectra:
        rows = [
            compare_native_spectra(
                job, cli, sdk, expected[job["method"], job["scenario"]]
            )
            for job, cli, sdk in zip(jobs, records["cli"], records["sdk"], strict=True)
        ]
        counts = dict(Counter(row["status"] for row in rows))
        write_json(args.out / "summary.json", {"counts": counts, "observations": rows})
        print(json.dumps(counts))
        return int(set(counts) != {"pass"})
    python_cli = args.out / "python-cli-spectra.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            __spec__.name,
            *sys.argv[1:],
            "--out",
            str(python_cli),
            "--direct-spectra-worker",
        ],
        check=True,
    )
    cli_spectra = json.loads(python_cli.read_bytes())
    sdk_spectra = spectra_worker(args.fixtures, scopes, sdk=True)
    write_json(args.out / "python-sdk-spectra.json", sdk_spectra)
    rows = []
    for job, cli, sdk in zip(jobs, records["cli"], records["sdk"], strict=True):
        scenario = job["scenario"]
        spectra = (
            {"cli-methods": cli_spectra[scenario], "sdk-methods": sdk_spectra[scenario]}
            if scenario in sdk_spectra
            else None
        )
        rows.append(compare(job, cli, sdk, spectra))
    counts = dict(Counter(row["status"] for row in rows))
    write_json(
        args.out / "summary.json",
        {
            "counts": counts,
            "observations": rows,
            "beads_source_sha256": BEADS_TOOLBOX_SHA256,
        },
    )
    print(json.dumps(counts))
    return int(bool(set(counts) - {"pass", "warning"}))


if __name__ == "__main__":
    raise SystemExit(main())
