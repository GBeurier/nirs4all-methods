"""Measure standalone profiles and archived retention on the exact native operands."""

import subprocess
from itertools import islice
from pathlib import Path

import numpy as np
from campaign import read, sha
from measure import elapsed, fields, fixture, native_run, observation
from published_selector_hosts import native_config

from benchmarks.cross_binding import run_matched_direct_spectral_hosts as hosts
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_filter_qualification import CppSampleFilter
from benchmarks.cross_binding.run_standalone_originals import (
    matrix_of,
    run_role_request,
)


def s17a_cases(root):
    for lane in ("s17a", "s17a-numpy126", "s17a-mdatools016"):
        for scope in read(root / "raw" / f"{lane}.json")["cases"]:
            request = scope["native_request"]
            inputs = request["inputs"]
            arrays = {
                "X": matrix_of(inputs["X"]),
                "X_eval": matrix_of(request["eval"]["X"]),
            }
            material = {
                name: matrix_of(value)
                for name, value in inputs.items()
                if name != "X" and isinstance(value, dict)
            }
            if fixture(*arrays.values(), *material.values()) != scope["fixture_sha256"]:
                raise ValueError(f"{scope['scenario']}: S17a fixture identity differs")
            if "Y" in material:
                arrays["y"] = material.pop("Y")
            arrays.update(material)
            for name in ("axis", "sample_weight"):
                if name in inputs:
                    arrays[name] = np.asarray(inputs[name])
            if "labels" in inputs:
                arrays["y"] = np.asarray(inputs["labels"], dtype=np.int64)
            [role] = request["roles"]
            yield scope, arrays, request["params"], role, request, None


def retention_cases(args):
    # The published campaign uses the archived float32 calibration operands.
    from lanes import archived_scopes

    rows = {
        tuple(scope[key] for key in ("method", "scenario", "fixture_sha256")): scope
        for scope in read(args.receipt_root / "raw" / "archived-retention.json")[
            "cases"
        ]
    }
    for root, archived, key in archived_scopes(args.archive, "retention"):
        scope = rows.get(key)
        if scope is None or scope.get("archived_parameter_contract"):
            continue
        method = scope["method"]
        route = next(
            route for route in archived["routes"] if route["route"] == "methods"
        )
        data = read_record(root, route["dataset"])["fit"]
        recipe = read_record(root, route["recipe"])["pipeline"][0]
        params = dict(recipe["params"])
        if method == "filters.composite":
            CppSampleFilter.probe_params(method, params)
            params = {
                "mode": params["mode"],
                "with_leverage": True,
                "with_quality": True,
                **{
                    f"leverage_{key}": value
                    for key, value in params["leverage"].items()
                },
                **{f"quality_{key}": value for key, value in params["quality"].items()},
            }
        params = {name: value for name, value in params.items() if value is not None}
        arrays = {"X": np.asarray(data["x"], dtype=np.float32)}
        if method == "filters.y_outlier":
            arrays["y"] = np.asarray(data["y"], dtype=np.float32)
        yield scope, arrays, params, "retention", None, data["sample_ids"]


def measure(args, work: Path, settings, entries, families, wasm_preset):
    profile = args.profile
    patches, gaps, proofs = [], [], []
    path = settings["library"]
    native_sha = sha(path)
    config = native_config(profile, path, args.revision)

    def inputs():
        for scope, arrays, params, role, native, ids in (
            *s17a_cases(args.receipt_root),
            *retention_cases(args),
        ):
            key = {
                name: scope[name] for name in ("method", "scenario", "fixture_sha256")
            }
            cell = {
                "method": key["method"],
                "scenario": {"id": hosts.digest_of(key)[:24], "parameters": params},
            }
            try:
                request, material = hosts.write_array_request(
                    work / "profile-inputs", cell, entries[key["method"]], arrays
                )
            except (KeyError, OSError, TypeError, ValueError) as error:
                gaps.append(
                    {**key, "profile": profile, "reason": str(error), "required": True}
                )
                continue
            request["operation"] = (
                "predict_probabilities" if role == "predict_proba" else role
            )
            yield key, request, native, ids, material["record"]

    pending = iter(inputs())
    for number, rows in enumerate(iter(lambda: list(islice(pending, 32)), [])):
        if profile != "dev-release":
            for key, _, request, _, proof in rows:
                if request is None:
                    continue
                try:
                    result, ms = elapsed(run_role_request, config, request)
                    [value] = result.values()
                    value = (
                        matrix_of(value)
                        if isinstance(value, dict)
                        else np.asarray(value)
                    )
                    patches.append(
                        {
                            **key,
                            "run": native_run(
                                fields({"values": value}),
                                ms,
                                profile,
                                input_proof=proof,
                            ),
                        }
                    )
                except (
                    KeyError,
                    OSError,
                    subprocess.SubprocessError,
                    TypeError,
                    ValueError,
                ) as error:
                    gaps.append(
                        {
                            **key,
                            "profile": profile,
                            "family": "cpp",
                            "reason": str(error),
                            "required": True,
                        }
                    )
        results = hosts.run_hosts(
            settings,
            work / f"profiles-{number}",
            [row[1] for row in rows],
            ["python", *families],
            hosts.terminal_step(entries),
        )
        for family, result in results.items():
            returned = {row["id"]: row for row in result["cases"]}
            proofs.append(
                {
                    "family": family,
                    "runtime": result["runtime"],
                    "process": result["process"],
                }
            )
            for key, request, _, ids, proof in rows:
                row = returned.get(request["id"])
                value = hosts.host_output(row, hosts.output_path(request, family))
                if isinstance(value, str):
                    gaps.append(
                        {
                            **key,
                            "profile": profile,
                            "family": family,
                            "reason": value,
                            "required": True,
                        }
                    )
                    continue
                if ids is not None:
                    if value.shape != (len(ids), 1) or not np.isin(value, [0, 1]).all():
                        raise ValueError(
                            f"{key}: the host did not return one retention decision per row"
                        )
                    keep = value[:, 0].astype(bool)
                    output = {
                        "name": "calibration-keep-mask",
                        "input_partition": "fit",
                        "sample_ids": ids,
                        "values": keep.tolist(),
                        "retained_ids": [
                            item
                            for item, selected in zip(ids, keep, strict=True)
                            if selected
                        ],
                    }
                else:
                    if request["operation"] == "predict_labels":
                        if (
                            not np.isfinite(value).all()
                            or not np.equal(value, value.astype(np.int64)).all()
                        ):
                            raise ValueError(
                                f"{key}: the host returned invalid class labels"
                            )
                        value = value[:, 0].astype(np.int64)
                    output = fields({"values": value})
                build = wasm_preset if family == "js-wasm" else profile
                language = {
                    "python": "Python",
                    "r": "R",
                    "octave": "GNU Octave",
                    "js-wasm": "JavaScript",
                }.get(family, "Rust")
                identity = (
                    {"wasm_sha256": result["runtime"]["wasm_sha256"]}
                    if family == "js-wasm"
                    else {"native_library_sha256": native_sha}
                )
                operand = observation(
                    f"cli-{family}-{build}",
                    "binding",
                    family,
                    language,
                    output,
                    row["elapsed_ms"],
                    build=build,
                    binding_route=family,
                    input_proof=proof,
                    **identity,
                )
                patches.append(
                    {
                        **key,
                        "run": operand,
                        **(
                            {"cohort": "retention-selection"} if ids is not None else {}
                        ),
                    }
                )
    return patches, gaps, proofs
