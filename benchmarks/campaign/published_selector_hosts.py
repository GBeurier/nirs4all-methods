"""Measure the exact published selector fits on the campaign builds and bindings."""

import subprocess
from itertools import islice
from pathlib import Path

import n4m
import numpy as np
from campaign import read, runner, runtime, sha
from measure import elapsed, native_run, observation

from benchmarks.cross_binding import qualify_selector_published as selectors
from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding import run_matched_direct_spectral_hosts as hosts
from benchmarks.cross_binding.qualification_validation import budget
from benchmarks.cross_binding.run_standalone_originals import (
    mat,
    matrix_of,
    run_role_request,
)
from benchmarks.cross_binding.selector_published_campaign import fixture_sha256, output
from benchmarks.cross_binding.standalone_diagnostic_bindings import typed_host_outputs


def prepare(root, work, entries):
    """Pair each projected fixture to the source case that produced its native operand."""
    for lane in ("selectors-published", "selectors-deterministic"):
        projected = read(root / "raw" / f"{lane}.json")
        artifact = read(root / "raw" / lane / "selector-published-reference-v1.json")
        cells = {cell["id"]: cell for cell in artifact["cells"]}
        cases = {
            case.id: case
            for case in selectors.planned_cases(lane == "selectors-deterministic", ())
        }
        for scope in projected["cases"]:
            [source] = [
                cells[identifier]
                for identifier in scope["source_cells"]
                if cells[identifier]["uses_draws"]
                or cells[identifier].get("deterministic")
            ]
            method, seed, shape = (
                scope["method"],
                source["data"]["seed"],
                source["data"]["shape"],
            )
            if (
                source["method"] != method
                or source["parameters"] != scope["parameters"]
                or fixture_sha256(seed, shape) != scope["fixture_sha256"]
            ):
                raise ValueError(
                    f"{scope['scenario']}: selector fixture identity differs"
                )
            experiment = cases[source["id"]]
            [anchor] = [row for row in scope["runs"]["cli"] if row["role"] == "native"]
            names = [field["name"] for field in anchor["output"]]
            x, y = selectors.band_data(seed, *shape)
            params = dict(source["parameters"])
            inputs = {}
            if "fold_ids" in params:
                inputs["fold_ids"] = params.pop("fold_ids")
            if "draw_records" in source:
                inputs["draws"] = source["draw_records"]
            if len(inputs.get("draws", ())) != source["n_draw_records"]:
                raise ValueError(f"{source['id']}: recorded draws differ or are absent")
            cell = {
                "method": method,
                "scenario": {"id": scope["scenario"], "parameters": params},
            }
            request, material = hosts.write_array_request(
                work / "inputs", cell, entries[method], {"X": x, "y": y}
            )
            request.update(operation="selector_fit", fit_inputs=dict(inputs))
            if "draws" in inputs:
                request["fit_inputs"]["draws"] = [
                    {"values": values} for values in inputs["draws"]
                ]
            key = {
                name: scope[name] for name in ("method", "scenario", "fixture_sha256")
            }
            proof = {**material["record"], "fit_inputs_sha256": hosts.digest_of(inputs)}
            native = {
                "id": request["id"],
                "method_id": method,
                "op": "fit",
                "params": params,
                "inputs": {"X": mat(x), "Y": mat(y), **inputs},
                "roles": (["selected_indices"] if "selected" in names else [])
                + (["fit_result"] if any(name != "selected" for name in names) else []),
            }
            yield key, request, native, experiment, anchor, names, proof


def project(case, names, indices, fitted):
    """Use the same declared orientation and trace projection as the portable fit."""
    declaration = reference_model.declaration(case.method)
    ranked = (
        "ordered_ranking" in declaration.get("selection_outputs", ())
        and declaration.get("ranking_field") is None
    )
    if case.project_native is not None and any(k != "selected" for k in names):
        fitted = case.project_native(fitted)
    values = {}
    for name in names:
        if name == "selected":
            values[name] = list(indices) if ranked else sorted(indices)
        else:
            values[name] = np.asarray(fitted[name], dtype=float).ravel().tolist()
    return output(values)


def fields_from_cpp(observed):
    return {
        name: matrix_of(field["value"])
        if field["kind"] == "double_matrix"
        else field["value"]
        for name, field in observed.get("fit_result", {}).items()
    }


def fields_from_binding(row):
    return {
        field["name"]: field["value"] if field["kind"] == "scalar" else field["values"]
        for field in typed_host_outputs(row)
    }


def native_config(profile, path, revision):
    return {
        "executable": str(runner(profile)),
        "library": str(path),
        "version": n4m.version(),
        "revision": revision,
        "env": runtime(profile),
    }


def measure(args, work: Path, settings, entries, families, wasm_preset):
    profile = args.profile
    patches, gaps, proofs = [], [], []
    path = settings["library"]
    native_sha = sha(path)
    config = native_config(profile, path, args.revision)

    def gap(key, family, error):
        gaps.append(
            {
                **key,
                "profile": profile,
                "family": family,
                "reason": str(error),
                "required": True,
            }
        )

    # Keep one process per binding and at most 32 selector fits in flight.
    pending = iter(prepare(args.receipt_root, work, entries))

    for number, rows in enumerate(iter(lambda: list(islice(pending, 32)), [])):
        for key, _, request, experiment, anchor, names, proof in rows:
            try:
                result, ms = elapsed(run_role_request, config, request)
                observed = project(
                    experiment,
                    names,
                    result.get("selected_indices"),
                    fields_from_cpp(result),
                )
                if profile == "dev-release":
                    for actual, expected in zip(
                        observed, anchor["output"], strict=True
                    ):
                        if actual["name"] != expected["name"] or not (
                            actual["values"] == expected["values"]
                            or budget(actual["values"], expected["values"])[
                                "within_budget"
                            ]
                        ):
                            raise ValueError(
                                f"Portable selector replay differs on {actual['name']}"
                            )
                    proofs.append(
                        {
                            **key,
                            "family": "cpp",
                            "library_sha256": native_sha,
                            "input_proof": proof,
                        }
                    )
                else:
                    patches.append(
                        {
                            **key,
                            "cohort": "published-selection",
                            "run": native_run(observed, ms, profile, input_proof=proof),
                        }
                    )
            except (
                KeyError,
                OSError,
                subprocess.SubprocessError,
                TypeError,
                ValueError,
            ) as error:
                gap(key, "cpp", error)
        results = hosts.run_hosts(
            settings,
            work / f"selectors-{number}",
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
            for key, request, _, experiment, _, names, proof in rows:
                try:
                    row = returned[request["id"]]
                    if row["status"] != "ok":
                        raise ValueError(row["reason"])
                    # Octave restores an N4ME step, whose contract carries
                    # indices but not transient training diagnostics.
                    if family == "octave":
                        if "selected" not in names:
                            gaps.append(
                                {
                                    **key,
                                    "family": family,
                                    "profile": profile,
                                    "reason": "The published output is a fit trace outside the restored N4ME state",
                                }
                            )
                            continue
                        observed = project(
                            experiment, ["selected"], row["selected_indices"], {}
                        )
                    else:
                        observed = project(
                            experiment,
                            names,
                            row["selected_indices"],
                            fields_from_binding(row),
                        )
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
                        observed,
                        row["elapsed_ms"],
                        build=build,
                        binding_route=family,
                        **(
                            {
                                "restored_selector_state": True,
                                "omitted_fit_fields": [
                                    k for k in names if k != "selected"
                                ],
                            }
                            if family == "octave"
                            else {}
                        ),
                        input_proof=proof,
                        **identity,
                    )
                    patches.append(
                        {**key, "cohort": "published-selection", "run": operand}
                    )
                except (
                    KeyError,
                    OSError,
                    subprocess.SubprocessError,
                    TypeError,
                    ValueError,
                ) as error:
                    gap(key, family, error)
    return patches, gaps, proofs
