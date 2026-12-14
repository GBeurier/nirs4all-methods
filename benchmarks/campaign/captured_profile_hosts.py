"""Replay the role and procedure inputs captured from compatibility profiles."""

import hashlib
import json
import subprocess
from itertools import islice
from pathlib import Path

import numpy as np
from campaign import read, sha
from measure import elapsed, fields, native_run, observation
from published_selector_hosts import fields_from_binding, native_config

from benchmarks.cross_binding import run_matched_direct_spectral_hosts as hosts
from benchmarks.cross_binding.run_standalone_originals import (
    matrix_of,
    run_role_request,
)

CAPTURE_LANES = (
    "archived-diagnostics",
    "compat-models",
    "partial-outputs",
    "original-anchors",
    "compat-models-imgaug",
    "compat-models-dipls",
    "compat-models-onpls",
    "current-stock",
    "current-registry-models",
    "current-kernel-trejo",
    "current-r-metrics",
    "s17b",
)
NATIVE_MATRIX = {"X", "Y", "X_target"}


def host_request(work, key, index, spec, entries):
    request = spec["request"]
    role = request["roles"][0] if request["op"] == "fit" else "procedure"
    inputs = request["inputs"]
    arrays = {
        ("y" if name == "Y" else name): matrix_of(value)
        for name, value in inputs.items()
        if name in NATIVE_MATRIX
    }
    for name in ("axis", "sample_weight"):
        if name in inputs:
            arrays[name] = np.asarray(inputs[name])
    if role != "procedure":
        arrays["X_eval"] = matrix_of(request["eval"]["X"])
    tag = hosts.digest_of(key)[:24]
    cell = {
        "method": key["method"],
        "scenario": {"id": f"{tag}-{index}", "parameters": request["params"]},
    }
    if key["method"] == "diagnostics.spectral_events_qc":
        # NaN is the manifest default for the absent clipping bounds.
        # Keep the original request in the proof. Only JSON needs omission.
        cell["scenario"]["parameters"] = {
            k: v
            for k, v in request["params"].items()
            if k not in ("clip_lower", "clip_upper") or not np.isnan(v)
        }
    host, material = hosts.write_array_request(
        work, cell, entries[key["method"]], arrays
    )
    host["operation"] = role
    host["fit_inputs"] = {
        name: inputs[name]
        for name in ("fold_ids", "blocks", "feature_groups")
        if name in inputs
    }
    if "draws" in inputs:
        host["fit_inputs"]["draws"] = [{"values": values} for values in inputs["draws"]]
    categories = {}
    for name in ("groups", "labels"):
        if name in inputs:
            path = material["directory"] / f"{name}.bin"
            np.asarray(inputs[name], dtype="<i8").tofile(path)
            host["files"][name] = str(path)
            material["record"]["files_sha256"][name] = sha(path)
            categories[name] = [str(value) for value in inputs[name]]
    if categories:
        host["category_inputs"] = categories
    encoded = json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=True)
    proof = dict(
        material["record"], request_sha256=hashlib.sha256(encoded.encode()).hexdigest()
    )
    return host, {**request, "id": host["id"]}, proof


def projection(output, reports):
    observed = {}
    for spec in reports:
        value = np.asarray(output[spec["source"]]).reshape(spec["shape"])
        if value.dtype.kind in "US":
            value = value.astype(np.float64)
        if "multiplier" in spec:
            value = value * np.asarray(spec["multiplier"])
        dtype = np.dtype(spec["dtype"])
        if dtype.kind in "biu" and not np.equal(value, value.astype(dtype)).all():
            raise ValueError(
                f"{spec['name']}: The role produced an invalid discrete output"
            )
        observed[spec["name"]] = value.astype(dtype)
    return observed


def measure(args, work: Path, settings, entries, families, wasm_preset):
    profile = args.profile
    patches, gaps, proofs = [], [], []
    path = settings["library"]
    native_sha = sha(path)
    config = native_config(profile, path, args.revision)

    def inputs():
        from lanes import OPTIONAL

        for lane in CAPTURE_LANES:
            for scope in read(args.receipt_root / "raw" / f"{lane}.json")["cases"]:
                if not (specs := scope.get("host_replay")):
                    continue
                method = scope["method"]
                feature = OPTIONAL.get(
                    method,
                    OPTIONAL.get(method.replace("diagnostics.", "model_selection.")),
                )
                if feature and profile not in {feature, "analysis-all"}:
                    continue
                key = {
                    name: scope[name]
                    for name in ("method", "scenario", "fixture_sha256")
                }
                submitted = []
                try:
                    for index, spec in enumerate(specs):
                        host, native, proof = host_request(
                            work / "captured", key, index, spec, entries
                        )
                        submitted.append((host, native, proof, spec["fields"]))
                except (KeyError, OSError, TypeError, ValueError) as error:
                    gaps.append(
                        {
                            **key,
                            "profile": profile,
                            "reason": str(error),
                            "required": True,
                        }
                    )
                    continue
                [anchor] = [
                    run for run in scope["runs"]["cli"] if run["role"] == "native"
                ]
                template = anchor["output"] if lane == "archived-diagnostics" else None
                yield key, submitted, feature, template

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

    pending = iter(inputs())
    for number, rows in enumerate(iter(lambda: list(islice(pending, 16)), [])):
        for key, submitted, feature, template in rows:
            baseline = feature or "dev-release"
            if profile == baseline or template is not None:
                continue
            try:
                output, ms = {}, 0.0
                for _, request, _, reports in submitted:
                    observed, duration = elapsed(
                        run_role_request, config, request, allow_non_finite=True
                    )
                    ms += duration
                    if request["op"] == "procedure":
                        observed = {
                            name: matrix_of(value["value"])
                            if value["kind"] == "double_matrix"
                            else value["value"]
                            for name, value in observed["result"].items()
                        }
                    else:
                        observed = {
                            name: matrix_of(value) for name, value in observed.items()
                        }
                    output.update(projection(observed, reports))
                patches.append(
                    {
                        **key,
                        "run": native_run(
                            fields(output),
                            ms,
                            profile,
                            baseline,
                            input_proof=[part[2] for part in submitted],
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
                gap(key, "cpp", error)
        results = hosts.run_hosts(
            settings,
            work / f"capture-hosts-{number}",
            [host for _, submitted, _, _ in rows for host, _, _, _ in submitted],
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
            for key, submitted, feature, template in rows:
                if feature and family == "js-wasm" and wasm_preset == "emscripten":
                    continue
                try:
                    output, ms = {}, 0.0
                    for request, native, _, reports in submitted:
                        row = returned[request["id"]]
                        if row["status"] != "ok":
                            raise ValueError(row["reason"])
                        ms += row["elapsed_ms"]
                        if native["op"] == "procedure":
                            measured = fields_from_binding(row)
                        else:
                            value = hosts.host_output(
                                row, hosts.output_path(request, family)
                            )
                            if isinstance(value, str):
                                raise ValueError(value)
                            measured = {native["roles"][0]: value}
                        output.update(projection(measured, reports))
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
                    payload = fields(output)
                    if template is not None:
                        from benchmarks.cross_binding.run_diagnostic_qualification import (
                            tensor,
                        )

                        if output.keys() != template["fields"].keys():
                            raise ValueError(
                                f"{key}: the diagnostic host output fields differ"
                            )
                        payload = {
                            **template,
                            "fields": {
                                name: tensor(value, input_data=True)
                                for name, value in output.items()
                            },
                        }
                    operand = observation(
                        f"cli-{family}-{build}",
                        "binding",
                        family,
                        language,
                        payload,
                        ms,
                        build=build,
                        binding_route=family,
                        input_proof=[part[2] for part in submitted],
                        **identity,
                    )
                    patches.append(
                        {
                            **key,
                            "run": operand,
                            **(
                                {"cohort": "diagnostics"}
                                if template is not None
                                else {}
                            ),
                        }
                    )
                except (KeyError, OSError, TypeError, ValueError) as error:
                    gap(key, family, error)
    return patches, gaps, proofs
