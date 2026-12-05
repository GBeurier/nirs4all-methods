# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the R SDK and Octave MEX transform routes on a matched spectral cohort.

For every case of a ``run_matched_transform_routes`` evidence directory, the
collector reopens the portable Python SDK archive and the Core WASM SDK archive
with Core and passes the exact source dataset bytes and the WASM role recipe
(tested transform, then the terminal Ridge) to two hosts:

- the nirs4all R SDK, which fits the recipe with ``nirs4all_fit_role_recipe``
  and returns the held-out spectra with ``nirs4all_preprocess``;
- the Octave ``n4m.RolePipeline`` MEX, with ``transform``.

Both return the held-out spectra that enter the terminal learner. The collector
checks archive, dataset, library and effective-input identities, compares the
spectra with the standalone C++ operand, the live reference and both SDK
archives, seals each host run as a results-only Core archive and reruns every
sealed archive in a fresh host process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    path_key,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.run_matched_transform_routes import (
    EXACT,
    PORTABLE,
    REFERENCE_TOLERANCE,
    WASM_TERMINAL,
    digest,
    edge,
)
from benchmarks.cross_binding.run_r_prediction_qualification import (
    r_environment,
    source_sha256,
)
from benchmarks.cross_binding.run_transform_qualification import spectra
from benchmarks.cross_binding.spectral_replay_evidence import (
    NAMED_AXIS_PROFILE,
    POSITIONAL_PROFILE,
    positional_output,
)

SOURCE = f"python-binding-{PORTABLE}"
WASM = "javascript-binding"
DIRECT = f"cpp-{PORTABLE}"
LIVE = "python-reference-direct"
SCOPE = "calibration fit and ordered held-out spectra"
DRIVERS = Path(__file__).with_name("qualification_drivers")
# ``engine`` and ``semantic_role`` tell consumers what executed: only the R
# route is an SDK pipeline; the Octave MEX route is a standalone binding route
# whose results archive must not count as SDK execution coverage.
HOSTS = {
    "r": {
        "id": "r-sdk-role-pipeline",
        "language": "R",
        "engine": "nirs4all-r-sdk",
        "semantic_role": "r_sdk_role_pipeline",
    },
    "octave": {
        "id": "octave-mex-role-pipeline",
        "language": "Octave",
        "engine": "standalone",
        "semantic_role": "octave_standalone_role_pipeline",
    },
}
# Semantic roles of the archived and direct operands of each case.
OPERAND_ROLES = {
    SOURCE: "portable_python_sdk",
    WASM: "core_wasm_sdk",
    DIRECT: "standalone_c_abi",
    LIVE: "live_third_party_reference",
}
# Host runtime paths that are verified locally but archived by basename only.
LOCAL_PATHS = ("loaded_libn4m", "mex")
OMISSIONS = [
    {
        "route": "Octave through DAG-ML (owner Octave Methods controller)",
        "status": "owner_api_limit",
        "reason": "The DAG-ML 0.7.1 Octave Methods controller is a model controller "
        "that accepts regressors only and returns y_hat predictions; DAG replay "
        "exposes no post-transform spectra. See the DAG refusal probe.",
    },
    {
        "route": "R and Octave on accelerated CPU builds",
        "status": "not_measured",
        "reason": "This cohort measures the portable dev-release library only.",
    },
]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def archive_member(archive: Path, member: str, expected: dict | None = None) -> bytes:
    """Read one stored member; the caller checks it against the Core-verified record."""
    with zipfile.ZipFile(archive) as package:
        data = package.read(member)
    if expected is not None and json.loads(data) != expected:
        raise ValueError(f"{archive}: {member} differs from the Core-verified record")
    return data


def source_case(root: Path, method: str, indexed: dict, args, library_sha: str) -> dict:
    """Reopen one cohort case and verify the identities shared by every route."""
    case_dir = root / path_key(indexed["id"])
    source = read_archive(case_dir / f"{SOURCE}.n4a", args.core_sdk, args.node)
    wasm = read_archive(case_dir / f"{WASM}.n4a", args.core_sdk, args.node)
    # Node's JSON round trip drops the trailing ".0" of integral binary64 values;
    # the hosts read the exact source dataset bytes.
    data = archive_member(case_dir / f"{SOURCE}.n4a", "dataset.json")
    if (
        sha(data) != source["datasetSha256"]
        or wasm["datasetSha256"] != source["datasetSha256"]
    ):
        raise ValueError(
            f"{case_dir}: dataset member differs from the Core-verified digest"
        )
    dataset = json.loads(data)
    recorded = source["run"]["runtime"]
    if (
        source["run"]["method"] != method
        or source["run"]["mode"] != "in-n4a"
        or recorded["build_profile"] != PORTABLE
        or recorded["native_library_sha256"] != library_sha
        or recorded["library_revision"] != args.revision
        or wasm["run"]["runtime"]["methods_revision"] != args.revision
    ):
        raise ValueError(f"{case_dir}: unexpected portable Python SDK or WASM operand")
    steps = wasm["recipe"]["pipeline"]
    tested = source["recipe"]["pipeline"][0]
    if (
        len(steps) != 2
        or steps[0] != {"class": f"n4m:{method}", "params": tested["params"]}
        or steps[1] != WASM_TERMINAL
    ):
        raise ValueError(f"{case_dir}: the WASM role recipe differs from the cohort")
    fit = np.asarray(dataset["fit"]["x"], dtype="<f8")
    evaluate = np.asarray(dataset["evaluate"]["x"], dtype="<f8")
    y_fit = np.asarray(dataset["fit"]["y"], dtype="<f8")
    direct = next(run for run in indexed["runs"] if run["id"] == DIRECT)
    live = next(run for run in indexed["runs"] if run["id"] == LIVE)
    shared = {"x_fit": digest(fit), "x_evaluate": digest(evaluate)}
    for runtime in (recorded, direct["runtime"], live["runtime"]):
        if runtime["effective_input_raw_f64le_sha256"] != shared:
            raise ValueError(
                f"{case_dir}: the comparators did not use the archived inputs"
            )
    inputs = {"x_train": fit, "y_train": y_fit, "x_eval": evaluate}
    return {
        "method": method,
        "id": indexed["id"],
        "dataset": dataset,
        "dataset_bytes": data,
        "steps": steps,
        "source": source,
        "wasm": wasm,
        "direct": direct,
        "live": live,
        "inputs": {
            "sha256": {key: digest(value) for key, value in inputs.items()},
            "shapes": {key: list(value.shape) for key, value in inputs.items()},
        },
    }


# --------------------------------------------------------------------------- hosts


def host_command(host: str, plan: Path, output: Path, args) -> tuple[list[str], dict]:
    native = str(args.native_library)
    if host == "r":
        env = r_environment(args.native_library, args.r_sdk_source, args.r_sdk_revision)
        command = [
            args.rscript,
            "--vanilla",
            str(DRIVERS / "role_transform.R"),
            str(plan),
        ]
        return command, env
    env = os.environ | {
        "LD_PRELOAD": native,
        "N4M_QUALIFICATION_NATIVE_LIBRARY": native,
    }
    script = (
        f"addpath('{DRIVERS}'); addpath('{args.methods_octave}'); "
        f"role_transform('{plan}', '{output}');"
    )
    command = [
        args.octave,
        "--no-gui",
        "--no-window-system",
        "--norc",
        "--quiet",
        "--eval",
        script,
    ]
    return command, env


def run_host(host: str, work: Path, items: list[tuple[str, Path, Path]], args, options=None) -> dict:
    """Run one fresh host process over (id, dataset, recipe) items."""
    plan = work / f"{host}-plan.json"
    output = work / f"{host}-output.json"
    write_json(
        plan,
        [
            {"id": key, "dataset": str(data), "recipe": str(recipe), **(options or {}).get(key, {})}
            for key, data, recipe in items
        ],
    )
    command, env = host_command(host, plan, output, args)
    child = subprocess.run(
        command, env=env, capture_output=True, text=True, check=False, timeout=7200
    )
    (work / f"{host}.log").write_text(child.stderr, encoding="utf-8")
    if child.returncode:
        raise RuntimeError(
            f"{host}: host exited {child.returncode}: {child.stderr[-3000:]}"
        )
    result = json.loads(child.stdout if host == "r" else output.read_bytes())
    if [row["id"] for row in result["results"]] != [key for key, _, _ in items]:
        raise ValueError(f"{host}: results differ from the planned cases")
    loaded = result["runtime"]["loaded_libn4m"]
    if (
        loaded != str(args.native_library)
        or result["runtime"]["native_sha256"] != args.library_sha
    ):
        raise ValueError(f"{host}: the host did not load exactly the requested libn4m")
    # Archives are staged publicly: keep each verified path's basename next to
    # its exact SHA-256 and leave the machine-specific path to the local summary.
    runtime = result["runtime"]
    result["verified_paths"] = {
        key: runtime[key] for key in LOCAL_PATHS if key in runtime
    }
    for key, path in result["verified_paths"].items():
        runtime[key] = Path(path).name
    return result


def stage(
    work: Path, label: str, host: str, dataset: bytes, steps: list
) -> tuple[Path, Path]:
    directory = work / host / label
    directory.mkdir(parents=True)
    data, recipe = directory / "dataset.json", directory / "recipe.json"
    data.write_bytes(dataset)
    write_json(recipe, {"language": HOSTS[host]["language"], "pipeline": steps})
    if host == "octave":
        # Octave 10.3 jsondecode misrounds long decimals by one ulp, so Octave
        # reads the parsed archive matrices as row-major little-endian binary64.
        # The host digests these inputs; they must equal the archived values.
        parsed = json.loads(dataset)
        for name, part, key in (
            ("x_train", "fit", "x"),
            ("y_train", "fit", "y"),
            ("x_eval", "evaluate", "x"),
        ):
            np.asarray(parsed[part][key], dtype="<f8").tofile(directory / f"{name}.f64")
    return data, recipe


def host_run(host: str, case: dict, result: dict, runtime: dict, args) -> dict:
    """Verify one host result against the archived case and type its spectra.

    A case of the named-axis profile (``input_profile``) keeps the output axis and
    unit that the host states from its fitted Methods state; a case of the positional
    profile has the width its owner states and only the one-based output order; other
    cases are labelled with the archived evaluation axis.
    """
    evaluate = case["dataset"]["evaluate"]
    ids = evaluate["sample_ids"]
    named = case.get("input_profile") == NAMED_AXIS_PROFILE
    positional = case.get("input_profile") == POSITIONAL_PROFILE
    width = len(result["axis"]) if named else case["output_width"] if positional else len(evaluate["axis"])
    if named and (
        not result.get("axis_steps")
        or any(step.get("fit_axis_verified") is not True for step in result["axis_steps"])
        or not isinstance(result.get("axis_unit"), str) or not result["axis_unit"]
    ):
        raise ValueError(f"{host} {case['method']}/{case['id']}: the host did not state a verified output axis")
    if (
        result["effective_input_raw_f64le_sha256"] != case["inputs"]["sha256"]
        or result["effective_input_shapes"] != case["inputs"]["shapes"]
        or result["sample_ids"] != ids
        or result["shape"] != [len(ids), width]
        or [step["method_id"] for step in result["steps"]]
        != [step["class"].removeprefix("n4m:") for step in case["steps"]]
        or [step["role"] for step in result["steps"]] != ["transformer", "regressor"]
        or result["fitted_state_replay_exact"] is not True
    ):
        raise ValueError(
            f"{host} {case['method']}/{case['id']}: host inputs or state differ"
        )
    if positional and result["steps"][0]["n_features_out"] != width:
        raise ValueError(f"{host} {case['method']}/{case['id']}: the owner did not state the archived output width")
    echoes = result.get("numeric_parameters", [{}] * len(case["steps"]))
    for echoed, step in zip(echoes, case["steps"], strict=True):
        if any(float(value) != step["params"][name] for name, value in echoed.items()):
            raise ValueError(
                f"{host} {case['method']}/{case['id']}: parsed parameters differ"
            )
    values = np.asarray([float(value) for value in result["values"]]).reshape(
        len(ids), width
    )
    identity = {
        key: result[key]
        for key in (
            "effective_input_raw_f64le_sha256",
            "effective_input_shapes",
            "fitted_state_replay_exact",
            "terminal_prediction_raw_f64le_sha256",
        )
    }
    if "fitted_envelope_sha256" in result:
        identity["fitted_envelope_sha256"] = result["fitted_envelope_sha256"]
    if positional:
        identity["owner_output_width"] = result["steps"][0]["n_features_out"]
        output = positional_output(case["output_kind"], ids, values)
    elif named:
        identity |= {key: result[key] for key in ("axis_steps", "axis_unit_basis", "axis_defined_by")}
        output = spectra(ids, [float(value) for value in result["axis"]], values,
                         "Methods fitted state (R SDK nirs4all_spectral_axis)")
        output["axis_unit"] = result["axis_unit"]
    else:
        output = spectra(ids, evaluate["axis"], values, "Evaluation axis of the archived input")
    recipe = {"language": HOSTS[host]["language"], "pipeline": case["steps"]}
    if named:
        recipe["inputProfile"] = NAMED_AXIS_PROFILE
    if positional:
        recipe |= {"inputProfile": POSITIONAL_PROFILE, "outputKind": case["output_kind"]}
    return {
        "id": HOSTS[host]["id"],
        "role": "binding",
        "mode": "in-n4a",
        "recipe": recipe,
        "runtime": {
            **runtime,
            **identity,
            "library_revision": args.revision,
            "native_library_sha256": args.library_sha,
            "build_profile": PORTABLE,
            "engine": HOSTS[host]["engine"],
            "semantic_role": HOSTS[host]["semantic_role"],
            # The portable Python SDK archive that supplied the dataset bytes.
            "input_archive_sha256": case["source"]["sha256"],
            "source_archive_sha256": case["source"]["sha256"],
            **({"recipe_archive_sha256": case["wasm"]["sha256"]} if "wasm" in case else {}),
            "source_dataset_sha256": case["source"]["datasetSha256"],
            "scope": SCOPE,
        },
        "outputs": [output],
    }


def annotate(check: dict, case: dict, roles: dict) -> dict:
    """Label both operands' semantic roles and the archives that hold them."""
    archives = {SOURCE: case["source"]["sha256"], WASM: case["wasm"]["sha256"]}
    for side in ("left", "right"):
        check[f"{side}_role"] = roles[check[side]]
        if check[side] in archives:
            check[f"{side}_archive_sha256"] = archives[check[side]]
    if WASM in (check["left"], check["right"]):
        # The Core WASM archive is also the source of the host role recipe.
        check["recipe_archive_sha256"] = archives[WASM]
    return check


def comparisons(case: dict, runs: dict) -> list[dict]:
    """Compare each host run (keyed by host) with the archived and direct operands."""
    roles = {
        **OPERAND_ROLES,
        **{run["id"]: HOSTS[host]["semantic_role"] for host, run in runs.items()},
    }
    operands = {
        **{run["id"]: run for run in runs.values()},
        DIRECT: case["direct"],
        LIVE: case["live"],
        SOURCE: {"outputs": case["source"]["result"]["outputs"]},
        WASM: {"outputs": case["wasm"]["result"]["outputs"]},
    }
    checks = []
    for host, run in runs.items():
        checks += [
            # Same library bytes and owner kernel as the standalone C ABI probe.
            edge(operands, run["id"], DIRECT, f"{host}_vs_standalone", EXACT),
            edge(
                operands,
                run["id"],
                LIVE,
                f"{host}_vs_live_reference",
                REFERENCE_TOLERANCE,
            ),
            edge(operands, run["id"], WASM, f"{host}_vs_core_wasm_sdk", EXACT),
            # The Python SDK stores its spectra in binary32.
            edge(
                operands,
                SOURCE,
                run["id"],
                f"portable_python_sdk_vs_{host}",
                EXACT,
                binary32_right=True,
            ),
        ]
    if len(runs) == 2:
        left, right = runs.values()
        check = edge(operands, left["id"], right["id"], "r_vs_octave", EXACT)
        # Control: both hosts' terminal learners predict the same held-out values.
        check["terminal_prediction_digest_equal"] = (
            left["runtime"]["terminal_prediction_raw_f64le_sha256"]
            == right["runtime"]["terminal_prediction_raw_f64le_sha256"]
        )
        if not check["terminal_prediction_digest_equal"]:
            check["status"] = "fail"
        checks.append(check)
    return [annotate(check, case, roles) for check in checks]


# --------------------------------------------------------------------------- replay


def replay(
    evidence: Path, sealed: list[tuple[str, dict, dict]], work: Path, hosts, args
) -> list:
    """Reopen each sealed host archive and rerun its recipe and dataset in a fresh process."""
    receipts, planned = [], {host: [] for host in hosts}
    for host, case, run in sealed:
        archive = evidence / case["method"] / case["id"] / f"{run['id']}.n4a"
        stored = read_archive(archive, args.core_sdk, args.node)
        data = archive_member(archive, "dataset.json", stored["dataset"])
        recipe = json.loads(archive_member(archive, "recipe.json", stored["recipe"]))
        if (
            json.loads(data) != case["dataset"]
            or stored["run"]["runtime"] != run["runtime"]
            or recipe != run["recipe"]
            or stored["result"]["outputs"] != run["outputs"]
        ):
            raise ValueError(f"{archive}: sealed archive differs from the verified run")
        label = f"{case['method']}--{case['id']}"
        paths = stage(work / "replay", label, host, data, recipe["pipeline"])
        planned[host].append((label, paths, archive, stored, case, run))
    for host, items in planned.items():
        if not items:
            continue
        result = run_host(
            host, work / "replay", [(label, *paths) for label, paths, *_ in items], args
        )
        for row, (_, _, archive, stored, case, run) in zip(
            result["results"], items, strict=True
        ):
            fresh = host_run(host, case, row, result["runtime"], args)
            (saved,) = stored["result"]["outputs"]
            (output,) = fresh["outputs"]
            same = (
                fresh["runtime"] == stored["run"]["runtime"]
                and output["sample_ids"] == saved["sample_ids"]
                and output["axis"] == saved["axis"]
                and np.array_equal(output["values"], saved["values"])
            )
            receipts.append(
                {
                    "archive": str(archive.relative_to(evidence)),
                    "archive_sha256": stored["sha256"],
                    "dataset_sha256": stored["datasetSha256"],
                    "runtime": HOSTS[host]["id"],
                    "max_abs_error": float(
                        np.max(np.abs(np.subtract(output["values"], saved["values"])))
                    ),
                    "status": "pass" if same else "fail",
                }
            )
    return receipts


# --------------------------------------------------------------------------- campaign


def environment(args, hosts: list[str], runtimes: dict, verified: dict) -> dict:
    """Local diagnostics, including the host paths verified in /proc/self/maps."""
    files = {
        "collector": Path(__file__),
        "r_driver": DRIVERS / "role_transform.R",
        "octave_driver": DRIVERS / "role_transform.m",
        "core_sdk": args.core_sdk,
    }
    env = {
        "native_library": str(args.native_library),
        "native_library_sha256": args.library_sha,
        "node": subprocess.check_output([args.node, "--version"], text=True).strip(),
        "numpy": np.__version__,
        "sha256": {name: sha(path.read_bytes()) for name, path in files.items()},
        "host_runtimes": runtimes,
        "host_verified_paths": verified,
    }
    if "r" in hosts:
        env["r"] = {
            "rscript": args.rscript,
            "r_libs": os.environ.get("R_LIBS"),
            "sdk_source": str(args.r_sdk_source),
            "sdk_source_sha256": source_sha256(args.r_sdk_source),
            "sdk_revision": args.r_sdk_revision,
        }
    if "octave" in hosts:
        env["octave"] = {
            "octave": args.octave,
            "octave_home": os.environ.get("OCTAVE_HOME"),
            "methods_octave": str(args.methods_octave),
        }
    return env


def campaign(args) -> int:
    hosts = args.host or list(HOSTS)
    summary = json.loads((args.evidence / "summary.json").read_bytes())
    if (
        summary["revision"] != args.revision
        or summary["environment"]["builds"][PORTABLE]["library_sha256"]
        != args.library_sha
    ):
        raise ValueError("The library is not the frozen portable build of the cohort")
    if "r" in hosts:
        hash_before = source_sha256(args.r_sdk_source)
    args.out.mkdir(parents=True)
    work = args.out / "work"
    cases = []
    for method in sorted(summary["methods"]):
        if args.method and method not in args.method:
            continue
        root = args.evidence / "evidence" / path_key(method)
        index = json.loads((root / "comparison-index.json").read_bytes())
        cases += [
            source_case(root, method, indexed, args, args.library_sha)
            for indexed in index["cases"]
        ]
    if not cases:
        raise ValueError("No cohort cases selected")

    results, runtimes, verified = {}, {}, {}
    for host in hosts:
        items = []
        for case in cases:
            label = f"{case['method']}--{case['id']}"
            items.append(
                (
                    label,
                    *stage(
                        work / "capture",
                        label,
                        host,
                        case["dataset_bytes"],
                        case["steps"],
                    ),
                )
            )
        result = run_host(host, work / "capture", items, args)
        runtimes[host] = result["runtime"]
        verified[host] = result["verified_paths"]
        results[host] = iter(result["results"])

    by_method: dict[str, list[dict]] = {}
    checks, sealed = [], []
    for case in cases:
        runs = {
            host: host_run(host, case, next(results[host]), runtimes[host], args)
            for host in hosts
        }
        case_checks = comparisons(case, runs)
        checks += [
            {"method": case["method"], "case": case["id"], **check}
            for check in case_checks
        ]
        by_method.setdefault(case["method"], []).append(
            {
                "id": case["id"],
                "inputs": case["dataset"],
                "runs": [*runs.values(), case["direct"], case["live"]],
                "comparisons": case_checks,
            }
        )
        sealed += [(host, case, run) for host, run in runs.items()]

    evidence = args.out / "evidence"
    evidence.mkdir()
    for method, method_cases in by_method.items():
        collect(
            {"method_id": method, "cases": method_cases},
            "transform",
            evidence / method,
            args.core_sdk,
            args.node,
            language_nodes={HOSTS[host]["language"]: "0" for host in hosts},
        )
    receipts = replay(evidence, sealed, work, hosts, args)
    if "r" in hosts and source_sha256(args.r_sdk_source) != hash_before:
        raise ValueError("The R SDK source changed during qualification")
    if sha(args.native_library.read_bytes()) != args.library_sha:
        raise ValueError("The Methods library changed during qualification")

    kinds = sorted({check["comparison_kind"] for check in checks})
    result = {
        "schema_version": 1,
        "profile": "matched-spectral-transform-r-octave-hosts-v1",
        "revision": args.revision,
        "source_evidence": str(args.evidence),
        "source_summary_sha256": sha((args.evidence / "summary.json").read_bytes()),
        "environment": environment(args, hosts, runtimes, verified),
        "counts": {
            "methods": len(by_method),
            "cases": len(cases),
            "host_archives": len(sealed),
            "archives_by_host": dict(
                Counter(HOSTS[host]["id"] for host, _, _ in sealed)
            ),
            "comparisons": dict(Counter(check["status"] for check in checks)),
            "comparisons_by_kind": {
                kind: dict(
                    Counter(c["status"] for c in checks if c["comparison_kind"] == kind)
                )
                for kind in kinds
            },
            "replays": dict(Counter(receipt["status"] for receipt in receipts)),
        },
        "max_abs_error_by_kind": {
            kind: max(
                c["max_abs_error"] for c in checks if c["comparison_kind"] == kind
            )
            for kind in kinds
        },
        "methods": {
            method: [case["id"] for case in cases]
            for method, cases in by_method.items()
        },
        "failures": [check for check in checks if check["status"] != "pass"],
        "omissions": OMISSIONS,
        "replays": receipts,
    }
    write_json(args.out / "summary.json", result)
    print(
        json.dumps(
            {key: result[key] for key in ("counts", "max_abs_error_by_kind")}, indent=2
        )
    )
    failed = result["failures"] or any(r["status"] != "pass" for r in receipts)
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence",
        type=Path,
        required=True,
        help="run_matched_transform_routes output directory",
    )
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--host", action="append", choices=list(HOSTS))
    parser.add_argument(
        "--method", action="append", help="Restrict to these catalog IDs"
    )
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--r-sdk-source", type=Path)
    parser.add_argument("--r-sdk-revision")
    parser.add_argument("--octave")
    parser.add_argument("--methods-octave", type=Path, help="Directory holding +n4m")
    args = parser.parse_args()
    hosts = args.host or list(HOSTS)
    if "r" in hosts and (args.r_sdk_source is None or args.r_sdk_revision is None):
        parser.error("The R host needs --r-sdk-source and --r-sdk-revision")
    if "octave" in hosts and (args.octave is None or args.methods_octave is None):
        parser.error("The Octave host needs --octave and --methods-octave")
    args.native_library = args.native_library.resolve(strict=True)
    args.library_sha = sha(args.native_library.read_bytes())
    args.core_sdk = args.core_sdk.resolve(strict=True)
    if args.r_sdk_source is not None:
        args.r_sdk_source = args.r_sdk_source.resolve(strict=True)
    if args.methods_octave is not None:
        args.methods_octave = args.methods_octave.resolve(strict=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
