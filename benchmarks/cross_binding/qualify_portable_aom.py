# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify the measured cross-host release evidence for the two named AOM recipes."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import re
from itertools import product
from pathlib import Path

from benchmarks.cross_binding.pipeline_qualification import (
    IN_N4A_SDK_ENGINES,
    read_archive,
    write_json,
)

METHODS = (
    "aom_pop.aom_chain_screen_refit",
    "aom_pop.aom_staged_chain_campaign",
)
ARTIFACT = "portable-aom/named-portable-aom-v1.json"
PROFILES = ((39, 12, "cv"), (39, 12, "gcv_proxy"), (24, 35, "cv"))
SCOPES = tuple(product(METHODS, PROFILES))
ABI_ROUTES = {
    "cpp": "c.json",
    "r": "r.json",
    "octave": "octave.json",
    "js_wasm": "wasm.json",
}
CORE_TOLERANCE = 1e-10
RUST_RUNS = ("linked", "dynamic")
ROUTES = ("cpp", "python", "r", "octave", "js_wasm", "rust_linked", "rust_dynamic")


def read_json(path: Path):
    return json.loads(path.read_bytes())


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def verify_artifact(root: Path, entry: dict) -> Path:
    path = (root / entry["path"]).resolve()
    require(sha256(path) == entry["sha256"], f"Artifact digest differs: {path}")
    return path


def verify_linkage(entry: dict, expected: dict):
    paths = {}
    for value in entry["dependencies"]:
        library, path = value.split(" => ", 1)
        paths[library] = Path(path.rsplit(" (", 1)[0]).resolve()
    require(paths == expected, f"Reported runtime linkage differs: {paths}")


def verify_provenance(
    root: Path, native_library: Path, methods_revision: str, dag_revision: str
) -> dict:
    receipt = read_json(root / "runtime-provenance.json")
    for revision in (
        methods_revision,
        dag_revision,
        receipt["dag_qualification_source_revision"],
        receipt["methods_sdk_runner_revision"],
    ):
        require(
            bool(re.fullmatch(r"[a-f0-9]{40}", revision)),
            f"Invalid source revision {revision}",
        )
    require(receipt["dag_native_code_revision"] == dag_revision, "DAG revision differs")
    native = receipt["methods_shared"]
    wasm = receipt["methods_wasm"]
    abi = wasm["abi"]
    require(
        native["revision"] == wasm["revision"] == methods_revision
        and native["version"] == wasm["version"]
        and len(abi) == 3
        and all(type(value) is int and value >= 0 for value in abi),
        "Native and WASM Methods identities differ",
    )
    library = verify_artifact(root, native)
    selected_library = native_library.resolve(strict=True)
    require(
        selected_library == library or sha256(selected_library) == native["sha256"],
        "Selected Methods shared library differs from the measured artifact",
    )
    n4m = ctypes.CDLL(str(selected_library))
    for symbol, expected in (
        ("n4m_get_git_revision", methods_revision),
        ("n4m_get_version_string", native["version"]),
    ):
        action = getattr(n4m, symbol)
        action.argtypes = []
        action.restype = ctypes.c_char_p
        require(
            action().decode("ascii") == expected, f"Native Methods {symbol} differs"
        )
    require(
        [
            getattr(n4m, f"n4m_get_abi_version_{part}")()
            for part in ("major", "minor", "patch")
        ]
        == abi,
        "Native Methods ABI differs",
    )
    verify_artifact(root, wasm)
    reported_wasm = read_json(root / "methods-wasm-runtime.json")
    require(
        all(
            reported_wasm[key] == wasm[key]
            for key in ("abi", "version", "revision", "node")
        ),
        "WASM runtime observation differs from artifact identity",
    )
    dag = receipt["dag"]
    dag_artifacts = {name: verify_artifact(root, entry) for name, entry in dag.items()}
    dag_library = dag_artifacts["c_library"]
    for route, dependencies in {
        "c": {"libn4m.so.2": library, "libdag_ml_capi.so": dag_library},
        "r": {"libn4m.so.2": library},
        "octave_methods_procedure": {"libn4m.so.2": library},
        "octave_methods_fixed_fit": {"libn4m.so.2": library},
        "octave_dag": {"libdag_ml_capi.so": dag_library},
    }.items():
        entry = receipt["host_linkage"][route]
        verify_artifact(root, entry["host"])
        verify_linkage(entry, dependencies)
    return receipt


def scenario_id(profile: tuple[int, int, str]) -> str:
    n, p, screening = profile
    return f"public-{n}x{p}-{screening}-v1"


def fixture_key(row: dict) -> tuple:
    request = row["request"]
    shape = (len(row["x"]), len(row["x"][0]))
    stages = request["stages"]
    method = request["method_id"]
    expected_stages = ("only",) if method == METHODS[0] else ("first", "second")
    require(
        tuple(stage["id"] for stage in stages) == expected_stages,
        f"{method}: unexpected stages",
    )
    modes = {stage["pls_score_mode"] for stage in stages}
    require(len(modes) == 1, f"{method}: expected one common screening mode")
    return method, (*shape, modes.pop())


def report_key(row: dict) -> tuple:
    stages = tuple(row["stages"])
    require(
        stages in {("only",), ("first", "second")}, "Unexpected staged execution scope"
    )
    require(
        len(row["screening"]) == len(stages) and len(set(row["screening"])) == 1,
        "Unexpected staged screening modes",
    )
    return METHODS[len(stages) - 1], (*row["shape"], row["screening"][0])


def by_scope(rows: list, key, label: str) -> dict:
    indexed = {}
    for row in rows:
        identity = key(row)
        require(
            identity in SCOPES and identity not in indexed,
            f"{label}: unexpected or duplicate {identity}",
        )
        indexed[identity] = row
    require(
        set(indexed) == set(SCOPES), f"{label}: missing {set(SCOPES) - set(indexed)}"
    )
    return indexed


def numeric_delta(left, right) -> float:
    require(
        type(left) in {int, float}
        and type(right) in {int, float}
        and math.isfinite(left)
        and math.isfinite(right),
        "Nonfinite or missing numeric observation",
    )
    return abs(left - right)


def score_delta(observed: list, reference: list) -> float:
    ids = [row["candidate_id"] for row in observed]
    require(
        ids
        and len(set(ids)) == len(ids)
        and ids == [row["candidate_id"] for row in reference],
        "Ordered candidate IDs differ or are empty",
    )
    return max(
        numeric_delta(a["loss"], b["loss"])
        for a, b in zip(observed, reference, strict=True)
    )


def prediction_values(rows: list) -> list:
    values = []
    for row in rows:
        if isinstance(row, list):
            (row,) = row
        values.append(row)
    return values


def observed_output(outcome: dict, predictions: list) -> dict:
    scores = outcome["exact_scores"]
    winner = outcome["winner"]
    if isinstance(winner, str):
        require(
            bool(scores) and scores[0]["candidate_id"] == winner,
            "Winner differs from first exact result",
        )
        winner = scores[0]
    return {
        "fold_set_fingerprint": outcome["fold_set_fingerprint"],
        "screens": outcome["screens"]
        if "screens" in outcome
        else outcome["screen_retention"],
        "exact_scores": scores,
        "winner": winner,
        "predictions": prediction_values(predictions),
    }


def compare(observed: dict, reference: dict) -> dict:
    """Compare raw ordered scores, fold identity and a scalar prediction for each held-out row."""
    require(
        bool(re.fullmatch(r"[a-f0-9]{64}", reference["fold_set_fingerprint"]))
        and observed["fold_set_fingerprint"] == reference["fold_set_fingerprint"],
        "Fit fold-set identity differs",
    )
    observed_screens, reference_screens = observed["screens"], reference["screens"]
    require(
        bool(observed_screens) and len(observed_screens) == len(reference_screens),
        "Screening stages differ",
    )
    screen_deltas = []
    for got, expected in zip(observed_screens, reference_screens, strict=True):
        require(
            got["stage_id"] == expected["stage_id"]
            and got["groups"].keys() == expected["groups"].keys(),
            "Screening stage or retained groups differ",
        )
        screen_deltas.append(
            max(
                score_delta(got["global"], expected["global"]),
                *(
                    score_delta(got["groups"][group], rows)
                    for group, rows in expected["groups"].items()
                ),
            )
        )
    for outcome in (observed, reference):
        require(
            outcome["winner"] == outcome["exact_scores"][0],
            "Winner differs from first exact result",
        )
    require(
        bool(observed["predictions"])
        and len(observed["predictions"]) == len(reference["predictions"]),
        "Held-out prediction shape differs",
    )
    deltas = {
        "screen_loss_max_abs": max(screen_deltas),
        "exact_loss_max_abs": score_delta(
            observed["exact_scores"], reference["exact_scores"]
        ),
        "heldout_prediction_max_abs": max(
            numeric_delta(a, b)
            for a, b in zip(
                observed["predictions"], reference["predictions"], strict=True
            )
        ),
    }
    require(
        max(deltas.values()) <= CORE_TOLERANCE,
        f"Measured comparison exceeds {CORE_TOLERANCE}: {deltas}",
    )
    return deltas


def verify_receipt(root: Path, provenance: dict, name: str) -> dict | list:
    path = verify_artifact(root, provenance["observations"][name])
    require(path == (root / name).resolve(), f"Unexpected observation path: {path}")
    return read_json(path)


def cpp_cases(root: Path, fixtures: list) -> dict:
    cases = []
    for path in sorted((root / "c-cases").glob("case-*/request.json")):
        directory = path.parent
        executed = fixtures[int(directory.name.split("-")[-1])]
        require(read_json(path) == executed["request"], "C++ request differs from Core lowering")
        cases.append(
            {
                **read_json(directory / "aom_calibration.json"),
                "request": executed["recipe"],
                "holdout": read_json(directory / "aom_holdout.json"),
                "outcome": read_json(directory / "outcome.json"),
                "predictions": read_json(directory / "predictions.json"),
            }
        )
    return by_scope(cases, fixture_key, "C++ executed requests and results")


def scope_metadata(key: tuple, reference: dict) -> dict:
    method, profile = key
    rows, columns, screening = profile
    return {
        "method": method,
        "scenario": scenario_id(profile),
        "shape": [rows, columns],
        "screening": screening,
        "stages": [stage["id"] for stage in reference["request"]["stages"]],
        "heldout_rows": len(reference["holdout"]),
    }


def raw_comparison(data: dict, reference: dict) -> dict:
    output = observed_output(data["outcome"], data["predictions"])
    baseline = observed_output(reference["outcome"], reference["predictions"])
    require(
        len(baseline["predictions"]) == len(reference["holdout"]),
        "Missing reference predictions",
    )
    require(
        [screen["stage_id"] for screen in baseline["screens"]]
        == [stage["id"] for stage in reference["request"]["stages"]],
        "Reference stage scope differs",
    )
    return {"observed": output, "comparison": compare(output, baseline)}


def verify_sdk_case(
    root: Path,
    key: tuple,
    fixture: dict,
    provenance: dict,
    core_sdk: Path,
    node: str,
) -> dict:
    method, profile = key
    scenario = scenario_id(profile)
    directory = root / "sdk-archives" / method / scenario
    records = []
    for role, entrypoint in (
        ("binding", "nirs4all.run"),
        ("reference", "dag_ml.execute_staged_selection_json"),
    ):
        archive = read_archive(directory / f"python-{role}.n4a", core_sdk, node)
        metadata = archive["run"]
        require(
            (
                metadata["method"],
                metadata["scenario"],
                metadata["role"],
                metadata["mode"],
            )
            == (method, scenario, role, "in-n4a"),
            f"{directory}: unexpected SDK archive route",
        )
        runtime = metadata["runtime"]
        native, wasm = provenance["methods_shared"], provenance["methods_wasm"]
        require(
            runtime["library_revision"] == native["revision"]
            and runtime["native_library_sha256"] == native["sha256"]
            and runtime["methods_version"] == native["version"]
            and runtime["abi_version"] == wasm["abi"]
            and runtime["dag_git_commit"] == provenance["dag_native_code_revision"]
            and runtime["dag_binding_sha256"]
            == provenance["dag"]["python_extension"]["sha256"]
            and runtime["qualification_git_commit"]
            == provenance["methods_sdk_runner_revision"]
            and runtime["qualification_source_dirty"] is False
            and runtime["entrypoint"] == entrypoint,
            f"{directory}: SDK runtime differs from measured identity",
        )
        recipe, dataset = archive["recipe"], archive["dataset"]
        (learner,) = recipe["pipeline"]
        require(
            learner["method"] == method
            and learner["params"]["request"] == fixture["request"]
            and recipe["language"] == "Python"
            and recipe["compute_dtype"] == "float64"
            and dataset["fit"]["sample_ids"] == fixture["calibration_ids"]
            and dataset["fit"]["x"] == fixture["x"]
            and prediction_values(dataset["fit"]["y"]) == fixture["y"]
            and dataset["evaluate"]["x"] == fixture["holdout"],
            f"{directory}: SDK archive inputs differ from its sealed fixture",
        )
        if role == "binding":
            require(
                runtime["sdk_source_dirty"] is False
                and runtime["engine_receipt"]["engine"] in IN_N4A_SDK_ENGINES
                and runtime["engine_receipt"].get("execution_profile") == "strict"
                and runtime.get("execution_engine") == runtime["engine_receipt"]["engine"],
                f"{directory}: missing strict DAG-ML or native SDK execution",
            )
        (output,) = archive["result"]["outputs"]
        require(
            output["name"] == "prediction"
            and output["sample_ids"] == dataset["evaluate"]["sample_ids"]
            and len(set(output["sample_ids"])) == len(fixture["holdout"]),
            f"{directory}: held-out SDK identities differ",
        )
        records.append(
            (
                archive,
                observed_output(
                    archive["result"]["metrics"]["campaign"], output["values"]
                ),
            )
        )
    (binding, left), (reference, right) = records
    require(
        binding["datasetSha256"] == reference["datasetSha256"],
        f"{directory}: SDK datasets differ",
    )
    archived_fixture = observed_output(fixture["outcome"], fixture["predictions"])
    return {
        "observed": left,
        "comparison": compare(left, right),
        "sdk_control": right,
        "sdk_control_comparison": compare(right, archived_fixture),
        "binding_archive_sha256": binding["sha256"],
        "reference_archive_sha256": reference["sha256"],
        "dataset_sha256": binding["datasetSha256"],
        "sample_ids": binding["dataset"]["evaluate"]["sample_ids"],
        "runtime": binding["run"]["runtime"],
    }


def verify_rust(root: Path, provenance: dict) -> tuple[dict, dict]:
    receipt = read_json(root / "rust-runtime-provenance.json")
    native = provenance["methods_shared"]
    rust_native = receipt["methods_shared"]
    require(
        all(
            rust_native[key] == native[key] for key in ("sha256", "revision", "version")
        )
        and receipt["dag_native_code_revision"]
        == provenance["dag_native_code_revision"],
        "Rust runtime differs from the measured Methods or DAG identity",
    )
    library = verify_artifact(root, rust_native)
    fixture = receipt["fixture"]
    require(
        fixture["sha256"] == provenance["observations"]["fixture.json"]["sha256"],
        "Rust input fixture differs from the native campaign",
    )
    verify_artifact(root, fixture)
    outcomes = {}
    for kind in RUST_RUNS:
        run = receipt["rust"][kind]
        verify_artifact(root, run["executable"])
        linkage = verify_artifact(root, run["linkage"]).read_text(encoding="utf-8")
        loaded = {
            Path(path.strip()).resolve()
            for path in re.findall(
                r"calling init: (.+/libn4m\.so(?:\.[\d.]+)?)$", linkage, re.MULTILINE
            )
        }
        require(loaded == {library}, f"Rust {kind} loaded Methods runtime differs")
        outcomes[kind] = by_scope(
            read_json(verify_artifact(root, run["observations"])),
            lambda row: (row["method"], (*row["shape"], row["screening"])),
            f"Rust {kind}",
        )
    return outcomes, receipt


def qualify(
    root: Path,
    rust_root: Path,
    native_library: Path,
    core_sdk: Path,
    node: str,
    methods_revision: str,
    dag_revision: str,
) -> dict:
    """Verify all 42 named workflow cells, preserving raw evidence and numerical deltas."""
    provenance = verify_provenance(root, native_library, methods_revision, dag_revision)
    paths = {
        **ABI_ROUTES,
        "python": "fixture.json",
        "reference": "reference.json",
        "sdk-fixture": "sdk-fixture.json",
    }
    indexed = {
        label: by_scope(
            verify_receipt(root, provenance, name),
            report_key if label in ABI_ROUTES else fixture_key,
            label,
        )
        for label, name in paths.items()
    }
    lowered = verify_receipt(root, provenance, "host-fixture.json")
    original = verify_receipt(root, provenance, "fixture.json")
    require(
        len(lowered) == len(original)
        and all(
            {**public, "request": host["request"], "recipe": public["request"]} == host
            for host, public in zip(lowered, original, strict=True)
        ),
        "Core host inputs differ from the original AOM fixtures",
    )
    cpp = cpp_cases(root, lowered)
    rust, rust_provenance = verify_rust(rust_root, provenance)
    rows = []
    reference_cases = []
    sdk_rows = []
    for key in SCOPES:
        baseline = indexed["reference"][key]
        python = indexed["python"][key]
        require(
            all(
                python[field] == baseline[field]
                for field in ("request", "calibration_ids", "x", "y", "holdout")
            ),
            f"{key}: Python and independent control datasets differ",
        )
        scope = scope_metadata(key, baseline)
        reference_cases.append(
            {**scope, **observed_output(baseline["outcome"], baseline["predictions"])}
        )
        sdk_rows.append(
            {
                **scope,
                "route": "python_sdk",
                "status": "pass",
                **verify_sdk_case(
                    root, key, indexed["sdk-fixture"][key], provenance, core_sdk, node
                ),
            }
        )
        for route in ROUTES:
            try:
                if route.startswith("rust_"):
                    build = route.removeprefix("rust_")
                    actual = rust[build][key]
                    require(
                        actual["stages"] == len(scope["stages"]),
                        "Rust stage count differs",
                    )
                    result = raw_comparison(actual, baseline)
                else:
                    actual = indexed[route][key]
                    if route in ABI_ROUTES:
                        require(
                            actual["stages"] == scope["stages"]
                            and actual["retained"]
                            == [
                                score["candidate_id"]
                                for score in actual["exact_scores"]
                            ],
                            "Reported stage or exact retained candidate order differs",
                        )
                        actual = {
                            "outcome": actual,
                            "predictions": actual["predictions"],
                        }
                    if route == "cpp":
                        case = cpp[key]
                        require(
                            all(
                                case[field] == baseline[field]
                                for field in (
                                    "request",
                                    "calibration_ids",
                                    "x",
                                    "y",
                                    "holdout",
                                )
                            )
                            and observed_output(case["outcome"], case["predictions"])
                            == observed_output(
                                actual["outcome"], actual["predictions"]
                            ),
                            "C++ executed request, dataset, or raw result differs",
                        )
                    result = raw_comparison(actual, baseline)
                rows.append({**scope, "route": route, "status": "pass", **result})
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(
                    f"{scope['method']}/{scope['scenario']}/{route}: {error}"
                ) from error
    return {
        "schema_version": 1,
        "status": "pass",
        "profile_id": "named-portable-aom-v1",
        "routes": list(ROUTES),
        "cell_count": len(rows),
        "methods_revision": methods_revision,
        "dag_revision": dag_revision,
        "absolute_tolerance": CORE_TOLERANCE,
        "rows": rows,
        "sdk_rows": sdk_rows,
        "total_observation_count": len(rows) + len(sdk_rows),
        "reference_cases": reference_cases,
        "provenance": provenance,
        "rust_provenance": rust_provenance,
        "reference_scope": {
            "native": "same binary64 calibration rows, fold set, stages and held-out rows as the independent control",
            "python_sdk": "same SDK-sealed calibration rows, fold set, stages and held-out rows as the standalone owner control",
            "excluded": [
                "wide gcv_proxy",
                "checkpoint and resume",
                "named scale grids",
                "offline audit",
                "backend controls",
            ],
        },
    }


def verify_report(path: Path, revision: str, native_sha256: str) -> dict:
    """Recheck the normalized report against the qualified native build and raw observations."""
    report = read_json(path)
    provenance = report["provenance"]
    native = provenance["methods_shared"]
    require(
        report["schema_version"] == 1 and report["profile_id"] == "named-portable-aom-v1"
        and report["status"] == "pass" and report["methods_revision"] == native["revision"] == revision
        and native["sha256"] == native_sha256
        and report["dag_revision"] == provenance["dag_native_code_revision"]
        and re.fullmatch(r"[a-f0-9]{40}", report["dag_revision"])
        and report["absolute_tolerance"] == CORE_TOLERANCE,
        "Portable workflow report does not match the qualified Methods build",
    )
    def raw_rows(name, receipt):
        source = path.parent / name
        require(sha256(source) == receipt["sha256"], f"Changed workflow observations in {name}")
        return read_json(source)

    def indexed_observations(name, route):
        rows = raw_rows(name, provenance["observations"][name])
        return by_scope(rows, report_key if route in ABI_ROUTES else fixture_key, route)

    references = indexed_observations("reference.json", "reference")
    raw_routes = {route: indexed_observations(name, route) for route, name in {
        **ABI_ROUTES, "python": "fixture.json",
    }.items()}
    for mode in RUST_RUNS:
        route = f"rust_{mode}"
        binary = report["rust_provenance"]["rust"][mode]
        entries = raw_rows(f"rust-{mode}.json", binary["observations"])
        raw_routes[route] = by_scope(
            entries, lambda row: (row["method"], (*row["shape"], row["screening"])), route,
        )

    expected = {(method, scenario_id(profile)) for method, profile in SCOPES}
    controls = {(row["method"], row["scenario"]): row for row in report["reference_cases"]}
    require(controls.keys() == expected and len(controls) == len(report["reference_cases"]),
            "Incomplete original-workflow controls")
    seen = set()
    native_outputs = {(row["method"], row["scenario"]): row["observed"]
                      for row in report["rows"] if row["route"] == "cpp"}
    for row in report["rows"]:
        key = (row["method"], row["scenario"])
        cell = (*key, row["route"])
        control = controls[key]
        scope = (row["method"], (*row["shape"], row["screening"]))
        reference = references[scope]
        raw = raw_routes[row["route"]][scope]
        require(
            cell not in seen and row["status"] == "pass" and row["heldout_rows"] == control["heldout_rows"]
            and key[1] == scenario_id(scope[1])
            and all(row[name] == value == control[name] for name, value in scope_metadata(scope, reference).items())
            and all(control[name] == value for name, value in
                    observed_output(reference["outcome"], reference["predictions"]).items())
            and observed_output(raw.get("outcome", raw), raw["predictions"]) == row["observed"]
            and len(row["observed"]["predictions"]) == control["heldout_rows"]
            and compare(row["observed"], control) == row["comparison"],
            f"Invalid portable workflow result {cell}",
        )
        compare(row["observed"], native_outputs[key])
        seen.add(cell)
    require(seen == {(*key, route) for key in expected for route in ROUTES}
            and len(seen) == report["cell_count"], "Incomplete portable workflow binding coverage")
    sdk = indexed_observations("sdk-fixture.json", "sdk-fixture")
    sdk_seen = set()
    for row in report["sdk_rows"]:
        scope = (row["method"], (*row["shape"], row["screening"]))
        source = sdk[scope]
        case = (row["method"], scenario_id(scope[1]))
        archive = path.parent / "sdk-archives" / case[0] / case[1]
        require(
            case not in sdk_seen and row["scenario"] == case[1]
            and row["route"] == "python_sdk" and row["status"] == "pass"
            and row["runtime"]["library_revision"] == revision
            and row["runtime"]["native_library_sha256"] == native_sha256
            and row["runtime"]["dag_binding_sha256"] == provenance["dag"]["python_extension"]["sha256"]
            and compare(row["observed"], row["sdk_control"]) == row["comparison"]
            and compare(row["sdk_control"], observed_output(source["outcome"], source["predictions"]))
                == row["sdk_control_comparison"]
            and sha256(archive / "python-binding.n4a") == row["binding_archive_sha256"]
            and sha256(archive / "python-reference.n4a") == row["reference_archive_sha256"],
            f"Invalid or changed SDK workflow result {case}",
        )
        sdk_seen.add(case)
    require(sdk_seen == expected and report["total_observation_count"] == len(seen) + len(sdk_seen),
            "Incomplete portable workflow SDK coverage")
    return {"sha256": sha256(path), "cell_count": len(seen), "dag_revision": report["dag_revision"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--rust-artifacts", required=True, type=Path)
    parser.add_argument("--native-library", required=True, type=Path)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--methods-revision", required=True)
    parser.add_argument("--dag-revision", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    evidence = qualify(
        args.artifacts,
        args.rust_artifacts,
        args.native_library,
        args.core_sdk,
        args.node,
        args.methods_revision,
        args.dag_revision,
    )
    if args.out.exists():
        raise FileExistsError(args.out)
    write_json(args.out, evidence)


if __name__ == "__main__":
    main()
