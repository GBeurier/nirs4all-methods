#!/usr/bin/env python3
"""Check all raw portable stack profiles against their numerical controls."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from pathlib import Path

from scripts.qualify_stack_hosts import HOSTS, TAGS, digest, revision, tagged

ARTIFACT = "portable-stacks/stack-receipts.json"
TOLERANCE = 1e-8

LINEAR = "aom_pop.linear_ridge_stack"
MOMENT = "models.ensembles.moment_stack"
BANK = {
    LINEAR: ("default_strict10", "explicit_tall", "explicit_wide"),
    MOMENT: ("single", "joint"),
}
METHODS = frozenset(BANK)
NATIVE_FILES = {
    "cpp-stack-fit",
    "dag-ml-cli",
    "dag-python.abi3.so",
    "n4m.so",
    "rust-linked-stack-fit",
    "rust-dynamic-stack-fit",
    "dag-wasm/dag_ml_wasm_bg.wasm",
    "dag-wasm/dag_ml_wasm.js",
    "dag-wasm/n4m_controller.mjs",
    "methods-wasm/n4m.wasm",
    "methods-wasm/n4m.js",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def checked_file(record: dict, directory: Path, relative: Path) -> Path:
    path = (directory / relative).resolve(strict=True)
    require(path.is_relative_to(directory), f"{path} lies outside the receipt")
    require(digest(path) == record["sha256"], f"Digest mismatch for {path}")
    return path


def raw_observation(path: Path, method: str, profile: str, host: str) -> dict:
    if method == MOMENT:
        observed = json.loads(path.read_text())
    elif profile == "default_strict10":
        (observed,) = tagged(path, TAGS[2])
    elif host == "wasm":
        (observed,) = [
            raw
            for raw in tagged(path, TAGS[1])
            if raw.get("model") == "linear_ridge_stack"
        ]
    else:
        (entry,) = json.loads(path.read_text())
        observed = entry["observed"]
    if method == MOMENT or profile == "default_strict10":
        route = (
            f"{host}_process"
            if host != "wasm"
            else ("node_wasm" if method == MOMENT else None)
        )
        require(observed.get("route") == route, f"Unexpected raw route for {path}")
    return observed


def verify_refusal(observed: dict, profile: str, host: str) -> None:
    refusal = observed.get("expected_refusal")
    if profile != "joint":
        require(refusal is None, f"Unexpected refusal for {host}/{profile}")
        return
    require(
        refusal is not None
        and refusal.get("operation") == "fit"
        and refusal.get("case") == "reordered response names",
        f"Unexpected refusal case for {host}",
    )
    if host == "wasm":
        raw = json.loads(refusal["message"])
        require(
            raw.get("category") == "runtime"
            and raw.get("code") == "runtime_validation"
            and raw.get("severity") == "error",
            "Wrong WASM joint response status",
        )
        message = raw["message"]
    else:
        require(refusal.get("exit_code") == 1, f"Wrong {host} joint response status")
        message = refusal["message"]
    require(
        "fit targets differ from the declared responses" in message,
        f"Wrong {host} joint response refusal",
    )


def verify_receipt(
    receipt: Path,
    dag: Path,
    methods_revision: str,
    dag_revision: str,
    native_sha256: str,
) -> list[dict]:
    """Recompute the evidence for the 35 admitted observations."""
    if not __debug__:
        raise RuntimeError("Run the qualification verifier with assertions enabled")
    root = receipt.resolve(strict=True).parent
    data = json.loads(receipt.read_text())
    require(data["schema_version"] == 1, "Unsupported stack receipt version")
    require(
        all(
            re.fullmatch(r"[a-f0-9]{40}", commit)
            for commit in (methods_revision, dag_revision)
        ),
        "Expected full Methods and DAG-ML commit IDs",
    )
    require(
        data["runtime_source"] == {"methods": methods_revision, "dag": dag_revision},
        "Stack receipt runtime revisions differ from the release revisions",
    )
    require(
        data["source"]["dag"] == revision(dag), "DAG oracle checkout revision differs"
    )
    sys.path.insert(0, str(dag / "scripts"))
    oracle = importlib.import_module("verify_nested_stack_oracle")
    np = importlib.import_module("numpy")
    artifacts = data["artifacts"]
    require(NATIVE_FILES <= artifacts.keys(), "Missing runtime artifact records")
    (octave,) = [
        name for name in artifacts if name.startswith("n4m_role_pipeline_mex.mex")
    ]
    binding_paths = {
        "n4m.so": Path("r-library/n4m/libs/n4m.so"),
        octave: Path("octave/+n4m") / octave,
    }
    paths = {
        name: checked_file(
            record, root / "artifacts", binding_paths.get(name, Path(name))
        )
        for name, record in artifacts.items()
    }
    (native,) = [path for name, path in paths.items() if name.startswith("libn4m.so.")]
    require(
        digest(native) == native_sha256, "Methods ELF differs from the release artifact"
    )

    commands = json.loads((root / "commands.json").read_text())
    by_command = {item["name"]: item for item in commands}
    require(len(by_command) == len(commands), "Duplicate stack commands")
    expected = {
        (method, profile, host)
        for method, profiles in BANK.items()
        for profile in profiles
        for host in (*HOSTS, "wasm")
    }
    keys = [(row["method"], row["profile"], row["host"]) for row in data["profiles"]]
    require(
        len(keys) == len(expected) and set(keys) == expected,
        "Expected exactly 35 stack cases",
    )
    results = {}
    baseline = {}
    seen_commands = {"methods-runtime-identity", "dag-runtime-identity"}
    for row in sorted(data["profiles"], key=lambda item: item["host"] != "cpp"):
        method, profile, host = row["method"], row["profile"], row["host"]
        command_name = (
            f"{host}-moment-{profile}"
            if method == MOMENT
            else f"{host}-bank"
            if profile == "default_strict10"
            else f"{host}-{profile}"
        )
        seen_commands.add(command_name)
        command = by_command[command_name]
        require(command["exit"] == 0, f"{command_name} failed")
        require(
            command["host"] == (None if host == "wasm" else host),
            f"Wrong host for {command_name}",
        )
        log = checked_file(command["log"], root / "logs", Path(command_name + ".log"))
        require(log.name == command_name + ".log", f"Wrong log for {command_name}")
        if host == "wasm":
            require(
                all(
                    any(
                        Path(arg).parts[-2:] == ("artifacts", folder)
                        for arg in command["argv"]
                    )
                    for folder in ("dag-wasm", "methods-wasm")
                ),
                "WASM command did not use the captured runtimes",
            )
        else:
            require(
                artifacts["dag-ml-cli"]["path"] in command["argv"],
                f"Wrong DAG executable for {command_name}",
            )
        original_raw = Path(row["raw"]["path"])
        relative_raw = (
            Path("logs") / original_raw.name
            if original_raw.suffix == ".log"
            else Path(original_raw.name)
        )
        raw = checked_file(row["raw"], root, relative_raw)
        require(
            raw == log
            if raw.suffix == ".log"
            else str(original_raw) in command["argv"],
            f"Wrong raw output for {command_name}",
        )
        observed = raw_observation(raw, method, profile, host)
        require(observed == row["observed"], f"Embedded observation differs from {raw}")
        verify_refusal(observed, profile, host)
        if profile == "default_strict10":
            reference = oracle.verify_full_default_bank(observed)
        elif method == MOMENT:
            expected_responses = ["y"] if profile == "single" else ["y", "y_aux"]
            require(
                observed["responses"] == expected_responses,
                f"Wrong response IDs for {command_name}",
            )
            reference = oracle.verify_full_moment(observed)
            calibration = observed["selection"]["calibration"]
            expected_predictions = (
                oracle.Ridge(alpha=1e-6, solver="svd")
                .fit(
                    calibration["features"]["values"], calibration["targets"]["values"]
                )
                .predict(observed["base_heldout"])
            )
            np.testing.assert_allclose(
                np.asarray(observed["q_prediction"]).ravel(),
                expected_predictions.ravel(),
                atol=TOLERANCE,
                rtol=0,
            )
        else:
            width = 6 if profile == "explicit_tall" else 18
            require(
                len(observed["x_train"][0]) == width
                and observed["model"] == "linear_ridge_stack",
                f"Wrong explicit Ridge fixture for {command_name}",
            )
            reference = {}
            reference["max_abs_errors"] = oracle.verify(observed, reference)
        if host == "cpp":
            baseline[profile] = observed
        control = baseline[profile]
        for field in ("x_train", "q_raw"):
            np.testing.assert_allclose(
                np.asarray(observed[field]).ravel(),
                np.asarray(control[field]).ravel(),
                atol=1e-13,
                rtol=0,
                err_msg=f"{command_name}: {field}",
            )
        calibration = (
            observed.get("calibration") or observed["selection"]["calibration"]
        )
        native_calibration = (
            control.get("calibration") or control["selection"]["calibration"]
        )
        for field in ("sample_ids", "columns"):
            require(
                calibration["features"][field] == native_calibration["features"][field],
                f"{command_name}: wrong OOF {field}",
            )
        require(
            calibration["targets"] == native_calibration["targets"],
            f"{command_name}: wrong OOF target labels or values",
        )
        pairs = {
            "heldout": (observed["q_prediction"], control["q_prediction"]),
            "oof": (
                calibration["features"]["values"],
                native_calibration["features"]["values"],
            ),
        }
        if "base_heldout" in control:
            pairs["base_heldout"] = (observed["base_heldout"], control["base_heldout"])
        deltas = {}
        for field, (actual, expected_values) in pairs.items():
            actual_values = np.asarray(actual).ravel()
            expected_values = np.asarray(expected_values).ravel()
            np.testing.assert_allclose(
                actual_values,
                expected_values,
                atol=TOLERANCE,
                rtol=0,
                err_msg=f"{command_name}: {field}",
            )
            deltas[field] = float(np.max(np.abs(actual_values - expected_values)))
        scenario = results.setdefault(
            (method, profile),
            {
                "method": method,
                "profile": profile,
                "tolerance": TOLERANCE,
                "hosts": [],
            },
        )
        scenario["hosts"].append(
            {
                "host": host,
                "max_abs_delta_vs_cpp": deltas["heldout"],
                "output_deltas_vs_cpp": deltas,
                "max_abs_errors": reference["max_abs_errors"],
                **(
                    {"expected_refusal": observed["expected_refusal"]}
                    if profile == "joint"
                    else {}
                ),
            }
        )
        if host == "cpp":
            errors = reference["max_abs_errors"]
            if method == MOMENT:
                scenario["native_control"] = {
                    "label": "Standalone public MomentStack and independent scikit-learn SVD meta Ridge",
                    "max_abs_delta": errors["heldout"],
                    "independent_meta_max_abs_delta": float(
                        np.max(
                            np.abs(
                                np.asarray(observed["q_prediction"]).ravel()
                                - expected_predictions.ravel()
                            )
                        )
                    ),
                }
            else:
                scenario["native_control"] = {
                    "label": "NumPy/SciPy and scikit-learn fits",
                    "max_abs_delta": errors.get(
                        "sklearn_heldout", errors.get("heldout")
                    ),
                }
    require(set(by_command) == seen_commands, "Unexpected or missing stack commands")
    for name in ("methods-runtime-identity", "dag-runtime-identity"):
        require(by_command[name]["exit"] == 0, f"{name} failed")
        log = checked_file(by_command[name]["log"], root / "logs", Path(f"{name}.log"))
        if name == "methods-runtime-identity":
            require(
                json.loads(log.read_text().splitlines()[-1])["revision"]
                == methods_revision,
                "Wrong Methods ELF stamp",
            )
    return list(results.values())


def verify_report(
    path: Path,
    methods_revision: str,
    native_sha256: str,
    *,
    dag: Path | None = None,
    dag_revision: str | None = None,
) -> dict:
    """Verify a receipt against release-owner runtime IDs and return a summary."""
    checkout = dag or os.environ.get("N4M_STACK_DAG_CHECKOUT")
    expected = dag_revision or os.environ.get("N4M_STACK_DAG_REVISION")
    if not checkout or not expected:
        raise ValueError("Supply the release DAG checkout and exact runtime revision")
    return {
        "sha256": digest(path),
        "scenarios": verify_receipt(
            Path(path),
            Path(checkout).resolve(),
            methods_revision,
            expected,
            native_sha256,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--dag", type=Path, required=True)
    parser.add_argument("--methods-revision", required=True)
    parser.add_argument("--dag-revision", required=True)
    parser.add_argument("--native-sha256", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            verify_report(
                args.receipt,
                args.methods_revision,
                args.native_sha256,
                dag=args.dag,
                dag_revision=args.dag_revision,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
