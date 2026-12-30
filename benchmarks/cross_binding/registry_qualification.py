# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Complete live registry rows with a catalogue primary or a tested Original route."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.qualify_predict import REPO, digest, store_array
from benchmarks.cross_binding.registry_primary import (
    FIELDS,
    RECORDED,
    fields,
    lane,
    measure,
)
from benchmarks.cross_binding.replay_evidence import read_output

ANALYTIC = "bindings/python/tests/test_catalog_analytic_profiles.py::"
ORIGINAL = {
    "pso_select": "benchmarks/cross_binding/tests/test_qualify_selector_published.py::test_pso_minimum_size_repair",
    "boosting_pls": "bindings/python/tests/test_s17a_analytic_witnesses.py::test_boosting_pls_geometric_shrinkage_on_an_exact_rank_one_design",
    "variable_select_coef": ANALYTIC
    + "test_variable_select_one_component[coefficient]",
    "variable_select_sr": ANALYTIC
    + "test_variable_select_one_component[selectivity_ratio]",
    "scars_select": ANALYTIC
    + "test_scars_stability_and_fold_error_with_recorded_draws",
    "emcuve_select": "bindings/python/tests/test_emcuve.py::test_emcuve_members_vote_on_their_own_calibration_subsets",
}
ROUTES = RECORDED | FIELDS.keys() | ORIGINAL.keys()
DISCRETE = {
    "selected",
    "variable_order",
    "sorted_variables",
    "interval_rank",
    "variable_rank",
    "retained_counts",
    "best_step",
    "components_by_step",
    "n_intervals_by_iteration",
    "n_variables_by_iteration",
    "selected_indices_min_set",
    "remaining_per_round",
    "round_variables",
}
DRAW_METHODS = RECORDED | {"uve_select", "st_select"}
NATIVE = "registry_pls4all"
VERSIONS = {
    "robust_pls": {"chemometrics": "1.4.4"},
    "continuum_regression": {"JICO": "0.1"},
    "n_pls": {"octave": "10.3.0", "nway_toolbox": "3.5"},
    "vip_spa_select": {"auswahl": "0.9.0", "scikit-learn": "1.4.2", "numpy": "1.26.4"},
    "randomization_select": {"scipy": "1.11.4", "scikit-learn": "1.4.2"},
    "interval_select": {"mdatools": "0.15.0"},
    "bipls_select": {"mdatools": "0.15.0"},
    **{
        m + "_select": {"plsVarSel": "0.10.0"}
        for m in ("st", "wvc", "uve", "bve", "rep", "ipw", "shaving", "t2")
    },
}


def equation_tests():
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "equations.xml"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                f"--junitxml={report}",
                *ORIGINAL.values(),
            ],
            cwd=REPO,
            check=True,
        )
        passed = sorted(
            case.attrib["name"]
            for case in ET.parse(report).iter("testcase")
            if not len(case)
        )
        if passed != sorted(node.split("::")[-1] for node in ORIGINAL.values()):
            raise ValueError("Original equation tests skipped or incomplete")
    return dict(ORIGINAL)


def inputs(root, row):
    scenario = row["scenario"]
    x, y = (read_output(root, scenario["inputs"][key]) for key in ("X", "Y"))
    return (
        x,
        y.ravel(),
        scenario["parameters"],
        read_output(root, row["operands"][NATIVE]["output"]),
    )


def invariant(row, values):
    scenario = row["scenario"]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite native result")
    if row["operation"] == "mask":
        count = int(np.count_nonzero(values))
        top = scenario["parameters"].get("top_k")
        if values.size != scenario["features"] or not np.isin(values, [0, 1]).all():
            raise ValueError("Invalid feature mask")
        if row["method"].startswith("variable_select_") and count != top:
            raise ValueError("Unexpected top-k support size")
        return {"binary_mask_width": values.size, "support_size": count}
    if values.shape != (scenario["rows"], 1):
        raise ValueError("Expected one finite prediction per row")
    return {"finite_predictions": values.size}


def compare(root, row, receipt, *, standalone=False):
    from benchmarks.cross_binding.model_references.prm_control import control

    m = row["method"]
    x, y, p, default = inputs(root, row)
    expected = fields(m, x.shape, p)
    if any(receipt[side].keys() != expected for side in ("reference", "native")):
        raise ValueError("Incomplete primary outputs")
    checks = {}
    for key in sorted(expected):
        a, b = (
            read_output(root, receipt[side][key]) for side in ("reference", "native")
        )
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Invalid primary arrays for {key}")
        if not standalone and key in {"calibration", "predictions"}:
            measured = b
            if m == "robust_pls":
                if receipt.get("settings", {}).get("preset") != "chemometrics_1_4_4":
                    raise ValueError("Missing RobustPLS primary preset")
                measured = read_output(root, receipt["default_calibration"])
            if not np.array_equal(measured, default.ravel()):
                raise ValueError(f"{m}: Predictions differ from the registry output")
        if m == "randomization_select" and not np.array_equal(
            b, np.flatnonzero(default)
        ):
            raise ValueError("Randomization support differs from the registry output")
        if key in DISCRETE:
            good = bool(np.array_equal(a, b))
            check = {"exact": good}
        else:
            within, worst = lane.compare(a, b)
            # The catalogue verdict additionally requires the publication budget.
            good = within and bool(np.all(np.abs(a - b) <= 1e-12 + 1e-12 * np.abs(a)))
            check = {
                "max_abs": worst,
                "atol": 1e-12,
                "rtol": 1e-12,
                "within_equivalence_budget": within,
            }
            if m == "robust_pls" and not good:
                proof = control(
                    x, y, p["n_components"], b, a, calibration=key == "calibration"
                )
                check.update(control=proof, digits=[50, 80])
                good = proof["state"] in {"pass", "faulty"}
        checks[key] = dict(passed=good, **check)
    return checks


def scope(row):
    return digest(
        json.dumps(
            [row["scenario"], row["operands"][NATIVE]["output"]], sort_keys=True
        ).encode()
    )


def standard(row):
    return "/registry/" in row["scenario"].get("id", "")


def measure_standard(row, x, y, p, default, revision):
    """Refit the standard paired arm in the standalone C ABI runner."""
    from n4m import version
    from n4m._ffi import lib

    from benchmarks.cross_binding import standalone_originals_capture as capture
    from benchmarks.cross_binding.run_standalone_originals import mat, run_role_request

    m, method = row["method"], row["catalog_id"]
    # The low-level registry functions have no generic estimator handle.
    if m in {"n_pls", "robust_pls", "randomization_select"}:
        result = measure(m, x, y, p, default)
        request = {
            "op": "fit",
            "method_id": method,
            "params": {
                k: v for k, v in p.items() if k not in {"n_samples", "n_features"}
            },
            "inputs": {"X": mat(x), "Y": mat(y)},
        }
        if m == "robust_pls":
            request["params"]["preset"] = "chemometrics_1_4_4"
    else:
        # Capture resolved manifest parameters, partitions and the actual
        # draw stream, before the binding disposes of the fitted handle.
        capture.ESTIMATORS.clear()
        restore = capture.install(lib, {method})
        try:
            result = measure(m, x, y, p, default)
            (request,) = capture.ESTIMATORS.values()
        finally:
            restore()
            capture.ESTIMATORS.clear()
    roles = []
    fields = result["native"].keys()
    if "selected" in fields:
        roles.append("selected_indices")
    if fields & {"calibration", "predictions"}:
        roles.append("predict")
        request["eval"] = {"X": mat(x)}
    if fields - {"selected", "predictions", "calibration"}:
        roles.append("fit_result")
    request.update(id=row["scenario"]["id"], roles=roles)
    binary = Path(os.environ["N4M_STANDALONE_RUNNER"])
    runner = dict(
        executable=str(binary),
        library=str(Path(lib._name).resolve()),
        revision=revision,
        version=version(),
    )
    out = run_role_request(runner, request)
    outputs = {}
    declaration = reference_model.declaration(method)
    for key in fields:
        if key == "selected":
            value = out["selected_indices"]
            if "ordered_ranking" not in declaration.get(
                "selection_outputs", ()
            ) or declaration.get("ranking_field"):
                value = sorted(value)
        elif key in {"calibration", "predictions"}:
            value = out["predict"]["data"]
        else:
            value = out["fit_result"][key]["value"]
            if isinstance(value, dict):
                value = value["data"]
        outputs[key] = value
    return (
        result,
        outputs,
        {
            "runner_sha256": digest(binary.read_bytes()),
            "request_sha256": digest(json.dumps(request, sort_keys=True).encode()),
            "roles": roles,
        },
    )


def paired_checks(root, row, receipt):
    checks = compare(root, row, receipt)
    if standard(row):
        direct = receipt.get("standalone", {})
        if not direct.get("roles") or any(
            len(direct.get(k, "")) != 64 for k in ("runner_sha256", "request_sha256")
        ):
            raise ValueError("Incomplete standalone identity")
        values = compare(
            root, row, dict(receipt, native=direct["outputs"]), standalone=True
        )
        checks.update({"standalone." + k: v for k, v in values.items()})
    return checks


def qualify(root, row, passed):
    from n4m._ffi import lib

    m = row["method"]
    x, y, p, default = inputs(root, row)
    receipt = {
        "native_revision": ctypes.string_at(lib.n4m_get_git_revision()).decode(),
        "native_library_sha256": digest(Path(lib._name).read_bytes()),
        "input_output_sha256": scope(row),
        "invariants": invariant(row, default),
    }
    if row["status"] != "native_invariant_required":
        raise ValueError(f"{m} has unexpected initial status {row['status']}")
    if m in ORIGINAL:
        receipt.update(route="original", test=passed[m], outcome="passed")
        row.update(status="native_invariant", source_kind="analytic_original")
    else:
        primary = reference_model.declaration(row["catalog_id"])["primary"]
        if standard(row):
            result, outputs, direct = measure_standard(
                row, x, y, p, default, receipt["native_revision"]
            )
            direct["outputs"] = {
                k: store_array(root, np.asarray(v).ravel()) for k, v in outputs.items()
            }
            receipt["standalone"] = direct
        else:
            result = measure(m, x, y, p, default)
        draws = result.pop("draws")
        if draws:
            receipt.update(
                draw_count=len(draws),
                draw_sha256=digest(
                    json.dumps(draws, default=np.ndarray.tolist).encode()
                ),
            )
        receipt.update(
            route="primary",
            reference_id=primary["id"],
            versions=result["versions"],
            settings=result["settings"],
        )
        for side in ("reference", "native"):
            receipt[side] = {
                key: store_array(root, np.asarray(value).ravel())
                for key, value in result[side].items()
            }
        if m == "robust_pls":
            receipt["default_calibration"] = store_array(
                root, np.asarray(result["default_calibration"]).ravel()
            )
        checks = paired_checks(root, row, receipt)
        receipt["checks"] = checks
        row.update(
            status="pass"
            if all(c["passed"] for c in checks.values())
            else "divergence",
            source_kind="independent_reference",
        )
    # Replace the empty paper-only placeholder. The paired fit has its
    # own operands and cannot be attributed to the timed default arm.
    row["comparisons"] = [
        edge
        for edge in row.get("comparisons", [])
        if edge["status"] != "native_invariant_required"
    ]
    row["qualification"] = receipt
    return row


def verify(root, row, values, revision, portable_digest):
    m = row["method"]
    r = row.get("qualification", {})
    if (
        r.get("native_revision") != revision
        or r.get("native_library_sha256") != portable_digest
        or r.get("input_output_sha256") != scope(row)
        or r.get("invariants") != invariant(row, values)
    ):
        raise ValueError("Missing or mismatched registry qualification")
    if m in ORIGINAL:
        if (
            r.get("route") != "original"
            or r.get("test") != ORIGINAL[m]
            or r.get("outcome") != "passed"
            or row["status"] != "native_invariant"
            or row["source_kind"] != "analytic_original"
        ):
            raise ValueError("Missing Original equation test")
        return False
    primary = reference_model.declaration(row["catalog_id"])["primary"]
    if (
        r.get("route") != "primary"
        or r.get("reference_id") != primary["id"]
        or not VERSIONS.get(m, {"octave": "10.3.0"}).items()
        <= r.get("versions", {}).items()
        or row["source_kind"] != "independent_reference"
    ):
        raise ValueError("Missing or wrong primary")
    if m in DRAW_METHODS and (
        not r.get("draw_count") or len(r.get("draw_sha256", "")) != 64
    ):
        raise ValueError("Missing recorded draws")
    checks = paired_checks(root, row, r)
    if (
        row["status"] != "pass"
        or r.get("checks") != checks
        or not all(c["passed"] for c in checks.values())
    ):
        raise ValueError("Primary comparison does not pass on replay")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    passed = equation_tests()
    with ProcessPoolExecutor(args.workers) as pool:
        for name in ("registry", "synthetic-registry"):
            path = args.out / f"{name}-evidence-v1.json"
            data = json.loads(path.read_bytes())
            rows = data["cells"]
            work = {
                pool.submit(qualify, args.out, row, passed): i
                for i, row in enumerate(rows)
                if row["method"] in ROUTES
            }
            for job in as_completed(work):
                i = work[job]
                rows[i] = job.result()
                print(rows[i]["scenario"]["id"], rows[i]["status"], flush=True)
            path.write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
