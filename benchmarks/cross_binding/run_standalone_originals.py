"""Run original methods through the standalone C++ role runner and compare with the binding.

The native operand is ``n4m_standalone_role_runner``, a C++ executable over the
public C ABI that links the candidate ``libn4m`` directly. No Python process
loads the library for that operand. Two deterministic cohorts feed it the exact
inputs of a binding run of the same recipe:

* ``owning_test_capture``: the method's owning pytest tests run with
  ``standalone_originals_capture`` loaded, which copies the exact parameters,
  fit inputs, evaluation rows, ABI status and outputs of every target C ABI
  call. The tests' independent assertions run on those binding outputs.
* ``role_fixture``: ``scripts/generate_estimator_fixtures.py`` fits every
  manifest method on its fixed dataset through the Python binding (the
  cross-language role fixture). The runner refits each target with the same
  parameters and inputs, and also imports the binding's N4ME state.

Each comparison is elementwise ``|native - binding| <= atol + rtol * |binding|``
with ``rtol = atol = 1e-12`` for floating values and exact equality for
indices, labels, strings and refusal status codes; bitwise identity is
reported separately. Catalog IDs that the C ABI manifest does not hold are sent
to the runner as ``find`` requests, and the refusal is recorded with the owner
API that the catalog declares.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ARTIFACT = "standalone-originals-evidence-v1.json"
SCHEMA = "nirs4all-methods.standalone-originals.v1"
RTOL = ATOL = 1e-12
TOLERANCE = {
    "metric": "elementwise_allclose",
    "rtol": RTOL,
    "atol": ATOL,
    "exact": "indices, folds, labels, masks, string entries and ABI status codes",
}
CAPTURE_PLUGIN = "benchmarks.cross_binding.standalone_originals_capture"
ROLE_KEYS = ("predict", "transform", "selected_indices", "classes", "predict_labels",
             "decision_function", "predict_proba")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Store:
    """Content-addressed .npy arrays, as in the other native receipts."""

    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "arrays").mkdir(parents=True, exist_ok=True)

    def array(self, values, dtype=np.float64) -> dict:
        data = np.asarray(values, dtype=dtype)
        buffer = io.BytesIO()
        np.save(buffer, data, allow_pickle=False)
        payload = buffer.getvalue()
        digest = hashlib.sha256(payload).hexdigest()
        path = self.root / "arrays" / f"{digest}.npy"
        if not path.exists():
            path.write_bytes(payload)
        return {"sha256": digest, "path": f"arrays/{digest}.npy", "shape": list(data.shape),
                "dtype": data.dtype.str}

    def value(self, value):
        """Store a runner/binding value: matrix dict, typed result entry, list or scalar."""
        if isinstance(value, dict) and {"rows", "cols", "data"} <= value.keys():
            return self.array(np.asarray(value["data"], float).reshape(value["rows"], value["cols"]))
        if isinstance(value, dict) and "kind" in value:
            kind, payload = value["kind"], value["value"]
            if kind == "string_vector":
                return {"kind": kind, "value": payload}
            if kind == "double_matrix":
                return {"kind": kind, **self.value(payload)}
            dtype = np.int32 if kind == "int_vector" else np.int64 if kind == "int64_vector" else float
            return {"kind": kind, **self.array(payload, dtype)}
        if isinstance(value, list) and value and isinstance(value[0], list) and value[0] and isinstance(value[0][0], list):
            return {"folds": [[self.array(tr, np.int64), self.array(te, np.int64)] for tr, te in value]}
        return self.any(value)

    def any(self, value):
        """Store numbers as arrays; keep strings, scalars and empty values inline."""
        if isinstance(value, (int, float)) or value is None:
            return value
        if isinstance(value, dict):
            return self.value(value)
        flat = np.asarray(value, dtype=object).ravel()
        if flat.size and any(isinstance(item, str) for item in flat):
            return {"value": value}
        return self.array(value)

    def outputs(self, outputs: dict) -> dict:
        stored = {}
        for name, value in outputs.items():
            if name == "result":
                stored.update({f"result.{key}": self.value(entry) for key, entry in value.items()})
            elif isinstance(value, (int, float)):
                stored[name] = self.array(value)
            else:
                stored[name] = self.value(value)
        return stored


# ---- Comparison -------------------------------------------------------------


def _float_compare(native, binding) -> dict:
    a = np.asarray(native, dtype=np.float64)
    b = np.asarray(binding, dtype=np.float64)
    if a.shape != b.shape:
        return {"status": "fail", "reason": f"shape {a.shape} != {b.shape}"}
    nan_equal = bool(np.array_equal(np.isnan(a), np.isnan(b)))
    finite = ~np.isnan(b)
    delta = np.abs(a[finite] - b[finite])
    bitwise = bool(np.array_equal(a.view(np.int64), b.view(np.int64))) if a.size else True
    with np.errstate(invalid="ignore"):
        close = nan_equal and bool(np.all(delta <= ATOL + RTOL * np.abs(b[finite])))
    return {
        "status": "pass" if close else "fail",
        "max_abs": float(delta.max()) if delta.size else 0.0,
        "bitwise_identical": bitwise,
        "elements": int(a.size),
    }


def _exact_compare(native, binding) -> dict:
    same = json.dumps(native) == json.dumps(binding)
    return {"status": "pass" if same else "fail", "bitwise_identical": same, "exact": True}


def matrix_of(value) -> np.ndarray:
    return np.asarray(value["data"], float).reshape(value["rows"], value["cols"])


def compare_entries(native: dict, binding: dict) -> dict:
    """Compare typed result entries by name; every entry must match."""
    parts = {}
    if set(native) != set(binding):
        return {"status": "fail", "reason": f"entries differ: {sorted(set(native) ^ set(binding))}"}
    for name in sorted(native):
        left, right = native[name], binding[name]
        if left["kind"] != right["kind"]:
            parts[name] = {"status": "fail", "reason": f"kind {left['kind']} != {right['kind']}"}
        elif left["kind"] == "double_matrix":
            parts[name] = _float_compare(matrix_of(left["value"]), matrix_of(right["value"]))
        elif left["kind"] == "scalar":
            parts[name] = _float_compare(left["value"], right["value"])
        else:
            parts[name] = _exact_compare(left["value"], right["value"])
    return summarize(parts)


def summarize(parts: dict) -> dict:
    status = "pass" if parts and all(p["status"] == "pass" for p in parts.values()) else "fail"
    floats = [p["max_abs"] for p in parts.values() if "max_abs" in p]
    return {
        "status": status,
        "max_abs": max(floats) if floats else 0.0,
        "bitwise_identical": all(p.get("bitwise_identical") for p in parts.values()),
        "parts": parts,
    }


# ---- Requests ---------------------------------------------------------------


def mat(values) -> dict:
    data = np.asarray(values, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    return {"rows": int(data.shape[0]), "cols": int(data.shape[1]), "data": data.ravel().tolist()}


def run_role_request(
    runner: dict, request: dict, *, allow_non_finite: bool = False, expected_refusal: int | None = None,
) -> dict:
    """Run one request with the exact native binary and verify its response.

    The native wire accepts nonfinite numbers for profiles that declare them.
    An expected refusal must return the exact status code on the same request.
    A supplied ``runner["env"]`` is the complete child environment.
    """
    trials = runner.get("operator_trials", 0)
    if trials:
        request = {**request, "operator_clock": True}
    encoded = json.dumps(request, allow_nan=allow_non_finite) + "\n"
    if "operator_worker" in runner:
        runtime, exchange = runner["operator_worker"]
        results = [exchange(encoded.rstrip("\n")) for _ in range(trials or 1)]
    else:
        data = subprocess.check_output(
            [runner["executable"]], input=encoded * (trials or 1),
            text=True, timeout=60, env=runner.get("env"),
        )
        identity, *results = map(json.loads, data.splitlines())
        runtime = identity["identity"]
    if len(results) != (trials or 1):
        raise ValueError("The C++ runner returned a different number of observations")
    result = results[0]
    method = request["method_id"]
    if (Path(runtime["library_path"]).resolve() != Path(runner["library"])
            or runtime["git_revision"] != runner["revision"] or runtime["version"] != runner["version"]):
        raise ValueError(f"{method}: the C++ runner loaded a different library")
    if result.get("id") != request["id"]:
        raise ValueError(f"{method}: C++ role request returned another request ID")
    if trials:
        timings = []
        expected = None
        for observation in results:
            elapsed = observation.pop("operator_ms", None)
            observation.pop("operator_calls", None)
            if elapsed is None or elapsed <= 0:
                raise ValueError(f"{method}: no separable C++ operator clock")
            timings.append(elapsed)
            observation.pop("elapsed_ms", None)
            output = json.dumps(observation, sort_keys=True)
            if expected is not None and output != expected:
                raise ValueError(f"{method}: C++ role trials did not reproduce their results")
            expected = output
        runner["operator_measurements"].extend(timings)
    if expected_refusal is not None:
        if result.get("status") != "refused" or result.get("abi_status") != expected_refusal:
            raise ValueError(f"{method}: expected ABI refusal {expected_refusal}, received {result}")
        return {"status": result["abi_status"]}
    if result.get("status") != "ok":
        raise ValueError(f"{method}: C++ role request failed: {result.get('message', 'unexpected response')}")
    return result["outputs"]


def capture_requests(events: list[dict]) -> list[tuple[dict, dict]]:
    """(runner request, case) pairs from captured owning-test calls."""
    pairs = []
    for index, event in enumerate(events):
        case_id = f"capture/{event['method_id']}/{index:04d}"
        case = {"cohort": "owning_test_capture", "event": event, "case_id": case_id}
        if event["kind"] == "normalize_loss":
            request = {"op": "normalize_loss", "values": event["values"],
                       "baselines": event["baselines"]}
        elif event["kind"] == "procedure":
            request = {"op": "procedure", "method_id": event["method_id"],
                       "params": event["params"], "inputs": event["inputs"]}
        elif event["kind"] == "estimator_fit":
            request = {"op": "fit", "method_id": event["method_id"], "params": event["params"],
                       "inputs": event["inputs"], "roles": []}
        elif event["op"] == "import":
            request = {"op": "import", "method_id": event["method_id"],
                       "n4me_hex": event["n4me_hex"], "eval": event["eval"],
                       "roles": [event["role"]]}
        else:
            request = {"op": "fit", "method_id": event["method_id"], "params": event["params"],
                       "inputs": event["inputs"], "eval": event["eval"], "roles": [event["role"]]}
        pairs.append(({"id": case_id, **request}, case))
    return pairs


def fixture_requests(fixture: dict, targets: set[str]) -> list[tuple[dict, dict]]:
    pairs = []
    for case in fixture["cases"]:
        method = case["method_id"]
        if method not in targets:
            continue
        inputs = {"X": mat(fixture["x_train"])}
        roles = [key for key in ROLE_KEYS if key in case]
        if "classes" in case:
            inputs["labels"] = fixture["labels_train"]
        else:
            inputs["Y"] = mat(fixture[case.get("y", "y_train")])
        for name in case["fit_inputs"]:
            key = {"X_target": "x_target", "blocks": "blocks"}.get(name, name)
            inputs[name] = mat(fixture[key]) if name == "X_target" else fixture[key]
        evaluation = {"X": mat(fixture["x_test"]), "Y": mat(fixture["y_test"])}
        if "mask" in case:
            roles.append("apply_mask")
        base = {"method_id": method, "eval": evaluation, "roles": roles}
        pairs.append((
            {"id": f"fixture/{method}/refit", "op": "fit", "params": case["params"],
             "inputs": inputs, **base},
            {"cohort": "role_fixture", "operation": "refit", "case_id": f"fixture/{method}/refit",
             "fixture_case": case},
        ))
        if case.get("n4me_base64"):
            import base64

            pairs.append((
                {"id": f"fixture/{method}/import", "op": "import",
                 "n4me_hex": base64.b64decode(case["n4me_base64"]).hex(), **base},
                {"cohort": "role_fixture", "operation": "import", "case_id": f"fixture/{method}/import",
                 "fixture_case": case},
            ))
    for case in fixture["procedures"]:
        method = case["method_id"]
        if method not in targets:
            continue
        inputs = {"X": mat(fixture[case["x"]])}
        for name in case["inputs"]:
            if name == "labels":
                inputs[name] = case[name]
                continue
            value = fixture[{"y": case.get("y", "y_train"), "X_target": "x_target"}.get(name, name)]
            inputs[{"y": "Y"}.get(name, name)] = mat(value) if name in {"y", "X_target"} else value
        pairs.append((
            {"id": f"fixture/{method}/procedure", "op": "procedure", "method_id": method,
             "params": case["params"], "inputs": inputs},
            {"cohort": "role_fixture", "operation": "procedure",
             "case_id": f"fixture/{method}/procedure", "fixture_case": case},
        ))
    return pairs


QUANTILE_CTEST_X = [[3, 7, np.nan, np.inf], [1, np.inf, np.nan, 2],
                    [4, -np.inf, np.inf, np.nan], [2, np.nan, -np.inf, 6]]
QUANTILE_CTEST_P = [0.1, 0.5, 0.9, 0.0, 1.0, 0.5]


def quantile_invariant(X, probabilities) -> dict:
    """Independent NumPy type-7 quantiles over the finite entries of each column."""
    X = np.asarray(X, dtype=float)
    finite = [column[np.isfinite(column)] for column in X.T]
    quantiles = np.array([[np.quantile(values, p, method="linear") if values.size else np.nan
                           for values in finite] for p in probabilities])
    return {"finite_counts": [int(values.size) for values in finite], "quantiles": quantiles}


def invariant_requests(fixture: dict, targets: set[str]) -> list[tuple[dict, dict]]:
    """Cases whose native output is checked against an independent NumPy invariant."""
    method = "utilities.finite_column_quantiles"
    if method not in targets:
        return []
    pairs = []
    for label, X, probabilities in (
        ("role-fixture-x", fixture["x_train"], [0.1, 0.5, 0.9]),
        # The exact non-finite matrix of cpp/tests/test_finite_column_quantiles.c.
        ("ctest-nonfinite-4x4", QUANTILE_CTEST_X, QUANTILE_CTEST_P),
    ):
        case_id = f"invariant/{method}/{label}"
        pairs.append((
            {"id": case_id, "op": "procedure", "method_id": method,
             "params": {"probabilities": probabilities}, "inputs": {"X": mat(X)}},
            {"cohort": "independent_invariant", "operation": "procedure", "case_id": case_id,
             "invariant": "numpy.quantile(method='linear') over np.isfinite entries per column",
             "expected": quantile_invariant(X, probabilities)},
        ))
    case_id = f"invariant/{method}/missing-probabilities-refusal"
    pairs.append((
        {"id": case_id, "op": "procedure", "method_id": method, "params": {},
         "inputs": {"X": mat(QUANTILE_CTEST_X)}},
        {"cohort": "independent_invariant", "operation": "procedure", "case_id": case_id,
         "invariant": "required probabilities: n4m_params_validate refuses with N4M_ERR_INVALID_ARGUMENT",
         "expected_status": 1},
    ))
    return pairs


def evaluate_invariant(case: dict, response: dict) -> tuple[dict, dict]:
    if "expected_status" in case:
        same = response["status"] == "refused" and response.get("abi_status") == case["expected_status"]
        return ({"abi_status": case["expected_status"]},
                {"status": "pass" if same else "fail", "exact": True, "bitwise_identical": same,
                 "kind": "refusal_status", "native_abi_status": response.get("abi_status", 0)})
    if response["status"] != "ok":
        return {}, {"status": "fail", "reason": response.get("message")}
    result = response["outputs"]["result"]
    expected = case["expected"]
    parts = {
        "quantiles": _float_compare(matrix_of(result["quantiles"]["value"]), expected["quantiles"]),
        "finite_counts": _exact_compare(result["finite_counts"]["value"], expected["finite_counts"]),
    }
    return ({"quantiles": expected["quantiles"].tolist(), "finite_counts": expected["finite_counts"]},
            summarize(parts))


# ---- Evaluation -------------------------------------------------------------


def evaluate_capture(event: dict, response: dict) -> tuple[dict, dict]:
    """Return (binding output, comparison) for a captured call."""
    if event["status"] != 0:
        native_status = response.get("abi_status", 0) if response["status"] == "refused" else 0
        same = response["status"] == "refused" and native_status == event["status"]
        return ({"abi_status": event["status"]},
                {"status": "pass" if same else "fail", "exact": True, "bitwise_identical": same,
                 "kind": "refusal_status", "native_abi_status": native_status})
    if response["status"] != "ok":
        return ({}, {"status": "fail", "reason": response.get("message")})
    out = response["outputs"]
    if event["kind"] == "normalize_loss":
        return {"normalized": event["output"]}, _float_compare(out["normalized"], event["output"])
    if event["kind"] == "procedure":
        parts = {"result": compare_entries(out["result"], event["result"])}
        binding = {"result": event["result"]}
        if "folds" in event:
            parts["folds"] = _exact_compare(out.get("folds"), event["folds"])
            binding["folds"] = event["folds"]
        return binding, summarize(parts)
    role = event["role"]
    return ({role: event["output"]},
            summarize({role: _float_compare(matrix_of(out[role]), matrix_of(event["output"]))}))


def evaluate_fixture(case: dict, operation: str, response: dict) -> tuple[dict, dict]:
    if response["status"] != "ok":
        return {}, {"status": "fail", "reason": response.get("message")}
    out = response["outputs"]
    if operation == "procedure":
        if "folds" in case:
            return {"folds": case["folds"]}, summarize({"folds": _exact_compare(out["folds"], case["folds"])})
        if "X" in case:
            parts = {"X": _float_compare(matrix_of(out["result"]["X"]["value"]), case["X"])}
            binding = {"X": case["X"]}
            if "Y" in case:
                parts["Y"] = _float_compare(matrix_of(out["result"]["Y"]["value"]).ravel(),
                                            np.ravel(case["Y"]))
                binding["Y"] = case["Y"]
            return binding, summarize(parts)
        parts, binding = {}, {}
        native = out["result"]
        if set(native) != set(case["outputs"]):
            return case["outputs"], {"status": "fail", "reason": "entry names differ"}
        for name, expected in case["outputs"].items():
            entry = native[name]
            binding[name] = expected
            if entry["kind"] == "double_matrix":
                values = np.asarray(expected, float)
                if name in case.get("nan_masks", {}):
                    mask = np.asarray(case["nan_masks"][name], bool)
                    values[mask] = np.nan
                    binding[name] = values.tolist()
                actual = matrix_of(entry["value"])
                parts[name] = _float_compare(actual, values.reshape(actual.shape))
            elif entry["kind"] == "scalar":
                parts[name] = _float_compare(entry["value"], expected)
            else:
                parts[name] = _exact_compare(entry["value"], expected)
        return binding, summarize(parts)
    parts, binding = {}, {}
    for key in ROLE_KEYS:
        if key not in case:
            continue
        binding[key] = case[key]
        native = out[key]
        if key in {"selected_indices", "classes", "predict_labels"}:
            parts[key] = _exact_compare(native, case[key])
        else:
            parts[key] = _float_compare(matrix_of(native), np.asarray(case[key], float).reshape(
                native["rows"], native["cols"]))
    if "mask" in case:
        binding["mask"] = case["mask"]
        parts["mask"] = _exact_compare(out["apply_mask"], case["mask"])
    return binding, summarize(parts)


# ---- Runner -----------------------------------------------------------------


def run_logged(out: Path, name: str, command: list[str], *, env=None, stdin: Path | None = None,
               stdout: Path | None = None, timeout: int = 3600) -> dict:
    log = out / "logs" / f"{name}.log"
    started = time.time()
    with ExitStack() as files:
        sink = files.enter_context(open(stdout or log, "w", encoding="utf-8"))
        errors = files.enter_context(open(out / "logs" / f"{name}.stderr.log", "w", encoding="utf-8"))
        source = files.enter_context(open(stdin, encoding="utf-8")) if stdin else None
        result = subprocess.run(command, cwd=REPO, env=env, stdin=source, stdout=sink,
                                stderr=errors, timeout=timeout, check=False)
    (out / "logs" / f"{name}.exit").write_text(f"{result.returncode}\n")
    return {"name": name, "command": shlex.join(command), "cwd": str(REPO),
            "exit": result.returncode, "seconds": round(time.time() - started, 3)}


def owner_refusals(response_by_id: dict, ids: list[str]) -> dict:
    import yaml

    out = {}
    for method in ids:
        declaration = yaml.safe_load((REPO / "catalog/methods" / f"{method}.yaml").read_text())
        response = response_by_id[f"find/{method}"]
        out[method] = {
            "request": {"op": "find", "method_id": method},
            "runner_response": response,
            "catalog_abi_symbols": declaration.get("abi_symbols") or [],
            "owner_api": declaration.get("bindings") or {},
            "catalog_notes": declaration.get("notes"),
            "status": "refused_by_c_abi" if response["status"] == "refused" else "unexpected",
        }
    return out


def main() -> int:
    from benchmarks.cross_binding.qualify_binding_roles import case_sha256

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--handoff", type=Path, help="Catalog execution report or a selected map of original methods")
    source.add_argument("--binding-fixtures-only", action="store_true", help="Run the fresh generic binding fixture through C++")
    parser.add_argument("--library", type=Path, required=True, help="candidate libn4m.so")
    parser.add_argument("--runner", type=Path, required=True, help="compiled n4m_standalone_role_runner")
    parser.add_argument("--revision", required=True, help="full Git SHA the library must report")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--all-roles", action="store_true", help="Also execute every generic binding fixture through C++")
    parser.add_argument("--compile-command", default=None, help="recorded runner build command")
    args = parser.parse_args()

    out = args.out.resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    store = Store(out)
    handoff = json.loads(args.handoff.read_text()) if args.handoff else {}
    if "methods" in handoff:
        handoff = {method: entry for method, entry in handoff["methods"].items()
                   if entry["validation"]["category"] == "original"}
    targets = set(handoff)
    library = args.library.resolve()
    runner = args.runner.resolve()
    env = {**os.environ, "N4M_LIB_PATH": str(library),
           "PYTHONPATH": os.pathsep.join([str(REPO / "bindings/python/src"), str(REPO)]),
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONHASHSEED": "0"}
    commands = []

    commands.append(run_logged(out, "runner-identity", [str(runner), "--identity"]))
    identity = json.loads((out / "logs/runner-identity.log").read_text().splitlines()[0])["identity"]
    if (Path(identity["library_path"]).resolve() != library
            or identity["git_revision"] != args.revision):
        raise SystemExit(f"Runner loaded {identity}, expected {library} at {args.revision}")

    # Owning tests with the capture plugin.
    tests = sorted({obs["test"]["path"].replace(":", "::", 1) for row in handoff.values()
                    for obs in row["observations"] if (obs.get("test") or {}).get("path")})
    capture = out / "capture.jsonl"
    capture_env = {**env, "N4M_STANDALONE_CAPTURE": str(capture),
                   "N4M_STANDALONE_METHODS": ",".join(sorted(targets))}
    events = []
    if not args.binding_fixtures_only:
        commands.append(run_logged(out, "owning-tests-capture",
                                   [sys.executable, "-m", "pytest", "-q", "-p", CAPTURE_PLUGIN,
                                    "-p", "no:cacheprovider", *tests], env=capture_env))
        events = [json.loads(line) for line in capture.read_text().splitlines()]

    # Fresh cross-language role fixture through the Python binding.
    fixture_path = out / "role-fixture.json"
    commands.append(run_logged(out, "role-fixture",
                               [sys.executable, "scripts/generate_estimator_fixtures.py",
                                "--out", str(fixture_path), "--r-out", str(out / "role-fixture.R")],
                               env=env))
    if any(command["exit"] != 0 for command in commands):
        raise SystemExit(f"A qualification prerequisite failed. See {out / 'logs'}.")
    fixture = json.loads(fixture_path.read_text())
    fixture_sha256 = sha256(fixture_path)

    manifest_ids = {case["method_id"] for case in fixture["cases"]} | {
        case["method_id"] for case in fixture["procedures"]}
    if args.all_roles or args.binding_fixtures_only:
        targets.update(manifest_ids)
    absent = sorted(targets - manifest_ids)
    pairs = capture_requests(events) + fixture_requests(fixture, targets)
    if not args.binding_fixtures_only:
        pairs += invariant_requests(fixture, targets)
    requests = [request for request, _ in pairs] + [
        {"id": f"find/{method}", "op": "find", "method_id": method} for method in absent]
    request_path = out / "runner-requests.jsonl"
    request_path.write_text("".join(json.dumps(r, allow_nan=True) + "\n" for r in requests))
    commands.append(run_logged(out, "standalone-runner", [str(runner)], stdin=request_path,
                               stdout=out / "runner-responses.jsonl"))
    if commands[-1]["exit"] != 0:
        raise SystemExit(f"The standalone runner failed. See {out / 'logs'}.")
    lines = (out / "runner-responses.jsonl").read_text().splitlines()
    runner_identity = json.loads(lines[0])["identity"]
    responses = {row["id"]: row for row in map(json.loads, lines[1:])}

    native_base = {
        "language": "C++", "kind": "standalone_c_abi", "status": "measured",
        "executable": "n4m_standalone_role_runner",
        "executable_sha256": sha256(runner),
        "library_path": runner_identity["library_path"],
        "library_revision": runner_identity["git_revision"],
        "library_sha256": sha256(library),
        "version": runner_identity["version"],
        "build_capabilities": runner_identity["build_info"].strip(),
    }
    cells = []
    for request, case in pairs:
        response = responses[request["id"]]
        if case["cohort"] == "owning_test_capture":
            event = case["event"]
            binding, comparison = evaluate_capture(event, response)
            method, operation = event["method_id"], event.get("role") or event["kind"]
            if event["kind"] == "estimator_role" and event["op"] == "import":
                operation = f"import+{event['role']}"
            provenance = {"test": event["test"], "test_outcome": event["test_outcome"],
                          "capture_sequence": event["seq"]}
            expected_refusal = event["status"] != 0
        elif case["cohort"] == "independent_invariant":
            binding, comparison = evaluate_invariant(case, response)
            method, operation = request["method_id"], case["operation"]
            provenance = {"invariant": case["invariant"]}
            expected_refusal = "expected_status" in case
        else:
            fixture_case = case["fixture_case"]
            binding, comparison = evaluate_fixture(fixture_case, case["operation"], response)
            method, operation = fixture_case["method_id"], case["operation"]
            provenance = {"fixture": "role-fixture.json",
                          "fixture_sha256": fixture_sha256,
                          "fixture_case_sha256": case_sha256(fixture_case),
                          "generator": "scripts/generate_estimator_fixtures.py"}
            expected_refusal = False
        right = "independent_invariant" if case["cohort"] == "independent_invariant" else "python_binding"
        stored_inputs = {}
        for key in ("inputs", "eval"):
            for name, value in (request.get(key) or {}).items():
                stored_inputs[f"{key}.{name}"] = (store.value(value) if isinstance(value, dict)
                                                  else store.array(value))
        for name in ("values", "baselines"):
            if name in request:
                stored_inputs[name] = store.array(request[name])
        if "n4me_hex" in request:
            stored_inputs["n4me"] = {"sha256": hashlib.sha256(bytes.fromhex(request["n4me_hex"])).hexdigest(),
                                     "bytes": len(request["n4me_hex"]) // 2}
        native_outputs = store.outputs(response["outputs"]) if response["status"] == "ok" else {}
        cells.append({
            "method": method,
            "cohort": case["cohort"],
            "operation": operation,
            "case_id": case["case_id"],
            "provenance": provenance,
            "params": request.get("params", {}),
            "inputs": stored_inputs,
            "operands": {
                "native_c_abi": {
                    **native_base,
                    "symbols": response.get("symbols", []),
                    "runner_status": response["status"],
                    **({"abi_status": response["abi_status"], "refusal": response["message"],
                        "operation": response["operation"]} if response["status"] == "refused" else {}),
                    "elapsed_ms": response.get("elapsed_ms"),
                    "output": native_outputs,
                },
                right: {
                    "language": "Python", "status": "measured", "output": store.outputs(binding),
                    **({"kind": "independent_invariant", "implementation": case["invariant"],
                        "versions": {"numpy": np.__version__}}
                       if right == "independent_invariant" else
                       {"kind": "binding", "route": "python", "library_sha256": native_base["library_sha256"]}),
                },
            },
            "comparisons": [{"left": "native_c_abi", "right": right, **TOLERANCE,
                             **{k: v for k, v in comparison.items() if k != "parts"}}],
            "comparison_parts": comparison.get("parts", {}),
            "expected_refusal": expected_refusal,
            "status": comparison["status"],
        })

    refusals = owner_refusals(responses, absent)
    methods = {}
    for method in sorted(targets):
        rows = [cell for cell in cells if cell["method"] == method]
        passing_outputs = [c for c in rows if c["status"] == "pass" and not c["expected_refusal"]]
        if rows and all(c["status"] == "pass" for c in rows) and passing_outputs:
            status = "standalone_output_pass"
        elif rows:
            status = "standalone_output_fail"
        elif method in refusals:
            status = "owner_api_refusal"
        else:
            status = "no_case"
        methods[method] = {
            "status": status,
            "cells": len(rows),
            "passing_output_cells": len(passing_outputs),
            "expected_refusal_cells": sum(c["expected_refusal"] for c in rows),
            "cohorts": sorted({c["cohort"] for c in rows}),
            "operations": sorted({c["operation"] for c in rows}),
            "all_bitwise_identical": bool(rows) and all(
                c["comparisons"][0].get("bitwise_identical") for c in rows),
            "max_abs": max((c["comparisons"][0].get("max_abs", 0.0) for c in rows), default=None),
            "owning_tests": sorted({c["provenance"]["test"] for c in rows if "test" in c["provenance"]}),
            "owning_test_outcomes": sorted({c["provenance"]["test_outcome"] for c in rows
                                            if "test" in c["provenance"]}),
            "symbols": sorted({s for c in rows for s in c["operands"]["native_c_abi"]["symbols"]}),
            # Absent from the estimator manifest: generic lifecycle refused by n4m_method_find.
            **({"manifest_refusal": refusals[method]} if method in refusals else {}),
        }
    receipt = {
        "schema": SCHEMA,
        "created_unix": int(time.time()),
        "candidate": {
            "library_revision": runner_identity["git_revision"],
            "library_sha256": native_base["library_sha256"],
            "library_path": str(library),
            "version": runner_identity["version"],
            "build_capabilities": runner_identity["build_info"].strip(),
        },
        "runner": {
            "source": "benchmarks/cross_binding/standalone_role_runner.cpp",
            "source_sha256": sha256(REPO / "benchmarks/cross_binding/standalone_role_runner.cpp"),
            "executable_sha256": sha256(runner),
            "compile_command": args.compile_command,
        },
        "driver": {
            "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
            "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True).strip()),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "tolerance": TOLERANCE,
        "policy": (
            "The native operand is a standalone C++ executable over the public C ABI; the "
            "Python binding operand reproduces the same recipe on the same inputs. Captured "
            "cases come from the method's owning tests, which passed with the capture plugin "
            "loaded and whose independent assertions ran on the binding outputs. A bitwise "
            "identical native output therefore satisfies the same assertions. Original methods "
            "have no independent external reference."
        ),
        "commands": commands,
        "summary": {
            "methods": len(targets),
            "standalone_output_pass": sum(m["status"] == "standalone_output_pass" for m in methods.values()),
            "owner_api_refusal": sum(m["status"] == "owner_api_refusal" for m in methods.values()),
            "standalone_output_fail": sum(m["status"] == "standalone_output_fail" for m in methods.values()),
            "no_case": sum(m["status"] == "no_case" for m in methods.values()),
            "cells": len(cells),
            "cells_pass": sum(c["status"] == "pass" for c in cells),
            "cells_bitwise_identical": sum(bool(c["comparisons"][0].get("bitwise_identical")) for c in cells),
        },
        "methods": methods,
        "cells": cells,
    }
    (out / ARTIFACT).write_text(json.dumps(receipt, indent=1, allow_nan=True) + "\n")
    print(json.dumps(receipt["summary"], indent=1))
    return 0 if receipt["summary"]["standalone_output_fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
