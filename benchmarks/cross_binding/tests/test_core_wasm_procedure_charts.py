"""Check the Core JS/WASM procedure-chart driver contract.

The hermetic tests need only Node: request validation, the refusal of a runtime whose modules differ from the
evidence, and the wire helpers. One real run needs the overlay: ``N4M_Q_WASM_PROCEDURE_ENV`` names a ready ``run``
request (``n4m.core-wasm-procedure-charts-request.v1``, the orchestrator's own, built from the Python DAG-ML
reference); the test re-executes its first cases in a fresh Node process, then cold-replays their sealed charts in
another, and refuses to count an owner refusal as a measurement.
"""

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from benchmarks.cross_binding.tests.test_multi_target_prediction_identity import modern_node

DRIVER = Path(__file__).resolve().parents[1] / "qualification_drivers" / "core_wasm_procedure_charts.mjs"
NODE = os.environ.get("N4M_Q_NODE") or modern_node()
REAL = os.environ.get("N4M_Q_WASM_PROCEDURE_ENV")
REQUEST = "n4m.core-wasm-procedure-charts-request.v1"
RESULT = "n4m.core-wasm-procedure-charts-result.v1"

pytestmark = pytest.mark.skipif(NODE is None or not DRIVER.is_file(), reason="needs Node.js 18 or newer and the driver")


def node_eval(code: str) -> object:
    source = f"import * as driver from {json.dumps(DRIVER.as_uri())};\n{code}"
    done = subprocess.run([NODE, "--input-type=module", "-e", source], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


MODULES = node_eval("console.log(JSON.stringify(driver.MODULES));") if NODE and DRIVER.is_file() else {}


def node_version() -> str:
    return subprocess.run([NODE, "--version"], capture_output=True, text=True, check=True).stdout.strip()


def drive(tmp_path: Path, request: dict, name: str = "case") -> tuple[int, dict | None, str]:
    request_file, result_file = tmp_path / f"{name}.request.json", tmp_path / f"{name}.result.json"
    request_file.write_text(json.dumps(request))
    done = subprocess.run([NODE, str(DRIVER), "--request", str(request_file), "--out", str(result_file)],
                          capture_output=True, text=True, check=False)
    result = json.loads(result_file.read_text()) if result_file.exists() else None
    return done.returncode, result, done.stderr


def stub_runtime(directory: Path) -> dict:
    """A runtime directory whose modules are stubs and a request pinning exactly their digests."""
    for relative in MODULES.values():
        (directory / relative).parent.mkdir(parents=True, exist_ok=True)
        (directory / relative).write_bytes(relative.encode())
    return {"core_wasm_dir": str(directory),
            "expect": {name: hashlib.sha256(relative.encode()).hexdigest() for name, relative in MODULES.items()}}


def minimal_request(tmp_path: Path, mode: str = "run") -> dict:
    x = tmp_path / "x.f64le"
    x.write_bytes(bytes(16))
    case = {"id": "utilities.hotelling_t2/a", "method": "utilities.hotelling_t2", "params": {"alpha": 0.05},
            "sample_ids": ["s1"], "x": {"shape": [1, 2], "f64le_file": str(x), "sha256": hashlib.sha256(bytes(16)).hexdigest()},
            "dsl_text": "{}", "envelope_text": "{}",
            "dataset_identity": {"fingerprint_profile": "sha256.raw.v1", "fingerprint": "a" * 64}}
    request = {"schema": REQUEST, "mode": mode, "runtime": stub_runtime(tmp_path / "overlay"), "cases": [case]}
    if mode == "run":
        request["seal_dir"] = str(tmp_path / "sealed")
    else:
        case["sealed_chart"] = str(tmp_path / "chart.n4a")
    return request


def test_a_well_formed_request_passes_validation_and_reaches_the_runtime_load(tmp_path):
    code, result, stderr = drive(tmp_path, minimal_request(tmp_path))
    # Stub modules match their pinned digests, so the failure is the import of a stub: a driver failure, not a refusal.
    assert code == 4 and result is None and "driver failure" in stderr


@pytest.mark.parametrize("mutate, fragment", [
    (lambda r: r.update(schema="n4m.other.v1"), "schema"),
    (lambda r: r.update(mode="seal"), "mode"),
    (lambda r: r["runtime"].pop("expect"), "runtime.expect"),
    (lambda r: r["runtime"]["expect"].pop("methods_wasm"), "runtime.expect.methods_wasm"),
    (lambda r: r["runtime"]["expect"].update(dag_ml_wasm="not-a-digest"), "runtime.expect.dag_ml_wasm"),
    (lambda r: r.update(cases=[]), "cases"),
    (lambda r: r.pop("seal_dir"), "seal_dir"),
    (lambda r: r["cases"].append(copy.deepcopy(r["cases"][0])), "unique id"),
    (lambda r: r["cases"][0].update(method="Hotelling"), "method"),
    (lambda r: r["cases"][0].update(sample_ids=["s1", "s1"]), "sample_ids"),
    (lambda r: r["cases"][0]["x"].update(shape=[2, 2]), "one row per sample ID"),
    (lambda r: r["cases"][0]["x"].update(sha256="short"), "x must be"),
    (lambda r: r["cases"][0].update(dsl_text=""), "dsl_text"),
    (lambda r: r["cases"][0].pop("envelope_text"), "envelope"),
    (lambda r: r["cases"][0]["dataset_identity"].update(fingerprint_profile="sha256.canonical.v1"), "dataset_identity"),
])
def test_an_invalid_request_is_refused_before_any_module_is_read(tmp_path, mutate, fragment):
    request = minimal_request(tmp_path)
    mutate(request)
    code, result, stderr = drive(tmp_path, request)
    assert code == 2 and result is None and "invalid request" in stderr and fragment in stderr


def test_a_replay_case_needs_its_sealed_chart(tmp_path):
    request = minimal_request(tmp_path, "replay")
    del request["cases"][0]["sealed_chart"]
    code, _, stderr = drive(tmp_path, request)
    assert code == 2 and "sealed_chart is required" in stderr


def test_a_module_that_differs_from_the_evidence_refuses_the_whole_run(tmp_path):
    request = minimal_request(tmp_path)
    request["runtime"]["expect"]["methods_wasm"] = "0" * 64
    code, result, stderr = drive(tmp_path, request)
    assert code == 3 and "runtime refused" in stderr
    assert result["cases"] == [] and "methods_wasm" in result["refused_run"] and "dag_ml_wasm" not in result["refused_run"]


def test_a_missing_module_refuses_the_whole_run(tmp_path):
    request = minimal_request(tmp_path)
    (tmp_path / "overlay" / MODULES["dag_chart_host"]).unlink()
    code, result, _ = drive(tmp_path, request)
    assert code == 3 and "dag_chart_host" in result["refused_run"] and "unreadable" in result["refused_run"]


def test_another_node_than_the_evidence_refuses_the_run(tmp_path):
    request = minimal_request(tmp_path)
    request["runtime"]["expect"]["node_version"] = "v0.0.0"
    code, result, _ = drive(tmp_path, request)
    assert code == 3 and "is not the expected v0.0.0" in result["refused_run"]


def test_the_result_text_keeps_negative_zero_and_compares_it_with_its_sign():
    found = node_eval("""
      const wire = { values: [-0, 0, 1.5, 'NaN', 3] };
      console.log(JSON.stringify({
        text: driver.stringify(wire), zero_vs_negative_zero: driver.sameWire(0, -0),
        negative_zero_twice: driver.sameWire({ a: [-0] }, { a: [-0] }), nan_twice: driver.sameWire(NaN, NaN),
        shape_differs: driver.sameWire([1], [1, 2]), key_differs: driver.sameWire({ a: 1 }, { b: 1 }),
      }));""")
    assert found["text"] == '{"values":[-0.0,0,1.5,"NaN",3]}'
    assert json.loads(found["text"])["values"][0] == 0 and str(json.loads(found["text"])["values"][0]) == "-0.0"
    assert found["zero_vs_negative_zero"] is False and found["negative_zero_twice"] is True
    assert found["nan_twice"] is True and found["shape_differs"] is False and found["key_differs"] is False


@pytest.mark.skipif(not REAL or not Path(REAL).is_file(), reason="N4M_Q_WASM_PROCEDURE_ENV names no ready run request")
def test_a_real_run_measures_what_the_owner_runs_and_a_cold_replay_reproduces_it(tmp_path):
    request = json.loads(Path(REAL).read_text())
    assert request["schema"] == REQUEST and request["mode"] == "run"
    base = Path(REAL).resolve().parent  # the driver resolves relative paths against the request file; the copy moves
    request["runtime"]["core_wasm_dir"] = str(base / request["runtime"]["core_wasm_dir"])
    for item in request["cases"]:
        item["x"]["f64le_file"] = str(base / item["x"]["f64le_file"])
    request["cases"] = request["cases"][:3]
    request["seal_dir"] = str(tmp_path / "sealed")
    code, result, stderr = drive(tmp_path, request, "run")
    assert code == 0, stderr
    assert result["schema"] == RESULT and result["runtime"]["node_version"] == node_version()
    assert set(MODULES) == set(result["runtime"]["modules"])
    assert result["runtime"]["methods"]["controller_version"] == result["runtime"]["controller_version"]
    measured = [case for case in result["cases"] if case["status"] == "measured"]
    for case in result["cases"]:
        if case["status"] == "refused":
            assert case["refusal"] and case["outputs"] is None and case["result_fingerprint"] is None
    assert measured, "no case was measured: " + "; ".join(c["refusal"] for c in result["cases"])
    for case in measured:
        assert all(value is True for key, value in case["checks"].items() if value is not None), case["checks"]
        assert case["checks"]["fit_free"] and case["checks"]["predict_replay_in_cohort_order_equal_direct"]
        assert case["sealed_chart"]["sha256"] == hashlib.sha256(Path(case["sealed_chart"]["path"]).read_bytes()).hexdigest()
    # a cold replay of the sealed charts, in another fresh process
    replay = copy.deepcopy(request)
    replay["mode"] = "replay"
    sealed = {case["id"]: case["sealed_chart"] for case in measured}
    replay["cases"] = [{**item, "sealed_chart": sealed[item["id"]]["path"], "sealed_chart_sha256": sealed[item["id"]]["sha256"]}
                       for item in request["cases"] if item["id"] in sealed]
    code, cold, stderr = drive(tmp_path, replay, "replay")
    assert code == 0, stderr
    by_id = {case["id"]: case for case in measured}
    for case in cold["cases"]:
        assert case["status"] == "measured" and case["checks"]["reproduces_archived_result"] is True, case
        assert case["result_fingerprint"] == by_id[case["id"]]["result_fingerprint"]
        assert case["replay"]["archived_result_fingerprint"] == case["replay"]["fresh_result_fingerprint"]
    # a case whose input differs from its declared digest is refused, never measured
    tampered = copy.deepcopy(request)
    tampered["cases"] = tampered["cases"][:1]
    tampered["cases"][0]["x"]["sha256"] = "0" * 64
    code, refused, _ = drive(tmp_path, tampered, "tampered")
    assert code == 0 and refused["cases"][0]["status"] == "refused" and refused["cases"][0]["refusal_source"] == "input_contract"
