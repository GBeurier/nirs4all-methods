"""Check that matched classifier cohorts are recomputed field by field before projection."""

import hashlib
import json
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import matched_route_evidence
from benchmarks.cross_binding.matched_classification_evidence import (
    BINDING_TOLERANCE,
    PROFILE,
    SCOPE,
    WASM_PROFILE,
    project_classification_case,
    verify_classification_case,
)
from benchmarks.cross_binding.pipeline_qualification import (
    classification_check,
    compare_classification,
)
from benchmarks.cross_binding.tests.test_multi_target_prediction_identity import NODE

ROOT = Path(__file__).resolve().parents[1]
METHOD, SCENARIO = "models.classification.pls_qda", "holdout-1"
CASE = f"{SCENARIO}-matched-routes"
DATASET, REVISION = "d" * 64, "r" * 40
IDS, CLASSES = ["e1", "e2", "e3"], ["cedar", "fir"]
DATA = {"fit": {"sample_ids": ["f1", "f2", "f3", "f4"], "x": [[0.5, 1.0], [1.5, 0.0], [2.0, 1.0], [0.0, 2.5]],
                "y": [0, 1, 0, 1]},
        "evaluate": {"sample_ids": IDS, "x": [[1.0, 1.0], [2.0, 0.5], [0.5, 2.0]]}, "classes": CLASSES}
EFFECTIVE = {key: hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest() for key, values in (
    ("x_train", DATA["fit"]["x"]), ("y_train", DATA["fit"]["y"]), ("x_eval", DATA["evaluate"]["x"]))}
STEP = {"id": "test", "kind": "classifier", "method": METHOD, "params": {"n_components": 1},
        "observation": "prediction_probabilities"}
RECIPE = {"language": "python", "profile": PROFILE, "engine": "legacy",
          "pipeline": [{"id": "folds", "kind": "cross_validation"},
                       {**STEP, "operator": "n4m.roles.PLSQDA", "operand": "binding"}]}
PYTHON = {"sdk_version": "1.4.15", "engine": "legacy", "python": "3.11.15", "methods_version": "1.6.0",
          "library_revision": REVISION, "effective_input_raw_f64le_sha256": EFFECTIVE}
LIBRARIES = {"dev-release": "a" * 64, "blas-on": "b" * 64}


def outputs(scores_shift=0.0, labels=("cedar", "fir", "cedar"), fields=("decision_scores", "prediction_probabilities")):
    values = {"prediction_labels": list(labels),
              "decision_scores": [[1.0 + scores_shift, -1.0], [-0.5, 0.5], [2.0, -2.0]],
              "prediction_probabilities": [[0.75, 0.25], [0.25, 0.75], [0.875, 0.125]]}
    return [{"name": name, "sample_ids": IDS, "classes": CLASSES, "values": values[name]}
            for name in ("prediction_labels", *fields)]


class Cohort:
    """Synthetic archives with real files, so archive fingerprints are recomputed from bytes."""

    def __init__(self, root: Path, monkeypatch):
        self.root, self.stored = root, {}
        monkeypatch.setattr(matched_route_evidence, "read_archives",
                            lambda paths, sdk, node: [deepcopy(self.stored[path.stem]) for path in paths])

    def seal(self, folder, case_id, run_id, role, recipe, runtime, result):
        path = self.root / folder / case_id / f"{run_id}.n4a"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(run_id.encode())
        self.stored[run_id] = {"dataset": DATA, "datasetSha256": DATASET, "recipe": recipe, "result": {"outputs": result},
                               "run": {"method": METHOD, "scenario": case_id, "mode": "in-n4a", "role": role,
                                       "runtime": runtime}}
        return {"id": run_id, "mode": "in-n4a", "role": role, "runtime": runtime, "archive": f"{case_id}/{run_id}.n4a"}

    def sha(self, folder, case_id, run_id):
        return hashlib.sha256((self.root / folder / case_id / f"{run_id}.n4a").read_bytes()).hexdigest()


def check(kind, left, right, left_id, right_id, tolerance, **extra):
    return {**classification_check({"outputs": left}, {"outputs": right}, tolerance, left_id, right_id),
            "comparison_kind": kind, "dataset_sha256": DATASET, "comparison_scope": SCOPE, **extra}


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    archives = Cohort(tmp_path, monkeypatch)
    reference_out = outputs(fields=("prediction_probabilities",))
    reference_out[1]["values"] = [[0.75, 0.25], [0.25 + 1e-9, 0.75 - 1e-9], [0.875, 0.125]]
    source_out = outputs(fields=("prediction_probabilities",))
    reference_recipe = deepcopy(RECIPE)
    reference_recipe["pipeline"][-1].update(operator="pls::simpls.fit + MASS::qda", operand="reference")
    reference = {"id": f"{SCENARIO}-reference", "comparisons": [], "runs": [archives.seal(
        "reference", f"{SCENARIO}-reference", "python-reference", "reference", reference_recipe,
        {**PYTHON, "reference_versions": {"R": "4.3.3", "pls": "2.8-5", "MASS": "7.3"}}, reference_out)]}
    source = {"id": SCENARIO, "comparisons": compare_classification(source_out, reference_out, 1e-6),
              "runs": [archives.seal("preview", SCENARIO, "python-binding", "binding", RECIPE,
                                     {**PYTHON, "native_library_sha256": "8" * 64}, source_out)]}
    source_sha = archives.sha("preview", SCENARIO, "python-binding")
    portable_out, blas_out = outputs(), outputs(scores_shift=4e-15)
    builds = {"dev-release": portable_out, "blas-on": blas_out}
    runs = [archives.seal("routes", CASE, f"python-{build}", "binding" if build == "dev-release" else "variant", RECIPE,
                          {**PYTHON, "build_profile": build, "native_library_sha256": LIBRARIES[build],
                           "input_archive_sha256": source_sha, "backend_dispatch": []}, result)
            for build, result in builds.items()]
    wasm_recipe = {"language": "JavaScript", "inputProfile": WASM_PROFILE,
                   "pipeline": [{"class": f"n4m:{METHOD}", "params": STEP["params"]}]}
    runs.append(archives.seal("routes", CASE, "wasm-core-sdk", "binding", wasm_recipe, {
        "methods_revision": REVISION, "effective_input_raw_f64le_sha256": EFFECTIVE, "methods_version": "1.6.0",
        "sdk_version": "0.5.0", "entrypoint": "N4mRolePipeline.fit", "node": "v22", "methodsWasmSha256": "w" * 64,
    }, portable_out))
    comparisons = [
        check("pipeline_vs_sealed_binding", portable_out, source_out, "python-dev-release", "python-binding", 0.0,
              right_archive_sha256=source_sha),
        check("pipeline_vs_reference", portable_out, reference_out, "python-dev-release", "python-reference", 1e-6),
        check("pipeline_variant_vs_portable", blas_out, portable_out, "python-blas-on", "python-dev-release",
              BINDING_TOLERANCE),
        check("pipeline_binding_vs_portable", portable_out, portable_out, "wasm-core-sdk", "python-dev-release",
              BINDING_TOLERANCE),
    ]
    case = {"id": CASE, "runs": runs, "comparisons": comparisons}
    rust = []
    for build, result in builds.items():
        operand_sha = archives.sha("routes", CASE, f"python-{build}")
        run_id = f"rust-core-dynamic-{build}"
        recipe = {"language": "Rust", "pipeline": [{"id": "learner", "operator": f"n4m:{METHOD}",
                                                    "params": STEP["params"]}]}
        runtime = {"build_profile": build, "library_revision": REVISION, "native_library_sha256": LIBRARIES[build],
                   "input_archive_sha256": operand_sha, "fitted_state_replay_exact": True,
                   "methods_binding_linkage": "dynamic",
                   "effective_input_raw_f64le_sha256": EFFECTIVE, "execution_api": "N4mRolePipeline",
                   "native_version": "1.6.0", "core_version": "0.5.0", "core_revision": "c" * 40,
                   "methods_crate_version": "0.4.2", "rust_executable_sha256": "e" * 64}
        sealed = archives.seal(f"rust-{build}", f"{CASE}-rust-core", run_id,
                               "binding" if build == "dev-release" else "variant", recipe, runtime, result)
        row = classification_check({"outputs": result}, {"outputs": result}, BINDING_TOLERANCE, run_id,
                                   f"python-{build}")
        rust.append({"id": f"{CASE}-rust-core", "runs": [sealed], "comparisons": [{
            **{key: row[key] for key in ("left", "right", "fields", "tolerance", "status")},
            "right_archive_sha256": operand_sha, "dataset_sha256": DATASET}]})
    wasm_sha = archives.sha("routes", CASE, "wasm-core-sdk")
    replay = {"sourceArchiveSha256": wasm_sha, "operation": "refit and classify", "tolerance": 0,
              "datasetSha256": DATASET, "comparisons": [{"archiveSha256": wasm_sha, "passed": True,
                                                         "maxAbsoluteDifference": 0, "differentLabels": 0}]}
    controls = [(tmp_path / "reference", reference), (tmp_path / "preview", source),
                *((tmp_path / f"rust-{build}", host) for build, host in zip(builds, rust, strict=True))]
    return {"directory": tmp_path / "routes", "case": case, "controls": controls, "replays": [replay],
            "stored": archives.stored}


def verify(cohort):
    return verify_classification_case(cohort["directory"], METHOD, cohort["case"], None, None,
                                      tuple(cohort["controls"]), tuple(cohort["replays"]))


def test_projects_every_route_with_its_archive_and_same_field_checks(cohort):
    scenario, item = project_classification_case(verify(cohort), METHOD, CASE)
    assert [row["name"] for row in scenario["variants"]] == ["BLAS build", "Core WASM SDK", "Core Rust SDK · dynamic"]
    assert [link["path"].rsplit("/", 1)[1] for link in item["variantArchives"]] == [
        "python-blas-on.n4a", "wasm-core-sdk.n4a", "rust-core-dynamic-dev-release.n4a"]
    assert item["referenceScenario"] == f"{SCENARIO}-reference"
    assert item["reference"].endswith("/python-reference.n4a") and item["native"].endswith("/python-dev-release.n4a")
    assert [field["field"] for field in item["classOutputs"]] == ["prediction_labels", "prediction_probabilities"]
    assert item["classOutputs"][1]["atol"] == 1e-6
    assert scenario["reference"]["language"] == "R" and scenario["reference"]["version"] == "2.8-5 / 7.3"
    assert [check["right"] for check in item["hostChecks"]] == ["python-dev-release", "python-blas-on"]
    assert all(row["nativeCheck"] == "pass" for row in scenario["variants"])


def test_rejects_a_changed_reference_tolerance(cohort):
    row = next(row for row in cohort["case"]["comparisons"] if row["comparison_kind"] == "pipeline_vs_reference")
    row.update(tolerance=1e-3)
    with pytest.raises(ValueError, match="operands or tolerance"):
        verify(cohort)


def test_rejects_a_reference_with_a_field_outside_the_declared_one(cohort):
    cohort["stored"]["python-reference"]["result"]["outputs"] = outputs()
    with pytest.raises(ValueError, match="same graph on the same dataset"):
        verify(cohort)


def test_rejects_an_inexact_wasm_replay(cohort):
    cohort["replays"][0]["comparisons"][0]["differentLabels"] = 1
    with pytest.raises(ValueError, match="did not reproduce"):
        verify(cohort)


def test_rejects_a_rust_result_compared_with_another_build(cohort):
    _, host = cohort["controls"][-1]
    host["comparisons"][0]["right_archive_sha256"] = cohort["case"]["comparisons"][0]["right_archive_sha256"]
    with pytest.raises(ValueError, match="Rust host identity"):
        verify(cohort)


def test_rejects_a_recorded_build_difference_that_the_archives_do_not_show(cohort):
    row = next(row for row in cohort["case"]["comparisons"] if row["comparison_kind"] == "pipeline_variant_vs_portable")
    row["fields"][1]["maximum_absolute_difference"] = 0.0
    with pytest.raises(ValueError, match="differs from the archives"):
        verify(cohort)


BROWSER = r"""
import { pathToFileURL } from "node:url";
const [root, payload] = process.argv.slice(1);
const { classificationComparison } = await import(pathToFileURL(`${root}/pipeline_archive_evidence.mjs`));
const { binding, reference } = JSON.parse(payload);
const attempt = f => { try { const { field, numericDelta, membershipDifferences } = f(); return { field, numericDelta, membershipDifferences }; } catch (error) { return `error: ${error.message}`; } };
const scenario = reference.run.scenario;
const sameScenario = { ...reference, run: { ...reference.run, scenario: binding.run.scenario } };
console.log(JSON.stringify({
  separate: attempt(() => classificationComparison(binding, reference, scenario)),
  noScenario: attempt(() => classificationComparison(binding, reference)),
  wrongScenario: attempt(() => classificationComparison(binding, reference, "other")),
  sameScenarioExtraField: attempt(() => classificationComparison(binding, sameScenario)),
}));
"""


@pytest.mark.skipif(NODE is None, reason="Node.js 18 or newer is required")
def test_browser_selects_the_reference_field_by_name_only_for_a_separate_reference():
    def record(scenario, role, result):
        return {"run": {"method": METHOD, "scenario": scenario, "role": role}, "datasetSha256": DATASET,
                "dataset": {"classes": CLASSES, "evaluate": {"sample_ids": IDS, "y": [0, 1, 0]}},
                "result": {"outputs": result}}

    reference_out = outputs(fields=("prediction_probabilities",))
    reference_out[1]["values"][0] = [0.5, 0.5]
    payload = {"binding": record(CASE, "binding", outputs()),
               "reference": record(f"{SCENARIO}-reference", "reference", reference_out)}
    observed = json.loads(subprocess.run(
        [NODE, "--input-type=module", "-e", BROWSER, str(ROOT), json.dumps(payload)],
        capture_output=True, text=True, check=True).stdout)
    assert observed["separate"] == {"field": "prediction_probabilities", "numericDelta": 0.25,
                                    "membershipDifferences": 0}
    assert observed["noScenario"].startswith("error: Expected a reference archive")
    assert observed["wrongScenario"].startswith("error: Expected a reference archive")
    assert observed["sameScenarioExtraField"].startswith("error:")
