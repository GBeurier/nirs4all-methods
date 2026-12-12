"""Check that matched classifier cohorts are recomputed field by field before projection."""

import hashlib
import json
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import (
    matched_classification_evidence,
    matched_route_evidence,
)
from benchmarks.cross_binding.classification_third_party import (
    PROFILES as THIRD_PARTY_PROFILES,
)
from benchmarks.cross_binding.classification_third_party import (
    SIMPLS_CALL_TEXT,
    classification_library_recipe,
    declared_profile,
    outputs_sha256,
)
from benchmarks.cross_binding.matched_classification_evidence import (
    BINDING_TOLERANCE,
    PROFILE,
    SCOPE,
    WASM_PROFILE,
    cpp_is_exact,
    project_classification_case,
    verify_classification_case,
)
from benchmarks.cross_binding.pipeline_qualification import (
    DAG_CLASSIFICATION_WIRE,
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


def dag_outputs(portable_out):
    """The DAG-ML host result of the portable fields: class ids beside the labels, one named column per class."""
    result = []
    for output in deepcopy(portable_out):
        if output["name"] == "prediction_labels":
            output.update(class_ids=[CLASSES.index(value) for value in output["values"]], target_names=["class"],
                          dag_port="oof")
        else:
            output.update(columns=[f"class:{name}" for name in CLASSES],
                          dag_port={"decision_scores": "decision_scores",
                                    "prediction_probabilities": "probabilities"}[output["name"]])
        result.append(output)
    return result


def dag_recipe(host):
    return {"language": {"r": "R", "octave": "GNU Octave"}[host], "host": host, "compute_dtype": "float64",
            "controller": f"controller:methods.{host}.regression 1.0.0 (host controller)", "method": METHOD,
            "params": STEP["params"], "task": "classification", "target_name": "class", "class_order": CLASSES,
            "operator": {"type": "N4mRolePipeline", "steps": [{"methodId": METHOD, "params": STEP["params"]}]},
            "prediction_ports": ["oof", "decision_scores", "probabilities"],
            "field_ports": {"prediction_labels": "oof", "decision_scores": "decision_scores",
                            "prediction_probabilities": "probabilities"},
            "source_case": {"cpp_reference_archive_sha256": "c" * 64, "dataset_sha256": DATASET},
            "dag_cv": {"folds": 3, "entrypoint": "x -> dag-ml-cli run-process-dsl-cv-refit-replay"},
            "refit_holdout": {"persistent_raw_bridge": True, "replay_targets": None}}


def dag_runtime(host):
    common = {"dag_ml_extension_sha256": "1" * 64, "dag_source_commit": "d" * 40, "dag_source_dirty": False,
              "dag_cli_sha256": "2" * 64, "dag_cli_version": "dag-ml-cli 0.7.1", "native_library_sha256": LIBRARIES["dev-release"],
              "methods_revision": REVISION, "lane_driver_sha256": "3" * 64}
    if host == "r":
        return {**common, "r_sdk_commit": "e" * 40, "r_sdk_dirty": False, "r_sdk_controller_sha256": "4" * 64,
                "r_packages": ["R version 4.3.3 (2024-02-29) ", "nirs4all 0.8.0 /lib/nirs4all", "n4m 1.6.0 /lib/n4m",
                               "dagml 0.7.1 /lib/dagml", "jsonlite 2.0.0 /lib/jsonlite"]}
    return {**common, "octave_version": "GNU Octave, version 10.3.0", "role_pipeline_mex_sha256": "5" * 64,
            "dag_octave_adapter_sha256": "6" * 64, "dag_octave_helper_sha256": "7" * 64,
            "dag_octave_binding": {name: "8" * 64 for name in ("cvRefitPredict.m", "initialFullRefit.m",
                                                               "predictInitialFullRefit.m")}}


def dag_observations():
    return {"class_order": CLASSES, "refit_fit_class_ids": [0, 1], "cold_hydrate_class_ids": [0, 1],
            "refit_inputs_equal_cpp_effective_inputs": {"x_train": True, "y_train_class_ids": True},
            "refit_rows_are_calibration_rows_in_order": True, "cold_predict_rows_are_heldout_rows_by_id": True,
            "cold_predict_never_fits": True,
            "dag_cv": {"fit_cv_result_count": 3, "refit_result_count": 1, "oof_ids_cover_calibration": True}}


class Cohort:
    """Synthetic archives with real files, so archive fingerprints are recomputed from bytes."""

    def __init__(self, root: Path, monkeypatch):
        self.root, self.stored = root, {}
        self.wires = []
        monkeypatch.setattr(matched_route_evidence, "read_archives", self.read)

    def read(self, paths, sdk, node, wires=None):
        self.wires.append(wires)
        return [deepcopy(self.stored[path.stem]) for path in paths]

    def seal(self, folder, case_id, run_id, role, recipe, runtime, result, *, run=None, wire=None, observations=None):
        path = self.root / folder / case_id / f"{run_id}.n4a"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(run_id.encode())
        self.stored[run_id] = {"dataset": DATA, "datasetSha256": DATASET, "recipe": recipe,
                               "result": {"outputs": result, **({"observations": observations} if observations else {})},
                               "run": {"method": METHOD, "scenario": case_id, "mode": "in-n4a", "role": role,
                                       "runtime": runtime, **(run or {})},
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               **({"wire": wire} if wire else {})}
        return {"id": run_id, "mode": "in-n4a", "role": role, "runtime": runtime, "archive": f"{case_id}/{run_id}.n4a",
                **({"wire": wire} if wire else {})}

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
            "stored": archives.stored, "archives": archives, "portable_out": portable_out, "root": tmp_path}


@pytest.fixture
def dag_cohort(cohort):
    """The cohort with a sealed R SDK and a GNU Octave DAG-ML classification result of the portable fields."""
    archives, portable_out, root = cohort["archives"], cohort["portable_out"], cohort["root"]
    portable_sha = archives.sha("routes", CASE, "python-dev-release")
    for host in ("r", "octave"):
        run_id = f"{host}-dag-binding"
        result = dag_outputs(portable_out)
        sealed = archives.seal(f"dag-{host}", SCENARIO, run_id, "binding", dag_recipe(host), dag_runtime(host), result,
                               run={"host": host}, wire=DAG_CLASSIFICATION_WIRE, observations=dag_observations())
        row = classification_check({"outputs": result}, {"outputs": portable_out}, BINDING_TOLERANCE, run_id,
                                   "python-dev-release")
        replay_record = {"archive_sha256": archives.stored[run_id]["sha256"], "host": host, "method": METHOD,
                         "outputs_identical": True, "observations_identical": True, "dag_cv_scores_identical": True,
                         "pass": True}
        cohort["controls"].append((root / f"dag-{host}", {
            "id": SCENARIO, "runs": [sealed], "replay": replay_record, "comparisons": [{
                **{key: row[key] for key in ("left", "right", "fields", "tolerance", "status")},
                "right_archive_sha256": portable_sha, "dataset_sha256": DATASET}]}))
    return cohort


VERSIONS = {"R": "4.3.3", "pls": "2.8-5", "scikit-learn": "1.4.2", "numpy": "1.26.4", "scipy": "1.11.4"}


def shifted(shift):
    result = outputs(fields=("prediction_probabilities",))
    result[1]["values"] = [[row[0] + shift, row[1] - shift] for row in result[1]["values"]]
    return result


def add_third(cohort, profile, *, shift=0.0, cpp_sha=None, cpp_out=None):
    """Seal one third-party run of the case, compared with the portable pipeline, the reference and (chains) the C++ run."""
    archives, root = cohort["archives"], cohort["root"]
    portable_sha = archives.sha("routes", CASE, "python-dev-release")
    reference_sha = archives.sha("reference", f"{SCENARIO}-reference", "python-reference")
    result = shifted(shift)
    observation = {"call": profile.call}
    if profile.equivalent:
        observation["simpls_call"] = SIMPLS_CALL_TEXT.format(k=STEP["params"]["n_components"])
    runtime = {"sdk": "nirs4all", "entrypoint": "nirs4all.run", "engine": "legacy", "engine_receipt": {"engine": "legacy"},
               "sdk_version": "1.4.15", "python": "3.11.14", "sdk_git_commit": "1" * 40, "sdk_source_dirty": False,
               "qualification_git_commit": "2" * 40, "qualification_source_dirty": False, "dataset_sha256": DATASET,
               "reference_versions": {key: VERSIONS[key] for key in profile.identity},
               "third_party_observation": observation,
               **({"direct_outputs_sha256": outputs_sha256(result)} if profile.equivalent else {})}
    control_id = profile.case_id(SCENARIO)
    sealed = archives.seal("third", control_id, profile.run_id, "third_party", classification_library_recipe(RECIPE, profile),
                           runtime, result)
    reference_out = cohort["stored"]["python-reference"]["result"]["outputs"]
    rows = [
        {**classification_check({"outputs": cohort["portable_out"]}, {"outputs": result}, 1e-6, "python-dev-release",
                                profile.run_id), "comparison_kind": "third_party_vs_pipeline", "dataset_sha256": DATASET,
         "comparison_scope": SCOPE, "left_archive_sha256": portable_sha},
        {**classification_check({"outputs": reference_out}, {"outputs": result}, 1e-6, "python-reference",
                                profile.run_id), "comparison_kind": "third_party_vs_reference",
         "dataset_sha256": DATASET, "comparison_scope": SCOPE, "reference_archive_sha256": reference_sha},
    ]
    if profile.equivalent:
        rows.append({**classification_check({"outputs": cpp_out}, {"outputs": result}, 1e-6, "n4m-cpp-pipeline",
                                            profile.run_id), "comparison_kind": "third_party_vs_cpp_reference",
                     "dataset_sha256": DATASET, "comparison_scope": SCOPE, "cpp_reference_archive_sha256": cpp_sha})
    cohort["controls"].append((root / "third", {"id": control_id, "runs": [sealed], "comparisons": rows}))


def seal_cpp(cohort, monkeypatch, shift=0.0):
    """The n4m C++ pipeline run sealed beside the routes, read back through Core like every other archive."""
    archives = cohort["archives"]
    out = outputs()  # the C++ pipeline run holds every binding field, labels included
    out[2]["values"] = [[row[0] + shift, row[1] - shift] for row in out[2]["values"]]
    archives.seal("routes", f"{CASE}/native-cpp", "cpp-sdk-reference", "reference", RECIPE, dict(PYTHON), out)
    monkeypatch.setattr(matched_classification_evidence, "read_archive",
                        lambda path, sdk, node: deepcopy(archives.stored[path.stem]))
    return archives.sha("routes", f"{CASE}/native-cpp", "cpp-sdk-reference"), out


@pytest.fixture
def third_cohort(cohort):
    """The cohort with a sealed scikit-learn composition run of the same case, compared with both archives."""
    add_third(cohort, declared_profile(METHOD))
    return cohort


@pytest.fixture
def chain_cohort(cohort, monkeypatch):
    """The cohort with a declared composition that differs, the independent R pls -> scikit-learn chain and the C++ run."""
    cpp_sha, cpp_out = seal_cpp(cohort, monkeypatch)
    declared, chain = THIRD_PARTY_PROFILES[METHOD][:2]
    add_third(cohort, declared, shift=0.1)
    add_third(cohort, chain, cpp_sha=cpp_sha, cpp_out=cpp_out)
    cohort["cpp"] = (cpp_sha, cpp_out)
    return cohort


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
const attempt = f => { try { const { numericFields, membershipDifferences } = f(); return { numericFields, membershipDifferences }; } catch (error) { return `error: ${error.message}`; } };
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
    assert observed["separate"] == {
        "numericFields": [{"field": "prediction_probabilities", "maximumAbsoluteDifference": 0.25}],
        "membershipDifferences": 0,
    }
    assert observed["noScenario"].startswith("error: Expected a reference archive")
    assert observed["wrongScenario"].startswith("error: Expected a reference archive")
    assert observed["sameScenarioExtraField"].startswith("error:")


def dag(cohort, host):
    (control,) = (control for _, control in cohort["controls"]
                  if control["runs"][0]["id"] == f"{host}-dag-binding")
    return control


def test_projects_the_r_and_octave_dag_classification_hosts_beside_the_other_routes(dag_cohort):
    cohort = dag_cohort
    verified = verify(cohort)
    assert [host["host"] for host in verified["dag_hosts"]] == ["octave", "r"]
    scenario, item = project_classification_case(verified, METHOD, CASE)
    rows = {row["bindingRoute"]: row for row in scenario["variants"] if row.get("bindingRoute") in {"r", "octave"}}
    assert [(row["language"], row["name"], row["nativeCheck"], row["version"]) for row in rows.values()] == [
        ("Octave", "Octave MEX via DAG-ML", "pass", "1.6.0"), ("R", "R SDK · DAG-ML", "pass", "1.6.0")]
    assert "0 different labels" in rows["r"]["note"] and "Archive V2" in rows["r"]["note"]
    assert "recorded by the lane" in rows["octave"]["note"] and "R 4.3.3" in rows["r"]["note"]
    assert [link["path"].rsplit("/", 1)[1] for link in item["variantArchives"]][-2:] == [
        "octave-dag-binding.n4a", "r-dag-binding.n4a"]
    assert [check["left"] for check in item["hostChecks"]][-2:] == ["octave-dag-binding", "r-dag-binding"]
    assert cohort["archives"].wires[-1] == [DAG_CLASSIFICATION_WIRE]


@pytest.mark.parametrize("name, mutate, message", [
    ("a changed score", lambda c: c["stored"]["r-dag-binding"]["result"]["outputs"][1]["values"][0].__setitem__(0, 1.5),
     "recorded comparison differs"),
    ("another class order", lambda c: c["stored"]["r-dag-binding"]["recipe"].__setitem__("class_order", ["fir", "cedar"]),
     "class order"),
    ("another dataset", lambda c: c["stored"]["octave-dag-binding"].__setitem__("datasetSha256", "e" * 64),
     "dataset differs from the portable archive"),
    ("another Methods library", lambda c: c["stored"]["r-dag-binding"]["run"]["runtime"].__setitem__(
        "native_library_sha256", "9" * 64), "Methods library differs"),
    ("a dirty DAG-ML commit", lambda c: dag(c, "r")["runs"][0]["runtime"].__setitem__("dag_source_dirty", True),
     "DAG-ML commit is not recorded clean"),
    ("an unrecorded R package version", lambda c: c["stored"]["r-dag-binding"]["run"]["runtime"].__setitem__(
        "r_packages", ["R version 4.3.3 (2024-02-29) ", "nirs4all 0.8.0 /lib"]), "unrecorded host package version"),
    ("a field the portable archive lacks", lambda c: c["stored"]["octave-dag-binding"]["result"]["outputs"].pop(),
     "fields differ from the portable archive"),
    ("another held-out order", lambda c: c["stored"]["r-dag-binding"]["result"]["outputs"][0].__setitem__(
        "sample_ids", ["e2", "e1", "e3"]), "identities or DAG port"),
    ("an unknown host run", lambda c: c["stored"]["r-dag-binding"]["run"].__setitem__("host", "matlab"),
     "run identity"),
    ("a role that is no binding", lambda c: c["stored"]["r-dag-binding"]["run"].__setitem__("role", "reference"),
     "archive differs from the receipt run"),
    ("no cold replay", lambda c: dag(c, "octave").pop("replay"), "recorded cold replay"),
    ("a cold replay of another archive", lambda c: dag(c, "r")["replay"].__setitem__("archive_sha256", "0" * 64),
     "recorded cold replay"),
    ("an inexact cold replay", lambda c: dag(c, "octave")["replay"].__setitem__("outputs_identical", False),
     "recorded cold replay"),
])
def test_a_dag_classification_host_that_is_not_the_scope_it_names_is_refused(dag_cohort, name, mutate, message):
    cohort = dag_cohort
    mutate(cohort)
    with pytest.raises(ValueError, match=message):
        verify(cohort)


def test_the_dag_wire_is_declared_by_the_receipt_and_never_inferred(dag_cohort):
    cohort = dag_cohort
    del dag(cohort, "r")["runs"][0]["wire"]
    with pytest.raises(ValueError, match="archive differs from the receipt run"):
        verify(cohort)


def test_only_dag_host_runs_may_declare_a_foreign_wire(dag_cohort):
    cohort = dag_cohort
    runs = cohort["case"]["runs"]
    runs[0]["wire"] = DAG_CLASSIFICATION_WIRE
    cohort["stored"][runs[0]["id"]]["wire"] = DAG_CLASSIFICATION_WIRE
    with pytest.raises(ValueError, match="declare another archive wire"):
        verify(cohort)


def test_a_rust_run_cannot_borrow_the_dag_wire(dag_cohort):
    cohort = dag_cohort
    _, host = next(control for control in cohort["controls"] if control[1]["runs"][0]["id"].startswith("rust-core"))
    run_id = host["runs"][0]["id"]
    host["runs"][0]["wire"] = DAG_CLASSIFICATION_WIRE
    cohort["stored"][run_id]["wire"] = DAG_CLASSIFICATION_WIRE
    with pytest.raises(ValueError, match="declare another archive wire"):
        verify(cohort)


def test_two_results_of_one_dag_host_are_refused(dag_cohort):
    cohort = dag_cohort
    folder, control = next(control for control in cohort["controls"] if control[1]["runs"][0]["id"] == "r-dag-binding")
    cohort["controls"].append((folder, deepcopy(control)))
    with pytest.raises(ValueError, match="one DAG-ML host classification result per host"):
        verify(cohort)


def third_party(cohort):
    return next(control for _, control in cohort["controls"] if control["runs"][0]["role"] == "third_party")


def test_projects_the_third_party_run_as_a_library_row_with_its_archive(third_cohort):
    scenario, item = project_classification_case(verify(third_cohort), METHOD, CASE)
    (row,) = scenario["libraries"]
    assert (row["name"], row["version"], row["language"], row["status"], row["referenceCheck"]) == (
        "scikit-learn", "1.4.2", "Python", "measured", "pass")
    assert row["externalWarning"] is False and declared_profile(METHOD).call in row["symbol"]
    assert row["referenceDelta"]["metric"].endswith(" vs the portable pipeline")
    assert row["referenceDelta"]["value"] == 0.0 and row["referenceDelta"]["tolerance"] == 1e-6
    (link,) = item["libraryArchives"]
    assert link["path"] == f"{METHOD}/{CASE}/python-third-party-scikit-learn.n4a"
    assert link["sha256"] == third_cohort["stored"]["python-third-party-scikit-learn"]["sha256"]
    assert [variant["name"] for variant in scenario["variants"]] == [
        "BLAS build", "Core WASM SDK", "Core Rust SDK · dynamic"]


def test_a_case_without_third_party_runs_has_no_library_rows(cohort):
    scenario, item = project_classification_case(verify(cohort), METHOD, CASE)
    assert scenario["libraries"] == [] and "libraryArchives" not in item


@pytest.mark.parametrize("name, mutate, message", [
    ("another dataset", lambda c: c["stored"]["python-third-party-scikit-learn"].__setitem__("datasetSha256", "e" * 64),
     "dataset differs from the portable archive"),
    ("a changed score", lambda c: c["stored"]["python-third-party-scikit-learn"]["result"]["outputs"][1][
        "values"].__setitem__(0, [0.5, 0.5]), "Class probabilities|Invalid|differs"),
    ("a dirty qualification checkout", lambda c: c["stored"]["python-third-party-scikit-learn"]["run"]["runtime"]
     .__setitem__("qualification_source_dirty", True), "recorded clean"),
    ("a comparison with another reference archive",
     lambda c: third_party(c)["comparisons"][1].__setitem__("reference_archive_sha256", "0" * 64),
     "recorded third_party_vs_reference differs"),
])
def test_a_third_party_run_that_is_not_the_declared_comparison_is_refused(third_cohort, name, mutate, message):
    mutate(third_cohort)
    with pytest.raises(ValueError, match=message):
        verify(third_cohort)


def test_a_third_party_receipt_of_another_scenario_is_not_attached(third_cohort):
    third_party(third_cohort)["id"] = "holdout-2-third-party"
    with pytest.raises(ValueError, match="unknown control receipt"):
        verify(third_cohort)


def test_two_results_of_one_third_party_comparator_are_refused(third_cohort):
    folder, control = next(item for item in third_cohort["controls"] if item[1]["runs"][0]["role"] == "third_party")
    third_cohort["controls"].append((folder, deepcopy(control)))
    with pytest.raises(ValueError, match="one third-party result per declared comparator"):
        verify(third_cohort)


def library_rows(cohort):
    scenario, item = project_classification_case(verify(cohort), METHOD, CASE)
    return scenario["libraries"], item["libraryArchives"]


def test_a_confirmed_difference_is_a_warning_that_keeps_its_numeric_row_beside_the_independent_chain(chain_cohort):
    verified = verify(chain_cohort)
    assert [row["profile"].slug for row in verified["third_party"]] == ["scikit-learn", "r-pls-scikit-learn"]
    declared, chain = library_rows(chain_cohort)[0]
    assert (declared["referenceCheck"], declared["externalWarning"]) == ("informational", True)
    assert declared["referenceDelta"]["tolerance"] == 1e-6 and declared["referenceDelta"]["value"] == pytest.approx(0.1)
    assert "Documented external difference" in declared["note"] and "NIPALS" in declared["note"]
    assert (chain["referenceCheck"], chain["externalWarning"]) == ("pass", False)
    assert chain["name"] == "scikit-learn" and chain["language"] == "Python"
    assert "Hybrid R to Python chain" in chain["note"] and "pls 2.8-5" in chain["note"]
    links = library_rows(chain_cohort)[1]
    assert [link["path"].rsplit("/", 1)[1] for link in links] == [
        "python-third-party-scikit-learn.n4a", "python-third-party-r-pls-scikit-learn.n4a"]
    assert all(len(link["sha256"]) == 64 for link in links)


def test_the_library_rows_follow_the_profile_order_whatever_the_order_of_the_receipts(chain_cohort):
    chain_cohort["controls"].reverse()
    rows, links = library_rows(chain_cohort)
    assert [link["label"] for link in links] == ["scikit-learn SDK archive", "R pls to scikit-learn SDK archive"]
    assert len({link["label"] for link in links}) == len(rows) == 2
    assert links[0]["path"].rsplit("/", 1)[1] == "python-third-party-scikit-learn.n4a"


def test_a_failing_independent_chain_confirms_nothing(cohort, monkeypatch):
    cpp_sha, cpp_out = seal_cpp(cohort, monkeypatch)
    declared, chain = THIRD_PARTY_PROFILES[METHOD][:2]
    add_third(cohort, declared, shift=0.1)
    add_third(cohort, chain, shift=0.1, cpp_sha=cpp_sha, cpp_out=cpp_out)
    rows, _ = library_rows(cohort)
    assert [(row["referenceCheck"], row["externalWarning"]) for row in rows] == [("fail", False), ("fail", False)]


def test_a_cpp_run_that_is_not_the_canonical_output_confirms_nothing(cohort, monkeypatch):
    cpp_sha, cpp_out = seal_cpp(cohort, monkeypatch, shift=1e-9)
    declared, chain = THIRD_PARTY_PROFILES[METHOD][:2]
    add_third(cohort, declared, shift=0.1)
    add_third(cohort, chain, cpp_sha=cpp_sha, cpp_out=cpp_out)
    verified = verify(cohort)
    assert all(row["confirmed"] is False for row in verified["third_party"])
    assert verified["third_party"][1]["status"] == "pass"
    rows, _ = library_rows(cohort)
    assert (rows[0]["referenceCheck"], rows[0]["externalWarning"]) == ("fail", False)


def test_the_cpp_run_is_exact_only_when_it_reproduces_the_portable_pipeline(cohort):
    portable = cohort["stored"]["python-dev-release"]
    assert cpp_is_exact(portable, None)
    same = {"result": {"outputs": deepcopy(portable["result"]["outputs"])}}
    assert cpp_is_exact(portable, same)
    same["result"]["outputs"][1]["values"][0][0] += 1e-12
    assert not cpp_is_exact(portable, same)


def test_an_equivalence_chain_without_the_cpp_run_beside_the_routes_is_refused(cohort):
    _, chain = THIRD_PARTY_PROFILES[METHOD][:2]
    add_third(cohort, chain, cpp_sha="9" * 64, cpp_out=outputs(fields=("prediction_probabilities",)))
    with pytest.raises(ValueError, match="C\\+\\+ pipeline run of the scope is missing"):
        verify(cohort)


def test_a_chain_compared_with_another_cpp_archive_is_refused(chain_cohort):
    control = next(control for _, control in chain_cohort["controls"] if control["runs"][0]["id"].endswith("r-pls-scikit-learn"))
    control["comparisons"][2]["cpp_reference_archive_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="recorded third_party_vs_cpp_reference differs"):
        verify(chain_cohort)


def test_two_runs_of_one_chain_and_a_chain_of_another_method_are_refused(chain_cohort):
    folder, control = next(item for item in chain_cohort["controls"] if item[1]["runs"][0]["id"].endswith("r-pls-scikit-learn"))
    chain_cohort["controls"].append((folder, deepcopy(control)))
    with pytest.raises(ValueError, match="one third-party result per declared comparator"):
        verify(chain_cohort)
