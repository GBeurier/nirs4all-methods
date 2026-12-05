"""Host SDK sample-augmentation runs (R SDK, Core WASM, Core Rust): the structural contract, the origin-lineage comparison and the wire reader."""

import json
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import matched_route_evidence as route
from benchmarks.cross_binding.augmentation_host_evidence import (
    HOSTS,
    RUST_ENTRYPOINT,
    RUST_SDK,
    RUST_TERMINAL,
    WASM_ENTRYPOINT,
    WASM_NATIVE_SOURCE,
    WASM_SOURCE,
    WASM_TERMINAL,
    _f64_digest,
    augmentation_host_row,
    verify_augmentation_host_run,
)
from benchmarks.cross_binding.matched_route_evidence import GENERATED_ROWS_KIND, edge
from benchmarks.cross_binding.pipeline_qualification import (
    DAG_CLASSIFICATION_WIRE,
    METHODS_WIRE,
    R_AUGMENTATION_WIRE,
    RUST_AUGMENTATION_WIRE,
    WASM_AUGMENTATION_WIRE,
)

METHOD = "augmentation.noise.gaussian_noise"
SCENARIO = "tiny-seed107"
SEED = 107
ROUTE = "python-binding"
LIBRARY = "a" * 64
REVISION = "e" * 40
FIT_IDS = ["fit-1", "fit-2", "fit-3"]
HELD_IDS = ["held-1", "held-2"]
AXIS = [4000.0, 4010.0, 4020.0, 4030.0]
X = [[0.5, 1.5, 2.5, 3.5], [1.5, 2.5, 3.5, 4.5], [2.5, 3.5, 4.5, 5.5]]
Y = [1.0, 2.0, 3.0]
PARAMS = {"sigma": 0.19, "seed": SEED}
RECIPE_DIGEST = "c" * 64
METHODS_VERSION = "1.6.0+abi.2.26.0"
GENERATED = [[0.25, 1.5, 2.5, 3.5], [1.5, 2.25, 3.5, 4.5], [2.5, 3.5, 4.25, 5.5]]


def dataset():
    return {"fit": {"sample_ids": FIT_IDS, "x": X, "y": Y, "x_dtype": "float32", "axis": AXIS, "axis_unit": "cm-1"},
            "evaluate": {"sample_ids": HELD_IDS, "x": X[:2], "y": Y[:2], "x_dtype": "float32", "axis": AXIS,
                         "axis_unit": "cm-1"}}


def python_record():
    output = {"name": "spectra", "sample_ids": ["sample:3", "sample:4", "sample:5"], "axis": AXIS, "axis_unit": "cm-1",
              "dtype": "float32", "shape": [3, 4], "values": GENERATED, "partition": "generated_calibration",
              "origin_ids": FIT_IDS, "origin_sample_indices": [0, 1, 2], "y": Y}
    return {
        "wire": METHODS_WIRE, "datasetSha256": "d" * 64, "sha256": "p" * 64, "dataset": dataset(),
        "memberSha256": {"recipe": RECIPE_DIGEST},
        "run": {"method": METHOD, "scenario": SCENARIO, "mode": "in-n4a", "role": "binding",
                "runtime": {"sdk": "nirs4all", "library_revision": REVISION, "native_library_sha256": LIBRARY,
                            "methods_version": METHODS_VERSION, "seed": SEED}},
        "recipe": {"language": "Python", "pipeline": [
            {"id": "sample-control", "operator": "sample_augmentation",
             "params": {"count": 1, "selection": "all", "variation_scope": "batch"}},
            {"id": "augmenter", "operator": "n4m.roles.GaussianNoise", "params": deepcopy(PARAMS)},
            {"id": "observer", "operator": "qualification_capture_augmented_calibration"}]},
        "result": {"outputs": [output]},
    }


def r_record():
    output = {"name": "spectra", "partition": "generated_calibration",
              "sample_ids": [f"{origin}::augmentation:1" for origin in FIT_IDS], "origin_ids": FIT_IDS,
              "origin_sample_indices": [0, 1, 2], "y": Y, "axis": AXIS, "axis_unit": "cm-1", "dtype": "float64",
              "shape": [3, 4], "values": GENERATED}
    fold = {"fold_id": "fold:0", "disjoint": True, "oof_equals_fold_local": True,
            "max_abs_oof_minus_fold_local": 0, "max_abs_oof_minus_no_augmentation": 0.5,
            "max_abs_oof_minus_pre_split": 0.5}
    observations = {
        "learner_row_ids_are_base_then_generated": True, "base_rows_unchanged": True, "base_targets_unchanged": True,
        "generated_ids_are_lineage_ids": True, "generated_targets_are_origin_targets": True,
        "feature_names_unchanged": True, "predict_rows_are_heldout_rows": True, "seeds": [SEED],
        "augment_input": {"shape": [3, 4], "raw_f64le_sha256": _f64_digest(X)},
        "generated_raw_f64le_sha256": _f64_digest(GENERATED),
        "dag_cv": {"fit_cv_result_count": 3, "refit_result_count": 1, "oof_ids_cover_calibration": True,
                   "augmentation_wire": [{"sample_augmentation": {
                       "method": METHOD, "variation_scope": "batch", "count": 1, "selection": "all", "seed": SEED,
                       "spec_key": "k" * 64}}],
                   "folds": [dict(fold, fold_id=f"fold:{i}") for i in range(3)]}}
    return {
        "wire": R_AUGMENTATION_WIRE, "datasetSha256": "d" * 64, "sha256": "r" * 64, "dataset": dataset(),
        "run": {"method": METHOD, "scenario": SCENARIO, "mode": "in-n4a", "role": "binding",
                "runtime": {"R": "4.3.3", "sdk": "nirs4all-r", "sdk_version": "0.8.0", "sdk_git_commit": "9" * 40,
                            "sdk_source_dirty": "0", "n4m_r_version": "1.6.0", "n4m_r_source_commit": "7" * 40,
                            "n4m_r_so_sha256": "6" * 64, "library_revision": REVISION,
                            "native_library_sha256": LIBRARY, "seed": SEED}},
        "recipe": {"language": "R", "sdk": "nirs4all-r", "compute_dtype": "float64",
                   "source_case": {"python_recipe_sha256": RECIPE_DIGEST},
                   "pipeline": [{"id": "augmenter", "function": "nirs4all_sample_augmentation", "method": METHOD,
                                 "params": deepcopy(PARAMS), "variation_scope": "batch", "count": 1,
                                 "selection": "all", "axis": None},
                                {"id": "learner", "function": "nirs4all_controller",
                                 "name": "qualification_capture_augmented_rows"}],
                   "dag_cv": {"function": "nirs4all_dag_cv_refit_predict", "folds": 3}},
        "result": {"outputs": [output], "observations": observations},
    }


def comparison(native=None, archived=None):
    native, archived = native or python_record(), archived or r_record()
    outputs = {ROUTE: {"outputs": native["result"]["outputs"]}, "r-sdk-binding": {"outputs": archived["result"]["outputs"]}}
    return edge(outputs, ROUTE, "r-sdk-binding", GENERATED_ROWS_KIND, {"atol": 0.0, "rtol": 0.0}, binary32_right=True)


def verify(native=None, archived=None, compared=None):
    native, archived = native or python_record(), archived or r_record()
    return verify_augmentation_host_run(HOSTS["r"], METHOD, native, archived, compared or comparison(native, archived), ROUTE)


def test_a_matching_run_is_verified_and_displayed_as_an_r_host_route():
    facts = verify()
    assert facts == {"seed": SEED, "folds": 3, "axis": None, "rows": 3}
    identity, row = augmentation_host_row(r_record(), facts, comparison(), {"metric": "m", "value": 0.0, "tolerance": 0.0})
    assert identity == "r" and row["bindingRoute"] == "r" and row["implementationType"] == "binding"
    assert row["nativeCheck"] == "pass" and "not native DAG-ML parity" in row["note"]
    assert "milliseconds" not in row and "elapsed" not in row["note"]


def mutate(record_name, edit):
    def apply(native, archived):
        edit({"native": native, "archived": archived}[record_name])
    return apply


def runtime(key, value):
    return mutate("archived", lambda r: r["run"]["runtime"].__setitem__(key, value))


def step(key, value):
    return mutate("archived", lambda r: r["recipe"]["pipeline"][0].__setitem__(key, value))


def observation(key, value):
    return mutate("archived", lambda r: r["result"]["observations"].__setitem__(key, value))


def output(key, value):
    return mutate("archived", lambda r: r["result"]["outputs"][0].__setitem__(key, value))


def drop_seed(native, archived):
    del archived["recipe"]["pipeline"][0]["params"]["seed"]


def derive_state(native, archived):
    archived["recipe"]["pipeline"][0]["params"]["random_state"] = 3


def different_fold_scope(native, archived):
    archived["result"]["observations"]["dag_cv"]["folds"][1]["oof_equals_fold_local"] = False


def augmentation_invisible(native, archived):
    archived["result"]["observations"]["dag_cv"]["folds"][0]["max_abs_oof_minus_no_augmentation"] = 0.0


def other_dag_seed(native, archived):
    archived["result"]["observations"]["dag_cv"]["augmentation_wire"][0]["sample_augmentation"]["seed"] = 1


REFUSED = {
    "wire": mutate("archived", lambda r: r.__setitem__("wire", METHODS_WIRE)),
    "primary sealed by another owner": mutate("native", lambda r: r.__setitem__("wire", R_AUGMENTATION_WIRE)),
    "other scenario": mutate("archived", lambda r: r["run"].__setitem__("scenario", "another")),
    "other role": mutate("archived", lambda r: r["run"].__setitem__("role", "reference")),
    "other dataset digest": mutate("archived", lambda r: r.__setitem__("datasetSha256", "0" * 64)),
    "other dataset": mutate("archived", lambda r: r["dataset"]["fit"].__setitem__("y", [1.0, 2.0, 4.0])),
    "not the R SDK": runtime("sdk", "nirs4all"),
    "dirty R SDK": runtime("sdk_source_dirty", "1"),
    "unrecorded R SDK commit": runtime("sdk_git_commit", "dcd8a09"),
    "other Methods revision": runtime("library_revision", "f" * 40),
    "other Methods library": runtime("native_library_sha256", "b" * 64),
    "unidentified n4m R library": runtime("n4m_r_so_sha256", "short"),
    "other method": step("method", "augmentation.noise.hetero_noise"),
    "other function": step("function", "nirs4all_native_augmentation"),
    "other parameters": step("params", {"sigma": 0.2, "seed": SEED}),
    "no explicit seed": drop_seed,
    "SDK-derived random state": derive_state,
    "seed differs from the runtime": runtime("seed", SEED + 1),
    "seed differs from the observations": observation("seeds", [SEED + 1]),
    "sample scope": step("variation_scope", "sample"),
    "more than one generated row": step("count", 2),
    "selection": step("selection", "random"),
    "unlinked recipe": mutate("archived", lambda r: r["recipe"].__setitem__("source_case", {"python_recipe_sha256": "0" * 64})),
    "undeclared axis": step("axis", "dataset.wavelengths"),
    "axis in the wrong unit": step("axis", "dataset.fit.axis"),
    "held-out row as origin": output("origin_ids", ["held-1", "fit-2", "fit-3"]),
    "origins reordered": output("origin_ids", ["fit-2", "fit-1", "fit-3"]),
    "origin indices": output("origin_sample_indices", [0, 2, 1]),
    "targets not inherited": output("y", [1.0, 2.0, 9.0]),
    "other axis": output("axis", [1.0, 2.0, 3.0, 4.0]),
    "other unit": output("axis_unit", "nm"),
    "generated IDs are the origin IDs": output("sample_ids", FIT_IDS),
    "generated IDs reuse a held-out ID": output("sample_ids", ["held-1::augmentation:1", "held-2", "fit-3::augmentation:1"]),
    "repeated generated IDs": output("sample_ids", ["a", "a", "b"]),
    "other partition": output("partition", "evaluate"),
    "other shape": output("shape", [3, 5]),
    "binary32 output": output("dtype", "float32"),
    "learner saw other rows": observation("learner_row_ids_are_base_then_generated", False),
    "base rows changed": observation("base_rows_unchanged", False),
    "held-out rows changed": observation("predict_rows_are_heldout_rows", False),
    "augmenter input is not the calibration rows": observation(
        "augment_input", {"shape": [3, 4], "raw_f64le_sha256": "0" * 64}),
    "observed rows are not the sealed rows": observation("generated_raw_f64le_sha256", "0" * 64),
    "DAG augmentation seed": other_dag_seed,
    "DAG fold scope": different_fold_scope,
    "DAG cannot see the augmentation": augmentation_invisible,
    "DAG results": observation("dag_cv", {**r_record()["result"]["observations"]["dag_cv"], "refit_result_count": 0}),
}


@pytest.mark.parametrize("label", sorted(REFUSED))
def test_a_run_that_differs_in_provenance_is_refused(label):
    native, archived = python_record(), r_record()
    REFUSED[label](native, archived)
    try:
        compared = comparison(native, archived)
    except ValueError:
        return  # the shared comparison already refuses these rows
    with pytest.raises(ValueError, match="incompatible R SDK augmentation run"):
        verify(native, archived, compared)


def test_agreeing_recipes_still_need_an_explicit_seed_and_no_derived_state():
    native, archived = python_record(), r_record()
    for record in (native, archived):
        step_ = record["recipe"]["pipeline"][1 if record is native else 0]
        del step_["params"]["seed"]
    with pytest.raises(ValueError, match="no explicit seed"):
        verify(native, archived)
    native, archived = python_record(), r_record()
    for record in (native, archived):
        record["recipe"]["pipeline"][1 if record is native else 0]["params"]["random_state"] = 3
    with pytest.raises(ValueError, match="SDK-derived random state"):
        verify(native, archived)


def test_an_axis_forwarded_run_needs_a_nanometre_dataset():
    native, archived = python_record(), r_record()
    for record in (native, archived):
        for part in ("fit", "evaluate"):
            record["dataset"][part]["axis_unit"] = "nm"
    archived["result"]["outputs"][0]["axis_unit"] = "nm"
    native["result"]["outputs"][0]["axis_unit"] = "nm"
    archived["recipe"]["pipeline"][0]["axis"] = "dataset.fit.axis"
    assert verify(native, archived)["axis"] == "dataset.fit.axis"


@pytest.mark.parametrize("change", [
    {"comparison_kind": "pipeline_binding_vs_portable"}, {"left": "other"}, {"right": "other"}, {"atol": 1e-6},
    {"rtol": 1e-6}, {"right_rounded_to_binary32": False}, {"metric": "rmse_rel"},
])
def test_the_recorded_comparison_must_be_the_exact_binary32_lineage_comparison(change):
    with pytest.raises(ValueError, match="incompatible R SDK augmentation run"):
        verify(compared={**comparison(), **change})


def test_generated_rows_are_matched_by_lineage_never_by_their_ids():
    native, archived = python_record(), r_record()
    assert native["result"]["outputs"][0]["sample_ids"] != archived["result"]["outputs"][0]["sample_ids"]
    assert comparison(native, archived)["status"] == "pass"
    # The same rows from other origins, or with other targets, are not the same rows.
    for key, value in (("origin_ids", ["fit-2", "fit-1", "fit-3"]), ("y", [1.0, 2.0, 5.0]),
                       ("origin_sample_indices", [2, 1, 0]), ("axis_unit", "nm"), ("partition", "evaluate")):
        other = r_record()
        other["result"]["outputs"][0][key] = value
        with pytest.raises(ValueError, match=f"different {key}"):
            comparison(native, other)
    with pytest.raises(ValueError, match="one distinct identity per origin row"):
        other = r_record()
        other["result"]["outputs"][0]["sample_ids"] = ["x", "x", "y"]
        comparison(native, other)


def test_the_comparison_is_exact_at_binary32_storage_and_reports_a_difference():
    archived = r_record()
    rows = np.asarray(GENERATED, dtype=np.float64)
    rows[1, 2] += 1e-6  # larger than binary32 resolution at this magnitude
    archived["result"]["outputs"][0]["values"] = rows.tolist()
    result = comparison(python_record(), archived)
    assert result["status"] == "fail" and result["max_abs_error"] > 0
    unrounded = r_record()
    unrounded["result"]["outputs"][0]["values"] = (np.asarray(GENERATED) + 1e-9).tolist()
    assert comparison(python_record(), unrounded)["status"] == "pass"  # below binary32 resolution after rounding


def test_a_host_run_declares_its_wire_and_the_reader_must_return_that_wire(monkeypatch):
    seen = []

    def fake_read(archives, sdk, node, *, packaged_yaml=None, wires=None):
        seen.append(wires)
        return [r_record() for _ in archives]  # an R-sealed archive, whatever wire the caller asked for

    monkeypatch.setattr(route, "read_archives", fake_read)
    run = {"id": "r-sdk-binding", "mode": "in-n4a", "role": "binding", "runtime": r_record()["run"]["runtime"],
           "archive": f"{SCENARIO}/r-sdk-binding.n4a"}
    case = {"id": SCENARIO, "runs": [run]}
    with pytest.raises(ValueError, match="archive differs from the receipt run"):
        route.read_runs(Path("/x"), METHOD, case, Path("sdk"), "node")  # undeclared: read as a Methods archive
    assert seen == [None]  # no wire named: the reader's Methods default
    declared = {**case, "runs": [{**run, "wire": R_AUGMENTATION_WIRE}]}
    _, records = route.read_runs(Path("/x"), METHOD, declared, Path("sdk"), "node")
    assert seen[-1] == [R_AUGMENTATION_WIRE] and records["r-sdk-binding"]["wire"] == R_AUGMENTATION_WIRE


def test_a_primary_digest_alone_does_not_link_a_run_that_names_no_recipe(monkeypatch):
    native, archived = python_record(), r_record()
    primary = {"dataset_sha256": native["datasetSha256"], "records": {ROUTE: native}, "outputs": {ROUTE: native["result"]}}
    run = {"id": "r-sdk-binding", "mode": "in-n4a", "role": "binding", "wire": R_AUGMENTATION_WIRE,
           "runtime": archived["run"]["runtime"], "archive": f"{SCENARIO}/r-sdk-binding.n4a"}
    case = {"id": SCENARIO, "runs": [run], "comparisons": [{**comparison(), "left_archive_sha256": native["sha256"]}]}
    monkeypatch.setattr(route, "read_archives", lambda archives, sdk, node, *, packaged_yaml=None, wires=None: [archived])
    assert route.verify_host_receipt(Path("/x"), METHOD, case, primary, Path("sdk"), "node")["comparisons"]
    archived["recipe"]["source_case"] = {"python_recipe_sha256": "0" * 64}
    with pytest.raises(ValueError, match="does not name a verified primary archive"):
        route.verify_host_receipt(Path("/x"), METHOD, case, primary, Path("sdk"), "node")


# The reader itself, with a stub container: no Core needed to exercise the wire rules.

READER = Path(__file__).parents[1] / "pipeline_archive_evidence.mjs"
NODE = shutil.which("node")


def manifest(wire, owner, *, identity_owner=None, schema=None, fingerprint_ok=True):
    members = {}
    artifacts = []
    for kind in ("dataset", "recipe", "run", "result"):
        body = json.dumps({"mode": "in-n4a"} if kind == "run" else {"kind": kind})
        members[f"{kind}.json"] = body
        artifacts.append({
            "id": kind, "kind": kind, "owner": owner, "content_type": {"id": f"{wire}.{kind}", "version": 1},
            "identity": {"owner": identity_owner or owner, "schema": schema or f"{wire}.{kind}", "schema_version": 1,
                         "fingerprint_profile": "sha256.raw.v1", "fingerprint": ""},
            "storage": {"kind": "embedded", "root_member": f"{kind}.json", "member_paths": [f"{kind}.json"]}})
    return artifacts, members, fingerprint_ok


READ = """
import { createHash } from "node:crypto";
import { readEvidence } from %(reader)s;
const [artifacts, members, ok, wire] = JSON.parse(process.argv[1]);
for (const artifact of artifacts) {
  artifact.identity.fingerprint = createHash("sha256").update(members[artifact.storage.root_member]).digest("hex");
  if (!ok) artifact.identity.fingerprint = "0".repeat(64);
}
const open = async () => ({
  view: () => ({ readability: { manifest: { artifacts } } }),
  readMember: async path => new TextEncoder().encode(members[path]),
  close: () => {},
});
try {
  const record = await readEvidence(open, new Uint8Array([1]), wire === null ? undefined : wire);
  console.log(JSON.stringify({ wire: record.wire, members: Object.keys(record.memberSha256).sort() }));
} catch (error) {
  console.log(JSON.stringify({ error: error.message }));
}
"""


def read_with(wire, *, artifacts_from, **options):
    artifacts, members, ok = manifest(*artifacts_from, **options)
    code = READ % {"reader": json.dumps(READER.as_uri())}
    done = subprocess.run([NODE, "--input-type=module", "-e", code, json.dumps([artifacts, members, ok, wire])],
                          capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


@pytest.mark.skipif(NODE is None, reason="node is required")
class TestWireReader:
    methods = (METHODS_WIRE, "nirs4all-methods")
    r = (R_AUGMENTATION_WIRE, "nirs4all-r")
    dag = (DAG_CLASSIFICATION_WIRE, "dag-ml")

    def test_the_default_wire_is_the_methods_wire(self):
        assert read_with(None, artifacts_from=self.methods) == {"wire": METHODS_WIRE,
                                                                 "members": ["dataset", "recipe", "result", "run"]}

    def test_the_r_wire_is_read_only_when_named(self):
        assert read_with(R_AUGMENTATION_WIRE, artifacts_from=self.r)["wire"] == R_AUGMENTATION_WIRE
        assert "Unsupported archived record" in read_with(None, artifacts_from=self.r)["error"]

    def test_a_methods_archive_is_refused_as_an_r_archive(self):
        assert "Unsupported archived record" in read_with(R_AUGMENTATION_WIRE, artifacts_from=self.methods)["error"]

    def test_the_dag_host_wire_is_read_only_when_named_and_only_under_its_own_owner(self):
        assert read_with(DAG_CLASSIFICATION_WIRE, artifacts_from=self.dag)["wire"] == DAG_CLASSIFICATION_WIRE
        for wire, source in ((None, self.dag), (R_AUGMENTATION_WIRE, self.dag), (DAG_CLASSIFICATION_WIRE, self.r),
                             (DAG_CLASSIFICATION_WIRE, self.methods)):
            assert "Unsupported archived record" in read_with(wire, artifacts_from=source)["error"]
        assert "identity differs" in read_with(DAG_CLASSIFICATION_WIRE, artifacts_from=self.dag,
                                               identity_owner="nirs4all-r")["error"]

    def test_an_unknown_wire_is_refused(self):
        assert "Unknown archive wire" in read_with("nirs4all-x.other", artifacts_from=self.r)["error"]

    @pytest.mark.parametrize("options", [{"identity_owner": "nirs4all-methods"}, {"schema": "other.schema"}])
    def test_a_foreign_record_identity_must_name_its_own_owner_and_schema(self, options):
        assert "identity differs" in read_with(R_AUGMENTATION_WIRE, artifacts_from=self.r, **options)["error"]

    def test_a_changed_member_is_refused(self):
        assert "fingerprint differs" in read_with(R_AUGMENTATION_WIRE, artifacts_from=self.r, fingerprint_ok=False)["error"]


class TestReferenceChecksSkipOtherWires:
    """The reference-check step reads Methods records only: an archive another owner's wire declares is not opened."""

    @staticmethod
    def _stage(tmp_path, wire):
        run = {"id": "r-sdk-binding", "role": "binding", "mode": "in-n4a", "archive": "r-sdk/r-sdk-binding.n4a"}
        if wire:
            run["wire"] = wire
        (tmp_path / "scope").mkdir()
        (tmp_path / "scope/spectral-hosts.json").write_text(json.dumps([["scope", {"id": "s", "runs": [run]}]]))
        case = {"id": "s", "kind": "spectra", "reference": "scope/reference.n4a", "comparison": {"metric": "max_abs"},
                "tolerance": 1e-6, "spectralHostReceipt": "scope/spectral-hosts.json",
                "variantArchives": [{"path": "scope/r-sdk/r-sdk-binding.n4a"}]}
        row = {"nativeCheck": "pass", "nativeDelta": {"value": 0.0}}
        scenario = {"id": "s", "reference": {}, "canonicalReferenceOperand": "reference", "variants": [row]}
        return {"m": {"cases": [case], "scenarios": [scenario]}}, row

    def test_an_archive_under_another_wire_is_not_read_and_gets_no_reference_row(self, tmp_path, monkeypatch):
        from benchmarks.cross_binding import pipeline_reference_checks

        entries, row = self._stage(tmp_path, R_AUGMENTATION_WIRE)
        monkeypatch.setattr(pipeline_reference_checks, "read_archives",
                            lambda *_, **__: pytest.fail("read an archive sealed under another wire"))
        pipeline_reference_checks.add_reference_checks(tmp_path, entries)
        assert row == {"nativeCheck": "pass", "nativeDelta": {"value": 0.0}}

    def test_a_methods_wire_archive_is_still_read(self, tmp_path, monkeypatch):
        from benchmarks.cross_binding import pipeline_reference_checks

        entries, _ = self._stage(tmp_path, None)
        requested = []
        monkeypatch.setattr(pipeline_reference_checks, "read_archives",
                            lambda paths, *_, **__: requested.append([p.name for p in paths]) or [
                                {"run": {"method": "other", "role": "reference"}, "datasetSha256": "x"}] * len(paths))
        with pytest.raises(ValueError, match="Invalid reference archive"):
            pipeline_reference_checks.add_reference_checks(tmp_path, entries)
        assert requested == [["reference.n4a", "r-sdk-binding.n4a"]]


# ---- Core JS/WASM SDK: the second host profile of the same contract ----

HELD_PREDICTIONS = [1.5, 2.5]  # one response per held-out row; shape [rows, 1] as the SDK records it


def wasm_record():
    output = {"name": "spectra", "partition": "generated_calibration",
              "sample_ids": [f"{origin}::augmentation:1" for origin in FIT_IDS], "origin_ids": FIT_IDS,
              "origin_sample_indices": [0, 1, 2], "y": Y, "axis": AXIS, "axis_unit": "cm-1", "dtype": "float64",
              "shape": [3, 4], "values": GENERATED}
    heldout = {"name": "heldout_predictions", "partition": "evaluate", "sample_ids": HELD_IDS, "dtype": "float64",
               "shape": [2, 1], "values": HELD_PREDICTIONS}
    observations = {
        "training_ids_are_base_then_generated": True, "base_rows_unchanged": True, "base_targets_unchanged": True,
        "generated_targets_are_origin_targets": True, "origins_are_training_rows_in_order": True,
        "caller_rows_not_mutated": True, "axis_forwarded": False, "axis_forwarded_per_manifest": True,
        "variation_scope": "batch", "seeds": [SEED], "sdk_generated_equals_direct_methods_call": True,
        "heldout_prediction_equals_owner_fit_on_sdk_training_view": True,
        "max_abs_heldout_prediction_minus_no_augmentation": 0.65,
        "augment_input": {"shape": [3, 4], "raw_f64le_sha256": _f64_digest(X)},
        "generated_raw_f64le_sha256": _f64_digest(GENERATED), "v8_envelope_refused": True}
    return {
        "wire": WASM_AUGMENTATION_WIRE, "datasetSha256": "d" * 64, "sha256": "w" * 64, "dataset": dataset(),
        "run": {"method": METHOD, "scenario": SCENARIO, "mode": "in-n4a", "role": "binding",
                "runtime": {"node": "v24.16.0", "platform": "linux-x64", "sdk": "nirs4all (Core JS/WASM)",
                            "sdk_version": "0.7.0", "sdk_git_commit": "b" * 40, "sdk_source": WASM_SOURCE,
                            "core_native_wasm_sha256": "1" * 64,
                            "core_native_source": WASM_NATIVE_SOURCE.format(version="0.7.0"),
                            "methods_version": METHODS_VERSION, "library_revision": REVISION,
                            "methods_wasm_sha256": "2" * 64, "methods_js_sha256": "3" * 64,
                            "methods_dist_index_sha256": "4" * 64, "seed": SEED}},
        "recipe": {"language": "JavaScript", "sdk": "nirs4all (Core JS/WASM)", "compute_dtype": "float64",
                   "entrypoint": WASM_ENTRYPOINT, "source_case": {"python_recipe_sha256": RECIPE_DIGEST},
                   "definition": {"name": f"{METHOD}:{SCENARIO}",
                                  "sample_augmentation": [{"class": f"n4m:{METHOD}", "params": deepcopy(PARAMS),
                                                           "variation_scope": "batch", "count": 1,
                                                           "selection": "all"}],
                                  "pipeline": [deepcopy(WASM_TERMINAL)]}},
        "result": {"outputs": [output, heldout], "observations": observations},
    }


def wasm_comparison(native=None, archived=None):
    native, archived = native or python_record(), archived or wasm_record()
    outputs = {ROUTE: {"outputs": native["result"]["outputs"]},
               "wasm-sdk-binding": {"outputs": route.comparable_outputs(archived)}}
    return edge(outputs, ROUTE, "wasm-sdk-binding", GENERATED_ROWS_KIND, {"atol": 0.0, "rtol": 0.0}, binary32_right=True)


def wasm_verify(native=None, archived=None, compared=None):
    native, archived = native or python_record(), archived or wasm_record()
    return verify_augmentation_host_run(HOSTS["js_wasm"], METHOD, native, archived,
                                        compared or wasm_comparison(native, archived), ROUTE)


def test_a_matching_wasm_run_is_verified_and_displayed_as_a_core_js_host_route():
    facts = wasm_verify()
    assert facts == {"seed": SEED, "axis": None, "rows": 3, "heldout_rows": 2}
    identity, row = augmentation_host_row(wasm_record(), facts, wasm_comparison(),
                                          {"metric": "m", "value": 0.0, "tolerance": 0.0})
    assert identity == row["bindingRoute"] == "js_wasm" and row["language"] == "JavaScript"
    assert row["implementationType"] == "binding" and row["nativeCheck"] == "pass"
    assert "not native DAG-ML parity" in row["note"] and "local commit" in row["note"] and "elapsed" not in row["note"]
    assert "0.7.0" in row["note"] and "bbbbbbbb" in row["note"]


def test_the_comparison_reads_only_the_generated_rows_of_a_run_that_also_seals_predictions():
    archived = wasm_record()
    assert [output["name"] for output in route.comparable_outputs(archived)] == ["spectra"]
    assert len(archived["result"]["outputs"]) == 2
    assert route.comparable_outputs(python_record()) == python_record()["result"]["outputs"]
    assert wasm_comparison()["status"] == "pass"


def wasm_runtime_edit(key, value):
    return mutate("archived", lambda r: r["run"]["runtime"].__setitem__(key, value))


def wasm_step(key, value):
    return mutate("archived", lambda r: r["recipe"]["definition"]["sample_augmentation"][0].__setitem__(key, value))


def wasm_observation(key, value):
    return mutate("archived", lambda r: r["result"]["observations"].__setitem__(key, value))


def wasm_output(index, key, value):
    return mutate("archived", lambda r: r["result"]["outputs"][index].__setitem__(key, value))


def wasm_definition(key, value):
    return mutate("archived", lambda r: r["recipe"]["definition"].__setitem__(key, value))


def wasm_drop_seed(native, archived):
    del archived["recipe"]["definition"]["sample_augmentation"][0]["params"]["seed"]


def wasm_derived_state(native, archived):
    archived["recipe"]["definition"]["sample_augmentation"][0]["params"]["random_state"] = 3


def wasm_no_heldout(native, archived):
    del archived["result"]["outputs"][1]


def wasm_forward_in_cm1(native, archived):
    archived["result"]["observations"]["axis_forwarded"] = True  # the dataset axis is in cm-1


WASM_REFUSED = {
    "wire": mutate("archived", lambda r: r.__setitem__("wire", METHODS_WIRE)),
    "R wire": mutate("archived", lambda r: r.__setitem__("wire", R_AUGMENTATION_WIRE)),
    "primary sealed by another owner": mutate("native", lambda r: r.__setitem__("wire", WASM_AUGMENTATION_WIRE)),
    "other scenario": mutate("archived", lambda r: r["run"].__setitem__("scenario", "another")),
    "other role": mutate("archived", lambda r: r["run"].__setitem__("role", "reference")),
    "other dataset digest": mutate("archived", lambda r: r.__setitem__("datasetSha256", "0" * 64)),
    "other dataset": mutate("archived", lambda r: r["dataset"]["fit"].__setitem__("y", [1.0, 2.0, 4.0])),
    "not the Core SDK": wasm_runtime_edit("sdk", "nirs4all"),
    "unpublished Core version": wasm_runtime_edit("sdk_version", "0.7.0-dev"),
    "unrecorded Core commit": wasm_runtime_edit("sdk_git_commit", "be3d389"),
    "Core source is a working tree": wasm_runtime_edit("sdk_source", "working tree"),
    "native is not the published one": wasm_runtime_edit("core_native_source", "built locally"),
    "native of another published version": wasm_runtime_edit(
        "core_native_source", WASM_NATIVE_SOURCE.format(version="0.6.0")),
    "other Methods revision": wasm_runtime_edit("library_revision", "f" * 40),
    "other Methods version": wasm_runtime_edit("methods_version", "1.5.2+abi.2.25.0"),
    "unidentified Core WebAssembly": wasm_runtime_edit("core_native_wasm_sha256", "short"),
    "unidentified Methods WebAssembly": wasm_runtime_edit("methods_wasm_sha256", "short"),
    "unidentified Methods JavaScript": wasm_runtime_edit("methods_js_sha256", "short"),
    "unidentified Methods dist": wasm_runtime_edit("methods_dist_index_sha256", None),
    "no Node": wasm_runtime_edit("node", None),
    "other entrypoint": mutate("archived", lambda r: r["recipe"].__setitem__("entrypoint", "fit")),
    "other recipe name": wasm_definition("name", "another"),
    "other terminal step": wasm_definition("pipeline", [{"class": "n4m:models.pls.pls_regression",
                                                          "params": {"n_components": 3}}]),
    "no terminal step": wasm_definition("pipeline", []),
    "other method": wasm_step("class", "n4m:augmentation.noise.hetero_noise"),
    "other parameters": wasm_step("params", {"sigma": 0.2, "seed": SEED}),
    "no explicit seed": wasm_drop_seed,
    "SDK-derived random state": wasm_derived_state,
    "seed differs from the runtime": wasm_runtime_edit("seed", SEED + 1),
    "seed differs from the observations": wasm_observation("seeds", [SEED + 1]),
    "sample scope": wasm_step("variation_scope", "sample"),
    "sample scope observed": wasm_observation("variation_scope", "sample"),
    "more than one generated row": wasm_step("count", 2),
    "selection": wasm_step("selection", "random"),
    "unlinked recipe": mutate("archived", lambda r: r["recipe"].__setitem__("source_case", {"python_recipe_sha256": "0" * 64})),
    "undeclared axis flag": wasm_observation("axis_forwarded", "yes"),
    "axis forwarded in the wrong unit": wasm_forward_in_cm1,
    "held-out row as origin": wasm_output(0, "origin_ids", ["held-1", "fit-2", "fit-3"]),
    "origins reordered": wasm_output(0, "origin_ids", ["fit-2", "fit-1", "fit-3"]),
    "origin indices": wasm_output(0, "origin_sample_indices", [0, 2, 1]),
    "targets not inherited": wasm_output(0, "y", [1.0, 2.0, 9.0]),
    "other axis": wasm_output(0, "axis", [1.0, 2.0, 3.0, 4.0]),
    "other unit": wasm_output(0, "axis_unit", "nm"),
    "generated IDs are the origin IDs": wasm_output(0, "sample_ids", FIT_IDS),
    "generated IDs reuse a held-out ID": wasm_output(0, "sample_ids", ["held-1::augmentation:1", "held-2", "fit-3::augmentation:1"]),
    "repeated generated IDs": wasm_output(0, "sample_ids", ["a", "a", "b"]),
    "other partition": wasm_output(0, "partition", "evaluate"),
    "other shape": wasm_output(0, "shape", [3, 5]),
    "binary32 output": wasm_output(0, "dtype", "float32"),
    "augmenter input is not the calibration rows": wasm_observation(
        "augment_input", {"shape": [3, 4], "raw_f64le_sha256": "0" * 64}),
    "observed rows are not the sealed rows": wasm_observation("generated_raw_f64le_sha256", "0" * 64),
    "no held-out predictions": wasm_no_heldout,
    "held-out predictions of other rows": wasm_output(1, "sample_ids", ["held-1", "fit-1"]),
    "held-out predictions of another shape": wasm_output(1, "shape", [2, 2]),
    "held-out predictions not finite": wasm_output(1, "values", [float("nan"), 2.5]),
    "held-out predictions as rows": wasm_output(1, "values", [[1.5], [2.5]]),
    "held-out predictions of another partition": wasm_output(1, "partition", "generated_calibration"),
    "augmentation did not change the held-out prediction": wasm_observation(
        "max_abs_heldout_prediction_minus_no_augmentation", 0.0),
    **{f"observation {key} false": wasm_observation(key, False) for key in (
        "training_ids_are_base_then_generated", "base_rows_unchanged", "base_targets_unchanged",
        "generated_targets_are_origin_targets", "origins_are_training_rows_in_order", "caller_rows_not_mutated",
        "axis_forwarded_per_manifest", "sdk_generated_equals_direct_methods_call",
        "heldout_prediction_equals_owner_fit_on_sdk_training_view", "v8_envelope_refused")},
}


@pytest.mark.parametrize("label", sorted(WASM_REFUSED))
def test_a_wasm_run_that_differs_in_provenance_is_refused(label):
    native, archived = python_record(), wasm_record()
    WASM_REFUSED[label](native, archived)
    try:
        compared = wasm_comparison(native, archived)
    except (ValueError, KeyError):
        return  # the shared comparison already refuses these rows
    with pytest.raises(ValueError, match="incompatible Core WASM SDK augmentation run"):
        wasm_verify(native, archived, compared)


def test_a_wasm_run_forwarding_the_axis_needs_a_nanometre_dataset():
    native, archived = python_record(), wasm_record()
    for record in (native, archived):
        for part in ("fit", "evaluate"):
            record["dataset"][part]["axis_unit"] = "nm"
    for record in (native, archived):
        record["result"]["outputs"][0]["axis_unit"] = "nm"
    archived["result"]["observations"]["axis_forwarded"] = True
    assert wasm_verify(native, archived)["axis"] == "dataset.fit.axis"


@pytest.mark.parametrize("change", [
    {"comparison_kind": "pipeline_binding_vs_portable"}, {"left": "other"}, {"right": "r-sdk-binding"}, {"atol": 1e-6},
    {"rtol": 1e-6}, {"right_rounded_to_binary32": False}, {"metric": "rmse_rel"},
])
def test_the_wasm_comparison_must_be_the_exact_binary32_lineage_comparison_of_its_own_run(change):
    with pytest.raises(ValueError, match="incompatible Core WASM SDK augmentation run"):
        wasm_verify(compared={**wasm_comparison(), **change})


def test_a_host_profile_cannot_verify_another_hosts_archive():
    with pytest.raises(ValueError, match="incompatible R SDK augmentation run"):
        verify_augmentation_host_run(HOSTS["r"], METHOD, python_record(), wasm_record(), wasm_comparison(), ROUTE)
    with pytest.raises(ValueError, match="incompatible Core WASM SDK augmentation run"):
        verify_augmentation_host_run(HOSTS["js_wasm"], METHOD, python_record(), r_record(), comparison(), ROUTE)


def test_sub_ulp_binary64_differences_between_hosts_stay_identical_at_binary32_storage():
    archived = wasm_record()
    rows = np.asarray(GENERATED, dtype=np.float64)
    rows[1, 2] = np.nextafter(rows[1, 2], np.inf)  # one binary64 ULP: libm differences of this size
    archived["result"]["outputs"][0]["values"] = rows.tolist()
    result = wasm_comparison(python_record(), archived)
    assert result["status"] == "pass" and result["max_abs_error"] == 0.0


@pytest.mark.skipif(NODE is None, reason="node is required")
class TestWasmWireReader:
    wasm = (WASM_AUGMENTATION_WIRE, "nirs4all")

    def test_the_wasm_wire_is_read_only_when_named(self):
        assert read_with(WASM_AUGMENTATION_WIRE, artifacts_from=self.wasm)["wire"] == WASM_AUGMENTATION_WIRE
        assert "Unsupported archived record" in read_with(None, artifacts_from=self.wasm)["error"]
        assert "Unsupported archived record" in read_with(R_AUGMENTATION_WIRE, artifacts_from=self.wasm)["error"]

    def test_a_wasm_archive_sealed_under_the_wrong_owner_is_refused(self):
        assert "Unsupported archived record" in read_with(
            WASM_AUGMENTATION_WIRE, artifacts_from=(WASM_AUGMENTATION_WIRE, "nirs4all-r"))["error"]

    @pytest.mark.parametrize("options", [{"identity_owner": "nirs4all-methods"}, {"schema": "other.schema"}])
    def test_the_record_identity_must_name_its_own_owner_and_schema(self, options):
        assert "identity differs" in read_with(WASM_AUGMENTATION_WIRE, artifacts_from=self.wasm, **options)["error"]


def test_a_wasm_run_sealed_under_its_own_wire_is_not_a_browser_replay_archive(tmp_path):
    from benchmarks.cross_binding.stage_spectral_sdk_preview import _wasm_replay_links

    own = tmp_path / "s/wasm-sdk/wasm-sdk-binding.n4a"
    rows = [{"bindingRoute": "r"}, {"bindingRoute": "js_wasm"}, {"bindingRoute": "js_wasm"}]
    links = [{"path": "s/r-sdk/r.n4a"}, {"path": "s/wasm-sdk/wasm-sdk-binding.n4a"}, {"path": "s/js/core-wasm.n4a"}]
    wires = {own.resolve(): WASM_AUGMENTATION_WIRE}
    assert _wasm_replay_links(tmp_path, rows, links, wires) == ["s/js/core-wasm.n4a"]
    assert _wasm_replay_links(tmp_path, rows[:2], links[:2], wires) == []
    assert _wasm_replay_links(tmp_path, rows[:2], links[:2], {}) == ["s/wasm-sdk/wasm-sdk-binding.n4a"]


# ---- Core Rust SDK: two profiles of the same contract, one per Methods linkage mode ----

LIBRARY_PATH = "/candidate/libn4m.so.2.26.0"
SNAPSHOT_PATH = "/tmp/private/libn4m.so.2.26.0"


def rust_record(mode="linked", proven=True):
    """A Core Rust run as the SDK seals it; ``proven=False`` lacks the published version and executable hash it never recorded."""
    output = {"name": "spectra", "partition": "generated_calibration",
              "sample_ids": [f"{origin}::augmentation:1" for origin in FIT_IDS], "origin_ids": FIT_IDS,
              "origin_sample_indices": [0, 1, 2], "y": Y, "axis": AXIS, "axis_unit": "cm-1", "dtype": "float64",
              "shape": [3, 4], "values": GENERATED}
    predictions = {"name": "predictions", "partition": "held_out", "sample_ids": HELD_IDS, "dtype": "float64",
                   "values": HELD_PREDICTIONS}
    observations = {
        "method_id": METHOD, "variation_scope": "batch", "axis_input": False, "seeds": [SEED],
        "generated_ids_unique_and_new": True, "origins_are_calibration_rows_in_order": True,
        "generated_targets_are_origin_targets": True, "terminal_fit_equals_plain_fit_on_calibration_then_generated": True,
        "max_abs_prediction_vs_no_augmentation": 0.65, "prediction_rows_are_heldout_rows": True,
        "augment_input": {"shape": [3, 4], "raw_f64le_sha256": _f64_digest(X)},
        "generated_raw_f64le_sha256": _f64_digest(GENERATED), "heldout_raw_f64le_sha256": _f64_digest(X[:2])}  # the held-out rows
    loaded = LIBRARY_PATH if mode == "linked" else SNAPSHOT_PATH
    runtime = {
        "methods_runtime_linkage": mode, "requested_library": LIBRARY_PATH, "requested_library_sha256": LIBRARY,
        "attestation": {"source_library_path": LIBRARY_PATH, "linkage": mode, "library_path": loaded,
                        "library_sha256": LIBRARY, "abi_version": [2, 26, 0], "version": METHODS_VERSION,
                        "git_revision": REVISION, "build_info": "n4m-build-capabilities-v1;blas=0;openmp=0;cuda=0"},
        "mapped_libn4m_before_first_call": [LIBRARY_PATH] if mode == "linked" else [], "language": "Rust",
        "sdk": RUST_SDK, "core_git_commit": "9" * 40, "core_source_dirty": "0", "harness_source_sha256": "8" * 64,
        "seed": SEED, "mapped_libn4m_after": [loaded]}
    if proven:
        runtime |= {"sdk_version": "0.7.1", "harness_executable_sha256": "5" * 64}
    return {
        "wire": RUST_AUGMENTATION_WIRE, "datasetSha256": "d" * 64, "sha256": "u" * 64, "dataset": dataset(),
        "run": {"method": METHOD, "scenario": SCENARIO, "mode": "in-n4a", "role": "binding", "runtime": runtime},
        "recipe": {"language": "Rust", "sdk": RUST_SDK, "entrypoint": RUST_ENTRYPOINT, "compute_dtype": "float64",
                   "methods_runtime_linkage": mode,
                   "source_case": {"method": METHOD, "scenario": SCENARIO, "python_recipe_sha256": RECIPE_DIGEST},
                   "core_recipe": {"sample_augmentation": [{"class": f"n4m:{METHOD}", "params": deepcopy(PARAMS), "count": 1,
                                                            "selection": "all", "variation_scope": "batch"}],
                                   "pipeline": [deepcopy(RUST_TERMINAL)]}},
        "result": {"outputs": [output, predictions], "observations": observations},
    }


def rust_comparison(native=None, archived=None, mode="linked"):
    native, archived = native or python_record(), archived or rust_record(mode)
    outputs = {ROUTE: {"outputs": native["result"]["outputs"]},
               f"core-rust-{mode}": {"outputs": route.comparable_outputs(archived)}}
    return edge(outputs, ROUTE, f"core-rust-{mode}", GENERATED_ROWS_KIND, {"atol": 0.0, "rtol": 0.0}, binary32_right=True)


def rust_verify(native=None, archived=None, compared=None, mode="linked"):
    native, archived = native or python_record(), archived or rust_record(mode)
    return verify_augmentation_host_run(HOSTS[f"rust_{mode}"], METHOD, native, archived,
                                        compared or rust_comparison(native, archived, mode), ROUTE)


@pytest.mark.parametrize("mode", ["linked", "dynamic"])
def test_a_proven_rust_run_is_verified_and_displayed_as_a_core_rust_host_route(mode):
    facts = rust_verify(mode=mode)
    assert facts == {"seed": SEED, "axis": None, "rows": 3, "heldout_rows": 2}
    identity, row = augmentation_host_row(rust_record(mode), facts, rust_comparison(mode=mode),
                                          {"metric": "m", "value": 0.0, "tolerance": 0.0})
    assert identity == row["bindingRoute"] == f"rust_{mode}" and row["language"] == "Rust"
    assert row["nativeCheck"] == "pass" and "not native DAG-ML parity" in row["note"] and "0.7.1" in row["note"]
    assert "elapsed" not in row["note"] and row["version"] == METHODS_VERSION


def test_a_rust_run_that_records_no_published_version_and_no_executable_is_refused_after_every_other_check():
    for mode in ("linked", "dynamic"):
        for missing, reason in (("sdk_version", "no published Core version"), ("harness_executable_sha256", "executable")):
            archived = rust_record(mode)
            del archived["run"]["runtime"][missing]
            with pytest.raises(ValueError, match=reason):
                rust_verify(archived=archived, mode=mode)
    with pytest.raises(ValueError, match="no published Core version"):
        rust_verify(archived=rust_record(proven=False))
    # the build proof is the last check: a run that also differs elsewhere is refused for that, not for the missing proof
    archived = rust_record(proven=False)
    archived["run"]["runtime"]["seed"] = SEED + 1
    with pytest.raises(ValueError, match="seed differs"):
        rust_verify(archived=archived)


def rust_runtime(key, value):
    return mutate("archived", lambda r: r["run"]["runtime"].__setitem__(key, value))


def rust_attestation(key, value):
    return mutate("archived", lambda r: r["run"]["runtime"]["attestation"].__setitem__(key, value))


def rust_core(key, value):
    return mutate("archived", lambda r: r["recipe"]["core_recipe"].__setitem__(key, value))


def rust_step(key, value):
    return mutate("archived", lambda r: r["recipe"]["core_recipe"]["sample_augmentation"][0].__setitem__(key, value))


def rust_observation(key, value):
    return mutate("archived", lambda r: r["result"]["observations"].__setitem__(key, value))


def rust_output(index, key, value):
    return mutate("archived", lambda r: r["result"]["outputs"][index].__setitem__(key, value))


def rust_drop_seed(native, archived):
    del archived["recipe"]["core_recipe"]["sample_augmentation"][0]["params"]["seed"]


RUST_REFUSED = {
    "other wire": mutate("archived", lambda r: r.__setitem__("wire", WASM_AUGMENTATION_WIRE)),
    "other scenario": mutate("archived", lambda r: r["run"].__setitem__("scenario", "another")),
    "other dataset": mutate("archived", lambda r: r["dataset"]["fit"].__setitem__("y", [1.0, 2.0, 4.0])),
    "not the Core Rust SDK": rust_runtime("sdk", "nirs4all-core"),
    "Core commit not an exact commit": rust_runtime("core_git_commit", "f090709"),
    "Core source dirty": rust_runtime("core_source_dirty", "1"),
    "host source unidentified": rust_runtime("harness_source_sha256", None),
    "published version is not a version": rust_runtime("sdk_version", "0.7.1-dev"),
    "executable hash unidentified": rust_runtime("harness_executable_sha256", "short"),
    "runtime names the other linkage": rust_runtime("methods_runtime_linkage", "dynamic"),
    "recipe names the other linkage": mutate("archived", lambda r: r["recipe"].__setitem__("methods_runtime_linkage", "dynamic")),
    "attestation names the other linkage": rust_attestation("linkage", "dynamic"),
    "other library": rust_attestation("library_sha256", "b" * 64),
    "other Methods revision": rust_attestation("git_revision", "f" * 40),
    "other Methods version": rust_attestation("version", "1.5.2+abi.2.25.0"),
    "requested library is another file": rust_runtime("requested_library_sha256", "b" * 64),
    "library not mapped before the first call": rust_runtime("mapped_libn4m_before_first_call", []),
    "another library mapped afterwards": rust_runtime("mapped_libn4m_after", ["/other/libn4m.so"]),
    "other entrypoint": mutate("archived", lambda r: r["recipe"].__setitem__("entrypoint", "fit")),
    "other terminal step": rust_core("pipeline", [{"class": "n4m:models.pls.pls_regression", "params": {"n_components": 3}}]),
    "other method": rust_step("class", "n4m:augmentation.noise.hetero_noise"),
    "other parameters": rust_step("params", {"sigma": 0.2, "seed": SEED}),
    "no explicit seed": rust_drop_seed,
    "seed differs from the runtime": rust_runtime("seed", SEED + 1),
    "sample scope": rust_step("variation_scope", "sample"),
    "more than one generated row": rust_step("count", 2),
    "selection": rust_step("selection", "random"),
    "unlinked recipe": mutate("archived", lambda r: r["recipe"].__setitem__(
        "source_case", {"method": METHOD, "scenario": SCENARIO, "python_recipe_sha256": "0" * 64})),
    "recipe of another scenario": mutate("archived", lambda r: r["recipe"]["source_case"].__setitem__("scenario", "other")),
    "undeclared axis flag": rust_observation("axis_input", "yes"),
    "origins reordered": rust_output(0, "origin_ids", ["fit-2", "fit-1", "fit-3"]),
    "targets not inherited": rust_output(0, "y", [1.0, 2.0, 9.0]),
    "generated IDs are the origin IDs": rust_output(0, "sample_ids", FIT_IDS),
    "binary32 output": rust_output(0, "dtype", "float32"),
    "observed rows are not the sealed rows": rust_observation("generated_raw_f64le_sha256", "0" * 64),
    "no held-out predictions": mutate("archived", lambda r: r["result"]["outputs"].pop(1)),
    "held-out predictions of other rows": rust_output(1, "sample_ids", ["held-1", "fit-1"]),
    "held-out predictions not finite": rust_output(1, "values", [float("nan"), 2.5]),
    "held-out rows digest differs": rust_observation("heldout_raw_f64le_sha256", "0" * 64),
    "held-out digest is that of the predictions": rust_observation("heldout_raw_f64le_sha256", _f64_digest(HELD_PREDICTIONS)),
    "augmentation did not change the prediction": rust_observation("max_abs_prediction_vs_no_augmentation", 0.0),
    "other method observed": rust_observation("method_id", "augmentation.noise.hetero_noise"),
    **{f"observation {key} false": rust_observation(key, False) for key in (
        "generated_ids_unique_and_new", "origins_are_calibration_rows_in_order", "generated_targets_are_origin_targets",
        "terminal_fit_equals_plain_fit_on_calibration_then_generated", "prediction_rows_are_heldout_rows")},
}


@pytest.mark.parametrize("label", sorted(RUST_REFUSED))
def test_a_rust_run_that_differs_in_provenance_is_refused(label):
    native, archived = python_record(), rust_record()
    RUST_REFUSED[label](native, archived)
    try:
        compared = rust_comparison(native, archived)
    except (ValueError, KeyError):
        return  # the shared comparison already refuses these rows
    with pytest.raises(ValueError, match=r"incompatible Core Rust SDK \(linked\) augmentation run"):
        rust_verify(native, archived, compared)


def test_each_linkage_profile_refuses_the_other_modes_run_and_a_dynamic_run_that_was_never_snapshotted():
    with pytest.raises(ValueError, match=r"incompatible Core Rust SDK \(dynamic\) augmentation run"):
        verify_augmentation_host_run(HOSTS["rust_dynamic"], METHOD, python_record(), rust_record("linked"),
                                     rust_comparison(mode="dynamic"), ROUTE)
    archived = rust_record("dynamic")
    archived["run"]["runtime"]["attestation"]["library_path"] = LIBRARY_PATH  # the requested file itself, not a snapshot
    archived["run"]["runtime"]["mapped_libn4m_after"] = [LIBRARY_PATH]
    with pytest.raises(ValueError, match="dynamic library mapping"):
        rust_verify(archived=archived, mode="dynamic")


def test_the_two_rust_modes_are_distinct_hosts_on_one_wire():
    assert HOSTS["rust_linked"].wire == HOSTS["rust_dynamic"].wire == RUST_AUGMENTATION_WIRE
    assert {HOSTS["rust_linked"].run_id, HOSTS["rust_dynamic"].run_id} == {"core-rust-linked", "core-rust-dynamic"}
