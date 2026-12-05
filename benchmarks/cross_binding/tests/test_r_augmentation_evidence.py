"""R SDK sample-augmentation runs: the structural contract, the origin-lineage comparison and the wire reader."""

import json
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import matched_route_evidence as route
from benchmarks.cross_binding.matched_route_evidence import GENERATED_ROWS_KIND, edge
from benchmarks.cross_binding.pipeline_qualification import (
    METHODS_WIRE,
    R_AUGMENTATION_WIRE,
)
from benchmarks.cross_binding.r_augmentation_evidence import (
    _f64_digest,
    r_augmentation_row,
    verify_r_augmentation_run,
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
                            "seed": SEED}},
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
    return verify_r_augmentation_run(METHOD, native, archived, compared or comparison(native, archived), ROUTE)


def test_a_matching_run_is_verified_and_displayed_as_an_r_host_route():
    facts = verify()
    assert facts == {"seed": SEED, "folds": 3, "axis": None, "rows": 3}
    identity, row = r_augmentation_row(r_record(), facts, comparison(), {"metric": "m", "value": 0.0, "tolerance": 0.0})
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

    def test_the_default_wire_is_the_methods_wire(self):
        assert read_with(None, artifacts_from=self.methods) == {"wire": METHODS_WIRE,
                                                                 "members": ["dataset", "recipe", "result", "run"]}

    def test_the_r_wire_is_read_only_when_named(self):
        assert read_with(R_AUGMENTATION_WIRE, artifacts_from=self.r)["wire"] == R_AUGMENTATION_WIRE
        assert "Unsupported archived record" in read_with(None, artifacts_from=self.r)["error"]

    def test_a_methods_archive_is_refused_as_an_r_archive(self):
        assert "Unsupported archived record" in read_with(R_AUGMENTATION_WIRE, artifacts_from=self.methods)["error"]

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
