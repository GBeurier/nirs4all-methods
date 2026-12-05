"""Adopting a sealed stock R SDK run as a scope's reference: the promotion proof, its binding to the case and the C++ edge."""

import copy
import hashlib
import json
import zipfile
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from benchmarks.cross_binding import adopt_stock_reference as adopt
from benchmarks.cross_binding import r_external_transform_evidence as ev
from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
    external_comparisons,
)

METHOD = "preprocessing.signal_conversion.kubelka_munk"
CASE = f"{METHOD}/scope"
SOURCE = f"{CASE}/r-mdatools-sdk.n4a"
SOURCE_RUN = {"method": METHOD, "scenario": "scope", "mode": "in-n4a", "role": "third_party",
              "runtime": {"R": "4.3.3", "mdatools": "0.15.0", "sdk": "nirs4all-r"}}
RECIPE = {"language": "R", "engine": "nirs4all-r-sdk", "pipeline": [{"id": "transform", "operator": "mdatools::prep.ref2km"}]}
RESULT = {"outputs": [{"name": "spectra", "dtype": "float64", "values": [[1.0, 2.0]]}], "metrics": {"stock_callable_equals_sdk": True}}
DATASET = {"fit": {"x": [[1.0]]}, "evaluate": {"x": [[2.0]]}}


def seal(path: Path, run: dict, *, recipe=RECIPE, result=RESULT, dataset=DATASET) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as container:
        container.writestr("manifest.json", json.dumps({"container_id": path.stem}))
        for name, value in (("dataset.json", dataset), ("recipe.json", recipe), ("result.json", result), ("run.json", run)):
            container.writestr(name, json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def promoted_run(source_sha256: str) -> dict:
    derived = ev.derivation(SOURCE, source_sha256)
    return {**SOURCE_RUN, "role": "reference", "runtime": {**SOURCE_RUN["runtime"], "derived_from": derived}}


@pytest.fixture
def archives(tmp_path):
    source_sha = seal(tmp_path / SOURCE, SOURCE_RUN)
    adopted = tmp_path / CASE / f"{ev.ADOPTED_ROUTE}.n4a"
    seal(adopted, promoted_run(source_sha))
    return tmp_path, source_sha, adopted


class TestPromotion:
    def test_the_adopted_archive_is_the_source_under_the_reference_role(self, archives):
        root, source_sha, adopted = archives
        proof = adopt.verify_promotion(root / SOURCE, adopted, ev.derivation(SOURCE, source_sha))
        assert (proof["source_run"]["role"], proof["adopted_run"]["role"]) == ("third_party", "reference")
        assert set(proof["members_unchanged"]) == set(ev.ADOPTION_UNCHANGED)

    @pytest.mark.parametrize(("member", "value"), [
        ("dataset", {"fit": {"x": [[1.0]]}, "evaluate": {"x": [[2.5]]}}),
        ("recipe", {**RECIPE, "protocol": "other"}),
        ("result", {**RESULT, "outputs": [{"name": "spectra", "dtype": "float64", "values": [[1.0, 2.0000001]]}]}),
    ])
    def test_a_changed_scientific_member_is_refused(self, archives, member, value):
        root, source_sha, adopted = archives
        edited = {"dataset": DATASET, "recipe": RECIPE, "result": RESULT} | {member: value}
        seal(adopted.with_name("edited.n4a"), promoted_run(source_sha), **edited)
        with pytest.raises(ValueError, match=r"differs from the sealed source archive"):
            adopt.verify_promotion(root / SOURCE, adopted.with_name("edited.n4a"), ev.derivation(SOURCE, source_sha))

    @pytest.mark.parametrize("edit", [
        lambda run: run["runtime"].update(R="4.4.0"),
        lambda run: run.update(scenario="elsewhere"),
        lambda run: run.update(role="binding"),
        lambda run: run["runtime"]["derived_from"].update(source_archive_sha256="0" * 64),
    ])
    def test_a_run_record_that_changes_more_than_the_role_and_the_derivation_is_refused(self, archives, edit):
        root, source_sha, adopted = archives
        run = promoted_run(source_sha)
        edit(run)
        seal(adopted.with_name("edited.n4a"), run)
        with pytest.raises(ValueError, match="not the source's with only the role"):
            adopt.verify_promotion(root / SOURCE, adopted.with_name("edited.n4a"), ev.derivation(SOURCE, source_sha))


def case_and_proof(root: Path, source_sha: str, adopted: Path):
    """A case and the proof file that binds it to the archives of the fixture."""
    control = root / CASE / "python-reference.n4a"
    control.write_bytes(b"the previous reference")
    derived = ev.derivation(SOURCE, source_sha)
    proof = {"schema": ev.ADOPTION_SCHEMA, "method": METHOD, "cases": {"scope": {
        "previous": {"reference_archive": f"{CASE}/python-reference.n4a",
                     "reference_archive_sha256": hashlib.sha256(control.read_bytes()).hexdigest()},
        "source": {"archive": SOURCE, "archive_sha256": source_sha},
        "adopted": {"archive": f"{CASE}/r-mdatools-reference.n4a", "archive_sha256": hashlib.sha256(adopted.read_bytes()).hexdigest(),
                    "derived_from": derived},
        "promotion": adopt.verify_promotion(root / SOURCE, adopted, derived)}}}
    document = root / METHOD / "reference-adoption.json"
    document.write_text(json.dumps(proof), encoding="utf-8")
    return {"id": "scope", "reference": f"{CASE}/r-mdatools-reference.n4a",
            "referenceAdoption": {"proof": f"{METHOD}/reference-adoption.json", "sha256": hashlib.sha256(document.read_bytes()).hexdigest()}}


class TestAdoptionProof:
    def test_the_proof_binds_the_case_to_the_old_and_the_new_archives(self, archives):
        root, source_sha, adopted = archives
        case = case_and_proof(root, source_sha, adopted)
        assert adopt.verify_adoption(root.resolve(), METHOD, case)["source"]["archive_sha256"] == source_sha

    def test_an_edited_proof_file_is_refused(self, archives):
        root, source_sha, adopted = archives
        case = case_and_proof(root, source_sha, adopted)
        document = root / METHOD / "reference-adoption.json"
        document.write_text(document.read_text(encoding="utf-8").replace("scope/", "scope//"), encoding="utf-8")
        with pytest.raises(ValueError, match="differs from its digest"):
            adopt.verify_adoption(root.resolve(), METHOD, case)

    @pytest.mark.parametrize("victim", [SOURCE, f"{CASE}/python-reference.n4a", f"{CASE}/r-mdatools-reference.n4a"])
    def test_a_replaced_archive_is_refused(self, archives, victim):
        root, source_sha, adopted = archives
        case = case_and_proof(root, source_sha, adopted)
        (root / victim).write_bytes(b"replaced")
        with pytest.raises(ValueError, match="differs from the digest|not the adopted archive"):
            adopt.verify_adoption(root.resolve(), METHOD, case)

    def test_the_case_reference_must_be_the_adopted_archive_of_its_proof(self, archives):
        root, source_sha, adopted = archives
        case = case_and_proof(root, source_sha, adopted)
        shutil_copy = root / CASE / "python-reference.n4a"
        with pytest.raises(ValueError, match="not the adopted archive"):
            adopt.verify_adoption(root.resolve(), METHOD, {**case, "reference": shutil_copy.relative_to(root).as_posix()})


def record(role, rows, *, language="Python", runtime=None, dtype="float32"):
    output = {"name": "spectra", "sample_ids": ["a", "b"], "axis": [4000.0, 4100.0], "axis_unit": "cm-1", "dtype": dtype,
              "values": np.asarray(rows).tolist()}
    return {"datasetSha256": "5" * 64, "recipe": {"language": language, "pipeline": [{"id": "transform", "operator": "x"}]},
            "run": {"method": METHOD, "scenario": "scope", "mode": "in-n4a", "role": role, "runtime": runtime or {}},
            "result": {"outputs": [output]}}


class TestCppAgainstTheAdoptedReference:
    """The portable C++ rows are compared with the stock rows at their own binary32 storage, and only an adopted R graph
    may differ in structure from the Python binding."""

    CASE: ClassVar[dict] = {"id": "scope", "kind": "spectra", "tolerance": 5e-7,
                            "comparison": {"metric": "Max absolute spectral difference"}}

    def records(self, shift=0.0):
        cpp_rows = np.array([[0.30000001, 1.25], [2.5, 4.0]], dtype=np.float32).astype(np.float64)
        stock = record("reference", cpp_rows + shift, language="R", dtype="float64", runtime={
            "derived_from": ev.derivation(SOURCE, "9" * 64)})
        stock["recipe"]["pipeline"] = [{"id": "epsilon_clip", "operator": "reflectance_epsilon_clip"},
                                       {"id": "transform", "operator": "mdatools::prep.ref2km"}]
        return record("binding", cpp_rows), {"result": record("binding", cpp_rows)["result"]}, stock

    def test_the_stock_rows_are_rounded_to_the_cpp_storage(self):
        primary, cpp, stock = self.records(shift=3e-8)
        measured = external_comparisons(self.CASE, primary, cpp, stock)
        assert measured["referenceComparison"]["right_rounded_to_binary32"] is True
        assert measured["referenceComparison"]["status"] == "pass" and measured["referenceComparison"]["max_abs_error"] <= 5e-7
        assert measured["bindingComparison"]["right_rounded_to_binary32"] is False

    def test_a_difference_beyond_the_scope_tolerance_still_fails(self):
        primary, cpp, stock = self.records(shift=1e-5)
        assert external_comparisons(self.CASE, primary, cpp, stock)["referenceComparison"]["status"] == "fail"

    def test_another_language_graph_without_the_derivation_is_still_refused(self):
        primary, cpp, stock = self.records()
        plain = copy.deepcopy(stock)
        del plain["run"]["runtime"]["derived_from"]
        with pytest.raises(ValueError, match="different operation, method or input"):
            external_comparisons(self.CASE, primary, cpp, plain)
