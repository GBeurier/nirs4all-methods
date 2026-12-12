"""A stock R SDK run adopted as a scope's reference: the contract, and the aggregate that merges the adoption.

The fixture is two stagings of one Kubelka-Munk scope in the shape the stager writes: the earlier one (NumPy reference, C++ row,
variant host, reference identity proof) and the later one (the sealed R SDK run, its promotion to the reference role, the proof that
binds old and new, the C++ archive measured again). Every refusal names one thing the proof or the aggregate must not let through.
"""

import copy
import json
import shutil
import zipfile
from hashlib import sha256
from pathlib import Path

import pytest

from benchmarks.cross_binding import aggregate_staged_previews as aggregate
from benchmarks.cross_binding import reference_adoption as contract

METHOD = "preprocessing.signal_conversion.kubelka_munk"
CASE = "pls-tall-v1-percent"
DIRECTORY = f"{METHOD}/{CASE}"
REVISION = "e" * 40
LIBRARY = "a" * 64
TOLERANCE = 5e-7
DATASET = {"fit": {"x": [[0.2, 0.4], [0.3, 0.5]]}, "evaluate": {"x": [[0.25, 0.45]]}}
PARAMS = {"is_percent": True, "epsilon": 0.15}
VALUES = [[0.5, 1.25], [2.0, 0.0625]]  # exact in binary32
HEX = "ab" * 32


def output(values, dtype):
    return {"name": "spectra", "dtype": dtype, "axis": [4000.0, 4100.0], "axis_unit": "cm-1", "sample_ids": ["a", "b"],
            "shape": [2, 2], "values": values}


def seal(path: Path, *, run: dict, recipe: dict, result: dict, dataset: dict = DATASET) -> str:
    """Write an archive with its manifest (the aggregate re-hashes every member against it); returns the sha256 of the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    members = {"dataset.json": json.dumps(dataset), "recipe.json": json.dumps(recipe), "result.json": json.dumps(result),
               "run.json": json.dumps(run)}
    manifest = {"members": [{"path": name, "byte_length": len(text.encode()), "sha256": sha256(text.encode()).hexdigest()}
                            for name, text in members.items()]}
    with zipfile.ZipFile(path, "w") as container:
        for name, text in {"manifest.json": json.dumps(manifest), **members}.items():
            container.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), text)
    return sha256(path.read_bytes()).hexdigest()


def run_record(role: str, **runtime) -> dict:
    return {"method": METHOD, "scenario": CASE, "mode": "in-n4a", "role": role,
            "runtime": {"library_revision": REVISION, "native_library_sha256": LIBRARY, **runtime}}


NUMPY_RECIPE = {"language": "Python", "pipeline": [{"id": "transform", "operator": "Kubelka-Munk equation (NumPy)", "params": PARAMS},
                                                    {"id": "observer", "operator": "qualification_capture_spectra"}]}


def r_recipe() -> dict:
    return {"language": "R", "engine": "nirs4all-r-sdk", "methods_params": dict(PARAMS), "protocol": "epsilon-clip", "pipeline": [
        {"id": "epsilon_clip", "operator": contract.ADAPTER_OPERATOR, "params": {
            "name": "epsilon_clip", "file_sha256": HEX, "function_sha256": HEX, "scale": 100, "epsilon": 0.15, "lower": 0.15,
            "upper": 0.85}},
        {"id": "transform", "operator": "mdatools::prep.ref2km", "params": {"reflectance_unit": "fraction"}},
        {"id": "observer", "operator": "qualification_capture_transformed_rows"}]}


class Staged:
    """The two sources of one adopted scope, with a handle on everything a test may damage."""

    def __init__(self, root: Path, **options):
        self.root, self.options = root, options
        self.earlier, self.later = root / "b4", root / "km"
        self.build()

    def option(self, name, default=None):
        return self.options.get(name, default)

    def build(self):
        earlier, later = self.earlier, self.later
        method_dir = earlier / METHOD
        # --- the earlier staging (B4): primary, NumPy reference, a variant host, a C++ archive measured against the NumPy reference
        seal(method_dir / CASE / "python-binding.n4a", run=run_record("binding"), recipe={"language": "Python"}, result={"outputs": [output(VALUES, "float32")]})
        seal(method_dir / CASE / "python-reference.n4a", run=run_record("reference"), recipe=NUMPY_RECIPE, result={"outputs": [output(VALUES, "float32")]})
        seal(method_dir / CASE / "host0.n4a", run=run_record("variant"), recipe={"language": "Python"}, result={"outputs": [output(VALUES, "float32")]})
        seal(method_dir / CASE / "native-cpp" / "cpp-sdk-method.n4a", run=run_record("methods", old=True), recipe={"language": "C++"},
             result={"outputs": [output(VALUES, "float32")]})
        identity = '{"identity": "numpy witness"}'
        (method_dir / contract.IDENTITY_PROOF).write_text(identity, encoding="utf-8")
        old_cpp = {"referenceArchiveSha256": sha256((method_dir / CASE / "python-reference.n4a").read_bytes()).hexdigest(), "status": "pass"}
        pin = {"proof": f"{METHOD}/{contract.IDENTITY_PROOF}", "sha256": sha256(identity.encode()).hexdigest()}
        row = {"id": CASE, "label": CASE, "kind": "spectra", "language": "Python", "native": f"{DIRECTORY}/python-binding.n4a",
               "reference": f"{DIRECTORY}/python-reference.n4a", "tolerance": TOLERANCE,
               "comparison": {"metric": "Max absolute spectral difference", "value": 0.0, "status": "pass"},
               "variantArchives": [{"label": "host0", "path": f"{DIRECTORY}/host0.n4a"}], "cppNative": old_cpp, "referenceIdentity": pin}
        scenario = {"id": CASE, "comparisonProtocol": "python-sdk-spectra-v1", "variants": [{"name": "host0"}],
                    "native": {"name": "n", "referenceCheck": "pass", "referenceDelta": 0.0},
                    "reference": {"name": "NumPy", "symbol": "Kubelka-Munk equation (NumPy)", "version": "2.4.6"}, "libraries": []}
        link = {"comparison": "Max absolute spectral difference", "atol": TOLERANCE, "rtol": 0.0, "max_abs_error": 0.0, "status": "pass"}
        receipt = {"method_id": METHOD, "cases": [{"id": CASE, "runs": [{"id": "python-binding"}, {"id": "python-reference"}], "comparisons": [link]}]}
        self.write(earlier, row, scenario, receipt)
        # --- the later staging (derived): the earlier files byte for byte, plus the sealed R SDK run and its promotion
        shutil.copytree(earlier / METHOD, later / METHOD)
        recipe = r_recipe()
        if mutate := self.option("recipe"):
            mutate(recipe)
        result = {"outputs": [output(self.option("r_values", VALUES), "float64")], "metrics": {}}
        sdk_run = run_record("third_party", sdk_version="0.8.0")
        source_name, adopted_name = f"{DIRECTORY}/{contract.SOURCE_ROUTE}.n4a", f"{DIRECTORY}/{contract.ADOPTED_ROUTE}.n4a"
        source_sha = seal(later / source_name, run=sdk_run, recipe=recipe, result=result)
        derived = contract.derivation(source_name, source_sha)
        adopted_run = {**sdk_run, "role": "reference", "runtime": {**sdk_run["runtime"], "derived_from": derived}}
        if mutate := self.option("adopted_run"):
            mutate(adopted_run)
        adopted_sha = seal(later / adopted_name, run=adopted_run, recipe=recipe, result=result)
        seal(later / DIRECTORY / "native-cpp" / "cpp-sdk-method.n4a", run=run_record("methods", old=False), recipe={"language": "C++"},
             result={"outputs": [output(VALUES, "float32")]})
        previous = copy.deepcopy({
            "reference_archive": row["reference"], "reference_archive_sha256": sha256((earlier / row["reference"]).read_bytes()).hexdigest(),
            "reference_row": scenario["reference"], "comparison": row["comparison"], "reference_identity": pin,
            "reference_identity_sha256": pin["sha256"], "cpp_native": old_cpp})
        stated = {"left": "python-binding", "right": contract.ADOPTED_ROUTE, "atol": TOLERANCE, "rtol": 0.0, "max_abs_error": 0.0,
                  "status": "pass", "right_rounded_to_binary32": True}
        try:
            promotion = contract.promotion(later / source_name, later / adopted_name, derived)
        except ValueError:  # a promotion that changed more than the role: the proof cannot state it, the check refuses it
            promotion = {}
        proof_case = {"previous": previous, "source": {"archive": source_name, "archive_sha256": source_sha},
                      "adopted": {"archive": adopted_name, "archive_sha256": adopted_sha, "derived_from": derived},
                      "promotion": promotion, "comparison": stated}
        if mutate := self.option("proof_case"):
            mutate(proof_case)
        document = {"schema": contract.SCHEMA, "method": METHOD, "cases": {CASE: proof_case}}
        (later / METHOD / contract.PROOF).write_text(json.dumps(document), encoding="utf-8")
        later_row = {**row, "reference": adopted_name, "cppNative": {**old_cpp, "referenceArchiveSha256": adopted_sha},
                     "referenceAdoption": {"proof": f"{METHOD}/{contract.PROOF}", "sha256": sha256((later / METHOD / contract.PROOF).read_bytes()).hexdigest()},
                     "scientificControl": {"archive": row["reference"], "comparison": copy.deepcopy(row["comparison"])},
                     "libraryArchives": [{"label": "NumPy control archive", "path": row["reference"]},
                                         {"label": "mdatools R SDK archive", "path": source_name}]}
        del later_row["referenceIdentity"]  # the proof binds it
        later_scenario = {**scenario, "reference": {"name": "mdatools", "symbol": "mdatools::prep.ref2km", "version": "0.15.0"},
                          "libraries": [{**scenario["reference"], "analyticalControl": True, "status": "measured"}]}
        later_receipt = {**receipt, "cases": [{"id": CASE, "runs": [*receipt["cases"][0]["runs"], {"id": contract.SOURCE_ROUTE},
                                                                       {"id": contract.ADOPTED_ROUTE}],
                                                 "comparisons": [{**link, **contract.LINK_KEYS}, {**link, "left": "python-binding", "right": contract.ADOPTED_ROUTE}]}]}
        if mutate := self.option("case"):
            mutate(later_row)
        if mutate := self.option("scenario"):
            mutate(later_scenario)
        if mutate := self.option("receipt"):
            mutate(later_receipt)
        self.write(later, later_row, later_scenario, later_receipt)
        (later / "runtime" / "core").mkdir(parents=True)
        (later / "runtime" / "core" / "marker.txt").write_text("km")
        if mutate := self.option("files"):
            mutate(later)

    @staticmethod
    def write(root: Path, row: dict, scenario: dict, receipt: dict):
        (root / "index.json").write_text(aggregate.dump({METHOD: {"name": METHOD, "scenarios": [scenario], "cases": [row]}}), encoding="utf-8")
        (root / METHOD / aggregate.RECEIPT).write_text(aggregate.dump(receipt), encoding="utf-8")

    def merge(self, tmp_path: Path, name="out"):
        sources = [aggregate.Source("b4", self.earlier), aggregate.Source("km", self.later)]
        return aggregate.merge(sources, "km", tmp_path / name, {}, {}, None, {f"{METHOD}/{CASE}": "why"}, None, False,
                               {f"{METHOD}/{CASE}": "km"})


@pytest.fixture
def staged(tmp_path):
    return Staged(tmp_path)


def test_a_proof_bound_adoption_is_merged_and_the_aggregate_verifies(tmp_path, staged):
    report, lineage = staged.merge(tmp_path)
    (decision,) = report["overlaps"]
    assert decision["decision"] == "adopted" and decision["kept"] == "km"
    adopted = decision["reference_adoption"]
    assert adopted["tolerance"] == TOLERANCE and adopted["earlier_reference_rows"]["max_abs_difference"] == 0.0
    assert adopted["earlier_reference_rows"]["right_rounded_to_binary32"] is True
    assert adopted["adapter"] == {"file_sha256": HEX, "function_sha256": HEX}
    out = tmp_path / "out"
    # the proof, and the identity proof of the old reference the case no longer pins, travel byte for byte
    assert (out / METHOD / contract.PROOF).read_bytes() == (staged.later / METHOD / contract.PROOF).read_bytes()
    assert (out / METHOD / contract.IDENTITY_PROOF).read_bytes() == (staged.earlier / METHOD / contract.IDENTITY_PROOF).read_bytes()
    assert {f"{METHOD}/{contract.PROOF}", f"{METHOD}/{contract.IDENTITY_PROOF}"} <= set(lineage)
    # the old NumPy witness stays byte for byte
    assert (out / DIRECTORY / "python-reference.n4a").read_bytes() == (staged.earlier / DIRECTORY / "python-reference.n4a").read_bytes()
    checked = aggregate.verify(out, REVISION, {"portable": LIBRARY}, [], lineage)
    assert checked["ok"], checked["problems"]


def test_the_same_scope_without_an_adoption_decision_is_not_merged(tmp_path, staged):
    sources = [aggregate.Source("b4", staged.earlier), aggregate.Source("km", staged.later)]
    with pytest.raises(aggregate.ConflictError, match="disagree on dataset, recipe or result digests"):
        aggregate.merge(sources, "km", tmp_path / "out", {}, {})


@pytest.mark.parametrize("name,edit,message", [
    # --- missing or tampered referenceAdoption
    ("no pin", {"case": lambda row: row.pop("referenceAdoption")},
     "derives from another archive but the case carries no referenceAdoption"),
    ("pin to another path", {"case": lambda row: row["referenceAdoption"].update(proof="elsewhere/reference-adoption.json")},
     "referenceAdoption must pin"),
    ("pin with another digest", {"case": lambda row: row["referenceAdoption"].update(sha256="0" * 64)}, "differs from its digest"),
    ("proof deleted", {"files": lambda root: (root / METHOD / contract.PROOF).unlink()}, "missing or differs from its digest"),
    ("proof edited", {"files": lambda root: (root / METHOD / contract.PROOF).write_text(
        (root / METHOD / contract.PROOF).read_text() + " ", encoding="utf-8")}, "differs from its digest"),
    # --- a widened tolerance
    ("case tolerance widened", {"case": lambda row: row.update(tolerance=1e-3)}, "another tolerance"),
    ("proof states a wider tolerance", {"proof_case": lambda proof: proof["comparison"].update(atol=1e-3)}, "another tolerance"),
    ("proof states no rounding", {"proof_case": lambda proof: proof["comparison"].update(right_rounded_to_binary32=False)}, "another tolerance"),
    # --- an altered historical receipt
    ("old C++ receipt edited", {"proof_case": lambda proof: proof["previous"]["cpp_native"].update(status="fail")},
     "the proof does not state the earlier case's cpp_native"),
    ("old comparison edited in the proof only", {"proof_case": lambda proof: proof["previous"]["comparison"].update(value=1.0)},
     "scientific control"),
    ("old comparison edited in the proof and the control", {
        "proof_case": lambda proof: proof["previous"]["comparison"].update(value=1.0),
        "case": lambda row: row["scientificControl"]["comparison"].update(value=1.0)},
     "the proof does not state the earlier case's comparison"),
    ("old reference row edited", {"proof_case": lambda proof: proof["previous"]["reference_row"].update(version="9")},
     "the proof does not state the earlier case's reference_row"),
    ("old receipt run dropped", {"receipt": lambda receipt: receipt["cases"][0]["runs"].pop(0)}, "a run of the earlier comparison receipt is not kept"),
    ("old receipt link dropped", {"receipt": lambda receipt: receipt["cases"][0]["comparisons"].pop(0)},
     "a comparison link of the earlier receipt is not kept"),
    ("old receipt link edited", {"receipt": lambda receipt: receipt["cases"][0]["comparisons"][0].update(max_abs_error=1.0)},
     "a comparison link of the earlier receipt is not kept"),
    # --- the old NumPy witness
    ("numpy witness rewritten", {"files": lambda root: (root / DIRECTORY / "python-reference.n4a").write_bytes(b"other")},
     "differs from the digest of the proof|cannot be read|rewritten"),
    ("identity proof edited", {"files": lambda root: (root / METHOD / contract.IDENTITY_PROOF).write_text("{}")},
     "identity proof is missing or differs"),
    ("identity proof dropped", {"files": lambda root: (root / METHOD / contract.IDENTITY_PROOF).unlink()},
     "identity proof is missing or differs"),
    ("control dropped from the library rows", {"scenario": lambda scenario: scenario.update(libraries=[])}, "analytical control library row"),
    ("control dropped from the library archives", {"case": lambda row: row.update(libraryArchives=[])}, "library archives"),
    ("scientific control dropped", {"case": lambda row: row.pop("scientificControl")}, "scientific control"),
    # --- a mismatched source
    ("source archive replaced", {"files": lambda root: (root / DIRECTORY / f"{contract.SOURCE_ROUTE}.n4a").write_bytes(b"other")},
     "differs from the digest of the proof"),
    ("adopted archive replaced", {"files": lambda root: (root / DIRECTORY / f"{contract.ADOPTED_ROUTE}.n4a").write_bytes(b"other")},
     "cannot be read|differs from the digest of the proof"),
    ("promotion edited", {"proof_case": lambda proof: proof["promotion"]["members_unchanged"].update({"result.json": "0" * 64})},
     "the promotion differs from its proof"),
    ("derivation of another source", {"proof_case": lambda proof: proof["adopted"]["derived_from"].update(source_archive_sha256="0" * 64)},
     "does not derive from the source archive"),
    ("run record changed beyond the role", {"adopted_run": lambda run: run["runtime"].update(R="9.9")}, "only the role and the derivation"),
    # --- a dropped role or build
    ("variant archive dropped", {"files": lambda root: (root / DIRECTORY / "host0.n4a").unlink()}, "files of the earlier case are missing"),
    ("variant row dropped", {"case": lambda row: row.pop("variantArchives")}, "variantArchives is not preserved"),
    ("variant archive rewritten", {"files": lambda root: (root / DIRECTORY / "host0.n4a").write_bytes(b"x")}, "were rewritten|cannot be read|bound to host"),
    ("C++ operand dropped", {"case": lambda row: row.pop("cppNative")}, "C\\+\\+ operand"),
    # --- the same dataset and parameters, the declared transform and adapter
    ("other fit parameters", {"recipe": lambda recipe: recipe["methods_params"].update(epsilon=0.2)}, "declares the parameters"),
    ("adapter missing", {"recipe": lambda recipe: recipe["pipeline"].pop(0)}, "named epsilon-clip adapter"),
    ("adapter clips another bound", {"recipe": lambda recipe: recipe["pipeline"][0]["params"].update(lower=0.1)}, "named epsilon-clip adapter"),
    ("adapter without a version", {"recipe": lambda recipe: recipe["pipeline"][0]["params"].update(function_sha256="x")},
     "named epsilon-clip adapter"),
    ("another stock callable", {"recipe": lambda recipe: recipe["pipeline"][1].update(operator="prospectr::snv")}, "declared stock callable"),
    ("the raw stock default", {"recipe": lambda recipe: recipe.update(protocol="raw-default")}, "protocol"),
    # --- numbers
    ("rows move beyond the tolerance", {"r_values": [[0.5, 1.25], [2.0, 0.0625 + 1e-5]]}, "outside the typed spectral tolerance"),
    ("a pass the numbers do not give", {"case": lambda row: row["comparison"].update(value=1.0)}, "states a status its value does not give"),
])
def test_an_adoption_that_the_contract_does_not_admit_is_refused(tmp_path, name, edit, message):
    staged = Staged(tmp_path, **edit)
    with pytest.raises(aggregate.ConflictError, match=message):
        staged.merge(tmp_path)
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.partial").exists()


def test_an_adoption_is_refused_for_a_scope_it_is_not_defined_for(tmp_path, staged, monkeypatch):
    case = json.loads((staged.later / "index.json").read_text())[METHOD]["cases"][0]
    with pytest.raises(ValueError, match="defined for"):
        contract.check_proof(staged.later, "preprocessing.scatter.snv", case)
    monkeypatch.setattr(contract, "SCOPES", {"preprocessing.signal_conversion.from_kubelka_munk": contract.SCOPES[METHOD]})
    with pytest.raises(aggregate.ConflictError, match="defined for"):
        staged.merge(tmp_path)


def test_a_dtype_pair_with_no_rounding_rule_is_refused():
    one = {"outputs": [output(VALUES, "float64")]}
    two = {"outputs": [output(VALUES, "float32")]}
    with pytest.raises(ValueError, match="no rounding rule"):
        contract.difference(one, two)
    assert contract.difference(two, two)["right_rounded_to_binary32"] is False
    assert contract.difference(two, one)["right_rounded_to_binary32"] is True


def test_binary64_rows_are_compared_at_the_binary32_storage_and_nothing_wider():
    stored = [[0.30000001192092896, 1.0]]
    exact = {"outputs": [{**output(stored, "float32"), "shape": [1, 2], "sample_ids": ["a"]}]}
    nearby = {"outputs": [{**output([[0.3, 1.0]], "float64"), "shape": [1, 2], "sample_ids": ["a"]}]}
    measured = contract.difference(exact, nearby)
    assert measured["max_abs_difference"] == 0.0 and measured["max_abs_difference_binary64"] == pytest.approx(1.19e-8, rel=1e-2)
    far = {"outputs": [{**output([[0.3 + 1e-6, 1.0]], "float64"), "shape": [1, 2], "sample_ids": ["a"]}]}
    assert contract.difference(exact, far)["max_abs_difference"] > TOLERANCE


def test_a_reference_that_derives_from_another_archive_without_an_adopting_case_fails_the_aggregate_verification(tmp_path, staged):
    staged.merge(tmp_path)
    out = tmp_path / "out"
    index = json.loads((out / "index.json").read_text())
    row = index[METHOD]["cases"][0]
    row["reference"] = f"{DIRECTORY}/python-reference.n4a"
    for key in ("referenceAdoption", "scientificControl"):
        row.pop(key)
    (out / "index.json").write_text(aggregate.dump(index))
    problems = aggregate.verify(out, REVISION, {}, [], None)["problems"]
    assert any("derives from another archive but no case adopts it" in item for item in problems)


@pytest.mark.parametrize("damage", ["proof", "witness", "tolerance"])
def test_the_aggregate_verification_catches_damage_after_the_merge(tmp_path, staged, damage):
    staged.merge(tmp_path)
    out = tmp_path / "out"
    if damage == "proof":
        (out / METHOD / contract.PROOF).write_text("{}")
    elif damage == "witness":
        (out / DIRECTORY / "python-reference.n4a").write_bytes(b"other")
    else:
        index = json.loads((out / "index.json").read_text())
        index[METHOD]["cases"][0]["tolerance"] = 1e-3
        (out / "index.json").write_text(aggregate.dump(index))
    problems = aggregate.verify(out, REVISION, {}, [], None)["problems"]
    assert any("referenceAdoption" in item or "python-reference.n4a" in item for item in problems), problems


def test_two_sources_may_carry_the_old_identity_proof_byte_for_byte(tmp_path, staged):
    """A method whose other cases keep pinning the identity proof they have always pinned still merges with an adopted case."""
    second = json.loads((staged.earlier / "index.json").read_text())
    other = copy.deepcopy(second[METHOD]["cases"][0])
    other["id"] = "other-case"
    second[METHOD]["cases"].append(other)
    second[METHOD]["scenarios"].append({**second[METHOD]["scenarios"][0], "id": "other-case"})
    shutil.copytree(staged.earlier / DIRECTORY, staged.earlier / METHOD / "other-case")
    for key in ("native", "reference"):
        other[key] = other[key].replace(CASE, "other-case")
    other["variantArchives"] = [{"label": "host0", "path": f"{METHOD}/other-case/host0.n4a"}]
    (staged.earlier / "index.json").write_text(aggregate.dump(second))
    receipt = json.loads((staged.earlier / METHOD / aggregate.RECEIPT).read_text())
    receipt["cases"].append({**receipt["cases"][0], "id": "other-case"})
    (staged.earlier / METHOD / aggregate.RECEIPT).write_text(aggregate.dump(receipt))
    report, _ = staged.merge(tmp_path)
    assert report["decisions"]["adopted"] == 1 and report["aggregate"]["cases_by_source"] == {"b4": 1, "km": 1}


def test_the_production_verification_reports_an_adopted_case_whose_proof_is_broken(tmp_path, staged, monkeypatch):
    from benchmarks.cross_binding import cpp_pipeline_reference_evidence
    from benchmarks.cross_binding import stage_spectral_sdk_preview as stager

    staged.merge(tmp_path)
    out = tmp_path / "out"
    seen = []
    monkeypatch.setattr(stager, "verify_preview_results", lambda *args: seen.append("results"))
    monkeypatch.setattr(stager, "verify_sdk_numerical_limits", lambda *args: None)
    monkeypatch.setattr(stager, "verify_wasm_replay_runtime", lambda *args, **kwargs: {})
    # The fixture has synthetic archive bytes. Stub the Core readers while
    # exercising the real adoption proof against those bytes.
    monkeypatch.setattr(cpp_pipeline_reference_evidence, "apply_cpp_pipeline_runs",
                        lambda *args, **kwargs: None)
    report = aggregate.stager_verify(out, Path("sdk.js"), "node", None, workers=1)
    assert report["ok"], report
    assert seen == ["results"]
    (out / DIRECTORY / "python-reference.n4a").write_bytes(b"other")
    report = aggregate.stager_verify(out, Path("sdk.js"), "node", None, workers=1)
    assert not report["ok"] and "referenceAdoption" in report["failures"][0]["error"] and seen == ["results"]
