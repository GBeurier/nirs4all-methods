"""A sealed SDK reference inherits a canonical third-party identity only when execution proves it."""

import copy
import hashlib
import json
import string
import sys
from importlib import metadata
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pytest

from benchmarks.cross_binding import reference_identity_worker as worker
from benchmarks.cross_binding.reference_identity_proof import (
    PROOF_NAME,
    ProofError,
    matrix_digest,
    prove,
    proven_cases,
    read_sealed,
    rounded_digest,
    verify_receipt,
)
from benchmarks.cross_binding.run_cpp_pipeline_reference import (
    _select,
    _with_proven_operand,
)
from benchmarks.cross_binding.wrapped_reference import expose_proven_reference

METHOD = "preprocessing.derivatives.derivate"
NUMPY = metadata.version("numpy")
PARAMS = {"order": 2, "delta": 0.5}
RNG = np.random.default_rng(20261205)
FIT = RNG.normal(size=(6, 9)).astype(np.float32).astype(np.float64)
EVALUATE = RNG.normal(size=(4, 9)).astype(np.float32).astype(np.float64)
RUNTIME = {"python": "3.11.15", "numpy": "2.4.6", "sdk": "nirs4all", "sdk_version": "1.4.15",
           "sdk_git_commit": "0" * 40, "sdk_source_dirty": False}


def _seal(path, *, label="numpy.diff", params=PARAMS, values=None, evaluate=EVALUATE, fit=FIT, method=METHOD):
    """A minimal sealed archive with the members a reference archive carries."""
    if values is None:
        values = (np.diff(evaluate, n=params["order"], axis=1) / params["delta"] ** params["order"]).astype(np.float32)
    members = {
        "dataset.json": {"fit": {"x": fit.tolist()}, "evaluate": {"x": evaluate.tolist()}},
        "recipe.json": {"language": "Python", "engine": "legacy", "pipeline": [
            {"operator": label, "params": params, "id": "transform"},
            {"id": "observer", "operator": "qualification_capture_spectra", "params": None}]},
        "result.json": {"outputs": [{"name": "spectra", "dtype": "float32", "shape": list(values.shape),
                                     "values": np.asarray(values, dtype=np.float32).astype(np.float64).tolist()}]},
        "run.json": {"method": method, "role": "reference", "mode": "in-n4a", "runtime": RUNTIME},
    }
    blobs = {name: json.dumps(value, sort_keys=True).encode() for name, value in members.items()}
    manifest = {"members": [{"path": name, "byte_length": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
                            for name, blob in blobs.items()]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", ZIP_STORED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, blob in blobs.items():
            archive.writestr(name, blob)


def _preview(tmp_path, *, method=METHOD, **seal):
    root = tmp_path / "preview"
    _seal(root / method / "case" / "python-reference.n4a", method=method, **seal)
    case = {"id": "case", "kind": "spectra", "native": f"{method}/case/python-binding.n4a",
            "reference": f"{method}/case/python-reference.n4a"}
    (root / "index.json").write_text(json.dumps({method: {"cases": [case], "scenarios": []}}))
    return root


def _composition(tmp_path, *, symbol="numpy.diff", version=NUMPY, kind="external", language="Python", method=METHOD):
    path = tmp_path / "composition.json"
    path.write_text(json.dumps({"methods": [{"id": method, "canonicalReference": {"kind": kind, "measurement": {
        "name": symbol, "language": language, "symbol": symbol, "version": version}}}]}))
    return path


def _lock(tmp_path, version=NUMPY, extra=()):
    path = tmp_path / "spectral.lock"
    path.write_text("".join(f"{name}=={release}\n" for name, release in (("numpy", version), *extra)))
    return path


def _prove(tmp_path, root, *, method=METHOD, lock=None, **composition):
    out = tmp_path / "proofs"
    summary, entries = prove(root, _composition(tmp_path, method=method, **composition), out, sys.executable,
                             lock=lock or _lock(tmp_path), methods=[method])
    return out, summary, entries


def _case(root, method=METHOD):
    return json.loads((root / "index.json").read_bytes())[method]["cases"][0]


def _attach(root, out, *, edit=None, rehash=True, method=METHOD):
    """Copy the proof next to the archives as the campaign does and return the case that carries its receipt."""
    document = json.loads((out / method / PROOF_NAME).read_bytes())
    if edit:
        edit(document["cases"]["case"])
    target = root / method / PROOF_NAME
    target.write_text(json.dumps(document, sort_keys=True))
    sha256 = hashlib.sha256(target.read_bytes()).hexdigest() if rehash else "0" * 64
    return {**_case(root, method), "referenceIdentity": {"proof": f"{method}/{PROOF_NAME}", "sha256": sha256}}


def test_stdlib_digests_equal_the_workers_numpy_digests():
    matrix = RNG.normal(size=(3, 5))
    assert matrix_digest(matrix.tolist()) == worker._digest(matrix)
    rounded = matrix.astype(np.float32)
    assert rounded_digest(matrix.tolist(), "float32") == worker._digest(rounded)
    with pytest.raises(ProofError):
        rounded_digest([[1e300]], "float32")


def test_verified_direct_r_script_is_the_one_the_worker_runs():
    spectral = pytest.importorskip("benchmarks.cross_binding.spectral_live_evidence")
    assert worker.R_KM_SCRIPT == spectral._R_KM


def test_every_claim_declares_what_it_stands_for_and_formats_its_version_from_declared_packages():
    for symbol, claim in worker.CLAIMS.items():
        used = {field for _, field, _, _ in string.Formatter().parse(claim["version"]) if field}
        assert claim["labels"] and used and used <= set(claim["dists"]) and claim["language"] in {"Python", "R"}, symbol
        assert claim["trace"] or claim["language"] == "R", symbol


def test_reproduced_output_publishes_the_canonical_identity_and_survives_reverification(tmp_path):
    root = _preview(tmp_path)
    out, summary, entries = _prove(tmp_path, root)

    assert summary == {METHOD: {"eligible": 1}}
    (entry,) = entries.values()
    assert entry["status"] == "reproduced" and entry["maxAbs"] == 0.0 and entry["calls"] == {"numpy.diff": 1}
    identity = verify_receipt(root, METHOD, _attach(root, out))
    assert (identity["name"], identity["language"], identity["symbol"], identity["version"]) == (
        "numpy.diff", "Python", "numpy.diff", NUMPY)
    assert identity["proof"]["maxAbs"] == 0.0
    (root / METHOD / PROOF_NAME).write_bytes((out / METHOD / PROOF_NAME).read_bytes())
    assert set(proven_cases(out, root, METHOD)) == {"case"}


def test_canonical_identity_must_equal_the_proven_one_field_for_field(tmp_path):
    root = _preview(tmp_path)
    _, summary, entries = _prove(tmp_path, root, version="2.9.9")
    (entry,) = entries.values()
    assert summary == {METHOD: {"reproduced": 1}} and not entry["eligible"]
    assert "is not the canonical reference" in entry["reason"]


def test_a_proof_in_an_environment_that_is_not_the_pinned_one_is_refused(tmp_path):
    root = _preview(tmp_path)
    out = tmp_path / "proofs"
    _, entries = prove(root, _composition(tmp_path), out, sys.executable, lock=_lock(tmp_path, "0.0.1"),
                       methods=[METHOD])
    (entry,) = entries.values()
    assert not entry["eligible"] and "is not the pinned 0.0.1" in entry["reason"]


def test_output_that_the_callable_does_not_compute_is_a_reported_mismatch(tmp_path):
    flawed = (np.diff(EVALUATE, n=2, axis=1) / PARAMS["delta"]).astype(np.float32)   # delta, not delta ** order
    root = _preview(tmp_path, values=flawed)
    _, summary, entries = _prove(tmp_path, root)
    (entry,) = entries.values()
    assert summary == {METHOD: {"differs": 1}} and not entry["eligible"] and entry["maxAbs"] > 0 and entry["differing"] > 0
    assert "differs from the sealed reference output" in entry["reason"]


def test_options_outside_the_claim_are_refused_not_adapted(tmp_path):
    root = _preview(tmp_path, params={**PARAMS, "extra": 1})
    _, summary, entries = _prove(tmp_path, root)
    (entry,) = entries.values()
    assert summary == {METHOD: {"parameter_mapping_refused": 1}} and not entry["eligible"]


@pytest.mark.parametrize(("canonical", "label", "status"), [
    ({"symbol": "scipy.signal.correlate", "version": "1"}, "numpy.diff", "no_claim"),
    ({"symbol": "numpy.diff"}, "harness.diff", "label_not_claimed"),
    ({"symbol": "numpy.diff", "kind": "native"}, "numpy.diff", "native_reference"),
])
def test_no_claim_wrong_label_or_native_canonical_reference_keeps_the_existing_control(tmp_path, canonical, label, status):
    root = _preview(tmp_path, label=label)
    _, summary, entries = _prove(tmp_path, root, **canonical)
    (entry,) = entries.values()
    assert summary == {METHOD: {status: 1}} and not entry["eligible"] and entry["reason"]


@pytest.mark.parametrize("tamper", ["archive", "label", "options", "inputs", "output", "proof", "verdict"])
def test_a_receipt_is_refused_when_any_binding_to_the_archive_or_the_proof_changes(tmp_path, tamper):
    root = _preview(tmp_path)
    out, *_ = _prove(tmp_path, root)
    edits = {
        "label": lambda entry: entry.update(label="numpy.gradient"),
        "options": lambda entry: entry.update(params={**PARAMS, "delta": 1.0}),
        "inputs": lambda entry: entry["inputSha256"].update(fit="0" * 64),
        "output": lambda entry: entry.update(expectedSha256="0" * 64, roundedSha256="0" * 64),
        "verdict": lambda entry: entry.update(eligible=False, reason="edited"),
    }
    case = _attach(root, out, edit=edits.get(tamper), rehash=tamper != "proof")
    if tamper == "archive":
        _seal(root / case["reference"], evaluate=EVALUATE + 1.0)
    with pytest.raises(ProofError):
        verify_receipt(root, METHOD, case)


def test_a_sealed_archive_whose_member_changed_after_sealing_is_refused(tmp_path):
    root = _preview(tmp_path)
    path = root / METHOD / "case" / "python-reference.n4a"
    with ZipFile(path) as source:
        members = {name: source.read(name) for name in source.namelist()}
    members["result.json"] = members["result.json"].replace(b"float32", b"float64")
    with ZipFile(path, "w") as target:
        for name, blob in members.items():
            target.writestr(name, blob)
    with pytest.raises(ProofError, match="differs from its manifest"):
        read_sealed(path)


def test_the_published_reference_row_takes_the_proven_identity_and_names_the_archived_run(tmp_path):
    root = _preview(tmp_path)
    out, *_ = _prove(tmp_path, root)
    case = _attach(root, out)
    row = {"name": "NumPy", "symbol": "numpy.diff", "version": "2.4.6", "language": "Python", "note": "nirs4all 1.4.15"}

    published = expose_proven_reference(row, root, METHOD, case, RUNTIME)

    assert (published["name"], published["symbol"], published["version"]) == ("numpy.diff", "numpy.diff", NUMPY)
    assert "reproduced exactly by numpy.diff" in published["note"] and "Archived SDK run: nirs4all 1.4.15" in published["note"]
    assert "NumPy 2.4.6" in published["note"]
    # No receipt: the archive's own identity is kept. A receipt the archive does not support is refused.
    untouched = {"name": "NumPy", "symbol": "numpy.diff", "version": "2.4.6"}
    assert expose_proven_reference(dict(untouched), root, METHOD, _case(root), RUNTIME) == untouched
    _seal(root / case["reference"], evaluate=EVALUATE * 2)
    with pytest.raises(ProofError):
        expose_proven_reference(dict(row), root, METHOD, copy.deepcopy(case), RUNTIME)


def test_only_a_verified_identity_makes_the_sealed_reference_the_canonical_cpp_operand():
    case = {"id": "c", "kind": "spectra", "language": "Python", "tolerance": 1e-6,
            "comparison": {"metric": "Max absolute spectral difference", "status": "pass"}}
    scenario = {"id": "c", "reference": {}}
    assert not _select(case, _with_proven_operand(scenario, None), False, "spectra")
    assert _select(case, _with_proven_operand(scenario, {"symbol": "numpy.diff"}), False, "spectra")
    assert "canonicalReferenceOperand" not in scenario
