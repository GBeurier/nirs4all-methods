"""A sealed SDK reference inherits a canonical third-party identity only when execution proves it."""

import copy
import hashlib
import json
import string
import sys
import warnings
from importlib import metadata
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pytest

from benchmarks.cross_binding import reference_identity_worker as worker
from benchmarks.cross_binding.reference_identity_proof import (
    ATTESTATION,
    ATTESTATION_SCHEMA,
    BATCH_CONTROL,
    PROOF_NAME,
    ProofError,
    attestation_refusal,
    matrix_digest,
    prove,
    proven_cases,
    read_lock,
    read_sealed,
    rounded_digest,
    verify_receipt,
)
from benchmarks.cross_binding.wrapped_reference import expose_proven_reference

METHOD = "preprocessing.derivatives.derivate"
NUMPY = metadata.version("numpy")
PARAMS = {"order": 2, "delta": 0.5}
RNG = np.random.default_rng(20261205)
FIT = RNG.normal(size=(6, 9)).astype(np.float32).astype(np.float64)
EVALUATE = RNG.normal(size=(4, 9)).astype(np.float32).astype(np.float64)
# The runtime block of a real archive recorded by the Python SDK run: it names the SDK, the route and the versions the
# recorder read, and no callable. A fresh standalone proof cannot turn it into an execution of a canonical callable.
RUNTIME = {"python": "3.11.15", "numpy": "2.4.6", "sdk": "nirs4all", "sdk_version": "1.4.15", "engine": "legacy",
           "entrypoint": "nirs4all.run", "sdk_git_commit": "0" * 40, "sdk_source_dirty": False, "scipy": "1.17.1",
           "route": {"code": "nirs4all.explicit_legacy_engine", "engine": "legacy", "operation": "run", "schema_version": 1}}


def attested_runtime(*, callables=None, packages=None, schema=ATTESTATION_SCHEMA, **runtime):
    """The runtime of a run whose recorder attested the callables the SDK invoked (``sdk_execution_attestation``)."""
    block = {"schema": schema, "callables": {"numpy.diff": 1} if callables is None else callables,
             "packages": packages if packages is not None else {"numpy": {
                 "version": NUMPY, "module": "numpy", "file_sha256": "1" * 64, "record_verified": True}}}
    return {**RUNTIME, "numpy": NUMPY, **runtime, ATTESTATION: block}


def _seal(path, *, label="numpy.diff", params=PARAMS, values=None, evaluate=EVALUATE, fit=FIT, method=METHOD,
          runtime=None, output=None):
    """A minimal sealed archive with the members a reference archive carries."""
    if values is None:
        values = (np.diff(evaluate, n=params["order"], axis=1) / params["delta"] ** params["order"]).astype(np.float32)
    members = {
        "dataset.json": {"fit": {"x": fit.tolist()}, "evaluate": {"x": evaluate.tolist()}},
        "recipe.json": {"language": "Python", "engine": "legacy", "pipeline": [
            {"operator": label, "params": params, "id": "transform"},
            {"id": "observer", "operator": "qualification_capture_spectra", "params": None}]},
        "result.json": {"outputs": [output if output is not None else {
            "name": "spectra", "dtype": "float32", "shape": list(values.shape),
            "values": np.asarray(values, dtype=np.float32).astype(np.float64).tolist()}]},
        "run.json": {"method": method, "role": "reference", "mode": "in-n4a", "runtime": runtime or RUNTIME},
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


def test_typed_outputs_do_not_abort_the_spectral_reference_campaign(tmp_path):
    root = _preview(tmp_path, output={"name": "folds", "folds": [[[0], [1]]]})
    _, summary, entries = _prove(tmp_path, root)
    (entry,) = entries.values()
    assert summary == {METHOD: {"unsupported_output": 1}}
    assert entry["referenceArchiveSha256"] and not entry["eligible"]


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


def test_a_standalone_witness_is_attached_to_the_row_and_never_relabels_it(tmp_path):
    """The proof is a fresh call in another interpreter: it proves what numpy.diff computes, not what the archive ran."""
    root = _preview(tmp_path)
    out, summary, _ = _prove(tmp_path, root)
    case = _attach(root, out)
    assert summary == {METHOD: {"eligible": 1}}                    # the witness itself is exact and stays proven
    row = {"name": "NumPy", "symbol": "numpy.diff", "version": "2.4.6", "language": "Python", "note": "nirs4all 1.4.15"}

    identity = verify_receipt(root, METHOD, case)
    published = expose_proven_reference(row, root, METHOD, case, RUNTIME)

    assert identity["proof"]["maxAbs"] == 0.0 and identity["attested"] is False
    assert "attests no callable or package execution" in identity["attestationRefusal"]
    assert "numpy 2.4.6, scipy 1.17.1" in identity["attestationRefusal"]
    # The archive keeps the identity it recorded: NumPy 2.4.6 ran, not the pinned NumPy of the witness.
    assert (published["name"], published["symbol"], published["version"]) == ("NumPy", "numpy.diff", "2.4.6")
    assert published["identityWitness"] == {
        "name": "numpy.diff", "language": "Python", "symbol": "numpy.diff", "version": NUMPY, "executedByArchive": False,
        "proofSha256": identity["proof"]["sha256"], "maxAbs": 0.0, "reason": identity["attestationRefusal"]}
    assert published["note"].startswith("nirs4all 1.4.15 · Standalone witness, not executed by the archived run: ")
    assert f"Reference output reproduced exactly by numpy.diff {NUMPY} (Python) on the archived input bits" in published["note"]
    # Publishing twice is stable, and a row without a receipt is untouched.
    assert expose_proven_reference(dict(published), root, METHOD, case, RUNTIME) == published
    untouched = {"name": "NumPy", "symbol": "numpy.diff", "version": "2.4.6"}
    assert expose_proven_reference(dict(untouched), root, METHOD, _case(root), RUNTIME) == untouched
    # A receipt the archive does not support is refused, never published.
    _seal(root / case["reference"], evaluate=EVALUATE * 2)
    with pytest.raises(ProofError):
        expose_proven_reference(dict(row), root, METHOD, copy.deepcopy(case), RUNTIME)


def test_an_archive_that_attests_the_same_callable_and_package_version_takes_the_canonical_identity(tmp_path):
    """Same-package actual SDK positive: the archived run recorded numpy.diff called by the SDK at the witness's NumPy."""
    runtime = attested_runtime()
    root = _preview(tmp_path, runtime=runtime)
    out, *_ = _prove(tmp_path, root)
    case = _attach(root, out)
    row = {"name": "NumPy", "symbol": "numpy.diff", "version": "2.4.6", "language": "Python", "note": "nirs4all 1.4.15"}

    identity = verify_receipt(root, METHOD, case)
    published = expose_proven_reference(row, root, METHOD, case, runtime)

    assert identity["attested"] is True and identity["attestationRefusal"] is None
    assert (published["name"], published["symbol"], published["version"]) == ("numpy.diff", "numpy.diff", NUMPY)
    assert "identityWitness" not in published
    assert "reproduced exactly by numpy.diff" in published["note"] and "executed by the archived run (numpy.diff ×1)" in published["note"]
    assert "Archived SDK run: nirs4all 1.4.15" in published["note"] and "Standalone witness" not in published["note"]
    assert set(proven_cases(out, root, METHOD, attested_only=True)) == {"case"}


@pytest.mark.parametrize(("name", "runtime", "reason"), [
    ("no attestation recorded (every archive sealed before the recorder attested)", RUNTIME,
     "attests no callable or package execution"),
    ("another package version than the witness ran", attested_runtime(packages={"numpy": {
        "version": "0.0.1", "module": "numpy", "file_sha256": "1" * 64, "record_verified": True}}),
     f"the archived run executed numpy 0.0.1; the standalone witness ran numpy {NUMPY}"),
    ("another callable than the witness called", attested_runtime(callables={"numpy.gradient": 1}),
     "the archived run called ['numpy.gradient'], not the proof's ['numpy.diff']"),
    ("an extra callable beside the witness's", attested_runtime(callables={"numpy.diff": 1, "numpy.gradient": 1}),
     "not the proof's ['numpy.diff']"),
    ("the callable was declared but never called", attested_runtime(callables={"numpy.diff": 0}), "not the proof's"),
    ("a call count that is not an integer", attested_runtime(callables={"numpy.diff": True}), "not the proof's"),
    ("the package is not verified against its install record", attested_runtime(packages={"numpy": {
        "version": NUMPY, "module": "numpy", "file_sha256": "1" * 64, "record_verified": False}}),
     "did not record numpy verified against its install record"),
    ("the package is absent", attested_runtime(packages={}), "did not record numpy verified"),
    ("another attestation schema", attested_runtime(schema="other"), "attests no callable or package execution"),
    ("not recorded by nirs4all.run", attested_runtime(entrypoint="nirs4all.predict"), "not recorded by a nirs4all.run"),
    ("another SDK", attested_runtime(sdk="other"), "not recorded by a nirs4all.run"),
])
def test_the_archives_own_receipt_must_attest_the_same_callable_package_and_version(tmp_path, name, runtime, reason):
    root = _preview(tmp_path, runtime=runtime)
    out, *_ = _prove(tmp_path, root)
    case = _attach(root, out)

    identity = verify_receipt(root, METHOD, case)             # the witness verifies in every case
    published = expose_proven_reference({"name": "NumPy", "symbol": "numpy.diff", "version": "2.4.6"}, root, METHOD, case, runtime)

    assert identity["proof"]["maxAbs"] == 0.0 and identity["attested"] is False, name
    assert reason in identity["attestationRefusal"], (name, identity["attestationRefusal"])
    assert published["version"] == "2.4.6" and published["identityWitness"]["executedByArchive"] is False, name
    assert proven_cases(out, root, METHOD, attested_only=True) == {}, name


def test_attested_cases_are_the_only_ones_the_campaign_may_make_canonical(tmp_path):
    root = _preview(tmp_path, runtime=RUNTIME)
    out, *_ = _prove(tmp_path, root)
    assert set(proven_cases(out, root, METHOD)) == {"case"}
    assert proven_cases(out, root, METHOD, attested_only=True) == {}


def test_an_r_witness_bound_to_a_python_sdk_archive_is_never_the_archives_execution():
    """The direct R proof ran prospectr::msc in Rscript; the archive is a Python SDK run, even one that attests Python calls."""
    entry = {"claim": "prospectr::msc", "trace": [], "identity": {
        "name": "prospectr::msc", "language": "R", "symbol": "prospectr::msc", "version": "0.2.8"}}
    environment = {"R": {"version": "4.3.3"}, "prospectr": {"version": "0.2.8", "file_sha256": "2" * 64}}
    recipe = {"language": "Python", "pipeline": [{"id": "transform", "operator": "scipy.linalg.lstsq (gelsd, MSC)"}]}
    runtime = attested_runtime(callables={"scipy.linalg.lstsq": 1})

    reason = attestation_refusal(recipe, runtime, entry, environment)

    assert reason == ("the proof called prospectr::msc (R) in a separate process; the archived run executed in the "
                      "Python SDK and never called it")
    assert attestation_refusal({**recipe, "language": "R"}, RUNTIME, entry, environment) is not None   # no R recorder exists


def test_only_a_verified_identity_makes_the_sealed_reference_the_canonical_cpp_operand():

    from benchmarks.cross_binding.run_cpp_pipeline_reference import (
        _select,
        _with_proven_operand,
    )

    case = {"id": "c", "kind": "spectra", "language": "Python", "tolerance": 1e-6,
            "comparison": {"metric": "Max absolute spectral difference", "status": "pass"}}
    scenario = {"id": "c", "reference": {}}
    assert not _select(case, _with_proven_operand(scenario, None), False, "spectra")
    assert _select(case, _with_proven_operand(scenario, {"symbol": "numpy.diff"}), False, "spectra")
    assert "canonicalReferenceOperand" not in scenario


# --- a generated calibration batch whose reference is one SciPy call ------------------------------------------------

SPLINE = "scipy.interpolate.UnivariateSpline"
SPLINE_METHOD = "augmentation.splines.spline_smoothing"
HARNESS_LABEL = "scipy_reference.SplineSmoothing"
SEED = 107
SAMPLE_IDS = [f"s{i}" for i in range(len(FIT))]
TARGETS = [float(i) for i in range(len(FIT))]


def _spline_rows(fit):
    from scipy.interpolate import UnivariateSpline

    channels = np.arange(fit.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.stack([UnivariateSpline(channels, row, k=3, s=1 / len(channels))(channels) for row in fit])


def attested_spline_runtime(*, calls=None, packages=None, **runtime):
    """The runtime of a recorder-attested SDK run that called the SciPy spline once per calibration row."""
    scipy_version = metadata.version("scipy")
    records = {name: {"version": metadata.version(name), "module": name, "file_sha256": "1" * 64, "record_verified": True}
               for name in ("scipy", "numpy")}
    block = {"schema": ATTESTATION_SCHEMA, "callables": {SPLINE: len(FIT)} if calls is None else calls,
             "packages": records if packages is None else packages, "warnings": {}}
    return {**RUNTIME, "numpy": NUMPY, "scipy": scipy_version, "seed": SEED, **runtime, ATTESTATION: block}


def _seal_generated(path, *, label=HARNESS_LABEL, symbol=SPLINE, params=None, values=None, control=None,
                    run_seed=SEED, origins=None, partition="generated_calibration", targets=None, runtime=None):
    """A reference archive of one generated calibration batch, shaped like the augmentation harness' own."""
    pytest.importorskip("scipy.interpolate")
    params = {"seed": SEED} if params is None else params
    values = _spline_rows(FIT) if values is None else values
    origins = list(range(len(FIT))) if origins is None else origins
    members = {
        "dataset.json": {"fit": {"x": FIT.tolist(), "y": TARGETS, "sample_ids": SAMPLE_IDS},
                         "evaluate": {"x": EVALUATE.tolist()}},
        "recipe.json": {"language": "Python", "engine": "legacy", "pipeline": [
            {"id": "sample-control", "operator": "sample_augmentation", "params": control or dict(BATCH_CONTROL)},
            {"operator": label, "params": params, "reference_symbol": symbol, "id": "augmenter"},
            {"id": "observer", "operator": "qualification_capture_augmented_calibration"}]},
        "result.json": {"outputs": [{
            "name": "spectra", "dtype": "float32", "shape": list(np.shape(values)), "partition": partition,
            "values": np.asarray(values, dtype=np.float32).astype(np.float64).tolist(),
            "origin_sample_indices": origins, "origin_ids": [SAMPLE_IDS[i] for i in origins],
            "y": TARGETS if targets is None else targets}]},
        "run.json": {"method": SPLINE_METHOD, "role": "reference", "mode": "in-n4a",
                     "runtime": runtime or {**RUNTIME, "seed": run_seed}},
    }
    blobs = {name: json.dumps(value, sort_keys=True).encode() for name, value in members.items()}
    manifest = {"members": [{"path": name, "byte_length": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
                            for name, blob in blobs.items()]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", ZIP_STORED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, blob in blobs.items():
            archive.writestr(name, blob)


def _generated_preview(tmp_path, **seal):
    root = tmp_path / "preview"
    _seal_generated(root / SPLINE_METHOD / "case" / "python-reference.n4a", **seal)
    case = {"id": "case", "kind": "spectra", "partition": "generated_calibration", "language": "Python",
            "native": f"{SPLINE_METHOD}/case/python-binding.n4a",
            "reference": f"{SPLINE_METHOD}/case/python-reference.n4a"}
    (root / "index.json").write_text(json.dumps({SPLINE_METHOD: {"cases": [case], "scenarios": []}}))
    return root


def _prove_generated(tmp_path, root, *, version=None, symbol=SPLINE, kind="external"):
    pytest.importorskip("scipy.interpolate")
    scipy_version = metadata.version("scipy")
    composition = tmp_path / "composition.json"
    composition.write_text(json.dumps({"methods": [{"id": SPLINE_METHOD, "canonicalReference": {
        "kind": kind, "measurement": {"name": symbol, "language": "Python", "symbol": symbol,
                                      "version": version or scipy_version}}}]}))
    lock = tmp_path / "reference.lock"
    lock.write_text(f"numpy=={NUMPY}\nscipy=={scipy_version}\n")
    out = tmp_path / "proofs"
    summary, entries = prove(root, composition, out, sys.executable, lock=lock, methods=[SPLINE_METHOD])
    return out, summary, entries


def test_the_spline_claim_names_scipy_as_the_package_that_owns_the_callable(tmp_path):
    claim = worker.CLAIMS[SPLINE]
    assert claim["dists"] == ("scipy", "numpy") and claim["version"] == "{scipy}" and claim["trace"] == (SPLINE,)
    assert claim["labels"] == (HARNESS_LABEL,)
    root = _generated_preview(tmp_path)
    out, summary, entries = _prove_generated(tmp_path, root)

    assert summary == {SPLINE_METHOD: {"eligible": 1}}
    (entry,) = entries.values()
    assert entry["status"] == "reproduced" and entry["maxAbs"] == 0.0 and entry["node"] == "augmenter"
    assert entry["calls"] == {SPLINE: len(FIT)} and entry["seed"] == SEED and entry["referenceSymbol"] == SPLINE
    identity = verify_receipt(root, SPLINE_METHOD, _attach(root, out, method=SPLINE_METHOD))
    scipy_version = metadata.version("scipy")
    assert (identity["name"], identity["language"], identity["symbol"], identity["version"]) == (
        SPLINE, "Python", SPLINE, scipy_version)
    # The identity is the owner's callable at its measured version: no composite package, no NumPy version.
    assert "NumPy" not in identity["name"] and "/" not in identity["version"]


def test_a_spline_archive_without_the_attestation_keeps_its_label_and_only_a_recorded_live_call_makes_it_canonical(tmp_path):
    """The two sealed reference archives of the earlier stage held exactly this: the same bits, no attestation."""
    archived = {"name": "NumPy and SciPy", "symbol": SPLINE, "version": f"{NUMPY} / 1.11.4", "language": "Python"}
    plain = _generated_preview(tmp_path / "plain")
    plain_out, *_ = _prove_generated(tmp_path / "plain", plain)
    plain_case = _attach(plain, plain_out, method=SPLINE_METHOD)
    runtime = {**RUNTIME, "seed": SEED}
    identity = verify_receipt(plain, SPLINE_METHOD, plain_case)
    published = expose_proven_reference(dict(archived), plain, SPLINE_METHOD, plain_case, runtime)

    assert identity["proof"]["maxAbs"] == 0.0 and identity["attested"] is False
    assert "attests no callable or package execution" in identity["attestationRefusal"]
    assert published["name"] == "NumPy and SciPy" and published["identityWitness"]["executedByArchive"] is False
    assert proven_cases(plain_out, plain, SPLINE_METHOD, attested_only=True) == {}

    live = attested_spline_runtime()
    root = _generated_preview(tmp_path / "live", runtime=live)
    out, *_ = _prove_generated(tmp_path / "live", root)
    case = _attach(root, out, method=SPLINE_METHOD)
    identity = verify_receipt(root, SPLINE_METHOD, case)
    published = expose_proven_reference(dict(archived), root, SPLINE_METHOD, case, live)

    assert identity["attested"] is True and identity["attestationRefusal"] is None
    assert (published["name"], published["symbol"], published["version"]) == (SPLINE, SPLINE, metadata.version("scipy"))
    assert "NumPy and SciPy" not in json.dumps(published) and "identityWitness" not in published
    assert f"executed by the archived run ({SPLINE} ×{len(FIT)})" in published["note"]
    assert set(proven_cases(out, root, SPLINE_METHOD, attested_only=True)) == {"case"}


@pytest.mark.parametrize(("name", "runtime", "reason"), [
    ("the live call was recorded for another callable", attested_spline_runtime(calls={"scipy.interpolate.CubicSpline": 6}),
     "not the proof's"),
    ("the spline was declared but never called", attested_spline_runtime(calls={SPLINE: 0}), "not the proof's"),
    ("run at another SciPy than the witness", attested_spline_runtime(packages={
        "scipy": {"version": "0.0.1", "module": "scipy", "file_sha256": "1" * 64, "record_verified": True},
        "numpy": {"version": NUMPY, "module": "numpy", "file_sha256": "1" * 64, "record_verified": True}}),
     "the archived run executed scipy 0.0.1"),
    ("NumPy not verified against its install record", attested_spline_runtime(packages={
        "scipy": {"version": metadata.version("scipy"), "module": "scipy", "file_sha256": "1" * 64, "record_verified": True},
        "numpy": {"version": NUMPY, "module": "numpy", "file_sha256": "1" * 64, "record_verified": False}}),
     "did not record numpy verified"),
])
def test_a_spline_attestation_must_name_the_same_callable_and_package_versions(tmp_path, name, runtime, reason):
    runtime = {**runtime, "seed": SEED}
    root = _generated_preview(tmp_path, runtime=runtime)
    out, *_ = _prove_generated(tmp_path, root)
    case = _attach(root, out, method=SPLINE_METHOD)
    identity = verify_receipt(root, SPLINE_METHOD, case)
    assert identity["proof"]["maxAbs"] == 0.0 and identity["attested"] is False, name
    assert reason in identity["attestationRefusal"], (name, identity["attestationRefusal"])
    assert proven_cases(out, root, SPLINE_METHOD, attested_only=True) == {}, name


@pytest.mark.parametrize(("seal", "reason"), [
    ({"control": {"count": 1, "selection": "all", "variation_scope": "sample"}}, "sample control"),
    ({"origins": [1, 0, 2, 3, 4, 5]}, "do not follow the calibration rows"),
    ({"targets": [t + 1 for t in TARGETS]}, "do not follow the calibration rows"),
    ({"run_seed": 7}, "seed is not the seed the run recorded"),
    ({"params": {"seed": float(SEED)}}, "seed is not the seed the run recorded"),
    ({"partition": "calibration"}, "not one generated calibration row"),
])
def test_a_batch_that_is_not_the_one_to_one_image_of_the_calibration_rows_is_refused_before_execution(
        tmp_path, seal, reason):
    root = _generated_preview(tmp_path, **seal)
    _, summary, entries = _prove_generated(tmp_path, root)
    (entry,) = entries.values()
    assert summary == {SPLINE_METHOD: {"provenance_refused": 1}} and not entry["eligible"]
    assert reason in entry["reason"] and "calls" not in entry


@pytest.mark.parametrize(("seal", "status"), [
    ({"symbol": "scipy.interpolate.CubicSpline"}, "label_not_claimed"),
    ({"label": "scipy_reference.SplineXPerturbations"}, "label_not_claimed"),
    ({"params": {"seed": SEED, "extra": 1}}, "parameter_mapping_refused"),
])
def test_another_declared_callable_label_or_option_set_is_reported_not_adapted(tmp_path, seal, status):
    root = _generated_preview(tmp_path, **seal)
    _, summary, entries = _prove_generated(tmp_path, root)
    (entry,) = entries.values()
    assert summary == {SPLINE_METHOD: {status: 1}} and not entry["eligible"] and entry["reason"]


def test_an_output_that_the_spline_does_not_compute_is_a_reported_mismatch(tmp_path):
    root = _generated_preview(tmp_path, values=_spline_rows(FIT) + 1e-3)
    _, summary, entries = _prove_generated(tmp_path, root)
    (entry,) = entries.values()
    assert summary == {SPLINE_METHOD: {"differs": 1}} and not entry["eligible"] and entry["differing"] > 0


def test_a_scipy_version_other_than_the_canonical_one_is_not_proven(tmp_path):
    root = _generated_preview(tmp_path)
    _, summary, entries = _prove_generated(tmp_path, root, version="1.11.4-not-installed")
    (entry,) = entries.values()
    assert summary == {SPLINE_METHOD: {"reproduced": 1}} and not entry["eligible"]
    assert "is not the canonical reference" in entry["reason"]


@pytest.mark.parametrize("tamper", ["seed", "symbol", "node", "archive-seed", "archive-control"])
def test_a_generated_batch_receipt_is_refused_when_the_archive_or_its_bindings_change(tmp_path, tamper):
    root = _generated_preview(tmp_path)
    out, *_ = _prove_generated(tmp_path, root)
    edits = {
        "seed": lambda entry: entry.update(seed=8),
        "symbol": lambda entry: entry.update(referenceSymbol="scipy.interpolate.CubicSpline"),
        "node": lambda entry: entry.update(node="transform"),
    }
    case = _attach(root, out, edit=edits.get(tamper), method=SPLINE_METHOD)
    if tamper == "archive-seed":
        _seal_generated(root / case["reference"], run_seed=9)
    if tamper == "archive-control":
        _seal_generated(root / case["reference"], control={"count": 2, "selection": "all", "variation_scope": "batch"})
    with pytest.raises(ProofError):
        verify_receipt(root, SPLINE_METHOD, case)


def test_a_proven_generated_batch_becomes_the_canonical_cpp_operand_and_an_unproven_one_does_not():

    from benchmarks.cross_binding.run_cpp_pipeline_reference import (
        _select,
        _with_proven_operand,
    )

    case = {"id": "c", "kind": "spectra", "language": "Python", "partition": "generated_calibration", "tolerance": 5e-7,
            "comparison": {"metric": "Max absolute spectral difference", "status": "pass"}}
    scenario = {"id": "c", "reference": {}}
    assert not _select(case, _with_proven_operand(scenario, None), False, "spectra")
    assert _select(case, _with_proven_operand(scenario, {"symbol": SPLINE}), False, "spectra")


def test_the_worker_records_the_warnings_a_callable_raised_with_their_counts_instead_of_hiding_them(monkeypatch):
    def noisy(fit, evaluate, params):
        for _ in range(2):
            warnings.warn("approximation returned, tolerance not met", UserWarning, stacklevel=1)
        return evaluate

    monkeypatch.setitem(worker.CLAIMS, "test.noisy", {**worker.CLAIMS["numpy.diff"], "trace": (), "dists": ("numpy",),
                                                       "call": noisy})
    result = worker.run([{"id": "x", "claim": "test.noisy", "params": {}, "fit": [[1.0]], "evaluate": [[2.0]],
                          "dtype": "float32", "expected": [[2.0]]}])["results"]["x"]
    assert result["status"] == "reproduced" and result["warnings"] == {
        "UserWarning: approximation returned, tolerance not met": 2}


def test_the_spline_reference_packages_of_the_harness_are_the_pinned_generator_lock():
    spectral = pytest.importorskip("benchmarks.cross_binding.spectral_live_evidence")
    lock = read_lock(Path(__file__).resolve().parents[3] / "parity/python_generator/requirements-lock.txt")
    assert {name: lock[name] for name in spectral.SPLINE_REFERENCE_PACKAGES} == spectral.SPLINE_REFERENCE_PACKAGES
