"""Whole-method claims of the reference identity proof: R prospectr, same-callable Python claims and receipt attachment."""

import hashlib
import json
import os
import shutil
import subprocess
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import reference_identity_worker as worker
from benchmarks.cross_binding.reference_identity_proof import (
    PROOF_NAME,
    ProofError,
    attach_receipts,
    constant_rows,
    proven_cases,
    verify_receipt,
)
from benchmarks.cross_binding.tests import test_reference_identity_proof as base
from benchmarks.cross_binding.wrapped_reference import expose_proven_reference

SNV = "preprocessing.scatter.snv"
MSC = "preprocessing.scatter.msc"
SNV_PARAMS = {"with_mean": True, "with_std": True, "ddof": 1}
RNG = np.random.default_rng(20261206)


def _prospectr_version():
    rscript = shutil.which("Rscript")
    if rscript is None:
        return None
    done = subprocess.run([rscript, "--vanilla", "-e", 'cat(as.character(packageVersion("prospectr")))'],
                          capture_output=True, text=True, timeout=60, check=False)
    return done.stdout.strip() if done.returncode == 0 else None


PROSPECTR = _prospectr_version()
needs_prospectr = pytest.mark.skipif(PROSPECTR is None, reason="needs Rscript with prospectr")


def _float32(values):
    return np.asarray(values, dtype=np.float32).astype(np.float64)


FIT = _float32(1 + 0.2 * RNG.normal(size=(8, 14)))
EVALUATE = _float32(1 + 0.3 * RNG.laplace(size=(5, 14)))
WITH_CONSTANT_ROW = np.vstack((np.full(14, 2.0), EVALUATE))


def _harness_snv(x):
    """The SDK reference's convention: the row mean and sample standard deviation, an identity scale for constant rows."""
    scale = x.std(axis=1, ddof=1, keepdims=True)
    return ((x - x.mean(axis=1, keepdims=True)) / np.where(scale == 0, 1, scale)).astype(np.float32)


def _harness_msc(fit, x):
    reference = fit.mean(axis=0)
    offset, slope = np.linalg.lstsq(np.column_stack((np.ones(reference.size), reference)), x.T, rcond=None)[0]
    return ((x - offset[:, None]) / slope[:, None]).astype(np.float32)


def _prove_r(tmp_path, root, method, symbol):
    return base._prove(tmp_path, root, method=method, symbol=symbol, version=PROSPECTR, language="R")


@needs_prospectr
def test_prospectr_snv_reproduces_every_row_it_defines_and_the_constant_row_stays_visible(tmp_path):
    root = base._preview(tmp_path, method=SNV, label="numpy.mean+numpy.std", params=SNV_PARAMS, evaluate=WITH_CONSTANT_ROW,
                         fit=FIT, values=_harness_snv(WITH_CONSTANT_ROW))
    out, summary, entries = _prove_r(tmp_path, root, SNV, "prospectr::standardNormalVariate")

    assert summary == {SNV: {"eligible": 1, "eligible_defined_rows": 1}}
    (entry,) = entries.values()
    assert entry["status"] == "reproduced_defined_rows" and entry["maxAbs"] == 0.0 and entry["differing"] == 0
    assert entry["excluded"] == {"rule": "constant_rows", "rows": [0], "of": 6, "callable": "NaN", "sealed": 0.0}
    environment = json.loads((out / SNV / PROOF_NAME).read_bytes())["environment"]
    assert environment["prospectr"]["version"] == PROSPECTR and environment["prospectr"]["file_sha256"]
    assert environment["R"]["version"]

    case = base._attach(root, out, method=SNV)
    identity = verify_receipt(root, SNV, case)
    assert (identity["language"], identity["symbol"], identity["version"]) == (
        "R", "prospectr::standardNormalVariate", PROSPECTR)
    row = expose_proven_reference({"name": "NumPy"}, root, SNV, case, base.RUNTIME)
    assert "on every row it defines" in row["note"] and "row 0" in row["note"] and "NaN (0/0)" in row["note"]
    assert "1 of 6 evaluation rows" in row["note"]


@needs_prospectr
def test_prospectr_snv_without_a_constant_row_is_an_exact_reproduction_without_exclusions(tmp_path):
    root = base._preview(tmp_path, method=SNV, label="numpy.mean+numpy.std", params=SNV_PARAMS, evaluate=EVALUATE,
                         fit=FIT, values=_harness_snv(EVALUATE))
    _, summary, entries = _prove_r(tmp_path, root, SNV, "prospectr::standardNormalVariate")

    assert summary == {SNV: {"eligible": 1}}
    assert next(iter(entries.values()))["status"] == "reproduced" and not next(iter(entries.values()))["excluded"]


@needs_prospectr
@pytest.mark.parametrize("tamper", ["sealed_value", "defined_row"])
def test_a_difference_on_a_row_the_callable_defines_or_a_changed_convention_is_a_mismatch_not_an_exclusion(tmp_path, tamper):
    values = _harness_snv(WITH_CONSTANT_ROW)
    if tamper == "sealed_value":
        values[0, :] = 1.0                      # the archive does not hold the declared value on the undefined row
    else:
        values[3, 4] += np.float32(1e-3)        # a row prospectr defines is off
    root = base._preview(tmp_path, method=SNV, label="numpy.mean+numpy.std", params=SNV_PARAMS, evaluate=WITH_CONSTANT_ROW,
                         fit=FIT, values=values)
    _, summary, entries = _prove_r(tmp_path, root, SNV, "prospectr::standardNormalVariate")
    (entry,) = entries.values()
    assert not entry["eligible"] and entry["status"] == "differs" and summary == {SNV: {"differs": 1}}


@needs_prospectr
@pytest.mark.parametrize("params", [{"with_mean": True, "with_std": True, "ddof": 0},
                                    {"with_mean": False, "with_std": True, "ddof": 1},
                                    {"with_mean": True, "with_std": False, "ddof": 0}])
def test_option_sets_prospectr_cannot_express_are_refused_not_adapted(tmp_path, params):
    root = base._preview(tmp_path, method=SNV, label="numpy.mean+numpy.std", params=params, evaluate=EVALUATE, fit=FIT,
                         values=_harness_snv(EVALUATE))
    _, summary, entries = _prove_r(tmp_path, root, SNV, "prospectr::standardNormalVariate")
    (entry,) = entries.values()
    assert summary == {SNV: {"parameter_mapping_refused": 1}} and not entry["eligible"]
    assert "no ddof 0, centre-only or scale-only form" in entry["reason"]


@needs_prospectr
def test_a_receipt_is_refused_when_its_excluded_rows_are_not_the_archives_constant_rows(tmp_path):
    root = base._preview(tmp_path, method=SNV, label="numpy.mean+numpy.std", params=SNV_PARAMS, evaluate=WITH_CONSTANT_ROW,
                         fit=FIT, values=_harness_snv(WITH_CONSTANT_ROW))
    out, *_ = _prove_r(tmp_path, root, SNV, "prospectr::standardNormalVariate")
    edits = {"rows": lambda entry: entry["excluded"].update(rows=[1]),
             "count": lambda entry: entry["excluded"].update(of=7),
             "rule": lambda entry: entry["excluded"].update(rule="anything"),
             "dropped": lambda entry: entry.update(excluded=None)}
    for name, edit in edits.items():
        with pytest.raises(ProofError, match="excluded"):
            verify_receipt(root, SNV, base._attach(root, out, edit=edit, method=SNV))
        assert name


@needs_prospectr
def test_prospectr_msc_regressed_on_the_calibration_mean_reproduces_the_sealed_output_exactly(tmp_path):
    root = base._preview(tmp_path, method=MSC, label="scipy.linalg.lstsq (gelsd, MSC)", params={}, evaluate=EVALUATE,
                         fit=FIT, values=_harness_msc(FIT, EVALUATE))
    out, summary, entries = _prove_r(tmp_path, root, MSC, "prospectr::msc")
    assert summary == {MSC: {"eligible": 1}}
    assert next(iter(entries.values()))["maxAbs"] == 0.0
    assert verify_receipt(root, MSC, base._attach(root, out, method=MSC))["symbol"] == "prospectr::msc"

    other = base._preview(tmp_path / "other", method=MSC, label="scipy.linalg.lstsq (gelsd, MSC)", params={},
                          evaluate=EVALUATE, fit=FIT, values=_harness_msc(FIT, EVALUATE) * np.float32(1.001))
    _, summary, _ = _prove_r(tmp_path / "other", other, MSC, "prospectr::msc")
    assert summary == {MSC: {"differs": 1}}
    refused = base._preview(tmp_path / "refused", method=MSC, label="scipy.linalg.lstsq (gelsd, MSC)",
                            params={"reference": "median"}, evaluate=EVALUATE, fit=FIT, values=_harness_msc(FIT, EVALUATE))
    _, summary, _ = _prove_r(tmp_path / "refused", refused, MSC, "prospectr::msc")
    assert summary == {MSC: {"parameter_mapping_refused": 1}}


def test_constant_rows_are_the_same_rows_for_the_proof_and_the_worker():
    matrix = np.vstack((np.full(5, 2.0), RNG.normal(size=(2, 5)), np.zeros(5), np.full(5, np.float32(0.1))))
    assert constant_rows(matrix.tolist()) == np.flatnonzero(worker._constant_rows(None, matrix, {})).tolist() == [0, 3, 4]


GRADIENT = ("preprocessing.derivatives.second_derivative", "numpy.gradient", "numpy.gradient",
            {"order": 2, "delta": 0.5, "edge_order": 2})
PYTHON_CLAIMS = {
    "gradient": GRADIENT,
    "savgol": ("preprocessing.derivatives.savitzky_golay", "scipy.signal.savgol_filter", "scipy.signal.savgol_filter",
               {"window_length": 5, "polyorder": 2, "deriv": 1, "delta": 1.3, "mode": "nearest", "cval": -0.25}),
    "gaussian": ("preprocessing.smoothing.gaussian", "scipy.ndimage.gaussian_filter1d", "scipy.ndimage.gaussian_filter1d",
                 {"sigma": 1.3, "order": 1, "mode": "nearest", "cval": -0.5, "truncate": 2.5}),
    "normalize": ("preprocessing.scaling.row_l2_normalize", "sklearn.preprocessing.normalize",
                  "sklearn.preprocessing.Normalizer", {"norm": "l2"}),
}


def _same_callable_output(name, evaluate, params):
    if name == "gradient":
        import numpy
        result = evaluate
        for _ in range(params["order"]):
            result = numpy.gradient(result, params["delta"], axis=1, edge_order=params["edge_order"])
        return result
    if name == "savgol":
        from scipy.signal import savgol_filter
        return savgol_filter(evaluate, axis=1, **params)
    if name == "gaussian":
        from scipy.ndimage import gaussian_filter1d
        return gaussian_filter1d(evaluate, axis=1, **params)
    from sklearn.preprocessing import normalize
    return normalize(evaluate, norm=params["norm"])


@pytest.mark.parametrize("name", sorted(PYTHON_CLAIMS))
def test_the_same_named_callable_at_the_pinned_version_proves_a_sealed_reference_that_ran_an_older_one(tmp_path, name):
    method, symbol, label, params = PYTHON_CLAIMS[name]
    pytest.importorskip({"gradient": "numpy", "savgol": "scipy", "gaussian": "scipy", "normalize": "sklearn"}[name])
    values = _same_callable_output(name, EVALUATE, params).astype(np.float32)
    dists = {"gradient": ("numpy",), "savgol": ("scipy", "numpy"), "gaussian": ("scipy", "numpy"),
             "normalize": ("scikit-learn", "numpy")}[name]
    pins = tuple((dist, metadata.version(dist)) for dist in dists if dist != "numpy")
    version = metadata.version(dists[0])
    if name == "normalize":
        version = f"scikit-learn {version}"
    root = base._preview(tmp_path, method=method, label=label, params=params, evaluate=EVALUATE, fit=FIT, values=values)
    _, summary, entries = base._prove(tmp_path, root, method=method, symbol=symbol, version=version,
                                      lock=base._lock(tmp_path, extra=pins))
    (entry,) = entries.values()
    assert summary == {method: {"eligible": 1}} and entry["maxAbs"] == 0.0, entry.get("reason")
    assert entry["identity"]["version"] == version
    # the second derivative is the gradient of the gradient: two calls of the same callable
    assert entry["calls"] == {symbol: 2 if name == "gradient" else 1}
    # the archived SDK ran an older package; the archive's own label and runtime are what the proof had to look through
    assert entry["sdkRuntime"]["numpy"] == "2.4.6"


@pytest.mark.parametrize("name", sorted(PYTHON_CLAIMS))
def test_options_the_same_callable_does_not_take_are_refused(tmp_path, name):
    method, symbol, label, params = PYTHON_CLAIMS[name]
    pytest.importorskip({"gradient": "numpy", "savgol": "scipy", "gaussian": "scipy", "normalize": "sklearn"}[name])
    root = base._preview(tmp_path, method=method, label=label, params={**params, "unexpected": 1}, evaluate=EVALUATE,
                         fit=FIT, values=_same_callable_output(name, EVALUATE, params).astype(np.float32))
    _, summary, _ = base._prove(tmp_path, root, method=method, symbol=symbol, version="1",
                                lock=base._lock(tmp_path, extra=(("scipy", metadata.version("scipy")),
                                                                 ("scikit-learn", metadata.version("scikit-learn")))))
    assert summary == {method: {"parameter_mapping_refused": 1}}


def _index_with_native_rows(root, method, *, native_row):
    index = json.loads((root / "index.json").read_bytes())
    if native_row:
        index[method]["cases"][0]["cppNative"] = {"archive": f"{method}/case/native-cpp/x.n4a"}
    (root / "index.json").write_text(json.dumps(index))


def test_a_receipt_is_attached_to_an_existing_cpp_row_only_after_it_verifies_and_never_twice(tmp_path):
    root = base._preview(tmp_path)
    out, *_ = base._prove(tmp_path, root)
    _index_with_native_rows(root, base.METHOD, native_row=True)
    result = tmp_path / "attached"

    attached = attach_receipts(root, out, result)

    assert attached == {base.METHOD: ["case"]}
    case = json.loads((result / "index.json").read_bytes())[base.METHOD]["cases"][0]
    assert verify_receipt(result, base.METHOD, case)["symbol"] == "numpy.diff"
    assert (result / base.METHOD / PROOF_NAME).read_bytes() == (out / base.METHOD / PROOF_NAME).read_bytes()
    # archives are hardlinks of the source, never copies that could diverge
    archive = "case/python-reference.n4a"
    assert (result / base.METHOD / archive).stat().st_ino == (root / base.METHOD / archive).stat().st_ino
    assert "referenceIdentity" not in json.loads((root / "index.json").read_bytes())[base.METHOD]["cases"][0]
    with pytest.raises(ProofError, match="exists"):
        attach_receipts(root, out, result)
    assert attach_receipts(result, out, tmp_path / "twice") == {}


def test_no_receipt_is_attached_to_a_case_without_a_cpp_row_or_whose_archive_changed(tmp_path):
    root = base._preview(tmp_path)
    out, *_ = base._prove(tmp_path, root)
    assert attach_receipts(root, out, tmp_path / "no-row") == {}
    _index_with_native_rows(root, base.METHOD, native_row=True)
    base._seal(root / base.METHOD / "case" / "python-reference.n4a", evaluate=base.EVALUATE + 1.0)
    with pytest.raises(ProofError):
        attach_receipts(root, out, tmp_path / "stale")
    assert not (tmp_path / "stale").exists()


# --- the archive's own SDK execution receipt decides what the archive ran -------------------------------------------

SAVGOL = PYTHON_CLAIMS["savgol"]


def _scipy_package(version):
    return {"version": version, "module": "scipy", "file_sha256": "3" * 64, "record_verified": True}


def _savgol_runtime(scipy_version, numpy_version=None, **overrides):
    numpy_version = numpy_version or base.NUMPY
    packages = {"scipy": _scipy_package(scipy_version),
                "numpy": {"version": numpy_version, "module": "numpy", "file_sha256": "1" * 64, "record_verified": True}}
    return base.attested_runtime(callables={"scipy.signal.savgol_filter": 1}, packages=packages, scipy=scipy_version,
                                 numpy=numpy_version, **overrides)


def _savgol(tmp_path, runtime):
    pytest.importorskip("scipy")
    method, symbol, label, params = SAVGOL
    values = _same_callable_output("savgol", EVALUATE, params).astype(np.float32)
    installed = metadata.version("scipy")
    root = base._preview(tmp_path, method=method, label=label, params=params, evaluate=EVALUATE, fit=FIT, values=values,
                         runtime=runtime)
    out, summary, _ = base._prove(tmp_path, root, method=method, symbol=symbol, version=installed,
                                  lock=base._lock(tmp_path, extra=(("scipy", installed),)))
    assert summary == {method: {"eligible": 1}}
    return root, out, method, installed


def test_a_scipy_callable_the_archived_run_attests_at_the_witness_version_is_the_canonical_reference(tmp_path):
    installed = metadata.version("scipy")
    runtime = _savgol_runtime(installed)
    root, out, method, _ = _savgol(tmp_path, runtime)
    case = base._attach(root, out, method=method)

    identity = verify_receipt(root, method, case)
    row = expose_proven_reference({"name": "SciPy", "symbol": "scipy.signal.savgol_filter", "version": "1.17.1"},
                                  root, method, case, runtime)

    assert identity["attested"] is True and identity["proof"]["calls"] == {"scipy.signal.savgol_filter": 1}
    assert (row["language"], row["symbol"], row["version"]) == ("Python", "scipy.signal.savgol_filter", installed)
    assert "executed by the archived run (scipy.signal.savgol_filter ×1)" in row["note"]


@pytest.mark.parametrize("package", ["scipy", "numpy"])
def test_a_package_version_change_between_the_archived_run_and_the_witness_is_refused(tmp_path, package):
    """The same callable at another version is not the same reference, whatever the equal output suggests."""
    installed = {"scipy": metadata.version("scipy"), "numpy": base.NUMPY}
    other = {"scipy": "1.17.1" if installed["scipy"] != "1.17.1" else "1.18.1",
             "numpy": "2.4.6" if installed["numpy"] != "2.4.6" else "2.5.5"}
    archived = {**installed, package: other[package]}
    runtime = _savgol_runtime(archived["scipy"], archived["numpy"])
    root, out, method, _ = _savgol(tmp_path, runtime)

    identity = verify_receipt(root, method, base._attach(root, out, method=method))

    assert identity["proof"]["maxAbs"] == 0.0 and identity["attested"] is False       # the witness is unchanged and exact
    assert identity["attestationRefusal"] == (f"the archived run executed {package} {other[package]}; the standalone "
                                              f"witness ran {package} {installed[package]}")
    row = expose_proven_reference({"name": "SciPy", "symbol": "scipy.signal.savgol_filter", "version": "1.17.1"},
                                  root, method, base._attach(root, out, method=method), runtime)
    assert row["version"] == "1.17.1" and row["identityWitness"]["version"] == installed["scipy"]


@needs_prospectr
def test_a_direct_r_proof_bound_to_a_python_sdk_archive_is_a_witness_even_when_the_archive_attests_python_calls(tmp_path):
    """prospectr::msc ran in Rscript on the archived bits. The archive is the Python SDK's lstsq MSC; it never ran R."""
    runtime = base.attested_runtime(callables={"scipy.linalg.lstsq": 1}, packages={"scipy": _scipy_package("1.17.1")})
    root = base._preview(tmp_path, method=MSC, label="scipy.linalg.lstsq (gelsd, MSC)", params={}, evaluate=EVALUATE,
                         fit=FIT, values=_harness_msc(FIT, EVALUATE), runtime=runtime)
    out, summary, _ = _prove_r(tmp_path, root, MSC, "prospectr::msc")
    assert summary == {MSC: {"eligible": 1}}                          # the standalone witness is exact
    case = base._attach(root, out, method=MSC)

    identity = verify_receipt(root, MSC, case)
    row = expose_proven_reference({"name": "SciPy", "language": "Python", "symbol": "scipy.linalg.lstsq",
                                   "version": "1.17.1"}, root, MSC, case, runtime)

    assert (identity["language"], identity["symbol"], identity["proof"]["maxAbs"]) == ("R", "prospectr::msc", 0.0)
    assert identity["attested"] is False and "in a separate process" in identity["attestationRefusal"]
    assert "executed in the Python SDK and never called it" in identity["attestationRefusal"]
    assert (row["language"], row["symbol"], row["version"]) == ("Python", "scipy.linalg.lstsq", "1.17.1")
    assert row["identityWitness"]["language"] == "R" and row["identityWitness"]["executedByArchive"] is False
    assert "Standalone witness, not executed by the archived run" in row["note"] and "prospectr::msc" in row["note"]
    assert proven_cases(out, root, MSC, attested_only=True) == {}


# --- the existing reports, as archived --------------------------------------------------------------------------------

LANE = Path(os.environ.get("N4M_SPECTRAL_REAL_LANE", "/mnt/d/workspace/n4m-candidate-e1168a37.IRcSCz"))
REAL_PREVIEW = LANE / "spectral-reference-identities/preview-all"
REAL_PROOFS = {  # report -> eligible proofs it published
    "spectral-reference-mainstream": 51,   # prospectr SNV/MSC (6) and same-callable SciPy/NumPy/scikit-learn (45)
    "spectral-reference-identities": 54,   # third-party identities by fresh execution (R mdatools, Astropy, PyWavelets, ...)
}


@pytest.mark.skipif(not REAL_PREVIEW.is_dir(), reason="the real preview of the identity reports is not mounted")
@pytest.mark.parametrize("report", sorted(REAL_PROOFS))
def test_no_archived_sdk_reference_of_the_51_and_54_proofs_attests_the_callable_its_witness_ran(report):
    """The reports stay valid as standalone witnesses; none of their archives recorded the execution of the callable."""
    index = json.loads((REAL_PREVIEW / "index.json").read_bytes())
    witnesses, attested = 0, []
    for document in sorted((LANE / report / "proofs").glob("*/reference-identity.json")):
        method = document.parent.name
        proof = json.loads(document.read_bytes())
        cases = {case["id"]: case for case in index[method]["cases"]}
        for case_id, entry in proof["cases"].items():
            if not entry.get("eligible"):
                continue
            identity = verify_receipt(REAL_PREVIEW, method, cases[case_id], proof_path=document,
                                      proof_sha256=hashlib.sha256(document.read_bytes()).hexdigest())
            witnesses += 1
            assert identity["proof"]["maxAbs"] == 0.0
            if identity["attested"]:
                attested.append((method, case_id))
            else:
                assert identity["attestationRefusal"]
    assert witnesses == REAL_PROOFS[report] and attested == []
