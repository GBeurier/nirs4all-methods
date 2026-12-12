# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Execute declared third-party calls in the pinned interpreter. Standalone: run as ``python -I``.

Each claim specifies third-party calls on the archived input bits, a parameter mapping from the archived recipe
and any preparation or output assembly that the named comparison requires. The worker
never reads an archive output to produce a value: it returns what the callable computes, the versions and files of
the packages that computed it and the call counts of the traced callables. The orchestrator compares that with the
sealed reference output. A claim that does not hold on the data is reported as differing, never adjusted.
"""

import base64
import hashlib
import importlib
import json
import platform
import re
import sys
import warnings
from contextlib import ExitStack, contextmanager
from importlib import metadata
from pathlib import Path

import numpy as np

WORKER_SCHEMA = "nirs4all-methods.reference-identity-worker.v1"


class ClaimRefused(ValueError):
    """The recorded options are outside what the claim maps."""


def _require(condition, message):
    if not condition:
        raise ClaimRefused(message)


# --- claims ------------------------------------------------------------------------------------------------------
# id (the canonical symbol the claim can stand for) -> labels of the sealed SDK reference it can attest,
# the distributions whose versions form the identity, the callables traced for call counts, and the call.

def _numpy_diff(fit, evaluate, p):
    import numpy

    _require(set(p) == {"order", "delta"} and p["delta"] > 0, "unexpected finite-difference options")
    return numpy.diff(evaluate, n=p["order"], axis=1) / p["delta"] ** p["order"]


def _numpy_digitize(fit, evaluate, p):
    import numpy

    _require(set(p) == {"edges"}, "unexpected digitize options")
    return numpy.digitize(evaluate, p["edges"], right=False).astype(np.float64)


def _numpy_gradient(fit, evaluate, p):
    import numpy

    _require(set(p) == {"order", "delta", "edge_order"} and p["order"] in (1, 2) and p["delta"] > 0
             and p["edge_order"] in (1, 2), "unexpected gradient options")
    result = evaluate
    # The second derivative is the gradient of the gradient: the archived order is the number of calls.
    for _ in range(p["order"]):
        result = numpy.gradient(result, p["delta"], axis=1, edge_order=p["edge_order"])
    return result


def _scipy_savgol(fit, evaluate, p):
    from scipy.signal import savgol_filter

    _require(set(p) == {"window_length", "polyorder", "deriv", "delta", "mode", "cval"}, "unexpected Savitzky-Golay options")
    return savgol_filter(evaluate, axis=1, **p)


def _scipy_gaussian(fit, evaluate, p):
    from scipy.ndimage import gaussian_filter1d

    _require(set(p) == {"sigma", "order", "mode", "cval", "truncate"}, "unexpected Gaussian filter options")
    return gaussian_filter1d(evaluate, axis=1, **p)


def _sklearn_normalize(fit, evaluate, p):
    from sklearn.preprocessing import normalize

    if p == {"axis": 0}:
        _, scales = normalize(fit, axis=0, return_norm=True)
        return evaluate / scales
    _require(p == {"norm": "l2"}, "unexpected normalization options")
    return normalize(evaluate, norm=p["norm"], axis=1)


def _pywt_dwt(fit, evaluate, p):
    import numpy
    import pywt

    _require(set(p) == {"family", "mode"}, "unexpected wavelet options")
    return numpy.concatenate(pywt.dwt(evaluate, p["family"], p["mode"], axis=1), axis=1)


def wavelet_denoise(evaluate, *, family, mode, level, axis):
    """Apply the reference denoising policy with the pinned PyWavelets callables."""
    import pywt

    width = evaluate.shape[axis]
    effective_level = min(level, pywt.dwt_max_level(width, family))
    if effective_level == 0:
        return evaluate.copy()
    coefficients = pywt.wavedec(evaluate, family, mode, level=effective_level, axis=axis)
    sigma = np.median(np.abs(coefficients[-1]), axis=axis, keepdims=True) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(width))
    filtered = [pywt.threshold(band, threshold, mode="soft") for band in coefficients[1:]]
    return pywt.waverec([coefficients[0], *filtered], family, mode, axis=axis)[:, :width]


def _pywt_denoise(fit, evaluate, p):
    _require(set(p) == {"family", "mode", "level"}, "unexpected wavelet denoising options")
    return wavelet_denoise(evaluate, axis=1, **p)


def _kbins(fit, evaluate, p):
    import inspect

    from sklearn.preprocessing import KBinsDiscretizer

    unknown = set(p) - set(inspect.signature(KBinsDiscretizer).parameters)
    _require(not unknown, f"options {sorted(unknown)} are not parameters of the pinned KBinsDiscretizer")
    return KBinsDiscretizer(**p).fit(fit).transform(evaluate)


def _min_max_scaler(fit, evaluate, p):
    from sklearn.preprocessing import MinMaxScaler

    _require(set(p) == {"white_reference", "dark_reference", "as_percent"}, "unexpected reflectance options")
    white = np.asarray(p["white_reference"], dtype=np.float64)
    dark = np.asarray(p["dark_reference"], dtype=np.float64) if len(p["dark_reference"]) else np.zeros_like(white)
    # The two reference observations are the calibration of the featurewise affine map onto [0, 1] or [0, 100].
    return MinMaxScaler(feature_range=(0, 100 if p["as_percent"] else 1)).fit(np.stack((dark, white))).transform(evaluate)


def _univariate_spline(fit, evaluate, p):
    """The catalog's smoothing-spline reference applied to each calibration row of the batch.

    Cubic, unit weights, the band index as abscissa and the smoothing budget ``s = 1 / channel count``
    (``SciPy UnivariateSpline`` of the ``seeded_numerical_reference_v1`` profile). The recorded ``seed`` is
    carried by the archive, not by the callable: the smoothing spline draws nothing.
    """
    from scipy.interpolate import UnivariateSpline

    _require(set(p) == {"seed"} and type(p["seed"]) is int, "unexpected smoothing spline options")
    channels = np.arange(fit.shape[1])
    return np.stack([UnivariateSpline(channels, row, k=3, s=1 / len(channels))(channels) for row in fit])


def _astropy_scale(unit_from, unit_to, multiplier):
    def call(fit, evaluate, p):
        import astropy.units as u

        _require(set(p) == {"multiplier"} and p["multiplier"] == multiplier, "multiplier is not the unit ratio")
        return (evaluate * getattr(u, unit_from)).to_value(getattr(u, unit_to))

    return call


ASTROPY_RAW_ABSORBANCE = "astropy.units dimensionless to dex"
ASTROPY_FLOORED_ABSORBANCE = "astropy.units dimensionless to dex (epsilon floor)"


def _astropy_to_dex(fit, evaluate, p):
    import astropy.units as u

    # Historical SDK recipes recorded the Methods epsilon even for the raw stock call.
    _require(set(p) in ({"is_percent"}, {"is_percent", "epsilon"}), "unexpected stock Dex options")
    unit = u.percent if p["is_percent"] else u.dimensionless_unscaled
    return -u.Dex(evaluate * unit).to_value(u.dex(u.dimensionless_unscaled))


def _astropy_to_dex_floored(fit, evaluate, p):
    import astropy.units as u

    _require(set(p) == {"is_percent", "epsilon"} and p["epsilon"] > 0, "expected a positive absorbance epsilon")
    # Epsilon is expressed in fractional units for both input encodings.
    fraction = evaluate / 100.0 if p["is_percent"] else evaluate
    prepared = np.maximum(fraction, p["epsilon"])
    return -u.Dex(prepared * u.dimensionless_unscaled).to_value(u.dex(u.dimensionless_unscaled))


def _astropy_from_dex(fit, evaluate, p):
    import astropy.units as u

    _require(set(p) == {"is_percent"}, "unexpected transmittance options")
    unit = u.percent if p["is_percent"] else u.dimensionless_unscaled
    return u.Dex(-evaluate).to_value(unit)


# The R script is the verified direct script's (spectral_live_evidence._R_KM); a test keeps them identical.
R_KM_SCRIPT = """
x <- as.matrix(read.csv(file("stdin"), header = FALSE))
case <- commandArgs(trailingOnly = TRUE)[1]
km <- function(x) as.numeric(mdatools::prep.ref2km(matrix(x, 1, 1)))
inverse <- function(f) {
    if (f == 0) return(1)
    stats::uniroot(function(r) km(r) - f, c(.Machine$double.xmin ^ 0.5, 1),
                   tol = 1e-16)$root
}
f <- if (case == "forward") km else inverse
y <- matrix(vapply(x, f, 0.0), nrow(x))
cat(getRversion() |> as.character(), packageVersion("mdatools") |> as.character(), "\n")
write.table(y, row.names = FALSE, col.names = FALSE, sep = ",")
"""
R_ATTEST_SCRIPT = (
    'cat(as.character(getRversion()), as.character(packageVersion(commandArgs(TRUE)[1])), '
    'system.file("R", paste0(commandArgs(TRUE)[1], ".rdb"), package = commandArgs(TRUE)[1]), '
    'system.file("libs", paste0(commandArgs(TRUE)[1], ".so"), package = commandArgs(TRUE)[1]), R.home(), "\\n")'
)


def _r_km(mode, matrix):
    import subprocess

    text = "\n".join(",".join(format(value, ".17g") for value in row) for row in matrix)
    result = subprocess.run(["Rscript", "--vanilla", "-e", R_KM_SCRIPT, mode], input=text, check=True, text=True,
                            capture_output=True, timeout=300)
    versions, *values = result.stdout.splitlines()
    r, mdatools = versions.split()
    return np.loadtxt(values, delimiter=",", ndmin=2), {"R": r, "mdatools": mdatools}


def _r_forward(fit, evaluate, p):
    _require(set(p) == {"is_percent", "epsilon"}, "unexpected Kubelka-Munk options")
    values, _ = _r_km("forward", evaluate / (100 if p["is_percent"] else 1))
    return values


def _r_inverse(fit, evaluate, p):
    _require(set(p) == {"is_percent"}, "unexpected inverse Kubelka-Munk options")
    values, _ = _r_km("inverse", evaluate)
    return values * (100 if p["is_percent"] else 1)


def _py(version, labels, dists, trace, call):
    return {"language": "Python", "version": version, "labels": labels, "dists": dists, "trace": trace, "call": call}


# prospectr functions run on raw little-endian binary64 files, so that R reads exactly the archived bits and returns
# exactly the bits it computed. The script is the whole-method call and nothing else.
R_PROSPECTR_SCRIPT = """
a <- commandArgs(trailingOnly = TRUE)
read <- function(path, rows, cols) matrix(readBin(path, "double", rows * cols, size = 8, endian = "little"),
                                          rows, cols, byrow = TRUE)
fit <- read(a[2], as.integer(a[3]), as.integer(a[4]))
evaluate <- read(a[5], as.integer(a[6]), as.integer(a[7]))
y <- switch(a[1],
    standardNormalVariate = prospectr::standardNormalVariate(evaluate),
    msc = prospectr::msc(evaluate, ref_spectrum = colMeans(fit)))
writeBin(as.double(t(y)), a[8], size = 8, endian = "little")
cat(as.character(getRversion()), as.character(packageVersion("prospectr")), "\\n")
"""


def _r_prospectr(function, fit, evaluate):
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as work:
        files = [Path(work, name) for name in ("fit.bin", "evaluate.bin", "y.bin")]
        for path, matrix in zip(files, (fit, evaluate), strict=False):
            path.write_bytes(np.ascontiguousarray(matrix, dtype="<f8").tobytes())
        result = subprocess.run(
            ["Rscript", "--vanilla", "-e", R_PROSPECTR_SCRIPT, function, str(files[0]), *map(str, fit.shape),
             str(files[1]), *map(str, evaluate.shape), str(files[2])],
            check=True, text=True, capture_output=True, timeout=300)
        values = np.frombuffer(files[2].read_bytes(), dtype="<f8").reshape(evaluate.shape).copy()
    return values, result.stdout.split()


def _r_snv(fit, evaluate, p):
    _require(p == {"with_mean": True, "with_std": True, "ddof": 1},
             "prospectr::standardNormalVariate centers and scales each row with the sample standard deviation: "
             "it has no ddof 0, centre-only or scale-only form")
    return _r_prospectr("standardNormalVariate", fit, evaluate)[0]


def _r_msc(fit, evaluate, p):
    _require(p == {}, "prospectr::msc is called with the calibration mean as its reference spectrum and no option")
    return _r_prospectr("msc", fit, evaluate)[0]


def _constant_rows(fit, evaluate, p):
    """Rows without spread: 0 / 0 for a function that divides by the row standard deviation."""
    return (evaluate == evaluate[:, :1]).all(axis=1)


def calibration_column_norms(fit):
    norms = np.linalg.norm(fit, axis=0)
    return np.where(norms > 0, norms, 1.0)


def _column_l2(fit, evaluate, params):
    _require(not params, "column L2 scaling takes no reference parameters")
    return evaluate / calibration_column_norms(fit)


def _r(version, labels, call, package="mdatools", **extra):
    return {"language": "R", "version": version, "labels": labels, "dists": ("R", package), "trace": (), "call": call,
            **extra}


# Claim id = the canonical symbol the claim can stand for. ``version`` formats the identity from the measured
# distributions, as the verified direct scripts publish it.
CLAIMS = {
    "numpy.diff": _py("{numpy}", ("numpy.diff",), ("numpy",), ("numpy.diff",), _numpy_diff),
    "numpy.linalg.norm": _py("{numpy}", ("numpy.linalg.norm",), ("numpy",), ("numpy.linalg.norm",), _column_l2),
    "numpy.digitize": _py("{numpy}", ("numpy.digitize",), ("numpy",), ("numpy.digitize",), _numpy_digitize),
    "pywt.dwt": _py("PyWavelets {PyWavelets}; numpy {numpy}", ("pywt.dwt",), ("PyWavelets", "numpy"),
                    ("pywt.dwt",), _pywt_dwt),
    "pywt.wavedec/threshold/waverec": _py(
        "PyWavelets {PyWavelets}; numpy {numpy}", ("pywt.wavedec+pywt.threshold+pywt.waverec",),
        ("PyWavelets", "numpy"), ("pywt.dwt_max_level", "pywt.wavedec", "pywt.threshold", "pywt.waverec"), _pywt_denoise),
    "sklearn.preprocessing.KBinsDiscretizer": _py(
        "scikit-learn {scikit-learn}; numpy {numpy}", ("sklearn.preprocessing.KBinsDiscretizer",),
        ("scikit-learn", "numpy"),
        ("sklearn.preprocessing.KBinsDiscretizer.fit", "sklearn.preprocessing.KBinsDiscretizer.transform"), _kbins),
    # The sealed SDK reference of each astropy claim and of the MinMaxScaler claim is a node that runs the claim's own call
    # (run_transform_qualification.claimed_reference): the node's label names the callable it is, not an equation for it.
    "astropy.units dimensionless to percent": _py(
        "{astropy}", ("astropy.units dimensionless to percent",), ("astropy",), ("astropy.units.Quantity.to_value",),
        _astropy_scale("dimensionless_unscaled", "percent", 100)),
    "astropy.units percent to dimensionless": _py(
        "{astropy}", ("astropy.units percent to dimensionless",), ("astropy",), ("astropy.units.Quantity.to_value",),
        _astropy_scale("percent", "dimensionless_unscaled", 0.01)),
    ASTROPY_RAW_ABSORBANCE: _py(
        "{astropy}", (ASTROPY_RAW_ABSORBANCE,), ("astropy",),
        ("astropy.units.function.core.FunctionQuantity.to_value",), _astropy_to_dex),
    ASTROPY_FLOORED_ABSORBANCE: _py(
        "{astropy}", (ASTROPY_FLOORED_ABSORBANCE,), ("astropy",),
        ("astropy.units.function.core.FunctionQuantity.to_value",), _astropy_to_dex_floored),
    "astropy.units dex to dimensionless": _py(
        "{astropy}", ("astropy.units dex to dimensionless",), ("astropy",),
        ("astropy.units.function.core.FunctionQuantity.to_value",), _astropy_from_dex),
    "sklearn.preprocessing.MinMaxScaler": _py(
        "scikit-learn {scikit-learn}", ("sklearn.preprocessing.MinMaxScaler (white and dark reference rows)",),
        ("scikit-learn",),
        ("sklearn.preprocessing.MinMaxScaler.fit", "sklearn.preprocessing.MinMaxScaler.transform"), _min_max_scaler),
    "numpy.gradient": _py("{numpy}", ("numpy.gradient",), ("numpy",), ("numpy.gradient",), _numpy_gradient),
    "scipy.signal.savgol_filter": _py("{scipy}", ("scipy.signal.savgol_filter",), ("scipy", "numpy"),
                                      ("scipy.signal.savgol_filter",), _scipy_savgol),
    "scipy.ndimage.gaussian_filter1d": _py("{scipy}", ("scipy.ndimage.gaussian_filter1d",), ("scipy", "numpy"),
                                           ("scipy.ndimage.gaussian_filter1d",), _scipy_gaussian),
    # SciPy owns the callable, so it names the identity; NumPy is attested as the array library it ran on. The sealed
    # reference is the augmenter of a generated calibration batch, one call per calibration row.
    "scipy.interpolate.UnivariateSpline": _py(
        "{scipy}", ("scipy_reference.SplineSmoothing",), ("scipy", "numpy"),
        ("scipy.interpolate.UnivariateSpline",), _univariate_spline),
    "sklearn.preprocessing.normalize": _py(
        "scikit-learn {scikit-learn}", ("sklearn.preprocessing.Normalizer", "sklearn.preprocessing.normalize"),
        ("scikit-learn", "numpy"), ("sklearn.preprocessing.normalize",), _sklearn_normalize),
    "mdatools::prep.ref2km": _r("{mdatools}", ("Kubelka\u2013Munk equation (NumPy)",), _r_forward),
    "stats::uniroot over mdatools::prep.ref2km": _r(
        "{R}", ("Inverse Kubelka\u2013Munk equation (NumPy)",), _r_inverse),
    # A constant row is outside the domain of prospectr's row standardization (0 / 0). The reference archive and
    # Methods give an exact zero row there; the proof measures that difference and keeps it visible, never adjusts it.
    "prospectr::standardNormalVariate": _r(
        "{prospectr}", ("numpy.mean+numpy.std",), _r_snv, package="prospectr",
        undefined=_constant_rows, undefined_rule="constant_rows", undefined_sealed=0.0),
    "prospectr::msc": _r("{prospectr}", ("scipy.linalg.lstsq (gelsd, MSC)",), _r_msc, package="prospectr"),
}


# --- environment attestation -------------------------------------------------------------------------------------

def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _distribution(dist):
    """Version from the installed metadata, bound to the loaded code through the RECORD hash of its package init."""
    meta = metadata.distribution(dist)
    wanted = re.sub(r"[-_.]+", "-", meta.metadata["Name"]).lower()
    modules = sorted(name for name, owners in metadata.packages_distributions().items()
                     if not name.startswith("_") and any(re.sub(r"[-_.]+", "-", o).lower() == wanted for o in owners))
    for name in modules:
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        for entry in meta.files or ():
            if entry.hash is None or Path(meta.locate_file(entry)).resolve() != path:
                continue
            digest = base64.urlsafe_b64encode(hashlib.new(entry.hash.mode, path.read_bytes()).digest()).rstrip(b"=")
            if digest.decode() == entry.hash.value:
                return {"version": meta.version, "module": name, "module_version": getattr(module, "__version__", None),
                        "file": str(path), "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "record_verified": True}
    return {"version": meta.version, "modules": modules, "record_verified": False}


@contextmanager
def _traced(path, counts):
    """Count the calls of one dotted attribute while a claim runs. The original callable still does the work."""
    parts = path.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            owner = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:-1]:
            owner = getattr(owner, name)
        break
    else:
        raise ImportError(path)
    leaf = parts[-1]
    original = owner.__dict__[leaf] if leaf in getattr(owner, "__dict__", {}) else getattr(owner, leaf)

    def wrapper(*args, **kwargs):
        counts[path] = counts.get(path, 0) + 1
        return original(*args, **kwargs)

    wrapper.__wrapped__ = original
    setattr(owner, leaf, wrapper)
    try:
        yield
    finally:
        setattr(owner, leaf, original)


def _r_environment(package):
    import subprocess

    text = subprocess.run(["Rscript", "--vanilla", "-e", R_ATTEST_SCRIPT, package], check=True, text=True,
                          capture_output=True, timeout=120).stdout.split()
    r, version, database, *rest = text
    library, home = (rest[0], rest[1]) if len(rest) == 2 else (None, rest[0])
    # R packages carry no RECORD file: the installed code database digest (and the compiled library, when the
    # package has one) binds the version to the code that ran.
    record = {"version": version, "file": database, "file_sha256": _sha256(Path(database))}
    if library:
        record.update(libs_file=library, libs_sha256=_sha256(Path(library)))
    return {"R": {"version": r, "home": home}, package: record}


def _digest(array):
    array = np.ascontiguousarray(array, dtype="<f8")
    return hashlib.sha256(json.dumps(array.shape).encode() + b"\0" + array.tobytes()).hexdigest()


def run(jobs):
    out = {"schema": WORKER_SCHEMA, "python": platform.python_version(), "executable": sys.executable,
           "worker_sha256": _sha256(__file__), "environment": {}, "results": {}}
    for job in jobs:
        claim = CLAIMS.get(job["claim"])
        result = {"claim": job["claim"]}
        out["results"][job["id"]] = result
        if claim is None:
            result.update(status="no_claim")
            continue
        fit = np.asarray(job["fit"], dtype=np.float64)
        evaluate = np.asarray(job["evaluate"], dtype=np.float64)
        result["input_sha256"] = {"fit": _digest(fit), "evaluate": _digest(evaluate)}
        counts = {}
        try:
            # Library warnings are part of what the callable did on these bits: record them, never hide them.
            with ExitStack() as stack, warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                for path in claim["trace"]:
                    stack.enter_context(_traced(path, counts))
                direct = np.asarray(claim["call"](fit, evaluate, job["params"]), dtype=np.float64)
        except ClaimRefused as error:
            result.update(status="parameter_mapping_refused", detail=str(error))
            continue
        except Exception as error:  # noqa: BLE001 - reported as evidence, never swallowed
            result.update(status="execution_error", detail=f"{type(error).__name__}: {error}")
            continue
        for dist in claim["dists"]:
            if dist not in out["environment"]:
                out["environment"][dist] = (_r_environment(claim["dists"][1])[dist] if claim["language"] == "R"
                                            else _distribution(dist))
        dtype = np.dtype(job["dtype"])
        rounded = direct.astype(dtype)
        expected = np.asarray(job["expected"], dtype=np.float64).astype(dtype)
        same_shape = rounded.shape == expected.shape
        tally = {}
        for item in caught:
            text = f"{item.category.__name__}: {' '.join(str(item.message).split())}"
            tally[text] = tally.get(text, 0) + 1
        result.update(shape=list(direct.shape), dtype=str(dtype), calls=counts, warnings=dict(sorted(tally.items())),
                      direct_sha256=_digest(direct),
                      rounded_sha256=_digest(rounded), expected_sha256=_digest(expected))
        if not same_shape:
            result.update(status="differs", max_abs=None, differing=None)
            continue
        # Rows where the callable has no value by definition (declared by the claim, measured here, never assumed): it must
        # return no value exactly there and the sealed output must hold the declared value there. Everything else is
        # compared element for element.
        undefined = np.zeros(len(expected), dtype=bool)
        if claim.get("undefined"):
            undefined = np.asarray(claim["undefined"](fit, evaluate, job["params"]), dtype=bool)
            silent = ~np.isfinite(rounded.astype(np.float64)).any(axis=1)
            sealed = np.unique(expected[undefined].astype(np.float64))
            if not (np.array_equal(silent, undefined) and np.array_equal(sealed, [claim["undefined_sealed"]] * len(sealed))):
                result.update(status="differs", max_abs=None, differing=None,
                              detail="the callable's undefined rows are not the rows the claim declares")
                continue
        defined = ~undefined
        difference = np.abs(rounded[defined].astype(np.float64) - expected[defined].astype(np.float64))
        differing = int(np.count_nonzero(difference != 0))
        result.update(
            status=("differs" if differing else "reproduced_defined_rows" if undefined.any() else "reproduced"),
            max_abs=None if not np.isfinite(difference).all() else float(difference.max(initial=0.0)), differing=differing)
        if undefined.any():
            # The digest of the callable's output with the declared undefined rows read from the sealed output: it equals
            # the sealed digest exactly when every row the callable defines is equal.
            merged = rounded.copy()
            merged[undefined] = expected[undefined]
            result["rounded_sha256"] = _digest(merged)
            result["excluded"] = {"rule": claim["undefined_rule"], "rows": np.flatnonzero(undefined).tolist(),
                                  "of": len(expected), "callable": "NaN", "sealed": claim["undefined_sealed"]}
    return out


def main():
    jobs = json.loads(Path(sys.argv[1]).read_bytes())
    Path(sys.argv[2]).write_text(json.dumps(run(jobs), sort_keys=True, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
