# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Execute single-call third-party references in the pinned interpreter. Standalone: run as ``python -I``.

Each claim is one named third-party callable applied to the archived input bits, with a parameter mapping that
reads only the archived recipe options and glue limited to a declared scalar or a tuple concatenation. The worker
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


def _pywt_dwt(fit, evaluate, p):
    import numpy
    import pywt

    _require(set(p) == {"family", "mode"}, "unexpected wavelet options")
    return numpy.concatenate(pywt.dwt(evaluate, p["family"], p["mode"], axis=1), axis=1)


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


def _astropy_scale(unit_from, unit_to, multiplier):
    def call(fit, evaluate, p):
        import astropy.units as u

        _require(set(p) == {"multiplier"} and p["multiplier"] == multiplier, "multiplier is not the unit ratio")
        return (evaluate * getattr(u, unit_from)).to_value(getattr(u, unit_to))

    return call


def _astropy_to_dex(fit, evaluate, p):
    import astropy.units as u

    _require(set(p) == {"is_percent", "epsilon"}, "unexpected absorbance options")
    unit = u.percent if p["is_percent"] else u.dimensionless_unscaled
    return -u.Dex(evaluate * unit).to_value(u.dex(u.dimensionless_unscaled))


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
    'cat(as.character(getRversion()), as.character(packageVersion("mdatools")), '
    'system.file("R", "mdatools.rdb", package = "mdatools"), R.home(), "\\n")'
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


def _r(version, labels, call):
    return {"language": "R", "version": version, "labels": labels, "dists": ("R", "mdatools"), "trace": (), "call": call}


# Claim id = the canonical symbol the claim can stand for. ``version`` formats the identity from the measured
# distributions, as the verified direct scripts publish it.
CLAIMS = {
    "numpy.diff": _py("{numpy}", ("numpy.diff",), ("numpy",), ("numpy.diff",), _numpy_diff),
    "numpy.digitize": _py("{numpy}", ("numpy.digitize",), ("numpy",), ("numpy.digitize",), _numpy_digitize),
    "pywt.dwt": _py("PyWavelets {PyWavelets}; numpy {numpy}", ("pywt.dwt",), ("PyWavelets", "numpy"),
                    ("pywt.dwt",), _pywt_dwt),
    "sklearn.preprocessing.KBinsDiscretizer": _py(
        "scikit-learn {scikit-learn}; numpy {numpy}", ("sklearn.preprocessing.KBinsDiscretizer",),
        ("scikit-learn", "numpy"),
        ("sklearn.preprocessing.KBinsDiscretizer.fit", "sklearn.preprocessing.KBinsDiscretizer.transform"), _kbins),
    "astropy.units dimensionless to percent": _py(
        "{astropy}", ("numpy.multiply",), ("astropy",), ("astropy.units.Quantity.to_value",),
        _astropy_scale("dimensionless_unscaled", "percent", 100)),
    "astropy.units percent to dimensionless": _py(
        "{astropy}", ("numpy.multiply",), ("astropy",), ("astropy.units.Quantity.to_value",),
        _astropy_scale("percent", "dimensionless_unscaled", 0.01)),
    "astropy.units dimensionless to dex": _py(
        "{astropy}", ("numpy.log10",), ("astropy",), ("astropy.units.function.core.FunctionQuantity.to_value",),
        _astropy_to_dex),
    "astropy.units dex to dimensionless": _py(
        "{astropy}", ("numpy.power",), ("astropy",), ("astropy.units.function.core.FunctionQuantity.to_value",),
        _astropy_from_dex),
    "sklearn.preprocessing.MinMaxScaler": _py(
        "scikit-learn {scikit-learn}", ("White/dark reflectance equation (NumPy)",), ("scikit-learn",),
        ("sklearn.preprocessing.MinMaxScaler.fit", "sklearn.preprocessing.MinMaxScaler.transform"), _min_max_scaler),
    "mdatools::prep.ref2km": _r("{mdatools}", ("Kubelka\u2013Munk equation (NumPy)",), _r_forward),
    "stats::uniroot over mdatools::prep.ref2km": _r(
        "{R}", ("Inverse Kubelka\u2013Munk equation (NumPy)",), _r_inverse),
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


def _r_environment():
    import subprocess

    text = subprocess.run(["Rscript", "--vanilla", "-e", R_ATTEST_SCRIPT], check=True, text=True,
                          capture_output=True, timeout=120).stdout.split()
    r, mdatools, database, home = text
    code = Path(database)
    # R packages carry no RECORD file: the installed code database digest binds the version to the code that ran.
    return {"R": {"version": r, "home": home},
            "mdatools": {"version": mdatools, "file": database, "file_sha256": _sha256(code)}}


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
            with ExitStack() as stack:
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
                out["environment"][dist] = _r_environment()[dist] if claim["language"] == "R" else _distribution(dist)
        dtype = np.dtype(job["dtype"])
        rounded = direct.astype(dtype)
        expected = np.asarray(job["expected"], dtype=np.float64).astype(dtype)
        same_shape = rounded.shape == expected.shape
        difference = np.abs(rounded.astype(np.float64) - expected.astype(np.float64)) if same_shape else None
        result.update(
            status="reproduced" if same_shape and np.array_equal(rounded, expected) else "differs",
            shape=list(direct.shape), dtype=str(dtype), calls=counts,
            direct_sha256=_digest(direct), rounded_sha256=_digest(rounded), expected_sha256=_digest(expected),
            max_abs=None if difference is None else float(difference.max(initial=0.0)),
            differing=None if difference is None else int(np.count_nonzero(difference)),
        )
    return out


def main():
    jobs = json.loads(Path(sys.argv[1]).read_bytes())
    Path(sys.argv[2]).write_text(json.dumps(run(jobs), sort_keys=True, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
