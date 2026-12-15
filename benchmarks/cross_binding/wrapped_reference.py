"""Name the external callable behind an audited SDK wrapper, and only when the archive proves it.

The nirs4all ``Resampler`` is a scikit-learn transformer whose ``transform`` calls
``scipy.interpolate.interp1d``. The scientific reference of a resampler is that SciPy callable, at the SciPy
version the run recorded, not the SDK class that hosts it. The identity is published for a reference archive
only when everything below holds, and an index row that claims it without the proof is refused:

* the recipe's transform node is the audited wrapper, configured with a grid (without ``target_wavelengths``
  the wrapper is a pass-through that never calls SciPy) and only options whose effect the audit covers;
* the run is a strict DAG-ML (or native) execution entered through ``nirs4all.run``, from a clean
  checkout of an audited SDK commit;
* the archive records a SciPy version, and the row already verified from the same archive agrees with it.

The SDK wrapper stays in the row's note. It is never reported as the external reference.
"""

import re

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import strict_sdk_route_refusal
from benchmarks.cross_binding.reference_identity_proof import verify_receipt

WRAPPER = "nirs4all.operators.transforms.Resampler"
CALLABLE = "scipy.interpolate.interp1d"
# Audited by reading the module at each commit: ``Resampler.transform`` builds
# ``scipy.interpolate.interp1d(original_wavelengths_, X, axis=-1, kind=method, bounds_error=..., ...)``.
AUDITED_COMMITS = {
    WRAPPER: dict.fromkeys(
        ("3af160054dbd337ba397271e214d58ecd51e9c83", "9af205cb5e722ad1b4a3ea4be29313f6bef41319"),
        "nirs4all/operators/transforms/resampler.py sha256 e9c3c4c8217cbfa77f5ad6be41a10c702bc7d71a2a8afd27e2881fe53bcb5b98",
    ),
}
# The wrapper forwards ``method`` as ``kind``; these are the values its signature accepts.
KINDS = {"linear", "nearest", "cubic", "quadratic", "slinear", "zero"}
OPTIONS = {"target_wavelengths", "method", "bounds_error", "axis_unit"}


def icoshift_reference(X, *, reference, max_shift, interval_size, axis):
    """icoshift 3.0 interval step: zero-padded raw cross-product, first maximum, previous-point filling."""
    from scipy.signal import correlate

    width = X.shape[axis]
    reference = np.asarray(reference)
    out = np.empty_like(X, dtype=np.float64)
    for start in range(0, width, interval_size):
        stop = min(start + interval_size, width)
        target, size = reference[start:stop], stop - start
        for i, row in enumerate(X[:, start:stop]):
            full = correlate(row, target, mode="full", method="direct")
            shift = int(np.argmax(full[size - 1 - max_shift : size + max_shift])) - max_shift
            out[i, start:stop] = row[np.clip(np.arange(size) + shift, 0, size - 1)]
    return out


def epo_projection(x, calibration, differences, n_components=1, *, scale=True):
    """Apply Roger et al. (2003) EPO using the calibration difference matrix D."""
    # The right singular vectors of uncentred D are the eigenvectors of D.T @ D.
    _, _, directions = np.linalg.svd(differences, full_matrices=False)
    basis = directions[:n_components].T
    mean = np.mean(calibration, axis=0) if scale else 0.0
    return x - ((x - mean) @ basis) @ basis.T


class WrappedReferenceError(ValueError):
    """An index row names the wrapped SciPy callable although the archive does not prove it."""


def _transform(recipe):
    nodes = [node for node in recipe.get("pipeline", ()) if node.get("id") == "transform"]
    return nodes[0] if len(nodes) == 1 else None


def refusal(recipe, runtime):
    """Return why the wrapped identity is not proven, or None when it is."""
    node = _transform(recipe)
    if recipe.get("language") != "Python" or node is None or node.get("operator") != WRAPPER:
        return f"the recipe's transform node is not {WRAPPER}"
    params = node.get("params") or {}
    grid = params.get("target_wavelengths")
    if not isinstance(grid, list) or not grid:
        return "the recipe declares no target grid, so the wrapper is a pass-through that never calls SciPy"
    if params.get("method") not in KINDS or set(params) - OPTIONS or type(params.get("bounds_error")) is not bool:
        return "the recipe options are not the audited method/target_wavelengths/bounds_error set"
    if (reason := strict_sdk_route_refusal(runtime, "route")) is not None:
        return reason
    if runtime.get("sdk_source_dirty") is not False:
        return "the SDK checkout is not recorded as clean"
    if runtime.get("sdk_git_commit") not in AUDITED_COMMITS[WRAPPER]:
        return f"SDK commit {runtime.get('sdk_git_commit')!r} was not audited"
    version = runtime.get("scipy")
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", version):
        return "the archive records no SciPy version"
    return None


def wrapped_reference(recipe, runtime):
    """The SciPy identity behind the audited wrapper for this archive, or None."""
    if refusal(recipe, runtime) is not None:
        return None
    return {
        "name": "SciPy", "language": "Python", "symbol": CALLABLE, "version": runtime["scipy"],
        "note": f"Called through {WRAPPER} · nirs4all {runtime['sdk_version']} · Python {runtime['python']}",
    }


def expose_wrapped_reference(row, recipe, runtime):
    """Publish the SciPy callable in a verified reference row. Refuse a row that claims it unproven."""
    if row.get("symbol") not in {WRAPPER, CALLABLE}:
        return row
    identity = wrapped_reference(recipe, runtime)
    if identity is None:
        if row["symbol"] == CALLABLE:
            raise WrappedReferenceError(f"reference row names {CALLABLE} but {refusal(recipe, runtime)}")
        return row
    # The row was verified from this archive: it must already agree on package, language and version.
    if (row.get("name"), row.get("language"), row.get("version")) != (
            identity["name"], identity["language"], identity["version"]):
        raise WrappedReferenceError(
            f"reference row {(row.get('name'), row.get('language'), row.get('version'))} disagrees with the "
            f"archive's SciPy {identity['version']}")
    row.update(symbol=identity["symbol"], note=identity["note"])
    return row


def expose_proven_reference(row, root, method, case, runtime):
    """Publish what a verified proof establishes for this case's sealed reference, and no more.

    The receipt is re-checked against the archive on every call. A case that carries a receipt the archive does not
    support is refused, never published; a case without a receipt keeps the identity its archive recorded.

    The proof is a fresh standalone call. Only when the archive's own SDK execution receipt attests the same callables
    and package versions does the row take the canonical identity, which is what makes it the canonical operand. Without
    that attestation the row keeps the identity the archive recorded and the witness stays on it as visible provenance
    (``identityWitness`` and the note), never as the reference.
    """
    if not case.get("referenceIdentity"):
        return row
    identity = verify_receipt(root, method, case)
    recorded = " ".join(filter(None, (runtime.get("sdk"), runtime.get("sdk_version"))))
    excluded = identity["proof"].get("excluded")
    scope = "on every row it defines" if excluded else "on the archived input bits"
    witness = f"{identity['symbol']} {identity['version']} ({identity['language']}) {scope}"
    reproduced = (f"Reference output reproduced exactly by {witness} (identity proof {identity['proof']['sha256'][:12]})")
    if excluded:
        # The divergence stays on the row: these rows are outside the callable's domain and are not compared with it.
        rows = ", ".join(map(str, excluded["rows"]))
        reproduced += (f"; {len(excluded['rows'])} of {excluded['of']} evaluation rows without spread (row {rows}) are "
                       f"undefined for it: it returns NaN (0/0) where the archived reference and Methods give "
                       f"{excluded['sealed']:g}")
    archived = f"Archived SDK run: {recorded} · Python {runtime.get('python')} · NumPy {runtime.get('numpy')}"
    if identity["attested"]:
        executed = ", ".join(f"{name} ×{count}" for name, count in sorted(identity["proof"]["calls"].items()))
        row.update(name=identity["name"], language=identity["language"], symbol=identity["symbol"],
                   version=identity["version"], note=f"{reproduced} and executed by the archived run ({executed}) · {archived}")
        row.pop("identityWitness", None)
        return row
    row["identityWitness"] = {
        "name": identity["name"], "language": identity["language"], "symbol": identity["symbol"],
        "version": identity["version"], "proofSha256": identity["proof"]["sha256"], "maxAbs": identity["proof"]["maxAbs"],
        "executedByArchive": False, "reason": identity["attestationRefusal"],
    }
    standalone = f"Standalone witness, not executed by the archived run: {reproduced}; {identity['attestationRefusal']}"
    if standalone not in (row.get("note") or ""):
        row["note"] = " · ".join(filter(None, (row.get("note"), standalone)))
    return row
